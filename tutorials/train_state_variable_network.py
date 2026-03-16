"""Tutorial: Self-supervised case9 frequency modelling with a deep neural net.

This walkthrough shows how to learn the rotor-speed trajectories (``omega``
values) of all three synchronous machines in the IEEE case 9 system directly
from differentiable simulations.  The tutorial keeps the focus on
interpretability and reproducibility, guiding you through every step required to
assemble data, train a multi-output neural network, and validate the result on a
fresh disturbance scenario.

We will:

1. Build the reduced case 9 network and run multiple dynamic simulations with
   randomly sampled load steps.  Each run mimics a different operating point by
   perturbing all loads simultaneously.
2. Convert the simulator history into a self-supervised learning dataset where a
   deep MLP forecasts the next rotor-speed sample for *all* generators from a
   short history window of previous speeds and load demands.
3. Train the neural network end-to-end with JAX and Equinox, keeping the maths
   lightweight but highlighting best practices such as feature normalisation and
   autoregressive evaluation.
4. Visualise the resulting trajectories and loss curves so newcomers can gauge
   how well the model captures the generator dynamics.

This tutorial focuses purely on data-driven forecasting. If you would like to
learn how to reconstruct entire trajectories without labelled targets, jump to
``learn_case9_dae_with_neural_network.py``. For gradient-based search over load
events, see ``search_max_frequency_violation.py``.

The script is intentionally verbose and prints detailed progress messages.  Run
it straight from the repository root::

    python tutorials/train_state_variable_network.py

Dependencies
------------
The tutorial relies only on packages listed in :mod:`requirements.txt`:
``jax[cpu]``, ``equinox``, ``diffrax``, ``pandapower``, ``matplotlib`` and
``numpy``.  Installing the requirements into a virtual environment is the
recommended way to reproduce the results on any machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


# ---------------------------------------------------------------------------
# Configuration containers
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Parameters describing the synthetic training corpus."""

    duration: float = 0.5  # seconds simulated per scenario
    samples: int = 201  # discrete macro points retained from the solver
    num_scenarios: int = 24  # number of random load-step experiments
    window: int = 10  # history length fed to the neural network
    hidden_width: int = 256  # neurons per hidden layer
    hidden_layers: int = 4  # number of hidden layers stacked in the MLP
    learning_rate: float = 5e-4
    epochs: int = 350
    batch_size: int = 64
    load_scale_min: float = 0.75  # minimum multiplier applied to base loads
    load_scale_max: float = 1.35  # maximum multiplier applied to base loads
    event_time_min: float = 0.06  # earliest load-change event
    event_time_max: float = 0.25  # latest load-change event
    seed: int = 7


@dataclass
class Dataset:
    """Container for normalised features, targets, and scaling statistics."""

    inputs: Array
    targets: Array
    feature_mean: Array
    feature_std: Array
    target_mean: Array
    target_std: Array
    generator_indices: Tuple[int, ...]
    load_indices: Tuple[int, ...]


@dataclass
class ScenarioRecord:
    """Lightweight holder for a single simulated scenario."""

    times: np.ndarray  # shape (samples,)
    states: np.ndarray  # shape (samples, n_buses, max_components, max_state_len)
    generator_indices: Tuple[int, ...]
    load_indices: Tuple[int, ...]


# ---------------------------------------------------------------------------
# Case 9 data generation utilities
# ---------------------------------------------------------------------------
def _build_case9(
    duration: float,
    samples: int,
    *,
    seed: int,
) -> Tuple[Simulator, Array, Dict[str, np.ndarray]]:
    """Return a simulator initialised for the IEEE case 9 system.

    The helper mirrors :func:`time_domain_differentiable.cli.main_clean_rpnn` but
    exposes the internal book-keeping so the tutorial can reason about which
    buses host generators or loads.
    """

    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net,
        seed=seed,
        duration=duration,
        num_points=samples,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(bus) for bus in net.gen.bus.to_numpy()]
    load_buses = [int(bus) for bus in net.load.bus.to_numpy()]

    generator_indices = tuple(keep_map[bus] for bus in gen_buses)
    load_indices = tuple(keep_map[bus] for bus in load_buses)

    simulator = Simulator(network=network, verbose=False)
    initial_state = jnp.asarray(initial_state)

    payload = {
        "initial_state": np.asarray(initial_state),
        "base_load_p": np.asarray([initial_state[idx, 0, 0] for idx in load_indices], dtype=float),
        "base_load_q": np.asarray([initial_state[idx, 0, 1] for idx in load_indices], dtype=float),
        "generator_indices": np.asarray(generator_indices, dtype=int),
        "load_indices": np.asarray(load_indices, dtype=int),
    }
    return simulator, initial_state, payload


def _schedule_random_load_steps(
    simulator: Simulator,
    base_p: np.ndarray,
    base_q: np.ndarray,
    load_indices: Sequence[int],
    rng: np.random.Generator,
    *,
    t_min: float,
    t_max: float,
    scale_min: float,
    scale_max: float,
) -> float:
    """Register simultaneous load steps on every load bus.

    Returns the event time so downstream code can annotate plots.
    """

    if not load_indices:
        raise RuntimeError("case9 build returned no load buses; cannot create dataset")

    event_time = float(rng.uniform(t_min, t_max))
    scales = rng.uniform(scale_min, scale_max, size=len(load_indices))
    for slot, factor, p0, q0 in zip(load_indices, scales, base_p, base_q):
        target_p = float(p0 * factor)
        target_q = float(q0 * factor)
        simulator.add_step_event(
            bus_idx=int(slot),
            comp_idx=0,
            indices=[0, 1],
            deltas=[target_p - float(p0), target_q - float(q0)],
            T_event=event_time,
        )
    return event_time


def simulate_training_corpus(config: SimulationConfig) -> List[ScenarioRecord]:
    """Generate multiple case 9 scenarios with random load disturbances."""

    rng = np.random.default_rng(config.seed)
    scenarios: List[ScenarioRecord] = []

    for scenario_idx in range(config.num_scenarios):
        sim_seed = config.seed + scenario_idx * 17
        simulator, initial_state, payload = _build_case9(
            config.duration,
            config.samples,
            seed=sim_seed,
        )
        load_indices = tuple(int(x) for x in payload["load_indices"])
        generator_indices = tuple(int(x) for x in payload["generator_indices"])
        base_p = payload["base_load_p"]
        base_q = payload["base_load_q"]

        event_time = _schedule_random_load_steps(
            simulator,
            base_p,
            base_q,
            load_indices,
            rng,
            t_min=config.event_time_min,
            t_max=config.event_time_max,
            scale_min=config.load_scale_min,
            scale_max=config.load_scale_max,
        )
        print(
            f"Scenario {scenario_idx + 1:02d}: load step at t={event_time:.3f}s "
            f"(scales drawn from [{config.load_scale_min:.2f}, {config.load_scale_max:.2f}])"
        )

        simulator.run(initial_state, t_final=config.duration, num_points=config.samples)
        history_times = np.array([entry[0] for entry in simulator.history], dtype=float)
        history_states = np.stack([entry[1] for entry in simulator.history], axis=0)

        scenarios.append(
            ScenarioRecord(
                times=history_times,
                states=history_states,
                generator_indices=generator_indices,
                load_indices=load_indices,
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def _extract_series(
    record: ScenarioRecord,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-scenario omega and load power trajectories."""

    omegas = record.states[:, record.generator_indices, 0, 1]
    active = record.states[:, record.load_indices, 0, 0]
    reactive = record.states[:, record.load_indices, 0, 1]
    return omegas.astype(np.float32), active.astype(np.float32), reactive.astype(np.float32)


def build_self_supervised_dataset(
    scenarios: Iterable[ScenarioRecord],
    config: SimulationConfig,
) -> Dataset:
    """Convert simulator histories into normalised learning examples."""

    feature_rows: List[np.ndarray] = []
    target_rows: List[np.ndarray] = []
    generator_indices: Tuple[int, ...] | None = None
    load_indices: Tuple[int, ...] | None = None

    for record in scenarios:
        if generator_indices is None:
            generator_indices = record.generator_indices
        if load_indices is None:
            load_indices = record.load_indices

        omegas, p_load, q_load = _extract_series(record)
        window = config.window
        for idx in range(window, omegas.shape[0]):
            omega_window = omegas[idx - window : idx].reshape(-1)
            p_window = p_load[idx - window : idx].reshape(-1)
            q_window = q_load[idx - window : idx].reshape(-1)
            features = np.concatenate([omega_window, p_window, q_window])
            feature_rows.append(features)
            target_rows.append(omegas[idx])

    if not feature_rows:
        raise RuntimeError("No training samples extracted; check simulation settings")

    inputs = np.stack(feature_rows).astype(np.float32)
    targets = np.stack(target_rows).astype(np.float32)

    feature_mean = inputs.mean(axis=0)
    feature_std = inputs.std(axis=0)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)
    target_mean = targets.mean(axis=0)
    target_std = targets.std(axis=0)
    target_std = np.where(target_std < 1e-6, 1.0, target_std)

    inputs = (inputs - feature_mean) / feature_std
    targets = (targets - target_mean) / target_std

    return Dataset(
        inputs=jnp.asarray(inputs),
        targets=jnp.asarray(targets),
        feature_mean=jnp.asarray(feature_mean),
        feature_std=jnp.asarray(feature_std),
        target_mean=jnp.asarray(target_mean),
        target_std=jnp.asarray(target_std),
        generator_indices=generator_indices or tuple(),
        load_indices=load_indices or tuple(),
    )


# ---------------------------------------------------------------------------
# Neural model definition and optimisation
# ---------------------------------------------------------------------------
class FrequencyPredictor(eqx.Module):
    """Deep fully-connected network producing a 3-dimensional omega forecast."""

    mlp: eqx.nn.MLP

    def __call__(self, inputs: Array) -> Array:
        return self.mlp(inputs)


def create_model(dataset: Dataset, config: SimulationConfig, *, key: Array) -> FrequencyPredictor:
    """Initialise the MLP with the appropriate input and output sizes."""

    input_dim = int(dataset.feature_mean.shape[0])
    output_dim = int(dataset.target_mean.shape[0])
    mlp = eqx.nn.MLP(
        in_size=input_dim,
        out_size=output_dim,
        width_size=config.hidden_width,
        depth=config.hidden_layers,
        activation=jax.nn.swish,
        final_activation=lambda x: x,
        key=key,
    )
    return FrequencyPredictor(mlp=mlp)


def _loss_fn(model: FrequencyPredictor, inputs: Array, targets: Array) -> Array:
    predictions = jax.vmap(model)(inputs)
    return jnp.mean((predictions - targets) ** 2)


@eqx.filter_jit
def train_step(model: FrequencyPredictor, inputs: Array, targets: Array, lr: float):
    loss, grads = eqx.filter_value_and_grad(_loss_fn)(model, inputs, targets)
    updates = jax.tree_util.tree_map(lambda g: -lr * g, grads)
    model = eqx.apply_updates(model, updates)
    return model, loss


def train_model(config: SimulationConfig, dataset: Dataset) -> Tuple[FrequencyPredictor, list[float]]:
    """Optimise the neural network using shuffled mini-batches."""

    key = jax.random.PRNGKey(config.seed)
    model = create_model(dataset, config, key=key)

    num_samples = dataset.inputs.shape[0]
    indices = jnp.arange(num_samples)
    history: list[float] = []

    for epoch in range(config.epochs):
        key, shuffle_key = jax.random.split(key)
        perm = jax.random.permutation(shuffle_key, indices)
        inputs = dataset.inputs[perm]
        targets = dataset.targets[perm]

        epoch_losses: list[float] = []
        for start in range(0, num_samples, config.batch_size):
            stop = start + config.batch_size
            batch_inputs = inputs[start:stop]
            batch_targets = targets[start:stop]
            model, loss = train_step(model, batch_inputs, batch_targets, config.learning_rate)
            epoch_losses.append(float(loss))

        history.append(float(np.mean(epoch_losses)))
        if (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch + 1:03d} | mean normalised MSE = {history[-1]:.6f}")

    return model, history


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def denormalise_omegas(values: Array, dataset: Dataset) -> Array:
    return values * dataset.target_std + dataset.target_mean


def _prepare_feature_window(
    omega_window: np.ndarray,
    p_window: np.ndarray,
    q_window: np.ndarray,
    dataset: Dataset,
) -> Array:
    features = np.concatenate([omega_window.reshape(-1), p_window.reshape(-1), q_window.reshape(-1)])
    features = (features - np.array(dataset.feature_mean)) / np.array(dataset.feature_std)
    return jnp.asarray(features, dtype=jnp.float32)


def autoregressive_forecast(
    model: FrequencyPredictor,
    record: ScenarioRecord,
    dataset: Dataset,
    config: SimulationConfig,
) -> np.ndarray:
    """Reconstruct a complete omega trajectory using the trained network."""

    omegas, p_load, q_load = _extract_series(record)
    window = config.window
    trajectory: List[np.ndarray] = [omegas[idx] for idx in range(window)]

    for idx in range(window, omegas.shape[0]):
        omega_window = np.array(trajectory[-window:])
        p_window = p_load[idx - window : idx]
        q_window = q_load[idx - window : idx]
        features = _prepare_feature_window(omega_window, p_window, q_window, dataset)
        pred = model(features)
        denorm = np.array(denormalise_omegas(pred, dataset))
        trajectory.append(denorm)

    return np.vstack(trajectory)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def plot_results(
    record: ScenarioRecord,
    prediction: np.ndarray,
    loss_history: Sequence[float],
    config: SimulationConfig,
) -> None:
    """Display load inputs, predicted omegas, and training progress."""

    omegas, p_load, _ = _extract_series(record)
    times = record.times
    num_generators = omegas.shape[1]

    plt.figure(figsize=(14, 10))

    plt.subplot(3, 1, 1)
    for gen_idx in range(num_generators):
        plt.plot(times, omegas[:, gen_idx], label=f"Generator {gen_idx + 1}")
        plt.plot(times, prediction[:, gen_idx], "--", label=f"Prediction {gen_idx + 1}")
    plt.ylabel("Rotor speed deviation [p.u.]")
    plt.title("Generator rotor-speed trajectories: ground truth vs neural forecast")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 2)
    for load_idx in range(p_load.shape[1]):
        plt.plot(times, p_load[:, load_idx], label=f"Load {load_idx + 1} P")
    plt.ylabel("Active load [p.u.]")
    plt.title("Load step profiles driving the dynamics")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Normalised MSE loss")
    plt.title("Training progress")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("train_state_variable_network_results.png", dpi=100, bbox_inches="tight")
    plt.close("all")
    print("Plot saved to train_state_variable_network_results.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    jax.config.update("jax_enable_x64", True)
    config = SimulationConfig()

    print("\nSimulating training corpus ...")
    scenarios = simulate_training_corpus(config)

    print("\nPreparing learning dataset ...")
    train_scenarios = scenarios[:-1]
    eval_record = scenarios[-1]
    dataset = build_self_supervised_dataset(train_scenarios, config)
    print(
        f"Dataset contains {dataset.inputs.shape[0]} samples with feature dimension"
        f" {dataset.inputs.shape[1]}"
    )

    print("\nTraining neural predictor ...")
    model, loss_history = train_model(config, dataset)

    print("\nEvaluating on an unseen scenario ...")
    prediction = autoregressive_forecast(model, eval_record, dataset, config)

    plot_results(eval_record, prediction, loss_history, config)


if __name__ == "__main__":  # pragma: no cover - tutorial entry point
    main()
