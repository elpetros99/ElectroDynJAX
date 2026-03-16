"""Tutorial: Predicting voltage and state maxima from initial conditions.

This walkthrough shows how to use the differentiable IEEE case 9 simulator to
learn a neural network that maps initial operating conditions to the highest
voltages and component state values reached during a **1 second** disturbance.
The disturbance is a specific multi-load step that the system must survive. The
aim is to exploit the continuous voltage reconstructions provided by the
residual power neural networks (RPNNs) and carefully interpolated component
trajectories so we capture extrema that may occur between the solver's
collocation samples.

We proceed as follows:

1. Build the reduced case 9 network once and clone it for a collection of
   random scenarios. Each scenario perturbs the steady-state load levels and
   then schedules an additional multi-load step change at a random time within
   the 1 second window.
2. Run the simulator for every scenario while extracting both the discrete
   history (macro steps) and the dense bus-voltage trajectories computed by the
   voltage RPNNs. We also linearly interpolate every component state so that we
   capture extrema that may occur between the stored macro samples.
3. Assemble a supervised learning dataset where each sample contains the
   flattened initial state, the applied load scalings, the event parameters, and
   targets given by the continuous maxima of voltages and component states.
4. Train a deep Equinox MLP to regress these maxima from the input features and
   evaluate it on a fresh disturbance, visualising the dense trajectories and
   highlighting how the prediction lines up with the ground truth extrema.

If you instead want to predict the *entire* trajectory, refer to
``learn_case9_dae_with_neural_network.py``. For frequency-only forecasts, see
``train_state_variable_network.py``; for distributional studies across many
random events, ``case9_monte_carlo.py`` is the best starting point.

Run the tutorial from the project root::

    python tutorials/train_extreme_state_estimator.py

The script is intentionally verbose: every function prints informative messages
so new users can follow along and adapt the workflow to their own studies.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


# ---------------------------------------------------------------------------
# Configuration and containers
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Controls the size of the corpus and the neural network."""

    duration: float = 1.0  # seconds simulated per scenario
    samples: int = 401  # macro samples requested from the simulator
    dense_voltage_factor: int = 12  # RPNN evaluations per macro interval
    dense_state_factor: int = 8  # interpolation samples per macro interval
    num_scenarios: int = 18  # number of random scenarios generated
    load_scale_min: float = 0.75  # minimum multiplier applied during events
    load_scale_max: float = 1.35  # maximum multiplier applied during events
    initial_scale_min: float = 0.9  # perturb initial load levels by this factor
    initial_scale_max: float = 1.1
    event_time_min: float = 0.08  # earliest load step within the 1 s window
    event_time_max: float = 0.45  # latest load step within the 1 s window
    hidden_width: int = 256  # neurons per hidden layer
    hidden_layers: int = 4  # number of hidden layers in the MLP
    learning_rate: float = 5e-4
    epochs: int = 350
    batch_size: int = 64
    seed: int = 13


@dataclass
class ScenarioExtrema:
    """Holds the processed results for a single simulated scenario."""

    features: np.ndarray
    voltage_max: np.ndarray  # shape (n_buses, 2)
    state_max: np.ndarray  # flattened list of maxima per component state
    macro_times: np.ndarray
    macro_states: np.ndarray
    dense_times: np.ndarray
    dense_state_times: np.ndarray
    dense_voltages: np.ndarray
    dense_state_traces: Dict[Tuple[int, int], np.ndarray] | None
    initial_scales: np.ndarray
    event_scales: np.ndarray
    event_time: float


@dataclass
class ExtremaDataset:
    """Normalised features and targets plus metadata for interpretation."""

    inputs: Array
    targets: Array
    feature_mean: Array
    feature_std: Array
    target_mean: Array
    target_std: Array
    voltage_labels: Tuple[str, ...]
    state_labels: Tuple[str, ...]
    feature_labels: Tuple[str, ...]


# ---------------------------------------------------------------------------
# Case 9 helpers
# ---------------------------------------------------------------------------
STATE_NAME_MAP = {
    7: ("delta", "omega", "E_d", "E_q", "P_m", "V", "theta"),
    6: ("delta", "omega", "E_d", "E_q", "P_m", "theta"),
    5: ("delta", "omega", "E_d", "E_q", "P_m"),
    4: ("P", "Q", "V", "theta"),
    3: ("state0", "state1", "state2"),
    2: ("V", "theta"),
}


def _describe_components(network) -> List[List[Dict[str, object]]]:
    """Return metadata describing active components on each bus."""

    specs: List[List[Dict[str, object]]] = []
    for bus_idx, (bus_comps, mask_row) in enumerate(
        zip(network.components, network._component_mask_tree)
    ):
        bus_specs: List[Dict[str, object]] = []
        for comp, active in zip(bus_comps, mask_row):
            n_states = getattr(comp, "n_states", 0)
            labels = STATE_NAME_MAP.get(n_states, tuple(f"state{i}" for i in range(n_states)))
            bus_specs.append(
                {
                    "active": bool(active),
                    "n_states": n_states,
                    "labels": labels,
                    "type": type(comp).__name__,
                }
            )
        specs.append(bus_specs)
    return specs


def _prepare_case9(
    duration: float,
    samples: int,
    *,
    seed: int,
) -> Tuple[
    object,
    np.ndarray,
    Dict[str, np.ndarray],
    List[List[Dict[str, object]]],
]:
    """Build the base case 9 network and return metadata useful for tutorials."""

    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net,
        seed=seed,
        duration=duration,
        num_points=samples,
    )

    keep_map = {int(bus): idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(bus) for bus in net.gen.bus.to_numpy()]
    load_buses = [int(bus) for bus in net.load.bus.to_numpy()]

    generator_indices = np.asarray([keep_map[bus] for bus in gen_buses], dtype=int)
    load_indices = np.asarray([keep_map[bus] for bus in load_buses], dtype=int)

    simulator_probe = Simulator(network=copy.deepcopy(network), verbose=False)
    component_specs = _describe_components(simulator_probe.network)

    initial_state_np = np.asarray(initial_state)
    base_p = np.asarray([initial_state_np[idx, 0, 0] for idx in load_indices], dtype=float)
    base_q = np.asarray([initial_state_np[idx, 0, 1] for idx in load_indices], dtype=float)

    payload = {
        "generator_indices": generator_indices,
        "load_indices": load_indices,
        "base_load_p": base_p,
        "base_load_q": base_q,
        "keep_buses": np.asarray(keep_buses, dtype=int),
    }
    return network, initial_state_np, payload, component_specs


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
) -> Tuple[np.ndarray, float]:
    """Register simultaneous load steps on every load bus."""

    if len(load_indices) == 0:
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
    return scales, event_time


# ---------------------------------------------------------------------------
# Data generation utilities
# ---------------------------------------------------------------------------
def _dense_voltage_traces(
    simulator: Simulator,
    base_state: np.ndarray,
    dense_times: np.ndarray,
) -> np.ndarray:
    """Evaluate each bus voltage residual network on ``dense_times``."""

    models = simulator._extract_bus_voltage_functions()
    if not models:
        raise RuntimeError("Simulator returned no voltage models; cannot densify voltages")

    dense = []
    t_arr = jnp.asarray(dense_times, dtype=jnp.float64)
    for bus_idx, model in enumerate(models):
        if model is None:
            raise RuntimeError(f"Bus {bus_idx} is missing a voltage residual network")
        base = jnp.asarray(base_state[bus_idx, 0, -2:], dtype=jnp.float64)
        weights = jnp.asarray(model.W_out, dtype=jnp.float64)
        values = model(t_arr, base, weights)
        dense.append(np.asarray(values, dtype=float))
    return np.stack(dense, axis=1)  # (dense_points, n_buses, 2)


def _interpolate_component_states(
    macro_times: np.ndarray,
    macro_states: np.ndarray,
    dense_times: np.ndarray,
    component_specs: List[List[Dict[str, object]]],
    *,
    keep_traces: bool,
) -> Tuple[np.ndarray, List[str], Dict[Tuple[int, int], np.ndarray] | None]:
    """Return maxima of every active component state and optional dense traces."""

    maxima: List[float] = []
    labels: List[str] = []
    traces: Dict[Tuple[int, int], np.ndarray] | None = {} if keep_traces else None

    unique_times, unique_indices = np.unique(macro_times, return_index=True)
    states_unique = macro_states[unique_indices]

    for bus_idx, bus_specs in enumerate(component_specs):
        for comp_idx, spec in enumerate(bus_specs):
            if not spec["active"]:
                continue
            n_states = int(spec["n_states"])
            if n_states == 0:
                continue
            macro_series = states_unique[:, bus_idx, comp_idx, :n_states]
            dense_series = np.empty((dense_times.size, n_states), dtype=float)
            for state_idx in range(n_states):
                dense_series[:, state_idx] = np.interp(
                    dense_times, unique_times, macro_series[:, state_idx]
                )
            maxima.extend(np.max(dense_series, axis=0).tolist())
            names = spec["labels"]
            for label_idx in range(n_states):
                state_name = names[label_idx] if label_idx < len(names) else f"state{label_idx}"
                labels.append(f"Bus {bus_idx} {state_name}")
            if keep_traces and traces is not None:
                traces[(bus_idx, comp_idx)] = dense_series
    maxima_arr = np.asarray(maxima, dtype=float)
    if keep_traces:
        assert traces is not None
    return maxima_arr, labels, traces if keep_traces else None


def simulate_scenarios(
    config: SimulationConfig,
) -> Tuple[List[ScenarioExtrema], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Dict[str, np.ndarray]]:
    """Generate random load scenarios and collect extrema information."""

    print("Building base case 9 network ...")
    base_network, base_state, payload, component_specs = _prepare_case9(
        config.duration,
        config.samples,
        seed=config.seed,
    )
    load_indices = tuple(int(x) for x in payload["load_indices"])

    scenarios: List[ScenarioExtrema] = []

    init_shape = base_state.shape
    feature_labels: List[str] = []
    for bus_idx in range(init_shape[0]):
        for comp_idx in range(init_shape[1]):
            for state_idx in range(init_shape[2]):
                feature_labels.append(
                    f"init[bus={bus_idx},comp={comp_idx},state={state_idx}]"
                )
    feature_labels.extend(f"initial_scale[{idx}]" for idx in range(len(load_indices)))
    feature_labels.extend(f"event_scale[{idx}]" for idx in range(len(load_indices)))
    feature_labels.append("event_time")

    dense_voltage_samples = (config.samples - 1) * config.dense_voltage_factor + 1
    dense_state_samples = (config.samples - 1) * config.dense_state_factor + 1

    print(
        f"Generating {config.num_scenarios} random scenarios with "
        f"{dense_voltage_samples} dense voltage samples and "
        f"{dense_state_samples} interpolated state samples per run ..."
    )

    for scenario_idx in range(config.num_scenarios):
        scenario_seed = config.seed + scenario_idx * 31
        rng_sc = np.random.default_rng(scenario_seed)

        network_copy = copy.deepcopy(base_network)
        simulator = Simulator(network=network_copy, verbose=False)

        initial_state = np.array(base_state, copy=True)
        initial_scales = rng_sc.uniform(
            config.initial_scale_min, config.initial_scale_max, size=len(load_indices)
        )
        for slot, scale in zip(load_indices, initial_scales):
            initial_state[slot, 0, 0] *= scale
            initial_state[slot, 0, 1] *= scale

        base_p = np.asarray([initial_state[idx, 0, 0] for idx in load_indices], dtype=float)
        base_q = np.asarray([initial_state[idx, 0, 1] for idx in load_indices], dtype=float)

        event_scales, event_time = _schedule_random_load_steps(
            simulator,
            base_p,
            base_q,
            load_indices,
            rng_sc,
            t_min=config.event_time_min,
            t_max=config.event_time_max,
            scale_min=config.load_scale_min,
            scale_max=config.load_scale_max,
        )

        print(
            f"Scenario {scenario_idx + 1:02d}: initial load scales"
            f" {initial_scales.round(3)} | event time {event_time:.3f} s"
            f" | event factors {event_scales.round(3)}"
        )

        ini_jax = jnp.asarray(initial_state, dtype=jnp.float64)
        simulator.run(ini_jax, t_final=config.duration, num_points=config.samples)

        macro_times = np.array([entry[0] for entry in simulator.history], dtype=float)
        macro_states = np.stack([entry[1] for entry in simulator.history], axis=0)

        dense_times_voltage = np.linspace(
            0.0, config.duration, dense_voltage_samples, dtype=float
        )
        dense_voltages = _dense_voltage_traces(simulator, initial_state, dense_times_voltage)

        dense_times_states = np.linspace(
            0.0, config.duration, dense_state_samples, dtype=float
        )
        keep_traces = scenario_idx == config.num_scenarios - 1
        state_max, state_labels, dense_traces = _interpolate_component_states(
            macro_times,
            macro_states,
            dense_times_states,
            component_specs,
            keep_traces=keep_traces,
        )

        voltage_max = np.max(dense_voltages, axis=0)

        feature_vec = np.concatenate(
            [
                initial_state.reshape(-1),
                initial_scales.astype(float),
                event_scales.astype(float),
                np.array([event_time], dtype=float),
            ]
        )

        scenarios.append(
            ScenarioExtrema(
                features=feature_vec,
                voltage_max=voltage_max,
                state_max=state_max,
                macro_times=macro_times,
                macro_states=macro_states,
                dense_times=dense_times_voltage,
                dense_state_times=dense_times_states,
                dense_voltages=dense_voltages,
                dense_state_traces=dense_traces,
                initial_scales=initial_scales,
                event_scales=event_scales,
                event_time=event_time,
            )
        )

    voltage_labels = tuple(
        f"Bus {bus_idx} Vmag" if coord == 0 else f"Bus {bus_idx} Vang"
        for bus_idx in range(len(scenarios[0].voltage_max))
        for coord in range(2)
    )
    state_labels = tuple(state_labels)

    return scenarios, voltage_labels, state_labels, tuple(feature_labels), payload


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------
def build_dataset(
    scenarios: Sequence[ScenarioExtrema],
    voltage_labels: Tuple[str, ...],
    state_labels: Tuple[str, ...],
    feature_labels: Tuple[str, ...],
) -> ExtremaDataset:
    """Stack features and targets across scenarios and apply z-score normalisation."""

    feature_matrix = np.stack([sc.features for sc in scenarios], axis=0)
    voltage_matrix = np.stack([sc.voltage_max.reshape(-1) for sc in scenarios], axis=0)
    state_matrix = np.stack([sc.state_max for sc in scenarios], axis=0)
    target_matrix = np.concatenate([voltage_matrix, state_matrix], axis=1)

    feature_mean = feature_matrix.mean(axis=0)
    feature_std = feature_matrix.std(axis=0)
    feature_std[feature_std < 1e-9] = 1.0
    target_mean = target_matrix.mean(axis=0)
    target_std = target_matrix.std(axis=0)
    target_std[target_std < 1e-9] = 1.0

    inputs = jnp.asarray((feature_matrix - feature_mean) / feature_std, dtype=jnp.float64)
    targets = jnp.asarray((target_matrix - target_mean) / target_std, dtype=jnp.float64)

    return ExtremaDataset(
        inputs=inputs,
        targets=targets,
        feature_mean=jnp.asarray(feature_mean, dtype=jnp.float64),
        feature_std=jnp.asarray(feature_std, dtype=jnp.float64),
        target_mean=jnp.asarray(target_mean, dtype=jnp.float64),
        target_std=jnp.asarray(target_std, dtype=jnp.float64),
        voltage_labels=voltage_labels,
        state_labels=state_labels,
        feature_labels=feature_labels,
    )


# ---------------------------------------------------------------------------
# Neural model definition and optimisation
# ---------------------------------------------------------------------------
class ExtremaPredictor(eqx.Module):
    """Deep fully-connected network predicting voltage and state maxima."""

    mlp: eqx.nn.MLP

    def __call__(self, inputs: Array) -> Array:
        return self.mlp(inputs)


def create_model(dataset: ExtremaDataset, config: SimulationConfig, *, key: Array) -> ExtremaPredictor:
    """Initialise the MLP architecture based on dataset dimensionality."""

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
    return ExtremaPredictor(mlp=mlp)


def _loss_fn(model: ExtremaPredictor, inputs: Array, targets: Array) -> Array:
    predictions = jax.vmap(model)(inputs)
    return jnp.mean((predictions - targets) ** 2)


@eqx.filter_jit
def train_step(model: ExtremaPredictor, inputs: Array, targets: Array, lr: float):
    loss, grads = eqx.filter_value_and_grad(_loss_fn)(model, inputs, targets)
    updates = jax.tree_util.tree_map(lambda g: -lr * g, grads)
    model = eqx.apply_updates(model, updates)
    return model, loss


def train_model(config: SimulationConfig, dataset: ExtremaDataset) -> Tuple[ExtremaPredictor, List[float]]:
    """Optimise the predictor using shuffled mini-batches."""

    key = jax.random.PRNGKey(config.seed)
    model = create_model(dataset, config, key=key)

    num_samples = dataset.inputs.shape[0]
    indices = jnp.arange(num_samples)
    history: List[float] = []

    batch_size = min(config.batch_size, num_samples)

    for epoch in range(config.epochs):
        key, shuffle_key = jax.random.split(key)
        perm = jax.random.permutation(shuffle_key, indices)
        inputs = dataset.inputs[perm]
        targets = dataset.targets[perm]

        epoch_losses: List[float] = []
        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            model, loss = train_step(
                model,
                inputs[start:end],
                targets[start:end],
                lr=config.learning_rate,
            )
            epoch_losses.append(float(loss))
        mean_loss = float(np.mean(epoch_losses))
        history.append(mean_loss)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:03d} | mean normalised MSE = {mean_loss:.6f}")

    return model, history


# ---------------------------------------------------------------------------
# Evaluation and visualisation
# ---------------------------------------------------------------------------
def denormalise_targets(dataset: ExtremaDataset, predictions: Array) -> np.ndarray:
    """Convert normalised predictions back to physical units."""

    preds_np = np.asarray(predictions)
    mean_np = np.asarray(dataset.target_mean)
    std_np = np.asarray(dataset.target_std)
    return preds_np * std_np + mean_np


def compare_with_ground_truth(
    dataset: ExtremaDataset,
    model: ExtremaPredictor,
    scenario: ScenarioExtrema,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate the model on ``scenario`` and return denormalised predictions."""

    features_norm = (scenario.features - np.asarray(dataset.feature_mean)) / np.asarray(
        dataset.feature_std
    )
    preds_norm = model(jnp.asarray(features_norm, dtype=jnp.float64))
    preds_denorm = denormalise_targets(dataset, preds_norm)

    true_vector = np.concatenate([
        scenario.voltage_max.reshape(-1),
        scenario.state_max,
    ])
    return preds_denorm, true_vector


def plot_extrema_results(
    scenario: ScenarioExtrema,
    preds_vector: np.ndarray,
    true_vector: np.ndarray,
    dataset: ExtremaDataset,
    voltage_labels: Tuple[str, ...],
    state_labels: Tuple[str, ...],
    generator_indices: Sequence[int],
) -> None:
    """Visualise dense trajectories together with predicted maxima."""

    n_buses = scenario.dense_voltages.shape[1]
    voltage_targets = len(voltage_labels)
    pred_voltage = preds_vector[:voltage_targets].reshape(n_buses, 2)
    true_voltage = true_vector[:voltage_targets].reshape(n_buses, 2)

    plt.figure(figsize=(12, 10))
    plt.subplot(3, 1, 1)
    for bus_idx in range(n_buses):
        plt.plot(
            scenario.dense_times,
            scenario.dense_voltages[:, bus_idx, 0],
            label=f"Bus {bus_idx} |V|",
        )
        plt.axhline(
            pred_voltage[bus_idx, 0],
            color=plt.gca().lines[-1].get_color(),
            linestyle="--",
            alpha=0.6,
        )
        plt.axhline(
            true_voltage[bus_idx, 0],
            color=plt.gca().lines[-1].get_color(),
            linestyle=":",
            alpha=0.5,
        )
    plt.title("Dense voltage magnitudes with predicted maxima")
    plt.ylabel("Voltage [p.u.]")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 2)
    for bus_idx in range(n_buses):
        plt.plot(
            scenario.dense_times,
            scenario.dense_voltages[:, bus_idx, 1],
            label=f"Bus {bus_idx} angle",
        )
        plt.axhline(
            pred_voltage[bus_idx, 1],
            color=plt.gca().lines[-1].get_color(),
            linestyle="--",
            alpha=0.6,
        )
        plt.axhline(
            true_voltage[bus_idx, 1],
            color=plt.gca().lines[-1].get_color(),
            linestyle=":",
            alpha=0.5,
        )
    plt.title("Dense voltage angles with predicted maxima")
    plt.ylabel("Angle [rad]")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    if scenario.dense_state_traces:
        for gen_idx in generator_indices:
            trace = scenario.dense_state_traces.get((gen_idx, 0))
            if trace is None or trace.shape[1] < 2:
                continue
            omega_trace = trace[:, 1]
            plt.plot(scenario.dense_state_times, omega_trace, label=f"Generator {gen_idx} ω")
            try:
                label_index = state_labels.index(f"Bus {gen_idx} omega")
                omega_pred = preds_vector[voltage_targets + label_index]
                omega_true = true_vector[voltage_targets + label_index]
                plt.axhline(omega_pred, color=plt.gca().lines[-1].get_color(), linestyle="--", alpha=0.6)
                plt.axhline(omega_true, color=plt.gca().lines[-1].get_color(), linestyle=":", alpha=0.5)
            except ValueError:
                pass
    plt.title("Interpolated rotor-speed trajectories")
    plt.xlabel("Time [s]")
    plt.ylabel("ω [p.u.]")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig("train_extreme_state_estimator_results.png", dpi=100, bbox_inches="tight")
    plt.close("all")
    print("Plot saved to train_extreme_state_estimator_results.png")

    print("\nSample of true vs predicted maxima:")
    combined_labels = voltage_labels + state_labels
    for label, true_val, pred_val in zip(combined_labels[:10], true_vector[:10], preds_vector[:10]):
        print(f"{label:<25s} true={true_val: .6f} | pred={pred_val: .6f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    jax.config.update("jax_enable_x64", True)
    config = SimulationConfig()

    scenarios, voltage_labels, state_labels, feature_labels, payload = simulate_scenarios(config)

    train_scenarios = scenarios[:-1]
    eval_scenario = scenarios[-1]

    dataset = build_dataset(train_scenarios, voltage_labels, state_labels, feature_labels)
    print(
        f"Dataset contains {dataset.inputs.shape[0]} samples with feature dimension "
        f"{dataset.inputs.shape[1]} and target dimension {dataset.targets.shape[1]}"
    )

    print("\nTraining neural estimator ...")
    model, loss_history = train_model(config, dataset)

    plt.figure(figsize=(6, 4))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Normalised MSE loss")
    plt.title("Training progress")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("train_extreme_state_estimator_loss.png", dpi=100, bbox_inches="tight")
    plt.close("all")
    print("Loss plot saved to train_extreme_state_estimator_loss.png")

    print("\nEvaluating on the held-out scenario ...")
    preds_vector, true_vector = compare_with_ground_truth(dataset, model, eval_scenario)

    generator_buses = tuple(int(x) for x in payload["generator_indices"])

    plot_extrema_results(
        eval_scenario,
        preds_vector,
        true_vector,
        dataset,
        voltage_labels,
        state_labels,
        generator_buses,
    )


if __name__ == "__main__":  # pragma: no cover - tutorial entry point
    main()
