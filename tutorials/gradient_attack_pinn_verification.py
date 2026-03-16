"""Tutorial: Gradient attacks on a PINN surrogate for case 9 trajectories.

Question
========
Can a physics-informed neural network (PINN) that sees the pre-event state and
load multipliers reproduce the full one-second post-contingency trajectory, and
how resilient is it to adversarial load scalings?  This tutorial answers the
question by:

1. Building the IEEE case 9 simulator with a simultaneous load-step event.
2. Generating differentiable training data where the multistep solver supplies
the reference trajectories after the disturbance.
3. Training a compact PINN surrogate that maps ``(time, initial conditions)`` to
vectorised bus-state solutions over the one-second horizon.
4. Launching a gradient-based "attack" that adjusts the load multipliers to
maximise the discrepancy between the PINN and the multistep solver, providing a
verification workflow for the neural surrogate.

Run the tutorial from the repository root::

    python tutorials/gradient_attack_pinn_verification.py

The script depends only on packages already declared in ``requirements.txt``
(``jax[cpu]``, ``equinox``, ``diffrax``, ``numpy`` and ``matplotlib``).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass
from typing import Callable, Tuple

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
    """Collects horizon, resolution, and event settings for the case study."""

    duration: float = 1.0
    samples: int = 201
    event_time: float = 0.12
    scale_min: float = 0.7
    scale_max: float = 1.3
    seed: int = 0


@dataclass
class TrainingConfig:
    """Hyper-parameters for fitting the PINN surrogate."""

    scenarios: int = 6
    steps: int = 350
    learning_rate: float = 3e-3
    width: int = 128
    depth: int = 3
    seed: int = 0


@dataclass
class AttackConfig:
    """Controls the gradient-based discrepancy search."""

    steps: int = 35
    learning_rate: float = 0.18


@dataclass
class Case9Context:
    """Aggregates simulator artefacts for reuse throughout the tutorial."""

    runner: Callable[[Array], Tuple]
    deltas_template: Array
    scale_ids: Array
    base_state: Array
    generator_indices: Array
    load_indices: Array
    post_indices: Array
    post_offsets: Array
    initial_flat: Array
    state_shape: Tuple[int, ...]


@dataclass
class TrainingDataset:
    inputs: Array
    targets: Array
    feature_mean: Array
    feature_std: Array
    target_mean: Array
    target_std: Array


# ---------------------------------------------------------------------------
# Case 9 helpers
# ---------------------------------------------------------------------------
def _build_case9(config: SimulationConfig) -> Tuple[Simulator, Array, dict]:
    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net,
        seed=config.seed,
        duration=config.duration,
        num_points=config.samples,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(bus) for bus in net.gen.bus.to_numpy()]
    load_buses = [int(bus) for bus in net.load.bus.to_numpy()]

    generator_indices = tuple(keep_map[bus] for bus in gen_buses)
    load_indices = tuple(keep_map[bus] for bus in load_buses)

    simulator = Simulator(network=network, verbose=False, voltage_residual_solver="scan_newton")
    initial_state = jnp.asarray(initial_state)

    payload = {
        "initial_state": initial_state,
        "generator_indices": jnp.asarray(generator_indices, dtype=jnp.int32),
        "load_indices": jnp.asarray(load_indices, dtype=jnp.int32),
    }
    return simulator, initial_state, payload


def _prepare_event_schedule(
    simulator: Simulator,
    base_state: Array,
    load_indices: Array,
    *,
    config: SimulationConfig,
) -> Tuple[Tuple[Array, ...], Array]:
    """Register load-step events and return the arrays consumed by ``_run_scan``."""

    simulator.event_times.clear()
    simulator.event_occurred.clear()
    simulator.events_components.clear()
    simulator.network_event_times.clear()
    simulator.network_event_occurred.clear()
    simulator.events_network.clear()
    simulator.guard_events.clear()

    for load_idx in load_indices:
        base_p = float(base_state[load_idx, 0, 0])
        base_q = float(base_state[load_idx, 0, 1])
        simulator.add_step_event(
            load_idx,
            indices=(0, 1),
            deltas=(base_p, base_q),
            T_event=config.event_time,
            comp_idx=0,
        )

    schedule = simulator.prepare_events(config.duration, config.samples)
    return schedule, simulator.events_components


def _build_scale_ids(schedule: Tuple[Array, ...], load_indices: Array) -> Array:
    """Return an integer matrix mapping each event slot to a load index."""

    buses = np.asarray(schedule[1])
    masks = np.asarray(schedule[5])
    lookup = {int(bus): idx for idx, bus in enumerate(load_indices)}
    scale_ids = np.full(buses.shape, -1, dtype=np.int32)

    for step in range(buses.shape[0]):
        for slot in range(buses.shape[1]):
            if not masks[step, slot]:
                continue
            bus = int(buses[step, slot])
            load_idx = lookup.get(bus)
            if load_idx is None:
                continue
            scale_ids[step, slot] = load_idx
    return jnp.asarray(scale_ids, dtype=jnp.int32)


def _compile_runner(
    simulator: Simulator,
    schedule: Tuple[Array, ...],
    config: SimulationConfig,
    base_state: Array,
) -> Callable[[Array], Tuple]:
    """Compile ``Simulator._run_scan`` and expose it as a pure JAX function."""

    dts, buses, comps, idxs, deltas, masks, ni, nj, dG, dB, masks_net = schedule
    run_jit = eqx.filter_jit(simulator._run_scan)

    def run_with_deltas(deltas_override: Array):
        return run_jit(
            base_state,
            dts,
            buses,
            comps,
            idxs,
            deltas_override,
            masks,
            ni,
            nj,
            dG,
            dB,
            masks_net,
            config.duration,
            config.samples,
        )

    return run_with_deltas


def make_context(config: SimulationConfig) -> Case9Context:
    """Initialise the simulator, compile the runner, and cache static metadata."""

    simulator, base_state, payload = _build_case9(config)
    schedule, _ = _prepare_event_schedule(
        simulator,
        base_state,
        payload["load_indices"],
        config=config,
    )
    scale_ids = _build_scale_ids(schedule, payload["load_indices"])
    runner = _compile_runner(simulator, schedule, config, base_state)

    # Run a baseline pass (unity scales) to capture time grids and state shapes.
    zero_deltas = jnp.zeros_like(schedule[4])
    _, _, hist, *_ = runner(zero_deltas)
    time_grid = jnp.asarray(hist[0]).reshape(-1)
    state_grid = jnp.asarray(hist[1])[:, -1, :, 0, :]

    offsets = np.asarray(time_grid) - config.event_time
    post_indices = np.flatnonzero(offsets >= 0.0)
    if post_indices.size == 0:
        raise RuntimeError("No samples captured after the event; increase the horizon")
    pre_idx = max(int(post_indices[0]) - 1, 0)
    pre_event_state = jnp.asarray(state_grid[pre_idx], dtype=jnp.float32)
    post_offsets = time_grid[post_indices] - time_grid[post_indices[0]]

    context = Case9Context(
        runner=runner,
        deltas_template=jnp.asarray(schedule[4]),
        scale_ids=scale_ids,
        base_state=base_state,
        generator_indices=payload["generator_indices"],
        load_indices=payload["load_indices"],
        post_indices=jnp.asarray(post_indices, dtype=jnp.int32),
        post_offsets=jnp.asarray(post_offsets, dtype=jnp.float32),
        initial_flat=pre_event_state.reshape(-1),
        state_shape=tuple(state_grid.shape[1:]),
    )
    return context


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def _scale_matrix(context: Case9Context, scales: Array) -> Array:
    idx_clipped = jnp.clip(context.scale_ids, 0, scales.shape[0] - 1)
    gathered = jnp.take(scales, idx_clipped)
    return jnp.where(context.scale_ids >= 0, gathered, 1.0)


def run_simulation(context: Case9Context, scales: Array) -> Tuple[Array, Array]:
    """Execute the compiled simulator for the provided load multipliers."""

    scale_matrix = _scale_matrix(context, scales)
    deltas = context.deltas_template * (scale_matrix - 1.0)
    _, _, hist, *_ = context.runner(deltas)
    times = jnp.asarray(hist[0]).reshape(-1)
    states = jnp.asarray(hist[1])[:, -1, :, 0, :]
    return times, states


def _make_feature_matrix(context: Case9Context, offsets: Array, scales: Array) -> Array:
    initial = context.initial_flat.astype(jnp.float32)
    scales = scales.astype(jnp.float32)
    initial_aug = jnp.concatenate([initial, scales])
    repeated = jnp.broadcast_to(initial_aug, (offsets.shape[0], initial_aug.shape[0]))
    return jnp.concatenate([offsets[:, None], repeated], axis=1)


def build_training_dataset(
    context: Case9Context,
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
) -> TrainingDataset:
    """Simulate random load steps and package inputs/targets for the PINN."""

    key = jax.random.PRNGKey(train_config.seed)
    feature_rows: list[Array] = []
    target_rows: list[Array] = []

    for scenario in range(train_config.scenarios):
        key, subkey = jax.random.split(key)
        scales = jax.random.uniform(
            subkey,
            (context.load_indices.shape[0],),
            minval=sim_config.scale_min,
            maxval=sim_config.scale_max,
            dtype=jnp.float32,
        )
        times, states = run_simulation(context, scales)
        post_states = jnp.take(states, context.post_indices, axis=0)
        features = _make_feature_matrix(context, context.post_offsets, scales)
        feature_rows.append(features)
        target_rows.append(post_states.reshape(post_states.shape[0], -1))
        print(
            f"Scenario {scenario + 1:02d}: sampled load scales "
            f"in [{float(scales.min()):.3f}, {float(scales.max()):.3f}]"
        )

    if not feature_rows:
        raise RuntimeError("No training scenarios generated; adjust configuration")

    inputs = jnp.concatenate(feature_rows, axis=0)
    targets = jnp.concatenate(target_rows, axis=0)

    feature_mean = inputs.mean(axis=0)
    feature_std = inputs.std(axis=0)
    feature_std = jnp.where(feature_std < 1e-6, 1.0, feature_std)

    target_mean = targets.mean(axis=0)
    target_std = targets.std(axis=0)
    target_std = jnp.where(target_std < 1e-6, 1.0, target_std)

    inputs = (inputs - feature_mean) / feature_std
    targets = (targets - target_mean) / target_std

    dataset = TrainingDataset(
        inputs=inputs.astype(jnp.float32),
        targets=targets.astype(jnp.float32),
        feature_mean=feature_mean.astype(jnp.float32),
        feature_std=feature_std.astype(jnp.float32),
        target_mean=target_mean.astype(jnp.float32),
        target_std=target_std.astype(jnp.float32),
    )
    return dataset


# ---------------------------------------------------------------------------
# PINN model and optimisation
# ---------------------------------------------------------------------------
class TrajectoryPINN(eqx.Module):
    """Fully connected PINN surrogate that outputs flattened state trajectories."""

    mlp: eqx.nn.MLP

    def __call__(self, inputs: Array) -> Array:
        return self.mlp(inputs)


def create_model(dataset: TrainingDataset, config: TrainingConfig, *, key: Array) -> TrajectoryPINN:
    input_dim = int(dataset.feature_mean.shape[0])
    output_dim = int(dataset.target_mean.shape[0])
    mlp = eqx.nn.MLP(
        in_size=input_dim,
        out_size=output_dim,
        width_size=config.width,
        depth=config.depth,
        activation=jax.nn.swish,
        final_activation=lambda x: x,
        key=key,
    )
    return TrajectoryPINN(mlp=mlp)


def _loss_fn(model: TrajectoryPINN, inputs: Array, targets: Array) -> Array:
    predictions = jax.vmap(model)(inputs)
    return jnp.mean((predictions - targets) ** 2)


@eqx.filter_jit
def train_step(model: TrajectoryPINN, inputs: Array, targets: Array, lr: float):
    loss, grads = eqx.filter_value_and_grad(_loss_fn)(model, inputs, targets)
    updates = jax.tree_util.tree_map(lambda g: -lr * g, grads)
    model = eqx.apply_updates(model, updates)
    return model, loss


def train_model(dataset: TrainingDataset, config: TrainingConfig) -> Tuple[TrajectoryPINN, list[float]]:
    key = jax.random.PRNGKey(config.seed)
    model = create_model(dataset, config, key=key)
    history: list[float] = []

    for step in range(config.steps):
        model, loss = train_step(model, dataset.inputs, dataset.targets, config.learning_rate)
        history.append(float(loss))
        if (step + 1) % 50 == 0:
            print(f"Training step {step + 1:03d}: MSE = {float(loss):.6f}")

    return model, history


def denormalise_targets(dataset: TrainingDataset, values: Array) -> Array:
    return values * dataset.target_std + dataset.target_mean


def normalise_features(dataset: TrainingDataset, features: Array) -> Array:
    return (features - dataset.feature_mean) / dataset.feature_std


# ---------------------------------------------------------------------------
# Gradient attack utilities
# ---------------------------------------------------------------------------
def predict_pinn(
    model: TrajectoryPINN,
    dataset: TrainingDataset,
    context: Case9Context,
    scales: Array,
) -> Array:
    features = _make_feature_matrix(context, context.post_offsets, scales)
    inputs = normalise_features(dataset, features)
    predictions = jax.vmap(model)(inputs)
    return denormalise_targets(dataset, predictions)


def simulator_targets(context: Case9Context, scales: Array) -> Array:
    _, states = run_simulation(context, scales)
    post_states = jnp.take(states, context.post_indices, axis=0)
    return post_states.reshape(post_states.shape[0], -1)


def discrepancy_objective(
    model: TrajectoryPINN,
    dataset: TrainingDataset,
    context: Case9Context,
    scales: Array,
) -> Array:
    pinn_flat = predict_pinn(model, dataset, context, scales)
    sim_flat = simulator_targets(context, scales)
    diff = pinn_flat - sim_flat
    return jnp.sqrt(jnp.mean(diff**2))


def run_gradient_attack(
    model: TrajectoryPINN,
    dataset: TrainingDataset,
    context: Case9Context,
    sim_config: SimulationConfig,
    attack_config: AttackConfig,
) -> Tuple[Array, Array]:
    scales = jnp.ones((context.load_indices.shape[0],), dtype=jnp.float32)
    bounds = (sim_config.scale_min, sim_config.scale_max)
    value_and_grad = jax.value_and_grad(
        lambda s: discrepancy_objective(model, dataset, context, s)
    )
    trace: list[float] = []

    for step in range(attack_config.steps):
        value, grad = value_and_grad(scales)
        trace.append(float(value))
        scales = scales + attack_config.learning_rate * grad
        scales = jnp.clip(scales, bounds[0], bounds[1])
        print(
            f"Attack step {step + 1:02d}: discrepancy = {float(value):.6f}, "
            f"min scale = {float(scales.min()):.3f}, max scale = {float(scales.max()):.3f}"
        )

    return scales, jnp.asarray(trace)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------
def _reshape_states(context: Case9Context, flat_values: Array) -> Array:
    return flat_values.reshape(flat_values.shape[0], *context.state_shape)


def plot_results(
    context: Case9Context,
    dataset: TrainingDataset,
    model: TrajectoryPINN,
    scales: Array,
    attack_trace: Array,
) -> None:
    predictions = predict_pinn(model, dataset, context, scales)
    targets = simulator_targets(context, scales)

    pred_states = np.asarray(_reshape_states(context, predictions))
    true_states = np.asarray(_reshape_states(context, targets))

    generator_indices = [int(x) for x in np.asarray(context.generator_indices)]
    omegas_pred = pred_states[:, generator_indices, 1]
    omegas_true = true_states[:, generator_indices, 1]

    time_axis = np.asarray(context.post_offsets)
    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    for idx, bus in enumerate(generator_indices):
        plt.plot(time_axis, omegas_true[:, idx], label=f"True ω (bus {int(bus)})")
        plt.plot(
            time_axis,
            omegas_pred[:, idx],
            linestyle="--",
            label=f"PINN ω (bus {int(bus)})",
        )
    plt.xlabel("Time after event [s]")
    plt.ylabel("Rotor-speed deviation [p.u.]")
    plt.title("PINN vs. multistep trajectories")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(np.asarray(attack_trace), marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("RMS discrepancy [p.u.]")
    plt.title("Gradient-attack progress")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    diff = np.abs(pred_states - true_states)
    print(
        f"Final attack discrepancy: RMS = {float(attack_trace[-1]):.6f} p.u., "
        f"max |Δ| = {float(diff.max()):.6f} p.u."
    )
    print("Adversarial load scales:", np.asarray(scales))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    sim_config = SimulationConfig()
    train_config = TrainingConfig()
    attack_config = AttackConfig()

    print("Building simulator context ...")
    context = make_context(sim_config)
    print(
        f"Captured {int(context.post_indices.shape[0])} samples after the event "
        f"with state shape {context.state_shape}."
    )

    print("\nCollecting multistep reference trajectories ...")
    dataset = build_training_dataset(context, sim_config, train_config)
    print(
        f"Dataset assembled with {int(dataset.inputs.shape[0])} feature/target pairs "
        f"of dimension {int(dataset.inputs.shape[1])} → {int(dataset.targets.shape[1])}."
    )

    print("\nTraining the PINN surrogate ...")
    model, loss_history = train_model(dataset, train_config)
    print(
        f"Training finished. Final MSE = {loss_history[-1]:.6f}, "
        f"best MSE = {min(loss_history):.6f}."
    )

    print("\nRunning gradient attack to find largest discrepancy ...")
    scales, attack_trace = run_gradient_attack(
        model, dataset, context, sim_config, attack_config
    )

    print("\nVisualising trajectories and attack progress ...")
    plot_results(context, dataset, model, scales, attack_trace)


if __name__ == "__main__":
    main()
