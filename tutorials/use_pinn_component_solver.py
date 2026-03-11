"""Tutorial: Replacing RK4 with a physics-informed neural solver (PINN).

Motivation
==========
Several users asked whether the simulator can employ a physics-informed neural
network (PINN) as the integrator for one of its dynamic components.  This
walkthrough demonstrates the process end to end on a synchronous generator in
the IEEE case 9 system:

1. Generate short simulation snippets with the default diffrax integrator to
   build a training dataset for the generator states and terminal voltages.
2. Train a compact Equinox MLP that predicts the entire trajectory over a macro
   step while respecting the initial condition through a residual connection.
3. Plug the trained model into the simulator by assigning it to the component's
   ``neural_step`` hook and enabling ``neural=True``.
4. Compare the trajectories obtained with the PINN solver against the reference
   diffrax integration to ensure accuracy.

Run this tutorial from the repository root::

    python tutorials/use_pinn_component_solver.py

The code relies on ``jax``, ``equinox``, ``diffrax`` and ``matplotlib``—all of
which are already part of ``requirements.txt``.

The script prints a *component catalogue* right after the simulator is built.
This makes it easy to find the bus/component indices you want to override. For
your own system you can simply copy that pattern, locate the component to
replace in the table, and pass those indices to ``_make_neural_component``.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    duration: float = 0.25
    samples: int = 101
    event_time_min: float = 0.04
    event_time_max: float = 0.12
    load_scale_min: float = 0.7
    load_scale_max: float = 1.4
    scenarios: int = 16
    seed: int = 11


@dataclass
class TrainingConfig:
    hidden_width: int = 256
    hidden_layers: int = 4
    learning_rate: float = 3e-4
    epochs: int = 600
    batch_size: int = 256


@dataclass
class TrajectoryBatch:
    times: Array
    initial_states: Array
    voltages: Array
    targets: Array


# ---------------------------------------------------------------------------
# Case 9 helpers
# ---------------------------------------------------------------------------
def _build_case9(config: SimulationConfig) -> Tuple[Simulator, Array, Dict[str, Array]]:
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

    simulator = Simulator(network=network, verbose=False)
    initial_state = jnp.asarray(initial_state)

    payload = {
        "initial_state": initial_state,
        "generator_indices": generator_indices,
        "load_indices": load_indices,
    }
    return simulator, initial_state, payload


def _describe_component_layout(simulator: Simulator) -> None:
    """Print a compact table showing where each component lives."""

    print("\nComponent catalogue (bus, component -> class [states]):")
    for bus_idx, bus in enumerate(simulator.components):
        for comp_idx, comp in enumerate(bus):
            name = type(comp).__name__
            n_states = getattr(comp, "n_states", 0)
            print(
                f"  bus {bus_idx:2d}, component {comp_idx:2d} -> "
                f"{name} [n_states={n_states}]"
            )
    print(
        "Use the row that matches the component you want to augment when "
        "setting up the neural solver."
    )


def _locate_generator(simulator: Simulator, generator_indices: Sequence[int]) -> Tuple[int, int]:
    for bus_idx in generator_indices:
        for comp_idx, comp in enumerate(simulator.components[bus_idx]):
            if getattr(comp, "n_states", 0) >= 5:
                return bus_idx, comp_idx
    raise RuntimeError("Unable to locate synchronous generator component")


def _random_load_step(
    simulator: Simulator,
    base_state: Array,
    load_indices: Sequence[int],
    *,
    rng: np.random.Generator,
    config: SimulationConfig,
) -> None:
    simulator.event_times.clear()
    simulator.event_occurred.clear()
    simulator.events_components.clear()
    simulator.network_event_times.clear()
    simulator.network_event_occurred.clear()
    simulator.events_network.clear()
    simulator.guard_events.clear()

    scale = rng.uniform(config.load_scale_min, config.load_scale_max)
    t_event = rng.uniform(config.event_time_min, config.event_time_max)
    for load_idx in load_indices:
        base_p = float(base_state[load_idx, 0, 0])
        base_q = float(base_state[load_idx, 0, 1])
        delta_p = base_p * (scale - 1.0)
        delta_q = base_q * (scale - 1.0)
        simulator.add_step_event(
            load_idx,
            indices=(0, 1),
            deltas=(delta_p, delta_q),
            T_event=float(t_event),
            comp_idx=0,
        )


def _collect_generator_trajectories(
    simulator: Simulator,
    base_state: Array,
    payload: Dict[str, Array],
    config: SimulationConfig,
) -> TrajectoryBatch:
    rng = np.random.default_rng(config.seed)
    bus_idx, comp_idx = _locate_generator(simulator, payload["generator_indices"])

    times = jnp.linspace(0.0, config.duration, config.samples)
    trajectories = []
    voltages = []
    initials = []

    for _ in range(config.scenarios):
        _random_load_step(
            simulator,
            base_state,
            payload["load_indices"],
            rng=rng,
            config=config,
        )
        simulator.run(base_state, config.duration, config.samples)
        hist = simulator.history
        states = np.asarray([entry[1] for entry in hist])
        gen_states = states[:, bus_idx, comp_idx, :]
        volt = states[:, bus_idx, 0, -2:]
        trajectories.append(gen_states)
        voltages.append(volt)
        initials.append(gen_states[0])

    return TrajectoryBatch(
        times=times,
        initial_states=jnp.asarray(initials),
        voltages=jnp.asarray(voltages),
        targets=jnp.asarray(trajectories),
    )


# ---------------------------------------------------------------------------
# PINN model
# ---------------------------------------------------------------------------
class GeneratorPINN(eqx.Module):
    mlp: eqx.Module

    def __call__(self, ts: Array, y0: Array, voltage: Array) -> Array:
        t_norm = (ts - ts[0]) / (ts[-1] - ts[0] + 1e-9)
        feat_y0 = jnp.broadcast_to(y0, (ts.shape[0], y0.shape[0]))
        feat_volt = jnp.broadcast_to(voltage, (ts.shape[0], voltage.shape[-1]))
        features = jnp.concatenate([t_norm[:, None], feat_y0, feat_volt], axis=1)
        residual = self.mlp(features)
        return y0 + t_norm[:, None] * residual


def _initialise_model(batch: TrajectoryBatch, train_cfg: TrainingConfig) -> GeneratorPINN:
    key = jax.random.PRNGKey(0)
    mlp = eqx.nn.MLP(
        in_size=1 + batch.initial_states.shape[1] + batch.voltages.shape[-1],
        out_size=batch.initial_states.shape[1],
        width=train_cfg.hidden_width,
        depth=train_cfg.hidden_layers,
        key=key,
        activation=jax.nn.tanh,
        final_activation=lambda x: x,
    )
    return GeneratorPINN(mlp=mlp)


def _prepare_dataset(batch: TrajectoryBatch) -> Tuple[Array, Array, Array, Array]:
    times = batch.times
    y0 = batch.initial_states
    volt = batch.voltages
    targets = batch.targets
    return times, y0, volt, targets


def _train_pinn(
    model: GeneratorPINN,
    times: Array,
    initial_states: Array,
    voltages: Array,
    targets: Array,
    config: TrainingConfig,
) -> GeneratorPINN:
    optimiser = optax.adam(config.learning_rate)
    opt_state = optimiser.init(eqx.filter(model, eqx.is_array))

    def loss_fn(model: GeneratorPINN, idx: Array) -> Array:
        y0 = initial_states[idx]
        volt = voltages[idx]
        target = targets[idx]
        preds = model(times, y0, volt)
        return jnp.mean((preds - target) ** 2)

    value_and_grad = eqx.filter_value_and_grad(loss_fn)

    @eqx.filter_jit
    def step(model, opt_state, idx_batch):
        loss, grads = value_and_grad(model, idx_batch)
        updates, opt_state = optimiser.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    rng = jax.random.PRNGKey(42)
    dataset_size = initial_states.shape[0]
    for epoch in range(1, config.epochs + 1):
        rng, key = jax.random.split(rng)
        perm = jax.random.permutation(key, dataset_size)
        batches = perm.reshape(-1, config.batch_size)
        for batch_idx in batches:
            model, opt_state, loss = step(model, opt_state, batch_idx)
        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | loss = {float(loss):.6e}")
    return model


# ---------------------------------------------------------------------------
# Simulator integration
# ---------------------------------------------------------------------------
def _make_neural_component(
    simulator: Simulator,
    model: GeneratorPINN,
    payload: Dict[str, Array],
) -> Simulator:
    bus_idx, comp_idx = _locate_generator(simulator, payload["generator_indices"])
    component = simulator.components[bus_idx][comp_idx]

    print(
        "Attaching neural solver to bus "
        f"{bus_idx} component {comp_idx} ({type(component).__name__})."
    )

    def neural_step(ts: Array, y0: Array, voltage_fn):
        if voltage_fn:
            volt = voltage_fn(ts, jnp.asarray([y0[-2], y0[-1]]))
        else:
            volt = jnp.column_stack(
                (jnp.full_like(ts, y0[-2]), jnp.full_like(ts, y0[-1]))
            )
        return model(ts, y0, volt)

    new_component = eqx.tree_at(
        lambda c: (c.neural, c.neural_step),
        component,
        (True, neural_step),
    )

    new_components = list(list(bus) for bus in simulator.components)
    new_components[bus_idx][comp_idx] = new_component

    neural_network = eqx.tree_at(lambda net: net.components, simulator.network, new_components)
    return Simulator(network=neural_network, verbose=False)


def _compare_runs(
    baseline: Simulator,
    neural: Simulator,
    base_state: Array,
    payload: Dict[str, Array],
    config: SimulationConfig,
) -> None:
    baseline.run(base_state, config.duration, config.samples)
    neural.run(base_state, config.duration, config.samples)

    times = np.asarray([entry[0] for entry in baseline.history])
    base_states = np.asarray([entry[1] for entry in baseline.history])
    neural_states = np.asarray([entry[1] for entry in neural.history])

    bus_idx, comp_idx = _locate_generator(baseline, payload["generator_indices"])
    ref = base_states[:, bus_idx, comp_idx, :]
    approx = neural_states[:, bus_idx, comp_idx, :]

    plt.figure(figsize=(12, 6))
    for state_idx in range(ref.shape[1]):
        plt.plot(times, ref[:, state_idx], label=f"State {state_idx} (ref)" if state_idx < 2 else None, linestyle="-")
        plt.plot(times, approx[:, state_idx], linestyle="--", label=f"State {state_idx} (PINN)" if state_idx < 2 else None)
    plt.xlabel("Time [s]")
    plt.ylabel("State value")
    plt.title("Synchronous generator states: diffrax vs PINN solver")
    plt.legend(loc="upper right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    jax.config.update("jax_enable_x64", True)
    sim_cfg = SimulationConfig()
    train_cfg = TrainingConfig()

    simulator, base_state, payload = _build_case9(sim_cfg)
    _describe_component_layout(simulator)
    dataset = _collect_generator_trajectories(simulator, base_state, payload, sim_cfg)

    print("Training PINN to emulate synchronous generator macro steps...")
    model = _initialise_model(dataset, train_cfg)
    times, initials, voltages, targets = _prepare_dataset(dataset)
    model = _train_pinn(model, times, initials, voltages, targets, train_cfg)

    print("Wrapping simulator with neural component solver...")
    neural_sim = _make_neural_component(simulator, model, payload)
    _compare_runs(simulator, neural_sim, base_state, payload, sim_cfg)


if __name__ == "__main__":
    main()
