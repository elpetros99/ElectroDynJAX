"""Tutorial: Identify unknown case 9 load multipliers with differentiable simulation.

Question
========
How can we use the differentiable IEEE case 9 simulator to recover the size of an
unknown load disturbance from sparse trajectory measurements?  This tutorial
presents an end-to-end gradient-based identification workflow:

1. Build the reduced case 9 network, register a simultaneous step across all
   loads, and compile the simulator's JAX scan core once.
2. Generate "measured" rotor-speed trajectories by simulating the ground-truth
   load multipliers and adding a small amount of observation noise.
3. Treat the load multipliers as differentiable parameters, run the simulator in
   the inner loop, and minimise the mean-squared error between simulated and
   measured rotor speeds via vanilla gradient descent.
4. Visualise the identification progress and compare the recovered multipliers
   with the ground-truth values to demonstrate how to repurpose the simulator
   for inverse problems.

Run the tutorial from the repository root::

    python tutorials/identify_case9_load_profile.py

The script depends only on the packages declared in ``requirements.txt``:
``jax[cpu]``, ``equinox``, ``diffrax``, ``matplotlib`` and ``numpy``.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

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
class IdentificationConfig:
    """Controls the simulation, measurement, and optimisation settings."""

    duration: float = 0.8
    samples: int = 321
    event_time: float = 0.12
    measurement_noise: float = 5e-4
    learning_rate: float = 0.4
    iterations: int = 45
    seed: int = 11


@dataclass
class Case9Context:
    base_state: Array
    generator_indices: Array
    load_indices: Array
    deltas_template: Array
    scale_ids: Array
    runner: Callable[[Array], Tuple]


# ---------------------------------------------------------------------------
# Case 9 helpers
# ---------------------------------------------------------------------------
def _build_case9(config: IdentificationConfig) -> Tuple[Simulator, Array, Dict[str, Array]]:
    """Return a simulator, the base state, and generator/load index arrays."""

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
    load_indices: Sequence[int],
    *,
    config: IdentificationConfig,
) -> Tuple[Array, ...]:
    """Register a canonical load step and return arrays consumed by ``_run_scan``."""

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
    return schedule


def _build_scale_ids(
    schedule: Tuple[Array, ...],
    load_indices: Sequence[int],
) -> Array:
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
    return jnp.asarray(scale_ids)


def _compile_runner(
    simulator: Simulator,
    schedule: Tuple[Array, ...],
    config: IdentificationConfig,
    base_state: Array,
) -> Callable[[Array], Tuple]:
    """JIT-compile ``Simulator._run_scan`` and expose it as a pure JAX function.

    We use ``eqx.filter_jit`` rather than AOT ``.lower().compile()`` so that
    JAX transformations such as ``jax.grad`` can still trace through the
    function.  AOT-compiled callables are opaque to the autodiff machinery
    and would raise a ``TypeError`` when a ``Tracer`` is passed in.
    """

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


# ---------------------------------------------------------------------------
# Identification helpers
# ---------------------------------------------------------------------------
def _scale_matrix(scale_ids: Array, multipliers: Array) -> Array:
    """Return a matrix matching ``deltas_template`` with per-slot multipliers."""

    idx_clipped = jnp.clip(scale_ids, 0, multipliers.shape[0] - 1)
    gathered = jnp.take(multipliers, idx_clipped)
    return jnp.where(scale_ids >= 0, gathered, 1.0)


def _deltas_from_multipliers(template: Array, scale_matrix: Array) -> Array:
    """Convert a scale matrix into event deltas compatible with ``_run_scan``."""

    return template * (scale_matrix - 1.0)


def _simulate_with_multipliers(ctx: Case9Context, multipliers: Array) -> Tuple[Array, ...]:
    """Run the simulator with the provided load multipliers."""

    scale_matrix = _scale_matrix(ctx.scale_ids, multipliers)
    deltas_override = _deltas_from_multipliers(ctx.deltas_template, scale_matrix)
    return ctx.runner(deltas_override)


def _omega_trajectories(ctx: Case9Context, outputs: Tuple[Array, ...]) -> Tuple[Array, Array]:
    """Return time samples and rotor-speed histories for all generators."""

    _, _, hist, *_ = outputs
    times = jnp.asarray(hist[0]).reshape(-1)
    y_hist = hist[1]
    collocation = y_hist[:, -1, :, 0, :]
    gen_slots = jnp.asarray(ctx.generator_indices, dtype=jnp.int32)
    omegas = jnp.take(collocation[..., 1], gen_slots, axis=1)
    initial = jnp.take(ctx.base_state[:, 0, 1], gen_slots, axis=0)
    omegas = jnp.vstack([initial[None, :], omegas])
    times = jnp.concatenate([jnp.asarray([0.0], dtype=times.dtype), times])
    return times, omegas


def _generate_measurements(
    ctx: Case9Context,
    multipliers: Array,
    noise: float,
    key: jax.Array,
) -> Tuple[Array, Array]:
    """Simulate the ground truth multipliers and add Gaussian noise."""

    outputs = _simulate_with_multipliers(ctx, multipliers)
    times, omegas = _omega_trajectories(ctx, outputs)
    noisy = omegas + noise * jax.random.normal(key, omegas.shape)
    return times, noisy


def _loss(ctx: Case9Context, target_traces: Array, multipliers: Array) -> Array:
    """Mean-squared error between simulated and target rotor speeds."""

    outputs = _simulate_with_multipliers(ctx, multipliers)
    _, preds = _omega_trajectories(ctx, outputs)
    return jnp.mean((preds - target_traces) ** 2)


def identify_load_multipliers(config: IdentificationConfig) -> None:
    """End-to-end identification demo with gradient descent."""

    simulator, base_state, payload = _build_case9(config)
    schedule = _prepare_event_schedule(
        simulator,
        base_state,
        payload["load_indices"],
        config=config,
    )
    scale_ids = _build_scale_ids(schedule, payload["load_indices"])
    runner = _compile_runner(simulator, schedule, config, base_state)

    ctx = Case9Context(
        base_state=base_state,
        generator_indices=payload["generator_indices"],
        load_indices=payload["load_indices"],
        deltas_template=jnp.asarray(schedule[4]),
        scale_ids=scale_ids,
        runner=runner,
    )

    key = jax.random.PRNGKey(config.seed)
    key, mult_key, noise_key = jax.random.split(key, 3)
    true_multipliers = jnp.asarray(
        1.2 + 0.3 * jax.random.uniform(mult_key, (len(ctx.load_indices),))
    )
    time_axis, measurements = _generate_measurements(
        ctx, true_multipliers, config.measurement_noise, noise_key
    )

    current = jnp.ones_like(true_multipliers)
    losses = []
    grad_fn = eqx.filter_grad(lambda mults: _loss(ctx, measurements, mults))

    for step in range(config.iterations):
        grad = grad_fn(current)
        current = current - config.learning_rate * grad
        loss_value = _loss(ctx, measurements, current)
        losses.append(float(loss_value))
        print(
            "Step {step:02d}: loss={loss:.6e}, multipliers={values}".format(
                step=step,
                loss=float(loss_value),
                values=np.array2string(np.asarray(current), precision=3),
            ),
            flush=True,
        )

    _plot_results(
        config,
        ctx,
        true_multipliers,
        current,
        losses,
        time_axis,
        measurements,
    )


def _plot_results(
    config: IdentificationConfig,
    ctx: Case9Context,
    true_multipliers: Array,
    recovered: Array,
    losses,
    time_axis: Array,
    measurements: Array,
) -> None:
    """Visualise optimisation progress and compare trajectories."""

    outputs = _simulate_with_multipliers(ctx, recovered)
    times, omegas = _omega_trajectories(ctx, outputs)

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 12))

    ax0.plot(losses, marker="o")
    ax0.set_title("Identification loss")
    ax0.set_xlabel("Iteration")
    ax0.set_ylabel("MSE")

    time_np = np.asarray(time_axis)
    sim_time = np.asarray(times)
    for idx in range(omegas.shape[1]):
        ax1.plot(
            time_np,
            measurements[:, idx],
            label=f"Generator {idx} measurements",
            linestyle="--",
        )
        ax1.plot(sim_time, np.asarray(omegas[:, idx]), label=f"Generator {idx} simulated")
    ax1.set_title("Rotor-speed trajectories")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Omega deviation [pu]")
    ax1.legend(loc="upper right", fontsize="small")

    width = 0.35
    positions = np.arange(len(true_multipliers))
    ax2.bar(positions - width / 2, np.asarray(true_multipliers), width=width, label="Ground truth")
    ax2.bar(positions + width / 2, np.asarray(recovered), width=width, label="Recovered")
    ax2.set_title("Load multipliers")
    ax2.set_xlabel("Load index")
    ax2.set_ylabel("Multiplier [pu]")
    ax2.legend()

    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    config = IdentificationConfig()
    identify_load_multipliers(config)


if __name__ == "__main__":
    main()
