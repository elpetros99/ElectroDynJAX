"""Tutorial: Gradient-searching load steps for peak frequency violations.

Question
========
Can we embed the differentiable IEEE case 9 simulator inside a gradient-based
outer loop to find the load step that maximises rotor-speed violations over a 1
second horizon?  This tutorial answers the question with a fully working
example.  We:

1. Build the reduced case 9 network and set up a simultaneous load step across
   every demand bus.
2. Wrap the simulator's compiled scan core in a differentiable function whose
   inputs are the per-load scaling factors applied at the disturbance time.
3. Optimise those scales with vanilla gradient ascent to maximise the peak
   absolute generator frequency deviation.
4. Visualise both the optimisation progress and the resulting trajectories so
   newcomers can adapt the workflow to their own studies.

Run the tutorial from the repository root::

    python tutorials/search_max_frequency_violation.py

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
class OptimisationConfig:
    """Controls the load-step search and simulation horizon."""

    duration: float = 1.0
    samples: int = 401
    event_time: float = 0.12
    learning_rate: float = 0.35
    iterations: int = 35
    scale_min: float = 0.5
    scale_max: float = 1.6
    seed: int = 17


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
def _build_case9(config: OptimisationConfig) -> Tuple[Simulator, Array, Dict[str, Array]]:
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

    # "scan_newton" uses lax.scan (fixed iterations) instead of lax.while_loop
    # so that jax.grad can differentiate through the voltage Newton solver.
    simulator = Simulator(network=network, verbose=False,
                          voltage_residual_solver="scan_newton")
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
    config: OptimisationConfig,
) -> Tuple[Tuple[Array, ...], Array]:
    """Register a canonical load step and return the arrays consumed by ``_run_scan``."""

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
    config: OptimisationConfig,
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


def make_context(config: OptimisationConfig) -> Case9Context:
    simulator, base_state, payload = _build_case9(config)
    schedule, _ = _prepare_event_schedule(
        simulator,
        base_state,
        payload["load_indices"],
        config=config,
    )
    scale_ids = _build_scale_ids(schedule, payload["load_indices"])
    runner = _compile_runner(simulator, schedule, config, base_state)
    context = Case9Context(
        base_state=base_state,
        generator_indices=payload["generator_indices"],
        load_indices=payload["load_indices"],
        deltas_template=jnp.asarray(schedule[4]),
        scale_ids=scale_ids,
        runner=runner,
    )
    return context


# ---------------------------------------------------------------------------
# Differentiable objective
# ---------------------------------------------------------------------------
def _scale_matrix(context: Case9Context, scales: Array) -> Array:
    idx_clipped = jnp.clip(context.scale_ids, 0, scales.shape[0] - 1)
    gathered = jnp.take(scales, idx_clipped)
    return jnp.where(context.scale_ids >= 0, gathered, 1.0)


def _max_frequency_deviation(context: Case9Context, scales: Array) -> Array:
    scale_matrix = _scale_matrix(context, scales)
    deltas = context.deltas_template * (scale_matrix - 1.0)
    _, _, hist, *_ = context.runner(deltas)
    y_hist = hist[1]
    collocation = y_hist[:, -1, :, 0, :]
    gen_slots = jnp.asarray(context.generator_indices, dtype=jnp.int32)
    omegas = jnp.take(collocation[..., 1], gen_slots, axis=1)
    initial = jnp.take(context.base_state[:, 0, 1], gen_slots, axis=0)
    omegas = jnp.vstack([initial[None, :], omegas])
    return jnp.max(jnp.abs(omegas))


# ---------------------------------------------------------------------------
# Optimisation and visualisation
# ---------------------------------------------------------------------------
def optimise_load_steps(
    context: Case9Context,
    config: OptimisationConfig,
) -> Tuple[Array, Array, Array, Array]:
    scales = jnp.ones((context.load_indices.shape[0],), dtype=jnp.float64)
    trace: list[float] = []

    objective = lambda s: _max_frequency_deviation(context, s)
    value_and_grad = jax.value_and_grad(objective)

    best_scales = scales
    for iteration in range(config.iterations):
        value, grad = value_and_grad(scales)
        # Stop if simulation diverged (NaN from near-collapse conditions)
        if jnp.isnan(value) or jnp.any(jnp.isnan(grad)):
            print(f"Iteration {iteration + 1:2d}: simulation diverged, stopping early.")
            break
        trace.append(float(value))
        scales = scales + config.learning_rate * grad
        scales = jnp.clip(scales, config.scale_min, config.scale_max)
        best_scales = scales
        print(
            f"Iteration {iteration + 1:2d}: peak |omega| = {float(value):.5f} p.u., "
            f"min scale = {float(scales.min()):.3f}, max scale = {float(scales.max()):.3f}"
        )
    scales = best_scales

    scale_matrix = _scale_matrix(context, scales)
    deltas = context.deltas_template * (scale_matrix - 1.0)
    _, _, hist, *_ = context.runner(deltas)
    times = np.asarray(hist[0]).reshape(-1)
    states = np.asarray(hist[1])[:, -1, :, 0, :]
    omegas = states[:, context.generator_indices, 1]
    return scales, np.asarray(trace), omegas, times


def plot_results(
    context: Case9Context,
    config: OptimisationConfig,
    scales: Array,
    trace: Array,
    omegas: Array,
    times: Array,
) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(trace, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Peak |omega| [p.u.]")
    plt.title("Gradient-ascent progress")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for gen_idx, bus_idx in enumerate(context.generator_indices):
        plt.plot(times, omegas[:, gen_idx], label=f"Bus {int(bus_idx)}")
    plt.xlabel("Time [s]")
    plt.ylabel("Rotor-speed deviation [p.u.]")
    plt.title("Resulting generator frequencies")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    load_base = context.base_state[context.load_indices, 0, 0]
    load_final = load_base * scales
    for idx, (base, scale, final) in enumerate(zip(load_base, scales, load_final)):
        print(
            f"Load {idx + 1}: base P = {float(base):.3f} p.u., scale = {float(scale):.3f}, "
            f"post-step P = {float(final):.3f} p.u."
        )

    plt.savefig("search_max_frequency_violation_results.png", dpi=100, bbox_inches="tight")
    plt.close("all")
    print("Plot saved to search_max_frequency_violation_results.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    jax.config.update("jax_enable_x64", True)
    config = OptimisationConfig()
    context = make_context(config)

    print("Running gradient ascent to maximise peak frequency deviation...")
    scales, trace, omegas, times = optimise_load_steps(context, config)
    plot_results(context, config, scales, trace, omegas, times)


if __name__ == "__main__":
    main()
