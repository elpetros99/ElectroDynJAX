"""Benchmark the case-9 line-current guard with explicit timing breakdowns."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Sequence, Tuple

if __package__ is None or __package__ == "":  # pragma: no cover - script entry point
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import matplotlib.pyplot as plt

from time_domain_differentiable.cli.main_clean_rpnn import build_case9
from time_domain_differentiable.simulation import Simulator, _run_guard_loop
from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()


@dataclass
class GuardTimingAttempt:
    """Per-attempt timing, span, and retention information."""

    attempt_index: int
    segment_start: float
    segment_stop: float
    steps_integrated: int
    steps_retained: int
    compile_time: float
    compile_invocations: int
    execution_time: float
    execution_invocations: int
    scheduling_time: float
    guard_detection_time: float
    guard_triggered: bool
    guard_event_time: float | None


@dataclass
class GuardTimingMetrics:
    """Timing summary returned by :func:`measure_case9_guard_timing`."""

    compile_time: float
    compile_invocations: int
    execution_time: float
    execution_invocations: int
    scheduling_time: float
    guard_detection_time: float
    guard_triggered: bool
    guard_event_time: float | None
    line: Tuple[int, int]
    limit: float
    attempts: tuple[GuardTimingAttempt, ...]
    steps_requested: int
    waveforms: "GuardWaveforms | None" = None


@dataclass
class GuardWaveforms:
    """Waveform snapshots captured from a guard timing run."""

    trajectory_times: np.ndarray
    state_trajectory: np.ndarray
    net_current_trajectory: np.ndarray
    component_current_trajectory: np.ndarray
    voltage_times: np.ndarray
    voltage_trajectory: np.ndarray
    synchronous_slots: tuple[tuple[int, int, int], ...]


def _block_until_ready(tree):
    """Ensure the entire PyTree has finished executing on device."""

    for leaf in jtu.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def _largest_branch_current(G: np.ndarray, B: np.ndarray, voltages: np.ndarray) -> tuple[int, int, float]:
    """Return the line with the largest current magnitude."""

    nb = G.shape[0]
    max_pair = (0, 0)
    max_current = 0.0
    complex_volt = voltages[:, 0] * np.exp(1j * voltages[:, 1])
    for i in range(nb):
        for j in range(i + 1, nb):
            y_ij = complex(G[i, j], B[i, j])
            if abs(y_ij) < 1e-9:
                continue
            current = y_ij * (complex_volt[i] - complex_volt[j])
            magnitude = float(np.abs(current))
            if magnitude > max_current:
                max_current = magnitude
                max_pair = (i, j)
    return max_pair[0], max_pair[1], max_current


def _branch_current_magnitude(
    G: np.ndarray, B: np.ndarray, voltages: np.ndarray, bus_i: int, bus_j: int
) -> float:
    """Return the steady-state current magnitude for a specific branch."""

    y_ij = complex(G[bus_i, bus_j], B[bus_i, bus_j])
    if abs(y_ij) < 1e-9:
        raise ValueError(f"No energised line found between buses {bus_i} and {bus_j}")
    complex_volt = voltages[:, 0] * np.exp(1j * voltages[:, 1])
    current = y_ij * (complex_volt[bus_i] - complex_volt[bus_j])
    return float(np.abs(current))


def _branch_current_stats(
    G: np.ndarray,
    B: np.ndarray,
    times: np.ndarray,
    voltages: np.ndarray,
) -> list[tuple[int, int, float, float, float, float]]:
    """Return current statistics for every energised branch."""

    nb = G.shape[0]
    complex_volt = voltages[..., 0] * np.exp(1j * voltages[..., 1])
    stats = []
    for i in range(nb):
        for j in range(i + 1, nb):
            y_ij = complex(G[i, j], B[i, j])
            if abs(y_ij) < 1e-9:
                continue
            diff = complex_volt[:, i] - complex_volt[:, j]
            magnitudes = np.abs(y_ij * diff)
            base = float(magnitudes[0])
            if base <= 0:
                continue
            peak_idx = int(np.argmax(magnitudes))
            peak = float(magnitudes[peak_idx])
            ratio = float("inf") if base == 0 else float(peak / base)
            stats.append((i, j, base, peak, ratio, float(times[peak_idx])))
    stats.sort(key=lambda item: item[4], reverse=True)
    return stats


STATE_LABELS = ("δ", "ω", "E_d'", "E_q'", "P_m", "V_t", "θ")

_GUARD_EXECUTABLE_CACHE: dict[tuple, Any] = {}


def _leaf_signature(leaf: Any) -> tuple[Any, ...]:
    """Return a hashable descriptor for a PyTree leaf."""

    if isinstance(leaf, jax.Array):
        return ("array", tuple(map(int, leaf.shape)), str(leaf.dtype))
    if isinstance(leaf, np.ndarray):
        return ("array", tuple(map(int, leaf.shape)), str(leaf.dtype))
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
        shape = tuple(map(int, getattr(leaf, "shape")))
        dtype = str(getattr(leaf, "dtype", type(leaf).__name__))
        return ("array", shape, dtype)
    if isinstance(leaf, (bool, int, float, str)):
        return ("scalar", type(leaf).__name__, leaf)
    return ("object", type(leaf).__name__)


def _pytree_signature(tree: Any) -> tuple[Any, ...]:
    leaves, _ = jtu.tree_flatten(tree)
    return tuple(_leaf_signature(leaf) for leaf in leaves)


def _guard_plan_signature(plan: _GuardExecutionPlan) -> tuple[Any, ...]:
    """Return a static signature that characterises a guard execution plan."""

    schedule_sig = tuple(_leaf_signature(arr) for arr in plan.schedule)
    return (
        schedule_sig,
        _leaf_signature(plan.step_mask),
        _leaf_signature(plan.chunk_offsets),
        _leaf_signature(plan.chunk_lengths),
        int(plan.total_steps),
        int(plan.chunk_size),
        _leaf_signature(plan.component_mask),
        _pytree_signature(plan.scan_inputs),
        _pytree_signature(plan.network),
        _pytree_signature(plan.residual),
        _pytree_signature(plan.guard_batch),
        _leaf_signature(plan.guard_mask_words),
        int(plan.guard_count),
        int(plan.max_guard_iters),
        _leaf_signature(plan.collocation),
        float(plan.t_final),
    )


def _expand_step_series(
    t_hist: np.ndarray, series_hist: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten per-step collocation trajectories into a single waveform."""

    t_hist = np.asarray(t_hist, dtype=float)
    series_hist = np.asarray(series_hist)
    if t_hist.size == 0 or series_hist.size == 0:
        series_shape = series_hist.shape[2:] if series_hist.ndim >= 2 else (0,)
        empty_series = np.zeros((0,) + tuple(series_shape), dtype=float)
        return np.zeros((0,), dtype=float), empty_series

    points = series_hist.shape[1]
    if points == 0:
        series_shape = series_hist.shape[2:]
        empty_series = np.zeros((0,) + series_shape, dtype=float)
        return np.zeros((0,), dtype=float), empty_series
    if points == 1:
        collocation = np.zeros((1,), dtype=float)
    else:
        collocation = np.linspace(0.0, 1.0, points, dtype=float)

    time_slices: list[np.ndarray] = []
    value_slices: list[np.ndarray] = []
    t_prev = 0.0
    for step_idx in range(t_hist.shape[0]):
        t_curr = float(t_hist[step_idx])
        dt = t_curr - t_prev
        if abs(dt) < 1e-12 or points == 1:
            step_times = np.full((points,), t_prev, dtype=float)
        else:
            step_times = t_prev + collocation * dt
        time_slices.append(step_times)
        value_slices.append(np.asarray(series_hist[step_idx]))
        t_prev = t_curr

    return np.concatenate(time_slices), np.concatenate(value_slices)


def _identify_synchronous_slots(
    components: Sequence[Sequence[Any]], mask: np.ndarray
) -> tuple[tuple[int, int, int], ...]:
    """Return (bus, slot, n_states) tuples for synchronous machine components."""

    slots: list[tuple[int, int, int]] = []
    mask = np.asarray(mask, dtype=bool)
    for bus_idx, (bus_components, mask_row) in enumerate(zip(components, mask)):
        for comp_idx, (comp, active) in enumerate(zip(bus_components, mask_row)):
            if not bool(active):
                continue
            n_states = int(getattr(comp, "n_states", 0))
            module_name = getattr(getattr(comp, "dynamics", None), "__module__", "")
            if n_states >= 7 and "components.synchronous" in module_name:
                slots.append((bus_idx, comp_idx, n_states))
    return tuple(slots)


def _plot_guard_waveforms(waveforms: GuardWaveforms) -> None:
    """Render voltage, current, and synchronous state plots for guard runs."""

    if waveforms is None:
        return

    traj_times = waveforms.trajectory_times
    net_curr = waveforms.net_current_trajectory
    cmp_curr = waveforms.component_current_trajectory
    volt_times = waveforms.voltage_times
    volt_traj = waveforms.voltage_trajectory

    if net_curr.size and cmp_curr.size:
        fig_curr, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
        for bus_idx in range(net_curr.shape[1]):
            label = f"Bus {bus_idx}"
            net_mag = np.linalg.norm(net_curr[:, bus_idx, :], axis=-1)
            cmp_mag = np.linalg.norm(cmp_curr[:, bus_idx, :], axis=-1)
            axes[0].plot(traj_times, net_mag, label=label)
            axes[1].plot(traj_times, cmp_mag, label=label)
        axes[0].set_ylabel("|I| network (pu)")
        axes[1].set_ylabel("|I| component (pu)")
        axes[1].set_xlabel("Time (s)")
        axes[0].set_title("Bus current magnitudes")
        axes[0].legend(loc="best", fontsize="small")
        axes[1].legend(loc="best", fontsize="small")
        fig_curr.tight_layout()

    if volt_traj.size:
        fig_volt, axes_v = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
        for bus_idx in range(volt_traj.shape[1]):
            axes_v[0].plot(volt_times, volt_traj[:, bus_idx, 0], label=f"Bus {bus_idx}")
            axes_v[1].plot(
                volt_times,
                np.degrees(volt_traj[:, bus_idx, 1]),
                label=f"Bus {bus_idx}",
            )
        axes_v[0].set_ylabel("Voltage magnitude (pu)")
        axes_v[1].set_ylabel("Voltage angle (deg)")
        axes_v[1].set_xlabel("Time (s)")
        axes_v[0].set_title("Bus voltages")
        axes_v[0].legend(loc="best", fontsize="small")
        axes_v[1].legend(loc="best", fontsize="small")
        fig_volt.tight_layout()

    slots = waveforms.synchronous_slots
    if slots:
        fig_states, axes_s = plt.subplots(len(STATE_LABELS), 1, sharex=True, figsize=(10, 12))
        for state_idx, axis in enumerate(np.atleast_1d(axes_s)):
            plotted = False
            for bus_idx, comp_idx, n_states in slots:
                if state_idx >= n_states:
                    continue
                series = waveforms.state_trajectory[:, bus_idx, comp_idx, state_idx]
                axis.plot(
                    traj_times,
                    series,
                    label=f"Bus {bus_idx} slot {comp_idx}",
                )
                plotted = True
            if plotted:
                axis.set_ylabel(STATE_LABELS[state_idx])
                axis.legend(loc="best", fontsize="small")
            else:
                axis.set_visible(False)
        axes_s[-1].set_xlabel("Time (s)")
        fig_states.suptitle("Synchronous machine state variables")
        fig_states.tight_layout()
    else:
        print("No synchronous machines detected; skipping state-variable plot.")

    plt.show()


def _get_guard_executable(
    ini_state: jax.Array,
    plan: _GuardExecutionPlan,
    amortize_compile: bool,
) -> tuple[Any, float, bool]:
    """Return a compiled guard loop, compiling it on demand."""

    signature: tuple[Any, ...] | None = None
    if amortize_compile:
        signature = _guard_plan_signature(plan)
        cached = _GUARD_EXECUTABLE_CACHE.get(signature)
        if cached is not None:
            return cached, 0.0, False

    lowered = _run_guard_loop.lower(
        ini_state,
        plan.schedule,
        step_mask=plan.step_mask,
        chunk_offsets=plan.chunk_offsets,
        chunk_lengths=plan.chunk_lengths,
        total_steps=plan.total_steps,
        chunk_size=plan.chunk_size,
        component_mask=plan.component_mask,
        scan_inputs=plan.scan_inputs,
        network=plan.network,
        residual=plan.residual,
        guard_batch=plan.guard_batch,
        guard_mask_words=plan.guard_mask_words,
        guard_count=plan.guard_count,
        max_guard_iters=plan.max_guard_iters,
        t_final=plan.t_final,
        collocation=plan.collocation,
    )
    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_elapsed = time.perf_counter() - compile_start

    if signature is not None:
        _GUARD_EXECUTABLE_CACHE[signature] = compiled

    return compiled, compile_elapsed, True


def measure_case9_guard_timing(
    *,
    duration: float = 0.05,
    num_points: int = 200,
    macro_steps: int | None = None,
    limit_margin: float = 0.9,
    pm_step: bool = True,
    pm_step_time: float = 0.03,
    pm_step_delta: float = 0.5,
    guard_line: tuple[int, int] | None = None,
    report_branch_ratios: bool = False,
    guard_chunk_size: int = 16,
    amortize_guard_compile: bool = True,
) -> GuardTimingMetrics:
    """Run the solver once (plus guard reruns) and collect timing data."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    if macro_steps is not None:
        if macro_steps < 1:
            raise ValueError("macro_steps must be at least 1 when provided")
        num_points = macro_steps + 1
    if num_points < 2:
        raise ValueError("num_points must be at least 2")
    if not (limit_margin > 0.0):
        raise ValueError("limit_margin must be positive")

    jax.config.update("jax_enable_x64", True)

    network, ini_cond, _net_pp, _keep = build_case9()
    ini_state = jnp.asarray(ini_cond)

    volt0 = np.asarray(ini_state[:, 0, -2:], dtype=float)
    G = np.asarray(network.G, dtype=float)
    B = np.asarray(network.B, dtype=float)
    if guard_line is None:
        bus_i, bus_j, base_current = _largest_branch_current(G, B, volt0)
    else:
        bus_i, bus_j = guard_line
        nb = G.shape[0]
        if not (0 <= bus_i < nb and 0 <= bus_j < nb and bus_i != bus_j):
            raise ValueError("guard_line bus indices must be distinct and within the reduced network")
        base_current = _branch_current_magnitude(G, B, volt0, bus_i, bus_j)
    if base_current <= 0:
        raise RuntimeError("No energised line found in the reduced network")
    limit = float(limit_margin * base_current)
    if limit <= base_current:
        raise ValueError(
            (
                "Line (%d, %d) carries %.4f pu at t=0, which already exceeds the %.4f pu limit. "
                "Increase --limit-margin above 1.0 (or pick a different guard line) so the trajectory starts in the safe region."
            )
            % (bus_i, bus_j, base_current, limit)
        )

    sim = Simulator(network=network, verbose=False)
    sim.guard_chunk_size = max(1, int(guard_chunk_size))
    if pm_step:
        # Match the default disturbance used by ``main_clean_rpnn`` so the
        # timing reflects the "normal" case-9 simulation scenario.
        sim.add_step_event(
            bus_idx=0,
            comp_idx=0,
            indices=4,
            deltas=float(pm_step_delta),
            T_event=float(pm_step_time),
        )
    sim.add_line_current_limit_guard(bus_i, bus_j, limit)

    plan_start = time.perf_counter()
    guard_plan = sim._build_guard_execution_plan(duration, num_points)
    plan_elapsed = time.perf_counter() - plan_start
    if guard_plan is None:
        raise RuntimeError("Line-current guard loop is not available for this scenario")

    compiled, compile_elapsed, compiled_new = _get_guard_executable(
        ini_state, guard_plan, amortize_guard_compile
    )

    exec_start = time.perf_counter()
    guard_result = compiled(
        ini_state,
        guard_plan.schedule,
        step_mask=guard_plan.step_mask,
        chunk_offsets=guard_plan.chunk_offsets,
        chunk_lengths=guard_plan.chunk_lengths,
        total_steps=guard_plan.total_steps,
        chunk_size=guard_plan.chunk_size,
        component_mask=guard_plan.component_mask,
        scan_inputs=guard_plan.scan_inputs,
        network=guard_plan.network,
        residual=guard_plan.residual,
        guard_batch=guard_plan.guard_batch,
        guard_mask_words=guard_plan.guard_mask_words,
        guard_count=guard_plan.guard_count,
        max_guard_iters=guard_plan.max_guard_iters,
        t_final=guard_plan.t_final,
        collocation=guard_plan.collocation,
    )
    _block_until_ready(guard_result)
    exec_elapsed = time.perf_counter() - exec_start

    history_np = sim._history_to_numpy(guard_result.history)
    times_rel, volt_rel = sim._extract_voltage_trajectory(history_np[0], history_np[1])
    traj_times, state_traj = _expand_step_series(history_np[0], history_np[1])
    _, net_curr_traj = _expand_step_series(history_np[0], history_np[2])
    _, cmp_curr_traj = _expand_step_series(history_np[0], history_np[3])
    synchronous_slots = _identify_synchronous_slots(
        sim.network.components, np.asarray(sim.component_mask)
    )
    waveforms = GuardWaveforms(
        trajectory_times=traj_times,
        state_trajectory=state_traj,
        net_current_trajectory=net_curr_traj,
        component_current_trajectory=cmp_curr_traj,
        voltage_times=times_rel,
        voltage_trajectory=volt_rel,
        synchronous_slots=synchronous_slots,
    )
    if report_branch_ratios:
        ratios = _branch_current_stats(G, B, times_rel, volt_rel)
        print("Max branch-current ratios (|I|max / |I|0):")
        for (bi, bj, base, peak, ratio, t_peak) in ratios:
            print(
                f"  ({bi}, {bj}): base={base:.4f} pu, peak={peak:.4f} pu, "
                f"ratio={ratio:.4f}, t_peak={t_peak:.5f} s"
            )

    attempt_count = int(np.asarray(guard_result.attempt_count))
    attempt_indices = range(attempt_count)
    starts = np.asarray(guard_result.attempt_starts)[:attempt_count]
    stops = np.asarray(guard_result.attempt_stops)[:attempt_count]
    steps_integrated = np.asarray(guard_result.attempt_steps_integrated)[:attempt_count]
    steps_retained = np.asarray(guard_result.attempt_steps_retained)[:attempt_count]
    attempt_guard_times = np.asarray(guard_result.attempt_guard_times)[:attempt_count]
    attempt_triggered = np.asarray(guard_result.attempt_guard_triggered)[:attempt_count]

    attempts: list[GuardTimingAttempt] = []
    for idx in attempt_indices:
        attempts.append(
            GuardTimingAttempt(
                attempt_index=idx,
                segment_start=float(starts[idx]),
                segment_stop=float(stops[idx]),
                steps_integrated=int(steps_integrated[idx]),
                steps_retained=int(steps_retained[idx]),
                compile_time=compile_elapsed if idx == 0 else 0.0,
                compile_invocations=(1 if (idx == 0 and compiled_new) else 0),
                execution_time=exec_elapsed if idx == 0 else 0.0,
                execution_invocations=1 if idx == 0 else 0,
                scheduling_time=plan_elapsed if idx == 0 else 0.0,
                guard_detection_time=0.0,
                guard_triggered=bool(attempt_triggered[idx]),
                guard_event_time=(
                    float(attempt_guard_times[idx])
                    if bool(attempt_triggered[idx])
                    else None
                ),
            )
        )

    guard_times_np = np.asarray(guard_result.guard_times)
    finite_times = guard_times_np[np.isfinite(guard_times_np)]
    guard_event_time = float(finite_times.min()) if finite_times.size else None

    return GuardTimingMetrics(
        compile_time=compile_elapsed,
        compile_invocations=1 if compiled_new else 0,
        execution_time=exec_elapsed,
        execution_invocations=1,
        scheduling_time=plan_elapsed,
        guard_detection_time=0.0,
        guard_triggered=guard_event_time is not None,
        guard_event_time=guard_event_time,
        line=(bus_i, bus_j),
        limit=limit,
        attempts=tuple(attempts),
        steps_requested=max(num_points - 1, 0),
        waveforms=waveforms,
    )


def main() -> None:  # pragma: no cover - CLI glue
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=0.05, help="Simulation horizon in seconds")
    parser.add_argument("--num-points", type=int, default=200, help="Macro time samples (steps + 1)")
    parser.add_argument(
        "--macro-steps",
        type=int,
        help="Directly set the number of macro steps instead of --num-points",
    )
    parser.add_argument(
        "--limit-margin",
        type=float,
        default=0.9,
        help=(
            "Scale factor applied to the steady-state current when selecting the "
            "line limit; values above 1.0 keep the line initially safe so only "
            "later excursions can arm the guard"
        ),
    )
    parser.add_argument(
        "--guard-line",
        type=int,
        nargs=2,
        metavar=("BUS_I", "BUS_J"),
        help="Override the monitored branch by specifying its two bus indices",
    )
    parser.add_argument(
        "--no-pm-step",
        action="store_true",
        help="Disable the default mechanical power step so the run stays disturbance-free",
    )
    parser.add_argument(
        "--pm-step-time",
        type=float,
        default=0.03,
        help="Time (s) of the default mechanical power step",
    )
    parser.add_argument(
        "--pm-step-delta",
        type=float,
        default=0.5,
        help="Magnitude of the mechanical power step applied to generator 0",
    )
    parser.add_argument(
        "--report-branch-ratios",
        action="store_true",
        help="Print the maximum |I|/|I|0 ratio and peak time for every branch",
    )
    parser.add_argument(
        "--guard-chunk-size",
        type=int,
        default=16,
        help=(
            "Maximum number of macro steps processed per `_scan_integration` call. "
            "Smaller chunks reduce redundant guard work at the cost of more loop iterations."
        ),
    )
    parser.add_argument(
        "--no-amortize-guard-compile",
        action="store_true",
        help=(
            "Force a fresh guard-loop compilation instead of reusing cached executables"
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip voltage/current/state plots (plots enabled by default)",
    )
    args = parser.parse_args()

    metrics = measure_case9_guard_timing(
        duration=args.duration,
        num_points=args.num_points,
        macro_steps=args.macro_steps,
        limit_margin=args.limit_margin,
        pm_step=not args.no_pm_step,
        pm_step_time=args.pm_step_time,
        pm_step_delta=args.pm_step_delta,
        guard_line=tuple(args.guard_line) if args.guard_line else None,
        report_branch_ratios=args.report_branch_ratios,
        guard_chunk_size=args.guard_chunk_size,
        amortize_guard_compile=not args.no_amortize_guard_compile,
    )

    total_time = metrics.compile_time + metrics.execution_time
    total_integrated = sum(attempt.steps_integrated for attempt in metrics.attempts)
    print(
        f"Line ({metrics.line[0]}, {metrics.line[1]}) limit {metrics.limit:.4f} pu "
        f"-> guard triggered: {metrics.guard_triggered} at t={metrics.guard_event_time}"
    )
    print(
        f"Requested macro steps: {metrics.steps_requested}, total steps integrated across "
        f"reruns: {total_integrated}"
    )
    print(
        f"Compilation time : {metrics.compile_time:.6f} s across {metrics.compile_invocations} compile(s)"
    )
    print(
        f"Execution time   : {metrics.execution_time:.6f} s across {metrics.execution_invocations} run(s)"
    )
    print(f"Total JAX time   : {total_time:.6f} s")
    print(f"Event scheduling : {metrics.scheduling_time:.6f} s")
    print(f"Guard detection  : {metrics.guard_detection_time:.6f} s")
    for attempt in metrics.attempts:
        kept_ratio = (
            attempt.steps_retained / attempt.steps_integrated
            if attempt.steps_integrated > 0
            else 1.0
        )
        print(
            f"Attempt {attempt.attempt_index}: span=[{attempt.segment_start:.5f}, "
            f"{attempt.segment_stop:.5f}] s, steps integrated={attempt.steps_integrated}, "
            f"retained={attempt.steps_retained} ({kept_ratio:.2%})"
        )
        print(
            f"  compile {attempt.compile_time:.6f} s, execution {attempt.execution_time:.6f} s, "
            f"scheduling {attempt.scheduling_time:.6f} s, guard detection {attempt.guard_detection_time:.6f} s"
        )
        if attempt.guard_triggered and attempt.guard_event_time is not None:
            print(
                f"  Guard triggered at t={attempt.guard_event_time:.6f} s -> rerunning remaining horizon"
            )

    if not args.no_plot and metrics.waveforms is not None:
        _plot_guard_waveforms(metrics.waveforms)




if __name__ == "__main__":  # pragma: no cover - script entry point
    main()
