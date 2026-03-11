"""Reproduce Assimulo trajectories with the voltage-RPNN simulator.

This example integrates an IEEE test case with Assimulo on its native
communication grid and then reruns the same scenario with the JAX simulator that
uses residual power neural networks (RPNNs) to model bus voltages.  The
simulator is forced to advance on the Assimulo timestamps so that both
trajectories are evaluated on the exact same time grid.  Finally the script
reports mean absolute errors for voltages, generator state variables and network
currents alongside the execution times of both solvers.

Example
-------
Run the mechanical power-step benchmark on the IEEE 9-bus system::

    python -m time_domain_differentiable.examples.assimulo_rpnn_reconstruction \
        --case case9 --event-time 0.03 --event-magnitude 0.5 --duration 1.0
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from typing import Iterable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.dae_solver import AssimuloDAESolver
from time_domain_differentiable.solvers.assimulo.utils import (
    SUPPORTED_EVENT_TYPES,
    AssimuloCurrents,
    AssimuloSystemInputs,
    build_assimulo_inputs,
    build_event_spec_from_args,
    build_sample_times,
    compute_assimulo_currents,
    configure_simulator_event,
    run_assimulo,
    _combined_rhs,
    _powerflow_eq,
    _stitch_event_segments,
)
from time_domain_differentiable.utils import configure_cpu_parallelism


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=
        "Compare Assimulo and the voltage-RPNN simulator on Assimulo's native grid.",
    )
    parser.add_argument("--case", type=str, default="case9", help="Pandapower case to simulate")
    parser.add_argument("--duration", type=float, default=1.0, help="Simulation horizon in seconds")
    parser.add_argument(
        "--event-type",
        type=str,
        default="mechanical-step",
        choices=SUPPORTED_EVENT_TYPES,
        help="Type of disturbance to apply",
    )
    parser.add_argument("--event-time", type=float, default=0.03, help="Event time in seconds")
    parser.add_argument(
        "--event-magnitude",
        type=float,
        default=0.5,
        help="Event magnitude (mechanical power step in per-unit)",
    )
    parser.add_argument(
        "--event-generator",
        type=int,
        default=0,
        help="Index of the generator receiving the mechanical power step",
    )
    parser.add_argument("--rtol", type=float, default=1e-9, help="Assimulo relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-9, help="Assimulo absolute tolerance")
    parser.add_argument(
        "--rpnn-points",
        type=int,
        default=201,
        help="Number of macro steps used to initialise the voltage RPNNs",
    )
    parser.add_argument(
        "--cli-points",
        type=int,
        default=201,
        help=(
            "Number of reporting samples used to mimic the main_clean_rpnn_IEEE24 CLI"
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--verbose", action="store_true", help="Enable simulator verbosity")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without running Assimulo or RPNN simulations.",
    )
    return parser.parse_args()


def _merge_stats(*stats_seq: Iterable | None) -> dict:
    merged: dict = {}
    for stats in stats_seq:
        if not stats:
            continue
        if isinstance(stats, dict):
            items = stats.items()
        else:
            try:
                items = stats.items()  # type: ignore[attr-defined]
            except AttributeError:
                continue
        for key, value in items:
            try:
                merged[str(key)] = merged.get(str(key), 0.0) + float(value)
            except (TypeError, ValueError):
                continue
    return merged


@dataclass
class AssimuloRun:
    times: np.ndarray
    states: np.ndarray
    v_mag: np.ndarray
    v_ang: np.ndarray
    cpu_time: float
    stats: dict


@dataclass
class SimulatorRun:
    times: np.ndarray
    states: np.ndarray
    currents: np.ndarray
    compile_time: float
    exec_time: float


def _run_assimulo_native_grid(
    system_inputs: AssimuloSystemInputs,
    *,
    event_type: str,
    event_time: float,
    event_payload: dict,
    duration: float,
    atol: float,
    rtol: float,
    sample_times: np.ndarray | None = None,
) -> AssimuloRun:
    """Integrate the DAE with Assimulo using its adaptive time grid."""

    if sample_times is not None:
        sample_times = np.asarray(sample_times, dtype=float)
        result = run_assimulo(
            system_inputs,
            sample_times,
            event_type,
            event_time,
            event_payload,
            atol=atol,
            rtol=rtol,
        )
        return AssimuloRun(
            times=np.asarray(result["times"], dtype=float),
            states=np.asarray(result["states"], dtype=float),
            v_mag=np.asarray(result["v_mag"], dtype=float),
            v_ang=np.asarray(result["v_ang"], dtype=float),
            cpu_time=float(result.get("cpu_time", 0.0)),
            stats=dict(result.get("stats", {})) if result.get("stats") else {},
        )

    gen_buses = system_inputs.gen_buses
    nb = len(system_inputs.load_p)

    rhs = _combined_rhs(
        gen_buses,
        system_inputs.Zinv,
        system_inputs.D,
        system_inputs.H,
        system_inputs.Xqd_diff,
        nb,
    )
    g_base = _powerflow_eq(
        gen_buses,
        system_inputs.Zinv,
        system_inputs.load_p,
        system_inputs.load_q,
        np.asarray(system_inputs.G, dtype=float),
        np.asarray(system_inputs.B, dtype=float),
    )
    solver_pre = AssimuloDAESolver(rhs, g_base)

    start = 0.0
    t_split = min(max(event_time, 0.0), duration)
    sol_pre = solver_pre.solve(
        (start, t_split), system_inputs.x0, y0=system_inputs.y0, atol=atol, rtol=rtol
    )

    cpu_time = float(sol_pre.cpu_time)
    stats = _merge_stats(sol_pre.stats)

    if event_time >= duration or t_split >= duration:
        t = np.asarray(sol_pre.t, dtype=float)
        y = np.asarray(sol_pre.y, dtype=float)
        y_alg = np.asarray(sol_pre.y_alg, dtype=float)
        return AssimuloRun(
            times=t,
            states=y,
            v_mag=y_alg[:nb],
            v_ang=y_alg[nb:],
            cpu_time=cpu_time,
            stats=stats,
        )

    x_event = sol_pre.y[:, -1].copy()
    y_event = sol_pre.y_alg[:, -1].copy()

    if event_type == "mechanical-step":
        target_bus = int(event_payload["target_bus"])
        matches = np.where(gen_buses == target_bus)[0]
        if matches.size == 0:
            raise ValueError(f"Generator bus {target_bus} not found in Assimulo inputs")
        gen_idx = int(matches[0])
        magnitude = float(event_payload["magnitude"])
        pm_index = 5 * gen_idx + 4
        x_event[pm_index] += magnitude
        solver_post = solver_pre
        g_post = g_base
    elif event_type in ("line-outage", "bus-fault"):
        mods = event_payload.get("network_mods", [])
        G_post = np.asarray(system_inputs.G, dtype=float).copy()
        B_post = np.asarray(system_inputs.B, dtype=float).copy()
        for i, j, delta_g, delta_b in mods:
            G_post[int(i), int(j)] += float(delta_g)
            B_post[int(i), int(j)] += float(delta_b)
        g_post = _powerflow_eq(
            gen_buses,
            system_inputs.Zinv,
            system_inputs.load_p,
            system_inputs.load_q,
            G_post,
            B_post,
        )
        solver_post = AssimuloDAESolver(rhs, g_post)
    else:
        raise NotImplementedError(f"Event '{event_type}' not supported in this example")

    sol_post = solver_post.solve(
        (event_time, duration), x_event, y0=y_event, atol=atol, rtol=rtol
    )
    cpu_time += float(sol_post.cpu_time)
    stats = _merge_stats(stats, sol_post.stats)

    t, y, y_alg = _stitch_event_segments(sol_pre, sol_post)
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    y_alg = np.asarray(y_alg, dtype=float)
    return AssimuloRun(
        times=t,
        states=y,
        v_mag=y_alg[:nb],
        v_ang=y_alg[nb:],
        cpu_time=cpu_time,
        stats=stats,
    )


def _build_schedule_from_times(sim: Simulator, times: np.ndarray) -> tuple:
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("times must contain at least two samples")
    if np.any(np.diff(times) <= -1e-12):
        raise ValueError("times must be strictly increasing")

    dts = np.diff(times)
    n_steps = dts.size

    comp_events = getattr(sim, "events_components", [])
    max_comp_slots = max((len(ev[2]) for ev in comp_events), default=0)
    max_comp_slots = max(max_comp_slots, 1)

    buses = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    comps = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    idxs = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    deltas = np.zeros((n_steps, max_comp_slots), dtype=np.float64)
    masks = np.zeros((n_steps, max_comp_slots), dtype=bool)

    comp_alignment: list[dict[str, float | int | list[int]]] = []

    def _align_event(time_target: float) -> tuple[int, float, float]:
        if not np.isfinite(time_target):
            return 0, float(times[0]), float("nan")
        upper_idx = int(np.searchsorted(times, time_target, side="right"))
        upper_idx = max(1, min(upper_idx, times.size - 1))
        step_idx = min(max(upper_idx - 1, 0), max(n_steps - 1, 0))
        aligned_time = float(times[step_idx + 1])
        return step_idx, aligned_time, aligned_time - time_target

    for bus_idx, comp_idx, indices, deltas_list, t_event, _ in comp_events:
        step_idx, aligned_time, error = _align_event(float(t_event))
        if step_idx < 0 or step_idx >= n_steps:
            continue
        comp_alignment.append(
            {
                "bus": int(bus_idx),
                "component": int(comp_idx),
                "indices": [int(i) for i in indices],
                "requested_time": float(t_event),
                "aligned_time": aligned_time,
                "time_error": error,
            }
        )
        for slot, (idx_val, delta_val) in enumerate(zip(indices, deltas_list)):
            buses[step_idx, slot] = int(bus_idx)
            comps[step_idx, slot] = int(comp_idx)
            idxs[step_idx, slot] = int(idx_val)
            deltas[step_idx, slot] = float(delta_val)
            masks[step_idx, slot] = True

    net_events = getattr(sim, "events_network", [])
    net_event_times = getattr(sim, "network_event_times", [])
    max_net_slots = max((len(mods) for mods in net_events), default=0)
    max_net_slots = max(max_net_slots, 1)

    ni = np.zeros((n_steps, max_net_slots), dtype=np.int32)
    nj = np.zeros((n_steps, max_net_slots), dtype=np.int32)
    dG = np.zeros((n_steps, max_net_slots), dtype=np.float64)
    dB = np.zeros((n_steps, max_net_slots), dtype=np.float64)
    masks_net = np.zeros((n_steps, max_net_slots), dtype=bool)

    net_alignment: list[dict[str, float | int]] = []

    for mods, t_event in zip(net_events, net_event_times):
        step_idx, aligned_time, error = _align_event(float(t_event))
        if step_idx < 0 or step_idx >= n_steps:
            continue
        net_alignment.append(
            {
                "requested_time": float(t_event),
                "aligned_time": aligned_time,
                "time_error": error,
                "count": int(len(mods)),
            }
        )
        for slot, (i_idx, j_idx, delta_g, delta_b) in enumerate(mods):
            ni[step_idx, slot] = int(i_idx)
            nj[step_idx, slot] = int(j_idx)
            dG[step_idx, slot] = float(delta_g)
            dB[step_idx, slot] = float(delta_b)
            masks_net[step_idx, slot] = True

    alignment_summary = {
        "component_event_alignment": comp_alignment,
        "network_event_alignment": net_alignment,
        "max_component_event_error": float(
            max((abs(entry["time_error"]) for entry in comp_alignment), default=0.0)
        ),
        "max_network_event_error": float(
            max((abs(entry["time_error"]) for entry in net_alignment), default=0.0)
        ),
    }
    setattr(sim, "_last_schedule_alignment", alignment_summary)

    return (
        jnp.asarray(dts, dtype=jnp.float64),
        jnp.asarray(buses),
        jnp.asarray(comps),
        jnp.asarray(idxs),
        jnp.asarray(deltas),
        jnp.asarray(masks),
        jnp.asarray(ni),
        jnp.asarray(nj),
        jnp.asarray(dG),
        jnp.asarray(dB),
        jnp.asarray(masks_net),
    )


def _angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _clone_network(net):
    """Return a structural copy of an Equinox network."""

    return jax.tree_util.tree_map(lambda x: x, net)


def _run_simulator_on_times(
    sim: Simulator, ini_state: jnp.ndarray, times: np.ndarray
) -> SimulatorRun:
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("times must contain at least two samples")

    schedule = _build_schedule_from_times(sim, times)

    run_jit = eqx.filter_jit(sim._run_scan)
    lowered = run_jit.lower(
        ini_state,
        *schedule,
        float(times[-1]),
        int(times.size),
    )

    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_elapsed = time.perf_counter() - compile_start

    exec_start = time.perf_counter()
    (
        t_final_val,
        solved_state,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = compiled(
        ini_state,
        *schedule,
        float(times[-1]),
        int(times.size),
    )
    exec_elapsed = time.perf_counter() - exec_start

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask

    # Reuse the simulator's canonical history processing so that voltages,
    # states, and currents match the outputs consumed by
    # ``compare_assimulo_rpnn``.  This performs the per-step Newton solve to
    # recover consistent bus voltages and reconstructs the full state tensors.
    sim._process_history(t_final_val, solved_state, hist)

    times_hist = np.array([entry[0] for entry in sim.history], dtype=float)
    states_hist = np.array([entry[1] for entry in sim.history], dtype=float)
    currents_hist = np.array([entry[2] for entry in sim.history], dtype=float)

    if times_hist.shape[0] != times.shape[0] or not np.allclose(times_hist, times, atol=1e-9):
        raise RuntimeError("Simulator timeline does not match requested samples")

    return SimulatorRun(
        times=times_hist,
        states=states_hist,
        currents=currents_hist,
        compile_time=compile_elapsed,
        exec_time=exec_elapsed,
    )


def _reshape_voltages(data: np.ndarray, n_buses: int) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Voltage array must be 2-D")
    if arr.shape[0] == n_buses:
        return arr.T
    if arr.shape[1] == n_buses:
        return arr
    raise RuntimeError("Unexpected voltage array shape")


def _reshape_states(states: np.ndarray, n_gen: int) -> np.ndarray:
    arr = np.asarray(states, dtype=float)
    if arr.shape[0] == n_gen * 5:
        return arr.reshape(n_gen, 5, -1).transpose(2, 0, 1)
    if arr.shape[1] == n_gen * 5:
        return arr.reshape(-1, n_gen, 5)
    raise RuntimeError("Unexpected Assimulo state shape")


def _extract_generator_states(states_sim: np.ndarray, slots: list[tuple[int, int]]) -> np.ndarray:
    return np.stack(
        [states_sim[:, bus_idx, comp_idx, :5] for bus_idx, comp_idx in slots],
        axis=1,
    )


def _compute_metrics(
    assim_run: AssimuloRun,
    sim_run: SimulatorRun,
    inputs: AssimuloSystemInputs,
    generator_slots: list[tuple[int, int]],
) -> dict[str, float]:
    nb = int(inputs.load_p.size)
    n_gen = int(inputs.gen_buses.size)

    v_mag_assim = _reshape_voltages(assim_run.v_mag, nb)
    v_ang_assim = _reshape_voltages(assim_run.v_ang, nb)
    states_assim = _reshape_states(assim_run.states, n_gen)

    voltages_sim = sim_run.states[:, :, 0, -2:]
    v_mag_sim = voltages_sim[..., 0]
    v_ang_sim = voltages_sim[..., 1]

    angle_err = _angle_diff(v_ang_sim, v_ang_assim)
    voltage_mae = _mae(v_mag_sim, v_mag_assim)
    angle_mae = _mae(np.zeros_like(angle_err), np.abs(angle_err))

    states_sim = _extract_generator_states(sim_run.states, generator_slots)
    state_mae = _mae(states_sim, states_assim)

    currents_assim: AssimuloCurrents = compute_assimulo_currents(
        assim_run.__dict__, inputs
    )
    current_mag_assim = np.hypot(
        currents_assim.network[..., 0], currents_assim.network[..., 1]
    )
    current_mag_sim = np.hypot(sim_run.currents[..., 0], sim_run.currents[..., 1])
    current_mae = _mae(current_mag_sim, current_mag_assim)

    return {
        "mae_v": voltage_mae,
        "mae_angle": angle_mae,
        "mae_state": state_mae,
        "mae_current": current_mae,
        "max_v": float(np.max(np.abs(v_mag_sim - v_mag_assim))),
        "max_angle": float(np.max(np.abs(angle_err))),
        "max_state": float(np.max(np.abs(states_sim - states_assim))),
        "max_current": float(np.max(np.abs(current_mag_sim - current_mag_assim))),
    }


def main() -> None:
    args = _parse_args()

    if args.dry_run:
        print("Dry run: skipping Assimulo/RPNN reconstruction.")
        return

    if args.duration <= 0:
        raise ValueError("duration must be positive")
    if args.rpnn_points < 2:
        raise ValueError("rpnn-points must be at least 2")
    if args.event_time < 0 or args.event_time > args.duration:
        raise ValueError("event-time must lie within the simulation horizon")

    configure_cpu_parallelism()

    jax.config.update("jax_enable_x64", True)

    random.seed(args.seed)
    np.random.seed(args.seed)

    loader, case_tag = _resolve_case_loader(args.case)
    net = loader()

    network, ini_state, net_pf, keep_buses, _diag = build_case(
        net,
        seed=args.seed,
        duration=args.duration,
        num_points=args.rpnn_points,
    )

    ini_state = jnp.asarray(ini_state)
    network_assim = _clone_network(network)
    network_cli = _clone_network(network)

    sim_assim = Simulator(network_assim, verbose=args.verbose)
    sim_cli = Simulator(network_cli, verbose=args.verbose)

    event_spec = build_event_spec_from_args(args, args.event_type)
    event_type, event_time, event_payload = configure_simulator_event(
        sim_assim, keep_buses, event_spec
    )
    configure_simulator_event(sim_cli, keep_buses, event_spec)

    assimulo_inputs = build_assimulo_inputs(net_pf, keep_buses)

    generator_slots: list[tuple[int, int]] = []
    for bus_idx in np.asarray(assimulo_inputs.gen_buses, dtype=int):
        comps = sim_assim.components[bus_idx]
        slot = None
        for comp_idx, comp in enumerate(comps):
            if getattr(comp, "n_states", 0) >= 7 and not getattr(comp, "static", False):
                slot = comp_idx
                break
        if slot is None:
            raise RuntimeError(f"No synchronous generator found at reduced bus {bus_idx}")
        generator_slots.append((bus_idx, slot))

    # --- Assimulo-native grid -------------------------------------------------
    assimulo_native = _run_assimulo_native_grid(
        assimulo_inputs,
        event_type=event_type,
        event_time=event_time,
        event_payload=event_payload,
        duration=args.duration,
        atol=args.atol,
        rtol=args.rtol,
    )
    sim_native = _run_simulator_on_times(sim_assim, ini_state, assimulo_native.times)
    metrics_native = _compute_metrics(assimulo_native, sim_native, assimulo_inputs, generator_slots)

    # --- CLI-style grid -------------------------------------------------------
    cli_times = build_sample_times(args.duration, args.cli_points, [event_time])
    assimulo_cli = _run_assimulo_native_grid(
        assimulo_inputs,
        event_type=event_type,
        event_time=event_time,
        event_payload=event_payload,
        duration=args.duration,
        atol=args.atol,
        rtol=args.rtol,
        sample_times=cli_times,
    )
    sim_cli_run = _run_simulator_on_times(sim_cli, ini_state, cli_times)
    metrics_cli = _compute_metrics(assimulo_cli, sim_cli_run, assimulo_inputs, generator_slots)

    print(f"Case: {case_tag}")
    print("Assimulo-native grid comparison:")
    print(
        f"  Samples: {assimulo_native.times.size}, duration: {float(assimulo_native.times[-1]):.6f} s"
    )
    print(f"  Assimulo CPU time : {assimulo_native.cpu_time:.6f} s")
    print(f"  Compile time      : {sim_native.compile_time:.6f} s")
    print(f"  Execution time    : {sim_native.exec_time:.6f} s")
    print("  Errors:")
    print(f"    MAE |V|         : {metrics_native['mae_v']:.3e}")
    print(f"    MAE angle (rad) : {metrics_native['mae_angle']:.3e}")
    print(f"    MAE generator x : {metrics_native['mae_state']:.3e}")
    print(f"    MAE |I|         : {metrics_native['mae_current']:.3e}")
    print("  Max deviations:")
    print(f"    Max |ΔV|        : {metrics_native['max_v']:.3e}")
    print(f"    Max |Δangle|    : {metrics_native['max_angle']:.3e} rad")
    print(f"    Max |Δx|        : {metrics_native['max_state']:.3e}")
    print(f"    Max |ΔI|        : {metrics_native['max_current']:.3e}")

    print("\nmain_clean_rpnn_IEEE24 grid comparison:")
    print(f"  Samples: {cli_times.size}, duration: {float(cli_times[-1]):.6f} s")
    print(f"  Assimulo CPU time : {assimulo_cli.cpu_time:.6f} s")
    print(f"  Compile time      : {sim_cli_run.compile_time:.6f} s")
    print(f"  Execution time    : {sim_cli_run.exec_time:.6f} s")
    print("  Errors:")
    print(f"    MAE |V|         : {metrics_cli['mae_v']:.3e}")
    print(f"    MAE angle (rad) : {metrics_cli['mae_angle']:.3e}")
    print(f"    MAE generator x : {metrics_cli['mae_state']:.3e}")
    print(f"    MAE |I|         : {metrics_cli['mae_current']:.3e}")
    print("  Max deviations:")
    print(f"    Max |ΔV|        : {metrics_cli['max_v']:.3e}")
    print(f"    Max |Δangle|    : {metrics_cli['max_angle']:.3e} rad")
    print(f"    Max |Δx|        : {metrics_cli['max_state']:.3e}")
    print(f"    Max |ΔI|        : {metrics_cli['max_current']:.3e}")


if __name__ == "__main__":
    main()
