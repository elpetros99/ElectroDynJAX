#!/usr/bin/env python3
"""Benchmark RPNN vs Assimulo on IEEE Case 30 with multiple sequential events.

Events:
  1. t=0.50s  Line outage (line 3)
  2. t=1.00s  Three-phase bus fault at bus 3 (G=1.0)
  3. t=1.15s  Fault clearance (G=-1.0)
  4. t=2.00s  Second line outage (line 5)

Measures:
  - JIT compilation time (RPNN)
  - Execution speed (median of N runs)
  - Accuracy: voltage magnitude, angle, rotor angle, generator speed
  - Solver diagnostics (Newton iterations, convergence)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    build_sample_times,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import (
    AssimuloDAESolver,
    _HAVE_ASSIMULO,
)
from time_domain_differentiable.numerics.cdae_funcs import generator_currents

# ══════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════
CASE = "case30"
DURATION = 3.0
NUM_POINTS = 301
GENERATOR_MODEL = "transient"
COMPONENT_STEPS = 4
MULTIRATE_ITERATIONS = 10
MULTIRATE_TOL = 1e-6
ATOL = 1e-6
RTOL = 1e-6
N_SPEED_RUNS = 5
SEED = 42


def _discover_lines(network: Network) -> list[tuple[int, int]]:
    """Return a sorted list of (i, j) pairs for all lines in the admittance matrix."""
    G = np.array(network.G)
    B = np.array(network.B)
    nb = G.shape[0]
    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9:
                lines.append((i, j))
    return lines


def build_events(
    sim: Simulator, network: Network
) -> list[dict]:
    """Add four sequential events to the simulator and return descriptions."""
    lines = _discover_lines(network)
    nb = np.array(network.G).shape[0]
    events = []

    # Event 1: Line outage at t=0.5s
    if len(lines) > 2:
        line1 = lines[2]
        sim.add_line_outage(line1[0], line1[1], T_event=0.5)
        events.append({"time": 0.5, "type": "line-outage",
                        "desc": f"Line {line1[0]}-{line1[1]} outage",
                        "mods": list(sim.events_network[-1])})

    # Event 2: Bus fault at t=1.0s
    fault_bus = min(3, nb - 1)
    sim.add_bus_short_circuit(fault_bus, g_fault=1.0, b_fault=0.0, T_event=1.0)
    events.append({"time": 1.0, "type": "bus-fault",
                    "desc": f"Fault at bus {fault_bus} (G=+1.0)",
                    "mods": list(sim.events_network[-1])})

    # Event 3: Fault clearance at t=1.15s
    sim.add_bus_short_circuit(fault_bus, g_fault=-1.0, b_fault=0.0, T_event=1.15)
    events.append({"time": 1.15, "type": "bus-fault-clear",
                    "desc": f"Clear fault at bus {fault_bus} (G=-1.0)",
                    "mods": list(sim.events_network[-1])})

    # Event 4: Second line outage at t=2.0s
    if len(lines) > 4:
        line2 = lines[4]
        sim.add_line_outage(line2[0], line2[1], T_event=2.0)
        events.append({"time": 2.0, "type": "line-outage",
                        "desc": f"Line {line2[0]}-{line2[1]} outage",
                        "mods": list(sim.events_network[-1])})

    return events


# ══════════════════════════════════════════════════════════════════════════
# RPNN solver
# ══════════════════════════════════════════════════════════════════════════
def run_rpnn(
    sim: Simulator,
    initial_state: jnp.ndarray,
    duration: float,
    num_points: int,
) -> dict:
    """Run the RPNN solver with JIT compilation."""
    schedule = sim.prepare_events(duration, num_points)
    run_jit = eqx.filter_jit(sim._run_scan)

    # --- compilation ---
    t0_compile = time.perf_counter()
    compiled = run_jit.lower(initial_state, *schedule, duration, num_points).compile()
    compile_time = time.perf_counter() - t0_compile

    # --- first execution (warms caches) ---
    t0_exec = time.perf_counter()
    (t_final, solved, hist, net_final, vm, wf, _) = compiled(
        initial_state, *schedule, duration, num_points
    )
    jax.block_until_ready(solved)
    first_exec = time.perf_counter() - t0_exec

    # --- timed runs ---
    exec_times = []
    for _ in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        (t_final, solved, hist, net_final, vm, wf, _) = compiled(
            initial_state, *schedule, duration, num_points
        )
        jax.block_until_ready(solved)
        exec_times.append(time.perf_counter() - t0)

    # --- extract results ---
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final, solved, hist)

    history = list(sim.history)
    times_arr = np.array([e[0] for e in history], dtype=float)
    states_arr = np.array([e[1] for e in history], dtype=float)
    voltages = states_arr[:, :, 0, -2:]  # (n_times, n_buses, 2)

    # generator map
    gen_map: dict[int, list[int]] = {}
    for bus_idx, comps in enumerate(sim.components):
        for comp_idx, comp in enumerate(comps):
            if getattr(comp, "n_states", 0) >= 7 and not getattr(comp, "static", False):
                gen_map.setdefault(int(bus_idx), []).append(int(comp_idx))

    return {
        "times": times_arr,
        "states": states_arr,
        "voltages": voltages,
        "v_mag": voltages[:, :, 0],
        "v_ang": voltages[:, :, 1],
        "generator_map": gen_map,
        "compile_time": compile_time,
        "first_exec": first_exec,
        "exec_times": exec_times,
        "median_exec": float(np.median(exec_times)),
        "mean_exec": float(np.mean(exec_times)),
    }


# ══════════════════════════════════════════════════════════════════════════
# Multi-segment Assimulo solver
# ══════════════════════════════════════════════════════════════════════════
def _make_assimulo_system(system_inputs, G, B):
    """Build (rhs, g_alg) functions for a given G/B topology."""
    from time_domain_differentiable.solvers.assimulo.utils import (
        _combined_rhs,
        _powerflow_eq,
    )
    from dataclasses import replace

    si = replace(system_inputs, G=G, B=B)
    return _combined_rhs(si), _powerflow_eq(si)


def run_assimulo_multi_event(
    system_inputs,
    events: list[dict],
    times: np.ndarray,
) -> dict:
    """Run Assimulo with multiple sequential events by segmenting the timeline.

    Each event boundary restarts the solver with updated network topology
    (for line outages / faults).  The segment *before* the event includes
    the event timestamp as its last sample.  The segment *after* starts at
    that same timestamp with updated G/B and re-projected algebraic vars,
    mirroring the approach used by the single-event ``run_assimulo`` helper.
    """
    from time_domain_differentiable.solvers.assimulo.utils import (
        _combined_rhs,
        _powerflow_eq,
    )
    from dataclasses import replace

    nb = len(system_inputs.load_p)
    G_current = np.array(system_inputs.G, dtype=float, copy=True)
    B_current = np.array(system_inputs.B, dtype=float, copy=True)
    x_current = np.array(system_inputs.x0, dtype=float, copy=True)
    y_current = np.array(system_inputs.y0, dtype=float, copy=True)

    event_times = sorted(set(e["time"] for e in events))
    # Build segment boundaries: [0, e1, e2, ..., T_final]
    boundaries = [0.0] + event_times + [float(times[-1])]
    boundaries = sorted(set(boundaries))

    # Map event time -> list of events at that time
    events_at: dict[float, list[dict]] = {}
    for ev in events:
        events_at.setdefault(ev["time"], []).append(ev)

    all_t: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_y_alg: list[np.ndarray] = []
    total_cpu_time = 0.0
    all_stats: list[dict] = []
    n_segments = 0

    wall_start = time.perf_counter()

    for seg_idx in range(len(boundaries) - 1):
        t_start = boundaries[seg_idx]
        t_end = boundaries[seg_idx + 1]

        # Extract time samples for this segment (inclusive on both ends)
        eps = 1e-12
        mask = (times >= t_start - eps) & (times <= t_end + eps)
        t_seg = times[mask]
        if t_seg.size < 2:
            t_seg = np.array([t_start, t_end])
        # Ensure exact boundary values
        t_seg[0] = t_start
        t_seg[-1] = t_end

        # Build solver for current topology
        si_current = replace(system_inputs, G=G_current.copy(), B=B_current.copy())
        rhs = _combined_rhs(si_current)
        g_alg = _powerflow_eq(si_current)
        solver = AssimuloDAESolver(rhs, g_alg)

        # Solve this segment
        sol = solver.solve(
            (t_seg[0], t_seg[-1]),
            x_current,
            y0=y_current,
            t_eval=t_seg,
            atol=ATOL,
            rtol=RTOL,
        )
        total_cpu_time += float(getattr(sol, "cpu_time", 0.0))
        if sol.stats:
            try:
                all_stats.append(dict(sol.stats))
            except Exception:
                pass
        n_segments += 1

        # Store results
        t_arr = np.array(sol.t, dtype=float)
        y_arr = np.array(sol.y, dtype=float)
        y_alg_arr = np.array(sol.y_alg, dtype=float)

        if all_t:
            # Skip first sample (overlap with previous segment)
            all_t.append(t_arr[1:])
            all_y.append(y_arr[:, 1:])
            all_y_alg.append(y_alg_arr[:, 1:])
        else:
            all_t.append(t_arr)
            all_y.append(y_arr)
            all_y_alg.append(y_alg_arr)

        # Carry forward final state
        x_current = sol.y[:, -1].copy()
        y_current = sol.y_alg[:, -1].copy()

        # Apply topology events at this segment boundary (t_end).
        # After applying modifications, re-project the algebraic variables
        # onto the new power flow manifold (consistent initial conditions).
        has_topology_change = False
        if t_end in events_at:
            for ev in events_at[t_end]:
                mods = ev.get("mods", [])
                for mod in mods:
                    i, j, dg, db = int(mod[0]), int(mod[1]), float(mod[2]), float(mod[3])
                    G_current[i, j] += dg
                    B_current[i, j] += db
                    has_topology_change = True

        # Re-project algebraic variables for new topology
        if has_topology_change:
            si_next = replace(system_inputs, G=G_current.copy(), B=B_current.copy())
            g_next = _powerflow_eq(si_next)
            solver_next = AssimuloDAESolver(
                _combined_rhs(si_next), g_next
            )
            try:
                y_current = solver_next._project_initial(
                    t_end, x_current, y_current
                )
            except RuntimeError:
                # If re-projection fails, keep the old algebraic variables
                # as a best-effort initial guess
                pass

    wall_elapsed = time.perf_counter() - wall_start

    # Concatenate results
    t_all = np.concatenate(all_t)
    y_all = np.concatenate(all_y, axis=1)
    y_alg_all = np.concatenate(all_y_alg, axis=1)

    v_mag = y_alg_all[:nb]
    v_ang = y_alg_all[nb:]

    return {
        "times": t_all,
        "states": y_all,
        "v_mag": v_mag,
        "v_ang": v_ang,
        "cpu_time": wall_elapsed,
        "solver_cpu_time": total_cpu_time,
        "n_segments": n_segments,
        "stats": all_stats,
    }


# ══════════════════════════════════════════════════════════════════════════
# Accuracy metrics
# ══════════════════════════════════════════════════════════════════════════
def compute_accuracy(rpnn: dict, assim: dict, n_buses: int) -> dict:
    """Compute accuracy metrics between RPNN and Assimulo solutions."""
    n_common = min(len(rpnn["times"]), assim["times"].size)

    # Voltage magnitude
    v_rpnn_mag = rpnn["v_mag"][:n_common, :n_buses]
    v_assim_mag = assim["v_mag"][:, :n_common].T[:, :n_buses]

    mag_diff = v_rpnn_mag - v_assim_mag
    mag_mae = float(np.mean(np.abs(mag_diff)))
    mag_rmse = float(np.sqrt(np.mean(mag_diff**2)))
    mag_max = float(np.max(np.abs(mag_diff)))

    # Voltage angle
    v_rpnn_ang = rpnn["v_ang"][:n_common, :n_buses]
    v_assim_ang = assim["v_ang"][:, :n_common].T[:, :n_buses]

    ang_diff = np.arctan2(
        np.sin(v_rpnn_ang - v_assim_ang),
        np.cos(v_rpnn_ang - v_assim_ang),
    )
    ang_mae = float(np.mean(np.abs(ang_diff)))
    ang_rmse = float(np.sqrt(np.mean(ang_diff**2)))
    ang_max = float(np.max(np.abs(ang_diff)))

    return {
        "n_common": n_common,
        "v_mag_mae": mag_mae,
        "v_mag_rmse": mag_rmse,
        "v_mag_max": mag_max,
        "v_ang_mae": ang_mae,
        "v_ang_rmse": ang_rmse,
        "v_ang_max": ang_max,
    }


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 78)
    print("  CASE 30 MULTI-EVENT TRANSIENT BENCHMARK")
    print("  RPNN (JAX) vs Assimulo/SciPy DAE")
    print("=" * 78)
    print(f"\n  Case:             IEEE 30-bus")
    print(f"  Duration:         {DURATION}s")
    print(f"  Time points:      {NUM_POINTS}")
    print(f"  Generator model:  {GENERATOR_MODEL}")
    print(f"  Component steps:  {COMPONENT_STEPS}")
    print(f"  Multirate iters:  {MULTIRATE_ITERATIONS}")
    print(f"  Tolerances:       atol={ATOL}, rtol={RTOL}")
    print(f"  Speed runs:       {N_SPEED_RUNS}")
    print(f"  Assimulo (IDA):   {'available' if _HAVE_ASSIMULO else 'using SciPy BDF fallback'}")
    print(f"  JAX platform:     {jax.default_backend()}")
    print(f"  JAX float64:      {jax.config.jax_enable_x64}")

    # ── 1. Build the case ────────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print("[1/5] Building IEEE 30-bus case...")

    loader, case_tag = _resolve_case_loader("case30")
    net = loader()

    network, ini_state, pandapower_net, keep_buses, diag = build_case(
        net,
        seed=SEED,
        duration=DURATION,
        num_points=NUM_POINTS,
        generator_model=GENERATOR_MODEL,
        component_steps=COMPONENT_STEPS,
    )

    n_buses = len(keep_buses)
    print(f"  Kept buses: {n_buses} (of {len(net.bus)})")
    print(f"  Keep buses: {keep_buses}")

    # Component summary
    comp_counts: dict[str, int] = {}
    for bus_comps in network.components:
        for comp in bus_comps:
            name = type(comp).__name__
            comp_counts[name] = comp_counts.get(name, 0) + 1
    for name, count in sorted(comp_counts.items()):
        print(f"  {name}: {count}")

    # ── 2. Configure events ──────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print("[2/5] Configuring events...")

    sim = Simulator(
        network,
        verbose=False,
        multirate_iterations=MULTIRATE_ITERATIONS,
        multirate_tol=MULTIRATE_TOL,
        force_second_pass=True,
    )

    events = build_events(sim, network)
    for ev in events:
        print(f"  t={ev['time']:.2f}s  {ev['desc']}")

    # Build time grid with events on boundaries
    event_times = [ev["time"] for ev in events]
    times = build_sample_times(DURATION, NUM_POINTS, event_times)
    print(f"  Time grid: {times.size} points, dt_avg={np.mean(np.diff(times)):.6f}s")

    # ── 3. Run RPNN ──────────────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print("[3/5] Running RPNN solver...")

    rpnn_result = run_rpnn(sim, ini_state, DURATION, NUM_POINTS)

    print(f"  Compile time:  {rpnn_result['compile_time']:.2f}s")
    print(f"  First exec:    {rpnn_result['first_exec']:.4f}s")
    print(f"  Median exec:   {rpnn_result['median_exec']:.6f}s")
    print(f"  Mean exec:     {rpnn_result['mean_exec']:.6f}s")
    for i, t in enumerate(rpnn_result["exec_times"]):
        print(f"    Run {i+1}: {t:.6f}s")

    v_rpnn = rpnn_result["v_mag"]
    v_valid = v_rpnn[np.isfinite(v_rpnn)]
    rpnn_stable = v_valid.size > 0 and np.min(v_valid) > 0.3 and np.max(v_valid) < 1.8
    print(f"  Stable: {rpnn_stable}")
    if v_valid.size:
        print(f"  V range: [{np.min(v_valid):.4f}, {np.max(v_valid):.4f}] p.u.")
    print(f"  Generators: {len(rpnn_result['generator_map'])} buses with generators")

    # ── 4. Run Assimulo ──────────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print("[4/5] Running Assimulo/SciPy solver...")

    assimulo_inputs = build_assimulo_inputs(
        pandapower_net, keep_buses, generator_model=GENERATOR_MODEL
    )

    # Warmup
    print("  Warmup run...")
    _ = run_assimulo_multi_event(assimulo_inputs, events, times)

    # Timed runs
    assim_times_list = []
    assim_result = None
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo_multi_event(assimulo_inputs, events, times)
        elapsed = time.perf_counter() - t0
        assim_times_list.append(elapsed)
        if assim_result is None:
            assim_result = r
        backend = "IDA" if _HAVE_ASSIMULO else "SciPy BDF"
        print(f"  Run {i+1}: {elapsed:.4f}s ({backend}, {r['n_segments']} segments)")

    assim_median = float(np.median(assim_times_list))
    assim_mean = float(np.mean(assim_times_list))

    v_assim = assim_result["v_mag"][:, :assim_result["times"].size]
    v_assim_valid = v_assim[np.isfinite(v_assim)]
    assim_stable = v_assim_valid.size > 0
    if assim_stable:
        print(f"  V range: [{np.min(v_assim_valid):.4f}, {np.max(v_assim_valid):.4f}] p.u.")

    # ── 5. Compare ───────────────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print("[5/5] Computing accuracy metrics...")

    accuracy = compute_accuracy(rpnn_result, assim_result, n_buses)

    # ── Results ──────────────────────────────────────────────────────────
    solver_label = "Assimulo IDA" if _HAVE_ASSIMULO else "SciPy BDF (fallback)"

    print(f"\n{'═'*78}")
    print("  RESULTS SUMMARY")
    print(f"{'═'*78}")

    print(f"\n  ┌── EXECUTION SPEED ──────────────────────────────────────┐")
    print(f"  │  RPNN JIT compile:    {rpnn_result['compile_time']:>8.2f}s                       │")
    print(f"  │  RPNN first exec:     {rpnn_result['first_exec']:>8.4f}s                       │")
    print(f"  │  RPNN cached (median):{rpnn_result['median_exec']:>10.6f}s                     │")
    print(f"  │  {solver_label} (median): {assim_median:>8.4f}s                       │")
    speedup = assim_median / rpnn_result["median_exec"] if rpnn_result["median_exec"] > 0 else float("inf")
    print(f"  │                                                         │")
    print(f"  │  Speedup (cached):    {speedup:>8.1f}x                         │")
    if assim_median > rpnn_result["median_exec"]:
        breakeven = int(rpnn_result["compile_time"] / (assim_median - rpnn_result["median_exec"]))
        print(f"  │  Break-even after:    {breakeven:>5d} simulations                  │")
    print(f"  └─────────────────────────────────────────────────────────┘")

    print(f"\n  ┌── ACCURACY (RPNN vs {solver_label}) ────────────────────┐")
    print(f"  │  Voltage magnitude:                                     │")
    print(f"  │    MAE:  {accuracy['v_mag_mae']:.2e} p.u.                               │")
    print(f"  │    RMSE: {accuracy['v_mag_rmse']:.2e} p.u.                               │")
    print(f"  │    MAX:  {accuracy['v_mag_max']:.2e} p.u.                               │")
    print(f"  │  Voltage angle:                                         │")
    print(f"  │    MAE:  {accuracy['v_ang_mae']:.2e} rad ({np.degrees(accuracy['v_ang_mae']):.4e} deg)   │")
    print(f"  │    RMSE: {accuracy['v_ang_rmse']:.2e} rad                               │")
    print(f"  │    MAX:  {accuracy['v_ang_max']:.2e} rad ({np.degrees(accuracy['v_ang_max']):.4e} deg)   │")
    print(f"  └─────────────────────────────────────────────────────────┘")

    print(f"\n  ┌── EVENTS ──────────────────────────────────────────────┐")
    for ev in events:
        print(f"  │  t={ev['time']:.2f}s  {ev['desc']:<49s}│")
    print(f"  │  Total segments ({solver_label}): {assim_result['n_segments']:<27s}│")
    print(f"  └─────────────────────────────────────────────────────────┘")

    print(f"\n{'═'*78}")

    return {
        "rpnn": rpnn_result,
        "assimulo": assim_result,
        "accuracy": accuracy,
        "events": events,
        "speedup": speedup,
    }


if __name__ == "__main__":
    results = main()
