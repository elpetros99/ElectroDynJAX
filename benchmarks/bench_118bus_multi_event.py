#!/usr/bin/env python3
"""IEEE 118-bus RPNN vs Assimulo benchmark with MANY sequential events.

Runs the RPNN solver in an accurate configuration (rk4, schur, 4 steps,
transient generator model, 10 multirate iterations) against Assimulo IDA
on IEEE 118-bus with 10+ sequential events including line outages, bus
faults, fault clearances, and mechanical power steps.

Measures:
  - JIT compilation time
  - Execution time (median of N cached runs)
  - Accuracy vs Assimulo: voltage mag/angle, rotor angle, generator speed
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_118_multi")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    build_sample_times,
    _combined_rhs,
    _powerflow_eq,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import (
    AssimuloDAESolver,
    _HAVE_ASSIMULO,
)

# ══════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════
CASE = "118"
DURATION = 10.0
NUM_POINTS = 1001
GENERATOR_MODEL = "transient"
# Accurate RPNN settings (matching case30 benchmark accuracy)
COMPONENT_INTEGRATOR = "rk4"
VOLTAGE_SOLVER = "schur"
COMPONENT_STEPS = 4
RPNN_HIDDEN = 8
MULTIRATE_ITERATIONS = 10
MULTIRATE_TOL = 1e-8
ATOL = 1e-8
RTOL = 1e-8
N_SPEED_RUNS = 5
SEED = 42


def _discover_lines(network: Network) -> list[tuple[int, int]]:
    """Return (i, j) pairs for all lines in the admittance matrix."""
    G = np.array(network.G)
    B = np.array(network.B)
    nb = G.shape[0]
    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9:
                lines.append((i, j))
    return lines


def _find_generator_buses(sim: Simulator) -> list[int]:
    """Find bus indices that have generator components."""
    gen_buses = []
    for bus_idx, comps in enumerate(sim.components):
        for comp in comps:
            if getattr(comp, "n_states", 0) >= 7 and not getattr(comp, "static", False):
                gen_buses.append(bus_idx)
                break
    return gen_buses


def build_many_events(sim: Simulator, network: Network) -> list[dict]:
    """Add 12 sequential events to the simulator and return descriptions.

    Event schedule (spread over 10s):
      1. t=0.50s  Line outage (line #2)
      2. t=1.00s  Bus fault at bus 3 (G=+1.0)
      3. t=1.15s  Fault clearance at bus 3 (G=-1.0)
      4. t=2.00s  Mechanical power step on gen 0 (Pm+0.05)
      5. t=2.50s  Second line outage (line #4)
      6. t=3.00s  Bus fault at bus 5 (G=+1.0)
      7. t=3.10s  Fault clearance at bus 5 (G=-1.0)
      8. t=4.00s  Third line outage (line #6)
      9. t=5.00s  Bus fault at bus 2 (G=+1.5)
     10. t=5.20s  Fault clearance at bus 2 (G=-1.5)
     11. t=6.50s  Fourth line outage (line #8)
     12. t=8.00s  Mechanical power step on gen 0 (Pm-0.03)
    """
    lines = _discover_lines(network)
    nb = np.array(network.G).shape[0]
    gen_buses = _find_generator_buses(sim)
    events = []

    def _add_line_outage(line_idx, t):
        if line_idx < len(lines):
            i, j = lines[line_idx]
            sim.add_line_outage(i, j, T_event=t)
            events.append({
                "time": t, "type": "line-outage",
                "desc": f"Line {i}-{j} outage",
                "mods": list(sim.events_network[-1]),
            })

    def _add_bus_fault(bus, g, t):
        bus = min(bus, nb - 1)
        sim.add_bus_short_circuit(bus, g_fault=g, b_fault=0.0, T_event=t)
        events.append({
            "time": t, "type": "bus-fault",
            "desc": f"{'Fault' if g > 0 else 'Clear'} at bus {bus} (G={g:+.1f})",
            "mods": list(sim.events_network[-1]),
        })

    def _add_mech_step(gen_bus, delta_pm, t):
        if gen_bus < len(sim.components):
            sim.add_step_event(
                bus_idx=gen_bus, comp_idx=0,
                indices=[4], deltas=[delta_pm], T_event=t,
            )
            events.append({
                "time": t, "type": "mech-step",
                "desc": f"Pm{delta_pm:+.2f} on gen at bus {gen_bus}",
                "mods": [],
            })

    # Event 1: Line outage
    _add_line_outage(2, 0.50)
    # Event 2: Bus fault
    _add_bus_fault(3, +1.0, 1.00)
    # Event 3: Fault clearance
    _add_bus_fault(3, -1.0, 1.15)
    # Event 4: Mechanical step
    if gen_buses:
        _add_mech_step(gen_buses[0], +0.05, 2.00)
    # Event 5: Line outage
    _add_line_outage(4, 2.50)
    # Event 6: Bus fault
    _add_bus_fault(5, +1.0, 3.00)
    # Event 7: Fault clearance
    _add_bus_fault(5, -1.0, 3.10)
    # Event 8: Line outage
    _add_line_outage(6, 4.00)
    # Event 9: Bus fault
    _add_bus_fault(2, +1.5, 5.00)
    # Event 10: Fault clearance
    _add_bus_fault(2, -1.5, 5.20)
    # Event 11: Line outage
    _add_line_outage(8, 6.50)
    # Event 12: Mechanical step
    if gen_buses:
        _add_mech_step(gen_buses[0], -0.03, 8.00)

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
    """Run the RPNN solver; return compile time, exec times, and results."""
    schedule = sim.prepare_events(duration, num_points)
    run_jit = eqx.filter_jit(sim._run_scan)

    # --- Compilation ---
    print("    Compiling JAX program...")
    t0_compile = time.perf_counter()
    compiled = run_jit.lower(initial_state, *schedule, duration, num_points).compile()
    compile_time = time.perf_counter() - t0_compile
    print(f"    Compile time: {compile_time:.2f}s")

    # --- First execution (warms caches) ---
    t0_exec = time.perf_counter()
    result_tuple = compiled(initial_state, *schedule, duration, num_points)
    (t_final, solved, hist, net_final, vm, wf, _) = result_tuple
    jax.block_until_ready(solved)
    first_exec = time.perf_counter() - t0_exec
    print(f"    First exec: {first_exec:.4f}s")

    # --- Timed runs ---
    exec_times = []
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        result_tuple = compiled(initial_state, *schedule, duration, num_points)
        (t_final, solved, hist, net_final, vm, wf, _) = result_tuple
        jax.block_until_ready(solved)
        exec_times.append(time.perf_counter() - t0)
        print(f"    Run {i+1}: {exec_times[-1]:.6f}s")

    # --- Extract results ---
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final, solved, hist)

    history = list(sim.history)
    times_arr = np.array([e[0] for e in history], dtype=float)
    states_arr = np.array([e[1] for e in history], dtype=float)
    voltages = states_arr[:, :, 0, -2:]  # (n_times, n_buses, 2) [mag, ang]

    # Generator map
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
def run_assimulo_multi_event(
    system_inputs,
    events: list[dict],
    times: np.ndarray,
) -> dict:
    """Run Assimulo with multiple sequential events by segmenting the timeline."""
    from dataclasses import replace

    nb = len(system_inputs.load_p)
    G_current = np.array(system_inputs.G, dtype=float, copy=True)
    B_current = np.array(system_inputs.B, dtype=float, copy=True)
    x_current = np.array(system_inputs.x0, dtype=float, copy=True)
    y_current = np.array(system_inputs.y0, dtype=float, copy=True)

    # Only network events create segment boundaries
    net_events = [e for e in events if e.get("mods")]
    event_times = sorted(set(e["time"] for e in net_events))
    boundaries = sorted(set([0.0] + event_times + [float(times[-1])]))

    events_at: dict[float, list[dict]] = {}
    for ev in net_events:
        events_at.setdefault(ev["time"], []).append(ev)

    all_t: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_y_alg: list[np.ndarray] = []
    total_cpu_time = 0.0
    n_segments = 0

    wall_start = time.perf_counter()

    for seg_idx in range(len(boundaries) - 1):
        t_start = boundaries[seg_idx]
        t_end = boundaries[seg_idx + 1]

        eps = 1e-12
        mask = (times >= t_start - eps) & (times <= t_end + eps)
        t_seg = times[mask]
        if t_seg.size < 2:
            t_seg = np.array([t_start, t_end])
        t_seg[0] = t_start
        t_seg[-1] = t_end

        si_current = replace(system_inputs, G=G_current.copy(), B=B_current.copy())
        rhs = _combined_rhs(si_current)
        g_alg = _powerflow_eq(si_current)
        solver = AssimuloDAESolver(rhs, g_alg)

        sol = solver.solve(
            (t_seg[0], t_seg[-1]),
            x_current,
            y0=y_current,
            t_eval=t_seg,
            atol=ATOL, rtol=RTOL,
        )
        total_cpu_time += float(getattr(sol, "cpu_time", 0.0))
        n_segments += 1

        t_arr = np.array(sol.t, dtype=float)
        y_arr = np.array(sol.y, dtype=float)
        y_alg_arr = np.array(sol.y_alg, dtype=float)

        if all_t:
            all_t.append(t_arr[1:])
            all_y.append(y_arr[:, 1:])
            all_y_alg.append(y_alg_arr[:, 1:])
        else:
            all_t.append(t_arr)
            all_y.append(y_arr)
            all_y_alg.append(y_alg_arr)

        x_current = sol.y[:, -1].copy()
        y_current = sol.y_alg[:, -1].copy()

        # Apply topology changes at segment boundary
        has_topology_change = False
        if t_end in events_at:
            for ev in events_at[t_end]:
                for mod in ev.get("mods", []):
                    i, j, dg, db = int(mod[0]), int(mod[1]), float(mod[2]), float(mod[3])
                    G_current[i, j] += dg
                    B_current[i, j] += db
                    has_topology_change = True

        if has_topology_change:
            si_next = replace(system_inputs, G=G_current.copy(), B=B_current.copy())
            g_next = _powerflow_eq(si_next)
            solver_next = AssimuloDAESolver(_combined_rhs(si_next), g_next)
            try:
                y_current = solver_next._project_initial(t_end, x_current, y_current)
            except RuntimeError:
                pass

    wall_elapsed = time.perf_counter() - wall_start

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
    }


# ══════════════════════════════════════════════════════════════════════════
# Accuracy
# ══════════════════════════════════════════════════════════════════════════
def compute_accuracy(rpnn: dict, assim: dict, n_buses: int) -> dict:
    """Compute accuracy metrics between RPNN and Assimulo solutions."""
    n_common = min(len(rpnn["times"]), assim["times"].size)

    v_rpnn_mag = rpnn["v_mag"][:n_common, :n_buses]
    v_assim_mag = assim["v_mag"][:, :n_common].T[:, :n_buses]
    mag_diff = v_rpnn_mag - v_assim_mag

    v_rpnn_ang = rpnn["v_ang"][:n_common, :n_buses]
    v_assim_ang = assim["v_ang"][:, :n_common].T[:, :n_buses]
    ang_diff = np.arctan2(
        np.sin(v_rpnn_ang - v_assim_ang),
        np.cos(v_rpnn_ang - v_assim_ang),
    )

    # Generator state comparison
    rpnn_states = rpnn["states"]
    gen_map = rpnn["generator_map"]
    assim_states = assim["states"]
    # state_size = 9 for transient model
    state_size = 9

    rpnn_deltas, rpnn_omegas = [], []
    for bus_idx, comp_indices in sorted(gen_map.items()):
        for ci in comp_indices:
            rpnn_deltas.append(rpnn_states[:n_common, bus_idx, ci, 0])
            rpnn_omegas.append(rpnn_states[:n_common, bus_idx, ci, 1])

    n_gen_rpnn = len(rpnn_deltas)
    n_gen_assim = assim_states.shape[0] // state_size

    assim_deltas, assim_omegas = [], []
    for g in range(n_gen_assim):
        assim_deltas.append(assim_states[g * state_size, :n_common])
        assim_omegas.append(assim_states[g * state_size + 1, :n_common])

    n_compare = min(n_gen_rpnn, n_gen_assim)
    if n_compare > 0:
        delta_diff = np.array(rpnn_deltas[:n_compare]).T - np.array(assim_deltas[:n_compare]).T
        omega_diff = np.array(rpnn_omegas[:n_compare]).T - np.array(assim_omegas[:n_compare]).T
    else:
        delta_diff = omega_diff = np.zeros(1)

    return {
        "n_common": n_common,
        "n_generators_compared": n_compare,
        "v_mag_mae": float(np.mean(np.abs(mag_diff))),
        "v_mag_rmse": float(np.sqrt(np.mean(mag_diff ** 2))),
        "v_mag_max": float(np.max(np.abs(mag_diff))),
        "v_ang_mae": float(np.mean(np.abs(ang_diff))),
        "v_ang_rmse": float(np.sqrt(np.mean(ang_diff ** 2))),
        "v_ang_max": float(np.max(np.abs(ang_diff))),
        "delta_mae": float(np.mean(np.abs(delta_diff))),
        "delta_max": float(np.max(np.abs(delta_diff))),
        "omega_mae": float(np.mean(np.abs(omega_diff))),
        "omega_max": float(np.max(np.abs(omega_diff))),
    }


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════
def main():
    total_t0 = time.perf_counter()

    print("=" * 78)
    print("  IEEE 118-BUS MULTI-EVENT TRANSIENT BENCHMARK")
    print("  RPNN (JAX, accurate config) vs Assimulo/SciPy DAE")
    print("=" * 78)
    print(f"\n  Case:             IEEE 118-bus")
    print(f"  Duration:         {DURATION}s")
    print(f"  Time points:      {NUM_POINTS}")
    print(f"  Generator model:  {GENERATOR_MODEL}")
    print(f"  Integrator:       {COMPONENT_INTEGRATOR}")
    print(f"  Voltage solver:   {VOLTAGE_SOLVER}")
    print(f"  Component steps:  {COMPONENT_STEPS}")
    print(f"  RPNN hidden:      {RPNN_HIDDEN}")
    print(f"  Multirate iters:  {MULTIRATE_ITERATIONS}")
    print(f"  Tolerances:       atol={ATOL}, rtol={RTOL}")
    print(f"  Speed runs:       {N_SPEED_RUNS}")
    print(f"  Assimulo (IDA):   {'available' if _HAVE_ASSIMULO else 'using SciPy BDF fallback'}")
    print(f"  JAX platform:     {jax.default_backend()}")
    print(f"  JAX float64:      {jax.config.jax_enable_x64}")

    # ── 1. Build the case ────────────────────────────────────────────────
    print(f"\n{'─' * 78}")
    print("[1/5] Building IEEE 118-bus case...")
    t0_build = time.perf_counter()

    loader, case_tag = _resolve_case_loader(CASE)
    net = loader()

    network, ini_state, pandapower_net, keep_buses, diag = build_case(
        net,
        seed=SEED,
        duration=DURATION,
        num_points=NUM_POINTS,
        generator_model=GENERATOR_MODEL,
        component_integrator=COMPONENT_INTEGRATOR,
        component_steps=COMPONENT_STEPS,
        rpnn_hidden=RPNN_HIDDEN,
    )

    build_time = time.perf_counter() - t0_build
    n_buses = len(keep_buses)
    print(f"  Kept buses: {n_buses} (of {len(net.bus)})")
    print(f"  Build time: {build_time:.2f}s")

    comp_counts: dict[str, int] = {}
    for bus_comps in network.components:
        for comp in bus_comps:
            name = type(comp).__name__
            comp_counts[name] = comp_counts.get(name, 0) + 1
    for name, count in sorted(comp_counts.items()):
        print(f"    {name}: {count}")

    # ── 2. Configure events ──────────────────────────────────────────────
    print(f"\n{'─' * 78}")
    print("[2/5] Configuring 12 sequential events...")

    sim = Simulator(
        network,
        verbose=False,
        voltage_residual_solver=VOLTAGE_SOLVER,
        multirate_iterations=MULTIRATE_ITERATIONS,
        multirate_tol=MULTIRATE_TOL,
        force_second_pass=True,
    )

    events = build_many_events(sim, network)
    print(f"  Total events: {len(events)}")
    for ev in events:
        print(f"    t={ev['time']:.2f}s  {ev['desc']}")

    event_times = [ev["time"] for ev in events]
    times = build_sample_times(DURATION, NUM_POINTS, event_times)
    print(f"  Time grid: {times.size} points, dt_avg={np.mean(np.diff(times)):.6f}s")

    # ── 3. Run RPNN ──────────────────────────────────────────────────────
    print(f"\n{'─' * 78}")
    print("[3/5] Running RPNN solver (accurate config)...")

    rpnn_result = run_rpnn(sim, ini_state, DURATION, NUM_POINTS)

    v_rpnn = rpnn_result["v_mag"]
    v_valid = v_rpnn[np.isfinite(v_rpnn)]
    rpnn_stable = v_valid.size > 0 and np.min(v_valid) > 0.1 and np.max(v_valid) < 2.0
    print(f"  Stable: {rpnn_stable}")
    if v_valid.size:
        print(f"  V range: [{np.min(v_valid):.4f}, {np.max(v_valid):.4f}] p.u.")
    print(f"  Generators: {len(rpnn_result['generator_map'])} buses with generators")

    # ── 4. Run Assimulo ──────────────────────────────────────────────────
    print(f"\n{'─' * 78}")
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
        print(f"  Run {i + 1}: {elapsed:.4f}s ({backend}, {r['n_segments']} segments)")

    assim_median = float(np.median(assim_times_list))
    assim_mean = float(np.mean(assim_times_list))

    v_assim = assim_result["v_mag"][:, :assim_result["times"].size]
    v_assim_valid = v_assim[np.isfinite(v_assim)]
    if v_assim_valid.size > 0:
        print(f"  V range: [{np.min(v_assim_valid):.4f}, {np.max(v_assim_valid):.4f}] p.u.")

    # ── 5. Accuracy ──────────────────────────────────────────────────────
    print(f"\n{'─' * 78}")
    print("[5/5] Computing accuracy metrics...")

    accuracy = compute_accuracy(rpnn_result, assim_result, n_buses)

    # ══════════════════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════════════════
    solver_label = "Assimulo IDA" if _HAVE_ASSIMULO else "SciPy BDF (fallback)"
    speedup = assim_median / rpnn_result["median_exec"] if rpnn_result["median_exec"] > 0 else float("inf")
    total_time = time.perf_counter() - total_t0

    print(f"\n{'=' * 78}")
    print("  RESULTS SUMMARY")
    print(f"  IEEE 118-bus | {DURATION}s | {NUM_POINTS} pts | {len(events)} events | {GENERATOR_MODEL}")
    print(f"{'=' * 78}")

    print(f"\n  COMPILATION TIME")
    print(f"  ────────────────────────────────────────────────────")
    print(f"    RPNN JIT compile:     {rpnn_result['compile_time']:>8.2f}s")

    print(f"\n  EXECUTION TIME (after JIT, median of {N_SPEED_RUNS} runs)")
    print(f"  ────────────────────────────────────────────────────")
    print(f"    RPNN cached:          {rpnn_result['median_exec']:>10.6f}s")
    print(f"    RPNN mean:            {rpnn_result['mean_exec']:>10.6f}s")
    print(f"    RPNN first exec:      {rpnn_result['first_exec']:>10.4f}s")
    for i, t in enumerate(rpnn_result["exec_times"]):
        print(f"      run {i + 1}:             {t:>10.6f}s")
    print(f"    {solver_label:22s} {assim_median:>10.4f}s (median)")
    print(f"    {' ' * 22} {assim_mean:>10.4f}s (mean)")
    for i, t in enumerate(assim_times_list):
        print(f"      run {i + 1}:             {t:>10.4f}s")

    print(f"\n  SPEEDUP")
    print(f"  ────────────────────────────────────────────────────")
    print(f"    RPNN vs {solver_label}: {speedup:>8.1f}x")
    if assim_median > rpnn_result["median_exec"]:
        breakeven = int(rpnn_result["compile_time"] / (assim_median - rpnn_result["median_exec"]))
        print(f"    Break-even after:      {breakeven:>5d} simulations")

    print(f"\n  ACCURACY (RPNN vs {solver_label})")
    print(f"  ────────────────────────────────────────────────────")
    print(f"    Common time points:    {accuracy['n_common']}")
    print(f"    Generators compared:   {accuracy['n_generators_compared']}")
    print(f"")
    print(f"    Voltage magnitude:")
    print(f"      MAE:   {accuracy['v_mag_mae']:.2e} p.u.")
    print(f"      RMSE:  {accuracy['v_mag_rmse']:.2e} p.u.")
    print(f"      MAX:   {accuracy['v_mag_max']:.2e} p.u.")
    print(f"    Voltage angle:")
    print(f"      MAE:   {accuracy['v_ang_mae']:.2e} rad  ({np.degrees(accuracy['v_ang_mae']):.4e} deg)")
    print(f"      RMSE:  {accuracy['v_ang_rmse']:.2e} rad")
    print(f"      MAX:   {accuracy['v_ang_max']:.2e} rad  ({np.degrees(accuracy['v_ang_max']):.4e} deg)")
    print(f"    Rotor angle (delta):")
    print(f"      MAE:   {accuracy['delta_mae']:.2e} rad  ({np.degrees(accuracy['delta_mae']):.4e} deg)")
    print(f"      MAX:   {accuracy['delta_max']:.2e} rad  ({np.degrees(accuracy['delta_max']):.4e} deg)")
    print(f"    Generator speed (omega):")
    print(f"      MAE:   {accuracy['omega_mae']:.2e} rad/s")
    print(f"      MAX:   {accuracy['omega_max']:.2e} rad/s")

    print(f"\n  EVENTS")
    print(f"  ────────────────────────────────────────────────────")
    for ev in events:
        print(f"    t={ev['time']:>5.2f}s  {ev['desc']}")
    print(f"    Assimulo segments: {assim_result['n_segments']}")

    print(f"\n  TOTAL BENCHMARK TIME: {total_time:.1f}s")
    print(f"{'=' * 78}")

    return {
        "rpnn": rpnn_result,
        "assimulo": assim_result,
        "accuracy": accuracy,
        "events": events,
        "speedup": speedup,
    }


if __name__ == "__main__":
    results = main()
