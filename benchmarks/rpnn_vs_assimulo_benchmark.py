#!/usr/bin/env python3
"""Benchmark RPNN transient solver vs Assimulo IDA on IEEE Case 9.

Measures: execution speed, JIT compilation time, accuracy, and precision.
Uses the repo's existing compare_assimulo_rpnn infrastructure.
"""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _prepare_case,
    _simulate_with_rpnn,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    run_assimulo,
    compute_assimulo_currents,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO

# ── Configuration ──────────────────────────────────────────────────────────
CASE = "9"
DURATION = 2.0
NUM_POINTS = 201
EVENT_SPEC = {
    "type": "mechanical-step",
    "time": 0.3,
    "magnitude": 0.1,
}
ATOL = 1e-9
RTOL = 1e-9
N_SPEED_RUNS = 5


def main():
    print("=" * 72)
    print("  RPNN vs ASSIMULO TRANSIENT BENCHMARK")
    print("=" * 72)
    print(f"\n  Case: IEEE {CASE}")
    print(f"  Duration: {DURATION}s, Points: {NUM_POINTS}")
    print(f"  Event: Pm+{EVENT_SPEC['magnitude']} at t={EVENT_SPEC['time']}s")
    print(f"  Assimulo IDA available: {_HAVE_ASSIMULO}")
    print(f"  Solver tolerances: atol={ATOL}, rtol={RTOL}")
    print()

    # ── Prepare case ──────────────────────────────────────────────────────
    print("[1/4] Preparing case...")
    prepared = _prepare_case(
        CASE, DURATION, NUM_POINTS, EVENT_SPEC, verbose=False
    )
    keep_buses = prepared["keep_buses"]
    net = prepared["pandapower_net"]

    # ── Build time grid ───────────────────────────────────────────────────
    event_time = float(prepared["event_time"])
    times = np.linspace(0.0, DURATION, NUM_POINTS, dtype=float)
    times[0] = 0.0
    times[-1] = DURATION
    if not np.any(np.isclose(times, event_time, atol=1e-12)):
        nearest = int(np.argmin(np.abs(times - event_time)))
        times[nearest] = event_time
        for idx in range(1, times.size):
            if times[idx] <= times[idx - 1]:
                times[idx] = np.nextafter(times[idx - 1], float("inf"))

    # ── Assimulo IDA benchmark ────────────────────────────────────────────
    print("\n[2/4] Running Assimulo IDA solver...")
    assimulo_inputs = build_assimulo_inputs(net, keep_buses)

    # Warmup
    _ = run_assimulo(
        assimulo_inputs, times,
        prepared["event_type"], event_time, prepared["event_payload"],
        atol=ATOL, rtol=RTOL,
    )
    print("  Warmup complete")

    # Timed runs
    assim_times_list = []
    assim_result = None
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo(
            assimulo_inputs, times,
            prepared["event_type"], event_time, prepared["event_payload"],
            atol=ATOL, rtol=RTOL,
        )
        elapsed = time.perf_counter() - t0
        assim_times_list.append(elapsed)
        if assim_result is None:
            assim_result = r
        solver_backend = "IDA" if _HAVE_ASSIMULO else "SciPy BDF"
        print(f"  Run {i+1}: {elapsed:.4f}s ({solver_backend})")

    assim_median = float(np.median(assim_times_list))
    assim_mean = float(np.mean(assim_times_list))

    # ── RPNN benchmark (with compilation) ────────────────────────────────
    print("\n[3/4] Running RPNN solver...")

    # First run includes JIT compilation
    compile_start = time.perf_counter()
    rpnn_result_first = _simulate_with_rpnn(prepared, times, use_jit=True)
    compile_total = time.perf_counter() - compile_start
    rpnn_compile_time = rpnn_result_first["compile_time"]
    rpnn_exec_first = rpnn_result_first["cpu_time"]
    print(f"  First run (JIT compile): {rpnn_compile_time:.4f}s compile, {rpnn_exec_first:.6f}s exec")
    print(f"  Total first run: {compile_total:.4f}s")

    # Subsequent cached runs
    rpnn_times_list = []
    rpnn_result = None
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        r = _simulate_with_rpnn(prepared, times, use_jit=True)
        elapsed = time.perf_counter() - t0
        rpnn_times_list.append(r["cpu_time"])
        if rpnn_result is None:
            rpnn_result = r
        print(f"  Run {i+1}: {r['cpu_time']:.6f}s")

    rpnn_median = float(np.median(rpnn_times_list))
    rpnn_mean = float(np.mean(rpnn_times_list))

    # ── Accuracy comparison ──────────────────────────────────────────────
    print("\n[4/4] Computing accuracy metrics...")

    # Voltage comparison
    volt_rpnn = rpnn_result["voltages_full"]  # (n_times, n_buses, 2) [mag, ang]
    volt_assim_mag = assim_result["v_mag"].T  # (n_times, n_buses)
    volt_assim_ang = assim_result["v_ang"].T

    mag_diff = volt_rpnn[:, :, 0] - volt_assim_mag
    ang_diff = np.arctan2(
        np.sin(volt_rpnn[:, :, 1] - volt_assim_ang),
        np.cos(volt_rpnn[:, :, 1] - volt_assim_ang),
    )

    # Current comparison
    currents_rpnn_net = rpnn_result["currents_network_full"]
    currents_rpnn_cmp = rpnn_result["currents_components_full"]
    assim_currents = compute_assimulo_currents(assim_result, assimulo_inputs)
    currents_assim_net = np.array(assim_currents.network)
    currents_assim_cmp = np.array(assim_currents.components)

    curr_rpnn_c = currents_rpnn_net[..., 0] + 1j * currents_rpnn_net[..., 1]
    curr_assim_c = currents_assim_net[..., 0] + 1j * currents_assim_net[..., 1]
    curr_diff_mag = np.abs(curr_rpnn_c) - np.abs(curr_assim_c)

    # Generator state comparison (delta, omega)
    # Extract from RPNN states
    rpnn_states = rpnn_result["states_full"]
    gen_map = rpnn_result.get("generator_map", {})
    n_gen = len(gen_map) if gen_map else assimulo_inputs.gen_buses.size

    # Extract from Assimulo states
    state_size = assimulo_inputs.state_size
    assim_states = assim_result["states"]  # (n_states, n_times)

    rpnn_deltas = []
    rpnn_omegas = []
    for bus_idx, comp_indices in sorted(gen_map.items()):
        for comp_idx in comp_indices:
            delta = rpnn_states[:, bus_idx, comp_idx, 0]
            omega = rpnn_states[:, bus_idx, comp_idx, 1]
            rpnn_deltas.append(delta)
            rpnn_omegas.append(omega)

    assim_deltas = []
    assim_omegas = []
    for g in range(n_gen):
        assim_deltas.append(assim_states[g * state_size, :])
        assim_omegas.append(assim_states[g * state_size + 1, :])

    if rpnn_deltas and assim_deltas:
        rpnn_delta_arr = np.array(rpnn_deltas).T  # (n_times, n_gen)
        rpnn_omega_arr = np.array(rpnn_omegas).T
        assim_delta_arr = np.array(assim_deltas).T
        assim_omega_arr = np.array(assim_omegas).T

        delta_diff = rpnn_delta_arr - assim_delta_arr
        omega_diff = rpnn_omega_arr - assim_omega_arr
    else:
        delta_diff = np.zeros(1)
        omega_diff = np.zeros(1)

    # ── Print results ────────────────────────────────────────────────────
    solver_label = "Assimulo IDA" if _HAVE_ASSIMULO else "SciPy BDF (fallback)"

    print(f"\n{'=' * 72}")
    print("  RESULTS")
    print(f"{'=' * 72}")

    print(f"\n  --- EXECUTION SPEED ---")
    print(f"  RPNN (JIT cached):     {rpnn_median:.6f}s  (median of {N_SPEED_RUNS})")
    print(f"  RPNN (first compile):  {rpnn_compile_time:.4f}s compile + {rpnn_exec_first:.6f}s exec")
    print(f"  {solver_label}:  {assim_median:.4f}s  (median of {N_SPEED_RUNS})")
    speedup = assim_median / rpnn_median if rpnn_median > 0 else float("inf")
    print(f"\n  Speedup (RPNN vs {solver_label}): {speedup:.1f}x")
    compile_amortized = rpnn_compile_time / (speedup if speedup > 1 else 1)
    print(f"  JIT compilation overhead: {rpnn_compile_time:.2f}s")
    print(f"  Break-even after ~{int(rpnn_compile_time / (assim_median - rpnn_median)) if assim_median > rpnn_median else 1} simulations")

    print(f"\n  --- ACCURACY: RPNN vs {solver_label} ---")
    print(f"  Voltage magnitude:")
    print(f"    MAE:  {np.mean(np.abs(mag_diff)):.2e} p.u.")
    print(f"    RMSE: {np.sqrt(np.mean(mag_diff**2)):.2e} p.u.")
    print(f"    MAX:  {np.max(np.abs(mag_diff)):.2e} p.u.")

    print(f"  Voltage angle:")
    print(f"    MAE:  {np.mean(np.abs(ang_diff)):.2e} rad ({np.degrees(np.mean(np.abs(ang_diff))):.4e} deg)")
    print(f"    RMSE: {np.sqrt(np.mean(ang_diff**2)):.2e} rad")
    print(f"    MAX:  {np.max(np.abs(ang_diff)):.2e} rad ({np.degrees(np.max(np.abs(ang_diff))):.4e} deg)")

    print(f"  Current magnitude:")
    print(f"    MAE:  {np.mean(np.abs(curr_diff_mag)):.2e} p.u.")
    print(f"    MAX:  {np.max(np.abs(curr_diff_mag)):.2e} p.u.")

    print(f"  Rotor angle (delta):")
    print(f"    MAE:  {np.mean(np.abs(delta_diff)):.2e} rad ({np.degrees(np.mean(np.abs(delta_diff))):.4e} deg)")
    print(f"    MAX:  {np.max(np.abs(delta_diff)):.2e} rad ({np.degrees(np.max(np.abs(delta_diff))):.4e} deg)")

    print(f"  Generator speed (omega):")
    print(f"    MAE:  {np.mean(np.abs(omega_diff)):.2e} rad/s")
    print(f"    MAX:  {np.max(np.abs(omega_diff)):.2e} rad/s")

    # Per-generator breakdown
    if rpnn_deltas and len(rpnn_deltas) > 1:
        print(f"\n  --- PER-GENERATOR MAX ERROR ---")
        for g in range(min(len(rpnn_deltas), len(assim_deltas))):
            d_err = np.max(np.abs(delta_diff[:, g]))
            o_err = np.max(np.abs(omega_diff[:, g]))
            print(f"    Gen {g}: delta_max={d_err:.2e} rad, omega_max={o_err:.2e} rad/s")

    # RPNN solver diagnostics
    newton_iters = rpnn_result.get("newton_iterations_full", np.array([]))
    if len(newton_iters):
        print(f"\n  --- RPNN SOLVER DIAGNOSTICS ---")
        print(f"    Avg Newton iterations: {np.mean(newton_iters):.2f}")
        print(f"    Max Newton iterations: {np.max(newton_iters)}")
        limit_hits = rpnn_result.get("newton_limit_hits", np.array([]))
        if len(limit_hits):
            print(f"    Newton limit reached: {np.sum(limit_hits)} times ({100*np.mean(limit_hits):.1f}%)")

    # Assimulo solver stats
    if assim_result.get("stats"):
        stats = assim_result["stats"]
        print(f"\n  --- {solver_label} DIAGNOSTICS ---")
        for key in ["steps", "nsteps", "nfev", "njev", "nlu",
                     "nonlin_solv_iters", "method"]:
            if key in stats:
                print(f"    {key}: {stats[key]}")

    print(f"\n  --- PRECISION (numerical consistency) ---")
    # Current mismatch: network I vs component I (should be zero for exact solution)
    rpnn_mismatch = rpnn_result.get("currents_mismatch_full", np.array([]))
    if len(rpnn_mismatch):
        print(f"    RPNN I_net - I_comp mismatch: {np.max(np.abs(rpnn_mismatch)):.2e}")

    assim_net_cmp_diff = np.abs(currents_assim_net - currents_assim_cmp)
    print(f"    {solver_label} I_net - I_comp mismatch: {np.max(assim_net_cmp_diff):.2e}")

    print(f"\n{'=' * 72}")


if __name__ == "__main__":
    main()
