#!/usr/bin/env python3
"""Optimized RPNN vs Assimulo IDA benchmark.

Goal: Beat Assimulo IDA on IEEE Case 9 with transient generators,
10s simulation, 400 steps, using Schur voltage solver and JAX caching.
"""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
# Enable compilation cache so 2nd+ runs skip compilation entirely
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_benchmark")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _simulate_with_rpnn,
)
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    build_sample_times,
    configure_simulator_event,
    run_assimulo,
    compute_assimulo_currents,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO

# ── Configuration ──────────────────────────────────────────────────────────
CASE = os.environ.get("BENCH_CASE", "9")
DURATION = float(os.environ.get("BENCH_DURATION", "10.0"))
NUM_POINTS = int(os.environ.get("BENCH_POINTS", "401"))
EVENT_SPEC = {
    "type": "mechanical-step",
    "time": 1.0,
    "magnitude": 0.1,
}
ATOL = 1e-9
RTOL = 1e-9
N_SPEED_RUNS = int(os.environ.get("BENCH_RUNS", "5"))

# Optimization configs to benchmark
CONFIGS = {
    "baseline": {
        "component_integrator": "diffrax",
        "component_diffrax_solver": "kvaerno5",
        "voltage_residual_solver": "newton",
        "component_steps": 4,
        "rpnn_hidden": 8,
        "generator_model": "classic",
    },
    "transient_schur": {
        "component_integrator": "diffrax",
        "component_diffrax_solver": "kvaerno5",
        "voltage_residual_solver": "schur",
        "component_steps": 4,
        "rpnn_hidden": 8,
        "generator_model": "transient",
    },
    "fast_rk4_schur": {
        "component_integrator": "rk4",
        "component_diffrax_solver": "kvaerno5",  # unused with rk4
        "voltage_residual_solver": "schur",
        "component_steps": 2,
        "rpnn_hidden": 8,
        "generator_model": "classic",
    },
    "fast_rk4_chord": {
        "component_integrator": "rk4",
        "component_diffrax_solver": "kvaerno5",
        "voltage_residual_solver": "chord",
        "component_steps": 2,
        "rpnn_hidden": 8,
        "generator_model": "classic",
    },
    "transient_rk4_schur": {
        "component_integrator": "rk4",
        "component_diffrax_solver": "kvaerno5",
        "voltage_residual_solver": "schur",
        "component_steps": 4,
        "rpnn_hidden": 8,
        "generator_model": "transient",
    },
}


def prepare_and_run(config_name, config):
    """Prepare case and run both Assimulo and RPNN with given config."""
    gen_model = config.get("generator_model", "classic")
    print(f"\n{'=' * 72}")
    print(f"  CONFIG: {config_name}")
    print(f"  integrator={config['component_integrator']}, "
          f"voltage_solver={config['voltage_residual_solver']}, "
          f"steps={config['component_steps']}, model={gen_model}")
    print(f"{'=' * 72}")

    loader, case_tag = _resolve_case_loader(CASE)
    net = loader()

    network, ini_state, pandapower_net, keep_buses, _diag = build_case(
        net,
        duration=DURATION,
        num_points=NUM_POINTS,
        component_integrator=config["component_integrator"],
        component_diffrax_solver=config["component_diffrax_solver"],
        rpnn_hidden=config["rpnn_hidden"],
        component_steps=config["component_steps"],
        generator_model=gen_model,
    )

    sim = Simulator(
        network=network,
        voltage_residual_solver=config["voltage_residual_solver"],
    )

    # Configure event
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, EVENT_SPEC, generator_model=gen_model,
    )

    # Build time grid
    times = build_sample_times(DURATION, NUM_POINTS, [event_time])

    # ── Assimulo IDA ──────────────────────────────────────────────────────
    print("\n  [Assimulo IDA]")
    assimulo_inputs = build_assimulo_inputs(
        pandapower_net, keep_buses, generator_model=gen_model,
    )
    # Warmup
    _ = run_assimulo(
        assimulo_inputs, times,
        event_type, event_time, event_payload,
        atol=ATOL, rtol=RTOL,
    )
    # Timed
    assim_times_list = []
    assim_result = None
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo(
            assimulo_inputs, times,
            event_type, event_time, event_payload,
            atol=ATOL, rtol=RTOL,
        )
        elapsed = time.perf_counter() - t0
        assim_times_list.append(elapsed)
        if assim_result is None:
            assim_result = r
    assim_median = float(np.median(assim_times_list))
    print(f"    Runs: {['%.4f' % t for t in assim_times_list]}")
    print(f"    Median: {assim_median:.4f}s")

    # ── RPNN ──────────────────────────────────────────────────────────────
    print("\n  [RPNN]")
    prepared = {
        "case_tag": case_tag,
        "simulator": sim,
        "initial_state": ini_state,
        "pandapower_net": pandapower_net,
        "keep_buses": keep_buses,
        "event_type": event_type,
        "event_time": event_time,
        "event_time_requested": float(EVENT_SPEC["time"]),
        "event_payload": event_payload,
        "integrator": config["component_integrator"],
        "component_diffrax_solver": config["component_diffrax_solver"],
        "component_rtol": 1e-6,
        "component_atol": 1e-9,
        "rpnn_hidden": config["rpnn_hidden"],
        "component_steps": config["component_steps"],
        "voltage_residual_solver": config["voltage_residual_solver"],
    }

    # First run (compile)
    t0 = time.perf_counter()
    rpnn_first = _simulate_with_rpnn(prepared, times, use_jit=True)
    first_total = time.perf_counter() - t0
    compile_time = rpnn_first["compile_time"]
    exec_first = rpnn_first["cpu_time"]
    print(f"    Compile: {compile_time:.2f}s, First exec: {exec_first:.4f}s")

    # Cached runs
    rpnn_times_list = []
    rpnn_result = None
    for i in range(N_SPEED_RUNS):
        r = _simulate_with_rpnn(prepared, times, use_jit=True)
        rpnn_times_list.append(r["cpu_time"])
        if rpnn_result is None:
            rpnn_result = r
    rpnn_median = float(np.median(rpnn_times_list))
    print(f"    Runs: {['%.4f' % t for t in rpnn_times_list]}")
    print(f"    Median: {rpnn_median:.4f}s")

    # ── Accuracy ──────────────────────────────────────────────────────────
    volt_rpnn = rpnn_result["voltages_full"]
    volt_assim_mag = assim_result["v_mag"].T
    volt_assim_ang = assim_result["v_ang"].T
    mag_diff = volt_rpnn[:, :, 0] - volt_assim_mag
    ang_diff = np.arctan2(
        np.sin(volt_rpnn[:, :, 1] - volt_assim_ang),
        np.cos(volt_rpnn[:, :, 1] - volt_assim_ang),
    )

    # Generator states
    state_size = assimulo_inputs.state_size
    n_gen = assimulo_inputs.gen_buses.size
    assim_states = assim_result["states"]
    rpnn_states = rpnn_result["states_full"]
    gen_map = rpnn_result.get("generator_map", {})

    rpnn_deltas, rpnn_omegas = [], []
    for bus_idx, comp_indices in sorted(gen_map.items()):
        for comp_idx in comp_indices:
            rpnn_deltas.append(rpnn_states[:, bus_idx, comp_idx, 0])
            rpnn_omegas.append(rpnn_states[:, bus_idx, comp_idx, 1])

    assim_deltas, assim_omegas = [], []
    for g in range(n_gen):
        assim_deltas.append(assim_states[g * state_size, :])
        assim_omegas.append(assim_states[g * state_size + 1, :])

    if rpnn_deltas and assim_deltas:
        delta_diff = np.array(rpnn_deltas).T - np.array(assim_deltas).T
        omega_diff = np.array(rpnn_omegas).T - np.array(assim_omegas).T
    else:
        delta_diff = omega_diff = np.zeros(1)

    speedup = assim_median / rpnn_median if rpnn_median > 0 else float("inf")
    breakeven = int(compile_time / max(assim_median - rpnn_median, 1e-9)) if assim_median > rpnn_median else 0

    print(f"\n  --- RESULTS ---")
    print(f"    Speedup: {speedup:.2f}x {'(RPNN FASTER)' if speedup < 1 else '(Assimulo faster)'}")
    if breakeven > 0:
        print(f"    Break-even: {breakeven} runs (to amortize {compile_time:.1f}s compile)")
    print(f"    V_mag MAE:  {np.mean(np.abs(mag_diff)):.2e}")
    print(f"    V_mag MAX:  {np.max(np.abs(mag_diff)):.2e}")
    print(f"    V_ang MAX:  {np.max(np.abs(ang_diff)):.2e} rad")
    print(f"    delta MAX:  {np.max(np.abs(delta_diff)):.2e} rad")
    print(f"    omega MAX:  {np.max(np.abs(omega_diff)):.2e} rad/s")

    return {
        "config": config_name,
        "assim_median": assim_median,
        "rpnn_median": rpnn_median,
        "rpnn_compile": compile_time,
        "speedup": speedup,
        "vmag_mae": float(np.mean(np.abs(mag_diff))),
        "vmag_max": float(np.max(np.abs(mag_diff))),
        "vang_max": float(np.max(np.abs(ang_diff))),
        "delta_max": float(np.max(np.abs(delta_diff))),
        "omega_max": float(np.max(np.abs(omega_diff))),
    }


def main():
    print("=" * 72)
    print("  OPTIMIZED RPNN vs ASSIMULO IDA BENCHMARK")
    print(f"  Case {CASE}, {DURATION}s, {NUM_POINTS} steps")
    print(f"  Event: Pm+{EVENT_SPEC['magnitude']} at t={EVENT_SPEC['time']}s")
    print(f"  Assimulo IDA: {_HAVE_ASSIMULO}")
    print("=" * 72)

    results = []
    for name, cfg in CONFIGS.items():
        try:
            r = prepare_and_run(name, cfg)
            results.append(r)
        except Exception as e:
            print(f"\n  CONFIG {name} FAILED: {e}")
            import traceback
            traceback.print_exc()

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n\n{'=' * 72}")
    print("  SUMMARY TABLE")
    print(f"{'=' * 72}")
    print(f"  {'Config':<25} {'Assimulo':>9} {'RPNN':>9} {'Speedup':>8} {'Compile':>8} {'V_mag MAE':>10} {'delta MAX':>10}")
    print(f"  {'-'*25} {'-'*9} {'-'*9} {'-'*8} {'-'*8} {'-'*10} {'-'*10}")
    for r in results:
        marker = " *" if r["speedup"] < 1 else ""
        print(f"  {r['config']:<25} {r['assim_median']:>8.4f}s {r['rpnn_median']:>8.4f}s "
              f"{r['speedup']:>7.2f}x {r['rpnn_compile']:>7.1f}s "
              f"{r['vmag_mae']:>10.2e} {r['delta_max']:>10.2e}{marker}")

    fastest = min(results, key=lambda r: r["rpnn_median"]) if results else None
    if fastest:
        print(f"\n  Fastest RPNN config: {fastest['config']} ({fastest['rpnn_median']:.4f}s)")
        if fastest["speedup"] < 1:
            print(f"  RPNN is {1/fastest['speedup']:.1f}x FASTER than Assimulo IDA!")
        else:
            print(f"  Still {fastest['speedup']:.1f}x slower than Assimulo")


if __name__ == "__main__":
    main()
