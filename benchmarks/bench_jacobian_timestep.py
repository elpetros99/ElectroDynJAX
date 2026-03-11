#!/usr/bin/env python3
"""Jacobian-based automatic timestep analysis for IEEE test cases.

Computes the system Jacobian, extracts eigenvalues, and recommends
optimal macro timestep (dt) and per-component subcycles for RK4 stability.

Then runs the RPNN solver with those optimal settings and compares to Assimulo.

Usage:
    python benchmarks/bench_jacobian_timestep.py [--case 9|24|118] [--model classic|transient]
"""
import os
import sys
import time
import argparse

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_jacobian")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
    kron_reduce,
)
from time_domain_differentiable.numerics.jacobian_analysis import (
    analyse_from_pandapower,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _simulate_with_rpnn,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    build_sample_times,
    configure_simulator_event,
    run_assimulo,
    compute_assimulo_currents,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO

import pandapower as pp
from pandapower.pypower.makeYbus import makeYbus


def main():
    parser = argparse.ArgumentParser(description="Jacobian-based timestep analysis")
    parser.add_argument("--case", default="9", help="IEEE case (9, 24, 118)")
    parser.add_argument("--model", default="classic", choices=["classic", "transient"])
    parser.add_argument("--integrator", default="rk4", choices=["rk4", "diffrax"])
    parser.add_argument("--voltage-solver", default="schur", choices=["schur", "newton", "chord"])
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--safety-factor", type=float, default=0.8)
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark after analysis")
    parser.add_argument("--n-runs", type=int, default=3, help="Number of timed runs")
    args = parser.parse_args()

    CASE = args.case
    MODEL = args.model
    INTEGRATOR = args.integrator
    DURATION = args.duration
    SAFETY = args.safety_factor

    print("=" * 72)
    print(f"  JACOBIAN-BASED TIMESTEP ANALYSIS: IEEE {CASE}-BUS")
    print(f"  Model: {MODEL}, Integrator: {INTEGRATOR}")
    print(f"  Duration: {DURATION}s, Safety: {SAFETY}")
    print("=" * 72)

    # ── 1. Load case and compute admittance ──────────────────────────────
    loader, tag = _resolve_case_loader(CASE)
    net = loader()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    NB = len(net.bus)
    all_buses = set(range(NB))
    gen_buses = set(net.gen.bus.to_numpy())
    load_buses = set(net.load.bus.to_numpy()) if len(net.load) else set()
    sgen_buses = set(net.sgen.bus.to_numpy()) if len(net.sgen) else set()
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep_buses = sorted(gen_buses.union(load_buses).union(sgen_buses).union({ext_bus}))
    elim_buses = sorted(all_buses - set(keep_buses))

    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y = Ybus.toarray()
    Y_red = kron_reduce(Y, keep_buses, elim_buses)

    print(f"\n  Network: {NB} buses total, {len(keep_buses)} kept, {len(elim_buses)} eliminated")
    print(f"  Generators: {len(gen_buses)} + 1 ext_grid = {len(gen_buses)+1} total")

    # ── 2. Machine parameters (same cycling as build_case) ───────────────
    machine_params_base = {
        0: {
            "H": 23.64, "D": 2.364, "Xd": 0.146, "X_d_dash": 0.0608,
            "Xq": 0.0969, "X_q_dash": 0.0969, "Tdp": 8.96, "Tqp": 0.31,
            "Rs": 0.0, "f_base": 50.0,
        },
        1: {
            "H": 6.4, "D": 1.28, "Xd": 0.8958, "X_d_dash": 0.1198,
            "Xq": 0.8645, "X_q_dash": 0.1969, "Tdp": 6.0, "Tqp": 0.535,
            "Rs": 0.0, "f_base": 50.0,
        },
        2: {
            "H": 3.01, "D": 0.903, "Xd": 1.3125, "X_d_dash": 0.1813,
            "Xq": 1.2578, "X_q_dash": 0.25, "Tdp": 5.89, "Tqp": 0.6,
            "Rs": 0.0, "f_base": 50.0,
        },
    }

    # For 118-bus (or any case with >3 generators), cycle through the params
    gen_buses_arr = net.gen.bus.to_numpy()
    all_gen_buses = [ext_bus] + list(gen_buses_arr)
    n_gen_total = len(all_gen_buses)

    machine_params = {}
    for g_idx in range(n_gen_total):
        mp = machine_params_base[g_idx % len(machine_params_base)]
        machine_params[g_idx] = mp

    # ── 3. Jacobian eigenvalue analysis ──────────────────────────────────
    print("\n  Running Jacobian eigenvalue analysis...")
    t0 = time.perf_counter()
    analysis = analyse_from_pandapower(
        net, keep_buses, Y_red,
        model=MODEL, integrator=INTEGRATOR,
        duration=DURATION, safety_factor=SAFETY,
        verbose=True, machine_params=machine_params,
    )
    analysis_time = time.perf_counter() - t0
    print(f"\n  Analysis completed in {analysis_time:.3f}s")

    dt_rec = analysis["dt_recommendation"]["dt_recommended"]
    num_points_rec = analysis["recommended_num_points"]
    steps_rec = analysis["recommended_component_steps"]

    print(f"\n  ═══ RECOMMENDATIONS ═══")
    print(f"  Optimal dt:              {dt_rec*1000:.2f} ms")
    print(f"  Optimal num_points:      {num_points_rec} (for {DURATION}s)")
    print(f"  Optimal component_steps: {steps_rec}")

    # ── 4. Comparison with heuristic ─────────────────────────────────────
    from time_domain_differentiable.components.subcycle_heuristics import (
        estimate_synchronous_subcycles,
    )
    heuristic_subcycles = []
    for g_idx in range(n_gen_total):
        mp = machine_params[g_idx]
        sc = estimate_synchronous_subcycles(mp, dt_rec, model=MODEL)
        heuristic_subcycles.append(sc)

    print(f"\n  --- Heuristic vs Jacobian subcycles (at dt={dt_rec*1000:.2f}ms) ---")
    print(f"  {'Gen':>4} {'Heuristic':>10} {'Jacobian':>10}")
    for g_idx in range(min(n_gen_total, 20)):  # show first 20
        jac_sc = analysis["component_subcycles"][g_idx]["subcycles"] if g_idx < len(analysis["component_subcycles"]) else "?"
        print(f"  {g_idx:4d} {heuristic_subcycles[g_idx]:10d} {jac_sc:>10}")
    if n_gen_total > 20:
        print(f"  ... ({n_gen_total - 20} more generators)")

    print(f"\n  Heuristic max: {max(heuristic_subcycles)}")
    print(f"  Jacobian max:  {steps_rec}")

    if not args.benchmark:
        print(f"\n  Add --benchmark to run speed comparison with optimal settings")
        return analysis

    # ── 5. Benchmark with optimal settings ───────────────────────────────
    print(f"\n\n{'='*72}")
    print(f"  BENCHMARK: Optimal vs Default settings")
    print(f"{'='*72}")

    EVENT_SPEC = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
    N_RUNS = args.n_runs

    configs = [
        ("default_steps=2", INTEGRATOR, args.voltage_solver, 2, MODEL, 401),
        (f"jacobian_steps={steps_rec}", INTEGRATOR, args.voltage_solver, steps_rec, MODEL, num_points_rec),
    ]

    # Limit num_points to practical range
    for i, (name, integ, vsolver, steps, gmodel, npts) in enumerate(configs):
        npts = min(npts, 2001)  # cap for benchmark practicality
        npts = max(npts, 51)
        configs[i] = (name, integ, vsolver, steps, gmodel, npts)

    results = []
    for name, integ, vsolver, steps, gmodel, npts in configs:
        print(f"\n{'='*72}")
        print(f"  CONFIG: {name}")
        print(f"  integrator={integ}, vsolver={vsolver}, steps={steps}, "
              f"model={gmodel}, num_points={npts}")
        print(f"{'='*72}")

        net2 = loader()
        network, ini_state, pp_net, kb, _ = build_case(
            net2, duration=DURATION, num_points=npts,
            component_integrator=integ,
            component_diffrax_solver="kvaerno5",
            rpnn_hidden=8, component_steps=steps,
            generator_model=gmodel,
        )

        sim = Simulator(network=network, voltage_residual_solver=vsolver)
        event_type, event_time, event_payload = configure_simulator_event(
            sim, kb, EVENT_SPEC, generator_model=gmodel,
        )
        times = build_sample_times(DURATION, npts, [event_time])

        # Assimulo
        print("\n  [Assimulo IDA]")
        assimulo_inputs = build_assimulo_inputs(pp_net, kb, generator_model=gmodel)
        _ = run_assimulo(assimulo_inputs, times, event_type, event_time,
                         event_payload, atol=1e-9, rtol=1e-9)
        assim_wall = []
        assim_result = None
        for i in range(N_RUNS):
            t0 = time.perf_counter()
            r = run_assimulo(assimulo_inputs, times, event_type, event_time,
                             event_payload, atol=1e-9, rtol=1e-9)
            elapsed = time.perf_counter() - t0
            assim_wall.append(elapsed)
            if assim_result is None:
                assim_result = r
            print(f"    Run {i+1}: {elapsed:.3f}s")
        assim_med = float(np.median(assim_wall))
        print(f"    Median: {assim_med:.3f}s")

        # RPNN
        print("\n  [RPNN]")
        tag2 = f"case{CASE}"
        prepared = {
            "case_tag": tag2, "simulator": sim, "initial_state": ini_state,
            "pandapower_net": pp_net, "keep_buses": kb,
            "event_type": event_type, "event_time": event_time,
            "event_time_requested": float(EVENT_SPEC["time"]),
            "event_payload": event_payload,
            "integrator": integ, "component_diffrax_solver": "kvaerno5",
            "component_rtol": 1e-6, "component_atol": 1e-9,
            "rpnn_hidden": 8, "component_steps": steps,
            "voltage_residual_solver": vsolver,
        }

        t0 = time.perf_counter()
        rpnn_first = _simulate_with_rpnn(prepared, times, use_jit=True)
        first_total = time.perf_counter() - t0
        compile_t = rpnn_first["compile_time"]
        print(f"    Compile: {compile_t:.1f}s, First exec: {rpnn_first['cpu_time']:.3f}s")

        rpnn_wall = []
        rpnn_result = None
        for i in range(N_RUNS):
            r = _simulate_with_rpnn(prepared, times, use_jit=True)
            rpnn_wall.append(r["cpu_time"])
            if rpnn_result is None:
                rpnn_result = r
            print(f"    Run {i+1}: {r['cpu_time']:.3f}s")
        rpnn_med = float(np.median(rpnn_wall))
        print(f"    Median: {rpnn_med:.3f}s")

        # Accuracy
        volt_rpnn = rpnn_result["voltages_full"]
        v_mag_a = assim_result["v_mag"].T
        v_ang_a = assim_result["v_ang"].T
        mag_diff = volt_rpnn[:, :, 0] - v_mag_a
        ang_diff = np.arctan2(
            np.sin(volt_rpnn[:, :, 1] - v_ang_a),
            np.cos(volt_rpnn[:, :, 1] - v_ang_a),
        )

        speedup = assim_med / rpnn_med if rpnn_med > 0 else float("inf")
        winner = "RPNN FASTER" if rpnn_med < assim_med else "Assimulo faster"

        print(f"\n  Assimulo: {assim_med:.3f}s | RPNN: {rpnn_med:.3f}s | {winner} ({speedup:.2f}x)")
        print(f"  V_mag MAE={np.mean(np.abs(mag_diff)):.2e}  MAX={np.max(np.abs(mag_diff)):.2e}")
        print(f"  V_ang MAX={np.max(np.abs(ang_diff)):.2e} rad")

        results.append({
            "name": name, "assim_med": assim_med, "rpnn_med": rpnn_med,
            "compile": compile_t, "speedup": speedup,
            "vmag_mae": float(np.mean(np.abs(mag_diff))),
            "vmag_max": float(np.max(np.abs(mag_diff))),
            "npts": npts, "steps": steps,
        })

    # Summary
    print(f"\n\n{'='*72}")
    print(f"  SUMMARY: IEEE {CASE}-BUS Jacobian-Optimised Benchmark")
    print(f"{'='*72}")
    print(f"  {'Config':<30} {'npts':>5} {'steps':>5} {'Assim':>8} {'RPNN':>8} {'Ratio':>7} {'V_mag MAE':>10}")
    for r in results:
        tag = " *" if r["rpnn_med"] < r["assim_med"] else ""
        print(f"  {r['name']:<30} {r['npts']:5d} {r['steps']:5d} {r['assim_med']:>7.3f}s "
              f"{r['rpnn_med']:>7.3f}s {r['speedup']:>6.2f}x {r['vmag_mae']:>10.2e}{tag}")
    print(f"{'='*72}")

    return analysis


if __name__ == "__main__":
    main()
