#!/usr/bin/env python3
"""Test case118 with transient generators: accuracy and speed vs Assimulo."""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_118_transient")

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

CASE = "118"
DURATION = 10.0
NUM_POINTS = 401
EVENT_SPEC = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
ATOL = 1e-9
RTOL = 1e-9
N_RUNS = 3
GEN_MODEL = "transient"
INTEGRATOR = "rk4"
VOLTAGE_SOLVER = "schur"
STEPS = 4


def main():
    print("=" * 72)
    print(f"  IEEE {CASE}-BUS: RPNN vs ASSIMULO IDA (transient generators)")
    print(f"  {DURATION}s, {NUM_POINTS} pts, Pm+{EVENT_SPEC['magnitude']} at t={EVENT_SPEC['time']}s")
    print(f"  Assimulo IDA available: {_HAVE_ASSIMULO}")
    print(f"  Generator model: {GEN_MODEL}")
    print("=" * 72)

    loader, tag = _resolve_case_loader(CASE)
    net = loader()

    print("\n  Building case...")
    t0 = time.perf_counter()
    network, ini_state, pp_net, keep_buses, _ = build_case(
        net, duration=DURATION, num_points=NUM_POINTS,
        component_integrator=INTEGRATOR,
        component_diffrax_solver="kvaerno5",
        rpnn_hidden=8, component_steps=STEPS,
        generator_model=GEN_MODEL,
    )
    print(f"  Build time: {time.perf_counter() - t0:.1f}s")

    sim = Simulator(network=network, voltage_residual_solver=VOLTAGE_SOLVER)
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, EVENT_SPEC, generator_model=GEN_MODEL,
    )
    times = build_sample_times(DURATION, NUM_POINTS, [event_time])

    # ── Assimulo ──
    print("\n  [Assimulo IDA]")
    assimulo_inputs = build_assimulo_inputs(pp_net, keep_buses, generator_model=GEN_MODEL)
    # Warmup
    print("  Warmup...")
    _ = run_assimulo(assimulo_inputs, times, event_type, event_time,
                     event_payload, atol=ATOL, rtol=RTOL)

    assim_wall = []
    assim_result = None
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo(assimulo_inputs, times, event_type, event_time,
                         event_payload, atol=ATOL, rtol=RTOL)
        elapsed = time.perf_counter() - t0
        assim_wall.append(elapsed)
        if assim_result is None:
            assim_result = r
        print(f"    Run {i+1}: {elapsed:.3f}s")
    assim_med = float(np.median(assim_wall))
    print(f"    Median: {assim_med:.3f}s")

    # ── RPNN ──
    print("\n  [RPNN]")
    prepared = {
        "case_tag": tag, "simulator": sim, "initial_state": ini_state,
        "pandapower_net": pp_net, "keep_buses": keep_buses,
        "event_type": event_type, "event_time": event_time,
        "event_time_requested": float(EVENT_SPEC["time"]),
        "event_payload": event_payload,
        "integrator": INTEGRATOR, "component_diffrax_solver": "kvaerno5",
        "component_rtol": 1e-6, "component_atol": 1e-9,
        "rpnn_hidden": 8, "component_steps": STEPS,
        "voltage_residual_solver": VOLTAGE_SOLVER,
    }

    # Compile
    print("  Compiling...")
    t0 = time.perf_counter()
    rpnn_first = _simulate_with_rpnn(prepared, times, use_jit=True)
    first_total = time.perf_counter() - t0
    compile_t = rpnn_first["compile_time"]
    exec_first = rpnn_first["cpu_time"]
    print(f"    Compile: {compile_t:.1f}s, First exec: {exec_first:.3f}s, Total: {first_total:.1f}s")

    # Cached runs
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

    # ── Accuracy ──
    volt_rpnn = rpnn_result["voltages_full"]
    v_mag_a = assim_result["v_mag"].T if hasattr(assim_result["v_mag"], 'T') else np.array(assim_result["v_mag"]).T
    v_ang_a = assim_result["v_ang"].T if hasattr(assim_result["v_ang"], 'T') else np.array(assim_result["v_ang"]).T

    # Handle shape mismatches
    min_t = min(volt_rpnn.shape[0], v_mag_a.shape[0])
    min_b = min(volt_rpnn.shape[1], v_mag_a.shape[1])

    mag_diff = volt_rpnn[:min_t, :min_b, 0] - v_mag_a[:min_t, :min_b]
    ang_diff = np.arctan2(
        np.sin(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
        np.cos(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
    )

    # Generator state comparison
    state_size = assimulo_inputs.state_size
    n_gen = assimulo_inputs.gen_buses.size
    gen_buses = np.asarray(assimulo_inputs.gen_buses, dtype=int)
    assim_states = np.array(assim_result["states"]) if not isinstance(assim_result["states"], np.ndarray) else assim_result["states"]
    rpnn_states = rpnn_result["states_full"]
    gen_map = rpnn_result.get("generator_map", {})

    rpnn_d, rpnn_o, assim_d, assim_o = [], [], [], []
    for g_idx, bus_idx in enumerate(gen_buses.tolist()):
        comp_indices = gen_map.get(int(bus_idx))
        if not comp_indices:
            continue
        ci = int(comp_indices[0])
        rpnn_d.append(rpnn_states[:min_t, bus_idx, ci, 0])
        rpnn_o.append(rpnn_states[:min_t, bus_idx, ci, 1])
        assim_d.append(assim_states[g_idx * state_size, :min_t])
        assim_o.append(assim_states[g_idx * state_size + 1, :min_t])

    n_compare = len(rpnn_d)
    if n_compare > 0:
        delta_diff = np.array(rpnn_d).T - np.array(assim_d).T
        omega_diff = np.array(rpnn_o).T - np.array(assim_o).T
    else:
        delta_diff = omega_diff = np.zeros(1)

    # Current comparison
    currents_rpnn = rpnn_result["currents_network_full"]
    assim_currents = compute_assimulo_currents(assim_result, assimulo_inputs)
    c_rpnn = currents_rpnn[..., 0] + 1j * currents_rpnn[..., 1]
    c_assim = np.array(assim_currents.network)
    c_assim_c = c_assim[..., 0] + 1j * c_assim[..., 1]
    min_ct = min(c_rpnn.shape[0], c_assim_c.shape[0])
    min_cb = min(c_rpnn.shape[1], c_assim_c.shape[1])
    curr_mag_diff = np.abs(c_rpnn[:min_ct, :min_cb]) - np.abs(c_assim_c[:min_ct, :min_cb])

    speedup = assim_med / rpnn_med if rpnn_med > 0 else float("inf")
    winner = "RPNN FASTER" if rpnn_med < assim_med else "Assimulo faster"

    print(f"\n{'='*72}")
    print(f"  RESULTS: case118 transient generators")
    print(f"{'='*72}")
    print(f"  Assimulo IDA: {assim_med:.3f}s | RPNN: {rpnn_med:.3f}s | {winner} ({speedup:.2f}x)")
    print(f"  Compile: {compile_t:.1f}s")
    if rpnn_med < assim_med:
        print(f"  Break-even: {int(compile_t / (assim_med - rpnn_med))} runs")
    print(f"  V_mag  MAE={np.mean(np.abs(mag_diff)):.2e}  MAX={np.max(np.abs(mag_diff)):.2e}")
    print(f"  V_ang  MAE={np.mean(np.abs(ang_diff)):.2e}  MAX={np.max(np.abs(ang_diff)):.2e} rad")
    print(f"  delta  MAE={np.mean(np.abs(delta_diff)):.2e}  MAX={np.max(np.abs(delta_diff)):.2e} rad")
    print(f"  omega  MAE={np.mean(np.abs(omega_diff)):.2e}  MAX={np.max(np.abs(omega_diff)):.2e} rad/s")
    print(f"  I_mag  MAE={np.mean(np.abs(curr_mag_diff)):.2e}  MAX={np.max(np.abs(curr_mag_diff)):.2e}")

    # Newton diagnostics
    newton_iters = rpnn_result.get("newton_iterations_full", np.array([]))
    if len(newton_iters):
        print(f"  Newton avg={np.mean(newton_iters):.1f}  max={np.max(newton_iters)}")

    print(f"{'='*72}")

    return {
        "works": True,
        "rpnn_med": rpnn_med,
        "assim_med": assim_med,
        "speedup": speedup,
        "vmag_mae": float(np.mean(np.abs(mag_diff))),
        "vmag_max": float(np.max(np.abs(mag_diff))),
        "vang_mae": float(np.mean(np.abs(ang_diff))),
        "vang_max": float(np.max(np.abs(ang_diff))),
        "delta_mae": float(np.mean(np.abs(delta_diff))),
        "delta_max": float(np.max(np.abs(delta_diff))),
        "omega_mae": float(np.mean(np.abs(omega_diff))),
        "omega_max": float(np.max(np.abs(omega_diff))),
        "curr_mae": float(np.mean(np.abs(curr_mag_diff))),
        "curr_max": float(np.max(np.abs(curr_mag_diff))),
    }


if __name__ == "__main__":
    main()
