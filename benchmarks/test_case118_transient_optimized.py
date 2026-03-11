#!/usr/bin/env python3
"""Test case118 transient: compare steps=2 vs steps=4 accuracy against Assimulo."""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_118_opt")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.examples.compare_assimulo_rpnn import _simulate_with_rpnn
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs, build_sample_times, configure_simulator_event,
    run_assimulo, compute_assimulo_currents,
)

CASE = "118"
DURATION = 10.0
NUM_POINTS = 401
EVENT_SPEC = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
GEN_MODEL = "transient"
INTEGRATOR = "rk4"
VOLTAGE_SOLVER = "schur"
N_RUNS = 3


def run_rpnn(steps):
    loader, tag = _resolve_case_loader(CASE)
    net = loader()
    network, ini_state, pp_net, keep_buses, _ = build_case(
        net, duration=DURATION, num_points=NUM_POINTS,
        component_integrator=INTEGRATOR, component_diffrax_solver="kvaerno5",
        rpnn_hidden=8, component_steps=steps, generator_model=GEN_MODEL,
    )
    sim = Simulator(network=network, voltage_residual_solver=VOLTAGE_SOLVER)
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, EVENT_SPEC, generator_model=GEN_MODEL,
    )
    times = build_sample_times(DURATION, NUM_POINTS, [event_time])

    prepared = {
        "case_tag": tag, "simulator": sim, "initial_state": ini_state,
        "pandapower_net": pp_net, "keep_buses": keep_buses,
        "event_type": event_type, "event_time": event_time,
        "event_time_requested": float(EVENT_SPEC["time"]),
        "event_payload": event_payload,
        "integrator": INTEGRATOR, "component_diffrax_solver": "kvaerno5",
        "component_rtol": 1e-6, "component_atol": 1e-9,
        "rpnn_hidden": 8, "component_steps": steps,
        "voltage_residual_solver": VOLTAGE_SOLVER,
    }

    # Warmup compile
    _ = _simulate_with_rpnn(prepared, times, use_jit=True)
    compile_t = _["compile_time"]

    # Timed runs
    wall_times = []
    result = None
    for i in range(N_RUNS):
        r = _simulate_with_rpnn(prepared, times, use_jit=True)
        wall_times.append(r["cpu_time"])
        if result is None:
            result = r
    med = float(np.median(wall_times))
    return result, med, compile_t, pp_net, keep_buses, times, network


def run_assim(pp_net, keep_buses, times, network_for_event):
    assimulo_inputs = build_assimulo_inputs(pp_net, keep_buses, generator_model=GEN_MODEL)

    sim_temp = Simulator(network=network_for_event, voltage_residual_solver=VOLTAGE_SOLVER)
    _, event_time_a, event_payload_a = configure_simulator_event(
        sim_temp, keep_buses, EVENT_SPEC, generator_model=GEN_MODEL,
    )

    # Warmup
    _ = run_assimulo(assimulo_inputs, times, "mechanical-step", event_time_a,
                     event_payload_a, atol=1e-9, rtol=1e-9)
    wall_times = []
    result = None
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo(assimulo_inputs, times, "mechanical-step", event_time_a,
                         event_payload_a, atol=1e-9, rtol=1e-9)
        wall_times.append(time.perf_counter() - t0)
        if result is None:
            result = r
    med = float(np.median(wall_times))
    return result, med, assimulo_inputs


def compare(rpnn_result, assim_result, assimulo_inputs, label):
    volt_rpnn = rpnn_result["voltages_full"]
    v_mag_a = np.array(assim_result["v_mag"]).T if not isinstance(assim_result["v_mag"], np.ndarray) else assim_result["v_mag"].T
    v_ang_a = np.array(assim_result["v_ang"]).T if not isinstance(assim_result["v_ang"], np.ndarray) else assim_result["v_ang"].T

    min_t = min(volt_rpnn.shape[0], v_mag_a.shape[0])
    min_b = min(volt_rpnn.shape[1], v_mag_a.shape[1])

    mag_diff = volt_rpnn[:min_t, :min_b, 0] - v_mag_a[:min_t, :min_b]
    ang_diff = np.arctan2(
        np.sin(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
        np.cos(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
    )

    state_size = assimulo_inputs.state_size
    gen_buses = np.asarray(assimulo_inputs.gen_buses, dtype=int)
    assim_states = np.array(assim_result["states"])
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

    print(f"\n  {label}:")
    print(f"    V_mag  MAE={np.mean(np.abs(mag_diff)):.2e}  MAX={np.max(np.abs(mag_diff)):.2e}")
    print(f"    V_ang  MAE={np.mean(np.abs(ang_diff)):.2e}  MAX={np.max(np.abs(ang_diff)):.2e} rad")
    print(f"    delta  MAE={np.mean(np.abs(delta_diff)):.2e}  MAX={np.max(np.abs(delta_diff)):.2e} rad")
    print(f"    omega  MAE={np.mean(np.abs(omega_diff)):.2e}  MAX={np.max(np.abs(omega_diff)):.2e} rad/s")

    return {
        "vmag_mae": float(np.mean(np.abs(mag_diff))),
        "vmag_max": float(np.max(np.abs(mag_diff))),
        "delta_max": float(np.max(np.abs(delta_diff))),
        "omega_max": float(np.max(np.abs(omega_diff))),
    }


def main():
    print("="*72)
    print(f"  IEEE {CASE}-BUS: Optimized RPNN vs Assimulo (transient)")
    print("="*72)

    # Run with steps=2
    print("\n  [RPNN steps=2]")
    rpnn2_result, rpnn2_med, rpnn2_comp, pp_net, keep_buses, times, net2 = run_rpnn(2)
    print(f"  Median: {rpnn2_med:.3f}s, Compile: {rpnn2_comp:.1f}s")

    # Run with steps=4 (original)
    print("\n  [RPNN steps=4]")
    rpnn4_result, rpnn4_med, rpnn4_comp, _, _, _, _ = run_rpnn(4)
    print(f"  Median: {rpnn4_med:.3f}s, Compile: {rpnn4_comp:.1f}s")

    # Run Assimulo
    print("\n  [Assimulo IDA]")
    assim_result, assim_med, assimulo_inputs = run_assim(pp_net, keep_buses, times, net2)
    print(f"  Median: {assim_med:.3f}s")

    # Compare accuracy
    acc2 = compare(rpnn2_result, assim_result, assimulo_inputs, "RPNN steps=2 vs Assimulo")
    acc4 = compare(rpnn4_result, assim_result, assimulo_inputs, "RPNN steps=4 vs Assimulo")

    print(f"\n{'='*72}")
    print(f"  FINAL COMPARISON")
    print(f"{'='*72}")
    print(f"  Assimulo IDA:   {assim_med:.3f}s")
    print(f"  RPNN steps=2:   {rpnn2_med:.3f}s  ({assim_med/rpnn2_med:.2f}x vs Assimulo)")
    print(f"  RPNN steps=4:   {rpnn4_med:.3f}s  ({assim_med/rpnn4_med:.2f}x vs Assimulo)")
    print(f"")
    print(f"  Accuracy (steps=2): V_mag MAX={acc2['vmag_max']:.2e}, delta MAX={acc2['delta_max']:.2e}")
    print(f"  Accuracy (steps=4): V_mag MAX={acc4['vmag_max']:.2e}, delta MAX={acc4['delta_max']:.2e}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
