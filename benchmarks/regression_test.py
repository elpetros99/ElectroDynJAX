#!/usr/bin/env python3
"""Quick regression test: RPNN vs Assimulo on Case 9.

Prints speed + accuracy metrics. Run after each refactor to verify no regression.
"""
import os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_regtest")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import jax; jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.examples.compare_assimulo_rpnn import _simulate_with_rpnn
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs, build_sample_times, configure_simulator_event, run_assimulo,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO

DURATION = 2.0
NUM_POINTS = 201
CASE = "9"

def main():
    loader, tag = _resolve_case_loader(CASE)
    net = loader()

    for vsolver in ["schur", "newton"]:
        print(f"\n{'='*60}")
        print(f"  Case {CASE} | rk4 + {vsolver} | {DURATION}s, {NUM_POINTS}pts")
        print(f"{'='*60}")

        net2 = loader()
        network, ini_state, pp_net, keep_buses, _ = build_case(
            net2, duration=DURATION, num_points=NUM_POINTS,
            component_integrator="rk4", rpnn_hidden=8,
            component_steps=2, generator_model="classic",
        )
        sim = Simulator(network=network, voltage_residual_solver=vsolver)
        event_spec = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
        event_type, event_time, event_payload = configure_simulator_event(
            sim, keep_buses, event_spec, generator_model="classic",
        )
        times = build_sample_times(DURATION, NUM_POINTS, [event_time])

        # Assimulo
        assimulo_inputs = build_assimulo_inputs(pp_net, keep_buses, generator_model="classic")
        assim_result = run_assimulo(assimulo_inputs, times, event_type, event_time,
                                     event_payload, atol=1e-9, rtol=1e-9)
        assim_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            run_assimulo(assimulo_inputs, times, event_type, event_time,
                         event_payload, atol=1e-9, rtol=1e-9)
            assim_times.append(time.perf_counter() - t0)
        assim_med = np.median(assim_times)

        # RPNN
        prepared = {
            "case_tag": f"case{CASE}", "simulator": sim, "initial_state": ini_state,
            "pandapower_net": pp_net, "keep_buses": keep_buses,
            "event_type": event_type, "event_time": event_time,
            "event_time_requested": 1.0, "event_payload": event_payload,
            "integrator": "rk4", "component_diffrax_solver": "kvaerno5",
            "component_rtol": 1e-6, "component_atol": 1e-9,
            "rpnn_hidden": 8, "component_steps": 2,
            "voltage_residual_solver": vsolver,
        }
        rpnn_first = _simulate_with_rpnn(prepared, times, use_jit=True)
        compile_t = rpnn_first["compile_time"]

        rpnn_times = []
        rpnn_result = None
        for _ in range(3):
            r = _simulate_with_rpnn(prepared, times, use_jit=True)
            rpnn_times.append(r["cpu_time"])
            if rpnn_result is None:
                rpnn_result = r
        rpnn_med = np.median(rpnn_times)

        # Accuracy
        v_rpnn = rpnn_result["voltages_full"]
        v_mag_a = assim_result["v_mag"].T
        v_ang_a = assim_result["v_ang"].T
        vmag_mae = float(np.mean(np.abs(v_rpnn[:, :, 0] - v_mag_a)))
        vmag_max = float(np.max(np.abs(v_rpnn[:, :, 0] - v_mag_a)))
        delta_max = float(np.max(np.abs(np.arctan2(
            np.sin(v_rpnn[:, :, 1] - v_ang_a), np.cos(v_rpnn[:, :, 1] - v_ang_a)))))

        print(f"  Assimulo:  {assim_med:.4f}s")
        print(f"  RPNN:      {rpnn_med:.4f}s  (compile: {compile_t:.1f}s)")
        print(f"  Speedup:   {assim_med/rpnn_med:.2f}x")
        print(f"  V_mag MAE: {vmag_mae:.2e}")
        print(f"  V_mag MAX: {vmag_max:.2e}")
        print(f"  delta MAX: {delta_max:.2e} rad")
        print(f"  PASS" if vmag_mae < 1e-5 and delta_max < 1e-4 else f"  FAIL")

if __name__ == "__main__":
    main()
