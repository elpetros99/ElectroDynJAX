#!/usr/bin/env python3
"""Profile case118 transient to identify bottlenecks."""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_118_prof")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    build_sample_times,
    configure_simulator_event,
)
from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _simulate_with_rpnn,
)

CASE = "118"
DURATION = 10.0
NUM_POINTS = 401
EVENT_SPEC = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
GEN_MODEL = "transient"
INTEGRATOR = "rk4"
STEPS = 4


def test_config(voltage_solver, steps, label):
    print(f"\n{'='*60}")
    print(f"  Config: {label} (solver={voltage_solver}, steps={steps})")
    print(f"{'='*60}")

    loader, tag = _resolve_case_loader(CASE)
    net = loader()
    network, ini_state, pp_net, keep_buses, _ = build_case(
        net, duration=DURATION, num_points=NUM_POINTS,
        component_integrator=INTEGRATOR,
        component_diffrax_solver="kvaerno5",
        rpnn_hidden=8, component_steps=steps,
        generator_model=GEN_MODEL,
    )

    sim = Simulator(network=network, voltage_residual_solver=voltage_solver)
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
        "voltage_residual_solver": voltage_solver,
    }

    # Compile
    print("  Compiling...")
    t0 = time.perf_counter()
    result = _simulate_with_rpnn(prepared, times, use_jit=True)
    total = time.perf_counter() - t0
    compile_t = result["compile_time"]
    exec_t = result["cpu_time"]
    print(f"  Compile: {compile_t:.1f}s, First exec: {exec_t:.3f}s")

    # Cached runs
    wall_times = []
    for i in range(3):
        r = _simulate_with_rpnn(prepared, times, use_jit=True)
        wall_times.append(r["cpu_time"])
        print(f"  Run {i+1}: {r['cpu_time']:.3f}s")
    med = float(np.median(wall_times))
    print(f"  Median: {med:.3f}s")

    n_iters = r.get("newton_iterations_full", np.array([]))
    if len(n_iters):
        print(f"  Newton avg={np.mean(n_iters):.1f}  max={np.max(n_iters)}")

    return med, compile_t


def main():
    print("="*60)
    print(f"  IEEE {CASE}-BUS TRANSIENT: Performance Analysis")
    print(f"  {DURATION}s, {NUM_POINTS} pts")
    print("="*60)

    configs = [
        ("schur", 4, "schur_4step"),
        ("schur", 2, "schur_2step"),
        ("schur", 1, "schur_1step"),
        ("newton", 2, "newton_2step"),
    ]

    results = {}
    for solver, steps, label in configs:
        try:
            med, comp = test_config(solver, steps, label)
            results[label] = {"median": med, "compile": comp}
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    for label, r in results.items():
        print(f"  {label:<20}: {r['median']:.3f}s exec, {r['compile']:.1f}s compile")


if __name__ == "__main__":
    main()
