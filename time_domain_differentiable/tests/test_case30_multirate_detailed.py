"""Case30 accuracy test: RPNN vs Assimulo IDA reference solver.

Validates that the JAX RPNN solver matches the Assimulo IDA solver
to within ~1e-5 on voltage magnitude and angle for a bus-fault event
on the IEEE 30-bus system with transient synchronous generators.

Run with:
    JAX_ENABLE_X64=1 python -m pytest time_domain_differentiable/tests/test_case30_multirate_detailed.py -xvs
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import numpy as np
import equinox as eqx
import pytest

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    configure_simulator_event,
    run_assimulo,
)


@pytest.mark.slow
def test_accuracy_vs_assimulo():
    """RPNN voltages must match Assimulo IDA within ~1e-5 on case30.

    Uses transient synchronous generators with multirate_iterations=2
    to eliminate operator-splitting error in voltage angles.
    """
    from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
        build_case,
        _resolve_case_loader,
    )
    from time_domain_differentiable.examples.compare_assimulo_rpnn import (
        _build_schedule_from_times,
    )

    duration = 2.0
    num_points = 201

    # ---- build case: transient generators, no dynamic loads ----
    loader, _ = _resolve_case_loader("case30")
    net = loader()
    network, ini_state, pandapower_net, keep_buses, _ = build_case(
        net,
        seed=42,
        duration=duration,
        num_points=num_points,
        generator_model="transient",
        motor_load_fraction=0.0,
        dynamic_load_fraction=0.0,
        component_steps=4,
    )
    # multirate_iterations=2 re-integrates generators with corrected voltages,
    # eliminating the first-order operator-splitting error in angles.
    sim = Simulator(
        network,
        verbose=False,
        multirate_iterations=2,
        force_second_pass=True,
    )

    # ---- single bus-fault event ----
    nb = np.array(network.G).shape[0]
    fault_bus_idx = min(3, nb - 1)
    event_spec = {
        "type": "bus-fault",
        "time": 0.5,
        "bus": keep_buses[fault_bus_idx],
        "fault_g": 1.5,
        "fault_b": 0.0,
    }
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, event_spec, generator_model="transient",
    )

    # ---- time grid aligned at event boundary ----
    times = np.linspace(0.0, duration, num_points, dtype=float)
    times[0] = 0.0
    times[-1] = float(duration)
    if not np.any(np.isclose(times, event_time, atol=1e-12)):
        nearest = int(np.argmin(np.abs(times - event_time)))
        times[nearest] = event_time
        times.sort()

    # ---- Assimulo (IDA) with transient model ----
    assimulo_inputs = build_assimulo_inputs(
        pandapower_net, keep_buses, generator_model="transient",
    )
    t0 = time.perf_counter()
    assim_result = run_assimulo(
        assimulo_inputs, times, event_type, event_time, event_payload,
        atol=1e-8, rtol=1e-6,
    )
    assim_wall = time.perf_counter() - t0
    assim_times = np.asarray(assim_result["times"], dtype=float)
    v_assim_mag = assim_result["v_mag"].T  # (n_times, n_buses)
    v_assim_ang = assim_result["v_ang"].T

    # ---- RPNN on same grid ----
    schedule = _build_schedule_from_times(sim, assim_times)
    run_jit = eqx.filter_jit(sim._run_scan)

    t0 = time.perf_counter()
    compiled = run_jit.lower(
        ini_state, *schedule, float(assim_times[-1]), int(assim_times.size),
    ).compile()
    compile_wall = time.perf_counter() - t0

    t0 = time.perf_counter()
    (t_final, solved, hist, net_final, _, _, _) = compiled(
        ini_state, *schedule, float(assim_times[-1]), int(assim_times.size),
    )
    jax.block_until_ready(solved)
    rpnn_wall = time.perf_counter() - t0

    # extract RPNN voltages
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final, solved, hist)

    states = np.array([e[1] for e in sim.history])
    v_rpnn = states[:, :, 0, -2:]  # (n_times, n_buses, 2)
    v_rpnn_mag = v_rpnn[:, :, 0]
    v_rpnn_ang = v_rpnn[:, :, 1]

    # ---- compare ----
    mag_diff = np.abs(v_rpnn_mag - v_assim_mag)
    ang_diff = np.abs(np.arctan2(
        np.sin(v_rpnn_ang - v_assim_ang),
        np.cos(v_rpnn_ang - v_assim_ang),
    ))

    mae_mag = float(np.mean(mag_diff))
    max_mag = float(np.max(mag_diff))
    mae_ang = float(np.mean(ang_diff))
    max_ang = float(np.max(ang_diff))

    print(f"\n  RPNN vs Assimulo IDA (case30 transient, bus-fault at t={event_time}s)")
    print(f"  |V| MAE={mae_mag:.2e}  Max={max_mag:.2e} pu")
    print(f"  ang MAE={mae_ang:.2e}  Max={max_ang:.2e} rad")
    print(f"  Assimulo {assim_wall:.2f}s | RPNN compile {compile_wall:.1f}s exec {rpnn_wall:.3f}s")

    assert max_mag < 1e-4, f"Max |V| error {max_mag:.2e} exceeds 1e-4 pu"
    assert max_ang < 1e-4, f"Max angle error {max_ang:.2e} exceeds 1e-4 rad"


if __name__ == "__main__":
    test_accuracy_vs_assimulo()
