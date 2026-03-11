"""RPNN solver stability test on IEEE Case 30.

Validates that the RPNN solver produces stable results for case30
with transient generators under multiple events (faults, line outages).

Run with:
    JAX_ENABLE_X64=1 python -m time_domain_differentiable.tests.test_assimulo_rpnn_case30
"""

from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network


def load_case30(
    duration: float = 2.0,
    num_points: int = 201,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Load case30 with transient generators (no dynamic loads for fast test)."""
    from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
        build_case,
        _resolve_case_loader,
    )

    loader, case_tag = _resolve_case_loader("case30")
    net = loader()

    network, ini_state, pandapower_net, keep_buses, diag = build_case(
        net,
        seed=42,
        duration=duration,
        num_points=num_points,
        generator_model="transient",
        motor_load_fraction=0.0,
        dynamic_load_fraction=0.0,
        component_steps=4,
    )

    sim = Simulator(
        network,
        verbose=verbose,
    )

    component_counts = {}
    for comp in network.components:
        comp_type = type(comp).__name__
        component_counts[comp_type] = component_counts.get(comp_type, 0) + 1

    return {
        "case_tag": case_tag,
        "simulator": sim,
        "initial_state": ini_state,
        "pandapower_net": pandapower_net,
        "keep_buses": keep_buses,
        "network": network,
        "num_buses": len(keep_buses),
        "component_counts": component_counts,
    }


def add_moderate_events(
    sim: Simulator,
    network: Network,
    num_buses: int,
) -> List[Dict[str, Any]]:
    """Add moderate events that should be solvable."""
    events = []

    G = np.array(network.G)
    B = np.array(network.B)
    nb = G.shape[0]

    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9:
                lines.append((i, j))

    # Event 1: Line outage at t=0.5s
    if len(lines) > 2:
        line1 = lines[2]
        sim.add_line_outage(line1[0], line1[1], T_event=0.5)
        events.append({"time": 0.5, "type": "line-outage", "desc": f"Line {line1}"})

    # Event 2: Moderate fault at t=1.0s (G=1.0 - less severe)
    fault_bus = min(3, nb - 1)
    sim.add_bus_short_circuit(fault_bus, g_fault=1.0, b_fault=0.0, T_event=1.0)
    events.append({"time": 1.0, "type": "fault", "desc": f"Fault bus {fault_bus}"})

    # Event 3: Fault clearance at t=1.15s (150ms)
    sim.add_bus_short_circuit(fault_bus, g_fault=-1.0, b_fault=0.0, T_event=1.15)
    events.append({"time": 1.15, "type": "clear", "desc": f"Clear bus {fault_bus}"})

    # Event 4: Another line outage at t=2.0s
    if len(lines) > 4:
        line2 = lines[4]
        sim.add_line_outage(line2[0], line2[1], T_event=2.0)
        events.append({"time": 2.0, "type": "line-outage", "desc": f"Line {line2}"})

    return events


def run_rpnn_simulation(
    prepared: Dict[str, Any],
    duration: float,
    num_points: int,
) -> Dict[str, Any]:
    """Run RPNN simulation."""
    sim = prepared["simulator"]
    initial = prepared["initial_state"]

    schedule = sim.prepare_events(duration, num_points)
    run_jit = eqx.filter_jit(sim._run_scan)

    print("  RPNN: Compiling...")
    start_compile = time.time()
    run_compiled = run_jit.lower(initial, *schedule, duration, num_points).compile()
    compile_time = time.time() - start_compile
    print(f"  RPNN: Compilation time: {compile_time:.2f}s")

    print("  RPNN: Running...")
    start_run = time.time()
    (t_final_val, solved, hist, net_final, _, _, _) = run_compiled(
        initial, *schedule, duration, num_points
    )
    run_time = time.time() - start_run
    print(f"  RPNN: Execution time: {run_time:.3f}s")

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    times = np.array([entry[0] for entry in sim.history])
    states = np.array([entry[1] for entry in sim.history])
    voltages = states[:, :, 0, -2:]

    v_mag = voltages[:, :, 0]
    has_nan = bool(np.any(np.isnan(v_mag)))

    return {
        "times": times,
        "voltages": voltages,
        "v_mag": v_mag,
        "has_nan": has_nan,
        "compile_time": compile_time,
        "run_time": run_time,
    }


def test_multirate_with_scipy_reference():
    """Test RPNN stability on case30 with transient generators."""

    print("=" * 80)
    print("CASE30 RPNN STABILITY TEST")
    print("=" * 80)
    print(f"\nJAX float64 enabled: {jax.config.jax_enable_x64}")

    duration = 2.0
    num_points = 201

    print(f"\nConfiguration:")
    print(f"  - Duration: {duration}s")
    print(f"  - Points: {num_points}")

    prepared = load_case30(
        duration=duration,
        num_points=num_points,
        verbose=False,
    )

    print(f"  Network: {prepared['num_buses']} buses")
    print(f"  Components: {prepared['component_counts']}")

    events = add_moderate_events(
        prepared["simulator"],
        prepared["network"],
        prepared["num_buses"],
    )
    print(f"  Events: {len(events)}")

    print("\n  --- RPNN Solver ---")
    rpnn_result = run_rpnn_simulation(prepared, duration, num_points)

    v_rpnn = rpnn_result["v_mag"]
    v_valid = v_rpnn[np.isfinite(v_rpnn)]

    rpnn_stable = False
    if v_valid.size > 0:
        rpnn_stable = not rpnn_result["has_nan"] and np.min(v_valid) > 0.5 and np.max(v_valid) < 1.5
        print(f"  RPNN: Stable={rpnn_stable}, V=[{np.min(v_valid):.4f}, {np.max(v_valid):.4f}]")
    else:
        print("  RPNN: UNSTABLE (no valid voltages)")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    if rpnn_stable:
        v_range = f"[{np.min(v_valid):.3f}, {np.max(v_valid):.3f}]"
        print(f"  RPNN stable: V={v_range}")
        print(f"  Compile: {rpnn_result['compile_time']:.1f}s  Run: {rpnn_result['run_time']:.3f}s")
        print("  VERDICT: PASS")
    else:
        print("  VERDICT: FAIL - RPNN unstable")

    print("=" * 80)

    assert rpnn_stable, "RPNN simulation should be stable on case30 with generators"


if __name__ == "__main__":
    test_multirate_with_scipy_reference()
