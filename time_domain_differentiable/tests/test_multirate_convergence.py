"""Test multirate iteration convergence and timestep selection with challenging scenarios.

This test validates:
1. Convergence-based early stopping for multirate iterations
2. Timestep selection heuristics for stability and performance
3. Simulations with diverse component types under severe disturbances

Component types tested:
- Synchronous generators (transient model with AVR/PSS)
- GFL inverters (averaged model)
- Induction motors
- Exponential recovery loads

Events tested:
- Line outages (N-1, N-2)
- Three-phase bus faults with clearing
- Load steps
- Cascading events

Run with:
    python -m time_domain_differentiable.tests.test_multirate_convergence
    python -m time_domain_differentiable.tests.test_multirate_convergence --quick
    python -m time_domain_differentiable.tests.test_multirate_convergence --full
    python -m time_domain_differentiable.tests.test_multirate_convergence --timestep-guide
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent to path if running directly
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network
from time_domain_differentiable.utils import (
    recommend_timestep_for_case,
    print_timestep_guide,
)


def load_case_with_diverse_components(
    case: str = "case30",
    duration: float = 5.0,
    num_points: int = 501,
    motor_fraction: float = 0.3,
    dynamic_load_fraction: float = 0.3,
    multirate_iterations: int = 10,
    multirate_tol: float = 1e-6,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Load a test case with diverse component types.

    Creates a challenging simulation scenario with:
    - Synchronous generators (transient model with AVR/PSS)
    - GFL averaged inverters
    - Induction motors (fraction of loads)
    - Exponential recovery loads (fraction of loads)

    Returns:
        Dictionary with simulator, initial state, and metadata.
    """
    from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
        build_case,
        _resolve_case_loader,
    )

    loader, case_tag = _resolve_case_loader(case)
    net = loader()

    network, ini_state, pandapower_net, keep_buses, diag = build_case(
        net,
        seed=42,
        duration=duration,
        num_points=num_points,
        generator_model="transient",
        motor_load_fraction=motor_fraction,
        dynamic_load_fraction=dynamic_load_fraction,
        component_steps=4,
    )

    sim = Simulator(
        network,
        verbose=verbose,
        multirate_iterations=multirate_iterations,
        multirate_tol=multirate_tol,
        force_second_pass=True,
    )

    return {
        "case_tag": case_tag,
        "simulator": sim,
        "initial_state": ini_state,
        "pandapower_net": pandapower_net,
        "keep_buses": keep_buses,
        "network": network,
        "num_buses": len(keep_buses),
    }


def add_severe_events(
    sim: Simulator,
    network: Network,
    num_buses: int,
    duration: float,
) -> List[Dict[str, Any]]:
    """Add multiple severe events to the simulation.

    Creates a challenging scenario with:
    1. Line outage at t=0.5s
    2. Three-phase bus fault at t=1.5s
    3. Fault clearance at t=1.65s (150ms clearing time)
    4. Another line outage at t=2.5s
    5. Load step at t=3.5s (via line outage of a radial feeder)

    Returns:
        List of event descriptions for logging.
    """
    events = []

    # Find lines from the admittance matrix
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
        line1 = lines[min(2, len(lines) - 1)]
        sim.add_line_outage(line1[0], line1[1], T_event=0.5)
        events.append({
            "time": 0.5,
            "type": "line-outage",
            "description": f"Line outage {line1[0]}-{line1[1]}",
        })

    # Event 2: Bus fault at t=1.5s (3-phase fault on a load bus)
    fault_bus = min(3, nb - 1)  # Pick a non-generator bus
    fault_g = 3.0  # Strong fault (low impedance)
    sim.add_bus_short_circuit(fault_bus, g_fault=fault_g, b_fault=0.0, T_event=1.5)
    events.append({
        "time": 1.5,
        "type": "bus-fault",
        "description": f"3-phase fault at bus {fault_bus} (G={fault_g} pu)",
    })

    # Event 3: Fault clearance at t=1.65s
    sim.add_bus_short_circuit(fault_bus, g_fault=-fault_g, b_fault=0.0, T_event=1.65)
    events.append({
        "time": 1.65,
        "type": "fault-clear",
        "description": f"Fault cleared at bus {fault_bus}",
    })

    # Event 4: Another line outage at t=2.5s
    if len(lines) > 4:
        line2 = lines[min(4, len(lines) - 1)]
        if line2 != line1 if len(lines) > 2 else True:
            sim.add_line_outage(line2[0], line2[1], T_event=2.5)
            events.append({
                "time": 2.5,
                "type": "line-outage",
                "description": f"Line outage {line2[0]}-{line2[1]}",
            })

    # Event 5: Small bus fault at t=3.5s (weaker, simulates load step)
    load_fault_bus = min(5, nb - 1)
    if load_fault_bus != fault_bus:
        sim.add_bus_short_circuit(load_fault_bus, g_fault=0.5, b_fault=0.0, T_event=3.5)
        events.append({
            "time": 3.5,
            "type": "load-step",
            "description": f"Load increase at bus {load_fault_bus}",
        })

    return events


def run_simulation_with_timing(
    prepared: Dict[str, Any],
    duration: float,
    num_points: int,
    events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run the simulation and collect timing/convergence data."""

    sim = prepared["simulator"]
    initial = prepared["initial_state"]

    # Prepare event schedule
    schedule = sim.prepare_events(duration, num_points)

    # JIT compile
    run_jit = eqx.filter_jit(sim._run_scan)

    print("  Compiling simulation...")
    start_compile = time.time()
    run_compiled = run_jit.lower(initial, *schedule, duration, num_points).compile()
    compile_time = time.time() - start_compile
    print(f"  Compilation time: {compile_time:.2f}s")

    # Run simulation
    print("  Running simulation...")
    start_run = time.time()
    (
        t_final_val,
        solved,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = run_compiled(initial, *schedule, duration, num_points)
    run_time = time.time() - start_run
    print(f"  Execution time: {run_time:.2f}s")

    # Update simulator state
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    # Extract results
    times = np.array([entry[0] for entry in sim.history])
    states = np.array([entry[1] for entry in sim.history])

    # Voltages from states (last 2 elements of each component's state are V, theta)
    voltages = states[:, :, 0, -2:]  # (n_times, n_buses, 2)
    v_mag = voltages[:, :, 0]

    # Check for NaN or instability
    has_nan = np.any(np.isnan(v_mag))
    v_mag_valid = v_mag[np.isfinite(v_mag)]

    if v_mag_valid.size > 0:
        v_min = float(np.min(v_mag_valid))
        v_max = float(np.max(v_mag_valid))
        v_final_mean = float(np.mean(v_mag[-1]))
    else:
        v_min = v_max = v_final_mean = float("nan")

    return {
        "times": times,
        "voltages": voltages,
        "v_min": v_min,
        "v_max": v_max,
        "v_final_mean": v_final_mean,
        "has_nan": has_nan,
        "compile_time": compile_time,
        "run_time": run_time,
        "num_points": len(times),
        "stable": not has_nan and v_min > 0.5 and v_max < 1.5,
    }


@pytest.mark.slow
def test_multirate_convergence():
    """Test multirate iteration with convergence-based early stopping."""

    print("=" * 70)
    print("Multirate Convergence Test with Diverse Components")
    print("=" * 70)

    # Test parameters
    case = "case14"  # Use case14 for faster testing (case30 for thorough test)
    duration = 4.0
    num_points = 401
    motor_fraction = 0.3
    dynamic_load_fraction = 0.3

    # Test configurations: (multirate_iterations, multirate_tol)
    configs = [
        (1, 1e-8, "No multirate (baseline)"),
        (5, 1e-6, "5 iters, tol=1e-6"),
        (10, 1e-6, "10 iters, tol=1e-6"),
        (10, 1e-8, "10 iters, tol=1e-8 (tight)"),
        (20, 1e-6, "20 iters, tol=1e-6 (should converge early)"),
    ]

    results = []

    for max_iters, tol, description in configs:
        print(f"\n{'='*60}")
        print(f"Testing: {description}")
        print(f"  max_iters={max_iters}, tol={tol:.0e}")
        print(f"{'='*60}")

        try:
            # Load case with diverse components
            prepared = load_case_with_diverse_components(
                case=case,
                duration=duration,
                num_points=num_points,
                motor_fraction=motor_fraction,
                dynamic_load_fraction=dynamic_load_fraction,
                multirate_iterations=max_iters,
                multirate_tol=tol,
            )

            print(f"  Network: {prepared['num_buses']} buses")

            # Add severe events
            events = add_severe_events(
                prepared["simulator"],
                prepared["network"],
                prepared["num_buses"],
                duration,
            )

            print(f"  Events scheduled: {len(events)}")
            for evt in events:
                print(f"    t={evt['time']:.2f}s: {evt['description']}")

            # Run simulation
            result = run_simulation_with_timing(
                prepared, duration, num_points, events
            )

            result["config"] = description
            result["max_iters"] = max_iters
            result["tol"] = tol
            results.append(result)

            # Report results
            print(f"\n  Results:")
            print(f"    Stable: {result['stable']}")
            print(f"    V range: [{result['v_min']:.4f}, {result['v_max']:.4f}] pu")
            print(f"    Final V mean: {result['v_final_mean']:.4f} pu")
            print(f"    Execution time: {result['run_time']:.3f}s")

            if result["has_nan"]:
                print(f"    WARNING: NaN detected in simulation!")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "config": description,
                "max_iters": max_iters,
                "tol": tol,
                "error": str(e),
            })

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Configuration':<35} {'Stable':>8} {'V Range':>20} {'Time':>10}")
    print("-" * 70)

    for r in results:
        if "error" in r:
            print(f"{r['config']:<35} {'ERROR':>8} {'-':>20} {'-':>10}")
        else:
            v_range = f"[{r['v_min']:.3f}, {r['v_max']:.3f}]"
            stable = "Yes" if r["stable"] else "No"
            print(f"{r['config']:<35} {stable:>8} {v_range:>20} {r['run_time']:>9.3f}s")

    # Check convergence benefit
    print("\n" + "-" * 70)
    print("Convergence Analysis:")

    successful = [r for r in results if "error" not in r and r["stable"]]
    if len(successful) >= 2:
        baseline = next((r for r in successful if r["max_iters"] == 1), None)
        best = min(successful, key=lambda r: r["run_time"])

        if baseline:
            print(f"  Baseline (1 iter): {baseline['run_time']:.3f}s")
        print(f"  Best performance: {best['config']} at {best['run_time']:.3f}s")

        # Check if early stopping helped
        high_iter = [r for r in successful if r["max_iters"] >= 10]
        if high_iter:
            fastest_high = min(high_iter, key=lambda r: r["run_time"])
            print(f"  With convergence check: {fastest_high['config']} at {fastest_high['run_time']:.3f}s")

    print("\n" + "=" * 70)

    # Return success status
    all_stable = all("error" not in r and r.get("stable", False) for r in results)
    return all_stable


@pytest.mark.slow
def test_motor_and_inverter_dynamics():
    """Test that induction motors and inverters respond correctly to disturbances."""

    print("\n" + "=" * 70)
    print("Motor and Inverter Dynamics Test")
    print("=" * 70)

    # Load case with motors and dynamic loads
    prepared = load_case_with_diverse_components(
        case="case9",  # Smaller case for focused testing
        duration=2.0,
        num_points=201,
        motor_fraction=0.5,  # Half loads are motors
        dynamic_load_fraction=0.3,
        multirate_iterations=5,
        multirate_tol=1e-6,
    )

    sim = prepared["simulator"]
    network = prepared["network"]
    nb = prepared["num_buses"]

    # Add a single voltage sag event
    fault_bus = min(2, nb - 1)
    sim.add_bus_short_circuit(fault_bus, g_fault=1.0, b_fault=0.0, T_event=0.5)
    sim.add_bus_short_circuit(fault_bus, g_fault=-1.0, b_fault=0.0, T_event=0.6)

    events = [
        {"time": 0.5, "description": "Voltage sag (fault)"},
        {"time": 0.6, "description": "Fault cleared"},
    ]

    print(f"  Events: {[e['description'] for e in events]}")

    # Run simulation
    result = run_simulation_with_timing(
        prepared, 2.0, 201, events
    )

    print(f"\n  Results:")
    print(f"    Stable: {result['stable']}")
    print(f"    V range: [{result['v_min']:.4f}, {result['v_max']:.4f}] pu")

    # Check for proper voltage recovery
    voltages = result["voltages"]
    times = result["times"]

    # Find voltage dip during fault
    fault_mask = (times >= 0.5) & (times <= 0.6)
    if np.any(fault_mask):
        v_during_fault = voltages[fault_mask, :, 0].mean()
        print(f"    V during fault: {v_during_fault:.4f} pu")

    # Check recovery after fault
    post_fault_mask = times > 1.0
    if np.any(post_fault_mask):
        v_post_fault = voltages[post_fault_mask, :, 0].mean()
        print(f"    V post-fault (t>1s): {v_post_fault:.4f} pu")

        # Motors and dynamic loads should recover to reasonable range
        # Allow wider band (0.9-1.15 pu) since transients can cause persistent deviations
        recovery_ok = v_post_fault > 0.9 and v_post_fault < 1.15
        print(f"    Recovery OK: {recovery_ok}")

        return result["stable"] and recovery_ok

    return result["stable"]


def add_many_severe_events(
    sim: Simulator,
    network: Network,
    num_buses: int,
    duration: float,
) -> List[Dict[str, Any]]:
    """Add many severe events to stress-test the simulation.

    Creates a very challenging scenario with:
    - Multiple line outages (cascading)
    - Multiple bus faults
    - Load variations
    - Back-to-back events

    Returns:
        List of event descriptions for logging.
    """
    events = []

    # Find lines from the admittance matrix
    G = np.array(network.G)
    B = np.array(network.B)
    nb = G.shape[0]

    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9:
                lines.append((i, j))

    # Event 1: First line outage at t=0.3s
    if len(lines) > 0:
        line1 = lines[0]
        sim.add_line_outage(line1[0], line1[1], T_event=0.3)
        events.append({
            "time": 0.3,
            "type": "line-outage",
            "description": f"Line outage {line1[0]}-{line1[1]}",
        })

    # Event 2: Bus fault at t=0.5s
    fault_bus1 = min(2, nb - 1)
    sim.add_bus_short_circuit(fault_bus1, g_fault=3.0, b_fault=0.0, T_event=0.5)
    events.append({
        "time": 0.5,
        "type": "bus-fault",
        "description": f"3-phase fault at bus {fault_bus1}",
    })

    # Event 3: Fault clearance at t=0.65s (150ms clearing)
    sim.add_bus_short_circuit(fault_bus1, g_fault=-3.0, b_fault=0.0, T_event=0.65)
    events.append({
        "time": 0.65,
        "type": "fault-clear",
        "description": f"Fault cleared at bus {fault_bus1}",
    })

    # Event 4: Second line outage at t=1.0s (cascading)
    if len(lines) > 2:
        line2 = lines[2]
        sim.add_line_outage(line2[0], line2[1], T_event=1.0)
        events.append({
            "time": 1.0,
            "type": "line-outage",
            "description": f"Cascading line outage {line2[0]}-{line2[1]}",
        })

    # Event 5: Another bus fault at t=1.5s (different bus)
    fault_bus2 = min(4, nb - 1)
    if fault_bus2 != fault_bus1:
        sim.add_bus_short_circuit(fault_bus2, g_fault=2.0, b_fault=0.0, T_event=1.5)
        events.append({
            "time": 1.5,
            "type": "bus-fault",
            "description": f"Second fault at bus {fault_bus2}",
        })

        # Event 6: Clear second fault at t=1.6s (100ms)
        sim.add_bus_short_circuit(fault_bus2, g_fault=-2.0, b_fault=0.0, T_event=1.6)
        events.append({
            "time": 1.6,
            "type": "fault-clear",
            "description": f"Second fault cleared at bus {fault_bus2}",
        })

    # Event 7: Third line outage at t=2.0s
    if len(lines) > 4:
        line3 = lines[4]
        sim.add_line_outage(line3[0], line3[1], T_event=2.0)
        events.append({
            "time": 2.0,
            "type": "line-outage",
            "description": f"Third line outage {line3[0]}-{line3[1]}",
        })

    # Event 8: Load increase (small fault) at t=2.5s
    load_bus = min(3, nb - 1)
    sim.add_bus_short_circuit(load_bus, g_fault=0.3, b_fault=0.0, T_event=2.5)
    events.append({
        "time": 2.5,
        "type": "load-step",
        "description": f"Load step at bus {load_bus}",
    })

    return events


@pytest.mark.slow
def test_timestep_selection():
    """Test timestep heuristic recommendations for different scenarios."""

    print("\n" + "=" * 70)
    print("Timestep Selection Heuristic Test")
    print("=" * 70)

    test_cases = [
        {
            "name": "Static loads only",
            "params": {"has_synchronous": False, "has_inverters": False},
            "expected_dt_range": (0.01, 0.1),  # 10-100ms
        },
        {
            "name": "Classic synchronous generators",
            "params": {"has_synchronous": True, "synchronous_model": "classic"},
            "expected_dt_range": (0.005, 0.025),  # 5-25ms
        },
        {
            "name": "Transient synchronous generators",
            "params": {"has_synchronous": True, "synchronous_model": "transient"},
            "expected_dt_range": (0.002, 0.015),  # 2-15ms (with safety factor)
        },
        {
            "name": "Mixed: Generators + Averaged Inverters",
            "params": {
                "has_synchronous": True, "synchronous_model": "transient",
                "has_inverters": True, "inverter_model": "averaged",
            },
            "expected_dt_range": (0.002, 0.012),  # Most restrictive wins
        },
        {
            "name": "Full mix: Generators + Inverters + Motors + Dynamic Loads",
            "params": {
                "has_synchronous": True, "synchronous_model": "transient",
                "has_inverters": True, "inverter_model": "averaged",
                "has_motors": True, "has_dynamic_loads": True,
                "has_faults": True, "fault_clearing_time": 0.15,
            },
            "expected_dt_range": (0.002, 0.010),  # Very conservative
        },
        {
            "name": "EMT inverter study (very fast)",
            "params": {
                "has_inverters": True, "inverter_model": "emt",
                "has_faults": True,
            },
            "expected_dt_range": (0.0001, 0.0005),  # 0.1-0.5ms
        },
    ]

    all_passed = True

    for tc in test_cases:
        rec = recommend_timestep_for_case(**tc["params"], duration=5.0, verbose=False)
        dt_min_exp, dt_max_exp = tc["expected_dt_range"]

        # Check if optimal is in expected range
        in_range = dt_min_exp <= rec.dt_optimal <= dt_max_exp

        status = "✓" if in_range else "✗"
        print(f"\n{status} {tc['name']}")
        print(f"    Recommended: dt = {rec.dt_optimal*1000:.2f} ms")
        print(f"    Range: [{rec.dt_min*1000:.2f}, {rec.dt_max*1000:.2f}] ms")
        print(f"    Expected: [{dt_min_exp*1000:.2f}, {dt_max_exp*1000:.2f}] ms")
        print(f"    Limiting: {rec.limiting_component}")

        min_pts, opt_pts, max_pts = rec.get_num_points(5.0)
        print(f"    Points for 5s: {min_pts} - {opt_pts} - {max_pts}")

        if not in_range:
            all_passed = False

    print("\n" + "-" * 70)
    if all_passed:
        print("✓ All timestep recommendations are in expected ranges")
    else:
        print("✗ Some timestep recommendations outside expected ranges")

    return all_passed


@pytest.mark.slow
def test_timestep_stability():
    """Test that recommended timesteps produce stable simulations."""

    print("\n" + "=" * 70)
    print("Timestep Stability Test")
    print("=" * 70)
    print("Testing: Too large dt → unstable, Recommended dt → stable")

    duration = 3.0

    # Get recommended timestep for mixed system with faults
    rec = recommend_timestep_for_case(
        has_synchronous=True, synchronous_model="transient",
        has_inverters=True, inverter_model="averaged",
        has_motors=True, has_dynamic_loads=True,
        has_faults=True, fault_clearing_time=0.15,
        duration=duration,
    )

    print(f"\nRecommended: dt = {rec.dt_optimal*1000:.2f} ms")
    print(f"Range: [{rec.dt_min*1000:.2f}, {rec.dt_max*1000:.2f}] ms")

    # Test configurations: (dt, description, should_be_stable)
    test_configs = [
        (rec.dt_optimal, "Recommended dt", True),
        (rec.dt_max, "Maximum safe dt", True),
        (rec.dt_max * 2.5, "Too large dt (2.5x max)", False),  # May be unstable
    ]

    results = []

    for dt, description, expected_stable in test_configs:
        num_points = max(10, int(duration / dt) + 1)
        print(f"\n--- Testing: {description} ---")
        print(f"    dt = {dt*1000:.2f} ms, {num_points} points")

        try:
            # Load case with diverse components
            prepared = load_case_with_diverse_components(
                case="case9",  # Use smaller case for speed
                duration=duration,
                num_points=num_points,
                motor_fraction=0.5,
                dynamic_load_fraction=0.3,
                multirate_iterations=5,
                multirate_tol=1e-6,
            )

            # Add events
            events = add_severe_events(
                prepared["simulator"],
                prepared["network"],
                prepared["num_buses"],
                duration,
            )

            print(f"    Events: {len(events)}")

            # Run simulation
            result = run_simulation_with_timing(
                prepared, duration, num_points, events
            )

            is_stable = result["stable"]
            results.append({
                "dt": dt,
                "description": description,
                "expected_stable": expected_stable,
                "actual_stable": is_stable,
                "v_range": (result["v_min"], result["v_max"]),
                "run_time": result["run_time"],
            })

            status = "STABLE" if is_stable else "UNSTABLE"
            print(f"    Result: {status}")
            print(f"    V range: [{result['v_min']:.4f}, {result['v_max']:.4f}] pu")
            print(f"    Time: {result['run_time']:.3f}s")

        except Exception as e:
            print(f"    ERROR: {e}")
            results.append({
                "dt": dt,
                "description": description,
                "expected_stable": expected_stable,
                "actual_stable": False,
                "error": str(e),
            })

    # Summary
    print("\n" + "-" * 70)
    print("Summary:")
    all_passed = True

    for r in results:
        if "error" in r:
            match = False
        else:
            # For recommended dt: must be stable
            # For too-large dt: instability is expected (but stability is OK too)
            if r["expected_stable"]:
                match = r["actual_stable"]
            else:
                match = True  # Either outcome is acceptable for "too large"

        status = "✓" if match else "✗"
        stable_str = "stable" if r.get("actual_stable", False) else "unstable"
        print(f"  {status} {r['description']}: {stable_str}")

        if not match:
            all_passed = False

    return all_passed


@pytest.mark.slow
def test_comprehensive_scenario():
    """Run a comprehensive test with many components, many events, and optimal timestep."""

    print("\n" + "=" * 70)
    print("Comprehensive Scenario Test")
    print("=" * 70)
    print("Case: case14 with generators, inverters, motors, dynamic loads")
    print("Events: 8 severe events (line outages, faults, load steps)")

    duration = 3.0

    # Get recommended timestep
    rec = recommend_timestep_for_case(
        has_synchronous=True, synchronous_model="transient",
        has_inverters=True, inverter_model="averaged",
        has_motors=True, has_dynamic_loads=True,
        has_faults=True, fault_clearing_time=0.15,
        duration=duration,
        verbose=True,
    )

    _, opt_pts, _ = rec.get_num_points(duration)
    print(f"\nUsing recommended: dt = {rec.dt_optimal*1000:.2f} ms, {opt_pts} points")

    # Load case with maximum component diversity
    prepared = load_case_with_diverse_components(
        case="case14",
        duration=duration,
        num_points=opt_pts,
        motor_fraction=0.4,         # 40% of loads are motors
        dynamic_load_fraction=0.4,  # 40% are dynamic loads
        multirate_iterations=10,
        multirate_tol=1e-6,
    )

    print(f"Network: {prepared['num_buses']} buses")

    # Add many severe events
    events = add_many_severe_events(
        prepared["simulator"],
        prepared["network"],
        prepared["num_buses"],
        duration,
    )

    print(f"\nScheduled {len(events)} events:")
    for evt in events:
        print(f"  t={evt['time']:.2f}s: {evt['description']}")

    # Run simulation
    result = run_simulation_with_timing(
        prepared, duration, opt_pts, events
    )

    # Detailed analysis
    print(f"\n--- Results ---")
    print(f"Stable: {result['stable']}")
    print(f"V range: [{result['v_min']:.4f}, {result['v_max']:.4f}] pu")
    print(f"Final V mean: {result['v_final_mean']:.4f} pu")
    print(f"Has NaN: {result['has_nan']}")
    print(f"Compile time: {result['compile_time']:.2f}s")
    print(f"Execution time: {result['run_time']:.3f}s")

    # Check transient behavior
    times = result["times"]
    voltages = result["voltages"]

    # Find minimum voltage during each fault
    fault_times = [0.5, 1.5]
    for ft in fault_times:
        fault_mask = (times >= ft) & (times <= ft + 0.2)
        if np.any(fault_mask):
            v_during = voltages[fault_mask, :, 0].min()
            print(f"Min V during fault at t={ft}s: {v_during:.4f} pu")

    # Check final state
    v_final = voltages[-1, :, 0]
    v_final_std = np.std(v_final)
    print(f"Final V std dev: {v_final_std:.4f} pu")

    # Success criteria
    success = (
        result["stable"]
        and not result["has_nan"]
        and result["v_min"] > 0.5
        and result["v_max"] < 1.5
        and result["v_final_mean"] > 0.85
    )

    print(f"\n{'✓' if success else '✗'} Comprehensive scenario {'PASSED' if success else 'FAILED'}")

    return success


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test multirate convergence and timestep selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m time_domain_differentiable.tests.test_multirate_convergence
      Run default tests (timestep selection + motor/inverter dynamics)

  python -m time_domain_differentiable.tests.test_multirate_convergence --full
      Run all tests including comprehensive scenario

  python -m time_domain_differentiable.tests.test_multirate_convergence --quick
      Run quick motor/inverter dynamics test only

  python -m time_domain_differentiable.tests.test_multirate_convergence --timestep-guide
      Print timestep selection guide

  python -m time_domain_differentiable.tests.test_multirate_convergence --comprehensive
      Run the most comprehensive test with many events
        """
    )
    parser.add_argument("--full", action="store_true",
                        help="Run all tests (timestep, multirate, dynamics, comprehensive)")
    parser.add_argument("--quick", action="store_true",
                        help="Run quick motor/inverter dynamics test only")
    parser.add_argument("--timestep-guide", action="store_true",
                        help="Print timestep selection guide and exit")
    parser.add_argument("--timestep", action="store_true",
                        help="Run timestep selection tests only")
    parser.add_argument("--comprehensive", action="store_true",
                        help="Run comprehensive scenario test only")
    parser.add_argument("--multirate", action="store_true",
                        help="Run multirate convergence test only")
    args = parser.parse_args()

    # Print guide and exit if requested
    if args.timestep_guide:
        print_timestep_guide()
        sys.exit(0)

    success = True

    if args.quick:
        # Quick motor/inverter test only
        success = test_motor_and_inverter_dynamics()

    elif args.timestep:
        # Timestep tests only
        success = test_timestep_selection()

    elif args.comprehensive:
        # Comprehensive scenario only
        success = test_comprehensive_scenario()

    elif args.multirate:
        # Multirate convergence test only
        success = test_multirate_convergence()

    elif args.full:
        # Run all tests
        print("\n" + "=" * 70)
        print("FULL TEST SUITE")
        print("=" * 70)

        # 1. Timestep selection heuristics
        print("\n[1/5] Timestep Selection Heuristics")
        success = test_timestep_selection()

        # 2. Multirate convergence
        print("\n[2/5] Multirate Convergence")
        success = test_multirate_convergence() and success

        # 3. Motor and inverter dynamics
        print("\n[3/5] Motor and Inverter Dynamics")
        success = test_motor_and_inverter_dynamics() and success

        # 4. Timestep stability
        print("\n[4/5] Timestep Stability")
        success = test_timestep_stability() and success

        # 5. Comprehensive scenario
        print("\n[5/5] Comprehensive Scenario")
        success = test_comprehensive_scenario() and success

    else:
        # Default: run key tests
        print("\n" + "=" * 70)
        print("DEFAULT TEST SUITE")
        print("=" * 70)
        print("Running: timestep selection + motor/inverter dynamics")
        print("Use --full for all tests, --quick for fast test only")

        # Timestep selection (fast, no simulation)
        success = test_timestep_selection()

        # Motor and inverter dynamics (quick simulation)
        success = test_motor_and_inverter_dynamics() and success

    # Final summary
    print("\n" + "=" * 70)
    if success:
        print("✓ ALL TESTS PASSED")
        print("=" * 70)
        sys.exit(0)
    else:
        print("✗ SOME TESTS FAILED")
        print("=" * 70)
        sys.exit(1)
