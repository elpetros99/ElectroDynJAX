"""Test multirate iteration convergence for case30 with severe events.

This test specifically validates multirate_iterations=10 for:
- Case30 power system
- Transient synchronous generators
- Induction motors
- Dynamic loads (exponential recovery)
- Multiple severe events causing voltage oscillations

Run with:
    python -m time_domain_differentiable.tests.test_case30_multirate_convergence
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Add parent to path if running directly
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


def load_case30_with_all_components(
    duration: float = 6.0,
    num_points: int = 601,
    motor_fraction: float = 0.35,
    dynamic_load_fraction: float = 0.35,
    multirate_iterations: int = 10,
    multirate_tol: float = 1e-6,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Load case30 with transient generators, motors, and dynamic loads.

    Args:
        duration: Simulation duration in seconds
        num_points: Number of time points
        motor_fraction: Fraction of loads converted to induction motors
        dynamic_load_fraction: Fraction of remaining loads converted to dynamic loads
        multirate_iterations: Maximum multirate iterations (testing with 10)
        multirate_tol: Convergence tolerance for multirate iterations
        verbose: Enable verbose output

    Returns:
        Dictionary with simulator, initial state, and metadata.
    """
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
        generator_model="transient",  # Use transient model with AVR/PSS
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

    # Count component types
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


def add_many_severe_events_for_case30(
    sim: Simulator,
    network: Network,
    num_buses: int,
    duration: float,
) -> List[Dict[str, Any]]:
    """Add multiple severe events to stress test voltage oscillations.

    This creates a very challenging scenario with:
    - Multiple three-phase faults at different buses
    - Cascading line outages
    - Load steps
    - Back-to-back events that cause strong voltage oscillations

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

    print(f"  Found {len(lines)} lines and {nb} buses")

    # === Phase 1: Initial disturbance (t=0.3s - 0.5s) ===

    # Event 1: Line outage at t=0.3s
    if len(lines) > 1:
        line1 = lines[1]
        sim.add_line_outage(line1[0], line1[1], T_event=0.3)
        events.append({
            "time": 0.3,
            "type": "line-outage",
            "description": f"Line outage {line1[0]}-{line1[1]}",
        })

    # === Phase 2: First severe fault (t=0.5s - 0.7s) ===

    # Event 2: Strong 3-phase fault at bus 3
    fault_bus1 = min(3, nb - 1)
    fault_g1 = 5.0  # Very strong fault (low impedance)
    sim.add_bus_short_circuit(fault_bus1, g_fault=fault_g1, b_fault=0.0, T_event=0.5)
    events.append({
        "time": 0.5,
        "type": "bus-fault-severe",
        "description": f"SEVERE 3-phase fault at bus {fault_bus1} (G={fault_g1} pu)",
    })

    # Event 3: Fault clearance at t=0.65s (150ms clearing)
    sim.add_bus_short_circuit(fault_bus1, g_fault=-fault_g1, b_fault=0.0, T_event=0.65)
    events.append({
        "time": 0.65,
        "type": "fault-clear",
        "description": f"Fault cleared at bus {fault_bus1}",
    })

    # === Phase 3: Cascading line outages (t=1.0s - 1.5s) ===

    # Event 4: Second line outage at t=1.0s
    if len(lines) > 3:
        line2 = lines[3]
        sim.add_line_outage(line2[0], line2[1], T_event=1.0)
        events.append({
            "time": 1.0,
            "type": "line-outage-cascade",
            "description": f"Cascading line outage {line2[0]}-{line2[1]}",
        })

    # Event 5: Third line outage at t=1.3s (rapid cascade)
    if len(lines) > 5:
        line3 = lines[5]
        sim.add_line_outage(line3[0], line3[1], T_event=1.3)
        events.append({
            "time": 1.3,
            "type": "line-outage-cascade",
            "description": f"Cascading line outage {line3[0]}-{line3[1]}",
        })

    # === Phase 4: Second severe fault (t=2.0s - 2.2s) ===

    # Event 6: Another strong fault at different bus
    fault_bus2 = min(6, nb - 1)
    if fault_bus2 != fault_bus1:
        fault_g2 = 4.0
        sim.add_bus_short_circuit(fault_bus2, g_fault=fault_g2, b_fault=0.0, T_event=2.0)
        events.append({
            "time": 2.0,
            "type": "bus-fault-severe",
            "description": f"SEVERE fault at bus {fault_bus2} (G={fault_g2} pu)",
        })

        # Event 7: Fault clearance at t=2.15s (150ms)
        sim.add_bus_short_circuit(fault_bus2, g_fault=-fault_g2, b_fault=0.0, T_event=2.15)
        events.append({
            "time": 2.15,
            "type": "fault-clear",
            "description": f"Fault cleared at bus {fault_bus2}",
        })

    # === Phase 5: More line outages and load steps (t=3.0s - 4.0s) ===

    # Event 8: Fourth line outage at t=3.0s
    if len(lines) > 7:
        line4 = lines[7]
        sim.add_line_outage(line4[0], line4[1], T_event=3.0)
        events.append({
            "time": 3.0,
            "type": "line-outage",
            "description": f"Line outage {line4[0]}-{line4[1]}",
        })

    # Event 9: Load step (moderate fault) at t=3.5s
    load_bus1 = min(4, nb - 1)
    sim.add_bus_short_circuit(load_bus1, g_fault=0.5, b_fault=0.0, T_event=3.5)
    events.append({
        "time": 3.5,
        "type": "load-step",
        "description": f"Load increase at bus {load_bus1}",
    })

    # Event 10: Another load step at t=4.0s
    load_bus2 = min(8, nb - 1)
    if load_bus2 != load_bus1:
        sim.add_bus_short_circuit(load_bus2, g_fault=0.4, b_fault=0.0, T_event=4.0)
        events.append({
            "time": 4.0,
            "type": "load-step",
            "description": f"Load increase at bus {load_bus2}",
        })

    # === Phase 6: Final severe disturbance (t=4.5s) ===

    # Event 11: Moderate fault at t=4.5s (to test long-term stability)
    fault_bus3 = min(5, nb - 1)
    if fault_bus3 not in [fault_bus1, fault_bus2]:
        sim.add_bus_short_circuit(fault_bus3, g_fault=2.0, b_fault=0.0, T_event=4.5)
        events.append({
            "time": 4.5,
            "type": "bus-fault",
            "description": f"Fault at bus {fault_bus3}",
        })

        # Event 12: Clear at t=4.6s (100ms)
        sim.add_bus_short_circuit(fault_bus3, g_fault=-2.0, b_fault=0.0, T_event=4.6)
        events.append({
            "time": 4.6,
            "type": "fault-clear",
            "description": f"Fault cleared at bus {fault_bus3}",
        })

    return events


def analyze_convergence(
    times: np.ndarray,
    voltages: np.ndarray,
    events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Analyze voltage oscillation and convergence behavior."""

    v_mag = voltages[:, :, 0]  # Voltage magnitudes

    analysis = {
        "overall": {},
        "post_fault_recovery": [],
        "oscillation_metrics": {},
    }

    # Overall statistics
    v_valid = v_mag[np.isfinite(v_mag)]
    analysis["overall"] = {
        "v_min": float(np.min(v_valid)) if v_valid.size > 0 else np.nan,
        "v_max": float(np.max(v_valid)) if v_valid.size > 0 else np.nan,
        "v_mean": float(np.mean(v_valid)) if v_valid.size > 0 else np.nan,
        "v_std": float(np.std(v_valid)) if v_valid.size > 0 else np.nan,
        "has_nan": bool(np.any(np.isnan(v_mag))),
    }

    # Post-fault recovery analysis for each fault event
    fault_events = [e for e in events if "fault" in e["type"] and "clear" not in e["type"]]

    for fault_evt in fault_events:
        fault_time = fault_evt["time"]

        # Find voltage dip during fault (fault time to fault time + 0.2s)
        fault_mask = (times >= fault_time) & (times <= fault_time + 0.2)
        if np.any(fault_mask):
            v_during_fault = v_mag[fault_mask, :].min()
        else:
            v_during_fault = np.nan

        # Find recovery after fault (fault time + 0.5s to fault time + 1.0s)
        recovery_mask = (times >= fault_time + 0.5) & (times <= fault_time + 1.0)
        if np.any(recovery_mask):
            v_recovery = v_mag[recovery_mask, :].mean()
            v_recovery_std = v_mag[recovery_mask, :].std()
        else:
            v_recovery = np.nan
            v_recovery_std = np.nan

        analysis["post_fault_recovery"].append({
            "fault_time": fault_time,
            "v_during_fault": float(v_during_fault),
            "v_recovery_mean": float(v_recovery),
            "v_recovery_std": float(v_recovery_std),
            "description": fault_evt["description"],
        })

    # Oscillation metrics in the final phase
    final_phase_mask = times >= times[-1] - 1.0  # Last 1 second
    if np.any(final_phase_mask):
        v_final_phase = v_mag[final_phase_mask, :]

        # Compute oscillation amplitude per bus
        v_oscillation = np.max(v_final_phase, axis=0) - np.min(v_final_phase, axis=0)

        analysis["oscillation_metrics"] = {
            "max_oscillation": float(np.max(v_oscillation)),
            "mean_oscillation": float(np.mean(v_oscillation)),
            "final_v_mean": float(np.mean(v_final_phase)),
            "final_v_std": float(np.std(v_final_phase)),
            "converged": float(np.max(v_oscillation)) < 0.05,  # <5% oscillation = converged
        }

    return analysis


def run_case30_multirate_test(
    multirate_iterations: int = 10,
    multirate_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Run the case30 multirate convergence test."""

    duration = 6.0
    num_points = 601

    print("=" * 80)
    print("CASE30 MULTIRATE CONVERGENCE TEST")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  - Case: case30 (30-bus IEEE test system)")
    print(f"  - Duration: {duration}s")
    print(f"  - Points: {num_points}")
    print(f"  - multirate_iterations: {multirate_iterations}")
    print(f"  - multirate_tol: {multirate_tol:.0e}")
    print(f"  - Generator model: transient (with AVR/PSS)")
    print(f"  - Motor fraction: 35% of loads")
    print(f"  - Dynamic load fraction: 35% of loads")

    # Load case30 with all components
    print("\n" + "-" * 60)
    print("Loading case30 with diverse components...")

    try:
        prepared = load_case30_with_all_components(
            duration=duration,
            num_points=num_points,
            motor_fraction=0.35,
            dynamic_load_fraction=0.35,
            multirate_iterations=multirate_iterations,
            multirate_tol=multirate_tol,
            verbose=True,
        )
    except Exception as e:
        print(f"ERROR loading case: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e), "success": False}

    print(f"\nNetwork loaded:")
    print(f"  - Buses: {prepared['num_buses']}")
    print(f"  - Components by type:")
    for comp_type, count in prepared["component_counts"].items():
        print(f"      {comp_type}: {count}")

    # Add severe events
    print("\n" + "-" * 60)
    print("Adding severe events...")

    events = add_many_severe_events_for_case30(
        prepared["simulator"],
        prepared["network"],
        prepared["num_buses"],
        duration,
    )

    print(f"\nScheduled {len(events)} events:")
    for evt in events:
        print(f"  t={evt['time']:.2f}s [{evt['type']:20s}]: {evt['description']}")

    # Run simulation
    print("\n" + "-" * 60)
    print("Running simulation...")

    sim = prepared["simulator"]
    initial = prepared["initial_state"]

    # Prepare event schedule
    schedule = sim.prepare_events(duration, num_points)

    # JIT compile
    run_jit = eqx.filter_jit(sim._run_scan)

    print("  Compiling...")
    start_compile = time.perf_counter()
    run_compiled = run_jit.lower(initial, *schedule, duration, num_points).compile()
    compile_time = time.perf_counter() - start_compile
    print(f"  Compilation time: {compile_time:.2f}s")

    # Run simulation
    print("  Executing...")
    start_run = time.perf_counter()
    (
        t_final_val,
        solved,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = run_compiled(initial, *schedule, duration, num_points)
    jax.block_until_ready(solved)
    run_time = time.perf_counter() - start_run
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

    # Voltages from states
    voltages = states[:, :, 0, -2:]  # (n_times, n_buses, 2)

    # Analyze convergence
    print("\n" + "-" * 60)
    print("Analyzing convergence...")

    analysis = analyze_convergence(times, voltages, events)

    # Results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    print("\nOverall Voltage Statistics:")
    print(f"  - V min: {analysis['overall']['v_min']:.4f} pu")
    print(f"  - V max: {analysis['overall']['v_max']:.4f} pu")
    print(f"  - V mean: {analysis['overall']['v_mean']:.4f} pu")
    print(f"  - V std: {analysis['overall']['v_std']:.4f} pu")
    print(f"  - Has NaN: {analysis['overall']['has_nan']}")

    print("\nPost-Fault Recovery Analysis:")
    for recovery in analysis["post_fault_recovery"]:
        print(f"  - Fault at t={recovery['fault_time']:.2f}s ({recovery['description']}):")
        print(f"      V during fault: {recovery['v_during_fault']:.4f} pu")
        print(f"      V recovery: {recovery['v_recovery_mean']:.4f} +/- {recovery['v_recovery_std']:.4f} pu")

    print("\nOscillation Metrics (final 1 second):")
    osc = analysis["oscillation_metrics"]
    print(f"  - Max oscillation amplitude: {osc.get('max_oscillation', np.nan):.4f} pu")
    print(f"  - Mean oscillation amplitude: {osc.get('mean_oscillation', np.nan):.4f} pu")
    print(f"  - Final V mean: {osc.get('final_v_mean', np.nan):.4f} pu")
    print(f"  - Final V std: {osc.get('final_v_std', np.nan):.4f} pu")
    print(f"  - Converged (oscillation < 5%): {osc.get('converged', False)}")

    # Stability assessment
    stable = (
        not analysis["overall"]["has_nan"]
        and analysis["overall"]["v_min"] > 0.5
        and analysis["overall"]["v_max"] < 1.5
    )

    converged = osc.get("converged", False)

    print("\n" + "=" * 80)
    print("CONVERGENCE ASSESSMENT")
    print("=" * 80)
    print(f"  - Simulation stable (no NaN, V in [0.5, 1.5]): {'YES' if stable else 'NO'}")
    print(f"  - Oscillations converged (< 5%): {'YES' if converged else 'NO'}")
    print(f"  - multirate_iterations = {multirate_iterations}")

    if stable and converged:
        print("\n  RESULT: MULTIRATE ITERATIONS ARE CONVERGING SUCCESSFULLY")
    elif stable and not converged:
        print("\n  RESULT: SIMULATION STABLE BUT OSCILLATIONS NOT FULLY DAMPED")
        print("         (Consider increasing multirate_iterations or tightening tolerance)")
    else:
        print("\n  RESULT: SIMULATION UNSTABLE - MULTIRATE ITERATIONS NOT CONVERGING")
        print("         (Consider reducing timestep or checking component parameters)")

    print("=" * 80)

    return {
        "success": True,
        "stable": stable,
        "converged": converged,
        "analysis": analysis,
        "times": times,
        "voltages": voltages,
        "compile_time": compile_time,
        "run_time": run_time,
        "multirate_iterations": multirate_iterations,
        "multirate_tol": multirate_tol,
        "events": events,
    }


if __name__ == "__main__":
    result = run_case30_multirate_test(
        multirate_iterations=10,
        multirate_tol=1e-6,
    )

    if result.get("success") and result.get("stable"):
        sys.exit(0)
    else:
        sys.exit(1)
