"""Demonstrate multiple severe events in one simulation using RPNN.

This script shows how to simulate a power system with multiple disturbances
including:
- Line outages
- Mechanical power steps (generator trip/load pickup)
- Bus faults and clearance
- Load changes

Usage:
    python -m time_domain_differentiable.examples.multi_event_demo --case case14
    python -m time_domain_differentiable.examples.multi_event_demo --case case30 --duration 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

from time_domain_differentiable.simulation import Simulator


def load_case(
    case: str = "case14",
    duration: float = 8.0,
    num_points: int = 801,
    generator_model: str = "transient",
    multirate_iterations: int = 1,
    component_steps: int = 4,
    verbose: bool = False,
) -> tuple:
    """Load a test case and return the network and initial condition."""

    from time_domain_differentiable.examples.compare_assimulo_rpnn_transient import _prepare_case

    # Prepare a minimal event just to get the network setup
    event_spec = {"type": "mechanical-step", "magnitude": 0.0, "time": 1.0, "target_bus": 0}

    prepared = _prepare_case(
        case=case,
        duration=duration,
        num_points=num_points,
        event_spec=event_spec,
        generator_model=generator_model,
        multirate_iterations=multirate_iterations,
        component_steps=component_steps,
        verbose=verbose,
    )

    return prepared


def create_multi_event_scenario(
    network: Any,
    scenario: str = "severe",
) -> List[Dict[str, Any]]:
    """Create a list of severe events for the given network.

    Returns a list of event dictionaries that can be applied to a Simulator.
    """

    nb = network.G.shape[0]

    # Find lines (non-zero off-diagonal elements in the admittance matrix)
    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(float(network.G[i, j])) > 1e-9 or abs(float(network.B[i, j])) > 1e-9:
                lines.append((i, j))

    # Find generator buses (synchronous machines)
    gen_buses = []
    from time_domain_differentiable.components.base import ComponentKind
    for bus_idx, components in enumerate(network.components):
        for comp in components:
            if hasattr(comp, 'kind'):
                if comp.kind == ComponentKind.SYNCHRONOUS:
                    gen_buses.append(bus_idx)
                    break

    events = []

    if scenario == "severe":
        # Scenario: Multiple severe disturbances
        # Choose lines that are not connected to generator buses to avoid islanding
        safe_lines = [(i, j) for (i, j) in lines if i not in gen_buses[:1] and j not in gen_buses[:1]]
        if len(safe_lines) < 2:
            safe_lines = lines  # Fallback to all lines if not enough

        # Event 1: Line outage at t=1.0 - choose a line not connected to main generator
        line_idx = min(2, len(safe_lines) - 1) if safe_lines else 0
        if line_idx < len(safe_lines):
            events.append({
                "type": "line-outage",
                "time": 1.0,
                "bus_i": safe_lines[line_idx][0],
                "bus_j": safe_lines[line_idx][1],
                "description": f"Line outage {safe_lines[line_idx][0]}-{safe_lines[line_idx][1]}",
            })

        # Event 2: Bus fault at t=2.0 (moderate fault)
        fault_bus = 3 if nb > 3 else 2
        events.append({
            "type": "bus-fault",
            "time": 2.0,
            "bus": fault_bus,
            "fault_g": 2.0,  # Moderate conductance fault
            "fault_b": 0.0,
            "description": f"Bus fault at bus {fault_bus}",
        })

        # Event 3: Fault clearance at t=2.15 (150ms clearing time)
        events.append({
            "type": "bus-fault-clear",
            "time": 2.15,
            "bus": fault_bus,
            "fault_g": -2.0,  # Remove the fault
            "fault_b": 0.0,
            "description": f"Fault clearance at bus {fault_bus}",
        })

        # Event 4: Another line outage at t=4.0
        line_idx2 = min(4, len(safe_lines) - 1) if len(safe_lines) > 1 else 0
        if line_idx2 != line_idx and line_idx2 < len(safe_lines):
            events.append({
                "type": "line-outage",
                "time": 4.0,
                "bus_i": safe_lines[line_idx2][0],
                "bus_j": safe_lines[line_idx2][1],
                "description": f"Line outage {safe_lines[line_idx2][0]}-{safe_lines[line_idx2][1]}",
            })

    elif scenario == "cascade":
        # Scenario: Cascading line failures
        for idx, (i, j) in enumerate(lines[:min(4, len(lines))]):
            events.append({
                "type": "line-outage",
                "time": 1.0 + idx * 1.0,
                "bus_i": i,
                "bus_j": j,
                "description": f"Cascading line outage {i}-{j}",
            })

    return events


def apply_events_to_simulator(
    sim: Simulator,
    events: List[Dict[str, Any]],
) -> None:
    """Apply a list of events to the simulator."""

    for event in events:
        event_type = event["type"]
        t_event = event["time"]

        if event_type == "line-outage":
            sim.add_line_outage(event["bus_i"], event["bus_j"], T_event=t_event)

        elif event_type in ("bus-fault", "bus-fault-clear"):
            sim.add_bus_short_circuit(
                event["bus"],
                g_fault=event["fault_g"],
                b_fault=event["fault_b"],
                T_event=t_event,
            )

        elif event_type == "mechanical-step":
            # For mechanical steps, we need to use add_step_event
            # This requires finding the generator component index
            # For simplicity, we'll skip this in RPNN-only mode
            # as it requires more detailed component introspection
            pass


def run_multi_event_simulation(
    case: str = "case14",
    scenario: str = "severe",
    duration: float = 8.0,
    num_points: int = 801,
    generator_model: str = "transient",
    multirate_iterations: int = 1,
    plot: bool = True,
    plot_file: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run a multi-event simulation and return results."""

    print(f"\n{'='*60}")
    print(f"Multi-Event Simulation: {case}")
    print(f"Scenario: {scenario}")
    print(f"Duration: {duration}s, Points: {num_points}")
    print(f"Generator model: {generator_model}")
    print(f"{'='*60}\n")

    # Load the case
    prepared = load_case(
        case=case,
        duration=duration,
        num_points=num_points,
        generator_model=generator_model,
        multirate_iterations=multirate_iterations,
        verbose=verbose,
    )

    # Get the simulator that was already created with the network
    sim = prepared["simulator"]
    network = sim.network
    initial = prepared["initial_state"]

    # Create and apply events (clear any previously registered events from _prepare_case)
    sim.network_event_times = []
    sim.network_event_occurred = []
    sim.events_network = []
    sim.event_times = []
    sim.events_components = []
    sim.event_occurred = []
    events = create_multi_event_scenario(network, scenario)

    print("Scheduled Events:")
    for idx, event in enumerate(events):
        print(f"  {idx+1}. t={event['time']:.2f}s: {event['description']}")
    print()

    # Filter events for the simulator (skip mechanical steps for now)
    network_events = [e for e in events if e["type"] in ("line-outage", "bus-fault", "bus-fault-clear")]
    apply_events_to_simulator(sim, network_events)

    # Prepare and run simulation
    schedule = sim.prepare_events(duration, num_points)

    run_jit = eqx.filter_jit(sim._run_scan)

    print("Compiling simulation...")
    start_compile = time.time()
    run_compiled = run_jit.lower(initial, *schedule, duration, num_points).compile()
    compile_time = time.time() - start_compile
    print(f"Compilation time: {compile_time:.2f}s")

    print("Running simulation...")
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
    print(f"Execution time: {run_time:.2f}s")

    # Update simulator state
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    # Extract results from history
    # History is a list of tuples: (time, states, i_net, i_cmp, loss, G, B, residual, iters, pred)
    times = np.array([entry[0] for entry in sim.history])
    states = np.array([entry[1] for entry in sim.history])

    # Extract voltages from states - the last 2 elements of each component's state are V and theta
    # states has shape (n_times, n_buses, n_components, state_size)
    # Take the first component (index 0) and its last 2 elements
    voltages = states[:, :, 0, -2:]  # Shape: (n_times, n_buses, 2)

    print(f"\nSimulation completed:")
    print(f"  Final time: {float(t_final_val):.4f}s")
    print(f"  Time points: {len(times)}")

    # Compute voltage statistics
    # voltages has shape (n_times, n_buses, 2) where [:, :, 0] is V and [:, :, 1] is angle
    v_mag = voltages[:, :, 0]  # Extract voltage magnitude
    v_ang = voltages[:, :, 1]  # Extract voltage angle

    # Filter out any NaN or obviously wrong values
    v_mag_valid = v_mag[np.isfinite(v_mag)]
    if v_mag_valid.size > 0:
        v_min = float(np.min(v_mag_valid))
        v_max = float(np.max(v_mag_valid))
    else:
        v_min = v_max = float("nan")

    v_final = v_mag[-1] if len(v_mag) > 0 else np.array([])
    v_final_valid = v_final[np.isfinite(v_final)]
    if v_final_valid.size > 0:
        v_final_min = float(np.min(v_final_valid))
        v_final_max = float(np.max(v_final_valid))
    else:
        v_final_min = v_final_max = float("nan")

    print(f"\nVoltage Statistics:")
    print(f"  Min voltage (all time): {v_min:.4f} pu")
    print(f"  Max voltage (all time): {v_max:.4f} pu")
    print(f"  Final min voltage: {v_final_min:.4f} pu")
    print(f"  Final max voltage: {v_final_max:.4f} pu")

    # Check for voltage violations
    violations = np.sum((v_mag_valid < 0.9) | (v_mag_valid > 1.1))
    if violations > 0:
        print(f"  WARNING: {violations} voltage violations (outside 0.9-1.1 pu)")

    # Plot if requested
    if plot:
        if plot_file is None:
            plot_file = Path(f"multi_event_{case}_{scenario}.png")
        print(f"\nSaving plot to {plot_file}...")
        sim.plot_all(filename=str(plot_file))

    return {
        "times": times,
        "voltages": voltages,
        "events": events,
        "compile_time": compile_time,
        "run_time": run_time,
        "v_min": v_min,
        "v_max": v_max,
        "v_final_min": v_final_min,
        "v_final_max": v_final_max,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate multiple severe events in one simulation"
    )
    parser.add_argument(
        "--case",
        type=str,
        default="case14",
        help="Test case to use (e.g., case9, case14, case30)",
    )
    parser.add_argument(
        "--scenario",
        choices=["severe", "cascade"],
        default="severe",
        help="Event scenario: 'severe' for mixed events, 'cascade' for cascading line failures",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help="Simulation duration in seconds",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=801,
        help="Number of time points",
    )
    parser.add_argument(
        "--generator-model",
        choices=["classic", "transient"],
        default="transient",
        help="Generator model to use",
    )
    parser.add_argument(
        "--multirate-iterations",
        type=int,
        default=1,
        help="Number of multirate iterations",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating plots",
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        help="Custom plot filename",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args(argv)

    results = run_multi_event_simulation(
        case=args.case,
        scenario=args.scenario,
        duration=args.duration,
        num_points=args.num_points,
        generator_model=args.generator_model,
        multirate_iterations=args.multirate_iterations,
        plot=not args.no_plot,
        plot_file=args.plot_file,
        verbose=args.verbose,
    )

    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Compilation time: {results['compile_time']:.2f}s")
    print(f"Execution time: {results['run_time']:.2f}s")
    print(f"Total events: {len(results['events'])}")


if __name__ == "__main__":
    main()
