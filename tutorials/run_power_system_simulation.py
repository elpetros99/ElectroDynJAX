"""Tutorial: Running a power-system simulation with ``time_domain_differentiable``.

This walkthrough explains the bare minimum required to evolve a Pandapower
case with the JAX-based simulator that ships in this repository.  The script is
heavily commented and prints status updates so new users can follow along
without switching back and forth between modules.

The steps we cover are:

1. Constructing an IEEE benchmark network with Pandapower.
2. Reducing the network to the buses that matter for dynamics.
3. Building the differentiable simulator using the high-level CLI helper.
4. Registering representative events (component steps, line outages, faults).
5. Running the simulation, letting guard triggers fire, and collecting diagnostics.

All functionality showcased here is part of the public API.  If you keep the
script in the repository root you can execute it directly::

    python tutorials/run_power_system_simulation.py

Feel free to open the file in an editor and tweak the parameters—every block is
annotated with references to the underlying modules so you know where to look
next.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import pprint
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import jax
import numpy as np
import pandapower as pp
from pandapower.pypower.makeYbus import makeYbus

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator


@dataclass
class SimulationConfig:
    """Human-friendly container for the simulation settings."""

    case: str = "9"
    duration: float = 0.2
    num_points: int = 201
    seed: int = 0
    verbose: bool = True
    apply_events: bool = True


def _reduce_network(net: pp.pandapowerNet) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return admittance matrices and the retained-bus indices."""

    NB = len(net.bus)
    gen_buses_full = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep = np.array(sorted(gen_buses_full.union(load_buses_full).union({ext_bus})), dtype=int)
    elim = sorted(set(range(NB)) - set(keep))

    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y_red = rpnn_cli.kron_reduce(Ybus.toarray(), keep.tolist(), elim)
    G = np.real(Y_red)
    B = np.imag(Y_red)
    return G, B, keep


def _reference_voltages(net: pp.pandapowerNet, keep: np.ndarray) -> np.ndarray:
    """Extract the steady-state voltages for the retained buses."""

    magnitudes = net.res_bus.vm_pu.values[keep]
    angles_rad = np.deg2rad(net.res_bus.va_degree.values[keep])
    return np.column_stack([magnitudes, angles_rad])


def build_simulator(config: SimulationConfig) -> Tuple[Simulator, np.ndarray, Dict[str, Any]]:
    """Create the differentiable simulator for the chosen Pandapower case."""

    case_loader, canonical_name = rpnn_cli._resolve_case_loader(config.case)
    net = case_loader()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    G, B, keep = _reduce_network(net)
    reference = _reference_voltages(net, keep)
    keep_map = {int(original): slot for slot, original in enumerate(keep)}

    load_indices = tuple(keep_map[int(bus)] for bus in net.load.bus.to_numpy())
    generator_indices = tuple(keep_map[int(bus)] for bus in net.gen.bus.to_numpy())

    line_pairs: List[Tuple[int, int]] = []
    for from_bus, to_bus in net.line.loc[:, ["from_bus", "to_bus"]].to_numpy():
        if int(from_bus) in keep_map and int(to_bus) in keep_map:
            reduced_i = keep_map[int(from_bus)]
            reduced_j = keep_map[int(to_bus)]
            if reduced_i != reduced_j:
                line_pairs.append((int(reduced_i), int(reduced_j)))

    network, ini_states, _, keep_buses, diagnostics = rpnn_cli.build_case(
        net,
        seed=config.seed,
        duration=config.duration,
        num_points=config.num_points,
    )
    simulator = Simulator(network=network)

    components_per_bus = [int(sum(mask)) for mask in simulator.network._component_mask_tree]

    base_load_p = np.asarray([ini_states[idx, 0, 0] for idx in load_indices], dtype=float)
    base_load_q = np.asarray([ini_states[idx, 0, 1] for idx in load_indices], dtype=float)

    metadata = {
        "case": canonical_name,
        "buses": int(ini_states.shape[0]),
        "components_per_bus": components_per_bus,
        "keep_buses": keep_buses,
        "admittance_G": G,
        "admittance_B": B,
        "reference_voltages": reference,
        "load_indices": load_indices,
        "generator_indices": generator_indices,
        "base_load_p": base_load_p,
        "base_load_q": base_load_q,
        "line_pairs": tuple(line_pairs),
    }
    return simulator, np.asarray(ini_states), metadata


def _largest_branch_current(metadata: Dict[str, Any]) -> Tuple[int, int, float]:
    """Find the branch with the largest steady-state current magnitude."""

    G = np.asarray(metadata["admittance_G"], dtype=float)
    B = np.asarray(metadata["admittance_B"], dtype=float)
    voltages = np.asarray(metadata["reference_voltages"], dtype=float)
    nb = G.shape[0]
    complex_volt = voltages[:, 0] * np.exp(1j * voltages[:, 1])
    best_pair = (0, 0)
    max_current = 0.0
    for i in range(nb):
        for j in range(i + 1, nb):
            y_ij = complex(G[i, j], B[i, j])
            if abs(y_ij) < 1e-9:
                continue
            current = y_ij * (complex_volt[i] - complex_volt[j])
            magnitude = float(np.abs(current))
            if magnitude > max_current:
                max_current = magnitude
                best_pair = (i, j)
    return best_pair[0], best_pair[1], max_current


def configure_demo_events(
    simulator: Simulator, metadata: Dict[str, Any], config: SimulationConfig
) -> Dict[str, Any]:
    """Showcase common event types and guards used in studies.

    The routine schedules several simple but representative disturbances and
    returns a dictionary so downstream callers can log or visualise them.
    """

    scheduled: Dict[str, Any] = {"component": [], "network": [], "guards": []}

    # ------------------------------------------------------------------
    # 1) Component-level step: load increase on the first load bus.
    # ------------------------------------------------------------------
    load_indices: Sequence[int] = metadata.get("load_indices", ())
    if load_indices:
        slot = int(load_indices[0])
        base_p = float(metadata["base_load_p"][0])
        base_q = float(metadata["base_load_q"][0])
        event_time = 0.1 * config.duration
        delta_p = 0.2 * base_p
        delta_q = 0.1 * base_q
        simulator.add_step_event(
            bus_idx=slot,
            comp_idx=0,
            indices=[0, 1],
            deltas=[delta_p, delta_q],
            T_event=event_time,
        )
        scheduled["component"].append(
            {
                "kind": "load-step",
                "bus": slot,
                "delta_p": delta_p,
                "delta_q": delta_q,
                "time": event_time,
            }
        )
    else:
        print("No load components detected; skipping load step example.")

    # ------------------------------------------------------------------
    # 2) Component-level step: generator mechanical power pulse.
    # ------------------------------------------------------------------
    generator_indices: Sequence[int] = metadata.get("generator_indices", ())
    if generator_indices:
        slot = int(generator_indices[0])
        event_time = 0.25 * config.duration
        simulator.add_step_event(
            bus_idx=slot,
            comp_idx=0,
            indices=4,
            deltas=0.1,
            T_event=event_time,
        )
        scheduled["component"].append(
            {
                "kind": "generator-mechanical-step",
                "bus": slot,
                "delta_mech_power": 0.1,
                "time": event_time,
            }
        )
    else:
        print("No synchronous generators found; skipping mechanical power step.")

    # ------------------------------------------------------------------
    # 3) Network-level outages and faults.
    # ------------------------------------------------------------------
    line_pairs: Iterable[Tuple[int, int]] = metadata.get("line_pairs", ())
    try:
        line_i, line_j = next(iter(line_pairs))
    except StopIteration:
        line_i = line_j = None

    if line_i is not None and line_j is not None:
        outage_time = 0.5 * config.duration
        simulator.add_line_outage(line_i, line_j, T_event=outage_time)
        scheduled["network"].append(
            {
                "kind": "line-outage",
                "buses": (line_i, line_j),
                "time": outage_time,
            }
        )
    else:
        print("No reduced-network line found; skipping outage example.")

    if load_indices:
        fault_bus = int(load_indices[-1])
        fault_time = 0.75 * config.duration
        simulator.add_bus_short_circuit(fault_bus, g_fault=5.0, b_fault=0.0, T_event=fault_time)
        scheduled["network"].append(
            {
                "kind": "bus-fault",
                "bus": fault_bus,
                "g_fault": 5.0,
                "b_fault": 0.0,
                "time": fault_time,
            }
        )

    # ------------------------------------------------------------------
    # 4) Guard event that monitors currents and triggers a protection action.
    # ------------------------------------------------------------------
    bus_i, bus_j, base_current = _largest_branch_current(metadata)
    if base_current > 0:
        limit = 0.95 * base_current
        guard = simulator.add_line_current_limit_guard(bus_i, bus_j, limit)
        scheduled["guards"].append(
            {
                "kind": "line-current",
                "buses": (bus_i, bus_j),
                "limit": limit,
                "base_current": base_current,
                "guard_object": guard,
            }
        )
    else:
        print("Unable to compute branch currents; skipping guard example.")

    return scheduled


def run_simulation(config: SimulationConfig) -> Dict[str, Any]:
    """Execute the simulation and gather user-friendly diagnostics."""

    simulator, initial_state, metadata = build_simulator(config)

    if config.verbose:
        print("\nSimulation metadata:")
        pprint.pprint(metadata)
        print("\nInitial component state shape:", initial_state.shape)

    event_log: Dict[str, Any] | None = None
    if config.apply_events:
        print("\nRegistering tutorial events (load steps, generator pulses, outages, guards)...")
        event_log = configure_demo_events(simulator, metadata, config)

    final_state = simulator.run(
        initial_state,
        t_final=config.duration,
        num_points=config.num_points,
    )

    times = np.array([float(h[0]) for h in simulator.history])
    voltage_history = np.stack([np.array(h[1])[:, 0, -2:] for h in simulator.history], axis=0)

    summary = rpnn_cli._summarise_voltage_delta(
        voltage_history,
        reference=metadata["reference_voltages"],
        times=times,
    )

    if config.verbose:
        print("\nVoltage deviation summary (magnitudes in per-unit, angles in radians):")
        pprint.pprint(summary)

    summary.update({
        "times": times,
        "voltages": voltage_history,
        "final_state": np.array(final_state),
    })
    if event_log is not None:
        for guard_entry in event_log.get("guards", []):
            guard = guard_entry.pop("guard_object", None)
            if guard is not None:
                guard_entry["trigger_time"] = guard.event_time
        summary["events"] = event_log
    return summary


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    CONFIG = SimulationConfig()
    diagnostics = run_simulation(CONFIG)
    print("\nSimulation finished.")
    print(
        "Stored",
        diagnostics["voltages"].shape[0],
        "time samples covering",
        CONFIG.duration,
        "seconds.",
    )
