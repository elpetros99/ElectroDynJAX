"""Demonstrate line and bus fault events on the reduced IEEE-9 system.

This script mirrors the standalone style of
:mod:`time_domain_differentiable.cli.main_clean_rpnn` so it can be executed
directly from the repository root::

    python -m time_domain_differentiable.cli.main_network_events

Two network events are exercised:

* a line outage between buses 0 and 3 at ``t = 0.05`` s, and
* a short-circuit on bus 0 adding a 5 p.u. shunt conductance at ``t = 0.075`` s.

The simulator integrates to ``t = 0.1`` s, writes a plot of the full history to
``network_events.png`` and prints the post-event admittances for inspection.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running this file as a script by adding the repository root to sys.path
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import time
from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import equinox as eqx

from .main_clean_rpnn import build_case9
from time_domain_differentiable.simulation import Simulator


def main(
    *,
    duration: float = 1.0,
    num_points: int = 500,
    plot: bool = True,
    plot_file: Path | str = "network_events.png",
    dry_run: bool = False,
) -> None:
    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num-points must be at least 2")
    max_event_time = max(0.05, 0.075)
    if duration < max_event_time:
        raise ValueError(
            "duration must cover the scheduled events (>= 0.075 s for this demo)"
        )
    # Construct the reduced network and its steady-state initial condition
    net, ini, *_ = build_case9()

    # Register a line outage and subsequent bus fault
    sim = Simulator(net)
    sim.add_line_outage(0, 3, T_event=0.05)
    sim.add_bus_short_circuit(0, g_fault=5.0, b_fault=0.0, T_event=0.075)

    schedule = sim.prepare_events(duration, num_points)
    if dry_run:
        dts = jnp.asarray(schedule[0])
        if dts.size:
            print(
                "Prepared schedule with "
                f"{dts.size} macro steps spanning {float(dts.sum()):.6f}s"
            )
        else:
            print("Prepared schedule with no macro steps")
        return
    run_jit = eqx.filter_jit(sim._run_scan)
    run_compiled = run_jit.lower(ini, *schedule, duration, num_points).compile()

    start = time.time()
    (
        t_final_val,
        solved,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = run_compiled(
        ini, *schedule, duration, num_points
    )
    elapsed = time.time() - start

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    # Produce a plot of the simulation history
    if plot:
        sim.plot_all(filename=str(plot_file))

    # Report the updated admittances after both events and the runtime
    print("Post-line  G[0,3] =", float(sim.network.G[0, 3]))
    print("Post-line  B[0,3] =", float(sim.network.B[0, 3]))
    print("Post-bus   G[0,0] =", float(sim.network.G[0, 0]))
    print("Post-bus   B[0,0] =", float(sim.network.B[0, 0]))
    print(f"Execution time: {elapsed:.6f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Simulation horizon in seconds",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=500,
        help="Number of macro time samples",
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        help="Destination for the diagnostic plot (defaults to network_events.png)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the diagnostic plot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Construct the case and exit without running the simulator",
    )
    args = parser.parse_args()
    plot_target = args.plot_file if args.plot_file is not None else "network_events.png"
    main(
        duration=args.duration,
        num_points=args.num_points,
        plot=not args.no_plot,
        plot_file=plot_target,
        dry_run=args.dry_run,
    )
