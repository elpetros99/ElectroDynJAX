"""Trigger a line outage when a current limit is exceeded using guard events."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":  # pragma: no cover - script entry
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import jax
import numpy as np

from time_domain_differentiable.cli.main_clean_rpnn import build_case9
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.utils import configure_cpu_parallelism


def _largest_branch_current(G: np.ndarray, B: np.ndarray, voltages: np.ndarray) -> tuple[int, int, float]:
    """Return the line with the largest complex current magnitude."""

    nb = G.shape[0]
    max_pair = (0, 0)
    max_current = 0.0
    complex_volt = voltages[:, 0] * np.exp(1j * voltages[:, 1])
    for i in range(nb):
        for j in range(i + 1, nb):
            y_ij = complex(G[i, j], B[i, j])
            if abs(y_ij) < 1e-9:
                continue
            current = y_ij * (complex_volt[i] - complex_volt[j])
            magnitude = float(np.abs(current))
            if magnitude > max_current:
                max_current = magnitude
                max_pair = (i, j)
    return max_pair[0], max_pair[1], max_current


def main(*, duration: float = 0.05, num_points: int = 200, limit_margin: float = 0.9) -> None:
    """Run the reduced IEEE-9 case with a guard-based line trip."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num_points must be at least 2")
    if not (0.0 < limit_margin < 1.0):
        raise ValueError("limit_margin must lie in (0, 1)")

    configure_cpu_parallelism()
    jax.config.update("jax_enable_x64", True)

    network, ini_cond, _net_pp, _keep = build_case9()

    volt0 = np.asarray(ini_cond[:, 0, -2:], dtype=float)
    G = np.asarray(network.G, dtype=float)
    B = np.asarray(network.B, dtype=float)
    bus_i, bus_j, base_current = _largest_branch_current(G, B, volt0)
    if base_current <= 0:
        raise RuntimeError("No energised line found in the reduced network")

    limit = limit_margin * base_current
    print(
        f"Arming guard on line ({bus_i}, {bus_j}) with limit {limit:.4f} pu",
        f"(steady-state current {base_current:.4f} pu)",
    )

    sim = Simulator(network)
    guard = sim.add_line_current_limit_guard(bus_i, bus_j, limit)

    sim.run(ini_cond, t_final=duration, num_points=num_points)

    if guard.event_time is None:
        print("Guard never triggered; line remained in service")
        return

    print(f"Guard triggered at t = {guard.event_time:.6f} s")
    print(f"Post-event admittance G[{bus_i},{bus_j}] = {float(sim.network.G[bus_i, bus_j]):+.6f}")

    output_path = Path("line_guard_results.png")
    sim.plot_all(filename=str(output_path))
    print(f"Saved diagnostic plot to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=0.05, help="Simulation horizon in seconds")
    parser.add_argument("--num-points", type=int, default=200, help="Number of macro time samples")
    parser.add_argument(
        "--limit-margin",
        type=float,
        default=0.9,
        help="Fraction of the steady-state current used as the protection limit",
    )
    args = parser.parse_args()
    main(duration=args.duration, num_points=args.num_points, limit_margin=args.limit_margin)
