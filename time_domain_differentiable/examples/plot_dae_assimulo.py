"""Plot results of the Assimulo benchmark for the JAX components.

This module imports :mod:`dae_assimulo` to run the reduced IEEE‑9 case with
Assimulo's IDA solver and then visualises bus voltages and currents in the same
format used by ``main_clean_rpnn.py``.  Keeping the plotting in a separate file
mirrors the repository's layout and avoids optional matplotlib dependencies for
the core solver.
"""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

from time_domain_differentiable.examples.dae_assimulo import (
    main as run_simulation,
)


def plot(
    atol: float,
    rtol: float,
    output: Path | str = Path("plot_dae_assimulo.png"),
    *,
    dry_run: bool = False,
):
    if dry_run:
        print("Dry run: skipping Assimulo plot generation.")
        return
    data = run_simulation(atol=atol, rtol=rtol)
    cpu_time = data["cpu_time"]
    t = data["t"]
    v_mag = data["v_mag"]
    v_ang = data["v_ang"]
    net_mag = data["net_current_mag"]
    net_ang = data["net_current_ang"]
    comp_mag = data["components_currents_mag"]
    comp_ang = data["components_currents_ang"]
    diff_mag = data["diff_current_mag"]
    diff_ang = data["diff_current_ang"]

    nb = v_mag.shape[0]

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)

    for b in range(nb):
        axes[0, 0].plot(t, v_mag[b], label=f"Bus {b}")
        axes[0, 1].plot(t, v_ang[b], label=f"Bus {b}")
        axes[1, 0].plot(t, net_mag[b], label=f"Bus {b}")
        axes[1, 1].plot(t, net_ang[b], label=f"Bus {b}")
        axes[2, 0].plot(t, comp_mag[b], label=f"Bus {b}")
        axes[2, 1].plot(t, comp_ang[b], label=f"Bus {b}")
        axes[3, 0].plot(t, diff_mag[b], label=f"Bus {b}")
        axes[3, 1].plot(t, diff_ang[b], label=f"Bus {b}")

    axes[0, 0].set_ylabel("|V| [p.u.]")
    axes[0, 1].set_ylabel("∠V [rad]")
    axes[1, 0].set_ylabel("|I_net| [p.u.]")
    axes[1, 1].set_ylabel("∠I_net [rad]")
    axes[2, 0].set_ylabel("|I_comp| [p.u.]")
    axes[2, 1].set_ylabel("∠I_comp [rad]")
    axes[3, 0].set_ylabel("|ΔI| [p.u.]")
    axes[3, 1].set_ylabel("∠ΔI [rad]")
    axes[3, 0].set_xlabel("Time [s]")
    axes[3, 1].set_xlabel("Time [s]")

    for ax_row in axes:
        for ax in ax_row:
            ax.legend()

    plt.tight_layout()
    plt.savefig(output)
    print(f"Solution CPU time: {cpu_time:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtol", type=float, default=1e-6, help="Relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plot_dae_assimulo.png"),
        help="Destination for the generated plot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without running the Assimulo solver",
    )
    args = parser.parse_args()
    if args.dry_run:
        print("Dry run: skipping Assimulo plot generation.")
    else:
        plot(atol=args.atol, rtol=args.rtol, output=args.output)
