"""Simulate network faults on the reduced IEEE‑9 system using Assimulo.

This standalone script mirrors :mod:`time_domain_differentiable.cli.main_network_events` but relies
on the Assimulo based DAE solver.  A line between buses 0 and 3 is removed at
``t = 0.05`` s followed by a short‑circuit on bus 0 at ``t = 0.075`` s.
Voltages and currents over the entire horizon are plotted to
``assimulo_line_fault.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from time_domain_differentiable.examples.dae_assimulo import (
    build_system,
    combined_rhs,
    powerflow_eq,
)
from time_domain_differentiable.numerics.cdae_funcs import generator_currents
from time_domain_differentiable.solvers.assimulo.dae_solver import (
    AssimuloDAESolver,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtol", type=float, default=1e-6, help="Relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assimulo_line_fault.png"),
        help="Destination for the generated plot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without running the Assimulo solver",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run: skipping Assimulo line-fault simulation.")
        return

    (
        gen_buses,
        Zinv,
        D,
        H,
        Xqd_diff,
        load_p,
        load_q,
        G,
        B,
        x0,
        y0,
    ) = build_system()

    nb = G.shape[0]
    rhs = combined_rhs(gen_buses, Zinv, D, H, Xqd_diff, nb)
    g_pf = powerflow_eq(gen_buses, Zinv, load_p, load_q, G, B)
    solver = AssimuloDAESolver(rhs, g_pf)

    t_span = (0.0, 0.1)
    t_line = 0.05
    t_bus = 0.075

    # Pre-fault segment
    n1 = 25
    t_eval1 = np.linspace(t_span[0], t_line, n1)
    solver_opts = dict(rtol=args.rtol, atol=args.atol)
    sol1 = solver.solve((t_span[0], t_line), x0, y0=y0, t_eval=t_eval1, **solver_opts)
    x_event1 = sol1.y[:, -1].copy()
    y_event1 = sol1.y_alg[:, -1].copy()

    # Line outage between buses 0 and 3
    g_ij = G[0, 3]
    b_ij = B[0, 3]
    G_line = G.copy()
    B_line = B.copy()
    G_line[0, 0] += g_ij
    B_line[0, 0] += b_ij
    G_line[3, 3] += g_ij
    B_line[3, 3] += b_ij
    G_line[0, 3] -= g_ij
    B_line[0, 3] -= b_ij
    G_line[3, 0] -= g_ij
    B_line[3, 0] -= b_ij

    g_line_eq = powerflow_eq(gen_buses, Zinv, load_p, load_q, G_line, B_line)
    solver_line = AssimuloDAESolver(rhs, g_line_eq)

    # Post-line segment up to the bus fault
    n2 = 15
    t_eval2 = np.linspace(t_line, t_bus, n2)
    # Recompute algebraic variables for the post-line topology using ``y_event1``
    # only as an initial guess.  The power-flow equations change after the line
    # outage, so the previous algebraic state is generally inconsistent and must
    # be projected onto the new manifold.
    sol2 = solver_line.solve(
        (t_line, t_bus), x_event1, y_guess=y_event1, t_eval=t_eval2, **solver_opts
    )
    x_event2 = sol2.y[:, -1].copy()
    y_event2 = sol2.y_alg[:, -1].copy()

    # Apply a short-circuit on bus 0 adding a shunt conductance
    g_fault = 5.0
    b_fault = 0.0
    G_bus = G_line.copy()
    B_bus = B_line.copy()
    G_bus[0, 0] += g_fault
    B_bus[0, 0] += b_fault

    g_bus_eq = powerflow_eq(gen_buses, Zinv, load_p, load_q, G_bus, B_bus)
    solver_bus = AssimuloDAESolver(rhs, g_bus_eq)

    # Choose the number of evaluation points for the final segment so the full
    # concatenated trajectory contains roughly 50 samples.  Unlike the original
    # implementation we keep the duplicate samples at the event times to make
    # voltage drops appear instantaneous in the plots, so no additional points
    # are required here.
    n3 = 50 - n1 - n2
    t_eval3 = np.linspace(t_bus, t_span[1], n3)
    # Likewise, the bus fault modifies the network admittance, so use the
    # algebraic state from the line-outage segment only as a starting point for
    # finding a consistent post-fault solution.
    # The fault drastically drops the voltage magnitude at bus 0.  Using the
    # algebraic state from the pre-fault segment as the initial guess can be too
    # far from the consistent solution for the nonlinear solver to converge.
    # Nudge the magnitude at the faulted bus toward zero before computing a
    # consistent state.
    y_guess3 = y_event2.copy()
    # Push the voltage magnitude and angle at the faulted bus toward zero so the
    # algebraic projection converges to the physically relevant root.  Without
    # this adjustment the solver may settle on a solution with a negative
    # magnitude (equivalent to a 180° phase shift) leaving the bus voltage near
    # ``-1`` p.u.
    y_guess3[0] = 0.0
    y_guess3[nb + 0] = 0.0
    sol3 = solver_bus.solve(
        (t_bus, t_span[1]), x_event2, y_guess=y_guess3, t_eval=t_eval3, **solver_opts
    )

    cpu_time_pre = sol1.cpu_time
    cpu_time_line = sol2.cpu_time
    cpu_time_bus = sol3.cpu_time
    cpu_time_total = cpu_time_pre + cpu_time_line + cpu_time_bus

    # Concatenate solutions keeping the first sample from each segment.  Having
    # both the pre- and post-event values at the same time index produces a
    # vertical line in the plot, matching the instantaneous drop seen in the
    # JAX-based demo.
    t = np.concatenate([sol1.t, sol2.t, sol3.t])
    x = np.concatenate([sol1.y, sol2.y, sol3.y], axis=1)
    y_alg = np.concatenate([sol1.y_alg, sol2.y_alg, sol3.y_alg], axis=1)
    mag = y_alg[:nb]
    ang = y_alg[nb:]

    n_pre = sol1.t.size
    n_line = sol2.t.size

    # Voltages during each segment
    v_r1 = mag[:, :n_pre] * np.cos(ang[:, :n_pre])
    v_i1 = mag[:, :n_pre] * np.sin(ang[:, :n_pre])
    v_r2 = mag[:, n_pre : n_pre + n_line] * np.cos(ang[:, n_pre : n_pre + n_line])
    v_i2 = mag[:, n_pre : n_pre + n_line] * np.sin(ang[:, n_pre : n_pre + n_line])
    v_r3 = mag[:, n_pre + n_line :] * np.cos(ang[:, n_pre + n_line :])
    v_i3 = mag[:, n_pre + n_line :] * np.sin(ang[:, n_pre + n_line :])

    # Currents for each segment
    i_r1 = G @ v_r1 - B @ v_i1
    i_i1 = B @ v_r1 + G @ v_i1
    i_r2 = G_line @ v_r2 - B_line @ v_i2
    i_i2 = B_line @ v_r2 + G_line @ v_i2
    i_r3 = G_bus @ v_r3 - B_bus @ v_i3
    i_i3 = B_bus @ v_r3 + G_bus @ v_i3
    i_r = np.concatenate([i_r1, i_r2, i_r3], axis=1)
    i_i = np.concatenate([i_i1, i_i2, i_i3], axis=1)

    # Component currents
    n_steps = t.size
    ic_r = np.zeros_like(i_r)
    ic_i = np.zeros_like(i_i)
    S_load = load_p + 1j * load_q
    for k in range(n_steps):
        V = mag[:, k] * np.exp(1j * ang[:, k])
        with np.errstate(divide="ignore", invalid="ignore"):
            I_load = np.conj(
                np.divide(
                    S_load,
                    V,
                    out=np.zeros_like(S_load, dtype=complex),
                    where=np.abs(V) > 1e-12,
                )
            )
        ic_r[:, k] = -I_load.real
        ic_i[:, k] = -I_load.imag
        generator_currents(
            gen_buses.size,
            x[:, k],
            gen_buses,
            mag[:, k],
            ang[:, k],
            Zinv,
            ic_r[:, k],
            ic_i[:, k],
            nb,
        )

    diff_r = i_r - ic_r
    diff_i = i_i - ic_i
    net_mag = np.sqrt(i_r**2 + i_i**2)
    net_ang = np.arctan2(i_i, i_r)
    comp_mag = np.sqrt(ic_r**2 + ic_i**2)
    comp_ang = np.arctan2(ic_i, ic_r)
    diff_mag = np.sqrt(diff_r**2 + diff_i**2)
    diff_ang = np.arctan2(diff_i, diff_r)

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    for b in range(nb):
        axes[0, 0].plot(t, mag[b], label=f"Bus {b}")
        axes[0, 1].plot(t, ang[b], label=f"Bus {b}")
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
    plt.savefig(args.output)

    print("Post-line G[0,3] =", float(G_line[0, 3]))
    print("Post-line B[0,3] =", float(B_line[0, 3]))
    print("Post-bus G[0,0] =", float(G_bus[0, 0]))
    print("Post-bus B[0,0] =", float(B_bus[0, 0]))
    print(f"Assimulo CPU time pre-fault: {cpu_time_pre:.3f} s")
    print(f"Assimulo CPU time post-line: {cpu_time_line:.3f} s")
    print(f"Assimulo CPU time post-bus : {cpu_time_bus:.3f} s")
    print(f"Total Assimulo CPU time: {cpu_time_total:.3f} s")


if __name__ == "__main__":
    main()
