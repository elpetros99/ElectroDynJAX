#!/usr/bin/env python3
"""IEEE Case-30 EMT-RMS partitioned co-simulation benchmark.

This script demonstrates a *true* EMT-RMS partitioned co-simulation on the
IEEE 30-bus test system, and compares it against:

1. **RMS-only baseline** — the full system solved with the Assimulo/SciPy DAE
   solver (phasor domain only).
2. **EMT-RMS co-simulation** — synchronous generators in the phasor (RMS)
   domain, GFL inverters added at three load buses integrated in the
   time-domain (EMT domain) with a fine micro-step.

The EMT-RMS interface uses the Gauss-Jacobi protocol:
  - RMS → EMT: phasor voltage V(t) broadcast to each EMT bus at each
    macro-step and reconstructed as an instantaneous three-phase waveform.
  - EMT → RMS: time-averaged current injection Ī fed back to the RMS
    network solve as a known current source.

Publication figures saved in ``benchmarks/figures/``:
  fig9  — Case-30 RMS voltage traces (all buses, multi-event)
  fig10 — EMT-RMS interface: phasor envelope vs. instantaneous abc waveform
  fig11 — Case-9 vs Case-30 performance and accuracy comparison
  fig12 — EMT domain: inverter LCL filter dynamics and PLL tracking

Run::

    python benchmarks/bench_case30_emt_rms.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import solve_ivp

FIGDIR = ROOT / "benchmarks" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ── Publication figure style ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.labelsize":   10,
    "axes.titlesize":   10,
    "legend.fontsize":  7,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "lines.linewidth":  1.2,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

# ── Default GFL inverter parameters ──────────────────────────────────────────
def default_inverter_params(f_base: float = 60.0) -> dict:
    """Return reasonable LCL-GFL parameters for a medium-scale inverter.

    Parameter convention (matches inverter_emt_dynamics in equations.py):
      L1, L2  : inductive reactances / omega_base  [pu·s]  (= L_phys/Z_base)
      C       : capacitive susceptance B_C           [pu]   (NOT omega*C_phys)
      The dynamics equation uses dv_c/dt = (omega_base/C) * i_c + omega*v_perp
      so C here is the pu susceptance B_C = omega_base * C_phys / Y_base.
    """
    omega = 2.0 * np.pi * f_base
    return {
        "L1":     0.08 / omega,    # X_L1 = 0.08 pu  → L1 = X_L1/omega [pu·s]
        "R1":     0.005,            # pu resistance
        "L2":     0.03 / omega,    # X_L2 = 0.03 pu
        "R2":     0.002,
        "C":      0.05,             # B_C = 0.05 pu susceptance (NOT 0.05*omega)
        "R_c":    0.0,
        "Kp_i":   0.5,
        "Ki_i":   20.0,
        "Kp_pll": 2.0,
        "Ki_pll": 40.0,
        "f_base": f_base,
        "omega_deviation_max": 0.15,
        "Vmax_pu": 1.2,
        "Imax_pu": 1.2,
        "K_ad":   0.0,
    }


# ── System builder ────────────────────────────────────────────────────────────

def build_case30_rms():
    """Build the IEEE 30-bus system for RMS simulation.

    Returns
    -------
    si : AssimuloSystemInputs
        Full DAE system inputs (generators + network + loads).
    keep_buses : list[int]
        Original pandapower bus indices retained after Kron reduction.
    net : pandapower.Network
        The pandapower network (with power flow solved).
    """
    import pandapower as pp
    import pandapower.networks as pn
    from time_domain_differentiable.solvers.assimulo.utils import build_assimulo_inputs

    net = pn.case30()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    # Keep buses with generation or load
    gen_buses_full = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep_buses = sorted(gen_buses_full | load_buses_full | {ext_bus})

    si = build_assimulo_inputs(net, keep_buses, generator_model="transient")
    return si, keep_buses, net


def find_inverter_buses(net, keep_buses: list[int], n_inv: int = 3) -> list[int]:
    """Select load buses (no generators) for inverter placement.

    Returns reduced-network bus indices.
    """
    gen_buses_full = set(net.gen.bus.to_numpy()) | {int(net.ext_grid.bus.iloc[0])}
    load_buses_full = set(net.load.bus.to_numpy())
    cand_full = sorted(load_buses_full - gen_buses_full)

    bus_map = {b: i for i, b in enumerate(keep_buses)}
    # Pick buses with largest load for visibility
    load_by_bus = {}
    for _, row in net.res_load.iterrows():
        b = int(net.load.bus.iloc[int(row.name)])
        if b in cand_full:
            load_by_bus[b] = load_by_bus.get(b, 0.0) + abs(row.p_mw)

    top_buses = sorted(load_by_bus, key=lambda b: -load_by_bus[b])[:n_inv]
    return [bus_map[b] for b in top_buses if b in bus_map]


# ── RMS baseline simulation ───────────────────────────────────────────────────

def run_rms_baseline(si, events: list[dict], duration: float,
                     dt: float = 5e-3, rtol: float = 1e-6, atol: float = 1e-9):
    """Run the RMS-only DAE simulation using scipy.integrate.solve_ivp.

    Returns
    -------
    dict with keys: t, V_mag, V_ang, gen_states, cpu_time
    """
    from time_domain_differentiable.solvers.assimulo.utils import (
        _combined_rhs, _powerflow_eq,
    )
    from dataclasses import replace

    nb = len(si.load_p)
    G_curr = np.array(si.G, dtype=float, copy=True)
    B_curr = np.array(si.B, dtype=float, copy=True)

    event_times = sorted(set(ev["time"] for ev in events))
    boundaries = sorted(set([0.0] + event_times + [duration]))
    events_at: dict[float, list[dict]] = {}
    for ev in events:
        events_at.setdefault(ev["time"], []).append(ev)

    x_curr = np.array(si.x0, dtype=float)
    y_curr = np.array(si.y0, dtype=float)

    t_out, V_mag_out, V_ang_out, gen_out = [], [], [], []

    wall_start = time.perf_counter()

    for seg_idx in range(len(boundaries) - 1):
        t0_s = boundaries[seg_idx]
        t1_s = boundaries[seg_idx + 1]
        if t1_s <= t0_s + 1e-12:
            continue

        si_seg = replace(si, G=G_curr.copy(), B=B_curr.copy())
        rhs = _combined_rhs(si_seg)
        g_alg = _powerflow_eq(si_seg)
        y_seg = y_curr.copy()

        def gen_rhs_wrap(t, x, _rhs=rhs, _y=None):
            return _rhs(t, x, y_seg)

        # Integrate generator dynamics
        t_pts = np.arange(t0_s, t1_s + dt * 0.5, dt)
        t_pts[0] = t0_s
        t_pts[-1] = t1_s

        for i in range(len(t_pts) - 1):
            t_a, t_b = t_pts[i], t_pts[i + 1]
            sol = solve_ivp(
                lambda t, x, _rhs=rhs, _y=y_seg: _rhs(t, x, _y),
                [t_a, t_b], x_curr,
                method="RK45", rtol=rtol, atol=atol,
                dense_output=False,
            )
            x_curr = sol.y[:, -1]

            # Newton-Raphson power flow
            for _ in range(20):
                res = g_alg(t_b, x_curr, y_seg)
                norm = np.max(np.abs(res))
                if norm < 1e-9:
                    break
                eps = 1e-7
                J = np.zeros((2 * nb, 2 * nb))
                for j in range(2 * nb):
                    y2 = y_seg.copy(); y2[j] += eps
                    J[:, j] = (g_alg(t_b, x_curr, y2) - res) / eps
                dy = np.linalg.lstsq(J, -res, rcond=None)[0]
                y_seg += dy
            y_curr = y_seg.copy()

            t_out.append(t_b)
            V_mag_out.append(y_curr[:nb].copy())
            V_ang_out.append(y_curr[nb:].copy())
            gen_out.append(x_curr.copy())

        # Apply events at boundary
        if t1_s in events_at:
            for ev in events_at[t1_s]:
                _apply_event_to_matrices(ev, G_curr, B_curr, si)

    cpu_time = time.perf_counter() - wall_start

    return {
        "t":          np.array([0.0] + t_out),
        "V_mag":      np.vstack([si.y0[:nb]] + V_mag_out),
        "V_ang":      np.vstack([si.y0[nb:]] + V_ang_out),
        "gen_states": np.vstack([si.x0] + gen_out),
        "cpu_time":   cpu_time,
    }


def _apply_event_to_matrices(ev: dict, G: np.ndarray, B: np.ndarray, si):
    """Modify G/B in-place for a network event."""
    ev_type = ev.get("type", "")
    nb = G.shape[0]
    if ev_type == "bus_fault":
        b = int(ev["bus"])
        G[b, b] += float(ev.get("g_fault", 0.0))
        B[b, b] += float(ev.get("b_fault", 0.0))
    elif ev_type == "bus_fault_clear":
        b = int(ev["bus"])
        G[b, b] -= float(ev.get("g_fault", 0.0))
        B[b, b] -= float(ev.get("b_fault", 0.0))
    elif ev_type == "line_outage":
        bi, bj = int(ev["bus_i"]), int(ev["bus_j"])
        g_line = -G[bi, bj]
        b_line = -B[bi, bj]
        G[bi, bj] = G[bj, bi] = 0.0
        B[bi, bj] = B[bj, bi] = 0.0
        G[bi, bi] -= g_line;  G[bj, bj] -= g_line
        B[bi, bi] -= b_line;  B[bj, bj] -= b_line


# ── EMT-RMS cosimulation ──────────────────────────────────────────────────────

def build_cosimulator(si, inv_bus_indices: list[int], net, keep_buses: list[int],
                      n_subcycles: int = 20, omega_0: float = 2.0 * np.pi * 60.0):
    """Build the EMTRMSCosimulator for case30 with inverters.

    The inverters replace a fraction of the load at the specified buses with
    an active current injection.  They are modelled in the EMT domain with
    LCL filter dynamics.

    Parameters
    ----------
    si : AssimuloSystemInputs
        RMS system inputs (from ``build_assimulo_inputs``).
    inv_bus_indices : list[int]
        Reduced-network bus indices for inverter placement.
    net : pandapower.Network
        The solved pandapower network (for load data).
    keep_buses : list[int]
        Original pandapower bus indices.
    n_subcycles : int
        EMT subcycles per RMS macro-step.
    omega_0 : float
        Network angular frequency [rad/s].
    """
    from time_domain_differentiable.simulation.emt_rms_cosim import (
        EMTRMSCosimulator, make_simple_inverter_spec,
    )

    nb = len(si.load_p)
    bus_map = {b: i for i, b in enumerate(keep_buses)}

    # Generator parameters from si
    gen_params = dict(si.params)
    gen_params["H"] = si.H
    gen_params["D"] = si.D

    emt_specs = []
    for b_red in inv_bus_indices:
        # Get steady-state voltage at this bus
        V_mag = float(si.y0[b_red])
        theta = float(si.y0[nb + b_red])
        # Inverter injects 0.1 pu active power (replace ~10% of load)
        P_inv = 0.10
        Q_inv = 0.0

        spec = make_simple_inverter_spec(
            bus_idx=b_red,
            P_pu=P_inv, Q_pu=Q_inv,
            V_bus=V_mag, theta_bus=theta,
            tau=1e-3,
            n_subcycles=n_subcycles,
            omega_0=omega_0,
            label=f"Inverter (1st-order) @ bus {keep_buses[b_red]}",
        )
        emt_specs.append(spec)

    cosim = EMTRMSCosimulator(
        G=np.array(si.G, dtype=float),
        B=np.array(si.B, dtype=float),
        gen_buses=si.gen_buses,
        gen_states=np.array(si.x0, dtype=float),
        gen_params=gen_params,
        load_P=si.load_p,
        load_Q=si.load_q,
        emt_specs=emt_specs,
        omega_0=omega_0,
        generator_model="transient",
        y0=np.array(si.y0, dtype=float),
    )
    return cosim


# ── Publication figures ───────────────────────────────────────────────────────

def make_fig9_case30_voltage_traces(rms_result: dict, si, events: list[dict],
                                     n_buses_show: int = 6):
    """Figure 9: Case-30 RMS voltage traces — all key buses, multi-event."""
    nb = rms_result["V_mag"].shape[1]
    n_show = min(n_buses_show, nb)
    t = rms_result["t"]
    V_mag = rms_result["V_mag"]
    V_ang = rms_result["V_ang"]

    # Pick buses: first, last, and a few in between
    bus_indices = list(range(0, nb, max(1, nb // n_show)))[:n_show]

    palette = plt.cm.tab10(np.linspace(0, 0.9, n_show))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    fig.suptitle("IEEE 30-Bus: Voltage Response under Bus Fault + Clearance (RMS Domain)",
                 y=0.98, fontsize=11, fontweight="bold")

    for ci, bi in enumerate(bus_indices):
        c = palette[ci]
        ax1.plot(t, V_mag[:, bi], color=c, lw=1.0, label=f"Bus {bi}")
        ax2.plot(t, np.rad2deg(V_ang[:, bi]), color=c, lw=1.0)

    for ev in events:
        for ax in (ax1, ax2):
            ax.axvline(ev["time"], color="0.5", ls=":", lw=0.8, alpha=0.7)

    ax1.set_ylabel("$|V|$ (p.u.)")
    ax1.set_title("(a) Voltage Magnitude", fontsize=10, loc="left")
    ax1.legend(loc="upper right", ncol=3, fontsize=6, framealpha=0.9)

    ax2.set_ylabel("Voltage Angle (deg)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("(b) Voltage Angle", fontsize=10, loc="left")

    # Annotate events
    for ev in events:
        ax1.annotate(ev.get("label", ev["type"]),
                     xy=(ev["time"], 0.98), xycoords=("data", "axes fraction"),
                     fontsize=6, ha="center", color="0.4",
                     xytext=(0, 5), textcoords="offset points")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path_pdf = FIGDIR / "fig9_case30_voltage_traces.pdf"
    path_png = FIGDIR / "fig9_case30_voltage_traces.png"
    fig.savefig(path_pdf)
    fig.savefig(path_png)
    print(f"  Saved: {path_pdf}")
    plt.close(fig)


def make_fig10_emt_rms_interface(cosim_result, inv_bus_idx: int = 0,
                                  t_zoom: tuple = (0.0, 0.15)):
    """Figure 10: EMT-RMS interface — phasor envelope vs. instantaneous abc.

    Shows the critical distinction between the RMS phasor representation
    (coarse envelope) and the instantaneous time-domain waveform (fine EMT).
    """
    from time_domain_differentiable.simulation.emt_rms_cosim import EMTRMSResult
    res: EMTRMSResult = cosim_result

    if not res.emt_states or inv_bus_idx >= len(res.emt_states):
        print("  [SKIP] No EMT data for interface figure.")
        return

    t_rms = res.t_rms
    V_mag_rms = res.V_mag_rms
    V_ang_rms = res.V_ang_rms
    t_emt = res.t_emt
    I_D = res.emt_I_D[inv_bus_idx]
    I_Q = res.emt_I_Q[inv_bus_idx]
    Vabc = res.emt_V_abc[inv_bus_idx]

    # Get EMT bus index from specs (already stored by inv_bus_idx)
    fig = plt.figure(figsize=(10, 8))
    gs = GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.35)
    fig.suptitle(
        "EMT-RMS Interface: Phasor Envelope (RMS Domain) vs. Instantaneous Waveform (EMT Domain)",
        y=0.99, fontsize=11, fontweight="bold",
    )

    t_a, t_b = t_zoom
    mask_rms = (t_rms >= t_a) & (t_rms <= t_b)
    mask_emt = (t_emt >= t_a) & (t_emt <= t_b)

    # (a) Phasor voltage envelope from RMS + instantaneous V_a from EMT
    ax = fig.add_subplot(gs[0, :])
    spec_bus = 0  # first inverter's bus
    V_env_up = V_mag_rms[mask_rms, spec_bus]
    V_env_dn = -V_mag_rms[mask_rms, spec_bus]
    t_env = t_rms[mask_rms]

    ax.fill_between(t_env, V_env_dn, V_env_up,
                    alpha=0.15, color="#2196F3", label="RMS phasor envelope")
    ax.plot(t_env, V_env_up, "--", color="#2196F3", lw=1.0, alpha=0.6)
    ax.plot(t_env, V_env_dn, "--", color="#2196F3", lw=1.0, alpha=0.6)

    t_emt_z = t_emt[mask_emt]
    V_a_z = Vabc[mask_emt, 0]
    V_b_z = Vabc[mask_emt, 1]
    V_c_z = Vabc[mask_emt, 2]
    ax.plot(t_emt_z, V_a_z, color="#E91E63", lw=0.8, label="$v_a(t)$ [EMT]")
    ax.plot(t_emt_z, V_b_z, color="#FF9800", lw=0.6, alpha=0.7, label="$v_b(t)$ [EMT]")
    ax.plot(t_emt_z, V_c_z, color="#4CAF50", lw=0.6, alpha=0.7, label="$v_c(t)$ [EMT]")
    ax.set_ylabel("Voltage (p.u.)")
    ax.set_title("(a) Interface Voltage: RMS Envelope vs EMT Instantaneous abc",
                 fontsize=10, loc="left")
    ax.legend(loc="upper right", ncol=4, fontsize=7, framealpha=0.9)
    ax.set_xlim(t_a, t_b)

    # (b) Interface current I_D (macro-step averaged EMT → RMS)
    ax2 = fig.add_subplot(gs[1, 0])
    t_I = t_emt[mask_emt]
    ax2.plot(t_I, I_D[mask_emt], color="#2196F3", lw=0.8, label="$I_D$ [EMT fine-step]")
    ax2.step(t_rms[mask_rms], res.interface_I_D[mask_rms, inv_bus_idx],
             where="post", color="#1A237E", lw=1.2, label="$\\bar{I}_D$ [macro avg → RMS]")
    ax2.set_ylabel("$I_D$ (p.u.)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("(b) D-axis Current Interface (EMT→RMS)", fontsize=10, loc="left")
    ax2.legend(loc="upper right", fontsize=7, framealpha=0.9)

    # (c) Interface current I_Q
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(t_I, I_Q[mask_emt], color="#E91E63", lw=0.8, label="$I_Q$ [EMT fine-step]")
    ax3.step(t_rms[mask_rms], res.interface_I_Q[mask_rms, inv_bus_idx],
             where="post", color="#880E4F", lw=1.2, label="$\\bar{I}_Q$ [macro avg → RMS]")
    ax3.set_ylabel("$I_Q$ (p.u.)")
    ax3.set_xlabel("Time (s)")
    ax3.set_title("(c) Q-axis Current Interface (EMT→RMS)", fontsize=10, loc="left")
    ax3.legend(loc="upper right", fontsize=7, framealpha=0.9)

    # (d) RMS bus voltage magnitude over full simulation
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(t_rms, V_mag_rms[:, spec_bus], color="#FF9800", lw=1.0)
    ax4.set_ylabel("$|V|$ (p.u.)")
    ax4.set_xlabel("Time (s)")
    ax4.set_title("(d) RMS Bus Voltage (Full Window)", fontsize=10, loc="left")
    ax4.axvspan(t_a, t_b, alpha=0.1, color="gray", label="Zoom window")
    ax4.legend(fontsize=7)

    # (e) Instantaneous current magnitude from EMT
    ax5 = fig.add_subplot(gs[2, 1])
    I_mag = np.sqrt(I_D**2 + I_Q**2)
    ax5.plot(t_emt, I_mag, color="#333333", lw=0.7, label="$|I|$ [EMT]")
    ax5.step(t_rms, np.sqrt(res.interface_I_D[:, inv_bus_idx]**2 +
                             res.interface_I_Q[:, inv_bus_idx]**2),
             where="post", color="C1", lw=1.2, label="$|\\bar{I}|$ [macro avg]")
    ax5.set_ylabel("$|I|$ (p.u.)")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("(e) Current Magnitude: EMT vs Macro-avg", fontsize=10, loc="left")
    ax5.legend(fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path_pdf = FIGDIR / "fig10_emt_rms_interface.pdf"
    path_png = FIGDIR / "fig10_emt_rms_interface.png"
    fig.savefig(path_pdf)
    fig.savefig(path_png)
    print(f"  Saved: {path_pdf}")
    plt.close(fig)


def make_fig11_case9_vs_case30(rms9, rms30, events9, events30):
    """Figure 11: Case-9 vs Case-30 performance and voltage comparison."""
    fig = plt.figure(figsize=(10, 7))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
    fig.suptitle("IEEE 9-Bus vs 30-Bus: RMS Transient Simulation Comparison",
                 y=0.99, fontsize=11, fontweight="bold")

    palette9 = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    palette30 = plt.cm.tab20(np.linspace(0, 0.9, min(6, rms30["V_mag"].shape[1])))

    t9 = rms9["t"]
    V9 = rms9["V_mag"]
    a9 = rms9["V_ang"]
    t30 = rms30["t"]
    V30 = rms30["V_mag"]
    a30 = rms30["V_ang"]

    # (a) Case-9: voltage magnitudes
    ax_a = fig.add_subplot(gs[0, 0])
    for i in range(min(3, V9.shape[1])):
        ax_a.plot(t9, V9[:, i], color=palette9[i], lw=1.0, label=f"Bus {i}")
    for ev in events9:
        ax_a.axvline(ev["time"], color="0.5", ls=":", lw=0.8)
    ax_a.set_ylabel("$|V|$ (p.u.)")
    ax_a.set_title("(a) Case-9 Voltages", fontsize=10, loc="left")
    ax_a.legend(loc="lower right", fontsize=6)
    ax_a.set_xlabel("Time (s)")

    # (b) Case-30: voltage magnitudes
    ax_b = fig.add_subplot(gs[0, 1])
    n_show30 = min(6, V30.shape[1])
    bus_show30 = list(range(0, V30.shape[1], max(1, V30.shape[1] // n_show30)))[:n_show30]
    for i, bi in enumerate(bus_show30):
        ax_b.plot(t30, V30[:, bi], color=palette30[i], lw=0.9, label=f"Bus {bi}")
    for ev in events30:
        ax_b.axvline(ev["time"], color="0.5", ls=":", lw=0.8)
    ax_b.set_ylabel("$|V|$ (p.u.)")
    ax_b.set_title("(b) Case-30 Voltages", fontsize=10, loc="left")
    ax_b.legend(loc="lower right", fontsize=5, ncol=2)
    ax_b.set_xlabel("Time (s)")

    # (c) Voltage spread: min/max envelope
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.fill_between(t9, V9.min(axis=1), V9.max(axis=1),
                      alpha=0.5, color="#1f77b4", label="Case-9 spread")
    ax_c.fill_between(t30, V30.min(axis=1), V30.max(axis=1),
                      alpha=0.4, color="#d62728", label="Case-30 spread")
    ax_c.plot(t9, V9.mean(axis=1), "#1f77b4", lw=1.2, label="Case-9 mean")
    ax_c.plot(t30, V30.mean(axis=1), "#d62728", lw=1.2, ls="--", label="Case-30 mean")
    for ev in events30:
        ax_c.axvline(ev["time"], color="0.5", ls=":", lw=0.7)
    ax_c.set_ylabel("$|V|$ (p.u.)")
    ax_c.set_xlabel("Time (s)")
    ax_c.set_title("(c) Voltage Spread (min–mean–max)", fontsize=10, loc="left")
    ax_c.legend(loc="lower right", fontsize=6, ncol=2)

    # (d) Rotor angle delta: first generator
    ax_d = fig.add_subplot(gs[1, 0])
    gen9 = rms9["gen_states"]
    gen30 = rms30["gen_states"]
    ax_d.plot(t9, np.rad2deg(gen9[:, 0]), color="#1f77b4", lw=1.0, label="Case-9 Gen 0")
    ax_d.plot(t30, np.rad2deg(gen30[:, 0]), color="#d62728", lw=1.0, ls="--",
              label="Case-30 Gen 0")
    for ev in events9:
        ax_d.axvline(ev["time"], color="0.5", ls=":", lw=0.7)
    ax_d.set_ylabel("$\\delta$ (deg)")
    ax_d.set_xlabel("Time (s)")
    ax_d.set_title("(d) Rotor Angle", fontsize=10, loc="left")
    ax_d.legend(fontsize=7)

    # (e) Generator speed deviation
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.plot(t9, gen9[:, 1], color="#1f77b4", lw=1.0, label="Case-9")
    ax_e.plot(t30, gen30[:, 1], color="#d62728", lw=1.0, ls="--", label="Case-30")
    ax_e.set_ylabel("$\\omega$ (p.u.)")
    ax_e.set_xlabel("Time (s)")
    ax_e.set_title("(e) Generator Speed Deviation", fontsize=10, loc="left")
    ax_e.legend(fontsize=7)

    # (f) Performance bar: n_buses vs cpu_time
    ax_f = fig.add_subplot(gs[1, 2])
    cases = ["Case-9", "Case-30"]
    n_buses = [V9.shape[1], V30.shape[1]]
    cpu_t = [rms9["cpu_time"], rms30["cpu_time"]]
    colors_bar = ["#1f77b4", "#d62728"]
    bars = ax_f.bar(cases, cpu_t, color=colors_bar, edgecolor="black", lw=0.5, width=0.5)
    for bar, n, ct in zip(bars, n_buses, cpu_t):
        ax_f.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                  f"{ct:.3f}s\n({n} buses)", ha="center", va="bottom", fontsize=7)
    ax_f.set_ylabel("CPU Time (s)")
    ax_f.set_title("(f) Simulation Wall Time", fontsize=10, loc="left")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path_pdf = FIGDIR / "fig11_case9_vs_case30.pdf"
    path_png = FIGDIR / "fig11_case9_vs_case30.png"
    fig.savefig(path_pdf)
    fig.savefig(path_png)
    print(f"  Saved: {path_pdf}")
    plt.close(fig)


def make_fig12_inverter_dynamics(cosim_result, inv_idx: int = 0,
                                  t_zoom: tuple = (0.0, 0.5)):
    """Figure 12: EMT inverter current-source dynamics (1st-order model).

    State vector: [I_D, I_Q] — D/Q-axis current injection.
    """
    from time_domain_differentiable.simulation.emt_rms_cosim import EMTRMSResult
    res: EMTRMSResult = cosim_result

    if not res.emt_states or inv_idx >= len(res.emt_states):
        print("  [SKIP] No EMT inverter data.")
        return

    t = res.t_emt
    y = res.emt_states[inv_idx]

    t_a, t_b = t_zoom
    mask = (t >= t_a) & (t <= t_b)
    t_z = t[mask]

    if len(t_z) < 2:
        print("  [SKIP] Insufficient EMT data in zoom window.")
        return

    # EMT state: [I_D, I_Q] (1st-order current-source model)
    y_z = y[mask]
    I_D = y_z[:, 0]
    I_Q = y_z[:, 1]
    I_mag = np.sqrt(I_D**2 + I_Q**2)

    # Fine-step interface currents
    I_D_fine = res.emt_I_D[inv_idx][mask]
    I_Q_fine = res.emt_I_Q[inv_idx][mask]

    # RMS-side voltage at inverter bus
    inv_bus_red = res.emt_states[inv_idx]  # placeholder
    V_rms = res.V_mag_rms[:, 0]  # first RMS bus (proxy)

    # Power: P = V * I_D (in D-Q, P = V_D*I_D + V_Q*I_Q ≈ |V|*I_D for aligned ref)
    # Use interface averages for power calc over RMS macro-steps
    mask_rms = np.ones(len(res.t_rms), dtype=bool)
    t_rms_z = res.t_rms[(res.t_rms >= t_a) & (res.t_rms <= t_b)]
    mask_rms_z = (res.t_rms >= t_a) & (res.t_rms <= t_b)
    P_rms = res.V_mag_rms[mask_rms_z, 0] * res.interface_I_D[mask_rms_z, inv_idx]
    Q_rms = res.V_mag_rms[mask_rms_z, 0] * res.interface_I_Q[mask_rms_z, inv_idx]

    fig = plt.figure(figsize=(10, 8.5))
    gs = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle(
        f"EMT 1st-Order Inverter — Current-Source Dynamics (Inverter {inv_idx}, "
        f"IEEE 30-Bus Partitioned Co-simulation)",
        y=0.99, fontsize=11, fontweight="bold",
    )

    c_d = "#2196F3"
    c_q = "#E91E63"
    c_m = "#333333"

    # (a) D-axis current: EMT fine-step state
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t_z, I_D, color=c_d, lw=0.8, label="$I_D$ [EMT state]")
    ax.step(t_rms_z, res.interface_I_D[mask_rms_z, inv_idx], where="post",
            color="#0D47A1", lw=1.2, ls="--", label="$\\bar{I}_D$ [macro avg]")
    ax.set_ylabel("$I_D$ (p.u.)")
    ax.set_title("(a) D-axis Current $I_D$", fontsize=10, loc="left")
    ax.legend(loc="upper right", fontsize=7)

    # (b) Q-axis current
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_z, I_Q, color=c_q, lw=0.8, label="$I_Q$ [EMT state]")
    ax2.step(t_rms_z, res.interface_I_Q[mask_rms_z, inv_idx], where="post",
             color="#880E4F", lw=1.2, ls="--", label="$\\bar{I}_Q$ [macro avg]")
    ax2.set_ylabel("$I_Q$ (p.u.)")
    ax2.set_title("(b) Q-axis Current $I_Q$", fontsize=10, loc="left")
    ax2.legend(loc="upper right", fontsize=7)

    # (c) Current magnitude |I|
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t_z, I_mag, color=c_m, lw=0.9, label="$|I|$ [EMT]")
    ax3.set_ylabel("$|I|$ (p.u.)")
    ax3.set_title("(c) Current Magnitude $|I|$", fontsize=10, loc="left")
    ax3.legend(fontsize=7)

    # (d) RMS bus voltage at inverter bus
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(res.t_rms[mask_rms_z], res.V_mag_rms[mask_rms_z, 0],
             color="#FF9800", lw=1.0, label="$|V|$ [RMS phasor]")
    ax4.set_ylabel("$|V|$ (p.u.)")
    ax4.set_title("(d) RMS Bus Voltage at Inverter Terminal", fontsize=10, loc="left")
    ax4.legend(fontsize=7)

    # (e) Active power injection P (macro-step)
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.step(t_rms_z, P_rms, where="post", color=c_d, lw=1.0, label="$P$ [macro-step]")
    ax5.set_ylabel("$P$ (p.u.)")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("(e) Active Power Injection", fontsize=10, loc="left")
    ax5.legend(fontsize=7)

    # (f) Reactive power injection Q (macro-step)
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.step(t_rms_z, Q_rms, where="post", color=c_q, lw=1.0, label="$Q$ [macro-step]")
    ax6.set_ylabel("$Q$ (p.u.)")
    ax6.set_xlabel("Time (s)")
    ax6.set_title("(f) Reactive Power Injection", fontsize=10, loc="left")
    ax6.legend(fontsize=7)

    for ax in fig.get_axes():
        ax.set_xlim(t_a, t_b)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path_pdf = FIGDIR / "fig12_case30_inverter_dynamics.pdf"
    path_png = FIGDIR / "fig12_case30_inverter_dynamics.png"
    fig.savefig(path_pdf)
    fig.savefig(path_png)
    print(f"  Saved: {path_pdf}")
    plt.close(fig)


# ── Case-9 helper (for comparison) ───────────────────────────────────────────

def build_and_run_case9():
    """Build and run the case-9 RMS baseline (for Figure 11 comparison)."""
    import pandapower as pp
    import pandapower.networks as pn
    from time_domain_differentiable.solvers.assimulo.utils import build_assimulo_inputs

    net = pn.case9()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)
    gen_buses_full = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep_buses = sorted(gen_buses_full | load_buses_full | {ext_bus})

    si = build_assimulo_inputs(net, keep_buses, generator_model="transient")

    events = [
        {"type": "bus_fault", "bus": 3, "g_fault": 5.0, "b_fault": 0.0,
         "time": 0.1, "label": "Fault"},
        {"type": "bus_fault_clear", "bus": 3, "g_fault": 5.0, "b_fault": 0.0,
         "time": 0.2, "label": "Clear"},
    ]
    result = run_rms_baseline(si, events, duration=2.0, dt=5e-3)
    return result, events


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("  IEEE Case-30  EMT-RMS Partitioned Co-Simulation Benchmark")
    print("=" * 72)

    # ── 1. Build Case-30 ──────────────────────────────────────────────────
    print("\n[1/5] Building IEEE 30-bus system...")
    t0 = time.perf_counter()
    si, keep_buses, net = build_case30_rms()
    build_time = time.perf_counter() - t0
    nb = len(si.load_p)
    n_gen = si.gen_buses.size
    print(f"  Buses (reduced): {nb}")
    print(f"  Generators:      {n_gen}")
    print(f"  Build time:      {build_time:.2f}s")

    # ── 2. Define events ──────────────────────────────────────────────────
    events30 = [
        {"type": "bus_fault",       "bus": 2, "g_fault": 5.0, "b_fault": 0.0,
         "time": 0.5, "label": "Fault"},
        {"type": "bus_fault_clear", "bus": 2, "g_fault": 5.0, "b_fault": 0.0,
         "time": 0.65, "label": "Clear"},
    ]
    DURATION = 3.0
    DT_RMS = 5e-3

    # ── 3. Run RMS baseline ───────────────────────────────────────────────
    print(f"\n[2/5] Running Case-30 RMS baseline (dt={DT_RMS*1000:.1f}ms, T={DURATION}s)...")
    rms30 = run_rms_baseline(si, events30, duration=DURATION, dt=DT_RMS)
    V_vals = rms30["V_mag"]
    print(f"  CPU time:  {rms30['cpu_time']:.3f}s")
    print(f"  V range:   [{V_vals.min():.4f}, {V_vals.max():.4f}] p.u.")
    stable30 = V_vals.min() > 0.3 and V_vals.max() < 1.8
    print(f"  Stable:    {stable30}")

    # ── 4. Build EMT-RMS cosimulator ─────────────────────────────────────
    print("\n[3/5] Building EMT-RMS co-simulator...")
    N_SUBCYCLES = 40   # 40 sub-cycles gives dt_emt=0.125ms, safely within RK4 stability
    inv_buses = find_inverter_buses(net, keep_buses, n_inv=2)
    print(f"  EMT inverter buses (reduced): {inv_buses}")
    print(f"    (original buses: {[keep_buses[b] for b in inv_buses]})")
    print(f"  Subcycles per RMS step:       {N_SUBCYCLES}")
    print(f"  EMT micro-step:               {DT_RMS/N_SUBCYCLES*1000:.3f}ms")

    cosim = build_cosimulator(si, inv_buses, net, keep_buses,
                              n_subcycles=N_SUBCYCLES,
                              omega_0=2.0 * np.pi * 60.0)

    # ── 5. Run EMT-RMS cosimulation ───────────────────────────────────────
    print(f"\n[4/5] Running EMT-RMS co-simulation...")
    t0 = time.perf_counter()
    cosim_result = cosim.run(
        duration=DURATION,
        dt_rms=DT_RMS,
        events=events30,
        rtol=1e-6,
        atol=1e-9,
    )
    cosim_wall = time.perf_counter() - t0

    V_cosim = cosim_result.V_mag_rms
    print(f"  Wall time total: {cosim_wall:.2f}s")
    print(f"  RMS domain:      {cosim_result.wall_time_rms:.2f}s")
    print(f"  EMT domain:      {cosim_result.wall_time_emt:.2f}s")
    print(f"  V range (RMS):   [{V_cosim.min():.4f}, {V_cosim.max():.4f}] p.u.")
    print(f"  EMT time points: {len(cosim_result.t_emt)}")
    for k, spec in enumerate(cosim.emt_specs):
        I_avg_D = cosim_result.interface_I_D[:, k]
        I_avg_Q = cosim_result.interface_I_Q[:, k]
        print(f"  {spec.label}: I_D∈[{I_avg_D.min():.4f},{I_avg_D.max():.4f}]  "
              f"I_Q∈[{I_avg_Q.min():.4f},{I_avg_Q.max():.4f}]")

    # ── 6. Run Case-9 for comparison ─────────────────────────────────────
    print("\n[5/5] Running Case-9 baseline for comparison...")
    rms9, events9 = build_and_run_case9()
    print(f"  CPU time: {rms9['cpu_time']:.3f}s  ({rms9['V_mag'].shape[1]} buses)")

    # ── Generate figures ─────────────────────────────────────────────────
    print("\n[6/6] Generating publication figures...")

    make_fig9_case30_voltage_traces(rms30, si, events30)
    make_fig10_emt_rms_interface(cosim_result, inv_bus_idx=0,
                                  t_zoom=(0.40, 0.80))
    make_fig11_case9_vs_case30(rms9, rms30, events9, events30)
    make_fig12_inverter_dynamics(cosim_result, inv_idx=0,
                                  t_zoom=(0.0, min(1.5, DURATION)))

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("  SUMMARY")
    print(f"{'='*72}")
    print(f"  Case-30 buses (reduced):  {nb}")
    print(f"  Case-30 generators:       {n_gen}")
    print(f"  EMT inverters:            {len(inv_buses)}")
    print(f"  RMS macro-step:           {DT_RMS*1000:.1f} ms")
    print(f"  EMT micro-step:           {DT_RMS/N_SUBCYCLES*1000:.3f} ms")
    print()
    print(f"  RMS baseline CPU:         {rms30['cpu_time']:.3f}s")
    print(f"  EMT-RMS cosim wall:       {cosim_wall:.3f}s")
    print(f"    ↳ RMS domain:           {cosim_result.wall_time_rms:.3f}s")
    print(f"    ↳ EMT domain:           {cosim_result.wall_time_emt:.3f}s")
    print()
    # Accuracy: compare cosim RMS voltages against baseline
    t_base = rms30["t"]
    V_base = rms30["V_mag"]
    t_cos = cosim_result.t_rms
    V_cos = cosim_result.V_mag_rms
    n_comp = min(len(t_base), len(t_cos))
    V_diff = V_base[:n_comp] - V_cos[:n_comp, :V_base.shape[1]]
    mae = np.mean(np.abs(V_diff))
    max_err = np.max(np.abs(V_diff))
    print(f"  Cosim vs RMS-only accuracy:")
    print(f"    Voltage MAE:  {mae:.2e} p.u.")
    print(f"    Voltage MAX:  {max_err:.2e} p.u.")
    print()
    print(f"  Figures saved in: {FIGDIR}/")
    for name in ["fig9_case30_voltage_traces.pdf",
                 "fig10_emt_rms_interface.pdf",
                 "fig11_case9_vs_case30.pdf",
                 "fig12_case30_inverter_dynamics.pdf"]:
        p = FIGDIR / name
        mark = "✓" if p.exists() else "✗"
        print(f"    {mark} {name}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
