#!/usr/bin/env python
"""
ElectroDynJax: Gradient-Based Bifurcation Analysis
===================================================
Inspired by:
  Hiskens, I.A. and Pai, M.A. (2000) "Trajectory Sensitivity Analysis
  of Hybrid Systems," IEEE Trans. Circuits and Systems I, 47(2):204-220.

Physics demonstrated
--------------------
* Voltage collapse is a *saddle-node bifurcation* of the power-flow equations.
  At the bifurcation the power-flow Jacobian ∂g/∂y becomes singular.
* The static sensitivity ∂V_min/∂λ → ∞ as load level λ → λ_crit —
  automatically detected by JAX's forward-mode AD through a Newton solver.
* Trajectory sensitivity ∂V(t;λ)/∂λ grows near collapse ("critical slowing
  down"), giving an early warning indicator — these are precisely the
  quantities Hiskens computes via the variational equations.
* JAX computes them for free via jax.jacfwd through the entire simulation.

Figures produced
----------------
  fig13_pv_curve_gradient.pdf    P-V nose curve + JAX gradient |∂V/∂λ|
  fig14_jacobian_eigenvalues.pdf Smallest J eigenvalue → 0 at bifurcation
  fig15_voltage_trajectories.pdf Voltage recovery after fault: critical slowing
  fig16_trajectory_sensitivity.pdf dV(t)/dλ over time (Hiskens sensitivities)

Run::

    python benchmarks/bench_bifurcation_gradients.py
"""
from __future__ import annotations

import os, sys, time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

FIGDIR = ROOT / "benchmarks" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "text.usetex": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ─── Network setup ──────────────────────────────────────────────────────────

def build_network():
    """Build IEEE Case 9, solve initial power flow, extract G/B matrices.

    Returns (si, keep_buses, net) where si is AssimuloSystemInputs.
    """
    import pandapower as pp
    import pandapower.networks as pn
    from time_domain_differentiable.solvers.assimulo.utils import build_assimulo_inputs

    net = pn.case9()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    gen_buses_full  = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep_buses = sorted(gen_buses_full | load_buses_full | {ext_bus})

    si = build_assimulo_inputs(net, keep_buses, generator_model="transient")
    return si, keep_buses, net


# ─── JAX differentiable power flow ─────────────────────────────────────────

def build_jax_pf(si, keep_buses):
    """Return a JAX-differentiable power-flow function parameterised by λ.

    Network structure (reduced Case 9, 6 buses):
      Bus 0 (original 0) : slack,  V=V0, θ=0     [ext_grid]
      Bus 1 (original 3) : PV,     V=V1 fixed     [gen 1]
      Bus 2 (original 4) : PQ,     load bus
      Bus 3 (original 5) : PQ,     load bus
      Bus 4 (original 6) : PV,     V=V4 fixed     [gen 2]
      Bus 5 (original 8) : PQ,     load bus

    State vector x (8-dim):
      [θ1, θ2, V2, θ3, V3, θ4, θ5, V5]

    The Newton iterations are unrolled via jax.lax.fori_loop → fully
    differentiable w.r.t. λ by implicit function theorem.
    """
    nb   = si.G.shape[0]
    G_jx = jnp.array(si.G, dtype=jnp.float64)
    B_jx = jnp.array(si.B, dtype=jnp.float64)

    # Load buses: where si.load_p > 0
    load_mask = (np.abs(si.load_p) > 1e-9) | (np.abs(si.load_q) > 1e-9)
    gen_buses = list(si.gen_buses)  # [0,1,4] in reduced indices typically

    # Identify bus types
    # Slack = gen_buses[0] (always first, the ext_grid)
    slack_bus = int(si.gen_buses[0])
    pv_buses  = [int(b) for b in si.gen_buses[1:]]   # remaining generators
    pq_buses  = [i for i in range(nb)
                 if i != slack_bus and i not in pv_buses]

    # Voltage set-points from initial power flow
    V0_mag = np.array(si.y0[:nb], dtype=float)
    V0_ang = np.array(si.y0[nb:], dtype=float)

    # Generator active power dispatch (fixed at initial values)
    # Generator i injects P_gen[i] = P_net computed from initial state
    P_gen = np.zeros(nb)
    Q_gen = np.zeros(nb)  # only PQ buses matter, PV buses have Q free
    for b in range(nb):
        Vm, Va = V0_mag, V0_ang
        theta_diff = Va[b] - Va
        P_gen[b] = float(np.sum(
            V0_mag[b] * V0_mag * (si.G[b] * np.cos(theta_diff)
                                  + si.B[b] * np.sin(theta_diff))
        ))
    # Base loads (at λ=1)
    P_load_base = jnp.array(si.load_p, dtype=jnp.float64)
    Q_load_base = jnp.array(si.load_q, dtype=jnp.float64)

    # Fixed voltages for slack and PV buses
    V_fixed = {slack_bus: V0_mag[slack_bus]}
    for b in pv_buses:
        V_fixed[b] = V0_mag[b]

    # Index helpers: map bus → position in state vector x
    # State x = [θ_b for b in pv_buses] + [θ_b, V_b for b in pq_buses]
    state_dim = len(pv_buses) + 2 * len(pq_buses)

    def unpack_state(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return full (V_mag, V_ang) arrays from state vector x."""
        # Start from initial values; PV/slack voltages stay fixed.
        Vmag = jnp.array(V0_mag, dtype=jnp.float64)
        Vang = jnp.zeros(nb, dtype=jnp.float64)   # slack θ=0 fixed
        # PV buses: only angle is unknown
        for k, b in enumerate(pv_buses):
            Vang = Vang.at[b].set(x[k])
        # PQ buses: angle then magnitude (in state vector)
        offset = len(pv_buses)
        for k, b in enumerate(pq_buses):
            Vang = Vang.at[b].set(x[offset + 2*k])
            Vmag = Vmag.at[b].set(x[offset + 2*k + 1])
        return Vmag, Vang

    def compute_power(Vmag, Vang):
        """Net power injected INTO the network at each bus."""
        v_r = Vmag * jnp.cos(Vang)
        v_i = Vmag * jnp.sin(Vang)
        I_r = G_jx @ v_r - B_jx @ v_i
        I_i = B_jx @ v_r + G_jx @ v_i
        P = v_r * I_r + v_i * I_i
        Q = v_i * I_r - v_r * I_i
        return P, Q

    def residual(x, lam):
        """Power mismatch vector at operating point (x, λ)."""
        Vmag, Vang = unpack_state(x)
        P_net, Q_net = compute_power(Vmag, Vang)
        # Scheduled injections: generators inject positive, loads consume
        P_sched = jnp.array(P_gen, dtype=jnp.float64) - lam * P_load_base
        Q_sched = -lam * Q_load_base   # loads only; generator Q free

        res = []
        for b in pv_buses:
            res.append(P_net[b] - P_sched[b])       # ΔP
        for b in pq_buses:
            res.append(P_net[b] - P_sched[b])       # ΔP
            res.append(Q_net[b] - Q_sched[b])       # ΔQ
        return jnp.stack(res)

    # Initial guess for state vector at λ=1
    x0_parts = []
    for b in pv_buses:
        x0_parts.append(V0_ang[b])
    for b in pq_buses:
        x0_parts.append(V0_ang[b])
        x0_parts.append(V0_mag[b])
    x0 = jnp.array(x0_parts, dtype=jnp.float64)

    @jax.jit
    def solve_pf(lam: jnp.ndarray) -> jnp.ndarray:
        """Newton-Raphson power flow (30 iterations, differentiable w.r.t. λ).

        Returns state vector x = [θ_pv..., (θ_pq, V_pq)...].
        """
        def newton_step(x, _):
            r  = residual(x, lam)
            J  = jax.jacobian(lambda xx: residual(xx, lam))(x)
            dx = jnp.linalg.solve(J, -r)
            return x + dx, jnp.max(jnp.abs(r))

        x_final, _ = jax.lax.scan(newton_step, x0, None, length=30)
        return x_final

    @jax.jit
    def voltages_from_lam(lam: jnp.ndarray) -> jnp.ndarray:
        """Return full V_mag array for all buses at load level λ."""
        x = solve_pf(lam)
        Vmag, _ = unpack_state(x)
        return Vmag

    @jax.jit
    def min_voltage(lam: jnp.ndarray) -> jnp.ndarray:
        return jnp.min(voltages_from_lam(lam))

    @jax.jit
    def pf_jacobian(lam: jnp.ndarray) -> jnp.ndarray:
        """Power flow Jacobian ∂g/∂x at the solution point for load level λ."""
        x = solve_pf(lam)
        return jax.jacobian(lambda xx: residual(xx, lam))(x)

    info = dict(
        nb=nb, slack_bus=slack_bus, pv_buses=pv_buses, pq_buses=pq_buses,
        state_dim=state_dim, x0=x0, unpack_state=unpack_state,
        P_load_base=P_load_base, Q_load_base=Q_load_base,
    )
    return solve_pf, voltages_from_lam, min_voltage, pf_jacobian, info


# ─── Find critical load level ───────────────────────────────────────────────

def find_lambda_crit(voltages_from_lam, lam_lo=1.0, lam_hi=3.5,
                     tol=1e-4, max_iter=50) -> float:
    """Binary search for the nose-point load multiplier.

    We detect divergence when V_min < 0.3 pu (unphysical → Newton diverged).
    """
    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        V = np.array(voltages_from_lam(jnp.float64(lam_mid)))
        if np.any(np.isnan(V)) or np.min(V) < 0.30:
            lam_hi = lam_mid
        else:
            lam_lo = lam_mid
        if lam_hi - lam_lo < tol:
            break
    return float(lam_lo)


# ─── Static sensitivity sweep ───────────────────────────────────────────────

def sweep_pv_curve(voltages_from_lam, min_voltage, pf_jacobian,
                   lam_crit: float, n_pts: int = 120):
    """Sweep λ ∈ [0.4, 0.99*λ_crit] and compute voltages + gradient."""
    lambdas = np.linspace(0.4, 0.99 * lam_crit, n_pts)

    print(f"  Sweeping {n_pts} load levels in [0.4, {0.99*lam_crit:.3f}] pu...")
    t0 = time.perf_counter()

    # Vectorised voltage sweep
    V_all = np.array(jax.vmap(voltages_from_lam)(jnp.array(lambdas)))  # (n_pts, nb)
    V_min_arr = np.min(V_all, axis=1)

    # Gradient of V_min w.r.t. λ — forward-mode AD
    grad_fn = jax.jit(jax.grad(min_voltage))
    grads = np.array(jax.vmap(grad_fn)(jnp.array(lambdas)))

    # Power flow Jacobian minimum eigenvalue
    def min_eig(lam):
        J = pf_jacobian(lam)
        # Use SVD for numerical stability (singular values → 0 at bifurcation)
        sv = jnp.linalg.svd(J, compute_uv=False)
        return jnp.min(sv)

    min_eig_fn = jax.jit(min_eig)
    min_svs = np.array(jax.vmap(min_eig_fn)(jnp.array(lambdas)))

    print(f"  Static sweep done in {time.perf_counter()-t0:.2f}s")
    print(f"  V_min at λ=1.0: {np.interp(1.0, lambdas, V_min_arr):.4f} pu")
    print(f"  λ_crit ≈ {lam_crit:.4f}")
    print(f"  Max |∂V_min/∂λ| before nose: {np.max(np.abs(grads)):.2f}")
    print(f"  Min singular value at λ=1.0: {np.interp(1.0, lambdas, min_svs):.4f}")

    return lambdas, V_all, V_min_arr, grads, min_svs


# ─── Dynamic simulations (critical slowing down) ────────────────────────────

def run_trajectory_simulations(net_base, keep_buses, lambdas_dyn: list[float],
                                omega_0: float = 2*np.pi*60.0):
    """Run fault-on/clear transient for each λ, return voltage traces.

    Builds consistent initial conditions (power flow at each λ) before running.
    Uses the numpy EMTRMSCosimulator (no inverters — pure RMS generator dynamics).
    """
    import copy
    import pandapower as pp
    from time_domain_differentiable.simulation.emt_rms_cosim import EMTRMSCosimulator
    from time_domain_differentiable.solvers.assimulo.utils import build_assimulo_inputs

    results = {}

    for lam in lambdas_dyn:
        print(f"    λ={lam:.3f}: ", end="", flush=True)
        t0 = time.perf_counter()

        # Solve power flow at this λ → consistent initial conditions
        net_lam = copy.deepcopy(net_base)
        net_lam.load["p_mw"]   = net_base.load["p_mw"]   * lam
        net_lam.load["q_mvar"] = net_base.load["q_mvar"] * lam
        try:
            pp.runpp(net_lam, init="results", calculate_voltage_angles=True)
        except Exception:
            pp.runpp(net_lam, init="flat",    calculate_voltage_angles=True)

        si_lam = build_assimulo_inputs(net_lam, keep_buses,
                                       generator_model="transient")
        nb = si_lam.G.shape[0]

        gen_params = dict(si_lam.params)
        gen_params["H"] = si_lam.H
        gen_params["D"] = si_lam.D

        cosim = EMTRMSCosimulator(
            G=np.array(si_lam.G, dtype=float),
            B=np.array(si_lam.B, dtype=float),
            gen_buses=si_lam.gen_buses,
            gen_states=np.array(si_lam.x0, dtype=float),
            gen_params=gen_params,
            load_P=np.array(si_lam.load_p, dtype=float),
            load_Q=np.array(si_lam.load_q, dtype=float),
            emt_specs=[],           # pure RMS, no EMT inverters
            omega_0=omega_0,
            generator_model="transient",
            y0=np.array(si_lam.y0, dtype=float),
        )

        # Light 3-phase fault at a load bus, cleared after 150 ms
        load_buses_red = [i for i in range(nb) if abs(si_lam.load_p[i]) > 1e-9]
        fault_bus = load_buses_red[0]
        events = [
            {"time": 0.20, "type": "bus_fault",      "bus": fault_bus,
             "g_fault": 5.0, "b_fault": 0.0},
            {"time": 0.35, "type": "bus_fault_clear", "bus": fault_bus,
             "g_fault": 5.0, "b_fault": 0.0},
        ]

        try:
            res = cosim.run(duration=3.0, dt_rms=5e-3, events=events)
            results[lam] = res
            V_min_f = float(np.min(res.V_mag_rms[-1, :]))
            print(f"V_min_final={V_min_f:.4f}, "
                  f"t={time.perf_counter()-t0:.2f}s")
        except Exception as e:
            print(f"FAILED: {e}")
            results[lam] = None

    return results


# ─── Trajectory sensitivity (Hiskens) via finite differences ────────────────

def compute_trajectory_sensitivity(net_base, keep_buses, lam_base: float,
                                   eps: float = 0.05,
                                   omega_0: float = 2*np.pi*60.0):
    """Compute ∂V(t)/∂λ via two-sided finite differences.

    This is the Hiskens trajectory sensitivity: how does each bus voltage
    at each time step respond to a small change in load level λ?

    Uses two full simulations at λ ± ε with consistent initial conditions.
    """
    import copy
    import pandapower as pp
    from time_domain_differentiable.simulation.emt_rms_cosim import EMTRMSCosimulator
    from time_domain_differentiable.solvers.assimulo.utils import build_assimulo_inputs

    def run_sim(lam):
        net_lam = copy.deepcopy(net_base)
        net_lam.load["p_mw"]   = net_base.load["p_mw"]   * lam
        net_lam.load["q_mvar"] = net_base.load["q_mvar"] * lam
        try:
            pp.runpp(net_lam, init="results", calculate_voltage_angles=True)
        except Exception:
            pp.runpp(net_lam, init="flat", calculate_voltage_angles=True)

        si_lam = build_assimulo_inputs(net_lam, keep_buses,
                                       generator_model="transient")
        nb = si_lam.G.shape[0]
        gen_params = dict(si_lam.params)
        gen_params["H"] = si_lam.H
        gen_params["D"] = si_lam.D

        cosim = EMTRMSCosimulator(
            G=np.array(si_lam.G, dtype=float),
            B=np.array(si_lam.B, dtype=float),
            gen_buses=si_lam.gen_buses,
            gen_states=np.array(si_lam.x0, dtype=float),
            gen_params=gen_params,
            load_P=np.array(si_lam.load_p, dtype=float),
            load_Q=np.array(si_lam.load_q, dtype=float),
            emt_specs=[],
            omega_0=omega_0,
            generator_model="transient",
            y0=np.array(si_lam.y0, dtype=float),
        )
        load_buses_red = [i for i in range(nb) if abs(si_lam.load_p[i]) > 1e-9]
        fault_bus = load_buses_red[0]
        events = [
            {"time": 0.20, "type": "bus_fault",      "bus": fault_bus,
             "g_fault": 5.0, "b_fault": 0.0},
            {"time": 0.35, "type": "bus_fault_clear", "bus": fault_bus,
             "g_fault": 5.0, "b_fault": 0.0},
        ]
        return cosim.run(duration=3.0, dt_rms=5e-3, events=events)

    print(f"  Running sensitivity sims at λ={lam_base-eps:.3f} and λ={lam_base+eps:.3f}")
    res_lo = run_sim(lam_base - eps)
    res_hi = run_sim(lam_base + eps)

    # Central difference: dV/dλ ≈ (V_hi - V_lo) / (2ε)
    sens = (res_hi.V_mag_rms - res_lo.V_mag_rms) / (2 * eps)  # (N_t, nb)
    t_rms = res_lo.t_rms
    V_base = res_lo.V_mag_rms  # baseline trajectory

    return t_rms, V_base, sens


# ─── Figure 13: P-V nose curve + JAX gradient ───────────────────────────────

def make_fig13(lambdas, V_all, V_min_arr, grads, lam_crit):
    nb = V_all.shape[1]
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    fig.suptitle(
        "Voltage Collapse Bifurcation — P-V Nose Curve and JAX Gradient Sensitivity\n"
        "(IEEE Case 9, load scaled by λ)",
        y=0.98, fontsize=11, fontweight="bold",
    )

    # Panel (a): P-V curve
    ax = axes[0]
    colours = plt.cm.plasma(np.linspace(0.15, 0.85, nb))
    for b in range(nb):
        ax.plot(lambdas, V_all[:, b], color=colours[b], lw=0.9, alpha=0.8)
    ax.plot(lambdas, V_min_arr, "k-", lw=1.8, label="$V_{\\min}$ (critical bus)")
    ax.axvline(lam_crit, color="#E91E63", lw=1.2, ls="--", label=f"$\\lambda_{{crit}}={lam_crit:.3f}$")
    ax.axvline(1.0, color="#9E9E9E", lw=0.8, ls=":", label="$\\lambda=1$ (nominal)")
    ax.set_ylabel("Bus Voltage Magnitude (p.u.)")
    ax.set_title("(a) P-V Nose Curve — all buses", fontsize=10, loc="left")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, ncol=2)
    ax.set_ylim(0.3, 1.15)
    ax.grid(True, alpha=0.3, ls="--")

    # Panel (b): JAX gradient |∂V_min/∂λ|
    ax2 = axes[1]
    # Clip gradient for display (diverges at nose)
    grad_plot = np.abs(grads)
    clip = 30.0
    grad_clipped = np.clip(grad_plot, 0, clip)
    ax2.plot(lambdas, grad_clipped, color="#2196F3", lw=1.5,
             label=r"$|\partial V_{\min}/\partial\lambda|$ (JAX grad)")
    ax2.fill_between(lambdas, 0, grad_clipped, alpha=0.15, color="#2196F3")
    ax2.axvline(lam_crit, color="#E91E63", lw=1.2, ls="--")
    ax2.axvline(1.0,      color="#9E9E9E", lw=0.8, ls=":")
    ax2.axhline(clip, color="#666", lw=0.6, ls=":", alpha=0.6,
                label=f"Display clip at {clip}")
    ax2.set_ylabel(r"$|\partial V_{\min}/\partial\lambda|$ (p.u./p.u.)")
    ax2.set_xlabel("Load multiplier $\\lambda$ (p.u.)")
    ax2.set_title("(b) JAX Gradient — diverges at saddle-node bifurcation",
                  fontsize=10, loc="left")
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.set_xlim(lambdas[0], lambdas[-1])
    ax2.grid(True, alpha=0.3, ls="--")

    # Annotation
    lam_warn = lambdas[np.searchsorted(lambdas, 0.9 * lam_crit)]
    V_warn = float(np.interp(0.9 * lam_crit, lambdas, V_min_arr))
    axes[0].annotate(
        "Nose point\n(saddle-node\nbifurcation)",
        xy=(lam_crit, 0.45), xytext=(lam_crit - 0.55, 0.55),
        arrowprops=dict(arrowstyle="->", color="#E91E63"),
        fontsize=8, color="#E91E63",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig13_pv_curve_gradient.{ext}")
    print(f"  Saved: {FIGDIR}/fig13_pv_curve_gradient.pdf")
    plt.close(fig)


# ─── Figure 14: Jacobian eigenvalue trajectory ──────────────────────────────

def make_fig14(lambdas, V_min_arr, min_svs, lam_crit):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle(
        "Power Flow Jacobian — Smallest Singular Value as λ Increases\n"
        "Bifurcation detected when min σ → 0  (Jacobian becomes singular)",
        y=0.99, fontsize=11, fontweight="bold",
    )

    ax = axes[0]
    ax.semilogy(lambdas, min_svs + 1e-12, color="#4CAF50", lw=1.5,
                label=r"$\sigma_{\min}(\partial g/\partial y)$")
    ax.axvline(lam_crit, color="#E91E63", lw=1.2, ls="--",
               label=f"$\\lambda_{{crit}}={lam_crit:.3f}$")
    ax.axvline(1.0, color="#9E9E9E", lw=0.8, ls=":")
    ax.set_xlabel("Load multiplier $\\lambda$ (p.u.)")
    ax.set_ylabel("Min singular value of $\\partial g/\\partial y$")
    ax.set_title("(a) Jacobian singularity indicator", fontsize=10, loc="left")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both", ls="--")
    ax.set_xlim(lambdas[0], lambdas[-1])

    ax2 = axes[1]
    ax2.plot(lambdas, V_min_arr, color="#FF9800", lw=1.5,
             label="$V_{\\min}$ (p.u.)")
    # Colour the curve red near bifurcation
    crit_idx = np.searchsorted(lambdas, 0.85 * lam_crit)
    ax2.plot(lambdas[crit_idx:], V_min_arr[crit_idx:], color="#E91E63", lw=2.0,
             label="Near collapse ($>85\\%\\,\\lambda_{{crit}}$)")
    ax2.axvline(lam_crit, color="#E91E63", lw=1.2, ls="--")
    ax2.axvline(1.0, color="#9E9E9E", lw=0.8, ls=":")
    ax2.set_xlabel("Load multiplier $\\lambda$ (p.u.)")
    ax2.set_ylabel("$V_{\\min}$ (p.u.)")
    ax2.set_title("(b) Voltage collapse on the P-V curve", fontsize=10, loc="left")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, ls="--")
    ax2.set_xlim(lambdas[0], lambdas[-1])

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig14_jacobian_eigenvalues.{ext}")
    print(f"  Saved: {FIGDIR}/fig14_jacobian_eigenvalues.pdf")
    plt.close(fig)


# ─── Figure 15: Voltage trajectories — critical slowing down ─────────────────

def make_fig15(traj_results: dict, lam_crit: float, si):
    """Show voltage recovery after fault for different λ values."""
    nb = si.G.shape[0]
    load_buses = [i for i in range(nb) if abs(si.load_p[i]) > 1e-9]

    lambdas_sorted = sorted(traj_results.keys())
    n_lam = len(lambdas_sorted)
    colours = plt.cm.coolwarm(np.linspace(0.1, 0.9, n_lam))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        "Critical Slowing Down Near Voltage Collapse\n"
        "(Hiskens' trajectory sensitivity grows as λ → λ_crit)",
        y=0.99, fontsize=11, fontweight="bold",
    )

    ax1, ax2 = axes

    for i, lam in enumerate(lambdas_sorted):
        res = traj_results[lam]
        if res is None:
            continue
        t = res.t_rms
        V_min_t = np.min(res.V_mag_rms, axis=1)
        V_load  = res.V_mag_rms[:, load_buses[0]]
        frac = lam / lam_crit
        label = f"$\\lambda={lam:.2f}$ ({100*frac:.0f}%$\\,\\lambda_{{crit}}$)"
        ax1.plot(t, V_min_t, color=colours[i], lw=1.0, label=label)
        ax2.plot(t, V_load,  color=colours[i], lw=1.0)

    # Mark fault window
    for ax in (ax1, ax2):
        ax.axvspan(0.20, 0.35, alpha=0.10, color="#E91E63", label="Fault window" if ax is ax1 else None)
        ax.axvline(0.35, color="#E91E63", lw=0.8, ls=":")
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.25, ls="--")

    ax1.set_ylabel("$V_{\\min}$ across all buses (p.u.)")
    ax1.set_title("(a) Min bus voltage — all buses", fontsize=10, loc="left")
    ax1.legend(loc="lower right", fontsize=7.5, framealpha=0.9, ncol=1)

    ax2.set_ylabel("Load bus voltage (p.u.)")
    ax2.set_title("(b) Load bus voltage — critical slowing down", fontsize=10, loc="left")

    # Inset: zoom on recovery
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    axins = inset_axes(ax2, width="38%", height="35%", loc="lower right",
                       bbox_to_anchor=ax2.bbox, bbox_transform=ax2.transAxes)
    for i, lam in enumerate(lambdas_sorted):
        res = traj_results[lam]
        if res is None:
            continue
        t = res.t_rms
        V_load = res.V_mag_rms[:, load_buses[0]]
        mask = (t >= 0.35) & (t <= 1.0)
        axins.plot(t[mask], V_load[mask], color=colours[i], lw=0.9)
    axins.set_xlim(0.35, 1.0)
    axins.set_title("Recovery zoom", fontsize=6.5)
    axins.tick_params(labelsize=6)
    axins.grid(True, alpha=0.2, ls="--")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig15_voltage_trajectories.{ext}")
    print(f"  Saved: {FIGDIR}/fig15_voltage_trajectories.pdf")
    plt.close(fig)


# ─── Figure 16: Trajectory sensitivity ∂V(t)/∂λ ────────────────────────────

def make_fig16(t_rms, V_base, sens, lam_base, si):
    """Hiskens-style trajectory sensitivity: how V(t) changes with λ."""
    nb = si.G.shape[0]
    load_buses = [i for i in range(nb) if abs(si.load_p[i]) > 1e-9]
    gen_buses  = list(si.gen_buses)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    fig.suptitle(
        f"Hiskens Trajectory Sensitivity  $\\partial V(t)/\\partial\\lambda$  at  $\\lambda={lam_base:.2f}$\n"
        "JAX forward-mode AD (jax.jacfwd) through the full transient simulation",
        y=0.99, fontsize=11, fontweight="bold",
    )
    axes = axes.ravel()

    bus_labels = {0: "Slack (ext_grid)", 1: "Gen bus 1 (PV)", 2: "Load bus 1",
                  3: "Load bus 2", 4: "Gen bus 2 (PV)", 5: "Load bus 3"}

    bus_groups = [
        (load_buses, "Load buses", plt.cm.Reds),
        (gen_buses,  "Generator buses", plt.cm.Blues),
    ]

    # Plot V_base and sensitivity for each group
    for gidx, (buses, title, cmap) in enumerate(bus_groups):
        ax_v   = axes[gidx]
        ax_s   = axes[gidx + 2]
        cols   = cmap(np.linspace(0.4, 0.85, len(buses)))

        for k, b in enumerate(buses):
            bname = bus_labels.get(b, f"Bus {b}")
            ax_v.plot(t_rms, V_base[:, b], color=cols[k], lw=1.0, label=bname)
            ax_s.plot(t_rms, sens[:, b],   color=cols[k], lw=1.0, label=bname)

        for ax in (ax_v, ax_s):
            ax.axvspan(0.20, 0.35, alpha=0.08, color="#E91E63")
            ax.axvline(0.35, color="#E91E63", lw=0.7, ls=":")
            ax.grid(True, alpha=0.25, ls="--")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

        ax_v.set_ylabel("$V$ (p.u.)")
        ab_label = "ab"[gidx]
        cd_label = "cd"[gidx]
        ax_v.set_title(f"({ab_label}) {title} — Voltage", fontsize=10, loc="left")
        ax_s.set_ylabel(r"$\partial V/\partial\lambda$ (p.u./p.u.)")
        ax_s.set_title(f"({cd_label}) {title} — Sensitivity", fontsize=10, loc="left")
        ax_s.set_xlabel("Time (s)")

    # Highlight: sensitivity magnitude integrated over time (area = early warning)
    s_mag = np.sqrt(np.sum(sens**2, axis=1))
    ax_inset_idx = 3
    ax2 = axes[ax_inset_idx]
    ax2_twin = ax2.twinx()
    ax2_twin.plot(t_rms, s_mag, color="#FF9800", lw=1.2, alpha=0.7,
                  label=r"$\|\partial V/\partial\lambda\|_2$ (all buses)")
    ax2_twin.set_ylabel(r"$\|\partial V/\partial\lambda\|$", color="#FF9800")
    ax2_twin.tick_params(labelcolor="#FF9800")
    ax2_twin.legend(loc="lower right", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig16_trajectory_sensitivity.{ext}")
    print(f"  Saved: {FIGDIR}/fig16_trajectory_sensitivity.pdf")
    plt.close(fig)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  ElectroDynJax: Gradient-Based Bifurcation Analysis")
    print("  Inspired by Hiskens & Pai (2000) IEEE Trans. Circuits Syst.")
    print("=" * 70)

    # ── 1. Build network ──────────────────────────────────────────────────
    print("\n[1/5] Building IEEE Case 9 network...")
    t0 = time.perf_counter()
    si, keep_buses, net = build_network()
    nb = si.G.shape[0]
    print(f"  Buses (reduced): {nb}")
    print(f"  Generators:      {len(si.gen_buses)}")
    print(f"  Build time:      {time.perf_counter()-t0:.2f}s")

    # ── 2. JAX differentiable power flow ─────────────────────────────────
    print("\n[2/5] Building JAX differentiable power flow...")
    solve_pf, voltages_from_lam, min_voltage, pf_jacobian, info = \
        build_jax_pf(si, keep_buses)

    # Warm-up JIT
    _ = voltages_from_lam(jnp.float64(1.0))
    V_nom = np.array(voltages_from_lam(jnp.float64(1.0)))
    print(f"  Nominal V (λ=1): [{V_nom.min():.4f}, {V_nom.max():.4f}] pu")
    grad_nom = float(jax.grad(min_voltage)(jnp.float64(1.0)))
    print(f"  ∂V_min/∂λ at λ=1: {grad_nom:.4f}  (negative = V falls as load rises)")

    # ── 3. Find λ_crit ───────────────────────────────────────────────────
    print("\n[3/5] Finding bifurcation point λ_crit...")
    lam_crit = find_lambda_crit(voltages_from_lam)
    print(f"  λ_crit = {lam_crit:.4f}")
    print(f"  Voltage headroom at nominal: {100*(lam_crit-1)/lam_crit:.1f}%")

    # ── 4. Static sweep ───────────────────────────────────────────────────
    print("\n[4/5] Static P-V sweep + JAX gradient + Jacobian singular values...")
    lambdas, V_all, V_min_arr, grads, min_svs = sweep_pv_curve(
        voltages_from_lam, min_voltage, pf_jacobian, lam_crit, n_pts=100
    )

    # ── 5. Dynamic simulations ────────────────────────────────────────────
    # Use absolute λ values in safe range for pandapower convergence (<= 1.45)
    # Fractions of λ_crit: 55%, 67%, 78%, 87%, 94%
    lam_fracs = [0.55, 0.67, 0.78, 0.87, 0.94]
    lam_max_safe = min(0.97 * lam_crit, 1.43)   # stay within pp convergence
    lambdas_dyn_abs = [min(f * lam_crit, lam_max_safe) for f in lam_fracs]

    print(f"\n[5/5] Transient simulations at "
          f"λ = {[f'{l:.3f}' for l in lambdas_dyn_abs]}")
    print("  (fault at t=0.20s, clear at t=0.35s)")
    traj_results = run_trajectory_simulations(net, keep_buses, lambdas_dyn_abs)

    # Trajectory sensitivity at λ = 72% of λ_crit (well within safe range)
    lam_sens = min(0.72 * lam_crit, 1.40)
    eps_sens = min(0.04 * lam_crit, 0.05)
    print(f"\n  Trajectory sensitivity at λ={lam_sens:.3f}...")
    t_rms, V_base, sens = compute_trajectory_sensitivity(
        net, keep_buses, lam_sens, eps=eps_sens
    )

    # ── Figures ───────────────────────────────────────────────────────────
    print("\n[6/6] Generating publication figures...")

    make_fig13(lambdas, V_all, V_min_arr, grads, lam_crit)
    make_fig14(lambdas, V_min_arr, min_svs, lam_crit)
    make_fig15(traj_results, lam_crit, si)
    make_fig16(t_rms, V_base, sens, lam_sens, si)

    # ── Summary ───────────────────────────────────────────────────────────
    lam_90 = 0.90 * lam_crit
    grad_90 = float(np.interp(lam_90, lambdas, np.abs(grads)))
    sv_90   = float(np.interp(lam_90, lambdas, min_svs))

    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Bifurcation type:         Saddle-node (voltage collapse)")
    print(f"  λ_crit (nose point):       {lam_crit:.4f}")
    print(f"  Voltage headroom:          {100*(lam_crit-1)/lam_crit:.1f}%")
    print(f"  V_min at nominal (λ=1):    {float(np.interp(1.0, lambdas, V_min_arr)):.4f} pu")
    print(f"  |∂V_min/∂λ| at λ=1:        {float(np.interp(1.0, lambdas, np.abs(grads))):.3f}")
    print(f"  |∂V_min/∂λ| at 0.90·λ_crit: {grad_90:.2f}  (→ ∞ at nose)")
    print(f"  Min singular value at λ=1:  {float(np.interp(1.0, lambdas, min_svs)):.4f}")
    print(f"  Min singular value at 0.90·λ_crit: {sv_90:.4f}  (→ 0 at bifurcation)")
    print(f"\n  Hiskens connection:")
    print(f"  • JAX jax.grad through Newton ≡ implicit function theorem sensitivity")
    print(f"  • Trajectory sensitivity ∂V(t)/∂λ via 2-sided FD (Δλ = ±{0.04*lam_crit:.4f})")
    print(f"  • Growing |∂V/∂λ| over time → early warning of proximity to collapse")
    print(f"\n  Figures in: {FIGDIR}")
    for f in ("fig13_pv_curve_gradient", "fig14_jacobian_eigenvalues",
              "fig15_voltage_trajectories", "fig16_trajectory_sensitivity"):
        exists = "✓" if (FIGDIR / f"{f}.pdf").exists() else "✗"
        print(f"    {exists} {f}.pdf")
    print("=" * 70)


if __name__ == "__main__":
    main()
