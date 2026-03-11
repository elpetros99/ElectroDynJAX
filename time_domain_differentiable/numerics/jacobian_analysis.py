"""Jacobian-based automatic timestep and subcycle analysis.

Computes eigenvalues of the linearised system (generator dynamics + network
coupling) to determine:
  1. Optimal macro timestep dt for the chosen integration scheme.
  2. Per-component subcycle counts based on component-level Jacobian stiffness.

The full coupled DAE for the classic synchronous generator model is:

  ddelta_i/dt = omega_i
  domega_i/dt = (omega_B / (2 H_i)) * (Pm_i - Pe_i - D_i * omega_i)

where Pe_i depends on delta_i and the network voltages (V, theta) via the
admittance matrix.  The network voltages are algebraic variables satisfying
the current-balance equations I_network = I_components.

By linearising around the operating point and eliminating the algebraic
variables (assuming instantaneous voltage response), we obtain a reduced
system Jacobian whose eigenvalues govern the timestep constraints.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── Stability region radii for common explicit RK methods ──────────────

# For a method with stability region S, the condition is |lambda * dt| in S.
# We use conservative radii along the imaginary axis (oscillatory modes)
# and real axis (damped modes) to ensure stability.

_RK_STABILITY = {
    "rk4": {"real": 2.78, "imag": 2.83, "general": 2.78},
    "euler": {"real": 2.0, "imag": 0.0, "general": 1.0},  # Euler unstable for imaginary
    "rk2": {"real": 2.0, "imag": 2.0, "general": 2.0},
    "diffrax": {"real": 10.0, "imag": 10.0, "general": 10.0},  # implicit, large region
}


def compute_generator_jacobian(
    gen_params: List[Dict[str, float]],
    gen_states: np.ndarray,
    V: np.ndarray,
    theta: np.ndarray,
    Y_red: np.ndarray,
    gen_bus_indices: np.ndarray,
    model: str = "classic",
) -> np.ndarray:
    """Compute the linearised system Jacobian for all generators.

    For n_gen generators with the classic model (2 active states each: delta, omega),
    returns a (2*n_gen, 2*n_gen) Jacobian matrix.

    For the transient model (4 active states: delta, omega, E_d, E_q),
    returns a (4*n_gen, 4*n_gen) Jacobian matrix.

    Parameters
    ----------
    gen_params : list of dict
        Generator parameters for each machine (H, D, X_d_dash, X_q_dash, etc.)
    gen_states : (n_gen, n_states) array
        Current generator states [delta, omega, E_d, E_q, Pm, ...]
    V : (n_bus,) array
        Bus voltage magnitudes (at Kron-reduced buses)
    theta : (n_bus,) array
        Bus voltage angles
    Y_red : (n_bus, n_bus) complex array
        Kron-reduced admittance matrix
    gen_bus_indices : (n_gen,) int array
        Index of each generator's bus in the reduced bus list
    model : str
        "classic" or "transient"
    """
    n_gen = len(gen_params)

    if model == "classic":
        n_active = 2  # delta, omega
    else:
        n_active = 4  # delta, omega, E_d, E_q

    n = n_active * n_gen
    J = np.zeros((n, n), dtype=np.float64)

    for i in range(n_gen):
        p = gen_params[i]
        H = p.get("H", 5.0)
        D = p.get("D", 1.0)
        omega_B = 2.0 * np.pi * p.get("f_base", 50.0)

        X_d_dash = p.get("X_d_dash", 0.3)
        X_q_dash = p.get("X_q_dash", 0.3)
        Rs = p.get("Rs", 0.0)
        Xqd_diff = X_q_dash - X_d_dash

        # Current state
        delta_i = gen_states[i, 0]
        omega_i = gen_states[i, 1]
        E_d = gen_states[i, 2]
        E_q = gen_states[i, 3]
        bus_i = gen_bus_indices[i]
        Vi = V[bus_i]
        thi = theta[bus_i]

        # Inverse impedance matrix
        Z = np.array([[Rs, -X_q_dash], [X_d_dash, Rs]])
        Zinv = np.linalg.inv(Z)

        # Current computation
        v1 = E_d - Vi * np.sin(delta_i - thi)
        v2 = E_q - Vi * np.cos(delta_i - thi)
        I_d = Zinv[0, 0] * v1 + Zinv[0, 1] * v2
        I_q = Zinv[1, 0] * v1 + Zinv[1, 1] * v2

        # ∂Pe/∂delta_i (direct coupling through generator's own bus)
        # v1 = E_d - V*sin(delta - theta) → ∂v1/∂delta = -V*cos(delta - theta)
        # v2 = E_q - V*cos(delta - theta) → ∂v2/∂delta = V*sin(delta - theta)
        dv1_ddelta = -Vi * np.cos(delta_i - thi)
        dv2_ddelta = Vi * np.sin(delta_i - thi)

        dId_ddelta = Zinv[0, 0] * dv1_ddelta + Zinv[0, 1] * dv2_ddelta
        dIq_ddelta = Zinv[1, 0] * dv1_ddelta + Zinv[1, 1] * dv2_ddelta

        # Pe = E_d*I_d + E_q*I_q + Xqd_diff*I_d*I_q
        dPe_ddelta = (
            E_d * dId_ddelta + E_q * dIq_ddelta
            + Xqd_diff * (dId_ddelta * I_q + I_d * dIq_ddelta)
        )

        # Row indices
        r_delta = n_active * i
        r_omega = n_active * i + 1

        # ddelta/dt = omega
        # ∂(ddelta/dt)/∂omega_i = 1
        J[r_delta, r_omega] = 1.0

        # domega/dt = (omega_B/(2H)) * (Pm - Pe - D*omega)
        # ∂(domega/dt)/∂delta_i = -(omega_B/(2H)) * ∂Pe/∂delta_i
        coeff = omega_B / (2.0 * H)
        J[r_omega, r_delta] = -coeff * dPe_ddelta

        # ∂(domega/dt)/∂omega_i = -(omega_B/(2H)) * D
        J[r_omega, r_omega] = -coeff * D

        if model == "transient" and n_active >= 4:
            r_Ed = n_active * i + 2
            r_Eq = n_active * i + 3

            # Transient flux dynamics:
            # dE_d/dt = (-E_d + (X_q - X_q_dash)*I_q) / T_q0_dash
            # dE_q/dt = (-E_q - (X_d - X_d_dash)*I_d + E_fd) / T_d0_dash
            X_d = p.get("X_d", p.get("Xd", 1.0))
            X_q = p.get("X_q", p.get("Xq", 0.6))
            T_d0_dash = p.get("T_d0_dash", p.get("Tdp", 6.0))
            T_q0_dash = p.get("T_q0_dash", p.get("Tqp", 0.5))

            # dE_d/dt depends on E_d and I_q
            # ∂I_q/∂delta from above = dIq_ddelta
            J[r_Ed, r_Ed] = -1.0 / T_q0_dash
            J[r_Ed, r_delta] = (X_q - X_q_dash) * dIq_ddelta / T_q0_dash

            # ∂I_q/∂E_d: I_q = Zinv[1,0]*v1 + Zinv[1,1]*v2, v1 includes E_d
            dIq_dEd = Zinv[1, 0]  # ∂v1/∂E_d = 1
            J[r_Ed, r_Ed] += (X_q - X_q_dash) * dIq_dEd / T_q0_dash

            # dE_q/dt depends on E_q and I_d
            J[r_Eq, r_Eq] = -1.0 / T_d0_dash
            J[r_Eq, r_delta] = -(X_d - X_d_dash) * dId_ddelta / T_d0_dash

            # ∂I_d/∂E_q: I_d = Zinv[0,0]*v1 + Zinv[0,1]*v2, v2 includes E_q
            dId_dEq = Zinv[0, 1]  # ∂v2/∂E_q = 1
            J[r_Eq, r_Eq] += -(X_d - X_d_dash) * dId_dEq / T_d0_dash

            # Cross-coupling: Pe also depends on E_d, E_q → affects domega
            # ∂Pe/∂E_d = I_d + E_d * (∂I_d/∂E_d) + E_q * (∂I_q/∂E_d) + ...
            dId_dEd = Zinv[0, 0]
            dPe_dEd = (
                I_d + E_d * dId_dEd + E_q * dIq_dEd
                + Xqd_diff * (dId_dEd * I_q + I_d * dIq_dEd)
            )
            dIq_dEq = Zinv[1, 1]
            dId_dEq2 = Zinv[0, 1]
            dPe_dEq = (
                I_q + E_d * dId_dEq2 + E_q * dIq_dEq
                + Xqd_diff * (dId_dEq2 * I_q + I_d * dIq_dEq)
            )
            J[r_omega, r_Ed] = -coeff * dPe_dEd
            J[r_omega, r_Eq] = -coeff * dPe_dEq

        # Inter-generator coupling through the network
        # When delta_j changes, it affects current injection at bus_j,
        # which through Y_red affects voltage at bus_i, which affects Pe_i.
        # This coupling is captured via the admittance matrix.
        for j in range(n_gen):
            if j == i:
                continue
            bus_j = gen_bus_indices[j]
            delta_j = gen_states[j, 0]

            # Sensitivity of Vi to current injection change at bus_j
            # ΔV_i ≈ Z_ij * ΔI_j where Z = Y_red^{-1}
            # This is a second-order effect; for first-order we use the
            # network admittance directly
            Y_ij = Y_red[bus_i, bus_j]
            if abs(Y_ij) < 1e-15:
                continue

            # Approximate coupling: ∂Pe_i/∂delta_j through network
            # The synchronizing power coefficient: P_ij = |E_i||E_j|*|Y_ij|*cos(delta_i - delta_j - alpha_ij)
            # ∂P_ij/∂delta_j = |E_i||E_j|*|Y_ij|*sin(delta_i - delta_j - alpha_ij)
            E_i_mag = np.sqrt(E_d**2 + E_q**2)
            E_j_d, E_j_q = gen_states[j, 2], gen_states[j, 3]
            E_j_mag = np.sqrt(E_j_d**2 + E_j_q**2)
            alpha_ij = np.angle(Y_ij)

            sync_coeff = E_i_mag * E_j_mag * abs(Y_ij) * np.sin(
                delta_i - delta_j - alpha_ij
            )

            c_j_delta = n_active * j
            J[r_omega, c_j_delta] = -coeff * sync_coeff

    return J


def compute_component_jacobian(
    params: Dict[str, float],
    state: np.ndarray,
    V: float,
    theta: float,
    model: str = "classic",
) -> np.ndarray:
    """Compute the local Jacobian for a single generator component.

    Returns the (n_active, n_active) Jacobian of the ODE right-hand side
    with respect to the component's own states.

    Parameters
    ----------
    params : dict
        Generator parameters
    state : (n_states,) array
        Current state [delta, omega, E_d, E_q, Pm, ...]
    V, theta : float
        Bus voltage magnitude and angle
    model : str
        "classic" or "transient"
    """
    H = params.get("H", 5.0)
    D = params.get("D", 1.0)
    omega_B = 2.0 * np.pi * params.get("f_base", 50.0)
    X_d_dash = params.get("X_d_dash", 0.3)
    X_q_dash = params.get("X_q_dash", 0.3)
    Rs = params.get("Rs", 0.0)
    Xqd_diff = X_q_dash - X_d_dash

    delta = state[0]
    E_d = state[2]
    E_q = state[3]

    Z = np.array([[Rs, -X_q_dash], [X_d_dash, Rs]])
    Zinv = np.linalg.inv(Z)

    v1 = E_d - V * np.sin(delta - theta)
    v2 = E_q - V * np.cos(delta - theta)
    I_d = Zinv[0, 0] * v1 + Zinv[0, 1] * v2
    I_q = Zinv[1, 0] * v1 + Zinv[1, 1] * v2

    dv1_dd = -V * np.cos(delta - theta)
    dv2_dd = V * np.sin(delta - theta)
    dId_dd = Zinv[0, 0] * dv1_dd + Zinv[0, 1] * dv2_dd
    dIq_dd = Zinv[1, 0] * dv1_dd + Zinv[1, 1] * dv2_dd

    dPe_dd = (
        E_d * dId_dd + E_q * dIq_dd
        + Xqd_diff * (dId_dd * I_q + I_d * dIq_dd)
    )

    coeff = omega_B / (2.0 * H)

    if model == "classic":
        # 2x2: [delta, omega]
        J = np.zeros((2, 2))
        J[0, 1] = 1.0           # ddelta/domega = 1
        J[1, 0] = -coeff * dPe_dd  # domega/ddelta
        J[1, 1] = -coeff * D       # domega/domega
        return J
    else:
        # 4x4: [delta, omega, E_d, E_q]
        X_d = params.get("X_d", params.get("Xd", 1.0))
        X_q = params.get("X_q", params.get("Xq", 0.6))
        T_d0 = params.get("T_d0_dash", params.get("Tdp", 6.0))
        T_q0 = params.get("T_q0_dash", params.get("Tqp", 0.5))

        J = np.zeros((4, 4))
        J[0, 1] = 1.0
        J[1, 0] = -coeff * dPe_dd
        J[1, 1] = -coeff * D

        # E_d dynamics
        dIq_dEd = Zinv[1, 0]
        J[2, 2] = -1.0 / T_q0 + (X_q - X_q_dash) * dIq_dEd / T_q0
        J[2, 0] = (X_q - X_q_dash) * dIq_dd / T_q0

        # E_q dynamics
        dId_dEq = Zinv[0, 1]
        J[3, 3] = -1.0 / T_d0 - (X_d - X_d_dash) * dId_dEq / T_d0
        J[3, 0] = -(X_d - X_d_dash) * dId_dd / T_d0

        # Cross-coupling domega ← E_d, E_q
        dId_dEd = Zinv[0, 0]
        dIq_dEq = Zinv[1, 1]
        dPe_dEd = I_d + E_d * dId_dEd + E_q * dIq_dEd + Xqd_diff * (dId_dEd * I_q + I_d * dIq_dEd)
        dPe_dEq = I_q + E_d * dId_dEq + E_q * dIq_dEq + Xqd_diff * (dId_dEq * I_q + I_d * dIq_dEq)
        J[1, 2] = -coeff * dPe_dEd
        J[1, 3] = -coeff * dPe_dEq

        return J


def eigenvalue_analysis(J: np.ndarray) -> Dict:
    """Analyse eigenvalues of a system Jacobian.

    Returns
    -------
    dict with keys:
        eigenvalues : complex array
        real_parts : float array (damping)
        imag_parts : float array (oscillation frequencies)
        magnitudes : float array (|lambda|)
        damping_ratios : float array (-Re/|lambda|)
        frequencies_hz : float array (Im/(2*pi))
        spectral_radius : float (max |lambda|)
        stiffness_ratio : float (max|lambda|/min|lambda| for nonzero)
        dominant_mode_hz : float (frequency of least-damped oscillatory mode)
    """
    eigenvalues = np.linalg.eig(J)[0]

    real_parts = np.real(eigenvalues)
    imag_parts = np.imag(eigenvalues)
    magnitudes = np.abs(eigenvalues)

    # Damping ratio: zeta = -Re(lambda) / |lambda|
    damping_ratios = np.where(
        magnitudes > 1e-15,
        -real_parts / magnitudes,
        0.0,
    )

    frequencies_hz = np.abs(imag_parts) / (2.0 * np.pi)

    spectral_radius = float(np.max(magnitudes)) if len(magnitudes) > 0 else 0.0

    # Stiffness ratio
    nonzero = magnitudes[magnitudes > 1e-12]
    if len(nonzero) >= 2:
        stiffness_ratio = float(np.max(nonzero) / np.min(nonzero))
    else:
        stiffness_ratio = 1.0

    # Dominant oscillatory mode (least damped with significant frequency)
    osc_mask = np.abs(imag_parts) > 1e-6
    if np.any(osc_mask):
        osc_damping = damping_ratios[osc_mask]
        osc_freqs = frequencies_hz[osc_mask]
        least_damped_idx = np.argmin(osc_damping)
        dominant_mode_hz = float(osc_freqs[least_damped_idx])
    else:
        dominant_mode_hz = 0.0

    return {
        "eigenvalues": eigenvalues,
        "real_parts": real_parts,
        "imag_parts": imag_parts,
        "magnitudes": magnitudes,
        "damping_ratios": damping_ratios,
        "frequencies_hz": frequencies_hz,
        "spectral_radius": spectral_radius,
        "stiffness_ratio": stiffness_ratio,
        "dominant_mode_hz": dominant_mode_hz,
    }


def optimal_dt_from_eigenvalues(
    eig_info: Dict,
    integrator: str = "rk4",
    safety_factor: float = 0.8,
) -> Dict:
    """Determine optimal macro timestep from eigenvalue analysis.

    The CFL-like condition for explicit Runge-Kutta is:
        |lambda_max| * dt < stability_radius

    Parameters
    ----------
    eig_info : dict
        Output of eigenvalue_analysis()
    integrator : str
        Integration method ("rk4", "euler", "rk2", "diffrax")
    safety_factor : float
        Multiply the critical dt by this factor (< 1 for safety margin)

    Returns
    -------
    dict with keys:
        dt_critical : float  (absolute max dt for stability)
        dt_recommended : float  (with safety factor)
        num_points_10s : int  (recommended num_points for 10s simulation)
        num_points_2s : int   (recommended num_points for 2s simulation)
        limiting_eigenvalue : complex
        limiting_frequency_hz : float
    """
    stab = _RK_STABILITY.get(integrator, _RK_STABILITY["rk4"])
    eigenvalues = eig_info["eigenvalues"]

    if len(eigenvalues) == 0:
        return {
            "dt_critical": 1.0,
            "dt_recommended": 0.025,
            "num_points_10s": 401,
            "num_points_2s": 81,
            "limiting_eigenvalue": 0.0,
            "limiting_frequency_hz": 0.0,
        }

    # For each eigenvalue, compute the critical dt
    # The stability boundary depends on the eigenvalue's angle in the complex plane
    dt_limits = []
    for lam in eigenvalues:
        mag = abs(lam)
        if mag < 1e-15:
            continue

        re = lam.real
        im = lam.imag

        # Use the appropriate stability radius based on eigenvalue character
        if abs(im) < 1e-10 * abs(re):
            # Purely real (damped mode)
            radius = stab["real"]
        elif abs(re) < 1e-10 * abs(im):
            # Purely imaginary (oscillatory mode)
            radius = stab["imag"]
        else:
            # Mixed mode - use conservative general radius
            radius = stab["general"]

        dt_crit = radius / mag
        dt_limits.append((dt_crit, lam))

    if not dt_limits:
        return {
            "dt_critical": 1.0,
            "dt_recommended": 0.025,
            "num_points_10s": 401,
            "num_points_2s": 81,
            "limiting_eigenvalue": 0.0,
            "limiting_frequency_hz": 0.0,
        }

    # The most restrictive eigenvalue determines the timestep
    dt_limits.sort(key=lambda x: x[0])
    dt_critical, limiting_eig = dt_limits[0]
    dt_recommended = dt_critical * safety_factor

    # Also enforce accuracy constraint: at least 8 points per oscillation period
    # of the dominant mode
    dominant_hz = eig_info["dominant_mode_hz"]
    if dominant_hz > 0:
        dt_accuracy = 1.0 / (8.0 * dominant_hz)
        dt_recommended = min(dt_recommended, dt_accuracy)

    def _num_points(duration):
        return max(int(math.ceil(duration / dt_recommended)) + 1, 10)

    return {
        "dt_critical": float(dt_critical),
        "dt_recommended": float(dt_recommended),
        "num_points_10s": _num_points(10.0),
        "num_points_2s": _num_points(2.0),
        "limiting_eigenvalue": complex(limiting_eig),
        "limiting_frequency_hz": float(abs(limiting_eig.imag) / (2.0 * np.pi)),
    }


def optimal_subcycles_from_jacobian(
    component_J: np.ndarray,
    dt_macro: float,
    integrator: str = "rk4",
    safety_factor: float = 0.8,
) -> Dict:
    """Determine optimal subcycle count for a single component.

    Parameters
    ----------
    component_J : (n, n) array
        Component-level Jacobian (from compute_component_jacobian)
    dt_macro : float
        Macro timestep
    integrator : str
        Integration scheme
    safety_factor : float
        Safety margin

    Returns
    -------
    dict with keys:
        subcycles : int
        spectral_radius : float
        stiffness_ratio : float
        dt_component : float  (effective dt per subcycle)
    """
    eig_info = eigenvalue_analysis(component_J)
    spectral_radius = eig_info["spectral_radius"]
    stiffness_ratio = eig_info["stiffness_ratio"]

    stab = _RK_STABILITY.get(integrator, _RK_STABILITY["rk4"])
    radius = stab["general"]

    if spectral_radius < 1e-15:
        return {
            "subcycles": 1,
            "spectral_radius": 0.0,
            "stiffness_ratio": 1.0,
            "dt_component": dt_macro,
        }

    # Required: spectral_radius * dt_sub < radius * safety_factor
    # dt_sub = dt_macro / subcycles
    # → subcycles > spectral_radius * dt_macro / (radius * safety_factor)
    subcycles_raw = spectral_radius * dt_macro / (radius * safety_factor)
    subcycles = max(1, int(math.ceil(subcycles_raw)))

    # Also ensure accuracy: 8 points per period of fastest oscillation
    dominant_hz = eig_info["dominant_mode_hz"]
    if dominant_hz > 0:
        period = 1.0 / dominant_hz
        subcycles_accuracy = max(1, int(math.ceil(dt_macro / (period / 8.0))))
        subcycles = max(subcycles, subcycles_accuracy)

    # Clamp
    subcycles = min(subcycles, 64)

    return {
        "subcycles": subcycles,
        "spectral_radius": spectral_radius,
        "stiffness_ratio": stiffness_ratio,
        "dt_component": dt_macro / subcycles,
    }


def analyse_system(
    gen_params: List[Dict[str, float]],
    gen_states: np.ndarray,
    V: np.ndarray,
    theta: np.ndarray,
    Y_red: np.ndarray,
    gen_bus_indices: np.ndarray,
    model: str = "classic",
    integrator: str = "rk4",
    duration: float = 10.0,
    safety_factor: float = 0.8,
    verbose: bool = True,
) -> Dict:
    """Full system analysis: compute Jacobians, eigenvalues, and recommendations.

    This is the main entry point for automatic timestep selection.

    Returns
    -------
    dict with keys:
        system_jacobian : array
        system_eigenvalues : dict (from eigenvalue_analysis)
        dt_recommendation : dict (from optimal_dt_from_eigenvalues)
        component_subcycles : list of dict (one per generator)
        recommended_dt : float
        recommended_num_points : int  (for the given duration)
        recommended_component_steps : int  (max across all components)
    """
    n_gen = len(gen_params)

    # Full system Jacobian
    J_sys = compute_generator_jacobian(
        gen_params, gen_states, V, theta, Y_red, gen_bus_indices, model=model,
    )
    eig_sys = eigenvalue_analysis(J_sys)
    dt_rec = optimal_dt_from_eigenvalues(eig_sys, integrator=integrator, safety_factor=safety_factor)

    # Per-component Jacobians
    component_results = []
    dt_macro = dt_rec["dt_recommended"]
    for i in range(n_gen):
        bus_i = gen_bus_indices[i]
        J_comp = compute_component_jacobian(
            gen_params[i], gen_states[i], V[bus_i], theta[bus_i], model=model,
        )
        sub_info = optimal_subcycles_from_jacobian(
            J_comp, dt_macro, integrator=integrator, safety_factor=safety_factor,
        )
        sub_info["generator_index"] = i
        sub_info["bus_index"] = int(bus_i)
        component_results.append(sub_info)

    recommended_steps = max(r["subcycles"] for r in component_results) if component_results else 2
    recommended_num_points = max(int(math.ceil(duration / dt_macro)) + 1, 10)

    if verbose:
        print(f"\n{'='*72}")
        print(f"  JACOBIAN-BASED TIMESTEP ANALYSIS")
        print(f"{'='*72}")
        print(f"  Model: {model}, Integrator: {integrator}")
        print(f"  Number of generators: {n_gen}")
        print(f"  Safety factor: {safety_factor}")
        print()

        print(f"  --- System Eigenvalues ---")
        print(f"  Spectral radius:  {eig_sys['spectral_radius']:.4f}")
        print(f"  Stiffness ratio:  {eig_sys['stiffness_ratio']:.2f}")
        print(f"  Dominant mode:    {eig_sys['dominant_mode_hz']:.4f} Hz")
        print()

        # Print eigenvalue table
        eigs = eig_sys["eigenvalues"]
        print(f"  {'#':>3} {'Real':>12} {'Imag':>12} {'|λ|':>10} {'ζ':>8} {'f (Hz)':>10}")
        print(f"  {'---':>3} {'----':>12} {'----':>12} {'---':>10} {'---':>8} {'------':>10}")
        for k, lam in enumerate(eigs):
            mag = abs(lam)
            zeta = -lam.real / mag if mag > 1e-15 else 0.0
            f_hz = abs(lam.imag) / (2.0 * np.pi)
            print(f"  {k:3d} {lam.real:12.4f} {lam.imag:12.4f} {mag:10.4f} {zeta:8.4f} {f_hz:10.4f}")
        print()

        print(f"  --- Timestep Recommendation ---")
        print(f"  Critical dt:     {dt_rec['dt_critical']*1000:.2f} ms")
        print(f"  Recommended dt:  {dt_rec['dt_recommended']*1000:.2f} ms")
        print(f"  Limiting eigenvalue: {dt_rec['limiting_eigenvalue']:.4f}")
        print(f"  Limiting freq:   {dt_rec['limiting_frequency_hz']:.4f} Hz")
        print(f"  For {duration}s: num_points = {recommended_num_points}")
        print()

        print(f"  --- Per-Component Subcycles (at dt={dt_macro*1000:.2f}ms) ---")
        print(f"  {'Gen':>4} {'Bus':>4} {'ρ(J)':>10} {'κ':>8} {'Subcycles':>10} {'dt_sub (ms)':>12}")
        print(f"  {'---':>4} {'---':>4} {'----':>10} {'---':>8} {'---------':>10} {'--------':>12}")
        for cr in component_results:
            print(f"  {cr['generator_index']:4d} {cr['bus_index']:4d} "
                  f"{cr['spectral_radius']:10.4f} {cr['stiffness_ratio']:8.2f} "
                  f"{cr['subcycles']:10d} {cr['dt_component']*1000:12.4f}")
        print(f"\n  Recommended component_steps: {recommended_steps}")
        print(f"{'='*72}")

    return {
        "system_jacobian": J_sys,
        "system_eigenvalues": eig_sys,
        "dt_recommendation": dt_rec,
        "component_subcycles": component_results,
        "recommended_dt": dt_macro,
        "recommended_num_points": recommended_num_points,
        "recommended_component_steps": recommended_steps,
    }


def analyse_from_pandapower(
    net,
    keep_buses: List[int],
    Y_red: np.ndarray,
    model: str = "classic",
    integrator: str = "rk4",
    duration: float = 10.0,
    safety_factor: float = 0.8,
    verbose: bool = True,
    machine_params: Optional[Dict] = None,
) -> Dict:
    """Convenience function: extract generator data from pandapower and run analysis.

    Parameters
    ----------
    net : pandapower network (after runpp)
    keep_buses : list of int
        Kron-reduced bus indices
    Y_red : complex array
        Kron-reduced admittance matrix
    model : str
    integrator : str
    duration : float
    safety_factor : float
    verbose : bool
    machine_params : dict, optional
        Generator parameters keyed by generator index.
        If None, uses defaults from net.gen.

    Returns
    -------
    dict from analyse_system()
    """
    import pandapower as pp

    # Ensure power flow is solved
    if "res_bus" not in dir(net) or net.res_bus.empty:
        pp.runpp(net, init="flat", calculate_voltage_angles=True)

    gen_buses_global = net.gen.bus.to_numpy()
    ext_bus = int(net.ext_grid.bus.iloc[0])

    # Map global bus indices to positions in keep_buses
    bus_to_reduced = {b: i for i, b in enumerate(keep_buses)}

    # Collect generator info
    gen_params_list = []
    gen_states_list = []
    gen_bus_indices_list = []

    # External grid acts as a generator too
    all_gen_buses = list(gen_buses_global)
    if ext_bus not in all_gen_buses:
        all_gen_buses = [ext_bus] + all_gen_buses

    for g_idx, bus in enumerate(all_gen_buses):
        if bus not in bus_to_reduced:
            continue

        ridx = bus_to_reduced[bus]

        # Get bus voltage from power flow
        V = net.res_bus.at[bus, "vm_pu"]
        theta = np.radians(net.res_bus.at[bus, "va_degree"])

        # Get or build parameters
        if machine_params is not None and g_idx in machine_params:
            mp = machine_params[g_idx]
            params = {
                "H": mp.get("H", 5.0),
                "D": mp.get("D", 1.0),
                "X_d_dash": mp.get("X_d_dash", 0.3),
                "X_q_dash": mp.get("X_q_dash", 0.3),
                "Xq": mp.get("Xq", mp.get("X_q", 0.6)),
                "Xd": mp.get("Xd", mp.get("X_d", 1.0)),
                "Rs": mp.get("Rs", 0.0),
                "f_base": mp.get("f_base", 50.0),
            }
            if model == "transient":
                params["X_d"] = mp.get("Xd", mp.get("X_d", 1.0))
                params["X_q"] = mp.get("Xq", mp.get("X_q", 0.6))
                params["T_d0_dash"] = mp.get("Tdp", mp.get("T_d0_dash", 6.0))
                params["T_q0_dash"] = mp.get("Tqp", mp.get("T_q0_dash", 0.5))
        else:
            # Default parameters
            params = {
                "H": 5.0,
                "D": 1.0,
                "X_d_dash": 0.3,
                "X_q_dash": 0.3,
                "Rs": 0.0,
                "f_base": 50.0,
            }
            if model == "transient":
                params.update({
                    "X_d": 1.0,
                    "X_q": 0.6,
                    "T_d0_dash": 6.0,
                    "T_q0_dash": 0.5,
                })

        # Compute initial state
        X_d_dash = params["X_d_dash"]
        X_q_dash = params["X_q_dash"]
        Rs = params["Rs"]

        # Get P, Q injection
        if bus == ext_bus:
            P = float(net.res_ext_grid.at[0, "p_mw"]) / net.sn_mva
            Q = float(net.res_ext_grid.at[0, "q_mvar"]) / net.sn_mva
        else:
            mask = net.gen.bus == bus
            if mask.any():
                idx = net.gen.index[mask][0]
                P = float(net.res_gen.at[idx, "p_mw"]) / net.sn_mva
                Q = float(net.res_gen.at[idx, "q_mvar"]) / net.sn_mva
            else:
                P, Q = 0.0, 0.0

        # Standard synchronous machine initial conditions
        I_complex = np.conj((P + 1j * Q) / (V * np.exp(1j * theta)))
        I_mag = abs(I_complex)
        I_ang = np.angle(I_complex)

        # Internal voltage
        E_internal = V * np.exp(1j * theta) + (Rs + 1j * X_q_dash) * I_complex
        delta = np.angle(E_internal)

        # d-q current decomposition
        I_d = I_mag * np.sin(delta - I_ang)
        I_q = I_mag * np.cos(delta - I_ang)

        E_d = V * np.sin(delta - theta) + Rs * I_d - X_q_dash * I_q
        E_q = V * np.cos(delta - theta) + Rs * I_q + X_d_dash * I_d
        Xqd_diff = X_q_dash - X_d_dash
        Pe = E_d * I_d + E_q * I_q + Xqd_diff * I_d * I_q

        state = np.array([delta, 0.0, E_d, E_q, Pe, V, theta])

        gen_params_list.append(params)
        gen_states_list.append(state)
        gen_bus_indices_list.append(ridx)

    gen_states = np.array(gen_states_list)
    gen_bus_indices = np.array(gen_bus_indices_list, dtype=int)

    V_all = np.zeros(len(keep_buses))
    theta_all = np.zeros(len(keep_buses))
    for i, bus in enumerate(keep_buses):
        V_all[i] = net.res_bus.at[bus, "vm_pu"]
        theta_all[i] = np.radians(net.res_bus.at[bus, "va_degree"])

    return analyse_system(
        gen_params_list, gen_states, V_all, theta_all,
        Y_red, gen_bus_indices,
        model=model, integrator=integrator,
        duration=duration, safety_factor=safety_factor,
        verbose=verbose,
    )


# ── General-purpose numerical Jacobian for any component ──────────────


def numerical_jacobian(
    dynamics_fn,
    y0: np.ndarray,
    t: float = 0.0,
    eps: float = 1e-6,
    active_indices: Optional[List[int]] = None,
) -> np.ndarray:
    """Compute the Jacobian df/dy via central finite differences.

    This works for *any* component dynamics function, not just generators.
    The dynamics function should have signature ``f(t, y) -> dy/dt``.

    Parameters
    ----------
    dynamics_fn : callable
        Function ``(t, y) -> dy``.  Must accept numpy arrays.
    y0 : (n,) array
        State vector at the linearisation point.
    t : float
        Time at which to evaluate (usually 0).
    eps : float
        Finite-difference step size.
    active_indices : list of int, optional
        If provided, only differentiate / return rows+cols for these state
        indices.  Useful when a state vector contains appended algebraic
        variables (e.g. V, theta) that are held constant.

    Returns
    -------
    J : (m, m) array where m = len(active_indices) or n
    """
    y0 = np.asarray(y0, dtype=np.float64)
    n = y0.shape[0]

    if active_indices is None:
        active_indices = list(range(n))

    m = len(active_indices)
    J = np.zeros((m, m), dtype=np.float64)

    for col_i, j in enumerate(active_indices):
        y_plus = y0.copy()
        y_minus = y0.copy()
        h = max(eps, eps * abs(y0[j]))
        y_plus[j] += h
        y_minus[j] -= h

        dy_plus = np.asarray(dynamics_fn(t, y_plus), dtype=np.float64)
        dy_minus = np.asarray(dynamics_fn(t, y_minus), dtype=np.float64)

        for row_i, i in enumerate(active_indices):
            J[row_i, col_i] = (dy_plus[i] - dy_minus[i]) / (2.0 * h)

    return J


def estimate_subcycles_from_eigenvalues(
    dynamics_fn,
    y0: np.ndarray,
    dt_macro: float,
    *,
    t: float = 0.0,
    active_indices: Optional[List[int]] = None,
    integrator: str = "rk4",
    safety_factor: float = 0.8,
    min_subcycles: int = 1,
    max_subcycles: int = 64,
) -> int:
    """Determine optimal subcycle count for any component via Jacobian eigenvalues.

    This is the recommended default method.  It computes a numerical Jacobian
    of the dynamics at the initial operating point, analyses its eigenvalues,
    and determines the number of subcycles needed for stability and accuracy
    of the chosen explicit integrator.

    Parameters
    ----------
    dynamics_fn : callable
        Component dynamics ``(t, y) -> dy/dt``.  Must accept numpy arrays.
    y0 : array-like
        Initial state at the linearisation point.
    dt_macro : float
        Macro time step in seconds.
    t : float
        Evaluation time (default 0).
    active_indices : list of int, optional
        Indices of active (ODE) states, excluding appended algebraic variables.
    integrator : str
        Integration scheme name (``"rk4"``, ``"rk2"``, ``"euler"``, ``"diffrax"``).
    safety_factor : float
        Multiply the critical dt by this factor (< 1 for margin).
    min_subcycles : int
        Hard lower bound on subcycle count.
    max_subcycles : int
        Hard upper bound on subcycle count.

    Returns
    -------
    int
        Recommended number of subcycles.
    """
    y0 = np.asarray(y0, dtype=np.float64)

    J = numerical_jacobian(dynamics_fn, y0, t=t, active_indices=active_indices)
    result = optimal_subcycles_from_jacobian(
        J, dt_macro, integrator=integrator, safety_factor=safety_factor,
    )
    subcycles = result["subcycles"]
    return max(min_subcycles, min(subcycles, max_subcycles))
