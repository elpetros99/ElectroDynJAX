"""Automatic subcycle determination based on component dynamics.

This module provides heuristics to automatically determine the optimal number
of subcycles for different component types based on their physical parameters
and characteristic time constants.

The key principle: subcycles = ceil(dt_macro / τ_min * safety_factor) where
τ_min is the fastest time constant in the component dynamics, bounded by
practical limits.

For multirate stability, we also enforce a minimum subcycle count based on
dt_macro alone to prevent numerical instability when using few time points.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import jax.numpy as jnp


def _clamp(value: int, min_val: int, max_val: int) -> int:
    """Clamp integer to range [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def _dt_based_minimum(dt_macro: float) -> int:
    """Compute minimum subcycles based on dt_macro size alone.

    When dt_macro is large (few num_points), we need more subcycles
    regardless of component type to maintain multirate integration stability.

    Rules:
    - dt < 1ms: 1 subcycle minimum
    - dt 1-5ms: 2 subcycles minimum
    - dt 5-10ms: 4 subcycles minimum
    - dt 10-25ms: 6 subcycles minimum
    - dt > 25ms: 8 subcycles minimum
    """
    if dt_macro < 0.001:
        return 1
    elif dt_macro < 0.005:
        return 2
    elif dt_macro < 0.010:
        return 4
    elif dt_macro < 0.025:
        return 6
    else:
        return 8


def estimate_synchronous_subcycles(
    params: Dict[str, float],
    dt_macro: float,
    model: str = "classic",
) -> int:
    """Estimate optimal subcycles for synchronous generator.

    Classic model (2 states: delta, omega):
    - Mechanical time constant: τ_mech = 2H / (ω_base * D) for damped response
    - Typical: H=3-10s, D=0.5-2.0 → τ_mech = 1-10s (slow)

    Transient model (additional flux dynamics):
    - d-axis: τ'd = T'd0 * X'd/X_d (typically 0.5-2s)
    - q-axis: τ'q = T'q0 * X'q/X_q (typically 0.1-0.5s)
    - These are faster and set the subcycle requirement

    Parameters
    ----------
    params : dict
        Generator parameters (H, D, T_d0_dash, T_q0_dash, X_d, X_d_dash, etc.)
    dt_macro : float
        Macro time step in seconds
    model : str
        "classic" or "transient"

    Returns
    -------
    int
        Recommended number of subcycles
    """
    H = params.get("H", 5.0)
    D = params.get("D", 1.0)
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * math.pi * f_base

    # Mechanical time constant (swing equation)
    # d²δ/dt² + (D/2H)dδ/dt = ... → damping time τ = 2H/D
    D_safe = max(D, 0.1)  # Avoid division by zero
    tau_mech = 2.0 * H / D_safe

    # Minimum from dt size
    dt_min = _dt_based_minimum(dt_macro)

    if model == "classic":
        # Classic model: only mechanical dynamics
        # Subcycles based on mechanical time constant
        tau_min = tau_mech
        subcycles = max(1, int(math.ceil(dt_macro / tau_min * 5)))
        return _clamp(max(subcycles, dt_min), 1, 8)

    # Transient model: includes flux dynamics
    T_d0_dash = params.get("T_d0_dash", params.get("Tdp", 6.0))
    T_q0_dash = params.get("T_q0_dash", params.get("Tqp", 0.5))
    X_d = params.get("X_d", params.get("Xd", 1.0))
    X_d_dash = params.get("X_d_dash", params.get("X_d_dash", 0.3))
    X_q = params.get("X_q", params.get("Xq", 0.6))
    X_q_dash = params.get("X_q_dash", params.get("X_q_dash", 0.4))

    # Transient time constants (flux decay)
    # τ'd ≈ T'd0 * X'd/X_d, τ'q ≈ T'q0 * X'q/X_q
    X_d_safe = max(X_d, 0.01)
    X_q_safe = max(X_q, 0.01)
    tau_d_dash = T_d0_dash * X_d_dash / X_d_safe
    tau_q_dash = T_q0_dash * X_q_dash / X_q_safe

    # Fastest time constant determines subcycles
    tau_min = min(tau_mech, tau_d_dash, tau_q_dash)

    # Rule of thumb: 4-6 steps per time constant for accuracy
    subcycles = max(1, int(math.ceil(dt_macro / tau_min * 5)))

    return _clamp(max(subcycles, dt_min), 2, 16)


def estimate_inverter_subcycles(
    params: Dict[str, float],
    dt_macro: float,
) -> int:
    """Estimate optimal subcycles for grid-following inverter with LCL filter.

    LCL filter dynamics are very fast:
    - Resonance frequency: f_res = 1/(2π) * sqrt((L1+L2)/(L1*L2*C))
    - For per-unit values with ω_pu=1: ω_res ≈ sqrt(1/(L_eq*C))
    - Typical resonance: 1-5 kHz in real units, or τ_res ~ 0.2-1 ms

    PLL dynamics:
    - Bandwidth typically 10-50 Hz → τ_pll ~ 20-100 ms

    The LCL resonance is usually the fastest and most critical.

    Parameters
    ----------
    params : dict
        Inverter parameters (L1, L2, C, Kp_pll, Ki_pll, f_base)
    dt_macro : float
        Macro time step in seconds

    Returns
    -------
    int
        Recommended number of subcycles
    """
    L1 = params.get("L1", 0.1)
    L2 = params.get("L2", 0.1)
    C = params.get("C", 0.02)
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * math.pi * f_base

    # LCL resonance frequency (in per-unit angular frequency)
    # ω_res = sqrt((L1+L2)/(L1*L2*C)) in pu, convert to seconds
    L1_safe = max(L1, 0.001)
    L2_safe = max(L2, 0.001)
    C_safe = max(C, 0.001)

    L_eq = L1_safe * L2_safe / (L1_safe + L2_safe)
    omega_res_pu = math.sqrt(1.0 / (L_eq * C_safe))

    # Convert to real frequency: f_res = (ω_res_pu * ω_base) / (2π)
    # Period: T_res = 2π / (ω_res_pu * ω_base)
    tau_res = 2.0 * math.pi / (omega_res_pu * omega_base)

    # PLL time constant (approximate from gains)
    Kp_pll = params.get("Kp_pll", 60.0)
    Ki_pll = params.get("Ki_pll", 1000.0)

    # PLL natural frequency: ω_n ≈ sqrt(Ki_pll * ω_base) for typical design
    # Settling time: τ_pll ≈ 4/(ζ*ω_n) where ζ ≈ Kp/(2*sqrt(Ki))
    Ki_safe = max(Ki_pll, 1.0)
    omega_n_pll = math.sqrt(Ki_safe)  # Simplified
    tau_pll = 4.0 / omega_n_pll if omega_n_pll > 0 else 0.1

    # Current controller time constant
    Kp_i = params.get("Kp_i", 0.2)
    Ki_i = params.get("Ki_i", 20.0)
    tau_i = Kp_i / max(Ki_i, 0.1)  # PI controller time constant

    # Fastest time constant (usually LCL resonance)
    tau_min = min(tau_res, tau_pll, tau_i)

    # Minimum from dt size - inverters need more subcycles due to fast dynamics
    dt_min = _dt_based_minimum(dt_macro)
    # Inverters need at least double the dt-based minimum
    inv_dt_min = max(dt_min * 2, 4)

    # Need more steps per period for oscillatory dynamics
    # Rule: 8-12 steps per oscillation period for accuracy
    subcycles = max(1, int(math.ceil(dt_macro / tau_min * 10)))

    return _clamp(max(subcycles, inv_dt_min), 4, 64)


def estimate_motor_subcycles(
    params: Dict[str, float],
    dt_macro: float,
) -> int:
    """Estimate optimal subcycles for induction motor.

    Key time constants:
    - Transient: T'0 = (Xm + Xr) / (ω_base * Rr) ~ 0.05-0.5s
    - Mechanical: τ_mech = 2H / slip_rate ~ 0.2-2s

    Motors have tightly coupled electrical-mechanical dynamics and require
    more conservative subcycle counts for numerical stability.

    Parameters
    ----------
    params : dict
        Motor parameters (Xm, Xr, Rr, H, f_base)
    dt_macro : float
        Macro time step in seconds

    Returns
    -------
    int
        Recommended number of subcycles
    """
    Xm = params.get("Xm", 3.0)
    Xr = params.get("Xr", 0.1)
    Rr = params.get("Rr", 0.02)
    H = params.get("H", 1.0)
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * math.pi * f_base

    # Transient time constant (rotor flux decay)
    Rr_safe = max(Rr, 0.001)
    T_prime_0 = (Xm + Xr) / (omega_base * Rr_safe)

    # Mechanical time constant (rough estimate at rated slip)
    # τ_mech = 2H, but during transients can be much faster
    tau_mech = 2.0 * H

    # Electrical time constant from stator (faster during transients)
    Rs = params.get("Rs", 0.02)
    Xs = params.get("Xs", 0.1)
    Rs_safe = max(Rs, 0.001)
    tau_stator = Xs / (omega_base * Rs_safe)

    # Motor slip dynamics coupling time constant
    # During voltage sags, slip changes rapidly - use a faster effective τ
    # Approximate: τ_slip ~ H / (initial_torque) ~ H/0.5 for typical loads
    tau_slip = H / 0.5  # Conservative estimate

    tau_min = min(T_prime_0, tau_mech, tau_stator, tau_slip)

    # Minimum from dt size - motors need more subcycles due to coupled dynamics
    dt_min = _dt_based_minimum(dt_macro)
    # Motors need at least 1.5x the dt-based minimum
    motor_dt_min = max(int(dt_min * 1.5), 4)

    # Rule of thumb: 5-8 steps per time constant for coupled dynamics
    subcycles = max(1, int(math.ceil(dt_macro / tau_min * 6)))

    return _clamp(max(subcycles, motor_dt_min), 4, 24)


def estimate_recovery_load_subcycles(
    params: Dict[str, float],
    dt_macro: float,
) -> int:
    """Estimate optimal subcycles for exponential recovery load.

    These loads have slow dynamics defined by recovery time constants
    T_p and T_q (typically 1-10 seconds).

    Parameters
    ----------
    params : dict
        Load parameters (T_p, T_q)
    dt_macro : float
        Macro time step in seconds

    Returns
    -------
    int
        Recommended number of subcycles
    """
    T_p = params.get("T_p", 5.0)
    T_q = params.get("T_q", 5.0)

    tau_min = min(T_p, T_q)

    # Minimum from dt size
    dt_min = _dt_based_minimum(dt_macro)

    # These are slow dynamics, need fewer subcycles
    subcycles = max(1, int(math.ceil(dt_macro / tau_min * 3)))

    return _clamp(max(subcycles, dt_min), 2, 8)


def estimate_subcycles_from_params(
    component_type: str,
    params: Dict[str, float],
    dt_macro: float,
    model: Optional[str] = None,
) -> int:
    """Unified interface to estimate subcycles for any component type.

    Parameters
    ----------
    component_type : str
        One of: "synchronous", "inverter", "motor", "recovery_load", "static"
    params : dict
        Component parameters
    dt_macro : float
        Macro time step in seconds
    model : str, optional
        Sub-model type (e.g., "classic" or "transient" for synchronous)

    Returns
    -------
    int
        Recommended number of subcycles
    """
    if component_type == "synchronous":
        return estimate_synchronous_subcycles(params, dt_macro, model or "classic")
    elif component_type == "inverter":
        return estimate_inverter_subcycles(params, dt_macro)
    elif component_type == "motor":
        return estimate_motor_subcycles(params, dt_macro)
    elif component_type == "recovery_load":
        return estimate_recovery_load_subcycles(params, dt_macro)
    elif component_type == "static":
        return 1  # Static loads have no dynamics
    else:
        # Default: conservative estimate
        return 4


def compute_network_subcycles(
    component_params_list: list,
    dt_macro: float,
    strategy: str = "per_component",
) -> dict:
    """Compute subcycles for all components in a network.

    Parameters
    ----------
    component_params_list : list
        List of (component_type, params, model) tuples
    dt_macro : float
        Macro time step in seconds
    strategy : str
        "per_component": Each component gets its own subcycle count
        "global_max": All components use the maximum required subcycles
        "grouped": Group by type and use max within each group

    Returns
    -------
    dict
        Mapping of component indices to subcycle counts, or single value for global
    """
    subcycles = []

    for item in component_params_list:
        if len(item) == 3:
            comp_type, params, model = item
        else:
            comp_type, params = item
            model = None

        sc = estimate_subcycles_from_params(comp_type, params, dt_macro, model)
        subcycles.append(sc)

    if strategy == "global_max":
        return {"global": max(subcycles) if subcycles else 2}
    elif strategy == "grouped":
        # Group by component type
        groups = {}
        for i, item in enumerate(component_params_list):
            comp_type = item[0]
            if comp_type not in groups:
                groups[comp_type] = []
            groups[comp_type].append(subcycles[i])
        return {k: max(v) for k, v in groups.items()}
    else:  # per_component
        return {i: sc for i, sc in enumerate(subcycles)}


def print_subcycle_analysis(
    component_params_list: list,
    dt_macro: float,
) -> None:
    """Print detailed analysis of subcycle requirements.

    Useful for debugging and understanding the heuristic decisions.
    """
    print(f"\n=== Subcycle Analysis (dt_macro = {dt_macro*1000:.2f} ms) ===\n")

    for i, item in enumerate(component_params_list):
        if len(item) == 3:
            comp_type, params, model = item
        else:
            comp_type, params = item
            model = None

        sc = estimate_subcycles_from_params(comp_type, params, dt_macro, model)

        # Print key time constants
        print(f"Component {i}: {comp_type}" + (f" ({model})" if model else ""))

        if comp_type == "synchronous":
            H = params.get("H", 5.0)
            D = params.get("D", 1.0)
            tau_mech = 2.0 * H / max(D, 0.1)
            print(f"  τ_mech = {tau_mech:.3f}s (2H/D)")
            if model == "transient":
                T_d0 = params.get("T_d0_dash", params.get("Tdp", 6.0))
                T_q0 = params.get("T_q0_dash", params.get("Tqp", 0.5))
                print(f"  T'd0 = {T_d0:.3f}s, T'q0 = {T_q0:.3f}s")

        elif comp_type == "inverter":
            L1 = params.get("L1", 0.1)
            L2 = params.get("L2", 0.1)
            C = params.get("C", 0.02)
            f_base = params.get("f_base", 60.0)
            omega_base = 2.0 * math.pi * f_base
            L_eq = L1 * L2 / (L1 + L2)
            omega_res = math.sqrt(1.0 / (L_eq * C))
            f_res = omega_res * omega_base / (2.0 * math.pi)
            tau_res = 1.0 / f_res
            print(f"  f_res = {f_res:.1f} Hz (LCL resonance)")
            print(f"  τ_res = {tau_res*1000:.3f} ms")

        elif comp_type == "motor":
            Xm = params.get("Xm", 3.0)
            Xr = params.get("Xr", 0.1)
            Rr = params.get("Rr", 0.02)
            f_base = params.get("f_base", 60.0)
            omega_base = 2.0 * math.pi * f_base
            T_prime_0 = (Xm + Xr) / (omega_base * max(Rr, 0.001))
            print(f"  T'0 = {T_prime_0*1000:.1f} ms (rotor transient)")

        elif comp_type == "recovery_load":
            T_p = params.get("T_p", 5.0)
            T_q = params.get("T_q", 5.0)
            print(f"  T_p = {T_p:.1f}s, T_q = {T_q:.1f}s")

        print(f"  → Recommended subcycles: {sc}")
        print()
