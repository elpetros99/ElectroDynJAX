"""
Two inverter component versions with different subkinds:
  (A) EMT-ish GFL inverter with PLL + LCL filter (stiff, needs microsteps/subcycles)
  (B) Macro-step averaged GFL inverter with PLL + outer P/Q + inner current tracking (non-stiff)

Drop-in style matches synchronous machine module: returns Component with
dynamics(t,y,voltage_fn) and current_fn(y)->(I_D,I_Q), with padded [V0, th0] at end.
"""

from __future__ import annotations
from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp

from .base import Array, Component, ComponentKind, ComponentSubkind
from .equations import (
    inverter_emt_dynamics as _eq_emt_dyn,
    inverter_avg_dynamics as _eq_avg_dyn,
)
from .subcycle_heuristics import estimate_inverter_subcycles

__all__ = [
    "inverter_gfl_lcl_emt",
    "inverter_gfl_lcl_emt_steady_state",
    "inverter_gfl_averaged",
    "inverter_gfl_averaged_initial_state",
]


# ============================================================
# (A) EMT-ish Grid-following inverter + PLL + LCL filter
# ============================================================
def inverter_gfl_lcl_emt(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,
) -> Component:
    """
    States (n_states=12):
      0 i1_d, 1 i1_q, 2 i2_d, 3 i2_q, 4 v_c_d, 5 v_c_q,
      6 xi_id, 7 xi_iq, 8 delta_pll, 9 xi_pll, 10 V0, 11 th0

    Notes:
    - This version uses consistent per-unit scaling with time in seconds (omega_base factors).
    - Has inverter voltage magnitude saturation + PI anti-windup.
    - Still stiff due to LCL resonance -> use subcycles or implicit solver.
    """
    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        subcycles = estimate_inverter_subcycles(params, dt_macro)
    elif isinstance(subcycles, str):
        subcycles = int(subcycles)

    # LCL (pu)
    L1 = params["L1"]; R1 = params["R1"]
    L2 = params["L2"]; R2 = params["R2"]
    C  = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c

    # control
    Kp_i = params["Kp_i"]; Ki_i = params["Ki_i"]
    Kp_pll = params["Kp_pll"]; Ki_pll = params["Ki_pll"]
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * jnp.pi * f_base  # rad/s

    # constant current refs in PLL dq
    Id_ref0 = params.get("Id_ref", 0.0)
    Iq_ref0 = params.get("Iq_ref", 0.0)

    # limits
    omega_deviation_max = params.get("omega_deviation_max", 0.15)
    Vmax_pu = params.get("Vmax_pu", 1.2)
    Imax_pu = params.get("Imax_pu", 2.0)  # <=0 disables

    # Active damping gain (capacitor-current feedforward)
    K_ad = params.get("K_ad", 0.0)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """EMT LCL dynamics delegating to equations.py."""
        V0, th0 = y[-2], y[-1]

        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0

        return _eq_emt_dyn(
            y, V_t,
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref0, Iq_ref0, omega_deviation_max,
            Vmax_pu, Imax_pu, K_ad,
        )

    def current_fn(y: Array) -> Tuple[Array, Array]:
        # Return stationary/global current (I_D, I_Q) consistent with synchronous machine style
        i2_d, i2_q = y[2], y[3]
        delta_pll = y[8]
        V, theta = y[-2], y[-1]
        phi = theta + delta_pll
        I_D = i2_d * jnp.cos(phi) - i2_q * jnp.sin(phi)
        I_Q = i2_d * jnp.sin(phi) + i2_q * jnp.cos(phi)
        return I_D, I_Q

    param_vec = jnp.asarray(
        [
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref0, Iq_ref0,
            omega_deviation_max, Vmax_pu, Imax_pu,
            K_ad,
        ],
        dtype=jnp.float64,
    )

    stiff_idx = (0, 1, 2, 3, 4, 5) if integrator.startswith("imex") else None

    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=12,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.INVERTER_GFL_LCL_EMT,
        subcycles=subcycles,
        stiff_indices=stiff_idx,
    )


def inverter_gfl_lcl_emt_steady_state(
    P_pu: float, Q_pu: float, V_bus: float, theta_bus: float, params: Dict[str, float], *, q_sign: float = +1.0
) -> Tuple[Array, Dict[str, float]]:
    """
    Simple steady-state init for EMT LCL model at nominal frequency (omega_pu=1).
    q_sign lets you flip Q convention if needed.
    """
    omega_pu = 1.0
    V_safe = V_bus if V_bus != 0.0 else 1.0

    i2_d = P_pu / V_safe
    i2_q = q_sign * (Q_pu / V_safe)

    L2 = params["L2"]; R2 = params["R2"]
    v_c_d = V_bus + R2 * i2_d - omega_pu * L2 * i2_q
    v_c_q = 0.0   + R2 * i2_q + omega_pu * L2 * i2_d

    C = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c

    i1_d = i2_d + G_c * v_c_d - omega_pu * C * v_c_q
    i1_q = i2_q + G_c * v_c_q + omega_pu * C * v_c_d

    y0 = jnp.array(
        [
            i1_d, i1_q, i2_d, i2_q, v_c_d, v_c_q,
            0.0, 0.0,
            0.0, 0.0,
            V_bus, theta_bus
        ],
        dtype=jnp.float64,
    )

    params_updated = dict(params)
    params_updated["Id_ref"] = float(i2_d)
    params_updated["Iq_ref"] = float(i2_q)
    return y0, params_updated


# ============================================================
# (B) Macro-step Averaged Grid-following inverter
# ============================================================
def inverter_gfl_averaged(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "rk4",
    diffrax_solver: str = "tsit5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: int = 1,
) -> Component:
    """
    Macro-step friendly averaged model.

    States (n_states=8):
      0 i_d, 1 i_q, 2 xi_P, 3 xi_Q, 4 delta_pll, 5 xi_pll, 6 V0, 7 th0

    - SRF-PLL (slow)
    - Outer P/Q controller -> i_d_ref, i_q_ref (with PI)
    - Inner current control approximated as first-order tracking with time constant T_i
    - Current magnitude limit + anti-windup
    """
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * jnp.pi * f_base

    # inner current closed-loop time constant (seconds)
    T_i = params.get("T_i", 0.01)

    # outer P/Q PI gains
    Kp_P = params.get("Kp_P", 0.4)
    Ki_P = params.get("Ki_P", 3.0)
    Kp_Q = params.get("Kp_Q", 0.4)
    Ki_Q = params.get("Ki_Q", 3.0)

    # setpoints
    P_ref0 = params.get("P_ref", 0.5)
    Q_ref0 = params.get("Q_ref", 0.0)

    # droops (optional)
    D_omega = params.get("D_omega", 0.0)  # P-f support
    D_V = params.get("D_V", 0.0)          # Q-V support
    V_ref = params.get("V_ref", 1.0)

    # PLL
    use_pll = params.get("use_pll", True)
    Kp_pll = params.get("Kp_pll", 5.0)
    Ki_pll = params.get("Ki_pll", 50.0)
    omega_deviation_max = params.get("omega_deviation_max", 0.15)

    # limits + antiwindup
    Imax_pu = params.get("Imax_pu", 2.0)
    aw_freeze_on_limit = params.get("aw_freeze_on_limit", True)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """Averaged GFL dynamics delegating to equations.py."""
        V0, th0 = y[-2], y[-1]

        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0

        return _eq_avg_dyn(
            y, V_t, theta,
            omega_base, T_i,
            Kp_P, Ki_P, Kp_Q, Ki_Q,
            P_ref0, Q_ref0,
            D_omega, D_V, V_ref,
            float(use_pll), Kp_pll, Ki_pll, omega_deviation_max,
            Imax_pu, float(aw_freeze_on_limit),
        )

    def current_fn(y: Array) -> Tuple[Array, Array]:
        i_d, i_q = y[0], y[1]
        delta_pll = y[4]
        V, theta = y[-2], y[-1]
        phi = theta + delta_pll
        I_D = i_d * jnp.cos(phi) - i_q * jnp.sin(phi)
        I_Q = i_d * jnp.sin(phi) + i_q * jnp.cos(phi)
        return I_D, I_Q

    param_vec = jnp.asarray(
        [
            omega_base,
            T_i,
            Kp_P, Ki_P, Kp_Q, Ki_Q,
            P_ref0, Q_ref0,
            D_omega, D_V, V_ref,
            float(use_pll), Kp_pll, Ki_pll, omega_deviation_max,
            Imax_pu, float(aw_freeze_on_limit),
        ],
        dtype=jnp.float64,
    )

    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=8,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.INVERTER_GFL_AVERAGED,
        subcycles=subcycles,
    )


def inverter_gfl_averaged_initial_state(
    P: float, Q: float, V: float, theta: float, params: Dict[str, float]
) -> Tuple[Array, Dict[str, float]]:
    """
    Return an initial state at steady-state for the averaged model.

    Uses i_d = P/V, i_q = -Q/V (common sign convention in dq),
    with PLL aligned (delta_pll=0), and integrators zero.

    The P_ref and Q_ref are set to match the requested power so that
    the controller is at equilibrium and derivatives are zero.
    """
    Vsafe = V if V != 0.0 else 1.0
    i_d = P / Vsafe
    i_q = -Q / Vsafe

    y0 = jnp.array([i_d, i_q, 0.0, 0.0, 0.0, 0.0, V, theta], dtype=jnp.float64)

    params_updated = dict(params)
    # Always set P_ref and Q_ref to match the requested power for steady-state
    params_updated["P_ref"] = float(P)
    params_updated["Q_ref"] = float(Q)
    return y0, params_updated
