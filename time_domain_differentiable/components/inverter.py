"""Grid-following inverter models with LCL filters."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp

from .base import Array, Component, ComponentKind, ComponentSubkind
from .equations import inverter_gfl_dynamics as _eq_gfl_dyn
from .subcycle_heuristics import estimate_inverter_subcycles
from ..numerics.jacobian_analysis import estimate_subcycles_from_eigenvalues

__all__ = ["inverter_gfl_lcl", "inverter_gfl_lcl_steady_state"]


def inverter_gfl_lcl(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,  # Default macro step for auto subcycle estimation
    y0: Optional[Array] = None,
) -> Component:
    """Return a grid-following inverter with PLL and LCL filter dynamics.

    The subcycles parameter enables multirate integration: each macro time
    step is subdivided into multiple sub-steps to improve stability
    for the fast LCL filter dynamics (i1, i2, v_c states).

    Parameters
    ----------
    subcycles : int, "auto", "heuristic", or None
        - ``"auto"`` (default): Jacobian eigenvalue analysis if ``y0``
          is provided, otherwise parameter-based heuristic.
        - ``"heuristic"``: always use the parameter-based heuristic.
        - ``int``: use the given value directly.
    dt_macro : float
        Expected macro time step (used for automatic subcycle estimation).
    y0 : array, optional
        Initial state vector for Jacobian-based subcycle estimation.
    """

    L1 = params["L1"]  # Per-unit inductance
    R1 = params["R1"]  # Per-unit resistance
    L2 = params["L2"]
    R2 = params["R2"]
    C = params["C"]    # Per-unit capacitance
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c

    Kp_i = params["Kp_i"]
    Ki_i = params["Ki_i"]
    Kp_pll = params["Kp_pll"]
    Ki_pll = params["Ki_pll"]
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * jnp.pi * f_base  # rad/s for PLL

    Id_ref = params.get("Id_ref", 0.0)
    Iq_ref = params.get("Iq_ref", 0.0)

    # Stability limits - PLL frequency limiting prevents runaway during severe disturbances
    omega_deviation_max = params.get("omega_deviation_max", 0.15)  # ±15% frequency deviation

    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        if y0 is not None:
            def _inv_dyn_np(t, y):
                import numpy as _np
                y = _np.asarray(y, dtype=_np.float64)
                V_t = y[-2]
                return _np.asarray(
                    _eq_gfl_dyn(
                        y, V_t,
                        L1, R1, L2, R2, C, G_c,
                        Kp_i, Ki_i, Kp_pll, Ki_pll,
                        omega_base, Id_ref, Iq_ref, omega_deviation_max,
                    ),
                    dtype=_np.float64,
                )
            # Active indices: first 10 ODE states (exclude appended V, theta)
            subcycles = estimate_subcycles_from_eigenvalues(
                _inv_dyn_np, y0, dt_macro,
                active_indices=list(range(10)),
                integrator=integrator if integrator in ("rk4", "rk2", "euler") else "rk4",
                min_subcycles=1,
            )
        else:
            subcycles = estimate_inverter_subcycles(params, dt_macro)
    elif subcycles == "heuristic":
        subcycles = estimate_inverter_subcycles(params, dt_macro)
    elif isinstance(subcycles, str):
        subcycles = int(subcycles)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """GFL LCL dynamics delegating to equations.py."""
        V0, th0 = y[-2], y[-1]

        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0

        return _eq_gfl_dyn(
            y, V_t,
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref, Iq_ref, omega_deviation_max,
        )

    def current_fn(y: Array) -> Tuple[Array, Array]:
        i2_d, i2_q = y[2], y[3]
        delta_pll = y[8]
        V, theta = y[-2], y[-1]
        theta_pll = theta + delta_pll
        I = (i2_d - 1j * i2_q) * jnp.exp(1j * theta_pll)
        return I.real, I.imag

    # Store all params for unified dynamics dispatcher
    # Order: [L1, R1, L2, R2, C, G_c, Kp_i, Ki_i, Kp_pll, Ki_pll, omega_base, Id_ref, Iq_ref, omega_deviation_max]
    param_vec = jnp.asarray(
        [L1, R1, L2, R2, C, G_c, Kp_i, Ki_i, Kp_pll, Ki_pll, omega_base, Id_ref, Iq_ref, omega_deviation_max],
        dtype=jnp.float64,
    )

    # Stiff indices: LCL filter currents and capacitor voltages (states 0-5)
    # These are the fast electrical dynamics requiring implicit treatment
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
        subkind=ComponentSubkind.INVERTER_GFL_LCL,
        subcycles=subcycles,
        stiff_indices=stiff_idx,
    )


def inverter_gfl_lcl_steady_state(
    P_pu: float, Q_pu: float, V_bus: float, theta_bus: float, params: Dict[str, float]
) -> Tuple[Array, Dict[str, float]]:
    """Return steady-state inverter state matching ``P_pu``/``Q_pu`` at the bus.

    Note: LCL filter parameters (L1, L2, C) are in per-unit, so we use omega=1.0 pu
    for steady-state calculations. The dynamics function uses the actual omega
    for frequency-dependent terms like PLL.
    """
    # For per-unit LCL parameters, use omega = 1.0 pu (normalized frequency)
    # This is the steady-state operating point at nominal frequency
    omega_pu = 1.0

    V_safe = V_bus if V_bus != 0.0 else 1.0
    i2_d = P_pu / V_safe
    i2_q = Q_pu / V_safe

    L2 = params["L2"]
    R2 = params["R2"]
    # Steady-state: v_c = v_g + Z2 * i2 (in dq frame at omega_pu)
    v_c_d = V_bus + R2 * i2_d - omega_pu * L2 * i2_q
    v_c_q = R2 * i2_q + omega_pu * L2 * i2_d

    C = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c
    # Steady-state: i1 = i2 + i_c where i_c = (G_c + j*omega*C) * v_c
    i1_d = i2_d + G_c * v_c_d - omega_pu * C * v_c_q
    i1_q = i2_q + G_c * v_c_q + omega_pu * C * v_c_d

    init = jnp.array(
        [
            i1_d,
            i1_q,
            i2_d,
            i2_q,
            v_c_d,
            v_c_q,
            0.0,
            0.0,
            0.0,
            0.0,
            V_bus,
            theta_bus,
        ],
        dtype=jnp.float64,
    )

    params_updated = dict(params)
    params_updated["Id_ref"] = float(i2_d)
    params_updated["Iq_ref"] = float(i2_q)
    return init, params_updated
