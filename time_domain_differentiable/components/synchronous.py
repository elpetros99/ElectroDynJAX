"""Synchronous machine component formulations."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp

from .base import Array, Component, ComponentKind, ComponentSubkind
from .equations import sync_classic_dynamics, sync_classic_currents, sync_transient_dynamics
from .subcycle_heuristics import estimate_synchronous_subcycles
from ..numerics.jacobian_analysis import estimate_subcycles_from_eigenvalues

__all__ = [
    "synchronous_generator",
    "synchronous_initial_state",
    "synchronous_generator_transient",
    "synchronous_initial_state_transient",
    "build_transient_params",
]


def synchronous_generator(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Component:
    """Return a synchronous machine component using ``params``."""

    X_d_dash = params["X_d_dash"]
    X_q_dash = params["X_q_dash"]
    Xq = params["Xq"]
    Rs = params["Rs"]
    D = params["D"]
    H = params["H"]
    omega_B = 2 * jnp.pi * 50.0

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        V0, th0 = y[-2], y[-1]
        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0
        return sync_classic_dynamics(y, V_t, theta, X_d_dash, X_q_dash, Rs, H, D, omega_B)

    def current_fn(y: Array) -> Tuple[Array, Array]:
        V, theta = y[-2], y[-1]
        return sync_classic_currents(y, V, theta, X_d_dash, X_q_dash, Rs)
    
    param_vec = jnp.asarray(
        [   X_d_dash,
            X_q_dash,
            Xq,
            Rs,
            D,
            H,
            omega_B,
        ], dtype=jnp.float64,
    )
    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=7,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.SYNCHRONOUS_MACHINE,
    )


def synchronous_initial_state(
    P: float, Q: float, V: float, theta: float, params: Dict[str, float]
) -> Array:
    """Return steady‑state of a synchronous generator matching ``P`` and ``Q``."""

    Vc = V * jnp.exp(1j * theta)
    Iinj = (P - 1j * Q) / jnp.conj(Vc)
    Vrot = Vc + (params["Rs"] + 1j * params["Xq"]) * Iinj
    delta = jnp.angle(Vrot)
    I_dq = Iinj * jnp.exp(-1j * (delta - jnp.pi / 2))
    V_dq = Vc * jnp.exp(-1j * (delta - jnp.pi / 2))
    E_d_p = (params["Xq"] - params["X_q_dash"]) * I_dq.imag
    E_q_p = V_dq.imag + params["Rs"] * I_dq.imag + params["X_d_dash"] * I_dq.real
    P_e = (
        E_d_p * I_dq.real
        + E_q_p * I_dq.imag
        + (params["X_q_dash"] - params["X_d_dash"]) * I_dq.real * I_dq.imag
    )
    return jnp.array([delta, 0.0, E_d_p, E_q_p, P_e, V, theta])


def build_transient_params(base_params: Dict[str, float]) -> Dict[str, float]:
    """Return a transient-model parameter dictionary with derived entries."""

    params = dict(base_params)
    f_base = params.setdefault("f_base", 50.0)
    params["omega_B"] = 2.0 * jnp.pi * f_base

    params.setdefault("V_inf", 1.0)
    params.setdefault("theta_inf", 0.0)
    params.setdefault("K_A", 50.0)
    params.setdefault("T_A", 0.05)
    params.setdefault("V_ref", 1.0)
    params.setdefault("T_gov", 0.5)
    params.setdefault("R_gov", 0.05)
    params.setdefault("P_m_ref", 0.0)
    params.setdefault("K_pss", 5.0)
    params.setdefault("T_w", 10.0)
    return params


def synchronous_initial_state_transient(
    P: float, Q: float, V: float, theta: float, params: Dict[str, float]
) -> Tuple[Array, Dict[str, float]]:
    """Return steady-state of a 4th-order synchronous machine with controls."""

    params = build_transient_params(params)
    Vc = V * jnp.exp(1j * theta)
    Iinj = (P - 1j * Q) / jnp.conj(Vc)

    Rs = params["Rs"]
    Xq = params["X_q"]
    X_d_dash = params["X_d_dash"]
    X_q_dash = params["X_q_dash"]

    Vrot = Vc + (Rs + 1j * Xq) * Iinj
    delta = jnp.angle(Vrot)

    shift = delta - jnp.pi / 2.0
    I_dq = Iinj * jnp.exp(-1j * shift)
    V_dq = Vc * jnp.exp(-1j * shift)

    I_d = I_dq.real
    I_q = I_dq.imag

    E_d = (Xq - X_q_dash) * I_q
    E_q = V_dq.imag + Rs * I_q + X_d_dash * I_d
    P_e = E_d * I_d + E_q * I_q + (X_q_dash - X_d_dash) * I_d * I_q

    X_d = params["X_d"]
    E_fd0 = E_q + (X_d - X_d_dash) * I_d
    K_A = params["K_A"]
    V_ref = V + E_fd0 / K_A

    params_updated = dict(params)
    params_updated["V_ref"] = float(V_ref)
    params_updated["P_m_ref"] = float(P_e)

    y0 = jnp.array(
        [delta, 0.0, E_d, E_q, E_fd0, P_e, 0.0, V, theta], dtype=jnp.float64
    )
    return y0, params_updated


def synchronous_generator_transient(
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
    """Return a transient synchronous machine with AVR/governor/PSS.

    The subcycles parameter enables multirate integration: each macro time
    step is subdivided into multiple RK sub-steps to improve stability
    for stiff dynamics like flux linkage changes.

    Parameters
    ----------
    subcycles : int, "auto", "heuristic", or None
        Number of subcycles per macro step.
        - ``"auto"`` (default): use Jacobian eigenvalue analysis if ``y0``
          is provided, otherwise fall back to the parameter heuristic.
        - ``"heuristic"``: always use the parameter-based heuristic.
        - ``int``: use the given value directly.
    dt_macro : float
        Expected macro time step (used for automatic subcycle estimation).
    y0 : array, optional
        Initial state vector.  When provided with ``subcycles="auto"``,
        enables Jacobian-based eigenvalue analysis for optimal subcycles.
    """
    params = build_transient_params(params)

    # Build dynamics closure early so we can use it for Jacobian analysis
    _X_d = params["X_d"]
    _X_q = params["X_q"]
    _X_d_dash = params["X_d_dash"]
    _X_q_dash = params["X_q_dash"]
    _Rs = params["Rs"]
    _H = params["H"]
    _D = params["D"]
    _T_d0_dash = params["T_d0_dash"]
    _T_q0_dash = params["T_q0_dash"]
    _K_A = params["K_A"]
    _T_A = params["T_A"]
    _V_ref = params["V_ref"]
    _T_gov = params["T_gov"]
    _R_gov = params["R_gov"]
    _P_m_ref = params["P_m_ref"]
    _K_pss = params["K_pss"]
    _T_w = params["T_w"]
    _omega_B = params["omega_B"]

    def _dynamics_no_vf(t, y):
        """Dynamics with voltage taken from the state (no external voltage_fn)."""
        import numpy as _np
        y = _np.asarray(y, dtype=_np.float64)
        V_t, theta = y[-2], y[-1]
        return _np.asarray(sync_transient_dynamics(
            y, V_t, theta,
            _X_d, _X_q, _X_d_dash, _X_q_dash, _Rs,
            _H, _D, _omega_B, _T_d0_dash, _T_q0_dash,
            _K_A, _T_A, _V_ref, _T_gov, _R_gov, _P_m_ref,
            _K_pss, _T_w,
        ), dtype=_np.float64)

    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        if y0 is not None:
            # Jacobian eigenvalue analysis (default when y0 available)
            # Active indices: first 7 ODE states (exclude appended V, theta)
            subcycles = estimate_subcycles_from_eigenvalues(
                _dynamics_no_vf, y0, dt_macro,
                active_indices=list(range(7)),
                integrator=integrator if integrator in ("rk4", "rk2", "euler") else "rk4",
                min_subcycles=1,
            )
        else:
            # Fallback: parameter-based heuristic
            subcycles = estimate_synchronous_subcycles(params, dt_macro, model="transient")
    elif subcycles == "heuristic":
        subcycles = estimate_synchronous_subcycles(params, dt_macro, model="transient")
    elif isinstance(subcycles, str):
        subcycles = int(subcycles)

    # Use pre-extracted parameter locals for the JAX closures
    X_d, X_q = _X_d, _X_q
    X_d_dash, X_q_dash = _X_d_dash, _X_q_dash
    Rs, H, D = _Rs, _H, _D
    T_d0_dash, T_q0_dash = _T_d0_dash, _T_q0_dash
    K_A, T_A, V_ref = _K_A, _T_A, _V_ref
    T_gov, R_gov, P_m_ref = _T_gov, _R_gov, _P_m_ref
    K_pss, T_w, omega_B = _K_pss, _T_w, _omega_B

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        V0, th0 = y[-2], y[-1]
        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0
        return sync_transient_dynamics(
            y, V_t, theta,
            X_d, X_q, X_d_dash, X_q_dash, Rs,
            H, D, omega_B, T_d0_dash, T_q0_dash,
            K_A, T_A, V_ref, T_gov, R_gov, P_m_ref,
            K_pss, T_w,
        )

    def current_fn(y: Array) -> Tuple[Array, Array]:
        V, theta = y[-2], y[-1]
        return sync_classic_currents(y, V, theta, X_d_dash, X_q_dash, Rs)
    param_vec = jnp.asarray(
        [   X_d,
            X_q,
            X_d_dash,
            X_q_dash,
            Rs,
            H,
            D,
            T_d0_dash,
            T_q0_dash,
            K_A,
            T_A,
            V_ref,
            T_gov,
            R_gov,
            P_m_ref,
            K_pss,
            T_w,
            omega_B,
        ], dtype=jnp.float64,
    )

    # Stiff indices: E_d (2), E_q (3), E_fd (4) have faster dynamics
    stiff_idx = (2, 3, 4) if integrator.startswith("imex") else None

    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=9,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.SYNCHRONOUS_TRANSIENT,
        subcycles=subcycles,
        stiff_indices=stiff_idx,
    )
