"""EMT (Electromagnetic Transient) component formulations.

This module provides three-phase instantaneous (abc-frame) component models
that are compatible with the abc/dq0 interface defined in transforms.py.

All components:
- Expose ``current_fn`` → (I_D, I_Q) for the network solver (phasor frame)
- Expose ``current_abc_fn`` → (I_a, I_b, I_c) for EMT post-processing
- Are fully JAX-differentiable

EMT interface convention
------------------------
The "EMT interface" means a component can:
1. Accept three-phase instantaneous bus voltages ``v_a(t), v_b(t), v_c(t)``
   by applying the inverse Park transform to the bus phasor (V_t, theta)
2. Solve its dynamics internally in the dq-rotating frame
3. Return both network-frame (I_D, I_Q) and abc-frame (I_a, I_b, I_c) currents

This follows the interface used in PowerSystems.jl/EMT co-simulation boundary.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp

from .base import Array, Component, ComponentKind, ComponentSubkind
from .equations import (
    sync_classic_dynamics,
    sync_classic_currents,
    sync_transient_dynamics,
    inverter_emt_dynamics,
    static_load_currents,
)
from .transforms import (
    network_dq_to_abc,
    network_dq_to_component_dq,
    component_dq_to_network_dq,
    abc_to_dq0,
    dq0_to_abc,
)
from .subcycle_heuristics import estimate_synchronous_subcycles

__all__ = [
    "emt_synchronous_generator",
    "emt_synchronous_initial_state",
    "emt_synchronous_generator_transient",
    "emt_load_zip",
    "emt_load_zip_initial_state",
    "emt_inverter_gfl",
    "emt_inverter_gfl_steady_state",
]


# ── EMT Synchronous Generator (classical 2nd-order + EMF, abc interface) ─────


def emt_synchronous_generator(
    params: Dict[str, float],
    voltage_fn: Optional[Callable] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Component:
    """EMT synchronous generator – classical model with abc current interface.

    Dynamically identical to :func:`synchronous_generator` but tagged with
    subkind ``EMT_SYNCHRONOUS_MACHINE`` and stores the Park-transform
    convention so downstream code can call ``compute_currents_abc_dq0``.

    The EMT interface maps the phasor bus voltage ``(V_t, θ)`` to the
    instantaneous abc terminal voltages via:

    .. code-block:: text

        v_a(t) = V_t · cos(θ)
        v_b(t) = V_t · cos(θ - 2π/3)
        v_c(t) = V_t · cos(θ + 2π/3)

    Then the Park transform (with rotor angle δ) projects to d-q axes where
    the classical equations are solved.  The current ``I_D + j I_Q`` is the
    network-frame injection returned to the voltage solver.

    Parameters
    ----------
    params : dict
        Machine parameters.  Required keys:
        ``X_d_dash``, ``X_q_dash``, ``Xq``, ``Rs``, ``D``, ``H``.
        Optional: ``omega_B`` (default 2π×50 rad/s).
    voltage_fn : callable, optional
        External voltage oracle ``(t_arr, v_arr) → (V_t, theta)``.
    integrator : str
        ODE integrator (``"diffrax"``, ``"rk4"``, etc.).

    Returns
    -------
    Component
        With ``subkind = ComponentSubkind.EMT_SYNCHRONOUS_MACHINE``.

    State vector
    ------------
    ``[delta, omega, E_d, E_q, P_e, V_t, theta]``  (7 states, same as
    the RMS classical model – the EMT-ness is in the current interface).
    """
    X_d_dash = params["X_d_dash"]
    X_q_dash = params["X_q_dash"]
    Xq = params["Xq"]
    Rs = params["Rs"]
    D = params["D"]
    H = params["H"]
    omega_B = params.get("omega_B", 2.0 * jnp.pi * 50.0)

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

    def current_abc_fn(y: Array, theta_ref: Array) -> Tuple[Array, Array, Array]:
        """Instantaneous abc currents at network reference angle ``theta_ref``.

        Parameters
        ----------
        y : Array
            Component state vector ``[delta, omega, E_d, E_q, P_e, V, theta]``.
        theta_ref : Array
            Network reference angle ``omega_0 * t`` [rad].

        Returns
        -------
        I_a, I_b, I_c : Array
            Peak-value three-phase currents via the Park/network transform.
        """
        I_D, I_Q = current_fn(y)
        return network_dq_to_abc(I_D, I_Q, theta_ref)

    def current_dq_fn(y: Array) -> Tuple[Array, Array]:
        """Component-frame (rotor) d-q currents.

        Returns (I_d, I_q) in the rotor reference frame via the inverse
        rotation ``gamma = delta - π/2``.
        """
        I_D, I_Q = current_fn(y)
        delta = y[0]
        return network_dq_to_component_dq(I_D, I_Q, delta)

    param_vec = jnp.asarray(
        [X_d_dash, X_q_dash, Xq, Rs, D, H, omega_B], dtype=jnp.float64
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
        subkind=ComponentSubkind.EMT_SYNCHRONOUS_MACHINE,
    )


def emt_synchronous_initial_state(
    P: float, Q: float, V: float, theta: float, params: Dict[str, float]
) -> Array:
    """Steady-state for an EMT classical synchronous generator.

    Identical to :func:`synchronous_initial_state` — the steady-state
    operating point does not depend on the EMT/RMS designation.
    """
    from .synchronous import synchronous_initial_state
    return synchronous_initial_state(P, Q, V, theta, params)


def emt_synchronous_generator_transient(
    params: Dict[str, float],
    voltage_fn: Optional[Callable] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,
    y0: Optional[Array] = None,
) -> Component:
    """EMT 4th-order transient synchronous generator with abc interface.

    Wraps :func:`synchronous_generator_transient` (AVR + governor + PSS) but
    tags the component as ``EMT_SYNCHRONOUS_TRANSIENT`` so it participates in
    the EMT co-simulation boundary.

    State vector: ``[delta, omega, E_d, E_q, E_fd, P_m, w_pss, V, theta]``
    (9 states, same as RMS transient model).
    """
    from .synchronous import synchronous_generator_transient, build_transient_params

    params = build_transient_params(params)

    X_d_dash = params["X_d_dash"]
    X_q_dash = params["X_q_dash"]
    Rs = params["Rs"]

    rms_comp = synchronous_generator_transient(
        params,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        subcycles=subcycles,
        dt_macro=dt_macro,
        y0=y0,
    )

    # Patch subkind to EMT variant and attach abc helper via param_vec tag
    # (subkind 13 = EMT_SYNCHRONOUS_TRANSIENT added in base.py)
    return Component(
        kind=rms_comp.kind,
        dynamics=rms_comp.dynamics,
        current_fn=rms_comp.current_fn,
        n_states=rms_comp.n_states,
        voltage_fn=rms_comp.voltage_fn,
        integrator=rms_comp.integrator,
        diffrax_solver=rms_comp.diffrax_solver,
        rtol=rms_comp.rtol,
        atol=rms_comp.atol,
        param_vec=rms_comp.param_vec,
        subkind=ComponentSubkind.EMT_SYNCHRONOUS_TRANSIENT,
        subcycles=rms_comp.subcycles,
        stiff_indices=rms_comp.stiff_indices,
    )


# ── EMT ZIP Load (abc-frame instantaneous power) ─────────────────────────────


def emt_load_zip(
    params: Dict[str, float],
    voltage_fn: Optional[Callable] = None,
    *,
    integrator: str = "rk4",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Component:
    """Instantaneous EMT ZIP load with abc/dq0 current interface.

    The ZIP (constant Impedance / constant current / constant Power) load
    model computes three-phase instantaneous currents at each time step.

    The injected current (into the bus, so **negative = consuming**) is::

        I = (P + jQ) / conj(V)     where  P = P_Z*(V/V0)² + P_I*(V/V0) + P_P
                                           Q = Q_Z*(V/V0)² + Q_I*(V/V0) + Q_P

    The abc interface adds the instantaneous three-phase representation using
    the network reference angle ``θ_ref = ω₀·t``.

    Parameters
    ----------
    params : dict
        Required keys (per-unit):

        ``P0``, ``Q0``
            Rated active/reactive load at reference voltage.
        ``V0``
            Reference voltage (typically 1.0 pu).
        ``a_Z``, ``a_I``, ``a_P``
            Impedance / current / power fractions for *active* power
            (must sum to 1.0, but not enforced — flexibility for modelling).
        ``b_Z``, ``b_I``, ``b_P``
            Same fractions for *reactive* power.

    Returns
    -------
    Component
        Stateless component (2 dummy states: ``[V_bus, theta_bus]``).
        ``subkind = ComponentSubkind.EMT_ZIP_LOAD``.

    Notes
    -----
    As a static load this component has **no dynamics** (zero derivatives).
    The 2-state vector ``[V_bus, theta_bus]`` is kept only so the simulator
    can store the bus state snapshot alongside the load current.
    """
    P0 = params["P0"]
    Q0 = params["Q0"]
    V0 = params.get("V0", 1.0)
    a_Z = params.get("a_Z", 0.0)
    a_I = params.get("a_I", 0.0)
    a_P = params.get("a_P", 1.0)
    b_Z = params.get("b_Z", 0.0)
    b_I = params.get("b_I", 0.0)
    b_P = params.get("b_P", 1.0)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        return jnp.zeros_like(y)

    def current_fn(y: Array) -> Tuple[Array, Array]:
        V, theta = y[-2], y[-1]
        eps = 1e-12
        ratio = V / (V0 + eps)
        P = P0 * (a_Z * ratio**2 + a_I * ratio + a_P)
        Q = Q0 * (b_Z * ratio**2 + b_I * ratio + b_P)
        # Load consumes: inject negative current into bus
        # I* = (P + jQ) / V* where V = V·exp(jθ)
        I_D = (P * jnp.cos(theta) + Q * jnp.sin(theta)) / (V + eps)
        I_Q = (P * jnp.sin(theta) - Q * jnp.cos(theta)) / (V + eps)
        return -I_D, -I_Q

    def current_abc_fn(y: Array, theta_ref: Array) -> Tuple[Array, Array, Array]:
        """Instantaneous three-phase load currents (consuming convention)."""
        I_D, I_Q = current_fn(y)
        return network_dq_to_abc(I_D, I_Q, theta_ref)

    param_vec = jnp.asarray(
        [P0, Q0, V0, a_Z, a_I, a_P, b_Z, b_I, b_P], dtype=jnp.float64
    )
    return Component(
        kind=ComponentKind.STATIC,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=2,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.EMT_ZIP_LOAD,
    )


def emt_load_zip_initial_state(
    V: float, theta: float, params: Dict[str, float]
) -> Array:
    """Initial state for an EMT ZIP load: ``[V_bus, theta_bus]``."""
    return jnp.array([V, theta], dtype=jnp.float64)


# ── EMT GFL Inverter (full LCL + saturation + active damping) ─────────────────


def emt_inverter_gfl(
    params: Dict[str, float],
    voltage_fn: Optional[Callable] = None,
    *,
    integrator: str = "diffrax",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,
    y0: Optional[Array] = None,
) -> Component:
    """EMT grid-following inverter with LCL filter, saturation and active damping.

    Uses :func:`~.equations.inverter_emt_dynamics` which adds:

    * **Voltage saturation** (``Vmax_pu``) — the modulated voltage is clipped
      to the DC-link constraint, with integrator anti-windup.
    * **Current saturation** (``Imax_pu``) — the reference d-q currents are
      scaled to stay within inverter current limits.
    * **Capacitor-current active damping** (``K_ad``) — virtual resistor at
      the LCL resonance frequency to damp oscillations without power loss.

    Parameters
    ----------
    params : dict
        All parameters of :func:`inverter_gfl_lcl` plus:

        ``Vmax_pu`` : float
            Maximum modulated voltage magnitude (pu, default 1.2).
        ``Imax_pu`` : float
            Maximum output current magnitude (pu, default 1.2).
        ``K_ad`` : float
            Active-damping gain (default 0.0 = disabled).

    State vector: ``[i1_d, i1_q, i2_d, i2_q, v_c_d, v_c_q,``
    ``xi_id, xi_iq, delta_pll, xi_pll, V, theta]``  (12 states).

    Returns
    -------
    Component
        With ``subkind = ComponentSubkind.INVERTER_GFL_LCL_EMT``.
    """
    from ..numerics.jacobian_analysis import estimate_subcycles_from_eigenvalues
    from .subcycle_heuristics import estimate_inverter_subcycles

    L1 = params["L1"]
    R1 = params["R1"]
    L2 = params["L2"]
    R2 = params["R2"]
    C = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c
    Kp_i = params["Kp_i"]
    Ki_i = params["Ki_i"]
    Kp_pll = params["Kp_pll"]
    Ki_pll = params["Ki_pll"]
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * jnp.pi * f_base
    Id_ref = params.get("Id_ref", 0.0)
    Iq_ref = params.get("Iq_ref", 0.0)
    omega_deviation_max = params.get("omega_deviation_max", 0.15)
    Vmax_pu = params.get("Vmax_pu", 1.2)
    Imax_pu = params.get("Imax_pu", 1.2)
    K_ad = params.get("K_ad", 0.0)

    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        if y0 is not None:
            def _inv_emt_dyn_np(t, y):
                import numpy as _np
                y = _np.asarray(y, dtype=_np.float64)
                V_t = y[-2]
                return _np.asarray(
                    inverter_emt_dynamics(
                        y, V_t,
                        L1, R1, L2, R2, C, G_c,
                        Kp_i, Ki_i, Kp_pll, Ki_pll,
                        omega_base, Id_ref, Iq_ref, omega_deviation_max,
                        Vmax_pu, Imax_pu, K_ad,
                    ),
                    dtype=_np.float64,
                )
            subcycles = estimate_subcycles_from_eigenvalues(
                _inv_emt_dyn_np, y0, dt_macro,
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
        V0, th0 = y[-2], y[-1]
        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0
        return inverter_emt_dynamics(
            y, V_t,
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref, Iq_ref, omega_deviation_max,
            Vmax_pu, Imax_pu, K_ad,
        )

    def current_fn(y: Array) -> Tuple[Array, Array]:
        """Network-frame (D-Q) injection."""
        i2_d, i2_q = y[2], y[3]
        delta_pll = y[8]
        theta = y[-1]
        I = (i2_d - 1j * i2_q) * jnp.exp(1j * (theta + delta_pll))
        return I.real, I.imag

    def current_abc_fn(y: Array, theta_ref: Array) -> Tuple[Array, Array, Array]:
        """Instantaneous abc output currents of the EMT inverter."""
        I_D, I_Q = current_fn(y)
        return network_dq_to_abc(I_D, I_Q, theta_ref)

    param_vec = jnp.asarray(
        [L1, R1, L2, R2, C, G_c,
         Kp_i, Ki_i, Kp_pll, Ki_pll,
         omega_base, Id_ref, Iq_ref, omega_deviation_max,
         Vmax_pu, Imax_pu, K_ad],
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


def emt_inverter_gfl_steady_state(
    P_pu: float, Q_pu: float, V_bus: float, theta_bus: float,
    params: Dict[str, float],
) -> Tuple[Array, Dict[str, float]]:
    """Steady-state for the EMT GFL inverter.

    Identical to :func:`inverter_gfl_lcl_steady_state` — the steady-state
    operating point does not depend on the saturation/active-damping additions.
    """
    from .inverter import inverter_gfl_lcl_steady_state
    return inverter_gfl_lcl_steady_state(P_pu, Q_pu, V_bus, theta_bus, params)
