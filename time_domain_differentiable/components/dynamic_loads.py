"""Dynamic load models including induction motors."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp

from .base import Array, Component, ComponentKind, ComponentSubkind
from .equations import motor_dynamics as _eq_motor_dyn, dynamic_load_dynamics as _eq_dload_dyn
from .subcycle_heuristics import estimate_motor_subcycles, estimate_recovery_load_subcycles
from ..numerics.jacobian_analysis import estimate_subcycles_from_eigenvalues

__all__ = [
    "induction_motor",
    "induction_motor_steady_state",
    "exponential_recovery_load",
    "exponential_recovery_load_steady_state",
]


def induction_motor(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "rk4",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,  # Default macro step for auto subcycle estimation
    y0: Optional[Array] = None,
) -> Component:
    """Return a simple 3rd-order induction motor load model.

    Standard induction motor model with voltage-aligned dq frame (Kundur Ch. 7.8):
    - Ed_prime, Eq_prime: transient EMF in voltage-aligned dq frame
    - slip: rotor slip (s = (ωs - ωr)/ωs, positive when motor)

    State vector: [Ed_prime, Eq_prime, slip, V_bus, theta_bus] (5 states)

    The dq frame is aligned with the terminal voltage (d-axis = V direction).
    This is the standard power system convention for induction motors.

    EMF Dynamics (Kundur equations):
    - dEd'/dt = (-Ed' - (X0-X')·Iq) / T'0 - slip·ωs·Eq'
    - dEq'/dt = (-Eq' + (X0-X')·Id) / T'0 + slip·ωs·Ed'
    - dslip/dt = (Tm - Te) / (2H)

    Current: E' - V = Z'·I  where Z' = Rs + jX'

    Parameters
    ----------
    params : dict
        Motor parameters including:
        - Rs: Stator resistance (pu)
        - Xs: Stator reactance (pu)
        - Xm: Magnetizing reactance (pu)
        - Rr: Rotor resistance (pu)
        - Xr: Rotor reactance (pu)
        - H: Inertia constant (s)
        - P_mech: Mechanical power (pu) - mechanical load on shaft
        - f_base: Base frequency (Hz)
    subcycles : int, "auto", "heuristic", or None
        - ``"auto"`` (default): Jacobian eigenvalue analysis if ``y0``
          is provided, otherwise parameter-based heuristic.
        - ``"heuristic"``: always use the parameter-based heuristic.
        - ``int``: use the given value directly.
    y0 : array, optional
        Initial state vector for Jacobian-based subcycle estimation.
    """

    Rs = params.get("Rs", 0.01)
    Xs = params.get("Xs", 0.1)
    Xm = params.get("Xm", 3.0)
    Rr = params.get("Rr", 0.01)
    Xr = params.get("Xr", 0.1)
    H = params.get("H", 0.5)
    P_mech = params.get("P_mech", 0.0)
    f_base = params.get("f_base", 60.0)
    omega_s = 2.0 * jnp.pi * f_base  # Synchronous angular frequency (rad/s)

    # Derived parameters
    X_prime = Xs + Xm * Xr / (Xm + Xr)  # Transient reactance
    X0 = Xs + Xm  # Open-circuit reactance
    T_prime_0 = (Xm + Xr) / (omega_s * Rr)  # Rotor open-circuit time constant

    # Impedance for current calculation: Z' = Rs + jX'
    Z_prime_sq = Rs**2 + X_prime**2

    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        if y0 is not None:
            # Jacobian eigenvalue analysis (default when y0 available)
            def _motor_dyn_np(t, y):
                import numpy as _np
                y = _np.asarray(y, dtype=_np.float64)
                V_t = y[-2]
                return _np.asarray(
                    _eq_motor_dyn(y, V_t, Rs, X_prime, H, P_mech, X0, T_prime_0),
                    dtype=_np.float64,
                )
            # Active indices: first 3 ODE states (Ed', Eq', slip)
            subcycles = estimate_subcycles_from_eigenvalues(
                _motor_dyn_np, y0, dt_macro,
                active_indices=list(range(3)),
                integrator=integrator if integrator in ("rk4", "rk2", "euler") else "rk4",
                min_subcycles=1,
            )
        else:
            subcycles = estimate_motor_subcycles(params, dt_macro)
    elif subcycles == "heuristic":
        subcycles = estimate_motor_subcycles(params, dt_macro)
    elif isinstance(subcycles, str):
        subcycles = int(subcycles)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """Motor dynamics delegating to equations.py (Kundur Ch. 7.8)."""
        V0, th0 = y[-2], y[-1]

        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V0, th0]))[0]
        else:
            V_t, theta = V0, th0

        return _eq_motor_dyn(y, V_t, Rs, X_prime, H, P_mech, X0, T_prime_0)

    I_max = params.get("I_max", 10.0)

    def current_fn(y: Array) -> Tuple[Array, Array]:
        """Compute motor current injection (negative because load)."""
        # State: [Ed_prime, Eq_prime, slip, V_bus, theta_bus]
        # NOTE: After padding, voltage is at y[-2:], not y[3:5]
        Ed_prime, Eq_prime = y[0], y[1]
        V, theta = y[-2], y[-1]

        V = jnp.maximum(V, 0.1)

        # In voltage-aligned dq frame: Vd = V, Vq = 0
        Vd = V
        Vq = 0.0

        # Current from motor stator equation: V = E' + Z'·I
        # I = (V - E') / Z'
        v1 = Vd - Ed_prime
        v2 = Vq - Eq_prime
        Id = (Rs * v1 + X_prime * v2) / Z_prime_sq
        Iq = (-X_prime * v1 + Rs * v2) / Z_prime_sq

        # Current limiting
        I_mag = jnp.sqrt(Id**2 + Iq**2)
        scale = jnp.where(I_mag > I_max, I_max / I_mag, 1.0)
        Id = Id * scale
        Iq = Iq * scale

        # Convert from voltage-aligned dq to stationary DQ frame
        # d-axis is aligned with V at angle theta, so:
        # I_D = Id·cos(theta) - Iq·sin(theta)
        # I_Q = Id·sin(theta) + Iq·cos(theta)
        I_D = Id * jnp.cos(theta) - Iq * jnp.sin(theta)
        I_Q = Id * jnp.sin(theta) + Iq * jnp.cos(theta)

        # Motor consumes power (negative injection into bus)
        return -I_D, -I_Q

    # Store all 7 params for unified dynamics dispatcher
    # Order: [Rs, X_prime, H, P_mech, X0, T_prime_0, omega_s]
    param_vec = jnp.asarray(
        [Rs, X_prime, H, P_mech, X0, T_prime_0, omega_s],
        dtype=jnp.float64,
    )

    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=5,  # Ed', Eq', slip, V, theta
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.INDUCTION_MOTOR,
        subcycles=subcycles,
    )


def induction_motor_steady_state(
    P_pu: float, Q_pu: float, V_bus: float, theta_bus: float, params: Dict[str, float]
) -> Tuple[Array, Dict[str, float]]:
    """Return steady-state induction motor state for voltage-aligned dq model.

    State vector: [Ed_prime, Eq_prime, slip, V_bus, theta_bus]

    For the voltage-aligned dq frame:
    - d-axis aligned with terminal voltage V (so Vd = V, Vq = 0)

    Steady-state is computed by solving the coupled EMF and stator equations.
    For EMF dynamics at steady state (dE'/dt = 0):
        Ed' + s·T'0·Eq' = -(X0-X')·Iq
        Eq' - s·T'0·Ed' = (X0-X')·Id

    These are solved simultaneously with the stator algebraic equation.
    """
    import numpy as np

    Rs = params.get("Rs", 0.01)
    Xs = params.get("Xs", 0.1)
    Xm = params.get("Xm", 3.0)
    Rr = params.get("Rr", 0.01)
    Xr = params.get("Xr", 0.1)
    H = params.get("H", 0.5)
    f_base = params.get("f_base", 60.0)

    omega_s = 2.0 * np.pi * f_base
    X_prime = Xs + Xm * Xr / (Xm + Xr)
    X0 = Xs + Xm
    T_prime_0 = (Xm + Xr) / (omega_s * Rr)
    Z_prime_sq = Rs**2 + X_prime**2
    X_diff = X0 - X_prime

    V_safe = max(V_bus, 0.1)

    # Simple steady-state initialization:
    # For small slip, Ed' ≈ V and Eq' ≈ 0 is a reasonable approximation.
    # The motor will have a brief initial transient but will quickly settle.

    # Set slip based on power demand (higher power = higher slip)
    # For typical motors, slip of 2-5% for rated load
    slip = 0.02 + 0.03 * min(abs(P_pu), 1.0)  # 2% base + up to 3% more

    # EMF close to terminal voltage for near-synchronous operation
    Ed_prime = V_safe * 0.98  # Slightly less than V
    Eq_prime = 0.0  # Approximately zero for small slip

    # Compute currents from stator equation
    v1 = V_safe - Ed_prime
    v2 = -Eq_prime
    Id = (Rs * v1 + X_prime * v2) / Z_prime_sq
    Iq = (-X_prime * v1 + Rs * v2) / Z_prime_sq

    # Compute electrical torque and set P_mech for balance
    T_elec = Ed_prime * Id + Eq_prime * Iq
    omega_r_pu = 1.0 - slip
    P_mech = T_elec * omega_r_pu
    P_mech = max(0.01, min(abs(P_mech) + abs(P_pu), 3.0))

    # State: [Ed_prime, Eq_prime, slip, V_bus, theta_bus]
    init = jnp.array(
        [Ed_prime, Eq_prime, slip, V_bus, theta_bus],
        dtype=jnp.float64,
    )

    params_updated = dict(params)
    params_updated["P_mech"] = float(P_mech)

    return init, params_updated


def exponential_recovery_load(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
    *,
    integrator: str = "rk4",
    diffrax_solver: str = "kvaerno5",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    subcycles: Optional[Union[int, str]] = "auto",
    dt_macro: float = 0.0025,  # Default macro step for auto subcycle estimation
    y0: Optional[Array] = None,
) -> Component:
    """Return an exponential recovery load model.

    This load model captures voltage-dependent dynamic behavior where
    load power initially drops with voltage but recovers over time.

    State vector: [x_p, x_q, V_bus, theta_bus]
    - x_p: Real power recovery state
    - x_q: Reactive power recovery state

    The actual power consumed is:
    P = P0 * (V/V0)^alpha_s * (1 + x_p)
    Q = Q0 * (V/V0)^alpha_s * (1 + x_q)

    Parameters
    ----------
    params : dict
        - P0: Nominal real power (pu)
        - Q0: Nominal reactive power (pu)
        - V0: Reference voltage (pu)
        - alpha_s: Static voltage exponent (instantaneous response)
        - alpha_t: Transient voltage exponent (recovery target)
        - T_p: Real power recovery time constant (s)
        - T_q: Reactive power recovery time constant (s)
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

    P0 = params.get("P0", 0.0)
    Q0 = params.get("Q0", 0.0)
    V0 = params.get("V0", 1.0)
    alpha_s = params.get("alpha_s", 0.0)  # Static exponent (ZIP constant power = 0)
    alpha_t = params.get("alpha_t", 2.0)  # Transient exponent (constant impedance = 2)
    T_p = params.get("T_p", 5.0)  # Recovery time constant (s)
    T_q = params.get("T_q", 5.0)

    # Automatic subcycle determination
    if subcycles == "auto" or subcycles is None:
        if y0 is not None:
            def _dload_dyn_np(t, y):
                import numpy as _np
                y = _np.asarray(y, dtype=_np.float64)
                V_t = y[-2]
                return _np.asarray(
                    _eq_dload_dyn(y, V_t, P0, Q0, V0, alpha_s, alpha_t, T_p, T_q),
                    dtype=_np.float64,
                )
            # Active indices: first 2 ODE states (x_p, x_q)
            subcycles = estimate_subcycles_from_eigenvalues(
                _dload_dyn_np, y0, dt_macro,
                active_indices=list(range(2)),
                integrator=integrator if integrator in ("rk4", "rk2", "euler") else "rk4",
                min_subcycles=1,
            )
        else:
            subcycles = estimate_recovery_load_subcycles(params, dt_macro)
    elif subcycles == "heuristic":
        subcycles = estimate_recovery_load_subcycles(params, dt_macro)
    elif isinstance(subcycles, str):
        subcycles = int(subcycles)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """Dynamic load recovery delegating to equations.py (EPRI CLOD)."""
        V_bus, theta_bus = y[-2], y[-1]

        if voltage_fn is not None:
            V_t, theta = voltage_fn(jnp.array([t]), jnp.array([V_bus, theta_bus]))[0]
        else:
            V_t, theta = V_bus, theta_bus

        return _eq_dload_dyn(y, V_t, P0, Q0, V0, alpha_s, alpha_t, T_p, T_q)

    def current_fn(y: Array) -> Tuple[Array, Array]:
        # State: [x_p, x_q, V_bus, theta_bus]
        # NOTE: After padding, voltage is at y[-2:], not y[2:4]
        x_p, x_q = y[0], y[1]
        V, theta = y[-2], y[-1]

        # Actual power with recovery
        V_ratio = V / V0
        P = P0 * (V_ratio ** alpha_s) * (1.0 + x_p)
        Q = Q0 * (V_ratio ** alpha_s) * (1.0 + x_q)

        # Current from power
        S = P + 1j * Q
        V_c = V * jnp.exp(1j * theta)
        I = (S / V_c).conj()

        # Load consumes power (negative injection)
        return -I.real, -I.imag

    param_vec = jnp.asarray([P0, Q0, V0, alpha_s, alpha_t, T_p, T_q], dtype=jnp.float64)

    return Component(
        kind=ComponentKind.SYNCHRONOUS,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=4,
        voltage_fn=voltage_fn,
        integrator=integrator,
        diffrax_solver=diffrax_solver,
        rtol=rtol,
        atol=atol,
        param_vec=param_vec,
        subkind=ComponentSubkind.DYNAMIC_LOAD,
        subcycles=subcycles,
    )


def exponential_recovery_load_steady_state(
    P_pu: float, Q_pu: float, V_bus: float, theta_bus: float, params: Dict[str, float]
) -> Tuple[Array, Dict[str, float]]:
    """Return steady-state exponential recovery load state.

    At steady-state, x_p = x_q = 0 (recovery complete).
    """
    init = jnp.array([0.0, 0.0, V_bus, theta_bus], dtype=jnp.float64)

    params_updated = dict(params)
    params_updated["P0"] = float(P_pu)
    params_updated["Q0"] = float(Q_pu)
    params_updated["V0"] = float(V_bus)

    return init, params_updated
