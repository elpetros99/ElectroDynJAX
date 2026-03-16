"""Core physics equations for power system components.

This module is the **single source of truth** for all component dynamics
and current injection formulas.  Both the per-component closures in
``components/synchronous.py`` (etc.) and the batched / vmap paths in
``network/__init__.py`` should delegate here.

All functions are pure and JAX-traceable (no side effects, no Python
control flow on array values).

Convention
---------
* ``V_t, theta`` – bus voltage magnitude and angle.
* ``delta``      – rotor angle (rad).
* ``omega``      – rotor speed deviation (p.u., 0 at synchronous speed).
* ``E_d, E_q``   – d/q-axis transient voltages.
* Currents are returned in the network (D-Q) reference frame.

Vectorized wrappers
-------------------
Functions suffixed with ``_vec`` accept ``(t, y, param_vec, v_bus)`` and
are designed for ``jax.vmap`` dispatch in ``network/__init__.py``.

Batched matrix wrappers
-----------------------
Functions suffixed with ``_mat`` accept batched (N, ...) arrays and
compute dynamics for all N components simultaneously using matrix ops.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jnp.ndarray


# ── Synchronous generator: shared current computation ────────────────────────


def sync_dq_currents(
    delta: Array, E_d: Array, E_q: Array,
    V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array]:
    """Compute d-q axis currents from generator state and bus voltage.

    Returns (I_d, I_q) in the rotor reference frame.
    """
    det = Rs * Rs + X_d_dash * X_q_dash
    v1 = E_d - V_t * jnp.sin(delta - theta)
    v2 = E_q - V_t * jnp.cos(delta - theta)
    I_d = (Rs * v1 + X_q_dash * v2) / det
    I_q = (-X_d_dash * v1 + Rs * v2) / det
    return I_d, I_q


def sync_electrical_power(
    E_d: Array, E_q: Array, I_d: Array, I_q: Array,
    X_d_dash: Array, X_q_dash: Array,
) -> Array:
    """Electrical power including reluctance torque."""
    return E_d * I_d + E_q * I_q + (X_q_dash - X_d_dash) * I_d * I_q


def sync_dq_to_network(
    I_d: Array, I_q: Array, delta: Array,
) -> tuple[Array, Array]:
    """Transform d-q currents to the network (D-Q) frame."""
    gamma = delta - jnp.pi / 2.0
    I_D = I_d * jnp.cos(gamma) - I_q * jnp.sin(gamma)
    I_Q = I_d * jnp.sin(gamma) + I_q * jnp.cos(gamma)
    return I_D, I_Q


# ── Classic synchronous generator ────────────────────────────────────────────


def sync_classic_dynamics(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
    H: Array, D: Array, omega_B: Array,
) -> Array:
    """RHS of the classic synchronous generator ODE.

    States: [delta, omega, E_d, E_q, P_m, V, theta]
    Only delta and omega evolve; E_d, E_q, P_m are held constant.
    """
    delta, omega = y[0], y[1]
    E_d, E_q, P_m = y[2], y[3], y[4]

    I_d, I_q = sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)
    P_e = sync_electrical_power(E_d, E_q, I_d, I_q, X_d_dash, X_q_dash)

    ddelta = omega
    domega = (omega_B / (2.0 * H)) * (P_m - P_e - D * omega)

    # Matrix format: single scatter with indices
    n = y.shape[0]
    derivs = jnp.array([ddelta, domega])
    return jnp.zeros(n, dtype=y.dtype).at[:2].set(derivs)


def sync_classic_currents(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of a classic synchronous generator."""
    delta, E_d, E_q = y[0], y[2], y[3]
    I_d, I_q = sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)
    return sync_dq_to_network(I_d, I_q, delta)


def sync_classic_currents_dq(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array]:
    """d-q axis currents of a classic synchronous generator (rotor frame).

    Returns (I_d, I_q) in the rotor reference frame aligned with rotor angle delta.
    This is the native representation before transformation to the network frame.
    """
    delta, E_d, E_q = y[0], y[2], y[3]
    return sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)


def sync_classic_currents_dq0(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array, Array]:
    """dq0 currents of a classic synchronous generator (rotor frame + zero sequence).

    Returns (I_d, I_q, I_0) where I_0 = 0 for balanced operation.
    """
    I_d, I_q = sync_classic_currents_dq(y, V_t, theta, X_d_dash, X_q_dash, Rs)
    return I_d, I_q, jnp.zeros_like(I_d)


def sync_classic_currents_abc(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Instantaneous three-phase abc currents of a classic synchronous generator.

    Parameters
    ----------
    y : Array
        State vector [delta, omega, E_d, E_q, P_m, V, theta].
    V_t, theta : Array
        Bus voltage magnitude and angle.
    X_d_dash, X_q_dash, Rs : Array
        Generator parameters.
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase currents.
    """
    from .transforms import network_dq_to_abc
    I_D, I_Q = sync_classic_currents(y, V_t, theta, X_d_dash, X_q_dash, Rs)
    return network_dq_to_abc(I_D, I_Q, theta_ref)


# ── Transient synchronous generator ─────────────────────────────────────────


def sync_transient_dynamics(
    y: Array, V_t: Array, theta: Array,
    X_d: Array, X_q: Array, X_d_dash: Array, X_q_dash: Array, Rs: Array,
    H: Array, D: Array, omega_B: Array,
    T_d0_dash: Array, T_q0_dash: Array,
    K_A: Array, T_A: Array, V_ref: Array,
    T_gov: Array, R_gov: Array, P_m_ref: Array,
    K_pss: Array, T_w: Array,
) -> Array:
    """RHS of the transient synchronous generator ODE (9 states + V, theta).

    States: [delta, omega, E_d, E_q, E_fd, P_m, x_pss, V, theta]
    """
    delta, omega = y[0], y[1]
    E_d, E_q = y[2], y[3]
    E_fd, P_m, x_pss = y[4], y[5], y[6]

    I_d, I_q = sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)
    P_e = sync_electrical_power(E_d, E_q, I_d, I_q, X_d_dash, X_q_dash)

    ddelta = omega
    domega = (omega_B / (2.0 * H)) * (P_m - P_e - D * omega)
    dE_d = ((X_q - X_q_dash) * I_q - E_d) / T_q0_dash
    dE_q = (E_fd - E_q - (X_d - X_d_dash) * I_d) / T_d0_dash

    dx_pss = (omega - x_pss) / T_w
    V_pss = K_pss * x_pss
    dE_fd = (K_A * (V_ref - V_t + V_pss) - E_fd) / T_A
    dP_m = (P_m_ref - P_m - R_gov * omega) / T_gov

    # Matrix format: single vector construction
    n = y.shape[0]
    derivs = jnp.array([ddelta, domega, dE_d, dE_q, dE_fd, dP_m, dx_pss])
    return jnp.zeros(n, dtype=y.dtype).at[:7].set(derivs)


# ── Batched transient synchronous generator (matrix format) ──────────────────


def sync_transient_dynamics_mat(
    y_batch: Array, V_t: Array, theta: Array,
    X_d: Array, X_q: Array, X_d_dash: Array, X_q_dash: Array, Rs: Array,
    H: Array, D: Array, omega_B: Array,
    T_d0_dash: Array, T_q0_dash: Array,
    K_A: Array, T_A: Array, V_ref: Array,
    T_gov: Array, R_gov: Array, P_m_ref: Array,
    K_pss: Array, T_w: Array,
) -> Array:
    """Batched transient synchronous dynamics using pure matrix operations.

    All inputs are (N,) vectors (one element per generator).
    y_batch is (N, state_len).

    Returns (N, state_len) derivatives.
    """
    delta = y_batch[:, 0]
    omega = y_batch[:, 1]
    E_d = y_batch[:, 2]
    E_q = y_batch[:, 3]
    E_fd = y_batch[:, 4]
    P_m = y_batch[:, 5]
    x_pss = y_batch[:, 6]

    # Batched d-q currents via matrix ops
    det = Rs * Rs + X_d_dash * X_q_dash  # (N,)
    angle_diff = delta - theta  # (N,)
    v1 = E_d - V_t * jnp.sin(angle_diff)  # (N,)
    v2 = E_q - V_t * jnp.cos(angle_diff)  # (N,)
    I_d = (Rs * v1 + X_q_dash * v2) / det  # (N,)
    I_q = (-X_d_dash * v1 + Rs * v2) / det  # (N,)

    # Electrical power
    P_e = E_d * I_d + E_q * I_q + (X_q_dash - X_d_dash) * I_d * I_q  # (N,)

    # All derivatives computed as (N,) vectors
    ddelta = omega
    domega = (omega_B / (2.0 * H)) * (P_m - P_e - D * omega)
    dE_d = ((X_q - X_q_dash) * I_q - E_d) / T_q0_dash
    dE_q = (E_fd - E_q - (X_d - X_d_dash) * I_d) / T_d0_dash
    dx_pss = (omega - x_pss) / T_w
    V_pss = K_pss * x_pss
    dE_fd = (K_A * (V_ref - V_t + V_pss) - E_fd) / T_A
    dP_m = (P_m_ref - P_m - R_gov * omega) / T_gov

    # Stack into (N, 7) then pad to (N, state_len)
    dy_active = jnp.stack([ddelta, domega, dE_d, dE_q, dE_fd, dP_m, dx_pss], axis=-1)  # (N, 7)
    n_pad = y_batch.shape[1] - 7
    if n_pad > 0:
        padding = jnp.zeros((y_batch.shape[0], n_pad), dtype=y_batch.dtype)
        return jnp.concatenate([dy_active, padding], axis=-1)
    return dy_active


def sync_classic_dynamics_mat(
    y_batch: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
    H: Array, D: Array, omega_B: Array,
) -> Array:
    """Batched classic synchronous dynamics using pure matrix operations.

    All inputs are (N,) vectors. y_batch is (N, state_len).
    Returns (N, state_len) derivatives.
    """
    delta = y_batch[:, 0]
    omega = y_batch[:, 1]
    E_d = y_batch[:, 2]
    E_q = y_batch[:, 3]
    P_m = y_batch[:, 4]

    det = Rs * Rs + X_d_dash * X_q_dash
    angle_diff = delta - theta
    v1 = E_d - V_t * jnp.sin(angle_diff)
    v2 = E_q - V_t * jnp.cos(angle_diff)
    I_d = (Rs * v1 + X_q_dash * v2) / det
    I_q = (-X_d_dash * v1 + Rs * v2) / det
    P_e = E_d * I_d + E_q * I_q + (X_q_dash - X_d_dash) * I_d * I_q

    ddelta = omega
    domega = (omega_B / (2.0 * H)) * (P_m - P_e - D * omega)

    dy_active = jnp.stack([ddelta, domega], axis=-1)  # (N, 2)
    n_pad = y_batch.shape[1] - 2
    if n_pad > 0:
        padding = jnp.zeros((y_batch.shape[0], n_pad), dtype=y_batch.dtype)
        return jnp.concatenate([dy_active, padding], axis=-1)
    return dy_active


# ── Induction motor ──────────────────────────────────────────────────────────


def motor_currents(
    Ed_prime: Array, Eq_prime: Array,
    V_t: Array, theta: Array,
    Rs: Array, X_prime: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of an induction motor (consumes power)."""
    Z_sq = Rs ** 2 + X_prime ** 2
    v1 = Ed_prime - V_t
    v2 = Eq_prime
    Id = (Rs * v1 + X_prime * v2) / Z_sq
    Iq = (-X_prime * v1 + Rs * v2) / Z_sq
    I_D = Id * jnp.cos(theta) - Iq * jnp.sin(theta)
    I_Q = Id * jnp.sin(theta) + Iq * jnp.cos(theta)
    return -I_D, -I_Q  # negative: motor consumes


def motor_dynamics(
    y: Array, V_t: Array,
    Rs: Array, X_prime: Array, H: Array,
    P_mech: Array, X0: Array, T_prime_0: Array,
) -> Array:
    """Induction motor dynamics (Kundur Ch. 7.8).

    States: [Ed_prime, Eq_prime, slip, ...]
    Only the first 3 states evolve.
    """
    Ed_prime = jnp.clip(y[0], -3.0, 3.0)
    Eq_prime = jnp.clip(y[1], -3.0, 3.0)
    slip = jnp.clip(y[2], -0.1, 0.5)

    V_motor = jnp.maximum(V_t, 0.1)

    Z_sq = Rs ** 2 + X_prime ** 2
    v1 = V_motor - Ed_prime
    v2 = -Eq_prime
    Id = (Rs * v1 + X_prime * v2) / Z_sq
    Iq = (-X_prime * v1 + Rs * v2) / Z_sq

    I_mag = jnp.sqrt(Id ** 2 + Iq ** 2)
    scale = jnp.where(I_mag > 10.0, 10.0 / I_mag, 1.0)
    Id = Id * scale
    Iq = Iq * scale

    T_elec = Ed_prime * Id + Eq_prime * Iq
    omega_r_pu = 1.0 - slip
    T_mech_val = P_mech / jnp.maximum(omega_r_pu, 0.2)

    d_slip = (T_mech_val - T_elec) / (2.0 * H)
    d_slip = jnp.where(slip > 0.4, jnp.minimum(d_slip, 0.0), d_slip)
    d_slip = jnp.where(slip < -0.05, jnp.maximum(d_slip, 0.0), d_slip)

    d_Ed = (-Ed_prime - (X0 - X_prime) * Iq) / T_prime_0 - slip * Eq_prime
    d_Eq = (-Eq_prime + (X0 - X_prime) * Id) / T_prime_0 + slip * Ed_prime

    # Matrix format: single scatter
    n = y.shape[0]
    derivs = jnp.array([d_Ed, d_Eq, d_slip])
    return jnp.zeros(n, dtype=y.dtype).at[:3].set(derivs)


# ── Static load ──────────────────────────────────────────────────────────────


def static_load_currents(
    P: Array, Q: Array, V: Array, theta: Array,
    V_ref: Array, alpha: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of a static (ZIP) load."""
    S = P + 1j * Q
    scale = (V / V_ref) ** alpha
    V_c = V * jnp.exp(1j * theta)
    I_load = (S * scale / V_c).conj()
    return -I_load.real, -I_load.imag


# ── Dynamic (exponential recovery) load ─────────────────────────────────────


def dynamic_load_currents(
    x_p: Array, x_q: Array,
    V: Array, theta: Array,
    P0: Array, Q0: Array, V0: Array, alpha_s: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of an exponential recovery load."""
    V_ratio = V / V0
    P = P0 * (V_ratio ** alpha_s) * (1.0 + x_p)
    Q = Q0 * (V_ratio ** alpha_s) * (1.0 + x_q)

    S = P + 1j * Q
    V_c = V * jnp.exp(1j * theta)
    I_load = (S / V_c).conj()
    return -I_load.real, -I_load.imag


def dynamic_load_dynamics(
    y: Array, V_t: Array,
    P0: Array, Q0: Array, V0: Array,
    alpha_s: Array, alpha_t: Array,
    T_p: Array, T_q: Array,
) -> Array:
    """Exponential recovery load dynamics (EPRI CLOD formulation).

    States: [x_p, x_q, ...]
    Only the first 2 states evolve.
    """
    x_p, x_q = y[0], y[1]

    V = jnp.maximum(V_t, 0.1)
    V_ratio = V / V0

    P_s = V_ratio ** alpha_s
    P_t = V_ratio ** alpha_t

    dx_p = (P_s - P_t - x_p * P_s) / T_p
    dx_q = (P_s - P_t - x_q * P_s) / T_q

    # Matrix format: single scatter
    n = y.shape[0]
    derivs = jnp.array([dx_p, dx_q])
    return jnp.zeros(n, dtype=y.dtype).at[:2].set(derivs)


# ── Inverter (averaged GFL) ─────────────────────────────────────────────────


def inverter_avg_currents(
    i_d: Array, i_q: Array, delta_pll: Array, theta: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of an averaged GFL inverter."""
    phi = theta + delta_pll
    I_D = i_d * jnp.cos(phi) - i_q * jnp.sin(phi)
    I_Q = i_d * jnp.sin(phi) + i_q * jnp.cos(phi)
    return I_D, I_Q


def inverter_avg_dynamics(
    y: Array, V_t: Array, theta: Array,
    omega_base: Array, T_i: Array,
    Kp_P: Array, Ki_P: Array, Kp_Q: Array, Ki_Q: Array,
    P_ref: Array, Q_ref: Array,
    D_omega: Array, D_V: Array, V_ref: Array,
    use_pll: Array, Kp_pll: Array, Ki_pll: Array, omega_dev_max: Array,
    Imax_pu: Array, aw_freeze: Array,
) -> Array:
    """Averaged GFL inverter dynamics with PLL + P/Q outer loop.

    States: [i_d, i_q, xi_P, xi_Q, delta_pll, xi_pll, ...]
    Only the first 6 states evolve.
    """
    eps = 1e-12
    i_d, i_q = y[0], y[1]
    xi_P, xi_Q = y[2], y[3]
    delta_pll, xi_pll = y[4], y[5]

    # PLL
    v_q = -V_t * jnp.sin(delta_pll)
    omega_raw = omega_base + Kp_pll * v_q + Ki_pll * xi_pll
    omega_min = omega_base * (1.0 - omega_dev_max)
    omega_max = omega_base * (1.0 + omega_dev_max)
    omega_hat = jnp.clip(omega_raw, omega_min, omega_max)

    d_delta = jnp.where(use_pll > 0.5, omega_hat - omega_base, 0.0)
    pll_sat = (omega_raw < omega_min) | (omega_raw > omega_max)
    d_xi_pll = jnp.where(use_pll > 0.5, jnp.where(pll_sat, 0.0, v_q), 0.0)

    # Measured power
    phi = theta + delta_pll
    I_D = i_d * jnp.cos(phi) - i_q * jnp.sin(phi)
    I_Q = i_d * jnp.sin(phi) + i_q * jnp.cos(phi)
    V_cplx = V_t * (jnp.cos(theta) + 1j * jnp.sin(theta))
    I_cplx = I_D + 1j * I_Q
    S = V_cplx * jnp.conj(I_cplx)
    P_meas, Q_meas = S.real, S.imag

    P_ref_droop = P_ref - D_omega * (omega_hat - omega_base)
    Q_ref_droop = Q_ref + D_V * (V_ref - V_t)

    eP = P_ref_droop - P_meas
    eQ = Q_ref_droop - Q_meas

    Vsafe = jnp.maximum(V_t, 0.05)
    i_d_ref = (P_ref_droop / Vsafe) + Kp_P * eP + Ki_P * xi_P
    i_q_ref = (-Q_ref_droop / Vsafe) + Kp_Q * eQ + Ki_Q * xi_Q

    I_mag = jnp.sqrt(i_d_ref ** 2 + i_q_ref ** 2) + eps
    sI = jnp.where(Imax_pu > 0.0, jnp.minimum(1.0, Imax_pu / I_mag), 1.0)
    i_d_ref_lim = i_d_ref * sI
    i_q_ref_lim = i_q_ref * sI
    at_limit = sI < 1.0

    d_xi_P = jnp.where((aw_freeze > 0.5) & at_limit, 0.0, eP)
    d_xi_Q = jnp.where((aw_freeze > 0.5) & at_limit, 0.0, eQ)

    di_d = (i_d_ref_lim - i_d) / T_i
    di_q = (i_q_ref_lim - i_q) / T_i

    # Matrix format: single scatter
    n = y.shape[0]
    derivs = jnp.array([di_d, di_q, d_xi_P, d_xi_Q, d_delta, d_xi_pll])
    return jnp.zeros(n, dtype=y.dtype).at[:6].set(derivs)


# ── Inverter (EMT / LCL) ────────────────────────────────────────────────────


def inverter_gfl_currents(
    i2_d: Array, i2_q: Array, delta_pll: Array, theta: Array,
) -> tuple[Array, Array]:
    """Network-frame current injection of a GFL inverter (LCL / EMT)."""
    theta_pll = theta + delta_pll
    I_inv = (i2_d - 1j * i2_q) * jnp.exp(1j * theta_pll)
    return I_inv.real, I_inv.imag


def _pll_dynamics(
    delta_pll: Array, xi_pll: Array, V_t: Array,
    omega_base: Array, Kp_pll: Array, Ki_pll: Array,
    omega_dev_max: Array,
) -> tuple[Array, Array, Array]:
    """Shared PLL dynamics for GFL and EMT inverters.

    Returns (d_delta_pll, d_xi_pll, omega_pu).
    """
    v_g_q = -V_t * jnp.sin(delta_pll)
    omega_raw = omega_base + Kp_pll * v_g_q + Ki_pll * xi_pll
    omega_min = omega_base * (1.0 - omega_dev_max)
    omega_max = omega_base * (1.0 + omega_dev_max)
    omega_pll = jnp.clip(omega_raw, omega_min, omega_max)

    d_delta = omega_pll - omega_base
    pll_at_limit = (omega_raw < omega_min) | (omega_raw > omega_max)
    d_xi = jnp.where(pll_at_limit, 0.0, v_g_q)
    omega_pu = omega_pll / omega_base
    return d_delta, d_xi, omega_pu


def inverter_gfl_dynamics(
    y: Array, V_t: Array,
    L1: Array, R1: Array, L2: Array, R2: Array,
    C: Array, G_c: Array,
    Kp_i: Array, Ki_i: Array,
    Kp_pll: Array, Ki_pll: Array,
    omega_base: Array,
    Id_ref: Array, Iq_ref: Array,
    omega_dev_max: Array,
) -> Array:
    """GFL inverter with per-unit LCL filter dynamics (subkind 30).

    States: [i1_d, i1_q, i2_d, i2_q, v_c_d, v_c_q,
             xi_id, xi_iq, delta_pll, xi_pll, ...]
    Only the first 10 states evolve.
    """
    n = y.shape[0]
    # Pad y to at least 10 elements so state access is safe even when this
    # branch is compiled but masked out (e.g. max_state_len < 10).
    _pad = max(10 - n, 0)
    y_safe = jnp.pad(y, (0, _pad)) if _pad > 0 else y
    i1_d, i1_q = y_safe[0], y_safe[1]
    i2_d, i2_q = y_safe[2], y_safe[3]
    v_c_d, v_c_q = y_safe[4], y_safe[5]
    xi_id, xi_iq = y_safe[6], y_safe[7]
    delta_pll, xi_pll = y_safe[8], y_safe[9]

    v_g_d = V_t * jnp.cos(delta_pll)
    v_g_q = -V_t * jnp.sin(delta_pll)

    d_delta, d_xi_pll, omega_pu = _pll_dynamics(
        delta_pll, xi_pll, V_t, omega_base, Kp_pll, Ki_pll, omega_dev_max,
    )

    i2_err_d = Id_ref - i2_d
    i2_err_q = Iq_ref - i2_q

    v_inv_d = v_c_d + R1 * i1_d - omega_pu * L1 * i1_q + Kp_i * i2_err_d + Ki_i * xi_id
    v_inv_q = v_c_q + R1 * i1_q + omega_pu * L1 * i1_d + Kp_i * i2_err_q + Ki_i * xi_iq

    di1_d = (v_inv_d - v_c_d - R1 * i1_d + omega_pu * L1 * i1_q) / L1
    di1_q = (v_inv_q - v_c_q - R1 * i1_q - omega_pu * L1 * i1_d) / L1
    di2_d = (v_c_d - v_g_d - R2 * i2_d + omega_pu * L2 * i2_q) / L2
    di2_q = (v_c_q - v_g_q - R2 * i2_q - omega_pu * L2 * i2_d) / L2

    dv_c_d = (i1_d - i2_d - G_c * v_c_d) / C + omega_pu * v_c_q
    dv_c_q = (i1_q - i2_q - G_c * v_c_q) / C - omega_pu * v_c_d

    # Matrix format: single scatter
    _k = min(10, n)
    derivs = jnp.array([di1_d, di1_q, di2_d, di2_q, dv_c_d, dv_c_q,
                         i2_err_d, i2_err_q, d_delta, d_xi_pll])
    return jnp.zeros(n, dtype=y.dtype).at[:_k].set(derivs[:_k])


def inverter_emt_dynamics(
    y: Array, V_t: Array,
    L1: Array, R1: Array, L2: Array, R2: Array,
    C: Array, G_c: Array,
    Kp_i: Array, Ki_i: Array,
    Kp_pll: Array, Ki_pll: Array,
    omega_base: Array,
    Id_ref: Array, Iq_ref: Array,
    omega_dev_max: Array,
    Vmax_pu: Array, Imax_pu: Array,
    K_ad: Array = 0.0,
) -> Array:
    """EMT GFL inverter dynamics with omega_base scaling + saturation (subkind 31).

    Includes **capacitor-current feedforward active damping** (K_ad) to damp
    the LCL resonance mode.  When K_ad > 0, a term ``-K_ad * i_c`` is
    subtracted from the modulated voltage, which adds virtual resistance
    at the resonance frequency without steady-state power loss.

    States: [i1_d, i1_q, i2_d, i2_q, v_c_d, v_c_q,
             xi_id, xi_iq, delta_pll, xi_pll, ...]
    Only the first 10 states evolve.
    """
    n = y.shape[0]
    # Pad y to at least 10 elements so state access is safe even when this
    # branch is compiled but masked out (e.g. max_state_len < 10).
    _pad = max(10 - n, 0)
    y_safe = jnp.pad(y, (0, _pad)) if _pad > 0 else y
    eps = 1e-12
    i1_d, i1_q = y_safe[0], y_safe[1]
    i2_d, i2_q = y_safe[2], y_safe[3]
    v_c_d, v_c_q = y_safe[4], y_safe[5]
    xi_id, xi_iq = y_safe[6], y_safe[7]
    delta_pll, xi_pll = y_safe[8], y_safe[9]

    v_g_d = V_t * jnp.cos(delta_pll)
    v_g_q = -V_t * jnp.sin(delta_pll)

    d_delta, d_xi_pll, omega_pu = _pll_dynamics(
        delta_pll, xi_pll, V_t, omega_base, Kp_pll, Ki_pll, omega_dev_max,
    )
    omega_pll = omega_pu * omega_base

    I_mag_ref = jnp.sqrt(Id_ref ** 2 + Iq_ref ** 2) + eps
    sI = jnp.where(Imax_pu > 0.0, jnp.minimum(1.0, Imax_pu / I_mag_ref), 1.0)
    Id_ref_lim = Id_ref * sI
    Iq_ref_lim = Iq_ref * sI

    e_d = Id_ref_lim - i2_d
    e_q = Iq_ref_lim - i2_q

    # Capacitor current for active damping
    i_c_d = i1_d - i2_d
    i_c_q = i1_q - i2_q

    v_inv_d_unsat = (v_c_d + R1 * i1_d - omega_pu * L1 * i1_q
                     + Kp_i * e_d + Ki_i * xi_id
                     - K_ad * i_c_d)  # active damping
    v_inv_q_unsat = (v_c_q + R1 * i1_q + omega_pu * L1 * i1_d
                     + Kp_i * e_q + Ki_i * xi_iq
                     - K_ad * i_c_q)  # active damping

    vmag = jnp.sqrt(v_inv_d_unsat ** 2 + v_inv_q_unsat ** 2) + eps
    sV = jnp.minimum(1.0, Vmax_pu / vmag)
    v_inv_d = v_inv_d_unsat * sV
    v_inv_q = v_inv_q_unsat * sV
    v_sat = sV < 1.0

    di1_d = (omega_base / L1) * (v_inv_d - v_c_d - R1 * i1_d + omega_pu * L1 * i1_q)
    di1_q = (omega_base / L1) * (v_inv_q - v_c_q - R1 * i1_q - omega_pu * L1 * i1_d)
    di2_d = (omega_base / L2) * (v_c_d - v_g_d - R2 * i2_d + omega_pu * L2 * i2_q)
    di2_q = (omega_base / L2) * (v_c_q - v_g_q - R2 * i2_q - omega_pu * L2 * i2_d)

    dv_c_d = (omega_base / C) * (i1_d - i2_d - G_c * v_c_d) + omega_pll * v_c_q
    dv_c_q = (omega_base / C) * (i1_q - i2_q - G_c * v_c_q) - omega_pll * v_c_d

    d_xi_id = jnp.where(v_sat, 0.0, e_d)
    d_xi_iq = jnp.where(v_sat, 0.0, e_q)

    # Matrix format: single scatter
    _k = min(10, n)
    derivs = jnp.array([di1_d, di1_q, di2_d, di2_q, dv_c_d, dv_c_q,
                         d_xi_id, d_xi_iq, d_delta, d_xi_pll])
    return jnp.zeros(n, dtype=y.dtype).at[:_k].set(derivs[:_k])


# ── Vectorized dispatch wrappers ─────────────────────────────────────────────
# These accept (t, y, param_vec, v_bus) for direct use with jax.vmap.


def motor_dynamics_vec(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Vectorized motor dynamics. param_vec: [Rs, X', H, P_mech, X0, T'0, ...]."""
    return motor_dynamics(
        y, v_bus[0],
        param_vec[0], param_vec[1], param_vec[2],
        param_vec[3], param_vec[4], param_vec[5],
    )


def dynamic_load_dynamics_vec(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Vectorized dynamic load dynamics. param_vec: [P0, Q0, V0, alpha_s, alpha_t, T_p, T_q]."""
    return dynamic_load_dynamics(
        y, v_bus[0],
        param_vec[0], param_vec[1], param_vec[2],
        param_vec[3], param_vec[4],
        param_vec[5], param_vec[6],
    )


def dynamic_load_currents_vec(state: Array, param_vec: Array, v_local: Array) -> tuple[Array, Array]:
    """Vectorized dynamic load currents. param_vec: [P0, Q0, V0, alpha_s, ...]."""
    return dynamic_load_currents(
        state[0], state[1],
        v_local[0], v_local[1],
        param_vec[0], param_vec[1], param_vec[2], param_vec[3],
    )


def inverter_gfl_dynamics_vec(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Vectorized GFL LCL dynamics. param_vec: [L1,R1,L2,R2,C,G_c,Kp_i,Ki_i,Kp_pll,Ki_pll,omega_base,Id_ref,Iq_ref,omega_dev_max]."""
    return inverter_gfl_dynamics(
        y, v_bus[0],
        param_vec[0], param_vec[1], param_vec[2], param_vec[3],
        param_vec[4], param_vec[5],
        param_vec[6], param_vec[7],
        param_vec[8], param_vec[9],
        param_vec[10],
        param_vec[11], param_vec[12],
        param_vec[13],
    )


def inverter_emt_dynamics_vec(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Vectorized EMT LCL dynamics. param_vec: [L1,R1,L2,R2,C,G_c,Kp_i,Ki_i,Kp_pll,Ki_pll,omega_base,Id_ref,Iq_ref,omega_dev_max,Vmax_pu,Imax_pu,K_ad]."""
    # Pad param_vec to at least 17 elements so K_ad access is safe
    _ppad = max(17 - param_vec.shape[0], 0)
    pv = jnp.pad(param_vec, (0, _ppad)) if _ppad > 0 else param_vec
    return inverter_emt_dynamics(
        y, v_bus[0],
        pv[0], pv[1], pv[2], pv[3],
        pv[4], pv[5],
        pv[6], pv[7],
        pv[8], pv[9],
        pv[10],
        pv[11], pv[12],
        pv[13],
        pv[14], pv[15],
        pv[16],
    )


def inverter_avg_dynamics_vec(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Vectorized averaged GFL dynamics. param_vec: [omega_base,T_i,Kp_P,Ki_P,Kp_Q,Ki_Q,P_ref,Q_ref,D_omega,D_V,V_ref,use_pll,Kp_pll,Ki_pll,omega_dev_max,Imax_pu,aw_freeze]."""
    return inverter_avg_dynamics(
        y, v_bus[0], v_bus[1],
        param_vec[0], param_vec[1],
        param_vec[2], param_vec[3], param_vec[4], param_vec[5],
        param_vec[6], param_vec[7],
        param_vec[8], param_vec[9], param_vec[10],
        param_vec[11], param_vec[12], param_vec[13], param_vec[14],
        param_vec[15], param_vec[16],
    )


# ── abc / dq0 interface helpers ───────────────────────────────────────────────
# These compute component currents in the abc or dq0 representation.
# They are thin wrappers that call the existing physics functions and apply
# the reference-frame transforms from :mod:`.transforms`.


def sync_transient_currents_dq(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array]:
    """d-q axis currents of a transient synchronous generator (rotor frame).

    States: [delta, omega, E_d, E_q, E_fd, P_m, x_pss, V, theta]
    Returns (I_d, I_q) in the rotor reference frame.
    """
    delta, E_d, E_q = y[0], y[2], y[3]
    return sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)


def sync_transient_currents_dq0(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
) -> tuple[Array, Array, Array]:
    """dq0 currents of a transient synchronous generator (rotor frame + zero seq)."""
    I_d, I_q = sync_transient_currents_dq(y, V_t, theta, X_d_dash, X_q_dash, Rs)
    return I_d, I_q, jnp.zeros_like(I_d)


def sync_transient_currents_abc(
    y: Array, V_t: Array, theta: Array,
    X_d_dash: Array, X_q_dash: Array, Rs: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Instantaneous abc currents of a transient synchronous generator.

    Parameters
    ----------
    y : Array
        State vector [delta, omega, E_d, E_q, E_fd, P_m, x_pss, V, theta].
    V_t, theta : Array
        Bus voltage magnitude and angle.
    X_d_dash, X_q_dash, Rs : Array
        Generator parameters.
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase currents.
    """
    from .transforms import network_dq_to_abc
    delta, E_d, E_q = y[0], y[2], y[3]
    I_d, I_q = sync_dq_currents(delta, E_d, E_q, V_t, theta, X_d_dash, X_q_dash, Rs)
    I_D, I_Q = sync_dq_to_network(I_d, I_q, delta)
    return network_dq_to_abc(I_D, I_Q, theta_ref)


def inverter_gfl_currents_dq(
    y: Array,
) -> tuple[Array, Array]:
    """d-q axis output currents of a GFL LCL inverter (PLL frame).

    The GFL inverter's output current (i2_d, i2_q) is naturally expressed in
    the PLL rotating reference frame.  These are the states at indices 2 and 3.

    Returns (i2_d, i2_q) – the filter output current in PLL frame.
    """
    return y[2], y[3]


def inverter_gfl_currents_dq0(
    y: Array,
) -> tuple[Array, Array, Array]:
    """dq0 output currents of a GFL LCL inverter (PLL frame + zero sequence)."""
    i2_d, i2_q = inverter_gfl_currents_dq(y)
    return i2_d, i2_q, jnp.zeros_like(i2_d)


def inverter_gfl_currents_abc(
    y: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Instantaneous abc output currents of a GFL LCL inverter.

    The PLL angle in the network frame is ``theta_pll = theta_bus + delta_pll``
    where ``theta_bus`` is the bus voltage angle (y[-1]) and
    ``delta_pll`` is y[8].

    Parameters
    ----------
    y : Array
        State vector [i1_d, i1_q, i2_d, i2_q, v_c_d, v_c_q,
                      xi_id, xi_iq, delta_pll, xi_pll, ..., V, theta].
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase output currents.
    """
    from .transforms import network_dq_to_abc
    i2_d, i2_q = y[2], y[3]
    delta_pll = y[8]
    # theta_bus stored in last state slot (index -1 in the padded state)
    theta_bus = y[-1]
    theta_pll = theta_bus + delta_pll
    I_D, I_Q = inverter_gfl_currents(i2_d, i2_q, delta_pll, theta_bus)
    return network_dq_to_abc(I_D, I_Q, theta_ref)


def motor_currents_dq(
    y: Array, V_t: Array, theta: Array,
    Rs: Array, X_prime: Array,
) -> tuple[Array, Array]:
    """d-q axis currents of an induction motor (network frame).

    Returns (I_d, I_q) — note: for the induction motor the D-Q currents are
    already in the network stationary frame (no rotating reference frame).
    The sign convention matches :func:`motor_currents` (negative = consuming).
    """
    Ed_prime, Eq_prime = y[0], y[1]
    Z_sq = Rs ** 2 + X_prime ** 2
    v1 = Ed_prime - V_t
    v2 = -Eq_prime
    Id = (Rs * v1 + X_prime * v2) / Z_sq
    Iq = (-X_prime * v1 + Rs * v2) / Z_sq
    return -Id, -Iq


def motor_currents_dq0(
    y: Array, V_t: Array, theta: Array,
    Rs: Array, X_prime: Array,
) -> tuple[Array, Array, Array]:
    """dq0 currents of an induction motor (network frame + zero sequence)."""
    I_d, I_q = motor_currents_dq(y, V_t, theta, Rs, X_prime)
    return I_d, I_q, jnp.zeros_like(I_d)


def motor_currents_abc(
    y: Array, V_t: Array, theta: Array,
    Rs: Array, X_prime: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Instantaneous abc currents of an induction motor.

    Parameters
    ----------
    y : Array
        State vector [Ed_prime, Eq_prime, slip, ...].
    V_t, theta : Array
        Bus voltage magnitude and angle.
    Rs, X_prime : Array
        Motor parameters.
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase currents (negative = consuming).
    """
    from .transforms import network_dq_to_abc
    I_D, I_Q = motor_currents(y[0], y[1], V_t, theta, Rs, X_prime)
    return network_dq_to_abc(I_D, I_Q, theta_ref)
