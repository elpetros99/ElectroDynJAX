"""Static and algebraic component formulations."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import jax.numpy as jnp

from .base import Array, Component
from .base import Component, ComponentKind, ComponentSubkind
__all__ = ["constant_component", "idle_component", "load_component", "shunt_component"]


def _default_voltage(ts: Array, V0: Array) -> Array:
    return jnp.column_stack((jnp.full_like(ts, V0[0]), jnp.full_like(ts, V0[1])))


def constant_component(
    i_real: float,
    i_imag: float,
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
) -> Component:
    """Return a component with static currents."""
    kind: ComponentKind = ComponentKind.STATIC

    def dynamics(ts: Array, y0: Array, voltage_fn) -> Array:
        V0, th0 = y0
        volt = (
            voltage_fn(ts, jnp.array([V0, th0]))
            if voltage_fn is not None
            else _default_voltage(ts, jnp.array([V0, th0]))
        )
        return volt

    def current_fn(y: Array) -> Tuple[Array, Array]:
        return jnp.asarray(i_real), jnp.asarray(i_imag)

    param_vec = jnp.asarray([i_real, i_imag], dtype=jnp.float64)
    return Component(
        kind=ComponentKind.STATIC,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=2,
        voltage_fn=voltage_fn,
        static=True,
        param_vec=param_vec,
        subkind=ComponentSubkind.STATIC_CONSTANT,
    )


def idle_component() -> Component:
    """Return a zero-injection placeholder component."""

    def dynamics(ts: Array, y0: Array, _voltage_fn) -> Array:
        return jnp.broadcast_to(y0, (ts.shape[0], y0.shape[0]))

    def current_fn(y: Array) -> Tuple[Array, Array]:
        zero = jnp.zeros((), dtype=y.dtype)
        return zero, zero
    param_vec = jnp.asarray([], dtype=jnp.float64)

    return Component(dynamics=dynamics, current_fn=current_fn, n_states=2, static=True,param_vec=param_vec, kind=ComponentKind.STATIC,subkind=ComponentSubkind.STATIC_IDLE)


def load_component(
    V_ref: float,
    theta_ref: float,
    alpha: float = 0.0,
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
) -> Component:
    """Return a constant power load component using the PyTorch equations."""
    kind: ComponentKind = ComponentKind.STATIC

    def dynamics(ts: Array, y0: Array, voltage_fn) -> Array:
        P, Q, V0, th0 = y0
        volt = (
            voltage_fn(ts, jnp.array([V0, th0]))
            if voltage_fn is not None
            else _default_voltage(ts, jnp.array([V0, th0]))
        )
        V_t = volt[:, 0]
        th_t = volt[:, 1]
        P_t = jnp.full_like(V_t, P)
        Q_t = jnp.full_like(V_t, Q)
        return jnp.stack([P_t, Q_t, V_t, th_t], axis=-1)

    def current_fn(y: Array) -> Tuple[Array, Array]:
        P, Q, V, theta = y
        S = P + 1j * Q
        scale = (V / V_ref) ** alpha
        V_c = V * jnp.exp(1j * theta)
        I = (S * scale / V_c).conj()
        return -I.real, -I.imag
    # pack parameters needed to reconstruct the load behaviour
    param_vec = jnp.asarray([V_ref, theta_ref, alpha], dtype=jnp.float64)
    return Component(
        kind=ComponentKind.STATIC,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=4,
        voltage_fn=voltage_fn,
        static=True,
        param_vec=param_vec,
        subkind=ComponentSubkind.STATIC_LOAD,
    )


def shunt_component(
    g_shunt: float,
    b_shunt: float,
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
) -> Component:
    """Return a static shunt admittance component.

    The shunt is modeled as an admittance to ground, injecting
    ``I = (G + jB) * V`` at the bus.
    """

    def dynamics(ts: Array, y0: Array, voltage_fn) -> Array:
        V0, th0 = y0
        volt = (
            voltage_fn(ts, jnp.array([V0, th0]))
            if voltage_fn is not None
            else _default_voltage(ts, jnp.array([V0, th0]))
        )
        return volt

    def current_fn(y: Array) -> Tuple[Array, Array]:
        V, theta = y
        V_c = V * jnp.exp(1j * theta)
        I = (g_shunt + 1j * b_shunt) * V_c
        return I.real, I.imag

    param_vec = jnp.asarray([g_shunt, b_shunt], dtype=jnp.float64)
    return Component(
        kind=ComponentKind.STATIC,
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=2,
        voltage_fn=voltage_fn,
        static=True,
        param_vec=param_vec,
        subkind=ComponentSubkind.STATIC_SHUNT,
    )
