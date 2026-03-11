"""Tests covering voltage function plumbing for components."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from time_domain_differentiable.components import (
    ComponentSolution,
    load_component,
    synchronous_generator,
)


def test_component_voltage_fn_receives_absolute_times() -> None:
    """Component solvers pass absolute evaluation times to ``voltage_fn``."""

    calls: list[jax.Array] = []

    def voltage_fn(ts: jnp.ndarray, base: jnp.ndarray) -> jnp.ndarray:
        calls.append(jnp.asarray(ts))
        vm = jnp.asarray(ts, dtype=base.dtype)
        va = jnp.full_like(vm, base[1])
        return jnp.stack([vm, va], axis=-1)

    component = load_component(1.0, 0.0, voltage_fn=voltage_fn)
    y0 = jnp.array([0.0, 0.0, 1.0, 0.0], dtype=jnp.float64)

    start_time = 0.5
    duration = 0.2
    num_points = 3
    component.solve(y0, num_points=num_points, duration=duration, start_time=start_time)

    assert len(calls) == 1
    actual = calls[0]
    expected = jnp.linspace(
        start_time,
        start_time + duration,
        num_points,
        dtype=actual.dtype,
    )
    assert jnp.allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_synchronous_generator_exposes_voltage_fn() -> None:
    """Factory functions keep the voltage callback available on components."""

    def voltage_fn(ts: jnp.ndarray, base: jnp.ndarray) -> jnp.ndarray:
        vm = jnp.ones_like(ts, dtype=base.dtype) * base[0]
        va = jnp.ones_like(ts, dtype=base.dtype) * base[1]
        return jnp.stack([vm, va], axis=-1)

    params = {
        "X_d_dash": 0.2,
        "X_q_dash": 0.2,
        "Xq": 0.3,
        "Rs": 0.0,
        "D": 0.0,
        "H": 3.0,
    }

    component = synchronous_generator(params, voltage_fn=voltage_fn)

    assert component.voltage_fn is voltage_fn


def test_component_solution_includes_voltage_samples() -> None:
    """Component solutions expose the RPNN voltage predictions per collocation."""

    def voltage_fn(ts: jnp.ndarray, base: jnp.ndarray) -> jnp.ndarray:
        vm = base[..., -2:-1] + 0.1 * ts[..., None]
        va = base[..., -1:] - 0.05 * ts[..., None]
        return jnp.concatenate([vm, va], axis=-1)

    component = load_component(1.0, 0.0, voltage_fn=voltage_fn)
    y0 = jnp.array([0.2, -0.3, 1.0, 0.1], dtype=jnp.float64)

    sol = component.solve(y0, num_points=4, duration=0.3, start_time=0.7)
    assert isinstance(sol, ComponentSolution)

    expected = voltage_fn(sol.ts, sol.ys)
    assert sol.voltages is not None
    assert jnp.allclose(sol.voltages, expected, rtol=1e-9, atol=1e-9)
