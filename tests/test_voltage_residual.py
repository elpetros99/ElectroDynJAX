"""Unit tests for the Optimistix-based voltage residual solver."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import pytest

from time_domain_differentiable.models import VoltageResidual


class _DummyNetwork:
    """Placeholder carrying the attributes ``VoltageResidual`` expects."""

    def __init__(self, state_shape=(1, 1, 2)):
        self.state_shape = state_shape


class LinearVoltageResidual(VoltageResidual):
    """Voltage residual with a linear, non-symmetric Jacobian."""

    matrix: jnp.ndarray = eqx.field(default_factory=lambda: jnp.zeros((0, 0), dtype=jnp.float64))
    bias: jnp.ndarray = eqx.field(default_factory=lambda: jnp.zeros((0,), dtype=jnp.float64))

    def residual(self, ini: jnp.ndarray, *_args) -> jnp.ndarray:  # type: ignore[override]
        if ini.ndim != 3:
            raise ValueError("State must be (n_buses, n_slots, n_state)")
        voltages = ini[:, 0, -2:]
        vec = voltages.reshape(-1)
        res = self.matrix @ vec + self.bias
        return res


@pytest.fixture(scope="module")
def linear_solver() -> LinearVoltageResidual:
    matrix = jnp.array([[2.0, 1.0], [-3.0, 4.0]], dtype=jnp.float32)
    bias = jnp.array([1.0, -2.0], dtype=jnp.float32)
    return LinearVoltageResidual(network=_DummyNetwork(), matrix=matrix, bias=bias, tol=1e-6, max_iter=5)


@pytest.fixture(scope="module")
def chord_solver() -> LinearVoltageResidual:
    matrix = jnp.array([[2.0, 1.0], [-3.0, 4.0]], dtype=jnp.float32)
    bias = jnp.array([1.0, -2.0], dtype=jnp.float32)
    return LinearVoltageResidual(
        network=_DummyNetwork(), matrix=matrix, bias=bias, tol=1e-6, max_iter=5, solver="chord"
    )


def test_linear_solver_matches_closed_form(linear_solver: LinearVoltageResidual) -> None:
    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    ini = ini.at[0, 0, :].set(jnp.array([0.5, -0.25], dtype=jnp.float32))

    expected = jnp.linalg.solve(linear_solver.matrix, -linear_solver.bias)
    solved = linear_solver.solve(ini)

    assert solved.shape == (1, 2)
    assert jnp.allclose(solved.reshape(-1), expected, rtol=1e-6, atol=1e-6)


def test_linear_solver_reports_iteration_count(linear_solver: LinearVoltageResidual) -> None:
    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    ini = ini.at[0, 0, :].set(jnp.array([0.0, 0.0], dtype=jnp.float32))

    expected = jnp.linalg.solve(linear_solver.matrix, -linear_solver.bias)
    solved, count = linear_solver.solve_with_stats(ini)

    assert solved.shape == (1, 2)
    assert int(count) >= 0
    assert jnp.allclose(solved.reshape(-1), expected, rtol=1e-6, atol=1e-6)


def test_linear_solver_reduces_residual_norm(linear_solver: LinearVoltageResidual) -> None:
    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    ini = ini.at[0, 0, :].set(jnp.array([2.0, -1.0], dtype=jnp.float32))

    voltages, residual, count = linear_solver._newton_solve(ini)
    assert voltages.shape == (1, 2)
    assert count <= linear_solver.max_iter
    assert jnp.linalg.norm(residual) < linear_solver.tol * 10


def test_chord_solver_matches_closed_form(chord_solver: LinearVoltageResidual) -> None:
    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    ini = ini.at[0, 0, :].set(jnp.array([0.5, -0.25], dtype=jnp.float32))

    expected = jnp.linalg.solve(chord_solver.matrix, -chord_solver.bias)
    solved = chord_solver.solve(ini)

    assert solved.shape == (1, 2)
    assert jnp.allclose(solved.reshape(-1), expected, rtol=1e-6, atol=1e-6)


def test_solve_with_diagnostics_returns_mismatch(linear_solver: LinearVoltageResidual) -> None:
    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    ini = ini.at[0, 0, :].set(jnp.array([1.0, -0.5], dtype=jnp.float32))

    voltages, mismatch, iterations = linear_solver.solve_with_diagnostics(ini)
    reconstructed = VoltageResidual.reconstruct_state(ini, voltages)
    expected_residual = linear_solver.residual(reconstructed).reshape(mismatch.shape)

    assert voltages.shape == (1, 2)
    assert mismatch.shape == (1, 2)
    assert iterations.shape == ()
    assert int(iterations) >= 0
    assert jnp.allclose(mismatch, expected_residual, atol=1e-6)


def test_solver_accepts_near_tol_with_slack() -> None:
    solver = LinearVoltageResidual(
        network=_DummyNetwork(),
        matrix=jnp.eye(2, dtype=jnp.float32),
        bias=jnp.array([5e-12, 0.0], dtype=jnp.float32),
        tol=1e-12,
        max_iter=0,
        success_slack=10.0,
    )

    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    voltages, mismatch, iterations = solver.solve_with_diagnostics(ini)

    assert voltages.shape == (1, 2)
    assert int(iterations) == 0
    assert jnp.linalg.norm(mismatch) <= 5e-12


def test_throw_on_fail_raises_runtime_error() -> None:
    solver = LinearVoltageResidual(
        network=_DummyNetwork(),
        matrix=jnp.eye(2, dtype=jnp.float32),
        bias=jnp.array([1e-6, 0.0], dtype=jnp.float32),
        tol=1e-12,
        max_iter=0,
        success_slack=1.0,
        throw_on_fail=True,
    )

    ini = jnp.zeros((1, 1, 2), dtype=jnp.float32)

    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(ini)
