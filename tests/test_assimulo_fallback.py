import numpy as np

from time_domain_differentiable.solvers.assimulo import dae_solver


def _rhs(_t, x, y):
    return np.array([-x[0] + y[0]], dtype=float)


def _powerflow(t, _x, y):
    return np.array([y[0] - np.sin(t)], dtype=float)


def _analytic_x(ts):
    ts = np.asarray(ts, dtype=float)
    return 0.5 * (np.sin(ts) - np.cos(ts)) + 0.5 * np.exp(-ts)


def test_scipy_fallback_matches_analytic_solution(monkeypatch):
    monkeypatch.setattr(dae_solver, "_HAVE_ASSIMULO", False, raising=False)

    solver = dae_solver.AssimuloDAESolver(_rhs, _powerflow)
    ts = np.linspace(0.0, 1.0, 21)
    result = solver.solve((0.0, 1.0), np.array([0.0]), y0=np.array([0.0]), t_eval=ts, atol=1e-9, rtol=1e-9)

    expected_x = _analytic_x(ts)
    assert np.allclose(result.y[0], expected_x, atol=1e-6)
    assert np.allclose(result.y_alg[0], np.sin(ts), atol=1e-6)
