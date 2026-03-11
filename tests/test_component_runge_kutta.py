import pytest
import jax.numpy as jnp

from time_domain_differentiable.components.base import (
    Component,
    RUNGE_KUTTA_SOLVER_NAMES,
)


def _const_dynamics(t, y, _vf):
    del t  # Unused in constant-derivative system.
    return jnp.ones_like(y)


def _dummy_currents(state):
    return state, state


@pytest.mark.parametrize("integrator", RUNGE_KUTTA_SOLVER_NAMES)
def test_runge_kutta_schemes_integrate_constant_derivative(integrator):
    comp = Component(
        dynamics=_const_dynamics,
        current_fn=_dummy_currents,
        n_states=1,
        integrator=integrator,
    )
    y0 = jnp.array([0.0])
    sol = comp.solve(y0, num_points=11, duration=1.0)
    assert sol.ys.shape == (11, 1)
    # Constant derivative should yield a linear ramp matching time samples.
    assert jnp.allclose(sol.ys[:, 0], sol.ts, atol=1e-12)
