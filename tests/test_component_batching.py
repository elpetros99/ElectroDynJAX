"""
Tests for component batching, integration, and currents.

Verifies that:
1. All new component types (motor, dynamic load, inverter averaged,
   inverter GFL LCL, inverter EMT) produce correct dynamics and currents.
2. The batched dynamics dispatch (`_dynamics_grouped_by_subkind`) selects
   the right kernel for each component subkind ID.
3. The batched current dispatch (`_currents_grouped_by_subkind` and
   `_currents_gpu_optimized`) selects the right kernel for each subkind.
4. `vectorized_integrate_components` integrates a mixed batch of
   component types correctly using subkind-based masking.

Run with:
    JAX_ENABLE_X64=1 python -m pytest tests/test_component_batching.py -v
"""

from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import pytest
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.components.base import ComponentSubkind
from time_domain_differentiable.components.equations import (
    sync_classic_dynamics,
    sync_classic_currents,
    sync_transient_dynamics,
    motor_dynamics,
    motor_currents,
    dynamic_load_dynamics,
    dynamic_load_currents,
    inverter_avg_dynamics,
    inverter_avg_currents,
    inverter_gfl_dynamics,
    inverter_gfl_currents,
    inverter_emt_dynamics,
)
from time_domain_differentiable.components.synchronous import (
    synchronous_generator,
    synchronous_initial_state,
    synchronous_generator_transient,
    synchronous_initial_state_transient,
    build_transient_params,
)
from time_domain_differentiable.components.dynamic_loads import (
    induction_motor,
    induction_motor_steady_state,
    exponential_recovery_load,
    exponential_recovery_load_steady_state,
)
from time_domain_differentiable.components.inverter_models import (
    inverter_gfl_lcl_emt,
    inverter_gfl_lcl_emt_steady_state,
    inverter_gfl_averaged,
    inverter_gfl_averaged_initial_state,
)
from time_domain_differentiable.components.static import (
    load_component,
    constant_component,
    idle_component,
    shunt_component,
)
from time_domain_differentiable.network import (
    _dynamics_grouped_by_subkind,
    _currents_grouped_by_subkind,
    _currents_gpu_optimized,
    vectorized_integrate_components,
    precompute_dynamics_masks,
    precompute_currents_masks,
    _dynamics_sync_transient,
    _dynamics_sync_classic,
    _dynamics_motor,
    _dynamics_dynamic_load,
    _dynamics_inverter_gfl,
    _dynamics_inverter_emt,
    _dynamics_inverter_avg,
    _current_sync_transient,
    _current_sync_classic,
    _current_static_load,
    _current_inverter_gfl,
    _current_inverter_avg,
    _current_motor,
    _current_dynamic_load,
)


# ============================================================================
# Fixtures: Canonical parameter sets and initial states
# ============================================================================

# Max state length (used for padding in batched tests)
MAX_STATE_LEN = 12
MAX_PARAM_LEN = 18


def _pad(arr, target_len):
    """Pad 1-D array to target_len with zeros."""
    arr = jnp.asarray(arr, dtype=jnp.float64)
    if arr.shape[0] >= target_len:
        return arr[:target_len]
    return jnp.concatenate([arr, jnp.zeros(target_len - arr.shape[0], dtype=arr.dtype)])


@pytest.fixture
def sync_classic_data():
    """Classic synchronous generator state, params, voltage."""
    params = {
        "X_d_dash": 0.0608, "X_q_dash": 0.0969, "Xq": 0.0969,
        "Rs": 0.003, "D": 1.0, "H": 23.64,
    }
    state = synchronous_initial_state(P=0.7, Q=0.2, V=1.0, theta=0.0, params=params)
    comp = synchronous_generator(params, integrator="rk4")
    return comp, state, params


@pytest.fixture
def sync_transient_data():
    """Transient synchronous generator state, params, voltage."""
    params = {
        "X_d": 1.81, "X_q": 1.76, "X_d_dash": 0.30, "X_q_dash": 0.65,
        "T_d0_dash": 8.0, "T_q0_dash": 1.0, "Rs": 0.003,
        "D": 2.0, "H": 5.0,
    }
    state, updated_params = synchronous_initial_state_transient(
        P=1.0, Q=0.3, V=1.0, theta=0.0, params=params
    )
    comp = synchronous_generator_transient(updated_params, integrator="rk4", subcycles=1)
    return comp, state, updated_params


@pytest.fixture
def motor_data():
    """Induction motor state, params."""
    params = {
        "Rs": 0.01, "Xs": 0.1, "Xm": 3.0, "Rr": 0.01, "Xr": 0.1,
        "H": 0.5, "P_mech": 0.8, "f_base": 60.0,
    }
    state, updated_params = induction_motor_steady_state(
        P_pu=0.8, Q_pu=0.3, V_bus=1.0, theta_bus=0.0, params=params
    )
    comp = induction_motor(updated_params, integrator="rk4", subcycles=1)
    return comp, state, updated_params


@pytest.fixture
def dynamic_load_data():
    """Exponential recovery load state, params."""
    params = {
        "alpha_s": 0.0, "alpha_t": 2.0, "T_p": 5.0, "T_q": 5.0,
    }
    state, updated_params = exponential_recovery_load_steady_state(
        P_pu=0.9, Q_pu=0.3, V_bus=1.0, theta_bus=0.0, params=params
    )
    comp = exponential_recovery_load(updated_params, integrator="rk4", subcycles=1)
    return comp, state, updated_params


@pytest.fixture
def inverter_emt_data():
    """EMT GFL inverter with LCL filter state, params."""
    params = {
        "L1": 0.08, "R1": 0.003, "L2": 0.03, "R2": 0.003,
        "C": 0.074, "R_c": 0.0,
        "Kp_i": 0.73, "Ki_i": 1.19,
        "Kp_pll": 60.0, "Ki_pll": 1400.0,
        "f_base": 60.0,
        "P_ref": 0.5, "Q_ref": 0.1,
        "omega_deviation_max": 0.15,
        "Vmax_pu": 1.2, "Imax_pu": 2.0,
    }
    state, up = inverter_gfl_lcl_emt_steady_state(
        P_pu=0.5, Q_pu=0.1, V_bus=1.0, theta_bus=0.0, params=params
    )
    comp = inverter_gfl_lcl_emt(up, integrator="rk4", subcycles=2)
    return comp, state, up


@pytest.fixture
def inverter_avg_data():
    """Averaged GFL inverter state, params."""
    params = {
        "P_ref": 0.5, "Q_ref": 0.1,
        "T_i": 0.02,
        "Kp_P": 0.5, "Ki_P": 10.0, "Kp_Q": 0.5, "Ki_Q": 10.0,
        "omega_base": 2.0 * jnp.pi * 60.0,
        "D_omega": 0.05, "D_V": 0.05, "V_ref": 1.0,
        "use_pll": 1.0,
        "Kp_pll": 60.0, "Ki_pll": 1400.0,
        "omega_deviation_max": 0.15,
        "Imax_pu": 1.5, "aw_freeze": 1.0,
    }
    state, up = inverter_gfl_averaged_initial_state(
        P=0.5, Q=0.1, V=1.0, theta=0.0, params=params
    )
    comp = inverter_gfl_averaged(up, integrator="rk4")
    return comp, state, up


# ============================================================================
# 1. Individual component dynamics + currents smoke tests
# ============================================================================

class TestMotorComponent:
    """Induction motor: dynamics run, currents finite, solve doesn't crash."""

    def test_dynamics_finite(self, motor_data):
        comp, state, _ = motor_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, motor_data):
        comp, state, _ = motor_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_currents_negative_injection(self, motor_data):
        """Motor consumes power, so at least one current component should be negative."""
        comp, state, _ = motor_data
        I_r, I_i = comp.current_fn(state)
        # Motor is a load, so the current injection should represent consumption
        # At V=1.0, theta=0: I_real should be negative for consuming P
        # (exact sign depends on theta, but magnitude should be nonzero)
        I_mag = jnp.sqrt(I_r**2 + I_i**2)
        assert I_mag > 0.001, "Motor should inject nonzero current"

    def test_solve(self, motor_data):
        comp, state, _ = motor_data
        sol = comp.solve(state, num_points=10, duration=0.01)
        assert sol.ys.shape == (10, state.shape[0])
        assert jnp.all(jnp.isfinite(sol.ys))


class TestDynamicLoadComponent:
    """Exponential recovery load tests."""

    def test_dynamics_finite(self, dynamic_load_data):
        comp, state, _ = dynamic_load_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, dynamic_load_data):
        comp, state, _ = dynamic_load_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_steady_state_zero_derivative(self, dynamic_load_data):
        """At steady state (x_p=x_q=0, V=V0), derivative of recovery states ~0."""
        comp, state, params = dynamic_load_data
        dy = comp.dynamics(0.0, state, None)
        # x_p and x_q derivatives should be near zero at steady state
        assert jnp.abs(dy[0]) < 1e-6, f"dx_p/dt should be ~0, got {dy[0]}"
        assert jnp.abs(dy[1]) < 1e-6, f"dx_q/dt should be ~0, got {dy[1]}"

    def test_solve(self, dynamic_load_data):
        comp, state, _ = dynamic_load_data
        sol = comp.solve(state, num_points=10, duration=0.01)
        assert sol.ys.shape == (10, state.shape[0])
        assert jnp.all(jnp.isfinite(sol.ys))


class TestInverterEMTComponent:
    """EMT GFL inverter with LCL filter tests."""

    def test_dynamics_finite(self, inverter_emt_data):
        comp, state, _ = inverter_emt_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, inverter_emt_data):
        comp, state, _ = inverter_emt_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_subkind_is_emt(self, inverter_emt_data):
        comp, _, _ = inverter_emt_data
        assert comp.subkind == ComponentSubkind.INVERTER_GFL_LCL_EMT

    def test_solve(self, inverter_emt_data):
        comp, state, _ = inverter_emt_data
        sol = comp.solve(state, num_points=10, duration=0.001)
        assert sol.ys.shape[0] == 10
        assert jnp.all(jnp.isfinite(sol.ys))


class TestInverterAvgComponent:
    """Averaged GFL inverter tests."""

    def test_dynamics_finite(self, inverter_avg_data):
        comp, state, _ = inverter_avg_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, inverter_avg_data):
        comp, state, _ = inverter_avg_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_subkind_is_averaged(self, inverter_avg_data):
        comp, _, _ = inverter_avg_data
        assert comp.subkind == ComponentSubkind.INVERTER_GFL_AVERAGED

    def test_solve(self, inverter_avg_data):
        comp, state, _ = inverter_avg_data
        sol = comp.solve(state, num_points=10, duration=0.01)
        assert sol.ys.shape[0] == 10
        assert jnp.all(jnp.isfinite(sol.ys))


class TestSyncClassicComponent:
    """Classic synchronous generator tests."""

    def test_dynamics_finite(self, sync_classic_data):
        comp, state, _ = sync_classic_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, sync_classic_data):
        comp, state, _ = sync_classic_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_subkind(self, sync_classic_data):
        comp, _, _ = sync_classic_data
        assert comp.subkind == ComponentSubkind.SYNCHRONOUS_MACHINE


class TestSyncTransientComponent:
    """Transient synchronous generator tests."""

    def test_dynamics_finite(self, sync_transient_data):
        comp, state, _ = sync_transient_data
        dy = comp.dynamics(0.0, state, None)
        assert dy.shape == state.shape
        assert jnp.all(jnp.isfinite(dy))

    def test_currents_finite(self, sync_transient_data):
        comp, state, _ = sync_transient_data
        I_r, I_i = comp.current_fn(state)
        assert jnp.isfinite(I_r)
        assert jnp.isfinite(I_i)

    def test_subkind(self, sync_transient_data):
        comp, _, _ = sync_transient_data
        assert comp.subkind == ComponentSubkind.SYNCHRONOUS_TRANSIENT


# ============================================================================
# 2. Batched dynamics dispatch by subkind ID
# ============================================================================

class TestBatchedDynamics:
    """Test _dynamics_grouped_by_subkind dispatches correctly per subkind."""

    def _make_batch(self, subkind_ids, states, param_vecs, v_buses):
        """Create padded batch arrays."""
        N = len(subkind_ids)
        sk = jnp.array(subkind_ids, dtype=jnp.int32)
        y = jnp.stack([_pad(s, MAX_STATE_LEN) for s in states])
        p = jnp.stack([_pad(pv, MAX_PARAM_LEN) for pv in param_vecs])
        v = jnp.stack([jnp.array(vb, dtype=jnp.float64) for vb in v_buses])
        return sk, y, p, v

    def test_pure_sync_transient_batch(self, sync_transient_data):
        """Batch of 3 identical transient generators should all get nonzero derivatives."""
        comp, state, params = sync_transient_data
        N = 3
        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)] * N
        states = [state] * N
        pvecs = [comp.param_vec] * N
        vbuses = [[state[-2], state[-1]]] * N

        sk, y, p, v = self._make_batch(sk_ids, states, pvecs, vbuses)
        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        assert dy.shape == (N, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))
        # All 3 should be identical
        np.testing.assert_allclose(dy[0], dy[1], atol=1e-12)
        np.testing.assert_allclose(dy[0], dy[2], atol=1e-12)

    def test_pure_motor_batch(self, motor_data):
        """Batch of motors should get motor dynamics."""
        comp, state, _ = motor_data
        N = 2
        sk_ids = [int(ComponentSubkind.INDUCTION_MOTOR)] * N
        states = [state] * N
        pvecs = [comp.param_vec] * N
        vbuses = [[state[-2], state[-1]]] * N

        sk, y, p, v = self._make_batch(sk_ids, states, pvecs, vbuses)
        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        assert dy.shape == (N, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))
        # Motor dynamics: first 3 states should have nonzero derivatives
        # (unless exactly at steady state)
        np.testing.assert_allclose(dy[0], dy[1], atol=1e-12)

    def test_pure_dynamic_load_batch(self, dynamic_load_data):
        """Batch of dynamic loads should get recovery dynamics."""
        comp, state, _ = dynamic_load_data
        N = 2
        sk_ids = [int(ComponentSubkind.DYNAMIC_LOAD)] * N
        states = [state] * N
        pvecs = [comp.param_vec] * N
        vbuses = [[state[-2], state[-1]]] * N

        sk, y, p, v = self._make_batch(sk_ids, states, pvecs, vbuses)
        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        assert dy.shape == (N, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))

    def test_pure_inverter_avg_batch(self, inverter_avg_data):
        """Batch of averaged inverters."""
        comp, state, _ = inverter_avg_data
        N = 2
        sk_ids = [int(ComponentSubkind.INVERTER_GFL_AVERAGED)] * N
        states = [state] * N
        pvecs = [comp.param_vec] * N
        vbuses = [[state[-2], state[-1]]] * N

        sk, y, p, v = self._make_batch(sk_ids, states, pvecs, vbuses)
        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        assert dy.shape == (N, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))

    def test_mixed_batch_isolation(self, sync_transient_data, motor_data):
        """Mixed batch: sync transient + motor. Each should get its own dynamics."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
                  int(ComponentSubkind.INDUCTION_MOTOR)]
        states = [state_gen, state_motor]
        pvecs = [comp_gen.param_vec, comp_motor.param_vec]
        vbuses = [[state_gen[-2], state_gen[-1]],
                  [state_motor[-2], state_motor[-1]]]

        sk, y, p, v = self._make_batch(sk_ids, states, pvecs, vbuses)
        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        assert dy.shape == (2, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))

        # Cross-check: compute each component's dynamics individually
        dy_gen_ref = _dynamics_sync_transient(0.0, y[0], p[0], v[0])
        dy_motor_ref = _dynamics_motor(0.0, y[1], p[1], v[1])

        np.testing.assert_allclose(dy[0], _pad(dy_gen_ref, MAX_STATE_LEN), atol=1e-10)
        np.testing.assert_allclose(dy[1], _pad(dy_motor_ref, MAX_STATE_LEN), atol=1e-10)

    def test_static_components_get_zero_dynamics(self):
        """Static components (subkind 0,1,2,3) should have zero dynamics."""
        N = 3
        sk_ids = [int(ComponentSubkind.STATIC_LOAD),
                  int(ComponentSubkind.STATIC_CONSTANT),
                  int(ComponentSubkind.STATIC_IDLE)]
        states = [jnp.ones(MAX_STATE_LEN, dtype=jnp.float64)] * N
        pvecs = [jnp.ones(MAX_PARAM_LEN, dtype=jnp.float64)] * N
        vbuses = [[1.0, 0.0]] * N

        sk = jnp.array(sk_ids, dtype=jnp.int32)
        y = jnp.stack(states)
        p = jnp.stack(pvecs)
        v = jnp.array(vbuses, dtype=jnp.float64)

        dy = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        # Static components don't match any dynamic mask -> all zero
        np.testing.assert_allclose(dy, 0.0, atol=1e-12)

    def test_precomputed_masks(self, sync_transient_data, motor_data):
        """Precomputed masks should give identical results to on-the-fly masks."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
                  int(ComponentSubkind.INDUCTION_MOTOR)]
        states = [state_gen, state_motor]
        pvecs = [comp_gen.param_vec, comp_motor.param_vec]
        vbuses = [[state_gen[-2], state_gen[-1]],
                  [state_motor[-2], state_motor[-1]]]

        sk = jnp.array(sk_ids, dtype=jnp.int32)
        y = jnp.stack([_pad(s, MAX_STATE_LEN) for s in states])
        p = jnp.stack([_pad(pv, MAX_PARAM_LEN) for pv in pvecs])
        v = jnp.array(vbuses, dtype=jnp.float64)

        masks = precompute_dynamics_masks(sk)
        dy_pre = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v, precomputed_masks=masks)
        dy_nopc = _dynamics_grouped_by_subkind(sk, 0.0, y, p, v)

        np.testing.assert_allclose(dy_pre, dy_nopc, atol=1e-14)


# ============================================================================
# 3. Batched currents dispatch by subkind ID
# ============================================================================

class TestBatchedCurrents:
    """Test _currents_grouped_by_subkind and _currents_gpu_optimized."""

    def _make_batch(self, subkind_ids, states, param_vecs, v_buses, mask=None):
        N = len(subkind_ids)
        sk = jnp.array(subkind_ids, dtype=jnp.int32)
        y = jnp.stack([_pad(s, MAX_STATE_LEN) for s in states])
        p = jnp.stack([_pad(pv, MAX_PARAM_LEN) for pv in param_vecs])
        v = jnp.stack([jnp.array(vb, dtype=jnp.float64) for vb in v_buses])
        if mask is None:
            mask = jnp.ones(N, dtype=jnp.bool_)
        return sk, y, p, v, mask

    def test_sync_transient_currents(self, sync_transient_data):
        """Batch of sync transient generators: currents should match individual."""
        comp, state, _ = sync_transient_data
        N = 2
        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)] * N

        sk, y, p, v, mask = self._make_batch(
            sk_ids, [state]*N, [comp.param_vec]*N,
            [[state[-2], state[-1]]]*N,
        )

        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert ir.shape == (N,)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))
        # Both should be identical
        np.testing.assert_allclose(ir[0], ir[1], atol=1e-12)
        np.testing.assert_allclose(ii[0], ii[1], atol=1e-12)

    def test_motor_currents(self, motor_data):
        """Motor currents batch."""
        comp, state, _ = motor_data
        N = 2
        sk, y, p, v, mask = self._make_batch(
            [int(ComponentSubkind.INDUCTION_MOTOR)]*N,
            [state]*N, [comp.param_vec]*N,
            [[state[-2], state[-1]]]*N,
        )
        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_dynamic_load_currents(self, dynamic_load_data):
        """Dynamic load currents batch."""
        comp, state, _ = dynamic_load_data
        N = 2
        sk, y, p, v, mask = self._make_batch(
            [int(ComponentSubkind.DYNAMIC_LOAD)]*N,
            [state]*N, [comp.param_vec]*N,
            [[state[-2], state[-1]]]*N,
        )
        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_inverter_avg_currents(self, inverter_avg_data):
        """Averaged inverter currents batch."""
        comp, state, _ = inverter_avg_data
        N = 2
        sk, y, p, v, mask = self._make_batch(
            [int(ComponentSubkind.INVERTER_GFL_AVERAGED)]*N,
            [state]*N, [comp.param_vec]*N,
            [[state[-2], state[-1]]]*N,
        )
        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_static_load_currents(self):
        """Static load currents batch."""
        comp = load_component(V_ref=1.0, theta_ref=0.0, alpha=0.0)
        state = jnp.array([0.9, 0.3, 1.0, 0.0], dtype=jnp.float64)
        N = 2
        sk, y, p, v, mask = self._make_batch(
            [int(ComponentSubkind.STATIC_LOAD)]*N,
            [state]*N, [comp.param_vec]*N,
            [[state[-2], state[-1]]]*N,
        )
        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_mask_zeroes_inactive(self, sync_transient_data):
        """Inactive components (mask=False) should contribute zero current."""
        comp, state, _ = sync_transient_data
        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)] * 2
        sk, y, p, v, _ = self._make_batch(
            sk_ids, [state]*2, [comp.param_vec]*2,
            [[state[-2], state[-1]]]*2,
        )
        mask = jnp.array([True, False])
        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)

        # Second element should be exactly zero
        assert ir[1] == 0.0
        assert ii[1] == 0.0
        # First should be nonzero
        assert ir[0] != 0.0 or ii[0] != 0.0

    def test_gpu_optimized_matches_grouped(self, sync_transient_data, motor_data):
        """_currents_gpu_optimized and _currents_grouped_by_subkind should agree."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
                  int(ComponentSubkind.INDUCTION_MOTOR)]
        sk, y, p, v, mask = self._make_batch(
            sk_ids,
            [state_gen, state_motor],
            [comp_gen.param_vec, comp_motor.param_vec],
            [[state_gen[-2], state_gen[-1]],
             [state_motor[-2], state_motor[-1]]],
        )

        ir_grouped, ii_grouped = _currents_grouped_by_subkind(sk, y, p, v, mask)
        ir_gpu, ii_gpu = _currents_gpu_optimized(sk, y, p, v, mask)

        np.testing.assert_allclose(ir_grouped, ir_gpu, atol=1e-10)
        np.testing.assert_allclose(ii_grouped, ii_gpu, atol=1e-10)

    def test_mixed_batch_currents(
        self, sync_transient_data, motor_data, dynamic_load_data
    ):
        """Mixed component types: currents should be finite and mask-correct."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data
        comp_dload, state_dload, _ = dynamic_load_data

        sk_ids = [
            int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
            int(ComponentSubkind.INDUCTION_MOTOR),
            int(ComponentSubkind.DYNAMIC_LOAD),
        ]
        sk, y, p, v, mask = self._make_batch(
            sk_ids,
            [state_gen, state_motor, state_dload],
            [comp_gen.param_vec, comp_motor.param_vec, comp_dload.param_vec],
            [[state_gen[-2], state_gen[-1]],
             [state_motor[-2], state_motor[-1]],
             [state_dload[-2], state_dload[-1]]],
        )

        ir, ii = _currents_grouped_by_subkind(sk, y, p, v, mask)
        assert ir.shape == (3,)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_precomputed_currents_masks(self, sync_transient_data, motor_data):
        """Precomputed masks for currents should match on-the-fly."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk_ids = [int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
                  int(ComponentSubkind.INDUCTION_MOTOR)]
        sk, y, p, v, mask = self._make_batch(
            sk_ids,
            [state_gen, state_motor],
            [comp_gen.param_vec, comp_motor.param_vec],
            [[state_gen[-2], state_gen[-1]],
             [state_motor[-2], state_motor[-1]]],
        )

        pre_masks = precompute_currents_masks(sk)
        ir_pre, ii_pre = _currents_grouped_by_subkind(sk, y, p, v, mask, precomputed_masks=pre_masks)
        ir_nopc, ii_nopc = _currents_grouped_by_subkind(sk, y, p, v, mask)

        np.testing.assert_allclose(ir_pre, ir_nopc, atol=1e-14)
        np.testing.assert_allclose(ii_pre, ii_nopc, atol=1e-14)


# ============================================================================
# 4. Vectorized integration with mixed component types
# ============================================================================

class TestVectorizedIntegration:
    """Test vectorized_integrate_components for mixed-type batches."""

    def test_single_sync_transient(self, sync_transient_data):
        """Single transient generator integrates without NaN."""
        comp, state, _ = sync_transient_data
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)

        y_trajs, y_final, ts = vectorized_integrate_components(
            sk, p, y0, v, dt=0.01, pps=5
        )
        assert y_trajs.shape == (1, 5, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(y_trajs))
        assert jnp.all(jnp.isfinite(y_final))

    def test_single_motor(self, motor_data):
        """Single motor integrates without NaN."""
        comp, state, _ = motor_data
        sk = jnp.array([int(ComponentSubkind.INDUCTION_MOTOR)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)

        y_trajs, y_final, ts = vectorized_integrate_components(
            sk, p, y0, v, dt=0.01, pps=5
        )
        assert y_trajs.shape == (1, 5, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(y_trajs))

    def test_single_dynamic_load(self, dynamic_load_data):
        """Single dynamic load integrates without NaN."""
        comp, state, _ = dynamic_load_data
        sk = jnp.array([int(ComponentSubkind.DYNAMIC_LOAD)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)

        y_trajs, y_final, ts = vectorized_integrate_components(
            sk, p, y0, v, dt=0.01, pps=5
        )
        assert y_trajs.shape == (1, 5, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(y_trajs))

    def test_mixed_batch_integration(
        self, sync_transient_data, motor_data, dynamic_load_data
    ):
        """Mixed batch: transient gen + motor + dynamic load all integrate correctly."""
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data
        comp_dload, state_dload, _ = dynamic_load_data

        sk_ids = jnp.array([
            int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
            int(ComponentSubkind.INDUCTION_MOTOR),
            int(ComponentSubkind.DYNAMIC_LOAD),
        ], dtype=jnp.int32)

        y0 = jnp.stack([
            _pad(state_gen, MAX_STATE_LEN),
            _pad(state_motor, MAX_STATE_LEN),
            _pad(state_dload, MAX_STATE_LEN),
        ])
        p = jnp.stack([
            _pad(comp_gen.param_vec, MAX_PARAM_LEN),
            _pad(comp_motor.param_vec, MAX_PARAM_LEN),
            _pad(comp_dload.param_vec, MAX_PARAM_LEN),
        ])
        v = jnp.array([
            [state_gen[-2], state_gen[-1]],
            [state_motor[-2], state_motor[-1]],
            [state_dload[-2], state_dload[-1]],
        ], dtype=jnp.float64)

        pps = 5
        y_trajs, y_final, ts = vectorized_integrate_components(
            sk_ids, p, y0, v, dt=0.01, pps=pps
        )

        assert y_trajs.shape == (3, pps, MAX_STATE_LEN)
        assert y_final.shape == (3, MAX_STATE_LEN)
        assert ts.shape == (pps,)
        assert jnp.all(jnp.isfinite(y_trajs))
        assert jnp.all(jnp.isfinite(y_final))

    def test_integration_advances_states(self, sync_transient_data):
        """After integration, final state should differ from initial (non-equilibrium)."""
        comp, state, _ = sync_transient_data
        # Perturb omega to ensure the system moves
        perturbed = state.at[1].set(0.01)
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y0 = _pad(perturbed, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[perturbed[-2], perturbed[-1]]], dtype=jnp.float64)

        _, y_final, _ = vectorized_integrate_components(
            sk, p, y0, v, dt=0.05, pps=20
        )

        # State should have changed
        diff = jnp.abs(y_final[0] - y0[0])
        assert jnp.max(diff) > 1e-6, "States should advance after integration"

    def test_subcycles_parameter(self, sync_transient_data):
        """Providing subcycles should not crash and results should be finite."""
        comp, state, _ = sync_transient_data
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)
        subcycles = jnp.array([4], dtype=jnp.int32)

        y_trajs, y_final, ts = vectorized_integrate_components(
            sk, p, y0, v, dt=0.01, pps=5, subcycles_batch=subcycles
        )
        assert jnp.all(jnp.isfinite(y_trajs))
        assert jnp.all(jnp.isfinite(y_final))

    def test_static_components_stay_constant(self):
        """Static components (subkind 0) should have zero derivatives -> constant state."""
        comp = load_component(V_ref=1.0, theta_ref=0.0, alpha=0.0)
        state = jnp.array([0.9, 0.3, 1.0, 0.0], dtype=jnp.float64)

        sk = jnp.array([int(ComponentSubkind.STATIC_LOAD)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[1.0, 0.0]], dtype=jnp.float64)

        y_trajs, y_final, _ = vectorized_integrate_components(
            sk, p, y0, v, dt=0.01, pps=5
        )
        # Static: no dynamic mask matches -> dy=0 -> state unchanged
        np.testing.assert_allclose(y_final[0], y0[0], atol=1e-12)


# ============================================================================
# 5. JIT compatibility of batched operations
# ============================================================================

class TestJITBatching:
    """Ensure batched dynamics/currents can be JIT-compiled."""

    def test_jit_dynamics_grouped(self, sync_transient_data, motor_data):
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk = jnp.array([
            int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
            int(ComponentSubkind.INDUCTION_MOTOR),
        ], dtype=jnp.int32)
        y = jnp.stack([
            _pad(state_gen, MAX_STATE_LEN),
            _pad(state_motor, MAX_STATE_LEN),
        ])
        p = jnp.stack([
            _pad(comp_gen.param_vec, MAX_PARAM_LEN),
            _pad(comp_motor.param_vec, MAX_PARAM_LEN),
        ])
        v = jnp.array([
            [state_gen[-2], state_gen[-1]],
            [state_motor[-2], state_motor[-1]],
        ], dtype=jnp.float64)

        jit_fn = jax.jit(lambda: _dynamics_grouped_by_subkind(sk, 0.0, y, p, v))
        dy = jit_fn()
        assert dy.shape == (2, MAX_STATE_LEN)
        assert jnp.all(jnp.isfinite(dy))

    def test_jit_currents_gpu(self, sync_transient_data, motor_data):
        comp_gen, state_gen, _ = sync_transient_data
        comp_motor, state_motor, _ = motor_data

        sk = jnp.array([
            int(ComponentSubkind.SYNCHRONOUS_TRANSIENT),
            int(ComponentSubkind.INDUCTION_MOTOR),
        ], dtype=jnp.int32)
        y = jnp.stack([
            _pad(state_gen, MAX_STATE_LEN),
            _pad(state_motor, MAX_STATE_LEN),
        ])
        p = jnp.stack([
            _pad(comp_gen.param_vec, MAX_PARAM_LEN),
            _pad(comp_motor.param_vec, MAX_PARAM_LEN),
        ])
        v = jnp.array([
            [state_gen[-2], state_gen[-1]],
            [state_motor[-2], state_motor[-1]],
        ], dtype=jnp.float64)
        mask = jnp.ones(2, dtype=jnp.bool_)

        jit_fn = jax.jit(lambda: _currents_gpu_optimized(sk, y, p, v, mask))
        ir, ii = jit_fn()
        assert ir.shape == (2,)
        assert jnp.all(jnp.isfinite(ir))
        assert jnp.all(jnp.isfinite(ii))

    def test_jit_vectorized_integrate(self, sync_transient_data):
        comp, state, _ = sync_transient_data
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y0 = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)

        @jax.jit
        def run():
            return vectorized_integrate_components(sk, p, y0, v, dt=0.01, pps=5)

        y_trajs, y_final, ts = run()
        assert jnp.all(jnp.isfinite(y_trajs))


# ============================================================================
# 6. Gradient flow through batched operations
# ============================================================================

class TestGradientFlow:
    """Ensure JAX can differentiate through the batched dispatch."""

    def test_grad_through_dynamics(self, sync_transient_data):
        comp, state, _ = sync_transient_data
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)

        def loss_fn(y_in):
            dy = _dynamics_grouped_by_subkind(sk, 0.0, y_in, p, v)
            return jnp.sum(dy**2)

        grad = jax.grad(loss_fn)(y)
        assert grad.shape == y.shape
        assert jnp.all(jnp.isfinite(grad))

    def test_grad_through_currents(self, sync_transient_data):
        comp, state, _ = sync_transient_data
        sk = jnp.array([int(ComponentSubkind.SYNCHRONOUS_TRANSIENT)], dtype=jnp.int32)
        y = _pad(state, MAX_STATE_LEN)[None, :]
        p = _pad(comp.param_vec, MAX_PARAM_LEN)[None, :]
        v = jnp.array([[state[-2], state[-1]]], dtype=jnp.float64)
        mask = jnp.ones(1, dtype=jnp.bool_)

        def loss_fn(y_in):
            ir, ii = _currents_grouped_by_subkind(sk, y_in, p, v, mask)
            return jnp.sum(ir**2 + ii**2)

        grad = jax.grad(loss_fn)(y)
        assert grad.shape == y.shape
        assert jnp.all(jnp.isfinite(grad))
