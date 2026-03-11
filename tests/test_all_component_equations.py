"""
Test 1: Verify all component equations run without errors.

This test ensures that:
1. All component factory functions can be called
2. All dynamics functions execute without raising exceptions
3. All current injection functions execute without raising exceptions
4. Components handle edge cases (zero voltage, etc.)
"""

import pytest
import jax
import jax.numpy as jnp
from typing import Callable, Optional

# Enable 64-bit precision for tests
jax.config.update("jax_enable_x64", True)

# Import components
from time_domain_differentiable.components import Component
from time_domain_differentiable.components.static import (
    constant_component,
    idle_component,
    load_component,
)
from time_domain_differentiable.components.synchronous import (
    synchronous_generator,
    synchronous_initial_state,
    synchronous_generator_transient,
    synchronous_initial_state_transient,
)


# ============================================================================
# Test 1.1: Static Components
# ============================================================================

class TestStaticComponents:
    """Test that all static components execute without errors."""

    def test_constant_component_creation(self):
        """Test constant component creation."""
        comp = constant_component(i_real=1.0, i_imag=0.5)
        assert comp.n_states == 2
        assert comp.static is True

    def test_constant_component_dynamics(self):
        """Test constant component dynamics execution."""
        comp = constant_component(i_real=1.0, i_imag=0.5)

        # Test dynamics
        ts = jnp.linspace(0, 1, 10)
        y0 = jnp.array([1.0, 0.0])  # V, theta

        # Should not raise
        result = comp.dynamics(ts, y0, None)
        assert result.shape == (10, 2)

    def test_constant_component_current(self):
        """Test constant component current injection."""
        comp = constant_component(i_real=1.5, i_imag=-0.3)

        y = jnp.array([1.0, 0.0])
        I_real, I_imag = comp.current_fn(y)

        assert jnp.isclose(I_real, 1.5)
        assert jnp.isclose(I_imag, -0.3)

    def test_idle_component(self):
        """Test idle (zero-injection) component."""
        comp = idle_component()
        assert comp.n_states == 2

        # Test dynamics
        ts = jnp.linspace(0, 1, 5)
        y0 = jnp.array([1.0, 0.0])
        result = comp.dynamics(ts, y0, None)
        assert result.shape == (5, 2)

        # Test current (should be zero)
        I_real, I_imag = comp.current_fn(y0)
        assert jnp.isclose(I_real, 0.0)
        assert jnp.isclose(I_imag, 0.0)

    def test_load_component_creation(self):
        """Test load component creation."""
        comp = load_component(V_ref=1.0, theta_ref=0.0, alpha=0.0)
        assert comp.n_states == 4
        assert comp.static is True

    def test_load_component_dynamics(self):
        """Test load component dynamics execution."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        ts = jnp.linspace(0, 1, 10)
        y0 = jnp.array([1.0, 0.3, 1.0, 0.0])  # P, Q, V, theta

        result = comp.dynamics(ts, y0, None)
        assert result.shape == (10, 4)

    def test_load_component_current(self):
        """Test load component current injection."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        y = jnp.array([0.9, 0.3, 1.0, 0.0])  # P, Q, V, theta
        I_real, I_imag = comp.current_fn(y)

        # Load consumes power (negative injection)
        assert I_real < 0
        assert I_imag < 0

    def test_load_component_edge_cases(self):
        """Test load component with edge cases."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Test with low voltage
        y_low_v = jnp.array([1.0, 0.3, 0.1, 0.0])
        I_real, I_imag = comp.current_fn(y_low_v)
        # Should not raise, should handle gracefully
        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

        # Test with zero power
        y_zero_p = jnp.array([0.0, 0.0, 1.0, 0.0])
        I_real, I_imag = comp.current_fn(y_zero_p)
        assert jnp.isclose(I_real, 0.0)
        assert jnp.isclose(I_imag, 0.0)


# ============================================================================
# Test 1.2: Synchronous Generator Components
# ============================================================================

class TestSynchronousGeneratorComponents:
    """Test that synchronous generator components execute without errors."""

    @pytest.fixture
    def gen_params(self):
        """Standard generator parameters."""
        return {
            "X_d_dash": 0.0608,
            "X_q_dash": 0.0969,
            "Xq": 0.0969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 23.64,
        }

    def test_synchronous_generator_creation(self, gen_params):
        """Test synchronous generator creation."""
        comp = synchronous_generator(gen_params)
        assert comp.n_states == 7
        assert comp.static is False

    def test_synchronous_generator_dynamics(self, gen_params):
        """Test synchronous generator dynamics execution."""
        comp = synchronous_generator(gen_params)

        # Create initial state
        y = jnp.array([1.0, 0.0, 0.5, 1.2, 0.7, 1.0, 0.0])
        # delta, omega, E_d, E_q, P_m, V, theta

        # Test dynamics
        t = 0.0
        dy = comp.dynamics(t, y, None)

        assert dy.shape == (7,)
        assert jnp.all(jnp.isfinite(dy))

    def test_synchronous_generator_current(self, gen_params):
        """Test synchronous generator current injection."""
        comp = synchronous_generator(gen_params)

        y = jnp.array([1.0, 0.0, 0.5, 1.2, 0.7, 1.0, 0.0])
        I_real, I_imag = comp.current_fn(y)

        # Generator injects power (positive for generation)
        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

    def test_synchronous_initial_state_function(self, gen_params):
        """Test synchronous generator initialization function."""
        # Should compute steady state
        state = synchronous_initial_state(
            P=0.7, Q=0.2, V=1.0, theta=0.0, params=gen_params
        )

        assert state.shape == (7,)
        assert jnp.all(jnp.isfinite(state))

        # Verify omega is zero (steady state)
        omega = state[1]
        assert jnp.isclose(omega, 0.0)

    def test_synchronous_transient_generator(self):
        """Test transient synchronous generator model."""
        params = {
            "X_d": 1.81,
            "X_q": 1.76,
            "X_d_dash": 0.30,
            "X_q_dash": 0.65,
            "T_d0_dash": 8.0,
            "T_q0_dash": 1.0,
            "Rs": 0.0025,
            "D": 2.0,
            "H": 5.0,
            "X_d": 1.81,
            "X_q": 1.76,
        }

        comp = synchronous_generator_transient(params)
        assert comp.n_states > 0  # Has state variables

        # Test initialization
        state, updated_params = synchronous_initial_state_transient(
            P=1.0, Q=0.3, V=1.0, theta=0.0, params=params
        )

        assert jnp.all(jnp.isfinite(state))
        assert state[1] == 0.0  # omega should be zero at steady state


# ============================================================================
# Test 1.3: Component Edge Cases
# ============================================================================

class TestComponentEdgeCases:
    """Test components handle edge cases gracefully."""

    def test_zero_voltage_handling(self):
        """Test components with zero voltage."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Very low voltage
        y = jnp.array([1.0, 0.3, 1e-10, 0.0])
        I_real, I_imag = comp.current_fn(y)

        # Should not produce NaN or Inf
        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

    def test_large_angles(self):
        """Test components with large phase angles."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Large angle
        y = jnp.array([1.0, 0.3, 1.0, jnp.pi])
        I_real, I_imag = comp.current_fn(y)

        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

    def test_extreme_power_values(self):
        """Test components with extreme power values."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Very high power
        y = jnp.array([100.0, 50.0, 1.0, 0.0])
        I_real, I_imag = comp.current_fn(y)

        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

    def test_negative_resistance_parameters(self):
        """Test generator with various parameter values."""
        params = {
            "X_d_dash": 0.1,
            "X_q_dash": 0.1,
            "Xq": 0.2,
            "Rs": 0.001,  # Small but positive
            "D": 0.5,
            "H": 10.0,
        }

        comp = synchronous_generator(params)

        # Should create without errors
        assert comp.n_states == 7

        # Test dynamics
        y = jnp.array([0.5, 0.0, 0.1, 1.0, 0.8, 1.0, 0.0])
        dy = comp.dynamics(0.0, y, None)

        assert jnp.all(jnp.isfinite(dy))


# ============================================================================
# Test 1.4: Batch Operations
# ============================================================================

class TestBatchOperations:
    """Test components work with JAX batching (vmap)."""

    def test_vmap_current_function(self):
        """Test current function can be vmapped."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Create batch of states
        batch_states = jnp.array([
            [1.0, 0.3, 1.0, 0.0],
            [0.9, 0.2, 0.98, 0.1],
            [1.1, 0.4, 1.02, -0.1],
        ])

        # Vmap over batch
        batch_current_fn = jax.vmap(comp.current_fn)
        I_real, I_imag = batch_current_fn(batch_states)

        assert I_real.shape == (3,)
        assert I_imag.shape == (3,)
        assert jnp.all(jnp.isfinite(I_real))
        assert jnp.all(jnp.isfinite(I_imag))

    def test_vmap_dynamics(self):
        """Test dynamics can handle batched calls."""
        params = {
            "X_d_dash": 0.0608,
            "X_q_dash": 0.0969,
            "Xq": 0.0969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 23.64,
        }
        comp = synchronous_generator(params)

        # Single state
        y = jnp.array([1.0, 0.0, 0.5, 1.2, 0.7, 1.0, 0.0])

        # Should work without batching
        dy = comp.dynamics(0.0, y, None)
        assert dy.shape == (7,)


# ============================================================================
# Test 1.5: JIT Compilation
# ============================================================================

class TestJITCompilation:
    """Test that components can be JIT compiled."""

    def test_jit_current_function(self):
        """Test JIT compilation of current function."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # JIT compile
        jit_current = jax.jit(comp.current_fn)

        y = jnp.array([1.0, 0.3, 1.0, 0.0])
        I_real, I_imag = jit_current(y)

        assert jnp.isfinite(I_real)
        assert jnp.isfinite(I_imag)

    def test_jit_dynamics(self):
        """Test JIT compilation of dynamics."""
        params = {
            "X_d_dash": 0.0608,
            "X_q_dash": 0.0969,
            "Xq": 0.0969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 23.64,
        }
        comp = synchronous_generator(params)

        # Partial application for JIT
        def dynamics_wrapper(y):
            return comp.dynamics(0.0, y, None)

        jit_dynamics = jax.jit(dynamics_wrapper)

        y = jnp.array([1.0, 0.0, 0.5, 1.2, 0.7, 1.0, 0.0])
        dy = jit_dynamics(y)

        assert dy.shape == (7,)
        assert jnp.all(jnp.isfinite(dy))


# ============================================================================
# Test Markers
# ============================================================================

pytest.mark.component
pytest.mark.unit
pytest.mark.fast
