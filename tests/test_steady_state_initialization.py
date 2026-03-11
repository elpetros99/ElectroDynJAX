"""
Test 2: Verify components initialized at steady state remain constant.

This test ensures that:
1. Initialization functions correctly compute steady-state
2. Components at steady state have zero time derivatives
3. Simulations starting from steady state remain constant (within tolerance)
4. No drift occurs during a 0.3s simulation
"""

import pytest
import jax
import jax.numpy as jnp
from typing import Dict

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Import components and initialization
from time_domain_differentiable.components import Component
from time_domain_differentiable.components.static import load_component
from time_domain_differentiable.components.synchronous import (
    synchronous_generator,
    synchronous_initial_state,
    synchronous_generator_transient,
    synchronous_initial_state_transient,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network


# ============================================================================
# Test 2.1: Steady State Derivatives are Zero
# ============================================================================

class TestSteadyStateDerivatives:
    """Test that steady-state initialization produces zero derivatives."""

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

    def test_synchronous_generator_zero_derivatives(self, gen_params):
        """Test that initialized generator has zero derivatives at steady state."""
        # Operating point
        P = 0.7
        Q = 0.2
        V = 1.0
        theta = 0.0

        # Create component and initialize
        comp = synchronous_generator(gen_params)
        y_ss = synchronous_initial_state(P, Q, V, theta, gen_params)

        # Compute derivatives at steady state
        dy = comp.dynamics(0.0, y_ss, None)

        # All derivatives should be zero (or very close)
        # Note: delta_dot = omega, so we check omega is zero
        # and the other derivatives are zero

        omega = y_ss[1]
        assert jnp.abs(omega) < 1e-10, f"Omega should be zero, got {omega}"

        # Check other derivatives (indices 2-4 are E_d, E_q, P_m which should be constant)
        assert jnp.abs(dy[2]) < 1e-10, f"dE_d/dt should be zero, got {dy[2]}"
        assert jnp.abs(dy[3]) < 1e-10, f"dE_q/dt should be zero, got {dy[3]}"
        assert jnp.abs(dy[4]) < 1e-10, f"dP_m/dt should be zero, got {dy[4]}"

        # domega/dt should also be zero at steady state
        assert jnp.abs(dy[1]) < 1e-6, f"domega/dt should be ~zero, got {dy[1]}"

    def test_load_component_steady_state(self):
        """Test load component at steady state."""
        comp = load_component(V_ref=1.0, theta_ref=0.0)

        # Load state: P, Q, V, theta
        P = 1.0
        Q = 0.3
        V = 1.0
        theta = 0.0

        y_ss = jnp.array([P, Q, V, theta])

        # For static load, there are no dynamics - it just tracks voltage
        # So we verify current injection is correct
        I_real, I_imag = comp.current_fn(y_ss)

        # Power balance: S = V * conj(I)
        S_expected = P + 1j * Q
        V_complex = V * jnp.exp(1j * theta)
        I_computed = I_real + 1j * I_imag
        S_computed = -V_complex * jnp.conj(I_computed)  # Negative for load

        assert jnp.abs(S_computed.real - P) < 1e-10
        assert jnp.abs(S_computed.imag - Q) < 1e-10

    def test_transient_generator_zero_derivatives(self):
        """Test transient generator model at steady state."""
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
        }

        # Initialize at steady state
        y_ss, params_updated = synchronous_initial_state_transient(
            P=1.0, Q=0.3, V=1.0, theta=0.0, params=params
        )

        # Create component
        comp = synchronous_generator_transient(params_updated)

        # Check omega is zero
        omega_idx = 1  # Second state is omega
        assert jnp.abs(y_ss[omega_idx]) < 1e-10

        # Compute derivatives
        dy = comp.dynamics(0.0, y_ss, None)

        # domega/dt should be zero (or very small)
        assert jnp.abs(dy[omega_idx]) < 1e-6, f"domega/dt should be ~zero, got {dy[omega_idx]}"


# ============================================================================
# Test 2.2: Simulation from Steady State Remains Constant
# ============================================================================

class TestSteadyStateSimulation:
    """Test that simulations from steady state remain constant."""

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

    def test_generator_stays_constant_no_disturbance(self, gen_params):
        """Test generator stays at steady state during simulation with no events."""
        # Create a simple 1-bus system with just a generator
        print("\n[Test] Creating 1-bus system with generator...")

        P = 0.7
        Q = 0.2
        V = 1.0
        theta = 0.0

        # Create component
        comp = synchronous_generator(gen_params)
        y_init = synchronous_initial_state(P, Q, V, theta, gen_params)

        # Create simple network (1 bus, trivial admittance)
        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])  # Small shunt susceptance

        network = Network(G=G, B=B, components=[comp])

        # Initial state array (1 bus, 1 component, 7 states)
        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        # Create simulator (no events)
        sim = Simulator(network=network)

        # Run for 0.3 seconds
        print("[Test] Running 0.3s simulation...")
        result = sim.run(initial_state, t_final=0.3, num_points=31)

        # Extract states over time
        if len(sim.history) > 0:
            states = jnp.array([state for _, state in sim.history])

            # Generator states: delta, omega, E_d, E_q, P_m, V, theta
            delta = states[:, 0, 0, 0]
            omega = states[:, 0, 0, 1]
            E_d = states[:, 0, 0, 2]
            E_q = states[:, 0, 0, 3]
            P_m = states[:, 0, 0, 4]

            # Check all states remain constant (within tolerance)
            tolerance = 1e-6

            delta_drift = jnp.max(jnp.abs(delta - delta[0]))
            omega_drift = jnp.max(jnp.abs(omega - omega[0]))
            E_d_drift = jnp.max(jnp.abs(E_d - E_d[0]))
            E_q_drift = jnp.max(jnp.abs(E_q - E_q[0]))
            P_m_drift = jnp.max(jnp.abs(P_m - P_m[0]))

            print(f"[Test] Delta drift: {delta_drift:.2e}")
            print(f"[Test] Omega drift: {omega_drift:.2e}")
            print(f"[Test] E_d drift: {E_d_drift:.2e}")
            print(f"[Test] E_q drift: {E_q_drift:.2e}")
            print(f"[Test] P_m drift: {P_m_drift:.2e}")

            assert omega_drift < tolerance, f"Omega drifted by {omega_drift}"
            assert E_d_drift < tolerance, f"E_d drifted by {E_d_drift}"
            assert E_q_drift < tolerance, f"E_q drifted by {E_q_drift}"
            assert P_m_drift < tolerance, f"P_m drifted by {P_m_drift}"

            # Delta can change slightly due to omega (but omega should be ~zero)
            assert delta_drift < 1e-5, f"Delta drifted by {delta_drift}"

            print("[Test] ✓ All states remained constant!")

    def test_multiple_components_steady_state(self):
        """Test system with multiple components at steady state."""
        print("\n[Test] Creating 3-bus system (2 gens + 1 load)...")

        # Generator parameters
        gen1_params = {
            "X_d_dash": 0.0608,
            "X_q_dash": 0.0969,
            "Xq": 0.0969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 23.64,
        }

        gen2_params = {
            "X_d_dash": 0.1198,
            "X_q_dash": 0.1969,
            "Xq": 0.1969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 6.4,
        }

        # Create components
        gen1 = synchronous_generator(gen1_params)
        gen2 = synchronous_generator(gen2_params)
        load1 = load_component(V_ref=1.0, theta_ref=0.0)

        # Initialize at steady state
        gen1_state = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen1_params)
        gen2_state = synchronous_initial_state(0.85, 0.1, 1.0, 0.0, gen2_params)
        load1_state = jnp.array([1.5, 0.5, 1.0, 0.0])  # P, Q, V, theta

        # Create network (simplified 3x3 admittance)
        G = jnp.array([
            [0.1, -0.05, -0.05],
            [-0.05, 0.1, -0.05],
            [-0.05, -0.05, 0.1],
        ])
        B = jnp.array([
            [0.2, -0.1, -0.1],
            [-0.1, 0.2, -0.1],
            [-0.1, -0.1, 0.2],
        ])

        network = Network(G=G, B=B, components=[gen1, gen2, load1])

        # Build initial state
        initial_state = jnp.zeros((3, 1, 7))  # Max 7 states
        initial_state = initial_state.at[0, 0, :7].set(gen1_state)
        initial_state = initial_state.at[1, 0, :7].set(gen2_state)
        initial_state = initial_state.at[2, 0, :4].set(load1_state)

        # Simulate
        sim = Simulator(network=network)
        print("[Test] Running 0.3s simulation...")
        result = sim.run(initial_state, t_final=0.3, num_points=31)

        # Check generators stayed at steady state
        if len(sim.history) > 0:
            states = jnp.array([state for _, state in sim.history])

            # Gen 1 omega
            gen1_omega = states[:, 0, 0, 1]
            gen1_omega_drift = jnp.max(jnp.abs(gen1_omega - gen1_omega[0]))

            # Gen 2 omega
            gen2_omega = states[:, 1, 0, 1]
            gen2_omega_drift = jnp.max(jnp.abs(gen2_omega - gen2_omega[0]))

            print(f"[Test] Gen 1 omega drift: {gen1_omega_drift:.2e}")
            print(f"[Test] Gen 2 omega drift: {gen2_omega_drift:.2e}")

            tolerance = 1e-5  # Slightly relaxed for multi-component system
            assert gen1_omega_drift < tolerance, f"Gen 1 omega drifted by {gen1_omega_drift}"
            assert gen2_omega_drift < tolerance, f"Gen 2 omega drifted by {gen2_omega_drift}"

            print("[Test] ✓ Multi-component system remained at steady state!")


# ============================================================================
# Test 2.3: Power Balance at Steady State
# ============================================================================

class TestPowerBalance:
    """Test that power balance is maintained at steady state."""

    def test_power_injection_balance(self):
        """Test that P_gen = P_load at steady state."""
        gen_params = {
            "X_d_dash": 0.0608,
            "X_q_dash": 0.0969,
            "Xq": 0.0969,
            "Rs": 0.0,
            "D": 1.0,
            "H": 23.64,
        }

        # Generator
        P_gen = 1.5
        Q_gen = 0.5
        V = 1.0
        theta = 0.0

        gen = synchronous_generator(gen_params)
        gen_state = synchronous_initial_state(P_gen, Q_gen, V, theta, gen_params)

        # Compute generator current
        I_gen_real, I_gen_imag = gen.current_fn(gen_state)

        # Compute power from current
        V_complex = V * jnp.exp(1j * theta)
        I_gen = I_gen_real + 1j * I_gen_imag
        S_gen = V_complex * jnp.conj(I_gen)

        print(f"\n[Test] Generator:")
        print(f"  Target: P={P_gen:.4f}, Q={Q_gen:.4f}")
        print(f"  Actual: P={S_gen.real:.4f}, Q={S_gen.imag:.4f}")

        # Should match within tolerance
        assert jnp.abs(S_gen.real - P_gen) < 1e-4
        assert jnp.abs(S_gen.imag - Q_gen) < 1e-4


# ============================================================================
# Test Markers
# ============================================================================

pytest.mark.component
pytest.mark.integration
pytest.mark.slow  # These tests run simulations
