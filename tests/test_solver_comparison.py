"""
Test 3: Compare diffrax and rk4 solvers on components.

This test ensures that:
1. Both diffrax and rk4 solvers execute without errors
2. Both solvers produce reasonable results
3. Results are consistent between solvers (within tolerance)
4. Solvers handle stiff and non-stiff problems appropriately
"""

import pytest
import jax
import jax.numpy as jnp
from typing import Dict, Tuple

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Import components
from time_domain_differentiable.components import Component
from time_domain_differentiable.components.synchronous import (
    synchronous_generator,
    synchronous_initial_state,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network


# ============================================================================
# Test 3.1: Solver Execution Tests
# ============================================================================

class TestSolverExecution:
    """Test that both solvers execute without errors."""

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

    def test_diffrax_solver_executes(self, gen_params):
        """Test diffrax solver executes successfully."""
        print("\n[Test] Testing diffrax solver...")

        comp_diffrax = synchronous_generator(
            gen_params,
            integrator="diffrax",
            diffrax_solver="kvaerno5",
            rtol=1e-6,
            atol=1e-9,
        )

        # Initialize
        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)

        # Create simple network
        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])
        network = Network(G=G, B=B, components=[comp_diffrax])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        # Simulate
        sim = Simulator(network=network)
        result = sim.run(initial_state, t_final=0.3, num_points=31)

        print(f"[Test] ✓ Diffrax solver completed successfully")
        assert len(sim.history) > 0

    def test_rk4_solver_executes(self, gen_params):
        """Test rk4 solver executes successfully."""
        print("\n[Test] Testing rk4 solver...")

        comp_rk4 = synchronous_generator(
            gen_params,
            integrator="rk4",
        )

        # Initialize
        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)

        # Create simple network
        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])
        network = Network(G=G, B=B, components=[comp_rk4])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        # Simulate
        sim = Simulator(network=network)
        result = sim.run(initial_state, t_final=0.3, num_points=31)

        print(f"[Test] ✓ RK4 solver completed successfully")
        assert len(sim.history) > 0

    def test_all_rk_solvers_execute(self, gen_params):
        """Test all available RK solvers execute."""
        rk_solvers = ["rk1", "rk2", "rk3", "rk4", "rk5"]

        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)
        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])

        for solver_name in rk_solvers:
            print(f"\n[Test] Testing {solver_name} solver...")

            comp = synchronous_generator(gen_params, integrator=solver_name)
            network = Network(G=G, B=B, components=[comp])

            initial_state = jnp.zeros((1, 1, 7))
            initial_state = initial_state.at[0, 0, :].set(y_init)

            sim = Simulator(network=network)
            result = sim.run(initial_state, t_final=0.1, num_points=11)

            assert len(sim.history) > 0, f"{solver_name} failed to execute"
            print(f"[Test] ✓ {solver_name} completed successfully")


# ============================================================================
# Test 3.2: Solver Accuracy Comparison
# ============================================================================

class TestSolverAccuracy:
    """Compare accuracy between diffrax and rk4 solvers."""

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

    def test_diffrax_vs_rk4_comparison(self, gen_params):
        """Compare diffrax and rk4 on same problem."""
        print("\n[Test] Comparing diffrax vs rk4...")

        # Create two components with different solvers
        comp_diffrax = synchronous_generator(
            gen_params,
            integrator="diffrax",
            diffrax_solver="dopri5",  # 5th order adaptive
            rtol=1e-8,
            atol=1e-11,
        )

        comp_rk4 = synchronous_generator(
            gen_params,
            integrator="rk4",
        )

        # Same initial condition
        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)

        # Create networks
        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])

        network_diffrax = Network(G=G, B=B, components=[comp_diffrax])
        network_rk4 = Network(G=G, B=B, components=[comp_rk4])

        # Same initial state
        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        # Run both simulations
        sim_diffrax = Simulator(network=network_diffrax)
        sim_rk4 = Simulator(network=network_rk4)

        # Add same disturbance to both
        for sim in [sim_diffrax, sim_rk4]:
            sim.add_step_event(
                bus_idx=0,
                comp_idx=0,
                indices=[4],  # P_m
                deltas=[0.2],
                T_event=0.1,
            )

        result_diffrax = sim_diffrax.run(initial_state, t_final=0.3, num_points=31)
        result_rk4 = sim_rk4.run(initial_state, t_final=0.3, num_points=31)

        # Extract states
        times_diffrax = jnp.array([t for t, _ in sim_diffrax.history])
        states_diffrax = jnp.array([state for _, state in sim_diffrax.history])

        times_rk4 = jnp.array([t for t, _ in sim_rk4.history])
        states_rk4 = jnp.array([state for _, state in sim_rk4.history])

        # Compare key states (omega, delta)
        omega_diffrax = states_diffrax[:, 0, 0, 1]
        omega_rk4 = states_rk4[:, 0, 0, 1]

        delta_diffrax = states_diffrax[:, 0, 0, 0]
        delta_rk4 = states_rk4[:, 0, 0, 0]

        # Compute max difference
        omega_diff = jnp.max(jnp.abs(omega_diffrax - omega_rk4))
        delta_diff = jnp.max(jnp.abs(delta_diffrax - delta_rk4))

        print(f"[Test] Max omega difference: {omega_diff:.2e}")
        print(f"[Test] Max delta difference: {delta_diff:.2e}")

        # Solvers should give similar results (within reasonable tolerance)
        # RK4 is 4th order, dopri5 is 5th order, so small differences expected
        tolerance = 1e-4  # Relaxed tolerance for different order methods

        assert omega_diff < tolerance, f"Omega difference too large: {omega_diff}"
        assert delta_diff < tolerance, f"Delta difference too large: {delta_diff}"

        print("[Test] ✓ Solvers produced consistent results")

    def test_rk4_vs_rk5_comparison(self, gen_params):
        """Compare rk4 and rk5 (both explicit RK methods)."""
        print("\n[Test] Comparing rk4 vs rk5...")

        comp_rk4 = synchronous_generator(gen_params, integrator="rk4")
        comp_rk5 = synchronous_generator(gen_params, integrator="rk5")

        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)

        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])

        network_rk4 = Network(G=G, B=B, components=[comp_rk4])
        network_rk5 = Network(G=G, B=B, components=[comp_rk5])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        sim_rk4 = Simulator(network=network_rk4)
        sim_rk5 = Simulator(network=network_rk5)

        # Add disturbance
        for sim in [sim_rk4, sim_rk5]:
            sim.add_step_event(bus_idx=0, comp_idx=0, indices=[4], deltas=[0.2], T_event=0.1)

        sim_rk4.run(initial_state, t_final=0.3, num_points=31)
        sim_rk5.run(initial_state, t_final=0.3, num_points=31)

        # Extract states
        states_rk4 = jnp.array([state for _, state in sim_rk4.history])
        states_rk5 = jnp.array([state for _, state in sim_rk5.history])

        omega_rk4 = states_rk4[:, 0, 0, 1]
        omega_rk5 = states_rk5[:, 0, 0, 1]

        omega_diff = jnp.max(jnp.abs(omega_rk4 - omega_rk5))

        print(f"[Test] Max omega difference (RK4 vs RK5): {omega_diff:.2e}")

        # RK5 should be more accurate, but both should be close
        tolerance = 5e-5
        assert omega_diff < tolerance, f"RK4 vs RK5 difference too large: {omega_diff}"

        print("[Test] ✓ RK4 and RK5 produced consistent results")


# ============================================================================
# Test 3.3: Solver Performance on Different Problem Types
# ============================================================================

class TestSolverPerformance:
    """Test solver performance on stiff vs non-stiff problems."""

    @pytest.fixture
    def stiff_gen_params(self):
        """Parameters that create stiff problem (fast transients)."""
        return {
            "X_d_dash": 0.01,  # Very small (fast electrical transients)
            "X_q_dash": 0.01,
            "Xq": 0.1,
            "Rs": 0.001,
            "D": 5.0,  # High damping
            "H": 1.0,  # Low inertia (fast mechanical response)
        }

    @pytest.fixture
    def nonstiff_gen_params(self):
        """Parameters that create non-stiff problem."""
        return {
            "X_d_dash": 0.3,
            "X_q_dash": 0.3,
            "Xq": 0.5,
            "Rs": 0.01,
            "D": 2.0,
            "H": 10.0,  # High inertia (slow mechanical response)
        }

    def test_diffrax_on_stiff_problem(self, stiff_gen_params):
        """Test diffrax handles stiff problem (should work well)."""
        print("\n[Test] Testing diffrax on stiff problem...")

        comp = synchronous_generator(
            stiff_gen_params,
            integrator="diffrax",
            diffrax_solver="kvaerno5",  # Implicit solver for stiff problems
            rtol=1e-6,
            atol=1e-9,
        )

        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, stiff_gen_params)

        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])
        network = Network(G=G, B=B, components=[comp])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        sim = Simulator(network=network)
        sim.add_step_event(bus_idx=0, comp_idx=0, indices=[4], deltas=[0.3], T_event=0.05)

        result = sim.run(initial_state, t_final=0.2, num_points=21)

        assert len(sim.history) > 0
        print("[Test] ✓ Diffrax handled stiff problem successfully")

    def test_rk4_on_nonstiff_problem(self, nonstiff_gen_params):
        """Test rk4 handles non-stiff problem (should work well)."""
        print("\n[Test] Testing rk4 on non-stiff problem...")

        comp = synchronous_generator(
            nonstiff_gen_params,
            integrator="rk4",
        )

        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, nonstiff_gen_params)

        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])
        network = Network(G=G, B=B, components=[comp])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        sim = Simulator(network=network)
        sim.add_step_event(bus_idx=0, comp_idx=0, indices=[4], deltas=[0.2], T_event=0.05)

        result = sim.run(initial_state, t_final=0.2, num_points=21)

        assert len(sim.history) > 0
        print("[Test] ✓ RK4 handled non-stiff problem successfully")


# ============================================================================
# Test 3.4: Solver Convergence Tests
# ============================================================================

class TestSolverConvergence:
    """Test that solvers converge as timestep decreases."""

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

    def test_rk4_convergence_with_timestep(self, gen_params):
        """Test that RK4 converges as timestep decreases."""
        print("\n[Test] Testing RK4 convergence with timestep refinement...")

        comp = synchronous_generator(gen_params, integrator="rk4")

        y_init = synchronous_initial_state(0.7, 0.2, 1.0, 0.0, gen_params)

        G = jnp.array([[0.0]])
        B = jnp.array([[0.1]])
        network = Network(G=G, B=B, components=[comp])

        initial_state = jnp.zeros((1, 1, 7))
        initial_state = initial_state.at[0, 0, :].set(y_init)

        # Run with different timesteps
        num_points_list = [11, 21, 41]  # Decreasing timestep
        omega_final_values = []

        for num_points in num_points_list:
            sim = Simulator(network=network)
            sim.add_step_event(bus_idx=0, comp_idx=0, indices=[4], deltas=[0.2], T_event=0.05)

            sim.run(initial_state, t_final=0.2, num_points=num_points)

            states = jnp.array([state for _, state in sim.history])
            omega_final = states[-1, 0, 0, 1]
            omega_final_values.append(omega_final)

            print(f"[Test] num_points={num_points}, omega_final={omega_final:.6f}")

        # Check that solution converges (differences decrease)
        diff_coarse = abs(omega_final_values[1] - omega_final_values[0])
        diff_fine = abs(omega_final_values[2] - omega_final_values[1])

        print(f"[Test] Coarse diff: {diff_coarse:.2e}, Fine diff: {diff_fine:.2e}")

        # Fine diff should be smaller (convergence)
        assert diff_fine < diff_coarse, "Solution not converging with timestep refinement"

        print("[Test] ✓ RK4 shows convergence with timestep refinement")


# ============================================================================
# Test Markers
# ============================================================================

pytest.mark.component
pytest.mark.solver
pytest.mark.integration
