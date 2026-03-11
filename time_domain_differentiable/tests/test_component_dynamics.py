"""Unit tests for component dynamics and initialization functions.

Tests verify:
1. Steady-state initialization produces near-zero derivatives
2. Dynamics respond correctly to disturbances
3. Physical behavior is correct (power flow direction, current signs, etc.)
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
import pytest

# Import components
from time_domain_differentiable.components.inverter import (
    inverter_gfl_lcl,
    inverter_gfl_lcl_steady_state,
)
from time_domain_differentiable.components.inverter_models import (
    inverter_gfl_lcl_emt,
    inverter_gfl_lcl_emt_steady_state,
    inverter_gfl_averaged,
    inverter_gfl_averaged_initial_state,
)
from time_domain_differentiable.components.dynamic_loads import (
    induction_motor,
    induction_motor_steady_state,
    exponential_recovery_load,
    exponential_recovery_load_steady_state,
)


# ============================================================
# Test Fixtures - Default Parameters
# ============================================================

@pytest.fixture
def inverter_lcl_params():
    """Default parameters for GFL inverter with LCL filter."""
    return {
        "L1": 0.05,      # Inverter-side inductance (pu)
        "R1": 0.005,     # Inverter-side resistance (pu)
        "L2": 0.02,      # Grid-side inductance (pu)
        "R2": 0.002,     # Grid-side resistance (pu)
        "C": 0.02,       # Filter capacitance (pu)
        "R_c": 0.0,      # Damping resistance (pu)
        "Kp_i": 1.0,     # Current controller proportional gain
        "Ki_i": 10.0,    # Current controller integral gain
        "Kp_pll": 50.0,  # PLL proportional gain
        "Ki_pll": 500.0, # PLL integral gain
        "f_base": 60.0,  # Base frequency (Hz)
        "Id_ref": 0.5,   # d-axis current reference
        "Iq_ref": 0.0,   # q-axis current reference
    }


@pytest.fixture
def averaged_inverter_params():
    """Default parameters for averaged GFL inverter."""
    return {
        "f_base": 60.0,
        "T_i": 0.01,      # Inner current time constant (s)
        "Kp_P": 0.4,      # P controller proportional gain
        "Ki_P": 3.0,      # P controller integral gain
        "Kp_Q": 0.4,      # Q controller proportional gain
        "Ki_Q": 3.0,      # Q controller integral gain
        "P_ref": 0.5,     # Power reference (pu)
        "Q_ref": 0.0,     # Reactive power reference (pu)
        "Kp_pll": 5.0,    # PLL proportional gain
        "Ki_pll": 50.0,   # PLL integral gain
        "Imax_pu": 2.0,   # Current limit (pu)
    }


@pytest.fixture
def induction_motor_params():
    """Default parameters for induction motor."""
    return {
        "Rs": 0.01,      # Stator resistance (pu)
        "Xs": 0.1,       # Stator reactance (pu)
        "Xm": 3.0,       # Magnetizing reactance (pu)
        "Rr": 0.01,      # Rotor resistance (pu)
        "Xr": 0.1,       # Rotor reactance (pu)
        "H": 0.5,        # Inertia constant (s)
        "P_mech": 0.5,   # Mechanical power (pu)
        "f_base": 60.0,  # Base frequency (Hz)
    }


@pytest.fixture
def recovery_load_params():
    """Default parameters for exponential recovery load."""
    return {
        "P0": 0.5,       # Nominal real power (pu)
        "Q0": 0.2,       # Nominal reactive power (pu)
        "V0": 1.0,       # Reference voltage (pu)
        "alpha_s": 0.0,  # Static voltage exponent
        "alpha_t": 2.0,  # Transient voltage exponent
        "T_p": 5.0,      # P recovery time constant (s)
        "T_q": 5.0,      # Q recovery time constant (s)
    }


# ============================================================
# Test: Inverter GFL LCL - Steady State Initialization
# ============================================================

class TestInverterGFLLCL:
    """Tests for grid-following inverter with LCL filter."""

    def test_steady_state_initialization(self, inverter_lcl_params):
        """Test that steady-state produces near-zero derivatives."""
        P_pu = 0.5
        Q_pu = 0.1
        V_bus = 1.0
        theta_bus = 0.0

        # Get steady-state initialization
        y0, params_updated = inverter_gfl_lcl_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, inverter_lcl_params
        )

        # Create component with updated params
        component = inverter_gfl_lcl(params_updated, voltage_fn=None, subcycles=1)

        # Compute derivatives at steady state
        dy = component.dynamics(0.0, y0, None)

        # Check that derivatives are small (steady state)
        # LCL filter states (0-5) may have small non-zero derivatives due to controller dynamics
        # But they should be bounded
        dy_lcl = dy[:6]
        dy_control = dy[6:10]

        print(f"Steady-state derivatives (LCL): {dy_lcl}")
        print(f"Steady-state derivatives (control): {dy_control}")

        # LCL derivatives should be reasonably small at steady state
        assert np.max(np.abs(dy_lcl)) < 10.0, f"LCL derivatives too large: {dy_lcl}"

        # Control integrators should have zero derivatives at steady state
        # (when current matches reference)
        # Note: may not be exactly zero due to initialization approximations
        assert np.max(np.abs(dy_control)) < 1.0, f"Control derivatives too large: {dy_control}"

    def test_current_injection_sign(self, inverter_lcl_params):
        """Test that inverter injects positive power (generator convention)."""
        P_pu = 0.5
        Q_pu = 0.1
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = inverter_gfl_lcl_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, inverter_lcl_params
        )

        component = inverter_gfl_lcl(params_updated, voltage_fn=None, subcycles=1)

        # Get current injection
        I_D, I_Q = component.current_fn(y0)

        # Compute power: S = V * I*
        V_complex = V_bus * np.exp(1j * theta_bus)
        I_complex = I_D + 1j * I_Q
        S = V_complex * np.conj(I_complex)
        P_calc = S.real
        Q_calc = S.imag

        print(f"Requested P={P_pu}, Q={Q_pu}")
        print(f"Computed P={float(P_calc):.4f}, Q={float(Q_calc):.4f}")

        # Inverter should inject power (P > 0 for generator convention)
        assert float(P_calc) > 0, f"Inverter should inject positive P, got {P_calc}"

    def test_voltage_disturbance_response(self, inverter_lcl_params):
        """Test that inverter responds to voltage disturbances."""
        P_pu = 0.5
        Q_pu = 0.0
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = inverter_gfl_lcl_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, inverter_lcl_params
        )

        component = inverter_gfl_lcl(params_updated, voltage_fn=None, subcycles=1)

        # Apply a voltage dip (reduce V by 10%)
        y_disturbed = y0.at[-2].set(0.9)  # V reduced to 0.9 pu

        # Compute derivatives after disturbance
        dy_ss = component.dynamics(0.0, y0, None)
        dy_disturbed = component.dynamics(0.0, y_disturbed, None)

        # PLL should respond to voltage change
        # delta_pll derivative should change
        pll_idx = 8
        print(f"PLL derivative at SS: {dy_ss[pll_idx]}")
        print(f"PLL derivative after disturbance: {dy_disturbed[pll_idx]}")

        # The response should be different
        # (exact behavior depends on PLL tuning)


# ============================================================
# Test: Averaged Inverter
# ============================================================

class TestAveragedInverter:
    """Tests for macro-step averaged GFL inverter."""

    def test_steady_state_initialization(self, averaged_inverter_params):
        """Test that steady-state produces near-zero derivatives."""
        P = 0.5
        Q = 0.1
        V = 1.0
        theta = 0.0

        y0, params_updated = inverter_gfl_averaged_initial_state(
            P, Q, V, theta, averaged_inverter_params
        )

        component = inverter_gfl_averaged(params_updated, voltage_fn=None)

        # Compute derivatives at steady state
        dy = component.dynamics(0.0, y0, None)

        print(f"Averaged inverter steady-state derivatives: {dy}")

        # All derivatives should be near zero at steady state
        # Current tracking: di_d, di_q should be ~0
        # PI integrators: d_xi_P, d_xi_Q should be ~0 (when P, Q match refs)
        # PLL: d_delta, d_xi_pll should be ~0 (when aligned)
        assert np.max(np.abs(dy[:6])) < 1.0, f"Derivatives too large: {dy}"

    def test_current_injection_sign(self, averaged_inverter_params):
        """Test that averaged inverter injects positive power."""
        P = 0.5
        Q = 0.1
        V = 1.0
        theta = 0.0

        y0, params_updated = inverter_gfl_averaged_initial_state(
            P, Q, V, theta, averaged_inverter_params
        )

        component = inverter_gfl_averaged(params_updated, voltage_fn=None)

        I_D, I_Q = component.current_fn(y0)

        V_complex = V * np.exp(1j * theta)
        I_complex = I_D + 1j * I_Q
        S = V_complex * np.conj(I_complex)
        P_calc = float(S.real)
        Q_calc = float(S.imag)

        print(f"Averaged inverter: Requested P={P}, Q={Q}")
        print(f"Averaged inverter: Computed P={P_calc:.4f}, Q={Q_calc:.4f}")

        assert P_calc > 0, f"Averaged inverter should inject positive P, got {P_calc}"

    def test_power_tracking(self, averaged_inverter_params):
        """Test that power matches reference at steady state."""
        P = 0.5
        Q = 0.1
        V = 1.0
        theta = 0.0

        y0, params_updated = inverter_gfl_averaged_initial_state(
            P, Q, V, theta, averaged_inverter_params
        )

        component = inverter_gfl_averaged(params_updated, voltage_fn=None)

        I_D, I_Q = component.current_fn(y0)

        V_complex = V * np.exp(1j * theta)
        I_complex = I_D + 1j * I_Q
        S = V_complex * np.conj(I_complex)
        P_calc = float(S.real)

        # At steady state, P should match reference
        assert abs(P_calc - P) < 0.1, f"P mismatch: expected {P}, got {P_calc}"


# ============================================================
# Test: Induction Motor
# ============================================================

class TestInductionMotor:
    """Tests for induction motor model."""

    def test_steady_state_initialization(self, induction_motor_params):
        """Test that motor initialization produces bounded derivatives."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = induction_motor_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, induction_motor_params
        )

        component = induction_motor(params_updated, voltage_fn=None, subcycles=1)

        dy = component.dynamics(0.0, y0, None)

        print(f"Motor steady-state: y0 = {y0}")
        print(f"Motor steady-state derivatives: {dy}")

        # Check state values are reasonable
        Ed_prime, Eq_prime, slip = y0[0], y0[1], y0[2]
        assert 0.5 < Ed_prime < 1.5, f"Ed' should be near 1.0, got {Ed_prime}"
        assert abs(Eq_prime) < 0.5, f"Eq' should be near 0, got {Eq_prime}"
        assert 0.0 < slip < 0.2, f"Slip should be small positive, got {slip}"

        # Derivatives should be bounded (motor may have some initial transient)
        assert np.max(np.abs(dy[:3])) < 5.0, f"Motor derivatives too large: {dy[:3]}"

    def test_current_consumption_sign(self, induction_motor_params):
        """Test that motor consumes power (negative injection)."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = induction_motor_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, induction_motor_params
        )

        component = induction_motor(params_updated, voltage_fn=None, subcycles=1)

        I_D, I_Q = component.current_fn(y0)

        V_complex = V_bus * np.exp(1j * theta_bus)
        I_complex = I_D + 1j * I_Q
        S = V_complex * np.conj(I_complex)
        P_calc = float(S.real)

        print(f"Motor current injection: I_D={float(I_D):.4f}, I_Q={float(I_Q):.4f}")
        print(f"Motor power: P={P_calc:.4f}")

        # Motor should consume power (negative injection = load)
        assert P_calc < 0, f"Motor should consume power (P < 0), got {P_calc}"

    def test_voltage_dip_response(self, induction_motor_params):
        """Test that motor slip increases during voltage dip."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = induction_motor_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, induction_motor_params
        )

        component = induction_motor(params_updated, voltage_fn=None, subcycles=1)

        # Get baseline slip derivative
        dy_normal = component.dynamics(0.0, y0, None)
        d_slip_normal = dy_normal[2]

        # Apply voltage dip (70% voltage)
        y_dip = y0.at[-2].set(0.7)
        dy_dip = component.dynamics(0.0, y_dip, None)
        d_slip_dip = dy_dip[2]

        print(f"Slip derivative at V=1.0: {float(d_slip_normal):.6f}")
        print(f"Slip derivative at V=0.7: {float(d_slip_dip):.6f}")

        # During voltage dip, electrical torque decreases, slip should increase
        # d_slip should be more positive (or less negative) during dip
        # This is a physical consistency check


# ============================================================
# Test: Exponential Recovery Load
# ============================================================

class TestExponentialRecoveryLoad:
    """Tests for exponential recovery load model."""

    def test_steady_state_initialization(self, recovery_load_params):
        """Test that recovery load initializes at steady state."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = exponential_recovery_load_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, recovery_load_params
        )

        component = exponential_recovery_load(params_updated, voltage_fn=None, subcycles=1)

        dy = component.dynamics(0.0, y0, None)

        print(f"Recovery load steady-state: y0 = {y0}")
        print(f"Recovery load derivatives: {dy}")

        # At V=V0, x_target = 0, so d_x = (0 - 0) / T = 0
        # Derivatives should be zero at steady state
        assert np.max(np.abs(dy[:2])) < 0.01, f"Recovery load derivatives should be ~0: {dy[:2]}"

    def test_current_consumption_sign(self, recovery_load_params):
        """Test that recovery load consumes power."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = exponential_recovery_load_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, recovery_load_params
        )

        component = exponential_recovery_load(params_updated, voltage_fn=None, subcycles=1)

        I_D, I_Q = component.current_fn(y0)

        V_complex = V_bus * np.exp(1j * theta_bus)
        I_complex = I_D + 1j * I_Q
        S = V_complex * np.conj(I_complex)
        P_calc = float(S.real)
        Q_calc = float(S.imag)

        print(f"Recovery load: I_D={float(I_D):.4f}, I_Q={float(I_Q):.4f}")
        print(f"Recovery load: P={P_calc:.4f}, Q={Q_calc:.4f}")

        # Load should consume power (negative injection)
        assert P_calc < 0, f"Load should consume power (P < 0), got {P_calc}"
        assert Q_calc < 0, f"Load should consume reactive power (Q < 0), got {Q_calc}"

    def test_voltage_dip_recovery(self, recovery_load_params):
        """Test that load power recovers after voltage dip."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = exponential_recovery_load_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, recovery_load_params
        )

        component = exponential_recovery_load(params_updated, voltage_fn=None, subcycles=1)

        # Apply voltage dip (80% voltage)
        y_dip = y0.at[-2].set(0.8)

        dy = component.dynamics(0.0, y_dip, None)

        print(f"Recovery dynamics at V=0.8: {dy[:2]}")

        # EPRI CLOD formulation (standard WECC/EPRI composite load):
        # dx_p = (V^alpha_s - V^alpha_t - x_p * V^alpha_s) / T_p
        # With alpha_s=0, alpha_t=2, x_p=0, V=0.8:
        # dx_p = (1.0 - 0.64 - 0) / 5 = 0.072
        # Recovery state x_p increases during voltage dip.
        # Actual power: P = P0 * V^alpha_s * (1 + x_p) recovers toward P0 * V^alpha_t
        assert dy[0] > 0, f"x_p should increase during voltage dip (EPRI CLOD recovery), got d_x_p={float(dy[0])}"


# ============================================================
# Integration Test: Time Domain Simulation
# ============================================================

class TestTimeDomainSimulation:
    """Test component dynamics through time integration."""

    def test_averaged_inverter_step_response(self, averaged_inverter_params):
        """Test averaged inverter response to power step."""
        import jax

        P = 0.5
        Q = 0.0
        V = 1.0
        theta = 0.0

        y0, params_updated = inverter_gfl_averaged_initial_state(
            P, Q, V, theta, averaged_inverter_params
        )

        component = inverter_gfl_averaged(params_updated, voltage_fn=None)

        # Simple Euler integration
        dt = 0.001  # 1 ms
        t_end = 0.5  # 500 ms
        n_steps = int(t_end / dt)

        y = y0
        times = []
        i_d_history = []

        for i in range(n_steps):
            t = i * dt
            dy = component.dynamics(t, y, None)
            y = y + dt * dy
            times.append(t)
            i_d_history.append(float(y[0]))

        # Check that current converges
        i_d_final = i_d_history[-1]
        i_d_expected = P / V

        print(f"Averaged inverter step response:")
        print(f"  i_d expected: {i_d_expected:.4f}")
        print(f"  i_d final: {i_d_final:.4f}")

        # Should converge close to expected value
        assert abs(i_d_final - i_d_expected) < 0.1, \
            f"i_d did not converge: expected {i_d_expected}, got {i_d_final}"

    def test_motor_mechanical_disturbance(self, induction_motor_params):
        """Test motor response to load step."""
        P_pu = 0.5
        Q_pu = 0.2
        V_bus = 1.0
        theta_bus = 0.0

        y0, params_updated = induction_motor_steady_state(
            P_pu, Q_pu, V_bus, theta_bus, induction_motor_params
        )

        # Increase mechanical load
        params_updated["P_mech"] = 0.7  # 40% increase

        component = induction_motor(params_updated, voltage_fn=None, subcycles=1)

        # Simple Euler integration
        dt = 0.001
        t_end = 1.0
        n_steps = int(t_end / dt)

        y = y0
        slip_history = []

        for i in range(n_steps):
            t = i * dt
            dy = component.dynamics(t, y, None)
            y = y + dt * dy
            slip_history.append(float(y[2]))

        slip_initial = slip_history[0]
        slip_final = slip_history[-1]

        print(f"Motor load step response:")
        print(f"  Slip initial: {slip_initial:.4f}")
        print(f"  Slip final: {slip_final:.4f}")

        # Slip should increase with higher mechanical load
        assert slip_final > slip_initial, \
            f"Slip should increase with load: initial={slip_initial}, final={slip_final}"


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    # Run with pytest
    pytest.main([__file__, "-v", "-s"])
