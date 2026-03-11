"""
Tutorial: Testing Custom Components

This tutorial demonstrates how to use the ComponentTester utility to:
1. Validate component implementation
2. Test with default initial conditions
3. Test with custom initial conditions
4. Test with random feasible conditions
5. Visualize component behavior

Before integrating a component into the full network, always test it
in isolation to ensure correctness!
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from time_domain_differentiable.components.base import Component
from time_domain_differentiable.component_tester import ComponentTester, validate_component

jax.config.update("jax_enable_x64", True)


# ============================================================================
# Example 1: Simple Battery Energy Storage
# ============================================================================

class SimpleBattery(Component):
    """
    Simplified battery model with SOC dynamics.

    States:
        soc: State of Charge (0 to 1)
        power: Power output (positive = discharging)

    Physics:
        dSOC/dt = -Power / Capacity
        dPower/dt = (P_command - Power) / tau

    where P_command comes from voltage droop control.
    """

    def __init__(
        self,
        name: str,
        bus_idx: int,
        capacity_kwh: float = 100.0,
        max_power_kw: float = 50.0,
        initial_soc: float = 0.5,
        droop_gain: float = 10.0,
    ):
        super().__init__(name, bus_idx)

        self.capacity = capacity_kwh
        self.max_power = max_power_kw
        self.initial_soc = initial_soc
        self.droop_gain = droop_gain

        # Define states
        self.state_vars = ["soc", "power"]
        self.state_dims = [1, 1]

    def init_state(self) -> jnp.ndarray:
        """Initialize to safe operating point."""
        return jnp.array([self.initial_soc, 0.0])

    def compute_rhs(self, local_state, bus_voltage, bus_current, t):
        """Compute state derivatives."""
        soc, power = local_state[0], local_state[1]

        # SOC dynamics
        d_soc = -power / self.capacity

        # Droop control
        V_mag = jnp.abs(bus_voltage)
        V_target = 1.0
        P_command = self.droop_gain * (V_mag - V_target)

        # Limit based on SOC
        P_max_discharge = jnp.where(soc > 0.1, self.max_power, 0.0)
        P_max_charge = jnp.where(soc < 0.9, -self.max_power, 0.0)
        P_command = jnp.clip(P_command, P_max_charge, P_max_discharge)

        # Power dynamics (first-order)
        tau = 0.1
        d_power = (P_command - power) / tau

        return jnp.array([d_soc, d_power])

    def compute_current(self, local_state, bus_voltage):
        """Compute current injection."""
        power = local_state[1]
        V = bus_voltage
        V_mag = jnp.abs(V)
        I_mag = power / (V_mag + 1e-8)
        V_angle = jnp.angle(V)
        return I_mag * jnp.exp(1j * V_angle)


# ============================================================================
# Demo: Test Battery Component
# ============================================================================

def main():
    print("="*70)
    print("Tutorial: Testing Custom Components")
    print("="*70)

    # ========================================================================
    # Test 1: Validate Component Implementation
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 1: Validate Component Implementation")
    print("-"*70)

    battery = SimpleBattery(
        name="bess1",
        bus_idx=0,
        capacity_kwh=100.0,
        max_power_kw=50.0,
        initial_soc=0.7,
    )

    # Validate that component follows best practices
    results = validate_component(battery)

    if not all(results.values()):
        print("\n⚠️  Some validation checks failed!")
        print("Please review component implementation before proceeding.")
        return

    # ========================================================================
    # Test 2: Test with Default Initialization
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 2: Test with Default Initialization")
    print("-"*70)

    tester = ComponentTester(battery)

    # Test and visualize
    fig1 = tester.test_and_plot(
        t_span=(0.0, 10.0),
        dt=0.01,
        bus_voltage=1.0 + 0j,  # Nominal voltage
        figsize=(12, 6),
    )

    # ========================================================================
    # Test 3: Test with Custom Initial Conditions
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 3: Test with Custom Initial Conditions")
    print("-"*70)

    # Scenario: Battery starts at 30% SOC, discharging
    custom_state = tester.dict_to_state({
        "soc": 0.3,     # 30% charged
        "power": 20.0,  # Discharging at 20kW
    })

    fig2 = tester.test_and_plot(
        initial_state=custom_state,
        t_span=(0.0, 5.0),
        bus_voltage=0.95 + 0j,  # Low voltage scenario
        figsize=(12, 6),
    )

    # ========================================================================
    # Test 4: Test with Specific Scenarios
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 4: Test Multiple Scenarios")
    print("-"*70)

    scenarios = [
        {
            "name": "High SOC, High Voltage",
            "state": {"soc": 0.9, "power": 0.0},
            "voltage": 1.05 + 0j,
        },
        {
            "name": "Low SOC, Low Voltage",
            "state": {"soc": 0.15, "power": 0.0},
            "voltage": 0.92 + 0j,
        },
        {
            "name": "Mid SOC, Charging",
            "state": {"soc": 0.5, "power": -25.0},
            "voltage": 1.0 + 0j,
        },
    ]

    for i, scenario in enumerate(scenarios):
        print(f"\nScenario {i+1}: {scenario['name']}")
        print("-" * 40)

        state = tester.dict_to_state(scenario["state"])

        fig = tester.test_and_plot(
            initial_state=state,
            t_span=(0.0, 3.0),
            bus_voltage=scenario["voltage"],
            figsize=(10, 5),
        )
        fig.suptitle(f"Scenario: {scenario['name']}", fontsize=14)

    # ========================================================================
    # Test 5: Robustness Test with Random Conditions
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 5: Robustness Test with Random Conditions")
    print("-"*70)

    # Define feasible bounds for random testing
    bounds = {
        "soc": (0.2, 0.8),       # SOC between 20% and 80%
        "power": (-30.0, 30.0),  # Power between -30kW and +30kW
    }

    key = jax.random.PRNGKey(42)

    # Run multiple random tests
    figures = tester.test_with_random_conditions(
        num_tests=5,
        bounds=bounds,
        t_span=(0.0, 3.0),
        key=key,
    )

    # ========================================================================
    # Test 6: Validate State Conversions
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 6: Validate State Conversion Utilities")
    print("-"*70)

    # Dictionary to vector
    state_dict = {"soc": 0.6, "power": 15.0}
    state_vec = tester.dict_to_state(state_dict)
    print(f"State dict: {state_dict}")
    print(f"State vector: {state_vec}")

    # Vector to dictionary
    recovered_dict = tester.state_to_dict(state_vec)
    print(f"Recovered dict: {recovered_dict}")

    # Verify round-trip
    assert jnp.allclose(state_vec, tester.dict_to_state(recovered_dict))
    print("✓ Round-trip conversion successful!")

    # ========================================================================
    # Test 7: Generate Random Feasible Conditions
    # ========================================================================

    print("\n" + "-"*70)
    print("Test 7: Generate Random Feasible Conditions")
    print("-"*70)

    key = jax.random.PRNGKey(123)

    for i in range(3):
        key, subkey = jax.random.split(key)
        random_state = tester.generate_random_conditions(bounds, subkey)
        random_dict = tester.state_to_dict(random_state)
        print(f"Random condition {i+1}: {random_dict}")

    # ========================================================================
    # Summary
    # ========================================================================

    print("\n" + "="*70)
    print("Summary: Component Testing Complete")
    print("="*70)

    print("\nTests Performed:")
    print("  ✓ Component validation")
    print("  ✓ Default initialization")
    print("  ✓ Custom initial conditions")
    print("  ✓ Multiple scenarios")
    print("  ✓ Random robustness testing")
    print("  ✓ State conversion utilities")
    print("  ✓ Random condition generation")

    print("\nNext Steps:")
    print("  1. Review all generated plots")
    print("  2. Verify component behaves as expected")
    print("  3. Integrate component into full network")
    print("  4. Test with realistic power system scenarios")

    print("\nKey Takeaways:")
    print("  • Always test components in isolation first")
    print("  • Use multiple initial conditions to validate robustness")
    print("  • ComponentTester provides flexible testing utilities")
    print("  • Random testing helps find edge cases")

    # Show all plots
    plt.show()


if __name__ == "__main__":
    main()
