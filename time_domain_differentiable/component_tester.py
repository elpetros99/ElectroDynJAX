"""
Component Testing Utility

This module provides tools for testing individual power system components
in isolation, with flexible initialization and visualization capabilities.

Usage:
------
from time_domain_differentiable.component_tester import ComponentTester
from time_domain_differentiable.components.generator import SynchronousGenerator

# Create component
gen = SynchronousGenerator("gen1", bus_idx=0, H=3.0, D=2.0)

# Test with default initialization
tester = ComponentTester(gen)
tester.test_and_plot()

# Test with custom initial conditions
tester.test_and_plot(initial_state={"delta": 0.2, "omega": 377.0})

# Test with random feasible conditions
tester.test_with_random_conditions(num_tests=10)
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from typing import Dict, Optional, List, Tuple
import numpy as np

from .components.base import Component

Array = jnp.ndarray


class ComponentTester:
    """
    Utility for testing individual components in isolation.

    Features:
    - Test components with default or custom initial conditions
    - Generate random but feasible initial conditions
    - Visualize component behavior
    - Validate component implementation
    """

    def __init__(self, component: Component):
        """
        Initialize tester for a component.

        Args:
            component: Component to test
        """
        self.component = component
        self.name = component.name

        # Get component state information
        self.state_vars = component.state_vars
        self.state_dims = component.state_dims
        self.total_state_dim = sum(self.state_dims)

    def get_default_initial_state(self) -> Array:
        """
        Get default initial state for the component.

        Uses the component's init_state() method if available,
        otherwise returns zeros.
        """
        if hasattr(self.component, 'init_state'):
            return self.component.init_state()
        else:
            print(f"Warning: Component {self.name} has no init_state() method")
            print(f"         Using zeros as default (may not be feasible!)")
            return jnp.zeros(self.total_state_dim)

    def dict_to_state(self, state_dict: Dict[str, float]) -> Array:
        """
        Convert state dictionary to state vector.

        Args:
            state_dict: Dictionary mapping state variable names to values

        Returns:
            State vector

        Example:
            >>> state_dict = {"delta": 0.1, "omega": 377.0}
            >>> state = tester.dict_to_state(state_dict)
        """
        state_list = []
        for var_name, dim in zip(self.state_vars, self.state_dims):
            if var_name not in state_dict:
                raise ValueError(f"Missing state variable '{var_name}' in state_dict")

            value = state_dict[var_name]
            if dim == 1:
                state_list.append(value)
            else:
                # Multi-dimensional state variable
                if not hasattr(value, '__len__'):
                    raise ValueError(f"State variable '{var_name}' has dimension {dim}, "
                                   f"but got scalar value")
                if len(value) != dim:
                    raise ValueError(f"State variable '{var_name}' has dimension {dim}, "
                                   f"but got {len(value)} values")
                state_list.extend(value)

        return jnp.array(state_list)

    def state_to_dict(self, state: Array) -> Dict[str, Array]:
        """
        Convert state vector to dictionary.

        Args:
            state: State vector

        Returns:
            Dictionary mapping state variable names to values
        """
        state_dict = {}
        idx = 0
        for var_name, dim in zip(self.state_vars, self.state_dims):
            if dim == 1:
                state_dict[var_name] = state[idx]
                idx += 1
            else:
                state_dict[var_name] = state[idx:idx+dim]
                idx += dim
        return state_dict

    def generate_random_conditions(
        self,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        key: jax.random.PRNGKey = None,
    ) -> Array:
        """
        Generate random but feasible initial conditions.

        Args:
            bounds: Dictionary mapping state variable names to (min, max) tuples
                   If None, uses sensible defaults for power system components
            key: Random key

        Returns:
            Random initial state

        Example:
            >>> bounds = {"delta": (-0.5, 0.5), "omega": (370, 380)}
            >>> state = tester.generate_random_conditions(bounds, key)
        """
        if key is None:
            key = jax.random.PRNGKey(0)

        # Default bounds for common power system variables
        default_bounds = {
            "delta": (-0.5, 0.5),           # Rotor angle (rad)
            "omega": (2*jnp.pi*59, 2*jnp.pi*61),  # Frequency (rad/s)
            "E_q_prime": (0.9, 1.1),        # Transient EMF (p.u.)
            "E_d_prime": (-0.1, 0.1),       # Transient EMF (p.u.)
            "P": (0.0, 2.0),                # Active power (p.u.)
            "Q": (-1.0, 1.0),               # Reactive power (p.u.)
            "V": (0.9, 1.1),                # Voltage magnitude (p.u.)
            "theta": (-jnp.pi, jnp.pi),     # Voltage angle (rad)
        }

        if bounds is None:
            bounds = {}

        state_list = []
        for var_name, dim in zip(self.state_vars, self.state_dims):
            # Get bounds for this variable
            if var_name in bounds:
                var_bounds = bounds[var_name]
            elif var_name in default_bounds:
                var_bounds = default_bounds[var_name]
            else:
                print(f"Warning: No bounds specified for '{var_name}', using [-1, 1]")
                var_bounds = (-1.0, 1.0)

            # Generate random value(s)
            key, subkey = jax.random.split(key)
            if dim == 1:
                value = jax.random.uniform(
                    subkey,
                    minval=var_bounds[0],
                    maxval=var_bounds[1]
                )
                state_list.append(value)
            else:
                values = jax.random.uniform(
                    subkey,
                    shape=(dim,),
                    minval=var_bounds[0],
                    maxval=var_bounds[1]
                )
                state_list.extend(values)

        return jnp.array(state_list)

    def simulate(
        self,
        initial_state: Optional[Array] = None,
        t_span: Tuple[float, float] = (0.0, 2.0),
        dt: float = 0.01,
        bus_voltage: complex = 1.0 + 0j,
    ) -> Tuple[Array, Array]:
        """
        Simulate component dynamics.

        Args:
            initial_state: Initial state vector (uses default if None)
            t_span: Time span (start, end)
            dt: Time step
            bus_voltage: Bus voltage (constant for testing)

        Returns:
            (times, states) where states.shape = (n_time, state_dim)
        """
        if initial_state is None:
            initial_state = self.get_default_initial_state()

        times = jnp.arange(t_span[0], t_span[1], dt)
        states = [initial_state]

        # Simple Euler integration
        for t in times[:-1]:
            state = states[-1]

            # Compute current injection
            bus_current = self.component.compute_current(state, bus_voltage)

            # Compute RHS
            rhs = self.component.compute_rhs(state, bus_voltage, bus_current, t)

            # Euler step
            new_state = state + dt * rhs
            states.append(new_state)

        states = jnp.stack(states)
        return times, states

    def test_and_plot(
        self,
        initial_state: Optional[Array] = None,
        t_span: Tuple[float, float] = (0.0, 2.0),
        dt: float = 0.01,
        bus_voltage: complex = 1.0 + 0j,
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """
        Test component and create visualization.

        Args:
            initial_state: Initial state (uses default if None)
            t_span: Time span
            dt: Time step
            bus_voltage: Bus voltage
            figsize: Figure size

        Returns:
            Figure with plots
        """
        # Simulate
        times, states = self.simulate(initial_state, t_span, dt, bus_voltage)

        # Convert states to dict for easier plotting
        state_dicts = [self.state_to_dict(s) for s in states]

        # Create plots
        num_vars = len(self.state_vars)
        num_cols = min(2, num_vars)
        num_rows = (num_vars + num_cols - 1) // num_cols

        fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
        if num_vars == 1:
            axes = [axes]
        elif num_rows == 1:
            axes = list(axes)
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(self.state_vars):
            ax = axes[idx]

            # Extract this variable's trajectory
            if self.state_dims[idx] == 1:
                values = [sd[var_name] for sd in state_dicts]
                ax.plot(times, values, linewidth=2)
                ax.set_ylabel(f"{var_name}")
            else:
                # Multi-dimensional variable - plot each component
                for i in range(self.state_dims[idx]):
                    values = [sd[var_name][i] for sd in state_dicts]
                    ax.plot(times, values, linewidth=2, label=f"{var_name}[{i}]")
                ax.legend()
                ax.set_ylabel(f"{var_name}")

            ax.set_xlabel("Time (s)")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{var_name} vs Time")

        # Hide unused subplots
        for idx in range(num_vars, len(axes)):
            axes[idx].axis('off')

        plt.suptitle(f"Component Test: {self.name}", fontsize=14, fontweight='bold')
        plt.tight_layout()

        # Print summary
        print("="*70)
        print(f"Component Test: {self.name}")
        print("="*70)
        print(f"State variables: {', '.join(self.state_vars)}")
        print(f"Total state dimension: {self.total_state_dim}")
        print(f"\nInitial state:")
        for var_name, value in self.state_to_dict(states[0]).items():
            print(f"  {var_name}: {value}")
        print(f"\nFinal state:")
        for var_name, value in self.state_to_dict(states[-1]).items():
            print(f"  {var_name}: {value}")
        print("="*70)

        return fig

    def test_with_random_conditions(
        self,
        num_tests: int = 5,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        t_span: Tuple[float, float] = (0.0, 2.0),
        dt: float = 0.01,
        bus_voltage: complex = 1.0 + 0j,
        key: jax.random.PRNGKey = None,
    ) -> List[plt.Figure]:
        """
        Test component with multiple random initial conditions.

        Args:
            num_tests: Number of random tests
            bounds: Bounds for random conditions
            t_span: Time span
            dt: Time step
            bus_voltage: Bus voltage
            key: Random key

        Returns:
            List of figures
        """
        if key is None:
            key = jax.random.PRNGKey(0)

        figures = []

        for i in range(num_tests):
            print(f"\n{'='*70}")
            print(f"Random Test {i+1}/{num_tests}")
            print(f"{'='*70}\n")

            # Generate random initial state
            key, subkey = jax.random.split(key)
            initial_state = self.generate_random_conditions(bounds, subkey)

            # Test and plot
            fig = self.test_and_plot(initial_state, t_span, dt, bus_voltage)
            figures.append(fig)

        return figures


def validate_component(component: Component) -> Dict[str, bool]:
    """
    Validate that a component implementation follows best practices.

    Args:
        component: Component to validate

    Returns:
        Dictionary of validation results
    """
    results = {}

    # Check required attributes
    results["has_name"] = hasattr(component, "name")
    results["has_bus_idx"] = hasattr(component, "bus_idx")
    results["has_state_vars"] = hasattr(component, "state_vars")
    results["has_state_dims"] = hasattr(component, "state_dims")

    # Check required methods
    results["has_compute_rhs"] = hasattr(component, "compute_rhs")
    results["has_compute_current"] = hasattr(component, "compute_current")

    # Check recommended methods
    results["has_init_state"] = hasattr(component, "init_state")

    # Check consistency
    if results["has_state_vars"] and results["has_state_dims"]:
        results["state_vars_dims_consistent"] = (
            len(component.state_vars) == len(component.state_dims)
        )
    else:
        results["state_vars_dims_consistent"] = False

    # Print report
    print("="*70)
    print(f"Component Validation: {component.name}")
    print("="*70)

    all_passed = True
    for check, passed in results.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {check}")
        if not passed:
            all_passed = False

    print("="*70)
    if all_passed:
        print("✓ All checks passed!")
    else:
        print("✗ Some checks failed. Please review component implementation.")
    print("="*70)

    return results
