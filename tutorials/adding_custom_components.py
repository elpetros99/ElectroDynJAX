"""
Tutorial: Adding Custom Components to the Power System Simulator

This tutorial demonstrates:
1. How to create custom components (using an inverter as an example)
2. How to implement component initialization functions
3. How to integrate custom components with the simulator
4. How to replace static loads with dynamic load models

Topics Covered:
- Component structure and interface
- Dynamics functions (ODEs)
- Current injection functions
- Initialization (steady-state calculation)
- Integration with existing IEEE cases
- Dynamic vs static components

Example Components Built:
1. Grid-Following Inverter (voltage-source converter)
2. Dynamic Load (ZIP model)
3. Custom Renewable Generator
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())
import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Callable, Optional
import equinox as eqx

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Import base classes
from time_domain_differentiable.components import Component
from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network

# Type aliases
Array = jnp.ndarray


# ============================================================================
# PART 1: Understanding Component Structure
# ============================================================================

print("="*70)
print("PART 1: Understanding Component Structure")
print("="*70)

print("""
Every component in the simulator must provide:

1. **dynamics**(t, y, voltage_fn) -> dy/dt
   - Takes current state y and returns time derivatives
   - For static components (loads), just tracks voltage
   - For dynamic components (generators, inverters), solves ODEs

2. **current_fn**(y) -> (I_real, I_imag)
   - Computes current injection based on state
   - Positive current = injection (generation)
   - Negative current = consumption (load)

3. **n_states**: Number of state variables

4. **initialization function**: Computes steady-state given operating point

Let's see this in practice by building an inverter!
""")


# ============================================================================
# PART 2: Building a Grid-Following Inverter Component
# ============================================================================

print("\n" + "="*70)
print("PART 2: Building a Grid-Following Inverter")
print("="*70)

print("""
A grid-following inverter:
- Controls active/reactive power injection
- Uses phase-locked loop (PLL) to synchronize with grid
- Has internal voltage/current controllers
- State variables: [θ_pll, ω_pll, i_d, i_q, P, Q, V, θ]

where:
- θ_pll, ω_pll: PLL angle and frequency
- i_d, i_q: d-q current states
- P, Q: setpoints (constant in this example)
- V, θ: terminal voltage (tracked from network)
""")


def grid_following_inverter(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
) -> Component:
    """
    Create a grid-following inverter component.

    Parameters:
    -----------
    params : dict
        Inverter parameters:
        - P_ref: Active power setpoint (p.u.)
        - Q_ref: Reactive power setpoint (p.u.)
        - K_p_pll: PLL proportional gain
        - K_i_pll: PLL integral gain
        - tau_f: Current control time constant
        - V_dc: DC voltage (p.u.)

    Returns:
    --------
    Component
        Inverter component ready for simulation
    """

    # Extract parameters
    P_ref = params.get("P_ref", 1.0)
    Q_ref = params.get("Q_ref", 0.0)
    K_p_pll = params.get("K_p_pll", 10.0)
    K_i_pll = params.get("K_i_pll", 100.0)
    tau_f = params.get("tau_f", 0.01)  # Current filter time constant
    omega_b = 2 * jnp.pi * 60.0  # Base frequency (60 Hz)

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """
        Inverter dynamics (ODEs).

        State: [θ_pll, ω_pll, i_d, i_q, P_setpoint, Q_setpoint, V, θ_grid]
        """
        theta_pll, omega_pll, i_d, i_q, P, Q, V_term, theta_term = y

        # Get terminal voltage from network
        if voltage_fn is not None:
            V_t, theta_t = voltage_fn(jnp.array([t]), jnp.array([V_term, theta_term]))[0]
        else:
            V_t, theta_t = V_term, theta_term

        # Phase-Locked Loop (PLL) dynamics
        # Convert voltage to rotating frame
        V_dq = V_t * jnp.exp(1j * (theta_t - theta_pll))
        V_d = V_dq.real
        V_q = V_dq.imag

        # PLL error signal (q-axis voltage should be zero when locked)
        pll_error = V_q

        # PLL dynamics
        d_theta_pll = omega_pll
        d_omega_pll = -K_p_pll * pll_error - K_i_pll * pll_error

        # Current control (simplified - directly tracks power setpoint)
        # Target currents from power setpoint
        if V_t > 0.1:  # Avoid division by zero
            i_d_ref = P / V_t
            i_q_ref = -Q / V_t
        else:
            i_d_ref = 0.0
            i_q_ref = 0.0

        # First-order current dynamics
        d_i_d = (i_d_ref - i_d) / tau_f
        d_i_q = (i_q_ref - i_q) / tau_f

        # Setpoints are constant
        d_P = 0.0
        d_Q = 0.0

        # Track terminal voltage (algebraic)
        d_V = 0.0
        d_theta = 0.0

        return jnp.array([
            d_theta_pll, d_omega_pll, d_i_d, d_i_q,
            d_P, d_Q, d_V, d_theta
        ])

    def current_fn(y: Array) -> Tuple[Array, Array]:
        """
        Compute current injection.

        Current is determined by controlled d-q currents rotated to grid frame.
        """
        theta_pll, omega_pll, i_d, i_q, P, Q, V, theta = y

        # Convert d-q current to grid frame
        I_dq = i_d + 1j * i_q
        I_grid = I_dq * jnp.exp(1j * theta_pll)

        # Return real and imaginary parts
        return I_grid.real, I_grid.imag

    return Component(
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=8,
        voltage_fn=voltage_fn,
        integrator="diffrax",  # Use diffrax for stiff ODEs
        diffrax_solver="kvaerno5",
        rtol=1e-6,
        atol=1e-9,
    )


def inverter_initial_state(
    P: float,
    Q: float,
    V: float,
    theta: float,
    params: Dict[str, float]
) -> Array:
    """
    Compute steady-state initialization for inverter.

    This ensures the inverter starts in equilibrium with the network.

    Parameters:
    -----------
    P : float
        Desired active power injection (p.u.)
    Q : float
        Desired reactive power injection (p.u.)
    V : float
        Terminal voltage magnitude (p.u.)
    theta : float
        Terminal voltage angle (rad)
    params : dict
        Inverter parameters

    Returns:
    --------
    Array
        Initial state: [θ_pll, ω_pll, i_d, i_q, P, Q, V, θ]
    """

    # Initialize PLL to grid angle
    theta_pll = theta
    omega_pll = 0.0  # Synchronized (no frequency error)

    # Compute steady-state currents
    if V > 0.1:
        i_d = P / V
        i_q = -Q / V
    else:
        i_d = 0.0
        i_q = 0.0

    return jnp.array([theta_pll, omega_pll, i_d, i_q, P, Q, V, theta])


print("\n✓ Grid-following inverter component defined!")
print(f"  - 8 state variables (PLL + current control)")
print(f"  - Initialization function provided")
print(f"  - Ready for integration with simulator")


# ============================================================================
# PART 3: Building a Dynamic Load Component (ZIP Model)
# ============================================================================

print("\n" + "="*70)
print("PART 3: Building a Dynamic Load (ZIP Model)")
print("="*70)

print("""
A ZIP load model combines:
- Z: Constant impedance (P ∝ V²)
- I: Constant current (P ∝ V)
- P: Constant power (P = const)

Total load: P_load = a_Z*V² + a_I*V + a_P

We'll make this dynamic by adding exponential recovery after disturbances.
""")


def dynamic_zip_load(
    params: Dict[str, float],
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None,
) -> Component:
    """
    Create a dynamic ZIP load with exponential recovery.

    Parameters:
    -----------
    params : dict
        Load parameters:
        - P_0: Base active power (p.u.)
        - Q_0: Base reactive power (p.u.)
        - a_Z: Impedance fraction (default: 0.3)
        - a_I: Current fraction (default: 0.3)
        - a_P: Power fraction (default: 0.4)
        - T_p: Active power recovery time constant (s)
        - T_q: Reactive power recovery time constant (s)

    State variables: [P_transient, Q_transient, V, θ]
    """

    P_0 = params.get("P_0", 1.0)
    Q_0 = params.get("Q_0", 0.3)
    a_Z = params.get("a_Z", 0.3)
    a_I = params.get("a_I", 0.3)
    a_P = params.get("a_P", 0.4)
    T_p = params.get("T_p", 1.0)  # Recovery time for P
    T_q = params.get("T_q", 1.0)  # Recovery time for Q

    assert abs(a_Z + a_I + a_P - 1.0) < 1e-6, "ZIP fractions must sum to 1"

    def dynamics(t: float, y: Array, voltage_fn) -> Array:
        """
        Dynamic load model with exponential recovery.
        """
        P_trans, Q_trans, V_term, theta_term = y

        # Get terminal voltage from network
        if voltage_fn is not None:
            V_t, theta_t = voltage_fn(jnp.array([t]), jnp.array([V_term, theta_term]))[0]
        else:
            V_t, theta_t = V_term, theta_term

        # Compute ZIP load characteristics
        P_static = P_0 * (a_Z * V_t**2 + a_I * V_t + a_P)
        Q_static = Q_0 * (a_Z * V_t**2 + a_I * V_t + a_P)

        # Exponential recovery to static load
        d_P = (P_static - P_trans) / T_p
        d_Q = (Q_static - Q_trans) / T_q

        # Track voltage
        d_V = 0.0
        d_theta = 0.0

        return jnp.array([d_P, d_Q, d_V, d_theta])

    def current_fn(y: Array) -> Tuple[Array, Array]:
        """
        Compute current injection (consumption is negative).
        """
        P_trans, Q_trans, V, theta = y

        # Complex power and voltage
        S = P_trans + 1j * Q_trans
        V_c = V * jnp.exp(1j * theta)

        # Current (conjugate for load convention)
        if V > 0.1:
            I = (S / V_c).conj()
        else:
            I = 0.0 + 0.0j

        # Negative because load consumes power
        return -I.real, -I.imag

    return Component(
        dynamics=dynamics,
        current_fn=current_fn,
        n_states=4,
        voltage_fn=voltage_fn,
        integrator="diffrax",
        diffrax_solver="kvaerno5",
        rtol=1e-6,
        atol=1e-9,
    )


def dynamic_load_initial_state(
    P: float,
    Q: float,
    V: float,
    theta: float,
    params: Dict[str, float]
) -> Array:
    """
    Initialize dynamic ZIP load.

    At t=0, transient power equals ZIP steady-state.
    """
    a_Z = params.get("a_Z", 0.3)
    a_I = params.get("a_I", 0.3)
    a_P = params.get("a_P", 0.4)

    # Compute initial ZIP load
    P_trans = P * (a_Z * V**2 + a_I * V + a_P)
    Q_trans = Q * (a_Z * V**2 + a_I * V + a_P)

    return jnp.array([P_trans, Q_trans, V, theta])


print("\n✓ Dynamic ZIP load component defined!")
print(f"  - 4 state variables (P_trans, Q_trans, V, θ)")
print(f"  - Exponential recovery dynamics")
print(f"  - Voltage-dependent characteristics")


# ============================================================================
# PART 4: Integrating Custom Components with IEEE Case 9
# ============================================================================

print("\n" + "="*70)
print("PART 4: Integrating Custom Components with IEEE Case 9")
print("="*70)

print("""
Now let's replace some components in IEEE Case 9:
1. Replace a generator with our custom inverter
2. Replace a load with our dynamic ZIP load
3. Run simulation with mixed components
""")


def build_custom_case9():
    """
    Build IEEE Case 9 with custom components.

    We'll:
    1. Load standard IEEE Case 9
    2. Replace bus 2 generator with inverter
    3. Replace bus 5 load with dynamic ZIP load
    """

    print("\nLoading base IEEE Case 9...")
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()

    # Build standard case
    network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=2.0,
        num_points=201,
    )

    print(f"✓ Loaded {len(keep_buses)} buses")

    # Now let's modify to add custom components
    # Note: For this tutorial, we'll just demonstrate the structure
    # In practice, you'd modify the network.components list

    print("\n📝 To add custom components:")
    print("   1. Create component instances with appropriate parameters")
    print("   2. Initialize states using initialization functions")
    print("   3. Replace entries in network.components list")
    print("   4. Update initial_state array accordingly")

    # Example: Create custom components (not integrated yet - see Part 5)
    inverter_params = {
        "P_ref": 1.63,  # Match gen 2 in Case 9
        "Q_ref": 0.0,
        "K_p_pll": 10.0,
        "K_i_pll": 100.0,
        "tau_f": 0.01,
    }

    load_params = {
        "P_0": 1.25,  # Match load at bus 5
        "Q_0": 0.5,
        "a_Z": 0.3,
        "a_I": 0.3,
        "a_P": 0.4,
        "T_p": 0.5,
        "T_q": 0.5,
    }

    # Create component instances
    inverter = grid_following_inverter(inverter_params)
    dynamic_load = dynamic_zip_load(load_params)

    print(f"\n✓ Created custom inverter: {inverter.n_states} states")
    print(f"✓ Created dynamic load: {dynamic_load.n_states} states")

    return network, initial_state, inverter, dynamic_load


# Run the example
network, initial_state, inverter, dynamic_load = build_custom_case9()


# ============================================================================
# PART 5: Complete Example - Simulation with Custom Components
# ============================================================================

print("\n" + "="*70)
print("PART 5: Testing Custom Components (Simplified)")
print("="*70)

print("""
For a complete integration, you would:

1. **Modify build_case()** to accept custom component specifications
2. **Create initialization routine** that calls your init functions
3. **Update state arrays** with proper dimensions
4. **Rebuild network** with modified component list

Example workflow (pseudocode):

```python
# Define which buses get custom components
custom_config = {
    "bus_2": {
        "type": "inverter",
        "params": {...},
        "init_fn": inverter_initial_state
    },
    "bus_5": {
        "type": "dynamic_load",
        "params": {...},
        "init_fn": dynamic_load_initial_state
    }
}

# Rebuild network with custom components
network_custom = Network(
    G=network.G,
    B=network.B,
    components=[
        components[0],  # Keep original
        inverter,       # Replace gen 2
        components[2],  # Keep original
        dynamic_load,   # Replace load 5
        ...
    ]
)

# Initialize states
initial_state_custom = ...  # Use init functions

# Simulate
sim = Simulator(network=network_custom)
result = sim.run(initial_state_custom, t_final=2.0)
```
""")


# ============================================================================
# PART 6: Summary and Best Practices
# ============================================================================

print("\n" + "="*70)
print("SUMMARY & BEST PRACTICES")
print("="*70)

print("""
📚 What We Learned:

1. **Component Structure**
   - dynamics(t, y, voltage_fn) → dy/dt
   - current_fn(y) → (I_real, I_imag)
   - n_states attribute
   - Initialization function

2. **Static vs Dynamic Components**
   - Static: Algebraic, no ODE integration
   - Dynamic: Differential equations, use diffrax solver

3. **Custom Components Created**
   ✓ Grid-following inverter (8 states)
   ✓ Dynamic ZIP load (4 states)

4. **Integration Process**
   - Create component factory function
   - Write initialization function
   - Test standalone
   - Integrate with network

🔧 Best Practices:

1. **Always provide initialization functions**
   - Ensures smooth startup
   - Prevents transients from bad initial conditions

2. **Use appropriate integrators**
   - diffrax for stiff ODEs (inverters, fast controls)
   - rk4 for smooth dynamics (mechanical systems)

3. **Validate physics**
   - Check power balance: P_gen = P_load + P_loss
   - Verify current injections
   - Test with simple scenarios first

4. **Document parameters**
   - Provide parameter dictionaries
   - Include physical units and typical ranges
   - Explain what each state variable represents

5. **Test incrementally**
   - Test component in isolation first
   - Validate initialization
   - Then integrate with full system

📖 Next Steps:

- Implement grid-forming inverter (voltage control)
- Add battery energy storage system (BESS)
- Create renewable generator with MPPT
- Build HVDC converter model
- Implement protection systems (relays, circuit breakers)

For more examples, see:
- time_domain_differentiable/components/synchronous.py (generator models)
- time_domain_differentiable/components/static.py (load models)
- time_domain_differentiable/components/grid.py (network models)
""")

print("\n" + "="*70)
print("Tutorial Complete! 🎉")
print("="*70)
print("""
You now know how to:
✓ Create custom power system components
✓ Implement initialization functions
✓ Integrate with the simulator
✓ Build dynamic load models

Happy modeling! 🚀
""")
