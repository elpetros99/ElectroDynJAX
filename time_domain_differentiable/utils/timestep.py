"""Timestep selection heuristics for power system simulations.

This module provides guidelines and functions to help select appropriate
timesteps (dt) for time-domain simulations. The key trade-off is:

- **Too large dt**: Numerical instability, inaccurate transients, missed events
- **Too small dt**: Slow execution, excessive memory usage, unnecessary precision

The heuristics are based on the component types present in the simulation
and their characteristic time constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ComponentType(Enum):
    """Types of dynamic components with different time constants."""

    SYNCHRONOUS_CLASSIC = "synchronous_classic"     # Classical swing equation
    SYNCHRONOUS_TRANSIENT = "synchronous_transient"  # With flux dynamics
    SYNCHRONOUS_SUBTRANSIENT = "synchronous_subtransient"  # Full model
    INVERTER_AVERAGED = "inverter_averaged"         # Macro-step friendly
    INVERTER_EMT = "inverter_emt"                   # EMT-level detail
    INDUCTION_MOTOR = "induction_motor"             # Electromechanical
    DYNAMIC_LOAD = "dynamic_load"                   # Recovery dynamics
    STATIC_LOAD = "static_load"                     # Algebraic only


@dataclass
class TimestepRecommendation:
    """Recommended timestep range with reasoning."""

    dt_min: float       # Minimum recommended dt (seconds)
    dt_max: float       # Maximum recommended dt (seconds)
    dt_optimal: float   # Sweet spot for most cases
    limiting_component: str  # Component that sets the upper bound
    notes: List[str]    # Additional guidance

    def get_num_points(self, duration: float) -> Tuple[int, int, int]:
        """Return (min_points, optimal_points, max_points) for given duration."""
        return (
            max(2, int(duration / self.dt_max) + 1),
            max(2, int(duration / self.dt_optimal) + 1),
            max(2, int(duration / self.dt_min) + 1),
        )


# Characteristic time constants for different component types (seconds)
# These are typical values; actual values depend on specific parameters
TIME_CONSTANTS: Dict[ComponentType, Dict[str, float]] = {
    ComponentType.SYNCHRONOUS_CLASSIC: {
        "swing": 0.5,        # Electromechanical oscillation period ~0.5-2s
        "damping": 2.0,      # Damping time constant
        "min_dt": 0.010,     # 10ms is typically safe
        "max_dt": 0.050,     # 50ms may cause issues with fast swings
    },
    ComponentType.SYNCHRONOUS_TRANSIENT: {
        "swing": 0.5,        # Same swing dynamics
        "T_d0_prime": 5.0,   # d-axis transient time constant (typical)
        "T_q0_prime": 0.5,   # q-axis transient time constant
        "min_dt": 0.005,     # 5ms for flux dynamics
        "max_dt": 0.025,     # 25ms max for transient model
    },
    ComponentType.SYNCHRONOUS_SUBTRANSIENT: {
        "T_d0_dprime": 0.03,  # d-axis subtransient (30ms)
        "T_q0_dprime": 0.05,  # q-axis subtransient
        "min_dt": 0.001,      # 1ms for subtransient dynamics
        "max_dt": 0.010,      # 10ms max
    },
    ComponentType.INVERTER_AVERAGED: {
        "current_control": 0.01,  # ~10ms current loop
        "power_control": 0.05,    # ~50ms power control
        "pll": 0.02,              # ~20ms PLL bandwidth
        "min_dt": 0.005,          # 5ms safe for averaged model
        "max_dt": 0.025,          # 25ms max (macro-step friendly)
    },
    ComponentType.INVERTER_EMT: {
        "switching": 0.0001,      # PWM ~10kHz -> 100μs
        "current_control": 0.001, # ~1ms fast inner loop
        "filter": 0.0005,         # LCL filter resonance
        "min_dt": 0.0001,         # 100μs for EMT detail
        "max_dt": 0.001,          # 1ms max
    },
    ComponentType.INDUCTION_MOTOR: {
        "electrical": 0.01,       # Stator transients ~10ms
        "mechanical": 0.5,        # Rotor inertia ~0.5-2s
        "slip": 0.1,              # Slip dynamics
        "min_dt": 0.005,          # 5ms for electrical
        "max_dt": 0.025,          # 25ms max
    },
    ComponentType.DYNAMIC_LOAD: {
        "recovery": 1.0,          # Load recovery ~1-10s
        "min_dt": 0.010,          # 10ms is fine
        "max_dt": 0.100,          # 100ms OK for slow recovery
    },
    ComponentType.STATIC_LOAD: {
        "min_dt": 0.010,          # Only limited by network solve
        "max_dt": 0.100,          # 100ms fine for static
    },
}


def recommend_timestep(
    component_types: List[ComponentType],
    duration: float,
    has_events: bool = True,
    event_clearing_time: float = 0.1,
    safety_factor: float = 2.0,
    verbose: bool = False,
) -> TimestepRecommendation:
    """Recommend a timestep based on the components present in the simulation.

    Parameters
    ----------
    component_types : List[ComponentType]
        List of component types in the simulation
    duration : float
        Total simulation duration in seconds
    has_events : bool
        Whether the simulation includes discrete events (faults, switching)
    event_clearing_time : float
        Typical fault clearing time (seconds). Used to ensure enough points
        during transient events.
    safety_factor : float
        Multiply the minimum dt requirement by this factor for robustness
    verbose : bool
        Print detailed reasoning

    Returns
    -------
    TimestepRecommendation
        Recommended timestep range with guidance
    """
    if not component_types:
        # Default to conservative values
        component_types = [ComponentType.STATIC_LOAD]

    # Find the most restrictive component
    min_dt_all = float("inf")
    max_dt_all = float("inf")
    limiting = None

    notes = []

    for comp_type in component_types:
        if comp_type not in TIME_CONSTANTS:
            continue

        tc = TIME_CONSTANTS[comp_type]
        comp_min_dt = tc.get("min_dt", 0.001)
        comp_max_dt = tc.get("max_dt", 0.1)

        if verbose:
            print(f"  {comp_type.value}: dt ∈ [{comp_min_dt*1000:.1f}, {comp_max_dt*1000:.1f}] ms")

        if comp_max_dt < max_dt_all:
            max_dt_all = comp_max_dt
            limiting = comp_type.value

        min_dt_all = min(min_dt_all, comp_min_dt)

    # Handle events: need enough resolution during transients
    if has_events:
        # At least 10 points during typical fault clearing
        event_dt = event_clearing_time / 10.0
        if event_dt < max_dt_all:
            if verbose:
                print(f"  Event constraint: dt <= {event_dt*1000:.1f} ms (10 pts in {event_clearing_time*1000:.0f}ms clearing)")
            max_dt_all = event_dt
            limiting = f"event_clearing_{event_clearing_time*1000:.0f}ms"

    # Apply safety factor to max_dt
    max_dt_safe = max_dt_all / safety_factor

    # Optimal is geometric mean of min and max
    dt_optimal = (min_dt_all * max_dt_safe) ** 0.5

    # Clamp optimal to reasonable range
    dt_optimal = max(min_dt_all, min(max_dt_safe, dt_optimal))

    # Build notes
    if limiting:
        notes.append(f"Upper bound set by: {limiting}")

    # Check for potential issues
    num_points_optimal = int(duration / dt_optimal) + 1
    if num_points_optimal > 10000:
        notes.append(f"Warning: {num_points_optimal} points may be slow. Consider larger dt if stable.")
    if num_points_optimal < 50:
        notes.append(f"Warning: Only {num_points_optimal} points. May miss transient details.")

    # Memory estimate (rough)
    # Assume ~100 floats per state per bus, 30 buses typical
    mem_per_point_mb = 100 * 8 * 30 / 1e6  # ~0.024 MB
    total_mem_mb = num_points_optimal * mem_per_point_mb
    if total_mem_mb > 1000:
        notes.append(f"Warning: ~{total_mem_mb:.0f} MB memory for trajectory storage.")

    return TimestepRecommendation(
        dt_min=min_dt_all,
        dt_max=max_dt_safe,
        dt_optimal=dt_optimal,
        limiting_component=limiting or "none",
        notes=notes,
    )


def recommend_timestep_for_case(
    has_synchronous: bool = False,
    synchronous_model: str = "classic",
    has_inverters: bool = False,
    inverter_model: str = "averaged",
    has_motors: bool = False,
    has_dynamic_loads: bool = False,
    duration: float = 5.0,
    has_faults: bool = True,
    fault_clearing_time: float = 0.15,
    verbose: bool = False,
) -> TimestepRecommendation:
    """Convenience function to recommend timestep based on simulation setup.

    Parameters
    ----------
    has_synchronous : bool
        Include synchronous generators
    synchronous_model : str
        One of "classic", "transient", "subtransient"
    has_inverters : bool
        Include grid-following inverters
    inverter_model : str
        One of "averaged", "emt"
    has_motors : bool
        Include induction motors
    has_dynamic_loads : bool
        Include exponential recovery loads
    duration : float
        Simulation duration in seconds
    has_faults : bool
        Whether bus faults are simulated
    fault_clearing_time : float
        Typical fault clearing time in seconds
    verbose : bool
        Print detailed recommendations

    Returns
    -------
    TimestepRecommendation
        Recommended timestep range

    Examples
    --------
    >>> # Simple case with classic generators only
    >>> rec = recommend_timestep_for_case(has_synchronous=True, synchronous_model="classic")
    >>> print(f"Use dt = {rec.dt_optimal*1000:.1f} ms")

    >>> # Complex case with multiple component types
    >>> rec = recommend_timestep_for_case(
    ...     has_synchronous=True, synchronous_model="transient",
    ...     has_inverters=True, inverter_model="averaged",
    ...     has_motors=True, has_dynamic_loads=True,
    ...     has_faults=True, fault_clearing_time=0.15
    ... )
    >>> min_pts, opt_pts, max_pts = rec.get_num_points(duration=5.0)
    >>> print(f"Recommended: {opt_pts} points ({rec.dt_optimal*1000:.2f} ms)")
    """
    component_types = []

    if has_synchronous:
        if synchronous_model == "subtransient":
            component_types.append(ComponentType.SYNCHRONOUS_SUBTRANSIENT)
        elif synchronous_model == "transient":
            component_types.append(ComponentType.SYNCHRONOUS_TRANSIENT)
        else:
            component_types.append(ComponentType.SYNCHRONOUS_CLASSIC)

    if has_inverters:
        if inverter_model == "emt":
            component_types.append(ComponentType.INVERTER_EMT)
        else:
            component_types.append(ComponentType.INVERTER_AVERAGED)

    if has_motors:
        component_types.append(ComponentType.INDUCTION_MOTOR)

    if has_dynamic_loads:
        component_types.append(ComponentType.DYNAMIC_LOAD)

    if not component_types:
        component_types.append(ComponentType.STATIC_LOAD)

    if verbose:
        print(f"Components: {[c.value for c in component_types]}")

    return recommend_timestep(
        component_types=component_types,
        duration=duration,
        has_events=has_faults,
        event_clearing_time=fault_clearing_time,
        verbose=verbose,
    )


def print_timestep_guide():
    """Print a reference guide for timestep selection."""

    print("=" * 70)
    print("TIMESTEP SELECTION GUIDE FOR POWER SYSTEM SIMULATIONS")
    print("=" * 70)
    print()
    print("Component Type               | Recommended dt  | Notes")
    print("-" * 70)

    guide = [
        ("Static loads only",           "10-100 ms",  "Limited by voltage solve"),
        ("Synchronous (classic)",       "10-50 ms",   "Swing dynamics ~0.5-2s"),
        ("Synchronous (transient)",     "5-25 ms",    "Flux dynamics ~0.5s"),
        ("Synchronous (subtransient)",  "1-10 ms",    "Fast flux ~30ms"),
        ("GFL Inverter (averaged)",     "5-25 ms",    "Macro-step friendly"),
        ("GFL Inverter (EMT)",          "0.1-1 ms",   "PWM/filter dynamics"),
        ("Induction motor",             "5-25 ms",    "Electrical ~10ms"),
        ("Dynamic/recovery load",       "10-100 ms",  "Recovery ~1-10s"),
    ]

    for comp, dt_range, note in guide:
        print(f"{comp:<28} | {dt_range:<15} | {note}")

    print()
    print("RULES OF THUMB:")
    print("-" * 70)
    print("1. dt < (smallest time constant) / 5   [for stability]")
    print("2. dt < (fault clearing time) / 10    [to capture transients]")
    print("3. For mixed systems, use the most restrictive component's dt")
    print("4. Start conservative (smaller dt), then increase if too slow")
    print()
    print("TYPICAL SCENARIOS:")
    print("-" * 70)
    print("• Transient stability study:  dt = 5-10 ms,  ~100-200 pts/second")
    print("• Detailed generator study:   dt = 2-5 ms,   ~200-500 pts/second")
    print("• IBR-heavy system:           dt = 5-10 ms,  ~100-200 pts/second")
    print("• EMT study with inverters:   dt = 0.1-1 ms, ~1000-10000 pts/second")
    print()
    print("MEMORY CONSIDERATIONS:")
    print("-" * 70)
    print("• Each time point stores full state trajectory (~0.02 MB/point)")
    print("• 1000 points @ 30 buses ≈ 20 MB")
    print("• 10000 points @ 100 buses ≈ 200 MB")
    print("• Consider history truncation for long simulations")
    print("=" * 70)
