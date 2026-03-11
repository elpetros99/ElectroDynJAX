"""Run the multistep simulator on IEEE case 9 with transient generators.

GPU-optimized version that keeps computations on device using JAX.

This tutorial mirrors :mod:`time_domain_differentiable.cli.main_clean_rpnn_IEEE24`
but swaps the per-bus synchronous machine for the higher-order transient model
(including AVR, governor, and PSS dynamics).  The script schedules a small
mechanical power pulse on the first generator, executes the multistep simulator,
and produces a compact set of diagnostic plots.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp

# Use Agg backend for faster plotting (no display overhead)
matplotlib.use('Agg')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator


# ============================================================================
# GPU-OPTIMIZED JAX ANALYSIS FUNCTIONS (JIT-compiled for GPU acceleration)
# ============================================================================

@jax.jit
def compute_drift_and_excursion(
    generator_states: jax.Array,
    times: jax.Array,
    event_time: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute pre-event drift and post-event excursion on GPU.

    Args:
        generator_states: [num_points, n_states] array
        times: [num_points] array
        event_time: Event time in seconds

    Returns:
        max_drift: [n_states] array of max drift before event
        peak_excursion: [n_states] array of peak excursion after event
    """
    pre_event_mask = times < event_time - 1e-12
    post_event_mask = times >= event_time - 1e-12

    baseline = generator_states[0]

    # Pre-event drift
    pre_event_states = jnp.where(
        pre_event_mask[:, None],
        generator_states,
        baseline[None, :],  # Fill masked with baseline to not affect max
    )
    max_drift = jnp.max(jnp.abs(pre_event_states - baseline), axis=0)

    # Post-event excursion
    post_event_states = jnp.where(
        post_event_mask[:, None],
        generator_states,
        baseline[None, :],  # Fill masked with baseline
    )
    peak_excursion = jnp.max(jnp.abs(post_event_states - baseline), axis=0)

    return max_drift, peak_excursion


@jax.jit
def _extract_oscillation_metrics_jit(
    signal: jax.Array,
    time: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """JIT-compiled core of oscillation metrics extraction.

    Args:
        signal: [num_points] oscillation signal
        time: [num_points] time array

    Returns:
        Tuple of (zero_crossings, est_freq)
    """
    # Find zero crossings
    sign_changes = jnp.diff(jnp.sign(signal))
    zero_crossings = jnp.sum(jnp.abs(sign_changes) > 0)

    # Estimate frequency from zero crossings
    # We use a simplified version for GPU - just count crossings
    crossing_indices = jnp.where(jnp.abs(sign_changes) > 0, size=100, fill_value=-1)[0]
    valid_crossings = crossing_indices >= 0
    crossing_times = jnp.where(valid_crossings, time[crossing_indices], 0.0)

    # Compute mean half-period from valid crossings
    # Use masking instead of dynamic slicing to work with JIT
    half_periods = jnp.diff(crossing_times)
    # Mask out invalid half-periods (where either crossing was invalid)
    valid_half_periods = valid_crossings[:-1] & valid_crossings[1:]
    masked_half_periods = jnp.where(valid_half_periods & (half_periods > 0), half_periods, 0.0)

    # Compute mean only over valid half-periods
    sum_valid = jnp.sum(masked_half_periods)
    count_valid = jnp.sum(valid_half_periods & (half_periods > 0))
    mean_half_period = jnp.where(count_valid >= 1, sum_valid / count_valid, 0.0)

    est_freq = jnp.where(
        mean_half_period > 0,
        1.0 / (2.0 * mean_half_period),
        0.0,
    )

    return zero_crossings, est_freq


def extract_oscillation_metrics(
    signal: jax.Array,
    time: jax.Array,
) -> dict[str, Any]:
    """Extract oscillation metrics (zero-crossings, frequency) on GPU.

    Args:
        signal: [num_points] oscillation signal
        time: [num_points] time array

    Returns:
        Dictionary with zero_crossings count and estimated frequency
    """
    # Call JIT-compiled function
    zero_crossings, est_freq = _extract_oscillation_metrics_jit(signal, time)

    # Convert to Python types outside JIT
    return {
        "zero_crossings": int(zero_crossings),
        "est_freq_hz": float(est_freq) if float(est_freq) > 0 else None,
    }


def find_generator_slots(
    network,
    component_mask: np.ndarray,
    keep_buses: list,
) -> list[tuple[str, int, int]]:
    """Find all generator component slots (runs on CPU - not performance critical).

    Args:
        network: Network object
        component_mask: Boolean mask of active components
        keep_buses: List of bus indices

    Returns:
        List of (label, bus_idx, comp_idx) tuples for generators
    """
    generator_slots: list[tuple[str, int, int]] = []

    for bus_idx, comps in enumerate(network.components):
        for comp_idx, comp in enumerate(comps):
            if not component_mask[bus_idx][comp_idx]:
                continue
            if getattr(comp, "static", False):
                continue
            if comp.n_states >= 7:  # classic or transient synchronous machine
                bus_label = f"bus{keep_buses[bus_idx]}"
                generator_slots.append((bus_label, bus_idx, comp_idx))

    return generator_slots


# ============================================================================
# MAIN SIMULATION AND ANALYSIS
# ============================================================================

def run_simulation(
    simulator: Simulator,
    ini_states: jax.Array,
    duration: float,
    num_points: int,
) -> tuple[float, float, float]:
    """Run simulation with timing (pure simulation, no diagnostics).

    Returns:
        Tuple of (warmup_elapsed, main_elapsed, estimated_compile)
    """
    # Warmup run (includes compilation)
    warmup_start = time.perf_counter()
    simulator.run(ini_states, t_final=duration, num_points=num_points)
    warmup_elapsed = time.perf_counter() - warmup_start

    # Main run (cached, no compilation)
    main_start = time.perf_counter()
    simulator.run(ini_states, t_final=duration, num_points=num_points)
    main_elapsed = time.perf_counter() - main_start

    estimated_compile = max(warmup_elapsed - main_elapsed, 0.0)

    return warmup_elapsed, main_elapsed, estimated_compile


def extract_history_to_jax(
    simulator: Simulator,
) -> tuple[jax.Array, jax.Array]:
    """Extract history as JAX arrays (keeps data on GPU).

    Args:
        simulator: Simulator with history

    Returns:
        times: [num_points] JAX array
        states: [num_points, n_buses, n_comps, n_states] JAX array
    """
    # Extract to JAX arrays directly (stays on GPU if possible)
    times = jnp.array([entry[0] for entry in simulator.history], dtype=jnp.float64)
    states = jnp.array([entry[1] for entry in simulator.history], dtype=jnp.float64)

    return times, states


def analyze_generator_dynamics(
    times: jax.Array,
    states: jax.Array,
    target_bus: int,
    event_time: float,
    state_labels: list[str],
) -> dict:
    """Analyze generator dynamics using GPU-accelerated JAX operations.

    Args:
        times: [num_points] time array (JAX)
        states: [num_points, n_buses, n_comps, n_states] state array (JAX)
        target_bus: Target bus index
        event_time: Event time in seconds
        state_labels: List of state variable names

    Returns:
        Dictionary with analysis results
    """
    generator_states = states[:, target_bus, 0, :]

    # Compute metrics on GPU
    max_drift, peak_excursion = compute_drift_and_excursion(
        generator_states, times, event_time
    )

    # Analyze omega oscillation
    post_event_mask = times >= event_time - 1e-12
    omega_signal = generator_states[:, 1] - generator_states[0, 1]
    post_omega = jnp.where(post_event_mask, omega_signal, 0.0)
    omega_time = jnp.where(post_event_mask, times, 0.0)

    omega_summary = extract_oscillation_metrics(post_omega, omega_time)

    # Convert to Python types for printing (minimal transfer)
    max_drift_np = np.asarray(max_drift)
    peak_excursion_np = np.asarray(peak_excursion)

    return {
        "max_drift": max_drift_np,
        "peak_excursion": peak_excursion_np,
        "omega_summary": omega_summary,
        "state_labels": state_labels,
    }


def print_analysis_results(analysis: dict) -> None:
    """Print analysis results to console."""
    state_labels = analysis["state_labels"]
    max_drift = analysis["max_drift"]
    peak_excursion = analysis["peak_excursion"]
    omega_summary = analysis["omega_summary"]

    print("Pre-event max absolute drift per state:")
    for name, drift in zip(state_labels, max_drift):
        print(f"  {name:6s}: {drift:.3e}")

    print("\nPost-event peak excursion per state (abs(delta from t=0)):")
    for name, val in zip(state_labels, peak_excursion):
        print(f"  {name:6s}: {val:.3e}")

    print("\nRotor-speed oscillation summary (post-event):")
    print(f"  zero-crossings: {omega_summary['zero_crossings']}")
    freq_text = (
        f"{omega_summary['est_freq_hz']:.3f} Hz"
        if omega_summary["est_freq_hz"]
        else "n/a"
    )
    print(f"  est. freq:     {freq_text}")


def generate_plots(
    times: jax.Array,
    states: jax.Array,
    generator_slots: list[tuple[str, int, int]],
    network,
    event_time: float,
    state_labels: list[str],
    output_path: str = "case9_transient_multistep.png",
    plot_stride: int = 1,
) -> None:
    """Generate diagnostic plots (downsampled for performance).

    Args:
        times: Time array (JAX)
        states: States array (JAX)
        generator_slots: List of generator locations
        network: Network object
        event_time: Event time in seconds
        state_labels: List of state variable names
        output_path: Output file path
        plot_stride: Stride for downsampling (1 = no downsampling)
    """
    # Downsample for plotting (reduces memory and plotting time)
    times_plot = np.asarray(times[::plot_stride])
    states_plot = np.asarray(states[::plot_stride])

    state_indices = {name: idx for idx, name in enumerate(state_labels)}

    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    axes_flat = axes.ravel()

    for ax, name in zip(axes_flat, state_labels):
        idx = state_indices[name]
        ax.axvline(event_time, color="k", linestyle="--", linewidth=1, label="event")

        for label, bus_idx, comp_idx in generator_slots:
            comp = network.components[bus_idx][comp_idx]
            n_states = comp.n_states
            if idx >= n_states:
                continue
            state_slice = states_plot[:, bus_idx, comp_idx, :n_states]
            ax.plot(times_plot, state_slice[:, idx], label=label, linewidth=1.5)

        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    axes_flat[-1].set_xlabel("Time [s]")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"\nPlot saved to {output_path}")


def print_component_voltages_currents(
    states: jax.Array,
    network,
    component_mask: np.ndarray,
    keep_buses: list,
) -> None:
    """Print component voltages and currents (start -> end).

    Args:
        states: States array (JAX or NumPy)
        network: Network object
        component_mask: Boolean mask of active components
        keep_buses: List of bus indices
    """
    # Convert to numpy for iteration (minimal transfer)
    states_np = np.asarray(states)

    print("\nPer-component voltages and currents (start -> end):")
    for bus_idx, comps in enumerate(network.components):
        for comp_idx, comp in enumerate(comps):
            if not component_mask[bus_idx][comp_idx]:
                continue
            n_states = comp.n_states
            comp_states = states_np[:, bus_idx, comp_idx, :n_states]
            start = comp_states[0]
            end = comp_states[-1]

            I_D0, I_Q0 = comp.current_fn(jnp.asarray(start))
            I_DF, I_QF = comp.current_fn(jnp.asarray(end))

            label = (
                "generator"
                if (not getattr(comp, "static", False) and n_states >= 7)
                else "load"
            )
            print(
                f"  bus {keep_buses[bus_idx]:2d} comp {comp_idx}: {label}\n"
                f"    Vθ start=({start[-2]:+.4f}, {start[-1]:+.4f}) "
                f"end=({end[-2]:+.4f}, {end[-1]:+.4f})\n"
                f"    I_DQ start=({float(I_D0):+.4f}, {float(I_Q0):+.4f}) "
                f"end=({float(I_DF):+.4f}, {float(I_QF):+.4f})"
            )


def main() -> None:
    """Main entry point - GPU-optimized simulation and analysis."""
    # Use float64 everywhere to avoid current-mismatch triggers from truncation.
    jax.config.update("jax_enable_x64", True)

    # Configuration from environment
    duration = float(os.environ.get("CASE9_DURATION", 1.0))
    num_points = int(os.environ.get("CASE9_NUM_POINTS", 101))  # Reduced for speed
    event_time = 0.3 * duration
    enable_plots = os.environ.get("ENABLE_PLOTS", "0") == "1"  # Disabled for speed
    plot_stride = int(os.environ.get("PLOT_STRIDE", 2))  # Downsample plots
    verbose_currents = os.environ.get("VERBOSE_CURRENTS", "0") == "1"  # Disabled for speed

    # Load case
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    # Build network
    network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_points,
        generator_model="transient",
    )

    # Setup simulator
    simulator = Simulator(network=network)

    keep_map = {int(bus): idx for idx, bus in enumerate(keep_buses)}
    target_gen_bus = (
        int(net.gen.bus.iloc[0]) if len(net.gen) else int(net.ext_grid.bus.iloc[0])
    )
    target_bus = keep_map[target_gen_bus]

    # Add event
    simulator.add_step_event(
        bus_idx=target_bus,
        comp_idx=0,
        indices=[5],
        deltas=[0.25],
        T_event=event_time,
    )

    # Run simulation with timing
    print("Running GPU-optimized simulation...")
    print(f"  Configuration: {num_points} timesteps over {duration}s duration")
    warmup_elapsed, main_elapsed, estimated_compile = run_simulation(
        simulator, ini_states, duration, num_points
    )

    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    print(f"\n1st run (compilation + execution): {warmup_elapsed:.3f}s")
    print(f"2nd run (cached execution only):    {main_elapsed:.3f}s")
    print(f"Estimated compilation time:         {estimated_compile:.3f}s")
    print(f"\nActual simulation cost:             {main_elapsed:.3f}s")
    print(f"Throughput:                         {num_points/main_elapsed:.1f} timesteps/sec")
    print("="*70)

    # Extract history (keep on GPU as JAX arrays)
    print("\nExtracting history to GPU arrays...")
    times, states = extract_history_to_jax(simulator)

    # Analyze dynamics (GPU-accelerated)
    print("Analyzing dynamics on GPU...")
    state_labels = ["delta", "omega", "E_d", "E_q", "E_fd", "P_m", "x_pss", "V", "theta"]
    analysis = analyze_generator_dynamics(
        times, states, target_bus, event_time, state_labels
    )

    # Print results
    print()
    print_analysis_results(analysis)

    # Generate plots (optional)
    if enable_plots:
        print("\nGenerating plots...")
        component_mask = np.asarray(network._component_mask_tree, dtype=bool)
        generator_slots = find_generator_slots(network, component_mask, keep_buses)

        generate_plots(
            times,
            states,
            generator_slots,
            network,
            event_time,
            state_labels,
            plot_stride=plot_stride,
        )

    # Print component details (optional)
    if verbose_currents:
        component_mask = np.asarray(network._component_mask_tree, dtype=bool)
        print_component_voltages_currents(states, network, component_mask, keep_buses)


if __name__ == "__main__":
    main()
