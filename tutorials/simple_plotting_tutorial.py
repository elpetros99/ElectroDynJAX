"""
Simple Plotting Tutorial

This tutorial shows how easy it is to visualize RPNN simulation results
using the Plotter class.

Just 3 lines of code:
1. Run simulation
2. Create plotter
3. Plot results!
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import pandapower.networks as pn

# Import simulator components
from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# Import the magic Plotter!
from time_domain_differentiable.plotter import Plotter

jax.config.update("jax_enable_x64", True)


def main():
    print("="*70)
    print("Simple Plotting Tutorial")
    print("="*70)

    # ========================================================================
    # Step 1: Create and Run Simulation (using IEEE Case9)
    # ========================================================================

    print("\nStep 1: Loading IEEE Case 9 network...")

    # Load pandapower Case9
    net = pn.case9()

    print(f"  Loaded {len(net.bus)} bus system")
    print(f"  {len(net.gen)} generators, {len(net.load)} loads")

    # Build RPNN solver using CLI
    print("\nStep 2: Building RPNN simulator...")
    network, initial_state, simulator_config, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=5.0,
        num_points=501,
        generator_model="transient",  # Use high-order generators
    )

    # Create simulator
    solver = Simulator(network=network)

    print(f"  Created simulator with {network.G.shape[0]} buses")
    print(f"  {len(network.components)} components")

    # Run simulation
    print("\nStep 3: Running simulation...")
    final_state = solver.run(
        initial_state,
        t_final=5.0,
        num_points=501,
    )

    # Extract results from history
    times = np.array([float(h[0]) for h in solver.history])
    states = np.stack([np.array(h[1]) for h in solver.history], axis=0)
    print(f"  Simulated {len(times)} time steps")

    # ========================================================================
    # Step 4: Create Plotter and Visualize (THE MAGIC!)
    # ========================================================================

    print("\nStep 4: Creating plots...")
    print("  This is where the Plotter makes life easy!\n")

    # Create plotter - that's it!
    plotter = Plotter(solver, times, states)

    # Now you have many easy plotting options:

    # ========================================================================
    # Option 1: Plot Everything at Once
    # ========================================================================

    print("Option 1: Plot everything with one command")
    fig_all = plotter.plot_all()
    print("  ✓ Created comprehensive overview\n")

    # ========================================================================
    # Option 2: Plot Specific Things
    # ========================================================================

    print("Option 2: Plot specific results")

    # Voltages
    fig_voltages = plotter.plot_voltages()
    print("  ✓ Plotted bus voltages")

    # Frequencies
    fig_frequencies = plotter.plot_frequencies()
    print("  ✓ Plotted generator frequencies")

    # Angles
    fig_angles = plotter.plot_angles()
    print("  ✓ Plotted generator angles\n")

    # ========================================================================
    # Option 3: Extract Data for Custom Analysis
    # ========================================================================

    print("Option 3: Extract data for custom plots")

    # Get voltages as numpy array
    voltages = plotter.get_voltages()
    print(f"  ✓ Extracted voltages: shape {voltages.shape}")

    # Get frequencies
    frequencies = plotter.get_generator_frequencies()
    print(f"  ✓ Extracted frequencies for {len(frequencies)} generators")

    # Now make custom plot
    fig_custom, ax = plt.subplots(figsize=(10, 6))
    for gen_name, freq_data in frequencies.items():
        ax.plot(times, freq_data, label=gen_name, linewidth=2)
    ax.axhline(60.0, color='k', linestyle='--', alpha=0.5, label='Nominal (60 Hz)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title('Custom Frequency Plot')
    ax.legend()
    ax.grid(True, alpha=0.3)
    print("  ✓ Created custom plot\n")

    # ========================================================================
    # Summary
    # ========================================================================

    print("="*70)
    print("Summary: How Easy Was That?")
    print("="*70)

    print("\nJust 4 lines to plot everything:")
    print("  1. solver.run(initial_state, t_final=5.0, num_points=501)")
    print("  2. times, states = solver.history[-1][0], solver.history[-1][1]")
    print("  3. plotter = Plotter(solver, times, states)")
    print("  4. plotter.plot_all()")

    print("\nWhat the Plotter gives you:")
    print("  ✓ Automatic voltage extraction and plotting")
    print("  ✓ Automatic frequency extraction (rad/s → Hz)")
    print("  ✓ Automatic angle extraction (rad → degrees)")
    print("  ✓ Comprehensive overview plot")
    print("  ✓ Easy data extraction for custom analysis")

    print("\nNo more:")
    print("  ✗ Manually extracting state indices")
    print("  ✗ Figuring out which states belong to which component")
    print("  ✗ Converting units (rad/s to Hz, etc.)")
    print("  ✗ Creating subplot layouts")
    print("  ✗ Styling plots consistently")

    print("\nThe Plotter handles all of that automatically!")
    print("="*70)

    # Show all plots
    plt.show()


if __name__ == "__main__":
    main()
