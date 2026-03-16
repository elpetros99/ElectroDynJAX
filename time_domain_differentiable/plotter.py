"""
Simple Plotter for RPNN Simulation Results

Makes it easy to visualize power system simulation results with minimal code.

Usage:
------
from time_domain_differentiable.plotter import Plotter

# After running simulation
times = np.array([float(h[0]) for h in simulator.history])
states = np.stack([np.array(h[1]) for h in simulator.history], axis=0)

# Create plotter
plotter = Plotter(simulator, times, states)

# Plot everything
plotter.plot_all()

# Or plot specific things
plotter.plot_voltages()
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
import numpy as np


class Plotter:
    """
    Simple interface for plotting RPNN simulation results.

    States are expected to have shape ``(n_time, n_buses, n_slots, n_features)``
    where the last two features per slot are V_re and V_im.
    """

    def __init__(self, simulator, times: np.ndarray, states: np.ndarray):
        self.simulator = simulator
        self.network = simulator.network
        self.times = np.array(times)
        self.states = np.array(states)

        self.num_buses = self.network.G.shape[0]

    # ------------------------------------------------------------------
    # Data extraction helpers
    # ------------------------------------------------------------------

    def get_voltages(self) -> np.ndarray:
        """Extract bus voltage magnitudes, shape ``(n_time, n_bus)``."""
        # Last 2 features are V_re, V_im; use slot 0
        v_re = self.states[:, :, 0, -2]
        v_im = self.states[:, :, 0, -1]
        return np.sqrt(v_re ** 2 + v_im ** 2)

    def get_voltage_angles(self) -> np.ndarray:
        """Extract bus voltage angles in degrees, shape ``(n_time, n_bus)``."""
        v_re = self.states[:, :, 0, -2]
        v_im = self.states[:, :, 0, -1]
        return np.arctan2(v_im, v_re) * 180 / np.pi

    def get_generator_frequencies(self) -> Dict[str, np.ndarray]:
        """Extract generator rotor speeds (feature index 1) as Hz.

        Returns a dict mapping ``"gen_<bus>"`` to frequency arrays.
        """
        from time_domain_differentiable.components.base import ComponentKind

        frequencies: Dict[str, np.ndarray] = {}
        mask = np.array(self.network._component_mask)
        type_ids = np.array(self.network._component_type_ids)

        for bus in range(self.num_buses):
            for slot in range(mask.shape[1]):
                if not mask[bus, slot]:
                    continue
                kind = int(type_ids[bus, slot])
                if kind == int(ComponentKind.SYNCHRONOUS):
                    omega = self.states[:, bus, slot, 1]
                    frequencies[f"gen_bus{bus}"] = omega * 60.0  # p.u. -> Hz
        return frequencies

    def get_generator_angles(self) -> Dict[str, np.ndarray]:
        """Extract generator rotor angles (feature index 2) in degrees."""
        from time_domain_differentiable.components.base import ComponentKind

        angles: Dict[str, np.ndarray] = {}
        mask = np.array(self.network._component_mask)
        type_ids = np.array(self.network._component_type_ids)

        for bus in range(self.num_buses):
            for slot in range(mask.shape[1]):
                if not mask[bus, slot]:
                    continue
                kind = int(type_ids[bus, slot])
                if kind == int(ComponentKind.SYNCHRONOUS):
                    theta = self.states[:, bus, slot, 2]
                    angles[f"gen_bus{bus}"] = theta * 180 / np.pi
        return angles

    # ------------------------------------------------------------------
    # Plotting methods
    # ------------------------------------------------------------------

    def plot_voltages(self, bus_indices: Optional[List[int]] = None, figsize=(10, 6)):
        """Plot bus voltage magnitudes."""
        V_mag = self.get_voltages()
        if bus_indices is None:
            bus_indices = list(range(self.num_buses))

        fig, ax = plt.subplots(figsize=figsize)
        for b in bus_indices:
            ax.plot(self.times, V_mag[:, b], label=f'Bus {b}', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Voltage (p.u.)')
        ax.set_title('Bus Voltage Magnitudes')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        return fig

    def plot_frequencies(self, figsize=(10, 6)):
        """Plot generator frequencies."""
        freqs = self.get_generator_frequencies()
        if not freqs:
            print("No generators found.")
            return None

        fig, ax = plt.subplots(figsize=figsize)
        for name, f in freqs.items():
            ax.plot(self.times, f, label=name, linewidth=2)
        ax.axhline(60.0, color='k', linestyle='--', alpha=0.5, label='Nominal')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title('Generator Frequencies')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        return fig

    def plot_angles(self, figsize=(10, 6)):
        """Plot generator rotor angles."""
        angles = self.get_generator_angles()
        if not angles:
            print("No generators found.")
            return None

        fig, ax = plt.subplots(figsize=figsize)
        for name, a in angles.items():
            ax.plot(self.times, a, label=name, linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Rotor Angle (deg)')
        ax.set_title('Generator Rotor Angles')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        return fig

    def plot_all(self, figsize=(16, 10)):
        """Create a 2x2 overview of voltages, frequencies, angles, and summary."""
        fig = plt.figure(figsize=figsize)

        V_mag = self.get_voltages()

        ax1 = plt.subplot(2, 2, 1)
        for b in range(self.num_buses):
            ax1.plot(self.times, V_mag[:, b], label=f'Bus {b}', linewidth=2)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Voltage (p.u.)')
        ax1.set_title('Bus Voltages')
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        ax2 = plt.subplot(2, 2, 2)
        freqs = self.get_generator_frequencies()
        if freqs:
            for name, f in freqs.items():
                ax2.plot(self.times, f, label=name, linewidth=2)
            ax2.axhline(60.0, color='k', linestyle='--', alpha=0.5)
            ax2.set_title('Generator Frequencies')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8)
        else:
            ax2.text(0.5, 0.5, 'No Generators', ha='center', va='center')
        ax2.set_xlabel('Time (s)')

        ax3 = plt.subplot(2, 2, 3)
        angles = self.get_generator_angles()
        if angles:
            for name, a in angles.items():
                ax3.plot(self.times, a, label=name, linewidth=2)
            ax3.set_title('Rotor Angles')
            ax3.set_ylabel('Angle (deg)')
            ax3.grid(True, alpha=0.3)
            ax3.legend(fontsize=8)
        else:
            ax3.text(0.5, 0.5, 'No Generators', ha='center', va='center')
        ax3.set_xlabel('Time (s)')

        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('off')
        txt = (
            f"Simulation Summary\n{'=' * 40}\n\n"
            f"Time: {self.times[0]:.2f} - {self.times[-1]:.2f} s\n"
            f"Steps: {len(self.times)}\n"
            f"Buses: {self.num_buses}\n\n"
            f"Voltage range: {np.min(V_mag):.4f} - {np.max(V_mag):.4f} p.u.\n"
        )
        if freqs:
            fa = np.concatenate([f[:, None] for f in freqs.values()], axis=1)
            txt += f"Freq range: {np.min(fa):.3f} - {np.max(fa):.3f} Hz\n"
        ax4.text(0.1, 0.95, txt, transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top', family='monospace')

        plt.suptitle('Simulation Overview', fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
