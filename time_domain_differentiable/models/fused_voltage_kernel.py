"""Case-agnostic fused voltage kernel for RPNN solver.

This module provides a unified, fused kernel for voltage residual computation
that compiles once and works across different network sizes. This eliminates
per-case JIT compilation overhead.

OPTIMIZATION: Single compilation for all network sizes up to MAX_BUSES.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import equinox as eqx

Array = jnp.ndarray

# Maximum network size supported (can be increased if needed)
MAX_BUSES = 512
MAX_COMPONENTS_PER_BUS = 8
MAX_STATE_SIZE = 32


@jax.jit
def fused_network_currents_padded(
    G: Array,
    B: Array,
    voltages_padded: Array,
) -> tuple[Array, Array]:
    """Fused network current calculation with padded inputs/outputs.

    OPTIMIZATION: Fixed-size inputs/outputs enable single JIT compilation
    that works for any n_buses <= MAX_BUSES.

    Args:
        G: Conductance matrix [MAX_BUSES, MAX_BUSES] (padded)
        B: Susceptance matrix [MAX_BUSES, MAX_BUSES] (padded)
        voltages_padded: Voltage magnitudes and angles [MAX_BUSES, 2] (padded)

    Returns:
        i_real, i_imag: Network currents [MAX_BUSES] (padded, caller must slice)
    """
    # Extract voltage components
    mag = voltages_padded[:, 0]
    ang = voltages_padded[:, 1]

    # Compute V = Vm * (cos(θ) + j*sin(θ)) components directly
    cos_ang = jnp.cos(ang)
    sin_ang = jnp.sin(ang)
    v_real = mag * cos_ang
    v_imag = mag * sin_ang

    # Fused matrix-vector products (all arrays are MAX_BUSES size)
    G_v_real = G @ v_real
    G_v_imag = G @ v_imag
    B_v_real = B @ v_real
    B_v_imag = B @ v_imag

    # Combine: I = (G + jB) * V = (G*Vr - B*Vi) + j(G*Vi + B*Vr)
    i_real = G_v_real - B_v_imag
    i_imag = G_v_imag + B_v_real

    # Return full padded arrays (caller extracts actual buses)
    return i_real, i_imag


@jax.jit
def fused_residual_computation_padded(
    G: Array,
    B: Array,
    voltages_padded: Array,
    component_currents_real_padded: Array,
    component_currents_imag_padded: Array,
) -> Array:
    """Fused residual computation: network_currents - component_currents.

    OPTIMIZATION: Fixed-size inputs/outputs enable single JIT compilation
    that works for any n_buses <= MAX_BUSES.

    Args:
        G: Conductance matrix [MAX_BUSES, MAX_BUSES] (padded)
        B: Susceptance matrix [MAX_BUSES, MAX_BUSES] (padded)
        voltages_padded: Voltage magnitudes and angles [MAX_BUSES, 2] (padded)
        component_currents_real_padded: Component real currents [MAX_BUSES] (padded)
        component_currents_imag_padded: Component imag currents [MAX_BUSES] (padded)

    Returns:
        residual: Concatenated [I_net_real - I_comp_real, I_net_imag - I_comp_imag] [2*MAX_BUSES]
    """
    # Compute network currents (fused)
    net_i_real_padded, net_i_imag_padded = fused_network_currents_padded(
        G, B, voltages_padded
    )

    # Compute residual
    residual_real = net_i_real_padded - component_currents_real_padded
    residual_imag = net_i_imag_padded - component_currents_imag_padded

    # Concatenate
    return jnp.concatenate([residual_real, residual_imag])


class FusedVoltageKernel(eqx.Module):
    """Case-agnostic fused voltage kernel.

    OPTIMIZATION: Compiles once and works for all network sizes up to MAX_BUSES.
    This eliminates per-case JIT compilation overhead.

    Usage:
        kernel = FusedVoltageKernel()
        i_real, i_imag = kernel.network_currents(G_padded, B_padded, voltages, n_buses)
    """

    @staticmethod
    def pad_admittance(G: Array, B: Array) -> tuple[Array, Array]:
        """Pad admittance matrices to MAX_BUSES x MAX_BUSES.

        Args:
            G: Conductance matrix [n_buses, n_buses]
            B: Susceptance matrix [n_buses, n_buses]

        Returns:
            G_padded, B_padded: Padded to [MAX_BUSES, MAX_BUSES]
        """
        n_buses = G.shape[0]

        if n_buses > MAX_BUSES:
            raise ValueError(
                f"Network has {n_buses} buses but MAX_BUSES={MAX_BUSES}. "
                f"Increase MAX_BUSES in fused_voltage_kernel.py"
            )

        # Pad with zeros
        G_padded = jnp.zeros((MAX_BUSES, MAX_BUSES), dtype=G.dtype)
        G_padded = G_padded.at[:n_buses, :n_buses].set(G)

        B_padded = jnp.zeros((MAX_BUSES, MAX_BUSES), dtype=B.dtype)
        B_padded = B_padded.at[:n_buses, :n_buses].set(B)

        return G_padded, B_padded

    @staticmethod
    def pad_voltages(voltages: Array) -> Array:
        """Pad voltage array to [MAX_BUSES, 2].

        Args:
            voltages: Voltages [n_buses, 2]

        Returns:
            voltages_padded: Padded to [MAX_BUSES, 2]
        """
        n_buses = voltages.shape[0]
        if n_buses > MAX_BUSES:
            raise ValueError(
                f"Network has {n_buses} buses but MAX_BUSES={MAX_BUSES}"
            )

        voltages_padded = jnp.zeros((MAX_BUSES, 2), dtype=voltages.dtype)
        voltages_padded = voltages_padded.at[:n_buses, :].set(voltages)
        return voltages_padded

    def network_currents(
        self,
        G_padded: Array,
        B_padded: Array,
        voltages: Array,
    ) -> tuple[Array, Array]:
        """Compute network currents using fused kernel.

        Args:
            G_padded: Padded conductance [MAX_BUSES, MAX_BUSES]
            B_padded: Padded susceptance [MAX_BUSES, MAX_BUSES]
            voltages: Voltages [n_buses, 2]

        Returns:
            i_real, i_imag: Network currents [n_buses] (unpadded)
        """
        n_buses = voltages.shape[0]

        # Pad voltages to MAX_BUSES
        voltages_padded = self.pad_voltages(voltages)

        # Compute (returns padded result)
        i_real_padded, i_imag_padded = fused_network_currents_padded(
            G_padded, B_padded, voltages_padded
        )

        # Extract actual buses (outside JIT)
        return i_real_padded[:n_buses], i_imag_padded[:n_buses]

    @staticmethod
    def pad_currents(currents: Array) -> Array:
        """Pad current array to [MAX_BUSES].

        Args:
            currents: Currents [n_buses]

        Returns:
            currents_padded: Padded to [MAX_BUSES]
        """
        n_buses = currents.shape[0]
        if n_buses > MAX_BUSES:
            raise ValueError(
                f"Network has {n_buses} buses but MAX_BUSES={MAX_BUSES}"
            )

        currents_padded = jnp.zeros(MAX_BUSES, dtype=currents.dtype)
        currents_padded = currents_padded.at[:n_buses].set(currents)
        return currents_padded

    def residual(
        self,
        G_padded: Array,
        B_padded: Array,
        voltages: Array,
        component_currents_real: Array,
        component_currents_imag: Array,
    ) -> Array:
        """Compute voltage residual using fused kernel.

        Args:
            G_padded: Padded conductance [MAX_BUSES, MAX_BUSES]
            B_padded: Padded susceptance [MAX_BUSES, MAX_BUSES]
            voltages: Voltages [n_buses, 2]
            component_currents_real: Component real currents [n_buses]
            component_currents_imag: Component imag currents [n_buses]

        Returns:
            residual: [2 * n_buses] concatenated residual (unpadded)
        """
        n_buses = voltages.shape[0]

        # Pad inputs to MAX_BUSES
        voltages_padded = self.pad_voltages(voltages)
        comp_i_r_padded = self.pad_currents(component_currents_real)
        comp_i_i_padded = self.pad_currents(component_currents_imag)

        # Compute (returns padded result)
        residual_padded = fused_residual_computation_padded(
            G_padded,
            B_padded,
            voltages_padded,
            comp_i_r_padded,
            comp_i_i_padded,
        )

        # Extract actual buses (outside JIT)
        # residual is [2*MAX_BUSES], we want [2*n_buses]
        return jnp.concatenate([
            residual_padded[:n_buses],  # real part
            residual_padded[MAX_BUSES:MAX_BUSES+n_buses]  # imag part
        ])


# Pre-instantiate global kernel (compiles on first use)
_GLOBAL_FUSED_KERNEL = FusedVoltageKernel()


def get_fused_kernel() -> FusedVoltageKernel:
    """Get the global fused kernel instance.

    OPTIMIZATION: Single kernel instance is reused across all simulations,
    ensuring JIT compilation happens only once.

    Returns:
        FusedVoltageKernel instance
    """
    return _GLOBAL_FUSED_KERNEL
