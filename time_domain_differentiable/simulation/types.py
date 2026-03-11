from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Literal

import jax.numpy as jnp
import numpy as np
import equinox as eqx

Array = jnp.ndarray


@dataclass(frozen=True)
class _ScheduledEvent:
    """Lightweight descriptor used when building deterministic schedules."""

    time: float
    kind: Literal["comp", "net"]
    index: int

class _ComponentGroup(eqx.Module):
    """Component group for batched solving.

    Groups multiple instances of the same component across different buses.
    Stored as an eqx.Module to properly integrate with JAX/Equinox pytrees.
    """
    comp: Any
    bus_idx: tuple      # Plain Python tuple of bus indices
    slot_idx: tuple     # Plain Python tuple of slot indices
    voltage_model: Any  # voltage model for this bus (same for the whole group)
    flat_start: int = 0  # Start index in flattened arrays
    flat_end: int = 0    # End index in flattened arrays


class _FlatComponentIndices(eqx.Module):
    """Pre-computed flat indices for vectorized gather/scatter operations.

    This enables parallel gather/scatter across all component instances,
    while dynamics integration remains sequential by component type.
    """
    bus_idx: Array      # (total_instances,) - bus index for each instance
    slot_idx: Array     # (total_instances,) - slot index for each instance
    total_instances: int
    # For GPU-optimized static slicing with padding
    max_group_size: int = 0  # Max instances in any group (for padding)
    n_groups: int = 0        # Number of component groups
    # Padded indices: (n_groups, max_group_size) - padded bus/slot indices per group
    padded_bus_idx: Array | None = None
    padded_slot_idx: Array | None = None
    group_masks: Array | None = None  # (n_groups, max_group_size) - True for valid instances


@functools.lru_cache(maxsize=None)
def _unit_collocation_positions(points_per_step: int) -> np.ndarray:
    """Return the normalised collocation coordinates for a RK segment."""

    if points_per_step <= 0:
        return np.zeros((0,), dtype=float)
    if points_per_step == 1:
        return np.zeros((1,), dtype=float)
    return np.linspace(0.0, 1.0, points_per_step, dtype=float)


class _SlotSolverTable(eqx.Module):
    """Structure-of-arrays layout describing each bus' component solvers."""

    slot_functions: tuple = eqx.field(static=True)
    slot_indices: Array

    @property
    def slot_count(self) -> int:
        return len(self.slot_functions)


class _ScanInputs(eqx.Module):
    """Static wiring needed by :func:`_scan_integration`."""

    slot_table: _SlotSolverTable
    trainer_branches: tuple
    voltage_models: tuple
    voltage_weights: Array
    train_mask: Array
    any_train_present: bool
    flat_indices: _FlatComponentIndices | None = None  # Pre-computed flat indices for parallel gather/scatter
    force_second_pass: bool = False  # Force second integration pass for stability
    max_voltage_iters: int = 1  # Max fixed-point iterations for voltage coupling
    voltage_tol: float = 1e-4  # Convergence tolerance for voltage iteration
    # Robustness parameters
    max_residual_norm: float = 1e6  # Max residual before flagging instability
    max_state_value: float = 1e10  # Clamp states to this magnitude
    voltage_clamp_min: float = 0.0  # Min voltage (pu)
    voltage_clamp_max: float = 2.0  # Max voltage (pu)
    # Batched ELM parameters for train_weights (eliminates lax.switch)
    elm_W_hidden: Array | None = None   # (n_buses, hidden_dim, input_dim)
    elm_B_hidden: Array | None = None   # (n_buses, hidden_dim)
    elm_activation: str = eqx.field(default="rbf", static=True)
    elm_t_start: float = eqx.field(default=0.0, static=True)
    elm_t_final: float = eqx.field(default=1.0, static=True)
    elm_ridge: float = eqx.field(default=0.0, static=True)
    elm_input_dim: int = eqx.field(default=1, static=True)
    elm_hidden_dim: int = eqx.field(default=8, static=True)
    elm_output_dim: int = eqx.field(default=2, static=True)
