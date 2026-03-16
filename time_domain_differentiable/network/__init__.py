"""JAX network model for computing bus currents.

The network mirrors the PyTorch based implementation but operates on
:mod:`jax.numpy` arrays.  Given bus voltages it evaluates the network
currents and aggregates component currents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import jax
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse
# from .base import Array, Component, ComponentKind

from ..components import ComponentKind,ComponentSubkind
from ..components import (
    Component,
    ComponentSolution,
    pad_component_grid,
    solve_batch_same_component,
)
from ..components.base import _IMEX_SCHEMES, IMEXScheme, _gpu_newton_solve
from ..components.equations import (
    sync_dq_currents,
    sync_dq_to_network,
    sync_electrical_power,
    sync_classic_dynamics as _eq_classic_dyn,
    sync_transient_dynamics as _eq_transient_dyn,
    sync_transient_dynamics_mat as _eq_transient_dyn_mat,
    sync_classic_dynamics_mat as _eq_classic_dyn_mat,
    motor_currents as _eq_motor_cur,
    motor_dynamics as _eq_motor_dyn,
    static_load_currents as _eq_static_load_cur,
    dynamic_load_currents as _eq_dload_cur,
    dynamic_load_dynamics as _eq_dload_dyn,
    inverter_avg_currents as _eq_inv_avg_cur,
    inverter_avg_dynamics as _eq_avg_dyn,
    inverter_gfl_currents as _eq_inv_gfl_cur,
    inverter_gfl_dynamics as _eq_gfl_dyn,
    inverter_emt_dynamics as _eq_emt_dyn,
    # Vectorized dispatch wrappers
    motor_dynamics_vec as _motor_dyn_vec,
    dynamic_load_dynamics_vec as _dload_dyn_vec,
    dynamic_load_currents_vec as _dload_cur_vec,
    inverter_gfl_dynamics_vec as _gfl_dyn_vec,
    inverter_emt_dynamics_vec as _emt_dyn_vec,
    inverter_avg_dynamics_vec as _avg_dyn_vec,
)

Array = jnp.ndarray


@dataclass(frozen=True)
class AdmittanceStatistics:
    """Summary of the admittance sparsity and flop counts."""

    size: Tuple[int, int]
    nnz_G: int
    nnz_B: int
    nnz_Y: int
    density_G: float
    density_B: float
    density_Y: float
    dense_flops_per_solve: int
    sparse_flops_per_solve: int


def _make_slot_branch(comp: Component, active: bool):
    active_flag = bool(active)

    def branch(operand):
        state, v_local, full_states, bus_index = operand

        # Compute both paths for better kernel fusion using jnp.where
        # instead of lax.cond which prevents fusion across branches
        n = comp.n_states
        st = state[:n]
        if n >= 2:
            st = st.at[-2:].set(v_local)

        # Active path: compute currents
        i_real_active, i_imag_active = comp.currents(st)

        # Inactive path: zero currents
        zero = jnp.zeros((), dtype=state.dtype)
        i_real_inactive, i_imag_inactive = zero, zero

        # Select based on active flag using jnp.where for better fusion
        i_real = jnp.where(active_flag, i_real_active, i_real_inactive)
        i_imag = jnp.where(active_flag, i_imag_active, i_imag_inactive)

        return i_real, i_imag

    return branch


def _build_component_branch_table(
    component_tree: Sequence[Sequence[Component]],
    mask_tree: Sequence[Sequence[bool]],
) -> tuple[tuple, Array]:
    """Return a flat branch table and per-slot indices for each bus."""

    flat_branches = []
    index_rows: list[list[int]] = []
    for comps_bus, mask_bus in zip(component_tree, mask_tree):
        row: list[int] = []
        for comp, active in zip(comps_bus, mask_bus):
            flat_branches.append(_make_slot_branch(comp, active))
            row.append(len(flat_branches) - 1)
        index_rows.append(row)

    if index_rows:
        branch_indices = jnp.asarray(index_rows, dtype=jnp.int32)
    else:
        branch_indices = jnp.zeros((0, 0), dtype=jnp.int32)
    return tuple(flat_branches), branch_indices


def _is_sparse(matrix: Array, threshold: float = 0.2) -> bool:
    """Return ``True`` if ``matrix`` is sufficiently sparse for ``BCOO`` ops."""

    host = np.asarray(jax.device_get(matrix))
    if host.size == 0:
        return False
    nnz = np.count_nonzero(host)
    density = float(nnz) / float(host.size)
    return density <= threshold


def _combine_admittance(G: Array, B: Array) -> Array:
    """Return ``G + 1j * B`` with the minimal complex dtype."""

    complex_dtype = jnp.result_type(G.dtype, B.dtype, jnp.complex64)
    return G.astype(complex_dtype) + 1j * B.astype(complex_dtype)


def _build_sparse_operator(
    matrix: Array | None, *, nse: int | None = None
) -> jsparse.BCOO | None:
    if matrix is None:
        return None
    if nse is None:
        return jsparse.BCOO.fromdense(matrix)
    return jsparse.BCOO.fromdense(matrix, nse=int(nse))


# ============================================================================
# OPTIMIZATION: Separate current functions for grouped-by-subkind processing
# ============================================================================

def _current_sync_transient(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for synchronous transient generator (subkind=11).

    Param layout: [X_d, X_q, X_d_dash, X_q_dash, Rs, ...]
    """
    I_d, I_q = sync_dq_currents(
        state_slot[0], state_slot[2], state_slot[3],
        v_local[0], v_local[1],
        param_vec[2], param_vec[3], param_vec[4],
    )
    return sync_dq_to_network(I_d, I_q, state_slot[0])


def _current_inverter_avg(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for averaged GFL inverter (subkind=32)."""
    return _eq_inv_avg_cur(state_slot[0], state_slot[1], state_slot[4], v_local[1])


def _current_static_load(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for static load (subkind=0).

    Param layout: [V_ref, ?, alpha, ...]
    """
    return _eq_static_load_cur(
        state_slot[0], state_slot[1],
        v_local[0], v_local[1],
        param_vec[0], param_vec[2],
    )


def _current_sync_classic(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for classic synchronous generator (subkind=10).

    Param layout: [X_d_dash, X_q_dash, Xq, Rs, ...]
    """
    I_d, I_q = sync_dq_currents(
        state_slot[0], state_slot[2], state_slot[3],
        v_local[0], v_local[1],
        param_vec[0], param_vec[1], param_vec[3],
    )
    return sync_dq_to_network(I_d, I_q, state_slot[0])


def _current_inverter_gfl(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for GFL inverter LCL/EMT (subkind=30,31)."""
    return _eq_inv_gfl_cur(state_slot[2], state_slot[3], state_slot[8], v_local[1])


def _current_motor(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for induction motor (subkind=40).

    Param layout: [Rs, X_prime, ...]
    """
    return _eq_motor_cur(
        state_slot[0], state_slot[1],
        v_local[0], v_local[1],
        param_vec[0], param_vec[1],
    )


def _current_dynamic_load(state_slot: Array, param_vec: Array, v_local: Array) -> Tuple[Array, Array]:
    """Current injection for dynamic load (subkind=41)."""
    return _dload_cur_vec(state_slot, param_vec, v_local)


def _currents_grouped_by_subkind(
    subkind_ids: Array,
    state_batch: Array,
    param_batch: Array,
    v_bus_batch: Array,
    mask: Array,
    precomputed_masks: dict[str, Array] | None = None,
) -> Tuple[Array, Array]:
    """Compute currents using matrix-based operations (no conditionals).

    Computes ALL current types simultaneously and uses boolean masks to select.
    This is more GPU-friendly as it avoids branching.

    Args:
        subkind_ids: (N,) component subkind IDs
        state_batch: (N, state_len) states
        param_batch: (N, param_len) parameters
        v_bus_batch: (N, 2) voltages
        mask: (N,) active flags
        precomputed_masks: Optional precomputed masks from precompute_currents_masks()

    Returns:
        i_real: (N,) real current injections
        i_imag: (N,) imaginary current injections
    """
    N = subkind_ids.shape[0]
    zero = jnp.zeros(N, dtype=state_batch.dtype)

    # Compute ALL current types for ALL components in parallel using vmap
    ir_static, ii_static = jax.vmap(_current_static_load)(state_batch, param_batch, v_bus_batch)
    ir_sync_classic, ii_sync_classic = jax.vmap(_current_sync_classic)(state_batch, param_batch, v_bus_batch)
    ir_sync_trans, ii_sync_trans = jax.vmap(_current_sync_transient)(state_batch, param_batch, v_bus_batch)
    ir_inv_gfl, ii_inv_gfl = jax.vmap(_current_inverter_gfl)(state_batch, param_batch, v_bus_batch)
    ir_inv_avg, ii_inv_avg = jax.vmap(_current_inverter_avg)(state_batch, param_batch, v_bus_batch)
    ir_motor, ii_motor = jax.vmap(_current_motor)(state_batch, param_batch, v_bus_batch)
    ir_dyn_load, ii_dyn_load = jax.vmap(_current_dynamic_load)(state_batch, param_batch, v_bus_batch)

    # Replace NaN and Inf with 0 — mismatched component types may produce
    # division-by-zero (Inf) or 0/0 (NaN); both must become 0 before masking.
    def _safe(x):
        return jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    ir_static, ii_static = _safe(ir_static), _safe(ii_static)
    ir_sync_classic, ii_sync_classic = _safe(ir_sync_classic), _safe(ii_sync_classic)
    ir_sync_trans, ii_sync_trans = _safe(ir_sync_trans), _safe(ii_sync_trans)
    ir_inv_gfl, ii_inv_gfl = _safe(ir_inv_gfl), _safe(ii_inv_gfl)
    ir_inv_avg, ii_inv_avg = _safe(ir_inv_avg), _safe(ii_inv_avg)
    ir_motor, ii_motor = _safe(ir_motor), _safe(ii_motor)
    ir_dyn_load, ii_dyn_load = _safe(ir_dyn_load), _safe(ii_dyn_load)

    # Use precomputed masks or compute on the fly
    if precomputed_masks is not None:
        m = precomputed_masks
    else:
        m = precompute_currents_masks(subkind_ids)

    # Combine using masks
    i_real = (
        m['static'] * ir_static +
        m['sync_classic'] * ir_sync_classic +
        m['sync_trans'] * ir_sync_trans +
        m['inv_gfl'] * ir_inv_gfl +
        m['inv_avg'] * ir_inv_avg +
        m['motor'] * ir_motor +
        m['dyn_load'] * ir_dyn_load
    )
    i_imag = (
        m['static'] * ii_static +
        m['sync_classic'] * ii_sync_classic +
        m['sync_trans'] * ii_sync_trans +
        m['inv_gfl'] * ii_inv_gfl +
        m['inv_avg'] * ii_inv_avg +
        m['motor'] * ii_motor +
        m['dyn_load'] * ii_dyn_load
    )

    # Apply active component mask
    i_real = jnp.where(mask, i_real, zero)
    i_imag = jnp.where(mask, i_imag, zero)

    return i_real, i_imag


def _currents_gpu_optimized(
    subkind_ids: Array,
    state_batch: Array,
    param_batch: Array,
    v_bus_batch: Array,
    mask: Array,
) -> Tuple[Array, Array]:
    """GPU-optimized current calculation using jax.lax.switch.

    This version uses a single jax.lax.switch per element instead of
    multiple jax.lax.cond at the batch level. This is more GPU-friendly
    because:
    1. All elements are processed in parallel
    2. No batch-level branching that could cause kernel splits
    3. Better memory coalescing for uniform workloads

    Args:
        subkind_ids: (N,) component subkind IDs
        state_batch: (N, state_len) states
        param_batch: (N, param_len) parameters
        v_bus_batch: (N, 2) voltages
        mask: (N,) active flags

    Returns:
        i_real: (N,) real current injections
        i_imag: (N,) imaginary current injections
    """
    # Map subkind IDs to branch indices for switch
    # Subkinds: 0, 10, 11, 30, 31, 32, 40, 41, -1 (inactive)
    # Branch indices: 0, 1, 2, 3, 4, 5, 6, 7, 8 (zero output)

    def subkind_to_branch(sk):
        """Map subkind ID to switch branch index."""
        return jax.lax.switch(
            jnp.int32(sk),
            [
                lambda: 0,   # 0: static load
                lambda: 8,   # 1: (unused)
                lambda: 8,   # 2: (unused)
                lambda: 8,   # 3: (unused)
                lambda: 8,   # 4: (unused)
                lambda: 8,   # 5: (unused)
                lambda: 8,   # 6: (unused)
                lambda: 8,   # 7: (unused)
                lambda: 8,   # 8: (unused)
                lambda: 8,   # 9: (unused)
                lambda: 1,   # 10: sync classic
                lambda: 2,   # 11: sync transient
            ] + [lambda: 8] * 18 + [  # 12-29: unused
                lambda: 3,   # 30: GFL LCL
                lambda: 4,   # 31: GFL EMT
                lambda: 5,   # 32: GFL averaged
            ] + [lambda: 8] * 7 + [   # 33-39: unused
                lambda: 6,   # 40: motor
                lambda: 7,   # 41: dynamic load
            ]
        )

    def _current_zero(state, param, v):
        """Zero current for inactive/unknown components."""
        return jnp.array(0.0), jnp.array(0.0)

    # Branch functions for switch
    branch_fns = [
        _current_static_load,     # 0
        _current_sync_classic,    # 1
        _current_sync_transient,  # 2
        _current_inverter_gfl,    # 3: GFL LCL
        _current_inverter_gfl,    # 4: GFL EMT (same as LCL)
        _current_inverter_avg,    # 5
        _current_motor,           # 6
        _current_dynamic_load,    # 7
        _current_zero,            # 8: zero output
    ]

    def compute_one(subkind, state, param, v, active):
        """Compute current for one component using switch."""
        # Clamp subkind to valid range
        branch_idx = jnp.where(
            subkind == 0, 0,
            jnp.where(subkind == 10, 1,
            jnp.where(subkind == 11, 2,
            jnp.where(subkind == 30, 3,
            jnp.where(subkind == 31, 4,
            jnp.where(subkind == 32, 5,
            jnp.where(subkind == 40, 6,
            jnp.where(subkind == 41, 7,
            8))))))))  # Default to zero

        i_r, i_i = jax.lax.switch(
            branch_idx,
            branch_fns,
            state, param, v
        )

        # Zero out if inactive
        return jnp.where(active, i_r, 0.0), jnp.where(active, i_i, 0.0)

    # Vectorize over all components
    i_real, i_imag = jax.vmap(compute_one)(
        subkind_ids, state_batch, param_batch, v_bus_batch, mask
    )

    return i_real, i_imag


def _dynamics_static(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Static component dynamics (always zero)."""
    return jnp.zeros_like(y)


def _dynamics_sync_transient(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Synchronous transient generator dynamics (subkind=11).

    Param layout: [X_d, X_q, X_d_dash, X_q_dash, Rs, H, D,
                    T_d0_dash, T_q0_dash, K_A, T_A, V_ref,
                    T_gov, R_gov, P_m_ref, K_pss, T_w, omega_B]
    """
    return _eq_transient_dyn(
        y, v_bus[0], v_bus[1],
        param_vec[0], param_vec[1], param_vec[2], param_vec[3], param_vec[4],
        param_vec[5], param_vec[6], param_vec[17],
        param_vec[7], param_vec[8],
        param_vec[9], param_vec[10], param_vec[11],
        param_vec[12], param_vec[13], param_vec[14],
        param_vec[15], param_vec[16],
    )


def _dynamics_sync_classic(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Classic synchronous generator dynamics (subkind=10).

    Param layout: [X_d_dash, X_q_dash, Xq, Rs, D, H, omega_B]
    """
    return _eq_classic_dyn(
        y, v_bus[0], v_bus[1],
        param_vec[0], param_vec[1], param_vec[3],
        param_vec[5], param_vec[4], param_vec[6],
    )


def _dynamics_motor(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Induction motor dynamics (subkind=40). Delegates to equations.py."""
    return _motor_dyn_vec(t, y, param_vec, v_bus)


def _dynamics_dynamic_load(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Dynamic load (exponential recovery) dynamics (subkind=41). Delegates to equations.py."""
    return _dload_dyn_vec(t, y, param_vec, v_bus)


def _dynamics_inverter_gfl(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """GFL inverter with LCL filter dynamics (subkind=30). Delegates to equations.py."""
    return _gfl_dyn_vec(t, y, param_vec, v_bus)


def _dynamics_inverter_emt(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """GFL inverter EMT dynamics (subkind=31). Delegates to equations.py."""
    return _emt_dyn_vec(t, y, param_vec, v_bus)


def _dynamics_inverter_avg(t: Array, y: Array, param_vec: Array, v_bus: Array) -> Array:
    """Averaged GFL inverter dynamics (subkind=32). Delegates to equations.py."""
    return _avg_dyn_vec(t, y, param_vec, v_bus)


# Map subkind IDs to branch indices for lax.switch
# Subkind IDs: 0-3=static, 10=sync_cl, 11=sync_tr, 30=inv, 31=inv_emt, 32=inv_avg, 40=motor, 41=dyn
_SUBKIND_TO_BRANCH = {
    0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 20: 0,  # Static types -> branch 0
    10: 1,   # SYNCHRONOUS_CLASSIC
    11: 2,   # SYNCHRONOUS_TRANSIENT
    30: 3,   # INVERTER_GFL_LCL
    31: 4,   # INVERTER_GFL_LCL_EMT
    32: 5,   # INVERTER_GFL_AVERAGED
    40: 6,   # INDUCTION_MOTOR
    41: 7,   # DYNAMIC_LOAD
}


# ============================================================================
# OPTIMIZATION: Batched dynamics functions for grouped-by-subkind processing
# These are vmapped versions that operate on batches of same-type components
# ============================================================================

def _batched_dynamics_sync_transient(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched synchronous transient dynamics using matrix operations.

    Uses the _mat variant which operates on all N generators at once
    with native vectorized math instead of vmap over scalar functions.
    """
    return _eq_transient_dyn_mat(
        y_batch, v_bus_batch[:, 0], v_bus_batch[:, 1],
        param_batch[:, 0], param_batch[:, 1], param_batch[:, 2], param_batch[:, 3], param_batch[:, 4],
        param_batch[:, 5], param_batch[:, 6], param_batch[:, 17],
        param_batch[:, 7], param_batch[:, 8],
        param_batch[:, 9], param_batch[:, 10], param_batch[:, 11],
        param_batch[:, 12], param_batch[:, 13], param_batch[:, 14],
        param_batch[:, 15], param_batch[:, 16],
    )


def _batched_dynamics_sync_classic(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched classic generator dynamics using matrix operations."""
    return _eq_classic_dyn_mat(
        y_batch, v_bus_batch[:, 0], v_bus_batch[:, 1],
        param_batch[:, 0], param_batch[:, 1], param_batch[:, 3],
        param_batch[:, 5], param_batch[:, 4], param_batch[:, 6],
    )


def _batched_dynamics_inverter_gfl(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched GFL inverter dynamics."""
    return jax.vmap(lambda y, p, v: _dynamics_inverter_gfl(t, y, p, v))(y_batch, param_batch, v_bus_batch)


def _batched_dynamics_inverter_emt(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched EMT inverter dynamics."""
    return jax.vmap(lambda y, p, v: _dynamics_inverter_emt(t, y, p, v))(y_batch, param_batch, v_bus_batch)


def _batched_dynamics_inverter_avg(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched averaged inverter dynamics."""
    return jax.vmap(lambda y, p, v: _dynamics_inverter_avg(t, y, p, v))(y_batch, param_batch, v_bus_batch)


def _batched_dynamics_motor(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched motor dynamics."""
    return jax.vmap(lambda y, p, v: _dynamics_motor(t, y, p, v))(y_batch, param_batch, v_bus_batch)


def _batched_dynamics_dynamic_load(t: Array, y_batch: Array, param_batch: Array, v_bus_batch: Array) -> Array:
    """Batched dynamic load dynamics."""
    return jax.vmap(lambda y, p, v: _dynamics_dynamic_load(t, y, p, v))(y_batch, param_batch, v_bus_batch)


def precompute_dynamics_masks(subkind_ids: Array) -> dict[str, Array]:
    """Precompute all masks for dynamics computation.

    Call once before simulation to avoid recomputing masks at every step.

    Args:
        subkind_ids: (N,) component subkind IDs

    Returns:
        Dictionary with precomputed masks (N, 1) for broadcasting
    """
    return {
        'sync_trans': (subkind_ids == 11)[:, None],
        'sync_classic': (subkind_ids == 10)[:, None],
        'inv_gfl': (subkind_ids == 30)[:, None],
        'inv_emt': (subkind_ids == 31)[:, None],
        'inv_avg': (subkind_ids == 32)[:, None],
        'motor': (subkind_ids == 40)[:, None],
        'dyn_load': (subkind_ids == 41)[:, None],
    }


def precompute_currents_masks(subkind_ids: Array) -> dict[str, Array]:
    """Precompute all masks for currents computation.

    Call once before simulation to avoid recomputing masks at every step.

    Args:
        subkind_ids: (N,) component subkind IDs

    Returns:
        Dictionary with precomputed masks (N,) for element-wise multiplication
    """
    return {
        'static': (subkind_ids == 0),
        'sync_classic': (subkind_ids == 10),
        'sync_trans': (subkind_ids == 11),
        'inv_gfl': (subkind_ids == 30) | (subkind_ids == 31),
        'inv_avg': (subkind_ids == 32),
        'motor': (subkind_ids == 40),
        'dyn_load': (subkind_ids == 41),
    }



def _dynamics_grouped_by_subkind(
    subkind_ids: Array,
    t: Array,
    y_batch: Array,
    param_batch: Array,
    v_bus_batch: Array,
    precomputed_masks: dict[str, Array] | None = None,
    present_subkinds: frozenset | None = None,
) -> Array:
    """Compute dynamics using bulk matrix operations with boolean masking.

    Computes ALL dynamics types simultaneously for all components and uses
    precomputed boolean masks to select the correct output per component.
    This is faster than vmap(lax.switch) because XLA evaluates all switch
    branches under vmap anyway, and the mask approach uses batched operations
    that vectorize better on both CPU and GPU.

    When ``present_subkinds`` is provided, dynamics for absent component types
    are skipped entirely at trace time (no vmap compilation), which can
    significantly reduce both compile and execution time.
    """
    if precomputed_masks is not None:
        masks = precomputed_masks
    else:
        masks = precompute_dynamics_masks(subkind_ids)

    _zero = jnp.zeros_like(y_batch)

    # Map subkind IDs to (mask_key, dynamics_fn)
    _dispatch = [
        (11, 'sync_trans', _batched_dynamics_sync_transient),
        (10, 'sync_classic', _batched_dynamics_sync_classic),
        (30, 'inv_gfl', _batched_dynamics_inverter_gfl),
        (31, 'inv_emt', _batched_dynamics_inverter_emt),
        (32, 'inv_avg', _batched_dynamics_inverter_avg),
        (40, 'motor', _batched_dynamics_motor),
        (41, 'dyn_load', _batched_dynamics_dynamic_load),
    ]

    result = _zero
    for sid, key, fn in _dispatch:
        if present_subkinds is not None and sid not in present_subkinds:
            continue  # Skip absent types at trace time
        # Use per-component mask to substitute safe parameters for non-matching
        # buses BEFORE calling the dynamics function.  This prevents division-by-
        # zero in dynamics denominators (e.g. inertia constant H = 0 for load
        # buses) which would produce Inf/NaN in the forward pass.  Wrapping the
        # result in nan_to_num afterward would zero the value but would still
        # cause ``0 * Inf = NaN`` in the backward pass, breaking jax.grad.
        # By substituting params=1 for non-matching buses, dynamics are always
        # computed with valid parameters; the mask zeros the contribution below.
        bus_mask = masks[key]  # (n_buses,) or (n_buses, 1) boolean
        # Reshape for broadcasting against param_batch (n_buses, n_params)
        bus_mask_2d = bus_mask if bus_mask.ndim == 2 else bus_mask[:, None]
        safe_params = jnp.where(bus_mask_2d, param_batch, jnp.ones_like(param_batch))
        dy = fn(t, y_batch, safe_params, v_bus_batch)
        result = result + masks[key] * dy
    return result


def _batched_sdirk2_step(dyn_fn, y_batch, t, step_h, newton_iters=6):
    """L-stable SDIRK2 (TR-BDF2 variant) step for all components.

    This 2-stage diagonally-implicit Runge-Kutta method is:
    - L-stable: unconditionally damps stiff modes
    - 2nd order accurate
    - Only 2 implicit solves per step (vs 4 f-evals for RK4)

    The scheme uses gamma = 1 - sqrt(2)/2 ≈ 0.2929 (optimal for L-stability).
    Each implicit stage is solved via fixed-point iteration (no Jacobian needed),
    which is GPU-friendly (fixed iteration count, no branching).

    Note: 6 fixed-point iterations (default) ensures convergence for moderately
    stiff systems.  For very stiff problems, use more subcycles instead.
    """
    gamma = 0.29289321881345254  # 1 - sqrt(2)/2
    delta = 1.0 - 2.0 * gamma  # ≈ 0.4142

    # Stage 1: y1 = y + h*gamma*f(t + gamma*h, y1)
    # Fixed-point iteration: y1^{k+1} = y + h*gamma*f(t + gamma*h, y1^k)
    t1 = t + gamma * step_h
    y1 = y_batch  # Initial guess
    def fp_stage1(y_iter, _):
        f1 = dyn_fn(t1, y_iter)
        return y_batch + step_h * gamma * f1, None
    y1, _ = jax.lax.scan(fp_stage1, y1, None, length=newton_iters)

    # Stage 2: y2 = y + h*delta*f(t1, y1) + h*gamma*f(t + h, y2)
    f1_final = dyn_fn(t1, y1)
    y_base2 = y_batch + step_h * delta * f1_final
    t2 = t + step_h
    y2 = y1  # Initial guess
    def fp_stage2(y_iter, _):
        f2 = dyn_fn(t2, y_iter)
        return y_base2 + step_h * gamma * f2, None
    y2, _ = jax.lax.scan(fp_stage2, y2, None, length=newton_iters)

    return y2


def _batched_sdirk3_step(dyn_fn, y_batch, t, step_h, newton_iters=6):
    """L-stable SDIRK3: 3-stage, 3rd-order, L-stable DIRK method.

    Uses the Norsett (1974) / Alexander (1977) scheme with gamma chosen
    as the root of x^3 - 3x^2 + 3/2 x - 1/6 = 0 that gives L-stability:
    gamma ≈ 0.4358665215.

    Butcher tableau::

        gamma     | gamma
        tau2      | tau2-gamma   gamma
        1         | b1           b2      gamma
        -----------------------------------------
                  | b1           b2      gamma

    where tau2 = (1+gamma)/2, and b1, b2 are determined by order conditions.

    This is the same gamma as Kennedy-Carpenter ARK3, giving 3rd-order
    accuracy with L-stability — matching IMEX_ARK3 accuracy but fully implicit.
    """
    # gamma = root of x^3 - 3x^2 + 3/2 x - 1/6 = 0 giving L-stability
    gamma = 0.4358665215084590     # ≈ 1767732205903/4055673282236
    tau2 = (1.0 + gamma) / 2.0     # ≈ 0.7179332607542295

    # Order conditions for 3-stage SDIRK3:
    #   b1 + b2 + gamma = 1                        (order 1)
    #   b1*c1 + b2*c2 + gamma*1 = 1/2              (order 2)
    #   b1*c1^2 + b2*c2^2 + gamma = 1/3            (order 3)
    # where c1 = gamma, c2 = tau2
    # Solving:
    a21 = tau2 - gamma
    # b1, b2 from the 2x2 system:
    #   b1 + b2 = 1 - gamma
    #   b1*gamma + b2*tau2 = 1/2 - gamma
    b2 = (0.5 - gamma - (1.0 - gamma) * gamma) / (tau2 - gamma)
    b1 = 1.0 - gamma - b2
    # a31, a32 from stage 3 having c3 = 1:
    #   a31 + a32 + gamma = 1
    a31 = b1  # SDIRK: weights = last row (stiffly accurate)
    a32 = b2

    # Stage 1: y1 = y + h*gamma*f(t + gamma*h, y1)
    t1 = t + gamma * step_h
    y1 = y_batch
    def fp_s1(y_iter, _):
        f1 = dyn_fn(t1, y_iter)
        return y_batch + step_h * gamma * f1, None
    y1, _ = jax.lax.scan(fp_s1, y1, None, length=newton_iters)

    # Stage 2: y2 = y + h*(a21*f1 + gamma*f2)
    f1 = dyn_fn(t1, y1)
    y_base2 = y_batch + step_h * a21 * f1
    t2 = t + tau2 * step_h
    y2 = y1
    def fp_s2(y_iter, _):
        f2 = dyn_fn(t2, y_iter)
        return y_base2 + step_h * gamma * f2, None
    y2, _ = jax.lax.scan(fp_s2, y2, None, length=newton_iters)

    # Stage 3: y3 = y + h*(a31*f1 + a32*f2 + gamma*f3)
    f2 = dyn_fn(t2, y2)
    y_base3 = y_batch + step_h * (a31 * f1 + a32 * f2)
    t3 = t + step_h
    y3 = y2
    def fp_s3(y_iter, _):
        f3 = dyn_fn(t3, y_iter)
        return y_base3 + step_h * gamma * f3, None
    y3, _ = jax.lax.scan(fp_s3, y3, None, length=newton_iters)

    return y3


def _batched_imex_step_from_scheme(
    scheme: IMEXScheme,
    dyn_fn,
    stiff_mask: Array,
    y_batch: Array,
    t: float,
    step_h: float,
    newton_iters: int = 4,
) -> Array:
    """Batched IMEX Runge-Kutta step for all components.

    Splits the dynamics into explicit (non-stiff) and implicit (stiff) parts
    using a boolean state mask.  The implicit stages are solved via fixed-point
    iteration (GPU-friendly, no branching).

    Args:
        scheme: IMEX tableau (from _IMEX_SCHEMES)
        dyn_fn: batched dynamics (t, y_batch) -> dy_batch
        stiff_mask: (state_len,) boolean mask – True for stiff states
        y_batch: (N, state_len) current states
        t: current time
        step_h: step size
        newton_iters: fixed-point iterations per implicit stage
    """
    dtype = y_batch.dtype
    a_exp = jnp.asarray(scheme.a_exp, dtype=dtype)
    b_exp = jnp.asarray(scheme.b_exp, dtype=dtype)
    c_exp = jnp.asarray(scheme.c_exp, dtype=dtype)
    a_imp = jnp.asarray(scheme.a_imp, dtype=dtype)
    b_imp = jnp.asarray(scheme.b_imp, dtype=dtype)
    gamma = jnp.asarray(scheme.gamma, dtype=dtype)

    nonstiff_mask = ~stiff_mask  # (state_len,)

    def f_exp(t_, y_):
        dy = dyn_fn(t_, y_)
        return jnp.where(nonstiff_mask[None, :], dy, 0.0)

    def f_imp(t_, y_):
        dy = dyn_fn(t_, y_)
        return jnp.where(stiff_mask[None, :], dy, 0.0)

    stages = b_exp.shape[0]
    N, state_len = y_batch.shape
    ks_exp = jnp.zeros((stages, N, state_len), dtype=dtype)
    ks_imp = jnp.zeros((stages, N, state_len), dtype=dtype)

    def stage_solve(carry, stage_idx):
        ks_e, ks_i = carry
        t_stage = t + c_exp[stage_idx] * step_h

        # Explicit contribution
        # a_exp[stage_idx] is (stages,) — broadcast: (stages,1,1) * (stages,N,sl)
        y_stage_exp = y_batch + step_h * jnp.sum(
            a_exp[stage_idx, :, None, None] * ks_e, axis=0
        )
        # Implicit contribution from previous stages
        y_stage_imp_prev = step_h * jnp.sum(
            a_imp[stage_idx, :, None, None] * ks_i, axis=0
        )
        y_base = y_stage_exp + y_stage_imp_prev

        # Fixed-point solve for implicit part: y = y_base + h*gamma*f_imp(t, y)
        def fp_step(y_iter, _):
            fi = f_imp(t_stage, y_iter)
            return y_base + step_h * gamma * fi, None

        y_stage, _ = jax.lax.scan(fp_step, y_base, None, length=newton_iters)

        k_exp = f_exp(t_stage, y_stage)
        k_imp = f_imp(t_stage, y_stage)
        ks_e = ks_e.at[stage_idx].set(k_exp)
        ks_i = ks_i.at[stage_idx].set(k_imp)
        return (ks_e, ks_i), None

    (ks_exp, ks_imp), _ = jax.lax.scan(
        stage_solve, (ks_exp, ks_imp), jnp.arange(stages)
    )

    y_next = y_batch + step_h * (
        jnp.sum(b_exp[:, None, None] * ks_exp, axis=0)
        + jnp.sum(b_imp[:, None, None] * ks_imp, axis=0)
    )
    return y_next


# Default stiff state indices for different component types (used for IMEX)
# For transient generators: E_d(2), E_q(3), E_fd(4) are fast electrical states
_TRANSIENT_STIFF_INDICES = (2, 3, 4)
# For classic generators: no stiff states (only 5 slow states)
_CLASSIC_STIFF_INDICES = ()
# For GFL inverters: all current/voltage states are fast
_INVERTER_GFL_STIFF_INDICES = (0, 1, 2, 3, 4, 5)


def _build_stiff_mask(state_len: int, stiff_indices: tuple = _TRANSIENT_STIFF_INDICES) -> Array:
    """Build boolean mask for stiff states."""
    mask = jnp.zeros(state_len, dtype=jnp.bool_)
    for idx in stiff_indices:
        if idx < state_len:
            mask = mask.at[idx].set(True)
    return mask


def vectorized_integrate_components(
    subkind_ids: Array,
    param_vecs: Array,
    y0_batch: Array,
    v_bus_batch: Array,
    dt: float,
    pps: int,
    start_time: float = 0.0,
    subcycles_batch: Array | None = None,
    integrator: str = "rk4",
    present_subkinds: frozenset | None = None,
    stiff_indices: tuple = _TRANSIENT_STIFF_INDICES,
) -> tuple[Array, Array, Array]:
    """Vectorized integration using batched matrix-based dynamics.

    All dynamics types computed simultaneously using boolean masks for GPU efficiency.
    Outputs trajectory at `pps` evenly spaced time points for plotting.

    Args:
        subkind_ids: (n_components,) component subkind IDs
        param_vecs: (n_components, max_param_len) parameter vectors
        y0_batch: (n_components, state_len) initial states
        v_bus_batch: (n_components, 2) bus voltages [V, theta]
        dt: Total integration time
        pps: Points per step (number of output trajectory points)
        start_time: Start time for trajectory
        subcycles_batch: (n_components,) subcycles per component, or None for 1
        integrator: ``"rk4"`` (default, 4th-order explicit) or ``"sdirk2"``
            (L-stable 2nd-order implicit, fewer subcycles needed for stiff systems)

    Returns:
        y_trajs: (n_components, pps, state_len) trajectories
        y_finals: (n_components, state_len) final states
        ts: (pps,) time points
    """
    # Use pps-1 intervals to get exactly pps output points (including start and end)
    n_intervals = max(pps - 1, 1)
    h_base = dt / n_intervals

    # Default subcycles to 1 if not provided
    if subcycles_batch is None:
        subcycles_batch = jnp.ones(subkind_ids.shape[0], dtype=jnp.int32)

    # OPTIMIZATION: Cap max_subcycles based on known max from numpy-level data.
    # subcycles_batch may be traced (inside JIT), so fall back to 32 if so.
    try:
        _sc_np = np.asarray(subcycles_batch)
        max_subcycles = max(int(_sc_np.max()), 1)
        # Round up to next power of 2 for XLA unrolling efficiency
        import math as _math
        max_subcycles = 1 << _math.ceil(_math.log2(max_subcycles)) if max_subcycles > 1 else 1
    except Exception:
        max_subcycles = 32  # Fallback during tracing

    # Use max subcycles for all components (conservative but GPU-friendly)
    uniform_subcycles = jnp.max(subcycles_batch)
    sub_h = h_base / uniform_subcycles

    # Precompute masks once (avoids recomputing in each dynamics call)
    _precomputed_masks = precompute_dynamics_masks(subkind_ids)

    def _dyn_fn(t, y):
        return _dynamics_grouped_by_subkind(subkind_ids, t, y, param_vecs, v_bus_batch,
                                            precomputed_masks=_precomputed_masks,
                                            present_subkinds=present_subkinds)

    def batched_rk4_step(y_batch, t, step_h):
        """Batched RK4 step for all components using matrix-based dynamics."""
        k1 = _dyn_fn(t, y_batch)
        k2 = _dyn_fn(t + step_h/2, y_batch + step_h*k1/2)
        k3 = _dyn_fn(t + step_h/2, y_batch + step_h*k2/2)
        k4 = _dyn_fn(t + step_h, y_batch + step_h*k3)
        return y_batch + step_h * (k1 + 2*k2 + 2*k3 + k4) / 6

    use_sdirk2 = integrator == "sdirk2"
    use_sdirk3 = integrator == "sdirk3"
    _imex_scheme = _IMEX_SCHEMES.get(integrator)
    use_imex = _imex_scheme is not None

    # Build stiff mask for IMEX (only needed if using IMEX)
    if use_imex:
        state_len = y0_batch.shape[1]
        _stiff_mask = _build_stiff_mask(state_len, stiff_indices)

    def outer_step_fn(carry, _):
        """One output interval with subcycles inner steps."""
        y_batch, t = carry

        def inner_step_fn(inner_carry, sub_idx):
            """One subcycle step for all components."""
            y_sub, t_sub = inner_carry
            # Only step if sub_idx < uniform_subcycles
            should_step = sub_idx < uniform_subcycles
            if use_imex:
                y_stepped = _batched_imex_step_from_scheme(
                    _imex_scheme, _dyn_fn, _stiff_mask, y_sub, t_sub, sub_h)
            elif use_sdirk3:
                y_stepped = _batched_sdirk3_step(_dyn_fn, y_sub, t_sub, sub_h)
            elif use_sdirk2:
                y_stepped = _batched_sdirk2_step(_dyn_fn, y_sub, t_sub, sub_h)
            else:
                y_stepped = batched_rk4_step(y_sub, t_sub, sub_h)
            y_next = jnp.where(should_step, y_stepped, y_sub)
            t_next = jnp.where(should_step, t_sub + sub_h, t_sub)
            return (y_next, t_next), None

        # Run max_subcycles steps but only the first `uniform_subcycles` actually update
        (y_new, t_new), _ = jax.lax.scan(
            inner_step_fn, (y_batch, t), jnp.arange(max_subcycles)
        )
        return (y_new, t_new), y_new

    # Scan produces n_intervals outputs
    (y_final, _), ys_after_start = jax.lax.scan(
        outer_step_fn, (y0_batch, start_time), None, length=n_intervals
    )

    # ys_after_start: (n_intervals, N, state_len)
    # Prepend initial state and transpose to (N, pps, state_len)
    y_trajs = jnp.concatenate([y0_batch[None, :, :], ys_after_start], axis=0)
    y_trajs = jnp.transpose(y_trajs, (1, 0, 2))  # (N, pps, state_len)

    # Time points
    ts = jnp.linspace(start_time, start_time + dt, pps)

    return y_trajs, y_final, ts


def vectorized_integrate_components_with_voltage_interp(
    subkind_ids: Array,
    param_vecs: Array,
    y0_batch: Array,
    v_traj_batch: Array,
    dt: float,
    pps: int,
    start_time: float = 0.0,
    subcycles_batch: Array | None = None,
    integrator: str = "rk4",
    present_subkinds: frozenset | None = None,
    stiff_indices: tuple = _TRANSIENT_STIFF_INDICES,
) -> tuple[Array, Array, Array]:
    """Vectorized integration with time-varying voltage via linear interpolation.

    Uses batched matrix-based dynamics computation (no per-component branching).
    Interpolates voltage at each evaluation time for all components.

    Args:
        subkind_ids: (n_components,) component subkind IDs
        param_vecs: (n_components, max_param_len) parameter vectors
        y0_batch: (n_components, state_len) initial states
        v_traj_batch: (n_components, pps, 2) voltage trajectories [V, theta] at each time point
        dt: Total integration time
        pps: Points per step (number of output trajectory points)
        start_time: Start time for trajectory
        subcycles_batch: (n_components,) subcycles per component, or None for 1
        integrator: ``"rk4"`` (default) or ``"sdirk2"`` (L-stable implicit)

    Returns:
        y_trajs: (n_components, pps, state_len) trajectories
        y_finals: (n_components, state_len) final states
        ts: (pps,) time points
    """
    # Use pps-1 intervals to get exactly pps output points (including start and end)
    n_intervals = max(pps - 1, 1)
    h_base = dt / n_intervals

    # Default subcycles to 1 if not provided
    if subcycles_batch is None:
        subcycles_batch = jnp.ones(subkind_ids.shape[0], dtype=jnp.int32)

    # OPTIMIZATION: Cap max_subcycles based on known max from numpy-level data.
    try:
        _sc_np = np.asarray(subcycles_batch)
        max_subcycles = max(int(_sc_np.max()), 1)
        import math as _math
        max_subcycles = 1 << _math.ceil(_math.log2(max_subcycles)) if max_subcycles > 1 else 1
    except Exception:
        max_subcycles = 32  # Fallback during tracing

    # Use max subcycles for all components (conservative but GPU-friendly)
    uniform_subcycles = jnp.max(subcycles_batch)
    sub_h = h_base / uniform_subcycles

    def batched_interp_voltage(t, v_traj_batch):
        """Batched voltage interpolation for all components at time t.

        Args:
            t: Current time (scalar)
            v_traj_batch: (N, pps, 2) voltage trajectories

        Returns:
            v_batch: (N, 2) interpolated voltages
        """
        # Clamp t to valid range
        t_clamped = jnp.clip(t, start_time, start_time + dt)
        # Find fractional index
        frac_idx = (t_clamped - start_time) / dt * (pps - 1)
        idx_low = jnp.floor(frac_idx).astype(jnp.int32)
        idx_high = jnp.minimum(idx_low + 1, pps - 1)
        # Interpolation weight
        alpha = frac_idx - idx_low
        # Batched interpolation: v_traj_batch is (N, pps, 2)
        v_low = v_traj_batch[:, idx_low, :]  # (N, 2)
        v_high = v_traj_batch[:, idx_high, :]  # (N, 2)
        return v_low + alpha * (v_high - v_low)

    _precomputed_masks_interp = precompute_dynamics_masks(subkind_ids)

    def _dyn_fn_interp(t, y, v):
        return _dynamics_grouped_by_subkind(subkind_ids, t, y, param_vecs, v,
                                            precomputed_masks=_precomputed_masks_interp,
                                            present_subkinds=present_subkinds)

    def batched_rk4_step_with_interp(y_batch, t, step_h):
        """Batched RK4 step with time-varying voltage interpolation."""
        # Interpolate voltages at RK4 evaluation points
        v_start = batched_interp_voltage(t, v_traj_batch)
        v_mid = batched_interp_voltage(t + step_h/2, v_traj_batch)
        v_end = batched_interp_voltage(t + step_h, v_traj_batch)

        k1 = _dyn_fn_interp(t, y_batch, v_start)
        k2 = _dyn_fn_interp(t + step_h/2, y_batch + step_h*k1/2, v_mid)
        k3 = _dyn_fn_interp(t + step_h/2, y_batch + step_h*k2/2, v_mid)
        k4 = _dyn_fn_interp(t + step_h, y_batch + step_h*k3, v_end)
        return y_batch + step_h * (k1 + 2*k2 + 2*k3 + k4) / 6

    def batched_sdirk2_step_with_interp(y_batch, t, step_h):
        """Batched SDIRK2 step with time-varying voltage interpolation."""
        gamma = 0.29289321881345254  # 1 - sqrt(2)/2
        delta_coeff = 1.0 - 2.0 * gamma

        t1 = t + gamma * step_h
        v1 = batched_interp_voltage(t1, v_traj_batch)
        y1 = y_batch
        def fp1(y_iter, _):
            f1 = _dyn_fn_interp(t1, y_iter, v1)
            return y_batch + step_h * gamma * f1, None
        y1, _ = jax.lax.scan(fp1, y1, None, length=3)

        f1_final = _dyn_fn_interp(t1, y1, v1)
        y_base2 = y_batch + step_h * delta_coeff * f1_final
        t2 = t + step_h
        v2 = batched_interp_voltage(t2, v_traj_batch)
        y2 = y1
        def fp2(y_iter, _):
            f2 = _dyn_fn_interp(t2, y_iter, v2)
            return y_base2 + step_h * gamma * f2, None
        y2, _ = jax.lax.scan(fp2, y2, None, length=6)
        return y2

    def batched_sdirk3_step_with_interp(y_batch, t, step_h):
        """Batched SDIRK3 step with voltage interpolation."""
        _gamma = 0.4358665215084590
        _tau2 = (1.0 + _gamma) / 2.0
        _a21 = _tau2 - _gamma
        _b2 = (0.5 - _gamma - (1.0 - _gamma) * _gamma) / (_tau2 - _gamma)
        _b1 = 1.0 - _gamma - _b2
        _a31, _a32 = _b1, _b2

        t1 = t + _gamma * step_h
        v1 = batched_interp_voltage(t1, v_traj_batch)
        y1 = y_batch
        def fp_s1(y_iter, _):
            f1 = _dyn_fn_interp(t1, y_iter, v1)
            return y_batch + step_h * _gamma * f1, None
        y1, _ = jax.lax.scan(fp_s1, y1, None, length=6)

        f1 = _dyn_fn_interp(t1, y1, v1)
        y_base2 = y_batch + step_h * _a21 * f1
        t2 = t + _tau2 * step_h
        v2 = batched_interp_voltage(t2, v_traj_batch)
        y2 = y1
        def fp_s2(y_iter, _):
            f2 = _dyn_fn_interp(t2, y_iter, v2)
            return y_base2 + step_h * _gamma * f2, None
        y2, _ = jax.lax.scan(fp_s2, y2, None, length=6)

        f2 = _dyn_fn_interp(t2, y2, v2)
        y_base3 = y_batch + step_h * (_a31 * f1 + _a32 * f2)
        t3 = t + step_h
        v3 = batched_interp_voltage(t3, v_traj_batch)
        y3 = y2
        def fp_s3(y_iter, _):
            f3 = _dyn_fn_interp(t3, y_iter, v3)
            return y_base3 + step_h * _gamma * f3, None
        y3, _ = jax.lax.scan(fp_s3, y3, None, length=6)
        return y3

    use_sdirk2 = integrator == "sdirk2"
    use_sdirk3 = integrator == "sdirk3"
    _imex_scheme_interp = _IMEX_SCHEMES.get(integrator)
    use_imex = _imex_scheme_interp is not None

    if use_imex:
        state_len = y0_batch.shape[1]
        _stiff_mask_interp = _build_stiff_mask(state_len, stiff_indices)
        nonstiff_mask_interp = ~_stiff_mask_interp

    def batched_imex_step_with_interp(y_batch, t, step_h):
        """Batched IMEX step with time-varying voltage interpolation."""
        scheme = _imex_scheme_interp
        dtype = y_batch.dtype
        a_exp = jnp.asarray(scheme.a_exp, dtype=dtype)
        b_exp = jnp.asarray(scheme.b_exp, dtype=dtype)
        c_exp = jnp.asarray(scheme.c_exp, dtype=dtype)
        a_imp = jnp.asarray(scheme.a_imp, dtype=dtype)
        b_imp = jnp.asarray(scheme.b_imp, dtype=dtype)
        gamma_imex = jnp.asarray(scheme.gamma, dtype=dtype)

        stages = b_exp.shape[0]
        N, sl = y_batch.shape
        ks_exp = jnp.zeros((stages, N, sl), dtype=dtype)
        ks_imp = jnp.zeros((stages, N, sl), dtype=dtype)

        def stage_solve(carry, stage_idx):
            ks_e, ks_i = carry
            t_stage = t + c_exp[stage_idx] * step_h
            v_stage = batched_interp_voltage(t_stage, v_traj_batch)

            y_stage_exp = y_batch + step_h * jnp.sum(
                a_exp[stage_idx, :, None, None] * ks_e, axis=0)
            y_stage_imp_prev = step_h * jnp.sum(
                a_imp[stage_idx, :, None, None] * ks_i, axis=0)
            y_base = y_stage_exp + y_stage_imp_prev

            def fp_step(y_iter, _):
                dy = _dyn_fn_interp(t_stage, y_iter, v_stage)
                fi = jnp.where(_stiff_mask_interp[None, :], dy, 0.0)
                return y_base + step_h * gamma_imex * fi, None

            y_stage, _ = jax.lax.scan(fp_step, y_base, None, length=4)

            dy_full = _dyn_fn_interp(t_stage, y_stage, v_stage)
            k_exp = jnp.where(nonstiff_mask_interp[None, :], dy_full, 0.0)
            k_imp = jnp.where(_stiff_mask_interp[None, :], dy_full, 0.0)
            ks_e = ks_e.at[stage_idx].set(k_exp)
            ks_i = ks_i.at[stage_idx].set(k_imp)
            return (ks_e, ks_i), None

        (ks_exp, ks_imp), _ = jax.lax.scan(
            stage_solve, (ks_exp, ks_imp), jnp.arange(stages))

        return y_batch + step_h * (
            jnp.sum(b_exp[:, None, None] * ks_exp, axis=0)
            + jnp.sum(b_imp[:, None, None] * ks_imp, axis=0))

    def outer_step_fn(carry, _):
        """One output interval with subcycles inner steps."""
        y_batch, t = carry

        def inner_step_fn(inner_carry, sub_idx):
            """One subcycle step for all components."""
            y_sub, t_sub = inner_carry
            # Only step if sub_idx < uniform_subcycles
            should_step = sub_idx < uniform_subcycles
            if use_imex:
                y_stepped = batched_imex_step_with_interp(y_sub, t_sub, sub_h)
            elif use_sdirk3:
                y_stepped = batched_sdirk3_step_with_interp(y_sub, t_sub, sub_h)
            elif use_sdirk2:
                y_stepped = batched_sdirk2_step_with_interp(y_sub, t_sub, sub_h)
            else:
                y_stepped = batched_rk4_step_with_interp(y_sub, t_sub, sub_h)
            y_next = jnp.where(should_step, y_stepped, y_sub)
            t_next = jnp.where(should_step, t_sub + sub_h, t_sub)
            return (y_next, t_next), None

        # Run max_subcycles steps but only the first `uniform_subcycles` actually update
        (y_new, t_new), _ = jax.lax.scan(
            inner_step_fn, (y_batch, t), jnp.arange(max_subcycles)
        )
        return (y_new, t_new), y_new

    # Scan produces n_intervals outputs
    (y_final, _), ys_after_start = jax.lax.scan(
        outer_step_fn, (y0_batch, start_time), None, length=n_intervals
    )

    # ys_after_start: (n_intervals, N, state_len)
    # Prepend initial state and transpose to (N, pps, state_len)
    y_trajs = jnp.concatenate([y0_batch[None, :, :], ys_after_start], axis=0)
    y_trajs = jnp.transpose(y_trajs, (1, 0, 2))  # (N, pps, state_len)

    # Time points
    ts = jnp.linspace(start_time, start_time + dt, pps)

    return y_trajs, y_final, ts


def vectorized_integrate_simultaneous(
    subkind_ids: Array,
    param_vecs: Array,
    y0_batch: Array,
    v_bus_batch: Array,
    dt: float,
    pps: int,
    start_time: float = 0.0,
    subcycles_batch: Array | None = None,
    integrator: str = "rk4",
    *,
    G: Array | None = None,
    B: Array | None = None,
    bus_indices: Array | None = None,
    current_fn: object = None,
    voltage_newton_iters: int = 2,
) -> tuple[Array, Array, Array]:
    """Vectorized integration with *embedded* voltage correction at each step.

    Instead of the traditional split approach (integrate → solve voltage →
    re-integrate), this function embeds a lightweight Newton voltage
    correction **inside** every RK output interval.  The per-step cost is
    slightly higher than a plain integration, but the macro-step avoids the
    expensive second integration pass entirely.

    Parameters
    ----------
    G, B : Array
        Conductance and susceptance matrices for the embedded voltage solve.
    bus_indices : Array
        Maps each component to its bus index for the voltage aggregation.
    current_fn : callable
        ``(y_batch, param_vecs, subkind_ids) -> (Ir, Ii)`` for KCL residual.
    voltage_newton_iters : int
        Number of Newton iterations for the embedded voltage correction
        (default 2 — enough for most moderate disturbances).

    All other parameters are identical to :func:`vectorized_integrate_components`.
    """
    n_intervals = max(pps - 1, 1)
    h_base = dt / n_intervals

    if subcycles_batch is None:
        subcycles_batch = jnp.ones(subkind_ids.shape[0], dtype=jnp.int32)

    # OPTIMIZATION: Cap max_subcycles based on known max from numpy-level data.
    try:
        _sc_np = np.asarray(subcycles_batch)
        max_subcycles = max(int(_sc_np.max()), 1)
        import math as _math
        max_subcycles = 1 << _math.ceil(_math.log2(max_subcycles)) if max_subcycles > 1 else 1
    except Exception:
        max_subcycles = 32  # Fallback during tracing
    uniform_subcycles = jnp.max(subcycles_batch)
    sub_h = h_base / uniform_subcycles

    # Fallback: if network matrices not provided, behave like regular integration
    embed_voltage = (G is not None and B is not None and
                     bus_indices is not None and current_fn is not None)

    _precomputed_masks_simul = precompute_dynamics_masks(subkind_ids)

    def _dyn_fn(t, y, v):
        return _dynamics_grouped_by_subkind(subkind_ids, t, y, param_vecs, v,
                                            precomputed_masks=_precomputed_masks_simul)

    def _embedded_voltage_correct(y_batch, v_current):
        """Lightweight Newton voltage correction inside the integrator."""
        if not embed_voltage:
            return v_current

        def newton_step(v_iter, _):
            # Compute component current injections at current states
            i_r, i_i = current_fn(y_batch, param_vecs, subkind_ids)
            # Aggregate currents per bus
            n_buses = G.shape[0]
            i_r_bus = jnp.zeros(n_buses, dtype=v_iter.dtype)
            i_i_bus = jnp.zeros(n_buses, dtype=v_iter.dtype)
            i_r_bus = i_r_bus.at[bus_indices].add(i_r)
            i_i_bus = i_i_bus.at[bus_indices].add(i_i)
            # Network currents: I_net = Y * V
            vm = v_iter[:, 0]
            va = v_iter[:, 1]
            vr = vm * jnp.cos(va)
            vi = vm * jnp.sin(va)
            i_net_r = G @ vr - B @ vi
            i_net_i = G @ vi + B @ vr
            # Residual
            res_r = i_r_bus - i_net_r
            res_i = i_i_bus - i_net_i
            # Simple correction (fixed-point style)
            # dV ≈ Y^{-1} * residual (using diagonal approximation for speed)
            diag_G = jnp.diag(G)
            diag_B = jnp.diag(B)
            denom = diag_G**2 + diag_B**2 + 1e-12
            dv_r = (diag_G * res_r + diag_B * res_i) / denom
            dv_i = (diag_G * res_i - diag_B * res_r) / denom
            # Convert back to magnitude/angle
            vr_new = vr + 0.5 * dv_r
            vi_new = vi + 0.5 * dv_i
            vm_new = jnp.sqrt(vr_new**2 + vi_new**2)
            va_new = jnp.arctan2(vi_new, vr_new)
            return jnp.stack([vm_new, va_new], axis=-1), None

        v_corrected, _ = jax.lax.scan(newton_step, v_current, None,
                                       length=voltage_newton_iters)
        return v_corrected

    use_sdirk2 = integrator == "sdirk2"
    use_sdirk3 = integrator == "sdirk3"

    def outer_step_fn(carry, _):
        y_batch, t, v_bus = carry

        def inner_step_fn(inner_carry, sub_idx):
            y_sub, t_sub, v_sub = inner_carry
            should_step = sub_idx < uniform_subcycles

            if use_sdirk3:
                y_stepped = _batched_sdirk3_step(
                    lambda tt, yy: _dyn_fn(tt, yy, v_sub),
                    y_sub, t_sub, sub_h,
                )
            elif use_sdirk2:
                y_stepped = _batched_sdirk2_step(
                    lambda tt, yy: _dyn_fn(tt, yy, v_sub),
                    y_sub, t_sub, sub_h,
                )
            else:
                # RK4 with current voltage
                k1 = _dyn_fn(t_sub, y_sub, v_sub)
                k2 = _dyn_fn(t_sub + sub_h/2, y_sub + sub_h*k1/2, v_sub)
                k3 = _dyn_fn(t_sub + sub_h/2, y_sub + sub_h*k2/2, v_sub)
                k4 = _dyn_fn(t_sub + sub_h, y_sub + sub_h*k3, v_sub)
                y_stepped = y_sub + sub_h * (k1 + 2*k2 + 2*k3 + k4) / 6

            y_next = jnp.where(should_step, y_stepped, y_sub)
            # Embedded voltage correction after each sub-step
            v_next = jnp.where(
                should_step,
                _embedded_voltage_correct(y_next, v_sub),
                v_sub,
            )
            # Update voltage in component states
            t_next = jnp.where(should_step, t_sub + sub_h, t_sub)
            return (y_next, t_next, v_next), None

        (y_new, t_new, v_new), _ = jax.lax.scan(
            inner_step_fn, (y_batch, t, v_bus), jnp.arange(max_subcycles),
        )
        return (y_new, t_new, v_new), y_new

    (y_final, _, v_final), ys_after_start = jax.lax.scan(
        outer_step_fn, (y0_batch, start_time, v_bus_batch), None, length=n_intervals,
    )

    y_trajs = jnp.concatenate([y0_batch[None, :, :], ys_after_start], axis=0)
    y_trajs = jnp.transpose(y_trajs, (1, 0, 2))
    ts = jnp.linspace(start_time, start_time + dt, pps)

    return y_trajs, y_final, ts


# ── Registry of coupling strategies ──────────────────────────────────────────
# Users can register custom strategies by adding to this dict.
# Each strategy is a string key that the Simulator uses to select
# the integration-voltage coupling approach:
#   "multirate"           : integrate → solve V → re-integrate → solve V (most accurate)
#   "predictor_corrector" : integrate once → solve V once (fastest single-pass)
#   "simultaneous"        : embedded voltage correction inside integration (fastest coupled)
COUPLING_STRATEGIES = ("multirate", "predictor_corrector", "simultaneous")


def _estimate_subcycles_from_jacobian_heuristic(
    comp: Component,
    dt_macro: float,
    integrator: str = "rk4",
) -> int:
    """Estimate subcycles for a component using Jacobian eigenvalue analysis.

    Computes a numerical Jacobian of the component dynamics at its initial
    operating point, analyses the eigenvalues, and determines the number of
    subcycles needed for stability and accuracy of the chosen integrator.

    Falls back to parameter-based heuristics if eigenvalue analysis fails.
    """
    from ..numerics.jacobian_analysis import estimate_subcycles_from_eigenvalues

    n_states = getattr(comp, 'n_states', 0)
    if n_states <= 0:
        return 1

    try:
        # Build a dynamics function that works with numpy arrays
        # The component dynamics signature is: dynamics(t, y, voltage_fn)
        # For linearisation we use a constant voltage (no voltage model)
        param_vec = getattr(comp, 'param_vec', None)
        if param_vec is not None:
            # Use param_vec to infer initial state
            y0 = np.zeros(n_states, dtype=np.float64)
            # Set typical operating point based on component kind
            kind = getattr(comp, 'kind', None)
            subkind = getattr(comp, 'subkind', None)
            subkind_val = int(subkind) if subkind is not None else 0

            if subkind_val in (10, 11):  # Synchronous machine
                # delta=0, omega=1.0 (p.u.), rest=1.0
                if n_states >= 2:
                    y0[1] = 1.0  # omega = 1.0 p.u.
                for i in range(2, n_states):
                    y0[i] = 1.0  # flux/excitation states at nominal
            elif subkind_val in (30, 31, 32):  # Inverter
                # Current states near nominal
                if n_states >= 2:
                    y0[0] = 1.0  # i_d
            elif subkind_val in (40, 41):  # Motor / dynamic load
                if n_states >= 1:
                    y0[0] = 1.0  # nominal slip/voltage

            # Dummy constant voltage function
            v_const = np.array([1.0, 0.0], dtype=np.float64)

            def dyn_fn(t, y):
                y_jnp = jnp.asarray(y, dtype=jnp.float64)
                vf = lambda _t, _x: jnp.asarray(v_const)
                dy = comp.dynamics(jnp.asarray(t, dtype=jnp.float64), y_jnp, vf)
                return np.asarray(dy, dtype=np.float64)

            active_indices = list(range(n_states))
            sc = estimate_subcycles_from_eigenvalues(
                dyn_fn, y0, dt_macro,
                active_indices=active_indices,
                integrator=integrator,
                safety_factor=0.8,
                min_subcycles=1,
                max_subcycles=32,
            )
            return sc
        else:
            return max(1, getattr(comp, 'subcycles', 1))
    except Exception:
        # Fallback to fixed subcycles from component
        return max(1, getattr(comp, 'subcycles', 1))


class Network(eqx.Module):
    """Electrical network represented by its admittance matrix."""

    G: Array
    B: Array
    components: Sequence[Component]
    num_points_per_step: int = eqx.field(default=100, static=True)
    # Component-level integration algorithm: "rk4" (default) or "sdirk2" (L-stable implicit)
    # "sdirk2" is 2nd-order L-stable, needs fewer subcycles for stiff systems (inverters/AVR)
    component_integrator: str = eqx.field(default="rk4", static=True)
    # Subcycle strategy: "jacobian" (default) uses Jacobian eigenvalue heuristic
    # to set per-component subcycles based on local dynamics stiffness.
    # "fixed" uses whatever subcycle count is set on each Component object.
    subcycle_strategy: str = eqx.field(default="jacobian", static=True)
    # OPTIMIZATION: Case-agnostic compilation support
    use_case_agnostic_kernel: bool = eqx.field(default=False, static=True)
    # OPTIMIZATION: GPU-optimized current calculation using jax.lax.switch
    # Benchmarks show 18x speedup even on CPU (better vectorization with vmap+switch)
    use_gpu_optimized_currents: bool = eqx.field(default=True, static=True)
    _component_mask_tree: Sequence[Sequence[bool]] = eqx.field(init=False, static=True)
    _component_mask: Array = eqx.field(init=False)
    _component_branch_functions: tuple = eqx.field(init=False, static=True)
    _component_branch_indices: Array = eqx.field(init=False)
    _use_sparse_admittance: bool = eqx.field(init=False, static=True)
    _Y_complex_dense: Array | None = eqx.field(init=False)
    _Y_complex_sparse: jsparse.BCOO | None = eqx.field(init=False)
    _sparse_nse: int = eqx.field(init=False, static=True)
    _component_type_ids: Array = eqx.field(init=False)
    _component_subkind_ids: Array = eqx.field(init=False)
    _component_param_vecs: Array = eqx.field(init=False)
    _component_subcycles: Array = eqx.field(init=False)  # Subcycles per component
    _present_subkinds: frozenset = eqx.field(init=False, static=True)
    # Padded admittance matrices for case-agnostic kernel
    _G_padded: Array | None = eqx.field(init=False)
    _B_padded: Array | None = eqx.field(init=False)

    def __post_init__(self) -> None:
        padded, mask_tree, mask_array = pad_component_grid(self.components)
        object.__setattr__(self, "components", padded)
        object.__setattr__(self, "_component_mask_tree", mask_tree)
        object.__setattr__(self, "_component_mask", mask_array)
                # Build per-slot type IDs from component.kind
        type_rows: list[list[int]] = []
        for comps_bus, mask_bus in zip(padded, mask_tree):
            row: list[int] = []
            for comp, active in zip(comps_bus, mask_bus):
                if active:
                    # each comp is an eqx.Module Component with a .kind field
                    row.append(int(comp.kind))
                else:
                    # padding / inactive slots
                    row.append(-1)
            type_rows.append(row)
        type_id_array = jnp.asarray(type_rows, dtype=jnp.int32)
        object.__setattr__(self, "_component_type_ids", type_id_array)

        # Build per-slot subkind IDs and parameter vectors for vectorized dispatch
        subkind_rows: list[list[int]] = []
        param_rows: list[list[Array]] = []
        max_param_len = 0

        # First pass: find max param length
        for comps_bus, mask_bus in zip(padded, mask_tree):
            for comp, active in zip(comps_bus, mask_bus):
                if active and hasattr(comp, 'param_vec') and comp.param_vec is not None:
                    max_param_len = max(max_param_len, len(comp.param_vec))

        # Second pass: build subkind IDs and padded param vecs
        for comps_bus, mask_bus in zip(padded, mask_tree):
            subkind_row: list[int] = []
            param_row: list[Array] = []
            for comp, active in zip(comps_bus, mask_bus):
                if active:
                    # Get subkind ID
                    subkind_id = int(comp.subkind) if hasattr(comp, 'subkind') else 0
                    subkind_row.append(subkind_id)

                    # Get param_vec, padding if needed
                    if hasattr(comp, 'param_vec') and comp.param_vec is not None:
                        param_vec = comp.param_vec
                        if len(param_vec) < max_param_len:
                            # Pad with zeros
                            padding = jnp.zeros(max_param_len - len(param_vec), dtype=param_vec.dtype)
                            param_vec = jnp.concatenate([param_vec, padding])
                        param_row.append(param_vec)
                    else:
                        param_row.append(jnp.zeros(max(max_param_len, 1), dtype=jnp.float32))
                else:
                    # padding / inactive slots
                    subkind_row.append(-1)
                    param_row.append(jnp.zeros(max_param_len, dtype=jnp.float32))
            subkind_rows.append(subkind_row)
            param_rows.append(param_row)

        subkind_id_array = jnp.asarray(subkind_rows, dtype=jnp.int32)
        # Stack param_rows: (n_buses, n_slots, max_param_len)
        param_vec_array = jnp.array([[jnp.asarray(p) for p in row] for row in param_rows])

        # Build subcycles array - either from Jacobian eigenvalue heuristic
        # or from each component's fixed subcycles attribute
        subcycle_rows: list[list[int]] = []
        use_jacobian = getattr(self, 'subcycle_strategy', 'jacobian') == 'jacobian'
        # Compute dt_macro from num_points_per_step (typical macro step size)
        # Use a representative dt_macro based on common simulation parameters
        _dt_macro_est = 0.01  # 10ms default macro step estimate
        for comps_bus, mask_bus in zip(padded, mask_tree):
            subcycle_row: list[int] = []
            for comp, active in zip(comps_bus, mask_bus):
                if active:
                    if use_jacobian and hasattr(comp, 'dynamics') and comp.dynamics is not None and not getattr(comp, 'static', False):
                        sc = _estimate_subcycles_from_jacobian_heuristic(
                            comp, _dt_macro_est, self.component_integrator)
                    else:
                        sc = getattr(comp, 'subcycles', 1)
                        sc = int(sc) if sc is not None else 1
                    subcycle_row.append(sc)
                else:
                    subcycle_row.append(1)
            subcycle_rows.append(subcycle_row)
        subcycle_array = jnp.asarray(subcycle_rows, dtype=jnp.int32)

        object.__setattr__(self, "_component_subkind_ids", subkind_id_array)
        object.__setattr__(self, "_component_param_vecs", param_vec_array)
        object.__setattr__(self, "_component_subcycles", subcycle_array)

        # OPTIMIZATION: Track which subkind types are present (Python set, static).
        # This allows _dynamics_grouped_by_subkind to skip absent types at trace
        # time, avoiding unnecessary vmap calls.
        _present = set()
        for row in subkind_rows:
            for sid in row:
                if sid >= 0:
                    _present.add(int(sid))
        object.__setattr__(self, "_present_subkinds", frozenset(_present))

        branches, branch_indices = _build_component_branch_table(padded, mask_tree)
        object.__setattr__(self, "_component_branch_functions", branches)
        object.__setattr__(self, "_component_branch_indices", branch_indices)

        use_sparse = _is_sparse(self.G)
        object.__setattr__(self, "_use_sparse_admittance", use_sparse)

        Y_complex = _combine_admittance(self.G, self.B)
        if use_sparse:
            sparse_op = _build_sparse_operator(Y_complex)
            object.__setattr__(self, "_Y_complex_dense", None)
            object.__setattr__(self, "_Y_complex_sparse", sparse_op)
            object.__setattr__(self, "_sparse_nse", int(sparse_op.nse))
        else:
            object.__setattr__(self, "_Y_complex_dense", Y_complex)
            object.__setattr__(self, "_Y_complex_sparse", None)
            object.__setattr__(self, "_sparse_nse", 0)

        # OPTIMIZATION: Pad G/B for case-agnostic kernel if requested
        if self.use_case_agnostic_kernel:
            from ..models.fused_voltage_kernel import FusedVoltageKernel
            G_padded, B_padded = FusedVoltageKernel.pad_admittance(self.G, self.B)
            object.__setattr__(self, "_G_padded", G_padded)
            object.__setattr__(self, "_B_padded", B_padded)
        else:
            object.__setattr__(self, "_G_padded", None)
            object.__setattr__(self, "_B_padded", None)

    def with_updated_admittance(self, new_G: Array, new_B: Array) -> "Network":
        """Return a new :class:`Network` with updated admittance matrices."""

        new_Y_complex = _combine_admittance(new_G, new_B)
        if self._use_sparse_admittance:
            new_Y_dense = None
            new_Y_sparse = _build_sparse_operator(
                new_Y_complex, nse=self._sparse_nse
            )
        else:
            new_Y_dense = new_Y_complex
            new_Y_sparse = None

        return eqx.tree_at(
            lambda n: (n.G, n.B, n._Y_complex_dense, n._Y_complex_sparse),
            self,
            (new_G, new_B, new_Y_dense, new_Y_sparse),
            is_leaf=lambda x: x is None,
        )

    def calculate_currents_network(self, voltages: Array, use_fused: bool = True) -> Tuple[Array, Array]:
        """Return network currents for given voltages.

        Accepts:
        - voltages: (n_buses, 2) -> [vm, va]
        - or a 3-D state (n_buses, max_comps, max_state_len) -> reads slot 0 tail [-2:]

        Args:
            voltages: Voltage magnitudes and angles
            use_fused: If True, use fused G/B calculation (OPTIMIZATION: 15-25% faster on GPU)
        """
        if voltages.ndim == 3:
            voltages = voltages[:, 0, -2:]  # extract [vm, va] from comp slot 0

        # CRITICAL FIX: Disable fused operations on CPU (they're slower!)
        # Fused ops are optimized for GPU memory bandwidth, but add overhead on CPU
        if use_fused and jax.default_backend() == "cpu":
            use_fused = False  # Force complex arithmetic on CPU (20% faster)

        # OPTIMIZATION: Case-agnostic fused kernel (compiles once for all network sizes)
        if self.use_case_agnostic_kernel and use_fused:
            return self._calculate_currents_network_case_agnostic(voltages)

        # OPTIMIZATION: Fused real/imag calculation (avoid complex arithmetic)
        # Note: Only beneficial on GPU where memory bandwidth is bottleneck
        if use_fused:
            return self._calculate_currents_network_fused(voltages)

        # Original complex arithmetic path
        mag = voltages[:, 0]
        ang = voltages[:, 1]
        phase = jnp.exp(1j * ang)
        v_complex = mag.astype(phase.dtype) * phase

        if self._use_sparse_admittance:
            Y = self._Y_complex_sparse
        else:
            Y = self._Y_complex_dense
        if Y is None:
            raise ValueError("Admittance operator is not initialized")

        currents = Y @ v_complex
        return jnp.real(currents), jnp.imag(currents)

    def _calculate_currents_network_fused(self, voltages: Array) -> Tuple[Array, Array]:
        """OPTIMIZATION: Fused G/B computation avoiding complex arithmetic.

        This is 15-25% faster than complex arithmetic because:
        1. Avoids complex number overhead (2x memory bandwidth)
        2. Uses 4 real matrix-vector products with better cache locality
        3. Can leverage hardware FMA instructions

        I = (G + jB) * V = (G + jB) * (Vr + jVi)
          = (G*Vr - B*Vi) + j(G*Vi + B*Vr)
        """
        mag = voltages[:, 0]
        ang = voltages[:, 1]

        # Compute V = Vm * (cos(θ) + j*sin(θ)) components directly
        cos_ang = jnp.cos(ang)
        sin_ang = jnp.sin(ang)
        v_real = mag * cos_ang
        v_imag = mag * sin_ang

        # Separate G and B matrix-vector products
        # I_real = G*Vr - B*Vi
        # I_imag = G*Vi + B*Vr
        if self._use_sparse_admittance:
            # For sparse matrices, convert G and B separately
            G_v_real = self.G @ v_real
            G_v_imag = self.G @ v_imag
            B_v_real = self.B @ v_real
            B_v_imag = self.B @ v_imag
        else:
            G_v_real = self.G @ v_real
            G_v_imag = self.G @ v_imag
            B_v_real = self.B @ v_real
            B_v_imag = self.B @ v_imag

        i_real = G_v_real - B_v_imag
        i_imag = G_v_imag + B_v_real

        return i_real, i_imag

    def _calculate_currents_network_case_agnostic(self, voltages: Array) -> Tuple[Array, Array]:
        """OPTIMIZATION: Case-agnostic fused kernel (compiles once for all network sizes).

        This eliminates per-case JIT compilation overhead by using:
        1. Padded admittance matrices (fixed size MAX_BUSES x MAX_BUSES)
        2. Fixed-size JIT functions that pad/unpad internally
        3. Single compilation reused across different network sizes

        Expected benefit: Near-zero compilation time after first use, regardless of network size.
        """
        if self._G_padded is None or self._B_padded is None:
            raise ValueError(
                "Case-agnostic kernel not initialized. "
                "Create Network with use_case_agnostic_kernel=True"
            )

        from ..models.fused_voltage_kernel import get_fused_kernel

        kernel = get_fused_kernel()

        # Kernel handles padding internally, returns unpadded result
        return kernel.network_currents(self._G_padded, self._B_padded, voltages)

    def admittance_statistics(self) -> AdmittanceStatistics:
        """Return density and flop estimates for the admittance operators."""

        host_G = np.asarray(jax.device_get(self.G))
        host_B = np.asarray(jax.device_get(self.B))
        if host_G.shape != host_B.shape:
            raise ValueError("G and B must share the same shape")

        size = tuple(int(v) for v in host_G.shape)
        n_entries = host_G.size
        nnz_G = int(np.count_nonzero(host_G))
        nnz_B = int(np.count_nonzero(host_B))
        nnz_Y = int(np.count_nonzero(np.logical_or(host_G != 0.0, host_B != 0.0)))

        density_G = float(nnz_G) / float(n_entries) if n_entries else 0.0
        density_B = float(nnz_B) / float(n_entries) if n_entries else 0.0
        density_Y = float(nnz_Y) / float(n_entries) if n_entries else 0.0

        dense_flops = 6 * n_entries
        sparse_flops = 6 * nnz_Y

        return AdmittanceStatistics(
            size=size,
            nnz_G=nnz_G,
            nnz_B=nnz_B,
            nnz_Y=nnz_Y,
            density_G=density_G,
            density_B=density_B,
            density_Y=density_Y,
            dense_flops_per_solve=int(dense_flops),
            sparse_flops_per_solve=int(sparse_flops),
        )

    def combined_admittance(self) -> Array:
        """Return ``G + 1jB`` as a dense matrix for diagnostics/benchmarks."""

        return _combine_admittance(self.G, self.B)
    
    #vmap over the components kinds and subkinds, not over the components themselves
    def calculate_currents_components(
        self,
        states: Array,
        components: Sequence[Sequence[Component]] | None = None,
        mask: Sequence[Sequence[bool]] | None = None,
    ) -> Tuple[Array, Array]:
        """
        Sum of component currents per bus using a small number of subkind branches.

        states: (n_buses, max_comps, max_state_len)
        """

        # Use stored metadata (ignore `components`/`mask` override for now;
        # you can add that back if you really need it.)
        subkind_ids = self._component_subkind_ids          # (n_buses, max_slots)
        param_vecs = self._component_param_vecs            # (n_buses, max_slots, P)
        mask_array = self._component_mask                  # (n_buses, max_slots)

        # voltages per bus from first component tail [-2:]
        v_bus = states[:, 0, -2:]      # (n_buses, 2)
        state_slots = states           # (n_buses, max_comps, max_state_len)

        n_buses, n_slots, state_len = state_slots.shape
        P = param_vecs.shape[-1]

        # Flatten everything
        subkind_flat = subkind_ids.reshape(-1)                # (n_buses * n_slots,)
        params_flat = param_vecs.reshape(-1, P)               # (n_buses * n_slots, P)
        state_flat = state_slots.reshape(-1, state_len)       # (n_buses * n_slots, state_len)
        mask_flat = mask_array.reshape(-1)                    # (n_buses * n_slots,)

        bus_idx_flat = jnp.repeat(
            jnp.arange(n_buses, dtype=jnp.int32),
            n_slots,
        )                                                     # (n_buses * n_slots,)
        v_flat = v_bus[bus_idx_flat]                          # (n_buses * n_slots, 2)

        # Choose current calculation method based on GPU optimization flag
        if self.use_gpu_optimized_currents:
            # GPU-optimized: single jax.lax.switch per element, better for GPU
            i_real_flat, i_imag_flat = _currents_gpu_optimized(
                subkind_flat,
                state_flat,
                params_flat,
                v_flat,
                mask_flat,
            )
        else:
            # CPU-optimized: jax.lax.cond per subkind, skips unused types
            i_real_flat, i_imag_flat = _currents_grouped_by_subkind(
                subkind_flat,
                state_flat,
                params_flat,
                v_flat,
                mask_flat,
            )

        # Reshape back and sum per bus
        i_real_slots = i_real_flat.reshape(n_buses, n_slots)
        i_imag_slots = i_imag_flat.reshape(n_buses, n_slots)

        i_real = i_real_slots.sum(axis=1)
        i_imag = i_imag_slots.sum(axis=1)
        return i_real, i_imag

    # ------------------------------------------------------------------
    # PyTorch parity helpers
    # ------------------------------------------------------------------
    def forward(self, states: Array) -> Array:
        """
        PyTorch-like forward.

        states: (n_buses, max_comps, max_state_len)
        We assume each *real* component repeats [vm, va] in the last two entries;
        take them from the first component slot per bus.
        Output: (n_buses, 4) stacking [I_net_real, I_net_imag, I_cmp_real, I_cmp_imag].
        """
        # voltages per bus from first component tail [-2:]
        volt = states[:, 0, -2:]                          # (n_buses, 2)
        real_net, imag_net = self.calculate_currents_network(volt)
        real_cmp, imag_cmp = self.calculate_currents_components(states)
        return jnp.stack([real_net, imag_net, real_cmp, imag_cmp], axis=-1)

    def forward_loss(self, states: Array) -> Array:
        """Mean–squared error between network and component currents.

        This method mirrors ``Network.forward_loss`` from the PyTorch code so
        that training or diagnostic routines expecting that API behave
        consistently in JAX.
        """

        out = self.forward(states)
        real_net = out[..., 0]
        imag_net = out[..., 1]
        real_cmp = out[..., 2]
        imag_cmp = out[..., 3]
        err2_real = (real_net - real_cmp) ** 2
        err2_imag = (imag_net - imag_cmp) ** 2
        return 0.5 * (err2_real.mean() + err2_imag.mean())

    def add_event_component(self, bus_idx: int, indices, deltas, time: float) -> None:
        """Delegate event registration to the underlying component.

        The PyTorch network exposes a helper to register component events.  In
        the JAX port event handling is managed by :class:`~time_domain_differentiable.simulation.Simulator`,
        but providing this thin wrapper retains API compatibility.
        """

        if not (0 <= bus_idx < len(self.components)):
            raise IndexError(f"Bus index {bus_idx} out of range")
        comp = self.components[bus_idx]
        if hasattr(comp, "add_event"):
            comp.add_event(indices, time, deltas)  # pragma: no cover - optional
        else:  # pragma: no cover - defensive
            raise AttributeError("Component does not implement 'add_event'")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def describe_voltage_functions(self) -> list[dict[str, object]]:
        """Return metadata describing voltage callbacks assigned to components."""

        summary: list[dict[str, object]] = []
        for bus_idx, (bus_components, mask_bus) in enumerate(
            zip(self.components, self._component_mask_tree)
        ):
            for comp_idx, (comp, active) in enumerate(zip(bus_components, mask_bus)):
                if not active:
                    continue
                summary.append(
                    {
                        "bus": bus_idx,
                        "component": comp_idx,
                        "component_type": type(comp).__name__,
                        "voltage_fn": comp.voltage_fn,
                        "voltage_fn_id": id(comp.voltage_fn)
                        if comp.voltage_fn is not None
                        else None,
                    }
                )
        return summary

    # ------------------------------------------------------------------
    # Fast vectorized simulation (optimized to beat Assimulo)
    # ------------------------------------------------------------------
    def get_flat_component_data(self) -> Tuple[Array, Array, Array, Array]:
        """Extract flattened component data for vectorized operations.

        Returns:
            subkind_ids: (N,) component types
            bus_indices: (N,) bus index for each component
            params: (N, max_params) parameter vectors
            mask_active: (N,) boolean mask for active components
        """
        n_buses, n_slots = self._component_subkind_ids.shape
        N = n_buses * n_slots

        subkind_flat = self._component_subkind_ids.reshape(-1)
        params_flat = self._component_param_vecs.reshape(-1, self._component_param_vecs.shape[-1])
        mask_flat = self._component_mask.reshape(-1)

        # Bus indices for each flattened component
        bus_indices = jnp.repeat(
            jnp.arange(n_buses, dtype=jnp.int32),
            n_slots,
        )

        return subkind_flat, bus_indices, params_flat, mask_flat

    def flatten_states(self, states_3d: Array) -> Array:
        """Flatten 3D states to format expected by fast solver.

        Args:
            states_3d: (n_buses, max_slots, max_states) state array

        Returns:
            states_flat: (N, max_states) flattened states
        """
        n_buses, n_slots, max_states = states_3d.shape
        return states_3d.reshape(-1, max_states)

    def unflatten_states(self, states_flat: Array) -> Array:
        """Unflatten states back to 3D format.

        Args:
            states_flat: (N, max_states) flattened states

        Returns:
            states_3d: (n_buses, max_slots, max_states) state array
        """
        n_buses = self.G.shape[0]
        n_slots = len(self.components[0]) if self.components else 1
        max_states = states_flat.shape[-1]
        return states_flat.reshape(n_buses, n_slots, max_states)
