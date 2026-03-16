from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

from ..components import Component, ComponentSolution, solve_batch_same_component
from ..network import Network, vectorized_integrate_components, vectorized_integrate_components_with_voltage_interp
from ..models import VoltageResidual
from .types import _ScanInputs, _ComponentGroup, _SlotSolverTable, _FlatComponentIndices

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .guards import _LineGuardBatch

Array = jnp.ndarray


@eqx.filter_jit
def _scan_integration(
    ini_cond: Array,
    dts: Array,
    buses: Array,
    comps: Array,
    idxs: Array,
    deltas: Array,
    masks: Array,
    ni: Array,
    nj: Array,
    dG: Array,
    dB: Array,
    masks_net: Array,
    step_mask: Array,
    component_mask: Array,
    scan_inputs: _ScanInputs,
    component_groups: tuple[_ComponentGroup, ...],
    network: Network,
    residual: VoltageResidual,
    t_initial: Array,
    *,
    record_history: bool = True,
    guard_batch: "_LineGuardBatch | None" = None,
    guard_enabled: Array | None = None,
    collocation: Array | None = None,
):
    """JIT-compiled scan implementing the simulator time stepping."""

    slot_table = scan_inputs.slot_table
    voltage_models = scan_inputs.voltage_models
    trainer_branches = scan_inputs.trainer_branches
    train_mask = scan_inputs.train_mask
    voltage_weights = scan_inputs.voltage_weights
    flat_indices = scan_inputs.flat_indices  # Pre-computed flat indices for parallel gather/scatter
    has_branches = slot_table.slot_count > 0
    train_active_flag = jnp.asarray(scan_inputs.any_train_present)
    force_second_pass_flag = jnp.asarray(scan_inputs.force_second_pass)
    max_voltage_iters = scan_inputs.max_voltage_iters
    voltage_tol = scan_inputs.voltage_tol
    # Robustness parameters
    max_state_value = scan_inputs.max_state_value
    voltage_clamp_min = scan_inputs.voltage_clamp_min
    voltage_clamp_max = scan_inputs.voltage_clamp_max

    # OPTIMIZATION: Pre-allocate zero history buffers once outside the scan loop
    # instead of creating them on every skipped step
    _prealloc_zero_y_traj = jnp.zeros(
        (network.num_points_per_step,) + ini_cond.shape, dtype=ini_cond.dtype
    )
    _prealloc_zero_currents = jnp.zeros(
        (network.num_points_per_step, ini_cond.shape[0], 2), dtype=ini_cond.dtype
    )
    _prealloc_zero_loss = jnp.zeros((network.num_points_per_step,), dtype=ini_cond.dtype)
    _prealloc_zero_v_pred = jnp.zeros(
        (network.num_points_per_step, ini_cond.shape[0], ini_cond.shape[1], 2),
        dtype=ini_cond.dtype,
    )
    _prealloc_zero_residual = jnp.zeros(
        (network.num_points_per_step, ini_cond.shape[0], 2), dtype=ini_cond.dtype
    )
    _prealloc_zero_iter = jnp.zeros((network.num_points_per_step,), dtype=jnp.int32)

    def _zero_history_buffers():
        # Return pre-allocated zero buffers (no allocation in hot path)
        return (
            _prealloc_zero_y_traj,
            _prealloc_zero_currents,
            _prealloc_zero_loss,
            _prealloc_zero_v_pred,
            _prealloc_zero_residual,
            _prealloc_zero_iter,
        )

    guard_active = guard_batch is not None and guard_enabled is not None and collocation is not None
    guard_size = guard_batch.size if guard_active else 0
    guard_enabled_arr = (
        jnp.asarray(guard_enabled, dtype=bool)
        if guard_active and guard_enabled is not None
        else jnp.zeros((guard_size,), dtype=bool)
    )
    guard_zero_times = jnp.full((guard_size,), jnp.inf, dtype=t_initial.dtype)
    guard_zero_mask = jnp.zeros((guard_size,), dtype=bool)
    guard_zero_time = jnp.asarray(jnp.inf, dtype=t_initial.dtype)

    def step_fn(carry, inputs):
        (
            t,
            y,
            net,
            res,
            weights,
            guard_times_state,
            guard_trigger_mask_state,
            guard_triggered_state,
            guard_event_time_state,
        ) = carry
        (
            dt,
            bus,
            comp,
            idx,
            delta,
            mask,
            n_i,
            n_j,
            d_g,
            d_b,
            mask_net,
            step_active,
        ) = inputs

        step_allowed = jnp.logical_and(step_active, jnp.logical_not(guard_triggered_state))

        def _skip(_):
            if record_history:
                (
                    zero_y_traj,
                    zero_currents,
                    zero_loss,
                    zero_v_pred,
                    zero_residual,
                    zero_iter,
                ) = _zero_history_buffers()
                history = (
                    t,
                    zero_y_traj,
                    zero_currents,
                    zero_currents,
                    zero_loss,
                    zero_v_pred,
                    zero_residual,
                    zero_iter,
                    net.G,
                    net.B,
                )
            else:
                history = None
            return (
                t,
                y,
                net,
                res,
                weights,
                guard_times_state,
                guard_trigger_mask_state,
                guard_triggered_state,
                guard_event_time_state,
            ), history

        def _advance(_):
            scale = mask.astype(delta.dtype)
            net_scale = mask_net.astype(d_g.dtype)

            v = res.solve(y)
            v_expanded = jnp.broadcast_to(v[:, None, :], y[:, :, -2:].shape)
            y_effective = y.at[:, :, -2:].set(v_expanded)

            # OPTIMIZATION: Compute analytical Jacobian LU once for reuse
            # across all trajectory voltage solves in this step.
            _use_cached_jac = res.solver.lower() in ("analytical", "chord", "broyden",
                                                      "schur", "schur_refresh")
            if _use_cached_jac:
                _J_cached = res.compute_analytical_jacobian(y_effective)
                _J_lu_cached = jax.scipy.linalg.lu_factor(_J_cached)

            base_states = y_effective[:, 0, :]

            weights_out = weights

            if not has_branches:
                max_state_len = y_effective.shape[2]
                traj_shape = (
                    network.num_points_per_step,
                    y_effective.shape[0],
                    y_effective.shape[1],
                    max_state_len,
                )
                y_traj = jnp.broadcast_to(y_effective[None, :, :, :], traj_shape)
                v_pred_traj = jnp.zeros(
                    (network.num_points_per_step, y_effective.shape[0], y_effective.shape[1], 2),
                    dtype=y_effective.dtype,
                )
                time_grid = jnp.linspace(
                    t,
                    t + dt,
                    network.num_points_per_step,
                    dtype=y_effective.dtype,
                )
                time_traj = jnp.broadcast_to(
                    time_grid[:, None], (network.num_points_per_step, y_effective.shape[0])
                )
                v_traj = jnp.broadcast_to(
                    v[None, :, :], (network.num_points_per_step, y_effective.shape[0], 2)
                )
                residual_traj = jnp.zeros(
                    (network.num_points_per_step, y_effective.shape[0], 2), dtype=y_effective.dtype
                )
                iter_traj = jnp.zeros(
                    (network.num_points_per_step,), dtype=jnp.int32
                )
                i_net_traj = jnp.zeros(
                    (network.num_points_per_step, y_effective.shape[0], 2), dtype=y_effective.dtype
                )
                i_cmp_traj = jnp.zeros_like(i_net_traj)
                loss_traj = jnp.zeros((network.num_points_per_step,), dtype=y_effective.dtype)
                y_next_base = y_effective
            else:
                def solve_currents(state_slice):
                    """Full voltage solve with current calculations and diagnostics."""
                    if _use_cached_jac:
                        v_slice, residual_slice, iter_slice = res.solve_with_jacobian(
                            state_slice, _J_lu_cached)
                    else:
                        v_slice, residual_slice, iter_slice = res.solve_with_diagnostics(state_slice)
                    voltage_expanded = jnp.broadcast_to(
                        v_slice[:, None, :], state_slice[:, :, -2:].shape
                    )
                    state_with_voltage = state_slice.at[:, :, -2:].set(voltage_expanded)
                    i_nr_slice, i_ni_slice = net.calculate_currents_network(v_slice)
                    i_cr_slice, i_ci_slice = net.calculate_currents_components(state_with_voltage)
                    i_net_slice = jnp.stack([i_nr_slice, i_ni_slice], axis=-1)
                    i_cmp_slice = jnp.stack([i_cr_slice, i_ci_slice], axis=-1)
                    loss_val = jnp.linalg.norm(residual_slice)
                    return (
                        state_with_voltage,
                        v_slice,
                        residual_slice,
                        iter_slice,
                        i_net_slice,
                        i_cmp_slice,
                        loss_val,
                    )

                def solve_voltages_only(state_slice):
                    """Lightweight voltage solve without current calculations."""
                    if _use_cached_jac:
                        v_slice, _, _ = res.solve_with_jacobian(
                            state_slice, _J_lu_cached)
                    else:
                        v_slice = res.solve(state_slice)
                    voltage_expanded = jnp.broadcast_to(
                        v_slice[:, None, :], state_slice[:, :, -2:].shape
                    )
                    state_with_voltage = state_slice.at[:, :, -2:].set(voltage_expanded)
                    zero_residual = jnp.zeros_like(v_slice)
                    zero_iter = jnp.zeros((), dtype=jnp.int32)
                    zero_currents = jnp.zeros_like(v_slice)
                    zero_loss = jnp.zeros(())
                    return (
                        state_with_voltage,
                        v_slice,
                        zero_residual,
                        zero_iter,
                        zero_currents,
                        zero_currents,
                        zero_loss,
                    )

                def integrate_with_weights(weight_array, y_eff_input=None, v_traj_input=None, skip_currents=False):
                    """Integrate components using parallel gather/scatter with batched solving.

                    GPU-optimized: Uses static shapes with padding and masking to minimize
                    recompilation and maximize parallelism.

                    Args:
                        weight_array: ELM weights for voltage prediction
                        y_eff_input: Optional state array with voltages. If None, uses y_effective
                                     from closure. Pass this for partitioned iteration to use
                                     updated voltages.
                        v_traj_input: Optional voltage trajectory (pps, n_buses, 2). When provided,
                                      uses time-varying voltage via interpolation for higher accuracy.
                        skip_currents: If True, use solve_voltages_only instead of solve_currents.
                                       Skips expensive current calculations during intermediate
                                       multirate iterations.
                    """
                    # Use provided y_effective or fall back to closure
                    y_eff_local = y_eff_input if y_eff_input is not None else y_effective
                    groups = component_groups
                    n_buses, n_slots, state_len = y_eff_local.shape
                    pps = network.num_points_per_step

                    # CRITICAL: Extract voltage from y_eff_local for partitioned iteration
                    # This ensures we use the updated voltages, not the original v from closure
                    v_local = y_eff_local[:, 0, -2:]  # Get voltage [Vm, Va] from first slot of each bus

                    # Determine if we should use voltage trajectory interpolation
                    use_voltage_interp = v_traj_input is not None

                    # Initialize output arrays
                    y_next = y_eff_local
                    y_traj_out = jnp.zeros((pps, n_buses, n_slots, state_len), dtype=y_eff_local.dtype)
                    v_pred_out = jnp.zeros((pps, n_buses, n_slots, 2), dtype=y_eff_local.dtype)
                    ts_out = None

                    # Use flat indices for vectorized gather/scatter if available
                    if flat_indices is not None and flat_indices.total_instances > 0:
                        # GPU-optimized path: use padded arrays with static shapes
                        max_gs = flat_indices.max_group_size
                        w_dim = weight_array.shape[-1]

                        # Vectorized gather using padded indices - all groups at once
                        # Shape: (n_groups, max_group_size, state_len)
                        y0_padded = y_eff_local[flat_indices.padded_bus_idx, flat_indices.padded_slot_idx]
                        w_padded = weight_array[flat_indices.padded_bus_idx]

                        # Pre-allocate padded trajectory output
                        # Shape: (n_groups, max_group_size, pps, state_len)
                        ys_padded = jnp.zeros(
                            (flat_indices.n_groups, max_gs, pps, state_len),
                            dtype=y_eff_local.dtype
                        )

                        # VECTORIZED INTEGRATION: Replace for loop with single vmap call
                        # Flatten indices across all groups to integrate all components at once
                        n_total = flat_indices.n_groups * max_gs
                        flat_bus = flat_indices.padded_bus_idx.ravel()   # (n_total,)
                        flat_slot = flat_indices.padded_slot_idx.ravel()  # (n_total,)

                        # Gather subkind_ids, param_vecs, and subcycles from network
                        subkind_ids_flat = network._component_subkind_ids[flat_bus, flat_slot]  # (n_total,)
                        param_vecs_flat = network._component_param_vecs[flat_bus, flat_slot]    # (n_total, max_param_len)
                        subcycles_flat = network._component_subcycles[flat_bus, flat_slot]      # (n_total,)
                        y0_flat = y0_padded.reshape(n_total, state_len)  # (n_total, state_len)

                        if use_voltage_interp:
                            # Use time-varying voltage via interpolation (higher accuracy)
                            # v_traj_input shape: (pps, n_buses, 2) -> need (n_total, pps, 2)
                            v_traj_per_bus = jnp.moveaxis(v_traj_input, 0, 1)  # (n_buses, pps, 2)
                            v_traj_flat = v_traj_per_bus[flat_bus]  # (n_total, pps, 2)

                            ys_flat, y_finals_flat, ts_out = vectorized_integrate_components_with_voltage_interp(
                                subkind_ids_flat,
                                param_vecs_flat,
                                y0_flat,
                                v_traj_flat,
                                dt,
                                pps,
                                start_time=t,
                                subcycles_batch=subcycles_flat,
                                integrator=network.component_integrator,
                                present_subkinds=network._present_subkinds,
                            )
                        else:
                            # Use constant voltage (original behavior, first pass)
                            v_bus_flat = v_local[flat_bus]  # (n_total, 2)

                            ys_flat, y_finals_flat, ts_out = vectorized_integrate_components(
                                subkind_ids_flat,
                                param_vecs_flat,
                                y0_flat,
                                v_bus_flat,
                                dt,
                                pps,
                                start_time=t,
                                subcycles_batch=subcycles_flat,
                                integrator=network.component_integrator,
                                present_subkinds=network._present_subkinds,
                            )

                        # Reshape back to (n_groups, max_gs, pps, state_len)
                        ys_padded = ys_flat.reshape(flat_indices.n_groups, max_gs, pps, state_len)

                        # Vectorized scatter using masks
                        # Flatten padded arrays for scatter: (n_groups * max_gs, ...)
                        n_total_padded = flat_indices.n_groups * max_gs
                        flat_bus = flat_indices.padded_bus_idx.ravel()
                        flat_slot = flat_indices.padded_slot_idx.ravel()
                        flat_mask = flat_indices.group_masks.ravel()

                        # Reshape trajectories: (n_groups, max_gs, pps, state_len) -> (n_total_padded, pps, state_len)
                        ys_flat = ys_padded.reshape(n_total_padded, pps, state_len)

                        # Masked scatter for final states
                        y_final = ys_flat[:, -1]  # (n_total_padded, state_len)
                        # Use where to only update valid indices
                        y_next = y_next.at[flat_bus, flat_slot].set(
                            jnp.where(flat_mask[:, None], y_final, y_next[flat_bus, flat_slot])
                        )

                        # Masked scatter for trajectories
                        ys_transposed = jnp.moveaxis(ys_flat, 0, 1)  # (pps, n_total_padded, state_len)
                        y_traj_out = y_traj_out.at[:, flat_bus, flat_slot].set(
                            jnp.where(flat_mask[None, :, None], ys_transposed, y_traj_out[:, flat_bus, flat_slot])
                        )

                        # Voltage predictions - use v_local for partitioned iteration
                        v_at_buses = v_local[flat_bus]  # (n_total_padded, 2)
                        v_broadcast = jnp.broadcast_to(v_at_buses[None, :, :], (pps, n_total_padded, 2))
                        v_pred_out = v_pred_out.at[:, flat_bus, flat_slot].set(
                            jnp.where(flat_mask[None, :, None], v_broadcast, v_pred_out[:, flat_bus, flat_slot])
                        )
                    else:
                        # Fallback to original loop-based approach for empty groups
                        for group in groups:
                            comp = group.comp
                            bus_idx = group.bus_idx
                            slot_idx = group.slot_idx

                            y0_list = []
                            w_list = []
                            for i, (b, s) in enumerate(zip(bus_idx, slot_idx)):
                                y0_list.append(y_eff_local[b, s])
                                w_list.append(weight_array[b])

                            y0_batch = jnp.stack(y0_list, axis=0)
                            w_batch = jnp.stack(w_list, axis=0)

                            sol = solve_batch_same_component(
                                comp,
                                y0_batch,
                                pps,
                                dt,
                                start_time=t,
                                voltage_model=group.voltage_model,
                                voltage_weights=w_batch,
                            )

                            ys_batch = sol.ys
                            if ts_out is None:
                                ts_out = sol.ts

                            for i, (b, s) in enumerate(zip(bus_idx, slot_idx)):
                                y_next = y_next.at[b, s].set(ys_batch[i, -1])
                                y_traj_out = y_traj_out.at[:, b, s].set(ys_batch[i])
                                # Use v_local for partitioned iteration
                                v_pred_out = v_pred_out.at[:, b, s].set(v_local[b])

                    # Choose voltage solver based on skip_currents flag
                    solver_fn = solve_voltages_only if skip_currents else solve_currents
                    (
                        y_traj_with_v,
                        v_traj_out,
                        residual_out,
                        iter_out,
                        i_net_out,
                        i_cmp_out,
                        loss_out,
                    ) = jax.vmap(solver_fn)(y_traj_out)

                    # Time trajectory
                    time_out = jnp.broadcast_to(ts_out[:, None], (pps, n_buses))

                    return (
                        y_traj_with_v,
                        y_next,
                        v_pred_out,
                        time_out,
                        v_traj_out,
                        residual_out,
                        iter_out,
                        i_net_out,
                        i_cmp_out,
                        loss_out,
                    )

                # OPTIMIZATION: Replace lax.switch over N buses with batched ELM
                # operations using precomputed stacked weights and vmap.
                # The lax.switch with 108 branches (IEEE-118) caused massive XLA
                # compilation and execution overhead. Batched matrix ops are ~10x faster.
                _any_train = scan_inputs.any_train_present
                _need_multirate = _any_train or scan_inputs.force_second_pass

                if _any_train:
                    # Pre-extract stacked ELM parameters from scan_inputs
                    _elm_W = scan_inputs.elm_W_hidden   # (n_buses, hidden_dim, input_dim)
                    _elm_B = scan_inputs.elm_B_hidden   # (n_buses, hidden_dim)
                    _elm_act = scan_inputs.elm_activation
                    _elm_t_start = scan_inputs.elm_t_start
                    _elm_t_final = scan_inputs.elm_t_final
                    _elm_ridge = scan_inputs.elm_ridge
                    _elm_hdim = scan_inputs.elm_hidden_dim
                    _elm_odim = scan_inputs.elm_output_dim
                    _is_rbf = _elm_act.lower() in {"rbf", "gaussian", "gaussian_rbf"}

                    def _batched_feature_map(x_norm, W_h, B_h):
                        """Compute ELM features for one bus. x_norm: (N, input_dim)."""
                        if _is_rbf:
                            diff = x_norm[:, None, :] - W_h[None, :, :]
                            norm_sq = jnp.sum(diff ** 2, axis=-1)
                            return jnp.exp(-B_h[None, :] * norm_sq)
                        else:
                            proj = W_h @ x_norm.T
                            if B_h is not None:
                                proj = proj + B_h[:, None]
                            proj = proj.T
                            from ..models.rpnn import apply_activation
                            return apply_activation(proj, _elm_act)

                    def _solve_one_bus(t_bus, target_bus, base_bus, weight_bus, mask_bus, W_h, B_h):
                        """Train ELM for one bus. All args are per-bus arrays."""
                        # Normalize time inputs
                        x2 = t_bus[:, None]  # (N, 1)
                        t_s = jnp.asarray(_elm_t_start, dtype=x2.dtype)
                        span = jnp.asarray(_elm_t_final - _elm_t_start, dtype=x2.dtype)
                        x_norm = (x2 - t_s) / span

                        h = _batched_feature_map(x_norm, W_h, B_h)
                        h0 = _batched_feature_map(jnp.zeros_like(x_norm), W_h, B_h)
                        H = h - h0  # (N, hidden_dim)

                        base = base_bus[-2:]
                        base_bc = jnp.broadcast_to(base, target_bus.shape)
                        T = target_bus - base_bc  # (N, output_dim)

                        # Minimum-norm least squares: W = H.T @ solve(H @ H.T, T)
                        # For pps << hidden_dim (e.g. 2 << 8), H @ H.T is tiny (pps x pps)
                        # and this is MUCH faster than SVD-based lstsq.
                        G = H @ H.T  # (N, N) - typically 2x2
                        if _elm_ridge > 0.0:
                            G = G + _elm_ridge * jnp.eye(G.shape[0], dtype=G.dtype)
                        # Regularize for numerical stability
                        G = G + 1e-12 * jnp.eye(G.shape[0], dtype=G.dtype)
                        sol = H.T @ jnp.linalg.solve(G, T)  # (hidden_dim, output_dim)
                        new_w = sol.T  # (output_dim, hidden_dim)

                        # Only update if trainable (mask_bus) and H is non-zero
                        h_nonzero = jnp.sum(H ** 2) > 1e-20
                        should_update = mask_bus & h_nonzero
                        return jnp.where(should_update, new_w, weight_bus)

                    def train_weights(weight_array, time_local, v_traj_local):
                        times_per_bus = jnp.swapaxes(time_local, 0, 1)    # (n_buses, pps)
                        targets_per_bus = jnp.swapaxes(v_traj_local, 0, 1)  # (n_buses, pps, 2)
                        return jax.vmap(_solve_one_bus)(
                            times_per_bus,
                            targets_per_bus,
                            base_states,
                            weight_array,
                            train_mask,
                            _elm_W,
                            _elm_B,
                        )

                (
                    y_traj,
                    y_next_base,
                    v_pred_traj,
                    time_traj,
                    v_traj,
                    residual_traj,
                    iter_traj,
                    i_net_traj,
                    i_cmp_traj,
                    loss_traj,
                ) = integrate_with_weights(weights)

                if _any_train:
                    updated_weights = train_weights(weights, time_traj, v_traj)
                else:
                    updated_weights = weights

                # Fixed-point voltage iteration for multirate accuracy
                # OPTIMIZATION: Skip entirely at trace time when neither training
                # nor force_second_pass is active (both are Python bools).
                if _need_multirate and max_voltage_iters > 1:
                    need_iteration = train_active_flag | force_second_pass_flag

                    def voltage_iteration_body(i, state):
                        """Single voltage iteration with re-integration."""
                        outputs, current_weights, y_eff_current, v_traj_prev = state

                        v_final_prev = v_traj_prev[-1]
                        v_prev_expanded = jnp.broadcast_to(v_final_prev[:, None, :], y_eff_current[:, :, -2:].shape)
                        y_eff_updated = y_eff_current.at[:, :, -2:].set(v_prev_expanded)

                        (
                            y_traj_i, y_next_i, v_pred_traj_i, time_traj_i,
                            v_traj_i, residual_traj_i, iter_traj_i,
                            i_net_traj_i, i_cmp_traj_i, loss_traj_i,
                        ) = integrate_with_weights(current_weights, y_eff_updated, v_traj_prev, skip_currents=True)

                        if _any_train:
                            new_weights = train_weights(current_weights, time_traj_i, v_traj_i)
                        else:
                            new_weights = current_weights
                        new_outputs = (
                            y_traj_i, y_next_i, v_pred_traj_i, time_traj_i,
                            v_traj_i, residual_traj_i, iter_traj_i,
                            i_net_traj_i, i_cmp_traj_i, loss_traj_i,
                        )
                        return new_outputs, new_weights, y_eff_updated, v_traj_i

                    def run_iterations(init_state):
                        """Run up to max_voltage_iters - 1 additional iterations."""
                        outputs, weights_init, y_eff_init, v_traj_init = init_state

                        def iter_body_with_convergence(i, carry):
                            curr_outputs, curr_weights, curr_y_eff, v_traj_prev, converged = carry

                            def do_iteration(_):
                                new_outputs, new_weights, new_y_eff, v_traj_new = voltage_iteration_body(
                                    i, (curr_outputs, curr_weights, curr_y_eff, v_traj_prev)
                                )
                                v_diff = jnp.max(jnp.abs(v_traj_new[-1] - v_traj_prev[-1]))
                                new_converged = v_diff <= voltage_tol
                                return (new_outputs, new_weights, new_y_eff, v_traj_new, new_converged)

                            def skip_iteration(_):
                                return (curr_outputs, curr_weights, curr_y_eff, v_traj_prev, converged)

                            return jax.lax.cond(converged, skip_iteration, do_iteration, None)

                        init_carry = (outputs, weights_init, y_eff_init, v_traj_init, jnp.array(False))
                        final_carry = jax.lax.fori_loop(
                            0, max_voltage_iters - 1,
                            iter_body_with_convergence,
                            init_carry,
                        )
                        final_outputs, final_weights, _, _, _ = final_carry
                        return final_outputs, final_weights

                    def skip_iterations(init_state):
                        return init_state[0], init_state[1]

                    initial_state = (
                        (
                            y_traj, y_next_base, v_pred_traj, time_traj,
                            v_traj, residual_traj, iter_traj,
                            i_net_traj, i_cmp_traj, loss_traj,
                        ),
                        updated_weights,
                        y_effective,
                        v_traj,
                    )

                    (
                        (
                            y_traj, y_next_base, v_pred_traj, time_traj,
                            v_traj, residual_traj, iter_traj,
                            i_net_traj, i_cmp_traj, loss_traj,
                        ),
                        weights_candidate,
                    ) = jax.lax.cond(
                        need_iteration, run_iterations, skip_iterations, initial_state,
                    )

                    # After multirate iterations, fill in current diagnostics
                    def _fill_diagnostics(_):
                        (swv, _, _, _, inet, icmp, _) = jax.vmap(solve_currents)(y_traj)
                        return swv, inet, icmp

                    def _keep_diagnostics(_):
                        return y_traj, i_net_traj, i_cmp_traj

                    y_traj, i_net_traj, i_cmp_traj = jax.lax.cond(
                        need_iteration, _fill_diagnostics, _keep_diagnostics, operand=None,
                    )

                    weights_out = weights_candidate
                else:
                    # No training and no multirate: first pass is final
                    weights_out = updated_weights

            has_post_updates = jnp.any(mask) | jnp.any(mask_net)

            def _clamp_voltage(v_state: Array) -> Array:
                v_mag = v_state[:, 0]
                v_ang = v_state[:, 1]
                v_mag_clamped = jnp.clip(v_mag, scan_inputs.voltage_clamp_min, scan_inputs.voltage_clamp_max)
                return jnp.stack([v_mag_clamped, v_ang], axis=-1)

            def _inject_voltage_and_clip_state(y_state: Array, v_state: Array) -> Array:
                v_expanded = jnp.broadcast_to(v_state[:, None, :], y_state[:, :, -2:].shape)
                y_state = y_state.at[:, :, -2:].set(v_expanded)
                return jnp.clip(y_state, -scan_inputs.max_state_value, scan_inputs.max_state_value)

            def _collect_terminal_metrics(net_state, y_state: Array, v_state: Array, residual_state: Array):
                i_nr_state, i_ni_state = net_state.calculate_currents_network(v_state)
                i_cr_state, i_ci_state = net_state.calculate_currents_components(y_state)
                i_net_state = jnp.stack([i_nr_state, i_ni_state], axis=-1)
                i_cmp_state = jnp.stack([i_cr_state, i_ci_state], axis=-1)
                return i_net_state, i_cmp_state, jnp.linalg.norm(residual_state)

            def _finalize_step_state(net_state, res_state, y_state: Array, v_state: Array, residual_state: Array, iter_state: Array):
                v_state = _clamp_voltage(v_state)
                y_state = _inject_voltage_and_clip_state(y_state, v_state)
                i_net_state, i_cmp_state, loss_state = _collect_terminal_metrics(
                    net_state,
                    y_state,
                    v_state,
                    residual_state,
                )
                return (
                    y_state,
                    net_state,
                    res_state,
                    v_state,
                    residual_state,
                    iter_state,
                    i_net_state,
                    i_cmp_state,
                    loss_state,
                )

            def _post_update_and_solve(_: None):
                y_candidate = y_next_base.at[bus, comp, idx].add(delta * scale)
                net_candidate = net.with_updated_admittance(
                    net.G.at[n_i, n_j].add(d_g * net_scale),
                    net.B.at[n_i, n_j].add(d_b * net_scale),
                )
                res_candidate = eqx.tree_at(lambda r: r.network, res, net_candidate)
                v_candidate, residual_candidate, iter_candidate = res_candidate.solve_with_diagnostics(y_candidate)
                return _finalize_step_state(
                    net_candidate,
                    res_candidate,
                    y_candidate,
                    v_candidate,
                    residual_candidate,
                    iter_candidate,
                )

            def _reuse_last_trajectory(_: None):
                return (
                    y_next_base,
                    net,
                    res,
                    v_traj[-1],
                    residual_traj[-1],
                    iter_traj[-1],
                    i_net_traj[-1],
                    i_cmp_traj[-1],
                    loss_traj[-1],
                )

            (
                y_next,
                net_next,
                res_next,
                v_next,
                residual_next,
                iter_next,
                i_net_final,
                i_cmp_final,
                loss_final,
            ) = jax.lax.cond(
                has_post_updates,
                _post_update_and_solve,
                _reuse_last_trajectory,
                operand=None,
            )

            v_traj = v_traj.at[-1].set(v_next)
            residual_traj = residual_traj.at[-1].set(residual_next)
            iter_traj = iter_traj.at[-1].set(iter_next)
            y_traj = y_traj.at[-1].set(y_next)

            i_net_traj = i_net_traj.at[-1].set(i_net_final)
            i_cmp_traj = i_cmp_traj.at[-1].set(i_cmp_final)
            loss_traj = loss_traj.at[-1].set(loss_final)

            guard_updates = (
                guard_times_state,
                guard_trigger_mask_state,
                guard_triggered_state,
                guard_event_time_state,
            )

            def compute_guard(_: None):
                from .guards import _line_guard_crossing_times  # lazy: avoids circular import
                step_times = t + collocation * dt
                guard_times = _line_guard_crossing_times(
                    step_times,
                    v_traj,
                    guard_batch,
                    guard_enabled_arr,
                )
                masked = jnp.where(guard_enabled_arr, guard_times, jnp.inf)
                earliest = jnp.min(masked)
                triggered_now = jnp.isfinite(earliest)
                trigger_mask = (jnp.abs(masked - earliest) <= 1e-9) & jnp.isfinite(masked)
                guard_times_next = jnp.where(trigger_mask, earliest, guard_times_state)
                guard_trigger_mask_next = jnp.logical_or(guard_trigger_mask_state, trigger_mask)
                guard_event_time_next = jnp.minimum(guard_event_time_state, earliest)
                guard_triggered_next = guard_triggered_state | triggered_now
                return (
                    guard_times_next,
                    guard_trigger_mask_next,
                    guard_triggered_next,
                    guard_event_time_next,
                )

            # GPU OPTIMIZATION: Adaptive guard checking
            # Only check guards if voltages are changing or near events.
            # Reuse has_post_updates to avoid redundant mask reductions.
            if guard_active:
                # GPU OPTIMIZATION: Two-level conditional checking
                # Level 1: Don't check if guards already triggered.
                # Level 2: Don't check if system is in steady state.
                v_start = v_traj[0, :, 0]  # Initial voltage magnitudes
                v_end = v_traj[-1, :, 0]   # Final voltage magnitudes
                rapid_transient = jnp.max(jnp.abs(v_end - v_start)) > 1e-4
                should_check = has_post_updates | rapid_transient
                guard_updates = jax.lax.cond(
                    jnp.logical_not(guard_triggered_state) & should_check,
                    compute_guard,
                    lambda _: (
                        guard_times_state,
                        guard_trigger_mask_state,
                        guard_triggered_state,
                        guard_event_time_state,
                    ),
                    operand=None,
                )
            else:
                guard_updates = (
                    guard_times_state,
                    guard_trigger_mask_state,
                    guard_triggered_state,
                    guard_event_time_state,
                )

            history = (
                t + dt,
                y_traj,
                i_net_traj,
                i_cmp_traj,
                loss_traj,
                v_pred_traj,
                residual_traj,
                iter_traj,
                net_next.G,
                net_next.B,
            ) if record_history else None
            return (
                t + dt,
                y_next,
                net_next,
                res_next,
                weights_out,
                *guard_updates,
            ), history

        return jax.lax.cond(step_allowed, _advance, _skip, operand=None)

    # Single named per-timestep kernel: XLA compiles this once and `lax.scan`
    # reuses it for all macro-steps.
    scan_step_kernel = jax.named_call(step_fn, name="scan_timestep_kernel")

    (carry_final, hist) = jax.lax.scan(
        scan_step_kernel,
        (
            t_initial,
            ini_cond,
            network,
            residual,
            voltage_weights,
            guard_zero_times,
            guard_zero_mask,
            jnp.asarray(False),
            guard_zero_time,
        ),
        (
            dts,
            buses,
            comps,
            idxs,
            deltas,
            masks,
            ni,
            nj,
            dG,
            dB,
            masks_net,
            step_mask,
        ),
    )

    (
        t_final_val,
        y_final,
        net_final,
        res_final,
        weights_final,
        guard_times_final,
        guard_trigger_mask_final,
        guard_triggered_final,
        guard_event_time_final,
    ) = carry_final

    return (
        t_final_val,
        y_final,
        hist,
        net_final,
        weights_final,
        train_active_flag,
        guard_times_final,
        guard_trigger_mask_final,
        guard_event_time_final,
        guard_triggered_final,
    )
