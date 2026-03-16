"""Simulator class orchestrating JAX components and network.

Extracted from the monolithic ``__init__.py`` to reduce per-module
compile/import time and improve code organisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence, Union

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import equinox as eqx

from ..components import Component, ComponentSolution, pad_component_grid, solve_batch_same_component
from ..models import VoltageResidual
from ..network import Network

from .types import (
    _ScheduledEvent,
    _ComponentGroup,
    _FlatComponentIndices,
    _ScanInputs,
    _SlotSolverTable,
    _unit_collocation_positions,
)
from .scan import _scan_integration
from .guards import (
    GuardEvent,
    LineCurrentLimitGuard,
    _LineGuardBatch,
    _GuardExecutionPlan,
    _GuardLoopResult,
    _build_line_guard_batch,
    _chunk_guard_schedule,
    _detect_line_current_guard_crossings,
    _get_guard_executable,
    _pack_guard_mask,
    _run_guard_loop,
)

Array = jnp.ndarray


@dataclass
class Simulator:
    """High level simulator orchestrating JAX components and network.

    Coupling strategies
    -------------------
    The ``coupling_strategy`` parameter selects how the ODE integration and
    the voltage residual solve are coupled at each macro-step.  The choice
    trades accuracy for speed:

    ``"multirate"`` (default)
        Integrate components -> solve voltage -> re-integrate with updated
        voltage -> re-solve.  Number of passes controlled by
        ``multirate_iterations``.  Most accurate (~1e-5 p.u.), but each
        extra pass roughly doubles the integration work.

    ``"predictor_corrector"``
        Use linear extrapolation from the previous two voltage snapshots to
        *predict* the voltage at the new time.  Integrate components **once**
        with the predicted voltage, then solve the voltage residual **once**
        as a corrector.  No second integration pass.  Roughly 1.5-2x faster
        than multirate with 2 passes, with accuracy ~1e-4 p.u. for moderate
        disturbances.

    ``"simultaneous"``
        Embed a lightweight Newton voltage correction **inside** each RK
        sub-step.  The component ODE evaluation already sees an updated
        voltage at every stage, so no separate voltage solve pass is needed
        after the integration.  The fastest option for tightly coupled
        systems, but the inner Newton uses fewer iterations (2-3) and may
        be slightly less robust for severe faults.
    """

    network: Network
    components: Sequence[Component] | None = None
    verbose: bool = False
    voltage_residual_tol: float = 1e-12
    voltage_residual_max_iter: int = 50
    voltage_residual_throw_on_fail: bool = False
    voltage_residual_success_slack: float = 10.0
    voltage_residual_solver: str = "analytical"
    jacobian_refresh_rate: int = 1
    fusion_mode: bool = eqx.field(default=False, static=True)
    component_groups: list = eqx.field(init=False, static=True)
    coupling_strategy: str = "multirate"
    multirate_iterations: int = 1
    multirate_tol: float = 1e-8
    force_second_pass: bool = False
    max_residual_norm: float = 1e6
    max_state_value: float = 1e10
    voltage_clamp_min: float = 0.0
    voltage_clamp_max: float = 2.0
    current_mismatch_atol: float = 1e-6
    residual: VoltageResidual | None = None
    event_post_step: float = 1e-6
    schur_meta: dict | None = None
    event_times: list[float] = field(default_factory=list)
    event_occurred: list[bool] = field(default_factory=list)
    events_components: list[tuple[int, int, Sequence[int], Sequence[float], float, str]] = field(
        default_factory=list
    )
    network_event_times: list[float] = field(default_factory=list)
    network_event_occurred: list[bool] = field(default_factory=list)
    events_network: list[list[tuple[int, int, float, float]]] = field(default_factory=list)
    guard_events: list[GuardEvent] = field(default_factory=list)
    _line_guard_handles: list[LineCurrentLimitGuard] = field(default_factory=list)
    _line_guard_batch: _LineGuardBatch | None = None
    _line_guard_batch_dirty: bool = True
    guard_chunk_size: int = 16
    _component_schedule_base: int = 0
    _component_schedule_reserve: int = 0
    _network_schedule_base: int = 0
    _network_schedule_reserve: int = 0

    def __post_init__(self) -> None:  # pragma: no cover - simple wiring
        solver = self.voltage_residual_solver.lower()
        if solver not in {"newton", "chord", "broyden", "jfnewton", "schur", "schur_refresh", "analytical", "scan_newton"}:
            raise ValueError(
                "voltage_residual_solver must be 'newton', 'chord', 'broyden', "
                "'jfnewton', 'schur', 'schur_refresh', 'analytical', or 'scan_newton'"
            )
        object.__setattr__(self, "voltage_residual_solver", solver)
        object.__setattr__(
            self, "guard_chunk_size", max(1, int(self.guard_chunk_size))
        )

        from ..network import COUPLING_STRATEGIES
        cs = self.coupling_strategy.lower()
        if cs not in COUPLING_STRATEGIES:
            raise ValueError(
                f"coupling_strategy must be one of {COUPLING_STRATEGIES}, "
                f"got '{self.coupling_strategy}'"
            )
        object.__setattr__(self, "coupling_strategy", cs)

        if cs == "predictor_corrector":
            object.__setattr__(self, "force_second_pass", False)
            if self.multirate_iterations > 1:
                object.__setattr__(self, "multirate_iterations", 1)

        if solver in ("schur", "schur_refresh") and self.schur_meta is None:
            from ..models.voltage_residual import build_schur_meta_from_network
            n_buses = self.network.G.shape[0]
            num_blocks = max(2, min(8, n_buses // 4))
            schur_meta = build_schur_meta_from_network(
                self.network,
                slack_bus=0,
                num_blocks=num_blocks,
                sep_hops=0,
                seed=0,
            )
            object.__setattr__(self, "schur_meta", schur_meta)

        if self.components is None:
            self.components = self.network.components
            self.component_mask_tree = self.network._component_mask_tree
            self.component_mask = self.network._component_mask
        else:
            padded, mask_tree, mask_array = pad_component_grid(self.components)
            self.components = padded
            self.component_mask_tree = mask_tree
            self.component_mask = mask_array
        self._component_schedule_base = sum(len(entry[2]) for entry in self.events_components)
        self._network_schedule_base = sum(len(mods) for mods in self.events_network)
        self._component_schedule_reserve = sum(
            max(0, int(getattr(guard, "component_modifications_hint", 0)))
            for guard in self.guard_events
        )
        self._network_schedule_reserve = sum(
            max(0, int(getattr(guard, "network_modifications_hint", 0)))
            for guard in self.guard_events
        )
        self._line_guard_handles = [
            guard for guard in self.guard_events if isinstance(guard, LineCurrentLimitGuard)
        ]
        self._line_guard_batch = None
        self._line_guard_batch_dirty = True
        self.history: list[
            tuple[
                float, Array, Array, Array, float, Array, Array, Array, int, Array,
            ]
        ] = []
        self._history_state_refs: list[tuple[int, int]] = []

        groups_dict = {}
        for b, comps_bus in enumerate(self.components):
            for s, comp in enumerate(comps_bus):
                if not self.component_mask_tree[b][s]:
                    continue
                key = id(comp)
                if key not in groups_dict:
                    groups_dict[key] = {"comp": comp, "indices": []}
                groups_dict[key]["indices"].append((b, s))

        groups = list(groups_dict.values())
        object.__setattr__(self, "component_groups", groups)

        self._static_component_groups = self._build_static_component_groups()
        self._component_groups_tuple = ()

    def _build_static_component_groups(self) -> list[dict]:
        """Build component groups at init time for batched solving."""
        static_groups = []
        for group_dict in self.component_groups:
            comp = group_dict["comp"]
            indices = group_dict["indices"]
            bus_indices = [b for b, s in indices]
            slot_indices = [s for b, s in indices]
            static_groups.append({
                "comp": comp,
                "bus_indices": bus_indices,
                "slot_indices": slot_indices,
            })
        return static_groups

    def _build_slot_solver_table(
        self, points_per_step: int, voltage_models
    ) -> _SlotSolverTable:
        """Construct the flat slot solver table consumed by the scan."""

        def make_slot_solver(comp: Component, voltage_model):
            def _slot_step(
                comp: Component,
                voltage_model,
                points_per_step: int,
                state_slot: Array,
                v_local: Array,
                dt_val: float,
                active: Array,
                t_start: Array,
                weights_bus: Array,
            ):
                def solve_fn(
                    comp: Component,
                    state: Array,
                    dt_val: float,
                    t_start: Array,
                    voltage_model,
                    voltage_weights: Array,
                ) -> ComponentSolution:
                    return comp.solve(
                        state,
                        points_per_step,
                        dt_val,
                        start_time=t_start,
                        voltage_model=voltage_model,
                        voltage_weights=voltage_weights,
                    )

                def integrate(args):
                    st, v_loc, dt_inner, t_start_inner, weights_local = args
                    sol = solve_fn(comp, st, dt_inner, t_start_inner, voltage_model, weights_local)
                    ys = jnp.asarray(sol.ys, dtype=st.dtype)

                    if sol.voltages is None:
                        volt_shape = (ys.shape[0], v_loc.shape[-1])
                        volts = jnp.broadcast_to(v_loc, volt_shape)
                    else:
                        volts = jnp.asarray(sol.voltages, dtype=st.dtype)

                    traj = ys.at[:, -2:].set(volts)
                    final = traj[-1]
                    return traj, final, volts, jnp.asarray(sol.ts, dtype=st.dtype)

                def idle(args):
                    st, v_loc, dt_inner, t_start_inner, _weights_unused = args
                    max_len = st.shape[0]
                    st_final = st.at[-2:].set(v_loc)
                    traj = jnp.broadcast_to(st_final, (points_per_step, max_len))
                    volt_shape = (points_per_step, v_loc.shape[-1])
                    volts = jnp.broadcast_to(v_loc, volt_shape)
                    ts_idle = jnp.linspace(
                        t_start_inner,
                        t_start_inner + dt_inner,
                        points_per_step,
                        dtype=st.dtype,
                    )
                    return traj, st_final, volts, ts_idle

                operand_int = (state_slot, v_local, dt_val, t_start, weights_bus)
                pred = jnp.asarray(active)
                return jax.lax.cond(pred, integrate, idle, operand_int)

            return _slot_step

        slot_functions: list[Callable[..., tuple[Array, Array, Array, Array]]] = []
        index_rows: list[list[int]] = []

        for idx_bus, bus in enumerate(self.components):
            row: list[int] = []
            for comp in bus:
                slot_functions.append(make_slot_solver(comp, voltage_models[idx_bus]))
                row.append(len(slot_functions) - 1)
            index_rows.append(row)

        if index_rows:
            slot_indices = jnp.asarray(index_rows, dtype=jnp.int32)
        else:
            slot_indices = jnp.zeros((0, 0), dtype=jnp.int32)

        return _SlotSolverTable(slot_functions=tuple(slot_functions), slot_indices=slot_indices)

    def _get_branch_tables(self, points_per_step: int) -> _SlotSolverTable:
        """Construct solver tables for the current component grid."""
        voltage_models = self._extract_bus_voltage_functions()
        return self._build_slot_solver_table(points_per_step, voltage_models)

    def _prepare_scan_inputs(self) -> _ScanInputs:
        points_per_step = self.network.num_points_per_step
        voltage_models = self._extract_bus_voltage_functions()
        slot_table = self._build_slot_solver_table(points_per_step, voltage_models)

        def _is_trainable(model) -> bool:
            return (
                model is not None
                and hasattr(model, "solve_output_weights")
                and hasattr(model, "W_out")
            )

        train_mask_list = [_is_trainable(model) for model in voltage_models]

        weight_shape = next(
            (model.W_out.shape for model in voltage_models if _is_trainable(model)),
            (0, 0),
        )

        def make_weight(model):
            if not _is_trainable(model):
                return jnp.zeros(weight_shape, dtype=jnp.float64)
            return jnp.asarray(model.W_out, dtype=jnp.float64)

        voltage_weights = (
            jnp.stack([make_weight(model) for model in voltage_models], axis=0)
            if voltage_models
            else jnp.zeros((0,) + weight_shape, dtype=jnp.float64)
        )
        train_mask = jnp.asarray(train_mask_list, dtype=bool)

        def make_trainer(model):
            if not _is_trainable(model):
                return lambda operand: operand[3]

            def trainer(operand):
                times_bus, targets_bus, base_bus, _weights_bus = operand
                return model.solve_output_weights(times_bus, targets_bus, base_bus)

            return trainer

        trainer_branches = tuple(make_trainer(model) for model in voltage_models)
        any_train_present = bool(any(train_mask_list))

        groups: list[_ComponentGroup] = []
        all_bus_indices: list[int] = []
        all_slot_indices: list[int] = []
        flat_offset = 0

        for group_dict in self._static_component_groups:
            comp = group_dict["comp"]
            bus_indices = group_dict["bus_indices"]
            slot_indices = group_dict["slot_indices"]
            first_bus = bus_indices[0]
            vm = voltage_models[first_bus]
            bus_idx = tuple(bus_indices)
            slot_idx = tuple(slot_indices)
            flat_start = flat_offset
            flat_end = flat_offset + len(bus_indices)
            flat_offset = flat_end
            all_bus_indices.extend(bus_indices)
            all_slot_indices.extend(slot_indices)

            groups.append(
                _ComponentGroup(
                    comp=comp,
                    bus_idx=bus_idx,
                    slot_idx=slot_idx,
                    voltage_model=vm,
                    flat_start=flat_start,
                    flat_end=flat_end,
                )
            )

        groups_tuple: tuple[_ComponentGroup, ...] = tuple(groups)
        self._component_groups_tuple = groups_tuple

        total_instances = len(all_bus_indices)
        n_groups = len(groups)
        if total_instances > 0 and n_groups > 0:
            max_group_size = max(g.flat_end - g.flat_start for g in groups)
            padded_bus = np.zeros((n_groups, max_group_size), dtype=np.int32)
            padded_slot = np.zeros((n_groups, max_group_size), dtype=np.int32)
            masks = np.zeros((n_groups, max_group_size), dtype=bool)

            for g_idx, group in enumerate(groups):
                size = group.flat_end - group.flat_start
                start = group.flat_start
                padded_bus[g_idx, :size] = all_bus_indices[start:start + size]
                padded_slot[g_idx, :size] = all_slot_indices[start:start + size]
                masks[g_idx, :size] = True

            flat_indices = _FlatComponentIndices(
                bus_idx=jnp.array(all_bus_indices, dtype=jnp.int32),
                slot_idx=jnp.array(all_slot_indices, dtype=jnp.int32),
                total_instances=total_instances,
                max_group_size=max_group_size,
                n_groups=n_groups,
                padded_bus_idx=jnp.array(padded_bus, dtype=jnp.int32),
                padded_slot_idx=jnp.array(padded_slot, dtype=jnp.int32),
                group_masks=jnp.array(masks, dtype=bool),
            )
        else:
            flat_indices = None

        # Pre-stack ELM parameters for batched training (eliminates lax.switch)
        elm_W_hidden = None
        elm_B_hidden = None
        elm_activation = "rbf"
        elm_t_start = 0.0
        elm_t_final = 1.0
        elm_ridge = 0.0
        elm_input_dim = 1
        elm_hidden_dim = 8
        elm_output_dim = 2
        if any_train_present:
            # All trainable ELMs share the same architecture; stack their weights
            ref_model = next(m for m in voltage_models if _is_trainable(m))
            elm_activation = ref_model.activation
            elm_t_start = ref_model.t_start
            elm_t_final = ref_model.t_final
            elm_ridge = ref_model.ridge
            elm_input_dim = ref_model.input_dim
            elm_hidden_dim = ref_model.hidden_dim
            elm_output_dim = ref_model.output_dim
            W_list = []
            B_list = []
            for model in voltage_models:
                if _is_trainable(model):
                    W_list.append(jnp.asarray(model.W_hidden, dtype=jnp.float64))
                    B_list.append(jnp.asarray(model.B_hidden, dtype=jnp.float64) if model.B_hidden is not None else jnp.zeros(ref_model.hidden_dim, dtype=jnp.float64))
                else:
                    W_list.append(jnp.zeros_like(jnp.asarray(ref_model.W_hidden, dtype=jnp.float64)))
                    B_list.append(jnp.zeros(ref_model.hidden_dim, dtype=jnp.float64))
            elm_W_hidden = jnp.stack(W_list, axis=0)  # (n_buses, hidden_dim, input_dim)
            elm_B_hidden = jnp.stack(B_list, axis=0)  # (n_buses, hidden_dim)

        return _ScanInputs(
            slot_table=slot_table,
            trainer_branches=trainer_branches,
            voltage_models=tuple(voltage_models),
            voltage_weights=voltage_weights,
            train_mask=train_mask,
            any_train_present=any_train_present,
            flat_indices=flat_indices,
            force_second_pass=self.force_second_pass,
            max_voltage_iters=self.multirate_iterations,
            voltage_tol=self.multirate_tol,
            max_residual_norm=self.max_residual_norm,
            max_state_value=self.max_state_value,
            voltage_clamp_min=self.voltage_clamp_min,
            voltage_clamp_max=self.voltage_clamp_max,
            elm_W_hidden=elm_W_hidden,
            elm_B_hidden=elm_B_hidden,
            elm_activation=elm_activation,
            elm_t_start=elm_t_start,
            elm_t_final=elm_t_final,
            elm_ridge=elm_ridge,
            elm_input_dim=elm_input_dim,
            elm_hidden_dim=elm_hidden_dim,
            elm_output_dim=elm_output_dim,
        )

    def _build_voltage_residual(self, network: Network, ini_states: Array | None = None) -> VoltageResidual:
        if self.residual is not None:
            return self.residual

        return VoltageResidual(
            network,
            tol=self.voltage_residual_tol,
            max_iter=self.voltage_residual_max_iter,
            solver=self.voltage_residual_solver,
            throw_on_fail=self.voltage_residual_throw_on_fail,
            success_slack=self.voltage_residual_success_slack,
            schur_meta=self.schur_meta,
            jacobian_refresh_rate=self.jacobian_refresh_rate,
        )

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------
    def add_event_component(
        self,
        bus_idx: int,
        indices: Union[int, Sequence[int]],
        deltas: Union[float, Sequence[float]],
        T_event: float,
        event_type: str = "step",
        comp_idx: int = 0,
    ) -> None:
        """Register a hard step event on a component."""

        if event_type != "step":
            raise ValueError("Only hard 'step' events are supported in JAX simulator")
        if not (0 <= bus_idx < len(self.components)):
            raise IndexError(f"Bus index {bus_idx} out of range")

        if isinstance(indices, int):
            indices = [indices]
        if isinstance(deltas, (float, int)):
            deltas = [float(deltas)]
        if len(indices) != len(deltas):
            raise ValueError("indices and deltas must have the same length")

        self.event_times.append(float(T_event))
        self.event_occurred.append(False)
        self.events_components.append(
            (bus_idx, int(comp_idx), list(indices), list(deltas), float(T_event), event_type)
        )
        self._component_schedule_base += len(indices)

    def add_step_event(
        self,
        bus_idx: int,
        indices: Union[int, Sequence[int]],
        deltas: Union[float, Sequence[float]],
        T_event: float,
        comp_idx: int = 0,
    ) -> None:
        """Convenience alias for :meth:`add_event_component`."""
        self.add_event_component(
            bus_idx, indices, deltas, T_event, event_type="step", comp_idx=comp_idx
        )

    # ------------------------------------------------------------------
    # Network events
    # ------------------------------------------------------------------
    def _register_network_event(
        self,
        mods: list[tuple[int, int, float, float]],
        T_event: float,
        *,
        consume_reserve: int = 0,
    ) -> None:
        self.network_event_times.append(float(T_event))
        self.network_event_occurred.append(False)
        self.events_network.append(mods)
        self._network_schedule_base += len(mods)
        if consume_reserve > 0:
            used = min(len(mods), int(consume_reserve))
            self._network_schedule_reserve = max(0, self._network_schedule_reserve - used)

    def add_line_outage(
        self, bus_i: int, bus_j: int, T_event: float, *, consume_reserve: int = 0
    ) -> None:
        """Schedule an outage of the line connecting ``bus_i`` and ``bus_j``."""
        g_ij = float(self.network.G[bus_i, bus_j])
        b_ij = float(self.network.B[bus_i, bus_j])
        if abs(g_ij) < 1e-9 and abs(b_ij) < 1e-9:
            raise ValueError(
                f"No line between buses {bus_i} and {bus_j}; cannot schedule outage"
            )
        mods = [
            (bus_i, bus_i, g_ij, b_ij),
            (bus_j, bus_j, g_ij, b_ij),
            (bus_i, bus_j, -g_ij, -b_ij),
            (bus_j, bus_i, -g_ij, -b_ij),
        ]
        self._register_network_event(mods, T_event, consume_reserve=consume_reserve)

    def add_bus_short_circuit(
        self, bus_idx: int, g_fault: float, b_fault: float, T_event: float
    ) -> None:
        """Add a shunt admittance at ``bus_idx`` to model a fault."""
        mods = [(bus_idx, bus_idx, float(g_fault), float(b_fault))]
        self._register_network_event(mods, T_event, consume_reserve=0)

    def add_guard(self, guard: GuardEvent) -> GuardEvent:
        """Register a guard event that may schedule future network actions."""
        self.guard_events.append(guard)
        if guard.component_modifications_hint:
            self._component_schedule_reserve += int(guard.component_modifications_hint)
        if guard.network_modifications_hint:
            self._network_schedule_reserve += int(guard.network_modifications_hint)
        if isinstance(guard, LineCurrentLimitGuard):
            self._line_guard_handles.append(guard)
            self._mark_line_guard_batch_dirty()
        return guard

    def add_line_current_limit_guard(
        self, bus_i: int, bus_j: int, limit: float, *, name: str | None = None
    ) -> GuardEvent:
        """Install a guard that opens the line when its current exceeds ``limit``."""
        guard_name = name or f"line-limit-{bus_i}-{bus_j}"
        guard = LineCurrentLimitGuard(guard_name, bus_i, bus_j, limit)
        return self.add_guard(guard)

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def prepare_events(
        self, t_final: float, num_points: int, *, t_start: float = 0.0
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        """Pre-compute step sizes and schedules for component and network events."""

        if t_final < t_start:
            raise ValueError(
                "t_final must be greater than or equal to t_start when preparing events"
            )

        total_steps = max(num_points - 1, 0)

        if self.event_occurred:
            self.event_occurred = [False] * len(self.event_occurred)
        if self.network_event_occurred:
            self.network_event_occurred = [False] * len(self.network_event_occurred)

        horizon = max(t_final - t_start, 0.0)

        if total_steps == 0:
            zero = jnp.zeros((0,), dtype=jnp.float64)
            zero_int = jnp.zeros((0, 1), dtype=jnp.int32)
            zero_float = jnp.zeros((0, 1), dtype=jnp.float64)
            zero_bool = jnp.zeros((0, 1), dtype=bool)
            return (
                zero, zero_int, zero_int, zero_int, zero_float, zero_bool,
                zero_int, zero_int, zero_float, zero_float, zero_bool,
            )

        t = 0.0
        segments: list[float] = []
        events_schedule: list[list[tuple[int, int, int, float]]] = []
        network_schedule: list[list[tuple[int, int, float, float]]] = []
        eps = 1e-12

        scheduled_events: list[_ScheduledEvent] = []
        for idx_ev, (_b, _c, _indices, _deltas, T_event, _kind) in enumerate(
            self.events_components
        ):
            if self.event_occurred[idx_ev]:
                continue
            rel_time = float(T_event) - t_start
            if rel_time < -eps or rel_time > horizon + eps:
                continue
            scheduled_events.append(_ScheduledEvent(max(0.0, rel_time), "comp", idx_ev))
        for idx_ev, _mods in enumerate(self.events_network):
            if self.network_event_occurred[idx_ev]:
                continue
            rel_time = float(self.network_event_times[idx_ev]) - t_start
            if rel_time < -eps or rel_time > horizon + eps:
                continue
            scheduled_events.append(_ScheduledEvent(max(0.0, rel_time), "net", idx_ev))
        scheduled_events.sort(key=lambda item: item.time)
        event_cursor = 0
        n_events = len(scheduled_events)

        while len(segments) < total_steps and t < horizon - eps:
            remaining_steps = total_steps - len(segments)
            if remaining_steps <= 0:
                break
            remaining = horizon - t
            base_step = remaining / remaining_steps
            base_chunk = min(base_step, remaining)
            step_chunk = base_chunk
            ev_flat: list[tuple[int, int, int, float]] = []
            ev_net: list[tuple[int, int, float, float]] = []
            while event_cursor < n_events and scheduled_events[event_cursor].time < t - eps:
                event_cursor += 1

            upcoming_event_time = None
            if event_cursor < n_events:
                candidate_time = scheduled_events[event_cursor].time
                if candidate_time <= (t + step_chunk + eps):
                    upcoming_event_time = candidate_time
                    step_chunk = min(step_chunk, max(0.0, candidate_time - t))

                    apply_cursor = event_cursor
                    while (
                        apply_cursor < n_events
                        and abs(scheduled_events[apply_cursor].time - candidate_time) <= eps
                    ):
                        event = scheduled_events[apply_cursor]
                        if event.kind == "comp":
                            self.event_occurred[event.index] = True
                            bus_idx, comp_idx, indices, deltas, _, _ = self.events_components[
                                event.index
                            ]
                            for idx, dlt in zip(indices, deltas):
                                ev_flat.append((bus_idx, comp_idx, idx, dlt))
                        else:
                            self.network_event_occurred[event.index] = True
                            for mod in self.events_network[event.index]:
                                ev_net.append(mod)
                        apply_cursor += 1

                    event_cursor = apply_cursor
            segments.append(step_chunk)
            events_schedule.append(ev_flat)
            network_schedule.append(ev_net)
            t += step_chunk

            if upcoming_event_time is not None:
                leftover = max(0.0, base_chunk - step_chunk)
                if leftover > eps:
                    remaining_slots = total_steps - len(segments)
                    if remaining_slots <= 0:
                        segments[-1] += leftover
                        t += leftover
                        continue

                    can_split = (
                        remaining_slots >= 2
                        or leftover <= self.event_post_step + eps
                    )
                    if can_split:
                        post_event_step = min(leftover, self.event_post_step)
                        if post_event_step > eps:
                            segments.append(post_event_step)
                            events_schedule.append([])
                            network_schedule.append([])
                            t += post_event_step
                            leftover -= post_event_step
                            remaining_slots -= 1

                    if leftover > eps:
                        if remaining_slots > 0:
                            segments.append(leftover)
                            events_schedule.append([])
                            network_schedule.append([])
                            t += leftover
                        else:
                            segments[-1] += leftover
                            t += leftover

        remaining_steps = total_steps - len(segments)
        if remaining_steps > 0:
            remaining_time = max(horizon - t, 0.0)
            if remaining_steps == 1:
                filler = [remaining_time]
            else:
                base = remaining_time / remaining_steps if remaining_steps else 0.0
                filler = [base] * remaining_steps
                cumulative = base * (remaining_steps - 1)
                filler[-1] = max(0.0, remaining_time - cumulative)
            for dt_fill in filler:
                segments.append(dt_fill)
                events_schedule.append([])
                network_schedule.append([])
                t += dt_fill

        n_steps = len(segments)
        dts = jnp.asarray(segments)

        comp_capacity = self._component_schedule_base + self._component_schedule_reserve
        max_events = max((len(ev) for ev in events_schedule), default=0)
        max_events = max(max_events, comp_capacity)
        if max_events <= 0:
            max_events = 1
        buses_np = np.zeros((n_steps, max_events), dtype=np.int32)
        comps_np = np.zeros((n_steps, max_events), dtype=np.int32)
        idxs_np = np.zeros((n_steps, max_events), dtype=np.int32)
        deltas_np = np.zeros((n_steps, max_events), dtype=np.float64)
        masks_np = np.zeros((n_steps, max_events), dtype=bool)
        for i, evs in enumerate(events_schedule):
            for j, (b, c, idx, dlt) in enumerate(evs):
                buses_np[i, j] = b
                comps_np[i, j] = c
                idxs_np[i, j] = idx
                deltas_np[i, j] = dlt
                masks_np[i, j] = True

        net_capacity = self._network_schedule_base + self._network_schedule_reserve
        max_net = max((len(ev) for ev in network_schedule), default=0)
        max_net = max(max_net, net_capacity)
        if max_net <= 0:
            max_net = 1
        ni_np = np.zeros((n_steps, max_net), dtype=np.int32)
        nj_np = np.zeros((n_steps, max_net), dtype=np.int32)
        dG_np = np.zeros((n_steps, max_net), dtype=np.float64)
        dB_np = np.zeros((n_steps, max_net), dtype=np.float64)
        masks_net_np = np.zeros((n_steps, max_net), dtype=bool)
        for i, evs in enumerate(network_schedule):
            for j, (ii, jj, g, b) in enumerate(evs):
                ni_np[i, j] = ii
                nj_np[i, j] = jj
                dG_np[i, j] = g
                dB_np[i, j] = b
                masks_net_np[i, j] = True

        return (
            dts,
            jnp.asarray(buses_np),
            jnp.asarray(comps_np),
            jnp.asarray(idxs_np),
            jnp.asarray(deltas_np),
            jnp.asarray(masks_np),
            jnp.asarray(ni_np),
            jnp.asarray(nj_np),
            jnp.asarray(dG_np),
            jnp.asarray(dB_np),
            jnp.asarray(masks_net_np),
        )

    def _run_scan(
        self,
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
        t_final: float,
        num_points: int,
        *,
        step_mask: Array | None = None,
        t_initial: float = 0.0,
        export_results: bool = True,
        record_history: bool | None = None,
    ):
        """Pure functional core of :meth:`run` returning arrays only."""

        record_history = export_results if record_history is None else record_history

        step_mask_array = (
            jnp.asarray(step_mask, dtype=bool)
            if step_mask is not None
            else jnp.ones(dts.shape, dtype=bool)
        )

        scan_inputs = self._prepare_scan_inputs()
        residual = self._build_voltage_residual(self.network, ini_cond)

        (
            t_final_val,
            y_final,
            hist,
            net_final,
            weights_final,
            train_active_flag,
            _guard_times_unused,
            _guard_trigger_mask_unused,
            _guard_event_time_unused,
            _guard_triggered_unused,
        ) = _scan_integration(
            ini_cond,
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
            step_mask_array,
            self.component_mask,
            scan_inputs,
            self._component_groups_tuple,
            self.network,
            residual,
            jnp.asarray(t_initial, dtype=jnp.float64),
            record_history=record_history,
        )

        history_out = hist if record_history else None
        voltage_models_out = scan_inputs.voltage_models if export_results else None
        weights_out = weights_final if export_results else None

        return (
            t_final_val,
            y_final,
            history_out,
            net_final,
            voltage_models_out,
            weights_out,
            train_active_flag,
        )

    def _process_history(
        self,
        t_final_val: Array,
        y_final: Array,
        hist: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> None:
        """Convert scan outputs into Python objects and store diagnostics."""

        hist_arrays = [np.array(x) for x in hist]
        if len(hist_arrays) == 10:
            (
                t_hist,
                y_hist,
                in_hist,
                ic_hist,
                _loss_hist,
                v_pred_hist,
                residual_hist,
                iter_hist,
                G_hist,
                B_hist,
            ) = hist_arrays
        elif len(hist_arrays) == 7:
            t_hist, y_hist, in_hist, ic_hist, _loss_hist, G_hist, B_hist = hist_arrays
            residual_shape = in_hist.shape
            residual_hist = np.zeros(residual_shape, dtype=in_hist.dtype)
            iter_hist = np.zeros(residual_shape[:2], dtype=float)
            mask = np.asarray(self.component_mask, dtype=float)
            v_pred_hist = np.zeros((0, mask.shape[0], mask.shape[1], 2), dtype=float)
        else:
            raise ValueError(
                "Unexpected history tuple length; expected 7 or 10 entries, "
                f"received {len(hist_arrays)}"
            )
        n_steps = t_hist.shape[0]

        times: list[float] = [0.0]
        state_refs: list[tuple[int, int]] = [(0, 0)]
        if G_hist.size:
            G_series: list[np.ndarray] = [G_hist[0]]
            B_series: list[np.ndarray] = [B_hist[0]]
        else:
            base_G = np.array(self.network.G)
            base_B = np.array(self.network.B)
            G_series = [base_G]
            B_series = [base_B]

        event_boundaries = []
        if getattr(self, "event_times", None):
            event_boundaries.extend(self.event_times)
        if getattr(self, "network_event_times", None):
            event_boundaries.extend(self.network_event_times)
        event_set = sorted({float(t) for t in event_boundaries if t is not None})
        tol = 1e-9

        for i in range(n_steps):
            t_next = float(t_hist[i])
            use_post_event = False
            if event_set:
                for evt in event_set:
                    if abs(t_next - evt) <= tol:
                        if i + 1 < y_hist.shape[0]:
                            use_post_event = True
                        break

            times.append(t_next)
            if use_post_event:
                hist_idx = i + 1
                sample_idx = 0
                if G_hist.size:
                    G_sample = G_hist[i + 1]
                    B_sample = B_hist[i + 1]
                else:
                    G_sample = base_G
                    B_sample = base_B
            else:
                hist_idx = i
                sample_idx = -1
                if G_hist.size:
                    G_sample = G_hist[i]
                    B_sample = B_hist[i]
                else:
                    G_sample = base_G
                    B_sample = base_B

            state_refs.append((hist_idx, sample_idx))
            G_series.append(np.array(G_sample))
            B_series.append(np.array(B_sample))

        entry_count = len(times)
        state_shape = y_hist.shape[2:]
        current_shape = in_hist.shape[2:]
        residual_shape_local = residual_hist.shape[1:]
        g_shape = G_hist.shape[1:]

        times_arr = np.empty((entry_count,), dtype=float)
        states_arr = np.empty((entry_count,) + state_shape, dtype=y_hist.dtype)
        i_net_arr = np.empty((entry_count,) + current_shape, dtype=in_hist.dtype)
        i_cmp_arr = np.empty((entry_count,) + current_shape, dtype=ic_hist.dtype)
        losses_arr = np.empty((entry_count,), dtype=float)
        g_arr = np.empty((entry_count,) + g_shape, dtype=G_hist.dtype if G_hist.size else float)
        b_arr = np.empty((entry_count,) + g_shape, dtype=B_hist.dtype if B_hist.size else float)
        residual_arr = np.empty((entry_count,) + residual_shape_local, dtype=residual_hist.dtype)
        iter_counts = np.empty((entry_count,), dtype=int)

        mask_array = np.array(self.component_mask, dtype=float)
        mask_counts = np.maximum(mask_array.sum(axis=1, keepdims=True), 1.0)
        mask_weights = mask_array / mask_counts
        pred_count = v_pred_hist.shape[0]

        pred_entries: list[np.ndarray] = [
            np.zeros((0, mask_array.shape[0], 2), dtype=float) for _ in range(entry_count)
        ]

        for step_idx, (t_sample, state_ref, G_step, B_step) in enumerate(
            zip(times, state_refs, G_series, B_series)
        ):
            traj_idx, sample_idx_val = state_ref
            traj_states = y_hist[traj_idx]
            traj_len = traj_states.shape[0]
            if traj_len == 0:
                raise ValueError("Empty trajectory slice encountered in simulation history")
            sample_sel = sample_idx_val
            if sample_sel < 0:
                sample_sel = traj_len + sample_sel
            sample_sel = max(0, min(traj_len - 1, sample_sel))

            residual_traj_step = residual_hist[traj_idx]
            iter_traj_step = iter_hist[traj_idx]

            state_full = traj_states[sample_sel]
            delta_currents = residual_traj_step[sample_sel]
            newton_count = int(iter_traj_step[sample_sel])

            i_net = in_hist[traj_idx][sample_sel]
            i_cmp = ic_hist[traj_idx][sample_sel]
            loss_val = float(np.linalg.norm(delta_currents))

            if pred_count == 0:
                pred_traj_step = np.zeros(
                    (0, mask_array.shape[0], mask_array.shape[1], 2), dtype=float
                )
            else:
                pred_idx = min(traj_idx, pred_count - 1)
                pred_traj_step = v_pred_hist[pred_idx]
            if pred_traj_step.ndim:
                pred_bus_traj = np.einsum(
                    "t b c d, b c -> t b d",
                    pred_traj_step,
                    mask_weights,
                )
            else:
                pred_bus_traj = np.zeros((0, mask_weights.shape[0], 2))
            times_arr[step_idx] = float(t_sample)
            states_arr[step_idx] = state_full
            i_net_arr[step_idx] = i_net
            i_cmp_arr[step_idx] = i_cmp
            losses_arr[step_idx] = loss_val
            g_arr[step_idx] = G_step
            b_arr[step_idx] = B_step
            residual_arr[step_idx] = residual_traj_step
            iter_counts[step_idx] = int(newton_count)
            pred_entries[step_idx] = pred_bus_traj

        if entry_count:
            times_arr[-1] = float(t_final_val)

        self.history = [
            (
                times_arr[idx],
                states_arr[idx],
                i_net_arr[idx],
                i_cmp_arr[idx],
                losses_arr[idx],
                g_arr[idx],
                b_arr[idx],
                residual_arr[idx],
                iter_counts[idx],
                pred_entries[idx],
            )
            for idx in range(entry_count)
        ]
        self._history_state_refs = list(state_refs)

        if self.verbose:
            for step_idx, entry in enumerate(self.history):
                t_entry = entry[0]
                l_val = float(entry[4])
                residual_traj = entry[7]
                iter_count = int(entry[8])
                if residual_traj.ndim == 3 and residual_traj.size:
                    traj_len_v = residual_traj.shape[0]
                    ref_idx = 0
                    if step_idx < len(self._history_state_refs):
                        ref_idx = self._history_state_refs[step_idx][1]
                    if ref_idx < 0:
                        ref_idx = traj_len_v + ref_idx
                    ref_idx = max(0, min(traj_len_v - 1, ref_idx))
                    mismatch = residual_traj[ref_idx]
                else:
                    mismatch = residual_traj if residual_traj.ndim == 2 else np.zeros(
                        (self.component_mask.shape[0], 2),
                        dtype=float,
                    )
                mismatch_str = ", ".join(
                    f"bus {bus_idx}: \u0394Ir={float(delta[0]):+.3e}, \u0394Ii={float(delta[1]):+.3e}"
                    for bus_idx, delta in enumerate(mismatch)
                )
                print(
                    f"step={step_idx:03d} t={t_entry:.6f} loss={l_val:.6e} "
                    f"iters={iter_count} [{mismatch_str}]"
                )

    def _check_current_mismatch(self, atol: float = 1e-6) -> None:
        """Validate that network and component currents agree per step."""
        for step, (t, _y, i_net, i_cmp, *_rest) in enumerate(self.history):
            err = np.linalg.norm(i_net - i_cmp)
            if self.verbose:
                print(f"step={step}, t={t:.4f}, current mismatch={err:.6e}")
            if err > atol:
                raise ValueError(
                    f"Current mismatch at step {step} (t={t}): {err}"
                )

    def _update_voltage_functions(self, voltage_models, weights_final: Array) -> None:
        """Propagate the trained voltage networks back into the components."""
        if weights_final.size == 0 or not voltage_models:
            return

        updated_models = []
        for idx, model in enumerate(voltage_models):
            if model is None:
                updated_models.append(None)
                continue
            new_model = eqx.tree_at(
                lambda m: m.W_out,
                model,
                jnp.asarray(weights_final[idx]),
            )
            updated_models.append(new_model)

        new_components: list[tuple[Component, ...]] = []
        for bus_idx, comps in enumerate(self.network.components):
            model = updated_models[bus_idx]
            comps_bus = list(comps)
            if model is not None:
                for comp_idx, active in enumerate(self.component_mask[bus_idx]):
                    if not bool(active):
                        continue
                    comps_bus[comp_idx] = eqx.tree_at(
                        lambda c: c.voltage_fn, comps_bus[comp_idx], model
                    )
            new_components.append(tuple(comps_bus))

        new_components_tuple = tuple(new_components)
        self.network = eqx.tree_at(
            lambda n: n.components, self.network, new_components_tuple
        )
        self.components = new_components_tuple
        self.component_mask_tree = self.network._component_mask_tree
        self.component_mask = self.network._component_mask

    def voltage_prediction_gap(self) -> np.ndarray:
        """Return per-step RPNN voltage error relative to residual solves."""
        gaps: list[np.ndarray] = []
        for entry in self.history:
            state = entry[1]
            predictions = entry[9]
            if predictions.size == 0:
                gaps.append(np.zeros((state.shape[0], 2), dtype=float))
                continue
            solved = state[:, 0, -2:]
            pred_final = predictions[-1]
            gaps.append(np.asarray(pred_final - solved, dtype=float))
        return np.stack(gaps, axis=0) if gaps else np.zeros((0, 0, 2), dtype=float)

    def _extract_bus_voltage_functions(self) -> list[Callable[[Array, Array], Array] | None]:
        """Return the voltage residual networks associated with each bus."""
        bus_voltage_fns: list[Callable[[Array, Array], Array] | None] = []
        for bus_idx, comps in enumerate(self.components):
            mask_row = self.component_mask_tree[bus_idx]
            fn: Callable[[Array, Array], Array] | None = None
            for comp, active in zip(comps, mask_row):
                if not bool(active):
                    continue
                candidate = getattr(comp, "voltage_fn", None)
                if candidate is None:
                    continue
                if hasattr(candidate, "solve_output_weights") and hasattr(
                    candidate, "W_out"
                ):
                    fn = candidate
                    break
            bus_voltage_fns.append(fn)
        return bus_voltage_fns

    @staticmethod
    def _extract_voltage_trajectory(
        t_hist: np.ndarray, y_hist: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if t_hist.size == 0 or y_hist.size == 0:
            return np.zeros((0,), dtype=float), np.zeros((0, 0, 2), dtype=float)

        n_steps = t_hist.shape[0]
        points_per_step = y_hist.shape[1]
        collocation = _unit_collocation_positions(points_per_step)

        times: list[np.ndarray] = []
        voltages: list[np.ndarray] = []
        t_prev = 0.0
        for step_idx in range(n_steps):
            t_curr = float(t_hist[step_idx])
            dt = t_curr - t_prev
            step_times = t_prev + collocation * dt if dt else np.full_like(collocation, t_prev)
            states = y_hist[step_idx]
            volt_step = states[:, :, 0, -2:]
            times.append(step_times)
            voltages.append(volt_step)
            t_prev = t_curr

        time_vec = np.concatenate(times)
        volt_arr = np.concatenate(voltages)
        return time_vec, volt_arr

    @staticmethod
    def _history_to_numpy(
        hist: tuple[Array, ...]
    ) -> tuple[np.ndarray, ...]:
        return tuple(np.asarray(entry) for entry in hist)

    def _mark_line_guard_batch_dirty(self) -> None:
        self._line_guard_batch_dirty = True

    def _ensure_line_guard_batch(self) -> _LineGuardBatch | None:
        if not self._line_guard_handles:
            self._line_guard_batch = None
            self._line_guard_batch_dirty = False
            return None

        if self._line_guard_batch_dirty or self._line_guard_batch is None:
            self._line_guard_batch = _build_line_guard_batch(
                self.network, self._line_guard_handles
            )
            self._line_guard_batch_dirty = False
        return self._line_guard_batch

    def _detect_guard_crossings(
        self, times_abs: np.ndarray, volt_rel: np.ndarray
    ) -> list[tuple[float, GuardEvent]]:
        """Evaluate all guard conditions using a shared voltage trajectory."""
        if not self.guard_events:
            return []

        events: list[tuple[float, GuardEvent]] = []
        batch = self._ensure_line_guard_batch()
        if batch is not None:
            mask = np.asarray([not guard.triggered for guard in self._line_guard_handles], dtype=bool)
            events.extend(
                _detect_line_current_guard_crossings(
                    times_abs,
                    volt_rel,
                    self.network,
                    self._line_guard_handles,
                    batch=batch,
                    mask=mask,
                )
            )

        for guard in self.guard_events:
            if guard.triggered or isinstance(guard, LineCurrentLimitGuard):
                continue
            event_time = guard.detect(times_abs, volt_rel, self.network)
            if event_time is not None:
                events.append((float(event_time), guard))

        return events

    def _build_guard_execution_plan(
        self, t_final: float, num_points: int
    ) -> _GuardExecutionPlan | None:
        """Return the static guard-loop inputs if a compiled run is possible."""
        if not self.guard_events:
            return None
        if any(not isinstance(guard, LineCurrentLimitGuard) for guard in self.guard_events):
            return None

        guard_batch = self._ensure_line_guard_batch()
        if guard_batch is None or guard_batch.size == 0:
            return None

        schedule = self.prepare_events(t_final, num_points, t_start=0.0)
        (
            schedule_chunked,
            step_mask,
            chunk_offsets,
            chunk_lengths,
            total_steps,
        ) = _chunk_guard_schedule(schedule, self.guard_chunk_size)
        scan_inputs = self._prepare_scan_inputs()
        guard_mask = jnp.asarray(
            [not guard.triggered for guard in self._line_guard_handles], dtype=bool
        )
        guard_mask_words = _pack_guard_mask(guard_mask)
        collocation = jnp.asarray(
            _unit_collocation_positions(self.network.num_points_per_step),
            dtype=jnp.float64,
        )
        residual = self._build_voltage_residual(self.network)
        return _GuardExecutionPlan(
            schedule=schedule_chunked,
            step_mask=step_mask,
            chunk_offsets=chunk_offsets,
            chunk_lengths=chunk_lengths,
            total_steps=total_steps,
            chunk_size=self.guard_chunk_size,
            component_mask=self.component_mask,
            scan_inputs=scan_inputs,
            component_groups=self._component_groups_tuple,
            network=self.network,
            residual=residual,
            guard_batch=guard_batch,
            guard_mask_words=guard_mask_words,
            guard_count=int(guard_mask.shape[0]),
            max_guard_iters=max(1, guard_batch.size + 1),
            collocation=collocation,
            t_final=float(t_final),
        )

    @staticmethod
    def _slice_history(
        hist: tuple[np.ndarray, ...], n_steps: int
    ) -> tuple[np.ndarray, ...]:
        if n_steps <= 0:
            return tuple(entry[:0] for entry in hist)
        total_steps = hist[0].shape[0]
        if n_steps >= total_steps:
            return hist
        return tuple(entry[:n_steps] for entry in hist)

    @staticmethod
    def _filter_history_by_mask(
        hist: tuple[np.ndarray, ...], mask: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        if mask.ndim != 1:
            raise ValueError("step mask must be a 1-D array")
        if not hist:
            return hist
        if mask.size == 0:
            return tuple(entry[:0] for entry in hist)
        active_idx = np.nonzero(mask)[0]
        if active_idx.size == mask.size:
            return hist
        if not active_idx.size:
            return tuple(entry[:0] for entry in hist)
        return tuple(
            entry[active_idx]
            if entry.shape and entry.shape[0] == mask.size
            else entry
            for entry in hist
        )

    @staticmethod
    def _pad_segment_schedule(
        schedule: tuple[Array, ...], total_steps: int, offset: int
    ) -> tuple[Array, ...]:
        if total_steps < 0:
            raise ValueError("total_steps must be non-negative")
        (dts, buses, comps, idxs, deltas, masks, ni, nj, dG, dB, masks_net) = schedule
        seg_steps = int(dts.shape[0])

        def _pad(arr: Array, fill_value: float = 0.0) -> Array:
            pad_shape = (total_steps,) + arr.shape[1:]
            padded = jnp.zeros(pad_shape, dtype=arr.dtype)
            if seg_steps > 0:
                padded = padded.at[offset: offset + seg_steps].set(arr)
            return padded

        step_mask = jnp.zeros((total_steps,), dtype=bool)
        if seg_steps > 0:
            step_mask = step_mask.at[offset: offset + seg_steps].set(True)

        return (
            _pad(dts), _pad(buses), _pad(comps), _pad(idxs), _pad(deltas),
            _pad(masks), _pad(ni), _pad(nj), _pad(dG), _pad(dB),
            _pad(masks_net), step_mask,
        )

    @staticmethod
    def _merge_history_segments(
        segments: list[tuple[float, tuple[np.ndarray, ...]]]
    ) -> tuple[Array, ...]:
        if not segments:
            zero = jnp.zeros((0,), dtype=jnp.float64)
            zero_float = jnp.zeros((0, 0), dtype=jnp.float64)
            return (
                zero, zero_float, zero_float, zero_float, zero,
                zero_float, zero_float, zero_float, zero_float, zero_float,
            )

        tuple_len = len(segments[0][1])
        stacks: list[list[np.ndarray]] = [[] for _ in range(tuple_len)]
        for offset, hist in segments:
            arrays = list(hist)
            arrays[0] = arrays[0] + offset
            for idx, arr in enumerate(arrays):
                stacks[idx].append(arr)

        merged: list[Array] = []
        for seq in stacks:
            merged.append(jnp.asarray(np.concatenate(seq, axis=0)))
        return tuple(merged)

    def _interpolate_state_at_time(
        self,
        hist: tuple[np.ndarray, ...],
        target_time: float,
        *,
        segment_start: float,
        ini_state: Array,
    ) -> np.ndarray:
        t_hist = hist[0]
        y_hist = hist[1]
        if t_hist.size == 0 or y_hist.size == 0:
            return np.asarray(ini_state)

        points_per_step = y_hist.shape[1]
        if points_per_step < 2:
            return np.asarray(ini_state)

        prev_time = segment_start
        collocation = _unit_collocation_positions(points_per_step)
        if collocation.size == 0:
            return np.asarray(ini_state)
        for step_idx in range(t_hist.shape[0]):
            step_end = segment_start + float(t_hist[step_idx])
            states = y_hist[step_idx]
            dt = step_end - prev_time
            if abs(dt) < 1e-15:
                prev_time = step_end
                continue
            scaled = prev_time + collocation * dt
            for sample_idx in range(points_per_step - 1):
                t0 = float(scaled[sample_idx])
                t1 = float(scaled[sample_idx + 1])
                if t1 + 1e-15 < target_time:
                    continue
                state0 = states[sample_idx]
                state1 = states[sample_idx + 1]
                if abs(t1 - t0) < 1e-12:
                    alpha = 0.0
                else:
                    alpha = (target_time - t0) / (t1 - t0)
                alpha = max(0.0, min(1.0, alpha))
                return np.asarray((1.0 - alpha) * state0 + alpha * state1)
            prev_time = step_end

        return np.asarray(y_hist[-1, -1])

    def _run_with_compiled_guard_loop(
        self,
        ini_cond: Array,
        t_final: float,
        num_points: int,
        *,
        return_result: bool = False,
        export_results: bool = True,
    ) -> Array | _GuardLoopResult | None:
        plan = self._build_guard_execution_plan(t_final, num_points)
        if plan is None:
            return None

        compiled = _get_guard_executable(ini_cond, plan)
        guard_result = compiled(
            ini_cond,
            plan.schedule,
            step_mask=plan.step_mask,
            chunk_offsets=plan.chunk_offsets,
            chunk_lengths=plan.chunk_lengths,
            total_steps=plan.total_steps,
            chunk_size=plan.chunk_size,
            component_mask=plan.component_mask,
            scan_inputs=plan.scan_inputs,
            component_groups=plan.component_groups,
            network=plan.network,
            residual=plan.residual,
            guard_batch=plan.guard_batch,
            guard_mask_words=plan.guard_mask_words,
            guard_count=plan.guard_count,
            max_guard_iters=plan.max_guard_iters,
            t_final=plan.t_final,
            collocation=plan.collocation,
        )

        if export_results:
            self._process_history(jnp.asarray(t_final), guard_result.state, guard_result.history)
            self._check_current_mismatch(atol=self.current_mismatch_atol)
            self._update_voltage_functions(plan.scan_inputs.voltage_models, guard_result.weights)

        object.__setattr__(self, "network", guard_result.network)
        self._mark_line_guard_batch_dirty()
        self.components = guard_result.network.components
        self.component_mask_tree = guard_result.network._component_mask_tree
        self.component_mask = guard_result.network._component_mask

        if self._line_guard_handles:
            times_np = np.asarray(guard_result.guard_times)
            for guard, time_val in zip(self._line_guard_handles, times_np):
                if np.isfinite(time_val):
                    guard.triggered = True
                    guard.event_time = float(time_val)

        if return_result:
            return guard_result if export_results else guard_result.state
        return guard_result.state

    def run(
        self, ini_cond: Array, t_final: float, num_points: int, *, export_results: bool = True
    ) -> Array:
        """Run simulation and store diagnostic history."""
        guard_state = self._run_with_compiled_guard_loop(
            ini_cond, t_final, num_points, export_results=export_results
        )
        if guard_state is not None:
            return guard_state

        max_guard_iters = max(1, len(self.guard_events) + 1)
        guard_attempt = 0
        total_steps = max(num_points - 1, 0)
        steps_completed = 0
        segment_start = 0.0
        current_ini = ini_cond
        history_segments: list[tuple[float, tuple[np.ndarray, ...]]] = []

        while True:
            steps_remaining = max(total_steps - steps_completed, 0)
            points_segment = steps_remaining + 1 if steps_remaining > 0 else 1
            schedule = self.prepare_events(
                t_final,
                points_segment,
                t_start=segment_start,
            )
            (
                dts_pad, buses_pad, comps_pad, idxs_pad, deltas_pad, masks_pad,
                ni_pad, nj_pad, dG_pad, dB_pad, masks_net_pad, step_mask,
            ) = self._pad_segment_schedule(schedule, total_steps, steps_completed)

            scan_export = export_results or bool(self.guard_events)

            (
                t_final_val,
                state_final,
                hist,
                network_final,
                voltage_models,
                weights_final,
                train_active_flag,
            ) = self._run_scan(
                current_ini,
                dts_pad, buses_pad, comps_pad, idxs_pad, deltas_pad, masks_pad,
                ni_pad, nj_pad, dG_pad, dB_pad, masks_net_pad,
                t_final,
                num_points,
                step_mask=step_mask,
                export_results=export_results,
                record_history=scan_export,
            )

            step_mask_np = np.asarray(step_mask, dtype=bool)
            hist_np_full = self._history_to_numpy(hist) if hist is not None else None
            hist_np = (
                self._filter_history_by_mask(hist_np_full, step_mask_np)
                if hist_np_full is not None
                else None
            )
            steps_integrated = int(step_mask_np.sum())
            guard_events: list[tuple[float, GuardEvent]] = []
            if self.guard_events and hist_np is not None:
                times_rel, volt_rel = self._extract_voltage_trajectory(hist_np[0], hist_np[1])
                times_abs = times_rel + segment_start
                guard_events = self._detect_guard_crossings(times_abs, volt_rel)

            if guard_events:
                guard_events.sort(key=lambda item: item[0])
                earliest_time = guard_events[0][0]
                tol_guard = 1e-9
                to_apply = [g for t, g in guard_events if abs(t - earliest_time) <= tol_guard]
                for guard in to_apply:
                    guard.apply(self, float(earliest_time))
                    guard.triggered = True
                    guard.event_time = float(earliest_time)

                t_hist_abs = segment_start + hist_np[0]
                keep_steps = int(np.searchsorted(t_hist_abs, earliest_time, side="right"))
                if keep_steps > 0:
                    trimmed = self._slice_history(hist_np, keep_steps)
                    history_segments.append((segment_start, trimmed))
                    steps_completed += keep_steps
                    g_idx = 8 if len(trimmed) == 10 else 5
                    b_idx = g_idx + 1
                    if trimmed[g_idx].size:
                        new_G = jnp.asarray(trimmed[g_idx][-1])
                        new_B = jnp.asarray(trimmed[b_idx][-1])
                        object.__setattr__(
                            self,
                            "network",
                            self.network.with_updated_admittance(new_G, new_B),
                        )

                state_interp = self._interpolate_state_at_time(
                    hist_np,
                    earliest_time,
                    segment_start=segment_start,
                    ini_state=current_ini,
                )
                current_ini = jnp.asarray(state_interp, dtype=current_ini.dtype)
                segment_start = earliest_time
                guard_attempt += 1
                if guard_attempt >= max_guard_iters:
                    raise RuntimeError(
                        "Guard event scheduling did not converge within the allotted attempts"
                    )
                continue

            if hist_np is not None and export_results:
                history_segments.append((segment_start, hist_np))
            steps_completed += steps_integrated
            segment_start = t_final

            merged_hist = (
                self._merge_history_segments(history_segments)
                if export_results and history_segments
                else None
            )
            t_final_abs = float(t_final)

            object.__setattr__(self, "network", network_final)
            self._mark_line_guard_batch_dirty()
            self.components = network_final.components
            self.component_mask_tree = network_final._component_mask_tree
            self.component_mask = network_final._component_mask

            if export_results and merged_hist is not None:
                self._process_history(t_final_abs, state_final, merged_hist)
                self._check_current_mismatch(atol=self.current_mismatch_atol)
                self._update_voltage_functions(voltage_models, weights_final)
            return state_final

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def plot_all(
        self, upto: int | None = None, filename: str = "simulation_results.png"
    ) -> None:
        """Render voltage and current diagnostics using stored history."""
        if not self.history:
            return

        hist = self.history if upto is None else self.history[: upto + 1]

        times = np.array([h[0] for h in hist])
        states = np.array([h[1] for h in hist])
        i_net = np.array([h[2] for h in hist])
        i_cmp = np.array([h[3] for h in hist])
        loss = np.array([h[4] for h in hist])

        volt = states[:, :, 0, -2:]
        mismatch = i_net - i_cmp
        n_buses = volt.shape[1]
        labels = [f"Bus {i}" for i in range(n_buses)]

        machine_slots: list[tuple[int, int]] = []
        machine_labels: list[str] = []
        for bus_idx, comps in enumerate(self.network.components):
            for comp_idx, comp in enumerate(comps):
                if getattr(comp, "n_states", 0) >= 5:
                    machine_slots.append((bus_idx, comp_idx))
                    machine_labels.append(f"Bus {bus_idx}")
                    break

        fig, axes = plt.subplots(5, 2, figsize=(12, 12))

        for i in range(n_buses):
            axes[0, 0].plot(times, volt[:, i, 0], label=labels[i])
            axes[0, 1].plot(times, volt[:, i, 1], label=labels[i])
        axes[0, 0].set_title("Bus Voltage Magnitudes")
        axes[0, 0].set_ylabel("V (pu)")
        axes[0, 0].legend()
        axes[0, 1].set_title("Bus Voltage Angles")
        axes[0, 1].set_ylabel("Angle (rad)")
        axes[0, 1].legend()

        for i in range(n_buses):
            axes[1, 0].plot(times, np.linalg.norm(i_net[:, i, :], axis=-1), label=labels[i])
            ang = np.unwrap(np.arctan2(i_net[:, i, 1], i_net[:, i, 0]), axis=0)
            axes[1, 1].plot(times, ang, label=labels[i])
        axes[1, 0].set_title("Network Current Magnitudes")
        axes[1, 0].set_ylabel("|I| (pu)")
        axes[1, 0].legend()
        axes[1, 1].set_title("Network Current Angles")
        axes[1, 1].set_ylabel("Angle (rad)")
        axes[1, 1].legend()

        for i in range(n_buses):
            axes[2, 0].plot(times, np.linalg.norm(i_cmp[:, i, :], axis=-1), label=labels[i])
            ang = np.unwrap(np.arctan2(i_cmp[:, i, 1], i_cmp[:, i, 0]), axis=0)
            axes[2, 1].plot(times, ang, label=labels[i])
        axes[2, 0].set_title("Component Current Magnitudes")
        axes[2, 0].set_ylabel("|I| (pu)")
        axes[2, 0].legend()
        axes[2, 1].set_title("Component Current Angles")
        axes[2, 1].set_ylabel("Angle (rad)")
        axes[2, 1].legend()

        for i in range(n_buses):
            axes[3, 0].plot(times, np.linalg.norm(mismatch[:, i, :], axis=-1), label=labels[i])
        axes[3, 0].set_title("\u0394 Current Magnitudes")
        axes[3, 0].set_ylabel("\u0394I (pu)")
        axes[3, 0].set_xlabel("Time [s]")
        axes[3, 0].legend()
        axes[3, 1].plot(times, loss, marker="o")
        axes[3, 1].set_title("Loss Evolution")
        axes[3, 1].set_ylabel("Loss")
        axes[3, 1].set_xlabel("Time [s]")

        for (bus_idx, comp_idx), label in zip(machine_slots, machine_labels):
            axes[4, 0].plot(times, states[:, bus_idx, comp_idx, 4], label=label)
            omega = states[:, bus_idx, comp_idx, 1]
            freq = 60.0 + omega / (2.0 * np.pi)
            axes[4, 1].plot(times, freq, label=label)
        axes[4, 0].set_title("Mechanical Power")
        axes[4, 0].set_ylabel("P_m (pu)")
        axes[4, 0].set_xlabel("Time [s]")
        if machine_slots:
            axes[4, 0].legend()
        axes[4, 1].set_title("Rotor Speed")
        axes[4, 1].set_ylabel("f (Hz)")
        axes[4, 1].set_xlabel("Time [s]")
        if machine_slots:
            axes[4, 1].legend()

        event_lines = sorted(set(self.event_times + self.network_event_times))
        for ax in axes.flat:
            for et in event_lines:
                ax.axvline(et, color="k", linestyle="--", alpha=0.3)

        fig.tight_layout()
        fig.savefig(filename, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    # ------------------------------------------------------------------
    # abc / dq0 current interface (optional post-processing)
    # ------------------------------------------------------------------

    def compute_currents_abc_dq0(
        self,
        omega: float = 2.0 * np.pi * 60.0,
        *,
        theta_ref_series: np.ndarray | None = None,
    ) -> dict:
        """Compute abc and dq0 representations of the simulation currents.

        Transforms the stored network-frame (D-Q) currents from
        :attr:`history` into instantaneous three-phase (abc) and rotating
        dq0 representations.  This is a post-processing step that runs on
        NumPy arrays after the simulation and therefore does not affect
        the JIT-compiled scan loop.

        Parameters
        ----------
        omega : float, optional
            Angular frequency of the network reference angle [rad/s].
            Default is ``2π × 60`` (60 Hz).
        theta_ref_series : array-like of shape ``(T,)``, optional
            Pre-computed network reference angles ``omega * t`` [rad] for
            each time step in :attr:`history`.  If ``None``, computed as
            ``omega * times`` where ``times`` are extracted from history.

        Returns
        -------
        dict with keys:

        ``"times"``
            Shape ``(T,)``.  Simulation time instants [s].
        ``"theta_ref"``
            Shape ``(T,)``.  Network reference angle ``omega * t`` [rad].
        ``"i_net_D"`` / ``"i_net_Q"``
            Shape ``(T, n_buses)``.  Network injection in D-Q (stored basis).
        ``"i_net_abc"``
            Shape ``(T, n_buses, 3)``.  Network injection in instantaneous abc.
        ``"i_net_dq0"``
            Shape ``(T, n_buses, 3)``.  Network injection in network dq0
            (= [I_D, I_Q, 0] — identity for the stationary frame).
        ``"i_cmp_D"`` / ``"i_cmp_Q"``
            Shape ``(T, n_buses)``.  Component injection in D-Q.
        ``"i_cmp_abc"``
            Shape ``(T, n_buses, 3)``.  Component injection in instantaneous abc.
        ``"i_cmp_dq0"``
            Shape ``(T, n_buses, 3)``.  Component injection in network dq0.

        Notes
        -----
        The abc quantities represent peak-value instantaneous three-phase
        waveforms at the network reference angle ``theta_ref = omega * t``.
        For an EMT/RMS cosimulation this corresponds to the physical interface
        point where phasor-domain RMS quantities cross into the time-domain
        EMT domain.

        For component-frame dq0 currents (rotor frame, PLL frame, etc.) use
        :meth:`compute_component_frame_dq0` which reads the rotor or PLL angle
        directly from the state trajectory.

        Examples
        --------
        >>> result = sim.compute_currents_abc_dq0()
        >>> I_a = result["i_net_abc"][:, :, 0]   # phase-a network injection
        >>> I_d = result["i_net_dq0"][:, :, 0]   # d-axis (= I_D)
        """
        if not self.history:
            raise RuntimeError(
                "No simulation history found. Run .run() before calling this method."
            )

        from ..components.transforms import network_dq_to_abc, network_dq_to_dq0

        times = np.array([entry[0] for entry in self.history])  # (T,)
        i_net_raw = np.array([entry[2] for entry in self.history])  # (T, n_buses, 2)
        i_cmp_raw = np.array([entry[3] for entry in self.history])  # (T, n_buses, 2)

        if theta_ref_series is not None:
            theta_ref = np.asarray(theta_ref_series, dtype=float)
        else:
            theta_ref = omega * times  # (T,)

        n_T = len(times)
        n_buses = i_net_raw.shape[1]

        # Broadcast theta_ref for per-bus computation: (T, n_buses)
        theta_ref_bc = np.broadcast_to(theta_ref[:, None], (n_T, n_buses))

        I_net_D = i_net_raw[:, :, 0]  # (T, n_buses)
        I_net_Q = i_net_raw[:, :, 1]  # (T, n_buses)
        I_cmp_D = i_cmp_raw[:, :, 0]
        I_cmp_Q = i_cmp_raw[:, :, 1]

        # Network abc — vectorised over all (t, bus) pairs
        def _to_abc(I_D_2d, I_Q_2d, theta_2d):
            """(T, n_buses) → (T, n_buses, 3)."""
            I_a, I_b, I_c = network_dq_to_abc(I_D_2d, I_Q_2d, theta_2d)
            return np.stack([I_a, I_b, I_c], axis=-1)

        def _to_dq0(I_D_2d, I_Q_2d):
            """(T, n_buses) → (T, n_buses, 3)."""
            I_d, I_q, I_0 = network_dq_to_dq0(I_D_2d, I_Q_2d)
            return np.stack([I_d, I_q, I_0], axis=-1)

        i_net_abc = _to_abc(I_net_D, I_net_Q, theta_ref_bc)
        i_net_dq0 = _to_dq0(I_net_D, I_net_Q)
        i_cmp_abc = _to_abc(I_cmp_D, I_cmp_Q, theta_ref_bc)
        i_cmp_dq0 = _to_dq0(I_cmp_D, I_cmp_Q)

        return {
            "times": times,
            "theta_ref": theta_ref,
            "i_net_D": I_net_D,
            "i_net_Q": I_net_Q,
            "i_net_abc": i_net_abc,
            "i_net_dq0": i_net_dq0,
            "i_cmp_D": I_cmp_D,
            "i_cmp_Q": I_cmp_Q,
            "i_cmp_abc": i_cmp_abc,
            "i_cmp_dq0": i_cmp_dq0,
        }

    def compute_component_frame_dq0(
        self,
        bus_idx: int,
        slot_idx: int = 0,
    ) -> dict:
        """Compute component-frame dq0 currents for one component from history.

        Unlike :meth:`compute_currents_abc_dq0` which uses the network
        stationary frame, this method projects the network D-Q currents into
        the component's own rotating reference frame using the component angle
        (rotor angle for synchronous generators, PLL angle for inverters).

        Parameters
        ----------
        bus_idx : int
            Bus index of the component.
        slot_idx : int, optional
            Slot index within the bus (default 0).

        Returns
        -------
        dict with keys:

        ``"times"``
            Shape ``(T,)``.
        ``"I_d"`` / ``"I_q"``
            Shape ``(T,)``.  Component dq currents in the rotating frame.
        ``"I_0"``
            Shape ``(T,)``.  Zero sequence (0 for balanced operation).
        ``"delta"``
            Shape ``(T,)``.  Component reference angle extracted from state.
        ``"component_type"``
            String label of the detected component type.

        Notes
        -----
        The component angle is read from the state vector:

        * Synchronous generator (classic/transient): ``delta = state[0]``
        * GFL inverter (LCL/EMT):
          ``theta_pll = state[-1] + state[8]``  (bus theta + delta_pll)
        * Other: falls back to using the bus voltage angle.
        """
        from ..components.base import ComponentSubkind
        from ..components.transforms import network_dq_to_component_dq

        if not self.history:
            raise RuntimeError(
                "No simulation history found. Run .run() before calling this method."
            )

        times = np.array([entry[0] for entry in self.history])
        states = np.array([entry[1] for entry in self.history])  # (T, n_buses, n_slots, n_states)
        i_cmp_raw = np.array([entry[3] for entry in self.history])  # (T, n_buses, 2)

        I_cmp_D = i_cmp_raw[:, bus_idx, 0]  # (T,)
        I_cmp_Q = i_cmp_raw[:, bus_idx, 1]

        # Detect component type to pick the right angle index
        comp = None
        if bus_idx < len(self.components) and slot_idx < len(self.components[bus_idx]):
            comp = self.components[bus_idx][slot_idx]

        subkind = getattr(comp, "subkind", None) if comp is not None else None
        component_type = "unknown"

        if subkind in (
            ComponentSubkind.SYNCHRONOUS_MACHINE,
            ComponentSubkind.SYNCHRONOUS_TRANSIENT,
        ):
            # Rotor angle is state index 0
            delta = states[:, bus_idx, slot_idx, 0]
            component_type = "synchronous_generator"
        elif subkind in (
            ComponentSubkind.INVERTER_GFL_LCL,
            ComponentSubkind.INVERTER_GFL_LCL_EMT,
            ComponentSubkind.INVERTER_GFL_AVERAGED,
        ):
            # PLL angle: theta_bus (state[-1]) + delta_pll (state[8])
            n_states = getattr(comp, "n_states", states.shape[-1])
            delta_pll = states[:, bus_idx, slot_idx, 8]
            theta_bus = states[:, bus_idx, slot_idx, n_states - 1]
            delta = theta_bus + delta_pll
            component_type = "inverter_gfl"
        else:
            # Fall back: use bus voltage angle
            delta = states[:, bus_idx, slot_idx, -1]
            component_type = "generic"

        I_d, I_q = network_dq_to_component_dq(I_cmp_D, I_cmp_Q, delta)
        I_0 = np.zeros_like(I_d)

        return {
            "times": times,
            "I_d": I_d,
            "I_q": I_q,
            "I_0": I_0,
            "delta": delta,
            "component_type": component_type,
        }
