from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import equinox as eqx

from ..network import Network
from ..models import VoltageResidual
from .types import _ScanInputs, _ComponentGroup, _SlotSolverTable
from .scan import _scan_integration

Array = jnp.ndarray


@dataclass
class GuardEvent:
    """Lazy guard that promotes a detected condition into a scheduled event."""

    name: str
    detect: Callable[[np.ndarray, np.ndarray, "Network"], float | None]
    apply: Callable[["Simulator", float], None]
    component_modifications_hint: int = 0
    network_modifications_hint: int = 0
    triggered: bool = False
    event_time: float | None = None


@dataclass
class LineCurrentLimitGuard(GuardEvent):
    """Guard that opens a line when its current magnitude crosses a limit."""

    bus_i: int = field(init=False)
    bus_j: int = field(init=False)
    limit: float = field(init=False)

    def __init__(self, name: str, bus_i: int, bus_j: int, limit: float) -> None:
        self.bus_i = int(bus_i)
        self.bus_j = int(bus_j)
        self.limit = float(limit)

        def detect_fn(times: np.ndarray, voltages: np.ndarray, network: "Network") -> float | None:
            events = _detect_line_current_guard_crossings(times, voltages, network, [self])
            return events[0][0] if events else None

        def apply_fn(sim: "Simulator", event_time: float) -> None:
            sim.add_line_outage(
                self.bus_i,
                self.bus_j,
                T_event=event_time,
                consume_reserve=self.network_modifications_hint,
            )
            sim._mark_line_guard_batch_dirty()

        super().__init__(
            name=name,
            detect=detect_fn,
            apply=apply_fn,
            network_modifications_hint=4,
        )


class _LineGuardBatch(eqx.Module):
    """Static descriptor containing the data needed to evaluate guards."""

    descriptors: Array
    active_mask: Array

    @property
    def size(self) -> int:
        return int(self.descriptors.shape[0])

    @property
    def bus_i(self) -> Array:
        return self.descriptors[:, 0].astype(jnp.int32)

    @property
    def bus_j(self) -> Array:
        return self.descriptors[:, 1].astype(jnp.int32)

    @property
    def g_entries(self) -> Array:
        return self.descriptors[:, 2]

    @property
    def b_entries(self) -> Array:
        return self.descriptors[:, 3]

    @property
    def limits(self) -> Array:
        return self.descriptors[:, 4]

    def descriptor_row(self, idx: Array) -> Array:
        return jax.lax.dynamic_slice_in_dim(
            self.descriptors, idx, 1, axis=0
        ).reshape(-1)


def _guard_word_count(size: int) -> int:
    logical = int(size)
    if logical <= 0:
        return 0
    return (logical + 31) // 32


def _pack_guard_mask(
    mask: Array, *, size: int | None = None, word_count: int | None = None
) -> Array:
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    logical = int(mask_arr.shape[0]) if size is None else int(size)
    if logical <= 0:
        return jnp.zeros((0,), dtype=jnp.uint32)
    count = word_count if word_count is not None else _guard_word_count(logical)
    pad = max(count * 32 - logical, 0)
    padded = jnp.pad(mask_arr.astype(jnp.uint32), (0, pad), constant_values=0)
    bits = padded.reshape(count, 32)
    weights = jnp.left_shift(
        jnp.ones((32,), dtype=jnp.uint32), jnp.arange(32, dtype=jnp.uint32)
    )
    words = jnp.sum(bits * weights, axis=1, dtype=jnp.uint32)
    return words


def _unpack_guard_mask(words: Array, size: int) -> Array:
    logical = int(size)
    if logical <= 0:
        return jnp.zeros((0,), dtype=bool)
    if words.size == 0:
        return jnp.zeros((logical,), dtype=bool)

    bit_positions = jnp.arange(32, dtype=jnp.uint32)

    def unpack_word(word):
        shifted = jnp.right_shift(jnp.asarray(word, dtype=jnp.uint32), bit_positions)
        return jnp.bitwise_and(shifted, jnp.uint32(1))

    bits = jax.vmap(unpack_word)(jnp.asarray(words, dtype=jnp.uint32))
    flat = bits.reshape(-1)[:logical]
    return flat.astype(bool)


def _clear_guard_bits(words: Array, clear_mask: Array) -> Array:
    complement = jnp.bitwise_not(jnp.asarray(clear_mask, dtype=jnp.uint32))
    return jnp.bitwise_and(jnp.asarray(words, dtype=jnp.uint32), complement)


class _GuardExecutionPlan(eqx.Module):
    """Bundle of static inputs needed to run the guard loop."""

    schedule: tuple[Array, ...]
    step_mask: Array
    chunk_offsets: Array
    chunk_lengths: Array
    total_steps: int
    chunk_size: int
    component_mask: Array
    scan_inputs: _ScanInputs
    component_groups: tuple[_ComponentGroup, ...]
    network: Network
    residual: VoltageResidual
    guard_batch: _LineGuardBatch
    guard_mask_words: Array
    guard_count: int
    max_guard_iters: int
    collocation: Array
    t_final: float


_GUARD_EXECUTABLE_CACHE: dict[tuple[Any, ...], Any] = {}


def _leaf_signature(leaf: Any) -> tuple[Any, ...]:
    """Return a hashable descriptor for a PyTree leaf."""

    if isinstance(leaf, jax.Array):
        return ("array", tuple(map(int, leaf.shape)), str(leaf.dtype))
    if isinstance(leaf, np.ndarray):
        return ("array", tuple(map(int, leaf.shape)), str(leaf.dtype))
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
        shape = tuple(map(int, getattr(leaf, "shape")))
        dtype = str(getattr(leaf, "dtype", type(leaf).__name__))
        return ("array", shape, dtype)
    if isinstance(leaf, (bool, int, float, str)):
        return ("scalar", type(leaf).__name__, leaf)
    return ("object", type(leaf).__name__)


def _pytree_signature(tree: Any) -> tuple[Any, ...]:
    leaves, _ = jtu.tree_flatten(tree)
    return tuple(_leaf_signature(leaf) for leaf in leaves)


def _guard_plan_signature(plan: _GuardExecutionPlan) -> tuple[Any, ...]:
    """Return a static signature that characterises a guard execution plan."""

    schedule_sig = tuple(_leaf_signature(arr) for arr in plan.schedule)
    return (
        schedule_sig,
        _leaf_signature(plan.step_mask),
        _leaf_signature(plan.chunk_offsets),
        _leaf_signature(plan.chunk_lengths),
        int(plan.total_steps),
        int(plan.chunk_size),
        _leaf_signature(plan.component_mask),
        _pytree_signature(plan.scan_inputs),
        _pytree_signature(plan.component_groups),
        _pytree_signature(plan.network),
        _pytree_signature(plan.residual),
        _pytree_signature(plan.guard_batch),
        _leaf_signature(plan.guard_mask_words),
        int(plan.guard_count),
        int(plan.max_guard_iters),
        _leaf_signature(plan.collocation),
        float(plan.t_final),
    )


def _get_guard_executable(
    ini_state: Array,
    plan: _GuardExecutionPlan,
) -> Any:
    """Return a compiled guard loop, compiling it on demand."""

    signature = _guard_plan_signature(plan)
    cached = _GUARD_EXECUTABLE_CACHE.get(signature)
    if cached is not None:
        return cached

    lowered = _run_guard_loop.lower(
        ini_state,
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
    compiled = lowered.compile()
    _GUARD_EXECUTABLE_CACHE[signature] = compiled
    return compiled


def _chunk_guard_schedule(
    schedule: tuple[Array, ...], chunk_size: int
) -> tuple[tuple[Array, ...], Array, Array, Array, int]:
    """Pad the guard schedule once and expose chunk offsets/lengths."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    (dts, *_rest) = schedule
    total_steps = int(dts.shape[0])
    chunk_count = max((max(total_steps, 1) + chunk_size - 1) // chunk_size, 1)
    chunk_offsets = jnp.arange(chunk_count, dtype=jnp.int32) * chunk_size
    chunk_lengths = jnp.minimum(
        chunk_size,
        jnp.maximum(0, total_steps - chunk_offsets),
    )

    def pad_array(arr: Array) -> Array:
        pad_width = [(0, chunk_size)] + [(0, 0)] * (arr.ndim - 1)
        return jnp.pad(arr, pad_width, mode="constant")

    padded_schedule = tuple(pad_array(arr) for arr in schedule)
    mask_base = jnp.arange(total_steps + chunk_size) < total_steps
    return padded_schedule, mask_base, chunk_offsets, chunk_lengths, total_steps


def _empty_history(total_steps: int, ini_cond: Array, points_per_step: int) -> tuple[Array, ...]:
    dtype = ini_cond.dtype
    n_buses, max_comps, state_len = ini_cond.shape
    t_hist = jnp.zeros((total_steps,), dtype=jnp.float64)
    y_hist = jnp.zeros(
        (total_steps, points_per_step, n_buses, max_comps, state_len), dtype=dtype
    )
    i_net = jnp.zeros((total_steps, points_per_step, n_buses, 2), dtype=dtype)
    i_cmp = jnp.zeros_like(i_net)
    loss = jnp.zeros((total_steps, points_per_step), dtype=dtype)
    v_pred = jnp.zeros(
        (total_steps, points_per_step, n_buses, max_comps, 2), dtype=dtype
    )
    residual = jnp.zeros((total_steps, points_per_step, n_buses, 2), dtype=dtype)
    iter_hist = jnp.zeros((total_steps, points_per_step), dtype=jnp.float64)
    g_hist = jnp.zeros((total_steps, n_buses, n_buses), dtype=jnp.float64)
    b_hist = jnp.zeros_like(g_hist)
    return (t_hist, y_hist, i_net, i_cmp, loss, v_pred, residual, iter_hist, g_hist, b_hist)


def _update_history_slice(
    accum: tuple[Array, ...],
    slice_hist: tuple[Array, ...],
    start_idx: Array,
    count: Array,
    *,
    segment_start: Array,
) -> tuple[Array, ...]:
    def write_entry(acc_entry, slice_entry, *, shift: bool = False):
        length = acc_entry.shape[0]
        if length == 0:
            return acc_entry

        source = slice_entry
        if source.shape[0] == 0:
            return acc_entry
        if shift:
            source = source + segment_start

        idx = jnp.arange(length, dtype=start_idx.dtype)
        rel = idx - start_idx
        valid = (rel >= 0) & (rel < count)
        rel = jnp.clip(rel, 0, source.shape[0] - 1)
        updates = jnp.take(source, rel, axis=0, mode="clip")
        mask_shape = (length,) + (1,) * (acc_entry.ndim - 1)
        return jnp.where(valid.reshape(mask_shape), updates, acc_entry)

    def body(_: None) -> tuple[Array, ...]:
        t_hist, y_hist, i_net, i_cmp, loss, v_pred, residual, iter_hist, g_hist, b_hist = slice_hist
        acc_t, acc_y, acc_in, acc_ic, acc_loss, acc_vp, acc_res, acc_iter, acc_g, acc_b = accum
        updated = (
            write_entry(acc_t, t_hist, shift=True),
            write_entry(acc_y, y_hist),
            write_entry(acc_in, i_net),
            write_entry(acc_ic, i_cmp),
            write_entry(acc_loss, loss),
            write_entry(acc_vp, v_pred),
            write_entry(acc_res, residual),
            write_entry(acc_iter, iter_hist),
            write_entry(acc_g, g_hist),
            write_entry(acc_b, b_hist),
        )
        return updated

    return jax.lax.cond(count > 0, body, lambda _: accum, operand=None)


def _history_tail(
    hist: tuple[Array, ...], start_idx: Array
) -> tuple[Array, ...]:
    def slice_entry(entry):
        if not hasattr(entry, "shape") or entry.shape == ():
            return entry
        length = entry.shape[0]
        if length == 0:
            return entry
        idx = jnp.arange(length, dtype=start_idx.dtype) + start_idx
        valid = idx < length
        idx = jnp.clip(idx, 0, length - 1)
        gathered = jnp.take(entry, idx, axis=0, mode="clip")
        mask_shape = (length,) + (1,) * (entry.ndim - 1)
        zeros = jnp.zeros_like(gathered)
        return jnp.where(valid.reshape(mask_shape), gathered, zeros)

    return jtu.tree_map(slice_entry, hist)


def _build_line_guard_batch(
    network: "Network", guards: Sequence["LineCurrentLimitGuard"]
) -> _LineGuardBatch | None:
    """Pack bus indices, admittances, and limits into JAX arrays."""

    if not guards:
        return None

    endpoints = jnp.asarray(
        [[guard.bus_i, guard.bus_j] for guard in guards], dtype=jnp.int32
    )
    limits = jnp.asarray([guard.limit for guard in guards], dtype=jnp.float64)

    G = jnp.asarray(network.G)
    B = jnp.asarray(network.B)
    g_entries = G[endpoints[:, 0], endpoints[:, 1]]
    b_entries = B[endpoints[:, 0], endpoints[:, 1]]
    active = jnp.abs(g_entries) + jnp.abs(b_entries) > 1e-12

    descriptor = jnp.stack(
        [
            endpoints[:, 0].astype(jnp.float64),
            endpoints[:, 1].astype(jnp.float64),
            g_entries,
            b_entries,
            limits,
        ],
        axis=-1,
    )

    return _LineGuardBatch(descriptors=descriptor, active_mask=active)


def _apply_line_outage(network: Network, descriptor_row: Array) -> Network:
    bus_i = descriptor_row[0].astype(jnp.int32)
    bus_j = descriptor_row[1].astype(jnp.int32)
    g_ij = descriptor_row[2]
    b_ij = descriptor_row[3]

    def update_matrix(mat, delta):
        mat = mat.at[bus_i, bus_i].add(delta)
        mat = mat.at[bus_j, bus_j].add(delta)
        mat = mat.at[bus_i, bus_j].add(-delta)
        mat = mat.at[bus_j, bus_i].add(-delta)
        return mat

    new_G = update_matrix(network.G, g_ij)
    new_B = update_matrix(network.B, b_ij)
    return network.with_updated_admittance(new_G, new_B)


@jax.jit
def _line_guard_crossing_times(
    times: Array,
    voltages: Array,
    guard_batch: _LineGuardBatch,
    enabled_mask: Array,
) -> Array:
    """Return the interpolated crossing time for every guard (inf if none).

    GPU OPTIMIZATIONS:
    - Fused phasor computation (cos+sin in single vectorized op)
    - Early exit if all guards disabled
    - Vectorized across all guards (single GPU kernel)
    - Fused delta voltage calculation
    """

    guard_count = guard_batch.size
    if guard_count == 0:
        return jnp.zeros((0,), dtype=times.dtype)

    sample_count = times.shape[0]
    guard_zero = jnp.full((guard_count,), jnp.inf, dtype=times.dtype)

    def _compute(_: None) -> Array:
        vm = voltages[..., 0]
        va = voltages[..., 1]

        # GPU OPTIMIZATION 1: Vectorized gathering (single kernel)
        vm_i = jnp.take(vm, guard_batch.bus_i, axis=1, mode="clip")
        vm_j = jnp.take(vm, guard_batch.bus_j, axis=1, mode="clip")
        va_i = jnp.take(va, guard_batch.bus_i, axis=1, mode="clip")
        va_j = jnp.take(va, guard_batch.bus_j, axis=1, mode="clip")

        # GPU OPTIMIZATION 2: Fused phasor computation
        # Compute all cos/sin operations in vectorized fashion for GPU efficiency
        # sincos is faster than separate sin/cos on GPUs
        vi_real = vm_i * jnp.cos(va_i)
        vi_imag = vm_i * jnp.sin(va_i)
        vj_real = vm_j * jnp.cos(va_j)
        vj_imag = vm_j * jnp.sin(va_j)

        # GPU OPTIMIZATION 3: Fused delta calculation (single kernel)
        delta_real = vi_real - vj_real
        delta_imag = vi_imag - vj_imag

        # GPU OPTIMIZATION 4: Fused current calculation (single broadcast)
        g_scaled = guard_batch.g_entries.reshape(1, -1)
        b_scaled = guard_batch.b_entries.reshape(1, -1)
        i_real = g_scaled * delta_real - b_scaled * delta_imag
        i_imag = g_scaled * delta_imag + b_scaled * delta_real

        # GPU OPTIMIZATION 5: Fused magnitude + guard signal (single kernel)
        magnitude = jnp.sqrt(i_real * i_real + i_imag * i_imag)
        guard_signal = guard_batch.limits.reshape(1, -1) - magnitude

        # GPU OPTIMIZATION 6: Vectorized transition detection
        transitions = (guard_signal[:-1] > 0.0) & (guard_signal[1:] <= 0.0)
        enabled = enabled_mask.reshape(1, -1) & guard_batch.active_mask.reshape(1, -1)
        transitions = transitions & enabled
        has_crossing = jnp.any(transitions, axis=0)

        # GPU OPTIMIZATION 7: Fused indexing operations
        transition_scores = transitions.astype(jnp.int32)
        first_idx = jnp.argmax(transition_scores, axis=0)
        idx_prev = jnp.where(has_crossing, first_idx, 0)
        idx_next = jnp.clip(idx_prev + 1, 0, guard_signal.shape[0] - 1)

        # GPU OPTIMIZATION 8: Fused interpolation
        gather_prev = jnp.take_along_axis(guard_signal, idx_prev[jnp.newaxis, :], axis=0)[0]
        gather_next = jnp.take_along_axis(guard_signal, idx_next[jnp.newaxis, :], axis=0)[0]
        t0 = jnp.take(times, idx_prev, mode="clip")
        t1 = jnp.take(times, idx_next, mode="clip")
        denom = gather_prev - gather_next
        alpha = jnp.where(jnp.abs(denom) < 1e-12, 0.0, gather_prev / denom)
        alpha = jnp.clip(alpha, 0.0, 1.0)
        times_interp = t0 + alpha * (t1 - t0)
        return jnp.where(has_crossing, times_interp, guard_zero)

    # GPU OPTIMIZATION 9: Early exit if not enough samples
    return jax.lax.cond(sample_count < 2, lambda _: guard_zero, _compute, operand=None)


def _extract_voltage_trajectory_jax(
    t_hist: Array, y_hist: Array, *, collocation: Array, segment_start: Array
) -> tuple[Array, Array]:
    def body(carry, inputs):
        prev_time = carry
        t_curr, states = inputs
        dt = t_curr - prev_time
        step_times = jnp.where(dt == 0.0, prev_time, prev_time + collocation * dt)
        voltages = states[:, :, 0, -2:]
        return t_curr, (step_times, voltages)

    _, (step_times, voltages) = jax.lax.scan(body, segment_start, (t_hist, y_hist))
    times_flat = step_times.reshape(-1)
    volts_flat = voltages.reshape(-1, voltages.shape[2], voltages.shape[3])
    return times_flat, volts_flat


def _steps_before_time(t_hist: Array, segment_start: Array, target: Array) -> Array:
    t_abs = segment_start + t_hist
    return jnp.searchsorted(t_abs, target + 1e-9, side="right")


def _interpolate_state_at_time_jax(
    t_hist: Array,
    y_hist: Array,
    *,
    collocation: Array,
    segment_start: Array,
    target_time: Array,
    ini_state: Array,
) -> Array:
    def find_step(_: None) -> tuple[Array, Array, Array, Array]:
        t_abs = segment_start + t_hist
        idx = jnp.searchsorted(t_abs, target_time, side="right")
        idx = jnp.clip(idx, 0, jnp.maximum(t_hist.shape[0] - 1, 0))
        t_end = jnp.where(idx < t_hist.shape[0], t_abs[idx], segment_start)
        t_start = jnp.where(idx == 0, segment_start, t_abs[idx - 1])
        states = y_hist[idx]
        return idx, t_start, t_end, states

    def compute(_: None) -> Array:
        idx, t_start, t_end, states = find_step(None)
        dt = jnp.maximum(t_end - t_start, 1e-12)
        sample_times = t_start + collocation * dt
        rel = jnp.clip(
            jnp.searchsorted(sample_times, target_time, side="right") - 1,
            0,
            states.shape[0] - 2,
        )
        t0 = sample_times[rel]
        t1 = sample_times[rel + 1]
        s0 = states[rel]
        s1 = states[rel + 1]
        alpha = jnp.where(jnp.abs(t1 - t0) < 1e-12, 0.0, (target_time - t0) / (t1 - t0))
        alpha = jnp.clip(alpha, 0.0, 1.0)
        return (1.0 - alpha) * s0 + alpha * s1

    def fallback(_: None) -> Array:
        return ini_state

    has_steps = t_hist.shape[0] > 0
    return jax.lax.cond(has_steps, compute, fallback, operand=None)


def _detect_line_current_guard_crossings(
    times: np.ndarray,
    voltages: np.ndarray,
    network: "Network",
    guards: Sequence[LineCurrentLimitGuard],
    *,
    batch: _LineGuardBatch | None = None,
    mask: np.ndarray | Sequence[bool] | None = None,
) -> list[tuple[float, LineCurrentLimitGuard]]:
    """Return the earliest crossing for each supplied line-current guard."""

    if not guards or voltages.size == 0 or times.size < 2:
        return []

    times_arr = np.asarray(times, dtype=float)
    volt_arr = np.asarray(voltages, dtype=float)
    n_buses = volt_arr.shape[1] if volt_arr.ndim >= 2 else 0
    bus_i = np.array([guard.bus_i for guard in guards], dtype=np.int64)
    bus_j = np.array([guard.bus_j for guard in guards], dtype=np.int64)

    if (
        np.any(bus_i < 0)
        or np.any(bus_j < 0)
        or np.any(bus_i >= n_buses)
        or np.any(bus_j >= n_buses)
    ):
        raise IndexError(
            "Line current guard references buses outside the available range"
        )

    if batch is None:
        batch = _build_line_guard_batch(network, guards)
    if batch is None or batch.size == 0:
        return []

    if mask is None:
        mask_arr = np.ones((batch.size,), dtype=bool)
    else:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape[0] != batch.size:
            raise ValueError(
                "Line guard enable mask must have one entry per guard in the batch"
            )

    if not np.any(mask_arr):
        return []

    event_times = _line_guard_crossing_times(
        jnp.asarray(times_arr, dtype=jnp.float64),
        jnp.asarray(volt_arr, dtype=jnp.float64),
        batch,
        jnp.asarray(mask_arr, dtype=bool),
    )

    events: list[tuple[float, LineCurrentLimitGuard]] = []
    for guard, enabled, time_val in zip(guards, mask_arr, np.asarray(event_times)):
        if not enabled:
            continue
        if not np.isfinite(time_val):
            continue
        events.append((float(time_val), guard))

    return events


class _GuardLoopResult(eqx.Module):
    history: tuple[Array, ...]
    state: Array
    network: Network
    residual: VoltageResidual
    weights: Array
    guard_times: Array
    guard_triggered: Array
    train_flag: Array
    attempt_starts: Array
    attempt_stops: Array
    attempt_steps_integrated: Array
    attempt_steps_retained: Array
    attempt_guard_times: Array
    attempt_guard_triggered: Array
    attempt_count: Array


@eqx.filter_jit
def _run_guard_loop(
    ini_cond: Array,
    schedule: tuple[Array, ...],
    *,
    step_mask: Array,
    chunk_offsets: Array,
    chunk_lengths: Array,
    total_steps: int,
    chunk_size: int,
    component_mask: Array,
    scan_inputs: _ScanInputs,
    component_groups: tuple[_ComponentGroup, ...],
    network: Network,
    residual: VoltageResidual,
    guard_batch: _LineGuardBatch,
    guard_mask_words: Array,
    guard_count: int,
    max_guard_iters: int,
    t_final: float,
    collocation: Array,
) -> _GuardLoopResult:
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
    ) = schedule
    chunk_count = chunk_offsets.shape[0]
    history_accum = _empty_history(total_steps, ini_cond, collocation.shape[0])
    guard_word_count = int(guard_mask_words.shape[0])

    def _run_attempt(state):
        (
            current_ini,
            segment_start,
            steps_completed,
            history_buf,
            net_state,
            res_state,
            weights_state,
            guard_words_state,
            guard_time_record,
            train_flag_state,
            state_snapshot,
            attempt_counter,
        ) = state

        guard_enabled = _unpack_guard_mask(guard_words_state, guard_count)

        def chunk_body(carry, inputs):
            (
                t_curr,
                y_curr,
                net_curr,
                res_curr,
                weights_curr,
                guard_times_curr,
                guard_trigger_mask_curr,
                guard_triggered_curr,
                guard_event_time_curr,
                history_curr,
                steps_integrated_curr,
                steps_retained_curr,
                new_ini_event_curr,
                train_flag_curr,
            ) = carry

            offset_chunk, _length_chunk = inputs

            def slice_payload(arr: Array) -> Array:
                return jax.lax.dynamic_slice_in_dim(
                    arr,
                    offset_chunk,
                    chunk_size,
                    axis=0,
                )

            dts_chunk = slice_payload(dts)
            buses_chunk = slice_payload(buses)
            comps_chunk = slice_payload(comps)
            idxs_chunk = slice_payload(idxs)
            deltas_chunk = slice_payload(deltas)
            masks_chunk = slice_payload(masks)
            ni_chunk = slice_payload(ni)
            nj_chunk = slice_payload(nj)
            dG_chunk = slice_payload(dG)
            dB_chunk = slice_payload(dB)
            masks_net_chunk = slice_payload(masks_net)
            step_mask_chunk = slice_payload(step_mask)

            idx_base = offset_chunk + jnp.arange(chunk_size, dtype=jnp.int32)
            active_after_progress = jnp.logical_and(
                step_mask_chunk, idx_base >= steps_completed
            )
            chunk_mask = jnp.where(guard_triggered_curr, False, active_after_progress)
            has_work = jnp.any(chunk_mask)

            def _skip(_: None):
                return (
                    (
                        t_curr,
                        y_curr,
                        net_curr,
                        res_curr,
                        weights_curr,
                        guard_times_curr,
                        guard_trigger_mask_curr,
                        guard_triggered_curr,
                        guard_event_time_curr,
                        history_curr,
                        steps_integrated_curr,
                        steps_retained_curr,
                        new_ini_event_curr,
                        train_flag_curr,
                    ),
                    None,
                )

            def _process(_: None):
                (
                    t_next,
                    y_next,
                    hist_chunk,
                    net_next,
                    weights_next,
                    train_flag_next,
                    guard_times_next,
                    guard_trigger_mask_next,
                    guard_event_time_next,
                    guard_triggered_next,
                ) = _scan_integration(
                    y_curr,
                    dts_chunk,
                    buses_chunk,
                    comps_chunk,
                    idxs_chunk,
                    deltas_chunk,
                    masks_chunk,
                    ni_chunk,
                    nj_chunk,
                    dG_chunk,
                    dB_chunk,
                    masks_net_chunk,
                    chunk_mask,
                    component_mask,
                    scan_inputs,
                    component_groups,
                    net_curr,
                    res_curr,
                    t_curr,
                    guard_batch=guard_batch,
                    guard_enabled=guard_enabled,
                    collocation=collocation,
                )

                steps_active = jnp.sum(
                    chunk_mask.astype(jnp.int32), dtype=jnp.int32
                )
                keep_chunk = jax.lax.cond(
                    guard_triggered_next,
                    lambda _: _steps_before_time(
                        hist_chunk[0], segment_start, guard_event_time_next
                    ).astype(jnp.int32),
                    lambda _: steps_active,
                    operand=None,
                )
                history_next = _update_history_slice(
                    history_curr,
                    hist_chunk,
                    offset_chunk,
                    keep_chunk,
                    segment_start=segment_start,
                )

                def compute_new_ini(_: None):
                    return _interpolate_state_at_time_jax(
                        hist_chunk[0],
                        hist_chunk[1],
                        collocation=collocation,
                        segment_start=segment_start,
                        target_time=guard_event_time_next,
                        ini_state=y_curr,
                    )

                new_ini_candidate = jax.lax.cond(
                    guard_triggered_next,
                    compute_new_ini,
                    lambda _: new_ini_event_curr,
                    operand=None,
                )

                return (
                    (
                        t_next,
                        y_next,
                        net_next,
                        eqx.tree_at(lambda r: r.network, res_curr, net_next),
                        weights_next,
                        guard_times_next,
                        guard_trigger_mask_next,
                        guard_triggered_next,
                        guard_event_time_next,
                        history_next,
                        steps_integrated_curr + steps_active,
                        steps_retained_curr + keep_chunk,
                        new_ini_candidate,
                        train_flag_next,
                    ),
                    None,
                )

            return jax.lax.cond(has_work, _process, _skip, operand=None)

        chunk_inputs = (chunk_offsets, chunk_lengths)

        chunk_init = (
            segment_start,
            current_ini,
            net_state,
            residual,
            weights_state,
            guard_time_record,
            jnp.zeros((guard_count,), dtype=bool),
            jnp.asarray(False),
            jnp.asarray(jnp.inf, dtype=jnp.float64),
            history_buf,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            current_ini,
            train_flag_state,
        )

        (chunk_final, _logs) = jax.lax.scan(chunk_body, chunk_init, chunk_inputs)

        (
            t_final_val,
            state_final,
            net_final,
            res_final,
            weights_final,
            guard_times_step,
            guard_trigger_mask_step,
            guard_triggered_flag,
            guard_event_time,
            history_buf,
            steps_integrated,
            keep_steps,
            new_ini_event,
            train_flag,
        ) = chunk_final

        steps_remaining = total_steps - steps_completed

        def apply_guards(op):
            net_curr, res_curr = op

            def body(i, acc):
                net_acc, res_acc = acc
                descriptor = guard_batch.descriptor_row(i)

                def apply_one(_: None):
                    net_new = _apply_line_outage(net_acc, descriptor)
                    res_new = eqx.tree_at(lambda r: r.network, res_acc, net_new)
                    return net_new, res_new

                return jax.lax.cond(
                    guard_trigger_mask_step[i],
                    apply_one,
                    lambda _: (net_acc, res_acc),
                    operand=None,
                )

            return jax.lax.fori_loop(0, guard_batch.size, body, (net_curr, res_curr))

        net_next, res_next = jax.lax.cond(
            guard_triggered_flag, apply_guards, lambda op: op, (net_final, res_final)
        )
        guard_mask_next = jnp.where(guard_trigger_mask_step, False, guard_enabled)
        guard_mask_next_words = _pack_guard_mask(
            guard_mask_next, size=guard_count, word_count=guard_word_count
        )
        guard_time_record_next = jnp.where(
            guard_trigger_mask_step, guard_times_step, guard_time_record
        )

        segment_stop = jnp.where(guard_triggered_flag, guard_event_time, t_final_val)
        new_ini = jax.lax.cond(
            guard_triggered_flag,
            lambda _: new_ini_event,
            lambda _: state_final,
            operand=None,
        )

        segment_start_next = segment_stop
        steps_completed_next = steps_completed + keep_steps
        attempt_next = attempt_counter + 1

        new_state = (
            new_ini,
            segment_start_next,
            steps_completed_next,
            history_buf,
            net_next,
            res_next,
            weights_final,
            guard_mask_next_words,
            guard_time_record_next,
            train_flag,
            state_final,
            attempt_next,
        )

        attempt_output = (
            segment_start,
            segment_stop,
            jnp.asarray(steps_integrated, dtype=jnp.int32),
            jnp.asarray(keep_steps, dtype=jnp.int32),
            jnp.where(guard_triggered_flag, guard_event_time, jnp.inf),
            guard_triggered_flag,
        )
        return new_state, attempt_output

    def _skip_attempt(state):
        attempt_output = (
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(jnp.inf, dtype=jnp.float64),
            jnp.asarray(False),
        )
        return state, attempt_output

    def scan_body(state, _):
        steps_completed = state[2]
        attempt_counter = state[-1]
        active = jnp.logical_and(steps_completed < total_steps, attempt_counter < max_guard_iters)
        return jax.lax.cond(active, _run_attempt, _skip_attempt, state)

    init_state = (
        ini_cond,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0, dtype=jnp.int32),
        history_accum,
        network,
        residual,
        scan_inputs.voltage_weights,
        guard_mask_words,
        jnp.full((guard_count,), jnp.inf),
        jnp.asarray(False),
        ini_cond,
        jnp.asarray(0, dtype=jnp.int32),
    )

    final_state, attempt_logs = jax.lax.scan(
        scan_body, init_state, xs=None, length=max_guard_iters
    )

    (
        _,
        _,
        _,
        history_final,
        network_final,
        residual_final,
        weights_final,
        guard_mask_final,
        guard_times_final,
        train_flag_final,
        state_final,
        attempt_final,
    ) = final_state

    (
        attempt_starts_final,
        attempt_stops_final,
        attempt_steps_integrated_final,
        attempt_steps_retained_final,
        attempt_guard_records_final,
        attempt_trigger_records_final,
    ) = attempt_logs

    guard_mask_final_bool = _unpack_guard_mask(guard_mask_final, guard_count)
    triggered_any = jnp.any(jnp.logical_not(guard_mask_final_bool))
    return _GuardLoopResult(
        history=history_final,
        state=state_final,
        network=network_final,
        residual=residual_final,
        weights=weights_final,
        guard_times=guard_times_final,
        guard_triggered=triggered_any,
        train_flag=train_flag_final,
        attempt_starts=attempt_starts_final,
        attempt_stops=attempt_stops_final,
        attempt_steps_integrated=attempt_steps_integrated_final,
        attempt_steps_retained=attempt_steps_retained_final,
        attempt_guard_times=attempt_guard_records_final,
        attempt_guard_triggered=attempt_trigger_records_final,
        attempt_count=attempt_final,
    )
