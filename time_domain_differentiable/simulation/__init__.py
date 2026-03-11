"""JAX based time-domain power system simulator.

Public API re-exported from submodules for backwards compatibility.
Splitting the monolithic module into ``types``, ``scan``, ``guards``,
and ``simulator`` reduces per-import compilation overhead and makes
each piece independently cacheable by JAX's JIT.
"""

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
    _empty_history,
    _update_history_slice,
    _history_tail,
    _apply_line_outage,
    _line_guard_crossing_times,
    _extract_voltage_trajectory_jax,
    _steps_before_time,
    _interpolate_state_at_time_jax,
    _guard_word_count,
    _unpack_guard_mask,
    _clear_guard_bits,
    _leaf_signature,
    _pytree_signature,
    _guard_plan_signature,
    _GUARD_EXECUTABLE_CACHE,
)
from .simulator import Simulator

__all__ = [
    "Simulator",
    "GuardEvent",
    "LineCurrentLimitGuard",
    "_run_guard_loop",
    "_scan_integration",
]
