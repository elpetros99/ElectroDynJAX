"""Regression tests for event scheduling and history processing."""

from __future__ import annotations

import types

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
np = pytest.importorskip("numpy")

from time_domain_differentiable.components import idle_component
from time_domain_differentiable.network import Network
from time_domain_differentiable.simulation import (
    GuardEvent,
    LineCurrentLimitGuard,
    Simulator,
    _detect_line_current_guard_crossings,
    _get_guard_executable,
    _GUARD_EXECUTABLE_CACHE,
)
from time_domain_differentiable.benchmarks.whole_system_multistep_jax import (
    prepare_event_schedule,
)


def test_prepare_events_preserves_requested_samples() -> None:
    """Splitting a step around an event must retain the requested counts."""

    component = idle_component()
    network = Network(
        G=jnp.ones((1, 1)),
        B=jnp.zeros((1, 1)),
        components=((component,),),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_step_event(bus_idx=0, indices=0, deltas=0.1, T_event=0.03)

    num_points = 200
    t_final = 1.0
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
    ) = simulator.prepare_events(t_final, num_points)

    assert dts.shape == (num_points - 1,)
    assert pytest.approx(float(dts.sum()), rel=1e-12, abs=1e-12) == t_final

    # Ensure companion arrays follow the same leading dimension and mask logic.
    n_steps = num_points - 1
    assert buses.shape[0] == n_steps
    assert comps.shape[0] == n_steps
    assert idxs.shape[0] == n_steps
    assert deltas.shape[0] == n_steps
    assert masks.shape[0] == n_steps
    assert ni.shape[0] == n_steps
    assert nj.shape[0] == n_steps
    assert dG.shape[0] == n_steps
    assert dB.shape[0] == n_steps
    assert masks_net.shape[0] == n_steps

    mask_np = np.asarray(masks)
    event_steps = np.nonzero(mask_np.any(axis=1))[0]
    assert event_steps.size == 1
    event_idx = int(event_steps[0])
    assert event_idx + 1 < dts.shape[0]
    post_event_dt = float(dts[event_idx + 1])
    assert post_event_dt <= simulator.event_post_step + 1e-12
    assert not bool(mask_np[event_idx + 1].any())


def test_prepare_events_resets_event_flags() -> None:
    """Repeated scheduling should continue to emit registered events."""

    component = idle_component()
    network = Network(
        G=jnp.ones((1, 1)),
        B=jnp.zeros((1, 1)),
        components=((component,),),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_step_event(bus_idx=0, indices=0, deltas=0.1, T_event=0.03)

    num_points = 21
    t_final = 0.2

    first = simulator.prepare_events(t_final, num_points)
    second = simulator.prepare_events(t_final, num_points)

    # Event mask must flag the component update on every invocation.
    assert bool(jnp.any(first[5])), "Initial schedule should include the component event"
    assert bool(jnp.any(second[5])), "Subsequent schedules must keep the component event"


def test_prepare_events_supports_time_offset() -> None:
    """Schedules starting late should skip earlier events but keep later ones."""

    component = idle_component()
    network = Network(
        G=jnp.array([[10.0, -10.0], [-10.0, 10.0]], dtype=jnp.float64),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_step_event(bus_idx=0, indices=0, deltas=0.1, T_event=0.2)
    simulator.add_line_outage(0, 1, T_event=0.8)

    full = simulator.prepare_events(1.0, 6)
    offset = simulator.prepare_events(1.0, 3, t_start=0.6)

    dts_full = np.asarray(full[0])
    dts_offset = np.asarray(offset[0])
    assert pytest.approx(float(dts_full.sum()), rel=1e-12, abs=1e-12) == 1.0
    assert pytest.approx(float(dts_offset.sum()), rel=1e-12, abs=1e-12) == 0.4

    mask_full = np.asarray(full[5])
    mask_offset = np.asarray(offset[5])
    mask_net_offset = np.asarray(offset[10])

    assert bool(mask_full.any()), "Component event should appear in full schedule"
    assert not bool(mask_offset.any()), "Offset schedule must skip early component events"
    assert bool(mask_net_offset.any()), "Network event after the offset should remain scheduled"

def test_process_history_emits_num_points_samples() -> None:
    """The processed history should contain exactly ``num_points`` entries."""

    component = idle_component()
    network = Network(
        G=jnp.eye(1),
        B=jnp.zeros((1, 1)),
        components=((component,),),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_step_event(bus_idx=0, indices=0, deltas=0.1, T_event=0.03)

    num_points = 200
    t_final = 1.0
    (dts, *_rest) = simulator.prepare_events(t_final, num_points)

    assert dts.shape == (num_points - 1,)

    n_steps = dts.shape[0]
    points_per_step = network.num_points_per_step
    n_buses = network.G.shape[0]
    n_slots = 1
    state_len = 2

    t_hist = jnp.cumsum(dts)
    y_hist = jnp.zeros((n_steps, points_per_step, n_buses, n_slots, state_len))
    i_hist = jnp.zeros((n_steps, points_per_step, n_buses, 2))
    loss_hist = jnp.zeros((n_steps,))
    G_hist = jnp.broadcast_to(network.G, (n_steps,) + network.G.shape)
    B_hist = jnp.broadcast_to(network.B, (n_steps,) + network.B.shape)

    y_final = jnp.zeros((n_buses, n_slots, state_len))

    simulator._process_history(
        t_hist[-1],
        y_final,
        (t_hist, y_hist, i_hist, i_hist, loss_hist, G_hist, B_hist),
    )

    assert len(simulator.history) == num_points
    first_time, *_ = simulator.history[0]
    last_time, *_ = simulator.history[-1]
    assert first_time == pytest.approx(0.0)
    assert last_time == pytest.approx(float(t_hist[-1]))


def test_prepare_events_backfills_remaining_steps() -> None:
    """Schedules with zero duration should still honour the step count."""

    component = idle_component()
    network = Network(
        G=jnp.eye(1),
        B=jnp.zeros((1, 1)),
        components=((component,),),
        num_points_per_step=2,
    )
    simulator = Simulator(network)

    num_points = 100
    (dts, *_rest) = simulator.prepare_events(0.0, num_points)

    assert dts.shape == (num_points - 1,)
    assert np.allclose(np.asarray(dts), 0.0)


def test_simulator_runs_line_guard_inside_compiled_loop() -> None:
    """Line-current guards keep the entire run inside one compiled pass."""

    component = idle_component()
    network = Network(
        G=jnp.array([[10.0, -10.0], [-10.0, 10.0]], dtype=jnp.float64),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_line_current_limit_guard(0, 1, limit=100.0)

    ini_cond = jnp.zeros((2, 1, component.n_states + 2), dtype=jnp.float64)
    ini_cond = ini_cond.at[:, 0, -2].set(1.0)

    final_state = simulator.run(ini_cond, t_final=0.1, num_points=5)

    assert final_state.shape == ini_cond.shape
    assert len(simulator.history) == 5


def test_guard_executable_cache_reuses_compiles() -> None:
    """Guard-loop compilations should be cached and reused for identical plans."""

    component = idle_component()
    network = Network(
        G=jnp.array([[10.0, -10.0], [-10.0, 10.0]], dtype=jnp.float64),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )
    simulator = Simulator(network)
    simulator.add_line_current_limit_guard(0, 1, limit=100.0)

    plan = simulator._build_guard_execution_plan(0.1, 5)
    assert plan is not None, "Guard execution plan should be available"

    ini_cond = jnp.zeros((2, 1, component.n_states + 2), dtype=jnp.float64)
    ini_cond = ini_cond.at[:, 0, -2].set(1.0)

    _GUARD_EXECUTABLE_CACHE.clear()
    compiled_first = _get_guard_executable(ini_cond, plan)
    cache_size = len(_GUARD_EXECUTABLE_CACHE)
    compiled_second = _get_guard_executable(ini_cond, plan)

    assert cache_size == 1
    assert len(_GUARD_EXECUTABLE_CACHE) == cache_size
    assert compiled_first is compiled_second
    guard = simulator.guard_events[0]
    assert not guard.triggered


def test_prepare_event_schedule_inserts_event_time() -> None:
    """Non-adaptive multistep grid should include the requested event time."""

    t0, tf = 0.0, 0.06
    base_grid = np.linspace(t0, tf, 6, dtype=np.float64)
    event = dict(t_event=0.03, dPm=0.5, gen_idx=0)

    schedule = prepare_event_schedule(base_grid, event, t0, tf)

    assert schedule.pm_index == event["gen_idx"] * 5 + 4
    event_nodes = np.nonzero(
        np.isclose(schedule.t_grid, event["t_event"], atol=1e-12, rtol=0.0)
    )[0]
    assert event_nodes.size == 1
    event_idx = int(event_nodes[0])
    assert event_idx > 0
    assert schedule.mask[event_idx - 1]
    assert schedule.delta[event_idx - 1] == pytest.approx(event["dPm"])
    assert np.isclose(schedule.t_grid[event_idx], event["t_event"])
    assert np.isclose(schedule.t_grid[0], t0)
    assert np.isclose(schedule.t_grid[-1], tf)


def test_prepare_event_schedule_handles_initial_event() -> None:
    """Events at ``t0`` should be folded into the initial state jump."""

    t0, tf = 0.0, 0.2
    base_grid = np.linspace(t0, tf, 5, dtype=np.float64)
    event = dict(t_event=0.0, dPm=-0.25, gen_idx=2)

    schedule = prepare_event_schedule(base_grid, event, t0, tf)

    assert schedule.pm_index == event["gen_idx"] * 5 + 4
    assert schedule.initial_delta == pytest.approx(event["dPm"])
    assert not bool(schedule.mask.any())
    assert np.allclose(schedule.delta, 0.0)
    assert np.allclose(schedule.t_grid, base_grid)


def test_line_current_guard_detects_late_crossing() -> None:
    """Line current guards interpolate the triggering instant between samples."""

    component = idle_component()
    network = Network(
        G=jnp.array([[5.0, -5.0], [-5.0, 5.0]], dtype=jnp.float64),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )
    guard = LineCurrentLimitGuard("limit", 0, 1, limit=0.5)

    times = np.array([0.0, 0.01, 0.02, 0.03, 0.04], dtype=float)
    angles = np.array([0.0, 0.02, 0.08, 0.12, 0.16], dtype=float)
    voltages = np.zeros((times.size, 2, 2), dtype=float)
    voltages[:, :, 0] = 1.0
    voltages[:, 0, 1] = 0.0
    voltages[:, 1, 1] = angles

    event_time = guard.detect(times, voltages, network)
    assert event_time is not None
    assert event_time > times[1], "Guard should trigger strictly after the first step"

    g_matrix = np.asarray(network.G, dtype=float)
    b_matrix = np.asarray(network.B, dtype=float)
    admittance = complex(g_matrix[0, 1], b_matrix[0, 1])
    vi = voltages[:, 0, 0] * np.exp(1j * voltages[:, 0, 1])
    vj = voltages[:, 1, 0] * np.exp(1j * voltages[:, 1, 1])
    magnitudes = np.abs(admittance * (vi - vj))
    guard_values = guard.limit - magnitudes

    idx = int(np.nonzero(guard_values <= 0.0)[0][0])
    idx_prev = idx - 1
    t0 = times[idx_prev]
    t1 = times[idx]
    g0 = guard_values[idx_prev]
    g1 = guard_values[idx]
    alpha = g0 / (g0 - g1)
    expected_time = float(t0 + alpha * (t1 - t0))

    assert event_time == pytest.approx(expected_time)


def test_line_current_guard_requires_positive_indicator() -> None:
    """Guards only trigger after a positive-to-violating transition."""

    component = idle_component()
    network = Network(
        G=jnp.array([[5.0, -5.0], [-5.0, 5.0]], dtype=jnp.float64),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )
    guard = LineCurrentLimitGuard("limit", 0, 1, limit=1e-3)

    times = np.linspace(0.0, 0.04, 5, dtype=float)
    voltages = np.zeros((times.size, 2, 2), dtype=float)
    voltages[:, :, 0] = 1.0
    voltages[:, 0, 1] = 0.0
    # Keep the remote bus angle fixed so the entire trajectory already violates
    # the current limit and no positive-to-negative transition exists.
    voltages[:, 1, 1] = 0.16

    assert guard.detect(times, voltages, network) is None


def test_batched_line_current_detection_matches_scalar() -> None:
    """Vectorised detection returns the same trigger times as scalar guards."""

    component = idle_component()
    network = Network(
        G=jnp.array(
            [
                [10.0, -10.0, 0.0],
                [-10.0, 20.0, -10.0],
                [0.0, -10.0, 10.0],
            ],
            dtype=jnp.float64,
        ),
        B=jnp.zeros((3, 3), dtype=jnp.float64),
        components=((component,), (component,), (component,)),
        num_points_per_step=2,
    )
    guard_fast = LineCurrentLimitGuard("limit-a", 0, 1, limit=0.5)
    guard_slow = LineCurrentLimitGuard("limit-b", 0, 1, limit=0.8)
    guard_idle = LineCurrentLimitGuard("limit-c", 1, 2, limit=5.0)

    times = np.linspace(0.0, 0.04, 5, dtype=float)
    voltages = np.zeros((times.size, 3, 2), dtype=float)
    voltages[:, :, 0] = 1.0
    voltages[:, 0, 1] = 0.0
    voltages[:, 1, 1] = np.linspace(0.0, 0.2, times.size)
    voltages[:, 2, 1] = 0.0

    events = _detect_line_current_guard_crossings(
        times, voltages, network, [guard_fast, guard_slow, guard_idle]
    )

    assert len(events) == 2
    (t_fast, guard_ref_fast), (t_slow, guard_ref_slow) = events
    assert guard_ref_fast is guard_fast
    assert guard_ref_slow is guard_slow
    assert t_fast == pytest.approx(guard_fast.detect(times, voltages, network))
    assert t_slow == pytest.approx(guard_slow.detect(times, voltages, network))


def test_batched_line_guard_honours_mask() -> None:
    """Disabled guards remain silent even if their thresholds are exceeded."""

    component = idle_component()
    network = Network(
        G=jnp.array(
            [
                [10.0, -10.0, 0.0],
                [-10.0, 20.0, -10.0],
                [0.0, -10.0, 10.0],
            ],
            dtype=jnp.float64,
        ),
        B=jnp.zeros((3, 3), dtype=jnp.float64),
        components=((component,), (component,), (component,)),
        num_points_per_step=2,
    )
    guard_fast = LineCurrentLimitGuard("limit-a", 0, 1, limit=0.5)
    guard_slow = LineCurrentLimitGuard("limit-b", 0, 1, limit=0.8)
    guard_idle = LineCurrentLimitGuard("limit-c", 1, 2, limit=5.0)

    times = np.linspace(0.0, 0.04, 5, dtype=float)
    voltages = np.zeros((times.size, 3, 2), dtype=float)
    voltages[:, :, 0] = 1.0
    voltages[:, 0, 1] = 0.0
    voltages[:, 1, 1] = np.linspace(0.0, 0.2, times.size)
    voltages[:, 2, 1] = 0.0

    events = _detect_line_current_guard_crossings(
        times,
        voltages,
        network,
        [guard_fast, guard_slow, guard_idle],
        mask=np.array([True, False, True], dtype=bool),
    )

    assert len(events) == 1
    t_detected, guard_detected = events[0]
    assert guard_detected is guard_fast
    assert t_detected == pytest.approx(guard_fast.detect(times, voltages, network))


def test_simulator_caches_line_guard_batches() -> None:
    """Simulator reuses the same guard descriptor until the topology changes."""

    component = idle_component()
    network = Network(
        G=jnp.array(
            [
                [5.0, -5.0],
                [-5.0, 5.0],
            ],
            dtype=jnp.float64,
        ),
        B=jnp.zeros((2, 2), dtype=jnp.float64),
        components=((component,), (component,)),
        num_points_per_step=2,
    )

    simulator = Simulator(network)
    simulator.add_line_current_limit_guard(0, 1, limit=0.5)

    batch_first = simulator._ensure_line_guard_batch()
    batch_second = simulator._ensure_line_guard_batch()
    assert batch_first is batch_second

    simulator.add_line_current_limit_guard(0, 1, limit=0.8)
    batch_third = simulator._ensure_line_guard_batch()
    assert batch_third is not None
    assert batch_third is not batch_first


class _LateTriggerGuard(GuardEvent):
    """Test helper that schedules an event when reaching a target time sample."""

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self.detect_calls = 0
        self.applied: list[float] = []
        super().__init__(
            name="late-trigger",
            detect=self._detect,
            apply=self._apply,
        )

    def _detect(
        self, times: np.ndarray, _voltages: np.ndarray, _network: Network
    ) -> float | None:
        self.detect_calls += 1
        for t in times:
            t_val = float(t)
            if t_val >= self.threshold:
                return t_val
        return None

    def _apply(self, _simulator: Simulator, event_time: float) -> None:
        self.applied.append(float(event_time))


def test_simulator_reruns_when_guard_triggers_late() -> None:
    """Simulator resumes from the guard activation point instead of restarting."""

    component = idle_component()
    network = Network(
        G=jnp.zeros((1, 1), dtype=jnp.float64),
        B=jnp.zeros((1, 1), dtype=jnp.float64),
        components=((component,),),
        num_points_per_step=2,
    )
    simulator = Simulator(network)

    run_calls: list[float] = []
    run_masks: list[list[bool]] = []
    original_run_scan = simulator._run_scan

    def _wrapped_run_scan(self, *args, **kwargs):
        dts = np.asarray(args[1])
        mask = np.asarray(
            kwargs.get("step_mask", np.ones_like(dts, dtype=bool)), dtype=bool
        )
        run_calls.append(float(dts[mask].sum()))
        run_masks.append(mask.tolist())
        return original_run_scan(*args, **kwargs)

    simulator._run_scan = types.MethodType(_wrapped_run_scan, simulator)

    guard = _LateTriggerGuard(threshold=0.075)
    simulator.add_guard(guard)

    ini = jnp.array([[[1.0, 0.0]]], dtype=jnp.float64)

    try:
        simulator.run(ini, t_final=0.1, num_points=5)
    finally:
        simulator._run_scan = original_run_scan

    assert guard.triggered, "Guard should trigger during the first integration pass"
    assert guard.event_time == pytest.approx(0.075)
    assert guard.detect_calls == 1
    assert len(guard.applied) == 1
    assert guard.applied[0] == pytest.approx(0.075)
    assert len(run_calls) == 2, "Simulator must rerun after scheduling guard events"
    assert run_calls[0] == pytest.approx(0.1)
    assert run_calls[1] == pytest.approx(0.1 - guard.event_time)
    assert run_masks[0] == [True, True, True, True]
    assert run_masks[1] == [False, False, False, True]
