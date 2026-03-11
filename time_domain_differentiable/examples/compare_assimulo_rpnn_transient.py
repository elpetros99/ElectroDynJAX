"""Benchmark JAX RPNN generator simulations against Assimulo.

Example (case 14, mechanical step)::

    python compare_assimulo_rpnn_transient.py --case 14 --event-type mechanical-step \
        --event-time 0.03 --event-magnitude 0.5 --num-points 401 --duration 1.0

This is identical to :mod:`compare_assimulo_rpnn` but defaults to the
higher-order transient synchronous machine model with AVR/governor/PSS. The
classic swing-equation model remains available via ``--generator-model
classic`` so both Assimulo and RPNN can be toggled between model types while
sharing the same parameters and initialisation routines.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

# JAX must see the x64 flag before the first import so that downstream modules
# can request ``float64`` arrays without triggering truncation warnings.  This
# mirrors the behaviour of the PyTorch reference implementation, which works in
# double precision throughout.
os.environ.setdefault("JAX_ENABLE_X64", "1")

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

try:  # Prefer Equinox filter_jit when available
    import equinox as eqx

    _filter_jit = eqx.filter_jit
except Exception:  # pragma: no cover - optional dependency
    import jax
    import jax.numpy as jnp

    def _filter_jit(fn, *, filter_spec=None, **jit_kwargs):  # type: ignore[override]
        return jax.jit(fn, **jit_kwargs)
else:
    import jax
    import jax.numpy as jnp
    _filter_jit = eqx.filter_jit

import numpy as np
from jaxtyping import Array

from time_domain_differentiable.components.base import (
    AVAILABLE_COMPONENT_INTEGRATORS,
    RUNGE_KUTTA_SOLVER_NAMES,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    SUPPORTED_EVENT_TYPES,
    AssimuloCurrents,
    build_assimulo_inputs,
    build_event_spec_from_args,
    compute_assimulo_currents,
    configure_simulator_event,
    run_assimulo,
)
from time_domain_differentiable.numerics.cdae_funcs import generator_currents
from time_domain_differentiable.utils import configure_cpu_parallelism
# Prefer absolute imports so the script can be executed directly (e.g. via
# ``python time_domain_differentiable/examples/compare_assimulo_rpnn_transient.py``)
# without requiring ``-m`` package invocation.  Fall back to a relative import
# when running inside the installed package.
try:  # pragma: no cover - exercised via CLI usage
    from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
        _resolve_case_loader,
        build_case,
    )
except Exception:  # pragma: no cover - fallback for editable installs
    from ..cli.main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case


def _get_stat(stats: Dict[str, float], *names: str) -> float | None:
    for name in names:
        if name in stats:
            return stats[name]
    return None


def _merge_stats(*stats_seq: Iterable | None) -> dict:
    """Combine Assimulo statistics dictionaries by summing shared keys."""

    merged: dict[str, float] = {}
    for stats in stats_seq:
        if not stats:
            continue
        if isinstance(stats, dict):
            items = stats.items()
        else:
            try:
                items = stats.items()  # type: ignore[attr-defined]
            except AttributeError:
                continue
        for key, value in items:
            try:
                merged[str(key)] = merged.get(str(key), 0.0) + float(value)
            except (TypeError, ValueError):
                continue
    return merged


def _require_assimulo_solvers() -> tuple[bool, str | None]:
    """Check whether Assimulo or SciPy fallback is available for DAE solving.

    Returns ``(available, message)`` so callers can decide whether to hard-fail
    or gracefully skip execution.  Now uses SciPy fallback when Assimulo is
    not available since AssimuloDAESolver supports SciPy's solve_ivp as fallback.

    Checks for SUNDIALS solvers (CVode, IDA) first, then falls back to SciPy.
    """

    # Check for SUNDIALS solvers (CVode, IDA) - these are the primary solvers
    try:
        from assimulo.solvers import CVode
        return True, None  # CVode is available, we're good!
    except ImportError:
        pass  # Try IDA next

    try:
        from assimulo.solvers import IDA
        return True, None  # IDA is available, we're good!
    except ImportError:
        pass  # Neither CVode nor IDA available

    # Check for SciPy fallback (always available since it's a core dependency)
    try:
        from scipy.integrate import solve_ivp
        from scipy.optimize import least_squares
        return True, "Using SciPy fallback (Assimulo not available)"
    except ImportError:
        pass

    # If we get here, neither Assimulo nor SciPy is available
    msg = (
        "Neither Assimulo nor SciPy is available for DAE solving. "
        "Install scipy: `pip install scipy` or Assimulo: `conda install -c conda-forge assimulo`"
    )
    return False, msg


def _resolve_generator_model(requested: str) -> tuple[str, bool, str]:
    """Return the generator model to use for both solvers.

    Both backends support the higher-order transient synchronous generator with
    AVR/governor/PSS as well as the classic swing equations.
    """

    model = str(requested).lower()
    if model not in {"classic", "transient"}:
        raise ValueError("generator_model must be 'classic' or 'transient'")
    return model, False, ""


def _build_schedule_from_times(sim: Simulator, times: np.ndarray) -> tuple:
    """Construct simulator schedules that land exactly on ``times``."""

    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("times must contain at least two samples")
    if np.any(np.diff(times) <= -1e-12):
        raise ValueError("times must be strictly increasing")

    dts = np.diff(times)
    n_steps = dts.size

    comp_events = getattr(sim, "events_components", [])
    max_comp_slots = max((len(ev[2]) for ev in comp_events), default=0)
    max_comp_slots = max(max_comp_slots, 1)

    buses = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    comps = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    idxs = np.zeros((n_steps, max_comp_slots), dtype=np.int32)
    deltas = np.zeros((n_steps, max_comp_slots), dtype=np.float64)
    masks = np.zeros((n_steps, max_comp_slots), dtype=bool)

    comp_alignment: list[dict[str, float | int | list[int]]] = []

    def _align_event(time_target: float) -> tuple[int, float, float]:
        if not np.isfinite(time_target):
            return 0, float(times[0]), float("nan")
        upper_idx = int(np.searchsorted(times, time_target, side="right"))
        upper_idx = max(1, min(upper_idx, times.size - 1))
        if abs(times[upper_idx - 1] - time_target) <= 1e-12:
            upper_idx = max(upper_idx - 1, 1)
        step_idx = min(max(upper_idx - 1, 0), max(n_steps - 1, 0))
        aligned_time = float(times[step_idx + 1])
        return step_idx, aligned_time, aligned_time - time_target

    for bus_idx, comp_idx, indices, deltas_list, t_event, _ in comp_events:
        step_idx, aligned_time, error = _align_event(float(t_event))
        if step_idx < 0 or step_idx >= n_steps:
            continue
        comp_alignment.append(
            {
                "bus": int(bus_idx),
                "component": int(comp_idx),
                "indices": [int(i) for i in indices],
                "requested_time": float(t_event),
                "aligned_time": aligned_time,
                "time_error": error,
            }
        )
        for slot, (idx_val, delta_val) in enumerate(zip(indices, deltas_list)):
            buses[step_idx, slot] = int(bus_idx)
            comps[step_idx, slot] = int(comp_idx)
            idxs[step_idx, slot] = int(idx_val)
            deltas[step_idx, slot] = float(delta_val)
            masks[step_idx, slot] = True

    net_events = getattr(sim, "events_network", [])
    net_event_times = getattr(sim, "network_event_times", [])
    max_net_slots = max((len(mods) for mods in net_events), default=0)
    max_net_slots = max(max_net_slots, 1)

    ni = np.zeros((n_steps, max_net_slots), dtype=np.int32)
    nj = np.zeros((n_steps, max_net_slots), dtype=np.int32)
    dG = np.zeros((n_steps, max_net_slots), dtype=np.float64)
    dB = np.zeros((n_steps, max_net_slots), dtype=np.float64)
    masks_net = np.zeros((n_steps, max_net_slots), dtype=bool)

    net_alignment: list[dict[str, float | int]] = []

    for mods, t_event in zip(net_events, net_event_times):
        step_idx, aligned_time, error = _align_event(float(t_event))
        if step_idx < 0 or step_idx >= n_steps:
            continue
        net_alignment.append(
            {
                "requested_time": float(t_event),
                "aligned_time": aligned_time,
                "time_error": error,
                "count": int(len(mods)),
            }
        )
        for slot, (i_idx, j_idx, delta_g, delta_b) in enumerate(mods):
            ni[step_idx, slot] = int(i_idx)
            nj[step_idx, slot] = int(j_idx)
            dG[step_idx, slot] = float(delta_g)
            dB[step_idx, slot] = float(delta_b)
            masks_net[step_idx, slot] = True

    alignment_summary = {
        "component_event_alignment": comp_alignment,
        "network_event_alignment": net_alignment,
        "max_component_event_error": float(
            max((abs(entry["time_error"]) for entry in comp_alignment), default=0.0)
        ),
        "max_network_event_error": float(
            max((abs(entry["time_error"]) for entry in net_alignment), default=0.0)
        ),
    }
    setattr(sim, "_last_schedule_alignment", alignment_summary)

    return (
        jnp.asarray(dts, dtype=jnp.float64),
        jnp.asarray(buses),
        jnp.asarray(comps),
        jnp.asarray(idxs),
        jnp.asarray(deltas),
        jnp.asarray(masks),
        jnp.asarray(ni),
        jnp.asarray(nj),
        jnp.asarray(dG),
        jnp.asarray(dB),
        jnp.asarray(masks_net),
    )


def _final_rpnn_current_mismatch(currents_net: np.ndarray, currents_cmp: np.ndarray) -> dict:
    """Return summary statistics of the final RPNN current mismatch."""

    if currents_net.shape != currents_cmp.shape:
        raise ValueError("RPNN network and component current histories have incompatible shapes")

    final_net = np.asarray(currents_net[-1], dtype=float)
    final_cmp = np.asarray(currents_cmp[-1], dtype=float)

    diff = final_net - final_cmp
    diff_real = diff[..., 0]
    diff_imag = diff[..., 1]

    loss = 0.5 * (np.mean(diff_real ** 2) + np.mean(diff_imag ** 2))
    mae = 0.5 * (np.mean(np.abs(diff_real)) + np.mean(np.abs(diff_imag)))
    max_abs = float(np.max(np.linalg.norm(diff, axis=-1))) if diff.size else 0.0

    return {
        "loss": float(loss),
        "mae": float(mae),
        "max_abs": max_abs,
    }


def _final_assimulo_current_mismatch(
    assimulo_result: Dict[str, Any],
    system_inputs: Any,
    event_payload: Optional[Dict[str, Any]] = None,
) -> dict:
    """Return summary statistics of the final Assimulo current mismatch."""

    currents = compute_assimulo_currents(assimulo_result, system_inputs, event_payload)
    net_final = np.asarray(currents.network[-1], dtype=float)
    cmp_final = np.asarray(currents.components[-1], dtype=float)

    diff = net_final - cmp_final
    diff_real = diff[..., 0]
    diff_imag = diff[..., 1]

    loss = 0.5 * (np.mean(diff_real ** 2) + np.mean(diff_imag ** 2))
    mae = 0.5 * (np.mean(np.abs(diff_real)) + np.mean(np.abs(diff_imag)))
    max_abs = float(np.max(np.linalg.norm(diff, axis=-1))) if diff.size else 0.0

    return {
        "loss": float(loss),
        "mae": float(mae),
        "max_abs": max_abs,
    }


def _current_mismatch_stats(
    currents_net: np.ndarray,
    currents_cmp: np.ndarray,
    times: np.ndarray,
    keep_buses: Iterable[int],
) -> dict:
    """Compute average and maximum |Inet - Icomp| along with peak timing."""

    net = np.asarray(currents_net, dtype=float)
    cmp = np.asarray(currents_cmp, dtype=float)
    if net.shape != cmp.shape:
        raise ValueError("Network and component current histories must share the same shape")

    if net.ndim < 3 or net.shape[-1] != 2:
        raise ValueError("Current arrays must terminate with a length-2 real/imag axis")

    complex_net = net[..., 0] + 1j * net[..., 1]
    complex_cmp = cmp[..., 0] + 1j * cmp[..., 1]
    diff_mag = np.abs(complex_net - complex_cmp)

    avg_val = float(np.mean(diff_mag)) if diff_mag.size else 0.0
    max_val = float(np.max(diff_mag)) if diff_mag.size else 0.0

    if diff_mag.size:
        flat_idx = int(np.argmax(diff_mag))
        time_idx, bus_idx = np.unravel_index(flat_idx, diff_mag.shape)
        time_arr = np.asarray(times, dtype=float)
        time_of_max = float(time_arr[time_idx]) if time_idx < time_arr.size else float("nan")
    else:
        time_idx = bus_idx = -1
        time_of_max = float("nan")

    keep_buses_list = [int(b) for b in keep_buses]
    bus_label = (
        int(keep_buses_list[bus_idx])
        if 0 <= bus_idx < len(keep_buses_list)
        else None
    )

    return {
        "average": avg_val,
        "max": max_val,
        "time_of_max": time_of_max,
        "bus_index": int(bus_idx) if bus_idx >= 0 else None,
        "bus_label": bus_label,
    }


def _simulate_with_rpnn(
    prepared: Dict[str, Any], times: np.ndarray, *, use_jit: bool = True
) -> Dict[str, Any]:
    """Run the JAX simulator on the provided timeline."""

    sim: Simulator = prepared["simulator"]
    ini_state = prepared["initial_state"]
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("times must contain at least two samples")

    schedule = _build_schedule_from_times(sim, times)
    schedule_alignment = getattr(sim, "_last_schedule_alignment", None)

    if use_jit:
        # Keep the simulator instance static during JIT by closing over it, and
        # fall back to the eager path if fused voltage padding triggers tracer
        # leaks inside the Newton solve.

        def _run_with_closed_sim(
            ini_state: Array,
            *schedule_args: Array,
        ) -> tuple[Array, Array, Array, Any, Any, Any, Any]:
            return sim._run_scan(ini_state, *schedule_args)

        run_impl = jax.jit(_run_with_closed_sim)

        exec_args = (
            ini_state,
            *schedule,
            float(times[-1]),
            int(times.size),
        )

        try:
            compile_start = time.perf_counter()
            compiled = run_impl.lower(*exec_args).compile()
            compile_elapsed = time.perf_counter() - compile_start

            exec_start = time.perf_counter()
            results = compiled(*exec_args)
            jax.block_until_ready(results)
            exec_elapsed = time.perf_counter() - exec_start
        except jax.errors.UnexpectedTracerError:
            compile_elapsed = 0.0
            exec_start = time.perf_counter()
            results = sim._run_scan(*exec_args)
            jax.block_until_ready(results)
            exec_elapsed = time.perf_counter() - exec_start

        (
            t_final_val,
            solved_state,
            hist,
            net_final,
            voltage_models,
            weights_final,
            train_active_flag,
        ) = results
    else:
        compile_elapsed = 0.0
        exec_start = time.perf_counter()
        (
            t_final_val,
            solved_state,
            hist,
            net_final,
            voltage_models,
            weights_final,
            train_active_flag,
        ) = sim._run_scan(
            ini_state,
            *schedule,
            float(times[-1]),
            int(times.size),
        )
        jax.block_until_ready(results)
        exec_elapsed = time.perf_counter() - exec_start

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask

    sim._process_history(t_final_val, solved_state, hist)
    sim._update_voltage_functions(voltage_models, weights_final)

    history = list(sim.history)
    if len(history) != times.shape[0]:
        raise RuntimeError(
            "Simulator produced a different number of samples than requested"
        )

    recorded_times = np.array([entry[0] for entry in history], dtype=float)
    if not np.allclose(recorded_times, times, atol=1e-9, rtol=0.0):
        max_err = float(np.max(np.abs(recorded_times - times)))
        # Permit sub-microsecond drift that accumulates from floating-point
        # summation of the fixed step sizes.  This keeps the simulators aligned
        # without introducing any interpolation while still surfacing genuine
        # scheduling bugs (which would exceed this bound by orders of
        # magnitude).
        max_allowable_err = max(1e-7, 1e-12 * float(np.max(np.abs(times))))
        if max_err > max_allowable_err:
            raise RuntimeError("Simulator timeline does not match requested samples")

        corrected_history = []
        for target_time, entry in zip(times, history):
            corrected_history.append((float(target_time),) + entry[1:])
        history = corrected_history
        sim.history = history

    times_hist = np.array(times, dtype=float)
    states_hist = np.array([entry[1] for entry in history], dtype=float)
    currents_net = np.array([entry[2] for entry in history], dtype=float)
    currents_cmp = np.array([entry[3] for entry in history], dtype=float)
    current_delta = np.array([entry[7] for entry in history], dtype=float)
    newton_iters = np.array([entry[8] for entry in history], dtype=int)
    max_newton_iter = int(getattr(sim, "voltage_residual_max_iter", 0))
    if max_newton_iter > 0:
        newton_limit_hits = newton_iters >= max_newton_iter
    else:
        newton_limit_hits = np.zeros_like(newton_iters, dtype=bool)

    voltages = states_hist[:, :, 0, -2:]

    generator_map: Dict[int, list[int]] = {}
    for bus_idx, comps in enumerate(sim.components):
        for comp_idx, comp in enumerate(comps):
            if getattr(comp, "n_states", 0) >= 7 and not getattr(comp, "static", False):
                generator_map.setdefault(int(bus_idx), []).append(int(comp_idx))

    return {
        "case_tag": prepared["case_tag"],
        "times": times_hist,
        "states": states_hist,
        "currents_network": currents_net,
        "currents_components": currents_cmp,
        "currents_mismatch": current_delta,
        "voltages": voltages,
        "keep_buses": prepared["keep_buses"],
        "pandapower_net": prepared["pandapower_net"],
        "cpu_time": exec_elapsed,
        "compile_time": compile_elapsed,
        "newton_iterations": newton_iters,
        "event_type": prepared["event_type"],
        "event_time": prepared["event_time"],
        "event_time_requested": prepared["event_time_requested"],
        "event_payload": prepared["event_payload"],
        "generator_map": generator_map,
        "times_full": times_hist,
        "states_full": states_hist,
        "currents_network_full": currents_net,
        "currents_components_full": currents_cmp,
        "currents_mismatch_full": current_delta,
        "voltages_full": voltages,
        "newton_iterations_full": newton_iters,
        "newton_limit_hits": newton_limit_hits,
        "voltage_residual_max_iter": max_newton_iter,
        "voltage_residual_tol": getattr(sim, "voltage_residual_tol", float("nan")),
        "voltage_residual_success_slack": getattr(
            sim, "voltage_residual_success_slack", float("nan")
        ),
        "voltage_residual_throw_on_fail": getattr(
            sim, "voltage_residual_throw_on_fail", False
        ),
        "integrator": prepared.get("integrator", "diffrax"),
        "component_rtol": prepared.get("component_rtol", 1e-6),
        "component_atol": prepared.get("component_atol", 1e-9),
        "component_diffrax_solver": prepared.get("component_diffrax_solver", "kvaerno5"),
        "component_steps": prepared.get("component_steps"),
        "rpnn_hidden": prepared.get("rpnn_hidden", 8),
        "voltage_residual_solver": prepared.get("voltage_residual_solver", "newton"),
        "jit_enabled": use_jit,
        "training_active": bool(jnp.asarray(train_active_flag).item()),
        "effective_component_steps": int(sim.network.num_points_per_step),
        "schedule_alignment": schedule_alignment,
    }


def _prepare_case(
    case: str,
    duration: float,
    num_points: int,
    event_spec: Dict[str, Any],
    *,
    seed: int = 0,
    verbose: bool = False,
    component_integrator: str = "diffrax",
    component_diffrax_solver: str = "kvaerno5",
    component_rtol: float = 1e-6,
    component_atol: float = 1e-9,
    rpnn_hidden: int = 8,
    component_steps: int | None = None,
    voltage_residual_solver: str = "newton",
    generator_model: str = "transient",
    multirate_iterations: int = 1,
) -> Dict[str, Any]:
    """Initialise the reduced network, simulator and event configuration."""

    loader, case_tag = _resolve_case_loader(case)
    net = loader()

    if component_steps is not None:
        if component_steps <= 0:
            raise ValueError("component_steps must be positive if provided")
        component_steps = int(component_steps)

    random.seed(seed)
    np.random.seed(seed)

    network, ini_state, pandapower_net, keep_buses, _diag = build_case(
        net,
        seed=seed,
        duration=duration,
        num_points=num_points,
        component_integrator=component_integrator,
        component_diffrax_solver=component_diffrax_solver,
        component_rtol=component_rtol,
        component_atol=component_atol,
        rpnn_hidden=rpnn_hidden,
        component_steps=component_steps,
        generator_model=generator_model,
    )

    sim = Simulator(
        network,
        verbose=verbose,
        voltage_residual_solver=voltage_residual_solver,
        multirate_iterations=multirate_iterations,
    )

    requested_time = float(event_spec["time"])
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, event_spec, generator_model=generator_model
    )

    return {
        "case_tag": case_tag,
        "simulator": sim,
        "initial_state": ini_state,
        "pandapower_net": pandapower_net,
        "keep_buses": keep_buses,
        "event_type": event_type,
        "event_time": event_time,
        "event_time_requested": requested_time,
        "event_payload": event_payload,
        "integrator": component_integrator,
        "component_diffrax_solver": component_diffrax_solver,
        "component_rtol": component_rtol,
        "component_atol": component_atol,
        "rpnn_hidden": rpnn_hidden,
        "component_steps": component_steps,
        "voltage_residual_solver": voltage_residual_solver,
        "multirate_iterations": multirate_iterations,
    }


def _format_event_label(
    event_spec: Dict[str, Any], event_payload: Dict[str, Any], keep_buses: Iterable[int]
) -> str:
    event_type = str(event_spec["type"]).lower()
    time = float(event_spec["time"])
    if event_type == "mechanical-step":
        # Get target_bus from event_spec, not event_payload
        bus_idx = int(event_spec.get("target_bus", event_payload.get("target_bus", 0)))
        buses = list(keep_buses)
        bus_original = buses[bus_idx] if 0 <= bus_idx < len(buses) else bus_idx
        # Get magnitude from event_spec, not event_payload
        magnitude = float(event_spec.get("magnitude", event_payload.get("magnitude", 0.0)))
        return (
            f"mechanical-step ΔPm={magnitude:+.3f} p.u. at bus {bus_original} "
            f"(t={time:.4f}s)"
        )
    if event_type == "line-outage":
        bus_i = int(event_spec["bus_i"])
        bus_j = int(event_spec["bus_j"])
        return f"line-outage {bus_i}-{bus_j} (t={time:.4f}s)"
    if event_type == "bus-fault":
        bus = int(event_spec["bus"])
        g_fault = float(event_spec["fault_g"])
        b_fault = float(event_spec["fault_b"])
        return (
            f"bus-fault bus {bus} ΔG={g_fault:+.3f} ΔB={b_fault:+.3f} "
            f"(t={time:.4f}s)"
        )
    return f"{event_type} at t={time:.4f}s"


def compare_case(
    case: str,
    duration: float,
    num_points: int,
    event_spec: Dict[str, Any],
    atol: float,
    rtol: float,
    *,
    verbose: bool = False,
    seed: int = 0,
    component_integrator: str = "diffrax",
    component_diffrax_solver: str = "kvaerno5",
    component_rtol: float = 1e-6,
    component_atol: float = 1e-9,
    rpnn_hidden: int = 8,
    component_steps: int | None = None,
    voltage_residual_solver: str = "newton",
    use_jit: bool = True,
    generator_model: str = "transient",
    require_assimulo: bool = False,
    rpnn_only: bool = False,
    multirate_iterations: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    assim_ok, assim_msg = _require_assimulo_solvers()
    if rpnn_only:
        assim_ok = False
        assim_msg = assim_msg or "Assimulo execution disabled via --rpnn-only"
    if not assim_ok and require_assimulo:
        raise RuntimeError(assim_msg or "Assimulo solvers unavailable")

    requested_generator_model = generator_model
    generator_model, model_downgraded, model_note = _resolve_generator_model(
        requested_generator_model
    )

    prepared = _prepare_case(
        case,
        duration,
        num_points,
        event_spec,
        seed=seed,
        verbose=verbose,
        component_integrator=component_integrator,
        component_diffrax_solver=component_diffrax_solver,
        component_rtol=component_rtol,
        component_atol=component_atol,
        rpnn_hidden=rpnn_hidden,
        component_steps=component_steps,
        voltage_residual_solver=voltage_residual_solver,
        generator_model=generator_model,
        multirate_iterations=multirate_iterations,
    )
    keep_buses = prepared["keep_buses"]
    pandapower_net = prepared["pandapower_net"]

    assimulo_inputs = build_assimulo_inputs(
        pandapower_net, keep_buses, generator_model=generator_model
    )

    event_time_configured = float(prepared["event_time"])
    event_time_requested = float(prepared.get("event_time_requested", event_time_configured))

    times = np.linspace(0.0, duration, num_points, dtype=float)
    if times.size < 2:
        raise ValueError("Simulation timeline must contain at least two samples")
    times[0] = 0.0
    times[-1] = float(duration)
    if not np.any(np.isclose(times, event_time_configured, atol=1e-12)):
        nearest = int(np.argmin(np.abs(times - event_time_configured)))
        times[nearest] = event_time_configured
        for idx in range(1, times.size):
            if times[idx] <= times[idx - 1]:
                times[idx] = np.nextafter(times[idx - 1], float("inf"))

    if not assim_ok:
        # Return a RPNN-only summary so the script can run without Assimulo
        # installed (useful on platforms where SUNDIALS wheels are unavailable).
        rpnn_result = _simulate_with_rpnn(prepared, times, use_jit=use_jit)
        summary = {
            "case": case,
            "event": {"type": event_spec["type"], "label": _format_event_label(event_spec, {}, keep_buses)},
            "generator_model": {
                "requested": requested_generator_model,
                "effective": generator_model,
                "downgraded_for_parity": False,
                "note": "Assimulo unavailable; ran RPNN only",
            },
            "metrics": {
                "tolerance": 0.0,
                "match_within_tol": False,
                "mae_voltage_magnitude": float("nan"),
                "mae_voltage_angle": float("nan"),
                "max_abs_voltage_magnitude": float("nan"),
                "max_abs_voltage_angle": float("nan"),
                "mae_current_magnitude": float("nan"),
                "max_abs_current_magnitude": float("nan"),
                "mae_current_angle": float("nan"),
                "max_abs_current_angle": float("nan"),
                "mae_rotor_angle": None,
                "mae_rotor_speed": None,
                "max_abs_rotor_angle": None,
                "max_abs_rotor_speed": None,
            },
            "rpnn": {
                "cpu_time": float(rpnn_result.get("cpu_time", 0.0)),
                "compile_time": float(rpnn_result.get("compile_time", 0.0)),
                "macro_steps": int(len(times) - 1),
                "hidden_dim": rpnn_hidden,
                "integrator": component_integrator,
                "voltage_residual_solver": voltage_residual_solver,
                "jit_enabled": use_jit,
                "avg_newton_iterations": float(np.mean(rpnn_result.get("newton_iterations_full", 0.0)))
                if rpnn_result.get("newton_iterations_full") is not None
                else 0.0,
            },
            "assimulo": {
                "available": False,
                "message": assim_msg,
                "cpu_time": float("nan"),
                "macro_steps": None,
            },
            "diagnostics": {},
            "final_current_mismatch": {"rpnn": _final_rpnn_current_mismatch(rpnn_result["currents_network_full"], rpnn_result["currents_components_full"]), "assimulo": {}},
        }
        details = {"assimulo_available": False, "assimulo_message": assim_msg, "rpnn": rpnn_result}
        return summary, details

    assimulo_result = run_assimulo(
        assimulo_inputs,
        times,
        prepared["event_type"],
        event_time_configured,
        prepared["event_payload"],
        atol=atol,
        rtol=rtol,
    )
    assimulo_result.setdefault("wall_time", float(assimulo_result.get("cpu_time", 0.0)))
    assim_times = np.asarray(assimulo_result["times"], dtype=float)
    event_matches = np.isclose(assim_times, event_time_configured, atol=1e-9)
    if not np.any(event_matches):
        raise ValueError("Event time not aligned with Assimulo grid; cannot compare solvers")

    event_index = int(np.flatnonzero(event_matches)[0])

    actual_event_time = float(assim_times[event_index])

    rpnn_result = _simulate_with_rpnn(prepared, assim_times, use_jit=use_jit)

    component_passes = 1 + int(bool(rpnn_result.get("training_active", False)))

    component_steps_value = rpnn_result.get("component_steps")
    if component_steps_value is None:
        component_steps_value = rpnn_result.get("effective_component_steps", 0)
    component_steps_value = int(component_steps_value)
    if component_steps_value < 0:
        component_steps_value = 0

    component_evaluations_per_macro = (
        component_steps_value * component_passes if component_steps_value else 0
    )

    volt_rpnn = rpnn_result["voltages_full"]
    currents_rpnn_net = rpnn_result["currents_network_full"]
    currents_rpnn_cmp = rpnn_result["currents_components_full"]
    volt_assim_mag = assimulo_result["v_mag"].T
    volt_assim_ang = assimulo_result["v_ang"].T

    # Prepare event payload for current computation (for network topology changes)
    event_payload_for_currents: Optional[Dict[str, Any]] = None
    if prepared["event_type"] in ("line-outage", "bus-fault"):
        event_payload_for_currents = {
            "event_time": event_time_configured,
            "network_mods": prepared["event_payload"].get("network_mods", []),
        }

    assim_currents: AssimuloCurrents = compute_assimulo_currents(
        assimulo_result, assimulo_inputs, event_payload_for_currents
    )
    currents_assim_net = np.asarray(assim_currents.network, dtype=float)
    currents_assim_cmp = np.asarray(assim_currents.components, dtype=float)

    if volt_rpnn.shape[:2] != volt_assim_mag.shape:
        raise ValueError("Assimulo and RPNN time grids do not align")

    mag_diff = volt_rpnn[:, :, 0] - volt_assim_mag
    ang_diff = volt_rpnn[:, :, 1] - volt_assim_ang
    ang_diff = np.arctan2(np.sin(ang_diff), np.cos(ang_diff))

    mae_mag = float(np.mean(np.abs(mag_diff)))
    mae_ang = float(np.mean(np.abs(ang_diff)))
    mse_mag = float(np.mean(mag_diff**2))
    mse_ang = float(np.mean(ang_diff**2))
    max_mag = float(np.max(np.abs(mag_diff)))
    max_ang = float(np.max(np.abs(ang_diff)))

    # Current differences between the two solvers expressed as magnitudes of the
    # complex network currents.  This mirrors the voltage metrics above so the
    # "ΔI" headline in the textual summary refers to solver disagreement instead
    # of the per-solver jump, which is reported in the diagnostics block.
    curr_rpnn_complex = currents_rpnn_net[..., 0] + 1j * currents_rpnn_net[..., 1]
    curr_assim_complex = currents_assim_net[..., 0] + 1j * currents_assim_net[..., 1]
    curr_diff_complex = curr_rpnn_complex - curr_assim_complex

    curr_mag_rpnn = np.abs(curr_rpnn_complex)
    curr_mag_assim = np.abs(curr_assim_complex)
    curr_mag_diff = curr_mag_rpnn - curr_mag_assim

    mae_curr = float(np.mean(np.abs(curr_mag_diff)))
    mse_curr = float(np.mean(curr_mag_diff**2))
    max_curr = float(np.max(np.abs(curr_mag_diff)))

    mae_curr_complex = float(np.mean(np.abs(curr_diff_complex)))
    mse_curr_complex = float(np.mean(np.abs(curr_diff_complex) ** 2))
    max_curr_complex = float(np.max(np.abs(curr_diff_complex)))

    curr_phase_rpnn = np.angle(curr_rpnn_complex)
    curr_phase_assim = np.angle(curr_assim_complex)
    curr_phase_diff = np.arctan2(
        np.sin(curr_phase_rpnn - curr_phase_assim),
        np.cos(curr_phase_rpnn - curr_phase_assim),
    )
    mae_curr_phase = float(np.mean(np.abs(curr_phase_diff)))
    mse_curr_phase = float(np.mean(curr_phase_diff**2))
    max_curr_phase = float(np.max(np.abs(curr_phase_diff)))

    curr_rpnn_cmp_complex = currents_rpnn_cmp[..., 0] + 1j * currents_rpnn_cmp[..., 1]
    curr_assim_cmp_complex = currents_assim_cmp[..., 0] + 1j * currents_assim_cmp[..., 1]
    cmp_mag_rpnn = np.abs(curr_rpnn_cmp_complex)
    cmp_mag_assim = np.abs(curr_assim_cmp_complex)
    cmp_mag_diff = cmp_mag_rpnn - cmp_mag_assim

    mae_cmp = float(np.mean(np.abs(cmp_mag_diff)))
    mse_cmp = float(np.mean(cmp_mag_diff**2))
    max_cmp = float(np.max(np.abs(cmp_mag_diff)))

    mae_cmp_complex = float(np.mean(np.abs(curr_rpnn_cmp_complex - curr_assim_cmp_complex)))
    mse_cmp_complex = float(
        np.mean(np.abs(curr_rpnn_cmp_complex - curr_assim_cmp_complex) ** 2)
    )
    max_cmp_complex = float(
        np.max(np.abs(curr_rpnn_cmp_complex - curr_assim_cmp_complex))
    )

    rpnn_final_mismatch = _final_rpnn_current_mismatch(currents_rpnn_net, currents_rpnn_cmp)
    assim_final_mismatch = _final_assimulo_current_mismatch(
        assimulo_result, assimulo_inputs, event_payload_for_currents
    )

    rpnn_net_cmp_stats = _current_mismatch_stats(
        currents_rpnn_net, currents_rpnn_cmp, assim_times, keep_buses
    )
    assim_net_cmp_stats = _current_mismatch_stats(
        currents_assim_net, currents_assim_cmp, assim_times, keep_buses
    )

    generator_map_raw = rpnn_result.get("generator_map", {})
    generator_map: Dict[int, tuple[int, ...]] = {}
    if isinstance(generator_map_raw, dict):
        for bus_key, comp_indices in generator_map_raw.items():
            try:
                bus_int = int(bus_key)
            except (TypeError, ValueError):
                continue
            if isinstance(comp_indices, (list, tuple, np.ndarray)):
                generator_map[bus_int] = tuple(int(idx) for idx in comp_indices)
            else:
                try:
                    generator_map[bus_int] = (int(comp_indices),)
                except (TypeError, ValueError):
                    continue

    details_payload: Dict[str, Any] = {
        "times": assim_times,
        "keep_buses": prepared["keep_buses"],
        "voltages_rpnn": volt_rpnn,
        "voltages_assim_mag": volt_assim_mag,
        "voltages_assim_ang": volt_assim_ang,
        "currents_rpnn_network": currents_rpnn_net,
        "currents_rpnn_components": currents_rpnn_cmp,
        "currents_assim_network": currents_assim_net,
        "currents_assim_components": currents_assim_cmp,
        "assimulo": assimulo_result,
        "rpnn_states": rpnn_result["states"],
        "generator_map": {k: list(v) for k, v in generator_map.items()},
        "assimulo_inputs": assimulo_inputs,
        "plot_num_points": int(num_points),
        "generator_model_requested": requested_generator_model,
        "generator_model_effective": generator_model,
        "generator_model_downgraded": model_downgraded,
        "generator_model_note": model_note,
        "event_payload_for_currents": event_payload_for_currents,
    }

    rpnn_delta, rpnn_omega, assim_delta, assim_omega, gen_labels = _extract_machine_series(
        details_payload
    )

    if rpnn_delta.size and assim_delta.size:
        delta_diff = rpnn_delta - assim_delta
        mae_delta = float(np.mean(np.abs(delta_diff)))
        mse_delta = float(np.mean(delta_diff**2))
        max_delta = float(np.max(np.abs(delta_diff)))
        peak_delta_rpnn = float(np.max(np.abs(rpnn_delta)))
        peak_delta_assim = float(np.max(np.abs(assim_delta)))
    else:
        mae_delta = mse_delta = max_delta = peak_delta_rpnn = peak_delta_assim = 0.0

    if rpnn_omega.size and assim_omega.size:
        omega_diff = rpnn_omega - assim_omega
        mae_omega = float(np.mean(np.abs(omega_diff)))
        mse_omega = float(np.mean(omega_diff**2))
        max_omega = float(np.max(np.abs(omega_diff)))
        peak_omega_rpnn = float(np.max(np.abs(rpnn_omega)))
        peak_omega_assim = float(np.max(np.abs(assim_omega)))
        final_omega_diff = float(
            np.max(np.abs(rpnn_omega[-1] - assim_omega[-1]))
        )
    else:
        mae_omega = mse_omega = max_omega = 0.0
        peak_omega_rpnn = peak_omega_assim = final_omega_diff = 0.0

    rpnn_iters = np.asarray(rpnn_result["newton_iterations_full"], dtype=int)
    rpnn_avg_iter = float(rpnn_iters.mean()) if rpnn_iters.size else 0.0
    newton_limit_hits = np.asarray(rpnn_result.get("newton_limit_hits"), dtype=bool)
    max_newton_iter = int(rpnn_result.get("voltage_residual_max_iter", 0))
    newton_limit_reached = bool(newton_limit_hits.size and np.any(newton_limit_hits))
    times = assim_times
    rpnn_times = np.asarray(rpnn_result["times_full"], dtype=float)
    rpnn_current_delta = np.asarray(rpnn_result["currents_mismatch_full"], dtype=float)
    rpnn_steps = int(len(times) - 1)

    assim_stats = assimulo_result["stats"]
    assim_steps = _get_stat(assim_stats, "steps", "nsteps")
    assim_nonlin = _get_stat(assim_stats, "nonlin_solv_iters", "nonlin_iters", "nniter")
    assim_avg_iter = float(assim_nonlin / assim_steps) if assim_steps and assim_nonlin else None

    event_spec_for_label = dict(event_spec)
    event_spec_for_label["time"] = actual_event_time
    event_label = _format_event_label(
        event_spec_for_label, prepared["event_payload"], keep_buses
    )
    match_tol = 1e-9
    matches = mae_mag < match_tol and mae_ang < match_tol

    # Quantify the current jump precisely at the disturbance instant.  The
    # simulator history stores the post-event state at
    # ``event_index`` (the sample located exactly at the Assimulo event time).
    # The
    # last sample strictly before the disturbance therefore sits at
    # ``event_index - 1``.  Using the generic "first value after the event" and
    # "last value before the event" indices would span the entire macro step
    # surrounding the disturbance (~50 ms with the default 21-point grid) and
    # vastly overestimate the instantaneous jump.  Aligning the indices with the
    # event samples keeps the diagnostic focused on the physical discontinuity.

    pre_idx = int(max(event_index - 1, 0))
    # Guard against pathological setups where the event happens exactly at the
    # horizon end.  In that case we simply reuse the last available sample.
    post_idx = int(min(event_index, len(times) - 1))

    rpnn_jump_net_vec = currents_rpnn_net[post_idx] - currents_rpnn_net[pre_idx]
    rpnn_jump_cmp_vec = currents_rpnn_cmp[post_idx] - currents_rpnn_cmp[pre_idx]
    assim_jump_net_vec = currents_assim_net[post_idx] - currents_assim_net[pre_idx]
    assim_jump_cmp_vec = currents_assim_cmp[post_idx] - currents_assim_cmp[pre_idx]

    rpnn_jump_net = np.linalg.norm(rpnn_jump_net_vec, axis=-1)
    rpnn_jump_cmp = np.linalg.norm(rpnn_jump_cmp_vec, axis=-1)
    assim_jump_net = np.linalg.norm(assim_jump_net_vec, axis=-1)
    assim_jump_cmp = np.linalg.norm(assim_jump_cmp_vec, axis=-1)

    keep_buses_arr = np.asarray(keep_buses, dtype=int)

    def _bus_descriptor(index: int) -> Dict[str, int]:
        label = int(keep_buses_arr[index]) if 0 <= index < keep_buses_arr.size else int(index)
        return {"index": int(index), "label": label}

    jump_diff_net = rpnn_jump_net - assim_jump_net
    safe_net_denom = np.where(np.abs(assim_jump_net) < 1e-15, np.nan, assim_jump_net)
    jump_ratio_net = np.divide(rpnn_jump_net, safe_net_denom)
    jump_diff_cmp = rpnn_jump_cmp - assim_jump_cmp
    safe_cmp_denom = np.where(np.abs(assim_jump_cmp) < 1e-15, np.nan, assim_jump_cmp)
    jump_ratio_cmp = np.divide(rpnn_jump_cmp, safe_cmp_denom)

    max_rpnn_idx = int(np.argmax(rpnn_jump_net)) if rpnn_jump_net.size else -1
    max_assim_idx = int(np.argmax(assim_jump_net)) if assim_jump_net.size else -1
    max_diff_idx = int(np.argmax(jump_diff_net)) if jump_diff_net.size else -1
    min_diff_idx = int(np.argmin(jump_diff_net)) if jump_diff_net.size else -1

    rpnn_residual_pre = np.linalg.norm(
        currents_rpnn_net[pre_idx] - currents_rpnn_cmp[pre_idx], axis=-1
    )
    rpnn_residual_post = np.linalg.norm(
        currents_rpnn_net[post_idx] - currents_rpnn_cmp[post_idx], axis=-1
    )
    assim_residual_pre = np.linalg.norm(
        currents_assim_net[pre_idx] - currents_assim_cmp[pre_idx], axis=-1
    )
    assim_residual_post = np.linalg.norm(
        currents_assim_net[post_idx] - currents_assim_cmp[post_idx], axis=-1
    )

    rpnn_voltage_jump = volt_rpnn[post_idx] - volt_rpnn[pre_idx]
    assim_voltage_mag_jump = volt_assim_mag[post_idx] - volt_assim_mag[pre_idx]
    assim_voltage_ang_jump = volt_assim_ang[post_idx] - volt_assim_ang[pre_idx]

    curr_gap_pre = currents_rpnn_net[pre_idx] - currents_assim_net[pre_idx]
    curr_gap_post = currents_rpnn_net[post_idx] - currents_assim_net[post_idx]

    rpnn_residual_delta = rpnn_residual_post - rpnn_residual_pre
    assim_residual_delta = assim_residual_post - assim_residual_pre

    curr_gap_mag = np.abs(curr_diff_complex)
    max_gap_per_step = np.max(curr_gap_mag, axis=-1) if curr_gap_mag.size else np.zeros((0,))
    mean_gap_per_step = np.mean(curr_gap_mag, axis=-1) if curr_gap_mag.size else np.zeros((0,))

    rpnn_residual_per_sample = np.linalg.norm(rpnn_current_delta, axis=-1)

    def _collapse_per_step(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not series.size:
            return np.zeros((0,)), np.zeros((0,))
        if series.ndim <= 1:
            return series.astype(float), series.astype(float)
        axes = tuple(range(1, series.ndim))
        max_vals = np.max(series, axis=axes)
        mean_vals = np.mean(series, axis=axes)
        return max_vals.astype(float), mean_vals.astype(float)

    (
        rpnn_residual_max_per_step,
        rpnn_residual_mean_per_step,
    ) = _collapse_per_step(rpnn_residual_per_sample)

    assim_net_minus_cmp_full = currents_assim_net - currents_assim_cmp
    assim_residual_per_sample = np.linalg.norm(assim_net_minus_cmp_full, axis=-1)
    (
        assim_residual_max_per_step,
        assim_residual_mean_per_step,
    ) = _collapse_per_step(assim_residual_per_sample)

    divergence_diag: Dict[str, Any] | None = None
    if max_gap_per_step.size:
        max_idx = int(np.argmax(max_gap_per_step))
        pre_window = int(max(pre_idx + 1, 1))
        baseline = float(np.max(max_gap_per_step[:pre_window]))
        threshold = max(baseline * 10.0, baseline + 1e-9, 1e-9)
        first_idx: int | None = None
        for idx in range(event_index, max_gap_per_step.size):
            if max_gap_per_step[idx] > threshold:
                first_idx = int(idx)
                break
        top_count = min(3, max_gap_per_step.size)
        top_indices = np.argsort(max_gap_per_step)[-top_count:][::-1]
        top_entries: list[Dict[str, Any]] = []
        for idx in top_indices:
            entry = {
                "index": int(idx),
                "time": float(times[idx]),
                "max_gap": float(max_gap_per_step[idx]),
                "mean_gap": float(mean_gap_per_step[idx]) if mean_gap_per_step.size else 0.0,
            }
            if idx < rpnn_iters.size:
                entry["newton_iters"] = int(rpnn_iters[idx])
            if idx < rpnn_residual_max_per_step.size:
                entry["residual_max"] = float(rpnn_residual_max_per_step[idx])
                entry["residual_mean"] = float(rpnn_residual_mean_per_step[idx])
            top_entries.append(entry)

        divergence_diag = {
            "baseline_pre_event": baseline,
            "threshold": threshold,
            "max_gap": {
                "index": max_idx,
                "time": float(times[max_idx]),
                "value": float(max_gap_per_step[max_idx]),
                "mean_gap": float(mean_gap_per_step[max_idx]) if mean_gap_per_step.size else 0.0,
                "newton_iters": int(rpnn_iters[max_idx]) if max_idx < rpnn_iters.size else None,
                "residual_max": float(rpnn_residual_max_per_step[max_idx])
                if max_idx < rpnn_residual_max_per_step.size
                else None,
            },
            "first_exceedance": (
                {
                    "index": int(first_idx),
                    "time": float(times[first_idx]),
                    "value": float(max_gap_per_step[first_idx]),
                    "mean_gap": float(mean_gap_per_step[first_idx]) if mean_gap_per_step.size else 0.0,
                    "newton_iters": int(rpnn_iters[first_idx])
                    if first_idx is not None and first_idx < rpnn_iters.size
                    else None,
                    "residual_max": float(rpnn_residual_max_per_step[first_idx])
                    if first_idx is not None and first_idx < rpnn_residual_max_per_step.size
                    else None,
                }
                if first_idx is not None
                else None
            ),
            "mean_gap_post_event": float(
                np.mean(max_gap_per_step[event_index:]) if event_index < max_gap_per_step.size else 0.0
            ),
            "top_gap_steps": top_entries,
        }

    residual_diag: Dict[str, Any] | None = None
    if rpnn_residual_max_per_step.size or assim_residual_max_per_step.size:
        def _build_residual_stats(
            max_series: np.ndarray,
            mean_series: np.ndarray,
        ) -> Dict[str, Any]:
            if not max_series.size:
                return {}
            max_idx_local = int(np.argmax(max_series))
            preview_count = min(3, max_series.size)
            preview_idx = np.argsort(max_series)[-preview_count:][::-1]
            preview: list[Dict[str, Any]] = []
            for idx in preview_idx:
                entry = {
                    "index": int(idx),
                    "time": float(times[idx]),
                    "value": float(max_series[idx]),
                    "mean": float(mean_series[idx]) if mean_series.size else 0.0,
                }
                if idx < rpnn_iters.size:
                    entry["newton_iters"] = int(rpnn_iters[idx])
                preview.append(entry)
            def _sample(series: np.ndarray, index: int) -> float | None:
                if 0 <= index < series.size:
                    return float(series[index])
                return None
            return {
                "max": {
                    "index": max_idx_local,
                    "time": float(times[max_idx_local]),
                    "value": float(max_series[max_idx_local]),
                    "mean": float(mean_series[max_idx_local]) if mean_series.size else 0.0,
                    "newton_iters": int(rpnn_iters[max_idx_local])
                    if max_idx_local < rpnn_iters.size
                    else None,
                },
                "event_window": {
                    "pre": _sample(max_series, pre_idx),
                    "event": _sample(max_series, event_index),
                    "post": _sample(max_series, post_idx),
                },
                "mean": float(np.mean(max_series)),
                "median": float(np.median(max_series)),
                "preview": preview,
            }

        residual_diag = {}
        rpnn_stats = _build_residual_stats(
            rpnn_residual_max_per_step,
            rpnn_residual_mean_per_step,
        )
        if rpnn_stats:
            residual_diag["rpnn"] = rpnn_stats
        assim_stats = _build_residual_stats(
            assim_residual_max_per_step,
            assim_residual_mean_per_step,
        )
        if assim_stats:
            residual_diag["assimulo"] = assim_stats

    schedule_alignment = rpnn_result.get("schedule_alignment")

    diagnostics = {
        "pre_event_index": pre_idx,
        "post_event_index": post_idx,
        "event_index": event_index,
        "rpnn_current_jump_per_bus": rpnn_jump_net.tolist(),
        "assimulo_current_jump_per_bus": assim_jump_net.tolist(),
        "rpnn_component_jump_per_bus": rpnn_jump_cmp.tolist(),
        "assimulo_component_jump_per_bus": assim_jump_cmp.tolist(),
        "rpnn_current_jump_vector": rpnn_jump_net_vec.tolist(),
        "assimulo_current_jump_vector": assim_jump_net_vec.tolist(),
        "rpnn_component_jump_vector": rpnn_jump_cmp_vec.tolist(),
        "assimulo_component_jump_vector": assim_jump_cmp_vec.tolist(),
        "rpnn_current_jump_max": float(np.max(rpnn_jump_net)),
        "assimulo_current_jump_max": float(np.max(assim_jump_net)),
        "rpnn_component_jump_max": float(np.max(rpnn_jump_cmp)),
        "assimulo_component_jump_max": float(np.max(assim_jump_cmp)),
        "rpnn_voltage_jump": rpnn_voltage_jump.tolist(),
        "assimulo_voltage_magnitude_jump": assim_voltage_mag_jump.tolist(),
        "assimulo_voltage_angle_jump": assim_voltage_ang_jump.tolist(),
        "current_gap_pre": curr_gap_pre.tolist(),
        "current_gap_post": curr_gap_post.tolist(),
        "rpnn_residual_pre": rpnn_residual_pre.tolist(),
        "rpnn_residual_post": rpnn_residual_post.tolist(),
        "assimulo_residual_pre": assim_residual_pre.tolist(),
        "assimulo_residual_post": assim_residual_post.tolist(),
        "rpnn_current_jump_difference_per_bus": jump_diff_net.tolist(),
        "rpnn_current_jump_ratio_per_bus": [
            None if not np.isfinite(val) else float(val) for val in jump_ratio_net
        ],
        "rpnn_component_jump_difference_per_bus": jump_diff_cmp.tolist(),
        "rpnn_component_jump_ratio_per_bus": [
            None if not np.isfinite(val) else float(val) for val in jump_ratio_cmp
        ],
        "rpnn_current_jump_argmax": {
            **_bus_descriptor(max_rpnn_idx),
            "value": float(rpnn_jump_net[max_rpnn_idx]) if max_rpnn_idx >= 0 else 0.0,
        },
        "assimulo_current_jump_argmax": {
            **_bus_descriptor(max_assim_idx),
            "value": float(assim_jump_net[max_assim_idx]) if max_assim_idx >= 0 else 0.0,
        },
        "current_jump_difference_stats": {
            "mean": float(np.mean(jump_diff_net)) if jump_diff_net.size else 0.0,
            "std": float(np.std(jump_diff_net)) if jump_diff_net.size else 0.0,
            "max_positive": {
                **_bus_descriptor(max_diff_idx),
                "value": float(jump_diff_net[max_diff_idx]) if max_diff_idx >= 0 else 0.0,
                "ratio": (
                    float(jump_ratio_net[max_diff_idx])
                    if max_diff_idx >= 0 and np.isfinite(jump_ratio_net[max_diff_idx])
                    else None
                ),
            },
            "max_negative": {
                **_bus_descriptor(min_diff_idx),
                "value": float(jump_diff_net[min_diff_idx]) if min_diff_idx >= 0 else 0.0,
                "ratio": (
                    float(jump_ratio_net[min_diff_idx])
                    if min_diff_idx >= 0 and np.isfinite(jump_ratio_net[min_diff_idx])
                    else None
                ),
            },
        },
        "rpnn_residual_delta": rpnn_residual_delta.tolist(),
        "assimulo_residual_delta": assim_residual_delta.tolist(),
        "current_difference_mae": mae_curr,
        "current_difference_mse": mse_curr,
        "current_difference_max": max_curr,
        "current_difference_mae_complex": mae_curr_complex,
        "current_difference_mse_complex": mse_curr_complex,
        "current_difference_max_complex": max_curr_complex,
        "current_difference_mae_angle": mae_curr_phase,
        "current_difference_mse_angle": mse_curr_phase,
        "current_difference_max_angle": max_curr_phase,
        "component_current_difference_mae": mae_cmp,
        "component_current_difference_mse": mse_cmp,
        "component_current_difference_max": max_cmp,
        "component_current_difference_mae_complex": mae_cmp_complex,
        "component_current_difference_mse_complex": mse_cmp_complex,
        "component_current_difference_max_complex": max_cmp_complex,
        "event_time_requested": event_time_requested,
        "event_time_configured": event_time_configured,
        "event_time_actual": actual_event_time,
        "event_time_error": actual_event_time - event_time_requested,
    }

    if divergence_diag is not None:
        diagnostics["solver_divergence"] = divergence_diag

    if residual_diag is not None:
        diagnostics["residual_trace"] = residual_diag

    # Compare generator mechanical power jumps across the disturbance so we can
    # confirm that both simulators apply the same ΔPm and quantify any drift
    # introduced by the component integrator.
    gen_buses_full = np.asarray(assimulo_inputs.gen_buses, dtype=int)
    states_assim = np.asarray(assimulo_result["states"], dtype=float)
    rpnn_states_full = np.asarray(rpnn_result["states_full"], dtype=float)
    mech_power_diag: dict[str, Any] | None = None
    if gen_buses_full.size and states_assim.ndim == 2 and rpnn_states_full.ndim == 4:
        n_gen = int(gen_buses_full.size)
        state_size_diag = int(assimulo_inputs.state_size)
        n_expect = n_gen * state_size_diag
        # P_m is at index 4 for classic model, index 5 for transient model
        pm_index = 5 if assimulo_inputs.generator_model == "transient" else 4
        if states_assim.shape[0] == n_expect:
            state_matrix = _split_assimulo_generator_states(states_assim, n_gen, state_size_diag)
            assim_pm_series = state_matrix[:, pm_index, :].T
            rpnn_pm_delta: list[float] = []
            assim_pm_delta: list[float] = []
            rpnn_pm_pre_vals: list[float] = []
            rpnn_pm_post_vals: list[float] = []
            assim_pm_pre_vals: list[float] = []
            assim_pm_post_vals: list[float] = []
            pm_labels: list[int] = []
            for gen_idx, bus_idx in enumerate(gen_buses_full.tolist()):
                comp_indices = generator_map.get(int(bus_idx))
                if not comp_indices:
                    continue
                comp_idx = int(comp_indices[0])
                if (
                    bus_idx >= rpnn_states_full.shape[1]
                    or comp_idx >= rpnn_states_full.shape[2]
                ):
                    continue
                rpnn_series = rpnn_states_full[:, bus_idx, comp_idx, pm_index]
                rpnn_pre = float(rpnn_series[pre_idx])
                rpnn_post = float(rpnn_series[post_idx])
                assim_pre = float(assim_pm_series[pre_idx, gen_idx])
                assim_post = float(assim_pm_series[post_idx, gen_idx])
                rpnn_pm_delta.append(rpnn_post - rpnn_pre)
                assim_pm_delta.append(assim_post - assim_pre)
                rpnn_pm_pre_vals.append(rpnn_pre)
                rpnn_pm_post_vals.append(rpnn_post)
                assim_pm_pre_vals.append(assim_pre)
                assim_pm_post_vals.append(assim_post)
                pm_labels.append(int(keep_buses_arr[bus_idx]))
            if pm_labels:
                mech_power_diag = {
                    "labels": pm_labels,
                    "rpnn": {
                        "delta": rpnn_pm_delta,
                        "pre": rpnn_pm_pre_vals,
                        "post": rpnn_pm_post_vals,
                    },
                    "assimulo": {
                        "delta": assim_pm_delta,
                        "pre": assim_pm_pre_vals,
                        "post": assim_pm_post_vals,
                    },
                }
    if mech_power_diag is not None:
        diagnostics["mechanical_power_jump"] = mech_power_diag

    if schedule_alignment is not None:
        diagnostics["rpnn_schedule_alignment"] = schedule_alignment

    neighbour_indices = [idx for idx in (event_index - 1, event_index, event_index + 1)
                         if 0 <= idx < len(times)]
    event_neighbour_diffs = []
    for idx in neighbour_indices:
        event_neighbour_diffs.append(
            {
                "index": int(idx),
                "time": float(times[idx]),
                "mean_abs_mag_diff": float(np.mean(np.abs(mag_diff[idx]))),
                "max_abs_mag_diff": float(np.max(np.abs(mag_diff[idx]))),
                "mean_abs_ang_diff": float(np.mean(np.abs(ang_diff[idx]))),
                "max_abs_ang_diff": float(np.max(np.abs(ang_diff[idx]))),
            }
        )

    diagnostics["event_neighbour_differences"] = event_neighbour_diffs
    diagnostics["peak_delta_rpnn"] = peak_delta_rpnn
    diagnostics["peak_delta_assimulo"] = peak_delta_assim
    diagnostics["peak_omega_rpnn"] = peak_omega_rpnn
    diagnostics["peak_omega_assimulo"] = peak_omega_assim
    diagnostics["final_omega_difference"] = final_omega_diff

    if rpnn_iters.size:
        limit_indices = np.flatnonzero(newton_limit_hits).tolist()
        diagnostics["rpnn_newton_iterations"] = {
            "mean": float(rpnn_iters.mean()),
            "std": float(rpnn_iters.std()),
            "min": int(rpnn_iters.min()),
            "max": int(rpnn_iters.max()),
            "event_step": int(rpnn_iters[event_index]) if 0 <= event_index < rpnn_iters.size else None,
            "pre_event_step": int(rpnn_iters[pre_idx]) if 0 <= pre_idx < rpnn_iters.size else None,
            "post_event_step": int(rpnn_iters[post_idx]) if 0 <= post_idx < rpnn_iters.size else None,
            "limit_threshold": max_newton_iter,
            "limit_reached": newton_limit_reached,
            "limit_reached_count": int(len(limit_indices)),
            "limit_reached_indices": limit_indices,
        }

    data_checks: Dict[str, Any] = {}
    data_checks["generator_model_requested"] = requested_generator_model
    data_checks["generator_model_effective"] = generator_model
    data_checks["generator_model_downgraded"] = model_downgraded
    if currents_rpnn_net.shape == currents_rpnn_cmp.shape == rpnn_current_delta.shape:
        rpnn_diff = currents_rpnn_net - currents_rpnn_cmp
        rpnn_mismatch_error = rpnn_diff - rpnn_current_delta
        rpnn_max_err = (
            float(np.max(np.abs(rpnn_mismatch_error)))
            if rpnn_mismatch_error.size
            else 0.0
        )
        rpnn_tol = float(rpnn_result.get("voltage_residual_tol", 0.0))
        if not np.isfinite(rpnn_tol):
            rpnn_tol = 0.0
        rpnn_tol = max(rpnn_tol, 1e-12)
        data_checks["rpnn_current_mismatch_consistent"] = bool(rpnn_max_err <= rpnn_tol)
        data_checks["rpnn_current_mismatch_max_abs_error"] = rpnn_max_err
        data_checks["rpnn_current_mismatch_tolerance"] = rpnn_tol
    else:
        data_checks["rpnn_current_mismatch_consistent"] = False
        data_checks["rpnn_current_mismatch_shapes"] = {
            "network": list(currents_rpnn_net.shape),
            "components": list(currents_rpnn_cmp.shape),
            "stored": list(rpnn_current_delta.shape),
        }

    assim_max_err = float(
        np.max(np.abs(assim_net_minus_cmp_full)) if assim_net_minus_cmp_full.size else 0.0
    )
    assim_tol = float(assimulo_result.get("atol", 0.0))
    if not np.isfinite(assim_tol):
        assim_tol = 0.0
    assim_tol = max(assim_tol, 1e-12)
    data_checks["assimulo_current_mismatch_consistent"] = bool(assim_max_err <= assim_tol)
    data_checks["assimulo_current_mismatch_max_abs_error"] = assim_max_err
    data_checks["assimulo_current_mismatch_tolerance"] = assim_tol

    if rpnn_times.shape == assim_times.shape:
        times_diff = float(np.max(np.abs(rpnn_times - assim_times))) if rpnn_times.size else 0.0
        data_checks["timeline_max_abs_difference"] = times_diff
    diagnostics["data_checks"] = data_checks

    timing_summary = {
        "rpnn": {
            "execute_time": float(rpnn_result["cpu_time"]),
            "compile_time": float(rpnn_result.get("compile_time", 0.0)),
            "macro_steps": rpnn_steps,
            "component_passes": component_passes,
            "measurement": (
                "time.perf_counter around the JIT-compiled _run_scan call"
                if use_jit
                else "time.perf_counter around Simulator._run_scan"
            ),
        },
        "assimulo": {
            "wall_time": float(assimulo_result["cpu_time"]),
            "solver_cpu_time": float(
                assimulo_result.get("solver_cpu_time", float("nan"))
            ),
            "macro_steps": int(len(assimulo_result["times"]) - 1),
            "measurement": (
                "time.perf_counter covering the pre- and post-event IDA solves"
            ),
        },
    }

    summary = {
        "case": rpnn_result["case_tag"],
        "generator_model": {
            "requested": requested_generator_model,
            "effective": generator_model,
            "downgraded_for_parity": model_downgraded,
            "note": model_note,
        },
        "event": {
            "type": rpnn_result["event_type"],
            "time": actual_event_time,
            "requested_time": rpnn_result.get("event_time_requested", event_time_requested),
            "configured_time": event_time_configured,
            "label": event_label,
        },
        "keep_buses": [int(b) for b in keep_buses],
        "rpnn": {
            "cpu_time": rpnn_result["cpu_time"],
            "compile_time": rpnn_result["compile_time"],
            "macro_steps": rpnn_steps,
            "avg_newton_iterations": rpnn_avg_iter,
            "iterations": rpnn_iters.tolist(),
            "times": rpnn_times.tolist(),
            "current_mismatch": rpnn_current_delta.tolist(),
            "integrator": rpnn_result.get("integrator", "diffrax"),
            "diffrax_solver": rpnn_result.get("component_diffrax_solver", "kvaerno5"),
            "rtol": rpnn_result.get("component_rtol", 1e-6),
            "atol": rpnn_result.get("component_atol", 1e-9),
            "hidden_dim": rpnn_result.get("rpnn_hidden", 8),
            "jit_enabled": rpnn_result.get("jit_enabled", True),
            "component_passes_per_step": component_passes,
            "voltage_residual_solver": rpnn_result.get(
                "voltage_residual_solver", "newton"
            ),
            "max_newton_iterations": max_newton_iter,
            "newton_limit_hits": newton_limit_hits.tolist(),
            "newton_limit_reached": newton_limit_reached,
            "divergence": divergence_diag,
            "residual_stats": residual_diag.get("rpnn") if residual_diag else None,
            "voltage_residual_tol": float(
                rpnn_result.get("voltage_residual_tol", float("nan"))
            ),
            "voltage_residual_success_slack": float(
                rpnn_result.get("voltage_residual_success_slack", float("nan"))
            ),
            "voltage_residual_throw_on_fail": bool(
                rpnn_result.get("voltage_residual_throw_on_fail", False)
            ),
        },
        "assimulo": {
            "cpu_time": assimulo_result["cpu_time"],
            "wall_time": float(assimulo_result.get("wall_time", assimulo_result["cpu_time"])),
            "solver_cpu_time": float(assimulo_result.get("solver_cpu_time", 0.0)),
            "macro_steps": int(len(assimulo_result["times"]) - 1),
            "avg_newton_iterations": assim_avg_iter,
            "stats": assim_stats,
            "residual_stats": residual_diag.get("assimulo") if residual_diag else None,
            "atol": float(atol),
            "rtol": float(rtol),
        },
        "metrics": {
            "mae_voltage_magnitude": mae_mag,
            "mae_voltage_angle": mae_ang,
            "mse_voltage_magnitude": mse_mag,
            "mse_voltage_angle": mse_ang,
            "mae_current_magnitude": mae_curr,
            "mse_current_magnitude": mse_curr,
            "max_abs_current_magnitude": max_curr,
            "mae_current_angle": mae_curr_phase,
            "mse_current_angle": mse_curr_phase,
            "max_abs_current_angle": max_curr_phase,
            "mae_component_current_magnitude": mae_cmp,
            "mse_component_current_magnitude": mse_cmp,
            "max_abs_component_current_magnitude": max_cmp,
            "rpnn_network_component_gap": rpnn_net_cmp_stats,
            "assimulo_network_component_gap": assim_net_cmp_stats,
            "max_abs_voltage_magnitude": max_mag,
            "max_abs_voltage_angle": max_ang,
            "mae_rotor_angle": mae_delta,
            "mse_rotor_angle": mse_delta,
            "max_abs_rotor_angle": max_delta,
            "mae_rotor_speed": mae_omega,
            "mse_rotor_speed": mse_omega,
            "max_abs_rotor_speed": max_omega,
            "match_within_tol": matches,
            "tolerance": match_tol,
            "rpnn_final_current_loss": rpnn_final_mismatch["loss"],
            "assimulo_final_current_loss": assim_final_mismatch["loss"],
            "rpnn_component_passes_per_step": component_passes,
            "rpnn_component_steps": component_steps_value,
            "rpnn_component_evaluations_per_macro": component_evaluations_per_macro,
        },
        "diagnostics": diagnostics,
        "final_current_mismatch": {
            "rpnn": rpnn_final_mismatch,
            "assimulo": assim_final_mismatch,
        },
        "timing": timing_summary,
    }

    details_payload["rpnn_delta"] = rpnn_delta
    details_payload["rpnn_omega"] = rpnn_omega
    details_payload["assimulo_delta"] = assim_delta
    details_payload["assimulo_omega"] = assim_omega
    details_payload["generator_labels"] = gen_labels

    details = details_payload

    return summary, details


def _slugify(label: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", label.lower())
    cleaned = cleaned.strip("_")
    return cleaned or "comparison"


def _split_assimulo_generator_states(states: np.ndarray, n_gen: int, state_size: int) -> np.ndarray:
    """Return generator-by-state slices from Assimulo's stacked state matrix.

    Parameters
    ----------
    states : np.ndarray
        Assimulo differential states with shape (n_state, n_time)
    n_gen : int
        Number of generators
    state_size : int
        Number of differential states per generator (5 for classic, 9 for transient)
    """

    arr = np.asarray(states, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected Assimulo differential states with shape (n_state, n_time); got {arr.shape}"
        )
    expected = state_size * n_gen
    if arr.shape[0] != expected:
        raise ValueError(
            "Assimulo state vector length does not match generator count; "
            f"expected {expected}, received {arr.shape[0]}"
        )
    # Assimulo stacks the differential machine states for each generator in order
    # along the leading axis.  Slice them explicitly instead of relying on reshape order.
    return np.stack([arr[idx * state_size : (idx + 1) * state_size, :] for idx in range(n_gen)], axis=0)


def _extract_machine_series(
    details: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    times = np.asarray(details["times"], dtype=float)
    assim_inputs = details["assimulo_inputs"]
    gen_buses = np.asarray(assim_inputs.gen_buses, dtype=int)
    n_gen = gen_buses.size
    n_times = times.size
    state_size = int(assim_inputs.state_size)

    if n_gen == 0:
        empty = np.zeros((n_times, 0), dtype=float)
        return empty, empty, empty, empty, []

    states_assim = np.asarray(details["assimulo"]["states"], dtype=float)
    state_matrix = _split_assimulo_generator_states(states_assim, n_gen, state_size)
    assim_delta = state_matrix[:, 0, :].T
    assim_omega = state_matrix[:, 1, :].T

    rpnn_states = np.asarray(details["rpnn_states"], dtype=float)
    generator_map = {int(k): tuple(v) for k, v in details["generator_map"].items()}
    keep_buses = list(details["keep_buses"])

    rpnn_delta: list[np.ndarray] = []
    rpnn_omega: list[np.ndarray] = []
    labels: list[int] = []

    for bus_idx in gen_buses.tolist():
        comps = generator_map.get(int(bus_idx))
        if not comps:
            raise ValueError(
                f"No RPNN generator component mapped to reduced bus index {bus_idx}"
            )
        comp_idx = int(comps[0])
        rpnn_delta.append(rpnn_states[:, bus_idx, comp_idx, 0])
        rpnn_omega.append(rpnn_states[:, bus_idx, comp_idx, 1])
        labels.append(int(keep_buses[bus_idx]))

    rpnn_delta_arr = np.stack(rpnn_delta, axis=1)
    rpnn_omega_arr = np.stack(rpnn_omega, axis=1)

    return rpnn_delta_arr, rpnn_omega_arr, assim_delta, assim_omega, labels


def plot_comparison(
    summary: Dict[str, Any], details: Dict[str, Any], output_dir: Path
) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Matplotlib is required for plotting comparisons; install it to enable "
            "the --plot-dir option."
        ) from exc

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_times = np.asarray(details["times"], dtype=float)
    volt_rpnn_full = np.asarray(details["voltages_rpnn"], dtype=float)
    volt_assim_mag_full = np.asarray(details["voltages_assim_mag"], dtype=float)
    volt_assim_ang_full = np.asarray(details["voltages_assim_ang"], dtype=float)
    curr_rpnn_full = np.asarray(details["currents_rpnn_network"], dtype=float)
    if "currents_assim_network" in details:
        curr_assim_full = np.asarray(details["currents_assim_network"], dtype=float)
    else:
        curr_assim_full = compute_assimulo_currents(
            details["assimulo"],
            details["assimulo_inputs"],
            details.get("event_payload_for_currents"),
        ).network
    bus_labels = [int(b) for b in details["keep_buses"]]

    # Always visualise on the native simulator sampling grid so that the plots reflect
    # the exact evaluation points produced by each solver.
    plot_times = base_times

    def _prepare_series(data: np.ndarray, *, unwrap: bool = False) -> np.ndarray:
        arr = np.asarray(data, dtype=float)
        if unwrap:
            arr = np.unwrap(arr, axis=0)
        return arr

    volt_rpnn_mag = _prepare_series(volt_rpnn_full[..., 0])
    volt_rpnn_ang = _prepare_series(volt_rpnn_full[..., 1], unwrap=True)
    volt_assim_mag = _prepare_series(volt_assim_mag_full)
    volt_assim_ang = _prepare_series(volt_assim_ang_full, unwrap=True)
    curr_rpnn = _prepare_series(curr_rpnn_full)
    curr_assim = _prepare_series(curr_assim_full)

    prefix = _slugify(f"{summary['case']}_{summary['event']['label']}")
    saved_paths: list[Path] = []

    cmap = plt.get_cmap("tab20", max(len(bus_labels), 1))

    fig_v, axes_v = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    event_time = float(summary["event"]["time"])
    for idx, bus in enumerate(bus_labels):
        color = cmap(idx)
        axes_v[0].plot(plot_times, volt_rpnn_mag[:, idx], color=color, linewidth=1.3)
        axes_v[0].plot(
            plot_times,
            volt_assim_mag[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.1,
        )
        axes_v[1].plot(plot_times, volt_rpnn_ang[:, idx], color=color, linewidth=1.3)
        axes_v[1].plot(
            plot_times,
            volt_assim_ang[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.1,
        )

    for ax in axes_v:
        ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
    title = f"{summary['case']} - {summary['event']['label']}"
    axes_v[0].set_title(f"Voltage magnitude comparison ({title})")
    axes_v[0].set_ylabel("|V| [p.u.]")
    axes_v[1].set_ylabel("∠V [rad]")
    axes_v[1].set_xlabel("Time [s]")
    for ax in axes_v:
        ax.grid(True, which="both", linestyle=":", linewidth=0.6)

    bus_handles = [
        Line2D([0], [0], color=cmap(idx), lw=2, label=f"Bus {bus}")
        for idx, bus in enumerate(bus_labels)
    ]
    method_handles = [
        Line2D([0], [0], color="k", lw=2, linestyle="-", label="RPNN"),
        Line2D([0], [0], color="k", lw=2, linestyle="--", label="Assimulo"),
    ]
    if bus_handles:
        bus_legend = axes_v[0].legend(
            handles=bus_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize="x-small",
            title="Bus",
        )
        axes_v[0].add_artist(bus_legend)
    axes_v[0].legend(handles=method_handles, loc="upper right", fontsize="small", title="Solver")

    voltage_path = output_path / f"{prefix}_voltages.png"
    fig_v.tight_layout(rect=(0, 0, 0.85, 1))
    fig_v.savefig(voltage_path, dpi=200)
    plt.close(fig_v)
    saved_paths.append(voltage_path)

    fig_c, axes_c = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    curr_mag_rpnn = np.linalg.norm(curr_rpnn, axis=-1)
    curr_mag_assim = np.linalg.norm(curr_assim, axis=-1)
    curr_ang_rpnn = np.unwrap(np.arctan2(curr_rpnn[..., 1], curr_rpnn[..., 0]), axis=0)
    curr_ang_assim = np.unwrap(np.arctan2(curr_assim[..., 1], curr_assim[..., 0]), axis=0)

    for idx, bus in enumerate(bus_labels):
        color = cmap(idx)
        axes_c[0].plot(plot_times, curr_mag_rpnn[:, idx], color=color, linewidth=1.3)
        axes_c[0].plot(
            plot_times,
            curr_mag_assim[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.1,
        )
        axes_c[1].plot(plot_times, curr_ang_rpnn[:, idx], color=color, linewidth=1.3)
        axes_c[1].plot(
            plot_times,
            curr_ang_assim[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.1,
        )

    for ax in axes_c:
        ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
    axes_c[0].set_title(f"Current magnitude comparison ({title})")
    axes_c[0].set_ylabel("|I| [p.u.]")
    axes_c[1].set_ylabel("∠I [rad]")
    axes_c[1].set_xlabel("Time [s]")
    for ax in axes_c:
        ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    axes_c[0].legend(handles=method_handles, loc="upper right", fontsize="small", title="Solver")

    current_path = output_path / f"{prefix}_currents.png"
    fig_c.tight_layout()
    fig_c.savefig(current_path, dpi=200)
    plt.close(fig_c)
    saved_paths.append(current_path)

    rpnn_delta = details.get("rpnn_delta")
    rpnn_omega = details.get("rpnn_omega")
    assim_delta = details.get("assimulo_delta")
    assim_omega = details.get("assimulo_omega")
    gen_labels = details.get("generator_labels")

    if (
        rpnn_delta is None
        or rpnn_omega is None
        or assim_delta is None
        or assim_omega is None
        or gen_labels is None
    ):
        rpnn_delta, rpnn_omega, assim_delta, assim_omega, gen_labels = _extract_machine_series(
            details
        )
    if rpnn_delta is not None:
        rpnn_delta = _prepare_series(rpnn_delta, unwrap=True)
    if assim_delta is not None:
        assim_delta = _prepare_series(assim_delta, unwrap=True)
    if rpnn_omega is not None:
        rpnn_omega = _prepare_series(rpnn_omega)
    if assim_omega is not None:
        assim_omega = _prepare_series(assim_omega)
    if gen_labels:
        cmap_gen = plt.get_cmap("tab10", max(len(gen_labels), 1))
        fig_m, axes_m = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
        for idx, bus in enumerate(gen_labels):
            color = cmap_gen(idx)
            axes_m[0].plot(plot_times, rpnn_delta[:, idx], color=color, linewidth=1.3)
            axes_m[0].plot(
                plot_times,
                assim_delta[:, idx],
                color=color,
                linestyle="--",
                linewidth=1.1,
            )
            axes_m[1].plot(plot_times, rpnn_omega[:, idx], color=color, linewidth=1.3)
            axes_m[1].plot(
                plot_times,
                assim_omega[:, idx],
                color=color,
                linestyle="--",
                linewidth=1.1,
            )

        for ax in axes_m:
            ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
        axes_m[0].set_title(f"Machine state comparison ({title})")
        axes_m[0].set_ylabel("δ [rad]")
        axes_m[1].set_ylabel("Δω [p.u.]")
        axes_m[1].set_xlabel("Time [s]")
        for ax in axes_m:
            ax.grid(True, which="both", linestyle=":", linewidth=0.6)

        gen_handles = [
            Line2D([0], [0], color=cmap_gen(idx), lw=2, label=f"Bus {bus}")
            for idx, bus in enumerate(gen_labels)
        ]
        if gen_handles:
            gen_legend = axes_m[0].legend(
                handles=gen_handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                fontsize="x-small",
                title="Generator bus",
            )
            axes_m[0].add_artist(gen_legend)
        axes_m[0].legend(
            handles=method_handles,
            loc="upper right",
            fontsize="small",
            title="Solver",
        )

        machines_path = output_path / f"{prefix}_machines.png"
        fig_m.tight_layout(rect=(0, 0, 0.85, 1))
        fig_m.savefig(machines_path, dpi=200)
        plt.close(fig_m)
        saved_paths.append(machines_path)

    return saved_paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare transient RPNN solver with Assimulo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example (case 14):\n"
            "  python compare_assimulo_rpnn_transient.py --case 14 --event-type mechanical-step "
            "--event-time 0.03 --event-magnitude 0.5"
        ),
    )
    parser.add_argument("--case", action="append", help="Pandapower case identifier")
    parser.add_argument("--duration", type=float, default=1.0, help="Simulation horizon (s)")
    parser.add_argument(
        "--num-points",
        type=int,
        default=401,
        help="Number of time samples across the simulation horizon",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed shared by the RPNN and Assimulo reductions",
    )
    parser.add_argument(
        "--event-type",
        choices=list(SUPPORTED_EVENT_TYPES) + ["all"],
        default="mechanical-step",
        help="Type of event to compare; use 'all' to evaluate every supported event",
    )
    parser.add_argument("--event-time", type=float, default=0.03, help="Event application time (s)")
    parser.add_argument(
        "--event-bus",
        type=int,
        default=0,
        help="Pandapower bus index of the generator receiving a mechanical step",
    )
    parser.add_argument(
        "--event-magnitude",
        type=float,
        default=0.5,
        help="Mechanical-step magnitude in per-unit (mechanical-step only)",
    )
    parser.add_argument(
        "--line-bus-i",
        type=int,
        help="Pandapower bus index for the 'from' side of a line-outage event",
    )
    parser.add_argument(
        "--line-bus-j",
        type=int,
        help="Pandapower bus index for the 'to' side of a line-outage event",
    )
    parser.add_argument(
        "--fault-bus",
        type=int,
        help="Pandapower bus index for a bus-fault event",
    )
    parser.add_argument(
        "--fault-g",
        type=float,
        default=5.0,
        help="Shunt conductance added during a bus fault (p.u.)",
    )
    parser.add_argument(
        "--fault-b",
        type=float,
        default=0.0,
        help="Shunt susceptance added during a bus fault (p.u.)",
    )
    parser.add_argument(
        "--generator-model",
        choices=["classic", "transient"],
        default="transient",
        help=(
            "Generator model to compare. Use 'classic' for the swing equations "
            "or 'transient' for the higher-order synchronous machine with AVR/"
            "governor/PSS."
        ),
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help=(
            "Assimulo absolute tolerance. Defaults to the RPNN solver's ``--rpnn-atol`` "
            "value when omitted."
        ),
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help=(
            "Assimulo relative tolerance. Defaults to the RPNN solver's ``--rpnn-rtol`` "
            "value when omitted."
        ),
    )
    parser.add_argument(
        "--rpnn-integrator",
        choices=list(AVAILABLE_COMPONENT_INTEGRATORS),
        default="diffrax",
        help=(
            "Integrator used for dynamic components in the RPNN solver. "
            "Select 'diffrax' for implicit Kvaerno5/Tsit5 integration or one of "
            f"the explicit Runge–Kutta variants {RUNGE_KUTTA_SOLVER_NAMES} for "
            "fixed-step execution."
        ),
    )
    parser.add_argument(
        "--rpnn-diffrax-solver",
        choices=["kvaerno5", "tsit5"],
        default="kvaerno5",
        help=(
            "Diffrax solver used when ``--rpnn-integrator diffrax`` is selected. "
            "Choose between the implicit Kvaerno5 routine (default), the "
            "adaptive explicit Tsit5 method. For fixed-step explicit runs, set "
            "``--rpnn-integrator rk4`` to use the built-in RK4 tableau."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without launching any simulations",
    )
    parser.add_argument(
        "--rpnn-rtol",
        type=float,
        default=1e-6,
        help="Root finder relative tolerance when using diffrax (ignored for RK4)",
    )
    parser.add_argument(
        "--rpnn-atol",
        type=float,
        default=1e-9,
        help="Root finder absolute tolerance when using diffrax (ignored for RK4)",
    )
    parser.add_argument(
        "--component-steps",
        type=int,
        default=4,
        help=(
            "Number of evaluation points per macro step for the component solvers. "
            "Matches the ``--component-steps`` flag exposed by the IEEE24 driver."
        ),
    )
    parser.add_argument(
        "--rpnn-hidden",
        type=int,
        default=8,
        help=(
            "Number of hidden units per residual network. Lower values reduce "
            "JAX compilation time at the expense of approximation capacity."
        ),
    )
    parser.add_argument(
        "--voltage-residual-solver",
        choices=["newton", "newton_lineax", "lineax", "chord", "schur", "schur_refresh"],
        default="newton",
        help=(
            "Method used to solve the per-step voltage residual in the RPNN "
            "simulator. Matches the IEEE-24 CLI flag; defaults to Newton."
        ),
    )
    parser.add_argument(
        "--multirate-iterations",
        type=int,
        default=1,
        help=(
            "Number of fixed-point iterations for voltage coupling. Higher values "
            "improve accuracy for strongly coupled systems (default: 1)."
        ),
    )
    parser.add_argument(
        "--disable-jit",
        action="store_true",
        help="Run the RPNN solver without JIT compilation to avoid XLA compile time overhead.",
    )
    parser.add_argument(
        "--rpnn-only",
        action="store_true",
        help=(
            "Skip Assimulo execution and run only the JAX RPNN solver. Useful on systems "
            "without SUNDIALS/ODEPACK support."
        ),
    )
    parser.add_argument(
        "--require-assimulo",
        action="store_true",
        help=(
            "Fail immediately if Assimulo solvers are unavailable instead of falling back to "
            "RPNN-only mode."
        ),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        help="Directory where comparison plots should be written",
    )
    parser.add_argument("--json", type=Path, help="Optional path to store metrics as JSON")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Enable verbose simulator output and include per-step current mismatch details"
        ),
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print("Dry run: skipping Assimulo/RPNN comparison execution.")
        return

    configure_cpu_parallelism()

    jax.config.update("jax_enable_x64", True)

    results = []
    cases = args.case or ["118"]
    event_types = (
        list(SUPPORTED_EVENT_TYPES) if args.event_type == "all" else [args.event_type]
    )

    use_jit = not args.disable_jit
    rpnn_only = bool(args.rpnn_only)
    require_assimulo = bool(args.require_assimulo)

    assim_atol = args.atol if args.atol is not None else args.rpnn_atol
    assim_rtol = args.rtol if args.rtol is not None else args.rpnn_rtol

    for case in cases:
        for event_type in event_types:
            try:
                event_spec = build_event_spec_from_args(args, event_type)
            except ValueError as exc:
                parser.error(str(exc))
            try:
                summary, details = compare_case(
                    case,
                    args.duration,
                    args.num_points,
                    event_spec,
                    assim_atol,
                    assim_rtol,
                    verbose=args.verbose,
                    seed=args.seed,
                    component_integrator=args.rpnn_integrator,
                    component_diffrax_solver=args.rpnn_diffrax_solver,
                    component_rtol=args.rpnn_rtol,
                    component_atol=args.rpnn_atol,
                    component_steps=args.component_steps,
                    rpnn_hidden=args.rpnn_hidden,
                    voltage_residual_solver=args.voltage_residual_solver,
                    use_jit=use_jit,
                    generator_model=args.generator_model,
                    require_assimulo=require_assimulo,
                    rpnn_only=rpnn_only,
                    multirate_iterations=args.multirate_iterations,
                )
            except RuntimeError as exc:
                parser.error(str(exc))
            results.append(summary)
            metrics = summary["metrics"]
            assim_available = summary.get("assimulo", {}).get("available", True)
            assim_avg = summary["assimulo"].get("avg_newton_iterations") if assim_available else None
            avg_str = f"{assim_avg:.3f}" if assim_avg is not None else "n/a"
            match_flag = "yes" if metrics.get("match_within_tol") else "no"
            print(f"Case {summary['case']} - {summary['event']['label']}")
            print(f"  Event type            : {summary['event']['type']}")
            gen_block = summary.get("generator_model", {})
            downgraded = gen_block.get("downgraded_for_parity")
            note = gen_block.get("note") or ""
            downgrade_msg = " (downgraded for Assimulo parity)" if downgraded else ""
            if note:
                note = f" - {note}"
            print(
                "  Generator model       : "
                f"requested {gen_block.get('requested', 'n/a')} -> "
                f"using {gen_block.get('effective', 'n/a')}{downgrade_msg}{note}"
            )
            print(
                f"  Matches within tol    : {match_flag} (tol={metrics['tolerance']:.1e})"
            )
            print("  RPNN solver:")
            print(f"    Integrator          : {summary['rpnn']['integrator']}")
            solver_label = summary["rpnn"].get("voltage_residual_solver")
            if solver_label:
                print(f"    Voltage residual solver: {solver_label}")
            jit_flag = "enabled" if summary["rpnn"]["jit_enabled"] else "disabled"
            print(f"    JIT compilation     : {jit_flag}")
            print(f"    RPNN hidden units   : {summary['rpnn']['hidden_dim']}")
            passes = summary["rpnn"].get("component_passes_per_step")
            if passes is not None:
                print(f"    Component passes    : {passes}")
            steps_metric = summary["metrics"].get("rpnn_component_steps")
            if steps_metric:
                print(f"    Component steps     : {steps_metric}")
            evals_metric = summary["metrics"].get("rpnn_component_evaluations_per_macro")
            if evals_metric:
                print(f"    Evaluations/macro   : {evals_metric}")
            print(f"    CPU time (s)        : {summary['rpnn']['cpu_time']:.6f}")
            compile_time = summary["rpnn"].get("compile_time")
            if compile_time is not None:
                print(f"    Compile time (s)    : {compile_time:.6f}")
            print(f"    Macro steps         : {summary['rpnn']['macro_steps']}")
            tol = summary["rpnn"].get("voltage_residual_tol")
            if tol is not None and np.isfinite(tol):
                slack = summary["rpnn"].get("voltage_residual_success_slack", np.nan)
                throw_flag = summary["rpnn"].get("voltage_residual_throw_on_fail", False)
                print(f"    Voltage tol         : {tol:.3e} (slack={slack:.1f})")
                print(
                    "    Throw on fail       : {flag}".format(
                        flag="yes" if throw_flag else "no"
                    )
                )
            print(
                f"    Avg Newton iters    : {summary['rpnn']['avg_newton_iterations']:.3f}"
            )
            max_iters = summary["rpnn"].get("max_newton_iterations")
            if max_iters:
                limit_flag = (
                    "reached" if summary["rpnn"].get("newton_limit_reached") else "clear"
                )
                print(
                    "    Newton iteration cap: {flag} (max={limit:d})".format(
                        flag=limit_flag,
                        limit=int(max_iters),
                    )
                )
            print("  Assimulo solver:")
            if not assim_available:
                msg = summary.get("assimulo", {}).get("message") or "Assimulo unavailable; skipped."
                print(f"    Status              : {msg}")
            else:
                print(f"    CPU time (s)        : {summary['assimulo']['cpu_time']:.6f}")
                wall_time = summary["assimulo"].get("wall_time")
                solver_cpu = summary["assimulo"].get("solver_cpu_time")
                if wall_time is not None:
                    print(f"    Wall time (s)       : {wall_time:.6f}")
                if solver_cpu is not None and solver_cpu > 0.0:
                    print(f"    Solver CPU (s)      : {solver_cpu:.6f}")
                print(f"    Macro steps         : {summary['assimulo']['macro_steps']}")
                assim_rtol_val = summary["assimulo"].get("rtol")
                assim_atol_val = summary["assimulo"].get("atol")
                if assim_rtol_val is not None or assim_atol_val is not None:
                    atol_str = f"{assim_atol_val:.3e}" if assim_atol_val is not None else "n/a"
                    rtol_str = f"{assim_rtol_val:.3e}" if assim_rtol_val is not None else "n/a"
                    print(f"    Tolerances          : atol={atol_str}  rtol={rtol_str}")
            print(f"    Avg Newton iters    : {avg_str}")
            if not assim_available:
                print("  Voltage comparison: Assimulo unavailable; comparison skipped.")
                print("  Current comparison: Assimulo unavailable; comparison skipped.")
                continue
            print("  Voltage comparison:")
            print(
                f"    MAE |V|             : {metrics['mae_voltage_magnitude']:.3e}"
            )
            print(
                f"    MAE angle (rad)     : {metrics['mae_voltage_angle']:.3e}"
            )
            print(
                f"    Max |ΔV|            : {metrics['max_abs_voltage_magnitude']:.3e}"
            )
            print(
                f"    Max |Δ angle| (rad) : {metrics['max_abs_voltage_angle']:.3e}"
            )
            print("  Current comparison:")
            print(
                f"    MAE |I|             : {metrics['mae_current_magnitude']:.3e}"
            )
            print(
                f"    Max |ΔI|            : {metrics['max_abs_current_magnitude']:.3e}"
            )
            print(
                f"    MAE ∠I (rad)       : {metrics['mae_current_angle']:.3e}"
            )
            print(
                f"    Max |Δ∠I| (rad)    : {metrics['max_abs_current_angle']:.3e}"
            )
            gap_rpnn = metrics.get("rpnn_network_component_gap", {})
            gap_assim = metrics.get("assimulo_network_component_gap", {})
            if gap_rpnn:
                time_label = gap_rpnn.get("time_of_max")
                bus_idx = gap_rpnn.get("bus_index")
                bus_label = gap_rpnn.get("bus_label")
                print(
                    "    RPNN |In-Ic| avg   : {avg:.3e}".format(
                        avg=float(gap_rpnn.get("average", 0.0))
                    )
                )
                print(
                    "    RPNN |In-Ic| max   : {maxv:.3e} at t={time:.6f}s (bus idx={idx}, label={label})".format(
                        maxv=float(gap_rpnn.get("max", 0.0)),
                        time=float(time_label) if time_label is not None else float("nan"),
                        idx="-" if bus_idx is None else int(bus_idx),
                        label="-" if bus_label is None else int(bus_label),
                    )
                )
            if gap_assim:
                time_label = gap_assim.get("time_of_max")
                bus_idx = gap_assim.get("bus_index")
                bus_label = gap_assim.get("bus_label")
                print(
                    "    Assim |In-Ic| avg  : {avg:.3e}".format(
                        avg=float(gap_assim.get("average", 0.0))
                    )
                )
                print(
                    "    Assim |In-Ic| max  : {maxv:.3e} at t={time:.6f}s (bus idx={idx}, label={label})".format(
                        maxv=float(gap_assim.get("max", 0.0)),
                        time=float(time_label) if time_label is not None else float("nan"),
                        idx="-" if bus_idx is None else int(bus_idx),
                        label="-" if bus_label is None else int(bus_label),
                    )
                )
            if metrics.get("mae_rotor_speed") is not None:
                print("  Machine comparison:")
                print(
                    f"    MAE Δδ             : {metrics['mae_rotor_angle']:.3e}"
                )
                print(
                    f"    Max |Δδ|           : {metrics['max_abs_rotor_angle']:.3e}"
                )
                print(
                    f"    MAE Δω             : {metrics['mae_rotor_speed']:.3e}"
                )
                print(
                    f"    Max |Δω|           : {metrics['max_abs_rotor_speed']:.3e}"
                )
                if summary.get("diagnostics"):
                    print(
                        f"    Peak |ω| RPNN      : {summary['diagnostics'].get('peak_omega_rpnn', 0.0):.3e}"
                    )
                    print(
                        f"    Peak |ω| Assimulo  : {summary['diagnostics'].get('peak_omega_assimulo', 0.0):.3e}"
                    )
            mismatch = summary.get("final_current_mismatch", {})
            rpnn_loss = mismatch.get("rpnn", {}).get("loss")
            assim_loss = mismatch.get("assimulo", {}).get("loss")
            if rpnn_loss is not None or assim_loss is not None:
                print("  Final network/component loss:")
                if rpnn_loss is not None:
                    print(f"    RPNN loss           : {rpnn_loss:.3e}")
                if assim_loss is not None:
                    print(f"    Assimulo loss       : {assim_loss:.3e}")
            if args.verbose:
                rpnn_mismatch_series = summary.get("rpnn", {}).get("current_mismatch", [])
                rpnn_times = summary.get("rpnn", {}).get("times", [])
                if rpnn_mismatch_series and rpnn_times:
                    print(
                        "  RPNN ΔI per step (network - components, last Newton iterate):"
                    )
                    for step_idx, (time_val, mismatch_vec) in enumerate(
                        zip(rpnn_times, rpnn_mismatch_series)
                    ):
                        bus_terms = ", ".join(
                            f"bus {bus_idx}: (ΔIr={float(delta[0]):+.3e}, ΔIi={float(delta[1]):+.3e})"
                            for bus_idx, delta in enumerate(mismatch_vec)
                        )
                        print(
                            "    step {idx:03d} t={time:.6f} -> {terms}".format(
                                idx=step_idx,
                                time=float(time_val),
                                terms=bus_terms if bus_terms else "no buses",
                            )
                        )
            diag = summary.get("diagnostics", {})
            if diag:
                print("  Event current jump:")
                print(
                    f"    |ΔI| jump (RPNN)   : {diag['rpnn_current_jump_max']:.3e}"
                )
                print(
                    f"    |ΔI| jump (Assimulo): {diag['assimulo_current_jump_max']:.3e}"
                )
                if "rpnn_component_jump_max" in diag:
                    print(
                        f"    |ΔI| jump (RPNN cmp): {diag['rpnn_component_jump_max']:.3e}"
                    )
                if "assimulo_component_jump_max" in diag:
                    print(
                        "    |ΔI| jump (Assim cmp): "
                        f"{diag['assimulo_component_jump_max']:.3e}"
                    )
                diff_array = np.asarray(
                    diag.get("rpnn_current_jump_difference_per_bus", []), dtype=float
                )
                if diff_array.size:
                    print("  Event jump analytics:")
                    diff_stats = diag.get("current_jump_difference_stats", {})
                    rpnn_peak = diag.get("rpnn_current_jump_argmax", {})
                    assim_peak = diag.get("assimulo_current_jump_argmax", {})
                    print(
                        "    RPNN max bus       : index={idx} label={label} value={val:.3e}".format(
                            idx=rpnn_peak.get("index", "-"),
                            label=rpnn_peak.get("label", "-"),
                            val=rpnn_peak.get("value", 0.0),
                        )
                    )
                    print(
                        "    Assimulo max bus   : index={idx} label={label} value={val:.3e}".format(
                            idx=assim_peak.get("index", "-"),
                            label=assim_peak.get("label", "-"),
                            val=assim_peak.get("value", 0.0),
                        )
                    )
                    max_pos = diff_stats.get("max_positive", {})
                    max_neg = diff_stats.get("max_negative", {})
                    ratio_pos = max_pos.get("ratio")
                    ratio_neg = max_neg.get("ratio")
                    ratio_pos_str = "n/a" if ratio_pos is None else f"{ratio_pos:.3e}"
                    ratio_neg_str = "n/a" if ratio_neg is None else f"{ratio_neg:.3e}"
                    print(
                        "    Largest RPNN↑ diff : index={idx} label={label} "
                        "Δ|ΔI|={val:+.3e} ratio={ratio}".format(
                            idx=max_pos.get("index", "-"),
                            label=max_pos.get("label", "-"),
                            val=max_pos.get("value", 0.0),
                            ratio=ratio_pos_str,
                        )
                    )
                    print(
                        "    Largest RPNN↓ diff : index={idx} label={label} "
                        "Δ|ΔI|={val:+.3e} ratio={ratio}".format(
                            idx=max_neg.get("index", "-"),
                            label=max_neg.get("label", "-"),
                            val=max_neg.get("value", 0.0),
                            ratio=ratio_neg_str,
                        )
                    )
                v_jump = np.asarray(diag.get("rpnn_voltage_jump", []), dtype=float)
                if v_jump.size:
                    print("  Event voltage jump:")
                    rpnn_dv_mag = np.max(np.abs(v_jump[:, 0])) if v_jump.ndim == 2 else 0.0
                    rpnn_dv_ang = np.max(np.abs(v_jump[:, 1])) if v_jump.ndim == 2 else 0.0
                    print(
                        f"    Max Δ|V| RPNN      : {rpnn_dv_mag:.3e}"
                    )
                    print(
                        f"    Max Δ∠V RPNN       : {rpnn_dv_ang:.3e}"
                    )
                    assim_dv_mag = np.asarray(
                        diag.get("assimulo_voltage_magnitude_jump", []), dtype=float
                    )
                    assim_dv_ang = np.asarray(
                        diag.get("assimulo_voltage_angle_jump", []), dtype=float
                    )
                    if assim_dv_mag.size:
                        print(
                            f"    Max Δ|V| Assimulo : {np.max(np.abs(assim_dv_mag)):.3e}"
                        )
                    if assim_dv_ang.size:
                        print(
                            f"    Max Δ∠V Assimulo  : {np.max(np.abs(assim_dv_ang)):.3e}"
                        )
                gap_pre = np.asarray(diag.get("current_gap_pre", []), dtype=float)
                gap_post = np.asarray(diag.get("current_gap_post", []), dtype=float)
                if gap_pre.size and gap_post.size:
                    print("  Solver current gap at event:")
                    print(
                        f"    ‖RPNN-Assimulo‖ pre : {np.max(np.linalg.norm(gap_pre, axis=-1)):.3e}"
                    )
                    print(
                        f"    ‖RPNN-Assimulo‖ post: {np.max(np.linalg.norm(gap_post, axis=-1)):.3e}"
                    )
                mech = diag.get("mechanical_power_jump")
                if mech:
                    labels = mech.get("labels", [])
                    rpnn_pm = mech.get("rpnn", {})
                    assim_pm = mech.get("assimulo", {})
                    rpnn_delta = np.asarray(rpnn_pm.get("delta", []), dtype=float)
                    assim_delta = np.asarray(assim_pm.get("delta", []), dtype=float)
                    if rpnn_delta.size and assim_delta.size:
                        print("  Mechanical power jump:")
                        for idx, label in enumerate(labels):
                            rpnn_pre = rpnn_pm.get("pre", [])[idx]
                            rpnn_post = rpnn_pm.get("post", [])[idx]
                            assim_pre = assim_pm.get("pre", [])[idx]
                            assim_post = assim_pm.get("post", [])[idx]
                            print(
                                "    bus {label} : ΔPm RPNN={r_delta:+.3e} (pre={r_pre:.3e} → post={r_post:.3e}) "
                                "Assimulo={a_delta:+.3e} (pre={a_pre:.3e} → post={a_post:.3e})".format(
                                    label=label,
                                    r_delta=rpnn_delta[idx],
                                    r_pre=rpnn_pre,
                                    r_post=rpnn_post,
                                    a_delta=assim_delta[idx],
                                    a_pre=assim_pre,
                                    a_post=assim_post,
                                )
                            )
                    print(
                        "    Mean Δ|ΔI| diff    : {val:+.3e}".format(
                            val=diff_stats.get("mean", 0.0)
                        )
                    )
                    print(
                        "    Std Δ|ΔI| diff     : {val:.3e}".format(
                            val=diff_stats.get("std", 0.0)
                        )
                    )
                    ratio_array = np.asarray(
                        diag.get("rpnn_current_jump_ratio_per_bus", []), dtype=float
                    )
                    for idx, (bus_label, diff_val, ratio_val) in enumerate(
                        zip(summary["keep_buses"], diff_array, ratio_array)
                    ):
                        if np.isnan(ratio_val):
                            ratio_str = "n/a"
                        else:
                            ratio_str = f"{float(ratio_val):.3e}"
                        print(
                            "      bus {label} (idx={idx:03d}): Δ|ΔI|={diff:+.3e} "
                            "ratio={ratio}".format(
                                label=int(bus_label),
                                idx=idx,
                                diff=float(diff_val),
                                ratio=ratio_str,
                            )
                        )
                if "rpnn_residual_pre" in diag and "rpnn_residual_post" in diag:
                    pre_res = float(np.max(np.asarray(diag["rpnn_residual_pre"], dtype=float)))
                    post_res = float(
                        np.max(np.asarray(diag["rpnn_residual_post"], dtype=float))
                    )
                    print(
                        "    RPNN ||I_net - I_cmp|| : "
                        f"pre={pre_res:.3e} post={post_res:.3e}"
                    )
                if "assimulo_residual_pre" in diag and "assimulo_residual_post" in diag:
                    pre_res = float(
                        np.max(np.asarray(diag["assimulo_residual_pre"], dtype=float))
                    )
                    post_res = float(
                        np.max(np.asarray(diag["assimulo_residual_post"], dtype=float))
                    )
                    print(
                        "    Assimulo ||I_net - I_cmp|| : "
                        f"pre={pre_res:.3e} post={post_res:.3e}"
                    )
                divergence_diag = diag.get("solver_divergence")
                if divergence_diag:
                    print("  Solver divergence tracking:")
                    base = divergence_diag.get("baseline_pre_event")
                    thresh = divergence_diag.get("threshold")
                    if base is not None and thresh is not None:
                        print(
                            f"    pre-event max |ΔI|  : {float(base):.3e}"
                        )
                        print(
                            f"    detection threshold  : {float(thresh):.3e}"
                        )
                    first = divergence_diag.get("first_exceedance")
                    if first:
                        print(
                            "    first above threshold: step={idx:d} t={time:.6f} "
                            "|ΔI|={val:.3e} iters={iters}".format(
                                idx=int(first.get("index", -1)),
                                time=float(first.get("time", 0.0)),
                                val=float(first.get("value", 0.0)),
                                iters=first.get("newton_iters", "n/a"),
                            )
                        )
                    max_gap = divergence_diag.get("max_gap")
                    if max_gap:
                        print(
                            "    worst disagreement  : step={idx:d} t={time:.6f} "
                            "|ΔI|={val:.3e} iters={iters}".format(
                                idx=int(max_gap.get("index", -1)),
                                time=float(max_gap.get("time", 0.0)),
                                val=float(max_gap.get("value", 0.0)),
                                iters=max_gap.get("newton_iters", "n/a"),
                            )
                        )
                    top_steps = divergence_diag.get("top_gap_steps", [])
                    if top_steps:
                        print("    top |ΔI| steps:")
                        for entry in top_steps:
                            print(
                                "      step={idx:03d} t={time:.6f} |ΔI|={val:.3e} "
                                "iters={iters}".format(
                                    idx=int(entry.get("index", -1)),
                                    time=float(entry.get("time", 0.0)),
                                    val=float(entry.get("max_gap", 0.0)),
                                    iters=entry.get("newton_iters", "n/a"),
                                )
                            )
                    mean_post = divergence_diag.get("mean_gap_post_event")
                    if mean_post is not None:
                        print(
                            f"    mean |ΔI| post-event: {float(mean_post):.3e}"
                        )
                residual_diag = diag.get("residual_trace")
                if residual_diag:
                    rpnn_res = residual_diag.get("rpnn")
                    if rpnn_res:
                        max_entry = rpnn_res.get("max")
                        if max_entry:
                            print(
                                "  RPNN residual norms  : max at step={idx:d} t={time:.6f} "
                                "‖ΔI‖={val:.3e} iters={iters}".format(
                                    idx=int(max_entry.get("index", -1)),
                                    time=float(max_entry.get("time", 0.0)),
                                    val=float(max_entry.get("value", 0.0)),
                                    iters=max_entry.get("newton_iters", "n/a"),
                                )
                            )
                        window = rpnn_res.get("event_window", {})
                        if window:
                            print(
                                "    event window ‖ΔI‖ : pre={pre:.3e} event={evt:.3e} post={post:.3e}".format(
                                    pre=float(window.get("pre") or 0.0),
                                    evt=float(window.get("event") or 0.0),
                                    post=float(window.get("post") or 0.0),
                                )
                            )
                        preview = rpnn_res.get("preview", [])
                        if preview:
                            print("    top residual steps :")
                            for entry in preview:
                                print(
                                    "      step={idx:03d} t={time:.6f} ‖ΔI‖={val:.3e} iters={iters}".format(
                                        idx=int(entry.get("index", -1)),
                                        time=float(entry.get("time", 0.0)),
                                        val=float(entry.get("value", 0.0)),
                                        iters=entry.get("newton_iters", "n/a"),
                                    )
                                )
                    assim_res = residual_diag.get("assimulo")
                    if assim_res:
                        max_entry = assim_res.get("max")
                        if max_entry:
                            print(
                                "  Assimulo residual    : max at step={idx:d} t={time:.6f} ‖ΔI‖={val:.3e}".format(
                                    idx=int(max_entry.get("index", -1)),
                                    time=float(max_entry.get("time", 0.0)),
                                    val=float(max_entry.get("value", 0.0)),
                                )
                            )
                newton_diag = diag.get("rpnn_newton_iterations", {})
                if newton_diag:
                    print("  RPNN Newton convergence:")
                    print(
                        "    mean={mean:.3f} std={std:.3f} min={min:d} max={max:d}".format(
                            mean=newton_diag.get("mean", 0.0),
                            std=newton_diag.get("std", 0.0),
                            min=newton_diag.get("min", 0),
                            max=newton_diag.get("max", 0),
                        )
                    )
                    print(
                        "    event step iters   : pre={pre} event={evt} post={post}".format(
                            pre=newton_diag.get("pre_event_step"),
                            evt=newton_diag.get("event_step"),
                            post=newton_diag.get("post_event_step"),
                        )
                    )
                    limit_threshold = newton_diag.get("limit_threshold")
                    if limit_threshold:
                        limit_reached = bool(newton_diag.get("limit_reached"))
                        limit_count = int(newton_diag.get("limit_reached_count", 0))
                        limit_indices = list(newton_diag.get("limit_reached_indices", []))
                        status_str = "yes" if limit_reached else "no"
                        print(
                            "    limit reached?     : {status} (max={thr:d}, count={count})".format(
                                status=status_str,
                                thr=int(limit_threshold),
                                count=limit_count,
                            )
                        )
                        if limit_indices:
                            preview = ", ".join(str(idx) for idx in limit_indices[:5])
                            if len(limit_indices) > 5:
                                preview += ", …"
                            print(f"    limit hit steps    : {preview}")
                if {
                    "event_time_requested",
                    "event_time_configured",
                    "event_time_actual",
                } <= diag.keys():
                    print("  Event time alignment:")
                    print(
                        "    requested/configured/actual : "
                        f"{diag['event_time_requested']:.9f} / "
                        f"{diag['event_time_configured']:.9f} / "
                        f"{diag['event_time_actual']:.9f}"
                    )
                    print(
                        f"    absolute error              : {abs(diag['event_time_error']):.3e}"
                    )
                schedule_diag = diag.get("rpnn_schedule_alignment")
                if schedule_diag:
                    comp_err = abs(float(schedule_diag.get("max_component_event_error", 0.0)))
                    net_err = abs(float(schedule_diag.get("max_network_event_error", 0.0)))
                    print(
                        "  RPNN schedule alignment: max component/net event drift = "
                        f"{comp_err:.3e} / {net_err:.3e} s"
                    )
                data_checks = diag.get("data_checks", {})
                if data_checks:
                    print("  Data consistency checks:")
                    if "rpnn_current_mismatch_consistent" in data_checks:
                        rpnn_consistent = bool(
                            data_checks.get("rpnn_current_mismatch_consistent")
                        )
                        rpnn_max_err = float(
                            data_checks.get("rpnn_current_mismatch_max_abs_error", 0.0)
                        )
                        rpnn_tol = data_checks.get("rpnn_current_mismatch_tolerance")
                        tol_str = (
                            f", tol={float(rpnn_tol):.3e}"
                            if rpnn_tol is not None
                            else ""
                        )
                        print(
                            "    RPNN mismatch ok?   : {flag} (max abs error={err:.3e}{tol})".format(
                                flag="yes" if rpnn_consistent else "no",
                                err=rpnn_max_err,
                                tol=tol_str,
                            )
                        )
                    if "assimulo_current_mismatch_max_abs_error" in data_checks:
                        assim_err = float(
                            data_checks.get("assimulo_current_mismatch_max_abs_error", 0.0)
                        )
                        assim_ok = bool(
                            data_checks.get("assimulo_current_mismatch_consistent")
                        )
                        assim_tol = data_checks.get("assimulo_current_mismatch_tolerance")
                        tol_str = (
                            f", tol={float(assim_tol):.3e}"
                            if assim_tol is not None
                            else ""
                        )
                        print(
                            "    Assimulo mismatch ok?: {flag} (max abs error={err:.3e}{tol})".format(
                                flag="yes" if assim_ok else "no",
                                err=assim_err,
                                tol=tol_str,
                            )
                        )
                    if "timeline_max_abs_difference" in data_checks:
                        print(
                            "    Timeline max |Δt|    : {val:.3e}".format(
                                val=float(data_checks.get("timeline_max_abs_difference", 0.0))
                            )
                        )
            print()

            if args.plot_dir is not None:
                paths = plot_comparison(summary, details, args.plot_dir)
                for path in paths:
                    print(f"  Plot saved: {path}")
                if paths:
                    print()

    if args.json:
        args.json.write_text(json.dumps(results, indent=2))

    if results:
        matches = sum(1 for r in results if r["metrics"]["match_within_tol"])
        tol_values = {r["metrics"]["tolerance"] for r in results}
        if len(tol_values) == 1:
            tol_str = f"{tol_values.pop():.1e}"
        else:
            tol_str = ", ".join(f"{v:.1e}" for v in sorted(tol_values))
        print(f"Matches within tolerance ({tol_str}): {matches}/{len(results)}")
        best = min(
            results,
            key=lambda r: (
                r["metrics"]["mae_voltage_magnitude"],
                r["metrics"]["mae_voltage_angle"],
            ),
        )
        print(
            "Best agreement: case "
            f"{best['case']} - {best['event']['label']} "
            f"(MAE |V|={best['metrics']['mae_voltage_magnitude']:.3e}, "
            f"MAE angle={best['metrics']['mae_voltage_angle']:.3e})"
        )


if __name__ == "__main__":  # pragma: no cover - manual execution only
    main()
