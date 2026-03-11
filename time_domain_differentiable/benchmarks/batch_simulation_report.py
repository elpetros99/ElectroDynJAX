"""Batch benchmarking of Assimulo, adaptive multistep, and JAX RPNN solvers.

This driver orchestrates a sequence of simulation scenarios across multiple
IEEE cases, disturbance configurations, sampling grids, and hypothetical
"batch" sizes.  For every configuration we collect

* Assimulo ground-truth statistics (wall time, internal counters, etc.),
* Accuracy metrics comparing the JAX recurrent power-network (RPNN) solver to
  Assimulo on the same fixed grid,
* Accuracy metrics for the adaptive multistep JAX solver against Assimulo after
  interpolating onto the adaptive mesh, and
* Timing information that makes the compilation/run split explicit so it can be
  extrapolated to larger batches of identical simulations.

All results are assembled into a single CSV report suitable for downstream
analysis (e.g. inclusion in a paper).  The script relies on the existing
``compare_assimulo_rpnn`` utilities for constructing identical scenarios across
solvers to ensure that the comparisons remain rigorous.

Example
-------
Run a sweep over two IEEE cases with progressively richer disturbance counts,
three sampling grids, and three batch sizes, writing a CSV report to the
``reports`` directory::

    python -m time_domain_differentiable.benchmarks.batch_simulation_report \
        --cases case9 case14 \
        --duration 1.0 \
        --num-points 21 41 101 \
        --batch-sizes 10 20 30 \
        --max-events 4 \
        --output reports/benchmark_case9_case14.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

# Ensure all downstream JAX modules operate in float64, mirroring the
# standalone comparison script.  The voltage-residual Newton solves are very
# sensitive to round-off; running in float32 caused convergence failures in the
# batch runner even though the single-case driver succeeded.  Setting the
# environment variable before importing JAX keeps the behaviour consistent
# across both entry points.
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import importlib
import gc
import time


def _import_or_exit(module: str, *, install_hint: str) -> Any:
    """Import *module* or exit with a helpful installation hint.

    The benchmark script pulls in a fairly large dependency stack (NumPy, JAX,
    pandas, etc.).  When the user forgets to install the scientific Python
    requirements the default ``ModuleNotFoundError`` that Python raises is not
    very informative.  Instead we surface a clear error message that explains
    how to obtain the missing package.
    """

    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised via CLI
        message = (
            f"Missing required Python package '{module}'. "
            f"Install the dependencies with `{install_hint}` before rerunning "
            "the benchmark."
        )
        raise SystemExit(message) from exc


tqdm_module = _import_or_exit("tqdm.auto", install_hint="pip install -r requirements.txt")
tqdm = tqdm_module.tqdm


def _release_jax_cache(context: str) -> None:
    """Free compiled JAX executables and garbage collect Python objects."""

    jax.clear_caches()
    gc.collect()
    tqdm.write(f"Cleared JAX compilation caches and ran garbage collection after {context}")


np = _import_or_exit("numpy", install_hint="pip install -r requirements.txt")
jax = _import_or_exit("jax", install_hint="pip install -r requirements.txt")
jax.config.update("jax_enable_x64", True)
pd = _import_or_exit("pandas", install_hint="pip install -r requirements.txt")

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from time_domain_differentiable.benchmarks.adaptive_case_multistep import (
    Config as AdaptiveConfig,
    run_adaptive_multistep,
)
from time_domain_differentiable.components.base import (
    AVAILABLE_COMPONENT_INTEGRATORS,
    RUNGE_KUTTA_SOLVER_NAMES,
)
from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _prepare_case,
    _simulate_with_rpnn,
    compare_case,
)
from time_domain_differentiable.utils import configure_cpu_parallelism


DEFAULT_EVENTS: list[Dict[str, Any]] = [
    {"type": "mechanical-step", "time": 0.03, "magnitude": 0.5},
    {"type": "mechanical-step", "time": 0.05, "magnitude": -0.35},
    {"type": "mechanical-step", "time": 0.07, "magnitude": 0.25},
    {"type": "mechanical-step", "time": 0.09, "magnitude": -0.2},
]


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serialisable")


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, default=_json_default, sort_keys=True)


def _normalise_component_steps(value: Any) -> int | None:
    """Return a positive component-step count or ``None`` if unavailable."""

    if value is None:
        return None
    try:
        steps = int(value)
    except (TypeError, ValueError):
        return None
    return steps if steps > 0 else None


def _measure_rpnn_batch_runtime(
    case: str,
    duration: float,
    num_points: int,
    event_spec: Mapping[str, Any],
    times: np.ndarray,
    batch_size: int,
    *,
    seed: int,
    rpnn_config: Mapping[str, Any],
    component_steps: int | None,
    verbose: bool,
    warmup_runs: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Execute the fixed-grid RPNN solver ``batch_size`` times and time it.

    The helper mirrors ``compare_case`` but skips the Assimulo baseline so the
    timing reflects the actual execution cost of repeatedly running the JAX
    simulator.  Each repetition rebuilds the case to ensure identical starting
    conditions while capturing the compile/run split reported by
    ``_simulate_with_rpnn``.  The runs are executed *sequentially* inside the
    Python loop—there is no ``vmap``/parallel batching—so the measured wall
    time corresponds to invoking the compiled solver one scenario after
    another, just like the real batch workflow.  When ``warmup_runs`` is
    positive we execute that many untimed scenarios first so the JAX
    compilation cache is populated before capturing timings.
    """

    compile_times: list[float] = []
    execute_times: list[float] = []

    def _run_scenario() -> Mapping[str, Any]:
        prepared = _prepare_case(
            case,
            duration,
            num_points,
            dict(event_spec),
            seed=seed,
            verbose=verbose,
            component_integrator=rpnn_config.get("integrator", "diffrax"),
            component_diffrax_solver=rpnn_config.get("diffrax_solver", "kvaerno5"),
            component_rtol=float(rpnn_config.get("rtol", 1e-6)),
            component_atol=float(rpnn_config.get("atol", 1e-9)),
            rpnn_hidden=int(rpnn_config.get("hidden_dim", 8)),
            component_steps=component_steps,
            voltage_residual_solver=rpnn_config.get(
                "voltage_residual_solver", "newton"
            ),
        )

        return _simulate_with_rpnn(
            prepared,
            times,
            use_jit=bool(rpnn_config.get("jit_enabled", True)),
        )

    for _ in range(max(0, warmup_runs)):
        _run_scenario()

    total_start = time.perf_counter()
    for _ in range(batch_size):
        run_result = _run_scenario()
        compile_times.append(float(run_result.get("compile_time", 0.0)))
        execute_times.append(float(run_result.get("cpu_time", 0.0)))

    total_elapsed = time.perf_counter() - total_start

    return (
        np.asarray(compile_times, dtype=float),
        np.asarray(execute_times, dtype=float),
        float(total_elapsed),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Assimulo, adaptive multistep, and JAX RPNN solvers across "
            "multiple IEEE cases and disturbance configurations."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["case9", "case14"],
        help="IEEE cases to benchmark (default: case9 case14)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Simulation horizon in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--num-points",
        nargs="+",
        type=int,
        default=[101],
        help="Uniform sample counts for the fixed-grid solvers (default: 101)",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 10, 20],
        help=(
            "Batch sizes used to extrapolate compile/run timings (default: 1 10 20)"
        ),
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=1,
        help=(
            "Number of disturbance scenarios to execute incrementally. "
            "If N is provided, scenarios 1..N are run in sequence."
        ),
    )
    parser.add_argument(
        "--event-file",
        type=Path,
        default=None,
        help="Optional JSON file containing an array of event specifications",
    )
    parser.add_argument(
        "--event-json",
        type=str,
        default=None,
        help="JSON string containing an array of event specifications",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Assimulo absolute tolerance (default: 1e-6)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-6,
        help="Assimulo relative tolerance (default: 1e-6)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed used for scenario construction",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination CSV report path",
    )
    parser.add_argument(
        "--adaptive-feature",
        choices=["rbf", "tanh"],
        default="rbf",
        help="Feature family for the adaptive multistep solver",
    )
    parser.add_argument(
        "--adaptive-colloc",
        type=int,
        default=8,
        help="Number of collocation nodes for the adaptive solver",
    )
    parser.add_argument(
        "--adaptive-basis",
        type=int,
        default=8,
        help="Number of basis functions for the adaptive solver",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging from the underlying solvers",
    )
    parser.add_argument(
        "--rpnn-integrator",
        dest="rpnn_integrators",
        nargs="+",
        choices=sorted(AVAILABLE_COMPONENT_INTEGRATORS),
        default=["diffrax"],
        help=(
            "Integrator(s) used for the RPNN component models. Choose 'diffrax' for "
            "implicit Kvaerno5/Tsit5 integration or one of the explicit "
            f"Runge–Kutta routines {sorted(RUNGE_KUTTA_SOLVER_NAMES)} for "
            "fixed-step execution. Specify multiple values to benchmark each "
            "integrator against the same Assimulo baseline."
        ),
    )
    parser.add_argument(
        "--rpnn-diffrax-solver",
        choices=["kvaerno5", "tsit5"],
        default="kvaerno5",
        help=(
            "Diffrax solver to use when the integrator is set to 'diffrax'. "
            "Choose between the implicit (kvaerno5) and adaptive explicit (tsit5) "
            "defaults. For fixed-step explicit comparisons, select an RK integrator via "
            "--rpnn-integrator (e.g., rk4) instead of switching the diffrax solver. "
            "Ignored when running the explicit Runge–Kutta backends."
        ),
    )
    parser.add_argument(
        "--rpnn-rtol",
        type=float,
        default=1e-6,
        help=(
            "Relative tolerance passed to the Diffrax component solver. "
            "Ignored for Runge–Kutta integrators."
        ),
    )
    parser.add_argument(
        "--rpnn-atol",
        type=float,
        default=1e-9,
        help=(
            "Absolute tolerance passed to the Diffrax component solver. "
            "Ignored for Runge–Kutta integrators."
        ),
    )
    parser.add_argument(
        "--rpnn-warmup",
        type=int,
        default=0,
        help=(
            "Number of warm-up executions performed before measuring RPNN timing "
            "statistics. Set to a positive value to exclude the initial JAX "
            "compilation cost from the recorded batch metrics."
        ),
    )
    return parser.parse_args()


def _load_event_specs(args: argparse.Namespace) -> list[Dict[str, Any]]:
    if args.event_file is not None:
        data = json.loads(args.event_file.read_text())
    elif args.event_json is not None:
        data = json.loads(args.event_json)
    else:
        data = DEFAULT_EVENTS

    if not isinstance(data, Sequence):
        raise ValueError("Event specification must be a sequence of dictionaries")

    specs: list[Dict[str, Any]] = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Event {idx} is not a mapping: {entry!r}")
        spec = dict(entry)
        spec.setdefault("type", "mechanical-step")
        spec.setdefault("magnitude", 0.0)
        if spec["type"].lower() != "mechanical-step":
            raise ValueError(
                "This benchmark currently supports mechanical-step events only"
            )
        if "time" not in spec:
            raise ValueError(f"Event {idx} is missing a 'time' field")
        specs.append(spec)
    return specs


def _flatten_stats(prefix: str, stats: Mapping[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in stats.items()}


def _interpolate_columns(
    times_src: np.ndarray, values_src: np.ndarray, times_dst: np.ndarray
) -> np.ndarray:
    if values_src.ndim == 1:
        return np.interp(times_dst, times_src, values_src)
    cols = [np.interp(times_dst, times_src, values_src[:, j]) for j in range(values_src.shape[1])]
    return np.stack(cols, axis=1)


def _angle_difference(theta_a: np.ndarray, theta_b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(theta_a - theta_b), np.cos(theta_a - theta_b))


def _to_numpy(array: Any) -> np.ndarray:
    """Return a host ``numpy.ndarray`` for ``array`` regardless of its origin."""

    return np.asarray(jax.device_get(array), dtype=float)


def _metric_pack(diff: np.ndarray) -> Tuple[float, float, float]:
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    max_abs = float(np.max(np.abs(diff)))
    return mae, mse, max_abs


def _flush_case_rows(
    rows: list[Dict[str, Any]], output: Path, *, first_chunk: bool
) -> tuple[bool, int]:
    """Write the accumulated *rows* to *output* and return the new chunk state."""

    if not rows:
        return first_chunk, 0

    df = pd.DataFrame(rows)
    df.to_csv(
        output,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
    )
    return False, len(rows)


def _prepare_adaptive_config(
    base: AdaptiveConfig,
    *,
    duration: float,
    event_time: float,
    event_magnitude: float,
    seed: int,
) -> AdaptiveConfig:
    cfg = replace(
        base,
        t_final=duration,
        seed=seed,
        event_time=event_time,
        event_delta_pm=event_magnitude,
    )
    return cfg


def main() -> None:
    args = _parse_args()
    configure_cpu_parallelism()

    event_specs = _load_event_specs(args)
    if args.rpnn_warmup < 0:
        raise ValueError("--rpnn-warmup must be non-negative")
    if args.max_events < 1:
        raise ValueError("--max-events must be at least 1")
    if args.max_events > len(event_specs):
        raise ValueError(
            f"Requested {args.max_events} events but only {len(event_specs)} specifications provided"
        )

    rows: list[Dict[str, Any]] = []
    current_case: str | None = None
    first_chunk = True

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()

    base_adaptive_cfg = AdaptiveConfig(
        n_colloc=args.adaptive_colloc,
        basis_L=args.adaptive_basis,
        feature_kind=args.adaptive_feature,
    )

    scenarios = [
        (case, event_idx, num_points)
        for case in args.cases
        for event_idx in range(args.max_events)
        for num_points in args.num_points
    ]

    scenario_bar = tqdm(
        scenarios,
        desc="Scenario",
        unit="scenario",
        disable=len(scenarios) == 1 and not args.verbose,
    )

    for case, event_idx, num_points in scenario_bar:
        event_spec = event_specs[event_idx]
        event_time = float(event_spec["time"])
        magnitude = float(event_spec.get("magnitude", 0.0))

        if current_case is None:
            current_case = case
        elif case != current_case:
            if rows:
                first_chunk, row_count = _flush_case_rows(
                    rows, args.output, first_chunk=first_chunk
                )
                if row_count:
                    tqdm.write(
                        f"Wrote {row_count} rows for case {current_case} to {args.output}"
                    )
                rows.clear()
            # Each distinct network topology triggers a fresh XLA compilation in JAX
            # and the executable stays cached globally.  Clearing the cache keeps the
            # resident set size from growing indefinitely across large sweeps.
            _release_jax_cache(f"finishing case {current_case}")
            current_case = case

        scenario_bar.set_postfix(
            case=case,
            event=event_idx + 1,
            points=num_points,
        )

        integrator_sequence = list(args.rpnn_integrators)
        assim_rows: Dict[int, Dict[str, Any]] = {}
        adapt_rows: Dict[int, Dict[str, Any]] = {}
        rpnn_rows_by_integrator: Dict[str, Dict[int, Dict[str, Any]]] = {}

        assim: Dict[str, Any] | None = None
        assim_stats: Dict[str, Any] = {}
        assim_times: np.ndarray | None = None
        assim_states: np.ndarray | None = None
        assim_mag: np.ndarray | None = None
        assim_ang: np.ndarray | None = None
        assim_wall_time = 0.0
        assim_cpu_time = 0.0
        assim_solver_cpu = float("nan")

        adapt_mag_metrics: Tuple[float, float, float] | None = None
        adapt_ang_metrics: Tuple[float, float, float] | None = None
        adapt_state_metrics: Dict[str, float] = {}
        adapt_stats: Mapping[str, Any] = {}
        adapt_compile = 0.0
        adapt_execute = 0.0

        base_row = {
            "case": case,
            "event_index": event_idx + 1,
            "event_type": event_spec.get("type", "mechanical-step"),
            "event_time": event_time,
            "event_magnitude": magnitude,
            "num_points": num_points,
        }

        for integrator_idx, integrator_name in enumerate(integrator_sequence):
            summary, details = compare_case(
                case,
                args.duration,
                num_points,
                event_spec,
                args.atol,
                args.rtol,
                seed=args.seed + event_idx,
                verbose=args.verbose,
                component_integrator=integrator_name,
                component_diffrax_solver=args.rpnn_diffrax_solver,
                component_rtol=args.rpnn_rtol,
                component_atol=args.rpnn_atol,
            )

            rpnn = summary["rpnn"]
            rpnn_volt = _to_numpy(details["voltages_rpnn"])
            rpnn_states = _to_numpy(details["rpnn_states"])
            rpnn_mag = rpnn_volt[:, :, 0]
            rpnn_ang = rpnn_volt[:, :, 1]

            if integrator_idx == 0:
                assim = summary["assimulo"]
                assim_stats = assim.get("stats", {})
                assim_times = _to_numpy(details["assimulo"]["times"])
                assim_states = _to_numpy(details["assimulo"]["states"]).T
                assim_mag = _to_numpy(details["voltages_assim_mag"])
                assim_ang = _to_numpy(details["voltages_assim_ang"])

                timing = summary.get("timing", {})
                timing_assim = timing.get("assimulo", {})
                assim_wall_time = float(
                    timing_assim.get("wall_time", assim.get("wall_time", assim["cpu_time"]))
                )
                assim_cpu_time = float(
                    timing_assim.get("wall_time", assim.get("cpu_time", assim_wall_time))
                )
                assim_solver_cpu = float(
                    timing_assim.get(
                        "solver_cpu_time", assim.get("solver_cpu_time", float("nan"))
                    )
                )

                adaptive_cfg = _prepare_adaptive_config(
                    base_adaptive_cfg,
                    duration=args.duration,
                    event_time=event_time,
                    event_magnitude=magnitude,
                    seed=args.seed + event_idx,
                )

                (
                    adapt_times,
                    adapt_x,
                    adapt_y,
                    _rx_hist,
                    _ry_hist,
                    _dt_hist,
                    _tau_hist,
                    _event_hist,
                    adapt_stats,
                    _aux,
                ) = run_adaptive_multistep(case, adaptive_cfg)

                adapt_times = _to_numpy(adapt_times)
                adapt_x = _to_numpy(adapt_x)
                adapt_y = _to_numpy(adapt_y)

                adapt_mag = adapt_y[:, : assim_mag.shape[1]]
                adapt_ang = adapt_y[:, assim_mag.shape[1] :]

                assim_states_interp = _interpolate_columns(assim_times, assim_states, adapt_times)
                assim_mag_interp = _interpolate_columns(assim_times, assim_mag, adapt_times)
                assim_ang_interp = _interpolate_columns(assim_times, assim_ang, adapt_times)

                adapt_state_metrics = {}
                if adapt_x.shape == assim_states_interp.shape:
                    diff_ax = adapt_x - assim_states_interp
                    mae_ax, mse_ax, max_ax = _metric_pack(diff_ax)
                    adapt_state_metrics = {
                        "mae_states": mae_ax,
                        "mse_states": mse_ax,
                        "max_abs_states": max_ax,
                    }

                diff_mag = adapt_mag - assim_mag_interp
                diff_ang = _angle_difference(adapt_ang, assim_ang_interp)
                adapt_mag_metrics = _metric_pack(diff_mag)
                adapt_ang_metrics = _metric_pack(diff_ang)

                adapt_compile = float(adapt_stats.get("compile_time", 0.0))
                adapt_execute = float(adapt_stats.get("wall_time", 0.0))

            if (
                assim_times is None
                or assim_states is None
                or assim_mag is None
                or assim_ang is None
            ):
                raise RuntimeError("Assimulo baseline not initialised before computing RPNN metrics")

            rpnn_state_metrics: Dict[str, float] = {}
            if rpnn_states.shape == assim_states.shape:
                diff_states = rpnn_states - assim_states
                mae_s, mse_s, max_s = _metric_pack(diff_states)
                rpnn_state_metrics = {
                    "mae_states": mae_s,
                    "mse_states": mse_s,
                    "max_abs_states": max_s,
                }

            volt_mag_metrics = _metric_pack(rpnn_mag - assim_mag)
            volt_ang_metrics = _metric_pack(_angle_difference(rpnn_ang, assim_ang))

            metrics_block = summary.get("metrics", {})
            component_steps_metric = metrics_block.get("rpnn_component_steps")
            component_steps_value = _normalise_component_steps(component_steps_metric)

            rpnn_batch_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
            rows_for_integrator: Dict[int, Dict[str, Any]] = {}

            for batch_size in args.batch_sizes:
                if integrator_idx == 0:
                    assim_row = {
                        **base_row,
                        "solver": "assimulo",
                        "batch_size": batch_size,
                        "compile_time": 0.0,
                        "compile_time_mean": 0.0,
                        "compile_time_total": 0.0,
                        "execute_time": assim_wall_time,
                        "execute_time_mean": assim_wall_time,
                        "execute_time_total": batch_size * assim_wall_time,
                        "total_time": batch_size * assim_wall_time,
                        "mae_voltage_magnitude": 0.0,
                        "mse_voltage_magnitude": 0.0,
                        "max_abs_voltage_magnitude": 0.0,
                        "mae_voltage_angle": 0.0,
                        "mse_voltage_angle": 0.0,
                        "max_abs_voltage_angle": 0.0,
                        "macro_steps": assim.get("macro_steps") if assim else None,
                        "avg_newton_iterations": assim.get("avg_newton_iterations") if assim else None,
                        "mae_states": 0.0,
                        "mse_states": 0.0,
                        "max_abs_states": 0.0,
                        "stats_json": _json_dumps(assim_stats),
                        "cpu_time": assim_cpu_time,
                        "solver_cpu_time": assim_solver_cpu,
                        "assimulo_atol": float(assim.get("atol", args.atol)) if assim else args.atol,
                        "assimulo_rtol": float(assim.get("rtol", args.rtol)) if assim else args.rtol,
                    }
                    assim_row.update(_flatten_stats("stats_", assim_stats))
                    assim_rows[batch_size] = assim_row

                    if adapt_mag_metrics is None or adapt_ang_metrics is None:
                        raise RuntimeError("Adaptive solver metrics unavailable for batch row construction")

                    adapt_row = {
                        **base_row,
                        "solver": "adaptive_multistep",
                        "batch_size": batch_size,
                        "compile_time": adapt_compile,
                        "compile_time_mean": adapt_compile,
                        "compile_time_total": adapt_compile,
                        "execute_time": adapt_execute,
                        "execute_time_mean": adapt_execute,
                        "execute_time_total": batch_size * adapt_execute,
                        "total_time": adapt_compile + batch_size * adapt_execute,
                        "mae_voltage_magnitude": adapt_mag_metrics[0],
                        "mse_voltage_magnitude": adapt_mag_metrics[1],
                        "max_abs_voltage_magnitude": adapt_mag_metrics[2],
                        "mae_voltage_angle": adapt_ang_metrics[0],
                        "mse_voltage_angle": adapt_ang_metrics[1],
                        "max_abs_voltage_angle": adapt_ang_metrics[2],
                        "macro_steps": adapt_stats.get("accepted_steps"),
                        "avg_newton_iterations": None,
                        "stats_json": _json_dumps(adapt_stats),
                        "cpu_time": adapt_execute,
                    }
                    adapt_row.update(adapt_state_metrics)
                    adapt_rows[batch_size] = adapt_row

                if batch_size not in rpnn_batch_cache:
                    rpnn_batch_cache[batch_size] = _measure_rpnn_batch_runtime(
                        case,
                        args.duration,
                        num_points,
                        event_spec,
                        assim_times,
                        batch_size,
                        seed=args.seed + event_idx,
                        rpnn_config=rpnn,
                        component_steps=component_steps_value,
                        verbose=args.verbose,
                        warmup_runs=args.rpnn_warmup,
                    )

                batch_compile_times, batch_execute_times, batch_total_time = rpnn_batch_cache[
                    batch_size
                ]
                compile_mean = (
                    float(batch_compile_times.mean()) if batch_compile_times.size else 0.0
                )
                compile_total = (
                    float(batch_compile_times.sum()) if batch_compile_times.size else 0.0
                )
                execute_mean = (
                    float(batch_execute_times.mean()) if batch_execute_times.size else 0.0
                )
                execute_total = (
                    float(batch_execute_times.sum()) if batch_execute_times.size else 0.0
                )

                rpnn_row = {
                    **base_row,
                    "solver": "rpnn",
                    "batch_size": batch_size,
                    "compile_time": compile_mean,
                    "compile_time_mean": compile_mean,
                    "compile_time_total": compile_total,
                    "execute_time": execute_mean,
                    "execute_time_mean": execute_mean,
                    "execute_time_total": execute_total,
                    "total_time": batch_total_time,
                    "mae_voltage_magnitude": volt_mag_metrics[0],
                    "mse_voltage_magnitude": volt_mag_metrics[1],
                    "max_abs_voltage_magnitude": volt_mag_metrics[2],
                    "mae_voltage_angle": volt_ang_metrics[0],
                    "mse_voltage_angle": volt_ang_metrics[1],
                    "max_abs_voltage_angle": volt_ang_metrics[2],
                    "macro_steps": rpnn.get("macro_steps"),
                    "avg_newton_iterations": rpnn.get("avg_newton_iterations"),
                    "iteration_trace": _json_dumps(rpnn.get("iterations", [])),
                    "cpu_time": execute_mean,
                    "component_integrator": rpnn.get("integrator", integrator_name),
                    "component_diffrax_solver": rpnn.get("diffrax_solver"),
                    "component_rtol": rpnn.get("rtol"),
                    "component_atol": rpnn.get("atol"),
                    "jit_enabled": rpnn.get("jit_enabled"),
                    "rpnn_warmup_runs": max(0, args.rpnn_warmup),
                }
                rpnn_row.update(rpnn_state_metrics)
                rows_for_integrator[batch_size] = rpnn_row

            rpnn_rows_by_integrator[integrator_name] = rows_for_integrator

        for batch_size in args.batch_sizes:
            rows.append(assim_rows[batch_size])
            for integrator_name in integrator_sequence:
                rows.append(rpnn_rows_by_integrator[integrator_name][batch_size])
            rows.append(adapt_rows[batch_size])

        if rows:
            first_chunk, row_count = _flush_case_rows(
                rows, args.output, first_chunk=first_chunk
            )
            if row_count:
                tqdm.write(
                    "Wrote "
                    f"{row_count} rows for case {case} (event {event_idx + 1}, "
                    f"{num_points} points) to {args.output}"
                )
            rows.clear()
            del (
                summary,
                details,
                assim,
                assim_stats,
                assim_times,
                assim_states,
                assim_mag,
                assim_ang,
                rpnn,
                rpnn_volt,
                rpnn_states,
                rpnn_mag,
                rpnn_ang,
                rpnn_state_metrics,
                volt_mag_metrics,
                volt_ang_metrics,
                adaptive_cfg,
                adapt_times,
                adapt_x,
                adapt_y,
                adapt_mag,
                adapt_ang,
                assim_states_interp,
                assim_mag_interp,
                assim_ang_interp,
                adapt_state_metrics,
                diff_mag,
                diff_ang,
                adapt_mag_metrics,
                adapt_ang_metrics,
                adapt_stats,
                base_row,
                assim_rows,
                adapt_rows,
                rpnn_rows_by_integrator,
                integrator_sequence,
            )
            _release_jax_cache(
                f"scenario case={case} event={event_idx + 1} points={num_points}"
            )

    first_chunk, row_count = _flush_case_rows(rows, args.output, first_chunk=first_chunk)
    if row_count:
        tqdm.write(f"Wrote {row_count} rows for case {current_case} to {args.output}")
    rows.clear()
    # Clear one last time to release JAX executables created for the final case.
    _release_jax_cache(f"final case {current_case}")


if __name__ == "__main__":
    main()

