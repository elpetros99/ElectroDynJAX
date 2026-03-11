"""Compare CPU and GPU batch runtimes for the RPNN solver.

This helper reuses the lightweight RPNN batch timing routine from
``batch_simulation_report`` and runs it on separate processes pinned to CPU and
GPU backends.  It is intended for quick, reproducible sweeps across batch sizes
and event counts without pulling in the full Assimulo/benchmark stack.

Typical usage
-------------

Run a short comparison on case9 with two disturbance counts and two batch
sizes, writing a CSV summary alongside the existing performance logs::

    python -m time_domain_differentiable.benchmarks.backend_batch_compare \
        --cases case9 \
        --duration 0.05 \
        --num-points 21 \
        --batch-sizes 1 4 \
        --max-events 2 \
        --output docs/performance_logs/backend_batch_case9.csv \
        --compare-backends

When ``--compare-backends`` is provided the script will spawn separate worker
processes for the CPU and GPU backends, skipping the GPU run if no accelerator
is available.  The summary table printed to stdout reports per-backend mean
compile/execute times as well as the wall-clock time of the entire batch run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def _backend_env(backend: str) -> dict[str, str]:
    """Return an environment forcing JAX onto ``backend``."""

    env = os.environ.copy()
    env["JAX_PLATFORM_NAME"] = backend
    if backend == "gpu":
        existing = env.get("XLA_FLAGS", "")
        env["XLA_FLAGS"] = " ".join(
            flag
            for flag in existing.split()
            if flag.strip() != "--xla_cpu_multi_thread_eigen=true"
        ).strip()
    return env


def _probe_gpu_available() -> bool:
    """Return ``True`` if a GPU backend can be initialised in isolation."""

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "try:\n"
                " import jax\n"
                " jax.lib.xla_bridge.get_backend('gpu')\n"
                " print('1')\n"
                "except Exception:\n"
                " print('0')\n"
            ),
        ],
        capture_output=True,
        text=True,
        env=_backend_env("gpu"),
    )
    return probe.stdout.strip() == "1"


@dataclass
class TimingRow:
    backend: str
    case: str
    num_points: int
    events: int
    batch_size: int
    compile_mean: float
    execute_mean: float
    total_elapsed: float


_FALLBACK_EVENTS = [
    {"type": "mechanical-step", "time": 0.03, "magnitude": 0.5},
    {"type": "mechanical-step", "time": 0.05, "magnitude": -0.35},
    {"type": "mechanical-step", "time": 0.07, "magnitude": 0.25},
    {"type": "mechanical-step", "time": 0.09, "magnitude": -0.2},
]


def _load_events(
    event_file: Path | None, event_json: str | None, *, synthetic: bool
) -> list[dict]:
    if event_file is not None:
        data = json.loads(event_file.read_text())
    elif event_json is not None:
        data = json.loads(event_json)
    else:
        if synthetic:
            data = _FALLBACK_EVENTS
        else:
            from time_domain_differentiable.benchmarks.batch_simulation_report import (
                DEFAULT_EVENTS,
            )

            data = DEFAULT_EVENTS

    if not isinstance(data, Sequence):
        raise ValueError("Event specification must be a sequence of dictionaries")

    specs: list[dict] = []
    for entry in data:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Event entry is not a mapping: {entry!r}")
        spec = dict(entry)
        spec.setdefault("type", "mechanical-step")
        specs.append(spec)
    return specs


def _measure_backend(
    *,
    backend: str,
    cases: Sequence[str],
    duration: float,
    num_points: Sequence[int],
    batch_sizes: Sequence[int],
    max_events: int,
    seed: int,
    rpnn_hidden: int,
    component_steps: int | None,
    warmup_runs: int,
    integrator: str,
    diffrax_solver: str,
    rtol: float,
    atol: float,
    verbose: bool,
    events: list[dict],
    synthetic: bool,
) -> list[TimingRow]:
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("JAX_PLATFORM_NAME", backend)

    if backend == "cpu" and not synthetic:
        from time_domain_differentiable.utils import configure_cpu_parallelism

        configure_cpu_parallelism()

    import numpy as np

    if not synthetic:
        from time_domain_differentiable.benchmarks.batch_simulation_report import (
            _measure_rpnn_batch_runtime,
        )

    rows: list[TimingRow] = []
    for case in cases:
        for event_count in range(1, max_events + 1):
            if event_count > len(events):
                break
            event_spec = events[event_count - 1]
            for points in num_points:
                times = np.linspace(0.0, duration, points)
                for batch in batch_sizes:
                    if synthetic:
                        start = time.perf_counter()
                        for _ in range(batch):
                            _ = np.sin(times).sum()
                        total_elapsed = time.perf_counter() - start
                        rows.append(
                            TimingRow(
                                backend=backend,
                                case=case,
                                num_points=points,
                                events=event_count,
                                batch_size=batch,
                                # No compilation occurs in synthetic mode; mark as NaN instead of 0
                                # so the summary explicitly shows the metric was not collected.
                                compile_mean=math.nan,
                                execute_mean=total_elapsed / max(batch, 1),
                                total_elapsed=total_elapsed,
                            )
                        )
                        continue

                    compile_times, execute_times, total_elapsed = _measure_rpnn_batch_runtime(
                        case,
                        duration,
                        points,
                        event_spec,
                        times,
                        batch,
                        seed=seed + event_count - 1,
                        rpnn_config={
                            "integrator": integrator,
                            "diffrax_solver": diffrax_solver,
                            "rtol": rtol,
                            "atol": atol,
                            "hidden_dim": rpnn_hidden,
                            "jit_enabled": True,
                        },
                        component_steps=component_steps,
                        verbose=verbose,
                        warmup_runs=warmup_runs,
                    )
                    rows.append(
                        TimingRow(
                            backend=backend,
                            case=case,
                            num_points=points,
                            events=event_count,
                            batch_size=batch,
                            compile_mean=float(np.mean(compile_times)),
                            execute_mean=float(np.mean(execute_times)),
                            total_elapsed=float(total_elapsed),
                        )
                    )
    return rows


def _write_csv(rows: Iterable[TimingRow], destination: Path) -> None:
    rows = list(rows)
    if not rows:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys())
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _print_summary(rows: Sequence[TimingRow]) -> None:
    if not rows:
        print("No timing rows available.")
        return

    header = (
        f"{'backend':<6}  {'case':<8}  {'pts':>5}  {'events':>6}  {'batch':>5}  "
        f"{'compile_mean(s)':>16}  {'exec_mean(s)':>14}  {'batch_wall(s)':>14}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.backend:<6}  {row.case:<8}  {row.num_points:5d}  {row.events:6d}  {row.batch_size:5d}  "
            f"{row.compile_mean:16.6f}  {row.execute_mean:14.6f}  {row.total_elapsed:14.6f}"
        )
    if any(math.isnan(r.compile_mean) for r in rows):
        print(
            "Note: compile_mean=nan indicates the workload ran in synthetic mode ("
            "--synthetic), so no JAX compilation was performed."
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare CPU and GPU batch runtimes for the RPNN solver",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cases", nargs="+", default=["case9"], help="Pandapower cases to run")
    parser.add_argument("--duration", type=float, default=0.05, help="Simulation horizon (seconds)")
    parser.add_argument("--num-points", nargs="+", type=int, default=[21], help="Uniform sample counts")
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 4],
        help="Batch sizes (sequential repetitions) to time",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=2,
        help="Maximum number of event specs to include from the event list",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--rpnn-hidden", type=int, default=8, help="Hidden units for the RPNN")
    parser.add_argument(
        "--component-steps", type=int, default=None, help="Fixed steps per component solver (optional)"
    )
    parser.add_argument("--warmup-runs", type=int, default=0, help="Warm-up runs before timing batches")
    parser.add_argument("--integrator", choices=["diffrax", "rk4", "rk2"], default="diffrax")
    parser.add_argument(
        "--diffrax-solver",
        choices=["kvaerno5", "tsit5"],
        default="kvaerno5",
        help=(
            "Diffrax solver to use with --integrator=diffrax. Choose between the implicit "
            "default (kvaerno5) and the adaptive explicit alternative (tsit5). For fixed-step "
            "explicit benchmarking, switch --integrator to rk4 to use the built-in tableau."
        ),
    )
    parser.add_argument("--rpnn-rtol", type=float, default=1e-6, help="Diffrax relative tolerance")
    parser.add_argument("--rpnn-atol", type=float, default=1e-9, help="Diffrax absolute tolerance")
    parser.add_argument("--backend", choices=["cpu", "gpu"], help="Backend to run (single-worker mode)")
    parser.add_argument("--compare-backends", action="store_true", help="Run CPU and GPU workers and combine results")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/performance_logs/backend_batch_comparison.csv"),
        help="Destination CSV file for timing rows",
    )
    parser.add_argument("--event-file", type=Path, help="Optional JSON file containing event specs")
    parser.add_argument("--event-json", type=str, help="JSON string containing event specs")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose solver logging")
    parser.add_argument("--emit-json", action="store_true", help="Emit timing rows as JSON (worker mode)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run a fast synthetic workload instead of the full simulator",
    )
    return parser.parse_args()


def _run_worker(args: argparse.Namespace) -> list[TimingRow]:
    if not args.backend:
        raise ValueError("--backend is required when not using --compare-backends")

    events = _load_events(args.event_file, args.event_json, synthetic=args.synthetic)
    rows = _measure_backend(
        backend=args.backend,
        cases=args.cases,
        duration=args.duration,
        num_points=args.num_points,
        batch_sizes=args.batch_sizes,
        max_events=args.max_events,
        seed=args.seed,
        rpnn_hidden=args.rpnn_hidden,
        component_steps=args.component_steps,
        warmup_runs=args.warmup_runs,
        integrator=args.integrator,
        diffrax_solver=args.diffrax_solver,
        rtol=args.rpnn_rtol,
        atol=args.rpnn_atol,
        verbose=args.verbose,
        events=events,
        synthetic=args.synthetic,
    )
    return rows


def main() -> None:
    args = _parse_args()

    if args.compare_backends:
        backends: list[str] = ["cpu"]
        if _probe_gpu_available():
            backends.append("gpu")
        else:
            print("No GPU backend detected; running CPU timings only.")

        combined: list[TimingRow] = []
        for backend in backends:
            cmd = [
                sys.executable,
                "-m",
                "time_domain_differentiable.benchmarks.backend_batch_compare",
                "--backend",
                backend,
                "--duration",
                str(args.duration),
                "--max-events",
                str(args.max_events),
                "--seed",
                str(args.seed),
                "--rpnn-hidden",
                str(args.rpnn_hidden),
                "--warmup-runs",
                str(args.warmup_runs),
                "--integrator",
                args.integrator,
                "--diffrax-solver",
                args.diffrax_solver,
                "--rpnn-rtol",
                str(args.rpnn_rtol),
                "--rpnn-atol",
                str(args.rpnn_atol),
                "--output",
                str(args.output),
                "--emit-json",
            ]
            cmd.append("--cases")
            cmd.extend(args.cases)
            cmd.append("--num-points")
            cmd.extend(str(points) for points in args.num_points)
            cmd.append("--batch-sizes")
            cmd.extend(str(batch) for batch in args.batch_sizes)
            if args.component_steps is not None:
                cmd.extend(["--component-steps", str(args.component_steps)])
            if args.event_file:
                cmd.extend(["--event-file", str(args.event_file)])
            if args.event_json:
                cmd.extend(["--event-json", args.event_json])
            if args.verbose:
                cmd.append("--verbose")
            if args.synthetic:
                cmd.append("--synthetic")

            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env=_backend_env(backend),
            )
            backend_rows = [TimingRow(**row) for row in json.loads(completed.stdout)]
            combined.extend(backend_rows)

        if combined:
            _write_csv(combined, args.output)
        _print_summary(combined)
        return

    rows = _run_worker(args)
    if args.emit_json:
        print(json.dumps([asdict(row) for row in rows]))
    else:
        if rows:
            _write_csv(rows, args.output)
        _print_summary(rows)


if __name__ == "__main__":
    main()
