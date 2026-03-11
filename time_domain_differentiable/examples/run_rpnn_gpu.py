"""Example script to run the IEEE RPNN simulation on a GPU backend.

This mirrors :mod:`time_domain_differentiable.cli.main_clean_rpnn_IEEE24`
but makes two adjustments so the computation targets GPUs out of the box:

* Sets ``JAX_PLATFORM_NAME=gpu`` (when not already specified) before JAX is
  imported so that ``jax`` initialises on the accelerator.
* Temporarily disables the CPU-specific parallelism hint used by the CLI to
  avoid forcing Eigen/XLA to the host when a GPU is available.

All arguments are forwarded to :func:`time_domain_differentiable.cli.main_clean_rpnn_IEEE24.main`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Iterator


def _backend_env(backend: str) -> dict[str, str]:
    """Return a clean environment forcing JAX onto ``backend``."""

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
    """Return ``True`` if a JAX GPU backend can be created in isolation."""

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


@contextmanager
def _gpu_environment() -> Iterator[None]:
    """Ensure JAX initialises on the GPU backend."""

    # Encourage JAX to pick the GPU backend while remembering the previous
    # setting so the context remains side-effect free for callers.
    original_platform = os.environ.get("JAX_PLATFORM_NAME")
    os.environ.setdefault("JAX_PLATFORM_NAME", "gpu")

    # Clear CPU-only XLA hints so XLA remains free to target the accelerator.
    original_xla_flags = os.environ.get("XLA_FLAGS")
    if original_xla_flags and "--xla_cpu_multi_thread_eigen" in original_xla_flags:
        os.environ["XLA_FLAGS"] = " ".join(
            flag
            for flag in original_xla_flags.split()
            if flag != "--xla_cpu_multi_thread_eigen=true"
        )
    try:
        yield
    finally:
        if original_platform is not None:
            os.environ["JAX_PLATFORM_NAME"] = original_platform
        else:
            os.environ.pop("JAX_PLATFORM_NAME", None)
        if original_xla_flags is not None:
            os.environ["XLA_FLAGS"] = original_xla_flags
        else:
            os.environ.pop("XLA_FLAGS", None)


@contextmanager
def _disable_cpu_parallelism_hint() -> Iterator[None]:
    """Temporarily silence the CPU parallelism helper used by the CLI."""

    from unittest.mock import patch

    with patch(
        "time_domain_differentiable.utils.configure_cpu_parallelism",  # type: ignore[arg-type]
        lambda: None,
    ):
        yield


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the IEEE RPNN simulator using the GPU backend",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--case",
        default="118",
        help="Pandapower case to simulate (e.g. 118, case118, 24)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Simulation horizon in seconds",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=201,
        help="Number of global time samples across the simulation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling the residual networks and diagnostic checks",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-step diagnostics after the simulation",
    )
    parser.add_argument(
        "--plot-file",
        type=str,
        help="Destination for the diagnostic plot (defaults to simulation_results.png)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the diagnostic plot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Construct the case and exit without running the simulator",
    )
    parser.add_argument(
        "--compare-backends",
        action="store_true",
        help="Run both CPU and GPU backends (if available) and report timings",
    )
    args = parser.parse_args()

    plot_target = args.plot_file or "simulation_results.png"

    def _run_backend(backend: str) -> float:
        cmd = [
            sys.executable,
            "-m",
            "time_domain_differentiable.cli.main_clean_rpnn_IEEE24",
            "--case",
            str(args.case),
            "--duration",
            str(args.duration),
            "--num-points",
            str(args.num_points),
            "--seed",
            str(args.seed),
            "--plot-file",
            plot_target,
        ]
        if args.verbose:
            cmd.append("--verbose")
        if args.no_plot:
            cmd.append("--no-plot")
        if args.dry_run:
            cmd.append("--dry-run")

        start = time.perf_counter()
        completed = subprocess.run(cmd, env=_backend_env(backend), check=False)
        elapsed = time.perf_counter() - start
        if completed.returncode != 0:
            raise RuntimeError(
                f"Backend '{backend}' run failed with exit code {completed.returncode}"
            )
        return elapsed

    if args.compare_backends:
        cpu_elapsed = _run_backend("cpu")
        print(f"CPU backend run completed in {cpu_elapsed:.3f} s")

        if _probe_gpu_available():
            with _gpu_environment(), _disable_cpu_parallelism_hint():
                gpu_elapsed = _run_backend("gpu")
            print(f"GPU backend run completed in {gpu_elapsed:.3f} s")
            speedup = cpu_elapsed / gpu_elapsed if gpu_elapsed else float("nan")
            print(f"GPU/CPU speedup: {speedup:.2f}x")
        else:
            print("No GPU backend detected; skipping GPU comparison run.")
    else:
        backend = "gpu" if _probe_gpu_available() else "cpu"
        if backend == "gpu":
            with _gpu_environment(), _disable_cpu_parallelism_hint():
                elapsed = _run_backend("gpu")
        else:
            print("No GPU backend detected; running on CPU instead.")
            elapsed = _run_backend("cpu")
        print(f"{backend.upper()} backend run completed in {elapsed:.3f} s")


if __name__ == "__main__":
    main()

