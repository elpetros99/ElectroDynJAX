"""Compile a batch of RPNN simulations together and report timings."""

from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np

from time_domain_differentiable.examples.compiled_batch_rpnn import (
    BatchRunMetrics,
    execute_compiled_batch,
    prepare_batched_run,
)


def _format_event_summary(event_counts: Iterable[int]) -> str:
    event_counts = np.asarray(list(event_counts))
    if not len(event_counts):
        return "0/0/0"
    return (
        f"{int(event_counts.min())}/"
        f"{int(np.median(event_counts))}/"
        f"{int(event_counts.max())}"
    )


def run_batched_quartet(
    *,
    case: str,
    duration: float,
    num_points: int,
    seed: int,
    batch_size: int = 4,
) -> BatchRunMetrics:
    """Compile and execute a batched run with parallel simulations."""

    inputs = prepare_batched_run(
        case=case,
        duration=duration,
        num_points=num_points,
        batch_size=batch_size,
        seed=seed,
    )

    metrics = execute_compiled_batch(inputs, duration=duration, num_points=num_points)

    print(
        "Prepared batched run with parameters:",
        {
            "batch_size": metrics.batch_size,
            "state_shape": inputs.ini_batch.shape,
            "event_slots": inputs.base_deltas.shape[1],
        },
    )
    print(
        f"Compilation time for batch of {metrics.batch_size}: "
        f"{metrics.compile_time:.3f} s",
    )
    print(
        f"Execution time (excluding compilation): {metrics.execution_time:.3f} s",
    )
    print(
        "Event counts per scenario (min/median/max):",
        _format_event_summary(metrics.event_counts),
    )

    return metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile a batch of RPNN simulations together and report compilation "
            "and execution timings."
        )
    )
    parser.add_argument(
        "--case",
        type=str,
        default="24",
        help="IEEE case identifier (e.g., 9, 14, 24)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.1,
        help="Simulation duration in seconds.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=21,
        help="Number of macro integration points.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed controlling random event perturbations.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of simulations to compile together.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without compiling or executing the quartet batch.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.dry_run:
        print("Dry run: skipping quartet batch execution.")
        return
    run_batched_quartet(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        seed=args.seed,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
