"""Compare compilation and execution timings for batch modes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable, List

from time_domain_differentiable.examples.compiled_batch_rpnn import (
    BatchRunMetrics,
    execute_compiled_batch,
    prepare_batched_run,
)


@dataclass
class ModeResult:
    label: str
    metrics: BatchRunMetrics

    def summary_row(self) -> List[str]:
        return [
            self.label,
            f"{self.metrics.compile_time:.3f}",
            f"{self.metrics.execution_time:.3f}",
        ]


def _format_table(headers: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    columns = list(headers)
    data = [list(row) for row in rows]
    widths = [len(col) for col in columns]
    for row in data:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _format_line(values: Iterable[str]) -> str:
        return "  ".join(
            value.ljust(width) for value, width in zip(values, widths)
        )

    lines = [_format_line(columns), _format_line(["-" * w for w in widths])]
    lines.extend(_format_line(row) for row in data)
    return "\n".join(lines)


def _measure_mode(
    *,
    label: str,
    case: str,
    duration: float,
    num_points: int,
    batch_size: int,
    seed: int,
) -> ModeResult:
    inputs = prepare_batched_run(
        case=case,
        duration=duration,
        num_points=num_points,
        batch_size=batch_size,
        seed=seed,
    )
    metrics = execute_compiled_batch(
        inputs,
        duration=duration,
        num_points=num_points,
    )
    return ModeResult(label=label, metrics=metrics)


def _report_case(
    *,
    case: str,
    duration: float,
    num_points: int,
    batch_size: int,
    seed: int,
) -> None:
    compiled_batch = _measure_mode(
        label="compiled_batch_rpnn",
        case=case,
        duration=duration,
        num_points=num_points,
        batch_size=batch_size,
        seed=seed,
    )
    quartet = _measure_mode(
        label="compiled_quartet_rpnn",
        case=case,
        duration=duration,
        num_points=num_points,
        batch_size=batch_size,
        seed=seed,
    )

    ratio_compile = quartet.metrics.compile_time / compiled_batch.metrics.compile_time
    ratio_exec = quartet.metrics.execution_time / compiled_batch.metrics.execution_time

    print(
        f"Case {compiled_batch.metrics.case_tag} with batch_size={batch_size}, "
        f"duration={duration}, num_points={num_points}"
    )
    print(
        _format_table(
            ["mode", "compile_s", "execute_s"],
            [compiled_batch.summary_row(), quartet.summary_row()],
        )
    )
    print(
        "Relative timings (quartet / batch): "
        f"compile={ratio_compile:.3f}x, execute={ratio_exec:.3f}x"
    )
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare compilation and execution times between the reusable batch "
            "example and the pre-compiled quartet example."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["9", "14"],
        help="IEEE case identifiers to evaluate (e.g., 9 14 24).",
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
        "--batch-size",
        type=int,
        default=4,
        help="Number of simulations to compile in parallel.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed controlling random perturbations applied to the batch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after argument parsing without compiling or executing batches.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run: skipping batch-mode comparison execution.")
        return

    for case in args.cases:
        _report_case(
            case=case,
            duration=args.duration,
            num_points=args.num_points,
            batch_size=args.batch_size,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
