"""Contrast schedule-parameterized vs schedule-specialized JAX compilation."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import equinox as eqx
import jax
import numpy as np

from time_domain_differentiable.examples.compiled_batch_rpnn import (
    BatchRunMetrics,
    BatchedRunInputs,
    execute_compiled_batch,
    prepare_batched_run,
)


@dataclass
class SpecializationMetrics:
    """Timing information for a specialized compilation."""

    compile_time: float
    execution_time: float
    mechanical_power: np.ndarray
    rotor_speeds: np.ndarray


def _compile_specialized(
    inputs: BatchedRunInputs,
    *,
    duration: float,
    num_points: int,
) -> SpecializationMetrics:
    """Compile a batch assuming the event structure is fixed.

    The "general" executable produced by :func:`execute_compiled_batch`
    already performs ahead-of-time lowering once the array shapes are known,
    but the runtime schedule values are still treated as dynamic inputs. By
    closing over the event schedule here we allow the XLA optimizer to prune
    unused control-flow paths and constants that the more flexible entry point
    must retain.
    """

    dts_single = inputs.dts_batch[0]
    buses_single = inputs.buses_batch[0]
    comps_single = inputs.comps_batch[0]
    idxs_single = inputs.idxs_batch[0]
    deltas_single = inputs.deltas_batch[0]
    masks_single = inputs.masks_batch[0]
    ni_single = inputs.ni_batch[0]
    nj_single = inputs.nj_batch[0]
    dG_single = inputs.dG_batch[0]
    dB_single = inputs.dB_batch[0]
    masks_net_single = inputs.masks_net_batch[0]

    def run_single(ini_single):
        t_final_val, y_final, *_rest = inputs.sim._run_scan(  # pylint: disable=protected-access
            ini_single,
            dts_single,
            buses_single,
            comps_single,
            idxs_single,
            deltas_single,
            masks_single,
            ni_single,
            nj_single,
            dG_single,
            dB_single,
            masks_net_single,
            duration,
            num_points,
        )
        return t_final_val, y_final

    run_batch = eqx.filter_jit(jax.vmap(run_single))

    lowered = run_batch.lower(inputs.ini_batch)

    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_elapsed = time.perf_counter() - compile_start

    exec_start = time.perf_counter()
    t_final_batch, y_final_batch = compiled(inputs.ini_batch)
    jax.block_until_ready((t_final_batch, y_final_batch))
    exec_elapsed = time.perf_counter() - exec_start

    speeds = np.array(y_final_batch)[:, inputs.target_bus[0], inputs.target_bus[1], 1]
    mech_power = np.array(y_final_batch)[:, inputs.target_bus[0], inputs.target_bus[1], 4]

    return SpecializationMetrics(
        compile_time=compile_elapsed,
        execution_time=exec_elapsed,
        mechanical_power=mech_power,
        rotor_speeds=speeds,
    )


def _summarize(title: str, metrics: BatchRunMetrics | SpecializationMetrics) -> None:
    print(f"{title}:")
    print(f"  compile time:  {metrics.compile_time:.3f} s")
    print(f"  execution time: {metrics.execution_time:.3f} s")
    print(
        "  sample mech power (pu):",
        np.array2string(np.asarray(metrics.mechanical_power)[:4], precision=3),
    )
    print(
        "  sample rotor speed (pu):",
        np.array2string(np.asarray(metrics.rotor_speeds)[:4], precision=3),
    )


def main(
    *,
    case: str,
    duration: float,
    num_points: int,
    batch_size: int,
    seed: int,
) -> None:
    inputs = prepare_batched_run(
        case=case,
        duration=duration,
        num_points=num_points,
        batch_size=batch_size,
        seed=seed,
    )

    print(
        "Comparing a schedule-parameterized executable (schedule passed as an input) "
        "against a version where the schedule values are baked into the program graph."
    )
    print(f"Case: {inputs.case_tag}; batch size: {batch_size}; steps: {num_points}")

    general_metrics = execute_compiled_batch(
        inputs, duration=duration, num_points=num_points
    )
    specialized_metrics = _compile_specialized(
        inputs, duration=duration, num_points=num_points
    )

    _summarize("Schedule-parameterized executable", general_metrics)
    _summarize("Schedule-specialized executable", specialized_metrics)

    print("Speedup ratios (general/specialized):")
    print(
        f"  compile:  {general_metrics.compile_time / specialized_metrics.compile_time:.2f}x"
    )
    print(
        f"  execute:  {general_metrics.execution_time / specialized_metrics.execution_time:.2f}x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Show how schedule specialization changes JAX compile characteristics.",
    )
    parser.add_argument(
        "--case",
        default="118",
        help="Pandapower case to simulate (e.g. 9, 14, 24, 118)",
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
        help="Number of macro time steps",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of scenarios to run in parallel",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for perturbations",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after argument parsing without compiling the specialized executables.",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run: skipping compiler specialization benchmark.")
        raise SystemExit(0)

    main(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        batch_size=args.batch_size,
        seed=args.seed,
    )
