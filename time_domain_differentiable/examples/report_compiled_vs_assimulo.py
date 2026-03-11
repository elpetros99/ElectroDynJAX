"""Compare compiled batched RPNN simulations against Assimulo baselines."""

from __future__ import annotations

import argparse
import time
from typing import Sequence

import jax
import numpy as np

from time_domain_differentiable.examples.compiled_batch_rpnn import (
    _compile_batched_scan,
    prepare_batched_run,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    run_assimulo,
)


def _summarise(values: Sequence[float]) -> str:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return "n/a"
    return (
        f"min={arr.min():.4f}s median={np.median(arr):.4f}s "
        f"max={arr.max():.4f}s mean={arr.mean():.4f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compile the RPNN simulator once, execute a vmapped batch, "
            "and compare wall-clock timing against Assimulo runs."
        )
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
        help="Number of time samples across the simulation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of independent simulations to run in parallel",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling initial perturbations and event toggles",
    )
    parser.add_argument(
        "--assimulo-atol",
        type=float,
        default=1e-6,
        help="Assimulo absolute tolerance",
    )
    parser.add_argument(
        "--assimulo-rtol",
        type=float,
        default=1e-6,
        help="Assimulo relative tolerance",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit after argument parsing without running the timing comparison.",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run: skipping compiled-vs-Assimulo benchmark.")
        return

    batched = prepare_batched_run(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    run_batched = _compile_batched_scan(
        batched.sim, duration=args.duration, num_points=args.num_points
    )

    lowered = run_batched.lower(
        batched.ini_batch,
        batched.dts_batch,
        batched.buses_batch,
        batched.comps_batch,
        batched.idxs_batch,
        batched.deltas_batch,
        batched.masks_batch,
        batched.ni_batch,
        batched.nj_batch,
        batched.dG_batch,
        batched.dB_batch,
        batched.masks_net_batch,
    )

    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_elapsed = time.perf_counter() - compile_start

    run_start = time.perf_counter()
    t_final_batch, y_final_batch = compiled(
        batched.ini_batch,
        batched.dts_batch,
        batched.buses_batch,
        batched.comps_batch,
        batched.idxs_batch,
        batched.deltas_batch,
        batched.masks_batch,
        batched.ni_batch,
        batched.nj_batch,
        batched.dG_batch,
        batched.dB_batch,
        batched.masks_net_batch,
    )
    jax.block_until_ready((t_final_batch, y_final_batch))
    run_elapsed = time.perf_counter() - run_start

    masks_np = np.asarray(batched.masks_batch)
    event_counts = np.sum(masks_np, axis=(1, 2))

    print("=== Batched JAX simulator ===")
    print(f"Case              : {batched.case_tag}")
    print(f"Compilation time  : {compile_elapsed:.4f}s")
    print(
        f"Execution time    : {run_elapsed:.4f}s for {args.batch_size} simulations "
        "(vmapped)"
    )
    print(
        "Events per run    : "
        f"min={event_counts.min()} median={int(np.median(event_counts))} "
        f"max={event_counts.max()}"
    )

    deltas_np = np.asarray(batched.deltas_batch)
    if deltas_np.ndim == masks_np.ndim + 1:
        deltas_np = deltas_np[..., 0]
    effective_deltas = deltas_np * masks_np
    scenario_steps = effective_deltas.sum(axis=(1, 2))

    system_inputs = build_assimulo_inputs(batched.pandapower_net, batched.keep_buses)
    times = np.linspace(0.0, args.duration, args.num_points)

    assimulo_cpu_times = []
    assimulo_wall_start = time.perf_counter()
    for idx, magnitude in enumerate(scenario_steps):
        payload = {
            "target_bus": int(batched.target_bus[0]),
            "magnitude": float(magnitude),
        }
        assimulo_result = run_assimulo(
            system_inputs,
            times,
            "mechanical-step",
            batched.event_time,
            payload,
            atol=args.assimulo_atol,
            rtol=args.assimulo_rtol,
        )
        assimulo_cpu_times.append(float(assimulo_result["cpu_time"]))
    assimulo_wall_elapsed = time.perf_counter() - assimulo_wall_start

    print("\n=== Assimulo baseline (sequential) ===")
    print(
        f"Total wall time   : {assimulo_wall_elapsed:.4f}s for {args.batch_size} runs"
    )
    print(
        f"Wall time per run : {assimulo_wall_elapsed / args.batch_size:.4f}s"
    )
    print(f"Reported CPU stats: {_summarise(assimulo_cpu_times)}")

    print("\n=== Speedup summary ===")
    total_jax = compile_elapsed + run_elapsed
    print(
        f"Assimulo wall / JAX execute : {assimulo_wall_elapsed / run_elapsed:.2f}×"
    )
    print(
        f"Assimulo wall / JAX total   : {assimulo_wall_elapsed / total_jax:.2f}×"
    )


if __name__ == "__main__":
    main()
