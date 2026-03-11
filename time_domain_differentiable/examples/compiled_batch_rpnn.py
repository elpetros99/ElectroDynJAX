"""Batch run the IEEE benchmark with a single compiled simulator."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from typing import Any, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (  # noqa: E501
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.utils import configure_cpu_parallelism


def _compile_batched_scan(
    sim: Simulator,
    *,
    duration: float,
    num_points: int,
):
    """Return a JIT-compiled, vmapped scan operating on batches."""

    def run_single(
        ini,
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
    ):
        t_final_val, y_final, *_rest = sim._run_scan(
            ini,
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
            duration,
            num_points,
        )
        return t_final_val, y_final

    def run_batch(
        ini,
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
    ):
        return jax.vmap(
            run_single,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        )(
            ini,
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
        )

    return eqx.filter_jit(run_batch)


@dataclass
class BatchedRunInputs:
    sim: Simulator
    case_tag: str
    target_bus: Tuple[int, int]
    event_time: float
    ini_batch: jax.Array
    dts_batch: jax.Array
    buses_batch: jax.Array
    comps_batch: jax.Array
    idxs_batch: jax.Array
    deltas_batch: jax.Array
    masks_batch: jax.Array
    ni_batch: jax.Array
    nj_batch: jax.Array
    dG_batch: jax.Array
    dB_batch: jax.Array
    masks_net_batch: jax.Array
    base_deltas: jax.Array
    base_masks: jax.Array
    keep_buses: np.ndarray
    pandapower_net: Any


@dataclass
class BatchRunMetrics:
    """Structured timing and event statistics from a batched execution."""

    case_tag: str
    batch_size: int
    compile_time: float
    execution_time: float
    event_counts: np.ndarray
    mechanical_power: np.ndarray
    rotor_speeds: np.ndarray


def execute_compiled_batch(
    inputs: BatchedRunInputs,
    *,
    duration: float,
    num_points: int,
) -> BatchRunMetrics:
    """Compile and execute the batched scan, returning timing metrics."""

    run_batched = _compile_batched_scan(inputs.sim, duration=duration, num_points=num_points)

    lowered = run_batched.lower(
        inputs.ini_batch,
        inputs.dts_batch,
        inputs.buses_batch,
        inputs.comps_batch,
        inputs.idxs_batch,
        inputs.deltas_batch,
        inputs.masks_batch,
        inputs.ni_batch,
        inputs.nj_batch,
        inputs.dG_batch,
        inputs.dB_batch,
        inputs.masks_net_batch,
    )

    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_elapsed = time.perf_counter() - compile_start

    exec_start = time.perf_counter()
    t_final_batch, y_final_batch = compiled(
        inputs.ini_batch,
        inputs.dts_batch,
        inputs.buses_batch,
        inputs.comps_batch,
        inputs.idxs_batch,
        inputs.deltas_batch,
        inputs.masks_batch,
        inputs.ni_batch,
        inputs.nj_batch,
        inputs.dG_batch,
        inputs.dB_batch,
        inputs.masks_net_batch,
    )
    jax.block_until_ready((t_final_batch, y_final_batch))
    exec_elapsed = time.perf_counter() - exec_start

    event_counts = np.sum(np.array(inputs.masks_batch), axis=(1, 2))
    speeds = np.array(y_final_batch)[:, inputs.target_bus[0], inputs.target_bus[1], 1]
    mech_power = np.array(y_final_batch)[:, inputs.target_bus[0], inputs.target_bus[1], 4]

    return BatchRunMetrics(
        case_tag=inputs.case_tag,
        batch_size=inputs.masks_batch.shape[0],
        compile_time=compile_elapsed,
        execution_time=exec_elapsed,
        event_counts=event_counts,
        mechanical_power=mech_power,
        rotor_speeds=speeds,
    )


def prepare_batched_run(
    *,
    case: str,
    duration: float,
    num_points: int,
    batch_size: int,
    seed: int,
) -> BatchedRunInputs:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num_points must be at least 2")

    random.seed(seed)
    np.random.seed(seed)

    configure_cpu_parallelism()
    jax.config.update("jax_enable_x64", True)

    key = jax.random.PRNGKey(seed)

    loader, case_tag = _resolve_case_loader(case)
    net = loader()
    network, ini, net, keep_buses, _diag = build_case(
        net,
        seed=seed,
        duration=duration,
        num_points=num_points,
    )

    sim = Simulator(network, verbose=False)

    # Locate a synchronous generator component to perturb.
    target_bus = None
    for bus_idx, comps in enumerate(sim.network.components):
        for comp_idx, comp in enumerate(comps):
            if getattr(comp, "n_states", 0) >= 5:
                target_bus = (bus_idx, comp_idx)
                break
        if target_bus is not None:
            break
    if target_bus is None:
        raise ValueError("No synchronous generator available for the mechanical step event")

    event_time = 0.03
    sim.add_step_event(
        bus_idx=target_bus[0],
        comp_idx=target_bus[1],
        indices=[4, 4, 4],
        deltas=[0.5, -0.2, 0.1],
        T_event=event_time,
    )

    schedule = sim.prepare_events(duration, num_points)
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
    ) = tuple(jnp.asarray(x) for x in schedule)

    max_events = deltas.shape[1]
    ini = jnp.asarray(ini)
    ini_batch = jnp.broadcast_to(ini, (batch_size,) + ini.shape)

    dts_batch = jnp.broadcast_to(dts, (batch_size,) + dts.shape)
    buses_batch = jnp.broadcast_to(buses, (batch_size,) + buses.shape)
    comps_batch = jnp.broadcast_to(comps, (batch_size,) + comps.shape)
    idxs_batch = jnp.broadcast_to(idxs, (batch_size,) + idxs.shape)
    ni_batch = jnp.broadcast_to(ni, (batch_size,) + ni.shape)
    nj_batch = jnp.broadcast_to(nj, (batch_size,) + nj.shape)
    dG_batch = jnp.broadcast_to(dG, (batch_size,) + dG.shape)
    dB_batch = jnp.broadcast_to(dB, (batch_size,) + dB.shape)
    masks_net_batch = jnp.broadcast_to(masks_net, (batch_size,) + masks_net.shape)

    key, sub = jax.random.split(key)
    delta_scaling = 1.0 + 0.5 * jax.random.normal(sub, (batch_size,) + deltas.shape)
    deltas_batch = deltas[None, ...] * delta_scaling

    key, sub = jax.random.split(key)
    keep_prob = jax.random.uniform(sub, (batch_size, max_events))
    base_mask = masks[None, ...]
    masks_batch = jnp.where(
        base_mask,
        keep_prob[:, None, :] < 0.7,
        False,
    )

    if max_events:
        first_event = jnp.broadcast_to(masks[:, 0], (batch_size, masks.shape[0]))
        masks_batch = masks_batch.at[:, :, 0].set(first_event)

    return BatchedRunInputs(
        sim=sim,
        case_tag=case_tag,
        target_bus=target_bus,
        event_time=event_time,
        ini_batch=ini_batch,
        dts_batch=dts_batch,
        buses_batch=buses_batch,
        comps_batch=comps_batch,
        idxs_batch=idxs_batch,
        deltas_batch=deltas_batch,
        masks_batch=masks_batch,
        ni_batch=ni_batch,
        nj_batch=nj_batch,
        dG_batch=dG_batch,
        dB_batch=dB_batch,
        masks_net_batch=masks_net_batch,
        base_deltas=deltas,
        base_masks=masks,
        keep_buses=np.asarray(keep_buses, dtype=int),
        pandapower_net=net,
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

    max_events = inputs.base_deltas.shape[1]
    print(f"Schedule supports up to {max_events} component events per macro step.")

    metrics = execute_compiled_batch(
        inputs, duration=duration, num_points=num_points
    )

    print(
        f"Compiled batched simulator for case {metrics.case_tag} in {metrics.compile_time:.3f}s"
    )
    print(
        f"Executed {metrics.batch_size} simulations in parallel in {metrics.execution_time:.3f}s"
    )
    print(
        "Event counts per scenario (min/median/max): "
        f"{metrics.event_counts.min()}/"
        f"{np.median(metrics.event_counts)}/"
        f"{metrics.event_counts.max()}"
    )
    print(
        "Sample mechanical power trajectories (pu): "
        f"{metrics.mechanical_power[:5]}"
    )
    print(
        "Sample rotor speeds (pu): "
        f"{metrics.rotor_speeds[:5]}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compile the IEEE RPNN simulator once and run a batch of cases",
    )
    parser.add_argument(
        "--case",
        default="118",
        help="Pandapower case to simulate (e.g. 24, 118, case118)",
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
        "--dry-run",
        action="store_true",
        help="Exit after parsing arguments without compiling or executing batches.",
    )
    args = parser.parse_args()
    if args.dry_run:
        print("Dry run: skipping compiled batch execution.")
        raise SystemExit(0)
    main(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        batch_size=args.batch_size,
        seed=args.seed,
    )
