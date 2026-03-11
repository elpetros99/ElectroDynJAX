"""Profile the admittance sparsity and matvec performance for a case."""

from __future__ import annotations

import argparse
import os
import time
from typing import Tuple

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)


def _benchmark_matvec(matrix, vector: jnp.ndarray, warmup: int, repeat: int) -> float:
    apply = jax.jit(lambda v: matrix @ v)

    for _ in range(max(warmup, 0)):
        jax.block_until_ready(apply(vector))

    if repeat <= 0:
        return 0.0

    start = time.perf_counter()
    for _ in range(repeat):
        out = apply(vector)
    jax.block_until_ready(out)
    elapsed = time.perf_counter() - start
    return elapsed / repeat


def _load_network(case: str, seed: int, duration: float, num_points: int):
    loader, case_tag = _resolve_case_loader(case)
    net = loader()
    network, *_rest = build_case(
        net,
        seed=seed,
        duration=duration,
        num_points=num_points,
    )
    return network, case_tag


def main(argv: Tuple[str, ...] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="9", help="Pandapower case name or number")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=0.05)
    parser.add_argument("--num-points", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args(argv)

    network, case_tag = _load_network(args.case, args.seed, args.duration, args.num_points)
    stats = network.admittance_statistics()

    print(f"Loaded case {case_tag} with admittance shape {stats.size}")
    print(
        "Density: G={:.4f}, B={:.4f}, Y={:.4f} | nnz: G={}, B={}, Y={}".format(
            stats.density_G,
            stats.density_B,
            stats.density_Y,
            stats.nnz_G,
            stats.nnz_B,
            stats.nnz_Y,
        )
    )
    print(
        f"Estimated flop cost per network solve: dense={stats.dense_flops_per_solve:,} "
        f"vs sparse={stats.sparse_flops_per_solve:,}"
    )

    key = jax.random.PRNGKey(args.seed)
    Y = network.combined_admittance()
    probe = jax.random.normal(key, (stats.size[0],), dtype=Y.dtype)

    dense_time = _benchmark_matvec(Y, probe, args.warmup, args.repeat)
    sparse_operator = jsparse.BCOO.fromdense(Y)
    sparse_time = _benchmark_matvec(sparse_operator, probe, args.warmup, args.repeat)

    ratio = float("inf") if sparse_time == 0 else dense_time / sparse_time
    print(
        "Average matvec runtime: dense={:.6e}s, sparse={:.6e}s (speedup {:.2f}x)".format(
            dense_time, sparse_time, ratio
        )
    )


if __name__ == "__main__":
    main()
