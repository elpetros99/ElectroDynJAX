"""Tutorial: Monte Carlo analysis of IEEE case 9 load disturbances.

This script demonstrates how to perform a large-scale Monte Carlo experiment on
(topologically) the same reduced IEEE case 9 network used throughout the
repository.  We focus on *vectorised* evaluation: 1,000 random load
configurations are generated in a single JAX array, converted into perturbed
initial states, and dispatched through the compiled simulator core with
``jax.vmap``.  The goal is to help new users understand how batched workflows can
be built without sacrificing transparency.

What you will learn
-------------------
* How to construct the reduced case 9 system once and reuse the compiled scan
  kernel for hundreds of runs.
* How to express load perturbations as per-unit multipliers and broadcast them to
  the initial state tensor.
* How to compute useful statistics (maximum rotor-speed excursion and final
  steady-state offsets) directly inside JAX, avoiding Python loops altogether.
* How to visualise aggregate behaviour with histograms and percentile envelopes.

Execute the tutorial directly from the repository root::

    python tutorials/case9_monte_carlo.py

The runtime on a CPU-only laptop is typically under a minute thanks to JAX's
batching capabilities.
"""

from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


@dataclass
class MonteCarloConfig:
    """Configuration controlling the Monte Carlo ensemble."""

    num_trials: int = 1_000
    duration: float = 0.35
    samples: int = 151
    load_scale_min: float = 0.7
    load_scale_max: float = 1.4
    seed: int = 2024


@dataclass
class Case9Metadata:
    """Auxiliary information about the reduced case 9 representation."""

    base_state: Array
    generator_indices: Array
    load_indices: Array
    base_active: Array
    base_reactive: Array


def _initialise_case9(config: MonteCarloConfig) -> Tuple[Simulator, Case9Metadata]:
    """Build the reduced case 9 system once for the entire experiment."""

    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    net = case_loader()
    # build_case returns 5 values: network, initial_state, pandapower_net, keep_buses, diagnostics
    network, initial_state, pandapower_net, keep_buses, _ = rpnn_cli.build_case(
        net,
        seed=config.seed,
        duration=config.duration,
        num_points=config.samples,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(pandapower_net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(bus) for bus in pandapower_net.gen.bus.to_numpy()]
    load_buses = [int(bus) for bus in pandapower_net.load.bus.to_numpy()]

    generator_indices = jnp.asarray([keep_map[bus] for bus in gen_buses], dtype=jnp.int32)
    load_indices = jnp.asarray([keep_map[bus] for bus in load_buses], dtype=jnp.int32)

    base_state = jnp.asarray(initial_state)
    base_active = base_state[load_indices, 0, 0]
    base_reactive = base_state[load_indices, 0, 1]

    simulator = Simulator(network=network, verbose=False)
    metadata = Case9Metadata(
        base_state=base_state,
        generator_indices=generator_indices,
        load_indices=load_indices,
        base_active=base_active,
        base_reactive=base_reactive,
    )
    return simulator, metadata


def _apply_scales(metadata: Case9Metadata, scale_matrix: Array) -> Array:
    """Vectorised alternative to :func:`_batch_initial_states` using broadcasting."""

    dtype = metadata.base_state.dtype
    base = metadata.base_state
    batch = jnp.repeat(base[None, ...], scale_matrix.shape[0], axis=0)
    scales = jnp.asarray(scale_matrix, dtype=dtype)
    load_slots = np.asarray(np.array(metadata.load_indices), dtype=int)
    base_active = np.asarray(np.array(metadata.base_active), dtype=float)
    base_reactive = np.asarray(np.array(metadata.base_reactive), dtype=float)

    for col_idx, load_slot in enumerate(load_slots):
        p_values = jnp.asarray(base_active[col_idx], dtype=dtype) * scales[:, col_idx]
        q_values = jnp.asarray(base_reactive[col_idx], dtype=dtype) * scales[:, col_idx]
        batch = batch.at[:, load_slot, 0, 0].set(p_values)
        batch = batch.at[:, load_slot, 0, 1].set(q_values)

    return batch


def _compile_solver(sim: Simulator, config: MonteCarloConfig, ini_state: Array):
    """Return a JIT-compiled callable that advances the dynamics without Python loops.

    Note: Uses filter_jit instead of lower+compile to allow vmap composition.
    The lower+compile approach creates a fully compiled function that cannot be
    transformed with vmap, causing "Cannot apply JAX transformations" errors.
    """

    schedule = sim.prepare_events(config.duration, config.samples)

    # Use filter_jit instead of lower+compile to allow vmap
    @eqx.filter_jit
    def run_once(state: Array):
        return sim._run_scan(state, *schedule, config.duration, config.samples)

    return run_once


def _scenario_metrics(
    runner, metadata: Case9Metadata, state: Array
) -> Tuple[Array, Array]:
    """Execute one simulation and summarise the rotor-speed behaviour."""

    _, _, hist, *_ = runner(state)
    y_hist = hist[1]
    # The scan stores collocation trajectories for each macro step.  We retain the
    # last collocation sample because it represents the state handed to the next
    # macro step.
    collocation_final = y_hist[:, -1, :, 0, :]
    gen_slots = jnp.asarray(metadata.generator_indices, dtype=jnp.int32)
    omegas = jnp.take(collocation_final[..., 1], gen_slots, axis=1)
    initial = jnp.take(state[:, 0, 1], gen_slots, axis=0)
    omegas = jnp.vstack([initial[None, :], omegas])
    max_dev = jnp.max(jnp.abs(omegas))
    final_offset = omegas[-1]
    return max_dev, final_offset


def run_monte_carlo(config: MonteCarloConfig):
    simulator, metadata = _initialise_case9(config)
    rng = jax.random.PRNGKey(config.seed)
    dtype = metadata.base_state.dtype
    scale_matrix = jax.random.uniform(
        rng,
        shape=(config.num_trials, metadata.load_indices.shape[0]),
        minval=config.load_scale_min,
        maxval=config.load_scale_max,
        dtype=dtype,
    )
    initial_batch = _apply_scales(metadata, scale_matrix)
    runner = _compile_solver(simulator, config, metadata.base_state)

    vectorised_metrics = jax.vmap(lambda state: _scenario_metrics(runner, metadata, state))
    max_dev, final_offsets = vectorised_metrics(initial_batch)
    return scale_matrix, max_dev, final_offsets


def plot_histograms(max_dev: np.ndarray, final_offsets: np.ndarray) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(max_dev, bins=40, color="#1f77b4", alpha=0.8)
    plt.xlabel("Peak |omega| across generators [p.u.]")
    plt.ylabel("Count")
    plt.title("Distribution of peak rotor-speed excursions")

    plt.subplot(1, 2, 2)
    for idx in range(final_offsets.shape[1]):
        plt.hist(final_offsets[:, idx], bins=40, alpha=0.6, label=f"Gen {idx + 1}")
    plt.xlabel("Final omega [p.u.]")
    plt.title("Steady-state offsets per generator")
    plt.legend()

    plt.tight_layout()
    plt.show()


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    config = MonteCarloConfig()

    print(
        "Running Monte Carlo ensemble with "
        f"{config.num_trials} trials in the range "
        f"[{config.load_scale_min:.2f}, {config.load_scale_max:.2f}]"
    )
    scales, max_dev, final_offsets = run_monte_carlo(config)

    max_dev_np = np.asarray(max_dev)
    final_offsets_np = np.asarray(final_offsets)
    print(
        "Peak |omega| statistics: min = {:.4f}, median = {:.4f}, max = {:.4f}".format(
            float(max_dev_np.min()), float(np.median(max_dev_np)), float(max_dev_np.max())
        )
    )
    for idx in range(final_offsets_np.shape[1]):
        column = final_offsets_np[:, idx]
        print(
            f"Generator {idx + 1}: mean final omega = {float(column.mean()):.5f} p.u., "
            f"std = {float(column.std()):.5f}"
        )

    plot_histograms(max_dev_np, final_offsets_np)


if __name__ == "__main__":  # pragma: no cover - tutorial entry point
    main()
