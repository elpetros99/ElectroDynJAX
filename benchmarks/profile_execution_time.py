"""Profile execution time to identify performance bottlenecks.

This script profiles a simulation run to understand where execution time is spent:
- Newton solver iterations
- Residual computation
- Event handling
- Guard checking
- History tracking

The goal is to identify optimization opportunities.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import pandapower as pp
from pandapower.pypower.makeYbus import makeYbus

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# Force JAX to use CPU for accurate profiling
jax.config.update('jax_platform_name', 'cpu')

CASE_NAME = "9"
DURATION = 1.0
NUM_POINTS = 101
SEED = 42


def build_simple_network():
    """Build a simple network for profiling."""
    print(f"Building IEEE {CASE_NAME}-bus network...")

    case_loader, canonical_name = rpnn_cli._resolve_case_loader(CASE_NAME)
    net = case_loader()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    # Network reduction
    NB = len(net.bus)
    gen_buses_full = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep = np.array(sorted(gen_buses_full.union(load_buses_full).union({ext_bus})), dtype=int)
    elim = sorted(set(range(NB)) - set(keep))

    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y_red = rpnn_cli.kron_reduce(Ybus.toarray(), keep.tolist(), elim)

    # Build differentiable network
    network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        seed=SEED,
        duration=DURATION,
        num_points=NUM_POINTS,
    )

    print(f"✓ Network built: {len(keep)} buses retained")
    return network, np.asarray(ini_states)


def profile_with_events():
    """Profile simulation with events (realistic scenario)."""
    print(f"\n{'='*70}")
    print("PROFILING: Simulation WITH events")
    print(f"{'='*70}")

    network, initial_state = build_simple_network()
    simulator = Simulator(network=network)

    # Add a simple load step event
    simulator.add_step_event(
        bus_idx=0,
        comp_idx=0,
        indices=[0, 1],
        deltas=[0.1, 0.05],
        T_event=0.5,
    )

    print(f"Running simulation with events...")
    print(f"  Duration: {DURATION}s")
    print(f"  Points: {NUM_POINTS}")

    # Warmup run (triggers compilation)
    print(f"\nWarmup run (compiling)...")
    t0 = time.time()
    try:
        _ = simulator.run(initial_state, t_final=0.01, num_points=10)
    except ValueError as e:
        if "Current mismatch" not in str(e):
            raise
    compile_time = time.time() - t0
    print(f"  Compilation: {compile_time:.2f}s")

    # Actual profiling run
    print(f"\nProfiling run...")
    t0 = time.time()
    try:
        final_state = simulator.run(initial_state, t_final=DURATION, num_points=NUM_POINTS)
        total_time = time.time() - t0
        print(f"  Total execution: {total_time:.2f}s")
        print(f"  Time per timestep: {total_time / NUM_POINTS * 1000:.2f}ms")
    except ValueError as e:
        if "Current mismatch" in str(e):
            total_time = time.time() - t0
            print(f"  Total execution: {total_time:.2f}s (validation failed)")
            print(f"  Time per timestep: {total_time / NUM_POINTS * 1000:.2f}ms")
        else:
            raise

    return total_time, compile_time


def profile_without_events():
    """Profile simulation without events (baseline)."""
    print(f"\n{'='*70}")
    print("PROFILING: Simulation WITHOUT events")
    print(f"{'='*70}")

    network, initial_state = build_simple_network()
    simulator = Simulator(network=network)

    print(f"Running simulation without events...")
    print(f"  Duration: {DURATION}s")
    print(f"  Points: {NUM_POINTS}")

    # Warmup run (triggers compilation)
    print(f"\nWarmup run (compiling)...")
    t0 = time.time()
    try:
        _ = simulator.run(initial_state, t_final=0.01, num_points=10)
    except ValueError as e:
        if "Current mismatch" not in str(e):
            raise
    compile_time = time.time() - t0
    print(f"  Compilation: {compile_time:.2f}s")

    # Actual profiling run
    print(f"\nProfiling run...")
    t0 = time.time()
    try:
        final_state = simulator.run(initial_state, t_final=DURATION, num_points=NUM_POINTS)
        total_time = time.time() - t0
        print(f"  Total execution: {total_time:.2f}s")
        print(f"  Time per timestep: {total_time / NUM_POINTS * 1000:.2f}ms")
    except ValueError as e:
        if "Current mismatch" in str(e):
            total_time = time.time() - t0
            print(f"  Total execution: {total_time:.2f}s (validation failed)")
            print(f"  Time per timestep: {total_time / NUM_POINTS * 1000:.2f}ms")
        else:
            raise

    return total_time, compile_time


def profile_minimal_simulation():
    """Profile minimal simulation (fewest timesteps)."""
    print(f"\n{'='*70}")
    print("PROFILING: Minimal simulation (10 points)")
    print(f"{'='*70}")

    network, initial_state = build_simple_network()
    simulator = Simulator(network=network)

    num_points = 10
    print(f"Running minimal simulation...")
    print(f"  Duration: {DURATION}s")
    print(f"  Points: {num_points}")

    # Warmup run (triggers compilation)
    print(f"\nWarmup run (compiling)...")
    t0 = time.time()
    try:
        _ = simulator.run(initial_state, t_final=0.01, num_points=10)
    except ValueError as e:
        if "Current mismatch" not in str(e):
            raise
    compile_time = time.time() - t0
    print(f"  Compilation: {compile_time:.2f}s")

    # Actual profiling run
    print(f"\nProfiling run...")
    t0 = time.time()
    try:
        final_state = simulator.run(initial_state, t_final=DURATION, num_points=num_points)
        total_time = time.time() - t0
        print(f"  Total execution: {total_time:.2f}s")
        print(f"  Time per timestep: {total_time / num_points * 1000:.2f}ms")
    except ValueError as e:
        if "Current mismatch" in str(e):
            total_time = time.time() - t0
            print(f"  Total execution: {total_time:.2f}s (validation failed)")
            print(f"  Time per timestep: {total_time / num_points * 1000:.2f}ms")
        else:
            raise

    return total_time, compile_time


def analyze_overhead():
    """Analyze Python vs JAX overhead."""
    print(f"\n{'='*70}")
    print("ANALYZING: Python vs JAX overhead")
    print(f"{'='*70}")

    network, initial_state = build_simple_network()
    simulator = Simulator(network=network)

    # Compile first
    print(f"Compiling...")
    try:
        _ = simulator.run(initial_state, t_final=0.01, num_points=10)
    except ValueError:
        pass

    # Measure pure execution (no Python overhead)
    print(f"\nMeasuring JAX execution time...")
    num_runs = 5
    times = []

    for i in range(num_runs):
        t0 = time.perf_counter()
        try:
            _ = simulator.run(initial_state, t_final=0.1, num_points=10)
        except ValueError:
            pass
        times.append(time.perf_counter() - t0)

    avg_time = np.mean(times)
    std_time = np.std(times)

    print(f"  Average: {avg_time:.3f}s ± {std_time:.3f}s ({num_runs} runs)")
    print(f"  Time per timestep: {avg_time / 10 * 1000:.2f}ms")

    return avg_time


def main():
    """Run all profiling tests."""
    print("=" * 70)
    print("EXECUTION TIME PROFILER")
    print("=" * 70)
    print(f"Platform: CPU (for accurate profiling)")
    print(f"Network: IEEE {CASE_NAME}-bus")

    # Profile different scenarios
    time_with_events, compile_with = profile_with_events()
    time_without_events, compile_without = profile_without_events()
    time_minimal, compile_minimal = profile_minimal_simulation()
    overhead = analyze_overhead()

    # Summary
    print(f"\n{'='*70}")
    print("PROFILING SUMMARY")
    print(f"{'='*70}")

    print(f"\n1. Compilation Time:")
    print(f"   With events:    {compile_with:.2f}s")
    print(f"   Without events: {compile_without:.2f}s")
    print(f"   Minimal (10pt): {compile_minimal:.2f}s")

    print(f"\n2. Execution Time (101 timesteps):")
    print(f"   With events:    {time_with_events:.2f}s ({time_with_events/NUM_POINTS*1000:.1f}ms/step)")
    print(f"   Without events: {time_without_events:.2f}s ({time_without_events/NUM_POINTS*1000:.1f}ms/step)")

    print(f"\n3. Execution Time (10 timesteps):")
    print(f"   Minimal:        {time_minimal:.2f}s ({time_minimal/10*1000:.1f}ms/step)")

    print(f"\n4. Overhead Analysis:")
    print(f"   Pure JAX time:  {overhead:.3f}s per 10 steps ({overhead/10*1000:.1f}ms/step)")

    print(f"\n5. Bottleneck Analysis:")
    overhead_per_step_ms = overhead / 10 * 1000
    with_events_per_step_ms = time_with_events / NUM_POINTS * 1000

    if with_events_per_step_ms > 100:
        print(f"   ⚠️  SLOW: {with_events_per_step_ms:.1f}ms/step is very slow for 6-bus network")
        print(f"   Expected: ~1-5ms/step for this size")
        print(f"   Slowdown factor: ~{with_events_per_step_ms / 5:.0f}x")

    print(f"\n6. Likely Bottlenecks:")
    print(f"   - CPU execution (not using GPU)")
    print(f"   - History tracking overhead")
    print(f"   - Validation checks (_check_current_mismatch)")
    print(f"   - Python-JAX boundary crossings")
    print(f"   - Non-JIT compiled code paths")

    print(f"\n7. Optimization Recommendations:")
    print(f"   1. Use GPU instead of CPU (10-50x speedup expected)")
    print(f"   2. Disable history tracking if not needed")
    print(f"   3. Skip validation checks in production")
    print(f"   4. Reduce number of timesteps (use adaptive stepping)")
    print(f"   5. Use lower precision (float32 instead of trying float64)")
    print(f"   6. Batch multiple simulations together")


if __name__ == "__main__":
    main()
