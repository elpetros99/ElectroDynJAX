"""Benchmark RPNN solver optimizations.

This script compares performance with and without optimizations:
1. Warm-start Newton solver
2. Adaptive tolerance
3. Fused admittance calculation

Usage:
    python tutorials/benchmark_rpnn_optimizations.py
"""
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandapower as pp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.models import VoltageResidual


def benchmark_simulation(
    simulator, ini_cond, duration, num_points, num_runs=5, name="Default"
):
    """Benchmark simulation with proper GPU synchronization."""

    # Warmup
    result = simulator.run(ini_cond, t_final=duration, num_points=num_points)

    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        result = simulator.run(ini_cond, t_final=duration, num_points=num_points)
        # Force GPU synchronization
        if hasattr(result, 'block_until_ready'):
            result.block_until_ready()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    mean_time = np.mean(times)
    std_time = np.std(times)

    print(f"\n{name}:")
    print(f"  Mean: {mean_time:.4f}s ± {std_time:.4f}s")
    print(f"  Min:  {np.min(times):.4f}s")
    print(f"  Max:  {np.max(times):.4f}s")

    return mean_time


def create_simulator_variants(network):
    """Create simulator variants with different optimization settings."""

    # Baseline: All optimizations disabled
    residual_baseline = VoltageResidual(
        network=network,
        tol=1e-12,
        use_warm_start=False,  # DISABLED
        adaptive_tolerance=False,  # DISABLED
    )

    # Warm-start only
    residual_warmstart = VoltageResidual(
        network=network,
        tol=1e-12,
        use_warm_start=True,  # ENABLED
        adaptive_tolerance=False,
    )

    # Adaptive tolerance only
    residual_adaptive = VoltageResidual(
        network=network,
        tol=1e-12,
        use_warm_start=False,
        adaptive_tolerance=True,  # ENABLED
    )

    # All optimizations
    residual_optimized = VoltageResidual(
        network=network,
        tol=1e-12,
        use_warm_start=True,  # ENABLED
        adaptive_tolerance=True,  # ENABLED
    )

    return {
        "baseline": residual_baseline,
        "warmstart": residual_warmstart,
        "adaptive": residual_adaptive,
        "optimized": residual_optimized,
    }


def test_fused_admittance(network, num_iterations=1000):
    """Benchmark fused vs complex admittance calculation."""

    print("\n" + "=" * 60)
    print("Testing Fused Admittance Calculation")
    print("=" * 60)

    # Create random voltages
    n_buses = network.G.shape[0]
    voltages = jnp.array(np.random.rand(n_buses, 2).astype(np.float64))
    voltages = voltages.at[:, 0].set(jnp.abs(voltages[:, 0]) + 0.9)  # Magnitude > 0

    # Warmup both methods
    i_r_complex, i_i_complex = network.calculate_currents_network(voltages, use_fused=False)
    i_r_fused, i_i_fused = network.calculate_currents_network(voltages, use_fused=True)

    # Verify they produce same results
    diff_r = np.max(np.abs(np.asarray(i_r_complex) - np.asarray(i_r_fused)))
    diff_i = np.max(np.abs(np.asarray(i_i_complex) - np.asarray(i_i_fused)))
    print(f"\nResult verification:")
    print(f"  Max difference (real): {diff_r:.3e}")
    print(f"  Max difference (imag): {diff_i:.3e}")

    if diff_r > 1e-10 or diff_i > 1e-10:
        print("  ⚠ WARNING: Results differ significantly!")
    else:
        print("  ✓ Results match within tolerance")

    # Benchmark complex arithmetic
    start = time.perf_counter()
    for _ in range(num_iterations):
        i_r, i_i = network.calculate_currents_network(voltages, use_fused=False)
        i_r.block_until_ready()
    complex_time = time.perf_counter() - start

    # Benchmark fused calculation
    start = time.perf_counter()
    for _ in range(num_iterations):
        i_r, i_i = network.calculate_currents_network(voltages, use_fused=True)
        i_r.block_until_ready()
    fused_time = time.perf_counter() - start

    print(f"\nPerformance ({num_iterations} iterations):")
    print(f"  Complex arithmetic: {complex_time:.4f}s")
    print(f"  Fused real/imag:    {fused_time:.4f}s")
    print(f"  Speedup:            {complex_time/fused_time:.2f}x")


def main():
    """Run comprehensive optimization benchmarks."""

    print("=" * 70)
    print(" RPNN Solver Optimization Benchmark")
    print("=" * 70)

    # Enable float64
    jax.config.update("jax_enable_x64", True)

    # Configuration
    duration = float(os.environ.get("CASE9_DURATION", 1.0))
    num_points = int(os.environ.get("CASE9_NUM_POINTS", 101))  # Smaller for faster testing
    num_runs = int(os.environ.get("BENCHMARK_RUNS", 5))

    print(f"\nConfiguration:")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  JAX devices: {jax.devices()}")
    print(f"  Duration: {duration}s")
    print(f"  Time points: {num_points}")
    print(f"  Benchmark runs: {num_runs}")

    # Load case
    print(f"\nLoading IEEE Case 9...")
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    # Build network
    network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_points,
        generator_model="transient",
    )

    # Test fused admittance first
    test_fused_admittance(network, num_iterations=1000)

    # Create simulator variants
    print("\n" + "=" * 60)
    print("Testing Newton Solver Optimizations")
    print("=" * 60)

    variants = create_simulator_variants(network)

    # Setup event
    keep_map = {int(bus): idx for idx, bus in enumerate(keep_buses)}
    target_gen_bus = int(net.gen.bus.iloc[0]) if len(net.gen) else int(net.ext_grid.bus.iloc[0])
    target_bus = keep_map[target_gen_bus]
    event_time = 0.3 * duration

    # Benchmark each variant
    results = {}

    for variant_name, residual in variants.items():
        simulator = Simulator(network=network, residual=residual)
        simulator.add_step_event(
            bus_idx=target_bus,
            comp_idx=0,
            indices=[5],
            deltas=[0.25],
            T_event=event_time,
        )

        results[variant_name] = benchmark_simulation(
            simulator,
            ini_states,
            duration,
            num_points,
            num_runs=num_runs,
            name=f"{variant_name.capitalize()} Configuration"
        )

    # Summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION SUMMARY")
    print("=" * 60)

    baseline_time = results["baseline"]

    print(f"\nBaseline time: {baseline_time:.4f}s")
    print(f"\nSpeedups:")
    for variant_name, variant_time in results.items():
        if variant_name != "baseline":
            speedup = baseline_time / variant_time
            improvement = (1 - variant_time / baseline_time) * 100
            print(f"  {variant_name.capitalize():12s}: {speedup:.2f}x ({improvement:+.1f}%)")

    # Overall improvement
    optimized_time = results["optimized"]
    total_speedup = baseline_time / optimized_time
    total_improvement = (1 - optimized_time / baseline_time) * 100

    print(f"\n{'=' * 60}")
    print(f"TOTAL OPTIMIZATION: {total_speedup:.2f}x speedup ({total_improvement:+.1f}% improvement)")
    print(f"{'=' * 60}")

    # Recommendations
    print(f"\nRecommendations:")
    if total_improvement > 20:
        print("  ✓ Significant performance improvement achieved!")
    elif total_improvement > 10:
        print("  ✓ Moderate performance improvement")
    else:
        print("  ℹ Small improvement - may vary with problem size")

    print(f"\nFor larger systems (>30 buses), expect even better speedups.")
    print(f"Run with more points for production: CASE9_NUM_POINTS=401")


if __name__ == "__main__":
    main()
