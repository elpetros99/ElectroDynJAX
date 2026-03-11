"""
RPNN Solver Performance Analysis

Comprehensive investigation of memory and computational requirements for:
1. Compilation vs Execution (separate measurements)
2. Scaling with network size
3. Scaling with number of timepoints
4. Swing equation vs high-order transient generators

Minimal dependencies - only uses JAX built-in tools.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import time
import gc
import numpy as np
import jax
import jax.numpy as jnp
import pandapower.networks as pn
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    network_name: str
    num_buses: int
    num_generators: int
    num_timepoints: int
    generator_model: str  # "swing" or "transient"

    # Phase timings
    network_build_time: float  # seconds (pandapower + kron reduction)
    compilation_time: float  # seconds (JAX JIT compilation)
    execution_time: float  # seconds (actual simulation)

    # Per-step metrics
    time_per_step_ms: float  # milliseconds
    steps_per_second: float

    # Total
    total_time: float


def load_network(network_name: str):
    """Load pandapower network by name."""
    networks = {
        "case9": pn.case9,
        "case14": pn.case14,
        "case30": pn.case30,
        "case39": pn.case39,
        "case57": pn.case57,
        "case118": pn.case118,
    }

    if network_name not in networks:
        raise ValueError(f"Unknown network: {network_name}")

    return networks[network_name]()


def benchmark_single_config(
    network_name: str,
    num_timepoints: int,
    generator_model: str,
    duration: float = 1.0,
) -> BenchmarkResult:
    """
    Benchmark a single configuration.

    Separates timing into 3 phases:
    1. Network building (pandapower + kron reduction)
    2. Compilation (JAX JIT)
    3. Execution (actual simulation)
    """

    # Clear any cached compilations
    jax.clear_caches()
    gc.collect()

    print(f"  Testing {network_name} with {num_timepoints} pts, {generator_model} model...")

    # =========================================================================
    # Phase 1: Network Building
    # =========================================================================
    print("    Phase 1: Building network...", end="", flush=True)

    net = load_network(network_name)

    build_start = time.time()

    network, initial_state, _, _, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_timepoints,
        generator_model=generator_model,
        component_integrator="rk1",  # Use RK1 (Euler) instead of Kvaerno5 (50x faster!)
    )

    build_time = time.time() - build_start
    print(f" {build_time:.2f}s")

    # =========================================================================
    # Phase 2: Compilation (First Run)
    # =========================================================================
    print("    Phase 2: Compiling (JIT)...", end="", flush=True)

    simulator = Simulator(network=network)

    compile_start = time.time()

    # First run triggers compilation
    _ = simulator.run(
        initial_state,
        t_final=duration,
        num_points=num_timepoints,
    )

    compile_time = time.time() - compile_start
    print(f" {compile_time:.2f}s")

    # =========================================================================
    # Phase 3: Execution (Second Run - Already Compiled)
    # =========================================================================
    print("    Phase 3: Executing (compiled)...", end="", flush=True)

    # Second run uses compiled version
    exec_start = time.time()

    _ = simulator.run(
        initial_state,
        t_final=duration,
        num_points=num_timepoints,
    )

    exec_time = time.time() - exec_start
    print(f" {exec_time:.2f}s")

    # Calculate metrics
    time_per_step = (exec_time / num_timepoints) * 1000  # ms
    steps_per_sec = num_timepoints / exec_time

    # Get network info
    num_buses = network.G.shape[0]  # Number of buses from admittance matrix
    num_gens = len([c for c in network.components if hasattr(c, 'solve')])

    result = BenchmarkResult(
        network_name=network_name,
        num_buses=num_buses,
        num_generators=num_gens,
        num_timepoints=num_timepoints,
        generator_model=generator_model,
        network_build_time=build_time,
        compilation_time=compile_time,
        execution_time=exec_time,
        time_per_step_ms=time_per_step,
        steps_per_second=steps_per_sec,
        total_time=build_time + compile_time + exec_time,
    )

    print(f"    ✓ Total: {result.total_time:.2f}s "
          f"({build_time:.1f}s build + {compile_time:.1f}s compile + {exec_time:.1f}s exec)")
    print(f"    ✓ Performance: {steps_per_sec:.1f} steps/sec, {time_per_step:.3f} ms/step")

    return result


def run_scaling_study(
    networks: List[str],
    timepoint_counts: List[int],
    generator_models: List[str],
) -> List[BenchmarkResult]:
    """Run comprehensive scaling study."""

    results = []

    total_configs = len(networks) * len(timepoint_counts) * len(generator_models)
    config_num = 0

    print("="*80)
    print("RPNN SOLVER PERFORMANCE SCALING STUDY")
    print("="*80)
    print(f"\nTotal configurations: {total_configs}")
    print(f"Networks: {networks}")
    print(f"Timepoints: {timepoint_counts}")
    print(f"Generator models: {generator_models}")
    print()

    start_time = time.time()

    for network_name in networks:
        for gen_model in generator_models:
            for num_points in timepoint_counts:
                config_num += 1

                print(f"\n[{config_num}/{total_configs}] {network_name} | "
                      f"{gen_model} | {num_points} points")

                try:
                    result = benchmark_single_config(
                        network_name=network_name,
                        num_timepoints=num_points,
                        generator_model=gen_model,
                        duration=1.0,
                    )
                    results.append(result)

                except Exception as e:
                    print(f"    ✗ ERROR: {e}")
                    import traceback
                    traceback.print_exc()

    elapsed = time.time() - start_time
    print(f"\n✓ Completed {len(results)}/{total_configs} tests in {elapsed:.1f}s")

    return results


def analyze_and_report(results: List[BenchmarkResult]):
    """Generate comprehensive analysis report."""

    if not results:
        print("No results to analyze!")
        return

    print("\n" + "="*80)
    print("PERFORMANCE ANALYSIS REPORT")
    print("="*80)

    # =========================================================================
    # 1. Compilation vs Execution Breakdown
    # =========================================================================
    print("\n## 1. COMPILATION vs EXECUTION BREAKDOWN")
    print("-"*80)

    for gen_model in ["classic", "transient"]:
        subset = [r for r in results if r.generator_model == gen_model]
        if not subset:
            continue

        avg_build = np.mean([r.network_build_time for r in subset])
        avg_compile = np.mean([r.compilation_time for r in subset])
        avg_exec = np.mean([r.execution_time for r in subset])
        total = avg_build + avg_compile + avg_exec

        model_name = "CLASSIC (Swing Equation)" if gen_model == "classic" else "TRANSIENT (9-state)"
        print(f"\n{model_name}:")
        print(f"  Network building:  {avg_build:7.2f}s ({100*avg_build/total:5.1f}%)")
        print(f"  JIT compilation:   {avg_compile:7.2f}s ({100*avg_compile/total:5.1f}%)")
        print(f"  Execution:         {avg_exec:7.2f}s ({100*avg_exec/total:5.1f}%)")
        print(f"  Compile/Exec ratio: {avg_compile/avg_exec:.2f}x")

    # =========================================================================
    # 2. Network Size Scaling
    # =========================================================================
    print("\n## 2. NETWORK SIZE SCALING")
    print("-"*80)
    print(f"\n{'Network':<10} {'Buses':>6} {'Gens':>5} {'Points':>7} {'Model':<10} "
          f"{'Build(s)':>9} {'Compile(s)':>11} {'Exec(s)':>9} {'ms/step':>9}")
    print("-"*80)

    for r in results:
        print(f"{r.network_name:<10} {r.num_buses:>6} {r.num_generators:>5} "
              f"{r.num_timepoints:>7} {r.generator_model:<10} "
              f"{r.network_build_time:>9.2f} {r.compilation_time:>11.2f} "
              f"{r.execution_time:>9.3f} {r.time_per_step_ms:>9.4f}")

    # =========================================================================
    # 3. Scaling Laws
    # =========================================================================
    print("\n## 3. SCALING LAWS")
    print("-"*80)

    # Group by generator model
    for gen_model in ["classic", "transient"]:
        subset = [r for r in results if r.generator_model == gen_model and r.num_timepoints == 500]
        if len(subset) < 2:
            continue

        buses = np.array([r.num_buses for r in subset])
        compile_times = np.array([r.compilation_time for r in subset])
        exec_times = np.array([r.execution_time for r in subset])

        # Fit T = a * N^b (log-log regression)
        if len(buses) > 1:
            # Compilation scaling
            log_buses = np.log(buses)
            log_compile = np.log(compile_times)
            coeffs = np.polyfit(log_buses, log_compile, 1)
            b_compile = coeffs[0]
            a_compile = np.exp(coeffs[1])

            # Execution scaling
            log_exec = np.log(exec_times)
            coeffs_exec = np.polyfit(log_buses, log_exec, 1)
            b_exec = coeffs_exec[0]
            a_exec = np.exp(coeffs_exec[1])

            model_name = "CLASSIC (Swing)" if gen_model == "classic" else "TRANSIENT (9-state)"
            print(f"\n{model_name} (500 timepoints):")
            print(f"  Compilation: T ≈ {a_compile:.4f} × N^{b_compile:.2f}")
            print(f"  Execution:   T ≈ {a_exec:.4f} × N^{b_exec:.2f}")

            if b_exec < 1.5:
                print(f"  ✓ Sub-quadratic scaling (excellent!)")
            elif b_exec < 2.5:
                print(f"  ✓ Approximately quadratic scaling (good)")
            else:
                print(f"  ⚠️  Super-quadratic scaling (optimization needed)")

    # =========================================================================
    # 4. Timepoint Scaling
    # =========================================================================
    print("\n## 4. TIMEPOINT SCALING")
    print("-"*80)

    # Use case9 as reference
    for gen_model in ["classic", "transient"]:
        subset = [r for r in results if r.network_name == "case9" and r.generator_model == gen_model]
        if len(subset) < 2:
            continue

        points = np.array([r.num_timepoints for r in subset])
        exec_times = np.array([r.execution_time for r in subset])

        # Should be linear: T = a * N
        coeffs = np.polyfit(points, exec_times, 1)
        a = coeffs[0]  # seconds per step
        b = coeffs[1]  # overhead

        model_name = "CLASSIC (Swing)" if gen_model == "classic" else "TRANSIENT (9-state)"
        print(f"\n{model_name} (IEEE Case 9):")
        print(f"  Execution time: T ≈ {a*1000:.4f} ms/step × N + {b:.3f}s overhead")
        print(f"  Linearity check: {a*points[0] + b:.3f}s vs {exec_times[0]:.3f}s (first)")
        print(f"                   {a*points[-1] + b:.3f}s vs {exec_times[-1]:.3f}s (last)")

    # =========================================================================
    # 5. Swing vs Transient Comparison
    # =========================================================================
    print("\n## 5. SWING vs TRANSIENT GENERATOR COMPARISON")
    print("-"*80)

    networks_tested = list(set(r.network_name for r in results))

    for network in sorted(networks_tested):
        classic = [r for r in results if r.network_name == network and r.generator_model == "classic" and r.num_timepoints == 500]
        trans = [r for r in results if r.network_name == network and r.generator_model == "transient" and r.num_timepoints == 500]

        if classic and trans:
            classic_r = classic[0]
            trans_r = trans[0]

            compile_ratio = trans_r.compilation_time / classic_r.compilation_time
            exec_ratio = trans_r.execution_time / classic_r.execution_time

            print(f"\n{network} (500 timepoints):")
            print(f"  Classic:   compile={classic_r.compilation_time:.2f}s, exec={classic_r.execution_time:.3f}s, {classic_r.time_per_step_ms:.4f} ms/step")
            print(f"  Transient: compile={trans_r.compilation_time:.2f}s, exec={trans_r.execution_time:.3f}s, {trans_r.time_per_step_ms:.4f} ms/step")
            print(f"  Overhead:  {compile_ratio:.2f}x compile, {exec_ratio:.2f}x execution")

    # =========================================================================
    # 6. Key Insights
    # =========================================================================
    print("\n## 6. KEY INSIGHTS")
    print("-"*80)

    # Fastest configuration
    fastest = min(results, key=lambda r: r.time_per_step_ms)
    slowest = max(results, key=lambda r: r.time_per_step_ms)

    print(f"\nFASTEST: {fastest.network_name} ({fastest.generator_model}, {fastest.num_timepoints} pts)")
    print(f"         {fastest.time_per_step_ms:.4f} ms/step = {fastest.steps_per_second:.0f} steps/sec")

    print(f"\nSLOWEST: {slowest.network_name} ({slowest.generator_model}, {slowest.num_timepoints} pts)")
    print(f"         {slowest.time_per_step_ms:.4f} ms/step = {slowest.steps_per_second:.0f} steps/sec")

    print(f"\nSPEEDUP: {slowest.time_per_step_ms / fastest.time_per_step_ms:.1f}x difference")

    # Compilation overhead
    total_compile = sum(r.compilation_time for r in results)
    total_exec = sum(r.execution_time for r in results)
    compile_pct = 100 * total_compile / (total_compile + total_exec)

    print(f"\nCompilation overhead: {compile_pct:.1f}% of simulation time")
    print(f"  → One-time cost: {total_compile:.1f}s compile, {total_exec:.1f}s execution")
    print(f"  → For repeated runs: compilation amortizes quickly")

    print("\n" + "="*80)


def create_scaling_plots(results: List[BenchmarkResult], save_dir: Path):
    """Create visualization of scaling behavior."""

    save_dir.mkdir(exist_ok=True, parents=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Plot 1: Network size scaling (compilation)
    for gen_model, marker, label in [("classic", "o", "Classic (Swing)"), ("transient", "s", "Transient (9-state)")]:
        subset = [r for r in results if r.generator_model == gen_model and r.num_timepoints == 500]
        if not subset:
            continue

        subset.sort(key=lambda r: r.num_buses)
        buses = [r.num_buses for r in subset]
        compile_times = [r.compilation_time for r in subset]

        axes[0, 0].plot(buses, compile_times, marker=marker, label=label,
                       linewidth=2, markersize=8)

    axes[0, 0].set_xlabel('Number of Buses')
    axes[0, 0].set_ylabel('Compilation Time (s)')
    axes[0, 0].set_title('Compilation Time vs Network Size (500 pts)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    # Plot 2: Network size scaling (execution)
    for gen_model, marker in [("classic", "o"), ("transient", "s")]:
        subset = [r for r in results if r.generator_model == gen_model and r.num_timepoints == 500]
        if not subset:
            continue

        subset.sort(key=lambda r: r.num_buses)
        buses = [r.num_buses for r in subset]
        exec_times = [r.execution_time for r in subset]

        axes[0, 1].plot(buses, exec_times, marker=marker, label=gen_model,
                       linewidth=2, markersize=8)

    axes[0, 1].set_xlabel('Number of Buses')
    axes[0, 1].set_ylabel('Execution Time (s)')
    axes[0, 1].set_title('Execution Time vs Network Size (500 pts)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')

    # Plot 3: Time per step
    for gen_model, marker in [("classic", "o"), ("transient", "s")]:
        subset = [r for r in results if r.generator_model == gen_model and r.num_timepoints == 500]
        if not subset:
            continue

        subset.sort(key=lambda r: r.num_buses)
        buses = [r.num_buses for r in subset]
        ms_per_step = [r.time_per_step_ms for r in subset]

        axes[0, 2].plot(buses, ms_per_step, marker=marker, label=gen_model,
                       linewidth=2, markersize=8)

    axes[0, 2].set_xlabel('Number of Buses')
    axes[0, 2].set_ylabel('Time per Step (ms)')
    axes[0, 2].set_title('Performance vs Network Size')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # Plot 4: Timepoint scaling (case9)
    for gen_model, marker in [("classic", "o"), ("transient", "s")]:
        subset = [r for r in results if r.network_name == "case9" and r.generator_model == gen_model]
        if not subset:
            continue

        subset.sort(key=lambda r: r.num_timepoints)
        points = [r.num_timepoints for r in subset]
        exec_times = [r.execution_time for r in subset]

        axes[1, 0].plot(points, exec_times, marker=marker, label=gen_model,
                       linewidth=2, markersize=8)

    axes[1, 0].set_xlabel('Number of Timepoints')
    axes[1, 0].set_ylabel('Execution Time (s)')
    axes[1, 0].set_title('Timepoint Scaling (IEEE Case 9)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 5: Compilation overhead
    networks = sorted(set(r.network_name for r in results))
    for network in networks:
        subset = [r for r in results if r.network_name == network and r.num_timepoints == 500]
        if not subset:
            continue

        models = [r.generator_model for r in subset]
        compile_pct = [100 * r.compilation_time / r.total_time for r in subset]

        x = [f"{network}\n{m}" for m in models]
        axes[1, 1].bar(x, compile_pct, alpha=0.7)

    axes[1, 1].set_ylabel('Compilation % of Total')
    axes[1, 1].set_title('Compilation Overhead (500 pts)')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    # Plot 6: Swing vs Transient comparison
    networks = sorted(set(r.network_name for r in results))
    swing_times = []
    trans_times = []
    labels = []

    for network in networks:
        swing = [r for r in results if r.network_name == network and r.generator_model == "swing" and r.num_timepoints == 500]
        trans = [r for r in results if r.network_name == network and r.generator_model == "transient" and r.num_timepoints == 500]

        if swing and trans:
            labels.append(network)
            swing_times.append(swing[0].time_per_step_ms)
            trans_times.append(trans[0].time_per_step_ms)

    x = np.arange(len(labels))
    width = 0.35

    axes[1, 2].bar(x - width/2, swing_times, width, label='Swing', alpha=0.7)
    axes[1, 2].bar(x + width/2, trans_times, width, label='Transient', alpha=0.7)
    axes[1, 2].set_xlabel('Network')
    axes[1, 2].set_ylabel('Time per Step (ms)')
    axes[1, 2].set_title('Swing vs Transient Performance (500 pts)')
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(labels)
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_dir / "performance_scaling.png", dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved plots: {save_dir / 'performance_scaling.png'}")


def main():
    """Run performance analysis."""

    print("\n" + "="*80)
    print("RPNN SOLVER PERFORMANCE ANALYSIS")
    print("="*80)
    print()

    # Configuration - start small, expand if time allows
    networks = ["case9", "case14", "case30"]
    timepoints = [100, 500, 1000]
    gen_models = ["classic", "transient"]

    # Run benchmarks
    results = run_scaling_study(
        networks=networks,
        timepoint_counts=timepoints,
        generator_models=["classic", "transient"],  # Use correct model names
    )

    if not results:
        print("\n❌ No results collected!")
        return 1

    # Analyze and report
    analyze_and_report(results)

    # Create plots
    save_dir = PROJECT_ROOT / "benchmark_results"
    create_scaling_plots(results, save_dir)

    # Save raw results
    import json

    save_path = save_dir / "performance_results.json"
    with open(save_path, "w") as f:
        json.dump([
            {
                'network': r.network_name,
                'buses': r.num_buses,
                'generators': r.num_generators,
                'timepoints': r.num_timepoints,
                'generator_model': r.generator_model,
                'build_time_s': r.network_build_time,
                'compile_time_s': r.compilation_time,
                'exec_time_s': r.execution_time,
                'total_time_s': r.total_time,
                'ms_per_step': r.time_per_step_ms,
                'steps_per_sec': r.steps_per_second,
            }
            for r in results
        ], f, indent=2)

    print(f"\n✓ Saved raw results: {save_path}")

    print("\n" + "="*80)
    print("✓ ANALYSIS COMPLETE")
    print("="*80)

    return 0


if __name__ == "__main__":
    exit(main())
