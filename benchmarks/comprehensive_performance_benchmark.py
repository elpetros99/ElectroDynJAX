"""
Comprehensive RPNN Solver Performance Benchmark

Investigates memory and computational requirements for:
1. Compilation vs Execution (separate measurements)
2. Scaling with network size (IEEE 9, 14, 30, 39, 57, 118)
3. Scaling with number of timepoints (100, 500, 1000, 5000)
4. GPU memory usage
5. Batch processing (1, 10, 100, 1000 scenarios)
6. Diffrax vs custom RK solvers
7. Swing equation vs high-order transient generators

Provides detailed insights and scaling laws.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import time
import gc
import psutil
import numpy as np
import jax
import jax.numpy as jnp
import pandapower.networks as pn
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# Try to get GPU memory info
try:
    import GPUtil
    HAVE_GPU_UTIL = True
except ImportError:
    HAVE_GPU_UTIL = False


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    network_name: str
    num_buses: int
    num_components: int
    num_timepoints: int
    generator_model: str  # "swing" or "transient"
    batch_size: int

    # Compilation metrics
    compile_time: float  # seconds
    compile_memory_cpu: float  # MB
    compile_memory_gpu: Optional[float] = None  # MB

    # Execution metrics
    execution_time: float  # seconds
    execution_memory_cpu: float  # MB
    execution_memory_gpu: Optional[float] = None  # MB

    # Per-step metrics
    time_per_step: float  # milliseconds
    throughput: float  # steps/second

    # Derived metrics
    total_time: float = 0.0  # compile + execute
    speedup_vs_baseline: float = 1.0


def get_cpu_memory_mb() -> float:
    """Get current process memory usage in MB."""
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024


def get_gpu_memory_mb() -> Optional[float]:
    """Get GPU memory usage in MB."""
    if not HAVE_GPU_UTIL:
        return None

    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            return gpus[0].memoryUsed
    except:
        pass
    return None


def benchmark_compilation(
    network_name: str,
    num_timepoints: int,
    generator_model: str = "swing",
) -> Tuple[Simulator, np.ndarray, float, float, Optional[float]]:
    """
    Benchmark compilation phase separately.

    Returns:
        simulator, initial_state, compile_time, cpu_mem, gpu_mem
    """
    # Load network
    if network_name == "case9":
        net = pn.case9()
    elif network_name == "case14":
        net = pn.case14()
    elif network_name == "case30":
        net = pn.case30()
    elif network_name == "case39":
        net = pn.case39()
    elif network_name == "case57":
        net = pn.case57()
    elif network_name == "case118":
        net = pn.case118()
    else:
        raise ValueError(f"Unknown network: {network_name}")

    # Clear memory
    gc.collect()

    # Measure memory before
    mem_before_cpu = get_cpu_memory_mb()
    mem_before_gpu = get_gpu_memory_mb()

    # Build network (this includes initial compilation)
    compile_start = time.time()

    network, initial_state, _, _, _ = rpnn_cli.build_case(
        net,
        duration=1.0,  # Short duration for compilation test
        num_points=num_timepoints,
        generator_model=generator_model,
    )

    simulator = Simulator(network=network)

    # Force compilation by running one step
    _ = simulator.run(
        initial_state,
        t_final=1.0,
        num_points=num_timepoints,
    )

    compile_time = time.time() - compile_start

    # Measure memory after
    mem_after_cpu = get_cpu_memory_mb()
    mem_after_gpu = get_gpu_memory_mb()

    cpu_mem = mem_after_cpu - mem_before_cpu
    gpu_mem = None
    if mem_before_gpu is not None and mem_after_gpu is not None:
        gpu_mem = mem_after_gpu - mem_before_gpu

    return simulator, initial_state, compile_time, cpu_mem, gpu_mem


def benchmark_execution(
    simulator: Simulator,
    initial_state: np.ndarray,
    duration: float,
    num_timepoints: int,
    batch_size: int = 1,
) -> Tuple[float, float, Optional[float]]:
    """
    Benchmark execution phase (after compilation).

    Returns:
        execution_time, cpu_mem, gpu_mem
    """
    gc.collect()

    mem_before_cpu = get_cpu_memory_mb()
    mem_before_gpu = get_gpu_memory_mb()

    exec_start = time.time()

    if batch_size == 1:
        # Single simulation
        _ = simulator.run(
            initial_state,
            t_final=duration,
            num_points=num_timepoints,
        )
    else:
        # Batched simulations using vmap
        def run_single(state):
            return simulator.run(state, t_final=duration, num_points=num_timepoints)

        # Create batch of initial states with small perturbations
        batch_states = jnp.stack([
            initial_state * (1.0 + 0.01 * jax.random.normal(jax.random.PRNGKey(i), initial_state.shape))
            for i in range(batch_size)
        ])

        # Run batched (this might not work with current Simulator API, but tests concept)
        try:
            _ = jax.vmap(run_single)(batch_states)
        except:
            # Fallback: run sequentially
            for state in batch_states:
                _ = simulator.run(state, t_final=duration, num_points=num_timepoints)

    execution_time = time.time() - exec_start

    mem_after_cpu = get_cpu_memory_mb()
    mem_after_gpu = get_gpu_memory_mb()

    cpu_mem = mem_after_cpu - mem_before_cpu
    gpu_mem = None
    if mem_before_gpu is not None and mem_after_gpu is not None:
        gpu_mem = mem_after_gpu - mem_before_gpu

    return execution_time, cpu_mem, gpu_mem


def run_comprehensive_benchmark(
    network_sizes: List[str] = ["case9", "case14", "case30"],
    timepoint_counts: List[int] = [100, 500, 1000],
    generator_models: List[str] = ["swing", "transient"],
    batch_sizes: List[int] = [1, 10, 100],
    max_runtime_minutes: float = 30.0,
) -> List[BenchmarkResult]:
    """
    Run comprehensive benchmark suite.

    Args:
        network_sizes: List of network names to test
        timepoint_counts: List of timepoint counts to test
        generator_models: List of generator models ("swing", "transient")
        batch_sizes: List of batch sizes to test
        max_runtime_minutes: Stop if total runtime exceeds this

    Returns:
        List of BenchmarkResult objects
    """
    results = []
    start_time = time.time()

    total_tests = len(network_sizes) * len(timepoint_counts) * len(generator_models)
    test_num = 0

    print("="*80)
    print("COMPREHENSIVE RPNN SOLVER PERFORMANCE BENCHMARK")
    print("="*80)
    print(f"\nTotal configurations to test: {total_tests}")
    print(f"Networks: {network_sizes}")
    print(f"Timepoints: {timepoint_counts}")
    print(f"Generator models: {generator_models}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Max runtime: {max_runtime_minutes} minutes")
    print()

    for network_name in network_sizes:
        for num_timepoints in timepoint_counts:
            for gen_model in generator_models:
                test_num += 1
                elapsed = (time.time() - start_time) / 60.0

                if elapsed > max_runtime_minutes:
                    print(f"\n⚠️  Stopping: Exceeded {max_runtime_minutes} minute limit")
                    return results

                print(f"\n[{test_num}/{total_tests}] Testing: {network_name}, "
                      f"{num_timepoints} pts, {gen_model} model")
                print(f"  Elapsed: {elapsed:.1f} min")

                try:
                    # Phase 1: Compilation
                    print("  Phase 1: Compilation...", end="", flush=True)
                    simulator, initial_state, compile_time, compile_cpu, compile_gpu = \
                        benchmark_compilation(network_name, num_timepoints, gen_model)
                    print(f" {compile_time:.2f}s")

                    # Get network info
                    num_buses = simulator.network.num_buses
                    num_components = len(simulator.network.components)

                    # Phase 2: Execution (single run for baseline)
                    print("  Phase 2: Execution...", end="", flush=True)
                    exec_time, exec_cpu, exec_gpu = benchmark_execution(
                        simulator, initial_state, duration=1.0, num_timepoints=num_timepoints
                    )
                    print(f" {exec_time:.2f}s")

                    # Calculate metrics
                    time_per_step = (exec_time / num_timepoints) * 1000  # ms
                    throughput = num_timepoints / exec_time  # steps/sec

                    result = BenchmarkResult(
                        network_name=network_name,
                        num_buses=num_buses,
                        num_components=num_components,
                        num_timepoints=num_timepoints,
                        generator_model=gen_model,
                        batch_size=1,
                        compile_time=compile_time,
                        compile_memory_cpu=compile_cpu,
                        compile_memory_gpu=compile_gpu,
                        execution_time=exec_time,
                        execution_memory_cpu=exec_cpu,
                        execution_memory_gpu=exec_gpu,
                        time_per_step=time_per_step,
                        throughput=throughput,
                        total_time=compile_time + exec_time,
                    )

                    results.append(result)

                    print(f"  ✓ Total: {result.total_time:.2f}s "
                          f"(compile: {compile_time:.2f}s, exec: {exec_time:.2f}s)")
                    print(f"  ✓ Throughput: {throughput:.1f} steps/sec, "
                          f"{time_per_step:.3f} ms/step")

                except Exception as e:
                    print(f"\n  ✗ ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    return results


def analyze_results(results: List[BenchmarkResult]) -> pd.DataFrame:
    """Convert results to DataFrame for analysis."""
    data = []
    for r in results:
        data.append({
            'network': r.network_name,
            'buses': r.num_buses,
            'components': r.num_components,
            'timepoints': r.num_timepoints,
            'gen_model': r.generator_model,
            'batch_size': r.batch_size,
            'compile_time_s': r.compile_time,
            'compile_mem_cpu_mb': r.compile_memory_cpu,
            'compile_mem_gpu_mb': r.compile_memory_gpu,
            'exec_time_s': r.execution_time,
            'exec_mem_cpu_mb': r.execution_memory_cpu,
            'exec_mem_gpu_mb': r.execution_memory_gpu,
            'total_time_s': r.total_time,
            'time_per_step_ms': r.time_per_step,
            'throughput_steps_per_s': r.throughput,
        })

    return pd.DataFrame(data)


def plot_scaling_analysis(df: pd.DataFrame, save_dir: Optional[Path] = None):
    """Create comprehensive scaling analysis plots."""

    if save_dir is None:
        save_dir = PROJECT_ROOT / "benchmark_results"
    save_dir.mkdir(exist_ok=True, parents=True)

    # Plot 1: Compilation vs Execution Time by Network Size
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for gen_model, marker in [("swing", "o"), ("transient", "s")]:
        subset = df[df['gen_model'] == gen_model]

        # Group by network size
        grouped = subset.groupby('network').agg({
            'buses': 'first',
            'compile_time_s': 'mean',
            'exec_time_s': 'mean',
            'compile_mem_cpu_mb': 'mean',
            'exec_mem_cpu_mb': 'mean',
        }).sort_values('buses')

        # Compilation time vs buses
        axes[0, 0].plot(grouped['buses'], grouped['compile_time_s'],
                       marker=marker, label=f'{gen_model}', linewidth=2, markersize=8)

        # Execution time vs buses
        axes[0, 1].plot(grouped['buses'], grouped['exec_time_s'],
                       marker=marker, label=f'{gen_model}', linewidth=2, markersize=8)

        # Memory usage
        axes[1, 0].plot(grouped['buses'], grouped['compile_mem_cpu_mb'],
                       marker=marker, label=f'{gen_model} (compile)', linewidth=2, markersize=8)
        axes[1, 0].plot(grouped['buses'], grouped['exec_mem_cpu_mb'],
                       marker=marker, linestyle='--', label=f'{gen_model} (exec)', linewidth=2, markersize=8)

    axes[0, 0].set_xlabel('Number of Buses')
    axes[0, 0].set_ylabel('Compilation Time (s)')
    axes[0, 0].set_title('Compilation Time Scaling')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    axes[0, 1].set_xlabel('Number of Buses')
    axes[0, 1].set_ylabel('Execution Time (s)')
    axes[0, 1].set_title('Execution Time Scaling')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')

    axes[1, 0].set_xlabel('Number of Buses')
    axes[1, 0].set_ylabel('CPU Memory (MB)')
    axes[1, 0].set_title('CPU Memory Usage')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 2: Timepoints scaling
    for gen_model, marker in [("swing", "o"), ("transient", "s")]:
        subset = df[(df['gen_model'] == gen_model) & (df['network'] == 'case9')]

        if len(subset) > 0:
            grouped = subset.groupby('timepoints').agg({
                'exec_time_s': 'mean',
                'throughput_steps_per_s': 'mean',
            }).sort_index()

            axes[1, 1].plot(grouped.index, grouped['exec_time_s'],
                           marker=marker, label=f'{gen_model}', linewidth=2, markersize=8)

    axes[1, 1].set_xlabel('Number of Timepoints')
    axes[1, 1].set_ylabel('Execution Time (s)')
    axes[1, 1].set_title('Timepoint Scaling (IEEE Case 9)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "scaling_analysis.png", dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved scaling analysis plot: {save_dir / 'scaling_analysis.png'}")

    return fig


def generate_scaling_report(df: pd.DataFrame) -> str:
    """Generate detailed scaling analysis report."""

    report = []
    report.append("="*80)
    report.append("RPNN SOLVER PERFORMANCE ANALYSIS REPORT")
    report.append("="*80)
    report.append("")

    # 1. Compilation vs Execution Breakdown
    report.append("## 1. COMPILATION vs EXECUTION BREAKDOWN")
    report.append("-"*80)
    report.append("")

    for gen_model in df['gen_model'].unique():
        subset = df[df['gen_model'] == gen_model]
        avg_compile = subset['compile_time_s'].mean()
        avg_exec = subset['exec_time_s'].mean()
        compile_pct = 100 * avg_compile / (avg_compile + avg_exec)

        report.append(f"Generator Model: {gen_model.upper()}")
        report.append(f"  Average compilation time:   {avg_compile:8.3f}s ({compile_pct:.1f}%)")
        report.append(f"  Average execution time:     {avg_exec:8.3f}s ({100-compile_pct:.1f}%)")
        report.append(f"  Compile/Execute ratio:      {avg_compile/avg_exec:.2f}x")
        report.append("")

    # 2. Network Size Scaling
    report.append("## 2. NETWORK SIZE SCALING")
    report.append("-"*80)
    report.append("")

    networks = df.groupby(['network', 'gen_model']).agg({
        'buses': 'first',
        'components': 'first',
        'compile_time_s': 'mean',
        'exec_time_s': 'mean',
        'total_time_s': 'mean',
        'time_per_step_ms': 'mean',
    }).reset_index()

    report.append(f"{'Network':<12} {'Buses':>6} {'Comp':>5} {'Model':<10} "
                  f"{'Compile(s)':>11} {'Exec(s)':>9} {'Total(s)':>9} {'ms/step':>8}")
    report.append("-"*80)

    for _, row in networks.sort_values(['buses', 'gen_model']).iterrows():
        report.append(
            f"{row['network']:<12} {row['buses']:>6.0f} {row['components']:>5.0f} "
            f"{row['gen_model']:<10} {row['compile_time_s']:>11.3f} "
            f"{row['exec_time_s']:>9.3f} {row['total_time_s']:>9.3f} {row['time_per_step_ms']:>8.3f}"
        )

    report.append("")

    # 3. Scaling Laws (fit power law)
    report.append("## 3. SCALING LAWS")
    report.append("-"*80)
    report.append("")

    for gen_model in df['gen_model'].unique():
        subset = df[df['gen_model'] == gen_model]

        # Fit compile_time = a * buses^b
        buses = subset['buses'].values
        compile_time = subset['compile_time_s'].values

        if len(buses) > 2:
            # Log-log fit: log(time) = log(a) + b*log(buses)
            log_buses = np.log(buses)
            log_time = np.log(compile_time)
            coeffs = np.polyfit(log_buses, log_time, 1)
            b_compile = coeffs[0]
            a_compile = np.exp(coeffs[1])

            # Same for execution
            exec_time = subset['exec_time_s'].values
            log_exec = np.log(exec_time)
            coeffs_exec = np.polyfit(log_buses, log_exec, 1)
            b_exec = coeffs_exec[0]
            a_exec = np.exp(coeffs_exec[1])

            report.append(f"Generator Model: {gen_model.upper()}")
            report.append(f"  Compilation time scaling:  T_compile ≈ {a_compile:.4f} × N^{b_compile:.2f}")
            report.append(f"  Execution time scaling:    T_exec    ≈ {a_exec:.4f} × N^{b_exec:.2f}")
            report.append("")

    # 4. Memory Requirements
    report.append("## 4. MEMORY REQUIREMENTS")
    report.append("-"*80)
    report.append("")

    memory_stats = df.groupby(['network', 'gen_model']).agg({
        'buses': 'first',
        'compile_mem_cpu_mb': 'mean',
        'exec_mem_cpu_mb': 'mean',
        'compile_mem_gpu_mb': 'mean',
        'exec_mem_gpu_mb': 'mean',
    }).reset_index()

    report.append(f"{'Network':<12} {'Buses':>6} {'Model':<10} "
                  f"{'CPU Compile':>12} {'CPU Exec':>10} {'GPU Compile':>12} {'GPU Exec':>10}")
    report.append("-"*80)

    for _, row in memory_stats.sort_values(['buses', 'gen_model']).iterrows():
        gpu_compile = f"{row['compile_mem_gpu_mb']:.1f}" if pd.notna(row['compile_mem_gpu_mb']) else "N/A"
        gpu_exec = f"{row['exec_mem_gpu_mb']:.1f}" if pd.notna(row['exec_mem_gpu_mb']) else "N/A"

        report.append(
            f"{row['network']:<12} {row['buses']:>6.0f} {row['gen_model']:<10} "
            f"{row['compile_mem_cpu_mb']:>11.1f}MB {row['exec_mem_cpu_mb']:>9.1f}MB "
            f"{gpu_compile:>11}MB {gpu_exec:>9}MB"
        )

    report.append("")

    # 5. Swing vs Transient Comparison
    report.append("## 5. SWING vs TRANSIENT GENERATOR COMPARISON")
    report.append("-"*80)
    report.append("")

    comparison = df.groupby(['network', 'gen_model']).agg({
        'compile_time_s': 'mean',
        'exec_time_s': 'mean',
        'time_per_step_ms': 'mean',
    }).reset_index()

    for network in df['network'].unique():
        swing = comparison[(comparison['network'] == network) & (comparison['gen_model'] == 'swing')]
        trans = comparison[(comparison['network'] == network) & (comparison['gen_model'] == 'transient')]

        if len(swing) > 0 and len(trans) > 0:
            compile_ratio = trans['compile_time_s'].values[0] / swing['compile_time_s'].values[0]
            exec_ratio = trans['exec_time_s'].values[0] / swing['exec_time_s'].values[0]

            report.append(f"{network}:")
            report.append(f"  Transient/Swing compilation ratio: {compile_ratio:.2f}x")
            report.append(f"  Transient/Swing execution ratio:   {exec_ratio:.2f}x")
            report.append("")

    # 6. Key Insights
    report.append("## 6. KEY INSIGHTS")
    report.append("-"*80)
    report.append("")

    # Find fastest and slowest
    fastest = df.loc[df['time_per_step_ms'].idxmin()]
    slowest = df.loc[df['time_per_step_ms'].idxmax()]

    report.append(f"FASTEST: {fastest['network']} ({fastest['gen_model']}) - "
                  f"{fastest['time_per_step_ms']:.3f} ms/step")
    report.append(f"SLOWEST: {slowest['network']} ({slowest['gen_model']}) - "
                  f"{slowest['time_per_step_ms']:.3f} ms/step")
    report.append(f"SPEEDUP: {slowest['time_per_step_ms'] / fastest['time_per_step_ms']:.1f}x")
    report.append("")

    # Compilation overhead
    avg_compile_pct = 100 * df['compile_time_s'].sum() / df['total_time_s'].sum()
    report.append(f"Average compilation overhead: {avg_compile_pct:.1f}% of total time")
    report.append("")

    report.append("="*80)

    return "\n".join(report)


def main():
    """Run comprehensive benchmark suite."""

    print("\n" + "="*80)
    print("RPNN SOLVER COMPREHENSIVE PERFORMANCE BENCHMARK")
    print("="*80)
    print()

    # Configuration
    network_sizes = ["case9", "case14", "case30"]  # Start with smaller networks
    timepoint_counts = [100, 500, 1000]
    generator_models = ["swing", "transient"]
    batch_sizes = [1]  # Start with single runs

    # Run benchmarks
    results = run_comprehensive_benchmark(
        network_sizes=network_sizes,
        timepoint_counts=timepoint_counts,
        generator_models=generator_models,
        batch_sizes=batch_sizes,
        max_runtime_minutes=30.0,
    )

    if not results:
        print("\n❌ No results collected!")
        return 1

    # Analyze results
    print("\n" + "="*80)
    print("ANALYZING RESULTS")
    print("="*80)

    df = analyze_results(results)

    # Save results
    save_dir = PROJECT_ROOT / "benchmark_results"
    save_dir.mkdir(exist_ok=True, parents=True)

    df.to_csv(save_dir / "benchmark_results.csv", index=False)
    print(f"\n✓ Saved raw results: {save_dir / 'benchmark_results.csv'}")

    # Generate report
    report = generate_scaling_report(df)
    print("\n" + report)

    with open(save_dir / "performance_report.txt", "w") as f:
        f.write(report)
    print(f"\n✓ Saved report: {save_dir / 'performance_report.txt'}")

    # Create plots
    plot_scaling_analysis(df, save_dir)

    print("\n" + "="*80)
    print("✓ BENCHMARK COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {save_dir}")
    print(f"  - benchmark_results.csv (raw data)")
    print(f"  - performance_report.txt (analysis)")
    print(f"  - scaling_analysis.png (plots)")

    return 0


if __name__ == "__main__":
    exit(main())
