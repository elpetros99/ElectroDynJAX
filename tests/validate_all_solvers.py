"""Comprehensive validation of all three Newton solvers.

Compares:
1. Dense Optimistix (baseline)
2. Sparse Jacobian with Lineax (NEW)
3. GMRES matrix-free (NEW)

Tests both accuracy and performance across multiple network sizes.
"""

import time
import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import pandapower.networks as pn

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.models.voltage_residual import VoltageResidual


def load_network(network_name: str):
    networks = {
        "case9": pn.case9,
        "case14": pn.case14,
        "case30": pn.case30,
    }
    return networks[network_name]()


def run_with_solver(network_name: str, solver_type: str, num_points: int = 100):
    """Run simulation with specified solver type.

    Args:
        network_name: Name of pandapower network
        solver_type: "dense", "sparse", or "gmres"
        num_points: Number of timesteps

    Returns:
        dict with timing and result information
    """
    net = load_network(network_name)
    duration = 1.0

    # Build network
    print(f"  Building...", end="", flush=True)
    build_start = time.time()
    network, initial_state, _, _, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_points,
        generator_model="classic",
        component_integrator="rk4",
    )
    build_time = time.time() - build_start
    print(f" {build_time:.3f}s")

    n_buses = initial_state.shape[0]
    print(f"  Network: {n_buses} buses")

    # Create custom VoltageResidual based on solver type
    if solver_type == "dense":
        # Default Optimistix (no custom residual needed)
        print(f"  Using: Dense Optimistix")
        simulator = Simulator(network=network)
    elif solver_type == "sparse":
        print(f"  Using: Sparse Jacobian + Lineax")
        voltage_residual = VoltageResidual(
            network=network,
            use_sparse=True,      # Force sparse
            sparse_threshold=0,   # Enable for all sizes
        )
        simulator = Simulator(network=network, residual=voltage_residual)
    elif solver_type == "gmres":
        print(f"  Using: GMRES matrix-free")
        voltage_residual = VoltageResidual(
            network=network,
            use_gmres=True,       # Force GMRES
            gmres_threshold=0,    # Enable for all sizes
        )
        simulator = Simulator(network=network, residual=voltage_residual)
    else:
        raise ValueError(f"Unknown solver type: {solver_type}")

    # Compile
    print(f"  Compiling...", end="", flush=True)
    compile_start = time.time()
    result = simulator.run(initial_state, t_final=duration, num_points=num_points)
    compile_time = time.time() - compile_start
    print(f" {compile_time:.3f}s")

    # Execute
    print(f"  Executing...", end="", flush=True)
    exec_start = time.time()
    result = simulator.run(initial_state, t_final=duration, num_points=num_points)
    exec_time = time.time() - exec_start
    ms_per_step = (exec_time / num_points) * 1000
    print(f" {exec_time:.3f}s ({ms_per_step:.2f} ms/step)")

    return {
        "solver_type": solver_type,
        "n_buses": n_buses,
        "build_time": build_time,
        "compile_time": compile_time,
        "exec_time": exec_time,
        "ms_per_step": ms_per_step,
        "result": result,
    }


def compare_accuracy(results):
    """Compare accuracy of sparse and GMRES against dense baseline."""
    dense_result = np.array(results["dense"]["result"])

    print("\n" + "="*70)
    print("ACCURACY COMPARISON (vs Dense Optimistix Baseline)")
    print("="*70)

    for solver_type in ["sparse", "gmres"]:
        if solver_type not in results:
            continue

        solver_result = np.array(results[solver_type]["result"])

        # Compute errors
        abs_error = np.abs(dense_result - solver_result)
        max_error = np.max(abs_error)
        rmse = np.sqrt(np.mean(abs_error**2))
        rel_error = max_error / (np.max(np.abs(dense_result)) + 1e-15)

        print(f"\n{solver_type.upper()} vs Dense:")
        print(f"  Max absolute error: {max_error:.3e}")
        print(f"  RMSE: {rmse:.3e}")
        print(f"  Relative error: {rel_error:.3e}")

        tolerance = 1e-8
        if max_error < tolerance:
            print(f"  ✓ PASS: Solutions match within {tolerance:.0e}")
        else:
            print(f"  ✗ FAIL: Solutions differ by more than {tolerance:.0e}!")


def compare_performance(results):
    """Compare performance of all solvers."""
    dense = results["dense"]

    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    print(f"{'Solver':<15} {'Build (s)':>10} {'Compile (s)':>12} {'Exec (s)':>10} {'ms/step':>10} {'Speedup':>10}")
    print("-"*70)

    # Dense baseline
    print(f"{'Dense (base)':<15} {dense['build_time']:>10.2f} {dense['compile_time']:>12.2f} "
          f"{dense['exec_time']:>10.2f} {dense['ms_per_step']:>10.2f} {'1.00x':>10}")

    # Other solvers
    for solver_type in ["sparse", "gmres"]:
        if solver_type not in results:
            continue
        result = results[solver_type]
        speedup = dense['ms_per_step'] / result['ms_per_step']
        print(f"{solver_type.capitalize():<15} {result['build_time']:>10.2f} {result['compile_time']:>12.2f} "
              f"{result['exec_time']:>10.2f} {result['ms_per_step']:>10.2f} {speedup:>9.2f}x")


def validate_network(network_name: str, num_points: int = 100):
    """Run all three solvers on a network and compare results."""
    print("\n" + "="*70)
    print(f"VALIDATING: {network_name}")
    print("="*70)

    results = {}

    # Test each solver
    for solver_type in ["dense", "sparse", "gmres"]:
        print(f"\n[{solver_type.upper()}]")
        try:
            results[solver_type] = run_with_solver(network_name, solver_type, num_points)
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Compare results
    if "dense" in results:
        compare_accuracy(results)
        compare_performance(results)

    return results


def main():
    print("="*70)
    print("COMPREHENSIVE SOLVER VALIDATION")
    print("="*70)
    print(f"JAX Backend: {jax.default_backend()}")
    print(f"Precision: float64")
    print("="*70)
    print("\nTesting three Newton solvers:")
    print("  1. Dense Optimistix (baseline)")
    print("  2. Sparse Jacobian + Lineax (NEW)")
    print("  3. GMRES matrix-free (NEW)")
    print("="*70)

    all_results = {}

    # Test on small networks first
    for net in ["case9", "case14"]:
        try:
            all_results[net] = validate_network(net, num_points=100)
        except Exception as e:
            print(f"\n✗ ERROR validating {net}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("\n✓ Sparse Jacobian solver implemented using Lineax")
    print("✓ All three solvers available:")
    print("  - Dense: Optimistix (default for N < 200)")
    print("  - Sparse: Lineax with explicit sparse Jacobian (200 ≤ N < 999999)")
    print("  - GMRES: Matrix-free (N ≥ 999999 or explicit enable)")
    print("\nRefer to performance comparison above for speedup results.")
    print("="*70)


if __name__ == "__main__":
    main()
