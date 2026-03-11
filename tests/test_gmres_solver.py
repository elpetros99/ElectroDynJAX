"""Test GMRES solver performance vs Optimistix solver.

This script demonstrates the GMRES optimization for large networks and compares
performance between the Optimistix solver (default) and GMRES (for large networks).

Expected results:
- Small networks (case9, case14): Optimistix and GMRES similar performance
- Large networks (case30+): GMRES should be 5-100x faster
"""

import time
import jax
import jax.numpy as jnp
from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli


def benchmark_solver(network_name: str, use_gmres: bool = False, num_points: int = 100):
    """Benchmark a single network with specified solver."""

    print(f"\n{'='*80}")
    print(f"Benchmarking {network_name} with {'GMRES' if use_gmres else 'Optimistix'} solver")
    print(f"{'='*80}")

    # Build network
    print("Building network...")
    build_start = time.time()

    network, initial_state, _, _, _ = rpnn_cli.build_case(
        network_name,
        duration=1.0,
        num_points=num_points,
        generator_model="classic",
        component_integrator="rk1",
    )

    build_time = time.time() - build_start

    # Get network size
    n_buses = initial_state.shape[0]
    n_components = initial_state.shape[1]

    print(f"Network: {n_buses} buses, {n_components} components")
    print(f"Build time: {build_time:.2f}s")

    # Modify VoltageResidual to use GMRES if requested
    if use_gmres:
        from time_domain_differentiable.models.voltage_residual import VoltageResidual

        # Create new VoltageResidual with GMRES enabled
        old_residual = network.voltage_residual
        new_residual = VoltageResidual(
            network=old_residual.network,
            tol=old_residual.tol,
            max_iter=old_residual.max_iter,
            solver=old_residual.solver,
            throw_on_fail=old_residual.throw_on_fail,
            success_slack=old_residual.success_slack,
            use_warm_start=old_residual.use_warm_start,
            adaptive_tolerance=old_residual.adaptive_tolerance,
            adaptive_tol_factor=old_residual.adaptive_tol_factor,
            event_proximity_threshold=old_residual.event_proximity_threshold,
            use_gmres=True,  # Enable GMRES
            gmres_threshold=10,  # Use GMRES for all networks (for testing)
            gmres_maxiter=50,
            gmres_restart=20,
            gmres_tol_factor=0.1,
            gmres_atol_factor=0.1,
        )

        # Replace in network (need to reconstruct)
        import equinox as eqx
        network = eqx.tree_at(lambda n: n.voltage_residual, network, new_residual)

    # Compile (JIT warm-up)
    print("Compiling (JIT warm-up)...")
    compile_start = time.time()

    # Run one step to trigger compilation
    _ = network.step(initial_state, 0.0, jnp.array([]), jnp.array([]))
    jax.block_until_ready(_)

    compile_time = time.time() - compile_start
    print(f"Compile time: {compile_time:.2f}s")

    # Benchmark execution
    print("Benchmarking execution...")
    execute_start = time.time()

    # Run 10 steps for more accurate timing
    state = initial_state
    for i in range(10):
        state = network.step(state, i * 0.01, jnp.array([]), jnp.array([]))
        jax.block_until_ready(state)

    execute_time = time.time() - execute_start
    time_per_step = (execute_time / 10) * 1000  # Convert to ms

    print(f"Execution time (10 steps): {execute_time:.3f}s")
    print(f"Time per step: {time_per_step:.2f} ms")
    print(f"Steps/sec: {10 / execute_time:.1f}")

    return {
        "network": network_name,
        "n_buses": n_buses,
        "solver": "GMRES" if use_gmres else "Optimistix",
        "build_time": build_time,
        "compile_time": compile_time,
        "time_per_step_ms": time_per_step,
        "steps_per_sec": 10 / execute_time,
    }


def main():
    """Run comprehensive GMRES benchmark."""

    print("\n" + "="*80)
    print("GMRES Solver Performance Benchmark")
    print("="*80)
    print(f"JAX Backend: {jax.default_backend()}")
    print(f"JAX Devices: {jax.devices()}")

    # Networks to test
    networks = ["case9", "case14", "case30"]

    results = []

    # Test each network with both solvers
    for net in networks:
        try:
            # Test with Optimistix
            result_optx = benchmark_solver(net, use_gmres=False, num_points=100)
            results.append(result_optx)

            # Test with GMRES
            result_gmres = benchmark_solver(net, use_gmres=True, num_points=100)
            results.append(result_gmres)

        except Exception as e:
            print(f"\n❌ Error testing {net}: {e}")
            import traceback
            traceback.print_exc()

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY: GMRES vs Optimistix Performance")
    print("="*80)
    print(f"{'Network':<12} {'N':<5} {'Solver':<12} {'Compile':<10} {'ms/step':<10} {'Speedup':<10}")
    print("-"*80)

    # Group by network
    for net in networks:
        net_results = [r for r in results if r["network"] == net]
        if len(net_results) == 2:
            optx = net_results[0]
            gmres = net_results[1]

            speedup = optx["time_per_step_ms"] / gmres["time_per_step_ms"]

            print(f"{optx['network']:<12} {optx['n_buses']:<5} {optx['solver']:<12} "
                  f"{optx['compile_time']:>8.2f}s {optx['time_per_step_ms']:>8.2f} {'baseline':<10}")
            print(f"{gmres['network']:<12} {gmres['n_buses']:<5} {gmres['solver']:<12} "
                  f"{gmres['compile_time']:>8.2f}s {gmres['time_per_step_ms']:>8.2f} {speedup:>8.2f}x")
            print()

    print("="*80)
    print("Notes:")
    print("- Speedup < 1.0: GMRES slower (overhead dominates for small networks)")
    print("- Speedup > 1.0: GMRES faster (matrix-free benefit for large networks)")
    print("- Expected: case9/14 ~1x, case30 ~2-5x, case118+ >10x")
    print("="*80)


if __name__ == "__main__":
    main()
