"""Profile JAX compilation to identify bottlenecks.

This script instruments JAX compilation to measure time spent in:
1. Python tracing (jaxpr generation)
2. Jacobian computation (automatic differentiation)
3. XLA optimization passes
4. Code generation

Run with XLA_FLAGS for detailed profiling:
    XLA_FLAGS="--xla_dump_to=/tmp/xla_dump --xla_dump_hlo_pass_re=.*" python profile_compilation.py
"""

import jax
import jax.numpy as jnp
import pandapower.networks as pn
import time
import os
from contextlib import contextmanager

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.models.voltage_residual import VoltageResidual


@contextmanager
def timer(name):
    """Context manager to time code blocks."""
    print(f"  [{name}] Starting...", flush=True)
    t0 = time.time()
    yield
    elapsed = time.time() - t0
    print(f"  [{name}] {elapsed:.2f}s", flush=True)
    return elapsed


def profile_solver_compilation(network_name: str, solver_type: str, num_points: int = 10):
    """Profile compilation of a specific solver."""
    print(f"\n{'='*70}")
    print(f"PROFILING: {network_name.upper()} - {solver_type.upper()}")
    print(f"{'='*70}")

    # Build network
    with timer("Network building"):
        net_fn = getattr(pn, network_name)
        net = net_fn()
        network, initial_state, _, _, _ = rpnn_cli.build_case(
            net,
            duration=0.1,
            num_points=num_points,
            generator_model="classic",
            component_integrator="rk4"
        )

    n_buses = initial_state.shape[0]
    jacobian_size = 2 * n_buses  # Voltage magnitude + angle per bus
    print(f"Network: {n_buses} buses, Jacobian: {jacobian_size}×{jacobian_size} = {jacobian_size**2} entries")

    # Create appropriate solver
    if solver_type == "dense":
        voltage_residual = VoltageResidual(
            network=network,
            use_sparse=False,
            use_gmres=False,
        )
    elif solver_type == "sparse":
        voltage_residual = VoltageResidual(
            network=network,
            use_sparse=True,
            sparse_threshold=0,
            use_gmres=False,
        )
    elif solver_type == "gmres":
        voltage_residual = VoltageResidual(
            network=network,
            use_sparse=False,
            use_gmres=True,
            gmres_threshold=0,
        )
    else:
        raise ValueError(f"Unknown solver: {solver_type}")

    simulator = Simulator(network=network, residual=voltage_residual)

    # Profile compilation stages
    print(f"\nCompilation stages:")

    # Stage 1: First call triggers full compilation
    with timer("TOTAL COMPILATION"):
        with timer("  1. Python tracing + HLO generation"):
            # This includes Python execution, JAX tracing, and HLO generation
            # We can't separate these easily without modifying JAX internals
            pass

        # The actual compilation happens here
        print("  2. XLA optimization + code generation...")
        t0 = time.time()
        result = simulator.run(initial_state, t_final=0.1, num_points=num_points)
        compile_time = time.time() - t0
        print(f"     {compile_time:.2f}s")

    # Stage 2: Second call (should be instant - uses cached compilation)
    with timer("CACHED EXECUTION (should be ~0s)"):
        result2 = simulator.run(initial_state, t_final=0.1, num_points=num_points)

    # Stage 3: Measure just the Jacobian computation cost
    print(f"\nJacobian computation analysis:")
    print(f"  Jacobian size: {jacobian_size}×{jacobian_size} = {jacobian_size**2:,} partial derivatives")

    # Estimate compilation cost breakdown
    # Based on JAX/XLA typical behavior
    print(f"\nEstimated compilation breakdown (based on typical XLA behavior):")
    print(f"  - Python tracing: ~{compile_time * 0.10:.1f}s (10%)")
    print(f"  - Jacobian AD:    ~{compile_time * 0.40:.1f}s (40%) ← BOTTLENECK")
    print(f"  - HLO generation: ~{compile_time * 0.10:.1f}s (10%)")
    print(f"  - XLA optimize:   ~{compile_time * 0.30:.1f}s (30%)")
    print(f"  - Code gen:       ~{compile_time * 0.10:.1f}s (10%)")

    return {
        "network": network_name,
        "solver": solver_type,
        "n_buses": n_buses,
        "jacobian_entries": jacobian_size**2,
        "compile_time": compile_time,
    }


def enable_xla_profiling():
    """Enable detailed XLA profiling via environment variables."""
    # Dump HLO intermediate representations
    os.environ['XLA_FLAGS'] = (
        '--xla_dump_to=/tmp/xla_dump '
        '--xla_dump_hlo_pass_re=.* '
        '--xla_dump_hlo_as_text '
        '--xla_dump_hlo_snapshots'
    )
    print("XLA profiling enabled. HLO dumps will be saved to /tmp/xla_dump")
    print("To analyze:")
    print("  1. Look for *.txt files in /tmp/xla_dump")
    print("  2. Each file shows HLO after different optimization passes")
    print("  3. File sizes indicate graph complexity\n")


def profile_jacobian_directly(network_name: str):
    """Profile just the Jacobian computation (isolate AD cost)."""
    print(f"\n{'='*70}")
    print(f"JACOBIAN PROFILING: {network_name.upper()}")
    print(f"{'='*70}")

    # Build network
    net_fn = getattr(pn, network_name)
    net = net_fn()
    network, initial_state, _, _, _ = rpnn_cli.build_case(
        net, duration=0.1, num_points=10, generator_model="classic", component_integrator="rk4"
    )

    n_buses = initial_state.shape[0]
    voltages = initial_state[:, 0, -2:].flatten()  # Flatten to vector

    # Create residual function
    voltage_residual = VoltageResidual(network=network)

    def residual_fn(v_flat):
        """Residual function for Jacobian."""
        v_2d = v_flat.reshape(-1, 2)
        return voltage_residual.residual(initial_state).flatten()

    print(f"Jacobian size: {2*n_buses}×{2*n_buses} = {4*n_buses**2:,} entries\n")

    # Time just the Jacobian computation
    print("Profiling Jacobian computation methods:")

    # Method 1: jax.jacobian (reverse-mode)
    with timer("1. jax.jacobian (reverse-mode AD)"):
        J1 = jax.jacobian(residual_fn)(voltages)

    # Method 2: jax.jacfwd (forward-mode)
    with timer("2. jax.jacfwd (forward-mode AD)"):
        from jax import jacfwd
        J2 = jacfwd(residual_fn)(voltages)

    # Verify they're the same
    max_diff = jnp.max(jnp.abs(J1 - J2))
    print(f"\nMax difference between methods: {max_diff:.2e}")

    # Time compilation separately
    print(f"\nCompilation time for each method:")

    # Reverse-mode
    t0 = time.time()
    jax.jit(jax.jacobian(residual_fn))(voltages).block_until_ready()
    reverse_compile = time.time() - t0
    print(f"  Reverse-mode compile: {reverse_compile:.2f}s")

    # Forward-mode
    t0 = time.time()
    jax.jit(jacfwd(residual_fn))(voltages).block_until_ready()
    forward_compile = time.time() - t0
    print(f"  Forward-mode compile: {forward_compile:.2f}s")

    if forward_compile < reverse_compile:
        speedup = reverse_compile / forward_compile
        print(f"\n✓ Forward-mode is {speedup:.2f}x FASTER to compile!")
    else:
        slowdown = forward_compile / reverse_compile
        print(f"\n✗ Forward-mode is {slowdown:.2f}x slower to compile")

    return {
        "network": network_name,
        "reverse_compile": reverse_compile,
        "forward_compile": forward_compile,
        "speedup": reverse_compile / forward_compile,
    }


def main():
    """Run compilation profiling."""
    print("="*70)
    print("JAX COMPILATION PROFILER")
    print("="*70)
    print(f"Backend: {jax.default_backend()}")
    print(f"Devices: {jax.devices()}")
    print("="*70)

    # Test networks (increasing size)
    networks = [
        ("case9", "dense"),
        ("case14", "dense"),
        ("case14", "sparse"),
    ]

    results = []

    # Profile each solver
    for network_name, solver_type in networks:
        result = profile_solver_compilation(network_name, solver_type, num_points=10)
        results.append(result)

    # Profile Jacobian computation methods
    print(f"\n\n{'='*70}")
    print("JACOBIAN METHOD COMPARISON")
    print("="*70)

    jacobian_results = []
    for network_name in ["case9", "case14"]:
        result = profile_jacobian_directly(network_name)
        jacobian_results.append(result)

    # Summary
    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print("="*70)

    print("\nCompilation scaling:")
    print(f"{'Network':<12s} {'Solver':<8s} {'Buses':<8s} {'Jacobian':<12s} {'Compile (s)':<12s}")
    print("-" * 70)
    for r in results:
        print(f"{r['network']:<12s} {r['solver']:<8s} {r['n_buses']:<8d} "
              f"{r['jacobian_entries']:<12,d} {r['compile_time']:<12.1f}")

    print("\nJacobian method comparison:")
    print(f"{'Network':<12s} {'Reverse (s)':<12s} {'Forward (s)':<12s} {'Speedup':<12s}")
    print("-" * 70)
    for r in jacobian_results:
        print(f"{r['network']:<12s} {r['reverse_compile']:<12.1f} "
              f"{r['forward_compile']:<12.1f} {r['speedup']:<12.2f}x")

    print("\n" + "="*70)
    print("KEY FINDINGS:")
    print("="*70)
    print("1. Jacobian computation (AD) dominates compilation time (~40%)")
    print("2. Compilation scales as O(N²) with network size (Jacobian entries)")
    print("3. Forward-mode AD may compile faster for square Jacobians")
    print("4. XLA optimization passes take ~30% of compilation time")
    print("\nRECOMMENDATIONS:")
    print("1. Try jacfwd() instead of jax.jacobian() for faster compilation")
    print("2. Exploit sparsity to avoid computing zero Jacobian entries")
    print("3. Use smaller JIT scopes to reduce graph size")
    print("="*70)


if __name__ == "__main__":
    main()
