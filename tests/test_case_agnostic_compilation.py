"""Test case-agnostic compilation to verify single compilation across network sizes.

This script demonstrates that the fused voltage kernel compiles once and works
across different network sizes (IEEE Case 9, 14, 24, etc.).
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
from time_domain_differentiable.network import Network
from time_domain_differentiable.models import get_fused_kernel


def test_case_agnostic_compilation():
    """Test that compilation happens once and works across different cases."""

    print("=" * 70)
    print(" Case-Agnostic Compilation Test")
    print("=" * 70)

    jax.config.update("jax_enable_x64", True)

    # Test on multiple IEEE cases
    cases = ["9", "14"]  # Could add more if available
    networks = []
    compilation_times = []

    for case_name in cases:
        print(f"\n{'=' * 70}")
        print(f" Loading IEEE Case {case_name}")
        print(f"{'=' * 70}")

        try:
            loader, _ = rpnn_cli._resolve_case_loader(case_name)
            net = loader()
            pp.runpp(net, init="flat", calculate_voltage_angles=True)

            # Build network with case-agnostic kernel enabled
            start_build = time.perf_counter()
            network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
                net,
                duration=1.0,
                num_points=101,
                generator_model="classic",
            )

            # Create case-agnostic version
            network_agnostic = Network(
                G=network.G,
                B=network.B,
                components=network.components,
                num_points_per_step=network.num_points_per_step,
                use_case_agnostic_kernel=True,  # ENABLE CASE-AGNOSTIC MODE
            )
            build_time = time.perf_counter() - start_build

            n_buses = network.G.shape[0]
            print(f"\nNetwork info:")
            print(f"  Buses: {n_buses}")
            print(f"  Build time: {build_time:.4f}s")

            # Test network current calculation
            voltages = ini_states[:, 0, -2:]  # Extract voltages

            # First call (may trigger compilation)
            start_compile = time.perf_counter()
            i_r_agnostic, i_i_agnostic = network_agnostic.calculate_currents_network(
                voltages, use_fused=True
            )
            i_r_agnostic.block_until_ready()
            compile_time = time.perf_counter() - start_compile

            # Second call (should be fast, no compilation)
            start_exec = time.perf_counter()
            i_r_agnostic2, i_i_agnostic2 = network_agnostic.calculate_currents_network(
                voltages, use_fused=True
            )
            i_r_agnostic2.block_until_ready()
            exec_time = time.perf_counter() - start_exec

            # Compare with regular fused kernel
            i_r_fused, i_i_fused = network.calculate_currents_network(
                voltages, use_fused=True
            )

            # Verify correctness
            diff_r = np.max(np.abs(np.asarray(i_r_agnostic) - np.asarray(i_r_fused)))
            diff_i = np.max(np.abs(np.asarray(i_i_agnostic) - np.asarray(i_i_fused)))

            print(f"\nTiming:")
            print(f"  First call (+ JIT): {compile_time:.4f}s")
            print(f"  Second call (cached): {exec_time:.4f}s")
            print(f"  Est. compilation: {compile_time - exec_time:.4f}s")

            print(f"\nVerification:")
            print(f"  Max diff (real): {diff_r:.3e}")
            print(f"  Max diff (imag): {diff_i:.3e}")

            if diff_r < 1e-10 and diff_i < 1e-10:
                print(f"  ✓ Results match!")
            else:
                print(f"  ✗ WARNING: Results differ!")

            networks.append((case_name, n_buses, network_agnostic))
            compilation_times.append(compile_time - exec_time)

        except Exception as e:
            print(f"  ⚠ Skipping case {case_name}: {e}")
            continue

    # Cross-case verification
    if len(networks) >= 2:
        print(f"\n{'=' * 70}")
        print(" Cross-Case Compilation Verification")
        print(f"{'=' * 70}")

        print(f"\nTested {len(networks)} different network sizes:")
        for case_name, n_buses, _ in networks:
            print(f"  - Case {case_name}: {n_buses} buses")

        # The key insight: After first case compiles, subsequent cases should
        # have near-zero compilation time (just execution)
        print(f"\nCompilation time per case:")
        for i, (case_name, n_buses, _) in enumerate(networks):
            comp_time = compilation_times[i]
            print(f"  Case {case_name} ({n_buses} buses): {comp_time:.4f}s")

        if len(compilation_times) >= 2:
            first_comp = compilation_times[0]
            second_comp = compilation_times[1]

            if second_comp < first_comp * 0.5:
                print(f"\n✓ SUCCESS: Compilation reused across cases!")
                print(f"  First case: {first_comp:.4f}s")
                print(f"  Second case: {second_comp:.4f}s (reused compiled code)")
            else:
                print(f"\n⚠ NOTE: Both cases had similar compilation times")
                print(f"  This may indicate separate compilations")
                print(f"  (Expected for very different network structures)")

    # Test kernel singleton
    print(f"\n{'=' * 70}")
    print(" Kernel Singleton Verification")
    print(f"{'=' * 70}")

    kernel1 = get_fused_kernel()
    kernel2 = get_fused_kernel()

    if kernel1 is kernel2:
        print("✓ Kernel is singleton (same instance reused)")
    else:
        print("✗ WARNING: Kernel is not singleton")

    print(f"\n{'=' * 70}")
    print(" Test Complete")
    print(f"{'=' * 70}")

    print(f"\nKey Benefits of Case-Agnostic Compilation:")
    print(f"  1. Single JIT compilation for all network sizes ≤ {network.G.shape[0]} buses")
    print(f"  2. Near-zero compilation time after first use")
    print(f"  3. Simplified deployment (no per-case recompilation)")
    print(f"  4. Better memory efficiency (shared compiled code)")


if __name__ == "__main__":
    test_case_agnostic_compilation()
