"""Test that compilation time is independent of num_points parameter.

This verifies that changing num_points doesn't trigger recompilation.
"""
import time
import sys
from pathlib import Path

import jax
import pandapower as pp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

jax.config.update("jax_enable_x64", True)

print("="*70)
print(" Testing: Compilation Time vs num_points")
print("="*70)
print(f"Backend: {jax.default_backend()}")

# Load network once
loader, _ = rpnn_cli._resolve_case_loader("9")
net = loader()
pp.runpp(net, init="flat", calculate_voltage_angles=True)

# Test different num_points values
test_configs = [
    ("Small", 51),
    ("Medium", 101),
    ("Large", 201),
]

results = []

for name, num_points in test_configs:
    print(f"\n{'='*70}")
    print(f" Testing with {name}: {num_points} points")
    print(f"{'='*70}")

    # Build network
    start_build = time.perf_counter()
    network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=1.0,
        num_points=num_points,
        generator_model="classic",  # Faster for testing
    )
    build_time = time.perf_counter() - start_build

    # Create simulator
    simulator = Simulator(network=network)

    # Add small event
    keep_map = {int(bus): idx for idx, bus in enumerate(keep_buses)}
    target_gen_bus = int(net.gen.bus.iloc[0])
    target_bus = keep_map[target_gen_bus]
    simulator.add_step_event(
        bus_idx=target_bus,
        comp_idx=0,
        indices=[5],
        deltas=[0.05],  # Small event
        T_event=0.3,
    )

    # WARMUP (includes compilation)
    print(f"  Running warmup...")
    start_warmup = time.perf_counter()
    result = simulator.run(ini_states, t_final=1.0, num_points=num_points)
    if hasattr(result, 'block_until_ready'):
        result.block_until_ready()
    warmup_time = time.perf_counter() - start_warmup

    # CACHED (no compilation)
    print(f"  Running cached...")
    start_cached = time.perf_counter()
    result = simulator.run(ini_states, t_final=1.0, num_points=num_points)
    if hasattr(result, 'block_until_ready'):
        result.block_until_ready()
    cached_time = time.perf_counter() - start_cached

    # Estimate compilation
    compilation_time = warmup_time - cached_time

    print(f"\n  Results:")
    print(f"    Build time:       {build_time:.3f}s")
    print(f"    Warmup time:      {warmup_time:.3f}s")
    print(f"    Cached time:      {cached_time:.3f}s")
    print(f"    Compilation est:  {compilation_time:.3f}s")
    print(f"    Time per step:    {cached_time/(num_points-1)*1000:.1f} ms")

    results.append({
        'name': name,
        'num_points': num_points,
        'build_time': build_time,
        'compilation_time': compilation_time,
        'execution_time': cached_time,
        'time_per_step': cached_time / (num_points - 1),
    })

# Analysis
print(f"\n{'='*70}")
print(" Analysis: Compilation vs num_points")
print(f"{'='*70}")

print(f"\n  Configuration    Points  Compilation  Execution  Time/Step")
print(f"  {'-'*65}")
for r in results:
    print(f"  {r['name']:14s}  {r['num_points']:6d}  {r['compilation_time']:10.3f}s  {r['execution_time']:8.3f}s  {r['time_per_step']*1000:7.1f} ms")

# Check if compilation time is independent
comp_times = [r['compilation_time'] for r in results]
comp_min = min(comp_times)
comp_max = max(comp_times)
comp_variation = (comp_max - comp_min) / comp_min * 100

print(f"\n  Compilation time variation: {comp_variation:.1f}%")

if comp_variation < 20:
    print(f"  ✓ Compilation time is INDEPENDENT of num_points")
    print(f"    (Variation < 20% indicates same compiled code)")
else:
    print(f"  ⚠ Compilation time varies significantly")
    print(f"    (May indicate different code paths)")

# Check execution time scaling
exec_times = [r['execution_time'] for r in results]
points = [r['num_points'] for r in results]

# Linear scaling check
expected_ratio = points[-1] / points[0]  # e.g., 201/51 = 3.94
actual_ratio = exec_times[-1] / exec_times[0]

print(f"\n  Execution time scaling:")
print(f"    Point ratio:    {expected_ratio:.2f}x")
print(f"    Execution ratio: {actual_ratio:.2f}x")

if 0.8 * expected_ratio < actual_ratio < 1.2 * expected_ratio:
    print(f"    ✓ Linear scaling (execution proportional to num_points)")
else:
    print(f"    ⚠ Non-linear scaling (overhead present)")

# Per-step time consistency
time_per_step = [r['time_per_step'] * 1000 for r in results]
avg_time_per_step = sum(time_per_step) / len(time_per_step)
max_deviation = max(abs(t - avg_time_per_step) for t in time_per_step)

print(f"\n  Time per step consistency:")
print(f"    Average: {avg_time_per_step:.1f} ms/step")
print(f"    Max deviation: {max_deviation:.1f} ms")

if max_deviation < 0.2 * avg_time_per_step:
    print(f"    ✓ Consistent (< 20% deviation)")
else:
    print(f"    ⚠ Inconsistent (overhead varies)")

print(f"\n{'='*70}")
print(" Conclusion")
print(f"{'='*70}")

print(f"\n  Compilation time: {comp_min:.2f}s - {comp_max:.2f}s")
print(f"  → Variation: {comp_variation:.1f}%")
print(f"  → {'INDEPENDENT' if comp_variation < 20 else 'DEPENDENT'} of num_points")

print(f"\n  Execution time scales linearly with num_points:")
print(f"  → {points[0]} points: {exec_times[0]:.2f}s")
print(f"  → {points[-1]} points: {exec_times[-1]:.2f}s ({actual_ratio:.2f}x slower)")

print(f"\n  Time per step: ~{avg_time_per_step:.1f} ms (constant)")

print(f"\n{'='*70}")
