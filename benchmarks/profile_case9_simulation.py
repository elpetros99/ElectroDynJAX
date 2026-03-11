"""Profile Case 9 simulation to identify bottlenecks."""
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

# Force CPU for consistent profiling
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

print("="*70)
print(" Case 9 Simulation Profiling")
print("="*70)
print(f"Backend: {jax.default_backend()}")
print(f"Devices: {jax.devices()}")

# Configuration
duration = 1.0
num_points = 101  # Fewer points for faster profiling
event_time = 0.3

print(f"\nConfiguration:")
print(f"  Duration: {duration}s")
print(f"  Points: {num_points}")
print(f"  Timesteps: {num_points - 1}")

# Load network
print(f"\n{'='*70}")
print(" Loading IEEE Case 9")
print(f"{'='*70}")

start = time.perf_counter()
loader, _ = rpnn_cli._resolve_case_loader("9")
net = loader()
pp.runpp(net, init="flat", calculate_voltage_angles=True)
load_time = time.perf_counter() - start
print(f"  Load time: {load_time:.3f}s")

# Build network
print(f"\n{'='*70}")
print(" Building Network")
print(f"{'='*70}")

start = time.perf_counter()
network, ini_states, _, keep_buses, _ = rpnn_cli.build_case(
    net,
    duration=duration,
    num_points=num_points,
    generator_model="transient",
)
build_time = time.perf_counter() - start
print(f"  Build time: {build_time:.3f}s")
print(f"  Buses: {network.G.shape[0]}")
print(f"  State shape: {ini_states.shape}")

# Create simulator
print(f"\n{'='*70}")
print(" Creating Simulator")
print(f"{'='*70}")

start = time.perf_counter()
simulator = Simulator(network=network)
sim_create_time = time.perf_counter() - start
print(f"  Creation time: {sim_create_time:.3f}s")

# Add event
keep_map = {int(bus): idx for idx, bus in enumerate(keep_buses)}
target_gen_bus = int(net.gen.bus.iloc[0])
target_bus = keep_map[target_gen_bus]

simulator.add_step_event(
    bus_idx=target_bus,
    comp_idx=0,
    indices=[5],  # P_m
    deltas=[0.25],
    T_event=event_time,
)

# WARMUP RUN (includes compilation)
print(f"\n{'='*70}")
print(" Warmup Run (includes JIT compilation)")
print(f"{'='*70}")

start = time.perf_counter()
result_warmup = simulator.run(ini_states, t_final=duration, num_points=num_points)
# Force synchronization
if hasattr(result_warmup, 'block_until_ready'):
    result_warmup.block_until_ready()
warmup_time = time.perf_counter() - start
print(f"  Warmup time: {warmup_time:.3f}s")

# CACHED RUN (no compilation)
print(f"\n{'='*70}")
print(" Cached Run (JIT compiled)")
print(f"{'='*70}")

start = time.perf_counter()
result_cached = simulator.run(ini_states, t_final=duration, num_points=num_points)
if hasattr(result_cached, 'block_until_ready'):
    result_cached.block_until_ready()
cached_time = time.perf_counter() - start
print(f"  Cached time: {cached_time:.3f}s")

compilation_time = warmup_time - cached_time
print(f"  Estimated compilation: {compilation_time:.3f}s")

# BREAKDOWN ANALYSIS
print(f"\n{'='*70}")
print(" Performance Breakdown")
print(f"{'='*70}")

time_per_step = cached_time / (num_points - 1)
print(f"\n  Time per timestep: {time_per_step*1000:.2f} ms")
print(f"  Timesteps per second: {1.0/time_per_step:.1f}")
print(f"  Simulation speedup factor: {duration/cached_time:.3f}x")

# Check if using fused operations
print(f"\n  Network settings:")
print(f"    use_case_agnostic_kernel: {network.use_case_agnostic_kernel}")
print(f"    use_sparse_admittance: {network._use_sparse_admittance}")

# Component analysis
n_components = sum(len(comps) for comps in network.components)
print(f"\n  Components: {n_components}")
for bus_idx, comps in enumerate(network.components):
    if comps:
        for comp_idx, comp in enumerate(comps):
            comp_name = comp.__class__.__name__
            print(f"    Bus {bus_idx}, Component {comp_idx}: {comp_name}")

# MICRO-BENCHMARKS
print(f"\n{'='*70}")
print(" Micro-Benchmarks")
print(f"{'='*70}")

# Voltage solve benchmark
print(f"\n  Voltage Solve:")
from time_domain_differentiable.models import VoltageResidual

# Test with and without optimizations
residual_optimized = VoltageResidual(
    network=network,
    use_warm_start=True,
    adaptive_tolerance=True,
)

residual_baseline = VoltageResidual(
    network=network,
    use_warm_start=False,
    adaptive_tolerance=False,
)

test_state = ini_states

# Warmup
_ = residual_optimized.solve(test_state)
_ = residual_baseline.solve(test_state)

# Benchmark optimized
n_iters = 100
start = time.perf_counter()
for _ in range(n_iters):
    v = residual_optimized.solve(test_state)
    v.block_until_ready()
opt_time = time.perf_counter() - start

# Benchmark baseline
start = time.perf_counter()
for _ in range(n_iters):
    v = residual_baseline.solve(test_state)
    v.block_until_ready()
base_time = time.perf_counter() - start

print(f"    Optimized:  {opt_time*1000/n_iters:.3f} ms/solve")
print(f"    Baseline:   {base_time*1000/n_iters:.3f} ms/solve")
print(f"    Speedup:    {base_time/opt_time:.2f}x")

# Network current calculation benchmark
print(f"\n  Network Current Calculation:")
test_voltages = test_state[:, 0, -2:]

# Warmup
_ = network.calculate_currents_network(test_voltages, use_fused=True)
_ = network.calculate_currents_network(test_voltages, use_fused=False)

# Benchmark fused
n_iters = 1000
start = time.perf_counter()
for _ in range(n_iters):
    i_r, i_i = network.calculate_currents_network(test_voltages, use_fused=True)
    i_r.block_until_ready()
fused_time = time.perf_counter() - start

# Benchmark complex
start = time.perf_counter()
for _ in range(n_iters):
    i_r, i_i = network.calculate_currents_network(test_voltages, use_fused=False)
    i_r.block_until_ready()
complex_time = time.perf_counter() - start

print(f"    Fused:      {fused_time*1000/n_iters:.3f} ms/call")
print(f"    Complex:    {complex_time*1000/n_iters:.3f} ms/call")
print(f"    Speedup:    {complex_time/fused_time:.2f}x")

# RECOMMENDATIONS
print(f"\n{'='*70}")
print(" Performance Recommendations")
print(f"{'='*70}")

if jax.default_backend() == "cpu":
    print("\n  ⚠️  WARNING: Running on CPU (very slow)")
    print("  → Install CUDA + cuDNN for 10-100x speedup on GPU")
    print("  → Or use fewer timesteps: CASE9_NUM_POINTS=51")

if cached_time > 10:
    print("\n  ⚠️  Simulation taking > 10s for 1 second")
    print("  → This is too slow for production use")
    print("  → Expected: < 1s on GPU, < 5s on CPU")

if complex_time < fused_time:
    print("\n  ⚠️  Fused operations slower than complex on CPU")
    print("  → Disable fused operations for CPU:")
    print("     network.calculate_currents_network(v, use_fused=False)")

steps_per_sec = (num_points - 1) / cached_time
if steps_per_sec < 10:
    print(f"\n  ⚠️  Only {steps_per_sec:.1f} timesteps/second")
    print("  → Too slow for real-time or optimization")
    print("  → Need at least 100+ timesteps/second")

print(f"\n{'='*70}")
print(" Profiling Complete")
print(f"{'='*70}")
