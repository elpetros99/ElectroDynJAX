#!/usr/bin/env python3
"""Isolate and profile each simulation component for compile and execution time.

Profiles each component independently to identify compilation and runtime
bottlenecks in the 118-bus simulation pipeline.

Components tested:
  1. ODE integration (vectorized_integrate_components)
  2. ODE integration with voltage interpolation
  3. Voltage solve (res.solve)
  4. Voltage solve with diagnostics (res.solve_with_diagnostics)
  5. Network current calculation (calculate_currents_network)
  6. Component current calculation (calculate_currents_components)
  7. ELM weight training (train_weights equivalent)
  8. Dynamics computation (_dynamics_grouped_by_subkind)
  9. Full integrate_with_weights (skip_currents=False)
  10. Full integrate_with_weights (skip_currents=True)
  11. Full scan step (one step of the scan loop)
"""
import os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_profile_components")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import (
    Network,
    vectorized_integrate_components,
    vectorized_integrate_components_with_voltage_interp,
    _dynamics_grouped_by_subkind,
    precompute_dynamics_masks,
)
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case
from time_domain_differentiable.models import VoltageResidual

CASE = "118"
DURATION = 10.0
NUM_POINTS = 1001
N_RUNS = 10

def profile_fn(name, fn, *args, n_runs=N_RUNS):
    """Compile, warmup, and time a JIT-compiled function."""
    jit_fn = jax.jit(fn)

    # Compile
    t0 = time.perf_counter()
    lowered = jit_fn.lower(*args)
    compiled = lowered.compile()
    compile_time = time.perf_counter() - t0

    # Warmup
    result = compiled(*args)
    jax.block_until_ready(jax.tree.leaves(result))

    # Timed runs
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = compiled(*args)
        jax.block_until_ready(jax.tree.leaves(result))
        times.append(time.perf_counter() - t0)

    median = float(np.median(times))
    print(f"  {name:50s}  compile={compile_time:7.2f}s  exec={median*1e6:10.0f}us  ({median*1e3:.3f}ms)")
    return compile_time, median


print("=" * 90)
print(f"  Component-level profiling: {CASE}-bus")
print(f"  JAX backend: {jax.default_backend()}")
print("=" * 90)

# Build case
t0 = time.perf_counter()
loader, _ = _resolve_case_loader(CASE)
net = loader()
network, ini_state, pp_net, keep_buses, _ = build_case(
    net, duration=DURATION, num_points=NUM_POINTS,
    component_integrator="rk4", component_steps=4,
    rpnn_hidden=8, generator_model="transient",
)
build_time = time.perf_counter() - t0
n_buses = network.G.shape[0]
n_slots = ini_state.shape[1]
state_len = ini_state.shape[2]
pps = network.num_points_per_step
dt = DURATION / (NUM_POINTS - 1)

print(f"\nBuild: {build_time:.2f}s")
print(f"Buses: {n_buses}, Slots: {n_slots}, State: {state_len}, PPS: {pps}")

# Create simulator for building residual and flat indices
sim = Simulator(
    network, verbose=False,
    voltage_residual_solver="schur",
    multirate_iterations=10,
    multirate_tol=1e-8,
    force_second_pass=True,
)

# Get flat indices
scan_inputs = sim._prepare_scan_inputs()
flat_indices = scan_inputs.flat_indices

# Build residual
residual = sim._build_voltage_residual(network, ini_state)

# Prepare flat arrays for integration
if flat_indices is not None and flat_indices.total_instances > 0:
    max_gs = flat_indices.max_group_size
    n_total = flat_indices.n_groups * max_gs
    flat_bus = flat_indices.padded_bus_idx.ravel()
    flat_slot = flat_indices.padded_slot_idx.ravel()

    subkind_ids_flat = network._component_subkind_ids[flat_bus, flat_slot]
    param_vecs_flat = network._component_param_vecs[flat_bus, flat_slot]
    subcycles_flat = network._component_subcycles[flat_bus, flat_slot]
    y0_padded = ini_state[flat_indices.padded_bus_idx, flat_indices.padded_slot_idx]
    y0_flat = y0_padded.reshape(n_total, state_len)
    v_bus_flat = ini_state[:, 0, -2:][flat_bus]
else:
    n_total = n_buses * n_slots
    subkind_ids_flat = network._component_subkind_ids.ravel()
    param_vecs_flat = network._component_param_vecs.reshape(n_total, -1)
    subcycles_flat = network._component_subcycles.ravel()
    y0_flat = ini_state.reshape(n_total, state_len)
    v_bus_flat = jnp.repeat(ini_state[:, 0, -2:], n_slots, axis=0)

print(f"Flat components: {n_total}")

# Create voltage trajectory for interp
v_traj = jnp.broadcast_to(ini_state[:, 0:1, -2:], (n_buses, pps, 2))
v_traj_flat = v_traj[flat_bus] if flat_indices is not None else jnp.repeat(v_traj, n_slots, axis=0)

# State slice for solve_currents (single trajectory point)
state_slice = ini_state  # (n_buses, n_slots, state_len)
# Trajectory for vmap(solve_currents)
y_traj = jnp.broadcast_to(ini_state[None, :, :, :], (pps, n_buses, n_slots, state_len))

results = {}

print(f"\n{'─' * 90}")
print("  Individual components")
print(f"{'─' * 90}")

# 1. Dynamics computation
masks = precompute_dynamics_masks(subkind_ids_flat)
results["dynamics"] = profile_fn(
    "dynamics (_dynamics_grouped_by_subkind)",
    lambda: _dynamics_grouped_by_subkind(
        subkind_ids_flat, jnp.float64(0.0), y0_flat,
        param_vecs_flat, v_bus_flat, masks
    ),
)

# 2. ODE integration (constant voltage)
results["integrate_const_v"] = profile_fn(
    "integrate (constant voltage)",
    lambda: vectorized_integrate_components(
        subkind_ids_flat, param_vecs_flat, y0_flat, v_bus_flat,
        dt, pps, start_time=jnp.float64(0.0),
        subcycles_batch=subcycles_flat,
        integrator=network.component_integrator,
    ),
)

# 3. ODE integration (voltage interpolation)
results["integrate_v_interp"] = profile_fn(
    "integrate (voltage interpolation)",
    lambda: vectorized_integrate_components_with_voltage_interp(
        subkind_ids_flat, param_vecs_flat, y0_flat, v_traj_flat,
        dt, pps, start_time=jnp.float64(0.0),
        subcycles_batch=subcycles_flat,
        integrator=network.component_integrator,
    ),
)

# 4. Voltage solve (plain)
results["v_solve"] = profile_fn(
    "voltage solve (res.solve)",
    lambda: residual.solve(state_slice),
)

# 5. Voltage solve with diagnostics
results["v_solve_diag"] = profile_fn(
    "voltage solve with diagnostics",
    lambda: residual.solve_with_diagnostics(state_slice),
)

# 6. Network currents
v_test = ini_state[:, 0, -2:]
results["currents_net"] = profile_fn(
    "calculate_currents_network",
    lambda: network.calculate_currents_network(v_test),
)

# 7. Component currents
results["currents_cmp"] = profile_fn(
    "calculate_currents_components",
    lambda: network.calculate_currents_components(ini_state),
)

# 8. solve_currents (voltage + currents at one time point)
def _solve_currents(state_sl):
    v_sl, res_sl, iter_sl = residual.solve_with_diagnostics(state_sl)
    ve = jnp.broadcast_to(v_sl[:, None, :], state_sl[:, :, -2:].shape)
    swv = state_sl.at[:, :, -2:].set(ve)
    inr, ini_ = network.calculate_currents_network(v_sl)
    icr, ici = network.calculate_currents_components(swv)
    return swv, v_sl, jnp.stack([inr, ini_], axis=-1), jnp.stack([icr, ici], axis=-1)

results["solve_currents_1pt"] = profile_fn(
    "solve_currents (1 time point)",
    lambda: _solve_currents(state_slice),
)

# 9. vmap(solve_currents) over trajectory
def _vmap_solve_currents(y_traj_in):
    def _sc(ss):
        v, r, it = residual.solve_with_diagnostics(ss)
        ve = jnp.broadcast_to(v[:, None, :], ss[:, :, -2:].shape)
        swv = ss.at[:, :, -2:].set(ve)
        inr, ini_ = network.calculate_currents_network(v)
        icr, ici = network.calculate_currents_components(swv)
        return swv, v, jnp.stack([inr, ini_], axis=-1), jnp.stack([icr, ici], axis=-1)
    return jax.vmap(_sc)(y_traj_in)

results["vmap_solve_currents"] = profile_fn(
    f"vmap(solve_currents) x{pps} points",
    lambda: _vmap_solve_currents(y_traj),
)

# 10. solve_voltages_only (voltage only, no currents)
def _solve_voltages_only(state_sl):
    v_sl = residual.solve(state_sl)
    ve = jnp.broadcast_to(v_sl[:, None, :], state_sl[:, :, -2:].shape)
    swv = state_sl.at[:, :, -2:].set(ve)
    return swv, v_sl

results["solve_voltages_1pt"] = profile_fn(
    "solve_voltages_only (1 time point)",
    lambda: _solve_voltages_only(state_slice),
)

# 11. vmap(solve_voltages_only) over trajectory
def _vmap_solve_voltages(y_traj_in):
    def _sv(ss):
        v = residual.solve(ss)
        ve = jnp.broadcast_to(v[:, None, :], ss[:, :, -2:].shape)
        swv = ss.at[:, :, -2:].set(ve)
        return swv, v
    return jax.vmap(_sv)(y_traj_in)

results["vmap_solve_voltages"] = profile_fn(
    f"vmap(solve_voltages_only) x{pps} points",
    lambda: _vmap_solve_voltages(y_traj),
)

# ── Summary ──
print(f"\n{'=' * 90}")
print("  SUMMARY (sorted by compile time)")
print(f"{'=' * 90}")
sorted_compile = sorted(results.items(), key=lambda x: x[1][0], reverse=True)
total_compile = sum(v[0] for v in results.values())
for name, (ct, et) in sorted_compile:
    pct = ct / total_compile * 100
    print(f"  {name:40s}  compile={ct:7.2f}s ({pct:4.1f}%)  exec={et*1e6:10.0f}us")

print(f"\n  Total compile: {total_compile:.2f}s")

print(f"\n{'=' * 90}")
print("  SUMMARY (sorted by execution time)")
print(f"{'=' * 90}")
sorted_exec = sorted(results.items(), key=lambda x: x[1][1], reverse=True)
total_exec = sum(v[1] for v in results.values())
for name, (ct, et) in sorted_exec:
    pct = et / total_exec * 100
    print(f"  {name:40s}  exec={et*1e6:10.0f}us ({pct:4.1f}%)  compile={ct:7.2f}s")

print(f"\n  Total exec (sum): {total_exec*1e6:.0f}us")

# ── Per-step cost estimate ──
n_steps = NUM_POINTS - 1
print(f"\n{'=' * 90}")
print(f"  PER-STEP COST ESTIMATE ({n_steps} steps)")
print(f"{'=' * 90}")

# Per step with multirate_iterations=1: integrate + vmap(solve_currents)
integrate_cost = results["integrate_const_v"][1]
vmap_sc_cost = results["vmap_solve_currents"][1]
vmap_sv_cost = results["vmap_solve_voltages"][1]
step_full = integrate_cost + vmap_sc_cost
step_light = integrate_cost + vmap_sv_cost

# Per step with multirate_iterations=N: 1 full + (N-1) light + 1 diagnostic
for N in [1, 3, 5, 10]:
    if N == 1:
        total_step = step_full
    else:
        integrate_interp_cost = results["integrate_v_interp"][1]
        total_step = step_full + (N - 1) * (integrate_interp_cost + vmap_sv_cost) + vmap_sc_cost
    sim_total = total_step * n_steps
    print(f"  iters={N:2d}:  {total_step*1e6:10.0f}us/step  total={sim_total:.4f}s  ({sim_total/n_steps*1000:.3f}ms/step)")
