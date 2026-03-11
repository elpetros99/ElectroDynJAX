#!/usr/bin/env python3
"""Profile the simulation hot-path for the 118-bus case with multiple events.

Uses a realistic 12-event scenario (line outages, bus faults, fault clearances,
mechanical power steps) spread over 10s to stress-test the simulation pipeline.

Measures: build, compile, per-step execution, and identifies bottlenecks.
"""
import os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_profile")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case
from time_domain_differentiable.models import VoltageResidual

CASE = "118"
DURATION = 10.0
NUM_POINTS = 1001
N_SPEED_RUNS = 5

# ══════════════════════════════════════════════════════════════════════════
# Event helpers (reused from bench_118bus_multi_event.py)
# ══════════════════════════════════════════════════════════════════════════

def _discover_lines(network: Network) -> list[tuple[int, int]]:
    """Return (i, j) pairs for all lines in the admittance matrix."""
    G = np.array(network.G)
    B = np.array(network.B)
    nb = G.shape[0]
    lines = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9:
                lines.append((i, j))
    return lines


def _find_generator_buses(sim: Simulator) -> list[int]:
    """Find bus indices that have generator components."""
    gen_buses = []
    for bus_idx, comps in enumerate(sim.components):
        for comp in comps:
            if getattr(comp, "n_states", 0) >= 7 and not getattr(comp, "static", False):
                gen_buses.append(bus_idx)
                break
    return gen_buses


def add_multi_events(sim: Simulator, network: Network) -> list[dict]:
    """Add 12 sequential events to the simulator.

    Event schedule (spread over 10s):
      1. t=0.50s  Line outage (line #2)
      2. t=1.00s  Bus fault at bus 3 (G=+1.0)
      3. t=1.15s  Fault clearance at bus 3 (G=-1.0)
      4. t=2.00s  Mechanical power step on gen 0 (Pm+0.05)
      5. t=2.50s  Second line outage (line #4)
      6. t=3.00s  Bus fault at bus 5 (G=+1.0)
      7. t=3.10s  Fault clearance at bus 5 (G=-1.0)
      8. t=4.00s  Third line outage (line #6)
      9. t=5.00s  Bus fault at bus 2 (G=+1.5)
     10. t=5.20s  Fault clearance at bus 2 (G=-1.5)
     11. t=6.50s  Fourth line outage (line #8)
     12. t=8.00s  Mechanical power step on gen 0 (Pm-0.03)
    """
    lines = _discover_lines(network)
    nb = np.array(network.G).shape[0]
    gen_buses = _find_generator_buses(sim)
    events = []

    def _add_line_outage(line_idx, t):
        if line_idx < len(lines):
            i, j = lines[line_idx]
            sim.add_line_outage(i, j, T_event=t)
            events.append({"time": t, "type": "line-outage", "desc": f"Line {i}-{j} outage"})

    def _add_bus_fault(bus, g, t):
        bus = min(bus, nb - 1)
        sim.add_bus_short_circuit(bus, g_fault=g, b_fault=0.0, T_event=t)
        label = "Fault" if g > 0 else "Clear"
        events.append({"time": t, "type": "bus-fault", "desc": f"{label} at bus {bus} (G={g:+.1f})"})

    def _add_mech_step(gen_bus, delta_pm, t):
        if gen_bus < len(sim.components):
            sim.add_step_event(bus_idx=gen_bus, comp_idx=0, indices=[4], deltas=[delta_pm], T_event=t)
            events.append({"time": t, "type": "mech-step", "desc": f"Pm{delta_pm:+.2f} on gen at bus {gen_bus}"})

    _add_line_outage(2, 0.50)
    _add_bus_fault(3, +1.0, 1.00)
    _add_bus_fault(3, -1.0, 1.15)
    if gen_buses:
        _add_mech_step(gen_buses[0], +0.05, 2.00)
    _add_line_outage(4, 2.50)
    _add_bus_fault(5, +1.0, 3.00)
    _add_bus_fault(5, -1.0, 3.10)
    _add_line_outage(6, 4.00)
    _add_bus_fault(2, +1.5, 5.00)
    _add_bus_fault(2, -1.5, 5.20)
    _add_line_outage(8, 6.50)
    if gen_buses:
        _add_mech_step(gen_buses[0], -0.03, 8.00)

    return events


def _make_sim(network, solver="schur", iters=10, force_second=True):
    """Create a Simulator and add the standard multi-event schedule."""
    sim = Simulator(
        network, verbose=False,
        voltage_residual_solver=solver,
        multirate_iterations=iters,
        multirate_tol=1e-8,
        force_second_pass=force_second,
    )
    evts = add_multi_events(sim, network)
    return sim, evts


def _bench_sim(sim, ini_state, label):
    """Compile, warm up, and benchmark a simulator. Returns median time."""
    schedule = sim.prepare_events(DURATION, NUM_POINTS)
    run_jit = eqx.filter_jit(sim._run_scan)

    t0 = time.perf_counter()
    compiled = run_jit.lower(ini_state, *schedule, DURATION, NUM_POINTS).compile()
    compile_time = time.perf_counter() - t0
    print(f"  [{label}] Compile: {compile_time:.2f}s")

    # Warmup
    result = compiled(ini_state, *schedule, DURATION, NUM_POINTS)
    jax.block_until_ready(result[1])

    times_list = []
    for i in range(N_SPEED_RUNS):
        t0 = time.perf_counter()
        result = compiled(ini_state, *schedule, DURATION, NUM_POINTS)
        jax.block_until_ready(result[1])
        elapsed = time.perf_counter() - t0
        times_list.append(elapsed)
        print(f"    Run {i+1}: {elapsed:.6f}s")

    median = float(np.median(times_list))
    n_steps = NUM_POINTS - 1
    print(f"  [{label}] Median: {median:.6f}s  ({median/n_steps*1000:.3f}ms/step)")
    return median


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print(f"  Profiling {CASE}-bus, {DURATION}s, {NUM_POINTS} pts, 12 events")
print(f"  JAX backend: {jax.default_backend()}")
print("=" * 70)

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
print(f"\nBuild: {build_time:.2f}s")
print(f"Buses: {network.G.shape[0]}, State shape: {ini_state.shape}")

# Count components
comp_counts = {}
total_comps = 0
for bus_comps in network.components:
    for comp in bus_comps:
        name = type(comp).__name__
        comp_counts[name] = comp_counts.get(name, 0) + 1
        total_comps += 1
print(f"Components: {total_comps}")
for name, count in sorted(comp_counts.items()):
    print(f"  {name}: {count}")

# ── Full accuracy (10 multirate iterations, schur) ────────────────────
print(f"\n{'=' * 70}")
print("  A. Full accuracy: multirate_iterations=10, schur, force_second")
print(f"{'=' * 70}")
sim_full, evts = _make_sim(network, solver="schur", iters=10, force_second=True)
print(f"  Events scheduled: {len(evts)}")
for e in evts:
    print(f"    t={e['time']:.2f}s  {e['desc']}")
median_full = _bench_sim(sim_full, ini_state, "full-10iter")

# ── Single pass (1 iteration, schur) ─────────────────────────────────
print(f"\n{'=' * 70}")
print("  B. Single pass: multirate_iterations=1, schur")
print(f"{'=' * 70}")
sim_1iter, _ = _make_sim(network, solver="schur", iters=1, force_second=False)
median_1iter = _bench_sim(sim_1iter, ini_state, "1iter-schur")

# ── Single pass (1 iteration, newton) ────────────────────────────────
print(f"\n{'=' * 70}")
print("  C. Single pass: multirate_iterations=1, newton")
print(f"{'=' * 70}")
sim_newton, _ = _make_sim(network, solver="newton", iters=1, force_second=False)
median_newton = _bench_sim(sim_newton, ini_state, "1iter-newton")

# ── Micro-benchmarks ─────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("  Micro: voltage solve")
print(f"{'=' * 70}")

residual_s = VoltageResidual(
    network=network, solver="schur",
    schur_meta=sim_full.voltage_residual_schur_meta
    if hasattr(sim_full, "voltage_residual_schur_meta") else None,
)
residual_n = VoltageResidual(network=network, solver="newton")

solve_s = jax.jit(residual_s.solve)
solve_n = jax.jit(residual_n.solve)

# Warmup
solve_s(ini_state).block_until_ready()
solve_n(ini_state).block_until_ready()

N = 200
t0 = time.perf_counter()
for _ in range(N):
    solve_s(ini_state).block_until_ready()
schur_us = (time.perf_counter() - t0) / N * 1e6

t0 = time.perf_counter()
for _ in range(N):
    solve_n(ini_state).block_until_ready()
newton_us = (time.perf_counter() - t0) / N * 1e6

print(f"  Schur solve:  {schur_us:.0f} us/call")
print(f"  Newton solve: {newton_us:.0f} us/call")

print(f"\n{'=' * 70}")
print("  Micro: current calculations")
print(f"{'=' * 70}")

v_test = ini_state[:, 0, -2:]
calc_net = jax.jit(network.calculate_currents_network)
calc_cmp = jax.jit(network.calculate_currents_components)

calc_net(v_test)[0].block_until_ready()
calc_cmp(ini_state)[0].block_until_ready()

N = 500
t0 = time.perf_counter()
for _ in range(N):
    calc_net(v_test)[0].block_until_ready()
net_us = (time.perf_counter() - t0) / N * 1e6

t0 = time.perf_counter()
for _ in range(N):
    calc_cmp(ini_state)[0].block_until_ready()
cmp_us = (time.perf_counter() - t0) / N * 1e6

print(f"  Network currents:   {net_us:.0f} us/call")
print(f"  Component currents: {cmp_us:.0f} us/call")

# ── Summary ──────────────────────────────────────────────────────────
n_steps = NUM_POINTS - 1
pps = 4  # component_steps

print(f"\n{'=' * 70}")
print("  SUMMARY  (118-bus, 10s, 1000 steps, 12 events)")
print(f"{'=' * 70}")
print(f"  Full sim  (iters=10, schur):  {median_full:.6f}s  ({median_full/n_steps*1000:.3f}ms/step)")
print(f"  Fast sim  (iters=1,  schur):  {median_1iter:.6f}s  ({median_1iter/n_steps*1000:.3f}ms/step)")
print(f"  Fast sim  (iters=1, newton):  {median_newton:.6f}s  ({median_newton/n_steps*1000:.3f}ms/step)")
print(f"  Multirate overhead (10 vs 1): {median_full/median_1iter:.2f}x")
print(f"  Voltage solve: schur={schur_us:.0f}us, newton={newton_us:.0f}us")
print(f"  Currents: net={net_us:.0f}us, cmp={cmp_us:.0f}us")

# Estimate breakdown
total_vsolves_per_step = pps
v_cost = schur_us * 1e-6 * total_vsolves_per_step * n_steps
c_cost = (net_us + cmp_us) * 1e-6 * pps * n_steps
print(f"\n  Estimated costs (iters=1, schur):")
print(f"    V-solves in solve_currents: {v_cost:.4f}s ({v_cost/median_1iter*100:.0f}%)")
print(f"    Current calcs:              {c_cost:.4f}s ({c_cost/median_1iter*100:.0f}%)")
print(f"    Remaining (RK4 + overhead): {median_1iter - v_cost - c_cost:.4f}s")
