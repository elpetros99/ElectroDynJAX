#!/usr/bin/env python3
"""IEEE 118-bus transient benchmark: compare integrators against Assimulo IDA.

Compares RK4, SDIRK2, SDIRK3, and IMEX_ARK3 — each measured against the
Assimulo IDA DAE reference solver for:
  - Compilation time
  - Execution time (median of N_RUNS)
  - Accuracy: V_mag, V_ang, delta, omega  (MAE and MAX vs Assimulo)

Run::

    python benchmarks/bench_118bus_integrators.py
"""
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache_118_integ")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _simulate_with_rpnn,
)
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    build_sample_times,
    configure_simulator_event,
    run_assimulo,
    compute_assimulo_currents,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO

FIGDIR = Path(__file__).resolve().parent / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

CASE = "118"
DURATION = 10.0
NUM_POINTS = 401
EVENT_SPEC = {"type": "mechanical-step", "time": 1.0, "magnitude": 0.1}
GEN_MODEL = "transient"
VOLTAGE_SOLVER = "schur"
STEPS = 4
N_RUNS = 3

INTEGRATORS = ["rk4", "sdirk2", "sdirk3", "imex_ark3"]


# ── Per-integrator runner ─────────────────────────────────────────────────────

def run_single_integrator(integrator, loader, tag, times):
    """Build case, compile, run N_RUNS, return result dict."""
    net = loader()

    print(f"\n  Building case with {integrator.upper()}...")
    t0 = time.perf_counter()
    network, ini_state, pp_net, keep_buses, _ = build_case(
        net, duration=DURATION, num_points=NUM_POINTS,
        component_integrator=integrator,
        component_diffrax_solver="kvaerno5",
        rpnn_hidden=8, component_steps=STEPS,
        generator_model=GEN_MODEL,
    )
    build_time = time.perf_counter() - t0
    print(f"  Build time: {build_time:.1f}s")

    sc = np.array(network._component_subcycles)
    print(f"  Subcycle strategy: {network.subcycle_strategy}")
    print(f"  Subcycles range: [{sc.min()}, {sc.max()}]")

    sim = Simulator(network=network, voltage_residual_solver=VOLTAGE_SOLVER)
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, EVENT_SPEC, generator_model=GEN_MODEL,
    )

    prepared = {
        "case_tag": tag, "simulator": sim, "initial_state": ini_state,
        "pandapower_net": pp_net, "keep_buses": keep_buses,
        "event_type": event_type, "event_time": event_time,
        "event_time_requested": float(EVENT_SPEC["time"]),
        "event_payload": event_payload,
        "integrator": integrator, "component_diffrax_solver": "kvaerno5",
        "component_rtol": 1e-6, "component_atol": 1e-9,
        "rpnn_hidden": 8, "component_steps": STEPS,
        "voltage_residual_solver": VOLTAGE_SOLVER,
    }

    # Compile + first run
    print(f"  Compiling {integrator.upper()}...")
    t0 = time.perf_counter()
    rpnn_first = _simulate_with_rpnn(prepared, times, use_jit=True)
    first_total = time.perf_counter() - t0
    compile_t = rpnn_first["compile_time"]
    exec_first = rpnn_first["cpu_time"]
    print(f"    Compile: {compile_t:.1f}s, First exec: {exec_first:.3f}s")

    # Cached runs
    rpnn_wall = []
    rpnn_result = None
    for i in range(N_RUNS):
        r = _simulate_with_rpnn(prepared, times, use_jit=True)
        rpnn_wall.append(r["cpu_time"])
        if rpnn_result is None:
            rpnn_result = r
        print(f"    Run {i+1}: {r['cpu_time']:.3f}s")
    rpnn_med = float(np.median(rpnn_wall))
    print(f"    Median: {rpnn_med:.3f}s")

    return {
        "integrator": integrator,
        "compile_time": compile_t,
        "exec_time": rpnn_med,
        "build_time": build_time,
        "result": rpnn_result,
        "pp_net": pp_net,
        "keep_buses": keep_buses,
    }


# ── Accuracy computation vs Assimulo ──────────────────────────────────────────

def compute_accuracy_vs_assimulo(rpnn_result, assim_result, assimulo_inputs):
    """Compute accuracy metrics: RPNN integrator vs Assimulo IDA."""
    volt_rpnn = rpnn_result["voltages_full"]
    v_mag_a = assim_result["v_mag"].T if hasattr(assim_result["v_mag"], 'T') else np.array(assim_result["v_mag"]).T
    v_ang_a = assim_result["v_ang"].T if hasattr(assim_result["v_ang"], 'T') else np.array(assim_result["v_ang"]).T

    min_t = min(volt_rpnn.shape[0], v_mag_a.shape[0])
    min_b = min(volt_rpnn.shape[1], v_mag_a.shape[1])

    mag_diff = volt_rpnn[:min_t, :min_b, 0] - v_mag_a[:min_t, :min_b]
    ang_diff = np.arctan2(
        np.sin(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
        np.cos(volt_rpnn[:min_t, :min_b, 1] - v_ang_a[:min_t, :min_b]),
    )

    # Generator state comparison
    state_size = assimulo_inputs.state_size
    gen_buses = np.asarray(assimulo_inputs.gen_buses, dtype=int)
    assim_states = np.array(assim_result["states"]) if not isinstance(assim_result["states"], np.ndarray) else assim_result["states"]
    rpnn_states = rpnn_result["states_full"]
    gen_map = rpnn_result.get("generator_map", {})

    rpnn_d, rpnn_o, assim_d, assim_o = [], [], [], []
    for g_idx, bus_idx in enumerate(gen_buses.tolist()):
        comp_indices = gen_map.get(int(bus_idx))
        if not comp_indices:
            continue
        ci = int(comp_indices[0])
        rpnn_d.append(rpnn_states[:min_t, bus_idx, ci, 0])
        rpnn_o.append(rpnn_states[:min_t, bus_idx, ci, 1])
        assim_d.append(assim_states[g_idx * state_size, :min_t])
        assim_o.append(assim_states[g_idx * state_size + 1, :min_t])

    n_compare = len(rpnn_d)
    if n_compare > 0:
        delta_diff = np.array(rpnn_d).T - np.array(assim_d).T
        omega_diff = np.array(rpnn_o).T - np.array(assim_o).T
    else:
        delta_diff = omega_diff = np.zeros(1)

    # Current comparison
    currents_rpnn = rpnn_result["currents_network_full"]
    assim_currents = compute_assimulo_currents(assim_result, assimulo_inputs)
    c_rpnn = currents_rpnn[..., 0] + 1j * currents_rpnn[..., 1]
    c_assim = np.array(assim_currents.network)
    c_assim_c = c_assim[..., 0] + 1j * c_assim[..., 1]
    min_ct = min(c_rpnn.shape[0], c_assim_c.shape[0])
    min_cb = min(c_rpnn.shape[1], c_assim_c.shape[1])
    curr_mag_diff = np.abs(c_rpnn[:min_ct, :min_cb]) - np.abs(c_assim_c[:min_ct, :min_cb])

    return {
        "vmag_mae": float(np.mean(np.abs(mag_diff))),
        "vmag_max": float(np.max(np.abs(mag_diff))),
        "vang_mae": float(np.mean(np.abs(ang_diff))),
        "vang_max": float(np.max(np.abs(ang_diff))),
        "delta_mae": float(np.mean(np.abs(delta_diff))),
        "delta_max": float(np.max(np.abs(delta_diff))),
        "omega_mae": float(np.mean(np.abs(omega_diff))),
        "omega_max": float(np.max(np.abs(omega_diff))),
        "curr_mae": float(np.mean(np.abs(curr_mag_diff))),
        "curr_max": float(np.max(np.abs(curr_mag_diff))),
        "mag_diff": mag_diff,
        "ang_diff": ang_diff,
    }


# ── Figures ───────────────────────────────────────────────────────────────────

def make_figures(all_results, assim_result, assim_med, assimulo_inputs):
    """Publication-quality comparison figures."""
    n = len(all_results)
    colors = ["#2196F3", "#4CAF50", "#9C27B0", "#FF9800"][:n]
    styles = ["-", "--", "-.", ":"][:n]
    labels = [r["integrator"].upper().replace("_", "\n") for r in all_results]

    # ── Fig 6: Timing + Accuracy bars ──
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(
        "IEEE 118-Bus Transient: Integrator Comparison vs Assimulo IDA\n"
        "(Jacobian Eigenvalue Subcycles, Mechanical Step Event)",
        y=1.05, fontsize=10,
    )

    x = np.arange(n)
    compile_times = [r["compile_time"] for r in all_results]
    exec_times = [r["exec_time"] for r in all_results]

    # Compile time
    bars = axes[0].bar(x, compile_times, color=colors, edgecolor="black", lw=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("Time (s)")
    axes[0].set_title("JIT Compilation")
    for bar, val in zip(bars, compile_times):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f"{val:.1f}s", ha="center", va="bottom", fontsize=7)

    # Execution time
    exec_ms = [t * 1000 for t in exec_times]
    bars = axes[1].bar(x, exec_ms, color=colors, edgecolor="black", lw=0.5)
    if assim_med is not None:
        axes[1].axhline(assim_med * 1000, color="red", ls="--", lw=1.0,
                        label=f"Assimulo IDA ({assim_med*1000:.0f}ms)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("Time (ms)")
    axes[1].set_title("Execution (median)")
    axes[1].legend(fontsize=7)
    for bar, val in zip(bars, exec_ms):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                     f"{val:.0f}ms", ha="center", va="bottom", fontsize=7)

    # Accuracy: V_mag MAE + MAX vs Assimulo
    vmag_maes = [r["accuracy"]["vmag_mae"] for r in all_results]
    vmag_maxs = [r["accuracy"]["vmag_max"] for r in all_results]
    width = 0.35
    axes[2].bar(x - width/2, vmag_maes, width, color=colors, edgecolor="black",
                lw=0.5, label="MAE", alpha=0.8)
    axes[2].bar(x + width/2, vmag_maxs, width, color=colors, edgecolor="black",
                lw=0.5, label="MAX", alpha=0.5, hatch="//")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7)
    axes[2].set_ylabel("$|V|$ error vs Assimulo (p.u.)")
    axes[2].set_title("Voltage Accuracy vs Assimulo IDA")
    axes[2].legend(fontsize=7)
    axes[2].set_yscale("log")

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig6_118bus_integrator_comparison.pdf")
    fig.savefig(FIGDIR / "fig6_118bus_integrator_comparison.png")
    print(f"  Saved: {FIGDIR / 'fig6_118bus_integrator_comparison.pdf'}")
    plt.close(fig)

    # ── Fig 7: Voltage traces vs Assimulo ──
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.suptitle(
        "IEEE 118-Bus: Voltage Traces — All Integrators vs Assimulo IDA",
        y=1.02, fontsize=11,
    )

    # Assimulo reference traces
    v_mag_a = assim_result["v_mag"].T if hasattr(assim_result["v_mag"], 'T') else np.array(assim_result["v_mag"]).T
    v_ang_a = assim_result["v_ang"].T if hasattr(assim_result["v_ang"], 'T') else np.array(assim_result["v_ang"]).T
    t_assim = np.linspace(0, DURATION, v_mag_a.shape[0])

    for bi in range(min(2, v_mag_a.shape[1])):
        col = bi
        # Assimulo reference (black, thick)
        axes[0, col].plot(t_assim, v_mag_a[:, bi], "k-", lw=1.5,
                          alpha=0.6, label="Assimulo IDA")
        axes[1, col].plot(t_assim, np.rad2deg(v_ang_a[:, bi]), "k-", lw=1.5,
                          alpha=0.6)

        # Each integrator
        for ri, r in enumerate(all_results):
            volt = r["result"]["voltages_full"]
            t_rpnn = np.linspace(0, DURATION, volt.shape[0])
            axes[0, col].plot(t_rpnn, volt[:, bi, 0], styles[ri],
                              color=colors[ri], lw=0.8,
                              label=r["integrator"].upper() if bi == 0 else None)
            axes[1, col].plot(t_rpnn, np.rad2deg(volt[:, bi, 1]), styles[ri],
                              color=colors[ri], lw=0.8)

        axes[0, col].set_ylabel("$|V|$ (p.u.)" if col == 0 else "")
        axes[0, col].set_title(f"Bus {bi}")
        axes[1, col].set_ylabel("Angle (deg)" if col == 0 else "")
        axes[1, col].set_xlabel("Time (s)")

    axes[0, 0].legend(loc="best", fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig7_118bus_voltage_traces.pdf")
    fig.savefig(FIGDIR / "fig7_118bus_voltage_traces.png")
    print(f"  Saved: {FIGDIR / 'fig7_118bus_voltage_traces.pdf'}")
    plt.close(fig)

    # ── Fig 8: Error evolution vs Assimulo ──
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    fig.suptitle("IEEE 118-Bus: Error vs Assimulo IDA Over Time", y=1.02)

    for ri, r in enumerate(all_results):
        trace = r["accuracy"]["mag_diff"]
        t_rpnn = np.linspace(0, DURATION, trace.shape[0])
        mean_err = np.mean(np.abs(trace), axis=1)
        max_err = np.max(np.abs(trace), axis=1)
        ax1.semilogy(t_rpnn, mean_err + 1e-16, styles[ri], color=colors[ri],
                     lw=0.9, label=r["integrator"].upper())
        ax2.semilogy(t_rpnn, max_err + 1e-16, styles[ri], color=colors[ri],
                     lw=0.9, label=r["integrator"].upper())

    ax1.axvline(EVENT_SPEC["time"], color="gray", ls=":", lw=0.7, alpha=0.5,
                label="Event")
    ax2.axvline(EVENT_SPEC["time"], color="gray", ls=":", lw=0.7, alpha=0.5)

    ax1.set_ylabel("Mean $|\\Delta V|$ vs Assimulo (p.u.)")
    ax1.legend(loc="best", fontsize=7, ncol=3)
    ax1.set_title("Mean Voltage Magnitude Error Across All Buses")

    ax2.set_ylabel("Max $|\\Delta V|$ vs Assimulo (p.u.)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="best", fontsize=7, ncol=3)
    ax2.set_title("Maximum Voltage Magnitude Error Across All Buses")

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig8_118bus_error_evolution.pdf")
    fig.savefig(FIGDIR / "fig8_118bus_error_evolution.png")
    print(f"  Saved: {FIGDIR / 'fig8_118bus_error_evolution.pdf'}")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    total_t0 = time.perf_counter()

    print("=" * 76)
    print(f"  IEEE {CASE}-BUS TRANSIENT: ALL INTEGRATORS vs ASSIMULO IDA")
    print(f"  Integrators: {', '.join(i.upper() for i in INTEGRATORS)}")
    print(f"  {DURATION}s, {NUM_POINTS} pts, Pm+{EVENT_SPEC['magnitude']}"
          f" at t={EVENT_SPEC['time']}s")
    print(f"  Subcycle strategy: jacobian (eigenvalue heuristic)")
    print(f"  Assimulo IDA available: {_HAVE_ASSIMULO}")
    print("=" * 76)

    loader, tag = _resolve_case_loader(CASE)
    times = build_sample_times(DURATION, NUM_POINTS, [EVENT_SPEC["time"]])

    # ── Assimulo IDA reference ────────────────────────────────────────────────
    print("\n  [Assimulo IDA Reference]")
    # Build a reference network just for Assimulo inputs
    net_ref = loader()
    network_ref, ini_ref, pp_net_ref, keep_buses_ref, _diag = build_case(
        net_ref, duration=DURATION, num_points=NUM_POINTS,
        component_integrator="rk4", generator_model=GEN_MODEL,
        rpnn_hidden=8, component_steps=STEPS,
    )
    sim_ref = Simulator(network=network_ref, voltage_residual_solver=VOLTAGE_SOLVER)
    event_type_ref, event_time_ref, event_payload_ref = configure_simulator_event(
        sim_ref, keep_buses_ref, EVENT_SPEC, generator_model=GEN_MODEL,
    )
    assimulo_inputs = build_assimulo_inputs(
        pp_net_ref, keep_buses_ref, generator_model=GEN_MODEL,
    )

    print("  Warmup...")
    _ = run_assimulo(assimulo_inputs, times, event_type_ref, event_time_ref,
                     event_payload_ref, atol=1e-9, rtol=1e-9)

    assim_wall = []
    assim_result = None
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        r = run_assimulo(assimulo_inputs, times, event_type_ref, event_time_ref,
                         event_payload_ref, atol=1e-9, rtol=1e-9)
        elapsed = time.perf_counter() - t0
        assim_wall.append(elapsed)
        if assim_result is None:
            assim_result = r
        print(f"    Run {i+1}: {elapsed:.3f}s")
    assim_med = float(np.median(assim_wall))
    print(f"    Median: {assim_med:.3f}s")

    # ── Run each integrator ───────────────────────────────────────────────────
    all_results = []
    for integrator in INTEGRATORS:
        print(f"\n{'─'*60}")
        print(f"  INTEGRATOR: {integrator.upper()}")
        print(f"{'─'*60}")
        r = run_single_integrator(integrator, loader, tag, times)

        accuracy = compute_accuracy_vs_assimulo(
            r["result"], assim_result, assimulo_inputs,
        )
        r["accuracy"] = accuracy
        all_results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*76}")
    print(f"  RESULTS: IEEE {CASE}-BUS — ALL INTEGRATORS vs ASSIMULO IDA")
    print(f"  Pm+{EVENT_SPEC['magnitude']} at t={EVENT_SPEC['time']}s,"
          f"  {DURATION}s duration, {NUM_POINTS} pts")
    print(f"{'='*76}")
    print(f"  Assimulo IDA median: {assim_med:.3f}s")
    print()
    print(f"  {'Integrator':>12} {'Compile':>8} {'Exec':>8}"
          f" {'V_mag MAE':>11} {'V_mag MAX':>11}"
          f" {'V_ang MAE':>11} {'V_ang MAX':>11}"
          f" {'delta MAE':>11} {'omega MAE':>11}"
          f" {'Speedup':>8}")
    print(f"  {'─'*12} {'─'*8} {'─'*8}"
          f" {'─'*11} {'─'*11}"
          f" {'─'*11} {'─'*11}"
          f" {'─'*11} {'─'*11}"
          f" {'─'*8}")

    for r in all_results:
        a = r["accuracy"]
        speedup = assim_med / r["exec_time"] if r["exec_time"] > 0 else 0
        print(f"  {r['integrator'].upper():>12}"
              f" {r['compile_time']:7.1f}s {r['exec_time']*1000:7.0f}ms"
              f" {a['vmag_mae']:11.2e} {a['vmag_max']:11.2e}"
              f" {a['vang_mae']:11.2e} {a['vang_max']:11.2e}"
              f" {a['delta_mae']:11.2e} {a['omega_mae']:11.2e}"
              f" {speedup:7.1f}x")

    # Newton diagnostics
    for r in all_results:
        nit = r["result"].get("newton_iterations_full", np.array([]))
        if len(nit):
            print(f"    {r['integrator'].upper()}: Newton avg={np.mean(nit):.1f}"
                  f"  max={np.max(nit)}")

    # ── LaTeX table ───────────────────────────────────────────────────────────
    print(f"\n{'='*76}")
    print("  LaTeX Table:")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{IEEE 118-bus integrator comparison vs Assimulo IDA"
          " (Jacobian subcycles)}")
    print("\\begin{tabular}{lcccccc}")
    print("\\hline")
    print("Integrator & Compile & Execute & $|V|$ MAE & $|V|$ MAX"
          " & $\\delta$ MAE & Speedup \\\\")
    print("\\hline")
    for r in all_results:
        a = r["accuracy"]
        sp = assim_med / r["exec_time"] if r["exec_time"] > 0 else 0
        print(f"{r['integrator'].upper()} & {r['compile_time']:.1f}s"
              f" & {r['exec_time']*1000:.0f}ms"
              f" & {a['vmag_mae']:.2e} & {a['vmag_max']:.2e}"
              f" & {a['delta_mae']:.2e} & {sp:.1f}$\\times$ \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")

    # ── Generate figures ──────────────────────────────────────────────────────
    print(f"\n  Generating publication figures...")
    make_figures(all_results, assim_result, assim_med, assimulo_inputs)

    total_time = time.perf_counter() - total_t0
    print(f"\n{'='*76}")
    print(f"  TOTAL BENCHMARK TIME: {total_time:.1f}s")
    print(f"  Figures saved to: {FIGDIR}")
    print(f"{'='*76}")


if __name__ == "__main__":
    main()
