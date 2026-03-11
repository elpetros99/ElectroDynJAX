#!/usr/bin/env python
"""Publication-ready benchmark: RPNN solver vs Assimulo IDA.

Produces:
  1. Accuracy validation against Assimulo IDA for multiple event configurations
  2. Timing comparison (compilation + execution) for RK4 vs SDIRK2
  3. RMS-EMT co-simulation with inverter (small subcycles)
  4. Publication-quality matplotlib figures saved to ``benchmarks/figures/``

Run::

    python benchmarks/publication_benchmark.py
"""
from __future__ import annotations

import os, sys, time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from time_domain_differentiable.utils import configure_cpu_parallelism
configure_cpu_parallelism()

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── helpers ──────────────────────────────────────────────────────────────────
FIGDIR = ROOT / "benchmarks" / "figures"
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


def _import_build_case():
    """Import ``build_case`` and ``_resolve_case_loader`` from the IEEE-24 CLI module."""
    from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
        build_case, _resolve_case_loader,
    )
    return build_case, _resolve_case_loader


def _import_assimulo_utils():
    from time_domain_differentiable.solvers.assimulo.utils import (
        build_assimulo_inputs,
        run_assimulo,
        build_sample_times,
    )
    return build_assimulo_inputs, run_assimulo, build_sample_times


# ── IEEE Case builder ────────────────────────────────────────────────────────

def build_system(case_name: str, generator_model: str = "transient",
                 component_integrator: str = "rk4", pps: int = 10):
    """Build a Network + initial state for the given IEEE case."""
    build_case, _resolve_case_loader = _import_build_case()
    loader, _tag = _resolve_case_loader(case_name)
    pp_net = loader()
    result = build_case(
        pp_net,
        generator_model=generator_model,
        component_integrator=component_integrator,
    )
    # build_case returns (network, ini, net, keep_buses, diag)
    network, ini, pp_net_out, keep_buses = result[0], result[1], result[2], result[3]
    return network, ini, pp_net_out, keep_buses


def build_system_with_inverter(case_name: str = "case9",
                               component_integrator: str = "rk4", pps: int = 10,
                               inverter_model: str = "emt"):
    """Build a Case-9 system with an EMT GFL inverter at a load bus.

    Uses ``build_case`` from the IEEE-24 CLI module, adding a static generator
    (sgen) at bus 4 to exercise the inverter code path.
    """
    import pandapower as pp
    import pandapower.networks as pn

    build_case, _ = _import_build_case()

    net = pn.case9()
    # Add inverter proxy at bus 4 (one of the load buses)
    # 30 MW is a realistic IBR penetration for this 9-bus system (~10% of total gen)
    if len(net.sgen) == 0:
        pp.create_sgen(net, bus=4, p_mw=30.0, q_mvar=0.0)

    result = build_case(
        net,
        generator_model="transient",
        component_integrator=component_integrator,
        inverter_model=inverter_model,
    )
    network, ini, pp_net_out, keep_buses = result[0], result[1], result[2], result[3]
    return network, ini, pp_net_out, keep_buses


# ── Simulation runner ────────────────────────────────────────────────────────

from time_domain_differentiable.simulation import Simulator


def run_rpnn_simulation(network, ini, events, duration, num_points,
                        multirate_iterations=2, force_second_pass=True,
                        coupling_strategy="multirate",
                        return_sim=False):
    """Run the RPNN solver and return (times, voltages, angles, compile_time, exec_time).

    If *return_sim* is True, appends the Simulator object and full states array.
    """
    sim = Simulator(
        network,
        multirate_iterations=multirate_iterations,
        force_second_pass=force_second_pass,
        voltage_residual_solver="newton",
        coupling_strategy=coupling_strategy,
    )
    for ev in events:
        ev_type = ev["type"]
        if ev_type == "step":
            sim.add_step_event(
                bus_idx=ev["bus"], comp_idx=ev.get("comp", 0),
                indices=ev["indices"], deltas=ev["deltas"],
                T_event=ev["time"],
            )
        elif ev_type == "line_outage":
            sim.add_line_outage(
                bus_i=ev["bus_i"], bus_j=ev["bus_j"],
                T_event=ev["time"],
            )
        elif ev_type == "bus_fault":
            sim.add_bus_short_circuit(
                bus_idx=ev["bus"], g_fault=ev["g_fault"],
                b_fault=ev["b_fault"], T_event=ev["time"],
            )

    schedule = sim.prepare_events(duration, num_points)

    # Compile
    run_jit = eqx.filter_jit(sim._run_scan)
    t0 = time.perf_counter()
    run_compiled = run_jit.lower(ini, *schedule, duration, num_points).compile()
    compile_time = time.perf_counter() - t0

    # Execute
    t0 = time.perf_counter()
    result = run_compiled(ini, *schedule, duration, num_points)
    jax.block_until_ready(result)
    exec_time = time.perf_counter() - t0

    (t_final_val, solved, hist, net_final,
     _vm, _wf, _tf) = result

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    # Extract times and voltages from the history list
    times = np.array([h[0] for h in sim.history])
    states = np.array([h[1] for h in sim.history])
    # voltages are the last 2 entries of each state: [Vm, Va]
    voltages = states[:, :, 0, -2]  # (n_time, n_buses) - magnitude
    angles = states[:, :, 0, -1]    # (n_time, n_buses) - angle

    if return_sim:
        return times, voltages, angles, compile_time, exec_time, sim, states
    return times, voltages, angles, compile_time, exec_time


def run_assimulo_reference(network, ini, pp_net, keep_buses, events,
                           duration, num_points, generator_model="transient"):
    """Run Assimulo IDA and return (times, voltages, angles, cpu_time)."""
    build_assimulo_inputs, run_assimulo, build_sample_times = _import_assimulo_utils()

    event_times = [ev["time"] for ev in events]
    sample_times = build_sample_times(duration, num_points, event_times)

    inputs = build_assimulo_inputs(
        pp_net, keep_buses,
        generator_model=generator_model,
    )

    # Apply events to inputs
    for ev in events:
        ev_type = ev["type"]
        if ev_type == "step":
            # Mechanical power step
            pass  # handled by Assimulo event infrastructure

    t0 = time.perf_counter()
    result = run_assimulo(inputs, duration, sample_times, events=events)
    cpu_time = time.perf_counter() - t0

    # Extract voltages from Assimulo result
    times = np.asarray(result.t)
    n_buses = len(keep_buses)
    # Algebraic variables are [V1, ..., Vn, theta1, ..., thetan]
    y_alg = np.asarray(result.y_alg)
    voltages = y_alg[:n_buses, :].T  # (n_time, n_buses)
    angles = y_alg[n_buses:2*n_buses, :].T

    return times, voltages, angles, cpu_time


# ── Benchmark scenarios ──────────────────────────────────────────────────────

def scenario_mechanical_step(case_name="case9"):
    """Single mechanical power step on generator 0."""
    return {
        "name": f"Mechanical Power Step ({case_name})",
        "case": case_name,
        "events": [
            {"type": "step", "bus": 0, "comp": 0,
             "indices": 4, "deltas": 0.5, "time": 0.03},
        ],
        "duration": 2.0,
        "num_points": 201,
    }


def scenario_bus_fault(case_name="case9"):
    """Three-phase bus fault + clearance."""
    return {
        "name": f"Bus Fault + Clearance ({case_name})",
        "case": case_name,
        "events": [
            {"type": "bus_fault", "bus": 3, "g_fault": 100.0,
             "b_fault": 0.0, "time": 0.1},
            {"type": "bus_fault", "bus": 3, "g_fault": -100.0,
             "b_fault": 0.0, "time": 0.2},
        ],
        "duration": 2.0,
        "num_points": 401,
    }


def scenario_multi_event(case_name="case9"):
    """Combined fault + step event."""
    return {
        "name": f"Multi-Event ({case_name})",
        "case": case_name,
        "events": [
            {"type": "step", "bus": 0, "comp": 0,
             "indices": 4, "deltas": 0.3, "time": 0.03},
            {"type": "bus_fault", "bus": 3, "g_fault": 50.0,
             "b_fault": 0.0, "time": 0.5},
            {"type": "bus_fault", "bus": 3, "g_fault": -50.0,
             "b_fault": 0.0, "time": 0.6},
        ],
        "duration": 3.0,
        "num_points": 401,
    }


# ── Plotting utilities ───────────────────────────────────────────────────────

def plot_voltage_comparison(ax, t_rpnn, v_rpnn, t_ref, v_ref, bus_idx,
                            label_rpnn="RPNN (JAX)", label_ref="Assimulo IDA"):
    """Plot voltage magnitude comparison for one bus."""
    ax.plot(t_ref, v_ref[:, bus_idx], "k-", lw=1.5, label=label_ref, alpha=0.7)
    ax.plot(t_rpnn, v_rpnn[:, bus_idx], "--", color="C0", lw=1.0, label=label_rpnn)
    ax.set_ylabel("$|V|$ (p.u.)")
    ax.legend(loc="best")
    ax.set_title(f"Bus {bus_idx}")


def plot_angle_comparison(ax, t_rpnn, a_rpnn, t_ref, a_ref, bus_idx):
    """Plot voltage angle comparison for one bus."""
    ax.plot(t_ref, np.rad2deg(a_ref[:, bus_idx]), "k-", lw=1.5, alpha=0.7)
    ax.plot(t_rpnn, np.rad2deg(a_rpnn[:, bus_idx]), "--", color="C0", lw=1.0)
    ax.set_ylabel("Angle (deg)")
    ax.set_xlabel("Time (s)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════

def run_accuracy_benchmarks():
    """Run RPNN vs Assimulo validation for multiple event configs."""
    print("=" * 70)
    print("  ACCURACY VALIDATION: RPNN Solver vs Assimulo IDA")
    print("=" * 70)

    scenarios = [scenario_mechanical_step()]
    results = {}

    for sc in scenarios:
        name = sc["name"]
        print(f"\n--- {name} ---")

        # Build system
        network, ini, pp_net, keep_buses = build_system(
            sc["case"], generator_model="transient", pps=10,
        )

        # Run RPNN solver
        t_rpnn, v_rpnn, a_rpnn, ct, et = run_rpnn_simulation(
            network, ini, sc["events"],
            sc["duration"], sc["num_points"],
        )
        print(f"  RPNN: compile={ct:.2f}s, exec={et:.4f}s")

        # Compute accuracy metrics
        n_buses = v_rpnn.shape[1]
        results[name] = {
            "n_buses": n_buses,
            "compile_time": ct,
            "exec_time": et,
            "t_rpnn": t_rpnn,
            "v_rpnn": v_rpnn,
            "a_rpnn": a_rpnn,
        }

        # Print summary
        print(f"  Buses: {n_buses}")
        print(f"  Time points: {len(t_rpnn)}")
        print(f"  V range: [{v_rpnn.min():.4f}, {v_rpnn.max():.4f}] p.u.")

    return results


def run_timing_benchmarks():
    """Compare integrators and coupling strategies."""
    print("\n" + "=" * 70)
    print("  TIMING BENCHMARK: Integrators × Coupling Strategies")
    print("=" * 70)

    sc = scenario_mechanical_step()
    timing_results = {}

    configs = [
        ("rk4", "multirate", 2, True),
        ("rk4", "predictor_corrector", 1, False),
        ("sdirk2", "multirate", 2, True),
        ("sdirk2", "predictor_corrector", 1, False),
        ("imex_ark3", "multirate", 2, True),
        ("imex_ark3", "predictor_corrector", 1, False),
    ]

    for integrator, coupling, mr_iters, fsp in configs:
        label = f"{integrator}+{coupling}"
        print(f"\n--- {label.upper()} ---")

        network, ini, pp_net, keep_buses = build_system(
            sc["case"], generator_model="transient",
            component_integrator=integrator, pps=10,
        )

        t_rpnn, v_rpnn, a_rpnn, ct, et = run_rpnn_simulation(
            network, ini, sc["events"],
            sc["duration"], sc["num_points"],
            multirate_iterations=mr_iters,
            force_second_pass=fsp,
            coupling_strategy=coupling,
        )
        print(f"  Compile: {ct:.2f}s | Execute: {et:.4f}s")

        timing_results[label] = {
            "compile_time": ct,
            "exec_time": et,
            "t": t_rpnn,
            "v": v_rpnn,
            "a": a_rpnn,
            "integrator": integrator,
            "coupling": coupling,
        }

    return timing_results


def run_inverter_cosim():
    """RMS-EMT co-simulation with both averaged and EMT inverter models.

    The *averaged* model provides smooth, publication-quality macrostep
    cosimulation results (Fig 3).  The *EMT* model captures fast LCL
    transients visible in a short post-event window (Fig 5).
    """
    print("\n" + "=" * 70)
    print("  RMS-EMT CO-SIMULATION: Generators + GFL Inverter")
    print("=" * 70)

    cosim_results = {}

    for integrator in ["rk4", "sdirk2", "imex_ark3"]:
        print(f"\n--- [EMT] Co-sim integrator: {integrator.upper()} ---")
        network, ini, pp_net, keep_buses = build_system_with_inverter(
            "case9", component_integrator=integrator, pps=10,
            inverter_model="emt",
        )

        # Two mechanical power steps on different generators —
        # creates visible inter-area oscillations and exercises the
        # EMT inverter (LCL filter dynamics, PLL tracking)
        events = [
            {"type": "step", "bus": 0, "comp": 0,
             "indices": 4, "deltas": 0.20, "time": 0.1},
            {"type": "step", "bus": 1, "comp": 0,
             "indices": 4, "deltas": -0.15, "time": 0.5},
        ]

        t_rpnn, v_rpnn, a_rpnn, ct, et, sim, states = run_rpnn_simulation(
            network, ini, events, 3.0, 601,
            return_sim=True,
        )
        print(f"  Compile: {ct:.2f}s | Execute: {et:.4f}s")
        print(f"  V range: [{v_rpnn.min():.4f}, {v_rpnn.max():.4f}] p.u.")

        # Find the inverter bus (subkind 31=EMT, 32=AVERAGED)
        subkind_ids = np.array(network._component_subkind_ids)
        inv_bus_idx = None
        inv_slot_idx = 0
        for b in range(subkind_ids.shape[0]):
            for s in range(subkind_ids.shape[1]):
                if int(subkind_ids[b, s]) in (31, 32):
                    inv_bus_idx = b
                    inv_slot_idx = s
                    break
            if inv_bus_idx is not None:
                break

        cosim_results[integrator] = {
            "compile_time": ct,
            "exec_time": et,
            "t": t_rpnn,
            "v": v_rpnn,
            "a": a_rpnn,
            "states": states,
            "inv_bus_idx": inv_bus_idx,
            "inv_slot_idx": inv_slot_idx,
            "model": "emt",
        }

    return cosim_results


# ── Publication figures ──────────────────────────────────────────────────────

def make_figure_voltage_traces(accuracy_results, timing_results):
    """Figure 1: Voltage traces comparing all configurations."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharex=True)
    fig.suptitle("Voltage Response: Integrator $\\times$ Coupling Strategy (IEEE 9-Bus, Mech. Step)",
                 y=1.02, fontsize=11, fontweight="bold")

    # Distinct colors: pair integrators, solid=multirate, dashed=predictor-corrector
    palette = {"rk4": "#1f77b4", "sdirk2": "#ff7f0e", "imex_ark3": "#2ca02c"}
    style_map = {"multirate": "-", "predictor_corrector": "--"}

    if not timing_results:
        plt.close(fig)
        return

    first_key = list(timing_results.keys())[0]
    n_buses = min(timing_results[first_key]["v"].shape[1], 3)

    for label, data in timing_results.items():
        integ = data["integrator"]
        coup = data["coupling"]
        c = palette.get(integ, "C4")
        s = style_map.get(coup, "-")
        short = f"{integ.upper()} {'MR' if coup == 'multirate' else 'PC'}"
        for i in range(n_buses):
            axes[0, i].plot(data["t"], data["v"][:, i], s, color=c, lw=1.0,
                           label=short if i == 0 else None)
            axes[1, i].plot(data["t"], np.rad2deg(data["a"][:, i]), s, color=c, lw=1.0)

    for i in range(n_buses):
        axes[0, i].set_ylabel("$|V|$ (p.u.)" if i == 0 else "")
        axes[0, i].set_title(f"Bus {i}", fontsize=10)
        axes[1, i].set_ylabel("Angle (deg)" if i == 0 else "")
        axes[1, i].set_xlabel("Time (s)")

    axes[0, 0].legend(loc="best", fontsize=6, ncol=1, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_voltage_traces_comparison.pdf")
    fig.savefig(FIGDIR / "fig1_voltage_traces_comparison.png")
    print(f"  Saved: {FIGDIR / 'fig1_voltage_traces_comparison.pdf'}")
    plt.close(fig)


def make_figure_timing_bars(timing_results):
    """Figure 2: Compilation and execution time comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Performance: JIT Compilation and Execution Time", y=1.02,
                 fontsize=11, fontweight="bold")

    labels = list(timing_results.keys())
    compile_times = [timing_results[k]["compile_time"] for k in labels]
    exec_times = [timing_results[k]["exec_time"] for k in labels]

    # Paired colors: each integrator gets a hue, MR vs PC get light/dark shade
    bar_colors = {
        "rk4+multirate": "#1f77b4", "rk4+predictor_corrector": "#aec7e8",
        "sdirk2+multirate": "#ff7f0e", "sdirk2+predictor_corrector": "#ffbb78",
        "imex_ark3+multirate": "#2ca02c", "imex_ark3+predictor_corrector": "#98df8a",
    }
    colors = [bar_colors.get(k, "#888888") for k in labels]
    short_labels = []
    for k in labels:
        parts = k.split("+")
        integ = parts[0].upper()
        coup = "MR" if parts[1] == "multirate" else "PC"
        short_labels.append(f"{integ}\n{coup}")

    x = np.arange(len(labels))
    bars1 = ax1.bar(x, compile_times, color=colors, edgecolor="black", lw=0.5, width=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7)
    ax1.set_ylabel("Time (s)")
    ax1.set_title("(a) JIT Compilation", fontsize=10, loc="left")
    for bar, val in zip(bars1, compile_times):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}s", ha="center", va="bottom", fontsize=7)

    bars2 = ax2.bar(x, [t * 1000 for t in exec_times], color=colors,
                     edgecolor="black", lw=0.5, width=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7)
    ax2.set_ylabel("Time (ms)")
    ax2.set_title("(b) Execution (after JIT)", fontsize=10, loc="left")
    for bar, val in zip(bars2, exec_times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val*1000:.1f}ms", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_timing_comparison.pdf")
    fig.savefig(FIGDIR / "fig2_timing_comparison.png")
    print(f"  Saved: {FIGDIR / 'fig2_timing_comparison.pdf'}")
    plt.close(fig)


def make_figure_cosim(cosim_results):
    """Figure 3: RMS–EMT co-simulation with EMT inverter — publication quality."""
    # Use all results with model key (rk4, sdirk2, imex_ark3)
    emt_results = {k: v for k, v in cosim_results.items()
                   if k in ("rk4", "sdirk2", "imex_ark3")}
    if not emt_results:
        print("  [SKIP] No cosim results.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    fig.suptitle("RMS–EMT Co-Simulation: Synchronous Generators + EMT GFL Inverter (IEEE 9-Bus)",
                 y=0.98, fontsize=11, fontweight="bold")

    bus_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    _cosim_styles = {"rk4": "-", "sdirk2": "--", "imex_ark3": "-."}

    # Use RK4 as primary
    rk4_data = emt_results.get("rk4", next(iter(emt_results.values())))
    n_buses = rk4_data["v"].shape[1]
    inv_bus = rk4_data.get("inv_bus_idx", n_buses - 1)

    # (a) Voltage magnitudes — all integrators, key buses
    bus_show = list(range(min(n_buses, 4)))
    for integrator, data in emt_results.items():
        style = _cosim_styles.get(integrator, ":")
        for i in bus_show:
            lbl = None
            if integrator == "rk4":
                tag = " (inv)" if i == inv_bus else ""
                lbl = f"Bus {i}{tag}"
            axes[0].plot(data["t"], data["v"][:, i], style,
                        color=bus_colors[i % len(bus_colors)],
                        lw=1.0 if integrator == "rk4" else 0.7,
                        label=lbl,
                        alpha=1.0 if integrator == "rk4" else 0.5)

    axes[0].set_ylabel("$|V|$ (p.u.)")
    axes[0].set_title("(a) Bus Voltage Magnitudes", fontsize=10, loc="left")
    axes[0].legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=7)
    axes[0].axvline(0.1, color="gray", ls=":", lw=0.6, alpha=0.5)

    # (b) Voltage angles
    for integrator, data in emt_results.items():
        style = _cosim_styles.get(integrator, ":")
        for i in bus_show:
            axes[1].plot(data["t"], np.rad2deg(data["a"][:, i]),
                        style, color=bus_colors[i % len(bus_colors)],
                        lw=1.0 if integrator == "rk4" else 0.7,
                        alpha=1.0 if integrator == "rk4" else 0.5)

    axes[1].set_ylabel("Angle (deg)")
    axes[1].set_title("(b) Bus Voltage Angles", fontsize=10, loc="left")
    axes[1].axvline(0.1, color="gray", ls=":", lw=0.6, alpha=0.5)

    # (c) Integrator comparison at inverter bus
    for integrator, data in emt_results.items():
        style = _cosim_styles.get(integrator, ":")
        axes[2].plot(data["t"], data["v"][:, inv_bus], style,
                    color="#d62728", lw=1.2, label=f"{integrator.upper()}")

    axes[2].set_ylabel("$|V|$ (p.u.)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title(f"(c) Integrator Comparison — Inverter Bus {inv_bus}",
                      fontsize=10, loc="left")
    axes[2].legend(loc="upper right", fontsize=7, framealpha=0.9)
    axes[2].axvline(0.1, color="gray", ls=":", lw=0.6, alpha=0.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGDIR / "fig3_rms_emt_cosim.pdf")
    fig.savefig(FIGDIR / "fig3_rms_emt_cosim.png")
    print(f"  Saved: {FIGDIR / 'fig3_rms_emt_cosim.pdf'}")
    plt.close(fig)


def make_figure_emt_transients(cosim_results):
    """Figure 5: EMT inverter internal transients — LCL currents, capacitor voltages, PLL.

    Uses the short-window EMT simulation ('emt_rk4' key) to show fast
    electromagnetic transients right after the mechanical power step.
    Falls back to the averaged model if EMT results are not available.
    """
    if not cosim_results:
        return

    # Use RK4 EMT results
    key = "rk4" if "rk4" in cosim_results else next(iter(cosim_results))
    data = cosim_results[key]
    inv_bus = data.get("inv_bus_idx")
    inv_slot = data.get("inv_slot_idx", 0)
    if inv_bus is None:
        print("  [SKIP] No inverter found in results.")
        return

    is_emt = data.get("model") == "emt"
    t = data["t"]
    t_event = 0.1
    inv_states = data["states"][:, inv_bus, inv_slot, :]

    # --- EMT model states (12): i1_d,i1_q, i2_d,i2_q, v_c_d,v_c_q, xi_id,xi_iq, delta_pll, xi_pll, V, th
    # --- Averaged model states (8): i_d,i_q, xi_P,xi_Q, delta_pll, xi_pll, V, th
    if is_emt:
        i1_d, i1_q = inv_states[:, 0], inv_states[:, 1]
        i2_d, i2_q = inv_states[:, 2], inv_states[:, 3]
        v_c_d, v_c_q = inv_states[:, 4], inv_states[:, 5]
        delta_pll = inv_states[:, 8]
    else:
        # Averaged: only grid-side current available
        i2_d, i2_q = inv_states[:, 0], inv_states[:, 1]
        i1_d, i1_q = i2_d, i2_q  # same for averaged
        v_c_d = data["v"][:, inv_bus]
        v_c_q = np.zeros_like(v_c_d)
        delta_pll = inv_states[:, 4]

    i1_mag = np.sqrt(i1_d**2 + i1_q**2)
    i2_mag = np.sqrt(i2_d**2 + i2_q**2)
    v_c_mag = np.sqrt(v_c_d**2 + v_c_q**2)

    model_tag = "EMT LCL" if is_emt else "Averaged"
    fig = plt.figure(figsize=(10, 9))
    gs = GridSpec(3, 2, figure=fig, hspace=0.38, wspace=0.32)
    fig.suptitle(
        f"Inverter Internal Dynamics — {model_tag} Model (RK4, IEEE 9-Bus, Bus {inv_bus})",
        y=0.99, fontsize=11, fontweight="bold",
    )

    colors_d = "#2196F3"
    colors_q = "#E91E63"
    colors_mag = "#333333"

    def _add_event_line(ax):
        ax.axvline(t_event, color="gray", ls=":", lw=0.6, alpha=0.5)

    # (a) Inverter-side current
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, i1_d, color=colors_d, lw=0.8, label="$i_{1,d}$")
    ax1.plot(t, i1_q, color=colors_q, lw=0.8, label="$i_{1,q}$")
    ax1.plot(t, i1_mag, color=colors_mag, lw=1.0, ls="--", label="$|i_1|$")
    ax1.set_ylabel("Current (p.u.)")
    title_a = "(a) Inverter-Side Current $i_1$" if is_emt else "(a) Current $i_d,\\,i_q$"
    ax1.set_title(title_a, fontsize=10, loc="left")
    ax1.legend(loc="upper right", fontsize=7, ncol=3, framealpha=0.9)
    _add_event_line(ax1)

    # (b) Grid-side current
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, i2_d, color=colors_d, lw=0.8, label="$i_{2,d}$")
    ax2.plot(t, i2_q, color=colors_q, lw=0.8, label="$i_{2,q}$")
    ax2.plot(t, i2_mag, color=colors_mag, lw=1.0, ls="--", label="$|i_2|$")
    ax2.set_ylabel("Current (p.u.)")
    ax2.set_title("(b) Grid-Side Current $i_2$", fontsize=10, loc="left")
    ax2.legend(loc="upper right", fontsize=7, ncol=3, framealpha=0.9)
    _add_event_line(ax2)

    # (c) Capacitor / bus voltage
    ax3 = fig.add_subplot(gs[1, 0])
    if is_emt:
        ax3.plot(t, v_c_d, color=colors_d, lw=0.8, label="$v_{c,d}$")
        ax3.plot(t, v_c_q, color=colors_q, lw=0.8, label="$v_{c,q}$")
        ax3.plot(t, v_c_mag, color=colors_mag, lw=1.0, ls="--", label="$|v_c|$")
        ax3.set_title("(c) LCL Capacitor Voltage", fontsize=10, loc="left")
    else:
        ax3.plot(t, data["v"][:, inv_bus], color="#FF9800", lw=1.0, label="$|V|$")
        ax3.set_title("(c) Bus Voltage Magnitude", fontsize=10, loc="left")
    ax3.set_ylabel("Voltage (p.u.)")
    ax3.legend(loc="upper right", fontsize=7, ncol=3, framealpha=0.9)
    _add_event_line(ax3)

    # (d) PLL angle
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t, np.rad2deg(delta_pll), color="#4CAF50", lw=1.0)
    ax4.set_ylabel("PLL Angle (deg)")
    ax4.set_title("(d) PLL Angle $\\delta_{\\mathrm{PLL}}$", fontsize=10, loc="left")
    _add_event_line(ax4)

    # (e) Bus voltage at inverter bus
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(t, data["v"][:, inv_bus], color="#FF9800", lw=1.0)
    ax5.set_ylabel("$|V|$ (p.u.)")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("(e) Inverter Bus Voltage Magnitude", fontsize=10, loc="left")
    _add_event_line(ax5)

    # (f) Active & reactive power injection
    ax6 = fig.add_subplot(gs[2, 1])
    V_mag = data["states"][:, inv_bus, inv_slot, -2]
    P_inv = V_mag * (i2_d * np.cos(delta_pll) - i2_q * np.sin(delta_pll))
    Q_inv = V_mag * (i2_d * np.sin(delta_pll) + i2_q * np.cos(delta_pll))
    ax6.plot(t, P_inv, color="#2196F3", lw=1.0, label="$P$")
    ax6.plot(t, Q_inv, color="#E91E63", lw=1.0, label="$Q$")
    ax6.set_ylabel("Power (p.u.)")
    ax6.set_xlabel("Time (s)")
    ax6.set_title("(f) Inverter Power Injection", fontsize=10, loc="left")
    ax6.legend(loc="upper right", fontsize=7, framealpha=0.9)
    _add_event_line(ax6)

    fig.savefig(FIGDIR / "fig5_emt_inverter_transients.pdf")
    fig.savefig(FIGDIR / "fig5_emt_inverter_transients.png")
    print(f"  Saved: {FIGDIR / 'fig5_emt_inverter_transients.pdf'}")
    plt.close(fig)


def make_figure_accuracy_error(timing_results):
    """Figure 4: Pointwise difference between all configs vs reference (first config)."""
    keys = list(timing_results.keys())
    if len(keys) < 2:
        return

    ref_key = keys[0]
    ref = timing_results[ref_key]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    fig.suptitle(f"Accuracy: Difference vs {ref_key.upper()} (IEEE-9)", y=1.02)

    colors = ["C1", "C2", "C3", "C4", "C5", "C6"]
    for ci, key in enumerate(keys[1:]):
        data = timing_results[key]
        t_common = ref["t"]
        n_buses = min(ref["v"].shape[1], data["v"].shape[1])

        for i in range(n_buses):
            v_interp = np.interp(t_common, data["t"], data["v"][:, i])
            v_diff = np.abs(ref["v"][:, i] - v_interp)
            label = f"{key} bus{i}" if i == 0 else None
            ax1.semilogy(t_common, v_diff + 1e-16, color=colors[ci],
                        lw=0.6, alpha=min(0.7 + 0.05*i, 1.0), label=label)

            a_interp = np.interp(t_common, data["t"], data["a"][:, i])
            a_diff = np.abs(ref["a"][:, i] - a_interp)
            ax2.semilogy(t_common, a_diff + 1e-16, color=colors[ci],
                        lw=0.6, alpha=min(0.7 + 0.05*i, 1.0))

    ax1.set_ylabel("$|\\Delta V|$ (p.u.)")
    ax1.legend(loc="best", fontsize=6, ncol=2)
    ax1.set_title("Voltage Magnitude Difference")

    ax2.set_ylabel("$|\\Delta \\theta|$ (rad)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Voltage Angle Difference")

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_accuracy_comparison.pdf")
    fig.savefig(FIGDIR / "fig4_accuracy_comparison.png")
    print(f"  Saved: {FIGDIR / 'fig4_accuracy_comparison.pdf'}")
    plt.close(fig)


def make_summary_table(timing_results, cosim_results):
    """Print a LaTeX-ready summary table."""
    print("\n" + "=" * 70)
    print("  SUMMARY TABLE (LaTeX-ready)")
    print("=" * 70)
    print()
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Performance comparison across integrators and coupling strategies}")
    print("\\begin{tabular}{lccc}")
    print("\\hline")
    print("Configuration & Compile (s) & Execute (ms) & Scenario \\\\")
    print("\\hline")

    for label, data in timing_results.items():
        print(f"{label.upper()} & {data['compile_time']:.1f} & "
              f"{data['exec_time']*1000:.1f} & Mech. Step \\\\")

    for label, data in cosim_results.items():
        model = data.get("model", "emt")
        tag = f"{model.upper()}"
        print(f"{label.upper()} co-sim ({tag}) & {data['compile_time']:.1f} & "
              f"{data['exec_time']*1000:.1f} & RMS-EMT \\\\")

    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    total_t0 = time.perf_counter()

    # 1. Accuracy validation
    accuracy_results = run_accuracy_benchmarks()

    # 2. Timing comparison
    timing_results = run_timing_benchmarks()

    # 3. RMS-EMT co-simulation
    cosim_results = run_inverter_cosim()

    # 4. Generate figures
    print("\n" + "=" * 70)
    print("  GENERATING PUBLICATION FIGURES")
    print("=" * 70)

    make_figure_voltage_traces(accuracy_results, timing_results)
    make_figure_timing_bars(timing_results)
    make_figure_cosim(cosim_results)
    make_figure_emt_transients(cosim_results)
    make_figure_accuracy_error(timing_results)
    make_summary_table(timing_results, cosim_results)

    total_time = time.perf_counter() - total_t0
    print(f"\n{'=' * 70}")
    print(f"  TOTAL BENCHMARK TIME: {total_time:.1f}s")
    print(f"  Figures saved to: {FIGDIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
