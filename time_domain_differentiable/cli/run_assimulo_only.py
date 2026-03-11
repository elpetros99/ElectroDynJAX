"""Run Assimulo-only simulations for IEEE benchmark cases."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import jax
import numpy as np

from time_domain_differentiable.solvers.assimulo.utils import (
    SUPPORTED_EVENT_TYPES,
    AssimuloCurrents,
    build_assimulo_inputs,
    build_event_spec_from_args,
    build_sample_times,
    compute_assimulo_currents,
    configure_simulator_event,
    run_assimulo,
)
from .main_clean_rpnn_IEEE24 import _resolve_case_loader, build_case
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.utils import configure_cpu_parallelism


def _format_event_label(
    event_spec: Dict[str, Any], event_payload: Dict[str, Any], keep_buses: Sequence[int]
) -> str:
    event_type = str(event_spec["type"]).lower()
    time = float(event_spec["time"])
    if event_type == "mechanical-step":
        bus_idx = int(event_payload["target_bus"])
        bus_original = int(keep_buses[bus_idx]) if bus_idx < len(keep_buses) else bus_idx
        magnitude = float(event_payload["magnitude"])
        return (
            f"mechanical-step ΔPm={magnitude:+.3f} p.u. at bus {bus_original} "
            f"(t={time:.4f}s)"
        )
    if event_type == "line-outage":
        bus_i = int(event_spec["bus_i"])
        bus_j = int(event_spec["bus_j"])
        return f"line-outage {bus_i}-{bus_j} (t={time:.4f}s)"
    if event_type == "bus-fault":
        bus = int(event_spec["bus"])
        g_fault = float(event_spec["fault_g"])
        b_fault = float(event_spec["fault_b"])
        return (
            f"bus-fault bus {bus} ΔG={g_fault:+.3f} ΔB={b_fault:+.3f} "
            f"(t={time:.4f}s)"
        )
    return f"{event_type} at t={time:.4f}s"


def simulate_assimulo_case(
    case: str,
    duration: float,
    num_points: int,
    event_spec: Dict[str, Any],
    atol: float,
    rtol: float,
    *,
    verbose: bool = False,
    seed: int = 0,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    loader, case_tag = _resolve_case_loader(case)
    net = loader()
    random.seed(seed)
    np.random.seed(seed)
    network, _ini_state, net, keep_buses, diag = build_case(
        net,
        seed=seed,
        duration=duration,
        num_points=num_points,
    )

    requested_time = float(event_spec["time"])
    sim = Simulator(network, verbose=verbose)
    event_type, event_time, event_payload = configure_simulator_event(
        sim, keep_buses, event_spec
    )

    times = build_sample_times(duration, num_points, [event_time])
    system_inputs = build_assimulo_inputs(net, keep_buses)
    assimulo_result = run_assimulo(
        system_inputs,
        times,
        event_type,
        event_time,
        event_payload,
        atol=atol,
        rtol=rtol,
    )

    assim_currents: AssimuloCurrents = compute_assimulo_currents(
        assimulo_result, system_inputs
    )

    stats = assimulo_result["stats"] or {}
    steps = int(stats.get("steps", stats.get("nsteps", len(times) - 1)))
    nonlin = stats.get("nonlin_solv_iters") or stats.get("nonlin_iters") or stats.get("nniter")
    avg_newton = float(nonlin) / steps if nonlin and steps else None

    event_label = _format_event_label(event_spec, event_payload, keep_buses)

    summary = {
        "case": case_tag,
        "event": {
            "type": event_type,
            "time": event_time,
            "requested_time": requested_time,
            "alignment_offset": 0.0,
            "label": event_label,
        },
        "assimulo": {
            "cpu_time": assimulo_result["cpu_time"],
            "macro_steps": steps,
            "avg_newton_iterations": avg_newton,
            "stats": stats,
        },
        "diagnostics": {
            "initial": {
                "max_ifull_minus_ired": float(np.asarray(diag["max_ifull_minus_ired"])),
                "max_y_diff": float(np.asarray(diag["max_y_diff"])),
                "max_mag_err_full": float(np.asarray(diag["max_mag_err_full"])),
                "max_ang_err_full": float(np.asarray(diag["max_ang_err_full"])),
                "max_mag_err_off": float(np.asarray(diag["max_mag_err_off"])),
                "max_ang_err_off": float(np.asarray(diag["max_ang_err_off"])),
            },
        },
    }

    details = {
        "times": np.asarray(assimulo_result["times"], dtype=float),
        "keep_buses": keep_buses,
        "assimulo": assimulo_result,
        "currents": assim_currents.network,
        "currents_network": assim_currents.network,
        "currents_components": assim_currents.components,
        "inputs": system_inputs,
        "event_payload": event_payload,
    }

    return summary, details


def _describe_case(summary: Dict[str, Any], details: Dict[str, Any]) -> None:
    times = np.asarray(details["times"], dtype=float)
    assimulo = details["assimulo"]
    inputs = details["inputs"]
    currents = np.asarray(
        details.get("currents_network", details.get("currents")), dtype=float
    )
    currents_components = np.asarray(
        details.get("currents_components", currents), dtype=float
    )
    keep_buses = [int(b) for b in details["keep_buses"]]

    print(f"Case {summary['case']} - {summary['event']['label']}")
    print(f"  Event type            : {summary['event']['type']}")
    print("  Assimulo solver:")
    print(f"    CPU time (s)        : {summary['assimulo']['cpu_time']:.6f}")
    print(f"    Macro steps         : {summary['assimulo']['macro_steps']}")
    avg = summary['assimulo']['avg_newton_iterations']
    avg_str = f"{avg:.3f}" if avg is not None else "n/a"
    print(f"    Avg Newton iters    : {avg_str}")

    v_mag = np.asarray(assimulo["v_mag"], dtype=float).T
    v_ang = np.asarray(assimulo["v_ang"], dtype=float).T
    print("  Voltage extrema:")
    print(f"    |V| min/max         : {v_mag.min():.5f} / {v_mag.max():.5f}")
    print(f"    ∠V min/max [rad]    : {v_ang.min():.5f} / {v_ang.max():.5f}")

    n_gen = inputs.gen_buses.size
    if n_gen:
        states = np.asarray(assimulo["states"], dtype=float)
        state_matrix = states.reshape(n_gen, 5, -1, order="C")
        delta = state_matrix[:, 0, :].T
        omega = state_matrix[:, 1, :].T
        pm = state_matrix[:, 4, :].T
        x0 = inputs.x0.reshape(n_gen, 5)
        print("  Final machine states (t={:.4f}s):".format(float(times[-1])))
        for idx, bus_idx in enumerate(inputs.gen_buses.tolist()):
            bus = keep_buses[bus_idx]
            d_final = delta[-1, idx]
            d_delta = d_final - x0[idx, 0]
            w_final = omega[-1, idx]
            pm_final = pm[-1, idx]
            print(
                f"    Gen {idx} (bus {bus}): Δδ={d_delta:+.6f} rad, δ={d_final:.6f} rad, "
                f"ω={w_final:.6f} pu, Pm={pm_final:.6f} pu"
            )
    else:
        print("  No synchronous machines retained in the reduced network.")

    curr_mag = np.linalg.norm(currents, axis=-1)
    curr_ang = np.arctan2(currents[..., 1], currents[..., 0])
    comp_mag = np.linalg.norm(currents_components, axis=-1)
    comp_ang = np.arctan2(currents_components[..., 1], currents_components[..., 0])
    print("  Current extrema:")
    print(f"    |I| network min/max: {curr_mag.min():.6f} / {curr_mag.max():.6f}")
    print(
        f"    ∠I network min/max: {curr_ang.min():.6f} / {curr_ang.max():.6f}"
    )
    print(f"    |I| comp. min/max  : {comp_mag.min():.6f} / {comp_mag.max():.6f}")
    print(
        f"    ∠I comp. min/max  : {comp_ang.min():.6f} / {comp_ang.max():.6f}"
    )


def _slugify(label: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", label.lower())
    cleaned = cleaned.strip("_")
    return cleaned or "assimulo"


def plot_assimulo_solution(
    summary: Dict[str, Any], details: Dict[str, Any], output_dir: Path
) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Matplotlib is required for plotting; install it to enable --plot-dir."
        ) from exc

    times = np.asarray(details["times"], dtype=float)
    assimulo = details["assimulo"]
    volt_mag = np.asarray(assimulo["v_mag"], dtype=float).T
    volt_ang = np.asarray(assimulo["v_ang"], dtype=float).T
    currents_network = np.asarray(
        details.get("currents_network", details.get("currents")), dtype=float
    )
    currents_components = np.asarray(
        details.get("currents_components", currents_network), dtype=float
    )
    keep_buses = [int(b) for b in details["keep_buses"]]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    prefix = _slugify(f"{summary['case']}_{summary['event']['label']}")
    saved: list[Path] = []

    cmap = plt.cm.get_cmap("tab20", max(len(keep_buses), 1))
    event_time = float(summary["event"]["time"])
    title = f"{summary['case']} - {summary['event']['label']}"

    fig_v, axes_v = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    for idx, bus in enumerate(keep_buses):
        color = cmap(idx)
        axes_v[0].plot(times, volt_mag[:, idx], color=color, linewidth=1.3)
        axes_v[1].plot(times, volt_ang[:, idx], color=color, linewidth=1.3)
    for ax in axes_v:
        ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
        ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    axes_v[0].set_title(f"Voltage trajectories ({title})")
    axes_v[0].set_ylabel("|V| [p.u.]")
    axes_v[1].set_ylabel("∠V [rad]")
    axes_v[1].set_xlabel("Time [s]")

    if keep_buses:
        bus_handles = [
            Line2D([0], [0], color=cmap(idx), lw=2, label=f"Bus {bus}")
            for idx, bus in enumerate(keep_buses)
        ]
        legend = axes_v[0].legend(
            handles=bus_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize="x-small",
            title="Bus",
        )
        axes_v[0].add_artist(legend)

    voltage_path = output_path / f"{prefix}_voltages.png"
    fig_v.tight_layout(rect=(0, 0, 0.85, 1))
    fig_v.savefig(voltage_path, dpi=200)
    plt.close(fig_v)
    saved.append(voltage_path)

    curr_mag = np.linalg.norm(currents_network, axis=-1)
    curr_ang = np.arctan2(currents_network[..., 1], currents_network[..., 0])
    comp_mag = np.linalg.norm(currents_components, axis=-1)
    comp_ang = np.arctan2(currents_components[..., 1], currents_components[..., 0])
    fig_c, axes_c = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    for idx, bus in enumerate(keep_buses):
        color = cmap(idx)
        axes_c[0].plot(times, curr_mag[:, idx], color=color, linewidth=1.3)
        axes_c[0].plot(
            times,
            comp_mag[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.0,
        )
        axes_c[1].plot(times, curr_ang[:, idx], color=color, linewidth=1.3)
        axes_c[1].plot(
            times,
            comp_ang[:, idx],
            color=color,
            linestyle="--",
            linewidth=1.0,
        )
    for ax in axes_c:
        ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
        ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    axes_c[0].set_title(f"Current trajectories ({title})")
    axes_c[0].set_ylabel("|I| [p.u.]")
    axes_c[1].set_ylabel("∠I [rad]")
    axes_c[1].set_xlabel("Time [s]")

    current_path = output_path / f"{prefix}_currents.png"
    fig_c.tight_layout()
    fig_c.savefig(current_path, dpi=200)
    plt.close(fig_c)
    saved.append(current_path)

    assim_inputs = details["inputs"]
    gen_buses = np.asarray(assim_inputs.gen_buses, dtype=int)
    n_gen = gen_buses.size
    if n_gen:
        cmap_gen = plt.cm.get_cmap("tab10", max(n_gen, 1))
        states = np.asarray(assimulo["states"], dtype=float)
        state_matrix = states.reshape(n_gen, 5, -1, order="C")
        delta = state_matrix[:, 0, :].T
        omega = state_matrix[:, 1, :].T
        fig_m, axes_m = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
        for idx, bus_idx in enumerate(gen_buses.tolist()):
            bus = keep_buses[bus_idx]
            color = cmap_gen(idx)
            axes_m[0].plot(times, delta[:, idx], color=color, linewidth=1.3)
            axes_m[1].plot(times, omega[:, idx], color=color, linewidth=1.3)
        for ax in axes_m:
            ax.axvline(event_time, color="k", linestyle=":", linewidth=1.0)
            ax.grid(True, which="both", linestyle=":", linewidth=0.6)
        axes_m[0].set_title(f"Machine trajectories ({title})")
        axes_m[0].set_ylabel("δ [rad]")
        axes_m[1].set_ylabel("Δω [p.u.]")
        axes_m[1].set_xlabel("Time [s]")

        gen_handles = [
            Line2D([0], [0], color=cmap_gen(idx), lw=2, label=f"Bus {keep_buses[bus_idx]}")
            for idx, bus_idx in enumerate(gen_buses.tolist())
        ]
        legend_gen = axes_m[0].legend(
            handles=gen_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize="x-small",
            title="Generator bus",
        )
        axes_m[0].add_artist(legend_gen)

        machines_path = output_path / f"{prefix}_machines.png"
        fig_m.tight_layout(rect=(0, 0, 0.85, 1))
        fig_m.savefig(machines_path, dpi=200)
        plt.close(fig_m)
        saved.append(machines_path)

    return saved


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="*", help="Pandapower case(s) to run (e.g. 9 14 118)")
    parser.add_argument("--duration", type=float, default=1.0, help="Simulation duration [s]")
    parser.add_argument("--num-points", type=int, default=201, help="Number of output samples")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling RPNN initialisation and diagnostic probes",
    )
    parser.add_argument(
        "--event-type",
        choices=SUPPORTED_EVENT_TYPES + ("all",),
        default="mechanical-step",
    )
    parser.add_argument("--event-time", type=float, default=0.03, help="Event time [s]")
    parser.add_argument(
        "--event-magnitude",
        type=float,
        default=0.5,
        help="Mechanical power step magnitude [p.u.]",
    )
    parser.add_argument("--line-bus-i", type=int, help="From bus for a line outage event")
    parser.add_argument("--line-bus-j", type=int, help="To bus for a line outage event")
    parser.add_argument("--fault-bus", type=int, help="Bus index for a fault event")
    parser.add_argument(
        "--fault-g",
        type=float,
        default=5.0,
        help="Shunt conductance added during a fault [p.u.]",
    )
    parser.add_argument(
        "--fault-b",
        type=float,
        default=0.0,
        help="Shunt susceptance added during a fault [p.u.]",
    )
    parser.add_argument("--atol", type=float, default=1e-9, help="Assimulo absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-9, help="Assimulo relative tolerance")
    parser.add_argument("--plot-dir", type=Path, help="Directory to store Assimulo plots")
    parser.add_argument("--json", type=Path, help="Optional path to write summary metrics as JSON")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose simulator diagnostics")
    args = parser.parse_args(argv)

    configure_cpu_parallelism()

    jax.config.update("jax_enable_x64", True)

    cases = args.case or ["118"]
    event_types = (
        list(SUPPORTED_EVENT_TYPES) if args.event_type == "all" else [args.event_type]
    )

    summaries = []
    for case in cases:
        for event_type in event_types:
            try:
                event_spec = build_event_spec_from_args(args, event_type)
            except ValueError as exc:
                parser.error(str(exc))
            summary, details = simulate_assimulo_case(
                case,
                args.duration,
                args.num_points,
                event_spec,
                args.atol,
                args.rtol,
                verbose=args.verbose,
                seed=args.seed,
            )
            summaries.append(summary)
            _describe_case(summary, details)
            if args.plot_dir:
                paths = plot_assimulo_solution(summary, details, args.plot_dir)
                print("  Saved plots:")
                for path in paths:
                    print(f"    {path}")
            print()

    if args.json:
        args.json.write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":  # pragma: no cover - manual execution only
    main()
