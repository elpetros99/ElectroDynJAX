"""Lightweight IEEE‑24/118 RPNN driver without diagnostics.

This entry point mirrors :mod:`time_domain_differentiable.cli.main_clean_rpnn_IEEE24`
but avoids processing or storing the full simulation history. It compiles and
runs the same simulator pipeline while discarding intermediate artifacts to
minimize host/device data movement. Use this when you only need timing or
convergence checks without plots, debug prints, or history post-processing.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import equinox as eqx
import jax
import numpy as np

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    _ensure_cpu_parallelism,
    _resolve_case_loader,
    build_case,
)
from time_domain_differentiable.components.base import (
    AVAILABLE_COMPONENT_INTEGRATORS,
    RUNGE_KUTTA_SOLVER_NAMES,
)
from time_domain_differentiable.simulation import Simulator


_ensure_cpu_parallelism()
jax.config.update("jax_enable_x64", True)

if not hasattr(np, "Inf"):
    np.Inf = np.inf  # type: ignore[attr-defined]


def main(
    *,
    case: str,
    duration: float = 1.0,
    num_points: int = 401,
    seed: int = 0,
    rpnn_hidden: int = 4,
    component_integrator: str = "rk4",
    component_diffrax_solver: str = "kvaerno5",
    component_steps: int | None = None,
    component_rtol: float = 1e-6,
    component_atol: float = 1e-9,
    generator_model: str = "classic",
    voltage_residual_solver: str = "chord",
    dump_hlo_dot: Path | None = None,
    dry_run: bool = False,
) -> None:
    """Run the RPNN simulator without history retention."""

    loader, case_name = _resolve_case_loader(case)
    configure_cpu_parallelism = _ensure_cpu_parallelism
    configure_cpu_parallelism()

    net = loader()
    network, ini, net, keep_buses, diag = build_case(
        net,
        seed=seed,
        duration=duration,
        num_points=num_points,
        component_integrator=component_integrator,
        component_diffrax_solver=component_diffrax_solver,
        component_rtol=component_rtol,
        component_atol=component_atol,
        rpnn_hidden=rpnn_hidden,
        component_steps=component_steps,
        generator_model=generator_model,
    )

    sim = Simulator(
        network,
        verbose=False,
        voltage_residual_solver=voltage_residual_solver,
    )
    print("component_type_ids shape:", network._component_type_ids.shape)
    print("component_type_ids:", network._component_type_ids)

    # Match the behavior of the full driver: perturb a synchronous generator.
    target_bus = None
    for bus_idx, comps in enumerate(sim.network.components):
        for comp_idx, comp in enumerate(comps):
            if comp.n_states > 5:
                target_bus = (bus_idx, comp_idx)
                break
        if target_bus is not None:
            break
    if target_bus is None:
        raise ValueError("No synchronous generator available for the mechanical step event")

    sim.add_step_event(
        bus_idx=target_bus[0],
        comp_idx=target_bus[1],
        indices=4,
        deltas=0.5,
        T_event=0.03,
    )

    schedule = sim.prepare_events(duration, num_points)
    if dry_run:
        print(f"Prepared {case_name} case; skipping execution (--dry-run).")
        return

    def _run_core(ini_state, *sched, duration: float, num_points: int):
        # Only surface the minimal outputs required to check convergence.
        t_final_val, y_final, _hist, net_final, _models, _weights, _train_flag = sim._run_scan(
            ini_state, *sched, duration, num_points,record_history=False, export_results=False,
        )
        return t_final_val, y_final, net_final
    print(f"Running case {case_name} with RPNN hidden size {rpnn_hidden}...")
    run_jit = eqx.filter_jit(_run_core)
    print("JIT-compiling the JAX RPNN simulator...")
    lowered = run_jit.lower(ini, *schedule, duration=duration, num_points=num_points)
    print("Lowered the JAX RPNN simulator.")
    if dump_hlo_dot is not None:
        print(f"Writing HLO dot graph to {dump_hlo_dot}")
        hlo_module = lowered.compiler_ir(dialect="hlo")
        dot_graph = hlo_module.as_hlo_dot_graph()
        dump_hlo_dot = Path(dump_hlo_dot)
        dump_hlo_dot.parent.mkdir(parents=True, exist_ok=True)
        dump_hlo_dot.write_text(dot_graph)
    print("Compiling the JAX RPNN simulator...")
    compile_start = time.time()
    run_compiled = lowered.compile()
    compile_elapsed = time.time() - compile_start
    print(f"Compiled simulator in {compile_elapsed:.3f} seconds.")
    start = time.time()
    t_final_val, y_final, _net_final = run_compiled(ini, *schedule, duration=duration, num_points=num_points)
    jax.block_until_ready(t_final_val)
    runtime = time.time() - start

    print(
        f"Completed case {case_name}: t_final={float(t_final_val):.6f}, "
        f"compile_time={compile_elapsed:.3f}s, runtime={runtime:.3f}s"
    )
    print(f"Final state snapshot (bus, comp, state dims): {tuple(y_final.shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the JAX RPNN simulator without history/plot overhead",
    )
    parser.add_argument(
        "--case",
        default="118",
        help="Pandapower case to simulate (e.g. 118, case118, 24)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Simulation horizon in seconds",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=21,
        help="Number of global time samples across the simulation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling the residual networks and diagnostic checks",
    )
    parser.add_argument(
        "--rpnn-hidden",
        type=int,
        default=4,
        help="Number of hidden neurons per residual power neural network",
    )
    parser.add_argument(
        "--component-integrator",
        choices=AVAILABLE_COMPONENT_INTEGRATORS,
        default="rk4",
        help=(
            "Integrator for synchronous machine components. "
            "Choose 'diffrax' for adaptive stepping or one of the explicit "
            f"Runge–Kutta schemes {RUNGE_KUTTA_SOLVER_NAMES} for fixed-step execution."
        ),
    )
    parser.add_argument(
        "--component-diffrax-solver",
        choices=("kvaerno5", "tsit5"),
        default="kvaerno5",
        help=(
            "Diffrax solver to use when --component-integrator=diffrax. "
            "'kvaerno5' matches the previous implicit default while 'tsit5' "
            "offers an explicit alternative. For fixed-step benchmarks, set "
            "--component-integrator=rk4 to use the built-in RK4 tableau."
        ),
    )
    parser.add_argument(
        "--component-steps",
        type=int,
        help=(
            "Number of collocation points used by each component solver per macro-step. "
            "Defaults to the RPNN hidden size."
        ),
    )
    parser.add_argument(
        "--component-rtol",
        type=float,
        default=1e-6,
        help="Relative tolerance for diffrax-based component integrators",
    )
    parser.add_argument(
        "--component-atol",
        type=float,
        default=1e-9,
        help="Absolute tolerance for diffrax-based component integrators",
    )
    parser.add_argument(
        "--generator-model",
        choices=["classic", "transient"],
        default="classic",
        help="Choose between the original 2nd-order generator and the transient model",
    )
    parser.add_argument(
        "--voltage-residual-solver",
        choices=("newton", "chord"),
        default="chord",
        help=(
            "Root finder used to minimise the per-bus residuals. "
            "'newton' matches the historical configuration while 'chord' "
            "uses a secant update."
        ),
    )
    parser.add_argument(
        "--dump-hlo-dot",
        type=Path,
        help=(
            "Write the StableHLO graph for the compiled simulator to a Graphviz .dot file "
            "before execution. This requires JAX JIT to be enabled."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Construct the case and exit without running the simulator",
    )
    args = parser.parse_args()
    main(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        seed=args.seed,
        rpnn_hidden=args.rpnn_hidden,
        component_integrator=args.component_integrator,
        component_diffrax_solver=args.component_diffrax_solver,
        component_steps=args.component_steps,
        component_rtol=args.component_rtol,
        component_atol=args.component_atol,
        generator_model=args.generator_model,
        voltage_residual_solver=args.voltage_residual_solver,
        dump_hlo_dot=args.dump_hlo_dot,
        dry_run=args.dry_run,
    )
