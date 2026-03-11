"""JAX replication of ``main_clean_rpnn.py`` for the IEEE‑9 bus system.

This script mirrors the structure of the original PyTorch based
``main_clean_rpnn.py`` but uses the JAX implementations from
:mod:`time_domain_differentiable`.  In order to reproduce the PyTorch workflow more
faithfully the script now performs a Kron reduction of the IEEE‑9
admittance matrix, reducing it to the six buses that actually inject or
draw power.  Each of those buses owns its own Residual Power neural
network (RPNN) with identical hyperparameters, matching the PyTorch
setup of one ELM per bus.  The reduced network is then solved using the
bespoke Newton-based routines provided by the simulator.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# When executed as a script (``python -m time_domain_differentiable.cli.main_clean_rpnn``) the
# module has no package context and relative imports fail.  Append the
# repository root to ``sys.path`` so absolute imports below succeed in both
# script and module execution modes.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import argparse
import time

from time_domain_differentiable.utils import configure_cpu_parallelism

configure_cpu_parallelism()

import jax
import equinox as eqx

# Match the double precision used by the PyTorch driver so that both
# implementations produce numerically comparable results.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pandas as pd

if not hasattr(np, "Inf"):
    np.Inf = np.inf  # type: ignore[attr-defined]

import pandapower as pp
import pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus

from time_domain_differentiable.components import (
    constant_component,
    inverter_gfl_lcl,
    inverter_gfl_lcl_steady_state,
    load_component,
    synchronous_generator,
    synchronous_initial_state,
)
from time_domain_differentiable.models import ExtremeLearningMachine
from time_domain_differentiable.network import Network
from time_domain_differentiable.simulation import Simulator


def kron_reduce(Y: np.ndarray, keep: list[int], elim: list[int]) -> np.ndarray:
    """Return the Kron-reduced admittance matrix.

    Parameters
    ----------
    Y:
        Full admittance matrix in complex form.
    keep:
        Indices of buses to keep.
    elim:
        Indices of buses to eliminate.
    """

    if not elim:
        return Y[np.ix_(keep, keep)]

    Ykk = Y[np.ix_(keep, keep)]
    Yke = Y[np.ix_(keep, elim)]
    Yek = Y[np.ix_(elim, keep)]
    Yee = Y[np.ix_(elim, elim)]
    return Ykk - Yke @ np.linalg.solve(Yee, Yek)


def build_case9() -> tuple[Network, jnp.ndarray, pp.pandapowerNet, list[int]]:
    """Return a reduced :class:`Network`, its initial state and the pandapower net.

    The reduction follows the PyTorch driver: buses with neither load nor
    generation are eliminated via Kron reduction.  One RPNN is created per
    remaining bus.
    """

    # --- 1) load case9 and run a power flow ---
    net = pn.case9()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    # --- 2) identify buses to keep/eliminate ---
    NB = len(net.bus)
    all_buses = set(range(NB))
    gen_buses = set(net.gen.bus.to_numpy())
    load_buses = set(net.load.bus.to_numpy()) if len(net.load) else set()
    sgen_buses = set(net.sgen.bus.to_numpy()) if len(net.sgen) else set()
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep_buses = sorted(gen_buses.union(load_buses).union(sgen_buses).union({ext_bus}))
    elim_buses = sorted(all_buses - set(keep_buses))

    # --- 3) construct admittance matrices and Kron reduce ---
    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y = Ybus.toarray()
    Y_red = kron_reduce(Y, keep_buses, elim_buses)
    G = jnp.asarray(np.real(Y_red), dtype=jnp.float64)
    B = jnp.asarray(np.imag(Y_red), dtype=jnp.float64)

    # --- 4) build components from power flow solution ---
    gen_buses_arr = net.gen.bus.to_numpy()
    load_buses_arr = net.load.bus.to_numpy() if len(net.load) else np.array([], dtype=int)
    sgen_buses_arr = net.sgen.bus.to_numpy() if len(net.sgen) else np.array([], dtype=int)
    sgen_indices_by_bus: dict[int, list[int]] = {}
    for sidx, bus in enumerate(sgen_buses_arr):
        sgen_indices_by_bus.setdefault(int(bus), []).append(int(sidx))

    # One Extreme Learning Machine per kept bus (identical hyperparameters).
    # Each network receives a different but deterministic random key so that
    # their internal weights match the PyTorch behaviour of separately
    # initialised ELMs.
    key = jax.random.PRNGKey(0)
    # Hyperparameters for the residual power neural networks mirror the
    # PyTorch driver: each bus owns an ELM with 10 hidden units, Gaussian
    # random projections and a Gaussian RBF activation.  Using the same
    # settings ensures both backends start from comparable models.
    keys = jax.random.split(key, len(keep_buses))
    rpnn_list = [
        ExtremeLearningMachine(
            input_dim=1,
            hidden_dim=10,
            output_dim=2,
            activation="rbf",
            distribution="gaussian",
            bias=True,
            key=k,
        )
        for k in keys
    ]

    machine_params = {
        0: {
            "H": 23.64,
            "D": 2.364,
            "Xd": 0.146,
            "X_d_dash": 0.0608,
            "Xq": 0.0969,
            "X_q_dash": 0.0969,
            "Tdp": 8.96,
            "Tqp": 0.31,
            "Rs": 0.0,
            "Pm": 0.71,
            "Ef": 1.08,
            "Xep": 0.0,
            "Re": 0.0,
        },
        1: {
            "H": 6.4,
            "D": 1.28,
            "Xd": 0.8958,
            "X_d_dash": 0.1198,
            "Xq": 0.8645,
            "X_q_dash": 0.1969,
            "Tdp": 6.0,
            "Tqp": 0.535,
            "Rs": 0.0,
            "Pm": 1.612,
            "Ef": 1.32,
            "Xep": 0.0,
            "Re": 0.0,
        },
        2: {
            "H": 3.01,
            "D": 0.903,
            "Xd": 1.3125,
            "X_d_dash": 0.1813,
            "Xq": 1.2578,
            "X_q_dash": 0.25,
            "Tdp": 5.89,
            "Tqp": 0.6,
            "Rs": 0.0,
            "Pm": 0.859,
            "Ef": 1.04,
            "Xep": 0.0,
            "Re": 0.0,
        },
    }

    inverter_params_base = {
        "L1": 0.1,
        "R1": 0.01,
        "L2": 0.1,
        "R2": 0.01,
        "C": 0.02,
        "R_c": 0.0,
        "Kp_i": 0.2,
        "Ki_i": 20.0,
        "Kp_pll": 60.0,
        "Ki_pll": 1000.0,
        "f_base": 60.0,
    }

    components = []
    inits = []
    for idx, bus in enumerate(keep_buses):
        vm = float(net.res_bus.vm_pu.iloc[bus])
        va = float(np.deg2rad(net.res_bus.va_degree.iloc[bus]))
        rpnn = rpnn_list[idx]
        # Pre-fit each residual network to the steady-state voltage so the
        # JAX implementation mirrors the PyTorch initialisation where the
        # ELM output layer is solved to reproduce the power-flow solution.
        rpnn.fit(jnp.array([[0.0]], dtype=jnp.float64), jnp.array([[vm, va]], dtype=jnp.float64), jnp.array([vm, va], dtype=jnp.float64))
        components_in_bus = []
        inits_in_bus = []

        if bus == ext_bus or bus in gen_buses_arr:
            if bus == ext_bus:
                p = float(net.res_ext_grid.p_mw.iloc[0])
                q = float(net.res_ext_grid.q_mvar.iloc[0])
                gidx = 0
            else:
                gidx = int(np.where(gen_buses_arr == bus)[0][0]) + 1
                p = float(net.res_gen.p_mw.iloc[gidx - 1])
                q = float(net.res_gen.q_mvar.iloc[gidx - 1])
            params = machine_params[gidx]
            init = synchronous_initial_state(p / net.sn_mva, q / net.sn_mva, vm, va, params)
            components_in_bus.append(synchronous_generator(params, voltage_fn=rpnn))
            inits_in_bus.append(init)
        elif bus in load_buses_arr:
            lidx = int(np.where(load_buses_arr == bus)[0][0])
            p = float(net.res_load.p_mw.iloc[lidx]) / net.sn_mva
            q = float(net.res_load.q_mvar.iloc[lidx]) / net.sn_mva
            init = jnp.array([p, q, vm, va], dtype=jnp.float64)
            components_in_bus.append(load_component(vm, va, voltage_fn=rpnn))
            inits_in_bus.append(init)

        if bus in sgen_indices_by_bus:
            for sidx in sgen_indices_by_bus[bus]:
                p = float(net.res_sgen.p_mw.iloc[sidx])
                q = float(net.res_sgen.q_mvar.iloc[sidx])
                init, params = inverter_gfl_lcl_steady_state(
                    p / net.sn_mva, q / net.sn_mva, vm, va, inverter_params_base
                )
                components_in_bus.append(inverter_gfl_lcl(params, voltage_fn=rpnn))
                inits_in_bus.append(init)

        if not components_in_bus:
            components_in_bus.append(constant_component(0.0, 0.0, voltage_fn=rpnn))
            inits_in_bus.append(jnp.array([vm, va], dtype=jnp.float64))

        components.append(components_in_bus)
        inits.append(inits_in_bus)

    # Pad states to a uniform length so they can be stacked efficiently.
    num_components_per_bus = [len(slot) for slot in components]
    max_comps = max(num_components_per_bus)
    max_state_len = max(init.shape[0] for bus_inits in inits for init in bus_inits)
    padded = []
    for bus_inits in inits:
        bus_states = []
        for init in bus_inits:
            v = jnp.asarray(init, dtype=jnp.float64)
            pad_len = max_state_len - int(v.shape[0])
            state = jnp.pad(v, (0, pad_len))
            if v.shape[0] >= 2:
                state = state.at[-2:].set(v[-2:])
            bus_states.append(state)
        for _ in range(max_comps - len(bus_states)):
            bus_states.append(jnp.zeros((max_state_len,), dtype=jnp.float64))
        padded.append(jnp.stack(bus_states))
    ini = jnp.stack(padded)
    jax.debug.print("Initial state shape: {}", ini)
    # Mirror the PyTorch driver where the number of collocation points per
    # time-step equals the hidden dimension of the residual networks.  This
    # ensures that each Extreme Learning Machine is queried at as many time
    # samples as it has hidden neurons.
    return (
        Network(G, B, components, num_points_per_step=rpnn_list[0].hidden_dim),
        ini,
        net,
        keep_buses,
    )


def main(
    verbose: bool = False,
    *,
    duration: float = 1.0,
    num_points: int = 100,
    plot: bool = True,
    plot_file: Path | str = "simulation_results.png",
    dry_run: bool = False,
) -> None:
    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num-points must be at least 2")

    network, ini, net, keep_buses = build_case9()
    sim = Simulator(network, verbose=verbose)

    # Mirror the PyTorch driver: apply a mechanical power step on the first
    # generator at t = 0.03 s and simulate for one second with 100 points.
    sim.add_step_event(bus_idx=0, comp_idx=0, indices=4, deltas=0.5, T_event=0.03)

    schedule = sim.prepare_events(duration, num_points)
    if dry_run:
        dts = jnp.asarray(schedule[0])
        if dts.size:
            print(
                "Prepared schedule with "
                f"{dts.size} macro steps spanning {float(dts.sum()):.6f}s"
            )
        else:
            print("Prepared schedule with no macro steps")
        return
    run_jit = eqx.filter_jit(sim._run_scan)
    run_compiled = run_jit.lower(ini, *schedule, duration, num_points).compile()

    start = time.time()
    (
        t_final_val,
        solved,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = run_compiled(
        ini, *schedule, duration, num_points
    )
    elapsed = time.time() - start
    print(f"Execution time: {elapsed:.6f}s")

    # Update the network matrices in case any network events occurred.  In
    # this demo no such events are scheduled but ``Simulator._run_scan`` now
    # returns the potentially modified network module so callers should adopt
    # the new signature.
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask

    sim._process_history(t_final_val, solved, hist)
    if plot:
        sim.plot_all(filename=str(plot_file))

    # Extract final bus voltages from the solved component states (magnitude, angle)
    voltages = solved[:, -2:]

    # Reference solution from pandapower power flow (pu, radians) on kept buses
    ref = jnp.column_stack(
        (
            jnp.asarray(net.res_bus.vm_pu.values[keep_buses], dtype=jnp.float64),
            jnp.deg2rad(jnp.asarray(net.res_bus.va_degree.values[keep_buses], dtype=jnp.float64)),
        )
    )

    df_solved = pd.DataFrame(
        {
            "vm_pu": np.array(voltages[:, 0]),
            "va_degree": np.rad2deg(np.array(voltages[:, 1])),
        }
    )

    df_ref = pd.DataFrame(
        {
            "vm_pu": np.array(ref[:, 0]),
            "va_degree": np.rad2deg(np.array(ref[:, 1])),
        }
    )

    print("Final bus voltages (JAX):")
    print(df_solved)
    print("\nPandapower reference voltages:")
    print(df_ref)
    print("\nmax |Δ| =", jnp.max(jnp.abs(voltages - ref)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the JAX RPNN simulator")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print per-step diagnostics after the simulation",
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
        default=100,
        help="Number of macro time samples",
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        help="Destination for the diagnostic plot (defaults to simulation_results.png)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the diagnostic plot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Construct the case and exit without running the simulator",
    )
    args = parser.parse_args()
    plot_path = args.plot_file if args.plot_file is not None else "simulation_results.png"
    main(
        args.verbose,
        duration=args.duration,
        num_points=args.num_points,
        plot=not args.no_plot,
        plot_file=plot_path,
        dry_run=args.dry_run,
    )
