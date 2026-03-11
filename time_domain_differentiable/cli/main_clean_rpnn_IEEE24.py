"""Run JAX-based RPNN simulations for large IEEE benchmark networks.

The driver mirrors the structure of the original PyTorch entry point but
operates purely in JAX.  It performs a Kron reduction of the selected
Pandapower case so that only buses with injections or withdrawals remain
and attaches one Residual Power neural network (RPNN) per retained bus.
The resulting reduced network is evolved using the functional
``Simulator`` implementation defined in
:mod:`time_domain_differentiable.simulation`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure double precision is available across all downstream modules before the
# first JAX import.  The residual-network solvers mirror the PyTorch driver,
# which operates in float64 throughout, so we eagerly opt-in here as well.
os.environ.setdefault("JAX_ENABLE_X64", "0")

# When executed as a script (``python -m time_domain_differentiable.cli.main_clean_rpnn_IEEE24``) the
# module has no package context and relative imports fail.  Append the
# repository root to ``sys.path`` so absolute imports below succeed in both
# script and module execution modes.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import argparse
import random
import time


def _ensure_cpu_parallelism() -> None:
    """Encourage Eigen/XLA kernels to span all host CPU threads."""

    threads = os.cpu_count() or 1
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    existing = os.environ.get("XLA_FLAGS", "").strip()
    if "--xla_cpu_multi_thread_eigen" not in existing:
        os.environ["XLA_FLAGS"] = f"{existing} --xla_cpu_multi_thread_eigen=true".strip()


_ensure_cpu_parallelism()

import numpy as np

if not hasattr(np, "Inf"):
    # Pandapower still references the legacy ``np.Inf`` symbol that was dropped in
    # NumPy 2.x.  Re-introduce the alias so we can keep the newer NumPy build
    # without patching the third-party dependency.
    np.Inf = np.inf  # type: ignore[attr-defined]

from time_domain_differentiable.components.base import (
    AVAILABLE_COMPONENT_INTEGRATORS,
    RUNGE_KUTTA_SOLVER_NAMES,
    IMEX_SOLVER_NAMES,
    ComponentSubkind,
)


def _summarise_voltage_delta(
    voltage_history: np.ndarray,
    reference: np.ndarray,
    times: np.ndarray,
) -> dict[str, float | int]:
    """Compute final and trajectory-wide voltage deviations.

    Parameters
    ----------
    voltage_history:
        Array of shape ``(samples, n_buses, 2)`` containing the recorded
        magnitude/angle pairs for each bus across the simulation.
    reference:
        Array of shape ``(n_buses, 2)`` with the steady-state voltage
        magnitude/angle pairs obtained from the Pandapower power flow.
    times:
        Array of shape ``(samples,)`` with the time stamp of each stored
        history sample.
    """

    if voltage_history.ndim != 3:
        raise ValueError("voltage_history must have shape (samples, n_buses, 2)")
    if reference.shape != voltage_history.shape[1:]:
        raise ValueError(
            "reference must have shape (n_buses, 2) matching the history entries"
        )

    diff = voltage_history - reference[None, :, :]
    abs_diff = np.abs(diff)

    final_delta = float(np.max(abs_diff[-1]))
    peak_flat_index = int(np.argmax(abs_diff))
    peak_sample, peak_bus, peak_component = np.unravel_index(
        peak_flat_index, abs_diff.shape
    )
    peak_delta = float(abs_diff[peak_sample, peak_bus, peak_component])
    peak_time = float(times[peak_sample]) if len(times) else float("nan")

    return {
        "final_delta": final_delta,
        "max_delta": peak_delta,
        "peak_sample": int(peak_sample),
        "peak_bus": int(peak_bus),
        "peak_component": int(peak_component),
        "peak_time": peak_time,
    }


def _map_bus_index(bus_id: int, keep_buses: list[int]) -> int:
    """Return reduced bus index for ``bus_id`` from the full pandapower case."""

    try:
        return keep_buses.index(bus_id)
    except ValueError as exc:
        raise ValueError(f"Bus {bus_id} is not in keep_buses") from exc


def _resolve_case_loader(case: str):
    """Return the Pandapower constructor for ``case`` and its canonical name."""

    import pandapower.networks as pn

    case_lower = case.lower()
    attr = case_lower if case_lower.startswith("case") else f"case{case_lower}"
    if not hasattr(pn, attr):
        raise ValueError(
            f"Unknown pandapower case '{case}'. Available cases include case9, case24, case118, ..."
        )
    return getattr(pn, attr), attr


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


def build_case(
    net,
    *,
    seed: int = 0,
    duration: float = 1.0,
    num_points: int = 401,
    component_integrator: str = "diffrax",
    component_diffrax_solver: str = "kvaerno5",
    component_rtol: float = 1e-6,
    component_atol: float = 1e-9,
    rpnn_hidden: int = 8,
    component_steps: int = 4,
    generator_model: str = "classic",
    motor_load_fraction: float = 0.0,
    dynamic_load_fraction: float = 0.0,
    avr_ka: float | None = None,
    avr_ta: float | None = None,
    pss_kpss: float | None = None,
    gov_tgov: float | None = None,
    inverter_model: str = "averaged",
):
    import jax
    import jax.numpy as jnp
    import pandapower as pp
    from pandapower.pypower.makeYbus import makeYbus
    from time_domain_differentiable.components import (
        constant_component,
        inverter_gfl_lcl,
        inverter_gfl_lcl_steady_state,
        inverter_gfl_averaged,
        inverter_gfl_averaged_initial_state,
        inverter_gfl_lcl_emt,
        inverter_gfl_lcl_emt_steady_state,
        load_component,
        synchronous_generator,
        synchronous_generator_transient,
        synchronous_initial_state,
        synchronous_initial_state_transient,
        induction_motor,
        induction_motor_steady_state,
        exponential_recovery_load,
        exponential_recovery_load_steady_state,
    )
    from time_domain_differentiable.models import ExtremeLearningMachine
    from time_domain_differentiable.network import Network
    """Return a reduced :class:`Network`, its initial state and the pandapower net.

    The reduction follows the PyTorch driver: buses with neither load nor
    generation are eliminated via Kron reduction.  One RPNN is created per
    remaining bus.
    """

    # --- 1) load case9 and run a power flow ---
    # net = pn.case30()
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
    # --- consistency check: Y_red vs full Y via Schur complement identity ---
    keep = np.array(keep_buses, dtype=int)
    elim = np.array(elim_buses, dtype=int)

    Ykk = Y[np.ix_(keep, keep)]
    Yke = Y[np.ix_(keep, elim)]
    Yek = Y[np.ix_(elim, keep)]
    Yee = Y[np.ix_(elim, elim)]

    # random test voltages on kept buses
    rng = np.random.default_rng(seed)
    vk = rng.standard_normal(len(keep)) + 1j * rng.standard_normal(len(keep))

    # implied eliminated-bus voltages (KCL at eliminated nodes)
    # Yee * ve = -Yek * vk   -> ve = -inv(Yee) @ (Yek @ vk)
    ve = -np.linalg.solve(Yee, Yek @ vk)

    # currents at kept buses computed from the FULL network:
    Ifull_k = Ykk @ vk + Yke @ ve

    # currents from the REDUCED network:
    Ired_k = Y_red @ vk

    print("max |Ifull_k - Ired_k| =", np.max(np.abs(Ifull_k - Ired_k)))
    # optional: also check the matrix formula directly
    Y_red_check = Ykk - Yke @ np.linalg.solve(Yee, Yek)
    print("max |Y_red - Y_red_check| =", np.max(np.abs(Y_red - Y_red_check)))

    # exit()
    # --- 4) build components from power flow solution ---
    gen_buses_arr = net.gen.bus.to_numpy()
    load_buses_arr = net.load.bus.to_numpy() if len(net.load) else np.array([], dtype=int)

    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num_points must be at least 2")

    dt_ref = duration / (num_points - 1)

    # Stability check: warn if dt_ref is too large for the generator model
    if generator_model == "transient":
        # Transient generator model needs smaller dt for stability
        # Recommend at least 100 points per second
        min_points_per_sec = 100
        recommended_points = int(duration * min_points_per_sec) + 1
        if num_points < recommended_points:
            print(f"\n⚠️  STABILITY NOTE: For transient generator model with {duration}s duration,")
            print(f"    recommended --num-points >= {recommended_points} (currently {num_points})")
            print(f"    Current dt = {dt_ref*1000:.2f}ms, recommended dt <= {1000/min_points_per_sec:.1f}ms")
            print()
    elif dt_ref > 0.025:  # dt > 25ms
        print(f"\n⚠️  STABILITY NOTE: Large macro step dt = {dt_ref*1000:.2f}ms")
        print(f"    Consider increasing --num-points for better stability")
        print()

    # One Extreme Learning Machine per kept bus (identical hyperparameters).
    # Each network receives a different but deterministic random key so that
    # their internal weights match the PyTorch behaviour of separately
    # initialised ELMs.
    key = jax.random.PRNGKey(seed)
    # Hyperparameters for the residual power neural networks mirror the
    # PyTorch driver: each bus owns an ELM with 10 hidden units, Gaussian
    # random projections and a Gaussian RBF activation.  Using the same
    # settings ensures both backends start from comparable models.
    keys = jax.random.split(key, len(keep_buses))
    hidden_units = int(rpnn_hidden)
    rpnn_list = [
        ExtremeLearningMachine(
            input_dim=1,
            hidden_dim=hidden_units,
            output_dim=2,
            activation="rbf",
            distribution="gaussian",
            bias=True,
            t_start=0.0,
            t_final=duration,
            dt_scale=dt_ref,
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

    generator_model = generator_model.lower()
    if generator_model not in {"classic", "transient"}:
        raise ValueError("generator_model must be either 'classic' or 'transient'")

    # Build transient machine params with optional AVR/PSS overrides
    def _build_transient_params(mp):
        """Build transient params dict with optional AVR/PSS overrides."""
        params = {
            "H": mp["H"],
            "D": mp["D"],
            "X_d": mp["Xd"],
            "X_q": mp["Xq"],
            "X_d_dash": mp["X_d_dash"],
            "X_q_dash": mp["X_q_dash"],
            "T_d0_dash": mp["Tdp"],
            "T_q0_dash": mp["Tqp"],
            "Rs": mp["Rs"],
            "f_base": 60.0,
        }
        # Apply AVR/PSS overrides for stability tuning
        if avr_ka is not None:
            params["K_A"] = avr_ka
        if avr_ta is not None:
            params["T_A"] = avr_ta
        if pss_kpss is not None:
            params["K_pss"] = pss_kpss
        if gov_tgov is not None:
            params["T_gov"] = gov_tgov
        return params

    transient_machine_params = {
        idx: _build_transient_params(mp)
        for idx, mp in machine_params.items()
    }

    # EMT inverter parameters (for inverter_gfl_lcl / inverter_gfl_lcl_emt)
    # Tuned for well-damped LCL filter + PLL response:
    #   - Larger L/C values keep LCL resonance low enough for multirate subcycling
    #   - K_ad provides active damping (capacitor-current feedforward) at LCL resonance
    #   - Moderate PLL bandwidth (~15 Hz) avoids interaction with LCL modes
    #   - Current controller Kp_i > K_ad for good tracking bandwidth
    inverter_params_emt = {
        "L1": 0.20,
        "R1": 0.01,
        "L2": 0.15,
        "R2": 0.01,
        "C": 0.12,
        "R_c": 1.0,        # passive damping resistor in series with C (G_c=1.0)
        "Kp_i": 4.0,
        "Ki_i": 80.0,
        "Kp_pll": 5.0,
        "Ki_pll": 50.0,
        "f_base": 60.0,
        "omega_deviation_max": 0.05,
        "Vmax_pu": 1.2,
        "Imax_pu": 1.5,
        "K_ad": 1.5,       # active damping gain ≈ 1.5 * sqrt(L_eq/C)
    }

    # Averaged inverter parameters (for inverter_gfl_averaged) - default model
    inverter_params_averaged = {
        "f_base": 60.0,
        "T_i": 0.01,       # Inner current loop time constant
        "Kp_P": 0.4,       # Outer P controller proportional gain
        "Ki_P": 3.0,       # Outer P controller integral gain
        "Kp_Q": 0.4,       # Outer Q controller proportional gain
        "Ki_Q": 3.0,       # Outer Q controller integral gain
        "D_omega": 0.0,    # P-f droop (0 = disabled)
        "D_V": 0.0,        # Q-V droop (0 = disabled)
        "V_ref": 1.0,      # Voltage reference for Q droop
        "use_pll": True,   # Enable PLL
        "Kp_pll": 5.0,     # PLL proportional gain
        "Ki_pll": 50.0,    # PLL integral gain
        "omega_deviation_max": 0.15,  # Max frequency deviation
        "Imax_pu": 2.0,    # Current limit
        "aw_freeze_on_limit": True,  # Anti-windup freeze on current limit
    }

    # Keep old name for backward compatibility (but we use averaged by default now)
    inverter_params_base = inverter_params_emt

    # Motor and dynamic load parameters
    # Using higher inertia and resistance for better stability across different networks
    motor_params = {
        "Rs": 0.03,  # Increased stator resistance for damping
        "Xs": 0.15,
        "Xm": 3.5,
        "Rr": 0.03,  # Increased rotor resistance for damping
        "Xr": 0.15,
        "H": 2.0,    # Higher inertia for stability on larger networks
        "f_base": 60.0,
    }

    dynamic_load_params = {
        "alpha_s": 0.0,  # Constant power initially
        "alpha_t": 2.0,  # Recovers to constant impedance
        "T_p": 5.0,
        "T_q": 5.0,
    }

    # Count total loads for determining which type each load should be
    n_loads = len(load_buses_arr)
    n_motor_loads = int(n_loads * motor_load_fraction)
    n_dynamic_loads = int(n_loads * dynamic_load_fraction)

    def create_load(lidx, lp, lq, vm, va, rpnn):
        """Create appropriate load type based on load index and fractions."""
        if lidx < n_motor_loads:
            # Create induction motor
            init, params = induction_motor_steady_state(lp, lq, vm, va, motor_params)
            comp = induction_motor(
                params,
                voltage_fn=rpnn,
                integrator=component_integrator,
                diffrax_solver=component_diffrax_solver,
                rtol=component_rtol,
                atol=component_atol,
                subcycles=component_steps,
                dt_macro=dt_ref,
            )
            return comp, init
        elif lidx < n_motor_loads + n_dynamic_loads:
            # Create exponential recovery load
            init, params = exponential_recovery_load_steady_state(lp, lq, vm, va, dynamic_load_params)
            comp = exponential_recovery_load(
                params,
                voltage_fn=rpnn,
                integrator=component_integrator,
                diffrax_solver=component_diffrax_solver,
                rtol=component_rtol,
                atol=component_atol,
                subcycles=component_steps,
                dt_macro=dt_ref,
            )
            return comp, init
        else:
            # Static load (default)
            init = jnp.array([lp, lq, vm, va], dtype=jnp.float64)
            comp = load_component(vm, va, voltage_fn=rpnn)
            return comp, init

    components = []
    inits = []

    sgen_buses_arr = net.sgen.bus.to_numpy() if len(net.sgen) else np.array([], dtype=int)
    sgen_indices_by_bus: dict[int, list[int]] = {}
    for sidx, bus in enumerate(sgen_buses_arr):
        sgen_indices_by_bus.setdefault(int(bus), []).append(int(sidx))

    for idx, bus in enumerate(keep_buses):
        # reset per-bus accumulators
        components_in_bus = []
        inits_in_bus = []

        vm = float(net.res_bus.vm_pu.iloc[bus])
        va = float(np.deg2rad(net.res_bus.va_degree.iloc[bus]))
        rpnn = rpnn_list[idx]

        # Pre-fit residual network to steady-state voltage
        rpnn.fit(
            jnp.array([[0.0]], dtype=jnp.float64),
            jnp.array([[vm, va]], dtype=jnp.float64),
            jnp.array([vm, va], dtype=jnp.float64),
        )

        if (bus == ext_bus) or (bus in gen_buses_arr and bus not in load_buses_arr):
            if bus == ext_bus:
                p = float(net.res_ext_grid.p_mw.iloc[0])
                q = float(net.res_ext_grid.q_mvar.iloc[0])
                gidx = 0
            else:
                gidx = int(np.where(gen_buses_arr == bus)[0][0]) + 1
                p = float(net.res_gen.p_mw.iloc[gidx - 1])
                q = float(net.res_gen.q_mvar.iloc[gidx - 1])

            if generator_model == "transient":
                base_params = transient_machine_params[gidx % len(transient_machine_params)]
                init, params = synchronous_initial_state_transient(
                    p / net.sn_mva, q / net.sn_mva, vm, va, base_params
                )
                components_in_bus.append(
                    synchronous_generator_transient(
                        params,
                        voltage_fn=rpnn,
                        integrator=component_integrator,
                        diffrax_solver=component_diffrax_solver,
                        rtol=component_rtol,
                        atol=component_atol,
                        subcycles=component_steps,
                        dt_macro=dt_ref,
                    )
                )
            else:
                params = machine_params[gidx % len(machine_params)]
                init = synchronous_initial_state(
                    p / net.sn_mva, q / net.sn_mva, vm, va, params
                )
                components_in_bus.append(
                    synchronous_generator(
                        params,
                        voltage_fn=rpnn,
                        integrator=component_integrator,
                        diffrax_solver=component_diffrax_solver,
                        rtol=component_rtol,
                        atol=component_atol,
                    )
                )
            inits_in_bus.append(init)
            if bus in load_buses_arr:
                lidx = int(np.where(load_buses_arr == bus)[0][0])
                lp = float(net.res_load.p_mw.iloc[lidx]) / net.sn_mva
                lq = float(net.res_load.q_mvar.iloc[lidx]) / net.sn_mva
                lcomp, linit = create_load(lidx, lp, lq, vm, va, rpnn)
                components_in_bus.append(lcomp)
                inits_in_bus.append(linit)

        elif (bus in load_buses_arr) and (bus not in gen_buses_arr) and (bus != ext_bus):
            lidx = int(np.where(load_buses_arr == bus)[0][0])
            p = float(net.res_load.p_mw.iloc[lidx]) / net.sn_mva
            q = float(net.res_load.q_mvar.iloc[lidx]) / net.sn_mva
            lcomp, init = create_load(lidx, p, q, vm, va, rpnn)
            components_in_bus.append(lcomp)
            inits_in_bus.append(init)

        elif (bus in load_buses_arr) and (bus in gen_buses_arr):
            # (If you truly don't allow both, raise before appending any.)
            if bus == ext_bus:
                p = float(net.res_ext_grid.p_mw.iloc[0])
                q = float(net.res_ext_grid.q_mvar.iloc[0])
                gidx = 0
            else:
                gidx = int(np.where(gen_buses_arr == bus)[0][0]) + 1
                p = float(net.res_gen.p_mw.iloc[gidx - 1])
                q = float(net.res_gen.q_mvar.iloc[gidx - 1])

            if generator_model == "transient":
                base_params = transient_machine_params[gidx % len(transient_machine_params)]
                ginit, params = synchronous_initial_state_transient(
                    p / net.sn_mva, q / net.sn_mva, vm, va, base_params
                )
                components_in_bus.append(
                    synchronous_generator_transient(
                        params,
                        voltage_fn=rpnn,
                        integrator=component_integrator,
                        diffrax_solver=component_diffrax_solver,
                        rtol=component_rtol,
                        atol=component_atol,
                        subcycles=component_steps,
                        dt_macro=dt_ref,
                    )
                )
            else:
                params = machine_params[gidx % len(machine_params)]
                ginit = synchronous_initial_state(
                    p / net.sn_mva, q / net.sn_mva, vm, va, params
                )
                components_in_bus.append(
                    synchronous_generator(
                        params,
                        voltage_fn=rpnn,
                        integrator=component_integrator,
                        diffrax_solver=component_diffrax_solver,
                        rtol=component_rtol,
                        atol=component_atol,
                    )
                )
            inits_in_bus.append(ginit)

            lidx = int(np.where(load_buses_arr == bus)[0][0])
            lp = float(net.res_load.p_mw.iloc[lidx]) / net.sn_mva
            lq = float(net.res_load.q_mvar.iloc[lidx]) / net.sn_mva
            lcomp, linit = create_load(lidx, lp, lq, vm, va, rpnn)
            components_in_bus.append(lcomp)
            inits_in_bus.append(linit)

            # raise ValueError(f"bus {bus} has both load and generation")

        if bus in sgen_indices_by_bus:
            for sidx in sgen_indices_by_bus[bus]:
                p = float(net.res_sgen.p_mw.iloc[sidx])
                q = float(net.res_sgen.q_mvar.iloc[sidx])
                if inverter_model == "emt":
                    init, params = inverter_gfl_lcl_emt_steady_state(
                        p / net.sn_mva, q / net.sn_mva, vm, va, inverter_params_emt
                    )
                    components_in_bus.append(
                        inverter_gfl_lcl_emt(
                            params,
                            voltage_fn=rpnn,
                            integrator=component_integrator,
                            diffrax_solver=component_diffrax_solver,
                            rtol=component_rtol,
                            atol=component_atol,
                            subcycles="auto",
                        )
                    )
                else:
                    init, params = inverter_gfl_averaged_initial_state(
                        p / net.sn_mva, q / net.sn_mva, vm, va, inverter_params_averaged
                    )
                    components_in_bus.append(
                        inverter_gfl_averaged(
                            params,
                            voltage_fn=rpnn,
                            integrator=component_integrator,
                            diffrax_solver=component_diffrax_solver,
                            rtol=component_rtol,
                            atol=component_atol,
                            subcycles=1,
                        )
                    )
                inits_in_bus.append(init)

        if not components_in_bus:
            # empty bus: keep voltage states only
            components_in_bus.append(constant_component(0.0, 0.0, voltage_fn=rpnn))
            inits_in_bus.append(jnp.array([vm, va], dtype=jnp.float64))

        # commit this bus
        components.append(components_in_bus)
        inits.append(inits_in_bus)

    # ---- Padding per component (not concatenation) ----
    # Determine global maxima
    num_components_per_bus = [len(comps) for comps in components]
    max_comps = max(num_components_per_bus)
    max_state_len = max(
        init_arr.shape[0]
        for bus_inits in inits
        for init_arr in bus_inits
    )

    padded = []
    comp_mask = []  # True where a real component is present

    for bus_idx, (bus_inits, bus_comps) in enumerate(zip(inits, components)):
        comp_vecs = []
        present = []
        # Pad each real component INIT to max_state_len (preserve trailing [vm, va])
        for init_arr, comp in zip(bus_inits, bus_comps):
            v = jnp.asarray(init_arr, dtype=jnp.float64)
            pad_len = max_state_len - int(v.shape[0])
            if pad_len < 0:
                raise ValueError("Component init larger than computed max_state_len.")
            vpad = jnp.pad(v, (0, pad_len))
            # ALL components must have [V, theta] at indices [-2, -1] for vectorized
            # current calculation to work correctly. Copy from original state's last 2
            # elements (which contain V, theta for all component types).
            if v.shape[0] >= 2:
                vpad = vpad.at[-2:].set(v[-2:])
            comp_vecs.append(vpad)
            present.append(True)

        # Fill remaining component slots for this bus
        for _ in range(max_comps - len(comp_vecs)):
            vpad = jnp.zeros((max_state_len,), dtype=jnp.float64)
            comp_vecs.append(vpad)
            present.append(False)

        padded.append(jnp.stack(comp_vecs))         # (max_comps, max_state_len)
        comp_mask.append(jnp.array(present))        # (max_comps,)

    # Final tensors
    ini = jnp.stack(padded)                         # (n_buses, max_comps, max_state_len)
    ini_mask = jnp.stack(comp_mask)                 # (n_buses, max_comps)

    # Debug prints removed for performance - uncomment for debugging:
    # jax.debug.print("Initial state shape (bus, comp, state): {}", ini.shape)
    # jax.debug.print("Mask shape (bus, comp): {}", ini_mask.shape)

    # ---------- sanity check: I_components(0) vs I_network(0) ----------
    # 1) PF voltages on the kept buses
    Vmag0 = np.asarray([float(net.res_bus.vm_pu.iloc[b]) for b in keep_buses])
    Vang0 = np.asarray([float(np.deg2rad(net.res_bus.va_degree.iloc[b])) for b in keep_buses])
    v_real = jnp.asarray(Vmag0 * np.cos(Vang0))
    v_imag = jnp.asarray(Vmag0 * np.sin(Vang0))

    # 2) Network currents at t=0 (from reduced Y)
    #    full Y (includes shunts) and off-diagonal only (branches)
    G_full = jnp.asarray(np.real(Y_red))
    B_full = jnp.asarray(np.imag(Y_red))
    G_off  = G_full - jnp.diag(jnp.diag(G_full))
    B_off  = B_full - jnp.diag(jnp.diag(B_full))

    # I = Y * V, written in (real, imag) form
    def y_times_v(G, B, vr, vi):
        i_r = G @ vr - B @ vi
        i_i = B @ vr + G @ vi
        return i_r, i_i

    i_net_full_r, i_net_full_i = y_times_v(G_full, B_full, v_real, v_imag)  # includes shunts
    i_net_off_r,  i_net_off_i  = y_times_v(G_off,  B_off,  v_real, v_imag)  # branches only

    # 3) Component currents at t=0, summed per bus
    #    Make sure each component uses the SAME [V, θ] for its bus.
    i_cmp_r = []
    i_cmp_i = []
    for bus_idx, (bus_inits, bus_comps) in enumerate(zip(inits, components)):
        Vb = Vmag0[bus_idx]
        thetab = Vang0[bus_idx]

        ir_sum = 0.0
        ii_sum = 0.0
        for init_arr, comp in zip(bus_inits, bus_comps):
            y = jnp.asarray(init_arr, dtype=jnp.float64)
            # overwrite the trailing [V, θ] to guarantee a common bus voltage
            if y.shape[0] >= 2:
                y = y.at[-2:].set(jnp.array([Vb, thetab], dtype=jnp.float64))
            ir, ii = comp.currents(y)
            ir_sum = ir_sum + float(ir)
            ii_sum = ii_sum + float(ii)

        i_cmp_r.append(ir_sum)
        i_cmp_i.append(ii_sum)

    i_cmp_r = np.asarray(i_cmp_r)
    i_cmp_i = np.asarray(i_cmp_i)

    # 4) Compare per-bus (magnitudes and angles)
    def mag_angle(ir, ii):
        mag = np.hypot(ir, ii)
        ang = np.arctan2(ii, ir)
        return mag, ang

    m_cmp, a_cmp = mag_angle(i_cmp_r, i_cmp_i)
    m_full, a_full = mag_angle(np.asarray(i_net_full_r), np.asarray(i_net_full_i))
    m_off,  a_off  = mag_angle(np.asarray(i_net_off_r),  np.asarray(i_net_off_i))

    # print concise diagnostics
    max_ifull_minus_ired = float(np.max(np.abs(Ifull_k - Ired_k)))
    max_y_diff = float(np.max(np.abs(Y_red - Y_red_check)))
    max_mag_err_full = float(np.max(np.abs(m_cmp - m_full)))
    max_ang_err_full = float(np.max(np.rad2deg(np.unwrap(a_cmp - a_full))))
    max_mag_err_off = float(np.max(np.abs(m_cmp - m_off)))
    max_ang_err_off = float(np.max(np.rad2deg(np.unwrap(a_cmp - a_off))))

    print("\n=== Current check at t=0 ===")
    print("Per-bus max |I| error vs FULL-Y (includes shunts):",
          max_mag_err_full)
    print("Per-bus max ∠I error vs FULL-Y [deg]:",
          max_ang_err_full)

    print("Per-bus max |I| error vs OFF-DIAG (branches only):",
          max_mag_err_off)
    print("Per-bus max ∠I error vs OFF-DIAG [deg]:",
          max_ang_err_off)

    # Optional: print a small table
    for k in range(len(keep_buses)):
        print(f"bus {keep_buses[k]:>3}: "
              f"|I_cmp|={m_cmp[k]:.5f}, ∠={np.rad2deg(a_cmp[k]):.2f}°   "
              f"|I_full|={m_full[k]:.5f}, ∠={np.rad2deg(a_full[k]):.2f}°   "
              f"|I_off|={m_off[k]:.5f}, ∠={np.rad2deg(a_off[k]):.2f}°")
    if len(inits) <= 20:
        print(inits)
    inits_repr = repr(inits)
    # exit()
    # Mirror the PyTorch driver where the number of collocation points per
    # time-step equals the hidden dimension of the residual networks.  This
    # ensures that each Extreme Learning Machine is queried at as many time
    # samples as it has hidden neurons.
    diag = {
        "max_ifull_minus_ired": max_ifull_minus_ired,
        "max_y_diff": max_y_diff,
        "max_mag_err_full": max_mag_err_full,
        "max_ang_err_full": max_ang_err_full,
        "max_mag_err_off": max_mag_err_off,
        "max_ang_err_off": max_ang_err_off,
        "initial_shape": np.array(ini.shape, dtype=np.int32),
        "mask_shape": np.array(ini_mask.shape, dtype=np.int32),
        "keep_buses": np.array(keep_buses, dtype=np.int32),
        "i_cmp_real": i_cmp_r,
        "i_cmp_imag": i_cmp_i,
        "i_full_real": np.asarray(i_net_full_r),
        "i_full_imag": np.asarray(i_net_full_i),
        "i_off_real": np.asarray(i_net_off_r),
        "i_off_imag": np.asarray(i_net_off_i),
        "inits_repr": inits_repr,
    }
    # component_steps is now the unified parameter for both num_points_per_step
    # and component subcycles (no longer separate variables)
    num_points_per_step = component_steps if component_steps is not None else 4
    if num_points_per_step <= 0:
        raise ValueError("component_steps must be positive")

    return (
        Network(
            G,
            B,
            components,
            num_points_per_step=num_points_per_step,
            component_integrator=component_integrator,
        ),
        ini,
        net,
        keep_buses,
        diag,
    )


def main(
    case: str = "118",
    *,
    duration: float = 1.0,
    num_points: int = 401,
    verbose: bool = False,
    seed: int = 0,
    rpnn_hidden: int = 8,
    component_integrator: str = "diffrax",
    component_diffrax_solver: str = "kvaerno5",
    component_steps: int = 4,
    component_rtol: float = 1e-6,
    component_atol: float = 1e-9,
    generator_model: str = "classic",
    voltage_residual_solver: str = "newton",
    force_second_pass: bool = False,
    voltage_iters: int = 2,
    avr_ka: float | None = None,
    avr_ta: float | None = None,
    pss_kpss: float | None = None,
    gov_tgov: float | None = None,
    pm_step: float | None = None,
    pm_step_time: float = 0.03,
    pm_step_bus: int | None = None,
    fault_bus: int | None = None,
    fault_g: float = 0.0,
    fault_b: float = 0.0,
    fault_time: float = 0.1,
    line_outages: list[str] | None = None,
    line_guards: list[str] | None = None,
    inverter_step_bus: int | None = None,
    inverter_step_d: float = 0.0,
    inverter_step_q: float = 0.0,
    inverter_step_time: float = 0.05,
    auto_line_outage: bool = False,
    auto_line_outage_time: float = 0.2,
    motor_load_fraction: float = 0.0,
    dynamic_load_fraction: float = 0.0,
    dry_run: bool = False,
    plot: bool = True,
    plot_file: Path | str = "simulation_results.png",
) -> None:
    if duration <= 0:
        raise ValueError("duration must be positive")
    if num_points < 2:
        raise ValueError("num_points must be at least 2")

    loader, case_tag = _resolve_case_loader(case)

    # Ensure all downstream random draws (NumPy, Python's ``random`` and JAX)
    # originate from the same seed so that repeated executions produce
    # identical component parameters and diagnostics.
    random.seed(seed)
    np.random.seed(seed)

    from time_domain_differentiable.utils import configure_cpu_parallelism
    import jax
    import equinox as eqx
    import jax.numpy as jnp
    import pandas as pd
    from time_domain_differentiable.simulation import Simulator

    configure_cpu_parallelism()

    jax.config.update("jax_enable_x64", True)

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
        motor_load_fraction=motor_load_fraction,
        dynamic_load_fraction=dynamic_load_fraction,
        avr_ka=avr_ka,
        avr_ta=avr_ta,
        pss_kpss=pss_kpss,
        gov_tgov=gov_tgov,
    )

    sim = Simulator(
        network,
        verbose=verbose,
        voltage_residual_solver=voltage_residual_solver,
        force_second_pass=force_second_pass,
        multirate_iterations=voltage_iters,
    )

    pm_index = 4 if generator_model == "classic" else 5
    if pm_step is None:
        pm_step_value = 0.005 if generator_model == "classic" else 0.0
    else:
        pm_step_value = pm_step
    target_bus = None
    events_added = False
    if pm_step_value:
        if pm_step_bus is not None:
            bus_idx = _map_bus_index(pm_step_bus, keep_buses)
            comps = sim.network.components[bus_idx]
            target_bus = None
            for comp_idx, comp in enumerate(comps):
                if getattr(comp, "subkind", None) in (
                    ComponentSubkind.SYNCHRONOUS_MACHINE,
                    ComponentSubkind.SYNCHRONOUS_TRANSIENT,
                ):
                    target_bus = (bus_idx, comp_idx)
                    break
            if target_bus is None:
                raise ValueError(
                    f"No synchronous generator found at bus {pm_step_bus} for pm-step"
                )
        else:
            for bus_idx, comps in enumerate(sim.network.components):
                for comp_idx, comp in enumerate(comps):
                    if getattr(comp, "subkind", None) in (
                        ComponentSubkind.SYNCHRONOUS_MACHINE,
                        ComponentSubkind.SYNCHRONOUS_TRANSIENT,
                    ):
                        target_bus = (bus_idx, comp_idx)
                        break
                if target_bus is not None:
                    break
            if target_bus is None:
                raise ValueError(
                    "No synchronous generator available for the mechanical step event"
                )
        sim.add_step_event(
            bus_idx=target_bus[0],
            comp_idx=target_bus[1],
            indices=pm_index,
            deltas=pm_step_value,
            T_event=pm_step_time,
        )
        events_added = True

    if inverter_step_bus is not None and (inverter_step_d or inverter_step_q):
        inv_bus_idx = _map_bus_index(inverter_step_bus, keep_buses)
        inv_target = None
        for comp_idx, comp in enumerate(sim.network.components[inv_bus_idx]):
            if getattr(comp, "subkind", None) == ComponentSubkind.INVERTER_GFL_LCL:
                inv_target = (inv_bus_idx, comp_idx)
                break
        if inv_target is None:
            raise ValueError(
                f"No inverter found at bus {inverter_step_bus} for i2 step"
            )
        sim.add_step_event(
            bus_idx=inv_target[0],
            comp_idx=inv_target[1],
            indices=[2, 3],
            deltas=[inverter_step_d, inverter_step_q],
            T_event=inverter_step_time,
        )
        events_added = True

    if fault_bus is not None:
        fault_idx = _map_bus_index(fault_bus, keep_buses)
        sim.add_bus_short_circuit(fault_idx, fault_g, fault_b, fault_time)
        events_added = True

    if line_outages:
        for outage in line_outages:
            bus_i_str, bus_j_str, time_str = outage.split(",")
            bus_i = _map_bus_index(int(bus_i_str), keep_buses)
            bus_j = _map_bus_index(int(bus_j_str), keep_buses)
            sim.add_line_outage(bus_i, bus_j, float(time_str))
            events_added = True

    if auto_line_outage and not events_added:
        G = np.asarray(sim.network.G)
        B = np.asarray(sim.network.B)
        strength = np.hypot(G, B)
        mask = ~np.eye(strength.shape[0], dtype=bool)
        strength = np.where(mask, strength, 0.0)
        if np.any(strength > 0.0):
            idx = int(np.argmax(strength))
            bus_i, bus_j = np.unravel_index(idx, strength.shape)
            sim.add_line_outage(int(bus_i), int(bus_j), auto_line_outage_time)
            events_added = True

    if line_guards:
        for guard in line_guards:
            bus_i_str, bus_j_str, limit_str = guard.split(",")
            bus_i = _map_bus_index(int(bus_i_str), keep_buses)
            bus_j = _map_bus_index(int(bus_j_str), keep_buses)
            sim.add_line_current_limit_guard(bus_i, bus_j, float(limit_str))

    schedule = sim.prepare_events(duration, num_points)
    dts = np.asarray(schedule[0])
    if dts.size:
        print(
            "Component macro-step dt range: "
            f"[{dts.min():.6g}, {dts.max():.6g}] s over {len(dts)} steps"
        )
    else:
        print("Component macro-step dt range: [0, 0] s (no steps)")

    if dry_run:
        return

    disable_jit = os.environ.get("JAX_DISABLE_JIT") == "1"
    if disable_jit:
        print("JAX JIT disabled; running the simulator in pure Python mode.")
        run_callable = sim._run_scan
        compile_elapsed = 0.0
    else:
        run_jit = eqx.filter_jit(sim._run_scan)
        lowered = run_jit.lower(ini, *schedule, duration, num_points)
        compile_start = time.time()
        run_callable = lowered.compile()
        dump_hlo_dot = "graph/hlo_graph.txt"
        print(f"Writing lowered IR text to {dump_hlo_dot}")
        dump_path = Path(dump_hlo_dot)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(lowered.as_text())
        compile_elapsed = time.time() - compile_start

    start = time.time()
    # from jax import profiler as jprof  # <- NEW    # Start profiler logging
    # jprof.start_trace("jax_xprof")
    # with jprof.trace(str("jax_xprof")):
    (
        t_final_val,
        solved,
        hist,
        net_final,
        _voltage_models,
        _weights_final,
        _train_flag,
    ) = run_callable(
        ini, *schedule, duration, num_points
    )
    jax.block_until_ready(t_final_val)
        # jprof.stop_trace()
    elapsed = time.time() - start

    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask

    sim._process_history(t_final_val, solved, hist)
    if plot:
        sim.plot_all(filename=str(plot_file))

    if target_bus is not None:
        bus_idx, comp_idx = target_bus
        pm_trace = [
            (t, float(state[bus_idx, comp_idx, pm_index]))
            for t, state, *_rest in sim.history
        ]
        pm_before = max(
            (v for t, v in pm_trace if t < pm_step_time), default=float("nan")
        )
        pm_after = min(
            (v for t, v in pm_trace if t > pm_step_time), default=float("nan")
        )
        pm_at = [v for t, v in pm_trace if abs(t - pm_step_time) < 1e-9]
        if len(pm_at) == 2:
            print(
                f"Mechanical power at {pm_step_time:.2f}s: {pm_at[0]:.3f} -> {pm_at[1]:.3f}"
            )
        print(f"Mechanical power before step: {pm_before:.3f}, after step: {pm_after:.3f}")

    history_times = np.asarray([float(t) for t, *_rest in sim.history], dtype=np.float64)
    history_states = np.stack(
        [np.asarray(state, dtype=np.float64) for _t, state, *_rest in sim.history],
        axis=0,
    )
    final_state = history_states[-1]
    v = final_state[:, 0, -2:]
    vm = np.asarray(v[:, 0])
    va_deg = np.rad2deg(np.asarray(v[:, 1]))
    volt_history = history_states[:, :, 0, -2:].astype(np.float64, copy=False)

    df_solved = pd.DataFrame({
        "vm_pu": vm,
        "va_degree": va_deg,
    })
    df_solved_str = df_solved.to_string(index=True)

    ref = np.column_stack(
        (
            np.asarray(net.res_bus.vm_pu.values[keep_buses], dtype=np.float64),
            np.deg2rad(
                np.asarray(net.res_bus.va_degree.values[keep_buses], dtype=np.float64)
            ),
        )
    )

    df_ref = pd.DataFrame(
        {
            "vm_pu": np.array(ref[:, 0]),
            "va_degree": np.rad2deg(np.array(ref[:, 1])),
        }
    )
    df_ref_str = df_ref.to_string(index=True)

    delta_stats = _summarise_voltage_delta(volt_history, ref, history_times)

    print(f"Execution time: {elapsed:.6f}s for {case_tag} (duration={duration}s, points={num_points})")
    if verbose:
        print(
            "Compilation latency: "
            f"{compile_elapsed:.6f}s (time spent building or loading the cached XLA executable for this shape)."
        )

    print("Final bus voltages (JAX):")
    print(df_solved_str)
    print("\nPandapower reference voltages:")
    print(df_ref_str)
    component_label = "|V|" if delta_stats["peak_component"] == 0 else "angle"
    peak_bus_label = (
        int(keep_buses[delta_stats["peak_bus"]])
        if len(keep_buses) > delta_stats["peak_bus"]
        else int(delta_stats["peak_bus"])
    )
    print(f"\nFinal |Δ| = {delta_stats['final_delta']:.6g}")
    print(
        "Max |Δ| over trajectory = "
        f"{delta_stats['max_delta']:.6g} at t={delta_stats['peak_time']:.4f}s "
        f"(bus {peak_bus_label}, component {component_label})"
    )

    # Stability warnings based on final delta magnitude
    final_delta = delta_stats['final_delta']
    if np.isnan(final_delta) or np.isinf(final_delta):
        print("\n⚠️  WARNING: Numerical instability detected (NaN/Inf values)")
        print("    This is a NUMERICAL issue - the solver could not handle the dynamics.")
        print("    Try: increasing --component-steps, reducing event severity, or using smaller time steps.")
    elif final_delta > 1e6:
        print("\n⚠️  WARNING: Severe instability detected (Final |Δ| > 1e6)")
        print("    This indicates PHYSICAL instability - the power system has lost synchronism.")
        print("    Common causes: severe fault, generator trip, or loss of voltage support.")
        print("    This behavior is physically correct for extreme events.")
    elif final_delta > 1.0:
        print("\n⚠️  WARNING: Large deviation detected (Final |Δ| > 1.0)")
        print("    The system may be approaching instability. Monitor the trajectory carefully.")
    elif final_delta > 0.1:
        print("\n📊 INFO: Moderate transient (Final |Δ| > 0.1)")
        print("    Significant dynamics observed but system remains stable.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the JAX RPNN simulator")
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
        default=401,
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
        default=8,
        help="Number of hidden neurons per residual power neural network",
    )
    parser.add_argument(
        "--component-integrator",
        choices=AVAILABLE_COMPONENT_INTEGRATORS,
        default="diffrax",
        help=(
            "Integrator for synchronous machine components. "
            "Choose 'diffrax' for adaptive stepping, one of the explicit "
            f"Runge–Kutta schemes {RUNGE_KUTTA_SOLVER_NAMES} for fixed-step execution, "
            f"or an IMEX scheme {IMEX_SOLVER_NAMES} for stiff/non-stiff splitting."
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
        default=4,
        help=(
            "Unified parameter for integration points per macro-step. "
            "Controls both output resolution and component sub-stepping for stability. "
            "Higher values (e.g., 8-16) improve stability for stiff dynamics. Default: 4."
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
    # AVR/PSS tuning parameters for transient model stability
    parser.add_argument(
        "--avr-ka",
        type=float,
        default=None,
        help=(
            "AVR gain K_A for transient generator model. "
            "Default 50.0 can cause instability for long simulations; "
            "try 20.0 or lower for better stability."
        ),
    )
    parser.add_argument(
        "--avr-ta",
        type=float,
        default=None,
        help=(
            "AVR time constant T_A (s) for transient generator model. "
            "Default 0.05s is fast; try 0.1s for better stability."
        ),
    )
    parser.add_argument(
        "--pss-kpss",
        type=float,
        default=None,
        help="PSS gain K_pss for transient generator model (default 5.0)",
    )
    parser.add_argument(
        "--gov-tgov",
        type=float,
        default=None,
        help="Governor time constant T_gov (s) for transient model (default 0.5)",
    )
    parser.add_argument(
        "--voltage-residual-solver",
        choices=("newton", "chord", "schur", "schur_refresh"),
        default="newton",
        help=(
            "Root finder used to minimise the per-bus residuals. "
            "'newton' matches the historical configuration, 'chord' "
            "uses a secant update, 'schur' uses GPU-friendly Schur-Newton "
            "with METIS partitioning for batched block solves."
        ),
    )
    parser.add_argument(
        "--force-second-pass",
        action="store_true",
        help=(
            "Force voltage iterations per step for improved accuracy. "
            "Use --voltage-iters to control number of iterations. "
            "Recommended for transient model with large time steps."
        ),
    )
    parser.add_argument(
        "--voltage-iters",
        type=int,
        default=2,
        help=(
            "Number of voltage coupling iterations per macro step when --force-second-pass. "
            "Higher values improve accuracy for large dt at cost of speed. Default 2."
        ),
    )
    parser.add_argument(
        "--pm-step",
        type=float,
        help=(
            "Mechanical power step magnitude (pu). "
            "Defaults to 0.005 for classic and 0.0 for transient models."
        ),
    )
    parser.add_argument(
        "--pm-step-time",
        type=float,
        default=0.03,
        help="Time (s) at which to apply the mechanical power step",
    )
    parser.add_argument(
        "--pm-step-bus",
        type=int,
        help="Original pandapower bus index for the mechanical power step",
    )
    parser.add_argument(
        "--fault-bus",
        type=int,
        help="Original pandapower bus index for a shunt fault",
    )
    parser.add_argument(
        "--fault-g",
        type=float,
        default=0.0,
        help="Shunt fault conductance (pu)",
    )
    parser.add_argument(
        "--fault-b",
        type=float,
        default=0.0,
        help="Shunt fault susceptance (pu)",
    )
    parser.add_argument(
        "--fault-time",
        type=float,
        default=0.1,
        help="Time (s) at which to apply the shunt fault",
    )
    parser.add_argument(
        "--line-outage",
        action="append",
        help="Line outage as 'bus_i,bus_j,time' using original bus indices",
    )
    parser.add_argument(
        "--line-guard",
        action="append",
        help="Line current guard as 'bus_i,bus_j,limit' using original bus indices",
    )
    parser.add_argument(
        "--inverter-step-bus",
        type=int,
        help="Original pandapower bus index for inverter current step",
    )
    parser.add_argument(
        "--inverter-step-d",
        type=float,
        default=0.0,
        help="Delta to apply to inverter i2_d state",
    )
    parser.add_argument(
        "--inverter-step-q",
        type=float,
        default=0.0,
        help="Delta to apply to inverter i2_q state",
    )
    parser.add_argument(
        "--inverter-step-time",
        type=float,
        default=0.05,
        help="Time (s) at which to apply the inverter current step",
    )
    parser.add_argument(
        "--auto-line-outage",
        action="store_true",
        help="Trip the strongest line if no other events are scheduled",
    )
    parser.add_argument(
        "--auto-line-outage-time",
        type=float,
        default=0.2,
        help="Time (s) for the automatic line outage",
    )
    parser.add_argument(
        "--motor-load-fraction",
        type=float,
        default=0.0,
        help="Fraction of loads to model as induction motors (0.0-1.0)",
    )
    parser.add_argument(
        "--dynamic-load-fraction",
        type=float,
        default=0.0,
        help="Fraction of loads to model as exponential recovery loads (0.0-1.0)",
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
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print per-step diagnostics after the simulation",
    )
    args = parser.parse_args()
    plot_target = args.plot_file if args.plot_file is not None else "simulation_results.png"
    main(
        case=args.case,
        duration=args.duration,
        num_points=args.num_points,
        verbose=args.verbose,
        seed=args.seed,
        rpnn_hidden=args.rpnn_hidden,
        component_integrator=args.component_integrator,
        component_diffrax_solver=args.component_diffrax_solver,
        component_steps=args.component_steps,
        component_rtol=args.component_rtol,
        component_atol=args.component_atol,
        generator_model=args.generator_model,
        voltage_residual_solver=args.voltage_residual_solver,
        force_second_pass=args.force_second_pass,
        voltage_iters=args.voltage_iters,
        avr_ka=args.avr_ka,
        avr_ta=args.avr_ta,
        pss_kpss=args.pss_kpss,
        gov_tgov=args.gov_tgov,
        pm_step=args.pm_step,
        pm_step_time=args.pm_step_time,
        pm_step_bus=args.pm_step_bus,
        fault_bus=args.fault_bus,
        fault_g=args.fault_g,
        fault_b=args.fault_b,
        fault_time=args.fault_time,
        line_outages=args.line_outage,
        line_guards=args.line_guard,
        inverter_step_bus=args.inverter_step_bus,
        inverter_step_d=args.inverter_step_d,
        inverter_step_q=args.inverter_step_q,
        inverter_step_time=args.inverter_step_time,
        auto_line_outage=args.auto_line_outage,
        auto_line_outage_time=args.auto_line_outage_time,
        motor_load_fraction=args.motor_load_fraction,
        dynamic_load_fraction=args.dynamic_load_fraction,
        dry_run=args.dry_run,
        plot=not args.no_plot,
        plot_file=plot_target,
    )
