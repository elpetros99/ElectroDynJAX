"""Shared helpers for building and simulating Assimulo benchmark cases."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import time

from ...components import synchronous_initial_state, synchronous_initial_state_transient
from ...numerics.cdae_funcs import generator_currents, generator_rhs
from .dae_solver import AssimuloDAESolver


SUPPORTED_EVENT_TYPES = ("mechanical-step", "line-outage", "bus-fault")


def build_sample_times(
    duration: float,
    num_points: int,
    event_times: Iterable[float],
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return a monotonic sampling grid that places events on step boundaries.

    The base grid is uniform on ``[0, duration]``.  Whenever an event lies
    strictly inside the interval we replace the closest grid point with the
    event timestamp so that the reported history never straddles a
    disturbance.  The routine preserves the requested number of samples and
    guarantees that the first and last entries remain ``0`` and ``duration``
    respectively.
    """

    if num_points <= 0:
        return np.zeros((0,), dtype=float)
    if num_points == 1:
        return np.array([0.0], dtype=float)

    grid = np.linspace(0.0, float(duration), num_points)
    duration = float(duration)

    events = []
    for t in event_times:
        if t is None:
            continue
        val = float(t)
        if val <= eps or val >= duration - eps:
            continue
        events.append(val)

    if events:
        # Replace the closest grid point with each distinct event timestamp.
        for evt in sorted(set(events)):
            idx = int(np.argmin(np.abs(grid - evt)))
            grid[idx] = evt
        grid.sort()

    grid[0] = 0.0
    grid[-1] = duration
    return grid


@dataclass
class AssimuloSystemInputs:
    """Container for the arrays required by the Assimulo solver."""

    gen_buses: np.ndarray
    Zinv: np.ndarray
    D: np.ndarray
    H: np.ndarray
    Xqd_diff: np.ndarray | None
    load_p: np.ndarray
    load_q: np.ndarray
    G: np.ndarray
    B: np.ndarray
    x0: np.ndarray
    y0: np.ndarray
    generator_model: str
    state_size: int
    params: Dict[str, np.ndarray]


@dataclass
class AssimuloCurrents:
    """Container for Assimulo network and component current histories."""

    network: np.ndarray
    components: np.ndarray


def build_assimulo_inputs(
    net, keep_buses: Iterable[int], *, generator_model: str = "classic"
) -> AssimuloSystemInputs:
    """Assemble differential/algebraic initial data for Assimulo.

    Parameters
    ----------
    generator_model:
        ``"classic"`` selects the 2-axis swing equations, while ``"transient"``
        enables the higher-order synchronous generator with AVR/governor/PSS.
    """

    generator_model = str(generator_model).lower()
    if generator_model not in {"classic", "transient"}:
        raise ValueError("generator_model must be 'classic' or 'transient'")

    keep_buses = list(keep_buses)
    bus_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])

    gen_bus_indices = [bus_map[ext_bus]]
    if len(net.gen):
        gen_bus_indices.extend(bus_map[int(b)] for b in net.gen.bus.to_numpy())
    gen_buses = np.array(gen_bus_indices, dtype=np.int32)

    n_gen = gen_buses.size
    Zinv = np.zeros((n_gen, 4))
    D = np.zeros(n_gen)
    H = np.zeros(n_gen)
    Xqd_diff: np.ndarray | None = np.zeros(n_gen)
    params: Dict[str, np.ndarray] = {}
    x0: list[float] = []

    if generator_model == "transient":
        params_keys = [
            "X_d",
            "X_q",
            "X_d_dash",
            "X_q_dash",
            "Rs",
            "T_d0_dash",
            "T_q0_dash",
            "K_A",
            "T_A",
            "V_ref",
            "T_gov",
            "R_gov",
            "P_m_ref",
            "K_pss",
            "T_w",
            "omega_B",
        ]
        params = {key: np.zeros(n_gen) for key in params_keys}
        Xqd_diff = None

    for idx, bus_idx in enumerate(gen_buses):
        bus_full = keep_buses[bus_idx]
        vm = float(net.res_bus.vm_pu.iloc[bus_full])
        va = float(np.deg2rad(net.res_bus.va_degree.iloc[bus_full]))
        if idx == 0:
            p = float(net.res_ext_grid.p_mw.iloc[0])
            q = float(net.res_ext_grid.q_mvar.iloc[0])
        else:
            p = float(net.res_gen.p_mw.iloc[idx - 1])
            q = float(net.res_gen.q_mvar.iloc[idx - 1])
        params_base = synchronous_machine_params(idx)
        if generator_model == "transient":
            transient_params = {
                "H": params_base["H"],
                "D": params_base["D"],
                "X_d": params_base["Xd"],
                "X_q": params_base["Xq"],
                "X_d_dash": params_base["X_d_dash"],
                "X_q_dash": params_base["X_q_dash"],
                "T_d0_dash": params_base["Tdp"],
                "T_q0_dash": params_base["Tqp"],
                "Rs": params_base["Rs"],
                "f_base": 60.0,
            }
            init, params_upd = synchronous_initial_state_transient(
                p / net.sn_mva, q / net.sn_mva, vm, va, transient_params
            )
            x0.extend(np.asarray(init, dtype=float))
            mat = np.array(
                [
                    [params_upd["Rs"], -params_upd["X_q_dash"]],
                    [params_upd["X_d_dash"], params_upd["Rs"]],
                ],
                dtype=float,
            )
            Zinv[idx, :] = np.linalg.inv(mat).reshape(-1)
            D[idx] = params_upd.get("D", 0.0)
            H[idx] = params_upd.get("H", 0.0)
            for key in params:
                params[key][idx] = float(params_upd[key])
        else:
            init = np.asarray(
                synchronous_initial_state(p / net.sn_mva, q / net.sn_mva, vm, va, params_base)
            )
            x0.extend(init[:5])
            mat = np.array(
                [
                    [params_base["Rs"], -params_base["X_q_dash"]],
                    [params_base["X_d_dash"], params_base["Rs"]],
                ],
                dtype=float,
            )
            Zinv[idx, :] = np.linalg.inv(mat).reshape(-1)
            D[idx] = params_base.get("D", 0.0)
            H[idx] = params_base.get("H", 0.0)
            if Xqd_diff is not None:
                Xqd_diff[idx] = params_base["X_q_dash"] - params_base["X_d_dash"]

    load_p = np.zeros(len(keep_buses), dtype=float)
    load_q = np.zeros(len(keep_buses), dtype=float)
    if len(net.load):
        for bus, row in zip(net.load.bus.to_numpy(), net.res_load.itertuples(index=False)):
            idx = bus_map[int(bus)]
            load_p[idx] += row.p_mw / net.sn_mva
            load_q[idx] += row.q_mvar / net.sn_mva

    Vm = net.res_bus.vm_pu.values[keep_buses]
    Va = np.deg2rad(net.res_bus.va_degree.values[keep_buses])
    y0 = np.concatenate([Vm, Va])

    G, B = ensure_admittance_tables(net, keep_buses)

    state_size = 9 if generator_model == "transient" else 5

    return AssimuloSystemInputs(
        gen_buses=gen_buses,
        Zinv=Zinv.reshape(-1),
        D=D,
        H=H,
        Xqd_diff=Xqd_diff,
        load_p=load_p,
        load_q=load_q,
        G=G,
        B=B,
        x0=np.asarray(x0, dtype=float),
        y0=np.asarray(y0, dtype=float),
        generator_model=generator_model,
        state_size=state_size,
        params=params,
    )


def synchronous_machine_params(index: int) -> Dict[str, float]:
    """Return IEEE common synchronous machine parameters."""

    MACHINE_PARAMS = (
        {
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
        {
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
        {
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
    )
    return MACHINE_PARAMS[index % len(MACHINE_PARAMS)]


def ensure_admittance_tables(net, keep_buses: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return reduced conductance and susceptance matrices."""

    from pandapower.pypower.makeYbus import makeYbus

    keep_buses = list(keep_buses)
    NB = len(net.bus)
    all_buses = set(range(NB))
    elim = sorted(all_buses - set(keep_buses))
    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y = Ybus.toarray()
    if not elim:
        Y_red = Y[np.ix_(keep_buses, keep_buses)]
    else:
        Ykk = Y[np.ix_(keep_buses, keep_buses)]
        Yke = Y[np.ix_(keep_buses, elim)]
        Yek = Y[np.ix_(elim, keep_buses)]
        Yee = Y[np.ix_(elim, elim)]
        Y_red = Ykk - Yke @ np.linalg.solve(Yee, Yek)
    return np.real(Y_red), np.imag(Y_red)


def configure_simulator_event(
    sim,
    keep_buses: Sequence[int],
    event_spec: Dict[str, Any],
    *,
    generator_model: str = "classic",
) -> Tuple[str, float, Dict[str, Any]]:
    """Attach the requested disturbance to ``sim`` and return its payload."""

    event_type = str(event_spec["type"]).lower()
    if event_type not in SUPPORTED_EVENT_TYPES:
        raise ValueError(f"Unsupported event type '{event_type}'")

    event_time = float(event_spec["time"])
    bus_map = {bus: idx for idx, bus in enumerate(keep_buses)}

    if event_type == "mechanical-step":
        magnitude = float(event_spec["magnitude"])
        requested_bus = event_spec.get("target_bus")
        target_bus = None
        target_component = None

        if requested_bus is not None:
            try:
                requested_idx = bus_map[int(requested_bus)]
            except Exception:
                requested_idx = None
            else:
                comps = sim.network.components[requested_idx]
                for comp_idx, comp in enumerate(comps):
                    if getattr(comp, "n_states", 0) > 5 and not getattr(comp, "static", False):
                        target_bus = requested_idx
                        target_component = comp_idx
                        break

        if target_bus is None:
            for bus_idx, comps in enumerate(sim.network.components):
                for comp_idx, comp in enumerate(comps):
                    if getattr(comp, "n_states", 0) > 5 and not getattr(comp, "static", False):
                        target_bus = bus_idx
                        target_component = comp_idx
                        break
                if target_bus is not None:
                    break
        if target_bus is None:
            raise ValueError("No synchronous generator component found for step event")

        # Classic swing-equation generators store P_m at index 4 while the
        # higher-order transient model uses index 5.  Align the injected
        # disturbance with the active model so the RPNN solver experiences the
        # same mechanical step as Assimulo.
        model = str(generator_model).lower()
        if model not in {"classic", "transient"}:
            raise ValueError("generator_model must be 'classic' or 'transient'")
        pm_index = 5 if model == "transient" else 4
        sim.add_step_event(
            bus_idx=target_bus,
            comp_idx=target_component,
            indices=pm_index,
            deltas=magnitude,
            T_event=event_time,
        )
        payload = {
            "target_bus": target_bus,
            "target_component": target_component,
            "bus_original": keep_buses[target_bus],
            "magnitude": magnitude,
        }
        return event_type, event_time, payload

    if event_type == "line-outage":
        bus_i_orig = int(event_spec["bus_i"])
        bus_j_orig = int(event_spec["bus_j"])
        try:
            bus_i_idx = bus_map[bus_i_orig]
            bus_j_idx = bus_map[bus_j_orig]
        except KeyError as exc:
            raise ValueError(
                f"Bus {exc.args[0]} is eliminated by the Kron reduction; cannot apply event"
            ) from exc
        sim.add_line_outage(bus_i_idx, bus_j_idx, T_event=event_time)
        mods = [
            (int(i), int(j), float(dg), float(db))
            for (i, j, dg, db) in sim.events_network[-1]
        ]
        payload = {
            "bus_i_idx": bus_i_idx,
            "bus_j_idx": bus_j_idx,
            "bus_i_original": bus_i_orig,
            "bus_j_original": bus_j_orig,
            "network_mods": mods,
        }
        return event_type, event_time, payload

    # bus fault
    bus_orig = int(event_spec["bus"])
    try:
        bus_idx = bus_map[bus_orig]
    except KeyError as exc:
        raise ValueError(
            f"Bus {bus_orig} is eliminated by the Kron reduction; cannot apply fault"
        ) from exc
    g_fault = float(event_spec.get("fault_g", 0.0))
    b_fault = float(event_spec.get("fault_b", 0.0))
    sim.add_bus_short_circuit(bus_idx, g_fault, b_fault, T_event=event_time)
    mods = [
        (int(i), int(j), float(dg), float(db))
        for (i, j, dg, db) in sim.events_network[-1]
    ]
    payload = {
        "bus_idx": bus_idx,
        "bus_original": bus_orig,
        "fault_g": g_fault,
        "fault_b": b_fault,
        "network_mods": mods,
    }
    return event_type, event_time, payload


def _stitch_event_segments(pre, post):
    """Merge pre- and post-event solver trajectories.

    ``Assimulo`` (and the SciPy fallback) report the pre-event state at the
    event timestamp because the second integration run is restarted with the
    post-event initial condition.  For downstream comparisons with the RPNN
    solver we want the shared timestamp to carry the *post*-event values.  This
    helper copies the solver outputs, replaces the final sample of the
    pre-event slice with the initial post-event state, and returns concatenated
    arrays that drop the duplicate entry from the post-event slice.
    """

    t_pre = np.array(pre.t, dtype=float, copy=True)
    y_pre = np.array(pre.y, dtype=float, copy=True)
    y_alg_pre = np.array(pre.y_alg, dtype=float, copy=True)

    t_post = np.array(post.t, dtype=float, copy=True)
    y_post = np.array(post.y, dtype=float, copy=True)
    y_alg_post = np.array(post.y_alg, dtype=float, copy=True)

    if t_pre.size == 0:
        return t_post, y_post, y_alg_post
    if t_post.size == 0:
        return t_pre, y_pre, y_alg_pre

    y_pre[:, -1] = y_post[:, 0]
    y_alg_pre[:, -1] = y_alg_post[:, 0]
    t_pre[-1] = t_post[0]

    t = np.concatenate([t_pre, t_post[1:]])
    y = np.concatenate([y_pre, y_post[:, 1:]], axis=1)
    y_alg = np.concatenate([y_alg_pre, y_alg_post[:, 1:]], axis=1)
    return t, y, y_alg


def run_assimulo(
    system_inputs: AssimuloSystemInputs,
    times: np.ndarray,
    event_type: str,
    event_time: float,
    event_payload: Dict[str, Any],
    *,
    atol: float,
    rtol: float,
) -> Dict[str, Any]:
    """Integrate the DAE with Assimulo (or SciPy fallback)."""

    gen_buses = system_inputs.gen_buses
    nb = len(system_inputs.load_p)
    G_base = np.array(system_inputs.G, dtype=float, copy=True)
    B_base = np.array(system_inputs.B, dtype=float, copy=True)

    rhs = _combined_rhs(system_inputs)
    g_pre = _powerflow_eq(system_inputs)
    solver_pre = AssimuloDAESolver(rhs, g_pre)

    t_eval = np.asarray(times, dtype=float)
    eps = 1e-12
    mask_pre = t_eval <= event_time + eps
    t_eval1 = t_eval[mask_pre]
    if t_eval1.size < 2 or t_eval1[-1] < event_time - eps:
        t_eval1 = np.concatenate([t_eval1, [event_time]])
    mask_post = t_eval >= event_time - eps
    t_eval2 = t_eval[mask_post]
    if t_eval2.size == 0:
        t_eval2 = np.array([event_time])

    wall_start = time.perf_counter()

    sol1 = solver_pre.solve(
        (t_eval1[0], t_eval1[-1]),
        system_inputs.x0,
        y0=system_inputs.y0,
        t_eval=t_eval1,
        atol=atol,
        rtol=rtol,
    )

    x_event = sol1.y[:, -1].copy()
    y_event = sol1.y_alg[:, -1].copy()

    solver_cpu_time = float(getattr(sol1, "cpu_time", 0.0))

    if t_eval2.size > 1:
        if event_type == "mechanical-step":
            target_bus_idx = int(event_payload["target_bus"])
            matches = np.where(gen_buses == target_bus_idx)[0]
            if matches.size == 0:
                raise ValueError(
                    f"Generator bus {target_bus_idx} not found in Assimulo inputs"
                )
            gen_idx = int(matches[0])
            magnitude = float(event_payload["magnitude"])
            idx_offset = system_inputs.state_size * gen_idx
            # P_m sits at index 5 for the transient model and index 4 for classic
            p_m_index = idx_offset + (5 if system_inputs.generator_model == "transient" else 4)
            x_event[p_m_index] += magnitude
            solver_post = solver_pre
        elif event_type in ("line-outage", "bus-fault"):
            mods = event_payload.get("network_mods", [])
            G_post = G_base.copy()
            B_post = B_base.copy()
            for i, j, d_g, d_b in mods:
                G_post[int(i), int(j)] += float(d_g)
                B_post[int(i), int(j)] += float(d_b)
            system_inputs_post = replace(system_inputs, G=G_post, B=B_post)
            g_post = _powerflow_eq(system_inputs_post)
            solver_post = AssimuloDAESolver(rhs, g_post)
            # For network topology changes, we need to re-project algebraic vars
            # onto the new power flow manifold using y_event as initial guess
            y_event_for_post = None  # Will trigger re-projection
            y_guess_for_post = y_event
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported event type '{event_type}' for Assimulo run")

        # For network topology changes, re-project algebraic variables
        if event_type in ("line-outage", "bus-fault"):
            sol2 = solver_post.solve(
                (t_eval2[0], t_eval2[-1]),
                x_event,
                y0=None,  # Trigger re-projection
                y_guess=y_guess_for_post,
                t_eval=t_eval2,
                atol=atol,
                rtol=rtol,
            )
        else:
            sol2 = solver_post.solve(
                (t_eval2[0], t_eval2[-1]),
                x_event,
                y0=y_event,
                t_eval=t_eval2,
                atol=atol,
                rtol=rtol,
            )
        t, y, y_alg = _stitch_event_segments(sol1, sol2)
        solver_cpu_time += float(getattr(sol2, "cpu_time", 0.0))
        stats = _merge_stats(sol1.stats, sol2.stats)
    else:
        t = sol1.t
        y = sol1.y
        y_alg = sol1.y_alg
        stats = _merge_stats(sol1.stats)

    mag = y_alg[:nb]
    ang = y_alg[nb:]

    wall_elapsed = time.perf_counter() - wall_start

    return {
        "times": t,
        "states": y,
        "v_mag": mag,
        "v_ang": ang,
        "cpu_time": wall_elapsed,
        "solver_cpu_time": solver_cpu_time,
        "stats": stats,
    }


def compute_assimulo_currents(
    assimulo_result: Dict[str, Any],
    system_inputs: AssimuloSystemInputs,
    event_payload: Optional[Dict[str, Any]] = None,
) -> AssimuloCurrents:
    """Recompute network and component currents from an Assimulo trajectory.

    Parameters
    ----------
    assimulo_result : Dict[str, Any]
        Result dictionary from run_assimulo containing times, states, v_mag, v_ang.
    system_inputs : AssimuloSystemInputs
        System configuration (pre-event network topology).
    event_payload : Optional[Dict[str, Any]]
        If provided, contains 'event_time' and 'network_mods' for topology changes.
        For timesteps >= event_time, the modified G/B matrices will be used.
    """

    mag = np.asarray(assimulo_result["v_mag"], dtype=float)
    ang = np.asarray(assimulo_result["v_ang"], dtype=float)
    states = np.asarray(assimulo_result["states"], dtype=float)
    times = np.asarray(assimulo_result["times"], dtype=float)

    nb = mag.shape[0]
    n_times = times.size
    n_gen = int(np.asarray(system_inputs.gen_buses).size)

    currents_network = np.zeros((n_times, nb, 2), dtype=float)
    currents_components = np.zeros((n_times, nb, 2), dtype=float)

    load_p = np.array(system_inputs.load_p, dtype=float)
    load_q = np.array(system_inputs.load_q, dtype=float)
    S_load = load_p + 1j * load_q
    gen_buses = np.asarray(system_inputs.gen_buses, dtype=int)
    Zinv = np.asarray(system_inputs.Zinv, dtype=float)
    G_pre = np.asarray(system_inputs.G, dtype=float)
    B_pre = np.asarray(system_inputs.B, dtype=float)
    model = system_inputs.generator_model
    state_size = int(system_inputs.state_size)

    # Prepare post-event G/B matrices if event_payload is provided
    event_time = None
    G_post = G_pre
    B_post = B_pre
    if event_payload is not None:
        event_time = event_payload.get("event_time")
        network_mods = event_payload.get("network_mods", [])
        if network_mods:
            G_post = G_pre.copy()
            B_post = B_pre.copy()
            for i, j, d_g, d_b in network_mods:
                G_post[int(i), int(j)] += float(d_g)
                B_post[int(i), int(j)] += float(d_b)

    for idx in range(n_times):
        # Select correct G/B based on whether we're before or after the event
        if event_time is not None and times[idx] >= event_time:
            G = G_post
            B = B_post
        else:
            G = G_pre
            B = B_pre
        mag_step = mag[:, idx]
        ang_step = ang[:, idx]
        v_real = mag_step * np.cos(ang_step)
        v_imag = mag_step * np.sin(ang_step)

        i_real = G @ v_real - B @ v_imag
        i_imag = B @ v_real + G @ v_imag

        currents_network[idx, :, 0] = i_real
        currents_network[idx, :, 1] = i_imag

        V = mag_step * np.exp(1j * ang_step)
        with np.errstate(divide="ignore", invalid="ignore"):
            I_load = np.conj(
                np.divide(
                    S_load,
                    V,
                    out=np.zeros_like(S_load, dtype=complex),
                    where=np.abs(V) > 1e-12,
                )
            )
        ic_r = -I_load.real
        ic_i = -I_load.imag

        if n_gen:
            if model == "transient":
                for g in range(n_gen):
                    offset = g * state_size
                    # Extract states at current timestep idx
                    delta, _, E_d, E_q, _, _, _, _, _ = states[offset : offset + state_size, idx]
                    bus_idx = gen_buses[g]
                    V_t = mag_step[bus_idx]
                    theta = ang_step[bus_idx]
                    v1 = E_d - V_t * np.sin(delta - theta)
                    v2 = E_q - V_t * np.cos(delta - theta)
                    z = Zinv.reshape(n_gen, 2, 2)[g]
                    I_d = z[0, 0] * v1 + z[0, 1] * v2
                    I_q = z[1, 0] * v1 + z[1, 1] * v2
                    gamma = delta - np.pi / 2.0
                    I_D = I_d * np.cos(gamma) - I_q * np.sin(gamma)
                    I_Q = I_d * np.sin(gamma) + I_q * np.cos(gamma)
                    ic_r[bus_idx] += I_D
                    ic_i[bus_idx] += I_Q
            else:
                generator_currents(
                    n_gen,
                    states[:, idx],
                    gen_buses,
                    mag_step,
                    ang_step,
                    Zinv,
                    ic_r,
                    ic_i,
                    nb,
                )

        currents_components[idx, :, 0] = ic_r
        currents_components[idx, :, 1] = ic_i

    return AssimuloCurrents(network=currents_network, components=currents_components)


def build_event_spec_from_args(args: Any, event_type: str) -> Dict[str, Any]:
    """Convert CLI arguments into an event specification."""

    spec: Dict[str, Any] = {"type": event_type, "time": args.event_time}
    if event_type == "mechanical-step":
        spec["magnitude"] = args.event_magnitude
        spec["target_bus"] = getattr(args, "event_bus", 0)
    elif event_type == "line-outage":
        if args.line_bus_i is None or args.line_bus_j is None:
            raise ValueError("line-outage requires --line-bus-i and --line-bus-j")
        spec["bus_i"] = args.line_bus_i
        spec["bus_j"] = args.line_bus_j
    elif event_type == "bus-fault":
        if args.fault_bus is None:
            raise ValueError("bus-fault requires --fault-bus")
        spec["bus"] = args.fault_bus
        spec["fault_g"] = args.fault_g
        spec["fault_b"] = args.fault_b
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported event type '{event_type}'")
    return spec


def _combined_rhs(system_inputs: AssimuloSystemInputs):
    gen_buses = system_inputs.gen_buses
    n_gen = gen_buses.size
    nb = system_inputs.G.shape[0]
    model = system_inputs.generator_model

    if model == "transient":
        Zinv = system_inputs.Zinv.reshape(n_gen, 2, 2)
        params = system_inputs.params
        X_d = params["X_d"]
        X_q = params["X_q"]
        X_d_dash = params["X_d_dash"]
        X_q_dash = params["X_q_dash"]
        Rs = params["Rs"]
        H = system_inputs.H
        D = system_inputs.D
        T_d0_dash = params["T_d0_dash"]
        T_q0_dash = params["T_q0_dash"]
        K_A = params["K_A"]
        T_A = params["T_A"]
        V_ref = params["V_ref"]
        T_gov = params["T_gov"]
        R_gov = params["R_gov"]
        P_m_ref = params["P_m_ref"]
        K_pss = params["K_pss"]
        T_w = params["T_w"]
        omega_B = params["omega_B"]
        state_size = system_inputs.state_size

        def rhs(t, x, y):  # noqa: D401 - Assimulo signature
            mag = y[:nb]
            ang = y[nb:]
            out = np.zeros_like(x)
            for idx in range(n_gen):
                offset = idx * state_size
                delta, omega, E_d, E_q, E_fd, P_m, x_pss, _, _ = x[
                    offset : offset + state_size
                ]
                V_t = mag[gen_buses[idx]]
                theta = ang[gen_buses[idx]]
                v1 = E_d - V_t * np.sin(delta - theta)
                v2 = E_q - V_t * np.cos(delta - theta)
                z = Zinv[idx]
                I_d = z[0, 0] * v1 + z[0, 1] * v2
                I_q = z[1, 0] * v1 + z[1, 1] * v2
                P_e = E_d * I_d + E_q * I_q + (X_q_dash[idx] - X_d_dash[idx]) * I_d * I_q

                ddelta = omega
                domega = (omega_B[idx] / (2.0 * H[idx])) * (P_m - P_e - D[idx] * omega)
                dE_d = ((X_q[idx] - X_q_dash[idx]) * I_q - E_d) / T_q0_dash[idx]
                dE_q = (E_fd - E_q - (X_d[idx] - X_d_dash[idx]) * I_d) / T_d0_dash[idx]
                dx_pss = (omega - x_pss) / T_w[idx]
                V_pss = K_pss[idx] * x_pss
                dE_fd = (K_A[idx] * (V_ref[idx] - V_t + V_pss) - E_fd) / T_A[idx]
                dP_m = (P_m_ref[idx] - P_m - R_gov[idx] * omega) / T_gov[idx]

                out[offset : offset + state_size] = (
                    ddelta,
                    domega,
                    dE_d,
                    dE_q,
                    dE_fd,
                    dP_m,
                    dx_pss,
                    0.0,
                    0.0,
                )
            return out

        return rhs

    Zinv = system_inputs.Zinv
    D = system_inputs.D
    H = system_inputs.H
    Xqd_diff = system_inputs.Xqd_diff
    omega_B = 2 * np.pi * 50.0

    def rhs(t, x, y):  # noqa: D401 - Assimulo signature
        mag = y[:nb]
        ang = y[nb:]
        out = np.zeros_like(x)
        generator_rhs(n_gen, x, gen_buses, mag, ang, Zinv, D, H, Xqd_diff, omega_B, out)
        return out

    return rhs


def _powerflow_eq(system_inputs: AssimuloSystemInputs):
    gen_buses = system_inputs.gen_buses
    Zinv = system_inputs.Zinv
    nb = system_inputs.G.shape[0]
    n_gen = gen_buses.size
    S_load = (system_inputs.load_p + 1j * system_inputs.load_q).astype(complex)
    model = system_inputs.generator_model
    state_size = int(system_inputs.state_size)

    def g(t, x, y):  # noqa: D401 - Assimulo signature
        mag = y[:nb]
        ang = y[nb:]
        v_r = mag * np.cos(ang)
        v_i = mag * np.sin(ang)
        i_r = system_inputs.G @ v_r - system_inputs.B @ v_i
        i_i = system_inputs.B @ v_r + system_inputs.G @ v_i
        V = mag * np.exp(1j * ang)
        with np.errstate(divide="ignore", invalid="ignore"):
            I_load = np.conj(
                np.divide(
                    S_load,
                    V,
                    out=np.zeros_like(S_load, dtype=complex),
                    where=mag > 1e-12,
                )
            )
        ic_r = -I_load.real
        ic_i = -I_load.imag

        if n_gen:
            if model == "transient":
                z = Zinv.reshape(n_gen, 2, 2)
                for idx in range(n_gen):
                    offset = idx * state_size
                    delta, _, E_d, E_q, _, _, _, _, _ = x[offset : offset + state_size]
                    V_t = mag[gen_buses[idx]]
                    theta = ang[gen_buses[idx]]
                    v1 = E_d - V_t * np.sin(delta - theta)
                    v2 = E_q - V_t * np.cos(delta - theta)
                    I_d = z[idx, 0, 0] * v1 + z[idx, 0, 1] * v2
                    I_q = z[idx, 1, 0] * v1 + z[idx, 1, 1] * v2
                    gamma = delta - np.pi / 2.0
                    ic_r[gen_buses[idx]] += I_d * np.cos(gamma) - I_q * np.sin(gamma)
                    ic_i[gen_buses[idx]] += I_d * np.sin(gamma) + I_q * np.cos(gamma)
            else:
                generator_currents(n_gen, x, gen_buses, mag, ang, Zinv, ic_r, ic_i, nb)
        return np.concatenate([i_r - ic_r, i_i - ic_i])

    return g


def _merge_stats(*stats_seq: Any) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    for stats in stats_seq:
        if not stats:
            continue
        if isinstance(stats, dict):
            items = stats.items()
        else:
            try:
                items = stats.items()  # type: ignore[attr-defined]
            except AttributeError:
                if hasattr(stats, "keys"):
                    keys = list(stats.keys())  # type: ignore[attr-defined]
                    items = ((key, stats[key]) for key in keys)
                else:  # pragma: no cover - defensive
                    continue
        for k, v in items:
            key = str(k).strip().lower().replace(" ", "_")
            try:
                merged[key] = merged.get(key, 0.0) + float(v)
            except (TypeError, ValueError):
                continue
    return merged
