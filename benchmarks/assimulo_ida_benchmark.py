#!/usr/bin/env python3
"""Standalone Assimulo IDA benchmark for IEEE Case 9 with mechanical step.

Runs in Python 3.6 env with Assimulo installed. Outputs JSON results.
"""
import json
import time
import sys
import numpy as np

import pandapower as pp
import pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus

from assimulo.problem import Implicit_Problem
from assimulo.solvers import IDA

# ── IEEE Case 9 machine parameters (standard values) ──────────────────────
MACHINE_PARAMS = (
    {"H": 23.64, "D": 2.364, "Xd": 0.146, "X_d_dash": 0.0608,
     "Xq": 0.0969, "X_q_dash": 0.0969, "Tdp": 8.96, "Tqp": 0.31,
     "Rs": 0.0, "Pm": 0.71, "Ef": 1.08},
    {"H": 6.4, "D": 1.28, "Xd": 0.8958, "X_d_dash": 0.1198,
     "Xq": 0.8645, "X_q_dash": 0.1969, "Tdp": 6.0, "Tqp": 0.535,
     "Rs": 0.0, "Pm": 1.612, "Ef": 1.32},
    {"H": 3.01, "D": 0.903, "Xd": 1.3125, "X_d_dash": 0.1813,
     "Xq": 1.2578, "X_q_dash": 0.25, "Tdp": 5.89, "Tqp": 0.6,
     "Rs": 0.0, "Pm": 0.859, "Ef": 1.04},
)

omega_B = 2 * np.pi * 60.0


def build_case9():
    """Build IEEE case 9 and return reduced network data."""
    net = pn.case9()
    pp.runpp(net)

    # Keep buses with generators or loads
    # pandapower 2.7 case9 has sn_mva=1.0 but the system is 100 MVA base
    sn_mva = net.sn_mva if net.sn_mva > 10 else 100.0

    gen_buses_full = set()
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses_full.add(ext_bus)
    for b in net.gen.bus:
        gen_buses_full.add(int(b))
    load_buses = set(int(b) for b in net.load.bus)
    keep_buses = sorted(gen_buses_full | load_buses)
    bus_map = {b: i for i, b in enumerate(keep_buses)}
    nb = len(keep_buses)

    # Admittance matrix (Kron reduction)
    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y = Ybus.toarray()
    elim = sorted(set(range(len(net.bus))) - set(keep_buses))
    if elim:
        Ykk = Y[np.ix_(keep_buses, keep_buses)]
        Yke = Y[np.ix_(keep_buses, elim)]
        Yek = Y[np.ix_(elim, keep_buses)]
        Yee = Y[np.ix_(elim, elim)]
        Y_red = Ykk - Yke.dot(np.linalg.solve(Yee, Yek))
    else:
        Y_red = Y[np.ix_(keep_buses, keep_buses)]
    G = np.real(Y_red)
    B = np.imag(Y_red)

    # Generator data
    gen_bus_indices = [bus_map[ext_bus]]
    for b in net.gen.bus:
        gen_bus_indices.append(bus_map[int(b)])
    gen_buses = np.array(gen_bus_indices, dtype=np.int32)
    n_gen = len(gen_buses)

    Zinv = np.zeros((n_gen, 4))
    D_arr = np.zeros(n_gen)
    H_arr = np.zeros(n_gen)
    Xqd_diff = np.zeros(n_gen)

    x0_list = []
    for idx in range(n_gen):
        bus_full = keep_buses[gen_buses[idx]]
        vm = float(net.res_bus.vm_pu.iloc[bus_full])
        va = float(np.deg2rad(net.res_bus.va_degree.iloc[bus_full]))
        if idx == 0:
            p = float(net.res_ext_grid.p_mw.iloc[0]) / sn_mva
            q = float(net.res_ext_grid.q_mvar.iloc[0]) / sn_mva
        else:
            p = float(net.res_gen.p_mw.iloc[idx - 1]) / sn_mva
            q = float(net.res_gen.q_mvar.iloc[idx - 1]) / sn_mva
        params = MACHINE_PARAMS[idx % len(MACHINE_PARAMS)]

        # Classic sync gen initialization (5 states: delta, omega, E_d, E_q, Pm)
        V = vm * np.exp(1j * va)
        S = p + 1j * q
        I = np.conj(S / V)

        Xd = params["Xd"]
        Xq = params["Xq"]
        Xdp = params["X_d_dash"]
        Xqp = params["X_q_dash"]
        Rs = params["Rs"]

        Vrot = V + (Rs + 1j * Xq) * I
        delta = np.angle(Vrot)
        shift = delta - np.pi / 2.0
        I_dq = I * np.exp(-1j * shift)
        V_dq = V * np.exp(-1j * shift)
        Id = np.real(I_dq)
        Iq = np.imag(I_dq)
        # Match repo: E_d' = (Xq - X_q_dash) * Iq
        E_d = (Xq - Xqp) * Iq
        E_q = np.imag(V_dq) + Rs * Iq + Xdp * Id

        # Compute electrical power at steady state: Pm must equal Pe
        # Include Xqd_diff term in Pe (matches repo formulation)
        Pe = float(np.real(E_d * Id + E_q * Iq + (Xqp - Xdp) * Id * Iq))
        # omega=0 at steady state (deviation from nominal, not p.u.)
        x0_list.extend([float(delta), 0.0, float(E_d), float(E_q), Pe])

        mat = np.array([[Rs, -Xqp], [Xdp, Rs]])
        Zinv[idx] = np.linalg.inv(mat).reshape(-1)
        D_arr[idx] = params["D"]
        H_arr[idx] = params["H"]
        Xqd_diff[idx] = Xqp - Xdp

    # Load data
    load_p = np.zeros(nb)
    load_q = np.zeros(nb)
    for bus, row in zip(net.load.bus, net.res_load.itertuples(index=False)):
        idx = bus_map[int(bus)]
        load_p[idx] += row.p_mw / sn_mva
        load_q[idx] += row.q_mvar / sn_mva

    # Algebraic initial conditions (V_mag, V_ang)
    Vm = net.res_bus.vm_pu.values[keep_buses]
    Va = np.deg2rad(net.res_bus.va_degree.values[keep_buses])
    y0 = np.concatenate([Vm, Va])

    x0 = np.array(x0_list)

    return {
        "G": G, "B": B, "gen_buses": gen_buses, "Zinv": Zinv.reshape(-1),
        "D": D_arr, "H": H_arr, "Xqd_diff": Xqd_diff,
        "load_p": load_p, "load_q": load_q, "x0": x0, "y0": y0,
        "nb": nb, "n_gen": n_gen, "keep_buses": keep_buses,
    }


def make_rhs_and_pf(data):
    """Build RHS and power-flow residual functions for the DAE.

    Matches the formulation in solvers/assimulo/utils.py exactly:
    - ddelta = omega  (omega is the speed, not p.u. deviation)
    - domega = (omega_B / (2*H)) * (Pm - Pe - D*omega)
    - Pe includes Xqd_diff * Id * Iq term
    - Power flow uses current mismatch (I_network - I_components = 0)
    """
    gen_buses = data["gen_buses"]
    Zinv_flat = data["Zinv"]
    D_arr = data["D"]
    H_arr = data["H"]
    Xqd = data["Xqd_diff"]
    load_p = data["load_p"]
    load_q = data["load_q"]
    nb = data["nb"]
    n_gen = data["n_gen"]
    G = data["G"]
    B_mat = data["B"]
    S_load = (load_p + 1j * load_q).astype(complex)
    wB = 2.0 * np.pi * 50.0  # repo uses 50 Hz base

    def rhs(t, x, y):
        mag = y[:nb]
        ang = y[nb:]
        out = np.zeros_like(x)
        for i in range(n_gen):
            bus = gen_buses[i]
            delta, omega, E_d, E_q, P_m = x[5*i : 5*i + 5]
            V = mag[bus]
            theta = ang[bus]
            v1 = E_d - V * np.sin(delta - theta)
            v2 = E_q - V * np.cos(delta - theta)
            Zi = Zinv_flat[4*i : 4*i + 4]
            I_d = Zi[0]*v1 + Zi[1]*v2
            I_q = Zi[2]*v1 + Zi[3]*v2
            P_e = E_d*I_d + E_q*I_q + Xqd[i]*I_d*I_q
            out[5*i + 0] = omega
            out[5*i + 1] = (wB/(2.0*H_arr[i])) * (P_m - P_e - D_arr[i]*omega)
            out[5*i + 2] = 0.0
            out[5*i + 3] = 0.0
            out[5*i + 4] = 0.0
        return out

    def powerflow(t, x, y):
        mag = y[:nb]
        ang = y[nb:]
        v_r = mag * np.cos(ang)
        v_i = mag * np.sin(ang)
        # Network currents
        i_r = G.dot(v_r) - B_mat.dot(v_i)
        i_i = B_mat.dot(v_r) + G.dot(v_i)
        # Component currents (loads + generators)
        V = mag * np.exp(1j * ang)
        with np.errstate(divide="ignore", invalid="ignore"):
            I_load = np.conj(np.divide(
                S_load, V,
                out=np.zeros_like(S_load, dtype=complex),
                where=mag > 1e-12,
            ))
        ic_r = -I_load.real
        ic_i = -I_load.imag
        for i in range(n_gen):
            bus = gen_buses[i]
            delta, E_d, E_q = x[5*i + 0], x[5*i + 2], x[5*i + 3]
            Vt = mag[bus]
            theta = ang[bus]
            v1 = E_d - Vt * np.sin(delta - theta)
            v2 = E_q - Vt * np.cos(delta - theta)
            Zi = Zinv_flat[4*i : 4*i + 4]
            I_d = Zi[0]*v1 + Zi[1]*v2
            I_q = Zi[2]*v1 + Zi[3]*v2
            gamma = delta - np.pi / 2.0
            I_D = I_d * np.cos(gamma) - I_q * np.sin(gamma)
            I_Q = I_d * np.sin(gamma) + I_q * np.cos(gamma)
            ic_r[bus] += I_D
            ic_i[bus] += I_Q
        return np.concatenate([i_r - ic_r, i_i - ic_i])

    return rhs, powerflow


def run_assimulo_ida(data, duration, num_points, event_time, event_magnitude):
    """Run Assimulo IDA solver with mechanical step event."""
    rhs, pf = make_rhs_and_pf(data)
    nb = data["nb"]
    n_gen = data["n_gen"]
    x0 = data["x0"].copy()
    y0 = data["y0"].copy()
    n_x = x0.size
    n_y = y0.size

    t_eval = np.linspace(0, duration, num_points)
    t_pre = t_eval[t_eval <= event_time + 1e-12]
    if t_pre[-1] < event_time:
        t_pre = np.append(t_pre, event_time)
    t_post = t_eval[t_eval >= event_time - 1e-12]

    def make_residual(rhs_fn, pf_fn):
        def residual(t, z, z_dot):
            x = z[:n_x]
            y_alg = z[n_x:]
            xdot = z_dot[:n_x]
            return np.concatenate([xdot - rhs_fn(t, x, y_alg), pf_fn(t, x, y_alg)])
        return residual

    residual = make_residual(rhs, pf)
    algvar = np.concatenate([np.ones(n_x), np.zeros(n_y)])

    results = {"runs": []}

    # Pre-event
    z0 = np.concatenate([x0, y0])
    z0_dot = np.concatenate([rhs(0.0, x0, y0), np.zeros(n_y)])

    wall_start = time.time()
    cpu_start = time.process_time()

    problem = Implicit_Problem(residual, z0, z0_dot, t0=0.0)
    problem.algvar = algvar
    solver = IDA(problem)
    solver.atol = 1e-6
    solver.rtol = 1e-6
    solver.suppress_alg = True
    solver.verbosity = 50  # suppress output
    solver.maxsteps = 50000
    solver.inith = 1e-8  # very small initial step for stiff system

    try:
        t_res1, z_res1, _ = solver.simulate(event_time, len(t_pre) - 1)
    except Exception as e:
        print("First attempt failed: {}, retrying...".format(e), file=sys.stderr)
        # Retry with fresh solver and relaxed settings
        problem = Implicit_Problem(residual, z0, z0_dot, t0=0.0)
        problem.algvar = algvar
        solver = IDA(problem)
        solver.atol = 1e-4
        solver.rtol = 1e-4
        solver.maxord = 2
        solver.inith = 1e-10
        solver.maxsteps = 100000
        solver.suppress_alg = True
        solver.verbosity = 50
        t_res1, z_res1, _ = solver.simulate(event_time, len(t_pre) - 1)
    t_res1 = np.array(t_res1)
    z_res1 = np.array(z_res1)

    # Apply event: mechanical step on generator 0
    x_event = z_res1[-1, :n_x].copy()
    y_event = z_res1[-1, n_x:].copy()
    x_event[4] += event_magnitude  # Pm index for classic model, gen 0

    # Post-event
    z0_post = np.concatenate([x_event, y_event])
    z0_dot_post = np.concatenate([rhs(event_time, x_event, y_event), np.zeros(n_y)])

    problem2 = Implicit_Problem(residual, z0_post, z0_dot_post, t0=event_time)
    problem2.algvar = algvar
    solver2 = IDA(problem2)
    solver2.atol = 1e-6
    solver2.rtol = 1e-6
    solver2.suppress_alg = True
    solver2.verbosity = 50
    solver2.maxsteps = 50000
    solver2.inith = 1e-8

    try:
        t_res2, z_res2, _ = solver2.simulate(duration, len(t_post) - 1)
    except Exception as e:
        print("Post-event attempt failed: {}, retrying...".format(e), file=sys.stderr)
        problem2 = Implicit_Problem(residual, z0_post, z0_dot_post, t0=event_time)
        problem2.algvar = algvar
        solver2 = IDA(problem2)
        solver2.atol = 1e-4
        solver2.rtol = 1e-4
        solver2.maxord = 2
        solver2.inith = 1e-10
        solver2.maxsteps = 100000
        solver2.suppress_alg = True
        solver2.verbosity = 50
        t_res2, z_res2, _ = solver2.simulate(duration, len(t_post) - 1)
    t_res2 = np.array(t_res2)
    z_res2 = np.array(z_res2)

    cpu_time = time.process_time() - cpu_start
    wall_time = time.time() - wall_start

    # Stitch results
    z_res1[-1, :n_x] = x_event
    z_res1[-1, n_x:] = y_event
    t_all = np.concatenate([t_res1, t_res2[1:]])
    z_all = np.concatenate([z_res1, z_res2[1:]], axis=0)

    states = z_all[:, :n_x]
    v_mag = z_all[:, n_x:n_x + nb]
    v_ang = z_all[:, n_x + nb:]

    # Extract generator frequencies (omega is state index 1 for each gen)
    omegas = np.zeros((len(t_all), n_gen))
    deltas = np.zeros((len(t_all), n_gen))
    for g in range(n_gen):
        deltas[:, g] = states[:, g * 5]
        omegas[:, g] = states[:, g * 5 + 1]

    return {
        "times": t_all.tolist(),
        "v_mag": v_mag.tolist(),
        "v_ang": v_ang.tolist(),
        "omegas": omegas.tolist(),
        "deltas": deltas.tolist(),
        "states": states.tolist(),
        "cpu_time": cpu_time,
        "wall_time": wall_time,
        "n_gen": n_gen,
        "nb": nb,
    }


if __name__ == "__main__":
    DURATION = 2.0
    NUM_POINTS = 201
    EVENT_TIME = 0.3
    EVENT_MAG = 0.1

    print("Building IEEE Case 9...", file=sys.stderr)
    data = build_case9()

    print("Running Assimulo IDA solver...", file=sys.stderr)

    # Warm-up run
    _ = run_assimulo_ida(data, DURATION, NUM_POINTS, EVENT_TIME, EVENT_MAG)
    print("Warm-up done, running timed benchmark...", file=sys.stderr)

    # Multiple timed runs
    run_times = []
    result = None
    for i in range(5):
        r = run_assimulo_ida(data, DURATION, NUM_POINTS, EVENT_TIME, EVENT_MAG)
        run_times.append(r["wall_time"])
        if result is None:
            result = r
        print("  Run {}: {:.4f}s wall, {:.4f}s cpu".format(
            i + 1, r["wall_time"], r["cpu_time"]), file=sys.stderr)

    result["all_wall_times"] = run_times
    result["median_wall_time"] = float(np.median(run_times))
    result["mean_wall_time"] = float(np.mean(run_times))
    result["duration"] = DURATION
    result["num_points"] = NUM_POINTS
    result["event_time"] = EVENT_TIME
    result["event_magnitude"] = EVENT_MAG

    print(json.dumps(result))
    print("Done.", file=sys.stderr)
