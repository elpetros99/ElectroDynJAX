"""Benchmark the reduced IEEE-9 bus system using Assimulo with C helpers."""

import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandapower as pp
import pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus

from time_domain_differentiable.numerics.cdae_funcs import (
    generator_currents,
    generator_rhs,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import (
    AssimuloDAESolver,
)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def kron_reduce(Y, keep, elim):
    if not elim:
        return Y[np.ix_(keep, keep)]
    Ykk = Y[np.ix_(keep, keep)]
    Yke = Y[np.ix_(keep, elim)]
    Yek = Y[np.ix_(elim, keep)]
    Yee = Y[np.ix_(elim, elim)]
    return Ykk - Yke @ np.linalg.solve(Yee, Yek)


def synchronous_initial_state(P, Q, V, theta, params):
    Vc = V * np.exp(1j * theta)
    Iinj = (P - 1j * Q) / np.conj(Vc)
    Vrot = Vc + (params["Rs"] + 1j * params["Xq"]) * Iinj
    delta = np.angle(Vrot)
    I_dq = Iinj * np.exp(-1j * (delta - np.pi / 2))
    V_dq = Vc * np.exp(-1j * (delta - np.pi / 2))
    E_d_p = (params["Xq"] - params["X_q_dash"]) * I_dq.imag
    E_q_p = V_dq.imag + params["Rs"] * I_dq.imag + params["X_d_dash"] * I_dq.real
    P_e = (
        E_d_p * I_dq.real
        + E_q_p * I_dq.imag
        + (params["X_q_dash"] - params["X_d_dash"]) * I_dq.real * I_dq.imag
    )
    return np.array([delta, 0.0, E_d_p, E_q_p, P_e, V, theta])


# ---------------------------------------------------------------------------
# Network construction
# ---------------------------------------------------------------------------

def build_system():
    net = pn.case9()
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    NB = len(net.bus)
    gen_buses_full = set(net.gen.bus.to_numpy())
    load_buses_full = set(net.load.bus.to_numpy())
    ext_bus = int(net.ext_grid.bus.iloc[0])
    keep = sorted(gen_buses_full.union(load_buses_full).union({ext_bus}))
    elim = sorted(set(range(NB)) - set(keep))

    Ybus, _, _ = makeYbus(net.sn_mva, net._ppc["bus"], net._ppc["branch"])
    Y_red = kron_reduce(Ybus.toarray(), keep, elim)
    G = np.real(Y_red)
    B = np.imag(Y_red)

    bus_map = {b: i for i, b in enumerate(keep)}
    gen_buses = np.array(
        [bus_map[ext_bus]] + [bus_map[int(b)] for b in net.gen.bus], dtype=np.int32
    )

    params = {
        0: dict(H=23.64, D=2.364, Xd=0.146, X_d_dash=0.0608, Xq=0.0969, X_q_dash=0.0969, Rs=0.0),
        1: dict(H=6.4, D=1.28, Xd=0.8958, X_d_dash=0.1198, Xq=0.8645, X_q_dash=0.1969, Rs=0.0),
        2: dict(H=3.01, D=0.903, Xd=1.3125, X_d_dash=0.1813, Xq=1.2578, X_q_dash=0.25, Rs=0.0),
    }

    n_gen = len(gen_buses)
    Zinv = np.zeros((n_gen, 4))
    D = np.zeros(n_gen)
    H = np.zeros(n_gen)
    Xqd_diff = np.zeros(n_gen)
    x0 = []
    for i, bus in enumerate(gen_buses):
        vm = float(net.res_bus.vm_pu.iloc[keep[bus]])
        va = float(np.deg2rad(net.res_bus.va_degree.iloc[keep[bus]]))
        if i == 0:
            p = float(net.res_ext_grid.p_mw.iloc[0])
            q = float(net.res_ext_grid.q_mvar.iloc[0])
        else:
            p = float(net.res_gen.p_mw.iloc[i - 1])
            q = float(net.res_gen.q_mvar.iloc[i - 1])
        init = synchronous_initial_state(p / net.sn_mva, q / net.sn_mva, vm, va, params[i])
        x0.extend(init[:5])
        mat = np.array([[params[i]["Rs"], -params[i]["X_q_dash"]], [params[i]["X_d_dash"], params[i]["Rs"]]])
        Zinv[i, :] = np.linalg.inv(mat).reshape(-1)
        D[i] = params[i]["D"]
        H[i] = params[i]["H"]
        Xqd_diff[i] = params[i]["X_q_dash"] - params[i]["X_d_dash"]
    x0 = np.array(x0, dtype=float)

    load_p = np.zeros(G.shape[0])
    load_q = np.zeros(G.shape[0])
    if len(net.load):
        load_buses = np.array([bus_map[int(b)] for b in net.load.bus], dtype=int)
        for bus, row in zip(load_buses, net.res_load.itertuples()):
            load_p[bus] += row.p_mw / net.sn_mva
            load_q[bus] += row.q_mvar / net.sn_mva

    Vm = net.res_bus.vm_pu.values[keep]
    Va = np.deg2rad(net.res_bus.va_degree.values[keep])
    y0 = np.concatenate([Vm, Va])
    return (
        gen_buses,
        Zinv.reshape(-1),
        D,
        H,
        Xqd_diff,
        load_p,
        load_q,
        G,
        B,
        x0,
        y0,
    )


# ---------------------------------------------------------------------------
# DAE functions
# ---------------------------------------------------------------------------

def combined_rhs(gen_buses, Zinv, D, H, Xqd_diff, nb):
    n_gen = gen_buses.size
    omega_B = 2 * np.pi * 50.0

    def rhs(t, x, y):
        mag, ang = y[:nb], y[nb:]
        out = np.zeros_like(x)
        generator_rhs(n_gen, x, gen_buses, mag, ang, Zinv, D, H, Xqd_diff, omega_B, out)
        return out

    return rhs


def powerflow_eq(gen_buses, Zinv, load_p, load_q, G, B):
    nb = G.shape[0]
    n_gen = gen_buses.size
    S_load = load_p + 1j * load_q

    def g(t, x, y):
        mag, ang = y[:nb], y[nb:]
        v_r = mag * np.cos(ang)
        v_i = mag * np.sin(ang)
        i_r = G @ v_r - B @ v_i
        i_i = B @ v_r + G @ v_i
        V = mag * np.exp(1j * ang)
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
        generator_currents(n_gen, x, gen_buses, mag, ang, Zinv, ic_r, ic_i, nb)
        return np.concatenate([i_r - ic_r, i_i - ic_i])

    return g


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main(*, atol: float = 1e-6, rtol: float = 1e-6):
    if os.environ.get("TDD_DRY_RUN") == "1":
        print("Dry run: skipping Assimulo DAE solve.")
        return dict(
            cpu_time=0.0,
            t=np.array([], dtype=float),
            v_mag=np.zeros((0, 0), dtype=float),
            v_ang=np.zeros((0, 0), dtype=float),
            net_current_mag=np.zeros((0, 0), dtype=float),
            net_current_ang=np.zeros((0, 0), dtype=float),
            components_currents_mag=np.zeros((0, 0), dtype=float),
            components_currents_ang=np.zeros((0, 0), dtype=float),
            diff_current_mag=np.zeros((0, 0), dtype=float),
            diff_current_ang=np.zeros((0, 0), dtype=float),
        )
    (
        gen_buses,
        Zinv,
        D,
        H,
        Xqd_diff,
        load_p,
        load_q,
        G,
        B,
        x0,
        y0,
    ) = build_system()
    rhs = combined_rhs(gen_buses, Zinv, D, H, Xqd_diff, G.shape[0])
    g = powerflow_eq(gen_buses, Zinv, load_p, load_q, G, B)
    solver = AssimuloDAESolver(rhs, g)

    t_span = (0.0, 1.0)
    t_event = 0.03
    n1 = 25
    t_eval1 = np.linspace(t_span[0], t_event, n1)
    sol1 = solver.solve((t_span[0], t_event), x0, y0=y0, t_eval=t_eval1, atol=atol, rtol=rtol)

    x_event = sol1.y[:, -1].copy()
    y_event = sol1.y_alg[:, -1].copy()
    x_event[4] += 0.5  # mechanical power step

    t_eval2 = np.linspace(t_event, t_span[1], 50 - n1 + 1)
    sol2 = solver.solve((t_event, t_span[1]), x_event, y0=y_event, t_eval=t_eval2, atol=atol, rtol=rtol)
    cpu_time = sol1.cpu_time + sol2.cpu_time

    t = np.concatenate([sol1.t, sol2.t[1:]])
    x = np.concatenate([sol1.y, sol2.y[:, 1:]], axis=1)
    y_alg = np.concatenate([sol1.y_alg, sol2.y_alg[:, 1:]], axis=1)
    nb = G.shape[0]
    mag = y_alg[:nb]
    ang = y_alg[nb:]
    v_r = mag * np.cos(ang)
    v_i = mag * np.sin(ang)
    i_r = G @ v_r - B @ v_i
    i_i = B @ v_r + G @ v_i
    n_steps = t.size
    ic_r = np.zeros_like(i_r)
    ic_i = np.zeros_like(i_i)
    S_load = load_p + 1j * load_q
    for k in range(n_steps):
        V = mag[:, k] * np.exp(1j * ang[:, k])
        with np.errstate(divide="ignore", invalid="ignore"):
            I_load = np.conj(
                np.divide(
                    S_load,
                    V,
                    out=np.zeros_like(S_load, dtype=complex),
                    where=np.abs(V) > 1e-12,
                )
            )
        ic_r[:, k] = -I_load.real
        ic_i[:, k] = -I_load.imag
        generator_currents(
            gen_buses.size,
            x[:, k],
            gen_buses,
            mag[:, k],
            ang[:, k],
            Zinv,
            ic_r[:, k],
            ic_i[:, k],
            nb,
        )
    diff_r = i_r - ic_r
    diff_i = i_i - ic_i
    net_current_mag = np.sqrt(i_r**2 + i_i**2)
    net_current_ang = np.arctan2(i_i, i_r)
    components_currents_mag = np.sqrt(ic_r**2 + ic_i**2)
    components_currents_ang = np.arctan2(ic_i, ic_r)
    diff_current_mag = np.sqrt(diff_r**2 + diff_i**2)
    diff_current_ang = np.arctan2(diff_i, diff_r)
    print(f"Assimulo solver CPU time: {cpu_time:.6f} s")
    return dict(
        t=t,
        v_mag=mag,
        v_ang=ang,
        net_current_mag=net_current_mag,
        net_current_ang=net_current_ang,
        components_currents_mag=components_currents_mag,
        components_currents_ang=components_currents_ang,
        diff_current_mag=diff_current_mag,
        diff_current_ang=diff_current_ang,
        cpu_time=cpu_time,
    )


if __name__ == "__main__":
    main()

