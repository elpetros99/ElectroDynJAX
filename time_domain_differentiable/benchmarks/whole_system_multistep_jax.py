"""
JAX reimplementation of the multistep DAE collocation solver.

This version mirrors :mod:`whole_system_multistep.py` but replaces the Torch
machinery with JAX and relies on :mod:`optimistix` for solving the nonlinear
least-squares problems that arise on each time slab.  The physics of the
underlying IEEE-9 power system is unchanged.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# Compat shim for libraries expecting the old numpy.Inf alias (removed in NumPy 2)
if not hasattr(np, "Inf"):
    np.Inf = np.inf  # type: ignore[attr-defined]
if not hasattr(np, "PINF"):
    np.PINF = np.inf  # type: ignore[attr-defined]
if not hasattr(np, "NINF"):
    np.NINF = -np.inf  # type: ignore[attr-defined]

import pandapower as pp
import pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus

import jax
import jax.numpy as jnp
import jax.nn as jnn
import optimistix as optx
import lineax

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

OMEGA_BASE = 2.0 * math.pi * 60.0  # rad/s


def kron_reduce(Y: np.ndarray, keep: List[int], elim: List[int]) -> np.ndarray:
    """Kron-reduce ``Y`` eliminating the buses in ``elim``."""

    if len(elim) == 0:
        return Y[np.ix_(keep, keep)]
    Ykk = Y[np.ix_(keep, keep)]
    Yke = Y[np.ix_(keep, elim)]
    Yek = Y[np.ix_(elim, keep)]
    Yee = Y[np.ix_(elim, elim)]
    return Ykk - Yke @ np.linalg.inv(Yee) @ Yek


@dataclass
class MachineArray:
    H: jnp.ndarray
    D: jnp.ndarray
    Xd: jnp.ndarray
    Xd_prime: jnp.ndarray
    Xq: jnp.ndarray
    Xq_prime: jnp.ndarray
    Tdp: jnp.ndarray
    Tqp: jnp.ndarray
    Rs: jnp.ndarray
    Ef: jnp.ndarray
    Zinv: jnp.ndarray
    omega_B: float = OMEGA_BASE


@dataclass
class LoadArray:
    P: jnp.ndarray
    Q: jnp.ndarray


@dataclass
class EventSchedule:
    """Describe how a step event modifies the fixed integration grid."""

    t_grid: np.ndarray
    mask: np.ndarray
    delta: np.ndarray
    pm_index: int
    initial_delta: float


def _gen_on_bus_list(NB: int, gen_buses: np.ndarray) -> List[np.ndarray]:
    by_bus: List[List[int]] = [[] for _ in range(NB)]
    for gi, bus in enumerate(gen_buses):
        by_bus[int(bus)].append(int(gi))
    return [np.array(lst, dtype=int) for lst in by_bus]


def prepare_event_schedule(
    t_grid_host: np.ndarray,
    case_event: Dict | None,
    t0: float,
    tf: float,
) -> EventSchedule:
    """Return the fixed-grid event schedule for ``run_multistep``.

    The helper keeps the grid manipulation and mask bookkeeping in one place so
    it can be regression-tested without firing up the full JAX solver.
    """

    t_grid = np.asarray(t_grid_host, dtype=np.float64)
    pm_index = 0
    initial_delta = 0.0

    if case_event is None:
        mask = np.zeros(max(t_grid.shape[0] - 1, 0), dtype=bool)
        delta = np.zeros_like(mask, dtype=np.float64)
        return EventSchedule(t_grid, mask, delta, pm_index, initial_delta)

    t_event = float(case_event.get("t_event", 0.03))
    gen_idx = int(case_event.get("gen_idx", 0))
    pm_index = gen_idx * 5 + 4
    delta_pm = float(case_event.get("dPm", 0.5))

    event_step_index: int | None = None
    if (t_event > t0) and (t_event < tf):
        close = np.isclose(t_grid, t_event, atol=1e-12, rtol=0.0)
        if not np.any(close):
            t_grid = np.sort(np.concatenate([t_grid, [t_event]]))
            close = np.isclose(t_grid, t_event, atol=1e-12, rtol=0.0)
        idxs = np.nonzero(close)[0]
        if idxs.size:
            idx = int(idxs[-1])
            if idx > 0:
                event_step_index = idx - 1
    elif math.isclose(t_event, t0, rel_tol=0.0, abs_tol=1e-12):
        event_step_index = -1
    elif math.isclose(t_event, tf, rel_tol=0.0, abs_tol=1e-12):
        event_step_index = t_grid.shape[0] - 2

    mask = np.zeros(t_grid.shape[0] - 1, dtype=bool)
    delta = np.zeros(mask.shape[0], dtype=np.float64)

    if event_step_index is None:
        pass
    elif event_step_index < 0:
        initial_delta = delta_pm
    else:
        idx = min(event_step_index, mask.shape[0] - 1)
        mask[idx] = True
        delta[idx] = delta_pm

    return EventSchedule(t_grid, mask, delta, pm_index, initial_delta)


def initialize_voltages_and_machines(
    net,
    keep: List[int],
    gen_buses: np.ndarray,
    machine_params: Dict[int, Dict[str, float]],
    baseMVA: float,
) -> Tuple[List[Tuple[float, float]], List[None]]:
    """Populate per-bus voltages and machine steady-state variables."""

    NB = len(keep)
    gonbusb = _gen_on_bus_list(NB, gen_buses)

    Vm_vals = np.array(
        [float(net.res_bus.vm_pu.iloc[keep[i]]) for i in range(NB)], dtype=np.float64
    )
    Va_vals = np.array(
        [float(np.deg2rad(net.res_bus.va_degree.iloc[keep[i]])) for i in range(NB)],
        dtype=np.float64,
    )

    init_curve: List[Tuple[float, float]] = [(float(Vm_vals[i]), float(Va_vals[i])) for i in range(NB)]
    elms: List[None] = [None for _ in range(NB)]

    def pq_for_generator(gidx: int) -> Tuple[float, float]:
        if gidx == 0:
            p_mw = float(net.res_ext_grid.p_mw.iloc[0])
            q_mvar = float(net.res_ext_grid.q_mvar.iloc[0])
        else:
            row = net.res_gen.iloc[gidx - 1]
            p_mw = float(row.p_mw)
            q_mvar = float(row.q_mvar)
        return p_mw / baseMVA, q_mvar / baseMVA

    for bus_idx, gens in enumerate(gonbusb):
        if gens.size == 0:
            continue
        Vmag_bus = Vm_vals[bus_idx]
        Vang_bus = Va_vals[bus_idx]
        Vre = Vmag_bus * math.cos(Vang_bus)
        Vim = Vmag_bus * math.sin(Vang_bus)
        denom = max(Vmag_bus * Vmag_bus, 1e-9)

        for gidx in gens.tolist():
            mp = machine_params[gidx]
            P, Q = pq_for_generator(gidx)
            Ire = (P * Vre + Q * Vim) / denom
            Iim = (P * Vim - Q * Vre) / denom

            delta = Vang_bus
            ang = delta - Vang_bus
            s = math.sin(ang)
            c = math.cos(ang)
            Id = -s * Ire + c * Iim
            Iq = c * Ire + s * Iim

            Xd_prime = float(mp.get("Xd_prime", mp.get("X_d_dash", 0.0)))
            Xq_prime = float(mp.get("Xq_prime", mp.get("X_q_dash", 0.0)))
            Rs = float(mp.get("Rs", 0.0))

            Vd = Vmag_bus * s
            Vq = Vmag_bus * c
            E_d_prime = Vd + Rs * Id - Xq_prime * Iq
            E_q_prime = Vq + Rs * Iq + Xd_prime * Id
            Xd = float(mp["Xd"])
            E_fd = E_q_prime + (Xd - Xq_prime) * Id

            P_e = E_d_prime * Id + E_q_prime * Iq + (Xq_prime - Xd_prime) * Id * Iq

            mp.update(
                dict(
                    Pm=float(P_e),
                    Ef=float(E_fd),
                    delta=float(delta),
                    omega=0.0,
                    E_d_prime=float(E_d_prime),
                    E_q_prime=float(E_q_prime),
                )
            )

    return init_curve, elms


def _load_pandapower_case(case_name: str):
    """Return the pandapower network corresponding to *case_name*.

    Pandapower exposes multiple helper constructors (``case9``, ``case14``,
    ``case118``, ...).  Historically this module hard-coded support for only
    the 9- and 14-bus systems which meant that requesting, say, ``case118``
    silently fell back to ``case9``.  The adaptive benchmark then compared the
    9-bus adaptive trajectory against the 118-bus Assimulo reference which
    obviously produced wildly incompatible voltage arrays.  We resolve that by
    dynamically dispatching to the matching pandapower helper and surfacing a
    clear error if the requested case is unknown.
    """

    name = case_name.lower()
    candidates = [name]
    if not name.startswith("case"):
        candidates.append(f"case{name}")
    if name.startswith("case") and len(name) > 4:
        candidates.append(name[4:])

    for cand in dict.fromkeys(candidates):
        factory = getattr(pn, cand, None)
        if callable(factory):
            return factory()

    available = sorted(
        name for name in dir(pn) if name.startswith("case") and callable(getattr(pn, name))
    )
    raise ValueError(
        f"Unsupported pandapower case '{case_name}'. Available options include: {', '.join(available)}"
    )


def build_system_jax(case_name: str = "case9"):
    net = _load_pandapower_case(case_name)
    pp.runpp(net, init="flat", tolerance_mva=1e-12, calculate_voltage_angles=True)
    ppc = net._ppc
    baseMVA = ppc["baseMVA"]

    Y_full, _, _ = makeYbus(baseMVA, ppc["bus"], ppc["branch"])
    Y_full = Y_full.toarray()

    buses_all = list(range(Y_full.shape[0]))
    gen_buses_full = set(net.gen.bus.to_list()) | set(net.ext_grid.bus.to_list())
    load_mask = (net.load.p_mw.abs() > 0) | (net.load.q_mvar.abs() > 0)
    load_buses_full = set(net.load.loc[load_mask, "bus"].astype(int).to_list())
    zero_inj = set(buses_all) - gen_buses_full - load_buses_full

    keep = sorted(set(buses_all) - zero_inj)
    elim = sorted(zero_inj)

    Y_red = kron_reduce(Y_full, keep, elim)
    G = jnp.asarray(np.real(Y_red), dtype=jnp.float64)
    B = jnp.asarray(np.imag(Y_red), dtype=jnp.float64)
    NB = len(keep)

    gen_bus_idx_full = np.concatenate([
        np.array([int(net.ext_grid.bus.iloc[0])]),
        net.gen.bus.to_numpy().astype(int),
    ])
    gen_buses = np.array([keep.index(b) for b in gen_bus_idx_full if b in keep], dtype=int)
    Ng = len(gen_buses)

    mp_dict: Dict[int, Dict[str, float]] = {
        0: dict(H=23.64, D=2.364, Xd=0.146, Xd_prime=0.0608, Xq=0.0969, Xq_prime=0.0969, Tdp=8.96, Tqp=0.31, Rs=0.0, Ef=1.08),
        1: dict(H=6.4,   D=1.28,  Xd=0.8958,Xd_prime=0.1198, Xq=0.8645, Xq_prime=0.1969, Tdp=6.0,  Tqp=0.535, Rs=0.0, Ef=1.32),
        2: dict(H=3.01,  D=0.903, Xd=1.3125,Xd_prime=0.1813, Xq=1.2578, Xq_prime=0.25,   Tdp=5.89, Tqp=0.6,   Rs=0.0, Ef=1.04),
    }
    template_keys = sorted(mp_dict.keys())
    for i in range(Ng):
        if i not in mp_dict:
            tkey = template_keys[i % len(template_keys)]
            mp_dict[i] = dict(mp_dict[tkey])

    init_curve, _ = initialize_voltages_and_machines(net, keep, gen_buses, mp_dict, baseMVA)
    Vm0 = jnp.asarray([v for v, _ in init_curve], dtype=jnp.float64)
    Va0 = jnp.asarray([a for _, a in init_curve], dtype=jnp.float64)

    x0_list: List[float] = []
    for i in range(Ng):
        md = mp_dict[i]
        p_default = float(net.res_ext_grid.p_mw.iloc[0] / baseMVA) if i == 0 else float(net.res_gen.p_mw.iloc[i - 1] / baseMVA)
        x0_list.extend(
            [
                float(md.get("delta", 0.0)),
                float(md.get("omega", 0.0)),
                float(md.get("E_d_prime", 0.01)),
                float(md.get("E_q_prime", 1.02)),
                float(md.get("Pm", max(0.0, p_default))),
            ]
        )
    x0 = jnp.asarray(x0_list, dtype=jnp.float64)
    y0 = jnp.concatenate([Vm0, Va0])

    allowed = ["H", "D", "Xd", "Xd_prime", "Xq", "Xq_prime", "Tdp", "Tqp", "Rs", "Ef"]
    params = {name: jnp.asarray([mp_dict[i][name] for i in range(Ng)], dtype=jnp.float64) for name in allowed}
    Z = jnp.stack(
        [
            jnp.stack([params["Rs"], -params["Xq_prime"]], axis=-1),
            jnp.stack([params["Xd_prime"], params["Rs"]], axis=-1),
        ],
        axis=-2,
    )
    Zinv = jnp.linalg.inv(Z)
    machines = MachineArray(**params, Zinv=Zinv)

    P_bus = np.zeros(NB, dtype=np.float64)
    Q_bus = np.zeros(NB, dtype=np.float64)
    for _, row in net.load.iterrows():
        bus = int(row.bus)
        if bus in keep:
            idx = keep.index(bus)
            P_bus[idx] -= float(row.p_mw / baseMVA)
            Q_bus[idx] -= float(row.q_mvar / baseMVA)
    loads = LoadArray(P=jnp.asarray(P_bus, dtype=jnp.float64), Q=jnp.asarray(Q_bus, dtype=jnp.float64))

    return machines, loads, jnp.asarray(gen_buses, dtype=jnp.int32), G, B, x0, y0, keep


def make_f_g(machines: MachineArray, gen_buses: jnp.ndarray, loads: LoadArray, G: jnp.ndarray, B: jnp.ndarray):
    NB = G.shape[0]
    Ng = gen_buses.shape[0]

    def _currents(x_mat, Vmag, Vang):
        delta = x_mat[:, 0]
        Edp = x_mat[:, 2]
        Eqp = x_mat[:, 3]
        Vmag_gen = Vmag[gen_buses]
        Vang_gen = Vang[gen_buses]
        ang = delta - Vang_gen
        s = jnp.sin(ang)
        c = jnp.cos(ang)
        v1 = Edp - Vmag_gen * s
        v2 = Eqp - Vmag_gen * c
        Id = machines.Zinv[:, 0, 0] * v1 + machines.Zinv[:, 0, 1] * v2
        Iq = machines.Zinv[:, 1, 0] * v1 + machines.Zinv[:, 1, 1] * v2
        Ire = -s * Id + c * Iq
        Iim = c * Id + s * Iq
        return Id, Iq, Ire, Iim, ang

    def f(t, x, y):  # pylint: disable=unused-argument
        x_mat = x.reshape((Ng, 5))
        Vmag = y[:NB]
        Vang = y[NB:]
        Id, Iq, _, _, _ = _currents(x_mat, Vmag, Vang)
        Pm = x_mat[:, 4]
        delta = x_mat[:, 0]
        omega = x_mat[:, 1]
        Edp = x_mat[:, 2]
        Eqp = x_mat[:, 3]
        Vmag_gen = Vmag[gen_buses]
        Vang_gen = Vang[gen_buses]
        ang = delta - Vang_gen
        v1 = Edp - Vmag_gen * jnp.sin(ang)
        v2 = Eqp - Vmag_gen * jnp.cos(ang)
        Id = machines.Zinv[:, 0, 0] * v1 + machines.Zinv[:, 0, 1] * v2
        Iq = machines.Zinv[:, 1, 0] * v1 + machines.Zinv[:, 1, 1] * v2
        Pe = Edp * Id + Eqp * Iq + (machines.Xq_prime - machines.Xd_prime) * Id * Iq
        d_delta = omega
        d_omega = (machines.omega_B / (2.0 * machines.H)) * (Pm - Pe - machines.D * omega)
        dEdp = jnp.zeros_like(Edp)
        dEqp = jnp.zeros_like(Eqp)
        dPm = jnp.zeros_like(Pm)
        return jnp.stack([d_delta, d_omega, dEdp, dEqp, dPm], axis=1).reshape(-1)

    def g(t, x, y):  # pylint: disable=unused-argument
        x_mat = x.reshape((Ng, 5))
        Vmag = y[:NB]
        Vang = y[NB:]
        Vre = Vmag * jnp.cos(Vang)
        Vim = Vmag * jnp.sin(Vang)
        Ire_net = G @ Vre - B @ Vim
        Iim_net = B @ Vre + G @ Vim
        _, _, Ire_gen, Iim_gen, _ = _currents(x_mat, Vmag, Vang)
        Ire_comp = jnp.zeros(NB, dtype=Vmag.dtype).at[gen_buses].add(Ire_gen)
        Iim_comp = jnp.zeros(NB, dtype=Vmag.dtype).at[gen_buses].add(Iim_gen)
        c = jnp.cos(Vang)
        s = jnp.sin(Vang)
        Vmag_clip = jnp.clip(Vmag, 1e-6, None)
        Ire_load = (loads.P * c + loads.Q * s) / Vmag_clip
        Iim_load = (loads.P * s - loads.Q * c) / Vmag_clip
        Ire_comp = Ire_comp + Ire_load
        Iim_comp = Iim_comp + Iim_load
        return jnp.concatenate([Ire_net - Ire_comp, Iim_net - Iim_comp])

    return f, g


class SlabBasis:
    def __init__(self, xi: jnp.ndarray, L: int, act_type: int = 3):
        self.xi = xi
        self.L = L
        self.act_type = act_type
        if act_type == 3:
            centers = jnp.linspace(0.0, 1.0, L)
            self.b = jnp.clip(centers, 0.0, 1.0)
            gamma = jnp.linspace(0.01, 0.1, L)
            self.w = jnp.log(jnp.expm1(jnp.clip(gamma, a_min=1e-8)))
        else:
            key = jax.random.PRNGKey(0)
            self.w = jax.random.uniform(key, (L,), minval=-1.0, maxval=1.0)
            self.b = jax.random.uniform(key, (L,), minval=-1.0, maxval=1.0)
        self.H, self.Hd = self._prebuild_design()

    def _acti(self, xi, w, b):
        if self.act_type == 2:
            z = w * xi + b
            h = jnp.tanh(z)
            hd = (1.0 - h * h) * w
            return h, hd
        c = b
        g = jnn.softplus(w) + 1e-6
        d = xi - c
        h = jnp.exp(-g * d * d)
        hd = -2.0 * g * d * h
        return h, hd

    def _prebuild_design(self):
        act_over_wb = jax.vmap(lambda s: self._acti(s, self.w, self.b), in_axes=0, out_axes=(0, 0))
        h, hd = act_over_wb(self.xi)
        H = h - h[0]
        return H, hd

    def predict(self, betas_x, betas_y, x_left, y_left, t_left, t_right):
        X = self.H @ betas_x + x_left
        Y = self.H @ betas_y + y_left
        scale = (self.xi[-1] - self.xi[0]) / (t_right - t_left)
        dXdt = scale * (self.Hd @ betas_x)
        return X, Y, dXdt


@dataclass
class SlabProblemDAE:
    f: callable
    g: callable
    x0: jnp.ndarray
    y0: jnp.ndarray
    t: jnp.ndarray
    n_colloc: int = 30
    L: int = 30
    act_type: int = 3
    lambda_alg: float = 1.0

    def __post_init__(self):
        self.nx = int(self.x0.shape[0])
        self.ny = int(self.y0.shape[0])
        self.xi = jnp.linspace(0.0, 1.0, self.n_colloc)
        self.basis = SlabBasis(self.xi, self.L, self.act_type)

    def predict(self, k: int, betas_x: jnp.ndarray, betas_y: jnp.ndarray, x_left: jnp.ndarray, y_left: jnp.ndarray):
        t_left = self.t[k]
        t_right = self.t[k + 1]
        return self.basis.predict(betas_x, betas_y, x_left, y_left, t_left, t_right)


def solve_single_slab(
    problem: SlabProblemDAE,
    solver,
    k: int,
    x_left: jnp.ndarray,
    y_left: jnp.ndarray,
    betas_init_x: jnp.ndarray,
    betas_init_y: jnp.ndarray,
):
    def residuals(params, _unused):
        betas_x = params["betas_x"]
        betas_y = params["betas_y"]
        X, Y, dXdt = problem.predict(k, betas_x, betas_y, x_left, y_left)
        t_left = problem.t[k]
        t_right = problem.t[k + 1]
        tau = t_left + (t_right - t_left) * problem.xi

        def colloc_res(i):
            fx = problem.f(tau[i], X[i], Y[i])
            gy = problem.g(tau[i], X[i], Y[i])
            rx = dXdt[i] - fx
            ry = gy
            return jnp.concatenate([rx, jnp.sqrt(problem.lambda_alg) * ry])

        res = jax.vmap(colloc_res)(jnp.arange(problem.n_colloc))
        return res.reshape(-1)

    init_params = dict(betas_x=betas_init_x, betas_y=betas_init_y)
    sol = optx.least_squares(
        residuals,
        solver=solver,
        y0=init_params,
        args=None,
        max_steps=500,
        throw=False,
    )
    betas_x = sol.value["betas_x"]
    betas_y = sol.value["betas_y"]

    X, Y, _ = problem.predict(k, betas_x, betas_y, x_left, y_left,)
    x_right = X[-1]
    y_right = Y[-1]

    def residual_split(bx, by):
        Xc, Yc, dXdtc = problem.predict(k, bx, by, x_left, y_left)
        t_left = problem.t[k]
        t_right = problem.t[k + 1]
        tau = t_left + (t_right - t_left) * problem.xi

        def inner(i):
            fx = problem.f(tau[i], Xc[i], Yc[i])
            gy = problem.g(tau[i], Xc[i], Yc[i])
            return dXdtc[i] - fx, gy

        rx_vals, ry_vals = jax.vmap(inner)(jnp.arange(problem.n_colloc))
        rx_rms = jnp.sqrt(jnp.mean(rx_vals ** 2))
        ry_rms = jnp.sqrt(jnp.mean(ry_vals ** 2))
        return rx_rms, ry_rms

    rx_rms, ry_rms = residual_split(betas_x, betas_y)
    return betas_x, betas_y, x_right, y_right, rx_rms, ry_rms


def run_multistep(
    case_event: Dict | None = None,
    lambda_alg: float = 1.0,
    case_name: str = "case9",
    n_steps: int = 200,
    t_final: float = 1.0,
):
    machines, loads, gen_buses, G, B, x0, y0, keep = build_system_jax(case_name)
    f, g = make_f_g(machines, gen_buses, loads, G, B)

    t0, tf = 0.0, float(t_final)
    if n_steps < 2:
        raise ValueError("n_steps must be at least 2")

    # Construct the integration grid on the host so we can splice in event
    # timestamps when necessary.  Previously the mechanical-step disturbance was
    # applied at the right boundary of the slab containing ``t_event``.  When the
    # event occurred in the interior of a slab the state evolved without the jump
    # for the remainder of that interval, which explains the 1e-3–1e-5 errors the
    # user reported.  By inserting the event time into the grid we ensure a slab
    # terminates exactly at the disturbance, matching how Assimulo splits the
    # horizon and keeping the non-adaptive solver consistent with the adaptive one.
    t_grid_host = np.linspace(t0, tf, n_steps, dtype=np.float64)

    schedule = prepare_event_schedule(t_grid_host, case_event, t0, tf)

    t_grid = jnp.asarray(schedule.t_grid)
    n_steps = int(t_grid.shape[0])

    if schedule.initial_delta:
        x0 = x0.at[schedule.pm_index].add(schedule.initial_delta)

    problem = SlabProblemDAE(
        f,
        g,
        x0,
        y0,
        t_grid,
        n_colloc=8,
        L=8,
        act_type=3,
        lambda_alg=lambda_alg,
    )

    base_solver = optx.LevenbergMarquardt(
        rtol=1e-8,
        atol=1e-8,
        linear_solver=lineax.AutoLinearSolver(well_posed=False),
    )
    solver = optx.BestSoFarLeastSquares(base_solver)

    zeros_bx = jnp.zeros((problem.L, problem.nx))
    zeros_by = jnp.zeros((problem.L, problem.ny))

    event_mask = jnp.asarray(schedule.mask, dtype=bool)
    event_delta = jnp.asarray(schedule.delta, dtype=jnp.float64)
    pm_index = schedule.pm_index

    scan_inputs = dict(
        step=jnp.arange(n_steps - 1, dtype=jnp.int32),
        event_mask=event_mask,
        event_delta=event_delta,
    )

    def scan_body(carry, inputs):
        x_left, y_left, betas_prev_x, betas_prev_y, has_prev = carry
        k = inputs["step"]
        mask = inputs["event_mask"]
        delta_pm = inputs["event_delta"]

        betas_init_x = jnp.where(has_prev, betas_prev_x, zeros_bx)
        betas_init_y = jnp.where(has_prev, betas_prev_y, zeros_by)

        betas_x, betas_y, x_right_raw, y_right, rx_rms, ry_rms = solve_single_slab(
            problem,
            solver,
            k,
            x_left,
            y_left,
            betas_init_x,
            betas_init_y,
        )

        def apply_delta(x_vec):
            return x_vec.at[pm_index].add(delta_pm)

        x_right = jax.lax.cond(
            mask, apply_delta, lambda x_vec: x_vec, x_right_raw
        )

        betas_next_x = jnp.where(mask, zeros_bx, betas_x)
        betas_next_y = jnp.where(mask, zeros_by, betas_y)
        has_prev_next = jnp.logical_not(mask)

        carry_next = (x_right, y_right, betas_next_x, betas_next_y, has_prev_next)
        outputs = dict(
            x=x_right,
            y=y_right,
            rx=rx_rms,
            ry=ry_rms,
            event_applied=mask,
        )
        return carry_next, outputs

    init_carry = (x0, y0, zeros_bx, zeros_by, jnp.array(False, dtype=bool))

    def scan_fn(carry, inputs):
        return jax.lax.scan(scan_body, carry, inputs)

    run_scan = jax.jit(scan_fn)

    print("Starting JAX scan...", flush=True)
    t_compile_start = time.perf_counter()
    scan_executable = run_scan.lower(init_carry, scan_inputs).compile()
    t_compile_end = time.perf_counter()
    print(
        f"JIT compilation finished in {t_compile_end - t_compile_start:.3f} s",
        flush=True,
    )

    t_run_start = time.perf_counter()
    carry_final, outputs = scan_executable(init_carry, scan_inputs)

    def _block_until_ready(x):
        if hasattr(x, "block_until_ready"):
            x.block_until_ready()
        return x

    jax.tree_util.tree_map(_block_until_ready, (carry_final, outputs))
    t_run_end = time.perf_counter()
    print(f"Execution finished in {t_run_end - t_run_start:.3f} s", flush=True)

    X_hist = outputs["x"]
    Y_hist = outputs["y"]
    rx_hist = outputs["rx"]
    ry_hist = outputs["ry"]
    event_hist = outputs["event_applied"]

    X_endpoints = jnp.concatenate([x0[None, :], X_hist], axis=0)
    Y_endpoints = jnp.concatenate([y0[None, :], Y_hist], axis=0)

    rx_host = np.asarray(rx_hist)
    ry_host = np.asarray(ry_hist)
    event_host = np.asarray(event_hist)
    for k in range(n_steps - 1):
        suffix = " (event)" if event_host[k] else ""
        print(f"[slab {k:3d}] rx={rx_host[k]:.3e} ry={ry_host[k]:.3e}{suffix}", flush=True)

    return t_grid, X_endpoints, Y_endpoints, rx_hist, ry_hist


if __name__ == "__main__":
    Ts, Xs, Ys, rx, ry = run_multistep(
        case_event={"t_event": 0.03, "dPm": 0.5}, lambda_alg=1.0, n_steps=5
    )
    print("Finished. Shapes:", Ts.shape, Xs.shape, Ys.shape)
    print(
        "||x(T)||=",
        float(jnp.linalg.norm(Xs[-1])),
        "  ||y(T)||=",
        float(jnp.linalg.norm(Ys[-1])),
    )
    print("Final residuals:", float(rx[-1]), float(ry[-1]))

    t_host = np.asarray(jax.device_get(Ts))
    x_host = np.asarray(jax.device_get(Xs))
    y_host = np.asarray(jax.device_get(Ys))
    rx_host = np.asarray(jax.device_get(rx))
    ry_host = np.asarray(jax.device_get(ry))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(t_host, x_host)
    axes[0].set_ylabel("States")
    axes[0].set_title("Differential state trajectories")

    axes[1].plot(t_host, y_host)
    axes[1].set_ylabel("Algebraic")
    axes[1].set_title("Algebraic variable trajectories")

    axes[2].plot(t_host[1:], rx_host, label="||rx||")
    axes[2].plot(t_host[1:], ry_host, label="||ry||")
    axes[2].set_ylabel("Residual")
    axes[2].set_xlabel("Time [s]")
    axes[2].set_title("Slab RMS residuals")
    axes[2].set_yscale("log")

    for ax in axes:
        ax.grid(True)

    fig.tight_layout()
    plot_path = "multistep_results.png"
    fig.savefig(plot_path, dpi=200)
    print(f"Saved summary plots to {plot_path}")
    plt.close(fig)
