"""Adaptive multistep solver for the IEEE 9/14-bus DAEs.

This script reuses the exact multistep machinery that powers
``benchmark_inverter_diffrax_vs_multistep`` but swaps in the full power
system DAEs from :mod:`whole_system_multistep_jax`.  The solver operates
entirely in JAX, uses Optimistix' optimistic solvers on every slab, runs
the PI-based adaptive controller, and keeps the randomised feature
generation and two-endpoint continuation initialisation intact.

Running the script will warm up (compile) the adaptive solver, execute an
adaptive run, print summary statistics, and persist the trajectories plus
per-step residual diagnostics to CSV.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax
import numpy as np
import optimistix as optx
import pandas as pd
from jax import lax, random, vmap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent))
    from whole_system_multistep_jax import SlabBasis, build_system_jax, make_f_g
else:
    from .whole_system_multistep_jax import SlabBasis, build_system_jax, make_f_g


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Knobs shared with the inverter benchmark multistep solver."""

    t0: float = 0.0
    t_final: float = 1.0
    n_colloc: int = 8
    basis_L: int = 8
    feature_kind: str = "rbf"  # "rbf", "tanh", or "fourier"
    lambda_alg: float = 1.0
    dt_min: float = 5e-5
    dt0_safety: float = 1.0
    nu_max: int = 5
    facmin: float = 0.2
    fac: float = 0.9
    facmax: float = 2.1
    atol: float = 1e-5
    rtol: float = 1e-6
    pi_atol: float = 1e-2
    pi_rtol: float = 1e-5
    pi_err_floor: float = 1e-3
    tau_relax: float = 100.0
    seed: int = 0
    max_newton_steps: int = 300
    event_time: Optional[float] = 0.03
    event_gen_idx: int = 0
    event_delta_pm: float = 0.5


# ---------------------------------------------------------------------------
# Multistep feature generation
# ---------------------------------------------------------------------------


def _features_fourier(tt, tk1, tk2, b, w):
    arg = (tt[:, None] - tk1) * w[None, :] + b[None, :]
    PHI = jnp.cos(arg)
    PHI_t = -w[None, :] * jnp.sin(arg)
    phi_end = jnp.cos((tk2 - tk1) * w + b)
    return PHI, PHI_t, phi_end


def build_fourier_features(tk1, dt, xi, L, key_step, dt_min):
    """Random Fourier features (retained for compatibility)."""

    tk2 = tk1 + dt
    tt = tk1 + dt * xi
    key_phase, key_freq = random.split(key_step)
    delta = jnp.maximum(dt / jnp.maximum(L - 1, 1), dt_min)
    w_max = jnp.pi / delta
    b = random.uniform(key_phase, (L,), minval=0.0, maxval=2.0 * jnp.pi)
    w = random.uniform(key_freq, (L,), minval=-w_max, maxval=w_max)
    PHI, PHI_t, phi_end = _features_fourier(tt, tk1, tk2, b, w)
    return tt, PHI, PHI_t, phi_end, b, w


build_fourier_features_jit = eqx.filter_jit(build_fourier_features)


# ---------------------------------------------------------------------------
# Helper utilities shared with the benchmark solver
# ---------------------------------------------------------------------------


def initial_dt_estimate(f, x0, y0, t0, atol, rtol):
    sc = atol + rtol * jnp.abs(x0)
    m = x0.size
    f0 = f(t0, x0, y0)
    d0 = (1.0 / m) * jnp.linalg.norm(x0 / sc)
    d1 = (1.0 / m) * jnp.linalg.norm(f0 / sc)
    h0 = jnp.where(jnp.minimum(d0, d1) < 1e-5, 1e-6, 0.01 * d0 / (d1 + 1e-30))
    x1 = x0 + h0 * f0
    f1 = f(t0 + h0, x1, y0)
    d2 = (1.0 / m) * jnp.linalg.norm(f1 / sc)
    d2h = d2 / (h0 + 1e-30)
    h1 = jnp.where(
        jnp.maximum(d1, d2h) < 1e-15,
        jnp.maximum(1e-6, h0 * 1e-3),
        (0.01 / jnp.maximum(d1, d2h + 1e-30)) ** (1.0 / 6.0),
    )
    return jnp.minimum(100.0 * h0, h1)


def scaled_norm(vec, ref, atol, rtol):
    sc = atol + rtol * jnp.abs(ref)
    sc = jnp.maximum(sc, 1e-12)
    return jnp.linalg.norm(vec / sc.reshape(-1), ord=2) / jnp.sqrt(vec.size)


def stepsize_controller_pi(
    dudt_pred,
    residuals_x,
    residuals_y,
    tk1,
    dt_k,
    nu,
    failed,
    prev_err,
    x_end,
    y_end,
    cfg: Config,
    t_end,
):
    res_final = jnp.concatenate(
        [residuals_x[-1], jnp.sqrt(cfg.lambda_alg) * residuals_y[-1]]
    )
    ref = jnp.concatenate([x_end, y_end])
    err = scaled_norm(res_final, ref, cfg.pi_atol, cfg.pi_rtol)

    kP, kI = 0.7, 0.3
    p = (nu + 1.0)
    # Clamp the stored PI error so we can grow the step again once the residuals
    # drop back below ``pi_err_floor`` (e.g. after landing an event).
    prev_err_safe = jnp.maximum(prev_err, cfg.pi_err_floor)
    gainP = (1.0 / jnp.maximum(err, 1e-16)) ** (kP / p)
    gainI = (1.0 / jnp.maximum(prev_err_safe, 1.0e-16)) ** (kI / p)
    raw_inc = gainP * gainI
    veto_not_much_better = jnp.where(err >= 0.2 * prev_err_safe, 1.0, raw_inc)
    veto_increase = jnp.where(err > prev_err_safe, 1.0, veto_not_much_better)
    veto_small = jnp.where(err > 1e-3, 1.0, veto_increase)
    step_inc = jnp.clip(veto_small, a_min=cfg.facmin, a_max=cfg.facmax)
    dt_new_prop = dt_k * cfg.fac * step_inc

    eps = 1e-14
    sc = cfg.atol + cfg.rtol * jnp.maximum(jnp.abs(x_end), 1e-12)
    speed = jnp.maximum(jnp.abs(dudt_pred[-1]), eps)
    tau = jnp.min(sc / speed)
    dt_tau = jnp.maximum(tau, cfg.tau_relax * dt_k)

    remain = t_end - tk1
    dt_new = jnp.minimum(dt_new_prop, dt_tau)
    dt_new = jnp.where(
        remain <= 0.0,
        0.0,
        jnp.where(
            remain <= cfg.dt_min,
            jnp.maximum(remain, 1e-12),
            jnp.clip(dt_new, cfg.dt_min, remain),
        ),
    )

    failed_val = jnp.isnan(err) | jnp.isinf(err)
    failed_any = failed | failed_val
    accept = (err < 1.0) & (~failed_any)
    return dt_new, accept, err, dt_tau


def continuation_init_2pt(
    prev_betas: jnp.ndarray,
    dpsi0: jnp.ndarray,
    dpsi1: jnp.ndarray,
    phi0: jnp.ndarray,
    phi1: jnp.ndarray,
    lam: float = 1e-3,
    w_left: float = 1.0,
    w_right: float = 1.0,
):
    L = phi0.shape[0]
    G = (
        lam * jnp.eye(L)
        + w_left * (phi0[:, None] @ phi0[None, :])
        + w_right * (phi1[:, None] @ phi1[None, :])
    )

    def solve_dim(prev_col, d0, d1):
        rhs = lam * prev_col + w_left * phi0 * d0 + w_right * phi1 * d1
        return jnp.linalg.solve(G, rhs)

    return jax.vmap(solve_dim, in_axes=(1, 0, 0), out_axes=1)(prev_betas, dpsi0, dpsi1)


# ---------------------------------------------------------------------------
# DAE loss and solver construction
# ---------------------------------------------------------------------------


class SlabParams(eqx.Module):
    betas_x: jnp.ndarray
    betas_y: jnp.ndarray


def make_dae_loss(f, g, sqrt_lambda, slab_basis: SlabBasis | None):
    if slab_basis is None:
        @eqx.filter_jit
        def residuals(params: SlabParams, args):
            x_left, y_left, tk, dt, tt, PHI, PHI_t = args

            t_rel = (tt - tk)[:, None]
            betas_x = params.betas_x
            betas_y = params.betas_y

            X = x_left + t_rel * (PHI @ betas_x)
            Y = y_left + t_rel * (PHI @ betas_y)
            dXdt = (PHI @ betas_x) + t_rel * (PHI_t @ betas_x)

            fx = vmap(f)(tt, X, Y)
            gy = vmap(g)(tt, X, Y)
            rx = dXdt - fx
            residual = jnp.concatenate([rx, sqrt_lambda * gy], axis=-1)
            return residual.reshape(-1), (rx, gy, dXdt, X, Y)

        return residuals

    xi = slab_basis.xi
    H = slab_basis.H
    Hd = slab_basis.Hd

    @eqx.filter_jit
    def residuals(params: SlabParams, args):
        x_left, y_left, tk, dt = args
        betas_x = params.betas_x
        betas_y = params.betas_y

        scale = (xi[-1] - xi[0]) / dt
        X = x_left + H @ betas_x
        Y = y_left + H @ betas_y
        dXdt = scale * (Hd @ betas_x)
        tt = tk + (dt) * xi

        fx = vmap(f)(tt, X, Y)
        gy = vmap(g)(tt, X, Y)
        rx = dXdt - fx
        residual = jnp.concatenate([rx, sqrt_lambda * gy], axis=-1)
        return residual.reshape(-1), (rx, gy, dXdt, X, Y)

    return residuals


def build_adaptive_solver(f, g, x0, y0, cfg: Config):
    nx = x0.shape[0]
    ny = y0.shape[0]
    x_colloc = jnp.linspace(0.0, 1.0, cfg.n_colloc)
    key0 = random.PRNGKey(cfg.seed)

    feature_kind = cfg.feature_kind.lower()
    feature_map = {"rbf": 0, "tanh": 1}
    if feature_kind not in feature_map:
        raise ValueError(f"Unsupported feature kind: {cfg.feature_kind}")
    kind_id = feature_map[feature_kind]
    slab_basis = SlabBasis(x_colloc, cfg.basis_L, act_type=3 if feature_kind == "rbf" else 2)

    dt_init = initial_dt_estimate(f, x0, y0, cfg.t0, cfg.pi_atol, cfg.pi_rtol)
    dt0 = jnp.maximum(cfg.dt_min, cfg.dt0_safety * dt_init)

    sqrt_lambda = jnp.sqrt(cfg.lambda_alg)
    loss_fn = make_dae_loss(f, g, sqrt_lambda, slab_basis)
    base_solver = optx.Chord(
        rtol=1e-1,
        atol=1e-1,
        cauchy_termination=True,
        linear_solver=lineax.AutoLinearSolver(well_posed=False),
    )
    slab_solver = optx.BestSoFarLeastSquares(base_solver)

    event_enabled = cfg.event_time is not None
    event_time = float(cfg.event_time) if event_enabled else 0.0
    event_delta = float(cfg.event_delta_pm)
    event_time_arr = jnp.array(event_time, dtype=jnp.float64)
    event_delta_arr = jnp.array(event_delta, dtype=jnp.float64)
    pm_index = int(cfg.event_gen_idx * 5 + 4)
    if event_enabled and (pm_index < 0 or pm_index >= nx):
        raise ValueError(
            "event_gen_idx is incompatible with the number of generator states"
        )
    event_enabled_flag = jnp.array(event_enabled, dtype=jnp.bool_)

    worst_case_steps = int(jnp.ceil((cfg.t_final - cfg.t0) / cfg.dt_min)) + 10
    x_hist = jnp.zeros((worst_case_steps + 1, nx))
    y_hist = jnp.zeros((worst_case_steps + 1, ny))
    t_hist = jnp.zeros((worst_case_steps + 1,))
    betas_hist_x = jnp.zeros((worst_case_steps + 1, cfg.basis_L, nx))
    betas_hist_y = jnp.zeros((worst_case_steps + 1, cfg.basis_L, ny))
    c_hist = jnp.zeros((worst_case_steps + 1, cfg.basis_L))
    s_hist = jnp.zeros((worst_case_steps + 1, cfg.basis_L))
    rx_hist = jnp.zeros((worst_case_steps + 1,))
    ry_hist = jnp.zeros((worst_case_steps + 1,))
    dt_hist = jnp.zeros((worst_case_steps + 1,))
    tau_hist = jnp.zeros((worst_case_steps + 1,))
    event_hist = jnp.zeros((worst_case_steps + 1,), dtype=jnp.bool_)

    def inner_body(carry):
        (
            dt_k,
            nu,
            x_prev,
            y_prev,
            t_k,
            params_prev,
            accepted,
            key,
            acc_inc,
            rej_inc,
            dt_used,
            has_prev,
            prev_err,
            c_step,
            s_step,
            rx_rms_prev,
            ry_rms_prev,
            tau_prev,
        ) = carry

        key, _ = random.split(key)
        scale = (slab_basis.xi[-1] - slab_basis.xi[0]) / dt_k
        phi0 = scale * slab_basis.Hd[0]
        phi1 = scale * slab_basis.Hd[-1]
        c = jnp.zeros((cfg.basis_L,))
        s = jnp.zeros((cfg.basis_L,))

        dpsi0 = f(t_k, x_prev, y_prev)
        state_euler = x_prev + dt_k * dpsi0
        dpsi1 = f(t_k + dt_k, state_euler, y_prev)

        betas_x0 = continuation_init_2pt(
            params_prev.betas_x,
            dpsi0,
            dpsi1,
            phi0,
            phi1,
        )
        betas_y0 = jnp.where(has_prev, params_prev.betas_y, jnp.zeros_like(params_prev.betas_y))

        init_params = SlabParams(betas_x=betas_x0, betas_y=betas_y0)

        sol = optx.least_squares(
            loss_fn,
            slab_solver,
            init_params,
            args=(x_prev, y_prev, t_k, dt_k),
            has_aux=True,
            max_steps=cfg.max_newton_steps,
            throw=False,
        )

        params_new = sol.value
        rx_vals, ry_vals, dXdt_vals, X_vals, Y_vals = sol.aux

        x_next = X_vals[-1]
        y_next = Y_vals[-1]
        rx_rms = jnp.sqrt(jnp.mean(rx_vals**2))
        ry_rms = jnp.sqrt(jnp.mean(ry_vals**2))

        failed = (
            jnp.isnan(rx_vals).any()
            | jnp.isnan(ry_vals).any()
            | jnp.isinf(rx_vals).any()
            | jnp.isinf(ry_vals).any()
        )

        dt_next, accept, err, dt_tau = stepsize_controller_pi(
            dXdt_vals,
            rx_vals,
            ry_vals,
            t_k,
            dt_k,
            nu,
            failed,
            prev_err,
            x_next,
            y_next,
            cfg,
            cfg.t_final,
        )

        dt_used_new = lax.select(accept, dt_k, dt_used)
        x_out = lax.select(accept, x_next, x_prev)
        y_out = lax.select(accept, y_next, y_prev)
        nu_out = lax.select(accept, jnp.array(0), nu + 1)
        params_out = jax.tree.map(lambda new, old: jnp.where(accept, new, old), params_new, params_prev)
        c_out = jnp.where(accept, c, c_step)
        s_out = jnp.where(accept, s, s_step)
        rx_rms_out = jnp.where(accept, rx_rms, rx_rms_prev)
        ry_rms_out = jnp.where(accept, ry_rms, ry_rms_prev)
        has_prev_out = jnp.where(accept, True, has_prev)
        prev_err_out = jnp.where(accept, jnp.maximum(err, cfg.pi_err_floor), prev_err)
        acc_out = accept
        acc_inc_new = acc_inc + acc_out.astype(jnp.int32)
        rej_inc_new = rej_inc + (~acc_out).astype(jnp.int32)

        tau_out = jnp.where(accept, dt_tau, tau_prev)

        return (
            dt_next,
            nu_out,
            x_out,
            y_out,
            t_k,
            params_out,
            acc_out,
            key,
            acc_inc_new,
            rej_inc_new,
            dt_used_new,
            has_prev_out,
            prev_err_out,
            c_out,
            s_out,
            rx_rms_out,
            ry_rms_out,
            tau_out,
        )

    def inner_cond(carry):
        dt_k, nu, *_ = carry
        accepted = carry[6]
        return (~accepted) & (nu < cfg.nu_max)

    inner_solve = eqx.filter_jit(lambda init_carry: lax.while_loop(inner_cond, inner_body, init_carry))

    def outer_body(carry):
        (
            t_k,
            dt_k,
            x_prev,
            y_prev,
            params_prev,
            x_hist,
            y_hist,
            t_hist,
            betas_hist_x,
            betas_hist_y,
            c_hist,
            s_hist,
            rx_hist,
            ry_hist,
            dt_hist,
            tau_hist,
            event_hist,
            idx,
            key,
            acc_ct,
            rej_ct,
            has_prev,
            prev_err,
            event_applied,
        ) = carry

        event_pending = jnp.logical_and(event_enabled_flag, jnp.logical_not(event_applied))
        dt_to_event = event_time_arr - t_k
        dt_event = jnp.where(
            dt_to_event > 0.0,
            jnp.clip(dt_to_event, min=1e-9, max=dt_k),
            jnp.minimum(cfg.dt_min, dt_k),
        )
        remain = jnp.maximum(cfg.t_final - t_k, 0.0)
        dt_inner = jnp.where(event_pending, dt_event, dt_k)
        dt_inner = jnp.minimum(dt_inner, jnp.maximum(remain, 0.0))

        (
            dt_next,
            _nu_out,
            x_out,
            y_out,
            _t_k_unused,
            params_out,
            accepted_flag,
            key,
            acc_inc,
            rej_inc,
            dt_used,
            has_prev_out,
            prev_err_out,
            c_step,
            s_step,
            rx_rms,
            ry_rms,
            dt_tau_used,
        ) = inner_solve(
            (
                dt_inner,
                jnp.array(0),
                x_prev,
                y_prev,
                t_k,
                params_prev,
                jnp.array(False),
                key,
                jnp.array(0, jnp.int32),
                jnp.array(0, jnp.int32),
                jnp.array(0.0),
                has_prev,
                prev_err,
                jnp.zeros((cfg.basis_L,)),
                jnp.zeros((cfg.basis_L,)),
                jnp.array(0.0),
                jnp.array(0.0),
                jnp.array(0.0),
            )
        )

        acc_ct = acc_ct + acc_inc
        rej_ct = rej_ct + rej_inc
        t_next = t_k + dt_used

        event_hit = jnp.logical_and(event_pending, t_next >= event_time_arr - cfg.dt_min)
        t_next = jnp.where(event_hit, event_time_arr, t_next)

        x_out = lax.cond(
            event_hit,
            lambda vec: vec.at[pm_index].add(event_delta_arr),
            lambda vec: vec,
            x_out,
        )

        params_store = params_out
        betas_carry_x = jnp.where(event_hit, jnp.zeros_like(params_out.betas_x), params_out.betas_x)
        betas_carry_y = jnp.where(event_hit, jnp.zeros_like(params_out.betas_y), params_out.betas_y)
        params_out = SlabParams(betas_x=betas_carry_x, betas_y=betas_carry_y)
        has_prev_out = jnp.where(event_hit, jnp.array(False), has_prev_out)
        prev_err_out = jnp.where(event_hit, jnp.array(1.0), prev_err_out)

        event_step = jnp.logical_and(event_hit, accepted_flag)
        event_applied_next = jnp.logical_or(event_applied, event_step)

        def _apply_accept(updatables):
            (
                x_hist_u,
                y_hist_u,
                t_hist_u,
                betas_hist_x_u,
                betas_hist_y_u,
                c_hist_u,
                s_hist_u,
                rx_hist_u,
                ry_hist_u,
                dt_hist_u,
                tau_hist_u,
                event_hist_u,
            ) = updatables

            x_hist_u = x_hist_u.at[idx + 1].set(x_out)
            y_hist_u = y_hist_u.at[idx + 1].set(y_out)
            t_hist_u = t_hist_u.at[idx + 1].set(t_next)
            betas_hist_x_u = betas_hist_x_u.at[idx].set(params_store.betas_x)
            betas_hist_y_u = betas_hist_y_u.at[idx].set(params_store.betas_y)
            c_hist_u = c_hist_u.at[idx].set(c_step)
            s_hist_u = s_hist_u.at[idx].set(s_step)
            rx_hist_u = rx_hist_u.at[idx].set(rx_rms)
            ry_hist_u = ry_hist_u.at[idx].set(ry_rms)
            dt_hist_u = dt_hist_u.at[idx].set(dt_used)
            tau_hist_u = tau_hist_u.at[idx].set(dt_tau_used)
            event_hist_u = event_hist_u.at[idx].set(event_step)

            return (
                x_hist_u,
                y_hist_u,
                t_hist_u,
                betas_hist_x_u,
                betas_hist_y_u,
                c_hist_u,
                s_hist_u,
                rx_hist_u,
                ry_hist_u,
                dt_hist_u,
                tau_hist_u,
                event_hist_u,
            )

        (
            x_hist,
            y_hist,
            t_hist,
            betas_hist_x,
            betas_hist_y,
            c_hist,
            s_hist,
            rx_hist,
            ry_hist,
            dt_hist,
            tau_hist,
            event_hist,
        ) = lax.cond(
            accepted_flag,
            _apply_accept,
            lambda updatables: updatables,
            operand=(
                x_hist,
                y_hist,
                t_hist,
                betas_hist_x,
                betas_hist_y,
                c_hist,
                s_hist,
                rx_hist,
                ry_hist,
                dt_hist,
                tau_hist,
                event_hist,
            ),
        )

        idx_next = idx + accepted_flag.astype(jnp.int32)

        return (
            t_next,
            dt_next,
            x_out,
            y_out,
            params_out,
            x_hist,
            y_hist,
            t_hist,
            betas_hist_x,
            betas_hist_y,
            c_hist,
            s_hist,
            rx_hist,
            ry_hist,
            dt_hist,
            tau_hist,
            event_hist,
            idx_next,
            key,
            acc_ct,
            rej_ct,
            has_prev_out,
            prev_err_out,
            event_applied_next,
        )

    def outer_cond(carry):
        t_k = carry[0]
        return t_k < cfg.t_final

    adaptive_solver = eqx.filter_jit(
        lambda params_init, x_init, y_init, key_init: lax.while_loop(
            outer_cond,
            outer_body,
            (
                cfg.t0,
                dt0,
                x_init,
                y_init,
                params_init,
                x_hist.at[0].set(x_init),
                y_hist.at[0].set(y_init),
                t_hist.at[0].set(cfg.t0),
                betas_hist_x,
                betas_hist_y,
                c_hist,
                s_hist,
                rx_hist,
                ry_hist,
                dt_hist,
                tau_hist,
                event_hist,
                jnp.array(0, jnp.int32),
                key_init,
                jnp.array(0, jnp.int32),
                jnp.array(0, jnp.int32),
                jnp.array(False),
                jnp.array(1.0),
                jnp.array(False),
            ),
        )
    )

    return adaptive_solver, key0, kind_id


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_adaptive_multistep(case: str, cfg: Config):
    machines, loads, gen_buses, G, B, x0, y0, _ = build_system_jax(case)
    f_dae, g_dae = make_f_g(machines, gen_buses, loads, G, B)

    def f_wrapper(t, x, y):
        return f_dae(t, x, y)

    def g_wrapper(t, x, y):
        return g_dae(t, x, y)

    f0 = np.asarray(f_wrapper(cfg.t0, x0, y0))
    g0 = np.asarray(g_wrapper(cfg.t0, x0, y0))
    init_f_rms = float(np.sqrt(np.mean(f0**2)))
    init_g_rms = float(np.sqrt(np.mean(g0**2)))
    init_g_max = float(np.max(np.abs(g0)))

    event_requested = cfg.event_time is not None and cfg.event_time <= cfg.t_final
    if cfg.event_time is not None and not event_requested:
        print(
            "[adaptive_case_multistep] Requested event is beyond the simulation horizon; "
            "disabling the event."
        )
        cfg = replace(cfg, event_time=None)

    solver, key0, kind_id = build_adaptive_solver(f_wrapper, g_wrapper, x0, y0, cfg)
    params0 = SlabParams(
        betas_x=jnp.zeros((cfg.basis_L, x0.shape[0])),
        betas_y=jnp.zeros((cfg.basis_L, y0.shape[0])),
    )

    compile_start = time.perf_counter()
    _ = solver(params0, x0, y0, key0)
    _ = jax.block_until_ready(_)
    compile_end = time.perf_counter()

    t_start = time.perf_counter()
    final = solver(params0, x0, y0, key0)
    final = jax.block_until_ready(final)
    t_end = time.perf_counter()

    (
        _t_final,
        _dt_final,
        x_final,
        y_final,
        params_final,
        x_hist,
        y_hist,
        t_hist,
        betas_hist_x,
        betas_hist_y,
        c_hist,
        s_hist,
            rx_hist,
            ry_hist,
            dt_hist,
            tau_hist,
            event_hist,
        idx,
        _key_final,
        acc_ct,
        rej_ct,
        _has_prev,
        _prev_err,
        _event_applied,
    ) = final

    n_intervals = int(idx)
    times = np.asarray(t_hist[: n_intervals + 1])
    x_hist_np = np.asarray(x_hist[: n_intervals + 1])
    y_hist_np = np.asarray(y_hist[: n_intervals + 1])
    rx_hist_np = np.asarray(rx_hist[:n_intervals])
    ry_hist_np = np.asarray(ry_hist[:n_intervals])
    dt_hist_np = np.asarray(dt_hist[:n_intervals])
    tau_hist_np = np.asarray(tau_hist[:n_intervals])
    event_hist_np = np.asarray(event_hist[:n_intervals])

    stats = dict(
        case=case,
        feature_kind=cfg.feature_kind,
        kind_id=int(kind_id),
        accepted_steps=int(acc_ct),
        rejected_steps=int(rej_ct),
        final_time=float(times[-1]) if times.size else float("nan"),
        compile_time=float(compile_end - compile_start),
        wall_time=float(t_end - t_start),
        initial_dt=float(dt_hist_np[0]) if dt_hist_np.size else float("nan"),
        min_dt=float(dt_hist_np.min() if dt_hist_np.size else float("nan")),
        max_dt=float(dt_hist_np.max() if dt_hist_np.size else float("nan")),
        mean_dt=float(dt_hist_np.mean() if dt_hist_np.size else float("nan")),
        last_dt=float(dt_hist_np[-1] if dt_hist_np.size else float("nan")),
        min_dt_tau=float(tau_hist_np.min() if tau_hist_np.size else float("nan")),
        max_dt_tau=float(tau_hist_np.max() if tau_hist_np.size else float("nan")),
        mean_dt_tau=float(tau_hist_np.mean() if tau_hist_np.size else float("nan")),
        last_dt_tau=float(tau_hist_np[-1] if tau_hist_np.size else float("nan")),
        final_rx=float(rx_hist_np[-1]) if rx_hist_np.size else float("nan"),
        final_ry=float(ry_hist_np[-1]) if ry_hist_np.size else float("nan"),
        event_time=float(cfg.event_time) if cfg.event_time is not None else None,
        event_delta=float(cfg.event_delta_pm) if cfg.event_time is not None else None,
        event_gen_idx=int(cfg.event_gen_idx),
        event_requested=event_requested,
        event_applied=bool(event_hist_np.any()) if event_hist_np.size else False,
        initial_f_rms=init_f_rms,
        initial_g_rms=init_g_rms,
        initial_g_max=init_g_max,
    )

    if stats["event_applied"]:
        pm_index = cfg.event_gen_idx * 5 + 4
        if pm_index < x_hist_np.shape[1]:
            first_event_idx = int(np.argmax(event_hist_np))
            stats.update(
                event_landing_time=float(times[first_event_idx + 1]),
                event_pm_before=float(x_hist_np[first_event_idx, pm_index]),
                event_pm_after=float(x_hist_np[first_event_idx + 1, pm_index]),
            )
            pre_t = float(times[first_event_idx])
            post_t = float(times[first_event_idx + 1])
            x_pre = x_hist_np[first_event_idx]
            y_pre = y_hist_np[first_event_idx]
            x_post = x_hist_np[first_event_idx + 1]
            y_post = y_hist_np[first_event_idx + 1]

            f_pre = np.asarray(f_wrapper(pre_t, x_pre, y_pre))
            g_pre = np.asarray(g_wrapper(pre_t, x_pre, y_pre))
            f_post = np.asarray(f_wrapper(post_t, x_post, y_post))
            g_post = np.asarray(g_wrapper(post_t, x_post, y_post))

            stats.update(
                pre_event_time=pre_t,
                post_event_time=post_t,
                pre_event_f_rms=float(np.sqrt(np.mean(f_pre**2))),
                pre_event_g_rms=float(np.sqrt(np.mean(g_pre**2))),
                pre_event_g_max=float(np.max(np.abs(g_pre))),
                post_event_f_rms=float(np.sqrt(np.mean(f_post**2))),
                post_event_g_rms=float(np.sqrt(np.mean(g_post**2))),
                post_event_g_max=float(np.max(np.abs(g_post))),
            )
        else:
            stats.update(event_landing_time=None, event_pm_before=None, event_pm_after=None)
            stats.update(
                pre_event_time=None,
                post_event_time=None,
                pre_event_f_rms=None,
                pre_event_g_rms=None,
                pre_event_g_max=None,
                post_event_f_rms=None,
                post_event_g_rms=None,
                post_event_g_max=None,
            )
    else:
        stats.update(event_landing_time=None, event_pm_before=None, event_pm_after=None)
        stats.update(
            pre_event_time=None,
            post_event_time=None,
            pre_event_f_rms=None,
            pre_event_g_rms=None,
            pre_event_g_max=None,
            post_event_f_rms=None,
            post_event_g_rms=None,
            post_event_g_max=None,
        )

    aux = dict(
        betas_x=np.asarray(betas_hist_x[:n_intervals]),
        betas_y=np.asarray(betas_hist_y[:n_intervals]),
        c=np.asarray(c_hist[:n_intervals]),
        s=np.asarray(s_hist[:n_intervals]),
        params_final=params_final,
        event_hist=event_hist_np,
        dt=np.asarray(dt_hist_np),
        dt_tau=np.asarray(tau_hist_np),
    )

    return (
        times,
        x_hist_np,
        y_hist_np,
        rx_hist_np,
        ry_hist_np,
        dt_hist_np,
        tau_hist_np,
        event_hist_np,
        stats,
        aux,
    )


def parse_args(argv: Tuple[str, ...]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive multistep DAEs on IEEE cases")
    parser.add_argument("--case", choices=["case9", "case14"], default="case9")
    parser.add_argument("--t-final", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None, help="Optional CSV output path")
    parser.add_argument(
        "--n-colloc",
        type=int,
        default=8,
        help="Number of collocation nodes inside each slab",
    )
    parser.add_argument(
        "--basis-L",
        type=int,
        default=8,
        help="Number of basis functions used for the slab representation",
    )
    parser.add_argument(
        "--feature",
        choices=["rbf", "tanh"],
        default="rbf",
        help="Collocation feature family",
    )
    parser.add_argument(
        "--event-time",
        type=float,
        default=0.03,
        help="Event time for the mechanical power step (set with --no-event to disable)",
    )
    parser.add_argument(
        "--event-delta",
        type=float,
        default=0.5,
        help="Change in mechanical power injected at the event",
    )
    parser.add_argument(
        "--event-gen",
        type=int,
        default=0,
        help="Generator index receiving the mechanical power step",
    )
    parser.add_argument(
        "--no-event",
        action="store_true",
        help="Disable the mechanical power step event",
    )
    parser.add_argument(
        "--tau-relax",
        type=float,
        default=100.0,
        help="Safety factor multiplying dt when bounding against the PI tau heuristic",
    )
    parser.add_argument(
        "--dt-min",
        type=float,
        default=5e-5,
        help="Lower bound on the adaptive timestep",
    )
    parser.add_argument(
        "--max-newton",
        type=int,
        default=300,
        help="Maximum Optimistix iterations per slab",
    )
    return parser.parse_args(argv)


def main(argv: Tuple[str, ...] | None = None):
    ns = parse_args(tuple(argv) if argv is not None else tuple(sys.argv[1:]))
    cfg = Config(
        t_final=ns.t_final,
        seed=ns.seed,
        n_colloc=ns.n_colloc,
        basis_L=ns.basis_L,
        feature_kind=ns.feature,
        event_time=None if ns.no_event else ns.event_time,
        event_gen_idx=ns.event_gen,
        event_delta_pm=ns.event_delta,
        tau_relax=ns.tau_relax,
        dt_min=ns.dt_min,
        max_newton_steps=ns.max_newton,
    )

    jax.config.update("jax_enable_x64", True)

    print(f"Running adaptive multistep on {ns.case} with {cfg.feature_kind} features...")
    (
        times,
        x_hist,
        y_hist,
            rx_hist,
            ry_hist,
            dt_hist,
            tau_hist,
            event_hist,
        stats,
        _aux,
    ) = run_adaptive_multistep(ns.case, cfg)

    print("Solver stats:")
    for key, val in stats.items():
        print(f"  {key}: {val}")

    print(
        "  -> initial steady-state residuals: "
        f"||f||_rms={stats['initial_f_rms']:.3e}, "
        f"||g||_rms={stats['initial_g_rms']:.3e}, "
        f"max|g|={stats['initial_g_max']:.3e}"
    )

    print(
        "  -> dt stats: "
        f"initial={stats['initial_dt']:.3e}, "
        f"min={stats['min_dt']:.3e}, "
        f"max={stats['max_dt']:.3e}, "
        f"mean={stats['mean_dt']:.3e}, "
        f"last={stats['last_dt']:.3e}"
    )

    print(
        "  -> dt_tau stats: "
        f"min={stats['min_dt_tau']:.3e}, "
        f"max={stats['max_dt_tau']:.3e}, "
        f"mean={stats['mean_dt_tau']:.3e}, "
        f"last={stats['last_dt_tau']:.3e}"
    )

    if stats.get("event_applied"):
        pm_before = stats.get("event_pm_before")
        pm_after = stats.get("event_pm_after")
        delta_pm = (
            float(pm_after - pm_before)
            if (pm_before is not None and pm_after is not None)
            else float("nan")
        )
        landing = stats.get("event_landing_time", float("nan"))
        print(
            "  -> event captured at t = "
            f"{landing:.6f} s"
            f" with ΔPm = {delta_pm:.4f}"
        )
        pre_f = stats.get("pre_event_f_rms")
        pre_g = stats.get("pre_event_g_rms")
        pre_gmax = stats.get("pre_event_g_max")
        if pre_f is not None:
            print(
                "     pre-event residuals: "
                f"||f||_rms={pre_f:.3e}, ||g||_rms={pre_g:.3e}, max|g|={pre_gmax:.3e}"
            )
        post_f = stats.get("post_event_f_rms")
        post_g = stats.get("post_event_g_rms")
        post_gmax = stats.get("post_event_g_max")
        if post_f is not None:
            print(
                "     post-event residuals: "
                f"||f||_rms={post_f:.3e}, ||g||_rms={post_g:.3e}, max|g|={post_gmax:.3e}"
            )
    else:
        print("  -> no event applied during the simulation")

    df = pd.DataFrame({"t": times})
    for i in range(x_hist.shape[1]):
        df[f"x_{i}"] = x_hist[:, i]
    for j in range(y_hist.shape[1]):
        df[f"y_{j}"] = y_hist[:, j]

    df["rx_rms"] = np.concatenate([[np.nan], rx_hist]) if rx_hist.size else np.full(len(df), np.nan)
    df["ry_rms"] = np.concatenate([[np.nan], ry_hist]) if ry_hist.size else np.full(len(df), np.nan)
    df["dt"] = np.concatenate([[np.nan], dt_hist]) if dt_hist.size else np.full(len(df), np.nan)
    df["dt_tau"] = np.concatenate([[np.nan], tau_hist]) if tau_hist.size else np.full(len(df), np.nan)
    df["event_applied"] = np.concatenate([[False], event_hist.astype(bool)])

    out_path = ns.out or f"adaptive_{ns.case}_{cfg.feature_kind}.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved trajectory to {out_path}")

    base_name = out_path.rsplit(".", 1)[0]
    states_fig_path = f"{base_name}_states.png"
    residual_fig_path = f"{base_name}_residuals.png"

    fig_states, (ax_x, ax_y) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for i in range(x_hist.shape[1]):
        ax_x.plot(times, x_hist[:, i], label=f"x_{i}")
    ax_x.set_ylabel("Differential states")
    ax_x.grid(True, linestyle=":")
    ax_x.legend(loc="upper right", fontsize="small", ncol=2)

    for j in range(y_hist.shape[1]):
        ax_y.plot(times, y_hist[:, j], label=f"y_{j}")
    ax_y.set_xlabel("Time [s]")
    ax_y.set_ylabel("Algebraic states")
    ax_y.grid(True, linestyle=":")
    ax_y.legend(loc="upper right", fontsize="small", ncol=2)

    fig_states.suptitle(f"Adaptive multistep trajectory ({ns.case}, {cfg.feature_kind})")
    fig_states.tight_layout()
    fig_states.savefig(states_fig_path, dpi=150)
    plt.close(fig_states)

    fig_res, ax_res = plt.subplots(figsize=(12, 4))
    if rx_hist.size:
        ax_res.plot(times[1 : len(rx_hist) + 1], rx_hist, label="rx_rms")
    if ry_hist.size:
        ax_res.plot(times[1 : len(ry_hist) + 1], ry_hist, label="ry_rms")
    ax_res.set_xlabel("Time [s]")
    ax_res.set_ylabel("Residual RMS")
    ax_res.set_yscale("log")
    ax_res.grid(True, linestyle=":")

    ax_dt = ax_res.twinx()
    if dt_hist.size:
        ax_dt.step(
            times[1 : len(dt_hist) + 1],
            dt_hist,
            label="Δt",
            where="post",
            color="tab:orange",
        )
    ax_dt.set_ylabel("Step size [s]")
    ax_dt.grid(False)

    handles, labels = ax_res.get_legend_handles_labels()
    handles_dt, labels_dt = ax_dt.get_legend_handles_labels()
    if handles or handles_dt:
        ax_res.legend(handles + handles_dt, labels + labels_dt, loc="upper right")
    fig_res.suptitle("Per-step residual diagnostics")
    fig_res.tight_layout()
    fig_res.savefig(residual_fig_path, dpi=150)
    plt.close(fig_res)

    print(f"Saved state plot to {states_fig_path}")
    print(f"Saved residual plot to {residual_fig_path}")


if __name__ == "__main__":
    main()

