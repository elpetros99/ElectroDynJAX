#!/usr/bin/env python3
"""Comprehensive benchmark: RPNN optimized vs Assimulo IDA.

Measures compilation time, execution time, and accuracy across
IEEE Case 9 and Case 14 test systems. Compares voltage magnitude
and angle accuracy against Assimulo IDA reference.

Key optimizations benchmarked:
1. lax.switch dynamics dispatch (vs compute-all-mask-select)
2. Adaptive max_subcycles cap (vs fixed 32)
3. Carry-residual Newton iteration (avoids double residual eval)
"""
import os
import sys
import time
import statistics

os.environ["JAX_ENABLE_X64"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from time_domain_differentiable.examples.compare_assimulo_rpnn import (
    _prepare_case,
    _simulate_with_rpnn,
)
from time_domain_differentiable.solvers.assimulo.utils import (
    build_assimulo_inputs,
    run_assimulo,
)
from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO


# ── Configuration ─────────────────────────────────────────────────────────
CASES = [
    {
        "name": "IEEE Case 9",
        "case": "9",
        "duration": 2.0,
        "num_points": 201,
        "event": {"type": "mechanical-step", "time": 0.3, "magnitude": 0.1},
    },
]
N_SPEED_RUNS = 5
ATOL = 1e-9
RTOL = 1e-9


def build_time_grid(duration, num_points, event_time):
    """Build a time grid ensuring the event time is included."""
    times = np.linspace(0.0, duration, num_points, dtype=float)
    if not np.any(np.isclose(times, event_time, atol=1e-12)):
        nearest = int(np.argmin(np.abs(times - event_time)))
        times[nearest] = event_time
        for idx in range(1, times.size):
            if times[idx] <= times[idx - 1]:
                times[idx] = np.nextafter(times[idx - 1], float("inf"))
    return times


def run_benchmark():
    print("=" * 72)
    print("  RPNN OPTIMIZATION BENCHMARK")
    print("=" * 72)
    print(f"  Assimulo IDA available: {_HAVE_ASSIMULO}")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  JAX devices: {jax.devices()}")
    print()

    for case_cfg in CASES:
        name = case_cfg["name"]
        case = case_cfg["case"]
        duration = case_cfg["duration"]
        num_points = case_cfg["num_points"]
        event_spec = case_cfg["event"]

        print(f"\n{'─' * 72}")
        print(f"  {name} | Duration: {duration}s | Points: {num_points}")
        print(f"  Event: Pm+{event_spec['magnitude']} at t={event_spec['time']}s")
        print(f"{'─' * 72}")

        # ── Prepare ──────────────────────────────────────────────────
        prepared = _prepare_case(case, duration, num_points, event_spec, verbose=False)
        event_time = float(prepared["event_time"])
        times = build_time_grid(duration, num_points, event_time)

        # ── RPNN Benchmark ───────────────────────────────────────────
        print("\n  [RPNN] Compilation + first run...")
        t0 = time.perf_counter()
        rpnn_result = _simulate_with_rpnn(prepared, times)
        compile_plus_exec = time.perf_counter() - t0
        compile_time = rpnn_result.get("compile_time", 0.0)
        print(f"    Compile + exec: {compile_plus_exec:.3f}s")
        if compile_time > 0:
            print(f"    (compile: {compile_time:.3f}s, exec: {compile_plus_exec - compile_time:.3f}s)")

        print(f"  [RPNN] Cached execution ({N_SPEED_RUNS} runs)...")
        rpnn_times = []
        for i in range(N_SPEED_RUNS):
            t0 = time.perf_counter()
            r = _simulate_with_rpnn(prepared, times)
            elapsed = time.perf_counter() - t0
            rpnn_times.append(elapsed)

        rpnn_median = statistics.median(rpnn_times)
        rpnn_mean = statistics.mean(rpnn_times)
        rpnn_min = min(rpnn_times)
        print(f"    Median: {rpnn_median:.3f}s | Mean: {rpnn_mean:.3f}s | Min: {rpnn_min:.3f}s")
        print(f"    Per-step: {rpnn_median / num_points * 1000:.2f} ms/point")

        # ── Assimulo Benchmark ───────────────────────────────────────
        if _HAVE_ASSIMULO:
            net = prepared["pandapower_net"]
            keep_buses = prepared["keep_buses"]
            assimulo_inputs = build_assimulo_inputs(net, keep_buses)

            # Warmup
            _ = run_assimulo(
                assimulo_inputs, times,
                prepared["event_type"], event_time, prepared["event_payload"],
                atol=ATOL, rtol=RTOL,
            )

            print(f"\n  [Assimulo IDA] Timed runs ({N_SPEED_RUNS})...")
            assim_times = []
            assim_result = None
            for i in range(N_SPEED_RUNS):
                t0 = time.perf_counter()
                r = run_assimulo(
                    assimulo_inputs, times,
                    prepared["event_type"], event_time, prepared["event_payload"],
                    atol=ATOL, rtol=RTOL,
                )
                elapsed = time.perf_counter() - t0
                assim_times.append(elapsed)
                if assim_result is None:
                    assim_result = r

            assim_median = statistics.median(assim_times)
            print(f"    Median: {assim_median:.3f}s | Min: {min(assim_times):.3f}s")
            print(f"    Per-step: {assim_median / num_points * 1000:.2f} ms/point")

            # ── Accuracy Comparison ──────────────────────────────────
            rpnn_v = np.array(rpnn_result["voltages"])  # (T, n_buses, 2)
            rpnn_vmag = rpnn_v[:, :, 0]
            rpnn_vang = rpnn_v[:, :, 1]

            assim_vmag = np.array(assim_result["v_mag"]).T  # (n_buses, T) -> (T, n_buses)
            assim_vang = np.array(assim_result["v_ang"]).T

            n_t = min(rpnn_vmag.shape[0], assim_vmag.shape[0])
            n_b = min(rpnn_vmag.shape[1], assim_vmag.shape[1])

            vmag_diff = np.abs(rpnn_vmag[:n_t, :n_b] - assim_vmag[:n_t, :n_b])
            vang_diff = np.abs(rpnn_vang[:n_t, :n_b] - assim_vang[:n_t, :n_b])

            print(f"\n  {'─' * 60}")
            print(f"  ACCURACY vs Assimulo IDA (reference)")
            print(f"  {'─' * 60}")
            print(f"    |V| MAE:  {vmag_diff.mean():.2e} p.u.")
            print(f"    |V| MAX:  {vmag_diff.max():.2e} p.u.")
            print(f"    |V| RMSE: {np.sqrt((vmag_diff**2).mean()):.2e} p.u.")
            print(f"    ∠V  MAE:  {np.degrees(vang_diff.mean()):.2e} deg")
            print(f"    ∠V  MAX:  {np.degrees(vang_diff.max()):.2e} deg")

            # ── Summary ──────────────────────────────────────────────
            speedup = assim_median / rpnn_median
            print(f"\n  {'─' * 60}")
            print(f"  PERFORMANCE SUMMARY")
            print(f"  {'─' * 60}")
            print(f"    RPNN compile:     {compile_plus_exec:.1f}s")
            print(f"    RPNN cached:      {rpnn_median:.3f}s (median)")
            print(f"    Assimulo:         {assim_median:.3f}s (median)")
            print(f"    Speedup:          {speedup:.1f}x (RPNN cached vs Assimulo)")

            if rpnn_median < assim_median:
                breakeven = compile_plus_exec / (assim_median - rpnn_median)
                print(f"    Break-even:       {breakeven:.0f} runs (compile pays for itself)")
            else:
                print(f"    Break-even:       N/A (Assimulo faster for cached)")

        else:
            # No Assimulo - just check RPNN results are sane
            rpnn_v = np.array(rpnn_result["voltages"])
            rpnn_vmag = rpnn_v[:, :, 0]
            assert not np.any(np.isnan(rpnn_vmag)), "NaN in voltages!"
            assert not np.any(np.isinf(rpnn_vmag)), "Inf in voltages!"
            print(f"\n  RPNN Vmag range: [{rpnn_vmag.min():.4f}, {rpnn_vmag.max():.4f}]")
            print("  No NaN/Inf - sanity check PASS")

    print(f"\n{'=' * 72}")
    print("  BENCHMARK COMPLETE")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_benchmark()
