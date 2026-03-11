"""Retrieval-Augmented Generation (RAG) for Solver Warm-Starting.

Demonstrates a retrieval-based warm-starting strategy for the Newton voltage
solver.  The idea borrows from RAG pipelines: embed past simulation scenarios
into a searchable database, and when a new scenario arrives retrieve the most
similar past results to seed the Newton solver with a good initial guess.

Architecture::

    Offline -- for each past scenario s_i:
        params_i  = [P_load, Q_load, ...]     (feature vector)
        V_sol_i   = Newton_solve(flat_start)   (converged voltages)
        Store (params_i, V_sol_i) in database

    Online -- new scenario arrives:
        1. Embed new load params into same feature space
        2. Cosine-similarity retrieval  ->  k nearest neighbours
        3. Average retrieved voltages   ->  warm-start guess
        4. Run Newton from warm-start   ->  fewer iterations

The tutorial builds IEEE Case 9, populates a 50-scenario database, then
compares cold-start, RAG warm-start, and oracle warm-start on 10 test
scenarios.  No LLM API needed -- pure JAX/numpy.

Run::

    python tutorials/novel/rag_solver_warmstart.py
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


@dataclass
class RAGConfig:
    """Parameters controlling the warm-start experiment."""
    num_database_scenarios: int = 20
    num_test_scenarios: int = 5
    k_neighbours: int = 3
    duration: float = 0.20
    num_points: int = 51
    load_scale_min: float = 0.75
    load_scale_max: float = 1.35
    seed: int = 42


# -- 1. Build IEEE Case 9 ---------------------------------------------------

def _build_case9(cfg: RAGConfig):
    """Return simulator, base state, load indices, base P and Q arrays."""
    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    net = case_loader()
    network, initial_state, pp_net, keep_buses, _ = rpnn_cli.build_case(
        net, seed=cfg.seed, duration=cfg.duration, num_points=cfg.num_points,
    )
    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    load_buses = [int(b) for b in pp_net.load.bus.to_numpy()]
    load_indices = np.array([keep_map[b] for b in load_buses], dtype=int)
    base_state = np.asarray(initial_state, dtype=np.float64)
    base_p = base_state[load_indices, 0, 0].copy()
    base_q = base_state[load_indices, 0, 1].copy()
    simulator = Simulator(network=network, verbose=False)
    return simulator, base_state, load_indices, base_p, base_q


# -- 2. Scenario helpers ----------------------------------------------------

def _perturb_state(base_state, load_indices, base_p, base_q, scales):
    """Apply per-load scaling factors to active and reactive power."""
    state = base_state.copy()
    for col, idx in enumerate(load_indices):
        state[idx, 0, 0] = base_p[col] * scales[col]
        state[idx, 0, 1] = base_q[col] * scales[col]
    return state


def _generate_scales(rng, n_scenarios, n_loads, lo, hi):
    """Return (n_scenarios, n_loads) uniform load-scaling factors."""
    return rng.uniform(lo, hi, size=(n_scenarios, n_loads))


# -- 3. Newton solver wrapper with iteration tracking ------------------------

def _solve_voltages(simulator, state_jax, v_init=None):
    """Solve voltages and return (voltages, residual_norm, n_iters)."""
    from time_domain_differentiable.models import VoltageResidual

    vr = VoltageResidual(
        network=simulator.network, tol=1e-12, max_iter=50,
        solver="newton", use_warm_start=True,
    )
    voltages, res_vec, n_iters = vr.solve_with_diagnostics(
        state_jax, v_prev=v_init,
    )
    return voltages, float(jnp.linalg.norm(res_vec)), int(n_iters)


# -- 4. Embedding and cosine-similarity retrieval ----------------------------

def _embed(params):
    """Unit-normalise the load-parameter vector (trivial embedding).

    A learned MLP encoder could replace this for better retrieval quality,
    but raw parameters already capture operating-point proximity well.
    """
    vec = np.asarray(params, dtype=np.float64).ravel()
    nrm = np.linalg.norm(vec)
    return vec / nrm if nrm > 0 else vec


def _build_embedding_index(param_matrix):
    """Embed every row and stack into an (N, D) index matrix."""
    return np.stack([_embed(row) for row in param_matrix])


def _retrieve_k_nearest(query_params, index, k):
    """Return indices of *k* most cosine-similar database entries."""
    q = _embed(query_params)
    similarities = index @ q          # dot product of unit vectors
    return np.argsort(-similarities)[:k]


# -- 5. Warm-start from neighbours ------------------------------------------

def _warmstart_from_neighbours(voltage_db, neighbour_ids):
    """Average the voltage solutions of the *k* nearest neighbours."""
    return voltage_db[neighbour_ids].mean(axis=0)


# -- 6. Main experiment -----------------------------------------------------

def main() -> None:
    """Run the RAG warm-start experiment and print a comparison table."""
    cfg = RAGConfig()
    rng = np.random.default_rng(cfg.seed)

    print("=" * 70)
    print("  RAG-Based Solver Warm-Starting for Power System Simulation")
    print("=" * 70)

    # ---- build system ------------------------------------------------
    print("\n[1/5] Building IEEE Case 9 network ...")
    t0 = time.perf_counter()
    simulator, base_state, load_idx, base_p, base_q = _build_case9(cfg)
    n_buses, n_loads = base_state.shape[0], len(load_idx)
    print(f"       {n_buses} buses, {n_loads} loads  ({time.perf_counter()-t0:.1f}s)")

    # ---- build scenario database -------------------------------------
    print(f"\n[2/5] Populating scenario database (N={cfg.num_database_scenarios}) ...")
    t0 = time.perf_counter()
    db_scales = _generate_scales(
        rng, cfg.num_database_scenarios, n_loads,
        cfg.load_scale_min, cfg.load_scale_max,
    )
    db_voltages = np.zeros((cfg.num_database_scenarios, n_buses, 2))
    for i in range(cfg.num_database_scenarios):
        s = jnp.asarray(_perturb_state(base_state, load_idx, base_p, base_q, db_scales[i]))
        v, _, _ = _solve_voltages(simulator, s, v_init=None)
        db_voltages[i] = np.asarray(v)
    print(f"       Done  ({time.perf_counter()-t0:.1f}s)")

    # ---- embedding index ---------------------------------------------
    print("\n[3/5] Building cosine-similarity index ...")
    emb_index = _build_embedding_index(db_scales)
    print(f"       Index shape {emb_index.shape}")

    # ---- evaluate test scenarios -------------------------------------
    print(f"\n[4/5] Evaluating {cfg.num_test_scenarios} test scenarios ...")
    t0 = time.perf_counter()
    test_scales = _generate_scales(
        rng, cfg.num_test_scenarios, n_loads,
        cfg.load_scale_min, cfg.load_scale_max,
    )

    cold_iters, rag_iters, oracle_iters = [], [], []
    cold_res, rag_res, oracle_res = [], [], []
    neighbour_log = []

    for i in range(cfg.num_test_scenarios):
        s = jnp.asarray(_perturb_state(base_state, load_idx, base_p, base_q, test_scales[i]))

        # (a) Cold start: flat V=1.0, angle=0
        flat_v = jnp.concatenate([jnp.ones((n_buses, 1)), jnp.zeros((n_buses, 1))], axis=1)
        vc, rc, ic = _solve_voltages(simulator, s, v_init=flat_v)
        cold_iters.append(ic); cold_res.append(rc)

        # (b) RAG warm start: retrieve k nearest, average voltages
        nbrs = _retrieve_k_nearest(test_scales[i], emb_index, cfg.k_neighbours)
        neighbour_log.append(nbrs)
        v_warm = jnp.asarray(_warmstart_from_neighbours(db_voltages, nbrs))
        _, rr, ir = _solve_voltages(simulator, s, v_init=v_warm)
        rag_iters.append(ir); rag_res.append(rr)

        # (c) Oracle: use the true cold-solve solution as initial guess
        _, ro, io = _solve_voltages(simulator, s, v_init=vc)
        oracle_iters.append(io); oracle_res.append(ro)

    print(f"       Done  ({time.perf_counter()-t0:.1f}s)")

    # ---- summary table -----------------------------------------------
    cold_it  = np.array(cold_iters, dtype=float)
    rag_it   = np.array(rag_iters, dtype=float)
    orc_it   = np.array(oracle_iters, dtype=float)
    cold_r   = np.array(cold_res)
    rag_r    = np.array(rag_res)
    orc_r    = np.array(oracle_res)

    print(f"\n[5/5] Results")
    print("=" * 70)
    hdr = f"{'Strategy':<20} {'Mean Iters':>11} {'Max Iters':>11} {'Mean |r|':>14}"
    print(hdr)
    print("-" * len(hdr))
    def _row(nm, it, r):
        return f"{nm:<20} {it.mean():>11.2f} {it.max():>11.0f} {r.mean():>14.2e}"
    print(_row("Cold (flat) start", cold_it, cold_r))
    print(_row("RAG warm start",    rag_it,  rag_r))
    print(_row("Oracle warm start", orc_it,  orc_r))
    print("-" * len(hdr))

    if cold_it.mean() > 0:
        rag_pct = (1 - rag_it.mean() / cold_it.mean()) * 100
        orc_pct = (1 - orc_it.mean() / cold_it.mean()) * 100
    else:
        rag_pct = orc_pct = 0.0
    print(f"\nRAG  reduces iterations by {rag_pct:+.1f}% vs cold start")
    print(f"Oracle reduces iterations by {orc_pct:+.1f}% vs cold start")

    # Per-scenario detail
    print(f"\nPer-scenario detail (k={cfg.k_neighbours}):")
    print(f"{'#':>4} {'Cold':>6} {'RAG':>6} {'Oracle':>6}  Nearest IDs")
    for i in range(cfg.num_test_scenarios):
        ids = ",".join(str(n) for n in neighbour_log[i])
        print(f"{i:>4} {cold_iters[i]:>6} {rag_iters[i]:>6} {oracle_iters[i]:>6}  [{ids}]")

    print("\n" + "=" * 70)
    print("Key takeaways:")
    print("  - RAG warm-starting reuses past solutions to cut Newton iterations")
    print("  - Cosine similarity on load parameters is cheap but effective")
    print("  - Scales to large DBs with ANN libraries (FAISS, ScaNN)")
    print("  - A learned MLP encoder can improve retrieval quality further")
    print("=" * 70)


if __name__ == "__main__":
    main()
