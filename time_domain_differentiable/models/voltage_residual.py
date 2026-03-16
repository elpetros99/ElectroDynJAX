"""Voltage residual solver: reconcile component and network currents.

Three solver backends are provided:

* **newton** – Optimistix Newton root-finder (default, robust).
* **chord** – Chord method with a fixed Jacobian at the initial guess.
* **schur** / **schur_refresh** – GPU-friendly Schur-Newton using METIS
  partitioning.  Interior blocks are solved in parallel with ``vmap``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp

import optimistix as optx
import lineax as lx

from ..network import Network

Array = jnp.ndarray


# ── METIS partitioning helpers (used by Schur solver) ────────────────────────


def _build_varbus_adjacency(Y_dense: np.ndarray, var_buses: np.ndarray) -> list:
    """Adjacency list from the Ybus sparsity pattern on *var_buses* only."""
    n = len(var_buses)
    pos = {int(b): k for k, b in enumerate(var_buses)}
    adj = [set() for _ in range(n)]
    Y_abs = np.abs(Y_dense)
    for gi in var_buses:
        i = pos[int(gi)]
        for gj in var_buses:
            if gi == gj:
                continue
            if Y_abs[int(gi), int(gj)] > 0:
                j = pos[int(gj)]
                adj[i].add(j)
                adj[j].add(i)
    return [sorted(s) for s in adj]


def _metis_partition(adj_list: list, nparts: int, seed: int = 0) -> np.ndarray:
    """Partition a graph into *nparts* using METIS (or round-robin fallback)."""
    n = len(adj_list)
    try:
        import pymetis
        try:
            opt = pymetis.Options(seed=seed)
            _, parts = pymetis.part_graph(nparts, adjacency=adj_list, options=opt)
        except TypeError:
            _, parts = pymetis.part_graph(nparts, adjacency=adj_list)
        return np.array(parts, dtype=np.int32)
    except ImportError:
        pass
    try:
        import networkx as nx, metis
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i, nbrs in enumerate(adj_list):
            for j in nbrs:
                if j > i:
                    G.add_edge(i, j)
        _, parts = metis.part_graph(G, nparts=nparts, seed=seed)
        return np.array(parts, dtype=np.int32)
    except ImportError:
        pass
    # Round-robin fallback when no partitioner is available
    return np.array([i % nparts for i in range(n)], dtype=np.int32)


def _partition_buses(
    Y_dense: np.ndarray,
    var_buses: np.ndarray,
    num_blocks: int = 4,
    seed: int = 0,
    sep_hops: int = 0,
) -> Dict[str, Any]:
    """Partition *var_buses* via METIS and identify separator nodes."""
    n = len(var_buses)
    adj = _build_varbus_adjacency(Y_dense, var_buses)
    labels = _metis_partition(adj, nparts=num_blocks, seed=seed)

    # Boundary nodes = nodes touching another partition
    is_sep = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in adj[i]:
            if labels[j] != labels[i]:
                is_sep[i] = True
                break

    # Optionally expand separator
    if sep_hops > 0:
        sep = set(np.where(is_sep)[0].tolist())
        frontier = set(sep)
        for _ in range(sep_hops):
            new_frontier = set()
            for u in frontier:
                for v in adj[u]:
                    if v not in sep:
                        sep.add(v)
                        new_frontier.add(v)
            frontier = new_frontier
        is_sep[:] = False
        is_sep[list(sep)] = True

    # Permutation: interior blocks first, then separator
    perm_list: list[int] = []
    block_sizes_bus = []
    for b in range(num_blocks):
        interior = np.where((labels == b) & (~is_sep))[0]
        perm_list.extend(interior.tolist())
        block_sizes_bus.append(len(interior))

    sep_buses = np.where(is_sep)[0]
    perm_list.extend(sep_buses.tolist())

    bus_perm = np.array(perm_list, dtype=np.int32)
    inv_bus_perm = np.argsort(bus_perm).astype(np.int32)
    return {
        "num_blocks": int(num_blocks),
        "bus_perm": bus_perm,
        "inv_bus_perm": inv_bus_perm,
        "block_sizes_bus": np.array(block_sizes_bus, dtype=np.int32),
        "sep_buses": sep_buses,
        "sep_size_bus": int(len(sep_buses)),
        "labels": labels,
    }


def _interleaved_perm(bus_perm: np.ndarray, nvar: int) -> Tuple[np.ndarray, np.ndarray]:
    """Map ``[e(0..n), f(0..n)]`` to interleaved block order."""
    perm = np.empty(2 * nvar, dtype=np.int32)
    for k, b in enumerate(bus_perm):
        perm[2 * k] = int(b)
        perm[2 * k + 1] = int(b + nvar)
    return perm, np.argsort(perm).astype(np.int32)


def build_schur_meta_from_network(
    network: "Network",
    slack_bus: Optional[int] = None,
    num_blocks: int = 4,
    sep_hops: int = 0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Pre-compute METIS partition metadata for the Schur-Newton solver.

    Call this **once** before the simulation loop and store the result in
    ``VoltageResidual.schur_meta``.
    """
    G = np.asarray(network.G)
    B = np.asarray(network.B)
    Y_dense = G + 1j * B
    n_buses = G.shape[0]
    if slack_bus is None:
        slack_bus = 0
    var_buses = np.arange(n_buses, dtype=np.int32)
    nvar = n_buses

    part = _partition_buses(Y_dense, var_buses, num_blocks=num_blocks, seed=seed, sep_hops=sep_hops)
    var_perm, inv_var_perm = _interleaved_perm(part["bus_perm"], nvar)
    eq_perm, inv_eq_perm = _interleaved_perm(part["bus_perm"], nvar)

    block_sizes = (2 * part["block_sizes_bus"]).astype(np.int32)
    sep_size = int(2 * part["sep_size_bus"])
    starts = np.cumsum(np.pad(block_sizes[:-1], (1, 0))).astype(np.int32)
    max_bs = int(block_sizes.max()) if block_sizes.size else 0

    return {
        "num_blocks": int(part["num_blocks"]),
        "block_sizes": block_sizes,
        "sep_size": sep_size,
        "starts": starts,
        "max_bs": max_bs,
        "var_perm": var_perm.astype(np.int32),
        "inv_var_perm": inv_var_perm.astype(np.int32),
        "eq_perm": eq_perm.astype(np.int32),
        "inv_eq_perm": inv_eq_perm.astype(np.int32),
        "bus_perm": part["bus_perm"].astype(np.int32),
        "inv_bus_perm": part["inv_bus_perm"].astype(np.int32),
        "block_sizes_bus": part["block_sizes_bus"].astype(np.int32),
        "sep_size_bus": part["sep_size_bus"],
        "nvar_buses": nvar,
        "slack_bus": int(slack_bus),
        "n_buses": n_buses,
        "var_buses": var_buses.astype(np.int32),
    }


# ── Voltage residual module ─────────────────────────────────────────────────


class VoltageResidual(eqx.Module):
    """Solve for bus voltages by driving the current-mismatch residual to zero.

    Supported ``solver`` values:

    * ``"newton"`` – Optimistix Newton root-finder (default).
    * ``"chord"`` – Chord method (fixed Jacobian at initial guess).
    * ``"broyden"`` – Broyden rank-1 Jacobian update (between Newton and Chord).
    * ``"jfnewton"`` – Jacobian-free Newton via GMRES (no J materialisation).
    * ``"schur"`` / ``"schur_refresh"`` – Schur-Newton with METIS blocks.
    """

    network: Network
    tol: float = eqx.field(default=1e-12, static=True)
    max_iter: int = eqx.field(default=10, static=True)
    solver: str = eqx.field(default="newton", static=True)
    throw_on_fail: bool = eqx.field(default=False, static=True)
    success_slack: float = eqx.field(default=10.0, static=True)
    # Warm-start from previous voltages
    use_warm_start: bool = eqx.field(default=True, static=True)
    # Adaptive tolerance near events
    adaptive_tolerance: bool = eqx.field(default=True, static=True)
    adaptive_tol_factor: float = eqx.field(default=10.0, static=True)
    event_proximity_threshold: float = eqx.field(default=0.1, static=True)
    # Schur solver configuration
    schur_meta: dict | None = eqx.field(default=None, static=True)
    schur_damping: float = eqx.field(default=1e-12, static=True)
    jacobian_refresh_rate: int = eqx.field(default=1, static=True)

    # ── public API ───────────────────────────────────────────────────────

    def residual(self, ini: Array, *_args) -> Array:
        """Current mismatch: ``I_network - I_components`` (flat, real‖imag)."""
        if ini.ndim != 3:
            raise ValueError("residual expects a 3-D state (n_buses, max_comps, max_states).")
        voltages = ini[:, 0, -2:]
        comp_r, comp_i = self.network.calculate_currents_components(ini)
        net_r, net_i = self.network.calculate_currents_network(voltages)
        return jnp.concatenate([net_r - comp_r, net_i - comp_i])

    @staticmethod
    def reconstruct_state(ini: Array, voltages: Array) -> Array:
        """Broadcast solved voltages to all component slots."""
        if ini.ndim != 3:
            raise ValueError("reconstruct_state expects a 3-D state.")
        return ini.at[:, :, -2:].set(
            jnp.broadcast_to(voltages[:, None, :], ini[:, :, -2:].shape)
        )

    def solve(self, ini: Array, v_prev: Array | None = None,
              t: float | None = None, event_times: Array | None = None) -> Array:
        """Solve for bus voltages given current 3-D state."""
        if ini.ndim != 3:
            raise ValueError("solve expects a 3-D state.")
        voltages, _, _ = self._dispatch(ini, v_prev, t, event_times)
        return voltages

    def solve_with_stats(self, ini: Array, v_prev: Array | None = None,
                         t: float | None = None, event_times: Array | None = None) -> tuple[Array, Array]:
        """Solve voltages and return iteration count."""
        if ini.ndim != 3:
            raise ValueError("solve_with_stats expects a 3-D state.")
        voltages, _, count = self._dispatch(ini, v_prev, t, event_times)
        return voltages, count

    def solve_with_diagnostics(self, ini: Array, v_prev: Array | None = None,
                               t: float | None = None, event_times: Array | None = None) -> tuple[Array, Array, Array]:
        """Solve voltages returning (voltages, residuals, iterations)."""
        if ini.ndim != 3:
            raise ValueError("solve_with_diagnostics expects a 3-D state.")
        return self._dispatch(ini, v_prev, t, event_times)

    def compute_jacobian_at_state(self, ini: Array) -> Array:
        """Compute the voltage-residual Jacobian via forward-mode AD."""
        v0_flat = ini[:, 0, -2:].flatten()

        def residual_fn(v_flat: Array) -> Array:
            v = v_flat.reshape((-1, 2))
            return self.residual(self.reconstruct_state(ini, v)).flatten()

        return jax.jacfwd(residual_fn)(v0_flat)

    # ── internal dispatch ────────────────────────────────────────────────

    def _effective_tol(self, t, event_times):
        tol = self.tol
        if self.adaptive_tolerance and t is not None and event_times is not None:
            dist = jnp.min(jnp.abs(event_times - t))
            tol = jnp.where(dist < self.event_proximity_threshold,
                            self.tol, self.tol * self.adaptive_tol_factor)
        return tol

    def _analytical_network_jacobian(self, voltages: Array) -> Array:
        """Compute the network Jacobian analytically – O(n²) element-wise ops.

        The network currents are I = Y·V where V is in rectangular form:
            I_r = G·Vr − B·Vi,   I_i = G·Vi + B·Vr
        with Vr = Vm·cos(Va), Vi = Vm·sin(Va).

        Returns a (2n, 2n) Jacobian in the *interleaved* column layout
        [Vm₀, Va₀, Vm₁, Va₁, …] and row layout [I_r₀…I_r_{n−1}, I_i₀…I_i_{n−1}].
        """
        G = self.network.G
        B = self.network.B
        Vm = voltages[:, 0]
        Va = voltages[:, 1]
        n = G.shape[0]

        cos_a = jnp.cos(Va)
        sin_a = jnp.sin(Va)
        Vm_cos = Vm * cos_a
        Vm_sin = Vm * sin_a

        # dI_r[i]/dVm[j] = G[i,j]·cos(Va_j) − B[i,j]·sin(Va_j)
        dIr_dVm = G * cos_a[None, :] - B * sin_a[None, :]
        # dI_r[i]/dVa[j] = −G[i,j]·Vm_j·sin(Va_j) − B[i,j]·Vm_j·cos(Va_j)
        dIr_dVa = -G * Vm_sin[None, :] - B * Vm_cos[None, :]
        # dI_i[i]/dVm[j] = G[i,j]·sin(Va_j) + B[i,j]·cos(Va_j)
        dIi_dVm = G * sin_a[None, :] + B * cos_a[None, :]
        # dI_i[i]/dVa[j] = G[i,j]·Vm_j·cos(Va_j) − B[i,j]·Vm_j·sin(Va_j)
        dIi_dVa = G * Vm_cos[None, :] - B * Vm_sin[None, :]

        J = jnp.zeros((2 * n, 2 * n), dtype=G.dtype)
        J = J.at[:n, 0::2].set(dIr_dVm)
        J = J.at[:n, 1::2].set(dIr_dVa)
        J = J.at[n:, 0::2].set(dIi_dVm)
        J = J.at[n:, 1::2].set(dIi_dVa)
        return J

    def _analytical_network_jacobian_block(self, voltages: Array) -> Array:
        """Same as above but in *block* layout: columns [Vm_all | Va_all],
        rows [I_r_all | I_i_all].  Used by the Schur solver."""
        G = self.network.G
        B = self.network.B
        Vm = voltages[:, 0]
        Va = voltages[:, 1]

        cos_a = jnp.cos(Va)
        sin_a = jnp.sin(Va)
        Vm_cos = Vm * cos_a
        Vm_sin = Vm * sin_a

        dIr_dVm = G * cos_a[None, :] - B * sin_a[None, :]
        dIr_dVa = -G * Vm_sin[None, :] - B * Vm_cos[None, :]
        dIi_dVm = G * sin_a[None, :] + B * cos_a[None, :]
        dIi_dVa = G * Vm_cos[None, :] - B * Vm_sin[None, :]

        return jnp.block([
            [dIr_dVm, dIr_dVa],
            [dIi_dVm, dIi_dVa],
        ])

    def compute_analytical_jacobian(self, ini: Array, layout: str = "interleaved") -> Array:
        """Compute the full residual Jacobian using analytical network part + AD component part.

        Much cheaper than ``jax.jacfwd`` on the full residual because the
        network part (O(n²) element-wise ops) replaces O(n³) AD tracing
        through matrix-vector products.
        """
        v0 = ini[:, 0, -2:]
        n = v0.shape[0]

        if layout == "block":
            J_net = self._analytical_network_jacobian_block(v0)
            def comp_fn(v_flat):
                v = v_flat.reshape((2, n)).T
                state = self.reconstruct_state(ini, v)
                cr, ci = self.network.calculate_currents_components(state)
                return jnp.concatenate([cr, ci])
            v_flat = v0.T.flatten()
        else:
            J_net = self._analytical_network_jacobian(v0)
            def comp_fn(v_flat):
                v = v_flat.reshape((-1, 2))
                state = self.reconstruct_state(ini, v)
                cr, ci = self.network.calculate_currents_components(state)
                return jnp.concatenate([cr, ci])
            v_flat = v0.flatten()

        J_comp = jax.jacfwd(comp_fn)(v_flat)
        return J_net - J_comp

    def solve_with_jacobian(self, ini: Array, J_lu: tuple,
                            v_prev: Array | None = None) -> tuple[Array, Array, Array]:
        """Chord solve using a *pre-computed* LU factorisation of the Jacobian.

        Intended for trajectory solves that reuse the Jacobian from an earlier
        solve in the same macro-step.
        """
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()

        def res_fn(v_flat):
            return self.residual(
                self.reconstruct_state(ini, v_flat.reshape((-1, 2)))
            ).flatten()

        r0 = res_fn(v0_flat)
        r0_norm = jnp.linalg.norm(r0)

        def _already_ok(_):
            return y0_default, r0.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _iterate(_):
            def body(carry):
                v, r, prev_norm, k = carry
                dv = jsp.lu_solve(J_lu, -r)
                v_new = v + dv
                r_new = res_fn(v_new)
                return (v_new, r_new, jnp.linalg.norm(r), k + 1)

            def cond(carry):
                _, r, prev_norm, k = carry
                cur_norm = jnp.linalg.norm(r)
                not_converged = cur_norm >= self.tol
                not_stagnated = (k < 2) | (cur_norm < 0.9 * prev_norm)
                return jnp.logical_and(
                    jnp.logical_and(not_converged, not_stagnated),
                    k < self.max_iter,
                )

            v_final, r_final, _, n_iter = jax.lax.while_loop(
                cond, body, (v0_flat, r0, jnp.array(jnp.inf, dtype=r0.dtype), jnp.array(0, jnp.int32))
            )
            return v_final.reshape((-1, 2)), r_final.reshape((-1, 2)), n_iter

        return jax.lax.cond(r0_norm <= self.tol, _already_ok, _iterate, operand=None)

    def _dispatch(self, ini, v_prev, t, event_times):
        """Route to the selected solver backend."""
        solver = self.solver.lower()
        if solver in ("schur", "schur_refresh"):
            return self._schur_solve(ini, v_prev, t, event_times)
        if solver == "chord":
            return self._chord_solve(ini, v_prev, t, event_times)
        if solver == "broyden":
            return self._broyden_solve(ini, v_prev, t, event_times)
        if solver == "jfnewton":
            return self._jfnewton_solve(ini, v_prev, t, event_times)
        if solver == "analytical":
            return self._analytical_solve(ini, v_prev, t, event_times)
        if solver == "scan_newton":
            return self._scan_newton_solve(ini, v_prev, t, event_times)
        # Default: Optimistix Newton
        return self._newton_solve(ini, v_prev, t, event_times)

    # ── Fixed-iteration scan Newton (differentiable via reverse-mode AD) ─────

    def _scan_newton_solve(self, ini, v_prev, t, event_times):
        """IFT-Newton solver — fully differentiable via the Implicit Function Theorem.

        This solver provides correct, NaN-free gradients for the converged voltage
        solution without differentiating through every Newton iteration.

        **Algorithm (two-phase)**

        *Phase 1 — Convergence (no gradient):*
        Run ``max_iter`` Chord-Newton steps using a fixed Jacobian to find the
        converged voltage ``v*``.  The entire convergence loop is wrapped in
        ``stop_gradient`` so that JAX does not trace through it during the
        backward pass.  This means ``lax.while_loop``-style convergence is
        safe here.

        *Phase 2 — IFT gradient (one differentiable step):*
        At the converged point ``v*`` where ``F(v*, ini) ≈ 0``, the Implicit
        Function Theorem says:

            dv*/d_ini = -J_v^{-1} (∂F/∂ini)

        We realise this by performing ONE Newton step whose gradient flows through
        the residual ``F(v*, ini)`` with respect to ``ini`` (but NOT through
        ``v*`` itself, which is already stopped):

            delta = -J^{-1} F(v*, ini)   ← differentiable in ini
            v_grad = v* + delta

        Then we return a value whose *forward* component equals ``v*`` (correct
        for the ODE state) but whose *gradient* equals the IFT gradient:

            v_out = stop_grad(v* - v_grad) + v_grad

        This is equivalent to a custom VJP but implemented inline with JAX
        primitives, avoiding the complexities of ``custom_vjp`` on equinox modules.

        Use ``solver="scan_newton"`` when you need gradients through the
        simulation, e.g. for parameter optimisation or gradient-based attacks.
        """
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()

        def res_fn(v_flat):
            return self.residual(
                self.reconstruct_state(ini, v_flat.reshape((-1, 2)))
            ).flatten()

        # ── Phase 1: Converge to v* (no gradient through these iterations) ──
        # Compute J once at the warm start; stop all gradients through the
        # convergence loop so that JAX's reverse pass ignores it entirely.
        J_init = jax.lax.stop_gradient(jax.jacobian(res_fn)(v0_flat))

        def chord_step_no_grad(v_flat, _):
            r = jax.lax.stop_gradient(res_fn(v_flat))
            delta = jnp.linalg.solve(J_init, -r)
            return v_flat + delta, r

        v_star_flat, residuals_sg = jax.lax.scan(
            chord_step_no_grad, v0_flat, None, length=self.max_iter
        )
        v_star_flat = jax.lax.stop_gradient(v_star_flat)

        # ── Phase 2: One differentiable step for IFT gradient ──────────────
        # J is treated as a constant (stop_gradient), so backward only traces
        # through res_fn(v_star_flat, ini) — the sensitivity of the residual
        # at the converged point w.r.t. the input state ini.
        J_star = jax.lax.stop_gradient(jax.jacobian(res_fn)(v_star_flat))
        r_star = res_fn(v_star_flat)           # differentiable in ini
        ift_delta = jnp.linalg.solve(J_star, -r_star)
        v_grad_flat = v_star_flat + ift_delta  # IFT gradient carrier

        # Combine: forward value = v* (converged), gradient = IFT gradient.
        # stop_grad(v* - v_grad) = stop_grad(-ift_delta) = constant.
        # So v_out = v* in the forward pass; gradient of v_out = gradient of v_grad.
        v_out_flat = jax.lax.stop_gradient(v_star_flat - v_grad_flat) + v_grad_flat

        v_out = v_out_flat.reshape((-1, 2))
        r_out = jax.lax.stop_gradient(r_star.reshape((-1, 2)))
        return v_out, r_out, jnp.array(self.max_iter, dtype=jnp.int32)

    # ── Newton (Optimistix) ──────────────────────────────────────────────

    def _newton_solve(self, ini, v_prev, t, event_times):
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        eff_tol = self._effective_tol(t, event_times)

        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run_newton(_):
            def _residual(voltages, _args=None):
                return self.residual(self.reconstruct_state(ini, voltages)).reshape(voltages.shape)

            solver = optx.Newton(rtol=0.0, atol=float(eff_tol))
            sol = optx.root_find(_residual, solver, v0, max_steps=self.max_iter, throw=False)
            v_sol = sol.value
            r_vec = self.residual(self.reconstruct_state(ini, v_sol))
            count = jnp.asarray(sol.stats.get("num_steps", jnp.zeros((), dtype=jnp.int32)), dtype=jnp.int32)
            return v_sol, r_vec.reshape(v_sol.shape), count

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run_newton, operand=None)

    # ── Chord ────────────────────────────────────────────────────────────

    def _chord_solve(self, ini, v_prev, t, event_times):
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()
        eff_tol = self._effective_tol(t, event_times)

        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run_chord(_):
            def res_fn(v_flat):
                return self.residual(self.reconstruct_state(ini, v_flat.reshape((-1, 2)))).flatten()

            # Analytical network Jacobian + AD component Jacobian
            J_net = self._analytical_network_jacobian(v0)
            def _comp_fn(v_flat):
                v = v_flat.reshape((-1, 2))
                state = self.reconstruct_state(ini, v)
                cr, ci = self.network.calculate_currents_components(state)
                return jnp.concatenate([cr, ci])
            J = J_net - jax.jacfwd(_comp_fn)(v0_flat)
            op = lx.MatrixLinearOperator(J)
            r0 = res_fn(v0_flat)

            # OPTIMIZATION: Carry residual in state to avoid double evaluation.
            # Previously cond() and body() both called res_fn(v).
            def body(carry):
                v, r, prev_norm, k = carry
                dv = lx.linear_solve(op, -r, solver=lx.LU(), throw=False).value
                v_new = v + dv
                r_new = res_fn(v_new)
                return (v_new, r_new, jnp.linalg.norm(r), k + 1)

            def cond(carry):
                _, r, prev_norm, k = carry
                cur_norm = jnp.linalg.norm(r)
                not_converged = cur_norm >= eff_tol
                not_stagnated = (k < 2) | (cur_norm < 0.9 * prev_norm)
                return jnp.logical_and(
                    jnp.logical_and(not_converged, not_stagnated),
                    k < self.max_iter,
                )

            v_final, r_final, _, n_iter = jax.lax.while_loop(
                cond, body, (v0_flat, r0, jnp.array(jnp.inf, dtype=r0.dtype), jnp.array(0, jnp.int32))
            )
            v_out = v_final.reshape((-1, 2))
            r_out = r_final.reshape((-1, 2))
            return v_out, r_out, n_iter

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run_chord, operand=None)

    # ── Broyden (rank-1 Jacobian update) ─────────────────────────────────

    def _broyden_solve(self, ini, v_prev, t, event_times):
        """Good Broyden method: J_{k+1} = J_k + (Δf - J_k·Δv)·Δv^T / (Δv^T·Δv).

        Computes the Jacobian once at the initial guess, then performs cheap
        rank-1 updates after each step.  This sits between full Newton
        (recompute J every step, O(n^3) per iter) and Chord (freeze J,
        superlinear convergence lost).  Broyden retains superlinear
        convergence while costing only O(n^2) per update.
        """
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()
        eff_tol = self._effective_tol(t, event_times)

        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run_broyden(_):
            def res_fn(v_flat):
                return self.residual(self.reconstruct_state(ini, v_flat.reshape((-1, 2)))).flatten()

            # Analytical network Jacobian + AD component Jacobian
            J_net = self._analytical_network_jacobian(v0)
            def _comp_fn(v_flat):
                v = v_flat.reshape((-1, 2))
                state = self.reconstruct_state(ini, v)
                cr, ci = self.network.calculate_currents_components(state)
                return jnp.concatenate([cr, ci])
            J0 = J_net - jax.jacfwd(_comp_fn)(v0_flat)
            r0 = res_fn(v0_flat)

            def body(carry):
                v, J, r_prev, k = carry
                # Solve J·dv = -r using LU
                op = lx.MatrixLinearOperator(J)
                dv = lx.linear_solve(op, -r_prev, solver=lx.LU(), throw=False).value
                v_new = v + dv
                r_new = res_fn(v_new)
                # Broyden rank-1 update: J_new = J + (Δr - J·dv) ⊗ dv / (dv·dv)
                dr = r_new - r_prev
                numerator = dr - J @ dv
                denom = jnp.dot(dv, dv)
                # Safe division (skip update if step is tiny)
                safe_denom = jnp.where(denom > 1e-30, denom, 1.0)
                J_new = J + jnp.outer(numerator, dv) / safe_denom
                return (v_new, J_new, r_new, k + 1)

            def cond(carry):
                _, _, r, k = carry
                return jnp.logical_and(jnp.linalg.norm(r) >= eff_tol, k < self.max_iter)

            v_final, _, r_final, n_iter = jax.lax.while_loop(
                cond, body, (v0_flat, J0, r0, jnp.array(0, jnp.int32))
            )
            v_out = v_final.reshape((-1, 2))
            r_out = r_final.reshape((-1, 2))
            return v_out, r_out, n_iter

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run_broyden, operand=None)

    # ── Jacobian-free Newton via GMRES ───────────────────────────────────

    def _jfnewton_solve(self, ini, v_prev, t, event_times):
        """Newton iteration using GMRES for the linear solve.

        The Jacobian-vector product J·v is computed via ``jax.jvp`` (forward-mode
        AD) without ever materialising the dense Jacobian matrix.  The linear
        system is solved with GMRES from lineax, which only needs mat-vec products.

        Cost per iteration: O(n · restart) residual evaluations (typically restart~20),
        vs O(n^2) for dense LU.  Dominates for large networks (n > ~100 buses).
        """
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()
        eff_tol = self._effective_tol(t, event_times)

        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run_jfnewton(_):
            def res_fn(v_flat):
                return self.residual(self.reconstruct_state(ini, v_flat.reshape((-1, 2)))).flatten()

            r0 = res_fn(v0_flat)

            # OPTIMIZATION: Carry residual in state to avoid double evaluation.
            def body(carry):
                v, r, k = carry
                # Jacobian-free: wrap J·w as jvp without materialising J
                jac_op = lx.JacobianLinearOperator(lambda x, _: res_fn(x), v, args=None)
                gmres = lx.GMRES(rtol=1e-6, atol=float(eff_tol), max_steps=50, restart=20)
                dv = lx.linear_solve(jac_op, -r, solver=gmres, throw=False).value
                v_new = v + dv
                r_new = res_fn(v_new)
                return (v_new, r_new, k + 1)

            def cond(carry):
                _, r, k = carry
                return jnp.logical_and(jnp.linalg.norm(r) >= eff_tol, k < self.max_iter)

            v_final, r_final, n_iter = jax.lax.while_loop(
                cond, body, (v0_flat, r0, jnp.array(0, jnp.int32))
            )
            v_out = v_final.reshape((-1, 2))
            r_out = r_final.reshape((-1, 2))
            return v_out, r_out, n_iter

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run_jfnewton, operand=None)

    # ── Analytical Newton ──────────────────────────────────────────────

    def _analytical_solve(self, ini, v_prev, t, event_times):
        """Newton solver using analytical network Jacobian + AD component Jacobian.

        The network part of the Jacobian is computed analytically in O(n²)
        element-wise operations instead of O(n³) AD tracing through matrix-vector
        products.  The component part still uses ``jacfwd`` but on a smaller
        function.  The Jacobian is recomputed at each Newton iteration for
        quadratic convergence (the analytical computation is cheap).
        """
        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_flat = v0.flatten()
        eff_tol = self._effective_tol(t, event_times)

        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run(_):
            def res_fn(v_flat):
                return self.residual(
                    self.reconstruct_state(ini, v_flat.reshape((-1, 2)))
                ).flatten()

            # Component Jacobian function (AD only on component currents)
            def comp_fn(v_flat):
                v = v_flat.reshape((-1, 2))
                state = self.reconstruct_state(ini, v)
                cr, ci = self.network.calculate_currents_components(state)
                return jnp.concatenate([cr, ci])

            r0 = res_fn(v0_flat)

            def body(carry):
                v, r, prev_norm, k = carry
                # Recompute analytical Jacobian at current v (cheap: O(n²))
                v_2d = v.reshape((-1, 2))
                J_net = self._analytical_network_jacobian(v_2d)
                J_comp = jax.jacfwd(comp_fn)(v)
                J = J_net - J_comp
                dv = jsp.solve(J, -r, assume_a="gen")
                v_new = v + dv
                r_new = res_fn(v_new)
                return (v_new, r_new, jnp.linalg.norm(r), k + 1)

            def cond(carry):
                _, r, prev_norm, k = carry
                cur_norm = jnp.linalg.norm(r)
                # Stop if converged OR stagnated (residual didn't decrease by 10%)
                not_converged = cur_norm >= eff_tol
                not_stagnated = (k < 2) | (cur_norm < 0.9 * prev_norm)
                return jnp.logical_and(
                    jnp.logical_and(not_converged, not_stagnated),
                    k < self.max_iter,
                )

            v_final, r_final, _, n_iter = jax.lax.while_loop(
                cond, body, (v0_flat, r0, jnp.array(jnp.inf, dtype=r0.dtype), jnp.array(0, jnp.int32))
            )
            return v_final.reshape((-1, 2)), r_final.reshape((-1, 2)), n_iter

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run, operand=None)

    # ── Schur-Newton ─────────────────────────────────────────────────────

    def _schur_solve(self, ini, v_prev, t, event_times):
        if self.schur_meta is None:
            raise ValueError("schur_meta is None. Call build_schur_meta_from_network() first.")

        meta = self.schur_meta
        damping = self.schur_damping
        refresh_k = self.jacobian_refresh_rate

        num_blocks = int(meta["num_blocks"])
        block_sizes = jnp.array(meta["block_sizes"], dtype=jnp.int32)
        sep_size = int(meta["sep_size"])
        max_bs = int(meta["max_bs"])

        var_perm = jnp.array(meta["var_perm"], dtype=jnp.int32)
        eq_perm = jnp.array(meta["eq_perm"], dtype=jnp.int32)
        inv_var_perm = jnp.array(meta["inv_var_perm"], dtype=jnp.int32)
        starts_j = jnp.array(meta["starts"], dtype=jnp.int32)
        bs_j = block_sizes
        zero32 = jnp.int32(0)

        n_buses = int(meta["n_buses"])
        var_buses = jnp.array(meta["var_buses"], dtype=jnp.int32)

        y0_default = ini[:, 0, -2:]
        v0 = v_prev if (v_prev is not None and self.use_warm_start) else y0_default
        v0_var = v0[var_buses]
        v0_flat = v0_var.T.flatten()  # block format: [vm_all, va_all]

        eff_tol = self._effective_tol(t, event_times)
        init_r = self.residual(ini)
        init_norm = jnp.linalg.norm(init_r)

        def _already_converged(_):
            return y0_default, init_r.reshape(y0_default.shape), jnp.zeros((), dtype=jnp.int32)

        def _run_schur(_):
            def res_fn(v_flat):
                v_full = v_flat.reshape((2, n_buses)).T
                state = self.reconstruct_state(ini, v_full)
                r = self.residual(state)
                return jnp.concatenate([r[:n_buses], r[n_buses:]])

            # Analytical Jacobian: network part O(n²) + component AD
            def jac_fn(v_flat):
                v_full = v_flat.reshape((2, n_buses)).T
                J_net = self._analytical_network_jacobian_block(v_full)
                def comp_fn(vf):
                    vv = vf.reshape((2, n_buses)).T
                    state = self.reconstruct_state(ini, vv)
                    cr, ci = self.network.calculate_currents_components(state)
                    return jnp.concatenate([cr, ci])
                J_comp = jax.jacfwd(comp_fn)(v_flat)
                return J_net - J_comp

            # Store reference for fullsolve fallback
            _jac_fn = jac_fn

            # ── Schur factorisation cache ────────────────────────────
            def _build_cache(J_p):
                n = J_p.shape[0]
                ss = n - sep_size

                Jii = J_p[:ss, :ss]
                Jis = J_p[:ss, ss:]
                Jsi = J_p[ss:, :ss]
                Jss = J_p[ss:, ss:]

                # Pad for safe dynamic slicing
                Jii_p = jnp.zeros((ss + max_bs, ss + max_bs), dtype=J_p.dtype).at[:ss, :ss].set(Jii)
                Jis_p = jnp.zeros((ss + max_bs, sep_size), dtype=J_p.dtype).at[:ss, :].set(Jis)
                Jsi_p = jnp.zeros((sep_size, ss + max_bs), dtype=J_p.dtype).at[:, :ss].set(Jsi)

                def extract_block(i):
                    s, bs = starts_j[i], bs_j[i]
                    A_raw = jax.lax.dynamic_slice(Jii_p, (s, s), (max_bs, max_bs))
                    B_raw = jax.lax.dynamic_slice(Jis_p, (s, zero32), (max_bs, sep_size))
                    C_raw = jax.lax.dynamic_slice(Jsi_p, (zero32, s), (sep_size, max_bs))
                    idx = jnp.arange(max_bs, dtype=jnp.int32)
                    mask_sq = (idx[:, None] < bs) & (idx[None, :] < bs)
                    mask_row = idx[:, None] < bs
                    mask_col = idx[None, :] < bs
                    I = jnp.eye(max_bs, dtype=J_p.dtype)
                    A = jnp.where(mask_sq, A_raw, I) + damping * I
                    B = jnp.where(mask_row, B_raw, 0.0)
                    C = jnp.where(mask_col, C_raw, 0.0)
                    return A, B, C

                A_stk, B_stk, C_stk = jax.vmap(extract_block)(jnp.arange(num_blocks, dtype=jnp.int32))
                lu_stk = jax.vmap(jsp.lu_factor)(A_stk)
                Wi_stk = jax.vmap(lambda lu, B: jsp.lu_solve(lu, B))(lu_stk, B_stk)
                return (lu_stk, Wi_stk, C_stk, Jss)

            # ── One Schur Newton step ────────────────────────────────
            def _step(v, cache):
                lu_stk, Wi_stk, C_stk, Jss = cache
                r = res_fn(v)
                r_p = r[eq_perm]
                n = r_p.shape[0]
                ss = n - sep_size

                def _fullsolve():
                    J = jac_fn(v)
                    Jp = J[eq_perm][:, var_perm]
                    return v + jsp.solve(Jp, -r_p, assume_a="gen")[inv_var_perm]

                def _schur():
                    ri, rs = r_p[:ss], r_p[ss:]
                    ri_p = jnp.zeros((ss + max_bs,), dtype=r.dtype).at[:ss].set(ri)

                    def extract_rhs(i):
                        rr = jax.lax.dynamic_slice(ri_p, (starts_j[i],), (max_bs,))
                        return jnp.where(jnp.arange(max_bs, dtype=jnp.int32) < bs_j[i], rr, 0.0)

                    r_stk = jax.vmap(extract_rhs)(jnp.arange(num_blocks, dtype=jnp.int32))
                    yi_stk = jax.vmap(lambda lu, rr: jsp.lu_solve(lu, -rr))(lu_stk, r_stk)

                    S = Jss - jnp.sum(jax.vmap(lambda C, W: C @ W)(C_stk, Wi_stk), axis=0)
                    rhs = -rs - jnp.sum(jax.vmap(lambda C, y: C @ y)(C_stk, yi_stk), axis=0)
                    S = S + damping * jnp.eye(S.shape[0], dtype=S.dtype)
                    ds = jsp.solve(S, rhs, assume_a="gen")

                    di_stk = yi_stk - jax.vmap(lambda W: W @ ds)(Wi_stk)
                    parts = [di_stk[i, :int(meta["block_sizes"][i])] for i in range(num_blocks)]
                    di = jnp.concatenate(parts) if parts else jnp.zeros((0,), dtype=ds.dtype)
                    dz_p = jnp.concatenate([di, ds])
                    return v + dz_p[inv_var_perm]

                return jax.lax.cond(
                    (sep_size == 0) | (ss <= 0) | (max_bs == 0),
                    _fullsolve, _schur,
                )

            # ── While loop ───────────────────────────────────────────
            v_curr = v0_flat
            J0 = jac_fn(v_curr)
            Jp0 = J0[eq_perm][:, var_perm]
            cache0 = _build_cache(Jp0)
            rnorm0 = jnp.linalg.norm(res_fn(v_curr))

            def body(carry):
                v, cache, rnorm, k = carry
                do_refresh = (refresh_k <= 1) | ((k % refresh_k) == 0)

                def _refresh(_):
                    Jp = jac_fn(v)[eq_perm][:, var_perm]
                    return _build_cache(Jp)

                cache = jax.lax.cond(do_refresh, _refresh, lambda _: cache, operand=None)
                v_new = _step(v, cache)
                return (v_new, cache, jnp.linalg.norm(res_fn(v_new)), k + 1)

            def cond(carry):
                _, _, rnorm, k = carry
                return jnp.logical_and(rnorm >= eff_tol, k < self.max_iter)

            v_final_flat, _, _, n_iter = jax.lax.while_loop(
                cond, body, (v_curr, cache0, rnorm0, jnp.array(0, jnp.int32))
            )
            v_out = v_final_flat.reshape((2, n_buses)).T
            r_out = res_fn(v_final_flat).reshape((2, n_buses)).T
            return v_out, r_out, n_iter

        return jax.lax.cond(init_norm <= eff_tol, _already_converged, _run_schur, operand=None)
