"""
Novel Tutorial: Mixture-of-Experts Multi-Fidelity Solver for Power Systems

This tutorial implements a learned routing strategy that decides -- per scenario
-- whether a cheap neural surrogate is accurate enough or whether the full
differentiable solver must be invoked.  The result is a *multi-fidelity
inference engine* that preserves the accuracy of the physics-based simulator
while approaching the throughput of a pure neural network.

Architecture
------------
::

    Scenario (load perturbation)
        |
        v
    +-----------------+
    | Gating Network  |  (small MLP, predicts confidence score)
    +-----------------+
        |           |
       high        low
     confidence  confidence
        |           |
        v           v
    +----------+  +------------------+
    | Surrogate|  | Full Simulator   |
    |  (MLP)   |  | (JAX/RPNN scan)  |
    +----------+  +------------------+
        |           |
        v           v
    peak_freq_deviation (scalar)

Training pipeline
-----------------
1. Generate training data by running the full simulator on random load
   perturbations of IEEE Case 9.
2. Train the surrogate MLP to predict peak frequency deviation from
   the initial-state feature vector.
3. Train the gating network to minimise prediction error while
   maximising surrogate usage (a soft routing objective).
4. At inference time, the gating network routes easy scenarios to the
   fast surrogate and hard scenarios to the full solver.

Why this matters
----------------
* Power system operators need to evaluate thousands of contingency
  scenarios within seconds.  Running every one through a full solver
  is often too slow; running all through a neural network risks
  unacceptable errors on corner cases.
* The MoE router learns which scenarios are "easy" (well inside the
  training distribution) and which are "hard" (near stability
  boundaries), giving the best of both worlds.

Run from repository root::

    python tutorials/novel/moe_multi_fidelity_solver.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


# ============================================================================
# 1. IEEE Case 9 setup helpers
# ============================================================================

def build_case9(duration: float = 0.5, num_points: int = 101):
    """Build the reduced IEEE Case 9 system and return everything needed."""
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()
    network, initial_state, pp_net, keep_buses, _ = rpnn_cli.build_case(
        net, duration=duration, num_points=num_points,
    )
    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(pp_net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(b) for b in pp_net.gen.bus.to_numpy()]
    load_buses = [int(b) for b in pp_net.load.bus.to_numpy()]
    gen_indices = [keep_map[b] for b in gen_buses]
    load_indices = [keep_map[b] for b in load_buses]
    return (
        network,
        jnp.asarray(initial_state),
        gen_indices,
        load_indices,
        keep_buses,
    )


def run_single_scenario(network, initial_state, gen_indices, load_indices,
                        load_scales, duration=0.5, num_points=101):
    """Run the full simulator with a specific load perturbation.

    Returns the peak absolute frequency deviation across all generators
    over the simulation horizon.
    """
    state = initial_state.copy()
    for i, li in enumerate(load_indices):
        state = state.at[li, 0, 0].multiply(load_scales[i])
        state = state.at[li, 0, 1].multiply(load_scales[i])

    sim = Simulator(network=network, verbose=False)
    sim.run(state, t_final=duration, num_points=num_points)

    # Collect generator rotor speeds across all history entries
    omegas = []
    for entry in sim.history:
        s = entry[1]  # state at this timestep
        omega_gens = s[jnp.array(gen_indices), 0, 1]
        omegas.append(omega_gens)
    omegas = jnp.stack(omegas)  # (T, n_gen)
    omega_0 = omegas[0]
    peak_dev = float(jnp.max(jnp.abs(omegas - omega_0)))
    return peak_dev


def extract_features(initial_state, load_indices, gen_indices, load_scales):
    """Build a feature vector from the scenario parameters.

    Features: load P/Q values (after scaling) and generator initial delta/omega.
    """
    feats = []
    for i, li in enumerate(load_indices):
        feats.append(float(initial_state[li, 0, 0]) * load_scales[i])
        feats.append(float(initial_state[li, 0, 1]) * load_scales[i])
    for gi in gen_indices:
        feats.append(float(initial_state[gi, 0, 0]))  # delta
        feats.append(float(initial_state[gi, 0, 1]))  # omega
    return np.array(feats, dtype=np.float64)


# ============================================================================
# 2. Neural surrogate -- maps features to peak frequency deviation
# ============================================================================

class SurrogateMLP(eqx.Module):
    """Fast MLP that predicts peak frequency deviation from scenario features."""
    layers: list

    def __init__(self, input_dim: int, hidden: int = 64, *, key):
        keys = jax.random.split(key, 4)
        self.layers = [
            eqx.nn.Linear(input_dim, hidden, key=keys[0]),
            eqx.nn.Linear(hidden, hidden, key=keys[1]),
            eqx.nn.Linear(hidden, hidden // 2, key=keys[2]),
            eqx.nn.Linear(hidden // 2, 1, key=keys[3]),
        ]

    def __call__(self, x: Array) -> Array:
        """Forward pass.  x shape: (input_dim,) -> scalar prediction."""
        h = x
        for layer in self.layers[:-1]:
            h = jax.nn.gelu(layer(h))
        return self.layers[-1](h).squeeze(-1)


# ============================================================================
# 3. Gating network -- decides whether to use surrogate or full solver
# ============================================================================

class GatingNetwork(eqx.Module):
    """Small MLP that outputs a confidence score in [0, 1].

    High confidence -> use the surrogate (fast path).
    Low confidence  -> fall back to the full solver (slow path).
    """
    layers: list

    def __init__(self, input_dim: int, hidden: int = 32, *, key):
        keys = jax.random.split(key, 3)
        self.layers = [
            eqx.nn.Linear(input_dim, hidden, key=keys[0]),
            eqx.nn.Linear(hidden, hidden, key=keys[1]),
            eqx.nn.Linear(hidden, 1, key=keys[2]),
        ]

    def __call__(self, x: Array) -> Array:
        """Return a scalar confidence in [0, 1]."""
        h = x
        for layer in self.layers[:-1]:
            h = jax.nn.relu(layer(h))
        return jax.nn.sigmoid(self.layers[-1](h).squeeze(-1))


# ============================================================================
# 4. Training utilities
# ============================================================================

def train_surrogate(surrogate, features, targets, num_epochs=300, lr=1e-3):
    """Train the surrogate MLP on (features, peak_freq_deviation) pairs."""
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(eqx.filter(surrogate, eqx.is_array))

    @eqx.filter_jit
    def step(model, opt_s, x_batch, y_batch):
        def loss_fn(m):
            preds = jax.vmap(m)(x_batch)
            return jnp.mean((preds - y_batch) ** 2)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, new_opt = optimizer.update(grads, opt_s, model)
        new_model = eqx.apply_updates(model, updates)
        return new_model, new_opt, loss

    x = jnp.array(features)
    y = jnp.array(targets)

    for epoch in range(num_epochs):
        surrogate, opt_state, loss = step(surrogate, opt_state, x, y)
        if epoch % 50 == 0 or epoch == num_epochs - 1:
            print(f"    Epoch {epoch:4d}  MSE = {loss:.8f}")
    return surrogate


def train_gate(gate, surrogate, features, targets, num_epochs=200, lr=1e-3,
               usage_weight=0.3, threshold=0.5):
    """Train the gating network with a composite objective.

    The gate learns to route scenarios to the surrogate when the surrogate
    is accurate, and to the full solver otherwise.  The loss has two terms:

    1. Accuracy penalty: if the gate routes to the surrogate but the
       surrogate error exceeds a tolerance, penalise the gate.
    2. Usage bonus: reward the gate for routing to the surrogate (fast path).

    The result is a gate that is confident only when the surrogate is reliable.
    """
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(eqx.filter(gate, eqx.is_array))

    # Pre-compute surrogate predictions (fixed during gate training)
    x = jnp.array(features)
    y = jnp.array(targets)
    surrogate_preds = jax.vmap(surrogate)(x)
    surrogate_errors = jnp.abs(surrogate_preds - y)

    @eqx.filter_jit
    def step(g, opt_s):
        def loss_fn(g_model):
            confidences = jax.vmap(g_model)(x)  # (N,) in [0, 1]
            # Accuracy penalty: high confidence on high-error scenarios is bad
            accuracy_loss = jnp.mean(confidences * surrogate_errors ** 2)
            # Usage bonus: encourage routing to the surrogate
            usage_loss = jnp.mean((1.0 - confidences) ** 2)
            return accuracy_loss + usage_weight * usage_loss
        loss, grads = eqx.filter_value_and_grad(loss_fn)(g)
        updates, new_opt = optimizer.update(grads, opt_s, g)
        new_g = eqx.apply_updates(g, updates)
        return new_g, new_opt, loss

    for epoch in range(num_epochs):
        gate, opt_state, loss = step(gate, opt_state)
        if epoch % 50 == 0 or epoch == num_epochs - 1:
            # Compute routing stats
            confs = np.array(jax.vmap(gate)(x))
            fast_frac = float(np.mean(confs > threshold))
            print(f"    Epoch {epoch:4d}  loss = {loss:.6f}  "
                  f"fast-path fraction = {fast_frac:.1%}")
    return gate


# ============================================================================
# 5. MoE inference engine
# ============================================================================

def moe_predict(gate, surrogate, features_single, full_solver_fn,
                threshold=0.5):
    """Route a single scenario through the MoE.

    Returns (prediction, used_surrogate, wall_time).
    """
    confidence = float(gate(jnp.array(features_single)))
    t0 = time.perf_counter()
    if confidence > threshold:
        pred = float(surrogate(jnp.array(features_single)))
        dt = time.perf_counter() - t0
        return pred, True, dt
    else:
        pred = full_solver_fn()
        dt = time.perf_counter() - t0
        return pred, False, dt


# ============================================================================
# 6. Main -- end-to-end demonstration
# ============================================================================

def main():
    print("=" * 70)
    print("  Mixture-of-Experts Multi-Fidelity Solver")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: build IEEE Case 9
    # ------------------------------------------------------------------
    print("\n[Step 1] Building IEEE Case 9 system ...")
    duration = 0.5
    num_points = 101
    network, initial_state, gen_indices, load_indices, keep_buses = \
        build_case9(duration=duration, num_points=num_points)
    n_loads = len(load_indices)
    n_gens = len(gen_indices)
    print(f"  Buses retained: {len(keep_buses)}, "
          f"generators: {n_gens}, loads: {n_loads}")

    # ------------------------------------------------------------------
    # Step 2: generate training data with the full simulator
    # ------------------------------------------------------------------
    print("\n[Step 2] Generating training data (full simulator) ...")
    rng = np.random.default_rng(42)
    n_train = 10

    all_features = []
    all_targets = []

    for i in range(n_train):
        scales = rng.uniform(0.8, 1.3, size=n_loads).tolist()
        feats = extract_features(initial_state, load_indices, gen_indices, scales)
        try:
            peak = run_single_scenario(
                network, initial_state, gen_indices, load_indices,
                scales, duration=duration, num_points=num_points,
            )
        except Exception as exc:
            print(f"  Scenario {i} diverged ({exc}), skipping.")
            continue
        all_features.append(feats)
        all_targets.append(peak)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n_train} scenarios evaluated")

    features_arr = np.stack(all_features)
    targets_arr = np.array(all_targets)
    input_dim = features_arr.shape[1]
    print(f"  Collected {len(all_targets)} valid scenarios, "
          f"feature dim = {input_dim}")
    print(f"  Peak freq deviation range: "
          f"[{targets_arr.min():.6f}, {targets_arr.max():.6f}]")

    # ------------------------------------------------------------------
    # Step 3: train surrogate MLP
    # ------------------------------------------------------------------
    print("\n[Step 3] Training surrogate MLP ...")
    key = jax.random.PRNGKey(0)
    key, skey = jax.random.split(key)
    surrogate = SurrogateMLP(input_dim, hidden=64, key=skey)
    surrogate = train_surrogate(surrogate, features_arr, targets_arr,
                                num_epochs=100, lr=1e-3)

    # Evaluate surrogate accuracy on training set
    train_preds = np.array(jax.vmap(surrogate)(jnp.array(features_arr)))
    train_mae = float(np.mean(np.abs(train_preds - targets_arr)))
    train_rmse = float(np.sqrt(np.mean((train_preds - targets_arr) ** 2)))
    print(f"  Surrogate train MAE  = {train_mae:.6f}")
    print(f"  Surrogate train RMSE = {train_rmse:.6f}")

    # ------------------------------------------------------------------
    # Step 4: train gating network
    # ------------------------------------------------------------------
    print("\n[Step 4] Training gating network ...")
    key, gkey = jax.random.split(key)
    gate = GatingNetwork(input_dim, hidden=32, key=gkey)
    gate = train_gate(gate, surrogate, features_arr, targets_arr,
                      num_epochs=100, lr=1e-3, usage_weight=0.3)

    # ------------------------------------------------------------------
    # Step 5: MoE evaluation on 100 new scenarios
    # ------------------------------------------------------------------
    print("\n[Step 5] Running MoE evaluation on 10 test scenarios ...")
    n_test = 10
    test_rng = np.random.default_rng(999)
    threshold = 0.5

    surrogate_count = 0
    solver_count = 0
    moe_errors = []
    surrogate_times = []
    solver_times = []

    for i in range(n_test):
        scales = test_rng.uniform(0.75, 1.35, size=n_loads).tolist()
        feats = extract_features(initial_state, load_indices, gen_indices, scales)

        # Ground truth from full solver (always computed for accuracy check)
        try:
            true_peak = run_single_scenario(
                network, initial_state, gen_indices, load_indices,
                scales, duration=duration, num_points=num_points,
            )
        except Exception:
            continue

        # MoE routing
        def solver_fn():
            return run_single_scenario(
                network, initial_state, gen_indices, load_indices,
                scales, duration=duration, num_points=num_points,
            )

        pred, used_fast, wall = moe_predict(
            gate, surrogate, feats, solver_fn, threshold=threshold,
        )

        error = abs(pred - true_peak)
        moe_errors.append(error)

        if used_fast:
            surrogate_count += 1
            surrogate_times.append(wall)
        else:
            solver_count += 1
            solver_times.append(wall)

        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n_test} evaluated  "
                  f"(fast: {surrogate_count}, slow: {solver_count})")

    # ------------------------------------------------------------------
    # Step 6: summary table
    # ------------------------------------------------------------------
    total = surrogate_count + solver_count
    fast_pct = 100.0 * surrogate_count / max(total, 1)
    slow_pct = 100.0 * solver_count / max(total, 1)
    mean_error = float(np.mean(moe_errors))
    max_error = float(np.max(moe_errors))
    avg_fast_t = float(np.mean(surrogate_times)) if surrogate_times else 0.0
    avg_slow_t = float(np.mean(solver_times)) if solver_times else 0.0

    # Estimate effective throughput improvement
    if avg_slow_t > 0 and avg_fast_t > 0:
        effective_time = (surrogate_count * avg_fast_t +
                          solver_count * avg_slow_t) / max(total, 1)
        speedup = avg_slow_t / max(effective_time, 1e-12)
    else:
        speedup = 1.0

    print("\n" + "=" * 70)
    print("  MoE Multi-Fidelity Solver -- Summary")
    print("=" * 70)
    print(f"  Total test scenarios       : {total}")
    print(f"  Routed to surrogate (fast) : {surrogate_count}  ({fast_pct:.1f}%)")
    print(f"  Routed to solver    (slow) : {solver_count}  ({slow_pct:.1f}%)")
    print(f"  Mean absolute error        : {mean_error:.6f}")
    print(f"  Max  absolute error        : {max_error:.6f}")
    print(f"  Avg surrogate wall time    : {avg_fast_t * 1e3:.2f} ms")
    print(f"  Avg solver    wall time    : {avg_slow_t * 1e3:.2f} ms")
    print(f"  Effective speedup          : {speedup:.1f}x")
    print("=" * 70)

    print("\n  Gate routing breakdown:")
    print(f"  {'Metric':<30s} {'Surrogate':>12s} {'Full Solver':>12s}")
    print(f"  {'-'*54}")
    print(f"  {'Scenario count':<30s} {surrogate_count:>12d} {solver_count:>12d}")
    print(f"  {'Fraction':<30s} {fast_pct:>11.1f}% {slow_pct:>11.1f}%")
    if surrogate_times:
        print(f"  {'Avg wall time (ms)':<30s} "
              f"{avg_fast_t*1e3:>12.2f} {avg_slow_t*1e3:>12.2f}")
    print(f"  {'Mean |error|':<30s} {mean_error:>12.6f} {'0 (exact)':>12s}")
    print(f"  {'Max  |error|':<30s} {max_error:>12.6f} {'0 (exact)':>12s}")

    print(f"\n  Effective speedup vs all-solver baseline: {speedup:.1f}x")
    print("  (surrogate handles easy scenarios; solver handles hard ones)")
    print("=" * 70)


if __name__ == "__main__":
    main()
