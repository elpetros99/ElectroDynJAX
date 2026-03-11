"""
Novel Tutorial: Mamba-Style State Space Model for Power System Time Series Forecasting

Mamba (Gu & Dao, 2023) is a selective state space model (SSM) that achieves
linear-time complexity O(n) for sequence modelling, compared to the O(n^2)
attention mechanism in transformers.  This makes it ideal for long PMU
(phasor measurement unit) sequences that can contain thousands of samples
per second.

This tutorial implements a simplified Mamba / S4 architecture from scratch
in JAX + Equinox and applies it to power system time series forecasting:

1. Generate training data by running multiple IEEE Case 9 simulations with
   random load-step disturbances, collecting voltage and frequency traces
   at all buses.
2. Implement a discretised SSM layer with zero-order hold (ZOH), using
   ``jax.lax.associative_scan`` for O(n) parallel training -- the key
   algorithmic insight that makes SSMs competitive with transformers.
3. Add Mamba-style selective gating: the B and C matrices become
   input-dependent, allowing the model to selectively remember or forget
   information based on the current input.
4. Stack 2-3 Mamba layers with residual connections into a small sequence
   model and train it to predict next-step voltage/frequency from past
   observations.
5. Evaluate with multi-step autoregressive rollout and compare against a
   simple MLP baseline.

Architecture overview::

    Input sequence x[0..T]
         |
    [ Linear projection ]
         |
    [ MambaBlock 1 ] --residual-->
         |
    [ MambaBlock 2 ] --residual-->
         |
    [ MambaBlock 3 ] --residual-->
         |
    [ Linear output head ]
         |
    Predicted next-step y[1..T+1]

Each MambaBlock contains:
    x -> Linear -> [SSM with selective B,C] -> gate * SSM_out -> + residual

The SSM is discretised via ZOH:
    A_bar = exp(Delta * A)
    B_bar = (A_bar - I) * A^{-1} * B   (simplified to Delta * B for diagonal A)

The parallel scan computes the full recurrence in O(n) work and O(log n)
depth on GPU, replacing the naive O(n) sequential loop.

Run from repository root::

    python tutorials/novel/mamba_sequence_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax
from typing import List, Tuple
from dataclasses import dataclass

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

Array = jnp.ndarray


# ============================================================================
# 1. Data generation -- IEEE Case 9 simulations
# ============================================================================

@dataclass
class SimConfig:
    """Configuration for data generation and training."""
    duration: float = 2.0
    num_points: int = 201
    num_scenarios: int = 4
    seq_len: int = 32
    d_model: int = 32
    ssm_state_dim: int = 16
    n_layers: int = 3
    learning_rate: float = 3e-4
    epochs: int = 30
    batch_size: int = 16
    seed: int = 42


def build_case9(duration: float, num_points: int, seed: int = 0):
    """Build the IEEE Case 9 system and return simulator + metadata."""
    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net, seed=seed, duration=duration, num_points=num_points,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(b) for b in net.gen.bus.to_numpy()]
    load_buses = [int(b) for b in net.load.bus.to_numpy()]

    gen_indices = [keep_map[b] for b in gen_buses]
    load_indices = [keep_map[b] for b in load_buses]

    simulator = Simulator(network=network, verbose=False)
    initial_state = jnp.asarray(initial_state)

    return simulator, initial_state, gen_indices, load_indices, keep_buses


def run_scenario(
    cfg: SimConfig,
    scenario_idx: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a single scenario with random load disturbance.

    Returns (times, voltages, omegas) arrays.
    """
    sim, ini_state, gen_idx, load_idx, keep_buses = build_case9(
        cfg.duration, cfg.num_points, seed=cfg.seed + scenario_idx * 13,
    )

    # Schedule a random load step on each load bus
    event_time = float(rng.uniform(0.3, 1.5))
    scales = rng.uniform(0.7, 1.4, size=len(load_idx))
    for slot, factor in zip(load_idx, scales):
        base_p = float(ini_state[slot, 0, 0])
        base_q = float(ini_state[slot, 0, 1])
        sim.add_step_event(
            bus_idx=int(slot), comp_idx=0, indices=[0, 1],
            deltas=[base_p * (factor - 1.0), base_q * (factor - 1.0)],
            T_event=event_time,
        )

    sim.run(ini_state, t_final=cfg.duration, num_points=cfg.num_points)

    times = np.array([e[0] for e in sim.history], dtype=np.float64)
    states = np.stack([np.asarray(e[1]) for e in sim.history], axis=0)

    # Extract voltage magnitude (V) and rotor speed (omega) at generator buses
    # State layout: [..., V, theta] are last two; omega is index 1 for generators
    n_buses = states.shape[1]
    voltages = states[:, :, 0, -2]            # (T, n_buses) -- voltage magnitude
    omegas = states[:, gen_idx, 0, 1]         # (T, n_gen) -- rotor speed

    return times, voltages.astype(np.float64), omegas.astype(np.float64)


def generate_dataset(cfg: SimConfig):
    """Generate training sequences from multiple simulation scenarios."""
    rng = np.random.default_rng(cfg.seed)
    all_features = []   # (voltage, omega) concatenated
    all_targets = []    # next-step (voltage, omega)

    print("Generating simulation data ...")
    for i in range(cfg.num_scenarios):
        times, volts, omegas = run_scenario(cfg, i, rng)
        # Combine into feature vector per timestep: [V_bus0..V_busN, omega_gen0..omega_genK]
        features = np.concatenate([volts, omegas], axis=-1)  # (T, n_features)
        print(f"  Scenario {i+1:02d}/{cfg.num_scenarios}: "
              f"{features.shape[0]} steps, event at varying time")

        # Slice into fixed-length sub-sequences for training
        T = features.shape[0]
        for start in range(0, T - cfg.seq_len - 1, cfg.seq_len // 2):
            end = start + cfg.seq_len
            if end + 1 > T:
                break
            all_features.append(features[start:end])
            all_targets.append(features[start + 1:end + 1])

    X = np.stack(all_features)  # (N, seq_len, n_features)
    Y = np.stack(all_targets)   # (N, seq_len, n_features)

    # Normalise
    feat_mean = X.mean(axis=(0, 1))
    feat_std = X.std(axis=(0, 1))
    feat_std = np.where(feat_std < 1e-10, 1.0, feat_std)

    X = (X - feat_mean) / feat_std
    Y = (Y - feat_mean) / feat_std

    print(f"  Dataset: {X.shape[0]} sequences of length {cfg.seq_len}, "
          f"{X.shape[2]} features per step")

    return (
        jnp.array(X), jnp.array(Y),
        jnp.array(feat_mean), jnp.array(feat_std),
    )


# ============================================================================
# 2. SSM / Mamba layer implementation
# ============================================================================

class SSMLayer(eqx.Module):
    """Discretised State Space Model with selective (input-dependent) B, C.

    State space equations (continuous):
        x'(t) = A x(t) + B u(t)
        y(t)  = C x(t) + D u(t)

    Discretised with zero-order hold (ZOH) for step size Delta:
        A_bar = exp(Delta * A)        (diagonal A, so element-wise exp)
        B_bar = Delta * B             (first-order approximation for diagonal A)
        x[k]  = A_bar * x[k-1] + B_bar * u[k]
        y[k]  = C * x[k] + D * u[k]

    The recurrence x[k] = A_bar * x[k-1] + B_bar * u[k] is computed in
    parallel using jax.lax.associative_scan.  The scan operates on the
    semigroup (a, b) where:
        (a2, b2) . (a1, b1) = (a2 * a1, a2 * b1 + b2)

    This computes all prefix products/sums in O(n) work and O(log n) depth,
    enabling efficient GPU training on long sequences.

    For the Mamba variant, B and C are input-dependent (selective):
        B[k] = Linear_B(u[k])
        C[k] = Linear_C(u[k])
    This allows the model to gate what information enters and exits the
    hidden state based on the current input.
    """

    # Learnable parameters
    A_log: Array           # log of diagonal A matrix (d_inner, ssm_dim)
    D: Array               # skip connection (d_inner,)
    delta_proj: eqx.nn.Linear   # projects input to step size Delta
    B_proj: eqx.nn.Linear       # selective B: input -> B
    C_proj: eqx.nn.Linear       # selective C: input -> C
    in_proj: eqx.nn.Linear      # input projection
    out_proj: eqx.nn.Linear     # output projection
    gate_proj: eqx.nn.Linear    # gating projection (Mamba-style)

    d_inner: int
    ssm_dim: int

    def __init__(self, d_model: int, d_inner: int, ssm_dim: int, *, key):
        keys = jax.random.split(key, 7)
        self.d_inner = d_inner
        self.ssm_dim = ssm_dim

        # Initialise A as negative values (stable dynamics) in log space
        # Using the S4D-Lin initialisation: A_n = -(n+1)
        A_init = jnp.log(jnp.broadcast_to(
            jnp.arange(1, ssm_dim + 1, dtype=jnp.float64)[None, :],
            (d_inner, ssm_dim),
        ))
        self.A_log = A_init
        self.D = jnp.ones(d_inner)

        self.in_proj = eqx.nn.Linear(d_model, d_inner, key=keys[0])
        self.delta_proj = eqx.nn.Linear(d_inner, d_inner, key=keys[1])
        self.B_proj = eqx.nn.Linear(d_inner, ssm_dim, key=keys[2])
        self.C_proj = eqx.nn.Linear(d_inner, ssm_dim, key=keys[3])
        self.out_proj = eqx.nn.Linear(d_inner, d_model, key=keys[4])
        self.gate_proj = eqx.nn.Linear(d_model, d_inner, key=keys[5])

    def __call__(self, x: Array) -> Array:
        """Process a sequence through the SSM.

        Args:
            x: Input sequence, shape (seq_len, d_model)

        Returns:
            Output sequence, shape (seq_len, d_model)
        """
        seq_len = x.shape[0]

        # Compute gate (Mamba-style SiLU gating)
        gate = jax.nn.silu(jax.vmap(self.gate_proj)(x))  # (seq_len, d_inner)

        # Project input
        u = jax.vmap(self.in_proj)(x)  # (seq_len, d_inner)

        # Compute selective (input-dependent) B and C
        B = jax.vmap(self.B_proj)(u)  # (seq_len, ssm_dim)
        C = jax.vmap(self.C_proj)(u)  # (seq_len, ssm_dim)

        # Compute step size Delta (softplus to ensure positivity)
        delta = jax.nn.softplus(jax.vmap(self.delta_proj)(u))  # (seq_len, d_inner)

        # Discretise: A_bar = exp(-Delta * exp(A_log))
        A = -jnp.exp(self.A_log)  # (d_inner, ssm_dim), negative for stability
        A_bar = jnp.exp(
            delta[:, :, None] * A[None, :, :]
        )  # (seq_len, d_inner, ssm_dim)

        # B_bar = Delta * B  (ZOH first-order approximation)
        B_bar = delta[:, :, None] * B[:, None, :]  # (seq_len, d_inner, ssm_dim)

        # -----------------------------------------------------------------
        # Parallel scan to compute the SSM recurrence efficiently
        # x[k] = A_bar[k] * x[k-1] + B_bar[k] * u[k]
        #
        # We reformulate as a binary associative operator on (a, b):
        #   (a2, b2) . (a1, b1) = (a2 * a1, a2 * b1 + b2)
        # where a[k] = A_bar[k] and b[k] = B_bar[k] * u[k]
        # The prefix scan then gives all hidden states in O(n) work.
        # -----------------------------------------------------------------
        Bu = B_bar * u[:, :, None]  # (seq_len, d_inner, ssm_dim)

        def associative_fn(carry1, carry2):
            a1, b1 = carry1
            a2, b2 = carry2
            return a2 * a1, a2 * b1 + b2

        # Run parallel scan -- this is the key O(n) computation
        _, hidden_states = jax.lax.associative_scan(
            associative_fn, (A_bar, Bu), axis=0,
        )  # hidden_states: (seq_len, d_inner, ssm_dim)

        # Output: y[k] = C[k] . x[k] + D * u[k]
        # C: (seq_len, ssm_dim), hidden: (seq_len, d_inner, ssm_dim)
        y = jnp.einsum("ts,tds->td", C, hidden_states)  # (seq_len, d_inner)
        y = y + self.D[None, :] * u  # skip connection

        # Apply gating
        y = y * gate

        # Project back to model dimension
        y = jax.vmap(self.out_proj)(y)  # (seq_len, d_model)

        return y


# ============================================================================
# 3. Mamba model with residual blocks
# ============================================================================

class MambaBlock(eqx.Module):
    """A single Mamba block: SSM + residual connection + layer norm."""
    ssm: SSMLayer
    norm: eqx.nn.LayerNorm

    def __init__(self, d_model: int, ssm_dim: int, *, key):
        self.ssm = SSMLayer(d_model, d_inner=d_model, ssm_dim=ssm_dim, key=key)
        self.norm = eqx.nn.LayerNorm(d_model)

    def __call__(self, x: Array) -> Array:
        """Apply SSM with pre-norm residual connection.

        Args:
            x: shape (seq_len, d_model)
        Returns:
            shape (seq_len, d_model)
        """
        normed = jax.vmap(self.norm)(x)
        return x + self.ssm(normed)


class MambaModel(eqx.Module):
    """Multi-layer Mamba model for time series forecasting.

    Architecture:
        Input projection -> [MambaBlock x N] -> Output projection
    """
    input_proj: eqx.nn.Linear
    blocks: list
    output_norm: eqx.nn.LayerNorm
    output_proj: eqx.nn.Linear

    def __init__(
        self,
        n_features: int,
        d_model: int,
        ssm_dim: int,
        n_layers: int,
        *,
        key,
    ):
        keys = jax.random.split(key, n_layers + 3)
        self.input_proj = eqx.nn.Linear(n_features, d_model, key=keys[0])
        self.blocks = [
            MambaBlock(d_model, ssm_dim, key=keys[i + 1])
            for i in range(n_layers)
        ]
        self.output_norm = eqx.nn.LayerNorm(d_model)
        self.output_proj = eqx.nn.Linear(d_model, n_features, key=keys[-1])

    def __call__(self, x: Array) -> Array:
        """Forward pass over a sequence.

        Args:
            x: shape (seq_len, n_features)
        Returns:
            Predicted next-step values, shape (seq_len, n_features)
        """
        h = jax.vmap(self.input_proj)(x)       # (seq_len, d_model)
        for block in self.blocks:
            h = block(h)
        h = jax.vmap(self.output_norm)(h)
        return jax.vmap(self.output_proj)(h)   # (seq_len, n_features)


# ============================================================================
# 4. MLP baseline for comparison
# ============================================================================

class MLPBaseline(eqx.Module):
    """Simple MLP baseline that flattens the sequence window and predicts
    the next step.  This has O(seq_len * d) parameters per layer -- much
    less parameter-efficient than the Mamba model for long sequences.
    """
    layers: list

    def __init__(self, n_features: int, seq_len: int, hidden: int = 128, *, key):
        keys = jax.random.split(key, 4)
        self.layers = [
            eqx.nn.Linear(seq_len * n_features, hidden, key=keys[0]),
            eqx.nn.Linear(hidden, hidden, key=keys[1]),
            eqx.nn.Linear(hidden, hidden, key=keys[2]),
            eqx.nn.Linear(hidden, n_features, key=keys[3]),
        ]

    def __call__(self, x: Array) -> Array:
        """Predict next step from flattened sequence.

        Args:
            x: shape (seq_len, n_features)
        Returns:
            Predicted next values, shape (n_features,)
        """
        h = x.reshape(-1)
        for layer in self.layers[:-1]:
            h = jax.nn.silu(layer(h))
        return self.layers[-1](h)


# ============================================================================
# 5. Training utilities
# ============================================================================

def mamba_loss(model: MambaModel, x_batch: Array, y_batch: Array) -> Array:
    """MSE loss for the Mamba model (batched).

    Args:
        model: MambaModel instance
        x_batch: (batch, seq_len, n_features)
        y_batch: (batch, seq_len, n_features)
    """
    preds = jax.vmap(model)(x_batch)  # (batch, seq_len, n_features)
    return jnp.mean((preds - y_batch) ** 2)


def mlp_loss(model: MLPBaseline, x_batch: Array, y_batch: Array) -> Array:
    """MSE loss for the MLP baseline.

    The MLP predicts only the last step from the full window.

    Args:
        model: MLPBaseline instance
        x_batch: (batch, seq_len, n_features)
        y_batch: (batch, seq_len, n_features)
    """
    preds = jax.vmap(model)(x_batch)  # (batch, n_features)
    targets = y_batch[:, -1, :]       # last step only
    return jnp.mean((preds - targets) ** 2)


@eqx.filter_jit
def train_step_mamba(model, opt_state, optimizer, x_batch, y_batch):
    loss, grads = eqx.filter_value_and_grad(mamba_loss)(model, x_batch, y_batch)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


@eqx.filter_jit
def train_step_mlp(model, opt_state, optimizer, x_batch, y_batch):
    loss, grads = eqx.filter_value_and_grad(mlp_loss)(model, x_batch, y_batch)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def train_model(
    model,
    X: Array,
    Y: Array,
    cfg: SimConfig,
    *,
    loss_fn,
    step_fn,
    label: str,
) -> Tuple:
    """Generic training loop for either Mamba or MLP model."""
    optimizer = optax.adam(cfg.learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    n_samples = X.shape[0]
    key = jax.random.PRNGKey(cfg.seed + 999)
    loss_history = []

    for epoch in range(cfg.epochs):
        key, perm_key = jax.random.split(key)
        perm = jax.random.permutation(perm_key, n_samples)
        X_shuf = X[perm]
        Y_shuf = Y[perm]

        epoch_losses = []
        for start in range(0, n_samples, cfg.batch_size):
            end = min(start + cfg.batch_size, n_samples)
            xb = X_shuf[start:end]
            yb = Y_shuf[start:end]
            model, opt_state, loss = step_fn(model, opt_state, optimizer, xb, yb)
            epoch_losses.append(float(loss))

        mean_loss = float(np.mean(epoch_losses))
        loss_history.append(mean_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  [{label}] Epoch {epoch+1:03d}/{cfg.epochs}: MSE = {mean_loss:.6f}")

    return model, loss_history


# ============================================================================
# 6. Evaluation -- multi-step rollout
# ============================================================================

def multistep_rollout(
    model: MambaModel,
    seed_seq: Array,
    n_steps: int,
) -> Array:
    """Autoregressively roll out the Mamba model.

    Feeds the model's own predictions back as input for multi-step
    forecasting beyond the training horizon.

    Args:
        model: Trained MambaModel
        seed_seq: Initial input window, shape (seq_len, n_features)
        n_steps: Number of additional steps to forecast

    Returns:
        Full predicted trajectory, shape (seq_len + n_steps, n_features)
    """
    trajectory = [seed_seq]
    current = seed_seq

    for _ in range(n_steps):
        pred = model(current)             # (seq_len, n_features)
        next_val = pred[-1:]              # (1, n_features) -- last prediction
        trajectory.append(next_val)
        current = jnp.concatenate([current[1:], next_val], axis=0)

    return jnp.concatenate(trajectory, axis=0)


# ============================================================================
# 7. Main
# ============================================================================

def main():
    """Demonstrate Mamba SSM for power system time series forecasting."""
    print("=" * 70)
    print("  Mamba-Style State Space Model for Power System Forecasting")
    print("=" * 70)
    print()
    print("Key insight: jax.lax.associative_scan enables O(n) training")
    print("of the SSM recurrence, vs O(n^2) for transformer attention.")
    print("Mamba adds selective gating (input-dependent B, C matrices)")
    print("so the model can adaptively filter information along the sequence.")
    print()

    cfg = SimConfig()

    # ------------------------------------------------------------------
    # Step 1: Generate training data
    # ------------------------------------------------------------------
    print("-" * 70)
    print("Step 1: Generating training data from Case 9 simulations")
    print(f"  {cfg.num_scenarios} scenarios, {cfg.duration}s duration, "
          f"{cfg.num_points} points each")
    print("-" * 70)

    X, Y, feat_mean, feat_std = generate_dataset(cfg)
    n_features = X.shape[2]
    n_samples = X.shape[0]

    # Train/eval split
    n_train = int(0.8 * n_samples)
    X_train, X_eval = X[:n_train], X[n_train:]
    Y_train, Y_eval = Y[:n_train], Y[n_train:]
    print(f"\n  Train: {n_train} sequences, Eval: {n_samples - n_train} sequences")
    print(f"  Features per step: {n_features}")

    # ------------------------------------------------------------------
    # Step 2: Build and train Mamba model
    # ------------------------------------------------------------------
    print()
    print("-" * 70)
    print("Step 2: Training Mamba model")
    print(f"  {cfg.n_layers} layers, d_model={cfg.d_model}, "
          f"SSM state dim={cfg.ssm_state_dim}")
    print("-" * 70)

    key = jax.random.PRNGKey(cfg.seed)
    key, model_key = jax.random.split(key)

    mamba_model = MambaModel(
        n_features=n_features,
        d_model=cfg.d_model,
        ssm_dim=cfg.ssm_state_dim,
        n_layers=cfg.n_layers,
        key=model_key,
    )

    n_params = sum(
        p.size for p in jax.tree_util.tree_leaves(eqx.filter(mamba_model, eqx.is_array))
    )
    print(f"  Mamba parameters: {n_params:,}")

    mamba_model, mamba_losses = train_model(
        mamba_model, X_train, Y_train, cfg,
        loss_fn=mamba_loss, step_fn=train_step_mamba, label="Mamba",
    )

    # ------------------------------------------------------------------
    # Step 3: Build and train MLP baseline
    # ------------------------------------------------------------------
    print()
    print("-" * 70)
    print("Step 3: Training MLP baseline for comparison")
    print("-" * 70)

    key, mlp_key = jax.random.split(key)
    mlp_model = MLPBaseline(
        n_features=n_features, seq_len=cfg.seq_len, hidden=128, key=mlp_key,
    )

    n_params_mlp = sum(
        p.size for p in jax.tree_util.tree_leaves(eqx.filter(mlp_model, eqx.is_array))
    )
    print(f"  MLP parameters: {n_params_mlp:,}")

    mlp_model, mlp_losses = train_model(
        mlp_model, X_train, Y_train, cfg,
        loss_fn=mlp_loss, step_fn=train_step_mlp, label="MLP",
    )

    # ------------------------------------------------------------------
    # Step 4: Evaluate on held-out data
    # ------------------------------------------------------------------
    print()
    print("-" * 70)
    print("Step 4: Evaluation on held-out sequences")
    print("-" * 70)

    # Mamba: sequence-level MSE
    mamba_eval_preds = jax.vmap(mamba_model)(X_eval)
    mamba_eval_mse = float(jnp.mean((mamba_eval_preds - Y_eval) ** 2))

    # MLP: last-step MSE
    mlp_eval_preds = jax.vmap(mlp_model)(X_eval)
    mlp_eval_mse = float(jnp.mean((mlp_eval_preds - Y_eval[:, -1, :]) ** 2))

    print(f"\n  Mamba eval MSE (all steps): {mamba_eval_mse:.6f}")
    print(f"  MLP   eval MSE (last step): {mlp_eval_mse:.6f}")

    # ------------------------------------------------------------------
    # Step 5: Multi-step rollout
    # ------------------------------------------------------------------
    print()
    print("-" * 70)
    print("Step 5: Multi-step autoregressive rollout")
    print("-" * 70)

    rollout_steps = 50
    seed_seq = X_eval[0]  # (seq_len, n_features)
    rollout_pred = multistep_rollout(mamba_model, seed_seq, rollout_steps)

    # Ground truth: extend from eval set
    gt_input = X_eval[0]                      # (seq_len, n_features)
    gt_target = Y_eval[0]                     # (seq_len, n_features)
    gt_extended = jnp.concatenate([gt_input, gt_target[-rollout_steps:]], axis=0)

    rollout_mse = float(jnp.mean(
        (rollout_pred[:gt_extended.shape[0]] - gt_extended) ** 2
    ))
    print(f"  Rollout MSE over {rollout_steps} extra steps: {rollout_mse:.6f}")

    # Denormalise for interpretable comparison
    pred_denorm = np.array(rollout_pred[:gt_extended.shape[0]]) * np.array(feat_std) + np.array(feat_mean)
    gt_denorm = np.array(gt_extended) * np.array(feat_std) + np.array(feat_mean)

    # ------------------------------------------------------------------
    # Step 6: Summary and plots
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Mamba model:  {cfg.n_layers} layers, d_model={cfg.d_model}, "
          f"SSM dim={cfg.ssm_state_dim}")
    print(f"  Mamba params: {n_params:,}")
    print(f"  MLP params:   {n_params_mlp:,}")
    print(f"  Training sequences: {n_train}")
    print(f"  Sequence length:    {cfg.seq_len}")
    print()
    print(f"  Mamba eval MSE (all steps): {mamba_eval_mse:.6f}")
    print(f"  MLP   eval MSE (last step): {mlp_eval_mse:.6f}")
    print(f"  Rollout MSE ({rollout_steps} steps):   {rollout_mse:.6f}")
    print()
    print("  Mamba final train loss: "
          f"{mamba_losses[-1]:.6f}")
    print("  MLP   final train loss: "
          f"{mlp_losses[-1]:.6f}")
    print()
    print("  Architectural advantages of Mamba over Transformers:")
    print("    - O(n) time and memory vs O(n^2) for attention")
    print("    - Constant memory per step during inference (recurrent mode)")
    print("    - Selective gating adapts to input content")
    print("    - associative_scan enables parallel training on GPU")
    print("=" * 70)

    # Plot predicted vs actual trajectories
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        # Voltage at first bus
        t_axis = np.arange(gt_denorm.shape[0])

        axes[0].plot(t_axis, gt_denorm[:, 0], "b-", label="Ground truth V (bus 0)", linewidth=1.5)
        axes[0].plot(t_axis, pred_denorm[:, 0], "r--", label="Mamba prediction", linewidth=1.5)
        axes[0].set_ylabel("Voltage magnitude [p.u.]")
        axes[0].set_title("Mamba SSM: Multi-step rollout vs ground truth")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Omega at first generator (last features after voltages)
        n_volt_features = gt_denorm.shape[1] - 3  # 3 generators in case 9
        gen0_idx = n_volt_features
        axes[1].plot(t_axis, gt_denorm[:, gen0_idx], "b-",
                     label="Ground truth omega (gen 0)", linewidth=1.5)
        axes[1].plot(t_axis, pred_denorm[:, gen0_idx], "r--",
                     label="Mamba prediction", linewidth=1.5)
        axes[1].set_ylabel("Rotor speed [p.u.]")
        axes[1].set_xlabel("Time step")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        outpath = PROJECT_ROOT / "tutorials" / "novel" / "mamba_rollout.png"
        fig.savefig(str(outpath), dpi=150)
        plt.close(fig)
        print(f"\n  Plot saved to {outpath}")

        # Training loss comparison plot
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.semilogy(mamba_losses, label="Mamba", linewidth=2)
        ax2.semilogy(mlp_losses, label="MLP baseline", linewidth=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE Loss (log scale)")
        ax2.set_title("Training convergence: Mamba vs MLP")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        outpath2 = PROJECT_ROOT / "tutorials" / "novel" / "mamba_training_loss.png"
        fig2.savefig(str(outpath2), dpi=150)
        plt.close(fig2)
        print(f"  Loss plot saved to {outpath2}")
    except Exception as e:
        print(f"\n  Plotting skipped: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
