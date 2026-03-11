"""Novel Tutorial: Kolmogorov-Arnold Networks for Interpretable Component Modelling

Kolmogorov-Arnold Networks (KANs) replace fixed activation functions on nodes
(as in MLPs) with *learnable* activation functions on edges.  Each edge carries
a univariate B-spline whose control points are optimised during training, so the
network can discover the exact nonlinear transformations that relate its inputs
to its outputs.  The theoretical grounding comes from the Kolmogorov-Arnold
representation theorem, and the practical deep-learning formulation was
introduced by Liu et al. (2024, "KAN: Kolmogorov-Arnold Networks",
arXiv:2404.19756).

Why KANs matter for power systems
----------------------------------
Component dynamics are governed by well-structured ODEs (swing equations,
flux-decay models, exciter dynamics).  A standard MLP surrogate can approximate
these dynamics but acts as a black box.  A KAN, by contrast, learns *symbolic*
univariate functions on each edge.  After training we can inspect the learned
B-splines and potentially recover the analytical form of the governing
equations -- a powerful interpretability advantage.

This tutorial demonstrates the full workflow:

1. Build a KANLayer in Equinox with learnable B-spline activations.
2. Assemble a small KAN model (2-3 layers).
3. Run the Case 9 simulator and extract one generator's state trajectory.
4. Compute dy/dt via finite differences to form training pairs (y, dy/dt).
5. Train the KAN to predict dy/dt from y (learn the component ODE RHS).
6. Train a comparable MLP surrogate on the same data and compare accuracy
   and parameter counts.
7. Plot the learned B-spline activation functions to illustrate the
   interpretability advantage.

Run from the repository root::

    python tutorials/novel/kan_component_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass
from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray


# ============================================================================
# 1. B-Spline Basis Utilities
# ============================================================================

def _bspline_basis(x: Array, grid: Array, degree: int = 3) -> Array:
    """Evaluate B-spline basis functions of the given degree on *grid*.

    Uses the Cox-de Boor recursion.  Returns shape ``(len(x), n_basis)``
    where ``n_basis = len(grid) - degree - 1``.
    """
    n_knots = grid.shape[0]
    n_basis = n_knots - degree - 1

    # Degree 0: indicator functions on each knot span
    bases = jnp.where(
        (x[:, None] >= grid[None, :-1]) & (x[:, None] < grid[None, 1:]),
        1.0,
        0.0,
    )  # (N, n_knots - 1)

    for d in range(1, degree + 1):
        left_num = x[:, None] - grid[None, : -(d + 1)]
        left_den = grid[d:-1] - grid[:-(d + 1)]
        left_den = jnp.where(jnp.abs(left_den) < 1e-12, 1.0, left_den)
        left = left_num / left_den[None, :] * bases[:, :-1]

        right_num = grid[None, d + 1 :] - x[:, None]
        right_den = grid[d + 1 :] - grid[1 : -(d)]
        right_den = jnp.where(jnp.abs(right_den) < 1e-12, 1.0, right_den)
        right = right_num / right_den[None, :] * bases[:, 1:]

        bases = left + right  # (N, n_knots - d - 1)

    return bases[:, :n_basis]


# ============================================================================
# 2. KAN Layer and Model (Equinox modules)
# ============================================================================

class KANLayer(eqx.Module):
    """Single Kolmogorov-Arnold layer with learnable B-spline edges.

    Each (input, output) pair has its own set of B-spline control points,
    so the layer learns ``out_dim`` univariate functions per input dimension.
    A residual linear path (SiLU-weighted) is added following the original
    KAN paper.
    """

    control_points: Array  # (in_dim, out_dim, n_basis)
    residual_weight: Array  # (in_dim, out_dim)
    grid: Array  # (n_knots,) -- shared knot vector
    in_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    degree: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_control: int = 8,
        degree: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        *,
        key: Array,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degree = degree

        n_knots = n_control + degree + 1
        self.grid = jnp.linspace(grid_range[0], grid_range[1], n_knots)

        k1, k2 = jax.random.split(key)
        # Small random initialisation so splines start near zero
        self.control_points = (
            jax.random.normal(k1, (in_dim, out_dim, n_control))
            * (0.1 / jnp.sqrt(float(in_dim)))
        )
        self.residual_weight = (
            jax.random.normal(k2, (in_dim, out_dim))
            * (1.0 / jnp.sqrt(float(in_dim)))
        )

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(in_dim,)`` (unbatched) or
               ``(batch, in_dim)`` (batched).

        Returns:
            Output tensor of shape ``(out_dim,)`` or ``(batch, out_dim)``.
        """
        # Support both unbatched (in_dim,) and batched (batch, in_dim) inputs
        squeeze = False
        if x.ndim == 1:
            x = x[None, :]  # (1, in_dim)
            squeeze = True

        batch = x.shape[0]

        # Evaluate B-spline bases for every input dimension
        # x_flat: (batch * in_dim,)
        x_flat = x.reshape(-1)
        bases = _bspline_basis(x_flat, self.grid, self.degree)  # (batch*in_dim, n_basis)
        bases = bases.reshape(batch, self.in_dim, -1)  # (batch, in_dim, n_basis)

        # Spline contribution: sum over basis for each (in, out) pair
        # control_points: (in_dim, out_dim, n_basis)
        spline_out = jnp.einsum("bin,ion->bo", bases, self.control_points)

        # Residual linear path with SiLU gating
        residual = jnp.einsum("bi,io->bo", jax.nn.silu(x), self.residual_weight)

        out = spline_out + residual
        if squeeze:
            out = out.squeeze(0)
        return out


class KANModel(eqx.Module):
    """Small Kolmogorov-Arnold Network with 2-3 layers."""

    layers: list

    def __init__(
        self,
        layer_dims: Tuple[int, ...],
        n_control: int = 8,
        degree: int = 3,
        *,
        key: Array,
    ):
        keys = jax.random.split(key, len(layer_dims) - 1)
        self.layers = [
            KANLayer(layer_dims[i], layer_dims[i + 1], n_control, degree, key=keys[i])
            for i in range(len(layer_dims) - 1)
        ]

    def __call__(self, x: Array) -> Array:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # Apply LayerNorm-like scaling between hidden layers (not after last)
            if i < len(self.layers) - 1:
                x = jax.nn.tanh(x)
        return x


# ============================================================================
# 3. MLP Baseline for Comparison
# ============================================================================

class MLPModel(eqx.Module):
    """Standard MLP with the same I/O dimensions for a fair comparison."""

    layers: list

    def __init__(
        self,
        layer_dims: Tuple[int, ...],
        *,
        key: Array,
    ):
        keys = jax.random.split(key, len(layer_dims) - 1)
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(eqx.nn.Linear(layer_dims[i], layer_dims[i + 1], key=keys[i]))
        self.layers = layers

    def __call__(self, x: Array) -> Array:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = jax.nn.tanh(x)
        return x


# ============================================================================
# 4. Data Generation from the Simulator
# ============================================================================

@dataclass
class DataConfig:
    """Simulation and training hyper-parameters."""

    duration: float = 2.0
    num_points: int = 801
    seed: int = 7
    learning_rate: float = 3e-4
    epochs: int = 400
    n_control: int = 10
    degree: int = 3


def _build_case9(cfg: DataConfig) -> Tuple[Simulator, Array, dict]:
    """Construct the IEEE Case 9 simulator and locate generators."""
    case_loader, _ = rpnn_cli._resolve_case_loader("9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net,
        seed=cfg.seed,
        duration=cfg.duration,
        num_points=cfg.num_points,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(bus) for bus in net.gen.bus.to_numpy()]
    load_buses = [int(bus) for bus in net.load.bus.to_numpy()]

    generator_indices = tuple(keep_map[bus] for bus in gen_buses)
    load_indices = tuple(keep_map[bus] for bus in load_buses)

    simulator = Simulator(network=network, verbose=False)
    initial_state = jnp.asarray(initial_state)

    payload = {
        "initial_state": initial_state,
        "generator_indices": generator_indices,
        "load_indices": load_indices,
    }
    return simulator, initial_state, payload


def _apply_load_disturbance(
    simulator: Simulator,
    base_state: Array,
    load_indices: Tuple[int, ...],
    scale: float = 1.25,
    t_event: float = 0.1,
) -> None:
    """Register a load-step event on every load bus."""
    simulator.event_times.clear()
    simulator.event_occurred.clear()
    simulator.events_components.clear()
    simulator.network_event_times.clear()
    simulator.network_event_occurred.clear()
    simulator.events_network.clear()
    simulator.guard_events.clear()

    for load_idx in load_indices:
        base_p = float(base_state[load_idx, 0, 0])
        base_q = float(base_state[load_idx, 0, 1])
        delta_p = base_p * (scale - 1.0)
        delta_q = base_q * (scale - 1.0)
        simulator.add_step_event(
            load_idx,
            indices=(0, 1),
            deltas=(delta_p, delta_q),
            T_event=t_event,
            comp_idx=0,
        )


def _locate_generator(
    simulator: Simulator, generator_indices: Tuple[int, ...],
) -> Tuple[int, int, int]:
    """Return (bus_idx, comp_idx, n_states) of the first synchronous generator."""
    for bus_idx in generator_indices:
        for comp_idx, comp in enumerate(simulator.components[bus_idx]):
            n_st = getattr(comp, "n_states", 0)
            if n_st >= 5:
                return bus_idx, comp_idx, n_st
    raise RuntimeError("No synchronous generator found in Case 9.")


def _generate_training_data(
    cfg: DataConfig,
) -> Tuple[Array, Array, int]:
    """Run the simulator and return (y, dy/dt) pairs from one generator.

    Returns:
        states: shape ``(T, state_dim)`` -- generator state trajectory
        derivs: shape ``(T, state_dim)`` -- finite-difference dy/dt
        state_dim: number of dynamic states
    """
    simulator, base_state, payload = _build_case9(cfg)
    bus_idx, comp_idx, n_states = _locate_generator(
        simulator, payload["generator_indices"]
    )

    print(f"  Target generator at bus {bus_idx}, component {comp_idx}, "
          f"n_states={n_states}")

    # Apply a load disturbance to excite the dynamics
    _apply_load_disturbance(
        simulator,
        base_state,
        payload["load_indices"],
        scale=1.25,
        t_event=0.1,
    )
    simulator.run(base_state, cfg.duration, cfg.num_points)

    # Extract the history
    times = np.array([entry[0] for entry in simulator.history], dtype=np.float64)
    states_all = np.array([entry[1] for entry in simulator.history])

    # Pull out the generator of interest: shape (T, n_states)
    gen_states = states_all[:, bus_idx, comp_idx, :n_states]
    gen_states = jnp.asarray(gen_states, dtype=jnp.float64)
    times = jnp.asarray(times, dtype=jnp.float64)

    # Compute dy/dt via central finite differences (interior), forward/backward
    # at the boundaries.
    dt = times[1:] - times[:-1]
    derivs = jnp.zeros_like(gen_states)
    # Central differences for interior points
    derivs = derivs.at[1:-1].set(
        (gen_states[2:] - gen_states[:-2])
        / (times[2:] - times[:-2])[:, None]
    )
    # Forward difference at t=0
    derivs = derivs.at[0].set((gen_states[1] - gen_states[0]) / dt[0])
    # Backward difference at t=T
    derivs = derivs.at[-1].set((gen_states[-1] - gen_states[-2]) / dt[-1])

    print(f"  Collected {gen_states.shape[0]} time-steps, state_dim={n_states}")
    return gen_states, derivs, n_states


# ============================================================================
# 5. Training Utilities
# ============================================================================

def _count_params(model: eqx.Module) -> int:
    """Count total trainable parameters in an Equinox model."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    return sum(leaf.size for leaf in leaves)


def _train_model(
    model: eqx.Module,
    states: Array,
    derivs: Array,
    cfg: DataConfig,
    label: str,
) -> Tuple[eqx.Module, list]:
    """Train *model* to predict derivs from states. Returns trained model and losses."""

    optimizer = optax.adam(cfg.learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def step(model, opt_state):
        def loss_fn(m):
            # Each model expects a single sample of shape (state_dim,) and
            # returns (state_dim,).  We vmap over the batch dimension.
            pred = jax.vmap(m)(states)
            return jnp.mean((pred - derivs) ** 2)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, new_opt = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        new_model = eqx.apply_updates(model, updates)
        return new_model, new_opt, loss

    losses = []
    for epoch in range(1, cfg.epochs + 1):
        model, opt_state, loss_val = step(model, opt_state)
        losses.append(float(loss_val))
        if epoch % 50 == 0 or epoch == 1:
            print(f"  [{label}] Epoch {epoch:4d} | MSE = {float(loss_val):.6e}")
    return model, losses


# ============================================================================
# 6. Visualisation
# ============================================================================

def _plot_predictions(
    states: Array,
    derivs: Array,
    kan_pred: Array,
    mlp_pred: Array,
) -> None:
    """Compare predicted dy/dt from both models against ground truth."""

    state_dim = derivs.shape[1]
    n_cols = min(state_dim, 4)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 3.5))
    if n_cols == 1:
        axes = [axes]
    state_names = ["delta", "omega", "E_q'", "E_d'", "P_m"]

    for i in range(n_cols):
        ax = axes[i]
        name = state_names[i] if i < len(state_names) else f"x_{i}"
        t_idx = np.arange(derivs.shape[0])
        ax.plot(t_idx, np.array(derivs[:, i]), "k-", lw=1.0, label="True dy/dt")
        ax.plot(t_idx, np.array(kan_pred[:, i]), "r--", lw=0.9, label="KAN")
        ax.plot(t_idx, np.array(mlp_pred[:, i]), "b:", lw=0.9, label="MLP")
        ax.set_title(f"d({name})/dt")
        ax.set_xlabel("Sample index")
        if i == 0:
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("KAN vs MLP: Learned Component ODE Right-Hand Side", fontsize=11)
    fig.tight_layout()
    plt.savefig("kan_vs_mlp_predictions.png", dpi=150)
    print("  Saved prediction comparison to kan_vs_mlp_predictions.png")
    plt.close()


def _plot_learned_splines(kan_model: KANModel, states: Array) -> None:
    """Plot the learned B-spline activations of the first KAN layer.

    This is the key interpretability feature: each subplot shows the
    univariate function that the KAN learned on one edge.
    """
    first_layer: KANLayer = kan_model.layers[0]
    in_dim = first_layer.in_dim
    out_dim = first_layer.out_dim

    # Determine a reasonable input range from the training data
    x_min = float(jnp.min(states)) - 0.5
    x_max = float(jnp.max(states)) + 0.5
    x_eval = jnp.linspace(x_min, x_max, 200)

    # Evaluate B-spline basis on this range
    bases = _bspline_basis(x_eval, first_layer.grid, first_layer.degree)  # (200, n_basis)

    n_show_in = min(in_dim, 4)
    n_show_out = min(out_dim, 4)
    fig, axes = plt.subplots(
        n_show_in, n_show_out, figsize=(3 * n_show_out, 2.5 * n_show_in)
    )
    if n_show_in == 1 and n_show_out == 1:
        axes = np.array([[axes]])
    elif n_show_in == 1:
        axes = axes[None, :]
    elif n_show_out == 1:
        axes = axes[:, None]

    state_names = ["delta", "omega", "E_q'", "E_d'", "P_m"]
    x_np = np.array(x_eval)

    for i in range(n_show_in):
        for j in range(n_show_out):
            ax = axes[i, j]
            # Spline activation for edge (i, j): sum_k cp[i,j,k] * B_k(x)
            cp = first_layer.control_points[i, j, :]  # (n_basis,)
            activation = np.array(bases @ cp)
            # Also add residual: w * silu(x)
            residual_w = float(first_layer.residual_weight[i, j])
            residual = residual_w * np.array(jax.nn.silu(x_eval))
            total = activation + residual

            ax.plot(x_np, total, "r-", lw=1.2, label="Total")
            ax.plot(x_np, activation, "b--", lw=0.8, alpha=0.6, label="Spline")
            ax.set_title(
                f"{state_names[i] if i < len(state_names) else f'x{i}'}"
                f" -> out{j}",
                fontsize=8,
            )
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=6)

    fig.suptitle(
        "Learned B-Spline Activations (First KAN Layer)\n"
        "Interpretability: each curve is a discovered univariate transformation",
        fontsize=10,
    )
    fig.tight_layout()
    plt.savefig("kan_learned_splines.png", dpi=150)
    print("  Saved learned spline visualisation to kan_learned_splines.png")
    plt.close()


# ============================================================================
# 7. Main
# ============================================================================

def main() -> None:
    """Run the full KAN component modelling tutorial."""

    print("=" * 70)
    print("Kolmogorov-Arnold Networks for Interpretable Component Modelling")
    print("=" * 70)
    print()
    print("Reference: Liu et al. 2024, 'KAN: Kolmogorov-Arnold Networks'")
    print("Key idea : learnable B-spline activations on EDGES (not nodes)")
    print()

    cfg = DataConfig()

    # ------------------------------------------------------------------
    # Step 1: Generate training data from the simulator
    # ------------------------------------------------------------------
    print("Step 1: Generating training data from Case 9 simulator")
    states, derivs, state_dim = _generate_training_data(cfg)
    print(f"  Training data: states {states.shape}, derivs {derivs.shape}")

    # Normalise for better training
    s_mean, s_std = jnp.mean(states, axis=0), jnp.std(states, axis=0) + 1e-8
    d_mean, d_std = jnp.mean(derivs, axis=0), jnp.std(derivs, axis=0) + 1e-8
    states_norm = (states - s_mean) / s_std
    derivs_norm = (derivs - d_mean) / d_std

    # ------------------------------------------------------------------
    # Step 2: Build and train the KAN model
    # ------------------------------------------------------------------
    print("\nStep 2: Building KAN model")
    key = jax.random.PRNGKey(cfg.seed)
    k1, k2 = jax.random.split(key)

    hidden = max(state_dim * 2, 12)
    kan = KANModel(
        layer_dims=(state_dim, hidden, hidden, state_dim),
        n_control=cfg.n_control,
        degree=cfg.degree,
        key=k1,
    )
    n_kan = _count_params(kan)
    print(f"  KAN architecture: {state_dim} -> {hidden} -> {hidden} -> {state_dim}")
    print(f"  KAN parameters : {n_kan}")

    print("\n  Training KAN...")
    kan, kan_losses = _train_model(kan, states_norm, derivs_norm, cfg, "KAN")

    # ------------------------------------------------------------------
    # Step 3: Build and train the MLP baseline
    # ------------------------------------------------------------------
    print("\nStep 3: Building MLP baseline")
    mlp = MLPModel(
        layer_dims=(state_dim, hidden, hidden, state_dim),
        key=k2,
    )
    n_mlp = _count_params(mlp)
    print(f"  MLP architecture: {state_dim} -> {hidden} -> {hidden} -> {state_dim}")
    print(f"  MLP parameters : {n_mlp}")

    print("\n  Training MLP...")
    mlp, mlp_losses = _train_model(mlp, states_norm, derivs_norm, cfg, "MLP")

    # ------------------------------------------------------------------
    # Step 4: Evaluate both models
    # ------------------------------------------------------------------
    print("\nStep 4: Comparing KAN vs MLP")

    kan_pred_norm = jax.vmap(kan)(states_norm)
    mlp_pred_norm = jax.vmap(mlp)(states_norm)

    # Un-normalise predictions
    kan_pred = kan_pred_norm * d_std + d_mean
    mlp_pred = mlp_pred_norm * d_std + d_mean

    kan_mse = float(jnp.mean((kan_pred - derivs) ** 2))
    mlp_mse = float(jnp.mean((mlp_pred - derivs) ** 2))

    print(f"\n  Results:")
    print(f"  {'Metric':<25s} {'KAN':>12s} {'MLP':>12s}")
    print(f"  {'-'*49}")
    print(f"  {'Parameters':<25s} {n_kan:>12d} {n_mlp:>12d}")
    print(f"  {'Final MSE (dy/dt)':<25s} {kan_mse:>12.6e} {mlp_mse:>12.6e}")
    print(f"  {'Final train loss':<25s} {kan_losses[-1]:>12.6e} {mlp_losses[-1]:>12.6e}")

    # ------------------------------------------------------------------
    # Step 5: Visualise predictions and learned splines
    # ------------------------------------------------------------------
    print("\nStep 5: Generating visualisations")
    _plot_predictions(states, derivs, kan_pred, mlp_pred)
    _plot_learned_splines(kan, states_norm)

    # ------------------------------------------------------------------
    # Step 6: Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("KANs offer a fundamentally different trade-off from MLPs:")
    print("  - Each edge learns a univariate B-spline activation function.")
    print("  - After training, you can INSPECT the splines to understand")
    print("    what nonlinear transformations the model discovered.")
    print("  - For power system components whose dynamics are governed by")
    print("    known ODE structures (swing equation, flux decay, etc.),")
    print("    the learned splines can reveal the analytical form.")
    print()
    print("Practical implications:")
    print("  1. Use KAN surrogates during fast simulation/optimisation.")
    print("  2. Extract discovered functions for model validation.")
    print("  3. Identify unknown or poorly modelled dynamics.")
    print("  4. Build trust in ML surrogates via interpretability.")
    print()
    print("See kan_learned_splines.png for the discovered activation shapes.")


if __name__ == "__main__":
    main()
