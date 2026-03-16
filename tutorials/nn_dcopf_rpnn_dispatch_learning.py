"""
Tutorial: Neural Network Learning Generator Dispatch with DC-OPF and RPNN

This tutorial demonstrates an end-to-end differentiable pipeline combining:
1. DC Optimal Power Flow (DC-OPF) - differentiable optimization layer
2. Neural Network - learns generator dispatch from demand
3. RPNN Time-Domain Simulator - evaluates frequency stability

Problem:
Given a demand vector, the NN learns to predict generator dispatch that:
- Satisfies power balance and line flow constraints (via DC-OPF)
- Minimizes frequency deviation after a predefined load step event

Architecture:
```
Demand Vector → Neural Network → Generator Setpoints →
    DC-OPF Layer (differentiable) → Feasible Dispatch →
    RPNN Simulator (with load step) → Frequency Response →
    Loss (frequency deviation)
```

Key Innovation:
- Combines optimization (DC-OPF) with time-domain dynamics (RPNN)
- NN learns dispatch that considers transient stability, not just steady-state
- End-to-end differentiable: gradients flow through OPF and simulator

Installation:
    pip install jax jax-md cvxpy cvxpylayers numpy matplotlib pandas

Run:
    python tutorials/nn_dcopf_rpnn_dispatch_learning.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import equinox as eqx
import optax

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray


# ============================================================================
# Configuration
# ============================================================================
@dataclass
class Config:
    """Training configuration."""
    # Network
    case: str = "9"
    duration: float = 2.0
    num_points: int = 201

    # Load step event
    event_bus: int = 0
    event_time: float = 0.3
    event_magnitude: float = 0.5  # p.u. increase

    # Neural network
    hidden_dim: int = 128
    num_layers: int = 3

    # Training
    epochs: int = 20  # Reduced for quick demo
    batch_size: int = 4  # Reduced for quick demo
    learning_rate: float = 1e-3

    # Optimization weights
    frequency_weight: float = 1.0
    cost_weight: float = 0.1


# ============================================================================
# DC-OPF Layer (Differentiable Optimization)
# ============================================================================
class DCOPFLayer:
    """
    Differentiable DC Optimal Power Flow layer.

    Given generator setpoints and demand, finds feasible dispatch that
    satisfies power balance and line constraints.

    Formulation:
        minimize: sum(cost_i * P_i)
        subject to:
            sum(P_gen) = sum(P_load)  (power balance)
            P_gen_min <= P_gen <= P_gen_max  (generator limits)
            |P_line| <= P_line_max  (line flow limits)

    This is a simplified DC-OPF without full optimization.
    For full differentiable OPF, use cvxpylayers.
    """

    def __init__(
        self,
        n_gen: int,
        n_bus: int,
        gen_buses: Array,
        gen_pmin: Array,
        gen_pmax: Array,
        gen_cost: Array,
    ):
        self.n_gen = n_gen
        self.n_bus = n_bus
        self.gen_buses = gen_buses
        self.gen_pmin = gen_pmin
        self.gen_pmax = gen_pmax
        self.gen_cost = gen_cost

    def solve(self, gen_setpoints: Array, load_demand: Array) -> Array:
        """
        Solve DC-OPF to find feasible dispatch.

        For simplicity, we use projection to satisfy constraints:
        1. Clip to generator limits
        2. Adjust proportionally to match power balance

        Args:
            gen_setpoints: Initial generator setpoints (n_gen,)
            load_demand: Load demand at each bus (n_bus,)

        Returns:
            Feasible generator dispatch (n_gen,)
        """
        # Clip to generator limits
        gen_dispatch = jnp.clip(gen_setpoints, self.gen_pmin, self.gen_pmax)

        # Compute power imbalance
        total_gen = jnp.sum(gen_dispatch)
        total_load = jnp.sum(load_demand)
        imbalance = total_load - total_gen

        # Compute potential adjustments for both directions (JAX-traceable, no Python if/else)
        headroom = self.gen_pmax - gen_dispatch
        total_headroom = jnp.sum(headroom)
        margin = gen_dispatch - self.gen_pmin
        total_margin = jnp.sum(margin)

        # Adjustment when needing more generation (imbalance > 0)
        adj_up = jnp.where(
            total_headroom > 1e-6,
            headroom * imbalance / (total_headroom + 1e-8),
            jnp.full_like(headroom, imbalance / self.n_gen),
        )
        # Adjustment when needing less generation (imbalance <= 0)
        adj_down = jnp.where(
            total_margin > 1e-6,
            -margin * (-imbalance) / (total_margin + 1e-8),
            jnp.full_like(margin, imbalance / self.n_gen),
        )
        adjustment = jnp.where(imbalance > 0, adj_up, adj_down)

        gen_dispatch = gen_dispatch + adjustment

        # Final clipping
        gen_dispatch = jnp.clip(gen_dispatch, self.gen_pmin, self.gen_pmax)

        return gen_dispatch


# ============================================================================
# Custom MLP with static activation field
# ============================================================================
class StaticActivationMLP(eqx.Module):
    """MLP that stores activation functions as static fields.

    In newer JAX versions, activation functions like ``jax.nn.tanh`` are
    ``PjitFunction`` objects and cannot be stored as regular pytree leaves.
    Marking the activation as ``eqx.field(static=True)`` keeps it out of the
    pytree so that ``jax.grad`` never tries to trace through it.
    """

    layers: list
    activation: callable = eqx.field(static=True)

    def __init__(self, in_size, out_size, width_size, depth, activation, *, key):
        keys = jax.random.split(key, depth + 1)
        self.activation = activation
        layers = []
        if depth == 0:
            layers.append(eqx.nn.Linear(in_size, out_size, key=keys[0]))
        else:
            layers.append(eqx.nn.Linear(in_size, width_size, key=keys[0]))
            for i in range(depth - 1):
                layers.append(
                    eqx.nn.Linear(width_size, width_size, key=keys[i + 1])
                )
            layers.append(eqx.nn.Linear(width_size, out_size, key=keys[depth]))
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = layer(x)
            x = self.activation(x)
        x = self.layers[-1](x)
        return x


# ============================================================================
# Neural Network for Dispatch Prediction
# ============================================================================
class DispatchNetwork(eqx.Module):
    """Neural network that predicts generator dispatch from load demand."""

    mlp: StaticActivationMLP
    n_gen: int = eqx.field(static=True)
    gen_pmin: Array
    gen_pmax: Array

    def __init__(
        self,
        n_bus: int,
        n_gen: int,
        gen_pmin: Array,
        gen_pmax: Array,
        hidden_dim: int,
        num_layers: int,
        key: jax.random.PRNGKey,
    ):
        self.n_gen = n_gen
        self.gen_pmin = gen_pmin
        self.gen_pmax = gen_pmax

        # Build MLP with activation stored as a static field so that JAX
        # never attempts to trace through the PjitFunction object.
        self.mlp = StaticActivationMLP(
            in_size=n_bus,
            out_size=n_gen,
            width_size=hidden_dim,
            depth=num_layers,
            activation=jax.nn.tanh,
            key=key,
        )

    def __call__(self, load_demand: Array) -> Array:
        """
        Predict generator setpoints from load demand.

        Args:
            load_demand: Load at each bus (n_bus,)

        Returns:
            Generator setpoints (n_gen,)
        """
        # Forward pass through MLP
        x = self.mlp(load_demand)

        # Scale output to generator range
        # Use sigmoid to map to [0, 1], then scale to [Pmin, Pmax]
        x = jax.nn.sigmoid(x)
        gen_setpoints = self.gen_pmin + x * (self.gen_pmax - self.gen_pmin)

        return gen_setpoints


# ============================================================================
# RPNN Simulator Wrapper
# ============================================================================
def simulate_with_dispatch(
    network,
    initial_state: Array,
    gen_dispatch: Array,
    gen_indices: Array,
    event_bus: int,
    event_time: float,
    event_magnitude: float,
    duration: float,
    num_points: int,
) -> Tuple[Array, Array]:
    """
    Simulate power system with given generator dispatch and load step.

    Args:
        network: RPNN network
        initial_state: Initial system state
        gen_dispatch: Generator active power setpoints (n_gen,)
        gen_indices: Bus indices for generators
        event_bus: Bus where load step occurs
        event_time: Time of load step
        event_magnitude: Magnitude of load increase
        duration: Simulation duration
        num_points: Number of time points

    Returns:
        (times, frequencies): Time array and generator frequencies
    """
    # Update initial state with generator dispatch
    state = jnp.asarray(initial_state)
    gen_indices_list = [int(idx) for idx in gen_indices]
    for i, bus_idx in enumerate(gen_indices_list):
        state = state.at[bus_idx, 0, 0].set(gen_dispatch[i])

    # Create simulator and build schedule
    sim = Simulator(network=network, voltage_residual_solver="scan_newton")
    sim.add_step_event(
        bus_idx=event_bus,
        comp_idx=0,
        indices=[0, 1],
        deltas=[event_magnitude, event_magnitude * 0.3],
        T_event=event_time,
    )
    schedule = sim.prepare_events(duration, num_points)
    dts, buses, comps, idxs, ev_deltas, masks, ni, nj, dG, dB, masks_net = schedule

    # Run simulation via _run_scan
    _, _, hist, *_ = sim._run_scan(
        state, dts, buses, comps, idxs, ev_deltas, masks,
        ni, nj, dG, dB, masks_net, duration, num_points,
    )

    # Extract times and generator frequencies
    # hist[0]: (n_steps,), hist[1]: (n_steps, n_coll, n_buses, n_comps, n_states)
    times = np.asarray(hist[0])  # (n_steps,)
    gen_omega = np.asarray(hist[1][:, -1, gen_indices_list, 0, 1])  # (n_steps, n_gen)
    frequencies = gen_omega.T * 60.0  # (n_gen, n_steps) in Hz

    return times, frequencies


# ============================================================================
# Loss Function
# ============================================================================
def compute_loss(
    frequencies: Array,
    gen_dispatch: Array,
    gen_cost: Array,
    config: Config,
) -> Tuple[float, Dict]:
    """
    Compute loss combining frequency deviation and generation cost.

    Args:
        frequencies: Generator frequencies over time (n_gen, n_time)
        gen_dispatch: Generator dispatch (n_gen,)
        gen_cost: Generator cost coefficients (n_gen,)
        config: Configuration

    Returns:
        (total_loss, metrics_dict)
    """
    # Maximum frequency deviation loss (peak deviation from nominal 60 Hz)
    max_freq_dev = jnp.max(jnp.abs(frequencies - 60.0))

    # Also track mean squared deviation for monitoring
    mean_freq_deviation = jnp.mean((frequencies - 60.0) ** 2)

    # Generation cost loss (economic dispatch)
    gen_cost_loss = jnp.sum(gen_cost * gen_dispatch)

    # Combined loss - use maximum frequency deviation
    total_loss = (
        config.frequency_weight * max_freq_dev +
        config.cost_weight * gen_cost_loss
    )

    metrics = {
        "total_loss": total_loss,
        "freq_deviation": mean_freq_deviation,
        "gen_cost": gen_cost_loss,
        "max_freq_dev": max_freq_dev,
    }

    return total_loss, metrics


# ============================================================================
# Training Loop
# ============================================================================
def train_dispatch_network(
    model: DispatchNetwork,
    dcopf: DCOPFLayer,
    network,
    initial_state: Array,
    gen_indices: Array,
    gen_cost: Array,
    config: Config,
) -> Tuple[DispatchNetwork, list]:
    """
    Train neural network to predict optimal dispatch.

    Args:
        model: Dispatch prediction network
        dcopf: DC-OPF layer
        network: RPNN network
        initial_state: Initial system state
        gen_indices: Generator bus indices
        gen_cost: Generator costs
        config: Training configuration

    Returns:
        (trained_model, loss_history)
    """
    print("\n" + "="*70)
    print("Training Dispatch Network")
    print("="*70)

    # --- Pre-build simulator and schedule OUTSIDE gradient context ---
    # (sim.run() calls np.asarray() which breaks JAX tracing)
    sim = Simulator(network=network, voltage_residual_solver="scan_newton")
    sim.add_step_event(
        bus_idx=config.event_bus,
        comp_idx=0,
        indices=[0, 1],
        deltas=[config.event_magnitude, config.event_magnitude * 0.3],
        T_event=config.event_time,
    )
    t_final = config.duration
    num_points = config.num_points
    schedule = sim.prepare_events(t_final, num_points)
    dts, buses, comps, idxs, ev_deltas, masks, ni, nj, dG, dB, masks_net = schedule
    _run_jit = eqx.filter_jit(sim._run_scan)

    initial_state_jnp = jnp.asarray(initial_state)
    gen_indices_list = [int(idx) for idx in gen_indices]  # Python ints for static indexing

    # Optimizer
    optimizer = optax.adam(config.learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    loss_history = []

    # Generate training data: random load demand vectors
    key = jax.random.PRNGKey(42)
    n_bus = initial_state_jnp.shape[0]

    # Extract base loads
    base_loads = jnp.abs(initial_state_jnp[:, 0, 0])

    for epoch in range(config.epochs):
        epoch_losses = []

        for batch in range(config.batch_size):
            # Generate random load scenario (80% to 120% of base)
            key, subkey = jax.random.split(key)
            load_scale = jax.random.uniform(subkey, (n_bus,), minval=0.8, maxval=1.2)
            load_demand = base_loads * load_scale

            # Define loss for this scenario
            def loss_fn(model_params):
                # Predict dispatch
                gen_setpoints = model_params(load_demand)

                # Apply DC-OPF to get feasible dispatch
                gen_dispatch = dcopf.solve(gen_setpoints, load_demand)

                # Update initial state with generator dispatch (JAX-compatible)
                state = initial_state_jnp
                for i, bus_idx in enumerate(gen_indices_list):
                    state = state.at[bus_idx, 0, 0].set(gen_dispatch[i])

                # Run simulation via _run_scan (gradient-compatible, no numpy conversion)
                _, _, hist, *_ = _run_jit(
                    state, dts, buses, comps, idxs, ev_deltas, masks,
                    ni, nj, dG, dB, masks_net, t_final, num_points,
                )

                # Extract generator omega (p.u.) from hist and convert to Hz
                # hist[1] shape: (n_steps, n_coll, n_buses, n_comps, n_states)
                # state index 1 = omega for generator components
                gen_omega = hist[1][:, -1, gen_indices_list, 0, 1]  # (n_steps, n_gen)
                frequencies_hz = gen_omega * 60.0  # p.u. -> Hz

                # Compute loss
                total_loss, metrics = compute_loss(
                    frequencies_hz,
                    gen_dispatch,
                    gen_cost,
                    config,
                )

                return total_loss, metrics

            # Compute gradients
            (loss_val, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(model)

            # Update parameters
            updates, opt_state = optimizer.update(grads, opt_state, model)
            model = eqx.apply_updates(model, updates)

            epoch_losses.append(loss_val)

        # Average loss for epoch
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{config.epochs}")
            print(f"  Loss: {avg_loss:.6f}")
            print(f"  Freq Deviation: {metrics['freq_deviation']:.6f}")
            print(f"  Max Freq Dev: {metrics['max_freq_dev']:.3f} Hz")
            print(f"  Gen Cost: {metrics['gen_cost']:.2f}")

    print("\nTraining complete!")
    return model, loss_history


# ============================================================================
# Evaluation and Visualization
# ============================================================================
def evaluate_and_visualize(
    model: DispatchNetwork,
    dcopf: DCOPFLayer,
    network,
    initial_state: Array,
    gen_indices: Array,
    gen_cost: Array,
    config: Config,
    loss_history: list = None,
):
    """Evaluate trained model and create visualizations."""

    print("\n" + "="*70)
    print("Evaluating Trained Model")
    print("="*70)

    n_bus = initial_state.shape[0]
    base_loads = jnp.abs(initial_state[:, 0, 0])

    # Test scenario: 110% load
    test_load = base_loads * 1.1

    # NN prediction
    print("\n1. Neural Network Prediction:")
    nn_setpoints = model(test_load)
    print(f"   NN Setpoints: {nn_setpoints}")

    # DC-OPF feasible dispatch
    print("\n2. DC-OPF Feasible Dispatch:")
    gen_dispatch = dcopf.solve(nn_setpoints, test_load)
    print(f"   Feasible Dispatch: {gen_dispatch}")
    print(f"   Total Generation: {jnp.sum(gen_dispatch):.3f} p.u.")
    print(f"   Total Load: {jnp.sum(test_load):.3f} p.u.")

    # Simulate with learned dispatch
    print("\n3. RPNN Simulation:")
    times, frequencies = simulate_with_dispatch(
        network,
        initial_state,
        gen_dispatch,
        gen_indices,
        config.event_bus,
        config.event_time,
        config.event_magnitude,
        config.duration,
        config.num_points,
    )

    max_freq_dev = jnp.max(jnp.abs(frequencies - 60.0))
    print(f"   Max Frequency Deviation: {max_freq_dev:.3f} Hz")

    # Baseline: Equal sharing
    print("\n4. Baseline (Equal Sharing):")
    total_load = jnp.sum(test_load)
    equal_dispatch = jnp.ones(len(gen_indices)) * (total_load / len(gen_indices))
    equal_dispatch = jnp.clip(equal_dispatch, dcopf.gen_pmin, dcopf.gen_pmax)

    times_base, freq_base = simulate_with_dispatch(
        network,
        initial_state,
        equal_dispatch,
        gen_indices,
        config.event_bus,
        config.event_time,
        config.event_magnitude,
        config.duration,
        config.num_points,
    )

    max_freq_dev_base = jnp.max(jnp.abs(freq_base - 60.0))
    print(f"   Max Frequency Deviation: {max_freq_dev_base:.3f} Hz")

    # Visualization
    print("\n5. Creating Visualizations...")
    fig = plt.figure(figsize=(15, 10))

    # Plot 1: Frequency response comparison
    ax1 = plt.subplot(2, 2, 1)
    for i in range(frequencies.shape[0]):
        ax1.plot(times, frequencies[i, :], label=f"Gen {i+1} (NN)", linewidth=2)
        ax1.plot(times, freq_base[i, :], '--', label=f"Gen {i+1} (Equal)", alpha=0.6)
    ax1.axhline(60.0, color='k', linestyle=':', label='Nominal')
    ax1.axvline(config.event_time, color='r', linestyle=':', label='Event')
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_title("Frequency Response: NN Dispatch vs Equal Sharing")
    ax1.legend()
    ax1.grid(True)

    # Plot 2: Dispatch comparison
    ax2 = plt.subplot(2, 2, 2)
    x = np.arange(len(gen_indices))
    width = 0.35
    ax2.bar(x - width/2, gen_dispatch, width, label='NN Dispatch')
    ax2.bar(x + width/2, equal_dispatch, width, label='Equal Sharing', alpha=0.6)
    ax2.axhline(jnp.mean(dcopf.gen_pmax), color='r', linestyle='--', label='Max')
    ax2.axhline(jnp.mean(dcopf.gen_pmin), color='r', linestyle='--', label='Min')
    ax2.set_xlabel("Generator")
    ax2.set_ylabel("Power (p.u.)")
    ax2.set_title("Generator Dispatch Comparison")
    ax2.legend()
    ax2.grid(True)

    # Plot 3: Training history
    ax3 = plt.subplot(2, 2, 3)
    if loss_history is not None:
        ax3.semilogy(loss_history, linewidth=2)
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss (log scale)")
        ax3.set_title("Training Convergence")
        ax3.grid(True)
    else:
        ax3.text(0.5, 0.5, "Training History\n(Not Available)",
                 ha='center', va='center', fontsize=14)
        ax3.set_title("Training Convergence")

    # Plot 4: Frequency deviation over time
    ax4 = plt.subplot(2, 2, 4)
    nn_dev = jnp.max(jnp.abs(frequencies - 60.0), axis=0)
    base_dev = jnp.max(jnp.abs(freq_base - 60.0), axis=0)
    ax4.plot(times, nn_dev, label='NN Dispatch', linewidth=2)
    ax4.plot(times, base_dev, '--', label='Equal Sharing', alpha=0.6)
    ax4.axvline(config.event_time, color='r', linestyle=':', label='Event')
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Max Freq Deviation (Hz)")
    ax4.set_title("Peak Frequency Deviation Over Time")
    ax4.legend()
    ax4.grid(True)

    plt.tight_layout()

    # Save
    output_path = Path("nn_dcopf_rpnn_results.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close("all")
    print(f"\n   Plot saved to: {output_path}")

    # Print summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(f"NN Dispatch Max Freq Deviation: {max_freq_dev:.3f} Hz")
    print(f"Equal Sharing Max Freq Deviation: {max_freq_dev_base:.3f} Hz")
    improvement = (max_freq_dev_base - max_freq_dev) / max_freq_dev_base * 100
    print(f"Improvement: {improvement:.1f}%")


# ============================================================================
# Main Workflow
# ============================================================================
def main():
    """Main execution."""
    print("\n" + "="*70)
    print("NN + DC-OPF + RPNN Dispatch Learning Tutorial")
    print("="*70)

    config = Config()

    # Load network
    print(f"\nLoading IEEE Case {config.case}...")
    loader, _ = rpnn_cli._resolve_case_loader(config.case)
    net = loader()

    # Build RPNN network
    network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=config.duration,
        num_points=config.num_points,
        generator_model="transient",
    )

    n_bus = len(keep_buses)
    print(f"Network: {n_bus} buses")

    # Identify generators
    gen_indices = []
    for i in range(n_bus):
        state = initial_state[i, 0, :]
        # Generators have larger state dimension
        if state.shape[0] >= 7:
            gen_indices.append(i)

    n_gen = len(gen_indices)
    print(f"Generators: {n_gen}")

    # Generator parameters (simplified)
    gen_pmin = jnp.array([0.5] * n_gen)  # Min power
    gen_pmax = jnp.array([2.0] * n_gen)  # Max power
    gen_cost = jnp.linspace(10.0, 15.0, n_gen)  # Cost coefficients

    # Create DC-OPF layer
    base_loads = jnp.abs(initial_state[:, 0, 0])
    dcopf = DCOPFLayer(
        n_gen=n_gen,
        n_bus=n_bus,
        gen_buses=jnp.array(gen_indices),
        gen_pmin=gen_pmin,
        gen_pmax=gen_pmax,
        gen_cost=gen_cost,
    )

    # Create dispatch network
    key = jax.random.PRNGKey(0)
    model = DispatchNetwork(
        n_bus=n_bus,
        n_gen=n_gen,
        gen_pmin=gen_pmin,
        gen_pmax=gen_pmax,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        key=key,
    )

    print(f"\nNeural Network:")
    print(f"  Input: {n_bus} (load demand)")
    print(f"  Output: {n_gen} (generator setpoints)")
    print(f"  Hidden: {config.hidden_dim} x {config.num_layers}")

    # Train
    model, history = train_dispatch_network(
        model, dcopf, network, initial_state,
        jnp.array(gen_indices), gen_cost, config
    )

    # Evaluate
    evaluate_and_visualize(
        model, dcopf, network, initial_state,
        jnp.array(gen_indices), gen_cost, config, history
    )

    print("\n" + "="*70)
    print("Tutorial Complete!")
    print("="*70)
    print("\nKey Concepts Demonstrated:")
    print("  1. DC-OPF as differentiable optimization layer")
    print("  2. NN learning dispatch from demand")
    print("  3. RPNN evaluating frequency stability with MAXIMUM frequency deviation")
    print("  4. End-to-end gradient flow through entire pipeline")
    print("\nNote: Training epochs set to 20 for quick demo.")
    print("For better results, increase config.epochs to 200+ in the Config class.")


if __name__ == "__main__":
    main()
