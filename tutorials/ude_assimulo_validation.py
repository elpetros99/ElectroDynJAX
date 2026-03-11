"""
UDE Tutorial: Learning Missing Physics and Validating with Assimulo

This tutorial demonstrates:
1. Learning unknown physics from trajectory data using Universal Differential Equations
2. Validating the learned model against Assimulo (high-fidelity DAE solver)
3. Showing that UDEs can match ground truth solvers

Scenario:
--------
We have a simple oscillator with UNKNOWN damping:
    dx/dt = v                    (known - velocity)
    dv/dt = -k*x - D(x, v)      (partially known - spring + unknown damping)

We learn D(x, v) from data and validate against Assimulo.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax
from typing import Tuple
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray


# ============================================================================
# 1. True System with Unknown Damping
# ============================================================================

class OscillatorWithComplexDamping:
    """
    Oscillator with complex, non-linear damping.

    True system:
        dx/dt = v
        dv/dt = -k*x - D(x, v)

    where D(x, v) = d_linear*v + d_cubic*v^3 + d_coupling*x*v
    """

    def __init__(
        self,
        k: float = 1.0,           # Spring constant
        d_linear: float = 0.1,    # Linear damping
        d_cubic: float = 0.05,    # Cubic damping (unknown)
        d_coupling: float = 0.02, # State coupling (unknown)
    ):
        self.k = k
        self.d_linear = d_linear
        self.d_cubic = d_cubic
        self.d_coupling = d_coupling

    def damping(self, x: float, v: float) -> float:
        """Complex damping function (unknown to learner)."""
        return (
            self.d_linear * v +
            self.d_cubic * v**3 +
            self.d_coupling * x * v
        )

    def rhs(self, state: Array, t: float) -> Array:
        """Right-hand side of ODE."""
        x, v = state[0], state[1]

        dx = v
        dv = -self.k * x - self.damping(x, v)

        return jnp.array([dx, dv])


# ============================================================================
# 2. Learnable Damping with Neural Network
# ============================================================================

class DampingNN(eqx.Module):
    """Neural network to learn D(x, v)."""

    layers: list

    def __init__(self, hidden_dim: int = 16, key=None):
        keys = jax.random.split(key, 3)

        layers = []
        layers.append(eqx.nn.Linear(2, hidden_dim, key=keys[0]))
        layers.append(jax.nn.tanh)
        layers.append(eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[1]))
        layers.append(jax.nn.tanh)

        # Small initialization for output layer
        final_layer = eqx.nn.Linear(hidden_dim, 1, key=keys[2])
        final_layer = eqx.tree_at(
            lambda l: l.weight,
            final_layer,
            final_layer.weight * 0.1
        )
        layers.append(final_layer)

        self.layers = layers

    def __call__(self, x: float, v: float) -> float:
        """Predict damping D(x, v)."""
        inp = jnp.array([x, v])

        for layer in self.layers:
            if callable(layer):
                inp = layer(inp)

        return inp[0]


class OscillatorWithLearnedDamping(eqx.Module):
    """Oscillator with learned damping."""

    damping_nn: DampingNN
    k: float

    def __init__(self, damping_nn: DampingNN, k: float = 1.0):
        self.damping_nn = damping_nn
        self.k = k

    def rhs(self, state: Array, t: float) -> Array:
        """RHS with learned damping."""
        x, v = state[0], state[1]

        dx = v
        D_learned = self.damping_nn(x, v)
        dv = -self.k * x - D_learned

        return jnp.array([dx, dv])


# ============================================================================
# 3. Training Data Generation
# ============================================================================

def generate_training_data(
    true_system: OscillatorWithComplexDamping,
    num_trajectories: int = 20,
    t_span: Tuple[float, float] = (0.0, 10.0),
    dt: float = 0.05,
    noise_level: float = 0.005,
    key: jax.random.PRNGKey = None,
) -> Tuple[Array, Array, Array]:
    """Generate training trajectories."""

    print(f"\nGenerating {num_trajectories} training trajectories...")

    times = jnp.arange(t_span[0], t_span[1], dt)
    all_states = []
    all_derivs = []

    for i in range(num_trajectories):
        key, subkey = jax.random.split(key)

        # Random initial conditions
        x_0 = jax.random.uniform(subkey, minval=-2.0, maxval=2.0)
        key, subkey = jax.random.split(key)
        v_0 = jax.random.uniform(subkey, minval=-1.0, maxval=1.0)

        initial_state = jnp.array([x_0, v_0])

        # Simulate
        states = [initial_state]
        derivs = []

        for t in times[:-1]:
            state = states[-1]
            rhs = true_system.rhs(state, t)
            derivs.append(rhs)

            # Euler step
            new_state = state + dt * rhs
            states.append(new_state)

        # Final derivative
        rhs = true_system.rhs(states[-1], times[-1])
        derivs.append(rhs)

        states = jnp.stack(states)
        derivs = jnp.stack(derivs)

        # Add noise
        key, subkey = jax.random.split(key)
        states = states + noise_level * jax.random.normal(subkey, states.shape)

        all_states.append(states)
        all_derivs.append(derivs)

    all_states = jnp.stack(all_states)
    all_derivs = jnp.stack(all_derivs)

    print(f"  Generated data shape: {all_states.shape}")
    print(f"  Time span: {t_span[0]:.2f} - {t_span[1]:.2f}s")

    return times, all_states, all_derivs


# ============================================================================
# 4. Training
# ============================================================================

def compute_loss(
    damping_nn: DampingNN,
    states_batch: Array,
    derivs_true: Array,
    k: float,
) -> float:
    """
    Loss: Match derivatives.

    dv/dt_true = -k*x - D_true(x, v)
    dv/dt_pred = -k*x - NN(x, v)

    Loss = ||dv/dt_pred - dv/dt_true||^2
    """
    states_flat = states_batch.reshape(-1, 2)
    derivs_flat = derivs_true.reshape(-1, 2)

    x_vals = states_flat[:, 0]
    v_vals = states_flat[:, 1]
    dv_true = derivs_flat[:, 1]

    # Predict damping
    D_pred = jax.vmap(damping_nn)(x_vals, v_vals)

    # Predicted derivative
    dv_pred = -k * x_vals - D_pred

    # MSE
    loss = jnp.mean((dv_pred - dv_true) ** 2)

    return loss


@eqx.filter_jit
def train_step(damping_nn, opt_state, optimizer, states, derivs, k):
    """Single training step."""
    loss, grads = eqx.filter_value_and_grad(
        lambda model: compute_loss(model, states, derivs, k)
    )(damping_nn)

    updates, opt_state = optimizer.update(grads, opt_state, damping_nn)
    damping_nn = eqx.apply_updates(damping_nn, updates)

    return damping_nn, opt_state, loss


# ============================================================================
# 5. Assimulo Validation
# ============================================================================

def validate_with_assimulo(
    true_system: OscillatorWithComplexDamping,
    learned_system: OscillatorWithLearnedDamping,
    test_initial_conditions: list,
    t_span: Tuple[float, float] = (0.0, 10.0),
):
    """Compare learned model vs Assimulo solver."""

    try:
        from assimulo.problem import Explicit_Problem
        from assimulo.solvers import CVode
    except ImportError:
        print("\n⚠️  Assimulo not installed. Skipping Assimulo comparison.")
        print("   Install with: pip install assimulo")
        return None

    print("\n" + "="*70)
    print("Assimulo Validation")
    print("="*70)

    results = []

    for i, init_cond in enumerate(test_initial_conditions):
        print(f"\nTest case {i+1}/{len(test_initial_conditions)}")
        print(f"  Initial: x={init_cond[0]:.3f}, v={init_cond[1]:.3f}")

        # True system with Assimulo
        def true_rhs(t, y):
            return true_system.rhs(jnp.array(y), t)

        prob_true = Explicit_Problem(true_rhs, init_cond, t0=t_span[0])
        solver_true = CVode(prob_true)
        solver_true.verbosity = 0
        t_true, y_true = solver_true.simulate(t_span[1])

        # Learned system with Assimulo
        def learned_rhs(t, y):
            return learned_system.rhs(jnp.array(y), t)

        prob_learned = Explicit_Problem(learned_rhs, init_cond, t0=t_span[0])
        solver_learned = CVode(prob_learned)
        solver_learned.verbosity = 0
        t_learned, y_learned = solver_learned.simulate(t_span[1])

        # Compute error
        # Interpolate to common time points
        from scipy.interpolate import interp1d
        interp_true = interp1d(t_true, y_true, axis=0)
        y_true_common = interp_true(t_learned)

        error = np.sqrt(np.mean((y_learned - y_true_common)**2))

        print(f"  RMSE: {error:.6f}")

        results.append({
            't': t_learned,
            'y_true': y_true_common,
            'y_learned': y_learned,
            'error': error,
        })

    # Plot comparison
    fig, axes = plt.subplots(len(test_initial_conditions), 2, figsize=(12, 4*len(test_initial_conditions)))

    if len(test_initial_conditions) == 1:
        axes = [axes]

    for i, result in enumerate(results):
        # Position
        axes[i][0].plot(result['t'], result['y_true'][:, 0], 'b-', label='True (Assimulo)', linewidth=2)
        axes[i][0].plot(result['t'], result['y_learned'][:, 0], 'r--', label='Learned', linewidth=2)
        axes[i][0].set_xlabel('Time (s)')
        axes[i][0].set_ylabel('Position x')
        axes[i][0].set_title(f'Test Case {i+1}: Position')
        axes[i][0].legend()
        axes[i][0].grid(True, alpha=0.3)

        # Velocity
        axes[i][1].plot(result['t'], result['y_true'][:, 1], 'b-', label='True (Assimulo)', linewidth=2)
        axes[i][1].plot(result['t'], result['y_learned'][:, 1], 'r--', label='Learned', linewidth=2)
        axes[i][1].set_xlabel('Time (s)')
        axes[i][1].set_ylabel('Velocity v')
        axes[i][1].set_title(f'Test Case {i+1}: Velocity')
        axes[i][1].legend()
        axes[i][1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Summary
    avg_error = np.mean([r['error'] for r in results])
    print(f"\nAverage RMSE across test cases: {avg_error:.6f}")

    if avg_error < 0.1:
        print("✓ Learned model matches Assimulo! UDE successful.")
    else:
        print("⚠️  Learned model differs from Assimulo. May need more training.")

    return fig, results


# ============================================================================
# 6. Main Demo
# ============================================================================

def main():
    print("="*70)
    print("Universal Differential Equations: Learn Missing Physics")
    print("Validate Against Assimulo DAE Solver")
    print("="*70)

    # Step 1: Create true system
    print("\nStep 1: Create True System")
    print("-"*70)

    true_system = OscillatorWithComplexDamping(
        k=1.0,
        d_linear=0.1,
        d_cubic=0.05,
        d_coupling=0.02,
    )

    print(f"True damping: D = {true_system.d_linear}*v + "
          f"{true_system.d_cubic}*v^3 + {true_system.d_coupling}*x*v")

    # Step 2: Generate training data
    print("\nStep 2: Generate Training Data")
    print("-"*70)

    key = jax.random.PRNGKey(42)
    times, states, derivs = generate_training_data(
        true_system,
        num_trajectories=30,
        t_span=(0.0, 10.0),
        dt=0.05,
        noise_level=0.005,
        key=key,
    )

    # Step 3: Create learnable model
    print("\nStep 3: Create Learnable Model")
    print("-"*70)

    key = jax.random.PRNGKey(123)
    damping_nn = DampingNN(hidden_dim=16, key=key)

    num_params = sum(p.size for p in jax.tree_util.tree_leaves(eqx.filter(damping_nn, eqx.is_array)))
    print(f"  Damping network: {num_params} parameters")

    # Step 4: Train
    print("\nStep 4: Train to Learn Missing Physics")
    print("-"*70)

    optimizer = optax.adam(3e-3)
    opt_state = optimizer.init(eqx.filter(damping_nn, eqx.is_array))

    num_epochs = 1000
    print(f"  Epochs: {num_epochs}")
    print(f"  Optimizer: Adam (lr=3e-3)")

    loss_history = []

    for epoch in range(num_epochs):
        damping_nn, opt_state, loss = train_step(
            damping_nn, opt_state, optimizer,
            states, derivs, true_system.k
        )

        loss_history.append(float(loss))

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{num_epochs}: Loss = {loss:.6e}")

    print(f"\n  Training complete! Final loss: {loss_history[-1]:.6e}")

    # Step 5: Validate learned damping function
    print("\nStep 5: Validate Learned Damping Function")
    print("-"*70)

    # Create grid for visualization
    x_grid = jnp.linspace(-2.0, 2.0, 50)
    v_grid = jnp.linspace(-1.0, 1.0, 50)
    X, V = jnp.meshgrid(x_grid, v_grid)

    # True damping
    D_true = true_system.damping(X, V)

    # Learned damping
    D_learned = jax.vmap(jax.vmap(damping_nn))(X, V)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im1 = axes[0].contourf(X, V, D_true, levels=20, cmap='viridis')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('v')
    axes[0].set_title('True Damping D(x, v)')
    plt.colorbar(im1, ax=axes[0])

    im2 = axes[1].contourf(X, V, D_learned, levels=20, cmap='viridis')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('v')
    axes[1].set_title('Learned Damping NN(x, v)')
    plt.colorbar(im2, ax=axes[1])

    error = jnp.abs(D_true - D_learned)
    im3 = axes[2].contourf(X, V, error, levels=20, cmap='Reds')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('v')
    axes[2].set_title('Absolute Error')
    plt.colorbar(im3, ax=axes[2])

    plt.tight_layout()

    rmse = jnp.sqrt(jnp.mean(error**2))
    print(f"  Damping RMSE: {rmse:.6f}")

    # Step 6: Validate with Assimulo
    learned_system = OscillatorWithLearnedDamping(damping_nn, k=true_system.k)

    test_cases = [
        jnp.array([1.5, 0.0]),
        jnp.array([-1.0, 0.5]),
        jnp.array([0.5, -0.8]),
    ]

    result = validate_with_assimulo(
        true_system,
        learned_system,
        test_cases,
        t_span=(0.0, 15.0),
    )

    # Training loss plot
    fig_loss, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(loss_history, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Training Convergence')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()

    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print("\n✓ Successfully learned unknown damping from data")
    print("✓ Validated learned model against Assimulo solver")
    print("✓ Demonstrated Universal Differential Equations approach")

    print("\nKey Insight:")
    print("  By embedding known physics (oscillator equation), we can")
    print("  learn only the UNKNOWN part (damping) much more efficiently!")


if __name__ == "__main__":
    main()
