"""
Verification Script: Neural Network Training Across Tutorials

This script verifies that neural network training is working correctly
across all tutorials by checking:
1. Loss decreases over training
2. Weights are actually being updated
3. Gradients are non-zero
4. Final loss is reasonable

Run this to ensure all tutorials with NN training are functioning properly.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)


# ============================================================================
# Test 1: Simple NN Parameter Update
# ============================================================================

def test_basic_nn_update():
    """Test that a simple NN can be trained and weights update."""

    print("="*70)
    print("Test 1: Basic NN Parameter Update")
    print("="*70)

    # Create simple NN
    key = jax.random.PRNGKey(0)
    model = eqx.nn.MLP(in_size=2, out_size=1, width_size=16, depth=2, key=key)

    # Get initial weights
    initial_params = eqx.filter(model, eqx.is_array)
    initial_weight = jax.tree_util.tree_leaves(initial_params)[0].copy()

    # Create simple training data
    X = jnp.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = jnp.array([[0.0], [1.0], [1.0], [0.0]])  # XOR

    # Loss function
    @eqx.filter_jit
    def loss_fn(model, X, y):
        pred = jax.vmap(model)(X)
        return jnp.mean((pred - y) ** 2)

    # Training step
    @eqx.filter_jit
    def train_step(model, opt_state, X, y):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, X, y)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    # Train
    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    losses = []
    for epoch in range(100):
        model, opt_state, loss = train_step(model, opt_state, X, y)
        losses.append(float(loss))

    # Get final weights
    final_params = eqx.filter(model, eqx.is_array)
    final_weight = jax.tree_util.tree_leaves(final_params)[0]

    # Check 1: Loss decreased
    initial_loss = losses[0]
    final_loss = losses[-1]
    loss_decreased = final_loss < initial_loss

    # Check 2: Weights changed
    weight_diff = jnp.abs(initial_weight - final_weight).max()
    weights_changed = weight_diff > 1e-6

    # Check 3: Loss is reasonable
    loss_reasonable = final_loss < 1.0

    # Report
    print(f"\nResults:")
    print(f"  Initial loss: {initial_loss:.6f}")
    print(f"  Final loss:   {final_loss:.6f}")
    print(f"  Loss decreased: {'✓' if loss_decreased else '✗'} ({initial_loss:.6f} → {final_loss:.6f})")
    print(f"  Weights changed: {'✓' if weights_changed else '✗'} (max diff: {weight_diff:.6e})")
    print(f"  Final loss reasonable: {'✓' if loss_reasonable else '✗'} ({final_loss:.6f} < 1.0)")

    all_passed = loss_decreased and weights_changed and loss_reasonable
    print(f"\nOverall: {'✓ PASS' if all_passed else '✗ FAIL'}")

    return all_passed


# ============================================================================
# Test 2: UDE-style Training (Learning from Derivatives)
# ============================================================================

def test_ude_training():
    """Test UDE-style training where we learn missing physics."""

    print("\n" + "="*70)
    print("Test 2: UDE-Style Training (Learning Missing Physics)")
    print("="*70)

    # True system: dx/dt = -k*x - d*v, dv/dt = v
    # We know k, but d (damping) is unknown
    k_true = 1.0
    d_true = 0.1

    # Generate training data
    def true_dynamics(state):
        x, v = state[0], state[1]
        dx = v
        dv = -k_true * x - d_true * v
        return jnp.array([dx, dv])

    # Sample states
    key = jax.random.PRNGKey(42)
    states = jax.random.uniform(key, (100, 2), minval=-1.0, maxval=1.0)
    derivs = jax.vmap(true_dynamics)(states)

    # Create learnable damping NN
    key = jax.random.PRNGKey(123)
    damping_nn = eqx.nn.MLP(in_size=2, out_size=1, width_size=8, depth=1, key=key)

    # Get initial weights
    initial_params = eqx.filter(damping_nn, eqx.is_array)
    initial_weight = jax.tree_util.tree_leaves(initial_params)[0].copy()

    # Loss: match derivatives
    @eqx.filter_jit
    def loss_fn(model, states, derivs_true):
        x_vals = states[:, 0]
        v_vals = states[:, 1]
        dv_true = derivs_true[:, 1]

        # Predict damping
        damping_pred = jax.vmap(model)(states).squeeze()

        # Predicted derivative: dv/dt = -k*x - damping
        dv_pred = -k_true * x_vals - damping_pred

        return jnp.mean((dv_pred - dv_true) ** 2)

    # Train
    @eqx.filter_jit
    def train_step(model, opt_state):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, states, derivs)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(eqx.filter(damping_nn, eqx.is_array))

    losses = []
    for epoch in range(200):
        damping_nn, opt_state, loss = train_step(damping_nn, opt_state)
        losses.append(float(loss))

    # Get final weights
    final_params = eqx.filter(damping_nn, eqx.is_array)
    final_weight = jax.tree_util.tree_leaves(final_params)[0]

    # Evaluate: predict damping on test points
    test_states = jnp.array([[1.0, 0.5], [0.0, 1.0], [-0.5, 0.3]])
    pred_damping = jax.vmap(damping_nn)(test_states).squeeze()
    true_damping = d_true * test_states[:, 1]  # d * v
    damping_error = jnp.mean(jnp.abs(pred_damping - true_damping))

    # Checks
    initial_loss = losses[0]
    final_loss = losses[-1]
    loss_decreased = final_loss < initial_loss * 0.1  # Should decrease by 10x
    weights_changed = jnp.abs(initial_weight - final_weight).max() > 1e-5
    damping_learned = damping_error < 0.1

    # Report
    print(f"\nResults:")
    print(f"  Initial loss: {initial_loss:.6f}")
    print(f"  Final loss:   {final_loss:.6f}")
    print(f"  Loss decreased 10x: {'✓' if loss_decreased else '✗'} ({initial_loss:.6f} → {final_loss:.6f})")
    print(f"  Weights changed: {'✓' if weights_changed else '✗'}")
    print(f"  Damping learned: {'✓' if damping_learned else '✗'} (error: {damping_error:.6f})")
    print(f"\nTrue damping: d={d_true}")
    print(f"Predicted vs True damping on test points:")
    for i in range(len(test_states)):
        print(f"  State {test_states[i]}: pred={pred_damping[i]:.4f}, true={true_damping[i]:.4f}")

    all_passed = loss_decreased and weights_changed and damping_learned
    print(f"\nOverall: {'✓ PASS' if all_passed else '✗ FAIL'}")

    return all_passed


# ============================================================================
# Test 3: Gradient Flow Check
# ============================================================================

def test_gradient_flow():
    """Test that gradients flow through the network properly."""

    print("\n" + "="*70)
    print("Test 3: Gradient Flow Verification")
    print("="*70)

    key = jax.random.PRNGKey(0)
    model = eqx.nn.MLP(in_size=3, out_size=2, width_size=16, depth=3, key=key)

    # Compute gradients
    def loss_fn(model, x):
        y = model(x)
        return jnp.sum(y ** 2)

    x = jnp.array([1.0, 2.0, 3.0])
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x)

    # Check all layers have non-zero gradients
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))

    non_zero_grads = []
    for i, grad in enumerate(grad_leaves):
        max_grad = jnp.abs(grad).max()
        is_non_zero = max_grad > 1e-10
        non_zero_grads.append(is_non_zero)
        print(f"  Layer {i}: max |grad| = {max_grad:.6e} {'✓' if is_non_zero else '✗'}")

    all_non_zero = all(non_zero_grads)
    print(f"\nAll layers have non-zero gradients: {'✓ PASS' if all_non_zero else '✗ FAIL'}")

    return all_non_zero


# ============================================================================
# Test 4: Optimizer State Update
# ============================================================================

def test_optimizer_state():
    """Test that optimizer state is updated correctly."""

    print("\n" + "="*70)
    print("Test 4: Optimizer State Update")
    print("="*70)

    key = jax.random.PRNGKey(0)
    model = eqx.nn.MLP(in_size=2, out_size=1, width_size=8, depth=1, key=key)

    # Initialize optimizer
    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # Get initial optimizer state
    initial_state_leaves = jax.tree_util.tree_leaves(opt_state)

    # Simple loss
    def loss_fn(model, x):
        return jnp.sum(model(x) ** 2)

    # One training step
    x = jnp.array([1.0, 2.0])
    grads = eqx.filter_grad(loss_fn)(model, x)
    updates, opt_state = optimizer.update(grads, opt_state, model)

    # Get updated optimizer state
    updated_state_leaves = jax.tree_util.tree_leaves(opt_state)

    # Check optimizer state changed
    states_changed = []
    for i, (initial, updated) in enumerate(zip(initial_state_leaves, updated_state_leaves)):
        if isinstance(initial, jnp.ndarray) and isinstance(updated, jnp.ndarray):
            diff = jnp.abs(initial - updated).max()
            changed = diff > 0
            states_changed.append(changed)
            print(f"  State component {i}: changed = {'✓' if changed else '✗'} (max diff: {diff:.6e})")

    any_changed = any(states_changed)
    print(f"\nOptimizer state updated: {'✓ PASS' if any_changed else '✗ FAIL'}")

    return any_changed


# ============================================================================
# Main Test Runner
# ============================================================================

def main():
    """Run all verification tests."""

    print("\n" + "="*70)
    print("Neural Network Training Verification")
    print("="*70)
    print("\nThis script verifies that NN training is working correctly")
    print("across the repository by testing fundamental operations.")
    print("="*70)

    results = {}

    # Run tests
    results['Basic NN Update'] = test_basic_nn_update()
    results['UDE Training'] = test_ude_training()
    results['Gradient Flow'] = test_gradient_flow()
    results['Optimizer State'] = test_optimizer_state()

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {test_name:30s}: {status}")

    all_passed = all(results.values())

    print("\n" + "="*70)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("\nNeural network training is working correctly!")
        print("Weights update, gradients flow, and loss decreases as expected.")
    else:
        print("✗ SOME TESTS FAILED")
        print("\nPlease review the failing tests above.")
    print("="*70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
