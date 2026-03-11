from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
jax = pytest.importorskip("jax")

jnp = jax.numpy

from time_domain_differentiable.models.rpnn import (
    apply_activation,
    hidden_features,
    initialize_output_weights,
    normalize_inputs,
    preactivate,
    prepare_inputs,
    residual_hidden_features,
    sample_hidden_parameters,
)
from time_domain_differentiable.models.voltage_rpnn import ExtremeLearningMachine


def test_prepare_inputs_validates_shape() -> None:
    vec = jnp.linspace(0.0, 1.0, 5)
    col = prepare_inputs(vec, 1)
    assert col.shape == (5, 1)

    mat = jnp.stack([vec, vec], axis=-1)
    with pytest.raises(ValueError):
        prepare_inputs(mat, 1)

    mat2 = prepare_inputs(mat, 2)
    assert mat2.shape == (5, 2)


def test_preactivate_matches_manual() -> None:
    key = jax.random.PRNGKey(0)
    W, B = sample_hidden_parameters(key, hidden_dim=3, input_dim=1, activation="cosine")
    x = jnp.linspace(0.0, 1.0, 4)[:, None]
    proj = preactivate(x, W, B)
    manual = (W @ x.T)
    if B is not None:
        manual = manual + B[:, None]
    np.testing.assert_allclose(np.array(proj), np.array(manual.T))


def test_apply_activation_supports_rbf() -> None:
    proj = jnp.array([[0.0, 1.0, -1.0]])
    out = apply_activation(proj, "gaussian_rbf")
    expected = jnp.exp(-0.5 * proj**2)
    np.testing.assert_allclose(np.array(out), np.array(expected))

    with pytest.raises(ValueError):
        apply_activation(proj, "unknown")


def test_residual_hidden_features_matches_manual() -> None:
    key = jax.random.PRNGKey(1)
    W, B = sample_hidden_parameters(key, hidden_dim=4, input_dim=1, activation="cosine")
    x = jnp.linspace(0.0, 1.0, 6)[:, None]
    norm = normalize_inputs(x, 0.0, 1.0)
    residual, baseline = residual_hidden_features(norm, W, B, "cosine")

    manual = apply_activation(preactivate(norm, W, B), "cosine")
    base = apply_activation(preactivate(jnp.zeros_like(norm), W, B), "cosine")
    np.testing.assert_allclose(np.array(residual), np.array(manual - base))
    np.testing.assert_allclose(np.array(baseline), np.array(base))


def test_initialize_output_weights_zeros() -> None:
    weights = initialize_output_weights(2, 5, dtype=jnp.float32)
    assert weights.shape == (2, 5)
    assert weights.dtype == jnp.float32
    assert jnp.allclose(weights, 0.0)


def test_normalize_inputs_requires_span() -> None:
    data = jnp.array([[0.0], [0.5], [1.0]])
    norm = normalize_inputs(data, 0.0, 1.0)
    np.testing.assert_allclose(np.array(norm), np.array(data))

    with pytest.raises(ValueError):
        normalize_inputs(data, 0.0, 0.0)


def test_rbf_sampling_matches_manual_formula() -> None:
    key = jax.random.PRNGKey(5)
    centres, scales = sample_hidden_parameters(
        key,
        hidden_dim=3,
        input_dim=1,
        activation="rbf",
        dt_scale=0.05,
    )
    x = jnp.linspace(0.0, 1.0, 6)[:, None]
    feats = hidden_features(x, centres, scales, "rbf")
    manual = jnp.exp(-scales[None, :] * (x - centres.T) ** 2)
    np.testing.assert_allclose(np.array(feats), np.array(manual))


def test_rbf_sampling_clamps_to_centre_spacing() -> None:
    """Requesting a very small ``dt_scale`` should not produce ultra-narrow RBFs."""

    key = jax.random.PRNGKey(7)
    centres, scales = sample_hidden_parameters(
        key,
        hidden_dim=8,
        input_dim=1,
        activation="rbf",
        dt_scale=1e-5,
        span=1.0,
    )
    # The helper should clamp the effective timestep to the spacing between
    # consecutive centres so the sampled inverse bandwidth never exceeds the
    # value obtained at that spacing.
    spacing = 1.0 / (8 - 1)
    max_scale = 0.1 / (spacing**2)
    min_scale = max_scale / 10.0
    assert float(jnp.max(scales)) <= max_scale * (1 + 1e-6)
    assert float(jnp.min(scales)) >= min_scale * (1 - 1e-6)


def test_rbf_scale_spread_adjustable() -> None:
    key = jax.random.PRNGKey(9)
    _, scales_narrow = sample_hidden_parameters(
        key,
        hidden_dim=6,
        input_dim=1,
        activation="rbf",
        dt_scale=0.05,
        span=1.0,
        rbf_scale_spread=100.0,
    )
    key2 = jax.random.PRNGKey(10)
    _, scales_uniform = sample_hidden_parameters(
        key2,
        hidden_dim=6,
        input_dim=1,
        activation="rbf",
        dt_scale=0.05,
        span=1.0,
        rbf_scale_spread=1.0,
    )
    assert float(jnp.max(scales_narrow) / jnp.min(scales_narrow)) > 10.0
    ratio_uniform = float(jnp.max(scales_uniform) / jnp.min(scales_uniform))
    np.testing.assert_allclose(ratio_uniform, 1.0, rtol=1e-5)


def test_extreme_learning_machine_ridge_solution() -> None:
    key = jax.random.PRNGKey(11)
    model = ExtremeLearningMachine(
        input_dim=1,
        hidden_dim=12,
        output_dim=2,
        activation="rbf",
        key=key,
        t_start=0.0,
        t_final=1.0,
        ridge=1e-2,
        rbf_scale_spread=5.0,
    )
    x = jnp.linspace(0.0, 1.0, 40)[:, None]
    base = jnp.array([1.0, 0.2])
    target = jnp.column_stack((jnp.sin(2 * jnp.pi * x[:, 0]), jnp.cos(2 * jnp.pi * x[:, 0]))) + base
    model.fit(x, target, base)

    x_norm = model.normalize(prepare_inputs(x, model.input_dim))
    h = model.feature_map(x_norm)
    h0 = model.feature_map(jnp.zeros_like(x_norm))
    H = h - h0
    rhs = H.T @ (target - base)
    gram = H.T @ H + model.ridge * jnp.eye(model.hidden_dim, dtype=H.dtype)
    expected = jnp.linalg.solve(gram, rhs).T
    np.testing.assert_allclose(np.array(model.W_out), np.array(expected), rtol=1e-5, atol=1e-6)
