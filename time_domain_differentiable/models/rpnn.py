"""Shared helpers for Residual Power neural networks (RPNNs).

Both the PyTorch and JAX backends build RPNNs from the same ingredients:
random input projections, optional phase biases and a non-linear activation.
This module centralises the small utilities required to prepare those pieces so
that different network variants (voltages, currents, machine states, …) can rely
on identical sampling and preprocessing code.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

Array = jnp.ndarray
ActivationFn = Callable[[Array], Array]

# Registry of supported activations.  Each entry maps the user facing string to
# the callable that operates on the pre-activation array.
_ACTIVATIONS: Dict[str, ActivationFn] = {
    "cosine": jnp.cos,
    "sine": jnp.sin,
    "tanh": jnp.tanh,
    "relu": jax.nn.relu,
    "gaussian": lambda x: jnp.exp(-0.5 * x**2),
    "gaussian_rbf": lambda x: jnp.exp(-0.5 * x**2),
    "rbf": lambda x: jnp.exp(-0.5 * x**2),
}


def available_activations() -> Tuple[str, ...]:
    """Return the tuple of recognised activation names."""

    return tuple(sorted({"gaussian" if name == "gaussian_rbf" else name for name in _ACTIVATIONS}))


def apply_activation(proj: Array, activation: str) -> Array:
    """Apply ``activation`` to the pre-activation ``proj`` array."""

    key = activation.lower()
    if key == "gaussian_rbf":
        key = "gaussian"
    try:
        fn = _ACTIVATIONS[key]
    except KeyError as exc:  # pragma: no cover - defensive guard
        raise ValueError(f"Unsupported activation '{activation}'") from exc
    return fn(proj)


def _sample_rbf_parameters(
    key: jax.random.PRNGKey,
    *,
    hidden_dim: int,
    input_dim: int,
    dt_scale: float,
    span: float,
    scale_spread: float,
    dt_min: float,
) -> Tuple[Array, Array]:
    """Sample centres and scales for Gaussian RBF features.

    The sampling mirrors the adaptive collocation routine used by the
    multistep solver: centres are deterministically spaced across the
    normalised interval and the inverse bandwidth ``s`` is drawn from a
    uniform distribution whose upper bound shrinks with the reference
    timestep ``dt_scale``.  The ``span`` argument denotes the physical
    integration window ``t_final - t_start``; it is used to convert the
    sampled bandwidths to the normalised input domain employed by the
    residual networks.  The ``scale_spread`` widens the admissible interval
    of inverse bandwidths so the feature bank captures both sharp and smooth
    variations without deviating from the adaptive multistep sampling rule.
    The additional ``dt_min`` parameter mirrors the lower bound enforced by
    the adaptive solver so that fixed-grid RPNNs reuse the exact same
    bandwidth sampling even though their timestep is constant.
    """

    # Deterministic, linearly spaced centres match the multistep feature
    # construction where ``cen0`` spans the interval.
    centres_1d = jnp.linspace(0.0, 1.0, hidden_dim)
    if input_dim == 1:
        centres = centres_1d[:, None]
    else:
        centres = jnp.tile(centres_1d[:, None], (1, input_dim))

    dt = jnp.maximum(dt_scale, 1e-9)
    dt = jnp.maximum(dt, dt_min)
    # Mirror the adaptive multistep solver: prevent kernels from becoming
    # narrower than the collocation spacing by clamping the effective step.
    centre_spacing = span / jnp.maximum(hidden_dim - 1, 1)
    dt = jnp.maximum(dt, centre_spacing)
    # Sampling matches ``build_features`` from the adaptive solver where the
    # inverse bandwidth ``s`` is drawn uniformly from ``[amin, amax]`` with
    # ``amax = 0.1 / dt^2``.  The optional ``scale_spread`` mirrors the
    # original behaviour by widening the admissible interval.
    amax = 0.1 / (dt**2)
    spread = jnp.maximum(scale_spread, 1.0)
    amin = amax / spread
    scales_actual = jax.random.uniform(key, (hidden_dim,), minval=amin, maxval=amax)
    # Inputs are normalised to [0, 1], so convert the physical ``s`` parameter to
    # the normalised domain.  If ``t`` denotes the original time coordinate and
    # ``τ`` the normalised input, ``t = τ * span`` which implies ``(t - c)^2 =
    # span^2 (τ - c_norm)^2``.  Multiplying by ``span^2`` preserves the original
    # bandwidth when evaluating ``exp(-s (t - c)^2)`` in the normalised space.
    span = jnp.maximum(span, 1e-12)
    scales = scales_actual * (span**2)
    return centres, scales


def sample_hidden_parameters(
    key: jax.random.PRNGKey,
    hidden_dim: int,
    input_dim: int,
    *,
    distribution: str = "gaussian",
    bias: bool = True,
    activation: str = "cosine",
    dt_scale: Optional[float] = None,
    span: Optional[float] = None,
    rbf_scale_spread: float = 10.0,
    rbf_dt_min: float = 5e-5,
) -> Tuple[Array, Optional[Array]]:
    """Return random projection weights (or centres) and auxiliary params.

    The default behaviour matches the original Extreme Learning Machine
    implementation: weights are sampled either from a standard normal or
    a uniform distribution and (optionally) complemented with random
    phase offsets.  When the activation is Gaussian RBF, however, the
    helper mirrors the feature construction used by the adaptive
    multistep solver: the returned ``weights`` correspond to feature
    centres and the ``bias`` output contains the per-feature inverse
    bandwidth ``s``.

    Parameters
    ----------
    key:
        Random key used for sampling.
    hidden_dim:
        Number of hidden features.
    input_dim:
        Dimensionality of the input samples.
    distribution:
        Either ``"gaussian"`` or ``"uniform"``; matches the PyTorch driver.
    bias:
        When ``True`` also sample phase offsets uniformly in ``[0, 2π)``.
        Ignored when ``activation`` selects an RBF feature.
    activation:
        Non-linearity associated with the hidden layer.  RBF activations
        trigger the timestep-dependent sampling strategy.
    dt_scale:
        Reference timestep expressed in the original time variable.  When
        omitted, the helper assumes ``(t_final - t_start) / max(hidden_dim-1, 1)``.
    span:
        Length of the physical integration window.  When provided the
        RBF bandwidths are scaled so that evaluating the features on the
        normalised inputs reproduces the intended shape in physical time.
    rbf_scale_spread:
        Spread between the narrowest and widest sampled Gaussian bandwidths.
        Values greater than ``1`` widen the uniform sampling interval,
        improving the expressivity of the residual network without increasing
        the hidden dimensionality.
    rbf_dt_min:
        Lower bound on the effective timestep used for RBF sampling.  This is
        the fixed-grid analogue of the adaptive solver's ``dt_min`` and keeps
        the Gaussian features aligned with the multistep implementation.
    """

    act = activation.lower()
    if act in {"rbf", "gaussian", "gaussian_rbf"}:
        dt = 1.0 / max(hidden_dim - 1, 1) if dt_scale is None else float(dt_scale)
        interval = 1.0 if span is None else float(span)
        centres, scales = _sample_rbf_parameters(
            key,
            hidden_dim=hidden_dim,
            input_dim=input_dim,
            dt_scale=dt,
            span=interval,
            scale_spread=rbf_scale_spread,
            dt_min=float(rbf_dt_min),
        )
        return centres, scales

    key_w, key_b, _ = jax.random.split(key, 3)
    dist = distribution.lower()
    if dist == "gaussian":
        weights = jax.random.normal(key_w, (hidden_dim, input_dim))
    elif dist == "uniform":
        weights = jax.random.uniform(
            key_w, (hidden_dim, input_dim), minval=-1.0, maxval=1.0
        )
    else:  # pragma: no cover - configuration error
        raise ValueError(f"Unknown distribution '{distribution}'")

    if bias:
        bias_vals = jax.random.uniform(key_b, (hidden_dim,), minval=0.0, maxval=2 * math.pi)
    else:
        bias_vals = None
    return weights, bias_vals


def prepare_inputs(x: Array, input_dim: int) -> Array:
    """Validate ``x`` and ensure it has shape ``(N, input_dim)``."""

    x_arr = jnp.asarray(x)
    if x_arr.ndim == 1:
        if input_dim != 1:
            raise ValueError(
                f"x must be (N,) for input_dim==1 or (N,{input_dim}). Got {tuple(x_arr.shape)}"
            )
        return x_arr[:, None]
    if x_arr.ndim == 2 and x_arr.shape[1] == input_dim:
        return x_arr
    raise ValueError(
        f"x must be (N,) for input_dim==1 or (N,{input_dim}). Got {tuple(x_arr.shape)}"
    )


def normalize_inputs(x: Array, t_start: float, t_final: float) -> Array:
    """Affine normalisation used by all residual networks."""

    if t_final == t_start:  # pragma: no cover - configuration guard
        raise ValueError("t_final and t_start must differ for normalisation")
    start = jnp.asarray(t_start, dtype=x.dtype)
    span = jnp.asarray(t_final - t_start, dtype=x.dtype)
    return (x - start) / span


def preactivate(inputs: Array, weights: Array, bias: Optional[Array]) -> Array:
    """Return the linear projection prior to the activation."""

    if inputs.ndim != 2:
        raise ValueError(
            f"inputs must have shape (N, {weights.shape[1]}). Got {tuple(inputs.shape)}"
        )
    if inputs.shape[1] != weights.shape[1]:
        raise ValueError(
            f"Expected inputs with {weights.shape[1]} features; got {inputs.shape[1]}"
        )
    proj = weights @ inputs.T
    if bias is not None:
        proj = proj + bias[:, None]
    return proj.T


def hidden_features(inputs: Array, weights: Array, bias: Optional[Array], activation: str) -> Array:
    """Return hidden-layer activations for ``inputs``."""

    act = activation.lower()
    if act in {"rbf", "gaussian", "gaussian_rbf"}:
        if bias is None:
            raise ValueError("RBF features require positive scales; got bias=None")
        centres = weights
        scales = bias
        if inputs.ndim != 2:
            raise ValueError(f"inputs must have shape (N, {centres.shape[1]}). Got {tuple(inputs.shape)}")
        diff = inputs[:, None, :] - centres[None, :, :]
        norm_sq = jnp.sum(diff**2, axis=-1)
        return jnp.exp(-scales[None, :] * norm_sq)

    proj = preactivate(inputs, weights, bias)
    return apply_activation(proj, activation)


def residual_hidden_features(
    inputs: Array, weights: Array, bias: Optional[Array], activation: str
) -> Tuple[Array, Array]:
    """Return hidden activations minus their zero-input baseline."""

    h = hidden_features(inputs, weights, bias, activation)
    h0 = hidden_features(jnp.zeros_like(inputs), weights, bias, activation)
    return h - h0, h0


def initialize_output_weights(
    output_dim: int, hidden_dim: int, *, dtype=jnp.float64
) -> Array:
    """Initialise the trainable output layer to zeros."""

    return jnp.zeros((output_dim, hidden_dim), dtype=dtype)


__all__ = [
    "apply_activation",
    "available_activations",
    "hidden_features",
    "initialize_output_weights",
    "normalize_inputs",
    "preactivate",
    "prepare_inputs",
    "residual_hidden_features",
    "sample_hidden_parameters",
]
