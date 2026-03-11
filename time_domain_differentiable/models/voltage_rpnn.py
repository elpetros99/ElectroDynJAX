"""Extreme Learning Machine implemented with JAX.

This module mirrors ``voltage_rpnn.py`` from the PyTorch backend but now
relies on shared helpers from :mod:`time_domain_differentiable.models.rpnn`.
Centralising the sampling of random projections and the activation logic keeps
the voltage RPNN numerically aligned with future variants that use the same
random feature machinery.
"""

from __future__ import annotations

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from .rpnn import (
    apply_activation,
    initialize_output_weights,
    normalize_inputs,
    preactivate,
    prepare_inputs,
    sample_hidden_parameters,
)

Array = jnp.ndarray


class ExtremeLearningMachine(eqx.Module):
    """Simple Extreme Learning Machine in JAX."""

    input_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    output_dim: int = eqx.field(static=True)
    bias: bool = eqx.field(default=True, static=True)
    distribution: str = eqx.field(default="gaussian", static=True)
    activation: str = eqx.field(default="cosine", static=True)
    ridge: float = eqx.field(default=0.0, static=True)
    key: jax.random.PRNGKey = eqx.field(default_factory=lambda: jax.random.PRNGKey(0), repr=False)
    t_start: float = eqx.field(default=0.0, static=True)
    t_final: float = eqx.field(default=1.0, static=True)
    dt_scale: Optional[float] = eqx.field(default=None, static=True)
    rbf_scale_spread: float = eqx.field(default=10.0, static=True)
    rbf_dt_min: float = eqx.field(default=5e-5, static=True)
    W_hidden: Array = eqx.field(init=False)
    B_hidden: Optional[Array] = eqx.field(init=False, default=None)
    W_out: Array = eqx.field(init=False)

    def __post_init__(self) -> None:
        span = float(self.t_final - self.t_start)
        if span <= 0.0:
            raise ValueError("t_final must be greater than t_start for normalisation")
        if self.dt_scale is None:
            dt_ref = span / max(self.hidden_dim - 1, 1)
        else:
            dt_ref = float(self.dt_scale)
        dt_ref = max(dt_ref, 1e-9)
        W, B = sample_hidden_parameters(
            self.key,
            self.hidden_dim,
            self.input_dim,
            distribution=self.distribution,
            bias=self.bias,
            activation=self.activation,
            dt_scale=dt_ref,
            span=span,
            rbf_scale_spread=self.rbf_scale_spread,
            rbf_dt_min=self.rbf_dt_min,
        )
        object.__setattr__(self, "W_hidden", W)
        object.__setattr__(self, "B_hidden", B)
        object.__setattr__(
            self,
            "W_out",
            initialize_output_weights(self.output_dim, self.hidden_dim, dtype=W.dtype),
        )

    # Feature mapping -------------------------------------------------
    def feature_map(self, x: Array) -> Array:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"feature_map expects (N,{self.input_dim}) inputs; got {tuple(x.shape)}"
            )
        act = self.activation.lower()
        if act in {"rbf", "gaussian", "gaussian_rbf"}:
            if self.B_hidden is None:
                raise ValueError("RBF features require stored scales")
            diff = x[:, None, :] - self.W_hidden[None, :, :]
            norm_sq = jnp.sum(diff**2, axis=-1)
            return jnp.exp(-self.B_hidden[None, :] * norm_sq)
        proj = preactivate(x, self.W_hidden, self.B_hidden)
        return apply_activation(proj, self.activation)

    def normalize(self, x: Array) -> Array:
        return normalize_inputs(x, self.t_start, self.t_final)

    # Forward ---------------------------------------------------------
    def __call__(
        self, x: Array, x0: Array, W_out_override: Array | None = None
    ) -> Array:
        x2 = prepare_inputs(x, self.input_dim)
        x_norm = self.normalize(x2)
        h = self.feature_map(x_norm)
        h0 = self.feature_map(jnp.zeros_like(x_norm))
        H = h - h0
        W = self.W_out if W_out_override is None else W_out_override
        y = H @ W.T
        base = x0[-2:] if x0.ndim == 1 else x0[..., -2:]
        base = jnp.broadcast_to(base, y.shape)
        return y + base

    # Training -------------------------------------------------------
    def solve_output_weights(self, x: Array, target: Array, x0: Array) -> Array:
        """Return the optimal output weights without mutating the model."""

        x2 = prepare_inputs(x, self.input_dim)
        x_norm = self.normalize(x2)
        h = self.feature_map(x_norm)
        h0 = self.feature_map(jnp.zeros_like(x_norm))
        H = h - h0
        base = x0[-2:] if x0.ndim == 1 else x0[..., -2:]
        base = jnp.broadcast_to(base, target.shape)
        T = target - base
        zero_weights = jnp.zeros((self.output_dim, self.hidden_dim), dtype=H.dtype)

        def solve_nonzero(_):
            if self.ridge > 0.0:
                gram = H.T @ H + self.ridge * jnp.eye(self.hidden_dim, dtype=H.dtype)
                rhs = H.T @ T
                return jnp.linalg.solve(gram, rhs).T
            sol, *_ = jnp.linalg.lstsq(H, T, rcond=None)
            return sol.T

        return jax.lax.cond(
            jnp.all(jnp.isclose(H, 0.0)),
            lambda _: zero_weights,
            solve_nonzero,
            operand=None,
        )

    def fit(self, x: Array, target: Array, x0: Array) -> None:
        """Fit the output weights via linear least squares.

        Parameters
        ----------
        x:
            Input samples of shape ``(N,)`` or ``(N, input_dim)``.
        target:
            Desired voltages corresponding to ``x`` with shape ``(N, output_dim)``.
        x0:
            Initial voltage ``[V0, theta0]`` used to anchor the residual network.

        Notes
        -----
        This mirrors the closed-form optimisation used in the PyTorch
        implementation: the hidden layer remains fixed while ``W_out`` is
        solved so that the residual matches ``target`` in a least-squares
        sense.
        """

        W = self.solve_output_weights(x, target, x0)
        object.__setattr__(self, "W_out", W)
