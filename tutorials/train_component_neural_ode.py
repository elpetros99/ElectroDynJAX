"""Tutorial: Training a neural ODE surrogate for a single component.

The differentiable simulator can mix classical numerical integration and neural
surrogates.  This tutorial demonstrates how to train a lightweight neural ODE
that replaces the dynamics of one component.  We create synthetic measurements
from a first-order system, fit a neural ODE to the data and finally plug the
surrogate into :class:`time_domain_differentiable.components.Component` via the
``neural_step`` hook.

The full workflow looks like this:

1. Generate ground-truth trajectories with Diffrax.
2. Define a neural ODE vector field using Equinox modules.
3. Optimise the neural parameters with vanilla gradient descent.
4. Wrap the trained model in a ``Component`` and run it inside the solver.

To execute the tutorial::

    python tutorials/train_component_neural_ode.py

The script prints progress information and plots the final fit for visual
confirmation.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import dataclasses
from typing import Callable, Optional

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from time_domain_differentiable.components import Component


@dataclasses.dataclass
class ODEConfig:
    """Numerical settings for data generation and training."""

    duration: float = 0.5
    samples: int = 200
    time_step: float = 1e-3
    learning_rate: float = 5e-2
    steps: int = 500
    seed: int = 0


class NeuralODE(eqx.Module):
    """Tiny neural network that predicts ``dy/dt`` from ``(t, y, v)``."""

    mlp: eqx.nn.MLP

    def __call__(
        self,
        t: jnp.ndarray,
        y: jnp.ndarray,
        voltage: Optional[Callable[[jnp.ndarray], jnp.ndarray]],
    ) -> jnp.ndarray:
        # Gather the external voltage input.  The callable is optional when the
        # component is isolated, so we gracefully fall back to zeros.
        if voltage is None:
            v = jnp.zeros_like(y)
        else:
            v = voltage(t)
        inputs = jnp.concatenate([jnp.atleast_1d(y), jnp.atleast_1d(v)])
        return self.mlp(inputs)


def make_voltage_profile() -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Return a callable representing the bus voltage seen by the component."""

    def profile(t: jnp.ndarray) -> jnp.ndarray:
        return 1.0 + 0.05 * jnp.sin(2.0 * jnp.pi * 5.0 * t)

    return profile


def ground_truth_rhs(a: float, b: float) -> Callable[[float, jnp.ndarray, Callable[[jnp.ndarray], jnp.ndarray]], jnp.ndarray]:
    """Return the analytical dynamics ``dy/dt = -a*y + b*v(t)``."""

    voltage = make_voltage_profile()

    def rhs(t: float, y: jnp.ndarray, _unused_voltage_fn) -> jnp.ndarray:
        return -a * y + b * voltage(jnp.asarray(t))

    return rhs


def generate_dataset(config: ODEConfig) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Integrate the ground-truth ODE to obtain training data."""

    t0 = 0.0
    t1 = config.duration
    t_eval = jnp.linspace(t0, t1, config.samples)
    y0 = jnp.array([0.2])
    rhs = ground_truth_rhs(a=4.0, b=2.0)

    term = dfx.ODETerm(lambda t, y, args: rhs(t, y, None))
    solver = dfx.Tsit5()
    sol = dfx.diffeqsolve(
        term,
        solver,
        t0=t0,
        t1=t1,
        dt0=config.time_step,
        y0=y0,
        saveat=dfx.SaveAt(ts=t_eval),
    )
    return t_eval, sol.ys.squeeze(-1)


def create_model(config: ODEConfig) -> NeuralODE:
    """Initialise the neural ODE with random weights."""

    key = jax.random.PRNGKey(config.seed)
    mlp = eqx.nn.MLP(
        in_size=2,
        out_size=1,
        width_size=32,
        depth=2,
        key=key,
        activation=jax.nn.tanh,
    )
    return NeuralODE(mlp)


def simulate(model: NeuralODE, t_eval: jnp.ndarray, y0: jnp.ndarray) -> jnp.ndarray:
    """Integrate the neural ODE on ``t_eval`` starting from ``y0``."""

    voltage = make_voltage_profile()
    term = dfx.ODETerm(lambda t, y, args: model(t, y, voltage))
    solver = dfx.Tsit5()
    sol = dfx.diffeqsolve(
        term,
        solver,
        t0=t_eval[0],
        t1=t_eval[-1],
        dt0=t_eval[1] - t_eval[0],
        y0=y0,
        saveat=dfx.SaveAt(ts=t_eval),
    )
    return sol.ys.squeeze(-1)


def train_model(config: ODEConfig) -> tuple[NeuralODE, jnp.ndarray, jnp.ndarray]:
    """Optimise the neural parameters to match the ground-truth trajectory."""

    times, target = generate_dataset(config)
    model = create_model(config)
    y0 = target[0]

    @eqx.filter_jit
    def loss_fn(model_eval):
        pred = simulate(model_eval, times, jnp.array([y0]))
        return jnp.mean((pred - target) ** 2)

    @eqx.filter_jit
    def step(model_cur):
        value, grad = eqx.filter_value_and_grad(loss_fn)(model_cur)
        updated = jax.tree_util.tree_map(
            lambda p, g: p - config.learning_rate * g,
            eqx.filter(model_cur, eqx.is_array),
            grad,
        )
        return eqx.combine(updated, model_cur), value

    for it in range(config.steps):
        model, loss_val = step(model)
        if (it + 1) % 100 == 0:
            print(f"Training step {it + 1:04d} | MSE = {loss_val:.6f}")

    trained_model = model
    return trained_model, times, target


def build_neural_component(model: NeuralODE) -> Component:
    """Wrap the trained neural ODE in a ``Component`` instance."""

    def zero_currents(state: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        zero = jnp.zeros((), dtype=state.dtype)
        return zero, zero

    def neural_step(ts: jnp.ndarray, y0: jnp.ndarray, _voltage_fn):
        term = dfx.ODETerm(lambda t, y, args: model(t, y, make_voltage_profile()))
        solver = dfx.Tsit5()
        dt0 = jnp.where(ts.shape[0] > 1, ts[1] - ts[0], 1e-3)
        sol = dfx.diffeqsolve(
            term,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=dt0,
            y0=y0,
            saveat=dfx.SaveAt(ts=ts),
        )
        return sol.ys

    return Component(
        dynamics=lambda t, y, _vf: model(t, y, make_voltage_profile()),
        current_fn=zero_currents,
        n_states=1,
        neural=True,
        neural_step=neural_step,
    )


def plot_results(times: jnp.ndarray, target: jnp.ndarray, prediction: jnp.ndarray) -> None:
    """Visual comparison between the ground truth and neural ODE."""

    plt.figure(figsize=(8, 4))
    plt.plot(times, target, label="ground truth")
    plt.plot(times, prediction, "--", label="neural ODE")
    plt.xlabel("Time [s]")
    plt.ylabel("State value")
    plt.title("Neural ODE surrogate for a component")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = ODEConfig()
    trained_model, times, target = train_model(cfg)
    prediction = simulate(trained_model, times, jnp.array([target[0]]))
    print("Final training error (MSE):", float(np.mean((np.array(prediction) - np.array(target)) ** 2)))

    component = build_neural_component(trained_model)
    sol = component.solve(jnp.array([target[0]]), num_points=times.size, duration=float(times[-1]))
    print("Component neural step produced", sol.ys.shape[0], "trajectory samples.")

    plot_results(times, target, prediction)
