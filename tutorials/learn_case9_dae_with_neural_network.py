"""Tutorial: Learning case 9 DAE trajectories with neural networks.

Overview
========
This hands-on walkthrough answers a recurring question from newcomers:

    *Can we learn the solution of the differential-algebraic equations (DAEs)
    that govern the IEEE case 9 system with neural networks, both in a
    self-supervised and an unsupervised (physics-informed) fashion?*

Yes—we can, and this tutorial shows two complementary strategies that run end to
end with the differentiable simulator contained in this repository:

1. **Self-supervised trajectory fitting.**  We first run the JAX-based simulator
   to obtain a reference trajectory for a 1 second disturbance.  A deep Equinox
   MLP is then trained to reproduce the entire flattened state vector at each
   time stamp by minimising the mean-squared error to the simulated history.
2. **Unsupervised physics-informed refinement.**  Starting from the
   self-supervised weights, we keep training the very same network but now only
   penalise violations of the DAE residuals.  The algebraic part of the DAE is
   enforced through :meth:`time_domain_differentiable.network.Network.forward`
   (matching component and network currents) while the differential part is
   enforced by comparing the network's time-derivative to the component
   dynamics.  No ground-truth trajectory is needed in this second stage.

The final section visualises both fits so you can confirm that the PINN-style
loss keeps the neural approximation aligned with the implicit DAE solution even
when labels are removed.  Every helper is extensively commented to keep the
workflow approachable.

If you are primarily interested in short-term frequency forecasts with labelled
targets, ``train_state_variable_network.py`` is the lighter-weight alternative.
For optimisation over disturbances, ``search_max_frequency_violation.py`` shows
how to differentiate through the simulator instead of learning the trajectory.

Running the tutorial
--------------------
Execute the script directly from the repository root::

    python tutorials/learn_case9_dae_with_neural_network.py

The code uses only the dependencies already listed in ``requirements.txt``
(``jax[cpu]``, ``equinox``, ``diffrax``, ``matplotlib`` and ``numpy``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# Enable 64-bit precision for numerical accuracy
jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray


# ---------------------------------------------------------------------------
# Configuration containers
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Describes the disturbance used to generate the reference trajectory."""

    duration: float = 1.0  # seconds simulated per run
    samples: int = 401  # macro samples requested from the simulator
    event_time: float = 0.12  # seconds at which a load step is applied
    load_scale: float = 1.28  # multiplier applied to all loads during event
    seed: int = 23


@dataclass
class ModelConfig:
    """Hyper-parameters of the neural trajectory model and optimisation."""

    hidden_width: int = 384
    hidden_layers: int = 5
    self_supervised_epochs: int = 400
    physics_epochs: int = 450
    batch_size: int = 128
    learning_rate: float = 3e-4


@dataclass
class TrajectoryRecord:
    """Stores the simulator output in a normalised, differentiable-friendly form."""

    times: Array  # shape (T,)
    states: Array  # shape (T, n_buses, max_comps, state_dim)
    flattened: Array  # shape (T, state_size)
    mean: Array
    std: Array
    components: Tuple[Tuple[int, ...], ...]  # number of states per component slot
    dynamic_mask: Tuple[Tuple[bool, ...], ...]


# ---------------------------------------------------------------------------
# Case 9 helpers
# ---------------------------------------------------------------------------
def _build_case9(config: SimulationConfig) -> Tuple[Simulator, Array, Dict[str, Array]]:
    """Return a simulator prepared for the IEEE case 9 study."""

    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pandapower_net = case_loader()
    network, initial_state, net, keep_buses, _ = rpnn_cli.build_case(
        pandapower_net,
        seed=config.seed,
        duration=config.duration,
        num_points=config.samples,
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
        "generator_indices": jnp.asarray(generator_indices, dtype=jnp.int32),
        "load_indices": jnp.asarray(load_indices, dtype=jnp.int32),
    }
    return simulator, initial_state, payload


def _register_load_step(
    simulator: Simulator,
    base_state: Array,
    load_indices: Sequence[int],
    *,
    event_time: float,
    scale: float,
) -> None:
    """Apply a simultaneous load step on every load bus."""

    for load_idx in load_indices:
        base_p = float(base_state[load_idx, 0, 0])
        base_q = float(base_state[load_idx, 0, 1])
        delta_p = base_p * (scale - 1.0)
        delta_q = base_q * (scale - 1.0)
        simulator.add_step_event(
            load_idx,
            indices=(0, 1),
            deltas=(delta_p, delta_q),
            T_event=event_time,
            comp_idx=0,
        )


def _simulate_reference(
    simulator: Simulator,
    config: SimulationConfig,
    *,
    base_state: Array,
    load_indices: Sequence[int],
) -> TrajectoryRecord:
    """Run the simulator once and capture dense state history."""

    simulator.event_times.clear()
    simulator.event_occurred.clear()
    simulator.events_components.clear()
    simulator.network_event_times.clear()
    simulator.network_event_occurred.clear()
    simulator.events_network.clear()
    simulator.guard_events.clear()
    _register_load_step(
        simulator,
        base_state,
        load_indices,
        event_time=config.event_time,
        scale=config.load_scale,
    )

    simulator.run(base_state, config.duration, config.samples)
    times = jnp.asarray([entry[0] for entry in simulator.history], dtype=jnp.float64)
    state_hist = jnp.asarray([entry[1] for entry in simulator.history])
    states = state_hist

    # Flatten while remembering per-component sizes so we can reshape later.
    component_sizes: List[Tuple[int, ...]] = []
    dynamic_mask: List[Tuple[bool, ...]] = []
    for bus_comps in simulator.components:
        slot_sizes = []
        slot_dynamics = []
        for comp in bus_comps:
            n_states = getattr(comp, "n_states", 0)
            slot_sizes.append(n_states)
            slot_dynamics.append(not getattr(comp, "static", False))
        component_sizes.append(tuple(slot_sizes))
        dynamic_mask.append(tuple(bool(flag) for flag in slot_dynamics))

    flat_states = states.reshape(states.shape[0], -1)
    mean = jnp.mean(flat_states, axis=0)
    std = jnp.std(flat_states, axis=0) + 1e-6

    return TrajectoryRecord(
        times=times,
        states=states,
        flattened=flat_states,
        mean=mean,
        std=std,
        components=tuple(component_sizes),
        dynamic_mask=tuple(dynamic_mask),
    )


# ---------------------------------------------------------------------------
# Neural trajectory model
# ---------------------------------------------------------------------------
class TrajectoryModel(eqx.Module):
    """Simple residual MLP that predicts deviations from the base state."""

    mlp: eqx.Module
    base_flat: Array
    t_final: float

    def __call__(self, t: Array) -> Array:
        t = jnp.asarray(t, dtype=jnp.float64)
        t_norm = jnp.atleast_1d(t / self.t_final)   # (T,)
        # MLP expects (in_size,) = (1,) per sample; vmap over the time batch
        mlp_out = jax.vmap(self.mlp)(t_norm[:, None])  # (T, state_size)
        base = jnp.broadcast_to(self.base_flat, mlp_out.shape)
        return base + mlp_out


def _build_model(
    config: ModelConfig, base_state: Array, state_size: int, t_final: float
) -> TrajectoryModel:
    key = jax.random.PRNGKey(0)
    mlp = eqx.nn.MLP(
        in_size=1,
        out_size=state_size,
        width_size=config.hidden_width,
        depth=config.hidden_layers,
        key=key,
        activation=jax.nn.tanh,
        final_activation=lambda x: x,
    )
    return TrajectoryModel(
        mlp=mlp,
        base_flat=base_state.reshape(-1),
        t_final=float(t_final),
    )


def _model_predictions(
    model: TrajectoryModel,
    record: TrajectoryRecord,
    times: Array,
) -> Array:
    """Return model predictions matching ``record.flattened`` shape."""

    preds = model(times)
    if preds.ndim == 2:
        return preds
    return preds.reshape(times.shape[0], -1)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def _self_supervised_loss(
    model: TrajectoryModel,
    record: TrajectoryRecord,
) -> Array:
    preds = _model_predictions(model, record, record.times)
    targets = record.flattened
    return jnp.mean((preds - targets) ** 2)


def _reshape_state(flat: Array, template: Array) -> Array:
    return flat.reshape(template.shape)


def _dae_residual(
    simulator: Simulator,
    record: TrajectoryRecord,
    flat_state: Array,
    dflat_dt: Array,
) -> Array:
    """Return a scalar residual summarising DAE violations."""

    state = _reshape_state(flat_state, record.states[0])
    dstate = _reshape_state(dflat_dt, record.states[0])
    # Algebraic part: match currents between components and network.
    algebraic = simulator.network.forward(state)
    real_net, imag_net, real_cmp, imag_cmp = jnp.split(algebraic, 4, axis=-1)
    algebraic_res = (real_net - real_cmp) ** 2 + (imag_net - imag_cmp) ** 2
    algebraic_loss = jnp.mean(algebraic_res)

    # Differential part: compare neural derivative with component dynamics.
    diff_losses: List[Array] = []

    for bus_idx, (slot_sizes, dyn_row) in enumerate(zip(record.components, record.dynamic_mask)):
        for comp_idx, (n_states, is_dynamic) in enumerate(zip(slot_sizes, dyn_row)):
            if n_states == 0:
                continue
            comp = simulator.components[bus_idx][comp_idx]
            state_slice = state[bus_idx, comp_idx, :n_states]
            dstate_slice = dstate[bus_idx, comp_idx, :n_states]
            if not is_dynamic:
                continue
            voltage_slice = state[bus_idx, 0, -2:]

            def _voltage_fn(ts: Array, _v0: Array) -> Array:
                return jnp.broadcast_to(voltage_slice, (ts.shape[0], 2))

            rhs = comp.dynamics(float(0.0), state_slice, _voltage_fn)
            diff_losses.append(jnp.mean((dstate_slice - rhs) ** 2))
    diff_loss = jnp.sum(jnp.stack(diff_losses)) if diff_losses else 0.0
    return algebraic_loss + diff_loss


def _physics_informed_loss(
    model: TrajectoryModel,
    simulator: Simulator,
    record: TrajectoryRecord,
) -> Array:
    """PINN loss evaluated over all time stamps."""

    preds = _model_predictions(model, record, record.times)

    def _predict_single(time_scalar: float) -> Array:
        return model(jnp.asarray([time_scalar]))[0]

    def single_loss(flat_state, t):
        dflat_dt = jax.jacfwd(_predict_single)(t)
        return _dae_residual(simulator, record, flat_state, dflat_dt)

    residuals = jax.vmap(single_loss)(preds, record.times)
    return jnp.mean(residuals)


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------
def _optimise(
    params: eqx.Module,
    loss_fn: Callable[[eqx.Module], Array],
    *,
    epochs: int,
    lr: float,
) -> eqx.Module:
    opt = optax.adam(lr)
    opt_state = opt.init(eqx.filter(params, eqx.is_array))

    @eqx.filter_jit
    def step(params, opt_state):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state)
        params = eqx.apply_updates(params, updates)
        return params, opt_state, loss

    for epoch in range(1, epochs + 1):
        params, opt_state, loss = step(params, opt_state)
        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | loss = {float(loss):.6f}")
    return params


def fit_trajectory_model(
    simulator: Simulator,
    record: TrajectoryRecord,
    model_config: ModelConfig,
) -> Tuple[TrajectoryModel, TrajectoryModel]:
    """Return self-supervised and physics-informed variants of the model."""

    base_flat = record.states[0].reshape(-1)
    model = _build_model(
        model_config,
        base_flat,
        base_flat.size,
        float(record.times[-1]),
    )

    print("Training self-supervised trajectory regressor...")

    def _ss_loss(m: TrajectoryModel) -> Array:
        return _self_supervised_loss(m, record)

    model = _optimise(model, _ss_loss, epochs=model_config.self_supervised_epochs, lr=model_config.learning_rate)

    print("Refining with physics-informed (unsupervised) loss...")

    def _pi_loss(m: TrajectoryModel) -> Array:
        return _physics_informed_loss(m, simulator, record)

    phys_model = _optimise(
        model,
        _pi_loss,
        epochs=model_config.physics_epochs,
        lr=model_config.learning_rate,
    )
    return model, phys_model


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _plot_comparison(
    record: TrajectoryRecord,
    model: TrajectoryModel,
    phys_model: TrajectoryModel,
    generator_indices: Sequence[int],
) -> None:
    times = np.asarray(record.times)
    true_states = np.asarray(record.states)
    base_shape = record.states.shape
    ss_pred = _model_predictions(model, record, record.times).reshape(base_shape)
    pi_pred = _model_predictions(phys_model, record, record.times).reshape(base_shape)

    fig, axes = plt.subplots(len(generator_indices), 2, figsize=(12, 3 * len(generator_indices)))
    axes = np.atleast_2d(axes)

    for row, bus_idx in enumerate(generator_indices):
        omega_true = true_states[:, bus_idx, 0, 1]
        delta_true = true_states[:, bus_idx, 0, 0]
        axes[row, 0].plot(times, omega_true, label="Simulator")
        axes[row, 0].plot(times, ss_pred[:, bus_idx, 0, 1], linestyle="--", label="Self-supervised")
        axes[row, 0].plot(times, pi_pred[:, bus_idx, 0, 1], linestyle=":", label="Physics-informed")
        axes[row, 0].set_title(f"Bus {bus_idx} ω (rad/s)")
        axes[row, 0].set_xlabel("Time (s)")
        axes[row, 0].grid(True)

        axes[row, 1].plot(times, delta_true, label="Simulator")
        axes[row, 1].plot(times, ss_pred[:, bus_idx, 0, 0], linestyle="--", label="Self-supervised")
        axes[row, 1].plot(times, pi_pred[:, bus_idx, 0, 0], linestyle=":", label="Physics-informed")
        axes[row, 1].set_title(f"Bus {bus_idx} δ (rad)")
        axes[row, 1].set_xlabel("Time (s)")
        axes[row, 1].grid(True)

    axes[0, 0].legend(loc="upper right")
    axes[0, 1].legend(loc="upper right")
    fig.suptitle("Case 9 DAE trajectory learning")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    sim_cfg = SimulationConfig()
    model_cfg = ModelConfig()

    simulator, base_state, payload = _build_case9(sim_cfg)
    record = _simulate_reference(
        simulator,
        sim_cfg,
        base_state=base_state,
        load_indices=payload["load_indices"],
    )

    ss_model, pi_model = fit_trajectory_model(simulator, record, model_cfg)
    _plot_comparison(record, ss_model, pi_model, payload["generator_indices"])


if __name__ == "__main__":
    main()
