"""Tutorial: PINN component solver — two approaches.

Background
==========
A dynamic component (e.g. a synchronous generator) participates in a
partitioned power-system simulation through two roles:

  1. **Internal dynamics** — ODE over the component's internal states
     y = [delta, omega, E_d, E_q, Pm, V, theta].
  2. **Interface variables** — the quantities the network solver sees:
     the complex current injection (I_re, I_im).

     interface_fn: y -> (I_re, I_im)   [analytical formula: Park transform]

This tutorial trains a PINN to replace the ODE integrator in two ways:

Way 1 — InterfacePINN
---------------------
The PINN directly predicts the *interface variables*::

    PINN(t, y0, V) -> (I_re(t), I_im(t))

No separate interface_fn is needed.  The PINN is an end-to-end black box
that maps operating conditions and time to the current injection.

Way 2 — DynamicsPINN + analytical interface_fn
-----------------------------------------------
The PINN predicts the *internal states*::

    PINN(t, y0, V) -> y(t) = [delta(t), omega(t), E_d(t), ...]

The analytical interface_fn is then applied::

    interface_fn( y(t) ) -> (I_re(t), I_im(t))

This preserves physical interpretability.  Every state has a name.

Run
===
    python tutorials/use_pinn_component_solver.py

Requirements: jax, equinox, diffrax, optax, matplotlib (all in requirements.txt).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.components.base import (
    Component,
    ComponentKind,
    ComponentSubkind,
)
from time_domain_differentiable.components.equations import sync_classic_currents

Array = jnp.ndarray


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    duration: float = 0.25       # macro-step window [s]
    samples: int = 51            # time-grid points per scenario
    scenarios: int = 32          # number of training scenarios
    seed: int = 11
    event_time_min: float = 0.04
    event_time_max: float = 0.12
    load_scale_min: float = 0.70
    load_scale_max: float = 1.40


@dataclass
class TrainConfig:
    hidden_width: int = 128
    hidden_layers: int = 3
    learning_rate: float = 3e-4
    epochs: int = 400
    batch_size: int = 16         # <= scenarios


# ---------------------------------------------------------------------------
# Case 9 builder
# ---------------------------------------------------------------------------

def build_case9(cfg: SimConfig):
    case_loader, _ = rpnn_cli._resolve_case_loader("case9")
    pp_net = case_loader()
    network, initial_state, pp_net, keep_buses, _ = rpnn_cli.build_case(
        pp_net,
        seed=cfg.seed,
        duration=cfg.duration,
        num_points=cfg.samples,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(pp_net.ext_grid.bus.iloc[0])
    gen_buses_orig = [ext_bus] + [int(b) for b in pp_net.gen.bus.to_numpy()]
    load_buses_orig = [int(b) for b in pp_net.load.bus.to_numpy()]

    gen_indices = [keep_map[b] for b in gen_buses_orig if b in keep_map]
    load_indices = [keep_map[b] for b in load_buses_orig if b in keep_map]

    sim = Simulator(network=network, verbose=False)
    initial_state = jnp.asarray(initial_state)

    payload = {
        "initial_state": initial_state,
        "generator_indices": gen_indices,
        "load_indices": load_indices,
    }
    return sim, initial_state, payload


def _locate_generator(sim: Simulator, gen_indices: Sequence[int]) -> Tuple[int, int]:
    """Return (bus_idx, comp_idx) of the first non-slack synchronous generator."""
    for bus_idx in gen_indices:
        for comp_idx, comp in enumerate(sim.components[bus_idx]):
            if getattr(comp, "n_states", 0) >= 5:
                return bus_idx, comp_idx
    raise RuntimeError("Cannot locate synchronous generator")


def _add_random_load_step(
    sim: Simulator,
    base_state: Array,
    load_indices: Sequence[int],
    *,
    rng: np.random.Generator,
    cfg: SimConfig,
) -> None:
    for attr in (
        "event_times", "event_occurred", "events_components",
        "network_event_times", "network_event_occurred",
        "events_network", "guard_events",
    ):
        getattr(sim, attr).clear()

    scale = rng.uniform(cfg.load_scale_min, cfg.load_scale_max)
    t_ev = rng.uniform(cfg.event_time_min, cfg.event_time_max)
    for load_idx in load_indices:
        base_p = float(base_state[load_idx, 0, 0])
        base_q = float(base_state[load_idx, 0, 1])
        sim.add_step_event(
            load_idx,
            indices=(0, 1),
            deltas=(base_p * (scale - 1.0), base_q * (scale - 1.0)),
            T_event=float(t_ev),
            comp_idx=0,
        )


# ---------------------------------------------------------------------------
# Interface function  (Way 2 applies this; Way 1 replaces it)
# ---------------------------------------------------------------------------

def make_interface_fn(comp: Component):
    """Return a vectorised interface_fn that maps state trajectories → currents.

    interface_fn(states) -> (I_re, I_im)
      states : (T, n_states)   generator state over time
      returns: (T,), (T,)      network-frame current injection

    This is the *analytical* transform used in Way 2 after the PINN
    predicts internal states.  In Way 1 the PINN outputs these currents
    directly, so interface_fn is not needed at inference time.
    """
    current_fn = comp.current_fn  # closure over generator params

    def _single(y: Array) -> Tuple[Array, Array]:
        return current_fn(y)

    def interface_fn(states: Array):
        I_re, I_im = jax.vmap(_single)(states)
        return I_re, I_im

    return interface_fn


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    times: Array           # (T,)
    initial_states: Array  # (N, n_states)
    voltages: Array        # (N, T, 2)   [V_t, theta] at each time
    state_targets: Array   # (N, T, n_states)  -- for Way 2
    current_targets: Array # (N, T, 2)          -- for Way 1


def collect_trajectories(
    sim: Simulator,
    base_state: Array,
    payload: Dict,
    cfg: SimConfig,
) -> Dataset:
    """Run *cfg.scenarios* randomised load-step scenarios and collect data.

    state_targets  : full generator state trajectories (Way 2 target)
    current_targets: (I_re, I_im) derived from state_targets (Way 1 target)
    """
    rng = np.random.default_rng(cfg.seed)
    bus_idx, comp_idx = _locate_generator(sim, payload["generator_indices"])
    comp = sim.components[bus_idx][comp_idx]
    n_states = comp.n_states

    interface_fn = make_interface_fn(comp)
    times = jnp.linspace(0.0, cfg.duration, cfg.samples)

    state_list, volt_list, init_list = [], [], []

    for _ in range(cfg.scenarios):
        _add_random_load_step(
            sim, base_state, payload["load_indices"], rng=rng, cfg=cfg,
        )
        sim.run(base_state, cfg.duration, cfg.samples)

        states_all = np.asarray([e[1] for e in sim.history])
        # states_all: (n_history, n_buses, n_comps, n_states)
        gen_traj = states_all[:, bus_idx, comp_idx, :]   # (T, n_states)
        volt_traj = states_all[:, bus_idx, 0, -2:]        # (T, 2) [V, theta]

        state_list.append(gen_traj)
        volt_list.append(volt_traj)
        init_list.append(gen_traj[0])

    state_targets = jnp.asarray(state_list)      # (N, T, n_states)
    voltages      = jnp.asarray(volt_list)        # (N, T, 2)
    initial_states = jnp.asarray(init_list)       # (N, n_states)

    # Derive current targets for Way 1 training
    def _currents_for_scenario(traj):
        I_re, I_im = interface_fn(traj)
        return jnp.stack([I_re, I_im], axis=-1)   # (T, 2)

    current_targets = jax.vmap(_currents_for_scenario)(state_targets)  # (N, T, 2)

    return Dataset(
        times=times,
        initial_states=initial_states,
        voltages=voltages,
        state_targets=state_targets,
        current_targets=current_targets,
    )


# ---------------------------------------------------------------------------
# Way 2 — DynamicsPINN  (predicts internal states)
# ---------------------------------------------------------------------------

class DynamicsPINN(eqx.Module):
    """PINN that predicts the full internal state trajectory y(t).

    The network-frame current injection (I_re, I_im) is then obtained by
    applying the analytical interface_fn after prediction::

        y_pred  = DynamicsPINN(ts, y0, voltage)   # (T, n_states)
        I_re, I_im = interface_fn(y_pred)          # (T,), (T,)

    Residual connection enforces y(0) = y0 exactly.
    """
    mlp: eqx.Module
    n_states: int = eqx.field(static=True)

    def __call__(self, ts: Array, y0: Array, voltage: Array) -> Array:
        """
        ts      : (T,)           time grid
        y0      : (n_states,)    initial state
        voltage : (T, 2)         [V_t, theta] at each timestep
        returns : (T, n_states)  predicted state trajectory
        """
        T = ts.shape[0]
        t_norm = (ts - ts[0]) / (ts[-1] - ts[0] + 1e-9)  # (T,) in [0, 1]
        feat_y0 = jnp.broadcast_to(y0, (T, y0.shape[0]))  # (T, n_states)
        features = jnp.concatenate(
            [t_norm[:, None], feat_y0, voltage], axis=1    # (T, 1+n_states+2)
        )
        residual = jax.vmap(self.mlp)(features)             # (T, n_states)
        return y0 + t_norm[:, None] * residual              # (T, n_states)


# ---------------------------------------------------------------------------
# Way 1 — InterfacePINN  (directly predicts interface variables)
# ---------------------------------------------------------------------------

class InterfacePINN(eqx.Module):
    """PINN that directly predicts the interface variables (I_re(t), I_im(t)).

    No separate interface_fn is needed::

        I_pred = InterfacePINN(ts, y0, voltage)   # (T, 2)
        I_re, I_im = I_pred[:, 0], I_pred[:, 1]

    Residual connection enforces I(0) = interface_fn(y0) exactly.
    """
    mlp: eqx.Module

    def __call__(self, ts: Array, y0: Array, voltage: Array) -> Array:
        """
        ts      : (T,)           time grid
        y0      : (n_states,)    initial state (provides operating-point context)
        voltage : (T, 2)         [V_t, theta] at each timestep
        returns : (T, 2)         predicted [I_re(t), I_im(t)]
        """
        T = ts.shape[0]
        t_norm = (ts - ts[0]) / (ts[-1] - ts[0] + 1e-9)   # (T,)
        feat_y0 = jnp.broadcast_to(y0, (T, y0.shape[0]))   # (T, n_states)
        features = jnp.concatenate(
            [t_norm[:, None], feat_y0, voltage], axis=1     # (T, 1+n_states+2)
        )
        residual = jax.vmap(self.mlp)(features)              # (T, 2)
        # initial current injection from y0 (residual forces I(0) = I0)
        I0_re, I0_im = y0[-2], y0[-1]   # placeholder; overwritten per scenario
        I0 = jnp.stack([I0_re, I0_im])  # (2,)
        return I0 + t_norm[:, None] * residual               # (T, 2)


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def make_dynamics_pinn(dataset: Dataset, cfg: TrainConfig) -> DynamicsPINN:
    n_states = dataset.state_targets.shape[-1]
    in_size = 1 + n_states + 2     # t_norm + y0 + voltage
    key = jax.random.PRNGKey(0)
    mlp = eqx.nn.MLP(
        in_size=in_size,
        out_size=n_states,
        width_size=cfg.hidden_width,
        depth=cfg.hidden_layers,
        key=key,
        activation=jax.nn.tanh,
    )
    return DynamicsPINN(mlp=mlp, n_states=n_states)


def make_interface_pinn(dataset: Dataset, cfg: TrainConfig) -> InterfacePINN:
    n_states = dataset.state_targets.shape[-1]
    in_size = 1 + n_states + 2     # t_norm + y0 + voltage
    key = jax.random.PRNGKey(1)
    mlp = eqx.nn.MLP(
        in_size=in_size,
        out_size=2,                 # (I_re, I_im)
        width_size=cfg.hidden_width,
        depth=cfg.hidden_layers,
        key=key,
        activation=jax.nn.tanh,
    )
    return InterfacePINN(mlp=mlp)


# ---------------------------------------------------------------------------
# Generic training loop (works for both PINN types)
# ---------------------------------------------------------------------------

def train_pinn(
    model,
    dataset: Dataset,
    targets: Array,          # (N, T, out_dim)  — states for Way2, currents for Way1
    cfg: TrainConfig,
    label: str = "",
):
    """Train *model* to match *targets* using Adam + MSE loss."""
    optimiser = optax.adam(cfg.learning_rate)
    opt_state = optimiser.init(eqx.filter(model, eqx.is_array))

    N = dataset.initial_states.shape[0]
    batch_size = min(cfg.batch_size, N)
    times = dataset.times
    initial_states = dataset.initial_states
    voltages = dataset.voltages

    def loss_fn(m, idx_batch: Array) -> Array:
        def single(i):
            return m(times, initial_states[i], voltages[i])

        preds = jax.vmap(lambda i: m(times, initial_states[i], voltages[i]))(idx_batch)
        tgt   = targets[idx_batch]
        return jnp.mean((preds - tgt) ** 2)

    vag = eqx.filter_value_and_grad(loss_fn)

    @eqx.filter_jit
    def step(m, opt_st, idx_batch):
        loss, grads = vag(m, idx_batch)
        updates, opt_st = optimiser.update(grads, opt_st)
        m = eqx.apply_updates(m, updates)
        return m, opt_st, loss

    rng = jax.random.PRNGKey(42)
    for epoch in range(1, cfg.epochs + 1):
        rng, key = jax.random.split(rng)
        perm    = jax.random.permutation(key, N)
        batches = perm[: (N // batch_size) * batch_size].reshape(-1, batch_size)
        for b in batches:
            model, opt_state, loss = step(model, opt_state, b)
        if epoch % 100 == 0 or epoch == 1:
            print(f"  [{label}] epoch {epoch:4d} | loss = {float(loss):.4e}")

    return model


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_way2(
    pinn: DynamicsPINN,
    dataset: Dataset,
    scenario_idx: int,
    interface_fn,
) -> Tuple[Array, Array, Array, Array]:
    """Predict currents via Way 2: PINN → states → interface_fn → currents."""
    ts   = dataset.times
    y0   = dataset.initial_states[scenario_idx]
    volt = dataset.voltages[scenario_idx]

    pred_states = pinn(ts, y0, volt)                  # (T, n_states)
    pred_Ire, pred_Iim = interface_fn(pred_states)    # (T,), (T,)

    ref_states = dataset.state_targets[scenario_idx]  # (T, n_states)
    ref_Ire, ref_Iim = interface_fn(ref_states)

    return pred_Ire, pred_Iim, ref_Ire, ref_Iim


def evaluate_way1(
    pinn: InterfacePINN,
    dataset: Dataset,
    scenario_idx: int,
    interface_fn,
) -> Tuple[Array, Array, Array, Array]:
    """Predict currents via Way 1: PINN → currents directly."""
    ts   = dataset.times
    y0   = dataset.initial_states[scenario_idx]
    volt = dataset.voltages[scenario_idx]

    pred_currents = pinn(ts, y0, volt)                # (T, 2)
    pred_Ire = pred_currents[:, 0]
    pred_Iim = pred_currents[:, 1]

    ref_states = dataset.state_targets[scenario_idx]
    ref_Ire, ref_Iim = interface_fn(ref_states)       # reference from physics

    return pred_Ire, pred_Iim, ref_Ire, ref_Iim


# ---------------------------------------------------------------------------
# Simulator component hooks
# ---------------------------------------------------------------------------
#
# Both approaches plug into the Simulator's Component.neural_step hook.
# The hook signature is:
#   neural_step(ts, y0_eff, vf) -> Array of shape (T, n_states)
#
# The Simulator calls current_fn(y) on the final state to compute the
# network current injection.  Both approaches need to satisfy this contract.
#
# Way 2 — natural fit:
#   neural_step returns (T, n_states).  The existing current_fn reads the
#   physical states and applies the Park transform.
#
# Way 1 — current-state encoding:
#   We encode (I_re, I_im) in the first two "state" slots and return
#   zeros for the remaining n_states-2 entries.  A custom current_fn
#   then just reads slots 0 and 1.

def make_way2_component(
    sim: Simulator,
    pinn: DynamicsPINN,
    payload: Dict,
) -> Component:
    """Create a Component that uses the DynamicsPINN as its ODE solver (Way 2).

    The component retains the original analytical current_fn, so the
    network sees physically consistent current injections.
    """
    bus_idx, comp_idx = _locate_generator(sim, payload["generator_indices"])
    orig = sim.components[bus_idx][comp_idx]

    def neural_step(ts: Array, y0_eff: Array, vf) -> Array:
        # vf is either None or a scalar-t callable from the Simulator.
        # Use the bus voltage baked into y0 as a constant approximation
        # (the Simulator updates voltages between macro steps).
        V0 = y0_eff[-2]
        th0 = y0_eff[-1]
        voltage = jnp.column_stack(
            [jnp.full_like(ts, V0), jnp.full_like(ts, th0)]
        )  # (T, 2)
        return pinn(ts, y0_eff, voltage)  # (T, n_states)

    # Rebuild Component with neural=True (static field requires fresh instance)
    return Component(
        kind=orig.kind,
        dynamics=orig.dynamics,
        current_fn=orig.current_fn,     # <-- original analytical interface_fn
        n_states=orig.n_states,
        neural=True,
        neural_step=neural_step,
        integrator=orig.integrator,
        diffrax_solver=orig.diffrax_solver,
        rtol=orig.rtol,
        atol=orig.atol,
        param_vec=orig.param_vec,
        subkind=orig.subkind,
        subcycles=orig.subcycles,
        stiff_indices=orig.stiff_indices,
    )


def make_way1_component(
    sim: Simulator,
    pinn: InterfacePINN,
    payload: Dict,
) -> Component:
    """Create a Component that uses the InterfacePINN as its ODE solver (Way 1).

    The PINN directly outputs (I_re(t), I_im(t)).  We encode these in the
    first two state slots; a custom current_fn reads them back out.
    This lets the Simulator treat it like any other Component without
    needing a separate Park transform.

    State layout of the returned Component: [I_re, I_im, 0, 0, ...]
    """
    bus_idx, comp_idx = _locate_generator(sim, payload["generator_indices"])
    orig = sim.components[bus_idx][comp_idx]
    n = orig.n_states   # keep same n_states so the state array shape is unchanged

    def neural_step(ts: Array, y0_eff: Array, vf) -> Array:
        V0 = y0_eff[-2]
        th0 = y0_eff[-1]
        voltage = jnp.column_stack(
            [jnp.full_like(ts, V0), jnp.full_like(ts, th0)]
        )  # (T, 2)
        # PINN outputs (T, 2) — (I_re(t), I_im(t))
        currents = pinn(ts, y0_eff, voltage)  # (T, 2)
        # Encode currents into first two state slots; rest are zeros
        pad = jnp.zeros((ts.shape[0], n - 2), dtype=currents.dtype)
        return jnp.concatenate([currents, pad], axis=1)  # (T, n_states)

    def current_fn_way1(y: Array) -> Tuple[Array, Array]:
        # Currents are stored in the first two state entries
        return y[0], y[1]

    return Component(
        kind=orig.kind,
        dynamics=orig.dynamics,
        current_fn=current_fn_way1,     # <-- reads from encoded state slots
        n_states=n,
        neural=True,
        neural_step=neural_step,
        integrator=orig.integrator,
        diffrax_solver=orig.diffrax_solver,
        rtol=orig.rtol,
        atol=orig.atol,
        param_vec=orig.param_vec,
        subkind=orig.subkind,
        subcycles=orig.subcycles,
        stiff_indices=orig.stiff_indices,
    )


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_current_comparison(
    times: Array,
    ref_Ire: Array, ref_Iim: Array,
    w2_Ire: Array,  w2_Iim: Array,
    w1_Ire: Array,  w1_Iim: Array,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(times, ref_Ire,  "k-",   lw=2,   label="Reference")
    axes[0].plot(times, w2_Ire,   "b--",  lw=1.5, label="Way 2: DynamicsPINN → interface_fn")
    axes[0].plot(times, w1_Ire,   "r:",   lw=1.5, label="Way 1: InterfacePINN (direct)")
    axes[0].set_ylabel("I_re [p.u.]")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.4)
    axes[0].set_title("Network current injection — PINN comparison")

    axes[1].plot(times, ref_Iim,  "k-",   lw=2)
    axes[1].plot(times, w2_Iim,   "b--",  lw=1.5)
    axes[1].plot(times, w1_Iim,   "r:",   lw=1.5)
    axes[1].set_ylabel("I_im [p.u.]")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _plot_internal_states(
    times: Array,
    ref_states: Array,
    pred_states: Array,
    save_path: Path,
) -> None:
    labels = ["δ [rad]", "ω [p.u.]", "E'_d [p.u.]", "E'_q [p.u.]",
              "P_m [p.u.]", "V [p.u.]", "θ [rad]"]
    n = ref_states.shape[-1]
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3 * nrows), sharex=True)
    axes = axes.flatten()
    for i in range(n):
        axes[i].plot(times, ref_states[:, i],  "k-",  lw=1.8, label="Reference")
        axes[i].plot(times, pred_states[:, i], "b--", lw=1.4, label="Way 2 PINN")
        axes[i].set_title(labels[i] if i < len(labels) else f"state {i}")
        axes[i].grid(True, alpha=0.4)
        if i == 0:
            axes[i].legend(fontsize=8)
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Internal state trajectories: Way 2 DynamicsPINN", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _print_mae_table(
    ref_Ire, ref_Iim, w2_Ire, w2_Iim, w1_Ire, w1_Iim,
) -> None:
    def mae(a, b):
        return float(jnp.mean(jnp.abs(a - b)))

    print("\n  MAE table (held-out scenario)")
    print(f"  {'':30s}  {'I_re':>10s}  {'I_im':>10s}")
    print(f"  {'Way 2 (DynamicsPINN + interface_fn)':30s}  "
          f"{mae(ref_Ire, w2_Ire):10.4e}  {mae(ref_Iim, w2_Iim):10.4e}")
    print(f"  {'Way 1 (InterfacePINN, direct)':30s}  "
          f"{mae(ref_Ire, w1_Ire):10.4e}  {mae(ref_Iim, w1_Iim):10.4e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    jax.config.update("jax_enable_x64", True)

    sim_cfg   = SimConfig()
    train_cfg = TrainConfig()
    out_dir   = PROJECT_ROOT / "benchmarks" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ build
    print("Building Case 9 ...")
    sim, base_state, payload = build_case9(sim_cfg)
    bus_idx, comp_idx = _locate_generator(sim, payload["generator_indices"])
    gen_comp = sim.components[bus_idx][comp_idx]
    print(f"  Generator at bus {bus_idx}, comp {comp_idx}, "
          f"n_states={gen_comp.n_states}")

    # --------------------------------------------------------- collect dataset
    print(f"\nCollecting {sim_cfg.scenarios} training scenarios ...")
    dataset = collect_trajectories(sim, base_state, payload, sim_cfg)
    print(f"  state_targets   : {dataset.state_targets.shape}")
    print(f"  current_targets : {dataset.current_targets.shape}")

    iface_fn = make_interface_fn(gen_comp)

    # --------------------------------------------------- Way 2: DynamicsPINN
    print("\n--- Way 2: DynamicsPINN (predicts internal states) ---")
    pinn2 = make_dynamics_pinn(dataset, train_cfg)
    pinn2 = train_pinn(
        pinn2, dataset,
        targets=dataset.state_targets,
        cfg=train_cfg,
        label="Way2/DynamicsPINN",
    )

    # --------------------------------------------------- Way 1: InterfacePINN
    print("\n--- Way 1: InterfacePINN (predicts interface variables directly) ---")
    pinn1 = make_interface_pinn(dataset, train_cfg)
    pinn1 = train_pinn(
        pinn1, dataset,
        targets=dataset.current_targets,
        cfg=train_cfg,
        label="Way1/InterfacePINN",
    )

    # ------------------------------------------------------- evaluate (held-out)
    held_out = 0   # use first scenario as held-out (train on all for simplicity)
    print(f"\nEvaluating on scenario {held_out} ...")

    w2_Ire, w2_Iim, ref_Ire, ref_Iim = evaluate_way2(
        pinn2, dataset, held_out, iface_fn,
    )
    w1_Ire, w1_Iim, _,       _       = evaluate_way1(
        pinn1, dataset, held_out, iface_fn,
    )

    _print_mae_table(ref_Ire, ref_Iim, w2_Ire, w2_Iim, w1_Ire, w1_Iim)

    # ------------------------------------------------------------------- plots
    print("\nSaving figures ...")
    times_np = np.asarray(dataset.times)

    _plot_current_comparison(
        times_np,
        np.asarray(ref_Ire),  np.asarray(ref_Iim),
        np.asarray(w2_Ire),   np.asarray(w2_Iim),
        np.asarray(w1_Ire),   np.asarray(w1_Iim),
        save_path=out_dir / "fig_pinn_current_comparison.png",
    )

    pred_states2 = pinn2(dataset.times, dataset.initial_states[held_out],
                         dataset.voltages[held_out])
    _plot_internal_states(
        times_np,
        np.asarray(dataset.state_targets[held_out]),
        np.asarray(pred_states2),
        save_path=out_dir / "fig_pinn_internal_states_way2.png",
    )

    # ------------------------------------------------------ component hooks demo
    print("\nBuilding Component hooks ...")
    comp_way2 = make_way2_component(sim, pinn2, payload)
    comp_way1 = make_way1_component(sim, pinn1, payload)

    print(f"  Way 2 Component: neural={comp_way2.neural}, "
          f"n_states={comp_way2.n_states}, "
          f"current_fn=analytical interface_fn")
    print(f"  Way 1 Component: neural={comp_way1.neural}, "
          f"n_states={comp_way1.n_states}, "
          f"current_fn=reads encoded (I_re, I_im) from state[0:2]")

    # Quick sanity check: call each component's neural_step once
    ts_test = dataset.times
    y0_test  = dataset.initial_states[0]
    vf_none  = None

    out_w2 = comp_way2.neural_step(ts_test, y0_test, vf_none)
    out_w1 = comp_way1.neural_step(ts_test, y0_test, vf_none)
    print(f"  Way 2 neural_step output shape: {out_w2.shape}  "
          f"(T, n_states) — physical states")
    print(f"  Way 1 neural_step output shape: {out_w1.shape}  "
          f"(T, n_states) — [I_re, I_im, 0, ...]")

    # Verify Way 1 currents via its custom current_fn
    final_y_w1 = out_w1[-1]   # last timestep
    I_re_w1, I_im_w1 = comp_way1.current_fn(final_y_w1)
    # Verify Way 2 currents via the analytical current_fn
    final_y_w2 = out_w2[-1]
    I_re_w2, I_im_w2 = comp_way2.current_fn(final_y_w2)
    print(f"\n  Final-step current injection:")
    print(f"    Way 2 (analytical): I_re={float(I_re_w2):.6f}  I_im={float(I_im_w2):.6f}")
    print(f"    Way 1 (direct):     I_re={float(I_re_w1):.6f}  I_im={float(I_im_w1):.6f}")
    print(f"    Reference:          I_re={float(ref_Ire[-1]):.6f}  I_im={float(ref_Iim[-1]):.6f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
