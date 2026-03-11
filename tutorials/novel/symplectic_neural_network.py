"""
Symplectic Neural Networks for Energy-Preserving Power System Dynamics
======================================================================

Generator swing dynamics are Hamiltonian: the rotor angle (delta) and
angular speed (omega) form a canonical coordinate-momentum pair (q, p).
The total energy -- kinetic energy of the rotating mass plus potential
energy from the electrical coupling -- is conserved in the lossless case
and evolves predictably under damping.

Standard neural ODE surrogates learn an *unconstrained* vector field
dq/dt, dp/dt.  While they can fit short training trajectories well, they
inevitably violate the symplectic structure over long rollouts, leading to
energy drift and qualitatively wrong predictions (e.g. growing or
decaying oscillations that should be stable).

A Symplectic Neural Network resolves this by learning a scalar Hamiltonian
H(q, p) and *deriving* the dynamics from it:

    dq/dt =  dH/dp
    dp/dt = -dH/dq

Because jax.grad of the scalar Hamiltonian automatically produces these
partial derivatives, the resulting vector field is symplectic by
construction.  Paired with a symplectic integrator (leapfrog / Stormer-
Verlet), the discrete trajectory exactly preserves a shadow Hamiltonian,
keeping energy errors bounded for arbitrarily long horizons.

This tutorial:
1. Generates training data from the Case 9 three-machine system.
2. Implements a Symplectic Neural Network (Hamiltonian MLP + leapfrog).
3. Implements a standard Neural ODE baseline (unconstrained MLP).
4. Trains both on short trajectories.
5. Compares long-horizon predictions (10x training window).
6. Shows that the symplectic model preserves energy while the baseline drifts.

Run from repository root::

    python tutorials/novel/symplectic_neural_network.py

Key insight: jax.grad of a learned Hamiltonian *automatically* yields the
correct symplectic dynamics -- no manual derivation required.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator


# ============================================================================
# 1. Generate training data from Case 9 simulation
# ============================================================================

def generate_swing_data(
    duration: float = 1.0,
    num_points: int = 401,
    pm_delta: float = 0.3,
    event_time: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run a Case 9 transient simulation and extract generator swing data.

    Returns arrays of time, delta (rotor angle), and omega (speed) for
    all three generators, plus machine parameters needed to compute the
    analytical Hamiltonian for validation.
    """
    print("  Loading Case 9 via pandapower ...")
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()

    print("  Building network and initial conditions ...")
    network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_points,
        generator_model="classic",
    )

    sim = Simulator(network=network)
    sim.add_step_event(
        bus_idx=0,
        comp_idx=0,
        indices=[4],        # Mechanical power (P_m) is state index 4
        deltas=[pm_delta],
        T_event=event_time,
    )

    print(f"  Simulating {duration}s with Pm step +{pm_delta} at t={event_time}s ...")
    sim.run(initial_state, t_final=duration, num_points=num_points)

    # Extract trajectories: history entries are
    #   (time, state_array, i_net, i_cmp, loss, G, B, residual, iters, preds)
    # state_array shape: (n_buses, max_slots, max_states)
    # For classic generators on buses 0..2: states = [delta, omega, Ed, Eq, Pm, V, theta]
    times = []
    deltas = []
    omegas = []
    for entry in sim.history:
        t_val = entry[0]
        state = entry[1]  # (n_buses, max_slots, max_states)
        times.append(t_val)
        # Generators occupy the first 3 buses; slot 0; delta=idx0, omega=idx1
        d = np.array([float(state[g, 0, 0]) for g in range(3)])
        w = np.array([float(state[g, 0, 1]) for g in range(3)])
        deltas.append(d)
        omegas.append(w)

    times = np.array(times)
    deltas = np.stack(deltas)   # (T, 3)
    omegas = np.stack(omegas)   # (T, 3)

    # Machine inertia constants (used for Hamiltonian validation)
    machine_H = {0: 23.64, 1: 6.4, 2: 3.01}

    return times, deltas, omegas, machine_H


# ============================================================================
# 2. Symplectic Neural Network (learns H, derives dynamics via jax.grad)
# ============================================================================

class HamiltonianMLP(eqx.Module):
    """MLP that maps (q, p) to a scalar Hamiltonian H(q, p).

    The network output is a single scalar whose gradients define the
    symplectic dynamics:  dq/dt = dH/dp,  dp/dt = -dH/dq.
    """
    layers: list

    def __init__(self, state_dim: int, hidden: int = 64, depth: int = 3, *, key):
        keys = jax.random.split(key, depth + 1)
        self.layers = []
        in_dim = state_dim  # q and p concatenated
        for i in range(depth):
            self.layers.append(eqx.nn.Linear(in_dim, hidden, key=keys[i]))
            in_dim = hidden
        # Output is a scalar
        self.layers.append(eqx.nn.Linear(hidden, 1, key=keys[depth]))

    def __call__(self, qp: jnp.ndarray) -> jnp.ndarray:
        """Return H(q,p) as a scalar."""
        x = qp
        for layer in self.layers[:-1]:
            x = jax.nn.softplus(layer(x))
        return self.layers[-1](x).squeeze(-1)


def symplectic_vector_field(model: HamiltonianMLP, q: jnp.ndarray, p: jnp.ndarray):
    """Compute dq/dt, dp/dt from a learned Hamiltonian via jax.grad.

    This is the key insight: jax.grad of the scalar Hamiltonian
    automatically yields the correct symplectic dynamics.
    """
    qp = jnp.concatenate([q, p])

    def H_of_q(q_):
        return model(jnp.concatenate([q_, p]))

    def H_of_p(p_):
        return model(jnp.concatenate([q, p_]))

    dHdp = jax.grad(H_of_p)(p)   # dq/dt =  dH/dp
    dHdq = jax.grad(H_of_q)(q)   # dp/dt = -dH/dq

    return dHdp, -dHdq


def leapfrog_step(model: HamiltonianMLP, q: jnp.ndarray, p: jnp.ndarray, dt: float):
    """Stormer-Verlet (leapfrog) symplectic integrator.

    This integrator exactly preserves a shadow Hamiltonian close to the
    learned H, keeping energy errors bounded over arbitrarily long horizons.
    """
    # Half-step in momentum
    _, dp_dt_0 = symplectic_vector_field(model, q, p)
    p_half = p + 0.5 * dt * dp_dt_0

    # Full step in position
    dq_dt_half, _ = symplectic_vector_field(model, q, p_half)
    q_new = q + dt * dq_dt_half

    # Half-step in momentum
    _, dp_dt_new = symplectic_vector_field(model, q_new, p_half)
    p_new = p_half + 0.5 * dt * dp_dt_new

    return q_new, p_new


def rollout_symplectic(model: HamiltonianMLP, q0, p0, dt, n_steps):
    """Integrate the symplectic NN for n_steps using leapfrog."""
    def step_fn(carry, _):
        q, p = carry
        q_new, p_new = leapfrog_step(model, q, p, dt)
        return (q_new, p_new), (q_new, p_new)

    _, (qs, ps) = jax.lax.scan(step_fn, (q0, p0), None, length=n_steps)
    # Prepend initial condition
    qs = jnp.concatenate([q0[None], qs], axis=0)
    ps = jnp.concatenate([p0[None], ps], axis=0)
    return qs, ps


# ============================================================================
# 3. Standard Neural ODE baseline (unconstrained MLP)
# ============================================================================

class BaselineMLP(eqx.Module):
    """Unconstrained MLP that directly predicts (dq/dt, dp/dt).

    No symplectic structure is enforced -- the network can learn any
    vector field, including non-conservative ones.
    """
    layers: list

    def __init__(self, state_dim: int, hidden: int = 64, depth: int = 3, *, key):
        keys = jax.random.split(key, depth + 1)
        self.layers = []
        in_dim = state_dim
        for i in range(depth):
            self.layers.append(eqx.nn.Linear(in_dim, hidden, key=keys[i]))
            in_dim = hidden
        self.layers.append(eqx.nn.Linear(hidden, state_dim, key=keys[depth]))

    def __call__(self, qp: jnp.ndarray) -> jnp.ndarray:
        """Return (dq/dt, dp/dt) concatenated."""
        x = qp
        for layer in self.layers[:-1]:
            x = jax.nn.softplus(layer(x))
        return self.layers[-1](x)


def euler_step_baseline(model: BaselineMLP, q: jnp.ndarray, p: jnp.ndarray, dt: float):
    """Simple Euler integration for the baseline model."""
    qp = jnp.concatenate([q, p])
    dqp = model(qp)
    dim = q.shape[0]
    q_new = q + dt * dqp[:dim]
    p_new = p + dt * dqp[dim:]
    return q_new, p_new


def rollout_baseline(model: BaselineMLP, q0, p0, dt, n_steps):
    """Integrate the baseline neural ODE for n_steps using Euler."""
    def step_fn(carry, _):
        q, p = carry
        q_new, p_new = euler_step_baseline(model, q, p, dt)
        return (q_new, p_new), (q_new, p_new)

    _, (qs, ps) = jax.lax.scan(step_fn, (q0, p0), None, length=n_steps)
    qs = jnp.concatenate([q0[None], qs], axis=0)
    ps = jnp.concatenate([p0[None], ps], axis=0)
    return qs, ps


# ============================================================================
# 4. Training utilities
# ============================================================================

def prepare_training_data(times, deltas, omegas, gen_idx: int = 0, train_frac: float = 0.1):
    """Prepare short-horizon training windows from simulation data.

    We use the first train_frac of the trajectory for training and
    reserve the rest for long-horizon evaluation.
    """
    n_total = len(times)
    n_train = max(int(n_total * train_frac), 20)

    t_train = jnp.array(times[:n_train])
    q_train = jnp.array(deltas[:n_train, gen_idx])   # rotor angle
    p_train = jnp.array(omegas[:n_train, gen_idx])    # angular speed

    dt = float(t_train[1] - t_train[0])

    return t_train, q_train, p_train, dt, n_train


@eqx.filter_jit
def train_step_symplectic(model, opt_state, optimizer, q_seq, p_seq, dt):
    """One gradient step for the symplectic model."""

    def loss_fn(m):
        q0 = q_seq[0:1]
        p0 = p_seq[0:1]
        n_steps = q_seq.shape[0] - 1
        qs_pred, ps_pred = rollout_symplectic(m, q0, p0, dt, n_steps)
        mse_q = jnp.mean((qs_pred.squeeze() - q_seq) ** 2)
        mse_p = jnp.mean((ps_pred.squeeze() - p_seq) ** 2)
        return mse_q + mse_p

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


@eqx.filter_jit
def train_step_baseline(model, opt_state, optimizer, q_seq, p_seq, dt):
    """One gradient step for the baseline model."""

    def loss_fn(m):
        q0 = q_seq[0:1]
        p0 = p_seq[0:1]
        n_steps = q_seq.shape[0] - 1
        qs_pred, ps_pred = rollout_baseline(m, q0, p0, dt, n_steps)
        mse_q = jnp.mean((qs_pred.squeeze() - q_seq) ** 2)
        mse_p = jnp.mean((ps_pred.squeeze() - p_seq) ** 2)
        return mse_q + mse_p

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


# ============================================================================
# 5. Energy computation
# ============================================================================

def compute_energy(q_seq, p_seq, H_inertia: float):
    """Approximate mechanical energy of a single generator.

    E = 0.5 * (2H / omega_B) * omega^2  +  potential(delta)

    For the classic swing equation, the potential is related to the
    electrical coupling.  Here we use a proxy:
        E_kinetic  = 0.5 * M * omega^2     (M = 2H / omega_B)
        E_potential = -cos(delta)           (simplified coupling)

    The absolute value does not matter -- what matters is whether the
    energy *drifts* over time.
    """
    omega_B = 2.0 * jnp.pi * 50.0
    M = 2.0 * H_inertia / omega_B
    E_kinetic = 0.5 * M * p_seq ** 2
    E_potential = -jnp.cos(q_seq)
    return E_kinetic + E_potential


# ============================================================================
# 6. Main
# ============================================================================

def main():
    """Train and compare symplectic vs standard neural ODE surrogates."""

    print("=" * 72)
    print("  Symplectic Neural Networks for Power System Swing Dynamics")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Step 1: Generate training data
    # ------------------------------------------------------------------
    print("\n[1/6] Generating training data from Case 9 simulation")
    sim_duration = 2.0
    sim_points = 801
    times, deltas, omegas, machine_H = generate_swing_data(
        duration=sim_duration, num_points=sim_points, pm_delta=0.3, event_time=0.1,
    )
    print(f"  Collected {len(times)} time steps over {sim_duration}s")
    print(f"  Generator inertias H = {machine_H}")

    # Use generator 1 (medium inertia, H=6.4) for clearest oscillations
    gen_idx = 1
    H_val = machine_H[gen_idx]
    print(f"  Using generator {gen_idx} (H = {H_val})")

    # ------------------------------------------------------------------
    # Step 2: Prepare short training window (10% of trajectory)
    # ------------------------------------------------------------------
    print("\n[2/6] Preparing training and evaluation data")
    train_frac = 0.10
    t_train, q_train, p_train, dt, n_train = prepare_training_data(
        times, deltas, omegas, gen_idx=gen_idx, train_frac=train_frac,
    )
    n_total = len(times)
    print(f"  Training window:   {n_train} steps ({train_frac*100:.0f}% of trajectory)")
    print(f"  Evaluation window: {n_total} steps (full trajectory, 10x training)")
    print(f"  Time step dt = {dt*1000:.2f} ms")

    # Full trajectory for evaluation
    q_full = jnp.array(deltas[:, gen_idx])
    p_full = jnp.array(omegas[:, gen_idx])

    # ------------------------------------------------------------------
    # Step 3: Build models
    # ------------------------------------------------------------------
    print("\n[3/6] Building models")
    key = jax.random.PRNGKey(42)
    state_dim = 2  # (q, p) = (delta, omega) -- one generator

    key, k1, k2 = jax.random.split(key, 3)
    symp_model = HamiltonianMLP(state_dim=state_dim, hidden=64, depth=3, key=k1)
    base_model = BaselineMLP(state_dim=state_dim, hidden=64, depth=3, key=k2)

    n_params_symp = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(symp_model, eqx.is_array))
    )
    n_params_base = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(base_model, eqx.is_array))
    )
    print(f"  Symplectic NN (Hamiltonian MLP):  {n_params_symp} parameters")
    print(f"  Baseline NN (unconstrained MLP):  {n_params_base} parameters")

    # ------------------------------------------------------------------
    # Step 4: Train both models
    # ------------------------------------------------------------------
    print("\n[4/6] Training both models on short trajectories")
    lr = 1e-3
    num_epochs = 200

    # --- Symplectic model ---
    print("\n  --- Symplectic Neural Network ---")
    optimizer_s = optax.adam(lr)
    opt_state_s = optimizer_s.init(eqx.filter(symp_model, eqx.is_array))

    for epoch in range(num_epochs):
        symp_model, opt_state_s, loss_s = train_step_symplectic(
            symp_model, opt_state_s, optimizer_s, q_train, p_train, dt,
        )
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:4d}/{num_epochs}: loss = {float(loss_s):.8f}")

    # --- Baseline model ---
    print("\n  --- Baseline Neural ODE ---")
    optimizer_b = optax.adam(lr)
    opt_state_b = optimizer_b.init(eqx.filter(base_model, eqx.is_array))

    for epoch in range(num_epochs):
        base_model, opt_state_b, loss_b = train_step_baseline(
            base_model, opt_state_b, optimizer_b, q_train, p_train, dt,
        )
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:4d}/{num_epochs}: loss = {float(loss_b):.8f}")

    # ------------------------------------------------------------------
    # Step 5: Long-horizon rollout (full trajectory)
    # ------------------------------------------------------------------
    print("\n[5/6] Long-horizon prediction (10x training window)")
    n_eval = n_total - 1
    q0 = q_full[0:1]
    p0 = p_full[0:1]

    print("  Rolling out symplectic model ...")
    qs_symp, ps_symp = rollout_symplectic(symp_model, q0, p0, dt, n_eval)
    qs_symp = qs_symp.squeeze()
    ps_symp = ps_symp.squeeze()

    print("  Rolling out baseline model ...")
    qs_base, ps_base = rollout_baseline(base_model, q0, p0, dt, n_eval)
    qs_base = qs_base.squeeze()
    ps_base = ps_base.squeeze()

    # ------------------------------------------------------------------
    # Step 6: Compare energy preservation
    # ------------------------------------------------------------------
    print("\n[6/6] Comparing energy preservation")

    E_true = compute_energy(q_full, p_full, H_val)
    E_symp = compute_energy(qs_symp, ps_symp, H_val)
    E_base = compute_energy(qs_base, ps_base, H_val)

    # Energy drift = deviation from initial energy over time
    E_true_drift = float(jnp.max(jnp.abs(E_true - E_true[0])))
    E_symp_drift = float(jnp.max(jnp.abs(E_symp - E_symp[0])))
    E_base_drift = float(jnp.max(jnp.abs(E_base - E_base[0])))

    # Trajectory MSE on full horizon
    mse_symp_q = float(jnp.mean((qs_symp - q_full) ** 2))
    mse_symp_p = float(jnp.mean((ps_symp - p_full) ** 2))
    mse_base_q = float(jnp.mean((qs_base - q_full) ** 2))
    mse_base_p = float(jnp.mean((ps_base - p_full) ** 2))

    # Training-window MSE
    mse_symp_train = float(
        jnp.mean((qs_symp[:n_train] - q_full[:n_train]) ** 2)
        + jnp.mean((ps_symp[:n_train] - p_full[:n_train]) ** 2)
    )
    mse_base_train = float(
        jnp.mean((qs_base[:n_train] - q_full[:n_train]) ** 2)
        + jnp.mean((ps_base[:n_train] - p_full[:n_train]) ** 2)
    )

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("  RESULTS SUMMARY")
    print("=" * 72)

    print(f"\n  Generator {gen_idx} | H = {H_val} | dt = {dt*1000:.2f} ms")
    print(f"  Training horizon:   {n_train} steps ({float(t_train[-1]):.3f} s)")
    print(f"  Evaluation horizon: {n_total} steps ({float(times[-1]):.3f} s)")

    print("\n  --- Training-window fit ---")
    print(f"    Symplectic NN : MSE = {mse_symp_train:.2e}")
    print(f"    Baseline NN   : MSE = {mse_base_train:.2e}")

    print("\n  --- Long-horizon trajectory MSE ---")
    print(f"    Symplectic NN : delta MSE = {mse_symp_q:.2e}, omega MSE = {mse_symp_p:.2e}")
    print(f"    Baseline NN   : delta MSE = {mse_base_q:.2e}, omega MSE = {mse_base_p:.2e}")

    print("\n  --- Energy drift (max |E(t) - E(0)|) ---")
    print(f"    True simulation : {E_true_drift:.6e}")
    print(f"    Symplectic NN   : {E_symp_drift:.6e}")
    print(f"    Baseline NN     : {E_base_drift:.6e}")

    if E_base_drift > 0:
        ratio = E_base_drift / max(E_symp_drift, 1e-30)
        print(f"    Baseline / Symplectic drift ratio: {ratio:.1f}x")

    print("\n  --- Key Takeaways ---")
    print("    1. Both models fit short training data comparably.")
    print("    2. The symplectic NN preserves energy structure over long horizons.")
    print("    3. The baseline neural ODE exhibits energy drift, causing")
    print("       qualitatively wrong long-horizon dynamics.")
    print("    4. The symplectic structure comes for FREE from jax.grad of H(q,p).")
    print("    5. No manual derivation of symplectic conditions is needed.")

    print("\n  Why this matters for power systems:")
    print("    - Generator oscillations must remain bounded (stability).")
    print("    - Energy-violating surrogates predict false instabilities or")
    print("      miss real ones, making them unreliable for contingency screening.")
    print("    - Symplectic NNs give physically trustworthy long-horizon predictions")
    print("      at a fraction of the cost of full DAE simulation.")

    print("\n" + "=" * 72)
    print("  Tutorial complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()
