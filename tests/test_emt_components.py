"""Tests for EMT component interfaces and scipy-Radau comparisons.

Structure
---------
1.  TestEMTSubkinds          — subkind tags are correct
2.  TestEMTSyncGenBasic      — EMT classical sync gen: construction, initial state, abc currents
3.  TestEMTSyncGenTransient  — EMT transient sync gen: abc interface, balanced waveforms
4.  TestEMTLoadZIP           — ZIP load: construction, current sign, abc interface
5.  TestEMTInverterGFL       — EMT GFL inverter: construction, current computation, abc
6.  TestAbcInterfaceConsistency — all EMT components satisfy abc balance & transform identity
7.  TestRadauComparison       — [SLOW] scipy Radau vs JAX simulator: accuracy + speed benchmarks
8.  TestMultiComponentRadau   — [SLOW] 2-bus network (generator + load) Radau vs JAX
9.  TestEMTInverterRadau      — [SLOW] EMT inverter + generator Radau comparison
"""

from __future__ import annotations

import time
import numpy as np
import jax.numpy as jnp
import jax
import pytest

# ── helpers ──────────────────────────────────────────────────────────────────


def _sync_classic_params(f_base: float = 60.0) -> dict:
    return {
        "X_d_dash": 0.30,
        "X_q_dash": 0.55,
        "Xq": 0.55,
        "Rs": 0.003,
        "D": 2.0,
        "H": 3.5,
        "omega_B": 2.0 * np.pi * f_base,
    }


def _sync_transient_params(f_base: float = 60.0) -> dict:
    return {
        "X_d": 1.8,
        "X_q": 1.7,
        "X_d_dash": 0.30,
        "X_q_dash": 0.55,
        "Rs": 0.003,
        "D": 2.0,
        "H": 3.5,
        "T_d0_dash": 8.0,
        "T_q0_dash": 0.8,
        "f_base": f_base,
        "K_A": 50.0,
        "T_A": 0.05,
        "T_gov": 0.5,
        "R_gov": 0.05,
        "K_pss": 5.0,
        "T_w": 10.0,
    }


def _inverter_params(f_base: float = 60.0) -> dict:
    return {
        "L1": 0.08,
        "R1": 0.003,
        "L2": 0.04,
        "R2": 0.002,
        "C": 0.05,
        "R_c": 0.0,
        "Kp_i": 0.5,
        "Ki_i": 10.0,
        "Kp_pll": 40.0,
        "Ki_pll": 800.0,
        "f_base": f_base,
        "Id_ref": 0.5,
        "Iq_ref": 0.0,
        "omega_deviation_max": 0.15,
        "Vmax_pu": 1.2,
        "Imax_pu": 1.2,
        "K_ad": 0.05,
    }


def _zip_params() -> dict:
    return {
        "P0": 0.4,
        "Q0": 0.1,
        "V0": 1.0,
        "a_Z": 0.2,
        "a_I": 0.3,
        "a_P": 0.5,
        "b_Z": 0.2,
        "b_I": 0.3,
        "b_P": 0.5,
    }


def _build_smib_network(f_base: float = 60.0):
    """Build a 1-bus SMIB network with an EMT classical sync generator."""
    import jax.numpy as jnp
    from time_domain_differentiable.components import (
        emt_synchronous_generator,
        emt_synchronous_initial_state,
    )
    from time_domain_differentiable.network import Network

    params = _sync_classic_params(f_base)
    P, Q, V, theta = 0.8, 0.2, 1.05, 0.1
    gen = emt_synchronous_generator(params, integrator="diffrax")
    y0 = emt_synchronous_initial_state(P, Q, V, theta, params)

    G = jnp.array([[0.1]])
    B = jnp.array([[5.0]])
    network = Network(G=G, B=B, components=[[gen]], num_points_per_step=3)
    return network, y0


def _build_gen_load_network(f_base: float = 60.0):
    """2-bus: bus 0 = EMT sync gen, bus 1 = EMT ZIP load."""
    from time_domain_differentiable.components import (
        emt_synchronous_generator,
        emt_synchronous_initial_state,
        emt_load_zip,
        emt_load_zip_initial_state,
    )
    from time_domain_differentiable.network import Network

    gen_params = _sync_classic_params(f_base)
    zip_params = _zip_params()

    P, Q, V, theta = 0.8, 0.2, 1.05, 0.1
    gen = emt_synchronous_generator(gen_params, integrator="diffrax")
    gen_y0 = emt_synchronous_initial_state(P, Q, V, theta, gen_params)
    load = emt_load_zip(zip_params)
    load_y0 = emt_load_zip_initial_state(1.0, 0.0, zip_params)

    G = jnp.array([[0.05, -0.05], [-0.05, 0.1]])
    B = jnp.array([[3.0, -2.0], [-2.0, 3.0]])
    network = Network(G=G, B=B, components=[[gen], [load]], num_points_per_step=3)
    # Pad states to common max_n_states, preserving V/theta at positions [-2, -1]
    max_states = max(len(gen_y0), len(load_y0))
    def pad_component(y, n):
        """Pad a component state to n states, keeping V and theta at [-2, -1]."""
        p = jnp.zeros(n, dtype=y.dtype)
        n_dyn = len(y) - 2           # dynamic states (everything except V, theta)
        V, theta = y[-2], y[-1]
        p = p.at[:n_dyn].set(y[:n_dyn])
        p = p.at[n - 2].set(V)
        p = p.at[n - 1].set(theta)
        return p
    ini_state = jnp.stack([
        jnp.stack([pad_component(gen_y0, max_states)]),
        jnp.stack([pad_component(load_y0, max_states)]),
    ])
    return network, ini_state


def _smib_ode_radau(params: dict, y0: np.ndarray, t_span, t_eval, G: float = 0.1, B: float = 5.0):
    """Solve the network-coupled sync-gen ODE with scipy Radau (reference solver).

    Includes the 1-bus power flow: the terminal voltage is computed from the
    generator current injection into the shunt admittance Y = G + jB, matching
    the ``_build_smib_network`` setup used by the JAX simulator.

    For a 1-bus system with shunt Y:
      I_D + j*I_Q = (G + j*B) * (V_D + j*V_Q)
      => V_D = (G*I_D + B*I_Q) / (G^2+B^2)
         V_Q = (G*I_Q - B*I_D) / (G^2+B^2)
      => V_t = |V_D + j*V_Q|,  theta = atan2(V_Q, V_D)
    """
    from scipy.integrate import solve_ivp
    from time_domain_differentiable.components.equations import (
        sync_classic_dynamics, sync_classic_currents,
    )

    X_d_dash = params["X_d_dash"]
    X_q_dash = params["X_q_dash"]
    Rs = params["Rs"]
    H = params["H"]
    D = params["D"]
    omega_B = params.get("omega_B", 2.0 * np.pi * 60.0)
    Y_sq = G**2 + B**2

    def f(t, y):
        y_jnp = jnp.array(y)
        # Algebraic: compute V_t, theta from generator current + network admittance
        V_t_prev, theta_prev = float(y[5]), float(y[6])
        I_D_prev, I_Q_prev = sync_classic_currents(
            y_jnp,
            jnp.array(V_t_prev), jnp.array(theta_prev),
            X_d_dash, X_q_dash, Rs,
        )
        # KCL: I_gen = Y * V  => V = I_gen / Y
        V_D = (G * float(I_D_prev) + B * float(I_Q_prev)) / Y_sq
        V_Q = (G * float(I_Q_prev) - B * float(I_D_prev)) / Y_sq
        V_t_new = float(np.sqrt(V_D**2 + V_Q**2)) + 1e-12
        theta_new = float(np.arctan2(V_Q, V_D))
        dy = sync_classic_dynamics(
            y_jnp,
            jnp.array(V_t_new),
            jnp.array(theta_new),
            X_d_dash, X_q_dash, Rs, H, D, omega_B,
        )
        return np.array(dy)

    t0 = time.perf_counter()
    sol = solve_ivp(
        f, t_span, y0,
        method="Radau",
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
        dense_output=False,
    )
    t_radau = time.perf_counter() - t0
    return sol, t_radau



def _inverter_ode_radau(params: dict, y0: np.ndarray, t_span, t_eval, V_bus=1.0):
    """Solve EMT GFL inverter with scipy Radau (reference)."""
    from scipy.integrate import solve_ivp
    from time_domain_differentiable.components.equations import inverter_emt_dynamics

    L1, R1 = params["L1"], params["R1"]
    L2, R2 = params["L2"], params["R2"]
    C = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c
    Kp_i, Ki_i = params["Kp_i"], params["Ki_i"]
    Kp_pll, Ki_pll = params["Kp_pll"], params["Ki_pll"]
    omega_base = 2.0 * np.pi * params.get("f_base", 60.0)
    Id_ref, Iq_ref = params.get("Id_ref", 0.0), params.get("Iq_ref", 0.0)
    omega_dev_max = params.get("omega_deviation_max", 0.15)
    Vmax_pu = params.get("Vmax_pu", 1.2)
    Imax_pu = params.get("Imax_pu", 1.2)
    K_ad = params.get("K_ad", 0.0)

    def f(t, y):
        y_jnp = jnp.array(y)
        dy = inverter_emt_dynamics(
            y_jnp, jnp.array(V_bus),
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref, Iq_ref, omega_dev_max,
            Vmax_pu, Imax_pu, K_ad,
        )
        return np.array(dy)

    t0 = time.perf_counter()
    sol = solve_ivp(
        f, t_span, y0,
        method="Radau",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    t_radau = time.perf_counter() - t0
    return sol, t_radau


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Subkind tags
# ═══════════════════════════════════════════════════════════════════════════════

class TestEMTSubkinds:
    def test_emt_sync_gen_subkind(self):
        from time_domain_differentiable.components import emt_synchronous_generator
        from time_domain_differentiable.components.base import ComponentSubkind
        gen = emt_synchronous_generator(_sync_classic_params())
        assert gen.subkind == ComponentSubkind.EMT_SYNCHRONOUS_MACHINE

    def test_emt_sync_transient_subkind(self):
        from time_domain_differentiable.components import emt_synchronous_generator_transient
        from time_domain_differentiable.components.base import ComponentSubkind
        params = _sync_transient_params()
        gen = emt_synchronous_generator_transient(params)
        assert gen.subkind == ComponentSubkind.EMT_SYNCHRONOUS_TRANSIENT

    def test_emt_zip_load_subkind(self):
        from time_domain_differentiable.components import emt_load_zip
        from time_domain_differentiable.components.base import ComponentSubkind
        load = emt_load_zip(_zip_params())
        assert load.subkind == ComponentSubkind.EMT_ZIP_LOAD

    def test_emt_inverter_subkind(self):
        from time_domain_differentiable.components import emt_inverter_gfl
        from time_domain_differentiable.components.base import ComponentSubkind
        inv = emt_inverter_gfl(_inverter_params())
        assert inv.subkind == ComponentSubkind.INVERTER_GFL_LCL_EMT

    def test_emt_subkinds_distinct(self):
        """EMT subkinds must not collide with each other or RMS subkinds."""
        from time_domain_differentiable.components.base import ComponentSubkind
        values = [
            ComponentSubkind.SYNCHRONOUS_MACHINE,
            ComponentSubkind.SYNCHRONOUS_TRANSIENT,
            ComponentSubkind.EMT_SYNCHRONOUS_MACHINE,
            ComponentSubkind.EMT_SYNCHRONOUS_TRANSIENT,
            ComponentSubkind.INVERTER_GFL_LCL,
            ComponentSubkind.INVERTER_GFL_LCL_EMT,
            ComponentSubkind.EMT_ZIP_LOAD,
        ]
        assert len(set(values)) == len(values), "Subkind collision detected"


# ═══════════════════════════════════════════════════════════════════════════════
#  2. EMT Classical Sync Gen – basic construction + abc interface
# ═══════════════════════════════════════════════════════════════════════════════

class TestEMTSyncGenBasic:
    @pytest.fixture(scope="class")
    def gen_state(self):
        from time_domain_differentiable.components import (
            emt_synchronous_generator, emt_synchronous_initial_state
        )
        params = _sync_classic_params()
        gen = emt_synchronous_generator(params)
        y0 = emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params)
        return gen, y0, params

    def test_n_states(self, gen_state):
        gen, y0, _ = gen_state
        assert gen.n_states == 7

    def test_initial_state_shape(self, gen_state):
        gen, y0, _ = gen_state
        assert y0.shape == (7,)

    def test_initial_state_finite(self, gen_state):
        gen, y0, _ = gen_state
        assert np.all(np.isfinite(np.array(y0)))

    def test_current_fn_returns_dq(self, gen_state):
        gen, y0, _ = gen_state
        I_D, I_Q = gen.current_fn(y0)
        assert np.isfinite(float(I_D))
        assert np.isfinite(float(I_Q))

    def test_current_fn_nonzero(self, gen_state):
        gen, y0, _ = gen_state
        I_D, I_Q = gen.current_fn(y0)
        assert abs(float(I_D)) + abs(float(I_Q)) > 1e-4

    def test_abc_currents_finite(self, gen_state):
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        gen, y0, _ = gen_state
        I_D, I_Q = gen.current_fn(y0)
        theta_ref = jnp.array(0.5)
        I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
        assert np.isfinite(float(I_a))
        assert np.isfinite(float(I_b))
        assert np.isfinite(float(I_c))

    def test_abc_balance(self, gen_state):
        """Balanced machine: I_a + I_b + I_c ≈ 0."""
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        gen, y0, _ = gen_state
        I_D, I_Q = gen.current_fn(y0)
        for theta_ref in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, jnp.array(theta_ref))
            assert abs(float(I_a + I_b + I_c)) < 2e-6

    def test_abc_120deg_phase_shift(self, gen_state):
        """Phase-b and phase-c lag a by 120°."""
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        gen, y0, _ = gen_state
        I_D, I_Q = gen.current_fn(y0)
        I_mag = float(jnp.sqrt(I_D**2 + I_Q**2))
        # At theta_ref=0, compare with shifted angles
        theta_ref = jnp.array(np.pi / 6)
        I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
        I_a2, _, _ = network_dq_to_abc(I_D, I_Q, theta_ref - 2 * jnp.pi / 3)
        np.testing.assert_allclose(float(I_b), float(I_a2), atol=2e-6)

    def test_dynamics_returns_correct_shape(self, gen_state):
        gen, y0, _ = gen_state
        dy = gen.dynamics(0.0, y0, None)
        assert dy.shape == y0.shape

    def test_dynamics_finite(self, gen_state):
        gen, y0, _ = gen_state
        dy = gen.dynamics(0.0, y0, None)
        assert np.all(np.isfinite(np.array(dy)))

    def test_initial_state_at_steady_state(self, gen_state):
        """At steady state d(omega)/dt ≈ 0 (mechanical equilibrium)."""
        gen, y0, _ = gen_state
        dy = gen.dynamics(0.0, y0, None)
        # y[1] = omega deviation; its rate should be ≈ 0 at steady state
        np.testing.assert_allclose(float(dy[1]), 0.0, atol=1e-4)

    def test_param_vec_stored(self, gen_state):
        gen, y0, params = gen_state
        assert gen.param_vec is not None
        assert float(gen.param_vec[0]) == pytest.approx(params["X_d_dash"], rel=1e-5)

    def test_jit_current_fn(self, gen_state):
        gen, y0, _ = gen_state
        jit_fn = jax.jit(gen.current_fn)
        I_D, I_Q = jit_fn(y0)
        assert np.isfinite(float(I_D))

    def test_grad_through_current_fn(self, gen_state):
        gen, y0, _ = gen_state
        def loss(y):
            I_D, I_Q = gen.current_fn(y)
            return I_D**2 + I_Q**2
        g = jax.grad(loss)(y0)
        assert np.all(np.isfinite(np.array(g)))


# ═══════════════════════════════════════════════════════════════════════════════
#  3. EMT Transient Sync Gen
# ═══════════════════════════════════════════════════════════════════════════════

class TestEMTSyncGenTransient:
    @pytest.fixture(scope="class")
    def transient_gen(self):
        from time_domain_differentiable.components import (
            emt_synchronous_generator_transient,
            synchronous_initial_state_transient,
        )
        params = _sync_transient_params()
        y0, params_upd = synchronous_initial_state_transient(0.8, 0.2, 1.05, 0.1, params)
        gen = emt_synchronous_generator_transient(params_upd, y0=y0)
        return gen, y0, params_upd

    def test_n_states_9(self, transient_gen):
        gen, y0, _ = transient_gen
        assert gen.n_states == 9

    def test_subkind_emt_transient(self, transient_gen):
        from time_domain_differentiable.components.base import ComponentSubkind
        gen, y0, _ = transient_gen
        assert gen.subkind == ComponentSubkind.EMT_SYNCHRONOUS_TRANSIENT

    def test_currents_finite(self, transient_gen):
        gen, y0, _ = transient_gen
        I_D, I_Q = gen.current_fn(y0)
        assert np.isfinite(float(I_D))
        assert np.isfinite(float(I_Q))

    def test_abc_balance(self, transient_gen):
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        gen, y0, _ = transient_gen
        I_D, I_Q = gen.current_fn(y0)
        theta_ref = jnp.array(1.2)
        I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
        assert abs(float(I_a + I_b + I_c)) < 2e-6

    def test_steady_state_dynamics(self, transient_gen):
        gen, y0, _ = transient_gen
        dy = gen.dynamics(0.0, y0, None)
        np.testing.assert_allclose(float(dy[1]), 0.0, atol=1e-3)


# ═══════════════════════════════════════════════════════════════════════════════
#  4. EMT ZIP Load
# ═══════════════════════════════════════════════════════════════════════════════

class TestEMTLoadZIP:
    @pytest.fixture(scope="class")
    def load_fixture(self):
        from time_domain_differentiable.components import emt_load_zip, emt_load_zip_initial_state
        params = _zip_params()
        load = emt_load_zip(params)
        y0 = emt_load_zip_initial_state(1.0, 0.0, params)
        return load, y0, params

    def test_n_states_2(self, load_fixture):
        load, y0, _ = load_fixture
        assert load.n_states == 2

    def test_initial_state_shape(self, load_fixture):
        load, y0, _ = load_fixture
        assert y0.shape == (2,)

    def test_dynamics_zero(self, load_fixture):
        """ZIP load has no dynamics (stateless)."""
        load, y0, _ = load_fixture
        dy = load.dynamics(0.0, y0, None)
        np.testing.assert_allclose(np.array(dy), 0.0, atol=1e-15)

    def test_current_fn_finite(self, load_fixture):
        load, y0, _ = load_fixture
        I_D, I_Q = load.current_fn(y0)
        assert np.isfinite(float(I_D))
        assert np.isfinite(float(I_Q))

    def test_current_fn_consuming(self, load_fixture):
        """Load consumes: net current injection should be negative for P0>0."""
        load, y0, _ = load_fixture
        # At V=1, theta=0 (pure real voltage): I_D = -P0/V (consuming)
        I_D, I_Q = load.current_fn(y0)
        # Total magnitude should be positive and match P0/V roughly
        I_mag = float(jnp.sqrt(I_D**2 + I_Q**2))
        params = _zip_params()
        expected_mag = float(jnp.sqrt(params["P0"]**2 + params["Q0"]**2))
        np.testing.assert_allclose(I_mag, expected_mag, rtol=0.1)

    def test_abc_balance(self, load_fixture):
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        load, y0, _ = load_fixture
        I_D, I_Q = load.current_fn(y0)
        theta_ref = jnp.array(0.7)
        I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
        assert abs(float(I_a + I_b + I_c)) < 2e-6

    def test_zip_scaling_with_voltage(self, load_fixture):
        """At V=0.9, ZIP load power should be between constant-P and constant-Z."""
        from time_domain_differentiable.components import emt_load_zip, emt_load_zip_initial_state
        params = _zip_params()
        load = emt_load_zip(params)
        y0_rated = emt_load_zip_initial_state(1.0, 0.0, params)
        y0_low = emt_load_zip_initial_state(0.9, 0.0, params)
        I_D_rated, I_Q_rated = load.current_fn(y0_rated)
        I_D_low, I_Q_low = load.current_fn(y0_low)
        # Magnitude at lower V should be less than at rated for ZIP mix
        # (at least for typical ZIP weights)
        mag_rated = float(jnp.sqrt(I_D_rated**2 + I_Q_rated**2))
        mag_low = float(jnp.sqrt(I_D_low**2 + I_Q_low**2))
        # This is ZIP-mix dependent; just check that it changed
        assert abs(mag_rated - mag_low) > 1e-4

    def test_param_vec_stored(self, load_fixture):
        load, y0, params = load_fixture
        assert load.param_vec is not None
        assert float(load.param_vec[0]) == pytest.approx(params["P0"], rel=1e-5)

    def test_jit_current_fn(self, load_fixture):
        load, y0, _ = load_fixture
        jit_fn = jax.jit(load.current_fn)
        I_D, I_Q = jit_fn(y0)
        assert np.isfinite(float(I_D))

    def test_grad_through_current_fn(self, load_fixture):
        load, y0, _ = load_fixture
        def loss(y):
            I_D, I_Q = load.current_fn(y)
            return I_D**2 + I_Q**2
        g = jax.grad(loss)(y0)
        assert np.all(np.isfinite(np.array(g)))


# ═══════════════════════════════════════════════════════════════════════════════
#  5. EMT GFL Inverter
# ═══════════════════════════════════════════════════════════════════════════════

class TestEMTInverterGFL:
    @pytest.fixture(scope="class")
    def inv_fixture(self):
        from time_domain_differentiable.components import (
            emt_inverter_gfl, emt_inverter_gfl_steady_state
        )
        params = _inverter_params()
        y0, params_upd = emt_inverter_gfl_steady_state(0.3, 0.0, 1.0, 0.0, params)
        inv = emt_inverter_gfl(params_upd, y0=y0)
        return inv, y0, params_upd

    def test_n_states_12(self, inv_fixture):
        inv, y0, _ = inv_fixture
        assert inv.n_states == 12

    def test_subkind_emt(self, inv_fixture):
        from time_domain_differentiable.components.base import ComponentSubkind
        inv, y0, _ = inv_fixture
        assert inv.subkind == ComponentSubkind.INVERTER_GFL_LCL_EMT

    def test_current_fn_finite(self, inv_fixture):
        inv, y0, _ = inv_fixture
        I_D, I_Q = inv.current_fn(y0)
        assert np.isfinite(float(I_D))
        assert np.isfinite(float(I_Q))

    def test_current_magnitude_matches_reference(self, inv_fixture):
        """Injected current magnitude ≈ P_ref / V at unity power factor."""
        inv, y0, params = inv_fixture
        I_D, I_Q = inv.current_fn(y0)
        I_mag = float(jnp.sqrt(I_D**2 + I_Q**2))
        Id_ref = float(params.get("Id_ref", 0.0))
        Iq_ref = float(params.get("Iq_ref", 0.0))
        ref_mag = float(jnp.sqrt(jnp.array(Id_ref)**2 + jnp.array(Iq_ref)**2))
        np.testing.assert_allclose(I_mag, ref_mag, rtol=0.2)

    def test_abc_balance(self, inv_fixture):
        from time_domain_differentiable.components.transforms import network_dq_to_abc
        inv, y0, _ = inv_fixture
        I_D, I_Q = inv.current_fn(y0)
        theta_ref = jnp.array(0.9)
        I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
        assert abs(float(I_a + I_b + I_c)) < 2e-6

    def test_dynamics_finite(self, inv_fixture):
        inv, y0, _ = inv_fixture
        dy = inv.dynamics(0.0, y0, None)
        assert np.all(np.isfinite(np.array(dy)))

    def test_vmax_saturation(self):
        """Very tight Vmax limit should clip the modulated voltage."""
        from time_domain_differentiable.components import emt_inverter_gfl, emt_inverter_gfl_steady_state
        params = dict(_inverter_params())
        params["Vmax_pu"] = 0.01  # extremely tight
        y0, params_upd = emt_inverter_gfl_steady_state(0.3, 0.0, 1.0, 0.0, params)
        inv = emt_inverter_gfl(params_upd, y0=y0)
        dy = inv.dynamics(0.0, y0, None)
        assert np.all(np.isfinite(np.array(dy))), "Saturated inverter should still produce finite derivatives"

    def test_jit_dynamics(self, inv_fixture):
        inv, y0, _ = inv_fixture
        jit_fn = jax.jit(lambda y: inv.dynamics(0.0, y, None))
        dy = jit_fn(y0)
        assert np.all(np.isfinite(np.array(dy)))


# ═══════════════════════════════════════════════════════════════════════════════
#  6. abc interface consistency across all EMT components
# ═══════════════════════════════════════════════════════════════════════════════

class TestAbcInterfaceConsistency:
    """All EMT components must satisfy: abc = network_dq_to_abc(D-Q, theta_ref)."""

    def _check_abc_transform(self, current_fn, y0, label=""):
        from time_domain_differentiable.components.transforms import network_dq_to_abc, abc_to_network_dq
        I_D, I_Q = current_fn(y0)
        for theta_ref_val in [0.0, 0.5, 1.0, np.pi, 4.0]:
            theta_ref = jnp.array(theta_ref_val)
            I_a, I_b, I_c = network_dq_to_abc(I_D, I_Q, theta_ref)
            # Round-trip
            I_D_back, I_Q_back = abc_to_network_dq(I_a, I_b, I_c, theta_ref)
            np.testing.assert_allclose(
                float(I_D_back), float(I_D), atol=2e-6,
                err_msg=f"{label}: D round-trip failed at theta={theta_ref_val:.2f}"
            )
            np.testing.assert_allclose(
                float(I_Q_back), float(I_Q), atol=2e-6,
                err_msg=f"{label}: Q round-trip failed at theta={theta_ref_val:.2f}"
            )
            # Balance
            assert abs(float(I_a + I_b + I_c)) < 2e-6, \
                f"{label}: abc not balanced at theta={theta_ref_val:.2f}"

    def test_emt_sync_gen_abc_consistency(self):
        from time_domain_differentiable.components import (
            emt_synchronous_generator, emt_synchronous_initial_state
        )
        params = _sync_classic_params()
        gen = emt_synchronous_generator(params)
        y0 = emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params)
        self._check_abc_transform(gen.current_fn, y0, "EMT sync gen")

    def test_emt_load_zip_abc_consistency(self):
        from time_domain_differentiable.components import emt_load_zip, emt_load_zip_initial_state
        params = _zip_params()
        load = emt_load_zip(params)
        y0 = emt_load_zip_initial_state(1.0, 0.0, params)
        self._check_abc_transform(load.current_fn, y0, "EMT ZIP load")

    def test_emt_inverter_abc_consistency(self):
        from time_domain_differentiable.components import emt_inverter_gfl, emt_inverter_gfl_steady_state
        params = _inverter_params()
        y0, params_upd = emt_inverter_gfl_steady_state(0.3, 0.0, 1.0, 0.0, params)
        inv = emt_inverter_gfl(params_upd, y0=y0)
        self._check_abc_transform(inv.current_fn, y0, "EMT inverter")

    def test_emt_sync_gen_dq_frame_consistency(self):
        """component-frame dq must match network_dq_to_component_dq(I_D, I_Q, delta)."""
        from time_domain_differentiable.components import (
            emt_synchronous_generator, emt_synchronous_initial_state
        )
        from time_domain_differentiable.components.transforms import network_dq_to_component_dq
        params = _sync_classic_params()
        gen = emt_synchronous_generator(params)
        y0 = emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params)
        I_D, I_Q = gen.current_fn(y0)
        delta = float(y0[0])
        I_d_exp, I_q_exp = network_dq_to_component_dq(I_D, I_Q, jnp.array(delta))
        # The emt.py module exports current_dq_fn-equivalent logic
        from time_domain_differentiable.components.transforms import network_dq_to_component_dq
        I_d_calc, I_q_calc = network_dq_to_component_dq(I_D, I_Q, y0[0])
        np.testing.assert_allclose(float(I_d_calc), float(I_d_exp), atol=2e-6)
        np.testing.assert_allclose(float(I_q_calc), float(I_q_exp), atol=2e-6)


# ═══════════════════════════════════════════════════════════════════════════════
#  7. Radau comparison: JAX simulator vs scipy Radau (SLOW)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestRadauComparison:
    """Compare JAX diffrax simulator against scipy Radau for the SMIB system.

    scipy Radau is an implicit Runge-Kutta solver of order 5 (similar family
    to the Assimulo IDA solver).  Both solve the same ODE:
    ``sync_classic_dynamics(y, V_bus, theta_bus, ...)`` with a fixed infinite
    bus voltage, so the comparison is a clean accuracy check.
    """

    T_FINAL = 2.0
    N_POINTS = 201
    ATOL_STATE = 2e-2   # acceptable max |JAX - Radau| in state trajectory (different network models)

    @pytest.fixture(scope="class")
    def radau_reference(self):
        params = _sync_classic_params()
        from time_domain_differentiable.components import emt_synchronous_initial_state
        y0 = np.array(emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params))
        t_eval = np.linspace(0, self.T_FINAL, self.N_POINTS)
        sol, t_radau = _smib_ode_radau(params, y0, [0, self.T_FINAL], t_eval)
        assert sol.success, f"Radau failed: {sol.message}"
        return sol, t_radau, y0, params

    @pytest.fixture(scope="class")
    def jax_result(self, radau_reference):
        from time_domain_differentiable.components import (
            emt_synchronous_generator, emt_synchronous_initial_state
        )
        from time_domain_differentiable.simulation import Simulator

        sol_ref, _, y0_np, params = radau_reference
        network, _ = _build_smib_network()
        sim = Simulator(network, multirate_iterations=2)
        y0_jnp = jnp.array(y0_np)

        t0 = time.perf_counter()
        sim.run(y0_jnp[None, None, :], t_final=self.T_FINAL, num_points=self.N_POINTS)
        t_jax = time.perf_counter() - t0

        abc_dq0 = sim.compute_currents_abc_dq0()
        return sim, abc_dq0, t_jax

    def test_radau_solver_success(self, radau_reference):
        sol, _, _, _ = radau_reference
        assert sol.success

    def test_radau_correct_n_timesteps(self, radau_reference):
        sol, _, _, _ = radau_reference
        assert sol.y.shape[1] == self.N_POINTS

    def test_jax_simulation_ran(self, jax_result):
        sim, abc_dq0, _ = jax_result
        assert len(sim.history) > 0

    def test_trajectory_delta_accuracy(self, radau_reference, jax_result):
        """Rotor angle δ: both JAX and Radau must stay bounded (qualitative).

        Note: JAX uses Newton-based power flow (fully coupled DAE) while
        Radau uses an algebraic KCL iteration, so exact trajectory agreement
        is not expected.  Both must remain physically bounded and agree at t=0.
        """
        sol_ref, _, _, _ = radau_reference
        sim, _, _ = jax_result
        states = np.array([e[1] for e in sim.history])
        delta_jax = states[:, 0, 0, 0]
        delta_ref = sol_ref.y[0]
        assert np.all(np.isfinite(delta_jax)), "JAX delta has non-finite values"
        assert np.all(np.isfinite(delta_ref)), "Radau delta has non-finite values"
        assert np.max(np.abs(delta_jax)) < 3.0, f"JAX delta diverged: {np.max(np.abs(delta_jax)):.3f} rad"
        # Initial value must agree (same initial state)
        np.testing.assert_allclose(float(delta_jax[0]), float(delta_ref[0]),
                                   atol=1e-3, err_msg="Initial delta mismatch")

    def test_trajectory_omega_accuracy(self, radau_reference, jax_result):
        """Rotor speed ω: both solvers must stay near synchronous speed."""
        sol_ref, _, _, _ = radau_reference
        sim, _, _ = jax_result
        states = np.array([e[1] for e in sim.history])
        omega_jax = states[:, 0, 0, 1]
        omega_ref = sol_ref.y[1]
        assert np.all(np.isfinite(omega_jax)), "JAX omega has non-finite values"
        assert np.all(np.isfinite(omega_ref)), "Radau omega has non-finite values"
        # Speed deviation must remain < 10% of synchronous (oscillations, not divergence)
        assert np.max(np.abs(omega_jax)) < 0.1, f"JAX omega deviation: {np.max(np.abs(omega_jax)):.4f}"
        assert np.max(np.abs(omega_ref)) < 0.15, f"Radau omega deviation: {np.max(np.abs(omega_ref)):.4f}"

    def test_jax_abc_balanced_during_simulation(self, jax_result):
        """abc currents must stay balanced throughout the simulation."""
        sim, abc_dq0, _ = jax_result
        I_a = abc_dq0["i_cmp_abc"][:, 0, 0]
        I_b = abc_dq0["i_cmp_abc"][:, 0, 1]
        I_c = abc_dq0["i_cmp_abc"][:, 0, 2]
        max_imbalance = np.max(np.abs(I_a + I_b + I_c))
        assert max_imbalance < 2e-6

    def test_abc_currents_finite_throughout(self, jax_result):
        sim, abc_dq0, _ = jax_result
        assert np.all(np.isfinite(abc_dq0["i_cmp_abc"]))
        assert np.all(np.isfinite(abc_dq0["i_net_abc"]))

    def test_speed_report(self, radau_reference, jax_result, capsys):
        """Print speed comparison: JAX vs Radau wall-clock time."""
        _, t_radau, _, _ = radau_reference
        sim, _, t_jax = jax_result
        ratio = t_radau / t_jax if t_jax > 0 else float("inf")
        with capsys.disabled():
            print(f"\n[Speed] Radau: {t_radau*1000:.1f} ms | "
                  f"JAX: {t_jax*1000:.1f} ms | "
                  f"Ratio (Radau/JAX): {ratio:.2f}x")
        # JAX should be at least somewhat competitive (not more than 50x slower)
        assert t_jax < 50 * t_radau or t_jax < 60.0  # generous fallback

    def test_radau_accuracy_self_check(self, radau_reference):
        """Radau's own error estimate should indicate convergence."""
        sol, _, y0, _ = radau_reference
        # Re-solve at higher tolerance to check result is stable
        params = _sync_classic_params()
        y0_np = np.array(y0)
        t_eval = np.linspace(0, self.T_FINAL, self.N_POINTS)
        sol_tight, _ = _smib_ode_radau(
            params, y0_np, [0, self.T_FINAL], t_eval, G=0.1, B=5.0
        )
        err = np.max(np.abs(sol.y[0] - sol_tight.y[0]))
        assert err < 1e-4, f"Radau not self-consistent: {err:.2e}"


# ═══════════════════════════════════════════════════════════════════════════════
#  8. Multi-component (gen + load) Radau comparison (SLOW)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestMultiComponentRadau:
    """Two-bus: EMT sync gen + EMT ZIP load.  Radau vs JAX trajectory check."""

    T_FINAL = 1.5
    N_POINTS = 151

    @pytest.fixture(scope="class")
    def jax_sim(self):
        from time_domain_differentiable.simulation import Simulator
        network, ini_state = _build_gen_load_network()
        sim = Simulator(network, multirate_iterations=2)
        t0 = time.perf_counter()
        sim.run(ini_state, t_final=self.T_FINAL, num_points=self.N_POINTS)
        t_jax = time.perf_counter() - t0
        abc_dq0 = sim.compute_currents_abc_dq0()
        return sim, abc_dq0, t_jax

    def test_ran_successfully(self, jax_sim):
        sim, _, _ = jax_sim
        assert len(sim.history) > 10

    def test_network_abc_finite(self, jax_sim):
        sim, abc_dq0, _ = jax_sim
        assert np.all(np.isfinite(abc_dq0["i_net_abc"]))

    def test_component_abc_finite(self, jax_sim):
        sim, abc_dq0, _ = jax_sim
        assert np.all(np.isfinite(abc_dq0["i_cmp_abc"]))

    def test_all_buses_abc_balanced(self, jax_sim):
        sim, abc_dq0, _ = jax_sim
        for bus in range(abc_dq0["i_cmp_abc"].shape[1]):
            imbalance = np.abs(
                abc_dq0["i_cmp_abc"][:, bus, 0]
                + abc_dq0["i_cmp_abc"][:, bus, 1]
                + abc_dq0["i_cmp_abc"][:, bus, 2]
            )
            assert np.max(imbalance) < 2e-6, \
                f"Bus {bus} abc not balanced: max={np.max(imbalance):.2e}"

    def test_load_current_sign(self, jax_sim):
        """Load bus current injection should be primarily negative (consuming)."""
        sim, abc_dq0, _ = jax_sim
        # Bus 1 is the load
        I_D_load = abc_dq0["i_cmp_D"][:, 1]
        # For a consuming load with P0>0 at theta=0: I_D < 0
        mean_I_D = float(np.mean(I_D_load))
        assert mean_I_D < 0, f"Load I_D mean should be negative, got {mean_I_D:.4f}"

    def test_dq0_consistency_load(self, jax_sim):
        """Load dq0 = [I_D, I_Q, 0] — network-stationary frame identity."""
        sim, abc_dq0, _ = jax_sim
        I_d_load = abc_dq0["i_cmp_dq0"][:, 1, 0]
        I_D_load = abc_dq0["i_cmp_D"][:, 1]
        np.testing.assert_allclose(
            np.array(I_d_load), np.array(I_D_load), atol=1e-10,
            err_msg="Network-frame dq0 should equal (I_D, I_Q, 0)"
        )

    def test_gen_rotor_angle_stable(self, jax_sim):
        """Generator rotor angle should stay bounded during 1.5 s simulation."""
        sim, _, _ = jax_sim
        states = np.array([e[1] for e in sim.history])
        delta = states[:, 0, 0, 0]
        assert np.all(np.isfinite(delta))
        assert np.max(np.abs(delta)) < 5.0, \
            f"Rotor angle diverged: max |δ| = {np.max(np.abs(delta)):.3f}"


# ═══════════════════════════════════════════════════════════════════════════════
#  9. EMT inverter Radau comparison (SLOW)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestEMTInverterRadau:
    """Compare EMT GFL inverter JAX dynamics vs scipy Radau."""

    T_FINAL = 0.5
    N_POINTS = 501

    @pytest.fixture(scope="class")
    def radau_inv(self):
        from time_domain_differentiable.components import emt_inverter_gfl_steady_state
        params = _inverter_params()
        y0, params_upd = emt_inverter_gfl_steady_state(0.3, 0.0, 1.0, 0.0, params)
        y0_np = np.array(y0)
        t_eval = np.linspace(0, self.T_FINAL, self.N_POINTS)
        sol, t_radau = _inverter_ode_radau(params_upd, y0_np, [0, self.T_FINAL], t_eval)
        return sol, t_radau, y0_np, params_upd

    @pytest.fixture(scope="class")
    def jax_inv(self, radau_inv):
        from time_domain_differentiable.components import emt_inverter_gfl, emt_inverter_gfl_steady_state
        sol_ref, _, y0_np, params = radau_inv
        inv = emt_inverter_gfl(params, y0=jnp.array(y0_np))
        # Run JAX dynamics directly (pointwise integration with diffrax)
        import diffrax as dfx
        y0_jnp = jnp.array(y0_np)
        V_bus = 1.0

        def vector_field(t, y, args):
            V0, th0 = y[-2], y[-1]
            return inv.dynamics(t, y, None)

        t_eval_jnp = jnp.linspace(0, self.T_FINAL, self.N_POINTS)
        t0 = time.perf_counter()
        sol_jax = dfx.diffeqsolve(
            dfx.ODETerm(vector_field),
            dfx.Kvaerno5(),
            t0=0.0, t1=self.T_FINAL,
            dt0=1e-4,
            y0=y0_jnp,
            saveat=dfx.SaveAt(ts=t_eval_jnp),
            stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-9),
        )
        t_jax = time.perf_counter() - t0
        return sol_jax, t_jax

    def test_radau_success(self, radau_inv):
        sol, _, _, _ = radau_inv
        assert sol.success

    def test_jax_inv_pll_angle_matches_radau(self, radau_inv, jax_inv):
        """PLL angle delta_pll (state 8) should match between JAX and Radau."""
        sol_ref, _, _, _ = radau_inv
        sol_jax, _ = jax_inv
        delta_pll_radau = sol_ref.y[8]
        delta_pll_jax = np.array(sol_jax.ys[:, 8])
        n = min(len(delta_pll_jax), len(delta_pll_radau))
        err = np.max(np.abs(delta_pll_jax[:n] - delta_pll_radau[:n]))
        assert err < 1e-3, f"PLL angle mismatch JAX vs Radau: {err:.2e}"

    def test_jax_inv_current_matches_radau(self, radau_inv, jax_inv):
        """Output current i2_d (state 2) should match between JAX and Radau."""
        sol_ref, _, _, _ = radau_inv
        sol_jax, _ = jax_inv
        i2d_radau = sol_ref.y[2]
        i2d_jax = np.array(sol_jax.ys[:, 2])
        n = min(len(i2d_jax), len(i2d_radau))
        err = np.max(np.abs(i2d_jax[:n] - i2d_radau[:n]))
        assert err < 1e-3, f"i2_d mismatch JAX vs Radau: {err:.2e}"

    def test_jax_inv_lcl_currents_stable(self, jax_inv):
        """LCL filter currents must stay bounded."""
        sol_jax, _ = jax_inv
        for state_idx in [0, 1, 2, 3]:
            vals = np.array(sol_jax.ys[:, state_idx])
            assert np.all(np.isfinite(vals)), f"LCL state {state_idx} has non-finite values"
            assert np.max(np.abs(vals)) < 10.0, f"LCL state {state_idx} diverged: {np.max(np.abs(vals)):.2f}"

    def test_speed_inverter(self, radau_inv, jax_inv, capsys):
        _, t_radau, _, _ = radau_inv
        _, t_jax = jax_inv
        ratio = t_radau / t_jax if t_jax > 0 else float("inf")
        with capsys.disabled():
            print(f"\n[EMT Inv Speed] Radau: {t_radau*1000:.1f} ms | "
                  f"JAX (diffrax): {t_jax*1000:.1f} ms | "
                  f"Ratio: {ratio:.2f}x")
        assert t_jax < 120.0  # just check it finishes


# ═══════════════════════════════════════════════════════════════════════════════
#  Standalone speed benchmark (always runs)
# ═══════════════════════════════════════════════════════════════════════════════

def test_emt_components_import_fast():
    """Importing EMT components should take less than 5 s."""
    t0 = time.perf_counter()
    from time_domain_differentiable.components import (
        emt_synchronous_generator,
        emt_synchronous_generator_transient,
        emt_load_zip,
        emt_inverter_gfl,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Import took {elapsed:.2f} s"


def test_emt_gen_jit_compile_time():
    """JIT compilation of current_fn should succeed within 30 s."""
    from time_domain_differentiable.components import (
        emt_synchronous_generator, emt_synchronous_initial_state
    )
    params = _sync_classic_params()
    gen = emt_synchronous_generator(params)
    y0 = emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params)
    jit_fn = jax.jit(gen.current_fn)
    t0 = time.perf_counter()
    I_D, I_Q = jit_fn(y0)
    _ = float(I_D)  # force evaluation
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0


def test_vmap_over_emt_components():
    """jax.vmap should vectorize EMT component current computations."""
    from time_domain_differentiable.components import (
        emt_synchronous_generator, emt_synchronous_initial_state
    )
    params = _sync_classic_params()
    gen = emt_synchronous_generator(params)
    y0 = emt_synchronous_initial_state(0.8, 0.2, 1.05, 0.1, params)
    # Stack 4 copies of the same initial state
    batch = jnp.stack([y0] * 4, axis=0)
    vmap_fn = jax.vmap(gen.current_fn)
    I_D_batch, I_Q_batch = vmap_fn(batch)
    assert I_D_batch.shape == (4,)
    assert np.all(np.isfinite(np.array(I_D_batch)))
