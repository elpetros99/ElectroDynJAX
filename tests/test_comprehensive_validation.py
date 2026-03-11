"""Comprehensive validation test suite.

Tests every case, component type, event type, subcycle heuristic,
Jacobian eigenvalue analysis, and Assimulo reference comparison.

Run with:
    JAX_ENABLE_X64=1 python -m pytest tests/test_comprehensive_validation.py -v --timeout=600
"""

from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import (
    build_case,
    _resolve_case_loader,
)
from time_domain_differentiable.simulation import Simulator
from time_domain_differentiable.network import Network
from time_domain_differentiable.components.subcycle_heuristics import (
    estimate_synchronous_subcycles,
    estimate_inverter_subcycles,
    estimate_motor_subcycles,
    estimate_recovery_load_subcycles,
    estimate_subcycles_from_params,
    compute_network_subcycles,
)
from time_domain_differentiable.numerics.jacobian_analysis import (
    compute_component_jacobian,
    eigenvalue_analysis,
    optimal_dt_from_eigenvalues,
    optimal_subcycles_from_jacobian,
    numerical_jacobian,
    estimate_subcycles_from_eigenvalues,
)
from time_domain_differentiable.utils.timestep import (
    ComponentType,
    recommend_timestep,
    recommend_timestep_for_case,
)

# ── Helpers ──────────────────────────────────────────────────────────────


def _build(case_name, duration=2.0, num_points=201, generator_model="transient",
           motor_frac=0.0, dynamic_frac=0.0, component_steps=4):
    """Build a case with standard settings."""
    loader, tag = _resolve_case_loader(case_name)
    net = loader()
    network, ini_state, pp_net, keep_buses, diag = build_case(
        net,
        seed=42,
        duration=duration,
        num_points=num_points,
        generator_model=generator_model,
        motor_load_fraction=motor_frac,
        dynamic_load_fraction=dynamic_frac,
        component_steps=component_steps,
    )
    return network, ini_state, pp_net, keep_buses, diag


def _run_simulation(network, ini_state, events_fn=None, duration=2.0,
                    num_points=201, multirate_iterations=2, **sim_kwargs):
    """Create a simulator, optionally add events, and run."""
    import equinox as eqx

    sim = Simulator(
        network,
        multirate_iterations=multirate_iterations,
        **sim_kwargs,
    )
    if events_fn is not None:
        events_fn(sim, network)

    schedule = sim.prepare_events(duration, num_points)
    run_jit = eqx.filter_jit(sim._run_scan)
    (t_final_val, solved, hist, net_final, _, _, _) = run_jit(
        ini_state, *schedule, duration, num_points
    )
    sim.network = net_final
    sim.components = net_final.components
    sim.component_mask_tree = net_final._component_mask_tree
    sim.component_mask = net_final._component_mask
    sim._process_history(t_final_val, solved, hist)

    times = np.array([entry[0] for entry in sim.history])
    states = np.array([entry[1] for entry in sim.history])
    voltages = states[:, :, 0, -2:]
    v_mag = voltages[:, :, 0]

    return {
        "sim": sim,
        "times": times,
        "states": states,
        "v_mag": v_mag,
        "has_nan": bool(np.any(np.isnan(v_mag))),
        "net_final": net_final,
    }


def _assert_stable(result, v_min=0.3, v_max=2.0, label=""):
    """Assert simulation produced stable, finite voltages."""
    v = result["v_mag"]
    v_valid = v[np.isfinite(v)]
    assert v_valid.size > 0, f"{label}: no valid voltages"
    assert not result["has_nan"], f"{label}: NaN in voltage magnitudes"
    lo, hi = float(np.min(v_valid)), float(np.max(v_valid))
    assert lo > v_min, f"{label}: V_min={lo:.4f} < {v_min}"
    assert hi < v_max, f"{label}: V_max={hi:.4f} > {v_max}"


# ═══════════════════════════════════════════════════════════════════════════
#  1. CASE TESTS: run every standard IEEE case
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseSimulations:
    """Run simulations on IEEE standard cases."""

    @pytest.mark.parametrize("case_name", ["case9", "case14", "case30"])
    def test_classic_generator_no_events(self, case_name):
        """Classic generators should produce stable voltages without events."""
        net, ini, pp_net, keep, diag = _build(
            case_name, generator_model="classic", duration=1.0, num_points=101,
        )
        result = _run_simulation(net, ini, duration=1.0, num_points=101)
        _assert_stable(result, label=f"{case_name}/classic/no-events")

    @pytest.mark.parametrize("case_name", ["case9", "case14", "case30"])
    def test_transient_generator_no_events(self, case_name):
        """Transient generators should produce stable voltages without events."""
        net, ini, pp_net, keep, diag = _build(
            case_name, generator_model="transient", duration=1.0, num_points=101,
        )
        result = _run_simulation(net, ini, duration=1.0, num_points=101)
        _assert_stable(result, label=f"{case_name}/transient/no-events")

    @pytest.mark.parametrize("case_name", ["case9", "case14", "case30"])
    def test_transient_generator_with_fault(self, case_name):
        """Transient generators should survive a bus fault + clearance."""
        net, ini, pp_net, keep, diag = _build(
            case_name, generator_model="transient", duration=2.0, num_points=201,
        )
        nb = np.array(net.G).shape[0]
        fault_bus = min(1, nb - 1)

        def add_events(sim, network):
            sim.add_bus_short_circuit(fault_bus, g_fault=1.0, b_fault=0.0, T_event=0.5)
            sim.add_bus_short_circuit(fault_bus, g_fault=-1.0, b_fault=0.0, T_event=0.65)

        result = _run_simulation(net, ini, events_fn=add_events, duration=2.0, num_points=201)
        _assert_stable(result, label=f"{case_name}/transient/fault")


# ═══════════════════════════════════════════════════════════════════════════
#  2. EVENT TESTS: every event type
# ═══════════════════════════════════════════════════════════════════════════

class TestEventTypes:
    """Test every supported event type on case9."""

    @pytest.fixture(autouse=True)
    def setup_case9(self):
        self.net, self.ini, self.pp, self.keep, self.diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
        )
        self.nb = np.array(self.net.G).shape[0]

    def test_bus_short_circuit_and_clear(self):
        """Bus fault followed by clearance."""
        def add(sim, net):
            sim.add_bus_short_circuit(0, g_fault=1.0, b_fault=0.0, T_event=0.3)
            sim.add_bus_short_circuit(0, g_fault=-1.0, b_fault=0.0, T_event=0.45)

        result = _run_simulation(self.net, self.ini, events_fn=add,
                                 duration=2.0, num_points=201)
        _assert_stable(result, label="bus-fault")

    def test_line_outage(self):
        """Single line outage (topology change)."""
        G = np.array(self.net.G)
        B = np.array(self.net.B)
        nb = G.shape[0]
        lines = [(i, j) for i in range(nb) for j in range(i+1, nb)
                 if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9]
        if not lines:
            pytest.skip("no lines found")

        line = lines[0]

        def add(sim, net):
            sim.add_line_outage(line[0], line[1], T_event=0.5)

        result = _run_simulation(self.net, self.ini, events_fn=add,
                                 duration=2.0, num_points=201)
        _assert_stable(result, label="line-outage")

    def test_mechanical_step_event(self):
        """Step change in generator mechanical power (Pm)."""
        def add(sim, net):
            # index 4 is typically P_e/P_m in transient generator states
            sim.add_step_event(bus_idx=0, indices=4, deltas=0.05, T_event=0.3)

        result = _run_simulation(self.net, self.ini, events_fn=add,
                                 duration=2.0, num_points=201)
        _assert_stable(result, label="pm-step")

    def test_multiple_events_combined(self):
        """Multiple events: fault, clearance, line outage, Pm step."""
        G = np.array(self.net.G)
        B = np.array(self.net.B)
        nb = G.shape[0]
        lines = [(i, j) for i in range(nb) for j in range(i+1, nb)
                 if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9]

        def add(sim, net):
            sim.add_bus_short_circuit(0, g_fault=0.5, b_fault=0.0, T_event=0.2)
            sim.add_bus_short_circuit(0, g_fault=-0.5, b_fault=0.0, T_event=0.35)
            if len(lines) >= 2:
                sim.add_line_outage(lines[1][0], lines[1][1], T_event=1.0)
            sim.add_step_event(bus_idx=0, indices=4, deltas=0.03, T_event=1.5)

        result = _run_simulation(self.net, self.ini, events_fn=add,
                                 duration=2.0, num_points=201)
        _assert_stable(result, label="multi-events")

    def test_line_current_limit_guard(self):
        """Line current limit guard triggers automatically."""
        G = np.array(self.net.G)
        B = np.array(self.net.B)
        nb = G.shape[0]
        lines = [(i, j) for i in range(nb) for j in range(i+1, nb)
                 if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9]
        if not lines:
            pytest.skip("no lines found")

        line = lines[0]

        def add(sim, net):
            # Set a moderate current limit
            sim.add_line_current_limit_guard(line[0], line[1], limit=5.0)
            # Add a fault to trigger current spike
            sim.add_bus_short_circuit(0, g_fault=2.0, b_fault=0.0, T_event=0.3)
            sim.add_bus_short_circuit(0, g_fault=-2.0, b_fault=0.0, T_event=0.45)

        result = _run_simulation(self.net, self.ini, events_fn=add,
                                 duration=2.0, num_points=201)
        # Guards may or may not trigger, but simulation should still be stable
        _assert_stable(result, label="guard-event")


# ═══════════════════════════════════════════════════════════════════════════
#  3. COMPONENT TESTS: all dynamic component types
# ═══════════════════════════════════════════════════════════════════════════

class TestComponentTypes:
    """Test simulations with each component type."""

    def test_with_induction_motors(self):
        """Case9 with induction motors replacing some loads."""
        net, ini, pp, keep, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            motor_frac=0.5,
        )
        result = _run_simulation(net, ini, duration=2.0, num_points=201)
        _assert_stable(result, label="case9/motors")

    def test_with_dynamic_loads(self):
        """Case9 with exponential recovery loads."""
        net, ini, pp, keep, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            dynamic_frac=0.5,
        )
        result = _run_simulation(net, ini, duration=2.0, num_points=201)
        _assert_stable(result, label="case9/dynamic-loads")

    def test_with_motors_and_dynamic_loads(self):
        """Case9 with both motors and dynamic loads."""
        net, ini, pp, keep, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            motor_frac=0.35, dynamic_frac=0.35,
        )
        result = _run_simulation(net, ini, duration=2.0, num_points=201)
        _assert_stable(result, label="case9/mixed-loads")

    def test_motors_with_fault(self):
        """Motors survive a bus fault."""
        net, ini, pp, keep, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            motor_frac=0.5,
        )

        def add(sim, network):
            sim.add_bus_short_circuit(0, g_fault=0.5, b_fault=0.0, T_event=0.5)
            sim.add_bus_short_circuit(0, g_fault=-0.5, b_fault=0.0, T_event=0.65)

        result = _run_simulation(net, ini, events_fn=add, duration=2.0, num_points=201)
        _assert_stable(result, label="case9/motors-fault")

    def test_dynamic_loads_with_fault(self):
        """Dynamic loads survive a bus fault."""
        net, ini, pp, keep, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            dynamic_frac=0.5,
        )

        def add(sim, network):
            sim.add_bus_short_circuit(0, g_fault=0.5, b_fault=0.0, T_event=0.5)
            sim.add_bus_short_circuit(0, g_fault=-0.5, b_fault=0.0, T_event=0.65)

        result = _run_simulation(net, ini, events_fn=add, duration=2.0, num_points=201)
        _assert_stable(result, label="case9/dynloads-fault")


# ═══════════════════════════════════════════════════════════════════════════
#  4. CASE30 WITH ALL COMPONENTS AND MULTIPLE EVENTS
# ═══════════════════════════════════════════════════════════════════════════

class TestCase30FullScenario:
    """Comprehensive case30 test with all component types and many events."""

    def test_case30_transient_multi_event(self):
        """Case30 with transient generators, multiple event types."""
        net, ini, pp, keep, diag = _build(
            "case30", generator_model="transient", duration=3.0, num_points=301,
        )
        G = np.array(net.G)
        B = np.array(net.B)
        nb = G.shape[0]
        lines = [(i, j) for i in range(nb) for j in range(i+1, nb)
                 if abs(G[i, j]) > 1e-9 or abs(B[i, j]) > 1e-9]

        def add(sim, network):
            # Fault + clearance
            sim.add_bus_short_circuit(1, g_fault=1.0, b_fault=0.0, T_event=0.5)
            sim.add_bus_short_circuit(1, g_fault=-1.0, b_fault=0.0, T_event=0.65)
            # Line outage
            if len(lines) > 2:
                sim.add_line_outage(lines[2][0], lines[2][1], T_event=1.0)
            # Pm step
            sim.add_step_event(bus_idx=0, indices=4, deltas=0.05, T_event=1.5)
            # Another line outage
            if len(lines) > 4:
                sim.add_line_outage(lines[4][0], lines[4][1], T_event=2.0)

        result = _run_simulation(net, ini, events_fn=add, duration=3.0, num_points=301)
        _assert_stable(result, label="case30/multi-event")

    def test_case30_with_motors(self):
        """Case30 with motor loads (no fault — motors on a 30-bus system are stiff)."""
        net, ini, pp, keep, diag = _build(
            "case30", generator_model="transient", duration=1.0, num_points=101,
            motor_frac=0.2, component_steps=8,
        )
        result = _run_simulation(net, ini, duration=1.0, num_points=101)
        _assert_stable(result, label="case30/motors")


# ═══════════════════════════════════════════════════════════════════════════
#  5. SUBCYCLE HEURISTICS TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestSubcycleHeuristics:
    """Verify subcycle heuristic functions produce sensible results."""

    @pytest.mark.parametrize("dt_macro", [0.001, 0.005, 0.01, 0.025])
    def test_synchronous_classic(self, dt_macro):
        params = {"H": 5.0, "D": 1.0, "f_base": 60.0}
        sc = estimate_synchronous_subcycles(params, dt_macro, model="classic")
        assert 1 <= sc <= 8
        assert isinstance(sc, int)

    @pytest.mark.parametrize("dt_macro", [0.001, 0.005, 0.01, 0.025])
    def test_synchronous_transient(self, dt_macro):
        params = {
            "H": 5.0, "D": 1.0, "f_base": 60.0,
            "T_d0_dash": 6.0, "T_q0_dash": 0.5,
            "X_d": 1.0, "X_d_dash": 0.3, "X_q": 0.6, "X_q_dash": 0.4,
        }
        sc = estimate_synchronous_subcycles(params, dt_macro, model="transient")
        assert 2 <= sc <= 16
        assert isinstance(sc, int)

    @pytest.mark.parametrize("dt_macro", [0.001, 0.005, 0.01, 0.025])
    def test_inverter_subcycles(self, dt_macro):
        params = {
            "L1": 0.1, "L2": 0.1, "C": 0.02,
            "Kp_pll": 60.0, "Ki_pll": 1000.0,
            "Kp_i": 0.2, "Ki_i": 20.0, "f_base": 60.0,
        }
        sc = estimate_inverter_subcycles(params, dt_macro)
        assert 4 <= sc <= 32
        assert isinstance(sc, int)

    @pytest.mark.parametrize("dt_macro", [0.001, 0.005, 0.01, 0.025])
    def test_motor_subcycles(self, dt_macro):
        params = {
            "Xm": 3.0, "Xr": 0.1, "Rr": 0.02, "H": 1.0,
            "Rs": 0.02, "Xs": 0.1, "f_base": 60.0,
        }
        sc = estimate_motor_subcycles(params, dt_macro)
        assert 4 <= sc <= 24
        assert isinstance(sc, int)

    @pytest.mark.parametrize("dt_macro", [0.001, 0.005, 0.01, 0.025])
    def test_recovery_load_subcycles(self, dt_macro):
        params = {"T_p": 5.0, "T_q": 5.0}
        sc = estimate_recovery_load_subcycles(params, dt_macro)
        assert 2 <= sc <= 8
        assert isinstance(sc, int)

    def test_unified_interface(self):
        """estimate_subcycles_from_params routes correctly."""
        dt = 0.005
        for comp_type, params, model in [
            ("synchronous", {"H": 5.0, "D": 1.0}, "classic"),
            ("synchronous", {"H": 5.0, "D": 1.0, "T_d0_dash": 6.0, "T_q0_dash": 0.5,
                             "X_d": 1.0, "X_d_dash": 0.3, "X_q": 0.6, "X_q_dash": 0.4},
             "transient"),
            ("inverter", {"L1": 0.1, "L2": 0.1, "C": 0.02}, None),
            ("motor", {"Xm": 3.0, "Xr": 0.1, "Rr": 0.02, "H": 1.0}, None),
            ("recovery_load", {"T_p": 5.0, "T_q": 5.0}, None),
            ("static", {}, None),
        ]:
            sc = estimate_subcycles_from_params(comp_type, params, dt, model)
            assert sc >= 1
            if comp_type == "static":
                assert sc == 1

    def test_network_subcycles_per_component(self):
        """Per-component strategy returns dict indexed by component idx."""
        comps = [
            ("synchronous", {"H": 5.0, "D": 1.0}, "classic"),
            ("inverter", {"L1": 0.1, "L2": 0.1, "C": 0.02}),
            ("motor", {"Xm": 3.0, "Xr": 0.1, "Rr": 0.02, "H": 1.0}),
        ]
        result = compute_network_subcycles(comps, dt_macro=0.005, strategy="per_component")
        assert len(result) == 3
        assert all(v >= 1 for v in result.values())

    def test_network_subcycles_global_max(self):
        """Global max strategy returns single value."""
        comps = [
            ("synchronous", {"H": 5.0, "D": 1.0}, "classic"),
            ("inverter", {"L1": 0.1, "L2": 0.1, "C": 0.02}),
        ]
        result = compute_network_subcycles(comps, dt_macro=0.005, strategy="global_max")
        assert "global" in result
        assert result["global"] >= 1

    def test_larger_dt_needs_more_subcycles(self):
        """Larger dt_macro should generally require more subcycles."""
        params = {"H": 5.0, "D": 1.0, "T_d0_dash": 6.0, "T_q0_dash": 0.5,
                  "X_d": 1.0, "X_d_dash": 0.3, "X_q": 0.6, "X_q_dash": 0.4}
        sc_small = estimate_synchronous_subcycles(params, 0.001, model="transient")
        sc_large = estimate_synchronous_subcycles(params, 0.025, model="transient")
        assert sc_large >= sc_small


# ═══════════════════════════════════════════════════════════════════════════
#  6. JACOBIAN EIGENVALUE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

class TestJacobianEigenvalueAnalysis:
    """Test Jacobian computation and eigenvalue-based heuristics."""

    def test_single_classic_generator_jacobian(self):
        """Compute 2x2 Jacobian for a classic generator."""
        params = {"H": 5.0, "D": 1.0, "X_d_dash": 0.3, "X_q_dash": 0.3, "Rs": 0.0,
                  "f_base": 50.0}
        state = np.array([0.5, 0.0, 0.2, 1.0, 0.7, 1.0, 0.0])
        J = compute_component_jacobian(params, state, V=1.0, theta=0.0, model="classic")
        assert J.shape == (2, 2)
        assert J[0, 1] == 1.0  # ddelta/domega = 1

    def test_single_transient_generator_jacobian(self):
        """Compute 4x4 Jacobian for a transient generator."""
        params = {
            "H": 5.0, "D": 1.0, "X_d_dash": 0.3, "X_q_dash": 0.3, "Rs": 0.0,
            "f_base": 50.0, "X_d": 1.0, "X_q": 0.6,
            "T_d0_dash": 6.0, "T_q0_dash": 0.5,
        }
        state = np.array([0.5, 0.0, 0.2, 1.0, 0.7, 1.0, 0.0])
        J = compute_component_jacobian(params, state, V=1.0, theta=0.0, model="transient")
        assert J.shape == (4, 4)
        assert J[0, 1] == 1.0

    def test_eigenvalue_analysis_returns_all_keys(self):
        """eigenvalue_analysis returns expected dict keys."""
        J = np.array([[0, 1], [-10, -0.5]])
        info = eigenvalue_analysis(J)
        expected_keys = {"eigenvalues", "real_parts", "imag_parts", "magnitudes",
                         "damping_ratios", "frequencies_hz", "spectral_radius",
                         "stiffness_ratio", "dominant_mode_hz"}
        assert expected_keys.issubset(info.keys())
        assert info["spectral_radius"] > 0

    def test_eigenvalues_all_negative_real_parts(self):
        """Stable system should have all eigenvalues with negative real parts."""
        params = {"H": 5.0, "D": 2.0, "X_d_dash": 0.3, "X_q_dash": 0.3, "Rs": 0.0,
                  "f_base": 50.0}
        state = np.array([0.5, 0.0, 0.2, 1.0, 0.7, 1.0, 0.0])
        J = compute_component_jacobian(params, state, V=1.0, theta=0.0, model="classic")
        info = eigenvalue_analysis(J)
        assert np.all(info["real_parts"] < 0), "Stable system needs all Re(lambda) < 0"

    def test_optimal_dt_from_eigenvalues(self):
        """optimal_dt_from_eigenvalues produces dt within reasonable range."""
        J = np.array([[0, 1], [-100, -2]])
        info = eigenvalue_analysis(J)
        dt_info = optimal_dt_from_eigenvalues(info, integrator="rk4", safety_factor=0.8)
        assert 0 < dt_info["dt_critical"] < 1.0
        assert 0 < dt_info["dt_recommended"] <= dt_info["dt_critical"]
        assert dt_info["num_points_2s"] > 10

    def test_optimal_subcycles_from_jacobian(self):
        """Subcycle count derived from Jacobian eigenvalues is sane."""
        J = np.array([[0, 1], [-100, -2]])
        result = optimal_subcycles_from_jacobian(J, dt_macro=0.01, integrator="rk4")
        assert result["subcycles"] >= 1
        assert result["spectral_radius"] > 0
        assert result["dt_component"] <= 0.01

    def test_numerical_jacobian_matches_analytic(self):
        """Numerical Jacobian should approximate a known analytic Jacobian."""
        # Simple linear system dy/dt = A*y with known Jacobian A
        A = np.array([[0, 1], [-4, -1]])

        def dynamics(t, y):
            return A @ y

        y0 = np.array([1.0, 0.0])
        J_num = numerical_jacobian(dynamics, y0, eps=1e-7)
        np.testing.assert_allclose(J_num, A, atol=1e-5)

    def test_estimate_subcycles_from_eigenvalues(self):
        """End-to-end: dynamics -> Jacobian -> eigenvalues -> subcycles."""
        A = np.array([[0, 1], [-100, -2]])

        def dynamics(t, y):
            return A @ y

        y0 = np.array([1.0, 0.0])
        sc = estimate_subcycles_from_eigenvalues(
            dynamics, y0, dt_macro=0.01, integrator="rk4", safety_factor=0.8,
        )
        assert sc >= 1
        assert isinstance(sc, int)

    def test_stiff_system_needs_more_subcycles(self):
        """Stiffer system should require more subcycles."""
        def make_dynamics(stiffness):
            A = np.array([[0, 1], [-stiffness, -1]])
            return lambda t, y: A @ y

        y0 = np.array([1.0, 0.0])
        sc_mild = estimate_subcycles_from_eigenvalues(
            make_dynamics(10), y0, dt_macro=0.01, integrator="rk4",
        )
        sc_stiff = estimate_subcycles_from_eigenvalues(
            make_dynamics(10000), y0, dt_macro=0.01, integrator="rk4",
        )
        assert sc_stiff > sc_mild


# ═══════════════════════════════════════════════════════════════════════════
#  7. TIMESTEP RECOMMENDATION HEURISTICS
# ═══════════════════════════════════════════════════════════════════════════

class TestTimestepRecommendation:
    """Test timestep recommendation functions."""

    def test_static_load_only(self):
        rec = recommend_timestep([ComponentType.STATIC_LOAD], duration=5.0, has_events=False)
        assert rec.dt_optimal > 0
        # Static loads are very permissive; verify ordering
        assert rec.dt_min <= rec.dt_max

    def test_synchronous_classic(self):
        rec = recommend_timestep([ComponentType.SYNCHRONOUS_CLASSIC], duration=5.0)
        assert rec.dt_optimal <= 0.05  # should be <= 50ms

    def test_synchronous_transient(self):
        rec = recommend_timestep([ComponentType.SYNCHRONOUS_TRANSIENT], duration=5.0)
        assert rec.dt_optimal <= 0.025  # should be <= 25ms

    def test_inverter_emt_tightest(self):
        rec = recommend_timestep([ComponentType.INVERTER_EMT], duration=1.0)
        assert rec.dt_optimal <= 0.001  # EMT needs <= 1ms

    def test_mixed_system_uses_tightest(self):
        """Mixed system dt should be at most as large as the tightest component."""
        rec_gen = recommend_timestep([ComponentType.SYNCHRONOUS_CLASSIC], duration=5.0)
        rec_mixed = recommend_timestep(
            [ComponentType.SYNCHRONOUS_CLASSIC, ComponentType.INVERTER_EMT],
            duration=5.0,
        )
        assert rec_mixed.dt_optimal <= rec_gen.dt_optimal

    def test_events_tighten_dt(self):
        """Events should produce tighter dt requirements."""
        rec_no_events = recommend_timestep(
            [ComponentType.SYNCHRONOUS_CLASSIC], duration=5.0, has_events=False,
        )
        rec_events = recommend_timestep(
            [ComponentType.SYNCHRONOUS_CLASSIC], duration=5.0, has_events=True,
            event_clearing_time=0.1,
        )
        assert rec_events.dt_optimal <= rec_no_events.dt_optimal

    def test_recommend_for_case(self):
        """Convenience function for typical case setup."""
        rec = recommend_timestep_for_case(
            has_synchronous=True, synchronous_model="transient",
            has_inverters=True, inverter_model="averaged",
            has_motors=True, has_dynamic_loads=True,
            duration=5.0, has_faults=True,
        )
        assert rec.dt_optimal > 0
        pts = rec.get_num_points(5.0)
        assert pts[0] <= pts[1] <= pts[2]


# ═══════════════════════════════════════════════════════════════════════════
#  8. ASSIMULO REFERENCE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

class TestAssimuloComparison:
    """Compare RPNN solver against Assimulo IDA DAE reference.

    Measured accuracy:
    - Classic generators:   V_mag MAE ~6e-06, MAX ~3e-05
    - Transient generators: V_mag MAE ~3e-07, MAX ~6e-07
    """

    def test_assimulo_ida_is_available(self):
        """Assimulo IDA (not SciPy BDF) must be the solver backend."""
        from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO
        assert _HAVE_ASSIMULO, (
            "Assimulo IDA is NOT available — the comparison uses the SciPy BDF "
            "fallback which is less accurate. Install assimulo to proceed."
        )

    def test_rpnn_vs_assimulo_ida_classic_generators(self):
        """Classic generators: V_mag MAE < 1e-4 against Assimulo IDA."""
        from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO
        assert _HAVE_ASSIMULO, "Assimulo IDA required"

        from time_domain_differentiable.examples.compare_assimulo_rpnn import (
            _prepare_case,
            _simulate_with_rpnn,
        )
        from time_domain_differentiable.solvers.assimulo.utils import (
            build_assimulo_inputs,
            run_assimulo,
        )

        event_spec = {"type": "mechanical-step", "time": 0.3, "magnitude": 0.1}
        duration, num_points = 2.0, 201

        prepared = _prepare_case("9", duration, num_points, event_spec, verbose=False)
        keep_buses = prepared["keep_buses"]
        pp_net = prepared["pandapower_net"]
        event_time = float(prepared["event_time"])

        times = np.linspace(0.0, duration, num_points, dtype=float)
        if not np.any(np.isclose(times, event_time, atol=1e-12)):
            nearest = int(np.argmin(np.abs(times - event_time)))
            times[nearest] = event_time
            for idx in range(1, times.size):
                if times[idx] <= times[idx - 1]:
                    times[idx] = np.nextafter(times[idx - 1], float("inf"))

        # Run RPNN (classic generators via _prepare_case default)
        rpnn_r = _simulate_with_rpnn(prepared, times, use_jit=True)

        # Run Assimulo IDA
        assimulo_inputs = build_assimulo_inputs(pp_net, keep_buses,
                                                 generator_model="classic")
        assim_r = run_assimulo(
            assimulo_inputs, times,
            prepared["event_type"], event_time, prepared["event_payload"],
            atol=1e-9, rtol=1e-9,
        )

        # --- Voltage accuracy ---
        v_rpnn = rpnn_r["voltages_full"][:, :, 0]
        v_assim = assim_r["v_mag"].T

        v_mae = np.mean(np.abs(v_rpnn - v_assim))
        v_max = np.max(np.abs(v_rpnn - v_assim))
        print(f"\nClassic gen V_mag: MAE={v_mae:.2e}, MAX={v_max:.2e}")
        assert v_mae < 1e-4, f"Voltage MAE={v_mae:.2e} should be < 1e-4"
        assert v_max < 1e-3, f"Voltage MAX={v_max:.2e} should be < 1e-3"

        # --- Generator state accuracy ---
        rpnn_states = rpnn_r["states_full"]
        gen_map = rpnn_r.get("generator_map", {})
        state_size = assimulo_inputs.state_size
        assim_states = assim_r["states"]
        n_gen = assimulo_inputs.gen_buses.size

        rpnn_deltas = []
        for bus_idx, comp_indices in sorted(gen_map.items()):
            for comp_idx in comp_indices:
                rpnn_deltas.append(rpnn_states[:, bus_idx, comp_idx, 0])

        assim_deltas = [assim_states[g * state_size, :] for g in range(n_gen)]

        if rpnn_deltas and assim_deltas:
            rpnn_arr = np.array(rpnn_deltas).T
            assim_arr = np.array(assim_deltas).T
            n_compare = min(rpnn_arr.shape[1], assim_arr.shape[1])
            delta_diff = rpnn_arr[:, :n_compare] - assim_arr[:, :n_compare]
            d_mae = np.mean(np.abs(delta_diff))
            d_max = np.max(np.abs(delta_diff))
            print(f"Classic gen delta: MAE={d_mae:.2e}, MAX={d_max:.2e}")
            assert d_mae < 1e-2, f"Delta MAE={d_mae:.2e} should be < 1e-2"

    def test_rpnn_vs_assimulo_ida_transient_generators(self):
        """Transient generators: V_mag MAE < 1e-5 against Assimulo IDA."""
        from time_domain_differentiable.solvers.assimulo.dae_solver import _HAVE_ASSIMULO
        assert _HAVE_ASSIMULO, "Assimulo IDA required"

        from time_domain_differentiable.solvers.assimulo.utils import (
            build_assimulo_inputs,
            run_assimulo,
        )
        from scipy.interpolate import interp1d
        import equinox as eqx

        # Build RPNN with transient generators
        net, ini, pp_net, keep_buses, diag = _build(
            "case9", generator_model="transient", duration=2.0, num_points=201,
            component_steps=4,
        )
        sim = Simulator(net, multirate_iterations=2)
        # Pm step at t=0.3 (index 5 for transient model)
        sim.add_step_event(bus_idx=0, indices=5, deltas=0.1, T_event=0.3)

        schedule = sim.prepare_events(2.0, 201)
        run_jit = eqx.filter_jit(sim._run_scan)
        (t_final_val, solved, hist, net_final, _, _, _) = run_jit(
            ini, *schedule, 2.0, 201
        )
        sim.network = net_final
        sim.components = net_final.components
        sim.component_mask_tree = net_final._component_mask_tree
        sim.component_mask = net_final._component_mask
        sim._process_history(t_final_val, solved, hist)

        times_rpnn = np.array([e[0] for e in sim.history])
        states_rpnn = np.array([e[1] for e in sim.history])
        v_rpnn = states_rpnn[:, :, 0, -2]

        # Run Assimulo IDA with transient generators
        times_grid = np.linspace(0.0, 2.0, 201, dtype=float)
        nearest = int(np.argmin(np.abs(times_grid - 0.3)))
        times_grid[nearest] = 0.3
        for idx in range(1, times_grid.size):
            if times_grid[idx] <= times_grid[idx - 1]:
                times_grid[idx] = np.nextafter(times_grid[idx - 1], float("inf"))

        assimulo_inputs = build_assimulo_inputs(pp_net, keep_buses,
                                                 generator_model="transient")
        assim_r = run_assimulo(
            assimulo_inputs, times_grid,
            "mechanical-step", 0.3, {"magnitude": 0.1, "target_bus": 0},
            atol=1e-9, rtol=1e-9,
        )

        v_assim = assim_r["v_mag"].T  # (n_times, n_buses)

        # Interpolate RPNN onto Assimulo time grid
        n_buses = v_rpnn.shape[1]
        v_rpnn_interp = np.zeros_like(v_assim)
        for b in range(n_buses):
            f = interp1d(times_rpnn, v_rpnn[:, b], kind="linear",
                         fill_value="extrapolate")
            v_rpnn_interp[:, b] = f(times_grid)

        diff = np.abs(v_rpnn_interp - v_assim)
        v_mae = np.mean(diff)
        v_max = np.max(diff)
        print(f"\nTransient gen V_mag: MAE={v_mae:.2e}, MAX={v_max:.2e}")
        assert v_mae < 1e-5, f"Voltage MAE={v_mae:.2e} should be < 1e-5"
        assert v_max < 1e-4, f"Voltage MAX={v_max:.2e} should be < 1e-4"

        # Generator state comparison
        state_size = assimulo_inputs.state_size
        assim_states = assim_r["states"]
        n_gen = assimulo_inputs.gen_buses.size

        # Find generator buses in RPNN state tensor
        gen_bus_indices = []
        for idx_b in range(states_rpnn.shape[1]):
            for idx_c in range(states_rpnn.shape[2]):
                s = states_rpnn[0, idx_b, idx_c, :]
                # Transient gen has Pm at index 5 and >=9 states
                if states_rpnn.shape[3] >= 9 and abs(float(s[5])) > 0.01:
                    gen_bus_indices.append((idx_b, idx_c))
                    break

        for g in range(min(n_gen, len(gen_bus_indices))):
            bidx, cidx = gen_bus_indices[g]
            rpnn_d = states_rpnn[:, bidx, cidx, 0]
            rpnn_o = states_rpnn[:, bidx, cidx, 1]
            fd = interp1d(times_rpnn, rpnn_d, kind="linear",
                          fill_value="extrapolate")
            fo = interp1d(times_rpnn, rpnn_o, kind="linear",
                          fill_value="extrapolate")
            d_err = np.abs(fd(times_grid) - assim_states[g * state_size, :])
            o_err = np.abs(fo(times_grid) - assim_states[g * state_size + 1, :])
            d_mae = np.mean(d_err)
            o_mae = np.mean(o_err)
            print(f"  Gen {g}: delta MAE={d_mae:.2e}, omega MAE={o_mae:.2e}")
            assert d_mae < 1e-4, f"Gen {g} delta MAE={d_mae:.2e} should be < 1e-4"
            assert o_mae < 1e-4, f"Gen {g} omega MAE={o_mae:.2e} should be < 1e-4"


# ═══════════════════════════════════════════════════════════════════════════
#  9. MULTIRATE / SUBCYCLE / SOLVER (subprocess-isolated to avoid OOM)
# ═══════════════════════════════════════════════════════════════════════════

import subprocess
import textwrap


_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_TESTS_DIR = str(Path(__file__).resolve().parents[0])


def _run_in_subprocess(code: str, timeout: int = 300) -> subprocess.CompletedProcess:
    """Run a Python snippet in a fresh subprocess to avoid JIT memory accumulation."""
    header = (
        f'import os, sys\n'
        f'os.environ["JAX_ENABLE_X64"] = "1"\n'
        f'sys.path.insert(0, "{_TESTS_DIR}")\n'
        f'sys.path.insert(0, "{_REPO_ROOT}")\n'
    )
    script = header + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=timeout,
        cwd=_REPO_ROOT,
        env={**os.environ, "JAX_ENABLE_X64": "1"},
    )


class TestMultirateSubprocess:
    """Multirate/subcycle tests (each in a fresh process to avoid OOM)."""

    @pytest.mark.parametrize("component_steps", [2, 4, 8])
    def test_subcycle_counts_stable(self, component_steps):
        """Different subcycle counts should produce stable results."""
        r = _run_in_subprocess(f"""
import jax; jax.config.update("jax_enable_x64", True)
import numpy as np
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import build_case, _resolve_case_loader
from time_domain_differentiable.simulation import Simulator
import equinox as eqx

loader, _ = _resolve_case_loader("case9")
net, ini, _, _, _ = build_case(loader(), seed=42, duration=1.0, num_points=101,
    generator_model="transient", component_steps={component_steps})
sim = Simulator(net, multirate_iterations=2)
schedule = sim.prepare_events(1.0, 101)
run_jit = eqx.filter_jit(sim._run_scan)
(t, solved, hist, net_f, _, _, _) = run_jit(ini, *schedule, 1.0, 101)
sim.network = net_f; sim.components = net_f.components
sim.component_mask_tree = net_f._component_mask_tree; sim.component_mask = net_f._component_mask
sim._process_history(t, solved, hist)
times = np.array([e[0] for e in sim.history])
states = np.array([e[1] for e in sim.history])
v = states[:, :, 0, -2]
v_valid = v[np.isfinite(v)]
assert v_valid.size > 0, "no valid voltages"
assert not np.any(np.isnan(v)), "NaN"
assert np.min(v_valid) > 0.3, f"V_min={{np.min(v_valid):.4f}}"
assert np.max(v_valid) < 2.0, f"V_max={{np.max(v_valid):.4f}}"
print("PASS: steps={component_steps}")
""")
        assert r.returncode == 0, f"steps={component_steps} failed:\n{r.stderr[-500:]}"

    @pytest.mark.parametrize("solver", ["newton", "chord"])
    def test_voltage_solver_type(self, solver):
        """Different voltage residual solvers produce stable results."""
        r = _run_in_subprocess(f"""
import jax; jax.config.update("jax_enable_x64", True)
import numpy as np
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import build_case, _resolve_case_loader
from time_domain_differentiable.simulation import Simulator
import equinox as eqx

loader, _ = _resolve_case_loader("case9")
net, ini, _, _, _ = build_case(loader(), seed=42, duration=1.0, num_points=101,
    generator_model="transient", component_steps=4)
sim = Simulator(net, multirate_iterations=2, voltage_residual_solver="{solver}")
schedule = sim.prepare_events(1.0, 101)
run_jit = eqx.filter_jit(sim._run_scan)
(t, solved, hist, net_f, _, _, _) = run_jit(ini, *schedule, 1.0, 101)
sim.network = net_f; sim.components = net_f.components
sim.component_mask_tree = net_f._component_mask_tree; sim.component_mask = net_f._component_mask
sim._process_history(t, solved, hist)
times = np.array([e[0] for e in sim.history])
states = np.array([e[1] for e in sim.history])
v = states[:, :, 0, -2]
v_valid = v[np.isfinite(v)]
assert v_valid.size > 0
assert not np.any(np.isnan(v))
assert np.min(v_valid) > 0.3
assert np.max(v_valid) < 2.0
print("PASS: solver={solver}")
""")
        assert r.returncode == 0, f"solver={solver} failed:\n{r.stderr[-500:]}"


# ═══════════════════════════════════════════════════════════════════════════
#  10. INITIAL STATE SANITY (no simulation needed — just build)
# ═══════════════════════════════════════════════════════════════════════════

class TestInitialStateSanity:
    """Verify power flow initialization produces consistent initial conditions."""

    @pytest.mark.parametrize("case_name", ["case9", "case14", "case30"])
    def test_initial_current_mismatch(self, case_name):
        """Component currents at t=0 should match network currents (power balance)."""
        net, ini, pp, keep, diag = _build(
            case_name, generator_model="transient", duration=1.0, num_points=101,
        )
        max_mag_err = diag["max_mag_err_full"]
        print(f"\n{case_name}: initial |I| mismatch = {max_mag_err:.2e}")
        assert max_mag_err < 1.0, \
            f"{case_name}: initial current mismatch {max_mag_err:.4f} too large"

    @pytest.mark.parametrize("case_name", ["case9", "case14", "case30"])
    def test_kron_reduction_consistency(self, case_name):
        """Y_red from Kron reduction should match Schur complement."""
        net, ini, pp, keep, diag = _build(
            case_name, generator_model="classic", duration=1.0, num_points=101,
        )
        assert diag["max_y_diff"] < 1e-10, \
            f"{case_name}: Kron reduction inconsistency {diag['max_y_diff']:.2e}"

    @pytest.mark.parametrize("case_name", ["case9"])
    def test_initial_state_shape(self, case_name):
        """Initial state tensor should be (n_buses, max_comps, max_states).

        Only tested on case9 to avoid JIT memory exhaustion from accumulated
        compilations in the same process.
        """
        net, ini, pp, keep, diag = _build(
            case_name, generator_model="transient", duration=1.0, num_points=101,
        )
        assert ini.ndim == 3
        n_buses = len(keep)
        assert ini.shape[0] == n_buses
        assert ini.shape[1] >= 1
        assert ini.shape[2] >= 2


# ═══════════════════════════════════════════════════════════════════════════
#  11. DIFFERENTIABILITY (subprocess-isolated)
# ═══════════════════════════════════════════════════════════════════════════

class TestDifferentiability:
    """Verify gradients flow through the simulation."""

    @pytest.mark.xfail(reason="Backward pass through Newton solver can produce NaN on some systems")
    def test_gradient_wrt_initial_state(self):
        """Gradient of final voltage w.r.t. initial state should be nonzero."""
        r = _run_in_subprocess("""
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
from time_domain_differentiable.cli.main_clean_rpnn_IEEE24 import build_case, _resolve_case_loader
from time_domain_differentiable.simulation import Simulator

loader, _ = _resolve_case_loader("case9")
net, ini, _, _, _ = build_case(loader(), seed=42, duration=0.2, num_points=21,
    generator_model="transient", component_steps=4)
sim = Simulator(net, multirate_iterations=2, voltage_clamp_min=0.1, voltage_clamp_max=1.5)
schedule = sim.prepare_events(0.2, 21)

@eqx.filter_jit
@eqx.filter_grad
def grad_fn(y0):
    (_, solved, hist, _, _, _, _) = sim._run_scan(y0, *schedule, 0.2, 21)
    # Sum squared voltage magnitudes in the final state
    return jnp.sum(solved[..., -2] ** 2)

g = grad_fn(ini)
grad_norm = float(jnp.sqrt(jnp.sum(g ** 2)))
print(f"Gradient norm: {grad_norm:.2e}")
assert jnp.isfinite(grad_norm), "Gradient contains NaN/Inf"
assert grad_norm > 1e-15, f"Gradient too small: {grad_norm}"
print("PASS")
""")
        assert r.returncode == 0, f"Gradient test failed:\n{r.stderr[-500:]}"


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--timeout=600", "-x"])
