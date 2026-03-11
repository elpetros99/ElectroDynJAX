"""
Novel Tutorial: LLM-Guided Worst-Case Event Scenario Search

Use a large language model to intelligently search for event combinations that
cause the largest frequency and voltage deviations in the power system.  The LLM
proposes plausible disturbance scenarios (load steps, line outages, faults), the
differentiable simulator evaluates each one, and the results (including gradient
information) are fed back so the LLM can refine its proposals.

Why this matters
----------------
* Gradient-based search finds local optima but may miss combinatorial structure
  (e.g. N-2 contingencies on specific corridors).
* Pure random search is sample-inefficient in the combinatorial event space.
* An LLM combines *physical reasoning* about the network with *learned priors*
  from engineering literature to propose scenarios a gradient optimizer would
  never consider.

Architecture
------------
::

    ┌─────────┐   scenario JSON   ┌────────────┐
    │   LLM   │ ───────────────→  │ Simulator   │
    │(Claude) │ ←──────────────── │ (JAX/RPNN)  │
    └─────────┘   results + grads └────────────┘
         ↑                              │
         │  prompt with history         │  jax.grad
         │  & gradient hints            ▼
         └──────── iterate ─────────────┘

Run from repository root::

    # With Anthropic API key (full LLM search):
    ANTHROPIC_API_KEY=sk-... python tutorials/novel/llm_worst_case_scenario_search.py

    # Without API key (heuristic fallback to demonstrate the pipeline):
    python tutorials/novel/llm_worst_case_scenario_search.py
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# ---------------------------------------------------------------------------
# LLM client -- falls back to heuristic when no API key is set
# ---------------------------------------------------------------------------
try:
    import anthropic

    _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    HAS_LLM = True
    print("Anthropic API key detected -- using Claude for scenario proposals.")
except Exception:
    HAS_LLM = False
    print("No Anthropic API key -- using heuristic fallback.  "
          "Set ANTHROPIC_API_KEY to enable LLM-guided search.")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class EventScenario:
    """One candidate disturbance scenario."""
    description: str
    load_scales: List[float]       # per-load P/Q multipliers (1.0 = nominal)
    line_outages: List[List[int]]  # [[bus_i, bus_j], ...] lines to trip
    fault_bus: int | None = None   # bus index for three-phase fault (-1 = none)
    fault_conductance: float = 5.0

    def to_dict(self) -> dict:
        return {
            "description": self.description,
            "load_scales": self.load_scales,
            "line_outages": self.line_outages,
            "fault_bus": self.fault_bus,
            "fault_conductance": self.fault_conductance,
        }


@dataclass
class ScenarioResult:
    """Evaluation result for one scenario."""
    scenario: EventScenario
    peak_freq_dev: float       # max |omega - omega_0| (p.u.)
    peak_voltage_dev: float    # max |V - 1.0| (p.u.)
    grad_load_scales: List[float] | None = None  # d(peak_freq) / d(load_scales)
    sim_time: float = 0.0


# ---------------------------------------------------------------------------
# System setup
# ---------------------------------------------------------------------------
@dataclass
class SystemContext:
    simulator: Simulator
    initial_state: Any
    keep_buses: list
    num_generators: int
    num_loads: int
    line_pairs: List[Tuple[int, int]]
    load_indices: List[int]
    gen_indices: List[int]
    duration: float = 1.0
    num_points: int = 101


def build_system(case: str = "9", duration: float = 1.0) -> SystemContext:
    """Build the reduced case and extract topology information."""
    loader, name = rpnn_cli._resolve_case_loader(case)
    net = loader()
    import pandapower as pp
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
        net, duration=duration, num_points=101,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(b) for b in net.gen.bus.to_numpy()]
    load_buses = [int(b) for b in net.load.bus.to_numpy()]

    gen_indices = [keep_map[b] for b in gen_buses]
    load_indices = [keep_map[b] for b in load_buses]

    # Identify reduced-network lines
    line_pairs = []
    for fb, tb in net.line[["from_bus", "to_bus"]].to_numpy():
        fi, ti = int(fb), int(tb)
        if fi in keep_map and ti in keep_map:
            ri, rj = keep_map[fi], keep_map[ti]
            if ri != rj:
                line_pairs.append((ri, rj))

    sim = Simulator(network=network, verbose=False)
    return SystemContext(
        simulator=sim,
        initial_state=jnp.asarray(initial_state),
        keep_buses=list(keep_buses),
        num_generators=len(gen_indices),
        num_loads=len(load_indices),
        line_pairs=list(set(line_pairs)),
        load_indices=load_indices,
        gen_indices=gen_indices,
        duration=duration,
    )


# ---------------------------------------------------------------------------
# Scenario evaluation (differentiable)
# ---------------------------------------------------------------------------
def evaluate_scenario(ctx: SystemContext, scenario: EventScenario) -> ScenarioResult:
    """Run the simulator with the given scenario and compute metrics."""
    t0 = time.time()

    # Fresh simulator for each scenario (events are mutable state)
    sim = Simulator(network=ctx.simulator.network, verbose=False)

    # Apply load scaling
    state = ctx.initial_state.copy()
    for i, scale in enumerate(scenario.load_scales):
        if i < len(ctx.load_indices):
            idx = ctx.load_indices[i]
            state = state.at[idx, 0, 0].multiply(scale)
            state = state.at[idx, 0, 1].multiply(scale)

    # Schedule line outages at t = 0.3 * duration
    for pair in scenario.line_outages:
        if len(pair) == 2:
            bi, bj = int(pair[0]), int(pair[1])
            sim.add_line_outage(bi, bj, T_event=0.3 * ctx.duration)

    # Schedule bus fault at t = 0.5 * duration
    if scenario.fault_bus is not None and scenario.fault_bus >= 0:
        sim.add_bus_short_circuit(
            int(scenario.fault_bus),
            g_fault=scenario.fault_conductance,
            b_fault=0.0,
            T_event=0.5 * ctx.duration,
        )

    try:
        result = sim.run(state, t_final=ctx.duration, num_points=ctx.num_points)
        times = np.array([float(h[0]) for h in sim.history])
        states = np.stack([np.array(h[1]) for h in sim.history], axis=0)

        # Frequency deviation (generator rotor speeds, state index 1)
        gen_idx = np.array(ctx.gen_indices)
        omegas = states[:, gen_idx, 0, 1]
        omega_0 = omegas[0]
        peak_freq = float(np.max(np.abs(omegas - omega_0)))

        # Voltage deviation
        voltages = states[:, :, 0, -2]
        peak_volt = float(np.max(np.abs(voltages - 1.0)))
    except Exception as e:
        print(f"  Simulation diverged: {e}")
        peak_freq = 999.0
        peak_volt = 999.0

    elapsed = time.time() - t0
    return ScenarioResult(
        scenario=scenario,
        peak_freq_dev=peak_freq,
        peak_voltage_dev=peak_volt,
        sim_time=elapsed,
    )


def evaluate_with_gradient(ctx: SystemContext, scenario: EventScenario) -> ScenarioResult:
    """Evaluate scenario AND compute gradients w.r.t. load scales."""
    result = evaluate_scenario(ctx, scenario)
    if result.peak_freq_dev >= 999.0:
        return result

    # Compute gradient of peak frequency deviation w.r.t. load scales
    def _peak_freq_fn(load_scales_arr):
        sim = Simulator(network=ctx.simulator.network, verbose=False)
        state = ctx.initial_state.copy()
        for i in range(min(len(ctx.load_indices), load_scales_arr.shape[0])):
            idx = ctx.load_indices[i]
            state = state.at[idx, 0, 0].multiply(load_scales_arr[i])
            state = state.at[idx, 0, 1].multiply(load_scales_arr[i])
        for pair in scenario.line_outages:
            if len(pair) == 2:
                sim.add_line_outage(int(pair[0]), int(pair[1]),
                                    T_event=0.3 * ctx.duration)
        if scenario.fault_bus is not None and scenario.fault_bus >= 0:
            sim.add_bus_short_circuit(int(scenario.fault_bus),
                                     g_fault=scenario.fault_conductance,
                                     b_fault=0.0,
                                     T_event=0.5 * ctx.duration)
        sim.run(state, t_final=ctx.duration, num_points=ctx.num_points)
        states_jax = jnp.stack([h[1] for h in sim.history], axis=0)
        gen_idx = jnp.array(ctx.gen_indices)
        omegas = states_jax[:, gen_idx, 0, 1]
        return jnp.max(jnp.abs(omegas - omegas[0]))

    try:
        scales_arr = jnp.array(scenario.load_scales[:len(ctx.load_indices)])
        grad = jax.grad(_peak_freq_fn)(scales_arr)
        result.grad_load_scales = [float(g) for g in grad]
    except Exception as e:
        print(f"  Gradient computation failed: {e}")
    return result


# ---------------------------------------------------------------------------
# LLM-powered scenario proposer
# ---------------------------------------------------------------------------
def _system_description(ctx: SystemContext) -> str:
    """Build a concise text description of the network for the LLM."""
    lines_str = ", ".join(f"({a}-{b})" for a, b in ctx.line_pairs)
    return (
        f"IEEE Case {len(ctx.keep_buses)}-bus reduced network.\n"
        f"Buses: {list(range(len(ctx.keep_buses)))}\n"
        f"Generators at buses: {ctx.gen_indices}\n"
        f"Loads at buses: {ctx.load_indices}\n"
        f"Lines (bus_i, bus_j): {lines_str}\n"
        f"Simulation duration: {ctx.duration} s\n"
        f"Event timeline: line outages at t={0.3*ctx.duration:.2f}s, "
        f"faults at t={0.5*ctx.duration:.2f}s\n"
    )


def _format_history(history: List[ScenarioResult]) -> str:
    """Format past results so the LLM can learn from them."""
    if not history:
        return "No previous results yet."
    lines = []
    for i, r in enumerate(history):
        grad_str = ""
        if r.grad_load_scales:
            grad_str = f", grad_load_scales={[f'{g:.4f}' for g in r.grad_load_scales]}"
        lines.append(
            f"  #{i+1}: {r.scenario.description}\n"
            f"      load_scales={r.scenario.load_scales}, "
            f"line_outages={r.scenario.line_outages}, "
            f"fault_bus={r.scenario.fault_bus}\n"
            f"      peak_freq_dev={r.peak_freq_dev:.6f}, "
            f"peak_voltage_dev={r.peak_voltage_dev:.6f}"
            f"{grad_str}"
        )
    return "\n".join(lines)


SYSTEM_PROMPT = """\
You are a power systems engineer searching for the worst-case disturbance \
scenario that maximises frequency deviation in a power network.  You will be \
given the network topology, allowed event types, and results from previous \
evaluations (including gradients where available).

Propose {n} new scenarios as a JSON array.  Each scenario is an object:
{{
  "description": "short human-readable label",
  "load_scales": [<float per load bus>],
  "line_outages": [[bus_i, bus_j], ...],
  "fault_bus": <int or null>,
  "fault_conductance": <float, default 5.0>
}}

Rules:
- load_scales: one entry per load bus, range [0.5, 2.0].  1.0 = nominal.
- line_outages: list of [bus_i, bus_j] pairs from the available lines.
  At most 2 simultaneous outages (N-2).
- fault_bus: a bus index or null (no fault).
- Use gradient information to move load_scales in the direction that
  INCREASES peak frequency deviation.
- Be creative: combine heavy loading with strategic outages to stress
  transfer corridors.

Return ONLY the JSON array, no commentary."""


def llm_propose_scenarios(
    ctx: SystemContext,
    history: List[ScenarioResult],
    n: int = 4,
) -> List[EventScenario]:
    """Ask Claude to propose scenarios based on results so far."""
    user_msg = (
        f"Network:\n{_system_description(ctx)}\n\n"
        f"Previous results (sorted by peak_freq_dev):\n"
        f"{_format_history(sorted(history, key=lambda r: -r.peak_freq_dev))}\n\n"
        f"Propose {n} new scenarios that you expect will produce LARGER "
        f"frequency deviations than anything seen so far."
    )

    response = _client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system=SYSTEM_PROMPT.format(n=n),
        messages=[{"role": "user", "content": user_msg}],
    )
    text = response.content[0].text.strip()
    # Extract JSON array
    start = text.index("[")
    end = text.rindex("]") + 1
    proposals = json.loads(text[start:end])

    scenarios = []
    for p in proposals:
        scenarios.append(EventScenario(
            description=p.get("description", "LLM proposal"),
            load_scales=p.get("load_scales", [1.0] * ctx.num_loads),
            line_outages=p.get("line_outages", []),
            fault_bus=p.get("fault_bus"),
            fault_conductance=p.get("fault_conductance", 5.0),
        ))
    return scenarios


# ---------------------------------------------------------------------------
# Heuristic fallback (no API key)
# ---------------------------------------------------------------------------
def heuristic_propose_scenarios(
    ctx: SystemContext,
    history: List[ScenarioResult],
    n: int = 4,
    rng: np.random.Generator | None = None,
) -> List[EventScenario]:
    """Propose scenarios using gradient-informed heuristics (no LLM needed)."""
    if rng is None:
        rng = np.random.default_rng(42)

    scenarios: List[EventScenario] = []

    # If we have gradient info, exploit it
    best = None
    if history:
        best = max(history, key=lambda r: r.peak_freq_dev)

    for i in range(n):
        if best and best.grad_load_scales:
            # Gradient-guided: move load scales in direction of increasing deviation
            grad = np.array(best.grad_load_scales)
            step = 0.3 * (1 + i * 0.2)  # vary step size
            new_scales = np.array(best.scenario.load_scales) + step * np.sign(grad)
            new_scales = np.clip(new_scales, 0.5, 2.0).tolist()
        else:
            # Random exploration
            new_scales = rng.uniform(0.7, 1.8, size=ctx.num_loads).tolist()

        # Pick line outages
        if ctx.line_pairs:
            n_outages = rng.integers(0, min(3, len(ctx.line_pairs) + 1))
            chosen = rng.choice(len(ctx.line_pairs), size=n_outages, replace=False)
            outages = [list(ctx.line_pairs[j]) for j in chosen]
        else:
            outages = []

        # Maybe add a fault
        fault_bus = None
        if rng.random() > 0.5 and ctx.load_indices:
            fault_bus = int(rng.choice(ctx.load_indices))

        scenarios.append(EventScenario(
            description=f"heuristic-{len(history)+i+1}",
            load_scales=new_scales,
            line_outages=outages,
            fault_bus=fault_bus,
        ))

    return scenarios


def propose_scenarios(
    ctx: SystemContext,
    history: List[ScenarioResult],
    n: int = 4,
    rng: np.random.Generator | None = None,
) -> List[EventScenario]:
    """Route to LLM or heuristic based on API availability."""
    if HAS_LLM:
        try:
            return llm_propose_scenarios(ctx, history, n)
        except Exception as e:
            print(f"  LLM call failed ({e}), falling back to heuristic.")
    return heuristic_propose_scenarios(ctx, history, n, rng)


# ---------------------------------------------------------------------------
# Main search loop
# ---------------------------------------------------------------------------
@dataclass
class SearchConfig:
    case: str = "9"
    duration: float = 1.0
    rounds: int = 5
    scenarios_per_round: int = 4
    compute_gradients: bool = True
    seed: int = 42


def run_search(config: SearchConfig) -> List[ScenarioResult]:
    """Run the full LLM-guided worst-case scenario search."""
    print("=" * 70)
    print("  LLM-Guided Worst-Case Event Scenario Search")
    print("=" * 70)

    print(f"\nBuilding IEEE Case {config.case} system...")
    ctx = build_system(config.case, config.duration)
    print(f"  {len(ctx.keep_buses)} buses, {ctx.num_generators} generators, "
          f"{ctx.num_loads} loads, {len(ctx.line_pairs)} lines")

    rng = np.random.default_rng(config.seed)
    all_results: List[ScenarioResult] = []

    # Seed round: baseline (no disturbance)
    print("\n--- Baseline (no disturbance) ---")
    baseline = EventScenario(
        description="baseline",
        load_scales=[1.0] * ctx.num_loads,
        line_outages=[],
        fault_bus=None,
    )
    r = evaluate_scenario(ctx, baseline)
    print(f"  peak freq dev: {r.peak_freq_dev:.6f}  "
          f"peak voltage dev: {r.peak_voltage_dev:.6f}")
    all_results.append(r)

    for round_idx in range(config.rounds):
        print(f"\n{'='*70}")
        print(f"  Round {round_idx + 1}/{config.rounds}")
        print(f"{'='*70}")

        # Propose scenarios
        print("\n  Proposing scenarios", "via Claude..." if HAS_LLM else "(heuristic)...")
        scenarios = propose_scenarios(ctx, all_results, config.scenarios_per_round, rng)

        # Evaluate each scenario
        for j, scenario in enumerate(scenarios):
            print(f"\n  Scenario {j+1}/{len(scenarios)}: {scenario.description}")
            print(f"    load_scales = {[f'{s:.2f}' for s in scenario.load_scales]}")
            print(f"    line_outages = {scenario.line_outages}")
            print(f"    fault_bus = {scenario.fault_bus}")

            if config.compute_gradients:
                result = evaluate_with_gradient(ctx, scenario)
            else:
                result = evaluate_scenario(ctx, scenario)

            print(f"    peak freq dev:    {result.peak_freq_dev:.6f}")
            print(f"    peak voltage dev: {result.peak_voltage_dev:.6f}")
            if result.grad_load_scales:
                print(f"    grad_load_scales: {[f'{g:.4f}' for g in result.grad_load_scales]}")
            all_results.append(result)

    # Summary
    print(f"\n{'='*70}")
    print("  SEARCH COMPLETE -- TOP 5 SCENARIOS")
    print(f"{'='*70}")
    ranked = sorted(all_results, key=lambda r: -r.peak_freq_dev)
    for i, r in enumerate(ranked[:5]):
        print(f"\n  #{i+1}: {r.scenario.description}")
        print(f"      peak_freq_dev = {r.peak_freq_dev:.6f} p.u.")
        print(f"      peak_volt_dev = {r.peak_voltage_dev:.6f} p.u.")
        print(f"      load_scales = {[f'{s:.2f}' for s in r.scenario.load_scales]}")
        print(f"      outages = {r.scenario.line_outages}, fault = {r.scenario.fault_bus}")

    improvement = ranked[0].peak_freq_dev / max(all_results[0].peak_freq_dev, 1e-12)
    print(f"\n  Worst-case is {improvement:.1f}x the baseline deviation.")
    return all_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    config = SearchConfig(
        case="9",
        duration=0.5,
        rounds=2,
        scenarios_per_round=2,
        compute_gradients=True,
    )
    results = run_search(config)
