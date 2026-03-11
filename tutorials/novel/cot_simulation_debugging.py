"""
Novel Tutorial: Chain-of-Thought LLM Debugging of Simulation Failures

Demonstrates how to use a large language model with chain-of-thought (CoT)
reasoning to diagnose and fix power system simulation failures.  When a
simulation produces anomalous results (voltage collapse, frequency excursions,
solver divergence), the diagnostic data is packaged into a structured prompt.
The LLM then reasons step-by-step about:

  1. What went wrong (symptom identification)
  2. Which component is most stressed (localisation)
  3. What the root cause is (causal analysis)
  4. How to fix it (corrective action)

The suggested fix is applied automatically and the simulation is re-run so the
user can compare *before* and *after* trajectories.

When no Anthropic API key is available a rule-based heuristic fallback performs
the same diagnostic pipeline, making the tutorial useful on any machine.

Architecture
------------
::

    Simulation (stressed)  -->  Diagnostics extraction
         |                           |
         v                           v
    Failure detected         Prompt construction
                                     |
                                     v
                              LLM CoT analysis  (or heuristic fallback)
                                     |
                                     v
                              Suggested fix
                                     |
                                     v
                            Re-run simulation  -->  Compare before/after

Run from repository root::

    # With Anthropic API key (full LLM analysis):
    ANTHROPIC_API_KEY=sk-... python tutorials/novel/cot_simulation_debugging.py

    # Without API key (heuristic fallback):
    python tutorials/novel/cot_simulation_debugging.py
"""
from __future__ import annotations

import sys
import textwrap
from dataclasses import dataclass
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
# LLM client -- graceful fallback when no API key is available
# ---------------------------------------------------------------------------
try:
    import anthropic
    _client = anthropic.Anthropic()
    HAS_LLM = True
    print("[cot-debug] Anthropic API key detected -- using Claude for diagnosis.")
except Exception:
    HAS_LLM = False
    print("[cot-debug] No Anthropic API key -- using heuristic fallback.  "
          "Set ANTHROPIC_API_KEY to enable LLM-powered debugging.")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class Diagnostics:
    """Captured diagnostic snapshot from a simulation run."""
    converged: bool
    min_voltage: float
    max_voltage: float
    worst_voltage_bus: int
    max_freq_dev: float
    worst_freq_bus: int
    max_residual_norm: float
    voltage_trajectory: np.ndarray   # (T, n_buses)
    freq_trajectory: np.ndarray      # (T, n_gens)
    times: np.ndarray                # (T,)
    description: str = ""


@dataclass
class FixProposal:
    """A corrective action proposed by the LLM or heuristic engine."""
    reasoning: str
    action: str          # human-readable label
    load_scale: float    # multiplier to apply to the stressed load
    target_bus: int      # bus index where the fix is applied


# ---------------------------------------------------------------------------
# System construction
# ---------------------------------------------------------------------------
def _build_case9(duration: float = 0.5, num_points: int = 201):
    """Build the IEEE Case 9 reduced system and return useful metadata."""
    loader, _ = rpnn_cli._resolve_case_loader("9")
    net = loader()
    import pandapower as pp
    pp.runpp(net, init="flat", calculate_voltage_angles=True)

    network, initial_state, pp_net, keep_buses, _ = rpnn_cli.build_case(
        net, duration=duration, num_points=num_points,
    )

    keep_map = {bus: idx for idx, bus in enumerate(keep_buses)}
    ext_bus = int(pp_net.ext_grid.bus.iloc[0])
    gen_buses = [ext_bus] + [int(b) for b in pp_net.gen.bus.to_numpy()]
    load_buses = [int(b) for b in pp_net.load.bus.to_numpy()]

    gen_indices = [keep_map[b] for b in gen_buses]
    load_indices = [keep_map[b] for b in load_buses]

    return {
        "network": network,
        "initial_state": jnp.asarray(initial_state),
        "keep_buses": list(keep_buses),
        "gen_indices": gen_indices,
        "load_indices": load_indices,
        "duration": duration,
        "num_points": num_points,
        "n_buses": len(keep_buses),
    }


# ---------------------------------------------------------------------------
# Run simulation and extract diagnostics
# ---------------------------------------------------------------------------
def _run_and_diagnose(
    ctx: dict,
    state: jnp.ndarray,
    events_fn=None,
    label: str = "",
) -> Tuple[Diagnostics, Simulator]:
    """Execute a simulation and package the results into a Diagnostics object."""
    sim = Simulator(network=ctx["network"], verbose=False)

    if events_fn is not None:
        events_fn(sim, ctx)

    converged = True
    try:
        sim.run(state, t_final=ctx["duration"], num_points=ctx["num_points"])
    except Exception:
        converged = False

    if not sim.history:
        return Diagnostics(
            converged=False, min_voltage=0.0, max_voltage=0.0,
            worst_voltage_bus=0, max_freq_dev=999.0, worst_freq_bus=0,
            max_residual_norm=999.0, voltage_trajectory=np.zeros((1, ctx["n_buses"])),
            freq_trajectory=np.zeros((1, len(ctx["gen_indices"]))),
            times=np.zeros(1), description=label,
        ), sim

    times = np.array([h[0] for h in sim.history])
    states = np.array([h[1] for h in sim.history])   # (T, n_buses, slots, states)
    residuals = np.array([h[7] for h in sim.history])  # residual trajectories

    # Voltage magnitudes: last-but-one state dimension
    voltages = states[:, :, 0, -2]                    # (T, n_buses)
    gen_idx = np.array(ctx["gen_indices"])
    # Rotor speed is typically state index 1 for generator components
    omegas = states[:, gen_idx, 0, 1]                 # (T, n_gens)
    omega_ref = omegas[0]
    freq_dev = np.abs(omegas - omega_ref)

    # Residual norms per step
    if residuals.ndim >= 3:
        res_norms = np.array([np.max(np.linalg.norm(r.reshape(-1, r.shape[-1]), axis=-1))
                              for r in residuals])
    else:
        res_norms = np.zeros(len(times))

    worst_v_bus = int(np.argmin(np.min(voltages, axis=0)))
    worst_f_idx = int(np.argmax(np.max(freq_dev, axis=0)))

    return Diagnostics(
        converged=converged,
        min_voltage=float(np.min(voltages)),
        max_voltage=float(np.max(voltages)),
        worst_voltage_bus=worst_v_bus,
        max_freq_dev=float(np.max(freq_dev)),
        worst_freq_bus=ctx["gen_indices"][worst_f_idx],
        max_residual_norm=float(np.max(res_norms)),
        voltage_trajectory=voltages,
        freq_trajectory=omegas,
        times=times,
        description=label,
    ), sim


# ---------------------------------------------------------------------------
# Stress scenario: extreme load step causing voltage depression
# ---------------------------------------------------------------------------
def _apply_stress_events(sim: Simulator, ctx: dict) -> None:
    """Schedule an extreme load step that is likely to cause issues."""
    load_indices = ctx["load_indices"]
    if not load_indices:
        return
    target = load_indices[0]
    t_event = 0.1 * ctx["duration"]
    # Sudden 200% active power increase + 150% reactive power increase
    sim.add_step_event(bus_idx=target, comp_idx=0, indices=[0, 1],
                       deltas=[2.0, 1.5], T_event=t_event)


# ---------------------------------------------------------------------------
# LLM-powered chain-of-thought diagnosis
# ---------------------------------------------------------------------------
COT_SYSTEM_PROMPT = """\
You are an expert power systems engineer debugging a transient simulation.
You will receive diagnostic data from a JAX-based time-domain simulation of
an IEEE Case 9 system that experienced a disturbance.

Reason step-by-step (chain of thought) through the following questions:
1. SYMPTOM: What abnormal behaviour do the diagnostics reveal?
2. LOCATION: Which bus or component is most affected?
3. ROOT CAUSE: What is the physical explanation for the failure?
4. FIX: Propose ONE concrete corrective action.

After your reasoning, output a JSON block with your fix:
```json
{
  "target_bus_index": <int>,
  "load_scale": <float between 0.1 and 1.0>,
  "action_label": "<short description>"
}
```

The load_scale is a multiplier that will be applied to the stressed load's
active and reactive power DELTAS to reduce the disturbance severity.
A value of 0.3 means the load step is reduced to 30% of its original size."""

def _build_diagnostic_prompt(diag: Diagnostics, ctx: dict) -> str:
    """Format diagnostics into a structured prompt for the LLM."""
    v_traj = diag.voltage_trajectory
    # Sample a few time points to keep the prompt concise
    n_samples = min(8, len(diag.times))
    sample_idx = np.linspace(0, len(diag.times) - 1, n_samples, dtype=int)

    voltage_table = []
    for i in sample_idx:
        row = f"  t={diag.times[i]:.4f}s: " + ", ".join(
            f"bus{b}={v_traj[i, b]:.4f}pu" for b in range(v_traj.shape[1])
        )
        voltage_table.append(row)

    freq_table = []
    for i in sample_idx:
        row = f"  t={diag.times[i]:.4f}s: " + ", ".join(
            f"gen{j}={diag.freq_trajectory[i, j]:.6f}" for j in range(diag.freq_trajectory.shape[1])
        )
        freq_table.append(row)

    return textwrap.dedent(f"""\
        IEEE Case 9 Simulation Diagnostics
        ===================================
        Scenario: {diag.description}
        Converged: {diag.converged}
        Number of buses: {ctx['n_buses']}
        Generator buses: {ctx['gen_indices']}
        Load buses: {ctx['load_indices']}

        Voltage Summary:
          Min voltage:      {diag.min_voltage:.4f} pu
          Max voltage:      {diag.max_voltage:.4f} pu
          Worst bus:        {diag.worst_voltage_bus}

        Frequency Summary:
          Max deviation:    {diag.max_freq_dev:.6f}
          Worst gen bus:    {diag.worst_freq_bus}

        Max residual norm: {diag.max_residual_norm:.6e}

        Voltage Trajectories (sampled):
        {chr(10).join(voltage_table)}

        Rotor Speed Trajectories (sampled):
        {chr(10).join(freq_table)}
    """)


def llm_diagnose(diag: Diagnostics, ctx: dict) -> FixProposal:
    """Send diagnostics to Claude and parse a CoT diagnosis + fix."""
    prompt = _build_diagnostic_prompt(diag, ctx)

    response = _client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system=COT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.content[0].text

    # Print the full chain-of-thought reasoning
    print("\n--- LLM Chain-of-Thought Reasoning ---")
    print(text)
    print("--- End of LLM Reasoning ---\n")

    # Extract JSON block
    import json
    json_start = text.index("{")
    json_end = text.rindex("}") + 1
    fix_data = json.loads(text[json_start:json_end])

    return FixProposal(
        reasoning=text[:json_start].strip(),
        action=fix_data.get("action_label", "reduce load step"),
        load_scale=float(fix_data.get("load_scale", 0.3)),
        target_bus=int(fix_data.get("target_bus_index", ctx["load_indices"][0])),
    )


# ---------------------------------------------------------------------------
# Heuristic rule-based fallback diagnosis
# ---------------------------------------------------------------------------
def heuristic_diagnose(diag: Diagnostics, ctx: dict) -> FixProposal:
    """Diagnose simulation issues using deterministic engineering rules."""
    reasoning_lines: List[str] = []

    reasoning_lines.append("=== Heuristic Chain-of-Thought Diagnosis ===\n")

    # Step 1: symptom identification
    reasoning_lines.append("STEP 1 -- Symptom Identification:")
    symptoms = []
    if diag.min_voltage < 0.90:
        symptoms.append(f"  - UNDERVOLTAGE: min voltage = {diag.min_voltage:.4f} pu "
                        f"(threshold 0.90 pu) at bus {diag.worst_voltage_bus}")
    if diag.max_voltage > 1.10:
        symptoms.append(f"  - OVERVOLTAGE: max voltage = {diag.max_voltage:.4f} pu "
                        f"(threshold 1.10 pu)")
    if diag.max_freq_dev > 0.01:
        symptoms.append(f"  - FREQUENCY EXCURSION: max deviation = {diag.max_freq_dev:.6f} "
                        f"at generator bus {diag.worst_freq_bus}")
    if diag.max_residual_norm > 1.0:
        symptoms.append(f"  - HIGH RESIDUAL: max norm = {diag.max_residual_norm:.4e} "
                        f"(possible solver stress)")
    if not diag.converged:
        symptoms.append("  - DIVERGENCE: simulation did not converge")
    if not symptoms:
        symptoms.append("  - No significant anomalies detected")
    reasoning_lines.extend(symptoms)

    # Step 2: localisation
    reasoning_lines.append("\nSTEP 2 -- Localisation:")
    # Find the bus with the largest voltage drop from initial
    v_init = diag.voltage_trajectory[0]
    v_min_per_bus = np.min(diag.voltage_trajectory, axis=0)
    v_drop = v_init - v_min_per_bus
    most_stressed_bus = int(np.argmax(v_drop))
    reasoning_lines.append(f"  - Largest voltage drop: bus {most_stressed_bus} "
                           f"({v_drop[most_stressed_bus]:.4f} pu drop)")
    reasoning_lines.append(f"  - Bus {most_stressed_bus} initial V = {v_init[most_stressed_bus]:.4f}, "
                           f"min V = {v_min_per_bus[most_stressed_bus]:.4f}")

    # Step 3: root cause
    reasoning_lines.append("\nSTEP 3 -- Root Cause Analysis:")
    if diag.min_voltage < 0.90 and diag.max_freq_dev > 0.005:
        reasoning_lines.append("  - Combined voltage depression and frequency swing suggests")
        reasoning_lines.append("    an excessive active+reactive power disturbance.")
        reasoning_lines.append("  - The load step is too large for the network to absorb")
        reasoning_lines.append("    without significant voltage and angle deviation.")
    elif diag.min_voltage < 0.90:
        reasoning_lines.append("  - Voltage collapse driven by reactive power deficit.")
        reasoning_lines.append("  - Insufficient local reactive support near load buses.")
    elif diag.max_freq_dev > 0.01:
        reasoning_lines.append("  - Frequency excursion driven by active power imbalance.")
        reasoning_lines.append("  - Generator governors unable to compensate fast enough.")
    else:
        reasoning_lines.append("  - Mild stress; system remains within normal bounds.")

    # Step 4: corrective action
    reasoning_lines.append("\nSTEP 4 -- Corrective Action:")
    # Determine load scale reduction based on severity
    if diag.min_voltage < 0.70 or not diag.converged:
        scale = 0.2
        action = "Severe: reduce load step to 20%"
    elif diag.min_voltage < 0.85:
        scale = 0.35
        action = "Moderate-severe: reduce load step to 35%"
    elif diag.min_voltage < 0.90:
        scale = 0.5
        action = "Moderate: reduce load step to 50%"
    else:
        scale = 0.7
        action = "Mild: reduce load step to 70%"

    target = ctx["load_indices"][0] if ctx["load_indices"] else 0
    reasoning_lines.append(f"  - Recommendation: {action}")
    reasoning_lines.append(f"  - Apply to bus {target} (primary stressed load)")
    reasoning_lines.append(f"  - Load scale factor: {scale}")

    full_reasoning = "\n".join(reasoning_lines)
    print(f"\n{full_reasoning}\n")

    return FixProposal(
        reasoning=full_reasoning,
        action=action,
        load_scale=scale,
        target_bus=target,
    )


# ---------------------------------------------------------------------------
# Apply fix and re-run
# ---------------------------------------------------------------------------
def _apply_fixed_events(fix: FixProposal):
    """Return an event-scheduling function that applies the reduced load step."""
    def _events(sim: Simulator, ctx: dict):
        load_indices = ctx["load_indices"]
        if not load_indices:
            return
        target = load_indices[0]
        t_event = 0.1 * ctx["duration"]
        # Apply the original deltas scaled down by the fix
        sim.add_step_event(bus_idx=target, comp_idx=0, indices=[0, 1],
                           deltas=[2.0 * fix.load_scale, 1.5 * fix.load_scale],
                           T_event=t_event)
    return _events


# ---------------------------------------------------------------------------
# Comparison display
# ---------------------------------------------------------------------------
def _print_comparison(before: Diagnostics, after: Diagnostics) -> None:
    """Print a side-by-side comparison of before-fix and after-fix results."""
    print("=" * 70)
    print("  COMPARISON: Before Fix  vs  After Fix")
    print("=" * 70)
    w = 30
    print(f"  {'Metric':<25} {'Before':>{w}} {'After':>{w}}")
    print(f"  {'-'*25} {'-'*w} {'-'*w}")

    rows = [
        ("Converged", str(before.converged), str(after.converged)),
        ("Min voltage (pu)", f"{before.min_voltage:.4f}", f"{after.min_voltage:.4f}"),
        ("Max voltage (pu)", f"{before.max_voltage:.4f}", f"{after.max_voltage:.4f}"),
        ("Worst voltage bus", str(before.worst_voltage_bus), str(after.worst_voltage_bus)),
        ("Max freq deviation", f"{before.max_freq_dev:.6f}", f"{after.max_freq_dev:.6f}"),
        ("Worst freq bus", str(before.worst_freq_bus), str(after.worst_freq_bus)),
        ("Max residual norm", f"{before.max_residual_norm:.4e}", f"{after.max_residual_norm:.4e}"),
    ]
    for label, bval, aval in rows:
        print(f"  {label:<25} {bval:>{w}} {aval:>{w}}")

    # Improvement summary
    if before.min_voltage > 0:
        v_improve = after.min_voltage - before.min_voltage
        print(f"\n  Voltage improvement:   {v_improve:+.4f} pu")
    if before.max_freq_dev > 0:
        f_ratio = after.max_freq_dev / max(before.max_freq_dev, 1e-12)
        print(f"  Frequency dev ratio:   {f_ratio:.2f}x (lower is better)")
    print()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full CoT simulation debugging pipeline."""
    print("=" * 70)
    print("  Chain-of-Thought LLM Debugging of Simulation Failures")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Build the system
    # ------------------------------------------------------------------
    print("\n[1/5] Building IEEE Case 9 system...")
    ctx = _build_case9(duration=0.5, num_points=201)
    print(f"       {ctx['n_buses']} buses, "
          f"{len(ctx['gen_indices'])} generators, "
          f"{len(ctx['load_indices'])} loads")

    # ------------------------------------------------------------------
    # Step 2: Run the stressed simulation
    # ------------------------------------------------------------------
    print("\n[2/5] Running stressed simulation (extreme load step)...")
    diag_before, _ = _run_and_diagnose(
        ctx, ctx["initial_state"],
        events_fn=_apply_stress_events,
        label="Extreme 200% P + 150% Q load step at first load bus",
    )
    print(f"       Converged:     {diag_before.converged}")
    print(f"       Min voltage:   {diag_before.min_voltage:.4f} pu")
    print(f"       Max freq dev:  {diag_before.max_freq_dev:.6f}")
    print(f"       Max residual:  {diag_before.max_residual_norm:.4e}")

    # ------------------------------------------------------------------
    # Step 3: Diagnose with LLM or heuristic
    # ------------------------------------------------------------------
    print("\n[3/5] Diagnosing simulation failure...")
    if HAS_LLM:
        try:
            fix = llm_diagnose(diag_before, ctx)
        except Exception as e:
            print(f"       LLM call failed ({e}); falling back to heuristic.")
            fix = heuristic_diagnose(diag_before, ctx)
    else:
        fix = heuristic_diagnose(diag_before, ctx)

    print(f"       Proposed fix: {fix.action}")
    print(f"       Load scale:   {fix.load_scale:.2f}")
    print(f"       Target bus:   {fix.target_bus}")

    # ------------------------------------------------------------------
    # Step 4: Apply fix and re-run
    # ------------------------------------------------------------------
    print("\n[4/5] Applying fix and re-running simulation...")
    fixed_events = _apply_fixed_events(fix)
    diag_after, _ = _run_and_diagnose(
        ctx, ctx["initial_state"],
        events_fn=fixed_events,
        label=f"Fixed: load step scaled to {fix.load_scale:.0%}",
    )
    print(f"       Converged:     {diag_after.converged}")
    print(f"       Min voltage:   {diag_after.min_voltage:.4f} pu")
    print(f"       Max freq dev:  {diag_after.max_freq_dev:.6f}")
    print(f"       Max residual:  {diag_after.max_residual_norm:.4e}")

    # ------------------------------------------------------------------
    # Step 5: Compare
    # ------------------------------------------------------------------
    print("\n[5/5] Comparing results...\n")
    _print_comparison(diag_before, diag_after)

    if diag_after.min_voltage > diag_before.min_voltage:
        print("  Result: The fix IMPROVED voltage stability.")
    else:
        print("  Result: The fix did not improve voltage; further tuning needed.")

    if diag_after.max_freq_dev < diag_before.max_freq_dev:
        print("  Result: The fix REDUCED frequency excursions.")
    else:
        print("  Result: Frequency excursions unchanged or worsened.")

    print("\n" + "=" * 70)
    print("  Tutorial complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
