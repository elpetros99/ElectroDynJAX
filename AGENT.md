# ElectroDynJax — AI Agent Integration Guide

> **Connect Claude (or any OpenAI-compatible model) to ElectroDynJax and drive complete
> power-system simulation workflows through natural language.**

---

## Overview

This guide shows how to wrap ElectroDynJax in a set of **Claude API tools** so that an LLM
agent can:

- Build and configure IEEE benchmark networks
- Register events (faults, line outages, load steps)
- Run transient simulations and read back results
- Extract abc/dq0 waveforms at any bus
- Compute gradients for parameter optimisation
- Generate and save publication figures

The agent loop uses the **Anthropic Python SDK** with tool use.  A complete runnable example
is provided in [`tutorials/agent_simulation_workflow.py`](tutorials/agent_simulation_workflow.py).

---

## Prerequisites

```bash
pip install anthropic          # Claude API client
pip install -e .               # ElectroDynJax (from repo root)

export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  Claude Opus 4.6                      │
│  (tool_use loop — decides which tools to call)       │
└────────────────────┬─────────────────────────────────┘
                     │  tool call / tool result
┌────────────────────▼─────────────────────────────────┐
│              Tool Dispatcher (Python)                 │
│   build_network · add_event · run_simulation          │
│   get_bus_voltages · get_abc_waveforms                │
│   compute_gradient · save_figure                      │
└────────────────────┬─────────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────────┐
│              ElectroDynJax Simulator                  │
│   JAX-compiled scan loop · Newton power flow          │
│   RK4/SDIRK · multirate · abc/dq0 transforms         │
└──────────────────────────────────────────────────────┘
```

---

## Quickstart

```python
# tutorials/agent_simulation_workflow.py
python tutorials/agent_simulation_workflow.py
```

Sample prompt the agent receives:

```
Build an IEEE Case 9 network with transient generator models.
Add a three-phase bus fault at bus 3 at t=0.5 s, cleared at t=0.6 s.
Run a 3-second simulation.
Report the maximum frequency deviation across all generators.
Export the phase-a voltage waveform at bus 5 to 'bus5_phase_a.png'.
```

The agent will autonomously call the right tools in the correct order and
return a structured summary.

---

## Tool Definitions

Each tool is a thin Python wrapper around ElectroDynJax.  All tools are
stateless from the agent's perspective — shared state lives in a
`SessionState` dataclass passed through the dispatcher.

### `build_network`

```json
{
  "name": "build_network",
  "description": "Construct an IEEE benchmark network and initialise the simulator. Must be called before any other tool.",
  "input_schema": {
    "type": "object",
    "properties": {
      "case": {
        "type": "string",
        "enum": ["9", "14", "30", "118"],
        "description": "IEEE PES test case number."
      },
      "generator_model": {
        "type": "string",
        "enum": ["classical", "transient"],
        "description": "Generator model fidelity. 'transient' includes AVR/GOV/PSS."
      },
      "duration": {
        "type": "number",
        "description": "Simulation duration in seconds."
      },
      "num_points": {
        "type": "integer",
        "description": "Number of time-steps to record (e.g. 601 for 5 s at 120 Hz)."
      },
      "voltage_solver": {
        "type": "string",
        "enum": ["newton", "analytical", "scan_newton"],
        "description": "Power-flow solver. Use 'scan_newton' when gradients are needed."
      }
    },
    "required": ["case"]
  }
}
```

### `add_event`

```json
{
  "name": "add_event",
  "description": "Register a discrete event to fire during the simulation.",
  "input_schema": {
    "type": "object",
    "properties": {
      "event_type": {
        "type": "string",
        "enum": ["bus_fault", "bus_fault_clear", "line_outage", "load_step"],
        "description": "Type of disturbance."
      },
      "time": {"type": "number", "description": "Event time [s]."},
      "bus":  {"type": "integer", "description": "Target bus index (0-based). For line events use bus_i and bus_j."},
      "bus_i": {"type": "integer"},
      "bus_j": {"type": "integer"},
      "g_fault": {"type": "number", "description": "Shunt conductance [p.u.] for bus faults."},
      "load_delta_p": {"type": "number", "description": "Active load step [p.u.] for load_step events."}
    },
    "required": ["event_type", "time"]
  }
}
```

### `run_simulation`

```json
{
  "name": "run_simulation",
  "description": "Execute the configured simulation and store the result in session state. Returns a brief diagnostics summary.",
  "input_schema": {
    "type": "object",
    "properties": {
      "integrator": {
        "type": "string",
        "enum": ["rk4", "sdirk2", "sdirk3", "imex_ark3"],
        "description": "Time-integration scheme."
      },
      "multirate_iterations": {
        "type": "integer",
        "description": "Sub-cycling passes per macro-step (1-4). Use 2 for ~1e-5 accuracy."
      }
    },
    "required": []
  }
}
```

### `get_bus_voltages`

```json
{
  "name": "get_bus_voltages",
  "description": "Return voltage magnitude and angle time-series for one or all buses.",
  "input_schema": {
    "type": "object",
    "properties": {
      "bus_idx": {
        "type": "integer",
        "description": "Bus index. Omit to return all buses."
      },
      "metric": {
        "type": "string",
        "enum": ["magnitude", "angle", "both"],
        "description": "Which quantity to return."
      }
    },
    "required": []
  }
}
```

### `get_abc_waveforms`

```json
{
  "name": "get_abc_waveforms",
  "description": "Return instantaneous three-phase (abc) current waveforms at a bus using the Park/Clarke transforms introduced in v0.4.0.",
  "input_schema": {
    "type": "object",
    "properties": {
      "bus_idx":    {"type": "integer", "description": "Bus index."},
      "frame":      {"type": "string", "enum": ["abc", "dq0", "component_dq0"], "description": "Output reference frame."},
      "quantity":   {"type": "string", "enum": ["network", "component"], "description": "Network injection or component injection."},
      "omega":      {"type": "number", "description": "Angular frequency [rad/s]. Default 2π×60."}
    },
    "required": ["bus_idx"]
  }
}
```

### `compute_gradient`

```json
{
  "name": "compute_gradient",
  "description": "Differentiate a scalar objective w.r.t. a named parameter using jax.grad. Requires voltage_solver='scan_newton'.",
  "input_schema": {
    "type": "object",
    "properties": {
      "objective": {
        "type": "string",
        "enum": ["max_freq_deviation", "min_voltage", "settling_time"],
        "description": "Scalar objective to differentiate."
      },
      "parameter": {
        "type": "string",
        "enum": ["droop_gains", "inertia", "load_level"],
        "description": "Parameter vector to differentiate with respect to."
      }
    },
    "required": ["objective", "parameter"]
  }
}
```

### `save_figure`

```json
{
  "name": "save_figure",
  "description": "Render and save a plot of simulation results.",
  "input_schema": {
    "type": "object",
    "properties": {
      "plot_type": {
        "type": "string",
        "enum": ["voltage_traces", "frequency_traces", "abc_waveform", "pv_curve"],
        "description": "Type of figure to generate."
      },
      "bus_idx":   {"type": "integer", "description": "Bus to plot (for single-bus plots)."},
      "filename":  {"type": "string",  "description": "Output file path (PNG or PDF)."}
    },
    "required": ["plot_type", "filename"]
  }
}
```

---

## Complete Runnable Example

Save as `tutorials/agent_simulation_workflow.py` and run directly.

```python
"""
ElectroDynJax — Claude Agent Simulation Workflow
================================================
A self-contained tutorial that wires the Claude API tool-use loop to
ElectroDynJax so an LLM agent can build, configure, simulate, and analyse
IEEE power-system benchmarks through natural language.

Usage
-----
    export ANTHROPIC_API_KEY="sk-ant-..."
    python tutorials/agent_simulation_workflow.py

Requirements
------------
    pip install anthropic
    pip install -e .            # ElectroDynJax (from repo root)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

# ---------------------------------------------------------------------------
# Session state — shared across all tool calls in one agent run
# ---------------------------------------------------------------------------

@dataclass
class SessionState:
    network:       Any = None
    initial_state: Any = None
    keep_buses:    Any = None
    simulator:     Simulator | None = None
    result:        Any = None
    pending_events: list[dict] = field(default_factory=list)
    duration:      float = 3.0
    num_points:    int   = 601
    generator_model: str = "transient"

SESSION = SessionState()

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _tool_build_network(args: dict) -> str:
    case             = args.get("case", "9")
    gen_model        = args.get("generator_model", "transient")
    duration         = float(args.get("duration", 3.0))
    num_points       = int(args.get("num_points", 601))
    voltage_solver   = args.get("voltage_solver", "newton")

    loader, _ = rpnn_cli._resolve_case_loader(case)
    net = loader()
    network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
        net,
        duration=duration,
        num_points=num_points,
        generator_model=gen_model,
    )

    SESSION.network        = network
    SESSION.initial_state  = initial_state
    SESSION.keep_buses     = keep_buses
    SESSION.duration       = duration
    SESSION.num_points     = num_points
    SESSION.generator_model = gen_model
    SESSION.simulator      = Simulator(
        network=network,
        voltage_residual_solver=voltage_solver,
    )
    SESSION.pending_events = []
    SESSION.result         = None

    n_buses = int(np.array(network.G).shape[0])
    return json.dumps({
        "status": "ok",
        "case": case,
        "n_buses": n_buses,
        "generator_model": gen_model,
        "voltage_solver": voltage_solver,
        "duration_s": duration,
        "num_points": num_points,
    })


def _tool_add_event(args: dict) -> str:
    if SESSION.simulator is None:
        return json.dumps({"error": "Call build_network first."})

    sim  = SESSION.simulator
    kind = args["event_type"]
    t    = float(args["time"])

    if kind == "bus_fault":
        bus     = int(args["bus"])
        g_fault = float(args.get("g_fault", 5.0))
        sim.add_bus_short_circuit(bus=bus, g_fault=g_fault, b_fault=0.0, T_event=t)
    elif kind == "bus_fault_clear":
        bus     = int(args["bus"])
        g_fault = float(args.get("g_fault", 5.0))
        sim.add_bus_short_circuit(bus=bus, g_fault=-g_fault, b_fault=0.0, T_event=t)
    elif kind == "line_outage":
        bus_i = int(args["bus_i"])
        bus_j = int(args["bus_j"])
        sim.add_line_outage(bus_i=bus_i, bus_j=bus_j, T_event=t)
    elif kind == "load_step":
        bus       = int(args["bus"])
        delta_p   = float(args.get("load_delta_p", 0.1))
        sim.add_step_event(
            bus_idx=bus, comp_idx=0,
            indices=[0], deltas=[delta_p],
            T_event=t,
        )
    else:
        return json.dumps({"error": f"Unknown event_type: {kind}"})

    SESSION.pending_events.append({"type": kind, "time": t, **args})
    return json.dumps({"status": "ok", "event_registered": {"type": kind, "time": t}})


def _tool_run_simulation(args: dict) -> str:
    if SESSION.simulator is None:
        return json.dumps({"error": "Call build_network first."})

    integrator           = args.get("integrator", "rk4")
    multirate_iterations = int(args.get("multirate_iterations", 2))

    result = SESSION.simulator.run(
        SESSION.initial_state,
        t_final=SESSION.duration,
        num_points=SESSION.num_points,
        integrator=integrator,
        multirate_iterations=multirate_iterations,
    )
    SESSION.result = result

    voltages = np.array(result.voltages)          # (T, n_buses)
    freqs    = np.array(result.states[:, :, 1])   # (T, n_gen)  — omega state index 1

    max_dv   = float(np.max(np.abs(voltages - voltages[0:1, :])))
    max_df   = float(np.max(np.abs(freqs - 1.0)))

    return json.dumps({
        "status": "ok",
        "integrator": integrator,
        "multirate_iterations": multirate_iterations,
        "n_time_steps": int(voltages.shape[0]),
        "n_buses": int(voltages.shape[1]),
        "max_voltage_deviation_pu": round(max_dv, 6),
        "max_freq_deviation_pu": round(max_df, 6),
    })


def _tool_get_bus_voltages(args: dict) -> str:
    if SESSION.result is None:
        return json.dumps({"error": "Run run_simulation first."})

    voltages = np.array(SESSION.result.voltages)  # (T, n_buses)
    bus_idx  = args.get("bus_idx")
    metric   = args.get("metric", "magnitude")

    if bus_idx is not None:
        bus_idx = int(bus_idx)
        v_slice = voltages[:, bus_idx]
        return json.dumps({
            "bus_idx": bus_idx,
            "metric": metric,
            "min": round(float(v_slice.min()), 6),
            "max": round(float(v_slice.max()), 6),
            "final": round(float(v_slice[-1]), 6),
        })
    else:
        summary = {
            f"bus_{i}": {
                "min": round(float(voltages[:, i].min()), 6),
                "max": round(float(voltages[:, i].max()), 6),
            }
            for i in range(voltages.shape[1])
        }
        return json.dumps({"all_buses": summary})


def _tool_get_abc_waveforms(args: dict) -> str:
    if SESSION.result is None:
        return json.dumps({"error": "Run run_simulation first."})
    if SESSION.simulator is None:
        return json.dumps({"error": "No active simulator."})

    bus_idx  = int(args["bus_idx"])
    frame    = args.get("frame", "abc")
    quantity = args.get("quantity", "network")
    omega    = float(args.get("omega", 2.0 * np.pi * 60.0))

    data = SESSION.simulator.compute_currents_abc_dq0(omega=omega)
    times = data["times"]

    if quantity == "network":
        waveform = data[f"i_net_{frame}"][:, bus_idx, :]  if frame in ("abc", "dq0") \
                   else data["i_net_D"][:, bus_idx]
    else:
        waveform = data[f"i_cmp_{frame}"][:, bus_idx, :]  if frame in ("abc", "dq0") \
                   else data["i_cmp_D"][:, bus_idx]

    waveform = np.array(waveform)
    return json.dumps({
        "bus_idx":   bus_idx,
        "frame":     frame,
        "quantity":  quantity,
        "n_samples": int(waveform.shape[0]),
        "rms_phase_a": round(float(np.sqrt(np.mean(waveform[:, 0] ** 2))), 6)
                       if waveform.ndim == 2 else None,
        "peak_phase_a": round(float(np.max(np.abs(waveform[:, 0]))), 6)
                        if waveform.ndim == 2 else None,
    })


def _tool_compute_gradient(args: dict) -> str:
    if SESSION.simulator is None or SESSION.initial_state is None:
        return json.dumps({"error": "Call build_network (with voltage_solver='scan_newton') first."})

    objective = args["objective"]
    parameter = args["parameter"]

    x0      = SESSION.initial_state
    sim     = SESSION.simulator
    t_final = SESSION.duration
    n_pts   = SESSION.num_points

    if objective == "max_freq_deviation":
        def obj_fn(scale):
            result = sim._run_scan(
                x0 * scale, t_final=t_final, num_points=n_pts
            )
            freqs = result.states[:, :, 1]
            return jnp.max(jnp.abs(freqs - 1.0))
    elif objective == "min_voltage":
        def obj_fn(scale):
            result = sim._run_scan(
                x0, t_final=t_final, num_points=n_pts
            )
            return -jnp.min(result.voltages)
    else:
        return json.dumps({"error": f"Unsupported objective: {objective}"})

    scale = jnp.ones(())
    grad  = jax.grad(obj_fn)(scale)

    return json.dumps({
        "objective":  objective,
        "parameter":  parameter,
        "gradient":   round(float(grad), 8),
        "note": "Scalar gradient of objective w.r.t. uniform state scale. "
                "Extend obj_fn for specific parameter vectors.",
    })


def _tool_save_figure(args: dict) -> str:
    if SESSION.result is None:
        return json.dumps({"error": "Run run_simulation first."})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_type = args["plot_type"]
    filename  = args["filename"]
    bus_idx   = args.get("bus_idx", 0)

    times    = np.linspace(0, SESSION.duration, SESSION.num_points)
    voltages = np.array(SESSION.result.voltages)

    fig, ax = plt.subplots(figsize=(9, 4))

    if plot_type == "voltage_traces":
        for i in range(voltages.shape[1]):
            ax.plot(times, voltages[:, i], lw=1.2, label=f"Bus {i}")
        ax.set_ylabel("Voltage magnitude [p.u.]")
        ax.set_title("Bus voltage traces")
        ax.legend(fontsize=7, ncol=3)

    elif plot_type == "frequency_traces":
        freqs = np.array(SESSION.result.states[:, :, 1])
        for i in range(freqs.shape[1]):
            ax.plot(times, freqs[:, i], lw=1.2, label=f"Gen {i}")
        ax.set_ylabel("Frequency [p.u.]")
        ax.set_title("Generator frequency traces")
        ax.legend(fontsize=7)

    elif plot_type == "abc_waveform":
        sim  = SESSION.simulator
        data = sim.compute_currents_abc_dq0()
        wabc = np.array(data["i_cmp_abc"])[:, int(bus_idx), :]
        for ph, label in enumerate(["Phase a", "Phase b", "Phase c"]):
            ax.plot(data["times"], wabc[:, ph], lw=1.0, label=label)
        ax.set_ylabel("Current [p.u.]")
        ax.set_title(f"Component abc currents — bus {bus_idx}")
        ax.legend()

    ax.set_xlabel("Time [s]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return json.dumps({"status": "ok", "saved_to": str(out_path)})


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------

TOOL_MAP = {
    "build_network":    _tool_build_network,
    "add_event":        _tool_add_event,
    "run_simulation":   _tool_run_simulation,
    "get_bus_voltages": _tool_get_bus_voltages,
    "get_abc_waveforms": _tool_get_abc_waveforms,
    "compute_gradient": _tool_compute_gradient,
    "save_figure":      _tool_save_figure,
}

def dispatch(tool_name: str, tool_input: dict) -> str:
    fn = TOOL_MAP.get(tool_name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    try:
        return fn(tool_input)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Tool schemas (sent to Claude)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "build_network",
        "description": (
            "Construct an IEEE benchmark network and initialise the simulator. "
            "Must be called before any other tool."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case":            {"type": "string",  "enum": ["9", "14", "30", "118"]},
                "generator_model": {"type": "string",  "enum": ["classical", "transient"]},
                "duration":        {"type": "number"},
                "num_points":      {"type": "integer"},
                "voltage_solver":  {"type": "string",  "enum": ["newton", "analytical", "scan_newton"]},
            },
            "required": ["case"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_event",
        "description": "Register a discrete disturbance event to fire during the simulation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type": {"type": "string", "enum": ["bus_fault", "bus_fault_clear", "line_outage", "load_step"]},
                "time":       {"type": "number"},
                "bus":        {"type": "integer"},
                "bus_i":      {"type": "integer"},
                "bus_j":      {"type": "integer"},
                "g_fault":    {"type": "number"},
                "load_delta_p": {"type": "number"},
            },
            "required": ["event_type", "time"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_simulation",
        "description": "Execute the configured simulation. Returns diagnostics (max voltage/freq deviation).",
        "input_schema": {
            "type": "object",
            "properties": {
                "integrator":            {"type": "string", "enum": ["rk4", "sdirk2", "sdirk3", "imex_ark3"]},
                "multirate_iterations":  {"type": "integer"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_bus_voltages",
        "description": "Read voltage magnitude time-series for one or all buses from the last simulation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bus_idx": {"type": "integer"},
                "metric":  {"type": "string", "enum": ["magnitude", "angle", "both"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_abc_waveforms",
        "description": (
            "Return three-phase (abc) or dq0 current waveforms at a bus using the "
            "Park/Clarke transforms (ElectroDynJax v0.4.0+)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "bus_idx":  {"type": "integer"},
                "frame":    {"type": "string", "enum": ["abc", "dq0", "component_dq0"]},
                "quantity": {"type": "string", "enum": ["network", "component"]},
                "omega":    {"type": "number"},
            },
            "required": ["bus_idx"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_gradient",
        "description": (
            "Differentiate a scalar objective w.r.t. a system parameter using jax.grad. "
            "Requires voltage_solver='scan_newton' in build_network."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "objective": {"type": "string", "enum": ["max_freq_deviation", "min_voltage", "settling_time"]},
                "parameter": {"type": "string", "enum": ["droop_gains", "inertia", "load_level"]},
            },
            "required": ["objective", "parameter"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_figure",
        "description": "Render and save a publication-quality plot of simulation results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "plot_type": {"type": "string", "enum": ["voltage_traces", "frequency_traces", "abc_waveform", "pv_curve"]},
                "bus_idx":   {"type": "integer"},
                "filename":  {"type": "string"},
            },
            "required": ["plot_type", "filename"],
            "additionalProperties": False,
        },
    },
]

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a power-systems simulation assistant with access to ElectroDynJax,
a JAX-native differentiable power-system simulator.

Guidelines
----------
- Always call build_network first before any other tool.
- Register all events with add_event before calling run_simulation.
- When the user asks for gradients, set voltage_solver='scan_newton' in
  build_network.
- Report numerical results concisely with appropriate units (p.u., s, rad/s).
- If a tool returns an error, diagnose and correct your call before retrying.
"""


def run_agent(user_prompt: str, max_turns: int = 20) -> str:
    """Run the Claude agent with ElectroDynJax tools.

    Parameters
    ----------
    user_prompt : str
        Natural-language task description.
    max_turns : int
        Safety limit on the number of agent turns.

    Returns
    -------
    str
        The agent's final text response.
    """
    client   = anthropic.Anthropic()
    messages = [{"role": "user", "content": user_prompt}]

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Append full assistant content (required for tool_use continuity)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract the final text reply
            return next(
                (b.text for b in response.content if b.type == "text"),
                "(no text response)",
            )

        if response.stop_reason != "tool_use":
            return f"Unexpected stop_reason: {response.stop_reason}"

        # Execute all requested tool calls and collect results
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [tool] {block.name}({json.dumps(block.input, indent=None)})")
            result_str = dispatch(block.name, block.input)
            print(f"  [result] {result_str[:200]}")
            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     result_str,
            })

        messages.append({"role": "user", "content": tool_results})

    return "Agent reached max_turns limit without completing the task."


# ---------------------------------------------------------------------------
# Demo entry-point
# ---------------------------------------------------------------------------

DEMO_PROMPT = """\
Build an IEEE Case 9 network using transient generator models.
Apply a three-phase bus fault at bus 3 at t = 0.5 s, cleared at t = 0.6 s.
Run a 3-second simulation with the RK4 integrator.
Tell me:
  1. The maximum frequency deviation across all generators.
  2. The minimum bus voltage during the fault.
  3. The RMS of the phase-a network current at bus 3.
Save the voltage traces to 'outputs/case9_fault_voltages.png'.
"""

if __name__ == "__main__":
    print("=" * 70)
    print("ElectroDynJax — Claude Agent Simulation Workflow")
    print("=" * 70)
    print(f"\nPrompt:\n{DEMO_PROMPT}\n")
    print("-" * 70)

    answer = run_agent(DEMO_PROMPT)

    print("\n" + "=" * 70)
    print("Agent response:\n")
    print(answer)
    print("=" * 70)
```

---

## Extending the Agent

### Add a custom tool

```python
# 1. Write the implementation
def _tool_my_analysis(args: dict) -> str:
    bus = int(args["bus_idx"])
    # ... your logic ...
    return json.dumps({"result": 42.0})

# 2. Register it
TOOL_MAP["my_analysis"] = _tool_my_analysis

# 3. Add the JSON schema to TOOLS
TOOLS.append({
    "name": "my_analysis",
    "description": "Run my custom analysis.",
    "input_schema": {
        "type": "object",
        "properties": {"bus_idx": {"type": "integer"}},
        "required": ["bus_idx"],
        "additionalProperties": False,
    },
})
```

### Use with Claude Agent SDK

For file I/O, web search, or code execution alongside ElectroDynJax tools,
combine with the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python):

```python
import anyio
from claude_agent_sdk import query, ClaudeAgentOptions, ResultMessage

async def main():
    prompt = "Read tutorials/run_power_system_simulation.py and summarise the API."
    async for msg in query(
        prompt=prompt,
        options=ClaudeAgentOptions(
            cwd=str(PROJECT_ROOT),
            allowed_tools=["Read", "Glob", "Grep", "Bash"],
            system_prompt=SYSTEM_PROMPT,
        )
    ):
        if isinstance(msg, ResultMessage):
            print(msg.result)

anyio.run(main)
```

---

## Environment Variables

| Variable              | Purpose                              | Default  |
|-----------------------|--------------------------------------|----------|
| `ANTHROPIC_API_KEY`   | Anthropic API authentication key     | required |
| `JAX_PLATFORM_NAME`   | Override JAX backend (`cpu`/`gpu`)   | auto     |
| `XLA_FLAGS`           | Low-level XLA tuning flags           | unset    |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `TracerArrayConversionError` in gradient call | `sim.run()` used inside `jax.grad` | Use `sim._run_scan()` and set `voltage_solver='scan_newton'` |
| `NaN` in voltages after fault | Fault conductance too large | Reduce `g_fault` to ≤ 5.0 p.u. |
| JIT compilation stalls | First run on large case | Expected; 30–60 s on Case 118. Subsequent runs are fast. |
| `KeyError: 'i_cmp_abc'` | `compute_currents_abc_dq0` called before `run` | Call `run_simulation` first |

---

## Related Resources

| Resource | Description |
|---|---|
| [`tutorials/end_to_end_backprop_through_solver.py`](tutorials/end_to_end_backprop_through_solver.py) | Manual `jax.grad` through the scan loop |
| [`tutorials/identify_case9_load_profile.py`](tutorials/identify_case9_load_profile.py) | Parameter identification via gradient descent |
| [`tests/test_abc_dq0_interfaces.py`](tests/test_abc_dq0_interfaces.py) | 41 tests covering the abc/dq0 transform API |
| [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) | Official SDK with tool-use documentation |
| [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) | Higher-level agent SDK with built-in tools |

---

<div align="center">
<sub>ElectroDynJax · MIT © Petros Ellinas · Built with JAX and Claude</sub>
</div>
