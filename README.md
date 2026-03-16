<div align="center">
<img src="logo.png" alt="ElectroDynJax Logo" width="400">

  
# ⚡ ElectroDynJax

### JAX-native differentiable power-system simulator

**Gradients through entire transient simulations. Compiled to a single XLA kernel. Publication-ready.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/JAX-0.4%2B-orange.svg)](https://github.com/google/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GPU Ready](https://img.shields.io/badge/GPU-ready-brightgreen.svg)](https://github.com/google/jax#installation)
[![Claude Agent](https://img.shields.io/badge/Claude-Agent_Ready-blueviolet.svg)](AGENT.md)

[**Key Features**](#-key-features) · [**Quickstart**](#-quickstart) · [**AI Agent**](#-ai-agent-integration) · [**Gallery**](#-gallery) · [**Benchmarks**](#-benchmarks) · [**API Reference**](#-api-reference)

</div>

---

## Why ElectroDynJax?

Traditional power-system simulators are black boxes — you get trajectories, but no gradients. ElectroDynJax changes that.

Every RK4 stage, every Newton step, every multirate coupling layer is **fully differentiable**. One reverse pass gives you exact sensitivities with respect to generator parameters, control gains, load levels, or any other system parameter — at the cost of a **single forward simulation**.

```
                   jax.grad
        ┌──────────────────────────┐
        │    Transient simulation  │  ← RK4 + Newton + multirate
        │    t = 0 → 5 s           │
        │    n_states = 847        │
        └──────────────────────────┘
               ↓  one reverse pass  ↓
        ∂(worst-case Δω) / ∂(droop gains)    ← exact, analytical
```

Use it for **optimal control**, **parameter identification**, **bifurcation analysis**, **neural surrogate training**, and **Monte Carlo studies**.

---

## ✨ Key Features

| | Capability | Detail |
|---|---|---|
| 🔁 | **End-to-end differentiable** | `jax.grad` through every stage — zero numerical approximation |
| 🚀 | **Single XLA kernel** | `jax.lax.scan` + fixed-iteration Newton → zero Python overhead after JIT |
| ⚡ | **Partitioned EMT-RMS co-simulation** | Gauss-Jacobi coupling; RMS generators + EMT inverters |
| 🔀 | **Multirate sub-stepping** | Per-component rates (1–8×), IMEX for stiff AVR/PLL states |
| 🎲 | **Batch simulation** | `jax.vmap` over thousands of scenarios in a single vectorised call |
| ✅ | **Validated** | Matches Assimulo IDA (atol=rtol=1e-6) to ~1×10⁻⁵ p.u. on Cases 9/14/30/118 |
| 📡 | **Events** | Load steps, line outages, bus faults, guard-based protection tripping |
| 🖥️ | **GPU-ready** | `pip install -e "[gpu]"` — no code changes |
| 🤖 | **AI agent interface** | Drive simulations via Claude (Anthropic SDK) with seven built-in tools — natural language to results |

---

## 🚀 Quickstart

### Installation

```bash
git clone https://github.com/elpetros99/time_domain_differentiable.git
cd time_domain_differentiable
pip install -e .
```

GPU support:

```bash
pip install -e ".[gpu]"
```

**Requirements:** Python ≥ 3.8 · JAX ≥ 0.4 · Equinox · Diffrax · PandaPower

### Run your first simulation

```python
import jax
jax.config.update("jax_enable_x64", True)

from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as cli
from time_domain_differentiable.simulation import Simulator

# Build IEEE Case 9 — 9 buses, 3 generators, transient model
loader, _ = cli._resolve_case_loader("9")
net = loader()
network, initial_state, _, keep_buses, _ = cli.build_case(
    net, duration=5.0, num_points=501, generator_model="transient"
)

# First call: ~30 s JIT compilation → cached for all subsequent calls
sim = Simulator(network=network)
result = sim.run(initial_state, t_final=5.0, num_points=501)
# result.states.shape = (501, n_states)
```

---

## 🔬 What makes it different

### Gradient-based optimal control

```python
import jax
import jax.numpy as jnp

def worst_case_freq_deviation(droop_gains):
    """Peak frequency deviation as a function of governor droop gains."""
    modified_state = apply_droop(initial_state, droop_gains)
    result = sim.run(modified_state, t_final=2.0, num_points=201)
    omega = result.states[:, :, 1]          # shape (time, gen)
    return jnp.max(jnp.abs(omega))

# Exact gradient of the worst-case deviation — one reverse pass
grad_fn = jax.grad(worst_case_freq_deviation)
grad = grad_fn(jnp.array([0.05, 0.05, 0.05]))
# Use in Adam/L-BFGS for parameter optimisation
```

### Monte Carlo — 1 000 scenarios in one call

```python
import jax

# 512 randomised initial conditions in one vectorised call
key = jax.random.PRNGKey(42)
batch_states = jax.random.normal(key, (512,) + initial_state.shape)
batch_results = jax.vmap(
    lambda s: sim.run(s, t_final=3.0, num_points=301)
)(batch_states)
# batch_results.states.shape = (512, 301, n_states) — no Python loop
```

### Bifurcation analysis via gradient divergence

```python
import jax

# P-V nose point: gradient of min voltage w.r.t. load scaling λ
# |∂V_min/∂λ| → ∞ as λ → λ_crit (saddle-node bifurcation)
grad_vmin = jax.grad(min_voltage)
lambdas   = jnp.linspace(0.5, 1.45, 100)
grads     = jax.vmap(grad_vmin)(lambdas)
# grads diverge at λ_crit ≈ 1.483 → identifies voltage collapse point
```

### EMT-RMS partitioned co-simulation

```python
from time_domain_differentiable.simulation.emt_rms_cosim import (
    EMTRMSCosimulator, make_simple_inverter_spec,
)

# First-order GFL inverter at bus 4 — 1 ms bandwidth, 20 EMT sub-cycles
inv_spec = make_simple_inverter_spec(
    bus_idx=4, P_pu=0.15, Q_pu=0.0,
    V_bus=1.04, theta_bus=0.05,
    tau=1e-3, n_subcycles=20,
)

cosim = EMTRMSCosimulator(
    G=G, B=B,
    gen_buses=gen_buses, gen_states=x0, gen_params=gen_params,
    load_P=load_P, load_Q=load_Q,
    emt_specs=[inv_spec],
    generator_model="transient",
)

result = cosim.run(duration=3.0, dt_rms=5e-3, events=[
    {"time": 0.5, "type": "bus_fault",      "bus": 3, "g_fault": 5.0},
    {"time": 0.6, "type": "bus_fault_clear", "bus": 3, "g_fault": 5.0},
])
```

The Gauss-Jacobi coupling protocol:
- **RMS domain** — synchronous generators + network, 8-substep RK4 at dt = 5 ms
- **EMT domain** — inverter(s) at dt = 0.25 ms with frozen voltage from previous macro-step
- **Interface exchange** — D/Q current averaged over EMT micro-steps → injected into RMS Newton

---

## 🤖 AI Agent Integration

ElectroDynJax ships with a first-class **Claude agent interface** ([`AGENT.md`](AGENT.md)) that lets
you drive complete simulation workflows through natural language using the Anthropic Python SDK.

```python
from tutorials.agent_simulation_workflow import run_agent

answer = run_agent("""
    Build an IEEE Case 9 network with transient generator models.
    Add a three-phase bus fault at bus 3 at t=0.5 s, cleared at t=0.6 s.
    Run a 3-second simulation and report:
      - Maximum frequency deviation across all generators.
      - Minimum bus voltage during the fault.
      - RMS of the phase-a current at bus 3.
    Save the voltage traces to outputs/case9_fault.png.
""")
print(answer)
```

The agent autonomously calls the right tools in sequence — no manual orchestration needed.

### Available agent tools

| Tool | Description |
|---|---|
| `build_network` | Construct an IEEE benchmark (Cases 9 / 14 / 30 / 118) and initialise the simulator |
| `add_event` | Register bus faults, line outages, or load steps |
| `run_simulation` | Execute the configured simulation; returns max voltage/frequency deviation |
| `get_bus_voltages` | Read voltage magnitude / angle time-series for any bus |
| `get_abc_waveforms` | Extract instantaneous abc or dq0 current waveforms (v0.4.0 transforms) |
| `compute_gradient` | Differentiate a scalar objective w.r.t. a system parameter via `jax.grad` |
| `save_figure` | Render and export publication-quality figures |

```bash
# Quickstart
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
python tutorials/agent_simulation_workflow.py
```

See [`AGENT.md`](AGENT.md) for the full guide including tool schemas, extension patterns, and
troubleshooting.

---

## 📊 Gallery

### Voltage response — IEEE Case 9 vs IDA reference

Multi-bus RMS voltage traces following a mechanical step disturbance; RPNN vs. Assimulo IDA:

![Voltage traces](benchmarks/figures/fig1_voltage_traces_comparison.png)

---

### Solver timing — JIT compile vs. execution

Compilation (XLA JIT) and wall-clock execution time for six integrator × coupling-strategy combinations:

![Timing comparison](benchmarks/figures/fig2_timing_comparison.png)

---

### Partitioned EMT-RMS co-simulation (IEEE Case 9)

Phasor envelope vs. instantaneous *abc* waveform at the interface bus; true Gauss-Jacobi coupling:

![EMT-RMS co-simulation](benchmarks/figures/fig3_rms_emt_cosim.png)

---

### Accuracy vs IDA reference — per-bus L∞ / L2 error

![Accuracy comparison](benchmarks/figures/fig4_accuracy_comparison.png)

---

### EMT inverter transients

Per-macro-step D/Q current injection resolved at the EMT micro-step grid (0.25 ms):

![EMT inverter transients](benchmarks/figures/fig5_emt_inverter_transients.png)

---

### IEEE Case-30 — all bus voltage traces (6 generators, 2 inverters)

![Case-30 voltage traces](benchmarks/figures/fig9_case30_voltage_traces.png)

---

### EMT-RMS interface — phasor envelope vs. instantaneous waveform

Upper: RMS ±|V| envelope overlaid with instantaneous vₐ(t), vᵦ(t), v꜀(t). Lower: D/Q interface exchange:

![EMT-RMS interface](benchmarks/figures/fig10_emt_rms_interface.png)

---

### IEEE Case-9 vs Case-30 — scaling comparison

Bus count, voltage deviation range, and CPU time side-by-side:

![Case-9 vs Case-30](benchmarks/figures/fig11_case9_vs_case30.png)

---

### Bifurcation analysis — P-V nose via gradient divergence

|∂V_min/∂λ| as load scaling approaches λ_crit ≈ 1.483 (saddle-node bifurcation). The gradient diverges analytically at the nose point — detected in a single reverse pass:

![P-V curve and gradient](benchmarks/figures/fig13_pv_curve_gradient.png)

---

### Jacobian eigenvalue spectrum — σ_min → 0 at collapse

Minimum singular value of the power-flow Jacobian tracks proximity to voltage collapse:

![Jacobian eigenvalues](benchmarks/figures/fig14_jacobian_eigenvalues.png)

---

### Critical slowing down — trajectory sensitivity (Hiskens)

Voltage trajectories at five load levels; recovery time grows as λ → λ_crit (critical slowing down):

![Voltage trajectories](benchmarks/figures/fig15_voltage_trajectories.png)

---

### Trajectory sensitivity ∂V(t)/∂λ (Hiskens variational equation)

Sensitivity of the bus voltage trajectory to load scaling λ, showing divergence near bifurcation:

![Trajectory sensitivity](benchmarks/figures/fig16_trajectory_sensitivity.png)

---

## 📐 Benchmarks

```bash
# Core accuracy + timing (fig1–fig5)
python benchmarks/publication_benchmark.py

# IEEE 30-bus EMT-RMS partitioned co-simulation (fig9–fig12)
python benchmarks/bench_case30_emt_rms.py

# Bifurcation analysis via differentiable power flow (fig13–fig16)
python benchmarks/bench_bifurcation_gradients.py
```

Output figures are saved to `benchmarks/figures/`.

---

## 🎯 Accuracy

Validated against Assimulo IDA (atol = rtol = 1×10⁻⁶), transient generator model, `multirate_iterations = 2`:

| Case | Buses | Generators | Voltage MAE (p.u.) |
|---|---|---|---|
| IEEE 9 | 9 | 3 | ~1×10⁻⁵ |
| IEEE 14 | 14 | 5 | ~1×10⁻⁵ |
| IEEE 30 | 30 | 6 | 7.3×10⁻⁶ |
| IEEE 118 | 118 | 54 | ~1×10⁻⁵ |

EMT-RMS co-simulation (IEEE 30-bus, 2 inverters):

| dt_rms | dt_emt | Voltage MAE | Wall time |
|---|---|---|---|
| 5 ms | 0.125 ms (40×) | 1.3×10⁻² p.u. | 1.6 s |

---

## 📚 API Reference

### Components

| Type | Module | States |
|---|---|---|
| Synchronous generator (classical) | `components.synchronous` | 5 + V, θ |
| Synchronous generator (transient, AVR/PSS/GOV) | `components.synchronous` | 7 + V, θ |
| GFL inverter (averaged, current-source) | `components.inverter_models` | 2 |
| GFL inverter (full LCL + PLL) | `components.inverter` | 10 + V, θ |
| Induction motor | `components.dynamic_loads` | 3 + V, θ |
| Exponential recovery load | `components.dynamic_loads` | 2 + V, θ |
| Constant P/Q, shunt, idle | `components.static` | algebraic |

Custom components only need `dynamics(t, y, voltage_fn)` and `current_fn(y)`.

### Integrators

| Scheme | Type | Notes |
|---|---|---|
| RK1 – RK5 | Explicit | Fast; suitable for non-stiff dynamics |
| SDIRK2 | Implicit | Stiffly stable; ideal for AVR/fast controls |
| IMEX-ARK3/4 | Implicit-explicit | Stiff components implicit, rest explicit |
| Adaptive (Tsit5, Kvaerno5) | Adaptive step | Via Diffrax; variable step-size control |

### Voltage solvers

| Solver | Method | Best for |
|---|---|---|
| `"newton"` | Full Newton-Raphson | Default; most robust |
| `"chord"` | Frozen Jacobian | Small networks (< 50 buses) |
| `"broyden"` | Rank-1 updates | Medium networks |
| `"schur"` | Schur-complement | Large networks (100+ buses) |
| `"scan_newton"` | IFT-Newton (differentiable) | Required for `jax.grad` through power flow |

### Events

```python
sim.add_step_event(bus_idx=3, comp_idx=0, indices=[0, 1], deltas=[0.3, 0.1], T_event=0.5)
sim.add_line_outage(bus_i=0, bus_j=1, T_event=1.0)
sim.add_bus_short_circuit(bus=2, g_fault=5.0, b_fault=0.0, T_event=1.5)
```

---

## 🗂️ Project Layout

```
time_domain_differentiable/      (package: electrodyn-jax)
├── components/                  # generators, inverters, loads, motors
│   └── transforms.py            # Park / Clarke / Fortescue transforms (v0.4.0)
├── models/                      # RPNN core, voltage residual solvers
├── fusion/                      # vectorised solver, guard events
├── network/                     # topology, admittance matrices
├── simulation/                  # Simulator, scan loop, EMT-RMS cosim
│   └── emt_rms_cosim.py         # partitioned co-simulation engine
├── solvers/                     # Assimulo wrapper (validation)
├── cli/                         # case builders, entry points
└── utils/                       # timestep heuristics
tests/
│   └── test_abc_dq0_interfaces.py  # 41 tests for abc/dq0 transforms (v0.4.0)
benchmarks/
│   ├── publication_benchmark.py
│   ├── bench_case30_emt_rms.py
│   ├── bench_bifurcation_gradients.py
│   ├── FIGURES_ANALYTICAL.md    # analytical derivations behind every figure
│   └── figures/                 # publication-quality PDFs + PNGs
tutorials/
│   └── agent_simulation_workflow.py  # Claude agent integration (v0.4.0)
AGENT.md                         # AI agent integration guide (v0.4.0)
docs/
```

---

## 🧪 Tests

```bash
python -m pytest tests/ -x --timeout=180
```

---

## 📋 Changelog

### v0.4.0 — abc/dq0 Interface & Differentiable Solvers *(March 2026)*

This release introduces full three-phase reference-frame support for EMT/RMS co-simulation, a
fully differentiable Newton power-flow solver, and an expanded benchmark suite.

#### New Features

**abc / dq0 Reference-Frame Transforms** (`components/transforms.py`)

A complete set of pure-JAX, fully differentiable frame-conversion utilities:

| Function | Description |
|---|---|
| `dq0_to_abc` / `abc_to_dq0` | Amplitude-invariant Park transform (component rotating frame) |
| `network_dq_to_abc` / `abc_to_network_dq` | D-Q phasor ↔ instantaneous three-phase waveforms |
| `network_dq_to_component_dq` / `component_dq_to_network_dq` | Stationary ↔ rotating (rotor / PLL) frame |
| `component_dq_to_abc` | Composite: component frame → network D-Q → instantaneous abc |
| `abc_to_alphabeta` / `alphabeta_to_abc` | Clarke αβ0 transform |
| `abc_to_sequence` | Fortescue symmetrical components (positive / negative / zero) |

All transforms support `jax.grad`, `jax.jit`, and `jax.vmap` with no modifications.

**Per-Component Current Helpers** (`components/equations.py`)

New convenience functions exposing currents in dq, dq0, and abc frames for every component type:
`sync_classic_currents_dq/dq0/abc`, `sync_transient_currents_dq/dq0/abc`,
`inverter_gfl_currents_dq/dq0/abc`, `motor_currents_dq/dq0/abc`.

**Simulator Post-Processing API** (`simulation/simulator.py`)

Two new methods on `Simulator` for extracting physical waveforms after a simulation run:

- `compute_currents_abc_dq0(omega, theta_ref_series)` — converts the stored network D-Q
  current history into instantaneous abc waveforms and network-frame dq0 for all buses and
  all time steps. Returns a dictionary with keys `i_net_abc`, `i_net_dq0`, `i_cmp_abc`,
  `i_cmp_dq0`, and the underlying D-Q components. Shape: `(T, n_buses, 3)`.

- `compute_component_frame_dq0(bus_idx, slot_idx)` — projects D-Q network currents into
  each component's own rotating frame using the component angle from the state trajectory
  (rotor angle `δ` for synchronous generators; PLL angle `θ_bus + δ_pll` for GFL inverters).

**`scan_newton` Differentiable Power-Flow Solver**

A new `voltage_residual_solver="scan_newton"` option implements the **Implicit Function
Theorem (IFT) Newton** method:

- **Phase 1** — converges the Newton iteration without accumulating gradients (`jax.lax.while_loop`).
- **Phase 2** — takes one differentiable Newton step to propagate exact IFT gradients in the
  reverse pass.

This resolves the fundamental incompatibility between iterative solvers and `jax.grad` that
affected all previous solver options.

**EMT Component abc/dq0 Interface** (`simulation/emt_rms_cosim.py`)

The partitioned EMT-RMS co-simulator now supports per-component abc/dq0 output including
EMT synchronous machines, ZIP loads, and full-order GFL inverters with LCL filters.

#### Benchmarks & Tutorials

- **IEEE 30-bus EMT-RMS benchmark** (`benchmarks/bench_case30_emt_rms.py`) — expanded with
  publication-quality figures comparing phasor envelope vs. instantaneous abc waveform across
  6 generators and 2 inverters (figs 9–12).
- **Bifurcation analysis** (`benchmarks/bench_bifurcation_gradients.py`) — Hiskens-inspired
  gradient-based P-V nose detection; critical slowing down and trajectory sensitivity figures
  (figs 13–16).
- **PINN tutorial** (`tutorials/use_pinn_component_solver.py`) — fully rewritten with two
  validated approaches: collocation-residual and Galerkin projection.
- All tutorials updated to be compatible with `jax.grad` end-to-end via `_run_scan` direct
  calls, avoiding `TracerArrayConversionError` from Python-level `sim.run()` wrappers.

#### Bug Fixes

- `network/__init__.py` — eliminated NaN gradients in `_dynamics_grouped_by_subkind` by
  substituting safe parameters (`1.0`) for non-matching buses *before* dynamics evaluation,
  preventing `0 × Inf = NaN` in the backward pass.
- `simulation/scan.py` — NaN detection in `search_max_frequency_violation` and blocking
  `plt.show()` calls replaced with non-interactive backend writes.
- Fixed shape mismatches in `nn_dcopf_rpnn_dispatch_learning.py` and
  `train_extreme_state_estimator.py`; DCOPFLayer solver updated to use `jnp.where` on
  traced values.
- `compare_rpnn_vs_traditional_solvers.py` — removed blocking `input()` call for
  non-interactive / CI execution.

#### AI Agent Integration

- **`AGENT.md`** — end-to-end guide for driving ElectroDynJax through the Claude API using
  the Anthropic Python SDK tool-use loop. Covers architecture, all seven tool JSON schemas,
  the agent dispatcher, session-state design, extension patterns, and troubleshooting.
- **`tutorials/agent_simulation_workflow.py`** — 579-line runnable tutorial implementing the
  full agent loop: `build_network`, `add_event`, `run_simulation`, `get_bus_voltages`,
  `get_abc_waveforms`, `compute_gradient`, and `save_figure` tools wired to Claude Opus 4.6
  with adaptive thinking.

#### Tests

- **41 new tests** in `tests/test_abc_dq0_interfaces.py` covering transform round-trips,
  known-value correctness, per-component current helpers, simulation-level abc/dq0 output,
  Assimulo self-consistency, and `jax.grad` / `jax.jit` / `jax.vmap` differentiability.

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Key areas where contributions are valued:
- Additional IEEE test cases (57-bus, 300-bus)
- New component models (DFIG, STATCOM, HVDC)
- Adaptive step-size control for the scan loop
- GPU performance benchmarks

---

## 📄 License

MIT © Petros Ellinas

---

<div align="center">
<sub>Built with JAX · Designed for researchers · Production-quality numerics</sub>
</div>
