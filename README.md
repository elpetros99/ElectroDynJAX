# Time-Domain Differentiable Power System Simulator

A JAX-based time-domain simulator for power systems where `jax.grad` works through the entire simulation. Built on `jax.lax.scan` with fixed-iteration Newton solves, so the whole thing compiles to one XLA kernel.

## What it does

- Simulates transient dynamics (generators, inverters, motors, loads) on standard IEEE test cases
- Differentiable end-to-end: gradients flow through RK4 stages, Newton iterations, multirate coupling
- Multirate sub-stepping: each component type runs at its own rate (1-8 RK4 sub-steps per macro-step)
- Batch simulation via `jax.vmap` (run thousands of scenarios in one call)
- Events: load steps, line outages, bus faults, guard-based protection
- Validated against Assimulo IDA to ~1e-5 p.u. on IEEE Cases 9/14/30/118

## Installation

```bash
git clone https://github.com/elpetros99/time_domain_differentiable.git
cd time_domain_differentiable
pip install -e .
```

For GPU: `pip install -e ".[gpu]"`

Requires Python 3.8+, JAX 0.4+, Equinox, Diffrax, PandaPower.

## Quick start

```python
import jax
import jax.numpy as jnp
from time_domain_differentiable.cli import main_clean_rpnn_IEEE24 as rpnn_cli
from time_domain_differentiable.simulation import Simulator

jax.config.update("jax_enable_x64", True)

# Load IEEE Case 9
loader, _ = rpnn_cli._resolve_case_loader("9")
net = loader()

# Build reduced network + initial state
network, initial_state, _, keep_buses, _ = rpnn_cli.build_case(
    net, duration=5.0, num_points=501, generator_model="transient"
)

# Run
sim = Simulator(network=network)
result = sim.run(initial_state, t_final=5.0, num_points=501)
```

First run takes ~30s for JAX compilation; subsequent runs are cached.

## Gradient example

```python
def peak_freq_deviation(load_scales):
    scaled = initial_state.at[3:, 0, 0].multiply(load_scales)
    sim.run(scaled, t_final=1.0, num_points=101)
    omegas = jnp.array([s[:3, 0, 1] for _, s in sim.history])
    return jnp.max(jnp.abs(omegas))

grad = jax.grad(peak_freq_deviation)(jnp.ones(3))
```

## Events

```python
sim = Simulator(network=network)
sim.add_step_event(bus_idx=3, comp_idx=0, indices=[0, 1], deltas=[0.3, 0.1], T_event=0.5)
sim.add_line_outage(bus_i=0, bus_j=1, T_event=1.0)
sim.add_bus_short_circuit(bus=2, g_fault=5.0, b_fault=0.0, T_event=1.5)
```

## Components

| Type | Module | States |
|---|---|---|
| Synchronous generator (classic) | `components.synchronous` | 5 + V,θ |
| Synchronous generator (transient, AVR/PSS) | `components.synchronous` | 7 + V,θ |
| GFL inverter (averaged) | `components.inverter_models` | 6 + V,θ |
| GFL inverter (LCL/EMT) | `components.inverter` | 10 + V,θ |
| Induction motor | `components.dynamic_loads` | 3 + V,θ |
| Exponential recovery load | `components.dynamic_loads` | 2 + V,θ |
| Constant P/Q, shunt, idle | `components.static` | algebraic |

Custom components need two functions: `dynamics(t, y, voltage_fn)` and `current_fn(y)`.

## Voltage solvers

| Solver | Method | Best for |
|---|---|---|
| `"newton"` | Full Newton-Raphson | Default, most robust |
| `"chord"` | Frozen Jacobian | Small networks (<50 buses) |
| `"broyden"` | Rank-1 Jacobian updates | Medium networks |
| `"schur"` | Schur-complement decomposition | Large networks (100+) |

## Integrators

Explicit: RK1 through RK5. Implicit: SDIRK2, IMEX-ARK3/4. Adaptive: Diffrax (Kvaerno5, Tsit5).

IMEX schemes treat stiff dynamics (AVR, PLL) implicitly while stepping slow dynamics explicitly, allowing larger macro-steps.

## Project layout

```
time_domain_differentiable/
├── components/       # generators, inverters, loads, motors
├── models/           # RPNN core, voltage residual solvers
├── fusion/           # vectorized solver, guard events
├── network/          # topology, admittance matrices
├── simulation/       # Simulator, scan loop, guard logic
├── solvers/          # Assimulo wrapper (validation)
├── cli/              # case builders, entry points
├── utils/            # timestep heuristics
├── plotter.py
└── component_tester.py
tests/                # pytest suite
tutorials/            # runnable examples
benchmarks/           # profiling scripts
docs/                 # API ref, solver whitepaper
```

## Accuracy

Validated against Assimulo IDA (atol=rtol=1e-6) with transient generators and `multirate_iterations=2`:

| Case | Buses | Voltage MAE (p.u.) |
|---|---|---|
| IEEE 9 | 9 | ~1e-5 |
| IEEE 14 | 14 | ~1e-5 |
| IEEE 30 | 30 | 7.3e-6 |
| IEEE 118 | 118 | ~1e-5 |

## Tutorials

See `tutorials/` for worked examples covering simulation basics, gradient-based optimization, custom components, neural surrogates, and Monte Carlo analysis.

## Tests

```bash
python -m pytest tests/ -x --timeout=180
```

## License

MIT
