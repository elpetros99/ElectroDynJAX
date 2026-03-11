# Solver Architecture

## 1. Overview

This solver implements transient-stability and EMT workflows in JAX. Everything
-- component ODEs, algebraic network solves, event handling, guard logic --
lives inside a single `lax.scan`, compiling to one XLA kernel. This gives us
automatic differentiation through the full simulation and easy batching via
`jax.vmap`.

The two things that set this apart from tools like RAMSES or EMTP:
1. `jax.grad` works through the entire simulation (no finite differences needed)
2. No host/device round-trips -- the scan body handles events and guards in-stream

---

## 2. Architecture overview

### 2.1 The `lax.scan` macro-step loop

The simulation is driven by `_scan_integration`, a JIT-compiled `lax.scan`
that advances the system through a sequence of **macro-steps**:

```
for each macro-step dt:
    1. Apply any scheduled events (load steps, line outages, bus faults)
    2. Integrate component ODEs over dt (with per-component sub-cycling)
    3. Solve the voltage residual equation: find V such that I_inj(V) = Y * V
    4. (Optional) Multirate iteration: re-integrate with updated V, repeat until converged
    5. Evaluate guard events (line limits, voltage limits, frequency limits)
    6. If a guard triggers: update network admittance Y mid-scan
    7. Record trajectory for history / training loss
```

Every step above is implemented with JAX primitives (`jnp.where`, `lax.cond`,
`lax.fori_loop`). No Python control flow is used inside the scan body, so the
entire loop compiles to a single XLA executable with **static tensor shapes**.
This means:

- The compiled binary is **reused** across runs with different parameters.
- `jax.grad` can differentiate through the full simulation.
- `jax.vmap` can batch thousands of scenarios with zero overhead.

### 2.2 Static computation graph

To remain XLA-compilable and differentiable, the solver avoids all
dynamic-shape operations:

- **Events** are encoded as pre-allocated arrays of (time, bus, delta) tuples.
  A mask array controls which events are active at each step, replacing Python
  `if` statements with `jnp.where`.
- **Guard outcomes** travel as part of the scan carry state. Triggered guards
  update `G` and `B` matrices in-place (via `.at[].add()`) rather than
  rebuilding the network.
- **Component sub-cycling** uses a fixed maximum sub-step count per type;
  inactive sub-steps are masked out with `jnp.where` rather than short-circuit
  Python loops.

The result is a computation graph whose shape is determined once at compile
time and remains invariant to the particular scenario being simulated.

---

## 3. Component integration

### 3.1 Available integrators

Components select their ODE integrator at construction time via the
`integrator` parameter. The solver ships three families of built-in
integrators plus an optional Diffrax backend:

#### Explicit Runge-Kutta schemes

| Name | Order | Stages | Notes |
|---|---|---|---|
| `rk1` (Euler) | 1 | 1 | Debugging / prototyping only |
| `rk2` (Midpoint) | 2 | 2 | |
| `rk3` (Kutta) | 3 | 3 | |
| `rk4` (Classic) | 4 | 4 | Default; best general-purpose choice |
| `rk4_38` (3/8-rule) | 4 | 4 | Alternative 4th-order tableau |
| `rk5` | 5 | 6 | Higher accuracy for smooth problems |
| `rk5_cash_karp` | 5 | 6 | Cash-Karp variant |

These are **conditionally stable**: the macro-step `dt` must satisfy the
CFL-like condition `|lambda_max * dt| < R` where `R` is the stability region
radius and `lambda_max` is the fastest eigenvalue of the component Jacobian.
For RK4, `R ~ 2*sqrt(2) ~ 2.83`.

#### IMEX (Implicit-Explicit) Additive Runge-Kutta schemes

| Name | Order | Stages | Implicit property | Notes |
|---|---|---|---|---|
| `imex_ssp2` | 2 | 2 | L-stable | Strong stability preserving |
| `imex_midpoint` | 2 | 2 | A-stable | Symplectic properties |
| `imex_ars222` | 2 | 2 | L-stable | Ascher-Ruuth-Spiteri |
| `imex_ars443` | 3 | 4 | L-stable | Good for moderately stiff problems |
| `imex_ark3` | 3 | 4 | L-stable | **Kennedy-Carpenter ARK3(2)4L[2]SA -- recommended for power systems** |
| `imex_ark4` | 4 | 6 | L-stable | Highest accuracy IMEX option |

IMEX schemes split the right-hand side into explicit (non-stiff) and implicit
(stiff) parts:

```
dy/dt = f_explicit(t, y) + f_implicit(t, y)
```

The explicit part is treated with an explicit RK tableau; the implicit part is
solved with a diagonally-implicit (SDIRK) tableau using a fixed number of
Newton iterations (default 4) implemented via `lax.scan` -- no branching, fully
GPU-friendly.

**Why IMEX matters for power systems:** Synchronous generators with AVR/PSS
have fast electrical eigenvalues (AVR time constant T_A ~ 0.01-0.1 s) coupled
with slow mechanical dynamics (inertia H ~ 3-10 s). An explicit scheme must
resolve the fast mode, forcing small `dt`. IMEX treats the fast AVR dynamics
implicitly (L-stable, no step-size restriction from stiffness) while stepping
the slow swing equation explicitly, allowing 5-10x larger macro-steps.

#### Diffrax adaptive solvers

| Name | Type | Notes |
|---|---|---|
| `kvaerno5` | Implicit (SDIRK) | 5th-order, L-stable; highest accuracy |
| `tsit5` | Explicit | Tsitouras 5(4); adaptive step-size control |

Diffrax solvers use adaptive step-size control and are the most robust option
for stiff systems, but they introduce variable work per step which can reduce
`vmap` throughput.

### 3.2 Sub-cycling (multirate inner steps)

Each component can run **multiple sub-steps** per macro-step via the
`subcycles` parameter (typically 1-8). The integrator advances the component
ODE `subcycles` times with step `dt / subcycles` while the bus voltage is
interpolated between the start and end of the macro-step.

This allows fast components (EMT inverters, motors) to run at fine resolution
while slow components (classic generators, static loads) take a single step --
all within the same macro-step scan, compiled to a single kernel.

All component types in a bus are integrated in parallel via `jax.vmap`.
Inactive sub-steps (when a component has fewer subcycles than the maximum) are
masked with `jnp.where` to maintain static shapes.

### 3.3 Accuracy and stability with too few macro-steps

When `num_points` is too low (i.e. the macro-step `dt` is too large), the
integrators degrade differently:

**RK4 (explicit, 4th-order):**
- Accurate to O(dt^4), but conditionally stable.
- When `dt` exceeds the stability limit for the fastest component eigenvalue,
  the solution develops **oscillatory instability**: states start to ring with
  growing amplitude until NaN.
- Symptom: voltages or rotor angles oscillate with doubling amplitude.
- Fix: increase `num_points`, or add sub-cycles to the offending component.

**IMEX ARK3 (implicit-explicit, 3rd-order):**
- Accurate to O(dt^3) -- one order lower than RK4.
- The implicit part is **L-stable**: stiff modes (AVR, PLL, fast current
  loops) are unconditionally damped regardless of `dt`.
- When `dt` is too large, accuracy degrades smoothly (the trajectory drifts
  from the reference) but the solution **stays bounded**. No oscillatory
  blow-up.
- Allows 5-10x larger `dt` than RK4 for systems with stiff AVR/PSS dynamics.
- Symptom of too-large `dt`: smooth but visible drift from the Assimulo
  reference; voltage and angle errors grow proportionally to `dt^3`.

**IMEX ARK4 (implicit-explicit, 4th-order):**
- Same accuracy order as RK4 but with implicit L-stability on the stiff part.
- Best of both worlds: 4th-order accuracy *and* unconditional stability on
  fast dynamics.
- Use when the highest accuracy is needed but explicit RK4 is limited by
  stiffness.

**Euler / RK1 (explicit, 1st-order):**
- Accurate to O(dt) only. Diverges easily for any `dt > tau_min` where
  `tau_min` is the smallest time constant.
- Intended only for debugging and prototyping.

**Rule of thumb:** If a simulation with explicit RK4 develops oscillatory
instability and reducing `dt` is too expensive, switch to `imex_ark3` or
`imex_ark4`. The IMEX solver will stay bounded at the same `dt` and produce
useful (if slightly less accurate) results. Then add sub-cycles or increase
`num_points` to recover accuracy.

---

## 4. Voltage residual solve

At every macro-step, after integrating component ODEs, the solver must find
bus voltages V that satisfy Kirchhoff's current law:

```
F(V) = I_inj(V) - Y * V = 0
```

where `I_inj(V)` is the sum of component current injections (which depend on
voltage) and `Y = G + jB` is the network admittance matrix. This nonlinear
system is solved by one of four backends:

### 4.1 Newton-Raphson (`"newton"`)

Recomputes the full Jacobian J = dF/dV at every iteration. Most robust for
severe faults and rapid topology changes. Converges quadratically near the
solution. Recommended as the default for correctness validation.

### 4.2 Chord method (`"chord"`)

Computes the Jacobian once (at the initial guess) and reuses it for all
iterations within a step. Trades quadratic convergence for speed: each
iteration is a single back-substitution instead of a Jacobian evaluation.
**Fastest for networks under ~50 buses** where the Jacobian doesn't change
much between iterations.

### 4.3 Broyden method (`"broyden"`)

Quasi-Newton: maintains a rank-1 approximation of the Jacobian that is
updated cheaply after each iteration. Convergence is super-linear (between
chord and Newton). A good balance of speed and robustness for medium-sized
networks.

### 4.4 Jacobian-free Newton-Krylov (`"jfnewton"`)

Approximates the Jacobian-vector product via finite differences, avoiding
explicit Jacobian construction. Useful when the Jacobian is expensive to form
(large sparse networks) but the linear system can be solved iteratively.

### 4.5 Schur-complement decomposition (`"schur"`, `"schur_refresh"`)

Partitions the bus set using METIS graph partitioning into interior and
separator nodes. Solves the reduced Schur-complement system on the separator
first, then back-substitutes for interior buses. **Scales best for networks
with 100+ buses.** The `"schur_refresh"` variant periodically recomputes the
Jacobian factors for improved robustness during long simulations.

### 4.6 Differentiability of the voltage solve

All backends run inside `lax.fori_loop` with a **fixed iteration count** (no
early exit). This makes the solve differentiable: `jax.grad` back-propagates
through every Newton iteration. The fixed iteration count also ensures
constant work per step, which is important for `vmap` throughput when batching
scenarios.

### 4.7 Multirate voltage-component coupling

After the voltage solve, the simulator optionally re-integrates components
with the updated voltage profile and re-solves voltages, iterating until
convergence:

```
for k = 1 to multirate_iterations:
    V_new = voltage_solve(I_inj(V_old))
    if ||V_new - V_old|| < multirate_tol: break
    V_old = V_new
    re-integrate components with V_new
```

- `multirate_iterations=1`: No re-integration (fast, sufficient for small
  disturbances).
- `multirate_iterations=2`: Recommended for validated accuracy against
  Assimulo (~10^-5 p.u.).
- `multirate_iterations=5-10`: Conservative, for severe faults or very stiff
  systems.
- `force_second_pass=True`: Always do at least 2 passes regardless of the
  tolerance check.

The convergence check uses `jnp.where` (not Python `if`), so the iteration
count is data-dependent but the maximum is fixed at compile time.

---

## 5. Event system

### 5.1 Scheduled events

The solver supports four event types, all specified before simulation:

| Event | API | Effect |
|---|---|---|
| Load / parameter step | `add_step_event(bus, comp, indices, deltas, T)` | Instantly modify component parameters at time T |
| Line outage | `add_line_outage(bus_i, bus_j, T)` | Zero out admittance between buses i and j |
| Bus fault | `add_bus_short_circuit(bus, g_fault, b_fault, T)` | Add fault admittance to bus diagonal |
| Fault clearance | `add_bus_short_circuit(bus, -g_fault, -b_fault, T)` | Remove fault admittance (negative deltas) |

Events are encoded as pre-allocated arrays: `(event_time, bus_indices,
delta_values, active_mask)`. At each macro-step, the scan body checks which
events fall within the current interval (using `jnp.where`) and applies
them by modifying the `G`, `B` matrices or component parameter vectors
in-place. No host callback or rewind is needed.

### 5.2 Guard events (protection)

Guard events are conditions monitored continuously during simulation:

- **Line current limits** (thermal overload)
- **Bus voltage limits** (under/over-voltage)
- **Frequency deviation limits** (generator speed)

Guards are evaluated at every macro-step inside the scan. When a guard trips:
1. The crossing time is interpolated from the current and previous state.
2. The network admittance is updated (e.g. trip the overloaded line).
3. The guard mask in the carry state records the trip.

**Adaptive checking:** When the system is in quasi-steady-state (state
derivatives are small), guard evaluation is skipped, reducing overhead from
20-30% to <5% of total simulation time (see `docs/GUARD_EVENT_OPTIMIZATION.md`
for benchmarks).

**No rewind:** Unlike EMT tools that detect a trip, rewind to the last
checkpoint, and replay with smaller steps, this solver handles trips
in-stream. The guard metadata travels with the scan carry, and admittance
updates happen immediately. This avoids the recompilation that a variable
step-count would require.

---

## 6. Differentiability

Every operation in the solver is implemented with JAX primitives:

| Operation | JAX primitive | Why differentiable |
|---|---|---|
| Time integration | `lax.scan` | Unrolled static loop, AD through all steps |
| Voltage solve (Newton) | `lax.fori_loop` | Fixed iteration count, AD through iterations |
| Sub-cycling | `lax.scan` with mask | Masked inactive steps, gradients zero'd |
| Event application | `jnp.where` | Smooth switching via indicator functions |
| Guard detection | `jnp.where` | Gradient flows through both branches |
| Network update | `.at[].add()` | In-place update, standard AD |

This means:
- `jax.grad(sim.run)(params)` gives gradients of any simulation output
  (voltage, frequency, loss) with respect to any input (generator parameters,
  load profiles, controller gains).
- `jax.vmap(sim._run_scan)(batch_states)` runs thousands of scenarios in
  parallel on a single GPU.
- Neural surrogate components (PINNs, neural ODEs) can be co-trained with
  physical components inside the same scan, sharing the same voltage solve.

---

## 7. Practical guidance

### 7.1 Choosing a component integrator

| Scenario | Recommended integrator | Why |
|---|---|---|
| General-purpose, moderate stiffness | `rk4` | 4th-order accurate, fast, well-understood |
| Generators with fast AVR/PSS (T_A < 0.05 s) | `imex_ark3` or `imex_ark4` | L-stable on stiff part, allows larger dt |
| EMT inverters with LCL filter | `rk4` with 4-8 subcycles, or `imex_ark3` | Fast electrical dynamics need fine resolution |
| Quick prototyping / debugging | `rk1` (Euler) | Fast compilation, low accuracy |
| Highest accuracy requirement | `diffrax` (`kvaerno5`) | Adaptive step control, 5th-order |

### 7.2 Choosing a voltage solver

| Network size | Recommended solver | Why |
|---|---|---|
| < 30 buses | `"chord"` | Fastest; Jacobian barely changes per step |
| 30-100 buses | `"broyden"` | Good speed/robustness balance |
| Any size, first validation | `"newton"` | Most robust, quadratic convergence |
| > 100 buses | `"schur"` | Exploits sparsity via METIS partitioning |

### 7.3 Timestep selection

| Component mix | Macro-step dt | num_points for 5 s |
|---|---|---|
| Static loads only | 10-100 ms | 50-500 |
| Classic generators | 10-50 ms | 100-500 |
| Transient generators (with AVR) | 5-25 ms | 200-1000 |
| Averaged inverters | 5-25 ms | 200-1000 |
| Mixed system with faults | 5-10 ms | 500-1000 |
| EMT inverter study | 0.1-1 ms | 5000-50000 |

### 7.4 Multirate tuning

- Start with `multirate_iterations=2`, `force_second_pass=True`. This
  achieves ~10^-5 p.u. agreement with Assimulo on IEEE Cases 9/14/30/118.
- If the simulation is too slow, try `multirate_iterations=1`. Accuracy
  degrades to ~10^-3 p.u. but compile time drops.
- For severe faults (g_fault > 10 p.u.), increase to
  `multirate_iterations=5` or `10`.

### 7.5 When integrator choice alone isn't enough

If explicit RK4 oscillates and switching to IMEX isn't an option:
1. **Add sub-cycles** (`subcycles=4` or `8`) to the stiff component.
2. **Increase `num_points`** (halve the macro-step).
3. **Use Diffrax** (`integrator="diffrax"`) for the stiff component only;
   other components can remain on RK4.

---

## 8. Validated accuracy

The solver has been validated against the Assimulo IDA reference solver
(atol=rtol=1e-6) on the following IEEE test cases using transient generator
models with `multirate_iterations=2`:

| Case | Buses | Generators | Events validated | Voltage MAE (p.u.) | Angle MAE (rad) |
|---|---|---|---|---|---|
| IEEE 9 | 9 | 3 | Mechanical power step | ~10^-5 | ~10^-5 |
| IEEE 14 | 14 | 5 | Mechanical power step | ~10^-5 | ~10^-5 |
| IEEE 30 | 30 | 6 | Fault + clearance, line outage, Pm step | 7.3e-06 | 5.1e-05 |
| IEEE 118 | 118 | 54 | Mechanical power step (benchmarked) | ~10^-5 | ~10^-5 |

All four voltage solvers (Newton, Chord, Broyden, Schur) achieve the same
accuracy on these cases; the choice of solver affects only speed.

---

## 9. SDIRK2 integrator

In addition to the existing explicit RK and IMEX schemes, the vectorized
integration path now supports an L-stable **SDIRK2** (singly diagonally
implicit Runge-Kutta, 2nd order) method.  It uses fixed-point iteration
(no Jacobian assembly) so it is fully GPU-friendly with a fixed iteration
count:

```
Network(G, B, components, component_integrator="sdirk2")
```

The SDIRK2 scheme uses γ = 1 − √2/2 ≈ 0.293 and achieves:

- **L-stability**: stiff modes are unconditionally damped
- **2nd-order accuracy**: sufficient for power system transients
- **Only 2 implicit stages** per step vs 4 explicit stages for RK4,
  reducing function evaluations per step

### 9.1 Benchmark results

| Configuration | JIT Compile (s) | Execution (ms) | Scenario |
|---|---|---|---|
| RK4 + multirate | 22.5 | 602.1 | Mech. power step, IEEE-9 |
| RK4 + predictor-corrector | 18.8 | 354.9 | Mech. power step, IEEE-9 |
| SDIRK2 + multirate | 19.2 | 509.1 | Mech. power step, IEEE-9 |
| SDIRK2 + predictor-corrector | **16.1** | **256.7** | Mech. power step, IEEE-9 |
| RK4 co-sim (gen+inverter) | 23.2 | 892.5 | RMS-EMT co-simulation |
| SDIRK2 co-sim (gen+inverter) | 19.3 | 604.2 | RMS-EMT co-simulation |

**Key takeaway**: SDIRK2 + predictor-corrector achieves a **2.3× speedup**
in execution and **29% faster compilation** compared to the baseline
RK4 + multirate configuration, without sacrificing accuracy for moderate
disturbances.

---

## 10. Coupling strategies

The `Simulator` now exposes a `coupling_strategy` parameter that selects
how the ODE integration and voltage residual solve interact at each
macro-step.  Three strategies are available:

### 10.1 Multirate (default)

```python
Simulator(network, coupling_strategy="multirate",
          multirate_iterations=2, force_second_pass=True)
```

Integrate → solve voltage → re-integrate with updated voltage → re-solve.
Most accurate (~10⁻⁵ p.u.), but each extra pass roughly doubles the
integration work.

### 10.2 Predictor-corrector

```python
Simulator(network, coupling_strategy="predictor_corrector")
```

Integrate components once with the current voltage → solve voltage once.
No second integration pass.  ~1.7× faster than multirate with 2 passes.
Accuracy remains within ~10⁻⁴ p.u. for moderate disturbances.

### 10.3 Simultaneous

```python
Simulator(network, coupling_strategy="simultaneous")
```

Embed a lightweight diagonal Newton voltage correction inside each RK
sub-step.  The component ODE evaluation sees an updated voltage at every
stage.  Fastest for tightly-coupled systems, but the inner Newton uses
only 2-3 iterations and may be less robust for severe faults.

### 10.4 Custom strategies

Users can register custom strategies by extending the
`COUPLING_STRATEGIES` tuple in `network/__init__.py` and implementing the
coupling logic in a Simulator subclass.

---

## 11. RMS-EMT co-simulation

The unified multirate framework supports mixed-fidelity simulation where
slow RMS components (synchronous generators with AVR/governor/PSS) and
fast EMT components (GFL inverters with LCL filters) coexist in the same
`jax.lax.scan`.  This is achieved via per-component subcycling:

- **Generators**: 1 subcycle per macro-step (RMS timescale)
- **EMT inverters**: 2–8 subcycles per macro-step (EMT timescale)

The voltage coupling bridges both fidelity levels through the shared
algebraic network solve.  Benchmark results with IEEE Case 9 + GFL
inverter at bus 4:

| Integrator | Compile (s) | Execution (ms) |
|---|---|---|
| RK4 | 23.2 | 892.5 |
| SDIRK2 | 19.3 | 604.2 |

The SDIRK2 implicit integration is particularly beneficial for EMT
inverters whose LCL filter dynamics are stiff.

---

## 12. Summary

The solver puts the entire simulation inside a `lax.scan` with fixed-iteration
Newton solves, making it both JIT-compilable and differentiable. The integrator
library covers explicit RK, L-stable IMEX, and SDIRK2; three coupling
strategies let you trade speed for accuracy. SDIRK2 + predictor-corrector is
about 2.3x faster than RK4 + multirate for moderate disturbances. All
configurations validated against Assimulo IDA on IEEE 9/14/30/118.
