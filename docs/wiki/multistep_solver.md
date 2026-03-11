# Multistep Solver

The multistep solver is the differentiable, event-aware DAE integrator that
powers every dynamic study in this repository. Its JAX implementation lives in
[`time_domain_differentiable/benchmarks/whole_system_multistep_jax.py`](../../time_domain_differentiable/benchmarks/whole_system_multistep_jax.py)
and mirrors the original Torch-based reference while keeping the entire
computation trace differentiable. This page expands on the solver architecture,
explains how to execute it, and documents the configuration knobs you will most
frequently adjust.

## Prerequisites

1. Install the scientific Python stack used throughout the project:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) point JAX to a GPU or TPU accelerator by following the upstream
   [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html).
   The solver transparently benefits from accelerator hardware but falls back to
   CPU execution when none is available.

All scripts assume double precision. If you run code from an interactive
interpreter remember to enable it manually before importing JAX modules:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Quickstart: running the solver end to end

The quickest way to generate a reference trajectory is to invoke the module as a
script. It spins up the IEEE-9 benchmark, applies a mechanical power step, and
saves diagnostic plots next to the module:

```bash
python -m time_domain_differentiable.benchmarks.whole_system_multistep_jax
```

The script prints the residual per slab, writes `multistep_results.png` with the
state and algebraic trajectories, and exits. To customise the run, create a
short helper script (or a Python REPL snippet) that imports `run_multistep` and
passes your desired configuration:

```python
from time_domain_differentiable.benchmarks.whole_system_multistep_jax import run_multistep

Ts, Xs, Ys, rx_hist, ry_hist = run_multistep(
    case_name="case14",          # IEEE case (case9, case14, case118, ...)
    t_final=2.0,                  # simulation horizon in seconds
    n_steps=401,                  # number of fixed-grid slabs (>= 2)
    lambda_alg=5.0,               # penalty scaling for algebraic residuals
    case_event={                  # optional mechanical power disturbance
        "t_event": 0.12,         # time of the event (seconds)
        "gen_idx": 2,            # generator receiving the power step
        "dPm": -0.35,            # magnitude of the step (per-unit mechanical power)
    },
)
```

The return values are:

- `Ts`: 1D array containing the collocation endpoints (seconds).
- `Xs`: 2D array with differential states for each endpoint.
- `Ys`: 2D array with algebraic states for each endpoint.
- `rx_hist` / `ry_hist`: per-slab RMS residuals for the differential and
  algebraic equations respectively.

You can feed those arrays into your own plotting pipeline or reuse the summary
plotting logic at the bottom of the module.

## Anatomy of the solver

The solver is built around the following data structures and helpers:

- `MachineArray` and `LoadArray` collect generator and load parameters into JAX
  arrays with consistent dtypes so automatic differentiation works out of the
  box.
- `EventSchedule` describes how a mechanical power step is spliced into the
  fixed integration grid (see the next section for details).
- `prepare_event_schedule` constructs the final time grid, Boolean event mask,
  and per-step power deltas.
- `initialize_voltages_and_machines` populates steady-state voltages and machine
  variables from Pandapower results, ensuring the multistep solver starts from a
  physically consistent equilibrium.
- `SlabProblemDAE` (constructed through `build_system_jax`) wraps the collocation
  basis and DAEs so Optimistix can solve each slab as a nonlinear least-squares
  problem.

Because the entire pipeline lives in JAX you can wrap the solver in
`jax.jit`/`jax.vmap` or differentiate through it without any additional work.

## Configuration reference

| Argument | Description |
| --- | --- |
| `case_name` | IEEE network to reduce (matches the Pandapower factory functions inside `build_system_jax`). |
| `t_final` | Simulation horizon in seconds. `t0` is fixed to 0.0. |
| `n_steps` | Number of fixed slabs. More slabs mean a denser grid and smaller local defect but higher cost. Must be ≥ 2. |
| `lambda_alg` | Penalty applied to the algebraic residual inside the least-squares solve. Increase it when algebraic errors dominate. |
| `case_event` | Optional dictionary describing a mechanical power step. `None` disables events. |

`case_event` supports the following keys:

| Key | Meaning |
| --- | --- |
| `t_event` | Timestamp of the disturbance. The helper inserts it into the grid so a slab boundary lands exactly at the event. |
| `gen_idx` | Generator receiving the power step (0-based index matching the order emitted by `build_system_jax`). |
| `dPm` | Magnitude of the mechanical power increment (per-unit). Positive values inject power, negative values remove it. |

If you need multiple events, call `run_multistep` repeatedly with different
schedules or extend `prepare_event_schedule` to merge multiple deltas into the
masks.

### Inspecting and customising the schedule

`prepare_event_schedule` returns an `EventSchedule` instance with five fields:

- `t_grid`: NumPy array of monotonically increasing endpoints.
- `mask`: Boolean vector marking the slab that receives the event.
- `delta`: per-slab mechanical power increments.
- `pm_index`: index into the differential state vector that corresponds to the
  generator’s mechanical power state.
- `initial_delta`: mechanical power jump applied at the initial condition when
  the event happens at `t0`.

Inspect these arrays whenever you are unsure about how your disturbance maps
onto the solver states. The helper is intentionally side-effect free and
therefore easy to unit test.

## Outputs and diagnostics

During execution the solver reports per-slab residuals in the terminal:

```
[slab   0] rx=1.83e-10 ry=2.07e-10
[slab   1] rx=2.91e-08 ry=3.24e-08 (event)
...
```

Use those numbers to verify convergence—residuals above `1e-4` usually indicate
that the grid is too coarse or that the event created a large discontinuity.
For programmatic checks, the arrays returned from `run_multistep` can be fed into
post-processing utilities that compute norms, energy integrals, or guard
conditions.

When running the module as a script you will also obtain `multistep_results.png`,
which contains three panels: differential states, algebraic states, and the RMS
residuals. Regenerate the plot after tweaking solver settings to visually
confirm the effect on the trajectories.

## Performance tips

- **Compilation caching** – `run_multistep` JIT-compiles the scan that advances
  the solution across slabs. Subsequent calls with the same shapes re-use the
  compiled executable. Keep the process alive (for example in a notebook) when
  launching parameter sweeps to avoid repeated compilation.
- **State shape changes** – switching IEEE cases alters the number of generator
  states and invalidates cached executables. This is expected; the module prints
  when a new compilation occurs so you can plan around the one-time cost.
- **Differentiation** – wrap calls in `jax.grad`, `jax.jacobian`, or `jax.value_and_grad`
  to obtain sensitivities with respect to initial conditions or event magnitudes.
  The solver is fully differentiable thanks to the JAX implementation of the
  residual minimisation.

## Extending the solver

To support new disturbance types or custom state augmentations:

1. Add the required fields to the dataclasses in
   [`whole_system_multistep_jax.py`](../../time_domain_differentiable/benchmarks/whole_system_multistep_jax.py).
2. Update `build_system_jax` so the additional variables are carried through the
   system reduction.
3. Modify `prepare_event_schedule` (or create a sibling helper) to mark the
   affected slabs and states.
4. Adjust the residual computation inside `SlabProblemDAE` so the new equations
   participate in the collocation solve.

Following these steps keeps the solver differentiable and reusable across the
rest of the codebase.

## Function reference by module

The end-to-end multistep workflow is concentrated in
[`benchmarks/whole_system_multistep_jax.py`](../../time_domain_differentiable/benchmarks/whole_system_multistep_jax.py).
Every public helper is listed below with the arguments it expects and the
objects it returns so you can identify the right extension points at a glance.

| Function | Key inputs | Returns | What it does |
| --- | --- | --- | --- |
| `kron_reduce(Y, keep, elim)` | `Y`: full admittance matrix; `keep`: buses to preserve; `elim`: buses to eliminate | Reduced admittance matrix `Ykk - Yke @ inv(Yee) @ Yek` | Performs the Kron reduction to strip zero-injection buses before simulation. |
| `prepare_event_schedule(t_grid_host, case_event, t0, tf)` | Candidate slab endpoints, optional event dict (`t_event`, `gen_idx`, `dPm`), start/end times | `EventSchedule` with snapped grid, Boolean mask, per-slab mechanical power deltas, index of the affected state, and optional initial jump | Normalises the fixed-grid schedule so mechanical power steps land on slab boundaries and exposes the delta vector used inside `run_multistep`. |
| `initialize_voltages_and_machines(net, keep, gen_buses, machine_params, baseMVA)` | Pandapower net, retained bus indices, generator bus IDs, synchronous machine parameters, system base MVA | Tuple `(init_curve, placeholders)` where `init_curve` collects `(Vmag, Vang)` per retained bus | Extracts the steady-state voltages and seeds generator state variables (mechanical power, EMF, rotor angle) using the synchronous machine catalogue. |
| `_load_pandapower_case(case_name)` | Name or alias of the IEEE case | Loaded `pandapowerNet` | Dispatches to the Pandapower factory matching the requested case and surfaces a descriptive error when the name is unsupported. |
| `build_system_jax(case_name="case9")` | IEEE case name | `(machines, loads, gen_buses, G, B, x0, y0, keep)` | Runs power flow, executes the Kron reduction, packs machine/load arrays, and emits the initial differential/algebraic states used by `run_multistep`. |
| `make_f_g(machines, gen_buses, loads, G, B)` | Machine parameters, generator bus mapping, per-bus loads, admittance matrices | Tuple `(f, g)` of callables matching the DAE residual signature | Constructs the differential (`f`) and algebraic (`g`) right-hand sides in JAX, ready for Optimistix collocation. |
| `solve_single_slab(problem, solver, t0, t1, x0, y0, lambda_alg)` | Optimistix `NonlinearProblem`, solver instance, slab boundaries, initial states, algebraic penalty | Tuple `(x1, y1, stats)` with converged slab endpoints and solver statistics | Executes the nonlinear least-squares solve for one slab, applying the algebraic penalty and returning the converged states plus diagnostics. |
| `run_multistep(**kwargs)` | Keyword arguments listed in the configuration section (`case_name`, `t_final`, `n_steps`, `lambda_alg`, `case_event`) | `(Ts, Xs, Ys, rx_hist, ry_hist)` | Full driver that assembles the system, prepares the event schedule, scans through slabs, logs per-slab residuals, and returns the collocation timeline and residual histories. |

### Dataclasses

The module also defines lightweight containers that standardise array shapes:

- `MachineArray(H, D, Xd, Xd_prime, Xq, Xq_prime, Tdp, Tqp, Rs, Ef, Zinv, omega_B)`
  collects per-generator parameters and the precomputed impedance inverse.
- `LoadArray(P, Q)` stores the per-bus active/reactive power injections after
  Kron reduction.
- `EventSchedule(t_grid, mask, delta, pm_index, initial_delta)` packages the
  snapped slab endpoints, the indicator vector for the event slab, and the power
  increments applied by `run_multistep`.

All dataclasses are simple `@dataclass` definitions and can be instantiated
directly when constructing custom study pipelines.

## Implementation map

| Path | Responsibility | Primary entry points |
| --- | --- | --- |
| `time_domain_differentiable/benchmarks/whole_system_multistep_jax.py` | Canonical JAX implementation of the collocation-based multistep solver with optional mechanical step events. | `run_multistep`, `prepare_event_schedule`, `SlabProblemDAE` |
| `time_domain_differentiable/benchmarks/adaptive_case_multistep.py` | Adaptive step-size controller, continuation initialisation, and diagnostics layered on top of the same DAEs. | `run_adaptive_multistep`, `build_adaptive_solver` |
| `time_domain_differentiable/benchmarks/batch_simulation_report.py` | Batch driver that compares Assimulo, compiled RPNN, and multistep solvers while collecting quality metrics. | `main`, `_measure_rpnn_batch_runtime` |
| `time_domain_differentiable/examples/*.py` | Self-contained experiments that exercise specific solver features (guards, compilation, comparisons). | Module-level `main` or `run_*` functions |
| `tutorials/*.py` | End-to-end guides that wrap the solver in optimisation, learning, or Monte Carlo loops. | Script-specific `main` or domain functions |

The sections below document every helper exposed by these modules so you can edit the solver confidently or use the routines as templates for your own studies.

## Function-by-function reference

### `benchmarks/whole_system_multistep_jax.py`

| Symbol | Signature | Inputs | Returns | Notes |
| --- | --- | --- | --- | --- |
| `kron_reduce` | `kron_reduce(Y, keep, elim)` | Full admittance matrix, bus indices to keep and eliminate. | Reduced admittance matrix with zero-injection buses removed. | Pure NumPy helper shared with CLI utilities. |
| `_gen_on_bus_list` | `_gen_on_bus_list(NB, gen_buses)` | Number of retained buses and generator-bus indices. | List of arrays mapping each bus to generator slots. | Internal utility used by steady-state initialisation. |
| `prepare_event_schedule` | `prepare_event_schedule(t_grid_host, case_event, t0, tf)` | Host grid, optional event dictionary, start and end times. | `EventSchedule(t_grid, mask, delta, pm_index, initial_delta)` | Inserts the disturbance into the grid so a slab boundary aligns with the event. |
| `initialize_voltages_and_machines` | `initialize_voltages_and_machines(net, keep, gen_buses, machine_params, baseMVA)` | Pandapower network, retained buses, generator indices, machine parameter dictionary, base power. | Tuple `(init_curve, placeholders)` where `init_curve` stores per-bus voltage magnitudes/angles. | Populates machine steady-state states and updates the parameter dictionary in-place. |
| `_load_pandapower_case` | `_load_pandapower_case(case_name)` | Pandapower case name (with or without `case` prefix). | Pandapower network object. | Raises a clear error when the requested case is unavailable. |
| `build_system_jax` | `build_system_jax(case_name="case9")` | Pandapower case label. | `(MachineArray, LoadArray, gen_buses, G, B, x0, y0, keep)` | Reduces the network, initialises machine/load parameters, and returns state templates. |
| `make_f_g` | `make_f_g(machines, gen_buses, loads, G, B)` | Machine/load descriptors plus reduced admittance matrices. | Tuple `(f, g)` of callables. | `f(t, x, y)` returns swing-equation derivatives; `g(t, x, y)` enforces the power-flow algebraic equations. |
| `SlabBasis` | `SlabBasis(xi, L, act_type=3)` | Collocation nodes, number of features, activation selector. | Basis object exposing `predict(betas_x, betas_y, x_left, y_left, t_left, t_right)`. | Builds the RBF/tanh design matrices used by the collocation solve. |
| `SlabProblemDAE` | `SlabProblemDAE(f, g, x0, y0, t, n_colloc=30, L=30, act_type=3, lambda_alg=1.0)` | Vector fields, initial states, time grid, and hyperparameters. | Object with cached shapes and `predict` helper. | Encapsulates a single fixed-grid DAE collocation slab for Optimistix. |
| `solve_single_slab` | `solve_single_slab(problem, solver, k, x_left, y_left, betas_init_x, betas_init_y)` | Slab descriptor, Optimistix solver, slab index, boundary values, initial coefficients. | Tuple `(betas_x, betas_y, x_right, y_right, rx_rms, ry_rms)`. | Runs a least-squares solve on slab `k` and reports RMS residual diagnostics. |
| `run_multistep` | `run_multistep(case_event=None, lambda_alg=1.0, case_name="case9", n_steps=200, t_final=1.0)` | Optional disturbance, penalty weight, Pandapower case, number of grid points, horizon. | `(t_grid, X_endpoints, Y_endpoints, rx_hist, ry_hist)` | Public entry point used by scripts and tutorials. JIT-compiles the scan, applies events, and streams convergence logs. |

**Dataclasses**

- `MachineArray`: packed generator parameters (`H`, `D`, reactances, time constants, resistance, excitation field, pre-computed inverse impedance matrix, base frequency).
- `LoadArray`: net active and reactive loads per retained bus.
- `EventSchedule`: grid with event mask, per-step deltas, mechanical power state index, and optional initial jump.

### `benchmarks/adaptive_case_multistep.py`

| Symbol | Signature | Inputs | Returns | Notes |
| --- | --- | --- | --- | --- |
| `_features_fourier` | `_features_fourier(tt, tk1, tk2, b, w)` | Evaluation nodes, slab endpoints, random phases, frequencies. | Tuple `(PHI, PHI_t, phi_end)` | Computes cosine features and derivatives for compatibility with the inverter benchmark. |
| `build_fourier_features` | `build_fourier_features(tk1, dt, xi, L, key_step, dt_min)` | Slab start, duration, collocation nodes, number of features, RNG key, minimal spacing. | `(tt, PHI, PHI_t, phi_end, b, w)` | JIT-friendly random Fourier feature generator retained for reproducibility. |
| `initial_dt_estimate` | `initial_dt_estimate(f, x0, y0, t0, atol, rtol)` | Differential residual, initial states, start time, tolerances. | Scalar initial step size. | Implements the Fehlberg-style heuristic for adaptive solvers. |
| `scaled_norm` | `scaled_norm(vec, ref, atol, rtol)` | Error vector, reference state, tolerances. | Weighted RMS norm. | Shared utility between the PI controller and diagnostics. |
| `stepsize_controller_pi` | `stepsize_controller_pi(dudt_pred, residuals_x, residuals_y, tk1, dt_k, nu, failed, prev_err, x_end, y_end, cfg, t_end)` | Predicted derivatives, slab residual history, current grid info, controller memory, configuration, horizon end. | `(dt_new, accept, err, dt_tau)` | PI controller that enforces accuracy targets and shrinkage limits. |
| `continuation_init_2pt` | `continuation_init_2pt(prev_betas, dpsi0, dpsi1, ... )` | Previous slab coefficients and boundary derivatives. | Updated coefficients for the next slab. | Performs two-point continuation initialisation; see code for full argument list. |
| `make_dae_loss` | `make_dae_loss(f, g, sqrt_lambda, slab_basis)` | Vector fields, penalty weight, optional basis. | Callable residual `(params, carry) -> vector`. | Wraps the DAE into a least-squares loss compatible with Optimistix. |
| `build_adaptive_solver` | `build_adaptive_solver(f, g, x0, y0, cfg)` | Vector fields, initial states, adaptive configuration. | Tuple `(solver_state, rollout_fn, diagnostics)` | Prepares the adaptive scan with compiled solver, feature cache, and RNG plumbing. |
| `run_adaptive_multistep` | `run_adaptive_multistep(case, cfg)` | Pandapower case name and `Config` dataclass. | `(history, diagnostics)` | Compiles the adaptive solver, executes one warm-up plus one run, and returns per-step traces. |
| `parse_args` | `parse_args(argv)` | CLI arguments. | `argparse.Namespace` | Populates `Config` from the command line. |
| `main` | `main(argv=None)` | Optional argument tuple. | Exit code `int`. | Script entry point that parses arguments, runs the solver, and writes CSV outputs. |

**Additional dataclasses**

- `Config`: Adaptive solver hyperparameters (collocation order, controller gains, tolerances, seeds, event specification).

### `benchmarks/batch_simulation_report.py`

| Symbol | Signature | Inputs | Returns | Notes |
| --- | --- | --- | --- | --- |
| `_import_or_exit` | `_import_or_exit(module, install_hint)` | Module name and optional installation message. | Imported module object. | Fails fast with a human-readable hint when optional dependencies are missing. |
| `_release_jax_cache` | `_release_jax_cache(context)` | Context string used in logs. | `None` | Clears JAX compilation caches between runs to measure cold-start timings. |
| `_json_default` | `_json_default(value)` | Arbitrary Python object. | JSON-serialisable representation. | Handles NumPy scalars, arrays, and dataclasses. |
| `_json_dumps` | `_json_dumps(payload)` | Nested payload. | Pretty-printed JSON string. | Uses `_json_default` to support NumPy values in reports. |
| `_normalise_component_steps` | `_normalise_component_steps(value)` | Component step argument (scalar, sequence, or `None`). | `int | None` | Canonicalises CLI inputs before scheduling events. |
| `_measure_rpnn_batch_runtime` | `_measure_rpnn_batch_runtime(simulator, initial_state, trajectories, step_params, args)` | Simulator plus step parameters. | Mapping with runtime and residual metrics. | Benchmarks the differentiable RPNN solver in batch mode. |
| `_parse_args` | `_parse_args()` | None (reads from `sys.argv`). | `argparse.Namespace` | CLI parser for batch experiments. |
| `_load_event_specs` | `_load_event_specs(args)` | Parsed arguments with path to JSON/CSV. | List of event dictionaries. | Normalises event files so each benchmark run receives consistent schedules. |
| `_flatten_stats` | `_flatten_stats(prefix, stats)` | String prefix and nested mapping. | Flat dictionary with dotted keys. | Simplifies writing tabular CSV reports. |
| `_interpolate_columns` | `_interpolate_columns(df, columns, grid)` | Data frame, column names, regular grid. | Interpolated data frame. | Aligns trajectories before computing metrics. |
| `_angle_difference` | `_angle_difference(theta_a, theta_b)` | Two angle arrays. | Angle difference wrapped to ±π. | Keeps phase comparisons numerically stable. |
| `_to_numpy` | `_to_numpy(array)` | Array-like. | NumPy array. | Converts JAX/PyTorch arrays to host NumPy for statistics. |
| `_metric_pack` | `_metric_pack(diff)` | Difference vector. | `(mean, max, L2)` tuple. | Shared metric computation for multiple signals. |
| `_flush_case_rows` | `_flush_case_rows(writer, rows)` | CSV writer and buffered rows. | `None` | Writes buffered statistics to disk. |
| `_prepare_adaptive_config` | `_prepare_adaptive_config(args)` | CLI namespace. | Adaptive `Config` dataclass. | Reuses the adaptive benchmark defaults while allowing overrides. |
| `main` | `main()` | None. | `None` | Entry point that iterates over cases/events, runs the chosen solvers, and writes consolidated JSON/CSV reports. |

## Extending and customising the solver

1. **Add new event types** – Start from `prepare_event_schedule` if you only need additional mechanical step events. To model simultaneous events or different state perturbations, extend the helper to emit a dictionary of indices/deltas and edit the `run_multistep` scan body where `apply_delta` currently touches only mechanical power states.
2. **Swap collocation bases** – `SlabBasis` encapsulates the design matrices. To experiment with alternative basis functions, add new `act_type` branches or create a sibling class exposing the same `predict` API, then update `SlabProblemDAE.__post_init__` to select it.
3. **Integrate alternative nonlinear solvers** – `solve_single_slab` accepts any Optimistix least-squares solver. Instantiate the solver in `run_multistep` (or pass it in) and keep the residual splitter unchanged so diagnostics remain comparable.
4. **Vectorise over scenarios** – Wrap `run_multistep` inside `jax.vmap` across batches of initial conditions or events. Ensure all inputs are JAX arrays with leading batch axes; the solver already avoids Python side effects inside the scan.
5. **Differentiate through trajectories** – The returned `t_grid`, `X_endpoints`, and `Y_endpoints` are JAX arrays, so you can compute sensitivities with `jax.grad`/`jax.jacrev`. Retain `jax.enable_x64` for numerical stability and, if differentiating through event magnitudes, treat the event deltas as JAX tracers rather than Python floats.
6. **Hook into adaptive control** – The adaptive benchmark exposes `build_adaptive_solver` and `run_adaptive_multistep`. Reuse those when you need variable step sizes, customised PI gains, or alternative acceptance logic; the returned history already contains accepted steps, rejected attempts, and per-step tolerances.
7. **Produce batch reports** – Use `benchmarks/batch_simulation_report.py` as a template for large sweeps. The helper normalises CLI arguments, aligns trajectories, and exports JSON/CSV so you can plug results into dashboards without rewriting boilerplate.

Combine these extension points with the tutorial and example scripts to shorten the path from experimentation to production-quality studies.
