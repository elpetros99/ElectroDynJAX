# Examples and Benchmarks

The repository ships several command-line entry points and support scripts that stress-test the simulator under realistic workloads. This page organises them into reproducible workflows, documents their CLI options, and explains how to customise the runs for your own studies. Every script assumes you installed the dependencies via `pip install -r requirements.txt` and that you run commands from the repository root. Most programs write CSV reports or figures next to the working directory; create an output folder if you prefer to isolate artefacts.

## Batch benchmarking across IEEE cases

`time_domain_differentiable/benchmarks/batch_simulation_report.py` orchestrates a sweep over multiple IEEE test systems while comparing Assimulo, the adaptive multistep integrator, and the JAX recurrent power-network (RPNN) solver. Launch it with:

```bash
python -m time_domain_differentiable.benchmarks.batch_simulation_report     --cases case9 case14 case118     --duration 1.0     --num-points 21 41 101     --batch-sizes 10 20 30     --max-events 3     --output reports/benchmark_case9_case14_case118.csv
```

### CLI reference

| Flag | Description |
| --- | --- |
| `--cases` | IEEE systems to benchmark. Each case triggers its own Pandapower reduction and JAX compilation. |
| `--duration` | Simulation horizon in seconds shared by all solvers. |
| `--num-points` | Sample counts for the fixed-grid solvers (vector argument). |
| `--batch-sizes` | Batch sizes used to extrapolate compile/run timings. |
| `--max-events` | Number of disturbance scenarios to execute incrementally. |
| `--event-file` / `--event-json` | Provide custom disturbances as JSON. Each entry mirrors the dictionaries emitted by the built-in defaults. |
| `--atol`, `--rtol` | Assimulo tolerances. Increase for tighter reference trajectories. |
| `--adaptive-feature` | Adaptive multistep feature family (`rbf` or `tanh`). |
| `--adaptive-colloc`, `--adaptive-basis` | Collocation nodes and basis functions for the adaptive solver. |
| `--rpnn-integrator` | Component integrators for the RPNN (e.g. `diffrax`, `heun`, `rk4`). |
| `--rpnn-diffrax-solver` | Diffrax backend when the integrator is `diffrax` (`kvaerno5`, `tsit5`, or `rk4`). |
| `--rpnn-rtol`, `--rpnn-atol` | Diffrax tolerance pair; ignored by explicit Runge–Kutta integrators. |
| `--rpnn-warmup` | Number of warm-up executions that are not timed. |
| `--seed` | Base random seed used for scenario construction. |
| `--output` | Destination CSV path (required). |
| `--verbose` | Enable verbose logging from the underlying solvers. |

### Outputs

- CSV file aggregating wall-clock timings, residuals, and error metrics per solver/case/event combination.
- Optional diagnostic plots if you pass extra flags such as `--plot-trajectories` (see the script for advanced options).
- Progress bars printed via `tqdm`, including cache-flush notifications when the driver compiles new JAX executables.

### Customising the sweep

- Provide a JSON file with an array of event dictionaries via `--event-file` to use deterministic disturbances instead of the built-in random ones.
- Benchmark multiple RPNN component integrators in one run by passing a list to `--rpnn-integrator`.
- On GPU-backed machines, increase `--batch-sizes` to explore larger throughputs. The script clears the JAX compilation cache between scenarios via `_release_jax_cache` to keep memory growth under control.

## Adaptive case multistep study

`time_domain_differentiable/benchmarks/adaptive_case_multistep.py` reuses the multistep machinery with an adaptive step controller. It focuses on IEEE case-9 and case-14 systems and exposes many of the internal solver knobs.

```bash
python -m time_domain_differentiable.benchmarks.adaptive_case_multistep     --case case14     --duration 1.5     --pi-atol 1e-3     --pi-rtol 1e-6     --event-time 0.12     --event-delta-pm -0.3
```

The script compiles the adaptive solver, runs a warm-up execution, performs a production simulation, prints residual norms per accepted step, and persists CSV files with the time grid, step sizes, controller gains, and residual traces. Use the CSV outputs to replicate experiments in notebooks or dashboards.

## Examples index

The `time_domain_differentiable/examples` package collects self-contained experiments. Each file can be invoked with `python -m time_domain_differentiable.examples.<name>` unless noted otherwise. Highlights include:

- `line_current_guard.py` – demonstrates component guard triggers.
- `compare_assimulo_rpnn.py` – reproduces the Assimulo vs RPNN comparisons from the paper.
- `compiled_batch_rpnn.py` – compiles a batched RPNN executor for amortised throughput.
- `run_rpnn_gpu.py` – ensures the simulator runs on GPU and compares throughput against CPU fallback.
- `compare_compiler_specialization.py` – evaluates the impact of compiling specialised executables per event layout.

The function reference below details the helpers available inside each script so you can reuse them in your own studies.

## Function reference by file

### Benchmarks

#### `benchmarks/batch_simulation_report.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_import_or_exit` | `_import_or_exit(module, install_hint)` | Module name plus optional installation hint. | Imported module object. | Dynamically imports optional dependencies (e.g. Diffrax) and aborts with a helpful message if they are missing. |
| `_release_jax_cache` | `_release_jax_cache(context)` | Human-readable context string. | `None`. | Frees cached executables between runs to obtain clean timing measurements. |
| `_json_default` | `_json_default(value)` | Arbitrary Python/NumPy value. | JSON-compatible primitive. | Normalises NumPy scalars/arrays for JSON dumping. |
| `_json_dumps` | `_json_dumps(payload)` | Nested payload. | Formatted JSON string. | Thin wrapper that passes `_json_default` to `json.dumps`. |
| `_normalise_component_steps` | `_normalise_component_steps(value)` | CLI argument describing component perturbations. | `int | None`. | Converts scalar/list values into canonical integers so downstream schedulers agree on the number of perturbations. |
| `_measure_rpnn_batch_runtime` | `_measure_rpnn_batch_runtime(simulator, initial_state, trajectories, step_params, args)` | Simulator instance, initial state array, prepared disturbance trajectories, parsed CLI arguments. | Mapping with timing and residual metrics. | Executes the RPNN solver in batch and captures throughput statistics. |
| `_parse_args` | `_parse_args()` | None (reads `sys.argv`). | `argparse.Namespace`. | Declares CLI flags for case selection, solver toggles, tolerance overrides, and output paths. |
| `_load_event_specs` | `_load_event_specs(args)` | Parsed CLI namespace. | List of event dictionaries. | Reads JSON/CSV event descriptions and falls back to the built-in defaults. |
| `_flatten_stats` | `_flatten_stats(prefix, stats)` | Prefix string and nested mapping. | Flat dictionary with dotted keys. | Makes hierarchical metrics easy to store in CSV rows. |
| `_interpolate_columns` | `_interpolate_columns(df, columns, grid)` | Pandas DataFrame, column names, target time grid. | Interpolated DataFrame. | Resamples trajectories on a common grid before error comparison. |
| `_angle_difference` | `_angle_difference(theta_a, theta_b)` | Two angle arrays. | Wrapped difference array. | Maintains numerical stability when comparing voltage phases. |
| `_to_numpy` | `_to_numpy(array)` | Array-like input (JAX, torch, list). | NumPy array. | Harmonises data types before metric computation. |
| `_metric_pack` | `_metric_pack(diff)` | Difference array. | Tuple `(mean, max, l2)`. | Shared aggregator for residual/error magnitudes. |
| `_flush_case_rows` | `_flush_case_rows(writer, rows)` | CSV DictWriter and list of rows. | `None`. | Flushes buffered metrics for a single case to disk. |
| `_prepare_adaptive_config` | `_prepare_adaptive_config(args)` | CLI namespace. | Adaptive `Config` dataclass. | Bridges CLI options to the adaptive solver defaults. |
| `main` | `main()` | None. | `None`. | End-to-end driver that sweeps IEEE cases, compiles requested solvers, and emits JSON/CSV artefacts. |

#### `benchmarks/adaptive_case_multistep.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_features_fourier` | `_features_fourier(tt, tk1, tk2, b, w)` | Evaluation nodes, slab endpoints, random phases/frequencies. | `(PHI, PHI_t, phi_end)` | Generates cosine basis functions and derivatives for feature experiments. |
| `build_fourier_features` | `build_fourier_features(tk1, dt, xi, L, key_step, dt_min)` | Slab start, step length, collocation nodes, feature count, PRNG key, minimum resolution. | `(tt, PHI, PHI_t, phi_end, b, w)` | JIT-friendly wrapper that seeds `_features_fourier` with random weights. |
| `initial_dt_estimate` | `initial_dt_estimate(f, x0, y0, t0, atol, rtol)` | Vector field, initial state, start time, tolerances. | Scalar step-size guess. | Implements Fehlberg-style heuristic to start the adaptive loop. |
| `scaled_norm` | `scaled_norm(vec, ref, atol, rtol)` | Residual vector, reference state, tolerances. | Weighted RMS norm. | Shared helper for PI control and convergence diagnostics. |
| `stepsize_controller_pi` | `stepsize_controller_pi(dudt_pred, residuals_x, residuals_y, tk1, dt_k, nu, failed, prev_err, x_end, y_end, cfg, t_end)` | Predictor derivatives, residual histories, current slab boundaries, PI controller state, configuration, horizon end. | `(dt_new, accept, err, dt_tau)` | Implements the proportional-integral step-size selection with acceptance logic. |
| `continuation_init_2pt` | `continuation_init_2pt(prev_betas, dpsi0, dpsi1, alpha, betas_prev, scale)` | Previous basis coefficients, boundary derivatives, damping parameters. | Updated coefficient tuple. | Supplies warm starts to the nonlinear solve by extrapolating from the previous slab. |
| `make_dae_loss` | `make_dae_loss(f, g, sqrt_lambda, slab_basis)` | Vector fields, penalty weight, optional cached basis. | Callable residual function. | Packages the DAE residuals into a form Optimistix accepts for least-squares solves. |
| `build_adaptive_solver` | `build_adaptive_solver(f, g, x0, y0, cfg)` | Vector fields, initial states, adaptive configuration. | `(solver_state, rollout_fn, diagnostics)` | Compiles the adaptive solver, seeds RNGs, and returns closures for repeated simulations. |
| `run_adaptive_multistep` | `run_adaptive_multistep(case, cfg)` | Pandapower case label and configuration dataclass. | `(history, diagnostics)` | Executes warm-up plus production adaptive runs, persisting CSV summaries and returning in-memory traces. |
| `parse_args` | `parse_args(argv)` | Iterable of CLI tokens. | `argparse.Namespace`. | Hydrates `Config` from command-line options. |
| `main` | `main(argv=None)` | Optional CLI token tuple. | Exit status `int`. | Script entry point that parses args, runs the solver, and writes artefacts. |

#### `benchmarks/whole_system_multistep_jax.py`

See the dedicated [multistep solver reference](./multistep_solver.md#benchmarkswhole_system_multistep_jaxpy) for a detailed breakdown of every helper in this module.

### Examples

#### `examples/line_current_guard.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_largest_branch_current` | `_largest_branch_current(G, B, voltages)` | Reduced admittance matrices and steady-state voltages. | `(bus_i, bus_j, magnitude)` | Identifies the limiting branch to seed guard thresholds. |
| `main` | `main(duration=0.05, num_points=200, limit_margin=0.9)` | Simulation horizon, grid density, guard margin. | `None` | Configures the simulator, registers an over-current guard, runs the study, and plots guard activations. |

#### `examples/compare_compiler_specialization.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_compile_specialized` | `_compile_specialized(simulator, initial_state, events, *, backend)` | Simulator, initial states, event list, backend selector. | Compiled callable | Builds separate executables per event layout to measure specialisation benefits. |
| `_summarize` | `_summarize(title, metrics)` | Report title and metrics dataclass. | `None` | Pretty-prints timing/throughput metrics for human inspection. |
| `main` | `main()` | None. | `None` | CLI entry that loads the simulator, compiles specialised and generic executables, and prints the comparison table. |

#### `examples/plot_dae_assimulo.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `plot` | `plot()` | None. | `None` | Recreates the Assimulo reference trajectory plots used in the paper. |

#### `examples/run_rpnn_gpu.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_backend_env` | `_backend_env(backend)` | Backend name (`cpu`/`gpu`). | `dict[str, str]` | Builds an isolated environment that forces JAX onto the requested backend. |
| `_probe_gpu_available` | `_probe_gpu_available()` | None. | `bool` | Uses a subprocess to check whether a GPU backend can be initialised. |
| `_gpu_environment` | `_gpu_environment()` | Context manager. | Iterator yielding `None` | Temporarily pins JAX to the GPU, enabling async dispatch. |
| `_disable_cpu_parallelism_hint` | `_disable_cpu_parallelism_hint()` | Context manager. | Iterator yielding `None` | Disables CPU parallel hints to avoid CPU fallback when benchmarking GPU runs. |
| `main` | `main()` | None. | `None` | Loads the simulator, forces GPU or CPU execution in isolated subprocesses, and can compare both backends with `--compare-backends`. |

#### `examples/plot_assimulo_line_fault.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `main` | `main()` | None. | `None` | Generates the line-fault Assimulo comparison plot published alongside the solver. |

#### `examples/dae_assimulo.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `kron_reduce` | `kron_reduce(Y, keep, elim)` | Full admittance matrix and bus index sets. | Reduced matrix | Mirrors the benchmark helper for Assimulo comparisons. |
| `synchronous_initial_state` | `synchronous_initial_state(P, Q, V, theta, params)` | Generator power injections, voltages, angles, parameter dict. | Tuple of initial differential states | Builds a synchronous steady state for the classic DAE benchmark. |
| `build_system` | `build_system()` | None. | Tuple `(params, loads, admittance, initial_state, collocation)` | Constructs the Assimulo-native model components. |
| `combined_rhs` | `combined_rhs(gen_buses, Zinv, D, H, Xqd_diff, nb)` | Generator indices, impedance inverse, damping/inertia arrays, reactance differences, bus count. | Callable `f(t, x, y)` | Produces the swing-equation right-hand side for Assimulo. |
| `powerflow_eq` | `powerflow_eq(gen_buses, Zinv, load_p, load_q, G, B)` | Generator buses, impedance inverse, load powers, admittance matrices. | Callable `g(t, x, y)` | Returns the algebraic power-balance equations. |
| `main` | `main(atol=1e-6, rtol=1e-6)` | Assimulo tolerances. | `None` | Runs the reference Assimulo solver and emits diagnostics comparable to the JAX multistep run. |

#### `examples/compiled_quartet_rpnn.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_format_event_summary` | `_format_event_summary(event_counts)` | Iterable of applied event counts. | Summary string | Human-friendly summary for CLI logs. |
| `run_batched_quartet` | `run_batched_quartet(args)` | Parsed argparse namespace. | Metrics dataclass | Compiles and executes four-scenario batches to demonstrate cross-case reuse. |
| `_build_parser` | `_build_parser()` | None. | `argparse.ArgumentParser` | Declares CLI flags controlling cases, batch sizes, and compilation strategy. |
| `main` | `main()` | None. | `None` | CLI entry that parses arguments, launches batched quartet runs, and prints metrics. |

#### `examples/report_compiled_vs_assimulo.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_summarise` | `_summarise(values)` | Sequence of timing measurements. | String summary | Formats mean/min/max/σ statistics for tabular output. |
| `main` | `main()` | None. | `None` | Executes both compiled RPNN and Assimulo solvers, compares runtimes, and prints a Markdown table. |

#### `examples/assimulo_rpnn_reconstruction.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_parse_args` | `_parse_args()` | None. | `argparse.Namespace` | Declares CLI options for case selection, tolerances, and output paths. |
| `_merge_stats` | `_merge_stats(*stats_seq)` | Sequence of metric dicts. | Combined dictionary | Merges nested metric structures from multiple runs. |
| `_run_assimulo_native_grid` | `_run_assimulo_native_grid(sim, args)` | Simulator, CLI namespace. | Mapping of Assimulo metrics and trajectories | Executes Assimulo on its native adaptive grid. |
| `_build_schedule_from_times` | `_build_schedule_from_times(sim, times)` | Simulator, evaluation timestamps. | Tuple of guard/event schedules | Converts time grids into simulator-friendly schedules. |
| `_angle_diff` | `_angle_diff(a, b)` | Angle arrays. | Wrapped difference array | Prevents discontinuities when comparing angle series. |
| `_mae` | `_mae(a, b)` | Two arrays. | Mean absolute error | Shared scalar metric for trajectories. |
| `_clone_network` | `_clone_network(net)` | Simulator network object. | Deep copy | Ensures the RPNN solver receives an isolated network instance. |
| `_run_simulator_on_times` | `_run_simulator_on_times(sim, times, initial_state)` | Simulator, evaluation grid, initial state. | Trajectory arrays and guard activations | Executes the differentiable simulator on a prescribed grid. |
| `_reshape_voltages` | `_reshape_voltages(data, n_buses)` | Voltage array, bus count. | Array shaped `(time, bus, real/imag)` | Reshapes simulator output for metric computation. |
| `_reshape_states` | `_reshape_states(states, n_gen)` | State array, generator count. | Array shaped `(time, generator, state)` | Splits flattened generator states. |
| `_extract_generator_states` | `_extract_generator_states(states_sim, slots)` | Simulator states, generator slice tuples. | Array of generator state trajectories | Extracts generator-specific states for error analysis. |
| `_compute_metrics` | `_compute_metrics(reference, candidate)` | Reference/candidate trajectory dicts. | Metric dictionary | Computes MAE/RMSE statistics for voltages and states. |
| `main` | `main()` | None. | `None` | Script entry that reconstructs Assimulo trajectories with the compiled RPNN solver and prints/plots comparison metrics. |

#### `examples/compare_assimulo_rpnn.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_get_stat` | `_get_stat(stats, *names)` | Nested metrics dictionary and candidate keys. | Scalar or `None` | Fetches a metric, trying multiple fallback keys. |
| `_merge_stats` | `_merge_stats(*stats_seq)` | Sequence of metric dicts. | Combined dictionary | Merges per-solver statistics. |
| `_build_schedule_from_times` | `_build_schedule_from_times(sim, times)` | Simulator, evaluation times. | `(component_events, network_events, guard_specs)` | Converts Assimulo event times into simulator-compatible schedules. |
| `_final_rpnn_current_mismatch` | `_final_rpnn_current_mismatch(currents_net, currents_cmp)` | Network/component current arrays. | Dict with MAE/RMSE metrics | Compares final currents between Assimulo and RPNN. |
| `_final_assimulo_current_mismatch` | `_final_assimulo_current_mismatch(currents_net, currents_cmp, sim)` | Assimulo currents and simulator. | Dict with MAE/RMSE metrics | Computes mismatches in Assimulo space for reference plotting. |
| `_current_mismatch_stats` | `_current_mismatch_stats(currents_net, currents_cmp)` | Current arrays. | Dict with `mean`, `max`, `rmse` | Shared helper for current mismatch evaluation. |
| `_simulate_with_rpnn` | `_simulate_with_rpnn(sim, schedule, args, initial_state)` | Simulator, event schedule, CLI args, initial state. | Mapping with RPNN trajectories, currents, and timings | Executes the differentiable solver on the chosen case with custom events. |
| `_prepare_case` | `_prepare_case(case, args)` | Case label and CLI namespace. | `(simulator, initial_state, metadata)` | Loads the IEEE system, reduces it, and prepares guard masks/events. |
| `_format_event_label` | `_format_event_label(event)` | Event dictionary. | String label | Formats scenario metadata for tables. |
| `compare_case` | `compare_case(case, args)` | Case label, CLI namespace. | Mapping of Assimulo and RPNN metrics | Coordinates Assimulo vs RPNN simulations, aggregates statistics, and writes plots. |
| `_slugify` | `_slugify(label)` | Scenario label. | Filesystem-safe slug | Normalises labels for output filenames. |
| `_split_assimulo_generator_states` | `_split_assimulo_generator_states(states, n_gen)` | Assimulo state array, generator count. | Array shaped `(time, generator, state)` | Splits flattened Assimulo generator states. |
| `_extract_machine_series` | `_extract_machine_series(states, machine_idx, state_names)` | State array, machine index, labels. | Dict of time series | Extracts per-machine states for plotting. |
| `plot_comparison` | `plot_comparison(results, args)` | Comparison dictionary, CLI namespace. | `None` | Generates multi-panel plots comparing Assimulo and RPNN trajectories. |
| `main` | `main(argv=None)` | Optional argument list. | `None` | CLI entry that parses options, iterates over cases/events, and saves comparison artefacts. |

#### `examples/compare_batch_modes.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_format_table` | `_format_table(headers, rows)` | Column headers and rows. | Markdown-formatted string | Pretty-prints tabular benchmarking results. |
| `_measure_mode` | `_measure_mode(simulator, mode, args)` | Simulator, execution mode string, CLI namespace. | Metrics dictionary | Benchmarks one execution mode (eager, compiled, batched). |
| `_report_case` | `_report_case(case, args)` | Case label and CLI args. | Metrics dictionary | Runs all modes for a case and prints a summary table. |
| `build_parser` | `build_parser()` | None. | `argparse.ArgumentParser` | Defines CLI flags controlling cases, batch sizes, and warm-up counts. |
| `main` | `main()` | None. | `None` | CLI entry that parses arguments and prints comparisons across batch execution strategies. |

#### `examples/compiled_batch_rpnn.py`

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_compile_batched_scan` | `_compile_batched_scan(simulator, initial_state, schedule, args)` | Simulator, initial state, event schedule, CLI args. | Compiled callable plus metadata | Builds a single compiled scan capable of processing batched disturbances. |
| `execute_compiled_batch` | `execute_compiled_batch(executable, batch_inputs)` | Compiled callable, batched inputs. | Mapping of timings and trajectories | Runs the compiled batch executor and records metrics. |
| `prepare_batched_run` | `prepare_batched_run(args)` | CLI namespace. | `(simulator, initial_state, schedule, batch_inputs)` | Loads the case, creates batched event tensors, and prepares inputs for compilation. |
| `main` | `main(args=None)` | Optional CLI namespace. | `None` | End-to-end demonstration of compiling and executing batched RPNN runs. |

### Working with outputs

- CSV reports include header rows that document column meaning. Load them with pandas (`pd.read_csv`) to pivot results across solvers or events.
- Figures are saved in PNG format with descriptive filenames (`multistep_results.png`, `ieee14_simulation.png`, etc.). Set `MPLBACKEND=Agg` if running headless.
- Long-running benchmarks such as the batch report release JAX caches between scenarios. If you chain multiple scripts together, set `PYTHONHASHSEED` and `JAX_ENABLE_X64=1` for reproducibility.

