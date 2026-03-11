# Tutorials Catalogue

The `tutorials/` directory contains runnable walkthroughs that demonstrate how to assemble, customise, and differentiate through the simulator. Every tutorial is a plain Python script that you can launch with `python tutorials/<name>.py` after installing the project dependencies (`pip install -r requirements.txt`). This guide expands the previous summary with concrete execution commands, configuration knobs, and the expected outputs so you can reproduce each study without digging through the sources first.

## Getting started

1. Create a fresh virtual environment and install requirements:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Enable double precision before importing any tutorial that uses JAX:
   ```python
   import jax
   jax.config.update("jax_enable_x64", True)
   ```
3. Run tutorials from the repository root so relative imports resolve and figures or CSV files are saved in predictable locations.

Most tutorials plot intermediate results with Matplotlib. When running on a headless server set `MPLBACKEND=Agg` (or rely on the default configuration in scripts that already call `matplotlib.use("Agg")`).

## Quick navigation

| Script | Goal | Primary outputs |
| --- | --- | --- |
| `run_power_system_simulation.py` | Build a differentiable simulator, register events, and inspect guard diagnostics. | Metadata dictionary, voltage/guard traces, printed schedule summaries. |
| `case9_monte_carlo.py` | Vectorise thousands of load-step scenarios over the case-9 network. | Histogram figures for peak rotor speeds and steady-state offsets plus console timing stats. |
| `train_state_variable_network.py` | Train an Equinox MLP to forecast generator rotor speeds from history windows. | Interactive Matplotlib comparison plot plus printed loss curve and dataset statistics. |
| `train_component_neural_ode.py` | Fit a neural ODE surrogate for a simple component and wrap it as a simulator `Component`. | Console optimisation logs and a plot comparing ground-truth versus neural trajectories. |
| `learn_case9_dae_with_neural_network.py` | Train a physics-informed network that matches multistep DAE trajectories on case 9. | Loss curves, reconstructed trajectories, and comparison plots saved with Matplotlib. |
| `train_extreme_state_estimator.py` | Learn to predict extremal rotor speeds from initial conditions and disturbances. | Dataset statistics, training loss evolution, comparison plots of predicted versus true extrema. |
| `identify_case9_load_profile.py` | Recover load multipliers from noisy rotor-speed measurements using gradient-based identification. | Console convergence logs, recovered multiplier table, and Matplotlib plots of fits. |
| `search_max_frequency_violation.py` | Differentiate through the simulator to locate worst-case load perturbations for frequency violations. | Console optimisation trace, maximum deviation metrics, and Matplotlib plots of violating scenarios. |
| `gradient_attack_pinn_verification.py` | Evaluate a trajectory PINN against multistep trajectories and generate adversarial attacks. | Saved datasets, adversarial traces, console logs of attack success, and Matplotlib comparison plots. |
| `use_pinn_component_solver.py` | Replace a simulator component solver with a trained PINN and compare against the baseline RK4 integrator. | Console summaries of component layout, training/validation loss, and plots comparing trajectories/residuals. |

## `run_power_system_simulation.py`

- **Run:** `python tutorials/run_power_system_simulation.py`.
- **Key configuration:** `SimulationConfig` (IEEE case, `duration`, `num_points`, random `seed`, `apply_events`, verbosity).
- **Workflow:** reduces the Pandapower network with `_reduce_network`, instantiates a `Simulator`, and calls `configure_demo_events` to showcase load steps, generator pulses, line outages, faults, and guard triggers.
- **Outputs:** prints bus/component metadata, returns a dictionary containing simulator handles, voltage histories, and registered event schedules so notebooks can reuse the data.
- **Extend it:** override `SimulationConfig.case` or edit `configure_demo_events` to schedule new disturbances or guards.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_reduce_network` | `_reduce_network(net)` | Pandapower network object. | Tuple `(G, B, keep)` with reduced admittance matrices and retained bus indices. | Performs Kron reduction by eliminating zero-injection buses. |
| `_reference_voltages` | `_reference_voltages(net, keep)` | Pandapower network and retained-bus indices. | Array of `(magnitude, angle)` pairs. | Extracts steady-state voltages for the reduced network. |
| `build_simulator` | `build_simulator(config)` | `SimulationConfig` dataclass. | Tuple `(Simulator, initial_state, metadata)`. | Creates the differentiable simulator, maps bus indices, and records component metadata. |
| `_largest_branch_current` | `_largest_branch_current(metadata)` | Simulator metadata dictionary with admittance matrices. | Tuple `(bus_i, bus_j, magnitude)`. | Finds the branch with the largest steady-state current magnitude for guard thresholds. |
| `configure_demo_events` | `configure_demo_events(simulator, metadata, config)` | Simulator instance, metadata dictionary, and `SimulationConfig`. | Dictionary describing scheduled component, network, and guard events. | Registers representative component steps, generator pulses, line outages, and guard triggers. |
| `run_simulation` | `run_simulation(config)` | `SimulationConfig` dataclass. | Dictionary with simulator, diagnostics, and guard history. | High-level helper that builds the simulator, configures events, executes the run, and prints summaries. |


## `case9_monte_carlo.py`

- **Run:** `python tutorials/case9_monte_carlo.py`.
- **Key configuration:** `MonteCarloConfig` (trial count, horizon, `num_points`, load-multiplier range, random `seed`).
- **Workflow:** initialises the simulator with `_initialise_case9`, compiles a batched solver through `_compile_solver`, samples random load multipliers, and evaluates them with `jax.vmap`.
- **Outputs:** returns peak deviation arrays, prints batching speed-ups, and plots histograms via `plot_histograms`.
- **Extend it:** customise `_scenario_metrics` to log extra diagnostics or widen the multiplier distribution in `MonteCarloConfig`.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_initialise_case9` | `_initialise_case9(config)` | `MonteCarloConfig` dataclass. | Tuple `(Simulator, Case9Metadata)`. | Loads the case-9 simulator, prepares initial states, and records bus/component metadata. |
| `_apply_scales` | `_apply_scales(metadata, scale_matrix)` | Metadata tuple and array of per-load scaling factors. | Array of scaled load parameters. | Applies sampled multipliers to baseline load injections. |
| `_compile_solver` | `_compile_solver(simulator, config, ini_state)` | Simulator instance, Monte Carlo configuration, and initial state. | Compiled callable. | JIT-compiles the simulator scan once so batched evaluations reuse the executable. |
| `_scenario_metrics` | `_scenario_metrics(outputs, offsets)` | Simulator outputs and final offsets array. | Dictionary with peak/max statistics. | Aggregates per-scenario metrics for reporting. |
| `run_monte_carlo` | `run_monte_carlo(config)` | `MonteCarloConfig` dataclass. | Tuple `(max_dev, final_offsets, metrics)`. | Orchestrates sampling, execution, and metric computation for all scenarios. |
| `plot_histograms` | `plot_histograms(max_dev, final_offsets)` | Peak deviation array and final offset array. | `None`. | Generates Matplotlib histograms for exploratory analysis. |
| `main` | `main()` | None. | `None`. | CLI entry point that instantiates `MonteCarloConfig`, runs the study, and displays plots. |


## `train_state_variable_network.py`

- **Run:** `python tutorials/train_state_variable_network.py`.
- **Key configuration:** `SimulationConfig` (scenario count, horizon, sample count, random `seed`) and model hyperparameters (`hidden_width`, `hidden_layers`, `learning_rate`, `epochs`, `batch_size`).
- **Workflow:** generates random load-step trajectories via `simulate_training_corpus`, packages them with `build_self_supervised_dataset`, creates an Equinox model in `create_model`, trains it using `train_model`, and evaluates forecasts with `autoregressive_forecast`.
- **Outputs:** prints dataset dimensions and training losses, saves/plots predicted versus ground-truth rotor speeds, and exposes helpers to denormalise outputs.
- **Extend it:** modify `_prepare_feature_window` to include voltages or replace the network returned by `create_model`.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(duration, samples, *, seed)` | Simulation window parameters and RNG seed. | Tuple `(Simulator, initial_state, payload)`. | Initialises the case-9 simulator and records generator/load indices. |
| `_schedule_random_load_steps` | `_schedule_random_load_steps(simulator, base_p, base_q, load_indices, rng, *, t_min, t_max, scale_min, scale_max)` | Simulator, steady-state load powers, load indices, RNG, and scheduling bounds. | Event time as `float`. | Registers simultaneous load steps across all load buses. |
| `simulate_training_corpus` | `simulate_training_corpus(config)` | `SimulationConfig` dataclass. | List of `ScenarioRecord` objects. | Generates multiple trajectories with random load disturbances. |
| `_extract_series` | `_extract_series(record, generator_indices)` | Scenario record and generator index tuple. | Tuple `(times, omega_series)`. | Slices generator rotor-speed traces from simulator output. |
| `build_self_supervised_dataset` | `build_self_supervised_dataset(scenarios, config)` | List of `ScenarioRecord` objects and configuration. | `Dataset` dataclass with normalised arrays. | Assembles sliding-window features and targets, storing normalisation statistics. |
| `create_model` | `create_model(dataset, config, *, key)` | Prepared dataset, configuration, and PRNG key. | `FrequencyPredictor` Equinox module. | Builds the MLP used to forecast rotor speeds. |
| `_loss_fn` | `_loss_fn(model, inputs, targets)` | Model instance and batched arrays. | Array of per-example losses. | Computes mean-squared error in the normalised space. |
| `train_step` | `train_step(model, inputs, targets, lr)` | Model, batch tensors, learning rate. | Tuple `(updated_model, loss)`. | Applies one gradient-descent update using Optax-like primitives. |
| `train_model` | `train_model(config, dataset)` | Configuration and dataset dataclass. | Tuple `(FrequencyPredictor, losses)`. | Iterates over epochs, samples mini-batches, and records loss history. |
| `denormalise_omegas` | `denormalise_omegas(values, dataset)` | Normalised prediction array and dataset stats. | Array of rotor-speed trajectories in physical units. | Maps model outputs back to per-unit frequencies. |
| `_prepare_feature_window` | `_prepare_feature_window(series, window, horizon)` | Rotor-speed series, window length, forecast horizon. | Tuple `(features, targets)`. | Constructs overlapping windows used for supervised training. |
| `autoregressive_forecast` | `autoregressive_forecast(model, dataset, scenario, horizon)` | Trained model, dataset dataclass, held-out scenario, forecast horizon. | Array of predicted rotor speeds. | Generates multi-step predictions by feeding model outputs back into the feature window. |
| `plot_results` | `plot_results(times, truth, prediction, losses)` | Time vector, ground-truth trajectories, predictions, loss history. | `None`. | Creates Matplotlib panels comparing trajectories and visualising training loss. |
| `main` | `main()` | None. | `None`. | Entry point that wires together dataset generation, training, and plotting. |


## `train_component_neural_ode.py`

- **Run:** `python tutorials/train_component_neural_ode.py`.
- **Key configuration:** `ODEConfig` (integration horizon, sample density, `time_step`, optimisation steps, learning rate, random `seed`).
- **Workflow:** synthesises training data with `generate_dataset`, constructs a neural ODE via `create_model`, trains it using `train_model`, and exports a `Component` through `build_neural_component`.
- **Outputs:** prints loss every few iterations and plots predicted versus target states using `plot_results`.
- **Extend it:** replace `NeuralODE` with a multi-dimensional model or change the Diffrax solver inside `simulate`.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `make_voltage_profile` | `make_voltage_profile()` | None. | Callable mapping time samples to voltage magnitudes. | Defines the reference voltage profile used in the synthetic system. |
| `ground_truth_rhs` | `ground_truth_rhs(a, b)` | System parameters `a` and `b`. | Callable `(t, y, profile) -> dy/dt`. | Returns the analytic right-hand side used to generate training data. |
| `generate_dataset` | `generate_dataset(config)` | `ODEConfig` dataclass. | Tuple `(times, trajectories)`. | Integrates the ground-truth system to provide supervised training pairs. |
| `create_model` | `create_model(config)` | `ODEConfig` dataclass. | `NeuralODE` module. | Initialises the neural ODE with randomly sampled parameters. |
| `simulate` | `simulate(model, t_eval, y0)` | Trained model, evaluation times, initial state. | Array of simulated states. | Integrates the learned dynamics over the requested grid. |
| `train_model` | `train_model(config)` | `ODEConfig` dataclass. | Tuple `(NeuralODE, times, prediction)`. | Optimises the neural ODE parameters against the synthetic dataset. |
| `build_neural_component` | `build_neural_component(model)` | Trained `NeuralODE` instance. | `Component` object. | Wraps the learned dynamics in the simulator's component interface. |
| `plot_results` | `plot_results(times, target, prediction)` | Time vector, ground-truth states, neural states. | `None`. | Plots target versus predicted trajectories for visual validation. |


## `learn_case9_dae_with_neural_network.py`

- **Run:** `python tutorials/learn_case9_dae_with_neural_network.py`.
- **Key configuration:** `SimulationConfig` for dataset generation plus `TrainingConfig` (batch size, learning rate, number of epochs, physics weights).
- **Workflow:** builds a simulator with `_build_case9`, creates reference data via `_simulate_reference`, defines the neural model in `_build_model`, mixes supervised and physics-informed losses (`_self_supervised_loss`, `_physics_informed_loss`), and optimises parameters with `_optimise`.
- **Outputs:** prints training progress, writes plots comparing neural and simulator trajectories, and returns the fitted model through `fit_trajectory_model`.
- **Extend it:** adapt `_register_load_step` to sample different disturbances or tweak `_dae_residual` to enforce extra constraints.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(config)` | `SimulationConfig` dataclass. | Tuple `(Simulator, Array, Dict[str, Array])`. | Initialises the simulator, captures baseline states, and records generator/load indices. |
| `_register_load_step` | `_register_load_step(simulator, metadata, rng, *, scale_min, scale_max)` | Simulator instance, metadata dictionary, RNG, scaling bounds. | Event dictionary describing the perturbation. | Schedules a random load step for data generation. |
| `_simulate_reference` | `_simulate_reference(simulator, initial_state, metadata, config)` | Simulator, initial state array, metadata, configuration. | Tuple `(times, states)`. | Runs the multistep simulator to produce reference trajectories. |
| `_build_model` | `_build_model(config, metadata, *, key)` | Training configuration, metadata dictionary, PRNG key. | Equinox model. | Constructs the neural network used for trajectory reconstruction. |
| `_model_predictions` | `_model_predictions(model, inputs)` | Neural model and feature batch. | Array of predicted states. | Applies the model to supervised inputs. |
| `_self_supervised_loss` | `_self_supervised_loss(model, batch)` | Neural model and supervised batch tuple. | Array of losses. | Computes reconstruction error on observed states. |
| `_reshape_state` | `_reshape_state(flat, template)` | Flat state vector and template array. | Array shaped like simulator states. | Restores simulator layout before evaluating physics residuals. |
| `_dae_residual` | `_dae_residual(simulator, x, y)` | Simulator instance, differential state, algebraic state. | Tuple `(fx, gy)`. | Evaluates the DAE residual at a candidate state. |
| `_physics_informed_loss` | `_physics_informed_loss(model, batch, simulator, metadata)` | Model, batch tuple, simulator, metadata. | Array of residual magnitudes. | Encodes the DAE residual penalty used in the combined loss. |
| `_optimise` | `_optimise(model, datasets, config)` | Model, data iterators, training configuration. | Tuple `(model, history)`. | Runs the training loop with alternating supervised and physics losses. |
| `fit_trajectory_model` | `fit_trajectory_model(config)` | Training configuration dataclass. | Tuple `(model, history, artefacts)`. | Full pipeline that prepares data, trains the model, and captures diagnostics. |
| `_plot_comparison` | `_plot_comparison(times, truth, prediction, path)` | Time vector, reference trajectories, predictions, output path. | `None`. | Generates plots comparing neural and simulator trajectories. |
| `main` | `main()` | None. | `None`. | CLI entry that invokes `fit_trajectory_model` and saves figures. |


## `train_extreme_state_estimator.py`

- **Run:** `python tutorials/train_extreme_state_estimator.py`.
- **Key configuration:** `SimulationConfig` (scenario count, horizon, sampling density, random `seed`) plus estimator hyperparameters (`hidden_width`, `hidden_layers`, `learning_rate`, `epochs`).
- **Workflow:** prepares the simulator via `_prepare_case9`, samples random load events with `_schedule_random_load_steps`, runs dense simulations using `simulate_scenarios`, builds a dataset via `build_dataset`, trains the model in `train_model`, and evaluates/plots predictions with `compare_with_ground_truth` and `plot_extrema_results`.
- **Outputs:** prints dataset shapes and loss curves, saves comparison plots, and exposes helper functions to denormalise predictions.
- **Extend it:** change `_dense_voltage_traces` to store additional observables or adapt `_describe_components` to new network topologies.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_describe_components` | `_describe_components(network)` | Simulator network object. | Nested list of component metadata dictionaries. | Summarises the component layout per bus for documentation and plotting. |
| `_prepare_case9` | `_prepare_case9(config)` | `SimulationConfig` dataclass. | Tuple `(Simulator, Array, Dict[str, Array])`. | Initialises the simulator and metadata needed for scenario generation. |
| `_schedule_random_load_steps` | `_schedule_random_load_steps(simulator, metadata, rng, config)` | Simulator, metadata dictionary, RNG, configuration. | List of scheduled event dictionaries. | Registers random load disturbances across multiple scenarios. |
| `_dense_voltage_traces` | `_dense_voltage_traces(simulator, metadata, config)` | Simulator, metadata dictionary, configuration. | Callable returning dense voltage trajectories. | Interpolates simulator outputs onto a dense grid for post-processing. |
| `_interpolate_component_states` | `_interpolate_component_states(simulator, metadata, history)` | Simulator, metadata dictionary, raw state history. | Array of interpolated component states. | Aligns simulator states with the dense evaluation grid. |
| `simulate_scenarios` | `simulate_scenarios(config)` | `SimulationConfig` dataclass. | List of scenario outputs. | Runs the simulator for each random disturbance and records extrema. |
| `build_dataset` | `build_dataset(scenarios, config)` | List of scenario traces and configuration. | `ExtremaDataset` dataclass. | Converts raw trajectories into supervised extrema targets. |
| `create_model` | `create_model(dataset, config, *, key)` | Prepared dataset, training configuration, PRNG key. | `ExtremaPredictor` module. | Initialises the neural network used to forecast extrema. |
| `_loss_fn` | `_loss_fn(model, inputs, targets)` | Model, input array, target array. | Array of per-example errors. | Computes mean-squared error on normalised extrema. |
| `train_step` | `train_step(model, inputs, targets, lr)` | Model, batch tensors, learning rate. | Tuple `(updated_model, loss)`. | Applies one optimisation step for the extrema predictor. |
| `train_model` | `train_model(config, dataset)` | Training configuration and dataset dataclass. | Tuple `(ExtremaPredictor, losses)`. | Runs full-batch training and records loss history. |
| `denormalise_targets` | `denormalise_targets(dataset, predictions)` | Dataset stats and predicted extrema. | NumPy array of extremal speeds. | Restores physical units from normalised predictions. |
| `compare_with_ground_truth` | `compare_with_ground_truth(predictions, targets, dataset)` | Predicted extrema, ground-truth extrema, dataset stats. | Dictionary with comparison metrics. | Computes MAE/RMSE between predictions and references. |
| `plot_extrema_results` | `plot_extrema_results(times, targets, predictions)` | Time vector, ground-truth extrema, predicted extrema. | `None`. | Produces scatter plots and overlays for qualitative evaluation. |
| `main` | `main()` | None. | `None`. | CLI entry that constructs the dataset, trains the estimator, and renders plots. |


## `identify_case9_load_profile.py`

- **Run:** `python tutorials/identify_case9_load_profile.py`.
- **Key configuration:** `IdentificationConfig` (measurement horizon, sampling density, regularisation strength, random `seed`).
- **Workflow:** prepares the simulator with `_build_case9`, constructs event schedules via `_prepare_event_schedule`, parameterises load multipliers with `_build_scale_ids`, compiles a differentiable runner in `_compile_runner`, and performs identification through `identify_load_multipliers`.
- **Outputs:** prints optimisation progress, returns identified multipliers, and visualises measurement fits using `_plot_results`.
- **Extend it:** adjust `_generate_measurements` to inject different noise models or expand `_scale_matrix` for richer parameterisations.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(config)` | `IdentificationConfig` dataclass. | Tuple `(Simulator, Array, Dict[str, Array])`. | Initialises the simulator and metadata used during identification. |
| `_prepare_event_schedule` | `_prepare_event_schedule(config, metadata)` | Identification configuration and metadata dictionary. | Tuple of component/network event schedules. | Constructs deterministic disturbances for identification runs. |
| `_build_scale_ids` | `_build_scale_ids(metadata)` | Metadata dictionary with load indices. | Array of scale identifiers. | Maps optimisation variables to per-load multipliers. |
| `_compile_runner` | `_compile_runner(simulator, metadata, config)` | Simulator, metadata, configuration. | Callable `run(multiplier_vector) -> trajectories`. | JIT-compiles the simulator for efficient repeated evaluations. |
| `_scale_matrix` | `_scale_matrix(scale_ids, multipliers)` | Scale-id array and optimisation vector. | Array of per-load scaling factors. | Expands compact multipliers into per-load scalars. |
| `_deltas_from_multipliers` | `_deltas_from_multipliers(template, scale_matrix)` | Template load profile and multiplier matrix. | Array of load deltas. | Translates multipliers into component perturbations. |
| `_simulate_with_multipliers` | `_simulate_with_multipliers(ctx, multipliers)` | `Case9Context` dataclass and multiplier vector. | Tuple of simulator trajectories and metadata. | Runs the simulator with candidate multipliers to generate predicted measurements. |
| `_omega_trajectories` | `_omega_trajectories(ctx, outputs)` | Context dataclass and simulator outputs. | Tuple `(times, omega_series)`. | Extracts rotor-speed signals for comparison with measurements. |
| `_generate_measurements` | `_generate_measurements(ctx, multipliers, *, noise_scale)` | Context dataclass, ground-truth multipliers, noise level. | Tuple `(times, noisy_trace)`. | Synthesises noisy measurement data for the identification task. |
| `_loss` | `_loss(ctx, target_traces, multipliers)` | Context dataclass, target traces, current multipliers. | Scalar loss. | Evaluates the identification objective combining fit error and regularisation. |
| `identify_load_multipliers` | `identify_load_multipliers(config)` | Identification configuration. | Tuple `(multipliers, history)`. | Runs gradient-based optimisation to recover load multipliers. |
| `_plot_results` | `_plot_results(times, targets, predictions, multipliers)` | Time vector, target traces, predicted traces, identified multipliers. | `None`. | Plots measurement fits and prints recovered multipliers. |
| `main` | `main()` | None. | `None`. | CLI entry that generates synthetic data, runs identification, and renders plots. |


## `search_max_frequency_violation.py`

- **Run:** `python tutorials/search_max_frequency_violation.py`.
- **Key configuration:** `OptimisationConfig` (horizon, sampling density, load multiplier bounds, gradient-ascent steps, learning rate, random `seed`).
- **Workflow:** builds the simulator context with `_build_case9` and `make_context`, parameterises load multipliers via `_build_scale_ids`, compiles a differentiable runner using `_compile_runner`, and optimises the worst-case deviation in `optimise_load_steps`.
- **Outputs:** prints gradient-ascent iterations, returns optimised multipliers, and plots trajectories with `plot_results`.
- **Extend it:** adjust `_max_frequency_deviation` to target different metrics or expand `_scale_matrix` for bus-specific patterns.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(config)` | `OptimisationConfig` dataclass. | Tuple `(Simulator, Array, Dict[str, Array])`. | Initialises the simulator and metadata for optimisation. |
| `_prepare_event_schedule` | `_prepare_event_schedule(config, metadata)` | Configuration and metadata dictionary. | Tuple of event schedules. | Defines deterministic disturbances for optimisation. |
| `_build_scale_ids` | `_build_scale_ids(metadata)` | Metadata dictionary with load indices. | Array of scale identifiers. | Maps optimisation variables to per-load multipliers. |
| `_compile_runner` | `_compile_runner(simulator, metadata, config)` | Simulator, metadata, configuration. | Callable producing trajectories for candidate multipliers. | JIT-compiles the simulator for gradient-based optimisation. |
| `make_context` | `make_context(config)` | `OptimisationConfig` dataclass. | `Case9Context` dataclass. | Packages simulator handles, metadata, and compiled runner for optimisation. |
| `_scale_matrix` | `_scale_matrix(context, scales)` | Context dataclass and optimisation vector. | Array of per-load scalings. | Converts optimisation parameters into per-load multipliers. |
| `_max_frequency_deviation` | `_max_frequency_deviation(context, scales)` | Context dataclass and multiplier vector. | Scalar objective. | Computes the maximum rotor-speed deviation achieved by a scenario. |
| `optimise_load_steps` | `optimise_load_steps(context)` | `Case9Context` dataclass. | Tuple `(best_scales, history)`. | Runs projected gradient ascent on the worst-case objective. |
| `plot_results` | `plot_results(times, omegas, history)` | Time grid, rotor-speed trajectories, optimisation history. | `None`. | Visualises violating trajectories and convergence traces. |
| `main` | `main()` | None. | `None`. | CLI entry that builds the context, runs optimisation, and plots results. |


## `gradient_attack_pinn_verification.py`

- **Run:** `python tutorials/gradient_attack_pinn_verification.py`.
- **Key configuration:** `SimulationConfig` for data generation plus `TrainingConfig` (network width/depth, learning rate, epochs, adversarial step count).
- **Workflow:** builds a simulator context with `_build_case9` and `make_context`, prepares differentiable schedules via `_prepare_event_schedule`, constructs training datasets in `build_training_dataset`, trains a trajectory PINN using `train_model`, and runs adversarial optimisation through `run_gradient_attack` while comparing against simulator targets.
- **Outputs:** stores datasets for reuse, prints training/attack losses, and plots predictions versus simulator traces using `plot_results`.
- **Extend it:** modify `_make_feature_matrix` to include additional signals or tweak `discrepancy_objective` for custom robustness metrics.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(config)` | `SimulationConfig` dataclass. | Tuple `(Simulator, Array, dict)`. | Initialises the simulator and metadata for the PINN study. |
| `_prepare_event_schedule` | `_prepare_event_schedule(config, metadata)` | Configuration and metadata dictionary. | Tuple of event schedules. | Sets up deterministic disturbances for training and evaluation. |
| `_build_scale_ids` | `_build_scale_ids(schedule, load_indices)` | Event schedule tuple and load index array. | Array of scale identifiers. | Parameterises load multipliers for adversarial optimisation. |
| `_compile_runner` | `_compile_runner(simulator, metadata, config)` | Simulator, metadata, configuration. | Callable producing simulator outputs for given multipliers. | JIT-compiles the simulator for repeated use during training and attacks. |
| `make_context` | `make_context(config)` | `SimulationConfig` dataclass. | `Case9Context` dataclass. | Collects simulator, compiled runner, and metadata needed for downstream routines. |
| `_scale_matrix` | `_scale_matrix(context, scales)` | Context dataclass and optimisation vector. | Array of load scalings. | Transforms optimisation parameters into per-load multipliers. |
| `run_simulation` | `run_simulation(context, scales)` | Context dataclass and multiplier vector. | Tuple `(times, states)`. | Executes the simulator under given multipliers. |
| `_make_feature_matrix` | `_make_feature_matrix(context, offsets, scales)` | Context dataclass, offset array, multiplier array. | Feature matrix for training. | Assembles features combining simulator offsets and scaling parameters. |
| `build_training_dataset` | `build_training_dataset(context, config)` | Context dataclass and training configuration. | `TrainingDataset` dataclass. | Generates supervised data for the trajectory PINN. |
| `create_model` | `create_model(dataset, config, *, key)` | Dataset, training configuration, PRNG key. | `TrajectoryPINN` module. | Initialises the PINN used for trajectory prediction. |
| `_loss_fn` | `_loss_fn(model, inputs, targets)` | Model, feature matrix, target trajectories. | Array of losses. | Evaluates mean-squared error on normalised data. |
| `train_step` | `train_step(model, inputs, targets, lr)` | Model, batch tensors, learning rate. | Tuple `(updated_model, loss)`. | Performs one gradient-descent step for the PINN. |
| `train_model` | `train_model(dataset, config)` | Training dataset and configuration. | Tuple `(TrajectoryPINN, losses)`. | Runs the training loop and records loss history. |
| `denormalise_targets` | `denormalise_targets(dataset, values)` | Dataset stats and predicted trajectories. | Array of trajectories in physical units. | Transforms predictions back to physical scales. |
| `normalise_features` | `normalise_features(dataset, features)` | Dataset stats and raw features. | Normalised feature matrix. | Applies stored feature mean/variance to new inputs. |
| `predict_pinn` | `predict_pinn(model, dataset, features)` | Trained model, dataset, feature matrix. | Array of predicted trajectories. | Runs the PINN forward pass on arbitrary features. |
| `simulator_targets` | `simulator_targets(context, scales)` | Context dataclass and multiplier vector. | Array of simulator trajectories. | Generates reference trajectories for attack evaluation. |
| `discrepancy_objective` | `discrepancy_objective(pinn_outputs, simulator_outputs)` | PINN predictions and simulator references. | Scalar objective. | Measures discrepancy used during adversarial optimisation. |
| `run_gradient_attack` | `run_gradient_attack(context, model, dataset, config)` | Context dataclass, trained model, dataset, training configuration. | Tuple `(adversarial_scales, history)`. | Performs projected gradient ascent to maximise the discrepancy objective. |
| `_reshape_states` | `_reshape_states(context, flat_values)` | Context dataclass and flat trajectory array. | Array shaped like simulator states. | Restores component-wise layout for plotting. |
| `plot_results` | `plot_results(times, simulator_series, pinn_series, history)` | Time vector, simulator trajectories, PINN trajectories, optimisation history. | `None`. | Plots attack results and loss evolution. |
| `main` | `main()` | None. | `None`. | CLI entry that builds datasets, trains the PINN, runs attacks, and saves artefacts. |


## `use_pinn_component_solver.py`

- **Run:** `python tutorials/use_pinn_component_solver.py`.
- **Key configuration:** `SimulationConfig` (horizon, sample count, random `seed`) plus `TrainingConfig` for the component PINN (hidden width/depth, epochs, learning rate).
- **Workflow:** builds the simulator via `_build_case9`, inspects the component layout with `_describe_component_layout`, samples training trajectories using `_collect_generator_trajectories`, trains the PINN with `_train_pinn`, converts it into a simulator component via `_make_neural_component`, and compares runs in `_compare_runs`.
- **Outputs:** prints training progress, residual comparisons, and generates plots summarising component errors.
- **Extend it:** adapt `_random_load_step` to target different components or alter `_prepare_dataset` to add auxiliary features.

#### Function reference

| Function | Signature | Inputs | Returns | Purpose |
| --- | --- | --- | --- | --- |
| `_build_case9` | `_build_case9(config)` | `SimulationConfig` dataclass. | Tuple `(Simulator, Array, Dict[str, Array])`. | Initialises the simulator and metadata for the PINN replacement study. |
| `_describe_component_layout` | `_describe_component_layout(simulator)` | Simulator instance. | `None`. | Prints the component hierarchy per bus for orientation. |
| `_locate_generator` | `_locate_generator(simulator, generator_indices)` | Simulator and generator index sequence. | Tuple `(bus_idx, comp_idx)`. | Locates the component corresponding to a particular generator. |
| `_random_load_step` | `_random_load_step(simulator, metadata, rng, config)` | Simulator, metadata dictionary, RNG, configuration. | Dictionary describing the scheduled step. | Registers a random load disturbance for data generation. |
| `_collect_generator_trajectories` | `_collect_generator_trajectories(simulator, metadata, config)` | Simulator, metadata dictionary, configuration. | `TrajectoryBatch` dataclass. | Runs the simulator to collect training trajectories for the targeted component. |
| `_initialise_model` | `_initialise_model(batch, train_cfg)` | Trajectory batch and training configuration. | `GeneratorPINN` module. | Initialises the component PINN with appropriate input/output dimensions. |
| `_prepare_dataset` | `_prepare_dataset(batch)` | `TrajectoryBatch` dataclass. | Tuple of feature and target arrays. | Constructs supervised training data for the component PINN. |
| `_train_pinn` | `_train_pinn(model, dataset, train_cfg)` | Model, dataset tuple, training configuration. | Tuple `(trained_model, losses)`. | Optimises the component PINN against collected trajectories. |
| `_make_neural_component` | `_make_neural_component(model, metadata)` | Trained PINN and metadata dictionary. | `Component` replacement. | Wraps the trained PINN into the simulator's component API. |
| `_compare_runs` | `_compare_runs(simulator, baseline_component, neural_component, config)` | Simulator, baseline component, neural component, configuration. | Dictionary with trajectory/residual comparisons. | Runs both component solvers and compares outputs/residuals. |
| `main` | `main()` | None. | `None`. | Entry point that orchestrates dataset collection, training, component replacement, and reporting. |

