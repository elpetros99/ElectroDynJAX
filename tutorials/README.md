# Tutorials

Runnable tutorials for the differentiable power-system simulator. Each script
lives in the `tutorials/` folder and can be executed with
`python tutorials/<name>.py`.

## Getting Started

If you are new, start with `run_power_system_simulation.py` before jumping
into the learning or optimisation guides.

## Tutorial Index

| Tutorial | Focus | Techniques |
| --- | --- | --- |
| `run_power_system_simulation.py` | Build, perturb, and observe a simulation | Event scheduling, guard triggers |
| `simple_plotting_tutorial.py` | Quick-start plotting of results | Matplotlib integration |
| `run_case9_multistep_transient_generators.py` | Multi-step transient analysis | Multirate stepping |

### Differentiable Optimisation

| Tutorial | Focus | Techniques |
| --- | --- | --- |
| `search_max_frequency_violation.py` | Find worst-case loads via gradients | Gradient ascent through the solver |
| `identify_case9_load_profile.py` | Recover unknown load from noisy data | Differentiable parameter estimation |
| `end_to_end_backprop_through_solver.py` | Backpropagate through entire simulation | End-to-end AD pipeline |
| `case9_monte_carlo.py` | Statistical analysis over 1000 scenarios | Vectorised `jax.vmap` execution |

### Neural Surrogates and Machine Learning

| Tutorial | Focus | Techniques |
| --- | --- | --- |
| `train_state_variable_network.py` | Forecast generator frequencies | Self-supervised sliding windows |
| `train_component_neural_ode.py` | Replace a component with a neural ODE | Component-level diffrax training |
| `train_extreme_state_estimator.py` | Predict continuous-time extrema | Dense solver sampling, regression |
| `learn_case9_dae_with_neural_network.py` | Reconstruct full DAE trajectory | Residual trajectory nets, PINN losses |
| `universal_differential_equations.py` | Learn missing physics from the RHS | Universal Differential Equations |
| `ude_assimulo_validation.py` | Validate UDE against Assimulo | Cross-solver accuracy check |
| `nn_dcopf_rpnn_dispatch_learning.py` | Learn DC-OPF dispatch policies | Neural network + RPNN integration |

### Physics-Informed Neural Networks

| Tutorial | Focus | Techniques |
| --- | --- | --- |
| `gradient_attack_pinn_verification.py` | Adversarially stress-test a PINN | Gradient-based discrepancy search |
| `use_pinn_component_solver.py` | Swap RK4 for a PINN solver | Macro-step PINN training |

### Custom Components and Advanced

| Tutorial | Focus | Techniques |
| --- | --- | --- |
| `adding_custom_components.py` | Create new component types | Component API, testing |
| `custom_component_integration_example.py` | Integrate custom components end-to-end | Full integration workflow |
| `aot_compilation_tutorial.py` | Ahead-of-time JAX compilation | AOT compilation, caching |
| `compare_rpnn_vs_traditional_solvers.py` | RPNN vs traditional solver comparison | Accuracy and speed benchmarking |
| `extreme_challenge_large_network.py` | Scale to large networks (100+ buses) | Scalability strategies |

### Novel Research (`novel/`)

- **`diffusion_scenario_generation.py`** -- Diffusion models for realistic failure scenario generation

---

All tutorials run on CPU-only machines. They include extensive comments and
printing so newcomers can follow along without cross-referencing other modules.
