# Novel Tutorials

Tutorials applying recent ML techniques to power system simulation.

## Available

| Tutorial | Technique |
|---|---|
| `diffusion_scenario_generation.py` | DDPM-based scenario generation for contingency studies |
| `kan_component_model.py` | Kolmogorov-Arnold Networks as component surrogates |
| `symplectic_neural_network.py` | Energy-preserving learned dynamics |
| `mamba_sequence_model.py` | State space models for PMU sequence data |
| `moe_multi_fidelity_solver.py` | Mixture-of-experts routing between fast surrogate and full solver |
| `llm_worst_case_scenario_search.py` | LLM-guided scenario discovery |
| `rag_solver_warmstart.py` | Retrieval-augmented warm-start for Newton solver |
| `cot_simulation_debugging.py` | Chain-of-thought debugging of unstable simulations |

## Running

```bash
python tutorials/novel/<name>.py
```

Each script is self-contained. Some (LLM-based ones) fall back to heuristics when no API key is set.

## Dependencies

Core: `equinox`, `jax`, `diffrax` (already installed with the main package).
