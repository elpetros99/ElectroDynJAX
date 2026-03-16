# Contributing to ElectroDynJax

Thank you for your interest in contributing! This document outlines the process for contributing to ElectroDynJax.

---

## Getting started

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:
   ```bash
   git clone https://github.com/<your-username>/time_domain_differentiable.git
   cd time_domain_differentiable
   ```
3. **Install** in development mode with all optional dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
4. **Create a branch** for your change:
   ```bash
   git checkout -b feature/my-new-component
   ```

---

## Development guidelines

### Code style

- Follow **PEP 8** for Python code
- Use **type hints** for all public API functions
- Keep functions focused — prefer small, composable units
- JAX-native patterns preferred: avoid Python-level loops over arrays; use `jax.vmap`, `jax.lax.scan`, `jax.lax.cond`

### JAX compatibility requirements

All contributed code must be:

- **JIT-compilable** — no Python-level control flow over traced values
- **Differentiable** — avoid operations that break the JAX autodiff tape (e.g., in-place mutation, Python conditionals on traced booleans)
- **`jax_enable_x64`-compatible** — all floating-point literals should use `jnp.float64` or be promoted correctly

### Adding a new component model

A component only needs two methods:

```python
class MyComponent:
    def dynamics(self, t, y, voltage_fn):
        """Return dy/dt given current state y and a callable voltage_fn(bus_idx)."""
        ...

    def current_fn(self, y):
        """Return (I_real, I_imag) current injection into the network."""
        ...
```

Place the file in `time_domain_differentiable/components/` and add an import to `components/__init__.py`.

### Adding a new benchmark

Benchmark scripts live in `benchmarks/`. Each script should:

1. Run self-contained (no manual pre-processing)
2. Save figures to `benchmarks/figures/` using the next available `figNN_` prefix
3. Print a summary table to stdout

---

## Testing

Run the full test suite before opening a pull request:

```bash
python -m pytest tests/ -x --timeout=180
```

For faster iteration on a single module:

```bash
python -m pytest tests/test_<module>.py -x -v
```

---

## Pull request checklist

- [ ] Tests pass (`pytest tests/ -x`)
- [ ] New functionality has at least one test
- [ ] Docstrings updated for modified public functions
- [ ] `CHANGELOG.md` entry added (if applicable)
- [ ] Figures regenerated if benchmark scripts were modified

---

## Areas where contributions are especially welcome

| Area | Description |
|---|---|
| **Test cases** | IEEE 57-bus, 300-bus PandaPower models |
| **Components** | DFIG wind turbine, STATCOM, VSC-HVDC link |
| **Integrators** | Adaptive step-size control within `jax.lax.scan` |
| **GPU benchmarks** | Systematic throughput comparisons on A100/H100 |
| **Documentation** | Tutorials, worked examples, theory notes |
| **Validation** | Comparison against PSCAD, PSS/E, or PSSE reference results |

---

## Reporting bugs

Please open an issue with:

1. A **minimal reproducible example**
2. The **full traceback**
3. Your JAX version (`python -c "import jax; print(jax.__version__)"`)
4. Whether you are running on CPU or GPU

---

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
