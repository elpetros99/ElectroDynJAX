# Component Development Guide

How to add custom power system components to the simulator.

## Minimal example

A component needs two functions: `dynamics()` (ODE right-hand side) and `current_fn()` (bus current injection). The last two state entries are always `[V, theta]`, managed by the framework.

```python
from time_domain_differentiable.components import Component
import jax.numpy as jnp

def battery_storage(params, voltage_fn=None):
    capacity = params.get("capacity_kwh", 100.0)
    max_power = params.get("max_power_kw", 50.0)
    tau = params.get("tau", 0.1)
    droop = params.get("droop_gain", 10.0)

    def dynamics(t, y, voltage_fn):
        soc, power, V_term, theta_term = y
        if voltage_fn is not None:
            V_t, theta_t = voltage_fn(jnp.array([t]), jnp.array([V_term, theta_term]))[0]
        else:
            V_t, theta_t = V_term, theta_term

        d_soc = -power / capacity
        P_cmd = jnp.clip(droop * (V_t - 1.0), -max_power, max_power)
        d_power = (P_cmd - power) / tau
        return jnp.array([d_soc, d_power, 0.0, 0.0])

    def current_fn(y):
        _, power, V, theta = y
        V_complex = V * jnp.exp(1j * theta)
        I = power / (jnp.conj(V_complex) + 1e-8)
        return I.real, I.imag

    return Component(
        dynamics=dynamics, current_fn=current_fn,
        n_states=2, voltage_fn=voltage_fn,
    )
```

## Testing in isolation

```python
from time_domain_differentiable.component_tester import ComponentTester

battery = battery_storage({"capacity_kwh": 200})
tester = ComponentTester(battery)
tester.test_and_plot()
```

## Integrating into a simulation

```python
from time_domain_differentiable.network import Network
from time_domain_differentiable.simulation import Simulator

network = Network(G=G, B=B, components=[[gen1], [battery], [load1]])
sim = Simulator(network=network)
sim.run(initial_state, t_final=5.0, num_points=501)
```

## Tips

- Use `jnp.where` instead of Python `if/else` for differentiability
- Add `1e-8` to denominators to avoid division by zero
- Use `jnp.clip` for bounded state variables (e.g. SOC)
- Set `subcycles` > 1 for components with fast dynamics
- See existing implementations in `time_domain_differentiable/components/` for reference
