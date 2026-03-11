# API Reference

## Simulator

```python
from time_domain_differentiable.simulation import Simulator

sim = Simulator(
    network,                          # Network object (required)
    voltage_residual_solver="newton", # "newton", "chord", "broyden", "schur"
    voltage_residual_tol=1e-12,
    voltage_residual_max_iter=50,
    multirate_iterations=5,
    multirate_tol=1e-6,
    force_second_pass=True,
    max_residual_norm=1e6,
    max_state_value=1e10,
    voltage_clamp_min=0.0,
    voltage_clamp_max=2.0,
    verbose=False,
)
```

### Simulator.run()

```python
final_state = sim.run(ini_cond, t_final=5.0, num_points=501, export_results=True)
```

- `ini_cond`: shape `(n_buses, max_components_per_bus, max_states)`
- `t_final`: end time in seconds
- `num_points`: number of output time points (dt = t_final / (num_points - 1))
- `export_results`: if True, trajectory stored in `sim.history`

### Events

```python
sim.add_step_event(bus_idx, comp_idx, indices, deltas, T_event)
sim.add_line_outage(bus_i, bus_j, T_event)
sim.add_bus_short_circuit(bus, g_fault, b_fault, T_event)
sim.add_line_current_limit_guard(bus_i, bus_j, max_current)
```

### Accessing results

```python
import numpy as np
times = np.array(sim.history[-1][0])
states = np.array(sim.history[-1][1])
voltages = states[:, :, 0, -2]   # V magnitudes over time
```

---

## Network

```python
from time_domain_differentiable.network import Network

network = Network(
    G=G_matrix,           # conductance matrix (n_buses x n_buses)
    B=B_matrix,           # susceptance matrix
    components=[[gen1], [load1]],  # nested list: components[bus][slot]
)
```

---

## Components

All components provide `dynamics(t, y, voltage_fn)` and `current_fn(y)`. The last two entries in every state vector are `[V, theta]`.

### Synchronous generators

```python
from time_domain_differentiable.components import (
    synchronous_generator,                 # classic (5 states)
    synchronous_generator_transient,       # transient with AVR/PSS (7 states)
    synchronous_initial_state,
    synchronous_initial_state_transient,
)

params = {"H": 6.0, "D": 1.0, "X_d": 1.0, "X_q": 0.6,
          "X_d_dash": 0.2, "X_q_dash": 0.3,
          "T_d0_dash": 5.0, "T_q0_dash": 0.5,
          "Rs": 0.0, "f_base": 60.0, "K_A": 100.0, "T_A": 0.1, "K_pss": 5.0}

init_state, params = synchronous_initial_state_transient(P=0.8, Q=0.2, V=1.0, theta=0.0, params=params)
gen = synchronous_generator_transient(params)
```

Transient model states: delta, omega, E_d, E_q, E_fd, x_pss, P_m, V, theta.

### Inverters

```python
from time_domain_differentiable.components import (
    inverter_gfl_averaged,               # 6 states
    inverter_gfl_averaged_initial_state,
    inverter_gfl_lcl,                    # LCL filter, 10 states
    inverter_gfl_lcl_steady_state,
)
```

### Dynamic loads

```python
from time_domain_differentiable.components import (
    induction_motor, induction_motor_steady_state,
    exponential_recovery_load, exponential_recovery_load_steady_state,
)
```

### Static

```python
from time_domain_differentiable.components import (
    load_component, shunt_component, constant_component, idle_component,
)
```

---

## Timestep selection

```python
from time_domain_differentiable.utils import recommend_timestep_for_case

rec = recommend_timestep_for_case(
    has_synchronous=True, synchronous_model="transient",
    has_inverters=True, has_faults=True,
    fault_clearing_time=0.15, duration=5.0,
)
num_points = int(5.0 / rec.dt_optimal) + 1
```

Rough guidelines: classic generators 10-50ms, transient generators 5-25ms, EMT inverters 0.1-1ms.
