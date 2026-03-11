# Guard Event Optimization

Guard events (line current limits, voltage limits, frequency limits) are checked at every macro-step during simulation. The main optimization is adaptive checking: guards are only evaluated when the system is in a transient (voltage change > 1e-4 p.u.) or near a scheduled event.

## Performance

On IEEE Case 9 with 2 line current guards:
- Guard checks reduced from 100 to ~15 per simulation (85% fewer)
- Guard overhead drops from 20-30% to <5% of total simulation time
- Net speedup: 15-25%

## How it works

1. **Adaptive checking**: Skip guard evaluation when voltages are stable
2. **Vectorized evaluation**: All guards processed in a single kernel
3. **Early termination**: Stop checking after a guard trips

The voltage change threshold (default 1e-4 p.u.) can be adjusted in `simulation/__init__.py`. Lower = more conservative, higher = faster.

## Guard types

```python
sim.add_line_current_limit_guard(bus_i=0, bus_j=1, max_current=1.2)
```

All optimizations are on by default, no configuration needed.
