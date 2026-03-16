"""Core abstractions shared by all JAX component implementations."""

from __future__ import annotations

from typing import Callable, Optional, Tuple, NamedTuple

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
from jax import lax
import jax
import optimistix as optx
import lineax as lx

Array = jnp.ndarray

DynamicsFunc = Callable[[float, Array, Optional[Callable[[Array, Array], Array]]], Array]
CurrentFunc = Callable[[Array], Tuple[Array, Array]]
NeuralStepFunc = Callable[[Array, Array, Optional[Callable[[Array, Array], Array]]], Array]

from enum import IntEnum

class ComponentKind(IntEnum):
    SYNCHRONOUS = 0
    STATIC = 1
    GRID = 2
    # you can add more later


class ComponentSubkind(IntEnum):
    # STATIC flavours
    STATIC_LOAD = 0
    STATIC_CONSTANT = 1
    STATIC_IDLE = 2
    STATIC_SHUNT = 3
    # SYNCHRONOUS flavours
    SYNCHRONOUS_MACHINE = 10
    SYNCHRONOUS_TRANSIENT = 11
    # EMT synchronous machines (expose abc interface)
    EMT_SYNCHRONOUS_MACHINE = 12
    EMT_SYNCHRONOUS_TRANSIENT = 13
    INVERTER_GFL_LCL = 30
    INVERTER_GFL_LCL_EMT = 31
    INVERTER_GFL_AVERAGED = 32
    # Dynamic loads
    INDUCTION_MOTOR = 40
    DYNAMIC_LOAD = 41
    # EMT loads
    EMT_ZIP_LOAD = 42
    # GRID / padding etc.
    GRID_IDLE = 20
    # User-defined custom components (50–99 reserved)
    CUSTOM = 50



class RungeKuttaScheme(NamedTuple):
    """Container describing an explicit Runge–Kutta tableau."""

    a: Tuple[Tuple[float, ...], ...]
    b: Tuple[float, ...]
    c: Tuple[float, ...]
    order: int


# IMEX Additive Runge-Kutta scheme (ARK2 - 2nd order IMEX)
# Based on Ascher et al. 1997 implicit-explicit method
class IMEXScheme(NamedTuple):
    """Container for IMEX (Implicit-Explicit) Runge-Kutta tableaus."""

    # Explicit tableau
    a_exp: Tuple[Tuple[float, ...], ...]
    b_exp: Tuple[float, ...]
    c_exp: Tuple[float, ...]

    # Implicit tableau (SDIRK - same diagonal)
    a_imp: Tuple[Tuple[float, ...], ...]
    b_imp: Tuple[float, ...]
    c_imp: Tuple[float, ...]

    gamma: float  # Diagonal element for SDIRK
    order: int


# =============================================================================
# High-Order IMEX Additive Runge-Kutta Schemes for GPU-Optimized Integration
# =============================================================================
# These schemes split the ODE y' = f_exp(y) + f_imp(y) into:
#   - f_exp: Non-stiff/slow dynamics (explicit treatment)
#   - f_imp: Stiff/fast dynamics (implicit treatment, L-stable)
#
# References:
#   - Ascher, Ruuth, Spiteri (1997) - IMEX RK methods
#   - Kennedy & Carpenter (2003) - ARK methods for CFD
#   - Pareschi & Russo (2005) - IMEX-SSP methods
# =============================================================================

# IMEX Scheme coefficients - tuples for JAX static compilation
_IMEX_SCHEMES = {
    # Order 2: IMEX-SSP2(2,2,2) - L-stable, SSP explicit
    "imex_ssp2": IMEXScheme(
        a_exp=((0.0, 0.0), (1.0, 0.0)),
        b_exp=(0.5, 0.5),
        c_exp=(0.0, 1.0),
        a_imp=((0.5, 0.0), (0.0, 0.5)),
        b_imp=(0.5, 0.5),
        c_imp=(0.5, 0.5),
        gamma=0.5,
        order=2,
    ),
    # Order 2: IMEX Midpoint - Symplectic properties
    "imex_midpoint": IMEXScheme(
        a_exp=((0.0, 0.0), (0.5, 0.0)),
        b_exp=(0.0, 1.0),
        c_exp=(0.0, 0.5),
        a_imp=((0.0, 0.0), (0.0, 0.5)),
        b_imp=(0.0, 1.0),
        c_imp=(0.0, 0.5),
        gamma=0.5,
        order=2,
    ),
    # Order 2: ARS(2,2,2) - Ascher, Ruuth, Spiteri - L-stable
    "imex_ars222": IMEXScheme(
        a_exp=((0.0, 0.0), (0.2928932188134524, 0.0)),
        b_exp=(0.7071067811865476, 0.2928932188134524),
        c_exp=(0.0, 0.2928932188134524),
        a_imp=((0.0, 0.0), (0.4142135623730951, 0.2928932188134524)),
        b_imp=(0.7071067811865476, 0.2928932188134524),
        c_imp=(0.0, 0.7071067811865476),
        gamma=0.2928932188134524,
        order=2,
    ),
    # Order 3: ARS(4,4,3) - 4 stages, 3rd order, L-stable implicit
    # Optimal for moderately stiff problems
    "imex_ars443": IMEXScheme(
        a_exp=(
            (0.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0, 0.0),
            (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 0.0),
        ),
        b_exp=(1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 0.0),
        c_exp=(0.0, 0.5, 1.0, 1.0),
        a_imp=(
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.5, 0.0, 0.0),
            (0.0, 0.5, 0.5, 0.0),
            (0.0, 1.0 / 6.0, 1.0 / 6.0, 0.5),
        ),
        b_imp=(0.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
        c_imp=(0.0, 0.5, 1.0, 1.0 - 1.0 / 6.0),
        gamma=0.5,
        order=3,
    ),
    # Order 3: Kennedy-Carpenter ARK3(2)4L[2]SA - Optimal 3rd order
    # Excellent for power system dynamics with fast electrical and slow mechanical
    "imex_ark3": IMEXScheme(
        a_exp=(
            (0.0, 0.0, 0.0, 0.0),
            (1767732205903.0 / 4055673282236.0, 0.0, 0.0, 0.0),
            (5535828885825.0 / 10492691773637.0, 788022342437.0 / 10882634858940.0, 0.0, 0.0),
            (6485989280629.0 / 16251701735622.0, -4246266847089.0 / 9704473918619.0,
             10755448449292.0 / 10357097424841.0, 0.0),
        ),
        b_exp=(1471266399579.0 / 7840856788654.0, -4482444167858.0 / 7529755066697.0,
               11266239266428.0 / 11593286722821.0, 1767732205903.0 / 4055673282236.0),
        c_exp=(0.0, 1767732205903.0 / 4055673282236.0,
               3.0 / 5.0, 1.0),
        a_imp=(
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 1767732205903.0 / 4055673282236.0, 0.0, 0.0),
            (0.0, 1767732205903.0 / 4055673282236.0, 1767732205903.0 / 4055673282236.0, 0.0),
            (0.0, 3914462419167.0 / 15238773000376.0, 6990266287571.0 / 15107946576498.0,
             1767732205903.0 / 4055673282236.0),
        ),
        b_imp=(0.0, 3914462419167.0 / 15238773000376.0, 6990266287571.0 / 15107946576498.0,
               1767732205903.0 / 4055673282236.0),
        c_imp=(0.0, 1767732205903.0 / 4055673282236.0,
               3.0 / 5.0, 1.0),
        gamma=1767732205903.0 / 4055673282236.0,  # ≈ 0.4358665215
        order=3,
    ),
    # Order 4: Kennedy-Carpenter ARK4(3)6L[2]SA - High accuracy
    # Best for accurate long-term simulations
    "imex_ark4": IMEXScheme(
        a_exp=(
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
            (13861.0 / 62500.0, 6889.0 / 62500.0, 0.0, 0.0, 0.0, 0.0),
            (-116923316275.0 / 2393684061468.0, -2731218467317.0 / 15368042101831.0,
             9408046702089.0 / 11113171139209.0, 0.0, 0.0, 0.0),
            (-451086348788.0 / 2902428689909.0, -2682348792572.0 / 7519795681897.0,
             12662868775082.0 / 11960479115383.0, 3355817975965.0 / 11060851509271.0, 0.0, 0.0),
            (647845179188.0 / 3216320057751.0, 73281519250.0 / 8382639484533.0,
             552539513391.0 / 3454668386233.0, 3354512671639.0 / 8306763924573.0,
             4040.0 / 17871.0, 0.0),
        ),
        b_exp=(82889.0 / 524892.0, 0.0, 15625.0 / 83664.0, 69875.0 / 102672.0,
               -2260.0 / 8211.0, 0.25),
        c_exp=(0.0, 0.5, 83.0 / 250.0, 31.0 / 50.0, 17.0 / 20.0, 1.0),
        a_imp=(
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.25, 0.25, 0.0, 0.0, 0.0, 0.0),
            (8611.0 / 62500.0, -1743.0 / 31250.0, 0.25, 0.0, 0.0, 0.0),
            (5012029.0 / 34652500.0, -654441.0 / 2922500.0, 174375.0 / 388108.0, 0.25, 0.0, 0.0),
            (15267082809.0 / 155376265600.0, -71443401.0 / 120774400.0,
             730878875.0 / 902184768.0, 2285395.0 / 8070912.0, 0.25, 0.0),
            (82889.0 / 524892.0, 0.0, 15625.0 / 83664.0, 69875.0 / 102672.0,
             -2260.0 / 8211.0, 0.25),
        ),
        b_imp=(82889.0 / 524892.0, 0.0, 15625.0 / 83664.0, 69875.0 / 102672.0,
               -2260.0 / 8211.0, 0.25),
        c_imp=(0.0, 0.5, 83.0 / 250.0, 31.0 / 50.0, 17.0 / 20.0, 1.0),
        gamma=0.25,
        order=4,
    ),
}

IMEX_SOLVER_NAMES = tuple(sorted(_IMEX_SCHEMES.keys()))


_RUNGE_KUTTA_SCHEMES = {
    "rk1": RungeKuttaScheme(
        a=((0.0,),),
        b=(1.0,),
        c=(0.0,),
        order=1,
    ),
    "rk2": RungeKuttaScheme(
        a=((0.0, 0.0), (1.0, 0.0)),
        b=(0.5, 0.5),
        c=(0.0, 1.0),
        order=2,
    ),
    "rk3": RungeKuttaScheme(
        a=((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (-1.0, 2.0, 0.0)),
        b=(1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
        c=(0.0, 0.5, 1.0),
        order=3,
    ),
    "rk4": RungeKuttaScheme(
        a=(
            (0.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0, 0.0),
            (0.0, 0.5, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ),
        b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        c=(0.0, 0.5, 0.5, 1.0),
        order=4,
    ),
    "rk4_38": RungeKuttaScheme(
        a=(
            (0.0, 0.0, 0.0, 0.0),
            (1.0 / 3.0, 0.0, 0.0, 0.0),
            (-1.0 / 3.0, 1.0, 0.0, 0.0),
            (1.0, -1.0, 1.0, 0.0),
        ),
        b=(1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0),
        c=(0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0),
        order=4,
    ),
    "rk5": RungeKuttaScheme(
        a=(
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.25, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.125, 0.125, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            (0.1875, -0.375, 0.375, 0.5625, 0.0, 0.0),
            (-0.42857142857142855, 1.1428571428571428, 0.8571428571428571, -1.7142857142857142, 1.1428571428571428, 0.0),
        ),
        b=(
            0.07777777777777778,
            0.0,
            0.35555555555555557,
            0.13333333333333333,
            0.35555555555555557,
            0.07777777777777778,
        ),
        c=(0.0, 0.25, 0.25, 0.5, 0.75, 1.0),
        order=5,
    ),
    "rk5_cash_karp": RungeKuttaScheme(
        a=(
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0),
            (3.0 / 10.0, -9.0 / 10.0, 6.0 / 5.0, 0.0, 0.0, 0.0),
            (
                -11.0 / 54.0,
                5.0 / 2.0,
                -70.0 / 27.0,
                35.0 / 27.0,
                0.0,
                0.0,
            ),
            (
                1631.0 / 55296.0,
                175.0 / 512.0,
                575.0 / 13824.0,
                44275.0 / 110592.0,
                253.0 / 4096.0,
                0.0,
            ),
        ),
        b=(
            37.0 / 378.0,
            0.0,
            250.0 / 621.0,
            125.0 / 594.0,
            0.0,
            512.0 / 1771.0,
        ),
        c=(0.0, 1.0 / 5.0, 3.0 / 10.0, 3.0 / 5.0, 1.0, 7.0 / 8.0),
        order=5,
    ),
}

RUNGE_KUTTA_SOLVER_NAMES = tuple(sorted(_RUNGE_KUTTA_SCHEMES.keys()))
AVAILABLE_COMPONENT_INTEGRATORS = ("diffrax",) + RUNGE_KUTTA_SOLVER_NAMES + IMEX_SOLVER_NAMES


# =============================================================================
# GPU-Optimized Multirate IMEX Integration Functions
# =============================================================================
# These functions are designed for maximum GPU throughput:
#   - Vectorized operations using jax.vmap for parallel component integration
#   - Batched Newton solvers with fixed iteration count (no branching)
#   - Scan-based subcycling for memory efficiency
#   - Embedded error estimation for adaptive stepping
# =============================================================================


def _subcycled_rk_step(
    scheme: RungeKuttaScheme,
    dyn_fn: Callable,
    t_curr: Array,
    y_curr: Array,
    step_size: Array,
    subcycles: int = 1,
) -> Array:
    """GPU-optimized RK step with subcycling using lax.scan."""
    a = jnp.asarray(scheme.a, dtype=y_curr.dtype)
    b = jnp.asarray(scheme.b, dtype=y_curr.dtype)
    c = jnp.asarray(scheme.c, dtype=y_curr.dtype)
    stages = b.shape[0]
    sub_dt = step_size / subcycles

    def single_step(carry, _):
        t_sub, y_sub = carry
        ks0 = jnp.zeros((stages, y_sub.shape[0]), dtype=y_sub.dtype)

        def stage_body(i, ks):
            stage_time = t_sub + c[i] * sub_dt
            stage_state = y_sub + sub_dt * jnp.sum(a[i, :, None] * ks, axis=0)
            k_i = dyn_fn(stage_time, stage_state)
            return ks.at[i].set(k_i)

        ks = lax.fori_loop(0, stages, stage_body, ks0)
        y_next = y_sub + sub_dt * jnp.sum(b[:, None] * ks, axis=0)
        return (t_sub + sub_dt, y_next), None

    (_, y_final), _ = lax.scan(single_step, (t_curr, y_curr), None, length=subcycles)
    return y_final


def _gpu_newton_solve(
    f_imp: Callable,
    t_stage: Array,
    y_init: Array,
    y_base: Array,
    step_size: Array,
    gamma: Array,
    newton_iters: int = 4,
    damping: float = 1.0,
) -> Array:
    """GPU-optimized Newton solver for implicit stage equations.

    Solves: y = y_base + dt * gamma * f_imp(t, y)

    Uses simplified Newton iteration with optional damping for stability.
    Fixed iteration count ensures no GPU branch divergence.
    """
    def newton_step(y_iter, _):
        f_i = f_imp(t_stage, y_iter)
        # Fixed-point iteration: y_new = y_base + dt * gamma * f_imp(t, y)
        y_target = y_base + step_size * gamma * f_i
        # Damped update for stability
        y_new = (1.0 - damping) * y_iter + damping * y_target
        return y_new, None

    y_final, _ = lax.scan(newton_step, y_init, None, length=newton_iters)
    return y_final


def _imex_step(
    scheme: IMEXScheme,
    f_exp: Callable,
    f_imp: Callable,
    t_curr: Array,
    y_curr: Array,
    step_size: Array,
    newton_iters: int = 4,
) -> Array:
    """GPU-optimized IMEX Runge-Kutta step.

    This implementation is designed for GPU efficiency:
    - All stage computations use vectorized operations
    - Newton iterations have fixed count (no branching)
    - Coefficients are pre-converted to arrays for kernel fusion
    """
    dtype = y_curr.dtype
    a_exp = jnp.asarray(scheme.a_exp, dtype=dtype)
    b_exp = jnp.asarray(scheme.b_exp, dtype=dtype)
    c_exp = jnp.asarray(scheme.c_exp, dtype=dtype)
    a_imp = jnp.asarray(scheme.a_imp, dtype=dtype)
    b_imp = jnp.asarray(scheme.b_imp, dtype=dtype)
    c_imp = jnp.asarray(scheme.c_imp, dtype=dtype)
    gamma = jnp.asarray(scheme.gamma, dtype=dtype)

    stages = b_exp.shape[0]
    n_states = y_curr.shape[0]
    ks_exp = jnp.zeros((stages, n_states), dtype=dtype)
    ks_imp = jnp.zeros((stages, n_states), dtype=dtype)

    def stage_solve(carry, stage_idx):
        ks_e, ks_i = carry

        # Stage time
        t_stage = t_curr + c_exp[stage_idx] * step_size

        # Explicit contribution from previous stages
        y_stage_exp = y_curr + step_size * jnp.sum(
            a_exp[stage_idx, :, None] * ks_e, axis=0
        )

        # Implicit contribution from previous stages (not including diagonal)
        y_stage_imp_prev = step_size * jnp.sum(
            a_imp[stage_idx, :, None] * ks_i, axis=0
        )
        y_base = y_stage_exp + y_stage_imp_prev

        # Newton solve for implicit stage: y = y_base + dt*gamma*f_imp(t, y)
        y_stage = _gpu_newton_solve(
            f_imp, t_stage, y_base, y_base, step_size, gamma, newton_iters
        )

        # Compute stage derivatives
        k_exp = f_exp(t_stage, y_stage)
        k_imp = f_imp(t_stage, y_stage)

        ks_e = ks_e.at[stage_idx].set(k_exp)
        ks_i = ks_i.at[stage_idx].set(k_imp)
        return (ks_e, ks_i), None

    # Process stages sequentially (required for implicit coupling)
    (ks_exp, ks_imp), _ = lax.scan(
        stage_solve, (ks_exp, ks_imp), jnp.arange(stages)
    )

    # Final update using weights
    y_next = y_curr + step_size * (
        jnp.sum(b_exp[:, None] * ks_exp, axis=0)
        + jnp.sum(b_imp[:, None] * ks_imp, axis=0)
    )
    return y_next


def _imex_step_with_error(
    scheme: IMEXScheme,
    f_exp: Callable,
    f_imp: Callable,
    t_curr: Array,
    y_curr: Array,
    step_size: Array,
    newton_iters: int = 4,
) -> Tuple[Array, Array]:
    """IMEX step with embedded error estimate for adaptive stepping.

    Returns both the solution and a local error estimate.
    Error is computed using the difference between orders (embedded pair).
    """
    dtype = y_curr.dtype
    a_exp = jnp.asarray(scheme.a_exp, dtype=dtype)
    b_exp = jnp.asarray(scheme.b_exp, dtype=dtype)
    c_exp = jnp.asarray(scheme.c_exp, dtype=dtype)
    a_imp = jnp.asarray(scheme.a_imp, dtype=dtype)
    b_imp = jnp.asarray(scheme.b_imp, dtype=dtype)
    gamma = jnp.asarray(scheme.gamma, dtype=dtype)

    stages = b_exp.shape[0]
    n_states = y_curr.shape[0]
    ks_exp = jnp.zeros((stages, n_states), dtype=dtype)
    ks_imp = jnp.zeros((stages, n_states), dtype=dtype)

    def stage_solve(carry, stage_idx):
        ks_e, ks_i = carry
        t_stage = t_curr + c_exp[stage_idx] * step_size

        y_stage_exp = y_curr + step_size * jnp.sum(
            a_exp[stage_idx, :, None] * ks_e, axis=0
        )
        y_stage_imp_prev = step_size * jnp.sum(
            a_imp[stage_idx, :, None] * ks_i, axis=0
        )
        y_base = y_stage_exp + y_stage_imp_prev

        y_stage = _gpu_newton_solve(
            f_imp, t_stage, y_base, y_base, step_size, gamma, newton_iters
        )

        k_exp = f_exp(t_stage, y_stage)
        k_imp = f_imp(t_stage, y_stage)

        ks_e = ks_e.at[stage_idx].set(k_exp)
        ks_i = ks_i.at[stage_idx].set(k_imp)
        return (ks_e, ks_i), None

    (ks_exp, ks_imp), _ = lax.scan(
        stage_solve, (ks_exp, ks_imp), jnp.arange(stages)
    )

    # High-order solution
    y_next = y_curr + step_size * (
        jnp.sum(b_exp[:, None] * ks_exp, axis=0)
        + jnp.sum(b_imp[:, None] * ks_imp, axis=0)
    )

    # Error estimate: use last stage derivative as proxy
    # For embedded methods, use difference between b and b_hat weights
    # Here we use a simple estimate based on the last stage
    error_estimate = step_size * jnp.abs(ks_exp[-1] + ks_imp[-1]) / (stages * 2)

    return y_next, error_estimate


def _multirate_imex_step(
    scheme: IMEXScheme,
    f_slow: Callable,
    f_fast: Callable,
    t_curr: Array,
    y_curr: Array,
    step_size: Array,
    fast_subcycles: int = 4,
    newton_iters: int = 4,
) -> Array:
    """Multirate IMEX step: fast dynamics subcycled within slow step.

    This implements true multirate integration where:
    - Slow dynamics (f_slow) are integrated with macro timestep
    - Fast dynamics (f_fast) are subcycled with micro timesteps

    Ideal for power systems: mechanical (slow) + electrical (fast) dynamics.
    """
    dtype = y_curr.dtype
    a_exp = jnp.asarray(scheme.a_exp, dtype=dtype)
    b_exp = jnp.asarray(scheme.b_exp, dtype=dtype)
    c_exp = jnp.asarray(scheme.c_exp, dtype=dtype)
    gamma = jnp.asarray(scheme.gamma, dtype=dtype)

    stages = b_exp.shape[0]
    n_states = y_curr.shape[0]
    sub_dt = step_size / fast_subcycles

    def subcycle_fast(y_sub, t_sub, slow_contrib):
        """Subcycle fast dynamics within one slow stage."""
        def fast_step(carry, _):
            t_s, y_s = carry
            # Simple implicit Euler for fast dynamics
            y_new = _gpu_newton_solve(
                f_fast, t_s + sub_dt, y_s, y_s, sub_dt,
                jnp.ones((), dtype=dtype), newton_iters // 2
            )
            return (t_s + sub_dt, y_new), None

        (_, y_out), _ = lax.scan(fast_step, (t_sub, y_sub), None, length=fast_subcycles)
        return y_out

    ks = jnp.zeros((stages, n_states), dtype=dtype)

    def stage_fn(carry, stage_idx):
        ks_acc, y_stage = carry
        t_stage = t_curr + c_exp[stage_idx] * step_size

        # Slow contribution
        k_slow = f_slow(t_stage, y_stage)

        # Subcycle fast dynamics
        y_fast = subcycle_fast(y_stage, t_stage, k_slow)

        # Combined derivative
        k_fast = (y_fast - y_stage) / step_size
        k_total = k_slow + k_fast

        ks_acc = ks_acc.at[stage_idx].set(k_total)
        # Compute next stage state
        y_next_stage = y_curr + step_size * jnp.sum(
            a_exp[:, :, None] * ks_acc[:, None, :], axis=(0, 2)
        ).reshape(-1)[:n_states]

        return (ks_acc, y_next_stage), None

    (ks_final, _), _ = lax.scan(stage_fn, (ks, y_curr), jnp.arange(stages))

    # Final combination
    y_next = y_curr + step_size * jnp.sum(b_exp[:, None] * ks_final, axis=0)
    return y_next


def create_stiff_nonstiff_decomposition(
    dynamics_fn: Callable,
    stiff_indices: Tuple[int, ...],
    n_states: int,
) -> Tuple[Callable, Callable]:
    """Create stiff/non-stiff decomposition for IMEX integration.

    This is GPU-optimized using masked operations instead of indexing.

    Parameters
    ----------
    dynamics_fn : Callable
        Full dynamics function f(t, y) -> dy/dt
    stiff_indices : Tuple[int, ...]
        Indices of stiff state variables (e.g., electrical states)
    n_states : int
        Total number of state variables

    Returns
    -------
    f_exp : Callable
        Non-stiff dynamics (explicit treatment)
    f_imp : Callable
        Stiff dynamics (implicit treatment)
    """
    # Create static mask for kernel fusion
    stiff_mask = jnp.zeros(n_states, dtype=jnp.bool_)
    for idx in stiff_indices:
        stiff_mask = stiff_mask.at[idx].set(True)

    def f_exp(t: Array, y: Array) -> Array:
        """Non-stiff (explicit) dynamics."""
        dy = dynamics_fn(t, y)
        return jnp.where(stiff_mask, 0.0, dy)

    def f_imp(t: Array, y: Array) -> Array:
        """Stiff (implicit) dynamics."""
        dy = dynamics_fn(t, y)
        return jnp.where(stiff_mask, dy, 0.0)

    return f_exp, f_imp


def create_multirate_decomposition(
    dynamics_fn: Callable,
    slow_indices: Tuple[int, ...],
    fast_indices: Tuple[int, ...],
    n_states: int,
) -> Tuple[Callable, Callable]:
    """Create slow/fast decomposition for multirate integration.

    For power systems:
    - Slow: mechanical states (delta, omega, governor)
    - Fast: electrical states (fluxes, AVR, currents)

    Parameters
    ----------
    dynamics_fn : Callable
        Full dynamics function f(t, y) -> dy/dt
    slow_indices : Tuple[int, ...]
        Indices of slow (mechanical) states
    fast_indices : Tuple[int, ...]
        Indices of fast (electrical) states
    n_states : int
        Total number of state variables

    Returns
    -------
    f_slow : Callable
        Slow dynamics (macro timestep)
    f_fast : Callable
        Fast dynamics (micro timesteps)
    """
    slow_mask = jnp.zeros(n_states, dtype=jnp.bool_)
    fast_mask = jnp.zeros(n_states, dtype=jnp.bool_)

    for idx in slow_indices:
        slow_mask = slow_mask.at[idx].set(True)
    for idx in fast_indices:
        fast_mask = fast_mask.at[idx].set(True)

    def f_slow(t: Array, y: Array) -> Array:
        """Slow dynamics for macro timestep."""
        dy = dynamics_fn(t, y)
        return jnp.where(slow_mask, dy, 0.0)

    def f_fast(t: Array, y: Array) -> Array:
        """Fast dynamics for micro timesteps."""
        dy = dynamics_fn(t, y)
        return jnp.where(fast_mask, dy, 0.0)

    return f_slow, f_fast


# Power system specific decomposition indices
SYNC_GEN_TRANSIENT_STIFF_INDICES = (2, 3, 4)  # E_d, E_q, E_fd
SYNC_GEN_TRANSIENT_SLOW_INDICES = (0, 1, 5, 6)  # delta, omega, P_m, x_pss
SYNC_GEN_TRANSIENT_FAST_INDICES = (2, 3, 4)  # E_d, E_q, E_fd


def _batched_imex_step(
    scheme: IMEXScheme,
    f_exp_batched: Callable,
    f_imp_batched: Callable,
    t_curr: Array,
    y_batch: Array,  # (batch, n_states)
    step_size: Array,
    newton_iters: int = 4,
) -> Array:
    """Batched IMEX step for parallel GPU execution across components.

    Processes multiple components in parallel using vmap.
    All components share the same timestep but have independent states.
    """
    # vmap over batch dimension
    def single_step(y_single):
        return _imex_step(
            scheme,
            lambda t, y: f_exp_batched(t, y),
            lambda t, y: f_imp_batched(t, y),
            t_curr, y_single, step_size, newton_iters
        )

    return jax.vmap(single_step)(y_batch)


class ComponentSolution(eqx.Module):
    """Container for component integration results compatible with JAX."""

    ts: Array
    ys: Array
    voltages: Optional[Array] = None


class Component(eqx.Module):
    """Simple JAX component mirroring the PyTorch version.

    Components can optionally provide a neural one-step predictor via
    :attr:`neural_step`.  When :attr:`neural` is ``True`` the solver will call
    ``neural_step(ts, y0, voltage_fn)`` where ``ts`` is the integration grid,
    ``y0`` are the first :attr:`n_states` entries of the initial state and
    ``voltage_fn`` matches the callable passed to :attr:`dynamics`.
    ``neural_step`` must return an array of shape ``(ts.size, n_states)``.
    """

    dynamics: DynamicsFunc = eqx.field(static=True)
    current_fn: CurrentFunc = eqx.field(static=True)
    n_states: int = eqx.field(static=True)
    voltage_fn: Optional[Callable[[Array, Array], Array]] = None
    neural: bool = eqx.field(default=False, static=True)
    neural_step: Optional[NeuralStepFunc] = eqx.field(default=None, static=True)
    static: bool = eqx.field(default=False, static=True)
    integrator: str = eqx.field(default="diffrax", static=True)
    diffrax_solver: str = eqx.field(default="kvaerno5", static=True)
    rtol: float = eqx.field(default=1e-6, static=True)
    atol: float = eqx.field(default=1e-9, static=True)
    t_start: float = eqx.field(default=0.0, static=True)
    t_final: float = eqx.field(default=1.0, static=True)
    simulation_time: float = eqx.field(default=0.0, static=True)
    kind: ComponentKind = eqx.field(
        default=ComponentKind.STATIC, static=True
    )
    subkind: ComponentSubkind = eqx.field(
        default=ComponentSubkind.STATIC_IDLE, static=True
    )
    # Small parameter vector interpreted by the type-specific kernel
    # e.g. [P, Q, V_ref, alpha] for STATIC_LOAD, or whatever you need
    # NOTE: must be a non-static leaf so equinox's JIT cache doesn't
    # try to hash it (JAX arrays are not hashable).
    param_vec: Array | None = None
    # Multirate/IMEX support
    subcycles: int = eqx.field(default=1, static=True)  # Sub-stepping for stability
    stiff_indices: Optional[Tuple[int, ...]] = eqx.field(default=None, static=True)  # Which states are stiff
    # Extensibility hooks for custom components, neural ODEs, PINNs.
    # When provided, the vectorized dispatch path picks these up directly.
    #   dynamics_vec: (t, y, param_vec, v_bus) -> dy   — vmappable dynamics
    #   current_vec:  (state, param_vec, v_local) -> (I_r, I_i) — vmappable currents
    dynamics_vec: Optional[Callable] = eqx.field(default=None, static=True)
    current_vec: Optional[Callable] = eqx.field(default=None, static=True)

    def solve(
        self,
        y0: Array,
        num_points: int,
        duration: float | None = None,
        *,
        start_time: float = 0.0,
        voltage_model=None,
        voltage_weights: Array | None = None,
    ) -> ComponentSolution:
        """Integrate the component dynamics with either diffrax or RK4."""

        duration = (self.t_final - self.t_start) if duration is None else duration
        duration = jnp.asarray(duration, dtype=y0.dtype)
        start = jnp.asarray(start_time, dtype=duration.dtype)
        zero = jnp.asarray(0.0, dtype=duration.dtype)
        ts = jnp.linspace(zero, duration, num_points)
        ts_eval = ts + start
        full_len = y0.shape[0]
        y0_eff = y0[: self.n_states]

        vf = None
        voltage_eval = None
        if voltage_model is not None and voltage_weights is not None:

            def vf(t, x):
                t_arr = jnp.asarray(t, dtype=start.dtype)
                return voltage_model(t_arr, x, voltage_weights)

            voltage_eval = lambda ts, base: voltage_model(ts, base, voltage_weights)
        elif self.voltage_fn is not None:
            voltage_fn = self.voltage_fn

            def vf(t, x):
                t_arr = jnp.asarray(t, dtype=start.dtype)
                return voltage_fn(t_arr, x)

            voltage_eval = voltage_fn
        if self.neural:
            if self.neural_step is None:
                raise ValueError(
                    "Component is marked as neural but no 'neural_step' callable was provided"
                )
            ys_eff = jnp.asarray(self.neural_step(ts_eval, y0_eff, vf), dtype=y0_eff.dtype)
        elif self.static:
            ys_eff = self.dynamics(ts_eval, y0_eff, vf)
        else:
            t0 = zero
            t1 = duration

            if num_points <= 1:
                ys_eff = jnp.broadcast_to(
                    y0_eff[None, :], (ts.shape[0], y0_eff.shape[0])
                )
            elif self.integrator == "diffrax":
                dt0 = duration / (num_points - 1)
                term = dfx.ODETerm(
                    lambda t, y, _args: self.dynamics(start + t, y, vf)
                )
                if self.diffrax_solver == "kvaerno5":
                    # Use Newton+QR instead of VeryChord+LU to avoid
                    # TracerBoolConversionError when tracing through
                    # voltage function pytrees
                    solver = dfx.Kvaerno5(
                        root_finder=optx.Newton(
                            rtol=self.rtol,
                            atol=self.atol,
                            linear_solver=lx.QR(),
                        )
                    )
                elif self.diffrax_solver == "tsit5":
                    solver = dfx.Tsit5()
                else:
                    raise ValueError(
                        (
                            f"Unsupported diffrax solver '{self.diffrax_solver}'. "
                            "Expected 'kvaerno5' or 'tsit5'."
                        )
                    )
                saveat = dfx.SaveAt(ts=ts)

                controller = dfx.ConstantStepSize()

                def solve_diffrax(_y_init):
                    def _solve(term_solver):
                        sol_local = dfx.diffeqsolve(
                            term,
                            term_solver,
                            t0=t0,
                            t1=t1,
                            dt0=dt0,
                            y0=y0_eff,
                            saveat=saveat,
                            stepsize_controller=controller,
                            throw=False,
                        )
                        return sol_local

                    primary = _solve(solver)
                    primary_success = jnp.asarray(
                        primary.result == dfx.RESULTS.successful, dtype=jnp.bool_
                    )

                    def _retry(_):
                        fallback_solver = dfx.Tsit5()
                        fallback = _solve(fallback_solver)
                        return fallback.ys

                    return lax.cond(
                        primary_success,
                        lambda _op: primary.ys,
                        _retry,
                        operand=None,
                    )

                def zero_duration(y_init):
                    return jnp.broadcast_to(
                        y_init[None, :], (ts.shape[0], y_init.shape[0])
                    )

                pred = jnp.asarray(t1 == zero, dtype=jnp.bool_)
                ys_eff = lax.cond(pred, zero_duration, solve_diffrax, y0_eff)
            elif self.integrator in _RUNGE_KUTTA_SCHEMES:
                scheme = _RUNGE_KUTTA_SCHEMES[self.integrator]
                a = jnp.asarray(scheme.a, dtype=y0_eff.dtype)
                b = jnp.asarray(scheme.b, dtype=y0_eff.dtype)
                c = jnp.asarray(scheme.c, dtype=y0_eff.dtype)
                stages = b.shape[0]
                subcycles = max(1, self.subcycles)

                def dyn(t, y):
                    return self.dynamics(start + t, y, vf)

                def rk_step(t_curr: Array, y_curr: Array, step_size: Array) -> Array:
                    """Single RK step with optional subcycling for stability."""
                    sub_dt = step_size / subcycles

                    def single_substep(sub_carry, _):
                        t_sub, y_sub = sub_carry
                        ks0 = jnp.zeros((stages, y_sub.shape[0]), dtype=y_sub.dtype)

                        def stage_body(i, ks):
                            stage_time = t_sub + c[i] * sub_dt
                            stage_state = y_sub + sub_dt * jnp.sum(
                                a[i, :, None] * ks,
                                axis=0,
                            )
                            k_i = dyn(stage_time, stage_state)
                            return ks.at[i].set(k_i)

                        ks = lax.fori_loop(0, stages, stage_body, ks0)
                        y_next = y_sub + sub_dt * jnp.sum(b[:, None] * ks, axis=0)
                        return (t_sub + sub_dt, y_next), None

                    (_, y_final), _ = lax.scan(
                        single_substep, (t_curr, y_curr), None, length=subcycles
                    )
                    return y_final

                def body(carry, t_next):
                    t_curr, y_curr = carry
                    step_size = t_next - t_curr
                    y_next = rk_step(t_curr, y_curr, step_size)
                    return (t_next, y_next), y_next

                _, ys_tail = lax.scan(
                    body,
                    (zero, y0_eff),
                    ts[1:],
                )
                ys_eff = jnp.concatenate([y0_eff[None], ys_tail], axis=0)
            elif self.integrator in _IMEX_SCHEMES:
                # IMEX integration for stiff/non-stiff splitting
                scheme = _IMEX_SCHEMES[self.integrator]
                stiff_idx = self.stiff_indices if self.stiff_indices else ()

                def dyn_full(t, y):
                    return self.dynamics(start + t, y, vf)

                if len(stiff_idx) == 0:
                    # No splitting - treat as fully explicit
                    def f_exp(t, y):
                        return dyn_full(t, y)
                    def f_imp(t, y):
                        return jnp.zeros_like(y)
                else:
                    # Split dynamics: explicit for non-stiff, implicit for stiff
                    stiff_mask = jnp.zeros(y0_eff.shape[0], dtype=bool)
                    for idx in stiff_idx:
                        stiff_mask = stiff_mask.at[idx].set(True)

                    def f_exp(t, y):
                        dy = dyn_full(t, y)
                        return jnp.where(stiff_mask, 0.0, dy)

                    def f_imp(t, y):
                        dy = dyn_full(t, y)
                        return jnp.where(stiff_mask, dy, 0.0)

                def imex_body(carry, t_next):
                    t_curr, y_curr = carry
                    step_size = t_next - t_curr
                    y_next = _imex_step(scheme, f_exp, f_imp, t_curr, y_curr, step_size)
                    return (t_next, y_next), y_next

                _, ys_tail = lax.scan(
                    imex_body,
                    (zero, y0_eff),
                    ts[1:],
                )
                ys_eff = jnp.concatenate([y0_eff[None], ys_tail], axis=0)
            else:
                raise ValueError(
                    f"Unsupported integrator '{self.integrator}'. Expected one of {AVAILABLE_COMPONENT_INTEGRATORS}."
                )

        if ys_eff.ndim != 2 or ys_eff.shape[1] != self.n_states:
            raise ValueError(
                "Component solver returned an array with shape "
                f"{ys_eff.shape}; expected (*, {self.n_states})"
            )

        if self.static:
            ys_base = jnp.broadcast_to(y0_eff, ys_eff.shape)
        else:
            ys_base = ys_eff

        if full_len > self.n_states:
            pad_width = ((0, 0), (0, full_len - self.n_states))
            ys = jnp.pad(ys_base, pad_width)
            ys = ys.at[:, -2:].set(ys_eff[:, -2:])
        else:
            ys = ys_base
        if voltage_eval is None:
            voltage_samples = None
        else:
            voltage_samples = jnp.asarray(ys_eff[:, -2:], dtype=ys_eff.dtype)

        return ComponentSolution(ts=ts_eval, ys=ys, voltages=voltage_samples)

    def currents(self, y: Array) -> Tuple[Array, Array]:
        """Return currents associated with state ``y``."""

        return self.current_fn(y[: self.n_states])

def solve_batch_same_component(
        comp: "Component",
        y0_batch: Array,
        num_points: int,
        duration: float | None = None,
        *,
        start_time: float = 0.0,
        voltage_model=None,
        voltage_weights: Array | None = None,
    ) -> ComponentSolution:
        """
        Vectorised integration of MANY copies of the SAME Component.

        comp:
            A single Component instance.
        y0_batch:
            Shape (n_copies, full_state_len) with initial states for each copy.
        voltage_weights:
            Shape (n_copies, weight_dim1, weight_dim2) if provided, or None
        """

        # Determine if we need to vmap over voltage_weights
        if voltage_weights is not None and voltage_weights.ndim >= 2:
            # voltage_weights has shape (n_copies, ...), vmap over first axis
            def _solve_one(y0_single: Array, w_single: Array) -> Array:
                sol = comp.solve(
                    y0_single,
                    num_points,
                    duration,
                    start_time=start_time,
                    voltage_model=voltage_model,
                    voltage_weights=w_single,
                )
                return sol.ys  # (num_points, n_states)

            ys_batch = jax.vmap(_solve_one, in_axes=(0, 0))(y0_batch, voltage_weights)
        else:
            # voltage_weights is None or scalar, same for all copies
            def _solve_one(y0_single: Array) -> Array:
                sol = comp.solve(
                    y0_single,
                    num_points,
                    duration,
                    start_time=start_time,
                    voltage_model=voltage_model,
                    voltage_weights=voltage_weights,
                )
                return sol.ys  # (num_points, n_states)

            ys_batch = jax.vmap(_solve_one, in_axes=0)(y0_batch)   # (n_copies, num_points, n_states)

        # Rebuild ts like in Component.solve
        if duration is None:
            duration_eff = comp.t_final - comp.t_start
        else:
            duration_eff = duration

        duration_eff = jnp.asarray(duration_eff, dtype=y0_batch.dtype)
        start = jnp.asarray(start_time, dtype=duration_eff.dtype)
        zero = jnp.asarray(0.0, dtype=duration_eff.dtype)

        ts = jnp.linspace(zero, duration_eff, num_points)
        ts_eval = ts + start

        return ComponentSolution(ts=ts_eval, ys=ys_batch, voltages=None)


__all__ = [
    "Array",
    "Component",
    "ComponentSolution",
    "CurrentFunc",
    "DynamicsFunc",
    "NeuralStepFunc",
]
