"""Reference-frame transforms for power system EMT/RMS cosimulation.

Implements Park (dq0) and Clarke (abc) transforms for converting between:
  - Network D-Q stationary frame  (I_D, I_Q) — used internally as complex phasors
  - abc instantaneous frame        (I_a, I_b, I_c) — raw three-phase waveforms
  - dq0 rotating frame             (I_d, I_q, I_0) — component-synchronous reference

All functions are pure JAX operations and are fully differentiable.

Conventions
-----------
* Network D-Q frame:  I = I_D + j·I_Q  (stationary, used by voltage solver)
* theta_ref:          network reference angle  ω·t  [rad]
* delta:              component angle (rotor angle δ, PLL angle θ_pll, etc.) [rad]
* abc frame:          balanced three-phase instantaneous peak-value representation
* dq0 frame:          Park-transformed with the component or network reference angle

Sign convention follows the standard generator motor convention used in
Kundur "Power System Stability and Control" and consistent with the
``sync_dq_to_network`` transform already present in
:mod:`time_domain_differentiable.components.equations`.

References
----------
* Kundur, P. (1994). Power System Stability and Control. McGraw-Hill.
* Anderson, P. M. & Fouad, A. A. (2003). Power System Control and Stability.
* PowerSystems.jl EMT/RMS interface (https://github.com/NREL-Sienna/PowerSystems.jl)
"""

from __future__ import annotations

import jax.numpy as jnp

Array = jnp.ndarray

_TWO_PI_OVER_3: float = 2.0 * jnp.pi / 3.0


# ── Inverse Park transform: dq0 → abc ────────────────────────────────────────


def dq0_to_abc(
    I_d: Array,
    I_q: Array,
    I_0: Array,
    theta: Array,
) -> tuple[Array, Array, Array]:
    """Inverse Park transform from dq0 rotating frame to abc instantaneous.

    Parameters
    ----------
    I_d, I_q, I_0 : Array
        d-axis, q-axis, and zero-sequence components in the rotating reference
        frame aligned with angle ``theta``.
    theta : Array
        Reference angle of the rotating frame w.r.t. the stationary abc frame
        [rad].  For the network reference frame use ``omega * t``; for a
        component frame use the component angle ``delta``.

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase quantities.

    Notes
    -----
    Uses the amplitude-invariant (non-power-preserving) Park transform with
    the (2/3) scaling factor on the forward transform.
    """
    ca = jnp.cos(theta)
    sa = jnp.sin(theta)
    cb = jnp.cos(theta - _TWO_PI_OVER_3)
    sb = jnp.sin(theta - _TWO_PI_OVER_3)
    cc = jnp.cos(theta + _TWO_PI_OVER_3)
    sc = jnp.sin(theta + _TWO_PI_OVER_3)

    I_a = I_d * ca - I_q * sa + I_0
    I_b = I_d * cb - I_q * sb + I_0
    I_c = I_d * cc - I_q * sc + I_0
    return I_a, I_b, I_c


# ── Forward Park transform: abc → dq0 ────────────────────────────────────────


def abc_to_dq0(
    I_a: Array,
    I_b: Array,
    I_c: Array,
    theta: Array,
) -> tuple[Array, Array, Array]:
    """Park transform from abc instantaneous to dq0 rotating frame.

    Parameters
    ----------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase quantities.
    theta : Array
        Reference angle of the rotating frame [rad].

    Returns
    -------
    I_d, I_q, I_0 : Array
        d-axis, q-axis, and zero-sequence components.

    Notes
    -----
    Uses the amplitude-invariant (2/3) normalization so that
    ``abc_to_dq0(dq0_to_abc(I_d, I_q, I_0, θ), θ) == (I_d, I_q, I_0)``
    for balanced signals.
    """
    ca = jnp.cos(theta)
    sa = jnp.sin(theta)
    cb = jnp.cos(theta - _TWO_PI_OVER_3)
    sb = jnp.sin(theta - _TWO_PI_OVER_3)
    cc = jnp.cos(theta + _TWO_PI_OVER_3)
    sc = jnp.sin(theta + _TWO_PI_OVER_3)

    I_d = (2.0 / 3.0) * (I_a * ca + I_b * cb + I_c * cc)
    I_q = -(2.0 / 3.0) * (I_a * sa + I_b * sb + I_c * sc)
    I_0 = (1.0 / 3.0) * (I_a + I_b + I_c)
    return I_d, I_q, I_0


# ── Network D-Q phasor ↔ abc instantaneous ───────────────────────────────────


def network_dq_to_abc(
    I_D: Array,
    I_Q: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Convert network D-Q phasor to instantaneous three-phase abc quantities.

    The network D-Q frame is the *stationary* complex phasor reference frame
    where I = I_D + j·I_Q.  The instantaneous phase values at reference
    angle ``theta_ref = omega * t`` are obtained by projecting onto the
    three phase axes:

    .. math::

        I_a(t) &= I_D \\cos(\\theta) - I_Q \\sin(\\theta) \\\\
        I_b(t) &= I_D \\cos(\\theta - 2\\pi/3) - I_Q \\sin(\\theta - 2\\pi/3) \\\\
        I_c(t) &= I_D \\cos(\\theta + 2\\pi/3) - I_Q \\sin(\\theta + 2\\pi/3)

    where :math:`\\theta = \\omega t`.

    Parameters
    ----------
    I_D, I_Q : Array
        Real and imaginary parts of the network-frame phasor.
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase quantities.
    """
    I_a = I_D * jnp.cos(theta_ref) - I_Q * jnp.sin(theta_ref)
    I_b = (
        I_D * jnp.cos(theta_ref - _TWO_PI_OVER_3)
        - I_Q * jnp.sin(theta_ref - _TWO_PI_OVER_3)
    )
    I_c = (
        I_D * jnp.cos(theta_ref + _TWO_PI_OVER_3)
        - I_Q * jnp.sin(theta_ref + _TWO_PI_OVER_3)
    )
    return I_a, I_b, I_c


def abc_to_network_dq(
    I_a: Array,
    I_b: Array,
    I_c: Array,
    theta_ref: Array,
) -> tuple[Array, Array]:
    """Convert instantaneous three-phase abc to network D-Q phasor.

    Inverse of :func:`network_dq_to_abc`.  For balanced three-phase signals:

    .. math::

        I_D &= \\tfrac{2}{3}(I_a \\cos\\theta + I_b \\cos(\\theta-\\tfrac{2\\pi}{3})
               + I_c \\cos(\\theta+\\tfrac{2\\pi}{3})) \\\\
        I_Q &= -\\tfrac{2}{3}(I_a \\sin\\theta + I_b \\sin(\\theta-\\tfrac{2\\pi}{3})
               + I_c \\sin(\\theta+\\tfrac{2\\pi}{3}))

    Parameters
    ----------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase quantities.
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_D, I_Q : Array
        Real and imaginary parts of the network-frame phasor.
    """
    ca = jnp.cos(theta_ref)
    sa = jnp.sin(theta_ref)
    cb = jnp.cos(theta_ref - _TWO_PI_OVER_3)
    sb = jnp.sin(theta_ref - _TWO_PI_OVER_3)
    cc = jnp.cos(theta_ref + _TWO_PI_OVER_3)
    sc = jnp.sin(theta_ref + _TWO_PI_OVER_3)

    I_D = (2.0 / 3.0) * (I_a * ca + I_b * cb + I_c * cc)
    I_Q = -(2.0 / 3.0) * (I_a * sa + I_b * sb + I_c * sc)
    return I_D, I_Q


# ── Network D-Q ↔ dq0 ────────────────────────────────────────────────────────


def network_dq_to_dq0(
    I_D: Array,
    I_Q: Array,
) -> tuple[Array, Array, Array]:
    """Convert network D-Q phasor to dq0 (network reference frame).

    For the network's own stationary reference frame the Park axes coincide
    with D and Q, so this is a trivial identity:

        d = I_D,  q = I_Q,  0 = 0  (balanced)

    Provided for API consistency when iterating over multiple output formats.

    Parameters
    ----------
    I_D, I_Q : Array
        Network-frame current components.

    Returns
    -------
    I_d, I_q, I_0 : Array
    """
    return I_D, I_Q, jnp.zeros_like(I_D)


# ── Component reference-frame utilities ───────────────────────────────────────


def network_dq_to_component_dq(
    I_D: Array,
    I_Q: Array,
    delta: Array,
) -> tuple[Array, Array]:
    """Transform network D-Q currents into a component's rotating dq frame.

    Applies the inverse of
    :func:`~time_domain_differentiable.components.equations.sync_dq_to_network`
    which rotates by ``gamma = delta - pi/2``.

    Parameters
    ----------
    I_D, I_Q : Array
        Currents in the network stationary (D-Q) frame.
    delta : Array
        Component reference angle [rad].
        * Synchronous generator: rotor angle ``delta``
        * GFL inverter: PLL angle ``theta_bus + delta_pll``

    Returns
    -------
    I_d, I_q : Array
        Currents in the component's rotating dq frame.

    Notes
    -----
    The forward transform in equations.py uses::

        gamma = delta - pi/2
        I_D =  I_d * cos(gamma) - I_q * sin(gamma)
        I_Q =  I_d * sin(gamma) + I_q * cos(gamma)

    so the inverse is::

        I_d =  I_D * cos(gamma) + I_Q * sin(gamma)
        I_q = -I_D * sin(gamma) + I_Q * cos(gamma)
    """
    gamma = delta - jnp.pi / 2.0
    I_d = I_D * jnp.cos(gamma) + I_Q * jnp.sin(gamma)
    I_q = -I_D * jnp.sin(gamma) + I_Q * jnp.cos(gamma)
    return I_d, I_q


def component_dq_to_network_dq(
    I_d: Array,
    I_q: Array,
    delta: Array,
) -> tuple[Array, Array]:
    """Transform component dq currents to the network D-Q stationary frame.

    Wraps :func:`~time_domain_differentiable.components.equations.sync_dq_to_network`
    for use with arbitrary component angles (rotor angle, PLL angle, etc.).

    Parameters
    ----------
    I_d, I_q : Array
        Currents in the component's rotating dq frame.
    delta : Array
        Component reference angle [rad].

    Returns
    -------
    I_D, I_Q : Array
        Currents in the network stationary (D-Q) frame.
    """
    gamma = delta - jnp.pi / 2.0
    I_D = I_d * jnp.cos(gamma) - I_q * jnp.sin(gamma)
    I_Q = I_d * jnp.sin(gamma) + I_q * jnp.cos(gamma)
    return I_D, I_Q


def component_dq_to_abc(
    I_d: Array,
    I_q: Array,
    delta: Array,
    theta_ref: Array,
) -> tuple[Array, Array, Array]:
    """Convert component dq currents to instantaneous abc quantities.

    First transforms dq → network D-Q (via component angle ``delta``), then
    network D-Q → abc (via network reference angle ``theta_ref``).

    Parameters
    ----------
    I_d, I_q : Array
        Currents in the component's rotating dq frame.
    delta : Array
        Component reference angle [rad] (rotor angle or PLL angle).
    theta_ref : Array
        Network reference angle ``omega * t`` [rad].

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous peak-value three-phase quantities.
    """
    I_D, I_Q = component_dq_to_network_dq(I_d, I_q, delta)
    return network_dq_to_abc(I_D, I_Q, theta_ref)


# ── Clarke transform (α-β stationary frame) ──────────────────────────────────


def abc_to_alphabeta(
    I_a: Array,
    I_b: Array,
    I_c: Array,
) -> tuple[Array, Array, Array]:
    """Clarke transform: abc → α-β-0 (stationary orthogonal frame).

    Parameters
    ----------
    I_a, I_b, I_c : Array
        Instantaneous three-phase quantities.

    Returns
    -------
    I_alpha, I_beta, I_0 : Array
        Alpha, beta, and zero-sequence components.
    """
    I_alpha = (2.0 / 3.0) * (I_a - 0.5 * I_b - 0.5 * I_c)
    I_beta = (2.0 / 3.0) * (jnp.sqrt(jnp.asarray(3.0)) / 2.0 * (I_b - I_c))
    I_0 = (1.0 / 3.0) * (I_a + I_b + I_c)
    return I_alpha, I_beta, I_0


def alphabeta_to_abc(
    I_alpha: Array,
    I_beta: Array,
    I_0: Array,
) -> tuple[Array, Array, Array]:
    """Inverse Clarke transform: α-β-0 → abc.

    Parameters
    ----------
    I_alpha, I_beta, I_0 : Array
        Alpha, beta, and zero-sequence components.

    Returns
    -------
    I_a, I_b, I_c : Array
        Instantaneous three-phase quantities.
    """
    sqrt3_over_2 = jnp.sqrt(jnp.asarray(3.0)) / 2.0
    I_a = I_alpha + I_0
    I_b = -0.5 * I_alpha + sqrt3_over_2 * I_beta + I_0
    I_c = -0.5 * I_alpha - sqrt3_over_2 * I_beta + I_0
    return I_a, I_b, I_c


# ── Symmetrical components (sequence components) ─────────────────────────────


def abc_to_sequence(
    I_a: Array,
    I_b: Array,
    I_c: Array,
) -> tuple[Array, Array, Array]:
    """Convert abc phasors to symmetrical sequence components.

    Returns positive, negative, and zero sequence components using Fortescue
    decomposition (complex quantities assumed).

    Parameters
    ----------
    I_a, I_b, I_c : Array
        Complex phasor values (I_D + j·I_Q combined into complex arrays).

    Returns
    -------
    I_pos, I_neg, I_zero : Array
        Positive, negative, and zero sequence phasors.
    """
    a = jnp.exp(1j * 2.0 * jnp.pi / 3.0)
    a2 = jnp.exp(1j * 4.0 * jnp.pi / 3.0)
    I_pos = (I_a + a * I_b + a2 * I_c) / 3.0
    I_neg = (I_a + a2 * I_b + a * I_c) / 3.0
    I_zero = (I_a + I_b + I_c) / 3.0
    return I_pos, I_neg, I_zero


__all__ = [
    "dq0_to_abc",
    "abc_to_dq0",
    "network_dq_to_abc",
    "abc_to_network_dq",
    "network_dq_to_dq0",
    "network_dq_to_component_dq",
    "component_dq_to_network_dq",
    "component_dq_to_abc",
    "abc_to_alphabeta",
    "alphabeta_to_abc",
    "abc_to_sequence",
]
