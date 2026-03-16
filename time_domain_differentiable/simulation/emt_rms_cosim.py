"""Partitioned EMT-RMS co-simulation.

This module implements a true Gauss-Jacobi partitioned co-simulation where the
system is split into two distinct domains with an explicit interface:

RMS domain (phasor / quasi-static)
    Network admittance matrix + synchronous generators modelled in the
    rotating dq frame.  Solved via a DAE solver (SciPy BDF or Assimulo IDA)
    at a coarse macro-step ``dt_rms``.

EMT domain (instantaneous / time-domain)
    Fast components — GFL inverters with LCL filters, EMT synchronous
    machines, etc.  Integrated with NumPy RK4 at a fine micro-step
    ``dt_emt = dt_rms / n_subcycles``.

Interface protocol (Gauss-Jacobi, one-step lookahead)
    At each macro-step boundary ``t_k → t_{k+1}``:

    1. **RMS → EMT** : the phasor voltage ``V(t_{k+1}) = |V| e^{jθ}`` from
       the RMS network solve is broadcast to each EMT bus as an instantaneous
       three-phase voltage oracle::

           v_abc(t) = |V| · [cos(ω₀t + θ),
                              cos(ω₀t + θ - 2π/3),
                              cos(ω₀t + θ + 2π/3)]

    2. **EMT → RMS** : the time-average of the EMT current injection over the
       macro-step interval ``[t_k, t_{k+1}]`` is returned to the RMS network
       solver as a *known* current injection (constant over the next step).

    This is the standard "waveform relaxation with one-step delay" approach
    used in commercial EMT-RMS co-simulators (PSCAD/PSS®E, PSCAD/E-TRAN,
    PowerFactory EMT co-sim, etc.).

Usage
-----
::

    cosim = EMTRMSCosimulator(
        G=G_red, B=B_red,           # Kron-reduced admittance
        gen_buses=gen_buses,         # bus indices with synchronous generators
        gen_states=x0_gen,           # initial generator states
        gen_params=gen_params,       # generator parameter dict
        emt_specs=emt_specs,         # list[EMTComponentSpec]
        load_P=load_P, load_Q=load_Q,
        omega_0=2*pi*60,
    )
    result = cosim.run(duration=3.0, dt_rms=5e-3, n_subcycles=20)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg
from scipy.integrate import solve_ivp


__all__ = ["EMTComponentSpec", "EMTRMSCosimulator", "EMTRMSResult",
           "make_gfl_inverter_spec", "make_simple_inverter_spec"]


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class EMTComponentSpec:
    """Specification of a single EMT component on one bus.

    Parameters
    ----------
    bus_idx : int
        Index of the bus (in the reduced network) where this component sits.
    dynamics : callable ``(t, y, V_mag, theta) → dydt``
        NumPy-compatible ODE right-hand side.  Receives the instantaneous
        phasor voltage ``(V_mag, theta)`` at the component terminal.
    current_dq : callable ``(y, V_mag, theta) → (I_D, I_Q)``
        Returns the network-frame (D-Q) current injection given the current
        state and bus voltage.
    n_states : int
        Number of state variables.
    y0 : np.ndarray, shape ``(n_states,)``
        Initial state.
    n_subcycles : int, optional
        Number of EMT micro-steps per RMS macro-step (default 20).
    label : str, optional
        Human-readable label for plots.
    """
    bus_idx: int
    dynamics: Callable
    current_dq: Callable
    n_states: int
    y0: np.ndarray
    n_subcycles: int = 20
    label: str = "EMT component"


@dataclass
class EMTRMSResult:
    """Result of a partitioned EMT-RMS co-simulation.

    Attributes
    ----------
    t_rms : np.ndarray, shape ``(N_rms,)``
        Macro-step time instants (RMS domain).
    V_mag_rms : np.ndarray, shape ``(N_rms, n_buses)``
        Phasor voltage magnitudes at each bus.
    V_ang_rms : np.ndarray, shape ``(N_rms, n_buses)``
        Phasor voltage angles at each bus [rad].
    gen_states : np.ndarray, shape ``(N_rms, n_gen * state_size)``
        Generator state trajectories.
    t_emt : np.ndarray, shape ``(N_emt,)``
        Fine-grid time instants (EMT domain, all subcycles concatenated).
    emt_states : list[np.ndarray]
        One array per EMT component, shape ``(N_emt, n_states)``.
    emt_I_D : list[np.ndarray]
        D-axis current injection history for each EMT component.
    emt_I_Q : list[np.ndarray]
        Q-axis current injection history for each EMT component.
    emt_V_abc : list[np.ndarray], shape each ``(N_emt, 3)``
        Instantaneous three-phase bus voltage seen by each EMT component.
    interface_I_D : np.ndarray, shape ``(N_rms, n_emt)``
        Macro-step averaged D-axis currents (EMT → RMS interface).
    interface_I_Q : np.ndarray, shape ``(N_rms, n_emt)``
        Macro-step averaged Q-axis currents (EMT → RMS interface).
    wall_time_rms : float
        CPU time for RMS domain.
    wall_time_emt : float
        CPU time for EMT domain.
    """
    t_rms: np.ndarray
    V_mag_rms: np.ndarray
    V_ang_rms: np.ndarray
    gen_states: np.ndarray
    t_emt: np.ndarray
    emt_states: list
    emt_I_D: list
    emt_I_Q: list
    emt_V_abc: list
    interface_I_D: np.ndarray
    interface_I_Q: np.ndarray
    wall_time_rms: float = 0.0
    wall_time_emt: float = 0.0


# ── Core cosimulator ─────────────────────────────────────────────────────────

class EMTRMSCosimulator:
    """Partitioned Gauss-Jacobi EMT-RMS co-simulator.

    Parameters
    ----------
    G, B : np.ndarray, shape ``(n_buses, n_buses)``
        Kron-reduced conductance and susceptance matrices.
    gen_buses : array-like of int
        Bus indices (in reduced network) that host synchronous generators.
    gen_states : np.ndarray, shape ``(n_gen * state_size,)``
        Concatenated initial generator state vector (RMS domain).
    gen_params : dict
        Generator parameters consumed by the DAE RHS.
    load_P, load_Q : np.ndarray, shape ``(n_buses,)``
        Static load active/reactive power at each bus [pu].
    emt_specs : list[EMTComponentSpec]
        EMT components to partition into the fine-time-step domain.
    omega_0 : float, optional
        Network angular frequency [rad/s] (default ``2π × 60``).
    generator_model : str, optional
        ``"classic"`` or ``"transient"`` (default ``"transient"``).
    """

    def __init__(
        self,
        G: np.ndarray,
        B: np.ndarray,
        gen_buses: np.ndarray,
        gen_states: np.ndarray,
        gen_params: Dict,
        load_P: np.ndarray,
        load_Q: np.ndarray,
        emt_specs: List[EMTComponentSpec],
        omega_0: float = 2.0 * np.pi * 60.0,
        generator_model: str = "transient",
        y0: Optional[np.ndarray] = None,
    ):
        self.G = np.asarray(G, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.n_buses = self.G.shape[0]
        self.gen_buses = np.asarray(gen_buses, dtype=int)
        self.n_gen = len(self.gen_buses)
        self.gen_states0 = np.asarray(gen_states, dtype=float)
        self.gen_params = gen_params
        self.load_P = np.asarray(load_P, dtype=float)
        self.load_Q = np.asarray(load_Q, dtype=float)
        self.emt_specs = list(emt_specs)
        self.n_emt = len(emt_specs)
        self.omega_0 = float(omega_0)
        self.generator_model = generator_model
        # Pre-computed initial bus voltages (optional; avoids redundant NR solve)
        self.y0 = np.asarray(y0, dtype=float) if y0 is not None else None

        # Determine generator state size
        if generator_model == "transient":
            self.state_size = 9   # [delta,omega,E_d,E_q,E_fd,P_m,x_pss,V,theta]
        else:
            self.state_size = 7   # [delta,omega,E_d,E_q,P_m,V,theta]

        self._build_zinv()

    def _build_zinv(self):
        """Pre-compute Z^{-1} matrices for the generator current model."""
        params = self.gen_params
        n = self.n_gen
        if self.generator_model == "transient":
            X_d_dash = np.atleast_1d(params.get("X_d_dash", np.full(n, 0.3)))
            X_q_dash = np.atleast_1d(params.get("X_q_dash", np.full(n, 0.3)))
            Rs = np.atleast_1d(params.get("Rs", np.zeros(n)))
        else:
            X_d_dash = np.atleast_1d(params.get("X_d_dash", np.full(n, 0.3)))
            X_q_dash = np.atleast_1d(params.get("X_q_dash", np.full(n, 0.3)))
            Rs = np.atleast_1d(params.get("Rs", np.zeros(n)))

        Zinv_list = []
        for i in range(n):
            Z = np.array([[Rs[i], -X_q_dash[i]],
                          [X_d_dash[i],  Rs[i]]])
            Zinv_list.append(np.linalg.inv(Z))
        self.Zinv = np.array(Zinv_list)  # (n_gen, 2, 2)

    # ── RMS domain ─────────────────────────────────────────────────────────

    def _rms_rhs(self, I_emt_D: np.ndarray, I_emt_Q: np.ndarray):
        """Build the generator ODE RHS with fixed EMT current injections.

        Parameters
        ----------
        I_emt_D, I_emt_Q : np.ndarray, shape ``(n_buses,)``
            Network-frame current injections from EMT domain at each bus.
            These are held constant over the macro-step (Gauss-Jacobi).
        """
        G, B = self.G, self.B
        nb = self.n_buses
        gen_buses = self.gen_buses
        n_gen = self.n_gen
        Zinv = self.Zinv
        load_P = self.load_P
        load_Q = self.load_Q
        params = self.gen_params
        model = self.generator_model
        state_size = self.state_size

        if model == "transient":
            omega_B = np.atleast_1d(params.get("omega_B", np.full(n_gen, 2*np.pi*60.0)))
            H = np.atleast_1d(params["H"])
            D = np.atleast_1d(params["D"])
            T_d0_dash = np.atleast_1d(params["T_d0_dash"])
            T_q0_dash = np.atleast_1d(params["T_q0_dash"])
            K_A = np.atleast_1d(params.get("K_A", np.full(n_gen, 20.0)))
            T_A = np.atleast_1d(params.get("T_A", np.full(n_gen, 0.01)))
            V_ref = np.atleast_1d(params["V_ref"])
            T_gov = np.atleast_1d(params.get("T_gov", np.full(n_gen, 0.1)))
            R_gov = np.atleast_1d(params.get("R_gov", np.zeros(n_gen)))
            P_m_ref = np.atleast_1d(params["P_m_ref"])
            K_pss = np.atleast_1d(params.get("K_pss", np.zeros(n_gen)))
            T_w = np.atleast_1d(params.get("T_w", np.full(n_gen, 10.0)))
            X_d = np.atleast_1d(params.get("X_d", np.atleast_1d(params.get("X_d_dash", np.full(n_gen, 1.0)))))
            X_q = np.atleast_1d(params.get("X_q", np.atleast_1d(params.get("X_q_dash", np.full(n_gen, 0.6)))))
            X_d_dash = np.atleast_1d(params.get("X_d_dash", np.full(n_gen, 0.3)))
            X_q_dash = np.atleast_1d(params.get("X_q_dash", np.full(n_gen, 0.3)))

            def rhs(t, x, y):
                mag = y[:nb]
                ang = y[nb:]
                out = np.zeros_like(x)
                for idx in range(n_gen):
                    off = idx * state_size
                    delta, omega, E_d, E_q, E_fd, P_m, x_pss = x[off:off+7]
                    V_t = mag[gen_buses[idx]]
                    theta = ang[gen_buses[idx]]
                    v1 = E_d - V_t * np.sin(delta - theta)
                    v2 = E_q - V_t * np.cos(delta - theta)
                    z = Zinv[idx]
                    I_d = z[0, 0]*v1 + z[0, 1]*v2
                    I_q = z[1, 0]*v1 + z[1, 1]*v2
                    P_e = (E_d*I_d + E_q*I_q
                           + (X_q_dash[idx] - X_d_dash[idx])*I_d*I_q)
                    ddelta = omega
                    domega = (omega_B[idx]/(2.0*H[idx]))*(P_m - P_e - D[idx]*omega)
                    dE_d = ((X_q[idx] - X_q_dash[idx])*I_q - E_d) / T_q0_dash[idx]
                    dE_q = (E_fd - E_q - (X_d[idx] - X_d_dash[idx])*I_d) / T_d0_dash[idx]
                    dx_pss = (omega - x_pss) / T_w[idx]
                    V_pss = K_pss[idx]*x_pss
                    dE_fd = (K_A[idx]*(V_ref[idx] - V_t + V_pss) - E_fd) / T_A[idx]
                    dP_m = (P_m_ref[idx] - P_m - R_gov[idx]*omega) / T_gov[idx]
                    out[off:off+state_size] = (ddelta, domega, dE_d, dE_q,
                                               dE_fd, dP_m, dx_pss, 0.0, 0.0)
                return out
        else:
            # Classic model
            omega_B_val = 2.0 * np.pi * 60.0
            H = np.atleast_1d(params["H"])
            D = np.atleast_1d(params["D"])

            def rhs(t, x, y):
                mag = y[:nb]
                ang = y[nb:]
                out = np.zeros_like(x)
                for idx in range(n_gen):
                    off = idx * state_size
                    delta, omega, E_d, E_q, P_m = x[off], x[off+1], x[off+2], x[off+3], x[off+4]
                    V_t = mag[gen_buses[idx]]
                    theta = ang[gen_buses[idx]]
                    v1 = E_d - V_t * np.sin(delta - theta)
                    v2 = E_q - V_t * np.cos(delta - theta)
                    z = Zinv[idx]
                    I_d = z[0,0]*v1 + z[0,1]*v2
                    I_q = z[1,0]*v1 + z[1,1]*v2
                    P_e = E_d*I_d + E_q*I_q
                    ddelta = omega
                    domega = (omega_B_val/(2.0*H[idx]))*(P_m - P_e - D[idx]*omega)
                    out[off:off+state_size] = (ddelta, domega, E_d, E_q, P_m, V_t, theta)[:state_size]
                return out
        return rhs

    def _rms_powerflow(self, I_emt_D: np.ndarray, I_emt_Q: np.ndarray,
                       G_buf: Optional[np.ndarray] = None,
                       B_buf: Optional[np.ndarray] = None):
        """Build the algebraic power-flow constraint including EMT injections.

        The EMT buses inject known currents ``I_emt_D + j I_emt_Q`` into the
        network.  This modifies the RMS KCL residual::

            g(t,x,y) = I_net(y) - I_gen(x,y) - I_load(y) - I_emt = 0

        where ``I_emt`` is held constant over each macro-step.
        G_buf, B_buf are mutable references so topology events (in-place updates)
        are automatically picked up by the closure.
        """
        # Use mutable external buffers if provided so in-place event updates are seen.
        G = G_buf if G_buf is not None else self.G
        B = B_buf if B_buf is not None else self.B
        nb = self.n_buses
        gen_buses = self.gen_buses
        n_gen = self.n_gen
        Zinv = self.Zinv
        load_P = self.load_P
        load_Q = self.load_Q
        emt_specs = self.emt_specs
        n_emt = self.n_emt
        model = self.generator_model
        state_size = self.state_size

        def g(t, x, y):
            mag = y[:nb]
            ang = y[nb:]
            v_r = mag * np.cos(ang)
            v_i = mag * np.sin(ang)
            i_r = G @ v_r - B @ v_i
            i_i = B @ v_r + G @ v_i

            # Load injection (consuming → negative)
            V_c = mag * np.exp(1j*ang)
            S_load = load_P + 1j*load_Q
            with np.errstate(divide='ignore', invalid='ignore'):
                I_load = np.conj(np.where(mag > 1e-12, S_load/V_c, 0.0))
            ic_r = -I_load.real.copy()
            ic_i = -I_load.imag.copy()

            # Generator injection
            for idx in range(n_gen):
                off = idx * state_size
                delta = x[off]
                E_d, E_q = x[off+2], x[off+3]
                V_t = mag[gen_buses[idx]]
                theta = ang[gen_buses[idx]]
                v1 = E_d - V_t*np.sin(delta - theta)
                v2 = E_q - V_t*np.cos(delta - theta)
                z = Zinv[idx]
                I_d = z[0,0]*v1 + z[0,1]*v2
                I_q = z[1,0]*v1 + z[1,1]*v2
                gamma = delta - np.pi/2.0
                ic_r[gen_buses[idx]] += I_d*np.cos(gamma) - I_q*np.sin(gamma)
                ic_i[gen_buses[idx]] += I_d*np.sin(gamma) + I_q*np.cos(gamma)

            # EMT interface injection (from previous step, Gauss-Jacobi)
            for k, spec in enumerate(emt_specs):
                b = spec.bus_idx
                ic_r[b] += I_emt_D[k]
                ic_i[b] += I_emt_Q[k]

            return np.concatenate([i_r - ic_r, i_i - ic_i])

        return g

    def _solve_initial_powerflow(self, V0_mag: np.ndarray, V0_ang: np.ndarray):
        """Newton-Raphson power flow to get consistent initial algebraic vars."""
        nb = self.n_buses
        y = np.concatenate([V0_mag.copy(), V0_ang.copy()])
        x = self.gen_states0.copy()
        # Use zero EMT injections for initialization
        g = self._rms_powerflow(np.zeros(self.n_emt), np.zeros(self.n_emt))
        for _ in range(50):
            res = g(0.0, x, y)
            if np.max(np.abs(res)) < 1e-10:
                break
            # Numerical Jacobian for Newton step
            eps = 1e-7
            J = np.zeros((2*nb, 2*nb))
            for j in range(2*nb):
                y2 = y.copy()
                y2[j] += eps
                J[:, j] = (g(0.0, x, y2) - res) / eps
            dy = np.linalg.lstsq(J, -res, rcond=None)[0]
            y += dy
        return y[:nb], y[nb:]

    # ── EMT domain ─────────────────────────────────────────────────────────

    @staticmethod
    def _rk4_step(f, t: float, y: np.ndarray, dt: float) -> np.ndarray:
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    def _integrate_emt_component(
        self,
        spec: EMTComponentSpec,
        t_start: float,
        t_end: float,
        y_init: np.ndarray,
        V_mag: float,
        theta: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Integrate one EMT component over [t_start, t_end] at fine time steps.

        The bus voltage phasor ``(V_mag, theta)`` is converted to instantaneous
        abc voltages using the network reference angle ``ω₀·t``.

        Returns
        -------
        t_fine : np.ndarray, shape ``(n_sub+1,)``
        y_fine : np.ndarray, shape ``(n_sub+1, n_states)``
        I_D_fine : np.ndarray, shape ``(n_sub+1,)``
        I_Q_fine : np.ndarray, shape ``(n_sub+1,)``
        V_abc_fine : np.ndarray, shape ``(n_sub+1, 3)``
        """
        n_sub = spec.n_subcycles
        dt = (t_end - t_start) / n_sub
        y = y_init.copy()
        omega_0 = self.omega_0

        t_arr = np.zeros(n_sub + 1)
        y_arr = np.zeros((n_sub + 1, spec.n_states))
        ID_arr = np.zeros(n_sub + 1)
        IQ_arr = np.zeros(n_sub + 1)
        Vabc_arr = np.zeros((n_sub + 1, 3))

        t_arr[0] = t_start
        y_arr[0] = y
        phi = omega_0 * t_start + theta
        Vabc_arr[0] = V_mag * np.array([np.cos(phi),
                                         np.cos(phi - 2*np.pi/3),
                                         np.cos(phi + 2*np.pi/3)])
        ID_arr[0], IQ_arr[0] = spec.current_dq(y, V_mag, theta)

        for s in range(n_sub):
            t_s = t_start + s * dt
            # Wrap dynamics to pass voltage oracle
            def f(t, yy, _V=V_mag, _th=theta):
                return spec.dynamics(t, yy, _V, _th)

            y = self._rk4_step(f, t_s, y, dt)
            t_s1 = t_s + dt
            t_arr[s + 1] = t_s1
            y_arr[s + 1] = y
            phi = omega_0 * t_s1 + theta
            Vabc_arr[s + 1] = V_mag * np.array([np.cos(phi),
                                                  np.cos(phi - 2*np.pi/3),
                                                  np.cos(phi + 2*np.pi/3)])
            ID_arr[s + 1], IQ_arr[s + 1] = spec.current_dq(y, V_mag, theta)

        return t_arr, y_arr, ID_arr, IQ_arr, Vabc_arr

    # ── Main co-simulation loop ─────────────────────────────────────────────

    def run(
        self,
        duration: float,
        dt_rms: float = 5e-3,
        events: Optional[List[dict]] = None,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> "EMTRMSResult":
        """Run the partitioned EMT-RMS co-simulation.

        The algorithm:

        1. **Initialise** both domains from a consistent power-flow solution.
        2. For each macro-step ``[t_k, t_{k+1}]``:
           a. *RMS step* — advance the DAE (generators + network) from
              ``t_k`` to ``t_{k+1}`` using the EMT current injections
              ``I_emt`` from the *previous* step (Gauss-Jacobi lookahead).
           b. *Interface RMS→EMT* — extract the phasor voltage
              ``(V_mag, theta)`` at each EMT bus from the RMS solution.
           c. *EMT step* — integrate each EMT component over
              ``[t_k, t_{k+1}]`` at ``n_subcycles`` micro-steps, using the
              phasor voltage oracle.
           d. *Interface EMT→RMS* — time-average the EMT currents and store
              as ``I_emt`` for the next RMS step.
        3. Concatenate histories and return :class:`EMTRMSResult`.

        Parameters
        ----------
        duration : float
            Total simulation duration [s].
        dt_rms : float, optional
            RMS macro-step size [s] (default 5 ms).
        events : list of dict, optional
            Network topology events.  Each entry must have keys
            ``"time"`` (float), ``"type"`` (str), and event-specific
            parameters.  Supported types: ``"line_outage"``,
            ``"bus_fault"``, ``"step"``.
        rtol, atol : float
            Tolerances for the DAE solver (``scipy.integrate.solve_ivp``).

        Returns
        -------
        EMTRMSResult
        """
        nb = self.n_buses
        n_gen = self.n_gen
        n_emt = self.n_emt
        state_size = self.state_size
        events = events or []

        # ── Initial conditions ────────────────────────────────────────────
        # Use pre-computed y0 if available (from build_assimulo_inputs power flow)
        if self.y0 is not None and len(self.y0) == 2 * nb:
            V0_mag = self.y0[:nb].copy()
            V0_ang = self.y0[nb:].copy()
        else:
            # Extract initial V, theta from generator states (last 2 entries)
            V0_mag = np.ones(nb, dtype=float)
            V0_ang = np.zeros(nb, dtype=float)
            for idx in range(n_gen):
                off = idx * state_size
                v_init = self.gen_states0[off + state_size - 2]
                th_init = self.gen_states0[off + state_size - 1]
                b = self.gen_buses[idx]
                V0_mag[b] = float(v_init)
                V0_ang[b] = float(th_init)
            V0_mag, V0_ang = self._solve_initial_powerflow(V0_mag, V0_ang)

        # Current EMT interface injection (D-Q, per EMT component)
        I_emt_D = np.zeros(n_emt)
        I_emt_Q = np.zeros(n_emt)

        # Current EMT state for each component
        emt_y = [spec.y0.copy() for spec in self.emt_specs]

        # ── Storage ──────────────────────────────────────────────────────
        n_steps = int(np.ceil(duration / dt_rms))
        t_rms_arr = np.zeros(n_steps + 1)
        V_mag_arr = np.zeros((n_steps + 1, nb))
        V_ang_arr = np.zeros((n_steps + 1, nb))
        gen_states_arr = np.zeros((n_steps + 1, n_gen * state_size))

        # Initial RMS storage
        t_rms_arr[0] = 0.0
        V_mag_arr[0] = V0_mag
        V_ang_arr[0] = V0_ang
        gen_states_arr[0] = self.gen_states0

        # EMT fine-grid storage (accumulated over all steps)
        emt_t_list = []
        emt_y_lists = [[] for _ in range(n_emt)]
        emt_ID_lists = [[] for _ in range(n_emt)]
        emt_IQ_lists = [[] for _ in range(n_emt)]
        emt_Vabc_lists = [[] for _ in range(n_emt)]

        iface_ID = np.zeros((n_steps + 1, n_emt))
        iface_IQ = np.zeros((n_steps + 1, n_emt))

        # Current RMS state
        x_curr = self.gen_states0.copy()
        y_curr = np.concatenate([V0_mag, V0_ang])

        # Build event time set
        event_times = sorted(set(ev.get("time", 0.0) for ev in events))

        # Current admittance matrices (will be modified by events)
        G_curr = self.G.copy()
        B_curr = self.B.copy()

        wall_rms = 0.0
        wall_emt = 0.0

        # ── Pre-build RHS / power-flow closures (once, not per-step) ─────
        # Closures capture I_emt_D/Q AND G/B via mutable array references so
        # in-place event updates are automatically visible inside the closures.
        I_emt_D_buf = I_emt_D.copy()
        I_emt_Q_buf = I_emt_Q.copy()
        G_buf = G_curr  # already a copy of self.G
        B_buf = B_curr  # already a copy of self.B
        rhs_fn = self._rms_rhs(I_emt_D_buf, I_emt_Q_buf)
        g_fn   = self._rms_powerflow(I_emt_D_buf, I_emt_Q_buf, G_buf, B_buf)

        # ── Pre-factorize the network Jacobian at the initial op. point ───
        # This eliminates the O(n²) numerical Jacobian at every Newton step.
        # The factored Jacobian is re-used as a fixed-point preconditioner;
        # re-factorization is triggered only after topology events.
        def _build_pf_jacobian(x, y):
            """Numerical Jacobian of g_fn w.r.t. y = [V_mag; V_ang]."""
            g0 = g_fn(0.0, x, y)
            eps = 1e-6
            J = np.empty((2 * nb, 2 * nb))
            for j in range(2 * nb):
                y2 = y.copy()
                y2[j] += eps
                J[:, j] = (g_fn(0.0, x, y2) - g0) / eps
            return J

        J0 = _build_pf_jacobian(x_curr, y_curr)
        lu_piv = scipy.linalg.lu_factor(J0)
        jac_stale = False  # flag to re-factorize after topology events

        # ── Manual RK4 for generator dynamics (no scipy overhead) ─────────
        # Use n_gen_sub internal sub-steps per macro-step to handle stiff
        # AVR/governor dynamics (T_A can be as small as 0.01 s).
        n_gen_sub = 8

        def _rk4_gen(t, x, y, dt):
            """Multi-substep RK4 for the generator ODE with fixed voltages y."""
            h = dt / n_gen_sub
            for s in range(n_gen_sub):
                ts = t + s * h
                f1 = rhs_fn(ts,          x,               y)
                f2 = rhs_fn(ts + h/2,    x + h/2 * f1,   y)
                f3 = rhs_fn(ts + h/2,    x + h/2 * f2,   y)
                f4 = rhs_fn(ts + h,      x + h   * f3,   y)
                x = x + (h / 6.0) * (f1 + 2*f2 + 2*f3 + f4)
            return x

        # ── Time-marching loop ────────────────────────────────────────────
        for step in range(n_steps):
            t_k = step * dt_rms
            t_k1 = min(t_k + dt_rms, duration)
            actual_dt = t_k1 - t_k

            # Apply network events at t_k — update admittance matrices and
            # mark the Jacobian as stale so it is re-factorized next NR call.
            for ev in events:
                if abs(ev["time"] - t_k) < 1e-9:
                    _apply_event(ev, G_curr, B_curr)
                    jac_stale = True

            # ── RMS step: integrate DAE from t_k to t_{k+1} ─────────────
            t0_rms = time.perf_counter()

            # Step 1: integrate generator dynamics with RK4
            x_new = _rk4_gen(t_k, x_curr, y_curr, actual_dt)

            # Step 2: Newton-Raphson power flow for bus voltages.
            # Re-factorize if the topology changed.
            if jac_stale:
                J0 = _build_pf_jacobian(x_new, y_curr)
                lu_piv = scipy.linalg.lu_factor(J0)
                jac_stale = False

            y_new = y_curr.copy()
            for _ in range(5):          # warm-started: converges in 2-3 iters
                res = g_fn(t_k1, x_new, y_new)
                if np.max(np.abs(res)) < 1e-9:
                    break
                dy = scipy.linalg.lu_solve(lu_piv, -res)
                y_new += dy

            x_curr = x_new
            y_curr = y_new
            wall_rms += time.perf_counter() - t0_rms

            V_mag_new = y_new[:nb]
            V_ang_new = y_new[nb:]

            # Store RMS results
            t_rms_arr[step + 1] = t_k1
            V_mag_arr[step + 1] = V_mag_new
            V_ang_arr[step + 1] = V_ang_new
            gen_states_arr[step + 1] = x_new

            # ── EMT step: integrate each EMT component ────────────────────
            t0_emt = time.perf_counter()

            # Clear step-level fine-grid time list (only first step)
            step_t_lists = []
            new_I_emt_D = np.zeros(n_emt)
            new_I_emt_Q = np.zeros(n_emt)

            for k_emt, spec in enumerate(self.emt_specs):
                b = spec.bus_idx
                # Use voltage at t_{k+1} (just computed by RMS)
                V_mag_b = float(V_mag_new[b])
                theta_b = float(V_ang_new[b])

                t_fine, y_fine, ID_fine, IQ_fine, Vabc_fine = \
                    self._integrate_emt_component(
                        spec, t_k, t_k1, emt_y[k_emt],
                        V_mag_b, theta_b,
                    )

                # Update EMT state
                emt_y[k_emt] = y_fine[-1]

                # Time-average currents for interface (EMT → RMS)
                new_I_emt_D[k_emt] = float(np.mean(ID_fine))
                new_I_emt_Q[k_emt] = float(np.mean(IQ_fine))

                # Accumulate fine-grid history (skip first point on steps > 0 to avoid duplicates)
                start_idx = 1 if step > 0 else 0
                # Only record time from first EMT component (all share the same time grid)
                if k_emt == 0:
                    if step == 0:
                        emt_t_list.append(t_fine)
                    else:
                        emt_t_list.append(t_fine[1:])
                emt_y_lists[k_emt].append(y_fine[start_idx:])
                emt_ID_lists[k_emt].append(ID_fine[start_idx:])
                emt_IQ_lists[k_emt].append(IQ_fine[start_idx:])
                emt_Vabc_lists[k_emt].append(Vabc_fine[start_idx:])

            # Update interface (one-step lookahead)
            # In-place update so the pre-built g_fn closure sees new values
            I_emt_D_buf[:] = new_I_emt_D
            I_emt_Q_buf[:] = new_I_emt_Q
            I_emt_D = new_I_emt_D
            I_emt_Q = new_I_emt_Q

            iface_ID[step + 1] = I_emt_D
            iface_IQ[step + 1] = I_emt_Q

            wall_emt += time.perf_counter() - t0_emt

        # ── Concatenate EMT histories ──────────────────────────────────────
        t_emt = np.concatenate(emt_t_list) if emt_t_list else np.array([0.0])
        emt_states = []
        emt_ID_out = []
        emt_IQ_out = []
        emt_Vabc_out = []
        for k in range(n_emt):
            emt_states.append(np.concatenate(emt_y_lists[k], axis=0) if emt_y_lists[k] else np.zeros((1, self.emt_specs[k].n_states)))
            emt_ID_out.append(np.concatenate(emt_ID_lists[k]) if emt_ID_lists[k] else np.zeros(1))
            emt_IQ_out.append(np.concatenate(emt_IQ_lists[k]) if emt_IQ_lists[k] else np.zeros(1))
            emt_Vabc_out.append(np.concatenate(emt_Vabc_lists[k], axis=0) if emt_Vabc_lists[k] else np.zeros((1, 3)))

        return EMTRMSResult(
            t_rms=t_rms_arr,
            V_mag_rms=V_mag_arr,
            V_ang_rms=V_ang_arr,
            gen_states=gen_states_arr,
            t_emt=t_emt,
            emt_states=emt_states,
            emt_I_D=emt_ID_out,
            emt_I_Q=emt_IQ_out,
            emt_V_abc=emt_Vabc_out,
            interface_I_D=iface_ID,
            interface_I_Q=iface_IQ,
            wall_time_rms=wall_rms,
            wall_time_emt=wall_emt,
        )


# ── Event application ─────────────────────────────────────────────────────────

def _apply_event(ev: dict, G: np.ndarray, B: np.ndarray):
    """Modify admittance matrices in-place for a network event."""
    ev_type = ev.get("type", "")
    if ev_type == "bus_fault":
        b = int(ev["bus"])
        g_f = float(ev.get("g_fault", 0.0))
        b_f = float(ev.get("b_fault", 0.0))
        G[b, b] += g_f
        B[b, b] += b_f
    elif ev_type == "bus_fault_clear":
        b = int(ev["bus"])
        g_f = float(ev.get("g_fault", 0.0))
        b_f = float(ev.get("b_fault", 0.0))
        G[b, b] -= g_f
        B[b, b] -= b_f
    elif ev_type == "line_outage":
        bi = int(ev["bus_i"])
        bj = int(ev["bus_j"])
        # Read off-diagonal elements (line admittance)
        g_line = -G[bi, bj]
        b_line = -B[bi, bj]
        # Remove the line
        G[bi, bj] = 0.0
        G[bj, bi] = 0.0
        B[bi, bj] = 0.0
        B[bj, bi] = 0.0
        G[bi, bi] -= g_line
        G[bj, bj] -= g_line
        B[bi, bi] -= b_line
        B[bj, bj] -= b_line
    elif ev_type == "step":
        # Mechanical power step — modify generator state
        # (handled via external state update, not admittance)
        pass


# ── Helper: first-order current-source inverter model ───────────────────────

def make_simple_inverter_spec(
    bus_idx: int,
    P_pu: float,
    Q_pu: float,
    V_bus: float,
    theta_bus: float,
    tau: float = 1e-3,
    n_subcycles: int = 20,
    omega_0: float = 2.0 * np.pi * 60.0,
    label: str = "Inverter (1st-order)",
) -> EMTComponentSpec:
    """First-order closed-loop inverter model for EMT-RMS cosimulation.

    Models the inverter as a controlled current source with first-order
    lag dynamics representing the closed-loop current controller bandwidth:

        dI_D/dt = (I_D_ref - I_D) / tau
        dI_Q/dt = (I_Q_ref - I_Q) / tau

    where I_D_ref, I_Q_ref are the d/q current set-points (in network
    D-Q frame) that maintain P = P_pu, Q = Q_pu at the initial bus voltage.

    The state vector is [I_D, I_Q] (2 states).

    Eigenvalues are {-1/tau, -1/tau} — very stable for any explicit
    integrator with step size dt << tau.

    Parameters
    ----------
    bus_idx : int
        Reduced-network bus index.
    P_pu, Q_pu : float
        Steady-state active/reactive power injection [pu].
    V_bus, theta_bus : float
        Initial bus voltage magnitude and angle.
    tau : float
        First-order time constant of the current controller [s].
        Typical range: 0.5 ms – 5 ms.
    n_subcycles : int
        EMT micro-steps per RMS macro-step.
    omega_0 : float
        Network angular frequency [rad/s] (unused in dynamics, kept for API compat.).
    label : str
        Display label.
    """
    V_safe = max(V_bus, 1e-6)
    # Steady-state D-Q current set-points (network frame at theta_bus)
    # I_complex = conj(S/V) = conj((P+jQ)/(V*exp(j*theta)))
    I_mag = np.sqrt(P_pu**2 + Q_pu**2) / V_safe
    I_angle = np.arctan2(Q_pu, P_pu) - theta_bus   # angle in network frame
    I_D_ref = float(P_pu / V_safe * np.cos(theta_bus) + Q_pu / V_safe * np.sin(theta_bus))
    I_Q_ref = float(P_pu / V_safe * np.sin(theta_bus) - Q_pu / V_safe * np.cos(theta_bus))

    y0 = np.array([I_D_ref, I_Q_ref], dtype=float)
    _tau = float(tau)
    _I_D_ref = I_D_ref
    _I_Q_ref = I_Q_ref

    def dynamics_np(t, y, V_mag, theta):
        """First-order lag toward current setpoints."""
        I_D, I_Q = y[0], y[1]
        dI_D = (_I_D_ref - I_D) / _tau
        dI_Q = (_I_Q_ref - I_Q) / _tau
        return np.array([dI_D, dI_Q], dtype=float)

    def current_dq_np(y, V_mag, theta):
        """Current is already in network D-Q frame."""
        return float(y[0]), float(y[1])

    return EMTComponentSpec(
        bus_idx=bus_idx,
        dynamics=dynamics_np,
        current_dq=current_dq_np,
        n_states=2,
        y0=y0,
        n_subcycles=n_subcycles,
        label=label,
    )


# ── Helper: build EMTComponentSpec from an EMT inverter ─────────────────────

def make_gfl_inverter_spec(
    bus_idx: int,
    params: dict,
    P_pu: float,
    Q_pu: float,
    V_bus: float,
    theta_bus: float,
    n_subcycles: int = 20,
    omega_0: float = 2.0 * np.pi * 60.0,
    label: str = "GFL Inverter",
) -> EMTComponentSpec:
    """Build an :class:`EMTComponentSpec` for a GFL inverter (LCL filter).

    Uses the EMT dynamics from :func:`~.components.equations.inverter_emt_dynamics`
    expressed as a NumPy-compatible function suitable for the RK4 integrator.

    Parameters
    ----------
    bus_idx : int
        Reduced-network bus index.
    params : dict
        Inverter parameters (same as :func:`emt_inverter_gfl`).
    P_pu, Q_pu : float
        Steady-state active/reactive power injection [pu].
    V_bus, theta_bus : float
        Initial bus voltage magnitude and angle.
    n_subcycles : int
        Number of EMT subcycles per RMS macro-step.
    omega_0 : float
        Network angular frequency [rad/s].
    label : str
        Display label.
    """
    import jax.numpy as jnp
    from ..components.equations import inverter_emt_dynamics
    from ..components.inverter import inverter_gfl_lcl_steady_state

    L1 = params["L1"]
    R1 = params["R1"]
    L2 = params["L2"]
    R2 = params["R2"]
    C = params["C"]
    R_c = params.get("R_c", 0.0)
    G_c = 0.0 if R_c <= 0.0 else 1.0 / R_c
    Kp_i = params["Kp_i"]
    Ki_i = params["Ki_i"]
    Kp_pll = params["Kp_pll"]
    Ki_pll = params["Ki_pll"]
    f_base = params.get("f_base", 60.0)
    omega_base = 2.0 * np.pi * f_base
    Id_ref = params.get("Id_ref", P_pu / max(V_bus, 1e-6))
    Iq_ref = params.get("Iq_ref", -Q_pu / max(V_bus, 1e-6))
    omega_dev_max = params.get("omega_deviation_max", 0.15)
    Vmax_pu = params.get("Vmax_pu", 1.2)
    Imax_pu = params.get("Imax_pu", 1.2)
    K_ad = params.get("K_ad", 0.0)

    # Steady-state initial conditions
    y0_jax, _ = inverter_gfl_lcl_steady_state(P_pu, Q_pu, V_bus, theta_bus, params)
    y0 = np.array(y0_jax, dtype=float)

    def dynamics_np(t, y, V_mag, theta):
        """NumPy wrapper for JAX EMT dynamics."""
        y_jax = jnp.asarray(y, dtype=jnp.float64)
        # Override stored V, theta in state with oracle values
        y_upd = y_jax.at[-2].set(V_mag).at[-1].set(theta)
        dydt = inverter_emt_dynamics(
            y_upd, V_mag,
            L1, R1, L2, R2, C, G_c,
            Kp_i, Ki_i, Kp_pll, Ki_pll,
            omega_base, Id_ref, Iq_ref, omega_dev_max,
            Vmax_pu, Imax_pu, K_ad,
        )
        return np.array(dydt, dtype=float)

    def current_dq_np(y, V_mag, theta):
        """Network-frame (D-Q) current injection from inverter state."""
        # i2_d, i2_q are state indices 2, 3; delta_pll is index 8
        i2_d = y[2]
        i2_q = y[3]
        delta_pll = y[8]
        # Transform to network D-Q frame
        gamma = theta + delta_pll
        I_D = i2_d * np.cos(gamma) - i2_q * np.sin(gamma)
        I_Q = i2_d * np.sin(gamma) + i2_q * np.cos(gamma)
        return float(I_D), float(I_Q)

    return EMTComponentSpec(
        bus_idx=bus_idx,
        dynamics=dynamics_np,
        current_dq=current_dq_np,
        n_states=12,
        y0=y0,
        n_subcycles=n_subcycles,
        label=label,
    )
