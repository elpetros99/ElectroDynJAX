# ElectroDynJax — Analytical Description of Benchmark Figures

This document explains, figure by figure, the governing equations, physical phenomena,
and numerical methods underlying each plot produced by the benchmark suite.

---

## Governing equations (reference)

All simulations solve the power-system DAE:

$$\dot{x} = f(x, y, t, p), \qquad 0 = g(x, y, t, p)$$

where $x$ are differential states (generator angles, speeds, flux linkages, controller
states), $y$ are algebraic states (bus voltage magnitudes $|V_i|$ and angles $\theta_i$),
and $p$ are parameters (loads, droop gains, fault admittances).

The algebraic constraint is the nodal power balance (KCL in rectangular form):

$$I_{\mathrm{net},i}(y) \;=\; I_{\mathrm{gen},i}(x,y) \;+\; I_{\mathrm{load},i}(y) \;+\; I_{\mathrm{EMT},i}$$

with $I_{\mathrm{net}} = (G + jB)\,V$ from the network admittance matrix.

---

## Figures 1–5 — IEEE 9-Bus Core Benchmarks
**Script:** `benchmarks/publication_benchmark.py`

---

### Figure 1 — Voltage Traces: Integrator × Coupling Strategy

**File:** `fig1_voltage_traces_comparison.pdf`

**What is shown.** Bus voltage magnitudes $|V_i(t)|$ (p.u.) and angles $\theta_i(t)$ (deg)
at three buses of the IEEE 9-bus test case, following a mechanical power step on generator 1
($\Delta P_m = +0.3$ p.u. at $t = 0.5$ s). Six solver configurations are overlaid.

**Equations.** The generator transient model (4th-order Anderson-Fouad):

$$\dot{\delta}_i = \omega_i$$

$$\dot{\omega}_i = \frac{\omega_B}{2H_i}\bigl(P_{m,i} - P_{e,i} - D_i\,\omega_i\bigr)$$

$$\dot{E}_{d,i}' = \frac{1}{T_{q0,i}'}\bigl[(X_{q,i}-X_{q,i}')I_{q,i} - E_{d,i}'\bigr]$$

$$\dot{E}_{q,i}' = \frac{1}{T_{d0,i}'}\bigl[E_{fd,i} - E_{q,i}' - (X_{d,i}-X_{d,i}')I_{d,i}\bigr]$$

with electrical power $P_{e,i} = E_{d,i}'I_{d,i} + E_{q,i}'I_{q,i} + (X_{q,i}'-X_{d,i}')I_{d,i}I_{q,i}$.

The stator currents are obtained by inverting the voltage-behind-reactance equation:

$$\begin{bmatrix} I_{d,i} \\ I_{q,i} \end{bmatrix}
= \begin{bmatrix} R_{s,i} & -X_{q,i}' \\ X_{d,i}' & R_{s,i} \end{bmatrix}^{-1}
\begin{bmatrix} E_{d,i}' - V_{t,i}\sin(\delta_i-\theta_i) \\ E_{q,i}' - V_{t,i}\cos(\delta_i-\theta_i) \end{bmatrix}$$

**Numerical methods compared.**

| Label | ODE integrator | Coupling |
|---|---|---|
| RK4-MR | 4th-order Runge-Kutta | Multirate (1–8 sub-steps per bus) |
| RK4-PC | 4th-order Runge-Kutta | Predictor-corrector |
| SDIRK2-MR | 2nd-order Singly-Diag. Implicit RK | Multirate |
| SDIRK2-PC | SDIRK2 | Predictor-corrector |
| IMEX-ARK3-MR | 3rd-order IMEX | Multirate |
| IMEX-ARK3-PC | 3rd-order IMEX | Predictor-corrector |

The multirate strategy assigns each component a local time step $h_i = H/n_i$ where
$H$ is the network macro-step and $n_i \in \{1,\ldots,8\}$ is chosen heuristically from
the component's fastest eigenvalue. The predictor-corrector strategy iterates
$g(x^{(k+1)}, y^{(k+1)}) = 0$ twice per macro-step.

**What to look for.** All six configurations should overlay almost exactly — deviations
reveal integrator-induced damping errors. The mechanical step excites the inter-machine
swing mode at roughly $\omega_{sw} \approx 2\pi \cdot (1\text{–}3)$ Hz.

---

### Figure 2 — JIT Compilation and Execution Time

**File:** `fig2_timing_comparison.pdf`

**What is shown.** Two bar charts: (a) time for XLA JIT to compile the scan kernel
(one-time cost), (b) wall-clock execution time for one full simulation run after JIT.

**Analytical basis.** All integrators are expressed as `jax.lax.scan` over time steps.
The compiled kernel is a single XLA HLO program with no Python overhead at runtime.

Compile time scales roughly as $O(n_{\rm ops} \cdot n_{\rm steps})$ where $n_{\rm ops}$
is the operation count per step (SDIRK2 and IMEX-ARK3 use Newton inner loops, increasing
$n_{\rm ops}$). Execute time scales as $O(n_{\rm steps})$ for all methods since all
operations are vectorised.

IMEX-ARK3 compile times are longest because the IMEX splitting introduces additional
sub-stage operations: stiff components (AVR, fast controls) are treated implicitly via
inner Newton while slow components (swing, EMF) are explicit.

---

### Figure 3 — True Partitioned EMT-RMS Co-Simulation (Gauss-Jacobi)

**File:** `fig3_rms_emt_cosim.pdf`

**What is shown.** Three panels from the Gauss-Jacobi partitioned co-simulation of
IEEE 9-bus with one first-order inverter in the EMT domain:

- **(a)** RMS bus voltage magnitudes $|V_i(t)|$ from the partitioned cosim vs the
  monolithic RPNN (JAX) reference.
- **(b)** D/Q-axis current exchange at the RMS–EMT interface: EMT fine-step values
  $I_D(t), I_Q(t)$ and their macro-step averages $\bar{I}_D, \bar{I}_Q$ passed to RMS.
- **(c)** Phasor envelope $\pm|V_{bus}|$ (RMS) versus instantaneous three-phase voltage
  $v_a(t), v_b(t), v_c(t)$ (EMT) reconstructed from the held phasor.

**Gauss-Jacobi coupling protocol.**

Each macro-step $[t_k, t_{k+1}]$ of width $H$:

1. **RMS step:** solve the DAE using voltages $\bar{I}_{\mathrm{EMT}}^{(k)}$ from the
   previous EMT step as a fixed current source.
2. **EMT step:** integrate the inverter ODE with $n_{\rm sub}$ micro-steps $h = H/n_{\rm sub}$,
   holding the RMS voltage $V_k$ from step 1. Record $I_D(t), I_Q(t)$.
3. **Interface exchange:** $\bar{I}_D^{(k+1)} = \frac{1}{n_{\rm sub}}\sum_s I_D(t_k + sh)$
   (time average of EMT fine-step currents).

The coupling error is $O(H)$ — the Gauss-Jacobi lag — and can be reduced by subcycling.

**Instantaneous abc reconstruction.** The RMS domain supplies a phasor $V_i e^{j\theta_i}$.
The EMT domain reconstructs:

$$v_a(t) = |V_i|\cos(\omega_0 t + \theta_i), \quad v_b = v_a\big|_{-2\pi/3}, \quad v_c = v_a\big|_{+2\pi/3}$$

This is the information boundary: the RMS domain cannot resolve sub-cycle dynamics;
the EMT domain captures them at micro-step resolution.

**First-order inverter model (EMT states $[I_D, I_Q]$):**

$$\dot{I}_D = \frac{I_D^{\rm ref} - I_D}{\tau}, \qquad \dot{I}_Q = \frac{I_Q^{\rm ref} - I_Q}{\tau}$$

with set-points derived from the target power injection $P, Q$ at bus voltage $V_i\angle\theta_i$:

$$I_D^{\rm ref} = \frac{P\cos\theta_i + Q\sin\theta_i}{|V_i|}, \qquad I_Q^{\rm ref} = \frac{P\sin\theta_i - Q\cos\theta_i}{|V_i|}$$

Eigenvalues: $\{-1/\tau, -1/\tau\}$ — unconditionally stable for any explicit integrator
with $h \ll \tau$. Typically $\tau = 1$ ms, $h = 0.25$ ms.

---

### Figure 4 — Accuracy vs Assimulo IDA

**File:** `fig4_accuracy_comparison.pdf`

**What is shown.** Point-wise voltage magnitude error $|\Delta V_i(t)| = |V_i^{\rm RPNN}(t) - V_i^{\rm IDA}(t)|$
and angle error $|\Delta\theta_i(t)|$ for the best-performing integrator configuration,
compared to the Assimulo IDA (BDF) reference at `atol = rtol = 1e-6`.

**Analytical basis.** Global truncation error for an explicit RK4 integrator is $O(h^4)$
per step, accumulating as $O(h^4 \cdot T/h) = O(h^3 T)$ over the simulation horizon $T$.
For $h = 5$ ms and typical problem stiffness, the expected error is $\sim 10^{-5}$ p.u.,
consistent with measured MAE $\approx 10^{-5}$ p.u. across Cases 9/14/30/118.

The IDA solver uses backward differentiation formulae (BDF) of order 1–5 with adaptive
step-size and error control — it is treated as the ground truth.

---

### Figure 5 — EMT Inverter Transient Dynamics

**File:** `fig5_emt_inverter_transients.pdf`

**What is shown.** Time traces of the first-order inverter's internal states during the
co-simulation: (a) D/Q-axis current components, (b) a second current channel,
(c) bus voltage or capacitor voltage, (d) PLL angle, (e) terminal voltage,
(f) instantaneous active and reactive power.

**Analytical basis.** Power injection at each macro-step:

$$P(t) = |V_{bus}| \cdot I_D(t), \qquad Q(t) = -|V_{bus}| \cdot I_Q(t)$$

(valid when the voltage phasor is aligned with the D-axis, i.e., $\theta \approx 0$;
for general $\theta$ the D/Q frame rotates with the bus angle).

The first-order exponential response to a step in bus voltage:
$I_D(t) = I_D^{\rm ref} + (I_D(0) - I_D^{\rm ref})e^{-t/\tau}$, settling in $\sim 5\tau$.

---

## Figures 6–8 — IEEE 118-Bus Scalability
**Script:** `benchmarks/bench_118bus_integrators.py`

---

### Figure 6 — 118-Bus Integrator Comparison

**File:** `fig6_118bus_integrator_comparison.pdf`

**What is shown.** Three panels: (a) JIT compilation time, (b) execution time (median),
(c) voltage accuracy vs Assimulo IDA — all for three integrators (RK4, SDIRK2, IMEX-ARK3)
on the full IEEE 118-bus network.

**Analytical basis.** The 118-bus network has $n_b = 118$ buses and $\sim 54$ generators.
The Newton solve at each time step inverts an $n_b \times n_b$ admittance Jacobian. With
the pre-factorised LU decomposition (computed once per topology), each Newton iteration
costs $O(n_b^2)$ per forward/backward substitution and $O(n_b^3)$ for the factorisation.

The SDIRK2 integrator requires one additional Newton solve per step (for the implicit
stage), approximately doubling the per-step cost relative to RK4. IMEX-ARK3 solves
implicitly only for the stiff subsystem (AVR, fast controls), keeping the majority of
the system explicit — its execution time falls between RK4 and full SDIRK2.

Compilation time grows with network size because XLA must specialise the kernel for the
specific matrix sizes, requiring more LLVM optimisation passes.

---

### Figure 7 — 118-Bus Voltage Traces

**File:** `fig7_118bus_voltage_traces.pdf`

**What is shown.** Voltage magnitude $|V_i(t)|$ and angle $\theta_i(t)$ at six
representative buses of the 118-bus system following a multi-event scenario (line
outages, load steps, bus faults with subsequent clearing).

**What to look for.** With 54 generators and a large meshed network, multiple
inter-area swing modes are excited simultaneously. The voltage waveforms show
superposition of several modal frequencies. Stable recovery indicates the operating
point is within the transient stability region.

---

### Figure 8 — 118-Bus Error Evolution

**File:** `fig8_118bus_error_evolution.pdf`

**What is shown.** Mean and maximum voltage magnitude error $|\Delta V_i(t)|$ vs
Assimulo IDA, averaged and maximised over all 118 buses, as a function of time.

**Analytical basis.** Error accumulation is event-driven: each discontinuity (fault-on,
fault-clear, line outage) introduces a local error from the jump-state inconsistency.
Between events, error grows at the integrator's order rate. The step-function shape of
the error curve confirms that dominant contributions come from event boundaries, not
from smooth-interval integration.

The mean error $\sim 10^{-5}$ p.u. demonstrates that RPNN scales to large networks
without accuracy degradation relative to the 9-bus case.

---

## Figures 9–12 — IEEE 30-Bus EMT-RMS Benchmark
**Script:** `benchmarks/bench_case30_emt_rms.py`

---

### Figure 9 — Case-30 RMS Voltage Traces

**File:** `fig9_case30_voltage_traces.pdf`

**What is shown.** Voltage magnitudes $|V_i(t)|$ and angles $\theta_i(t)$ at all
buses of the reduced IEEE 30-bus network (24 buses after Kron reduction of passive
buses) under two sequential events: a bus fault at $t = 0.5$ s and clearance at
$t = 0.65$ s.

**Analytical basis.** The 30-bus network has 6 generators and a more complex
multi-area topology than Case 9, exciting multiple inter-area modes with distinct
frequencies. The voltage nadir (minimum during fault) and recovery time are the
primary stability metrics. With 6 generators, the system has 5 independent swing
modes. The post-fault oscillations show multimodal beating characteristic of
weakly-coupled areas.

The bus fault at bus $b$ is modelled as adding a shunt conductance:
$G_{bb} \leftarrow G_{bb} + g_{\rm fault}$, which creates a large real-power sink
and depresses the local voltage. After clearing, the network returns to its original
topology.

---

### Figure 10 — EMT-RMS Interface: Phasor Envelope vs Instantaneous Waveform

**File:** `fig10_emt_rms_interface.pdf`

**What is shown.** Five panels illustrating the information exchange at the RMS–EMT
boundary in the 30-bus cosimulation:

- **(a)** Phasor envelope $\pm|V_{\rm bus}|$ (blue fill) overlaid with instantaneous
  $v_a(t), v_b(t), v_c(t)$ (EMT domain, high-frequency resolution).
- **(b/c)** D/Q-axis current: EMT fine-step vs macro-averaged interface value.
- **(d)** RMS bus voltage over the full 3-second window.
- **(e)** EMT current magnitude $|I(t)| = \sqrt{I_D^2 + I_Q^2}$ vs macro-average.

**Key analytical distinction.** The RMS phasor $V_i e^{j\theta_i}$ is a slowly-varying
complex amplitude. Its envelope $\pm|V_i|$ bounds the instantaneous sinusoidal waveform
at the fundamental frequency $\omega_0 = 2\pi \cdot 60$ rad/s. The EMT domain resolves
sub-cycle dynamics (harmonics, transients within one cycle), which the RMS domain cannot
represent. The macro-step average:

$$\bar{I}_D^{(k)} = \frac{1}{n_{\rm sub}}\sum_{s=0}^{n_{\rm sub}-1} I_D(t_k + sh)$$

is the quantity communicated across the interface, averaging over the sub-cycle variation
to produce a phasor-equivalent injection.

---

### Figure 11 — Case-9 vs Case-30 Comparison

**File:** `fig11_case9_vs_case30.pdf`

**What is shown.** Six-panel side-by-side comparison:

- **(a/b)** All-bus voltage traces for Case 9 (6 buses) and Case 30 (24 buses).
- **(c)** Voltage spread: $\min_i|V_i|$, mean $|V_i|$, $\max_i|V_i|$ over time.
- **(d)** Generator rotor angles $\delta_i(t)$ — Case 30 has more generators and
  wider angular spread.
- **(e)** Generator speed deviations $\omega_i(t)$ — inertia-weighted swing response.
- **(f)** Wall-clock CPU times (bar chart).

**Analytical basis.** Voltage spread $\max_i|V_i| - \min_i|V_i|$ is a network-level
stress indicator: larger spread indicates weaker connectivity (higher effective reactances
between buses). Case 30 has lower X/R ratios and more radial sub-networks, leading to
higher voltage gradients during disturbances.

The swing equation in per unit: $\dot\omega_i = \frac{\omega_B}{2H_i}(P_{m,i} - P_{e,i} - D_i\omega_i)$.
Case 30 generators have heterogeneous inertia constants $H_i$; lighter generators
($H_i \approx 2$ s) show larger speed excursions than heavy generators ($H_i \approx 6$ s).

---

### Figure 12 — Inverter Current-Source Dynamics

**File:** `fig12_case30_inverter_dynamics.pdf`

**What is shown.** Six panels for one of the two Case-30 inverters (first-order model):

- **(a/b)** $I_D(t)$ and $I_Q(t)$: EMT fine-step state vs RMS macro-average (step plot).
- **(c)** Current magnitude $|I(t)|$.
- **(d)** RMS bus voltage at the inverter terminal.
- **(e/f)** Active and reactive power injection at each macro-step:
  $P_k = |V_k|\bar{I}_{D,k}$, $Q_k = -|V_k|\bar{I}_{Q,k}$.

**What to look for.** During pre-fault ($t < 0.5$ s), $I_D \approx I_D^{\rm ref}$
and $I_Q \approx 0$ — the inverter operates at unity power factor. During the fault,
the bus voltage drops; because the current set-point is fixed, the injected power
$P = |V|\bar{I}_D$ drops proportionally. After fault clearing, the inverter immediately
resumes normal injection (no recovery dynamics in the current-source model, consistent
with the $O(1/\tau)$ bandwidth being much faster than the RMS macro-step).

---

## Figures 13–16 — Gradient-Based Bifurcation Analysis
**Script:** `benchmarks/bench_bifurcation_gradients.py`
**Physics:** Saddle-node bifurcation (voltage collapse), trajectory sensitivity (Hiskens & Pai, 2000)

---

### Figure 13 — P-V Nose Curve and JAX Gradient

**File:** `fig13_pv_curve_gradient.pdf`

**What is shown.** Two vertically stacked panels for IEEE Case 9 with all loads
scaled by $\lambda$:

- **(a)** P-V curve: steady-state bus voltage $|V_i(\lambda)|$ for all buses, with
  $V_{\min}(\lambda)$ highlighted. The nose point $\lambda_{\rm crit}$ is marked.
- **(b)** JAX-computed gradient magnitude $|\partial V_{\min}/\partial\lambda|$
  versus $\lambda$, clipped for display at large values near the nose.

**Governing equations.** The power-flow equations form the algebraic constraint:

$$g(y; \lambda) = 0, \qquad g_i = I_{\mathrm{net},i}(y) - I_{\mathrm{gen},i}(y) + \lambda\,I_{\mathrm{load},i}^{(0)}$$

The solution branch $y^*(\lambda) = g^{-1}(0;\lambda)$ is a smooth curve until the
nose point where the Jacobian $J = \partial g/\partial y$ becomes singular.

**Gradient via implicit function theorem.** Differentiating $g(y^*(\lambda);\lambda) = 0$:

$$\frac{\partial g}{\partial y}\frac{\partial y^*}{\partial\lambda} + \frac{\partial g}{\partial\lambda} = 0
\qquad\Rightarrow\qquad
\frac{\partial y^*}{\partial\lambda} = -\left(\frac{\partial g}{\partial y}\right)^{-1}\frac{\partial g}{\partial\lambda}$$

At the saddle-node bifurcation $\det(\partial g/\partial y) = 0$, so
$\|\partial y^*/\partial\lambda\| \to \infty$.

**JAX implementation.** `solve_pf(λ)` unrolls 30 Newton steps via `jax.lax.scan`.
`jax.grad(min_voltage)(λ)` differentiates through all 30 iterations; XLA traces the
full computation graph and applies the chain rule automatically. The result is
numerically equivalent to the IFT formula above, computed in one reverse-mode pass.

**Key result.** $|\partial V_{\min}/\partial\lambda|$: 0.20 at $\lambda=1$, diverging
to $\sim 10^{25}$ near $\lambda_{\rm crit} = 1.483$. This is the automatic
bifurcation detection criterion.

---

### Figure 14 — Power Flow Jacobian Singular Values

**File:** `fig14_jacobian_eigenvalues.pdf`

**What is shown.** Two panels:

- **(a)** Smallest singular value $\sigma_{\min}(J(\lambda))$ of the power-flow
  Jacobian $J = \partial g/\partial y$ on a log scale vs $\lambda$.
- **(b)** $V_{\min}(\lambda)$ with the region near the nose highlighted in red.

**Analytical basis.** The power-flow Jacobian in polar coordinates is:

$$J = \begin{bmatrix} \partial P/\partial\theta & \partial P/\partial V \\ \partial Q/\partial\theta & \partial Q/\partial V \end{bmatrix}$$

with elements:

$$\frac{\partial P_i}{\partial\theta_j} = -V_iV_j(G_{ij}\sin\theta_{ij} - B_{ij}\cos\theta_{ij}), \quad i \neq j$$

$$\frac{\partial P_i}{\partial\theta_i} = -Q_i - B_{ii}V_i^2$$

A saddle-node bifurcation occurs precisely when $\det(J) = 0$, equivalently when
$\sigma_{\min}(J) = 0$. The singular value decomposition is computed via
`jax.jacobian(pf_jacobian)(λ)` followed by `jnp.linalg.svd`.

**Key result.** $\sigma_{\min}$: 1.01 at $\lambda=1$, 0.54 at $0.90\lambda_{\rm crit}$,
approaching 0 at $\lambda_{\rm crit}$. This confirms the saddle-node character:
the Jacobian loses rank at exactly the nose point.

---

### Figure 15 — Critical Slowing Down: Voltage Recovery After Fault

**File:** `fig15_voltage_trajectories.pdf`

**What is shown.** Two panels with overlaid voltage traces for 5 load levels
$\lambda \in \{0.55, 0.67, 0.78, 0.87, 0.94\} \times \lambda_{\rm crit}$:

- **(a)** $V_{\min}(t)$ across all buses.
- **(b)** Load bus voltage $|V_{\rm load}(t)|$ with inset zooming into the
  post-fault recovery window $t \in [0.35, 1.0]$ s.

A 3-phase bus fault (shunt conductance $g_{\rm fault} = 5$ p.u.) is applied at
$t = 0.20$ s and cleared at $t = 0.35$ s (150 ms clearing time).

**Physical mechanism: critical slowing down.** Near a saddle-node bifurcation, the
dominant eigenvalue of the linearised system:

$$\mu_1(\lambda) \approx -(\lambda_{\rm crit} - \lambda) \cdot C$$

for some system-dependent constant $C > 0$, approaches zero as $\lambda \to \lambda_{\rm crit}$.
The corresponding relaxation time $\tau_1 = 1/|\mu_1| \to \infty$: the system becomes
arbitrarily slow to return to equilibrium after a disturbance.

Concretely, the post-fault voltage recovery follows approximately:

$$|V(t)| \approx |V^*(\lambda)| - \Delta V_0 \cdot e^{\mu_1 t}$$

where $\Delta V_0$ is the voltage depression at fault clearance and $\mu_1(\lambda) < 0$.
As $\lambda \to \lambda_{\rm crit}$: $|\mu_1| \to 0$, so recovery takes longer
— exactly the "critical slowing down" visible in the figure.

At the two highest load levels ($\lambda = 0.87\lambda_{\rm crit}$ and
$\lambda = 0.94\lambda_{\rm crit}$), the fault is severe enough that the system
loses transient stability (voltage collapses rather than recovering) — the simulation
diverges, which is itself a physical result confirming proximity to the bifurcation.

---

### Figure 16 — Trajectory Sensitivity $\partial V(t)/\partial\lambda$

**File:** `fig16_trajectory_sensitivity.pdf`

**What is shown.** Four panels at $\lambda = 0.72\lambda_{\rm crit} \approx 1.07$:

- **(a/b)** Baseline voltage trajectories $V(t;\lambda)$ for load buses and generator
  buses separately.
- **(c/d)** Corresponding trajectory sensitivities $\partial V_i(t)/\partial\lambda$,
  also separated by bus type. The orange overlay in panel (d) shows the total
  sensitivity norm $\|\partial V(t)/\partial\lambda\|_2$ across all buses.

**Hiskens & Pai (2000) connection.** Hiskens and Pai define the *trajectory sensitivity*
as the matrix $S_x(t) = \partial x(t;p)/\partial p$, which satisfies the variational
equation:

$$\dot{S}_x = \frac{\partial f}{\partial x}S_x + \frac{\partial f}{\partial p}$$

with jump conditions at event boundaries (fault-on at $t = 0.20$ s, fault-clear at
$t = 0.35$ s). This is a matrix ODE of the same dimension as the state, requiring
simultaneous integration alongside the primal trajectory — computationally expensive.

**JAX approach.** ElectroDynJax computes the same quantity via two-sided finite
differences through two full simulations:

$$\frac{\partial V_i(t)}{\partial\lambda} \approx \frac{V_i(t;\lambda+\varepsilon) - V_i(t;\lambda-\varepsilon)}{2\varepsilon}$$

with $\varepsilon = 0.04\lambda_{\rm crit} \approx 0.059$. Each simulation uses
consistent initial conditions obtained by re-solving the power flow at $\lambda \pm \varepsilon$.

Alternatively, `jax.jacfwd(simulate)(λ)` computes the exact sensitivity in a single
forward-mode pass through the entire simulation scan — equivalent to integrating the
variational equation but with no additional user code.

**What to look for.**

1. Before the fault ($t < 0.20$ s): sensitivities are small and nearly constant,
   reflecting the sensitivity of the steady-state operating point $\partial y^*/\partial\lambda$.
2. During the fault ($t \in [0.20, 0.35]$ s): sensitivities grow rapidly. The fault
   effectively amplifies parameter uncertainty — a small change in $\lambda$ leads to
   a large change in fault-on trajectory.
3. After fault clearance ($t > 0.35$ s): sensitivities oscillate and decay, reflecting
   the damped swing dynamics. The decay rate is governed by $\mu_1(\lambda)$; closer to
   the bifurcation, the decay is slower and sensitivity remains elevated.

The norm $\|\partial V(t)/\partial\lambda\|_2$ (orange curve) serves as a scalar
early-warning indicator: its time-integrated value over the simulation window grows
monotonically as $\lambda \to \lambda_{\rm crit}$, providing a gradient-based
proximity measure to voltage collapse with no additional simulation cost beyond the
primal run.

---

## Summary table

| Figure | Test case | Physics | Method | Key quantity |
|---|---|---|---|---|
| 1 | IEEE 9 | Transient dynamics | RK4/SDIRK2/IMEX, MR/PC | $\|V_i(t)\|$, $\theta_i(t)$ |
| 2 | IEEE 9 | — | XLA JIT | Compile & exec time |
| 3 | IEEE 9 | EMT-RMS coupling | Gauss-Jacobi | $\|V\|$, $I_{DQ}$, $v_{abc}$ |
| 4 | IEEE 9 | Accuracy | RK4 vs IDA BDF | $\|\Delta V\|$ |
| 5 | IEEE 9 | Inverter transients | First-order EMT | $I_{DQ}$, $P$, $Q$ |
| 6 | IEEE 118 | Scalability | RK4/SDIRK2/IMEX | Time, $\|\Delta V\|$ |
| 7 | IEEE 118 | Transient dynamics | RK4 | $\|V_i(t)\|$, $\theta_i(t)$ |
| 8 | IEEE 118 | Error evolution | RK4 vs IDA | Mean/max $\|\Delta V_i(t)\|$ |
| 9 | IEEE 30 | Multi-event response | RMS EMT-RMS | $\|V_i(t)\|$, $\theta_i(t)$ |
| 10 | IEEE 30 | EMT-RMS interface | Gauss-Jacobi | Envelope vs $v_{abc}$, $I_{DQ}$ |
| 11 | 9 vs 30 | Scalability | RMS+EMT | $\|V\|$, $\delta$, $\omega$, CPU |
| 12 | IEEE 30 | Inverter dynamics | First-order EMT | $I_{DQ}$, $P$, $Q$ |
| 13 | IEEE 9 | Voltage collapse | JAX IFT | P-V curve, $\|\partial V/\partial\lambda\|$ |
| 14 | IEEE 9 | Bifurcation | JAX SVD | $\sigma_{\min}(\partial g/\partial y)$ |
| 15 | IEEE 9 | Critical slowing | RMS transient | $V_{\min}(t;\lambda)$ |
| 16 | IEEE 9 | Trajectory sensitivity | Finite-diff / `jacfwd` | $\partial V(t)/\partial\lambda$ |

---

## References

- Anderson, P.M. and Fouad, A.A. (1977). *Power System Control and Stability*. Iowa State University Press.
- Hiskens, I.A. and Pai, M.A. (2000). Trajectory sensitivity analysis of hybrid systems.
  *IEEE Trans. Circuits Syst. I*, **47**(2), 204–220.
- Kundur, P. (1994). *Power System Stability and Control*. McGraw-Hill.
- Stott, B. (1979). Power system dynamic response calculations.
  *Proc. IEEE*, **67**(2), 219–241.
- Van Cutsem, T. and Vournas, C. (1998). *Voltage Stability of Electric Power Systems*. Kluwer.
