import numpy as np
import time
from types import SimpleNamespace

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

try:
    from assimulo.problem import Implicit_Problem
    from assimulo.solvers import IDA
    from assimulo.solvers.sundials import IDAError

    _HAVE_ASSIMULO = True
except Exception:  # pragma: no cover - dependency missing
    IDA = Implicit_Problem = IDAError = None
    _HAVE_ASSIMULO = False


class AssimuloDAESolver:
    """Solve semi-explicit index-1 DAEs using Assimulo's IDA solver."""

    def __init__(self, rhs_components, powerflow):
        self.rhs = rhs_components
        self.powerflow = powerflow

    def solve(self, t_span, x0, y0=None, *, t_eval=None, y_guess=None, **solver_opts):
        x0 = np.asarray(x0, dtype=float)
        if y0 is not None:
            y0 = np.asarray(y0, dtype=float)
        else:
            y0 = self._project_initial(t_span[0], x0, y_guess)

        if _HAVE_ASSIMULO:
            return self._solve_assimulo(t_span, x0, y0, t_eval=t_eval, **solver_opts)
        return self._solve_scipy(t_span, x0, y0, t_eval=t_eval, **solver_opts)

    def _project_initial(self, t0, x0, y_guess):
        if y_guess is None:
            raise ValueError("Either y0 or y_guess must be provided")

        y_guess = np.asarray(y_guess, dtype=float)
        fun = lambda y: self.powerflow(t0, x0, y)

        nb = y_guess.size // 2
        lower = np.concatenate([np.zeros(nb), -np.inf * np.ones(nb)])
        upper = np.full_like(lower, np.inf)
        ls_sol = least_squares(fun, y_guess, bounds=(lower, upper))
        if not ls_sol.success:
            raise RuntimeError(
                "Failed to find consistent initial algebraic variables: "
                + ls_sol.message
            )
        return ls_sol.x

    def _solve_assimulo(self, t_span, x0, y0, *, t_eval=None, **solver_opts):
        n_x = x0.size
        n_y = y0.size
        t_eval = (
            np.linspace(t_span[0], t_span[1], 50)
            if t_eval is None
            else np.asarray(t_eval, dtype=float)
        )

        def residual(t, z, z_dot):
            x = z[:n_x]
            y = z[n_x:]
            xdot = z_dot[:n_x]
            return np.concatenate(
                [xdot - self.rhs(t, x, y), self.powerflow(t, x, y)]
            )

        z0 = np.concatenate([x0, y0])
        z0_dot = np.concatenate([self.rhs(t_span[0], x0, y0), np.zeros(n_y)])
        algvar = np.concatenate([np.ones(n_x), np.zeros(n_y)])

        problem = Implicit_Problem(residual, z0, z0_dot, t0=t_span[0])
        problem.algvar = algvar
        solver = IDA(problem)
        for k, v in solver_opts.items():
            setattr(solver, k, v)

        tf = t_span[1]
        ncp = len(t_eval) - 1
        start_cpu = time.process_time()
        try:
            t_res, z_res, _ = solver.simulate(tf, ncp)
        except IDAError:
            solver.maxord = 1
            solver.inith = (tf - t_span[0]) / (ncp * 10)
            t_res, z_res, _ = solver.simulate(tf, ncp)
        cpu_time = time.process_time() - start_cpu
        z_res = np.asarray(z_res)
        t_res = np.asarray(t_res)
        x = z_res[:, :n_x].T
        y_alg = z_res[:, n_x:].T
        stats = None
        for attr in ("get_statistics", "get_stats"):
            getter = getattr(solver, attr, None)
            if callable(getter):
                stats = getter()
                break
        return SimpleNamespace(t=t_res, y=x, y_alg=y_alg, cpu_time=cpu_time, stats=stats)

    def _solve_scipy(self, t_span, x0, y0, *, t_eval=None, atol=1e-9, rtol=1e-9, **solver_opts):
        """Fallback index-1 DAE integrator using SciPy only."""

        n_x = x0.size
        n_y = y0.size
        t_eval = (
            np.linspace(t_span[0], t_span[1], 50)
            if t_eval is None
            else np.asarray(t_eval, dtype=float)
        )

        lower = np.full(n_y, -np.inf, dtype=float)
        if n_y >= 2:
            half = n_y // 2
            lower[:half] = 0.0
        upper = np.full(n_y, np.inf, dtype=float)

        def solve_algebraic(t, x, guess):
            """Project ``x`` onto the algebraic manifold at time ``t``."""

            def residual(y):
                return self.powerflow(t, x, y)

            res = least_squares(
                residual,
                guess,
                bounds=(lower, upper),
            )
            if not res.success:
                raise RuntimeError(
                    "Failed to satisfy algebraic constraints during SciPy DAE solve: "
                    + res.message
                )
            return res.x

        y_cache = y0.copy()

        def ode_rhs(t, x):
            nonlocal y_cache
            y_cache = solve_algebraic(t, x, y_cache)
            return self.rhs(t, x, y_cache)

        start_cpu = time.process_time()
        sol = solve_ivp(
            ode_rhs,
            t_span,
            x0,
            method="BDF",
            t_eval=t_eval,
            atol=atol,
            rtol=rtol,
            **solver_opts,
        )
        cpu_time = time.process_time() - start_cpu
        if not sol.success:
            raise RuntimeError("SciPy BDF solver failed: " + sol.message)

        y = np.asarray(sol.y, dtype=float)
        y_alg = np.zeros((n_y, sol.t.size), dtype=float)
        guess = y0.copy()
        for idx, (ti, xi) in enumerate(zip(sol.t, sol.y.T)):
            guess = solve_algebraic(ti, np.asarray(xi, dtype=float), guess)
            y_alg[:, idx] = guess

        stats = {
            "method": "scipy-bdf-algebraic",
            "steps": int(sol.t.size - 1),
            "nfev": int(getattr(sol, "nfev", 0)),
            "njev": int(getattr(sol, "njev", 0)),
            "nlu": int(getattr(sol, "nlu", 0)),
        }

        return SimpleNamespace(
            t=np.asarray(sol.t, dtype=float),
            y=y,
            y_alg=y_alg,
            cpu_time=cpu_time,
            stats=stats,
        )
