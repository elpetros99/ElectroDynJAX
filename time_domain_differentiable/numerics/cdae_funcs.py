"""DAE helper functions with optional C acceleration."""

import os
import shutil
import subprocess
import ctypes
from numpy.ctypeslib import ndpointer, load_library
import numpy as np

_THIS_DIR = os.path.dirname(__file__)
_LIB_BASENAME = "cdae_funcs_accel"
_LIB_NAME = os.path.join(_THIS_DIR, _LIB_BASENAME)
_SOURCE = os.path.join(_THIS_DIR, "cdae_funcs.c")
_EXT = ".dll" if os.name == "nt" else ".so"
_lib = None

def _load_compiled_library():  # pragma: no cover - compiled path
    """Try to compile and load the optional C extension."""
    global _lib
    lib_path = _LIB_NAME + _EXT
    if not os.path.exists(lib_path):
        gcc = shutil.which("gcc")
        if gcc is None:
            return  # compilation unavailable
        try:
            subprocess.check_call(
                [gcc, "-O3", "-fPIC", "-shared", _SOURCE, "-o", lib_path, "-lm"]
            )
        except Exception:
            return
    try:
        _lib = load_library(_LIB_BASENAME, _THIS_DIR)
    except Exception:
        _lib = None


_load_compiled_library()

if _lib is not None:  # pragma: no cover - compiled path
    _lib.generator_rhs.argtypes = [
        ctypes.c_int,
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_double,
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
    ]

    _lib.generator_currents.argtypes = [
        ctypes.c_int,
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ndpointer(dtype=np.double, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
    ]


def generator_rhs(n_gen, x, gen_buses, mag, ang, Zinv, D, H, Xqd_diff, omega_B, out):
    """Compute generator differential equations."""
    if _lib is not None:  # pragma: no cover - compiled path
        _lib.generator_rhs(
            n_gen,
            np.ascontiguousarray(x, dtype=np.double),
            np.ascontiguousarray(gen_buses, dtype=np.int32),
            np.ascontiguousarray(mag, dtype=np.double),
            np.ascontiguousarray(ang, dtype=np.double),
            np.ascontiguousarray(Zinv, dtype=np.double),
            np.ascontiguousarray(D, dtype=np.double),
            np.ascontiguousarray(H, dtype=np.double),
            np.ascontiguousarray(Xqd_diff, dtype=np.double),
            omega_B,
            out,
        )
        return

    # Fallback Python implementation
    for i in range(n_gen):
        bus = gen_buses[i]
        delta, omega, E_d, E_q, P_m = x[5*i : 5*i + 5]
        V = mag[bus]
        theta = ang[bus]
        v1 = E_d - V * np.sin(delta - theta)
        v2 = E_q - V * np.cos(delta - theta)
        Zi = Zinv[4*i : 4*i + 4]
        I_d = Zi[0]*v1 + Zi[1]*v2
        I_q = Zi[2]*v1 + Zi[3]*v2
        P_e = E_d*I_d + E_q*I_q + Xqd_diff[i]*I_d*I_q
        out[5*i + 0] = omega
        out[5*i + 1] = (omega_B/(2.0*H[i])) * (P_m - P_e - D[i]*omega)
        out[5*i + 2] = 0.0
        out[5*i + 3] = 0.0
        out[5*i + 4] = 0.0


def generator_currents(n_gen, x, gen_buses, mag, ang, Zinv, ic_r, ic_i, nb):
    """Accumulate generator current injections."""
    if _lib is not None:  # pragma: no cover - compiled path
        _lib.generator_currents(
            n_gen,
            np.ascontiguousarray(x, dtype=np.double),
            np.ascontiguousarray(gen_buses, dtype=np.int32),
            np.ascontiguousarray(mag, dtype=np.double),
            np.ascontiguousarray(ang, dtype=np.double),
            np.ascontiguousarray(Zinv, dtype=np.double),
            ic_r,
            ic_i,
            nb,
        )
        return

    for i in range(n_gen):
        bus = gen_buses[i]
        delta, E_d, E_q = x[5*i + 0], x[5*i + 2], x[5*i + 3]
        V = mag[bus]
        theta = ang[bus]
        v1 = E_d - V * np.sin(delta - theta)
        v2 = E_q - V * np.cos(delta - theta)
        Zi = Zinv[4*i : 4*i + 4]
        I_d = Zi[0]*v1 + Zi[1]*v2
        I_q = Zi[2]*v1 + Zi[3]*v2
        gamma = delta - np.pi / 2.0
        I_D = I_d * np.cos(gamma) - I_q * np.sin(gamma)
        I_Q = I_d * np.sin(gamma) + I_q * np.cos(gamma)
        ic_r[bus] += I_D
        ic_i[bus] += I_Q

