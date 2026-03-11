"""Runtime helpers for configuring parallel execution."""

from __future__ import annotations

import os
from typing import Optional


def configure_cpu_parallelism(num_threads: Optional[int] = None) -> None:
    """Configure environment hints for maximal CPU parallelism.

    The function ensures that XLA and the common BLAS/FFT thread pools are
    configured to use as many threads as available by default.  If
    ``TIME_DOMAIN_CPU_THREADS`` is defined in the environment the value is
    used instead.  Existing environment settings are preserved unless they
    omit the relevant hints so that manual overrides remain honoured.
    """

    if num_threads is None:
        env_threads = os.environ.get("TIME_DOMAIN_CPU_THREADS")
        if env_threads:
            try:
                num_threads = int(env_threads)
            except ValueError:
                raise ValueError(
                    "TIME_DOMAIN_CPU_THREADS must be an integer if set"
                ) from None
        else:
            num_threads = os.cpu_count() or 1
    elif num_threads <= 0:
        raise ValueError("num_threads must be positive")

    threads_str = str(num_threads)

    # Configure Eigen's thread pool used by XLA on CPU.
    existing_flags = os.environ.get("XLA_FLAGS", "")
    if "xla_cpu_multi_thread_eigen" not in existing_flags:
        eigen_flag = "--xla_cpu_multi_thread_eigen=true"
        os.environ["XLA_FLAGS"] = (
            f"{eigen_flag} {existing_flags}".strip()
            if existing_flags
            else eigen_flag
        )

    # OpenMP is commonly used underneath numpy/scipy operations.
    os.environ.setdefault("OMP_NUM_THREADS", threads_str)
    # Libs like oneDNN honour these hints when present.
    os.environ.setdefault("MKL_NUM_THREADS", threads_str)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", threads_str)
    # XLA also consults this thread-pool size when present.
    os.environ.setdefault("PTHREADPOOL_SIZE", threads_str)


__all__ = ["configure_cpu_parallelism"]
