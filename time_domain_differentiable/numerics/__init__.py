"""Low-level numerical kernels and optional accelerators."""

from .cdae_funcs import generator_currents, generator_rhs

__all__ = ["generator_currents", "generator_rhs"]
