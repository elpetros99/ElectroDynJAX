"""Assimulo-based DAE solver integration and helpers."""

from .dae_solver import AssimuloDAESolver
from .utils import (
    SUPPORTED_EVENT_TYPES,
    AssimuloCurrents,
    AssimuloSystemInputs,
    build_assimulo_inputs,
    build_event_spec_from_args,
    compute_assimulo_currents,
    configure_simulator_event,
    run_assimulo,
)

__all__ = [
    "AssimuloDAESolver",
    "SUPPORTED_EVENT_TYPES",
    "AssimuloCurrents",
    "AssimuloSystemInputs",
    "build_assimulo_inputs",
    "build_event_spec_from_args",
    "compute_assimulo_currents",
    "configure_simulator_event",
    "run_assimulo",
]
