"""Smoke tests covering the reorganised package layout."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from time_domain_differentiable.components import (
    Component,
    constant_component,
    idle_component,
    pad_component_grid,
)
from time_domain_differentiable.network import Network
from time_domain_differentiable.simulation import Simulator


def test_pad_component_grid_and_network_currents() -> None:
    """Ensure the new component layout integrates with :class:`Network`."""

    comp_a = constant_component(0.1, 0.0)
    comp_b = constant_component(0.0, -0.2)
    bus_components = ((comp_a,), (comp_b, idle_component()))

    padded, mask_tree, mask_array = pad_component_grid(bus_components)

    assert mask_array.shape == (2, 2)
    assert mask_tree[0][1] is False  # second slot padded on bus 0
    assert isinstance(padded[1][1], Component)

    G = jnp.eye(2)
    B = jnp.zeros((2, 2))

    network = Network(G=G, B=B, components=padded)

    states = jnp.zeros((2, 2, 2), dtype=jnp.float64)
    states = states.at[:, :, -2:].set(jnp.array([[1.0, 0.0], [1.0, 0.0]]))

    i_cmp_real, i_cmp_imag = network.calculate_currents_components(states)
    assert i_cmp_real.shape == (2,)
    assert i_cmp_imag.shape == (2,)

    voltages = jnp.array([[1.0, 0.0], [0.95, 0.1]])
    i_net_real, i_net_imag = network.calculate_currents_network(voltages)
    assert i_net_real.shape == (2,)
    assert i_net_imag.shape == (2,)


def test_simulator_instantiation() -> None:
    """The reorganised module exposes :class:`Simulator` at the same API level."""

    comp = constant_component(0.0, 0.0)
    padded, _, _ = pad_component_grid(((comp,),))

    network = Network(G=jnp.ones((1, 1)), B=jnp.zeros((1, 1)), components=padded)

    simulator = Simulator(network)
    assert simulator.network is network
