"""Utilities for arranging component collections."""

from __future__ import annotations

from typing import Sequence, Tuple

import jax.numpy as jnp
from jax import tree_util as jtu

from .base import Array, Component
from .static import idle_component
from .base import Component, ComponentKind
__all__ = ["pad_component_grid"]


def pad_component_grid(
    component_groups: Sequence[Sequence[Component]],
) -> tuple[tuple[tuple[Component, ...], ...], tuple[tuple[bool, ...], ...], Array]:
    """Pad each bus with :func:`idle_component` to equalise component slots."""
    # kind: ComponentKind = ComponentKind.GRID

    comps = tuple(tuple(bus) for bus in component_groups)
    if not comps:
        empty_mask = jnp.zeros((0, 0), dtype=bool)
        empty_tree: tuple[tuple[Component, ...], ...] = tuple()
        empty_mask_tree: tuple[tuple[bool, ...], ...] = tuple()
        return empty_tree, empty_mask_tree, empty_mask

    max_slots = max(len(bus) for bus in comps)
    padded: list[tuple[Component, ...]] = []
    masks: list[list[bool]] = []

    for bus in comps:
        row = list(bus)
        mask_row = [True] * len(row)
        while len(row) < max_slots:
            row.append(idle_component())
            mask_row.append(False)
        padded.append(tuple(row))
        masks.append(mask_row)

    component_tree = tuple(padded)
    mask_tree = tuple(tuple(flag for flag in row) for row in masks)
    component_tree = jtu.tree_map(lambda comp: comp, component_tree)
    mask_tree = jtu.tree_map(bool, mask_tree)
    mask_array = jnp.asarray(mask_tree, dtype=bool)
    return component_tree, mask_tree, mask_array

