"""Centralized physical universe registry for The Noether Mandate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from noethers_mandate.systems.base import HamiltonianSystem
from noethers_mandate.systems.double_pendulum import DoublePendulum
from noethers_mandate.systems.henon_heiles import HenonHeiles
from noethers_mandate.systems.lennard_jones import LennardJones

SYSTEM_REGISTRY: dict[str, type[HamiltonianSystem]] = {
    "double_pendulum": DoublePendulum,
    "henon_heiles": HenonHeiles,
    "lennard_jones": LennardJones,
}


def build_system(cfg: Mapping[str, Any]) -> HamiltonianSystem:
    """Instantiate any registered HamiltonianSystem from a YAML config mapping."""
    name = str(cfg["system"]).strip().lower()
    if name not in SYSTEM_REGISTRY:
        raise ValueError(
            f"Unknown system {name!r}. Registered systems: {sorted(SYSTEM_REGISTRY)}."
        )
    return SYSTEM_REGISTRY[name].from_config(cfg)


__all__ = [
    "HamiltonianSystem",
    "DoublePendulum",
    "HenonHeiles",
    "LennardJones",
    "SYSTEM_REGISTRY",
    "build_system",
]
