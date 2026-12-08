"""Unified model exports, seed registry, and architecture factory for The Noether Mandate."""

from __future__ import annotations

from typing import Any

import torch

from noethers_mandate.models.base import BaseNeuralEngine, compute_l1_entropy
from noethers_mandate.models.bspline_kan import BSplineKAN, BSplineKANLayer
from noethers_mandate.models.cheb_kan import ChebKAN, ChebKANLayer
from noethers_mandate.models.fourier_kan import FourierKAN, FourierKANLayer
from noethers_mandate.models.mlp import MLP, MaskedLinear
from noethers_mandate.models.wav_kan import WavKAN, WavKANLayer
from noethers_mandate.models.wrappers import (
    CanonicalNormalizer,
    HamiltonianWrapper,
    UnconstrainedWrapper,
)

PRODUCTION_SEEDS: tuple[int, int, int] = (69, 420, 67)

_ENGINE_REGISTRY: dict[str, type[BaseNeuralEngine]] = {
    "mlp": MLP,
    "bspline_kan": BSplineKAN,
    "cheb_kan": ChebKAN,
    "fourier_kan": FourierKAN,
    "wav_kan": WavKAN,
}

VALID_ARCHITECTURES: tuple[str, ...] = tuple(_ENGINE_REGISTRY.keys())
VALID_MODES: tuple[str, ...] = ("symplectic", "nonsymplectic")


def build_model(
    arch: str,
    mode: str,
    in_dim: int,
    config: dict[str, Any],
    mean: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    periodic_periods: tuple[float | None, ...] | None = None,
) -> HamiltonianWrapper | UnconstrainedWrapper:
    """Instantiate any (architecture, mode) pair wrapped with canonical normalization."""
    arch_key = arch.lower().strip()
    mode_key = mode.lower().strip()

    if arch_key not in _ENGINE_REGISTRY:
        raise ValueError(
            f"Unknown architecture '{arch}'. Expected one of {VALID_ARCHITECTURES}."
        )
    if mode_key not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of {VALID_MODES}.")

    if periodic_periods is not None and any(p is not None for p in periodic_periods):
        if len(periodic_periods) != in_dim:
            raise ValueError(
                f"periodic_periods length ({len(periodic_periods)}) must match in_dim ({in_dim})."
            )
        engine_in_dim = sum(2 if p is not None else 1 for p in periodic_periods)
    else:
        engine_in_dim = in_dim

    out_dim = 1 if mode_key == "symplectic" else in_dim
    engine_cls = _ENGINE_REGISTRY[arch_key]
    engine = engine_cls(in_dim=engine_in_dim, out_dim=out_dim, **config)

    if mode_key == "symplectic":
        return HamiltonianWrapper(
            engine=engine,
            mean=mean,
            scale=scale,
            state_dim=in_dim,
            periodic_periods=periodic_periods,
        )
    return UnconstrainedWrapper(
        engine=engine,
        mean=mean,
        scale=scale,
        state_dim=in_dim,
        periodic_periods=periodic_periods,
    )


__all__ = [
    "PRODUCTION_SEEDS",
    "VALID_ARCHITECTURES",
    "VALID_MODES",
    "BaseNeuralEngine",
    "compute_l1_entropy",
    "CanonicalNormalizer",
    "HamiltonianWrapper",
    "UnconstrainedWrapper",
    "MaskedLinear",
    "MLP",
    "BSplineKANLayer",
    "BSplineKAN",
    "ChebKANLayer",
    "ChebKAN",
    "FourierKANLayer",
    "FourierKAN",
    "WavKANLayer",
    "WavKAN",
    "build_model",
]