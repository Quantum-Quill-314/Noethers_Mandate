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
) -> HamiltonianWrapper | UnconstrainedWrapper:
    """Instantiate any (architecture, mode) pair wrapped with canonical normalization.

    Parameters
    ----------
    arch : str
        One of ``"mlp"``, ``"bspline_kan"``, ``"cheb_kan"``, ``"fourier_kan"``, ``"wav_kan"``.
    mode : str
        Either ``"symplectic"`` (``HamiltonianWrapper``, ``out_dim=1``) or
        ``"nonsymplectic"`` (``UnconstrainedWrapper``, ``out_dim=in_dim``).
    in_dim : int
        Phase-space dimension ``D``.
    config : dict[str, Any]
        Architecture-specific keyword arguments (e.g., ``hidden_dim`` / ``num_hidden_layers``
        for MLP, or ``hidden_dims`` / basis parameters for KANs).
    mean : torch.Tensor | None, default=None
        Frozen training-set coordinate mean ``(D,)`` in ``torch.float64``.
    scale : torch.Tensor | None, default=None
        Frozen training-set coordinate scale ``(D,)`` in ``torch.float64``.

    Returns
    -------
    model : HamiltonianWrapper | UnconstrainedWrapper
        Fully initialized ``float64`` dynamical model.
    """
    arch_key = arch.lower().strip()
    mode_key = mode.lower().strip()

    if arch_key not in _ENGINE_REGISTRY:
        raise ValueError(
            f"Unknown architecture '{arch}'. Expected one of {VALID_ARCHITECTURES}."
        )
    if mode_key not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of {VALID_MODES}.")

    out_dim = 1 if mode_key == "symplectic" else in_dim
    engine_cls = _ENGINE_REGISTRY[arch_key]
    engine = engine_cls(in_dim=in_dim, out_dim=out_dim, **config)

    if mode_key == "symplectic":
        return HamiltonianWrapper(engine=engine, mean=mean, scale=scale)
    return UnconstrainedWrapper(engine=engine, mean=mean, scale=scale)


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