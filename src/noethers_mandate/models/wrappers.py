"""Dynamical wrappers and internal canonical coordinate normalization.

Provides:
- ``CanonicalNormalizer``: Fixed linear standardization ``(z - mean) / scale``
  stored as non-trainable ``float64`` buffers inside ``forward()`` so PyTorch's
  chain rule automatically preserves the canonical symplectic matrix ``J``.
- ``HamiltonianWrapper``: Wraps a scalar-output ``BaseNeuralEngine``
  (``out_dim == 1``) and derives ``(dq/dt, dp/dt) = J @ grad_z H_theta(z)``
  via pure out-of-place automatic differentiation.
- ``UnconstrainedWrapper``: Wraps a vector-field ``BaseNeuralEngine``
  (``out_dim == in_dim``) predicting ``(dq/dt, dp/dt) = f_theta(z)`` directly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from noethers_mandate.models.base import BaseNeuralEngine


class CanonicalNormalizer(nn.Module):
    """Fixed linear coordinate normalizer living strictly inside ``forward()``.

    Parameters
    ----------
    dim : int
        Phase-space dimension ``D``.
    mean : torch.Tensor | None, default=None
        Per-coordinate mean of shape ``(D,)`` in ``torch.float64``. Defaults to zeros.
    scale : torch.Tensor | None, default=None
        Strictly positive per-coordinate scale of shape ``(D,)`` in ``torch.float64``.
        Defaults to ones.
    """

    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        dim: int,
        mean: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be an integer >= 1, got {dim}.")

        if mean is None:
            mean_t = torch.zeros(dim, dtype=torch.float64)
        else:
            mean_t = mean.detach().clone()
            if mean_t.dtype != torch.float64:
                raise TypeError(f"mean must be torch.float64, got {mean_t.dtype}.")
            if mean_t.shape != (dim,) or not bool(torch.isfinite(mean_t).all()):
                raise ValueError(f"mean must be finite with shape ({dim},), got {tuple(mean_t.shape)}.")

        if scale is None:
            scale_t = torch.ones(dim, dtype=torch.float64)
        else:
            scale_t = scale.detach().clone()
            if scale_t.dtype != torch.float64:
                raise TypeError(f"scale must be torch.float64, got {scale_t.dtype}.")
            if (
                scale_t.shape != (dim,)
                or not bool(torch.isfinite(scale_t).all())
                or bool((scale_t <= 0.0).any())
            ):
                raise ValueError(
                    f"scale must be strictly positive and finite with shape ({dim},)."
                )

        self.dim: int = dim
        self.register_buffer("mean", mean_t)
        self.register_buffer("scale", scale_t)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Standardize raw physical coordinates ``(B, D)`` in ``torch.float64``."""
        return (z - self.mean) / self.scale

    def export_stats(self) -> dict[str, list[float]]:
        """Return JSON-serializable normalization constants for ``meta.json``."""
        return {
            "mean": self.mean.detach().cpu().tolist(),
            "scale": self.scale.detach().cpu().tolist(),
        }


class _BaseDynamicalWrapper(nn.Module):
    """Shared validation, normalization, and lifecycle forwarding for both modes."""

    mode_name: str = "base"

    def __init__(
        self,
        engine: BaseNeuralEngine,
        mean: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(engine, BaseNeuralEngine):
            raise TypeError(f"engine must inherit from BaseNeuralEngine, got {type(engine)}.")
        self.engine: BaseNeuralEngine = engine
        self.dim: int = engine.in_dim
        self.normalizer = CanonicalNormalizer(dim=self.dim, mean=mean, scale=scale)

    def _validate_state(self, z: torch.Tensor) -> None:
        if not isinstance(z, torch.Tensor) or z.dtype != torch.float64:
            raise TypeError(f"State z must be torch.float64, got {getattr(z, 'dtype', type(z))}.")
        if z.device.type == "mps":
            raise ValueError("Apple Silicon MPS does not support float64 and is strictly banned.")
        if z.ndim != 2 or z.shape[1] != self.dim:
            raise ValueError(f"Expected z of shape (B, {self.dim}), got {tuple(z.shape)}.")

    # Forward Phase 2 & Phase 4 hooks cleanly to the underlying engine
    @property
    def can_expand(self) -> bool:
        return self.engine.can_expand

    @property
    def basis_resolution(self) -> int | None:
        return self.engine.basis_resolution

    def expand_basis(self, new_resolution: int) -> bool:
        return self.engine.expand_basis(new_resolution)

    def apply_pruning_step(
        self,
        fraction: float,
        z_val: torch.Tensor | None = None,
    ) -> dict[str, int | float]:
        x_val = None if z_val is None else self.normalizer(z_val)
        return self.engine.apply_pruning_step(fraction=fraction, x_val=x_val)

    def get_pruning_masks(self) -> dict[str, torch.Tensor]:
        return self.engine.get_pruning_masks()

    def load_pruning_masks(self, masks: dict[str, torch.Tensor]) -> None:
        self.engine.load_pruning_masks(masks)

    def count_allocated_params(self) -> int:
        return self.engine.count_allocated_params()

    def count_active_params(self) -> int:
        return self.engine.count_active_params()

    def export_config(self) -> dict[str, Any]:
        return {
            "mode": self.mode_name,
            "dim": self.dim,
            "normalizer": self.normalizer.export_stats(),
            "engine": self.engine.export_config(),
        }


class HamiltonianWrapper(_BaseDynamicalWrapper):
    """Symplectic Hamiltonian Neural Network wrapper (``H_theta -> J grad H_theta``).

    Assumes canonical coordinate ordering ``z = [q_1, ..., q_n, p_1, ..., p_n]``
    with even phase-space dimension ``D = 2n``.

    Parameters
    ----------
    engine : BaseNeuralEngine
        Scalar-output neural engine with ``out_dim == 1``.
    mean : torch.Tensor | None, default=None
        Frozen training-set coordinate mean ``(D,)`` in ``torch.float64``.
    scale : torch.Tensor | None, default=None
        Frozen training-set coordinate scale ``(D,)`` in ``torch.float64``.
    """

    mode_name: str = "symplectic"

    def __init__(
        self,
        engine: BaseNeuralEngine,
        mean: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__(engine=engine, mean=mean, scale=scale)
        if self.dim % 2 != 0:
            raise ValueError(f"Hamiltonian phase space must be even-dimensional, got D={self.dim}.")
        if engine.out_dim != 1:
            raise ValueError(
                f"HamiltonianWrapper requires engine.out_dim == 1, got {engine.out_dim}."
            )
        self.half_dim: int = self.dim // 2

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate learned scalar Hamiltonian ``H_theta(z)`` of shape ``(B,)``."""
        self._validate_state(z)
        return self.engine(self.normalizer(z)).squeeze(-1)

    def forward_with_reg(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(dq/dt, dp/dt) = J @ grad_z H_theta(z)`` plus L1/entropy penalties.

        Safe under both training (``create_graph=True``) and ``torch.no_grad()``
        evaluation rollouts.
        """
        self._validate_state(z)
        need_graph = torch.is_grad_enabled()

        with torch.enable_grad():
            z_req = z if z.requires_grad else z.detach().requires_grad_(True)
            z_norm = self.normalizer(z_req)
            h_val, l1_reg, entropy_reg = self.engine.forward_with_reg(z_norm)
            grad_h = torch.autograd.grad(
                outputs=h_val.sum(),
                inputs=z_req,
                create_graph=need_graph,
                retain_graph=need_graph,
            )[0]

        dq_dt = grad_h[:, self.half_dim :]
        dp_dt = -grad_h[:, : self.half_dim]
        dz_dt = torch.cat((dq_dt, dp_dt), dim=1)

        if not need_graph:
            return dz_dt.detach(), l1_reg.detach(), entropy_reg.detach()
        return dz_dt, l1_reg, entropy_reg

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute canonical vector field ``(B, D)`` for Implicit Midpoint integration."""
        dz_dt, _, _ = self.forward_with_reg(z)
        return dz_dt


class UnconstrainedWrapper(_BaseDynamicalWrapper):
    """Non-symplectic Neural ODE wrapper predicting ``(dq/dt, dp/dt) = f_theta(z)``."""

    mode_name: str = "nonsymplectic"

    def __init__(
        self,
        engine: BaseNeuralEngine,
        mean: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__(engine=engine, mean=mean, scale=scale)
        if engine.out_dim != engine.in_dim:
            raise ValueError(
                f"UnconstrainedWrapper requires engine.out_dim == engine.in_dim "
                f"({engine.in_dim}), got {engine.out_dim}."
            )

    def forward_with_reg(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict unconstrained vector field ``(B, D)`` plus L1/entropy penalties."""
        self._validate_state(z)
        z_norm = self.normalizer(z)
        return self.engine.forward_with_reg(z_norm)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict unconstrained vector field ``(B, D)`` for Implicit Midpoint integration."""
        dz_dt, _, _ = self.forward_with_reg(z)
        return dz_dt