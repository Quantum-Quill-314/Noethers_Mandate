"""Abstract base contract for all neural engines in The Noether Mandate.

Enforces uniform interfaces across MLP, BSplineKAN, ChebKAN, FourierKAN, and
WavKAN for:
1. Strict ``torch.float64`` precision and Apple Silicon MPS rejection.
2. Zero in-place tensor operations (preserving 2nd-order ``create_graph=True``
   autograd for Hamiltonian gradients and Newton/IFT Jacobians).
3. Identical activation L1 + Shannon entropy regularization (Phases 1–3).
4. Phase 2 progressive basis resolution expansion.
5. Phase 4 iterative binary-mask pruning and honest active vs. allocated
   parameter accounting (Metric 1).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


def compute_l1_entropy(
    norms: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable L1 and Shannon entropy penalties on activation norms.

    Applied identically to edge activation norms (KANs) and layer activation
    norms (MLPs) during Phases 1–3 to guarantee regularization parity.

    Parameters
    ----------
    norms : torch.Tensor
        Non-negative activation norms of arbitrary shape in ``torch.float64``.
    eps : float, default=1e-12
        Numerical stability floor preventing ``log(0)`` or division by zero
        on pruned/silent components.

    Returns
    -------
    l1_loss : torch.Tensor
        Scalar ``float64`` L1 sum of activation norms.
    entropy_loss : torch.Tensor
        Scalar ``float64`` Shannon entropy of the normalized norm distribution.
    """
    flat = norms.reshape(-1)
    l1_loss = flat.sum()
    probs = flat / (l1_loss + eps)
    entropy_loss = -(probs * torch.log(probs + eps)).sum()
    return l1_loss, entropy_loss


class BaseNeuralEngine(nn.Module, ABC):
    """Uniform ``float64`` abstract base class for all 5 model architectures.

    Subclasses map normalized phase-space inputs ``(B, in_dim)`` to either a
    scalar Hamiltonian ``(B, 1)`` (inside ``HamiltonianWrapper``) or a raw
    vector field ``(B, out_dim)`` (inside ``UnconstrainedWrapper``).

    Parameters
    ----------
    in_dim : int
        Input phase-space dimension ``D`` (e.g., 4, 6, or 60).
    out_dim : int
        Output dimension (``1`` for Symplectic HNNs, ``D`` for Unconstrained).
    """

    architecture_name: str = "base"

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        if not isinstance(in_dim, int) or in_dim < 1:
            raise ValueError(f"in_dim must be an integer >= 1, got {in_dim}.")
        if not isinstance(out_dim, int) or out_dim < 1:
            raise ValueError(f"out_dim must be an integer >= 1, got {out_dim}.")
        self.in_dim: int = in_dim
        self.out_dim: int = out_dim

    def _validate_input(self, x: torch.Tensor) -> None:
        """Enforce strict float64 dtype, 2D shape, and non-MPS device contracts."""
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
            raise TypeError(
                f"{self.architecture_name} requires torch.float64 input, "
                f"got {getattr(x, 'dtype', type(x))}."
            )
        if x.device.type == "mps":
            raise ValueError(
                "Apple Silicon MPS does not support float64 and is strictly banned."
            )
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(
                f"Expected input shape (B, {self.in_dim}), got {tuple(x.shape)}."
            )

    @abstractmethod
    def forward_with_reg(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute a pure out-of-place forward pass returning regularization terms.

        Must contain zero in-place tensor operations so PyTorch can safely build
        second-order autograd graphs (``create_graph=True``) through this call.

        Parameters
        ----------
        x : torch.Tensor
            Normalized input batch of shape ``(B, in_dim)`` in ``torch.float64``.

        Returns
        -------
        output : torch.Tensor
            Model prediction of shape ``(B, out_dim)`` in ``torch.float64``.
        l1_reg : torch.Tensor
            Scalar ``float64`` activation L1 penalty.
        entropy_reg : torch.Tensor
            Scalar ``float64`` activation entropy penalty.
        """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a pure out-of-place forward pass returning only predictions.

        Parameters
        ----------
        x : torch.Tensor
            Normalized input batch of shape ``(B, in_dim)`` in ``torch.float64``.

        Returns
        -------
        output : torch.Tensor
            Model prediction of shape ``(B, out_dim)`` in ``torch.float64``.
        """
        out, _, _ = self.forward_with_reg(x)
        return out

    # ------------------------------------------------------------------
    # Phase 2: Progressive Basis Resolution Hooks
    # ------------------------------------------------------------------
    @property
    def can_expand(self) -> bool:
        """Whether this architecture supports Phase 2 basis resolution expansion."""
        return False

    @property
    def basis_resolution(self) -> int | None:
        """Active basis resolution (grid ``G`` or order ``N``), or ``None`` for MLPs."""
        return None

    def expand_basis(self, new_resolution: int) -> bool:
        """Expand basis resolution while preserving the learned function (Phase 2).

        Parameters
        ----------
        new_resolution : int
            Target basis resolution strictly greater than ``self.basis_resolution``.

        Returns
        -------
        expanded : bool
            ``True`` if basis resolution was expanded; ``False`` for fixed-basis
            architectures such as MLPs.
        """
        return False

    # ------------------------------------------------------------------
    # Phase 4: Iterative Binary-Mask Pruning & Parameter Accounting
    # ------------------------------------------------------------------
    @abstractmethod
    def compute_pruning_scores(
        self, x_val: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Compute per-layer component importance scores for Phase 4 pruning.

        KAN subclasses rank edges by validation activation L1 norm over ``x_val``;
        MLPs rank weights/neurons by magnitude (ignoring ``x_val``).

        Parameters
        ----------
        x_val : torch.Tensor | None, default=None
            Normalized validation state batch ``(N_val, in_dim)`` in ``float64``.

        Returns
        -------
        scores : list[torch.Tensor]
            One non-negative score tensor per prunable layer, matching the shape
            of that layer's binary pruning mask.
        """

    @abstractmethod
    def apply_pruning_step(
        self,
        fraction: float,
        x_val: torch.Tensor | None = None,
    ) -> dict[str, int | float]:
        """Permanently mask the weakest ``fraction`` of currently active components.

        Parameters
        ----------
        fraction : float
            Fraction in ``(0, 1)`` of *currently active* prunable components to zero.
        x_val : torch.Tensor | None, default=None
            Normalized validation batch for activation-based KAN scoring.

        Returns
        -------
        stats : dict[str, int | float]
            Summary containing ``active_params``, ``alloc_params``, and ``pct_pruned``.
        """

    @abstractmethod
    def get_pruning_masks(self) -> dict[str, torch.Tensor]:
        """Return detached clones of all binary pruning mask buffers for checkpointing."""

    @abstractmethod
    def load_pruning_masks(self, masks: dict[str, torch.Tensor]) -> None:
        """Restore binary pruning mask buffers from a Phase 4 checkpoint."""

    def count_allocated_params(self) -> int:
        """Return total allocated dense trainable scalar parameters (``P_alloc``)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @abstractmethod
    def count_active_params(self) -> int:
        """Return active (unmasked) trainable scalar parameters (``P_active``)."""

    def sparsity_ratio(self) -> float:
        """Return fraction of trainable parameters currently zeroed by masks."""
        alloc = self.count_allocated_params()
        if alloc == 0:
            return 0.0
        return 1.0 - (self.count_active_params() / float(alloc))

    @abstractmethod
    def export_config(self) -> dict[str, Any]:
        """Return a JSON-serializable architecture manifest for ``meta.json`` & checkpoints."""