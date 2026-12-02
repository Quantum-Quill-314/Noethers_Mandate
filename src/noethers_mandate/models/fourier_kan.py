r"""Fourier Kolmogorov-Arnold Network (FourierKAN / F-KAN) in strict float64.

Implements ``FourierKANLayer`` and ``FourierKAN`` conforming to
``BaseNeuralEngine``:
- Pure out-of-place trigonometric basis ``cos(n * x)``, ``sin(n * x)`` for
  harmonics ``n = 1, ..., N`` ($C^\infty$-smooth everywhere on $\mathbb{R}$,
  zero ``tanh`` squashing, zero ``SiLU`` residual branch).
- Unmasked node-level ``bias`` per layer (matching ``MLP`` bias handling),
  giving ``2 * N`` trainable parameters per edge.
- Identical edge-activation L1 + Shannon entropy regularization via
  ``compute_l1_entropy`` (Phases 1–3).
- Function-preserving Phase 2 harmonic expansion (``N -> N_new``) via exact
  zero-padding of higher-frequency coefficients.
- Phase 4 global edge pruning ranked by validation activation L1 norm, with
  honest active vs. allocated parameter accounting (Metric 1).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from noethers_mandate.models.base import BaseNeuralEngine, compute_l1_entropy


class FourierKANLayer(nn.Module):
    """Single Fourier KAN layer with pure trigonometric edges and binary edge mask.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    harmonics : int, default=4
        Number of frequency harmonics ``N >= 1`` (``n = 1, ..., N``).
    """

    freqs: torch.Tensor
    edge_mask: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        harmonics: int = 4,
    ) -> None:
        super().__init__()
        if not isinstance(in_features, int) or in_features < 1:
            raise ValueError(f"in_features must be an integer >= 1, got {in_features}.")
        if not isinstance(out_features, int) or out_features < 1:
            raise ValueError(f"out_features must be an integer >= 1, got {out_features}.")
        if not isinstance(harmonics, int) or harmonics < 1:
            raise ValueError(f"harmonics must be an integer >= 1, got {harmonics}.")

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.harmonics: int = harmonics

        self.register_buffer(
            "freqs",
            torch.arange(1, harmonics + 1, dtype=torch.float64),
        )
        self.register_buffer(
            "edge_mask",
            torch.ones((out_features, in_features), dtype=torch.float64),
        )

        self.cos_weight = nn.Parameter(
            torch.empty((out_features, in_features, harmonics), dtype=torch.float64)
        )
        self.sin_weight = nn.Parameter(
            torch.empty((out_features, in_features, harmonics), dtype=torch.float64)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float64))
        self.reset_parameters()

    @property
    def params_per_edge(self) -> int:
        """Trainable scalar parameters owned by each edge (``2 * N``)."""
        return 2 * self.harmonics

    def reset_parameters(self) -> None:
        """Initialize cosine/sine weights with variance-preserving Gaussian noise."""
        # E[cos^2(nx) + sin^2(nx)] = 1, so sum over in_features * N has variance 1
        std = 1.0 / math.sqrt(float(self.in_features * self.harmonics))
        with torch.no_grad():
            self.cos_weight.normal_(0.0, std)
            self.sin_weight.normal_(0.0, std)
            self.bias.zero_()

    def forward_edges(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute layer output ``(B, out)`` and per-edge activations ``(B, out, in)``."""
        angles = x.unsqueeze(-1) * self.freqs.view(1, 1, -1)  # (B, in, N)
        cos_b = torch.cos(angles)
        sin_b = torch.sin(angles)

        edge_out = (
            torch.einsum("bin,oin->boi", cos_b, self.cos_weight)
            + torch.einsum("bin,oin->boi", sin_b, self.sin_weight)
        )
        edge_out = edge_out * self.edge_mask.unsqueeze(0)
        out = edge_out.sum(dim=2) + self.bias.unsqueeze(0)
        return out, edge_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute layer output ``(B, out_features)`` strictly out-of-place."""
        out, _ = self.forward_edges(x)
        return out

    def expand_harmonics(self, new_harmonics: int) -> None:
        """Expand harmonic count ``N -> new_harmonics`` via exact zero-padding."""
        if not isinstance(new_harmonics, int) or new_harmonics <= self.harmonics:
            raise ValueError(
                f"new_harmonics ({new_harmonics}) must be an integer > current harmonics ({self.harmonics})."
            )

        pad_size = new_harmonics - self.harmonics
        device = self.cos_weight.device
        with torch.no_grad():
            zeros = torch.zeros(
                (self.out_features, self.in_features, pad_size),
                dtype=torch.float64,
                device=device,
            )
            new_cos = torch.cat((self.cos_weight.detach(), zeros), dim=-1).contiguous()
            new_sin = torch.cat((self.sin_weight.detach(), zeros), dim=-1).contiguous()
            new_freqs = torch.arange(1, new_harmonics + 1, dtype=torch.float64, device=device)

        self.harmonics = new_harmonics
        self.freqs = new_freqs
        self.cos_weight = nn.Parameter(new_cos)
        self.sin_weight = nn.Parameter(new_sin)

    def active_edge_count(self) -> int:
        """Return number of unmasked edges in this layer."""
        return int((self.edge_mask > 0.5).sum().item())


class FourierKAN(BaseNeuralEngine):
    """Uniform Fourier KAN (F-KAN) conforming to ``BaseNeuralEngine``.

    Parameters
    ----------
    in_dim : int
        Phase-space input dimension ``D`` (e.g., 4, 6, or 60).
    out_dim : int
        Output dimension (``1`` for Symplectic HNNs, ``D`` for Unconstrained).
    hidden_dims : list[int] | tuple[int, ...]
        Widths of each hidden layer (e.g., ``[16, 16]``).
    harmonics : int, default=4
        Initial number of frequency harmonics ``N >= 1``.
    """

    architecture_name: str = "fourier_kan"

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        harmonics: int = 4,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        if not hidden_dims or any((not isinstance(w, int) or w < 1) for w in hidden_dims):
            raise ValueError(
                f"hidden_dims must be a non-empty sequence of ints >= 1, got {hidden_dims}."
            )
        if not isinstance(harmonics, int) or harmonics < 1:
            raise ValueError(f"harmonics must be an integer >= 1, got {harmonics}.")

        self.hidden_dims: list[int] = list(hidden_dims)
        self._harmonics: int = harmonics

        dims = [in_dim, *self.hidden_dims, out_dim]
        self.layers = nn.ModuleList(
            [
                FourierKANLayer(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    harmonics=harmonics,
                )
                for i in range(len(dims) - 1)
            ]
        )

    def forward_with_reg(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute out-of-place forward pass returning ``(out, l1_reg, entropy_reg)``."""
        self._validate_input(x)

        h = x
        edge_norms: list[torch.Tensor] = []
        for layer in self.layers:
            h, edge_out = layer.forward_edges(h)
            edge_norms.append(edge_out.abs().mean(dim=0).reshape(-1))

        all_norms = torch.cat(edge_norms, dim=0)
        l1_reg, entropy_reg = compute_l1_entropy(all_norms)
        return h, l1_reg, entropy_reg

    # ------------------------------------------------------------------
    # Phase 2: Progressive Basis Resolution
    # ------------------------------------------------------------------
    @property
    def can_expand(self) -> bool:
        return True

    @property
    def basis_resolution(self) -> int:
        return self._harmonics

    def expand_basis(self, new_resolution: int) -> bool:
        """Expand harmonic count ``N -> new_resolution`` across all layers."""
        for layer in self.layers:
            layer.expand_harmonics(new_resolution)
        self._harmonics = new_resolution
        return True

    # ------------------------------------------------------------------
    # Phase 4: Global Edge Pruning & Parameter Accounting
    # ------------------------------------------------------------------
    def compute_pruning_scores(
        self, x_val: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Compute per-layer validation activation L1 norms for every edge."""
        if x_val is None:
            raise ValueError("FourierKAN requires x_val to compute edge activation L1 scores.")
        self._validate_input(x_val)

        scores: list[torch.Tensor] = []
        h = x_val.detach()
        with torch.no_grad():
            for layer in self.layers:
                h, edge_out = layer.forward_edges(h)
                scores.append(edge_out.abs().mean(dim=0))
        return scores

    def apply_pruning_step(
        self,
        fraction: float,
        x_val: torch.Tensor | None = None,
    ) -> dict[str, int | float]:
        """Globally zero the weakest ``fraction`` of currently active edges."""
        if not isinstance(fraction, (int, float)) or not (0.0 < float(fraction) < 1.0):
            raise ValueError(f"fraction must be strictly in (0, 1), got {fraction}.")

        layer_scores = self.compute_pruning_scores(x_val=x_val)

        active_scores: list[torch.Tensor] = []
        active_refs: list[tuple[FourierKANLayer, torch.Tensor]] = []

        for layer, score_mat in zip(self.layers, layer_scores):
            flat_mask = layer.edge_mask.reshape(-1)
            active_idx = torch.nonzero(flat_mask > 0.5, as_tuple=False).squeeze(-1)
            if active_idx.numel() > 0:
                flat_s = score_mat.reshape(-1)
                active_scores.append(flat_s.index_select(0, active_idx))
                active_refs.append((layer, active_idx))

        total_active = sum(s.numel() for s in active_scores)
        if total_active > 0:
            n_to_prune = min(max(1, int(round(float(fraction) * total_active))), total_active)
            all_scores = torch.cat(active_scores, dim=0)
            _, smallest_global = torch.topk(all_scores, k=n_to_prune, largest=False)

            prune_flags = torch.zeros(total_active, dtype=torch.bool, device=all_scores.device)
            prune_flags[smallest_global] = True

            cursor = 0
            with torch.no_grad():
                for layer, active_idx in active_refs:
                    count = active_idx.numel()
                    layer_prune = prune_flags[cursor : cursor + count]
                    cursor += count
                    if bool(layer_prune.any()):
                        flat_mask = layer.edge_mask.reshape(-1)
                        flat_mask[active_idx[layer_prune]] = 0.0

        active_params = self.count_active_params()
        alloc_params = self.count_allocated_params()
        return {
            "active_params": active_params,
            "alloc_params": alloc_params,
            "pct_pruned": 100.0 * (1.0 - active_params / float(max(alloc_params, 1))),
        }

    def get_pruning_masks(self) -> dict[str, torch.Tensor]:
        """Return detached clones of all ``edge_mask`` buffers."""
        return {
            f"layer_{i}": layer.edge_mask.detach().clone()
            for i, layer in enumerate(self.layers)
        }

    def load_pruning_masks(self, masks: dict[str, torch.Tensor]) -> None:
        """Restore ``edge_mask`` buffers with strict key, shape, and dtype checks."""
        expected_keys = {f"layer_{i}" for i in range(len(self.layers))}
        if set(masks.keys()) != expected_keys:
            raise KeyError(
                f"Mask keys mismatch: expected {sorted(expected_keys)}, got {sorted(masks.keys())}."
            )
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                m = masks[f"layer_{i}"]
                if m.dtype != torch.float64:
                    raise TypeError(f"Mask layer_{i} must be torch.float64, got {m.dtype}.")
                if m.shape != layer.edge_mask.shape:
                    raise ValueError(
                        f"Mask layer_{i} shape mismatch: expected {tuple(layer.edge_mask.shape)}, "
                        f"got {tuple(m.shape)}."
                    )
                layer.edge_mask.copy_(m.to(device=layer.edge_mask.device))

    def count_active_params(self) -> int:
        """Return scalar parameter count across all unmasked edges plus node biases."""
        return sum(
            layer.active_edge_count() * layer.params_per_edge + layer.bias.numel()
            for layer in self.layers
        )

    def export_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture manifest for ``meta.json``."""
        return {
            "arch": self.architecture_name,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "hidden_dims": list(self.hidden_dims),
            "harmonics": self._harmonics,
            "alloc_params": self.count_allocated_params(),
            "active_params": self.count_active_params(),
        }