"""Smooth-activation Multi-Layer Perceptron (MLP) baseline in strict float64.

Implements ``MaskedLinear`` and ``MLP`` conforming to ``BaseNeuralEngine``:
- Infinitely differentiable ``SiLU`` activations (zero in-place ops) for stable
  2nd-order autograd inside ``HamiltonianWrapper`` and Implicit Midpoint solves.
- Identical activation L1 + Shannon entropy regularization via
  ``compute_l1_entropy`` (Phases 1–3).
- Global magnitude pruning over active weight entries in Phase 4 (biases remain
  unmasked), with honest active vs. allocated parameter accounting (Metric 1).
- Clean ``(num_hidden_layers, hidden_dim)`` parameterization ready for the
  Stage B capacity-ceiling elbow sweep.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from noethers_mandate.models.base import BaseNeuralEngine, compute_l1_entropy


class MaskedLinear(nn.Module):
    """Out-of-place ``float64`` linear layer with a persistent binary weight mask.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    """

    weight_mask: torch.Tensor

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        if not isinstance(in_features, int) or in_features < 1:
            raise ValueError(f"in_features must be an integer >= 1, got {in_features}.")
        if not isinstance(out_features, int) or out_features < 1:
            raise ValueError(f"out_features must be an integer >= 1, got {out_features}.")

        self.in_features: int = in_features
        self.out_features: int = out_features

        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float64))
        self.register_buffer(
            "weight_mask",
            torch.ones((out_features, in_features), dtype=torch.float64),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights via Xavier uniform and biases to zero in float64."""
        bound = math.sqrt(6.0 / float(self.in_features + self.out_features))
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``x @ (W * mask)^T + b`` strictly out-of-place."""
        return F.linear(x, self.weight * self.weight_mask, self.bias)

    def active_weight_count(self) -> int:
        """Return count of unmasked scalar weights (excluding bias)."""
        return int((self.weight_mask > 0.5).sum().item())


class MLP(BaseNeuralEngine):
    """Smooth ``SiLU`` MLP baseline for Symplectic and Unconstrained modes.

    Parameters
    ----------
    in_dim : int
        Phase-space input dimension ``D`` (e.g., 4, 6, or 60).
    out_dim : int
        Output dimension (``1`` for Symplectic HNNs, ``D`` for Unconstrained).
    hidden_dim : int
        Width of every hidden layer (Stage B grid: 64, 128, 256, 512).
    num_hidden_layers : int
        Number of hidden ``MaskedLinear + SiLU`` blocks (Stage B grid: 2, 3, 4).
    """

    architecture_name: str = "mlp"

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        if not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be an integer >= 1, got {hidden_dim}.")
        if not isinstance(num_hidden_layers, int) or num_hidden_layers < 1:
            raise ValueError(
                f"num_hidden_layers must be an integer >= 1, got {num_hidden_layers}."
            )

        self.hidden_dim: int = hidden_dim
        self.num_hidden_layers: int = num_hidden_layers
        self.act = nn.SiLU(inplace=False)

        dims = [in_dim] + [hidden_dim] * num_hidden_layers + [out_dim]
        self.layers = nn.ModuleList(
            [MaskedLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )

    def forward_with_reg(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute out-of-place forward pass returning ``(out, l1_reg, entropy_reg)``."""
        self._validate_input(x)

        h = x
        layer_norms: list[torch.Tensor] = []
        for layer in self.layers[:-1]:
            h = self.act(layer(h))
            layer_norms.append(h.abs().mean(dim=0))

        out = self.layers[-1](h)
        all_norms = torch.cat(layer_norms, dim=0)
        l1_reg, entropy_reg = compute_l1_entropy(all_norms)
        return out, l1_reg, entropy_reg

    # ------------------------------------------------------------------
    # Phase 4: Global Magnitude Pruning & Parameter Accounting
    # ------------------------------------------------------------------
    def compute_pruning_scores(
        self, x_val: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Return per-layer masked weight magnitudes ``|W * mask|``."""
        return [
            (layer.weight * layer.weight_mask).detach().abs()
            for layer in self.layers
        ]

    def apply_pruning_step(
        self,
        fraction: float,
        x_val: torch.Tensor | None = None,
    ) -> dict[str, int | float]:
        """Globally zero the weakest ``fraction`` of currently active weights.

        Uses exact index selection over flattened active entries so ties never
        over-prune, and leaves all biases unmasked.
        """
        if not isinstance(fraction, (int, float)) or not (0.0 < float(fraction) < 1.0):
            raise ValueError(f"fraction must be strictly in (0, 1), got {fraction}.")

        active_scores: list[torch.Tensor] = []
        active_refs: list[tuple[MaskedLinear, torch.Tensor]] = []

        for layer in self.layers:
            flat_mask = layer.weight_mask.reshape(-1)
            active_idx = torch.nonzero(flat_mask > 0.5, as_tuple=False).squeeze(-1)
            if active_idx.numel() > 0:
                flat_w = layer.weight.detach().abs().reshape(-1)
                active_scores.append(flat_w.index_select(0, active_idx))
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
                        flat_mask = layer.weight_mask.reshape(-1)
                        flat_mask[active_idx[layer_prune]] = 0.0

        active_params = self.count_active_params()
        alloc_params = self.count_allocated_params()
        return {
            "active_params": active_params,
            "alloc_params": alloc_params,
            "pct_pruned": 100.0 * (1.0 - active_params / float(max(alloc_params, 1))),
        }

    def get_pruning_masks(self) -> dict[str, torch.Tensor]:
        """Return detached clones of all ``weight_mask`` buffers."""
        return {
            f"layer_{i}": layer.weight_mask.detach().clone()
            for i, layer in enumerate(self.layers)
        }

    def load_pruning_masks(self, masks: dict[str, torch.Tensor]) -> None:
        """Restore ``weight_mask`` buffers with strict key, shape, and dtype checks."""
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
                if m.shape != layer.weight_mask.shape:
                    raise ValueError(
                        f"Mask layer_{i} shape mismatch: expected {tuple(layer.weight_mask.shape)}, "
                        f"got {tuple(m.shape)}."
                    )
                layer.weight_mask.copy_(m.to(device=layer.weight_mask.device))

    def count_active_params(self) -> int:
        """Return count of unmasked weights plus all biases."""
        return sum(
            layer.active_weight_count() + layer.bias.numel()
            for layer in self.layers
        )

    def export_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture manifest for ``meta.json``."""
        return {
            "arch": self.architecture_name,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "hidden_dim": self.hidden_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "activation": "silu",
            "alloc_params": self.count_allocated_params(),
            "active_params": self.count_active_params(),
        }
    