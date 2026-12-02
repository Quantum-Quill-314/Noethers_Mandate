r"""Wavelet Kolmogorov-Arnold Network (WavKAN) in strict float64.

Implements ``WavKANLayer`` and ``WavKAN`` conforming to ``BaseNeuralEngine``:
- Mexican Hat (Ricker) mother wavelet $\psi(u) = (1 - u^2)\exp(-u^2 / 2)$
  evaluated strictly out-of-place in ``torch.float64`` ($C^\infty$-smooth
  everywhere, zero in-place ops).
- Smooth softplus-guarded scale floor $a = a_{\min} + \text{softplus}(\tilde{a})$
  with $a_{\min} = 0.1$ to prevent $a \to 0$ stiffness singularities without
  hard-clamp derivative corners.
- Pure wavelet edges (no ``SiLU`` residual branch) with an unmasked node-level
  ``bias`` per layer, giving ``3 * M`` trainable parameters per edge.
- Identical edge-activation L1 + Shannon entropy regularization via
  ``compute_l1_entropy`` (Phases 1–3).
- Function-preserving Phase 2 resolution expansion (``M -> M_new``) via
  zero-padding newly appended wavelet weights.
- Phase 4 global edge pruning ranked by validation activation L1 norm, with
  honest active vs. allocated parameter accounting (Metric 1).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from noethers_mandate.models.base import BaseNeuralEngine, compute_l1_entropy


def _mexican_hat(u: torch.Tensor) -> torch.Tensor:
    """Evaluate the $C^\\infty$ Mexican Hat (Ricker) mother wavelet out-of-place."""
    u2 = u * u
    return (1.0 - u2) * torch.exp(-0.5 * u2)


class WavKANLayer(nn.Module):
    """Single Mexican Hat Wavelet KAN layer with softplus scale floor and edge mask.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    num_wavelets : int, default=4
        Number of localized wavelets ``M >= 1`` per edge.
    min_scale : float, default=0.1
        Strict positive lower bound ``a_min`` enforced via ``softplus``.
    """

    edge_mask: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_wavelets: int = 4,
        min_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if not isinstance(in_features, int) or in_features < 1:
            raise ValueError(f"in_features must be an integer >= 1, got {in_features}.")
        if not isinstance(out_features, int) or out_features < 1:
            raise ValueError(f"out_features must be an integer >= 1, got {out_features}.")
        if not isinstance(num_wavelets, int) or num_wavelets < 1:
            raise ValueError(f"num_wavelets must be an integer >= 1, got {num_wavelets}.")
        if not isinstance(min_scale, (int, float)) or float(min_scale) <= 0.0:
            raise ValueError(f"min_scale must be strictly positive, got {min_scale}.")

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.num_wavelets: int = num_wavelets
        self.min_scale: float = float(min_scale)

        self.register_buffer(
            "edge_mask",
            torch.ones((out_features, in_features), dtype=torch.float64),
        )

        shape = (out_features, in_features, num_wavelets)
        self.weight = nn.Parameter(torch.empty(shape, dtype=torch.float64))
        self.raw_scale = nn.Parameter(torch.empty(shape, dtype=torch.float64))
        self.translation = nn.Parameter(torch.empty(shape, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float64))
        self.reset_parameters()

    @property
    def params_per_edge(self) -> int:
        """Trainable scalar parameters owned by each edge (``3 * M``)."""
        return 3 * self.num_wavelets

    def _init_raw_scale_value(self) -> float:
        """Compute ``raw_scale`` center so initial ``a = min_scale + softplus(raw) ~= 1.0``."""
        target_sp = max(1.0 - self.min_scale, 0.5)
        return math.log(math.expm1(target_sp))

    def reset_parameters(self) -> None:
        """Initialize weights, softplus scales (~1.0), and translations in ``[-2, 2]``."""
        std = 1.0 / math.sqrt(float(self.in_features * self.num_wavelets))
        raw_center = self._init_raw_scale_value()
        with torch.no_grad():
            self.weight.normal_(0.0, std)
            self.raw_scale.fill_(raw_center)
            self.translation.uniform_(-2.0, 2.0)
            self.bias.zero_()

    def effective_scale(self) -> torch.Tensor:
        """Return strictly positive scales ``a = a_min + softplus(raw_scale)``."""
        return self.min_scale + F.softplus(self.raw_scale)

    def forward_edges(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute layer output ``(B, out)`` and per-edge activations ``(B, out, in)``."""
        # x: (B, in) -> (B, 1, in, 1)
        x_exp = x.unsqueeze(1).unsqueeze(-1)
        scale = self.effective_scale().unsqueeze(0)        # (1, out, in, M)
        trans = self.translation.unsqueeze(0)              # (1, out, in, M)

        u = (x_exp - trans) / scale
        psi = _mexican_hat(u) / torch.sqrt(scale)          # (B, out, in, M)
        edge_out = (psi * self.weight.unsqueeze(0)).sum(dim=-1)
        edge_out = edge_out * self.edge_mask.unsqueeze(0)
        out = edge_out.sum(dim=2) + self.bias.unsqueeze(0)
        return out, edge_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute layer output ``(B, out_features)`` strictly out-of-place."""
        out, _ = self.forward_edges(x)
        return out

    def expand_wavelets(self, new_num_wavelets: int) -> None:
        """Expand wavelet count ``M -> new_num_wavelets`` via zero-padded weights."""
        if not isinstance(new_num_wavelets, int) or new_num_wavelets <= self.num_wavelets:
            raise ValueError(
                f"new_num_wavelets ({new_num_wavelets}) must be an integer > current "
                f"num_wavelets ({self.num_wavelets})."
            )

        pad_size = new_num_wavelets - self.num_wavelets
        device = self.weight.device
        pad_shape = (self.out_features, self.in_features, pad_size)
        raw_center = self._init_raw_scale_value()

        with torch.no_grad():
            pad_w = torch.zeros(pad_shape, dtype=torch.float64, device=device)
            pad_raw_s = torch.full(pad_shape, raw_center, dtype=torch.float64, device=device)
            pad_trans = torch.empty(pad_shape, dtype=torch.float64, device=device).uniform_(-2.0, 2.0)

            new_w = torch.cat((self.weight.detach(), pad_w), dim=-1).contiguous()
            new_raw_s = torch.cat((self.raw_scale.detach(), pad_raw_s), dim=-1).contiguous()
            new_trans = torch.cat((self.translation.detach(), pad_trans), dim=-1).contiguous()

        self.num_wavelets = new_num_wavelets
        self.weight = nn.Parameter(new_w)
        self.raw_scale = nn.Parameter(new_raw_s)
        self.translation = nn.Parameter(new_trans)

    def active_edge_count(self) -> int:
        """Return number of unmasked edges in this layer."""
        return int((self.edge_mask > 0.5).sum().item())


class WavKAN(BaseNeuralEngine):
    """Uniform Mexican Hat Wavelet KAN conforming to ``BaseNeuralEngine``.

    Parameters
    ----------
    in_dim : int
        Phase-space input dimension ``D`` (e.g., 4, 6, or 60).
    out_dim : int
        Output dimension (``1`` for Symplectic HNNs, ``D`` for Unconstrained).
    hidden_dims : list[int] | tuple[int, ...]
        Widths of each hidden layer (e.g., ``[16, 16]``).
    num_wavelets : int, default=4
        Initial number of Mexican Hat wavelets ``M >= 1`` per edge.
    min_scale : float, default=0.1
        Strict positive lower bound ``a_min`` enforced via ``softplus``.
    """

    architecture_name: str = "wav_kan"

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        num_wavelets: int = 4,
        min_scale: float = 0.1,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        if not hidden_dims or any((not isinstance(w, int) or w < 1) for w in hidden_dims):
            raise ValueError(
                f"hidden_dims must be a non-empty sequence of ints >= 1, got {hidden_dims}."
            )
        if not isinstance(num_wavelets, int) or num_wavelets < 1:
            raise ValueError(f"num_wavelets must be an integer >= 1, got {num_wavelets}.")

        self.hidden_dims: list[int] = list(hidden_dims)
        self._num_wavelets: int = num_wavelets
        self.min_scale: float = float(min_scale)

        dims = [in_dim, *self.hidden_dims, out_dim]
        self.layers = nn.ModuleList(
            [
                WavKANLayer(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    num_wavelets=num_wavelets,
                    min_scale=self.min_scale,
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
        return self._num_wavelets

    def expand_basis(self, new_resolution: int) -> bool:
        """Expand wavelet count ``M -> new_resolution`` across all layers."""
        for layer in self.layers:
            layer.expand_wavelets(new_resolution)
        self._num_wavelets = new_resolution
        return True

    # ------------------------------------------------------------------
    # Phase 4: Global Edge Pruning & Parameter Accounting
    # ------------------------------------------------------------------
    def compute_pruning_scores(
        self, x_val: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Compute per-layer validation activation L1 norms for every edge."""
        if x_val is None:
            raise ValueError("WavKAN requires x_val to compute edge activation L1 scores.")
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
        active_refs: list[tuple[WavKANLayer, torch.Tensor]] = []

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
            "num_wavelets": self._num_wavelets,
            "mother_wavelet": "mexican_hat",
            "min_scale": self.min_scale,
            "alloc_params": self.count_allocated_params(),
            "active_params": self.count_active_params(),
        }