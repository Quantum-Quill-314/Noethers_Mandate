"""Cubic B-Spline Kolmogorov-Arnold Network (BSplineKAN) in strict float64.

Implements ``BSplineKANLayer`` and ``BSplineKAN`` conforming to
``BaseNeuralEngine``:
- Pure out-of-place Cox–de Boor recursion (zero in-place ops) for $C^2$-smooth
  cubic ($k = 3$) B-Splines on a fixed uniform grid ``[-3.0, 3.0]``.
- Smooth ``SiLU`` residual branch per edge for graceful out-of-grid behavior.
- Identical edge-activation L1 + Shannon entropy regularization via
  ``compute_l1_entropy`` (Phases 1–3).
- Function-preserving Phase 2 grid expansion (``G -> G_new``) via dense
  least-squares spline interpolation (``torch.linalg.lstsq``).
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


def _build_extended_grid(
    grid_size: int,
    spline_order: int,
    grid_range: tuple[float, float],
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a 1D extended uniform knot vector of length ``grid_size + 2*k + 1``."""
    g_min, g_max = float(grid_range[0]), float(grid_range[1])
    h = (g_max - g_min) / float(grid_size)
    return torch.linspace(
        g_min - spline_order * h,
        g_max + spline_order * h,
        steps=grid_size + 2 * spline_order + 1,
        dtype=torch.float64,
        device=device,
    )


def _eval_bspline_bases(
    x: torch.Tensor,
    grid: torch.Tensor,
    spline_order: int,
) -> torch.Tensor:
    """Evaluate all ``G + k`` B-spline basis functions via out-of-place Cox–de Boor.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape ``(B, in_features)`` in ``torch.float64``.
    grid : torch.Tensor
        1D extended knot vector of shape ``(G + 2k + 1,)`` in ``torch.float64``.
    spline_order : int
        Polynomial degree ``k`` (locked to ``3`` for cubic $C^2$ splines).

    Returns
    -------
    bases : torch.Tensor
        Basis evaluations of shape ``(B, in_features, G + k)`` in ``torch.float64``.
    """
    x_exp = x.unsqueeze(-1)  # (B, in_features, 1)
    g = grid.view(1, 1, -1)  # (1, 1, G + 2k + 1)

    # Order 0 indicator basis: (B, in_features, G + 2k)
    bases = ((x_exp >= g[:, :, :-1]) & (x_exp < g[:, :, 1:])).to(torch.float64)

    for d in range(1, spline_order + 1):
        left_num = x_exp - g[:, :, : -(d + 1)]
        left_den = g[:, :, d:-1] - g[:, :, : -(d + 1)]
        right_num = g[:, :, d + 1 :] - x_exp
        right_den = g[:, :, d + 1 :] - g[:, :, 1:-d]
        bases = (left_num / left_den) * bases[:, :, :-1] + (right_num / right_den) * bases[:, :, 1:]

    return bases


class BSplineKANLayer(nn.Module):
    """Single cubic B-Spline KAN layer with ``SiLU`` residual and binary edge mask.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    grid_size : int, default=5
        Number of uniform grid intervals ``G`` over ``grid_range``.
    spline_order : int, default=3
        B-Spline degree ``k`` (``3`` for cubic splines).
    grid_range : tuple[float, float], default=(-3.0, 3.0)
        Fixed domain bounds of the spline grid.
    """

    grid: torch.Tensor
    edge_mask: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
    ) -> None:
        super().__init__()
        if not isinstance(in_features, int) or in_features < 1:
            raise ValueError(f"in_features must be an integer >= 1, got {in_features}.")
        if not isinstance(out_features, int) or out_features < 1:
            raise ValueError(f"out_features must be an integer >= 1, got {out_features}.")
        if not isinstance(grid_size, int) or grid_size < 1:
            raise ValueError(f"grid_size must be an integer >= 1, got {grid_size}.")
        if not isinstance(spline_order, int) or spline_order < 1:
            raise ValueError(f"spline_order must be an integer >= 1, got {spline_order}.")
        if grid_range[0] >= grid_range[1]:
            raise ValueError(f"grid_range must satisfy low < high, got {grid_range}.")

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.grid_size: int = grid_size
        self.spline_order: int = spline_order
        self.grid_range: tuple[float, float] = (float(grid_range[0]), float(grid_range[1]))

        num_basis = grid_size + spline_order
        self.register_buffer(
            "grid",
            _build_extended_grid(grid_size, spline_order, self.grid_range),
        )
        self.register_buffer(
            "edge_mask",
            torch.ones((out_features, in_features), dtype=torch.float64),
        )

        self.base_weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.float64)
        )
        self.spline_weight = nn.Parameter(
            torch.empty((out_features, in_features, num_basis), dtype=torch.float64)
        )
        self.reset_parameters()

    @property
    def num_basis(self) -> int:
        """Number of B-spline basis functions per edge (``G + k``)."""
        return self.grid_size + self.spline_order

    @property
    def params_per_edge(self) -> int:
        """Trainable scalar parameters owned by each edge (``1 + G + k``)."""
        return 1 + self.num_basis

    def reset_parameters(self) -> None:
        """Initialize base weights via Xavier uniform and spline weights with small noise."""
        bound = math.sqrt(6.0 / float(self.in_features + self.out_features))
        spline_scale = 0.1 / math.sqrt(float(self.in_features * self.num_basis))
        with torch.no_grad():
            self.base_weight.uniform_(-bound, bound)
            self.spline_weight.normal_(0.0, spline_scale)

    def forward_edges(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute layer output ``(B, out)`` and per-edge activations ``(B, out, in)``."""
        bases = _eval_bspline_bases(x, self.grid, self.spline_order)  # (B, in, G+k)
        spline_edge = torch.einsum("big,oig->boi", bases, self.spline_weight)
        base_edge = self.base_weight.unsqueeze(0) * F.silu(x).unsqueeze(1)
        edge_out = (base_edge + spline_edge) * self.edge_mask.unsqueeze(0)
        return edge_out.sum(dim=2), edge_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute layer output ``(B, out_features)`` strictly out-of-place."""
        out, _ = self.forward_edges(x)
        return out

    def expand_grid(self, new_grid_size: int) -> None:
        """Refine grid ``G -> new_grid_size`` via least-squares spline interpolation."""
        if not isinstance(new_grid_size, int) or new_grid_size <= self.grid_size:
            raise ValueError(
                f"new_grid_size ({new_grid_size}) must be an integer > current grid_size ({self.grid_size})."
            )

        device = self.spline_weight.device
        n_samples = max(256, 16 * new_grid_size)
        x_sample = torch.linspace(
            self.grid_range[0],
            self.grid_range[1],
            steps=n_samples,
            dtype=torch.float64,
            device=device,
        ).unsqueeze(1)  # (S, 1)

        with torch.no_grad():
            old_bases = _eval_bspline_bases(x_sample, self.grid, self.spline_order).squeeze(1)
            new_grid = _build_extended_grid(
                new_grid_size, self.spline_order, self.grid_range, device=device
            )
            new_bases = _eval_bspline_bases(x_sample, new_grid, self.spline_order).squeeze(1)

            # Evaluate old splines on dense grid: (S, out * in)
            old_w = self.spline_weight.detach().reshape(-1, self.num_basis)  # (O*I, G_old+k)
            y_target = old_bases @ old_w.T  # (S, O*I)

            # Solve new_bases @ new_w^T ~= y_target
            sol = torch.linalg.lstsq(new_bases, y_target).solution  # (G_new+k, O*I)
            new_w = sol.T.reshape(
                self.out_features, self.in_features, new_grid_size + self.spline_order
            ).contiguous()

        self.grid_size = new_grid_size
        self.grid = new_grid
        self.spline_weight = nn.Parameter(new_w)

    def active_edge_count(self) -> int:
        """Return number of unmasked edges in this layer."""
        return int((self.edge_mask > 0.5).sum().item())


class BSplineKAN(BaseNeuralEngine):
    """Uniform cubic B-Spline KAN conforming to ``BaseNeuralEngine``.

    Parameters
    ----------
    in_dim : int
        Phase-space input dimension ``D`` (e.g., 4, 6, or 60).
    out_dim : int
        Output dimension (``1`` for Symplectic HNNs, ``D`` for Unconstrained).
    hidden_dims : list[int] | tuple[int, ...]
        Widths of each hidden layer (e.g., ``[16, 16]`` for a 2-hidden-layer KAN).
    grid_size : int, default=5
        Initial number of uniform grid intervals ``G``.
    spline_order : int, default=3
        B-Spline polynomial degree ``k`` (locked to ``3``).
    grid_range : tuple[float, float], default=(-3.0, 3.0)
        Fixed domain bounds of the spline grid.
    """

    architecture_name: str = "bspline_kan"

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        if not hidden_dims or any((not isinstance(w, int) or w < 1) for w in hidden_dims):
            raise ValueError(f"hidden_dims must be a non-empty sequence of ints >= 1, got {hidden_dims}.")

        self.hidden_dims: list[int] = list(hidden_dims)
        self._grid_size: int = grid_size
        self.spline_order: int = spline_order
        self.grid_range: tuple[float, float] = (float(grid_range[0]), float(grid_range[1]))

        dims = [in_dim, *self.hidden_dims, out_dim]
        self.layers = nn.ModuleList(
            [
                BSplineKANLayer(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=self.grid_range,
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
        return self._grid_size

    def expand_basis(self, new_resolution: int) -> bool:
        """Expand grid resolution ``G -> new_resolution`` across all layers."""
        for layer in self.layers:
            layer.expand_grid(new_resolution)
        self._grid_size = new_resolution
        return True

    # ------------------------------------------------------------------
    # Phase 4: Global Edge Pruning & Parameter Accounting
    # ------------------------------------------------------------------
    def compute_pruning_scores(
        self, x_val: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Compute per-layer validation activation L1 norms for every edge."""
        if x_val is None:
            raise ValueError("BSplineKAN requires x_val to compute edge activation L1 scores.")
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
        active_refs: list[tuple[BSplineKANLayer, torch.Tensor]] = []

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
        """Return scalar parameter count across all unmasked edges."""
        return sum(layer.active_edge_count() * layer.params_per_edge for layer in self.layers)

    def export_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture manifest for ``meta.json``."""
        return {
            "arch": self.architecture_name,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "hidden_dims": list(self.hidden_dims),
            "grid_size": self._grid_size,
            "spline_order": self.spline_order,
            "grid_range": list(self.grid_range),
            "alloc_params": self.count_allocated_params(),
            "active_params": self.count_active_params(),
        }