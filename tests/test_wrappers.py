"""Rigorous unit tests for CanonicalNormalizer, HamiltonianWrapper, and UnconstrainedWrapper."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.base import BaseNeuralEngine, compute_l1_entropy
from noethers_mandate.models.wrappers import (
    CanonicalNormalizer,
    HamiltonianWrapper,
    UnconstrainedWrapper,
)


class _DummyQuadraticEngine(BaseNeuralEngine):
    """Analytically tractable float64 engine for exact chain-rule & autograd tests."""

    architecture_name = "dummy_quad"

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, in_dim * out_dim, dtype=torch.float64).reshape(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim, dtype=torch.float64))

    def forward_with_reg(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._validate_input(x)
        # Smooth quadratic energy / vector field: 0.5 * (x^2 @ W^T) + b
        out = 0.5 * (x * x) @ self.weight.T + self.bias
        l1, ent = compute_l1_entropy(x.abs().mean(dim=0))
        return out, l1, ent

    def compute_pruning_scores(self, x_val: torch.Tensor | None = None) -> list[torch.Tensor]:
        return [self.weight.detach().abs()]

    def apply_pruning_step(
        self, fraction: float, x_val: torch.Tensor | None = None
    ) -> dict[str, int | float]:
        return {"active_params": self.count_active_params(), "alloc_params": self.count_allocated_params(), "pct_pruned": 0.0}

    def get_pruning_masks(self) -> dict[str, torch.Tensor]:
        return {}

    def load_pruning_masks(self, masks: dict[str, torch.Tensor]) -> None:
        pass

    def count_active_params(self) -> int:
        return self.count_allocated_params()

    def export_config(self) -> dict[str, Any]:
        return {"arch": self.architecture_name, "in_dim": self.in_dim, "out_dim": self.out_dim}


def test_normalizer_rejects_bad_inputs() -> None:
    with pytest.raises(TypeError):
        CanonicalNormalizer(dim=4, mean=torch.zeros(4, dtype=torch.float32))
    with pytest.raises(ValueError):
        CanonicalNormalizer(dim=4, scale=torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64))


def test_wrapper_contract_validation() -> None:
    with pytest.raises(ValueError):
        HamiltonianWrapper(_DummyQuadraticEngine(in_dim=4, out_dim=4))
    with pytest.raises(ValueError):
        UnconstrainedWrapper(_DummyQuadraticEngine(in_dim=4, out_dim=1))

    hnn = HamiltonianWrapper(_DummyQuadraticEngine(in_dim=4, out_dim=1))
    with pytest.raises(TypeError):
        hnn(torch.zeros((3, 4), dtype=torch.float32))


def test_hamiltonian_wrapper_exact_chain_rule_and_zero_divergence() -> None:
    """Non-uniform mean/scale must preserve exact Hamilton equations and div(f) == 0."""
    engine = _DummyQuadraticEngine(in_dim=4, out_dim=1)
    mean = torch.tensor([0.3, -0.7, 1.2, -0.4], dtype=torch.float64)
    scale = torch.tensor([0.5, 2.0, 1.5, 0.25], dtype=torch.float64)
    hnn = HamiltonianWrapper(engine, mean=mean, scale=scale)

    z = torch.tensor([[0.8, -0.2, 0.5, 1.1], [-0.4, 0.9, -1.3, 0.2]], dtype=torch.float64)
    dz = hnn(z)

    # Exact analytical derivative of H(z) = 0.5 * sum_i w_i * ((z_i - mu_i) / s_i)^2
    w = engine.weight[0]
    grad_exact = w * (z - mean) / (scale * scale)
    dz_exact = torch.cat((grad_exact[:, 2:], -grad_exact[:, :2]), dim=1)
    assert torch.allclose(dz, dz_exact, atol=1e-13, rtol=1e-13)

    # Verify exact zero divergence: tr(df/dz) == 0
    z_req = z.clone().requires_grad_(True)
    f_z = hnn(z_req)
    div = torch.zeros(z.shape[0], dtype=torch.float64)
    for i in range(4):
        grad_i = torch.autograd.grad(f_z[:, i].sum(), z_req, retain_graph=True)[0]
        div = div + grad_i[:, i]
    assert torch.allclose(div, torch.zeros_like(div), atol=1e-13)


def test_hamiltonian_wrapper_second_order_param_gradients() -> None:
    """Phase 1 derivative loss must backpropagate cleanly to engine weights."""
    engine = _DummyQuadraticEngine(in_dim=4, out_dim=1)
    hnn = HamiltonianWrapper(engine)
    z = torch.randn((8, 4), dtype=torch.float64)
    target = torch.randn((8, 4), dtype=torch.float64)

    dz, l1, ent = hnn.forward_with_reg(z)
    loss = ((dz - target) ** 2).mean() + 1e-3 * (l1 + ent)
    loss.backward()

    assert engine.weight.grad is not None
    assert torch.isfinite(engine.weight.grad).all()
    assert float(engine.weight.grad.abs().sum().item()) > 0.0


def test_hamiltonian_wrapper_safe_under_no_grad() -> None:
    """Eval rollouts inside torch.no_grad() must compute grad_z H without crashing."""
    hnn = HamiltonianWrapper(_DummyQuadraticEngine(in_dim=4, out_dim=1))
    z = torch.randn((5, 4), dtype=torch.float64)

    with torch.no_grad():
        dz = hnn(z)
        dz_r, l1, ent = hnn.forward_with_reg(z)

    assert dz.shape == (5, 4) and dz.dtype == torch.float64
    assert not dz.requires_grad and not dz_r.requires_grad
    assert torch.allclose(dz, dz_r, atol=1e-14)
    assert torch.isfinite(l1) and torch.isfinite(ent)


def test_wrappers_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """HamiltonianWrapper must match Tier 1 (unrolled) and Tier 2 (IFT) gradients."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)
    mean = torch.tensor([0.1, -0.2, 0.3, -0.1], dtype=torch.float64)
    scale = torch.tensor([1.2, 0.8, 1.1, 0.9], dtype=torch.float64)

    eng1 = _DummyQuadraticEngine(in_dim=4, out_dim=1)
    eng2 = _DummyQuadraticEngine(in_dim=4, out_dim=1)
    eng2.load_state_dict(eng1.state_dict())

    hnn1 = HamiltonianWrapper(eng1, mean=mean, scale=scale)
    hnn2 = HamiltonianWrapper(eng2, mean=mean, scale=scale)

    im_unrolled = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    im_ift = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="ift"))

    z1, _ = im_unrolled.step(z0, dt=0.05, f=hnn1, s_state=s_state)
    z2, _ = im_ift.step(z0, dt=0.05, f=hnn2, s_state=s_state)
    assert torch.allclose(z1, z2, atol=1e-12)

    (z1 ** 2).sum().backward()
    (z2 ** 2).sum().backward()
    assert torch.allclose(eng1.weight.grad, eng2.weight.grad, atol=1e-10)