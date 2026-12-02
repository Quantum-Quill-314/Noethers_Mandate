"""Exhaustive unit and edge-case tests for MaskedLinear and MLP."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.mlp import MLP, MaskedLinear
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper


def test_mlp_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        MaskedLinear(0, 8)
    with pytest.raises(ValueError):
        MaskedLinear(8, 0)
    with pytest.raises(ValueError):
        MLP(in_dim=4, out_dim=1, hidden_dim=0, num_hidden_layers=2)
    with pytest.raises(ValueError):
        MLP(in_dim=4, out_dim=1, hidden_dim=16, num_hidden_layers=0)


def test_mlp_rejects_float32_and_bad_shapes() -> None:
    mlp = MLP(in_dim=4, out_dim=1, hidden_dim=16, num_hidden_layers=2)
    with pytest.raises(TypeError):
        mlp(torch.zeros((5, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        mlp(torch.zeros((5, 6), dtype=torch.float64))
    with pytest.raises(ValueError):
        mlp(torch.zeros((4,), dtype=torch.float64))


@pytest.mark.parametrize("depth", [2, 3, 4])
@pytest.mark.parametrize("width", [64, 128, 256])
def test_stage_b_elbow_grid_exact_param_counts(depth: int, width: int) -> None:
    """Verify exact dense parameter counts across the entire Stage B Hénon-Heiles grid."""
    mlp = MLP(in_dim=4, out_dim=1, hidden_dim=width, num_hidden_layers=depth)
    expected = (
        (4 * width + width)
        + (depth - 1) * (width * width + width)
        + (width * 1 + 1)
    )
    assert mlp.count_allocated_params() == expected
    assert mlp.count_active_params() == expected
    assert mlp.sparsity_ratio() == 0.0
    assert not mlp.can_expand
    assert mlp.basis_resolution is None
    assert mlp.expand_basis(10) is False


def test_mlp_forward_and_reg_parity_and_seeded_determinism() -> None:
    """Same seed must produce bitwise-identical weights; different seeds must differ."""
    torch.manual_seed(69)
    m1 = MLP(in_dim=4, out_dim=4, hidden_dim=32, num_hidden_layers=2)
    torch.manual_seed(69)
    m2 = MLP(in_dim=4, out_dim=4, hidden_dim=32, num_hidden_layers=2)
    torch.manual_seed(420)
    m3 = MLP(in_dim=4, out_dim=4, hidden_dim=32, num_hidden_layers=2)

    x = torch.randn((10, 4), dtype=torch.float64)
    y1, l1, ent = m1.forward_with_reg(x)
    y1_plain = m1(x)
    y2 = m2(x)
    y3 = m3(x)

    assert torch.allclose(y1, y1_plain, atol=0.0, rtol=0.0)
    assert torch.allclose(y1, y2, atol=0.0, rtol=0.0)
    assert not torch.allclose(y1, y3)
    assert y1.dtype == torch.float64 and l1.dtype == torch.float64 and ent.dtype == torch.float64
    assert float(l1.item()) > 0.0 and torch.isfinite(ent)


def test_mlp_global_pruning_exactness_ties_and_zero_grad_masking() -> None:
    """Global pruning must zero exact k smallest weights, handle ties, and block gradients."""
    torch.manual_seed(67)
    mlp = MLP(in_dim=4, out_dim=1, hidden_dim=8, num_hidden_layers=2)

    total_weights = sum(layer.weight.numel() for layer in mlp.layers)
    total_biases = sum(layer.bias.numel() for layer in mlp.layers)
    assert mlp.count_allocated_params() == total_weights + total_biases

    # Invalid fractions
    with pytest.raises(ValueError):
        mlp.apply_pruning_step(0.0)
    with pytest.raises(ValueError):
        mlp.apply_pruning_step(1.0)

    # Round 1: prune 20%
    stats1 = mlp.apply_pruning_step(0.20)
    pruned_r1 = round(0.20 * total_weights)
    assert stats1["active_params"] == (total_weights - pruned_r1) + total_biases

    # Verify the pruned weights were genuinely <= every surviving weight
    dead_mags = []
    alive_mags = []
    for layer in mlp.layers:
        m = layer.weight_mask > 0.5
        dead_mags.append(layer.weight.detach().abs()[~m])
        alive_mags.append(layer.weight.detach().abs()[m])
    assert float(torch.cat(dead_mags).max().item()) <= float(torch.cat(alive_mags).min().item())

    # Verify masked weights receive EXACTLY zero gradient during backprop
    x = torch.randn((6, 4), dtype=torch.float64)
    loss = (mlp(x) ** 2).sum()
    loss.backward()
    for layer in mlp.layers:
        dead = layer.weight_mask < 0.5
        if bool(dead.any()):
            assert torch.all(layer.weight.grad[dead] == 0.0)

    # Round 2: prune another 20% of *remaining* active weights (no re-pruning dead ones)
    rem_before = total_weights - pruned_r1
    stats2 = mlp.apply_pruning_step(0.20)
    pruned_r2 = round(0.20 * rem_before)
    assert stats2["active_params"] == (rem_before - pruned_r2) + total_biases

    # Tie-handling edge case: force all surviving weights to identical magnitude
    with torch.no_grad():
        for layer in mlp.layers:
            layer.weight.fill_(0.5)
    rem_before_ties = rem_before - pruned_r2
    stats3 = mlp.apply_pruning_step(0.25)
    pruned_r3 = round(0.25 * rem_before_ties)
    assert stats3["active_params"] == (rem_before_ties - pruned_r3) + total_biases


def test_mlp_pruning_mask_save_load_and_validation() -> None:
    torch.manual_seed(69)
    m1 = MLP(in_dim=4, out_dim=1, hidden_dim=8, num_hidden_layers=2)
    m2 = MLP(in_dim=4, out_dim=1, hidden_dim=8, num_hidden_layers=2)
    m2.load_state_dict(m1.state_dict())

    m1.apply_pruning_step(0.30)
    masks = m1.get_pruning_masks()
    m2.load_pruning_masks(masks)

    x = torch.randn((5, 4), dtype=torch.float64)
    assert torch.allclose(m1(x), m2(x), atol=1e-14)
    assert m1.count_active_params() == m2.count_active_params()

    # Reject bad key / dtype / shape
    with pytest.raises(KeyError):
        m2.load_pruning_masks({"wrong_key": masks["layer_0"]})
    bad_dtype = dict(masks)
    bad_dtype["layer_0"] = masks["layer_0"].to(torch.float32)
    with pytest.raises(TypeError):
        m2.load_pruning_masks(bad_dtype)
    bad_shape = dict(masks)
    bad_shape["layer_0"] = torch.ones((1, 1), dtype=torch.float64)
    with pytest.raises(ValueError):
        m2.load_pruning_masks(bad_shape)


def test_mlp_wrappers_and_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """Both Symplectic and Unconstrained MLPs must pass 2nd-order autograd and IFT parity."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    # 1. Symplectic HNN MLP: Tier 1 vs Tier 2 IFT parity
    e1 = MLP(in_dim=4, out_dim=1, hidden_dim=16, num_hidden_layers=2)
    e2 = MLP(in_dim=4, out_dim=1, hidden_dim=16, num_hidden_layers=2)
    e2.load_state_dict(e1.state_dict())

    hnn1 = HamiltonianWrapper(e1)
    hnn2 = HamiltonianWrapper(e2)

    im_unrolled = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    im_ift = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="ift"))

    z1, _ = im_unrolled.step(z0, dt=0.02, f=hnn1, s_state=s_state)
    z2, _ = im_ift.step(z0, dt=0.02, f=hnn2, s_state=s_state)
    assert torch.allclose(z1, z2, atol=1e-12)

    (z1 ** 2).sum().backward()
    (z2 ** 2).sum().backward()
    for (name, p1), (_, p2) in zip(e1.named_parameters(), e2.named_parameters()):
        if name == f"layers.{e1.num_hidden_layers}.bias":
            # Additive constant to H_theta vanishes under grad_z H (gauge freedom)
            assert p1.grad is None and p2.grad is None
        else:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-10)

    # 2. Unconstrained MLP: forward + backward sanity
    u_eng = MLP(in_dim=4, out_dim=4, hidden_dim=16, num_hidden_layers=2)
    u_net = UnconstrainedWrapper(u_eng)
    dz, l1, ent = u_net.forward_with_reg(z0)
    ((dz ** 2).mean() + 1e-3 * (l1 + ent)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u_eng.parameters())