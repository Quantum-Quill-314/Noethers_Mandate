"""Exhaustive unit and edge-case tests for WavKANLayer and WavKAN."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.wav_kan import WavKAN, WavKANLayer, _mexican_hat
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper


def test_wav_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        WavKANLayer(0, 4)
    with pytest.raises(ValueError):
        WavKANLayer(4, 0)
    with pytest.raises(ValueError):
        WavKANLayer(4, 4, num_wavelets=0)
    with pytest.raises(ValueError):
        WavKANLayer(4, 4, min_scale=0.0)
    with pytest.raises(ValueError):
        WavKAN(in_dim=4, out_dim=1, hidden_dims=[])
    with pytest.raises(ValueError):
        WavKAN(in_dim=4, out_dim=1, hidden_dims=[8], num_wavelets=0)


def test_mexican_hat_and_softplus_scale_floor() -> None:
    """Verify Mexican Hat properties and strict a > a_min even for extreme raw_scale."""
    u = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    psi = _mexican_hat(u)
    assert torch.allclose(psi, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), atol=1e-15)

    layer = WavKANLayer(in_features=4, out_features=2, num_wavelets=3, min_scale=0.1)
    assert torch.allclose(layer.effective_scale(), torch.ones((2, 4, 3), dtype=torch.float64), atol=1e-12)

    # Extreme negative raw_scale must still stay strictly >= min_scale and NaN-free
    with torch.no_grad():
        layer.raw_scale.fill_(-100.0)
    eff = layer.effective_scale()
    assert bool((eff >= 0.1).all()) and torch.isfinite(eff).all()

    x = torch.randn((5, 4), dtype=torch.float64, requires_grad=True)
    y = layer(x)
    assert torch.isfinite(y).all()
    (y**2).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_wav_rejects_float32_and_bad_shapes() -> None:
    kan = WavKAN(in_dim=4, out_dim=1, hidden_dims=[8], num_wavelets=4)
    with pytest.raises(TypeError):
        kan(torch.zeros((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        kan(torch.zeros((4, 6), dtype=torch.float64))


def test_wav_param_counts_and_seeded_determinism() -> None:
    torch.manual_seed(69)
    k1 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], num_wavelets=4)
    torch.manual_seed(69)
    k2 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], num_wavelets=4)
    torch.manual_seed(420)
    k3 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], num_wavelets=4)

    # Edges: 4*12 + 12*12 + 12*1 = 204; params/edge = 3*4 = 12; biases = 12 + 12 + 1 = 25
    expected = 204 * 12 + 25
    assert k1.count_allocated_params() == expected
    assert k1.count_active_params() == expected
    assert k1.can_expand and k1.basis_resolution == 4

    x = torch.randn((8, 4), dtype=torch.float64)
    y1, l1, ent = k1.forward_with_reg(x)
    assert torch.allclose(y1, k1(x), atol=0.0, rtol=0.0)
    assert torch.allclose(y1, k2(x), atol=0.0, rtol=0.0)
    assert not torch.allclose(y1, k3(x))
    assert float(l1.item()) > 0.0 and torch.isfinite(ent)


def test_wav_phase2_zero_padding_preserves_function_to_machine_precision() -> None:
    """Expanding wavelets M=3 -> M=7 via zero-padded weights must preserve output to ~1e-15."""
    torch.manual_seed(67)
    kan = WavKAN(in_dim=4, out_dim=4, hidden_dims=[10], num_wavelets=3)
    x = torch.randn((32, 4), dtype=torch.float64)

    with torch.no_grad():
        y_before = kan(x).clone()

    with pytest.raises(ValueError):
        kan.expand_basis(3)

    assert kan.expand_basis(7) is True
    assert kan.basis_resolution == 7
    # Edges: 4*10 + 10*4 = 80; params/edge = 3*7 = 21; biases = 10 + 4 = 14
    assert kan.count_allocated_params() == 80 * 21 + 14
    assert kan.count_active_params() == 80 * 21 + 14

    with torch.no_grad():
        y_after = kan(x)
    assert torch.allclose(y_before, y_after, atol=1e-14, rtol=1e-14)


def test_wav_phase4_global_edge_pruning_and_zero_grad() -> None:
    """Global edge pruning must silence weakest edges, block all 3 param grads, and save/load."""
    torch.manual_seed(69)
    kan = WavKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], num_wavelets=4)
    x_val = torch.randn((32, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        kan.apply_pruning_step(0.20, x_val=None)

    total_edges = 4 * 8 + 8 * 8 + 8 * 1  # 104
    ppe = 3 * 4  # 12
    total_biases = 8 + 8 + 1  # 17

    stats1 = kan.apply_pruning_step(0.20, x_val=x_val)
    pruned_r1 = round(0.20 * total_edges)
    assert stats1["active_params"] == (total_edges - pruned_r1) * ppe + total_biases

    # Masked edges must receive EXACTLY zero gradient on weight, raw_scale, and translation
    loss = (kan(x_val) ** 2).sum()
    loss.backward()
    for layer in kan.layers:
        dead = layer.edge_mask < 0.5
        if bool(dead.any()):
            assert torch.all(layer.weight.grad[dead] == 0.0)
            assert torch.all(layer.raw_scale.grad[dead] == 0.0)
            assert torch.all(layer.translation.grad[dead] == 0.0)

    # Mask save/load parity & bad-mask rejection
    kan2 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], num_wavelets=4)
    kan2.load_state_dict(kan.state_dict())
    masks = kan.get_pruning_masks()
    kan2.load_pruning_masks(masks)
    assert torch.allclose(kan(x_val), kan2(x_val), atol=1e-14)

    with pytest.raises(KeyError):
        kan2.load_pruning_masks({"bad": masks["layer_0"]})


def test_wav_wrappers_and_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """Symplectic WavKAN must match Tier 1 (unrolled) and Tier 2 (IFT) gradients."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    e1 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[8], num_wavelets=4)
    e2 = WavKAN(in_dim=4, out_dim=1, hidden_dims=[8], num_wavelets=4)
    e2.load_state_dict(e1.state_dict())

    hnn1 = HamiltonianWrapper(e1)
    hnn2 = HamiltonianWrapper(e2)

    im_unrolled = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    im_ift = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="ift"))

    z1, _ = im_unrolled.step(z0, dt=0.02, f=hnn1, s_state=s_state)
    z2, _ = im_ift.step(z0, dt=0.02, f=hnn2, s_state=s_state)
    assert torch.allclose(z1, z2, atol=1e-12)

    (z1**2).sum().backward()
    (z2**2).sum().backward()
    last_bias_name = f"layers.{len(e1.layers) - 1}.bias"
    for (name, p1), (_, p2) in zip(e1.named_parameters(), e2.named_parameters()):
        if name == last_bias_name:
            # Additive constant to H_theta vanishes under grad_z H (gauge freedom)
            assert p1.grad is None and p2.grad is None
        else:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-10)

    # Unconstrained WavKAN sanity
    u_eng = WavKAN(in_dim=4, out_dim=4, hidden_dims=[8], num_wavelets=4)
    u_net = UnconstrainedWrapper(u_eng)
    dz, l1, ent = u_net.forward_with_reg(z0)
    ((dz**2).mean() + 1e-3 * (l1 + ent)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u_eng.parameters())