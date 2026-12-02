"""Exhaustive unit and edge-case tests for FourierKANLayer and FourierKAN."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.fourier_kan import FourierKAN, FourierKANLayer
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper


def test_fourier_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        FourierKANLayer(0, 4)
    with pytest.raises(ValueError):
        FourierKANLayer(4, 0)
    with pytest.raises(ValueError):
        FourierKANLayer(4, 4, harmonics=0)
    with pytest.raises(ValueError):
        FourierKAN(in_dim=4, out_dim=1, hidden_dims=[])
    with pytest.raises(ValueError):
        FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8], harmonics=0)


def test_fourier_exact_trigonometric_evaluation() -> None:
    """Verify FourierKANLayer matches explicit sum_n [a_n cos(nx) + b_n sin(nx)] + bias."""
    torch.manual_seed(69)
    layer = FourierKANLayer(in_features=3, out_features=2, harmonics=3)
    with torch.no_grad():
        layer.bias.copy_(torch.tensor([0.25, -0.75], dtype=torch.float64))

    x = torch.tensor([[0.4, -1.2, 2.7], [-0.8, 0.0, 3.1]], dtype=torch.float64)
    y_layer = layer(x)

    y_exact = layer.bias.unsqueeze(0).expand(2, 2).clone()
    for n in range(1, 4):
        y_exact = (
            y_exact
            + torch.cos(n * x) @ layer.cos_weight[:, :, n - 1].T
            + torch.sin(n * x) @ layer.sin_weight[:, :, n - 1].T
        )
    assert torch.allclose(y_layer, y_exact, atol=1e-14, rtol=1e-14)


def test_fourier_unbounded_inputs_remain_smooth_and_finite() -> None:
    """Large out-of-range inputs must stay finite under 2nd-order HNN autograd."""
    torch.manual_seed(69)
    kan = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8], harmonics=5)
    hnn = HamiltonianWrapper(kan)

    z_far = torch.tensor(
        [[1e3, -1e3, 250.0, -500.0], [0.0, 1.0, -2.0, 3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    dz = hnn(z_far)
    assert torch.isfinite(dz).all()

    (dz**2).sum().backward()
    for name, p in kan.named_parameters():
        if name == f"layers.{len(kan.layers) - 1}.bias":
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_fourier_rejects_float32_and_bad_shapes() -> None:
    kan = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8], harmonics=4)
    with pytest.raises(TypeError):
        kan(torch.zeros((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        kan(torch.zeros((4, 6), dtype=torch.float64))


def test_fourier_param_counts_and_seeded_determinism() -> None:
    torch.manual_seed(69)
    k1 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], harmonics=4)
    torch.manual_seed(69)
    k2 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], harmonics=4)
    torch.manual_seed(420)
    k3 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], harmonics=4)

    # Edges: 4*12 + 12*12 + 12*1 = 204; params/edge = 2*4 = 8; biases = 12 + 12 + 1 = 25
    expected = 204 * 8 + 25
    assert k1.count_allocated_params() == expected
    assert k1.count_active_params() == expected
    assert k1.can_expand and k1.basis_resolution == 4

    x = torch.randn((8, 4), dtype=torch.float64)
    y1, l1, ent = k1.forward_with_reg(x)
    assert torch.allclose(y1, k1(x), atol=0.0, rtol=0.0)
    assert torch.allclose(y1, k2(x), atol=0.0, rtol=0.0)
    assert not torch.allclose(y1, k3(x))
    assert float(l1.item()) > 0.0 and torch.isfinite(ent)


def test_fourier_phase2_zero_padding_preserves_function_to_machine_precision() -> None:
    """Expanding harmonics N=3 -> N=8 via zero-padding must preserve output to ~1e-15."""
    torch.manual_seed(67)
    kan = FourierKAN(in_dim=4, out_dim=4, hidden_dims=[10], harmonics=3)
    x = torch.randn((32, 4), dtype=torch.float64)

    with torch.no_grad():
        y_before = kan(x).clone()

    with pytest.raises(ValueError):
        kan.expand_basis(3)

    assert kan.expand_basis(8) is True
    assert kan.basis_resolution == 8
    # Edges: 4*10 + 10*4 = 80; params/edge = 2*8 = 16; biases = 10 + 4 = 14
    assert kan.count_allocated_params() == 80 * 16 + 14
    assert kan.count_active_params() == 80 * 16 + 14

    with torch.no_grad():
        y_after = kan(x)
    assert torch.allclose(y_before, y_after, atol=1e-14, rtol=1e-14)


def test_fourier_phase4_global_edge_pruning_and_zero_grad() -> None:
    """Global edge pruning must silence weakest edges, block gradients, and save/load."""
    torch.manual_seed(69)
    kan = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], harmonics=4)
    x_val = torch.randn((32, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        kan.apply_pruning_step(0.20, x_val=None)

    total_edges = 4 * 8 + 8 * 8 + 8 * 1  # 104
    ppe = 2 * 4  # 8
    total_biases = 8 + 8 + 1  # 17

    stats1 = kan.apply_pruning_step(0.20, x_val=x_val)
    pruned_r1 = round(0.20 * total_edges)
    assert stats1["active_params"] == (total_edges - pruned_r1) * ppe + total_biases

    # Masked edges must receive EXACTLY zero gradient on both cos_weight and sin_weight
    loss = (kan(x_val) ** 2).sum()
    loss.backward()
    for layer in kan.layers:
        dead = layer.edge_mask < 0.5
        if bool(dead.any()):
            assert torch.all(layer.cos_weight.grad[dead] == 0.0)
            assert torch.all(layer.sin_weight.grad[dead] == 0.0)

    # Mask save/load parity & bad-mask rejection
    kan2 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], harmonics=4)
    kan2.load_state_dict(kan.state_dict())
    masks = kan.get_pruning_masks()
    kan2.load_pruning_masks(masks)
    assert torch.allclose(kan(x_val), kan2(x_val), atol=1e-14)

    with pytest.raises(KeyError):
        kan2.load_pruning_masks({"bad": masks["layer_0"]})


def test_fourier_wrappers_and_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """Symplectic FourierKAN must match Tier 1 (unrolled) and Tier 2 (IFT) gradients."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    e1 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8], harmonics=4)
    e2 = FourierKAN(in_dim=4, out_dim=1, hidden_dims=[8], harmonics=4)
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

    # Unconstrained FourierKAN sanity
    u_eng = FourierKAN(in_dim=4, out_dim=4, hidden_dims=[8], harmonics=4)
    u_net = UnconstrainedWrapper(u_eng)
    dz, l1, ent = u_net.forward_with_reg(z0)
    ((dz**2).mean() + 1e-3 * (l1 + ent)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u_eng.parameters())