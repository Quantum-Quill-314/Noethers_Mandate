"""Exhaustive unit and edge-case tests for ChebKANLayer and ChebKAN."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.cheb_kan import ChebKAN, ChebKANLayer, _eval_chebyshev_bases
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper


def test_cheb_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        ChebKANLayer(0, 4)
    with pytest.raises(ValueError):
        ChebKANLayer(4, 0)
    with pytest.raises(ValueError):
        ChebKANLayer(4, 4, degree=0)
    with pytest.raises(ValueError):
        ChebKAN(in_dim=4, out_dim=1, hidden_dims=[])
    with pytest.raises(ValueError):
        ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8], degree=0)


def test_chebyshev_recurrence_matches_closed_form_identities() -> None:
    """Verify T_0..T_4 exactly against analytical Chebyshev polynomials."""
    u = torch.linspace(-1.0, 1.0, 41, dtype=torch.float64).unsqueeze(1)
    bases = _eval_chebyshev_bases(u, degree=4)  # (41, 1, 5)

    assert torch.allclose(bases[:, :, 0], torch.ones_like(u), atol=1e-14)
    assert torch.allclose(bases[:, :, 1], u, atol=1e-14)
    assert torch.allclose(bases[:, :, 2], 2.0 * u**2 - 1.0, atol=1e-14)
    assert torch.allclose(bases[:, :, 3], 4.0 * u**3 - 3.0 * u, atol=1e-14)
    assert torch.allclose(bases[:, :, 4], 8.0 * u**4 - 8.0 * u**2 + 1.0, atol=1e-14)


def test_cheb_extreme_saturation_has_zero_nans_under_second_order_autograd() -> None:
    """Even when tanh(x) saturates to +-1.0 in float64, recurrence must stay NaN-free."""
    torch.manual_seed(69)
    kan = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8], degree=6)
    hnn = HamiltonianWrapper(kan)

    z_extreme = torch.tensor(
        [[100.0, -100.0, 50.0, -50.0], [1e4, -1e4, 0.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    dz = hnn(z_extreme)
    assert torch.isfinite(dz).all()

    (dz**2).sum().backward()
    for p in kan.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_cheb_rejects_float32_and_bad_shapes() -> None:
    kan = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8], degree=4)
    with pytest.raises(TypeError):
        kan(torch.zeros((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        kan(torch.zeros((4, 6), dtype=torch.float64))


def test_cheb_param_counts_and_seeded_determinism() -> None:
    torch.manual_seed(69)
    k1 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], degree=4)
    torch.manual_seed(69)
    k2 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], degree=4)
    torch.manual_seed(420)
    k3 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], degree=4)

    # Edges: 4*12 + 12*12 + 12*1 = 204; params/edge = degree + 1 = 5 -> 1020
    assert k1.count_allocated_params() == 204 * 5
    assert k1.count_active_params() == 204 * 5
    assert k1.can_expand and k1.basis_resolution == 4

    x = torch.randn((8, 4), dtype=torch.float64)
    y1, l1, ent = k1.forward_with_reg(x)
    assert torch.allclose(y1, k1(x), atol=0.0, rtol=0.0)
    assert torch.allclose(y1, k2(x), atol=0.0, rtol=0.0)
    assert not torch.allclose(y1, k3(x))
    assert float(l1.item()) > 0.0 and torch.isfinite(ent)


def test_cheb_phase2_zero_padding_preserves_function_to_machine_precision() -> None:
    """Expanding degree N=3 -> N=8 via zero-padding must preserve output to ~1e-15."""
    torch.manual_seed(67)
    kan = ChebKAN(in_dim=4, out_dim=4, hidden_dims=[10], degree=3)
    x = torch.randn((32, 4), dtype=torch.float64)

    with torch.no_grad():
        y_before = kan(x).clone()

    with pytest.raises(ValueError):
        kan.expand_basis(3)

    assert kan.expand_basis(8) is True
    assert kan.basis_resolution == 8
    # Edges: 4*10 + 10*4 = 80; params/edge = 8 + 1 = 9 -> 720
    assert kan.count_allocated_params() == 80 * 9
    assert kan.count_active_params() == 80 * 9

    with torch.no_grad():
        y_after = kan(x)
    assert torch.allclose(y_before, y_after, atol=1e-14, rtol=1e-14)


def test_cheb_phase4_global_edge_pruning_and_zero_grad() -> None:
    """Global edge pruning must silence weakest edges, block gradients, and save/load."""
    torch.manual_seed(69)
    kan = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], degree=4)
    x_val = torch.randn((32, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        kan.apply_pruning_step(0.20, x_val=None)

    total_edges = 4 * 8 + 8 * 8 + 8 * 1  # 104
    ppe = 4 + 1  # 5

    stats1 = kan.apply_pruning_step(0.20, x_val=x_val)
    pruned_r1 = round(0.20 * total_edges)
    assert stats1["active_params"] == (total_edges - pruned_r1) * ppe

    # Masked edges must receive EXACTLY zero gradient
    loss = (kan(x_val) ** 2).sum()
    loss.backward()
    for layer in kan.layers:
        dead = layer.edge_mask < 0.5
        if bool(dead.any()):
            assert torch.all(layer.cheb_weight.grad[dead] == 0.0)

    # Mask save/load parity & bad-mask rejection
    kan2 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], degree=4)
    kan2.load_state_dict(kan.state_dict())
    masks = kan.get_pruning_masks()
    kan2.load_pruning_masks(masks)
    assert torch.allclose(kan(x_val), kan2(x_val), atol=1e-14)

    with pytest.raises(KeyError):
        kan2.load_pruning_masks({"bad": masks["layer_0"]})


def test_cheb_wrappers_and_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """Symplectic ChebKAN must match Tier 1 (unrolled) and Tier 2 (IFT) gradients."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    e1 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8], degree=4)
    e2 = ChebKAN(in_dim=4, out_dim=1, hidden_dims=[8], degree=4)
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
    for p1, p2 in zip(e1.parameters(), e2.parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-10)

    # Physics gauge check: final-layer T_0 (= 1) is an additive constant to H_theta
    assert torch.all(e1.layers[-1].cheb_weight.grad[..., 0] == 0.0)

    # Unconstrained ChebKAN sanity
    u_eng = ChebKAN(in_dim=4, out_dim=4, hidden_dims=[8], degree=4)
    u_net = UnconstrainedWrapper(u_eng)
    dz, l1, ent = u_net.forward_with_reg(z0)
    ((dz**2).mean() + 1e-3 * (l1 + ent)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u_eng.parameters())