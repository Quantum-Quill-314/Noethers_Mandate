"""Exhaustive unit and edge-case tests for BSplineKANLayer and BSplineKAN."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models.bspline_kan import (
    BSplineKAN,
    BSplineKANLayer,
    _build_extended_grid,
    _eval_bspline_bases,
)
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper


def test_bspline_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        BSplineKANLayer(0, 4)
    with pytest.raises(ValueError):
        BSplineKANLayer(4, 4, grid_size=0)
    with pytest.raises(ValueError):
        BSplineKANLayer(4, 4, grid_range=(3.0, -3.0))
    with pytest.raises(ValueError):
        BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[])
    with pytest.raises(ValueError):
        BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8, 0])


def test_bspline_partition_of_unity_and_out_of_grid_smoothness() -> None:
    """Cubic B-Splines must sum to 1 inside [-3, 3] and stay finite/smooth outside."""
    grid = _build_extended_grid(grid_size=6, spline_order=3, grid_range=(-3.0, 3.0))
    x_in = torch.linspace(-3.0, 3.0, 101, dtype=torch.float64).unsqueeze(1)
    bases = _eval_bspline_bases(x_in, grid, spline_order=3)
    assert bases.shape == (101, 1, 9)
    assert torch.allclose(bases.sum(dim=-1), torch.ones((101, 1), dtype=torch.float64), atol=1e-13)

    # Out-of-grid excursion (e.g. x = +-10.0) must remain finite with finite 2nd derivatives
    kan = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8], grid_size=5)
    hnn = HamiltonianWrapper(kan)
    z_far = torch.tensor([[10.0, -10.0, 8.5, -7.2]], dtype=torch.float64, requires_grad=True)
    dz = hnn(z_far)
    assert torch.isfinite(dz).all()
    (dz ** 2).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in kan.parameters())


def test_bspline_rejects_float32_and_bad_shapes() -> None:
    kan = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8], grid_size=5)
    with pytest.raises(TypeError):
        kan(torch.zeros((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        kan(torch.zeros((4, 6), dtype=torch.float64))


def test_bspline_param_counts_and_seeded_determinism() -> None:
    torch.manual_seed(69)
    k1 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], grid_size=5, spline_order=3)
    torch.manual_seed(69)
    k2 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], grid_size=5, spline_order=3)
    torch.manual_seed(420)
    k3 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[12, 12], grid_size=5, spline_order=3)

    # Edges: 4*12 + 12*12 + 12*1 = 204; params/edge = 1 + (5 + 3) = 9 -> 1836
    assert k1.count_allocated_params() == 204 * 9
    assert k1.count_active_params() == 204 * 9
    assert k1.can_expand and k1.basis_resolution == 5

    x = torch.randn((8, 4), dtype=torch.float64)
    y1, l1, ent = k1.forward_with_reg(x)
    assert torch.allclose(y1, k1(x), atol=0.0, rtol=0.0)
    assert torch.allclose(y1, k2(x), atol=0.0, rtol=0.0)
    assert not torch.allclose(y1, k3(x))
    assert float(l1.item()) > 0.0 and torch.isfinite(ent)


def test_bspline_phase2_grid_expansion_preserves_function() -> None:
    """Expanding G=5 -> G=10 must preserve outputs on [-3, 3] and update param counts."""
    torch.manual_seed(67)
    kan = BSplineKAN(in_dim=4, out_dim=4, hidden_dims=[10], grid_size=5, spline_order=3)
    x = torch.empty((32, 4), dtype=torch.float64).uniform_(-2.5, 2.5)

    with torch.no_grad():
        y_before = kan(x).clone()

    with pytest.raises(ValueError):
        kan.expand_basis(5)

    assert kan.expand_basis(10) is True
    assert kan.basis_resolution == 10
    # Edges: 4*10 + 10*4 = 80; params/edge = 1 + (10 + 3) = 14
    assert kan.count_allocated_params() == 80 * 14
    assert kan.count_active_params() == 80 * 14

    with torch.no_grad():
        y_after = kan(x)

    # Exact refinement of a cubic spline onto a finer uniform grid preserves output closely
    assert torch.allclose(y_before, y_after, atol=1e-4, rtol=1e-4)


def test_bspline_phase4_global_edge_pruning_and_zero_grad() -> None:
    """Global edge pruning must silence weakest edges, block their gradients, and save/load."""
    torch.manual_seed(69)
    kan = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], grid_size=5, spline_order=3)
    x_val = torch.randn((32, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        kan.apply_pruning_step(0.20, x_val=None)

    total_edges = 4 * 8 + 8 * 8 + 8 * 1  # 104
    ppe = 1 + 5 + 3  # 9

    stats1 = kan.apply_pruning_step(0.20, x_val=x_val)
    pruned_r1 = round(0.20 * total_edges)
    assert stats1["active_params"] == (total_edges - pruned_r1) * ppe

    # Masked edges must receive EXACTLY zero gradient on both base_weight and spline_weight
    loss = (kan(x_val) ** 2).sum()
    loss.backward()
    for layer in kan.layers:
        dead = layer.edge_mask < 0.5
        if bool(dead.any()):
            assert torch.all(layer.base_weight.grad[dead] == 0.0)
            assert torch.all(layer.spline_weight.grad[dead] == 0.0)

    # Mask save/load parity
    kan2 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8, 8], grid_size=5, spline_order=3)
    kan2.load_state_dict(kan.state_dict())
    kan2.load_pruning_masks(kan.get_pruning_masks())
    assert torch.allclose(kan(x_val), kan2(x_val), atol=1e-14)


def test_bspline_wrappers_and_implicit_midpoint_tier1_vs_tier2_parity() -> None:
    """Symplectic BSplineKAN must match Tier 1 (unrolled) and Tier 2 (IFT) gradients."""
    torch.manual_seed(69)
    z0 = torch.randn((4, 4), dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    e1 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8], grid_size=5)
    e2 = BSplineKAN(in_dim=4, out_dim=1, hidden_dims=[8], grid_size=5)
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
    for p1, p2 in zip(e1.parameters(), e2.parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-10)

    # Unconstrained BSplineKAN sanity
    u_eng = BSplineKAN(in_dim=4, out_dim=4, hidden_dims=[8], grid_size=5)
    u_net = UnconstrainedWrapper(u_eng)
    dz, l1, ent = u_net.forward_with_reg(z0)
    ((dz ** 2).mean() + 1e-3 * (l1 + ent)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u_eng.parameters())