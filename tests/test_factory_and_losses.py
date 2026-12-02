"""Rigorous tests for build_model factory and shared Phase 1–4 loss functions."""

from __future__ import annotations

import math

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import (
    PRODUCTION_SEEDS,
    VALID_ARCHITECTURES,
    VALID_MODES,
    HamiltonianWrapper,
    UnconstrainedWrapper,
    build_model,
)
from noethers_mandate.training.losses import (
    derivative_loss,
    rollout_loss,
    topology_aware_residual,
)

_SAMPLE_CONFIGS = {
    "mlp": {"hidden_dim": 16, "num_hidden_layers": 2},
    "bspline_kan": {"hidden_dims": [8], "grid_size": 5},
    "cheb_kan": {"hidden_dims": [8], "degree": 4},
    "fourier_kan": {"hidden_dims": [8], "harmonics": 4},
    "wav_kan": {"hidden_dims": [8], "num_wavelets": 4},
}


def test_seed_registry_and_factory_validation() -> None:
    assert PRODUCTION_SEEDS == (69, 420, 67)
    with pytest.raises(ValueError):
        build_model("unknown_net", "symplectic", in_dim=4, config={})
    with pytest.raises(ValueError):
        build_model("mlp", "invalid_mode", in_dim=4, config=_SAMPLE_CONFIGS["mlp"])


@pytest.mark.parametrize("arch", VALID_ARCHITECTURES)
@pytest.mark.parametrize("mode", VALID_MODES)
def test_factory_builds_all_10_configurations(arch: str, mode: str) -> None:
    """Every (architecture, mode) pair must instantiate, normalize, and run in float64."""
    torch.manual_seed(69)
    mean = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float64)
    scale = torch.tensor([1.2, 0.8, 1.5, 0.9], dtype=torch.float64)

    model = build_model(
        arch=arch,
        mode=mode,
        in_dim=4,
        config=_SAMPLE_CONFIGS[arch],
        mean=mean,
        scale=scale,
    )
    expected_cls = HamiltonianWrapper if mode == "symplectic" else UnconstrainedWrapper
    assert isinstance(model, expected_cls)

    z = torch.randn((6, 4), dtype=torch.float64)
    dz = model(z)
    assert dz.shape == (6, 4) and dz.dtype == torch.float64 and torch.isfinite(dz).all()

    cfg = model.export_config()
    assert cfg["mode"] == mode and cfg["engine"]["arch"] == arch


def test_topology_aware_residual_periodic_wraparound_and_smoothness() -> None:
    """2*pi wrap-around must yield ~0 loss on periodic dims and exact diff on Euclidean dims."""
    periodic_mask = torch.tensor([True, False, False, False], dtype=torch.bool)
    z_target = torch.tensor([[math.pi - 0.01, 1.0, -0.5, 0.2]], dtype=torch.float64)
    # Shift angle across the +-pi seam by +0.02 (true angular distance = 0.02)
    z_pred = torch.tensor([[-math.pi + 0.01, 1.5, -0.5, 0.2]], dtype=torch.float64, requires_grad=True)

    res = topology_aware_residual(z_pred, z_target, periodic_mask=periodic_mask)
    expected_angle_res = 2.0 * math.sin(0.5 * 0.02)
    assert torch.allclose(res[0, 0].abs(), torch.tensor(expected_angle_res, dtype=torch.float64), atol=1e-14)
    assert torch.allclose(res[0, 1], torch.tensor(0.5, dtype=torch.float64), atol=1e-14)

    # Exact 2*pi offset -> zero residual
    z_wrap = z_target + torch.tensor([[2.0 * math.pi, 0.0, 0.0, 0.0]], dtype=torch.float64)
    res_wrap = topology_aware_residual(z_wrap, z_target, periodic_mask=periodic_mask)
    assert torch.allclose(res_wrap, torch.zeros_like(res_wrap), atol=1e-14)

    # Smooth finite gradient at exact pi seam
    (res**2).sum().backward()
    assert z_pred.grad is not None and torch.isfinite(z_pred.grad).all()


@pytest.mark.parametrize("mode", VALID_MODES)
def test_derivative_loss_parity_and_reg_toggle(mode: str) -> None:
    """Derivative loss must backprop cleanly in both modes and skip reg when weights == 0."""
    torch.manual_seed(420)
    model = build_model("cheb_kan", mode, in_dim=4, config=_SAMPLE_CONFIGS["cheb_kan"])
    z = torch.randn((8, 4), dtype=torch.float64)
    dz_true = torch.randn((8, 4), dtype=torch.float64)
    s_deriv = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

    # With regularization (Phases 1–2)
    out_reg = derivative_loss(model, z, dz_true, s_deriv, l1_weight=1e-3, entropy_weight=1e-3)
    assert out_reg.total.dtype == torch.float64
    assert float(out_reg.l1_reg.item()) > 0.0
    assert out_reg.total > out_reg.data_loss
    out_reg.total.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Without regularization
    model.zero_grad()
    out_plain = derivative_loss(model, z, dz_true, s_deriv, l1_weight=0.0, entropy_weight=0.0)
    assert float(out_plain.l1_reg.item()) == 0.0 and float(out_plain.entropy_reg.item()) == 0.0
    assert torch.allclose(out_plain.total, out_plain.data_loss, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("mode", VALID_MODES)
def test_rollout_loss_phase3_and_phase4_backprop(mode: str) -> None:
    """Rollout loss must backprop cleanly through ImplicitMidpoint in both modes."""
    torch.manual_seed(67)
    model = build_model("mlp", mode, in_dim=4, config=_SAMPLE_CONFIGS["mlp"])
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))

    # Batch=4, Horizon=5 -> z_traj shape (4, 6, 4)
    z_traj = torch.randn((4, 6, 4), dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.2, 0.8, 1.1], dtype=torch.float64)

    # Phase 3: Rollout + L1/Entropy
    out_p3 = rollout_loss(
        model=model,
        integrator=integrator,
        z_traj=z_traj,
        dt=0.02,
        s_state=s_state,
        l1_weight=1e-3,
        entropy_weight=1e-3,
    )
    assert torch.isfinite(out_p3.total) and float(out_p3.l1_reg.item()) > 0.0
    out_p3.total.backward()

    last_bias_name = f"engine.layers.{model.engine.num_hidden_layers}.bias"
    for name, p in model.named_parameters():
        if mode == "symplectic" and name == last_bias_name:
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # Phase 4: Rollout with L1/Entropy strictly off
    model.zero_grad()
    out_p4 = rollout_loss(
        model=model,
        integrator=integrator,
        z_traj=z_traj,
        dt=0.02,
        s_state=s_state,
        l1_weight=0.0,
        entropy_weight=0.0,
    )
    assert float(out_p4.l1_reg.item()) == 0.0 and float(out_p4.entropy_reg.item()) == 0.0
    assert torch.allclose(out_p4.total, out_p4.data_loss, atol=0.0, rtol=0.0)


def test_loss_input_validation() -> None:
    model = build_model("mlp", "symplectic", in_dim=4, config=_SAMPLE_CONFIGS["mlp"])
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    z = torch.randn((4, 4), dtype=torch.float64)
    s = torch.ones(4, dtype=torch.float64)

    with pytest.raises(TypeError):
        derivative_loss(model, z.to(torch.float32), z, s)
    with pytest.raises(ValueError):
        derivative_loss(model, z, z, torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        rollout_loss(model, integrator, torch.randn((4, 1, 4), dtype=torch.float64), dt=0.02, s_state=s)
    with pytest.raises(ValueError):
        rollout_loss(model, integrator, torch.randn((4, 3, 4), dtype=torch.float64), dt=-0.01, s_state=s)