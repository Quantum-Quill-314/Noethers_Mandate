"""Tests for smooth periodic torus embedding in CanonicalNormalizer and wrappers."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import build_model
from noethers_mandate.systems.henon_heiles import HenonHeiles
from noethers_mandate.systems.lennard_jones import LennardJones


def test_henon_heiles_normalizer_unchanged() -> None:
    hh = HenonHeiles()
    assert hh.periodic_periods is None
    model = build_model(
        "mlp",
        "symplectic",
        in_dim=hh.dim,
        config={"hidden_dim": 16, "num_hidden_layers": 2},
        periodic_periods=hh.periodic_periods,
    )
    assert model.normalizer.has_periodic is False
    assert model.normalizer.out_dim == 4
    assert model.engine.in_dim == 4


@pytest.mark.parametrize("arch", ["mlp", "bspline_kan", "cheb_kan", "fourier_kan", "wav_kan"])
@pytest.mark.parametrize("mode", ["symplectic", "nonsymplectic"])
def test_lj_exact_periodic_invariance_and_autograd(arch: str, mode: str) -> None:
    lj = LennardJones()
    cfg = (
        {"hidden_dim": 16, "num_hidden_layers": 2}
        if arch == "mlp"
        else {"hidden_dims": [8]}
    )
    model = build_model(
        arch=arch,
        mode=mode,
        in_dim=lj.dim,
        config=cfg,
        periodic_periods=lj.periodic_periods,
    )
    assert model.normalizer.has_periodic is True
    assert model.normalizer.out_dim == 90
    assert model.engine.in_dim == 90

    torch.manual_seed(69)
    z = torch.randn((4, 60), dtype=torch.float64)
    # Shift positions by integer multiples of L_box = 6.0; momenta untouched
    shift = torch.zeros_like(z)
    shift[:, :30] = torch.randint(-3, 4, (4, 30), dtype=torch.float64) * lj.l_box
    z_shifted = z + shift

    dz = model(z)
    dz_shifted = model(z_shifted)
    assert dz.shape == (4, 60)
    assert torch.allclose(dz, dz_shifted, atol=1e-12, rtol=1e-12)

    # Verify 2nd-order backward + ImplicitMidpoint step stay finite
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="ift"))
    z_next, _ = integrator.step(z, dt=0.00025, f=model, s_state=torch.ones(60, dtype=torch.float64))
    (z_next**2).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)