"""Unit tests for Phase 1 of the Implicit Midpoint integrator."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    implicit_midpoint_step,
    ImplicitMidpointIntegrator
)


def harmonic_oscillator_f(z: torch.Tensor) -> torch.Tensor:
    """Simple harmonic oscillator vector field: dq/dt = p, dp/dt = -q."""
    q = z[:, 0]
    p = z[:, 1]
    return torch.stack([p, -q], dim=1)


def test_implicit_midpoint_rejects_float32() -> None:
    """Verify strict float64 enforcement rejects float32 tensors."""
    z_f32 = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig()

    with pytest.raises(TypeError):
        implicit_midpoint_step(z_f32, 0.1, harmonic_oscillator_f, s_state, cfg)


def test_implicit_midpoint_harmonic_oscillator_energy_conservation() -> None:
    """Verify quadratic energy stays flat to ~1e-12 over 100 steps."""
    z = torch.tensor([[1.0, 0.0], [0.5, -1.2]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig()
    dt = 0.1

    e0 = 0.5 * (z[:, 0] ** 2 + z[:, 1] ** 2)

    for _ in range(100):
        z, tele = implicit_midpoint_step(z, dt, harmonic_oscillator_f, s_state, cfg)
        assert not bool(tele["diverged_mask"].any())
        assert bool((tele["max_res"] < cfg.tol).all())

    e_final = 0.5 * (z[:, 0] ** 2 + z[:, 1] ** 2)
    assert float((e_final - e0).abs().max()) < 1e-12


def test_implicit_midpoint_second_order_convergence() -> None:
    """Verify halving dt reduces global state error by ~4x (2^2)."""
    z0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig()
    t_total = 1.0

    z_exact = torch.tensor([[torch.cos(torch.tensor(t_total)), -torch.sin(torch.tensor(t_total))]], dtype=torch.float64)

    # Coarse: dt = 0.2 (5 steps)
    z_coarse = z0.clone()
    for _ in range(5):
        z_coarse, _ = implicit_midpoint_step(z_coarse, 0.2, harmonic_oscillator_f, s_state, cfg)
    err_coarse = float((z_coarse - z_exact).abs().max())

    # Fine: dt = 0.1 (10 steps)
    z_fine = z0.clone()
    for _ in range(10):
        z_fine, _ = implicit_midpoint_step(z_fine, 0.1, harmonic_oscillator_f, s_state, cfg)
    err_fine = float((z_fine - z_exact).abs().max())

    ratio = err_coarse / err_fine
    assert 3.8 < ratio < 4.2, f"Expected ~4x 2nd-order error drop, got {ratio:.2f}x"


def test_implicit_midpoint_non_mutation_nan_isolation_and_grad() -> None:
    """Verify z_t is unmutated, NaN rows are isolated, and healthy gradients flow cleanly."""
    z0 = torch.tensor([[1.0, 0.0], [float("nan"), 0.5], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    z0_snapshot = z0.detach().clone()
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig()

    z_next, tele = implicit_midpoint_step(z0, 0.1, harmonic_oscillator_f, s_state, cfg)

    assert torch.equal(z0.detach()[0], z0_snapshot[0])
    assert torch.equal(z0.detach()[2], z0_snapshot[2])
    assert tele["diverged_mask"].tolist() == [False, True, False]
    assert bool(torch.isfinite(z_next[0]).all())
    assert bool(torch.isfinite(z_next[2]).all())

    # Backprop through healthy rows only and confirm zero NaN gradient poisoning
    loss = z_next[0].sum() + z_next[2].sum()
    loss.backward()
    assert z0.grad is not None
    assert bool(torch.isfinite(z0.grad[0]).all())
    assert bool(torch.isfinite(z0.grad[2]).all())

def duffing_f(z: torch.Tensor) -> torch.Tensor:
    """Nonlinear Duffing oscillator: H = 0.5*p^2 + 0.5*q^2 + 0.25*q^4."""
    q = z[:, 0]
    p = z[:, 1]
    return torch.stack([p, -q - q**3], dim=1)


def test_implicit_midpoint_newton_fallback_forced_nonlinear() -> None:
    """Force damped Newton (max_fp_iters=0) on Duffing and verify bounded energy."""
    z = torch.tensor([[1.5, 0.0], [-0.8, 1.2]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig(max_fp_iters=0, max_newton_iters=20)
    dt = 0.005

    def energy(state: torch.Tensor) -> torch.Tensor:
        return 0.5 * state[:, 1] ** 2 + 0.5 * state[:, 0] ** 2 + 0.25 * state[:, 0] ** 4

    e0 = energy(z)

    for _ in range(50):
        z, tele = implicit_midpoint_step(z, dt, duffing_f, s_state, cfg)
        assert bool(tele["newton_used"].all())
        assert not bool(tele["diverged_mask"].any())
        assert bool((tele["max_res"] < cfg.tol).all())

    e_final = energy(z)
    assert float((e_final - e0).abs().max()) < 1e-4


def test_implicit_midpoint_newton_matches_fixed_point() -> None:
    """Verify forced Newton and pure fixed-point converge to the exact same root (< 1e-12)."""
    z0 = torch.tensor([[1.6, -0.7], [-1.1, 1.4]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    dt = 0.05

    z_fp, tele_fp = implicit_midpoint_step(z0, dt, duffing_f, s_state, ImplicitMidpointConfig(max_fp_iters=30))
    z_nt, tele_nt = implicit_midpoint_step(z0, dt, duffing_f, s_state, ImplicitMidpointConfig(max_fp_iters=0))

    assert not bool(tele_fp["newton_used"].any())
    assert bool(tele_nt["newton_used"].all())
    assert float((z_fp - z_nt).abs().max()) < 1e-12


def test_implicit_midpoint_newton_nan_isolation_and_grad() -> None:
    """Verify NaN isolation and clean gradient flow through the vmap(jacrev) Newton path."""
    z0 = torch.tensor([[1.4, 0.0], [float("nan"), 1.0], [-0.6, 0.8]], dtype=torch.float64, requires_grad=True)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cfg = ImplicitMidpointConfig(max_fp_iters=0, max_newton_iters=20)

    z_next, tele = implicit_midpoint_step(z0, 0.05, duffing_f, s_state, cfg)

    assert tele["diverged_mask"].tolist() == [False, True, False]
    assert tele["newton_used"].tolist() == [True, False, True]
    assert bool(torch.isfinite(z_next[0]).all())
    assert bool(torch.isfinite(z_next[2]).all())

    loss = z_next[0].sum() + z_next[2].sum()
    loss.backward()
    assert z0.grad is not None
    assert bool(torch.isfinite(z0.grad[0]).all())
    assert bool(torch.isfinite(z0.grad[2]).all())

class _DummyHNN(torch.nn.Module):
    """Minimal 2D Hamiltonian Neural Network for testing 2nd-order autograd & IFT."""

    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 8, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(8, 1, bias=False, dtype=torch.float64),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            z_req = z.requires_grad_(True)
            h = self.net(z_req).sum()
            grad_h = torch.autograd.grad(h, z_req, create_graph=True)[0]
        # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
        return torch.stack([grad_h[:, 1], -grad_h[:, 0]], dim=1)


def test_implicit_midpoint_ift_matches_unrolled_on_hnn() -> None:
    """Verify Tier 2 IFT gradients match Tier 1 unrolled gradients on a 2nd-order HNN."""
    torch.manual_seed(42)
    hnn = _DummyHNN()
    z0_base = torch.tensor([[0.7, -0.4], [-0.5, 0.9]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    dt = 0.05

    # Tier 1: Unrolled
    z0_unrolled = z0_base.clone().requires_grad_(True)
    hnn.zero_grad()
    z1_unrolled, tele_u = implicit_midpoint_step(
        z0_unrolled, dt, hnn, s_state, ImplicitMidpointConfig(backward_mode="unrolled")
    )
    loss_u = (z1_unrolled**2).sum()
    loss_u.backward()
    grad_z_u = z0_unrolled.grad.detach().clone()
    grads_p_u = [p.grad.detach().clone() for p in hnn.parameters()]

    # Tier 2: IFT
    z0_ift = z0_base.clone().requires_grad_(True)
    hnn.zero_grad()
    z1_ift, tele_i = implicit_midpoint_step(
        z0_ift, dt, hnn, s_state, ImplicitMidpointConfig(backward_mode="ift")
    )
    loss_i = (z1_ift**2).sum()
    loss_i.backward()
    grad_z_i = z0_ift.grad.detach().clone()
    grads_p_i = [p.grad.detach().clone() for p in hnn.parameters()]

    assert not bool(tele_u["diverged_mask"].any())
    assert not bool(tele_i["diverged_mask"].any())
    assert float((z1_unrolled - z1_ift).abs().max()) < 1e-12
    assert float((grad_z_u - grad_z_i).abs().max()) < 1e-10
    for g_u, g_i in zip(grads_p_u, grads_p_i):
        assert float((g_u - g_i).abs().max()) < 1e-10

def test_implicit_midpoint_integrator_rollout_shapes_and_telemetry() -> None:
    """Verify rollout buffer shape, float64 dtype, and per-trajectory telemetry stats."""
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig())
    z0 = torch.tensor([[1.0, 0.0], [0.5, -1.2]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)

    traj, tele = integrator.rollout(z0, dt=0.05, n_steps=20, f=harmonic_oscillator_f, s_state=s_state)

    assert traj.shape == (2, 21, 2)
    assert traj.dtype == torch.float64
    assert torch.equal(traj[:, 0, :], z0)

    assert not bool(tele["diverged_mask"].any())
    assert tele["diverge_step"].tolist() == [-1, -1]
    assert tele["steps_completed"].tolist() == [20, 20]
    assert bool((tele["iters_min"] <= tele["iters_mean"]).all())
    assert bool((tele["iters_mean"] <= tele["iters_max"]).all())
    assert bool((tele["max_res"] < integrator.config.tol).all())


def test_implicit_midpoint_integrator_rollout_quarantines_explosive_orbit() -> None:
    """Mix a calm orbit and a finite-time blow-up orbit; verify dead-row freezing."""
    def blowup_f(z: torch.Tensor) -> torch.Tensor:
        return torch.stack([z[:, 0] ** 2, torch.zeros_like(z[:, 1])], dim=1)

    integrator = ImplicitMidpointIntegrator(
        ImplicitMidpointConfig(max_fp_iters=15, max_newton_iters=10)
    )
    z0 = torch.tensor([[0.1, 0.0], [10.0, 0.0]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)

    traj, tele = integrator.rollout(z0, dt=0.05, n_steps=10, f=blowup_f, s_state=s_state)

    assert tele["diverged_mask"].tolist() == [False, True]
    assert int(tele["diverge_step"][0]) == -1
    assert int(tele["steps_completed"][0]) == 10
    assert 1 <= int(tele["diverge_step"][1]) <= 10

    d_step = int(tele["diverge_step"][1])
    frozen_state = traj[1, d_step - 1, :]
    for t in range(d_step, 11):
        assert torch.equal(traj[1, t, :], frozen_state)


def test_implicit_midpoint_time_reversibility() -> None:
    """Verify exact time-reversibility: forward +dt then backward -dt returns to z0."""
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig())
    z0 = torch.tensor([[1.2, -0.4], [-0.9, 1.1]], dtype=torch.float64)
    s_state = torch.tensor([1.0, 1.0], dtype=torch.float64)
    dt = 0.05
    n_steps = 25

    traj_fwd, tele_fwd = integrator.rollout(z0, dt=dt, n_steps=n_steps, f=duffing_f, s_state=s_state)
    assert not bool(tele_fwd["diverged_mask"].any())

    z_end = traj_fwd[:, -1, :]
    traj_bwd, tele_bwd = integrator.rollout(z_end, dt=-dt, n_steps=n_steps, f=duffing_f, s_state=s_state)
    assert not bool(tele_bwd["diverged_mask"].any())

    z_recovered = traj_bwd[:, -1, :]
    assert float((z_recovered - z0).abs().max()) < 1e-12