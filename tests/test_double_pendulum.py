"""Gate 2 machine-precision physics, integrator, torus, and observable tests for DoublePendulum."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from noethers_mandate.eval.runner import load_system
from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator
from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import build_model
from noethers_mandate.systems import DoublePendulum, build_system


def _sample_states(n: int = 32, seed: int = 69) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    th = (torch.rand((n, 2), generator=gen, dtype=torch.float64) * 4.0 - 2.0) * math.pi
    p = torch.randn((n, 2), generator=gen, dtype=torch.float64) * 5.0
    return torch.cat((th, p), dim=1)


# ----------------------------------------------------------------------
# 1. Construction, Config & Unified Registry
# ----------------------------------------------------------------------
def test_defaults_and_registry_unification() -> None:
    cfg = {
        "system": "double_pendulum",
        "physics": {"m1": 3.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 10.0},
    }
    sys_a = build_system(cfg)
    sys_b = load_system(cfg)
    assert isinstance(sys_a, DoublePendulum)
    assert isinstance(sys_b, DoublePendulum)
    assert sys_a.dim == 4 and sys_a.dof == 2
    assert sys_a.coord_names == ("theta1", "theta2", "p1", "p2")
    assert sys_a.v_max == pytest.approx(100.0)
    assert sys_a.periodic_periods == (2.0 * math.pi, 2.0 * math.pi, None, None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"m1": 0.0},
        {"m2": -1.0},
        {"l1": float("nan")},
        {"l2": float("inf")},
        {"g": -9.81},
    ],
)
def test_invalid_physical_constants_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DoublePendulum(**kwargs)


def test_strict_float64_and_shape_guardrails() -> None:
    sys_obj = DoublePendulum()
    with pytest.raises(TypeError):
        sys_obj.hamiltonian(torch.zeros((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        sys_obj.vector_field(torch.zeros((4, 3), dtype=torch.float64))
    with pytest.raises(TypeError):
        sys_obj.vector_field_np(np.zeros((4, 4), dtype=np.float32))


# ----------------------------------------------------------------------
# 2. Energy Zero-Point, Admissibility & Non-Separability
# ----------------------------------------------------------------------
def test_energy_zero_point_and_equilibria() -> None:
    sys_obj = DoublePendulum()  # m1=3, m2=1, l1=1, l2=1, g=10
    z_eq = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],          # bottom equilibrium: V = 0
            [math.pi, 0.0, 0.0, 0.0],      # inner inverted: V = 2*(3+1)*10 = 80
            [0.0, math.pi, 0.0, 0.0],      # outer inverted: V = 2*1*10 = 20
            [math.pi, math.pi, 0.0, 0.0],  # double inverted: V = 100
        ],
        dtype=torch.float64,
    )
    h_vals = sys_obj.hamiltonian(z_eq)
    vf_vals = sys_obj.vector_field(z_eq)
    assert torch.allclose(h_vals, torch.tensor([0.0, 80.0, 20.0, 100.0], dtype=torch.float64), atol=1e-13)
    assert torch.allclose(vf_vals, torch.zeros_like(vf_vals), atol=1e-13)

    # Strictly non-negative everywhere across random states
    z_rand = _sample_states(128, seed=420)
    assert bool((sys_obj.hamiltonian(z_rand) >= 0.0).all())
    assert bool(sys_obj.is_admissible(z_rand).all())

    z_bad = z_rand[:2].clone()
    z_bad[0, 1] = float("nan")
    z_bad[1, 3] = float("inf")
    assert not bool(sys_obj.is_admissible(z_bad).any())


def test_non_separable_sign_decoupling_between_p_and_dtheta() -> None:
    """Confirm states exist where sign(dtheta1/dt) != sign(p1) due to off-diagonal inertia."""
    sys_obj = DoublePendulum()
    # At theta1 == theta2 (cos_d = 1), dth1 ~ (p1 - p2) / 3, so p1=1, p2=4 gives p1 > 0 but dth1 < 0
    z = torch.tensor([[0.0, 0.0, 1.0, 4.0]], dtype=torch.float64)
    dz = sys_obj.vector_field(z)
    assert z[0, 2].item() > 0.0
    assert dz[0, 0].item() < 0.0


# ----------------------------------------------------------------------
# 3. Machine-Precision Vector Field & Analytical 4x4 Jacobian (Gate 2)
# ----------------------------------------------------------------------
def test_vector_field_matches_autograd_and_finite_diff() -> None:
    sys_obj = DoublePendulum()
    z = _sample_states(48, seed=69)
    vf_ana = sys_obj.vector_field(z)

    # 1. Exact PyTorch autograd J @ grad H
    z_req = z.clone().requires_grad_(True)
    h = sys_obj.hamiltonian(z_req)
    grad_h = torch.autograd.grad(h.sum(), z_req)[0]
    j_mat = sys_obj.symplectic_matrix()
    vf_auto = grad_h @ j_mat.T
    assert (vf_ana - vf_auto).abs().max().item() < 1e-13

    # 2. Central finite difference check on H
    eps = 1e-6
    grad_fd = torch.empty_like(z)
    for k in range(4):
        zp, zm = z.clone(), z.clone()
        zp[:, k] += eps
        zm[:, k] -= eps
        grad_fd[:, k] = (sys_obj.hamiltonian(zp) - sys_obj.hamiltonian(zm)) / (2.0 * eps)
    vf_fd = grad_fd @ j_mat.T
    assert (vf_ana - vf_fd).abs().max().item() < 1e-7


def test_analytical_jacobian_matches_autograd_fd_and_hamiltonian_structure() -> None:
    sys_obj = DoublePendulum()
    z = _sample_states(32, seed=67)
    jac_ana = sys_obj.jacobian(z)

    # 1. Exact PyTorch autograd Jacobian
    jac_auto = torch.stack(
        [
            torch.autograd.functional.jacobian(
                lambda zi: sys_obj.vector_field(zi.unsqueeze(0)).squeeze(0), z[i]
            )
            for i in range(z.shape[0])
        ],
        dim=0,
    )
    assert (jac_ana - jac_auto).abs().max().item() < 1e-12

    # 2. Central finite difference check
    eps = 1e-6
    jac_fd = torch.empty_like(jac_ana)
    for k in range(4):
        zp, zm = z.clone(), z.clone()
        zp[:, k] += eps
        zm[:, k] -= eps
        jac_fd[:, :, k] = (sys_obj.vector_field(zp) - sys_obj.vector_field(zm)) / (2.0 * eps)
    assert (jac_ana - jac_fd).abs().max().item() < 1e-7

    # 3. Infinitesimal symplectic (Hamiltonian) property: J D_f + D_f^T J == 0
    j_mat = sys_obj.symplectic_matrix()
    symp_err = torch.matmul(j_mat, jac_ana) + torch.matmul(jac_ana.transpose(1, 2), j_mat)
    assert symp_err.abs().max().item() < 1e-13

    # 4. Liouville zero-divergence: trace(D_f) == 0
    div = torch.diagonal(jac_ana, dim1=1, dim2=2).sum(dim=1)
    assert div.abs().max().item() < 1e-13


def test_zero_copy_numpy_adapters_and_2pi_invariance() -> None:
    sys_obj = DoublePendulum()
    z = _sample_states(24, seed=69)
    z_shift = z.clone()
    z_shift[:, 0] += 6.0 * math.pi
    z_shift[:, 1] -= 10.0 * math.pi

    assert torch.allclose(sys_obj.hamiltonian(z), sys_obj.hamiltonian(z_shift), atol=1e-12)
    assert torch.allclose(sys_obj.vector_field(z), sys_obj.vector_field(z_shift), atol=1e-12)
    assert torch.allclose(sys_obj.jacobian(z), sys_obj.jacobian(z_shift), atol=1e-11)

    z_np = z.numpy()
    np.testing.assert_allclose(sys_obj.hamiltonian_np(z_np), sys_obj.hamiltonian(z).numpy(), atol=0.0)
    np.testing.assert_allclose(sys_obj.vector_field_np(z_np), sys_obj.vector_field(z).numpy(), atol=0.0)
    np.testing.assert_allclose(sys_obj.jacobian_np(z_np), sys_obj.jacobian(z).numpy(), atol=0.0)


# ----------------------------------------------------------------------
# 4. Circular Wrapping (Geodesic state_diff) & Torus Embedding Parity
# ----------------------------------------------------------------------
def test_state_diff_circular_seam_continuity() -> None:
    sys_obj = DoublePendulum()
    z1 = torch.tensor([[math.pi - 0.05, -math.pi + 0.02, 2.5, -1.0]], dtype=torch.float64)
    z2 = torch.tensor([[-math.pi + 0.05, math.pi - 0.03, 1.0, 3.0]], dtype=torch.float64)
    diff = sys_obj.state_diff(z1, z2)
    # (pi - 0.05) - (-pi + 0.05) = 2*pi - 0.10 -> wraps to -0.10
    # (-pi + 0.02) - (pi - 0.03) = -2*pi + 0.05 -> wraps to +0.05
    expected = torch.tensor([[-0.10, 0.05, 1.5, -4.0]], dtype=torch.float64)
    assert torch.allclose(diff, expected, atol=1e-13)

    # Exact 2*pi*k multiples have zero angular difference
    z_wrap = z1.clone()
    z_wrap[:, 0] += 8.0 * math.pi
    z_wrap[:, 1] -= 4.0 * math.pi
    assert torch.allclose(sys_obj.state_diff(z1, z_wrap), torch.zeros_like(z1), atol=1e-13)


@pytest.mark.parametrize("arch", ["mlp", "bspline_kan", "cheb_kan", "fourier_kan", "wav_kan"])
@pytest.mark.parametrize("mode", ["symplectic", "nonsymplectic"])
def test_torus_embedding_2pi_invariance_and_2nd_order_grad(arch: str, mode: str) -> None:
    sys_obj = DoublePendulum()
    cfgs = {
        "mlp": {"hidden_dim": 16, "num_hidden_layers": 2},
        "bspline_kan": {"hidden_dims": [8], "grid_size": 5},
        "cheb_kan": {"hidden_dims": [8], "degree": 4},
        "fourier_kan": {"hidden_dims": [8], "harmonics": 4},
        "wav_kan": {"hidden_dims": [8], "num_wavelets": 4},
    }
    model = build_model(
        arch=arch,
        mode=mode,
        in_dim=sys_obj.dim,
        config=cfgs[arch],
        periodic_periods=sys_obj.periodic_periods,
    )
    assert model.normalizer.out_dim == 6  # (cos1, cos2, sin1, sin2, p1, p2)

    z = _sample_states(8, seed=69)
    z_shift = z.clone()
    z_shift[:, 0] += 4.0 * math.pi
    z_shift[:, 1] -= 6.0 * math.pi

    out_a = model(z)
    out_b = model(z_shift)
    assert torch.allclose(out_a, out_b, atol=1e-12)

    # Confirm 2nd-order backward pass stays finite through torus embedding
    (out_a**2).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ----------------------------------------------------------------------
# 5. Live GLRK4 & Implicit Midpoint Integration Checks
# ----------------------------------------------------------------------
def test_glrk4_4th_order_scaling_energy_and_newton_parity() -> None:
    sys_obj = DoublePendulum()
    # High-energy chaotic flipping initial conditions
    z0 = np.array(
        [
            [2.4, -2.1, 4.5, -3.2],
            [math.pi - 0.2, math.pi - 0.1, 2.0, 2.5],
            [1.2, 2.6, -5.0, 1.8],
        ],
        dtype=np.float64,
    )
    s_state = np.ones(4, dtype=np.float64)
    integrator = GLRK4Integrator(GLRK4Config())

    traj_dt, tele_dt = integrator.rollout(
        z0, dt=0.005, n_steps=100, f=sys_obj.vector_field_np, s_state=s_state, jac_fn=sys_obj.jacobian_np
    )
    traj_half, tele_half = integrator.rollout(
        z0, dt=0.0025, n_steps=200, f=sys_obj.vector_field_np, s_state=s_state, jac_fn=sys_obj.jacobian_np
    )
    traj_quarter, _ = integrator.rollout(
        z0, dt=0.00125, n_steps=400, f=sys_obj.vector_field_np, s_state=s_state, jac_fn=sys_obj.jacobian_np
    )
    assert not bool(tele_dt["diverged_mask"].any())
    assert not bool(tele_half["diverged_mask"].any())

    # 4th-order convergence: err(dt) / err(dt/2) ~= 16
    err_coarse = np.max(np.abs(traj_dt[:, -1, :] - traj_quarter[:, -1, :]))
    err_fine = np.max(np.abs(traj_half[:, -1, :] - traj_quarter[:, -1, :]))
    ratio = err_coarse / max(err_fine, 1e-16)
    assert 14.0 < ratio < 18.0

    # Relative energy conservation floor (at dt=0.0025)
    h0 = sys_obj.hamiltonian_np(z0)
    h_end = sys_obj.hamiltonian_np(traj_half[:, -1, :])
    rel_drift = np.max(np.abs(h_end - h0) / h0)
    assert rel_drift < 1e-10

    # Analytical vs. finite-difference Newton parity (force Newton via max_fp_iters=0)
    newton_only = GLRK4Integrator(GLRK4Config(max_fp_iters=0, max_newton_iters=20))
    z_ana, t_ana = newton_only.step(z0, dt=0.01, f=sys_obj.vector_field_np, s_state=s_state, jac_fn=sys_obj.jacobian_np)
    z_fd, t_fd = newton_only.step(z0, dt=0.01, f=sys_obj.vector_field_np, s_state=s_state, jac_fn=None)
    assert bool(t_ana["newton_used"].all()) and bool(t_fd["newton_used"].all())
    assert np.max(np.abs(z_ana - z_fd)) < 1e-12


def test_implicit_midpoint_oracle_and_newton_autograd_safety() -> None:
    sys_obj = DoublePendulum()
    z0 = torch.tensor([[2.2, -1.8, 3.0, -2.5], [1.0, 2.5, -4.0, 1.5]], dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    im = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    traj, tele = im.rollout(z0, dt=0.005, n_steps=50, f=sys_obj.vector_field, s_state=s_state)
    assert not bool(tele["diverged_mask"].any())

    h0 = sys_obj.hamiltonian(z0)
    h_end = sys_obj.hamiltonian(traj[:, -1, :])
    assert ((h_end - h0).abs() / h0).max().item() < 1e-4

    # Force Newton fallback inside ImplicitMidpoint to verify out-of-place autograd hygiene
    im_newton = ImplicitMidpointIntegrator(ImplicitMidpointConfig(max_fp_iters=0, max_newton_iters=20))
    z_next, step_tele = im_newton.step(z0, dt=0.01, f=sys_obj.vector_field, s_state=s_state)
    assert bool(step_tele["newton_used"].all())
    assert not bool(step_tele["diverged_mask"].any())
    assert torch.isfinite(z_next).all()


# ----------------------------------------------------------------------
# 6. Dual Unwrapped Poincaré Sections (Metric 6 Observables)
# ----------------------------------------------------------------------
def test_dual_poincare_unwrapped_crossings_and_velocity_filter() -> None:
    sys_obj = DoublePendulum()
    # Synthetic trajectory with:
    # Step 0->1: theta1 crosses 0 upward with p1=5, p2=0 -> dtheta1/dt > 0 (VALID upper crossing)
    # Step 1->2: theta1 crosses +2*pi upward with p1=5, p2=0 -> dtheta1/dt > 0 (VALID unwrapped crossing!)
    # Step 2->3: theta1 crosses +4*pi upward linearly, BUT p1=1, p2=4 -> dtheta1/dt < 0 (REJECTED by velocity filter!)
    # Step 3->4: theta2 crosses -2*pi upward with p1=0, p2=5 -> dtheta2/dt > 0 (VALID outer crossing)
    traj = torch.tensor(
        [
            [
                [-0.2, 3.0 * math.pi + 0.5, 5.0, 0.0],
                [0.2, 3.0 * math.pi + 0.5, 5.0, 0.0],
                [2.0 * math.pi - 0.1, -3.0 * math.pi + 0.25, 5.0, 0.0],
                [2.0 * math.pi + 0.1, -3.0 * math.pi + 0.25, 5.0, 0.0],
                [4.0 * math.pi - 0.1, 4.0 * math.pi - 0.1, 1.0, 4.0],
                [4.0 * math.pi + 0.1, 4.0 * math.pi + 0.1, 1.0, 4.0],
                [4.0 * math.pi + 0.2, -2.0 * math.pi - 0.1, 0.0, 5.0],
                [4.0 * math.pi + 0.2, -2.0 * math.pi + 0.1, 0.0, 5.0],
            ]
        ],
        dtype=torch.float64,
    )
    obs = sys_obj.compute_observables(traj, traj, valid_steps=None)
    sc = obs["scalars"]
    arr = obs["arrays"]

    # Upper rod: crosses 0 (step 0->1) and 2*pi (step 2->3); 4*pi (step 4->5) rejected by dtheta1/dt < 0
    assert sc["poincare_upper_pred_crossings"] == 2
    assert sc["poincare_upper_crossing_ratio"] == pytest.approx(1.0)
    # Partner angles must be strictly wrapped into [-pi, pi)
    up_angles = arr["poincare_upper_pred"][:, 0]
    assert bool(((up_angles >= -math.pi) & (up_angles < math.pi)).all())

    # Outer rod: crosses 4*pi (step 4->5, dtheta2/dt > 0) and -2*pi (step 6->7, dtheta2/dt > 0)
    assert sc["poincare_outer_pred_crossings"] == 2
    out_angles = arr["poincare_outer_pred"][:, 0]
    assert bool(((out_angles >= -math.pi) & (out_angles < math.pi)).all())

    # Verify valid_steps truncation masks out post-blowup crossings
    obs_trunc = sys_obj.compute_observables(traj, traj, valid_steps=torch.tensor([2], dtype=torch.int64))
    assert obs_trunc["scalars"]["poincare_upper_pred_crossings"] == 1
    assert obs_trunc["scalars"]["poincare_outer_pred_crossings"] == 0
