"""Gate 2 machine-precision physics unit tests for the 4D Hénon-Heiles system."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from noethers_mandate.systems.henon_heiles import HenonHeiles


def _sample_random_states(batch_size: int = 32, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((batch_size, 4), generator=gen, dtype=torch.float64) * 0.6


def test_identity_config_and_validation() -> None:
    sys_default = HenonHeiles()
    assert sys_default.name == "henon_heiles"
    assert sys_default.dim == 4
    assert sys_default.dof == 2
    assert sys_default.coord_names == ("x", "y", "px", "py")
    assert math.isclose(sys_default.lam, 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(sys_default.e_crit, 1.0 / 6.0, rel_tol=0.0, abs_tol=1e-15)

    sys_cfg = HenonHeiles.from_config({"physics": {"lam": 2.0, "boundary_eps": 1e-9}})
    assert math.isclose(sys_cfg.lam, 2.0)
    assert math.isclose(sys_cfg.e_crit, 1.0 / 24.0)
    assert math.isclose(sys_cfg.boundary_eps, 1e-9)

    with pytest.raises(ValueError, match="lam"):
        HenonHeiles(lam=0.0)
    with pytest.raises(ValueError, match="lam"):
        HenonHeiles(lam=-1.0)
    with pytest.raises(ValueError, match="boundary_eps"):
        HenonHeiles(boundary_eps=-1e-12)


@pytest.mark.parametrize("lam", [1.0, 2.5])
def test_vector_field_matches_autograd_and_finite_diff(lam: float) -> None:
    sys = HenonHeiles(lam=lam)
    z = _sample_random_states(batch_size=32, seed=101).requires_grad_(True)

    # 1. Exact autograd check: f(z) == J @ grad_z H(z)
    h_val = sys.hamiltonian(z)
    (grad_h,) = torch.autograd.grad(h_val.sum(), z)
    j_mat = sys.symplectic_matrix()
    f_autograd = grad_h @ j_mat.T
    f_analytic = sys.vector_field(z.detach())

    assert torch.allclose(f_analytic, f_autograd, atol=1e-13, rtol=1e-13)

    # 2. Central finite-difference check on H(z)
    eps = 1e-6
    z_det = z.detach()
    grad_fd = torch.zeros_like(z_det)
    for idx in range(4):
        dz = torch.zeros_like(z_det)
        dz[:, idx] = eps
        grad_fd[:, idx] = (sys.hamiltonian(z_det + dz) - sys.hamiltonian(z_det - dz)) / (
            2.0 * eps
        )
    f_fd = grad_fd @ j_mat.T
    assert torch.allclose(f_analytic, f_fd, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("lam", [1.0, 2.5])
def test_jacobian_matches_autograd_finite_diff_and_hamiltonian_structure(lam: float) -> None:
    sys = HenonHeiles(lam=lam)
    z = _sample_random_states(batch_size=16, seed=202)
    jac_analytic = sys.jacobian(z)

    # 1. Central finite-difference check on vector_field(z)
    eps = 1e-6
    jac_fd = torch.zeros_like(jac_analytic)
    for col in range(4):
        dz = torch.zeros_like(z)
        dz[:, col] = eps
        jac_fd[:, :, col] = (
            sys.vector_field(z + dz) - sys.vector_field(z - dz)
        ) / (2.0 * eps)
    assert torch.allclose(jac_analytic, jac_fd, atol=1e-9, rtol=1e-10)

    # 2. Exact PyTorch autograd Jacobian check per sample
    for i in range(4):
        jac_auto = torch.autograd.functional.jacobian(
            lambda s: sys.vector_field(s.unsqueeze(0)).squeeze(0), z[i]
        )
        assert torch.allclose(jac_analytic[i], jac_auto, atol=1e-13, rtol=1e-13)

    # 3. Hamiltonian matrix condition: J @ Df + (Df)^T @ J == 0 and Tr(Df) == 0
    j_mat = sys.symplectic_matrix()
    lhs = torch.einsum("ij,bjk->bik", j_mat, jac_analytic) + torch.einsum(
        "bji,jk->bik", jac_analytic, j_mat
    )
    assert torch.allclose(lhs, torch.zeros_like(lhs), atol=1e-13)
    traces = torch.diagonal(jac_analytic, dim1=-2, dim2=-1).sum(dim=-1)
    assert torch.allclose(traces, torch.zeros_like(traces), atol=1e-13)


@pytest.mark.parametrize("lam", [1.0, 1.75])
def test_equilibria_and_saddle_points(lam: float) -> None:
    sys = HenonHeiles(lam=lam)
    s3 = math.sqrt(3.0)
    equilibria = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],  # Stable center
            [0.0, 1.0 / lam, 0.0, 0.0],  # Saddle 1
            [s3 / (2.0 * lam), -1.0 / (2.0 * lam), 0.0, 0.0],  # Saddle 2
            [-s3 / (2.0 * lam), -1.0 / (2.0 * lam), 0.0, 0.0],  # Saddle 3
        ],
        dtype=torch.float64,
    )

    # Vector field vanishes at all 4 stationary points
    f_eq = sys.vector_field(equilibria)
    assert torch.allclose(f_eq, torch.zeros_like(f_eq), atol=1e-14)

    # Energy is 0 at center and exactly E_crit at all 3 saddles
    h_eq = sys.hamiltonian(equilibria)
    expected_h = torch.tensor(
        [0.0, sys.e_crit, sys.e_crit, sys.e_crit], dtype=torch.float64
    )
    assert torch.allclose(h_eq, expected_h, atol=1e-14)


def test_threefold_rotational_symmetry() -> None:
    sys = HenonHeiles(lam=1.0)
    z = _sample_random_states(batch_size=32, seed=303)

    theta = 2.0 * math.pi / 3.0
    c, s = math.cos(theta), math.sin(theta)
    rot_2d = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)

    q_rot = z[:, :2] @ rot_2d.T
    p_rot = z[:, 2:] @ rot_2d.T
    z_rot = torch.cat((q_rot, p_rot), dim=1)

    assert torch.allclose(sys.hamiltonian(z), sys.hamiltonian(z_rot), atol=1e-14)


def test_admissibility_gate_edge_cases() -> None:
    sys = HenonHeiles(lam=1.0, boundary_eps=1e-12)
    states = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],  # 0: Origin (admissible)
            [0.1, -0.1, 0.2, -0.2],  # 1: Inside well, H < E_crit (admissible)
            [0.0, 1.0, 0.0, 0.0],  # 2: Exact saddle point (rejected)
            [0.0, 0.0, math.sqrt(2.0 * sys.e_crit), 0.0],  # 3: Exact E_crit at origin (rejected)
            [0.0, 0.0, 0.8, 0.0],  # 4: Inside triangle, H > E_crit (rejected)
            [0.0, 2.0, 0.0, 0.0],  # 5: Outside triangle with H < 0 < E_crit! (rejected)
            [1.5, -1.0, 0.0, 0.0],  # 6: Far outside triangle, negative V (rejected)
            [0.0, -0.5 + 1e-13, 0.0, 0.0],  # 7: Inside by < boundary_eps (rejected)
            [float("nan"), 0.0, 0.0, 0.0],  # 8: NaN state (rejected)
        ],
        dtype=torch.float64,
    )

    mask = sys.is_admissible(states)
    expected = torch.tensor(
        [True, True, False, False, False, False, False, False, False],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)


def test_numpy_adapters_and_autograd_hygiene() -> None:
    sys = HenonHeiles(lam=1.0)
    z_np = _sample_random_states(batch_size=8, seed=404).numpy()
    z_t = torch.from_numpy(z_np)

    assert np.allclose(sys.hamiltonian_np(z_np), sys.hamiltonian(z_t).numpy())
    assert np.allclose(sys.vector_field_np(z_np), sys.vector_field(z_t).numpy())
    assert np.allclose(sys.jacobian_np(z_np), sys.jacobian(z_t).numpy())

    # Nested autograd check: differentiating vector_field must succeed with zero in-place errors
    z_req = z_t.clone().requires_grad_(True)
    f_out = sys.vector_field(z_req)
    (grad_f,) = torch.autograd.grad(f_out.pow(2).sum(), z_req, create_graph=True)
    assert grad_f.shape == z_req.shape and torch.isfinite(grad_f).all()