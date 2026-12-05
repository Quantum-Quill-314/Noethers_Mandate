"""Gate 2 machine-precision physics unit tests for 60D Lennard-Jones Gas."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator
from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.systems.lennard_jones import LennardJones


def _make_well_separated_state(
    sys: LennardJones, batch: int = 4, seed: int = 69
) -> torch.Tensor:
    """Place N particles on a jittered 3D lattice so pairs span core, switch, and cutoff regimes."""
    rng = np.random.default_rng(seed)
    n = sys.n_particles
    # 3x2x2 lattice inside [0, L_box) has 12 slots with spacing >= L_box / 3
    grid = np.array(
        [
            [ix * (sys.l_box / 3.0), iy * (sys.l_box / 2.0), iz * (sys.l_box / 2.0)]
            for ix in range(3)
            for iy in range(2)
            for iz in range(2)
        ],
        dtype=np.float64,
    )[:n]

    z_list = []
    for _ in range(batch):
        jitter = rng.uniform(-0.25, 0.25, size=(n, 3))
        q = (grid + jitter).reshape(-1)
        p = rng.normal(0.0, 0.8, size=(n, 3))
        p -= p.mean(axis=0, keepdims=True)
        z_list.append(np.concatenate([q, p.reshape(-1)]))
    return torch.tensor(np.stack(z_list, axis=0), dtype=torch.float64)


def test_lennard_jones_init_guardrails() -> None:
    with pytest.raises(ValueError):
        LennardJones(n_particles=1)
    with pytest.raises(ValueError):
        LennardJones(l_box=5.0, r_c=2.5)  # r_c == l_box / 2 must fail
    with pytest.raises(ValueError):
        LennardJones(l_box=4.0, r_c=2.5)  # r_c > l_box / 2 must fail
    with pytest.raises(ValueError):
        LennardJones(r_on=2.5, r_c=2.5)   # r_on >= r_c must fail
    with pytest.raises(ValueError):
        LennardJones(mass=0.0)

    sys = LennardJones.from_config({"physics": {"l_box": 5.5, "r_on": 2.0, "r_c": 2.5}})
    assert sys.dim == 60 and sys.dof == 30 and sys.l_box == 5.5


def test_lennard_jones_strict_float64_and_shape_guards() -> None:
    sys = LennardJones()
    with pytest.raises(TypeError):
        sys.hamiltonian(torch.zeros((2, 60), dtype=torch.float32))
    with pytest.raises(ValueError):
        sys.vector_field(torch.zeros((2, 54), dtype=torch.float64))


def test_c2_smoothness_across_r_on_and_r_c() -> None:
    """Potential, force, and Hessian must be continuous across r_on and vanish at r_c."""
    sys = LennardJones(n_particles=2, l_box=6.0, r_on=2.0, r_c=2.5)
    eps = 1e-7

    for boundary in (sys.r_on, sys.r_c):
        z_minus = torch.zeros((1, 12), dtype=torch.float64)
        z_plus = torch.zeros((1, 12), dtype=torch.float64)
        z_minus[0, 3] = boundary - eps
        z_plus[0, 3] = boundary + eps

        assert torch.allclose(sys.hamiltonian(z_minus), sys.hamiltonian(z_plus), atol=1e-6)
        assert torch.allclose(sys.vector_field(z_minus), sys.vector_field(z_plus), atol=1e-6)
        assert torch.allclose(sys.jacobian(z_minus), sys.jacobian(z_plus), atol=1e-5)

    # Strictly zero beyond r_c
    z_far = torch.zeros((1, 12), dtype=torch.float64)
    z_far[0, 3] = sys.r_c + 1e-6
    assert float(sys.hamiltonian(z_far).item()) == 0.0
    assert torch.all(sys.vector_field(z_far) == 0.0)
    # Bottom-left K block must be identically zero
    assert torch.all(sys.jacobian(z_far)[:, 6:, :6] == 0.0)


def test_vector_field_matches_autograd_hamiltonian() -> None:
    """Analytical vector_field must match J @ grad(H_true) to machine precision."""
    sys = LennardJones(n_particles=10, l_box=6.0, r_on=2.0, r_c=2.5)
    z = _make_well_separated_state(sys, batch=5, seed=69).requires_grad_(True)

    h = sys.hamiltonian(z)
    grad_h = torch.autograd.grad(h.sum(), z)[0]
    j_mat = sys.symplectic_matrix()
    vf_autograd = grad_h @ j_mat.T
    vf_analytical = sys.vector_field(z.detach())

    assert torch.allclose(vf_analytical, vf_autograd, atol=1e-11, rtol=1e-11)


def test_analytical_jacobian_matches_finite_differences() -> None:
    """Exact 60x60 analytical Jacobian must match autograd (1e-11) and central FD (1e-7)."""
    sys = LennardJones(n_particles=10, l_box=6.0, r_on=2.0, r_c=2.5)
    z = _make_well_separated_state(sys, batch=3, seed=420)
    # Shift atom 1 closer to atom 0 (r ~= 1.3) without colliding with other lattice atoms
    z[0, 0:3] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    z[0, 3:6] = torch.tensor([0.0, 0.0, 1.3], dtype=torch.float64)
    z[0, 6:9] = torch.tensor([0.0, 2.25, 0.0], dtype=torch.float64)

    jac_exact = sys.jacobian(z)

    # 1. Machine-precision check against exact PyTorch autograd
    jac_autograd = torch.stack(
        [
            torch.autograd.functional.jacobian(
                lambda z_i: sys.vector_field(z_i.unsqueeze(0)).squeeze(0), z[b]
            )
            for b in range(z.shape[0])
        ],
        dim=0,
    )
    assert torch.allclose(jac_exact, jac_autograd, atol=1e-11, rtol=1e-11)

    # 2. Central finite-difference cross-check
    eps = 1e-6
    jac_fd = torch.empty_like(jac_exact)
    for col in range(sys.dim):
        z_p = z.clone()
        z_m = z.clone()
        z_p[:, col] += eps
        z_m[:, col] -= eps
        jac_fd[:, :, col] = (sys.vector_field(z_p) - sys.vector_field(z_m)) / (2.0 * eps)

    assert torch.allclose(jac_exact, jac_fd, atol=1e-7, rtol=1e-7)


def test_newtons_third_law_and_momentum_conservation() -> None:
    """Net force sum(F_i) must vanish identically (dP/dt == 0)."""
    sys = LennardJones(n_particles=10, l_box=5.5, r_on=2.0, r_c=2.5)
    z = _make_well_separated_state(sys, batch=4, seed=67)
    vf = sys.vector_field(z)
    forces = vf[:, sys.dof :].reshape(4, sys.n_particles, 3)
    net_force = forces.sum(dim=1)
    assert torch.allclose(net_force, torch.zeros_like(net_force), atol=1e-13)


def test_periodic_seam_invariance_and_state_diff() -> None:
    """Shifting any atom by +/- L_box must leave H, vector_field, and Jacobian bit-identical."""
    sys = LennardJones(n_particles=10, l_box=6.0, r_on=2.0, r_c=2.5)
    z1 = _make_well_separated_state(sys, batch=2, seed=69)
    z2 = z1.clone()
    z2[:, 0] += sys.l_box
    z2[:, 4] -= 2.0 * sys.l_box
    z2[:, 8] += 3.0 * sys.l_box

    assert torch.allclose(sys.hamiltonian(z1), sys.hamiltonian(z2), atol=1e-13)
    assert torch.allclose(sys.vector_field(z1), sys.vector_field(z2), atol=1e-13)
    assert torch.allclose(sys.jacobian(z1), sys.jacobian(z2), atol=1e-13)

    # state_diff wraps positions across seams but keeps momenta Euclidean
    z_a = torch.zeros((1, 60), dtype=torch.float64)
    z_b = torch.zeros((1, 60), dtype=torch.float64)
    z_a[0, 0] = 0.2
    z_b[0, 0] = 5.8  # 0.4 apart across L=6.0 seam
    z_a[0, 30] = 1.5
    z_b[0, 30] = -2.5
    diff = sys.state_diff(z_a, z_b)
    assert np.isclose(float(diff[0, 0].item()), 0.4, atol=1e-14)
    assert np.isclose(float(diff[0, 30].item()), 4.0, atol=1e-14)


def test_admissibility_across_periodic_seam() -> None:
    """is_admissible must reject pairs closer than r_sep even across a periodic boundary."""
    sys = LennardJones(n_particles=10, l_box=6.0, r_sep=1.0)
    z = _make_well_separated_state(sys, batch=2, seed=69)
    assert bool(sys.is_admissible(z).all().item())

    # Place atom 0 at x=0.1 and atom 1 at x=5.9 (0.2 apart across seam < r_sep=1.0)
    z_bad = z.clone()
    z_bad[0, 0:3] = torch.tensor([0.1, 0.0, 0.0], dtype=torch.float64)
    z_bad[0, 3:6] = torch.tensor([5.9, 0.0, 0.0], dtype=torch.float64)
    adm = sys.is_admissible(z_bad)
    assert not bool(adm[0].item()) and bool(adm[1].item())


def test_glrk4_and_implicit_midpoint_conservation_smoke() -> None:
    """Both integrators must conserve H and P on a short 60D rollout."""
    sys = LennardJones(n_particles=10, l_box=6.0, r_on=2.0, r_c=2.5)
    z0 = _make_well_separated_state(sys, batch=2, seed=69)
    dt = 0.005

    # GLRK4 via NumPy adapters + analytical Jacobian
    glrk = GLRK4Integrator(GLRK4Config(tol=1e-12))
    traj_np, tel = glrk.rollout(
        z0=z0.numpy(),
        dt=dt,
        n_steps=20,
        f=sys.vector_field_np,
        s_state=np.ones(sys.dim, dtype=np.float64),
        jac_fn=sys.jacobian_np,
    )
    assert not bool(tel["diverged_mask"].any())
    z_end = torch.from_numpy(traj_np[:, -1, :])
    assert torch.allclose(sys.hamiltonian(z0), sys.hamiltonian(z_end), atol=1e-10)
    assert torch.allclose(
        sys.secondary_invariants(z0)["linear_momentum"],
        sys.secondary_invariants(z_end)["linear_momentum"],
        atol=1e-12,
    )

    # Implicit Midpoint (PyTorch)
    im = ImplicitMidpointIntegrator(ImplicitMidpointConfig(tol=1e-12, backward_mode="unrolled"))
    traj_im, tel_im = im.rollout(
        z0=z0,
        dt=dt,
        n_steps=10,
        f=sys.vector_field,
        s_state=torch.ones(sys.dim, dtype=torch.float64),
    )
    assert not bool(tel_im["diverged_mask"].any())
    assert torch.allclose(
        sys.secondary_invariants(z0)["linear_momentum"],
        sys.secondary_invariants(traj_im[:, -1, :])["linear_momentum"],
        atol=1e-12,
    )