"""Unit tests for the HamiltonianSystem abstract base class."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from noethers_mandate.systems.base import HamiltonianSystem


class _DummyHarmonicOscillator(HamiltonianSystem):
    """Minimal 1-DoF (2D) harmonic oscillator H = 0.5 * (p^2 + omega^2 * q^2)."""

    def __init__(self, omega: float = 2.0) -> None:
        super().__init__(
            name="dummy_sho",
            coord_names=("q", "p"),
            params={"omega": omega},
        )
        self._omega = omega

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        self._validate_state(z)
        q, p = z[:, 0], z[:, 1]
        return 0.5 * (p**2 + (self._omega**2) * (q**2))

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        self._validate_state(z)
        q, p = z[:, 0], z[:, 1]
        dq = p
        dp = -(self._omega**2) * q
        return torch.stack((dq, dp), dim=1)

    def jacobian(self, z: torch.Tensor) -> torch.Tensor:
        self._validate_state(z)
        batch_size = z.shape[0]
        jac = torch.zeros((batch_size, 2, 2), dtype=torch.float64, device=z.device)
        jac[:, 0, 1] = 1.0
        jac[:, 1, 0] = -(self._omega**2)
        return jac

    def is_admissible(self, z: torch.Tensor) -> torch.Tensor:
        self._validate_state(z)
        return torch.ones(z.shape[0], dtype=torch.bool, device=z.device)


def test_identity_and_immutability() -> None:
    sys = _DummyHarmonicOscillator(omega=1.5)
    assert sys.name == "dummy_sho"
    assert sys.dim == 2
    assert sys.dof == 1
    assert sys.coord_names == ("q", "p")
    assert sys.params["omega"] == 1.5

    with pytest.raises(TypeError):
        sys.params["omega"] = 3.0  # type: ignore[index]


def test_invalid_init_rejected() -> None:
    class _BadSystem(_DummyHarmonicOscillator):
        def __init__(self, name: str, coord_names: tuple[str, ...]) -> None:
            HamiltonianSystem.__init__(self, name=name, coord_names=coord_names, params={})

    with pytest.raises(ValueError, match="non-empty"):
        _BadSystem(name="", coord_names=("q", "p"))

    with pytest.raises(ValueError, match="even integer"):
        _BadSystem(name="odd_sys", coord_names=("q1", "q2", "p1"))


def test_validate_state_guardrails() -> None:
    sys = _DummyHarmonicOscillator()

    with pytest.raises(TypeError, match="float64"):
        sys.hamiltonian(torch.zeros((4, 2), dtype=torch.float32))

    with pytest.raises(ValueError, match=r"\(B, 2\)"):
        sys.hamiltonian(torch.zeros((2,), dtype=torch.float64))

    with pytest.raises(ValueError, match=r"\(B, 2\)"):
        sys.hamiltonian(torch.zeros((4, 3), dtype=torch.float64))

    with pytest.raises(TypeError, match="torch.Tensor"):
        sys.hamiltonian(np.zeros((4, 2), dtype=np.float64))  # type: ignore[arg-type]


def test_symplectic_matrix_properties() -> None:
    sys = _DummyHarmonicOscillator()
    j_mat = sys.symplectic_matrix()

    assert j_mat.dtype == torch.float64
    assert j_mat.shape == (2, 2)
    assert torch.allclose(j_mat.T, -j_mat)
    assert torch.allclose(j_mat @ j_mat, -torch.eye(2, dtype=torch.float64))


def test_concrete_defaults() -> None:
    sys = _DummyHarmonicOscillator(omega=2.0)
    z1 = torch.tensor([[1.0, 2.0], [0.0, 0.0]], dtype=torch.float64)
    z2 = torch.tensor([[0.5, -1.0], [0.0, 0.0]], dtype=torch.float64)

    assert torch.allclose(sys.state_diff(z1, z2), z1 - z2)
    assert sys.secondary_invariants(z1) == {}

    scales = sys.energy_scale(z1, floor=1e-6)
    expected_e0 = 0.5 * (2.0**2 + (2.0**2) * (1.0**2))
    assert torch.allclose(scales, torch.tensor([expected_e0, 1e-6], dtype=torch.float64))


def test_numpy_adapters_and_float64_lock() -> None:
    sys = _DummyHarmonicOscillator(omega=2.0)
    z_np = np.array([[1.0, 0.5], [-0.5, 2.0]], dtype=np.float64)
    z_t = torch.from_numpy(z_np)

    h_np = sys.hamiltonian_np(z_np)
    f_np = sys.vector_field_np(z_np)
    j_np = sys.jacobian_np(z_np)

    assert h_np.dtype == np.float64 and np.allclose(h_np, sys.hamiltonian(z_t).numpy())
    assert f_np.dtype == np.float64 and np.allclose(f_np, sys.vector_field(z_t).numpy())
    assert j_np.dtype == np.float64 and np.allclose(j_np, sys.jacobian(z_t).numpy())

    # Non-contiguous slice should still work cleanly
    z_noncontig = np.asfortranarray(z_np)
    assert np.allclose(sys.vector_field_np(z_noncontig), f_np)

    with pytest.raises(TypeError, match="np.float64"):
        sys.vector_field_np(z_np.astype(np.float32))