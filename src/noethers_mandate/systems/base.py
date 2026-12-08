"""Abstract base interface for autonomous Hamiltonian physical universes.

All physical systems in *The Noether Mandate* inherit from ``HamiltonianSystem``,
implementing vectorized, out-of-place ``torch.float64`` physics kernels and
inheriting zero-copy NumPy adapters for offline ``GLRK4`` dataset synthesis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Callable
from types import MappingProxyType
from typing import Any

import numpy as np
import torch


class HamiltonianSystem(ABC):
    """Abstract base class defining the unified contract for physical universes.

    Canonical coordinates are strictly ordered as ``z = [q_1, ..., q_n, p_1, ..., p_n]``
    with state-space dimension ``D = 2n`` in ``torch.float64``.

    Parameters
    ----------
    name : str
        Canonical universe identifier (e.g., ``"henon_heiles"``, ``"stormer_6d"``).
    coord_names : tuple[str, ...]
        Exact canonical coordinate ordering of length ``D`` (even integer).
    params : Mapping[str, Any]
        Frozen physical constants loaded from ``configs/{system}.yaml``.
    """

    def __init__(
        self,
        name: str,
        coord_names: tuple[str, ...],
        params: Mapping[str, Any],
    ) -> None:
        if not name:
            raise ValueError("System 'name' must be a non-empty string.")
        if len(coord_names) == 0 or len(coord_names) % 2 != 0:
            raise ValueError(
                f"Canonical phase-space dimension must be a positive even integer, "
                f"got {len(coord_names)}."
            )

        self._name: str = name
        self._coord_names: tuple[str, ...] = tuple(coord_names)
        self._dim: int = len(self._coord_names)
        self._dof: int = self._dim // 2
        self._params: Mapping[str, Any] = MappingProxyType(dict(params))

    @property
    def name(self) -> str:
        """Canonical string identifier of the physical universe."""
        return self._name

    @property
    def dim(self) -> int:
        """Total phase-space dimension ``D = 2 * dof``."""
        return self._dim

    @property
    def dof(self) -> int:
        """Number of degrees of freedom ``n = D // 2``."""
        return self._dof

    @property
    def coord_names(self) -> tuple[str, ...]:
        """Immutable tuple of canonical coordinate names ``(q_1, ..., p_n)``."""
        return self._coord_names

    @property
    def periodic_periods(self) -> tuple[float | None, ...] | None:
        """Optional per-coordinate periodic box lengths (``None`` for pure Euclidean systems)."""
        return None

    @property
    def params(self) -> Mapping[str, Any]:
        """Read-only view of the locked physical constants from YAML."""
        return self._params

    def _validate_state(self, z: torch.Tensor) -> None:
        """Enforce strict ``float64``, non-MPS device, and ``(B, D)`` batch shape.

        Parameters
        ----------
        z : torch.Tensor
            Phase-space state tensor of shape ``(B, D)`` in ``torch.float64``.
        """
        if not isinstance(z, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(z).__name__}.")
        if z.dtype != torch.float64:
            raise TypeError(
                f"Strict float64 mandate violated: expected torch.float64, got {z.dtype}."
            )
        if z.device.type == "mps":
            raise RuntimeError(
                "Apple Silicon MPS does not support float64 and is strictly banned."
            )
        if z.ndim != 2 or z.shape[1] != self._dim:
            raise ValueError(
                f"Expected state tensor of shape (B, {self._dim}), got {tuple(z.shape)}."
            )

    def _validate_trajectory(self, z_traj: torch.Tensor) -> None:
        """Enforce strict ``float64``, non-MPS device, and ``(B, T, D)`` trajectory shape.

        Parameters
        ----------
        z_traj : torch.Tensor
            Phase-space trajectory tensor of shape ``(B, T, D)`` in ``torch.float64``.
        """
        if not isinstance(z_traj, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(z_traj).__name__}.")
        if z_traj.dtype != torch.float64:
            raise TypeError(
                f"Strict float64 mandate violated: expected torch.float64, got {z_traj.dtype}."
            )
        if z_traj.device.type == "mps":
            raise RuntimeError(
                "Apple Silicon MPS does not support float64 and is strictly banned."
            )
        if z_traj.ndim != 3 or z_traj.shape[2] != self._dim:
            raise ValueError(
                f"Expected trajectory tensor of shape (B, T, {self._dim}), "
                f"got {tuple(z_traj.shape)}."
            )

    def symplectic_matrix(
        self, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Construct the canonical symplectic structure matrix ``J``.

        Returns
        -------
        torch.Tensor
            Skew-symmetric block matrix ``[[0, I], [-I, 0]]`` of shape ``(D, D)``
            in ``torch.float64`` on ``device``.
        """
        dev = torch.device(device)
        if dev.type == "mps":
            raise RuntimeError(
                "Apple Silicon MPS does not support float64 and is strictly banned."
            )
        eye = torch.eye(self._dof, dtype=torch.float64, device=dev)
        zeros = torch.zeros((self._dof, self._dof), dtype=torch.float64, device=dev)
        top = torch.cat((zeros, eye), dim=1)
        bottom = torch.cat((-eye, zeros), dim=1)
        return torch.cat((top, bottom), dim=0)

    @abstractmethod
    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical Hamiltonian ``H_true(z)``.

        Parameters
        ----------
        z : torch.Tensor
            Canonical state tensor of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Scalar energy per trajectory of shape ``(B,)`` in ``torch.float64``.
        """

    @abstractmethod
    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical vector field ``(dq/dt, dp/dt) = J grad H``.

        Must use pure, out-of-place PyTorch operations to preserve autograd
        compatibility during ``ImplicitMidpointIntegrator`` Newton fallbacks.

        Parameters
        ----------
        z : torch.Tensor
            Canonical state tensor of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Time derivatives of shape ``(B, D)`` in ``torch.float64``.
        """

    @abstractmethod
    def jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical vector-field Jacobian ``df(z) / dz``.

        Used by ``GLRK4Integrator`` for machine-precision damped Newton fallback
        during offline dataset synthesis.

        Parameters
        ----------
        z : torch.Tensor
            Canonical state tensor of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Batched Jacobian tensor of shape ``(B, D, D)`` in ``torch.float64``.
        """

    @abstractmethod
    def is_admissible(self, z: torch.Tensor) -> torch.Tensor:
        """Check whether states satisfy all physical domain and energy gates.

        Parameters
        ----------
        z : torch.Tensor
            Canonical state tensor of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Boolean admissibility mask of shape ``(B,)``.
        """

    def state_diff(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute topology-aware coordinate difference ``z1 - z2``.

        Defaults to Euclidean subtraction. Overridden by periodic systems
        (Double Pendulum circular angles, Lennard-Jones minimum-image box).

        Parameters
        ----------
        z1, z2 : torch.Tensor
            Canonical state tensors of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Topology-aware displacement tensor of shape ``(B, D)`` in ``torch.float64``.
        """
        self._validate_state(z1)
        self._validate_state(z2)
        if z1.shape != z2.shape:
            raise ValueError(
                f"Shape mismatch in state_diff: {tuple(z1.shape)} vs {tuple(z2.shape)}."
            )
        return z1 - z2

    def energy_scale(
        self, z0: torch.Tensor, floor: float = 1e-8
    ) -> torch.Tensor:
        """Compute safe per-trajectory energy normalization scale ``E_scale``.

        Defaults to ``clamp(|H_true(z0)|, min=floor)`` to prevent division by zero.
        Overridden by 6D Relativistic Stormer to return excess kinetic energy
        ``H_0 - m * c^2``.

        Parameters
        ----------
        z0 : torch.Tensor
            Initial state tensor of shape ``(B, D)`` in ``torch.float64``.
        floor : float, optional
            Minimum positive denominator floor, by default ``1e-8``.

        Returns
        -------
        torch.Tensor
            Positive energy scale tensor of shape ``(B,)`` in ``torch.float64``.
        """
        self._validate_state(z0)
        return torch.clamp(torch.abs(self.hamiltonian(z0)), min=floor)

    def secondary_invariants(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute any live Noether invariants beyond total energy.

        Defaults to an empty dictionary. Overridden by 10-Body Lennard-Jones
        (``linear_momentum``) and 6D Stormer (``axial_angular_momentum``).

        Parameters
        ----------
        z : torch.Tensor
            Canonical state tensor of shape ``(B, D)`` in ``torch.float64``.

        Returns
        -------
        dict[str, torch.Tensor]
            Mapping from invariant name to tensor of shape ``(B,)`` or ``(B, k)``.
        """
        self._validate_state(z)
        return {}

    def compute_observables(
        self,
        z_pred: torch.Tensor,
        z_gt: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compute system-specific Metric 6 observables (Poincaré sections, g(r), etc.).

        Defaults to an empty payload. Overridden by 4D systems (Poincaré crossings)
        and 60D Lennard-Jones (radial distribution function ``g(r)``).

        Parameters
        ----------
        z_pred : torch.Tensor
            Predicted rollout trajectories of shape ``(B, T, D)`` in ``torch.float64``.
        z_gt : torch.Tensor
            Ground-truth reference trajectories of shape ``(B, T, D)`` in ``torch.float64``.
        valid_steps : torch.Tensor | None, optional
            Per-trajectory valid pre-blowup length ``(B,)`` in ``torch.int64``.
            If ``None``, all ``T`` steps are treated as valid.

        Returns
        -------
        dict[str, dict[str, Any]]
            Structured payload ``{"scalars": {...}, "arrays": {...}}`` routed
            automatically into ``eval_summary.json`` and ``eval_series.h5``.
        """
        self._validate_trajectory(z_pred)
        self._validate_trajectory(z_gt)
        if z_pred.shape != z_gt.shape:
            raise ValueError(
                f"Shape mismatch in compute_observables: "
                f"{tuple(z_pred.shape)} vs {tuple(z_gt.shape)}."
            )
        if valid_steps is not None:
            if valid_steps.ndim != 1 or valid_steps.shape[0] != z_pred.shape[0]:
                raise ValueError(
                    f"Expected valid_steps of shape ({z_pred.shape[0]},), "
                    f"got {tuple(valid_steps.shape)}."
                )
        return {"scalars": {}, "arrays": {}}

    def evaluate_boundary_instability(
        self,
        vector_field_fn: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device | str = "cpu",
    ) -> dict[str, dict[str, Any]]:
        """Compute Metric 9 mechanistic boundary instability diagnostics.

        Defaults to an empty payload. Overridden strictly by Smoothed Bunimovich
        Stadium to evaluate spurious interior force magnitude (``epsilon_interior``)
        and the signed normal force profile vs. wall distance.

        Parameters
        ----------
        vector_field_fn : Callable[[torch.Tensor], torch.Tensor]
            Callable mapping physical states ``(B, D)`` to ``(dq/dt, dp/dt)``
            in ``torch.float64`` (accepts any trained model or analytical Oracle).
        device : torch.device | str, optional
            Target evaluation device, by default ``"cpu"``.

        Returns
        -------
        dict[str, dict[str, Any]]
            Structured payload ``{"scalars": {...}, "arrays": {...}}`` routed
            automatically into ``eval_summary.json`` and ``eval_series.h5``.
        """
        dev = torch.device(device)
        if dev.type == "mps":
            raise RuntimeError(
                "Apple Silicon MPS does not support float64 and is strictly banned."
            )
        return {"scalars": {}, "arrays": {}}

    def _to_torch_cpu(self, z_np: np.ndarray) -> torch.Tensor:
        """Validate a ``float64`` NumPy array and wrap it as a zero-copy CPU tensor."""
        if not isinstance(z_np, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(z_np).__name__}.")
        if z_np.dtype != np.float64:
            raise TypeError(
                f"Strict float64 mandate violated: expected np.float64, got {z_np.dtype}."
            )
        z_t = torch.from_numpy(np.ascontiguousarray(z_np))
        self._validate_state(z_t)
        return z_t

    def hamiltonian_np(self, z_np: np.ndarray) -> np.ndarray:
        """Zero-copy NumPy adapter for ``hamiltonian(z)``."""
        with torch.no_grad():
            return self.hamiltonian(self._to_torch_cpu(z_np)).numpy()

    def vector_field_np(self, z_np: np.ndarray) -> np.ndarray:
        """Zero-copy NumPy adapter for ``vector_field(z)`` (``GLRK4`` hook)."""
        with torch.no_grad():
            return self.vector_field(self._to_torch_cpu(z_np)).numpy()

    def jacobian_np(self, z_np: np.ndarray) -> np.ndarray:
        """Zero-copy NumPy adapter for ``jacobian(z)`` (``GLRK4`` Newton hook)."""
        with torch.no_grad():
            return self.jacobian(self._to_torch_cpu(z_np)).numpy()