"""4D Hénon-Heiles autonomous Hamiltonian system.

Implements the classic 2-DoF separable polynomial chaos benchmark with
canonical coordinates ``z = [x, y, px, py]``, exact analytical Jacobian,
and rounding-safe central-well admissibility gates in strict ``torch.float64``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from noethers_mandate.systems.base import HamiltonianSystem

_SQRT3: float = math.sqrt(3.0)


class HenonHeiles(HamiltonianSystem):
    """2-DoF (4D) Hénon-Heiles galactic potential system.

    Hamiltonian:
        ``H(x, y, px, py) = 0.5 * (px^2 + py^2) + 0.5 * (x^2 + y^2)
                            + lam * (x^2 * y - (1/3) * y^3)``

    Canonical coordinate ordering: ``("x", "y", "px", "py")``.

    Parameters
    ----------
    lam : float, optional
        Cubic potential coupling constant (strictly positive), by default ``1.0``.
    boundary_eps : float, optional
        Numerical safety buffer subtracted from the central-triangle and
        escape-energy boundaries in ``is_admissible``, by default ``1e-12``.
    """

    def __init__(self, lam: float = 1.0, boundary_eps: float = 1e-12) -> None:
        lam_f = float(lam)
        eps_f = float(boundary_eps)
        if not math.isfinite(lam_f) or lam_f <= 0.0:
            raise ValueError(f"Coupling 'lam' must be finite and > 0, got {lam}.")
        if not math.isfinite(eps_f) or eps_f < 0.0:
            raise ValueError(
                f"'boundary_eps' must be finite and >= 0, got {boundary_eps}."
            )

        self._lam: float = lam_f
        self._boundary_eps: float = eps_f
        self._e_crit: float = 1.0 / (6.0 * (lam_f**2))

        super().__init__(
            name="henon_heiles",
            coord_names=("x", "y", "px", "py"),
            params={
                "lam": self._lam,
                "e_crit": self._e_crit,
                "boundary_eps": self._boundary_eps,
            },
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> HenonHeiles:
        """Instantiate ``HenonHeiles`` from a parsed YAML configuration mapping.

        Supports either a top-level mapping containing a ``"physics"`` sub-dict
        or a flat parameter mapping.
        """
        phys = cfg.get("physics", cfg)
        return cls(
            lam=phys.get("lam", 1.0),
            boundary_eps=phys.get("boundary_eps", 1e-12),
        )

    @property
    def lam(self) -> float:
        """Cubic potential coupling constant ``lambda``."""
        return self._lam

    @property
    def e_crit(self) -> float:
        """Exact saddle-point escape energy ``E_crit = 1 / (6 * lam^2)``."""
        return self._e_crit

    @property
    def boundary_eps(self) -> float:
        """Numerical safety buffer enforced by ``is_admissible``."""
        return self._boundary_eps

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate ``H_true(z)`` for a batch of states.

        Parameters
        ----------
        z : torch.Tensor
            State tensor of shape ``(B, 4)`` in ``torch.float64`` ordered as
            ``[x, y, px, py]``.

        Returns
        -------
        torch.Tensor
            Total energy tensor of shape ``(B,)`` in ``torch.float64``.
        """
        self._validate_state(z)
        x, y, px, py = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        kinetic = 0.5 * (px * px + py * py)
        potential = 0.5 * (x * x + y * y) + self._lam * (
            x * x * y - (1.0 / 3.0) * (y * y * y)
        )
        return kinetic + potential

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate Hamilton's equations ``(dx/dt, dy/dt, dpx/dt, dpy/dt)``.

        Implemented with pure, out-of-place PyTorch operations to remain 100%
        compatible with ``ImplicitMidpointIntegrator`` autograd Newton fallbacks.

        Parameters
        ----------
        z : torch.Tensor
            State tensor of shape ``(B, 4)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Time-derivative tensor of shape ``(B, 4)`` in ``torch.float64``.
        """
        self._validate_state(z)
        x, y, px, py = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        dx = px
        dy = py
        dpx = -x - 2.0 * self._lam * x * y
        dpy = -y - self._lam * (x * x - y * y)
        return torch.stack((dx, dy, dpx, dpy), dim=1)

    def jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical vector-field Jacobian ``df(z) / dz``.

        Block structure: ``[[0, I_2], [-Hess(V), 0]]``. Built purely with
        out-of-place ``torch.stack`` operations.

        Parameters
        ----------
        z : torch.Tensor
            State tensor of shape ``(B, 4)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Batched Jacobian tensor of shape ``(B, 4, 4)`` in ``torch.float64``.
        """
        self._validate_state(z)
        x, y = z[:, 0], z[:, 1]
        zeros = torch.zeros_like(x)
        ones = torch.ones_like(x)

        j20 = -(1.0 + 2.0 * self._lam * y)
        j21 = -2.0 * self._lam * x
        j30 = j21
        j31 = -(1.0 - 2.0 * self._lam * y)

        row0 = torch.stack((zeros, zeros, ones, zeros), dim=-1)
        row1 = torch.stack((zeros, zeros, zeros, ones), dim=-1)
        row2 = torch.stack((j20, j21, zeros, zeros), dim=-1)
        row3 = torch.stack((j30, j31, zeros, zeros), dim=-1)
        return torch.stack((row0, row1, row2, row3), dim=-2)

    def is_admissible(self, z: torch.Tensor) -> torch.Tensor:
        """Check central-triangle containment and escape-energy boundedness.

        A state is admissible iff:
        1. ``y > -1 / (2 * lam) + boundary_eps``
        2. ``y + sqrt(3) * x < 1 / lam - boundary_eps``
        3. ``y - sqrt(3) * x < 1 / lam - boundary_eps``
        4. ``H_true(z) < E_crit - boundary_eps``

        Parameters
        ----------
        z : torch.Tensor
            State tensor of shape ``(B, 4)`` in ``torch.float64``.

        Returns
        -------
        torch.Tensor
            Boolean admissibility mask of shape ``(B,)``.
        """
        self._validate_state(z)
        x, y = z[:, 0], z[:, 1]
        inv_lam = 1.0 / self._lam
        eps = self._boundary_eps

        in_triangle = (
            (y > -0.5 * inv_lam + eps)
            & (y + _SQRT3 * x < inv_lam - eps)
            & (y - _SQRT3 * x < inv_lam - eps)
        )
        below_escape = self.hamiltonian(z) < (self._e_crit - eps)
        finite = torch.isfinite(z).all(dim=1)
        return finite & in_triangle & below_escape

    @staticmethod
    def _extract_poincare_crossings(
        z_traj: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract interpolated ``(y, py)`` crossings on the ``x = 0, px > 0`` section.

        Parameters
        ----------
        z_traj : torch.Tensor
            Trajectories of shape ``(B, T, 4)`` in ``torch.float64`` ordered as
            ``[x, y, px, py]``.
        valid_steps : torch.Tensor | None, optional
            Per-trajectory valid pre-blowup length ``(B,)`` in ``torch.int64``.

        Returns
        -------
        crossings : torch.Tensor
            Interpolated ``(y, py)`` coordinates of shape ``(N_cross, 2)`` in ``torch.float64``.
        traj_ids : torch.Tensor
            Originating trajectory indices of shape ``(N_cross,)`` in ``torch.int64``.
        """
        batch, t_len, _ = z_traj.shape
        device = z_traj.device
        if t_len < 2:
            return (
                torch.empty((0, 2), dtype=torch.float64, device=device),
                torch.empty((0,), dtype=torch.int64, device=device),
            )

        x0 = z_traj[:, :-1, 0]
        x1 = z_traj[:, 1:, 0]
        # Upward crossing of x = 0 plane
        crossed = (x0 <= 0.0) & (x1 > 0.0)

        if valid_steps is not None:
            v_steps = valid_steps.to(device=device, dtype=torch.int64)
            step_idx = torch.arange(1, t_len, device=device).unsqueeze(0)  # (1, T - 1)
            crossed = crossed & (step_idx < v_steps.unsqueeze(1))

        b_idx, t_idx = torch.nonzero(crossed, as_tuple=True)
        if b_idx.numel() == 0:
            return (
                torch.empty((0, 2), dtype=torch.float64, device=device),
                torch.empty((0,), dtype=torch.int64, device=device),
            )

        z0 = z_traj[b_idx, t_idx]      # (N, 4)
        z1 = z_traj[b_idx, t_idx + 1]  # (N, 4)
        alpha = (-z0[:, 0] / (z1[:, 0] - z0[:, 0])).unsqueeze(-1)
        z_cross = z0 + alpha * (z1 - z0)

        # Enforce positive normal momentum px > 0 at the exact interpolated crossing
        pos_px = z_cross[:, 2] > 0.0
        z_cross = z_cross[pos_px]
        b_idx = b_idx[pos_px]

        y_py = torch.stack((z_cross[:, 1], z_cross[:, 3]), dim=1)
        return y_py, b_idx

    def compute_observables(
        self,
        z_pred: torch.Tensor,
        z_gt: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Extract Metric 6 Poincaré section crossings (``x = 0, px > 0``)."""
        super().compute_observables(z_pred, z_gt, valid_steps=valid_steps)
        with torch.no_grad():
            pred_pts, pred_ids = self._extract_poincare_crossings(
                z_pred, valid_steps=valid_steps
            )
            gt_pts, gt_ids = self._extract_poincare_crossings(z_gt, valid_steps=None)

        n_pred = int(pred_pts.shape[0])
        n_gt = int(gt_pts.shape[0])
        return {
            "scalars": {
                "poincare_pred_crossings": n_pred,
                "poincare_gt_crossings": n_gt,
                "poincare_crossing_ratio": float(n_pred) / float(max(n_gt, 1)),
            },
            "arrays": {
                "poincare_pred": pred_pts.detach().cpu(),
                "poincare_pred_traj_ids": pred_ids.detach().cpu(),
                "poincare_gt": gt_pts.detach().cpu(),
                "poincare_gt_traj_ids": gt_ids.detach().cpu(),
            },
        }