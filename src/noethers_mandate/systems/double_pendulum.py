"""4D Non-Separable Double Pendulum autonomous Hamiltonian system in strict float64.

Implements the asymmetric 2-DoF (4D) Double Pendulum with:
- Canonical coordinate ordering ``z = [theta1, theta2, p1, p2]``.
- Non-negative shifted potential ``V = (m1 + m2) g l1 (1 - cos(theta1)) + m2 g l2 (1 - cos(theta2))``
  so ``H_true(z) >= 0`` everywhere (eliminating the H = 0 Metric 3 denominator singularity).
- Pure out-of-place ``torch.float64`` physics kernels and exact analytical 4x4 Jacobian
  for machine-precision ``GLRK4`` damped Newton fallback.
- Geodesic circular wrapping ``atan2(sin(dtheta), cos(dtheta))`` in ``state_diff`` for
  Metric 5 RMS errors and Gate 5 FTLE distances, plus ``periodic_periods`` for smooth
  ``(cos, sin)`` torus embeddings inside ``CanonicalNormalizer``.
- Dual unwrapped Poincaré section observables (upper rod and outer rod) filtered by
  exact angular velocities ``dtheta_i / dt > 0``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from noethers_mandate.systems.base import HamiltonianSystem

_TWO_PI: float = 2.0 * math.pi


def _wrap_angle_pi(theta: torch.Tensor) -> torch.Tensor:
    """Wrap arbitrary unwrapped angles strictly into ``[-pi, pi)``."""
    return torch.remainder(theta + math.pi, _TWO_PI) - math.pi


class DoublePendulum(HamiltonianSystem):
    """2-DoF (4D) non-separable Double Pendulum in ``torch.float64``.

    Parameters
    ----------
    m1 : float, default=3.0
        Mass of the inner (upper) bob ``m1 > 0``.
    m2 : float, default=1.0
        Mass of the outer (lower) bob ``m2 > 0``.
    l1 : float, default=1.0
        Length of the inner rod ``l1 > 0``.
    l2 : float, default=1.0
        Length of the outer rod ``l2 > 0``.
    g : float, default=10.0
        Gravitational acceleration ``g > 0``.
    """

    def __init__(
        self,
        m1: float = 3.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        g: float = 10.0,
    ) -> None:
        m1_f = float(m1)
        m2_f = float(m2)
        l1_f = float(l1)
        l2_f = float(l2)
        g_f = float(g)

        for label, val in (
            ("m1", m1_f),
            ("m2", m2_f),
            ("l1", l1_f),
            ("l2", l2_f),
            ("g", g_f),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"'{label}' must be finite and > 0, got {val}.")

        self._m1: float = m1_f
        self._m2: float = m2_f
        self._l1: float = l1_f
        self._l2: float = l2_f
        self._g: float = g_f
        self._m_tot: float = m1_f + m2_f
        self._v_max: float = 2.0 * self._m_tot * g_f * l1_f + 2.0 * m2_f * g_f * l2_f

        super().__init__(
            name="double_pendulum",
            coord_names=("theta1", "theta2", "p1", "p2"),
            params={
                "m1": self._m1,
                "m2": self._m2,
                "l1": self._l1,
                "l2": self._l2,
                "g": self._g,
                "v_max": self._v_max,
            },
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> DoublePendulum:
        """Instantiate ``DoublePendulum`` from a parsed YAML configuration mapping."""
        phys = cfg.get("physics", cfg)
        return cls(
            m1=float(phys.get("m1", 3.0)),
            m2=float(phys.get("m2", 1.0)),
            l1=float(phys.get("l1", 1.0)),
            l2=float(phys.get("l2", 1.0)),
            g=float(phys.get("g", 10.0)),
        )

    @property
    def m1(self) -> float:
        return self._m1

    @property
    def m2(self) -> float:
        return self._m2

    @property
    def l1(self) -> float:
        return self._l1

    @property
    def l2(self) -> float:
        return self._l2

    @property
    def g(self) -> float:
        return self._g

    @property
    def v_max(self) -> float:
        """Maximum potential energy at the inverted equilibrium ``(pi, pi)``."""
        return self._v_max

    @property
    def periodic_periods(self) -> tuple[float | None, ...]:
        """Periodic ``2*pi`` circle on ``(theta1, theta2)``; ``None`` on ``(p1, p2)``."""
        return (_TWO_PI, _TWO_PI, None, None)

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate total non-negative energy ``H_true(z) = T(theta, p) + V(theta)``."""
        self._validate_state(z)
        th1, th2, p1, p2 = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        delta = th1 - th2
        cos_d = torch.cos(delta)
        sin_d = torch.sin(delta)

        l1_sq = self._l1 * self._l1
        l2_sq = self._l2 * self._l2
        d_mat = self._m1 + self._m2 * sin_d * sin_d
        denom = 2.0 * self._m2 * l1_sq * l2_sq * d_mat

        num = (
            self._m2 * l2_sq * p1 * p1
            + self._m_tot * l1_sq * p2 * p2
            - 2.0 * self._m2 * self._l1 * self._l2 * p1 * p2 * cos_d
        )
        kinetic = num / denom
        potential = (
            self._m_tot * self._g * self._l1 * (1.0 - torch.cos(th1))
            + self._m2 * self._g * self._l2 * (1.0 - torch.cos(th2))
        )
        return kinetic + potential

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate Hamilton's equations ``(dth1/dt, dth2/dt, dp1/dt, dp2/dt)`` out-of-place."""
        self._validate_state(z)
        th1, th2, p1, p2 = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        delta = th1 - th2
        cos_d = torch.cos(delta)
        sin_d = torch.sin(delta)

        l1_sq = self._l1 * self._l1
        l2_sq = self._l2 * self._l2
        l1_l2 = self._l1 * self._l2
        d_mat = self._m1 + self._m2 * sin_d * sin_d
        inv_denom = 1.0 / (self._m2 * l1_sq * l2_sq * d_mat)

        dth1 = (self._m2 * l2_sq * p1 - self._m2 * l1_l2 * p2 * cos_d) * inv_denom
        dth2 = (self._m_tot * l1_sq * p2 - self._m2 * l1_l2 * p1 * cos_d) * inv_denom

        num = (
            self._m2 * l2_sq * p1 * p1
            + self._m_tot * l1_sq * p2 * p2
            - 2.0 * self._m2 * l1_l2 * p1 * p2 * cos_d
        )
        h1 = (p1 * p2 * sin_d) / (l1_l2 * d_mat)
        h2 = (num * sin_d * cos_d) / (l1_sq * l2_sq * d_mat * d_mat)
        dt_ddelta = h1 - h2

        dp1 = -self._m_tot * self._g * self._l1 * torch.sin(th1) - dt_ddelta
        dp2 = -self._m2 * self._g * self._l2 * torch.sin(th2) + dt_ddelta
        return torch.stack((dth1, dth2, dp1, dp2), dim=1)

    def jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical ``(B, 4, 4)`` vector-field Jacobian ``df(z)/dz``.

        Uses the inverse-mass-matrix parameterization ``T = 0.5 * p^T A(delta) p``
        so all mixed partial derivatives remain exact to machine precision in ``float64``.
        """
        self._validate_state(z)
        th1, th2, p1, p2 = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        delta = th1 - th2
        cos_d = torch.cos(delta)
        sin_d = torch.sin(delta)
        cos_2d = cos_d * cos_d - sin_d * sin_d
        sin_2d = 2.0 * sin_d * cos_d

        l1_sq = self._l1 * self._l1
        l2_sq = self._l2 * self._l2
        l1_l2 = self._l1 * self._l2

        d_mat = self._m1 + self._m2 * sin_d * sin_d
        d2 = d_mat * d_mat
        d3 = d2 * d_mat
        dd = self._m2 * sin_2d
        d2d = 2.0 * self._m2 * cos_2d

        # Inverse mass matrix entries A(delta) = [[a11, a12], [a12, a22]]
        c_inv = 1.0 / (self._m2 * l1_sq * l2_sq * d_mat)
        a11 = (self._m2 * l2_sq) * c_inv
        a22 = (self._m_tot * l1_sq) * c_inv
        a12 = (-self._m2 * l1_l2 * cos_d) * c_inv

        # First derivatives of A(delta) w.r.t. delta
        da11 = -a11 * dd / d_mat
        da22 = -a22 * dd / d_mat
        da12 = (sin_d * d_mat + cos_d * dd) / (l1_l2 * d2)

        ddth1_dd = da11 * p1 + da12 * p2
        ddth2_dd = da12 * p1 + da22 * p2

        # Second derivatives of A(delta) w.r.t. delta -> d^2 T / d delta^2
        d2_inv_d = (2.0 * dd * dd - d_mat * d2d) / d3
        d2a11 = (1.0 / l1_sq) * d2_inv_d
        d2a22 = (self._m_tot / (self._m2 * l2_sq)) * d2_inv_d
        d2a12 = -(1.0 / l1_l2) * (
            -cos_d / d_mat + 2.0 * sin_d * dd / d2 + cos_d * d2_inv_d
        )
        d2t_dd2 = 0.5 * (d2a11 * p1 * p1 + 2.0 * d2a12 * p1 * p2 + d2a22 * p2 * p2)

        j20 = -self._m_tot * self._g * self._l1 * torch.cos(th1) - d2t_dd2
        j21 = d2t_dd2
        j30 = d2t_dd2
        j31 = -self._m2 * self._g * self._l2 * torch.cos(th2) - d2t_dd2

        row0 = torch.stack((ddth1_dd, -ddth1_dd, a11, a12), dim=-1)
        row1 = torch.stack((ddth2_dd, -ddth2_dd, a12, a22), dim=-1)
        row2 = torch.stack((j20, j21, -ddth1_dd, -ddth2_dd), dim=-1)
        row3 = torch.stack((j30, j31, ddth1_dd, ddth2_dd), dim=-1)
        return torch.stack((row0, row1, row2, row3), dim=-2)

    def is_admissible(self, z: torch.Tensor) -> torch.Tensor:
        """All finite states are physically admissible (mass matrix is globally SPD)."""
        self._validate_state(z)
        return torch.isfinite(z).all(dim=1)

    def state_diff(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute exact geodesic circular difference on angles and Euclidean difference on momenta."""
        self._validate_state(z1)
        self._validate_state(z2)
        if z1.shape != z2.shape:
            raise ValueError(
                f"Shape mismatch in state_diff: {tuple(z1.shape)} vs {tuple(z2.shape)}."
            )
        raw_dth = z1[:, :2] - z2[:, :2]
        dth = torch.atan2(torch.sin(raw_dth), torch.cos(raw_dth))
        dp = z1[:, 2:] - z2[:, 2:]
        return torch.cat((dth, dp), dim=1)

    def _extract_rod_poincare_crossings(
        self,
        z_traj: torch.Tensor,
        rod_idx: int,
        valid_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract interpolated ``(wrapped_theta_other, p_other)`` on ``theta_rod = 0 (mod 2*pi), dtheta_rod/dt > 0``."""
        _, t_len, _ = z_traj.shape
        device = z_traj.device
        if t_len < 2:
            return (
                torch.empty((0, 2), dtype=torch.float64, device=device),
                torch.empty((0,), dtype=torch.int64, device=device),
            )

        th0 = z_traj[:, :-1, rod_idx]
        th1 = z_traj[:, 1:, rod_idx]

        # Upward crossing of any integer multiple 2*pi*k occurs iff ceil(th1/2pi) > ceil(th0/2pi)
        n0 = torch.ceil(th0 / _TWO_PI)
        n1 = torch.ceil(th1 / _TWO_PI)
        crossed = n1 > n0

        if valid_steps is not None:
            v_steps = valid_steps.to(device=device, dtype=torch.int64)
            step_idx = torch.arange(1, t_len, device=device).unsqueeze(0)
            crossed = crossed & (step_idx < v_steps.unsqueeze(1))

        b_idx, t_idx = torch.nonzero(crossed, as_tuple=True)
        if b_idx.numel() == 0:
            return (
                torch.empty((0, 2), dtype=torch.float64, device=device),
                torch.empty((0,), dtype=torch.int64, device=device),
            )

        z0 = z_traj[b_idx, t_idx]          # (N, 4)
        z1 = z_traj[b_idx, t_idx + 1]      # (N, 4)
        target_angle = n0[b_idx, t_idx] * _TWO_PI
        alpha = ((target_angle - z0[:, rod_idx]) / (z1[:, rod_idx] - z0[:, rod_idx])).unsqueeze(-1)
        z_cross = z0 + alpha * (z1 - z0)

        # Evaluate true angular velocity dtheta_rod/dt (distinct from sign(p_rod) due to non-separability)
        dz_cross = self.vector_field(z_cross)
        pos_vel = dz_cross[:, rod_idx] > 0.0
        z_cross = z_cross[pos_vel]
        b_idx = b_idx[pos_vel]

        other_idx = 1 - rod_idx
        theta_other_wrapped = _wrap_angle_pi(z_cross[:, other_idx])
        p_other = z_cross[:, 2 + other_idx]
        pts = torch.stack((theta_other_wrapped, p_other), dim=1)
        return pts, b_idx

    def compute_observables(
        self,
        z_pred: torch.Tensor,
        z_gt: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Extract Metric 6 dual Poincaré sections (upper rod and outer rod)."""
        super().compute_observables(z_pred, z_gt, valid_steps=valid_steps)
        with torch.no_grad():
            up_pred, up_pred_ids = self._extract_rod_poincare_crossings(
                z_pred, rod_idx=0, valid_steps=valid_steps
            )
            up_gt, up_gt_ids = self._extract_rod_poincare_crossings(
                z_gt, rod_idx=0, valid_steps=None
            )
            out_pred, out_pred_ids = self._extract_rod_poincare_crossings(
                z_pred, rod_idx=1, valid_steps=valid_steps
            )
            out_gt, out_gt_ids = self._extract_rod_poincare_crossings(
                z_gt, rod_idx=1, valid_steps=None
            )

        n_up_pred, n_up_gt = int(up_pred.shape[0]), int(up_gt.shape[0])
        n_out_pred, n_out_gt = int(out_pred.shape[0]), int(out_gt.shape[0])
        return {
            "scalars": {
                "poincare_upper_pred_crossings": n_up_pred,
                "poincare_upper_gt_crossings": n_up_gt,
                "poincare_upper_crossing_ratio": float(n_up_pred) / float(max(n_up_gt, 1)),
                "poincare_outer_pred_crossings": n_out_pred,
                "poincare_outer_gt_crossings": n_out_gt,
                "poincare_outer_crossing_ratio": float(n_out_pred) / float(max(n_out_gt, 1)),
            },
            "arrays": {
                "poincare_upper_pred": up_pred.detach().cpu(),
                "poincare_upper_pred_traj_ids": up_pred_ids.detach().cpu(),
                "poincare_upper_gt": up_gt.detach().cpu(),
                "poincare_upper_gt_traj_ids": up_gt_ids.detach().cpu(),
                "poincare_outer_pred": out_pred.detach().cpu(),
                "poincare_outer_pred_traj_ids": out_pred_ids.detach().cpu(),
                "poincare_outer_gt": out_gt.detach().cpu(),
                "poincare_outer_gt_traj_ids": out_gt_ids.detach().cpu(),
            },
        }
