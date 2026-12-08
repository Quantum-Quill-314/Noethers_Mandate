"""60D (10-Body) Lennard-Jones Gas autonomous Hamiltonian system in strict float64.

Implements an N-particle (default N=10) 3D Lennard-Jones gas in a periodic cubic
box of side length ``L_box`` with:
- Canonical coordinate ordering ``z = [r_1, ..., r_N, p_1, ..., p_N]`` (``D = 6N``).
- Minimum-image periodic wrapping confined strictly to pairwise interactions and
  ``state_diff`` (integrators remain in unwrapped Euclidean ``R^D``).
- Textbook ``C^2``-smooth quintic switching window over ``[r_on, r_c]`` preserving
  the exact core potential and ensuring a continuous analytical ``D x D`` Jacobian.
- Passive Noether invariant auditing for Total Linear Momentum ``P = sum(p_i)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from noethers_mandate.systems.base import HamiltonianSystem


def _build_coord_names(n_particles: int) -> tuple[str, ...]:
    """Generate canonical coordinate names ``(x0, y0, z0, ..., px0, py0, pz0, ...)``."""
    pos = [f"{axis}{i}" for i in range(n_particles) for axis in ("x", "y", "z")]
    mom = [f"p{axis}{i}" for i in range(n_particles) for axis in ("x", "y", "z")]
    return tuple(pos + mom)


class LennardJones(HamiltonianSystem):
    """N-Body (default 10-Body, 60D) periodic Lennard-Jones gas in ``torch.float64``.

    Parameters
    ----------
    n_particles : int, default=10
        Number of interacting Argon atoms ``N >= 2``.
    mass : float, default=1.0
        Particle mass ``m > 0``.
    epsilon : float, default=1.0
        Lennard-Jones potential well depth ``epsilon > 0``.
    sigma : float, default=1.0
        Lennard-Jones length scale ``sigma > 0``.
    l_box : float, default=6.0
        Periodic cubic box side length ``L_box > 2 * r_c``.
    r_on : float, default=2.0
        Inner radius where the ``C^2`` quintic switching window begins.
    r_c : float, default=2.5
        Outer cutoff radius where potential, force, and Hessian vanish identically.
    r_sep : float, default=1.0
        Minimum admissible pairwise separation checked by ``is_admissible``.
    """

    def __init__(
        self,
        n_particles: int = 10,
        mass: float = 1.0,
        epsilon: float = 1.0,
        sigma: float = 1.0,
        l_box: float = 6.0,
        r_on: float = 2.0,
        r_c: float = 2.5,
        r_sep: float = 1.0,
    ) -> None:
        if not isinstance(n_particles, int) or n_particles < 2:
            raise ValueError(f"n_particles must be an integer >= 2, got {n_particles}.")

        mass_f = float(mass)
        eps_f = float(epsilon)
        sig_f = float(sigma)
        l_box_f = float(l_box)
        r_on_f = float(r_on)
        r_c_f = float(r_c)
        r_sep_f = float(r_sep)

        for label, val in (
            ("mass", mass_f),
            ("epsilon", eps_f),
            ("sigma", sig_f),
            ("l_box", l_box_f),
            ("r_on", r_on_f),
            ("r_c", r_c_f),
            ("r_sep", r_sep_f),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"'{label}' must be finite and > 0, got {val}.")

        if r_on_f >= r_c_f:
            raise ValueError(f"Switching window must satisfy r_on ({r_on_f}) < r_c ({r_c_f}).")
        if r_c_f >= 0.5 * l_box_f:
            raise ValueError(
                f"Minimum-image guardrail violated: r_c ({r_c_f}) must be strictly < "
                f"l_box / 2 ({0.5 * l_box_f})."
            )

        self._n_particles: int = n_particles
        self._mass: float = mass_f
        self._epsilon: float = eps_f
        self._sigma: float = sig_f
        self._l_box: float = l_box_f
        self._r_on: float = r_on_f
        self._r_c: float = r_c_f
        self._r_sep: float = r_sep_f

        super().__init__(
            name="lennard_jones",
            coord_names=_build_coord_names(n_particles),
            params={
                "n_particles": self._n_particles,
                "mass": self._mass,
                "epsilon": self._epsilon,
                "sigma": self._sigma,
                "l_box": self._l_box,
                "density": self._n_particles / (self._l_box**3),
                "r_on": self._r_on,
                "r_c": self._r_c,
                "r_sep": self._r_sep,
            },
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> LennardJones:
        """Instantiate ``LennardJones`` from a parsed YAML configuration mapping."""
        phys = cfg.get("physics", cfg)
        return cls(
            n_particles=int(phys.get("n_particles", 10)),
            mass=float(phys.get("mass", 1.0)),
            epsilon=float(phys.get("epsilon", 1.0)),
            sigma=float(phys.get("sigma", 1.0)),
            l_box=float(phys.get("l_box", 6.0)),
            r_on=float(phys.get("r_on", 2.0)),
            r_c=float(phys.get("r_c", 2.5)),
            r_sep=float(phys.get("r_sep", 1.0)),
        )

    @property
    def n_particles(self) -> int:
        return self._n_particles

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def epsilon(self) -> float:
        return self._epsilon

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def l_box(self) -> float:
        return self._l_box

    @property
    def r_on(self) -> float:
        return self._r_on

    @property
    def r_c(self) -> float:
        return self._r_c

    @property
    def r_sep(self) -> float:
        return self._r_sep

    @property
    def periodic_periods(self) -> tuple[float | None, ...]:
        """Periodic cubic box length ``L_box`` on all 3N positions; ``None`` on 3N momenta."""
        return (self._l_box,) * self._dof + (None,) * self._dof

    def _split_qp(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape ``(B, 6N)`` into positions ``(B, N, 3)`` and momenta ``(B, N, 3)``."""
        batch = z.shape[0]
        q = z[:, : self._dof].reshape(batch, self._n_particles, 3)
        p = z[:, self._dof :].reshape(batch, self._n_particles, 3)
        return q, p

    def _min_image(self, delta: torch.Tensor) -> torch.Tensor:
        """Apply periodic minimum-image wrapping into ``[-L_box/2, L_box/2]``."""
        return delta - self._l_box * torch.round(delta / self._l_box)

    def _pairwise_geometry(
        self, q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute minimum-image displacements ``d_ij = r_i - r_j``, safe distances ``r``, and active mask."""
        # d_ij: (B, N, N, 3)
        d_ij = self._min_image(q.unsqueeze(2) - q.unsqueeze(1))
        r2 = (d_ij * d_ij).sum(dim=-1)  # (B, N, N)

        eye = torch.eye(self._n_particles, dtype=torch.bool, device=q.device).unsqueeze(0)
        # Replace diagonal 0.0 with 1.0 before sqrt so autograd never sees 0/0 on i == j
        r2_safe = torch.where(eye, torch.ones_like(r2), r2)
        r_safe = torch.sqrt(r2_safe)
        active = (~eye) & (r_safe < self._r_c)
        return d_ij, r_safe, active

    def _eval_switch(
        self, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``C^2`` quintic switch ``(S, dS/dr, d2S/dr2)`` over ``[r_on, r_c]``."""
        width = self._r_c - self._r_on
        u = ((r - self._r_on) / width).clamp(0.0, 1.0)
        u2 = u * u
        u3 = u2 * u
        u4 = u3 * u
        u5 = u4 * u

        s_win = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5
        ds_du = -30.0 * u2 + 60.0 * u3 - 30.0 * u4
        d2s_du2 = -60.0 * u + 180.0 * u2 - 120.0 * u3

        in_win = (r > self._r_on) & (r < self._r_c)
        below = r <= self._r_on

        zeros = torch.zeros_like(r)
        s = torch.where(below, torch.ones_like(r), torch.where(in_win, s_win, zeros))
        ds_dr = torch.where(in_win, ds_du / width, zeros)
        d2s_dr2 = torch.where(in_win, d2s_du2 / (width * width), zeros)
        return s, ds_dr, d2s_dr2

    def _eval_pair_potential_and_derivs(
        self, r: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``(V_eff, V_eff', V_eff'')`` for all active pairs ``r < r_c``."""
        sr = self._sigma / r
        sr2 = sr * sr
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6

        v_lj = 4.0 * self._epsilon * (sr12 - sr6)
        dv_lj = (24.0 * self._epsilon / r) * (-2.0 * sr12 + sr6)
        d2v_lj = (24.0 * self._epsilon / (r * r)) * (26.0 * sr12 - 7.0 * sr6)

        s, ds, d2s = self._eval_switch(r)
        v_eff = v_lj * s
        dv_eff = dv_lj * s + v_lj * ds
        d2v_eff = d2v_lj * s + 2.0 * dv_lj * ds + v_lj * d2s

        zeros = torch.zeros_like(r)
        return (
            torch.where(active, v_eff, zeros),
            torch.where(active, dv_eff, zeros),
            torch.where(active, d2v_eff, zeros),
        )

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate total energy ``H_true(z) = T(p) + V_cut(q)`` of shape ``(B,)``."""
        self._validate_state(z)
        q, p = self._split_qp(z)
        kinetic = 0.5 * (p * p).sum(dim=(1, 2)) / self._mass

        _, r_safe, active = self._pairwise_geometry(q)
        v_eff, _, _ = self._eval_pair_potential_and_derivs(r_safe, active)
        # Factor 0.5 accounts for counting each unique pair (i, j) twice
        potential = 0.5 * v_eff.sum(dim=(1, 2))
        return kinetic + potential

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate Hamilton's equations ``(dr/dt, dp/dt)`` purely out-of-place."""
        self._validate_state(z)
        batch = z.shape[0]
        q, p = self._split_qp(z)

        dq_dt = p / self._mass
        d_ij, r_safe, active = self._pairwise_geometry(q)
        _, dv_eff, _ = self._eval_pair_potential_and_derivs(r_safe, active)

        # F_ij = -(V'(r) / r) * d_ij
        coeff = torch.where(active, -dv_eff / r_safe, torch.zeros_like(r_safe))
        dp_dt = (coeff.unsqueeze(-1) * d_ij).sum(dim=2)  # (B, N, 3)

        return torch.cat((dq_dt.reshape(batch, self._dof), dp_dt.reshape(batch, self._dof)), dim=1)

    def jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact analytical ``(B, 6N, 6N)`` vector-field Jacobian ``df(z)/dz``.

        Block structure: ``[[0, (1/m) I], [K, 0]]`` where off-diagonal ``3 x 3``
        blocks are ``K_ij = dF_i/dr_j = a(r) I_3 + b(r) d_ij d_ij^T`` and diagonal
        blocks satisfy ``K_ii = -sum_{j != i} K_ij``.
        """
        self._validate_state(z)
        batch = z.shape[0]
        n = self._n_particles
        dof = self._dof
        device = z.device

        q, _ = self._split_qp(z)
        d_ij, r_safe, active = self._pairwise_geometry(q)
        _, dv_eff, d2v_eff = self._eval_pair_potential_and_derivs(r_safe, active)

        zeros = torch.zeros_like(r_safe)
        a_ij = torch.where(active, dv_eff / r_safe, zeros)
        b_ij = torch.where(active, (d2v_eff - a_ij) / (r_safe * r_safe), zeros)

        eye3 = torch.eye(3, dtype=torch.float64, device=device).view(1, 1, 1, 3, 3)
        outer = d_ij.unsqueeze(-1) * d_ij.unsqueeze(-2)  # (B, N, N, 3, 3)
        k_off = a_ij.view(batch, n, n, 1, 1) * eye3 + b_ij.view(batch, n, n, 1, 1) * outer

        # Diagonal 3x3 blocks: K_ii = -sum_{j != i} K_ij
        k_diag = -k_off.sum(dim=2)  # (B, N, 3, 3)
        eye_n = torch.eye(n, dtype=torch.bool, device=device).view(1, n, n, 1, 1)
        k_blocks = torch.where(eye_n, k_diag.unsqueeze(2).expand_as(k_off), k_off)

        # Reshape (B, N, N, 3, 3) -> (B, 3N, 3N)
        k_mat = k_blocks.permute(0, 1, 3, 2, 4).reshape(batch, dof, dof)

        zero_block = torch.zeros((batch, dof, dof), dtype=torch.float64, device=device)
        inv_m_eye = (
            torch.eye(dof, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, dof, dof)
            / self._mass
        )

        top = torch.cat((zero_block, inv_m_eye), dim=2)
        bottom = torch.cat((k_mat, zero_block), dim=2)
        return torch.cat((top, bottom), dim=1)

    def is_admissible(self, z: torch.Tensor) -> torch.Tensor:
        """Check finiteness and minimum periodic pair separation ``r_ij >= r_sep``."""
        self._validate_state(z)
        finite = torch.isfinite(z).all(dim=1)
        q, _ = self._split_qp(z)
        d_ij = self._min_image(q.unsqueeze(2) - q.unsqueeze(1))
        r2 = (d_ij * d_ij).sum(dim=-1)
        eye = torch.eye(self._n_particles, dtype=torch.bool, device=z.device).unsqueeze(0)
        r2_off = torch.where(eye, torch.full_like(r2, float("inf")), r2)
        well_separated = (r2_off >= (self._r_sep**2)).all(dim=(1, 2))
        return finite & well_separated

    def state_diff(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute minimum-image displacement on positions and Euclidean difference on momenta."""
        self._validate_state(z1)
        self._validate_state(z2)
        if z1.shape != z2.shape:
            raise ValueError(
                f"Shape mismatch in state_diff: {tuple(z1.shape)} vs {tuple(z2.shape)}."
            )
        dq = self._min_image(z1[:, : self._dof] - z2[:, : self._dof])
        dp = z1[:, self._dof :] - z2[:, self._dof :]
        return torch.cat((dq, dp), dim=1)

    def secondary_invariants(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute Total Linear Momentum ``P = sum_{i=1}^N p_i`` of shape ``(B, 3)``."""
        self._validate_state(z)
        _, p = self._split_qp(z)
        return {"linear_momentum": p.sum(dim=1)}