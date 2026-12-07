r"""Shared, mode- and system-agnostic loss functions for Phases 1–4 in strict float64.

Enforces 100% loss parity between ``HamiltonianWrapper`` (Symplectic) and
``UnconstrainedWrapper`` (Non-Symplectic):
- ``derivative_loss`` (Phases 1–2): Scale-normalized derivative MSE plus
  optional L1 and Shannon entropy regularization.
- ``rollout_loss`` (Phases 3–4): Multi-step ``ImplicitMidpointIntegrator``
  rollout MSE with topology-aware residuals (via ``state_diff_fn`` for box-periodic
  or custom manifolds, or $C^\infty$-smooth chordal wrapping via ``periodic_mask``),
  plus optional L1 and Shannon entropy regularization (disabled in Phase 4).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from noethers_mandate.integrators.implicit_midpoint import ImplicitMidpointIntegrator
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper

DynamicalModel = HamiltonianWrapper | UnconstrainedWrapper
StateDiffFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LossOutput:
    """Structured loss breakdown returned by both derivative and rollout losses."""

    total: torch.Tensor
    data_loss: torch.Tensor
    l1_reg: torch.Tensor
    entropy_reg: torch.Tensor


def _validate_positive_scale(scale: torch.Tensor, dim: int, name: str) -> None:
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float64:
        raise TypeError(f"{name} must be torch.float64, got {getattr(scale, 'dtype', type(scale))}.")
    if scale.shape != (dim,) or not bool(torch.isfinite(scale).all()) or bool((scale <= 0.0).any()):
        raise ValueError(f"{name} must be strictly positive and finite with shape ({dim},).")


def topology_aware_residual(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    periodic_mask: torch.Tensor | None = None,
    state_diff_fn: StateDiffFn | None = None,
) -> torch.Tensor:
    r"""Compute manifold-aware coordinate residuals ``z_pred - z_target``.

    Precedence:
    1. If ``state_diff_fn`` is provided (e.g., ``sys_obj.state_diff``), flattens
       arbitrary leading batch/horizon dims to ``(-1, D)``, delegates to
       ``state_diff_fn``, and reshapes back to ``z_pred.shape``. This handles
       periodic cubic boxes (Lennard-Jones), circular angles, and Euclidean
       spaces uniformly without hardcoding topology in the loss module.
    2. Otherwise, falls back to ``periodic_mask``: Euclidean subtraction where
       ``False``, and smooth chordal residual ``2 * sin((z_pred - z_target) / 2)``
       where ``True``.
    """
    if z_pred.shape != z_target.shape:
        raise ValueError(
            f"Shape mismatch: z_pred {tuple(z_pred.shape)} vs z_target {tuple(z_target.shape)}."
        )

    if state_diff_fn is not None:
        orig_shape = z_pred.shape
        dim = orig_shape[-1]
        diff_2d = state_diff_fn(z_pred.reshape(-1, dim), z_target.reshape(-1, dim))
        return diff_2d.reshape(orig_shape)

    diff = z_pred - z_target
    if periodic_mask is None:
        return diff

    dim = z_pred.shape[-1]
    if periodic_mask.dtype != torch.bool or periodic_mask.shape != (dim,):
        raise ValueError(
            f"periodic_mask must be a 1D bool tensor of shape ({dim},), "
            f"got dtype={periodic_mask.dtype}, shape={tuple(periodic_mask.shape)}."
        )
    if not bool(periodic_mask.any()):
        return diff

    periodic_diff = 2.0 * torch.sin(0.5 * diff)
    return torch.where(periodic_mask, periodic_diff, diff)


def derivative_loss(
    model: DynamicalModel,
    z: torch.Tensor,
    dz_true: torch.Tensor,
    s_deriv: torch.Tensor,
    l1_weight: float = 0.0,
    entropy_weight: float = 0.0,
) -> LossOutput:
    """Compute Phase 1–2 scale-normalized derivative MSE + optional L1/entropy penalty."""
    if z.dtype != torch.float64 or dz_true.dtype != torch.float64:
        raise TypeError("z and dz_true must be torch.float64.")
    if z.ndim != 2 or dz_true.shape != z.shape:
        raise ValueError(
            f"Expected z and dz_true of matching shape (B, D), got {tuple(z.shape)} and {tuple(dz_true.shape)}."
        )
    if l1_weight < 0.0 or entropy_weight < 0.0:
        raise ValueError("Regularization weights must be non-negative.")

    _validate_positive_scale(s_deriv, z.shape[1], "s_deriv")

    use_reg = (l1_weight > 0.0) or (entropy_weight > 0.0)
    if use_reg:
        dz_pred, l1_reg, entropy_reg = model.forward_with_reg(z)
    else:
        dz_pred = model(z)
        l1_reg = torch.zeros((), dtype=torch.float64, device=z.device)
        entropy_reg = torch.zeros((), dtype=torch.float64, device=z.device)

    scaled_err = (dz_pred - dz_true) / s_deriv
    data_loss = (scaled_err * scaled_err).mean()
    total = data_loss + float(l1_weight) * l1_reg + float(entropy_weight) * entropy_reg

    return LossOutput(
        total=total,
        data_loss=data_loss,
        l1_reg=l1_reg,
        entropy_reg=entropy_reg,
    )


def rollout_loss(
    model: DynamicalModel,
    integrator: ImplicitMidpointIntegrator,
    z_traj: torch.Tensor,
    dt: float,
    s_state: torch.Tensor,
    periodic_mask: torch.Tensor | None = None,
    state_diff_fn: StateDiffFn | None = None,
    l1_weight: float = 0.0,
    entropy_weight: float = 0.0,
) -> LossOutput:
    """Compute Phase 3–4 Implicit Midpoint rollout MSE + optional L1/entropy penalty."""
    if z_traj.dtype != torch.float64:
        raise TypeError(f"z_traj must be torch.float64, got {z_traj.dtype}.")
    if z_traj.ndim != 3 or z_traj.shape[1] < 2:
        raise ValueError(
            f"z_traj must have shape (B, H + 1, D) with H >= 1, got {tuple(z_traj.shape)}."
        )
    if dt <= 0.0:
        raise ValueError(f"dt must be strictly positive, got {dt}.")
    if l1_weight < 0.0 or entropy_weight < 0.0:
        raise ValueError("Regularization weights must be non-negative.")

    batch_size, seq_len, dim = z_traj.shape
    horizon = seq_len - 1
    _validate_positive_scale(s_state, dim, "s_state")

    z_curr = z_traj[:, 0, :]
    preds: list[torch.Tensor] = []
    for _ in range(horizon):
        z_curr, _ = integrator.step(z_curr, dt=dt, f=model, s_state=s_state)
        preds.append(z_curr)

    z_pred = torch.stack(preds, dim=1)       # (B, H, D)
    z_target = z_traj[:, 1:, :]              # (B, H, D)

    residual = topology_aware_residual(
        z_pred,
        z_target,
        periodic_mask=periodic_mask,
        state_diff_fn=state_diff_fn,
    )
    scaled_err = residual / s_state
    data_loss = (scaled_err * scaled_err).mean()

    use_reg = (l1_weight > 0.0) or (entropy_weight > 0.0)
    if use_reg:
        # Evaluate regularization once on the rollout input states (decoupled from Newton steps)
        z_reg = z_traj[:, :-1, :].reshape(batch_size * horizon, dim)
        _, l1_reg, entropy_reg = model.forward_with_reg(z_reg)
    else:
        l1_reg = torch.zeros((), dtype=torch.float64, device=z_traj.device)
        entropy_reg = torch.zeros((), dtype=torch.float64, device=z_traj.device)

    total = data_loss + float(l1_weight) * l1_reg + float(entropy_weight) * entropy_reg

    return LossOutput(
        total=total,
        data_loss=data_loss,
        l1_reg=l1_reg,
        entropy_reg=entropy_reg,
    )