"""SoT-compliant 4-Phase Training Orchestrator in strict torch.float64.

Implements Sections 6, 8, and 11 of ``SoT.md``:
- Phase 1 (Gradient Anchor): Constant-LR AdamW on derivative-scale normalized
  MSE + L1/Entropy (max 50 epochs, patience 10).
- Phase 2 (Progressive Basis Resolution & Compute Parity): Max 75 epochs total;
  KANs step resolution up (max 20 epochs/step, auto-step after >7 val stalls,
  halt at param ceiling or <1% val improvement with pre-jump rollback); MLPs run
  matched budget with val patience 15. Clean optimizer reset at every boundary.
- Phase 3 (Rollout Regime): Fixed 70-epoch schedule (Stage 1: epochs 1–30 at
  t+5; Stage 2: epochs 31–70 at t+15; validation strictly locked to t+15) with
  CosineAnnealingWarmRestarts (T_0=10, T_mult=2) and trough-only checkpointing
  at epochs 10, 30 (pre-restart), and 70.
- Phase 4 (Iterative Pruning & Recovery): Max 5 rounds x 15 unpenalized epochs
  (L1=0, Entropy=0) on t+15 rollout; halts if val energy error OR val rollout
  MSE degrades by >10% relative to ``phase3_best.pt``.
- Divergence Guard: Skips individual diverged/NaN batches; aborts run and logs
  ``"diverged_training"`` to ``status.json`` if >10% of batches in an epoch fail.
- Live Supervisor Telemetry: Optional ``verbose=True`` terminal output printing
  one scannable line per epoch with ``div=count/total (pct%)`` and explicit
  phase, expansion, pruning, and RED-abort banners.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from noethers_mandate.integrators.implicit_midpoint import ImplicitMidpointIntegrator
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper
from noethers_mandate.training.checkpoints import RunCheckpointManager
from noethers_mandate.training.losses import (
    StateDiffFn,
    derivative_loss,
    rollout_loss,
    topology_aware_residual,
)
from noethers_mandate.models.base import BaseNeuralEngine

DynamicalModel = HamiltonianWrapper | UnconstrainedWrapper
EnergyFn = Callable[[torch.Tensor], torch.Tensor]


# ----------------------------------------------------------------------
# Phase & Trainer Configurations (Defaults Locked to SoT Section 6)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Phase1Config:
    max_epochs: int = 50
    patience: int = 10
    lr: float = 1e-3
    l1_weight: float = 1e-4
    entropy_weight: float = 1e-4


@dataclass(frozen=True)
class Phase2Config:
    max_epochs: int = 75
    max_epochs_per_res: int = 20
    stall_patience: int = 7
    mlp_patience: int = 15
    min_jump_improvement: float = 0.01  # 1% minimum val improvement after jump
    resolution_schedule: tuple[int, ...] = ()
    param_ceiling: int = 10_000_000
    lr: float = 1e-3
    l1_weight: float = 1e-4
    entropy_weight: float = 1e-4


@dataclass(frozen=True)
class Phase3Config:
    total_epochs: int = 70
    stage1_end_epoch: int = 30
    stage1_horizon: int = 5
    stage2_horizon: int = 15
    val_horizon: int = 15
    lr: float = 5e-4
    t_0: int = 10
    t_mult: int = 2
    trough_epochs: tuple[int, ...] = (10, 30, 70)
    l1_weight: float = 1e-4
    entropy_weight: float = 1e-4


@dataclass(frozen=True)
class Phase4Config:
    max_rounds: int = 5
    epochs_per_round: int = 15
    prune_fraction: float = 0.15
    max_degradation_ratio: float = 1.10  # >10% degradation halts pruning
    ratio_floor: float = 1e-12
    lr: float = 1e-4


@dataclass(frozen=True)
class TrainerConfig:
    dt: float
    grad_clip_norm: float = 1.0
    max_diverged_batch_frac: float = 0.10
    phase1: Phase1Config = field(default_factory=Phase1Config)
    phase2: Phase2Config = field(default_factory=Phase2Config)
    phase3: Phase3Config = field(default_factory=Phase3Config)
    phase4: Phase4Config = field(default_factory=Phase4Config)


# ----------------------------------------------------------------------
# Synchronized Timing & Validation Helpers
# ----------------------------------------------------------------------
def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_vram_gb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
    return None


def _format_div(diverged: int, total: int) -> str:
    pct = (100.0 * diverged / float(total)) if total > 0 else 0.0
    return f"{diverged}/{total} ({pct:.1f}%)"


def _compute_normalized_energy_error(
    z_pred: torch.Tensor,
    z0: torch.Tensor,
    energy_fn: EnergyFn,
    energy_scale: float | None = None,
) -> float:
    """Compute mean normalized physical energy drift ``|H(z_pred) - H(z0)| / E_scale``."""
    with torch.no_grad():
        h0 = energy_fn(z0)  # (B,)
        h_pred = energy_fn(z_pred.reshape(-1, z_pred.shape[-1])).reshape(
            z_pred.shape[0], z_pred.shape[1]
        )  # (B, H)
        drift = (h_pred - h0.unsqueeze(1)).abs()
        if energy_scale is not None and energy_scale > 0.0:
            scale = float(energy_scale)
        else:
            scale = max(float(h0.abs().mean().item()), 1e-12)
        return float((drift / scale).mean().item())


# ----------------------------------------------------------------------
# 4-Phase Orchestrator
# ----------------------------------------------------------------------
class FourPhaseTrainer:
    """Executes the SoT 4-phase training protocol for any (architecture, mode) pair.

    Parameters
    ----------
    model : HamiltonianWrapper | UnconstrainedWrapper
        Instantiated ``float64`` dynamical model.
    integrator : ImplicitMidpointIntegrator
        Implicit Midpoint solver for Phases 3 and 4.
    ckpt_manager : RunCheckpointManager
        Handles ``status.json``, ``train_log.csv``, and atomic ``.pt`` checkpoints.
    config : TrainerConfig
        Hyperparameters and schedules for Phases 1–4.
    s_deriv : torch.Tensor
        Frozen per-coordinate derivative scale ``(D,)`` in ``torch.float64``.
    s_state : torch.Tensor
        Frozen per-coordinate state scale ``(D,)`` in ``torch.float64``.
    energy_fn : EnergyFn | None, default=None
        Analytical Hamiltonian ``H_true(z)`` for Phase 3/4 validation energy audits.
    energy_scale : float | None, default=None
        Optional fixed energy normalization scale (e.g., excess kinetic energy for Störmer).
    periodic_mask : torch.Tensor | None, default=None
        Optional 1D ``bool`` mask ``(D,)`` flagging periodic angular coordinates.
    device : torch.device | str, default="cpu"
        Target execution device.
    verbose : bool, default=True
        If ``True``, prints one scannable telemetry line per epoch plus phase,
        expansion, pruning, and RED-abort banners to stdout.
    """

    def __init__(
        self,
        model: DynamicalModel,
        integrator: ImplicitMidpointIntegrator,
        ckpt_manager: RunCheckpointManager,
        config: TrainerConfig,
        s_deriv: torch.Tensor,
        s_state: torch.Tensor,
        energy_fn: EnergyFn | None = None,
        energy_scale: float | None = None,
        periodic_mask: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
        verbose: bool = True,
        rebuild_model_fn: Callable[[int], DynamicalModel | BaseNeuralEngine] | None = None,
        state_diff_fn: StateDiffFn | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(device=self.device, dtype=torch.float64)
        self.integrator = integrator
        self.ckpt = ckpt_manager
        self.cfg = config
        self.s_deriv = s_deriv.to(device=self.device, dtype=torch.float64)
        self.s_state = s_state.to(device=self.device, dtype=torch.float64)
        self.energy_fn = energy_fn
        self.energy_scale = energy_scale
        self.periodic_mask = (
            periodic_mask.to(device=self.device, dtype=torch.bool)
            if periodic_mask is not None
            else None
        )
        self.verbose = bool(verbose)
        self.rebuild_model_fn = rebuild_model_fn
        self.state_diff_fn = state_diff_fn

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _make_optimizer(self, lr: float) -> torch.optim.AdamW:
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.0)

    def _check_divergence_abort(
        self,
        diverged_batches: int,
        total_batches: int,
        phase: int,
        epoch: int,
        restore_ckpt: str | None,
    ) -> bool:
        """Abort run if >10% of batches in an epoch diverged (SoT Section 8.4)."""
        if total_batches == 0:
            return False
        if (diverged_batches / float(total_batches)) > self.cfg.max_diverged_batch_frac:
            div_str = _format_div(diverged_batches, total_batches)
            cause = (
                f"Aborted: {div_str} batches diverged "
                f"(>{self.cfg.max_diverged_batch_frac * 100:.1f}%)."
            )
            self._log(f"[RED ABORT] [P{phase} E{epoch:02d}] {cause}")
            if restore_ckpt is not None and (self.ckpt.ckpt_dir / restore_ckpt).exists():
                self.ckpt.load_best_checkpoint(restore_ckpt, self.model, map_location=self.device,rebuild_model_fn=self.rebuild_model_fn,)
            self.ckpt.update_status(
                status="diverged_training",
                phase=phase,
                epoch=epoch,
                termination_cause=cause,
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Derivative Epoch & Validation (Phases 1 & 2)
    # ------------------------------------------------------------------
    def _run_derivative_epoch(
        self,
        loader: DataLoader[Any],
        optimizer: torch.optim.Optimizer,
        l1_weight: float,
        entropy_weight: float,
    ) -> dict[str, float | int]:
        self.model.train()
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        total_ent = 0.0
        fwd_ms_sum = 0.0
        bwd_ms_sum = 0.0
        valid_batches = 0
        diverged_batches = 0

        for z, dz_true in loader:
            z = z.to(device=self.device, dtype=torch.float64)
            dz_true = dz_true.to(device=self.device, dtype=torch.float64)
            optimizer.zero_grad(set_to_none=True)

            _sync_device(self.device)
            t0 = time.perf_counter()
            out = derivative_loss(
                self.model,
                z,
                dz_true,
                self.s_deriv,
                l1_weight=l1_weight,
                entropy_weight=entropy_weight,
            )
            _sync_device(self.device)
            t1 = time.perf_counter()

            if not torch.isfinite(out.total):
                diverged_batches += 1
                continue

            out.total.backward()
            _sync_device(self.device)
            t2 = time.perf_counter()

            grads_finite = all(
                torch.isfinite(p.grad).all()
                for p in self.model.parameters()
                if p.grad is not None
            )
            if not grads_finite:
                optimizer.zero_grad(set_to_none=True)
                diverged_batches += 1
                continue

            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
            optimizer.step()

            total_loss += float(out.total.item())
            total_mse += float(out.data_loss.item())
            total_l1 += float(out.l1_reg.item())
            total_ent += float(out.entropy_reg.item())
            fwd_ms_sum += (t1 - t0) * 1000.0
            bwd_ms_sum += (t2 - t1) * 1000.0
            valid_batches += 1

        denom = float(max(valid_batches, 1))
        return {
            "loss_total": total_loss / denom if valid_batches > 0 else float("nan"),
            "loss_mse_pure": total_mse / denom if valid_batches > 0 else float("nan"),
            "loss_l1": total_l1 / denom if valid_batches > 0 else float("nan"),
            "loss_entropy": total_ent / denom if valid_batches > 0 else float("nan"),
            "fwd_ms_per_step": fwd_ms_sum / denom,
            "bwd_ms_per_step": bwd_ms_sum / denom,
            "diverged_batches": diverged_batches,
            "total_batches": valid_batches + diverged_batches,
        }

    def _eval_derivative(self, val_loader: DataLoader[Any]) -> float:
        self.model.eval()
        mse_sum = 0.0
        n_batches = 0
        for z, dz_true in val_loader:
            z = z.to(device=self.device, dtype=torch.float64)
            dz_true = dz_true.to(device=self.device, dtype=torch.float64)
            out = derivative_loss(self.model, z, dz_true, self.s_deriv)
            mse_sum += float(out.data_loss.detach().item())
            n_batches += 1
        return mse_sum / float(max(n_batches, 1))

    # ------------------------------------------------------------------
    # Rollout Epoch & Validation (Phases 3 & 4)
    # ------------------------------------------------------------------
    def _run_rollout_epoch(
        self,
        loader: DataLoader[Any],
        optimizer: torch.optim.Optimizer,
        horizon: int,
        l1_weight: float,
        entropy_weight: float,
    ) -> dict[str, float | int]:
        self.model.train()
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        total_ent = 0.0
        fwd_ms_sum = 0.0
        bwd_ms_sum = 0.0
        grad_norm_max = 0.0
        valid_batches = 0
        diverged_batches = 0

        for (z_traj,) in loader:
            z_traj = z_traj[:, : horizon + 1, :].to(device=self.device, dtype=torch.float64)
            optimizer.zero_grad(set_to_none=True)

            try:
                _sync_device(self.device)
                t0 = time.perf_counter()
                out = rollout_loss(
                    model=self.model,
                    integrator=self.integrator,
                    z_traj=z_traj,
                    dt=self.cfg.dt,
                    s_state=self.s_state,
                    periodic_mask=self.periodic_mask,
                    state_diff_fn=self.state_diff_fn,
                    l1_weight=l1_weight,
                    entropy_weight=entropy_weight,
                )
                _sync_device(self.device)
                t1 = time.perf_counter()

                if not torch.isfinite(out.total):
                    diverged_batches += 1
                    continue

                out.total.backward()
                _sync_device(self.device)
                t2 = time.perf_counter()
            except RuntimeError:
                optimizer.zero_grad(set_to_none=True)
                diverged_batches += 1
                continue

            grads_finite = all(
                torch.isfinite(p.grad).all()
                for p in self.model.parameters()
                if p.grad is not None
            )
            if not grads_finite:
                optimizer.zero_grad(set_to_none=True)
                diverged_batches += 1
                continue

            gnorm = float(
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm).item()
            )
            grad_norm_max = max(grad_norm_max, gnorm)
            optimizer.step()

            total_loss += float(out.total.item())
            total_mse += float(out.data_loss.item())
            total_l1 += float(out.l1_reg.item())
            total_ent += float(out.entropy_reg.item())
            fwd_ms_sum += (t1 - t0) * 1000.0
            bwd_ms_sum += (t2 - t1) * 1000.0
            valid_batches += 1

        denom = float(max(valid_batches, 1))
        return {
            "loss_total": total_loss / denom if valid_batches > 0 else float("nan"),
            "loss_mse_pure": total_mse / denom if valid_batches > 0 else float("nan"),
            "loss_l1": total_l1 / denom if valid_batches > 0 else float("nan"),
            "loss_entropy": total_ent / denom if valid_batches > 0 else float("nan"),
            "fwd_ms_per_step": fwd_ms_sum / denom,
            "bwd_ms_per_step": bwd_ms_sum / denom,
            "grad_norm_max": grad_norm_max,
            "diverged_batches": diverged_batches,
            "total_batches": valid_batches + diverged_batches,
        }

    def _eval_rollout(
        self,
        val_loader: DataLoader[Any],
        val_horizon: int,
    ) -> dict[str, float | int]:
        self.model.eval()
        mse_sum = 0.0
        energy_err_sum = 0.0
        iters_sum = 0.0
        iters_max = 0
        max_res = 0.0
        stiff_fallbacks = 0
        n_batches = 0
        n_steps = 0

        for (z_traj,) in val_loader:
            z_traj = z_traj[:, : val_horizon + 1, :].to(device=self.device, dtype=torch.float64)
            z_curr = z_traj[:, 0, :]
            preds: list[torch.Tensor] = []

            with torch.no_grad():
                for _ in range(val_horizon):
                    z_curr, stats = self.integrator.step(
                        z_curr, dt=self.cfg.dt, f=self.model, s_state=self.s_state
                    )
                    z_curr = z_curr.detach()
                    preds.append(z_curr)
                    if isinstance(stats, dict):
                        raw_iters = stats.get("iters", stats.get("iterations", 0))
                        raw_res = stats.get("max_res", stats.get("max_residual", 0.0))
                        raw_newton = stats.get("newton_used", stats.get("used_newton_fallback", False))
                    else:
                        raw_iters = getattr(stats, "iters", getattr(stats, "iterations", 0))
                        raw_res = getattr(stats, "max_res", getattr(stats, "max_residual", 0.0))
                        raw_newton = getattr(stats, "newton_used", getattr(stats, "used_newton_fallback", False))

                    step_iters_mean = (
                        float(raw_iters.float().mean().item())
                        if isinstance(raw_iters, torch.Tensor)
                        else float(raw_iters)
                    )
                    step_iters_max = (
                        int(raw_iters.max().item())
                        if isinstance(raw_iters, torch.Tensor)
                        else int(raw_iters)
                    )
                    step_res = (
                        float(raw_res.max().item())
                        if isinstance(raw_res, torch.Tensor)
                        else float(raw_res)
                    )
                    step_newton = (
                        bool(raw_newton.any().item())
                        if isinstance(raw_newton, torch.Tensor)
                        else bool(raw_newton)
                    )

                    iters_sum += step_iters_mean
                    iters_max = max(iters_max, step_iters_max)
                    max_res = max(max_res, step_res)
                    if step_newton:
                        stiff_fallbacks += 1
                    n_steps += 1

            z_pred = torch.stack(preds, dim=1)
            res = topology_aware_residual(
                z_pred,
                z_traj[:, 1:, :],
                periodic_mask=self.periodic_mask,
                state_diff_fn=self.state_diff_fn,
            )
            scaled = res / self.s_state
            mse_sum += float((scaled * scaled).mean().item())

            if self.energy_fn is not None:
                energy_err_sum += _compute_normalized_energy_error(
                    z_pred, z_traj[:, 0, :], self.energy_fn, self.energy_scale
                )
            n_batches += 1

        denom_b = float(max(n_batches, 1))
        denom_s = float(max(n_steps, 1))
        return {
            "val_mse_pure": mse_sum / denom_b,
            "val_energy_err": (energy_err_sum / denom_b) if self.energy_fn is not None else 0.0,
            "solver_iters_mean": iters_sum / denom_s,
            "solver_iters_max": iters_max,
            "solver_max_res": max_res,
            "stiff_fallbacks": stiff_fallbacks,
        }

    # ------------------------------------------------------------------
    # Full 4-Phase Pipeline
    # ------------------------------------------------------------------
    def fit(
        self,
        deriv_train_loader: DataLoader[Any],
        deriv_val_loader: DataLoader[Any],
        rollout_train_loader: DataLoader[Any],
        rollout_val_loader: DataLoader[Any],
        z_val_prune: torch.Tensor,
        start_phase: int = 1,
    ) -> dict[str, Any]:
        """Execute Phases 1 -> 2 -> 3 -> 4 sequentially with full SoT telemetry."""
        if start_phase not in (1, 3):
            raise ValueError(f"start_phase must be 1 or 3, got {start_phase}.")

        summary: dict[str, Any] = {"status": "completed", "phase4_surviving_rounds": 0}
        run_tag = f"{self.ckpt.system}/{self.ckpt.arch}_{self.ckpt.mode}/seed_{self.ckpt.seed}"

        if start_phase == 1:
            self.ckpt.update_status("running", phase=1, epoch=0)
            self._log(f"=== Starting Run: {run_tag} (device={self.device}) ===")

            # -------------------- PHASE 1: Gradient Anchor --------------------
            p1 = self.cfg.phase1
            self._log(f"=== Phase 1: Gradient Anchor (max_epochs={p1.max_epochs}, lr={p1.lr:.1e}) ===")
            opt = self._make_optimizer(p1.lr)
            best_val = math.inf
            stall = 0

            for epoch in range(1, p1.max_epochs + 1):
                t_ep = time.perf_counter()
                tr = self._run_derivative_epoch(
                    deriv_train_loader, opt, p1.l1_weight, p1.entropy_weight
                )
                if self._check_divergence_abort(
                    int(tr["diverged_batches"]), int(tr["total_batches"]), 1, epoch, "phase1_best.pt"
                ):
                    return {"status": "diverged_training", "phase": 1, "epoch": epoch}

                val_mse = self._eval_derivative(deriv_val_loader)
                is_best = val_mse < best_val
                if is_best:
                    best_val = val_mse
                    stall = 0
                    self.ckpt.save_best_checkpoint(
                        "phase1_best.pt", self.model, phase=1, epoch=epoch, metrics={"val_mse": val_mse}
                    )
                else:
                    stall += 1

                wall_s = time.perf_counter() - t_ep
                self.ckpt.save_resume_checkpoint(self.model, opt, None, phase=1, epoch=epoch)
                self.ckpt.append_train_log(
                    {
                        "phase": 1,
                        "epoch": epoch,
                        "lr": p1.lr,
                        "is_best_ckpt": int(is_best),
                        "loss_total": tr["loss_total"],
                        "loss_mse_pure": tr["loss_mse_pure"],
                        "loss_l1": tr["loss_l1"],
                        "loss_entropy": tr["loss_entropy"],
                        "val_mse_pure": val_mse,
                        "val_energy_err": "NA",
                        "fwd_ms_per_step": tr["fwd_ms_per_step"],
                        "bwd_ms_per_step": tr["bwd_ms_per_step"],
                        "epoch_wall_s": wall_s,
                        "diverged_batches": tr["diverged_batches"],
                        "peak_vram_gb": _peak_vram_gb(self.device),
                    }
                )
                self.ckpt.update_status("running", phase=1, epoch=epoch)

                div_str = _format_div(int(tr["diverged_batches"]), int(tr["total_batches"]))
                best_tag = " *BEST*" if is_best else ""
                self._log(
                    f"[P1 E{epoch:02d}] lr={p1.lr:.1e} | tr_mse={tr['loss_mse_pure']:.3e} | "
                    f"val_mse={val_mse:.3e} | div={div_str} | "
                    f"fwd={tr['fwd_ms_per_step']:.1f}ms bwd={tr['bwd_ms_per_step']:.1f}ms | "
                    f"{wall_s:.2f}s{best_tag}"
                )
                if stall >= p1.patience:
                    self._log(f"[P1 STOP] Early stopping triggered after {stall} stalled epochs.")
                    break

            self.ckpt.load_best_checkpoint("phase1_best.pt", self.model, map_location=self.device)
            summary["phase1_best_val_mse"] = best_val

            # -------------------- PHASE 2: Basis Resolution & Parity --------------------
            p2 = self.cfg.phase2
            engine = self.model.engine
            self._log(
                f"=== Phase 2: Basis Resolution & Parity (max_epochs={p2.max_epochs}, "
                f"can_expand={engine.can_expand}, schedule={list(p2.resolution_schedule)}) ==="
            )
            opt = self._make_optimizer(p2.lr)
            best_p2_val = best_val
            self.ckpt.save_best_checkpoint(
                "phase2_best.pt", self.model, phase=2, epoch=0, metrics={"val_mse": best_p2_val}
            )

            res_queue: list[int] = []
            if engine.can_expand and p2.resolution_schedule:
                cur_res = engine.basis_resolution or 0
                res_queue = [r for r in p2.resolution_schedule if r > cur_res]

            epochs_at_res = 0
            val_stall = 0
            pre_jump_val: float | None = None
            best_at_curr_res = best_p2_val
            jumped_once = False

            for epoch in range(1, p2.max_epochs + 1):
                t_ep = time.perf_counter()
                tr = self._run_derivative_epoch(
                    deriv_train_loader, opt, p2.l1_weight, p2.entropy_weight
                )
                if self._check_divergence_abort(
                    int(tr["diverged_batches"]), int(tr["total_batches"]), 2, epoch, "phase2_best.pt"
                ):
                    return {"status": "diverged_training", "phase": 2, "epoch": epoch}

                val_mse = self._eval_derivative(deriv_val_loader)
                epochs_at_res += 1

                is_best = val_mse < best_p2_val
                if is_best:
                    best_p2_val = val_mse
                    self.ckpt.save_best_checkpoint(
                        "phase2_best.pt", self.model, phase=2, epoch=epoch, metrics={"val_mse": val_mse}
                    )

                if val_mse < best_at_curr_res:
                    best_at_curr_res = val_mse
                    val_stall = 0
                else:
                    val_stall += 1

                wall_s = time.perf_counter() - t_ep
                active_params = engine.count_active_params()
                self.ckpt.save_resume_checkpoint(
                    self.model,
                    opt,
                    None,
                    phase=2,
                    epoch=epoch,
                    extra_state={"val_stall_count": val_stall, "epochs_at_res": epochs_at_res},
                )
                self.ckpt.append_train_log(
                    {
                        "phase": 2,
                        "epoch": epoch,
                        "lr": p2.lr,
                        "is_best_ckpt": int(is_best),
                        "loss_total": tr["loss_total"],
                        "loss_mse_pure": tr["loss_mse_pure"],
                        "loss_l1": tr["loss_l1"],
                        "loss_entropy": tr["loss_entropy"],
                        "val_mse_pure": val_mse,
                        "val_energy_err": "NA",
                        "fwd_ms_per_step": tr["fwd_ms_per_step"],
                        "bwd_ms_per_step": tr["bwd_ms_per_step"],
                        "epoch_wall_s": wall_s,
                        "diverged_batches": tr["diverged_batches"],
                        "peak_vram_gb": _peak_vram_gb(self.device),
                        "basis_res": engine.basis_resolution,
                        "epochs_at_res": epochs_at_res,
                        "val_stall_count": val_stall,
                        "active_params": active_params,
                    }
                )
                self.ckpt.update_status("running", phase=2, epoch=epoch)

                div_str = _format_div(int(tr["diverged_batches"]), int(tr["total_batches"]))
                best_tag = " *BEST*" if is_best else ""
                res_str = str(engine.basis_resolution) if engine.basis_resolution is not None else "NA"
                self._log(
                    f"[P2 E{epoch:02d}] lr={p2.lr:.1e} | tr_mse={tr['loss_mse_pure']:.3e} | "
                    f"val_mse={val_mse:.3e} | res={res_str} (ep {epochs_at_res}/{p2.max_epochs_per_res}, "
                    f"stall={val_stall}) | active={active_params:,} | div={div_str} | "
                    f"{wall_s:.2f}s{best_tag}"
                )

                if engine.can_expand:
                    step_finished = (val_stall > p2.stall_patience) or (
                        epochs_at_res >= p2.max_epochs_per_res
                    )
                    if step_finished:
                        if jumped_once and pre_jump_val is not None:
                            rel_gain = (pre_jump_val - best_at_curr_res) / max(pre_jump_val, 1e-12)
                            if rel_gain < p2.min_jump_improvement:
                                self._log(
                                    f"[P2 STOP] Gain {rel_gain * 100:.2f}% < "
                                    f"{p2.min_jump_improvement * 100:.1f}%; reloading best pre-jump weights."
                                )
                                break

                        if not res_queue:
                            break

                        old_res = engine.basis_resolution
                        next_res = res_queue.pop(0)
                        pre_jump_val = best_p2_val
                        engine.expand_basis(next_res)
                        new_alloc = engine.count_allocated_params()
                        if new_alloc > p2.param_ceiling:
                            self._log(
                                f"[P2 STOP] Resolution {next_res} ({new_alloc:,} params) exceeds "
                                f"ceiling ({p2.param_ceiling:,}); reloading best checkpoint."
                            )
                            break
                        self._log(
                            f"[P2 EXPAND] Basis resolution {old_res} -> {next_res} "
                            f"(alloc_params={new_alloc:,}); rebuilding AdamW."
                        )
                        opt = self._make_optimizer(p2.lr)
                        epochs_at_res = 0
                        val_stall = 0
                        best_at_curr_res = math.inf
                        jumped_once = True
                else:
                    if val_stall >= p2.mlp_patience:
                        self._log(f"[P2 STOP] MLP parity early stopping after {val_stall} stalled epochs.")
                        break

            self.ckpt.load_best_checkpoint(
                "phase2_best.pt",
                self.model,
                map_location=self.device,
                rebuild_model_fn=self.rebuild_model_fn,
            )
            summary["phase2_best_val_mse"] = best_p2_val
        else:
            self.ckpt.update_status("running", phase=3, epoch=0)
            self._log(f"=== Resuming Run at Phase 3: {run_tag} (device={self.device}) ===")
            p2_ckpt = self.ckpt.load_best_checkpoint(
                "phase2_best.pt",
                self.model,
                map_location=self.device,
                rebuild_model_fn=self.rebuild_model_fn,
            )
            summary["phase2_best_val_mse"] = float(p2_ckpt.get("metrics", {}).get("val_mse", math.nan))

        # -------------------- PHASE 3: Rollout Regime --------------------
        p3 = self.cfg.phase3
        self._log(
            f"=== Phase 3: Rollout Regime (epochs={p3.total_epochs}, "
            f"H={p3.stage1_horizon}->{p3.stage2_horizon}, val_H={p3.val_horizon}, "
            f"troughs={list(p3.trough_epochs)}) ==="
        )
        opt = self._make_optimizer(p3.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=p3.t_0, T_mult=p3.t_mult
        )
        troughs = set(p3.trough_epochs)
        best_p3_val = math.inf
        best_p3_energy = math.inf

        for epoch in range(1, p3.total_epochs + 1):
            t_ep = time.perf_counter()
            train_h = p3.stage1_horizon if epoch <= p3.stage1_end_epoch else p3.stage2_horizon
            curr_lr = float(opt.param_groups[0]["lr"])

            tr = self._run_rollout_epoch(
                rollout_train_loader, opt, train_h, p3.l1_weight, p3.entropy_weight
            )
            if self._check_divergence_abort(
                int(tr["diverged_batches"]), int(tr["total_batches"]), 3, epoch, "phase3_best.pt"
            ):
                return {"status": "diverged_training", "phase": 3, "epoch": epoch}

            val_metrics = self._eval_rollout(rollout_val_loader, p3.val_horizon)
            val_mse = float(val_metrics["val_mse_pure"])
            val_e = float(val_metrics["val_energy_err"])

            is_best = False
            if epoch in troughs and val_mse < best_p3_val:
                best_p3_val = val_mse
                best_p3_energy = val_e
                is_best = True
                self.ckpt.save_best_checkpoint(
                    "phase3_best.pt",
                    self.model,
                    phase=3,
                    epoch=epoch,
                    metrics={"val_mse": val_mse, "val_energy_err": val_e},
                )

            sched.step()
            wall_s = time.perf_counter() - t_ep
            self.ckpt.save_resume_checkpoint(self.model, opt, sched, phase=3, epoch=epoch)
            self.ckpt.append_train_log(
                {
                    "phase": 3,
                    "epoch": epoch,
                    "lr": curr_lr,
                    "is_best_ckpt": int(is_best),
                    "loss_total": tr["loss_total"],
                    "loss_mse_pure": tr["loss_mse_pure"],
                    "loss_l1": tr["loss_l1"],
                    "loss_entropy": tr["loss_entropy"],
                    "val_mse_pure": val_mse,
                    "val_energy_err": val_e,
                    "fwd_ms_per_step": tr["fwd_ms_per_step"],
                    "bwd_ms_per_step": tr["bwd_ms_per_step"],
                    "epoch_wall_s": wall_s,
                    "diverged_batches": tr["diverged_batches"],
                    "peak_vram_gb": _peak_vram_gb(self.device),
                    "train_rollout_horizon": train_h,
                    "val_rollout_horizon": p3.val_horizon,
                    "solver_iters_mean": val_metrics["solver_iters_mean"],
                    "solver_iters_max": val_metrics["solver_iters_max"],
                    "solver_max_res": val_metrics["solver_max_res"],
                    "stiff_fallbacks": val_metrics["stiff_fallbacks"],
                    "grad_norm_max": tr["grad_norm_max"],
                }
            )
            self.ckpt.update_status("running", phase=3, epoch=epoch)

            div_str = _format_div(int(tr["diverged_batches"]), int(tr["total_batches"]))
            best_tag = " *BEST*" if is_best else ""
            self._log(
                f"[P3 E{epoch:02d}] H={train_h}->{p3.val_horizon} | lr={curr_lr:.1e} | "
                f"tr_mse={tr['loss_mse_pure']:.3e} | val_mse={val_mse:.3e} | "
                f"val_E={val_e:.3e} | iters={val_metrics['solver_iters_mean']:.1f} "
                f"(max {val_metrics['solver_iters_max']}, fb={val_metrics['stiff_fallbacks']}) | "
                f"div={div_str} | {wall_s:.2f}s{best_tag}"
            )

        self.ckpt.load_best_checkpoint("phase3_best.pt", self.model, map_location=self.device)
        summary["phase3_best_val_mse"] = best_p3_val
        summary["phase3_best_val_energy_err"] = best_p3_energy

        # -------------------- PHASE 4: Iterative Pruning & Recovery --------------------
        p4 = self.cfg.phase4
        self._log(
            f"=== Phase 4: Iterative Pruning & Recovery (max_rounds={p4.max_rounds}, "
            f"epochs/round={p4.epochs_per_round}, frac={p4.prune_fraction * 100:.0f}%) ==="
        )
        z_val_prune_dev = z_val_prune.to(device=self.device, dtype=torch.float64)
        surviving_rounds = 0

        for r in range(1, p4.max_rounds + 1):
            prune_stats = self.model.apply_pruning_step(
                p4.prune_fraction, z_val=z_val_prune_dev
            )
            self._log(
                f"[P4 PRUNE] Round {r}/{p4.max_rounds}: active={prune_stats['active_params']:,}/"
                f"{prune_stats['alloc_params']:,} ({prune_stats['pct_pruned']:.1f}% pruned)"
            )
            opt = self._make_optimizer(p4.lr)
            best_r_mse = math.inf
            best_r_energy = math.inf
            ckpt_name = f"phase4_round{r}_best.pt"

            for epoch in range(1, p4.epochs_per_round + 1):
                t_ep = time.perf_counter()
                tr = self._run_rollout_epoch(
                    rollout_train_loader,
                    opt,
                    p3.val_horizon,
                    l1_weight=0.0,
                    entropy_weight=0.0,
                )
                if self._check_divergence_abort(
                    int(tr["diverged_batches"]), int(tr["total_batches"]), 4, epoch, "phase3_best.pt"
                ):
                    return {"status": "diverged_training", "phase": 4, "epoch": epoch}

                val_metrics = self._eval_rollout(rollout_val_loader, p3.val_horizon)
                val_mse = float(val_metrics["val_mse_pure"])
                val_e = float(val_metrics["val_energy_err"])

                is_best = val_mse < best_r_mse
                if is_best:
                    best_r_mse = val_mse
                    best_r_energy = val_e
                    self.ckpt.save_best_checkpoint(
                        ckpt_name,
                        self.model,
                        phase=4,
                        epoch=epoch,
                        metrics={"val_mse": val_mse, "val_energy_err": val_e},
                    )

                mse_ratio = val_mse / max(best_p3_val, p4.ratio_floor)
                energy_ratio = val_e / max(best_p3_energy, p4.ratio_floor)
                wall_s = time.perf_counter() - t_ep

                self.ckpt.save_resume_checkpoint(
                    self.model, opt, None, phase=4, epoch=epoch, extra_state={"prune_round": r}
                )
                self.ckpt.append_train_log(
                    {
                        "phase": 4,
                        "epoch": epoch,
                        "lr": p4.lr,
                        "is_best_ckpt": int(is_best),
                        "loss_total": tr["loss_total"],
                        "loss_mse_pure": tr["loss_mse_pure"],
                        "loss_l1": 0.0,
                        "loss_entropy": 0.0,
                        "val_mse_pure": val_mse,
                        "val_energy_err": val_e,
                        "fwd_ms_per_step": tr["fwd_ms_per_step"],
                        "bwd_ms_per_step": tr["bwd_ms_per_step"],
                        "epoch_wall_s": wall_s,
                        "diverged_batches": tr["diverged_batches"],
                        "peak_vram_gb": _peak_vram_gb(self.device),
                        "prune_round": r,
                        "pct_pruned": prune_stats["pct_pruned"],
                        "active_params": prune_stats["active_params"],
                        "alloc_params": prune_stats["alloc_params"],
                        "pre_vs_post_energy_ratio": energy_ratio,
                        "pre_vs_post_mse_ratio": mse_ratio,
                    }
                )
                self.ckpt.update_status("running", phase=4, epoch=epoch)

                div_str = _format_div(int(tr["diverged_batches"]), int(tr["total_batches"]))
                best_tag = " *BEST*" if is_best else ""
                self._log(
                    f"[P4 R{r} E{epoch:02d}] lr={p4.lr:.1e} | tr_mse={tr['loss_mse_pure']:.3e} | "
                    f"val_mse={val_mse:.3e} (x{mse_ratio:.2f}) | val_E={val_e:.3e} "
                    f"(x{energy_ratio:.2f}) | div={div_str} | {wall_s:.2f}s{best_tag}"
                )

            final_mse_ratio = best_r_mse / max(best_p3_val, p4.ratio_floor)
            final_energy_ratio = best_r_energy / max(best_p3_energy, p4.ratio_floor)

            if (
                final_mse_ratio > p4.max_degradation_ratio
                or final_energy_ratio > p4.max_degradation_ratio
            ):
                self._log(
                    f"[P4 STOP] Round {r} degraded beyond {p4.max_degradation_ratio:.2f}x "
                    f"(mse_ratio={final_mse_ratio:.2f}, energy_ratio={final_energy_ratio:.2f}); "
                    f"discarding {ckpt_name}."
                )
                failed_path = self.ckpt.ckpt_dir / ckpt_name
                if failed_path.exists():
                    failed_path.unlink()
                break

            self.ckpt.load_best_checkpoint(ckpt_name, self.model, map_location=self.device)
            surviving_rounds = r

        summary["phase4_surviving_rounds"] = surviving_rounds
        self.ckpt.update_status("completed", phase=4, epoch=surviving_rounds)
        self._log(
            f"=== Completed Run: {run_tag} (phase4_surviving_rounds={surviving_rounds}) ==="
        )
        return summary