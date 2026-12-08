"""SoT-compliant seeding, telemetry logging, and atomic checkpoint management.

Implements Sections 8 and 11 of ``SoT.md``:
- Deterministic seeding across Python, NumPy, PyTorch CPU/CUDA, and DataLoader
  workers, plus full RNG state capture/restore for 8-hour shift resumes.
- Strict run directory hierarchy: ``runs/{system}/{arch}_{mode}/seed_{seed}/``.
- Immutable ``meta.json`` (written once at run start) and atomic mutable
  ``status.json``.
- Per-epoch ``train_log.csv`` matching the exact SoT column schema (filling
  out-of-phase fields with ``"NA"``) with authoritative resume reconciliation.
- Strict ``.pt`` checkpoint diet (atomic ``.tmp`` -> ``os.replace`` writes only):
  lightweight ``phase{1,2,3}_best.pt`` and ``phase4_round{1..5}_best.pt``
  (zero optimizer/scheduler buffers) alongside heavy ``latest_resume.pt``.
- Resolution-aware checkpoint loading that automatically expands KAN bases
  before restoring ``state_dict`` and binary pruning masks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from noethers_mandate.models.base import BaseNeuralEngine
from noethers_mandate.models.wrappers import HamiltonianWrapper, UnconstrainedWrapper

DynamicalModel = HamiltonianWrapper | UnconstrainedWrapper

VALID_STATUSES: tuple[str, ...] = (
    "running",
    "completed",
    "diverged_training",
    "oom_failed",
)

ALLOWED_BEST_CKPTS: frozenset[str] = frozenset(
    {
        "phase1_best.pt",
        "phase2_best.pt",
        "phase3_best.pt",
        "phase4_round1_best.pt",
        "phase4_round2_best.pt",
        "phase4_round3_best.pt",
        "phase4_round4_best.pt",
        "phase4_round5_best.pt",
    }
)

RESUME_CKPT_NAME: str = "latest_resume.pt"

TRAIN_LOG_COLUMNS: tuple[str, ...] = (
    # Every epoch (all phases)
    "phase",
    "epoch",
    "lr",
    "is_best_ckpt",
    "loss_total",
    "loss_mse_pure",
    "loss_l1",
    "loss_entropy",
    "val_mse_pure",
    "val_energy_err",
    "fwd_ms_per_step",
    "bwd_ms_per_step",
    "epoch_wall_s",
    "diverged_batches",
    "peak_vram_gb",
    # Phase 2 (NA elsewhere)
    "basis_res",
    "epochs_at_res",
    "val_stall_count",
    "active_params",
    # Phase 3 (NA elsewhere)
    "train_rollout_horizon",
    "val_rollout_horizon",
    "solver_iters_mean",
    "solver_iters_max",
    "solver_max_res",
    "stiff_fallbacks",
    "grad_norm_max",
    # Phase 4 (NA elsewhere)
    "prune_round",
    "pct_pruned",
    "alloc_params",
    "pre_vs_post_energy_ratio",
    "pre_vs_post_mse_ratio",
)


# ----------------------------------------------------------------------
# Seeding & RNG State Management (SoT Section 8.5)
# ----------------------------------------------------------------------
def seed_everything(seed: int, deterministic_cuda: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) for bitwise reproducibility."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_dataloader_seeding(
    seed: int,
) -> tuple[Callable[[int], None], torch.Generator]:
    """Return a deterministic ``(worker_init_fn, torch.Generator)`` pair for DataLoaders."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}.")

    def _worker_init_fn(worker_id: int) -> None:
        worker_seed = (seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    gen = torch.Generator()
    gen.manual_seed(seed)
    return _worker_init_fn, gen


def capture_rng_state() -> dict[str, Any]:
    """Capture live Python, NumPy, and PyTorch (CPU/CUDA) PRNG states for shift resumes."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore live Python, NumPy, and PyTorch (CPU/CUDA) PRNG states."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ----------------------------------------------------------------------
# Atomic Disk I/O & Provenance Helpers
# ----------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(path, text)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def get_git_commit_hash(repo_root: Path | None = None) -> str:
    """Return current HEAD commit SHA, or ``'unknown'`` if outside a Git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_file_sha256(path: Path) -> str | None:
    """Return SHA-256 hex digest of ``path``, or ``None`` if the file does not exist."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_hardware_info() -> dict[str, str]:
    """Collect Python, PyTorch, OS, and GPU/driver telemetry for ``meta.json``."""
    info: dict[str, str] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "gpu_model": "cpu",
        "cuda_version": "none",
    }
    if torch.cuda.is_available():
        info["gpu_model"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = str(torch.version.cuda or "unknown")
    return info


def _get_engine(model: DynamicalModel | BaseNeuralEngine) -> BaseNeuralEngine:
    if isinstance(model, (HamiltonianWrapper, UnconstrainedWrapper)):
        return model.engine
    if isinstance(model, BaseNeuralEngine):
        return model
    raise TypeError(f"Expected a DynamicalModel or BaseNeuralEngine, got {type(model).__name__}.")


# ----------------------------------------------------------------------
# Run Directory & Checkpoint Manager (SoT Sections 8 & 11)
# ----------------------------------------------------------------------
class RunCheckpointManager:
    """Manages ``meta.json``, ``status.json``, ``train_log.csv``, and ``checkpoints/*.pt``.

    Enforces the exact SoT folder convention:
    ``<runs_root>/<system>/<arch>_<mode>/seed_<seed>/``.

    Parameters
    ----------
    runs_root : Path | str
        Root directory for training runs (typically ``Path("runs")``).
    system : str
        Physical universe identifier (e.g., ``"henon_heiles"``).
    arch : str
        Architecture name (e.g., ``"mlp"``, ``"cheb_kan"``).
    mode : str
        Dynamical mode (``"symplectic"`` or ``"nonsymplectic"``).
    seed : int
        Production random seed (from ``(69, 420, 67)``).
    """

    def __init__(
        self,
        runs_root: Path | str,
        system: str,
        arch: str,
        mode: str,
        seed: int,
    ) -> None:
        self.system = system.strip()
        self.arch = arch.strip()
        self.mode = mode.strip()
        self.seed = int(seed)

        self.run_dir = (
            Path(runs_root) / self.system / f"{self.arch}_{self.mode}" / f"seed_{self.seed}"
        )
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.meta_path = self.run_dir / "meta.json"
        self.status_path = self.run_dir / "status.json"
        self.log_path = self.run_dir / "train_log.csv"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Immutable meta.json & Atomic status.json
    # ------------------------------------------------------------------
    def write_meta(
        self,
        model: DynamicalModel,
        s_deriv: torch.Tensor,
        s_state: torch.Tensor,
        backward_mode: str,
        param_ceiling: int,
        system_config: dict[str, Any],
        characteristic_lyapunov_time: float | None = None,
        dataloader_seed: int | None = None,
        repo_root: Path | None = None,
    ) -> dict[str, Any]:
        """Write immutable ``meta.json`` once at run start.

        Raises ``FileExistsError`` if ``meta.json`` already exists, enforcing
        the SoT immutability invariant.
        """
        if self.meta_path.exists():
            raise FileExistsError(
                f"meta.json already exists at {self.meta_path} and is strictly immutable."
            )

        root = repo_root if repo_root is not None else Path.cwd()
        engine = _get_engine(model)

        payload: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "system": self.system,
            "arch": self.arch,
            "mode": self.mode,
            "train_seed": self.seed,
            "dataloader_seed": self.seed if dataloader_seed is None else int(dataloader_seed),
            "git_commit": get_git_commit_hash(root),
            "uv_lock_sha256": get_file_sha256(root / "uv.lock"),
            "hardware": get_hardware_info(),
            "backward_mode": backward_mode,
            "initial_params": engine.count_allocated_params(),
            "param_ceiling": int(param_ceiling),
            "model_config": model.export_config(),
            "norm_mean": [float(v) for v in model.normalizer.mean.detach().cpu().tolist()],
            "norm_scale": [float(v) for v in model.normalizer.scale.detach().cpu().tolist()],
            "s_deriv": [float(v) for v in s_deriv.detach().cpu().tolist()],
            "s_state": [float(v) for v in s_state.detach().cpu().tolist()],
            "characteristic_lyapunov_time": characteristic_lyapunov_time,
            "system_config": system_config,
        }
        _atomic_write_json(self.meta_path, payload)
        return payload

    def update_status(
        self,
        status: str,
        phase: int,
        epoch: int,
        termination_cause: str | None = None,
    ) -> dict[str, Any]:
        """Atomically update mutable ``status.json``."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Expected one of {VALID_STATUSES}.")
        payload: dict[str, Any] = {
            "status": status,
            "phase": int(phase),
            "epoch": int(epoch),
            "termination_cause": termination_cause,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(self.status_path, payload)
        return payload

    def read_status(self) -> dict[str, Any]:
        """Read ``status.json`` from disk."""
        with self.status_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------
    # Per-Epoch train_log.csv & Authoritative Resume Reconciliation
    # ------------------------------------------------------------------
    def append_train_log(self, row: dict[str, Any]) -> None:
        """Append exactly one epoch row to ``train_log.csv`` (fills missing fields with ``NA``)."""
        unknown = set(row.keys()) - set(TRAIN_LOG_COLUMNS)
        if unknown:
            raise KeyError(f"Unknown train_log.csv columns: {sorted(unknown)}.")

        write_header = (not self.log_path.exists()) or (self.log_path.stat().st_size == 0)
        ordered_row = {
            col: ("NA" if row.get(col) is None else row[col])
            for col in TRAIN_LOG_COLUMNS
        }

        with self.log_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRAIN_LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(ordered_row)
            fh.flush()
            os.fsync(fh.fileno())

    def reconcile_train_log(self, restored_phase: int, restored_epoch: int) -> int:
        """Truncate duplicate, partial, or trailing rows past ``(restored_phase, restored_epoch)``.

        Called on resume when ``latest_resume.pt`` is authoritative (SoT Section 11.2).

        Returns
        -------
        kept_rows : int
            Number of valid historical rows retained in ``train_log.csv``.
        """
        if not self.log_path.exists():
            return 0

        kept: list[dict[str, str]] = []
        seen_keys: set[tuple[int, int]] = set()

        with self.log_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                # Reject truncated/malformed rows where any required column is missing
                if None in raw or any(raw.get(col) is None for col in TRAIN_LOG_COLUMNS):
                    continue
                try:
                    p = int(raw["phase"])
                    e = int(raw["epoch"])
                except (TypeError, ValueError):
                    continue

                if (p, e) > (restored_phase, restored_epoch):
                    continue
                if (p, e) in seen_keys:
                    continue
                seen_keys.add((p, e))
                kept.append({col: raw[col] for col in TRAIN_LOG_COLUMNS})

        # Rewrite cleanly via atomic temp file
        lines: list[str] = []
        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=TRAIN_LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)
        _atomic_write_text(self.log_path, buf.getvalue())
        return len(kept)

    # ------------------------------------------------------------------
    # Strict .pt Checkpoint Diet (Atomic Saves & Resolution-Aware Loads)
    # ------------------------------------------------------------------
    def save_best_checkpoint(
        self,
        filename: str,
        model: DynamicalModel,
        phase: int,
        epoch: int,
        metrics: dict[str, float] | None = None,
    ) -> Path:
        """Atomically save a lightweight best checkpoint (zero optimizer/scheduler states)."""
        if filename not in ALLOWED_BEST_CKPTS:
            raise ValueError(
                f"Checkpoint filename '{filename}' violates the SoT checkpoint diet. "
                f"Allowed: {sorted(ALLOWED_BEST_CKPTS)}."
            )

        engine = _get_engine(model)
        payload: dict[str, Any] = {
            "phase": int(phase),
            "epoch": int(epoch),
            "arch": self.arch,
            "mode": self.mode,
            "basis_resolution": engine.basis_resolution,
            "active_params": engine.count_active_params(),
            "alloc_params": engine.count_allocated_params(),
            "model_state_dict": model.state_dict(),
            "norm_mean": model.normalizer.mean.detach().cpu().clone(),
            "norm_scale": model.normalizer.scale.detach().cpu().clone(),
            "metrics": dict(metrics) if metrics is not None else {},
        }
        if filename.startswith("phase4_round"):
            payload["pruning_masks"] = {
                k: v.detach().cpu().clone() for k, v in engine.get_pruning_masks().items()
            }

        target = self.ckpt_dir / filename
        _atomic_torch_save(target, payload)
        return target

    def save_resume_checkpoint(
        self,
        model: DynamicalModel,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
        phase: int,
        epoch: int,
        extra_state: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically overwrite heavy ``latest_resume.pt`` with optimizer, scheduler, and RNG."""
        engine = _get_engine(model)
        payload: dict[str, Any] = {
            "phase": int(phase),
            "epoch": int(epoch),
            "basis_resolution": engine.basis_resolution,
            "model_state_dict": model.state_dict(),
            "pruning_masks": {
                k: v.detach().cpu().clone() for k, v in engine.get_pruning_masks().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": capture_rng_state(),
            "extra_state": dict(extra_state) if extra_state is not None else {},
        }
        target = self.ckpt_dir / RESUME_CKPT_NAME
        _atomic_torch_save(target, payload)
        return target

    @staticmethod
    def _sync_basis_resolution(
        model: DynamicalModel,
        target_resolution: int | None,
        rebuild_model_fn: Callable[[int], DynamicalModel | BaseNeuralEngine] | None = None,
    ) -> None:
        """Auto-expand KAN basis, or rebuild engine in-place on Phase 2 rollback."""
        engine = _get_engine(model)
        if target_resolution is None or not engine.can_expand:
            return
        current = engine.basis_resolution
        if current is not None and target_resolution > current:
            engine.expand_basis(int(target_resolution))
        elif current is not None and target_resolution < current:
            if rebuild_model_fn is None:
                raise ValueError(
                    f"Cannot shrink model basis resolution from {current} to {target_resolution}."
                )
            device = next(model.parameters()).device
            rebuilt = rebuild_model_fn(int(target_resolution))
            model.engine = _get_engine(rebuilt).to(device=device, dtype=torch.float64)

    def load_best_checkpoint(
        self,
        filename: str,
        model: DynamicalModel,
        map_location: str | torch.device = "cpu",
        rebuild_model_fn: Callable[[int], DynamicalModel | BaseNeuralEngine] | None = None,
    ) -> dict[str, Any]:
        """Load a lightweight best checkpoint into ``model`` (expanding or rebuilding KANs)."""
        if filename not in ALLOWED_BEST_CKPTS:
            raise ValueError(
                f"Checkpoint filename '{filename}' violates the SoT checkpoint diet."
            )
        target = self.ckpt_dir / filename
        payload: dict[str, Any] = torch.load(target, map_location=map_location, weights_only=False)

        self._sync_basis_resolution(
            model,
            payload.get("basis_resolution"),
            rebuild_model_fn=rebuild_model_fn,
        )
        legacy_optional_keys = {
            "normalizer.periodic_idx",
            "normalizer.periodic_omega",
            "normalizer.linear_idx",
        }
        incompat = model.load_state_dict(payload["model_state_dict"], strict=False)
        bad_missing = set(incompat.missing_keys) - legacy_optional_keys
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint state_dict mismatch in {filename}: "
                f"missing={sorted(bad_missing)}, unexpected={sorted(incompat.unexpected_keys)}."
            )

        if "pruning_masks" in payload:
            _get_engine(model).load_pruning_masks(payload["pruning_masks"])

        return payload

    def load_resume_checkpoint(
        self,
        model: DynamicalModel,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Restore full training state from ``latest_resume.pt``."""
        target = self.ckpt_dir / RESUME_CKPT_NAME
        payload: dict[str, Any] = torch.load(target, map_location=map_location, weights_only=False)

        self._sync_basis_resolution(model, payload.get("basis_resolution"))
        legacy_optional_keys = {
            "normalizer.periodic_idx",
            "normalizer.periodic_omega",
            "normalizer.linear_idx",
        }
        incompat = model.load_state_dict(payload["model_state_dict"], strict=False)
        bad_missing = set(incompat.missing_keys) - legacy_optional_keys
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint state_dict mismatch in {RESUME_CKPT_NAME}: "
                f"missing={sorted(bad_missing)}, unexpected={sorted(incompat.unexpected_keys)}."
            )
        if "pruning_masks" in payload:
            _get_engine(model).load_pruning_masks(payload["pruning_masks"])

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if restore_rng and payload.get("rng_state") is not None:
            restore_rng_state(payload["rng_state"])

        return payload

    def cleanup_resume_checkpoint(self) -> bool:
        """Delete ``latest_resume.pt`` after Phase 4 completes and backup is verified."""
        target = self.ckpt_dir / RESUME_CKPT_NAME
        if target.exists():
            target.unlink()
            return True
        return False