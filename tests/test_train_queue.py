"""End-to-end SoT logging, checkpointing, and crash-isolation tests for scripts/train_queue.py."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
import torch
import yaml

from noethers_mandate.training import (
    Phase1Config,
    Phase2Config,
    Phase3Config,
    Phase4Config,
    TRAIN_LOG_COLUMNS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


queue_mod = _load_script("train_queue")


def _write_mini_splits(data_dir: Path, n_tr: int = 6, n_va: int = 4, steps: int = 25) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(69)
    for split, n in (("train", n_tr), ("val", n_va)):
        traj = (0.15 * rng.standard_normal((n, steps, 4))).astype(np.float64)
        with h5py.File(data_dir / f"{split}.h5", "w") as fh:
            fh.create_dataset("trajectories", data=traj)
            fh.create_dataset("completed_mask", data=np.ones(n, dtype=bool))


def test_queue_end_to_end_sot_logging_and_skip_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a 1-2 epoch MLP through train_queue and verify every SoT artifact & skip logic."""
    data_dir = tmp_path / "data" / "henon_heiles"
    runs_root = tmp_path / "runs"
    _write_mini_splits(data_dir)

    # Shrink phase epoch caps to 1-2 epochs for a 2-second end-to-end check
    monkeypatch.setattr(queue_mod.train_cli, "Phase1Config", lambda: Phase1Config(max_epochs=2, patience=2))
    monkeypatch.setattr(
        queue_mod.train_cli,
        "Phase2Config",
        lambda **kw: Phase2Config(max_epochs=1, mlp_patience=1, **kw),
    )
    monkeypatch.setattr(
        queue_mod.train_cli,
        "Phase3Config",
        lambda: Phase3Config(
            total_epochs=2, stage1_end_epoch=1, stage1_horizon=2, stage2_horizon=3, val_horizon=3, trough_epochs=(1, 2)
        ),
    )
    monkeypatch.setattr(
        queue_mod.train_cli,
        "Phase4Config",
        lambda: Phase4Config(max_rounds=1, epochs_per_round=1),
    )

    args = argparse.Namespace(
        system="henon_heiles",
        config=str(REPO_ROOT / "configs" / "henon_heiles.yaml"),
        jobs="mlp:symplectic:69",
        archs=None,
        modes=None,
        seeds=None,
        k_per_traj=4,
        s_per_traj=2,
        deriv_batch_size=12,
        rollout_batch_size=6,
        backward_mode="ift",
        device="cpu",
        data_dir=str(data_dir),
        runs_root=str(runs_root),
        force=False,
        quiet=True,
    )

    res1 = queue_mod.run_queue(args)
    assert len(res1) == 1 and res1[0]["status"] == "completed"

    # Verify exact SoT folder & file hierarchy
    run_dir = runs_root / "henon_heiles" / "mlp_symplectic" / "seed_69"
    assert (run_dir / "meta.json").is_file()
    assert (run_dir / "status.json").is_file()
    assert (run_dir / "train_log.csv").is_file()
    assert (run_dir / "checkpoints" / "phase1_best.pt").is_file()
    assert (run_dir / "checkpoints" / "phase2_best.pt").is_file()
    assert (run_dir / "checkpoints" / "phase3_best.pt").is_file()
    assert (run_dir / "checkpoints" / "latest_resume.pt").is_file()

    # Verify meta.json & status.json contents
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["train_seed"] == 69 and meta["backward_mode"] == "ift"
    assert meta["characteristic_lyapunov_time"] is not None
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"

    # Verify train_log.csv has exact SoT columns and covers all 4 phases
    with (run_dir / "train_log.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0].keys()) == TRAIN_LOG_COLUMNS
    assert {int(r["phase"]) for r in rows} == {1, 2, 3, 4}

    # Verify queue_manifest.csv logged the run, and re-running skips it cleanly
    res2 = queue_mod.run_queue(args)
    assert res2[0]["status"] == "skipped_completed"
    manifest = runs_root / "henon_heiles" / "queue_manifest.csv"
    assert manifest.is_file()


def test_queue_catches_error_and_continues_to_next_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If Job 1 crashes, train_queue must log the exact error and still execute Job 2."""
    call_count = {"n": 0}

    def _fake_run_training(run_args: argparse.Namespace) -> dict:
        call_count["n"] += 1
        if run_args.arch == "mlp":
            raise RuntimeError("Simulated solver explosion")
        return {"status": "completed", "phase": 4, "epoch": 2}

    monkeypatch.setattr(queue_mod.train_cli, "run_training", _fake_run_training)

    args = argparse.Namespace(
        system="henon_heiles",
        config=str(REPO_ROOT / "configs" / "henon_heiles.yaml"),
        jobs="mlp:symplectic:69,bspline_kan:symplectic:69",
        archs=None,
        modes=None,
        seeds=None,
        k_per_traj=850,
        s_per_traj=16,
        deriv_batch_size=1024,
        rollout_batch_size=256,
        backward_mode="ift",
        device="cpu",
        data_dir=None,
        runs_root=str(tmp_path / "runs"),
        force=False,
        quiet=True,
    )

    results = queue_mod.run_queue(args)
    assert call_count["n"] == 2
    assert results[0]["status"] == "error"
    assert results[0]["error_type"] == "RuntimeError"
    assert "Simulated solver explosion" in results[0]["error_message"]
    assert results[1]["status"] == "completed"