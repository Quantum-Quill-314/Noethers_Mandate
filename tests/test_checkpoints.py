"""Exhaustive unit and edge-case tests for SoT-compliant checkpointing and telemetry."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from noethers_mandate.models import build_model
from noethers_mandate.training.checkpoints import (
    RESUME_CKPT_NAME,
    TRAIN_LOG_COLUMNS,
    RunCheckpointManager,
    capture_rng_state,
    make_dataloader_seeding,
    restore_rng_state,
    seed_everything,
)


def test_seed_everything_and_rng_capture_restore_determinism() -> None:
    seed_everything(69)
    state = capture_rng_state()

    py1 = [random.random() for _ in range(5)]
    np1 = np.random.rand(5)
    th1 = torch.randn(5, dtype=torch.float64)

    restore_rng_state(state)
    py2 = [random.random() for _ in range(5)]
    np2 = np.random.rand(5)
    th2 = torch.randn(5, dtype=torch.float64)

    assert py1 == py2
    assert np.array_equal(np1, np2)
    assert torch.equal(th1, th2)

    worker_fn, gen1 = make_dataloader_seeding(420)
    _, gen2 = make_dataloader_seeding(420)
    assert torch.equal(torch.rand(4, generator=gen1), torch.rand(4, generator=gen2))
    worker_fn(0)  # Must run cleanly without error


def test_meta_immutability_and_atomic_status_updates(tmp_path: Path) -> None:
    mgr = RunCheckpointManager(
        runs_root=tmp_path / "runs",
        system="henon_heiles",
        arch="mlp",
        mode="symplectic",
        seed=69,
    )
    assert mgr.run_dir == tmp_path / "runs" / "henon_heiles" / "mlp_symplectic" / "seed_69"

    model = build_model(
        "mlp",
        "symplectic",
        in_dim=4,
        config={"hidden_dim": 16, "num_hidden_layers": 2},
        mean=torch.zeros(4, dtype=torch.float64),
        scale=torch.ones(4, dtype=torch.float64),
    )
    s_deriv = torch.tensor([1.0, 1.0, 2.0, 2.0], dtype=torch.float64)
    s_state = torch.ones(4, dtype=torch.float64)

    meta = mgr.write_meta(
        model=model,
        s_deriv=s_deriv,
        s_state=s_state,
        backward_mode="unrolled",
        param_ceiling=500,
        system_config={"dt": 0.02, "lambda": 1.0},
        characteristic_lyapunov_time=12.5,
    )
    assert meta["train_seed"] == 69
    assert meta["characteristic_lyapunov_time"] == 12.5
    assert mgr.meta_path.is_file()

    # Immutability guard: writing meta.json a second time must fail
    with pytest.raises(FileExistsError):
        mgr.write_meta(
            model=model,
            s_deriv=s_deriv,
            s_state=s_state,
            backward_mode="unrolled",
            param_ceiling=500,
            system_config={"dt": 0.02},
        )

    # Atomic status updates
    mgr.update_status("running", phase=1, epoch=1)
    assert mgr.read_status()["status"] == "running"
    mgr.update_status("diverged_training", phase=3, epoch=14, termination_cause=">10% diverged batches")
    st = mgr.read_status()
    assert st["status"] == "diverged_training" and st["epoch"] == 14

    with pytest.raises(ValueError):
        mgr.update_status("unknown_state", phase=1, epoch=1)

    # Zero leftover .tmp files
    assert not list(mgr.run_dir.rglob("*.tmp"))


def test_checkpoint_diet_enforcement_and_lightweight_payload(tmp_path: Path) -> None:
    mgr = RunCheckpointManager(tmp_path, "henon_heiles", "mlp", "nonsymplectic", seed=420)
    model = build_model("mlp", "nonsymplectic", in_dim=4, config={"hidden_dim": 16, "num_hidden_layers": 2})

    # Reject .pth and arbitrary per-epoch snapshot names
    with pytest.raises(ValueError):
        mgr.save_best_checkpoint("phase1_best.pth", model, phase=1, epoch=5)
    with pytest.raises(ValueError):
        mgr.save_best_checkpoint("epoch_12.pt", model, phase=1, epoch=12)

    ckpt_path = mgr.save_best_checkpoint("phase3_best.pt", model, phase=3, epoch=70, metrics={"val_mse": 1e-4})
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in raw
    assert "scheduler_state_dict" not in raw
    assert raw["phase"] == 3 and raw["epoch"] == 70


def test_resolution_aware_kan_best_checkpoint_and_pruning_mask_roundtrip(tmp_path: Path) -> None:
    """Expanding ChebKAN (degree 3 -> 7) + pruning must load cleanly into a fresh degree-3 model."""
    seed_everything(67)
    mgr = RunCheckpointManager(tmp_path, "henon_heiles", "cheb_kan", "symplectic", seed=67)

    model_src = build_model("cheb_kan", "symplectic", in_dim=4, config={"hidden_dims": [8], "degree": 3})
    model_src.engine.expand_basis(7)
    x_val = torch.randn((16, 4), dtype=torch.float64)
    model_src.engine.apply_pruning_step(0.20, x_val=x_val)

    mgr.save_best_checkpoint("phase4_round1_best.pt", model_src, phase=4, epoch=15)

    # Fresh model starts at initial degree=3 with all edges active
    model_dst = build_model("cheb_kan", "symplectic", in_dim=4, config={"hidden_dims": [8], "degree": 3})
    assert model_dst.engine.basis_resolution == 3

    mgr.load_best_checkpoint("phase4_round1_best.pt", model_dst)
    assert model_dst.engine.basis_resolution == 7
    assert model_dst.engine.count_active_params() == model_src.engine.count_active_params()
    assert torch.allclose(model_src(x_val), model_dst(x_val), atol=1e-14, rtol=1e-14)


def test_heavy_resume_checkpoint_and_cleanup(tmp_path: Path) -> None:
    seed_everything(69)
    mgr = RunCheckpointManager(tmp_path, "henon_heiles", "fourier_kan", "symplectic", seed=69)

    model = build_model("fourier_kan", "symplectic", in_dim=4, config={"hidden_dims": [8], "harmonics": 3})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)

    # Take one optimizer step so AdamW state buffers are populated
    z = torch.randn((4, 4), dtype=torch.float64)
    (model(z) ** 2).sum().backward()
    opt.step()
    sched.step()

    mgr.save_resume_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        phase=3,
        epoch=11,
        extra_state={"val_stall_count": 2},
    )
    next_draw_expected = torch.randn(4, dtype=torch.float64)

    # Restore into a fresh model + optimizer + scheduler
    model2 = build_model("fourier_kan", "symplectic", in_dim=4, config={"hidden_dims": [8], "harmonics": 3})
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3, weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt2, T_0=10, T_mult=2)

    restored = mgr.load_resume_checkpoint(model2, optimizer=opt2, scheduler=sched2, restore_rng=True)
    next_draw_restored = torch.randn(4, dtype=torch.float64)

    assert restored["phase"] == 3 and restored["epoch"] == 11
    assert restored["extra_state"]["val_stall_count"] == 2
    assert torch.equal(next_draw_expected, next_draw_restored)
    assert torch.allclose(model(z), model2(z), atol=1e-14, rtol=1e-14)

    assert (mgr.ckpt_dir / RESUME_CKPT_NAME).is_file()
    assert mgr.cleanup_resume_checkpoint() is True
    assert not (mgr.ckpt_dir / RESUME_CKPT_NAME).exists()
    assert mgr.cleanup_resume_checkpoint() is False


def test_train_log_schema_and_authoritative_resume_reconciliation(tmp_path: Path) -> None:
    mgr = RunCheckpointManager(tmp_path, "henon_heiles", "bspline_kan", "symplectic", seed=69)

    # Unknown column must be rejected
    with pytest.raises(KeyError):
        mgr.append_train_log({"phase": 1, "epoch": 1, "bogus_col": 123})

    # Log normal Phase 1 + Phase 2 rows (omitted phase-specific columns must default to "NA")
    for p, e in [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)]:
        mgr.append_train_log(
            {
                "phase": p,
                "epoch": e,
                "lr": 1e-3,
                "is_best_ckpt": 1,
                "loss_total": 0.1,
                "loss_mse_pure": 0.09,
                "loss_l1": 0.005,
                "loss_entropy": 0.005,
                "val_mse_pure": 0.08,
                "val_energy_err": 1e-4,
                "fwd_ms_per_step": 1.2,
                "bwd_ms_per_step": 2.4,
                "epoch_wall_s": 0.5,
                "diverged_batches": 0,
            }
        )

    # Simulate a mid-crash duplicate row + a trailing partial/corrupted row
    mgr.append_train_log({"phase": 2, "epoch": 2, "lr": 1e-3})
    with mgr.log_path.open("a", encoding="utf-8") as fh:
        fh.write("2,4,0.001,CORRUPTED_PARTIAL_LINE\n")

    # Authoritative resume at (phase=2, epoch=2) must drop (2,3), duplicate (2,2), and corrupted line
    kept = mgr.reconcile_train_log(restored_phase=2, restored_epoch=2)
    assert kept == 4

    with mgr.log_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert [(int(r["phase"]), int(r["epoch"])) for r in rows] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert tuple(rows[0].keys()) == TRAIN_LOG_COLUMNS
    assert rows[0]["prune_round"] == "NA"
    assert rows[0]["train_rollout_horizon"] == "NA"
    assert not list(mgr.run_dir.rglob("*.tmp"))