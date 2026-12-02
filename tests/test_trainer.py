"""End-to-end tests for the SoT 4-Phase Training Orchestrator."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import build_model
from noethers_mandate.training import (
    FourPhaseTrainer,
    Phase1Config,
    Phase2Config,
    Phase3Config,
    Phase4Config,
    RunCheckpointManager,
    TrainerConfig,
    seed_everything,
)


def _harmonic_energy(z: torch.Tensor) -> torch.Tensor:
    """2D isotropic harmonic oscillator H = 0.5 * (q1^2 + q2^2 + p1^2 + p2^2)."""
    return 0.5 * (z * z).sum(dim=-1)


def _make_synthetic_harmonic_loaders(
    dt: float = 0.05,
    horizon: int = 4,
) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Build exact 4D harmonic oscillator derivative & trajectory DataLoaders in float64."""
    seed_everything(69)
    n_train, n_val = 16, 8
    z_tr = torch.randn((n_train, 4), dtype=torch.float64) * 0.5
    z_va = torch.randn((n_val, 4), dtype=torch.float64) * 0.5

    def _dz(z: torch.Tensor) -> torch.Tensor:
        # dq = p, dp = -q
        return torch.cat([z[:, 2:], -z[:, :2]], dim=-1)

    def _rollout_exact(z0: torch.Tensor, steps: int) -> torch.Tensor:
        traj = [z0]
        q, p = z0[:, :2], z0[:, 2:]
        for k in range(1, steps + 1):
            t = k * dt
            c, s = torch.cos(torch.tensor(t, dtype=torch.float64)), torch.sin(torch.tensor(t, dtype=torch.float64))
            qt = q * c + p * s
            pt = -q * s + p * c
            traj.append(torch.cat([qt, pt], dim=-1))
        return torch.stack(traj, dim=1)

    deriv_tr = DataLoader(TensorDataset(z_tr, _dz(z_tr)), batch_size=8, shuffle=False)
    deriv_va = DataLoader(TensorDataset(z_va, _dz(z_va)), batch_size=8, shuffle=False)
    roll_tr = DataLoader(TensorDataset(_rollout_exact(z_tr, horizon)), batch_size=8, shuffle=False)
    roll_va = DataLoader(TensorDataset(_rollout_exact(z_va, horizon)), batch_size=8, shuffle=False)
    return deriv_tr, deriv_va, roll_tr, roll_va, z_va


@pytest.mark.parametrize("arch", ["mlp", "cheb_kan"])
def test_four_phase_trainer_end_to_end_mlp_and_kan(tmp_path: Path, arch: str) -> None:
    """Verify full 4-phase lifecycle, Phase 2 KAN expansion, Phase 3 troughs, and Phase 4 pruning."""
    seed_everything(69)
    deriv_tr, deriv_va, roll_tr, roll_va, z_val_prune = _make_synthetic_harmonic_loaders(
        dt=0.05, horizon=4
    )

    model_cfg = (
        {"hidden_dim": 12, "num_hidden_layers": 2}
        if arch == "mlp"
        else {"hidden_dims": [6], "degree": 2}
    )
    model = build_model(arch, "symplectic", in_dim=4, config=model_cfg)
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    mgr = RunCheckpointManager(tmp_path, "harmonic_test", arch, "symplectic", seed=69)

    cfg = TrainerConfig(
        dt=0.05,
        phase1=Phase1Config(max_epochs=2, patience=2, lr=5e-3),
        phase2=Phase2Config(
            max_epochs=4,
            max_epochs_per_res=2,
            stall_patience=2,
            mlp_patience=4,
            min_jump_improvement=-1.0,  # Force accepting expansion in short synthetic test
            resolution_schedule=(4,),
            lr=5e-3,
        ),
        phase3=Phase3Config(
            total_epochs=4,
            stage1_end_epoch=2,
            stage1_horizon=2,
            stage2_horizon=4,
            val_horizon=4,
            lr=2e-3,
            t_0=2,
            t_mult=1,
            trough_epochs=(2, 4),
        ),
        phase4=Phase4Config(
            max_rounds=2,
            epochs_per_round=2,
            prune_fraction=0.15,
            max_degradation_ratio=100.0,  # Allow surviving rounds in short synthetic test
            lr=1e-3,
        ),
    )

    trainer = FourPhaseTrainer(
        model=model,
        integrator=integrator,
        ckpt_manager=mgr,
        config=cfg,
        s_deriv=torch.ones(4, dtype=torch.float64),
        s_state=torch.ones(4, dtype=torch.float64),
        energy_fn=_harmonic_energy,
    )

    summary = trainer.fit(deriv_tr, deriv_va, roll_tr, roll_va, z_val_prune)
    assert summary["status"] == "completed"
    assert mgr.read_status()["status"] == "completed"

    # Required checkpoints must exist
    assert (mgr.ckpt_dir / "phase1_best.pt").is_file()
    assert (mgr.ckpt_dir / "phase2_best.pt").is_file()
    assert (mgr.ckpt_dir / "phase3_best.pt").is_file()
    assert (mgr.ckpt_dir / "phase4_round1_best.pt").is_file()

    # ChebKAN must have expanded from degree 2 -> 4 during Phase 2
    if arch == "cheb_kan":
        assert model.engine.basis_resolution == 4

    # Verify train_log.csv recorded all 4 phases and strictly zeroed L1/entropy in Phase 4
    with mgr.log_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    phases_seen = {int(r["phase"]) for r in rows}
    assert phases_seen == {1, 2, 3, 4}

    p3_best_epochs = [int(r["epoch"]) for r in rows if int(r["phase"]) == 3 and int(r["is_best_ckpt"]) == 1]
    assert set(p3_best_epochs).issubset({2, 4})  # Strictly trough-only checkpointing

    for r in rows:
        if int(r["phase"]) == 4:
            assert float(r["loss_l1"]) == 0.0 and float(r["loss_entropy"]) == 0.0


def test_trainer_divergence_guard_aborts_and_marks_status(tmp_path: Path) -> None:
    """If >10% of batches produce NaN, trainer must abort and set status='diverged_training'."""
    seed_everything(420)
    z = torch.randn((8, 4), dtype=torch.float64)
    dz_nan = torch.full((8, 4), float("nan"), dtype=torch.float64)
    bad_loader = DataLoader(TensorDataset(z, dz_nan), batch_size=4)
    dummy_roll = DataLoader(TensorDataset(torch.randn((4, 3, 4), dtype=torch.float64)), batch_size=4)

    model = build_model("mlp", "nonsymplectic", in_dim=4, config={"hidden_dim": 8, "num_hidden_layers": 2})
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    mgr = RunCheckpointManager(tmp_path, "harmonic_test", "mlp", "nonsymplectic", seed=420)

    trainer = FourPhaseTrainer(
        model=model,
        integrator=integrator,
        ckpt_manager=mgr,
        config=TrainerConfig(dt=0.05, phase1=Phase1Config(max_epochs=2)),
        s_deriv=torch.ones(4, dtype=torch.float64),
        s_state=torch.ones(4, dtype=torch.float64),
    )

    res = trainer.fit(bad_loader, bad_loader, dummy_roll, dummy_roll, z)
    assert res["status"] == "diverged_training"
    assert mgr.read_status()["status"] == "diverged_training"

def test_trainer_verbose_telemetry_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify verbose=True prints phase banners, div=count/total (pct%), expansion, and pruning."""
    seed_everything(69)
    deriv_tr, deriv_va, roll_tr, roll_va, z_val_prune = _make_synthetic_harmonic_loaders(
        dt=0.05, horizon=4
    )
    model = build_model("cheb_kan", "symplectic", in_dim=4, config={"hidden_dims": [6], "degree": 2})
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    mgr = RunCheckpointManager(tmp_path, "harmonic_verbose", "cheb_kan", "symplectic", seed=69)

    cfg = TrainerConfig(
        dt=0.05,
        phase1=Phase1Config(max_epochs=1, patience=1, lr=5e-3),
        phase2=Phase2Config(
            max_epochs=2,
            max_epochs_per_res=1,
            stall_patience=1,
            min_jump_improvement=-1.0,
            resolution_schedule=(4,),
            lr=5e-3,
        ),
        phase3=Phase3Config(
            total_epochs=2,
            stage1_end_epoch=1,
            stage1_horizon=2,
            stage2_horizon=4,
            val_horizon=4,
            lr=2e-3,
            t_0=1,
            t_mult=1,
            trough_epochs=(1, 2),
        ),
        phase4=Phase4Config(
            max_rounds=1,
            epochs_per_round=1,
            prune_fraction=0.15,
            max_degradation_ratio=100.0,
            lr=1e-3,
        ),
    )

    trainer = FourPhaseTrainer(
        model=model,
        integrator=integrator,
        ckpt_manager=mgr,
        config=cfg,
        s_deriv=torch.ones(4, dtype=torch.float64),
        s_state=torch.ones(4, dtype=torch.float64),
        energy_fn=_harmonic_energy,
        verbose=True,
    )

    summary = trainer.fit(deriv_tr, deriv_va, roll_tr, roll_va, z_val_prune)
    assert summary["status"] == "completed"

    out = capsys.readouterr().out
    assert "=== Phase 1: Gradient Anchor" in out
    assert "=== Phase 2: Basis Resolution" in out
    assert "[P2 EXPAND] Basis resolution 2 -> 4" in out
    assert "=== Phase 3: Rollout Regime" in out
    assert "=== Phase 4: Iterative Pruning" in out
    assert "[P4 PRUNE] Round 1/1:" in out
    assert "div=0/2 (0.0%)" in out
    assert "=== Completed Run:" in out


def test_trainer_verbose_red_abort_banner(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify verbose=True prints [RED ABORT] with exact diverged count and percentage."""
    seed_everything(420)
    z = torch.randn((8, 4), dtype=torch.float64)
    dz_nan = torch.full((8, 4), float("nan"), dtype=torch.float64)
    bad_loader = DataLoader(TensorDataset(z, dz_nan), batch_size=4)
    dummy_roll = DataLoader(TensorDataset(torch.randn((4, 3, 4), dtype=torch.float64)), batch_size=4)

    model = build_model("mlp", "nonsymplectic", in_dim=4, config={"hidden_dim": 8, "num_hidden_layers": 2})
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    mgr = RunCheckpointManager(tmp_path, "harmonic_abort", "mlp", "nonsymplectic", seed=420)

    trainer = FourPhaseTrainer(
        model=model,
        integrator=integrator,
        ckpt_manager=mgr,
        config=TrainerConfig(dt=0.05, phase1=Phase1Config(max_epochs=1)),
        s_deriv=torch.ones(4, dtype=torch.float64),
        s_state=torch.ones(4, dtype=torch.float64),
        verbose=True,
    )

    res = trainer.fit(bad_loader, bad_loader, dummy_roll, dummy_roll, z)
    assert res["status"] == "diverged_training"

    out = capsys.readouterr().out
    assert "[RED ABORT]" in out
    assert "2/2 (100.0%)" in out