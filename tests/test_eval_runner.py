"""End-to-end smoke test for the Grand Autopsy runner (Phase 3 + Phase 4 Pareto)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from noethers_mandate.eval.runner import evaluate_run
from noethers_mandate.models import build_model
from noethers_mandate.training.checkpoints import RunCheckpointManager


def test_evaluate_run_end_to_end(tmp_path: Path) -> None:
    """Verify full Phase 3 + Phase 4 Pareto evaluation writes valid HDF5, JSON, and CSV."""
    eval_cfg = {
        "status": "frozen",
        "seeds": {"eval_seed": 69, "bootstrap_seed": 420, "bootstrap_resamples": 100},
        "rollout": {"eval_chunk_size": 2, "overflow_bound": 1.0e5, "run_half_step_check": True},
        "residuals": {"residual_samples_per_traj": 5},
        "predictability": {"tau": 0.1, "tau_sensitivity": [0.01, 0.1, 0.5]},
        "wasserstein": {"method": "sliced_wasserstein", "projection_sampling": "lhs", "num_projections": 32, "max_samples": 100},
        "latency": {"batch_size": 2, "warmup_steps": 2, "timed_steps": 3},
        "symplectic": {"samples_per_traj": 4},
    }
    eval_cfg_path = tmp_path / "eval.yaml"
    eval_cfg_path.write_text(yaml.safe_dump(eval_cfg), encoding="utf-8")

    # Tiny synthetic test.h5 (3 trajectories, 10 steps, 4D Hénon-Heiles)
    data_dir = tmp_path / "data" / "henon_heiles"
    data_dir.mkdir(parents=True)
    traj = np.zeros((3, 11, 4), dtype=np.float64)
    traj[:, :, 0] = np.linspace(-0.2, 0.2, 11)
    traj[:, :, 2] = 0.2
    with h5py.File(data_dir / "test.h5", "w") as fh:
        fh.create_dataset("trajectories", data=traj)
        fh.create_dataset("stratum_ids", data=np.array([0, 1, 2], dtype=np.int64))

    # Tiny run folder with meta.json, phase3_best.pt, and phase4_round1_best.pt
    runs_root = tmp_path / "runs"
    ckpt_mgr = RunCheckpointManager(runs_root, "henon_heiles", "mlp", "symplectic", 69)
    mean = torch.zeros(4, dtype=torch.float64)
    scale = torch.ones(4, dtype=torch.float64)
    model = build_model("mlp", "symplectic", in_dim=4, config={"hidden_dim": 8, "num_hidden_layers": 2}, mean=mean, scale=scale)

    sys_cfg = {
        "system": "henon_heiles",
        "physics": {"lam": 1.0, "boundary_eps": 1e-12},
        "integrator": {"dt": 0.01, "tol": 1e-12, "max_fp_iters": 30, "max_newton_iters": 20},
        "horizon": {"characteristic_lyapunov_time": 24.3126, "T_eval": 0.1, "eval_steps": 10},
    }
    ckpt_mgr.write_meta(
        model=model, s_deriv=scale, s_state=scale, backward_mode="ift",
        param_ceiling=1000, system_config=sys_cfg, characteristic_lyapunov_time=24.3126,
    )
    ckpt_mgr.save_best_checkpoint("phase3_best.pt", model, phase=3, epoch=70)
    model.apply_pruning_step(0.2)
    ckpt_mgr.save_best_checkpoint("phase4_round1_best.pt", model, phase=4, epoch=15)

    eval_root = tmp_path / "evaluations"
    summary = evaluate_run(
        run_dir=ckpt_mgr.run_dir,
        eval_cfg_path=eval_cfg_path,
        data_dir=data_dir,
        eval_root=eval_root,
        device="cpu",
        verbose=False,
    )

    out_dir = eval_root / "henon_heiles" / "mlp_symplectic" / "seed_69"
    assert (out_dir / "phase3" / "eval_summary.json").is_file()
    assert (out_dir / "phase3" / "eval_series.h5").is_file()
    assert (out_dir / "phase4_pareto" / "round_1_eval_summary.json").is_file()
    assert (out_dir / "phase4_pareto" / "pareto_curve.csv").is_file()

    loaded = json.loads((out_dir / "phase3" / "eval_summary.json").read_text(encoding="utf-8"))
    assert loaded["active_params"] == summary["active_params"]
    assert "half_step_check" in loaded and "true_energy_drift" in loaded["half_step_check"]

    with (out_dir / "phase4_pareto" / "pareto_curve.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert int(rows[0]["round"]) == 0
    assert int(rows[1]["round"]) == 1
    assert int(rows[1]["active_params"]) < int(rows[0]["active_params"])