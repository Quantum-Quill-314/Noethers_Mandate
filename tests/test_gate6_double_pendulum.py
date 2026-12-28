"""Unit and end-to-end tests for Double Pendulum Gate 6 synthesis, audit, and Oracle ref_check."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
import yaml


def _load_script(name: str) -> ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Double_Pendulum"
        / f"{name}.py"
    )
    script_dir = str(script_path.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


synth_mod = _load_script("synthesize_double_pendulum")
audit_mod = _load_script("audit_double_pendulum")
ref_mod = _load_script("build_ref_check_double_pendulum")


def _make_mini_dataset(tmp_path: Path) -> tuple[Path, Path]:
    cfg = {
        "system": "double_pendulum",
        "status": "frozen",
        "physics": {"m1": 3.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 10.0},
        "integrator": {"dt": 0.00075, "tol": 1e-12, "max_fp_iters": 30, "max_newton_iters": 20},
        "sampling": {
            "data_seed": 69,
            "energy_min": 5.0,
            "energy_max": 110.0,
            "candidate_pool_size": 18,
            "ftle_horizon": 0.015,
            "ftle_eps": 1e-8,
            "splits": {"calib": 3, "train": 6, "val": 3, "test": 3},
        },
        "horizon": {
            "characteristic_lyapunov_time": 0.9330,
            "T_eval": 0.006,
            "eval_steps": 8,
        },
    }
    cfg_path = tmp_path / "dp_frozen.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "data_dp"
    synth_mod.synthesize_dataset(cfg_path=cfg_path, out_dir=out_dir, workers=2, chunk_size=3)
    return cfg_path, out_dir


def test_stratify_and_assign_splits_balance_and_guards() -> None:
    rng = np.random.default_rng(69)
    ftles = rng.uniform(-0.1, 2.0, size=60)
    ftles[4] = np.nan
    splits_cfg = {"calib": 6, "train": 18, "val": 6, "test": 6}

    a1, q33_1, q67_1 = synth_mod.stratify_and_assign_splits(ftles, splits_cfg, seed=69)
    a2, q33_2, q67_2 = synth_mod.stratify_and_assign_splits(ftles, splits_cfg, seed=69)
    assert q33_1 == q33_2 and q67_1 == q67_2 and a1 == a2

    seen: set[int] = set()
    for split_name, expected_n in splits_cfg.items():
        items = a1[split_name]
        assert len(items) == expected_n
        counts = [0, 0, 0]
        for p_idx, s_id in items:
            assert p_idx not in seen and np.isfinite(ftles[p_idx])
            seen.add(p_idx)
            counts[s_id] += 1
        assert counts == [expected_n // 3] * 3

    with pytest.raises(ValueError, match="divisible by 3"):
        synth_mod.stratify_and_assign_splits(
            ftles, {"calib": 4, "train": 3, "val": 3, "test": 3}, seed=69
        )


def test_synthesize_refuses_non_frozen_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cand.yaml"
    cfg_path.write_text(yaml.safe_dump({"system": "double_pendulum", "status": "candidate"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-frozen"):
        synth_mod.synthesize_dataset(cfg_path, tmp_path / "out", workers=1)


def test_gate6_end_to_end_synthesis_audit_and_oracle(tmp_path: Path) -> None:
    cfg_path, data_dir = _make_mini_dataset(tmp_path)

    # 1. Verify HDF5 schema (including stratum_ids for eval/runner.py) and manifest.csv
    with h5py.File(data_dir / "test.h5", "r") as f:
        assert f.attrs["system"] == "double_pendulum"
        assert "stratum_ids" in f and "completed_mask" in f
        assert f["trajectories"].shape == (3, 9, 4)
        assert f["trajectories"].dtype == np.float64

    with (data_dir / "manifest.csv").open("r", encoding="utf-8") as mf:
        rows = list(csv.DictReader(mf))
    assert len(rows) == 15
    assert all(float(r["max_rel_energy_drift"]) < 1e-10 for r in rows)

    # 2. Integrity audit must pass
    assert audit_mod.run_audit(cfg_path, data_dir, chunk_size=3) is True

    # 3. Oracle ref_check.json must pass with zero divergences
    ref = ref_mod.build_ref_check(cfg_path, data_dir, chunk_size=3, device_arg="cpu")
    loaded = json.loads((data_dir / "ref_check.json").read_text(encoding="utf-8"))
    assert loaded["system"] == "double_pendulum"
    assert loaded["oracle_midpoint_baseline"]["diverged_trajectories"] == 0
    assert loaded["oracle_midpoint_baseline"]["max_rel_energy_drift"] < 1e-4
    assert set(loaded["oracle_midpoint_baseline"]["per_stratum"].keys()) == {"low", "mid", "high"}
    assert ref["glrk4_reference_check"]["test_split_floor"]["max_rel_energy_drift"] < 1e-10


def test_audit_detects_cross_split_leak(tmp_path: Path) -> None:
    cfg_path, data_dir = _make_mini_dataset(tmp_path)
    with h5py.File(data_dir / "calib.h5", "r") as f_cal:
        leaked_ic = f_cal["trajectories"][0, 0, :].copy()
    with h5py.File(data_dir / "val.h5", "r+") as f_val:
        f_val["trajectories"][0, 0, :] = leaked_ic
    assert audit_mod.run_audit(cfg_path, data_dir, chunk_size=3) is False
