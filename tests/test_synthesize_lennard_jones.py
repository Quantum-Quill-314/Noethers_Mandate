"""Unit and end-to-end tests for scripts/Lennard_Jones/synthesize_lennard_jones.py."""

from __future__ import annotations

import sys
import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
import yaml


def _load_synth_module() -> ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Lennard_Jones"
        / "synthesize_lennard_jones.py"
    )
    script_dir = str(script_path.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    spec = importlib.util.spec_from_file_location("synthesize_lennard_jones", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["synthesize_lennard_jones"] = mod
    spec.loader.exec_module(mod)
    return mod


synth_mod = _load_synth_module()


def test_stratify_and_assign_splits_exact_balance_and_disjointness() -> None:
    """Stratifier must produce exact 1/3 stratum balance, zero overlap, and determinism."""
    rng = np.random.default_rng(123)
    ftles = rng.uniform(0.5, 2.5, size=60)
    ftles[5] = np.nan  # Must be ignored cleanly
    splits_cfg = {"calib": 6, "train": 18, "val": 6, "test": 6}

    a1, q33_1, q67_1 = synth_mod.stratify_and_assign_splits(ftles, splits_cfg, seed=69)
    a2, q33_2, q67_2 = synth_mod.stratify_and_assign_splits(ftles, splits_cfg, seed=69)

    assert q33_1 == q33_2 and q67_1 == q67_2
    assert a1 == a2

    seen_pool_indices: set[int] = set()
    for split_name, expected_n in splits_cfg.items():
        items = a1[split_name]
        assert len(items) == expected_n
        strata_counts = [0, 0, 0]
        for p_idx, s_id in items:
            assert p_idx not in seen_pool_indices
            assert np.isfinite(ftles[p_idx])
            seen_pool_indices.add(p_idx)
            strata_counts[s_id] += 1
        assert strata_counts == [expected_n // 3] * 3


def test_stratify_rejects_insufficient_pool_or_bad_split() -> None:
    ftles = np.linspace(0.5, 2.0, 12)
    with pytest.raises(ValueError, match="divisible by 3"):
        synth_mod.stratify_and_assign_splits(
            ftles, {"calib": 4, "train": 3, "val": 3, "test": 3}, seed=69
        )
    with pytest.raises(ValueError, match="Increase candidate_pool_size"):
        synth_mod.stratify_and_assign_splits(
            ftles, {"calib": 3, "train": 9, "val": 3, "test": 3}, seed=69
        )


def test_synthesize_refuses_non_frozen_config(tmp_path: Path) -> None:
    cfg = {"system": "lennard_jones", "status": "candidate"}
    cfg_path = tmp_path / "cand.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-frozen"):
        synth_mod.synthesize_dataset(cfg_path, tmp_path / "out", workers=1)


def test_synthesize_dataset_end_to_end_mini(tmp_path: Path) -> None:
    """Full two-stage parallel synthesis must produce valid, balanced, float64 HDF5 splits."""
    cfg = {
        "system": "lennard_jones",
        "status": "frozen",
        "physics": {
            "n_particles": 10,
            "mass": 1.0,
            "epsilon": 1.0,
            "sigma": 1.0,
            "l_box": 6.0,
            "r_on": 2.0,
            "r_c": 2.5,
            "r_sep": 1.0,
        },
        "integrator": {
            "dt": 0.00025,
            "tol": 1e-12,
            "max_fp_iters": 30,
            "max_newton_iters": 20,
        },
        "sampling": {
            "data_seed": 69,
            "temp_min": 0.25,
            "temp_max": 1.0,
            "equil_time": 0.0025,
            "candidate_pool_size": 18,
            "ftle_horizon": 0.0025,
            "ftle_eps": 1e-8,
            "splits": {"calib": 3, "train": 6, "val": 3, "test": 3},
        },
        "horizon": {
            "characteristic_lyapunov_time": 0.5934,
            "T_eval": 0.002,
            "eval_steps": 8,
        },
    }
    cfg_path = tmp_path / "lj_frozen.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "data_lj"

    res = synth_mod.synthesize_dataset(
        cfg_path=cfg_path,
        out_dir=out_dir,
        workers=2,
        chunk_size=3,
    )

    assert res["global_max_e_drift"] < 1e-10
    assert res["global_max_p_drift"] < 1e-12

    # Verify all 4 HDF5 files
    for split_name, n_expected in cfg["sampling"]["splits"].items():
        h5_path = out_dir / f"{split_name}.h5"
        assert h5_path.exists()
        with h5py.File(h5_path, "r") as f:
            assert f.attrs["system"] == "lennard_jones"
            assert f.attrs["split"] == split_name
            assert int(f.attrs["eval_steps"]) == 8
            traj = f["trajectories"][:]
            assert traj.shape == (n_expected, 9, 60)
            assert traj.dtype == np.float64
            assert np.all(np.isfinite(traj))
            strata = f["stratum"][:]
            assert [int(np.sum(strata == s)) for s in range(3)] == [n_expected // 3] * 3

    # Verify manifest.csv
    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.exists()
    with manifest_path.open("r", encoding="utf-8") as mf:
        rows = list(csv.DictReader(mf))
    assert len(rows) == 15
    assert all(float(r["max_rel_energy_drift"]) < 1e-10 for r in rows)
    assert all(float(r["max_mom_drift"]) < 1e-12 for r in rows)