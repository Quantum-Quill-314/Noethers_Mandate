"""End-to-end tests for Lennard-Jones Gate 6 audit and ref_check.json Oracle builder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import yaml


def _load_script(name: str) -> ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Lennard_Jones"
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


synth_mod = _load_script("synthesize_lennard_jones")
audit_mod = _load_script("audit_lennard_jones")
ref_mod = _load_script("build_ref_check_lennard_jones")


def _make_mini_dataset(tmp_path: Path) -> tuple[Path, Path]:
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
    synth_mod.synthesize_dataset(cfg_path=cfg_path, out_dir=out_dir, workers=2, chunk_size=3)
    return cfg_path, out_dir


def test_audit_and_ref_check_pass_on_clean_dataset(tmp_path: Path) -> None:
    cfg_path, data_dir = _make_mini_dataset(tmp_path)

    # 1. Audit must pass cleanly
    assert audit_mod.run_audit(cfg_path, data_dir, chunk_size=3) is True

    # 2. Oracle ref_check.json must run cleanly and conserve energy & momentum
    ref = ref_mod.build_ref_check(cfg_path, data_dir, chunk_size=3, device_arg="cpu")
    out_json = data_dir / "ref_check.json"
    assert out_json.exists()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["system"] == "lennard_jones"
    assert loaded["oracle_midpoint_baseline"]["diverged_trajectories"] == 0
    assert loaded["oracle_midpoint_baseline"]["max_rel_energy_drift"] < 1e-5
    assert loaded["oracle_midpoint_baseline"]["max_mom_drift"] < 1e-11
    assert set(loaded["oracle_midpoint_baseline"]["per_stratum"].keys()) == {"low", "mid", "high"}
    assert ref["glrk4_reference_check"]["test_split_floor"]["max_rel_energy_drift"] < 1e-10


def test_audit_detects_cross_split_leak(tmp_path: Path) -> None:
    cfg_path, data_dir = _make_mini_dataset(tmp_path)

    # Inject a duplicate IC from calib.h5 into val.h5
    with h5py.File(data_dir / "calib.h5", "r") as f_cal:
        leaked_ic = f_cal["trajectories"][0, 0, :].copy()
    with h5py.File(data_dir / "val.h5", "r+") as f_val:
        f_val["trajectories"][0, 0, :] = leaked_ic

    assert audit_mod.run_audit(cfg_path, data_dir, chunk_size=3) is False