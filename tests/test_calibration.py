"""Unit and end-to-end tests for scripts/run_calibration.py (Stages A, B, and C)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
import torch

from noethers_mandate.models import build_model


def _load_calibration_module() -> ModuleType:
    """Import scripts/run_calibration.py cleanly without requiring scripts/ on sys.path."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_calibration.py"
    spec = importlib.util.spec_from_file_location("run_calibration", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


calib_mod = _load_calibration_module()


def _write_synthetic_calib_h5(path: Path, n_traj: int = 20, steps: int = 10, dim: int = 4) -> Path:
    """Write a small synthetic harmonic-oscillator calib.h5 in strict float64."""
    rng = np.random.default_rng(69)
    z = rng.normal(0.0, 0.5, size=(n_traj, steps, dim)).astype(np.float64)
    # Harmonic oscillator derivatives: dq = p, dp = -q
    dz = np.concatenate([z[..., dim // 2 :], -z[..., : dim // 2]], axis=-1).astype(np.float64)

    with h5py.File(path, "w") as fh:
        fh.create_dataset("z", data=z)
        fh.create_dataset("dz", data=dz)
    return path


def test_stage_a_smoke_passes_all_10_variants(capsys: pytest.CaptureFixture[str]) -> None:
    """Stage A must pass 1 forward, 1 2nd-order backward, and 1 Implicit Midpoint step across all 10 variants."""
    calib_mod.run_stage_a(in_dim=4, dt=0.02, seed=69)
    out = capsys.readouterr().out
    assert out.count("[PASS]") == 10
    assert "=== Stage A PASSED (10/10 variants) ===" in out


def test_load_calib_h5_trajectory_split_and_errors(tmp_path: Path) -> None:
    """Verify 80/20 trajectory-level split, float64 dtypes, and strict error handling."""
    h5_path = _write_synthetic_calib_h5(tmp_path / "calib.h5", n_traj=20, steps=10, dim=4)
    z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv = calib_mod._load_calib_h5(
        h5_path, seed=69, val_frac=0.20
    )

    # 20 trajectories -> 16 train (160 states), 4 val (40 states)
    assert z_tr.shape == (160, 4) and dz_tr.shape == (160, 4)
    assert z_va.shape == (40, 4) and dz_va.shape == (40, 4)
    assert all(t.dtype == torch.float64 for t in (z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv))
    assert bool((scale > 0.0).all()) and bool((s_deriv > 0.0).all())

    # Deterministic split given identical seed
    z_tr2, _, z_va2, _, _, _, _ = calib_mod._load_calib_h5(h5_path, seed=69, val_frac=0.20)
    assert torch.equal(z_tr, z_tr2) and torch.equal(z_va, z_va2)

    # Missing file & bad schema guards
    with pytest.raises(FileNotFoundError):
        calib_mod._load_calib_h5(tmp_path / "missing.h5", seed=69)

    bad_h5 = tmp_path / "bad.h5"
    with h5py.File(bad_h5, "w") as fh:
        fh.create_dataset("wrong_key", data=np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(KeyError):
        calib_mod._load_calib_h5(bad_h5, seed=69)


@pytest.mark.parametrize("arch", ["bspline_kan", "cheb_kan", "fourier_kan", "wav_kan"])
@pytest.mark.parametrize("depth", [2, 3])
def test_solve_kan_width_respects_param_ceiling(arch: str, depth: int) -> None:
    """Auto-sized KAN width must stay <= param_ceiling while width+1 exceeds it."""
    ceiling = 4_000
    hidden_dims, max_res, n_params = calib_mod._solve_kan_width_for_ceiling(
        arch=arch, depth=depth, in_dim=4, param_ceiling=ceiling
    )
    assert len(hidden_dims) == depth
    assert 0 < n_params <= ceiling

    # Verify the next width up strictly breaches the ceiling
    res_key, _ = calib_mod._STAGE_C_MAX_RES[arch]
    next_dims = [hidden_dims[0] + 1] * depth
    m_next = build_model(arch, "symplectic", in_dim=4, config={"hidden_dims": next_dims, res_key: max_res})
    assert m_next.engine.count_allocated_params() > ceiling


def test_stage_b_subset_end_to_end(tmp_path: Path) -> None:
    """Stage B must run only the requested --subset and write a valid CSV."""
    h5_path = _write_synthetic_calib_h5(tmp_path / "calib.h5", n_traj=10, steps=6, dim=4)
    out_csv = tmp_path / "stage_b_test.csv"

    args = argparse.Namespace(
        system="henon_heiles",
        calib_h5=str(h5_path),
        seed=69,
        epochs=2,
        subset="2x8,3x8",
        out_csv=str(out_csv),
    )
    calib_mod.run_stage_b(args)

    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 2
    assert [(int(r["depth"]), int(r["width"])) for r in rows] == [(2, 8), (3, 8)]
    for r in rows:
        assert r["status"] == "ok"
        assert float(r["best_val_mse"]) >= 0.0 and np.isfinite(float(r["best_val_mse"]))
        assert int(r["params"]) > 0


def test_stage_c_subset_end_to_end_and_ceiling_guard(tmp_path: Path) -> None:
    """Stage C must enforce --param-ceiling, run only --subset, and write a valid CSV."""
    h5_path = _write_synthetic_calib_h5(tmp_path / "calib.h5", n_traj=10, steps=6, dim=4)
    out_csv = tmp_path / "stage_c_test.csv"

    # Missing param_ceiling must raise ValueError
    bad_args = argparse.Namespace(
        system="henon_heiles",
        calib_h5=str(h5_path),
        seed=69,
        epochs=2,
        subset="cheb_kan:2",
        param_ceiling=None,
        out_csv=str(out_csv),
    )
    with pytest.raises(ValueError):
        calib_mod.run_stage_c(bad_args)

    args = argparse.Namespace(
        system="henon_heiles",
        calib_h5=str(h5_path),
        seed=69,
        epochs=2,
        subset="cheb_kan:2,fourier_kan:2",
        param_ceiling=1_500,
        out_csv=str(out_csv),
    )
    calib_mod.run_stage_c(args)

    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 2
    assert [r["arch"] for r in rows] == ["cheb_kan", "fourier_kan"]
    for r in rows:
        assert r["status"] == "ok"
        assert int(r["params"]) <= 1_500
        assert np.isfinite(float(r["best_val_mse"]))

def test_load_calib_h5_stride_and_guard(tmp_path: Path) -> None:
    """Verify temporal striding reduces state count cleanly and rejects stride < 1."""
    h5_path = _write_synthetic_calib_h5(tmp_path / "calib.h5", n_traj=20, steps=10, dim=4)
    z_tr, dz_tr, z_va, dz_va, _, _, _ = calib_mod._load_calib_h5(
        h5_path, seed=69, val_frac=0.20, stride=5
    )

    # 10 steps with stride=5 -> 2 steps/traj -> 16*2=32 train states, 4*2=8 val states
    assert z_tr.shape == (32, 4) and dz_tr.shape == (32, 4)
    assert z_va.shape == (8, 4) and dz_va.shape == (8, 4)

    with pytest.raises(ValueError):
        calib_mod._load_calib_h5(h5_path, seed=69, stride=0)

def test_load_calib_h5_stratified_split(tmp_path: Path) -> None:
    """When stratum_ids is present, _load_calib_h5 must split each stratum exactly 80/20."""
    h5_path = tmp_path / "calib_strat.h5"
    # 30 trajectories: 10 per stratum (0, 1, 2), tagged via z[..., 0] = stratum_id
    steps, dim = 4, 4
    stratum_ids = np.repeat(np.array([0, 1, 2], dtype=np.int64), 10)
    z = np.zeros((30, steps, dim), dtype=np.float64)
    z[:, :, 0] = stratum_ids[:, None]
    dz = np.ones_like(z)

    with h5py.File(h5_path, "w") as fh:
        fh.create_dataset("z", data=z)
        fh.create_dataset("dz", data=dz)
        fh.create_dataset("stratum_ids", data=stratum_ids)

    z_tr, _, z_va, _, _, _, _ = calib_mod._load_calib_h5(h5_path, seed=69, val_frac=0.20)

    # Exact 8 train (32 states) and 2 val (8 states) per stratum
    tr_counts = dict(zip(*np.unique(z_tr[:, 0].numpy().astype(int), return_counts=True)))
    va_counts = dict(zip(*np.unique(z_va[:, 0].numpy().astype(int), return_counts=True)))
    assert tr_counts == {0: 8 * steps, 1: 8 * steps, 2: 8 * steps}
    assert va_counts == {0: 2 * steps, 1: 2 * steps, 2: 2 * steps}

def test_resolve_device_and_phase1_device_arg() -> None:
    """Verify _resolve_device handles explicit cpu/auto and _train_phase1_calib accepts device."""
    assert calib_mod._resolve_device("cpu") == torch.device("cpu")
    auto_dev = calib_mod._resolve_device("auto")
    assert auto_dev.type in ("cpu", "cuda")

    model = calib_mod.build_model(
        "mlp", "symplectic", in_dim=4, config={"hidden_dim": 8, "num_hidden_layers": 2}
    )
    z = torch.randn((16, 4), dtype=torch.float64)
    dz = torch.randn((16, 4), dtype=torch.float64)
    s_deriv = torch.ones(4, dtype=torch.float64)

    val_mse, best_ep, _, status = calib_mod._train_phase1_calib(
        model, z, dz, z, dz, s_deriv, seed=69, max_epochs=1, batch_size=8, verbose=False, device=torch.device("cpu")
    )
    assert status == "ok" and best_ep == 1 and np.isfinite(val_mse)