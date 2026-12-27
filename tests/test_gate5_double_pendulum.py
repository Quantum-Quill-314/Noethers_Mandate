"""Fast unit and parallel smoke tests for scripts/Double_Pendulum/gate5_double_pendulum.py."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from noethers_mandate.systems import DoublePendulum

_SCRIPT_PATH = Path("scripts/Double_Pendulum/gate5_double_pendulum.py")
_CONFIG_PATH = Path("configs/double_pendulum.yaml")


def _load_gate5_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gate5_double_pendulum", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules so ProcessPoolExecutor workers can pickle/unpickle _ftle_worker
    sys.modules["gate5_double_pendulum"] = mod
    spec.loader.exec_module(mod)
    return mod


gate5_mod = _load_gate5_module()


def test_build_lhs_pool_exact_energy_coverage_and_determinism() -> None:
    """LHS pool must hit [e_min, e_max], stay finite/admissible, and be bitwise deterministic."""
    sys_obj = DoublePendulum()
    e_min, e_max = 5.0, 110.0

    p1 = gate5_mod.build_lhs_pool(sys_obj, pool_size=64, e_min=e_min, e_max=e_max, seed=69)
    p2 = gate5_mod.build_lhs_pool(sys_obj, pool_size=64, e_min=e_min, e_max=e_max, seed=69)
    p3 = gate5_mod.build_lhs_pool(sys_obj, pool_size=64, e_min=e_min, e_max=e_max, seed=420)

    assert p1.shape == (64, 4) and p1.dtype == np.float64
    assert np.all(np.isfinite(p1))
    np.testing.assert_array_equal(p1, p2)
    assert not np.allclose(p1, p3)

    # Angles strictly inside [-pi, pi]
    assert np.all(p1[:, :2] >= -math.pi) and np.all(p1[:, :2] <= math.pi)

    # Energies strictly inside [e_min, e_max] and span both calm (<20) and double-flip (>80) regimes
    h_vals = sys_obj.hamiltonian_np(p1)
    assert np.all(h_vals >= e_min - 1e-11) and np.all(h_vals <= e_max + 1e-11)
    assert np.any(h_vals < 20.0) and np.any(h_vals > 80.0)


def test_build_lhs_pool_rejects_invalid_args() -> None:
    sys_obj = DoublePendulum()
    with pytest.raises(ValueError):
        gate5_mod.build_lhs_pool(sys_obj, pool_size=0, e_min=5.0, e_max=110.0, seed=69)
    with pytest.raises(ValueError):
        gate5_mod.build_lhs_pool(sys_obj, pool_size=10, e_min=110.0, e_max=5.0, seed=69)


def test_gate5_parallel_mini_smoke(tmp_path: Path) -> None:
    """Mini parallel Gate 5 run must produce zero divergences, ordered tertiles, and finite T_lambda."""
    cfg = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_path = tmp_path / "dp_gate5_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res = gate5_mod.run_gate5(
        cfg_path=cfg_path,
        pool_size_override=24,
        ftle_horizon_override=0.15,
        chunk_size=12,
        workers=2,
    )
    assert res["diverged_pairs"] == 0
    assert res["q33"] <= res["q50"] <= res["q67"]
    assert math.isfinite(res["t_lambda"]) and res["t_lambda"] > 0.0
    assert math.isfinite(res["final_dist_max"]) and res["final_dist_max"] > 0.0
