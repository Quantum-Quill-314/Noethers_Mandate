"""Fast unit and smoke tests for scripts/Double_Pendulum/gate4_double_pendulum.py."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from noethers_mandate.systems import DoublePendulum

_SCRIPT_PATH = Path("scripts/Double_Pendulum/gate4_double_pendulum.py")
_CONFIG_PATH = Path("configs/double_pendulum.yaml")


def _load_gate4_module():
    spec = importlib.util.spec_from_file_location("gate4_double_pendulum", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_candidate_config_dt_and_schema() -> None:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["system"] == "double_pendulum"
    assert cfg["integrator"]["dt"] == pytest.approx(0.002)
    assert cfg["sampling"]["data_seed"] == 69
    assert cfg["sampling"]["energy_max"] > cfg["sampling"]["energy_min"] > 0.0


def test_sample_worst_case_orbits_exact_energy_shell_and_determinism() -> None:
    mod = _load_gate4_module()
    sys_obj = DoublePendulum()
    e_low, e_high = 99.0, 110.0

    z_a = mod.sample_worst_case_orbits(sys_obj, n_orbits=32, e_low=e_low, e_high=e_high, seed=69)
    z_b = mod.sample_worst_case_orbits(sys_obj, n_orbits=32, e_low=e_low, e_high=e_high, seed=69)
    z_c = mod.sample_worst_case_orbits(sys_obj, n_orbits=32, e_low=e_low, e_high=e_high, seed=420)

    assert z_a.shape == (32, 4)
    assert z_a.dtype == np.float64
    assert np.all(np.isfinite(z_a))
    np.testing.assert_array_equal(z_a, z_b)
    assert not np.allclose(z_a, z_c)

    # Angles strictly inside [-pi, pi]
    assert np.all(z_a[:, :2] >= -math.pi) and np.all(z_a[:, :2] <= math.pi)

    # Energies strictly inside [e_low, e_high]
    h_vals = sys_obj.hamiltonian_np(z_a)
    assert np.all(h_vals >= e_low - 1e-11) and np.all(h_vals <= e_high + 1e-11)


def test_gate4_cli_smoke_pass() -> None:
    """Fast end-to-end CLI smoke check on 4 orbits at dt=0.002."""
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--config",
            str(_CONFIG_PATH),
            "--dt",
            "0.00075",
            "--n-orbits",
            "4",
            "--t-short",
            "0.04",
            "--t-long",
            "0.08",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Gate 4 Verdict              : PASS" in proc.stdout
    assert "Diverged / Newton fallbacks : 0 /" in proc.stdout
