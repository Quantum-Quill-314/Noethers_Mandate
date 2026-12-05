"""Unit and smoke tests for scripts/Lennard_Jones/gate4_lennard_jones.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import yaml

from noethers_mandate.integrators.glrk4 import GLRK4Config
from noethers_mandate.systems.lennard_jones import LennardJones


def _load_gate4_module() -> ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Lennard_Jones"
        / "gate4_lennard_jones.py"
    )
    spec = importlib.util.spec_from_file_location("gate4_lennard_jones", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate4_mod = _load_gate4_module()


def test_sample_admissible_ics_contracts_and_determinism() -> None:
    """Sampler must enforce r_sep, zero COM momentum, exact target T, and determinism."""
    sys = LennardJones(n_particles=10, l_box=5.5, r_on=2.0, r_c=2.5, r_sep=1.0)
    z1 = gate4_mod.sample_admissible_ics(sys, n_trajs=6, temperature=2.0, seed=69)
    z2 = gate4_mod.sample_admissible_ics(sys, n_trajs=6, temperature=2.0, seed=69)
    z3 = gate4_mod.sample_admissible_ics(sys, n_trajs=6, temperature=2.0, seed=420)

    assert z1.shape == (6, 60) and z1.dtype == np.float64
    assert np.array_equal(z1, z2)
    assert not np.array_equal(z1, z3)

    z1_t = torch.from_numpy(z1)
    assert bool(sys.is_admissible(z1_t).all().item())

    # Exact zero total linear momentum
    p_tot = sys.secondary_invariants(z1_t)["linear_momentum"].numpy()
    assert np.allclose(p_tot, 0.0, atol=1e-13)

    # Exact kinetic temperature K = 1.5 * (N - 1) * T = 1.5 * 9 * 2.0 = 27.0
    p = z1[:, sys.dof :].reshape(6, sys.n_particles, 3)
    ke = 0.5 * np.sum(p * p, axis=(1, 2)) / sys.mass
    assert np.allclose(ke, 27.0, atol=1e-12)


def test_sample_admissible_ics_invalid_args() -> None:
    sys = LennardJones(l_box=5.5)
    with pytest.raises(ValueError):
        gate4_mod.sample_admissible_ics(sys, n_trajs=0, temperature=1.0, seed=69)
    with pytest.raises(ValueError):
        gate4_mod.sample_admissible_ics(sys, n_trajs=2, temperature=0.0, seed=69)


def test_equilibrate_ics_conserves_energy_and_momentum() -> None:
    """NVE burn-in must move particles smoothly while conserving H and P."""
    sys = LennardJones(n_particles=10, l_box=5.5, r_on=2.0, r_c=2.5)
    z_raw = gate4_mod.sample_admissible_ics(sys, n_trajs=2, temperature=1.5, seed=69)
    z_eq = gate4_mod.equilibrate_ics(
        sys, z_raw, dt=0.005, equil_time=0.05, glrk_cfg=GLRK4Config(tol=1e-12)
    )

    assert z_eq.shape == z_raw.shape and z_eq.dtype == np.float64
    assert not np.allclose(z_raw, z_eq)
    assert np.allclose(sys.hamiltonian_np(z_raw), sys.hamiltonian_np(z_eq), atol=1e-10)
    p_eq = sys.secondary_invariants(torch.from_numpy(z_eq))["linear_momentum"].numpy()
    assert np.allclose(p_eq, 0.0, atol=1e-12)


def test_run_gate4_mini_smoke(tmp_path: Path) -> None:
    """End-to-end mini Gate 4 check must pass cleanly on a short horizon."""
    cfg = {
        "system": "lennard_jones",
        "status": "candidate",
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
            "equil_time": 0.01,
        },
    }
    cfg_path = tmp_path / "lj_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res = gate4_mod.run_gate4(
        cfg_path=cfg_path,
        l_box_override=5.5,
        n_trajs=2,
        t_short=0.01,
        t_long=0.02,
    )
    assert res["passed"] is True
    assert res["diverged_dt"] == 0 and res["diverged_half"] == 0
    assert float(res["max_drift_dt"]) < 1e-10
    assert float(res["max_mom_drift_dt"]) < 1e-12