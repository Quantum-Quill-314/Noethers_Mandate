"""Unit tests for universe-agnostic evaluation metrics (Metrics 3–8)."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.eval.metrics import (
    benchmark_step_latency,
    compute_conservation_residuals,
    compute_energy_metrics,
    compute_noether_momentum_metrics,
    compute_sliced_wasserstein,
    compute_symplectic_defect,
    compute_trajectory_fidelity,
)
from noethers_mandate.eval.rollout import evaluate_rollout
from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.systems.henon_heiles import HenonHeiles


def _make_oracle_pair() -> tuple[HenonHeiles, torch.Tensor, torch.Tensor, ImplicitMidpointIntegrator]:
    sys = HenonHeiles()
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="ift"))
    s_state = torch.ones(sys.dim, dtype=torch.float64)
    z0 = torch.tensor(
        [
            [0.1, 0.2, 0.15, -0.1],
            [-0.15, 0.1, 0.1, 0.2],
            [0.05, -0.1, 0.2, 0.05],
        ],
        dtype=torch.float64,
    )
    res = evaluate_rollout(
        z0=z0, dt=0.01, eval_steps=40, f=sys.vector_field,
        integrator=integrator, s_state=s_state, verbose=False,
    )
    return sys, res.trajectories, res.valid_steps, integrator


def test_energy_and_poisson_residuals_on_oracle() -> None:
    """Analytical Oracle must yield near-zero Poisson residual and bounded energy drift."""
    sys, traj, valid_steps, _ = _make_oracle_pair()
    strata = torch.tensor([0, 1, 2], dtype=torch.int64)

    e_out = compute_energy_metrics(sys, traj, valid_steps, strata=strata)
    assert e_out["scalars"]["true_energy_drift"]["max"] < 1e-4
    assert "low" in e_out["scalars"]["true_energy_drift"]["per_stratum"]

    res = compute_conservation_residuals(sys, traj, sys.vector_field, samples_per_traj=10)
    assert res["poisson_energy_residual_max"] < 1e-14


def test_noether_momentum_skips_cleanly_on_henon_heiles() -> None:
    """Hénon-Heiles has no secondary Noether invariants -> empty payload."""
    sys, traj, valid_steps, _ = _make_oracle_pair()
    out = compute_noether_momentum_metrics(sys, traj, valid_steps)
    assert out == {"scalars": {}, "arrays": {}}


def test_trajectory_fidelity_and_sensitivity_sweep() -> None:
    """Identical trajectories must be 100% right-censored at T_eval across all taus."""
    sys, traj, valid_steps, _ = _make_oracle_pair()
    s_state = torch.ones(sys.dim, dtype=torch.float64)
    out = compute_trajectory_fidelity(
        system=sys, z_pred=traj, z_gt=traj, s_state=s_state,
        valid_steps=valid_steps, dt=0.01, t_lambda=24.3126,
        tau=0.1, tau_sensitivity=(0.01, 0.1, 0.5),
    )
    assert out["scalars"]["rms_error"]["max"] == pytest.approx(0.0, abs=1e-14)
    assert out["scalars"]["predictability_horizon"]["right_censored_frac"] == pytest.approx(1.0)
    assert set(out["scalars"]["predictability_horizon_sensitivity"].keys()) == {"0.01", "0.1", "0.5"}


def test_sliced_wasserstein_zero_on_identical_and_deterministic() -> None:
    """Gaussian-mapped LHS Sliced Wasserstein must be 0 on identical clouds and bitwise seeded."""
    _, traj, valid_steps, _ = _make_oracle_pair()
    mean = torch.zeros(4, dtype=torch.float64)
    scale = torch.ones(4, dtype=torch.float64)

    sw_zero = compute_sliced_wasserstein(
        traj, traj, mean, scale, valid_steps, num_projections=64, max_samples=100, eval_seed=69
    )
    assert sw_zero == pytest.approx(0.0, abs=1e-14)

    shifted = traj + 0.5
    sw1 = compute_sliced_wasserstein(
        shifted, traj, mean, scale, valid_steps, num_projections=64, max_samples=100, eval_seed=69
    )
    sw2 = compute_sliced_wasserstein(
        shifted, traj, mean, scale, valid_steps, num_projections=64, max_samples=100, eval_seed=69
    )
    assert sw1 > 0.1
    assert sw1 == pytest.approx(sw2, rel=0.0, abs=1e-15)


def test_symplectic_defect_near_zero_on_oracle_and_positive_on_damped() -> None:
    """Oracle + Implicit Midpoint must have ~1e-12 defect; damped field must violate symplecticity."""
    sys, traj, valid_steps, integrator = _make_oracle_pair()
    s_state = torch.ones(sys.dim, dtype=torch.float64)

    oracle_def = compute_symplectic_defect(
        sys, traj, valid_steps, dt=0.01, f=sys.vector_field,
        integrator=integrator, s_state=s_state, samples_per_traj=5,
    )
    assert oracle_def["scalars"]["symplectic_defect_rel_max"] < 1e-10

    # Damped non-Hamiltonian field: dz/dt = f_true(z) - 0.5 * z
    damped_def = compute_symplectic_defect(
        sys, traj, valid_steps, dt=0.01, f=lambda z: sys.vector_field(z) - 0.5 * z,
        integrator=integrator, s_state=s_state, samples_per_traj=5,
    )
    assert damped_def["scalars"]["symplectic_defect_rel_mean"] > 1e-3


def test_latency_benchmark_runs_cleanly() -> None:
    """Metric 7 latency helper must return positive mean_ms and valid metadata."""
    sys, traj, _, integrator = _make_oracle_pair()
    s_state = torch.ones(sys.dim, dtype=torch.float64)
    lat = benchmark_step_latency(
        traj[:, 0, :], dt=0.01, f=sys.vector_field, integrator=integrator,
        s_state=s_state, batch_size=3, warmup_steps=2, timed_steps=5,
    )
    assert lat["mean_ms"] > 0.0
    assert lat["batch_size"] == 3