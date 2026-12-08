"""Unit tests for the universe-agnostic chunked evaluation rollout engine."""

from __future__ import annotations

import pytest
import torch

from noethers_mandate.eval.rollout import evaluate_rollout
from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.systems.henon_heiles import HenonHeiles


def test_chunked_oracle_rollout_matches_single_batch() -> None:
    """Chunking must produce bit-identical trajectories and 100% completion on Oracle."""
    sys = HenonHeiles()
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    s_state = torch.ones(sys.dim, dtype=torch.float64)

    z0 = torch.tensor(
        [
            [0.1, 0.2, 0.15, -0.1],
            [-0.2, 0.1, 0.05, 0.2],
            [0.0, -0.15, 0.25, 0.1],
            [0.15, 0.15, -0.1, 0.15],
            [-0.1, -0.1, 0.2, -0.2],
        ],
        dtype=torch.float64,
    )

    res_single = evaluate_rollout(
        z0=z0, dt=0.01, eval_steps=50, f=sys.vector_field,
        integrator=integrator, s_state=s_state, chunk_size=5, verbose=False,
    )
    res_chunked = evaluate_rollout(
        z0=z0, dt=0.01, eval_steps=50, f=sys.vector_field,
        integrator=integrator, s_state=s_state, chunk_size=2, verbose=False,
    )

    assert res_chunked.trajectories.shape == (5, 51, 4)
    assert res_chunked.completion_rate == pytest.approx(1.0)
    assert not bool(res_chunked.diverged_mask.any())
    assert torch.equal(res_chunked.diverge_step, torch.full((5,), -1, dtype=torch.int64))
    assert torch.equal(res_chunked.valid_steps, torch.full((5,), 51, dtype=torch.int64))
    assert torch.allclose(res_single.trajectories, res_chunked.trajectories, atol=1e-14)


def test_half_step_divisor_alignment_and_order() -> None:
    """step_divisor=2 must preserve output shape and tighten 2nd-order energy drift ~4x."""
    sys = HenonHeiles()
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    s_state = torch.ones(sys.dim, dtype=torch.float64)
    z0 = torch.tensor([[0.2, -0.1, 0.25, 0.15]], dtype=torch.float64)

    res_h = evaluate_rollout(
        z0=z0, dt=0.05, eval_steps=40, f=sys.vector_field,
        integrator=integrator, s_state=s_state, step_divisor=1, verbose=False,
    )
    res_h2 = evaluate_rollout(
        z0=z0, dt=0.05, eval_steps=40, f=sys.vector_field,
        integrator=integrator, s_state=s_state, step_divisor=2, verbose=False,
    )

    assert res_h2.trajectories.shape == res_h.trajectories.shape == (1, 41, 4)
    e0 = sys.hamiltonian(z0)[0]
    drift_h = (sys.hamiltonian(res_h.trajectories[0]) - e0).abs().max().item()
    drift_h2 = (sys.hamiltonian(res_h2.trajectories[0]) - e0).abs().max().item()
    assert drift_h2 < drift_h / 3.5


def test_overflow_and_nan_quarantine_isolates_healthy_neighbors() -> None:
    """Runaway overflow and NaN orbits must freeze cleanly without affecting neighbors."""
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    s_state = torch.ones(2, dtype=torch.float64)

    # Linear growth field: dz/dt = [z_0, 0] -> exponential blow-up for large z_0, calm for z_0=0
    def explosive_field(z: torch.Tensor) -> torch.Tensor:
        return torch.stack((10.0 * z[:, 0], torch.zeros_like(z[:, 1])), dim=1)

    z0 = torch.tensor(
        [
            [0.0, 1.0],          # Traj 0: completely healthy (stays at [0, 1])
            [50.0, 0.0],         # Traj 1: finite runaway -> crosses overflow_bound=100.0
            [float("nan"), 0.0], # Traj 2: NaN at t=0
        ],
        dtype=torch.float64,
    )

    res = evaluate_rollout(
        z0=z0, dt=0.1, eval_steps=10, f=explosive_field,
        integrator=integrator, s_state=s_state,
        chunk_size=3, overflow_bound=100.0, verbose=False,
    )

    assert res.diverged_mask.tolist() == [False, True, True]
    assert res.completion_rate == pytest.approx(1.0 / 3.0)
    assert res.diverge_step[0].item() == -1
    assert res.valid_steps[0].item() == 11
    assert res.diverge_step[1].item() == 1
    assert res.valid_steps[1].item() == 1
    assert res.diverge_step[2].item() == 0
    assert res.valid_steps[2].item() == 0
    # Healthy neighbor stayed untouched across all 11 frames
    assert torch.allclose(
        res.trajectories[0],
        torch.tensor([[0.0, 1.0]], dtype=torch.float64).expand(11, 2),
        atol=1e-14,
    )


def test_rollout_guardrails() -> None:
    """Enforce strict float64 and positive parameter contracts."""
    sys = HenonHeiles()
    integrator = ImplicitMidpointIntegrator()
    s_state = torch.ones(4, dtype=torch.float64)

    with pytest.raises(TypeError, match="float64"):
        evaluate_rollout(
            z0=torch.zeros((2, 4), dtype=torch.float32),
            dt=0.01, eval_steps=5, f=sys.vector_field,
            integrator=integrator, s_state=s_state, verbose=False,
        )

    with pytest.raises(ValueError, match="overflow_bound"):
        evaluate_rollout(
            z0=torch.zeros((2, 4), dtype=torch.float64),
            dt=0.01, eval_steps=5, f=sys.vector_field,
            integrator=integrator, s_state=s_state, overflow_bound=-1.0, verbose=False,
        )