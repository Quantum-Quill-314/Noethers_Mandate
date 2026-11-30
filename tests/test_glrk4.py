"""Unit tests for Phase 1 of the GLRK4 integrator."""

from __future__ import annotations

import numpy as np
import pytest

from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator, glrk4_step


def harmonic_oscillator_f(z: np.ndarray) -> np.ndarray:
    """Simple harmonic oscillator vector field: dq/dt = p, dp/dt = -q."""
    q = z[:, 0]
    p = z[:, 1]
    return np.stack([p, -q], axis=1).astype(np.float64)


def test_glrk4_rejects_float32() -> None:
    """Verify strict float64 enforcement rejects float32 inputs."""
    z_f32 = np.array([[1.0, 0.0]], dtype=np.float32)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config()

    with pytest.raises(TypeError):
        glrk4_step(z_f32, 0.1, harmonic_oscillator_f, s_state, cfg)


def test_glrk4_harmonic_oscillator_energy_conservation() -> None:
    """Verify energy stays flat to ~1e-12 over 100 steps on a harmonic oscillator."""
    z = np.array([[1.0, 0.0], [0.5, -1.2]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config()
    dt = 0.1

    e0 = 0.5 * (z[:, 0] ** 2 + z[:, 1] ** 2)

    for _ in range(100):
        z, tele = glrk4_step(z, dt, harmonic_oscillator_f, s_state, cfg)
        assert not np.any(tele["diverged_mask"])
        assert np.all(tele["max_res"] < cfg.tol)

    e_final = 0.5 * (z[:, 0] ** 2 + z[:, 1] ** 2)
    assert np.max(np.abs(e_final - e0)) < 1e-11


def test_glrk4_fourth_order_convergence() -> None:
    """Verify halving dt reduces global state error by ~16x (2^4)."""
    z0 = np.array([[1.0, 0.0]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config()
    t_total = 1.0

    # Exact analytical solution at t = 1.0: q = cos(t), p = -sin(t)
    z_exact = np.array([[np.cos(t_total), -np.sin(t_total)]], dtype=np.float64)

    # Run with dt = 0.2 (5 steps)
    z_coarse = z0.copy()
    for _ in range(5):
        z_coarse, _ = glrk4_step(z_coarse, 0.2, harmonic_oscillator_f, s_state, cfg)
    err_coarse = np.max(np.abs(z_coarse - z_exact))

    # Run with dt = 0.1 (10 steps)
    z_fine = z0.copy()
    for _ in range(10):
        z_fine, _ = glrk4_step(z_fine, 0.1, harmonic_oscillator_f, s_state, cfg)
    err_fine = np.max(np.abs(z_fine - z_exact))

    ratio = err_coarse / err_fine
    assert 15.5 < ratio < 16.5, f"Expected ~16x 4th-order error drop, got {ratio:.2f}x"


def test_glrk4_non_mutation_and_nan_isolation() -> None:
    """Verify z_t is never mutated and a NaN row does not poison healthy neighbors."""
    z0 = np.array([[1.0, 0.0], [np.nan, 0.5], [0.0, 1.0]], dtype=np.float64)
    z0_snapshot = z0.copy()
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config()

    z_next, tele = glrk4_step(z0, 0.1, harmonic_oscillator_f, s_state, cfg)

    # Input array must remain untouched
    np.testing.assert_array_equal(z0, z0_snapshot)

    # Row 1 must be quarantined; rows 0 and 2 must succeed cleanly
    assert tele["diverged_mask"].tolist() == [False, True, False]
    assert np.all(np.isfinite(z_next[0]))
    assert np.all(np.isfinite(z_next[2]))


def duffing_f(z: np.ndarray) -> np.ndarray:
    """Nonlinear Duffing oscillator: H = 0.5*p^2 + 0.5*q^2 + 0.25*q^4."""
    q = z[:, 0]
    p = z[:, 1]
    return np.stack([p, -q - q**3], axis=1).astype(np.float64)


def duffing_jac(z: np.ndarray) -> np.ndarray:
    """Exact analytical Jacobian df/dz for the Duffing oscillator."""
    q = z[:, 0]
    batch_size = z.shape[0]
    jac = np.zeros((batch_size, 2, 2), dtype=np.float64)
    jac[:, 0, 1] = 1.0
    jac[:, 1, 0] = -1.0 - 3.0 * (q**2)
    return jac


def test_glrk4_newton_fallback_forced_nonlinear() -> None:
    """Force damped Newton (max_fp_iters=0) on a nonlinear oscillator and verify conservation."""
    z = np.array([[1.5, 0.0], [-0.8, 1.2]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config(max_fp_iters=0, max_newton_iters=20)
    dt = 0.001

    def energy(state: np.ndarray) -> np.ndarray:
        return 0.5 * state[:, 1] ** 2 + 0.5 * state[:, 0] ** 2 + 0.25 * state[:, 0] ** 4

    e0 = energy(z)

    for _ in range(50):
        z, tele = glrk4_step(z, dt, duffing_f, s_state, cfg, jac_fn=duffing_jac)
        assert np.all(tele["newton_used"])
        assert not np.any(tele["diverged_mask"])
        assert np.all(tele["max_res"] < cfg.tol)

    e_final = energy(z)
    assert np.max(np.abs(e_final - e0)) < 1e-11


def test_glrk4_newton_fd_matches_analytical() -> None:
    """Verify finite-difference Newton fallback matches analytical Jacobian to ~1e-12."""
    z0 = np.array([[1.8, -0.7], [-1.2, 1.5]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config(max_fp_iters=0, max_newton_iters=20)
    dt = 0.15

    z_analyt, tele_a = glrk4_step(z0, dt, duffing_f, s_state, cfg, jac_fn=duffing_jac)
    z_fd, tele_fd = glrk4_step(z0, dt, duffing_f, s_state, cfg, jac_fn=None)

    assert not np.any(tele_a["diverged_mask"])
    assert not np.any(tele_fd["diverged_mask"])
    assert np.max(np.abs(z_analyt - z_fd)) < 1e-12


def test_glrk4_newton_nan_isolation() -> None:
    """Verify a NaN row inside Newton does not corrupt healthy stalled neighbors."""
    z0 = np.array([[1.5, 0.0], [np.nan, 1.0], [-0.5, 0.9]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    cfg = GLRK4Config(max_fp_iters=0, max_newton_iters=20)

    z_next, tele = glrk4_step(z0, 0.1, duffing_f, s_state, cfg, jac_fn=duffing_jac)

    assert tele["diverged_mask"].tolist() == [False, True, False]
    assert tele["newton_used"].tolist() == [True, False, True]
    assert np.all(np.isfinite(z_next[0]))
    assert np.all(np.isfinite(z_next[2]))

def test_glrk4_integrator_rollout_shapes_and_telemetry() -> None:
    """Verify rollout buffer shape, float64 dtype, and per-trajectory telemetry stats."""
    integrator = GLRK4Integrator(GLRK4Config())
    z0 = np.array([[1.0, 0.0], [0.5, -1.2]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)

    traj, tele = integrator.rollout(z0, dt=0.05, n_steps=20, f=harmonic_oscillator_f, s_state=s_state)

    assert traj.shape == (2, 21, 2)
    assert traj.dtype == np.float64
    np.testing.assert_array_equal(traj[:, 0, :], z0)

    assert not np.any(tele["diverged_mask"])
    assert tele["diverge_step"].tolist() == [-1, -1]
    assert tele["steps_completed"].tolist() == [20, 20]
    assert np.all(tele["iters_min"] <= tele["iters_mean"])
    assert np.all(tele["iters_mean"] <= tele["iters_max"])
    assert np.all(tele["max_res"] < integrator.config.tol)


def test_glrk4_integrator_rollout_quarantines_explosive_orbit() -> None:
    """Mix a calm orbit and a finite-time blow-up orbit; verify dead-row freezing."""
    def blowup_f(z: np.ndarray) -> np.ndarray:
        # dq/dt = q^2 blows up to infinity at t* = 1 / q0
        return np.stack([z[:, 0] ** 2, np.zeros_like(z[:, 1])], axis=1).astype(np.float64)

    integrator = GLRK4Integrator(GLRK4Config(max_fp_iters=15, max_newton_iters=10))
    # Row 0: q0=0.1 (blows up at t=10.0, totally safe for t=0.5)
    # Row 1: q0=10.0 (blows up at t=0.1, explodes mid-rollout around step 2)
    z0 = np.array([[0.1, 0.0], [10.0, 0.0]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)

    traj, tele = integrator.rollout(z0, dt=0.05, n_steps=10, f=blowup_f, s_state=s_state)

    # Row 0 must finish all 10 steps cleanly; Row 1 must diverge mid-rollout
    assert tele["diverged_mask"].tolist() == [False, True]
    assert tele["diverge_step"][0] == -1
    assert tele["steps_completed"][0] == 10
    assert 1 <= tele["diverge_step"][1] <= 10

    # Row 1 must remain frozen at its last healthy state after its diverge_step
    d_step = int(tele["diverge_step"][1])
    frozen_state = traj[1, d_step - 1, :]
    for t in range(d_step, 11):
        np.testing.assert_array_equal(traj[1, t, :], frozen_state)

def test_glrk4_time_reversibility() -> None:
    """Verify exact time-reversibility: forward +dt then backward -dt returns to z0."""
    integrator = GLRK4Integrator(GLRK4Config())
    z0 = np.array([[1.2, -0.4], [-0.9, 1.1]], dtype=np.float64)
    s_state = np.array([1.0, 1.0], dtype=np.float64)
    dt = 0.05
    n_steps = 25

    # Forward rollout (+dt)
    traj_fwd, tele_fwd = integrator.rollout(
        z0, dt=dt, n_steps=n_steps, f=duffing_f, s_state=s_state, jac_fn=duffing_jac
    )
    assert not np.any(tele_fwd["diverged_mask"])

    # Backward rollout (-dt) starting from the final forward state
    z_end = traj_fwd[:, -1, :]
    traj_bwd, tele_bwd = integrator.rollout(
        z_end, dt=-dt, n_steps=n_steps, f=duffing_f, s_state=s_state, jac_fn=duffing_jac
    )
    assert not np.any(tele_bwd["diverged_mask"])

    z_recovered = traj_bwd[:, -1, :]
    assert np.max(np.abs(z_recovered - z0)) < 1e-12