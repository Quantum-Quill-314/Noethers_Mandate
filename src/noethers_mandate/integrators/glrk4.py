"""2-stage, 4th-order Gauss-Legendre Implicit Runge-Kutta (GLRK4) integrator.

Phase 2 implementation: frozen configuration, exact Butcher tableau constants,
strict float64 guardrails, vectorized fixed-point root-finder, and a
backtracking damped Newton fallback with analytical/finite-difference Jacobians.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

# Type aliases for clarity
ArrayF64 = NDArray[np.float64]
VectorFieldFn = Callable[[ArrayF64], ArrayF64]
JacobianFn = Callable[[ArrayF64], ArrayF64]

# Exact 2-stage, 4th-order Gauss-Legendre Butcher tableau constants (float64)
_SQRT3_OVER_6: float = float(np.sqrt(3.0) / 6.0)
A11: float = 0.25
A12: float = 0.25 - _SQRT3_OVER_6
A21: float = 0.25 + _SQRT3_OVER_6
A22: float = 0.25
B1: float = 0.5
B2: float = 0.5


@dataclass(frozen=True)
class GLRK4Config:
    """Immutable configuration for the GLRK4 solver.

    Parameters
    ----------
    tol : float, default=1e-12
        Dimensionless infinity-norm residual threshold for step acceptance.
    max_fp_iters : int, default=30
        Maximum number of fixed-point iterations before handing off to Newton.
    max_newton_iters : int, default=20
        Maximum number of damped Newton iterations on stalled rows.
    newton_alphas : tuple[float, ...], default=(1.0, 0.5, 0.25)
        Backtracking line-search multipliers for Newton updates.
    fd_eps : float, default=1e-6
        Central finite-difference step size when ``jac_fn`` is ``None``.
    """

    tol: float = 1e-12
    max_fp_iters: int = 30
    max_newton_iters: int = 20
    newton_alphas: tuple[float, ...] = (1.0, 0.5, 0.25)
    fd_eps: float = 1e-6


def _validate_inputs(z_t: ArrayF64, s_state: ArrayF64, dt: float) -> None:
    """Enforce strict float64 precision and shape contracts on solver inputs.

    Parameters
    ----------
    z_t : NDArray[np.float64]
        Current state batch of shape ``(B, D)``.
    s_state : NDArray[np.float64]
        Positive coordinate scale vector of shape ``(D,)``.
    dt : float
        Physical integration time step (non-zero).

    Raises
    ------
    TypeError
        If ``z_t`` or ``s_state`` is not ``np.float64``.
    ValueError
        If array shapes do not match ``(B, D)`` and ``(D,)``, if ``s_state``
        contains non-positive values, or if ``dt`` is zero or non-finite.
    """
    if not isinstance(z_t, np.ndarray) or z_t.dtype != np.float64:
        raise TypeError(f"z_t must be a float64 numpy array, got {getattr(z_t, 'dtype', type(z_t))}.")
    if not isinstance(s_state, np.ndarray) or s_state.dtype != np.float64:
        raise TypeError(f"s_state must be a float64 numpy array, got {getattr(s_state, 'dtype', type(s_state))}.")
    if z_t.ndim != 2:
        raise ValueError(f"z_t must have shape (B, D), got shape {z_t.shape}.")
    if s_state.ndim != 1 or s_state.shape[0] != z_t.shape[1]:
        raise ValueError(f"s_state must have shape ({z_t.shape[1]},), got {s_state.shape}.")
    if not np.all(np.isfinite(s_state)) or np.any(s_state <= 0.0):
        raise ValueError("s_state must contain strictly positive, finite float64 values.")
    if not np.isfinite(dt) or dt == 0.0:
        raise ValueError(f"dt must be finite and non-zero, got {dt}.")


def _finite_difference_jacobian(
    f: VectorFieldFn,
    z: ArrayF64,
    eps: float,
) -> ArrayF64:
    """Compute vectorized central finite-difference Jacobians df/dz.

    Parameters
    ----------
    f : Callable[[NDArray[np.float64]], NDArray[np.float64]]
        Vector field mapping ``(B, D) -> (B, D)``.
    z : NDArray[np.float64]
        Evaluation points of shape ``(B, D)`` in ``float64``.
    eps : float
        Perturbation step size.

    Returns
    -------
    jac : NDArray[np.float64]
        Jacobian tensor of shape ``(B, D, D)`` where ``jac[b, i, j] = df_i / dz_j``.
    """
    batch_size, dim = z.shape
    jac = np.empty((batch_size, dim, dim), dtype=np.float64)
    inv_2eps = np.float64(0.5 / eps)

    for j in range(dim):
        z_plus = z.copy()
        z_minus = z.copy()
        z_plus[:, j] += eps
        z_minus[:, j] -= eps
        jac[:, :, j] = (f(z_plus) - f(z_minus)) * inv_2eps

    return jac


def _solve_newton_system(
    m_mat: ArrayF64,
    rhs: ArrayF64,
) -> tuple[ArrayF64, NDArray[np.bool_]]:
    """Solve batched 2D x 2D linear systems M @ delta_k = rhs with row isolation.

    Attempts a single fast batched ``np.linalg.solve``. If any matrix in the batch
    is singular, falls back to per-row solves so healthy trajectories are never
    aborted by a single singular neighbor.

    Parameters
    ----------
    m_mat : NDArray[np.float64]
        Block Jacobian matrices of shape ``(B, 2D, 2D)``.
    rhs : NDArray[np.float64]
        Right-hand side vectors ``-R`` of shape ``(B, 2D)``.

    Returns
    -------
    delta_k : NDArray[np.float64]
        Newton update vectors of shape ``(B, 2D)`` (zeros on singular rows).
    singular_mask : NDArray[np.bool_]
        Boolean mask of shape ``(B,)`` flagging rows with singular matrices.
    """
    batch_size = m_mat.shape[0]
    singular_mask = np.zeros(batch_size, dtype=np.bool_)

    try:
        delta_k = np.linalg.solve(m_mat, rhs[..., None])[..., 0]
        return delta_k, singular_mask
    except np.linalg.LinAlgError:
        delta_k = np.zeros_like(rhs, dtype=np.float64)
        for i in range(batch_size):
            try:
                delta_k[i] = np.linalg.solve(m_mat[i], rhs[i])
            except np.linalg.LinAlgError:
                singular_mask[i] = True
        return delta_k, singular_mask


def glrk4_step(
    z_t: ArrayF64,
    dt: float,
    f: VectorFieldFn,
    s_state: ArrayF64,
    config: GLRK4Config,
    jac_fn: JacobianFn | None = None,
) -> tuple[ArrayF64, dict[str, Any]]:
    """Advance a batch of states by one GLRK4 step.

    Runs vectorized fixed-point iteration first, then automatically hands any
    stalled rows to a backtracking damped Newton fallback solving the coupled
    2D x 2D stage system. All integration occurs in unwrapped Euclidean space
    ``R^D`` in strict ``float64`` without mutating ``z_t``.

    Parameters
    ----------
    z_t : NDArray[np.float64]
        Current phase-space states of shape ``(B, D)`` in canonical order.
    dt : float
        Physical integration step size.
    f : Callable[[NDArray[np.float64]], NDArray[np.float64]]
        Analytical vector field mapping ``(B_act, D) -> (B_act, D)``.
    s_state : NDArray[np.float64]
        Positive coordinate scale vector of shape ``(D,)`` used to normalize
        the equation residual.
    config : GLRK4Config
        Immutable solver configuration.
    jac_fn : Callable[[NDArray[np.float64]], NDArray[np.float64]] | None, default=None
        Optional analytical Jacobian mapping ``(B_act, D) -> (B_act, D, D)``.
        If ``None``, falls back to vectorized central finite differences.

    Returns
    -------
    z_next : NDArray[np.float64]
        Next phase-space states of shape ``(B, D)``. Diverged rows remain at ``z_t``.
    telemetry : dict[str, Any]
        Per-step diagnostic dictionary containing:
        - ``iters`` : NDArray[np.int64] of shape ``(B,)``
        - ``max_res`` : NDArray[np.float64] of shape ``(B,)``
        - ``newton_used`` : NDArray[np.bool_] of shape ``(B,)``
        - ``diverged_mask`` : NDArray[np.bool_] of shape ``(B,)``
    """
    _validate_inputs(z_t, s_state, dt)
    batch_size, dim = z_t.shape
    dt_f64 = np.float64(dt)

    # Checklists and per-trajectory telemetry
    converged_mask = np.zeros(batch_size, dtype=np.bool_)
    diverged_mask = ~np.all(np.isfinite(z_t), axis=1)
    iters = np.zeros(batch_size, dtype=np.int64)
    max_res = np.full(batch_size, np.inf, dtype=np.float64)
    newton_used = np.zeros(batch_size, dtype=np.bool_)

    # Smart initialization: k1^(0) = k2^(0) = f(z_t) for finite rows only
    k1 = np.zeros_like(z_t, dtype=np.float64)
    k2 = np.zeros_like(z_t, dtype=np.float64)

    healthy_init = ~diverged_mask
    if np.any(healthy_init):
        f0 = f(z_t[healthy_init])
        if f0.dtype != np.float64:
            raise TypeError(f"Vector field f(z) must return float64, got {f0.dtype}.")
        bad_f0 = ~np.all(np.isfinite(f0), axis=1)
        healthy_indices = np.flatnonzero(healthy_init)
        diverged_mask[healthy_indices[bad_f0]] = True

        good_indices = healthy_indices[~bad_f0]
        k1[good_indices] = f0[~bad_f0]
        k2[good_indices] = f0[~bad_f0]

    # ------------------------------------------------------------------
    # Stage 1: Vectorized Fixed-Point Loop with Active-Row Freeze Masks
    # ------------------------------------------------------------------
    for _ in range(config.max_fp_iters):
        active_indices = np.flatnonzero(~(converged_mask | diverged_mask))
        if active_indices.size == 0:
            break

        z_act = z_t[active_indices]
        k1_act = k1[active_indices]
        k2_act = k2[active_indices]

        y1 = z_act + dt_f64 * (A11 * k1_act + A12 * k2_act)
        y2 = z_act + dt_f64 * (A21 * k1_act + A22 * k2_act)

        f1 = f(y1)
        f2 = f(y2)

        finite_row = np.all(np.isfinite(f1), axis=1) & np.all(np.isfinite(f2), axis=1)
        if not np.all(finite_row):
            diverged_mask[active_indices[~finite_row]] = True

        valid_local = np.flatnonzero(finite_row)
        if valid_local.size == 0:
            break

        valid_global = active_indices[valid_local]
        r1 = dt_f64 * (k1_act[valid_local] - f1[valid_local]) / s_state
        r2 = dt_f64 * (k2_act[valid_local] - f2[valid_local]) / s_state

        res = np.maximum(
            np.max(np.abs(r1), axis=1),
            np.max(np.abs(r2), axis=1),
        )

        iters[valid_global] += 1
        max_res[valid_global] = res

        newly_converged = res < config.tol
        converged_mask[valid_global[newly_converged]] = True

        # Update slopes for all finite active rows (free extra contraction step)
        k1[valid_global] = f1[valid_local]
        k2[valid_global] = f2[valid_local]

    # ------------------------------------------------------------------
    # Stage 2: Backtracking Damped Newton Fallback (Stalled Rows Only)
    # ------------------------------------------------------------------
    stalled_mask = ~(converged_mask | diverged_mask)
    if np.any(stalled_mask):
        newton_used[stalled_mask] = True
        eye_d = np.eye(dim, dtype=np.float64)

        for _ in range(config.max_newton_iters):
            active_indices = np.flatnonzero(~(converged_mask | diverged_mask))
            if active_indices.size == 0:
                break

            z_act = z_t[active_indices]
            k1_act = k1[active_indices]
            k2_act = k2[active_indices]

            # Evaluate current stage states and raw residuals R = [k1 - f(Y1), k2 - f(Y2)]
            y1 = z_act + dt_f64 * (A11 * k1_act + A12 * k2_act)
            y2 = z_act + dt_f64 * (A21 * k1_act + A22 * k2_act)
            f1 = f(y1)
            f2 = f(y2)

            finite_row = np.all(np.isfinite(f1), axis=1) & np.all(np.isfinite(f2), axis=1)
            if not np.all(finite_row):
                diverged_mask[active_indices[~finite_row]] = True

            valid_local = np.flatnonzero(finite_row)
            if valid_local.size == 0:
                break

            valid_global = active_indices[valid_local]
            y1_v = y1[valid_local]
            y2_v = y2[valid_local]
            k1_v = k1_act[valid_local]
            k2_v = k2_act[valid_local]
            z_v = z_act[valid_local]

            raw_r1 = k1_v - f1[valid_local]
            raw_r2 = k2_v - f2[valid_local]
            res_curr = np.maximum(
                np.max(np.abs(dt_f64 * raw_r1 / s_state), axis=1),
                np.max(np.abs(dt_f64 * raw_r2 / s_state), axis=1),
            )

            # Check if already converged upon entering Newton (e.g. from last FP update)
            already_ok = res_curr < config.tol
            if np.any(already_ok):
                converged_mask[valid_global[already_ok]] = True
                max_res[valid_global[already_ok]] = res_curr[already_ok]
                keep = ~already_ok
                if not np.any(keep):
                    break
                valid_global = valid_global[keep]
                y1_v, y2_v = y1_v[keep], y2_v[keep]
                k1_v, k2_v = k1_v[keep], k2_v[keep]
                z_v = z_v[keep]
                raw_r1, raw_r2 = raw_r1[keep], raw_r2[keep]
                res_curr = res_curr[keep]

            # Compute stage Jacobians J1 = df/dz(Y1), J2 = df/dz(Y2)
            if jac_fn is not None:
                j1 = jac_fn(y1_v)
                j2 = jac_fn(y2_v)
                if j1.dtype != np.float64 or j2.dtype != np.float64:
                    raise TypeError("jac_fn(z) must return float64 arrays.")
            else:
                j1 = _finite_difference_jacobian(f, y1_v, config.fd_eps)
                j2 = _finite_difference_jacobian(f, y2_v, config.fd_eps)

            # Assemble coupled 2D x 2D block Jacobian matrix M
            n_v = valid_global.size
            m_mat = np.empty((n_v, 2 * dim, 2 * dim), dtype=np.float64)
            m_mat[:, :dim, :dim] = eye_d - (dt_f64 * A11) * j1
            m_mat[:, :dim, dim:] = -(dt_f64 * A12) * j1
            m_mat[:, dim:, :dim] = -(dt_f64 * A21) * j2
            m_mat[:, dim:, dim:] = eye_d - (dt_f64 * A22) * j2

            rhs = -np.concatenate([raw_r1, raw_r2], axis=1)
            delta_k, singular_mask = _solve_newton_system(m_mat, rhs)

            if np.any(singular_mask):
                diverged_mask[valid_global[singular_mask]] = True
                ok_solve = ~singular_mask
                if not np.any(ok_solve):
                    break
                valid_global = valid_global[ok_solve]
                z_v = z_v[ok_solve]
                k1_v, k2_v = k1_v[ok_solve], k2_v[ok_solve]
                res_curr = res_curr[ok_solve]
                delta_k = delta_k[ok_solve]

            dk1 = delta_k[:, :dim]
            dk2 = delta_k[:, dim:]

            # Mini backtracking line search over config.newton_alphas (1.0, 0.5, 0.25)
            n_ls = valid_global.size
            accepted = np.zeros(n_ls, dtype=np.bool_)
            best_k1 = k1_v.copy()
            best_k2 = k2_v.copy()
            best_res = np.full(n_ls, np.inf, dtype=np.float64)

            for alpha in config.newton_alphas:
                pending = np.flatnonzero(~accepted)
                if pending.size == 0:
                    break

                k1_try = k1_v[pending] + alpha * dk1[pending]
                k2_try = k2_v[pending] + alpha * dk2[pending]
                y1_try = z_v[pending] + dt_f64 * (A11 * k1_try + A12 * k2_try)
                y2_try = z_v[pending] + dt_f64 * (A21 * k1_try + A22 * k2_try)

                f1_try = f(y1_try)
                f2_try = f(y2_try)
                fin_try = np.all(np.isfinite(f1_try), axis=1) & np.all(np.isfinite(f2_try), axis=1)

                res_try = np.full(pending.size, np.inf, dtype=np.float64)
                if np.any(fin_try):
                    r1_t = dt_f64 * (k1_try[fin_try] - f1_try[fin_try]) / s_state
                    r2_t = dt_f64 * (k2_try[fin_try] - f2_try[fin_try]) / s_state
                    res_try[fin_try] = np.maximum(
                        np.max(np.abs(r1_t), axis=1),
                        np.max(np.abs(r2_t), axis=1),
                    )

                # Track best finite candidate seen across alphas
                improved_best = res_try < best_res[pending]
                if np.any(improved_best):
                    idx_imp = pending[improved_best]
                    best_res[idx_imp] = res_try[improved_best]
                    best_k1[idx_imp] = k1_try[improved_best]
                    best_k2[idx_imp] = k2_try[improved_best]

                # Accept immediately if residual strictly decreased from res_curr
                strict_drop = res_try < res_curr[pending]
                accepted[pending[strict_drop]] = True

            # Quarantine rows where all backtracking steps produced NaN/Inf
            still_inf = ~np.isfinite(best_res)
            if np.any(still_inf):
                diverged_mask[valid_global[still_inf]] = True

            good_ls = ~still_inf
            if np.any(good_ls):
                g_idx = valid_global[good_ls]
                k1[g_idx] = best_k1[good_ls]
                k2[g_idx] = best_k2[good_ls]
                iters[g_idx] += 1
                max_res[g_idx] = best_res[good_ls]
                converged_mask[g_idx[best_res[good_ls] < config.tol]] = True

    # Any row still unconverged after max_newton_iters is quarantined
    final_stalled = ~(converged_mask | diverged_mask)
    if np.any(final_stalled):
        diverged_mask[final_stalled] = True

    # Assemble final state without mutating z_t
    z_next = z_t.copy()
    if np.any(converged_mask):
        z_next[converged_mask] = z_t[converged_mask] + dt_f64 * (
            B1 * k1[converged_mask] + B2 * k2[converged_mask]
        )

    telemetry: dict[str, Any] = {
        "iters": iters,
        "max_res": max_res,
        "newton_used": newton_used,
        "diverged_mask": diverged_mask,
    }
    return z_next, telemetry

class GLRK4Integrator:
    """Stateless thin wrapper around ``glrk4_step`` for single-step and rollout calls.

    Stores only an immutable :class:`GLRK4Config`. All trajectory buffers and
    telemetry counters live strictly in local variables during each call so
    no mutable state can ever leak across batches or datasets.

    Parameters
    ----------
    config : GLRK4Config | None, default=None
        Immutable solver configuration. Uses default ``GLRK4Config()`` if ``None``.
    """

    def __init__(self, config: GLRK4Config | None = None) -> None:
        self.config: GLRK4Config = config if config is not None else GLRK4Config()

    def step(
        self,
        z_t: ArrayF64,
        dt: float,
        f: VectorFieldFn,
        s_state: ArrayF64,
        jac_fn: JacobianFn | None = None,
    ) -> tuple[ArrayF64, dict[str, Any]]:
        """Execute a single GLRK4 step using the stored immutable configuration."""
        return glrk4_step(
            z_t=z_t,
            dt=dt,
            f=f,
            s_state=s_state,
            config=self.config,
            jac_fn=jac_fn,
        )

    def rollout(
        self,
        z0: ArrayF64,
        dt: float,
        n_steps: int,
        f: VectorFieldFn,
        s_state: ArrayF64,
        jac_fn: JacobianFn | None = None,
    ) -> tuple[ArrayF64, dict[str, Any]]:
        """Integrate a batch of initial conditions for ``n_steps`` fixed physical steps.

        Pre-allocates a ``(B, n_steps + 1, D)`` ``float64`` trajectory array and
        tracks a cumulative ``ever_diverged`` mask so any blown-up orbit is
        permanently frozen and never fed back into subsequent solver steps.

        Parameters
        ----------
        z0 : NDArray[np.float64]
            Initial phase-space states of shape ``(B, D)``.
        dt : float
            Physical integration time step.
        n_steps : int
            Number of fixed physical steps to integrate (must be >= 1).
        f : Callable[[NDArray[np.float64]], NDArray[np.float64]]
            Analytical vector field mapping ``(B_act, D) -> (B_act, D)``.
        s_state : NDArray[np.float64]
            Positive coordinate scale vector of shape ``(D,)``.
        jac_fn : Callable[[NDArray[np.float64]], NDArray[np.float64]] | None, default=None
            Optional analytical Jacobian mapping ``(B_act, D) -> (B_act, D, D)``.

        Returns
        -------
        trajectory : NDArray[np.float64]
            Integrated states of shape ``(B, n_steps + 1, D)``, with ``z0`` at index 0.
        telemetry : dict[str, Any]
            Per-trajectory summary dictionary matching the SoT HDF5 schema:
            - ``iters_min`` : NDArray[np.int64] of shape ``(B,)``
            - ``iters_mean`` : NDArray[np.float64] of shape ``(B,)``
            - ``iters_max`` : NDArray[np.int64] of shape ``(B,)``
            - ``max_res`` : NDArray[np.float64] of shape ``(B,)``
            - ``newton_fallbacks`` : NDArray[np.int64] of shape ``(B,)``
            - ``diverged_mask`` : NDArray[np.bool_] of shape ``(B,)``
            - ``diverge_step`` : NDArray[np.int64] of shape ``(B,)`` (``-1`` if healthy)
            - ``steps_completed`` : NDArray[np.int64] of shape ``(B,)``
        """
        _validate_inputs(z0, s_state, dt)
        if not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError(f"n_steps must be an integer >= 1, got {n_steps}.")

        batch_size, dim = z0.shape
        trajectory = np.empty((batch_size, n_steps + 1, dim), dtype=np.float64)
        trajectory[:, 0, :] = z0

        # Local-only telemetry accumulators (zero mutable state on self)
        ever_diverged = ~np.all(np.isfinite(z0), axis=1)
        diverge_step = np.where(ever_diverged, 0, -1).astype(np.int64)
        iters_min = np.full(batch_size, np.iinfo(np.int64).max, dtype=np.int64)
        iters_max = np.zeros(batch_size, dtype=np.int64)
        iters_sum = np.zeros(batch_size, dtype=np.int64)
        steps_completed = np.zeros(batch_size, dtype=np.int64)
        max_res = np.zeros(batch_size, dtype=np.float64)
        newton_fallbacks = np.zeros(batch_size, dtype=np.int64)

        for t in range(n_steps):
            active_idx = np.flatnonzero(~ever_diverged)
            if active_idx.size == 0:
                # Freeze all remaining steps at their last recorded states
                trajectory[:, t + 1 :, :] = trajectory[:, t : t + 1, :]
                break

            z_next_act, step_tele = glrk4_step(
                z_t=trajectory[active_idx, t, :],
                dt=dt,
                f=f,
                s_state=s_state,
                config=self.config,
                jac_fn=jac_fn,
            )

            # Default all rows to frozen at step t, then write healthy updates
            trajectory[:, t + 1, :] = trajectory[:, t, :]
            trajectory[active_idx, t + 1, :] = z_next_act

            step_div = step_tele["diverged_mask"]
            newton_fallbacks[active_idx] += step_tele["newton_used"].astype(np.int64)

            if np.any(step_div):
                newly_dead = active_idx[step_div]
                ever_diverged[newly_dead] = True
                diverge_step[newly_dead] = t + 1

            ok_local = ~step_div
            if np.any(ok_local):
                ok_global = active_idx[ok_local]
                step_iters = step_tele["iters"][ok_local]
                iters_min[ok_global] = np.minimum(iters_min[ok_global], step_iters)
                iters_max[ok_global] = np.maximum(iters_max[ok_global], step_iters)
                iters_sum[ok_global] += step_iters
                steps_completed[ok_global] += 1
                max_res[ok_global] = np.maximum(
                    max_res[ok_global], step_tele["max_res"][ok_local]
                )

        # Finalize mean and handle trajectories that completed 0 steps cleanly
        has_steps = steps_completed > 0
        iters_min = np.where(has_steps, iters_min, 0)
        iters_mean = np.zeros(batch_size, dtype=np.float64)
        iters_mean[has_steps] = iters_sum[has_steps] / steps_completed[has_steps]

        telemetry: dict[str, Any] = {
            "iters_min": iters_min,
            "iters_mean": iters_mean,
            "iters_max": iters_max,
            "max_res": max_res,
            "newton_fallbacks": newton_fallbacks,
            "diverged_mask": ever_diverged,
            "diverge_step": diverge_step,
            "steps_completed": steps_completed,
        }
        return trajectory, telemetry