"""1-stage, 2nd-order Implicit Midpoint (GLRK2) differentiable integrator.

Phase 3 implementation: frozen configuration, strict float64 & device guardrails
(explicitly banning Apple Silicon MPS), pure functional fixed-point root-finder,
batched ``vmap(jacrev)`` backtracking damped Newton fallback, swappable Tier 1
(unrolled) / Tier 2 (IFT) backward engine, and stateless rollout wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch

VectorFieldFn = Callable[[torch.Tensor], torch.Tensor]
BackwardMode = Literal["unrolled", "ift"]


@dataclass(frozen=True)
class ImplicitMidpointConfig:
    """Immutable configuration for the Implicit Midpoint solver.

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
    backward_mode : {'unrolled', 'ift'}, default='unrolled'
        Differentiation strategy: Tier 1 standard unrolling or Tier 2
        Implicit Function Theorem adjoint pass (O(1) memory).
    """

    tol: float = 1e-12
    max_fp_iters: int = 30
    max_newton_iters: int = 20
    newton_alphas: tuple[float, ...] = (1.0, 0.5, 0.25)
    backward_mode: BackwardMode = "unrolled"


def _validate_inputs(
    z_t: torch.Tensor,
    s_state: torch.Tensor,
    dt: float,
    config: ImplicitMidpointConfig,
) -> None:
    """Enforce strict float64 precision, shape, and device contracts."""
    if not isinstance(z_t, torch.Tensor) or z_t.dtype != torch.float64:
        raise TypeError(f"z_t must be a torch.float64 tensor, got {getattr(z_t, 'dtype', type(z_t))}.")
    if not isinstance(s_state, torch.Tensor) or s_state.dtype != torch.float64:
        raise TypeError(f"s_state must be a torch.float64 tensor, got {getattr(s_state, 'dtype', type(s_state))}.")
    if z_t.device.type == "mps" or s_state.device.type == "mps":
        raise ValueError("Apple Silicon MPS does not support float64 and is strictly banned.")
    if z_t.device != s_state.device:
        raise ValueError(f"Device mismatch: z_t is on {z_t.device}, s_state is on {s_state.device}.")
    if z_t.ndim != 2:
        raise ValueError(f"z_t must have shape (B, D), got shape {tuple(z_t.shape)}.")
    if s_state.ndim != 1 or s_state.shape[0] != z_t.shape[1]:
        raise ValueError(f"s_state must have shape ({z_t.shape[1]},), got {tuple(s_state.shape)}.")
    if not bool(torch.isfinite(s_state).all()) or bool((s_state <= 0.0).any()):
        raise ValueError("s_state must contain strictly positive, finite float64 values.")
    if not isinstance(dt, (int, float)) or not torch.isfinite(torch.tensor(dt, dtype=torch.float64)) or dt == 0.0:
        raise ValueError(f"dt must be finite and non-zero, got {dt}.")
    if config.backward_mode not in ("unrolled", "ift"):
        raise ValueError(f"Unknown backward_mode: {config.backward_mode!r}.")


def _batched_jacobian(f: VectorFieldFn, z: torch.Tensor) -> torch.Tensor:
    """Compute exact batched Jacobians df/dz via standard autograd.

    Uses ``torch.autograd.grad`` over the ``D`` output coordinates rather than
    ``torch.func.vmap(jacrev)`` so vector fields that internally call
    ``torch.autograd.grad`` (such as Hamiltonian Neural Networks) work seamlessly.
    """
    dim = z.shape[1]
    need_graph = z.requires_grad
    z_req = z if need_graph else z.detach().requires_grad_(True)

    with torch.enable_grad():
        f_z = f(z_req)
        rows: list[torch.Tensor] = []
        for i in range(dim):
            grad_i = torch.autograd.grad(
                outputs=f_z[:, i].sum(),
                inputs=z_req,
                retain_graph=(i < dim - 1) or need_graph,
                create_graph=need_graph,
                allow_unused=True,
            )[0]
            if grad_i is None:
                grad_i = torch.zeros_like(z_req)
            rows.append(grad_i)

    return torch.stack(rows, dim=1)


def _solve_newton_system(
    m_mat: torch.Tensor,
    rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve batched D x D linear systems M @ delta_z = rhs with row isolation."""
    batch_size = m_mat.shape[0]
    device = m_mat.device
    singular_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

    try:
        delta_z = torch.linalg.solve(m_mat, rhs.unsqueeze(-1)).squeeze(-1)
        return delta_z, singular_mask
    except (torch.linalg.LinAlgError, RuntimeError):
        rows: list[torch.Tensor] = []
        for i in range(batch_size):
            try:
                rows.append(torch.linalg.solve(m_mat[i], rhs[i]))
            except (torch.linalg.LinAlgError, RuntimeError):
                singular_mask[i] = True
                rows.append(torch.zeros_like(rhs[i]))
        return torch.stack(rows, dim=0), singular_mask


def _solve_implicit_midpoint_forward(
    z_t: torch.Tensor,
    dt: float,
    f: VectorFieldFn,
    s_state: torch.Tensor,
    config: ImplicitMidpointConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Core decoupled forward root-finder (fixed-point + vmap(jacrev) Newton)."""
    batch_size, dim = z_t.shape
    device = z_t.device
    dt_f64 = float(dt)

    with torch.no_grad():
        converged_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        diverged_mask = ~torch.isfinite(z_t).all(dim=1)
        iters = torch.zeros(batch_size, dtype=torch.int64, device=device)
        max_res = torch.full((batch_size,), float("inf"), dtype=torch.float64, device=device)
        newton_used = torch.zeros(batch_size, dtype=torch.bool, device=device)

    zeros_like_z = torch.zeros_like(z_t)
    z_t_safe = torch.where(diverged_mask.unsqueeze(-1), zeros_like_z, z_t)

    f0 = f(z_t_safe)
    if f0.dtype != torch.float64 or f0.device != device:
        raise TypeError(f"f(z) must return torch.float64 on {device}, got {f0.dtype} on {f0.device}.")

    with torch.no_grad():
        bad_f0 = ~torch.isfinite(f0).all(dim=1)
        diverged_mask = diverged_mask | bad_f0

    z_curr = torch.where(diverged_mask.unsqueeze(-1), z_t_safe, z_t_safe + dt_f64 * f0)

    # Stage 1: Pure Functional Fixed-Point Loop
    for _ in range(config.max_fp_iters):
        active_mask = ~(converged_mask | diverged_mask)
        if not bool(active_mask.any()):
            break

        z_mid = 0.5 * (z_t_safe + z_curr)
        f_mid = f(z_mid)
        z_cand = z_t_safe + dt_f64 * f_mid

        with torch.no_grad():
            finite_row = torch.isfinite(z_cand).all(dim=1)
            diverged_mask = diverged_mask | (active_mask & ~finite_row)

            valid_active = active_mask & finite_row
            if bool(valid_active.any()):
                res = ((z_curr - z_cand) / s_state).abs().amax(dim=1)
                iters = torch.where(valid_active, iters + 1, iters)
                max_res = torch.where(valid_active, res, max_res)
                converged_mask = converged_mask | (valid_active & (res < config.tol))

        update_mask = active_mask & finite_row
        z_curr = torch.where(update_mask.unsqueeze(-1), z_cand, z_curr)

    # Stage 2: Batched vmap(jacrev) Backtracking Damped Newton (Stalled Only)
    if bool((~(converged_mask | diverged_mask)).any()):
        eye_d = torch.eye(dim, dtype=torch.float64, device=device)

        for _ in range(config.max_newton_iters):
            active_idx = torch.nonzero(~(converged_mask | diverged_mask), as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                break

            z_t_act = z_t_safe.index_select(0, active_idx)
            z_c_act = z_curr.index_select(0, active_idx)
            z_m_act = 0.5 * (z_t_act + z_c_act)
            f_m_act = f(z_m_act)
            raw_r = z_c_act - z_t_act - dt_f64 * f_m_act

            with torch.no_grad():
                finite_row = torch.isfinite(raw_r).all(dim=1)
                if not bool(finite_row.all()):
                    diverged_mask[active_idx[~finite_row]] = True

                valid_local = torch.nonzero(finite_row, as_tuple=False).squeeze(-1)
                if valid_local.numel() == 0:
                    break

                valid_global = active_idx[valid_local]
                res_curr = (raw_r[valid_local] / s_state).abs().amax(dim=1)

                already_ok = res_curr < config.tol
                if bool(already_ok.any()):
                    ok_global = valid_global[already_ok]
                    converged_mask[ok_global] = True
                    max_res[ok_global] = res_curr[already_ok]
                    keep = ~already_ok
                    if not bool(keep.any()):
                        break
                    valid_local = valid_local[keep]
                    valid_global = valid_global[keep]
                    res_curr = res_curr[keep]

                newton_used[valid_global] = True

            z_t_v = z_t_act.index_select(0, valid_local)
            z_c_v = z_c_act.index_select(0, valid_local)
            z_m_v = z_m_act.index_select(0, valid_local)
            raw_r_v = raw_r.index_select(0, valid_local)

            j_f = _batched_jacobian(f, z_m_v)
            m_mat = eye_d.unsqueeze(0) - (0.5 * dt_f64) * j_f
            delta_z, singular_mask = _solve_newton_system(m_mat, -raw_r_v)

            if bool(singular_mask.any()):
                with torch.no_grad():
                    diverged_mask[valid_global[singular_mask]] = True
                    ok_solve = torch.nonzero(~singular_mask, as_tuple=False).squeeze(-1)
                if ok_solve.numel() == 0:
                    break
                valid_global = valid_global[ok_solve]
                res_curr = res_curr[ok_solve]
                z_t_v = z_t_v.index_select(0, ok_solve)
                z_c_v = z_c_v.index_select(0, ok_solve)
                delta_z = delta_z.index_select(0, ok_solve)

            n_ls = valid_global.numel()
            accepted = torch.zeros(n_ls, dtype=torch.bool, device=device)
            best_z = z_c_v
            best_res = torch.full((n_ls,), float("inf"), dtype=torch.float64, device=device)

            for alpha in config.newton_alphas:
                if bool(accepted.all()):
                    break

                z_try = z_c_v + float(alpha) * delta_z
                f_try = f(0.5 * (z_t_v + z_try))
                r_try = z_try - z_t_v - dt_f64 * f_try

                with torch.no_grad():
                    fin_try = torch.isfinite(r_try).all(dim=1)
                    res_try = torch.where(
                        fin_try,
                        (r_try / s_state).abs().amax(dim=1),
                        torch.full((n_ls,), float("inf"), dtype=torch.float64, device=device),
                    )
                    improved = (~accepted) & (res_try < best_res)
                    strict_drop = (~accepted) & (res_try < res_curr)
                    best_res = torch.where(improved, res_try, best_res)
                    accepted = accepted | strict_drop

                best_z = torch.where(improved.unsqueeze(-1), z_try, best_z)

            with torch.no_grad():
                still_inf = ~torch.isfinite(best_res)
                if bool(still_inf.any()):
                    diverged_mask[valid_global[still_inf]] = True
                good_ls = torch.nonzero(~still_inf, as_tuple=False).squeeze(-1)

            if good_ls.numel() > 0:
                g_idx = valid_global[good_ls]
                z_curr = z_curr.index_copy(0, g_idx, best_z.index_select(0, good_ls))
                with torch.no_grad():
                    good_res = best_res[good_ls]
                    iters[g_idx] += 1
                    max_res[g_idx] = good_res
                    converged_mask[g_idx[good_res < config.tol]] = True

    with torch.no_grad():
        diverged_mask = diverged_mask | (~(converged_mask | diverged_mask))

    z_next = torch.where(converged_mask.unsqueeze(-1), z_curr, z_t)

    telemetry: dict[str, Any] = {
        "iters": iters,
        "max_res": max_res,
        "newton_used": newton_used,
        "diverged_mask": diverged_mask,
    }
    return z_next, telemetry


class _ImplicitMidpointIFT(torch.autograd.Function):
    """Tier 2 Implicit Function Theorem (IFT) O(1)-memory backward engine.

    Runs the forward root-finder without building a computation graph, then
    solves ``(I - (dt/2) * J_f^T) @ lambda = dL/dz_{t+1}`` once at the converged
    midpoint to propagate exact gradients to ``z_t`` and model parameters.
    """

    @staticmethod
    def forward(
        ctx: Any,
        z_t: torch.Tensor,
        dt: float,
        f: VectorFieldFn,
        s_state: torch.Tensor,
        config: ImplicitMidpointConfig,
        telemetry_box: dict[str, Any],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            z_next, telemetry = _solve_implicit_midpoint_forward(
                z_t=z_t.detach(),
                dt=dt,
                f=f,
                s_state=s_state,
                config=config,
            )

        telemetry_box.update(telemetry)
        ctx.dt = float(dt)
        ctx.f = f
        ctx.num_params = len(params)
        ctx.save_for_backward(z_t.detach(), z_next.detach(), telemetry["diverged_mask"], *params)
        return z_next

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        z_t, z_next, diverged_mask, *params = ctx.saved_tensors
        dt_f64: float = ctx.dt
        f: VectorFieldFn = ctx.f
        device = z_t.device
        dim = z_t.shape[1]

        grad_z_t = grad_output.clone()
        param_grads: list[torch.Tensor | None] = [None] * ctx.num_params

        conv_idx = torch.nonzero(~diverged_mask, as_tuple=False).squeeze(-1)
        if conv_idx.numel() > 0:
            z_mid_conv = 0.5 * (z_t.index_select(0, conv_idx) + z_next.index_select(0, conv_idx))
            grad_out_conv = grad_output.index_select(0, conv_idx)

            with torch.enable_grad():
                # 1. Exact Jacobian J_f(z_mid) and adjoint solve: (I - (dt/2) J_f^T) lam = grad_out
                j_f = _batched_jacobian(f, z_mid_conv.detach())
                eye_d = torch.eye(dim, dtype=torch.float64, device=device)
                m_t = eye_d.unsqueeze(0) - (0.5 * dt_f64) * j_f.transpose(1, 2)
                lam, singular_mask = _solve_newton_system(m_t, grad_out_conv)
                lam = torch.where(singular_mask.unsqueeze(-1), torch.zeros_like(lam), lam)

                # 2. Exact input gradient: dL/dz_t = (I + (dt/2) J_f^T) lam = 2*lam - grad_out
                grad_z_t_conv = 2.0 * lam - grad_out_conv
                grad_z_t = grad_z_t.index_copy(0, conv_idx, grad_z_t_conv.detach())

                # 3. Exact parameter gradients: dL/dtheta = dt * (df(z_mid)/dtheta)^T @ lam
                if ctx.num_params > 0:
                    z_mid_req = z_mid_conv.detach().requires_grad_(True)
                    f_mid = f(z_mid_req)
                    grads = torch.autograd.grad(
                        outputs=f_mid,
                        inputs=tuple(params),
                        grad_outputs=(dt_f64 * lam).detach(),
                        allow_unused=True,
                    )
                    param_grads = [g for g in grads]

        return (grad_z_t, None, None, None, None, None, *param_grads)


def implicit_midpoint_step(
    z_t: torch.Tensor,
    dt: float,
    f: VectorFieldFn,
    s_state: torch.Tensor,
    config: ImplicitMidpointConfig,
    params: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Advance a batch of states by one Implicit Midpoint step.

    Dispatches seamlessly between Tier 1 (``backward_mode='unrolled'``) and
    Tier 2 (``backward_mode='ift'``) while honoring the exact same interface.

    Parameters
    ----------
    z_t : torch.Tensor
        Current phase-space states of shape ``(B, D)`` in ``torch.float64``.
    dt : float
        Physical integration step size.
    f : Callable[[torch.Tensor], torch.Tensor]
        Vector field mapping ``(B, D) -> (B, D)`` in ``torch.float64``.
    s_state : torch.Tensor
        Positive coordinate scale vector of shape ``(D,)`` in ``torch.float64``.
    config : ImplicitMidpointConfig
        Immutable solver configuration.
    params : tuple[torch.Tensor, ...] | None, default=None
        Explicit trainable parameters for Tier 2 IFT differentiation. If ``None``
        and ``f`` is a ``torch.nn.Module``, trainable parameters are extracted
        automatically.

    Returns
    -------
    z_next : torch.Tensor
        Next phase-space states of shape ``(B, D)``.
    telemetry : dict[str, Any]
        Detached per-step diagnostic dictionary.
    """
    _validate_inputs(z_t, s_state, dt, config)

    if config.backward_mode == "unrolled":
        return _solve_implicit_midpoint_forward(z_t, dt, f, s_state, config)

    # Tier 2 IFT Mode
    if params is None:
        if isinstance(f, torch.nn.Module):
            resolved_params = tuple(p for p in f.parameters() if p.requires_grad)
        else:
            resolved_params = ()
    else:
        resolved_params = tuple(params)

    telemetry_box: dict[str, Any] = {}
    z_next = _ImplicitMidpointIFT.apply(
        z_t,
        dt,
        f,
        s_state,
        config,
        telemetry_box,
        *resolved_params,
    )
    return z_next, telemetry_box


class ImplicitMidpointIntegrator:
    """Stateless thin wrapper around ``implicit_midpoint_step`` for step and rollout calls.

    Stores only an immutable :class:`ImplicitMidpointConfig`. All rollout tensors
    and telemetry counters live strictly in local variables.
    """

    def __init__(self, config: ImplicitMidpointConfig | None = None) -> None:
        self.config: ImplicitMidpointConfig = (
            config if config is not None else ImplicitMidpointConfig()
        )

    def step(
        self,
        z_t: torch.Tensor,
        dt: float,
        f: VectorFieldFn,
        s_state: torch.Tensor,
        params: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Execute a single Implicit Midpoint step."""
        return implicit_midpoint_step(
            z_t=z_t,
            dt=dt,
            f=f,
            s_state=s_state,
            config=self.config,
            params=params,
        )

    def rollout(
        self,
        z0: torch.Tensor,
        dt: float,
        n_steps: int,
        f: VectorFieldFn,
        s_state: torch.Tensor,
        params: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Integrate a batch of initial conditions for ``n_steps`` fixed physical steps.

        Tracks a cumulative ``ever_diverged`` mask so any blown-up orbit is
        permanently frozen without halting healthy neighbors, and returns
        per-trajectory telemetry matching ``GLRK4Integrator.rollout``.
        """
        _validate_inputs(z0, s_state, dt, self.config)
        if not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError(f"n_steps must be an integer >= 1, got {n_steps}.")

        batch_size = z0.shape[0]
        device = z0.device

        # Functional list of states stacked at the end (zero in-place buffer writes)
        states: list[torch.Tensor] = [z0]
        z_curr = z0

        with torch.no_grad():
            ever_diverged = ~torch.isfinite(z0).all(dim=1)
            diverge_step = torch.where(
                ever_diverged,
                torch.zeros(batch_size, dtype=torch.int64, device=device),
                torch.full((batch_size,), -1, dtype=torch.int64, device=device),
            )
            iters_min = torch.full(
                (batch_size,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device
            )
            iters_max = torch.zeros(batch_size, dtype=torch.int64, device=device)
            iters_sum = torch.zeros(batch_size, dtype=torch.int64, device=device)
            steps_completed = torch.zeros(batch_size, dtype=torch.int64, device=device)
            max_res = torch.zeros(batch_size, dtype=torch.float64, device=device)
            newton_fallbacks = torch.zeros(batch_size, dtype=torch.int64, device=device)

        for t in range(n_steps):
            if bool(ever_diverged.all()):
                states.extend([z_curr] * (n_steps - t))
                break

            z_next_raw, step_tele = implicit_midpoint_step(
                z_t=z_curr,
                dt=dt,
                f=f,
                s_state=s_state,
                config=self.config,
                params=params,
            )

            with torch.no_grad():
                was_alive = ~ever_diverged
                step_div = step_tele["diverged_mask"]
                newly_dead = was_alive & step_div

                newton_fallbacks = newton_fallbacks + (was_alive & step_tele["newton_used"]).to(
                    torch.int64
                )
                diverge_step = torch.where(
                    newly_dead,
                    torch.full((batch_size,), t + 1, dtype=torch.int64, device=device),
                    diverge_step,
                )
                ever_diverged = ever_diverged | newly_dead

                ok_mask = was_alive & ~step_div
                if bool(ok_mask.any()):
                    step_iters = step_tele["iters"]
                    iters_min = torch.where(ok_mask, torch.minimum(iters_min, step_iters), iters_min)
                    iters_max = torch.where(ok_mask, torch.maximum(iters_max, step_iters), iters_max)
                    iters_sum = torch.where(ok_mask, iters_sum + step_iters, iters_sum)
                    steps_completed = torch.where(ok_mask, steps_completed + 1, steps_completed)
                    max_res = torch.where(
                        ok_mask, torch.maximum(max_res, step_tele["max_res"]), max_res
                    )

            # Freeze dead rows functionally so autograd stays clean
            z_curr = torch.where(ever_diverged.unsqueeze(-1), z_curr, z_next_raw)
            states.append(z_curr)

        with torch.no_grad():
            has_steps = steps_completed > 0
            iters_min = torch.where(has_steps, iters_min, torch.zeros_like(iters_min))
            iters_mean = torch.zeros(batch_size, dtype=torch.float64, device=device)
            iters_mean = torch.where(
                has_steps, iters_sum.to(torch.float64) / steps_completed.clamp(min=1), iters_mean
            )

        trajectory = torch.stack(states, dim=1)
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