"""Universe-agnostic chunked float64 rollout engine for final evaluation.

Wraps ``ImplicitMidpointIntegrator.step`` without mutating frozen integrators,
enforcing:
- Memory-safe chunking over ``test.h5`` initial conditions (default chunk=30).
- Unified per-trajectory quarantine on solver failure, NaN/Inf, or standardized
  coordinate overflow (``overflow_bound``), preserving healthy batch neighbors.
- Exact pre-blowup prefix tracking (``valid_steps``) for honest metric aggregation.
- Seamless ``h / 2`` step-size checks via ``step_divisor=2``, returning trajectories
  aligned 1-to-1 with ``test.h5`` timestamps.
- Verbose chunk-by-chunk terminal telemetry.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from noethers_mandate.integrators.implicit_midpoint import ImplicitMidpointIntegrator

VectorFieldFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class RolloutResult:
    """CPU-backed float64 rollout trajectories and per-trajectory solver telemetry."""

    trajectories: torch.Tensor       # (N, eval_steps + 1, D) float64 on CPU
    diverged_mask: torch.Tensor      # (N,) bool on CPU
    diverge_step: torch.Tensor       # (N,) int64 on CPU (-1 if healthy)
    valid_steps: torch.Tensor        # (N,) int64 on CPU (count of valid frames in [0, T])
    iters_per_step: torch.Tensor     # (N, eval_steps) int64 on CPU
    newton_fallbacks: torch.Tensor   # (N,) int64 on CPU
    max_res: torch.Tensor            # (N,) float64 on CPU
    completion_rate: float           # Fraction of trajectories completing all eval_steps
    wall_time_s: float


def _check_overflow(
    z: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_scale: torch.Tensor,
    overflow_bound: float,
) -> torch.Tensor:
    """Return boolean mask (B,) flagging rows that exceed standardized overflow_bound."""
    z_std = (z - norm_mean) / norm_scale
    return (~torch.isfinite(z_std).all(dim=1)) | (z_std.abs().amax(dim=1) > overflow_bound)


def _gpu_vram_str(device: torch.device) -> str:
    if device.type == "cuda":
        gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        return f" | peak_vram={gb:.2f}GB"
    return ""


def evaluate_rollout(
    z0: torch.Tensor,
    dt: float,
    eval_steps: int,
    f: VectorFieldFn,
    integrator: ImplicitMidpointIntegrator,
    s_state: torch.Tensor,
    norm_mean: torch.Tensor | None = None,
    norm_scale: torch.Tensor | None = None,
    chunk_size: int = 30,
    overflow_bound: float = 1.0e5,
    step_divisor: int = 1,
    device: torch.device | str = "cpu",
    verbose: bool = True,
    tag: str = "rollout",
) -> RolloutResult:
    """Execute a chunked, quarantine-safe float64 rollout over ``z0``.

    Parameters
    ----------
    z0 : torch.Tensor
        Initial phase-space states of shape ``(N, D)`` in ``torch.float64``.
    dt : float
        Primary physical time step from ``configs/{system}.yaml``.
    eval_steps : int
        Number of recorded physical steps ``T`` (output has ``T + 1`` frames).
    f : Callable[[torch.Tensor], torch.Tensor]
        Vector field callable (trained model or analytical Oracle).
    integrator : ImplicitMidpointIntegrator
        Frozen Implicit Midpoint solver.
    s_state : torch.Tensor
        Positive coordinate scale vector ``(D,)`` in ``torch.float64`` for solver tol.
    norm_mean : torch.Tensor | None, optional
        Training-set coordinate mean ``(D,)`` for standardized overflow checks.
        Defaults to zeros if ``None``.
    norm_scale : torch.Tensor | None, optional
        Training-set coordinate std ``(D,)`` for standardized overflow checks.
        Defaults to ``s_state`` if ``None``.
    chunk_size : int, default=30
        Number of trajectories integrated simultaneously.
    overflow_bound : float, default=1.0e5
        Maximum allowed standardized coordinate magnitude before quarantine.
    step_divisor : int, default=1
        Number of sub-steps per recorded frame (``1`` for primary, ``2`` for ``h/2``).
    device : torch.device | str, default="cpu"
        Execution device (MPS strictly banned).
    verbose : bool, default=True
        Print chunk-by-chunk progress and wall time.
    tag : str, default="rollout"
        Label used in verbose progress banners.
    """
    dev = torch.device(device)
    if dev.type == "mps":
        raise RuntimeError("Apple Silicon MPS does not support float64 and is strictly banned.")
    if not isinstance(z0, torch.Tensor) or z0.dtype != torch.float64 or z0.ndim != 2:
        raise TypeError("z0 must be a 2D torch.float64 tensor of shape (N, D).")
    if not isinstance(s_state, torch.Tensor) or s_state.dtype != torch.float64:
        raise TypeError("s_state must be a torch.float64 tensor.")
    if eval_steps < 1 or chunk_size < 1 or step_divisor < 1:
        raise ValueError("eval_steps, chunk_size, and step_divisor must be integers >= 1.")
    if overflow_bound <= 0.0:
        raise ValueError(f"overflow_bound must be > 0, got {overflow_bound}.")

    n_total, dim = z0.shape
    sub_dt = float(dt) / float(step_divisor)

    s_state_dev = s_state.to(device=dev, dtype=torch.float64)
    mean_dev = (
        torch.zeros(dim, dtype=torch.float64, device=dev)
        if norm_mean is None
        else norm_mean.to(device=dev, dtype=torch.float64)
    )
    scale_dev = (
        s_state_dev
        if norm_scale is None
        else norm_scale.to(device=dev, dtype=torch.float64)
    )

    # Pre-allocate CPU output buffers
    traj_out = torch.empty((n_total, eval_steps + 1, dim), dtype=torch.float64)
    div_mask_out = torch.zeros(n_total, dtype=torch.bool)
    div_step_out = torch.full((n_total,), -1, dtype=torch.int64)
    valid_steps_out = torch.full((n_total,), eval_steps + 1, dtype=torch.int64)
    iters_out = torch.zeros((n_total, eval_steps), dtype=torch.int64)
    newton_out = torch.zeros(n_total, dtype=torch.int64)
    max_res_out = torch.zeros(n_total, dtype=torch.float64)

    t_start = time.perf_counter()
    if verbose:
        print(
            f"  [{tag}] Starting rollout: N={n_total}, steps={eval_steps} "
            f"(dt={sub_dt:g}, divisor={step_divisor}), chunk={chunk_size}, device={dev}",
            flush=True,
        )

    with torch.no_grad():
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            b = end - start
            z_curr = z0[start:end].to(device=dev, dtype=torch.float64)

            chunk_traj = torch.empty((b, eval_steps + 1, dim), dtype=torch.float64, device=dev)
            chunk_traj[:, 0, :] = z_curr

            ever_div = _check_overflow(z_curr, mean_dev, scale_dev, overflow_bound)
            div_step = torch.where(
                ever_div,
                torch.zeros(b, dtype=torch.int64, device=dev),
                torch.full((b,), -1, dtype=torch.int64, device=dev),
            )
            valid_steps = torch.where(
                ever_div,
                torch.zeros(b, dtype=torch.int64, device=dev),
                torch.full((b,), eval_steps + 1, dtype=torch.int64, device=dev),
            )
            chunk_iters = torch.zeros((b, eval_steps), dtype=torch.int64, device=dev)
            chunk_newton = torch.zeros(b, dtype=torch.int64, device=dev)
            chunk_max_res = torch.zeros(b, dtype=torch.float64, device=dev)

            for t in range(eval_steps):
                if bool(ever_div.all()):
                    chunk_traj[:, t + 1 :, :] = z_curr.unsqueeze(1)
                    break

                frame_iters = torch.zeros(b, dtype=torch.int64, device=dev)
                for _ in range(step_divisor):
                    if bool(ever_div.all()):
                        break

                    was_alive = ~ever_div
                    z_next_raw, step_tele = integrator.step(
                        z_t=z_curr,
                        dt=sub_dt,
                        f=f,
                        s_state=s_state_dev,
                    )

                    step_div = step_tele["diverged_mask"] | _check_overflow(
                        z_next_raw, mean_dev, scale_dev, overflow_bound
                    )
                    newly_dead = was_alive & step_div
                    ok_mask = was_alive & ~step_div

                    chunk_newton = chunk_newton + (was_alive & step_tele["newton_used"]).to(
                        torch.int64
                    )
                    if bool(newly_dead.any()):
                        div_step = torch.where(
                            newly_dead,
                            torch.full((b,), t + 1, dtype=torch.int64, device=dev),
                            div_step,
                        )
                        valid_steps = torch.where(
                            newly_dead,
                            torch.full((b,), t + 1, dtype=torch.int64, device=dev),
                            valid_steps,
                        )
                        ever_div = ever_div | newly_dead

                    if bool(ok_mask.any()):
                        frame_iters = torch.where(
                            ok_mask, frame_iters + step_tele["iters"], frame_iters
                        )
                        chunk_max_res = torch.where(
                            ok_mask,
                            torch.maximum(chunk_max_res, step_tele["max_res"]),
                            chunk_max_res,
                        )

                    z_curr = torch.where(ever_div.unsqueeze(-1), z_curr, z_next_raw)

                chunk_iters[:, t] = frame_iters
                chunk_traj[:, t + 1, :] = z_curr

            traj_out[start:end] = chunk_traj.cpu()
            div_mask_out[start:end] = ever_div.cpu()
            div_step_out[start:end] = div_step.cpu()
            valid_steps_out[start:end] = valid_steps.cpu()
            iters_out[start:end] = chunk_iters.cpu()
            newton_out[start:end] = chunk_newton.cpu()
            max_res_out[start:end] = chunk_max_res.cpu()

            if verbose:
                elapsed = time.perf_counter() - t_start
                n_div_so_far = int(div_mask_out[:end].sum().item())
                print(
                    f"  [{tag}] {end:3d}/{n_total} orbits done | div={n_div_so_far} | "
                    f"{elapsed:.1f}s{_gpu_vram_str(dev)}",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_start
    completion_rate = float((~div_mask_out).float().mean().item())
    return RolloutResult(
        trajectories=traj_out,
        diverged_mask=div_mask_out,
        diverge_step=div_step_out,
        valid_steps=valid_steps_out,
        iters_per_step=iters_out,
        newton_fallbacks=newton_out,
        max_res=max_res_out,
        completion_rate=completion_rate,
        wall_time_s=wall_s,
    )