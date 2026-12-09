"""Universe-agnostic float64 metric kernels for The Grand Autopsy (Metrics 3–8).

All functions operate on CPU/GPU ``torch.float64`` tensors, strictly respect
pre-blowup trajectory prefixes (``valid_steps``), and dispatch system-specific
invariants automatically via ``HamiltonianSystem`` capability hooks.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy.stats import norm, qmc, wasserstein_distance

from noethers_mandate.integrators.implicit_midpoint import ImplicitMidpointIntegrator
from noethers_mandate.systems.base import HamiltonianSystem

VectorFieldFn = Callable[[torch.Tensor], torch.Tensor]
STRATUM_NAMES: dict[int, str] = {0: "low", 1: "mid", 2: "high"}


# ----------------------------------------------------------------------
# Prefix & Stratum Aggregation Helpers
# ----------------------------------------------------------------------
def _prefix_mask(valid_steps: torch.Tensor, t_len: int) -> torch.Tensor:
    """Return boolean mask ``(N, T)`` where ``mask[i, t]`` is True iff ``t < valid_steps[i]``."""
    t_idx = torch.arange(t_len, device=valid_steps.device).unsqueeze(0)
    return t_idx < valid_steps.unsqueeze(1)


def _summarize_series(
    values: torch.Tensor,
    valid_steps: torch.Tensor,
    strata: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute overall and per-stratum mean, max (over valid prefix) and completed endpoint."""
    n_traj, t_len = values.shape
    mask = _prefix_mask(valid_steps, t_len)
    completed = valid_steps >= t_len

    def _stats(sub_mask: torch.Tensor, sub_comp: torch.Tensor, sub_vals: torch.Tensor) -> dict[str, float]:
        if not bool(sub_mask.any()):
            return {"mean": float("nan"), "max": float("nan"), "endpoint_mean": float("nan")}
        valid_vals = sub_vals[sub_mask]
        ep = float(sub_vals[sub_comp, -1].mean().item()) if bool(sub_comp.any()) else float("nan")
        return {
            "mean": float(valid_vals.mean().item()),
            "max": float(valid_vals.max().item()),
            "endpoint_mean": ep,
        }

    out: dict[str, Any] = _stats(mask, completed, values)
    if strata is not None:
        per_stratum: dict[str, dict[str, float]] = {}
        for s_id, s_name in STRATUM_NAMES.items():
            sel = strata == s_id
            if bool(sel.any()):
                per_stratum[s_name] = _stats(mask[sel], completed[sel], values[sel])
        out["per_stratum"] = per_stratum
    return out


# ----------------------------------------------------------------------
# Metric 3: Energy Conservation Audit & Instantaneous Conservation Residuals
# ----------------------------------------------------------------------
def compute_energy_metrics(
    system: HamiltonianSystem,
    z_pred: torch.Tensor,
    valid_steps: torch.Tensor,
    strata: torch.Tensor | None = None,
    model: Any | None = None,
    chunk_size: int = 30,
    device: torch.device | str = "cpu",
) -> dict[str, dict[str, Any]]:
    """Compute Metric 3 physical energy drift (abs + signed) and learned H_theta drift."""
    dev = torch.device(device)
    n_traj, t_len, dim = z_pred.shape
    z0 = z_pred[:, 0, :]

    e_true = torch.empty((n_traj, t_len), dtype=torch.float64)
    e_scale = torch.empty((n_traj,), dtype=torch.float64)

    has_learned_h = model is not None and callable(getattr(model, "hamiltonian", None))
    e_learned = torch.empty((n_traj, t_len), dtype=torch.float64) if has_learned_h else None

    eval_batch = 4096
    with torch.no_grad():
        for start in range(0, n_traj, chunk_size):
            end = min(start + chunk_size, n_traj)
            b = end - start
            z_chunk = z_pred[start:end]
            e_scale[start:end] = system.energy_scale(
                z_chunk[:, 0, :].to(device=dev, dtype=torch.float64)
            ).cpu()

            flat_cpu = z_chunk.reshape(b * t_len, dim)
            h_t_chunks: list[torch.Tensor] = []
            h_th_chunks: list[torch.Tensor] = []
            for p0 in range(0, flat_cpu.shape[0], eval_batch):
                p1 = min(p0 + eval_batch, flat_cpu.shape[0])
                zb = flat_cpu[p0:p1].to(device=dev, dtype=torch.float64)
                h_t_chunks.append(system.hamiltonian(zb).cpu())
                if e_learned is not None:
                    h_th_chunks.append(model.hamiltonian(zb).cpu())

            e_true[start:end] = torch.cat(h_t_chunks, dim=0).reshape(b, t_len)
            if e_learned is not None:
                e_learned[start:end] = torch.cat(h_th_chunks, dim=0).reshape(b, t_len)

    signed_true = (e_true - e_true[:, :1]) / e_scale[:, None]
    abs_true = signed_true.abs()

    scalars: dict[str, Any] = {
        "true_energy_drift": _summarize_series(abs_true, valid_steps, strata),
        "signed_energy_drift": _summarize_series(signed_true, valid_steps, strata),
    }
    arrays: dict[str, torch.Tensor] = {
        "rel_energy_drift_true": abs_true,
        "signed_energy_drift_true": signed_true,
    }

    if e_learned is not None:
        abs_learned = (e_learned - e_learned[:, :1]).abs() / e_scale[:, None]
        scalars["learned_energy_drift"] = _summarize_series(abs_learned, valid_steps, strata)
        arrays["rel_energy_drift_learned"] = abs_learned

    return {"scalars": scalars, "arrays": arrays}


def compute_conservation_residuals(
    system: HamiltonianSystem,
    z_gt: torch.Tensor,
    f: VectorFieldFn,
    samples_per_traj: int = 250,
    chunk_size: int = 30,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute instantaneous Poisson/energy residual R_H and Noether momentum residuals."""
    dev = torch.device(device)
    n_traj, t_len, dim = z_gt.shape
    n_samp = min(samples_per_traj, t_len)
    t_idx = torch.linspace(0, t_len - 1, steps=n_samp).round().long()
    z_sub = z_gt[:, t_idx, :].reshape(n_traj * n_samp, dim)

    # Probe whether secondary invariants exist
    probe_inv = system.secondary_invariants(z_gt[:1, 0, :])
    has_lin_mom = "linear_momentum" in probe_inv
    has_ang_mom = "axial_angular_momentum" in probe_inv

    r_h_list: list[torch.Tensor] = []
    r_p_list: list[torch.Tensor] = []
    r_lz_list: list[torch.Tensor] = []

    batch_pts = 1024
    for start in range(0, z_sub.shape[0], batch_pts):
        end = min(start + batch_pts, z_sub.shape[0])
        zb = z_sub[start:end].to(device=dev, dtype=torch.float64).detach().requires_grad_(True)

        with torch.enable_grad():
            h_true = system.hamiltonian(zb)
            grad_h = torch.autograd.grad(h_true.sum(), zb, create_graph=False)[0]

        with torch.no_grad():
            f_val = f(zb.detach())
            r_h = (grad_h.detach() * f_val).sum(dim=1).abs()
            r_h_list.append(r_h.cpu())

            if has_lin_mom:
                # Total force residual ||dP/dt||_2 = ||sum_i dp_i/dt||_2
                dp = f_val[:, system.dof :].reshape(-1, system.dof // 3, 3)
                r_p = torch.linalg.norm(dp.sum(dim=1), dim=-1)
                r_p_list.append(r_p.cpu())

        if has_ang_mom:
            zb_lz = z_sub[start:end].to(device=dev, dtype=torch.float64).detach().requires_grad_(True)
            with torch.enable_grad():
                lz = system.secondary_invariants(zb_lz)["axial_angular_momentum"]
                grad_lz = torch.autograd.grad(lz.sum(), zb_lz, create_graph=False)[0]
            with torch.no_grad():
                r_lz = (grad_lz.detach() * f_val).sum(dim=1).abs()
                r_lz_list.append(r_lz.cpu())

    all_rh = torch.cat(r_h_list, dim=0)
    out: dict[str, float] = {
        "poisson_energy_residual_mean": float(all_rh.mean().item()),
        "poisson_energy_residual_max": float(all_rh.max().item()),
    }
    if r_p_list:
        all_rp = torch.cat(r_p_list, dim=0)
        out["total_force_residual_mean"] = float(all_rp.mean().item())
        out["total_force_residual_max"] = float(all_rp.max().item())
    if r_lz_list:
        all_rlz = torch.cat(r_lz_list, dim=0)
        out["poisson_lz_residual_mean"] = float(all_rlz.mean().item())
        out["poisson_lz_residual_max"] = float(all_rlz.max().item())
    return out


# ----------------------------------------------------------------------
# Metric 4: Passive Noether Momentum Audit
# ----------------------------------------------------------------------
def compute_noether_momentum_metrics(
    system: HamiltonianSystem,
    z_pred: torch.Tensor,
    valid_steps: torch.Tensor,
    strata: torch.Tensor | None = None,
    chunk_size: int = 30,
) -> dict[str, dict[str, Any]]:
    """Audit secondary Noether invariants (linear momentum P, axial L_z) when present."""
    probe = system.secondary_invariants(z_pred[:1, 0, :])
    if not probe:
        return {"scalars": {}, "arrays": {}}

    n_traj, t_len, dim = z_pred.shape
    scalars: dict[str, Any] = {}
    arrays: dict[str, torch.Tensor] = {}

    for inv_name in probe:
        drift = torch.empty((n_traj, t_len), dtype=torch.float64)
        with torch.no_grad():
            for start in range(0, n_traj, chunk_size):
                end = min(start + chunk_size, n_traj)
                b = end - start
                flat = z_pred[start:end].reshape(b * t_len, dim)
                inv_vals = system.secondary_invariants(flat)[inv_name]
                if inv_vals.ndim == 1:
                    inv_seq = inv_vals.reshape(b, t_len)
                    drift[start:end] = (inv_seq - inv_seq[:, :1]).abs()
                else:
                    k = inv_vals.shape[-1]
                    inv_seq = inv_vals.reshape(b, t_len, k)
                    drift[start:end] = torch.linalg.norm(inv_seq - inv_seq[:, :1, :], dim=-1)

        scalars[f"{inv_name}_drift"] = _summarize_series(drift, valid_steps, strata)
        arrays[f"{inv_name}_drift"] = drift

    return {"scalars": scalars, "arrays": arrays}


# ----------------------------------------------------------------------
# Metric 5: Dimension-Normalized Trajectory Fidelity & Predictability Horizon
# ----------------------------------------------------------------------
def compute_trajectory_fidelity(
    system: HamiltonianSystem,
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    s_state: torch.Tensor,
    valid_steps: torch.Tensor,
    dt: float,
    t_lambda: float,
    tau: float = 0.1,
    tau_sensitivity: tuple[float, ...] | list[float] = (0.01, 0.07, 0.1, 0.25, 0.5),
    strata: torch.Tensor | None = None,
    chunk_size: int = 30,
) -> dict[str, dict[str, Any]]:
    """Compute dimension-normalized RMS error e(t) and Predictability Horizon t_div."""
    n_traj, t_len, dim = z_pred.shape
    s_cpu = s_state.detach().cpu().to(dtype=torch.float64)
    rms_err = torch.empty((n_traj, t_len), dtype=torch.float64)

    with torch.no_grad():
        for start in range(0, n_traj, chunk_size):
            end = min(start + chunk_size, n_traj)
            b = end - start
            diff = system.state_diff(
                z_pred[start:end].reshape(b * t_len, dim),
                z_gt[start:end].reshape(b * t_len, dim),
            ).reshape(b, t_len, dim)
            scaled = diff / s_cpu
            rms_err[start:end] = torch.sqrt((scaled * scaled).mean(dim=-1))

    def _horizon_for_tau(thresh: float) -> tuple[torch.Tensor, dict[str, Any]]:
        t_div_steps = torch.empty((n_traj,), dtype=torch.float64)
        censored = torch.zeros((n_traj,), dtype=torch.bool)
        for i in range(n_traj):
            v = int(valid_steps[i].item())
            if v <= 0:
                t_div_steps[i] = 0.0
                continue
            crossed = torch.nonzero(rms_err[i, :v] > thresh, as_tuple=False).squeeze(-1)
            if crossed.numel() > 0:
                t_div_steps[i] = float(crossed[0].item())
            else:
                t_div_steps[i] = float(v - 1)
                if v >= t_len:
                    censored[i] = True

        t_phys = t_div_steps * float(dt)
        t_lyap = t_phys / float(t_lambda)

        def _dist_stats(vals: torch.Tensor) -> dict[str, float]:
            q25, q50, q75 = torch.quantile(
                vals, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
            ).tolist()
            return {
                "median": float(q50),
                "iqr": float(q75 - q25),
                "mean": float(vals.mean().item()),
                "std": float(vals.std(unbiased=False).item()),
            }

        summary: dict[str, Any] = {
            "tau": float(thresh),
            "physical": _dist_stats(t_phys),
            "lyapunov": _dist_stats(t_lyap),
            "right_censored_frac": float(censored.float().mean().item()),
        }
        if strata is not None:
            per_s: dict[str, dict[str, Any]] = {}
            for s_id, s_name in STRATUM_NAMES.items():
                sel = strata == s_id
                if bool(sel.any()):
                    per_s[s_name] = {
                        "physical": _dist_stats(t_phys[sel]),
                        "lyapunov": _dist_stats(t_lyap[sel]),
                    }
            summary["per_stratum"] = per_s
        return t_phys, summary

    primary_t_phys, primary_summary = _horizon_for_tau(tau)
    sensitivity: dict[str, dict[str, Any]] = {}
    for t_val in tau_sensitivity:
        _, s_sum = _horizon_for_tau(float(t_val))
        sensitivity[f"{float(t_val):g}"] = s_sum

    return {
        "scalars": {
            "rms_error": _summarize_series(rms_err, valid_steps, strata),
            "predictability_horizon": primary_summary,
            "predictability_horizon_sensitivity": sensitivity,
        },
        "arrays": {
            "rms_error": rms_err,
            "predictability_horizon_phys": primary_t_phys,
        },
    }


# ----------------------------------------------------------------------
# Metric 6: Gaussian-Mapped LHS 1D Sliced Wasserstein Distance
# ----------------------------------------------------------------------
def compute_sliced_wasserstein(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_scale: torch.Tensor,
    valid_steps: torch.Tensor,
    num_projections: int = 1000,
    max_samples: int = 20000,
    eval_seed: int = 69,
) -> float:
    """Compute 1D Sliced Wasserstein distance using Gaussian-mapped LHS on S^(D-1)."""
    n_traj, t_len, dim = z_pred.shape
    per_traj = max(1, math.ceil(max_samples / max(n_traj, 1)))
    t_grid = torch.linspace(0, t_len - 1, steps=min(per_traj, t_len)).round().long()

    mean_np = norm_mean.detach().cpu().numpy().astype(np.float64)
    scale_np = norm_scale.detach().cpu().numpy().astype(np.float64)

    gt_pts = z_gt[:, t_grid, :].reshape(-1, dim).detach().cpu().numpy().astype(np.float64)
    pred_chunks: list[np.ndarray] = []
    for i in range(n_traj):
        v = int(valid_steps[i].item())
        valid_t = t_grid[t_grid < v]
        if valid_t.numel() > 0:
            pred_chunks.append(z_pred[i, valid_t, :].detach().cpu().numpy().astype(np.float64))

    if not pred_chunks:
        return float("nan")

    pred_pts = np.concatenate(pred_chunks, axis=0)
    if gt_pts.shape[0] > max_samples:
        idx_gt = np.linspace(0, gt_pts.shape[0] - 1, max_samples).round().astype(np.int64)
        gt_pts = gt_pts[idx_gt]
    if pred_pts.shape[0] > max_samples:
        idx_pr = np.linspace(0, pred_pts.shape[0] - 1, max_samples).round().astype(np.int64)
        pred_pts = pred_pts[idx_pr]

    gt_std = (gt_pts - mean_np) / scale_np
    pred_std = (pred_pts - mean_np) / scale_np

    # Gaussian-mapped LHS onto S^(D-1) for isotropic unit projection directions
    sampler = qmc.LatinHypercube(d=dim, seed=eval_seed)
    u = np.clip(sampler.random(n=num_projections), 1e-12, 1.0 - 1e-12)
    dirs = norm.ppf(u).astype(np.float64)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)

    proj_gt = gt_std @ dirs.T      # (N_gt, K)
    proj_pred = pred_std @ dirs.T  # (N_pred, K)

    dists = [
        wasserstein_distance(proj_gt[:, k], proj_pred[:, k])
        for k in range(num_projections)
    ]
    return float(np.mean(dists))


# ----------------------------------------------------------------------
# Metric 7: Whole-Step Inference Latency
# ----------------------------------------------------------------------
def benchmark_step_latency(
    z_sample: torch.Tensor,
    dt: float,
    f: VectorFieldFn,
    integrator: ImplicitMidpointIntegrator,
    s_state: torch.Tensor,
    batch_size: int = 30,
    warmup_steps: int = 20,
    timed_steps: int = 100,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Benchmark synchronized whole-step (t -> t+1) Implicit Midpoint latency."""
    dev = torch.device(device)
    if dev.type == "mps":
        raise RuntimeError("Apple Silicon MPS does not support float64 and is strictly banned.")

    z_b = z_sample[:batch_size].to(device=dev, dtype=torch.float64)
    s_dev = s_state.to(device=dev, dtype=torch.float64)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    with torch.no_grad():
        for _ in range(warmup_steps):
            integrator.step(z_b, dt=dt, f=f, s_state=s_dev)
        _sync()

        times_ms: list[float] = []
        for _ in range(timed_steps):
            _sync()
            t0 = time.perf_counter()
            integrator.step(z_b, dt=dt, f=f, s_state=s_dev)
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=0)),
        "batch_size": int(z_b.shape[0]),
        "warmup_steps": int(warmup_steps),
        "timed_steps": int(timed_steps),
        "device": str(dev),
        "gpu_model": gpu_name,
    }


# ----------------------------------------------------------------------
# Metric 8: Relative Discrete Symplectic Form Violation
# ----------------------------------------------------------------------
def compute_symplectic_defect(
    system: HamiltonianSystem,
    z_pred: torch.Tensor,
    valid_steps: torch.Tensor,
    dt: float,
    f: VectorFieldFn,
    integrator: ImplicitMidpointIntegrator,
    s_state: torch.Tensor,
    samples_per_traj: int = 250,
    chunk_size: int = 30,
    device: torch.device | str = "cpu",
) -> dict[str, dict[str, Any]]:
    """Compute raw ||DPhi^T J DPhi - J||_F and relative defect / ||J||_F."""
    dev = torch.device(device)
    n_traj, t_len, dim = z_pred.shape
    n_samp = min(samples_per_traj, max(t_len - 1, 1))
    t_idx = torch.linspace(0, max(t_len - 2, 0), steps=n_samp).round().long()

    s_dev = s_state.to(device=dev, dtype=torch.float64)
    j_mat = system.symplectic_matrix(device=dev)
    j_norm = math.sqrt(float(dim))

    defects_raw = torch.full((n_traj, n_samp), float("nan"), dtype=torch.float64)
    defects_rel = torch.full((n_traj, n_samp), float("nan"), dtype=torch.float64)

    for start in range(0, n_traj, chunk_size):
        end = min(start + chunk_size, n_traj)
        b = end - start
        v_sub = valid_steps[start:end]  # (b,)

        # Gather (b, n_samp, dim) and mask out post-blowup timestamps
        z_grid = z_pred[start:end][:, t_idx, :]  # (b, n_samp, dim)
        valid_grid = t_idx.unsqueeze(0) < v_sub.unsqueeze(1)  # (b, n_samp)
        b_idx, s_idx = torch.nonzero(valid_grid, as_tuple=True)
        if b_idx.numel() == 0:
            continue

        pts = z_grid[b_idx, s_idx]  # (M, dim)
        sub_batch = 16

        raw_vals: list[torch.Tensor] = []
        for p0 in range(0, pts.shape[0], sub_batch):
            p1 = min(p0 + sub_batch, pts.shape[0])
            z_req = pts[p0:p1].to(device=dev, dtype=torch.float64).detach().requires_grad_(True)

            with torch.enable_grad():
                z_next, _ = integrator.step(z_req, dt=dt, f=f, s_state=s_dev)
                rows: list[torch.Tensor] = []
                for i in range(dim):
                    g_i = torch.autograd.grad(
                        outputs=z_next[:, i].sum(),
                        inputs=z_req,
                        retain_graph=(i < dim - 1),
                        create_graph=False,
                        allow_unused=True,
                    )[0]
                    if g_i is None:
                        g_i = torch.zeros_like(z_req)
                    rows.append(g_i.detach())
                dphi = torch.stack(rows, dim=1)  # (m, D, D)

            with torch.no_grad():
                # DPhi^T @ J @ DPhi - J
                err_mat = torch.matmul(dphi.transpose(1, 2), torch.matmul(j_mat, dphi)) - j_mat
                eps_symp = torch.linalg.norm(err_mat, ord="fro", dim=(1, 2))
                raw_vals.append(eps_symp.cpu())

        all_raw = torch.cat(raw_vals, dim=0)
        defects_raw[start + b_idx, s_idx] = all_raw
        defects_rel[start + b_idx, s_idx] = all_raw / j_norm

    finite_raw = defects_raw[torch.isfinite(defects_raw)]
    finite_rel = defects_rel[torch.isfinite(defects_rel)]
    scalars = {
        "symplectic_defect_raw_mean": float(finite_raw.mean().item()) if finite_raw.numel() else float("nan"),
        "symplectic_defect_raw_max": float(finite_raw.max().item()) if finite_raw.numel() else float("nan"),
        "symplectic_defect_rel_mean": float(finite_rel.mean().item()) if finite_rel.numel() else float("nan"),
        "symplectic_defect_rel_max": float(finite_rel.max().item()) if finite_rel.numel() else float("nan"),
    }
    return {
        "scalars": scalars,
        "arrays": {
            "symplectic_defect_raw": defects_raw,
            "symplectic_defect_rel": defects_rel,
            "symplectic_sample_steps": t_idx,
        },
    }