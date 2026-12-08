"""Pre-Game Calibration CLI (Stages A, B, and C) on calib.h5 in strict float64.

Implements Section 10 of ``SoT.md``:
- Stage A: Offline CPU smoke test across all 10 (arch, mode) pairs (1 forward,
  1 2nd-order backward, and 1 Implicit Midpoint step).
- Stage B: MLP Capacity-Ceiling Elbow Sweep (Phase 1 Symplectic derivative
  fitting on ``calib.h5`` across depths {2, 3, 4} x widths {64, 128, 256}).
- Stage C: KAN Depth Pilots (Phase 1 Symplectic derivative fitting on ``calib.h5``
  at depths {2, 3}, auto-sizing hidden width to hit the Stage B param ceiling
  at maximum basis resolution).

Strictly never opens ``train.h5``, ``val.h5``, or ``test.h5``.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml
from noethers_mandate.systems import build_system

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import (
    VALID_ARCHITECTURES,
    VALID_MODES,
    build_model,
)
from noethers_mandate.training.checkpoints import make_dataloader_seeding, seed_everything
from noethers_mandate.training.losses import derivative_loss
from noethers_mandate.systems import build_system

# Default max resolutions used when sizing Stage C KANs to the Stage B ceiling
_STAGE_C_MAX_RES: dict[str, tuple[str, int]] = {
    "bspline_kan": ("grid_size", 10),
    "cheb_kan": ("degree", 8),
    "fourier_kan": ("harmonics", 8),
    "wav_kan": ("num_wavelets", 8),
}


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)

def _resolve_periodic_periods(system: str) -> tuple[float | None, ...] | None:
    cfg_path = Path("configs") / f"{system}.yaml"
    if not cfg_path.is_file():
        return None
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return build_system(cfg).periodic_periods


def _compute_analytical_dz(z_np: np.ndarray, system: str, attrs: dict[str, Any]) -> np.ndarray:
    """Compute exact analytical derivatives dz/dt in float64 via the system registry."""
    cfg_path = Path("configs") / f"{system}.yaml"
    if "config_yaml" in attrs:
        cfg = yaml.safe_load(str(attrs["config_yaml"]))
    elif cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {"system": system, "physics": dict(attrs)}

    sys_obj = build_system(cfg)
    orig_shape = z_np.shape
    flat = np.ascontiguousarray(z_np.reshape(-1, orig_shape[-1]), dtype=np.float64)
    dz_flat = np.empty_like(flat)
    chunk = 4096
    for start in range(0, flat.shape[0], chunk):
        end = min(start + chunk, flat.shape[0])
        dz_flat[start:end] = sys_obj.vector_field_np(flat[start:end])
    return dz_flat.reshape(orig_shape)


def _load_calib_h5(
    h5_path: Path,
    seed: int,
    system: str = "henon_heiles",
    val_frac: float = 0.20,
    stride: int = 1,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Load ``calib.h5`` and perform a trajectory-level 80/20 split.

    Stratifies explicitly on ``stratum_ids`` when present in the HDF5 file;
    falls back to a flat random permutation otherwise.
    Returns ``(z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv)`` in ``torch.float64``.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")
    if not h5_path.is_file():
        raise FileNotFoundError(f"Calibration HDF5 not found: {h5_path}")

    with h5py.File(h5_path, "r") as fh:
        keys = list(fh.keys())
        z_key = next((k for k in ("z", "states", "trajectories", "q_p") if k in fh), None)
        if z_key is None:
            raise KeyError(f"Could not find state dataset in {h5_path}. Available keys: {keys}")

        z_np = np.asarray(fh[z_key][:], dtype=np.float64)
        dz_key = next((k for k in ("dz", "derivatives", "dz_dt", "dq_dp") if k in fh), None)
        if dz_key is not None:
            dz_np = np.asarray(fh[dz_key][:], dtype=np.float64)
        else:
            dz_np = _compute_analytical_dz(z_np, system=system, attrs=dict(fh.attrs))

        stratum_key = next((k for k in ("stratum_ids", "stratum") if k in fh), None)
        stratum_ids = np.asarray(fh[stratum_key][:]) if stratum_key is not None else None

        if "completed_mask" in fh:
            mask = np.asarray(fh["completed_mask"][:], dtype=bool)
            z_np = z_np[mask]
            dz_np = dz_np[mask]
            if stratum_ids is not None:
                stratum_ids = stratum_ids[mask]

    if z_np.ndim != 3 or dz_np.shape != z_np.shape:
        raise ValueError(
            f"Expected (N_traj, T, D) arrays in {h5_path}, got z={z_np.shape}, dz={dz_np.shape}."
        )

    if stride > 1:
        z_np = z_np[:, ::stride, :]
        dz_np = dz_np[:, ::stride, :]

    n_traj, _, dim = z_np.shape
    rng = np.random.default_rng(seed)

    if stratum_ids is not None:
        tr_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        for s_id in np.unique(stratum_ids):
            s_idx = np.flatnonzero(stratum_ids == s_id)
            perm_s = rng.permutation(s_idx)
            n_val_s = max(1, int(round(val_frac * len(s_idx))))
            val_parts.append(perm_s[:n_val_s])
            tr_parts.append(perm_s[n_val_s:])
        val_idx = np.concatenate(val_parts)
        tr_idx = np.concatenate(tr_parts)
    else:
        perm = rng.permutation(n_traj)
        n_val = max(1, int(round(val_frac * n_traj)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

    z_tr = torch.from_numpy(z_np[tr_idx].reshape(-1, dim))
    dz_tr = torch.from_numpy(dz_np[tr_idx].reshape(-1, dim))
    z_va = torch.from_numpy(z_np[val_idx].reshape(-1, dim))
    dz_va = torch.from_numpy(dz_np[val_idx].reshape(-1, dim))

    mean = z_tr.mean(dim=0)
    scale = z_tr.std(dim=0).clamp_min(1e-6)
    s_deriv = dz_tr.std(dim=0).clamp_min(1e-6)
    return z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv


def _train_phase1_calib(
    model: nn.Module,
    z_tr: torch.Tensor,
    dz_tr: torch.Tensor,
    z_va: torch.Tensor,
    dz_va: torch.Tensor,
    s_deriv: torch.Tensor,
    seed: int,
    max_epochs: int = 50,
    patience: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    l1_weight: float = 1e-4,
    entropy_weight: float = 1e-4,
    tag: str = "",
    verbose: bool = True,
    device: torch.device = torch.device("cpu"),
) -> tuple[float, int, float, str]:
    """Run Phase 1 (Gradient Anchor) on calib split; return (best_val_mse, best_ep, wall_s, status)."""
    worker_fn, gen = make_dataloader_seeding(seed)
    tr_loader = DataLoader(
        TensorDataset(z_tr, dz_tr),
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=worker_fn,
        generator=gen,
    )
    va_loader = DataLoader(TensorDataset(z_va, dz_va), batch_size=batch_size, shuffle=False)

    model = model.to(device)
    s_deriv = s_deriv.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    best_val = math.inf
    best_ep = 0
    stall = 0
    t0 = time.perf_counter()
    prefix = f"[{tag}] " if tag else ""

    for epoch in range(1, max_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_mse_sum = 0.0
        n_tr = 0

        for zb, dzb in tr_loader:
            zb, dzb = zb.to(device), dzb.to(device)
            opt.zero_grad(set_to_none=True)
            out = derivative_loss(
                model, zb, dzb, s_deriv, l1_weight=l1_weight, entropy_weight=entropy_weight
            )
            if not torch.isfinite(out.total):
                if verbose:
                    print(
                        f"    {prefix}ep {epoch:02d}/{max_epochs} | DIVERGED (non-finite loss)",
                        flush=True,
                    )
                return best_val, best_ep, time.perf_counter() - t0, "diverged"
            out.total.backward()
            if not all(
                torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
            ):
                if verbose:
                    print(
                        f"    {prefix}ep {epoch:02d}/{max_epochs} | DIVERGED (non-finite grad)",
                        flush=True,
                    )
                return best_val, best_ep, time.perf_counter() - t0, "diverged"
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_mse_sum += float(out.data_loss.detach().item())
            n_tr += 1

        tr_mse = tr_mse_sum / float(max(n_tr, 1))

        model.eval()
        val_sum = 0.0
        n_b = 0
        for zb, dzb in va_loader:
            zb, dzb = zb.to(device), dzb.to(device)
            out_v = derivative_loss(model, zb, dzb, s_deriv)
            val_sum += float(out_v.data_loss.detach().item())
            n_b += 1
        val_mse = val_sum / float(max(n_b, 1))

        is_best = val_mse < best_val
        if is_best:
            best_val = val_mse
            best_ep = epoch
            stall = 0
        else:
            stall += 1

        if verbose:
            ep_s = time.perf_counter() - t_ep
            elapsed = time.perf_counter() - t0
            best_tag = " *BEST*" if is_best else ""
            print(
                f"    {prefix}ep {epoch:02d}/{max_epochs} | tr_mse={tr_mse:.4e} | "
                f"val_mse={val_mse:.4e} | stall={stall:02d}/{patience} | "
                f"{ep_s:.1f}s (total {elapsed:.1f}s){best_tag}",
                flush=True,
            )

        if stall >= patience:
            if verbose:
                print(
                    f"    {prefix}Early stop at ep {epoch:02d} (best={best_val:.4e} @ ep {best_ep:02d})",
                    flush=True,
                )
            break

    return best_val, best_ep, time.perf_counter() - t0, "ok"


def _solve_kan_width_for_ceiling(
    arch: str,
    depth: int,
    in_dim: int,
    param_ceiling: int,
    periodic_periods: tuple[float | None, ...] | None = None,
) -> tuple[list[int], int, int]:
    res_key, max_res = _STAGE_C_MAX_RES[arch]
    best_w = 1
    best_params = 0

    for w in range(2, 257):
        cfg = {"hidden_dims": [w] * depth, res_key: max_res}
        m = build_model(
            arch,
            "symplectic",
            in_dim=in_dim,
            config=cfg,
            periodic_periods=periodic_periods,
        )
        n_params = m.engine.count_allocated_params()
        if n_params <= param_ceiling:
            best_w = w
            best_params = n_params
        else:
            break

    return [best_w] * depth, max_res, best_params


def _append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or (path.stat().st_size == 0)
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_stage_a(in_dim: int, dt: float, seed: int) -> None:
    """Stage A: 1 forward, 1 2nd-order backward, and 1 Implicit Midpoint step across all 10 variants."""
    print(f"=== Stage A: Local CPU Smoke Test (in_dim={in_dim}, dt={dt}, seed={seed}) ===", flush=True)
    sample_cfgs: dict[str, dict[str, Any]] = {
        "mlp": {"hidden_dim": 16, "num_hidden_layers": 2},
        "bspline_kan": {"hidden_dims": [8], "grid_size": 5},
        "cheb_kan": {"hidden_dims": [8], "degree": 4},
        "fourier_kan": {"hidden_dims": [8], "harmonics": 4},
        "wav_kan": {"hidden_dims": [8], "num_wavelets": 4},
    }
    integrator = ImplicitMidpointIntegrator(ImplicitMidpointConfig(backward_mode="unrolled"))
    s_state = torch.ones(in_dim, dtype=torch.float64)

    for arch in VALID_ARCHITECTURES:
        for mode in VALID_MODES:
            seed_everything(seed)
            model = build_model(arch, mode, in_dim=in_dim, config=sample_cfgs[arch])
            z0 = torch.randn((4, in_dim), dtype=torch.float64)
            z1, stats = integrator.step(z0, dt=dt, f=model, s_state=s_state)
            assert z1.dtype == torch.float64 and torch.isfinite(z1).all()
            (z1**2).sum().backward()
            finite_grads = all(
                torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
            )
            assert finite_grads, f"Non-finite gradient in {arch}_{mode}"
            iters = (
                stats.get("iterations", stats.get("iters", 0))
                if isinstance(stats, dict)
                else getattr(stats, "iterations", 0)
            )
            max_res = (
                stats.get("max_residual", stats.get("max_res", 0.0))
                if isinstance(stats, dict)
                else getattr(stats, "max_residual", 0.0)
            )
            iters_val = int(iters.max().item()) if isinstance(iters, torch.Tensor) else int(iters)
            res_val = float(max_res.max().item()) if isinstance(max_res, torch.Tensor) else float(max_res)
            print(
                f"  [PASS] {arch:12s} | {mode:13s} | params={model.engine.count_allocated_params():5d} "
                f"| iters={iters_val} | max_res={res_val:.2e}",
                flush=True,
            )
    print("=== Stage A PASSED (10/10 variants) ===", flush=True)


def run_stage_b(args: argparse.Namespace) -> None:
    """Stage B: MLP Capacity-Ceiling Elbow Sweep on calib.h5."""
    verbose = not getattr(args, "quiet", False)
    stride = int(getattr(args, "stride", 1))
    batch_size = int(getattr(args, "batch_size", 256))
    device = _resolve_device(getattr(args, "device", "auto"))

    z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv = _load_calib_h5(
        Path(args.calib_h5), seed=args.seed, system=args.system, stride=stride
    )
    in_dim = z_tr.shape[1]
    periodic_periods = _resolve_periodic_periods(args.system)

    if args.subset:
        grid = [tuple(int(x) for x in tok.split("x")) for tok in args.subset.split(",")]
    else:
        grid = [(d, w) for d in (2, 3, 4) for w in (64, 128, 256)]

    fields = ["system", "depth", "width", "params", "best_val_mse", "best_epoch", "wall_s", "status"]
    out_csv = Path(args.out_csv)

    print(
        f"=== Stage B: MLP Elbow Sweep ({args.system}, {len(grid)} configs, "
        f"device={device}, stride={stride}, batch_size={batch_size}, "
        f"train_states={len(z_tr):,}, val_states={len(z_va):,}, seed={args.seed}) ===",
        flush=True,
    )
    for idx, (depth, width) in enumerate(grid, start=1):
        seed_everything(args.seed)
        model = build_model(
            "mlp",
            "symplectic",
            in_dim=in_dim,
            config={"hidden_dim": width, "num_hidden_layers": depth},
            mean=mean,
            scale=scale,
            periodic_periods=periodic_periods,
        )
        n_params = model.engine.count_allocated_params()
        tag = f"MLP {depth}x{width}"
        print(
            f"  --> ({idx}/{len(grid)}) Starting [{tag}] | params={n_params:,} | max_epochs={args.epochs}",
            flush=True,
        )
        val_mse, best_ep, wall_s, status = _train_phase1_calib(
            model,
            z_tr,
            dz_tr,
            z_va,
            dz_va,
            s_deriv,
            seed=args.seed,
            max_epochs=args.epochs,
            batch_size=batch_size,
            tag=tag,
            verbose=verbose,
            device=device,
        )
        row = {
            "system": args.system,
            "depth": depth,
            "width": width,
            "params": n_params,
            "best_val_mse": f"{val_mse:.6e}",
            "best_epoch": best_ep,
            "wall_s": f"{wall_s:.2f}",
            "status": status,
        }
        _append_csv(out_csv, fields, row)
        print(
            f"  [DONE {tag:9s}] params={n_params:7d} | best_val_mse={val_mse:.4e} "
            f"(ep {best_ep:02d}) | {wall_s:.1f}s | {status}",
            flush=True,
        )


def run_stage_c(args: argparse.Namespace) -> None:
    """Stage C: KAN Depth Pilots sized to the Stage B parameter ceiling."""
    if args.param_ceiling is None or args.param_ceiling <= 0:
        raise ValueError("Stage C requires --param-ceiling (the frozen Stage B MLP parameter count).")

    verbose = not getattr(args, "quiet", False)
    stride = int(getattr(args, "stride", 1))
    batch_size = int(getattr(args, "batch_size", 256))
    device = _resolve_device(getattr(args, "device", "auto"))

    z_tr, dz_tr, z_va, dz_va, mean, scale, s_deriv = _load_calib_h5(
        Path(args.calib_h5), seed=args.seed, system=args.system, stride=stride
    )
    in_dim = z_tr.shape[1]
    periodic_periods = _resolve_periodic_periods(args.system)

    if args.subset:
        jobs = [(tok.split(":")[0], int(tok.split(":")[1])) for tok in args.subset.split(",")]
    else:
        jobs = [(a, d) for a in _STAGE_C_MAX_RES for d in (2, 3)]

    fields = [
        "system",
        "arch",
        "depth",
        "hidden_dims",
        "max_res",
        "params",
        "param_ceiling",
        "best_val_mse",
        "best_epoch",
        "wall_s",
        "status",
    ]
    out_csv = Path(args.out_csv)

    print(
        f"=== Stage C: KAN Depth Pilots ({args.system}, ceiling={args.param_ceiling:,}, "
        f"{len(jobs)} jobs, device={device}, stride={stride}, batch_size={batch_size}, "
        f"train_states={len(z_tr):,}, val_states={len(z_va):,}, seed={args.seed}) ===",
        flush=True,
    )
    for idx, (arch, depth) in enumerate(jobs, start=1):
        hidden_dims, max_res, n_params = _solve_kan_width_for_ceiling(
            arch, depth, in_dim, args.param_ceiling, periodic_periods=periodic_periods
        )
        res_key, _ = _STAGE_C_MAX_RES[arch]
        seed_everything(args.seed)
        model = build_model(
            arch,
            "symplectic",
            in_dim=in_dim,
            config={"hidden_dims": hidden_dims, res_key: max_res},
            mean=mean,
            scale=scale,
            periodic_periods=periodic_periods
        )
        tag = f"{arch} d={depth}"
        print(
            f"  --> ({idx}/{len(jobs)}) Starting [{tag}] | dims={hidden_dims} res={max_res} "
            f"| params={n_params:,}/{args.param_ceiling:,} | max_epochs={args.epochs}",
            flush=True,
        )
        val_mse, best_ep, wall_s, status = _train_phase1_calib(
            model,
            z_tr,
            dz_tr,
            z_va,
            dz_va,
            s_deriv,
            seed=args.seed,
            max_epochs=args.epochs,
            batch_size=batch_size,
            tag=tag,
            verbose=verbose,
            device=device,
        )
        row = {
            "system": args.system,
            "arch": arch,
            "depth": depth,
            "hidden_dims": str(hidden_dims),
            "max_res": max_res,
            "params": n_params,
            "param_ceiling": args.param_ceiling,
            "best_val_mse": f"{val_mse:.6e}",
            "best_epoch": best_ep,
            "wall_s": f"{wall_s:.2f}",
            "status": status,
        }
        _append_csv(out_csv, fields, row)
        print(
            f"  [DONE {tag:15s}] dims={hidden_dims} res={max_res} params={n_params:7d} "
            f"| best_val_mse={val_mse:.4e} (ep {best_ep:02d}) | {wall_s:.1f}s | {status}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="The Noether Mandate — Pre-Game Calibration CLI")
    parser.add_argument("--stage", choices=("A", "B", "C"), required=True)
    parser.add_argument("--system", default="henon_heiles")
    parser.add_argument("--calib-h5", default="data/henon_heiles/calib.h5")
    parser.add_argument("--in-dim", type=int, default=4, help="Used by Stage A smoke test.")
    parser.add_argument("--dt", type=float, default=0.01, help="Used by Stage A smoke test.")
    parser.add_argument("--seed", type=int, default=69, help="Locked calib_seed.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1, help="Temporal stride along trajectories.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size for Phase 1.")
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'auto', 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="Stage B: '4x256,3x256' | Stage C: 'wav_kan:2,wav_kan:3'",
    )
    parser.add_argument("--param-ceiling", type=int, default=None, help="Required for Stage C.")
    parser.add_argument("--out-csv", default="calib_results.csv")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch progress lines.")
    args = parser.parse_args()

    if args.stage == "A":
        run_stage_a(in_dim=args.in_dim, dt=args.dt, seed=args.seed)
    elif args.stage == "B":
        run_stage_b(args)
    else:
        run_stage_c(args)


if __name__ == "__main__":
    main()