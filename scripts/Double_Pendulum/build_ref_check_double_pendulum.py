"""Build data/double_pendulum/ref_check.json per SoT Sections 5.3, 8.3 & 13.3.

Runs the True-Hamiltonian Implicit Midpoint Oracle baseline across all 180 test.h5
initial conditions, computes live GLRK4 energy floors, and logs per-stratum
manifold-aware trajectory errors using ``DoublePendulum.state_diff``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import torch
import yaml

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.systems import DoublePendulum

STRATUM_NAMES: dict[int, str] = {0: "low", 1: "mid", 2: "high"}


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def build_ref_check(
    cfg_path: Path,
    data_dir: Path,
    chunk_size: int = 60,
    device_arg: str = "auto",
) -> dict[str, Any]:
    """Run the Implicit Midpoint Oracle on test.h5 and write ref_check.json."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("status") != "frozen":
        raise RuntimeError(f"Expected frozen config, got status={cfg.get('status')!r}.")

    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    t_lam = float(cfg["horizon"]["characteristic_lyapunov_time"])
    short_idx = min(eval_steps, max(1, int(round(t_lam / dt))))

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "mps":
        raise RuntimeError("Apple Silicon MPS does not support float64 and is strictly banned.")

    s_state = torch.ones(sys_obj.dim, dtype=torch.float64, device=device)
    im_cfg = ImplicitMidpointConfig(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
        backward_mode="unrolled",
    )
    integrator = ImplicitMidpointIntegrator(config=im_cfg)

    test_h5 = data_dir / "test.h5"
    print(
        f"=== Building ref_check.json ({sys_obj.name} / test.h5 Oracle) ===\n"
        f"device={device}, dt={dt:g}, eval_steps={eval_steps}, chunk={chunk_size}",
        flush=True,
    )

    glrk4_max_drift = 0.0
    glrk4_drift_sum = 0.0
    oracle_max_drift = 0.0
    oracle_drift_sum = 0.0
    short_max_err = 0.0
    full_err_sum = 0.0
    total_points = 0
    total_diverged = 0
    total_newton = 0
    max_solver_res = 0.0
    all_admissible = True

    stratum_drift_sum: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    stratum_drift_max: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    stratum_err_sum: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    stratum_points: dict[int, int] = {0: 0, 1: 0, 2: 0}

    t_start = time.perf_counter()

    with h5py.File(test_h5, "r") as h5f:
        traj_gt_ds = h5f["trajectories"]
        init_e = h5f["e0"][:]
        strata = h5f["stratum_ids"][:]
        q33 = float(h5f.attrs["ftle_q33"])
        q67 = float(h5f.attrs["ftle_q67"])
        n_trajs = traj_gt_ds.shape[0]

        for start in range(0, n_trajs, chunk_size):
            end = min(start + chunk_size, n_trajs)
            gt_chunk = torch.from_numpy(traj_gt_ds[start:end]).to(device=device, dtype=torch.float64)
            e0 = torch.from_numpy(init_e[start:end]).to(device=device, dtype=torch.float64)
            e_scale = torch.clamp(torch.abs(e0), min=1e-8)
            chunk_strata = strata[start:end]

            with torch.no_grad():
                b, t_len, d = gt_chunk.shape

                flat_gt = gt_chunk.reshape(-1, d)
                h_gt = sys_obj.hamiltonian(flat_gt).reshape(b, t_len)
                rel_drift_gt = torch.abs(h_gt - e0[:, None]) / e_scale[:, None]
                glrk4_max_drift = max(glrk4_max_drift, float(rel_drift_gt.max().item()))
                glrk4_drift_sum += float(rel_drift_gt.sum().item())

                oracle_traj, tel = integrator.rollout(
                    z0=gt_chunk[:, 0, :],
                    dt=dt,
                    n_steps=eval_steps,
                    f=sys_obj.vector_field,
                    s_state=s_state,
                )

                total_diverged += int(tel["diverged_mask"].sum().item())
                total_newton += int(tel["newton_fallbacks"].sum().item())
                max_solver_res = max(max_solver_res, float(tel["max_res"].max().item()))

                flat_oracle = oracle_traj.reshape(-1, d)
                if not bool(sys_obj.is_admissible(flat_oracle).all().item()):
                    all_admissible = False

                h_oracle = sys_obj.hamiltonian(flat_oracle).reshape(b, t_len)
                rel_drift_oracle = torch.abs(h_oracle - e0[:, None]) / e_scale[:, None]

                diff_flat = sys_obj.state_diff(flat_oracle, flat_gt).reshape(b, t_len, d)
                traj_err = torch.linalg.norm(diff_flat, dim=-1)

                oracle_max_drift = max(oracle_max_drift, float(rel_drift_oracle.max().item()))
                oracle_drift_sum += float(rel_drift_oracle.sum().item())
                short_max_err = max(short_max_err, float(traj_err[:, : short_idx + 1].max().item()))
                full_err_sum += float(traj_err.sum().item())
                total_points += rel_drift_oracle.numel()

                for s_id in (0, 1, 2):
                    mask = torch.from_numpy(chunk_strata == s_id).to(device=device)
                    if bool(mask.any()):
                        s_drift = rel_drift_oracle[mask]
                        s_err = traj_err[mask]
                        stratum_drift_sum[s_id] += float(s_drift.sum().item())
                        stratum_drift_max[s_id] = max(
                            stratum_drift_max[s_id], float(s_drift.max().item())
                        )
                        stratum_err_sum[s_id] += float(s_err.sum().item())
                        stratum_points[s_id] += s_drift.numel()

            elapsed = time.perf_counter() - t_start
            print(f"  [Oracle test] {end:3d}/{n_trajs} done ({elapsed:.1f}s)", flush=True)

    per_stratum = {
        STRATUM_NAMES[s_id]: {
            "mean_rel_energy_drift": stratum_drift_sum[s_id] / max(stratum_points[s_id], 1),
            "max_rel_energy_drift": stratum_drift_max[s_id],
            "full_horizon_mean_l2_err": stratum_err_sum[s_id] / max(stratum_points[s_id], 1),
        }
        for s_id in (0, 1, 2)
    }

    ref_check: dict[str, Any] = {
        "system": sys_obj.name,
        "git_commit": _get_git_commit(),
        "data_seed": int(cfg["sampling"]["data_seed"]),
        "horizon": {
            "characteristic_lyapunov_time": t_lam,
            "T_eval": float(cfg["horizon"]["T_eval"]),
            "eval_steps": eval_steps,
            "ftle_tertiles": {"q33": q33, "q67": q67},
        },
        "glrk4_reference_check": {
            "test_split_floor": {
                "n_trajectories": n_trajs,
                "max_rel_energy_drift": glrk4_max_drift,
                "mean_rel_energy_drift": glrk4_drift_sum / max(total_points, 1),
            },
        },
        "oracle_midpoint_baseline": {
            "split": "test",
            "n_trajectories": n_trajs,
            "dt": dt,
            "eval_steps": eval_steps,
            "diverged_trajectories": total_diverged,
            "newton_fallbacks": total_newton,
            "max_solver_residual": max_solver_res,
            "max_rel_energy_drift": oracle_max_drift,
            "mean_rel_energy_drift": oracle_drift_sum / max(total_points, 1),
            "short_time_max_l2_err_1tlam": short_max_err,
            "full_horizon_mean_l2_err": full_err_sum / max(total_points, 1),
            "all_admissible": all_admissible,
            "per_stratum": per_stratum,
            "wall_time_sec": round(time.perf_counter() - t_start, 2),
        },
        "locked_config": cfg,
    }

    out_path = data_dir / "ref_check.json"
    out_path.write_text(json.dumps(ref_check, indent=2), encoding="utf-8")
    print(f"\nSaved SoT-compliant reference check to {out_path}")
    print(
        f"  GLRK4  (test.h5) max/mean dE: "
        f"{glrk4_max_drift:.3e} / {glrk4_drift_sum / max(total_points, 1):.3e}"
    )
    print(
        f"  Oracle (test.h5) max/mean dE: "
        f"{oracle_max_drift:.3e} / {oracle_drift_sum / max(total_points, 1):.3e} "
        f"| div={total_diverged} | newton={total_newton}"
    )
    return ref_check


def main() -> None:
    p = argparse.ArgumentParser(description="Build ref_check.json — 4D Double Pendulum")
    p.add_argument("--config", type=Path, default=Path("configs/double_pendulum.yaml"))
    p.add_argument("--data-dir", type=Path, default=Path("data/double_pendulum"))
    p.add_argument("--chunk-size", type=int, default=60)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    build_ref_check(
        cfg_path=args.config,
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
        device_arg=args.device,
    )


if __name__ == "__main__":
    main()
