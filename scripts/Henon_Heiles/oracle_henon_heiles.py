"""Gate 6 Phase 4: Implicit Midpoint Oracle baseline for 4D Hénon-Heiles.

Rolls out ImplicitMidpointIntegrator using the exact analytical HenonHeiles
vector field on calib.h5 (or val.h5) to establish the theoretical best-case
energy-drift and trajectory-error discretization floor.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import torch
import yaml

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.systems.henon_heiles import HenonHeiles

DATA_DIR = Path("data/henon_heiles")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 6 Phase 4: Oracle Baseline")
    parser.add_argument(
        "--split",
        type=str,
        choices=("calib", "val"),
        default="calib",
        help="Dataset split to evaluate (default: calib).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=60,
        help="Batch size per Implicit Midpoint rollout (default: 60).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/henon_heiles.yaml").read_text(encoding="utf-8"))
    sys = HenonHeiles.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    short_idx = int(round(10.0 / dt))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_state = torch.ones(sys.dim, dtype=torch.float64, device=device)

    im_cfg = ImplicitMidpointConfig(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
        backward_mode="unrolled",
    )
    integrator = ImplicitMidpointIntegrator(config=im_cfg)
    h5_path = DATA_DIR / f"{args.split}.h5"

    print(
        f"=== Gate 6 Phase 4: Oracle Baseline ({sys.name} / {args.split}.h5) ===\n"
        f"device={device}, dt={dt}, eval_steps={eval_steps}, chunk={args.chunk_size}"
    )

    max_rel_drift = 0.0
    mean_drift_sum = 0.0
    short_max_err = 0.0
    full_err_sum = 0.0
    total_points = 0
    total_diverged = 0
    total_newton_fallbacks = 0
    max_solver_res = 0.0
    all_admissible = True
    t_start = time.perf_counter()

    with h5py.File(h5_path, "r") as h5f:
        traj_gt_ds = h5f["trajectories"]
        init_e = h5f["initial_energies"][:]
        n_trajs = traj_gt_ds.shape[0]

        for start in range(0, n_trajs, args.chunk_size):
            end = min(start + args.chunk_size, n_trajs)
            gt_chunk = torch.from_numpy(traj_gt_ds[start:end]).to(
                device=device, dtype=torch.float64
            )
            z0 = gt_chunk[:, 0, :]

            with torch.no_grad():
                oracle_traj, tel = integrator.rollout(
                    z0=z0,
                    dt=dt,
                    n_steps=eval_steps,
                    f=sys.vector_field,
                    s_state=s_state,
                )

                total_diverged += int(tel["diverged_mask"].sum().item())
                total_newton_fallbacks += int(tel["newton_fallbacks"].sum().item())
                max_solver_res = max(max_solver_res, float(tel["max_res"].max().item()))

                b, t_len, d = oracle_traj.shape
                flat = oracle_traj.reshape(-1, d)
                if not bool(sys.is_admissible(flat).all().item()):
                    all_admissible = False

                h_vals = sys.hamiltonian(flat).reshape(b, t_len)
                e0 = torch.from_numpy(init_e[start:end]).to(
                    device=device, dtype=torch.float64
                )
                e_scale = torch.clamp(torch.abs(e0), min=1e-8)
                rel_drift = torch.abs(h_vals - e0[:, None]) / e_scale[:, None]

                traj_err = torch.linalg.norm(oracle_traj - gt_chunk, dim=-1)

                max_rel_drift = max(max_rel_drift, float(rel_drift.max().item()))
                mean_drift_sum += float(rel_drift.sum().item())
                short_max_err = max(
                    short_max_err, float(traj_err[:, : short_idx + 1].max().item())
                )
                full_err_sum += float(traj_err.sum().item())
                total_points += rel_drift.numel()

            elapsed = time.perf_counter() - t_start
            print(f"  [Oracle {args.split}] {end:3d}/{n_trajs} done ({elapsed:.1f}s)")

    summary = {
        "system": sys.name,
        "split": args.split,
        "dt": dt,
        "eval_steps": eval_steps,
        "diverged_trajectories": total_diverged,
        "newton_fallbacks": total_newton_fallbacks,
        "max_solver_residual": max_solver_res,
        "max_rel_energy_drift": max_rel_drift,
        "mean_rel_energy_drift": mean_drift_sum / max(total_points, 1),
        "short_time_max_l2_err_t10": short_max_err,
        "full_horizon_mean_l2_err": full_err_sum / max(total_points, 1),
        "all_admissible": all_admissible,
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
    }

    out_path = DATA_DIR / f"oracle_baseline_{args.split}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Oracle Baseline Summary ---")
    for k, v in summary.items():
        print(f"  {k:28s}: {v}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()