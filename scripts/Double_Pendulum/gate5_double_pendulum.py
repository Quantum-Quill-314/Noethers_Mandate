"""Gate 5 Pre-Generation Bridge: Parallel FTLE stratification & T_lambda lock (4D Double Pendulum).

Builds a seeded Latin Hypercube candidate pool uniformly spanning ``[energy_min, energy_max]``,
evolves twin trajectories in parallel via float64 GLRK4, audits manifold-aware final separation
for saturation, verifies Low/Mid/High tertile separation, and computes Characteristic Lyapunov
Time (T_lambda) alongside candidate evaluation horizons (5x / 7x / 10x T_lambda).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import qmc

from noethers_mandate.integrators.glrk4 import GLRK4Config, glrk4_step
from noethers_mandate.systems import DoublePendulum

_TWO_PI: float = 2.0 * math.pi


def _init_worker() -> None:
    """Pin each worker process to 1 thread to prevent OpenMP/PyTorch core thrashing."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def build_lhs_pool(
    sys_obj: DoublePendulum,
    pool_size: int,
    e_min: float,
    e_max: float,
    seed: int,
) -> np.ndarray:
    """Build an admissible 4D LHS pool with exact shell energies in ``[e_min, e_max]``.

    Samples ``(E_target, theta1, theta2, phi)`` via 4D Latin Hypercube Sampling,
    rejects classically forbidden configurations where ``E_target - V(theta) <= 1e-3``,
    and scales the momentum unit vector ``(cos(phi), sin(phi))`` analytically so
    ``H_true(z) == E_target`` to machine precision.
    """
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}.")
    if not (0.0 < e_min < e_max):
        raise ValueError(f"Expected 0 < e_min < e_max, got e_min={e_min}, e_max={e_max}.")

    l_bounds = np.array([e_min, -math.pi, -math.pi, 0.0], dtype=np.float64)
    u_bounds = np.array([e_max, math.pi, math.pi, _TWO_PI], dtype=np.float64)
    sampler = qmc.LatinHypercube(d=4, seed=seed)

    accepted: list[np.ndarray] = []
    total_drawn = 0
    batch_draw = max(2048, pool_size * 2)

    while sum(chunk.shape[0] for chunk in accepted) < pool_size:
        raw = sampler.random(n=batch_draw)
        cand = qmc.scale(raw, l_bounds, u_bounds).astype(np.float64)
        total_drawn += cand.shape[0]

        e_target = cand[:, 0]
        th1 = cand[:, 1]
        th2 = cand[:, 2]
        phi = cand[:, 3]

        zeros = np.zeros_like(th1)
        z_zero_p = np.stack((th1, th2, zeros, zeros), axis=1)
        v_vals = sys_obj.hamiltonian_np(z_zero_p)
        t_target = e_target - v_vals
        mask = t_target > 1e-3
        if not np.any(mask):
            continue

        th1_ok = th1[mask]
        th2_ok = th2[mask]
        u1 = np.cos(phi[mask])
        u2 = np.sin(phi[mask])
        z_unit_p = np.stack((th1_ok, th2_ok, u1, u2), axis=1)
        t_unit = sys_obj.hamiltonian_np(z_unit_p) - v_vals[mask]

        scale = np.sqrt(t_target[mask] / t_unit)
        z_ok = np.stack((th1_ok, th2_ok, scale * u1, scale * u2), axis=1).astype(np.float64)
        accepted.append(z_ok)

    pool = np.ascontiguousarray(np.concatenate(accepted, axis=0)[:pool_size], dtype=np.float64)
    accept_rate = 100.0 * pool.shape[0] / max(total_drawn, 1)
    print(f"LHS Pool: {pool.shape[0]} admissible ICs drawn ({accept_rate:.1f}% acceptance).", flush=True)
    return pool


def _ftle_worker(task: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Evolve one chunk of base + perturbed-twin orbits via GLRK4 to compute FTLEs."""
    chunk_id: int = task["chunk_id"]
    cfg: dict[str, Any] = task["cfg"]
    z0: np.ndarray = task["z0"]
    dirs: np.ndarray = task["dirs"]
    ftle_horizon: float = task["ftle_horizon"]
    ftle_eps: float = task["ftle_eps"]

    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    b, dim = z0.shape
    n_steps = max(1, int(round(ftle_horizon / dt)))
    t_actual = n_steps * dt
    s_state = np.ones(dim, dtype=np.float64)

    z0_twin = z0 + ftle_eps * dirs
    z_curr = np.concatenate((z0, z0_twin), axis=0)
    ever_div = np.zeros(2 * b, dtype=np.bool_)

    for _ in range(n_steps):
        z_curr, tele = glrk4_step(
            z_t=z_curr,
            dt=dt,
            f=sys_obj.vector_field_np,
            s_state=s_state,
            config=glrk_cfg,
            jac_fn=sys_obj.jacobian_np,
        )
        ever_div |= tele["diverged_mask"]

    pair_div = ever_div[:b] | ever_div[b:]
    n_div = int(np.sum(pair_div))

    with torch.no_grad():
        diff = sys_obj.state_diff(
            torch.from_numpy(np.ascontiguousarray(z_curr[b:])),
            torch.from_numpy(np.ascontiguousarray(z_curr[:b])),
        ).numpy()

    final_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-300)
    ftles = np.log(final_dist / ftle_eps) / t_actual
    ftles[pair_div] = np.nan
    final_dist[pair_div] = np.nan
    return chunk_id, ftles, final_dist, n_div


def run_gate5(
    cfg_path: Path,
    pool_size_override: int | None = None,
    ftle_horizon_override: float | None = None,
    chunk_size: int = 100,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run parallel Gate 5 FTLE stratification and T_lambda calibration."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    samp = cfg["sampling"]

    data_seed = int(samp["data_seed"])
    e_min = float(samp["energy_min"])
    e_max = float(samp["energy_max"])
    ftle_eps = float(samp["ftle_eps"])
    pool_size = int(pool_size_override) if pool_size_override is not None else int(samp["candidate_pool_size"])
    ftle_horizon = (
        float(ftle_horizon_override)
        if ftle_horizon_override is not None
        else float(samp["ftle_horizon"])
    )
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 4) - 1)

    print(f"=== Gate 5 Parallel FTLE Calibration: {sys_obj.name} ===", flush=True)
    print(
        f"dt={dt:g}, E=[{e_min}, {e_max}], pool={pool_size}, "
        f"ftle_horizon={ftle_horizon:g}, eps={ftle_eps:.1e}, workers={n_workers}",
        flush=True,
    )

    pool = build_lhs_pool(sys_obj, pool_size=pool_size, e_min=e_min, e_max=e_max, seed=data_seed)
    rng = np.random.default_rng(data_seed + 1)
    dirs = rng.standard_normal(size=(pool_size, sys_obj.dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    tasks: list[dict[str, Any]] = []
    for cid, start in enumerate(range(0, pool_size, chunk_size)):
        end = min(start + chunk_size, pool_size)
        tasks.append(
            {
                "chunk_id": cid,
                "cfg": cfg,
                "z0": pool[start:end],
                "dirs": dirs[start:end],
                "ftle_horizon": ftle_horizon,
                "ftle_eps": ftle_eps,
            }
        )

    ftle_parts: dict[int, np.ndarray] = {}
    dist_parts: dict[int, np.ndarray] = {}
    total_div = 0
    done_orbits = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futures = [ex.submit(_ftle_worker, t) for t in tasks]
        for fut in as_completed(futures):
            cid, f_arr, d_arr, n_div = fut.result()
            ftle_parts[cid] = f_arr
            dist_parts[cid] = d_arr
            total_div += n_div
            done_orbits += f_arr.size
            elapsed = time.perf_counter() - t0
            eta = elapsed * (pool_size - done_orbits) / max(done_orbits, 1)
            print(
                f"  [{done_orbits:4d}/{pool_size}] elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s | div={total_div}",
                flush=True,
            )

    ftles = np.concatenate([ftle_parts[i] for i in range(len(tasks))])
    dists = np.concatenate([dist_parts[i] for i in range(len(tasks))])
    valid = np.isfinite(ftles)
    valid_ftles = ftles[valid]
    valid_dists = dists[valid]

    q33, q50, q67 = [float(x) for x in np.quantile(valid_ftles, [1.0 / 3.0, 0.5, 2.0 / 3.0])]
    chaotic = valid_ftles[valid_ftles >= q33]
    pos_chaotic = chaotic[chaotic > 0.0]
    median_lambda = float(np.median(pos_chaotic))
    t_lambda = 1.0 / median_lambda

    p50_d, p90_d, max_d = (
        float(np.median(valid_dists)),
        float(np.quantile(valid_dists, 0.90)),
        float(np.max(valid_dists)),
    )

    print("\n--- Gate 5 Summary ---")
    print(f"Diverged pairs:            {total_div} / {pool_size}")
    print(f"Final ||dz|| med/p90/max:  {p50_d:.3e} / {p90_d:.3e} / {max_d:.3e}")
    print(f"FTLE min / max:            {float(np.min(valid_ftles)):.5f} / {float(np.max(valid_ftles)):.5f}")
    print(f"FTLE tertiles (q33):       {q33:.5f}  (Low / Mid cutoff)")
    print(f"FTLE median   (q50):       {q50:.5f}")
    print(f"FTLE tertiles (q67):       {q67:.5f}  (Mid / High cutoff)")
    print(f"Median chaotic FTLE:       {median_lambda:.5f}  (Mid + High strata)")
    print(f"Char. Lyapunov T_lam:      {t_lambda:.4f} physical time units")

    print("\n--- Candidate Evaluation Horizons (5 to 10 T_lambda) ---")
    for mult in (5, 7, 10):
        t_eval = mult * t_lambda
        eval_steps = int(np.floor(t_eval / dt))
        est_mb = (1380 * (eval_steps + 1) * sys_obj.dim * 8) / (1024.0**2)
        print(
            f"  {mult:2d} * T_lambda -> T_eval = {t_eval:7.3f} -> "
            f"eval_steps = {eval_steps:6d} (~{est_mb:6.1f} MB total HDF5)"
        )

    return {
        "diverged_pairs": total_div,
        "q33": q33,
        "q50": q50,
        "q67": q67,
        "median_lambda_chaotic": median_lambda,
        "t_lambda": t_lambda,
        "final_dist_med": p50_d,
        "final_dist_p90": p90_d,
        "final_dist_max": max_d,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 5 Parallel FTLE & T_lambda Calibration (4D DP)")
    p.add_argument("--config", type=Path, default=Path("configs/double_pendulum.yaml"))
    p.add_argument("--pool-size", type=int, default=None, help="Override candidate_pool_size.")
    p.add_argument("--ftle-horizon", type=float, default=None, help="Override ftle_horizon.")
    p.add_argument("--chunk-size", type=int, default=100, help="Orbits per worker chunk.")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = p.parse_args()

    run_gate5(
        cfg_path=args.config,
        pool_size_override=args.pool_size,
        ftle_horizon_override=args.ftle_horizon,
        chunk_size=args.chunk_size,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
