"""Gate 5 Pre-Generation Bridge: Parallel FTLE stratification & T_lambda lock (60D LJ).

Distributes twin-trajectory GLRK4 FTLE integration across CPU cores with strict
1-thread-per-worker pinning, checks for periodic box saturation, and computes
T_lambda, candidate eval_steps (5x / 7x / 10x T_lambda), and estimated HDF5 size.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gate4_lennard_jones import equilibrate_ics, sample_admissible_ics  # noqa: E402
from noethers_mandate.integrators.glrk4 import GLRK4Config, glrk4_step  # noqa: E402
from noethers_mandate.systems.lennard_jones import LennardJones  # noqa: E402


def _init_worker() -> None:
    """Pin each worker process to 1 thread to prevent OpenMP/PyTorch core thrashing."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _ftle_worker(task: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Equilibrate and evolve one chunk of twin trajectories for FTLE estimation."""
    chunk_id: int = task["chunk_id"]
    cfg: dict[str, Any] = task["cfg"]
    z0_raw: np.ndarray = task["z0_raw"]
    dirs: np.ndarray = task["dirs"]
    ftle_horizon: float = task["ftle_horizon"]
    ftle_eps: float = task["ftle_eps"]

    lj = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    equil_time = float(cfg["sampling"]["equil_time"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    z0 = equilibrate_ics(lj, z0_raw, dt=dt, equil_time=equil_time, glrk_cfg=glrk_cfg)
    z0_twin = z0 + ftle_eps * dirs

    b, dim = z0.shape
    n_steps = int(round(ftle_horizon / dt))
    t_actual = n_steps * dt
    s_state = np.ones(dim, dtype=np.float64)

    z_curr = np.concatenate((z0, z0_twin), axis=0)
    ever_div = np.zeros(2 * b, dtype=np.bool_)

    for _ in range(n_steps):
        z_curr, tele = glrk4_step(
            z_t=z_curr,
            dt=dt,
            f=lj.vector_field_np,
            s_state=s_state,
            config=glrk_cfg,
            jac_fn=lj.jacobian_np,
        )
        ever_div |= tele["diverged_mask"]

    pair_div = ever_div[:b] | ever_div[b:]
    n_div = int(np.sum(pair_div))

    with torch.no_grad():
        diff = lj.state_diff(
            torch.from_numpy(np.ascontiguousarray(z_curr[b:])),
            torch.from_numpy(np.ascontiguousarray(z_curr[:b])),
        ).numpy()

    final_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-300)
    ftles = np.log(final_dist / ftle_eps) / t_actual
    ftles[pair_div] = np.nan
    final_dist[pair_div] = np.nan
    return chunk_id, ftles, final_dist, n_div


def _build_thermal_pool(
    lj: LennardJones,
    pool_size: int,
    t_min: float,
    t_max: float,
    seed: int,
) -> np.ndarray:
    """Sample pool_size admissible ICs spanning [t_min, t_max] uniformly in temperature."""
    rng = np.random.default_rng(seed)
    temps = rng.uniform(t_min, t_max, size=pool_size)
    z0_all = np.empty((pool_size, lj.dim), dtype=np.float64)
    for i, temp in enumerate(temps):
        z0_all[i] = sample_admissible_ics(lj, n_trajs=1, temperature=float(temp), seed=seed + 1000 + i)[0]
    return z0_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5 Parallel FTLE & T_lambda Calibration (60D LJ)")
    parser.add_argument("--config", type=Path, default=Path("configs/lennard_jones.yaml"))
    parser.add_argument("--l-box", type=float, default=None, help="Override L_box (e.g. 5.5 or 6.0).")
    parser.add_argument("--pool-size", type=int, default=240, help="Candidate pool size (default: 240).")
    parser.add_argument("--ftle-horizon", type=float, default=5.0, help="FTLE time window (default: 5.0).")
    parser.add_argument("--chunk-size", type=int, default=16, help="Orbits per worker chunk (default: 16).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.l_box is not None:
        cfg["physics"]["l_box"] = float(args.l_box)

    lj = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    samp = cfg["sampling"]
    data_seed = int(samp["data_seed"])
    t_min = float(samp["temp_min"])
    t_max = float(samp["temp_max"])
    ftle_eps = float(samp["ftle_eps"])
    pool_size = int(args.pool_size)

    print(f"=== Gate 5 Parallel FTLE Calibration: {lj.name} ===", flush=True)
    print(
        f"L_box={lj.l_box} (rho={lj.params['density']:.4f}), dt={dt}, T=[{t_min}, {t_max}], "
        f"pool={pool_size}, ftle_horizon={args.ftle_horizon}, workers={args.workers}",
        flush=True,
    )

    z0_raw = _build_thermal_pool(lj, pool_size=pool_size, t_min=t_min, t_max=t_max, seed=data_seed)
    rng = np.random.default_rng(data_seed + 1)
    dirs = rng.standard_normal(size=(pool_size, lj.dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    tasks: list[dict[str, Any]] = []
    for chunk_id, start in enumerate(range(0, pool_size, args.chunk_size)):
        end = min(start + args.chunk_size, pool_size)
        tasks.append(
            {
                "chunk_id": chunk_id,
                "cfg": cfg,
                "z0_raw": z0_raw[start:end],
                "dirs": dirs[start:end],
                "ftle_horizon": args.ftle_horizon,
                "ftle_eps": ftle_eps,
            }
        )

    ftle_parts: dict[int, np.ndarray] = {}
    dist_parts: dict[int, np.ndarray] = {}
    total_div = 0
    done_orbits = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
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

    q33, q50, q67 = np.quantile(valid_ftles, [1.0 / 3.0, 0.5, 2.0 / 3.0])
    chaotic = valid_ftles[valid_ftles >= q33]
    pos_chaotic = chaotic[chaotic > 0.0]
    median_lambda = float(np.median(pos_chaotic))
    t_lambda = 1.0 / median_lambda

    print("\n--- Gate 5 Summary ---")
    print(f"L_box / density:      {lj.l_box} / {lj.params['density']:.4f}")
    print(f"Diverged pairs:       {total_div} / {pool_size}")
    print(f"Final ||dz|| med/max: {np.median(valid_dists):.3e} / {np.max(valid_dists):.3e}")
    print(f"FTLE min / max:       {np.min(valid_ftles):.5f} / {np.max(valid_ftles):.5f}")
    print(f"FTLE tertiles (q33):  {q33:.5f}  (Low / Mid cutoff)")
    print(f"FTLE median   (q50):  {q50:.5f}")
    print(f"FTLE tertiles (q67):  {q67:.5f}  (Mid / High cutoff)")
    print(f"Median chaotic FTLE:  {median_lambda:.5f}  (Mid + High strata)")
    print(f"Char. Lyapunov T_lam: {t_lambda:.4f} physical time units")

    print("\n--- Candidate Evaluation Horizons (5 to 10 T_lambda) ---")
    for mult in (5, 7, 10):
        t_eval = mult * t_lambda
        eval_steps = int(np.floor(t_eval / dt))
        est_gb = (1380 * (eval_steps + 1) * lj.dim * 8) / (1024.0**3)
        print(
            f"  {mult:2d} * T_lambda -> T_eval = {t_eval:7.3f} -> "
            f"eval_steps = {eval_steps:6d} (~{est_gb:5.1f} GB total HDF5)"
        )


if __name__ == "__main__":
    main()