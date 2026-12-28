"""Gate 6 Data Synthesis: Parallel FTLE-stratified 4D Double Pendulum dataset generator.

Pipeline:
1. Build the seeded 4D LHS pool spanning ``[energy_min, energy_max]`` via ``gate5_double_pendulum``.
2. Parallel Stage 1: Compute twin-trajectory FTLEs over ``ftle_horizon`` via float64 GLRK4.
3. Stratify finite FTLEs into Low / Mid / High tertiles (q33, q67) and deterministically
   assign exact 1/3-balanced counts to ``calib``, ``train``, ``val``, and ``test``.
4. Parallel Stage 2: Integrate each assigned orbit for ``eval_steps`` via float64 GLRK4,
   stream directly into chunked HDF5 files (with ``stratum_ids`` for ``eval/runner.py``),
   and write ``manifest.csv`` with per-orbit energy conservation telemetry.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gate5_double_pendulum import _ftle_worker, _init_worker, build_lhs_pool  # noqa: E402
from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator  # noqa: E402
from noethers_mandate.systems import DoublePendulum  # noqa: E402

STRATUM_NAMES = ("low", "mid", "high")
SPLIT_ORDER = ("calib", "train", "val", "test")


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def stratify_and_assign_splits(
    ftles: np.ndarray,
    splits_cfg: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[tuple[int, int]]], float, float]:
    """Assign pool indices into exact 1/3-balanced Low/Mid/High strata per split."""
    valid_idx = np.flatnonzero(np.isfinite(ftles))
    if valid_idx.size == 0:
        raise ValueError("No finite FTLE values available for stratification.")

    q33, q67 = [float(x) for x in np.quantile(ftles[valid_idx], [1.0 / 3.0, 2.0 / 3.0])]

    stratum_pools: list[np.ndarray] = [
        valid_idx[ftles[valid_idx] < q33],
        valid_idx[(ftles[valid_idx] >= q33) & (ftles[valid_idx] < q67)],
        valid_idx[ftles[valid_idx] >= q67],
    ]

    rng = np.random.default_rng(seed)
    for s in range(3):
        rng.shuffle(stratum_pools[s])

    total_per_stratum = 0
    for split_name in SPLIT_ORDER:
        n_split = int(splits_cfg[split_name])
        if n_split % 3 != 0:
            raise ValueError(f"Split '{split_name}' count ({n_split}) must be divisible by 3.")
        total_per_stratum += n_split // 3

    for s, pool in enumerate(stratum_pools):
        if pool.size < total_per_stratum:
            raise ValueError(
                f"Stratum '{STRATUM_NAMES[s]}' has only {pool.size} valid orbits, "
                f"need {total_per_stratum}. Increase candidate_pool_size."
            )

    cursors = [0, 0, 0]
    assignments: dict[str, list[tuple[int, int]]] = {}
    for split_name in SPLIT_ORDER:
        per_s = int(splits_cfg[split_name]) // 3
        items: list[tuple[int, int]] = []
        for s in range(3):
            chosen = stratum_pools[s][cursors[s] : cursors[s] + per_s]
            cursors[s] += per_s
            items.extend((int(idx), s) for idx in chosen)
        rng.shuffle(items)
        assignments[split_name] = items

    return assignments, q33, q67


def _stage2_rollout_worker(
    task: dict[str, Any],
) -> tuple[str, list[int], np.ndarray, np.ndarray, np.ndarray, int]:
    """Integrate one chunk of trajectories for eval_steps and compute energy telemetry."""
    split_name: str = task["split_name"]
    local_indices: list[int] = task["local_indices"]
    z0_chunk: np.ndarray = task["z0_chunk"]
    cfg: dict[str, Any] = task["cfg"]

    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    integrator = GLRK4Integrator(config=glrk_cfg)
    s_state = np.ones(sys_obj.dim, dtype=np.float64)
    traj, tel = integrator.rollout(
        z0=z0_chunk,
        dt=dt,
        n_steps=eval_steps,
        f=sys_obj.vector_field_np,
        s_state=s_state,
        jac_fn=sys_obj.jacobian_np,
    )
    n_div = int(np.sum(tel["diverged_mask"]))
    if n_div > 0:
        raise RuntimeError(
            f"Stage 2 GLRK4 diverged on {n_div}/{z0_chunk.shape[0]} orbits in split '{split_name}'."
        )

    b, t_len, dim = traj.shape
    flat = np.ascontiguousarray(traj.reshape(-1, dim))
    h_all = sys_obj.hamiltonian_np(flat).reshape(b, t_len)
    e0 = h_all[:, 0].copy()
    e_scale = np.maximum(np.abs(e0), 1e-8)
    max_rel_drift = np.max(np.abs(h_all - e0[:, None]) / e_scale[:, None], axis=1)

    return split_name, local_indices, traj, e0, max_rel_drift, n_div


def synthesize_dataset(
    cfg_path: Path,
    out_dir: Path,
    workers: int,
    chunk_size: int = 60,
    allow_candidate: bool = False,
) -> dict[str, Any]:
    """Run full Gate 6 parallel FTLE stratification and HDF5 trajectory synthesis."""
    raw_yaml = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw_yaml)
    if not allow_candidate and cfg.get("status") != "frozen":
        raise RuntimeError(
            f"Refusing Gate 6 synthesis on non-frozen config (status={cfg.get('status')!r})."
        )

    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    samp = cfg["sampling"]
    data_seed = int(samp["data_seed"])
    pool_size = int(samp["candidate_pool_size"])
    ftle_horizon = float(samp["ftle_horizon"])
    ftle_eps = float(samp["ftle_eps"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    t_eval = float(cfg["horizon"]["T_eval"])
    t_lam = float(cfg["horizon"]["characteristic_lyapunov_time"])
    git_commit = _get_git_commit()

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Gate 6 Data Synthesis: {sys_obj.name} ===", flush=True)
    print(
        f"dt={dt:g}, eval_steps={eval_steps} (T_eval={t_eval}), "
        f"pool={pool_size}, workers={workers}, out_dir={out_dir}",
        flush=True,
    )

    # --- Stage 1: Seeded LHS Pool & Parallel FTLE Computation ---
    pool = build_lhs_pool(
        sys_obj,
        pool_size=pool_size,
        e_min=float(samp["energy_min"]),
        e_max=float(samp["energy_max"]),
        seed=data_seed,
    )
    rng_dir = np.random.default_rng(data_seed + 1)
    dirs = rng_dir.standard_normal(size=(pool_size, sys_obj.dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    s1_tasks: list[dict[str, Any]] = []
    for cid, start in enumerate(range(0, pool_size, chunk_size)):
        end = min(start + chunk_size, pool_size)
        s1_tasks.append(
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
    s1_div = 0
    done_s1 = 0
    t0 = time.perf_counter()
    print(f"\n[Stage 1/2] Computing FTLEs for {pool_size} orbits (horizon={ftle_horizon:g})...", flush=True)

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_ftle_worker, t) for t in s1_tasks]
        for fut in as_completed(futs):
            cid, f_arr, _, n_div = fut.result()
            ftle_parts[cid] = f_arr
            s1_div += n_div
            done_s1 += f_arr.size
            elapsed = time.perf_counter() - t0
            eta = elapsed * (pool_size - done_s1) / max(done_s1, 1)
            print(
                f"  Stage 1 [{done_s1:4d}/{pool_size}] elapsed={elapsed:6.1f}s | "
                f"ETA={eta:6.1f}s | div={s1_div}",
                flush=True,
            )

    ftles_all = np.concatenate([ftle_parts[i] for i in range(len(s1_tasks))], axis=0)
    assignments, q33, q67 = stratify_and_assign_splits(
        ftles=ftles_all,
        splits_cfg=samp["splits"],
        seed=data_seed + 2,
    )
    print(
        f"Stratification complete: q33={q33:.5f}, q67={q67:.5f}, Stage 1 div={s1_div}/{pool_size}",
        flush=True,
    )

    # --- Stage 2: Pre-allocate HDF5 Files & Parallel Rollout Synthesis ---
    t_grid = np.arange(eval_steps + 1, dtype=np.float64) * dt
    t_chunk = min(1024, eval_steps + 1)
    h5_handles: dict[str, h5py.File] = {}
    s2_tasks: list[dict[str, Any]] = []
    manifest_rows: dict[tuple[str, int], dict[str, Any]] = {}
    total_synth = 0

    try:
        for split_name in SPLIT_ORDER:
            items = assignments[split_name]
            n_split = len(items)
            total_synth += n_split

            h5_path = out_dir / f"{split_name}.h5"
            f = h5py.File(h5_path, "w")
            f.attrs["system"] = sys_obj.name
            f.attrs["split"] = split_name
            f.attrs["git_commit"] = git_commit
            f.attrs["dt"] = dt
            f.attrs["eval_steps"] = eval_steps
            f.attrs["T_eval"] = t_eval
            f.attrs["characteristic_lyapunov_time"] = t_lam
            f.attrs["data_seed"] = data_seed
            f.attrs["ftle_q33"] = q33
            f.attrs["ftle_q67"] = q67
            f.attrs["config_yaml"] = raw_yaml

            f.create_dataset(
                "trajectories",
                shape=(n_split, eval_steps + 1, sys_obj.dim),
                chunks=(1, t_chunk, sys_obj.dim),
                dtype=np.float64,
            )
            f.create_dataset("t", data=t_grid, dtype=np.float64)
            f.create_dataset(
                "ftle",
                data=np.array([ftles_all[p_idx] for p_idx, _ in items], dtype=np.float64),
            )
            f.create_dataset(
                "stratum_ids",
                data=np.array([s_id for _, s_id in items], dtype=np.int64),
            )
            f.create_dataset("e0", shape=(n_split,), dtype=np.float64)
            f.create_dataset("completed_mask", data=np.ones(n_split, dtype=bool))
            h5_handles[split_name] = f

            for local_i, (p_idx, s_id) in enumerate(items):
                manifest_rows[(split_name, local_i)] = {
                    "split": split_name,
                    "local_idx": local_i,
                    "pool_idx": p_idx,
                    "stratum": STRATUM_NAMES[s_id],
                    "ftle": float(ftles_all[p_idx]),
                }

            for start in range(0, n_split, chunk_size):
                end = min(start + chunk_size, n_split)
                local_indices = list(range(start, end))
                pool_indices = [items[i][0] for i in local_indices]
                s2_tasks.append(
                    {
                        "split_name": split_name,
                        "local_indices": local_indices,
                        "z0_chunk": np.ascontiguousarray(pool[pool_indices]),
                        "cfg": cfg,
                    }
                )

        print(f"\n[Stage 2/2] Synthesizing {total_synth} trajectories ({eval_steps} steps each)...", flush=True)
        t1 = time.perf_counter()
        done_s2 = 0
        global_max_e_drift = 0.0

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_stage2_rollout_worker, t) for t in s2_tasks]
            for fut in as_completed(futs):
                split_name, local_indices, traj, e0, max_e, _ = fut.result()
                f = h5_handles[split_name]
                start_i, end_i = local_indices[0], local_indices[-1] + 1
                f["trajectories"][start_i:end_i] = traj
                f["e0"][start_i:end_i] = e0

                for k, loc_i in enumerate(local_indices):
                    row = manifest_rows[(split_name, loc_i)]
                    row["e0"] = float(e0[k])
                    row["max_rel_energy_drift"] = float(max_e[k])

                global_max_e_drift = max(global_max_e_drift, float(np.max(max_e)))
                done_s2 += len(local_indices)
                elapsed = time.perf_counter() - t1
                eta = elapsed * (total_synth - done_s2) / max(done_s2, 1)
                print(
                    f"  Stage 2 [{done_s2:4d}/{total_synth}] elapsed={elapsed:6.1f}s | "
                    f"ETA={eta:6.1f}s | max_dE={global_max_e_drift:.2e}",
                    flush=True,
                )
    finally:
        for f in h5_handles.values():
            f.close()

    manifest_path = out_dir / "manifest.csv"
    fieldnames = ["split", "local_idx", "pool_idx", "stratum", "ftle", "e0", "max_rel_energy_drift"]
    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in SPLIT_ORDER:
            for loc_i in range(len(assignments[split_name])):
                writer.writerow(manifest_rows[(split_name, loc_i)])

    print("\n=== Gate 6 Synthesis Complete ===", flush=True)
    print(f"Manifest written:   {manifest_path}", flush=True)
    print(f"Global max rel dE:  {global_max_e_drift:.3e}", flush=True)

    return {
        "out_dir": out_dir,
        "manifest_path": manifest_path,
        "q33": q33,
        "q67": q67,
        "global_max_e_drift": global_max_e_drift,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 6 Parallel Data Synthesis — 4D Double Pendulum")
    p.add_argument("--config", type=Path, default=Path("configs/double_pendulum.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("data/double_pendulum"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--chunk-size", type=int, default=60)
    args = p.parse_args()

    synthesize_dataset(
        cfg_path=args.config,
        out_dir=args.out_dir,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
