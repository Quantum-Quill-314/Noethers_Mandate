"""Gate 6 Data Synthesis: Parallel FTLE-stratified 60D Lennard-Jones dataset generator.

Pipeline:
1. Sample ``candidate_pool_size`` admissible ICs across ``[temp_min, temp_max]``.
2. Parallel Stage 1: Equilibrate each IC (NVE burn-in) and compute its twin-trajectory
   FTLE over ``ftle_horizon``, returning both ``z0_eq`` and ``ftle`` so equilibration
   is never repeated.
3. Stratify finite FTLEs into Low / Mid / High tertiles (q33, q67) and deterministically
   assign exact 1/3-balanced counts to ``calib``, ``train``, ``val``, and ``test``.
4. Parallel Stage 2: Integrate each assigned orbit for ``eval_steps`` via float64 GLRK4,
   stream directly into chunked HDF5 files, and write ``manifest.csv`` with per-orbit
   energy and linear-momentum conservation telemetry.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gate4_lennard_jones import equilibrate_ics, sample_admissible_ics  # noqa: E402
from noethers_mandate.integrators.glrk4 import (  # noqa: E402
    GLRK4Config,
    GLRK4Integrator,
    glrk4_step,
)
from noethers_mandate.systems.lennard_jones import LennardJones  # noqa: E402

STRATUM_NAMES = ("low", "mid", "high")
SPLIT_ORDER = ("calib", "train", "val", "test")


def _init_worker() -> None:
    """Pin each worker process to 1 thread to prevent OpenMP/PyTorch core thrashing."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _build_thermal_pool(
    lj: LennardJones,
    pool_size: int,
    t_min: float,
    t_max: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pool_size admissible ICs spanning [t_min, t_max] uniformly in temperature."""
    rng = np.random.default_rng(seed)
    temps = rng.uniform(t_min, t_max, size=pool_size)
    z0_all = np.empty((pool_size, lj.dim), dtype=np.float64)
    for i, temp in enumerate(temps):
        z0_all[i] = sample_admissible_ics(
            lj, n_trajs=1, temperature=float(temp), seed=seed + 1000 + i
        )[0]
    return z0_all, temps


def _stage1_ftle_worker(
    task: dict[str, Any],
) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Equilibrate one chunk of ICs and compute twin-trajectory FTLEs."""
    chunk_id: int = task["chunk_id"]
    cfg: dict[str, Any] = task["cfg"]
    z0_raw: np.ndarray = task["z0_raw"]
    dirs: np.ndarray = task["dirs"]

    lj = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    equil_time = float(cfg["sampling"]["equil_time"])
    ftle_horizon = float(cfg["sampling"]["ftle_horizon"])
    ftle_eps = float(cfg["sampling"]["ftle_eps"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    z0_eq = equilibrate_ics(lj, z0_raw, dt=dt, equil_time=equil_time, glrk_cfg=glrk_cfg)
    z0_twin = z0_eq + ftle_eps * dirs

    b, dim = z0_eq.shape
    n_steps = int(round(ftle_horizon / dt))
    t_actual = n_steps * dt
    s_state = np.ones(dim, dtype=np.float64)

    z_curr = np.concatenate((z0_eq, z0_twin), axis=0)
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
    return chunk_id, z0_eq, ftles, n_div


def stratify_and_assign_splits(
    ftles: np.ndarray,
    splits_cfg: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[tuple[int, int]]], float, float]:
    """Assign pool indices into exact 1/3-balanced Low/Mid/High strata per split.

    Returns ``(assignments, q33, q67)`` where ``assignments[split]`` is a list of
    ``(pool_idx, stratum_id)`` tuples with ``stratum_id in {0, 1, 2}``.
    """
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
        # Shuffle within each split so strata are interleaved on disk
        rng.shuffle(items)
        assignments[split_name] = items

    return assignments, q33, q67


def _stage2_rollout_worker(
    task: dict[str, Any],
) -> tuple[str, list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Integrate one chunk of trajectories for eval_steps and compute invariant telemetry."""
    split_name: str = task["split_name"]
    local_indices: list[int] = task["local_indices"]
    z0_chunk: np.ndarray = task["z0_chunk"]
    cfg: dict[str, Any] = task["cfg"]

    lj = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    integrator = GLRK4Integrator(config=glrk_cfg)
    s_state = np.ones(lj.dim, dtype=np.float64)
    traj, tel = integrator.rollout(
        z0=z0_chunk,
        dt=dt,
        n_steps=eval_steps,
        f=lj.vector_field_np,
        s_state=s_state,
        jac_fn=lj.jacobian_np,
    )
    n_div = int(np.sum(tel["diverged_mask"]))
    if n_div > 0:
        raise RuntimeError(
            f"Stage 2 GLRK4 diverged on {n_div}/{z0_chunk.shape[0]} orbits in split '{split_name}'."
        )

    b, t_len, dim = traj.shape
    flat = np.ascontiguousarray(traj.reshape(-1, dim))
    h_all = lj.hamiltonian_np(flat).reshape(b, t_len)
    e0 = h_all[:, 0].copy()
    e_scale = np.maximum(np.abs(e0), 1e-8)
    max_rel_drift = np.max(np.abs(h_all - e0[:, None]) / e_scale[:, None], axis=1)

    with torch.no_grad():
        p_all = (
            lj.secondary_invariants(torch.from_numpy(flat))["linear_momentum"]
            .numpy()
            .reshape(b, t_len, 3)
        )
    max_mom_drift = np.max(np.linalg.norm(p_all - p_all[:, :1, :], axis=-1), axis=1)

    return split_name, local_indices, traj, e0, max_rel_drift, max_mom_drift, n_div


def synthesize_dataset(
    cfg_path: Path,
    out_dir: Path,
    workers: int,
    chunk_size: int = 8,
    allow_candidate: bool = False,
) -> dict[str, Any]:
    """Run full Gate 6 parallel FTLE stratification and HDF5 trajectory synthesis."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not allow_candidate and cfg.get("status") != "frozen":
        raise RuntimeError(
            f"Refusing Gate 6 synthesis on non-frozen config (status={cfg.get('status')!r})."
        )

    lj = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    samp = cfg["sampling"]
    data_seed = int(samp["data_seed"])
    pool_size = int(samp["candidate_pool_size"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    t_eval = float(cfg["horizon"]["T_eval"])
    t_lam = float(cfg["horizon"]["characteristic_lyapunov_time"])

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Gate 6 Data Synthesis: {lj.name} ===", flush=True)
    print(
        f"L_box={lj.l_box}, dt={dt}, eval_steps={eval_steps} (T_eval={t_eval}), "
        f"pool={pool_size}, workers={workers}, out_dir={out_dir}",
        flush=True,
    )

    # --- Stage 1: Pool Generation, Equilibration & FTLE ---
    z0_raw, temps = _build_thermal_pool(
        lj,
        pool_size=pool_size,
        t_min=float(samp["temp_min"]),
        t_max=float(samp["temp_max"]),
        seed=data_seed,
    )
    rng_dir = np.random.default_rng(data_seed + 1)
    dirs = rng_dir.standard_normal(size=(pool_size, lj.dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    s1_tasks: list[dict[str, Any]] = []
    for cid, start in enumerate(range(0, pool_size, chunk_size)):
        end = min(start + chunk_size, pool_size)
        s1_tasks.append(
            {
                "chunk_id": cid,
                "cfg": cfg,
                "z0_raw": z0_raw[start:end],
                "dirs": dirs[start:end],
            }
        )

    z0_eq_parts: dict[int, np.ndarray] = {}
    ftle_parts: dict[int, np.ndarray] = {}
    s1_div = 0
    done_s1 = 0
    t0 = time.perf_counter()
    print(f"\n[Stage 1/2] Equilibrating & computing FTLEs for {pool_size} orbits...", flush=True)

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_stage1_ftle_worker, t) for t in s1_tasks]
        for fut in as_completed(futs):
            cid, z_eq, f_arr, n_div = fut.result()
            z0_eq_parts[cid] = z_eq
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

    z0_eq_all = np.concatenate([z0_eq_parts[i] for i in range(len(s1_tasks))], axis=0)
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

    # --- Stage 2: Pre-allocate HDF5 files & Parallel Synthesis ---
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
            f.attrs["system"] = lj.name
            f.attrs["split"] = split_name
            f.attrs["l_box"] = lj.l_box
            f.attrs["dt"] = dt
            f.attrs["eval_steps"] = eval_steps
            f.attrs["T_eval"] = t_eval
            f.attrs["characteristic_lyapunov_time"] = t_lam
            f.attrs["data_seed"] = data_seed
            f.attrs["ftle_q33"] = q33
            f.attrs["ftle_q67"] = q67

            f.create_dataset(
                "trajectories",
                shape=(n_split, eval_steps + 1, lj.dim),
                chunks=(1, t_chunk, lj.dim),
                dtype=np.float64,
            )
            f.create_dataset("t", data=t_grid, dtype=np.float64)
            f.create_dataset(
                "ftle",
                data=np.array([ftles_all[p_idx] for p_idx, _ in items], dtype=np.float64),
            )
            f.create_dataset(
                "stratum",
                data=np.array([s_id for _, s_id in items], dtype=np.int64),
            )
            f.create_dataset("e0", shape=(n_split,), dtype=np.float64)
            h5_handles[split_name] = f

            for local_i, (p_idx, s_id) in enumerate(items):
                manifest_rows[(split_name, local_i)] = {
                    "split": split_name,
                    "local_idx": local_i,
                    "pool_idx": p_idx,
                    "stratum": STRATUM_NAMES[s_id],
                    "ftle": float(ftles_all[p_idx]),
                    "temperature": float(temps[p_idx]),
                }

            for start in range(0, n_split, chunk_size):
                end = min(start + chunk_size, n_split)
                local_indices = list(range(start, end))
                pool_indices = [items[i][0] for i in local_indices]
                s2_tasks.append(
                    {
                        "split_name": split_name,
                        "local_indices": local_indices,
                        "z0_chunk": np.ascontiguousarray(z0_eq_all[pool_indices]),
                        "cfg": cfg,
                    }
                )

        print(f"\n[Stage 2/2] Synthesizing {total_synth} trajectories ({eval_steps} steps each)...", flush=True)
        t1 = time.perf_counter()
        done_s2 = 0
        global_max_e_drift = 0.0
        global_max_p_drift = 0.0

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_stage2_rollout_worker, t) for t in s2_tasks]
            for fut in as_completed(futs):
                split_name, local_indices, traj, e0, max_e, max_p, _ = fut.result()
                f = h5_handles[split_name]
                start_i, end_i = local_indices[0], local_indices[-1] + 1
                f["trajectories"][start_i:end_i] = traj
                f["e0"][start_i:end_i] = e0

                for k, loc_i in enumerate(local_indices):
                    row = manifest_rows[(split_name, loc_i)]
                    row["e0"] = float(e0[k])
                    row["max_rel_energy_drift"] = float(max_e[k])
                    row["max_mom_drift"] = float(max_p[k])

                global_max_e_drift = max(global_max_e_drift, float(np.max(max_e)))
                global_max_p_drift = max(global_max_p_drift, float(np.max(max_p)))
                done_s2 += len(local_indices)
                elapsed = time.perf_counter() - t1
                eta = elapsed * (total_synth - done_s2) / max(done_s2, 1)
                print(
                    f"  Stage 2 [{done_s2:4d}/{total_synth}] elapsed={elapsed:6.1f}s | "
                    f"ETA={eta:6.1f}s | max_dE={global_max_e_drift:.2e} | max_dP={global_max_p_drift:.2e}",
                    flush=True,
                )
    finally:
        for f in h5_handles.values():
            f.close()

    # Write manifest.csv
    manifest_path = out_dir / "manifest.csv"
    fieldnames = [
        "split",
        "local_idx",
        "pool_idx",
        "stratum",
        "ftle",
        "temperature",
        "e0",
        "max_rel_energy_drift",
        "max_mom_drift",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in SPLIT_ORDER:
            for loc_i in range(len(assignments[split_name])):
                writer.writerow(manifest_rows[(split_name, loc_i)])

    print("\n=== Gate 6 Synthesis Complete ===", flush=True)
    print(f"Manifest written:   {manifest_path}", flush=True)
    print(f"Global max rel dE:  {global_max_e_drift:.3e}", flush=True)
    print(f"Global max ||dP||:  {global_max_p_drift:.3e}", flush=True)

    return {
        "out_dir": out_dir,
        "manifest_path": manifest_path,
        "q33": q33,
        "q67": q67,
        "global_max_e_drift": global_max_e_drift,
        "global_max_p_drift": global_max_p_drift,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 6 Parallel Data Synthesis — 60D Lennard-Jones")
    parser.add_argument("--config", type=Path, default=Path("configs/lennard_jones.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/lennard_jones"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--chunk-size", type=int, default=8)
    args = parser.parse_args()

    synthesize_dataset(
        cfg_path=args.config,
        out_dir=args.out_dir,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()