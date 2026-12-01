"""Gate 6 Dataset Synthesis: Step-wise, resumable Phase 1 & Phase 2 pipeline.

Phase 1 (``--phase 1``):
    Builds the seeded LHS pool, computes twin-trajectory FTLEs via GLRK4,
    partitions into Low/Mid/High chaos tertiles, and saves mutually exclusive
    stratified initial conditions to ``data/henon_heiles/manifest.npz``.

Phase 2 (``--phase 2 --split <calib|val|test|train|all>``):
    Integrates each requested split for ``eval_steps`` in memory-safe chunks,
    writing trajectories, metadata, and full GLRK4 telemetry into a resumable
    ``float64`` HDF5 file at ``data/henon_heiles/{split}.h5``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml
from scipy.stats import qmc

from noethers_mandate.integrators.glrk4 import (
    GLRK4Config,
    GLRK4Integrator,
    glrk4_step,
)
from noethers_mandate.systems.henon_heiles import HenonHeiles

SPLIT_ORDER: tuple[str, ...] = ("calib", "val", "test", "train")
DATA_DIR = Path("data/henon_heiles")
MANIFEST_PATH = DATA_DIR / "manifest.npz"


def _load_frozen_config(cfg_path: Path) -> tuple[dict[str, Any], str]:
    raw_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw_text)
    if cfg.get("status") != "frozen":
        raise RuntimeError(
            f"Refusing to synthesize from non-frozen config (status={cfg.get('status')!r}). "
            "Flip status to 'frozen' in configs/henon_heiles.yaml first."
        )
    if cfg["horizon"]["eval_steps"] is None:
        raise RuntimeError("horizon.eval_steps is null; complete Gate 5 first.")
    return cfg, raw_text


def _build_lhs_pool(
    sys: HenonHeiles,
    pool_size: int,
    e_min: float,
    e_max: float,
    seed: int,
) -> np.ndarray:
    inv_lam = 1.0 / sys.lam
    p_max = float(np.sqrt(2.0 * e_max))
    l_bounds = np.array([-inv_lam, -0.5 * inv_lam, -p_max, -p_max], dtype=np.float64)
    u_bounds = np.array([inv_lam, inv_lam, p_max, p_max], dtype=np.float64)

    sampler = qmc.LatinHypercube(d=sys.dim, seed=seed)
    accepted: list[np.ndarray] = []

    while sum(chunk.shape[0] for chunk in accepted) < pool_size:
        raw = sampler.random(n=8192)
        z_cand = qmc.scale(raw, l_bounds, u_bounds).astype(np.float64)
        z_t = torch.from_numpy(z_cand)
        with torch.no_grad():
            admissible = sys.is_admissible(z_t).numpy()
            energies = sys.hamiltonian(z_t).numpy()
        mask = admissible & (energies >= e_min) & (energies <= e_max)
        if np.any(mask):
            accepted.append(z_cand[mask])

    return np.concatenate(accepted, axis=0)[:pool_size]


def _compute_ftles(
    sys: HenonHeiles,
    z0: np.ndarray,
    dt: float,
    ftle_horizon: float,
    ftle_eps: float,
    glrk_cfg: GLRK4Config,
    seed: int,
    chunk_size: int = 500,
) -> np.ndarray:
    n_total, dim = z0.shape
    n_steps = int(round(ftle_horizon / dt))
    t_actual = n_steps * dt
    s_state = np.ones(dim, dtype=np.float64)

    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal(size=(n_total, dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    z0_twin = z0 + ftle_eps * dirs

    ftles = np.empty(n_total, dtype=np.float64)
    t_start = time.perf_counter()

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        b = end - start
        z_curr = np.concatenate((z0[start:end], z0_twin[start:end]), axis=0)
        ever_div = np.zeros(2 * b, dtype=np.bool_)

        for _ in range(n_steps):
            z_curr, tele = glrk4_step(
                z_t=z_curr,
                dt=dt,
                f=sys.vector_field_np,
                s_state=s_state,
                config=glrk_cfg,
                jac_fn=sys.jacobian_np,
            )
            ever_div |= tele["diverged_mask"]

        pair_div = ever_div[:b] | ever_div[b:]
        with torch.no_grad():
            diff = sys.state_diff(
                torch.from_numpy(z_curr[b:]),
                torch.from_numpy(z_curr[:b]),
            ).numpy()

        final_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-300)
        chunk_ftle = np.log(final_dist / ftle_eps) / t_actual
        chunk_ftle[pair_div] = np.nan
        ftles[start:end] = chunk_ftle

        elapsed = time.perf_counter() - t_start
        print(f"  [Phase 1 FTLE] {end:4d}/{n_total} done ({elapsed:.1f}s)")

    return ftles


def run_phase1(cfg: dict[str, Any], force: bool = False) -> None:
    """Phase 1: Build stratified initial-condition manifest and save to disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists() and not force:
        print(f"Manifest already exists at {MANIFEST_PATH}. Use --force to regenerate.")
        return

    sys = HenonHeiles.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    samp = cfg["sampling"]
    data_seed = int(samp["data_seed"])
    pool = _build_lhs_pool(
        sys=sys,
        pool_size=int(samp["candidate_pool_size"]),
        e_min=float(samp["energy_min"]),
        e_max=float(samp["energy_max"]),
        seed=data_seed,
    )
    print(f"Phase 1: LHS pool ready ({pool.shape[0]} admissible ICs). Computing FTLEs...")

    ftles = _compute_ftles(
        sys=sys,
        z0=pool,
        dt=dt,
        ftle_horizon=float(samp["ftle_horizon"]),
        ftle_eps=float(samp["ftle_eps"]),
        glrk_cfg=glrk_cfg,
        seed=data_seed + 1,
    )

    valid_mask = np.isfinite(ftles)
    pool = pool[valid_mask]
    ftles = ftles[valid_mask]
    energies = sys.hamiltonian_np(pool)

    q33, q67 = np.quantile(ftles, [1.0 / 3.0, 2.0 / 3.0])
    strata_indices = [
        np.flatnonzero(ftles < q33),
        np.flatnonzero((ftles >= q33) & (ftles < q67)),
        np.flatnonzero(ftles >= q67),
    ]

    rng = np.random.default_rng(data_seed + 2)
    for idx_arr in strata_indices:
        rng.shuffle(idx_arr)

    splits_cfg: dict[str, int] = samp["splits"]
    total_per_stratum = sum(int(splits_cfg[s]) // 3 for s in SPLIT_ORDER)
    for s_id, idx_arr in enumerate(strata_indices):
        if idx_arr.size < total_per_stratum:
            raise RuntimeError(
                f"Stratum {s_id} has only {idx_arr.size} ICs, need {total_per_stratum}."
            )

    payload: dict[str, np.ndarray] = {
        "q33": np.array(q33, dtype=np.float64),
        "q67": np.array(q67, dtype=np.float64),
    }
    cursors = [0, 0, 0]

    for split in SPLIT_ORDER:
        n_split = int(splits_cfg[split])
        if n_split % 3 != 0:
            raise ValueError(f"Split '{split}' size ({n_split}) must be divisible by 3.")
        per_stratum = n_split // 3

        chosen_idx: list[np.ndarray] = []
        chosen_strata: list[np.ndarray] = []
        for s_id in range(3):
            c = cursors[s_id]
            sl = strata_indices[s_id][c : c + per_stratum]
            cursors[s_id] += per_stratum
            chosen_idx.append(sl)
            chosen_strata.append(np.full(per_stratum, s_id, dtype=np.int64))

        all_idx = np.concatenate(chosen_idx)
        all_strata = np.concatenate(chosen_strata)
        perm = rng.permutation(n_split)
        all_idx = all_idx[perm]
        all_strata = all_strata[perm]

        payload[f"{split}_z0"] = pool[all_idx].astype(np.float64)
        payload[f"{split}_ftle"] = ftles[all_idx].astype(np.float64)
        payload[f"{split}_energy"] = energies[all_idx].astype(np.float64)
        payload[f"{split}_stratum"] = all_strata

    np.savez(MANIFEST_PATH, **payload)
    print(f"Phase 1 COMPLETE: Saved stratified manifest to {MANIFEST_PATH}")
    print(f"  Tertiles: q33={q33:.5f}, q67={q67:.5f}")
    for split in SPLIT_ORDER:
        print(f"  {split:5s}: {payload[f'{split}_z0'].shape[0]} trajectories locked")


def _init_split_h5(
    h5f: h5py.File,
    split: str,
    n_trajs: int,
    eval_steps: int,
    dim: int,
    cfg: dict[str, Any],
    raw_yaml: str,
    manifest: np.lib.npyio.NpzFile,
) -> None:
    """Pre-allocate datasets and frozen provenance attributes for a split."""
    h5f.attrs["system"] = str(cfg["system"])
    h5f.attrs["split"] = split
    h5f.attrs["dt"] = float(cfg["integrator"]["dt"])
    h5f.attrs["eval_steps"] = int(eval_steps)
    h5f.attrs["T_eval"] = float(cfg["horizon"]["T_eval"])
    h5f.attrs["characteristic_lyapunov_time"] = float(
        cfg["horizon"]["characteristic_lyapunov_time"]
    )
    h5f.attrs["data_seed"] = int(cfg["sampling"]["data_seed"])
    h5f.attrs["q33"] = float(manifest["q33"])
    h5f.attrs["q67"] = float(manifest["q67"])
    h5f.attrs["config_yaml"] = raw_yaml
    h5f.attrs["complete"] = False

    h5f.create_dataset(
        "trajectories",
        shape=(n_trajs, eval_steps + 1, dim),
        dtype="float64",
        chunks=(1, eval_steps + 1, dim),
    )
    h5f.create_dataset("initial_energies", data=manifest[f"{split}_energy"], dtype="float64")
    h5f.create_dataset("ftles", data=manifest[f"{split}_ftle"], dtype="float64")
    h5f.create_dataset("stratum_ids", data=manifest[f"{split}_stratum"], dtype="int64")
    h5f.create_dataset("completed_mask", shape=(n_trajs,), dtype="bool")

    tel = h5f.create_group("telemetry")
    tel.create_dataset("iters_min", shape=(n_trajs,), dtype="int64")
    tel.create_dataset("iters_mean", shape=(n_trajs,), dtype="float64")
    tel.create_dataset("iters_max", shape=(n_trajs,), dtype="int64")
    tel.create_dataset("max_res", shape=(n_trajs,), dtype="float64")
    tel.create_dataset("newton_fallbacks", shape=(n_trajs,), dtype="int64")
    tel.create_dataset("diverged_mask", shape=(n_trajs,), dtype="bool")
    tel.create_dataset("diverge_step", shape=(n_trajs,), dtype="int64")
    tel.create_dataset("steps_completed", shape=(n_trajs,), dtype="int64")
    h5f.flush()


def run_phase2_split(
    cfg: dict[str, Any],
    raw_yaml: str,
    split: str,
    chunk_size: int = 60,
) -> None:
    """Phase 2: Chunked, resumable GLRK4 synthesis for a single split."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run '--phase 1' before '--phase 2'."
        )

    manifest = np.load(MANIFEST_PATH)
    z0_all = manifest[f"{split}_z0"].astype(np.float64)
    n_trajs, dim = z0_all.shape

    sys = HenonHeiles.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    eval_steps = int(cfg["horizon"]["eval_steps"])
    s_state = np.ones(dim, dtype=np.float64)

    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )
    integrator = GLRK4Integrator(config=glrk_cfg)

    h5_path = DATA_DIR / f"{split}.h5"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "a") as h5f:
        if "trajectories" not in h5f:
            _init_split_h5(h5f, split, n_trajs, eval_steps, dim, cfg, raw_yaml, manifest)

        completed = h5f["completed_mask"][:]
        if completed.all():
            h5f.attrs["complete"] = True
            print(f"[{split}] Already 100% complete at {h5_path}. Skipping.")
            return

        done_count = int(np.sum(completed))
        print(
            f"=== Phase 2 Synthesis: {split}.h5 "
            f"({done_count}/{n_trajs} already done, steps={eval_steps}, chunk={chunk_size}) ==="
        )
        t_start = time.perf_counter()

        for start in range(0, n_trajs, chunk_size):
            end = min(start + chunk_size, n_trajs)
            if h5f["completed_mask"][start:end].all():
                continue

            traj, tel = integrator.rollout(
                z0=z0_all[start:end],
                dt=dt,
                n_steps=eval_steps,
                f=sys.vector_field_np,
                s_state=s_state,
                jac_fn=sys.jacobian_np,
            )

            h5f["trajectories"][start:end] = traj
            for key, arr in tel.items():
                h5f["telemetry"][key][start:end] = arr
            h5f["completed_mask"][start:end] = True
            h5f.flush()

            n_div = int(np.sum(tel["diverged_mask"]))
            elapsed = time.perf_counter() - t_start
            print(
                f"  [{split}] {end:4d}/{n_trajs} flushed "
                f"(chunk diverged={n_div}, {elapsed:.1f}s elapsed)"
            )

        if h5f["completed_mask"][:].all():
            h5f.attrs["complete"] = True
            h5f.flush()
            size_mb = h5_path.stat().st_size / (1024.0 * 1024.0)
            print(f"Phase 2 COMPLETE: {h5_path} ({size_mb:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 6 Hénon-Heiles Dataset Synthesis")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/henon_heiles.yaml"),
        help="Path to frozen YAML config.",
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=(1, 2),
        required=True,
        help="1 = build stratified manifest, 2 = synthesize HDF5 splits.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=(*SPLIT_ORDER, "all"),
        default="calib",
        help="Target split for Phase 2 (default: calib).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=60,
        help="Trajectories per flushed HDF5 chunk (default: 60).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing manifest in Phase 1.",
    )
    args = parser.parse_args()

    cfg, raw_yaml = _load_frozen_config(args.config)

    if args.phase == 1:
        run_phase1(cfg, force=args.force)
    else:
        targets = SPLIT_ORDER if args.split == "all" else (args.split,)
        for split in targets:
            run_phase2_split(cfg, raw_yaml, split=split, chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()