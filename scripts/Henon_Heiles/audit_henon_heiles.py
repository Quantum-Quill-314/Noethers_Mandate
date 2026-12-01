"""Gate 6 Phase 3: Automated HDF5 integrity audit for 4D Hénon-Heiles.

Audits calib.h5, val.h5, test.h5, and train.h5 in memory-safe chunks for:
1. Completion flags, exact shapes, and strict float64 dtypes.
2. Zero NaNs/Infs and zero GLRK4 diverged trajectories.
3. Exact Low/Mid/High FTLE stratum balance.
4. 100% central-well admissibility across every recorded state.
5. Global GLRK4 relative energy drift < 1e-10.
6. Zero bit-exact initial-condition overlap across splits.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from noethers_mandate.systems.henon_heiles import HenonHeiles

SPLITS: tuple[str, ...] = ("calib", "val", "test", "train")
DATA_DIR = Path("data/henon_heiles")


def audit_split(
    sys: HenonHeiles,
    split: str,
    expected_n: int,
    eval_steps: int,
    chunk_size: int = 60,
) -> tuple[bool, set[bytes]]:
    h5_path = DATA_DIR / f"{split}.h5"
    if not h5_path.exists():
        print(f"[{split:5s}] FAIL — missing file {h5_path}")
        return False, set()

    ok = True
    ic_hashes: set[bytes] = set()
    max_rel_drift = 0.0
    mean_drift_sum = 0.0
    total_points = 0
    all_finite = True
    all_admissible = True

    with h5py.File(h5_path, "r") as h5f:
        complete_attr = bool(h5f.attrs.get("complete", False))
        completed_mask = h5f["completed_mask"][:]
        traj_ds = h5f["trajectories"]
        strata = h5f["stratum_ids"][:]
        init_e = h5f["initial_energies"][:]
        diverged = h5f["telemetry/diverged_mask"][:]
        steps_done = h5f["telemetry/steps_completed"][:]

        # 1. Schema, completion, and dtype checks
        expected_shape = (expected_n, eval_steps + 1, sys.dim)
        if not complete_attr or not bool(completed_mask.all()):
            print(f"[{split:5s}] FAIL — incomplete synthesis flag")
            ok = False
        if traj_ds.shape != expected_shape or traj_ds.dtype != np.float64:
            print(
                f"[{split:5s}] FAIL — expected {expected_shape} float64, "
                f"got {traj_ds.shape} {traj_ds.dtype}"
            )
            ok = False

        # 2. Telemetry & stratum balance checks
        n_div = int(np.sum(diverged))
        if n_div != 0 or not bool(np.all(steps_done == eval_steps)):
            print(f"[{split:5s}] FAIL — diverged={n_div}, min_steps={int(np.min(steps_done))}")
            ok = False

        counts = np.bincount(strata, minlength=3)
        if not np.all(counts == expected_n // 3):
            print(f"[{split:5s}] FAIL — unbalanced strata {counts.tolist()}")
            ok = False

        # 3. Chunked trajectory audit (finiteness, admissibility, energy drift, IC hashes)
        for start in range(0, expected_n, chunk_size):
            end = min(start + chunk_size, expected_n)
            chunk = traj_ds[start:end]  # (B, T+1, 4)

            for row in chunk[:, 0, :]:
                ic_hashes.add(np.ascontiguousarray(row).tobytes())

            if not np.all(np.isfinite(chunk)):
                all_finite = False

            b, t_len, d = chunk.shape
            flat = chunk.reshape(-1, d)
            z_t = torch.from_numpy(flat)
            with torch.no_grad():
                if not bool(sys.is_admissible(z_t).all().item()):
                    all_admissible = False
                h_vals = sys.hamiltonian(z_t).numpy().reshape(b, t_len)

            e0 = init_e[start:end]
            e_scale = np.maximum(np.abs(e0), 1e-8)
            rel_drift = np.abs(h_vals - e0[:, None]) / e_scale[:, None]

            max_rel_drift = max(max_rel_drift, float(np.max(rel_drift)))
            mean_drift_sum += float(np.sum(rel_drift))
            total_points += rel_drift.size

    mean_rel_drift = mean_drift_sum / max(total_points, 1)
    if not all_finite or not all_admissible or max_rel_drift >= 1e-10:
        ok = False
    if len(ic_hashes) != expected_n:
        print(f"[{split:5s}] FAIL — duplicate ICs inside split ({len(ic_hashes)}/{expected_n})")
        ok = False

    status = "PASS" if ok else "FAIL"
    print(
        f"[{split:5s}] {status} | N={expected_n:3d} | strata={counts.tolist()} | "
        f"div={n_div} | finite={all_finite} | adm={all_admissible} | "
        f"max/mean drift={max_rel_drift:.3e} / {mean_rel_drift:.3e}"
    )
    return ok, ic_hashes


def main() -> None:
    cfg = yaml.safe_load(Path("configs/henon_heiles.yaml").read_text(encoding="utf-8"))
    sys = HenonHeiles.from_config(cfg)
    eval_steps = int(cfg["horizon"]["eval_steps"])
    splits_cfg = cfg["sampling"]["splits"]

    print(f"=== Gate 6 Phase 3: HDF5 Integrity Audit ({sys.name}) ===")
    all_passed = True
    seen_hashes: dict[str, set[bytes]] = {}

    for split in SPLITS:
        ok, hashes = audit_split(
            sys=sys,
            split=split,
            expected_n=int(splits_cfg[split]),
            eval_steps=eval_steps,
        )
        all_passed &= ok
        seen_hashes[split] = hashes

    # Cross-split zero-overlap check
    overlap_found = False
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            shared = seen_hashes[s1].intersection(seen_hashes[s2])
            if shared:
                print(f"CROSS-SPLIT LEAK: {len(shared)} shared ICs between {s1} and {s2}!")
                overlap_found = True

    if not overlap_found:
        print("Cross-split IC overlap: 0 (strictly disjoint)")

    verdict = "PASS" if (all_passed and not overlap_found) else "FAIL"
    print(f"\nGATE 6 PHASE 3 VERDICT: {verdict}")


if __name__ == "__main__":
    main()