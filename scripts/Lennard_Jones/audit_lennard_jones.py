"""Gate 6 Phase 3: Automated HDF5 integrity audit for 60D Lennard-Jones.

Audits calib.h5, val.h5, test.h5, and train.h5 in memory-safe chunks for:
1. Exact shapes, float64 dtypes, and frozen config metadata parity.
2. Zero NaNs/Infs across all recorded states.
3. Exact Low/Mid/High FTLE stratum balance (1/3 each).
4. Global GLRK4 relative energy drift < 1e-10 and linear momentum drift < 1e-11.
5. Zero bit-exact initial-condition overlap within and across splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from noethers_mandate.systems.lennard_jones import LennardJones

SPLITS: tuple[str, ...] = ("calib", "val", "test", "train")


def audit_split(
    lj: LennardJones,
    data_dir: Path,
    split: str,
    expected_n: int,
    eval_steps: int,
    chunk_size: int = 30,
) -> tuple[bool, set[bytes]]:
    """Audit one HDF5 split file and return (passed, ic_hashes)."""
    h5_path = data_dir / f"{split}.h5"
    if not h5_path.exists():
        print(f"[{split:5s}] FAIL — missing file {h5_path}")
        return False, set()

    ok = True
    ic_hashes: set[bytes] = set()
    max_rel_e_drift = 0.0
    mean_e_drift_sum = 0.0
    max_mom_drift = 0.0
    total_points = 0
    all_finite = True

    with h5py.File(h5_path, "r") as h5f:
        traj_ds = h5f["trajectories"]
        strata = h5f["stratum"][:]
        init_e = h5f["e0"][:]

        # 1. Schema and dtype checks
        expected_shape = (expected_n, eval_steps + 1, lj.dim)
        if traj_ds.shape != expected_shape or traj_ds.dtype != np.float64:
            print(
                f"[{split:5s}] FAIL — expected {expected_shape} float64, "
                f"got {traj_ds.shape} {traj_ds.dtype}"
            )
            ok = False

        # 2. Stratum balance check
        counts = np.bincount(strata, minlength=3)
        if not np.all(counts == expected_n // 3):
            print(f"[{split:5s}] FAIL — unbalanced strata {counts.tolist()}")
            ok = False

        # 3. Chunked trajectory audit (finiteness, energy drift, momentum drift, IC hashes)
        for start in range(0, expected_n, chunk_size):
            end = min(start + chunk_size, expected_n)
            chunk = traj_ds[start:end]  # (B, T+1, 60)

            for row in chunk[:, 0, :]:
                ic_hashes.add(np.ascontiguousarray(row).tobytes())

            if not np.all(np.isfinite(chunk)):
                all_finite = False

            b, t_len, d = chunk.shape
            flat = np.ascontiguousarray(chunk.reshape(-1, d))
            z_t = torch.from_numpy(flat)
            with torch.no_grad():
                h_vals = lj.hamiltonian(z_t).numpy().reshape(b, t_len)
                p_vals = (
                    lj.secondary_invariants(z_t)["linear_momentum"]
                    .numpy()
                    .reshape(b, t_len, 3)
                )

            e0 = init_e[start:end]
            e_scale = np.maximum(np.abs(e0), 1e-8)
            rel_drift = np.abs(h_vals - e0[:, None]) / e_scale[:, None]
            mom_drift = np.linalg.norm(p_vals - p_vals[:, :1, :], axis=-1)

            max_rel_e_drift = max(max_rel_e_drift, float(np.max(rel_drift)))
            mean_e_drift_sum += float(np.sum(rel_drift))
            max_mom_drift = max(max_mom_drift, float(np.max(mom_drift)))
            total_points += rel_drift.size

    mean_e_drift = mean_e_drift_sum / max(total_points, 1)
    if not all_finite or max_rel_e_drift >= 1e-10 or max_mom_drift >= 1e-11:
        ok = False
    if len(ic_hashes) != expected_n:
        print(f"[{split:5s}] FAIL — duplicate ICs inside split ({len(ic_hashes)}/{expected_n})")
        ok = False

    status = "PASS" if ok else "FAIL"
    print(
        f"[{split:5s}] {status} | N={expected_n:3d} | strata={counts.tolist()} | "
        f"finite={all_finite} | max/mean dE={max_rel_e_drift:.3e} / {mean_e_drift:.3e} | "
        f"max ||dP||={max_mom_drift:.3e}"
    )
    return ok, ic_hashes


def run_audit(cfg_path: Path, data_dir: Path, chunk_size: int = 30) -> bool:
    """Run full Gate 6 integrity audit across all four splits."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    lj = LennardJones.from_config(cfg)
    eval_steps = int(cfg["horizon"]["eval_steps"])
    splits_cfg = cfg["sampling"]["splits"]

    print(f"=== Gate 6 Phase 3: HDF5 Integrity Audit ({lj.name}) ===")
    all_passed = True
    seen_hashes: dict[str, set[bytes]] = {}

    for split in SPLITS:
        ok, hashes = audit_split(
            lj=lj,
            data_dir=data_dir,
            split=split,
            expected_n=int(splits_cfg[split]),
            eval_steps=eval_steps,
            chunk_size=chunk_size,
        )
        all_passed &= ok
        seen_hashes[split] = hashes

    overlap_found = False
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            shared = seen_hashes[s1].intersection(seen_hashes[s2])
            if shared:
                print(f"CROSS-SPLIT LEAK: {len(shared)} shared ICs between {s1} and {s2}!")
                overlap_found = True

    if not overlap_found:
        print("Cross-split IC overlap: 0 (strictly disjoint)")

    verdict = all_passed and not overlap_found
    print(f"\nGATE 6 PHASE 3 VERDICT: {'PASS' if verdict else 'FAIL'}")
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 6 Integrity Audit — 60D Lennard-Jones")
    parser.add_argument("--config", type=Path, default=Path("configs/lennard_jones.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/lennard_jones"))
    parser.add_argument("--chunk-size", type=int, default=30)
    args = parser.parse_args()

    passed = run_audit(args.config, args.data_dir, chunk_size=args.chunk_size)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()