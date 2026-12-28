"""Gate 6 Phase 3: Automated HDF5 integrity audit for 4D Double Pendulum."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from noethers_mandate.systems import DoublePendulum

SPLITS: tuple[str, ...] = ("calib", "val", "test", "train")


def audit_split(
    sys_obj: DoublePendulum,
    data_dir: Path,
    split: str,
    expected_n: int,
    eval_steps: int,
    chunk_size: int = 60,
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
    total_points = 0
    all_finite = True
    all_admissible = True

    with h5py.File(h5_path, "r") as h5f:
        traj_ds = h5f["trajectories"]
        strata = h5f["stratum_ids"][:]
        init_e = h5f["e0"][:]

        expected_shape = (expected_n, eval_steps + 1, sys_obj.dim)
        if traj_ds.shape != expected_shape or traj_ds.dtype != np.float64:
            print(
                f"[{split:5s}] FAIL — expected {expected_shape} float64, "
                f"got {traj_ds.shape} {traj_ds.dtype}"
            )
            ok = False

        counts = np.bincount(strata, minlength=3)
        if not np.all(counts == expected_n // 3):
            print(f"[{split:5s}] FAIL — unbalanced strata {counts.tolist()}")
            ok = False

        for start in range(0, expected_n, chunk_size):
            end = min(start + chunk_size, expected_n)
            chunk = traj_ds[start:end]

            for row in chunk[:, 0, :]:
                ic_hashes.add(np.ascontiguousarray(row).tobytes())

            if not np.all(np.isfinite(chunk)):
                all_finite = False

            b, t_len, d = chunk.shape
            flat = np.ascontiguousarray(chunk.reshape(-1, d))
            z_t = torch.from_numpy(flat)
            with torch.no_grad():
                if not bool(sys_obj.is_admissible(z_t).all().item()):
                    all_admissible = False
                h_vals = sys_obj.hamiltonian(z_t).numpy().reshape(b, t_len)

            e0 = init_e[start:end]
            e_scale = np.maximum(np.abs(e0), 1e-8)
            rel_drift = np.abs(h_vals - e0[:, None]) / e_scale[:, None]

            max_rel_e_drift = max(max_rel_e_drift, float(np.max(rel_drift)))
            mean_e_drift_sum += float(np.sum(rel_drift))
            total_points += rel_drift.size

    mean_e_drift = mean_e_drift_sum / max(total_points, 1)
    if not all_finite or not all_admissible or max_rel_e_drift >= 1e-10:
        ok = False
    if len(ic_hashes) != expected_n:
        print(f"[{split:5s}] FAIL — duplicate ICs inside split ({len(ic_hashes)}/{expected_n})")
        ok = False

    status = "PASS" if ok else "FAIL"
    print(
        f"[{split:5s}] {status} | N={expected_n:3d} | strata={counts.tolist()} | "
        f"finite={all_finite} | adm={all_admissible} | "
        f"max/mean dE={max_rel_e_drift:.3e} / {mean_e_drift:.3e}"
    )
    return ok, ic_hashes


def run_audit(cfg_path: Path, data_dir: Path, chunk_size: int = 60) -> bool:
    """Run full Gate 6 integrity audit across all four splits."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    sys_obj = DoublePendulum.from_config(cfg)
    eval_steps = int(cfg["horizon"]["eval_steps"])
    splits_cfg = cfg["sampling"]["splits"]

    print(f"=== Gate 6 Phase 3: HDF5 Integrity Audit ({sys_obj.name}) ===")
    all_passed = True
    seen_hashes: dict[str, set[bytes]] = {}

    for split in SPLITS:
        ok, hashes = audit_split(
            sys_obj=sys_obj,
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
    p = argparse.ArgumentParser(description="Gate 6 Integrity Audit — 4D Double Pendulum")
    p.add_argument("--config", type=Path, default=Path("configs/double_pendulum.yaml"))
    p.add_argument("--data-dir", type=Path, default=Path("data/double_pendulum"))
    p.add_argument("--chunk-size", type=int, default=60)
    args = p.parse_args()

    if not run_audit(args.config, args.data_dir, chunk_size=args.chunk_size):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
