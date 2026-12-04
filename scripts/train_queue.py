"""System-agnostic continuous multi-run queue runner for The Noether Mandate.

Executes one or more ``(arch, mode, seed)`` training runs sequentially for any
physical universe defined in ``configs/{system}.yaml``:
- Defaults to locked ``K = 850`` (Knob A), ``S = 16`` (Knob B), and ``ift``.
- Skips runs already marked ``"completed"`` in ``status.json``.
- Isolates crashes per run: catches OOM, RuntimeError, config/data errors, and
  unexpected exceptions, logs them to ``status.json`` and
  ``runs/{system}/queue_manifest.csv``, clears VRAM, and continues.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from noethers_mandate.models import (
    PRODUCTION_SEEDS,
    VALID_ARCHITECTURES,
    VALID_MODES,
)
from noethers_mandate.training import RunCheckpointManager

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import train as train_cli  # noqa: E402

QUEUE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "system",
    "arch",
    "mode",
    "seed",
    "device",
    "backward_mode",
    "k_per_traj",
    "s_per_traj",
    "status",
    "phase",
    "epoch",
    "wall_time_s",
    "error_type",
    "error_message",
    "run_dir",
)


def parse_job_specs(
    jobs_arg: str | None,
    archs_arg: str | None,
    modes_arg: str | None,
    seeds_arg: str | None,
) -> list[tuple[str, str, int]]:
    """Parse explicit ``arch:mode:seed`` specs or expand a Cartesian grid."""
    if jobs_arg:
        jobs: list[tuple[str, str, int]] = []
        for raw in jobs_arg.split(","):
            tok = raw.strip()
            if not tok:
                continue
            parts = tok.split(":")
            if len(parts) != 3:
                raise ValueError(f"Invalid job spec '{tok}'. Expected 'arch:mode:seed'.")
            arch, mode, seed_s = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if arch not in VALID_ARCHITECTURES:
                raise ValueError(f"Unknown arch '{arch}'. Expected {VALID_ARCHITECTURES}.")
            if mode not in VALID_MODES:
                raise ValueError(f"Unknown mode '{mode}'. Expected {VALID_MODES}.")
            jobs.append((arch, mode, int(seed_s)))
        if not jobs:
            raise ValueError("No valid jobs parsed from --jobs.")
        return jobs

    archs = [a.strip() for a in archs_arg.split(",")] if archs_arg else list(VALID_ARCHITECTURES)
    modes = [m.strip() for m in modes_arg.split(",")] if modes_arg else list(VALID_MODES)
    seeds = [int(s.strip()) for s in seeds_arg.split(",")] if seeds_arg else list(PRODUCTION_SEEDS)

    for a in archs:
        if a not in VALID_ARCHITECTURES:
            raise ValueError(f"Unknown arch '{a}'. Expected {VALID_ARCHITECTURES}.")
    for m in modes:
        if m not in VALID_MODES:
            raise ValueError(f"Unknown mode '{m}'. Expected {VALID_MODES}.")

    return [(a, m, s) for a in archs for m in modes for s in seeds]


def _append_manifest(manifest_path: Path, row: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not manifest_path.exists()) or (manifest_path.stat().st_size == 0)
    with manifest_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QUEUE_MANIFEST_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in QUEUE_MANIFEST_COLUMNS})
        fh.flush()


def _is_already_completed(status_path: Path) -> bool:
    if not status_path.is_file():
        return False
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return data.get("status") == "completed"
    except Exception:
        return False


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_queue(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run all queued jobs sequentially, isolating errors and logging to queue_manifest.csv."""
    jobs = parse_job_specs(args.jobs, args.archs, args.modes, args.seeds)
    config_path = Path(args.config) if args.config else Path("configs") / f"{args.system}.yaml"
    runs_root = Path(args.runs_root)
    manifest_path = runs_root / args.system / "queue_manifest.csv"

    results: list[dict[str, Any]] = []
    print(
        f"=== Queue Runner: system={args.system} | jobs={len(jobs)} | "
        f"K={args.k_per_traj}, S={args.s_per_traj}, backward={args.backward_mode} ===",
        flush=True,
    )

    for idx, (arch, mode, seed) in enumerate(jobs, start=1):
        run_dir = runs_root / args.system / f"{arch}_{mode}" / f"seed_{seed}"
        status_path = run_dir / "status.json"
        tag = f"[{idx}/{len(jobs)}] {args.system}/{arch}_{mode}/seed_{seed}"

        if not args.force and _is_already_completed(status_path):
            print(f"{tag} -> SKIPPED (already completed)", flush=True)
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "system": args.system,
                "arch": arch,
                "mode": mode,
                "seed": seed,
                "device": args.device,
                "backward_mode": args.backward_mode,
                "k_per_traj": args.k_per_traj,
                "s_per_traj": args.s_per_traj,
                "status": "skipped_completed",
                "phase": 4,
                "epoch": "NA",
                "wall_time_s": 0.0,
                "error_type": "",
                "error_message": "",
                "run_dir": str(run_dir),
            }
            _append_manifest(manifest_path, row)
            results.append(row)
            continue

        print(f"\n>>> Starting {tag}", flush=True)
        t0 = time.perf_counter()
        run_args = argparse.Namespace(
            config=str(config_path),
            arch=arch,
            mode=mode,
            seed=seed,
            k_per_traj=args.k_per_traj,
            s_per_traj=args.s_per_traj,
            deriv_batch_size=args.deriv_batch_size,
            rollout_batch_size=args.rollout_batch_size,
            backward_mode=args.backward_mode,
            device=args.device,
            data_dir=args.data_dir,
            runs_root=str(runs_root),
            quiet=args.quiet,
            start_phase=args.start_phase,
        )

        status_str = "completed"
        phase_val: int | str = 4
        epoch_val: int | str = "NA"
        err_type = ""
        err_msg = ""

        try:
            summary = train_cli.run_training(run_args)
            status_str = str(summary.get("status", "completed"))
            phase_val = summary.get("phase", 4)
            epoch_val = summary.get("epoch", summary.get("phase4_surviving_rounds", "NA"))
        except torch.cuda.OutOfMemoryError as exc:
            status_str = "oom_failed"
            err_type = type(exc).__name__
            err_msg = str(exc).replace("\n", " ")[:400]
            mgr = RunCheckpointManager(runs_root, args.system, arch, mode, seed)
            mgr.update_status("oom_failed", phase=0, epoch=0, termination_cause=f"{err_type}: {err_msg}")
            print(f"[QUEUE ERROR] {tag} -> OOM: {err_msg}", flush=True)
        except KeyboardInterrupt:
            print(f"\n[QUEUE INTERRUPTED] Stopped by user during {tag}.", flush=True)
            raise
        except Exception as exc:
            status_str = "error"
            err_type = type(exc).__name__
            err_msg = str(exc).replace("\n", " ")[:400]
            print(f"[QUEUE ERROR] {tag} -> {err_type}: {err_msg}", flush=True)
        finally:
            wall_s = round(time.perf_counter() - t0, 2)
            _cleanup_gpu()

        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system": args.system,
            "arch": arch,
            "mode": mode,
            "seed": seed,
            "device": args.device,
            "backward_mode": args.backward_mode,
            "k_per_traj": args.k_per_traj,
            "s_per_traj": args.s_per_traj,
            "status": status_str,
            "phase": phase_val,
            "epoch": epoch_val,
            "wall_time_s": wall_s,
            "error_type": err_type,
            "error_message": err_msg,
            "run_dir": str(run_dir),
        }
        _append_manifest(manifest_path, row)
        results.append(row)
        print(f"<<< Finished {tag} | status={status_str} | wall={wall_s:.2f}s", flush=True)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="The Noether Mandate — Continuous Multi-Run Queue")
    p.add_argument("--system", required=True, help="Physical universe (e.g. henon_heiles).")
    p.add_argument("--config", default=None, help="Defaults to configs/{system}.yaml.")
    p.add_argument("--jobs", default=None, help="Explicit 'arch:mode:seed,arch:mode:seed'.")
    p.add_argument("--archs", default=None, help="Comma-separated architectures for grid mode.")
    p.add_argument("--modes", default=None, help="Comma-separated modes for grid mode.")
    p.add_argument("--seeds", default=None, help="Comma-separated seeds for grid mode.")
    p.add_argument("--k-per-traj", type=int, default=850, help="Knob A (locked default: 850).")
    p.add_argument("--s-per-traj", type=int, default=16, help="Knob B (locked default: 16).")
    p.add_argument("--deriv-batch-size", type=int, default=1024)
    p.add_argument("--rollout-batch-size", type=int, default=256)
    p.add_argument("--backward-mode", choices=("unrolled", "ift"), default="ift")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--force", action="store_true", help="Re-run even if status is completed.")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--start-phase", type=int, choices=(1, 3), default=1)
    return p


def main() -> None:
    run_queue(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()