"""Universe-agnostic Grand Autopsy CLI & continuous evaluation queue runner.

Evaluates one or more completed training runs strictly on quarantined ``test.h5``:
- Supports explicit ``--jobs arch:mode:seed,...`` or Cartesian ``--archs/--modes/--seeds``.
- Automatically skips runs already evaluated (unless ``--force`` is passed).
- Isolates crashes per run, frees GPU VRAM between runs, and logs to
  ``evaluations/{system}/eval_manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from noethers_mandate.eval.runner import evaluate_run
from noethers_mandate.models import PRODUCTION_SEEDS, VALID_ARCHITECTURES, VALID_MODES

MANIFEST_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "system",
    "arch",
    "mode",
    "seed",
    "status",
    "completion_rate",
    "energy_drift_mean",
    "t_div_lyapunov_median",
    "sliced_wasserstein",
    "latency_mean_ms",
    "wall_time_s",
    "error_message",
)


def parse_job_specs(
    jobs_arg: str | None,
    archs_arg: str | None,
    modes_arg: str | None,
    seeds_arg: str | None,
) -> list[tuple[str, str, int]]:
    if jobs_arg:
        jobs: list[tuple[str, str, int]] = []
        for raw in jobs_arg.split(","):
            tok = raw.strip()
            if not tok:
                continue
            arch, mode, seed_s = (p.strip() for p in tok.split(":"))
            if arch not in VALID_ARCHITECTURES or mode not in VALID_MODES:
                raise ValueError(f"Invalid job spec '{tok}'.")
            jobs.append((arch, mode, int(seed_s)))
        return jobs

    archs = [a.strip() for a in archs_arg.split(",")] if archs_arg else list(VALID_ARCHITECTURES)
    modes = [m.strip() for m in modes_arg.split(",")] if modes_arg else list(VALID_MODES)
    seeds = [int(s.strip()) for s in seeds_arg.split(",")] if seeds_arg else list(PRODUCTION_SEEDS)
    return [(a, m, s) for a in archs for m in modes for s in seeds]


def _append_manifest(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or (path.stat().st_size == 0)
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in MANIFEST_COLUMNS})
        fh.flush()


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="The Noether Mandate — Grand Autopsy Evaluator")
    p.add_argument("--system", required=True, help="Physical universe (e.g. henon_heiles).")
    p.add_argument("--jobs", default=None, help="Explicit 'arch:mode:seed,arch:mode:seed'.")
    p.add_argument("--archs", default=None)
    p.add_argument("--modes", default=None)
    p.add_argument("--seeds", default=None)
    p.add_argument("--eval-config", default="configs/eval.yaml")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--eval-root", default="evaluations")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional override for rollout/metric eval_chunk_size (never alters Metric 7 latency batch_size).",
    )
    p.add_argument("--skip-pareto", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    jobs = parse_job_specs(args.jobs, args.archs, args.modes, args.seeds)
    runs_root = Path(args.runs_root)
    eval_root = Path(args.eval_root)
    manifest_path = eval_root / args.system / "eval_manifest.csv"

    print(f"=== Evaluation Queue: system={args.system} | jobs={len(jobs)} | device={args.device} ===", flush=True)

    for idx, (arch, mode, seed) in enumerate(jobs, start=1):
        run_dir = runs_root / args.system / f"{arch}_{mode}" / f"seed_{seed}"
        out_summary = eval_root / args.system / f"{arch}_{mode}" / f"seed_{seed}" / "phase3" / "eval_summary.json"
        tag = f"[{idx}/{len(jobs)}] {args.system}/{arch}_{mode}/seed_{seed}"

        if not args.force and out_summary.is_file():
            print(f"{tag} -> SKIPPED (already evaluated)", flush=True)
            continue

        if not (run_dir / "checkpoints" / "phase3_best.pt").is_file():
            print(f"{tag} -> SKIPPED (missing phase3_best.pt)", flush=True)
            continue

        t0 = time.perf_counter()
        try:
            summary = evaluate_run(
                run_dir=run_dir,
                eval_cfg_path=Path(args.eval_config),
                data_dir=Path(args.data_dir) if args.data_dir else None,
                eval_root=eval_root,
                device=args.device,
                chunk_size_override=args.chunk_size,
                skip_pareto=args.skip_pareto,
                verbose=not args.quiet,
            )
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "system": args.system,
                "arch": arch,
                "mode": mode,
                "seed": seed,
                "status": "completed",
                "completion_rate": summary["completion_rate"],
                "energy_drift_mean": summary["energy"]["true_energy_drift"]["mean"],
                "t_div_lyapunov_median": summary["trajectory_fidelity"]["predictability_horizon"]["lyapunov"]["median"],
                "sliced_wasserstein": summary["sliced_wasserstein"],
                "latency_mean_ms": summary["latency"]["mean_ms"],
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "error_message": "",
            }
        except KeyboardInterrupt:
            print(f"\n[EVAL INTERRUPTED] Stopped by user during {tag}.", flush=True)
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc).replace(chr(10), ' ')[:300]}"
            print(f"[EVAL ERROR] {tag} -> {err_msg}", flush=True)
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "system": args.system,
                "arch": arch,
                "mode": mode,
                "seed": seed,
                "status": "error",
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "error_message": err_msg,
            }
        finally:
            _cleanup_gpu()

        _append_manifest(manifest_path, row)


if __name__ == "__main__":
    main()