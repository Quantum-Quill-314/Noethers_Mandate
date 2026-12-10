"""Universe-agnostic Grand Autopsy orchestrator (Phase 3 Full + Phase 4 Pareto).

Reads immutable ``meta.json`` and frozen ``configs/eval.yaml``, reconstructs the
exact trained model (including Phase 2 basis expansion and Phase 4 binary masks),
evaluates strictly on quarantined ``test.h5``, and writes atomic ``eval_series.h5``,
``eval_summary.json``, and ``pareto_curve.csv`` artifacts.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml

from noethers_mandate.eval.metrics import (
    benchmark_step_latency,
    compute_conservation_residuals,
    compute_energy_metrics,
    compute_noether_momentum_metrics,
    compute_sliced_wasserstein,
    compute_symplectic_defect,
    compute_trajectory_fidelity,
)
from noethers_mandate.eval.rollout import RolloutResult, evaluate_rollout
from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import build_model
from noethers_mandate.systems.base import HamiltonianSystem
from noethers_mandate.systems.henon_heiles import HenonHeiles
from noethers_mandate.systems.lennard_jones import LennardJones
from noethers_mandate.training.checkpoints import RunCheckpointManager

_KAN_RES_KEY: dict[str, str] = {
    "bspline_kan": "grid_size",
    "cheb_kan": "degree",
    "fourier_kan": "harmonics",
    "wav_kan": "num_wavelets",
}

_ARCH_INIT_KEYS: dict[str, tuple[str, ...]] = {
    "mlp": ("hidden_dim", "num_hidden_layers"),
    "bspline_kan": ("hidden_dims", "grid_size", "spline_order", "grid_range"),
    "cheb_kan": ("hidden_dims", "degree"),
    "fourier_kan": ("hidden_dims", "harmonics"),
    "wav_kan": ("hidden_dims", "num_wavelets", "min_scale"),
}

PARETO_COLUMNS: tuple[str, ...] = (
    "round",
    "checkpoint",
    "active_params",
    "alloc_params",
    "pct_pruned",
    "completion_rate",
    "energy_drift_mean",
    "energy_drift_max",
    "energy_drift_endpoint",
    "rms_error_mean",
    "rms_error_max",
    "latency_mean_ms",
    "latency_std_ms",
)


def load_system(cfg: dict[str, Any]) -> HamiltonianSystem:
    """Instantiate the analytical physical universe from ``cfg['system']``."""
    name = str(cfg["system"]).strip().lower()
    if name == "henon_heiles":
        return HenonHeiles.from_config(cfg)
    if name == "lennard_jones":
        return LennardJones.from_config(cfg)
    raise ValueError(f"System '{name}' is not registered in eval/runner.py yet.")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _atomic_write_h5(path: Path, arrays: dict[str, torch.Tensor | np.ndarray], attrs: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with h5py.File(tmp, "w") as h5f:
        for k, v in attrs.items():
            if v is not None:
                h5f.attrs[k] = v
        for name, arr in arrays.items():
            np_arr = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
            h5f.create_dataset(name, data=np_arr)
        h5f.flush()
    os.replace(tmp, path)


def _load_test_h5(test_h5: Path) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load strictly quarantined ``test.h5`` trajectories ``(N, T+1, D)`` and strata."""
    if not test_h5.is_file():
        raise FileNotFoundError(f"Quarantined test split not found: {test_h5}")
    with h5py.File(test_h5, "r") as fh:
        key = next((k for k in ("trajectories", "z", "states") if k in fh), None)
        if key is None:
            raise KeyError(f"No trajectory dataset in {test_h5}. Keys: {list(fh.keys())}")
        traj = np.asarray(fh[key][:], dtype=np.float64)
        strata = np.asarray(fh["stratum_ids"][:], dtype=np.int64) if "stratum_ids" in fh else None
    return (
        torch.from_numpy(np.ascontiguousarray(traj)),
        torch.from_numpy(np.ascontiguousarray(strata)) if strata is not None else None,
    )


def _extract_model_kwargs(arch: str, meta: dict[str, Any]) -> dict[str, Any]:
    eng_cfg = meta["model_config"]["engine"]
    kwargs: dict[str, Any] = {}
    for key in _ARCH_INIT_KEYS[arch]:
        if key in eng_cfg:
            val = eng_cfg[key]
            kwargs[key] = tuple(val) if key == "grid_range" else val
    return kwargs


def _build_and_load_checkpoint(
    ckpt_mgr: RunCheckpointManager,
    ckpt_filename: str,
    meta: dict[str, Any],
    in_dim: int,
    device: torch.device,
    periodic_periods: tuple[float | None, ...] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate model from ``meta.json`` and load ``ckpt_filename`` at its exact resolution."""
    arch = str(meta["arch"])
    mode = str(meta["mode"])
    mean = torch.tensor(meta["norm_mean"], dtype=torch.float64)
    scale = torch.tensor(meta["norm_scale"], dtype=torch.float64)
    base_kwargs = _extract_model_kwargs(arch, meta)

    def _rebuild(target_res: int) -> Any:
        kw = dict(base_kwargs)
        if arch in _KAN_RES_KEY:
            kw[_KAN_RES_KEY[arch]] = int(target_res)
        return build_model(
            arch=arch, mode=mode, in_dim=in_dim, config=kw,
            mean=mean, scale=scale, periodic_periods=periodic_periods,
        )

    model = build_model(
        arch=arch, mode=mode, in_dim=in_dim, config=base_kwargs,
        mean=mean, scale=scale, periodic_periods=periodic_periods,
    )
    payload = ckpt_mgr.load_best_checkpoint(
        ckpt_filename, model, map_location=device, rebuild_model_fn=_rebuild
    )
    model = model.to(device=device, dtype=torch.float64)
    model.eval()
    return model, payload


def _rollout_arrays(res: RolloutResult) -> dict[str, torch.Tensor]:
    return {
        "diverged_mask": res.diverged_mask,
        "diverge_step": res.diverge_step,
        "valid_steps": res.valid_steps,
        "iters_per_step": res.iters_per_step,
        "newton_fallbacks": res.newton_fallbacks,
        "max_res": res.max_res,
    }


def evaluate_run(
    run_dir: Path,
    eval_cfg_path: Path = Path("configs/eval.yaml"),
    data_dir: Path | None = None,
    eval_root: Path = Path("evaluations"),
    device: torch.device | str = "auto",
    chunk_size_override: int | None = None,
    skip_pareto: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full Grand Autopsy (Phase 3 + Phase 4 Pareto) for one trained run."""
    t_total = time.perf_counter()
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    if dev.type == "mps":
        raise RuntimeError("Apple Silicon MPS does not support float64 and is strictly banned.")

    eval_cfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8"))
    if eval_cfg.get("status") != "frozen":
        raise RuntimeError(f"Refusing to evaluate with non-frozen eval config: {eval_cfg_path}")

    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json in {run_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    system_name = str(meta["system"])
    arch = str(meta["arch"])
    mode = str(meta["mode"])
    seed = int(meta["train_seed"])
    sys_cfg = meta["system_config"]

    sys_obj = load_system(sys_cfg)
    dt = float(sys_cfg["integrator"]["dt"])
    eval_steps = int(sys_cfg["horizon"]["eval_steps"])
    t_lambda = float(meta["characteristic_lyapunov_time"])

    norm_mean = torch.tensor(meta["norm_mean"], dtype=torch.float64)
    norm_scale = torch.tensor(meta["norm_scale"], dtype=torch.float64)
    s_state = torch.tensor(meta["s_state"], dtype=torch.float64)

    test_h5 = (Path(data_dir) if data_dir else Path("data") / system_name) / "test.h5"
    z_gt, strata = _load_test_h5(test_h5)
    z0 = z_gt[:, 0, :]
    if z_gt.shape[1] != eval_steps + 1:
        raise ValueError(
            f"test.h5 length ({z_gt.shape[1]}) != eval_steps + 1 ({eval_steps + 1})."
        )

    im_cfg = ImplicitMidpointConfig(
        tol=float(sys_cfg["integrator"]["tol"]),
        max_fp_iters=int(sys_cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(sys_cfg["integrator"]["max_newton_iters"]),
        backward_mode="unrolled",
    )
    integrator = ImplicitMidpointIntegrator(config=im_cfg)

    runs_root = run_dir.parents[2]
    ckpt_mgr = RunCheckpointManager(runs_root, system_name, arch, mode, seed)
    eval_run_dir = eval_root / system_name / f"{arch}_{mode}" / f"seed_{seed}"
    phase3_dir = eval_run_dir / "phase3"
    pareto_dir = eval_run_dir / "phase4_pareto"

    tag = f"{system_name}/{arch}_{mode}/seed_{seed}"
    if verbose:
        print(f"\n=== Grand Autopsy: {tag} (device={dev}) ===", flush=True)

    # ------------------------------------------------------------------
    # PART A: Phase 3 Full Benchmark (phase3_best.pt — Metrics 3–9)
    # ------------------------------------------------------------------
    p3_model, _ = _build_and_load_checkpoint(ckpt_mgr, "phase3_best.pt", meta, sys_obj.dim, dev, periodic_periods=sys_obj.periodic_periods,)
    roll_cfg = eval_cfg["rollout"]
    chunk_size = (
        int(chunk_size_override)
        if chunk_size_override is not None
        else int(roll_cfg["eval_chunk_size"])
    )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    overflow_bound = float(roll_cfg["overflow_bound"])

    p3_roll = evaluate_rollout(
        z0=z0, dt=dt, eval_steps=eval_steps, f=p3_model, integrator=integrator,
        s_state=s_state, norm_mean=norm_mean, norm_scale=norm_scale,
        chunk_size=chunk_size, overflow_bound=overflow_bound, step_divisor=1,
        device=dev, verbose=verbose, tag="P3 primary",
    )

    if verbose:
        print("  [P3 metrics] Computing Energy (M3), Momentum (M4), Fidelity (M5)...", flush=True)
    m3 = compute_energy_metrics(
        sys_obj, p3_roll.trajectories, p3_roll.valid_steps, strata=strata,
        model=p3_model, chunk_size=chunk_size, device=dev,
    )
    m3_res = compute_conservation_residuals(
        sys_obj, z_gt, p3_model,
        samples_per_traj=int(eval_cfg["residuals"]["residual_samples_per_traj"]),
        chunk_size=chunk_size, device=dev,
    )
    m4 = compute_noether_momentum_metrics(
        sys_obj, p3_roll.trajectories, p3_roll.valid_steps, strata=strata, chunk_size=chunk_size
    )
    m5 = compute_trajectory_fidelity(
        sys_obj, p3_roll.trajectories, z_gt, s_state, p3_roll.valid_steps,
        dt=dt, t_lambda=t_lambda,
        tau=float(eval_cfg["predictability"]["tau"]),
        tau_sensitivity=eval_cfg["predictability"]["tau_sensitivity"],
        strata=strata, chunk_size=chunk_size,
    )

    if verbose:
        print("  [P3 metrics] Computing Sliced Wasserstein & Observables (M6)...", flush=True)
    w_cfg = eval_cfg["wasserstein"]
    sw_dist = compute_sliced_wasserstein(
        p3_roll.trajectories, z_gt, norm_mean, norm_scale, p3_roll.valid_steps,
        num_projections=int(w_cfg["num_projections"]),
        max_samples=int(w_cfg["max_samples"]),
        eval_seed=int(eval_cfg["seeds"]["eval_seed"]),
    )
    obs = sys_obj.compute_observables(p3_roll.trajectories, z_gt, valid_steps=p3_roll.valid_steps)

    if verbose:
        print("  [P3 metrics] Benchmarking Whole-Step Latency (M7)...", flush=True)
    lat_cfg = eval_cfg["latency"]
    m7 = benchmark_step_latency(
        z0, dt=dt, f=p3_model, integrator=integrator, s_state=s_state,
        batch_size=int(lat_cfg["batch_size"]),
        warmup_steps=int(lat_cfg["warmup_steps"]),
        timed_steps=int(lat_cfg["timed_steps"]),
        device=dev,
    )

    if verbose:
        print("  [P3 metrics] Auditing Discrete Symplectic Defect (M8) & Boundary (M9)...", flush=True)
    m8 = compute_symplectic_defect(
        sys_obj, p3_roll.trajectories, p3_roll.valid_steps, dt=dt, f=p3_model,
        integrator=integrator, s_state=s_state,
        samples_per_traj=int(eval_cfg["symplectic"]["samples_per_traj"]),
        chunk_size=chunk_size, device=dev,
    )
    m9 = sys_obj.evaluate_boundary_instability(p3_model, device=dev)

    # Optional offline h/2 step-size check (Metric 3)
    h2_summary: dict[str, Any] = {}
    if bool(roll_cfg.get("run_half_step_check", True)):
        h2_roll = evaluate_rollout(
            z0=z0, dt=dt, eval_steps=eval_steps, f=p3_model, integrator=integrator,
            s_state=s_state, norm_mean=norm_mean, norm_scale=norm_scale,
            chunk_size=chunk_size, overflow_bound=overflow_bound, step_divisor=2,
            device=dev, verbose=verbose, tag="P3 h/2",
        )
        m3_h2 = compute_energy_metrics(
            sys_obj, h2_roll.trajectories, h2_roll.valid_steps, strata=strata,
            model=None, chunk_size=chunk_size, device=dev,
        )
        m5_h2 = compute_trajectory_fidelity(
            sys_obj, h2_roll.trajectories, p3_roll.trajectories, s_state,
            torch.minimum(p3_roll.valid_steps, h2_roll.valid_steps),
            dt=dt, t_lambda=t_lambda, tau=float(eval_cfg["predictability"]["tau"]),
            tau_sensitivity=(), strata=None, chunk_size=chunk_size,
        )
        h2_summary = {
            "completion_rate": h2_roll.completion_rate,
            "true_energy_drift": m3_h2["scalars"]["true_energy_drift"],
            "h_vs_h2_rms_delta": m5_h2["scalars"]["rms_error"],
        }

    p3_active = int(p3_model.count_active_params())
    p3_alloc = int(p3_model.count_allocated_params())

    p3_summary: dict[str, Any] = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "system": system_name,
        "arch": arch,
        "mode": mode,
        "seed": seed,
        "checkpoint": "phase3_best.pt",
        "eval_seed": int(eval_cfg["seeds"]["eval_seed"]),
        "characteristic_lyapunov_time": t_lambda,
        "dt": dt,
        "eval_steps": eval_steps,
        "active_params": p3_active,
        "alloc_params": p3_alloc,
        "completion_rate": p3_roll.completion_rate,
        "diverged_count": int(p3_roll.diverged_mask.sum().item()),
        "newton_fallbacks_total": int(p3_roll.newton_fallbacks.sum().item()),
        "max_solver_residual": float(p3_roll.max_res.max().item()),
        "energy": m3["scalars"],
        "conservation_residuals": m3_res,
        "half_step_check": h2_summary,
        "noether_momentum": m4["scalars"],
        "trajectory_fidelity": m5["scalars"],
        "sliced_wasserstein": sw_dist,
        "observables": obs["scalars"],
        "latency": m7,
        "symplectic_defect": m8["scalars"],
        "boundary_instability": m9["scalars"],
        "rollout_wall_time_s": round(p3_roll.wall_time_s, 2),
    }

    p3_arrays: dict[str, torch.Tensor | np.ndarray] = {}
    p3_arrays.update(_rollout_arrays(p3_roll))
    p3_arrays.update(m3["arrays"])
    p3_arrays.update(m4["arrays"])
    p3_arrays.update(m5["arrays"])
    p3_arrays.update(obs["arrays"])
    p3_arrays.update(m8["arrays"])
    p3_arrays.update(m9["arrays"])

    _atomic_write_h5(
        phase3_dir / "eval_series.h5",
        p3_arrays,
        attrs={"system": system_name, "arch": arch, "mode": mode, "seed": seed, "dt": dt},
    )
    _atomic_write_json(phase3_dir / "eval_summary.json", p3_summary)

    # ------------------------------------------------------------------
    # PART B: Phase 4 Pareto Compression Audit (Metric 1 Only)
    # ------------------------------------------------------------------
    pareto_rows: list[dict[str, Any]] = [
        {
            "round": 0,
            "checkpoint": "phase3_best.pt",
            "active_params": p3_active,
            "alloc_params": p3_alloc,
            "pct_pruned": 0.0,
            "completion_rate": p3_roll.completion_rate,
            "energy_drift_mean": m3["scalars"]["true_energy_drift"]["mean"],
            "energy_drift_max": m3["scalars"]["true_energy_drift"]["max"],
            "energy_drift_endpoint": m3["scalars"]["true_energy_drift"]["endpoint_mean"],
            "rms_error_mean": m5["scalars"]["rms_error"]["mean"],
            "rms_error_max": m5["scalars"]["rms_error"]["max"],
            "latency_mean_ms": m7["mean_ms"],
            "latency_std_ms": m7["std_ms"],
        }
    ]

    if not skip_pareto:
        for r in range(1, 6):
            ckpt_name = f"phase4_round{r}_best.pt"
            if not (ckpt_mgr.ckpt_dir / ckpt_name).is_file():
                continue

            if verbose:
                print(f"  [P4 Pareto] Auditing {ckpt_name}...", flush=True)
            r_model, _ = _build_and_load_checkpoint(ckpt_mgr, ckpt_name, meta, sys_obj.dim, dev, periodic_periods=sys_obj.periodic_periods,)
            r_roll = evaluate_rollout(
                z0=z0, dt=dt, eval_steps=eval_steps, f=r_model, integrator=integrator,
                s_state=s_state, norm_mean=norm_mean, norm_scale=norm_scale,
                chunk_size=chunk_size, overflow_bound=overflow_bound, step_divisor=1,
                device=dev, verbose=verbose, tag=f"P4 R{r}",
            )
            r_m3 = compute_energy_metrics(
                sys_obj, r_roll.trajectories, r_roll.valid_steps, strata=strata,
                model=None, chunk_size=chunk_size, device=dev,
            )
            r_m5 = compute_trajectory_fidelity(
                sys_obj, r_roll.trajectories, z_gt, s_state, r_roll.valid_steps,
                dt=dt, t_lambda=t_lambda, tau=float(eval_cfg["predictability"]["tau"]),
                tau_sensitivity=(), strata=strata, chunk_size=chunk_size,
            )
            r_m7 = benchmark_step_latency(
                z0, dt=dt, f=r_model, integrator=integrator, s_state=s_state,
                batch_size=int(lat_cfg["batch_size"]),
                warmup_steps=int(lat_cfg["warmup_steps"]),
                timed_steps=int(lat_cfg["timed_steps"]),
                device=dev,
            )

            r_active = int(r_model.count_active_params())
            r_alloc = int(r_model.count_allocated_params())
            pct_pruned = 100.0 * (1.0 - r_active / float(max(r_alloc, 1)))

            r_summary = {
                "evaluated_utc": datetime.now(timezone.utc).isoformat(),
                "system": system_name,
                "arch": arch,
                "mode": mode,
                "seed": seed,
                "round": r,
                "checkpoint": ckpt_name,
                "active_params": r_active,
                "alloc_params": r_alloc,
                "pct_pruned": pct_pruned,
                "completion_rate": r_roll.completion_rate,
                "energy": r_m3["scalars"],
                "trajectory_fidelity": r_m5["scalars"],
                "latency": r_m7,
            }
            r_arrays: dict[str, torch.Tensor | np.ndarray] = {}
            r_arrays.update(_rollout_arrays(r_roll))
            r_arrays.update(r_m3["arrays"])
            r_arrays.update(r_m5["arrays"])

            _atomic_write_h5(
                pareto_dir / f"round_{r}_eval_series.h5",
                r_arrays,
                attrs={"system": system_name, "arch": arch, "mode": mode, "seed": seed, "round": r},
            )
            _atomic_write_json(pareto_dir / f"round_{r}_eval_summary.json", r_summary)

            pareto_rows.append(
                {
                    "round": r,
                    "checkpoint": ckpt_name,
                    "active_params": r_active,
                    "alloc_params": r_alloc,
                    "pct_pruned": round(pct_pruned, 3),
                    "completion_rate": r_roll.completion_rate,
                    "energy_drift_mean": r_m3["scalars"]["true_energy_drift"]["mean"],
                    "energy_drift_max": r_m3["scalars"]["true_energy_drift"]["max"],
                    "energy_drift_endpoint": r_m3["scalars"]["true_energy_drift"]["endpoint_mean"],
                    "rms_error_mean": r_m5["scalars"]["rms_error"]["mean"],
                    "rms_error_max": r_m5["scalars"]["rms_error"]["max"],
                    "latency_mean_ms": r_m7["mean_ms"],
                    "latency_std_ms": r_m7["std_ms"],
                }
            )

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=PARETO_COLUMNS)
        writer.writeheader()
        writer.writerows(pareto_rows)
        _atomic_write_text(pareto_dir / "pareto_curve.csv", buf.getvalue())

    wall_total = time.perf_counter() - t_total
    if verbose:
        print(
            f"=== Finished {tag} | comp={p3_roll.completion_rate * 100:.1f}% | "
            f"E_mean={m3['scalars']['true_energy_drift']['mean']:.3e} | "
            f"t_div={m5['scalars']['predictability_horizon']['lyapunov']['median']:.2f} T_lam | "
            f"SW={sw_dist:.4f} | lat={m7['mean_ms']:.2f}ms | total={wall_total:.1f}s ===",
            flush=True,
        )
    return p3_summary