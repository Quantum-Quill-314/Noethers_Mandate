"""Production 4-Phase Training CLI for The Noether Mandate (strict torch.float64).

Wires frozen system YAML configs and train/val HDF5 splits into ``FourPhaseTrainer``:
- Knob A (Phases 1–2): Seeded per-epoch, per-trajectory subsampling (default K=850
  states/trajectory for train; deterministic evenly spaced grid for val).
- Knob B (Phases 3–4): Seeded per-epoch, per-trajectory rollout window slicing
  (default S=16 windows/trajectory of length H+1=16 for train; fixed evenly spaced
  exam grid for val).
- Never opens ``calib.h5`` or ``test.h5``.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, IterableDataset

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import (
    PRODUCTION_SEEDS,
    VALID_ARCHITECTURES,
    VALID_MODES,
    build_model,
)
from noethers_mandate.systems.base import HamiltonianSystem
from noethers_mandate.systems import HamiltonianSystem, build_system
from noethers_mandate.systems.henon_heiles import HenonHeiles
from noethers_mandate.systems import build_system
from noethers_mandate.training import (
    FourPhaseTrainer,
    Phase1Config,
    Phase2Config,
    Phase3Config,
    Phase4Config,
    RunCheckpointManager,
    TrainerConfig,
    seed_everything,
)

# Maps each KAN architecture to its constructor resolution kwarg
_KAN_RES_KEY: dict[str, str] = {
    "bspline_kan": "grid_size",
    "cheb_kan": "degree",
    "fourier_kan": "harmonics",
    "wav_kan": "num_wavelets",
}


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' while strictly rejecting Apple Silicon MPS."""
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)
    if dev.type == "mps":
        raise ValueError("Apple Silicon MPS does not support float64 and is strictly banned.")
    return dev


def load_system(cfg: dict[str, Any]) -> HamiltonianSystem:
    """Instantiate the analytical physical universe specified by ``cfg['system']``."""
    return build_system(cfg)

def resolve_loss_topology(
    sys_obj: HamiltonianSystem,
) -> tuple[torch.Tensor | None, Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None]:
    """Route circular 2*pi systems to C^inf chordal periodic_mask; others to state_diff."""
    periods = sys_obj.periodic_periods
    if periods is not None:
        non_none = [p for p in periods if p is not None]
        if non_none and all(math.isclose(p, 2.0 * math.pi, rel_tol=1e-9, abs_tol=1e-12) for p in non_none):
            periodic_mask = torch.tensor([p is not None for p in periods], dtype=torch.bool)
            return periodic_mask, None
    return None, sys_obj.state_diff


def load_split_trajectories(h5_path: Path) -> torch.Tensor:
    """Load completed ``float64`` trajectories of shape ``(N_traj, T, D)`` from HDF5."""
    if not h5_path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {h5_path}")
    with h5py.File(h5_path, "r") as fh:
        key = next((k for k in ("trajectories", "z", "states") if k in fh), None)
        if key is None:
            raise KeyError(f"No trajectory dataset in {h5_path}. Keys: {list(fh.keys())}")
        traj = np.asarray(fh[key][:], dtype=np.float64)
        if "completed_mask" in fh:
            mask = np.asarray(fh["completed_mask"][:], dtype=bool)
            traj = traj[mask]
    if traj.ndim != 3:
        raise ValueError(f"Expected 3D trajectory tensor (N, T, D), got shape {traj.shape}.")
    return torch.from_numpy(np.ascontiguousarray(traj))


def compute_train_scales(
    trajectories: torch.Tensor,
    vector_field_fn: Callable[[torch.Tensor], torch.Tensor],
    chunk_trajs: int = 100,
    floor: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact ``(mean, s_state, s_deriv)`` over ``train.h5`` in memory-safe chunks."""
    n_traj, t_len, dim = trajectories.shape
    n_total = n_traj * t_len

    sum_z = torch.zeros(dim, dtype=torch.float64)
    sum_z2 = torch.zeros(dim, dtype=torch.float64)
    sum_dz = torch.zeros(dim, dtype=torch.float64)
    sum_dz2 = torch.zeros(dim, dtype=torch.float64)

    with torch.no_grad():
        for start in range(0, n_traj, chunk_trajs):
            end = min(start + chunk_trajs, n_traj)
            z_flat = trajectories[start:end].reshape(-1, dim)
            dz_flat = vector_field_fn(z_flat)
            sum_z += z_flat.sum(dim=0)
            sum_z2 += (z_flat * z_flat).sum(dim=0)
            sum_dz += dz_flat.sum(dim=0)
            sum_dz2 += (dz_flat * dz_flat).sum(dim=0)

    mean_z = sum_z / float(n_total)
    var_z = (sum_z2 / float(n_total) - mean_z * mean_z).clamp_min(0.0)
    s_state = torch.sqrt(var_z).clamp_min(floor)

    mean_dz = sum_dz / float(n_total)
    var_dz = (sum_dz2 / float(n_total) - mean_dz * mean_dz).clamp_min(0.0)
    s_deriv = torch.sqrt(var_dz).clamp_min(floor)

    return mean_z, s_state, s_deriv


def build_arch_config(
    arch: str,
    cfg: dict[str, Any],
    start_at_min_res: bool = True,
) -> tuple[dict[str, Any], tuple[int, ...], int]:
    """Extract ``(model_kwargs, resolution_schedule, param_ceiling)`` from frozen YAML."""
    calib = cfg["calibration"]
    param_ceiling = int(calib["param_ceiling"])

    if arch == "mlp":
        mlp_cfg = calib["mlp"]
        return (
            {
                "hidden_dim": int(mlp_cfg["hidden_dim"]),
                "num_hidden_layers": int(mlp_cfg["num_hidden_layers"]),
            },
            (),
            param_ceiling,
        )

    kan_cfg = calib["kan"][arch]
    res_key = _KAN_RES_KEY[arch]
    schedule = tuple(int(r) for r in kan_cfg["resolution_schedule"])
    init_res = schedule[0] if start_at_min_res else int(kan_cfg[res_key])
    return (
        {
            "hidden_dims": [int(w) for w in kan_cfg["hidden_dims"]],
            res_key: init_res,
        },
        schedule,
        param_ceiling,
    )


# ----------------------------------------------------------------------
# Knob A & Knob B Pre-Batched IterableDatasets (Zero Collation Overhead)
# ----------------------------------------------------------------------
class PerTrajectoryDerivativeDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Knob A: Samples ``k_per_traj`` states per trajectory every epoch.

    - ``fixed=False`` (train): Draws fresh seeded random timestamps per trajectory
      each epoch, preserving exact Low/Mid/High FTLE stratum balance.
    - ``fixed=True`` (val): Uses an evenly spaced, deterministic grid every epoch
      for noise-free validation tracking.
    """

    def __init__(
        self,
        trajectories: torch.Tensor,
        vector_field_fn: Callable[[torch.Tensor], torch.Tensor],
        k_per_traj: int = 850,
        batch_size: int = 1024,
        seed: int = 69,
        shuffle: bool = True,
        fixed: bool = False,
    ) -> None:
        super().__init__()
        if trajectories.ndim != 3 or trajectories.dtype != torch.float64:
            raise ValueError("trajectories must be a 3D torch.float64 tensor (N, T, D).")
        if k_per_traj < 1:
            raise ValueError(f"k_per_traj must be >= 1, got {k_per_traj}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.trajectories = trajectories
        self.vector_field_fn = vector_field_fn
        self.k_per_traj = int(k_per_traj)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.fixed = bool(fixed)
        self._epoch = 0

        self.n_traj, self.t_len, self.dim = trajectories.shape
        self.total_samples = self.n_traj * self.k_per_traj

    def __len__(self) -> int:
        return math.ceil(self.total_samples / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        gen = torch.Generator()
        gen.manual_seed(self.seed if self.fixed else self.seed + self._epoch)
        if not self.fixed:
            self._epoch += 1

        if self.fixed:
            t_grid = torch.linspace(0, self.t_len - 1, steps=self.k_per_traj).round().long()
            t_idx = t_grid.unsqueeze(0).expand(self.n_traj, self.k_per_traj)
        else:
            t_idx = torch.randint(0, self.t_len, (self.n_traj, self.k_per_traj), generator=gen)

        traj_idx = torch.arange(self.n_traj, dtype=torch.long).unsqueeze(1)
        z_all = self.trajectories[traj_idx, t_idx].reshape(self.total_samples, self.dim)

        with torch.no_grad():
            dz_all = self.vector_field_fn(z_all)

        if self.shuffle and not self.fixed:
            perm = torch.randperm(self.total_samples, generator=gen)
            z_all = z_all.index_select(0, perm)
            dz_all = dz_all.index_select(0, perm)

        for start in range(0, self.total_samples, self.batch_size):
            end = min(start + self.batch_size, self.total_samples)
            yield z_all[start:end], dz_all[start:end]


class PerTrajectoryRolloutDataset(IterableDataset[tuple[torch.Tensor]]):
    """Knob B: Slices ``s_per_traj`` windows of length ``horizon + 1`` per trajectory.

    Yields 1-tuples ``(z_traj_batch,)`` of shape ``(B, horizon + 1, D)`` matching
    ``FourPhaseTrainer``'s rollout loader contract.
    """

    def __init__(
        self,
        trajectories: torch.Tensor,
        s_per_traj: int = 16,
        horizon: int = 15,
        batch_size: int = 256,
        seed: int = 69,
        shuffle: bool = True,
        fixed: bool = False,
    ) -> None:
        super().__init__()
        if trajectories.ndim != 3 or trajectories.dtype != torch.float64:
            raise ValueError("trajectories must be a 3D torch.float64 tensor (N, T, D).")
        if s_per_traj < 1:
            raise ValueError(f"s_per_traj must be >= 1, got {s_per_traj}.")
        if horizon < 1 or horizon >= trajectories.shape[1]:
            raise ValueError(
                f"horizon must satisfy 1 <= horizon < T ({trajectories.shape[1]}), got {horizon}."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.trajectories = trajectories
        self.s_per_traj = int(s_per_traj)
        self.horizon = int(horizon)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.fixed = bool(fixed)
        self._epoch = 0

        self.n_traj, self.t_len, self.dim = trajectories.shape
        self.max_start = self.t_len - (self.horizon + 1)
        self.total_windows = self.n_traj * self.s_per_traj

    def __len__(self) -> int:
        return math.ceil(self.total_windows / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor]]:
        gen = torch.Generator()
        gen.manual_seed(self.seed if self.fixed else self.seed + self._epoch)
        if not self.fixed:
            self._epoch += 1

        if self.fixed:
            s_grid = torch.linspace(0, self.max_start, steps=self.s_per_traj).round().long()
            starts = s_grid.unsqueeze(0).expand(self.n_traj, self.s_per_traj)
        else:
            starts = torch.randint(
                0, self.max_start + 1, (self.n_traj, self.s_per_traj), generator=gen
            )

        offsets = torch.arange(self.horizon + 1, dtype=torch.long).view(1, 1, -1)
        time_idx = starts.unsqueeze(-1) + offsets  # (N_traj, S, H+1)
        traj_idx = torch.arange(self.n_traj, dtype=torch.long).view(self.n_traj, 1, 1)

        windows = self.trajectories[traj_idx, time_idx].reshape(
            self.total_windows, self.horizon + 1, self.dim
        )

        if self.shuffle and not self.fixed:
            perm = torch.randperm(self.total_windows, generator=gen)
            windows = windows.index_select(0, perm)

        for start in range(0, self.total_windows, self.batch_size):
            end = min(start + self.batch_size, self.total_windows)
            yield (windows[start:end],)


# ----------------------------------------------------------------------
# Production Run Entry Point
# ----------------------------------------------------------------------
def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one full 4-phase production run from frozen YAML and train/val splits."""
    torch.set_default_dtype(torch.float64)
    device = resolve_device(args.device)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("status") != "frozen":
        raise RuntimeError(f"Refusing to train on non-frozen config: {args.config}")

    system_name = str(cfg["system"])
    sys_obj = load_system(cfg)
    dt = float(cfg["integrator"]["dt"])
    t_lambda = float(cfg["horizon"]["characteristic_lyapunov_time"])

    data_dir = Path(args.data_dir) if args.data_dir else Path("data") / system_name
    train_traj = load_split_trajectories(data_dir / "train.h5")
    val_traj = load_split_trajectories(data_dir / "val.h5")

    mean_z, s_state, s_deriv = compute_train_scales(train_traj, sys_obj.vector_field)

    seed_everything(args.seed)
    model_kwargs, res_schedule, param_ceiling = build_arch_config(args.arch, cfg)
    model = build_model(
        arch=args.arch,
        mode=args.mode,
        in_dim=sys_obj.dim,
        config=model_kwargs,
        mean=mean_z,
        scale=s_state,
        periodic_periods=sys_obj.periodic_periods,
    )

    ckpt_mgr = RunCheckpointManager(
        runs_root=args.runs_root,
        system=system_name,
        arch=args.arch,
        mode=args.mode,
        seed=args.seed,
    )
    if not ckpt_mgr.meta_path.exists():
        ckpt_mgr.write_meta(
            model=model,
            s_deriv=s_deriv,
            s_state=s_state,
            backward_mode=args.backward_mode,
            param_ceiling=param_ceiling,
            system_config=cfg,
            characteristic_lyapunov_time=t_lambda,
            dataloader_seed=args.seed,
        )

    im_cfg = ImplicitMidpointConfig(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
        backward_mode=args.backward_mode,
    )
    integrator = ImplicitMidpointIntegrator(config=im_cfg)

    trainer_cfg = TrainerConfig(
        dt=dt,
        phase1=Phase1Config(),
        phase2=Phase2Config(
            resolution_schedule=res_schedule,
            param_ceiling=param_ceiling,
        ),
        phase3=Phase3Config(),
        phase4=Phase4Config(),
    )

    # Pre-batched IterableDatasets (batch_size=None avoids redundant collation)
    deriv_train_loader = DataLoader(
        PerTrajectoryDerivativeDataset(
            train_traj,
            sys_obj.vector_field,
            k_per_traj=args.k_per_traj,
            batch_size=args.deriv_batch_size,
            seed=args.seed,
            shuffle=True,
            fixed=False,
        ),
        batch_size=None,
    )
    deriv_val_loader = DataLoader(
        PerTrajectoryDerivativeDataset(
            val_traj,
            sys_obj.vector_field,
            k_per_traj=args.k_per_traj,
            batch_size=args.deriv_batch_size,
            seed=args.seed,
            shuffle=False,
            fixed=True,
        ),
        batch_size=None,
    )
    rollout_train_loader = DataLoader(
        PerTrajectoryRolloutDataset(
            train_traj,
            s_per_traj=args.s_per_traj,
            horizon=trainer_cfg.phase3.val_horizon,
            batch_size=args.rollout_batch_size,
            seed=args.seed + 10_000,
            shuffle=True,
            fixed=False,
        ),
        batch_size=None,
    )
    rollout_val_loader = DataLoader(
        PerTrajectoryRolloutDataset(
            val_traj,
            s_per_traj=args.s_per_traj,
            horizon=trainer_cfg.phase3.val_horizon,
            batch_size=args.rollout_batch_size,
            seed=args.seed + 10_000,
            shuffle=False,
            fixed=True,
        ),
        batch_size=None,
    )

    # Deterministic raw physical validation states for Phase 4 KAN activation pruning
    # (normalized internally by model.apply_pruning_step inside FourPhaseTrainer)
    t_prune = torch.linspace(0, val_traj.shape[1] - 1, steps=32).round().long()
    z_val_prune = val_traj[:, t_prune, :].reshape(-1, sys_obj.dim)

    def _rebuild_model(target_res: int) -> Any:
        rebuilt_kwargs = dict(model_kwargs)
        if args.arch in _KAN_RES_KEY:
            rebuilt_kwargs[_KAN_RES_KEY[args.arch]] = int(target_res)
        return build_model(
            arch=args.arch,
            mode=args.mode,
            in_dim=sys_obj.dim,
            config=rebuilt_kwargs,
            mean=mean_z,
            scale=s_state,
            periodic_periods=sys_obj.periodic_periods,
        ).to(device=device, dtype=torch.float64)

    periodic_mask, state_diff_fn = resolve_loss_topology(sys_obj)

    trainer = FourPhaseTrainer(
        model=model,
        integrator=integrator,
        ckpt_manager=ckpt_mgr,
        config=trainer_cfg,
        s_deriv=s_deriv,
        s_state=s_state,
        energy_fn=sys_obj.hamiltonian,
        periodic_mask=periodic_mask,
        state_diff_fn=state_diff_fn,
        device=device,
        verbose=not args.quiet,
        rebuild_model_fn=_rebuild_model,
    )
    return trainer.fit(
        deriv_train_loader=deriv_train_loader,
        deriv_val_loader=deriv_val_loader,
        rollout_train_loader=rollout_train_loader,
        rollout_val_loader=rollout_val_loader,
        z_val_prune=z_val_prune,
        start_phase=getattr(args, "start_phase", 1),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The Noether Mandate — 4-Phase Production Trainer")
    parser.add_argument("--config", default="configs/henon_heiles.yaml")
    parser.add_argument("--arch", choices=VALID_ARCHITECTURES, required=True)
    parser.add_argument("--mode", choices=VALID_MODES, required=True)
    parser.add_argument("--seed", type=int, choices=PRODUCTION_SEEDS, default=69)
    parser.add_argument("--k-per-traj", type=int, default=850, help="Knob A: states/traj/epoch.")
    parser.add_argument("--s-per-traj", type=int, default=16, help="Knob B: windows/traj/epoch.")
    parser.add_argument("--deriv-batch-size", type=int, default=1024)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument("--backward-mode", choices=("unrolled", "ift"), default="ift")
    parser.add_argument("--device", default="auto", help="'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--start-phase", type=int, choices=(1, 3), default=1)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()