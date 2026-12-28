"""Unit, edge-case, and verbose 2-epoch Knob A / Knob B timing tests for scripts/train.py."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import ModuleType
import gc

import pytest
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from noethers_mandate.integrators.implicit_midpoint import (
    ImplicitMidpointConfig,
    ImplicitMidpointIntegrator,
)
from noethers_mandate.models import VALID_ARCHITECTURES, build_model
from noethers_mandate.systems.henon_heiles import HenonHeiles
from noethers_mandate.training.checkpoints import seed_everything
from noethers_mandate.training.losses import derivative_loss, rollout_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "henon_heiles.yaml"
TRAIN_H5_PATH = REPO_ROOT / "data" / "henon_heiles" / "train.h5"


def _load_train_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_train_module()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@pytest.fixture(scope="module")
def henon_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def benchmark_data(henon_config: dict) -> tuple[torch.Tensor, HenonHeiles, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load real train.h5 if present, else synthesize a 900-trajectory float64 fallback."""
    sys_obj = HenonHeiles.from_config(henon_config)
    if TRAIN_H5_PATH.is_file():
        traj = train_mod.load_split_trajectories(TRAIN_H5_PATH)
        source = f"real train.h5 {tuple(traj.shape)}"
    else:
        torch.manual_seed(69)
        traj = 0.25 * torch.randn((900, 1000, sys_obj.dim), dtype=torch.float64)
        source = f"synthetic fallback {tuple(traj.shape)}"

    mean_z, s_state, s_deriv = train_mod.compute_train_scales(traj, sys_obj.vector_field)
    return traj, sys_obj, mean_z, s_state, s_deriv, source


# ======================================================================
# 1. Unit & Edge-Case Tests
# ======================================================================
def test_knob_a_dataset_balance_resampling_and_guards() -> None:
    """Knob A must yield exact N*K states, resample each epoch, and keep val fixed."""
    sys_obj = HenonHeiles(lam=1.0)
    traj = torch.randn((6, 50, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        train_mod.PerTrajectoryDerivativeDataset(traj, sys_obj.vector_field, k_per_traj=0)
    with pytest.raises(ValueError):
        train_mod.PerTrajectoryDerivativeDataset(traj, sys_obj.vector_field, batch_size=0)
    with pytest.raises(ValueError):
        train_mod.PerTrajectoryDerivativeDataset(traj.to(torch.float32), sys_obj.vector_field)

    ds_tr = train_mod.PerTrajectoryDerivativeDataset(
        traj, sys_obj.vector_field, k_per_traj=10, batch_size=25, seed=69, shuffle=True, fixed=False
    )
    ep1 = torch.cat([z for z, _ in DataLoader(ds_tr, batch_size=None)], dim=0)
    ep2 = torch.cat([z for z, _ in DataLoader(ds_tr, batch_size=None)], dim=0)
    assert ep1.shape == (60, 4) and ep1.dtype == torch.float64
    assert not torch.equal(ep1, ep2)

    ds_va = train_mod.PerTrajectoryDerivativeDataset(
        traj, sys_obj.vector_field, k_per_traj=10, batch_size=25, seed=69, shuffle=False, fixed=True
    )
    va1 = torch.cat([z for z, _ in DataLoader(ds_va, batch_size=None)], dim=0)
    va2 = torch.cat([z for z, _ in DataLoader(ds_va, batch_size=None)], dim=0)
    assert torch.equal(va1, va2)


def test_knob_b_dataset_shapes_resampling_and_guards() -> None:
    """Knob B must yield 1-tuples of shape (B, H+1, D), resample train, and freeze val."""
    traj = torch.randn((6, 50, 4), dtype=torch.float64)

    with pytest.raises(ValueError):
        train_mod.PerTrajectoryRolloutDataset(traj, s_per_traj=0, horizon=15)
    with pytest.raises(ValueError):
        train_mod.PerTrajectoryRolloutDataset(traj, s_per_traj=4, horizon=50)

    ds_tr = train_mod.PerTrajectoryRolloutDataset(
        traj, s_per_traj=4, horizon=15, batch_size=10, seed=69, shuffle=True, fixed=False
    )
    ep1 = torch.cat([w for (w,) in DataLoader(ds_tr, batch_size=None)], dim=0)
    ep2 = torch.cat([w for (w,) in DataLoader(ds_tr, batch_size=None)], dim=0)
    assert ep1.shape == (24, 16, 4) and ep1.dtype == torch.float64
    assert not torch.equal(ep1, ep2)

    ds_va = train_mod.PerTrajectoryRolloutDataset(
        traj, s_per_traj=4, horizon=15, batch_size=10, seed=69, shuffle=False, fixed=True
    )
    va1 = torch.cat([w for (w,) in DataLoader(ds_va, batch_size=None)], dim=0)
    va2 = torch.cat([w for (w,) in DataLoader(ds_va, batch_size=None)], dim=0)
    assert torch.equal(va1, va2)


@pytest.mark.parametrize("arch", VALID_ARCHITECTURES)
def test_yaml_arch_config_starts_at_rung0_and_respects_ceiling(arch: str, henon_config: dict) -> None:
    """All 5 architectures must load cleanly from YAML at rung 0 and fit under param_ceiling at max res."""
    kwargs_min, schedule, ceiling = train_mod.build_arch_config(arch, henon_config, start_at_min_res=True)
    m_min = build_model(arch, "symplectic", in_dim=4, config=kwargs_min)
    assert m_min.engine.count_allocated_params() <= ceiling

    if arch != "mlp":
        assert m_min.engine.basis_resolution == schedule[0]
        kwargs_max, _, _ = train_mod.build_arch_config(arch, henon_config, start_at_min_res=False)
        m_max = build_model(arch, "symplectic", in_dim=4, config=kwargs_max)
        assert m_max.engine.count_allocated_params() <= ceiling


# ======================================================================
# 2. Verbose 2-Epoch Knob A Benchmarks (5 Architectures, K=750)
# ======================================================================
@pytest.mark.parametrize("arch", VALID_ARCHITECTURES)
def test_benchmark_knob_a_two_epochs(
    arch: str,
    henon_config: dict,
    benchmark_data: tuple,
) -> None:
    """Measure 2 sample Phase 1 epochs at K=750, batch_size=1024 (symplectic worst-case)."""
    traj, sys_obj, mean_z, s_state, s_deriv, source = benchmark_data
    device = train_mod.resolve_device("auto")
    k_per_traj = 750
    batch_size = 1024

    seed_everything(69)
    kwargs, _, _ = train_mod.build_arch_config(arch, henon_config, start_at_min_res=True)
    model = build_model(
        arch, "symplectic", in_dim=sys_obj.dim, config=kwargs, mean=mean_z, scale=s_state
    ).to(device=device, dtype=torch.float64)
    s_deriv_dev = s_deriv.to(device=device, dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    loader = DataLoader(
        train_mod.PerTrajectoryDerivativeDataset(
            traj,
            sys_obj.vector_field,
            k_per_traj=k_per_traj,
            batch_size=batch_size,
            seed=69,
            shuffle=True,
            fixed=False,
        ),
        batch_size=None,
    )

    print(
        f"\n[KNOB A BENCHMARK] arch={arch:11s} | mode=symplectic | device={device} | "
        f"K={k_per_traj} ({traj.shape[0] * k_per_traj:,} states/ep, bs={batch_size}) | {source}",
        flush=True,
    )

    ep_times: list[float] = []
    for ep in range(1, 3):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        t0 = time.perf_counter()

        n_batches = 0
        mse_sum = 0.0
        for zb, dzb in loader:
            zb = zb.to(device=device, dtype=torch.float64)
            dzb = dzb.to(device=device, dtype=torch.float64)
            opt.zero_grad(set_to_none=True)
            out = derivative_loss(model, zb, dzb, s_deriv_dev, l1_weight=1e-4, entropy_weight=1e-4)
            assert torch.isfinite(out.total)
            out.total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            mse_sum += float(out.data_loss.detach().item())
            n_batches += 1

        _sync(device)
        dt_ep = time.perf_counter() - t0
        ep_times.append(dt_ep)
        vram_str = (
            f" | peak_vram={torch.cuda.max_memory_allocated(device) / (1024**3):.2f} GB"
            if device.type == "cuda"
            else ""
        )
        print(
            f"  [Knob A | {arch:11s}] ep {ep}/2 | wall={dt_ep:6.2f}s "
            f"({1000.0 * dt_ep / max(n_batches, 1):5.2f} ms/batch, {n_batches} batches) | "
            f"mse={mse_sum / max(n_batches, 1):.3e}{vram_str}",
            flush=True,
        )

    mean_ep = sum(ep_times) / len(ep_times)
    print(
        f"  --> [Knob A SUMMARY | {arch:11s}] mean={mean_ep:.2f}s/ep | "
        f"est 50-ep Phase 1 = {mean_ep * 50 / 60.0:.2f} min",
        flush=True,
    )
    assert len(ep_times) == 2 and all(t > 0.0 for t in ep_times)


# ======================================================================
# 3. Verbose 2-Epoch Knob B Benchmarks (5 Architectures, S=16, H=15)
# ======================================================================
@pytest.mark.parametrize("arch", VALID_ARCHITECTURES)
def test_benchmark_knob_b_two_epochs(
    arch: str,
    henon_config: dict,
    benchmark_data: tuple,
) -> None:
    """Measure 2 sample Phase 3 Stage-2 epochs at S=16, H=15, max basis resolution (worst-case)."""
    traj, sys_obj, mean_z, s_state, s_deriv, source = benchmark_data
    device = train_mod.resolve_device("auto")
    s_per_traj = 16
    horizon = 15
    batch_size = 256
    dt = float(henon_config["integrator"]["dt"])

    seed_everything(69)
    # Use max basis resolution to measure true Phase 3 worst-case cost
    kwargs, _, _ = train_mod.build_arch_config(arch, henon_config, start_at_min_res=False)
    model = build_model(
        arch, "symplectic", in_dim=sys_obj.dim, config=kwargs, mean=mean_z, scale=s_state
    ).to(device=device, dtype=torch.float64)
    s_state_dev = s_state.to(device=device, dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)

    im_cfg = ImplicitMidpointConfig(
        tol=float(henon_config["integrator"]["tol"]),
        max_fp_iters=int(henon_config["integrator"]["max_fp_iters"]),
        max_newton_iters=int(henon_config["integrator"]["max_newton_iters"]),
        backward_mode="ift",
    )
    integrator = ImplicitMidpointIntegrator(config=im_cfg)

    loader = DataLoader(
        train_mod.PerTrajectoryRolloutDataset(
            traj,
            s_per_traj=s_per_traj,
            horizon=horizon,
            batch_size=batch_size,
            seed=69 + 10_000,
            shuffle=True,
            fixed=False,
        ),
        batch_size=None,
    )

    print(
        f"\n[KNOB B BENCHMARK] arch={arch:11s} | mode=symplectic (max_res) | device={device} | "
        f"S={s_per_traj}, H={horizon} ({traj.shape[0] * s_per_traj:,} windows/ep, bs={batch_size}) | {source}",
        flush=True,
    )

    # 50-batch Phase 1 warm-up (~1s) so untrained KANs don't thrash Newton fallback
    s_deriv_dev = s_deriv.to(device=device, dtype=torch.float64)
    warmup_opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    warmup_loader = DataLoader(
        train_mod.PerTrajectoryDerivativeDataset(
            traj, sys_obj.vector_field, k_per_traj=100, batch_size=1024, seed=69, shuffle=True
        ),
        batch_size=None,
    )
    model.train()
    for step_idx, (zb, dzb) in enumerate(warmup_loader):
        if step_idx >= 50:
            break
        zb = zb.to(device=device, dtype=torch.float64)
        dzb = dzb.to(device=device, dtype=torch.float64)
        warmup_opt.zero_grad(set_to_none=True)
        out_w = derivative_loss(model, zb, dzb, s_deriv_dev)
        out_w.total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        warmup_opt.step()
    del warmup_opt, warmup_loader

    ep_times: list[float] = []
    try:
        for ep in range(1, 3):
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            t0 = time.perf_counter()

            n_batches = 0
            mse_sum = 0.0
            for (z_traj,) in loader:
                z_traj = z_traj.to(device=device, dtype=torch.float64)
                opt.zero_grad(set_to_none=True)
                out = rollout_loss(
                    model=model,
                    integrator=integrator,
                    z_traj=z_traj,
                    dt=dt,
                    s_state=s_state_dev,
                    l1_weight=1e-4,
                    entropy_weight=1e-4,
                )
                assert torch.isfinite(out.total)
                out.total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                mse_sum += float(out.data_loss.detach().item())
                n_batches += 1

            _sync(device)
            dt_ep = time.perf_counter() - t0
            ep_times.append(dt_ep)
            vram_str = (
                f" | peak_vram={torch.cuda.max_memory_allocated(device) / (1024**3):.2f} GB"
                if device.type == "cuda"
                else ""
            )
            print(
                f"  [Knob B | {arch:11s}] ep {ep}/2 | wall={dt_ep:6.2f}s "
                f"({1000.0 * dt_ep / max(n_batches, 1):6.2f} ms/batch, {n_batches} batches) | "
                f"mse={mse_sum / max(n_batches, 1):.3e}{vram_str}",
                flush=True,
            )
    finally:
        del model, opt
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    mean_ep = sum(ep_times) / len(ep_times)
    print(
        f"  --> [Knob B SUMMARY | {arch:11s}] mean={mean_ep:.2f}s/ep | "
        f"est 70-ep Phase 3 (worst-case H=15) = {mean_ep * 70 / 60.0:.2f} min",
        flush=True,
    )
    assert len(ep_times) == 2 and all(t > 0.0 for t in ep_times)

def test_resolve_loss_topology_routes_double_pendulum_to_chordal_mask() -> None:
    """DoublePendulum must use C^inf periodic_mask; LJ and HH must keep state_diff_fn."""
    from noethers_mandate.systems import DoublePendulum, HenonHeiles, LennardJones

    dp_mask, dp_fn = train_mod.resolve_loss_topology(DoublePendulum())
    assert dp_fn is None
    assert dp_mask is not None and dp_mask.tolist() == [True, True, False, False]

    lj_mask, lj_fn = train_mod.resolve_loss_topology(LennardJones())
    assert lj_mask is None and lj_fn is not None

    hh_mask, hh_fn = train_mod.resolve_loss_topology(HenonHeiles())
    assert hh_mask is None and hh_fn is not None
