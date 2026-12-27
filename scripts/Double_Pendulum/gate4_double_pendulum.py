"""Gate 4 Pre-Generation Bridge: GLRK4 reference convergence check for 4D Double Pendulum.

Aligned with ``gate4_henon_heiles.py``: tests worst-case high-energy flipping orbits
at ``dt`` versus ``dt / 2`` to verify:
1. Zero solver stalls or diverged trajectories.
2. Strict physical admissibility (finiteness) across the entire horizon.
3. Clean short-time manifold-aware trajectory convergence (``< 1e-7``).
4. Machine-grade float64 energy conservation floor (``< 1e-10``).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator
from noethers_mandate.systems import DoublePendulum


def sample_worst_case_orbits(
    sys_obj: DoublePendulum,
    n_orbits: int,
    e_low: float,
    e_high: float,
    seed: int,
) -> np.ndarray:
    """Sample high-energy flipping ICs exactly on the target energy shell."""
    rng = np.random.default_rng(seed)
    states = np.empty((n_orbits, 4), dtype=np.float64)
    count = 0

    while count < n_orbits:
        e_target = float(rng.uniform(e_low, e_high))
        th1 = float(rng.uniform(-math.pi, math.pi))
        th2 = float(rng.uniform(-math.pi, math.pi))
        v_val = float(
            sys_obj.hamiltonian(
                torch.tensor([[th1, th2, 0.0, 0.0]], dtype=torch.float64)
            ).item()
        )
        t_target = e_target - v_val
        if t_target <= 1e-3:
            continue

        # Random momentum direction scaled analytically to hit T == t_target exactly
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        u1, u2 = math.cos(phi), math.sin(phi)
        t_unit = (
            float(
                sys_obj.hamiltonian(
                    torch.tensor([[th1, th2, u1, u2]], dtype=torch.float64)
                ).item()
            )
            - v_val
        )
        scale = math.sqrt(t_target / t_unit)
        states[count] = [th1, th2, scale * u1, scale * u2]
        count += 1

    return states


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 4 GLRK4 Check — 4D Double Pendulum")
    p.add_argument("--config", default="configs/double_pendulum.yaml")
    p.add_argument("--dt", type=float, default=None, help="Optional dt override.")
    p.add_argument("--n-orbits", type=int, default=64)
    p.add_argument("--t-short", type=float, default=2.0)
    p.add_argument("--t-long", type=float, default=20.0)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sys_obj = DoublePendulum.from_config(cfg)
    dt = float(args.dt) if args.dt is not None else float(cfg["integrator"]["dt"])
    e_max = float(cfg["sampling"]["energy_max"])
    e_low = 0.9 * e_max
    seed = int(cfg["sampling"]["data_seed"])

    steps_dt = int(round(args.t_long / dt))
    steps_half = 2 * steps_dt
    short_idx = min(steps_dt, int(round(args.t_short / dt)))

    z0 = sample_worst_case_orbits(sys_obj, args.n_orbits, e_low, e_max, seed)
    e0 = sys_obj.hamiltonian_np(z0)
    e_scale = np.maximum(np.abs(e0), 1e-8)

    glrk = GLRK4Integrator(
        GLRK4Config(
            tol=float(cfg["integrator"]["tol"]),
            max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
            max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
        )
    )
    s_state = np.ones(sys_obj.dim, dtype=np.float64)

    print(f"=== Gate 4 GLRK4 Check: {sys_obj.name} ===", flush=True)
    print(
        f"dt={dt:g}, dt/2={dt / 2.0:g}, N={args.n_orbits} worst-case orbits "
        f"in E=[{e_low:.2f}, {e_max:.2f}]",
        flush=True,
    )

    t0 = time.perf_counter()
    traj_dt, tel_dt = glrk.rollout(
        z0=z0,
        dt=dt,
        n_steps=steps_dt,
        f=sys_obj.vector_field_np,
        s_state=s_state,
        jac_fn=sys_obj.jacobian_np,
    )
    dt_wall = time.perf_counter() - t0

    t1 = time.perf_counter()
    traj_half, tel_half = glrk.rollout(
        z0=z0,
        dt=dt / 2.0,
        n_steps=steps_half,
        f=sys_obj.vector_field_np,
        s_state=s_state,
        jac_fn=sys_obj.jacobian_np,
    )
    half_wall = time.perf_counter() - t1

    # Align trajectories at identical physical timestamps (every 2nd step of dt/2)
    traj_half_aligned = traj_half[:, ::2, :]

    # 1. Short-time manifold-aware convergence error (t <= t_short)
    with torch.no_grad():
        diff_short = sys_obj.state_diff(
            torch.from_numpy(
                np.ascontiguousarray(traj_dt[:, : short_idx + 1, :].reshape(-1, sys_obj.dim))
            ),
            torch.from_numpy(
                np.ascontiguousarray(
                    traj_half_aligned[:, : short_idx + 1, :].reshape(-1, sys_obj.dim)
                )
            ),
        ).numpy()
    max_short_err = float(np.max(np.linalg.norm(diff_short, axis=-1)))

    # 2. Energy-drift floor across full horizon (dt vs dt/2)
    flat_dt = np.ascontiguousarray(traj_dt.reshape(-1, sys_obj.dim))
    h_dt = sys_obj.hamiltonian_np(flat_dt).reshape(args.n_orbits, steps_dt + 1)
    rel_drift_dt = np.abs(h_dt - e0[:, None]) / e_scale[:, None]
    max_drift_dt = float(np.max(rel_drift_dt))
    mean_drift_dt = float(np.mean(rel_drift_dt))

    flat_half = np.ascontiguousarray(traj_half_aligned.reshape(-1, sys_obj.dim))
    h_half = sys_obj.hamiltonian_np(flat_half).reshape(args.n_orbits, steps_dt + 1)
    rel_drift_half = np.abs(h_half - e0[:, None]) / e_scale[:, None]
    max_drift_half = float(np.max(rel_drift_half))
    scaling_ratio = max_drift_dt / max(max_drift_half, 1e-30)

    # 3. Admissibility check
    with torch.no_grad():
        all_admissible = bool(sys_obj.is_admissible(torch.from_numpy(flat_dt)).all().item())

    # 4. Solver health
    diverged_dt = int(np.sum(tel_dt["diverged_mask"]))
    diverged_half = int(np.sum(tel_half["diverged_mask"]))
    newton_dt = int(np.sum(tel_dt["newton_fallbacks"]))
    newton_half = int(np.sum(tel_half["newton_fallbacks"]))

    print(f"Short-time max ||z_dt - z_dt/2|| (t <= {args.t_short:g}): {max_short_err:.3e}")
    print(f"GLRK4(dt)   max/mean rel energy drift (t <= {args.t_long:g}): {max_drift_dt:.3e} / {mean_drift_dt:.3e}")
    print(
        f"GLRK4(dt/2) max      rel energy drift (t <= {args.t_long:g}): {max_drift_half:.3e} "
        f"(scaling ratio: {scaling_ratio:.1f}x)"
    )
    print(f"Admissibility (all states finite):                    {all_admissible}")
    print(f"Diverged trajectories (dt / dt/2):                    {diverged_dt} / {diverged_half}")
    print(f"Newton fallbacks      (dt / dt/2):                    {newton_dt} / {newton_half}")
    print(f"Wall time             (dt / dt/2):                    {dt_wall:.1f}s / {half_wall:.1f}s")

    passed = (
        diverged_dt == 0
        and diverged_half == 0
        and all_admissible
        and max_drift_dt < 1e-10
        and max_short_err < 1e-7
    )
    print(f"GATE 4 VERDICT: {'PASS' if passed else 'FAIL (refine dt or energy_max in YAML)'}", flush=True)


if __name__ == "__main__":
    main()
