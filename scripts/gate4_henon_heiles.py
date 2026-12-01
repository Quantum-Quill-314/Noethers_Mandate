"""Gate 4 Pre-Generation Bridge: GLRK4 reference convergence check for Hénon-Heiles.

Tests worst-case initial conditions near ``energy_max`` (97.75% of E_crit) at
``dt`` versus ``dt / 2`` to verify:
1. Zero solver stalls or diverged trajectories.
2. Strict central-triangle containment across the entire horizon.
3. Clean short-time trajectory convergence (before chaotic divergence dominates).
4. Near-machine-precision float64 energy conservation floor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator
from noethers_mandate.systems.henon_heiles import HenonHeiles


def _sample_worst_case_ics(
    sys: HenonHeiles,
    n_trajs: int,
    e_low: float,
    e_high: float,
    seed: int,
) -> np.ndarray:
    """Rejection-sample admissible initial conditions inside [e_low, e_high]."""
    rng = np.random.default_rng(seed)
    accepted: list[np.ndarray] = []
    inv_lam = 1.0 / sys.lam
    p_max = np.sqrt(2.0 * e_high)

    while sum(chunk.shape[0] for chunk in accepted) < n_trajs:
        batch = 4096
        x = rng.uniform(-inv_lam, inv_lam, size=batch)
        y = rng.uniform(-0.5 * inv_lam, inv_lam, size=batch)
        px = rng.uniform(-p_max, p_max, size=batch)
        py = rng.uniform(-p_max, p_max, size=batch)
        z_cand = np.stack((x, y, px, py), axis=1).astype(np.float64)

        z_t = torch.from_numpy(z_cand)
        with torch.no_grad():
            admissible = sys.is_admissible(z_t).numpy()
            energies = sys.hamiltonian(z_t).numpy()

        mask = admissible & (energies >= e_low) & (energies <= e_high)
        if np.any(mask):
            accepted.append(z_cand[mask])

    return np.concatenate(accepted, axis=0)[:n_trajs]


def main() -> None:
    cfg_path = Path("configs/henon_heiles.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sys = HenonHeiles.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    e_max = float(cfg["sampling"]["energy_max"])
    seed = int(cfg["sampling"]["data_seed"])

    # Worst-case band: top 2% below energy_max (deepest chaos near saddle points)
    e_low = 0.98 * e_max
    n_trajs = 64
    t_short = 10.0  # Short-time convergence check (pre-chaotic divergence)
    t_long = 50.0   # Longer energy-drift & containment audit

    steps_dt = int(round(t_long / dt))
    steps_half = 2 * steps_dt
    short_idx = int(round(t_short / dt))

    z0 = _sample_worst_case_ics(sys, n_trajs=n_trajs, e_low=e_low, e_high=e_max, seed=seed)
    e0 = sys.hamiltonian_np(z0)
    e_scale = np.maximum(np.abs(e0), 1e-8)

    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )
    integrator = GLRK4Integrator(config=glrk_cfg)

    print(f"=== Gate 4 GLRK4 Check: {sys.name} ===")
    print(f"dt={dt}, dt/2={dt / 2.0}, N={n_trajs} worst-case orbits in E=[{e_low:.5f}, {e_max:.5f}]")

    s_state = np.ones(sys.dim, dtype=np.float64)

    # Integrate at dt and dt / 2
    traj_dt, tel_dt = integrator.rollout(
        z0=z0,
        dt=dt,
        n_steps=steps_dt,
        f=sys.vector_field_np,
        s_state=s_state,
        jac_fn=sys.jacobian_np,
    )
    traj_half, tel_half = integrator.rollout(
        z0=z0,
        dt=dt / 2.0,
        n_steps=steps_half,
        f=sys.vector_field_np,
        s_state=s_state,
        jac_fn=sys.jacobian_np,
    )

    # Align trajectories at identical physical timestamps (every 2nd step of dt/2)
    traj_half_aligned = traj_half[:, ::2, :]

    # 1. Short-time convergence error (t <= t_short)
    short_err = np.linalg.norm(
        traj_dt[:, : short_idx + 1, :] - traj_half_aligned[:, : short_idx + 1, :],
        axis=-1,
    )
    max_short_err = float(np.max(short_err))

    # 2. Energy-drift floor across full horizon
    flat_dt = traj_dt.reshape(-1, sys.dim)
    h_dt = sys.hamiltonian_np(flat_dt).reshape(n_trajs, steps_dt + 1)
    rel_drift_dt = np.abs(h_dt - e0[:, None]) / e_scale[:, None]
    max_drift_dt = float(np.max(rel_drift_dt))
    mean_drift_dt = float(np.mean(rel_drift_dt))

    flat_half = traj_half_aligned.reshape(-1, sys.dim)
    h_half = sys.hamiltonian_np(flat_half).reshape(n_trajs, steps_dt + 1)
    rel_drift_half = np.abs(h_half - e0[:, None]) / e_scale[:, None]
    max_drift_half = float(np.max(rel_drift_half))

    # 3. Containment check: every state must stay inside the central well
    with torch.no_grad():
        all_admissible = bool(sys.is_admissible(torch.from_numpy(flat_dt)).all().item())

    # 4. Solver health
    diverged_dt = int(np.sum(tel_dt.get("ever_diverged", tel_dt.get("diverged_mask", 0))))
    diverged_half = int(np.sum(tel_half.get("ever_diverged", tel_half.get("diverged_mask", 0))))

    print(f"Short-time max ||z_dt - z_dt/2|| (t <= {t_short}): {max_short_err:.3e}")
    print(f"GLRK4(dt)   max/mean rel energy drift (t <= {t_long}): {max_drift_dt:.3e} / {mean_drift_dt:.3e}")
    print(f"GLRK4(dt/2) max      rel energy drift (t <= {t_long}): {max_drift_half:.3e}")
    print(f"Central-well containment (all states admissible): {all_admissible}")
    print(f"Diverged trajectories (dt / dt/2): {diverged_dt} / {diverged_half}")

    passed = (
        diverged_dt == 0
        and diverged_half == 0
        and all_admissible
        and max_drift_dt < 1e-10
        and max_short_err < 1e-7
    )
    print(f"GATE 4 VERDICT: {'PASS' if passed else 'FAIL (refine dt or energy_max in YAML)'}")


if __name__ == "__main__":
    main()