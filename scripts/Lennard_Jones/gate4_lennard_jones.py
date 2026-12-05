"""Gate 4 Pre-Generation Bridge: GLRK4 reference convergence check for 60D Lennard-Jones.

Tests worst-case high-temperature initial conditions (T = temp_max) after a short
NVE equilibration burn-in at ``dt`` versus ``dt / 2`` to verify:
1. Zero solver stalls or diverged trajectories (with Newton fallback telemetry).
2. Clean short-time minimum-image trajectory convergence (before collision chaos).
3. Machine-grade float64 energy conservation floor (< 1e-10) with ~16x 4th-order scaling.
4. Machine-precision Total Linear Momentum conservation (||P(t) - P(0)||_2 < 1e-12).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from noethers_mandate.integrators.glrk4 import GLRK4Config, GLRK4Integrator
from noethers_mandate.systems.lennard_jones import LennardJones


def _min_image_np(delta: np.ndarray, l_box: float) -> np.ndarray:
    """Periodic minimum-image wrapping into [-L_box/2, L_box/2] in float64."""
    return delta - l_box * np.round(delta / l_box)


def sample_admissible_ics(
    sys: LennardJones,
    n_trajs: int,
    temperature: float,
    seed: int,
    max_attempts_per_atom: int = 10_000,
) -> np.ndarray:
    """Generate admissible 60D initial conditions via seeded dart-throwing + Maxwell-Boltzmann.

    Positions are placed inside ``[0, L_box)^3`` enforcing minimum-image pair
    separation ``r_ij >= r_sep``. Momenta are drawn from ``N(0, sqrt(m * T))``,
    shifted to exact zero total linear momentum (``P_0 = 0``), and rescaled to
    the exact target kinetic temperature ``K = 0.5 * 3 * (N - 1) * T``.
    """
    if n_trajs < 1:
        raise ValueError(f"n_trajs must be >= 1, got {n_trajs}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    rng = np.random.default_rng(seed)
    n = sys.n_particles
    l_box = sys.l_box
    r_sep2 = sys.r_sep**2
    target_ke = 1.5 * float(n - 1) * float(temperature)

    z0 = np.empty((n_trajs, sys.dim), dtype=np.float64)

    for b in range(n_trajs):
        pos = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            placed = False
            for _ in range(max_attempts_per_atom):
                cand = rng.uniform(0.0, l_box, size=3)
                if i == 0:
                    pos[i] = cand
                    placed = True
                    break
                diffs = _min_image_np(pos[:i] - cand[None, :], l_box)
                if np.all(np.sum(diffs * diffs, axis=1) >= r_sep2):
                    pos[i] = cand
                    placed = True
                    break
            if not placed:
                raise RuntimeError(
                    f"Failed to place atom {i}/{n} with r_sep={sys.r_sep} in L_box={l_box}."
                )

        # Maxwell-Boltzmann momenta with exact zero center-of-mass velocity
        mom = rng.normal(0.0, np.sqrt(sys.mass * temperature), size=(n, 3))
        mom -= mom.mean(axis=0, keepdims=True)
        ke = 0.5 * float(np.sum(mom * mom)) / sys.mass
        mom *= np.sqrt(target_ke / max(ke, 1e-30))

        z0[b, : sys.dof] = pos.reshape(-1)
        z0[b, sys.dof :] = mom.reshape(-1)

    return z0


def equilibrate_ics(
    sys: LennardJones,
    z0_raw: np.ndarray,
    dt: float,
    equil_time: float,
    glrk_cfg: GLRK4Config,
) -> np.ndarray:
    """Run a short NVE GLRK4 burn-in so atoms migrate into natural collision geometries."""
    if equil_time <= 0.0:
        return z0_raw.copy()

    n_steps = int(round(equil_time / dt))
    integrator = GLRK4Integrator(config=glrk_cfg)
    s_state = np.ones(sys.dim, dtype=np.float64)
    traj, tel = integrator.rollout(
        z0=z0_raw,
        dt=dt,
        n_steps=n_steps,
        f=sys.vector_field_np,
        s_state=s_state,
        jac_fn=sys.jacobian_np,
    )
    n_div = int(np.sum(tel["diverged_mask"]))
    if n_div > 0:
        raise RuntimeError(f"Equilibration burn-in diverged on {n_div}/{z0_raw.shape[0]} orbits.")
    return np.ascontiguousarray(traj[:, -1, :], dtype=np.float64)


def run_gate4(
    cfg_path: Path,
    l_box_override: float | None = None,
    dt_override: float | None = None,
    n_trajs: int = 32,
    t_short: float = 2.0,
    t_long: float = 10.0,
) -> dict[str, float | int | bool]:
    """Execute the Gate 4 dt vs. dt/2 convergence and invariant-floor audit."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if l_box_override is not None:
        cfg["physics"]["l_box"] = float(l_box_override)
    if dt_override is not None:
        cfg["integrator"]["dt"] = float(dt_override)

    sys = LennardJones.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    t_max = float(cfg["sampling"]["temp_max"])
    equil_time = float(cfg["sampling"]["equil_time"])
    seed = int(cfg["sampling"]["data_seed"])

    steps_dt = int(round(t_long / dt))
    steps_half = 2 * steps_dt
    short_idx = int(round(t_short / dt))

    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )
    integrator = GLRK4Integrator(config=glrk_cfg)
    s_state = np.ones(sys.dim, dtype=np.float64)

    print(f"=== Gate 4 GLRK4 Check: {sys.name} ===")
    print(
        f"L_box={sys.l_box} (rho={sys.params['density']:.4f}), "
        f"r_on={sys.r_on}, r_c={sys.r_c}, dt={dt}, dt/2={dt / 2.0}"
    )
    print(f"N={n_trajs} worst-case orbits at T={t_max}, equil_time={equil_time}, t_long={t_long}")

    t0 = time.perf_counter()
    z0_raw = sample_admissible_ics(sys, n_trajs=n_trajs, temperature=t_max, seed=seed)
    z0 = equilibrate_ics(sys, z0_raw, dt=dt, equil_time=equil_time, glrk_cfg=glrk_cfg)
    print(f"Equilibration complete ({time.perf_counter() - t0:.1f}s). Running dt vs dt/2...")

    e0 = sys.hamiltonian_np(z0)
    e_scale = np.maximum(np.abs(e0), 1e-8)
    with torch.no_grad():
        p0 = sys.secondary_invariants(torch.from_numpy(z0))["linear_momentum"].numpy()

    t1 = time.perf_counter()
    traj_dt, tel_dt = integrator.rollout(
        z0=z0,
        dt=dt,
        n_steps=steps_dt,
        f=sys.vector_field_np,
        s_state=s_state,
        jac_fn=sys.jacobian_np,
    )
    dt_wall = time.perf_counter() - t1

    t2 = time.perf_counter()
    traj_half, tel_half = integrator.rollout(
        z0=z0,
        dt=dt / 2.0,
        n_steps=steps_half,
        f=sys.vector_field_np,
        s_state=s_state,
        jac_fn=sys.jacobian_np,
    )
    half_wall = time.perf_counter() - t2

    traj_half_aligned = traj_half[:, ::2, :]

    # 1. Short-time minimum-image convergence error (t <= t_short)
    with torch.no_grad():
        diff_short = sys.state_diff(
            torch.from_numpy(np.ascontiguousarray(traj_dt[:, : short_idx + 1, :].reshape(-1, sys.dim))),
            torch.from_numpy(
                np.ascontiguousarray(traj_half_aligned[:, : short_idx + 1, :].reshape(-1, sys.dim))
            ),
        ).numpy()
    max_short_err = float(np.max(np.linalg.norm(diff_short, axis=-1)))

    # 2. Energy-drift floor across full horizon
    flat_dt = np.ascontiguousarray(traj_dt.reshape(-1, sys.dim))
    h_dt = sys.hamiltonian_np(flat_dt).reshape(n_trajs, steps_dt + 1)
    rel_drift_dt = np.abs(h_dt - e0[:, None]) / e_scale[:, None]
    max_drift_dt = float(np.max(rel_drift_dt))
    mean_drift_dt = float(np.mean(rel_drift_dt))

    flat_half = np.ascontiguousarray(traj_half_aligned.reshape(-1, sys.dim))
    h_half = sys.hamiltonian_np(flat_half).reshape(n_trajs, steps_dt + 1)
    rel_drift_half = np.abs(h_half - e0[:, None]) / e_scale[:, None]
    max_drift_half = float(np.max(rel_drift_half))
    scaling_ratio = max_drift_dt / max(max_drift_half, 1e-30)

    # 3. Total Linear Momentum conservation floor
    with torch.no_grad():
        p_dt = (
            sys.secondary_invariants(torch.from_numpy(flat_dt))["linear_momentum"]
            .numpy()
            .reshape(n_trajs, steps_dt + 1, 3)
        )
    max_mom_drift_dt = float(np.max(np.linalg.norm(p_dt - p0[:, None, :], axis=-1)))

    # 4. Solver health
    diverged_dt = int(np.sum(tel_dt["diverged_mask"]))
    diverged_half = int(np.sum(tel_half["diverged_mask"]))
    newton_dt = int(np.sum(tel_dt["newton_fallbacks"]))
    newton_half = int(np.sum(tel_half["newton_fallbacks"]))

    print(f"Short-time max ||z_dt - z_dt/2||_MIC (t <= {t_short}): {max_short_err:.3e}")
    print(f"GLRK4(dt)   max/mean rel energy drift (t <= {t_long}): {max_drift_dt:.3e} / {mean_drift_dt:.3e}")
    print(
        f"GLRK4(dt/2) max      rel energy drift (t <= {t_long}): {max_drift_half:.3e} "
        f"(scaling ratio: {scaling_ratio:.1f}x)"
    )
    print(f"GLRK4(dt)   max linear momentum drift ||dP||_2:       {max_mom_drift_dt:.3e}")
    print(f"Diverged trajectories (dt / dt/2):                    {diverged_dt} / {diverged_half}")
    print(f"Newton fallbacks      (dt / dt/2):                    {newton_dt} / {newton_half}")
    print(f"Wall time             (dt / dt/2):                    {dt_wall:.1f}s / {half_wall:.1f}s")

    passed = (
        diverged_dt == 0
        and diverged_half == 0
        and max_drift_dt < 1e-10
        and max_mom_drift_dt < 1e-12
        and max_short_err < 1e-7
    )
    print(f"GATE 4 VERDICT: {'PASS' if passed else 'FAIL (tighten dt or thermal bounds in YAML)'}")

    return {
        "passed": passed,
        "max_short_err": max_short_err,
        "max_drift_dt": max_drift_dt,
        "mean_drift_dt": mean_drift_dt,
        "max_drift_half": max_drift_half,
        "max_mom_drift_dt": max_mom_drift_dt,
        "diverged_dt": diverged_dt,
        "diverged_half": diverged_half,
        "newton_dt": newton_dt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 GLRK4 Check — 60D Lennard-Jones")
    parser.add_argument("--config", type=Path, default=Path("configs/lennard_jones.yaml"))
    parser.add_argument("--l-box", type=float, default=None, help="Optional L_box override (e.g. 5.5).")
    parser.add_argument("--dt", type=float, default=None, help="Optional dt override.")
    parser.add_argument("--n-trajs", type=int, default=32)
    parser.add_argument("--t-short", type=float, default=2.0)
    parser.add_argument("--t-long", type=float, default=10.0)
    args = parser.parse_args()

    run_gate4(
        cfg_path=args.config,
        l_box_override=args.l_box,
        dt_override=args.dt,
        n_trajs=args.n_trajs,
        t_short=args.t_short,
        t_long=args.t_long,
    )


if __name__ == "__main__":
    main()