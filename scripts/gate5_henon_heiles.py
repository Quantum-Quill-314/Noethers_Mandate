"""Gate 5 Pre-Generation Bridge: LHS pool, FTLE stratification & T_lambda lock.

Builds the seeded Latin Hypercube candidate pool for 4D Hénon-Heiles, evolves
each orbit alongside a perturbed twin via GLRK4 to compute Finite-Time Lyapunov
Exponents (FTLEs), verifies Low/Mid/High tertile separation, and computes the
Characteristic Lyapunov Time (T_lambda) to lock T_eval and eval_steps.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import qmc

from noethers_mandate.integrators.glrk4 import GLRK4Config, glrk4_step
from noethers_mandate.systems.henon_heiles import HenonHeiles


def _build_lhs_pool(
    sys: HenonHeiles,
    pool_size: int,
    e_min: float,
    e_max: float,
    seed: int,
) -> np.ndarray:
    """Build an admissible Latin Hypercube candidate pool in [e_min, e_max]."""
    inv_lam = 1.0 / sys.lam
    p_max = float(np.sqrt(2.0 * e_max))

    l_bounds = np.array([-inv_lam, -0.5 * inv_lam, -p_max, -p_max], dtype=np.float64)
    u_bounds = np.array([inv_lam, inv_lam, p_max, p_max], dtype=np.float64)

    sampler = qmc.LatinHypercube(d=sys.dim, seed=seed)
    accepted: list[np.ndarray] = []
    total_drawn = 0

    while sum(chunk.shape[0] for chunk in accepted) < pool_size:
        raw = sampler.random(n=8192)
        z_cand = qmc.scale(raw, l_bounds, u_bounds).astype(np.float64)
        total_drawn += z_cand.shape[0]

        z_t = torch.from_numpy(z_cand)
        with torch.no_grad():
            admissible = sys.is_admissible(z_t).numpy()
            energies = sys.hamiltonian(z_t).numpy()

        mask = admissible & (energies >= e_min) & (energies <= e_max)
        if np.any(mask):
            accepted.append(z_cand[mask])

    pool = np.concatenate(accepted, axis=0)[:pool_size]
    accept_rate = 100.0 * pool.shape[0] / total_drawn
    print(f"LHS Pool: {pool.shape[0]} admissible ICs drawn ({accept_rate:.1f}% acceptance).")
    return pool


def _compute_ftles(
    sys: HenonHeiles,
    z0: np.ndarray,
    dt: float,
    ftle_horizon: float,
    ftle_eps: float,
    glrk_cfg: GLRK4Config,
    seed: int,
    chunk_size: int = 500,
) -> tuple[np.ndarray, int]:
    """Compute twin-trajectory FTLEs in memory-flat chunks using glrk4_step."""
    n_total, dim = z0.shape
    n_steps = int(round(ftle_horizon / dt))
    t_actual = n_steps * dt
    s_state = np.ones(dim, dtype=np.float64)

    # Seeded unit random perturbation directions on S^(D-1)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal(size=(n_total, dim)).astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    z0_twin = z0 + ftle_eps * dirs

    ftles = np.empty(n_total, dtype=np.float64)
    total_diverged = 0
    t_start = time.perf_counter()

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        b = end - start

        # Concatenate base and twin trajectories for a single vectorized batch
        z_curr = np.concatenate((z0[start:end], z0_twin[start:end]), axis=0)
        ever_div = np.zeros(2 * b, dtype=np.bool_)

        for _ in range(n_steps):
            z_curr, tele = glrk4_step(
                z_t=z_curr,
                dt=dt,
                f=sys.vector_field_np,
                s_state=s_state,
                config=glrk_cfg,
                jac_fn=sys.jacobian_np,
            )
            ever_div |= tele["diverged_mask"]

        pair_div = ever_div[:b] | ever_div[b:]
        total_diverged += int(np.sum(pair_div))

        with torch.no_grad():
            diff = sys.state_diff(
                torch.from_numpy(z_curr[b:]),
                torch.from_numpy(z_curr[:b]),
            ).numpy()

        final_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-300)
        chunk_ftle = np.log(final_dist / ftle_eps) / t_actual
        chunk_ftle[pair_div] = np.nan
        ftles[start:end] = chunk_ftle

        elapsed = time.perf_counter() - t_start
        print(f"  Chunk {end:4d}/{n_total} done ({elapsed:.1f}s elapsed)")

    return ftles, total_diverged


def main() -> None:
    cfg_path = Path("configs/henon_heiles.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sys = HenonHeiles.from_config(cfg)
    dt = float(cfg["integrator"]["dt"])
    glrk_cfg = GLRK4Config(
        tol=float(cfg["integrator"]["tol"]),
        max_fp_iters=int(cfg["integrator"]["max_fp_iters"]),
        max_newton_iters=int(cfg["integrator"]["max_newton_iters"]),
    )

    samp = cfg["sampling"]
    data_seed = int(samp["data_seed"])
    e_min = float(samp["energy_min"])
    e_max = float(samp["energy_max"])
    pool_size = int(samp["candidate_pool_size"])
    ftle_horizon = float(samp["ftle_horizon"])
    ftle_eps = float(samp["ftle_eps"])

    print(f"=== Gate 5 FTLE & T_lambda Calibration: {sys.name} ===")
    print(f"dt={dt}, pool={pool_size}, ftle_horizon={ftle_horizon}, eps={ftle_eps:.1e}")

    pool = _build_lhs_pool(sys, pool_size=pool_size, e_min=e_min, e_max=e_max, seed=data_seed)
    ftles, n_div = _compute_ftles(
        sys=sys,
        z0=pool,
        dt=dt,
        ftle_horizon=ftle_horizon,
        ftle_eps=ftle_eps,
        glrk_cfg=glrk_cfg,
        seed=data_seed + 1,
    )

    valid_ftles = ftles[np.isfinite(ftles)]
    q33, q50, q67 = np.quantile(valid_ftles, [1.0 / 3.0, 0.5, 2.0 / 3.0])

    # Characteristic Lyapunov Time from Middle + High FTLE strata (positive only)
    chaotic_strata = valid_ftles[valid_ftles >= q33]
    pos_chaotic = chaotic_strata[chaotic_strata > 0.0]
    median_lambda_chaotic = float(np.median(pos_chaotic))
    t_lambda = 1.0 / median_lambda_chaotic

    print("\n--- Gate 5 Summary ---")
    print(f"Diverged pairs:       {n_div} / {pool_size}")
    print(f"FTLE min / max:       {np.min(valid_ftles):.5f} / {np.max(valid_ftles):.5f}")
    print(f"FTLE tertiles (q33):  {q33:.5f}  (Low / Mid cutoff)")
    print(f"FTLE median   (q50):  {q50:.5f}")
    print(f"FTLE tertiles (q67):  {q67:.5f}  (Mid / High cutoff)")
    print(f"Median chaotic FTLE:  {median_lambda_chaotic:.5f}  (Mid + High strata)")
    print(f"Char. Lyapunov T_lam: {t_lambda:.4f} physical time units")

    print("\n--- Candidate Evaluation Horizons (5 to 10 T_lambda) ---")
    for mult in (5, 7, 10):
        t_eval = mult * t_lambda
        eval_steps = int(np.floor(t_eval / dt))
        print(f"  {mult:2d} * T_lambda -> T_eval = {t_eval:7.2f} -> eval_steps = {eval_steps}")


if __name__ == "__main__":
    main()