"""Driver script for Theophylline MMD (RFF for EFP, Exact pairwise for WGF & 2026-HMC-MEADS)
and CRPS (Split-GL 100-pt grid for EFP, Exact energy-distance for WGF & 2026-HMC-MEADS)
PrO experiments on Tier 1 (`bateman`) and Tier 2 (`mm_ode`) at lambda = sqrt(n) = sqrt(120).

Stages:
  1. Build / verify 3D Gauss-Legendre (240x80x80) references (Q*_exact, Q*_surr, q_temp)
  2. Tune ULA step size h on seeds {0, 1, 2} over T = 20,000 via exact-score WGF
  3. Run experiment grid across N in {1, 4, 8, 32}, 6 methods, 10 eval seeds {10..19}, T = 20,000
  4. Write summary report (`results/exp_theoph_scores_summary.md`), CSV
     (`results/exp_theoph_scores_results.csv`), and figures under `figures/theoph/`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from pro_efp.data import DATA_DIR, get_theoph_dataset
from pro_efp.exp_theoph import (
    EVAL_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    THEOPH_METHODS,
    TUNING_SEEDS,
)
from pro_efp.models import TheophModel
from pro_efp.reference import build_or_load_theoph_reference
from pro_efp.theoph_scores import (
    DEFAULT_SCORE_CHECKPOINTS,
    make_score_efp_batched_runner,
    make_score_mc2026_batched_runner,
    make_score_wgf_batched_runner,
    make_theoph_score,
    prepare_score_seed_batch_inputs,
)
from pro_efp.theoph_scores_ref import (
    build_or_load_theoph_score_reference,
    evaluate_score_clouds_batched,
    evaluate_score_tilts_batched,
)


SCORE_N_GRID = (1, 4, 8, 32)
SCORE_ULA_H_GRID = tuple(2.0 ** (-k) for k in range(1, 13))
THRESH_A = math.log(3.0)

# Score hyperparameters (uniform lambda = sqrt(120) across all three scores)
MMD_ELL = 1.4
MMD_KAPPA = 1.0
MMD_N_RFF = 64
MMD_RFF_SEED = 20261130

CRPS_N_LO = 50
CRPS_N_HI = 50
CRPS_A_LO = -4.0
CRPS_B_HI = 30.0


def _build_score_bundle(
    score_name: str,
    tier: str,
    ds: Dict[str, Any],
    pre_cache: Dict[str, Dict[str, Any]],
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    model = TheophModel(ds, tier=tier, mode="pointwise")
    score = make_theoph_score(
        model=model,
        score_name=score_name,
        ell=MMD_ELL,
        n_rff=MMD_N_RFF,
        kappa=MMD_KAPPA,
        rff_seed=MMD_RFF_SEED,
        crps_n_lo=CRPS_N_LO,
        crps_n_hi=CRPS_N_HI,
        crps_a_lo=CRPS_A_LO,
        crps_b_hi=CRPS_B_HI,
        lam=float(model.lam),  # strictly sqrt(120)
    )
    pre_in = pre_cache.get(tier)
    ref, pre = build_or_load_theoph_score_reference(
        score=score, grid="gl", grid_shape=(240, 80, 80), data_dir=DATA_DIR, pre=pre_in
    )
    pre_cache[tier] = pre
    return score, ref, pre


def _cell_seed(score_name: str, tier: str, N: int) -> int:
    score_id = 1 if score_name == "mmd" else 2
    tier_id = 0 if tier == "bateman" else 1
    return 10000 * score_id + 1000 * tier_id + int(N)


def tune_score_ula_step(
    score,
    ref: Dict[str, Any],
    N: int,
    T: int = 20000,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    h_grid: Sequence[float] = SCORE_ULA_H_GRID,
) -> Dict[str, Any]:
    """Tune ULA step size h on tuning seeds {0, 1, 2} over T=20,000 via exact-score WGF
    minimizing mean exact Bregman error V_exact against Q*_exact.
    """
    cseed = _cell_seed(score.score_name, score.model.tier, N)
    th_b, _, _, kl_b, init_ev = prepare_score_seed_batch_inputs(cseed, tuning_seeds, N, score)
    thin = 10 if T >= 2000 else 1
    wgf_fn = make_score_wgf_batched_runner(score, N=N, T=T, thin=thin)
    vmapped_h_fn = jax.jit(
        jax.vmap(lambda h_val: wgf_fn(th_b, kl_b, jnp.int64(init_ev), h_val), in_axes=0)
    )

    def eval_h_seq(h_seq: Sequence[float]) -> List[Dict[str, Any]]:
        h_arr = jnp.asarray(h_seq, dtype=jnp.float64)
        out = vmapped_h_fn(h_arr)
        jax.block_until_ready(out["theta_final"])
        div_all = np.asarray(out["diverged"])       # (H, S)
        fail_all = np.asarray(out["failed"])        # (H, S)
        th_all = np.asarray(out["theta_hist"])      # (H, S, T // thin, N, 3)
        n_steps_stored = T // thin
        half_idx = n_steps_stored // 2
        recs: List[Dict[str, Any]] = []
        for idx, h_val in enumerate(h_seq):
            div = div_all[idx]
            fail = fail_all[idx]
            any_fail = bool(np.any(div | fail))
            if not any_fail:
                th_tail = th_all[idx, :, half_idx:, :, :].reshape(len(tuning_seeds), -1, 3)
                ms = evaluate_score_clouds_batched(th_tail, score, ref, max_eval_pts=4096)
                mean_V = float(np.mean([m["V_exact"] for m in ms]))
            else:
                mean_V = float("inf")
            recs.append(
                {
                    "h": float(h_val),
                    "any_fail": any_fail,
                    "num_failed": int(np.sum(div | fail)),
                    "mean_V": mean_V,
                }
            )
        return recs

    records = eval_h_seq(h_grid)
    stable = [r for r in records if not r["any_fail"] and math.isfinite(r["mean_V"])]
    if stable:
        largest_stable_h = max(r["h"] for r in stable)
        selected_h = min(stable, key=lambda r: r["mean_V"])["h"]
    else:
        largest_stable_h = min(h_grid)
        selected_h = min(h_grid)

    edge_records = []
    if abs(selected_h - min(h_grid)) < 1e-18:
        edge_grid = [2.0 ** (-k) for k in range(13, 17)]
        edge_records = eval_h_seq(edge_grid)
        stable_edge = [r for r in edge_records if not r["any_fail"] and math.isfinite(r["mean_V"])]
        if stable_edge:
            selected_h = min(stable + stable_edge, key=lambda r: r["mean_V"])["h"]

    return {
        "selected_h": float(selected_h),
        "largest_stable_h": float(largest_stable_h),
        "records": records,
        "edge_records": edge_records,
    }


def run_score_cell(
    score,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
    method: str,
    N: int,
    run_seeds: Sequence[int] = EVAL_SEEDS,
    T: int = 20000,
    checkpoints: Sequence[int] = DEFAULT_SCORE_CHECKPOINTS,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    ula_h: float = 0.01,
    p_J: float = 0.2,
) -> List[Dict[str, Any]]:
    """Run one (score, tier, N, method) cell across `run_seeds` and evaluate at `checkpoints`."""
    score_name = score.score_name
    tier = score.model.tier
    ckpts = tuple(int(c) for c in checkpoints if int(c) <= int(T))
    if not ckpts or ckpts[-1] != int(T):
        ckpts = ckpts + (int(T),)
    S_seeds = len(run_seeds)
    cseed = _cell_seed(score_name, tier, N)
    th_b, c_b, z_b, kl_b, init_ev = prepare_score_seed_batch_inputs(cseed, run_seeds, N, score)

    t0_run = time.perf_counter()
    if method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA"):
        if method in ("EFP", "EFP-local"):
            kernel_type = "ghmc_mix"
            if method == "EFP-local":
                p_J = 0.0
            kernel_label = "ghmc_jump" if p_J > 0.0 else "ghmc"
        elif method == "EFP-MEADS":
            kernel_type = "ghmc_meads_mix"
            kernel_label = "ghmc_meads_jump" if p_J > 0.0 else "ghmc_meads"
        else:  # EFP-ULA
            kernel_type = "ula"
            p_J = 0.0
            kernel_label = "ula"

        batched_fn = make_score_efp_batched_runner(
            score=score, N=N, T=T, checkpoints=ckpts, kernel_type=kernel_type
        )
        out = batched_fn(
            th_b, c_b, z_b, kl_b,
            jnp.int64(init_ev),
            jnp.float64(gain_a),
            jnp.float64(gain_b),
            jnp.float64(p_J),
            jnp.float64(ula_h),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out["z_final"])
        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)

        z_ckpts = np.asarray(out["z_ckpts"])                # (S, C, *z_shape)
        th_ckpts = np.asarray(out["theta_ckpts"])           # (S, C, N, 3)
        evals_ckpts = np.asarray(out["evals_ckpts"])        # (S, C)
        jp_ckpts = np.asarray(out["jump_props_ckpts"])
        ja_ckpts = np.asarray(out["jump_accs_ckpts"])
        jc_ckpts = np.asarray(out["jump_crosses_ckpts"])
        ms_ckpts = np.asarray(out["max_streak_ckpts"])
        gt_ckpts = np.asarray(out["gt100_steps_ckpts"])
        failed_arr = np.asarray(out["failed"])
        diverged_arr = np.asarray(out["diverged"])
        first_fail_arr = np.asarray(out["time_to_first_failure"])
        adapted_steps = np.asarray(out["adapted_steps"])
        meads_eps = np.asarray(out["meads_eps"])
        meads_damping = np.asarray(out["meads_damping"])
        meads_rho = np.asarray(out["meads_rho"])
        meads_diag_P = np.asarray(out["meads_diag_P"])

        # Evaluate all S * len(ckpts) tilts in one batched GL quadrature pass
        flat_z = z_ckpts.reshape(S_seeds * len(ckpts), *score.z_shape)
        flat_metrics = evaluate_score_tilts_batched(flat_z, score, ref, pre)

        rows: List[Dict[str, Any]] = []
        for s_idx, run_seed in enumerate(run_seeds):
            for c_idx, ckpt in enumerate(ckpts):
                m = flat_metrics[s_idx * len(ckpts) + c_idx]
                ev_c = int(evals_ckpts[s_idx, c_idx])
                jp_c = int(jp_ckpts[s_idx, c_idx])
                ja_c = int(ja_ckpts[s_idx, c_idx])
                jc_c = int(jc_ckpts[s_idx, c_idx])
                bank_frac_A = float(np.mean(th_ckpts[s_idx, c_idx, :, 0] > THRESH_A))
                rows.append(
                    {
                        "score": score_name,
                        "tier": tier,
                        "method": method,
                        "target_mode": "rff" if score_name == "mmd" else "split_gl_grid",
                        "kernel": kernel_label,
                        "N": int(N),
                        "seed": int(run_seed),
                        "checkpoint": int(ckpt),
                        "V": m["V_exact"],
                        "V_exact": m["V_exact"],
                        "V_surr": m["V_surr"],
                        "G_bar": m["G_bar"],
                        "G": m["G"],
                        "S": m["S_exact"],
                        "S_exact": m["S_exact"],
                        "S_surr": m["S_surr"],
                        "kl_fwd": m["kl_fwd"],
                        "kl_rev": m["kl_rev"],
                        "J_gap": m["J_gap"],
                        "W1_ka": m["W1_ka"],
                        "W1_ke": m["W1_ke"],
                        "W1_V": m["W1_V"],
                        "W1_surr_ka": m["W1_surr_ka"],
                        "W1_surr_ke": m["W1_surr_ke"],
                        "W1_surr_V": m["W1_surr_V"],
                        "subpop_wt_err": m["subpop_wt_err"],
                        "subpop_wt_err_surr": m["subpop_wt_err_surr"],
                        "tilt_mass_A": m["tilt_mass_A"],
                        "bank_frac_A": bank_frac_A,
                        "cov_90": m["cov_90"],
                        "score_exact": m["score_exact"],
                        "score_surr": m["score_surr"],
                        "evals": ev_c,
                        "evals_per_iter_part": float(ev_c) / float(max(ckpt * N, 1)),
                        "wall_clock_s": float(wall_run * (float(ckpt) / float(T))),
                        "jump_props": jp_c,
                        "jump_accs": ja_c,
                        "jump_accept_rate": float(ja_c) / float(jp_c) if jp_c > 0 else float("nan"),
                        "jump_crosses": jc_c,
                        "hmc_accept_rate": float("nan"),
                        "max_rej_streak": int(ms_ckpts[s_idx, c_idx]),
                        "stall_frac_gt100": float(gt_ckpts[s_idx, c_idx]) / float(ckpt * N),
                        "failed": bool(failed_arr[s_idx]),
                        "diverged": bool(diverged_arr[s_idx]),
                        "time_to_first_failure": int(first_fail_arr[s_idx]),
                        "adapted_step_mean": float(np.mean(adapted_steps[s_idx])),
                        "meads_eps": float(meads_eps[s_idx]),
                        "meads_damping": float(meads_damping[s_idx]),
                        "meads_rho": float(meads_rho[s_idx]),
                        "meads_P_ka": float(meads_diag_P[s_idx, 0]),
                        "meads_P_ke": float(meads_diag_P[s_idx, 1]),
                        "meads_P_V": float(meads_diag_P[s_idx, 2]),
                    }
                )
        return rows

    # Cloud methods with EXACT pairwise MMD / EXACT pairwise CRPS (WGF and 2026-HMC-MEADS)
    if method == "WGF":
        kernel_label = "ula_exact"
        wgf_fn = make_score_wgf_batched_runner(score=score, N=N, T=T, thin=1)
        out = wgf_fn(th_b, kl_b, jnp.int64(init_ev), jnp.float64(ula_h))
        jax.block_until_ready(out["theta_final"])
        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)
        hmc_accs_hist = None
    elif method in ("2026-HMC-MEADS", "McLatchie2026-HMC-MEADS"):
        kernel_label = "hmc_meads_exact"
        mc_fn = make_score_mc2026_batched_runner(score=score, N=N, T=T)
        out = mc_fn(th_b, kl_b)
        jax.block_until_ready(out["theta_final"])
        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)
        hmc_accs_hist = np.asarray(out["hmc_accs_hist"])
    else:
        raise ValueError(f"Unknown method: {method}")

    th_hist = np.asarray(out["theta_hist"])          # (S, T, N, 3)
    evals_hist = np.asarray(out["evals_hist"])       # (S, T)
    ms_hist = np.asarray(out["max_streak_hist"])
    gt_hist = np.asarray(out["gt100_steps_hist"])
    failed_arr = np.asarray(out["failed"])
    diverged_arr = np.asarray(out["diverged"])
    first_fail_arr = np.asarray(out["time_to_first_failure"])
    adapted_steps = np.asarray(out["adapted_steps"])
    meads_eps = np.asarray(out["meads_eps"])
    meads_damping = np.asarray(out["meads_damping"])
    meads_rho = np.asarray(out["meads_rho"])
    meads_diag_P = np.asarray(out["meads_diag_P"])

    rows = []
    for ckpt in ckpts:
        half = ckpt // 2
        clouds = th_hist[:, half:ckpt, :, :].reshape(S_seeds, (ckpt - half) * N, 3)
        ms_list = evaluate_score_clouds_batched(clouds, score, ref, max_eval_pts=16384)
        for s_idx, run_seed in enumerate(run_seeds):
            m = ms_list[s_idx]
            ev_c = int(evals_hist[s_idx, ckpt - 1])
            hmc_acc_rate = (
                float(hmc_accs_hist[s_idx, ckpt - 1]) / float(ckpt)
                if hmc_accs_hist is not None
                else float("nan")
            )
            rows.append(
                {
                    "score": score_name,
                    "tier": tier,
                    "method": method,
                    "target_mode": "exact_pairwise",
                    "kernel": kernel_label,
                    "N": int(N),
                    "seed": int(run_seed),
                    "checkpoint": int(ckpt),
                    "V": m["V_exact"],
                    "V_exact": m["V_exact"],
                    "V_surr": float("nan"),
                    "G_bar": float("nan"),
                    "G": float("nan"),
                    "S": float("nan"),
                    "S_exact": float("nan"),
                    "S_surr": float("nan"),
                    "kl_fwd": float("nan"),
                    "kl_rev": float("nan"),
                    "J_gap": float("nan"),
                    "W1_ka": m["W1_ka"],
                    "W1_ke": m["W1_ke"],
                    "W1_V": m["W1_V"],
                    "W1_surr_ka": float("nan"),
                    "W1_surr_ke": float("nan"),
                    "W1_surr_V": float("nan"),
                    "subpop_wt_err": m["subpop_wt_err"],
                    "subpop_wt_err_surr": float("nan"),
                    "tilt_mass_A": float("nan"),
                    "bank_frac_A": m["bank_frac_A"],
                    "cov_90": m["cov_90"],
                    "score_exact": m["score_exact"],
                    "score_surr": float("nan"),
                    "evals": ev_c,
                    "evals_per_iter_part": float(ev_c) / float(max(ckpt * N, 1)),
                    "wall_clock_s": float(wall_run * (float(ckpt) / float(T))),
                    "jump_props": 0,
                    "jump_accs": 0,
                    "jump_accept_rate": float("nan"),
                    "jump_crosses": 0,
                    "hmc_accept_rate": hmc_acc_rate,
                    "max_rej_streak": int(ms_hist[s_idx, ckpt - 1]),
                    "stall_frac_gt100": float(gt_hist[s_idx, ckpt - 1]) / float(ckpt * N),
                    "failed": bool(failed_arr[s_idx]),
                    "diverged": bool(diverged_arr[s_idx]),
                    "time_to_first_failure": int(first_fail_arr[s_idx]),
                    "adapted_step_mean": float(np.mean(adapted_steps[s_idx])),
                    "meads_eps": float(meads_eps[s_idx]),
                    "meads_damping": float(meads_damping[s_idx]),
                    "meads_rho": float(meads_rho[s_idx]),
                    "meads_P_ka": float(meads_diag_P[s_idx, 0]),
                    "meads_P_ke": float(meads_diag_P[s_idx, 1]),
                    "meads_P_V": float(meads_diag_P[s_idx, 2]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Summary Report & Publication Figures
# ---------------------------------------------------------------------------

def _weighted_pred_bands_for_grid(
    ds: Dict[str, Any],
    tier: str,
    theta_grid: np.ndarray,
    wq: np.ndarray,
    t_grid: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute 5%, 50%, 95% total posterior predictive concentration bands at mean dose D_bar."""
    D_bar = float(np.mean(ds["subject_dose"]))
    sigma = float(ds["sigma_obs"])
    # Subsample 8000 draws from wq for fast, accurate predictive quantiles on t_grid
    rng = np.random.default_rng(12345)
    p = np.asarray(wq, dtype=np.float64)
    p = p / np.sum(p)
    idx = rng.choice(len(p), size=8000, replace=True, p=p)
    th_s = theta_grid[idx]  # (8000, 3)

    # Evaluate trajectory on t_grid for Bateman or MM-ODE
    ka = np.exp(th_s[:, 0:1])
    ke = np.exp(th_s[:, 1:2])
    V = np.exp(th_s[:, 2:3])
    t_row = t_grid[None, :]
    if tier == "bateman":
        delta = ka - ke
        is_close = np.abs(th_s[:, 0:1] - th_s[:, 1:2]) < 1e-5
        safe_d = np.where(is_close, 1.0, delta)
        c_std = (D_bar * ka / (V * safe_d)) * (np.exp(-ke * t_row) - np.exp(-ka * t_row))
        kbar = 0.5 * (ka + ke)
        c_lim = (D_bar * ka * t_row / V) * np.exp(-kbar * t_row) * (1.0 - ((delta ** 2) * (t_row ** 2)) / 24.0)
        C_traj = np.where(is_close, c_lim, c_std)
    else:
        gamma = float(ds["gamma_mm"])
        k_rk4 = 100
        dt = 25.0 / k_rk4
        t_rk = np.linspace(0.0, 25.0, k_rk4 + 1)
        c_rk = np.zeros((len(th_s), k_rk4 + 1), dtype=np.float64)
        c_curr = np.zeros((len(th_s),), dtype=np.float64)
        ka_1 = ka[:, 0]; ke_1 = ke[:, 0]; V_1 = V[:, 0]
        inflow = (D_bar * ka_1) / V_1

        def rhs(tv, cv):
            cp = np.maximum(cv, 0.0)
            return inflow * np.exp(-ka_1 * tv) - (ke_1 * cp) / (1.0 + gamma * cp)

        for k in range(k_rk4):
            tk = k * dt
            k1 = rhs(tk, c_curr)
            k2 = rhs(tk + 0.5 * dt, c_curr + 0.5 * dt * k1)
            k3 = rhs(tk + 0.5 * dt, c_curr + 0.5 * dt * k2)
            k4 = rhs(tk + dt, c_curr + dt * k3)
            c_curr = c_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            c_rk[:, k + 1] = c_curr
        C_traj = np.array([np.interp(t_grid, t_rk, c_rk[m]) for m in range(len(th_s))])

    Y_pred = C_traj + rng.normal(0.0, sigma, size=C_traj.shape)
    q05, q50, q95 = np.quantile(Y_pred, [0.05, 0.50, 0.95], axis=0)
    return {"q05": q05, "q50": q50, "q95": q95}


def generate_score_figures(
    df: pd.DataFrame,
    stage0: Dict[str, Any],
    refs: Dict[Tuple[str, str], Dict[str, Any]],
    pres: Dict[str, Dict[str, Any]],
    ds: Dict[str, Any],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    styles = {
        "EFP": dict(color="#1f77b4", marker="o", ls="-", lw=2.0),
        "EFP-MEADS": dict(color="#2ca02c", marker="s", ls="-", lw=1.8),
        "EFP-local": dict(color="#17becf", marker="^", ls="--", lw=1.6),
        "EFP-ULA": dict(color="#ff7f0e", marker="D", ls="-.", lw=1.6),
        "WGF": dict(color="#d62728", marker="v", ls=":", lw=1.8),
        "2026-HMC-MEADS": dict(color="#9467bd", marker="P", ls="-", lw=1.9),
    }

    # -----------------------------------------------------------------------
    # Figure 1: Cross-Score Stage 0 Comparison (Log vs MMD vs CRPS) on Bateman & MM-ODE
    # -----------------------------------------------------------------------
    tiers_present = [t for t in ("bateman", "mm_ode") if t in pres]
    if tiers_present:
        t_grid = np.linspace(0.0, 25.0, 126)
        D_bar = float(np.mean(ds["subject_dose"]))
        fig, axes = plt.subplots(len(tiers_present), 2, figsize=(13.0, 4.6 * len(tiers_present)), squeeze=False)
        score_colors = {"log": "#1f77b4", "mmd": "#d62728", "crps": "#2ca02c"}
        score_labels = {"log": "Log-score PrO $Q^*$", "mmd": "MMD PrO $Q^*_{\\mathrm{exact}}$", "crps": "CRPS PrO $Q^*_{\\mathrm{exact}}$"}

        for r_i, tier in enumerate(tiers_present):
            ax_band, ax_ka = axes[r_i]
            pre_t = pres[tier]
            theta_grid = pre_t["theta_grid"]
            nodes_ka = pre_t["nodes_1d"][0]
            dx_ka = pre_t["gl_dx_1d"][0]

            # Observed subject trajectories rescaled to mean dose
            for s_i in range(int(ds["S"])):
                scale = D_bar / float(ds["subject_dose"][s_i])
                ax_band.plot(
                    ds["subject_time"][s_i],
                    ds["subject_conc"][s_i] * scale,
                    color="0.72",
                    lw=0.9,
                    alpha=0.65,
                )

            # Log-score reference if available
            try:
                ref_log = build_or_load_theoph_reference(tier=tier, mode="pointwise", grid="gl", data_dir=DATA_DIR, pre=pre_t)
                b_log = _weighted_pred_bands_for_grid(ds, tier, theta_grid, ref_log["wq_star"], t_grid)
                ax_band.fill_between(t_grid, b_log["q05"], b_log["q95"], color=score_colors["log"], alpha=0.14)
                ax_band.plot(t_grid, b_log["q05"], color=score_colors["log"], lw=1.4, ls="-", label=score_labels["log"])
                ax_band.plot(t_grid, b_log["q95"], color=score_colors["log"], lw=1.4, ls="-")
                ax_ka.plot(nodes_ka, ref_log["p_ka_star"] / dx_ka, color=score_colors["log"], lw=2.0, label=score_labels["log"])
            except Exception:
                pass

            for sc in ("mmd", "crps"):
                if (sc, tier) not in refs:
                    continue
                ref_s = refs[(sc, tier)]
                b_s = _weighted_pred_bands_for_grid(ds, tier, theta_grid, ref_s["wq_exact_star"], t_grid)
                ax_band.fill_between(t_grid, b_s["q05"], b_s["q95"], color=score_colors[sc], alpha=0.12)
                ax_band.plot(t_grid, b_s["q05"], color=score_colors[sc], lw=1.6, ls="--" if sc == "mmd" else "-.", label=score_labels[sc])
                ax_band.plot(t_grid, b_s["q95"], color=score_colors[sc], lw=1.6, ls="--" if sc == "mmd" else "-.")
                ax_ka.plot(nodes_ka, ref_s["p_ka_exact"] / dx_ka, color=score_colors[sc], lw=2.0, ls="--" if sc == "mmd" else "-.", label=score_labels[sc])
                # Also show N=1 tempered for CRPS/MMD
                ax_ka.plot(nodes_ka, ref_s["p_ka_temp"] / dx_ka, color=score_colors[sc], lw=1.1, ls=":", alpha=0.75, label=f"{sc.upper()} $N=1$ Tempered")

            ax_band.set_title(f"{tier.upper()} — 90% Predictive Bands ($\\lambda=\\sqrt{{120}}$)", fontsize=10.5)
            ax_band.set_xlabel("Time (hr)")
            ax_band.set_ylabel("Serum Concentration (mg/L)")
            ax_band.set_xlim(0.0, 25.0)
            ax_band.grid(True, ls=":", alpha=0.4)
            ax_band.legend(fontsize=8.0, loc="upper right")

            ax_ka.axvline(THRESH_A, color="0.3", ls=":", lw=1.0, label="$k_a = 3.0$")
            ax_ka.set_title(f"{tier.upper()} — Marginal Posterior of $\\theta_1 = \\log k_a$", fontsize=10.5)
            ax_ka.set_xlabel("$\\theta_1 = \\log k_a$")
            ax_ka.set_ylabel("Density")
            ax_ka.set_xlim(-1.0, 2.5)
            ax_ka.grid(True, ls=":", alpha=0.4)
            ax_ka.legend(fontsize=7.6, loc="upper right")

        fig.suptitle("Theophylline Cross-Score PrO Posteriors: Log-Score vs. MMD vs. CRPS ($\\lambda = \\sqrt{120}$)", fontsize=12.0, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(FIGURES_DIR / "fig_theoph_scores_stage0.pdf", bbox_inches="tight")
        fig.savefig(FIGURES_DIR / "fig_theoph_scores_stage0.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Figures 2 & 3: Per-Score Metric-vs-N Summary (MMD and CRPS)
    # -----------------------------------------------------------------------
    if df.empty:
        return

    df_end = df[df["checkpoint"] == df["checkpoint"].max()].copy()
    for sc in ("mmd", "crps"):
        sub_sc = df_end[df_end["score"] == sc]
        if sub_sc.empty:
            continue
        tiers_sc = [t for t in ("bateman", "mm_ode") if not sub_sc[sub_sc["tier"] == t].empty]
        fig, axes = plt.subplots(len(tiers_sc), 4, figsize=(16.5, 4.1 * len(tiers_sc)), squeeze=False)
        metrics_spec = [
            ("V_exact", "$V_{\\mathrm{exact}}$ to $Q^*_{\\mathrm{exact}}$", True),
            ("W1_ka", "$W_1(\\theta_1)$ to $Q^*_{\\mathrm{exact}}$", True),
            ("subpop_wt_err", "$|w(A) - w^*(A)|$ ($k_a > 3$)", True),
            ("cov_90", "90% Predictive Coverage", False),
        ]

        for r_i, tier in enumerate(tiers_sc):
            sub_t = sub_sc[sub_sc["tier"] == tier]
            s0 = stage0.get(f"{sc}_{tier}", {})
            Ns = sorted(sub_t["N"].unique())
            for c_i, (col, ylabel, log_y) in enumerate(metrics_spec):
                ax = axes[r_i, c_i]
                all_pos_means = []
                for method in THEOPH_METHODS:
                    sub_m = sub_t[(sub_t["method"] == method) & (~sub_t["failed"])]
                    if sub_m.empty:
                        continue
                    grp = sub_m.groupby("N")[col]
                    xs = sorted(grp.groups.keys())
                    means = [float(grp.get_group(x).mean()) for x in xs]
                    q25 = [float(grp.get_group(x).quantile(0.25)) for x in xs]
                    q75 = [float(grp.get_group(x).quantile(0.75)) for x in xs]
                    all_pos_means.extend([m for m in means if m > 0])
                    st = styles[method]
                    ax.plot(xs, means, label=method, **st, ms=5.0)
                    lo = [max(v, 1e-12) if log_y else v for v in q25]
                    ax.fill_between(xs, lo, q75, color=st["color"], alpha=0.14)

                # Surrogate approximation floor reference line (draw line if within 2 decades, else annotate)
                min_y_data = min(all_pos_means) if all_pos_means else 1e-6
                floor_val = None
                if col == "V_exact" and "V_surr_to_exact" in s0:
                    floor_val = float(s0["V_surr_to_exact"])
                elif col == "W1_ka" and "W1_surr_vs_exact_ka" in s0:
                    floor_val = float(s0["W1_surr_vs_exact_ka"])
                elif col == "subpop_wt_err" and "subpop_err_surr_vs_exact" in s0:
                    floor_val = float(s0["subpop_err_surr_vs_exact"])
                if floor_val is not None and floor_val > 0.0:
                    if floor_val >= 0.05 * min_y_data:
                        ax.axhline(floor_val, color="0.35", ls="--", lw=1.1, label="$Q^*_{\\mathrm{surr}}$ floor")
                    else:
                        ax.text(
                            0.03, 0.04, f"$Q^*_{{\\mathrm{{surr}}}}$ floor: {floor_val:.1e}",
                            transform=ax.transAxes, fontsize=7.5, color="0.3",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.75", alpha=0.85),
                        )
                elif col == "cov_90" and "cov_90_exact" in s0:
                    ax.axhline(s0["cov_90_exact"], color="0.2", ls="--", lw=1.2, label="$Q^*_{\\mathrm{exact}}$")

                ax.set_xscale("log", base=2)
                ax.set_xticks(Ns)
                ax.set_xticklabels([str(x) for x in Ns])
                if log_y:
                    ax.set_yscale("log")
                ax.set_xlabel("Particle bank size $N$")
                ax.set_ylabel(ylabel)
                if r_i == 0:
                    ax.set_title(ylabel, fontsize=10.0)
                if c_i == 0:
                    ax.text(-0.28, 0.5, tier.upper(), transform=ax.transAxes, rotation=90, va="center", ha="center", fontweight="bold", fontsize=10.5)
                ax.grid(True, which="both", ls=":", alpha=0.4)
                if r_i == 0 and c_i == 0:
                    ax.legend(fontsize=7.3, loc="best")

        title_sc = (
            f"Theophylline MMD ($\\ell={MMD_ELL}$, $R={MMD_N_RFF}$ RFF for EFP; Exact Pairwise for WGF & 2026)"
            if sc == "mmd"
            else f"Theophylline CRPS (Split-GL $G={CRPS_N_LO + CRPS_N_HI}$ for EFP; Exact Pairwise for WGF & 2026)"
        )
        fig.suptitle(f"{title_sc} — Final Checkpoint $T={int(df_end['checkpoint'].max())}$", fontsize=11.5, y=0.995)
        fig.tight_layout(rect=[0.02, 0, 1, 0.96])
        fig.savefig(FIGURES_DIR / f"fig_theoph_{sc}_by_N.pdf", bbox_inches="tight")
        fig.savefig(FIGURES_DIR / f"fig_theoph_{sc}_by_N.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 4: Convergence Trajectories over t at N = 1 and N = 8
    # -----------------------------------------------------------------------
    combos = [(sc, t) for sc in ("mmd", "crps") for t in ("bateman", "mm_ode") if not df[(df["score"] == sc) & (df["tier"] == t)].empty]
    if combos:
        fig, axes = plt.subplots(len(combos), 3, figsize=(14.5, 3.6 * len(combos)), squeeze=False)
        for r_i, (sc, tier) in enumerate(combos):
            sub_ct = df[(df["score"] == sc) & (df["tier"] == tier) & (~df["failed"])]
            for c_i, (N_val, col, ttl) in enumerate([
                (1, "V_exact", "$N=1$: $V_{\\mathrm{exact}}$ vs. $t$"),
                (8, "V_exact", "$N=8$: $V_{\\mathrm{exact}}$ vs. $t$"),
                (8, "G_bar", "$N=8$: Duality Gap $\\bar{G}(z_t)$ vs. $t$"),
            ]):
                ax = axes[r_i, c_i]
                sub_n = sub_ct[sub_ct["N"] == N_val]
                for method in THEOPH_METHODS:
                    sm = sub_n[sub_n["method"] == method]
                    if sm.empty or sm[col].isna().all():
                        continue
                    grp = sm.groupby("checkpoint")[col]
                    xs = sorted(grp.groups.keys())
                    ys = [float(grp.get_group(x).mean()) for x in xs]
                    ax.plot(xs, ys, label=method, **styles[method], ms=4.5)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xticks([1250, 2500, 5000, 10000, 20000])
                ax.set_xticklabels(["1.25k", "2.5k", "5k", "10k", "20k"])
                ax.minorticks_off()
                ax.set_xlabel("Outer iteration $t$")
                ax.set_ylabel(col)
                if r_i == 0:
                    ax.set_title(ttl, fontsize=10.0)
                if c_i == 0:
                    ax.text(-0.25, 0.5, f"{sc.upper()}\n{tier}", transform=ax.transAxes, rotation=90, va="center", ha="center", fontweight="bold", fontsize=9.5)
                ax.grid(True, which="both", ls=":", alpha=0.4)
                if r_i == 0 and c_i == 0:
                    ax.legend(fontsize=7.3, loc="best")
        fig.suptitle("Theophylline MMD & CRPS Convergence Trajectories over Outer Iterations $t$", fontsize=11.8, y=0.995)
        fig.tight_layout(rect=[0.02, 0, 1, 0.96])
        fig.savefig(FIGURES_DIR / "fig_theoph_scores_trajectories.pdf", bbox_inches="tight")
        fig.savefig(FIGURES_DIR / "fig_theoph_scores_trajectories.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def write_score_summary(
    df: pd.DataFrame,
    stage0: Dict[str, Any],
    h_tuning: Dict[str, Any],
) -> None:
    lines: List[str] = []
    lines.append("# Theophylline PK & ODE: MMD & CRPS PrO Experiment Summary\n")
    lines.append("## 1. Mathematical & Algorithmic Setup\n")
    lines.append("- **Learning rate:** $\\lambda = \\sqrt{n} = \\sqrt{120} \\approx 10.95445$ (matching the log-score convention).")
    lines.append(
        f"- **MMD (Pointwise Conditional Kernel Score):** $L_{{\\mathrm{{MMD}}}}(Q) = \\frac{{1}}{{n}}\\sum_{{i=1}}^n \\mathrm{{MMD}}_k^2(P_{{Q,i}}, \\delta_{{y_i}})$ "
        f"with 1D Gaussian RBF kernel $\\ell = {MMD_ELL}\\,\\mathrm{{mg/L}}$ ($\\kappa = {MMD_KAPPA}$)."
    )
    lines.append(
        f"  - EFP methods (`EFP`, `EFP-MEADS`, `EFP-local`, `EFP-ULA`): per-observation RFF with $R = {MMD_N_RFF}$ frequencies "
        f"($2R = {2 * MMD_N_RFF}$ analytically Gaussian-convolved cos/sin features per datum, `rff_seed = {MMD_RFF_SEED}`)."
    )
    lines.append("  - Interacting-particle baselines (`WGF`, `2026-HMC-MEADS`): **exact closed-form pairwise MMD** via $\\tilde{k}_1, \\tilde{k}_2$ (no RFF).")
    lines.append(
        f"- **CRPS:** $L_{{\\mathrm{{CRPS}}}}(Q) = \\frac{{1}}{{n}}\\sum_{{i=1}}^n \\int (F_{{Q,i}}(u) - \\mathbf{{1}}\\{{\\,y_i \\le u\\}})^2 du$."
    )
    lines.append(
        f"  - EFP methods: Split Gauss–Legendre threshold grid ($G = {CRPS_N_LO + CRPS_N_HI}$ points/datum: "
        f"{CRPS_N_LO} on $[{CRPS_A_LO}, y_i]$ and {CRPS_N_HI} on $[y_i, {CRPS_B_HI}]$)."
    )
    lines.append("  - Interacting-particle baselines (`WGF`, `2026-HMC-MEADS`): **exact closed-form pairwise CRPS** via energy-distance $A(m, s)$ and $\\mathrm{erf}$ (no grid).")
    lines.append("- **3D Quadrature References:** Converged Gauss–Legendre `240x80x80` grid solving both $Q^*_{\\mathrm{exact}}$ and $Q^*_{\\mathrm{surr}}$ plus $N=1$ exact tempered $q_{\\mathrm{temp}}$.\n")

    lines.append("## 2. Stage 0: Exact vs. Surrogate Reference & $N=1$ Tempered Comparison\n")
    lines.append("| Score | Tier | $\\mathrm{KL}(Q^*_{\\mathrm{ex}}\\|\\Pi)$ | $w^*(A)$ | $\\mathrm{cov}_{90}^*$ | $\\mathrm{KL}(Q^*_{\\mathrm{surr}}\\|Q^*_{\\mathrm{ex}})$ | $V_{\\mathrm{ex}}(Q^*_{\\mathrm{surr}})$ | $W_1^{\\mathrm{surr}}(k_a)$ | $w_{\\mathrm{temp}}(A)$ | $\\mathrm{cov}_{90}^{\\mathrm{temp}}$ | $V_{\\mathrm{ex}}(q_{\\mathrm{temp}})$ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(stage0.keys()):
        v = stage0[key]
        lines.append(
            f"| `{v['score']}` | `{v['tier']}` | `{v['kl_exact_star_pi']:.4f}` | `{v['w_star_A_exact']:.4f}` | `{v['cov_90_exact']:.4f}` | "
            f"`{v['kl_surr_to_exact']:.2e}` | `{v['V_surr_to_exact']:.2e}` | `{v['W1_surr_vs_exact_ka']:.2e}` | "
            f"`{v['w_temp_A']:.4f}` | `{v['cov_90_temp']:.4f}` | `{v['V_temp_to_exact']:.2e}` |"
        )

    if not df.empty:
        max_ckpt = int(df["checkpoint"].max())
        df_end = df[df["checkpoint"] == max_ckpt]
        lines.append(f"\n## 3. Main Benchmark Results at Final Checkpoint $T = {max_ckpt}$ (10 Seeds: Mean $\\pm$ SD)\n")
        for sc in ("mmd", "crps"):
            for tier in ("bateman", "mm_ode"):
                sub_t = df_end[(df_end["score"] == sc) & (df_end["tier"] == tier)]
                if sub_t.empty:
                    continue
                lines.append(f"\n### {sc.upper()} — `{tier}`\n")
                lines.append("| $N$ | Method | Target | Fail | $V_{\\mathrm{exact}}$ | $V_{\\mathrm{surr}}$ | $\\bar{G}(z_T)$ | $S_{\\mathrm{exact}}$ | $W_1(\\theta_1)$ | $|w(A)-w^*(A)|$ | $\\mathrm{cov}_{90}$ | Evals/it·p | Acc | Time (s) |")
                lines.append("|---:|---|---|---:|---|---|---|---|---|---|---|---:|---:|---:|")
                for N in sorted(sub_t["N"].unique()):
                    sub_n = sub_t[sub_t["N"] == N]
                    for method in THEOPH_METHODS:
                        sub = sub_n[sub_n["method"] == method]
                        if sub.empty:
                            continue
                        n_tot = len(sub)
                        n_fail = int(sub["failed"].sum())
                        ok = sub[~sub["failed"]]
                        is_cloud = method in ("WGF", "2026-HMC-MEADS")
                        tmode = str(sub["target_mode"].iloc[0])
                        if not ok.empty:
                            def _fmt(col: str, sci: bool = True) -> str:
                                vals = ok[col].dropna()
                                if vals.empty:
                                    return "—"
                                m = float(vals.mean())
                                sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                                return f"`{m:.2e} ± {sd:.1e}`" if sci else f"`{m:.4f} ± {sd:.4f}`"

                            acc_cell = (
                                f"`{ok['hmc_accept_rate'].mean():.3f}`"
                                if method == "2026-HMC-MEADS"
                                else (
                                    f"`{ok['jump_accept_rate'].mean():.3f}`"
                                    if ok["jump_accept_rate"].notna().any()
                                    else "—"
                                )
                            )
                            lines.append(
                                f"| {N} | `{method}` | `{tmode}` | {n_fail}/{n_tot} | "
                                f"{_fmt('V_exact', True)} | "
                                f"{'—' if is_cloud else _fmt('V_surr', True)} | "
                                f"{'—' if is_cloud else _fmt('G_bar', True)} | "
                                f"{'—' if is_cloud else _fmt('S_exact', True)} | "
                                f"{_fmt('W1_ka', False)} | "
                                f"{_fmt('subpop_wt_err', False)} | "
                                f"{_fmt('cov_90', False)} | "
                                f"`{ok['evals_per_iter_part'].mean():.2f}` | "
                                f"{acc_cell} | "
                                f"`{ok['wall_clock_s'].mean():.2f}` |"
                            )
                        else:
                            lines.append(
                                f"| {N} | `{method}` | `{tmode}` | {n_fail}/{n_tot} | FAILED | — | — | — | — | — | — | — | — | — |"
                            )

    if h_tuning:
        lines.append("\n## 4. Tuned ULA Step Sizes $h$ (`results/exp_theoph_scores_tuning_h.json`)\n")
        lines.append("| Score | Tier | $N$ | Selected $h$ | $\\log_2 h$ | Largest Stable $h$ |")
        lines.append("|---|---|---:|---|---:|---|")
        for k in sorted(h_tuning.keys()):
            parts = k.split("_")
            sc = parts[0]
            N_str = parts[-1].replace("N", "")
            tier = "_".join(parts[1:-1])
            rh = h_tuning[k]
            sh = float(rh["selected_h"])
            lines.append(
                f"| `{sc}` | `{tier}` | {N_str} | `{sh:.6g}` | `{int(round(math.log2(sh)))}` | `{float(rh['largest_stable_h']):.6g}` |"
            )

    out_md = RESULTS_DIR / "exp_theoph_scores_summary.md"
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Theophylline MMD & CRPS PrO experiments.")
    parser.add_argument("--scores", nargs="+", default=["mmd", "crps"], choices=["mmd", "crps"])
    parser.add_argument("--tiers", nargs="+", default=["bateman", "mm_ode"], choices=["bateman", "mm_ode"])
    parser.add_argument("--N", nargs="+", type=int, default=list(SCORE_N_GRID))
    parser.add_argument("--T", type=int, default=20000)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--stage", default="all", choices=["all", "ref", "tune", "run", "report"])
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ds = get_theoph_dataset(data_dir=DATA_DIR)

    pre_cache: Dict[str, Dict[str, Any]] = {}
    scores_map: Dict[Tuple[str, str], Any] = {}
    refs_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

    stage0_path = RESULTS_DIR / "theoph_scores_stage0.json"
    stage0: Dict[str, Any] = json.loads(stage0_path.read_text()) if stage0_path.exists() else {}

    # -----------------------------------------------------------------------
    # 1. Build / Load 3D GL (240x80x80) References
    # -----------------------------------------------------------------------
    print("[1/4] Building/loading 3D GL (240x80x80) exact & surrogate references...", flush=True)
    for tier in args.tiers:
        for sc in args.scores:
            t_r = time.perf_counter()
            score_obj, ref, pre = _build_score_bundle(sc, tier, ds, pre_cache)
            scores_map[(sc, tier)] = score_obj
            refs_map[(sc, tier)] = ref
            key0 = f"{sc}_{tier}"
            stage0[key0] = {
                "score": sc,
                "tier": tier,
                "lam": float(ref["lam"]),
                "kl_exact_star_pi": float(ref["kl_exact_star_pi"]),
                "L_exact_star": float(ref["L_exact_star"]),
                "w_star_A_exact": float(ref["w_star_A_exact"]),
                "cov_90_exact": float(ref["cov_90_exact"]),
                "grad_inf_exact": float(ref["grad_inf_exact"]),
                "kl_surr_star_pi": float(ref["kl_surr_star_pi"]),
                "w_star_A_surr": float(ref["w_star_A_surr"]),
                "cov_90_surr": float(ref["cov_90_surr"]),
                "kl_surr_to_exact": float(ref["kl_surr_to_exact"]),
                "kl_exact_to_surr": float(ref["kl_exact_to_surr"]),
                "V_surr_to_exact": float(ref["V_surr_to_exact"]),
                "W1_surr_vs_exact_ka": float(ref["W1_surr_vs_exact_ka"]),
                "W1_surr_vs_exact_ke": float(ref["W1_surr_vs_exact_ke"]),
                "W1_surr_vs_exact_V": float(ref["W1_surr_vs_exact_V"]),
                "subpop_err_surr_vs_exact": float(ref["subpop_err_surr_vs_exact"]),
                "kl_temp_pi": float(ref["kl_temp_pi"]),
                "w_temp_A": float(ref["w_temp_A"]),
                "cov_90_temp": float(ref["cov_90_temp"]),
                "V_temp_to_exact": float(ref["V_temp_to_exact"]),
                "W1_temp_vs_exact_ka": float(ref["W1_temp_vs_exact_ka"]),
            }
            print(
                f"  {sc:4s} {tier:7s}: KL*={ref['kl_exact_star_pi']:.4f}, w*(A)={ref['w_star_A_exact']:.4f}, "
                f"cov90*={ref['cov_90_exact']:.4f} | surr: KL(s||e)={ref['kl_surr_to_exact']:.2e}, "
                f"V_ex={ref['V_surr_to_exact']:.2e}, W1_ka={ref['W1_surr_vs_exact_ka']:.2e} | "
                f"temp: w(A)={ref['w_temp_A']:.4f}, cov90={ref['cov_90_temp']:.4f} ({time.perf_counter() - t_r:.1f}s)",
                flush=True,
            )
    stage0_path.write_text(json.dumps(stage0, indent=2))

    if args.stage == "ref":
        return

    # -----------------------------------------------------------------------
    # 2. Tune ULA step size h on tuning seeds {0, 1, 2}
    # -----------------------------------------------------------------------
    h_tuning_path = RESULTS_DIR / "exp_theoph_scores_tuning_h.json"
    h_tuning: Dict[str, Any] = json.loads(h_tuning_path.read_text()) if h_tuning_path.exists() else {}

    if args.stage in ("all", "tune", "run"):
        print("[2/4] Tuning ULA step size h over T={} horizon...".format(args.T), flush=True)
        for tier in args.tiers:
            for sc in args.scores:
                score_obj = scores_map[(sc, tier)]
                ref = refs_map[(sc, tier)]
                for N in args.N:
                    kh = f"{sc}_{tier}_N{N}"
                    if kh not in h_tuning:
                        t_h0 = time.perf_counter()
                        res_h = tune_score_ula_step(score_obj, ref, N=N, T=args.T)
                        h_tuning[kh] = res_h
                        h_tuning_path.write_text(json.dumps(h_tuning, indent=2))
                        print(
                            f"  {kh:18s}: selected h = {res_h['selected_h']:.6g} "
                            f"(2^{int(round(math.log2(res_h['selected_h'])))}), "
                            f"largest_stable = {res_h['largest_stable_h']:.6g} ({time.perf_counter() - t_h0:.1f}s)",
                            flush=True,
                        )
                    else:
                        sh = float(h_tuning[kh]["selected_h"])
                        print(f"  {kh:18s}: cached h = {sh:.6g} (2^{int(round(math.log2(sh)))})", flush=True)

    if args.stage == "tune":
        return

    # -----------------------------------------------------------------------
    # 3. Run Main Grid across scores, tiers, N, and all 6 methods
    # -----------------------------------------------------------------------
    csv_path = RESULTS_DIR / "exp_theoph_scores_results.csv"
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        all_rows = df_existing.to_dict("records")
        done_cells = set(
            zip(df_existing["score"], df_existing["tier"], df_existing["method"], df_existing["N"])
        )
        print(f"  Loaded {len(all_rows)} existing rows ({len(done_cells)} completed cells).", flush=True)
    else:
        all_rows = []
        done_cells = set()

    if args.stage in ("all", "run"):
        print(f"[3/4] Running experiment grid (T={args.T}, {len(args.seeds)} eval seeds)...", flush=True)
        for tier in args.tiers:
            pre = pre_cache[tier]
            for sc in args.scores:
                score_obj = scores_map[(sc, tier)]
                ref = refs_map[(sc, tier)]
                for N in args.N:
                    h_val = float(h_tuning[f"{sc}_{tier}_N{N}"]["selected_h"])
                    for method in THEOPH_METHODS:
                        cell_key = (sc, tier, method, int(N))
                        if cell_key in done_cells:
                            print(f"  [skip cached] {sc:4s} {tier:7s} N={N:2d} {method:15s}", flush=True)
                            continue
                        t_c = time.perf_counter()
                        rows_cell = run_score_cell(
                            score=score_obj,
                            ref=ref,
                            pre=pre,
                            method=method,
                            N=N,
                            run_seeds=args.seeds,
                            T=args.T,
                            checkpoints=DEFAULT_SCORE_CHECKPOINTS,
                            ula_h=h_val,
                        )
                        all_rows.extend(rows_cell)
                        done_cells.add(cell_key)
                        pd.DataFrame(all_rows).to_csv(csv_path, index=False)

                        final_rows = [r for r in rows_cell if r["checkpoint"] == args.T]
                        ok_rows = [r for r in final_rows if not r["failed"]]
                        n_fail = len(final_rows) - len(ok_rows)
                        if ok_rows:
                            v_m = float(np.mean([r["V_exact"] for r in ok_rows]))
                            w1_m = float(np.mean([r["W1_ka"] for r in ok_rows]))
                            cov_m = float(np.mean([r["cov_90"] for r in ok_rows]))
                            gb_vals = [r["G_bar"] for r in ok_rows if math.isfinite(r["G_bar"])]
                            gb_str = f"G_bar={np.mean(gb_vals):.2e}" if gb_vals else "G_bar=—"
                            print(
                                f"  [done {time.perf_counter() - t_c:6.1f}s] {sc:4s} {tier:7s} N={N:2d} {method:15s} | "
                                f"fail={n_fail}/{len(final_rows)} V_ex={v_m:.2e} {gb_str} W1_ka={w1_m:.4f} cov90={cov_m:.4f}",
                                flush=True,
                            )
                        else:
                            print(
                                f"  [done {time.perf_counter() - t_c:6.1f}s] {sc:4s} {tier:7s} N={N:2d} {method:15s} | ALL FAILED",
                                flush=True,
                            )

    # -----------------------------------------------------------------------
    # 4. Write Summary Report & Figures
    # -----------------------------------------------------------------------
    print("[4/4] Writing summary report and generating figures...", flush=True)
    df_all = pd.DataFrame(all_rows)
    write_score_summary(df_all, stage0, h_tuning)
    generate_score_figures(df_all, stage0, refs_map, pre_cache, ds)
    print(f"Completed all requested stages in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
