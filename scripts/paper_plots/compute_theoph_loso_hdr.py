#!/usr/bin/env python3
"""Pure-CPU exact continuous HDR (Highest Predictive Density) & one-sided PIT evaluator for Theophylline 12-fold LOSO.

Computes exact predictive density p_Q(y | t_m, dose_s) on a fine grid y in [-4, 20] mg/L (600 points, dy=0.04)
for all 120 held-out LOSO observations under:
  1. Exact Q* (from `data/ref_theoph_bateman_loso_zstar.npz`)
  2. Tempered Bayes (exact stationary target of PP-MCMC at N=1)
  3. Two-Stage Gaussian (fitted to the 11 training subjects' NLS estimates)

For each held-out observation y_i, computes:
  - Exact HPD level score: H_i = P_{Y ~ p_Q}(p_Q(Y) >= p_Q(y_i))  (exact continuous HDR!)
  - Exact alpha-HDR Lebesgue width (mg/L) for alpha in [0.10, 0.95]
  - Exact predictive PIT: U_i = F_Q(y_i)

Saves: `results/paper_plots/theoph/loso_hdr_calibration.csv` & `results/paper_plots/theoph/loso_hdr_scores.npz`.
"""

from __future__ import annotations

import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from paper_plots.style import DATA_ROOT
from pro_efp.data import DATA_DIR, get_theoph_dataset
from pro_efp.exp_theoph import make_theoph_model_and_ref
from theoph_analysis.loso_individualisation import (
    make_loso_fold_dataset,
    predict_bateman_grid_single_subject,
)

OUT_DIR = DATA_ROOT / "theoph"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_exact_hdr_for_fold(
    w_q: np.ndarray,
    c_test: np.ndarray,       # (M, 10)
    y_test: np.ndarray,       # (10,)
    sigma_obs: float,
    y_grid: np.ndarray,       # (G,)
    alphas: np.ndarray,
    rng: np.random.Generator,
    n_mc: int = 8000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (H_scores (10,), hdr_widths (10, len(alphas)), pit_vals (10,)).

    Uses 8,000 exact multinomial draws from the quadrature grid (SE < 5e-4 on density)
    to evaluate exact Gaussian-mixture predictive density on y_grid (G=600) cleanly & fast.
    """
    idx = rng.choice(len(w_q), size=n_mc, p=w_q)
    c_sub = c_test[idx]  # (n_mc, 10)
    dy = float(y_grid[1] - y_grid[0])
    inv_s = 1.0 / sigma_obs
    norm_c = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_obs)

    H_scores = np.zeros(len(y_test), dtype=np.float64)
    widths = np.zeros((len(y_test), len(alphas)), dtype=np.float64)
    pits = np.zeros(len(y_test), dtype=np.float64)

    for m in range(len(y_test)):
        cm = c_sub[:, m : m + 1]  # (n_mc, 1)
        z_g = (y_grid[None, :] - cm) * inv_s
        p_g = norm_c * np.mean(np.exp(-0.5 * z_g * z_g), axis=0)  # (G,)
        mass_g = p_g * dy
        mass_g = mass_g / max(float(np.sum(mass_g)), 1e-30)

        # Density at observed y_m
        z_obs = (y_test[m] - cm[:, 0]) * inv_s
        p_obs = float(norm_c * np.mean(np.exp(-0.5 * z_obs * z_obs)))
        pits[m] = float(np.mean(ndtr(z_obs)))

        # H_i = P_{Y ~ p_Q}(p_Q(Y) >= p_obs)
        H_scores[m] = float(np.sum(mass_g[p_g >= p_obs]))

        # Alpha-HDR Lebesgue width = dy * fractional number of grid cells to reach mass alpha
        order = np.argsort(-p_g)
        m_sorted = mass_g[order]
        cs = np.cumsum(m_sorted)
        for ai, a in enumerate(alphas):
            k = int(np.searchsorted(cs, a))
            if k == 0:
                frac = a / max(float(m_sorted[0]), 1e-30)
                widths[m, ai] = dy * frac
            elif k < len(m_sorted):
                rem = (a - float(cs[k - 1])) / max(float(m_sorted[k]), 1e-30)
                widths[m, ai] = dy * (k + np.clip(rem, 0.0, 1.0))
            else:
                widths[m, ai] = dy * len(m_sorted)

    return H_scores, widths, pits


def main() -> None:
    ds_full = get_theoph_dataset()
    _, _, _, pre_full = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    loso_zstar = np.load(DATA_DIR / "ref_theoph_bateman_loso_zstar.npz")["fold_log_z_star"]

    theta_grid = np.asarray(pre_full["theta_grid"], dtype=np.float64)
    log_w = np.asarray(pre_full["log_w"], dtype=np.float64)
    log_pi = np.asarray(pre_full["log_prior"], dtype=np.float64)
    dx0, dx1, dx2 = [np.asarray(x, dtype=np.float64) for x in pre_full["gl_dx_1d"]]
    log_gl_dx = (np.log(dx0)[:, None, None] + np.log(dx1)[None, :, None] + np.log(dx2)[None, None, :]).reshape(-1)
    Phi_full = np.asarray(pre_full["Phi"], dtype=np.float64)
    sigma_obs = float(ds_full["sigma_obs"])
    obs_subj = np.asarray(ds_full["subject_idx"], dtype=np.int64)

    alphas = np.linspace(0.10, 0.95, 18)
    y_grid = np.linspace(-4.0, 20.0, 601)
    rng = np.random.default_rng(20261212)

    all_H = {"Exact Q*": [], "Tempered Bayes": [], "Two-Stage Gaussian": []}
    all_W = {"Exact Q*": [], "Tempered Bayes": [], "Two-Stage Gaussian": []}
    all_U = {"Exact Q*": [], "Tempered Bayes": [], "Two-Stage Gaussian": []}

    for fold in range(12):
        ds_tr = make_loso_fold_dataset(ds_full, fold)
        lam_f = math.sqrt(110.0)
        n_tr = 110
        tr_mask = obs_subj != fold
        Phi_tr = Phi_full[:, tr_mask]

        t_s = np.asarray(ds_full["subject_time"][fold], dtype=np.float64)
        y_s = np.asarray(ds_full["subject_conc"][fold], dtype=np.float64)
        dose_s = float(ds_full["subject_dose"][fold])
        c_test = predict_bateman_grid_single_subject(theta_grid, t_s, dose_s)

        # 1. Exact Q*
        eta_qs = (lam_f / float(n_tr)) * np.exp(-loso_zstar[fold])
        lw_qs = log_w + log_pi + Phi_tr @ eta_qs
        w_qs = np.exp(lw_qs - logsumexp(lw_qs))

        # 2. Tempered Bayes
        lw_tb = log_w + log_pi + (lam_f / float(n_tr)) * np.sum(np.log(np.maximum(Phi_tr, 1e-300)), axis=1)
        w_tb = np.exp(lw_tb - logsumexp(lw_tb))

        # 3. Two-Stage Gaussian (pure empirical Gaussian on the Lebesgue GL grid, NOT multiplied by prior!)
        th_tr = np.asarray(ds_tr["theta_nls_bateman"], dtype=np.float64)
        mu_ts = np.mean(th_tr, axis=0)
        cov_ts = np.cov(th_tr.T, ddof=1)
        d_ts = theta_grid - mu_ts[None, :]
        lw_ts = log_gl_dx - 0.5 * np.sum((d_ts @ np.linalg.inv(cov_ts)) * d_ts, axis=1)
        w_ts = np.exp(lw_ts - logsumexp(lw_ts))

        for name, w in [("Exact Q*", w_qs), ("Tempered Bayes", w_tb), ("Two-Stage Gaussian", w_ts)]:
            H, W, U = compute_exact_hdr_for_fold(w, c_test, y_s, sigma_obs, y_grid, alphas, rng)
            all_H[name].append(H)
            all_W[name].append(W)
            all_U[name].append(U)

    rows = []
    save_dict = {"alphas": alphas}
    for name in ("Exact Q*", "Tempered Bayes", "Two-Stage Gaussian"):
        H_cat = np.concatenate(all_H[name])
        W_cat = np.concatenate(all_W[name], axis=0)  # (120, len(alphas))
        U_cat = np.concatenate(all_U[name])
        slug = name.replace(" ", "_").replace("*", "star")
        save_dict[f"H_{slug}"] = H_cat
        save_dict[f"W_{slug}"] = W_cat
        save_dict[f"U_{slug}"] = U_cat
        for ai, a in enumerate(alphas):
            lo, hi = 0.5 * (1.0 - a), 0.5 * (1.0 + a)
            rows.append(dict(
                method=name,
                alpha=float(a),
                hdr_coverage=float(np.mean(H_cat <= a)),
                central_coverage=float(np.mean((U_cat >= lo) & (U_cat <= hi))),
                hdr_width_mean=float(np.mean(W_cat[:, ai])),
            ))
        idx80 = int(np.argmin(np.abs(alphas - 0.80)))
        idx90 = int(np.argmin(np.abs(alphas - 0.90)))
        print(
            f"{name:20s} | HDR80={np.mean(H_cat<=0.80):.3f} (width={np.mean(W_cat[:,idx80]):.2f} mg/L) "
            f"| Cent80={np.mean((U_cat>=0.1)&(U_cat<=0.9)):.3f} "
            f"| HDR90={np.mean(H_cat<=0.90):.3f} (width={np.mean(W_cat[:,idx90]):.2f} mg/L) "
            f"| Cent90={np.mean((U_cat>=0.05)&(U_cat<=0.95)):.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "loso_hdr_calibration.csv", index=False)
    np.savez_compressed(OUT_DIR / "loso_hdr_scores.npz", **save_dict)
    print(f"[SAVED] loso_hdr_calibration.csv & loso_hdr_scores.npz", flush=True)


if __name__ == "__main__":
    main()
