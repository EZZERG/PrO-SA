"""Leave-One-Subject-Out (LOSO) evaluation and quadrature reference individualisation
for the Theophylline (`Theoph`) Bateman pharmacokinetic model (`theoph_followup.md` §4).

For each held-out subject s in {0, ..., 11} (12 folds):
  - Fits on the remaining 11 subjects (d = 110, lambda = sqrt(110)).
  - Scores held-out subject s's 10 observations (mean pointwise log predictive density `lppd`
    and empirical 90% predictive coverage `cov_90`) under:
      1. Quadrature references:
         - Prior Pi = N(mu_0, Sigma_0)
         - Tempered posterior q_temp,-s(theta) propto pi(theta) prod_{i in train} phi_i(theta)^{lambda / d}
         - Two-stage Gaussian N(hat_mu_TS,-s, hat_Sigma_TS,-s) fitted to the 11 training NLS fits
         - Exact PrO posterior Q*_-s solved on the 40^3 Gauss-Hermite grid
      2. Run outputs at seed = 10, T = 20,000 for N in {1, 2, 8, 32}:
         - EFP, EFP-MEADS, EFP-local, EFP-ULA: tilted posterior Q_{z_T} on the 40^3 grid
         - WGF, 2026-HMC-MEADS: pooled tail trajectory (iterations 10,001-20,000 thinned by 10, 1000*N points)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import json
import math
import time

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr

from pro_efp.data import DATA_DIR, get_theoph_dataset
from pro_efp.exp_theoph import (
    RESULTS_DIR,
    THEOPH_METHODS,
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.models import TheophModel
from pro_efp.reference import _solve_theoph_gl_fixed_point


LOSO_N_GRID = (1, 2, 8, 32)


def make_loso_fold_dataset(ds: Dict[str, Any], held_out_s: int) -> Dict[str, Any]:
    """Construct a 11-subject training dataset dictionary by holding out subject `held_out_s` in {0..11}."""
    S_full = int(ds["S"])
    M = int(ds["M"])
    assert 0 <= held_out_s < S_full

    train_subj_mask = np.arange(S_full) != held_out_s
    obs_subj_idx = np.asarray(ds["subject_idx"], dtype=np.int64)
    train_obs_mask = obs_subj_idx != held_out_s

    S_train = S_full - 1  # 11
    n_train = S_train * M  # 110
    d_blocks_train = S_train * 3  # 33

    subject_time_train = np.asarray(ds["subject_time"], dtype=np.float64)[train_subj_mask]
    subject_conc_train = np.asarray(ds["subject_conc"], dtype=np.float64)[train_subj_mask]
    subject_dose_train = np.asarray(ds["subject_dose"], dtype=np.float64)[train_subj_mask]
    subject_wt_train = np.asarray(ds["subject_wt"], dtype=np.float64)[train_subj_mask]

    # Rebuild Mode B block weights for 11 subjects (if needed)
    block_weights_train = np.zeros((d_blocks_train, n_train), dtype=np.float64)
    for s_i in range(S_train):
        row_offset = s_i * M
        t_s = subject_time_train[s_i]
        m0 = (t_s > 0.0) & (t_s <= 1.5)
        m1 = (t_s > 1.5) & (t_s <= 6.0)
        m2 = t_s > 6.0
        for p_idx, mask in enumerate((m0, m1, m2)):
            b = 3 * s_i + p_idx
            idx_global = row_offset + np.where(mask)[0]
            block_weights_train[b, idx_global] = 1.0 / float(idx_global.size)

    return {
        "experiment": f"theoph_loso_fold{held_out_s}",
        "S": np.int64(S_train),
        "M": np.int64(M),
        "n": np.int64(n_train),
        "d_pointwise": np.int64(n_train),
        "d_windowed": np.int64(d_blocks_train),
        "lam_pointwise": np.float64(math.sqrt(float(n_train))),
        "lam_windowed": np.float64(math.sqrt(float(d_blocks_train))),
        "sigma_obs": ds["sigma_obs"],
        "gamma_mm": ds["gamma_mm"],
        "mu_0": ds["mu_0"],
        "sigma_0": ds["sigma_0"],
        "mean_dose": np.float64(np.mean(subject_dose_train)),
        "subject_id": np.repeat(np.arange(1, S_train + 1, dtype=np.int64), M),
        "subject_idx": np.repeat(np.arange(S_train, dtype=np.int64), M),
        "wt": np.asarray(ds["wt"], dtype=np.float64)[train_obs_mask],
        "dose": np.asarray(ds["dose"], dtype=np.float64)[train_obs_mask],
        "time": np.asarray(ds["time"], dtype=np.float64)[train_obs_mask],
        "conc": np.asarray(ds["conc"], dtype=np.float64)[train_obs_mask],
        "subject_wt": subject_wt_train,
        "subject_dose": subject_dose_train,
        "subject_time": subject_time_train,
        "subject_conc": subject_conc_train,
        "block_weights": block_weights_train,
        "theta_nls_bateman": np.asarray(ds["theta_nls_bateman"], dtype=np.float64)[train_subj_mask],
        "theta_nls_mm_ode": np.asarray(ds["theta_nls_mm_ode"], dtype=np.float64)[train_subj_mask],
    }


def predict_bateman_grid_single_subject(
    theta_pts: np.ndarray, t_s: np.ndarray, dose_s: float
) -> np.ndarray:
    """Evaluate 1-compartment Bateman concentration C(t_{s,m}; theta_r, D_s)
    for theta_pts of shape (R, 3) and t_s of shape (M,). Returns shape (R, M).
    """
    t1 = theta_pts[:, 0:1]  # (R, 1)
    t2 = theta_pts[:, 1:2]  # (R, 1)
    t3 = theta_pts[:, 2:3]  # (R, 1)
    ka = np.exp(t1)
    ke = np.exp(t2)
    V = np.exp(t3)
    t = t_s[None, :]  # (1, M)

    delta = ka - ke
    is_close = np.abs(t1 - t2) < 1e-5
    safe_delta = np.where(is_close, 1.0, delta)
    c_std = (dose_s * ka / (V * safe_delta)) * (np.exp(-ke * t) - np.exp(-ka * t))
    kbar = 0.5 * (ka + ke)
    c_lim = (dose_s * ka * t / V) * np.exp(-kbar * t) * (1.0 - ((delta * delta) * (t * t)) / 24.0)
    return np.where(is_close, c_lim, c_std)


def score_held_out_from_grid_weights(
    q_weights: np.ndarray,
    log_q_weights: np.ndarray,
    log_phi_test_grid: np.ndarray,
    cdf_test_grid: np.ndarray,
) -> Dict[str, float]:
    """Score held-out subject s's 10 observations given normalized weights q_weights (M_quad,)
    on the 40^3 Gauss-Hermite grid.
    """
    # Pointwise log predictive density: log sum_m q_m phi_{s,j}(theta_m)
    log_pred = logsumexp(log_q_weights[:, None] + log_phi_test_grid, axis=0)  # (10,)
    lppd = float(np.mean(log_pred))

    # Pointwise predictive CDF at y_{s,j}: F_j(y_{s,j}) = sum_m q_m Phi((y_{s,j} - C_m)/sigma_obs)
    F_y = cdf_test_grid.T @ q_weights  # (10,)
    cov_90 = float(np.mean((F_y >= 0.05) & (F_y <= 0.95)))
    return {"lppd": lppd, "cov_90": cov_90}


def score_held_out_from_particles(
    theta_pts: np.ndarray,
    weights: np.ndarray | None,
    t_s: np.ndarray,
    y_s: np.ndarray,
    dose_s: float,
    sigma_obs: float,
) -> Dict[str, float]:
    """Score held-out subject s's 10 observations from a particle set theta_pts (R, 3)
    with optional normalized weights (R,).
    """
    R = theta_pts.shape[0]
    if weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
        log_w = np.full(R, -math.log(float(R)), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        log_w = np.log(np.maximum(w, 1e-300))

    c_pred = predict_bateman_grid_single_subject(theta_pts, t_s, dose_s)  # (R, 10)
    res = y_s[None, :] - c_pred  # (R, 10)
    sigma_sq = sigma_obs * sigma_obs
    log_norm_phi = -0.5 * math.log(2.0 * math.pi * sigma_sq)
    log_phi_mat = log_norm_phi - 0.5 * (res * res) / sigma_sq  # (R, 10)

    log_pred = logsumexp(log_w[:, None] + log_phi_mat, axis=0)  # (10,)
    lppd = float(np.mean(log_pred))

    cdf_mat = ndtr(res / sigma_obs)  # (R, 10)
    F_y = cdf_mat.T @ w  # (10,)
    cov_90 = float(np.mean((F_y >= 0.05) & (F_y <= 0.95)))
    return {"lppd": lppd, "cov_90": cov_90}


def build_two_stage_gaussian_quadrature(
    theta_nls_train: np.ndarray, n_gh: int = 25
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a multivariate Gaussian N(hat_mu_TS, hat_Sigma_TS) to the training NLS estimates
    (shape (S_train, 3)) and return 3D Gauss-Hermite quadrature nodes (n_gh^3, 3) and weights (n_gh^3,).
    """
    from numpy.polynomial.hermite import hermgauss

    mu_ts = np.mean(theta_nls_train, axis=0)  # (3,)
    cov_ts = np.cov(theta_nls_train, rowvar=False, ddof=1)  # (3, 3)
    cov_ts = 0.5 * (cov_ts + cov_ts.T) + 1e-10 * np.eye(3)
    L_ts = np.linalg.cholesky(cov_ts)

    x_gh, w_gh = hermgauss(n_gh)
    z_1d = np.sqrt(2.0) * x_gh
    w_1d = w_gh / np.sqrt(np.pi)
    w_1d = w_1d / np.sum(w_1d)

    g0, g1, g2 = np.meshgrid(z_1d, z_1d, z_1d, indexing="ij")
    z_grid = np.stack([g0.reshape(-1), g1.reshape(-1), g2.reshape(-1)], axis=-1)  # (n_gh^3, 3)
    theta_nodes = mu_ts[None, :] + z_grid @ L_ts.T

    w0, w1, w2 = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
    weights = (w0 * w1 * w2).reshape(-1)
    weights = weights / np.sum(weights)
    return theta_nodes, weights


def evaluate_loso_quadrature_references(
    ds: Dict[str, Any] | None = None,
    pre: Dict[str, Any] | None = None,
    ref_full: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate the 4 deterministic quadrature references across all 12 LOSO folds on Bateman
    using the converged Gauss-Legendre grid (theoph_followup_v3.md §5):
      - `Q* (quad)`: Exact PrO solution on the 11 training subjects (d=110, lambda=sqrt(110))
      - `Two-Stage Gaussian`: N(hat_mu_TS, hat_Sigma_TS) fitted to the 11 training NLS fits
      - `Tempered (quad)`: q_temp,-s(theta) propto pi(theta) prod_{i in train} phi_i(theta)^{lambda/d}
      - `Prior`: Pi = N(mu_0, Sigma_0)
    """
    if ds is None or pre is None or ref_full is None:
        _, ds, ref_full, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")

    S = int(ds["S"])
    M = int(ds["M"])
    n_train = (S - 1) * M  # 110
    lam_train = math.sqrt(float(n_train))
    sigma_obs = float(ds["sigma_obs"])

    log_w_grid = pre["log_w"]
    w_grid = pre["w"]
    log_phi_pt = pre["log_Phi_pt"]
    phi_pt = pre["Phi"]
    cdf_pt = pre["Psi_grid"]
    nls_all = np.asarray(ds["theta_nls_bateman"], dtype=np.float64)  # (12, 3)
    log_z_star_full = np.asarray(ref_full["log_z_star"], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for s in range(S):
        cols_s = np.arange(s * M, (s + 1) * M, dtype=np.int64)
        cols_train = np.delete(np.arange(S * M, dtype=np.int64), cols_s)

        lp_train = log_phi_pt[:, cols_train]
        phi_train = phi_pt[:, cols_train]
        lp_test = log_phi_pt[:, cols_s]
        cdf_test = cdf_pt[:, cols_s]

        t_s = np.asarray(ds["subject_time"][s], dtype=np.float64)
        y_s = np.asarray(ds["subject_conc"][s], dtype=np.float64)
        dose_s = float(ds["subject_dose"][s])

        # 1. Prior Pi
        sc_prior = score_held_out_from_grid_weights(w_grid, log_w_grid, lp_test, cdf_test)
        rows.append({"fold": s, "method": "Prior", "N": 0, "type": "quadrature", **sc_prior})

        # 2. Tempered Posterior (N=1 exact quadrature on GL grid)
        log_q_temp_unnorm = log_w_grid + (lam_train / float(n_train)) * np.sum(lp_train, axis=1)
        log_q_temp = log_q_temp_unnorm - float(logsumexp(log_q_temp_unnorm))
        q_temp = np.exp(log_q_temp)
        sc_temp = score_held_out_from_grid_weights(q_temp, log_q_temp, lp_test, cdf_test)
        rows.append({"fold": s, "method": "Tempered (quad)", "N": 1, "type": "quadrature", **sc_temp})

        # 3. Two-Stage Gaussian fitted to the 11 training NLS fits
        nls_train = np.delete(nls_all, s, axis=0)  # (11, 3)
        ts_nodes, ts_weights = build_two_stage_gaussian_quadrature(nls_train, n_gh=25)
        sc_ts = score_held_out_from_particles(ts_nodes, ts_weights, t_s, y_s, dose_s, sigma_obs)
        rows.append({"fold": s, "method": "Two-Stage Gaussian", "N": 0, "type": "quadrature", **sc_ts})

        # 4. Exact PrO Posterior Q*_-s on the 11 training subjects (solved on GL grid)
        pre_fold = {
            "w": w_grid,
            "log_w": log_w_grid,
            "log_prior": np.zeros_like(log_w_grid),
            "log_Phi": lp_train,
            "Phi": phi_train,
        }
        u_init_fold = log_z_star_full[cols_train]
        sol = _solve_theoph_gl_fixed_point(pre_fold, lam=lam_train, u_init=u_init_fold, tol=1e-13)
        q_star = sol["wq_star"]
        log_q_star = np.log(np.maximum(q_star, 1e-300))
        sc_star = score_held_out_from_grid_weights(q_star, log_q_star, lp_test, cdf_test)
        rows.append({"fold": s, "method": "Q* (quad)", "N": 0, "type": "quadrature", **sc_star})

    return pd.DataFrame(rows)


def run_loso_all_methods(
    n_grid: Sequence[int] = LOSO_N_GRID,
    methods: Sequence[str] = THEOPH_METHODS,
    run_seed: int = 10,
    T: int = 20000,
    ula_h_efp: float = 2.0 ** (-7),
    ula_h_wgf: float = 2.0 ** (-7),
    reuse_existing_hmc: bool = True,
) -> pd.DataFrame:
    """Run all 12 LOSO folds on Bateman for every method and N in {1, 2, 8, 32} at seed 10
    using the Gauss-Legendre reference for EFP tilts and h = 2^-7 for WGF (theoph_followup_v3.md §4, §5),
    and save to `results/theoph_loso_results.csv`.
    """
    _, ds, ref_full, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")

    existing_hmc_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    loso_csv_path = RESULTS_DIR / "theoph_loso_results.csv"
    if reuse_existing_hmc and loso_csv_path.exists():
        df_old = pd.read_csv(loso_csv_path)
        for _, r in df_old[df_old["method"] == "2026-HMC-MEADS"].iterrows():
            existing_hmc_map[(int(r["fold"]), int(r["N"]))] = {
                "fold": int(r["fold"]),
                "method": "2026-HMC-MEADS",
                "N": int(r["N"]),
                "type": "cloud",
                "lppd": float(r["lppd"]),
                "cov_90": float(r["cov_90"]),
            }

    S = int(ds["S"])
    M = int(ds["M"])
    n_train = (S - 1) * M  # 110
    lam_train = math.sqrt(float(n_train))
    sigma_obs = float(ds["sigma_obs"])

    log_w_grid = pre["log_w"]
    log_phi_pt = pre["log_Phi_pt"]
    phi_pt = pre["Phi"]
    cdf_pt = pre["Psi_grid"]

    df_quad = evaluate_loso_quadrature_references(ds=ds, pre=pre, ref_full=ref_full)
    all_rows: List[Dict[str, Any]] = df_quad.to_dict("records")

    for s in range(S):
        t0_fold = time.perf_counter()
        ds_fold = make_loso_fold_dataset(ds, held_out_s=s)
        model_fold = TheophModel(ds_fold, tier="bateman", mode="pointwise")

        cols_s = np.arange(s * M, (s + 1) * M, dtype=np.int64)
        cols_train = np.delete(np.arange(S * M, dtype=np.int64), cols_s)
        phi_train_grid = phi_pt[:, cols_train]
        lp_test_grid = log_phi_pt[:, cols_s]
        cdf_test_grid = cdf_pt[:, cols_s]

        t_s = np.asarray(ds["subject_time"][s], dtype=np.float64)
        y_s = np.asarray(ds["subject_conc"][s], dtype=np.float64)
        dose_s = float(ds["subject_dose"][s])

        for N in n_grid:
            cell_seed = 7000 + N
            th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(
                cell_seed, [run_seed], N, model_fold
            )

            for method in methods:
                if method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA", "WGF"):
                    if method in ("EFP", "EFP-local"):
                        kernel_type = "ghmc_mix"
                        gain_type = "efp"
                        p_J_val = 0.0 if method == "EFP-local" else 0.2
                        h_val = ula_h_wgf
                    elif method == "EFP-MEADS":
                        kernel_type = "ghmc_meads_mix"
                        gain_type = "efp"
                        p_J_val = 0.2
                        h_val = ula_h_wgf
                    elif method == "EFP-ULA":
                        kernel_type = "ula"
                        gain_type = "efp"
                        p_J_val = 0.0
                        h_val = ula_h_efp
                    else:  # WGF (h = 2^-7 across all N in {1, 2, 8, 32})
                        kernel_type = "ula"
                        gain_type = "wgf"
                        p_J_val = 0.0
                        h_val = ula_h_wgf

                    batched_fn = get_batched_recursion_runner_theoph(
                        model_fold, N, T, kernel_type=kernel_type, gain_type=gain_type
                    )
                    out = batched_fn(
                        th_b,
                        lp_b,
                        lz_b,
                        kl_b,
                        jnp.int64(init_ev),
                        jnp.float64(2.0),
                        jnp.float64(20.0),
                        jnp.float64(1.0),
                        jnp.float64(p_J_val),
                        jnp.float64(h_val),
                        jnp.float64(0.1),
                    )
                    if method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA"):
                        log_z_T = np.asarray(out["log_z_final"][0], dtype=np.float64)  # (110,)
                        eta_T = (lam_train / float(n_train)) * np.exp(-log_z_T)
                        log_q_unnorm = log_w_grid + (phi_train_grid @ eta_T)
                        log_q_z = log_q_unnorm - float(logsumexp(log_q_unnorm))
                        q_z = np.exp(log_q_z)
                        sc = score_held_out_from_grid_weights(q_z, log_q_z, lp_test_grid, cdf_test_grid)
                        all_rows.append({"fold": s, "method": method, "N": N, "type": "tilt", **sc})
                    else:
                        th_tail = np.asarray(out["theta_hist"][0, 10000:20000:10, :, :], dtype=np.float64)
                        pts = th_tail.reshape(-1, 3)  # (1000*N, 3)
                        sc = score_held_out_from_particles(pts, None, t_s, y_s, dose_s, sigma_obs)
                        all_rows.append({"fold": s, "method": method, "N": N, "type": "cloud", **sc})
                elif method == "2026-HMC-MEADS":
                    if (s, int(N)) in existing_hmc_map:
                        all_rows.append(dict(existing_hmc_map[(s, int(N))]))
                    else:
                        batched_mc = get_batched_mc2026_runner_theoph(model_fold, N, T)
                        out = batched_mc(th_b, kl_b)
                        th_tail = np.asarray(out["theta_hist"][0, 10000:20000:10, :, :], dtype=np.float64)
                        pts = th_tail.reshape(-1, 3)  # (1000*N, 3)
                        sc = score_held_out_from_particles(pts, None, t_s, y_s, dose_s, sigma_obs)
                        all_rows.append({"fold": s, "method": method, "N": N, "type": "cloud", **sc})

        print(f"  [LOSO] Fold {s + 1:2d}/12 complete in {time.perf_counter() - t0_fold:.1f}s")

    df_out = pd.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(RESULTS_DIR / "theoph_loso_results.csv", index=False)
    return df_out


def summarize_loso(df_loso: pd.DataFrame) -> List[Dict[str, Any]]:
    """Aggregate 12-fold LOSO results into mean and SE across the 12 folds per (method, N),
    plus paired differences `lppd_method - lppd_Q*(GL)` and number of folds where method > Q* (theoph_followup_v3.md §5).
    """
    qstar_sub = df_loso[df_loso["method"] == "Q* (quad)"].sort_values("fold")
    qstar_lppd_by_fold = {int(r["fold"]): float(r["lppd"]) for _, r in qstar_sub.iterrows()}

    rows: List[Dict[str, Any]] = []
    for (method, N), grp in df_loso.groupby(["method", "N"], sort=False):
        grp_s = grp.sort_values("fold")
        n_f = len(grp_s)
        diffs = [
            float(r["lppd"]) - qstar_lppd_by_fold[int(r["fold"])]
            for _, r in grp_s.iterrows()
            if int(r["fold"]) in qstar_lppd_by_fold
        ]
        diffs_arr = np.asarray(diffs, dtype=np.float64)
        diff_mean = float(np.mean(diffs_arr)) if len(diffs_arr) > 0 else float("nan")
        diff_se = (
            float(np.std(diffs_arr, ddof=1) / math.sqrt(len(diffs_arr)))
            if len(diffs_arr) > 1
            else 0.0
        )
        n_better = int(np.sum(diffs_arr > 1e-12))
        rows.append(
            {
                "method": str(method),
                "N": int(N),
                "n_folds": int(n_f),
                "lppd_mean": float(grp_s["lppd"].mean()),
                "lppd_se": float(grp_s["lppd"].std(ddof=1) / math.sqrt(max(n_f, 1))),
                "cov_90_mean": float(grp_s["cov_90"].mean()),
                "cov_90_se": float(grp_s["cov_90"].std(ddof=1) / math.sqrt(max(n_f, 1))),
                "diff_vs_Qstar_mean": diff_mean,
                "diff_vs_Qstar_se": diff_se,
                "folds_better_than_Qstar": n_better,
            }
        )
    return rows


if __name__ == "__main__":
    df_loso = run_loso_all_methods()
    summary = (
        df_loso.groupby(["method", "N"])[["lppd", "cov_90"]]
        .agg(["mean", lambda x: np.std(x, ddof=1) / math.sqrt(len(x))])
    )
    print(summary)
