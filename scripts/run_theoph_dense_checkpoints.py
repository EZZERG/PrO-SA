#!/usr/bin/env python3
"""Run 10-seed dense-checkpoint sweep (23 checkpoints from t=100 to t=20,000) for
Theophylline (log-score):

  Stage 1 — Full 12-subject dataset (Tier 1 Bateman & Tier 2 MM-ODE, 10 seeds 10..19):
    Saves V = D_L(z_t, z*) and in-sample NLL at 23 dense checkpoints to:
      results/theoph_full_dense_checkpoints.csv

  Stage 2 — 12-fold Bateman LOSO (10 seeds 10..19, single-compile DynamicBatemanFoldModel):
    Saves held-out NLL (= -lppd), paired delta_nll_vs_Qstar, held-out cov_90, and
    fold V_fold = D_L(z_t, z*_{-s}) at 23 dense checkpoints to:
      results/theoph_loso_dense_checkpoints.csv

Methods & N grid:
  - STRIDE-NRPT (EFP-NRPT-GHMC, R=4, no jump): N in {1, 2, 4, 8, 32}
  - PP-MCMC (2026-HMC-MEADS):                  N in {2, 4, 8, 32}
  - MFLD (WGF, h = 2^-7):                      N in {2, 4, 8, 32}
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from pro_efp.data import DATA_DIR
from pro_efp.exp_theoph import (
    EVAL_SEEDS,
    RESULTS_DIR,
    _VMAP_MC2026_CACHE_THEOPH,
    _VMAP_REC_CACHE_THEOPH,
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.methods import _SCAN_CACHE, make_mc2026_scan_fn, make_recursion_scan_fn
from pro_efp.metrics import bregman_div_from_log_np
from pro_efp.models import TheophModel
from pro_efp.reference import _solve_theoph_gl_fixed_point
from pro_efp.theoph_pt_efp import (
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)
from theoph_analysis.loso_individualisation import make_loso_fold_dataset

CHECKPOINTS = (
    100, 200, 300, 500, 750, 1000, 1250, 1500, 2000, 2500,
    3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    12000, 14000, 16000, 18000, 20000,
)
SEEDS = tuple(int(s) for s in EVAL_SEEDS)  # 10..19 (10 seeds)
T_TOTAL = 20_000
ULA_H = 2.0 ** (-7)

NRPT_NS = (1, 2, 4, 8, 32)
BASE_NS = (2, 4, 8, 32)


# ---------------------------------------------------------------------------
# PyTree-registered Bateman fold model so one XLA compile serves all 12 folds
# ---------------------------------------------------------------------------
class DynamicBatemanFoldModel(TheophModel):
    def __init__(self, ds: Dict[str, Any]):
        super().__init__(ds, tier="bateman", mode="pointwise")
        self._mu0_t = tuple(float(x) for x in np.asarray(ds["mu_0"]))
        self._sig0_t = tuple(float(x) for x in np.asarray(ds["sigma_0"]))


def _flatten_dyn(m: DynamicBatemanFoldModel):
    children = (m.time, m.dose, m.y, m.g_nls_means)
    aux = (
        m.S, m.M, m.n_obs, m.d, m.n, m.lam, m.sigma_obs, m.sigma_obs_sq, m.gamma_mm,
        m.k_rk4, m.t_max, m.dt_rk4, m._mu0_t, m._sig0_t,
        m._log_norm_prior, m._log_norm_phi, m.g_nls_std, m.g_nls_var,
        m._log_norm_g_nls, m._fast_absorber_thresh,
    )
    return children, aux


def _unflatten_dyn(aux, children):
    m = object.__new__(DynamicBatemanFoldModel)
    m.tier = "bateman"
    m.mode = "pointwise"
    (
        m.S, m.M, m.n_obs, m.d, m.n, m.lam, m.sigma_obs, m.sigma_obs_sq, m.gamma_mm,
        m.k_rk4, m.t_max, m.dt_rk4, m._mu0_t, m._sig0_t,
        m._log_norm_prior, m._log_norm_phi, m.g_nls_std, m.g_nls_var,
        m._log_norm_g_nls, m._fast_absorber_thresh,
    ) = aux
    m.mu_0 = jnp.asarray(m._mu0_t, dtype=jnp.float64)
    m.sigma_0 = jnp.asarray(m._sig0_t, dtype=jnp.float64)
    m.sigma_0_sq = m.sigma_0 ** 2
    m.P_diag = m.sigma_0_sq
    m.P_sqrt = m.sigma_0
    m.P_inv = 1.0 / m.sigma_0_sq
    m.P_inv_sqrt = 1.0 / m.sigma_0
    m.time, m.dose, m.y, m.g_nls_means = children
    return m


jax.tree_util.register_pytree_node(DynamicBatemanFoldModel, _flatten_dyn, _unflatten_dyn)


# ---------------------------------------------------------------------------
# GPU-accelerated exact GL tilt scorer and empirical cloud scorer for LOSO
# ---------------------------------------------------------------------------
@jax.jit
def _slab_pass1(phi_c, lw_c, eta):
    return jax.nn.logsumexp(lw_c[:, None] + (phi_c @ eta.T), axis=0)


@jax.jit
def _slab_pass2(phi_c, lw_c, lp_t_c, cdf_t_c, eta, A_eta):
    log_wq = lw_c[:, None] + (phi_c @ eta.T) - A_eta[None, :]
    lp_slab = jax.nn.logsumexp(log_wq[:, :, None] + lp_t_c[:, None, :], axis=0)
    F_slab = jnp.exp(log_wq).T @ cdf_t_c
    return lp_slab, F_slab


def score_tilts_batched_gpu(
    log_z_batch: np.ndarray,
    log_w_grid: np.ndarray,
    phi_train_grid: np.ndarray,
    lp_test_grid: np.ndarray,
    cdf_test_grid: np.ndarray,
    lam_train: float,
    chunk_b: int = 46,
) -> tuple[np.ndarray, np.ndarray]:
    B, n_train = log_z_batch.shape
    M_tot = log_w_grid.shape[0]
    lppd_out = np.empty(B, dtype=np.float64)
    cov_out = np.empty(B, dtype=np.float64)
    slab = 64_000

    for b0 in range(0, B, chunk_b):
        b1 = min(b0 + chunk_b, B)
        Bc = b1 - b0
        eta_b = jnp.asarray((lam_train / float(n_train)) * np.exp(-log_z_batch[b0:b1]), dtype=jnp.float64)

        A_acc = np.full(Bc, -np.inf, dtype=np.float64)
        for s0 in range(0, M_tot, slab):
            s1 = min(s0 + slab, M_tot)
            lse = _slab_pass1(
                jnp.asarray(phi_train_grid[s0:s1], dtype=jnp.float64),
                jnp.asarray(log_w_grid[s0:s1], dtype=jnp.float64),
                eta_b,
            )
            A_acc = np.logaddexp(A_acc, np.asarray(lse, dtype=np.float64))

        A_j = jnp.asarray(A_acc, dtype=jnp.float64)
        lp_acc = np.full((Bc, lp_test_grid.shape[1]), -np.inf, dtype=np.float64)
        F_acc = np.zeros((Bc, cdf_test_grid.shape[1]), dtype=np.float64)
        for s0 in range(0, M_tot, slab):
            s1 = min(s0 + slab, M_tot)
            lp_s, F_s = _slab_pass2(
                jnp.asarray(phi_train_grid[s0:s1], dtype=jnp.float64),
                jnp.asarray(log_w_grid[s0:s1], dtype=jnp.float64),
                jnp.asarray(lp_test_grid[s0:s1], dtype=jnp.float64),
                jnp.asarray(cdf_test_grid[s0:s1], dtype=jnp.float64),
                eta_b,
                A_j,
            )
            lp_acc = np.logaddexp(lp_acc, np.asarray(lp_s, dtype=np.float64))
            F_acc += np.asarray(F_s, dtype=np.float64)

        lppd_out[b0:b1] = np.mean(lp_acc, axis=1)
        cov_out[b0:b1] = np.mean((F_acc >= 0.05) & (F_acc <= 0.95), axis=1)
    return lppd_out, cov_out


@jax.jit
def _score_cloud_single_gpu(
    theta_pts: jnp.ndarray, t_s: jnp.ndarray, y_s: jnp.ndarray, dose_s: float, sigma_obs: float
) -> tuple[jnp.ndarray, jnp.ndarray]:
    t1 = theta_pts[:, 0:1]
    t2 = theta_pts[:, 1:2]
    t3 = theta_pts[:, 2:3]
    ka = jnp.exp(t1)
    ke = jnp.exp(t2)
    V = jnp.exp(t3)
    t = t_s[None, :]

    delta = ka - ke
    is_close = jnp.abs(t1 - t2) < 1e-5
    safe_delta = jnp.where(is_close, 1.0, delta)
    c_std = (dose_s * ka / (V * safe_delta)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))
    kbar = 0.5 * (ka + ke)
    c_lim = (dose_s * ka * t / V) * jnp.exp(-kbar * t) * (1.0 - ((delta * delta) * (t * t)) / 24.0)
    c_pred = jnp.where(is_close, c_lim, c_std)

    res = y_s[None, :] - c_pred
    sigma_sq = sigma_obs * sigma_obs
    log_norm = -0.5 * jnp.log(2.0 * jnp.pi * sigma_sq)
    log_phi = log_norm - 0.5 * (res * res) / sigma_sq
    R = theta_pts.shape[0]
    log_pred = jax.nn.logsumexp(log_phi, axis=0) - jnp.log(float(R))
    lppd = jnp.mean(log_pred)

    F_y = jnp.mean(jax.scipy.special.ndtr(res / sigma_obs), axis=0)
    cov_90 = jnp.mean((F_y >= 0.05) & (F_y <= 0.95))
    return lppd, cov_90


_score_clouds_vmap_gpu = jax.jit(jax.vmap(_score_cloud_single_gpu, in_axes=(0, None, None, None, None)))


# ---------------------------------------------------------------------------
# Stage 1: Full 12-subject dataset dense checkpoints (Bateman & MM-ODE)
# ---------------------------------------------------------------------------
def run_stage1_full_dataset() -> None:
    out_csv = RESULTS_DIR / "theoph_full_dense_checkpoints.csv"
    if out_csv.exists():
        df_prev = pd.read_csv(out_csv)
        all_rows: List[Dict[str, Any]] = df_prev.to_dict("records")
        done_cells = set(zip(df_prev["tier"], df_prev["method"], df_prev["N"]))
        print(f"[Stage 1] Loaded {len(all_rows)} cached rows ({len(done_cells)} cells).", flush=True)
    else:
        all_rows = []
        done_cells = set()

    for tier in ("bateman", "mm_ode"):
        model, _, ref, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)
        d_blend = build_theoph_diag_precond(model)["d_blend"]
        tier_id = 0 if tier == "bateman" else 1

        # STRIDE-NRPT (EFP-NRPT-GHMC)
        for N in NRPT_NS:
            if (tier, "EFP-NRPT-GHMC", N) in done_cells:
                continue
            t0 = time.perf_counter()
            cfg = TheophPTEFPConfig(
                n_cold=N, n_rungs=4, n_iters=T_TOTAL, n_inner=1,
                gain_c=2.0, gain_beta=1.0, gain_b=500.0,
            )
            single_fn = make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=CHECKPOINTS)
            batched_fn = jax.jit(jax.vmap(single_fn, in_axes=0))
            keys = make_theoph_seed_keys_pt(7000 + 1000 * tier_id + N, SEEDS)
            out = batched_fn(keys)
            lz_pr = np.asarray(out["log_z_pr_ckpts"], dtype=np.float64)
            lz_raw = np.asarray(out["log_z_raw_ckpts"], dtype=np.float64)
            failed_arr = np.asarray(out["failed"], dtype=bool)
            first_fail = np.asarray(out["time_to_first_failure"], dtype=np.int64)

            for c_idx, ckpt in enumerate(CHECKPOINTS):
                for s_idx, seed in enumerate(SEEDS):
                    fail_now = bool(failed_arr[s_idx] and first_fail[s_idx] <= ckpt)
                    V_pr = float("nan") if fail_now else bregman_div_from_log_np(lz_pr[s_idx, c_idx], log_z_star)
                    V_raw = float("nan") if fail_now else bregman_div_from_log_np(lz_raw[s_idx, c_idx], log_z_star)
                    nll_z = float("nan") if fail_now else float(-np.mean(lz_pr[s_idx, c_idx]))
                    all_rows.append(
                        {
                            "tier": tier, "method": "EFP-NRPT-GHMC", "N": N,
                            "seed": seed, "checkpoint": ckpt,
                            "V": V_pr, "V_raw": V_raw, "nll_in_sample_z": nll_z,
                            "failed": fail_now,
                        }
                    )
            done_cells.add((tier, "EFP-NRPT-GHMC", N))
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(f"  [Stage 1] {tier:7s} EFP-NRPT-GHMC  N={N:2d} done in {time.perf_counter()-t0:.1f}s", flush=True)
            del out
            gc.collect()

        # Cloud baselines: WGF (MFLD) & 2026-HMC-MEADS (PP-MCMC)
        for N in BASE_NS:
            need_w = (tier, "WGF", N) not in done_cells
            need_h = (tier, "2026-HMC-MEADS", N) not in done_cells
            if not (need_w or need_h):
                continue
            cell_seed = 7000 + 1000 * tier_id + N
            th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(
                cell_seed, SEEDS, N, model
            )

            if need_w:
                t0 = time.perf_counter()
                fn_w = get_batched_recursion_runner_theoph(model, N, T_TOTAL, kernel_type="ula", gain_type="wgf")
                out_w = fn_w(
                    th_b, lp_b, lz_b, kl_b,
                    jnp.int64(init_ev),
                    jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0),
                    jnp.float64(0.0), jnp.float64(ULA_H), jnp.float64(0.1),
                )
                lmu_w = np.asarray(out_w["log_mu_hist"], dtype=np.float64)
                fail_w = np.asarray(out_w["failed"], dtype=bool)
                ff_w = np.asarray(out_w["time_to_first_failure"], dtype=np.int64)
                for ckpt in CHECKPOINTS:
                    half = ckpt // 2
                    n_pool = ckpt - half
                    lz_c = logsumexp(lmu_w[:, half:ckpt, :], axis=1) - math.log(float(n_pool))
                    for s_idx, seed in enumerate(SEEDS):
                        fail_now = bool(fail_w[s_idx] and ff_w[s_idx] <= ckpt)
                        V_c = float("nan") if fail_now else bregman_div_from_log_np(lz_c[s_idx], log_z_star)
                        nll_z = float("nan") if fail_now else float(-np.mean(lz_c[s_idx]))
                        all_rows.append(
                            {
                                "tier": tier, "method": "WGF", "N": N,
                                "seed": seed, "checkpoint": ckpt,
                                "V": V_c, "V_raw": float("nan"), "nll_in_sample_z": nll_z,
                                "failed": fail_now,
                            }
                        )
                done_cells.add((tier, "WGF", N))
                pd.DataFrame(all_rows).to_csv(out_csv, index=False)
                print(f"  [Stage 1] {tier:7s} WGF            N={N:2d} done in {time.perf_counter()-t0:.1f}s", flush=True)
                del out_w, lmu_w
                gc.collect()

            if need_h:
                t0 = time.perf_counter()
                fn_h = get_batched_mc2026_runner_theoph(model, N, T_TOTAL)
                out_h = fn_h(th_b, kl_b)
                lmu_h = np.asarray(out_h["log_mu_hist"], dtype=np.float64)
                fail_h = np.asarray(out_h["failed"], dtype=bool)
                ff_h = np.asarray(out_h["time_to_first_failure"], dtype=np.int64)
                for ckpt in CHECKPOINTS:
                    half = ckpt // 2
                    n_pool = ckpt - half
                    lz_c = logsumexp(lmu_h[:, half:ckpt, :], axis=1) - math.log(float(n_pool))
                    for s_idx, seed in enumerate(SEEDS):
                        fail_now = bool(fail_h[s_idx] and ff_h[s_idx] <= ckpt)
                        V_c = float("nan") if fail_now else bregman_div_from_log_np(lz_c[s_idx], log_z_star)
                        nll_z = float("nan") if fail_now else float(-np.mean(lz_c[s_idx]))
                        all_rows.append(
                            {
                                "tier": tier, "method": "2026-HMC-MEADS", "N": N,
                                "seed": seed, "checkpoint": ckpt,
                                "V": V_c, "V_raw": float("nan"), "nll_in_sample_z": nll_z,
                                "failed": fail_now,
                            }
                        )
                done_cells.add((tier, "2026-HMC-MEADS", N))
                pd.DataFrame(all_rows).to_csv(out_csv, index=False)
                print(f"  [Stage 1] {tier:7s} 2026-HMC-MEADS N={N:2d} done in {time.perf_counter()-t0:.1f}s", flush=True)
                del out_h, lmu_h
                gc.collect()

        _VMAP_MC2026_CACHE_THEOPH.clear()
        _VMAP_REC_CACHE_THEOPH.clear()
        jax.clear_caches()


# ---------------------------------------------------------------------------
# Stage 2: 12-fold Bateman LOSO dense checkpoints (single-compile per cell!)
# ---------------------------------------------------------------------------
def run_stage2_loso_bateman() -> None:
    out_csv = RESULTS_DIR / "theoph_loso_dense_checkpoints.csv"
    if out_csv.exists():
        df_prev = pd.read_csv(out_csv)
        all_rows: List[Dict[str, Any]] = df_prev.to_dict("records")
        done_cells = set(zip(df_prev["method"], df_prev["N"]))
        print(f"[Stage 2] Loaded {len(all_rows)} cached rows ({len(done_cells)} method-N cells).", flush=True)
    else:
        all_rows = []
        done_cells = set()

    _, ds, ref_full, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    S = int(ds["S"])
    M = int(ds["M"])
    n_train = (S - 1) * M
    lam_train = math.sqrt(float(n_train))
    sigma_obs = float(ds["sigma_obs"])

    log_w_grid = pre["log_w"]
    w_grid = pre["w"]
    log_phi_pt = pre["log_Phi_pt"]
    phi_pt = pre["Phi"]
    cdf_pt = pre["Psi_grid"]
    log_z_star_full = np.asarray(ref_full["log_z_star"], dtype=np.float64)

    # Load exact Q* fold lppd & solve exact fold log_z_star_{-s} once (fast ~3s total)
    df_loso_ref = pd.read_csv(RESULTS_DIR / "theoph_loso_results.csv")
    qstar_lppd = (
        df_loso_ref[df_loso_ref["method"] == "Q* (quad)"]
        .set_index("fold")["lppd"]
        .to_dict()
    )

    t0_prep = time.perf_counter()
    fold_models: List[DynamicBatemanFoldModel] = []
    fold_d_blends: List[jnp.ndarray] = []
    fold_log_z_star: List[np.ndarray] = []
    fold_cols_s: List[np.ndarray] = []
    fold_cols_train: List[np.ndarray] = []

    zstar_cache_path = DATA_DIR / "ref_theoph_bateman_loso_zstar.npz"
    cached_zstar = np.load(zstar_cache_path)["fold_log_z_star"] if zstar_cache_path.exists() else None

    for s in range(S):
        ds_f = make_loso_fold_dataset(ds, held_out_s=s)
        m_f = DynamicBatemanFoldModel(ds_f)
        fold_models.append(m_f)
        fold_d_blends.append(jnp.asarray(build_theoph_diag_precond(m_f)["d_blend"], dtype=jnp.float64))

        cols_s = np.arange(s * M, (s + 1) * M, dtype=np.int64)
        cols_train = np.delete(np.arange(S * M, dtype=np.int64), cols_s)
        fold_cols_s.append(cols_s)
        fold_cols_train.append(cols_train)

        if cached_zstar is not None:
            fold_log_z_star.append(np.asarray(cached_zstar[s], dtype=np.float64))
        else:
            pre_fold = {
                "w": w_grid,
                "log_w": log_w_grid,
                "log_prior": np.zeros_like(log_w_grid),
                "log_Phi": log_phi_pt[:, cols_train],
                "Phi": phi_pt[:, cols_train],
            }
            sol = _solve_theoph_gl_fixed_point(pre_fold, lam=lam_train, u_init=log_z_star_full[cols_train], tol=1e-13)
            fold_log_z_star.append(np.asarray(sol["log_z_star"], dtype=np.float64))

    if cached_zstar is None:
        np.savez_compressed(zstar_cache_path, fold_log_z_star=np.stack(fold_log_z_star, axis=0))
    print(f"[Stage 2] Prepared 12 Bateman LOSO folds + exact z*_-s in {time.perf_counter()-t0_prep:.1f}s", flush=True)

    # 1. STRIDE-NRPT (EFP-NRPT-GHMC): single XLA compile per N across all 12 folds (3 batches of 4 folds)
    for N in NRPT_NS:
        if ("EFP-NRPT-GHMC", N) in done_cells:
            continue
        t0 = time.perf_counter()
        cfg = TheophPTEFPConfig(
            n_cold=N, n_rungs=4, n_iters=T_TOTAL, n_inner=1,
            gain_c=2.0, gain_beta=1.0, gain_b=500.0,
        )

        @jax.jit
        def _run_nrpt_batch(models_b, d_blends_b, keys_b):
            def _one_fold(m_f, db_f, ks):
                return jax.vmap(make_theoph_pt_efp_single_fn(m_f, db_f, cfg, checkpoints=CHECKPOINTS), in_axes=0)(ks)
            return jax.vmap(_one_fold, in_axes=(0, 0, 0))(models_b, d_blends_b, keys_b)

        bsz = 3 if N >= 32 else 4
        keys_10 = make_theoph_seed_keys_pt(7000 + N, SEEDS)
        for f0 in range(0, S, bsz):
            f1 = min(f0 + bsz, S)
            m_b = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *fold_models[f0:f1])
            db_b = jnp.stack(fold_d_blends[f0:f1], axis=0)
            ks_b = jnp.broadcast_to(keys_10[None, :, :], (f1 - f0, len(SEEDS), 2))
            out_b = _run_nrpt_batch(m_b, db_b, ks_b)
            lz_pr_b = np.asarray(out_b["log_z_pr_ckpts"], dtype=np.float64)    # (B_f, 10, C, 110)
            lz_raw_b = np.asarray(out_b["log_z_raw_ckpts"], dtype=np.float64)
            fail_b = np.asarray(out_b["failed"], dtype=bool)
            ff_b = np.asarray(out_b["time_to_first_failure"], dtype=np.int64)
            del out_b

            for loc_i, s in enumerate(range(f0, f1)):
                qstar_nll_s = -float(qstar_lppd[s])
                lz_star_s = fold_log_z_star[s]
                S_cnt, C_cnt, _ = lz_pr_b[loc_i].shape
                lppd_flat, cov_flat = score_tilts_batched_gpu(
                    lz_pr_b[loc_i].reshape(S_cnt * C_cnt, n_train),
                    log_w_grid,
                    phi_pt[:, fold_cols_train[s]],
                    log_phi_pt[:, fold_cols_s[s]],
                    cdf_pt[:, fold_cols_s[s]],
                    lam_train,
                )
                lppd_mat = lppd_flat.reshape(S_cnt, C_cnt)
                cov_mat = cov_flat.reshape(S_cnt, C_cnt)

                for s_idx, seed in enumerate(SEEDS):
                    for c_idx, ckpt in enumerate(CHECKPOINTS):
                        fail_now = bool(fail_b[loc_i, s_idx] and ff_b[loc_i, s_idx] <= ckpt)
                        nll_v = float("nan") if fail_now else float(-lppd_mat[s_idx, c_idx])
                        V_f = float("nan") if fail_now else bregman_div_from_log_np(lz_pr_b[loc_i, s_idx, c_idx], lz_star_s)
                        V_raw = float("nan") if fail_now else bregman_div_from_log_np(lz_raw_b[loc_i, s_idx, c_idx], lz_star_s)
                        all_rows.append(
                            {
                                "fold": s, "method": "EFP-NRPT-GHMC", "N": N,
                                "seed": seed, "checkpoint": ckpt,
                                "lppd": float("nan") if fail_now else float(lppd_mat[s_idx, c_idx]),
                                "nll": nll_v,
                                "delta_nll_vs_Qstar": float("nan") if fail_now else (nll_v - qstar_nll_s),
                                "cov_90": float("nan") if fail_now else float(cov_mat[s_idx, c_idx]),
                                "V_fold": V_f,
                                "V_fold_raw": V_raw,
                                "failed": fail_now,
                            }
                        )

        done_cells.add(("EFP-NRPT-GHMC", N))
        pd.DataFrame(all_rows).to_csv(out_csv, index=False)
        print(f"  [Stage 2] LOSO EFP-NRPT-GHMC  N={N:2d} (12 folds x 10 seeds x {len(CHECKPOINTS)} ckpts) in {time.perf_counter()-t0:.1f}s", flush=True)
        jax.clear_caches()
        gc.collect()

    # 2. Cloud baselines: WGF (MFLD, h=2^-7) & 2026-HMC-MEADS (PP-MCMC) — single compile per (method, N)
    for N in BASE_NS:
        # Prepare per-fold init batches
        fold_inits = [
            prepare_seed_batch_inputs_theoph(7000 + N, SEEDS, N, fold_models[s])
            for s in range(S)
        ]

        if ("WGF", N) not in done_cells:
            t0 = time.perf_counter()

            @jax.jit
            def _run_wgf_fold(m_f, th_b, lp_b, lz_b, kl_b, init_ev):
                scan_fn = make_recursion_scan_fn(
                    model=m_f, N=N, T=T_TOTAL, kernel_type="ula", gain_type="wgf",
                    gain_a=2.0, gain_b=20.0, const_alpha=1.0, p_J=0.0,
                    ula_h=ULA_H, init_step=0.1, hold_refresh_grid=None,
                )
                return jax.vmap(scan_fn, in_axes=(0, 0, 0, 0, None))(
                    th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev)
                )

            for s in range(S):
                th_b, lp_b, lz_b, kl_b, init_ev = fold_inits[s]
                out_w = _run_wgf_fold(fold_models[s], th_b, lp_b, lz_b, kl_b, init_ev)
                th_hist_w = np.asarray(out_w["theta_hist"], dtype=np.float64)
                lmu_w = np.asarray(out_w["log_mu_hist"], dtype=np.float64)
                fail_w = np.asarray(out_w["failed"], dtype=bool)
                ff_w = np.asarray(out_w["time_to_first_failure"], dtype=np.int64)
                del out_w

                t_s_j = jnp.asarray(ds["subject_time"][s], dtype=jnp.float64)
                y_s_j = jnp.asarray(ds["subject_conc"][s], dtype=jnp.float64)
                dose_s = float(ds["subject_dose"][s])
                qstar_nll_s = -float(qstar_lppd[s])
                lz_star_s = fold_log_z_star[s]

                for ckpt in CHECKPOINTS:
                    half = ckpt // 2
                    n_pool = ckpt - half
                    stride = max(1, n_pool // 1000)
                    pts = th_hist_w[:, half:ckpt:stride, :, :].reshape(len(SEEDS), -1, 3)
                    lppd_s, cov_s = _score_clouds_vmap_gpu(
                        jnp.asarray(pts, dtype=jnp.float64), t_s_j, y_s_j, dose_s, sigma_obs
                    )
                    lppd_np = np.asarray(lppd_s, dtype=np.float64)
                    cov_np = np.asarray(cov_s, dtype=np.float64)
                    lz_c = logsumexp(lmu_w[:, half:ckpt, :], axis=1) - math.log(float(n_pool))

                    for s_idx, seed in enumerate(SEEDS):
                        fail_now = bool(fail_w[s_idx] and ff_w[s_idx] <= ckpt)
                        nll_v = float("nan") if fail_now else float(-lppd_np[s_idx])
                        V_f = float("nan") if fail_now else bregman_div_from_log_np(lz_c[s_idx], lz_star_s)
                        all_rows.append(
                            {
                                "fold": s, "method": "WGF", "N": N,
                                "seed": seed, "checkpoint": ckpt,
                                "lppd": float("nan") if fail_now else float(lppd_np[s_idx]),
                                "nll": nll_v,
                                "delta_nll_vs_Qstar": float("nan") if fail_now else (nll_v - qstar_nll_s),
                                "cov_90": float("nan") if fail_now else float(cov_np[s_idx]),
                                "V_fold": V_f,
                                "V_fold_raw": float("nan"),
                                "failed": fail_now,
                            }
                        )
                del th_hist_w, lmu_w

            done_cells.add(("WGF", N))
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(f"  [Stage 2] LOSO WGF            N={N:2d} (12 folds x 10 seeds x {len(CHECKPOINTS)} ckpts) in {time.perf_counter()-t0:.1f}s", flush=True)
            _SCAN_CACHE.clear()
            jax.clear_caches()
            gc.collect()

        if ("2026-HMC-MEADS", N) not in done_cells:
            t0 = time.perf_counter()

            @jax.jit
            def _run_hmc_fold(m_f, th_b, kl_b):
                scan_fn = make_mc2026_scan_fn(
                    model=m_f, N=N, T=T_TOTAL, sampler_type="hmc_meads",
                )
                return jax.vmap(scan_fn, in_axes=(0, 0))(th_b, kl_b)

            for s in range(S):
                th_b, _, _, kl_b, _ = fold_inits[s]
                out_h = _run_hmc_fold(fold_models[s], th_b, kl_b)
                th_hist_h = np.asarray(out_h["theta_hist"], dtype=np.float64)
                lmu_h = np.asarray(out_h["log_mu_hist"], dtype=np.float64)
                fail_h = np.asarray(out_h["failed"], dtype=bool)
                ff_h = np.asarray(out_h["time_to_first_failure"], dtype=np.int64)
                del out_h

                t_s_j = jnp.asarray(ds["subject_time"][s], dtype=jnp.float64)
                y_s_j = jnp.asarray(ds["subject_conc"][s], dtype=jnp.float64)
                dose_s = float(ds["subject_dose"][s])
                qstar_nll_s = -float(qstar_lppd[s])
                lz_star_s = fold_log_z_star[s]

                for ckpt in CHECKPOINTS:
                    half = ckpt // 2
                    n_pool = ckpt - half
                    stride = max(1, n_pool // 1000)
                    pts = th_hist_h[:, half:ckpt:stride, :, :].reshape(len(SEEDS), -1, 3)
                    lppd_s, cov_s = _score_clouds_vmap_gpu(
                        jnp.asarray(pts, dtype=jnp.float64), t_s_j, y_s_j, dose_s, sigma_obs
                    )
                    lppd_np = np.asarray(lppd_s, dtype=np.float64)
                    cov_np = np.asarray(cov_s, dtype=np.float64)
                    lz_c = logsumexp(lmu_h[:, half:ckpt, :], axis=1) - math.log(float(n_pool))

                    for s_idx, seed in enumerate(SEEDS):
                        fail_now = bool(fail_h[s_idx] and ff_h[s_idx] <= ckpt)
                        nll_v = float("nan") if fail_now else float(-lppd_np[s_idx])
                        V_f = float("nan") if fail_now else bregman_div_from_log_np(lz_c[s_idx], lz_star_s)
                        all_rows.append(
                            {
                                "fold": s, "method": "2026-HMC-MEADS", "N": N,
                                "seed": seed, "checkpoint": ckpt,
                                "lppd": float("nan") if fail_now else float(lppd_np[s_idx]),
                                "nll": nll_v,
                                "delta_nll_vs_Qstar": float("nan") if fail_now else (nll_v - qstar_nll_s),
                                "cov_90": float("nan") if fail_now else float(cov_np[s_idx]),
                                "V_fold": V_f,
                                "V_fold_raw": float("nan"),
                                "failed": fail_now,
                            }
                        )
                del th_hist_h, lmu_h

            done_cells.add(("2026-HMC-MEADS", N))
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(f"  [Stage 2] LOSO 2026-HMC-MEADS N={N:2d} (12 folds x 10 seeds x {len(CHECKPOINTS)} ckpts) in {time.perf_counter()-t0:.1f}s", flush=True)
            _SCAN_CACHE.clear()
            jax.clear_caches()
            gc.collect()


def main() -> None:
    t0 = time.perf_counter()
    print(f"Starting dense 10-seed checkpoint suite ({len(CHECKPOINTS)} checkpoints: {CHECKPOINTS[0]}..{CHECKPOINTS[-1]})", flush=True)
    run_stage2_loso_bateman()
    run_stage1_full_dataset()
    print(f"All dense checkpoint stages complete in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
