#!/usr/bin/env python3
"""Job 1 — Theophylline PK & ODE (dim = 3, n = 120, lambda = sqrt(120)).

Clean, self-contained, per-task atomically saved & resumable entrypoint fulfilling
`markdowns/final_experiments_hopefully.md` (Job 1):

- Seeds: 10 seeds (`10..19` by default; configurable via `--seeds`).
- Models & Scores:
    * `bateman`: Log, CRPS (Split-GL G=100), MMD (RFF R=64, ell=1.4)
    * `mm_ode`: Log
    * 12-fold LOSO (`bateman`, Log, `n = 110`, `lambda = sqrt(110)`)
- STRIDE:
    * Universal `NRPT-GHMC` (`R = 4`, `n_inner = 1`, `L = 5`, blind prior `tau_0 = 0`,
      harmonic `a = 2.0`, `b = 500` for `T >= 20k`, scaled `b` for short fixed-NT runs)
      across ALL 3 scores (`Log`, `CRPS`, `MMD`)!
    * `STRIDE (ULA)` on Log (`bateman` & `mm_ode`) for matched-kernel wall-clock comparison vs `MFLD`.
- Grids:
    * Fixed-T (`T = 20k`): `N in {1, 4, 8, 16, 32}` (+ `64` on Log) for Log, CRPS, MMD.
    * Fixed-budget `NT = 64k` (`T = 64k // N`): `N in {1, 4, 16, 64}` (Log) & `{1, 4, 8, 32}` (CRPS, MMD).
    * Dense checkpoints `t in [10, 20k]` for `N in {1, 4, 8, 32}` (Bateman Log) + MC dual certifier (`Fig. 2a`).
- Baselines:
    * Exact 3D Gauss-Legendre quadrature `Q*`, Tempered Bayes (`N = 1`), Two-Stage Gaussian,
      `PP-MCMC` (`2026-HMC-MEADS`), `MFLD` (`WGF`).
- Certifier & Exports:
    * Exact 3D GL quadrature (`V_exact`, `G`, `G_bar`, `KL(Q_z||Q*)`, `KL(Q*||Q_z)`, `J(Q_z)-J(Q*)`,
      `W1`, `tilt_mass_A`, `cov_90`) + independent parallel NRPT MC dual certifier for Fig. 2a.
    * 5-way predictive comparison (`Q_{z_T}`, `Q_{z_bar}`, last-iter `t=T`, short-window `500`,
      tail `[2T/3, T)`) on both full Bateman Log and true held-out 12-fold LOSO (NLL, PIT/ECE, Cov80, Cov90).
    * Plot-ready archives matching every paper figure (`fixed_T_log_crps_mmd.csv`,
      `fixed_budget_log_crps_mmd.csv`, `scores_stage0.json`, `theoph_full_dense_checkpoints.csv`,
      `duality_gap_tightness.csv`, `duality_gap_estimators.csv`, `posterior_predictive_seed10.npz`
      with exact Lebesgue `gl_dx_1d` marginals & `log_gl_dx` Two-Stage Gaussian,
      `loso_per_subject.csv`, `loso_hdr_calibration.csv`, `loso_hdr_scores.npz`, `loso_pit_values.npz`,
      `five_way_comparison_full.csv`, `five_way_comparison_loso.csv`, `online_traces_theoph.json`,
      and `runtime/theoph_timings.json`).
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

# Ensure repository src/ and scripts/ are importable BEFORE importing pro_efp.config / jax
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pro_efp.config  # noqa: F401,E402  (strict IEEE float64 + deterministic XLA)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import logsumexp, ndtr  # noqa: E402

from final_experiments.common import (  # noqa: E402
    atomic_save_csv,
    atomic_save_json,
    atomic_save_npz,
    detect_hardware_info,
    is_complete,
    load_json,
    log,
    parse_seeds,
)
from pro_efp.data import DATA_DIR, get_theoph_dataset  # noqa: E402
from pro_efp.exp_theoph import (  # noqa: E402
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.metrics import (  # noqa: E402
    bregman_div_from_log_np,
    theoph_evaluate_cloud_metrics_batched,
    theoph_evaluate_tilt_metrics_batched,
)
from pro_efp.models import TheophModel  # noqa: E402
from pro_efp.reference import _solve_theoph_gl_fixed_point  # noqa: E402
from pro_efp.theoph_pt_efp import (  # noqa: E402
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    build_theoph_score_diag_precond,
    eval_phi_tilde_only_zeta_theoph,
    inf_ghmc_step_theoph,
    make_theoph_pt_efp_single_fn,
    make_theoph_score_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)
from pro_efp.theoph_scores import (  # noqa: E402
    make_score_mc2026_batched_runner,
    make_score_wgf_batched_runner,
    make_theoph_score,
    prepare_score_seed_batch_inputs,
)
from pro_efp.theoph_scores_ref import (  # noqa: E402
    build_or_load_theoph_score_reference,
    clear_gpu_ref_cache,
    evaluate_score_clouds_batched,
    evaluate_score_tilts_batched,
)
from theoph_analysis.loso_individualisation import (  # noqa: E402
    make_loso_fold_dataset,
    predict_bateman_grid_single_subject,
    score_held_out_from_grid_weights,
    score_held_out_from_particles,
)


# ---------------------------------------------------------------------------
# Constants & Schedules
# ---------------------------------------------------------------------------

LOG_ULA_H = 2.0 ** (-7)  # 0.0078125 (tuned on seeds 0..2 for Log Bateman & MM-ODE)

# Previously tuned ULA h for CRPS & MMD on seeds {0,1,2}; N=16 is tuned on-the-fly if absent
KNOWN_SCORE_ULA_H: Dict[Tuple[str, str, int], float] = {
    ("mmd", "bateman", 1): 0.125,
    ("mmd", "bateman", 4): 0.0625,
    ("mmd", "bateman", 8): 0.0625,
    ("mmd", "bateman", 32): 0.00390625,
    ("crps", "bateman", 1): 0.0625,
    ("crps", "bateman", 4): 0.0625,
    ("crps", "bateman", 8): 0.0625,
    ("crps", "bateman", 32): 0.0078125,
}

# Unified 29 dense checkpoints covering BOTH Fig. 1c (8k..20k) and Fig. 2a (10..20k)
DENSE_CKPTS_FULL: Tuple[int, ...] = (
    10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000,
    1500, 2000, 3000, 4000, 5000, 6000, 7500, 8000, 9000, 10000,
    12000, 14000, 15000, 16000, 18000, 20000,
)
CERT_CKPTS_FULL = {20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000}


def scaled_gain_b(T: int) -> float:
    """Harmonic gain denominator b: 500 for T >= 20k, smoothly scaled for short fixed-NT runs."""
    return float(min(500.0, max(20.0, 0.025 * float(T))))


def _compile_and_time(fn, *args, ready_key: str):
    """Compile a jitted callable once for exact input shapes, then time pure GPU execution."""
    compiled = fn.lower(*args).compile()
    t0 = time.perf_counter()
    out = compiled(*args)
    jax.block_until_ready(out[ready_key])
    return out, float(time.perf_counter() - t0)


def _extract_trailing_cloud(theta_hist: np.ndarray, ckpt: int, max_pts: int = 65_536) -> np.ndarray:
    """Pool trailing half [ckpt//2, ckpt) across particles, thinning deterministically if > max_pts."""
    # theta_hist: (S, T, N, 3)
    half = ckpt // 2
    sub = theta_hist[:, half:ckpt]  # (S, L, N, 3)
    S_b = sub.shape[0]
    flat = sub.reshape(S_b, -1, 3)
    if flat.shape[1] > max_pts:
        idx = np.linspace(0, flat.shape[1] - 1, max_pts, dtype=np.int64)
        flat = flat[:, idx, :]
    return flat


def _extract_trailing_log_z(log_mu_hist: np.ndarray, ckpt: int) -> np.ndarray:
    half = ckpt // 2
    sub = log_mu_hist[:, half:ckpt]  # (S, L, n)
    return logsumexp(sub, axis=1) - math.log(float(sub.shape[1]))


# ---------------------------------------------------------------------------
# Independent Parallel DEO-NRPT-GHMC Dual Certifier (Fig. 2a)
# ---------------------------------------------------------------------------


def make_nrpt_dual_certifier(
    model: TheophModel,
    d_blend: np.ndarray,
    n_ladders: int = 256,
    n_rungs: int = 4,
    n_warmup: int = 150,
    n_keep: int = 1_000,
):
    """Independent parallel DEO-NRPT-GHMC dual certificate estimator sampling directly from Q_z."""
    K = int(n_ladders)
    R = int(n_rungs)
    n_obs = int(model.n)
    lam = float(model.lam)
    taus = jnp.asarray([0.0, 0.22, 0.58, 1.0], dtype=jnp.float64)
    d_j = jnp.maximum(jnp.asarray(d_blend, dtype=jnp.float64), 0.0)
    om_init = 1.0 / jnp.sqrt(1.0 + taus[:, None] * d_j[None, :])
    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (K, R))
    lad_rows = jnp.arange(K, dtype=jnp.int32)[:, None]

    def _cert_one(log_z_target: jnp.ndarray, root_key: jax.Array) -> jnp.ndarray:
        z_tilde = jnp.exp(log_z_target - model._log_norm_phi)
        z_safe = jnp.maximum(z_tilde, 1e-4)
        inv_z = (lam / float(n_obs)) / z_safe

        k_init, k_p, k_w, k_pr = jr.split(root_key, 4)
        zeta0 = jr.normal(k_init, shape=(K, R, 3), dtype=jnp.float64)
        p0 = jr.normal(k_p, shape=(K, R, 3), dtype=jnp.float64)
        le0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

        def _deo_step(zeta, p, le, step_i, k_step, adapt: bool):
            k_r0, k_mv, k_sw = jr.split(k_step, 3)
            z_r0 = jr.normal(k_r0, shape=(K, 3), dtype=jnp.float64)
            zeta = zeta.at[:, 0, :].set(z_r0)
            eps_r = jnp.exp(le)

            phi_r0 = jax.vmap(lambda z1: eval_phi_tilde_only_zeta_theoph(z1, model))(z_r0)
            psi_r0 = jnp.sum(inv_z[None, :] * phi_r0, axis=-1)

            def _move_lad(z_act, p_act, kl):
                ks = jr.split(kl, R - 1)
                return jax.vmap(
                    lambda z1, p1, tr_, er_, om_, k1: inf_ghmc_step_theoph(
                        z1, p1, inv_z, tr_, er_, om_, k1, model, l_lf=5, gamma_mom=0.0, step_jitter=0.15
                    ),
                    in_axes=(0, 0, 0, 0, 0, 0),
                )(z_act, p_act, taus[1:], eps_r[1:], om_init[1:], ks)

            z_act_n, p_act_n, psi_act_n, phi_act_n, acc_act_n = jax.vmap(_move_lad)(
                zeta[:, 1:, :], p[:, 1:, :], jr.split(k_mv, K)
            )
            zeta_m = jnp.concatenate([zeta[:, :1, :], z_act_n], axis=1)
            p_m = jnp.concatenate([p[:, :1, :], p_act_n], axis=1)
            psi_m = jnp.concatenate([psi_r0[:, None], psi_act_n], axis=1)
            phi_m = jnp.concatenate([phi_r0[:, None, :], phi_act_n], axis=1)
            acc_r = jnp.concatenate([jnp.ones((1,), dtype=jnp.float64), jnp.mean(acc_act_n, axis=0)])

            parity = (step_i % 2).astype(jnp.int32)
            active = ((pair_idx % 2) == parity)[None, :]
            dtau = (taus[1:] - taus[:-1])[None, :]
            dpsi = psi_m[:, :-1] - psi_m[:, 1:]
            log_a = dtau * dpsi
            sw_p = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            u = jr.uniform(k_sw, shape=(K, R - 1), dtype=jnp.float64)
            do_sw = active & (u < sw_p)
            idx = base_idx
            idx = jnp.where(jnp.pad(do_sw, ((0, 0), (0, 1))), base_idx + 1, idx)
            idx = jnp.where(jnp.pad(do_sw, ((0, 0), (1, 0))), base_idx - 1, idx)
            zeta_n = zeta_m[lad_rows, idx]
            p_n = p_m[lad_rows, idx]
            phi_cold = phi_m[lad_rows, idx][:, R - 1, :]

            if adapt:
                eta = 0.08 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 25.0)
                le_n = jnp.clip(le + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
            else:
                le_n = le
            return zeta_n, p_n, le_n, phi_cold

        def _warm_body(c, i):
            z, p, le = c
            zn, pn, len_, _ = _deo_step(z, p, le, i, jr.fold_in(k_w, i), True)
            return (zn, pn, len_), None

        (zw, pw, lew), _ = jax.lax.scan(_warm_body, (zeta0, p0, le0), jnp.arange(n_warmup, dtype=jnp.int64))

        def _prod_body(c, i):
            z, p, s_phi = c
            zn, pn, _, phi_c = _deo_step(z, p, lew, i + n_warmup, jr.fold_in(k_pr, i), False)
            return (zn, pn, s_phi + phi_c), None

        (_, _, sum_phi), _ = jax.lax.scan(
            _prod_body, (zw, pw, jnp.zeros((K, n_obs), dtype=jnp.float64)), jnp.arange(n_keep, dtype=jnp.int64)
        )
        half = K // 2
        mu_A = jnp.mean(sum_phi[:half], axis=0) / float(n_keep)
        mu_B = jnp.mean(sum_phi[half:], axis=0) / float(n_keep)
        return jnp.stack(
            [
                jnp.log(jnp.maximum(mu_A, 1e-300)) + model._log_norm_phi,
                jnp.log(jnp.maximum(mu_B, 1e-300)) + model._log_norm_phi,
            ],
            axis=0,
        )

    return jax.jit(_cert_one)


def _two_panel_gap(lmu_A: np.ndarray, lmu_B: np.ndarray, lz: np.ndarray, lam: float) -> Tuple[float, float]:
    lmu_all = logsumexp(np.stack([lmu_A, lmu_B], axis=0), axis=0) - math.log(2.0)
    gp = lam * bregman_div_from_log_np(lmu_all, lz)
    gA = lam * bregman_div_from_log_np(lmu_A, lz)
    gB = lam * bregman_div_from_log_np(lmu_B, lz)
    g_split = 2.0 * gp - 0.5 * (gA + gB)
    return float(gp), float(g_split)


# ---------------------------------------------------------------------------
# Predictive Evaluation Helpers (NLL, PIT/ECE, Cov80, Cov90, Exact HDR)
# ---------------------------------------------------------------------------


def eval_continuous_predictive_from_conc(
    c_draws: np.ndarray,          # (M, n_eval)
    y_eval: np.ndarray,           # (n_eval,)
    sigma_obs: float,
    weights: np.ndarray | None = None,
    chunk_rows: int = 65_536,
) -> Dict[str, Any]:
    """Compute NLL, one-sided PITs, PIT ECE, central Cov80, and central Cov90 (chunked for low RAM)."""
    M, n_ev = c_draws.shape
    if weights is None:
        log_w = np.full(M, -math.log(float(M)), dtype=np.float64)
        w = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(np.sum(w))
        log_w = np.log(np.maximum(w, 1e-300))

    inv_s = 1.0 / float(sigma_obs)
    log_norm = -0.5 * math.log(2.0 * math.pi * float(sigma_obs) ** 2)
    lppd_i = np.full(n_ev, -np.inf, dtype=np.float64)
    pits = np.zeros(n_ev, dtype=np.float64)
    for start in range(0, M, int(chunk_rows)):
        end = min(M, start + int(chunk_rows))
        z = (y_eval[None, :] - c_draws[start:end]) * inv_s
        log_p = log_norm - 0.5 * z * z
        blk_lse = logsumexp(log_w[start:end, None] + log_p, axis=0)
        lppd_i = np.logaddexp(lppd_i, blk_lse)
        pits += np.sum(w[start:end, None] * ndtr(z), axis=0)
    nll = float(-np.mean(lppd_i))
    cov80 = float(np.mean((pits >= 0.10) & (pits <= 0.90)))
    cov90 = float(np.mean((pits >= 0.05) & (pits <= 0.95)))
    u_grid = np.arange(1, 20, dtype=np.float64) * 0.05
    emp_cdf = np.mean(pits[:, None] <= u_grid[None, :], axis=0)
    pit_ece = float(np.mean(np.abs(emp_cdf - u_grid)))
    return {
        "nll": nll,
        "pit_ece": pit_ece,
        "cov80": cov80,
        "cov90": cov90,
        "pits": pits,
        "nll_per_obs": -lppd_i,
    }


def compute_exact_hdr_from_conc(
    c_sub: np.ndarray,            # (n_mc, n_eval)
    y_eval: np.ndarray,           # (n_eval,)
    sigma_obs: float,
    y_grid: np.ndarray,
    alphas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact continuous HDR H-scores, HDR widths, and one-sided PITs from predictive conc draws."""
    dy = float(y_grid[1] - y_grid[0])
    inv_s = 1.0 / float(sigma_obs)
    norm_c = 1.0 / (math.sqrt(2.0 * math.pi) * float(sigma_obs))
    n_ev = len(y_eval)
    H_scores = np.zeros(n_ev, dtype=np.float64)
    widths = np.zeros((n_ev, len(alphas)), dtype=np.float64)
    pits = np.zeros(n_ev, dtype=np.float64)

    for m in range(n_ev):
        cm = c_sub[:, m : m + 1]
        z_g = (y_grid[None, :] - cm) * inv_s
        p_g = norm_c * np.mean(np.exp(-0.5 * z_g * z_g), axis=0)
        mass_g = p_g * dy
        mass_g = mass_g / max(float(np.sum(mass_g)), 1e-30)

        z_obs = (y_eval[m] - cm[:, 0]) * inv_s
        p_obs = float(norm_c * np.mean(np.exp(-0.5 * z_obs * z_obs)))
        pits[m] = float(np.mean(ndtr(z_obs)))
        H_scores[m] = float(np.sum(mass_g[p_g >= p_obs]))

        order = np.argsort(-p_g)
        m_sorted = mass_g[order]
        cs = np.cumsum(m_sorted)
        for ai, a in enumerate(alphas):
            k = int(np.searchsorted(cs, a))
            if k == 0:
                widths[m, ai] = dy * (a / max(float(m_sorted[0]), 1e-30))
            elif k < len(m_sorted):
                rem = (a - float(cs[k - 1])) / max(float(m_sorted[k]), 1e-30)
                widths[m, ai] = dy * (k + np.clip(rem, 0.0, 1.0))
            else:
                widths[m, ai] = dy * len(m_sorted)
    return H_scores, widths, pits


def _grid_weights_from_log_z(log_z: np.ndarray, pre: Dict[str, Any], lam: float) -> np.ndarray:
    n_obs = len(log_z)
    eta = (float(lam) / float(n_obs)) * np.exp(-np.asarray(log_z, dtype=np.float64))
    lw = np.asarray(pre["log_w"], dtype=np.float64) + np.asarray(pre["Phi"], dtype=np.float64) @ eta
    return np.exp(lw - logsumexp(lw))


# ---------------------------------------------------------------------------
# ULA Step-Size Tuning for CRPS / MMD (specifically missing N=16)
# ---------------------------------------------------------------------------


def get_or_tune_score_ula_h(
    score: Any,
    score_name: str,
    tier: str,
    N: int,
    ref_s: Dict[str, Any],
    cache_path: Path,
    smoke: bool = False,
) -> float:
    """Return tuned ULA h for MFLD (WGF) on CRPS/MMD; tunes on seeds {0,1,2} if not cached."""
    cache: Dict[str, float] = load_json(cache_path) if cache_path.exists() else {}
    key_str = f"{score_name}_{tier}_N{N}"
    if key_str in cache:
        return float(cache[key_str])
    if (score_name, tier, N) in KNOWN_SCORE_ULA_H:
        h_val = float(KNOWN_SCORE_ULA_H[(score_name, tier, N)])
        cache[key_str] = h_val
        atomic_save_json(cache_path, cache)
        return h_val

    log(f"  [Tune MFLD ULA h] {score_name}/{tier} N={N} on seeds (0,1,2)...")
    tune_T = 40 if smoke else 2_000
    tune_seeds = (0, 1) if smoke else (0, 1, 2)
    h_grid = [0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625]
    th_b, _, _, kl_b, init_ev = prepare_score_seed_batch_inputs(9900 + N, tune_seeds, N, score)
    wgf_fn = make_score_wgf_batched_runner(score, N, tune_T, thin=1)
    best_h = 0.015625
    best_v = float("inf")
    for h_cand in h_grid:
        out = wgf_fn(th_b, kl_b, jnp.int64(init_ev), jnp.float64(h_cand))
        jax.block_until_ready(out["theta_final"])
        if bool(np.any(np.asarray(out["failed"]))):
            continue
        clouds = _extract_trailing_cloud(np.asarray(out["theta_hist"], dtype=np.float64), tune_T)
        ms = evaluate_score_clouds_batched(clouds, score, ref_s)
        v_med = float(np.median([m["V_exact"] for m in ms]))
        if math.isfinite(v_med) and v_med < best_v:
            best_v = v_med
            best_h = float(h_cand)
    log(f"  [Tune MFLD ULA h] {score_name}/{tier} N={N} -> selected h={best_h} (V_med={best_v:.3e})")
    cache[key_str] = best_h
    atomic_save_json(cache_path, cache)
    return best_h


# ---------------------------------------------------------------------------
# Section 1: Stage-0 Exact References
# ---------------------------------------------------------------------------


def run_stage0_references(out_dir: Path, smoke: bool) -> Dict[str, Any]:
    ref_summary_path = out_dir / "stage0_refs" / "exact_references_summary.json"
    scores_stage0_path = out_dir / "scores_stage0.json"
    if is_complete([ref_summary_path, scores_stage0_path]):
        log("[Stage 0] Exact references already saved — skipping.")
        return load_json(ref_summary_path)

    log("[Stage 0] Building/loading exact 3D Gauss-Legendre references (Bateman & MM-ODE; Log, CRPS, MMD)...")
    ds = get_theoph_dataset()
    summary: Dict[str, Any] = {"hardware": detect_hardware_info(), "n": int(ds["n"]), "lambda": float(ds["lam_pointwise"])}
    scores_stage0: Dict[str, Any] = {}

    for tier in ("bateman", "mm_ode"):
        model, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        summary[f"log_{tier}"] = {
            "J_star": float(ref["J_star"]),
            "kl_star_pi": float(ref["kl_star_pi"]),
            "w_star_A": float(ref["w_star_A"]),
            "cov_90_star": float(ref["cov_90_star"]),
            "w_temp_A": float(ref["w_temp_A"]),
            "cov_90_temp": float(ref["cov_90_temp"]),
            "V_temp_to_star": float(bregman_div_from_log_np(ref["log_z_temp"], ref["log_z_star"])),
        }
        if tier == "bateman":
            for sc_name in ("mmd", "crps"):
                sc = make_theoph_score(model, sc_name)
                ref_s, _ = build_or_load_theoph_score_reference(sc, grid="gl", data_dir=DATA_DIR, pre=pre)
                s0 = {
                    "score": sc_name,
                    "tier": tier,
                    "lam": float(sc.lam),
                    "kl_exact_star_pi": float(ref_s["kl_exact_star_pi"]),
                    "w_star_A_exact": float(ref_s["w_star_A_exact"]),
                    "cov_90_exact": float(ref_s["cov_90_exact"]),
                    "w_star_A_surr": float(ref_s["w_star_A_surr"]),
                    "cov_90_surr": float(ref_s["cov_90_surr"]),
                    "w_temp_A": float(ref_s["w_temp_A"]),
                    "cov_90_temp": float(ref_s["cov_90_temp"]),
                    "V_surr_to_exact": float(ref_s["V_surr_to_exact"]),
                    "V_temp_to_exact": float(ref_s["V_temp_to_exact"]),
                }
                scores_stage0[f"{sc_name}_{tier}"] = s0
                summary[f"{sc_name}_{tier}"] = s0
        clear_gpu_ref_cache()
        gc.collect()

    atomic_save_json(scores_stage0_path, scores_stage0)
    atomic_save_json(ref_summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Section 2: Log Score — Fixed-T, Fixed-Budget, Dense Checkpoints, MC Dual Cert, 5-Way
# ---------------------------------------------------------------------------


def _save_per_seed_record(task_dir: Path, slug: str, seed: int, rec: Dict[str, Any], arrays: Dict[str, Any] | None = None) -> None:
    atomic_save_json(task_dir / f"{slug}_seed{seed}.json", rec)
    if arrays is not None:
        atomic_save_npz(task_dir / f"{slug}_seed{seed}.npz", **arrays)


def run_log_experiments(
    out_dir: Path,
    seeds: List[int],
    smoke: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run all Log-score experiments (Fixed-T Bateman & MM-ODE, Fixed-Budget, Dense+Cert, 5-way)."""
    T_fixed = 60 if smoke else 20_000
    NT_budget = 128 if smoke else 64_000
    N_fixed_log = [1, 4] if smoke else [1, 4, 8, 16, 32, 64]
    N_fixed_ula = [1, 4] if smoke else [1, 4, 16, 32, 64]
    N_budget_log = [1, 4] if smoke else [1, 4, 16, 64]
    N_dense = [1, 4] if smoke else [1, 4, 8, 32]
    dense_ckpts = (10, 20, 40, 60) if smoke else DENSE_CKPTS_FULL
    cert_ckpts = {20, 60} if smoke else CERT_CKPTS_FULL
    cert_ladders = 16 if smoke else 256
    cert_warmup = 10 if smoke else 150
    cert_keep = 20 if smoke else 1_000
    short_win = 20 if smoke else 500
    mc_warmup = 20 if smoke else 1_000

    ft_dir = out_dir / "tasks" / "fixed_T_log"
    fb_dir = out_dir / "tasks" / "fixed_budget_log"
    dense_dir = out_dir / "tasks" / "dense_log"
    fiveway_dir = out_dir / "tasks" / "five_way_full"

    ft_rows: List[Dict[str, Any]] = []
    fb_rows: List[Dict[str, Any]] = []
    dense_rows: List[Dict[str, Any]] = []
    gap_est_rows: List[Dict[str, Any]] = []
    fiveway_rows: List[Dict[str, Any]] = []

    for tier in ("bateman", "mm_ode"):
        log(f"\n=== [Log / {tier}] Loading model & exact 3D GL reference ===")
        model, ds, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        d_blend = build_theoph_diag_precond(model)["d_blend"]
        lam = float(model.lam)
        y_all = np.asarray(ds["conc"], dtype=np.float64)
        sigma_obs = float(ds["sigma_obs"])

        # ---- 2A. Fixed-T (T = 20k) across N ----
        for N in N_fixed_log:
            # 1) STRIDE (NRPT-GHMC, R=4, L=5, n_inner=1, a=2.0, b=500)
            slug = f"{tier}_log_STRIDE_NRPT_N{N}_T{T_fixed}"
            missing = [s for s in seeds if not is_complete([ft_dir / f"{slug}_seed{s}.json", ft_dir / f"{slug}_seed{s}.npz"])]
            if missing:
                log(f"  [Fixed-T {tier} Log] STRIDE (NRPT-GHMC) N={N} T={T_fixed} seeds={missing}")
                cfg = TheophPTEFPConfig(
                    n_cold=N, n_rungs=4, tau_min=0.0, n_iters=T_fixed, l_lf=5, n_inner=1,
                    gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                    adapt_sigma=True, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                    z_floor=1e-4, gain_c=2.0, gain_beta=1.0, gain_b=scaled_gain_b(T_fixed),
                )
                want_5w = (tier == "bateman") and (N == 1)
                fn_s = make_theoph_pt_efp_single_fn(
                    model, d_blend, cfg, checkpoints=(T_fixed,),
                    return_ensemble_windows=want_5w, short_window=short_win,
                )
                batched = jax.jit(jax.vmap(fn_s))
                keys = make_theoph_seed_keys_pt(1000 + (0 if tier == "bateman" else 500) + N, missing)
                out, elapsed_g = _compile_and_time(batched, keys, ready_key="log_z_bar_final")
                gpu_wall_per_seed = elapsed_g / float(len(missing))

                lz_bar = np.asarray(out["log_z_bar_final"], dtype=np.float64)
                lz_fin = np.asarray(out["log_z_final"], dtype=np.float64)
                ms_bar = theoph_evaluate_tilt_metrics_batched(lz_bar, ref, pre)
                ms_fin = theoph_evaluate_tilt_metrics_batched(lz_fin, ref, pre)

                for i, s in enumerate(missing):
                    mb = ms_bar[i]
                    mf = ms_fin[i]
                    rec = {
                        "tier": tier, "score": "log", "method": "STRIDE", "raw_method": "EFP-NRPT-GHMC",
                        "N": int(N), "T": int(T_fixed), "seed": int(s),
                        "gain_a": 2.0, "gain_b": scaled_gain_b(T_fixed),
                        "V_exact": float(mb["V"]), "G": float(mb["G"]), "G_bar": float(mb["G_bar"]),
                        "S": float(mb["S"]), "kl_fwd": float(mb["kl_fwd"]), "kl_rev": float(mb["kl_rev"]),
                        "J_gap": float(mb["J_gap"]), "W1_ka": float(mb["W1_ka"]),
                        "tilt_mass_A": float(mb["tilt_mass_A"]), "cov_90": float(mb["cov_90"]),
                        "V_final": float(mf["V"]), "G_final": float(mf["G"]),
                        "acc_cold_tail": float(out["acc_cold_tail"][i]),
                        "min_swap_tail": float(out["min_swap_tail"][i]),
                        "round_trips_tail": int(out["round_trips_tail"][i]),
                        "failed": bool(out["failed"][i]),
                        "wall_clock_s": float(gpu_wall_per_seed),
                        "source": "job1_theoph",
                    }
                    arrs: Dict[str, Any] = {
                        "log_z_bar": lz_bar[i],
                        "log_z_final": lz_fin[i],
                        "taus_frozen": np.asarray(out["taus_frozen"][i], dtype=np.float64),
                        "omega_frozen": np.asarray(out["omega_frozen"][i], dtype=np.float64),
                        "eps_frozen": np.asarray(out["eps_frozen"][i], dtype=np.float64),
                    }
                    if want_5w:
                        arrs["theta_cold_last"] = np.asarray(out["theta_cold_last"][i], dtype=np.float64)
                        arrs["theta_cold_short"] = np.asarray(out["theta_cold_short"][i], dtype=np.float64)
                        arrs["theta_cold_tail"] = np.asarray(out["theta_cold_tail"][i], dtype=np.float64)
                    _save_per_seed_record(ft_dir, slug, s, rec, arrs)

                    # Full-dataset 5-way comparison on Bateman Log N=1 (all seeds!)
                    if want_5w:
                        fw_path = fiveway_dir / f"five_way_full_N1_seed{s}.json"
                        if not fw_path.exists():
                            C_grid = np.asarray(pre["C_grid"], dtype=np.float64)
                            w_zfin = _grid_weights_from_log_z(lz_fin[i], pre, lam)
                            w_zbar = _grid_weights_from_log_z(lz_bar[i], pre, lam)
                            ev_zfin = eval_continuous_predictive_from_conc(C_grid, y_all, sigma_obs, weights=w_zfin)
                            ev_zbar = eval_continuous_predictive_from_conc(C_grid, y_all, sigma_obs, weights=w_zbar)
                            th_last = arrs["theta_cold_last"].reshape(-1, 3)
                            th_short = arrs["theta_cold_short"].reshape(-1, 3)
                            th_tail = arrs["theta_cold_tail"].reshape(-1, 3)
                            c_last = np.asarray(jax.vmap(model.predict_conc)(jnp.asarray(th_last)), dtype=np.float64)
                            c_short = np.asarray(jax.vmap(model.predict_conc)(jnp.asarray(th_short)), dtype=np.float64)
                            c_tail = np.asarray(jax.vmap(model.predict_conc)(jnp.asarray(th_tail)), dtype=np.float64)
                            ev_last = eval_continuous_predictive_from_conc(c_last, y_all, sigma_obs)
                            ev_short = eval_continuous_predictive_from_conc(c_short, y_all, sigma_obs)
                            ev_tail = eval_continuous_predictive_from_conc(c_tail, y_all, sigma_obs)
                            fw_list = []
                            for est_name, ev_d, q_m in [
                                ("Q_z_final", ev_zfin, mf),
                                ("Q_z_bar", ev_zbar, mb),
                                ("ens_last_iter", ev_last, None),
                                ("ens_short_500", ev_short, None),
                                ("ens_tail_last_third", ev_tail, None),
                            ]:
                                row_fw = {
                                    "seed": int(s), "estimator": est_name,
                                    "nll": ev_d["nll"], "pit_ece": ev_d["pit_ece"],
                                    "cov80": ev_d["cov80"], "cov90": ev_d["cov90"],
                                    "V_exact": float(q_m["V"]) if q_m else float("nan"),
                                    "G_exact": float(q_m["G"]) if q_m else float("nan"),
                                    "kl_fwd": float(q_m["kl_fwd"]) if q_m else float("nan"),
                                    "kl_rev": float(q_m["kl_rev"]) if q_m else float("nan"),
                                    "J_gap": float(q_m["J_gap"]) if q_m else float("nan"),
                                }
                                fw_list.append(row_fw)
                            atomic_save_json(fw_path, fw_list)
                del out

            for s in seeds:
                ft_rows.append(load_json(ft_dir / f"{slug}_seed{s}.json"))
                fw_p = fiveway_dir / f"five_way_full_N1_seed{s}.json"
                if tier == "bateman" and N == 1 and fw_p.exists():
                    fiveway_rows.extend(load_json(fw_p))

            # 2) PP-MCMC (2026-HMC-MEADS)
            slug_pp = f"{tier}_log_PPMCMC_N{N}_T{T_fixed}"
            missing_pp = [s for s in seeds if not is_complete([ft_dir / f"{slug_pp}_seed{s}.json"])]
            if missing_pp:
                log(f"  [Fixed-T {tier} Log] PP-MCMC N={N} T={T_fixed} seeds={missing_pp}")
                th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_theoph(2000 + N, missing_pp, N, model)
                pp_fn = get_batched_mc2026_runner_theoph(model, N, T_fixed, warmup_iters=mc_warmup)
                out_pp, elapsed_pp = _compile_and_time(pp_fn, th_b, kl_b, ready_key="theta_final")
                gpu_w = elapsed_pp / float(len(missing_pp))
                clouds = _extract_trailing_cloud(np.asarray(out_pp["theta_hist"], dtype=np.float64), T_fixed)
                lz_cl = _extract_trailing_log_z(np.asarray(out_pp["log_mu_hist"], dtype=np.float64), T_fixed)
                ms_cl = theoph_evaluate_cloud_metrics_batched(clouds, lz_cl, ref, pre, model)
                for i, s in enumerate(missing_pp):
                    mc = ms_cl[i]
                    rec = {
                        "tier": tier, "score": "log", "method": "PP-MCMC", "raw_method": "2026-HMC-MEADS",
                        "N": int(N), "T": int(T_fixed), "seed": int(s),
                        "V_exact": float(mc["V"]), "G": float(mc["G"]), "G_bar": float(mc["G_bar"]),
                        "S": float(mc["S"]), "kl_fwd": float(mc["kl_fwd"]), "kl_rev": float(mc["kl_rev"]),
                        "J_gap": float(mc["J_gap"]), "W1_ka": float(mc["W1_ka"]),
                        "tilt_mass_A": float(mc["tilt_mass_A"]), "cov_90": float(mc["cov_90"]),
                        "failed": bool(out_pp["failed"][i]),
                        "wall_clock_s": float(gpu_w), "source": "job1_theoph",
                    }
                    arrs_pp = {"log_z_cloud": lz_cl[i], "cloud_draws": clouds[i, : min(2500, clouds.shape[1])]}
                    _save_per_seed_record(ft_dir, slug_pp, s, rec, arrs_pp)
                del out_pp
            for s in seeds:
                ft_rows.append(load_json(ft_dir / f"{slug_pp}_seed{s}.json"))

            # 3) MFLD (WGF)
            slug_mf = f"{tier}_log_MFLD_N{N}_T{T_fixed}"
            missing_mf = [s for s in seeds if not is_complete([ft_dir / f"{slug_mf}_seed{s}.json"])]
            if missing_mf:
                log(f"  [Fixed-T {tier} Log] MFLD N={N} T={T_fixed} seeds={missing_mf}")
                th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(3000 + N, missing_mf, N, model)
                mf_fn = get_batched_recursion_runner_theoph(model, N, T_fixed, kernel_type="ula", gain_type="wgf")
                out_mf, elapsed_mf = _compile_and_time(
                    mf_fn, th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                    jnp.float64(2.0), jnp.float64(scaled_gain_b(T_fixed)), jnp.float64(1.0),
                    jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1),
                    ready_key="theta_final",
                )
                gpu_w = elapsed_mf / float(len(missing_mf))
                clouds = _extract_trailing_cloud(np.asarray(out_mf["theta_hist"], dtype=np.float64), T_fixed)
                lz_cl = _extract_trailing_log_z(np.asarray(out_mf["log_mu_hist"], dtype=np.float64), T_fixed)
                ms_cl = theoph_evaluate_cloud_metrics_batched(clouds, lz_cl, ref, pre, model)
                for i, s in enumerate(missing_mf):
                    mc = ms_cl[i]
                    rec = {
                        "tier": tier, "score": "log", "method": "MFLD", "raw_method": "WGF",
                        "N": int(N), "T": int(T_fixed), "seed": int(s), "ula_h": LOG_ULA_H,
                        "V_exact": float(mc["V"]), "G": float(mc["G"]), "G_bar": float(mc["G_bar"]),
                        "S": float(mc["S"]), "kl_fwd": float(mc["kl_fwd"]), "kl_rev": float(mc["kl_rev"]),
                        "J_gap": float(mc["J_gap"]), "W1_ka": float(mc["W1_ka"]),
                        "tilt_mass_A": float(mc["tilt_mass_A"]), "cov_90": float(mc["cov_90"]),
                        "failed": bool(out_mf["failed"][i]),
                        "wall_clock_s": float(gpu_w), "source": "job1_theoph",
                    }
                    _save_per_seed_record(
                        ft_dir, slug_mf, s, rec,
                        {"log_z_cloud": lz_cl[i], "cloud_draws": clouds[i, : min(2500, clouds.shape[1])]},
                    )
                del out_mf
            for s in seeds:
                ft_rows.append(load_json(ft_dir / f"{slug_mf}_seed{s}.json"))

            # 4) STRIDE (ULA) for matched-kernel comparison vs MFLD
            if N in N_fixed_ula:
                slug_u = f"{tier}_log_STRIDE_ULA_N{N}_T{T_fixed}"
                missing_u = [s for s in seeds if not is_complete([ft_dir / f"{slug_u}_seed{s}.json"])]
                if missing_u:
                    log(f"  [Fixed-T {tier} Log] STRIDE (ULA) N={N} T={T_fixed} seeds={missing_u}")
                    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(4000 + N, missing_u, N, model)
                    u_fn = get_batched_recursion_runner_theoph(model, N, T_fixed, kernel_type="ula", gain_type="efp")
                    gb = scaled_gain_b(T_fixed)
                    out_u, elapsed_u = _compile_and_time(
                        u_fn, th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                        jnp.float64(2.0), jnp.float64(gb), jnp.float64(1.0),
                        jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1),
                        ready_key="log_z_final",
                    )
                    gpu_w = elapsed_u / float(len(missing_u))
                    lzh = np.asarray(out_u["log_z_hist"], dtype=np.float64)
                    t0_pr = (2 * T_fixed) // 3
                    lz_pr_u = logsumexp(lzh[:, t0_pr:, :], axis=1) - math.log(float(T_fixed - t0_pr))
                    ms_u = theoph_evaluate_tilt_metrics_batched(lz_pr_u, ref, pre)
                    for i, s in enumerate(missing_u):
                        mu = ms_u[i]
                        rec = {
                            "tier": tier, "score": "log", "method": "STRIDE-ULA", "raw_method": "EFP-ULA",
                            "N": int(N), "T": int(T_fixed), "seed": int(s), "ula_h": LOG_ULA_H,
                            "gain_a": 2.0, "gain_b": gb,
                            "V_exact": float(mu["V"]), "G": float(mu["G"]), "G_bar": float(mu["G_bar"]),
                            "S": float(mu["S"]), "kl_fwd": float(mu["kl_fwd"]), "kl_rev": float(mu["kl_rev"]),
                            "J_gap": float(mu["J_gap"]), "W1_ka": float(mu["W1_ka"]),
                            "tilt_mass_A": float(mu["tilt_mass_A"]), "cov_90": float(mu["cov_90"]),
                            "failed": bool(out_u["failed"][i]),
                            "wall_clock_s": float(gpu_w), "source": "job1_theoph",
                        }
                        _save_per_seed_record(
                            ft_dir, slug_u, s, rec,
                            {
                                "log_z_bar": lz_pr_u[i],
                                "log_z_final": np.asarray(out_u["log_z_final"][i], dtype=np.float64),
                            },
                        )
                    del out_u
                for s in seeds:
                    ft_rows.append(load_json(ft_dir / f"{slug_u}_seed{s}.json"))

        # ---- 2B. Fixed-Budget NT = 64k (Bateman Log) ----
        if tier == "bateman":
            for N in N_budget_log:
                T_b = NT_budget // N
                gb_b = scaled_gain_b(T_b)
                # STRIDE (NRPT-GHMC)
                slug = f"bateman_log_fb_STRIDE_N{N}_T{T_b}"
                miss = [s for s in seeds if not is_complete([fb_dir / f"{slug}_seed{s}.json"])]
                if miss:
                    log(f"  [Fixed-Budget NT={NT_budget} Log] STRIDE N={N} T={T_b} b={gb_b:.1f} seeds={miss}")
                    cfg = TheophPTEFPConfig(
                        n_cold=N, n_rungs=4, tau_min=0.0, n_iters=T_b, l_lf=5, n_inner=1,
                        gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                        adapt_sigma=True, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                        z_floor=1e-4, gain_c=2.0, gain_beta=1.0, gain_b=gb_b,
                    )
                    fn_s = make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=(T_b,))
                    batched = jax.jit(jax.vmap(fn_s))
                    keys = make_theoph_seed_keys_pt(5000 + N, miss)
                    out, elapsed_g = _compile_and_time(batched, keys, ready_key="log_z_bar_final")
                    gpu_w = elapsed_g / float(len(miss))
                    lz_b = np.asarray(out["log_z_bar_final"], dtype=np.float64)
                    ms_b = theoph_evaluate_tilt_metrics_batched(lz_b, ref, pre)
                    for i, s in enumerate(miss):
                        m = ms_b[i]
                        rec = {
                            "tier": "bateman", "score": "log", "budget_B": int(NT_budget),
                            "method": "STRIDE", "raw_method": "EFP-NRPT-GHMC",
                            "N": int(N), "T": int(T_b), "gain_a": 2.0, "gain_b": gb_b, "seed": int(s),
                            "V_exact": float(m["V"]), "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                            "S": float(m["S"]), "kl_fwd": float(m["kl_fwd"]), "kl_rev": float(m["kl_rev"]),
                            "J_gap": float(m["J_gap"]), "wall_clock_s": float(gpu_w),
                        }
                        _save_per_seed_record(
                            fb_dir, slug, s, rec,
                            {
                                "log_z_bar": lz_b[i],
                                "log_z_final": np.asarray(out["log_z_final"][i], dtype=np.float64),
                                "taus_frozen": np.asarray(out["taus_frozen"][i], dtype=np.float64),
                            },
                        )
                    del out
                for s in seeds:
                    fb_rows.append(load_json(fb_dir / f"{slug}_seed{s}.json"))

                # PP-MCMC
                slug_pp = f"bateman_log_fb_PPMCMC_N{N}_T{T_b}"
                miss_pp = [s for s in seeds if not is_complete([fb_dir / f"{slug_pp}_seed{s}.json"])]
                if miss_pp:
                    log(f"  [Fixed-Budget NT={NT_budget} Log] PP-MCMC N={N} T={T_b} seeds={miss_pp}")
                    th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_theoph(5100 + N, miss_pp, N, model)
                    pp_fn = get_batched_mc2026_runner_theoph(model, N, T_b, warmup_iters=min(mc_warmup, max(20, T_b // 2)))
                    out_pp, elapsed_pp = _compile_and_time(pp_fn, th_b, kl_b, ready_key="theta_final")
                    gpu_w = elapsed_pp / float(len(miss_pp))
                    clouds = _extract_trailing_cloud(np.asarray(out_pp["theta_hist"], dtype=np.float64), T_b)
                    lz_cl = _extract_trailing_log_z(np.asarray(out_pp["log_mu_hist"], dtype=np.float64), T_b)
                    ms_cl = theoph_evaluate_cloud_metrics_batched(clouds, lz_cl, ref, pre, model)
                    for i, s in enumerate(miss_pp):
                        m = ms_cl[i]
                        rec = {
                            "tier": "bateman", "score": "log", "budget_B": int(NT_budget),
                            "method": "PP-MCMC", "raw_method": "2026-HMC-MEADS",
                            "N": int(N), "T": int(T_b), "gain_a": 2.0, "gain_b": gb_b, "seed": int(s),
                            "V_exact": float(m["V"]), "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                            "S": float(m["S"]), "kl_fwd": float(m["kl_fwd"]), "kl_rev": float(m["kl_rev"]),
                            "J_gap": float(m["J_gap"]), "wall_clock_s": float(gpu_w),
                        }
                        _save_per_seed_record(
                            fb_dir, slug_pp, s, rec,
                            {"log_z_cloud": lz_cl[i], "cloud_draws": clouds[i, : min(2500, clouds.shape[1])]},
                        )
                    del out_pp
                for s in seeds:
                    fb_rows.append(load_json(fb_dir / f"{slug_pp}_seed{s}.json"))

                # MFLD
                slug_mf = f"bateman_log_fb_MFLD_N{N}_T{T_b}"
                miss_mf = [s for s in seeds if not is_complete([fb_dir / f"{slug_mf}_seed{s}.json"])]
                if miss_mf:
                    log(f"  [Fixed-Budget NT={NT_budget} Log] MFLD N={N} T={T_b} seeds={miss_mf}")
                    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(5200 + N, miss_mf, N, model)
                    mf_fn = get_batched_recursion_runner_theoph(model, N, T_b, kernel_type="ula", gain_type="wgf")
                    out_mf, elapsed_mf = _compile_and_time(
                        mf_fn, th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                        jnp.float64(2.0), jnp.float64(gb_b), jnp.float64(1.0),
                        jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1),
                        ready_key="theta_final",
                    )
                    gpu_w = elapsed_mf / float(len(miss_mf))
                    clouds = _extract_trailing_cloud(np.asarray(out_mf["theta_hist"], dtype=np.float64), T_b)
                    lz_cl = _extract_trailing_log_z(np.asarray(out_mf["log_mu_hist"], dtype=np.float64), T_b)
                    ms_cl = theoph_evaluate_cloud_metrics_batched(clouds, lz_cl, ref, pre, model)
                    for i, s in enumerate(miss_mf):
                        m = ms_cl[i]
                        rec = {
                            "tier": "bateman", "score": "log", "budget_B": int(NT_budget),
                            "method": "MFLD", "raw_method": "WGF",
                            "N": int(N), "T": int(T_b), "gain_a": 2.0, "gain_b": gb_b, "seed": int(s),
                            "V_exact": float(m["V"]), "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                            "S": float(m["S"]), "kl_fwd": float(m["kl_fwd"]), "kl_rev": float(m["kl_rev"]),
                            "J_gap": float(m["J_gap"]), "wall_clock_s": float(gpu_w),
                        }
                        _save_per_seed_record(
                            fb_dir, slug_mf, s, rec,
                            {"log_z_cloud": lz_cl[i], "cloud_draws": clouds[i, : min(2500, clouds.shape[1])]},
                        )
                    del out_mf
                for s in seeds:
                    fb_rows.append(load_json(fb_dir / f"{slug_mf}_seed{s}.json"))

            # ---- 2C. Dense Checkpoints t in [10, 20k] + MC Dual Certifier (Fig. 1c & Fig. 2a) ----
            cert_fn = None
            for N in N_dense:
                slug_d = f"dense_STRIDE_N{N}_T{T_fixed}"
                miss_d = [s for s in seeds if not is_complete([dense_dir / f"{slug_d}_seed{s}.json"])]
                if miss_d:
                    log(f"  [Dense Ckpts Bateman Log] STRIDE N={N} T={T_fixed} seeds={miss_d}")
                    cfg = TheophPTEFPConfig(
                        n_cold=N, n_rungs=4, tau_min=0.0, n_iters=T_fixed, l_lf=5, n_inner=1,
                        gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                        adapt_sigma=True, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                        z_floor=1e-4, gain_c=2.0, gain_beta=1.0, gain_b=scaled_gain_b(T_fixed),
                    )
                    fn_s = make_theoph_pt_efp_single_fn(
                        model, d_blend, cfg, checkpoints=dense_ckpts, return_online_mu=True
                    )
                    batched = jax.jit(jax.vmap(fn_s))
                    keys = make_theoph_seed_keys_pt(7000 + N, miss_d)
                    out, elapsed_d = _compile_and_time(batched, keys, ready_key="log_z_pr_ckpts")
                    gpu_w_total = elapsed_d / float(len(miss_d))

                    lz_pr = np.asarray(out["log_z_pr_ckpts"], dtype=np.float64)       # (S, C, n)
                    lz_raw = np.asarray(out["log_z_raw_ckpts"], dtype=np.float64)
                    lz_lag = np.asarray(out["log_z_lag_ckpts"], dtype=np.float64)
                    lmu_inst = np.asarray(out["log_mu_inst_ckpts"], dtype=np.float64)
                    lmu_pr = np.asarray(out["log_mu_pr_ckpts"], dtype=np.float64)
                    lmu_A = np.asarray(out["log_mu_pr_A_ckpts"], dtype=np.float64)
                    lmu_B = np.asarray(out["log_mu_pr_B_ckpts"], dtype=np.float64)
                    th_ck = np.asarray(out["theta_cold_ckpts"], dtype=np.float64)
                    failed_arr = np.asarray(out["failed"], dtype=bool)
                    del out

                    S_c, C_c, n_o = lz_pr.shape
                    ms_pr = theoph_evaluate_tilt_metrics_batched(lz_pr.reshape(S_c * C_c, n_o), ref, pre)
                    ms_raw = theoph_evaluate_tilt_metrics_batched(lz_raw.reshape(S_c * C_c, n_o), ref, pre)
                    ms_lag = theoph_evaluate_tilt_metrics_batched(lz_lag.reshape(S_c * C_c, n_o), ref, pre)

                    # Run MC dual certifier on N in {1, 32} (and smoke N_dense) at cert_ckpts
                    cert_N_set = set(N_dense) if smoke else {1, 32}
                    cert_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
                    if N in cert_N_set:
                        if cert_fn is None:
                            cert_fn = make_nrpt_dual_certifier(
                                model, d_blend, n_ladders=cert_ladders, n_rungs=4,
                                n_warmup=cert_warmup, n_keep=cert_keep,
                            )
                        ck_indices = [ci for ci, c in enumerate(dense_ckpts) if c in cert_ckpts]
                        for si, s in enumerate(miss_d):
                            for ci in ck_indices:
                                k_c = jr.PRNGKey(550_000 + N * 10_000 + s * 100 + ci)
                                pan = np.asarray(cert_fn(jnp.asarray(lz_pr[si, ci], dtype=jnp.float64), k_c), dtype=np.float64)
                                cert_map[(si, ci)] = _two_panel_gap(pan[0], pan[1], lz_pr[si, ci], lam)

                    for si, s in enumerate(miss_d):
                        seed_records = []
                        for ci, ck in enumerate(dense_ckpts):
                            mp = ms_pr[si * C_c + ci]
                            mr = ms_raw[si * C_c + ci]
                            ml = ms_lag[si * C_c + ci]
                            g_inst = lam * bregman_div_from_log_np(lmu_inst[si, ci], lz_pr[si, ci])
                            g_inst_raw = lam * bregman_div_from_log_np(lmu_inst[si, ci], lz_raw[si, ci])
                            g_tr_plug, g_tr_split = _two_panel_gap(lmu_A[si, ci], lmu_B[si, ci], lz_pr[si, ci], lam)
                            g_lag = lam * bregman_div_from_log_np(lmu_pr[si, ci], lz_lag[si, ci])
                            g_cp, g_cs = cert_map.get((si, ci), (float("nan"), float("nan")))
                            seed_records.append({
                                "tier": "bateman", "method": "EFP-NRPT-GHMC", "N": int(N), "seed": int(s),
                                "checkpoint": int(ck), "wall_s": float(gpu_w_total * (float(ck) / float(T_fixed))),
                                "V": float(mp["V"]), "V_raw": float(mr["V"]),
                                "nll_in_sample_z": float(-np.mean(lz_pr[si, ci])),
                                "failed": bool(failed_arr[si]),
                                "G_exact": float(mp["G"]), "G_bar": float(mp["G_bar"]),
                                "J_gap": float(mp["J_gap"]), "kl_fwd": float(mp["kl_fwd"]),
                                "kl_rev": float(mp["kl_rev"]), "S_exact": float(mp["S"]),
                                "G_raw": float(mr["G"]), "J_gap_raw": float(mr["J_gap"]),
                                "kl_fwd_raw": float(mr["kl_fwd"]), "kl_rev_raw": float(mr["kl_rev"]),
                                "S_raw": float(mr["S"]),
                                "G_cert_plug": g_cp, "G_cert_split": g_cs,
                                "G_online_inst": float(g_inst), "G_online_inst_raw": float(g_inst_raw),
                                "G_online_trail": float(g_tr_plug), "G_online_trail_split": float(g_tr_split),
                                "G_exact_lag": float(ml["G"]), "G_online_lag": float(g_lag),
                            })
                        atomic_save_json(dense_dir / f"{slug_d}_seed{s}.json", seed_records)
                        atomic_save_npz(
                            dense_dir / f"{slug_d}_seed{s}.npz",
                            checkpoints=np.asarray(dense_ckpts, dtype=np.int64),
                            log_z_pr_ckpts=lz_pr[si],
                            log_z_raw_ckpts=lz_raw[si],
                            log_z_lag_ckpts=lz_lag[si],
                            log_mu_inst_ckpts=lmu_inst[si],
                            log_mu_pr_ckpts=lmu_pr[si],
                            theta_cold_ckpts=th_ck[si],
                        )

                for s in seeds:
                    recs = load_json(dense_dir / f"{slug_d}_seed{s}.json")
                    dense_rows.extend(recs)
                    if N in (set(N_dense) if smoke else {1, 32}):
                        gap_est_rows.extend(recs)

                # Baselines at dense checkpoints for N >= 4 (Fig. 1c collapse!)
                if N >= 4:
                    for b_tag, raw_m in (("PPMCMC", "2026-HMC-MEADS"), ("MFLD", "WGF")):
                        slug_db = f"dense_{b_tag}_N{N}_T{T_fixed}"
                        miss_db = [s for s in seeds if not is_complete([dense_dir / f"{slug_db}_seed{s}.json"])]
                        if miss_db:
                            log(f"  [Dense Ckpts Bateman Log] {b_tag} N={N} T={T_fixed} seeds={miss_db}")
                            if b_tag == "PPMCMC":
                                th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_theoph(7100 + N, miss_db, N, model)
                                fn_b = get_batched_mc2026_runner_theoph(model, N, T_fixed, warmup_iters=mc_warmup)
                                out_b, elapsed_db = _compile_and_time(fn_b, th_b, kl_b, ready_key="theta_final")
                            else:
                                th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(7200 + N, miss_db, N, model)
                                fn_b = get_batched_recursion_runner_theoph(model, N, T_fixed, kernel_type="ula", gain_type="wgf")
                                gb = scaled_gain_b(T_fixed)
                                out_b, elapsed_db = _compile_and_time(
                                    fn_b, th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                                    jnp.float64(2.0), jnp.float64(gb), jnp.float64(1.0),
                                    jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1),
                                    ready_key="theta_final",
                                )
                            gpu_w_tot = elapsed_db / float(len(miss_db))
                            th_h = np.asarray(out_b["theta_hist"], dtype=np.float64)
                            lmu_h = np.asarray(out_b["log_mu_hist"], dtype=np.float64)
                            failed_b = np.asarray(out_b["failed"], dtype=bool)
                            del out_b

                            per_seed_recs: Dict[int, List[Dict[str, Any]]] = {s: [] for s in miss_db}
                            lz_ck_list = []
                            for ck in dense_ckpts:
                                lz_ck = _extract_trailing_log_z(lmu_h, ck)
                                lz_ck_list.append(lz_ck)
                                for si, s in enumerate(miss_db):
                                    v_ck = float(bregman_div_from_log_np(lz_ck[si], ref["log_z_star"]))
                                    per_seed_recs[s].append({
                                        "tier": "bateman", "method": raw_m, "N": int(N), "seed": int(s),
                                        "checkpoint": int(ck), "wall_s": float(gpu_w_tot * (float(ck) / float(T_fixed))),
                                        "V": v_ck, "V_raw": v_ck,
                                        "nll_in_sample_z": float(-np.mean(lz_ck[si])),
                                        "failed": bool(failed_b[si]),
                                    })
                            lz_ck_arr = np.stack(lz_ck_list, axis=1)  # (S, C, n)
                            cl_final = _extract_trailing_cloud(th_h, T_fixed, max_pts=2500)
                            for si, s in enumerate(miss_db):
                                atomic_save_json(dense_dir / f"{slug_db}_seed{s}.json", per_seed_recs[s])
                                atomic_save_npz(
                                    dense_dir / f"{slug_db}_seed{s}.npz",
                                    checkpoints=np.asarray(dense_ckpts, dtype=np.int64),
                                    log_z_ckpts=lz_ck_arr[si],
                                    cloud_draws=cl_final[si],
                                )
                        for s in seeds:
                            dense_rows.extend(load_json(dense_dir / f"{slug_db}_seed{s}.json"))

        clear_gpu_ref_cache()
        gc.collect()

    return ft_rows, fb_rows, dense_rows, gap_est_rows, fiveway_rows


# ---------------------------------------------------------------------------
# Section 3: CRPS & MMD Scores (Bateman) — Universal NRPT-GHMC vs PP-MCMC & MFLD
# ---------------------------------------------------------------------------


def run_score_experiments(
    out_dir: Path,
    seeds: List[int],
    smoke: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run CRPS & MMD fixed-T and fixed-budget grids using universal NRPT-GHMC + exact baselines."""
    T_fixed = 60 if smoke else 20_000
    NT_budget = 128 if smoke else 64_000
    N_fixed_sc = [1, 4] if smoke else [1, 4, 8, 16, 32]
    N_budget_sc = [1, 4] if smoke else [1, 4, 8, 32]
    mc_warmup = 20 if smoke else 1_000

    ft_dir = out_dir / "tasks" / "fixed_T_scores"
    fb_dir = out_dir / "tasks" / "fixed_budget_scores"
    h_cache_path = out_dir / "stage0_refs" / "tuned_score_ula_h.json"

    ft_rows: List[Dict[str, Any]] = []
    fb_rows: List[Dict[str, Any]] = []

    model, _, _, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")

    for sc_name in ("crps", "mmd"):
        log(f"\n=== [Score: {sc_name.upper()} / bateman] Building score & 3D GL reference ===")
        score = make_theoph_score(model, sc_name)
        ref_s, pre_s = build_or_load_theoph_score_reference(score, grid="gl", data_dir=DATA_DIR, pre=pre)
        d_blend_s = build_theoph_score_diag_precond(score)["d_blend"]

        # Batch ALL missing STRIDE tilts across (ft, fb) into one GPU grid-eval pass per score
        pending_tilts: List[Dict[str, Any]] = []
        regimes_spec = [
            ("ft", ft_dir, N_fixed_sc, lambda _n: T_fixed, ft_rows, 8000),
            ("fb", fb_dir, N_budget_sc, lambda n: NT_budget // n, fb_rows, 9000),
        ]

        for regime, task_dir, N_list, T_for_N, _target_rows, seed_offset in regimes_spec:
            for N in N_list:
                T_run = int(T_for_N(N))
                gb = scaled_gain_b(T_run)
                slug = f"bateman_{sc_name}_{regime}_STRIDE_NRPT_N{N}_T{T_run}"
                miss = [s for s in seeds if not is_complete([task_dir / f"{slug}_seed{s}.json"])]
                if miss:
                    log(f"  [{regime} {sc_name.upper()}] STRIDE (NRPT-GHMC) N={N} T={T_run} b={gb:.1f} seeds={miss}")
                    cfg = TheophPTEFPConfig(
                        n_cold=N, n_rungs=4, tau_min=0.0, n_iters=T_run, l_lf=5, n_inner=1,
                        gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                        adapt_sigma=True, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                        gain_c=2.0, gain_beta=1.0, gain_b=gb,
                    )
                    fn_s = make_theoph_score_pt_efp_single_fn(score, d_blend_s, cfg)
                    batched = jax.jit(jax.vmap(fn_s))
                    keys = make_theoph_seed_keys_pt(seed_offset + (100 if sc_name == "crps" else 200) + N, miss)
                    out, elapsed_s = _compile_and_time(batched, keys, ready_key="z_bar_final")
                    gpu_w = elapsed_s / float(len(miss))
                    zb = np.asarray(out["z_bar_final"], dtype=np.float64)
                    zf = np.asarray(out["z_final"], dtype=np.float64)
                    for i, s in enumerate(miss):
                        pending_tilts.append({
                            "task_dir": task_dir, "slug": slug, "regime": regime,
                            "N": int(N), "T_run": int(T_run), "gb": float(gb), "seed": int(s),
                            "z_bar": zb[i], "z_final": zf[i], "gpu_w": float(gpu_w),
                            "taus_frozen": np.asarray(out["taus_frozen"][i], dtype=np.float64),
                            "omega_frozen": np.asarray(out["omega_frozen"][i], dtype=np.float64),
                            "eps_frozen": np.asarray(out["eps_frozen"][i], dtype=np.float64),
                            "acc_cold_tail": float(out["acc_cold_tail"][i]),
                            "min_swap_tail": float(out["min_swap_tail"][i]),
                            "round_trips_tail": int(out["round_trips_tail"][i]),
                            "failed": bool(out["failed"][i]),
                        })
                    del out

        if pending_tilts:
            log(f"  [{sc_name.upper()}] Batch-evaluating {len(pending_tilts)} STRIDE tilts on exact 3D GL grid...")
            z_stack = np.stack([p["z_bar"] for p in pending_tilts], axis=0)
            ms_all = evaluate_score_tilts_batched(z_stack, score, ref_s, pre_s)
            for p, m in zip(pending_tilts, ms_all):
                rec = {
                    "tier": "bateman", "score": sc_name,
                    "method": "STRIDE", "raw_method": "EFP-NRPT-GHMC",
                    "N": p["N"], "T": p["T_run"], "gain_a": 2.0, "gain_b": p["gb"], "seed": p["seed"],
                    "V_exact": float(m["V_exact"]), "V_surr": float(m["V_surr"]),
                    "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                    "S": float(m["S_exact"]), "kl_fwd": float(m["kl_fwd"]),
                    "kl_rev": float(m["kl_rev"]), "J_gap": float(m["J_gap"]),
                    "W1_ka": float(m["W1_ka"]), "tilt_mass_A": float(m["tilt_mass_A"]),
                    "cov_90": float(m["cov_90"]),
                    "acc_cold_tail": p["acc_cold_tail"],
                    "min_swap_tail": p["min_swap_tail"],
                    "round_trips_tail": p["round_trips_tail"],
                    "failed": p["failed"],
                    "wall_clock_s": p["gpu_w"], "source": "job1_theoph",
                }
                if p["regime"] == "fb":
                    rec["budget_B"] = int(NT_budget)
                _save_per_seed_record(
                    p["task_dir"], p["slug"], p["seed"], rec,
                    {
                        "z_bar": p["z_bar"],
                        "z_final": p["z_final"],
                        "taus_frozen": p["taus_frozen"],
                        "omega_frozen": p["omega_frozen"],
                        "eps_frozen": p["eps_frozen"],
                    },
                )
            pending_tilts.clear()

        for regime, task_dir, N_list, T_for_N, target_rows, seed_offset in regimes_spec:
            for N in N_list:
                T_run = int(T_for_N(N))
                gb = scaled_gain_b(T_run)
                slug = f"bateman_{sc_name}_{regime}_STRIDE_NRPT_N{N}_T{T_run}"
                for s in seeds:
                    target_rows.append(load_json(task_dir / f"{slug}_seed{s}.json"))

                # 2) PP-MCMC (2026-HMC-MEADS, exact pairwise score)
                slug_pp = f"bateman_{sc_name}_{regime}_PPMCMC_N{N}_T{T_run}"
                miss_pp = [s for s in seeds if not is_complete([task_dir / f"{slug_pp}_seed{s}.json"])]
                if miss_pp:
                    log(f"  [{regime} {sc_name.upper()}] PP-MCMC N={N} T={T_run} seeds={miss_pp}")
                    th_b, _, _, kl_b, _ = prepare_score_seed_batch_inputs(seed_offset + 300 + N, miss_pp, N, score)
                    pp_fn = make_score_mc2026_batched_runner(
                        score, N, T_run, warmup_iters=min(mc_warmup, max(20, T_run // 2))
                    )
                    out_pp, elapsed_pp = _compile_and_time(pp_fn, th_b, kl_b, ready_key="theta_final")
                    gpu_w = elapsed_pp / float(len(miss_pp))
                    clouds = _extract_trailing_cloud(np.asarray(out_pp["theta_hist"], dtype=np.float64), T_run)
                    ms_cl = evaluate_score_clouds_batched(clouds, score, ref_s)
                    for i, s in enumerate(miss_pp):
                        m = ms_cl[i]
                        rec = {
                            "tier": "bateman", "score": sc_name,
                            "method": "PP-MCMC", "raw_method": "2026-HMC-MEADS",
                            "N": int(N), "T": int(T_run), "gain_a": 2.0, "gain_b": gb, "seed": int(s),
                            "V_exact": float(m["V_exact"]), "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                            "S": float(m["S_exact"]), "kl_fwd": float(m["kl_fwd"]),
                            "kl_rev": float(m["kl_rev"]), "J_gap": float(m["J_gap"]),
                            "W1_ka": float(m["W1_ka"]), "cov_90": float(m["cov_90"]),
                            "failed": bool(out_pp["failed"][i]),
                            "wall_clock_s": float(gpu_w), "source": "job1_theoph",
                        }
                        if regime == "fb":
                            rec["budget_B"] = int(NT_budget)
                        _save_per_seed_record(
                            task_dir, slug_pp, s, rec,
                            {"cloud_draws": clouds[i, : min(2500, clouds.shape[1])]},
                        )
                    del out_pp
                for s in seeds:
                    target_rows.append(load_json(task_dir / f"{slug_pp}_seed{s}.json"))

                # 3) MFLD (WGF, exact pairwise score)
                slug_mf = f"bateman_{sc_name}_{regime}_MFLD_N{N}_T{T_run}"
                miss_mf = [s for s in seeds if not is_complete([task_dir / f"{slug_mf}_seed{s}.json"])]
                if miss_mf:
                    h_use = get_or_tune_score_ula_h(score, sc_name, "bateman", N, ref_s, h_cache_path, smoke=smoke)
                    log(f"  [{regime} {sc_name.upper()}] MFLD N={N} T={T_run} h={h_use} seeds={miss_mf}")
                    th_b, _, _, kl_b, init_ev = prepare_score_seed_batch_inputs(seed_offset + 400 + N, miss_mf, N, score)
                    thin = 1 if T_run <= 20_000 else 2
                    mf_fn = make_score_wgf_batched_runner(score, N, T_run, thin=thin)
                    out_mf, elapsed_mf = _compile_and_time(
                        mf_fn, th_b, kl_b, jnp.int64(init_ev), jnp.float64(h_use),
                        ready_key="theta_final",
                    )
                    gpu_w = elapsed_mf / float(len(miss_mf))
                    th_h = np.asarray(out_mf["theta_hist"], dtype=np.float64)
                    clouds = _extract_trailing_cloud(th_h, th_h.shape[1])
                    ms_cl = evaluate_score_clouds_batched(clouds, score, ref_s)
                    for i, s in enumerate(miss_mf):
                        m = ms_cl[i]
                        rec = {
                            "tier": "bateman", "score": sc_name,
                            "method": "MFLD", "raw_method": "WGF",
                            "N": int(N), "T": int(T_run), "gain_a": 2.0, "gain_b": gb, "ula_h": h_use, "seed": int(s),
                            "V_exact": float(m["V_exact"]), "G": float(m["G"]), "G_bar": float(m["G_bar"]),
                            "S": float(m["S_exact"]), "kl_fwd": float(m["kl_fwd"]),
                            "kl_rev": float(m["kl_rev"]), "J_gap": float(m["J_gap"]),
                            "W1_ka": float(m["W1_ka"]), "cov_90": float(m["cov_90"]),
                            "failed": bool(out_mf["failed"][i]),
                            "wall_clock_s": float(gpu_w), "source": "job1_theoph",
                        }
                        if regime == "fb":
                            rec["budget_B"] = int(NT_budget)
                        _save_per_seed_record(
                            task_dir, slug_mf, s, rec,
                            {"cloud_draws": clouds[i, : min(2500, clouds.shape[1])]},
                        )
                    del out_mf
                for s in seeds:
                    target_rows.append(load_json(task_dir / f"{slug_mf}_seed{s}.json"))

        clear_gpu_ref_cache()
        gc.collect()

    clear_gpu_ref_cache()
    gc.collect()
    return ft_rows, fb_rows


# ---------------------------------------------------------------------------
# Section 4: 12-Fold LOSO (Bateman, Log, n=110, lam=sqrt(110)) + HDR / PIT / 5-Way
# ---------------------------------------------------------------------------


def run_loso_experiments(out_dir: Path, seeds: List[int], smoke: bool) -> None:
    """Run 12-fold LOSO across all seeds with exact Q*_{-s}, Tempered Bayes, Two-Stage Gaussian,
    STRIDE (NRPT-GHMC N=1 & N=16), PP-MCMC (N=1), 5-way held-out comparison, exact HDR & PIT.
    """
    log("\n=== [12-Fold LOSO] Running held-out subject evaluation, HDR, PIT, and 5-way comparison ===")
    ds_full = get_theoph_dataset()
    _, _, ref_full, pre_full = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    loso_dir = out_dir / "tasks" / "loso"

    T_loso = 60 if smoke else 20_000
    short_win = 20 if smoke else 500
    mc_warmup = 20 if smoke else 1_000
    folds = [0, 1] if smoke else list(range(12))
    n_hdr_mc = 500 if smoke else 8_000

    theta_grid = np.asarray(pre_full["theta_grid"], dtype=np.float64)
    log_w_prior = np.asarray(pre_full["log_w"], dtype=np.float64)
    dx0, dx1, dx2 = [np.asarray(x, dtype=np.float64) for x in pre_full["gl_dx_1d"]]
    log_gl_dx = (np.log(dx0)[:, None, None] + np.log(dx1)[None, :, None] + np.log(dx2)[None, None, :]).reshape(-1)
    Phi_full = np.asarray(pre_full["Phi"], dtype=np.float64)
    log_Phi_full = np.asarray(pre_full["log_Phi"], dtype=np.float64)
    sigma_obs = float(ds_full["sigma_obs"])
    obs_subj = np.asarray(ds_full["subject_idx"], dtype=np.int64)
    alphas = np.linspace(0.10, 0.95, 18)
    y_grid = np.linspace(-4.0, 20.0, 601)

    # Load or compute exact LOSO z*_{-s}
    loso_zstar_path = DATA_DIR / "ref_theoph_bateman_loso_zstar.npz"
    if loso_zstar_path.exists():
        fold_log_z_star = np.asarray(np.load(loso_zstar_path)["fold_log_z_star"], dtype=np.float64)
    else:
        log("  [LOSO] Solving exact 12-fold z*_{-s} on 3D GL grid...")
        fold_log_z_star = np.zeros((12, 110), dtype=np.float64)
        for fold in range(12):
            tr_m = obs_subj != fold
            pre_f = {"log_w": log_w_prior, "log_Phi": log_Phi_full[:, tr_m], "Phi": Phi_full[:, tr_m]}
            res_f = _solve_theoph_gl_fixed_point(
                pre_f, lam=math.sqrt(110.0), u_init=ref_full["log_z_star"][tr_m], tol=1e-13
            )
            fold_log_z_star[fold] = np.asarray(res_f["log_z_star"], dtype=np.float64)
        atomic_save_npz(loso_zstar_path, fold_log_z_star=fold_log_z_star)

    subj_rows: List[Dict[str, Any]] = []
    fiveway_loso_rows: List[Dict[str, Any]] = []
    hdr_H: Dict[str, List[np.ndarray]] = {
        "Exact Q*": [], "Tempered Bayes": [], "Two-Stage Gaussian": [], "STRIDE (N=1)": [],
    }
    hdr_W: Dict[str, List[np.ndarray]] = {k: [] for k in hdr_H}
    hdr_U: Dict[str, List[np.ndarray]] = {k: [] for k in hdr_H}
    pit_store: Dict[str, List[np.ndarray]] = {
        "Exact_Qstar": [], "Tempered_Bayes": [], "Two-Stage_Gaussian": [],
        "PP-MCMC_(N=16)": [], "STRIDE_(N=1)": [], "STRIDE_(N=16)": [],
    }

    rng_hdr = np.random.default_rng(20261219)
    lam_f = math.sqrt(110.0)

    for fold in folds:
        ds_tr = make_loso_fold_dataset(ds_full, fold)
        model_f = TheophModel(ds_tr, tier="bateman", mode="pointwise")
        d_blend_f = build_theoph_diag_precond(model_f)["d_blend"]
        tr_mask = obs_subj != fold
        Phi_tr = Phi_full[:, tr_mask]
        t_s = np.asarray(ds_full["subject_time"][fold], dtype=np.float64)
        y_s = np.asarray(ds_full["subject_conc"][fold], dtype=np.float64)
        dose_s = float(ds_full["subject_dose"][fold])
        ka_nls_s = float(np.exp(ds_full["theta_nls_bateman"][fold, 0]))
        c_test_grid = predict_bateman_grid_single_subject(theta_grid, t_s, dose_s)

        # Deterministic fold baselines (Exact Q*, Tempered Bayes, Two-Stage Gaussian)
        base_f_path = loso_dir / f"loso_fold{fold}_baselines.npz"
        base_f_json = loso_dir / f"loso_fold{fold}_baselines.json"
        if not is_complete([base_f_path, base_f_json]):
            eta_qs = (lam_f / 110.0) * np.exp(-fold_log_z_star[fold])
            lw_qs = log_w_prior + Phi_tr @ eta_qs
            w_qs = np.exp(lw_qs - logsumexp(lw_qs))

            lw_tb = log_w_prior + (lam_f / 110.0) * np.sum(np.log(np.maximum(Phi_tr, 1e-300)), axis=1)
            w_tb = np.exp(lw_tb - logsumexp(lw_tb))

            # Two-Stage Gaussian on pure Lebesgue GL grid (log_gl_dx, NOT log_w_prior!)
            th_tr = np.asarray(ds_tr["theta_nls_bateman"], dtype=np.float64)
            mu_ts = np.mean(th_tr, axis=0)
            cov_ts = np.cov(th_tr.T, ddof=1)
            d_ts = theta_grid - mu_ts[None, :]
            lw_ts = log_gl_dx - 0.5 * np.sum((d_ts @ np.linalg.inv(cov_ts)) * d_ts, axis=1)
            w_ts = np.exp(lw_ts - logsumexp(lw_ts))

            b_recs = {}
            b_arrs = {}
            for name, w_g in [("Exact Q*", w_qs), ("Tempered Bayes", w_tb), ("Two-Stage Gaussian", w_ts)]:
                ev = eval_continuous_predictive_from_conc(c_test_grid, y_s, sigma_obs, weights=w_g)
                idx_mc = rng_hdr.choice(len(w_g), size=n_hdr_mc, p=w_g)
                H_s, W_s, U_s = compute_exact_hdr_from_conc(c_test_grid[idx_mc], y_s, sigma_obs, y_grid, alphas)
                slug_n = name.replace(" ", "_").replace("*", "star")
                b_recs[name] = {
                    "fold": int(fold), "subject_id": int(fold + 1), "ka_nls": ka_nls_s,
                    "method": name, "nll_mean": ev["nll"], "nll_sd": 0.0,
                    "cov_80": ev["cov80"], "cov_90": ev["cov90"], "pit_ece": ev["pit_ece"],
                }
                b_arrs[f"H_{slug_n}"] = H_s
                b_arrs[f"W_{slug_n}"] = W_s
                b_arrs[f"U_{slug_n}"] = U_s
                b_arrs[f"pit_{slug_n}"] = ev["pits"]
                b_arrs[f"nll_per_obs_{slug_n}"] = ev["nll_per_obs"]
            atomic_save_json(base_f_json, b_recs)
            atomic_save_npz(base_f_path, **b_arrs)

        b_recs = load_json(base_f_json)
        b_npz = np.load(base_f_path)
        for name in ("Exact Q*", "Tempered Bayes", "Two-Stage Gaussian"):
            slug_n = name.replace(" ", "_").replace("*", "star")
            subj_rows.append(b_recs[name])
            hdr_H[name].append(np.asarray(b_npz[f"H_{slug_n}"], dtype=np.float64))
            hdr_W[name].append(np.asarray(b_npz[f"W_{slug_n}"], dtype=np.float64))
            hdr_U[name].append(np.asarray(b_npz[f"U_{slug_n}"], dtype=np.float64))
            pit_store[slug_n].append(np.asarray(b_npz[f"pit_{slug_n}"], dtype=np.float64))

        # Stochastic LOSO solvers across all seeds: STRIDE (N=1, N=16) and PP-MCMC (N=1)
        for N_l in (1, 16) if not smoke else (1,):
            slug_l = f"loso_fold{fold}_STRIDE_N{N_l}_T{T_loso}"
            miss_l = [s for s in seeds if not is_complete([loso_dir / f"{slug_l}_seed{s}.json", loso_dir / f"{slug_l}_seed{s}.npz"])]
            if miss_l:
                log(f"  [LOSO fold {fold + 1:2d}/12] STRIDE N={N_l} T={T_loso} seeds={miss_l}")
                cfg_l = TheophPTEFPConfig(
                    n_cold=N_l, n_rungs=4, tau_min=0.0, n_iters=T_loso, l_lf=5, n_inner=1,
                    gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                    adapt_sigma=True, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                    z_floor=1e-4, gain_c=2.0, gain_beta=1.0, gain_b=scaled_gain_b(T_loso),
                )
                want_5w = (N_l == 1)
                fn_l = make_theoph_pt_efp_single_fn(
                    model_f, d_blend_f, cfg_l, checkpoints=(T_loso,),
                    return_ensemble_windows=want_5w, short_window=short_win,
                )
                out_l = jax.jit(jax.vmap(fn_l))(make_theoph_seed_keys_pt(6000 + fold * 50 + N_l, miss_l))
                jax.block_until_ready(out_l["log_z_bar_final"])
                lzb = np.asarray(out_l["log_z_bar_final"], dtype=np.float64)
                lzf = np.asarray(out_l["log_z_final"], dtype=np.float64)

                for i, s in enumerate(miss_l):
                    eta_b = (lam_f / 110.0) * np.exp(-lzb[i])
                    lw_b = log_w_prior + Phi_tr @ eta_b
                    w_b = np.exp(lw_b - logsumexp(lw_b))
                    ev_b = eval_continuous_predictive_from_conc(c_test_grid, y_s, sigma_obs, weights=w_b)

                    arr_l: Dict[str, Any] = {
                        "log_z_bar": lzb[i], "log_z_final": lzf[i],
                        "pits": ev_b["pits"], "nll_per_obs": ev_b["nll_per_obs"],
                    }
                    rec_l: Dict[str, Any] = {
                        "fold": int(fold), "subject_id": int(fold + 1), "ka_nls": ka_nls_s,
                        "method": f"STRIDE (N={N_l})", "seed": int(s),
                        "nll": ev_b["nll"], "cov_80": ev_b["cov80"], "cov_90": ev_b["cov90"], "pit_ece": ev_b["pit_ece"],
                        "V_fold": float(bregman_div_from_log_np(lzb[i], fold_log_z_star[fold])),
                    }
                    if want_5w:
                        # Compute exact continuous HDR directly for STRIDE (N=1) Q_{z_bar}
                        if s == seeds[0]:
                            idx_mc = rng_hdr.choice(len(w_b), size=n_hdr_mc, p=w_b)
                            Hs, Ws, Us = compute_exact_hdr_from_conc(c_test_grid[idx_mc], y_s, sigma_obs, y_grid, alphas)
                            arr_l["H_stride_n1"] = Hs
                            arr_l["W_stride_n1"] = Ws
                            arr_l["U_stride_n1"] = Us
                        # 5-way held-out LOSO predictive comparison!
                        eta_f = (lam_f / 110.0) * np.exp(-lzf[i])
                        lw_f = log_w_prior + Phi_tr @ eta_f
                        w_f = np.exp(lw_f - logsumexp(lw_f))
                        ev_f = eval_continuous_predictive_from_conc(c_test_grid, y_s, sigma_obs, weights=w_f)
                        th_last = np.asarray(out_l["theta_cold_last"][i], dtype=np.float64).reshape(-1, 3)
                        th_short = np.asarray(out_l["theta_cold_short"][i], dtype=np.float64).reshape(-1, 3)
                        th_tail = np.asarray(out_l["theta_cold_tail"][i], dtype=np.float64).reshape(-1, 3)
                        arr_l["theta_cold_last"] = th_last
                        arr_l["theta_cold_short"] = th_short
                        arr_l["theta_cold_tail"] = th_tail[: min(2500, len(th_tail))]
                        ev_last = eval_continuous_predictive_from_conc(
                            predict_bateman_grid_single_subject(th_last, t_s, dose_s), y_s, sigma_obs
                        )
                        ev_short = eval_continuous_predictive_from_conc(
                            predict_bateman_grid_single_subject(th_short, t_s, dose_s), y_s, sigma_obs
                        )
                        ev_tail = eval_continuous_predictive_from_conc(
                            predict_bateman_grid_single_subject(th_tail, t_s, dose_s), y_s, sigma_obs
                        )
                        rec_l["five_way"] = {
                            "Q_z_final": {k: ev_f[k] for k in ("nll", "pit_ece", "cov80", "cov90")},
                            "Q_z_bar": {k: ev_b[k] for k in ("nll", "pit_ece", "cov80", "cov90")},
                            "ens_last_iter": {k: ev_last[k] for k in ("nll", "pit_ece", "cov80", "cov90")},
                            "ens_short_500": {k: ev_short[k] for k in ("nll", "pit_ece", "cov80", "cov90")},
                            "ens_tail_last_third": {k: ev_tail[k] for k in ("nll", "pit_ece", "cov80", "cov90")},
                        }
                    _save_per_seed_record(loso_dir, slug_l, s, rec_l, arr_l)
                del out_l

            # Collect across seeds for fold summary & PIT archive
            nlls_f, cov90_f, cov80_f = [], [], []
            for s in seeds:
                r = load_json(loso_dir / f"{slug_l}_seed{s}.json")
                z = np.load(loso_dir / f"{slug_l}_seed{s}.npz")
                nlls_f.append(float(r["nll"]))
                cov90_f.append(float(r["cov_90"]))
                cov80_f.append(float(r["cov_80"]))
                pit_store[f"STRIDE_(N={N_l})"].append(np.asarray(z["pits"], dtype=np.float64))
                if N_l == 1 and s == seeds[0] and "H_stride_n1" in z.files:
                    hdr_H["STRIDE (N=1)"].append(np.asarray(z["H_stride_n1"], dtype=np.float64))
                    hdr_W["STRIDE (N=1)"].append(np.asarray(z["W_stride_n1"], dtype=np.float64))
                    hdr_U["STRIDE (N=1)"].append(np.asarray(z["U_stride_n1"], dtype=np.float64))
                if N_l == 1 and "five_way" in r:
                    for est_k, vals in r["five_way"].items():
                        fiveway_loso_rows.append({
                            "fold": int(fold), "subject_id": int(fold + 1), "seed": int(s),
                            "estimator": est_k, **vals,
                        })
            subj_rows.append({
                "fold": int(fold), "subject_id": int(fold + 1), "ka_nls": ka_nls_s,
                "method": f"STRIDE (N={N_l})",
                "nll_mean": float(np.mean(nlls_f)),
                "nll_sd": float(np.std(nlls_f, ddof=1)) if len(nlls_f) > 1 else 0.0,
                "cov_80": float(np.mean(cov80_f)), "cov_90": float(np.mean(cov90_f)),
            })

        # PP-MCMC (N=16) matching STRIDE (N=16) on LOSO
        N_pp_loso = 4 if smoke else 16
        slug_lp = f"loso_fold{fold}_PPMCMC_N{N_pp_loso}_T{T_loso}"
        miss_lp = [s for s in seeds if not is_complete([loso_dir / f"{slug_lp}_seed{s}.json"])]
        if miss_lp:
            th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_theoph(6800 + fold, miss_lp, N_pp_loso, model_f)
            pp_fn = get_batched_mc2026_runner_theoph(model_f, N_pp_loso, T_loso, warmup_iters=mc_warmup)
            out_lp = pp_fn(th_b, kl_b)
            jax.block_until_ready(out_lp["theta_final"])
            clouds = _extract_trailing_cloud(np.asarray(out_lp["theta_hist"], dtype=np.float64), T_loso, max_pts=4096)
            for i, s in enumerate(miss_lp):
                c_p = predict_bateman_grid_single_subject(clouds[i], t_s, dose_s)
                ev_p = eval_continuous_predictive_from_conc(c_p, y_s, sigma_obs)
                _save_per_seed_record(
                    loso_dir, slug_lp, s,
                    {"fold": int(fold), "subject_id": int(fold + 1), "seed": int(s),
                     "nll": ev_p["nll"], "cov_80": ev_p["cov80"], "cov_90": ev_p["cov90"]},
                    {
                        "pits": ev_p["pits"],
                        "nll_per_obs": ev_p["nll_per_obs"],
                        "cloud_draws": clouds[i, : min(2500, clouds.shape[1])],
                    },
                )
            del out_lp
        nlls_p, cov90_p, cov80_p = [], [], []
        for s in seeds:
            r = load_json(loso_dir / f"{slug_lp}_seed{s}.json")
            z = np.load(loso_dir / f"{slug_lp}_seed{s}.npz")
            nlls_p.append(float(r["nll"]))
            cov90_p.append(float(r["cov_90"]))
            cov80_p.append(float(r["cov_80"]))
            pit_store.setdefault(f"PP-MCMC_(N={N_pp_loso})", []).append(np.asarray(z["pits"], dtype=np.float64))
        subj_rows.append({
            "fold": int(fold), "subject_id": int(fold + 1), "ka_nls": ka_nls_s,
            "method": f"PP-MCMC (N={N_pp_loso})",
            "nll_mean": float(np.mean(nlls_p)),
            "nll_sd": float(np.std(nlls_p, ddof=1)) if len(nlls_p) > 1 else 0.0,
            "cov_80": float(np.mean(cov80_p)), "cov_90": float(np.mean(cov90_p)),
        })

    # Export LOSO plot-data files matching exact paper schemas
    atomic_save_csv(out_dir / "loso_per_subject.csv", pd.DataFrame(subj_rows))
    if fiveway_loso_rows:
        df_5w = pd.DataFrame(fiveway_loso_rows)
        atomic_save_csv(out_dir / "five_way_comparison_loso.csv", df_5w)
        summary_5w: Dict[str, Dict[str, float]] = {}
        for est, grp in df_5w.groupby("estimator"):
            rec_e: Dict[str, float] = {"n_rows": int(len(grp))}
            for col in ("nll", "pit_ece", "cov80", "cov90"):
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                rec_e[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                rec_e[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_5w[str(est)] = rec_e
        atomic_save_json(out_dir / "five_way_comparison_loso_summary.json", summary_5w)

    hdr_rows = []
    hdr_npz: Dict[str, Any] = {"alphas": alphas}
    for name in ("Exact Q*", "Tempered Bayes", "Two-Stage Gaussian", "STRIDE (N=1)"):
        if not hdr_H[name]:
            continue
        H_cat = np.concatenate(hdr_H[name])
        W_cat = np.concatenate(hdr_W[name], axis=0)
        U_cat = np.concatenate(hdr_U[name])
        slug_n = name.replace(" ", "_").replace("*", "star")
        hdr_npz[f"H_{slug_n}"] = H_cat
        hdr_npz[f"W_{slug_n}"] = W_cat
        hdr_npz[f"U_{slug_n}"] = U_cat
        for ai, a in enumerate(alphas):
            lo, hi = 0.5 * (1.0 - a), 0.5 * (1.0 + a)
            hdr_rows.append({
                "method": name,
                "alpha": float(a),
                "hdr_coverage": float(np.mean(H_cat <= a)),
                "central_coverage": float(np.mean((U_cat >= lo) & (U_cat <= hi))),
                "hdr_width_mean": float(np.mean(W_cat[:, ai])),
            })
    atomic_save_csv(out_dir / "loso_hdr_calibration.csv", pd.DataFrame(hdr_rows))
    atomic_save_npz(out_dir / "loso_hdr_scores.npz", **hdr_npz)

    pit_npz: Dict[str, Any] = {"alphas": alphas}
    for k, lst in pit_store.items():
        if lst:
            pit_npz[k] = np.concatenate(lst)
    atomic_save_npz(out_dir / "loso_pit_values.npz", **pit_npz)
    clear_gpu_ref_cache()
    gc.collect()


# ---------------------------------------------------------------------------
# Section 5: Posterior Predictive Archive (Fig. 1a & Appendix Spaghetti)
# ---------------------------------------------------------------------------


def build_posterior_predictive_archive(out_dir: Path, first_seed: int, T_fixed: int, smoke: bool) -> None:
    """Export `posterior_predictive_seed{first_seed}.npz` with exact Lebesgue marginals (gl_dx_1d)
    and exact Lebesgue Two-Stage Gaussian (log_gl_dx) + 2,500 draws per method.
    """
    pp_path = out_dir / f"posterior_predictive_seed{first_seed}.npz"
    if pp_path.exists():
        log(f"[Posterior Predictive] {pp_path.name} already exists — skipping.")
        return

    log(f"\n=== [Posterior Predictive] Exporting exact marginals, 2D density & 2500 draws (seed {first_seed}) ===")
    model, ds, ref, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    ft_dir = out_dir / "tasks" / "fixed_T_log"
    z_str_npz = np.load(ft_dir / f"bateman_log_STRIDE_NRPT_N1_T{T_fixed}_seed{first_seed}.npz")
    lz_stride_n1 = np.asarray(z_str_npz["log_z_bar"], dtype=np.float64)

    pp_npz = np.load(ft_dir / f"bateman_log_PPMCMC_N1_T{T_fixed}_seed{first_seed}.npz")
    draws_pp_n1 = np.asarray(pp_npz["cloud_draws"], dtype=np.float64)

    theta_grid = np.asarray(pre["theta_grid"], dtype=np.float64)
    shape_3d = tuple(int(x) for x in pre["grid_shape"])
    ka_nodes = np.asarray(pre["nodes_1d"][0], dtype=np.float64)
    dx0, dx1, dx2 = [np.asarray(x, dtype=np.float64) for x in pre["gl_dx_1d"]]
    log_gl_dx = (np.log(dx0)[:, None, None] + np.log(dx1)[None, :, None] + np.log(dx2)[None, None, :]).reshape(-1)

    w_qstar = np.asarray(ref["wq_star"], dtype=np.float64)
    w_temp = np.asarray(ref["wq_temp"], dtype=np.float64)
    w_stride_n1 = _grid_weights_from_log_z(lz_stride_n1, pre, float(model.lam))

    # Two-Stage Gaussian on pure Lebesgue GL grid (Bug B fix!)
    th_nls = np.asarray(ds["theta_nls_bateman"], dtype=np.float64)
    mu_ts = np.mean(th_nls, axis=0)
    cov_ts = np.cov(th_nls.T, ddof=1)
    d_ts = theta_grid - mu_ts[None, :]
    lw_ts = log_gl_dx - 0.5 * np.sum((d_ts @ np.linalg.inv(cov_ts)) * d_ts, axis=1)
    w_two_stage = np.exp(lw_ts - logsumexp(lw_ts))

    # Exact 1D marginals of log k_a divided by pure Lebesgue dx0 (Bug A fix!)
    def _marg_ka(w_flat: np.ndarray) -> np.ndarray:
        mass_ka = np.sum(w_flat.reshape(shape_3d), axis=(1, 2))
        return mass_ka / dx0

    marg_qstar = _marg_ka(w_qstar)
    marg_stride = _marg_ka(w_stride_n1)
    marg_temp = _marg_ka(w_temp)
    marg_ts = _marg_ka(w_two_stage)

    rng = np.random.default_rng(20261219 + int(first_seed))
    n_draws = 500 if smoke else 2_500
    draws_qstar = theta_grid[rng.choice(len(w_qstar), size=n_draws, p=w_qstar)]
    draws_stride_n1 = theta_grid[rng.choice(len(w_stride_n1), size=n_draws, p=w_stride_n1)]
    draws_temp_bayes = theta_grid[rng.choice(len(w_temp), size=n_draws, p=w_temp)]
    draws_two_stage = theta_grid[rng.choice(len(w_two_stage), size=n_draws, p=w_two_stage)]

    med_dose = float(np.median(ds["subject_dose"]))
    sigma_obs = float(ds["sigma_obs"])
    tau_grid = np.linspace(0.05, 25.0, 60 if smoke else 120)
    y_grid = np.linspace(-1.5, 13.5, 80 if smoke else 160)
    slice_taus = np.array([0.6, 2.5], dtype=np.float64)

    def _dens2d_and_slices(draws: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c_g = predict_bateman_grid_single_subject(draws, tau_grid, med_dose)  # (D, T_g)
        c_sl = predict_bateman_grid_single_subject(draws, slice_taus, med_dose)  # (D, 2)
        inv_s = 1.0 / sigma_obs
        norm_c = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_obs)
        d2 = np.zeros((len(tau_grid), len(y_grid)), dtype=np.float64)
        for ti in range(len(tau_grid)):
            z = (y_grid[None, :] - c_g[:, ti : ti + 1]) * inv_s
            d2[ti] = norm_c * np.mean(np.exp(-0.5 * z * z), axis=0)
        sl = np.zeros((len(slice_taus), len(y_grid)), dtype=np.float64)
        for si in range(len(slice_taus)):
            z = (y_grid[None, :] - c_sl[:, si : si + 1]) * inv_s
            sl[si] = norm_c * np.mean(np.exp(-0.5 * z * z), axis=0)
        return d2, sl

    d2_qs, sl_qs = _dens2d_and_slices(draws_qstar)
    d2_st, sl_st = _dens2d_and_slices(draws_stride_n1)
    d2_pp, sl_pp = _dens2d_and_slices(draws_pp_n1[: min(len(draws_pp_n1), n_draws)])
    d2_tb, _ = _dens2d_and_slices(draws_temp_bayes)
    _, sl_ts = _dens2d_and_slices(draws_two_stage)

    log3 = math.log(3.0)
    in_A = theta_grid[:, 0] >= log3
    atomic_save_npz(
        pp_path,
        log_z_stride_nrpt_n1=lz_stride_n1,
        med_dose=np.float64(med_dose),
        sigma_obs=np.float64(sigma_obs),
        subject_time=np.asarray(ds["subject_time"], dtype=np.float64),
        subject_conc=np.asarray(ds["subject_conc"], dtype=np.float64),
        subject_dose=np.asarray(ds["subject_dose"], dtype=np.float64),
        theta_nls_bateman=th_nls,
        ka_nodes=ka_nodes,
        marg_ka_qstar=marg_qstar,
        marg_ka_stride_n1=marg_stride,
        marg_ka_temp_bayes=marg_temp,
        marg_ka_two_stage=marg_ts,
        w_A_qstar=np.float64(np.sum(w_qstar[in_A])),
        w_A_stride_n1=np.float64(np.sum(w_stride_n1[in_A])),
        w_A_temp_bayes=np.float64(np.sum(w_temp[in_A])),
        w_A_pp_n1=np.float64(np.mean(draws_pp_n1[:, 0] >= log3)),
        draws_qstar=draws_qstar,
        draws_stride_n1=draws_stride_n1,
        draws_temp_bayes=draws_temp_bayes,
        draws_two_stage=draws_two_stage,
        draws_pp_n1=draws_pp_n1[: min(1000, len(draws_pp_n1))],
        tau_grid=tau_grid,
        y_grid=y_grid,
        slice_taus=slice_taus,
        dens2d_qstar=d2_qs,
        dens2d_stride_n1=d2_st,
        dens2d_pp_n1=d2_pp,
        dens2d_temp_bayes=d2_tb,
        slice_qstar=sl_qs,
        slice_stride_n1=sl_st,
        slice_pp_n1=sl_pp,
        slice_two_stage=sl_ts,
    )
    clear_gpu_ref_cache()


# ---------------------------------------------------------------------------
# Section 6: Matched-Kernel Pure-GPU Wall-Clock Timings (Excluding JIT)
# ---------------------------------------------------------------------------


def run_matched_kernel_timings(out_dir: Path, df_ft: pd.DataFrame, smoke: bool) -> None:
    """Measure pure GPU wall-clock time (JIT excluded via warmup) on identical hardware."""
    rt_path = out_dir / "runtime" / "theoph_timings.json"
    if rt_path.exists():
        log(f"[Runtime] {rt_path.name} already exists — skipping.")
        return

    log("\n=== [Runtime] Measuring pure GPU matched-kernel wall-clock timings (JIT excluded) ===")
    T_meas = 40 if smoke else 2_000
    T_target = 60 if smoke else 20_000
    n_repeats = 1 if smoke else 3
    N_timing = [1, 4] if smoke else [1, 4, 16, 64]
    mc_warmup = 20 if smoke else 1_000
    records: List[Dict[str, Any]] = []

    for tier in ("bateman", "mm_ode"):
        model, _, _, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        d_blend = build_theoph_diag_precond(model)["d_blend"]

        for N in N_timing:
            # 1) STRIDE (NRPT-GHMC)
            cfg = TheophPTEFPConfig(
                n_cold=N, n_rungs=4, tau_min=0.0, n_iters=T_meas, l_lf=5, n_inner=1,
                gamma_mom=0.0, step_jitter=0.15, gain_c=2.0, gain_beta=1.0, gain_b=scaled_gain_b(T_meas),
            )
            fn_pt = jax.jit(make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=(T_meas,)))
            k0 = jr.PRNGKey(900_000 + N)
            jax.block_until_ready(fn_pt(k0)["log_z_bar_final"])
            ts = []
            for r in range(n_repeats):
                t0 = time.perf_counter()
                jax.block_until_ready(fn_pt(jr.fold_in(k0, r + 1))["log_z_bar_final"])
                ts.append(time.perf_counter() - t0)
            ms_iter = 1000.0 * float(np.mean(ts)) / float(T_meas)
            sub_v = df_ft[(df_ft["tier"] == tier) & (df_ft["score"] == "log") & (df_ft["method"] == "STRIDE") & (df_ft["N"] == N)]["V_exact"]
            records.append({
                "tier": tier, "method": "STRIDE (NRPT-GHMC)", "raw_method": "EFP-NRPT-GHMC",
                "N": int(N), "T": int(T_target), "T_measured": int(T_meas),
                "wall_s_mean": float(np.mean(ts) * (T_target / T_meas)),
                "wall_s_std": float(np.std(ts, ddof=1) * (T_target / T_meas)) if len(ts) > 1 else 0.0,
                "ms_per_iter": ms_iter,
                "V_median": float(sub_v.median()) if len(sub_v) else float("nan"),
                "V_mean": float(sub_v.mean()) if len(sub_v) else float("nan"),
            })

            # 2) STRIDE (ULA) & MFLD (WGF)
            th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(9100 + N, (10,), N, model)
            for m_lab, raw_m, gt in (("STRIDE (ULA)", "EFP-ULA", "efp"), ("MFLD", "WGF", "wgf")):
                fn_u = get_batched_recursion_runner_theoph(model, N, T_meas, kernel_type="ula", gain_type=gt)
                args_u = (th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                          jnp.float64(2.0), jnp.float64(scaled_gain_b(T_meas)), jnp.float64(1.0),
                          jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1))
                jax.block_until_ready(fn_u(*args_u)["theta_final"])
                ts = []
                for _ in range(n_repeats):
                    t0 = time.perf_counter()
                    jax.block_until_ready(fn_u(*args_u)["theta_final"])
                    ts.append(time.perf_counter() - t0)
                ms_iter = 1000.0 * float(np.mean(ts)) / float(T_meas)
                m_key = "STRIDE-ULA" if gt == "efp" else "MFLD"
                sub_v = df_ft[(df_ft["tier"] == tier) & (df_ft["score"] == "log") & (df_ft["method"] == m_key) & (df_ft["N"] == N)]["V_exact"]
                records.append({
                    "tier": tier, "method": m_lab, "raw_method": raw_m,
                    "N": int(N), "T": int(T_target), "T_measured": int(T_meas),
                    "wall_s_mean": float(np.mean(ts) * (T_target / T_meas)),
                    "wall_s_std": float(np.std(ts, ddof=1) * (T_target / T_meas)) if len(ts) > 1 else 0.0,
                    "ms_per_iter": ms_iter,
                    "V_median": float(sub_v.median()) if len(sub_v) else float("nan"),
                    "V_mean": float(sub_v.mean()) if len(sub_v) else float("nan"),
                })

            # 3) PP-MCMC (2026-HMC-MEADS)
            fn_pp = get_batched_mc2026_runner_theoph(model, N, T_meas, warmup_iters=min(mc_warmup, T_meas))
            jax.block_until_ready(fn_pp(th_b, kl_b)["theta_final"])
            ts = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                jax.block_until_ready(fn_pp(th_b, kl_b)["theta_final"])
                ts.append(time.perf_counter() - t0)
            ms_iter = 1000.0 * float(np.mean(ts)) / float(T_meas)
            sub_v = df_ft[(df_ft["tier"] == tier) & (df_ft["score"] == "log") & (df_ft["method"] == "PP-MCMC") & (df_ft["N"] == N)]["V_exact"]
            records.append({
                "tier": tier, "method": "PP-MCMC", "raw_method": "2026-HMC-MEADS",
                "N": int(N), "T": int(T_target), "T_measured": int(T_meas),
                "wall_s_mean": float(np.mean(ts) * (T_target / T_meas)),
                "wall_s_std": float(np.std(ts, ddof=1) * (T_target / T_meas)) if len(ts) > 1 else 0.0,
                "ms_per_iter": ms_iter,
                "V_median": float(sub_v.median()) if len(sub_v) else float("nan"),
                "V_mean": float(sub_v.mean()) if len(sub_v) else float("nan"),
            })

        clear_gpu_ref_cache()

    atomic_save_json(
        rt_path,
        {
            "hardware": detect_hardware_info(),
            "T": int(T_target),
            "n_seeds_batched": 1,
            "n_repeats": int(n_repeats),
            "records": records,
        },
    )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Job 1 — Theophylline PK & ODE (Final Paper Suite)")
    p.add_argument("--seeds", type=str, default=None, help="Seed range, e.g. '10..19' (default '10..19', or '10..11' under --smoke)")
    p.add_argument("--out-dir", type=str, default=None, help="Isolated output directory")
    p.add_argument("--smoke", action="store_true", help="Low-T end-to-end smoke test (fit, baselines, certifier, resume, schema)")
    p.add_argument("--skip-timings", action="store_true", help="Skip standalone matched-kernel timing sweep")
    args = p.parse_args(argv)

    smoke = bool(args.smoke)
    seeds = parse_seeds(args.seeds if args.seeds is not None else ("10..11" if smoke else "10..19"))
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "final_suite" / ("job1_theoph_smoke" if smoke else "job1_theoph"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    log(f"=== Job 1 (Theophylline) START | smoke={smoke} | seeds={seeds} | out_dir={out_dir} ===")
    atomic_save_json(out_dir / "job_meta.json", {"job": "job1_theoph", "smoke": smoke, "seeds": seeds, "hardware": detect_hardware_info()})

    run_stage0_references(out_dir, smoke=smoke)
    ft_log, fb_log, dense_rows, gap_est_rows, fiveway_full = run_log_experiments(out_dir, seeds, smoke=smoke)
    ft_sc, fb_sc = run_score_experiments(out_dir, seeds, smoke=smoke)

    # Export unified Fixed-T, Fixed-Budget, Dense, Duality-Gap, and 5-Way CSVs/JSONs
    df_ft = pd.DataFrame(ft_log + ft_sc)
    df_fb = pd.DataFrame(fb_log + fb_sc)
    df_dense = pd.DataFrame(dense_rows)
    df_gap_est = pd.DataFrame(gap_est_rows)

    atomic_save_csv(out_dir / "fixed_T_log_crps_mmd.csv", df_ft)
    atomic_save_csv(out_dir / "fixed_budget_log_crps_mmd.csv", df_fb)
    atomic_save_csv(out_dir / "theoph_full_dense_checkpoints.csv", df_dense)
    atomic_save_csv(out_dir / "duality_gap_estimators.csv", df_gap_est)

    # Duality-gap tightness table (both polyak & raw) matching plot_2 schema
    tight_rows: List[Dict[str, Any]] = []
    for r in gap_est_rows:
        for it_kind, g_k, jf_k, kf_k, kr_k, s_k, v_k in [
            ("polyak", "G_exact", "J_gap", "kl_fwd", "kl_rev", "S_exact", "V"),
            ("raw", "G_raw", "J_gap_raw", "kl_fwd_raw", "kl_rev_raw", "S_raw", "V_raw"),
        ]:
            gv = float(r[g_k])
            sv = float(r[s_k])
            tight_rows.append({
                "tier": "bateman", "score": "log", "method": "STRIDE",
                "N": int(r["N"]), "seed": int(r["seed"]), "iterate": it_kind,
                "checkpoint": int(r["checkpoint"]), "wall_s": float(r["wall_s"]),
                "G": gv, "G_bar": gv / math.sqrt(120.0),
                "kl_fwd": float(r[kf_k]), "kl_rev": float(r[kr_k]),
                "J_gap": float(r[jf_k]), "S": sv, "V": float(r[v_k]),
                "ratio_G_over_S": gv / max(sv, 1e-30),
                "ratio_G_over_kl_fwd": gv / max(float(r[kf_k]), 1e-30),
                "ratio_G_over_kl_rev": gv / max(float(r[kr_k]), 1e-30),
                "ratio_G_over_J_gap": gv / max(float(r[jf_k]), 1e-30),
            })
    atomic_save_csv(out_dir / "duality_gap_tightness.csv", pd.DataFrame(tight_rows))

    # Online traces JSON (both iteration & pure GPU wall-clock)
    atomic_save_json(out_dir / "online_traces_theoph.json", {"tier": "bateman", "score": "log", "rows": dense_rows})

    if fiveway_full:
        df_fw = pd.DataFrame(fiveway_full)
        atomic_save_csv(out_dir / "five_way_comparison_full.csv", df_fw)

    run_loso_experiments(out_dir, seeds, smoke=smoke)
    T_fixed = 60 if smoke else 20_000
    build_posterior_predictive_archive(out_dir, seeds[0], T_fixed, smoke=smoke)
    if not args.skip_timings:
        run_matched_kernel_timings(out_dir, df_ft, smoke=smoke)

    elapsed = time.perf_counter() - t_start
    log(f"=== Job 1 (Theophylline) COMPLETE in {elapsed:.1f}s | outputs in {out_dir} ===")


if __name__ == "__main__":
    main()
