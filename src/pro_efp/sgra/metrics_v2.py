"""Follow-Up v2 predictive metrics (HDR, heteroscedastic CRPS, PIT), aligned sky diagnostics,
and forward vs. value_and_grad hardware benchmarking (§5.3, §7.4, §8.1).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import shift as ndimage_shift
from scipy.special import erf, i0e as scipy_i0e, logsumexp

from pro_efp.sgra.model import GRID_N, LOG_2PI, SgrAResolveModel


def _normalize_sigma_2d(sigmas: np.ndarray, s_cnt: int, n_obs: int) -> np.ndarray:
    arr = np.asarray(sigmas, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != n_obs:
            raise ValueError(f"Expected sigmas shape ({n_obs},), got {arr.shape}")
        return np.broadcast_to(arr[None, :], (s_cnt, n_obs)).copy()
    if arr.shape != (s_cnt, n_obs):
        raise ValueError(f"Expected sigmas shape ({s_cnt}, {n_obs}), got {arr.shape}")
    return arr


@jax.jit
def _folded_abs_mean_jax(diff: jnp.ndarray, std: jnp.ndarray) -> jnp.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    z = diff / std
    return std * (z * jax.scipy.special.erf(z * inv_sqrt2) + 2.0 * inv_sqrt2pi * jnp.exp(-0.5 * z * z))


def compute_heteroscedastic_crps(
    mod_amps_draws: np.ndarray,
    obs_amps: np.ndarray,
    obs_sigmas: np.ndarray,
    chunk_size: int = 256,
) -> float:
    """Exact closed-form Grimit et al. (2006) CRPS for equal-weight Gaussian mixtures.

    Supports both homoscedastic `obs_sigmas` of shape `(n_amp,)` and heteroscedastic
    per-draw `obs_sigmas` of shape `(S, n_amp)` (used by M3).
    """
    mu_np = np.asarray(mod_amps_draws, dtype=np.float64)
    y_np = np.asarray(obs_amps, dtype=np.float64)
    s_cnt, n_amp = mu_np.shape
    sig_np = _normalize_sigma_2d(obs_sigmas, s_cnt, n_amp)

    mu_j = jnp.asarray(mu_np, dtype=jnp.float64)
    sig_j = jnp.asarray(sig_np, dtype=jnp.float64)
    var_j = jnp.square(sig_j)
    y_j = jnp.asarray(y_np, dtype=jnp.float64)

    term1 = jnp.mean(_folded_abs_mean_jax(y_j[None, :] - mu_j, sig_j), axis=0)

    term2_acc = jnp.zeros((n_amp,), dtype=jnp.float64)
    for i0 in range(0, s_cnt, chunk_size):
        i1 = min(i0 + chunk_size, s_cnt)
        diff_blk = mu_j[i0:i1, None, :] - mu_j[None, :, :]
        std_blk = jnp.sqrt(var_j[i0:i1, None, :] + var_j[None, :, :])
        term2_acc = term2_acc + jnp.sum(_folded_abs_mean_jax(diff_blk, std_blk), axis=(0, 1))

    term2 = term2_acc / (2.0 * float(s_cnt * s_cnt))
    return float(jnp.mean(term1 - term2))


def compute_pit_amplitudes(
    mod_amps_draws: np.ndarray,
    obs_amps: np.ndarray,
    obs_sigmas: np.ndarray,
) -> np.ndarray:
    """Evaluate exact mixture CDF PIT u_i = (1/S) sum_s Phi((y_i - mu_{s,i}) / sigma_{s,i})."""
    mu_np = np.asarray(mod_amps_draws, dtype=np.float64)
    y_np = np.asarray(obs_amps, dtype=np.float64)
    s_cnt, n_amp = mu_np.shape
    sig_np = _normalize_sigma_2d(obs_sigmas, s_cnt, n_amp)
    z = (y_np[None, :] - mu_np) / np.maximum(sig_np, 1e-15)
    cdf_vals = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return np.mean(cdf_vals, axis=0)


def _count_linear_components(mask: np.ndarray) -> int:
    m = np.asarray(mask, dtype=np.bool_)
    if not np.any(m):
        return 0
    padded = np.concatenate([[False], m, [False]])
    return int(np.sum((~padded[:-1]) & padded[1:]))


def _count_circular_components(mask: np.ndarray) -> int:
    m = np.asarray(mask, dtype=np.bool_)
    if not np.any(m):
        return 0
    if np.all(m):
        return 1
    n_lin = _count_linear_components(m)
    if m[0] and m[-1]:
        return max(1, n_lin - 1)
    return n_lin


@jax.jit
def _eval_gauss_mix_logpdf_1d(
    pts: jnp.ndarray, mu: jnp.ndarray, sig: jnp.ndarray
) -> jnp.ndarray:
    """Evaluate log (1/S) sum_s N(x; mu_s, sig_s^2) for pts (M,) and params (S,)."""
    s_cnt = mu.shape[0]
    inv_sig = 1.0 / sig[None, :]
    z = (pts[:, None] - mu[None, :]) * inv_sig
    log_comp = -0.5 * LOG_2PI - jnp.log(sig[None, :]) - 0.5 * z * z
    return jax.scipy.special.logsumexp(log_comp, axis=1) - math.log(float(s_cnt))


@jax.jit
def _eval_vm_mix_logpdf_1d(
    pts: jnp.ndarray, psi_loc: jnp.ndarray, kappa: jnp.ndarray
) -> jnp.ndarray:
    """Evaluate log (1/S) sum_s vM(x; psi_s, kappa_s) for pts (M,) and params (S,)."""
    s_cnt = psi_loc.shape[0]
    log_norm = LOG_2PI + jnp.log(jax.scipy.special.i0e(kappa))[None, :]
    log_comp = kappa[None, :] * (jnp.cos(pts[:, None] - psi_loc[None, :]) - 1.0) - log_norm
    return jax.scipy.special.logsumexp(log_comp, axis=1) - math.log(float(s_cnt))


def compute_hdr90_amplitudes(
    mod_amps_draws: np.ndarray,
    obs_amps: np.ndarray,
    obs_sigmas: np.ndarray,
    n_mc: int = 2000,
    n_grid: int = 2000,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Hyndman (1996) 90% HDR coverage, mean width, and multimodality fraction on amplitudes.

    Uses an untruncated 2,000-point grid over [min_s mu_s - 6 max_s sigma_s,
    max_s mu_s + 6 max_s sigma_s] so total density integrates to 1 on R (§5.3).
    """
    mu_np = np.asarray(mod_amps_draws, dtype=np.float64)
    y_np = np.asarray(obs_amps, dtype=np.float64)
    s_cnt, n_amp = mu_np.shape
    sig_np = _normalize_sigma_2d(obs_sigmas, s_cnt, n_amp)
    rng = np.random.default_rng(int(seed))

    covered = np.zeros(n_amp, dtype=np.float64)
    widths = np.zeros(n_amp, dtype=np.float64)
    n_comps = np.zeros(n_amp, dtype=np.int64)
    log_c_arr = np.zeros(n_amp, dtype=np.float64)
    obs_logp_arr = np.zeros(n_amp, dtype=np.float64)

    for i in range(n_amp):
        mu_i = mu_np[:, i]
        sig_i = sig_np[:, i]
        mu_j = jnp.asarray(mu_i, dtype=jnp.float64)
        sig_j = jnp.asarray(sig_i, dtype=jnp.float64)

        comp_idx = rng.integers(0, s_cnt, size=n_mc)
        y_mc = rng.normal(loc=mu_i[comp_idx], scale=sig_i[comp_idx])

        lo = float(np.min(mu_i) - 6.0 * np.max(sig_i))
        hi = float(np.max(mu_i) + 6.0 * np.max(sig_i))
        grid = np.linspace(lo, hi, n_grid, dtype=np.float64)
        dy = float(grid[1] - grid[0])

        # Evaluate MC draws, observed point, and grid in one batched call
        pts_all = np.concatenate([y_mc, np.array([y_np[i]], dtype=np.float64), grid], axis=0)
        lp_all = np.asarray(_eval_gauss_mix_logpdf_1d(jnp.asarray(pts_all), mu_j, sig_j))

        lp_mc = lp_all[:n_mc]
        lp_obs = float(lp_all[n_mc])
        lp_grid = lp_all[n_mc + 1 :]

        log_c = float(np.percentile(lp_mc, 10.0))
        mask = lp_grid >= log_c

        covered[i] = 1.0 if lp_obs >= log_c else 0.0
        widths[i] = float(np.sum(mask)) * dy
        n_comps[i] = _count_linear_components(mask)
        log_c_arr[i] = log_c
        obs_logp_arr[i] = lp_obs

    return {
        "hdr90_cov_amp": float(np.mean(covered)),
        "hdr90_width_amp": float(np.mean(widths)),
        "hdr90_multimodal_amp": float(np.mean(n_comps >= 2)),
        "covered_amp": covered,
        "widths_amp": widths,
        "n_comps_amp": n_comps,
        "log_c_amp": log_c_arr,
        "obs_logp_amp": obs_logp_arr,
    }


def compute_hdr90_closure_phases(
    mod_cps_draws: np.ndarray,
    obs_cps: np.ndarray,
    obs_kappas: np.ndarray,
    n_mc: int = 2000,
    n_grid: int = 3600,
    seed: int = 12346,
) -> Dict[str, Any]:
    """Hyndman (1996) 90% HDR coverage, mean width (deg), and circular wrap-aware
    multimodality fraction on a 3,600-point grid over [-pi, pi) (§5.3).
    """
    psi_np = np.asarray(mod_cps_draws, dtype=np.float64)
    y_np = np.asarray(obs_cps, dtype=np.float64)
    s_cnt, n_cp = psi_np.shape
    kap_np = _normalize_sigma_2d(obs_kappas, s_cnt, n_cp)
    rng = np.random.default_rng(int(seed))

    grid = np.linspace(-math.pi, math.pi, n_grid, endpoint=False, dtype=np.float64)
    dpsi_deg = 360.0 / float(n_grid)

    covered = np.zeros(n_cp, dtype=np.float64)
    widths_deg = np.zeros(n_cp, dtype=np.float64)
    n_comps = np.zeros(n_cp, dtype=np.int64)
    log_c_arr = np.zeros(n_cp, dtype=np.float64)
    obs_logp_arr = np.zeros(n_cp, dtype=np.float64)

    for j in range(n_cp):
        psi_j_np = psi_np[:, j]
        kap_j_np = kap_np[:, j]
        psi_j = jnp.asarray(psi_j_np, dtype=jnp.float64)
        kap_j = jnp.asarray(kap_j_np, dtype=jnp.float64)

        comp_idx = rng.integers(0, s_cnt, size=n_mc)
        psi_mc = rng.vonmises(mu=psi_j_np[comp_idx], kappa=kap_j_np[comp_idx])

        pts_all = np.concatenate([psi_mc, np.array([y_np[j]], dtype=np.float64), grid], axis=0)
        lp_all = np.asarray(_eval_vm_mix_logpdf_1d(jnp.asarray(pts_all), psi_j, kap_j))

        lp_mc = lp_all[:n_mc]
        lp_obs = float(lp_all[n_mc])
        lp_grid = lp_all[n_mc + 1 :]

        log_c = float(np.percentile(lp_mc, 10.0))
        mask = lp_grid >= log_c

        covered[j] = 1.0 if lp_obs >= log_c else 0.0
        widths_deg[j] = float(np.sum(mask)) * dpsi_deg
        n_comps[j] = _count_circular_components(mask)
        log_c_arr[j] = log_c
        obs_logp_arr[j] = lp_obs

    return {
        "hdr90_cov_cp": float(np.mean(covered)),
        "hdr90_width_cp_deg": float(np.mean(widths_deg)),
        "hdr90_multimodal_cp": float(np.mean(n_comps >= 2)),
        "covered_cp": covered,
        "widths_cp_deg": widths_deg,
        "n_comps_cp": n_comps,
        "log_c_cp": log_c_arr,
        "obs_logp_cp": obs_logp_arr,
    }


def compute_full_predictive_metrics(
    model: SgrAResolveModel,
    theta_draws: np.ndarray,
    zphi_draws: Optional[np.ndarray] = None,
    seed: int = 777,
    n_rep_central: int = 8,
) -> Dict[str, Any]:
    """Compute complete Phase 3 predictive metrics (Amplitudes, Closure Phases & Combined)
    from posterior parameter draws {(theta^(s), phi^(s))}_{s=1}^S.
    """
    th_np = np.asarray(theta_draws, dtype=np.float64)
    s_cnt = th_np.shape[0]
    ds = model.dataset

    # Batched forward evaluation in chunks of 512 to stay memory-light
    amp_chunks, cp_chunks, cosd_chunks = [], [], []
    for i0 in range(0, s_cnt, 512):
        i1 = min(i0 + 512, s_cnt)
        ma, mc, cd = model.observables_and_cosdiff_batch(
            jnp.asarray(th_np[i0:i1], dtype=jnp.float64), split="test"
        )
        amp_chunks.append(np.asarray(ma, dtype=np.float64))
        cp_chunks.append(np.asarray(mc, dtype=np.float64))
        cosd_chunks.append(np.asarray(cd, dtype=np.float64))

    mod_amp = np.concatenate(amp_chunks, axis=0)    # (S, n_amp_test)
    mod_cp = np.concatenate(cp_chunks, axis=0)      # (S, n_cp_test)
    cos_diff = np.concatenate(cosd_chunks, axis=0)  # (S, n_cp_test)

    obs_amp = np.asarray(ds.test_amp_obs, dtype=np.float64)
    obs_cp = np.asarray(ds.test_cp_psi, dtype=np.float64)
    n_amp = len(obs_amp)
    n_cp = len(obs_cp)

    if zphi_draws is not None:
        from pro_efp.sgra.var_model import eval_m3_sigma_and_kappa_from_z

        sig_j, kap_j = eval_m3_sigma_and_kappa_from_z(
            model, jnp.asarray(zphi_draws, dtype=jnp.float64), split="test"
        )
        sig_amp_2d = np.asarray(sig_j, dtype=np.float64)  # (S, n_amp_test)
        kap_cp_2d = np.asarray(kap_j, dtype=np.float64)   # (S, n_cp_test)
    else:
        sig_amp_2d = _normalize_sigma_2d(ds.test_amp_sigma, s_cnt, n_amp)
        kap_cp_2d = _normalize_sigma_2d(ds.test_cp_kappa, s_cnt, n_cp)

    # 1. Exact Held-Out NLL (nats/datum) via logsumexp
    var_amp = np.square(sig_amp_2d)
    ell_amp = -0.5 * np.log(2.0 * math.pi * var_amp) - 0.5 * np.square(obs_amp[None, :] - mod_amp) / var_amp
    # Use exact softened cos_diff from forward model (matches training likelihood)
    ell_cp = kap_cp_2d * (cos_diff - 1.0) - LOG_2PI - np.log(scipy_i0e(kap_cp_2d))

    log_s = math.log(float(s_cnt))
    log_p_amp = logsumexp(ell_amp, axis=0) - log_s
    log_p_cp = logsumexp(ell_cp, axis=0) - log_s

    test_nll_amp = float(-np.mean(log_p_amp))
    test_nll_cp = float(-np.mean(log_p_cp))
    test_nll = float(-np.mean(np.concatenate([log_p_amp, log_p_cp], axis=0)))

    # 2. Exact closed-form Amplitude CRPS
    amp_crps = compute_heteroscedastic_crps(mod_amp, obs_amp, sig_amp_2d)

    # 3. 90% HDR Coverage, Width & Multimodality Fraction
    hdr_amp = compute_hdr90_amplitudes(mod_amp, obs_amp, sig_amp_2d, seed=seed + 11)
    hdr_cp = compute_hdr90_closure_phases(mod_cp, obs_cp, kap_cp_2d, seed=seed + 29)
    hdr90_cov_comb = float(
        np.mean(np.concatenate([hdr_amp["covered_amp"], hdr_cp["covered_cp"]], axis=0))
    )
    hdr90_multimodal_comb = float(
        np.mean(np.concatenate([hdr_amp["n_comps_amp"], hdr_cp["n_comps_cp"]], axis=0) >= 2)
    )

    # 4. Continuity metrics: central 90% quantile coverage & predictive chi^2_pred
    rng = np.random.default_rng(int(seed) + 41)
    f_mean = np.mean(mod_amp, axis=0)
    f_var = np.var(mod_amp, axis=0, ddof=1) if s_cnt > 1 else np.zeros_like(f_mean)
    tot_var_amp = np.mean(var_amp, axis=0) + f_var
    chi2_amp_terms = np.square(obs_amp - f_mean) / np.maximum(tot_var_amp, 1e-30)

    noise_a = rng.standard_normal((n_rep_central, s_cnt, n_amp))
    y_sim_amp = (mod_amp[None, :, :] + noise_a * sig_amp_2d[None, :, :]).reshape(-1, n_amp)
    q05_a, q95_a = np.quantile(y_sim_amp, [0.05, 0.95], axis=0)
    cov_central_amp_vec = (obs_amp >= q05_a) & (obs_amp <= q95_a)

    c_mean = np.mean(np.cos(mod_cp), axis=0)
    s_mean = np.mean(np.sin(mod_cp), axis=0)
    psi_bar = np.arctan2(s_mean, c_mean)
    r_ep = np.clip(np.hypot(c_mean, s_mean), 0.0, 1.0)
    var_circ_ep = 2.0 * (1.0 - r_ep) if s_cnt > 1 else np.zeros_like(psi_bar)
    tot_var_cp = np.mean(1.0 / np.maximum(kap_cp_2d, 1e-12), axis=0) + var_circ_ep
    dpsi_obs = np.arctan2(np.sin(obs_cp - psi_bar), np.cos(obs_cp - psi_bar))
    chi2_cp_terms = (2.0 * (1.0 - np.cos(dpsi_obs))) / np.maximum(tot_var_cp, 1e-30)

    psi_rep = np.broadcast_to(mod_cp[None, :, :], (n_rep_central, s_cnt, n_cp))
    kap_rep = np.broadcast_to(kap_cp_2d[None, :, :], (n_rep_central, s_cnt, n_cp))
    psi_sim = rng.vonmises(psi_rep, kap_rep).reshape(-1, n_cp)
    dev_sim = np.arctan2(np.sin(psi_sim - psi_bar[None, :]), np.cos(psi_sim - psi_bar[None, :]))
    q05_c, q95_c = np.quantile(dev_sim, [0.05, 0.95], axis=0)
    cov_central_cp_vec = (dpsi_obs >= q05_c) & (dpsi_obs <= q95_c)

    pred_chi2_amp = float(np.mean(chi2_amp_terms))
    pred_chi2_cp = float(np.mean(chi2_cp_terms))
    pred_chi2_comb = float(np.mean(np.concatenate([chi2_amp_terms, chi2_cp_terms], axis=0)))
    cov90_central_amp = float(np.mean(cov_central_amp_vec))
    cov90_central_cp = float(np.mean(cov_central_cp_vec))
    cov90_central_comb = float(
        np.mean(np.concatenate([cov_central_amp_vec, cov_central_cp_vec], axis=0))
    )

    # 5. Amplitude PIT values
    pit_amp = compute_pit_amplitudes(mod_amp, obs_amp, sig_amp_2d)

    return {
        "n_draws": int(s_cnt),
        "test_nll": test_nll,
        "test_nll_amp": test_nll_amp,
        "test_nll_cp": test_nll_cp,
        "test_amp_crps": amp_crps,
        "hdr90_cov_amp": hdr_amp["hdr90_cov_amp"],
        "hdr90_width_amp": hdr_amp["hdr90_width_amp"],
        "hdr90_multimodal_amp": hdr_amp["hdr90_multimodal_amp"],
        "hdr90_cov_cp": hdr_cp["hdr90_cov_cp"],
        "hdr90_width_cp_deg": hdr_cp["hdr90_width_cp_deg"],
        "hdr90_multimodal_cp": hdr_cp["hdr90_multimodal_cp"],
        "hdr90_cov_comb": hdr90_cov_comb,
        "hdr90_multimodal_comb": hdr90_multimodal_comb,
        "cov90_central_amp": cov90_central_amp,
        "cov90_central_cp": cov90_central_cp,
        "cov90_central_comb": cov90_central_comb,
        "pred_chi2_amp": pred_chi2_amp,
        "pred_chi2_cp": pred_chi2_cp,
        "pred_chi2_comb": pred_chi2_comb,
        "pit_amp": pit_amp,
    }


def ring_diameter_from_images(model: SgrAResolveModel, imgs: np.ndarray) -> np.ndarray:
    """Compute per-image emission ring diameter d_ring (uas) along 36 rays from flux centroid."""
    imgs_arr = np.asarray(imgs, dtype=np.float64)
    if imgs_arr.ndim == 2:
        imgs_arr = imgs_arr[None, :, :]
    s_cnt = imgs_arr.shape[0]
    flux = np.maximum(np.sum(imgs_arr, axis=(1, 2)), 1e-30)
    alpha_bar = np.sum(imgs_arr * model.alpha_uas[None, :, None], axis=(1, 2)) / flux
    beta_bar = np.sum(imgs_arr * model.beta_uas[None, None, :], axis=(1, 2)) / flux

    phi = np.deg2rad(np.arange(0.0, 360.0, 10.0, dtype=np.float64))
    r_grid = np.linspace(0.0, 55.0, 221, dtype=np.float64)
    alpha_ray = alpha_bar[:, None, None] + r_grid[None, None, :] * np.cos(phi)[None, :, None]
    beta_ray = beta_bar[:, None, None] + r_grid[None, None, :] * np.sin(phi)[None, :, None]

    p_f = np.clip(23.5 - alpha_ray / 2.5, 0.0, float(GRID_N - 1) - 1e-9)
    q_f = np.clip(23.5 + beta_ray / 2.5, 0.0, float(GRID_N - 1) - 1e-9)
    p0 = np.floor(p_f).astype(np.int64)
    q0 = np.floor(q_f).astype(np.int64)
    p1 = p0 + 1
    q1 = q0 + 1
    wp = p_f - p0
    wq = q_f - q0
    s_idx = np.arange(s_cnt, dtype=np.int64)[:, None, None]

    prof = (
        (1.0 - wp) * (1.0 - wq) * imgs_arr[s_idx, p0, q0]
        + (1.0 - wp) * wq * imgs_arr[s_idx, p0, q1]
        + wp * (1.0 - wq) * imgs_arr[s_idx, p1, q0]
        + wp * wq * imgs_arr[s_idx, p1, q1]
    )
    r_peak = r_grid[np.argmax(prof, axis=2)]
    return 2.0 * np.mean(r_peak, axis=1)


def align_sky_images_to_center(
    model: SgrAResolveModel, imgs: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift each sky image so its center of brightness sits at (alpha, beta) = (0, 0).

    Returns (aligned_imgs, centroid_offsets_uas) where centroid_offsets_uas has shape (S, 2).
    """
    imgs_arr = np.asarray(imgs, dtype=np.float64)
    s_cnt = imgs_arr.shape[0]
    flux = np.maximum(np.sum(imgs_arr, axis=(1, 2)), 1e-30)
    alpha_bar = np.sum(imgs_arr * model.alpha_uas[None, :, None], axis=(1, 2)) / flux
    beta_bar = np.sum(imgs_arr * model.beta_uas[None, None, :], axis=(1, 2)) / flux

    # alpha_uas[p] = -(p - 23.5)*2.5 -> p_bar = 23.5 - alpha_bar/2.5; shift dp = 23.5 - p_bar = +alpha_bar/2.5
    # beta_uas[q]  = +(q - 23.5)*2.5 -> q_bar = 23.5 + beta_bar/2.5;  shift dq = 23.5 - q_bar = -beta_bar/2.5
    aligned = np.empty_like(imgs_arr)
    for s in range(s_cnt):
        dp = float(alpha_bar[s] / 2.5)
        dq = float(-beta_bar[s] / 2.5)
        shifted = ndimage_shift(imgs_arr[s], shift=(dp, dq), order=3, mode="constant", cval=0.0)
        shifted = np.maximum(shifted, 0.0)
        tot = float(np.sum(shifted))
        if tot > 0.0:
            shifted *= float(flux[s]) / tot
        aligned[s] = shifted

    offsets = np.stack([alpha_bar, beta_bar], axis=1)
    return aligned, offsets


def compute_aligned_sky_diagnostics(
    model: SgrAResolveModel, theta_draws: np.ndarray
) -> Dict[str, Any]:
    """Compute Phase 6.1 translation-aligned sky diagnostics:
      - Per-draw d_ring mean +/- s.d.
      - d_ring on raw posterior mean image E_raw[I]
      - d_ring on translation-aligned posterior mean image E_aligned[I]
      - Mean raw & aligned 48x48 sky images (fraction of total flux / px).
    """
    th_np = np.asarray(theta_draws, dtype=np.float64)
    img_chunks = []
    for i0 in range(0, th_np.shape[0], 512):
        i1 = min(i0 + 512, th_np.shape[0])
        img_chunks.append(
            np.asarray(model.sky_images_batch(jnp.asarray(th_np[i0:i1], dtype=jnp.float64)))
        )
    imgs = np.concatenate(img_chunks, axis=0)  # (S, 48, 48)

    d_draws = ring_diameter_from_images(model, imgs)
    mean_raw = np.mean(imgs, axis=0)
    d_mean_raw = float(ring_diameter_from_images(model, mean_raw)[0])

    imgs_aligned, offsets = align_sky_images_to_center(model, imgs)
    mean_aligned = np.mean(imgs_aligned, axis=0)
    d_mean_aligned = float(ring_diameter_from_images(model, mean_aligned)[0])
    centroid_r = np.hypot(offsets[:, 0], offsets[:, 1])

    return {
        "d_ring_draws_mean": float(np.mean(d_draws)),
        "d_ring_draws_sd": float(np.std(d_draws, ddof=1)) if len(d_draws) > 1 else 0.0,
        "d_ring_mean_raw": d_mean_raw,
        "d_ring_mean_aligned": d_mean_aligned,
        "centroid_shift_median_uas": float(np.median(centroid_r)),
        "centroid_shift_mean_uas": float(np.mean(centroid_r)),
        "mean_img_raw": mean_raw,
        "mean_img_aligned": mean_aligned,
        "d_ring_per_draw": d_draws,
    }


def benchmark_fwd_vs_vg(
    model: SgrAResolveModel,
    n_particles: int = 64,
    n_iters: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Benchmark 1,000 batched forward-only calls vs. 1,000 batched value_and_grad calls (§7.4)."""
    xi = 0.1 * jax.random.normal(
        jax.random.PRNGKey(int(seed)), shape=(n_particles, model.k), dtype=jnp.float64
    )
    ell0 = model.ell_train_batch(xi)
    s0 = jax.scipy.special.logsumexp(ell0, axis=0) - math.log(float(n_particles))

    @jax.jit
    def _bench_fwd(x_in: jnp.ndarray) -> jnp.ndarray:
        def body(acc, _):
            ell = model.ell_train_batch(x_in)
            return acc + jnp.sum(ell), None

        tot, _ = jax.lax.scan(body, jnp.float64(0.0), None, length=n_iters)
        return tot

    @jax.jit
    def _bench_vg(x_in: jnp.ndarray, s_in: jnp.ndarray) -> jnp.ndarray:
        def body(acc, _):
            u, g, _ = model.U_s_and_grad_batch(x_in, s_in)
            return acc + jnp.sum(u) + jnp.sum(g), None

        tot, _ = jax.lax.scan(body, jnp.float64(0.0), None, length=n_iters)
        return tot

    # Warmup JIT compilation
    jax.block_until_ready(_bench_fwd(xi))
    jax.block_until_ready(_bench_vg(xi, s0))

    # Timed runs (average of 3 trials for clean precision)
    fwd_times, vg_times = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(_bench_fwd(xi))
        fwd_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        jax.block_until_ready(_bench_vg(xi, s0))
        vg_times.append(time.perf_counter() - t1)

    fwd_sec = float(np.median(fwd_times))
    vg_sec = float(np.median(vg_times))
    c_vg = vg_sec / max(fwd_sec, 1e-12)
    return {
        "n_particles": int(n_particles),
        "n_iters": int(n_iters),
        "fwd_sec": fwd_sec,
        "vg_sec": vg_sec,
        "fwd_ms_per_call": 1000.0 * fwd_sec / float(n_iters),
        "vg_ms_per_call": 1000.0 * vg_sec / float(n_iters),
        "c_vg": float(c_vg),
    }
