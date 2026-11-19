"""Offline Non-Reversible Parallel Tempering (NRPT-pHMC) evaluator and Bayesian samplers (§7.2, §8).

Uses:
  - Centered SO(2)-symmetric radial ring reference Pi_ref = N(xi_sym, I_k)
  - 473 x 473 low-frequency block-eigenspace + 1,831 high-frequency diagonal Split-Prior HMC
  - Deterministic step-based DEO round budgets (L_eval = 4 leapfrog steps/round):
      * Standard checkpoints (t >= 1,000): M_rep = 12, 1,000 warm-up + 4,500 retained DEO rounds
      * Matched-Bayes, Original-Bayes & t = 0: M_rep = 20, 1,500 warm-up + 4,500 retained DEO rounds
  - Non-fatal resolution logging (`unresolved = True` iff |G^(1) - G^(2)| > 2.5 * SE or min_swap < 0.20)
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Dict, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, logsumexp
from scipy.stats import norm

from pro_efp.core import bank_log_mu_hat
from pro_efp.kernels import init_dual_averaging, update_dual_averaging
from pro_efp.sgra.model import DIM_K, GRID_N, SgrAResolveModel

if TYPE_CHECKING:
    from pro_efp.sgra.warmstart import WarmStartBundle


_NRPT_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _build_low_high_partition(r_cut: float = 12.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(GRID_N, dtype=np.float64)
    mt = np.minimum(idx, float(GRID_N) - idx)
    mx, my = np.meshgrid(mt, mt, indexing="ij")
    kr = np.hypot(mx, my).reshape(-1)
    idx_low = np.where(kr <= r_cut)[0].astype(np.int32)
    idx_high = np.where(kr > r_cut)[0].astype(np.int32)
    inv_perm = np.empty(DIM_K, dtype=np.int32)
    inv_perm[idx_low] = np.arange(len(idx_low), dtype=np.int32)
    inv_perm[idx_high] = len(idx_low) + np.arange(len(idx_high), dtype=np.int32)
    return idx_low, idx_high, inv_perm


IDX_LOW, IDX_HIGH, INV_PERM = _build_low_high_partition(12.2)
K_LOW = int(len(IDX_LOW))    # 473
K_HIGH = int(len(IDX_HIGH))  # 1831


def build_symmetric_ring_ref(
    model: SgrAResolveModel, xi_map: np.ndarray, damping: float = 0.85
) -> np.ndarray:
    """Project xi_map onto smooth azimuthally symmetric (SO(2)-invariant) low-frequency radial ring modes."""
    w_1d = np.asarray(model.W_1d, dtype=np.float64)
    t_spec = np.asarray(model.T_spec, dtype=np.float64)
    field_map = w_1d @ (t_spec * np.asarray(xi_map, dtype=np.float64).reshape(GRID_N, GRID_N)) @ w_1d

    ag, bg = np.meshgrid(model.alpha_uas, model.beta_uas, indexing="ij")
    r_flat = np.hypot(ag, bg).reshape(-1)
    w_rad = np.exp(-0.5 * np.square((r_flat[:, None] - r_flat[None, :]) / 3.0))
    w_rad /= np.sum(w_rad, axis=1, keepdims=True)
    field_sym = (w_rad @ field_map.reshape(-1)).reshape(GRID_N, GRID_N)

    raw_xi_2d = (w_1d @ field_sym @ w_1d) / t_spec
    idx = np.arange(GRID_N, dtype=np.float64)
    mt = np.minimum(idx, float(GRID_N) - idx)
    mx, my = np.meshgrid(mt, mt, indexing="ij")
    low_mask = (np.hypot(mx, my) <= 6.0).astype(np.float64)
    return (damping * low_mask * raw_xi_2d).reshape(DIM_K)


def fit_block_eigenspace_metric(
    g_samples: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Huber-centered 473 x 473 low-frequency eigenspace + 1,831 high-frequency diagonal metric."""
    g_arr = np.asarray(g_samples, dtype=np.float64)
    finite_rows = np.all(np.isfinite(g_arr), axis=1)
    if not np.any(finite_rows):
        return (
            np.eye(K_LOW, dtype=np.float64),
            np.zeros(K_LOW, dtype=np.float64),
            np.zeros(K_HIGH, dtype=np.float64),
        )
    if not np.all(finite_rows):
        g_arr = g_arr[finite_rows]
    g_med = np.median(g_arr, axis=0)
    dg = g_arr - g_med[None, :]
    norms = np.linalg.norm(dg, axis=1)
    med_norm = float(np.median(norms))
    scale = np.minimum(1.0, (1.6 * max(med_norm, 1e-8)) / np.maximum(norms, 1e-12))
    dg_clip = dg * scale[:, None]
    dg_clip -= np.mean(dg_clip, axis=0, keepdims=True)

    dg_low = dg_clip[:, IDX_LOW]
    cov_emp = (dg_low.T @ dg_low) / float(max(len(dg_clip) - 1, 1))
    # Gentle diagonal shrinkage floor so finite-sample nullspace directions on shifted rings stay stable
    med_g2_low = np.median(np.square(g_arr[:, IDX_LOW]), axis=0) / 0.454936
    diag_floor = np.clip(0.20 * med_g2_low, 0.0, 24.0)
    cov_low = 0.85 * cov_emp + np.diag(diag_floor)
    lam_low, q_low = np.linalg.eigh(cov_low)
    lam_low = np.clip(lam_low, 0.0, 50_000.0)

    dg_high = dg_clip[:, IDX_HIGH]
    var_emp_h = np.mean(np.square(dg_high), axis=0)
    med_g2_high = np.median(np.square(g_arr[:, IDX_HIGH]), axis=0) / 0.454936
    diag_floor_h = np.clip(0.20 * med_g2_high, 0.0, 15.0)
    var_high = np.clip(0.85 * var_emp_h + diag_floor_h, 0.0, 120.0)

    return (
        np.asarray(q_low, dtype=np.float64),
        np.asarray(lam_low, dtype=np.float64),
        np.asarray(var_high, dtype=np.float64),
    )


def compute_rank_split_rhat_and_bulk_ess(chains_2d: np.ndarray) -> Tuple[float, float]:
    """Compute Vehtari et al. (2021) rank-normalized split-Rhat and Geyer multi-lag bulk ESS."""
    arr = np.asarray(chains_2d, dtype=np.float64)
    k_ch, m_dr = arr.shape
    half = m_dr // 2
    if half < 4:
        return float("nan"), float("nan")
    split = np.concatenate([arr[:, :half], arr[:, 2 * half - half : 2 * half]], axis=0)
    m_split, n_len = split.shape
    total_n = m_split * n_len

    flat = split.reshape(-1)
    ranks = np.argsort(np.argsort(flat)).astype(np.float64) + 1.0
    z_scores = norm.ppf((ranks - 0.375) / (float(total_n) + 0.25)).reshape(m_split, n_len)

    ch_means = np.mean(z_scores, axis=1)
    ch_vars = np.var(z_scores, axis=1, ddof=1)
    w_var = float(np.mean(ch_vars))
    b_var = float(n_len * np.var(ch_means, ddof=1))
    if w_var <= 1e-30:
        return 1.0, float(total_n)
    var_hat = ((n_len - 1.0) / float(n_len)) * w_var + (1.0 / float(n_len)) * b_var
    rhat = math.sqrt(max(var_hat / w_var, 0.0))

    centered = z_scores - ch_means[:, None]
    n_fft = 1 << (2 * n_len - 1).bit_length()
    fft_c = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_c * np.conj(fft_c), n=n_fft, axis=1)[:, :n_len] / float(n_len)
    mean_acov = np.mean(acov, axis=0)
    rho_hat = 1.0 - (w_var - mean_acov) / max(var_hat, 1e-30)

    max_pairs = (n_len - 1) // 2
    tau_sum = -1.0
    prev_p = float("inf")
    for p_idx in range(max_pairs):
        pair_val = float(rho_hat[2 * p_idx] + rho_hat[2 * p_idx + 1])
        if pair_val <= 0.0:
            break
        pair_val = min(pair_val, prev_p)
        tau_sum += 2.0 * pair_val
        prev_p = pair_val

    tau_act = max(tau_sum, 1.0 / float(total_n))
    ess = float(total_n) / tau_act
    return float(rhat), float(min(ess, float(total_n)))


def compute_gaussian_mixture_crps(
    mod_amps_draws: np.ndarray,
    obs_amps: np.ndarray,
    obs_sigmas: np.ndarray,
    max_subsample: int = 512,
) -> float:
    """Exact closed-form CRPS for an equal-weight Gaussian mixture predictive distribution
    (Gneiting & Raftery 2007 Eq. 21 / Grimit et al. 2006) averaged across held-out amplitudes.
    """
    s_tot, n_amp = mod_amps_draws.shape
    if s_tot > max_subsample:
        idx = np.linspace(0, s_tot - 1, max_subsample, dtype=np.int64)
        mu_s = mod_amps_draws[idx]
    else:
        mu_s = mod_amps_draws
    s_cnt = mu_s.shape[0]

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def _folded_abs_mean(diff: np.ndarray, std: np.ndarray) -> np.ndarray:
        z = diff / std
        cdf_2m1 = erf(z * inv_sqrt2)
        pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
        return std * (z * cdf_2m1 + 2.0 * pdf)

    term1 = np.mean(_folded_abs_mean(obs_amps[None, :] - mu_s, obs_sigmas[None, :]), axis=0)

    std_pair = math.sqrt(2.0) * obs_sigmas
    term2 = np.zeros(n_amp, dtype=np.float64)
    chunk = 64
    for i0 in range(0, s_cnt, chunk):
        i1 = min(i0 + chunk, s_cnt)
        diff_blk = mu_s[i0:i1, None, :] - mu_s[None, :, :]
        term2 += np.sum(_folded_abs_mean(diff_blk, std_pair[None, None, :]), axis=(0, 1))
    term2 /= 2.0 * float(s_cnt * s_cnt)

    return float(np.mean(term1 - term2))


def estimate_log_z_bar_and_ss(
    delta_psi_draws: np.ndarray, betas: np.ndarray
) -> Tuple[float, float]:
    """Compute BAR and stepping-stone estimates of log Z_1 - log Z_0 = A(eta(z))."""
    m_rep = len(betas) - 1
    flat = delta_psi_draws.reshape(-1, m_rep + 1)
    n_s = flat.shape[0]
    log_n = math.log(float(n_s))

    log_z_ss = 0.0
    log_z_bar = 0.0

    for m in range(m_rep):
        db = float(betas[m + 1] - betas[m])
        u_fwd = db * flat[:, m]
        u_rev = db * flat[:, m + 1]

        dz_ss = float(logsumexp(u_fwd) - log_n)
        log_z_ss += dz_ss

        dz_rev = -float(logsumexp(-u_rev) - log_n)
        if not (math.isfinite(dz_ss) and math.isfinite(dz_rev)):
            dz_bar = dz_ss
        else:
            lo = min(dz_ss, dz_rev) - 5.0
            hi = max(dz_ss, dz_rev) + 5.0

            def _bar_obj(c_val: float) -> float:
                x_f = np.clip(c_val - u_fwd, -500.0, 500.0)
                x_r = np.clip(u_rev - c_val, -500.0, 500.0)
                s_f = float(np.sum(1.0 / (1.0 + np.exp(x_f))))
                s_r = float(np.sum(1.0 / (1.0 + np.exp(x_r))))
                return s_f - s_r

            try:
                dz_bar = float(brentq(_bar_obj, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=500))
            except (ValueError, RuntimeError):
                dz_bar = dz_ss
        log_z_bar += dz_bar

    return log_z_bar, log_z_ss


def _adapt_nrpt_betas_nonsat(
    betas: np.ndarray, mean_sw: np.ndarray, dpsi_mat: np.ndarray
) -> np.ndarray:
    """Non-saturating Syed et al. (2022) monotone schedule update equalizing adjacent swap barriers."""
    m_rep = len(betas) - 1
    db = betas[1:] - betas[:-1]
    rej = np.clip(1.0 - np.asarray(mean_sw, dtype=np.float64), 0.03, 0.98)
    diff_dpsi = np.nan_to_num(
        dpsi_mat[:, :-1] - dpsi_mat[:, 1:], nan=0.0, posinf=1e6, neginf=-1e6
    )
    med_abs_dpsi = np.median(np.abs(diff_dpsi), axis=0)
    work = db * med_abs_dpsi
    w = rej + 0.35 * np.sqrt(np.maximum(0.0, work - 0.6))
    cum = np.concatenate([[0.0], np.cumsum(w)])
    cum_norm = cum / cum[-1]
    u_grid = np.linspace(0.0, 1.0, m_rep + 1, dtype=np.float64)
    new_b = np.interp(u_grid, cum_norm, betas)
    eps_b = 1e-7
    blended_int = (
        np.exp(0.25 * np.log(betas[1:-1] + eps_b) + 0.75 * np.log(new_b[1:-1] + eps_b)) - eps_b
    )
    out = np.empty_like(betas)
    out[0] = 0.0
    out[-1] = 1.0
    out[1:-1] = np.clip(blended_int, 1e-6, 1.0 - 1e-6)
    return np.maximum.accumulate(out)


def _get_compiled_nrpt_kernels(
    model: SgrAResolveModel,
    mode: str,
    n_ladders: int,
    m_rep: int,
    l_eval: int,
):
    """Build and cache JIT-compiled warm-up epoch and retained-block kernels for NRPT-pHMC."""
    cache_key = (id(model), mode, int(n_ladders), int(m_rep), int(l_eval))
    if cache_key in _NRPT_JIT_CACHE:
        return _NRPT_JIT_CACHE[cache_key]

    n_mcmc = n_ladders * m_rep
    k_dim = model.k
    idx_low_j = jnp.asarray(IDX_LOW)
    idx_high_j = jnp.asarray(IDX_HIGH)
    inv_perm_j = jnp.asarray(INV_PERM)
    eps_cap = 1.50 / float(l_eval)

    def _eval_ug(x_flat: jnp.ndarray, aux_param: jnp.ndarray):
        if mode == "tilt":
            return model.U_s_and_grad_batch(x_flat, aux_param)
        if mode == "bayes":
            return model.bayes_data_pot_and_grad_batch(x_flat, aux_param)
        raise ValueError(f"Unknown NRPT mode: {mode}")

    @jax.jit
    def init_state_fn(xi_all: jnp.ndarray, aux_param: jnp.ndarray):
        flat = xi_all.reshape(n_ladders * (m_rep + 1), k_dim)
        u_f, g_f, ell_f = _eval_ug(flat, aux_param)
        return (
            u_f.reshape(n_ladders, m_rep + 1),
            g_f.reshape(n_ladders, m_rep + 1, k_dim),
            ell_f.reshape(n_ladders, m_rep + 1, model.n_train),
        )

    def _one_nrpt_round(
        round_idx: jnp.ndarray,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ell_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        eps_vec: jnp.ndarray,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
        u8_ref_low: jnp.ndarray,
        top8_ref_sd: jnp.ndarray,
        aux_param: jnp.ndarray,
    ):
        rk = jax.random.fold_in(base_key, round_idx)
        k_ref, k_vel, k_mh, k_sw = jax.random.split(rk, 4)

        tau8_m1 = (1.0 / (top8_ref_sd * top8_ref_sd)) - 1.0
        log_det_half = 8.0 * jnp.log(top8_ref_sd)

        # 1. Exact i.i.d. regeneration at beta_0 = 0 from Pi_ref = N(xi_ref, I_k + (sd^2 - 1) U_8 U_8^T)
        z_ref0 = jax.random.normal(k_ref, (n_ladders, k_dim), dtype=jnp.float64)
        proj_z0 = z_ref0[:, idx_low_j] @ u8_ref_low
        z_ref0 = z_ref0.at[:, idx_low_j].add((top8_ref_sd - 1.0) * (proj_z0 @ u8_ref_low.T))
        xi_0 = xi_ref[None, :] + z_ref0
        u_0, g_0, ell_0 = _eval_ug(xi_0, aux_param)
        bad_0 = (~jnp.isfinite(u_0)) | jnp.any(~jnp.isfinite(g_0), axis=1)
        u_0 = jnp.where(bad_0, jnp.float64(1e12), u_0)
        g_0 = jnp.where(bad_0[:, None], jnp.zeros_like(g_0), g_0)
        dir_0 = jnp.ones((n_ladders,), dtype=jnp.int32)

        # 2. Analytical Gaussian-Split HMC in 473x473 low-k eigenspace + 1,831 high-k diagonal
        b_pos = betas[1:]  # (M,)
        c_bm = (1.0 - b_pos)[:, None] * xi_ref[None, :]  # (M, k)
        c_low_f = jnp.broadcast_to(
            c_bm[:, idx_low_j][None, :, :], (n_ladders, m_rep, K_LOW)
        ).reshape(n_mcmc, K_LOW)
        c_high_f = jnp.broadcast_to(
            c_bm[:, idx_high_j][None, :, :], (n_ladders, m_rep, K_HIGH)
        ).reshape(n_mcmc, K_HIGH)

        om_low_m = jax.lax.rsqrt(1.0 + b_pos[:, None] * lam_low[None, :])
        om_high_m = jax.lax.rsqrt(1.0 + b_pos[:, None] * var_high[None, :])

        ang_low_f = jnp.broadcast_to(
            (eps_vec[:, None] * om_low_m)[None, :, :], (n_ladders, m_rep, K_LOW)
        ).reshape(n_mcmc, K_LOW)
        ang_high_f = jnp.broadcast_to(
            (eps_vec[:, None] * om_high_m)[None, :, :], (n_ladders, m_rep, K_HIGH)
        ).reshape(n_mcmc, K_HIGH)
        cos_l, sin_l = jnp.cos(ang_low_f), jnp.sin(ang_low_f)
        cos_h, sin_h = jnp.cos(ang_high_f), jnp.sin(ang_high_f)

        kick_l_unit = jnp.broadcast_to(
            (0.5 * eps_vec[:, None] * om_low_m)[None, :, :],
            (n_ladders, m_rep, K_LOW),
        ).reshape(n_mcmc, K_LOW)
        kick_h = jnp.broadcast_to(
            (0.5 * eps_vec[:, None] * b_pos[:, None] * om_high_m)[None, :, :],
            (n_ladders, m_rep, K_HIGH),
        ).reshape(n_mcmc, K_HIGH)
        b_flat = jnp.broadcast_to(b_pos[None, :], (n_ladders, m_rep)).reshape(n_mcmc)
        one_m_b_tau = (1.0 - b_flat) * tau8_m1
        xi_ref_low = xi_ref[idx_low_j]

        xi_m_curr = xi_all[:, 1:, :].reshape(n_mcmc, k_dim)
        u_m_curr = u_all[:, 1:].reshape(n_mcmc)
        g_m_curr = g_all[:, 1:, :].reshape(n_mcmc, k_dim)
        ell_m_curr = ell_all[:, 1:, :].reshape(n_mcmc, model.n_train)

        y_eig_0 = (xi_m_curr[:, idx_low_j] - c_low_f) @ q_low
        y_high_0 = xi_m_curr[:, idx_high_j] - c_high_f
        vu_0 = jax.random.normal(k_vel, (n_mcmc, k_dim), dtype=jnp.float64)
        u_eig_0 = vu_0[:, :K_LOW]
        u_high_0 = vu_0[:, K_LOW:]

        def _ref_corr_grad_low(xl_batch: jnp.ndarray) -> jnp.ndarray:
            proj = (xl_batch - xi_ref_low[None, :]) @ u8_ref_low
            return (one_m_b_tau[:, None] * proj) @ u8_ref_low.T

        def _ref_corr_pot(xl_batch: jnp.ndarray) -> jnp.ndarray:
            proj = (xl_batch - xi_ref_low[None, :]) @ u8_ref_low
            return 0.5 * one_m_b_tau * jnp.sum(proj * proj, axis=1)

        def lf_body(carry, _):
            ye, ue, yh, uh, xl_c, g_c, _, _ = carry
            g_low_tot = b_flat[:, None] * g_c[:, idx_low_j] + _ref_corr_grad_low(xl_c)
            ge = g_low_tot @ q_low
            gh = g_c[:, idx_high_j]
            ue_h = ue - kick_l_unit * ge
            uh_h = uh - kick_h * gh

            ye_n = cos_l * ye + sin_l * ue_h
            ue_r = -sin_l * ye + cos_l * ue_h
            yh_n = cos_h * yh + sin_h * uh_h
            uh_r = -sin_h * yh + cos_h * uh_h

            xl_n = c_low_f + ye_n @ q_low.T
            xh_n = c_high_f + yh_n
            x_n = jnp.concatenate([xl_n, xh_n], axis=1)[:, inv_perm_j]
            u_n, g_n, ell_n = _eval_ug(x_n, aux_param)

            g_low_tot_n = b_flat[:, None] * g_n[:, idx_low_j] + _ref_corr_grad_low(xl_n)
            ge_n = g_low_tot_n @ q_low
            gh_n = g_n[:, idx_high_j]
            ue_n = ue_r - kick_l_unit * ge_n
            uh_n = uh_r - kick_h * gh_n
            return (ye_n, ue_n, yh_n, uh_n, xl_n, g_n, u_n, ell_n), None

        xl_0 = xi_m_curr[:, idx_low_j]
        (ye_p, ue_p, yh_p, uh_p, xl_p, g_m_prop, u_m_prop, ell_m_prop), _ = jax.lax.scan(
            lf_body,
            (y_eig_0, u_eig_0, y_high_0, u_high_0, xl_0, g_m_curr, u_m_curr, ell_m_curr),
            None,
            length=l_eval,
        )
        xi_m_prop = jnp.concatenate([xl_p, c_high_f + yh_p], axis=1)[:, inv_perm_j]

        h_curr = (
            b_flat * u_m_curr
            + _ref_corr_pot(xl_0)
            + 0.5 * (jnp.sum(y_eig_0 * y_eig_0, axis=1) + jnp.sum(y_high_0 * y_high_0, axis=1))
            + 0.5 * (jnp.sum(u_eig_0 * u_eig_0, axis=1) + jnp.sum(u_high_0 * u_high_0, axis=1))
        )
        h_prop = (
            b_flat * u_m_prop
            + _ref_corr_pot(xl_p)
            + 0.5 * (jnp.sum(ye_p * ye_p, axis=1) + jnp.sum(yh_p * yh_p, axis=1))
            + 0.5 * (jnp.sum(ue_p * ue_p, axis=1) + jnp.sum(uh_p * uh_p, axis=1))
        )
        log_a = h_curr - h_prop
        acc_hmc = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        acc_mask = jax.random.uniform(k_mh, (n_mcmc,), dtype=jnp.float64) < acc_hmc

        xi_m_next = jnp.where(acc_mask[:, None], xi_m_prop, xi_m_curr).reshape(
            n_ladders, m_rep, k_dim
        )
        u_m_next = jnp.where(acc_mask, u_m_prop, u_m_curr).reshape(n_ladders, m_rep)
        g_m_next = jnp.where(acc_mask[:, None], g_m_prop, g_m_curr).reshape(
            n_ladders, m_rep, k_dim
        )
        ell_m_next = jnp.where(acc_mask[:, None], ell_m_prop, ell_m_curr).reshape(
            n_ladders, m_rep, model.n_train
        )
        hmc_acc_by_m = jnp.mean(acc_hmc.reshape(n_ladders, m_rep), axis=0)

        xi_full = jnp.concatenate([xi_0[:, None, :], xi_m_next], axis=1)
        u_full = jnp.concatenate([u_0[:, None], u_m_next], axis=1)
        g_full = jnp.concatenate([g_0[:, None, :], g_m_next], axis=1)
        ell_full = jnp.concatenate([ell_0[:, None, :], ell_m_next], axis=1)
        dir_full = jnp.concatenate([dir_0[:, None], dir_tag[:, 1:]], axis=1)

        # 3. Exact normalized tilt difference Delta_psi(xi) = log pi_0(xi) - U(xi) - log pi_ref(xi)
        ref_norm2_half = 0.5 * jnp.sum(xi_ref * xi_ref)
        diff_full_low = xi_full[:, :, idx_low_j] - xi_ref_low[None, None, :]
        proj_full = jnp.einsum("lmj,jr->lmr", diff_full_low, u8_ref_low)
        quad_u8 = jnp.sum(proj_full * proj_full, axis=-1)
        dpsi = (
            -jnp.einsum("lmk,k->lm", xi_full, xi_ref)
            + ref_norm2_half
            + 0.5 * tau8_m1 * quad_u8
            + log_det_half
            - u_full
        )

        # 4. Deterministic Even-Odd (DEO) Swaps
        db_vec = betas[1:] - betas[:-1]
        log_sw = db_vec[None, :] * (dpsi[:, :-1] - dpsi[:, 1:])
        sw_prob = jnp.where(
            jnp.isnan(log_sw), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_sw, 0.0)))
        )

        parity = round_idx % 2
        active = (jnp.arange(m_rep) % 2) == parity
        do_sw = active[None, :] & (
            jax.random.uniform(k_sw, (n_ladders, m_rep), dtype=jnp.float64) < sw_prob
        )

        base_idx = jnp.broadcast_to(jnp.arange(m_rep + 1)[None, :], (n_ladders, m_rep + 1))
        sh_r = jnp.concatenate([do_sw, jnp.zeros((n_ladders, 1), dtype=jnp.bool_)], axis=1)
        sh_l = jnp.concatenate([jnp.zeros((n_ladders, 1), dtype=jnp.bool_), do_sw], axis=1)
        perm = base_idx + sh_r.astype(jnp.int32) - sh_l.astype(jnp.int32)

        g2 = perm[:, :, None]
        xi_sw = jnp.take_along_axis(xi_full, g2, axis=1)
        u_sw = jnp.take_along_axis(u_full, perm, axis=1)
        g_sw = jnp.take_along_axis(g_full, g2, axis=1)
        ell_sw = jnp.take_along_axis(ell_full, g2, axis=1)
        dir_sw = jnp.take_along_axis(dir_full, perm, axis=1)

        reached_top = dir_sw[:, -1] == 1
        dir_sw = dir_sw.at[:, -1].set(jnp.where(reached_top, -1, dir_sw[:, -1]))
        rt_inc = (dir_sw[:, 0] == -1).astype(jnp.int32)
        dir_sw = dir_sw.at[:, 0].set(1)

        return (
            xi_sw,
            u_sw,
            g_sw,
            ell_sw,
            dir_sw,
            dpsi,
            jnp.mean(sw_prob, axis=0),
            hmc_acc_by_m,
            rt_inc,
        )

    def run_warmup_epoch(
        start_round: jnp.ndarray,
        n_rounds: int,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ell_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        da_state,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
        u8_ref_low: jnp.ndarray,
        top8_ref_sd: jnp.ndarray,
        aux_param: jnp.ndarray,
    ):
        def body(carry, off):
            x_c, u_c, g_c, ell_c, d_c, da_c = carry
            eps_v = jnp.clip(jnp.exp(da_c.log_step), 1e-4, eps_cap)
            x_n, u_n, g_n, ell_n, d_n, dpsi_n, sw_m, hmc_m, _ = _one_nrpt_round(
                start_round + off,
                base_key,
                x_c,
                u_c,
                g_c,
                ell_c,
                d_c,
                betas,
                eps_v,
                xi_ref,
                q_low,
                lam_low,
                var_high,
                u8_ref_low,
                top8_ref_sd,
                aux_param,
            )
            da_n = jax.vmap(
                lambda s, a: update_dual_averaging(s, a, target_accept=0.72, active=True)
            )(da_c, hmc_m)
            return (x_n, u_n, g_n, ell_n, d_n, da_n), (sw_m, dpsi_n, g_n[:, -1, :])

        (x_o, u_o, g_o, ell_o, d_o, da_o), (sw_h, dpsi_h, g_top_h) = jax.lax.scan(
            body,
            (xi_all, u_all, g_all, ell_all, dir_tag, da_state),
            jnp.arange(n_rounds, dtype=jnp.int32),
        )
        return x_o, u_o, g_o, ell_o, d_o, da_o, jnp.mean(sw_h, axis=0), dpsi_h[-1], g_top_h

    def run_retained_block(
        start_round: jnp.ndarray,
        n_rounds: int,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ell_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        eps_frozen: jnp.ndarray,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
        u8_ref_low: jnp.ndarray,
        top8_ref_sd: jnp.ndarray,
        aux_param: jnp.ndarray,
    ):
        def body(carry, off):
            x_c, u_c, g_c, ell_c, d_c, rt_acc, sw_acc, hmc_acc = carry
            r_idx = start_round + off
            jit_k = jax.random.fold_in(jax.random.fold_in(base_key, 888_888), r_idx)
            eps_j = jnp.minimum(
                eps_frozen
                * jax.random.uniform(
                    jit_k, (m_rep,), dtype=jnp.float64, minval=0.85, maxval=1.15
                ),
                eps_cap,
            )
            x_n, u_n, g_n, ell_n, d_n, dpsi_pre, sw_m, hmc_m, rt_inc = _one_nrpt_round(
                r_idx,
                base_key,
                x_c,
                u_c,
                g_c,
                ell_c,
                d_c,
                betas,
                eps_j,
                xi_ref,
                q_low,
                lam_low,
                var_high,
                u8_ref_low,
                top8_ref_sd,
                aux_param,
            )
            xi_top = x_n[:, -1, :]
            psi_top = -u_n[:, -1]
            ell_tr_top = ell_n[:, -1, :]
            ell_te_top, amp_te_top = model.ell_test_and_amps_batch(xi_top)
            return (
                x_n,
                u_n,
                g_n,
                ell_n,
                d_n,
                rt_acc + rt_inc,
                sw_acc + sw_m,
                hmc_acc + hmc_m,
            ), (psi_top, ell_tr_top, ell_te_top, amp_te_top, dpsi_pre, xi_top)

        init_c = (
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            jnp.zeros((n_ladders,), dtype=jnp.int32),
            jnp.zeros((m_rep,), dtype=jnp.float64),
            jnp.zeros((m_rep,), dtype=jnp.float64),
        )
        (x_o, u_o, g_o, ell_o, d_o, rt_tot, sw_tot, hmc_tot), outs = jax.lax.scan(
            body, init_c, jnp.arange(n_rounds, dtype=jnp.int32)
        )
        return (
            x_o,
            u_o,
            g_o,
            ell_o,
            d_o,
            rt_tot,
            sw_tot / float(n_rounds),
            hmc_tot / float(n_rounds),
            outs,
        )

    warm_jit = jax.jit(run_warmup_epoch, static_argnums=(1,))
    ret_jit = jax.jit(run_retained_block, static_argnums=(1,))
    _NRPT_JIT_CACHE[cache_key] = (init_state_fn, warm_jit, ret_jit)
    return init_state_fn, warm_jit, ret_jit


def _run_nrpt_pass(
    model: SgrAResolveModel,
    xi_map: np.ndarray,
    mode: str,
    aux_param: np.ndarray | float,
    bank_theta: np.ndarray,
    n_warmup: int,
    n_retained: int,
    m_rep: int,
    l_eval: int = 4,
    n_cohorts: int = 2,
    c_per_cohort: int = 8,
    top8_ref_sd: float = 1.0,
    u8_ref_low: np.ndarray | None = None,
    eval_seed: int = 12345,
    init_betas: np.ndarray | None = None,
    init_eps: np.ndarray | None = None,
    n_thin_thetas: int = 2000,
) -> Dict[str, Any]:
    """Execute one full NRPT-pHMC pass with fixed deterministic DEO round counts."""
    t0 = time.perf_counter()
    n_ladders = n_cohorts * c_per_cohort
    init_jit, warm_jit, ret_jit = _get_compiled_nrpt_kernels(
        model, mode, n_ladders=n_ladders, m_rep=m_rep, l_eval=l_eval
    )

    xi_sym_np = build_symmetric_ring_ref(model, xi_map, damping=0.85)
    xi_ref_j = jnp.asarray(xi_sym_np, dtype=jnp.float64)
    aux_j = jnp.asarray(aux_param, dtype=jnp.float64)

    rng = np.random.default_rng(int(eval_seed))
    bank_np = np.asarray(bank_theta, dtype=np.float64)
    n_bank = bank_np.shape[0]

    # Initial 473x473 block metric from bank + jittered bank (128 draws)
    sub_b = bank_np[rng.integers(0, n_bank, size=64)]
    ens0 = np.concatenate([sub_b, sub_b + 0.08 * rng.standard_normal(sub_b.shape)], axis=0)
    if mode == "tilt":
        _, g_ens0, _ = model.U_s_and_grad_batch(jnp.asarray(ens0, dtype=jnp.float64), aux_j)
    else:
        _, g_ens0, _ = model.bayes_data_pot_and_grad_batch(
            jnp.asarray(ens0, dtype=jnp.float64), aux_j
        )
    q_low_np, lam_low_np, var_high_np = fit_block_eigenspace_metric(np.asarray(g_ens0))

    # Frozen top-8 low-frequency reference subspace for Pi_ref (never mutated during warmup)
    u8_ref_low_np = (
        np.asarray(u8_ref_low, dtype=np.float64)
        if u8_ref_low is not None
        else np.asarray(q_low_np[:, -8:], dtype=np.float64)
    )
    if u8_ref_low_np.shape != (K_LOW, 8):
        raise ValueError(f"Expected u8_ref_low shape ({K_LOW}, 8), got {u8_ref_low_np.shape}")
    u8_ref_low_j = jnp.asarray(u8_ref_low_np, dtype=jnp.float64)
    top8_ref_sd_f = float(top8_ref_sd)
    top8_ref_sd_j = jnp.float64(top8_ref_sd_f)

    # Initial beta schedule (warm-started from previous checkpoint if provided)
    if init_betas is not None and len(init_betas) == m_rep + 1:
        betas_np = np.asarray(init_betas, dtype=np.float64).copy()
        betas_np[0] = 0.0
        betas_np[-1] = 1.0
    elif mode == "bayes":
        betas_np = np.empty(m_rep + 1, dtype=np.float64)
        betas_np[0] = 0.0
        betas_np[1:] = np.geomspace(8e-5, 1.0, m_rep)
        betas_np[-1] = 1.0
    else:
        betas_np = np.power(np.linspace(0.0, 1.0, m_rep + 1), 2.5 if m_rep >= 18 else 2.2)
        betas_np[0] = 0.0
        betas_np[-1] = 1.0

    # Cohort 1 (ladders 0..c_per_cohort-1): Blind Reference-Seeded from Pi_ref
    z_coh1 = rng.standard_normal((c_per_cohort, m_rep + 1, model.k))
    if top8_ref_sd_f != 1.0:
        proj1 = z_coh1[:, :, IDX_LOW] @ u8_ref_low_np
        z_coh1[:, :, IDX_LOW] += (top8_ref_sd_f - 1.0) * (proj1 @ u8_ref_low_np.T)
    coh1_init = xi_sym_np[None, None, :] + z_coh1

    # Cohort 2 (ladders c_per_cohort..2*c_per_cohort-1): Bank-Seeded at higher betas from bank_theta
    coh2_init = np.empty((c_per_cohort, m_rep + 1, model.k), dtype=np.float64)
    tau8_f = 1.0 / (top8_ref_sd_f * top8_ref_sd_f)
    for c_i in range(c_per_cohort):
        for m_i in range(m_rep + 1):
            b_val = betas_np[m_i]
            b_draw = bank_np[rng.integers(0, n_bank)]
            sd_iso = math.sqrt(max(1.0 - b_val * b_val, 0.0))
            z_c2 = rng.standard_normal(model.k)
            noise_vec = sd_iso * z_c2
            if top8_ref_sd_f != 1.0 and sd_iso > 0.0:
                sd_b_u8 = 1.0 / math.sqrt(b_val + (1.0 - b_val) * tau8_f)
                proj2 = z_c2[IDX_LOW] @ u8_ref_low_np
                noise_vec[IDX_LOW] += sd_iso * (sd_b_u8 - 1.0) * (proj2 @ u8_ref_low_np.T)
            coh2_init[c_i, m_i] = (
                (1.0 - b_val) * xi_sym_np + noise_vec + b_val * b_draw
            )

    xi_all = jnp.asarray(np.concatenate([coh1_init, coh2_init], axis=0), dtype=jnp.float64)
    u_all, g_all, ell_all = init_jit(xi_all, aux_j)
    dir_tag = jnp.zeros((n_ladders, m_rep + 1), dtype=jnp.int32).at[:, 0].set(1)

    eps_cap = 1.50 / float(l_eval)
    if init_eps is not None and len(init_eps) == m_rep:
        eps_start = jnp.clip(jnp.asarray(init_eps, dtype=jnp.float64), 1e-3, eps_cap)
    else:
        eps_start = jnp.full((m_rep,), 0.30, dtype=jnp.float64)
    da_state = jax.vmap(init_dual_averaging)(eps_start)
    base_key = jax.random.PRNGKey(8_000_000 + int(eval_seed))

    # Warm-up epochs of 100 rounds:
    #   - Adapt betas during the first (n_epochs - 2) epochs (800 of 1,000, or 1,200 of 1,500)
    #   - Refresh 473x473 block metric once mid-warmup from stationary top-rung snapshots
    #   - Freeze betas & metric for the final 2-3 epochs so dual averaging settles cleanly
    n_epochs = n_warmup // 100
    freeze_beta_ep = max(2, n_epochs - (3 if n_warmup >= 1500 else 2))
    refresh_metric_ep = max(2, freeze_beta_ep // 2)
    g_hist_collect = [np.asarray(g_ens0)]

    cur_round = 0
    for ep in range(n_epochs):
        if ep == refresh_metric_ep and len(g_hist_collect) > 1:
            g_cat = np.concatenate(g_hist_collect, axis=0)
            q_low_np, lam_low_np, var_high_np = fit_block_eigenspace_metric(g_cat)
            da_state = jax.vmap(init_dual_averaging)(
                jnp.clip(jnp.exp(da_state.log_step), 0.08, eps_cap)
            )
        elif ep == freeze_beta_ep:
            # Reset dual averaging accumulator once betas & metric freeze so log_step_bar averages settled steps
            da_state = jax.vmap(init_dual_averaging)(
                jnp.clip(jnp.exp(da_state.log_step), 0.05, eps_cap)
            )

        (
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            da_state,
            sw_mean,
            dpsi_last,
            g_top_h,
        ) = warm_jit(
            jnp.int32(cur_round),
            100,
            base_key,
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            jnp.asarray(betas_np, dtype=jnp.float64),
            da_state,
            xi_ref_j,
            jnp.asarray(q_low_np, dtype=jnp.float64),
            jnp.asarray(lam_low_np, dtype=jnp.float64),
            jnp.asarray(var_high_np, dtype=jnp.float64),
            u8_ref_low_j,
            top8_ref_sd_j,
            aux_j,
        )
        if 1 <= ep < refresh_metric_ep:
            g_hist_collect.append(np.asarray(g_top_h[9::10]).reshape(-1, model.k))
        if ep < freeze_beta_ep:
            betas_np = _adapt_nrpt_betas_nonsat(
                betas_np, np.asarray(sw_mean), np.asarray(dpsi_last)
            )
        cur_round += 100

    rem_warmup = n_warmup - cur_round
    if rem_warmup > 0:
        xi_all, u_all, g_all, ell_all, dir_tag, da_state, _, _, _ = warm_jit(
            jnp.int32(cur_round),
            rem_warmup,
            base_key,
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            jnp.asarray(betas_np, dtype=jnp.float64),
            da_state,
            xi_ref_j,
            jnp.asarray(q_low_np, dtype=jnp.float64),
            jnp.asarray(lam_low_np, dtype=jnp.float64),
            jnp.asarray(var_high_np, dtype=jnp.float64),
            u8_ref_low_j,
            top8_ref_sd_j,
            aux_j,
        )
        cur_round += rem_warmup

    betas_frozen_j = jnp.asarray(betas_np, dtype=jnp.float64)
    eps_frozen_j = jnp.clip(jnp.exp(da_state.log_step_bar), 1e-4, eps_cap)
    q_low_j = jnp.asarray(q_low_np, dtype=jnp.float64)
    lam_low_j = jnp.asarray(lam_low_np, dtype=jnp.float64)
    var_high_j = jnp.asarray(var_high_np, dtype=jnp.float64)

    # Retained DEO rounds in blocks of up to 100 (handles arbitrary n_retained such as 1,250)
    ret_blk = 100
    n_full_blks = n_retained // ret_blk
    rem_ret = n_retained % ret_blk
    blk_sizes = [ret_blk] * n_full_blks + ([rem_ret] if rem_ret > 0 else [])

    round_stride = max(1, n_retained // max(n_thin_thetas // max(n_ladders, 1), 1))
    psi_list, ell_tr_list, ell_te_list, amp_te_list, dpsi_list = [], [], [], [], []
    xi_pool_list, ell_pool_list, xi_thin_list = [], [], []
    rt_total = np.zeros(n_ladders, dtype=np.int64)
    sw_sum = np.zeros(m_rep, dtype=np.float64)
    hmc_sum = np.zeros(m_rep, dtype=np.float64)

    global_r = 0
    for blk_len in blk_sizes:
        (
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            rt_b,
            sw_b,
            hmc_b,
            outs_b,
        ) = ret_jit(
            jnp.int32(cur_round),
            blk_len,
            base_key,
            xi_all,
            u_all,
            g_all,
            ell_all,
            dir_tag,
            betas_frozen_j,
            eps_frozen_j,
            xi_ref_j,
            q_low_j,
            lam_low_j,
            var_high_j,
            u8_ref_low_j,
            top8_ref_sd_j,
            aux_j,
        )
        psi_b, ell_tr_b, ell_te_b, amp_te_b, dpsi_b, xi_top_b = outs_b
        psi_list.append(np.asarray(psi_b))
        ell_tr_list.append(np.asarray(ell_tr_b))
        ell_te_list.append(np.asarray(ell_te_b))
        amp_te_list.append(np.asarray(amp_te_b))
        dpsi_list.append(np.asarray(dpsi_b))
        xi_pool_list.append(np.asarray(xi_all[:, -1, :]))
        ell_pool_list.append(np.asarray(ell_all[:, -1, :]))

        keep_local = [r for r in range(blk_len) if (global_r + r) % round_stride == 0]
        if keep_local:
            xi_thin_list.append(np.asarray(xi_top_b)[keep_local].reshape(-1, model.k))

        rt_total += np.asarray(rt_b, dtype=np.int64)
        sw_sum += float(blk_len) * np.asarray(sw_b, dtype=np.float64)
        hmc_sum += float(blk_len) * np.asarray(hmc_b, dtype=np.float64)
        cur_round += blk_len
        global_r += blk_len

    elapsed = time.perf_counter() - t0

    psi_draws = np.concatenate(psi_list, axis=0)          # (R, C)
    ell_tr_draws = np.concatenate(ell_tr_list, axis=0)    # (R, C, n_train)
    ell_te_draws = np.concatenate(ell_te_list, axis=0)    # (R, C, n_test)
    amp_te_draws = np.concatenate(amp_te_list, axis=0)    # (R, C, n_amp_test)
    dpsi_draws = np.concatenate(dpsi_list, axis=0)        # (R, C, M+1)
    retained_xi_pool = np.concatenate(xi_pool_list, axis=0)
    retained_ell_pool = np.concatenate(ell_pool_list, axis=0)
    if xi_thin_list:
        thinned_theta_draws = np.concatenate(xi_thin_list, axis=0)
        if thinned_theta_draws.shape[0] > n_thin_thetas:
            sel_t = np.linspace(0, thinned_theta_draws.shape[0] - 1, n_thin_thetas, dtype=np.int64)
            thinned_theta_draws = thinned_theta_draws[sel_t]
    else:
        thinned_theta_draws = retained_xi_pool

    # Subsample up to 256 evenly spaced sky draws for posterior sky visualization
    n_pool_xi = thinned_theta_draws.shape[0]
    sky_idx = np.linspace(0, n_pool_xi - 1, min(256, n_pool_xi), dtype=np.int64)
    sky_draws = thinned_theta_draws[sky_idx]

    psi_chains = psi_draws.T  # (C, R)
    rhat_psi, ess_psi = compute_rank_split_rhat_and_bulk_ess(psi_chains)
    rt_coh1 = int(np.sum(rt_total[:c_per_cohort]))
    rt_coh2 = int(np.sum(rt_total[c_per_cohort:]))
    swap_rates = sw_sum / float(max(n_retained, 1))
    hmc_rates = hmc_sum / float(max(n_retained, 1))
    min_swap = float(np.min(swap_rates))

    log_z_bar, log_z_ss = estimate_log_z_bar_and_ss(dpsi_draws, betas_np)

    return {
        "psi_chains": psi_chains,
        "ell_tr_draws": ell_tr_draws,
        "ell_te_draws": ell_te_draws,
        "amp_te_draws": amp_te_draws,
        "sky_draws": sky_draws,
        "thinned_theta_draws": thinned_theta_draws,
        "retained_xi_pool": retained_xi_pool,
        "retained_ell_pool": retained_ell_pool,
        "betas": betas_np,
        "eps_frozen": np.asarray(eps_frozen_j),
        "swap_rates": swap_rates,
        "hmc_rates": hmc_rates,
        "min_swap_accept": min_swap,
        "round_trips_coh1": rt_coh1,
        "round_trips_coh2": rt_coh2,
        "round_trips_total": rt_coh1 + rt_coh2,
        "rhat_psi": rhat_psi,
        "ess_psi": ess_psi,
        "log_z_bar": log_z_bar,
        "log_z_ss": log_z_ss,
        "n_chains": int(n_ladders),
        "top8_ref_var": float(top8_ref_sd_f * top8_ref_sd_f),
        "m_rep": m_rep,
        "l_eval": l_eval,
        "n_warmup": n_warmup,
        "n_retained": n_retained,
        "elapsed_sec": elapsed,
    }


def _gap_stats_from_chain_log_mu(
    log_mu_chains: np.ndarray, s_vec: np.ndarray
) -> Tuple[float, float, float, float]:
    """Compute (G_debiased, G_plugin, G_u_quad, R_dual) across C chains (shape (C, n_train))."""
    c_cnt = log_mu_chains.shape[0]
    log_r_chains = np.clip(log_mu_chains - s_vec[None, :], -700.0, 340.0)
    r_chains = np.exp(log_r_chains)
    r_bar = np.mean(r_chains, axis=0)
    var_r_bar = np.sum(np.square(r_chains - r_bar[None, :]), axis=0) / float(
        c_cnt * (c_cnt - 1)
    )

    g_plugin = float(np.mean(r_bar - 1.0 - np.log(np.maximum(r_bar, 1e-300))))
    g_debiased = float(
        np.mean(
            r_bar
            - 1.0
            - np.log(np.maximum(r_bar, 1e-300))
            - var_r_bar / (2.0 * np.maximum(r_bar * r_bar, 1e-300))
        )
    )
    g_u_quad = float(0.5 * np.mean(np.square(r_bar - 1.0) - var_r_bar))

    mu_chains = np.exp(np.clip(log_mu_chains, -700.0, 340.0))
    z_vec = np.exp(np.clip(s_vec, -700.0, 340.0))
    mu_bar = np.mean(mu_chains, axis=0)
    var_mu_bar = np.sum(np.square(mu_chains - mu_bar[None, :]), axis=0) / float(
        c_cnt * (c_cnt - 1)
    )
    r_dual = float(np.mean(np.square(mu_bar - z_vec) - var_mu_bar))
    return g_debiased, g_plugin, g_u_quad, r_dual


def _jackknife_se_gap(log_mu_chains: np.ndarray, s_vec: np.ndarray) -> float:
    """Leave-one-chain-out jackknife standard error on G_debiased across C chains."""
    c_cnt = log_mu_chains.shape[0]
    jk_vals = np.empty(c_cnt, dtype=np.float64)
    for c_i in range(c_cnt):
        mask = np.arange(c_cnt) != c_i
        jk_vals[c_i], _, _, _ = _gap_stats_from_chain_log_mu(log_mu_chains[mask], s_vec)
    jk_mean = float(np.mean(jk_vals))
    jk_var = float(((c_cnt - 1.0) / float(c_cnt)) * np.sum(np.square(jk_vals - jk_mean)))
    return math.sqrt(max(jk_var, 0.0))


def _predictive_metrics_from_draws(
    model: SgrAResolveModel,
    ell_tr_draws: np.ndarray,
    ell_te_draws: np.ndarray,
    amp_te_draws: np.ndarray,
) -> Dict[str, Any]:
    """Compute Train/Test Predictive NLLs (overall, amp, cp) and Held-Out Amplitude CRPS."""
    r_cnt, c_cnt, _ = ell_tr_draws.shape
    log_r = math.log(float(r_cnt))
    log_c = math.log(float(c_cnt))

    log_mu_tr_chains = logsumexp(ell_tr_draws, axis=0) - log_r
    log_bar_mu_tr = logsumexp(log_mu_tr_chains, axis=0) - log_c
    rel_tr = np.exp(log_mu_tr_chains - log_bar_mu_tr[None, :]) - 1.0
    rel_var_bar_tr = np.sum(rel_tr * rel_tr, axis=0) / float(c_cnt * (c_cnt - 1))

    train_nll_plugin = float(-np.mean(log_bar_mu_tr))
    train_nll_debiased = float(np.mean(-log_bar_mu_tr - 0.5 * rel_var_bar_tr))

    log_mu_te_chains = logsumexp(ell_te_draws, axis=0) - log_r
    log_bar_mu_te = logsumexp(log_mu_te_chains, axis=0) - log_c
    n_amp_te = model.n_amp_test
    test_nll_overall = float(-np.mean(log_bar_mu_te))
    test_nll_amp = float(-np.mean(log_bar_mu_te[:n_amp_te]))
    test_nll_cp = float(-np.mean(log_bar_mu_te[n_amp_te:]))

    flat_amps = amp_te_draws.reshape(r_cnt * c_cnt, n_amp_te)
    amp_crps = compute_gaussian_mixture_crps(
        flat_amps,
        np.asarray(model.dataset.test_amp_obs, dtype=np.float64),
        np.asarray(model.dataset.test_amp_sigma, dtype=np.float64),
    )

    return {
        "train_nll_debiased": train_nll_debiased,
        "train_nll_plugin": train_nll_plugin,
        "test_nll": test_nll_overall,
        "test_nll_amp": test_nll_amp,
        "test_nll_cp": test_nll_cp,
        "test_amp_crps": amp_crps,
        "log_mu_tr_chains": log_mu_tr_chains,
        "log_mu_te_chains": log_mu_te_chains,
        "log_bar_mu_tr": log_bar_mu_tr,
        "log_bar_mu_te": log_bar_mu_te,
    }


def compute_direct_bank_metrics(
    model: SgrAResolveModel, theta_ckpt: np.ndarray
) -> Dict[str, float]:
    """Compute direct particle-bank Train/Test NLLs & Amplitude CRPS on theta_ckpt."""
    th_bank = np.asarray(theta_ckpt, dtype=np.float64)
    ell_tr_bank = np.asarray(model.ell_train_batch(jnp.asarray(th_bank, dtype=jnp.float64)))
    log_mu_tr_bank = np.asarray(bank_log_mu_hat(jnp.asarray(ell_tr_bank, dtype=jnp.float64)))
    bank_train_nll = float(-np.mean(log_mu_tr_bank))

    ell_te_bank_j, amp_te_bank_j = model.ell_test_and_amps_batch(
        jnp.asarray(th_bank, dtype=jnp.float64)
    )
    log_mu_te_bank = np.asarray(bank_log_mu_hat(ell_te_bank_j))
    n_amp_te = model.n_amp_test
    bank_test_nll = float(-np.mean(log_mu_te_bank))
    bank_test_nll_amp = float(-np.mean(log_mu_te_bank[:n_amp_te]))
    bank_test_nll_cp = float(-np.mean(log_mu_te_bank[n_amp_te:]))
    bank_amp_crps = compute_gaussian_mixture_crps(
        np.asarray(amp_te_bank_j),
        np.asarray(model.dataset.test_amp_obs, dtype=np.float64),
        np.asarray(model.dataset.test_amp_sigma, dtype=np.float64),
    )
    return {
        "bank_train_nll": bank_train_nll,
        "bank_test_nll": bank_test_nll,
        "bank_test_nll_amp": bank_test_nll_amp,
        "bank_test_nll_cp": bank_test_nll_cp,
        "bank_test_amp_crps": bank_amp_crps,
    }


def compute_posterior_predictive_checks(
    model: SgrAResolveModel,
    xi_draws: np.ndarray,
    eval_seed: int = 777,
    n_rep_mc: int = 16,
) -> Dict[str, float]:
    """Compute RESOLVE posterior predictive reduced chi^2_pred and empirical 90% [5%, 95%] coverage
    on both D_train and D_test from retained sky draws (zero extra MCMC).
    """
    xi_j = jnp.asarray(xi_draws, dtype=jnp.float64)
    rng = np.random.default_rng(int(eval_seed))

    def _split_checks(
        split: str,
        amp_obs: np.ndarray,
        amp_sig: np.ndarray,
        cp_obs: np.ndarray,
        cp_kappa: np.ndarray,
    ) -> Tuple[float, float]:
        mod_amp_j, mod_cp_j = model.observables_batch(xi_j, split=split)
        mod_amp = np.asarray(mod_amp_j, dtype=np.float64)  # (S, n_amp)
        mod_cp = np.asarray(mod_cp_j, dtype=np.float64)    # (S, n_cp)
        s_cnt = mod_amp.shape[0]

        # 1. Visibility amplitudes: Var_{P_bar_Q}(Y_i) = sigma_i^2 + Var_{xi~Q}(f_i(xi))
        f_mean = np.mean(mod_amp, axis=0)
        f_var = np.var(mod_amp, axis=0, ddof=1) if s_cnt > 1 else np.zeros_like(f_mean)
        tot_var_amp = np.square(amp_sig) + f_var
        chi2_amp_terms = np.square(amp_obs - f_mean) / np.maximum(tot_var_amp, 1e-30)

        # Simulated [5%, 95%] predictive interval for visibility amplitudes
        noise_a = rng.standard_normal((n_rep_mc, s_cnt, len(amp_obs)))
        y_sim_amp = (mod_amp[None, :, :] + noise_a * amp_sig[None, None, :]).reshape(
            n_rep_mc * s_cnt, len(amp_obs)
        )
        q05_a, q95_a = np.quantile(y_sim_amp, [0.05, 0.95], axis=0)
        cov_amp = (amp_obs >= q05_a) & (amp_obs <= q95_a)

        # 2. Closure phases: circular mean & circular variance Var_circ = (1/kappa_j) + 2*(1 - R_bar_j)
        c_mean = np.mean(np.cos(mod_cp), axis=0)
        s_mean = np.mean(np.sin(mod_cp), axis=0)
        psi_bar = np.arctan2(s_mean, c_mean)
        r_ep = np.clip(np.hypot(c_mean, s_mean), 0.0, 1.0)
        var_circ_ep = 2.0 * (1.0 - r_ep) if s_cnt > 1 else np.zeros_like(psi_bar)
        tot_var_cp = (1.0 / np.maximum(cp_kappa, 1e-12)) + var_circ_ep
        dpsi_obs = np.arctan2(np.sin(cp_obs - psi_bar), np.cos(cp_obs - psi_bar))
        chi2_cp_terms = (2.0 * (1.0 - np.cos(dpsi_obs))) / np.maximum(tot_var_cp, 1e-30)

        # Simulated [5%, 95%] circular predictive interval centered around psi_bar
        psi_rep = np.broadcast_to(mod_cp[None, :, :], (n_rep_mc, s_cnt, len(cp_obs)))
        kap_rep = np.broadcast_to(cp_kappa[None, None, :], (n_rep_mc, s_cnt, len(cp_obs)))
        psi_sim = rng.vonmises(psi_rep, kap_rep).reshape(n_rep_mc * s_cnt, len(cp_obs))
        dev_sim = np.arctan2(
            np.sin(psi_sim - psi_bar[None, :]), np.cos(psi_sim - psi_bar[None, :])
        )
        q05_c, q95_c = np.quantile(dev_sim, [0.05, 0.95], axis=0)
        cov_cp = (dpsi_obs >= q05_c) & (dpsi_obs <= q95_c)

        all_chi2 = np.concatenate([chi2_amp_terms, chi2_cp_terms], axis=0)
        all_cov = np.concatenate([cov_amp, cov_cp], axis=0)
        return float(np.mean(all_chi2)), float(np.mean(all_cov))

    ds = model.dataset
    tr_chi2, tr_cov90 = _split_checks(
        "train",
        np.asarray(ds.train_amp_obs, dtype=np.float64),
        np.asarray(ds.train_amp_sigma, dtype=np.float64),
        np.asarray(ds.train_cp_psi, dtype=np.float64),
        np.asarray(ds.train_cp_kappa, dtype=np.float64),
    )
    te_chi2, te_cov90 = _split_checks(
        "test",
        np.asarray(ds.test_amp_obs, dtype=np.float64),
        np.asarray(ds.test_amp_sigma, dtype=np.float64),
        np.asarray(ds.test_cp_psi, dtype=np.float64),
        np.asarray(ds.test_cp_kappa, dtype=np.float64),
    )
    return {
        "train_pred_chi2": tr_chi2,
        "train_cov90": tr_cov90,
        "test_pred_chi2": te_chi2,
        "test_cov90": te_cov90,
    }


def compute_ring_diameter_stats(
    model: SgrAResolveModel, sky_draws: np.ndarray
) -> Tuple[float, float]:
    """Compute posterior emission ring diameter d_ring +/- sigma_d (uas) across retained sky draws
    by interpolating radial profiles from each draw's flux centroid along 36 azimuthal rays (0..350 deg).
    """
    imgs = np.asarray(
        model.sky_images_batch(jnp.asarray(sky_draws, dtype=jnp.float64)), dtype=np.float64
    )  # (S, 48, 48)
    s_cnt = imgs.shape[0]
    flux = np.maximum(np.sum(imgs, axis=(1, 2)), 1e-30)
    alpha_bar = np.sum(imgs * model.alpha_uas[None, :, None], axis=(1, 2)) / flux
    beta_bar = np.sum(imgs * model.beta_uas[None, None, :], axis=(1, 2)) / flux

    phi = np.deg2rad(np.arange(0.0, 360.0, 10.0, dtype=np.float64))  # (36,)
    r_grid = np.linspace(0.0, 55.0, 221, dtype=np.float64)           # (221,), 0.25 uas step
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
        (1.0 - wp) * (1.0 - wq) * imgs[s_idx, p0, q0]
        + (1.0 - wp) * wq * imgs[s_idx, p0, q1]
        + wp * (1.0 - wq) * imgs[s_idx, p1, q0]
        + wp * wq * imgs[s_idx, p1, q1]
    )  # (S, 36, 221)
    r_peak = r_grid[np.argmax(prof, axis=2)]  # (S, 36)
    d_ring_draws = 2.0 * np.mean(r_peak, axis=1)
    d_mean = float(np.mean(d_ring_draws))
    d_sd = float(np.std(d_ring_draws, ddof=1)) if s_cnt > 1 else 0.0
    return d_mean, d_sd


def compute_domain_diagnostics(
    model: SgrAResolveModel,
    xi_draws_pred: np.ndarray,
    sky_draws_ring: np.ndarray | None = None,
    eval_seed: int = 777,
) -> Dict[str, float]:
    """Compute all Experiment 3 zero-extra-MCMC RESOLVE domain diagnostics."""
    ppc = compute_posterior_predictive_checks(model, xi_draws_pred, eval_seed=eval_seed)
    ring_in = sky_draws_ring if sky_draws_ring is not None else xi_draws_pred
    d_mean, d_sd = compute_ring_diameter_stats(model, ring_in)
    return {
        **ppc,
        "ring_diam_mean": d_mean,
        "ring_diam_sd": d_sd,
    }


def evaluate_checkpoint_nrpt(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    s_ckpt: np.ndarray,
    theta_ckpt: np.ndarray,
    is_t0: bool = False,
    endpoint_mode: bool = False,
    n_retained_override: int | None = None,
    save_full_sky_draws: bool = False,
    eval_seed: int = 1001,
) -> Dict[str, Any]:
    """Evaluate a saved PrO checkpoint (s_t, theta_t) via deterministic step-based NRPT-pHMC:
      - t = 0 (`is_t0=True`): M_rep = 20, 16 chains, 1,500 warm-up + 4,500 retained DEO rounds
      - Intermediate (`is_t0=False, endpoint_mode=False`): M_rep = 12, 16 chains, 1,000 + 4,500 rounds
      - Endpoint (`endpoint_mode=True`): M_rep = 12, 32 chains x 5,000 retained rounds (1,000 warm-up)
        with beta = 0 reference variance inflated to 2.25 (SD = 1.5) along top-8 M_block eigenvectors.
    Never aborts on R_hat/ESS; sets `unresolved = True` iff |G^(1) - G^(2)| > 2.5 * SE or min_swap < 0.20.
    """
    s_vec = np.asarray(s_ckpt, dtype=np.float64)
    th_bank = np.asarray(theta_ckpt, dtype=np.float64)

    if is_t0:
        m_rep = 20
        n_warm = 1500
        n_ret = 4500 if n_retained_override is None else int(n_retained_override)
        c_per_cohort = 8
        top8_ref_sd = 1.0
    elif endpoint_mode:
        m_rep = 12
        n_warm = 1000
        n_ret = 5000 if n_retained_override is None else int(n_retained_override)
        c_per_cohort = 16
        top8_ref_sd = 1.5
    else:
        m_rep = 12
        n_warm = 1000
        n_ret = 4500 if n_retained_override is None else int(n_retained_override)
        c_per_cohort = 8
        top8_ref_sd = 1.0

    raw = _run_nrpt_pass(
        model=model,
        xi_map=bundle.xi_map,
        mode="tilt",
        aux_param=s_vec,
        bank_theta=th_bank,
        n_warmup=n_warm,
        n_retained=n_ret,
        m_rep=m_rep,
        l_eval=4,
        c_per_cohort=c_per_cohort,
        top8_ref_sd=top8_ref_sd,
        u8_ref_low=bundle.q_low[:, -8:],
        eval_seed=eval_seed,
    )

    pred = _predictive_metrics_from_draws(
        model,
        raw["ell_tr_draws"],
        raw["ell_te_draws"],
        raw["amp_te_draws"],
    )
    log_mu_ch = pred["log_mu_tr_chains"]
    g_deb, g_plug, g_uquad, r_dual = _gap_stats_from_chain_log_mu(log_mu_ch, s_vec)
    g_se = _jackknife_se_gap(log_mu_ch, s_vec)

    c_half = log_mu_ch.shape[0] // 2
    g_coh1, _, _, _ = _gap_stats_from_chain_log_mu(log_mu_ch[:c_half], s_vec)
    g_coh2, _, _, _ = _gap_stats_from_chain_log_mu(log_mu_ch[c_half:], s_vec)
    se_coh1 = _jackknife_se_gap(log_mu_ch[:c_half], s_vec)
    se_coh2 = _jackknife_se_gap(log_mu_ch[c_half:], s_vec)
    se_diff = math.sqrt(se_coh1 * se_coh1 + se_coh2 * se_coh2)
    coh_diff = abs(g_coh1 - g_coh2)
    coh_z_score = coh_diff / max(se_diff, 1e-12)

    unresolved = bool((coh_z_score > 2.5) or (raw["min_swap_accept"] < 0.20))
    gates_passed = not unresolved

    a_hat = float(raw["log_z_bar"])
    lam = float(model.lam)
    dual_obj = -a_hat + lam - (lam / float(model.n_train)) * float(np.sum(s_vec))
    primal_obj = dual_obj + lam * g_deb

    bank_metrics = compute_direct_bank_metrics(model, th_bank)
    domain_metrics = compute_domain_diagnostics(
        model,
        raw["retained_xi_pool"],
        sky_draws_ring=raw["sky_draws"],
        eval_seed=eval_seed + 17,
    )

    flat_tr_all = raw["ell_tr_draws"].reshape(-1, model.n_train)
    flat_amp_all = raw["amp_te_draws"].reshape(-1, model.n_amp_test)
    sub_idx = np.linspace(0, flat_tr_all.shape[0] - 1, min(256, flat_tr_all.shape[0]), dtype=np.int64)

    sky_out = (
        raw["sky_draws"]
        if (save_full_sky_draws or is_t0)
        else raw["sky_draws"][::8]  # 32 compact draws on intermediate steps
    )

    return {
        "gap_debiased": g_deb,
        "gap_plugin": g_plug,
        "gap_u_quad": g_uquad,
        "gap_se": g_se,
        "r_dual": r_dual,
        "A_hat_bar": a_hat,
        "A_hat_ss": float(raw["log_z_ss"]),
        "dual_obj": dual_obj,
        "primal_obj": primal_obj,
        "train_nll": pred["train_nll_debiased"],
        "train_nll_plugin": pred["train_nll_plugin"],
        **bank_metrics,
        "test_nll": pred["test_nll"],
        "test_nll_amp": pred["test_nll_amp"],
        "test_nll_cp": pred["test_nll_cp"],
        "test_amp_crps": pred["test_amp_crps"],
        **domain_metrics,
        "rhat_psi": raw["rhat_psi"],
        "ess_psi": raw["ess_psi"],
        "round_trips_coh1": raw["round_trips_coh1"],
        "round_trips_coh2": raw["round_trips_coh2"],
        "round_trips_total": raw["round_trips_total"],
        "min_swap_accept": raw["min_swap_accept"],
        "coh1_gap": g_coh1,
        "coh2_gap": g_coh2,
        "coh_gap_diff": coh_diff,
        "coh_gap_se": se_diff,
        "coh_z_score": coh_z_score,
        "unresolved": unresolved,
        "gates_passed": gates_passed,
        "n_chains": raw["n_chains"],
        "top8_ref_var": raw["top8_ref_var"],
        "m_rep": raw["m_rep"],
        "l_eval": raw["l_eval"],
        "n_warmup": raw["n_warmup"],
        "n_retained": raw["n_retained"],
        "elapsed_sec": raw["elapsed_sec"],
        "s_vec": s_vec,
        "log_mu_tr_chains": pred["log_mu_tr_chains"],
        "log_mu_te_chains": pred["log_mu_te_chains"],
        "log_bar_mu_tr": pred["log_bar_mu_tr"],
        "log_bar_mu_te": pred["log_bar_mu_te"],
        "ell_tr_sub": flat_tr_all[sub_idx],
        "amp_te_sub": flat_amp_all[sub_idx],
        "sky_draws": sky_out,
    }


def evaluate_late_mixture_from_summaries(
    model: SgrAResolveModel,
    late_summaries: list[Dict[str, Any]],
) -> Dict[str, float]:
    """Evaluate Theorem 2(i) equal-weight late-iterate mixture tilde_Q_T = (1/M) sum_{m=1}^M Q_{z_{t_m}}."""
    m_cnt = len(late_summaries)
    if m_cnt == 0:
        raise ValueError("late_summaries must be non-empty.")
    log_m = math.log(float(m_cnt))

    log_mu_tr_mc = np.stack([s["log_mu_tr_chains"] for s in late_summaries], axis=0)
    log_mu_te_mc = np.stack([s["log_mu_te_chains"] for s in late_summaries], axis=0)

    log_mu_tr_ch = logsumexp(log_mu_tr_mc, axis=0) - log_m
    log_mu_te_ch = logsumexp(log_mu_te_mc, axis=0) - log_m
    c_cnt = log_mu_tr_ch.shape[0]
    log_c = math.log(float(c_cnt))

    log_bar_mu_tr = logsumexp(log_mu_tr_ch, axis=0) - log_c
    rel_tr = np.exp(log_mu_tr_ch - log_bar_mu_tr[None, :]) - 1.0
    rel_var_bar_tr = np.sum(rel_tr * rel_tr, axis=0) / float(c_cnt * (c_cnt - 1))
    train_nll_plugin = float(-np.mean(log_bar_mu_tr))
    train_nll_debiased = float(np.mean(-log_bar_mu_tr - 0.5 * rel_var_bar_tr))

    log_bar_mu_te = logsumexp(log_mu_te_ch, axis=0) - log_c
    n_amp_te = model.n_amp_test
    test_nll = float(-np.mean(log_bar_mu_te))
    test_nll_amp = float(-np.mean(log_bar_mu_te[:n_amp_te]))
    test_nll_cp = float(-np.mean(log_bar_mu_te[n_amp_te:]))

    amps_pool = np.concatenate([s["amp_te_sub"] for s in late_summaries], axis=0)
    test_amp_crps = compute_gaussian_mixture_crps(
        amps_pool,
        np.asarray(model.dataset.test_amp_obs, dtype=np.float64),
        np.asarray(model.dataset.test_amp_sigma, dtype=np.float64),
    )

    s_mat = np.stack([s["s_vec"] for s in late_summaries], axis=0)
    a_vec = np.array([s["A_hat_bar"] for s in late_summaries], dtype=np.float64)
    ell_pool = np.concatenate([s["ell_tr_sub"] for s in late_summaries], axis=0)
    c_w = float(model.lam) / float(model.n_train)
    log_rn_components = np.empty((ell_pool.shape[0], m_cnt), dtype=np.float64)
    for m_i in range(m_cnt):
        psi_m = c_w * np.sum(np.exp(ell_pool - s_mat[m_i][None, :]), axis=1)
        log_rn_components[:, m_i] = psi_m - a_vec[m_i]
    log_rn_mix = logsumexp(log_rn_components, axis=1) - log_m
    kl_mix = float(np.mean(log_rn_mix))
    primal_obj_mix = float(model.lam) * train_nll_debiased + kl_mix

    return {
        "train_nll": train_nll_debiased,
        "train_nll_plugin": train_nll_plugin,
        "test_nll": test_nll,
        "test_nll_amp": test_nll_amp,
        "test_nll_cp": test_nll_cp,
        "test_amp_crps": test_amp_crps,
        "kl_to_prior": kl_mix,
        "primal_obj": primal_obj_mix,
        "mean_component_primal_obj": float(np.mean([s["primal_obj"] for s in late_summaries])),
        "mean_component_gap_debiased": float(np.mean([s["gap_debiased"] for s in late_summaries])),
    }


def sample_bayesian_reference_nrpt(
    model: SgrAResolveModel,
    lambda_bayes: float,
    bundle: WarmStartBundle | None = None,
    xi_map: np.ndarray | None = None,
    bank_theta: np.ndarray | None = None,
    eval_seed: int = 9001,
    c_per_cohort: int = 8,
    n_warmup: int = 1500,
    n_retained: int = 4500,
    m_rep: int = 20,
    n_thin_thetas: int = 2000,
) -> Dict[str, Any]:
    """Sample Matched-Bayes (lambda_bayes = lam) or Original-Bayes (lambda_bayes = n_train)
    using deterministic step-based NRPT-pHMC (default: C=16, M_rep=20, 1,500+4,500 DEO rounds).
    Also returns `s0_full_pool`, `thinned_theta_draws`, `retained_xi_pool`, `retained_ell_pool`.
    """
    use_xi_map = xi_map if xi_map is not None else bundle.xi_map  # type: ignore[union-attr]
    use_bank = bank_theta if bank_theta is not None else bundle.theta_pool  # type: ignore[union-attr]
    beta_b = float(lambda_bayes) / float(model.n_train)

    raw = _run_nrpt_pass(
        model=model,
        xi_map=use_xi_map,
        mode="bayes",
        aux_param=beta_b,
        bank_theta=use_bank,
        n_warmup=n_warmup,
        n_retained=n_retained,
        m_rep=m_rep,
        l_eval=4,
        c_per_cohort=c_per_cohort,
        eval_seed=eval_seed,
        n_thin_thetas=n_thin_thetas,
    )

    pred = _predictive_metrics_from_draws(
        model, raw["ell_tr_draws"], raw["ell_te_draws"], raw["amp_te_draws"]
    )

    flat_ell_all = raw["ell_tr_draws"].reshape(-1, model.n_train)
    m_pool_total = flat_ell_all.shape[0]
    s0_full_pool = logsumexp(flat_ell_all, axis=0) - math.log(float(m_pool_total))

    log_mu_ch = pred["log_mu_tr_chains"]
    nll_ch = -np.mean(log_mu_ch, axis=1)
    c_half = len(nll_ch) // 2
    nll_c1 = float(np.mean(nll_ch[:c_half]))
    nll_c2 = float(np.mean(nll_ch[c_half:]))
    se_c1 = float(np.std(nll_ch[:c_half], ddof=1) / math.sqrt(float(c_half))) if c_half > 1 else 0.0
    se_c2 = float(np.std(nll_ch[c_half:], ddof=1) / math.sqrt(float(c_half))) if c_half > 1 else 0.0
    coh_z_score = abs(nll_c1 - nll_c2) / max(math.hypot(se_c1, se_c2), 1e-12)
    unresolved = bool((coh_z_score > 2.5) or (raw["min_swap_accept"] < 0.20))

    mean_psi_bayes = float(np.mean(raw["psi_chains"]))
    log_z_bayes = float(raw["log_z_bar"])
    kl_to_pi = mean_psi_bayes - log_z_bayes
    pro_primal_obj = float(model.lam) * pred["train_nll_debiased"] + kl_to_pi

    domain_metrics = compute_domain_diagnostics(
        model,
        raw["retained_xi_pool"],
        sky_draws_ring=raw["sky_draws"],
        eval_seed=eval_seed + 19,
    )

    return {
        "lambda_bayes": float(lambda_bayes),
        "beta_bayes": beta_b,
        "log_z_bar": log_z_bayes,
        "log_z_ss": float(raw["log_z_ss"]),
        "kl_to_prior": kl_to_pi,
        "primal_obj": pro_primal_obj,
        "train_nll": pred["train_nll_debiased"],
        "train_nll_plugin": pred["train_nll_plugin"],
        "test_nll": pred["test_nll"],
        "test_nll_amp": pred["test_nll_amp"],
        "test_nll_cp": pred["test_nll_cp"],
        "test_amp_crps": pred["test_amp_crps"],
        **domain_metrics,
        "rhat_psi": raw["rhat_psi"],
        "ess_psi": raw["ess_psi"],
        "round_trips_coh1": raw["round_trips_coh1"],
        "round_trips_coh2": raw["round_trips_coh2"],
        "round_trips_total": raw["round_trips_total"],
        "min_swap_accept": raw["min_swap_accept"],
        "coh_z_score": coh_z_score,
        "unresolved": unresolved,
        "gates_passed": not unresolved,
        "n_chains": raw["n_chains"],
        "m_rep": raw["m_rep"],
        "l_eval": raw["l_eval"],
        "n_warmup": raw["n_warmup"],
        "n_retained": raw["n_retained"],
        "m_pool_total": int(m_pool_total),
        "elapsed_sec": raw["elapsed_sec"],
        "sky_draws": raw["sky_draws"],
        "thinned_theta_draws": raw["thinned_theta_draws"],
        "s0_full_pool": s0_full_pool,
        "retained_xi_pool": raw["retained_xi_pool"],
        "retained_ell_pool": raw["retained_ell_pool"],
    }


NRPT_BUDGET_SPECS: Dict[str, Dict[str, Any]] = {
    "full": {"c_per_cohort": 16, "n_warmup": 1000, "n_retained": 5000, "m_rep": 12, "top8_ref_sd": 1.5},
    "full_t0": {"c_per_cohort": 16, "n_warmup": 1000, "n_retained": 5000, "m_rep": 16, "top8_ref_sd": 1.5},
    "half": {"c_per_cohort": 16, "n_warmup": 500, "n_retained": 2000, "m_rep": 12, "top8_ref_sd": 1.5},
    "quarter": {"c_per_cohort": 8, "n_warmup": 400, "n_retained": 1250, "m_rep": 12, "top8_ref_sd": 1.5},
}


def evaluate_checkpoint_nrpt_budget(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    s_ckpt: np.ndarray,
    theta_ckpt: np.ndarray,
    budget: str = "full",
    eval_seed: int = 1001,
    init_betas: np.ndarray | None = None,
    init_eps: np.ndarray | None = None,
    n_thin_thetas: int = 2000,
    n_warmup_override: int | None = None,
    n_retained_override: int | None = None,
) -> Dict[str, Any]:
    """Evaluate a PrO checkpoint (s_t, theta_t) under an explicit Follow-Up v2 NRPT budget
    (`full`, `full_t0`, `half`, `quarter`), with optional ladder warm-starting (§7.1–7.2).
    """
    if budget not in NRPT_BUDGET_SPECS:
        raise ValueError(f"Unknown NRPT budget '{budget}'; expected one of {sorted(NRPT_BUDGET_SPECS)}")
    spec = NRPT_BUDGET_SPECS[budget]
    s_vec = np.asarray(s_ckpt, dtype=np.float64)
    th_bank = np.asarray(theta_ckpt, dtype=np.float64)

    n_warm = spec["n_warmup"] if n_warmup_override is None else int(n_warmup_override)
    n_ret = spec["n_retained"] if n_retained_override is None else int(n_retained_override)

    raw = _run_nrpt_pass(
        model=model,
        xi_map=bundle.xi_map,
        mode="tilt",
        aux_param=s_vec,
        bank_theta=th_bank,
        n_warmup=n_warm,
        n_retained=n_ret,
        m_rep=spec["m_rep"],
        l_eval=4,
        c_per_cohort=spec["c_per_cohort"],
        top8_ref_sd=spec["top8_ref_sd"],
        u8_ref_low=bundle.q_low[:, -8:],
        eval_seed=eval_seed,
        init_betas=init_betas,
        init_eps=init_eps,
        n_thin_thetas=n_thin_thetas,
    )

    pred = _predictive_metrics_from_draws(
        model, raw["ell_tr_draws"], raw["ell_te_draws"], raw["amp_te_draws"]
    )
    log_mu_ch = pred["log_mu_tr_chains"]
    g_deb, g_plug, g_uquad, r_dual = _gap_stats_from_chain_log_mu(log_mu_ch, s_vec)
    g_se = _jackknife_se_gap(log_mu_ch, s_vec)

    c_half = log_mu_ch.shape[0] // 2
    g_coh1, _, _, _ = _gap_stats_from_chain_log_mu(log_mu_ch[:c_half], s_vec)
    g_coh2, _, _, _ = _gap_stats_from_chain_log_mu(log_mu_ch[c_half:], s_vec)
    se_coh1 = _jackknife_se_gap(log_mu_ch[:c_half], s_vec)
    se_coh2 = _jackknife_se_gap(log_mu_ch[c_half:], s_vec)
    se_diff = math.sqrt(se_coh1 * se_coh1 + se_coh2 * se_coh2)
    coh_diff = abs(g_coh1 - g_coh2)
    coh_z_score = coh_diff / max(se_diff, 1e-12)
    unresolved = bool((coh_z_score > 2.5) or (raw["min_swap_accept"] < 0.20))

    a_hat = float(raw["log_z_bar"])
    lam = float(model.lam)
    dual_obj = -a_hat + lam - (lam / float(model.n_train)) * float(np.sum(s_vec))
    primal_obj = dual_obj + lam * g_deb

    bank_metrics = compute_direct_bank_metrics(model, th_bank)

    return {
        "budget": budget,
        "gap_debiased": g_deb,
        "gap_plugin": g_plug,
        "gap_u_quad": g_uquad,
        "gap_se": g_se,
        "r_dual": r_dual,
        "A_hat_bar": a_hat,
        "A_hat_ss": float(raw["log_z_ss"]),
        "dual_obj": dual_obj,
        "primal_obj": primal_obj,
        "train_nll": pred["train_nll_debiased"],
        "train_nll_plugin": pred["train_nll_plugin"],
        **bank_metrics,
        "test_nll_nrpt_raw": pred["test_nll"],
        "test_nll_amp_nrpt_raw": pred["test_nll_amp"],
        "test_nll_cp_nrpt_raw": pred["test_nll_cp"],
        "rhat_psi": raw["rhat_psi"],
        "ess_psi": raw["ess_psi"],
        "round_trips_coh1": raw["round_trips_coh1"],
        "round_trips_coh2": raw["round_trips_coh2"],
        "round_trips_total": raw["round_trips_total"],
        "min_swap_accept": raw["min_swap_accept"],
        "coh1_gap": g_coh1,
        "coh2_gap": g_coh2,
        "coh_gap_diff": coh_diff,
        "coh_gap_se": se_diff,
        "coh_z_score": coh_z_score,
        "unresolved": unresolved,
        "n_chains": raw["n_chains"],
        "m_rep": raw["m_rep"],
        "n_warmup": raw["n_warmup"],
        "n_retained": raw["n_retained"],
        "elapsed_sec": raw["elapsed_sec"],
        "betas": raw["betas"],
        "eps_frozen": raw["eps_frozen"],
        "thinned_theta_draws": raw["thinned_theta_draws"],
        "sky_draws": raw["sky_draws"],
    }


def sample_posterior_pt4(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    mode: str,
    aux_param: np.ndarray | float,
    bank_theta: np.ndarray | None = None,
    n_warmup: int = 500,
    n_retained: int = 1500,
    m_rep: int | None = None,
    n_thin_thetas: int = 2000,
    eval_seed: int = 33001,
) -> Dict[str, Any]:
    """Fast lightweight 4-ladder PT sampler (C = 4, 500 warm-up + 1,500 rounds) for predictive
    evaluation without running 32-ladder NRPT (§5.2). Returns S = 2,000 thinned beta = 1 draws.
    """
    use_bank = bank_theta if bank_theta is not None else bundle.theta_pool
    use_m_rep = (12 if mode == "tilt" else 16) if m_rep is None else int(m_rep)
    top8_sd = 1.5 if mode == "tilt" else 1.0

    raw = _run_nrpt_pass(
        model=model,
        xi_map=bundle.xi_map,
        mode=mode,
        aux_param=aux_param,
        bank_theta=use_bank,
        n_warmup=n_warmup,
        n_retained=n_retained,
        m_rep=use_m_rep,
        l_eval=4,
        n_cohorts=2,
        c_per_cohort=2,
        top8_ref_sd=top8_sd,
        u8_ref_low=bundle.q_low[:, -8:],
        eval_seed=eval_seed,
        n_thin_thetas=n_thin_thetas,
    )
    return {
        "thinned_theta_draws": raw["thinned_theta_draws"],
        "sky_draws": raw["sky_draws"],
        "rhat_psi": raw["rhat_psi"],
        "ess_psi": raw["ess_psi"],
        "min_swap_accept": raw["min_swap_accept"],
        "round_trips_total": raw["round_trips_total"],
        "n_chains": raw["n_chains"],
        "m_rep": raw["m_rep"],
        "n_warmup": raw["n_warmup"],
        "n_retained": raw["n_retained"],
        "elapsed_sec": raw["elapsed_sec"],
    }
