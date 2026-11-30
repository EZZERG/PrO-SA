"""Held-Out Prediction, PIT Calibration, Stratified Central/HPD Coverage,
Gaussian-Match Diagnostic, and Paired Bootstrap Evaluation (Section 3.2).

All metrics are computed strictly in float64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from scipy.special import erfc, logsumexp


@dataclass
class EvalMetrics:
    method: str
    nll: float
    ece_pit: float
    cov90_central_all: float
    cov90_central_boundary: float
    cov90_central_static: float
    cov90_hpd_all: float
    cov90_hpd_boundary: float
    cov90_hpd_static: float
    tail1_surprise_ratio: float
    nll_boundary: float
    nll_static: float
    # Per-observation arrays saved for paired bootstrap (shape (S, J))
    per_obs_logp: np.ndarray
    per_obs_pit: np.ndarray


def compute_pit_ece(u_flat: np.ndarray) -> float:
    """Section 3.2: ECE_PIT = (1/19) * sum_{l=1}^{19} |F_hat(0.05*l) - 0.05*l|."""
    grid = 0.05 * np.arange(1, 20, dtype=np.float64)
    u_sorted = np.sort(u_flat)
    ecdf = np.searchsorted(u_sorted, grid, side="right") / float(len(u_flat))
    return float(np.mean(np.abs(ecdf - grid)))


def simulate_pit_noise_floor(
    n_test: int,
    n_sims: int = 400,
    seed: int = 12345,
) -> Tuple[float, float]:
    """Mean and 95th percentile of ECE_PIT for i.i.d. Uniform(0,1)^{n_test}."""
    rng = np.random.default_rng(seed)
    grid = 0.05 * np.arange(1, 20, dtype=np.float64)
    vals = np.empty(n_sims, dtype=np.float64)
    for k in range(n_sims):
        u = rng.uniform(0.0, 1.0, size=n_test)
        u.sort()
        ecdf = np.searchsorted(u, grid, side="right") / float(n_test)
        vals[k] = float(np.mean(np.abs(ecdf - grid)))
    return float(np.mean(vals)), float(np.quantile(vals, 0.95))


def _normalize_sigma_array(sigma_draws: np.ndarray, mu_shape: Tuple[int, int]) -> np.ndarray:
    """Ensure sigma_draws has shape (M_draw, J)."""
    sig = np.asarray(sigma_draws, dtype=np.float64)
    if sig.ndim == 0:
        return np.broadcast_to(sig, mu_shape).copy()
    if sig.ndim == 1:
        if sig.shape[0] == mu_shape[0]:
            return np.broadcast_to(sig[:, None], mu_shape).copy()
        if sig.shape[0] == mu_shape[1]:
            return np.broadcast_to(sig[None, :], mu_shape).copy()
    if sig.shape == mu_shape:
        return sig
    raise ValueError(f"Cannot broadcast sigma_draws {sig.shape} to mu_draws {mu_shape}")


def evaluate_mixture_predictions(
    y: np.ndarray,                 # (S, J)
    mu_draws: np.ndarray,          # (M_draw, J)
    sigma_draws: np.ndarray,       # (M_draw,) or (M_draw, J) or scalar
    method: str = "method",
    n_hpd_sim: int = 2000,
    hpd_seed: int = 9999,
) -> EvalMetrics:
    """Compute exact Section 3.2 NLL, PIT calibration, stratified central & HPD coverage."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu_draws, dtype=np.float64)
    if mu.ndim == 1:
        mu = mu[None, :]
    sig = _normalize_sigma_array(sigma_draws, mu.shape)

    S, J = y.shape
    M_draw = mu.shape[0]
    log_M = math.log(float(M_draw))
    var = sig * sig
    log_norm = -0.5 * np.log(2.0 * math.pi * var)  # (M_draw, J)
    inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sig)

    per_obs_logp = np.empty((S, J), dtype=np.float64)
    per_obs_pit = np.empty((S, J), dtype=np.float64)

    for s in range(S):
        diff = y[s : s + 1, :] - mu  # (M_draw, J)
        lp = log_norm - 0.5 * (diff * diff) / var
        per_obs_logp[s] = logsumexp(lp, axis=0) - log_M
        # PIT: (1/M) * sum_m 0.5 * erfc(-(y - mu_m) / (sqrt(2)*sigma_m))
        per_obs_pit[s] = 0.5 * np.mean(erfc(-diff * inv_sqrt2_sig), axis=0)

    # Stratified masks on empirical std across scans of y
    ray_std = np.std(y, axis=0)
    q75 = np.quantile(ray_std, 0.75)
    q25 = np.quantile(ray_std, 0.25)
    boundary_mask = ray_std >= q75
    static_mask = ray_std <= q25

    # 90% central interval coverage
    in_central = (per_obs_pit >= 0.05) & (per_obs_pit <= 0.95)

    # 90% HPD region coverage via empirical 10th-percentile log-density threshold
    # from `n_hpd_sim` predictive draws per ray (Section 3.2 item 3)
    rng = np.random.default_rng(hpd_seed)
    comp_idx = rng.integers(0, M_draw, size=(n_hpd_sim, J))
    col_idx = np.arange(J)[None, :]
    y_sim = mu[comp_idx, col_idx] + sig[comp_idx, col_idx] * rng.normal(size=(n_hpd_sim, J))
    # Evaluate predictive log-density on y_sim in chunks to keep memory tiny
    sim_logp = np.empty((n_hpd_sim, J), dtype=np.float64)
    chunk = 100
    for start in range(0, n_hpd_sim, chunk):
        end = min(n_hpd_sim, start + chunk)
        ys = y_sim[start:end]  # (C, J)
        diff = ys[:, None, :] - mu[None, :, :]  # (C, M_draw, J)
        lp = log_norm[None, :, :] - 0.5 * (diff * diff) / var[None, :, :]
        sim_logp[start:end] = logsumexp(lp, axis=1) - log_M
    hpd_thresh = np.quantile(sim_logp, 0.10, axis=0)  # (J,)
    in_hpd = per_obs_logp >= hpd_thresh[None, :]

    # 1% extreme-tail surprise ratio
    surprise = (per_obs_pit < 0.005) | (per_obs_pit > 0.995)
    tail1_sr = float(np.mean(surprise)) / 0.010

    return EvalMetrics(
        method=method,
        nll=float(-np.mean(per_obs_logp)),
        ece_pit=compute_pit_ece(per_obs_pit.ravel()),
        cov90_central_all=float(np.mean(in_central)),
        cov90_central_boundary=float(np.mean(in_central[:, boundary_mask])),
        cov90_central_static=float(np.mean(in_central[:, static_mask])),
        cov90_hpd_all=float(np.mean(in_hpd)),
        cov90_hpd_boundary=float(np.mean(in_hpd[:, boundary_mask])),
        cov90_hpd_static=float(np.mean(in_hpd[:, static_mask])),
        tail1_surprise_ratio=tail1_sr,
        nll_boundary=float(-np.mean(per_obs_logp[:, boundary_mask])),
        nll_static=float(-np.mean(per_obs_logp[:, static_mask])),
        per_obs_logp=per_obs_logp,
        per_obs_pit=per_obs_pit,
    )


def build_gaussian_match_params(
    mu_draws: np.ndarray,          # (M_draw, J)
    sigma_draws: np.ndarray,       # (M_draw,) or (M_draw, J)
) -> Tuple[np.ndarray, np.ndarray]:
    """Return single-component Gaussian matching per-ray mean & total variance of mixture."""
    mu = np.asarray(mu_draws, dtype=np.float64)
    sig = _normalize_sigma_array(sigma_draws, mu.shape)
    mean_ray = np.mean(mu, axis=0)  # (J,)
    # Law of total variance: Var(Y) = E[sigma_m^2] + Var(mu_m)
    total_var = np.mean(sig * sig, axis=0) + np.var(mu, axis=0)
    return mean_ray[None, :], np.sqrt(total_var)[None, :]


def paired_bootstrap_nll_diff(
    logp_a: np.ndarray,            # (S, J)
    logp_b: np.ndarray,            # (S, J)
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute NLL(A) - NLL(B) (negative favors A) with scan-level and obs-level bootstrap SEs."""
    # Per-obs NLL diff = (-logp_a) - (-logp_b) = logp_b - logp_a
    d_mat = logp_b - logp_a  # (S, J)
    diff = float(np.mean(d_mat))
    rng = np.random.default_rng(seed)

    # Scan-level bootstrap (clusters over rays within each scan)
    scan_means = np.mean(d_mat, axis=1)  # (S,)
    S = len(scan_means)
    idx_s = rng.integers(0, S, size=(n_boot, S))
    se_scan = float(np.std(np.mean(scan_means[idx_s], axis=1), ddof=1))

    # Observation-level bootstrap (closed-form / fast resampling)
    d_flat = d_mat.ravel()
    n = len(d_flat)
    se_obs = float(np.std(d_flat, ddof=1) / math.sqrt(n))

    return {
        "diff": diff,
        "se_scan": se_scan,
        "z_scan": diff / se_scan if se_scan > 0 else float("nan"),
        "se_obs": se_obs,
        "z_obs": diff / se_obs if se_obs > 0 else float("nan"),
    }
