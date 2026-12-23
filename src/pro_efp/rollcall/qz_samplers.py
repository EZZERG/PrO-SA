"""Phase 1 Multimodal Frozen-Q_z MCMC Samplers & Certified Evaluators.

Implements six distinct MCMC / SMC samplers targeting the exact frozen PrO tilted
distribution:
    log q_z(theta) = (lam / n) * sum_{e in O} p_theta(y_e) / z_e + log pi(theta)
for theta = (x, beta, alpha) in R^{I + 2J}, all in float64 JAX GPU:

1. GHMC + MEADS (BlackJAX `meads_adaptation` diagonal & low-rank-diagonal, optional
   Differential Evolution mode-hopping moves).
2. pCN & Preconditioned inf-MALA (Cotter-Roberts-Stuart-White Crank-Nicolson
   Langevin with exact Gaussian prior invariance, plus optional DE mode-hopping).
3. Window-Adapted NUTS (BlackJAX `window_adaptation(blackjax.nuts)`).
4. Adapted-Metric MCLMC (BlackJAX `mclmc` MN2 with two-pass Welford diagonal metric).
5. Upgraded NRPT-HMC (Non-Reversible Parallel Tempering from tau_0 = 0.0 with exact
   i.i.d. prior draws at rung 0, per-rung adapted diagonal mass matrices M_r^{-1} and
   per-rung step sizes eps_r, Syed et al. equal-rejection ladder, DEO swaps).
6. Adaptive Tempered SMC (tau: 0 -> 1, adaptive ESS=0.75*P schedule, per-stage
   empirical diagonal preconditioning + HMC/GHMC rejuvenation + DE mode-hopping,
   K_rep independent seeds for exact uncertainty & unbiased split-panel gap).

Every sampler is evaluated with identical reflection-invariant diagnostics and exact
log-space predictive & gap formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.special import logsumexp

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.eval import (
    compute_rank_split_rhat_and_bulk_ess,
    compute_test_metrics,
    paired_bootstrap_nll_diff,
)


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
LOG_INV_SQRT_2PI = -0.5 * math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Flat Target Representation with Exact Analytic custom_vjp for BlackJAX
# ---------------------------------------------------------------------------


class FlatTargetBundle(NamedTuple):
    I: int
    J: int
    dim: int
    item_prec: float
    lam_scale: float
    s_mat: jnp.ndarray         # (I, J) float64
    train_mask: jnp.ndarray    # (I, J) bool
    inv_z_mat: jnp.ndarray     # (I, J) float64: (lam/n)/z_ij on O, 0 elsewhere
    prior_var: jnp.ndarray     # (dim,) float64
    prior_std: jnp.ndarray     # (dim,) float64
    prior_prec: jnp.ndarray    # (dim,) float64


def build_flat_target(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
) -> FlatTargetBundle:
    I, J = ds.I, ds.J
    dim = I + 2 * J
    log_z_np = np.asarray(log_z_obs, dtype=np.float64)
    inv_z_np = np.zeros((I, J), dtype=np.float64)
    inv_z_np[ds.train_i, ds.train_j] = float(lam_scale) * np.exp(-log_z_np)

    prior_prec_np = np.empty(dim, dtype=np.float64)
    prior_prec_np[:I] = 1.0
    prior_prec_np[I:] = float(item_prec)
    prior_var_np = 1.0 / prior_prec_np
    return FlatTargetBundle(
        I=I,
        J=J,
        dim=dim,
        item_prec=float(item_prec),
        lam_scale=float(lam_scale),
        s_mat=jnp.asarray(ds.s_train_mat, dtype=jnp.float64),
        train_mask=jnp.asarray(ds.train_mask),
        inv_z_mat=jnp.asarray(inv_z_np, dtype=jnp.float64),
        prior_var=jnp.asarray(prior_var_np, dtype=jnp.float64),
        prior_std=jnp.asarray(np.sqrt(prior_var_np), dtype=jnp.float64),
        prior_prec=jnp.asarray(prior_prec_np, dtype=jnp.float64),
    )


def pack_theta(x: np.ndarray, beta: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.concatenate([x, beta, alpha], axis=-1).astype(np.float64)


def unpack_theta_jnp(theta: jnp.ndarray, I: int, J: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return theta[..., :I], theta[..., I : I + J], theta[..., I + J :]


def eval_split_flat(
    theta: jnp.ndarray,
    tgt: FlatTargetBundle,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return (psi, log_pri, g_psi, g_pri, p_mat, log_p_mat) for flat theta (dim,)."""
    x, beta, alpha = unpack_theta_jnp(theta, tgt.I, tgt.J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = tgt.s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    log_p_mat = jax.scipy.special.log_ndtr(u)
    psi = jnp.sum(p_mat * tgt.inv_z_mat)

    log_pri = -0.5 * jnp.sum(tgt.prior_prec * theta * theta)

    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (tgt.s_mat * tgt.inv_z_mat) * phi
    gx = w @ beta
    gb = w.T @ x
    ga = -jnp.sum(w, axis=0)
    g_psi = jnp.concatenate([gx, gb, ga], axis=0)
    g_pri = -tgt.prior_prec * theta
    return psi, log_pri, g_psi, g_pri, p_mat, log_p_mat


def eval_split_nogrid_flat(
    theta: jnp.ndarray,
    tgt: FlatTargetBundle,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Lightweight (psi, log_pri, g_psi, g_pri) without returning (I, J) grids or log_ndtr."""
    x, beta, alpha = unpack_theta_jnp(theta, tgt.I, tgt.J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = tgt.s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    psi = jnp.sum(p_mat * tgt.inv_z_mat)

    log_pri = -0.5 * jnp.sum(tgt.prior_prec * theta * theta)

    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (tgt.s_mat * tgt.inv_z_mat) * phi
    gx = w @ beta
    gb = w.T @ x
    ga = -jnp.sum(w, axis=0)
    g_psi = jnp.concatenate([gx, gb, ga], axis=0)
    g_pri = -tgt.prior_prec * theta
    return psi, log_pri, g_psi, g_pri


def eval_psi_only_flat(theta: jnp.ndarray, tgt: FlatTargetBundle) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Forward-only evaluation of (psi, p_mat, log_p_mat) — no gradient work (for pCN / DE-MC)."""
    x, beta, alpha = unpack_theta_jnp(theta, tgt.I, tgt.J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = tgt.s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    log_p_mat = jax.scipy.special.log_ndtr(u)
    psi = jnp.sum(p_mat * tgt.inv_z_mat)
    return psi, p_mat, log_p_mat


def make_logdensity_fn(tgt: FlatTargetBundle, tau: float = 1.0) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Exact float64 logdensity with analytic custom_vjp for BlackJAX samplers."""
    tau_f = float(tau)

    @jax.custom_vjp
    def logdensity(theta: jnp.ndarray) -> jnp.ndarray:
        psi, log_pri, _, _, _, _ = eval_split_flat(theta, tgt)
        return tau_f * psi + log_pri

    def logdensity_fwd(theta: jnp.ndarray):
        psi, log_pri, g_psi, g_pri, _, _ = eval_split_flat(theta, tgt)
        return tau_f * psi + log_pri, tau_f * g_psi + g_pri

    def logdensity_bwd(grad_val, cotangent):
        return (cotangent * grad_val,)

    logdensity.defvjp(logdensity_fwd, logdensity_bwd)
    return logdensity


# ---------------------------------------------------------------------------
# Shared Exact Evaluation & Reflection-Invariant Diagnostics
# ---------------------------------------------------------------------------


def _select_rep_indices(I: int, J: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    rx = jnp.asarray(np.linspace(0, I - 1, min(16, I), dtype=np.int32))
    rb = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))
    ra = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))
    return rx, rb, ra


def _extract_diag_vec(
    theta: jnp.ndarray,
    log_q: jnp.ndarray,
    psi: jnp.ndarray,
    I: int,
    J: int,
    rx: jnp.ndarray,
    rb: jnp.ndarray,
    ra: jnp.ndarray,
) -> jnp.ndarray:
    """Reflection-invariant diagnostic vector: [log_q, psi, |x_rep|, |beta_rep|, alpha_rep, x_0*beta_0..]."""
    x, b, a = unpack_theta_jnp(theta, I, J)
    prod_inv = x[rx] * b[rb]
    return jnp.concatenate(
        [
            jnp.array([log_q, psi], dtype=jnp.float64),
            jnp.abs(x[rx]),
            jnp.abs(b[rb]),
            a[ra],
            prod_inv,
        ],
        axis=0,
    )


def summarize_frozen_draws(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    mu_chains: np.ndarray,           # (K, n_train)
    log_mu_chains: np.ndarray,       # (K, n_train)
    p2_mean: np.ndarray,             # (n_train,)
    pi_hat_test: np.ndarray,         # (n_test,)
    log_pi_yea_test: np.ndarray,     # (n_test,)
    log_pi_nay_test: np.ndarray,     # (n_test,)
    diag_chains: Optional[np.ndarray],  # (K, S, D_diag) or None (for SMC)
    ref_nll_ideal1d: Optional[np.ndarray],
    label: str,
    wall_seconds: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    K = int(mu_chains.shape[0])
    log_z_np = np.asarray(log_z_obs, dtype=np.float64)

    mu_hat = np.mean(mu_chains, axis=0)
    log_mu_hat = logsumexp(log_mu_chains, axis=0) - math.log(float(K))
    diff_log = log_mu_hat - log_z_np
    gap_plugin = float(np.mean(np.expm1(diff_log) - diff_log))

    # Leave-one-chain-out jackknife SE
    jk_gaps = np.empty(K, dtype=np.float64)
    for k in range(K):
        m = np.arange(K) != k
        lmu_loo = logsumexp(log_mu_chains[m], axis=0) - math.log(float(K - 1))
        d_loo = lmu_loo - log_z_np
        jk_gaps[k] = float(np.mean(np.expm1(d_loo) - d_loo))
    gap_jk_se = float(math.sqrt(((K - 1.0) / float(K)) * np.sum((jk_gaps - np.mean(jk_gaps)) ** 2)))

    # Unbiased two-panel product gap (first half vs second half of chains/replicates)
    half = K // 2
    lmu_A = logsumexp(log_mu_chains[:half], axis=0) - math.log(float(half))
    lmu_B = logsumexp(log_mu_chains[half:], axis=0) - math.log(float(K - half))
    gap_split_prod = float(0.5 * np.mean(np.expm1(lmu_A - log_z_np) * np.expm1(lmu_B - log_z_np)))

    # Appendix L.4 direct between-chain plug-in bias
    var_mu_hat = np.var(mu_chains, axis=0, ddof=1) / float(K)
    safe_mu2 = np.maximum(mu_hat * mu_hat, 1e-300)
    plugin_bias_direct = float(0.5 * np.mean(var_mu_hat / safe_mu2))

    # Between-chain max/rms discrepancy on mu_e (direct convergence metric on O!)
    mu_std_between = np.std(mu_chains, axis=0, ddof=1)
    rms_between_chain_mu = float(np.sqrt(np.mean(mu_std_between ** 2)))

    cv2_obs = np.maximum(p2_mean - mu_hat * mu_hat, 0.0) / safe_mu2
    mean_cv2 = float(np.mean(cv2_obs))

    # Reflection-invariant Rhat / ESS
    rhat_logq = float("nan")
    ess_logq = float("nan")
    rhat_psi = float("nan")
    max_rhat_inv = float("nan")
    med_ess_inv = float("nan")
    if diag_chains is not None and diag_chains.shape[1] >= 8:
        rhat_logq, ess_logq = compute_rank_split_rhat_and_bulk_ess(diag_chains[:, :, 0])
        rhat_psi, _ = compute_rank_split_rhat_and_bulk_ess(diag_chains[:, :, 1])
        rhs, esss = [], []
        for d_i in range(2, diag_chains.shape[2]):
            rh, es = compute_rank_split_rhat_and_bulk_ess(diag_chains[:, :, d_i])
            if math.isfinite(rh):
                rhs.append(rh)
            if math.isfinite(es):
                esss.append(es)
        if rhs:
            max_rhat_inv = float(max(rhs))
            med_ess_inv = float(np.median(esss))

    log_p_true_test = np.where(ds.test_y == 1, log_pi_yea_test, log_pi_nay_test)
    tm = compute_test_metrics(
        ds.test_y, pi_hat_test, log_pi_yea_test, log_pi_nay_test, log_p_true_test, n_bins=20
    )
    boot = None
    if ref_nll_ideal1d is not None:
        boot = paired_bootstrap_nll_diff(tm["nll_vec"], ref_nll_ideal1d, n_resamples=1_000, seed=0)
    tm.pop("nll_vec", None)

    out: Dict[str, Any] = {
        "label": label,
        "n_chains": K,
        "gap_plugin": gap_plugin,
        "gap_jk_se": gap_jk_se,
        "gap_split_prod": gap_split_prod,
        "gap_bias_corrected": float(gap_plugin - plugin_bias_direct),
        "plugin_bias_direct": plugin_bias_direct,
        "rms_between_chain_mu": rms_between_chain_mu,
        "mean_cv2": mean_cv2,
        "rhat_logq": float(rhat_logq),
        "ess_logq": float(ess_logq),
        "rhat_psi": float(rhat_psi),
        "max_rhat_inv": max_rhat_inv,
        "med_ess_inv": med_ess_inv,
        "nll": tm["nll"],
        "brier": tm["brier"],
        "ece": tm["ece"],
        "test_acc": tm["test_acc"],
        "max_nll": tm["max_nll"],
        "n_gt_10_nats": tm["n_gt_10_nats"],
        "bins": tm["bins"],
        "bootstrap_vs_ideal1d": boot,
        "wall_seconds": float(wall_seconds),
        "mu_hat": mu_hat,
        "log_mu_hat": log_mu_hat,
        "pi_hat_test": pi_hat_test,
        "log_pi_yea_test": log_pi_yea_test,
        "log_pi_nay_test": log_pi_nay_test,
        "log_p_true_test": log_p_true_test,
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Exact DE-MC Mode-Hopping Sweep (Symmetric Ensemble Proposal, 1 Forward Eval)
# ---------------------------------------------------------------------------


def _de_mode_hop_sweep(
    thetas: jnp.ndarray,       # (K, dim)
    log_qs: jnp.ndarray,       # (K,)
    tgt: FlatTargetBundle,
    tau: float,
    key: jax.Array,
    gamma_mode_hop_prob: float = 0.5,
    jitter_scale: float = 1e-3,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One exact symmetric Differential Evolution sweep (ter Braak 2006) over K >= 4 chains.

    Uses a 2-half partition (update chains 0..K/2-1 using partner pairs strictly from K/2..K-1,
    then update K/2..K-1 using partner pairs strictly from 0..K/2-1) so every proposal is
    EXACTLY symmetric and satisfies strict detailed balance for Q_z^{otimes K}!
    """
    K, dim = thetas.shape
    half = K // 2
    gamma_std = 2.38 / math.sqrt(2.0 * dim)
    tau_f = float(tau)

    def _update_half(active_th, active_lq, ref_th, sub_key):
        n_act = active_th.shape[0]
        n_ref = ref_th.shape[0]
        k1, k2, kg, kj, ka = jr.split(sub_key, 5)
        r1 = jr.randint(k1, (n_act,), 0, n_ref)
        r2_raw = jr.randint(k2, (n_act,), 0, n_ref - 1)
        r2 = jnp.where(r2_raw >= r1, r2_raw + 1, r2_raw)
        is_hop = jr.uniform(kg, (n_act,), dtype=jnp.float64) < gamma_mode_hop_prob
        gamma = jnp.where(is_hop, 1.0, gamma_std)[:, None]
        noise = jitter_scale * jr.normal(kj, shape=active_th.shape, dtype=jnp.float64)
        prop_th = active_th + gamma * (ref_th[r1] - ref_th[r2]) + noise

        def _lq_fwd(th_i):
            psi_i, _, _ = eval_psi_only_flat(th_i, tgt)
            lpri_i = -0.5 * jnp.sum(tgt.prior_prec * th_i * th_i)
            return tau_f * psi_i + lpri_i

        prop_lq = jax.vmap(_lq_fwd)(prop_th)
        log_a = prop_lq - active_lq
        ap = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(ka, (n_act,), dtype=jnp.float64) < ap
        th_n = jnp.where(acc[:, None], prop_th, active_th)
        lq_n = jnp.where(acc, prop_lq, active_lq)
        return th_n, lq_n, ap

    k_a, k_b = jr.split(key)
    th_a, lq_a, ap_a = _update_half(thetas[:half], log_qs[:half], thetas[half:], k_a)
    th_b, lq_b, ap_b = _update_half(thetas[half:], log_qs[half:], th_a, k_b)
    return jnp.concatenate([th_a, th_b], axis=0), jnp.concatenate([lq_a, lq_b], axis=0), jnp.concatenate([ap_a, ap_b], axis=0)


# ---------------------------------------------------------------------------
# Streaming Moment Accumulator Helper for (K, dim) Chains
# ---------------------------------------------------------------------------


class _ChainStreamAcc(NamedTuple):
    sum_p_chain: jnp.ndarray    # (K, I, J)
    sum_p2_all: jnp.ndarray     # (I, J)
    lse_p_chain: jnp.ndarray    # (K, I, J)
    sum_pi_test: jnp.ndarray    # (n_test,)
    lse_yea_test: jnp.ndarray   # (n_test,)
    lse_nay_test: jnp.ndarray   # (n_test,)


def _init_stream_acc(K: int, I: int, J: int, n_test: int) -> _ChainStreamAcc:
    return _ChainStreamAcc(
        sum_p_chain=jnp.zeros((K, I, J), dtype=jnp.float64),
        sum_p2_all=jnp.zeros((I, J), dtype=jnp.float64),
        lse_p_chain=jnp.full((K, I, J), -jnp.inf, dtype=jnp.float64),
        sum_pi_test=jnp.zeros((n_test,), dtype=jnp.float64),
        lse_yea_test=jnp.full((n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_test=jnp.full((n_test,), -jnp.inf, dtype=jnp.float64),
    )


def _update_stream_acc(
    acc: _ChainStreamAcc,
    thetas: jnp.ndarray,   # (K, dim)
    tgt: FlatTargetBundle,
    te_i: jnp.ndarray,
    te_j: jnp.ndarray,
    rx: jnp.ndarray,
    rb: jnp.ndarray,
    ra: jnp.ndarray,
) -> Tuple[_ChainStreamAcc, jnp.ndarray]:
    def _one_eval(th):
        psi, p_m, lp_m = eval_psi_only_flat(th, tgt)
        lpri = -0.5 * jnp.sum(tgt.prior_prec * th * th)
        lq = psi + lpri
        dv = _extract_diag_vec(th, lq, psi, tgt.I, tgt.J, rx, rb, ra)
        return p_m, lp_m, dv

    p_k, lp_k, diag_k = jax.vmap(_one_eval)(thetas)
    x_k, b_k, a_k = unpack_theta_jnp(thetas, tgt.I, tgt.J)
    m_te = x_k[:, te_i] * b_k[:, te_j] - a_k[:, te_j]  # (K, n_test)
    acc_n = _ChainStreamAcc(
        sum_p_chain=acc.sum_p_chain + p_k,
        sum_p2_all=acc.sum_p2_all + jnp.sum(p_k * p_k, axis=0),
        lse_p_chain=jnp.logaddexp(acc.lse_p_chain, lp_k),
        sum_pi_test=acc.sum_pi_test + jnp.sum(jax.scipy.special.ndtr(m_te), axis=0),
        lse_yea_test=jnp.logaddexp(acc.lse_yea_test, jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0)),
        lse_nay_test=jnp.logaddexp(acc.lse_nay_test, jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0)),
    )
    return acc_n, diag_k


def _finalize_stream_acc(
    acc: _ChainStreamAcc,
    ds: RollcallDataset,
    K: int,
    n_kept: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = float(K * n_kept)
    mu_chains = np.asarray(acc.sum_p_chain, dtype=np.float64)[:, ds.train_i, ds.train_j] / float(n_kept)
    log_mu_chains = (
        np.asarray(acc.lse_p_chain, dtype=np.float64)[:, ds.train_i, ds.train_j] - math.log(float(n_kept))
    )
    p2_mean = np.asarray(acc.sum_p2_all, dtype=np.float64)[ds.train_i, ds.train_j] / total
    pi_hat_test = np.asarray(acc.sum_pi_test, dtype=np.float64) / total
    log_tot = math.log(total)
    log_pi_yea = np.asarray(acc.lse_yea_test, dtype=np.float64) - log_tot
    log_pi_nay = np.asarray(acc.lse_nay_test, dtype=np.float64) - log_tot
    return mu_chains, log_mu_chains, p2_mean, pi_hat_test, log_pi_yea, log_pi_nay


# ---------------------------------------------------------------------------
# Sampler 1: BlackJAX GHMC + MEADS (Diagonal or Low-Rank-Diag, Optional DE-MC)
# ---------------------------------------------------------------------------


def run_qz_ghmc_meads(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_positions: np.ndarray,   # (K, dim) float64
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
    n_warmup: int = 2_000,
    n_keep: int = 4_000,
    thin: int = 2,
    num_folds: int = 4,
    step_size_multiplier: float = 0.5,
    polish_accept_target: Optional[float] = None,
    polish_steps: int = 400,
    low_rank_rank: Optional[int] = None,
    use_de_hop: bool = False,
    de_every: int = 20,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "GHMC+MEADS",
    seed: int = 0,
) -> Dict[str, Any]:
    """Run BlackJAX MEADS adaptation + frozen non-reversible GHMC production (with optional
    post-MEADS step-size polish to prevent multimodal acc~0.995 conservatism, and optional DE-MC)."""
    import blackjax

    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=item_prec, lam_scale=lam_scale)
    logdensity_fn = make_logdensity_fn(tgt, tau=1.0)
    K = int(init_positions.shape[0])
    assert K % num_folds == 0
    assert n_keep % thin == 0
    n_saved = n_keep // thin

    meads = blackjax.meads_adaptation(
        logdensity_fn,
        num_chains=K,
        num_folds=num_folds,
        step_size_multiplier=step_size_multiplier,
        adaptation_info_fn=lambda *args: None,
        low_rank_rank=low_rank_rank,
    )
    key = jr.key(101_000 + int(seed))
    key, k_ad = jr.split(key)
    init_pos_j = jnp.asarray(init_positions, dtype=jnp.float64)
    (last_states, params), _ = jax.jit(lambda k, p: meads.run(k, p, num_steps=n_warmup))(k_ad, init_pos_j)
    jax.block_until_ready(last_states.position)

    # Optional short RM step-size polish keeping MEADS's adapted metric, scaling alpha/delta proportionally
    if polish_accept_target is not None and polish_steps > 0:
        kern_raw = blackjax.mcmc.ghmc.build_kernel()
        metric_m = params["momentum_inverse_scale"]
        base_eps = jnp.maximum(jnp.asarray(params["step_size"], dtype=jnp.float64), 1e-5)
        base_alpha = jnp.asarray(params["alpha"], dtype=jnp.float64)
        gamma_eff = -jnp.log(jnp.maximum(1.0 - base_alpha, 1e-6)) / (2.0 * base_eps)

        @jax.jit
        def run_polish(st0, rng_key):
            def body(carry, step_idx):
                st, le, le_s, le_c = carry
                eps_c = jnp.exp(le)
                a_c = jnp.clip(1.0 - jnp.exp(-2.0 * eps_c * gamma_eff), 0.02, 0.80)
                d_c = 0.5 * a_c
                ks = jr.split(jr.fold_in(rng_key, step_idx), K)
                st_n, info = jax.vmap(lambda k, s: kern_raw(k, s, logdensity_fn, eps_c, metric_m, a_c, d_c))(ks, st)
                ma = jnp.mean(info.is_accepted.astype(jnp.float64))
                # Aggressive multiplicative polish so acc~0.999 baby-step eps climbs 50x quickly to target_acc
                eta = 1.2 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 60.0, 0.55)
                le_u = jnp.clip(le + eta * (ma - float(polish_accept_target)), math.log(1e-5), math.log(2.0))
                in_avg = step_idx >= (polish_steps // 2)
                return (
                    st_n,
                    le_u,
                    le_s + jnp.where(in_avg, le_u, 0.0),
                    le_c + jnp.where(in_avg, jnp.int64(1), jnp.int64(0)),
                ), ma

            (st_f, _, le_s, le_c), _ = jax.lax.scan(
                body, (st0, jnp.log(base_eps), jnp.float64(0.0), jnp.int64(0)), jnp.arange(polish_steps)
            )
            eps_f = jnp.exp(le_s / jnp.maximum(le_c.astype(jnp.float64), 1.0))
            a_f = jnp.clip(1.0 - jnp.exp(-2.0 * eps_f * gamma_eff), 0.02, 0.80)
            return st_f, eps_f, a_f, 0.5 * a_f

        key, k_pol = jr.split(key)
        last_states, eps_p, alpha_p, delta_p = run_polish(last_states, k_pol)
        jax.block_until_ready(eps_p)
        params = {
            **params,
            "step_size": eps_p,
            "alpha": alpha_p,
            "delta": delta_p,
        }

    t_adapt = time.perf_counter() - t0

    ghmc_alg = blackjax.ghmc(logdensity_fn, **params)
    step_one = ghmc_alg.step

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)

    chunk_saved = min(100, n_saved)
    assert n_saved % chunk_saved == 0
    n_chunks = n_saved // chunk_saved

    @jax.jit
    def run_prod_chunk(states0, acc0: _ChainStreamAcc, rng_key: jax.Array, base_step: jnp.ndarray):
        def saved_body(carry, local_s):
            st, acc = carry
            k_sub = jr.fold_in(rng_key, local_s)

            def inner_body(st_c, t_sub):
                global_t = (base_step + local_s) * thin + t_sub
                k_step = jr.fold_in(k_sub, t_sub)
                k_gh, k_de, k_re = jr.split(k_step, 3)
                ks = jr.split(k_gh, K)
                st_n, info = jax.vmap(step_one)(ks, st_c)

                if use_de_hop:
                    do_de = ((global_t + 1) % de_every) == 0

                    def _do_de_fn(s_in):
                        th_de, _, de_ap = _de_mode_hop_sweep(
                            s_in.position, s_in.logdensity, tgt, tau=1.0, key=k_de
                        )
                        # Re-initialize momentum/grad cleanly after DE jump to preserve exact invariance
                        s_re = jax.vmap(ghmc_alg.init)(th_de, jr.split(k_re, K))
                        return s_re, jnp.mean(de_ap)

                    st_n, de_a = jax.lax.cond(
                        do_de,
                        _do_de_fn,
                        lambda s_in: (s_in, jnp.float64(0.0)),
                        st_n,
                    )
                else:
                    de_a = jnp.float64(0.0)
                return st_n, (jnp.mean(info.is_accepted.astype(jnp.float64)), de_a)

            st_f, (acc_h, de_h) = jax.lax.scan(inner_body, st, jnp.arange(thin))
            acc_n, diag_k = _update_stream_acc(acc, st_f.position, tgt, te_i, te_j, rx, rb, ra)
            return (st_f, acc_n), (diag_k, jnp.mean(acc_h), jnp.max(de_h))

        (st_out, acc_out), (diag_c, accs_c, des_c) = jax.lax.scan(
            saved_body, (states0, acc0), jnp.arange(chunk_saved)
        )
        return st_out, acc_out, diag_c, jnp.mean(accs_c), jnp.mean(des_c)

    acc = _init_stream_acc(K, tgt.I, tgt.J, ds.n_test)
    states = last_states
    diag_list = []
    acc_list = []
    de_list = []
    for ch_i in range(n_chunks):
        key, k_ch = jr.split(key)
        states, acc, diag_c, a_j, de_j = run_prod_chunk(states, acc, k_ch, jnp.int64(ch_i * chunk_saved))
        jax.block_until_ready(a_j)
        diag_list.append(np.asarray(diag_c, dtype=np.float64))
        acc_list.append(float(a_j))
        de_list.append(float(de_j))

    wall = time.perf_counter() - t0
    diag_arr = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)  # (K, n_saved, D_diag)
    mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te = _finalize_stream_acc(acc, ds, K, n_saved)

    extra = {
        "n_warmup": n_warmup,
        "n_keep": n_keep,
        "thin": thin,
        "low_rank_rank": low_rank_rank,
        "use_de_hop": use_de_hop,
        "step_size": float(params["step_size"]),
        "alpha": float(params["alpha"]),
        "delta": float(params["delta"]),
        "accept_rate": float(np.mean(acc_list)),
        "de_accept_rate": float(np.mean(de_list)) if use_de_hop else None,
        "adapt_seconds": float(t_adapt),
        "grad_evals_total": int(K * (n_warmup + n_keep)),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] K={K} eps={extra['step_size']:.4f} alpha={extra['alpha']:.4f} acc={extra['accept_rate']:.3f} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} maxRhat={res['max_rhat_inv']:.4f} "
        f"medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sampler 2: Pure pCN & Exact-Prior inf-MALA (Crank-Nicolson Langevin)
# ---------------------------------------------------------------------------


def run_qz_pcn_or_infmala(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_positions: np.ndarray,   # (K, dim)
    mode: str = "inf_mala",       # "pcn" or "inf_mala"
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
    n_warmup: int = 1_500,
    n_keep: int = 4_000,
    thin: int = 2,
    target_accept: Optional[float] = None,
    use_de_hop: bool = False,
    de_every: int = 20,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run exact prior-preserving pCN (gradient-free) or inf-MALA (Cotter et al. 2013)."""
    assert mode in ("pcn", "inf_mala")
    if target_accept is None:
        target_accept = 0.234 if mode == "pcn" else 0.574
    if label is None:
        label = f"{'pCN' if mode == 'pcn' else 'inf-MALA'}{'+DE' if use_de_hop else ''}"

    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=item_prec, lam_scale=lam_scale)
    K = int(init_positions.shape[0])
    assert n_keep % thin == 0
    n_saved = n_keep // thin

    class _CNState(NamedTuple):
        theta: jnp.ndarray     # (K, dim)
        psi: jnp.ndarray       # (K,)
        g_psi: jnp.ndarray     # (K, dim) (zeros for pure pCN)

    def _init_state(th_k):
        if mode == "pcn":
            psi_k, _, _ = jax.vmap(lambda t: eval_psi_only_flat(t, tgt))(th_k)
            return _CNState(theta=th_k, psi=psi_k, g_psi=jnp.zeros_like(th_k))
        psi_k, _, g_k, _, _, _ = jax.vmap(lambda t: eval_split_flat(t, tgt))(th_k)
        return _CNState(theta=th_k, psi=psi_k, g_psi=g_k)

    def _pcn_step_one(th, psi, step_beta, key):
        k_xi, k_ac = jr.split(key)
        beta = jnp.clip(step_beta, 1e-6, 0.9999)
        a = jnp.sqrt(jnp.maximum(1.0 - beta * beta, 1e-12))
        xi = jr.normal(k_xi, shape=(tgt.dim,), dtype=jnp.float64) * tgt.prior_std
        th_p = a * th + beta * xi
        psi_p, _, _ = eval_psi_only_flat(th_p, tgt)
        log_a = psi_p - psi
        ap = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_ac, dtype=jnp.float64) < ap
        return jnp.where(acc, th_p, th), jnp.where(acc, psi_p, psi), ap

    def _infmala_step_one(th, psi, g_psi, delta, key):
        """Cotter et al. (2013) inf-MALA with exact Gaussian prior invariance."""
        k_xi, k_ac = jr.split(key)
        denom = 1.0 + 0.5 * delta
        a = (1.0 - 0.5 * delta) / denom
        b = delta / denom
        c = jnp.sqrt(2.0 * delta) / denom
        xi = jr.normal(k_xi, shape=(tgt.dim,), dtype=jnp.float64) * tgt.prior_std
        th_p = a * th + b * (tgt.prior_var * g_psi) + c * xi
        psi_p, _, g_p, _, _, _ = eval_split_flat(th_p, tgt)

        def _rho(th_cur, th_other, psi_cur, g_cur):
            return (
                psi_cur
                + 0.5 * jnp.sum((th_other - th_cur) * g_cur)
                + 0.25 * delta * jnp.sum((th_cur + th_other) * g_cur)
                - 0.25 * delta * jnp.sum(tgt.prior_var * g_cur * g_cur)
            )

        log_a = _rho(th_p, th, psi_p, g_p) - _rho(th, th_p, psi, g_psi)
        valid = jnp.isfinite(log_a) & jnp.isfinite(psi_p) & jnp.all(jnp.isfinite(th_p))
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_ac, dtype=jnp.float64) < ap
        return (
            jnp.where(acc, th_p, th),
            jnp.where(acc, psi_p, psi),
            jnp.where(acc, g_p, g_psi),
            ap,
        )

    def _step_all(st: _CNState, param_val: jnp.ndarray, key: jax.Array):
        ks = jr.split(key, K)
        if mode == "pcn":
            th_n, psi_n, aps = jax.vmap(_pcn_step_one, in_axes=(0, 0, None, 0))(st.theta, st.psi, param_val, ks)
            return _CNState(theta=th_n, psi=psi_n, g_psi=st.g_psi), aps
        th_n, psi_n, g_n, aps = jax.vmap(_infmala_step_one, in_axes=(0, 0, 0, None, 0))(
            st.theta, st.psi, st.g_psi, param_val, ks
        )
        return _CNState(theta=th_n, psi=psi_n, g_psi=g_n), aps

    init_param = 0.01 if mode == "pcn" else 0.002
    log_p_lo = math.log(1e-6)
    log_p_hi = math.log(0.999) if mode == "pcn" else math.log(2.0)
    adapt_end = int(0.8 * n_warmup)
    avg_start = int(0.5 * adapt_end)

    @jax.jit
    def run_warmup(st0: _CNState, rng_key: jax.Array):
        def body(carry, step_idx):
            st, lp, lp_sum, lp_cnt = carry
            k_s, k_de = jr.split(jr.fold_in(rng_key, step_idx))
            p_val = jnp.exp(lp)
            st_n, aps = _step_all(st, p_val, k_s)
            if use_de_hop:
                do_de = ((step_idx + 1) % de_every) == 0

                def _apply_de(s_in):
                    lpri = -0.5 * jnp.sum(tgt.prior_prec[None, :] * s_in.theta * s_in.theta, axis=1)
                    th_d, _, _ = _de_mode_hop_sweep(s_in.theta, s_in.psi + lpri, tgt, tau=1.0, key=k_de)
                    return _init_state(th_d)

                st_n = jax.lax.cond(do_de, _apply_de, lambda s_in: s_in, st_n)

            ma = jnp.mean(aps)
            eta = 0.12 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 50.0, 0.6)
            lp_upd = jnp.clip(lp + eta * (ma - target_accept), log_p_lo, log_p_hi)
            in_ad = step_idx < adapt_end
            in_av = (step_idx >= avg_start) & (step_idx < adapt_end)
            lp_sum_n = lp_sum + jnp.where(in_av, lp_upd, 0.0)
            lp_cnt_n = lp_cnt + jnp.where(in_av, jnp.int64(1), jnp.int64(0))
            is_frz = step_idx == (adapt_end - 1)
            lp_frz = lp_sum_n / jnp.maximum(lp_cnt_n.astype(jnp.float64), 1.0)
            lp_n = jnp.where(is_frz, lp_frz, jnp.where(in_ad, lp_upd, lp))
            return (st_n, lp_n, lp_sum_n, lp_cnt_n), ma

        (st_f, lp_f, _, _), acc_h = jax.lax.scan(
            body,
            (st0, jnp.float64(math.log(init_param)), jnp.float64(0.0), jnp.int64(0)),
            jnp.arange(n_warmup),
        )
        return st_f, jnp.exp(lp_f), jnp.mean(acc_h[adapt_end:])

    key = jr.key(202_000 + int(seed) + (0 if mode == "pcn" else 500))
    st = jax.jit(_init_state)(jnp.asarray(init_positions, dtype=jnp.float64))
    key, k_wu = jr.split(key)
    st, p_prod_j, wu_acc_j = run_warmup(st, k_wu)
    jax.block_until_ready(p_prod_j)
    p_prod = float(p_prod_j)

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)
    chunk_saved = min(100, n_saved)
    assert n_saved % chunk_saved == 0
    n_chunks = n_saved // chunk_saved

    @jax.jit
    def run_prod_chunk(st0: _CNState, acc0: _ChainStreamAcc, rng_key: jax.Array, base_step: jnp.ndarray):
        def saved_body(carry, local_s):
            st_c, acc_c = carry
            k_sub = jr.fold_in(rng_key, local_s)

            def inner_body(sc, t_sub):
                global_t = (base_step + local_s) * thin + t_sub
                k_s, k_de = jr.split(jr.fold_in(k_sub, t_sub))
                sc_n, aps = _step_all(sc, p_prod_j, k_s)
                if use_de_hop:
                    do_de = ((global_t + 1) % de_every) == 0

                    def _apply_de(s_in):
                        lpri = -0.5 * jnp.sum(tgt.prior_prec[None, :] * s_in.theta * s_in.theta, axis=1)
                        th_d, _, dap = _de_mode_hop_sweep(s_in.theta, s_in.psi + lpri, tgt, tau=1.0, key=k_de)
                        return _init_state(th_d), jnp.mean(dap)

                    sc_n, da = jax.lax.cond(do_de, _apply_de, lambda s_in: (s_in, jnp.float64(0.0)), sc_n)
                else:
                    da = jnp.float64(0.0)
                return sc_n, (jnp.mean(aps), da)

            st_f, (ah, dh) = jax.lax.scan(inner_body, st_c, jnp.arange(thin))
            acc_n, diag_k = _update_stream_acc(acc_c, st_f.theta, tgt, te_i, te_j, rx, rb, ra)
            return (st_f, acc_n), (diag_k, jnp.mean(ah), jnp.max(dh))

        (st_out, acc_out), (diag_c, accs_c, des_c) = jax.lax.scan(
            saved_body, (st0, acc0), jnp.arange(chunk_saved)
        )
        return st_out, acc_out, diag_c, jnp.mean(accs_c), jnp.mean(des_c)

    acc = _init_stream_acc(K, tgt.I, tgt.J, ds.n_test)
    diag_list, acc_list = [], []
    for ch_i in range(n_chunks):
        key, k_ch = jr.split(key)
        st, acc, diag_c, a_j, _ = run_prod_chunk(st, acc, k_ch, jnp.int64(ch_i * chunk_saved))
        jax.block_until_ready(a_j)
        diag_list.append(np.asarray(diag_c, dtype=np.float64))
        acc_list.append(float(a_j))

    wall = time.perf_counter() - t0
    diag_arr = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)
    mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te = _finalize_stream_acc(acc, ds, K, n_saved)
    extra = {
        "mode": mode,
        "param_prod": p_prod,
        "accept_rate": float(np.mean(acc_list)),
        "warmup_tail_accept": float(wu_acc_j),
        "use_de_hop": use_de_hop,
        "grad_evals_total": 0 if mode == "pcn" else int(K * (n_warmup + n_keep)),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] K={K} param={p_prod:.5f} acc={extra['accept_rate']:.3f} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} maxRhat={res['max_rhat_inv']:.4f} "
        f"medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sampler 3: BlackJAX Window-Adapted NUTS
# ---------------------------------------------------------------------------


def run_qz_nuts(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_positions: np.ndarray,      # (K, dim)
    initial_inv_mass: Optional[np.ndarray] = None,
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
    n_warmup: int = 500,
    n_keep: int = 1_000,
    max_num_doublings: int = 7,      # max L = 128
    target_accept: float = 0.8,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "NUTS (window-adapted)",
    seed: int = 0,
) -> Dict[str, Any]:
    """Run K chains of BlackJAX window-adapted NUTS (Stan-style diagonal M^{-1} + dual averaging)."""
    import blackjax

    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=item_prec, lam_scale=lam_scale)
    logdensity_fn = make_logdensity_fn(tgt, tau=1.0)
    K = int(init_positions.shape[0])
    init_imm = (
        jnp.asarray(initial_inv_mass, dtype=jnp.float64)
        if initial_inv_mass is not None
        else tgt.prior_var
    )

    wu_alg = blackjax.window_adaptation(
        blackjax.nuts,
        logdensity_fn,
        is_mass_matrix_diagonal=True,
        initial_inverse_mass_matrix=init_imm,
        initial_step_size=0.05,
        target_acceptance_rate=target_accept,
        max_num_doublings=max_num_doublings,
        adaptation_info_fn=lambda *args: None,
    )

    key = jr.key(303_000 + int(seed))
    key, k_wu = jr.split(key)
    wu_keys = jr.split(k_wu, K)
    init_pos_j = jnp.asarray(init_positions, dtype=jnp.float64)

    # Adapt each chain independently via vmap, then pool geometric-mean step_size & mean inv_mass
    (wu_states, wu_params), _ = jax.jit(
        jax.vmap(lambda k, p: wu_alg.run(k, p, num_steps=n_warmup))
    )(wu_keys, init_pos_j)
    jax.block_until_ready(wu_states.position)
    t_adapt = time.perf_counter() - t0

    # Shared frozen parameters across all K chains for exact homogeneous kernel
    step_size_shared = jnp.exp(jnp.mean(jnp.log(wu_params["step_size"])))
    imm_shared = jnp.mean(wu_params["inverse_mass_matrix"], axis=0)
    nuts_alg = blackjax.nuts(
        logdensity_fn,
        step_size=step_size_shared,
        inverse_mass_matrix=imm_shared,
        max_num_doublings=max_num_doublings,
    )
    step_one = nuts_alg.step

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)

    chunk_size = min(50, n_keep)
    assert n_keep % chunk_size == 0
    n_chunks = n_keep // chunk_size

    @jax.jit
    def run_prod_chunk(states0, acc0: _ChainStreamAcc, rng_key: jax.Array):
        def body(carry, local_idx):
            st, acc = carry
            ks = jr.split(jr.fold_in(rng_key, local_idx), K)
            st_n, info = jax.vmap(step_one)(ks, st)
            acc_n, diag_k = _update_stream_acc(acc, st_n.position, tgt, te_i, te_j, rx, rb, ra)
            return (st_n, acc_n), (
                diag_k,
                jnp.mean(info.acceptance_rate),
                jnp.mean(info.num_integration_steps.astype(jnp.float64)),
                jnp.sum(info.is_divergent.astype(jnp.int64)),
            )

        (st_f, acc_f), (diag_c, acc_h, steps_h, div_h) = jax.lax.scan(
            body, (states0, acc0), jnp.arange(chunk_size)
        )
        return st_f, acc_f, diag_c, jnp.mean(acc_h), jnp.mean(steps_h), jnp.sum(div_h)

    acc = _init_stream_acc(K, tgt.I, tgt.J, ds.n_test)
    states = wu_states
    diag_list, acc_list, lsteps_list = [], [], []
    n_div = 0
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        states, acc, diag_c, a_j, ls_j, d_j = run_prod_chunk(states, acc, k_ch)
        jax.block_until_ready(a_j)
        diag_list.append(np.asarray(diag_c, dtype=np.float64))
        acc_list.append(float(a_j))
        lsteps_list.append(float(ls_j))
        n_div += int(d_j)

    wall = time.perf_counter() - t0
    diag_arr = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)
    mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te = _finalize_stream_acc(acc, ds, K, n_keep)
    mean_lf = float(np.mean(lsteps_list))
    extra = {
        "n_warmup": n_warmup,
        "n_keep": n_keep,
        "max_num_doublings": max_num_doublings,
        "step_size": float(step_size_shared),
        "imm_x_med": float(np.median(np.asarray(imm_shared[: tgt.I]))),
        "accept_rate": float(np.mean(acc_list)),
        "mean_leapfrog_steps": mean_lf,
        "n_divergences": n_div,
        "adapt_seconds": float(t_adapt),
        "grad_evals_prod": int(round(K * n_keep * mean_lf)),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] K={K} eps={extra['step_size']:.4f} imm_x={extra['imm_x_med']:.3f} "
        f"meanL={mean_lf:.1f} acc={extra['accept_rate']:.3f} div={n_div} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} maxRhat={res['max_rhat_inv']:.4f} "
        f"medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sampler 4: Adapted-Metric MCLMC (BlackJAX isokinetic MN2)
# ---------------------------------------------------------------------------


def run_qz_mclmc(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_positions: np.ndarray,    # (K, dim)
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
    n_warmup: int = 2_000,
    n_keep: int = 4_000,
    thin: int = 2,
    desired_eevpd: float = 1e-4,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "MCLMC (adapted metric)",
    seed: int = 0,
) -> Dict[str, Any]:
    """Run BlackJAX MCLMC (MN2 isokinetic integrator) with pooled diagonal mass-matrix adaptation."""
    import blackjax
    from blackjax.mcmc.integrators import isokinetic_mclachlan

    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=item_prec, lam_scale=lam_scale)
    logdensity_fn = make_logdensity_fn(tgt, tau=1.0)
    K = int(init_positions.shape[0])
    assert n_keep % thin == 0
    n_saved = n_keep // thin

    init_pos_j = jnp.asarray(init_positions, dtype=jnp.float64)
    key = jr.key(404_000 + int(seed))

    # Start with diagonal scale from initial dispersion blended with prior var
    emp_var = jnp.var(init_pos_j, axis=0)
    inv_mass = jnp.clip(0.5 * emp_var + 0.5 * tgt.prior_var, 1e-4, 10.0)
    L_val = float(math.sqrt(tgt.dim))
    eps_val = 0.05

    def _run_mclmc_stage(pos0, imm, L_s, eps0, n_steps, adapt_eps, rng_key):
        # Whitened space w: theta = sqrt(imm) * w
        sqrt_imm = jnp.sqrt(imm)

        def logd_w(w):
            return logdensity_fn(sqrt_imm * w)

        kern = blackjax.mcmc.mclmc.build_kernel(
            integrator=isokinetic_mclachlan,
            desired_energy_var_max_ratio=jnp.inf,
        )
        k_in, k_run = jr.split(rng_key)
        w0 = pos0 / sqrt_imm[None, :]
        st0 = jax.vmap(lambda w, k: blackjax.mcmc.mclmc.init(w, logd_w, k))(w0, jr.split(k_in, K))

        ones_imm = jnp.ones((tgt.dim,), dtype=jnp.float64)

        def body(carry, step_idx):
            st, le = carry
            eps_c = jnp.exp(le)
            ks = jr.split(jr.fold_in(k_run, step_idx), K)
            st_n, info = jax.vmap(lambda k, s: kern(k, s, logd_w, ones_imm, L_s, eps_c))(ks, st)
            # Energy error variance per dimension
            de2 = jnp.mean(info.energy_change ** 2) / float(tgt.dim)
            if adapt_eps:
                # Smooth log-step controller targeting desired_eevpd
                ratio = jnp.clip(de2 / desired_eevpd, 1e-4, 1e4)
                eta = 0.05 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 100.0, 0.5)
                le_n = jnp.clip(le - eta * jnp.log(ratio) / 6.0, math.log(1e-4), math.log(1.0))
            else:
                le_n = le
            return (st_n, le_n), (st_n.position * sqrt_imm[None, :], de2)

        (st_f, le_f), (pos_hist, de2_hist) = jax.lax.scan(
            body, (st0, jnp.log(jnp.asarray(eps0, dtype=jnp.float64))), jnp.arange(n_steps)
        )
        return st_f.position * sqrt_imm[None, :], jnp.exp(le_f), pos_hist, de2_hist

    # Two-pass warmup: pass 1 adapts eps & estimates cross-chain variance; pass 2 retunes eps with updated imm
    n_p1 = n_warmup // 2
    n_p2 = n_warmup - n_p1
    key, k1, k2 = jr.split(key, 3)
    pos1, eps1, hist1, _ = jax.jit(_run_mclmc_stage, static_argnums=(4, 5))(
        init_pos_j, inv_mass, L_val, eps_val, n_p1, True, k1
    )
    jax.block_until_ready(eps1)
    # Pooled variance from second half of pass 1
    var1 = jnp.var(hist1[n_p1 // 2 :].reshape(-1, tgt.dim), axis=0)
    inv_mass = jnp.clip(var1, 1e-4, 25.0)
    L_val = float(math.sqrt(tgt.dim))

    pos2, eps_prod_j, _, de2_p2 = jax.jit(_run_mclmc_stage, static_argnums=(4, 5))(
        pos1, inv_mass, L_val, float(eps1), n_p2, True, k2
    )
    jax.block_until_ready(eps_prod_j)
    eps_prod = float(eps_prod_j)
    t_adapt = time.perf_counter() - t0

    # Production with frozen (inv_mass, L_val, eps_prod)
    sqrt_imm = jnp.sqrt(inv_mass)

    def logd_w(w):
        return logdensity_fn(sqrt_imm * w)

    kern = blackjax.mcmc.mclmc.build_kernel(
        integrator=isokinetic_mclachlan,
        desired_energy_var_max_ratio=jnp.inf,
    )
    key, k_st = jr.split(key)
    states = jax.jit(
        jax.vmap(lambda w, k: blackjax.mcmc.mclmc.init(w, logd_w, k))
    )(pos2 / sqrt_imm[None, :], jr.split(k_st, K))

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)
    chunk_saved = min(100, n_saved)
    assert n_saved % chunk_saved == 0
    n_chunks = n_saved // chunk_saved

    ones_imm = jnp.ones((tgt.dim,), dtype=jnp.float64)

    @jax.jit
    def run_prod_chunk(st0, acc0: _ChainStreamAcc, rng_key: jax.Array):
        def saved_body(carry, local_s):
            st_c, acc_c = carry
            k_sub = jr.fold_in(rng_key, local_s)

            def inner_body(sc, t_sub):
                ks = jr.split(jr.fold_in(k_sub, t_sub), K)
                sc_n, info = jax.vmap(lambda k, s: kern(k, s, logd_w, ones_imm, L_val, eps_prod_j))(ks, sc)
                de2 = jnp.mean(info.energy_change ** 2) / float(tgt.dim)
                return sc_n, de2

            st_f, de2_h = jax.lax.scan(inner_body, st_c, jnp.arange(thin))
            th_f = st_f.position * sqrt_imm[None, :]
            acc_n, diag_k = _update_stream_acc(acc_c, th_f, tgt, te_i, te_j, rx, rb, ra)
            return (st_f, acc_n), (diag_k, jnp.mean(de2_h))

        (st_out, acc_out), (diag_c, de2_c) = jax.lax.scan(
            saved_body, (st0, acc0), jnp.arange(chunk_saved)
        )
        return st_out, acc_out, diag_c, jnp.mean(de2_c)

    acc = _init_stream_acc(K, tgt.I, tgt.J, ds.n_test)
    diag_list, de2_list = [], []
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        states, acc, diag_c, d_j = run_prod_chunk(states, acc, k_ch)
        jax.block_until_ready(d_j)
        diag_list.append(np.asarray(diag_c, dtype=np.float64))
        de2_list.append(float(d_j))

    wall = time.perf_counter() - t0
    diag_arr = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)
    mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te = _finalize_stream_acc(acc, ds, K, n_saved)
    extra = {
        "eps_prod": eps_prod,
        "L_val": L_val,
        "prod_eevpd": float(np.mean(de2_list)),
        "imm_x_med": float(np.median(np.asarray(inv_mass[: tgt.I]))),
        "adapt_seconds": float(t_adapt),
        "grad_evals_total": int(2 * K * (n_warmup + n_keep)),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] K={K} eps={eps_prod:.4f} eevpd={extra['prod_eevpd']:.2e} imm_x={extra['imm_x_med']:.3f} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} maxRhat={res['max_rhat_inv']:.4f} "
        f"medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sampler 5: Upgraded NRPT-HMC (tau_0 = 0 Exact Prior + Per-Rung M_r^{-1} & eps_r)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NRPTv2Config:
    n_replicates: int = 4
    n_temps: int = 64              # rungs from tau_min (0.0) to 1.0
    tau_min: float = 0.0           # 0.0 => exact i.i.d. prior draws at rung 0 every swap step!
    n_leapfrog: int = 6
    n_adapt_rounds: int = 3
    n_adapt_steps_per_round: int = 250
    n_warmup_equil: int = 400
    n_keep: int = 3_000
    target_accept: float = 0.80
    item_prec: float = 1.0
    lam_scale: float = 1.0
    chunk_size: int = 100
    rung_block: int = 16           # vmap block size over R rungs to cap peak VRAM on large I*J (House)
    seed: int = 0


class _RungFlatCache(NamedTuple):
    theta: jnp.ndarray      # (R, dim)
    psi: jnp.ndarray        # (R,)
    log_pri: jnp.ndarray    # (R,)
    g_psi: jnp.ndarray      # (R, dim)
    g_pri: jnp.ndarray      # (R, dim)


def _adapt_ladder_syed(taus: np.ndarray, mean_swap_acc: np.ndarray) -> np.ndarray:
    R = len(taus)
    rej = np.clip(1.0 - np.asarray(mean_swap_acc, dtype=np.float64), 1e-4, 0.999)
    cum = np.concatenate([[0.0], np.cumsum(rej)])
    total_lam = float(cum[-1])
    if total_lam <= 1e-8:
        return taus.copy()
    targets = np.linspace(0.0, total_lam, R)
    new_taus = np.interp(targets, cum, taus)
    new_taus[0] = float(taus[0])
    new_taus[-1] = 1.0
    for r in range(1, R - 1):
        new_taus[r] = max(new_taus[r], new_taus[r - 1] + 1e-6)
    return new_taus


def run_qz_nrpt_v2(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    config: NRPTv2Config = NRPTv2Config(),
    initial_taus: Optional[np.ndarray] = None,
    init_draws_pool: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "NRPT-v2",
) -> Dict[str, Any]:
    """Independent DEO NRPT-HMC with per-rung adapted diagonal mass matrix M_r^{-1}
    and per-rung step size eps_r. When tau_min == 0, rung 0 draws exact i.i.d. prior
    samples; when tau_min > 0 (e.g., 0.30, above the bilinear spin-glass transition
    at tau ~ 0.045), ladders initialize from distinct IDEAL-1D draws in one reflection half."""
    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=config.item_prec, lam_scale=config.lam_scale)
    R = int(config.n_temps)
    assert R >= 4 and R % 2 == 0
    K_rep = int(config.n_replicates)
    L = int(config.n_leapfrog)
    exact_prior_rung0 = bool(abs(config.tau_min) < 1e-12)
    chunk_size = int(config.chunk_size)
    assert config.n_keep % chunk_size == 0
    r_block = math.gcd(R, max(1, min(R, int(config.rung_block))))
    n_r_blocks = R // r_block

    def _eval_one(th: jnp.ndarray) -> _RungFlatCache:
        psi, lpri, g_psi, g_pri = eval_split_nogrid_flat(th, tgt)
        return _RungFlatCache(th, psi, lpri, g_psi, g_pri)

    def _hmc_rung_step(
        rc: _RungFlatCache,
        tau: jnp.ndarray,
        eps: jnp.ndarray,
        sigma_r: jnp.ndarray,   # (dim,) = sqrt(M_r^{-1})
        key: jax.Array,
    ) -> Tuple[_RungFlatCache, jnp.ndarray]:
        k_u, k_acc = jr.split(key)
        u0 = jr.normal(k_u, shape=(tgt.dim,), dtype=jnp.float64)
        kin0 = 0.5 * jnp.sum(u0 * u0)
        lq0 = tau * rc.psi + rc.log_pri
        h0 = -lq0 + kin0

        half_eps = 0.5 * eps
        g0 = tau * rc.g_psi + rc.g_pri
        u_c = u0 + half_eps * (sigma_r * g0)

        def lf_body(carry, idx):
            rc_c, u_ = carry
            th_n = rc_c.theta + eps * (sigma_r * u_)
            rc_n = _eval_one(th_n)
            sm = jnp.where(idx == (L - 1), half_eps, eps)
            g_n = tau * rc_n.g_psi + rc_n.g_pri
            u_n = u_ + sm * (sigma_r * g_n)
            return (rc_n, u_n), None

        (rc_p, u_p), _ = jax.lax.scan(lf_body, (rc, u_c), jnp.arange(L))
        lqp = tau * rc_p.psi + rc_p.log_pri
        kinp = 0.5 * jnp.sum(u_p * u_p)
        h_p = -lqp + kinp

        log_a = h0 - h_p
        valid = jnp.isfinite(log_a) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(rc_p.theta))
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
        rc_next = jax.tree_util.tree_map(lambda p_v, c_v: jnp.where(acc, p_v, c_v), rc_p, rc)
        return rc_next, ap

    def _move_all_rungs(
        lad: _RungFlatCache,
        taus: jnp.ndarray,
        eps_r: jnp.ndarray,
        sigma_mat: jnp.ndarray,  # (R, dim)
        key: jax.Array,
    ) -> Tuple[_RungFlatCache, jnp.ndarray]:
        k_p0, k_hmc = jr.split(key)
        ks = jr.split(k_hmc, R)
        if n_r_blocks == 1:
            lad_m, accs = jax.vmap(_hmc_rung_step, in_axes=(0, 0, 0, 0, 0))(lad, taus, eps_r, sigma_mat, ks)
        else:
            lad_b = jax.tree_util.tree_map(lambda a: a.reshape((n_r_blocks, r_block) + a.shape[1:]), lad)
            taus_b = taus.reshape((n_r_blocks, r_block))
            eps_b = eps_r.reshape((n_r_blocks, r_block))
            sig_b = sigma_mat.reshape((n_r_blocks, r_block, tgt.dim))
            ks_b = ks.reshape((n_r_blocks, r_block) + ks.shape[1:])

            def block_body(_, blk):
                l_i, t_i, e_i, s_i, k_i = blk
                lm_i, a_i = jax.vmap(_hmc_rung_step, in_axes=(0, 0, 0, 0, 0))(l_i, t_i, e_i, s_i, k_i)
                return None, (lm_i, a_i)

            _, (lad_bm, accs_b) = jax.lax.scan(block_body, None, (lad_b, taus_b, eps_b, sig_b, ks_b))
            lad_m = jax.tree_util.tree_map(lambda a: a.reshape((R,) + a.shape[2:]), lad_bm)
            accs = accs_b.reshape((R,))
        if exact_prior_rung0:
            # Exact i.i.d. draw from prior Pi at rung 0 (tau_0 = 0.0)
            th0 = jr.normal(k_p0, shape=(tgt.dim,), dtype=jnp.float64) * tgt.prior_std
            rc0 = _eval_one(th0)
            lad_m = jax.tree_util.tree_map(lambda full, r0: full.at[0].set(r0), lad_m, rc0)
            accs = accs.at[0].set(1.0)
        return lad_m, accs

    def _deo_swap(lad: _RungFlatCache, flag: jnp.ndarray, taus: jnp.ndarray, parity: jnp.ndarray, key: jax.Array):
        d_tau = taus[1:] - taus[:-1]
        d_psi = lad.psi[:-1] - lad.psi[1:]
        log_a = d_tau * d_psi
        ap_all = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        u = jr.uniform(key, shape=(R - 1,), dtype=jnp.float64)
        pair_active = (jnp.arange(R - 1) % 2) == parity
        do_swap = pair_active & (u < ap_all)

        perm = jnp.arange(R, dtype=jnp.int32)
        swap_l = jnp.concatenate([do_swap, jnp.array([False])])
        swap_r = jnp.concatenate([jnp.array([False]), do_swap])
        perm = jnp.where(swap_l, perm + 1, jnp.where(swap_r, perm - 1, perm))
        return (
            jax.tree_util.tree_map(lambda a: a[perm], lad),
            flag[perm],
            jnp.where(pair_active, ap_all, 0.0),
            pair_active.astype(jnp.float64),
        )

    @jax.jit
    def run_adapt_round(
        lad0: _RungFlatCache,
        taus: jnp.ndarray,
        log_eps0: jnp.ndarray,    # (R,)
        sigma_mat: jnp.ndarray,   # (R, dim)
        rng_key: jax.Array,
    ):
        n_steps = config.n_adapt_steps_per_round

        def body(carry, step_idx):
            lad, le, sw_s, sw_c, sum_th, sum_th2 = carry
            k_m, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            lad_m, accs = _move_all_rungs(lad, taus, jnp.exp(le), sigma_mat, k_m)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            eta = 0.08 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 40.0, 0.6)
            le_n = jnp.clip(le + eta * (accs - config.target_accept), math.log(1e-4), math.log(3.0))
            in_var = step_idx >= (n_steps // 2)
            sum_th_n = sum_th + jnp.where(in_var, lad_n.theta, 0.0)
            sum_th2_n = sum_th2 + jnp.where(in_var, lad_n.theta * lad_n.theta, 0.0)
            return (lad_n, le_n, sw_s + sw_ap, sw_c + sw_act, sum_th_n, sum_th2_n), accs

        init_carry = (
            lad0,
            log_eps0,
            jnp.zeros(R - 1, dtype=jnp.float64),
            jnp.zeros(R - 1, dtype=jnp.float64),
            jnp.zeros((R, tgt.dim), dtype=jnp.float64),
            jnp.zeros((R, tgt.dim), dtype=jnp.float64),
        )
        (lad_f, le_f, sw_s, sw_c, s1, s2), acc_h = jax.lax.scan(body, init_carry, jnp.arange(n_steps))
        mean_sw = sw_s / jnp.maximum(sw_c, 1.0)
        cnt_v = float(n_steps - n_steps // 2)
        mean_r = s1 / cnt_v
        var_r = jnp.maximum(s2 / cnt_v - mean_r * mean_r, 1e-4)
        # Regularize smoothly toward prior variance so no rung collapses
        var_reg = 0.85 * var_r + 0.15 * tgt.prior_var[None, :]
        sigma_new = jnp.sqrt(jnp.clip(var_reg, 1e-4, 16.0))
        return lad_f, le_f, sigma_new, mean_sw, jnp.mean(acc_h[-50:], axis=0)

    @jax.jit
    def run_equil(lad0: _RungFlatCache, taus: jnp.ndarray, eps_r: jnp.ndarray, sigma_mat: jnp.ndarray, rng_key: jax.Array):
        def body(lad, step_idx):
            k_m, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            lad_m, accs = _move_all_rungs(lad, taus, eps_r, sigma_mat, k_m)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return lad_n, (accs[-1], sw_ap, sw_act)

        lad_f, (ca_h, sw_ap_h, sw_act_h) = jax.lax.scan(body, lad0, jnp.arange(config.n_warmup_equil))
        return lad_f, jnp.mean(ca_h), jnp.sum(sw_ap_h, axis=0) / jnp.maximum(jnp.sum(sw_act_h, axis=0), 1.0)

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)

    class _RepAcc(NamedTuple):
        ladder: _RungFlatCache
        visited_cold: jnp.ndarray
        rt_count: jnp.ndarray
        sum_p: jnp.ndarray
        sum_p2: jnp.ndarray
        lse_p: jnp.ndarray
        sum_pi_test: jnp.ndarray
        lse_yea_test: jnp.ndarray
        lse_nay_test: jnp.ndarray
        swap_sum: jnp.ndarray
        swap_cnt: jnp.ndarray

    @jax.jit
    def run_prod_chunk(
        acc0: _RepAcc,
        taus: jnp.ndarray,
        eps_r: jnp.ndarray,
        sigma_mat: jnp.ndarray,
        rng_key: jax.Array,
        step_offset: jnp.ndarray,
    ):
        def body(acc: _RepAcc, local_idx):
            step_idx = step_offset + local_idx
            k_m, k_sw = jr.split(jr.fold_in(rng_key, local_idx))
            lad_m, accs = _move_all_rungs(acc.ladder, taus, eps_r, sigma_mat, k_m)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, vc_sw, sw_ap, sw_act = _deo_swap(lad_m, acc.visited_cold, taus, parity, k_sw)
            completed_rt = jnp.where(vc_sw[R - 1] == 0, jnp.int64(1), jnp.int64(0))
            vc_n = vc_sw.at[0].set(jnp.int32(0)).at[R - 1].set(jnp.int32(1))

            cold_th = lad_n.theta[R - 1]
            cold_psi = lad_n.psi[R - 1]
            cold_lq = cold_psi + lad_n.log_pri[R - 1]
            _, cold_p, cold_lp = eval_psi_only_flat(cold_th, tgt)

            cx, cb, ca = unpack_theta_jnp(cold_th, tgt.I, tgt.J)
            m_te = cx[te_i] * cb[te_j] - ca[te_j]
            dv = _extract_diag_vec(cold_th, cold_lq, cold_psi, tgt.I, tgt.J, rx, rb, ra)

            acc_n = _RepAcc(
                ladder=lad_n,
                visited_cold=vc_n,
                rt_count=acc.rt_count + completed_rt,
                sum_p=acc.sum_p + cold_p,
                sum_p2=acc.sum_p2 + cold_p * cold_p,
                lse_p=jnp.logaddexp(acc.lse_p, cold_lp),
                sum_pi_test=acc.sum_pi_test + jax.scipy.special.ndtr(m_te),
                lse_yea_test=jnp.logaddexp(acc.lse_yea_test, jax.scipy.special.log_ndtr(m_te)),
                lse_nay_test=jnp.logaddexp(acc.lse_nay_test, jax.scipy.special.log_ndtr(-m_te)),
                swap_sum=acc.swap_sum + sw_ap,
                swap_cnt=acc.swap_cnt + sw_act,
            )
            return acc_n, (accs[R - 1], dv)

        acc_f, (cold_accs, diag_h) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
        return acc_f, jnp.mean(cold_accs), diag_h

    key = jr.key(505_000 + int(config.seed))

    @jax.jit
    def _eval_ladder_blocked(th_all: jnp.ndarray) -> _RungFlatCache:
        if n_r_blocks == 1:
            return jax.vmap(_eval_one)(th_all)
        th_b = th_all.reshape((n_r_blocks, r_block, tgt.dim))
        _, lad_b = jax.lax.scan(lambda _, tb: (None, jax.vmap(_eval_one)(tb)), None, th_b)
        return jax.tree_util.tree_map(lambda a: a.reshape((R,) + a.shape[2:]), lad_b)

    def _init_ladder(k_in: jax.Array, rep_idx: int) -> _RungFlatCache:
        if exact_prior_rung0 or init_draws_pool is None:
            th = jr.normal(k_in, shape=(R, tgt.dim), dtype=jnp.float64) * tgt.prior_std[None, :]
        else:
            xp, bp, ap = init_draws_pool
            n_pool = int(xp.shape[0])
            idx = (np.floor(np.linspace(0, n_pool - 1, R, endpoint=False)).astype(np.int64) + rep_idx * 19) % n_pool
            th = jnp.asarray(pack_theta(xp[idx], bp[idx], ap[idx]), dtype=jnp.float64)
        return _eval_ladder_blocked(th)

    if initial_taus is not None:
        arr_t = np.asarray(initial_taus, dtype=np.float64)
        arr_t = arr_t[arr_t >= float(config.tau_min) - 1e-12]
        if len(arr_t) < 2:
            arr_t = np.linspace(float(config.tau_min), 1.0, R)
        src_x = np.linspace(0.0, 1.0, len(arr_t))
        taus_np = np.interp(np.linspace(0.0, 1.0, R), src_x, arr_t)
        taus_np[0] = float(config.tau_min)
        taus_np[-1] = 1.0
    else:
        u_grid = np.linspace(0.0, 1.0, R)
        taus_np = float(config.tau_min) + (1.0 - float(config.tau_min)) * (u_grid ** (1.6 if exact_prior_rung0 else 1.0))
        taus_np[0] = float(config.tau_min)
        taus_np[-1] = 1.0

    key, k_cal = jr.split(key)
    lad_cal = _init_ladder(k_cal, 0)
    # Initial per-rung eps scaled inversely with sqrt(1 + 30*tau)
    log_eps_r = jnp.asarray(np.log(0.15 / np.sqrt(1.0 + 30.0 * taus_np)), dtype=jnp.float64)
    # Use gentler initial diagonal scale (~0.5*prior_std) when starting inside one half (tau_min > 0)
    init_sig_scale = 1.0 if exact_prior_rung0 else 0.45
    sigma_mat = jnp.broadcast_to((init_sig_scale * tgt.prior_std)[None, :], (R, tgt.dim))

    for ad_i in range(config.n_adapt_rounds):
        key, k_ad = jr.split(key)
        lad_cal, log_eps_r, sigma_new, mean_sw_j, acc_r_j = run_adapt_round(
            lad_cal, jnp.asarray(taus_np, dtype=jnp.float64), log_eps_r, sigma_mat, k_ad
        )
        jax.block_until_ready(mean_sw_j)
        mean_sw_np = np.asarray(mean_sw_j, dtype=np.float64)
        taus_np = _adapt_ladder_syed(taus_np, mean_sw_np)
        # Update mass matrix on rounds 0..n_adapt_rounds-2, keep frozen on final round so eps_r converges to final M_r
        if ad_i < config.n_adapt_rounds - 1:
            sigma_mat = sigma_new

    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    eps_r_j = jnp.exp(log_eps_r)
    t_adapt = time.perf_counter() - t0

    mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    log_mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    sum_p2_tot = np.zeros(ds.n_train, dtype=np.float64)
    sum_pi_tot = np.zeros(ds.n_test, dtype=np.float64)
    lse_yea_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    lse_nay_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    diag_reps, cold_accs_all, min_swaps, mean_swaps, rt_counts = [], [], [], [], []
    n_chunks = config.n_keep // chunk_size

    for rep in range(K_rep):
        key, k_init, k_eq = jr.split(key, 3)
        lad_r = lad_cal if rep == 0 else _init_ladder(k_init, rep)
        lad_r, _, _ = run_equil(lad_r, taus_j, eps_r_j, sigma_mat, k_eq)
        acc_r = _RepAcc(
            ladder=lad_r,
            visited_cold=jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0)),
            rt_count=jnp.int64(0),
            sum_p=jnp.zeros((tgt.I, tgt.J), dtype=jnp.float64),
            sum_p2=jnp.zeros((tgt.I, tgt.J), dtype=jnp.float64),
            lse_p=jnp.full((tgt.I, tgt.J), -jnp.inf, dtype=jnp.float64),
            sum_pi_test=jnp.zeros((ds.n_test,), dtype=jnp.float64),
            lse_yea_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
            lse_nay_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
            swap_sum=jnp.zeros((R - 1,), dtype=jnp.float64),
            swap_cnt=jnp.zeros((R - 1,), dtype=jnp.float64),
        )
        rep_diags = []
        for ch_i in range(n_chunks):
            key, k_ch = jr.split(key)
            acc_r, ca_j, d_c = run_prod_chunk(acc_r, taus_j, eps_r_j, sigma_mat, k_ch, jnp.int64(ch_i * chunk_size))
            jax.block_until_ready(ca_j)
            cold_accs_all.append(float(ca_j))
            rep_diags.append(np.asarray(d_c, dtype=np.float64))

        mu_reps[rep] = np.asarray(acc_r.sum_p, dtype=np.float64)[ds.train_i, ds.train_j] / float(config.n_keep)
        log_mu_reps[rep] = np.asarray(acc_r.lse_p, dtype=np.float64)[ds.train_i, ds.train_j] - math.log(float(config.n_keep))
        sum_p2_tot += np.asarray(acc_r.sum_p2, dtype=np.float64)[ds.train_i, ds.train_j]
        sum_pi_tot += np.asarray(acc_r.sum_pi_test, dtype=np.float64)
        lse_yea_tot = np.logaddexp(lse_yea_tot, np.asarray(acc_r.lse_yea_test, dtype=np.float64))
        lse_nay_tot = np.logaddexp(lse_nay_tot, np.asarray(acc_r.lse_nay_test, dtype=np.float64))
        diag_reps.append(np.concatenate(rep_diags, axis=0))
        sw_rates = np.asarray(acc_r.swap_sum / jnp.maximum(acc_r.swap_cnt, 1.0), dtype=np.float64)
        min_swaps.append(float(np.min(sw_rates)))
        mean_swaps.append(float(np.mean(sw_rates)))
        rt_counts.append(int(acc_r.rt_count))

    wall = time.perf_counter() - t0
    total_draws = float(K_rep * config.n_keep)
    diag_arr = np.stack(diag_reps, axis=0)  # (K_rep, n_keep, D_diag)
    log_tot = math.log(total_draws)
    extra = {
        "n_temps": R,
        "tau_min": float(config.tau_min),
        "taus": taus_np.tolist(),
        "eps_cold": float(eps_r_j[-1]),
        "eps_hot": float(eps_r_j[1]),
        "sigma_cold_x_med": float(np.median(np.asarray(sigma_mat[-1, : tgt.I]))),
        "cold_accept": float(np.mean(cold_accs_all)),
        "min_swap_rate": float(min(min_swaps)),
        "mean_swap_rate": float(np.mean(mean_swaps)),
        "round_trips_per_rep": rt_counts,
        "total_round_trips": int(sum(rt_counts)),
        "adapt_seconds": float(t_adapt),
        "grad_evals_total": int(
            (R - int(exact_prior_rung0)) * L * (
                config.n_adapt_rounds * config.n_adapt_steps_per_round
                + K_rep * (config.n_warmup_equil + config.n_keep)
            )
        ),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs,
        mu_reps, log_mu_reps,
        sum_p2_tot / total_draws,
        sum_pi_tot / total_draws,
        lse_yea_tot - log_tot,
        lse_nay_tot - log_tot,
        diag_arr,
        ref_nll_ideal1d,
        label=label,
        wall_seconds=wall,
        extra=extra,
    )
    print(
        f"[{label}] R={R} tau0={config.tau_min:.2f} eps_c={extra['eps_cold']:.4f} sig_x={extra['sigma_cold_x_med']:.3f} "
        f"acc={extra['cold_accept']:.3f} swap=[{extra['min_swap_rate']:.2f},{extra['mean_swap_rate']:.2f}] RTs={rt_counts} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} maxRhat={res['max_rhat_inv']:.4f} "
        f"medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Sampler 6: Adaptive Tempered SMC (tau: 0 -> 1, P Particles, K_rep Seeds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemperedSMCConfig:
    n_replicates: int = 4       # independent SMC seeds (for L.4 bias, split gap, NLL SE)
    n_particles: int = 256      # particles per SMC run
    tau_min: float = 0.0        # 0.0 = from exact prior; >0 (e.g. 0.30) = equilibrate at unimodal tau_min then anneal -> 1
    equil_steps_tau_min: int = 40
    ess_target_frac: float = 0.75
    n_hmc_steps: int = 4        # rejuvenation HMC steps per temperature stage
    n_leapfrog: int = 5
    use_de_hop: bool = True     # 1 exact DE-MC mode-hop sweep per stage
    target_accept: float = 0.80
    item_prec: float = 1.0
    lam_scale: float = 1.0
    max_stages: int = 200
    seed: int = 0


def _solve_next_tau(psi_np: np.ndarray, tau_curr: float, ess_target: float) -> Tuple[float, np.ndarray, float]:
    """Bisection for next tau in (tau_curr, 1.0] achieving ESS(log_w) = ess_target."""
    P = float(len(psi_np))

    def _ess_at(tau_try: float) -> Tuple[float, np.ndarray, float]:
        lw = (tau_try - tau_curr) * psi_np
        lse = float(logsumexp(lw))
        w = np.exp(lw - lse)
        ess = 1.0 / float(np.sum(w * w))
        log_z_inc = lse - math.log(P)
        return ess, w, log_z_inc

    ess1, w1, lz1 = _ess_at(1.0)
    if ess1 >= ess_target:
        return 1.0, w1, lz1

    lo, hi = tau_curr, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ess_m, _, _ = _ess_at(mid)
        if ess_m >= ess_target:
            lo = mid
        else:
            hi = mid
    _, w_f, lz_f = _ess_at(lo)
    return lo, w_f, lz_f


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    P = len(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / P)
    positions = u0 + np.arange(P, dtype=np.float64) / P
    return np.searchsorted(cdf, positions).astype(np.int32)


def run_qz_tempered_smc(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    config: TemperedSMCConfig = TemperedSMCConfig(),
    init_draws_pool: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "Tempered SMC",
) -> Dict[str, Any]:
    """Run K_rep independent Adaptive Tempered SMC passes from tau_min (0.0 exact prior, or
    e.g. 0.30 unimodal coherent-axis basin) to Q_z (tau=1)."""
    t0 = time.perf_counter()
    tgt = build_flat_target(ds, log_z_obs, item_prec=config.item_prec, lam_scale=config.lam_scale)
    P = int(config.n_particles)
    K_rep = int(config.n_replicates)
    L = int(config.n_leapfrog)
    ess_target = float(config.ess_target_frac) * float(P)

    def _eval_one(th: jnp.ndarray):
        psi, lpri, g_psi, g_pri, _, _ = eval_split_flat(th, tgt)
        return psi, lpri, g_psi, g_pri

    def _hmc_one(th, psi, lpri, g_psi, g_pri, tau, eps, sigma, key):
        k_u, k_acc = jr.split(key)
        u0 = jr.normal(k_u, shape=(tgt.dim,), dtype=jnp.float64)
        kin0 = 0.5 * jnp.sum(u0 * u0)
        lq0 = tau * psi + lpri
        h0 = -lq0 + kin0
        half_eps = 0.5 * eps
        u_c = u0 + half_eps * (sigma * (tau * g_psi + g_pri))

        def lf_body(carry, idx):
            tc, u_ = carry
            tn = tc + eps * (sigma * u_)
            pn, lpn, gpn, gprn = _eval_one(tn)
            sm = jnp.where(idx == (L - 1), half_eps, eps)
            un = u_ + sm * (sigma * (tau * gpn + gprn))
            return (tn, un), (pn, lpn, gpn, gprn)

        (th_p, u_p), (ph, lph, gph, gprh) = jax.lax.scan(lf_body, (th, u_c), jnp.arange(L))
        psi_p, lpri_p, gpsi_p, gpri_p = ph[-1], lph[-1], gph[-1], gprh[-1]
        lqp = tau * psi_p + lpri_p
        h_p = -lqp + 0.5 * jnp.sum(u_p * u_p)
        log_a = h0 - h_p
        valid = jnp.isfinite(log_a) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(th_p))
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
        return (
            jnp.where(acc, th_p, th),
            jnp.where(acc, psi_p, psi),
            jnp.where(acc, lpri_p, lpri),
            jnp.where(acc, gpsi_p, g_psi),
            jnp.where(acc, gpri_p, g_pri),
            ap,
        )

    @jax.jit
    def eval_batch(thetas):
        return jax.vmap(_eval_one)(thetas)

    # Clean exact DE sweep with dynamic tau
    @jax.jit
    def de_stage_sweep(thetas, psis, lpris, tau_j, rng_key):
        K_p, dim = thetas.shape
        half = K_p // 2
        gamma_std = 2.38 / math.sqrt(2.0 * dim)

        def _half(act_th, act_lq, ref_th, sk):
            n_a, n_r = act_th.shape[0], ref_th.shape[0]
            k1, k2, kg, kj, ka = jr.split(sk, 5)
            r1 = jr.randint(k1, (n_a,), 0, n_r)
            r2r = jr.randint(k2, (n_a,), 0, n_r - 1)
            r2 = jnp.where(r2r >= r1, r2r + 1, r2r)
            gamma = jnp.where(jr.uniform(kg, (n_a,), dtype=jnp.float64) < 0.5, 1.0, gamma_std)[:, None]
            prop = act_th + gamma * (ref_th[r1] - ref_th[r2]) + 1e-3 * jr.normal(kj, act_th.shape, dtype=jnp.float64)

            def _lq_t(t_i):
                psi_i, _, _ = eval_psi_only_flat(t_i, tgt)
                lpri_i = -0.5 * jnp.sum(tgt.prior_prec * t_i * t_i)
                return tau_j * psi_i + lpri_i

            plq = jax.vmap(_lq_t)(prop)
            la = plq - act_lq
            ap = jnp.where(jnp.isfinite(la), jnp.minimum(1.0, jnp.exp(jnp.minimum(la, 0.0))), 0.0)
            acc = jr.uniform(ka, (n_a,), dtype=jnp.float64) < ap
            return jnp.where(acc[:, None], prop, act_th), jnp.where(acc, plq, act_lq), ap

        lq0 = tau_j * psis + lpris
        ka, kb = jr.split(rng_key)
        tha, lqa, apa = _half(thetas[:half], lq0[:half], thetas[half:], ka)
        thb, _, apb = _half(thetas[half:], lq0[half:], tha, kb)
        th_out = jnp.concatenate([tha, thb], axis=0)
        ps_o, lp_o, gp_o, gpr_o = eval_batch(th_out)
        return th_out, ps_o, lp_o, gp_o, gpr_o, jnp.mean(jnp.concatenate([apa, apb]))

    @jax.jit
    def rejuvenate_hmc_only(thetas, psis, lpris, gpsis, gpris, tau_j, eps_init, sigma, rng_key):
        def body(carry, step_idx):
            th, ps, lp, gp, gpr, le = carry
            ks = jr.split(jr.fold_in(rng_key, step_idx), P)
            eps_c = jnp.exp(le)
            th, ps, lp, gp, gpr, aps = jax.vmap(
                _hmc_one, in_axes=(0, 0, 0, 0, 0, None, None, None, 0)
            )(th, ps, lp, gp, gpr, tau_j, eps_c, sigma, ks)
            ma = jnp.mean(aps)
            le_n = jnp.clip(le + 0.25 * (ma - config.target_accept), math.log(1e-4), math.log(2.0))
            return (th, ps, lp, gp, gpr, le_n), ma

        (th_f, ps_f, lp_f, gp_f, gpr_f, le_f), acc_h = jax.lax.scan(
            body, (thetas, psis, lpris, gpsis, gpris, jnp.log(eps_init)), jnp.arange(config.n_hmc_steps)
        )
        return th_f, ps_f, lp_f, gp_f, gpr_f, jnp.exp(le_f), jnp.mean(acc_h)

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)

    @jax.jit
    def score_particles(thetas, weights):
        def _p_one(th):
            _, p_m, lp_m = eval_psi_only_flat(th, tgt)
            return p_m, lp_m

        p_k, lp_k = jax.vmap(_p_one)(thetas)  # (P, I, J)
        lw = jnp.log(jnp.maximum(weights, 1e-300))
        mu_m = jnp.tensordot(weights, p_k, axes=([0], [0]))
        p2_m = jnp.tensordot(weights, p_k * p_k, axes=([0], [0]))
        lmu_m = jax.scipy.special.logsumexp(lw[:, None, None] + lp_k, axis=0)

        x_k, b_k, a_k = unpack_theta_jnp(thetas, tgt.I, tgt.J)
        m_te = x_k[:, te_i] * b_k[:, te_j] - a_k[:, te_j]
        pi_te = jnp.tensordot(weights, jax.scipy.special.ndtr(m_te), axes=([0], [0]))
        lpy_te = jax.scipy.special.logsumexp(lw[:, None] + jax.scipy.special.log_ndtr(m_te), axis=0)
        lpn_te = jax.scipy.special.logsumexp(lw[:, None] + jax.scipy.special.log_ndtr(-m_te), axis=0)
        return mu_m, lmu_m, p2_m, pi_te, lpy_te, lpn_te

    mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    log_mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    p2_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    pi_te_reps = np.empty((K_rep, ds.n_test), dtype=np.float64)
    lpy_te_reps = np.empty((K_rep, ds.n_test), dtype=np.float64)
    lpn_te_reps = np.empty((K_rep, ds.n_test), dtype=np.float64)
    log_z_ests = []
    stage_counts = []
    tau_schedules = []
    mean_hmc_accs = []
    mean_de_accs = []
    total_grad_evals = 0

    for rep in range(K_rep):
        key = jr.key(606_000 + int(config.seed) * 100 + rep)
        rng = np.random.default_rng(606_000 + int(config.seed) * 100 + rep)
        key, k_init = jr.split(key)
        tau_curr = float(config.tau_min)
        eps_curr = jnp.float64(0.10)
        if tau_curr <= 1e-12 or init_draws_pool is None:
            thetas = jr.normal(k_init, shape=(P, tgt.dim), dtype=jnp.float64) * tgt.prior_std[None, :]
            psis, lpris, gpsis, gpris = eval_batch(thetas)
        else:
            xp, bp, ap = init_draws_pool
            n_pool = int(xp.shape[0])
            idx = rng.integers(0, n_pool, size=P)
            thetas = jnp.asarray(pack_theta(xp[idx], bp[idx], ap[idx]), dtype=jnp.float64)
            # Small jitter so duplicates separate cleanly during unimodal tau_min equilibration
            thetas = thetas + 0.05 * jr.normal(k_init, shape=(P, tgt.dim), dtype=jnp.float64)
            psis, lpris, gpsis, gpris = eval_batch(thetas)
            # Equilibrate at unimodal tau_min before annealing to 1.0
            n_eq_blocks = max(1, config.equil_steps_tau_min // config.n_hmc_steps)
            for _ in range(n_eq_blocks):
                emp_v = jnp.var(thetas, axis=0)
                sig0 = jnp.sqrt(jnp.clip(0.85 * emp_v + 0.15 * (0.25 * tgt.prior_var), 1e-4, 16.0))
                key, k_eq = jr.split(key)
                thetas, psis, lpris, gpsis, gpris, eps_curr, _ = rejuvenate_hmc_only(
                    thetas, psis, lpris, gpsis, gpris, jnp.float64(tau_curr), eps_curr, sig0, k_eq
                )
                total_grad_evals += P * config.n_hmc_steps * L
        jax.block_until_ready(psis)

        log_z_acc = 0.0
        taus_rep = [tau_curr]
        hmc_accs_rep, de_accs_rep = [], []

        for st_i in range(config.max_stages):
            psi_np = np.asarray(psis, dtype=np.float64)
            tau_next, weights_np, lz_inc = _solve_next_tau(psi_np, tau_curr, ess_target)
            log_z_acc += lz_inc
            taus_rep.append(tau_next)

            # Resample
            idx_res = _systematic_resample(weights_np, rng)
            idx_j = jnp.asarray(idx_res, dtype=jnp.int32)
            thetas = thetas[idx_j]
            psis = psis[idx_j]
            lpris = lpris[idx_j]
            gpsis = gpsis[idx_j]
            gpris = gpris[idx_j]

            # Empirical diagonal mass matrix from resampled cloud (regularized gently with prior)
            emp_var = jnp.var(thetas, axis=0)
            sigma = jnp.sqrt(jnp.clip(0.90 * emp_var + 0.10 * tgt.prior_var, 1e-4, 16.0))

            key, k_hmc, k_de = jr.split(key, 3)
            tau_j = jnp.float64(tau_next)
            thetas, psis, lpris, gpsis, gpris, eps_curr, ha_j = rejuvenate_hmc_only(
                thetas, psis, lpris, gpsis, gpris, tau_j, eps_curr, sigma, k_hmc
            )
            total_grad_evals += P * config.n_hmc_steps * L
            hmc_accs_rep.append(float(ha_j))
            if config.use_de_hop:
                thetas, psis, lpris, gpsis, gpris, da_j = de_stage_sweep(thetas, psis, lpris, tau_j, k_de)
                de_accs_rep.append(float(da_j))

            tau_curr = tau_next
            if tau_curr >= 1.0 - 1e-12:
                # Extra final rejuvenation at tau=1.0 so final particles are well-equilibrated
                key, k_fin = jr.split(key)
                thetas, psis, lpris, gpsis, gpris, eps_curr, ha_f = rejuvenate_hmc_only(
                    thetas, psis, lpris, gpsis, gpris, jnp.float64(1.0), eps_curr, sigma, k_fin
                )
                total_grad_evals += P * config.n_hmc_steps * L
                hmc_accs_rep.append(float(ha_f))
                break

        w_unif = jnp.full((P,), 1.0 / float(P), dtype=jnp.float64)
        mu_m, lmu_m, p2_m, pi_te, lpy_te, lpn_te = score_particles(thetas, w_unif)
        jax.block_until_ready(mu_m)

        mu_reps[rep] = np.asarray(mu_m, dtype=np.float64)[ds.train_i, ds.train_j]
        log_mu_reps[rep] = np.asarray(lmu_m, dtype=np.float64)[ds.train_i, ds.train_j]
        p2_reps[rep] = np.asarray(p2_m, dtype=np.float64)[ds.train_i, ds.train_j]
        pi_te_reps[rep] = np.asarray(pi_te, dtype=np.float64)
        lpy_te_reps[rep] = np.asarray(lpy_te, dtype=np.float64)
        lpn_te_reps[rep] = np.asarray(lpn_te, dtype=np.float64)
        log_z_ests.append(log_z_acc)
        stage_counts.append(len(taus_rep) - 1)
        tau_schedules.append(taus_rep)
        mean_hmc_accs.append(float(np.mean(hmc_accs_rep)))
        if de_accs_rep:
            mean_de_accs.append(float(np.mean(de_accs_rep)))

    wall = time.perf_counter() - t0
    pi_hat_test = np.mean(pi_te_reps, axis=0)
    log_pi_yea = logsumexp(lpy_te_reps, axis=0) - math.log(float(K_rep))
    log_pi_nay = logsumexp(lpn_te_reps, axis=0) - math.log(float(K_rep))
    # Per-replicate test NLL to report exact between-seed SE on frozen-Qz NLL!
    rep_nlls = []
    for rep in range(K_rep):
        lpt_r = np.where(ds.test_y == 1, lpy_te_reps[rep], lpn_te_reps[rep])
        rep_nlls.append(float(-np.mean(lpt_r)))

    extra = {
        "n_particles": P,
        "ess_target_frac": config.ess_target_frac,
        "stages_per_rep": stage_counts,
        "tau_schedule_rep0": tau_schedules[0],
        "log_Z_mean": float(np.mean(log_z_ests)),
        "log_Z_sd": float(np.std(log_z_ests, ddof=1)),
        "rep_nlls": rep_nlls,
        "rep_nll_sd": float(np.std(rep_nlls, ddof=1)),
        "hmc_accept_mean": float(np.mean(mean_hmc_accs)),
        "de_accept_mean": float(np.mean(mean_de_accs)) if mean_de_accs else None,
        "grad_evals_total": int(total_grad_evals),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs,
        mu_reps, log_mu_reps,
        np.mean(p2_reps, axis=0),
        pi_hat_test, log_pi_yea, log_pi_nay,
        None, ref_nll_ideal1d,
        label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] P={P} K={K_rep} stages={stage_counts} logZ={extra['log_Z_mean']:.1f}±{extra['log_Z_sd']:.1f} "
        f"acc={extra['hmc_accept_mean']:.3f} de={extra['de_accept_mean'] or 0:.3f} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} (repSD={extra['rep_nll_sd']:.5f}) ECE={res['ece']:.5f} "
        f"rmsMuSD={res['rms_between_chain_mu']:.4f} | t={wall:.1f}s",
        flush=True,
    )
    return res
