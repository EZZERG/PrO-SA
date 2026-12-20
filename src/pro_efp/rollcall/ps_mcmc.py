"""Exact Product-Space MCMC (`PS-MCMC-Block`, Particle-in-Gibbs) for Probit Roll-Call Ideal Points.

Targets the coupled N-particle joint posterior on Theta^N (McLatchie et al., 2026):
    Pi_{n,N}(theta^(1:N)) proportional to
        exp( (N * lam / n) * sum_{(i,j) in O} log( (1/N) sum_{p=1}^N Phi(s_ij (beta_j^(p) x_i^(p) - alpha_j^(p))) ) )
        * prod_{p=1}^N Pi(theta^(p)),
with prior x_i ~ N(0, 1) and (beta_j, alpha_j) ~ N(0, bpv^{-1} I_2).

Holding theta^(-p) fixed with cached leave-one-out sum S_other = sum_{q != p} p_{theta^(q)},
the exact single-particle conditional density is:
    log Pi_{n,N}(theta^(p) | theta^(-p))
        = coeff * sum_{(i,j) in O} log(S_other_ij + Phi(s_ij m_ij^(p))) + log Pi(theta^(p)) + const,
where coeff = N * lam / n (coeff = N when lam = n).

To give a 100% kernel-matched, fair comparison against `Block-EFP` (`src/pro_efp/rollcall/efp_block.py`),
`PS-MCMC-Block` embeds the EXACT same 6-move coordinate-block Grid-IMH + gauge kernel
(x | b,a; a | x,b; cutpoint-fixed b | x,kappa with |b| Jacobian; direct b | x,a; exact Gaussian shift;
exact scale IMH) alternating with adapted Welford-metric preconditioned HMC inside the exact
conditional target Pi_{n,N}(theta^(p) | theta^(-p)).
At N = 1 (S_other == 0), Pi_{n,1} reduces identically to exact standard Bayes (`IDEAL-1D`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.rollcall.block_gibbs import (
    BlockGridSpec,
    _sample_categorical_from_logw,
    exact_scale_gig_step,
    exact_shift_gibbs_step,
)
from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.qz_samplers import pack_theta, unpack_theta_jnp
from pro_efp.rollcall.trace_util import build_rollcall_online_trace


LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Numerically Exact Conditional Log-Likelihood Helpers (Zero Underflow for N>=1)
# ---------------------------------------------------------------------------


def _ps_log_term(u: jnp.ndarray, log_S_other: jnp.ndarray) -> jnp.ndarray:
    """Exact log(S_other + Phi(u)) = logaddexp(log(S_other), log_ndtr(u)) in float64/float32."""
    return jnp.logaddexp(log_S_other, jax.scipy.special.log_ndtr(u))


def _eval_p_mat(theta: jnp.ndarray, I: int, J: int, s_mat: jnp.ndarray, train_mask: jnp.ndarray) -> jnp.ndarray:
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    return jnp.where(train_mask, jax.scipy.special.ndtr(s_mat * m), 0.0)


def _eval_ps_cond_val_and_grad(
    theta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    log_S_other: jnp.ndarray,
    coeff: float,
    prior_prec: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact float64 log Pi_{n,N}(theta | theta^(-p)), gradient, and p_mat on O."""
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = s_mat * m
    lp_ij = jax.scipy.special.log_ndtr(u)
    log_denom = jnp.logaddexp(log_S_other, lp_ij)
    ll = coeff * jnp.sum(jnp.where(train_mask, log_denom, 0.0))
    lpri = -0.5 * jnp.sum(prior_prec * theta * theta)
    lq = ll + lpri

    # Exact derivative of log(S_other + Phi(u)) w.r.t. u: exp(-0.5*u^2 - log(sqrt(2pi)) - log_denom)
    log_ratio = -0.5 * u * u - LOG_SQRT_2PI - log_denom
    ratio = jnp.where(train_mask, jnp.exp(jnp.minimum(log_ratio, 50.0)), 0.0)
    w = (coeff * s_mat) * ratio
    g_ll = jnp.concatenate([w @ beta, w.T @ x, -jnp.sum(w, axis=0)], axis=0)
    g = g_ll - prior_prec * theta
    p_mat = jnp.where(train_mask, jax.scipy.special.ndtr(u), 0.0)
    return lq, g, p_mat


# ---------------------------------------------------------------------------
# Exact 6-Move Conditional Block-Gibbs Sweep for Pi_{n,N}(theta^(p) | theta^(-p))
# ---------------------------------------------------------------------------


def ps_block_gibbs_x_step(
    x: jnp.ndarray,            # (I,)
    beta: jnp.ndarray,         # (J,)
    alpha: jnp.ndarray,        # (J,)
    s_mat: jnp.ndarray,        # (I, J)
    train_mask: jnp.ndarray,   # (I, J) bool
    log_S_other: jnp.ndarray,  # (I, J) float64 (-inf when S_other == 0)
    coeff: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for x | (beta, alpha, S_other)."""
    I = x.shape[0]
    G = int(spec.n_grid_x)
    R = float(spec.r_x)
    dx = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * dx
    g_blk = math.gcd(G, max(1, min(G, int(spec.x_grid_chunk))))
    n_blks = G // g_blk
    c_blks32 = centers.reshape((n_blks, g_blk)).astype(jnp.float32)

    s32 = s_mat.astype(jnp.float32)
    m32 = train_mask.astype(jnp.float32)
    b32 = beta.astype(jnp.float32)
    a32 = alpha.astype(jnp.float32)
    lS32 = jnp.where(jnp.isfinite(log_S_other), log_S_other, -jnp.inf).astype(jnp.float32)
    c32 = jnp.float32(coeff)

    def chunk_body(_, c_g):
        # m_jg: (J, g_blk) = beta_j * c_g - alpha_j
        m_jg = b32[:, None] * c_g[None, :] - a32[:, None]
        lp_pos = jax.scipy.special.log_ndtr(m_jg)     # (J, g_blk)
        lp_neg = jax.scipy.special.log_ndtr(-m_jg)    # (J, g_blk)
        lp_ijg = jnp.where(s32[:, :, None] > 0.0, lp_pos[None, :, :], lp_neg[None, :, :])
        term = jnp.logaddexp(lS32[:, :, None], lp_ijg)
        ll_ig = c32 * jnp.sum(jnp.where(m32[:, :, None] > 0.5, term, jnp.float32(0.0)), axis=1)
        return None, ll_ig

    _, ll_blks = jax.lax.scan(chunk_body, None, c_blks32)  # (n_blks, I, g_blk)
    ll_ig = jnp.transpose(ll_blks, (1, 0, 2)).reshape((I, G)).astype(jnp.float64)
    lq_grid = ll_ig - 0.5 * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(I,), minval=-0.5 * dx, maxval=0.5 * dx, dtype=jnp.float64)
    x_prop = centers[m_prop] + u_jit

    def _eval_x_vec(xv: jnp.ndarray) -> jnp.ndarray:
        u_ij = s_mat * (xv[:, None] * beta[None, :] - alpha[None, :])
        term = _ps_log_term(u_ij, log_S_other)
        return coeff * jnp.sum(jnp.where(train_mask, term, 0.0), axis=1) - 0.5 * (xv * xv)

    lq_prop = _eval_x_vec(x_prop)
    lq_cur = _eval_x_vec(x)

    in_dom = (x >= -R) & (x <= R)
    m_cur = jnp.clip(jnp.floor((x + R) / dx).astype(jnp.int32), 0, G - 1)
    idx_i = jnp.arange(I, dtype=jnp.int32)
    log_a = (lq_prop - lq_grid[idx_i, m_prop]) - (lq_cur - lq_grid[idx_i, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(I,), dtype=jnp.float64) < ap
    return jnp.where(acc, x_prop, x), jnp.mean(ap)


def ps_block_gibbs_alpha_step(
    x: jnp.ndarray,
    beta: jnp.ndarray,
    alpha: jnp.ndarray,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    log_S_other: jnp.ndarray,
    coeff: float,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for alpha | (x, beta, S_other)."""
    J = alpha.shape[0]
    G = int(spec.n_grid_a)
    R = float(spec.r_a)
    da = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * da
    g_blk = math.gcd(G, max(1, min(G, int(spec.a_grid_chunk))))
    n_blks = G // g_blk
    c_blks32 = centers.reshape((n_blks, g_blk)).astype(jnp.float32)

    bx_ij = x[:, None] * beta[None, :]
    bx32 = bx_ij.astype(jnp.float32)
    s32 = s_mat.astype(jnp.float32)
    m32 = train_mask.astype(jnp.float32)
    lS32 = jnp.where(jnp.isfinite(log_S_other), log_S_other, -jnp.inf).astype(jnp.float32)
    c32 = jnp.float32(coeff)

    def chunk_body(_, c_g):
        u = s32[:, :, None] * (bx32[:, :, None] - c_g[None, None, :])
        term = jnp.logaddexp(lS32[:, :, None], jax.scipy.special.log_ndtr(u))
        ll_jg = c32 * jnp.sum(jnp.where(m32[:, :, None] > 0.5, term, jnp.float32(0.0)), axis=0)
        return None, ll_jg

    _, ll_blks = jax.lax.scan(chunk_body, None, c_blks32)
    ll_jg = jnp.transpose(ll_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    lq_grid = ll_jg - 0.5 * item_prec * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * da, maxval=0.5 * da, dtype=jnp.float64)
    a_prop = centers[m_prop] + u_jit

    def _eval_a_vec(av: jnp.ndarray) -> jnp.ndarray:
        u_ij = s_mat * (bx_ij - av[None, :])
        term = _ps_log_term(u_ij, log_S_other)
        return coeff * jnp.sum(jnp.where(train_mask, term, 0.0), axis=0) - 0.5 * item_prec * (av * av)

    lq_prop = _eval_a_vec(a_prop)
    lq_cur = _eval_a_vec(alpha)

    in_dom = (alpha >= -R) & (alpha <= R)
    m_cur = jnp.clip(jnp.floor((alpha + R) / da).astype(jnp.int32), 0, G - 1)
    idx_j = jnp.arange(J, dtype=jnp.int32)
    log_a = (lq_prop - lq_grid[idx_j, m_prop]) - (lq_cur - lq_grid[idx_j, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(J,), dtype=jnp.float64) < ap
    return jnp.where(acc, a_prop, alpha), jnp.mean(ap)


def ps_block_gibbs_beta_direct_step(
    x: jnp.ndarray,
    beta: jnp.ndarray,
    alpha: jnp.ndarray,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    log_S_other: jnp.ndarray,
    coeff: float,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for beta | (x, alpha, S_other)."""
    J = beta.shape[0]
    G = int(spec.n_grid_b)
    R = float(spec.r_b)
    db = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * db
    g_blk = math.gcd(G, max(1, min(G, int(spec.b_grid_chunk))))
    n_blks = G // g_blk
    c_blks32 = centers.reshape((n_blks, g_blk)).astype(jnp.float32)

    s32 = s_mat.astype(jnp.float32)
    m32 = train_mask.astype(jnp.float32)
    x32 = x.astype(jnp.float32)
    a32 = alpha.astype(jnp.float32)
    lS32 = jnp.where(jnp.isfinite(log_S_other), log_S_other, -jnp.inf).astype(jnp.float32)
    c32 = jnp.float32(coeff)

    def chunk_body(_, c_g):
        u = s32[:, :, None] * (x32[:, None, None] * c_g[None, None, :] - a32[None, :, None])
        term = jnp.logaddexp(lS32[:, :, None], jax.scipy.special.log_ndtr(u))
        ll_jg = c32 * jnp.sum(jnp.where(m32[:, :, None] > 0.5, term, jnp.float32(0.0)), axis=0)
        return None, ll_jg

    _, ll_blks = jax.lax.scan(chunk_body, None, c_blks32)
    ll_jg = jnp.transpose(ll_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    lq_grid = ll_jg - 0.5 * item_prec * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * db, maxval=0.5 * db, dtype=jnp.float64)
    b_prop = centers[m_prop] + u_jit

    def _eval_b_vec(bv: jnp.ndarray) -> jnp.ndarray:
        u_ij = s_mat * (x[:, None] * bv[None, :] - alpha[None, :])
        term = _ps_log_term(u_ij, log_S_other)
        return coeff * jnp.sum(jnp.where(train_mask, term, 0.0), axis=0) - 0.5 * item_prec * (bv * bv)

    lq_prop = _eval_b_vec(b_prop)
    lq_cur = _eval_b_vec(beta)

    in_dom = (beta >= -R) & (beta <= R)
    m_cur = jnp.clip(jnp.floor((beta + R) / db).astype(jnp.int32), 0, G - 1)
    idx_j = jnp.arange(J, dtype=jnp.int32)
    log_a = (lq_prop - lq_grid[idx_j, m_prop]) - (lq_cur - lq_grid[idx_j, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(J,), dtype=jnp.float64) < ap
    return jnp.where(acc, b_prop, beta), jnp.mean(ap)


def ps_block_gibbs_beta_kappa_step(
    x: jnp.ndarray,
    beta: jnp.ndarray,
    alpha: jnp.ndarray,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    log_S_other: jnp.ndarray,
    coeff: float,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact cutpoint-fixed slope update (beta, alpha=beta*kappa) with exact |beta| Jacobian."""
    J = beta.shape[0]
    G = int(spec.n_grid_b)
    assert G % 2 == 0
    R = float(spec.r_b)
    db = (2.0 * R) / float(G)
    k_excl = max(1, int(math.ceil(float(spec.beta_min_kappa) / db)))
    bmin = float(k_excl) * db
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * db
    g_blk = math.gcd(G, max(1, min(G, int(spec.b_grid_chunk))))
    n_blks = G // g_blk
    c_blks32 = centers.reshape((n_blks, g_blk)).astype(jnp.float32)

    active_cur = (jnp.abs(beta) > bmin) & (jnp.abs(beta) <= R)
    safe_beta = jnp.where(active_cur, beta, 1.0)
    kappa = jnp.where(active_cur, alpha / safe_beta, 0.0)
    x_minus_k = x[:, None] - kappa[None, :]
    one_plus_k2 = 1.0 + kappa * kappa

    s32 = s_mat.astype(jnp.float32)
    m32 = train_mask.astype(jnp.float32)
    xmk32 = x_minus_k.astype(jnp.float32)
    lS32 = jnp.where(jnp.isfinite(log_S_other), log_S_other, -jnp.inf).astype(jnp.float32)
    c32 = jnp.float32(coeff)

    def chunk_body(_, c_g):
        u = s32[:, :, None] * (xmk32[:, :, None] * c_g[None, None, :])
        term = jnp.logaddexp(lS32[:, :, None], jax.scipy.special.log_ndtr(u))
        ll_jg = c32 * jnp.sum(jnp.where(m32[:, :, None] > 0.5, term, jnp.float32(0.0)), axis=0)
        return None, ll_jg

    _, ll_blks = jax.lax.scan(chunk_body, None, c_blks32)
    ll_jg = jnp.transpose(ll_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    bin_in_dom = (jnp.abs(centers) > bmin)
    log_jac_c = jnp.where(bin_in_dom, jnp.log(jnp.maximum(jnp.abs(centers), 1e-12)), -1e30)
    lq_grid = ll_jg - 0.5 * item_prec * one_plus_k2[:, None] * (centers[None, :] ** 2) + log_jac_c[None, :]
    lq_grid = jnp.where(bin_in_dom[None, :], lq_grid, -jnp.inf)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * db, maxval=0.5 * db, dtype=jnp.float64)
    b_prop = centers[m_prop] + u_jit
    prop_in_dom = (jnp.abs(b_prop) > bmin) & (jnp.abs(b_prop) <= R)

    def _eval_bk_vec(bv: jnp.ndarray) -> jnp.ndarray:
        u_ij = s_mat * (x_minus_k * bv[None, :])
        term = _ps_log_term(u_ij, log_S_other)
        return (
            coeff * jnp.sum(jnp.where(train_mask, term, 0.0), axis=0)
            - 0.5 * item_prec * one_plus_k2 * (bv * bv)
            + jnp.log(jnp.maximum(jnp.abs(bv), 1e-300))
        )

    lq_prop = _eval_bk_vec(b_prop)
    lq_cur = _eval_bk_vec(safe_beta)

    m_cur = jnp.clip(jnp.floor((safe_beta + R) / db).astype(jnp.int32), 0, G - 1)
    idx_j = jnp.arange(J, dtype=jnp.int32)
    cur_bin_ok = bin_in_dom[m_cur]
    log_a = (lq_prop - lq_grid[idx_j, m_prop]) - (lq_cur - lq_grid[idx_j, m_cur])
    valid = active_cur & prop_in_dom & cur_bin_ok & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(J,), dtype=jnp.float64) < ap
    beta_n = jnp.where(acc, b_prop, beta)
    alpha_n = jnp.where(acc, b_prop * kappa, alpha)
    mean_ap = jnp.sum(jnp.where(active_cur, ap, 0.0)) / jnp.maximum(jnp.sum(active_cur), 1.0)
    return beta_n, alpha_n, mean_ap


def ps_exact_block_sweep(
    theta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    S_other: jnp.ndarray,
    coeff: float,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One exact 6-move conditional Block-Gibbs sweep for Pi_{n,N}(theta^(p) | theta^(-p))."""
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    log_S_other = jnp.where(S_other > 0.0, jnp.log(jnp.maximum(S_other, 1e-300)), -jnp.inf)
    kx, ka, kbk, kbd, ksh, ksc = jr.split(key, 6)

    x, ap_x = ps_block_gibbs_x_step(x, beta, alpha, s_mat, train_mask, log_S_other, coeff, spec, kx)
    alpha, ap_a = ps_block_gibbs_alpha_step(x, beta, alpha, s_mat, train_mask, log_S_other, coeff, item_prec, spec, ka)
    beta, alpha, ap_bk = ps_block_gibbs_beta_kappa_step(
        x, beta, alpha, s_mat, train_mask, log_S_other, coeff, item_prec, spec, kbk
    )
    if spec.include_beta_direct:
        beta, ap_bd = ps_block_gibbs_beta_direct_step(
            x, beta, alpha, s_mat, train_mask, log_S_other, coeff, item_prec, spec, kbd
        )
    else:
        ap_bd = jnp.float64(1.0)
    x, alpha = exact_shift_gibbs_step(x, beta, alpha, item_prec, ksh)
    x, beta, ap_sc = exact_scale_gig_step(x, beta, item_prec, ksc)

    th_next = jnp.concatenate([x, beta, alpha], axis=0)
    p_next = _eval_p_mat(th_next, I, J, s_mat, train_mask)
    accs = jnp.array([ap_x, ap_a, ap_bk, ap_bd, ap_sc], dtype=jnp.float64)
    return th_next, p_next, accs


def ps_cond_hmc_step(
    theta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    S_other: jnp.ndarray,
    coeff: float,
    prior_prec: jnp.ndarray,
    sigma: jnp.ndarray,
    eps: jnp.ndarray,
    key: jax.Array,
    n_leapfrog: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact preconditioned HMC step for Pi_{n,N}(theta^(p) | theta^(-p))."""
    dim = theta.shape[0]
    log_S_other = jnp.where(S_other > 0.0, jnp.log(jnp.maximum(S_other, 1e-300)), -jnp.inf)
    k_u, k_acc = jr.split(key)

    lq0, g0, p0 = _eval_ps_cond_val_and_grad(theta, I, J, s_mat, train_mask, log_S_other, coeff, prior_prec)
    u0 = jr.normal(k_u, shape=(dim,), dtype=jnp.float64)
    h0 = -lq0 + 0.5 * jnp.sum(u0 * u0)
    half_eps = 0.5 * eps
    u_c = u0 + half_eps * (sigma * g0)

    def lf_body(carry, idx):
        tc, uc = carry
        tn = tc + eps * (sigma * uc)
        lqn, gn, pn = _eval_ps_cond_val_and_grad(tn, I, J, s_mat, train_mask, log_S_other, coeff, prior_prec)
        sm = jnp.where(idx == (n_leapfrog - 1), half_eps, eps)
        un = uc + sm * (sigma * gn)
        return (tn, un), (lqn, pn)

    (tp, up), (lqs, ps) = jax.lax.scan(lf_body, (theta, u_c), jnp.arange(n_leapfrog))
    lqp, pp = lqs[-1], ps[-1]
    hp = -lqp + 0.5 * jnp.sum(up * up)
    log_a = h0 - hp
    valid = jnp.isfinite(log_a) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(tp))
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
    return jnp.where(acc, tp, theta), jnp.where(acc, pp, p0), ap


# ---------------------------------------------------------------------------
# Full PS-MCMC-Block Runner (Kernel-Matched to Block-EFP on Roll-Call Data)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSMCMCBlockConfig:
    n_particles: int = 8
    n_sweeps: int = 20_000
    lam_scale: float = 1.0          # lam / n (= 1.0 for full multimodal PrO)
    block_every: int = 2            # 2 => alternate Block-Gibbs & HMC (matches Block-EFP!)
    hmc_leapfrog: int = 8           # matches Block-EFP on Senate!
    target_accept: float = 0.80
    adapt_frac: float = 0.25        # Welford metric + RM step size over first 25%, frozen thereafter
    tail_frac: float = 1.0 / 3.0    # last-third averaging (matches Block-EFP!)
    short_window: int = 500         # short-window ensemble steps (last 500 sweeps)
    item_prec: float = 1.0
    n_grid: int = 512
    grid_chunk: int = 64
    chunk_size: int = 100
    log_every: int = 2_000
    seed: int = 0


class _PSCarry(NamedTuple):
    bank: jnp.ndarray              # (N, dim)
    p_bank: jnp.ndarray            # (N, I, J)
    S_all: jnp.ndarray             # (I, J)
    z_tail_sum: jnp.ndarray        # (I, J)
    pi_test_tail_sum: jnp.ndarray  # (n_test,)
    lse_yea_tail: jnp.ndarray      # (n_test,)
    lse_nay_tail: jnp.ndarray      # (n_test,)
    pi_test_short_sum: jnp.ndarray # (n_test,)
    lse_yea_short: jnp.ndarray     # (n_test,)
    lse_nay_short: jnp.ndarray     # (n_test,)
    tail_count: jnp.ndarray        # int64
    short_count: jnp.ndarray       # int64
    sigma: jnp.ndarray             # (dim,)
    log_step: jnp.ndarray          # scalar
    log_step_avg_sum: jnp.ndarray
    log_step_avg_cnt: jnp.ndarray
    w_cnt: jnp.ndarray
    w_mean: jnp.ndarray            # (dim,)
    w_m2: jnp.ndarray              # (dim,)
    step_t: jnp.ndarray            # int64


def run_ps_mcmc_block(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv_init: Dict[str, np.ndarray],
    config: PSMCMCBlockConfig = PSMCMCBlockConfig(),
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Run exact Particle-in-Gibbs `PS-MCMC-Block` targeting Pi_{n,N} on 106th Congress roll-call data."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    N = int(config.n_particles)
    T = int(config.n_sweeps)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    L = int(config.hmc_leapfrog)
    block_every = int(config.block_every)
    assert block_every >= 1

    coeff = float(N) * float(config.lam_scale)
    adapt_end = max(200, int(round(float(config.adapt_frac) * T)))
    m_upd_1 = int(0.40 * adapt_end)
    m_upd_2 = int(0.70 * adapt_end)
    avg_start = int(0.75 * adapt_end)
    tail_start = int(round((1.0 - float(config.tail_frac)) * T))
    short_start = max(0, T - int(config.short_window))
    log_N = math.log(float(N))

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    prior_prec_np = np.empty(dim, dtype=np.float64)
    prior_prec_np[:I] = 1.0
    prior_prec_np[I:] = float(config.item_prec)
    prior_var_np = 1.0 / prior_prec_np
    prior_prec = jnp.asarray(prior_prec_np, dtype=jnp.float64)
    prior_var = jnp.asarray(prior_var_np, dtype=jnp.float64)

    m_inv_flat = np.concatenate([
        np.maximum(np.asarray(m_inv_init["x"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["beta"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["alpha"], dtype=np.float64), 1e-6),
    ])
    sigma0 = jnp.asarray(np.sqrt(m_inv_flat), dtype=jnp.float64)

    x0, b0, a0 = init_draws
    init_bank = jnp.asarray(pack_theta(x0[:N], b0[:N], a0[:N]), dtype=jnp.float64)
    assert init_bank.shape == (N, dim)

    @jax.jit
    def init_p_bank(bk):
        _, pb = jax.lax.scan(lambda _, th: (None, _eval_p_mat(th, I, J, s_mat, train_mask)), None, bk)
        return pb, jnp.sum(pb, axis=0)

    p_bank0, S_all0 = init_p_bank(init_bank)

    bg_spec = BlockGridSpec(
        n_grid_x=config.n_grid, x_grid_chunk=config.grid_chunk,
        n_grid_b=config.n_grid, b_grid_chunk=config.grid_chunk,
        n_grid_a=config.n_grid, a_grid_chunk=config.grid_chunk,
    )
    item_prec_f = float(config.item_prec)
    log_step_lo = math.log(1e-4)
    log_step_hi = math.log(2.0)
    target_acc = float(config.target_accept)

    @jax.jit
    def run_chunk(carry0: _PSCarry, rng_key: jax.Array):
        def body(carry_in, local_idx: jnp.ndarray):
            if record_online_trace:
                st, lpt_acc, pi_acc = carry_in
            else:
                st = carry_in
            t = st.step_t
            t_f = t.astype(jnp.float64)
            eps_val = jnp.exp(st.log_step)
            do_block = (t % block_every) == 0
            k_sw = jr.fold_in(rng_key, local_idx)

            def particle_body(p_carry, p_idx):
                bk_c, pb_c, S_c = p_carry
                th_p = bk_c[p_idx]
                p_old = pb_c[p_idx]
                S_other = jnp.zeros_like(S_c) if N == 1 else jnp.maximum(S_c - p_old, 0.0)
                k_p = jr.fold_in(k_sw, p_idx)

                if block_every == 1:
                    k_b, k_h = jr.split(k_p)
                    th_b, p_b, acc_b = ps_exact_block_sweep(
                        th_p, I, J, s_mat, train_mask, S_other, coeff, item_prec_f, bg_spec, k_b
                    )
                    if L > 0:
                        th_n, p_n, ap_p = ps_cond_hmc_step(
                            th_b, I, J, s_mat, train_mask, S_other, coeff, prior_prec, st.sigma, eps_val, k_h, n_leapfrog=L
                        )
                    else:
                        th_n, p_n, ap_p = th_b, p_b, acc_b[0]
                elif L == 0:
                    th_n, p_n, acc_b = ps_exact_block_sweep(
                        th_p, I, J, s_mat, train_mask, S_other, coeff, item_prec_f, bg_spec, k_p
                    )
                    ap_p = acc_b[0]
                else:
                    th_n, p_n, ap_p = jax.lax.cond(
                        do_block,
                        lambda _: (
                            lambda out: (out[0], out[1], out[2][0])
                        )(ps_exact_block_sweep(
                            th_p, I, J, s_mat, train_mask, S_other, coeff, item_prec_f, bg_spec, k_p
                        )),
                        lambda _: ps_cond_hmc_step(
                            th_p, I, J, s_mat, train_mask, S_other, coeff, prior_prec, st.sigma, eps_val, k_p, n_leapfrog=L
                        ),
                        operand=None,
                    )

                bk_u = bk_c.at[p_idx].set(th_n)
                pb_u = pb_c.at[p_idx].set(p_n)
                S_u = S_other + p_n
                return (bk_u, pb_u, S_u), ap_p

            (bank_n, p_bank_n, _), aps_p = jax.lax.scan(
                particle_body, (st.bank, st.p_bank, st.S_all), jnp.arange(N)
            )
            # Exact sum recomputation at the end of every sweep to prevent float drift
            S_n = jnp.sum(p_bank_n, axis=0)
            mu_n = jnp.where(train_mask, S_n / float(N), 1.0)
            mean_acc = jnp.mean(aps_p)

            # Online Welford metric adaptation during t < adapt_end, frozen strictly thereafter
            in_adapt = t < adapt_end
            reset_w = (t == 0) | (t == m_upd_1)
            w_cnt_c = jnp.where(reset_w, jnp.float64(0.0), st.w_cnt)
            w_mean_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_mean)
            w_m2_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_m2)

            b_mean = jnp.mean(bank_n, axis=0)
            b_m2 = jnp.sum((bank_n - b_mean[None, :]) ** 2, axis=0)
            n_f = float(N)
            new_cnt = w_cnt_c + n_f
            delta_m = b_mean - w_mean_c
            new_mean = w_mean_c + delta_m * (n_f / new_cnt)
            new_m2 = w_m2_c + b_m2 + (delta_m * delta_m) * (w_cnt_c * n_f / new_cnt)

            w_cnt_n = jnp.where(in_adapt, new_cnt, st.w_cnt)
            w_mean_n = jnp.where(in_adapt, new_mean, st.w_mean)
            w_m2_n = jnp.where(in_adapt, new_m2, st.w_m2)

            do_sig_upd = (t == m_upd_1) | (t == m_upd_2)
            emp_var_w = w_m2_n / jnp.maximum(w_cnt_n - 1.0, 1.0)
            sigma_cand = jnp.sqrt(jnp.clip(0.90 * emp_var_w + 0.10 * prior_var, 1e-4, 9.0))
            sigma_n = jnp.where(do_sig_upd, sigma_cand, st.sigma)
            sig_ratio = jnp.median(st.sigma) / jnp.maximum(jnp.median(sigma_cand), 1e-6)
            log_step_base = jnp.where(
                do_sig_upd,
                jnp.clip(st.log_step + jnp.log(sig_ratio), log_step_lo, log_step_hi),
                st.log_step,
            )

            is_hmc_step = (L > 0) & ((block_every == 1) | (~do_block))
            eta_t = 0.08 / jnp.power(1.0 + t_f / 200.0, 0.55)
            do_rm = in_adapt & is_hmc_step
            log_step_rm = jnp.where(
                do_rm,
                jnp.clip(log_step_base + eta_t * (mean_acc - target_acc), log_step_lo, log_step_hi),
                log_step_base,
            )

            in_avg = (t >= avg_start) & in_adapt & is_hmc_step
            avg_sum_n = st.log_step_avg_sum + jnp.where(in_avg, log_step_rm, 0.0)
            avg_cnt_n = st.log_step_avg_cnt + jnp.where(in_avg, jnp.int64(1), jnp.int64(0))
            is_freeze = t == (adapt_end - 1)
            log_step_frz = jnp.where(
                avg_cnt_n > 0, avg_sum_n / jnp.maximum(avg_cnt_n.astype(jnp.float64), 1.0), log_step_rm
            )
            log_step_n = jnp.where(is_freeze, log_step_frz, jnp.where(in_adapt, log_step_rm, st.log_step))

            # Last-third and short-window accumulation for exported z_bar and exact log-space test predictions
            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            in_short = t_next > short_start
            xb, bb, ab = unpack_theta_jnp(bank_n, I, J)
            m_te = xb[:, te_i] * bb[:, te_j] - ab[:, te_j]
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _PSCarry(
                bank=bank_n,
                p_bank=p_bank_n,
                S_all=S_n,
                z_tail_sum=st.z_tail_sum + jnp.where(in_tail, mu_n, 0.0),
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                pi_test_short_sum=st.pi_test_short_sum + jnp.where(in_short, pi_te, 0.0),
                lse_yea_short=jnp.where(in_short, jnp.logaddexp(st.lse_yea_short, lse_y), st.lse_yea_short),
                lse_nay_short=jnp.where(in_short, jnp.logaddexp(st.lse_nay_short, lse_n), st.lse_nay_short),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                short_count=st.short_count + jnp.where(in_short, jnp.int64(1), jnp.int64(0)),
                sigma=sigma_n,
                log_step=log_step_n,
                log_step_avg_sum=avg_sum_n,
                log_step_avg_cnt=avg_cnt_n,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                step_t=t_next,
            )
            if record_online_trace:
                lpt_acc_n = jnp.logaddexp(lpt_acc, jnp.where(te_y_mask, lse_y, lse_n))
                pi_acc_n = pi_acc + pi_te
                return (st_n, lpt_acc_n, pi_acc_n), (mean_acc, is_hmc_step.astype(jnp.float64))
            return st_n, (mean_acc, is_hmc_step.astype(jnp.float64))

        if record_online_trace:
            lpt_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            pi_init_acc = jnp.zeros((ds.n_test,), dtype=jnp.float64)
            (st_f, lpt_acc_f, pi_acc_f), (acc_h, is_hmc_h) = jax.lax.scan(
                body, (carry0, lpt_init_acc, pi_init_acc), jnp.arange(chunk_size)
            )
            hmc_acc = jnp.sum(acc_h * is_hmc_h) / jnp.maximum(jnp.sum(is_hmc_h), 1.0)
            blk_mask = 1.0 - is_hmc_h
            blk_acc = jnp.sum(acc_h * blk_mask) / jnp.maximum(jnp.sum(blk_mask), 1.0)
            lpt_ch = lpt_acc_f - math.log(float(chunk_size))
            pi_ch = pi_acc_f / float(chunk_size)
            return st_f, hmc_acc, blk_acc, lpt_ch, pi_ch
        st_f, (acc_h, is_hmc_h) = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        hmc_acc = jnp.sum(acc_h * is_hmc_h) / jnp.maximum(jnp.sum(is_hmc_h), 1.0)
        blk_mask = 1.0 - is_hmc_h
        blk_acc = jnp.sum(acc_h * blk_mask) / jnp.maximum(jnp.sum(blk_mask), 1.0)
        return st_f, hmc_acc, blk_acc

    state = _PSCarry(
        bank=init_bank,
        p_bank=p_bank0,
        S_all=S_all0,
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        pi_test_short_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        short_count=jnp.int64(0),
        sigma=sigma0,
        log_step=jnp.float64(math.log(0.15)),
        log_step_avg_sum=jnp.float64(0.0),
        log_step_avg_cnt=jnp.int64(0),
        w_cnt=jnp.float64(0.0),
        w_mean=jnp.zeros((dim,), dtype=jnp.float64),
        w_m2=jnp.zeros((dim,), dtype=jnp.float64),
        step_t=jnp.int64(0),
    )

    key = jr.key(770_000 + int(config.seed) * 31 + N * 13)
    n_chunks = T // chunk_size
    hmc_win, blk_win, history = [], [], []
    lpt_blocks, pi_blocks, wall_blocks = [], [], []
    gpu_wall_cum = 0.0
    lpt_init_np = None
    pi_init_np = None

    if record_online_trace:
        xi0, bi0, ai0 = unpack_theta_jnp(init_bank, I, J)
        m_te0 = xi0[:, te_i] * bi0[:, te_j] - ai0[:, te_j]
        pi_init_np = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te0), axis=0), dtype=np.float64)
        lpy0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te0), axis=0) - log_N
        lpn0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te0), axis=0) - log_N
        lpt_init_np = np.asarray(jnp.where(te_y_mask, lpy0, lpn0), dtype=np.float64)
        compiled_chunk = run_chunk.lower(state, key).compile()
    else:
        compiled_chunk = run_chunk

    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if record_online_trace:
            state, hmc_a_j, blk_a_j, lpt_ch_j, pi_ch_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(lpt_ch_j)
            gpu_wall_cum += time.perf_counter() - t_c0
            lpt_blocks.append(np.asarray(lpt_ch_j, dtype=np.float64))
            pi_blocks.append(np.asarray(pi_ch_j, dtype=np.float64))
            wall_blocks.append(float(gpu_wall_cum))
        else:
            state, hmc_a_j, blk_a_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(hmc_a_j)
        hmc_win.append(float(hmc_a_j))
        blk_win.append(float(blk_a_j))
        cur_step = int(state.step_t)
        if cur_step % config.log_every == 0 or cur_step == T:
            el = time.perf_counter() - t0
            mu_np = np.asarray(state.S_all, dtype=np.float64)[ds.train_i, ds.train_j] / float(N)
            rec = {
                "step": cur_step,
                "eps": float(jnp.exp(state.log_step)),
                "hmc_acc": float(np.mean(hmc_win)),
                "blk_x_acc": float(np.mean(blk_win)),
                "sig_x_med": float(np.median(np.asarray(state.sigma[:I]))),
                "mu_min": float(np.min(mu_np)),
                "wall_s": float(el),
            }
            history.append(rec)
            print(
                f"[PS-MCMC-Block N={N:2d} T={T//1000}k blk={block_every} L={L}] sweep={cur_step:6d}/{T} | "
                f"eps={rec['eps']:.4f} hmc_acc={rec['hmc_acc']:.3f} blk_acc={rec['blk_x_acc']:.3f} "
                f"sig_x={rec['sig_x_med']:.3f} mu_min={rec['mu_min']:.2e} | t={el:.1f}s",
                flush=True,
            )
            hmc_win.clear()
            blk_win.clear()

    tail_cnt = int(state.tail_count)
    log_tail = math.log(float(tail_cnt))
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    log_z_bar_obs = np.log(np.maximum(z_bar_obs, 1e-300))
    z_final_obs = (np.asarray(state.S_all, dtype=np.float64) / float(N))[ds.train_i, ds.train_j]
    log_z_final_obs = np.log(np.maximum(z_final_obs, 1e-300))

    bank_pi_test = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy_test = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn_test = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt_test = np.where(ds.test_y == 1, bank_lpy_test, bank_lpn_test)

    short_cnt = int(state.short_count)
    log_short = math.log(float(max(short_cnt, 1)))
    short_pi_test = np.asarray(state.pi_test_short_sum, dtype=np.float64) / float(max(short_cnt, 1))
    short_lpy_test = np.asarray(state.lse_yea_short, dtype=np.float64) - log_short
    short_lpn_test = np.asarray(state.lse_nay_short, dtype=np.float64) - log_short
    short_lpt_test = np.where(ds.test_y == 1, short_lpy_test, short_lpn_test)

    # Final single-snapshot predictions
    final_bank = np.asarray(state.bank, dtype=np.float64)
    xf, bf, af = final_bank[:, :I], final_bank[:, I : I + J], final_bank[:, I + J :]
    m_te_f = xf[:, ds.test_i] * bf[:, ds.test_j] - af[:, ds.test_j]
    snap_pi_test = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te_f), axis=0), dtype=np.float64)
    snap_lpy_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te_f), axis=0) - log_N, dtype=np.float64)
    snap_lpn_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te_f), axis=0) - log_N, dtype=np.float64)
    snap_lpt_test = np.where(ds.test_y == 1, snap_lpy_test, snap_lpn_test)

    wall = time.perf_counter() - t0
    return {
        "N": N,
        "T": T,
        "block_every": block_every,
        "L": L,
        "lam_scale": float(config.lam_scale),
        "step_size_frozen": float(jnp.exp(state.log_step)),
        "sigma_x_med_frozen": float(np.median(np.asarray(state.sigma[:I]))),
        "z_bar_min": float(np.min(z_bar_obs)),
        "n_z_bar_below_1e3": int(np.sum(z_bar_obs < 1e-3)),
        "wall_seconds": float(wall),
        "history": history,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": log_z_bar_obs,
        "z_final_obs": z_final_obs,
        "log_z_final_obs": log_z_final_obs,
        "bank_pi_hat_test": bank_pi_test,
        "bank_log_pi_yea_test": bank_lpy_test,
        "bank_log_pi_nay_test": bank_lpn_test,
        "bank_log_p_true_test": bank_lpt_test,
        "short_pi_hat_test": short_pi_test,
        "short_log_pi_yea_test": short_lpy_test,
        "short_log_pi_nay_test": short_lpn_test,
        "short_log_p_true_test": short_lpt_test,
        "snap_pi_hat_test": snap_pi_test,
        "snap_log_pi_yea_test": snap_lpy_test,
        "snap_log_pi_nay_test": snap_lpn_test,
        "snap_log_p_true_test": snap_lpt_test,
        "final_bank": final_bank,
        "gpu_wall_seconds": float(gpu_wall_cum) if record_online_trace else float(wall),
        "online_trace": (
            build_rollcall_online_trace(
                lpt_blocks, wall_blocks, chunk_size=chunk_size,
                window_mode="last_third", log_p_true_init=lpt_init_np,
                pi_blocks=pi_blocks, pi_init=pi_init_np, y_test=ds.test_y,
            )
            if record_online_trace else None
        ),
    }


# ---------------------------------------------------------------------------
# Vanilla PS-MCMC-Joint: Joint N-Particle HMC on Theta^N (McLatchie et al. 2026)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSMCMCJointConfig:
    n_particles: int = 8
    n_iters: int = 20_000
    lam_scale: float = 1.0          # lam / n (= 1.0 for full multimodal PrO)
    hmc_leapfrog: int = 8           # pure joint HMC (no Block-Gibbs advantages!)
    target_accept: float = 0.75     # standard HMC target (matches MovieLens PS-MCMC-Joint)
    adapt_frac: float = 0.25        # Welford metric + RM step size over first 25%, frozen thereafter
    tail_frac: float = 1.0 / 3.0    # last-third averaging (matches Block-EFP!)
    short_window: int = 500         # short-window ensemble steps (last 500 iters)
    item_prec: float = 1.0
    particle_block: int = 8         # vmap block size over N particles
    chunk_size: int = 100
    log_every: int = 2_000
    seed: int = 0


class _PSJointCarry(NamedTuple):
    bank: jnp.ndarray              # (N, dim)
    lq: jnp.ndarray                # scalar
    mu_hat: jnp.ndarray            # (I, J)
    grad: jnp.ndarray              # (N, dim)
    z_tail_sum: jnp.ndarray        # (I, J)
    pi_test_tail_sum: jnp.ndarray  # (n_test,)
    lse_yea_tail: jnp.ndarray      # (n_test,)
    lse_nay_tail: jnp.ndarray      # (n_test,)
    pi_test_short_sum: jnp.ndarray # (n_test,)
    lse_yea_short: jnp.ndarray     # (n_test,)
    lse_nay_short: jnp.ndarray     # (n_test,)
    tail_count: jnp.ndarray        # int64
    short_count: jnp.ndarray       # int64
    sigma: jnp.ndarray             # (dim,)
    log_step: jnp.ndarray          # scalar
    log_step_avg_sum: jnp.ndarray
    log_step_avg_cnt: jnp.ndarray
    w_cnt: jnp.ndarray
    w_mean: jnp.ndarray            # (dim,)
    w_m2: jnp.ndarray              # (dim,)
    step_t: jnp.ndarray            # int64


def run_ps_mcmc_joint(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv_init: Dict[str, np.ndarray],
    config: PSMCMCJointConfig = PSMCMCJointConfig(),
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Run vanilla Joint N-Particle HMC (`PS-MCMC-Joint`, McLatchie et al. 2026) targeting Pi_{n,N}
    on 106th Congress roll-call data — pure joint HMC on Theta^N with NO Block-Gibbs moves.
    """
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    L = int(config.hmc_leapfrog)
    assert L >= 1

    lam_scale = float(config.lam_scale)
    coeff = float(N) * lam_scale
    log_N = math.log(float(N))
    p_blk = math.gcd(N, max(1, min(N, int(config.particle_block))))
    n_p_blks = N // p_blk

    adapt_end = max(200, int(round(float(config.adapt_frac) * T)))
    m_upd_1 = int(0.40 * adapt_end)
    m_upd_2 = int(0.70 * adapt_end)
    avg_start = int(0.75 * adapt_end)
    tail_start = int(round((1.0 - float(config.tail_frac)) * T))
    short_start = max(0, T - int(config.short_window))

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    prior_prec_np = np.empty(dim, dtype=np.float64)
    prior_prec_np[:I] = 1.0
    prior_prec_np[I:] = float(config.item_prec)
    prior_var_np = 1.0 / prior_prec_np
    prior_prec = jnp.asarray(prior_prec_np, dtype=jnp.float64)
    prior_var = jnp.asarray(prior_var_np, dtype=jnp.float64)

    m_inv_flat = np.concatenate([
        np.maximum(np.asarray(m_inv_init["x"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["beta"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["alpha"], dtype=np.float64), 1e-6),
    ])
    sigma0 = jnp.asarray(np.sqrt(m_inv_flat), dtype=jnp.float64)

    x0, b0, a0 = init_draws
    init_bank = jnp.asarray(pack_theta(x0[:N], b0[:N], a0[:N]), dtype=jnp.float64)
    assert init_bank.shape == (N, dim)

    def _joint_val_and_grad(bank: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        bank_blks = bank.reshape((n_p_blks, p_blk, dim))

        # Pass 1: exact log_mu = logsumexp(log_ndtr(u_p)) - log(N), mu_hat, and sum log_prior
        def p1_body(acc, b_th):
            p_acc, lse_acc, lpri_acc = acc

            def one_p(th):
                x, b, a = unpack_theta_jnp(th, I, J)
                u = s_mat * (x[:, None] * b[None, :] - a[None, :])
                p_ij = jnp.where(train_mask, jax.scipy.special.ndtr(u), 0.0)
                lp_ij = jnp.where(train_mask, jax.scipy.special.log_ndtr(u), 0.0)
                lpri = -0.5 * jnp.sum(prior_prec * th * th)
                return p_ij, lp_ij, lpri

            ps, lps, lpris = jax.vmap(one_p)(b_th)
            p_acc_n = p_acc + jnp.sum(ps, axis=0)
            lse_acc_n = jnp.logaddexp(lse_acc, jax.scipy.special.logsumexp(lps, axis=0))
            return (p_acc_n, lse_acc_n, lpri_acc + jnp.sum(lpris)), None

        (p_sum, lse_p, lpri_sum), _ = jax.lax.scan(
            p1_body,
            (
                jnp.zeros((I, J), dtype=jnp.float64),
                jnp.full((I, J), -jnp.inf, dtype=jnp.float64),
                jnp.float64(0.0),
            ),
            bank_blks,
        )
        mu_hat = jnp.where(train_mask, p_sum / float(N), 1.0)
        log_mu = lse_p - log_N
        lq = coeff * jnp.sum(jnp.where(train_mask, log_mu, 0.0)) + lpri_sum

        # Pass 2: exact per-particle score (lam/n) * sum_e (grad p_p / mu_hat) - prior_prec * th_p
        def p2_body(_, b_th):
            def one_g(th):
                x, b, a = unpack_theta_jnp(th, I, J)
                u = s_mat * (x[:, None] * b[None, :] - a[None, :])
                log_ratio = -0.5 * u * u - LOG_SQRT_2PI - log_mu
                ratio = jnp.where(train_mask, jnp.exp(jnp.minimum(log_ratio, 50.0)), 0.0)
                w = (lam_scale * s_mat) * ratio
                g_ll = jnp.concatenate([w @ b, w.T @ x, -jnp.sum(w, axis=0)], axis=0)
                return g_ll - prior_prec * th

            return None, jax.vmap(one_g)(b_th)

        _, g_blks = jax.lax.scan(p2_body, None, bank_blks)
        g_bank = g_blks.reshape((N, dim))
        return lq, mu_hat, g_bank

    log_step_lo = math.log(1e-4)
    log_step_hi = math.log(2.0)
    target_acc = float(config.target_accept)

    @jax.jit
    def run_chunk(carry0: _PSJointCarry, rng_key: jax.Array):
        def body(carry_in, local_idx: jnp.ndarray):
            if record_online_trace:
                st, lpt_acc, pi_acc = carry_in
            else:
                st = carry_in
            t = st.step_t
            t_f = t.astype(jnp.float64)
            eps = jnp.exp(st.log_step)
            half_eps = 0.5 * eps
            k_u, k_acc = jr.split(jr.fold_in(rng_key, local_idx))

            sig_b = st.sigma[None, :]  # (1, dim)
            u0 = jr.normal(k_u, shape=(N, dim), dtype=jnp.float64)
            h0 = -st.lq + 0.5 * jnp.sum(u0 * u0)
            u_c = u0 + half_eps * (sig_b * st.grad)

            def lf_body(carry, idx):
                tc, uc = carry
                tn = tc + eps * (sig_b * uc)
                lqn, mun, gn = _joint_val_and_grad(tn)
                sm = jnp.where(idx == (L - 1), half_eps, eps)
                un = uc + sm * (sig_b * gn)
                return (tn, un), (lqn, mun, gn)

            (th_p, u_p), (lqs, mus, gs) = jax.lax.scan(lf_body, (st.bank, u_c), jnp.arange(L))
            lq_p = lqs[-1]
            mu_p = mus[-1]
            g_p = gs[-1]
            h_p = -lq_p + 0.5 * jnp.sum(u_p * u_p)
            log_a = h0 - h_p
            valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p) & jnp.all(jnp.isfinite(th_p))
            ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            acc = jr.uniform(k_acc, dtype=jnp.float64) < ap

            bank_n = jnp.where(acc, th_p, st.bank)
            lq_n = jnp.where(acc, lq_p, st.lq)
            mu_n = jnp.where(acc, mu_p, st.mu_hat)
            g_n = jnp.where(acc, g_p, st.grad)

            # Online Welford diagonal metric + RM step size over t < adapt_end, frozen thereafter
            in_adapt = t < adapt_end
            reset_w = (t == 0) | (t == m_upd_1)
            w_cnt_c = jnp.where(reset_w, jnp.float64(0.0), st.w_cnt)
            w_mean_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_mean)
            w_m2_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_m2)

            b_mean = jnp.mean(bank_n, axis=0)
            b_m2 = jnp.sum((bank_n - b_mean[None, :]) ** 2, axis=0)
            n_f = float(N)
            new_cnt = w_cnt_c + n_f
            delta_m = b_mean - w_mean_c
            new_mean = w_mean_c + delta_m * (n_f / new_cnt)
            new_m2 = w_m2_c + b_m2 + (delta_m * delta_m) * (w_cnt_c * n_f / new_cnt)

            w_cnt_n = jnp.where(in_adapt, new_cnt, st.w_cnt)
            w_mean_n = jnp.where(in_adapt, new_mean, st.w_mean)
            w_m2_n = jnp.where(in_adapt, new_m2, st.w_m2)

            do_sig_upd = (t == m_upd_1) | (t == m_upd_2)
            emp_var_w = w_m2_n / jnp.maximum(w_cnt_n - 1.0, 1.0)
            sigma_cand = jnp.sqrt(jnp.clip(0.90 * emp_var_w + 0.10 * prior_var, 1e-4, 9.0))
            sigma_n = jnp.where(do_sig_upd, sigma_cand, st.sigma)
            sig_ratio = jnp.median(st.sigma) / jnp.maximum(jnp.median(sigma_cand), 1e-6)
            log_step_base = jnp.where(
                do_sig_upd,
                jnp.clip(st.log_step + jnp.log(sig_ratio), log_step_lo, log_step_hi),
                st.log_step,
            )

            eta_t = 0.08 / jnp.power(1.0 + t_f / 200.0, 0.55)
            log_step_rm = jnp.where(
                in_adapt,
                jnp.clip(log_step_base + eta_t * (ap - target_acc), log_step_lo, log_step_hi),
                log_step_base,
            )
            in_avg = (t >= avg_start) & in_adapt
            avg_sum_n = st.log_step_avg_sum + jnp.where(in_avg, log_step_rm, 0.0)
            avg_cnt_n = st.log_step_avg_cnt + jnp.where(in_avg, jnp.int64(1), jnp.int64(0))
            is_freeze = t == (adapt_end - 1)
            log_step_frz = jnp.where(
                avg_cnt_n > 0, avg_sum_n / jnp.maximum(avg_cnt_n.astype(jnp.float64), 1.0), log_step_rm
            )
            log_step_n = jnp.where(is_freeze, log_step_frz, jnp.where(in_adapt, log_step_rm, st.log_step))

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            in_short = t_next > short_start
            xb, bb, ab = unpack_theta_jnp(bank_n, I, J)
            m_te = xb[:, te_i] * bb[:, te_j] - ab[:, te_j]
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _PSJointCarry(
                bank=bank_n,
                lq=lq_n,
                mu_hat=mu_n,
                grad=g_n,
                z_tail_sum=st.z_tail_sum + jnp.where(in_tail, mu_n, 0.0),
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                pi_test_short_sum=st.pi_test_short_sum + jnp.where(in_short, pi_te, 0.0),
                lse_yea_short=jnp.where(in_short, jnp.logaddexp(st.lse_yea_short, lse_y), st.lse_yea_short),
                lse_nay_short=jnp.where(in_short, jnp.logaddexp(st.lse_nay_short, lse_n), st.lse_nay_short),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                short_count=st.short_count + jnp.where(in_short, jnp.int64(1), jnp.int64(0)),
                sigma=sigma_n,
                log_step=log_step_n,
                log_step_avg_sum=avg_sum_n,
                log_step_avg_cnt=avg_cnt_n,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                step_t=t_next,
            )
            if record_online_trace:
                lpt_acc_n = jnp.logaddexp(lpt_acc, jnp.where(te_y_mask, lse_y, lse_n))
                pi_acc_n = pi_acc + pi_te
                return (st_n, lpt_acc_n, pi_acc_n), ap
            return st_n, ap

        if record_online_trace:
            lpt_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            pi_init_acc = jnp.zeros((ds.n_test,), dtype=jnp.float64)
            (st_f, lpt_acc_f, pi_acc_f), aps = jax.lax.scan(
                body, (carry0, lpt_init_acc, pi_init_acc), jnp.arange(chunk_size)
            )
            lpt_ch = lpt_acc_f - math.log(float(chunk_size))
            pi_ch = pi_acc_f / float(chunk_size)
            return st_f, jnp.mean(aps), lpt_ch, pi_ch
        st_f, aps = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        return st_f, jnp.mean(aps)

    lq0, mu0, g0 = jax.jit(_joint_val_and_grad)(init_bank)
    state = _PSJointCarry(
        bank=init_bank,
        lq=lq0,
        mu_hat=mu0,
        grad=g0,
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        pi_test_short_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        short_count=jnp.int64(0),
        sigma=sigma0,
        log_step=jnp.float64(math.log(0.10)),
        log_step_avg_sum=jnp.float64(0.0),
        log_step_avg_cnt=jnp.int64(0),
        w_cnt=jnp.float64(0.0),
        w_mean=jnp.zeros((dim,), dtype=jnp.float64),
        w_m2=jnp.zeros((dim,), dtype=jnp.float64),
        step_t=jnp.int64(0),
    )

    key = jr.key(790_000 + int(config.seed) * 31 + N * 17)
    n_chunks = T // chunk_size
    acc_win, history = [], []
    lpt_blocks, pi_blocks, wall_blocks = [], [], []
    gpu_wall_cum = 0.0
    lpt_init_np = None
    pi_init_np = None

    if record_online_trace:
        xi0, bi0, ai0 = unpack_theta_jnp(init_bank, I, J)
        m_te0 = xi0[:, te_i] * bi0[:, te_j] - ai0[:, te_j]
        pi_init_np = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te0), axis=0), dtype=np.float64)
        lpy0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te0), axis=0) - log_N
        lpn0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te0), axis=0) - log_N
        lpt_init_np = np.asarray(jnp.where(te_y_mask, lpy0, lpn0), dtype=np.float64)
        compiled_chunk = run_chunk.lower(state, key).compile()
    else:
        compiled_chunk = run_chunk

    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if record_online_trace:
            state, ap_j, lpt_ch_j, pi_ch_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(lpt_ch_j)
            gpu_wall_cum += time.perf_counter() - t_c0
            lpt_blocks.append(np.asarray(lpt_ch_j, dtype=np.float64))
            pi_blocks.append(np.asarray(pi_ch_j, dtype=np.float64))
            wall_blocks.append(float(gpu_wall_cum))
        else:
            state, ap_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(ap_j)
        acc_win.append(float(ap_j))
        cur_step = int(state.step_t)
        if cur_step % config.log_every == 0 or cur_step == T:
            el = time.perf_counter() - t0
            mu_np = np.asarray(state.mu_hat, dtype=np.float64)[ds.train_i, ds.train_j]
            rec = {
                "step": cur_step,
                "eps": float(jnp.exp(state.log_step)),
                "hmc_acc": float(np.mean(acc_win)),
                "sig_x_med": float(np.median(np.asarray(state.sigma[:I]))),
                "mu_min": float(np.min(mu_np)),
                "wall_s": float(el),
            }
            history.append(rec)
            print(
                f"[PS-MCMC-Joint N={N:2d} T={T//1000}k L={L}] step={cur_step:6d}/{T} | "
                f"eps={rec['eps']:.4f} hmc_acc={rec['hmc_acc']:.3f} sig_x={rec['sig_x_med']:.3f} "
                f"mu_min={rec['mu_min']:.2e} | t={el:.1f}s",
                flush=True,
            )
            acc_win.clear()

    tail_cnt = int(state.tail_count)
    log_tail = math.log(float(tail_cnt))
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    log_z_bar_obs = np.log(np.maximum(z_bar_obs, 1e-300))
    z_final_obs = np.asarray(state.mu_hat, dtype=np.float64)[ds.train_i, ds.train_j]
    log_z_final_obs = np.log(np.maximum(z_final_obs, 1e-300))

    bank_pi_test = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy_test = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn_test = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt_test = np.where(ds.test_y == 1, bank_lpy_test, bank_lpn_test)

    short_cnt = int(state.short_count)
    log_short = math.log(float(max(short_cnt, 1)))
    short_pi_test = np.asarray(state.pi_test_short_sum, dtype=np.float64) / float(max(short_cnt, 1))
    short_lpy_test = np.asarray(state.lse_yea_short, dtype=np.float64) - log_short
    short_lpn_test = np.asarray(state.lse_nay_short, dtype=np.float64) - log_short
    short_lpt_test = np.where(ds.test_y == 1, short_lpy_test, short_lpn_test)

    final_bank = np.asarray(state.bank, dtype=np.float64)
    xf, bf, af = final_bank[:, :I], final_bank[:, I : I + J], final_bank[:, I + J :]
    m_te_f = xf[:, ds.test_i] * bf[:, ds.test_j] - af[:, ds.test_j]
    snap_pi_test = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te_f), axis=0), dtype=np.float64)
    snap_lpy_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te_f), axis=0) - log_N, dtype=np.float64)
    snap_lpn_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te_f), axis=0) - log_N, dtype=np.float64)
    snap_lpt_test = np.where(ds.test_y == 1, snap_lpy_test, snap_lpn_test)

    wall = time.perf_counter() - t0
    return {
        "variant": "joint",
        "N": N,
        "T": T,
        "L": L,
        "lam_scale": lam_scale,
        "step_size_frozen": float(jnp.exp(state.log_step)),
        "sigma_x_med_frozen": float(np.median(np.asarray(state.sigma[:I]))),
        "z_bar_min": float(np.min(z_bar_obs)),
        "n_z_bar_below_1e3": int(np.sum(z_bar_obs < 1e-3)),
        "wall_seconds": float(wall),
        "history": history,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": log_z_bar_obs,
        "z_final_obs": z_final_obs,
        "log_z_final_obs": log_z_final_obs,
        "bank_pi_hat_test": bank_pi_test,
        "bank_log_pi_yea_test": bank_lpy_test,
        "bank_log_pi_nay_test": bank_lpn_test,
        "bank_log_p_true_test": bank_lpt_test,
        "short_pi_hat_test": short_pi_test,
        "short_log_pi_yea_test": short_lpy_test,
        "short_log_pi_nay_test": short_lpn_test,
        "short_log_p_true_test": short_lpt_test,
        "snap_pi_hat_test": snap_pi_test,
        "snap_log_pi_yea_test": snap_lpy_test,
        "snap_log_pi_nay_test": snap_lpn_test,
        "snap_log_p_true_test": snap_lpt_test,
        "final_bank": final_bank,
        "gpu_wall_seconds": float(gpu_wall_cum) if record_online_trace else float(wall),
        "online_trace": (
            build_rollcall_online_trace(
                lpt_blocks, wall_blocks, chunk_size=chunk_size,
                window_mode="last_third", log_p_true_init=lpt_init_np,
                pi_blocks=pi_blocks, pi_init=pi_init_np, y_test=ds.test_y,
            )
            if record_online_trace else None
        ),
    }
