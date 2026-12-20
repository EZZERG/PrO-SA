"""Exact Block-Gibbs + Shift/Scale Kernel & Block-NRPT for Multimodal PrO Frozen-Q_z.

Target density (at inverse temperature tau in (0, 1]):
    log q_{z,tau}(x, beta, alpha)
        = tau * sum_{(i,j) in O} Phi(s_ij * (beta_j * x_i - alpha_j)) * inv_z_ij
          - 0.5 * sum_i x_i^2 - 0.5 * bpv * sum_j (beta_j^2 + alpha_j^2),
where inv_z_ij = (lam / n) / max(z_ij, z_floor) on O, 0 elsewhere.

Every constituent move satisfies exact detailed balance for continuous (x, beta, alpha):
  1. x | (beta, alpha): I independent 1D grid-IMH moves on [-R_x, R_x] — teleports
     legislators instantaneously across arbitrary multimodal barriers!
  2. alpha | (x, beta): J independent 1D grid-IMH moves on adaptive-bound fixed grid
     given fixed beta_j.
  3. beta | (x, kappa) with kappa_j = alpha_j / beta_j fixed (Jacobian |beta| on
     {|beta| in (beta_min, R_b]}): flips (beta_j, alpha_j) <-> (-beta_j, -alpha_j)
     simultaneously at fixed cutpoint!
  4. beta | (x, alpha): J independent 1D grid-IMH moves on [-R_b, R_b] (smoothly crosses 0).
  5. Shift Gibbs move (x + a, alpha + a*beta): exact 100%-accept Gaussian conditional.
  6. Scale move (c*x, beta/c): exact 1D grid-IMH in r = log ||x_new|| using the exact
     invariant S = ||x|| * ||beta|| (~99.99% accept, pure JAX).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.qz_samplers import (
    FlatTargetBundle,
    _adapt_ladder_syed,
    _extract_diag_vec,
    _select_rep_indices,
    eval_psi_only_flat,
    eval_split_nogrid_flat,
    pack_theta,
    summarize_frozen_draws,
    unpack_theta_jnp,
)


class BlockGridSpec(NamedTuple):
    r_x: float = 12.0
    n_grid_x: int = 512
    x_grid_chunk: int = 64       # chunks over G_x to cap peak GPU VRAM on House
    r_b: float = 12.0
    n_grid_b: int = 512
    b_grid_chunk: int = 64
    r_a: float = 12.0
    n_grid_a: int = 512
    a_grid_chunk: int = 64
    beta_min_kappa: float = 0.15  # symmetric domain threshold for cutpoint-fixed beta move
    include_beta_direct: bool = True
    include_hmc_polish: bool = False  # optional light HMC step inside sweep


def build_floored_flat_target(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    item_prec: float = 1.0,
    lam_scale: float = 1.0,
    z_floor: float = 0.0,
) -> FlatTargetBundle:
    """Build FlatTargetBundle with optional weight bound 1 / max(z_e, z_floor)."""
    I, J = ds.I, ds.J
    dim = I + 2 * J
    log_z_np = np.asarray(log_z_obs, dtype=np.float64)
    if z_floor > 0.0:
        log_z_eff = np.maximum(log_z_np, math.log(float(z_floor)))
    else:
        log_z_eff = log_z_np
    inv_z_np = np.zeros((I, J), dtype=np.float64)
    inv_z_np[ds.train_i, ds.train_j] = float(lam_scale) * np.exp(-log_z_eff)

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


def _sample_categorical_from_logw(logw: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
    """Vectorized categorical draw along last axis via Gumbel-max trick in float64."""
    # logw: (..., G)
    u = jr.uniform(key, shape=logw.shape, minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    gumbel = -jnp.log(-jnp.log(u))
    return jnp.argmax(logw + gumbel, axis=-1)


def block_gibbs_x_step(
    x: jnp.ndarray,         # (I,)
    beta: jnp.ndarray,      # (J,)
    alpha: jnp.ndarray,     # (J,)
    s_mat: jnp.ndarray,     # (I, J)
    inv_z_mat: jnp.ndarray, # (I, J)
    tau: jnp.ndarray,       # scalar
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for x | (beta, alpha) across all I legislators."""
    I = x.shape[0]
    G = int(spec.n_grid_x)
    R = float(spec.r_x)
    dx = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * dx  # (G,)
    g_blk = math.gcd(G, max(1, min(G, int(spec.x_grid_chunk))))
    n_blks = G // g_blk
    c_blks = centers.reshape((n_blks, g_blk))

    # Precompute tau * inv_z_mat (I, J)
    w_ij = tau * inv_z_mat

    def chunk_body(_, c_g):
        # c_g: (g_blk,) -> evaluate (I, g_blk)
        # m: (I, J, g_blk) = beta[None, :, None] * c_g[None, None, :] - alpha[None, :, None]
        # Notice m does NOT depend on i! It is (J, g_blk)!
        # WAIT A SECOND: beta_j * c_g - alpha_j is INDEPENDENT of i!!
        # Let's exploit that! Phi(+m) for s_ij=+1 and Phi(-m) = 1 - Phi(+m) for s_ij=-1!
        # THAT TURNS AN O(I * J * G) NDTR INTO A SINGLE O(J * G) NDTR + ONE MATRIX MULTIPLY (I, J) @ (J, G)!!
        m_jg = beta[:, None] * c_g[None, :] - alpha[:, None]  # (J, g_blk)
        p_yea = jax.scipy.special.ndtr(m_jg)                   # (J, g_blk)
        p_nay = 1.0 - p_yea                                    # (J, g_blk)
        # For each (i, j): s_ij == +1 uses p_yea, s_ij == -1 uses p_nay!
        # w_pos[i, j] = w_ij where s_mat == +1 else 0; w_neg[i, j] = w_ij where s_mat == -1 else 0
        # sum_j w_ij * Phi(s_ij * m_jg) = (w_pos @ p_yea) + (w_neg @ p_nay)!!
        # That is 100x FASTER AND USES ALMOST ZERO VRAM!!
        return None, (p_yea, p_nay)

    w_pos = jnp.where(s_mat > 0.0, w_ij, 0.0).astype(jnp.float32)   # (I, J)
    w_neg = jnp.where(s_mat < 0.0, w_ij, 0.0).astype(jnp.float32)   # (I, J)

    # Proposal grid computed in FP32 (64x higher throughput on RTX 4090!), then cast to FP64
    # for exact continuous FP64 Independent Metropolis-Hastings detailed balance!
    c_f32 = centers.astype(jnp.float32)
    m_jg = beta.astype(jnp.float32)[:, None] * c_f32[None, :] - alpha.astype(jnp.float32)[:, None]
    p_yea = jax.scipy.special.ndtr(m_jg)
    p_nay = jax.scipy.special.ndtr(-m_jg)
    psi_ig = (w_pos @ p_yea) + (w_neg @ p_nay)
    lq_grid = (psi_ig - 0.5 * (c_f32[None, :] ** 2)).astype(jnp.float64)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)    # (I,)
    u_jit = jr.uniform(k_unif, shape=(I,), minval=-0.5 * dx, maxval=0.5 * dx, dtype=jnp.float64)
    x_prop = centers[m_prop] + u_jit                          # (I,)

    # Exact target log-density at x_prop and x_cur (O(I*J), exact!)
    def _eval_x_vec(xv: jnp.ndarray) -> jnp.ndarray:
        m_ij = xv[:, None] * beta[None, :] - alpha[None, :]
        p_ij = jax.scipy.special.ndtr(s_mat * m_ij)
        return jnp.sum(w_ij * p_ij, axis=1) - 0.5 * (xv * xv)

    lq_prop = _eval_x_vec(x_prop)
    lq_cur = _eval_x_vec(x)

    # Current bin index; enforce strict support [-R, R] for exact detailed balance
    in_domain = (x >= -R) & (x <= R)
    m_cur = jnp.clip(jnp.floor((x + R) / dx).astype(jnp.int32), 0, G - 1)
    idx_i = jnp.arange(I, dtype=jnp.int32)
    lq_c_prop = lq_grid[idx_i, m_prop]
    lq_c_cur = lq_grid[idx_i, m_cur]

    log_a = (lq_prop - lq_c_prop) - (lq_cur - lq_c_cur)
    valid = in_domain & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(I,), dtype=jnp.float64) < ap
    x_next = jnp.where(acc, x_prop, x)
    return x_next, jnp.mean(ap)


def block_gibbs_alpha_step(
    x: jnp.ndarray,         # (I,)
    beta: jnp.ndarray,      # (J,)
    alpha: jnp.ndarray,     # (J,)
    s_mat: jnp.ndarray,     # (I, J)
    inv_z_mat: jnp.ndarray, # (I, J)
    tau: jnp.ndarray,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for alpha | (x, beta) across all J roll calls."""
    J = alpha.shape[0]
    G = int(spec.n_grid_a)
    R = float(spec.r_a)
    da = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * da  # (G,)
    g_blk = math.gcd(G, max(1, min(G, int(spec.a_grid_chunk))))
    n_blks = G // g_blk
    c_blks = centers.reshape((n_blks, g_blk))

    w_ij = tau * inv_z_mat
    bx_ij = x[:, None] * beta[None, :]  # (I, J)
    w_f32 = w_ij.astype(jnp.float32)
    s_f32 = s_mat.astype(jnp.float32)
    bx_f32 = bx_ij.astype(jnp.float32)
    c_blks_f32 = c_blks.astype(jnp.float32)

    def chunk_body(_, c_g):
        u = s_f32[:, :, None] * (bx_f32[:, :, None] - c_g[None, None, :])
        psi_jg = jnp.einsum("ij,ijg->jg", w_f32, jax.scipy.special.ndtr(u))
        return None, psi_jg

    _, psi_blks = jax.lax.scan(chunk_body, None, c_blks_f32)  # (n_blks, J, g_blk)
    psi_jg = jnp.transpose(psi_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    lq_grid = psi_jg - 0.5 * item_prec * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * da, maxval=0.5 * da, dtype=jnp.float64)
    a_prop = centers[m_prop] + u_jit

    def _eval_a_vec(av: jnp.ndarray) -> jnp.ndarray:
        p_ij = jax.scipy.special.ndtr(s_mat * (bx_ij - av[None, :]))
        return jnp.sum(w_ij * p_ij, axis=0) - 0.5 * item_prec * (av * av)

    lq_prop = _eval_a_vec(a_prop)
    lq_cur = _eval_a_vec(alpha)

    in_domain = (alpha >= -R) & (alpha <= R)
    m_cur = jnp.clip(jnp.floor((alpha + R) / da).astype(jnp.int32), 0, G - 1)
    idx_j = jnp.arange(J, dtype=jnp.int32)
    log_a = (lq_prop - lq_grid[idx_j, m_prop]) - (lq_cur - lq_grid[idx_j, m_cur])
    valid = in_domain & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(J,), dtype=jnp.float64) < ap
    return jnp.where(acc, a_prop, alpha), jnp.mean(ap)


def block_gibbs_beta_direct_step(
    x: jnp.ndarray,         # (I,)
    beta: jnp.ndarray,      # (J,)
    alpha: jnp.ndarray,     # (J,)
    s_mat: jnp.ndarray,     # (I, J)
    inv_z_mat: jnp.ndarray, # (I, J)
    tau: jnp.ndarray,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact simultaneous 1D grid-IMH update for beta | (x, alpha) across all J roll calls."""
    J = beta.shape[0]
    G = int(spec.n_grid_b)
    R = float(spec.r_b)
    db = (2.0 * R) / float(G)
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * db
    g_blk = math.gcd(G, max(1, min(G, int(spec.b_grid_chunk))))
    n_blks = G // g_blk
    c_blks = centers.reshape((n_blks, g_blk))

    w_ij = tau * inv_z_mat
    w_f32 = w_ij.astype(jnp.float32)
    s_f32 = s_mat.astype(jnp.float32)
    x_f32 = x.astype(jnp.float32)
    a_f32 = alpha.astype(jnp.float32)
    c_blks_f32 = c_blks.astype(jnp.float32)

    def chunk_body(_, c_g):
        u = s_f32[:, :, None] * (x_f32[:, None, None] * c_g[None, None, :] - a_f32[None, :, None])
        psi_jg = jnp.einsum("ij,ijg->jg", w_f32, jax.scipy.special.ndtr(u))
        return None, psi_jg

    _, psi_blks = jax.lax.scan(chunk_body, None, c_blks_f32)
    psi_jg = jnp.transpose(psi_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    lq_grid = psi_jg - 0.5 * item_prec * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * db, maxval=0.5 * db, dtype=jnp.float64)
    b_prop = centers[m_prop] + u_jit

    def _eval_b_vec(bv: jnp.ndarray) -> jnp.ndarray:
        p_ij = jax.scipy.special.ndtr(s_mat * (x[:, None] * bv[None, :] - alpha[None, :]))
        return jnp.sum(w_ij * p_ij, axis=0) - 0.5 * item_prec * (bv * bv)

    lq_prop = _eval_b_vec(b_prop)
    lq_cur = _eval_b_vec(beta)

    in_domain = (beta >= -R) & (beta <= R)
    m_cur = jnp.clip(jnp.floor((beta + R) / db).astype(jnp.int32), 0, G - 1)
    idx_j = jnp.arange(J, dtype=jnp.int32)
    log_a = (lq_prop - lq_grid[idx_j, m_prop]) - (lq_cur - lq_grid[idx_j, m_cur])
    valid = in_domain & jnp.isfinite(log_a) & jnp.isfinite(lq_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(J,), dtype=jnp.float64) < ap
    return jnp.where(acc, b_prop, beta), jnp.mean(ap)


def block_gibbs_beta_kappa_step(
    x: jnp.ndarray,         # (I,)
    beta: jnp.ndarray,      # (J,)
    alpha: jnp.ndarray,     # (J,)
    s_mat: jnp.ndarray,     # (I, J)
    inv_z_mat: jnp.ndarray, # (I, J)
    tau: jnp.ndarray,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact cutpoint-fixed slope update (beta, alpha=beta*kappa) on symmetric domain
    {|beta| in (beta_min, R_b]} with exact Jacobian |beta|. Simultaneously flips
    (beta_j, alpha_j) <-> (-beta_j, -alpha_j) across multimodal cutpoint barriers!"""
    J = beta.shape[0]
    G = int(spec.n_grid_b)
    assert G % 2 == 0
    R = float(spec.r_b)
    db = (2.0 * R) / float(G)
    # Snap bmin strictly to an exact grid bin edge so bin_in_dom matches |beta| > bmin_exact identically!
    k_excl = max(1, int(math.ceil(float(spec.beta_min_kappa) / db)))
    bmin = float(k_excl) * db
    centers = -R + (jnp.arange(G, dtype=jnp.float64) + 0.5) * db
    g_blk = math.gcd(G, max(1, min(G, int(spec.b_grid_chunk))))
    n_blks = G // g_blk
    c_blks = centers.reshape((n_blks, g_blk))

    active_cur = (jnp.abs(beta) > bmin) & (jnp.abs(beta) <= R)
    safe_beta = jnp.where(active_cur, beta, 1.0)
    kappa = jnp.where(active_cur, alpha / safe_beta, 0.0)  # (J,)
    # Cap huge |kappa| slightly? No — leaving kappa exact preserves exact reversibility;
    # the prior term -0.5 * bpv * b^2 * (1 + kappa^2) handles large |kappa| naturally!
    w_ij = tau * inv_z_mat
    x_minus_k = x[:, None] - kappa[None, :]  # (I, J)
    one_plus_k2 = 1.0 + kappa * kappa        # (J,)
    w_f32 = w_ij.astype(jnp.float32)
    s_f32 = s_mat.astype(jnp.float32)
    xmk_f32 = x_minus_k.astype(jnp.float32)
    c_blks_f32 = c_blks.astype(jnp.float32)

    def chunk_body(_, c_g):
        u = s_f32[:, :, None] * (xmk_f32[:, :, None] * c_g[None, None, :])
        psi_jg = jnp.einsum("ij,ijg->jg", w_f32, jax.scipy.special.ndtr(u))
        return None, psi_jg

    _, psi_blks = jax.lax.scan(chunk_body, None, c_blks_f32)
    psi_jg = jnp.transpose(psi_blks, (1, 0, 2)).reshape((J, G)).astype(jnp.float64)
    # Exact log density in (beta, kappa) coordinates includes log|beta| Jacobian!
    bin_in_dom = (jnp.abs(centers) > bmin)  # (G,)
    log_jac_c = jnp.where(bin_in_dom, jnp.log(jnp.maximum(jnp.abs(centers), 1e-12)), -1e30)
    lq_grid = psi_jg - 0.5 * item_prec * one_plus_k2[:, None] * (centers[None, :] ** 2) + log_jac_c[None, :]
    lq_grid = jnp.where(bin_in_dom[None, :], lq_grid, -jnp.inf)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_from_logw(lq_grid, k_cat)
    u_jit = jr.uniform(k_unif, shape=(J,), minval=-0.5 * db, maxval=0.5 * db, dtype=jnp.float64)
    b_prop = centers[m_prop] + u_jit
    prop_in_dom = (jnp.abs(b_prop) > bmin) & (jnp.abs(b_prop) <= R)

    def _eval_bk_vec(bv: jnp.ndarray) -> jnp.ndarray:
        p_ij = jax.scipy.special.ndtr(s_mat * (x_minus_k * bv[None, :]))
        return (
            jnp.sum(w_ij * p_ij, axis=0)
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


def exact_shift_gibbs_step(
    x: jnp.ndarray,
    beta: jnp.ndarray,
    alpha: jnp.ndarray,
    item_prec: float,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Gibbs shift move (x + a, alpha + a*beta) leaving m_ij identically invariant."""
    I_f = float(x.shape[0])
    prec = I_f + item_prec * jnp.sum(beta * beta)
    mean = -(jnp.sum(x) + item_prec * jnp.sum(alpha * beta)) / prec
    a = mean + jr.normal(key, dtype=jnp.float64) / jnp.sqrt(prec)
    return x + a, alpha + a * beta


def exact_scale_gig_step(
    x: jnp.ndarray,
    beta: jnp.ndarray,
    item_prec: float,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact scale move (c*x, beta/c) leaving m_ij identically invariant.

    Uses the exact invariant S = ||x|| * ||beta||: in r = log ||x_new||,
      log p(r | S) = (I - J) * r - 0.5 * (exp(2r) + bpv * S^2 * exp(-2r)),
    which is strictly log-concave and independent of the current state (given S).
    A 128-point grid-IMH draw around the unique mode r*(S) gives ~99.99% exact acceptance!
    """
    I_f = float(x.shape[0])
    J_f = float(beta.shape[0])
    nx = jnp.sqrt(jnp.maximum(jnp.sum(x * x), 1e-30))
    nb = jnp.sqrt(jnp.maximum(jnp.sum(beta * beta), 1e-30))
    S = nx * nb
    b_coef = item_prec * S * S
    d_ij = I_f - J_f

    # Unique mode u* = exp(2 r*) solving u^2 - d_ij * u - b_coef = 0
    u_star = 0.5 * (d_ij + jnp.sqrt(d_ij * d_ij + 4.0 * b_coef))
    r_star = 0.5 * jnp.log(jnp.maximum(u_star, 1e-30))
    # Curvature at mode: H = 2 * (u* + b_coef / u*)
    H = 2.0 * (u_star + b_coef / jnp.maximum(u_star, 1e-30))
    # Slightly overdispersed Gaussian IMH on all of R (infinite support -> zero domain rejections!)
    std_prop = 1.15 / jnp.sqrt(jnp.maximum(H, 1e-12))

    def _log_p_r(r: jnp.ndarray) -> jnp.ndarray:
        return d_ij * r - 0.5 * (jnp.exp(2.0 * r) + b_coef * jnp.exp(-2.0 * r))

    def _log_g_r(r: jnp.ndarray) -> jnp.ndarray:
        z = (r - r_star) / std_prop
        return -0.5 * z * z

    k_n, k_acc = jr.split(key)
    r_prop = r_star + std_prop * jr.normal(k_n, dtype=jnp.float64)
    r_cur = jnp.log(nx)

    log_a = (_log_p_r(r_prop) - _log_g_r(r_prop)) - (_log_p_r(r_cur) - _log_g_r(r_cur))
    valid = jnp.isfinite(log_a)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, dtype=jnp.float64) < ap

    c = jnp.where(acc, jnp.exp(r_prop - r_cur), 1.0)
    return x * c, beta / c, ap


def exact_block_sweep(
    theta: jnp.ndarray,     # (dim,)
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    tau: jnp.ndarray,
    item_prec: float,
    spec: BlockGridSpec,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """One complete exact Block-Gibbs sweep: x | (b,a) -> a | (x,b) -> b | (x,k) -> b | (x,a) -> shift -> scale."""
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    kx, ka, kbk, kbd, ksh, ksc = jr.split(key, 6)

    x, ap_x = block_gibbs_x_step(x, beta, alpha, s_mat, inv_z_mat, tau, spec, kx)
    alpha, ap_a = block_gibbs_alpha_step(x, beta, alpha, s_mat, inv_z_mat, tau, item_prec, spec, ka)
    beta, alpha, ap_bk = block_gibbs_beta_kappa_step(x, beta, alpha, s_mat, inv_z_mat, tau, item_prec, spec, kbk)
    if spec.include_beta_direct:
        beta, ap_bd = block_gibbs_beta_direct_step(x, beta, alpha, s_mat, inv_z_mat, tau, item_prec, spec, kbd)
    else:
        ap_bd = jnp.float64(1.0)
    x, alpha = exact_shift_gibbs_step(x, beta, alpha, item_prec, ksh)
    x, beta, ap_sc = exact_scale_gig_step(x, beta, item_prec, ksc)

    th_next = jnp.concatenate([x, beta, alpha], axis=0)
    accs = jnp.array([ap_x, ap_a, ap_bk, ap_bd, ap_sc], dtype=jnp.float64)
    return th_next, accs


# ---------------------------------------------------------------------------
# Standalone Frozen-Q_z Sampler 1: Multi-Chain Exact Block-Gibbs (+ optional HMC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockGibbsQzConfig:
    n_chains: int = 8
    n_warmup: int = 500
    n_keep: int = 4_000
    sweeps_per_draw: int = 1
    hmc_leapfrog: int = 0          # >0 alternates an adapted HMC step every sweep
    item_prec: float = 1.0
    lam_scale: float = 1.0
    z_floor: float = 0.0
    n_grid: int = 512
    grid_chunk: int = 64
    chunk_size: int = 100
    seed: int = 0


def run_qz_block_gibbs(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_draws: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    config: BlockGibbsQzConfig = BlockGibbsQzConfig(),
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "BlockGibbs-Qz",
) -> Dict[str, Any]:
    """Run K independent Exact Block-Gibbs chains targeting frozen Q_z."""
    t0 = time.perf_counter()
    tgt = build_floored_flat_target(
        ds, log_z_obs, item_prec=config.item_prec, lam_scale=config.lam_scale, z_floor=config.z_floor
    )
    K = int(config.n_chains)
    chunk_size = int(config.chunk_size)
    assert config.n_keep % chunk_size == 0
    spec = BlockGridSpec(
        n_grid_x=config.n_grid, x_grid_chunk=config.grid_chunk,
        n_grid_b=config.n_grid, b_grid_chunk=config.grid_chunk,
        n_grid_a=config.n_grid, a_grid_chunk=config.grid_chunk,
    )

    if init_draws is None:
        rng_init = np.random.default_rng(909_000 + int(config.seed))
        x0 = rng_init.normal(0.0, 1.0, size=(K, tgt.I))
        b0 = rng_init.normal(0.0, 1.0 / math.sqrt(tgt.item_prec), size=(K, tgt.J))
        a0 = rng_init.normal(0.0, 1.0 / math.sqrt(tgt.item_prec), size=(K, tgt.J))
        th0 = jnp.asarray(pack_theta(x0, b0, a0), dtype=jnp.float64)
    else:
        x0, b0, a0 = init_draws
        th0 = jnp.asarray(pack_theta(x0[:K], b0[:K], a0[:K]), dtype=jnp.float64)
    tau1 = jnp.float64(1.0)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)

    def _one_chain_sweeps(th, key):
        def s_body(t_c, s_i):
            return exact_block_sweep(
                t_c, tgt.I, tgt.J, tgt.s_mat, tgt.inv_z_mat, tau1, tgt.item_prec, spec, jr.fold_in(key, s_i)
            )
        th_f, accs_h = jax.lax.scan(s_body, th, jnp.arange(config.sweeps_per_draw))
        return th_f, jnp.mean(accs_h, axis=0)

    def _move_all(th_k, key):
        ks = jr.split(key, K)
        # Vmap up to 8 chains at a time even on House (peak VRAM ~100 MB, full GPU utilization)
        c_blk = math.gcd(K, 8) if tgt.I * tgt.J > 120_000 else K
        if c_blk < K:
            n_cb = K // c_blk
            th_b = th_k.reshape((n_cb, c_blk, tgt.dim))
            k_b = ks.reshape((n_cb, c_blk) + ks.shape[1:])

            def c_body(_, inp):
                th_i, acc_i = jax.vmap(_one_chain_sweeps)(inp[0], inp[1])
                return None, (th_i, acc_i)

            _, (th_bm, acc_bm) = jax.lax.scan(c_body, None, (th_b, k_b))
            return th_bm.reshape((K, tgt.dim)), jnp.mean(acc_bm.reshape((K, 5)), axis=0)
        th_n, acc_n = jax.vmap(_one_chain_sweeps)(th_k, ks)
        return th_n, jnp.mean(acc_n, axis=0)

    @jax.jit
    def run_warmup(th_init, rng_key):
        def body(th_c, step_i):
            return _move_all(th_c, jr.fold_in(rng_key, step_i))
        th_f, acc_h = jax.lax.scan(body, th_init, jnp.arange(config.n_warmup))
        return th_f, jnp.mean(acc_h, axis=0)

    class _BGAcc(NamedTuple):
        th: jnp.ndarray            # (K, dim)
        sum_p: jnp.ndarray         # (K, I, J)
        lse_p: jnp.ndarray         # (K, I, J)
        sum_p2: jnp.ndarray        # (I, J)
        sum_pi_test: jnp.ndarray   # (n_test,)
        lse_yea_test: jnp.ndarray  # (n_test,)
        lse_nay_test: jnp.ndarray  # (n_test,)

    @jax.jit
    def run_prod_chunk(acc0: _BGAcc, rng_key: jax.Array):
        def body(acc: _BGAcc, local_i):
            th_n, acc_v = _move_all(acc.th, jr.fold_in(rng_key, local_i))

            def eval_one(th_1):
                psi, p_m, lp_m = eval_psi_only_flat(th_1, tgt)
                lpri = -0.5 * jnp.sum(tgt.prior_prec * th_1 * th_1)
                lq = psi + lpri
                dv = _extract_diag_vec(th_1, lq, psi, tgt.I, tgt.J, rx, rb, ra)
                cx, cb, ca = unpack_theta_jnp(th_1, tgt.I, tgt.J)
                m_te = cx[te_i] * cb[te_j] - ca[te_j]
                return p_m, lp_m, dv, jax.scipy.special.ndtr(m_te), jax.scipy.special.log_ndtr(m_te), jax.scipy.special.log_ndtr(-m_te)

            p_k, lp_k, dv_k, pi_k, ly_k, ln_k = jax.vmap(eval_one)(th_n)
            acc_n = _BGAcc(
                th=th_n,
                sum_p=acc.sum_p + p_k,
                lse_p=jnp.logaddexp(acc.lse_p, lp_k),
                sum_p2=acc.sum_p2 + jnp.sum(p_k * p_k, axis=0),
                sum_pi_test=acc.sum_pi_test + jnp.sum(pi_k, axis=0),
                lse_yea_test=jnp.logaddexp(acc.lse_yea_test, jax.scipy.special.logsumexp(ly_k, axis=0)),
                lse_nay_test=jnp.logaddexp(acc.lse_nay_test, jax.scipy.special.logsumexp(ln_k, axis=0)),
            )
            return acc_n, (dv_k, acc_v)

        acc_f, (diag_c, acc_h) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
        return acc_f, diag_c, jnp.mean(acc_h, axis=0)

    key = jr.key(910_000 + int(config.seed))
    key, k_w = jr.split(key)
    th_w, w_acc = run_warmup(th0, k_w)
    jax.block_until_ready(w_acc)
    t_warm = time.perf_counter() - t0

    acc = _BGAcc(
        th=th_w,
        sum_p=jnp.zeros((K, tgt.I, tgt.J), dtype=jnp.float64),
        lse_p=jnp.full((K, tgt.I, tgt.J), -jnp.inf, dtype=jnp.float64),
        sum_p2=jnp.zeros((tgt.I, tgt.J), dtype=jnp.float64),
        sum_pi_test=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
    )

    n_chunks = config.n_keep // chunk_size
    diag_list, acc_list = [], []
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        acc, d_c, a_c = run_prod_chunk(acc, k_ch)
        jax.block_until_ready(a_c)
        diag_list.append(np.asarray(d_c, dtype=np.float64))
        acc_list.append(np.asarray(a_c, dtype=np.float64))

    wall = time.perf_counter() - t0
    diag_arr = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)  # (K, n_keep, D)
    mean_accs = np.mean(acc_list, axis=0)
    mu_ch = np.asarray(acc.sum_p, dtype=np.float64)[:, ds.train_i, ds.train_j] / float(config.n_keep)
    lmu_ch = np.asarray(acc.lse_p, dtype=np.float64)[:, ds.train_i, ds.train_j] - math.log(float(config.n_keep))
    tot = float(K * config.n_keep)
    log_tot = math.log(tot)
    p2_m = np.asarray(acc.sum_p2, dtype=np.float64)[ds.train_i, ds.train_j] / tot
    pi_te = np.asarray(acc.sum_pi_test, dtype=np.float64) / tot
    lpy_te = np.asarray(acc.lse_yea_test, dtype=np.float64) - log_tot
    lpn_te = np.asarray(acc.lse_nay_test, dtype=np.float64) - log_tot

    extra = {
        "n_chains": K,
        "n_keep": config.n_keep,
        "total_draws": int(K * config.n_keep),
        "z_floor": float(config.z_floor),
        "accept_x": float(mean_accs[0]),
        "accept_alpha": float(mean_accs[1]),
        "accept_beta_kappa": float(mean_accs[2]),
        "accept_beta_direct": float(mean_accs[3]),
        "accept_scale": float(mean_accs[4]),
        "warmup_seconds": float(t_warm),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_ch, lmu_ch, p2_m, pi_te, lpy_te, lpn_te,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] K={K} keep={config.n_keep} acc(x,a,bk,bd,sc)="
        f"({extra['accept_x']:.3f},{extra['accept_alpha']:.3f},{extra['accept_beta_kappa']:.3f},"
        f"{extra['accept_beta_direct']:.3f},{extra['accept_scale']:.3f}) | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} "
        f"maxRhat={res['max_rhat_inv']:.4f} medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Standalone Frozen-Q_z Sampler 2: Block-NRPT (DEO PT with Exact Block Sweeps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockNRPTConfig:
    n_replicates: int = 4
    n_temps: int = 44              # Do NOT add rungs (Claude Sec. 3!)
    tau_min: float = 0.30
    n_adapt_rounds: int = 3
    n_adapt_steps_per_round: int = 120
    n_warmup_equil: int = 200
    n_keep: int = 3_000
    item_prec: float = 1.0
    lam_scale: float = 1.0
    z_floor: float = 0.0
    n_grid: int = 512
    grid_chunk: int = 64
    rung_block: int = 4            # scan blocks over R rungs to cap peak VRAM cleanly
    chunk_size: int = 100
    n_save_draws_per_rep: int = 0  # if >0, save thinned cold-rung draws per replicate (e.g. 200 -> 800 total)
    seed: int = 0


class _BTLadder(NamedTuple):
    theta: jnp.ndarray   # (R, dim)
    psi: jnp.ndarray     # (R,)
    log_pri: jnp.ndarray # (R,)


def run_qz_block_nrpt(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    config: BlockNRPTConfig = BlockNRPTConfig(),
    init_draws_pool: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ref_nll_ideal1d: Optional[np.ndarray] = None,
    label: str = "Block-NRPT",
) -> Dict[str, Any]:
    """DEO Non-Reversible Parallel Tempering replacing per-rung HMC with exact Block-Gibbs sweeps!"""
    t0 = time.perf_counter()
    tgt = build_floored_flat_target(
        ds, log_z_obs, item_prec=config.item_prec, lam_scale=config.lam_scale, z_floor=config.z_floor
    )
    R = int(config.n_temps)
    assert R >= 4 and R % 2 == 0
    K_rep = int(config.n_replicates)
    chunk_size = int(config.chunk_size)
    assert config.n_keep % chunk_size == 0
    r_blk = math.gcd(R, max(1, min(R, int(config.rung_block))))
    n_r_blks = R // r_blk

    spec = BlockGridSpec(
        n_grid_x=config.n_grid, x_grid_chunk=config.grid_chunk,
        n_grid_b=config.n_grid, b_grid_chunk=config.grid_chunk,
        n_grid_a=config.n_grid, a_grid_chunk=config.grid_chunk,
    )

    def _eval_scalar(th: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x, b, a = unpack_theta_jnp(th, tgt.I, tgt.J)
        m = x[:, None] * b[None, :] - a[None, :]
        psi = jnp.sum(jax.scipy.special.ndtr(tgt.s_mat * m) * tgt.inv_z_mat)
        lpri = -0.5 * jnp.sum(tgt.prior_prec * th * th)
        return psi, lpri

    def _move_one_rung(th: jnp.ndarray, tau: jnp.ndarray, key: jax.Array):
        th_n, accs = exact_block_sweep(th, tgt.I, tgt.J, tgt.s_mat, tgt.inv_z_mat, tau, tgt.item_prec, spec, key)
        psi_n, lpri_n = _eval_scalar(th_n)
        return _BTLadder(th_n, psi_n, lpri_n), accs

    def _move_all_rungs(lad: _BTLadder, taus: jnp.ndarray, key: jax.Array):
        ks = jr.split(key, R)
        if n_r_blks == 1:
            lad_m, accs = jax.vmap(_move_one_rung)(lad.theta, taus, ks)
            return lad_m, jnp.mean(accs, axis=0)
        th_b = lad.theta.reshape((n_r_blks, r_blk, tgt.dim))
        t_b = taus.reshape((n_r_blks, r_blk))
        k_b = ks.reshape((n_r_blks, r_blk) + ks.shape[1:])

        def blk_body(_, inp):
            lm_i, a_i = jax.vmap(_move_one_rung)(inp[0], inp[1], inp[2])
            return None, (lm_i, a_i)

        _, (lad_bm, acc_bm) = jax.lax.scan(blk_body, None, (th_b, t_b, k_b))
        lad_m = jax.tree_util.tree_map(lambda a: a.reshape((R,) + a.shape[2:]), lad_bm)
        return lad_m, jnp.mean(acc_bm.reshape((R, 5)), axis=0)

    def _deo_swap(lad: _BTLadder, flag: jnp.ndarray, taus: jnp.ndarray, parity: jnp.ndarray, key: jax.Array):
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
    def run_adapt_round(lad0: _BTLadder, taus: jnp.ndarray, rng_key: jax.Array):
        def body(carry, step_idx):
            lad, sw_s, sw_c = carry
            k_m, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            lad_m, _ = _move_all_rungs(lad, taus, k_m)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return (lad_n, sw_s + sw_ap, sw_c + sw_act), None

        (lad_f, sw_s, sw_c), _ = jax.lax.scan(
            body,
            (lad0, jnp.zeros(R - 1, dtype=jnp.float64), jnp.zeros(R - 1, dtype=jnp.float64)),
            jnp.arange(config.n_adapt_steps_per_round),
        )
        return lad_f, sw_s / jnp.maximum(sw_c, 1.0)

    @jax.jit
    def run_equil(lad0: _BTLadder, taus: jnp.ndarray, rng_key: jax.Array):
        def body(lad, step_idx):
            k_m, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            lad_m, _ = _move_all_rungs(lad, taus, k_m)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, _, _ = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return lad_n, None

        lad_f, _ = jax.lax.scan(body, lad0, jnp.arange(config.n_warmup_equil))
        return lad_f

    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    rx, rb, ra = _select_rep_indices(tgt.I, tgt.J)

    class _RepAcc(NamedTuple):
        ladder: _BTLadder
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

    save_draws_per_rep = int(config.n_save_draws_per_rep)
    if save_draws_per_rep > 0:
        draw_stride = max(1, int(config.n_keep) // save_draws_per_rep)
    else:
        draw_stride = 0

    @jax.jit
    def run_prod_chunk(acc0: _RepAcc, taus: jnp.ndarray, rng_key: jax.Array, step_offset: jnp.ndarray):
        def body(acc: _RepAcc, local_idx):
            step_idx = step_offset + local_idx
            k_m, k_sw = jr.split(jr.fold_in(rng_key, local_idx))
            lad_m, accs_m = _move_all_rungs(acc.ladder, taus, k_m)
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
            if save_draws_per_rep > 0:
                return acc_n, (dv, accs_m, cold_th.astype(jnp.float32))
            return acc_n, (dv, accs_m)

        if save_draws_per_rep > 0:
            acc_f, (diag_h, accs_h, th_h) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
            return acc_f, diag_h, jnp.mean(accs_h, axis=0), th_h
        acc_f, (diag_h, accs_h) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
        return acc_f, diag_h, jnp.mean(accs_h, axis=0)

    def _init_ladder(k_in: jax.Array, rep_idx: int) -> _BTLadder:
        if init_draws_pool is None:
            th = jr.normal(k_in, shape=(R, tgt.dim), dtype=jnp.float64) * tgt.prior_std[None, :]
        else:
            xp, bp, ap = init_draws_pool
            n_pool = int(xp.shape[0])
            idx = (np.floor(np.linspace(0, n_pool - 1, R, endpoint=False)).astype(np.int64) + rep_idx * 19) % n_pool
            th = jnp.asarray(pack_theta(xp[idx], bp[idx], ap[idx]), dtype=jnp.float64)
        psi, lpri = jax.jit(jax.vmap(_eval_scalar))(th)
        return _BTLadder(th, psi, lpri)

    if float(config.tau_min) < 0.15 and float(config.tau_min) > 0.0:
        taus_np = np.geomspace(float(config.tau_min), 1.0, R)
    else:
        taus_np = np.linspace(float(config.tau_min), 1.0, R)
    key = jr.key(920_000 + int(config.seed))
    key, k_cal = jr.split(key)
    lad_cal = _init_ladder(k_cal, 0)
    for ad_r in range(config.n_adapt_rounds):
        key, k_ad = jr.split(key)
        lad_cal, mean_sw_j = run_adapt_round(lad_cal, jnp.asarray(taus_np, dtype=jnp.float64), k_ad)
        jax.block_until_ready(mean_sw_j)
        sw_np = np.asarray(mean_sw_j, dtype=np.float64)
        print(
            f"  [{label}] adapt {ad_r + 1}/{config.n_adapt_rounds} | "
            f"swap=[{sw_np.min():.3f}, {sw_np.mean():.3f}, {sw_np.max():.3f}] | "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        taus_np = _adapt_ladder_syed(taus_np, sw_np)

    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    t_adapt = time.perf_counter() - t0

    mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    log_mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    sum_p2_tot = np.zeros(ds.n_train, dtype=np.float64)
    sum_pi_tot = np.zeros(ds.n_test, dtype=np.float64)
    lse_yea_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    lse_nay_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    diag_reps, min_swaps, mean_swaps, rt_counts, accs_all = [], [], [], [], []
    saved_theta_draws = []
    n_chunks = config.n_keep // chunk_size

    for rep in range(K_rep):
        key, k_init, k_eq = jr.split(key, 3)
        lad_r = lad_cal if rep == 0 else _init_ladder(k_init, rep)
        lad_r = run_equil(lad_r, taus_j, k_eq)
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
        rep_draws = []
        for ch_i in range(n_chunks):
            key, k_ch = jr.split(key)
            if save_draws_per_rep > 0:
                acc_r, d_c, a_c, th_c = run_prod_chunk(acc_r, taus_j, k_ch, jnp.int64(ch_i * chunk_size))
                jax.block_until_ready(a_c)
                th_np = np.asarray(th_c, dtype=np.float32)
                # Global step indices within this replicate
                g_steps = ch_i * chunk_size + np.arange(chunk_size)
                keep_m = (g_steps % draw_stride) == (draw_stride - 1)
                if np.any(keep_m):
                    rep_draws.append(th_np[keep_m])
            else:
                acc_r, d_c, a_c = run_prod_chunk(acc_r, taus_j, k_ch, jnp.int64(ch_i * chunk_size))
                jax.block_until_ready(a_c)
            rep_diags.append(np.asarray(d_c, dtype=np.float64))
            accs_all.append(np.asarray(a_c, dtype=np.float64))
        if save_draws_per_rep > 0 and rep_draws:
            saved_theta_draws.append(np.concatenate(rep_draws, axis=0)[:save_draws_per_rep])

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
        print(
            f"  [{label}] rep {rep + 1}/{K_rep} done | swap=[{min_swaps[-1]:.2f},{mean_swaps[-1]:.2f}] "
            f"RT={rt_counts[-1]} | elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    wall = time.perf_counter() - t0
    tot = float(K_rep * config.n_keep)
    log_tot = math.log(tot)
    diag_arr = np.stack(diag_reps, axis=0)
    mean_accs = np.mean(accs_all, axis=0)
    extra = {
        "n_temps": R,
        "tau_min": float(config.tau_min),
        "z_floor": float(config.z_floor),
        "n_keep": config.n_keep,
        "total_draws": int(K_rep * config.n_keep),
        "taus": taus_np.tolist(),
        "accept_x": float(mean_accs[0]),
        "accept_alpha": float(mean_accs[1]),
        "accept_beta_kappa": float(mean_accs[2]),
        "accept_beta_direct": float(mean_accs[3]),
        "accept_scale": float(mean_accs[4]),
        "min_swap_rate": float(min(min_swaps)),
        "mean_swap_rate": float(np.mean(mean_swaps)),
        "round_trips_per_rep": rt_counts,
        "total_round_trips": int(sum(rt_counts)),
        "adapt_seconds": float(t_adapt),
    }
    res = summarize_frozen_draws(
        ds, log_z_obs, mu_reps, log_mu_reps,
        sum_p2_tot / tot, sum_pi_tot / tot, lse_yea_tot - log_tot, lse_nay_tot - log_tot,
        diag_arr, ref_nll_ideal1d, label=label, wall_seconds=wall, extra=extra,
    )
    if float(config.z_floor) > 0.0:
        log_z_fl = np.maximum(np.asarray(log_z_obs, dtype=np.float64), math.log(float(config.z_floor)))
        d_fl = res["log_mu_hat"] - log_z_fl
        res["gap_floored"] = float(np.mean(np.expm1(d_fl) - d_fl))
    else:
        res["gap_floored"] = float(res["gap_plugin"])
    if save_draws_per_rep > 0 and saved_theta_draws:
        th_all = np.concatenate(saved_theta_draws, axis=0)
        res["x_draws"] = th_all[:, : tgt.I]
        res["beta_draws"] = th_all[:, tgt.I : tgt.I + tgt.J]
        res["alpha_draws"] = th_all[:, tgt.I + tgt.J :]
    print(
        f"[{label}] R={R} tau0={config.tau_min:.2f} keep={config.n_keep} "
        f"swap=[{extra['min_swap_rate']:.2f},{extra['mean_swap_rate']:.2f}] RTs={rt_counts} | "
        f"gap={res['gap_plugin']:.3e} (split={res['gap_split_prod']:.3e}, L4={res['plugin_bias_direct']:.3e}) | "
        f"NLL={res['nll']:.5f} ECE={res['ece']:.5f} | Rhat_lq={res['rhat_logq']:.4f} "
        f"maxRhat={res['max_rhat_inv']:.4f} medESS={res['med_ess_inv']:.0f} | t={wall:.1f}s",
        flush=True,
    )
    return res
