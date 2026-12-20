"""Minibatch STRIDE (Balanced Block Tracking + Preconditioned OU-Tamed-Langevin) for MovieLens-1M.

Instantiates Appendix H (Sections H.2--H.4: Assumption H.1, Proposition H.2, Theorem H.3,
Corollary H.1) on the locked MovieLens-1M rank-2 Ordinal Probit PMF model:
  1. Exact O(b) collision-free uniform subset sampler via Wrap-Padded Cyclic Permutation Slicing
     (guarantees M_{B_t}^2 = M_{B_t} and E[M_{B_t} | F_{t+1/2}] = (b_tr / n) I_n to machine precision).
  2. Two strictly independent batch streams: kernel batches C_{t, 1..s_it} (independent per particle
     by default) and tracking batch B_t drawn after particle transitions (with `shared_batch_ablation`
     toggle solely for Proposition H.2 ablation).
  3. Preconditioned exact-prior-split OU-Tamed-Langevin transition using the Blended-Fisher metric
     omega = (1 + (lam/n) d_blend)^(-1/2), exact float64-precomputed `-expm1` OU coefficients,
     metric-consistent coordinate taming, and pure unbiased stochastic gradients (default
     `use_map_cv = False`, matching Section H.4 Eq. (504), with optional static/Procrustes MAP CV
     ablation).
  4. Exact O(b_tr) lazy-timestamp Polyak-Ruppert dual averaging over the final third [t_tail, T),
     reproducing the dense tail average to < 1e-13 without any O(n) inner-step vector ops.
  5. Zero-data exact 9D GL(2) x R^5 gauge sweeps between sub-chunks (for D = 2; Moves 3-4 + Haar
     O(D) for general D) with two-level epoch chunking and strict wall-clock timing excluding JIT
     compilation and online evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc

from pro_efp.movielens.certify_v3 import d8_conditional_base, gl2_r5_group_sweep
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.kernels import sample_haar_orthogonal
from pro_efp.movielens.model import INV_SQRT2, INV_SQRT2PI, DeviceEdges, OrdinalParams, PriorSpec
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _apply_gauge_whitened,
    _edge_grad_weight_f64,
    _eval_pred_batch,
    _feature_from_scores,
    _latent_scores_zeta,
    bregman_d_l,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    unwhiten,
    whiten,
)


# ---------------------------------------------------------------------------
# 1. Exact O(b) Wrap-Padded Cyclic Permutation Slicer
# ---------------------------------------------------------------------------


def make_wrap_padded_perm(key: jax.Array, n: int, batch_size: int) -> jnp.ndarray:
    """Build length-(n + batch_size) wrap-padded random permutation on GPU."""
    perm = jr.permutation(key, n).astype(jnp.int32)
    return jnp.concatenate([perm, perm[: int(batch_size)]], axis=0)


def slice_wrap_batch(perm_pad: jnp.ndarray, u: jnp.ndarray, batch_size: int) -> jnp.ndarray:
    """Exact O(b) collision-free contiguous slice starting at u in {0, ..., n - 1}."""
    return jax.lax.dynamic_slice(perm_pad, (u,), (int(batch_size),))


# ---------------------------------------------------------------------------
# 2. Static / O(2)-Procrustes MAP Control Variate Helpers (Optional Ablation)
# ---------------------------------------------------------------------------


class MAPControlVariate(NamedTuple):
    """Precomputed static Phase-0 MAP anchor for optional CV ablations."""

    zeta_map: OrdinalParams       # whitened MAP parameters (p_dtype)
    s_map: jnp.ndarray            # (n,) float32/float64: phi'(m_MAP) / max(phi(m_MAP), z_floor)
    g_map_per_n: OrdinalParams    # (1/n) * sum_e grad_zeta phi_e(zeta_MAP) / z_anc_e (p_dtype)


def build_map_control_variate(
    theta_map: OrdinalParams,
    tr: DeviceEdges,
    prior: PriorSpec,
    z_floor: float = 1e-3,
    dtype: Any = jnp.float64,
) -> MAPControlVariate:
    """Precompute static Phase-0 MAP control variate quantities once (< 0.05 s)."""
    I, J, n = tr.I, tr.J, tr.n
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)
    zeta_map_64 = whiten(theta_map, prior)
    m_map = _latent_scores_zeta(zeta_map_64, tr, prior)
    phi_map = _feature_from_scores(m_map, tr, prior.sigma0, "ordinal")
    z_anc = jnp.maximum(phi_map, float(z_floor))
    s_map_64 = _edge_grad_weight_f64(m_map, 1.0 / z_anc, tr, prior.sigma0, "ordinal")

    inv_n = 1.0 / float(n)
    ga = (sb * inv_n) * jax.ops.segment_sum(s_map_64, tr.i_idx, num_segments=I)
    gb = (sb * inv_n) * jax.ops.segment_sum(s_map_64, tr.j_idx, num_segments=J)
    gU = (g2 * inv_n) * jax.ops.segment_sum(s_map_64[:, None] * zeta_map_64.V[tr.j_idx], tr.i_idx, num_segments=I)
    gV = (g2 * inv_n) * jax.ops.segment_sum(s_map_64[:, None] * zeta_map_64.U[tr.i_idx], tr.j_idx, num_segments=J)
    g_map_64 = OrdinalParams(a=ga, b=gb, U=gU, V=gV)

    return MAPControlVariate(
        zeta_map=jax.tree_util.tree_map(lambda x: x.astype(dtype), zeta_map_64),
        s_map=s_map_64.astype(dtype),
        g_map_per_n=jax.tree_util.tree_map(lambda x: x.astype(dtype), g_map_64),
    )


def _procrustes_o2_matrix(M: jnp.ndarray) -> jnp.ndarray:
    """Exact closed-form nearest orthogonal Q in O(2) maximizing tr(M^T Q) (zero SVD)."""
    m00, m01, m10, m11 = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    # SO(2) branch: Q_+ = [[c, -s], [s, c]], tr(M^T Q_+) = (m00 + m11) c + (m10 - m01) s
    a_pos = m00 + m11
    b_pos = m10 - m01
    n_pos = jnp.hypot(a_pos, b_pos)
    c_pos = jnp.where(n_pos > 0.0, a_pos / jnp.maximum(n_pos, 1e-30), 1.0)
    s_pos = jnp.where(n_pos > 0.0, b_pos / jnp.maximum(n_pos, 1e-30), 0.0)
    Q_pos = jnp.array([[c_pos, -s_pos], [s_pos, c_pos]], dtype=M.dtype)

    # O(2) \ SO(2) branch: Q_- = [[c, s], [s, -c]], tr(M^T Q_-) = (m00 - m11) c + (m10 + m01) s
    a_neg = m00 - m11
    b_neg = m10 + m01
    n_neg = jnp.hypot(a_neg, b_neg)
    c_neg = jnp.where(n_neg > 0.0, a_neg / jnp.maximum(n_neg, 1e-30), 1.0)
    s_neg = jnp.where(n_neg > 0.0, b_neg / jnp.maximum(n_neg, 1e-30), 0.0)
    Q_neg = jnp.array([[c_neg, s_neg], [s_neg, -c_neg]], dtype=M.dtype)

    return jnp.where(n_pos >= n_neg, Q_pos, Q_neg)


# ---------------------------------------------------------------------------
# 3. Single-Batch Unbiased Tilt Gradient & OU-Tamed-Langevin Primitive
# ---------------------------------------------------------------------------


def _ordinal_prob_batch_f64(
    m: jnp.ndarray,
    tlo: jnp.ndarray,
    thi: jnp.ndarray,
    c1: jnp.ndarray,
    c5: jnp.ndarray,
    c15: jnp.ndarray,
    sigma0: float,
) -> jnp.ndarray:
    """Exact branch-safe float64 ordinal probit probabilities on a batch of edges."""
    inv_s0 = 1.0 / float(sigma0)
    u_hi = (thi - m) * inv_s0
    u_lo = (tlo - m) * inv_s0
    flip = ((u_lo > 0.0) & (~c1)) | c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * INV_SQRT2
    arg2 = jnp.where(flip, u_hi, -u_lo) * INV_SQRT2
    e1 = erfc(arg1)
    e2 = jnp.where(c15, 0.0, erfc(arg2))
    return jnp.maximum(0.5 * (e1 - e2), 0.0)


def minibatch_tilt_gradient(
    zeta: OrdinalParams,
    batch_idx: jnp.ndarray,
    z_vec: jnp.ndarray,
    lam_over_n_t: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    z_floor: float = 1e-3,
    map_cv: Optional[MAPControlVariate] = None,
    map_cv_mode: Literal["raw", "procrustes_o2"] = "raw",
    map_cv_alpha: float = 1.0,
    tau_lo_k: Optional[jnp.ndarray] = None,
    tau_hi_k: Optional[jnp.ndarray] = None,
) -> OrdinalParams:
    """Exact unbiased minibatch gradient estimator hat{g}_{z_t}(zeta; C) of nabla_zeta psi_{z_t}(zeta).

    With scale_ker = lam_over_n_t * (n / c) = (lam_abs_t / c), satisfies
      E_C[hat{g}_{z_t}(zeta; C)] == nabla_zeta psi_{z_t}(zeta)
    identically for both `map_cv=None` and `map_cv!=None` (both `raw` and `procrustes_o2`).
    """
    dtype = zeta.a.dtype
    I, J, D = edges.I, edges.J, prior.rank
    n = edges.n
    c = int(batch_idx.shape[0])

    bi = edges.i_idx[batch_idx]
    bj = edges.j_idx[batch_idx]
    tlo = (tau_lo_k if tau_lo_k is not None else edges.tau_lo.astype(dtype))[batch_idx]
    thi = (tau_hi_k if tau_hi_k is not None else edges.tau_hi.astype(dtype))[batch_idx]
    c1 = edges.is_c1[batch_idx]
    c5 = edges.is_c5[batch_idx]

    sb = jnp.asarray(prior.sigma_b, dtype=dtype)
    g2 = jnp.asarray(prior.gamma2, dtype=dtype)
    mu0 = jnp.asarray(edges.mu0, dtype=dtype)
    inv_s0 = jnp.asarray(1.0 / float(prior.sigma0), dtype=dtype)
    c_2pi = jnp.asarray(INV_SQRT2PI, dtype=dtype)
    neg_half = jnp.asarray(-0.5, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    za_e = zeta.a[bi]
    zb_e = zeta.b[bj]
    zU_e = zeta.U[bi]
    zV_e = zeta.V[bj]

    m_e = mu0 + sb * (za_e + zb_e) + g2 * jnp.sum(zU_e * zV_e, axis=-1)
    u_hi = (thi - m_e) * inv_s0
    u_lo = (tlo - m_e) * inv_s0
    phi_hi = jnp.where(c5, zero, c_2pi * jnp.exp(neg_half * u_hi * u_hi))
    phi_lo = jnp.where(c1, zero, c_2pi * jnp.exp(neg_half * u_lo * u_lo))

    z_C = jnp.maximum(z_vec[batch_idx], float(z_floor)).astype(dtype)
    s_C = -(inv_s0 / z_C) * (phi_hi - phi_lo)

    lam_f = jnp.asarray(lam_over_n_t, dtype=dtype)
    scale_ker = lam_f * jnp.asarray(float(n) / float(c), dtype=dtype)

    if map_cv is None:
        w_C = scale_ker * s_C
        ga = jnp.zeros((I,), dtype=dtype).at[bi].add(sb * w_C)
        gb = jnp.zeros((J,), dtype=dtype).at[bj].add(sb * w_C)
        gU = jnp.zeros((I, D), dtype=dtype).at[bi].add((g2 * w_C)[:, None] * zV_e)
        gV = jnp.zeros((J, D), dtype=dtype).at[bj].add((g2 * w_C)[:, None] * zU_e)
        return OrdinalParams(a=ga, b=gb, U=gU, V=gV)

    # Control variate branch: alpha * (lam_abs_t * g_MAP^Q - (lam_abs_t/c) * sum_{e in C} g_e(zeta_MAP^Q))
    alpha = jnp.asarray(map_cv_alpha, dtype=dtype)
    lam_abs_a = lam_f * jnp.asarray(float(n), dtype=dtype) * alpha
    s_map_C = map_cv.s_map[batch_idx]
    w_diff_ab = scale_ker * (s_C - alpha * s_map_C)

    ga = (lam_abs_a * map_cv.g_map_per_n.a).at[bi].add(sb * w_diff_ab)
    gb = (lam_abs_a * map_cv.g_map_per_n.b).at[bj].add(sb * w_diff_ab)

    if map_cv_mode == "procrustes_o2" and D == 2:
        M = map_cv.zeta_map.U.T @ zeta.U + map_cv.zeta_map.V.T @ zeta.V
        Q = _procrustes_o2_matrix(M)
        gU_base = lam_abs_a * (map_cv.g_map_per_n.U @ Q)
        gV_base = lam_abs_a * (map_cv.g_map_per_n.V @ Q)
        zV_anc_e = map_cv.zeta_map.V[bj] @ Q
        zU_anc_e = map_cv.zeta_map.U[bi] @ Q
    else:
        gU_base = lam_abs_a * map_cv.g_map_per_n.U
        gV_base = lam_abs_a * map_cv.g_map_per_n.V
        zV_anc_e = map_cv.zeta_map.V[bj]
        zU_anc_e = map_cv.zeta_map.U[bi]

    w_cur = scale_ker * s_C
    w_anc = (scale_ker * alpha) * s_map_C
    gU = gU_base.at[bi].add(g2 * (w_cur[:, None] * zV_e - w_anc[:, None] * zV_anc_e))
    gV = gV_base.at[bj].add(g2 * (w_cur[:, None] * zU_e - w_anc[:, None] * zU_anc_e))
    return OrdinalParams(a=ga, b=gb, U=gU, V=gV)


class OUPrecomp(NamedTuple):
    """Exact float64-computed OU coefficients and metric arrays cast to particle dtype."""

    om_a: jnp.ndarray
    om_b: jnp.ndarray
    om_u: jnp.ndarray
    om_v: jnp.ndarray
    one_m_rho_a: jnp.ndarray
    one_m_rho_b: jnp.ndarray
    one_m_rho_u: jnp.ndarray
    one_m_rho_v: jnp.ndarray
    noise_a: jnp.ndarray
    noise_b: jnp.ndarray
    noise_u: jnp.ndarray
    noise_v: jnp.ndarray
    tame_coeff: jnp.ndarray  # h / c_tame^2


def build_ou_precomp(omega: BipartiteOmega, h: float, c_tame: float, dtype: Any) -> OUPrecomp:
    """Compute -expm1(-h * omega^2) and sqrt(-expm1(-2 * h * omega^2)) in strict float64."""
    h64 = float(h)
    om_a = np.asarray(omega.a, dtype=np.float64)
    om_b = np.asarray(omega.b, dtype=np.float64)
    om_u = np.asarray(omega.u, dtype=np.float64)
    om_v = np.asarray(omega.v, dtype=np.float64)

    def _coeffs(om: np.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = h64 * (om * om)
        one_m_rho = -np.expm1(-x)
        noise = np.sqrt(np.maximum(-np.expm1(-2.0 * x), 0.0))
        return jnp.asarray(one_m_rho, dtype=dtype), jnp.asarray(noise, dtype=dtype)

    omr_a, ns_a = _coeffs(om_a)
    omr_b, ns_b = _coeffs(om_b)
    omr_u, ns_u = _coeffs(om_u)
    omr_v, ns_v = _coeffs(om_v)
    tame_c = float(h64) / float(c_tame * c_tame) if c_tame > 0.0 else 0.0

    return OUPrecomp(
        om_a=jnp.asarray(om_a, dtype=dtype),
        om_b=jnp.asarray(om_b, dtype=dtype),
        om_u=jnp.asarray(om_u, dtype=dtype),
        om_v=jnp.asarray(om_v, dtype=dtype),
        one_m_rho_a=omr_a,
        one_m_rho_b=omr_b,
        one_m_rho_u=omr_u,
        one_m_rho_v=omr_v,
        noise_a=ns_a,
        noise_b=ns_b,
        noise_u=ns_u,
        noise_v=ns_v,
        tame_coeff=jnp.asarray(tame_c, dtype=dtype),
    )


def ou_tamed_step_one(
    zeta: OrdinalParams,
    g: OrdinalParams,
    ou: OUPrecomp,
    key: jax.Array,
) -> Tuple[OrdinalParams, jnp.ndarray]:
    """Single preconditioned exact-prior-split OU-Tamed-Langevin transition.

    Returns (zeta_new, min_tame_factor) where min_tame_factor in (0, 1] monitors taming activity.
    """
    dtype = zeta.a.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    tc = ou.tame_coeff

    def _tame(gv: jnp.ndarray, om: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        og = om * gv
        inv_den = jax.lax.rsqrt(one + tc * (og * og))
        return gv * inv_den, jnp.min(inv_den)

    gt_a, tf_a = _tame(g.a, ou.om_a)
    gt_b, tf_b = _tame(g.b, ou.om_b)
    gt_u, tf_u = _tame(g.U, ou.om_u[:, None])
    gt_v, tf_v = _tame(g.V, ou.om_v[:, None])
    min_tf = jnp.minimum(jnp.minimum(tf_a, tf_b), jnp.minimum(tf_u, tf_v))

    k1, k2, k3, k4 = jr.split(key, 4)
    a_n = zeta.a + ou.one_m_rho_a * (gt_a - zeta.a) + ou.noise_a * jr.normal(k1, zeta.a.shape, dtype=dtype)
    b_n = zeta.b + ou.one_m_rho_b * (gt_b - zeta.b) + ou.noise_b * jr.normal(k2, zeta.b.shape, dtype=dtype)
    U_n = zeta.U + ou.one_m_rho_u[:, None] * (gt_u - zeta.U) + ou.noise_u[:, None] * jr.normal(k3, zeta.U.shape, dtype=dtype)
    V_n = zeta.V + ou.one_m_rho_v[:, None] * (gt_v - zeta.V) + ou.noise_v[:, None] * jr.normal(k4, zeta.V.shape, dtype=dtype)
    return OrdinalParams(a=a_n, b=b_n, U=U_n, V=V_n), min_tf


class FlatOUPrecomp(NamedTuple):
    """Packed flat (p_theta,) OU coefficients for minimal CUDA kernel launches."""

    om: jnp.ndarray
    one_m_rho: jnp.ndarray
    noise: jnp.ndarray
    tame_coeff: jnp.ndarray


def _pack_params(z: OrdinalParams) -> jnp.ndarray:
    """Pack OrdinalParams (..., I), (..., J), (..., I, D), (..., J, D) into (..., p_theta)."""
    lead = z.a.shape[:-1]
    return jnp.concatenate(
        [z.a, z.b, z.U.reshape(lead + (-1,)), z.V.reshape(lead + (-1,))],
        axis=-1,
    )


def _unpack_params(x: jnp.ndarray, I: int, J: int, D: int) -> OrdinalParams:
    """Unpack (..., p_theta) into OrdinalParams."""
    lead = x.shape[:-1]
    o1 = I
    o2 = o1 + J
    o3 = o2 + I * D
    return OrdinalParams(
        a=x[..., :o1],
        b=x[..., o1:o2],
        U=x[..., o2:o3].reshape(lead + (I, D)),
        V=x[..., o3:].reshape(lead + (J, D)),
    )


def _pack_ou_precomp(ou: OUPrecomp, D: int) -> FlatOUPrecomp:
    om = jnp.concatenate(
        [
            ou.om_a,
            ou.om_b,
            jnp.repeat(ou.om_u, D),
            jnp.repeat(ou.om_v, D),
        ],
        axis=0,
    )
    omr = jnp.concatenate(
        [
            ou.one_m_rho_a,
            ou.one_m_rho_b,
            jnp.repeat(ou.one_m_rho_u, D),
            jnp.repeat(ou.one_m_rho_v, D),
        ],
        axis=0,
    )
    ns = jnp.concatenate(
        [
            ou.noise_a,
            ou.noise_b,
            jnp.repeat(ou.noise_u, D),
            jnp.repeat(ou.noise_v, D),
        ],
        axis=0,
    )
    return FlatOUPrecomp(om=om, one_m_rho=omr, noise=ns, tame_coeff=ou.tame_coeff)


def _minibatch_tilt_grad_flat(
    x: jnp.ndarray,
    batch_idx: jnp.ndarray,
    z_vec: jnp.ndarray,
    lam_over_n_t: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    z_floor: float,
    tau_lo_k: jnp.ndarray,
    tau_hi_k: jnp.ndarray,
    map_cv: Optional[MAPControlVariate] = None,
    map_cv_mode: Literal["raw", "procrustes_o2"] = "raw",
    map_cv_alpha: float = 1.0,
) -> jnp.ndarray:
    """Single-scatter flat (p_theta,) unbiased minibatch gradient estimator."""
    dtype = x.dtype
    I, J, D, n = edges.I, edges.J, prior.rank, edges.n
    p_theta = (I + J) * (1 + D)
    c = int(batch_idx.shape[0])
    o1 = I
    o2 = o1 + J
    o3 = o2 + I * D

    bi = edges.i_idx[batch_idx]
    bj = edges.j_idx[batch_idx]
    tlo = tau_lo_k[batch_idx]
    thi = tau_hi_k[batch_idx]
    c1 = edges.is_c1[batch_idx]
    c5 = edges.is_c5[batch_idx]

    sb = jnp.asarray(prior.sigma_b, dtype=dtype)
    g2 = jnp.asarray(prior.gamma2, dtype=dtype)
    mu0 = jnp.asarray(edges.mu0, dtype=dtype)
    inv_s0 = jnp.asarray(1.0 / float(prior.sigma0), dtype=dtype)
    c_2pi = jnp.asarray(INV_SQRT2PI, dtype=dtype)
    neg_half = jnp.asarray(-0.5, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    U_view = x[o2:o3].reshape(I, D)
    V_view = x[o3:].reshape(J, D)
    za_e = x[bi]
    zb_e = x[o1 + bj]
    zU_e = U_view[bi]
    zV_e = V_view[bj]

    m_e = mu0 + sb * (za_e + zb_e) + g2 * jnp.sum(zU_e * zV_e, axis=-1)
    u_hi = (thi - m_e) * inv_s0
    u_lo = (tlo - m_e) * inv_s0
    phi_hi = jnp.where(c5, zero, c_2pi * jnp.exp(neg_half * u_hi * u_hi))
    phi_lo = jnp.where(c1, zero, c_2pi * jnp.exp(neg_half * u_lo * u_lo))

    z_C = jnp.maximum(z_vec[batch_idx], float(z_floor)).astype(dtype)
    s_C = -(inv_s0 / z_C) * (phi_hi - phi_lo)

    lam_f = jnp.asarray(lam_over_n_t, dtype=dtype)
    scale_ker = lam_f * jnp.asarray(float(n) / float(c), dtype=dtype)

    d_ar = jnp.arange(D, dtype=jnp.int32)
    idx_U = (o2 + bi[:, None] * D + d_ar[None, :]).reshape(-1)
    idx_V = (o3 + bj[:, None] * D + d_ar[None, :]).reshape(-1)
    idx_all = jnp.concatenate([bi, o1 + bj, idx_U, idx_V], axis=0)

    if map_cv is None:
        w_C = scale_ker * s_C
        val_ab = sb * w_C
        val_U = ((g2 * w_C)[:, None] * zV_e).reshape(-1)
        val_V = ((g2 * w_C)[:, None] * zU_e).reshape(-1)
        val_all = jnp.concatenate([val_ab, val_ab, val_U, val_V], axis=0)
        return jnp.zeros((p_theta,), dtype=dtype).at[idx_all].add(val_all)

    alpha = jnp.asarray(map_cv_alpha, dtype=dtype)
    lam_abs_a = lam_f * jnp.asarray(float(n), dtype=dtype) * alpha
    s_map_C = map_cv.s_map[batch_idx]
    w_diff_ab = scale_ker * (s_C - alpha * s_map_C)

    if map_cv_mode == "procrustes_o2" and D == 2:
        M = map_cv.zeta_map.U.T @ U_view + map_cv.zeta_map.V.T @ V_view
        Q = _procrustes_o2_matrix(M)
        gU_base = lam_abs_a * (map_cv.g_map_per_n.U @ Q)
        gV_base = lam_abs_a * (map_cv.g_map_per_n.V @ Q)
        zV_anc_e = map_cv.zeta_map.V[bj] @ Q
        zU_anc_e = map_cv.zeta_map.U[bi] @ Q
    else:
        gU_base = lam_abs_a * map_cv.g_map_per_n.U
        gV_base = lam_abs_a * map_cv.g_map_per_n.V
        zV_anc_e = map_cv.zeta_map.V[bj]
        zU_anc_e = map_cv.zeta_map.U[bi]

    g_base = jnp.concatenate(
        [
            lam_abs_a * map_cv.g_map_per_n.a,
            lam_abs_a * map_cv.g_map_per_n.b,
            gU_base.reshape(-1),
            gV_base.reshape(-1),
        ],
        axis=0,
    )
    w_cur = scale_ker * s_C
    w_anc = (scale_ker * alpha) * s_map_C
    val_ab = sb * w_diff_ab
    val_U = (g2 * (w_cur[:, None] * zV_e - w_anc[:, None] * zV_anc_e)).reshape(-1)
    val_V = (g2 * (w_cur[:, None] * zU_e - w_anc[:, None] * zU_anc_e)).reshape(-1)
    val_all = jnp.concatenate([val_ab, val_ab, val_U, val_V], axis=0)
    return g_base.at[idx_all].add(val_all)


def _ou_tamed_step_flat(
    x: jnp.ndarray,
    g_flat: jnp.ndarray,
    ou_flat: FlatOUPrecomp,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Single fused flat-vector taming + exact-prior-split OU transition."""
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    og = ou_flat.om * g_flat
    inv_den = jax.lax.rsqrt(one + ou_flat.tame_coeff * (og * og))
    gt = g_flat * inv_den
    xi = jr.normal(key, x.shape, dtype=dtype)
    x_new = x + ou_flat.one_m_rho * (gt - x) + ou_flat.noise * xi
    return x_new, jnp.min(inv_den)


# ---------------------------------------------------------------------------
# 4. Zero-Data Gauge Move Wrapper
# ---------------------------------------------------------------------------


def _apply_minibatch_gauge_one(
    zeta: OrdinalParams,
    prior: PriorSpec,
    key: jax.Array,
) -> OrdinalParams:
    """Exact likelihood-invariant zero-data gauge sweep (full 9D GL(2) x R^5 for D=2)."""
    orig_dtype = zeta.a.dtype
    z64 = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64), zeta)
    I, J, D = int(z64.a.shape[0]), int(z64.b.shape[0]), int(z64.U.shape[1])
    if D == 2:
        base = d8_conditional_base(jnp.float64(1.0), jnp.int32(0), None, I, J, D)
        zn = gl2_r5_group_sweep(z64, prior, base, key, isotropic_zero_mean=True, n_scale_mh=6)
    else:
        kg, kr = jr.split(key, 2)
        zn = _apply_gauge_whitened(z64, prior, kg)
        Q = sample_haar_orthogonal(kr, D)
        zn = OrdinalParams(a=zn.a, b=zn.b, U=zn.U @ Q, V=zn.V @ Q)
    return jax.tree_util.tree_map(lambda x: x.astype(orig_dtype), zn)


# ---------------------------------------------------------------------------
# 5. Main Minibatch STRIDE Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinibatchSTRIDEConfig:
    n_particles: int = 16
    lam_over_n: float = 0.18683519977167426
    batch_ker: int = 256
    batch_tr: int = 256
    s_it: int = 2
    n_epochs: int = 120
    ramp_epochs: float = 10.0
    lam_ramp_start: float = 0.20
    gain_a: float = 2.4
    gain_b_ep: float = 8.0
    h_ep: float = 0.35
    c_tame: float = 20.0
    z_floor: float = 1e-3
    z0_n_prior_draws: int = 64
    n_subchunks_per_epoch: int = 12
    do_gauge: bool = True
    use_map_cv: bool = False
    map_cv_mode: Literal["raw", "procrustes_o2"] = "raw"
    map_cv_alpha: float = 1.0
    shared_batch_ablation: bool = False
    independent_particle_batches: bool = True
    fast_f32_particles: bool = True
    eval_milestones: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 45, 60, 80, 100, 120)
    short_window_epochs: int = 10
    checkpoint_epoch: Optional[int] = None
    n_save_tail_draws: int = 0
    seed: int = 0


def _choose_epoch_chunking(m_ep: int, target_subchunks: int) -> Tuple[int, int]:
    """Choose (n_sub, sub_len) so n_sub * sub_len is as close as possible to m_ep."""
    m = max(1, int(m_ep))
    tgt = max(1, min(int(target_subchunks), m))
    # Prefer an exact divisor of m in [max(2, tgt - 4), tgt + 4] when available
    best_div = None
    best_dist = 10**9
    lo = max(2, tgt - 4)
    hi = min(m, tgt + 4)
    for d in range(lo, hi + 1):
        if m % d == 0:
            dist = abs(d - tgt)
            if dist < best_dist:
                best_dist = dist
                best_div = d
    if best_div is not None:
        return best_div, m // best_div
    sub_len = max(1, m // tgt)
    return tgt, sub_len


def _quick_nll_from_probs(P: np.ndarray, y_int: np.ndarray) -> float:
    p_true = P[np.arange(len(y_int)), y_int - 1]
    return float(-np.mean(np.log(np.maximum(p_true, 1e-300))))


def _quick_cov80_cov90_from_probs(P: np.ndarray, y_int: np.ndarray, eval_seed: int = 20261128) -> Tuple[float, float]:
    n = len(y_int)
    y0 = y_int - 1
    ar = np.arange(n)
    P_c = np.maximum(P, 1e-300)
    P_c = P_c / np.sum(P_c, axis=1, keepdims=True)
    F_hat = np.cumsum(P_c, axis=1)
    p_true = P_c[ar, y0]
    F_prev = np.where(y0 > 0, F_hat[ar, np.maximum(y0 - 1, 0)], 0.0)
    rng = np.random.default_rng(int(eval_seed))
    u = np.clip(F_prev + rng.uniform(0.0, 1.0, size=n) * p_true, 0.0, 1.0)
    return float(np.mean((u >= 0.10) & (u <= 0.90))), float(np.mean((u >= 0.05) & (u <= 0.95)))


def _quick_cov80_from_probs(P: np.ndarray, y_int: np.ndarray, eval_seed: int = 20261128) -> float:
    return _quick_cov80_cov90_from_probs(P, y_int, eval_seed=eval_seed)[0]


def _clean_eval_summary(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nll": ev["nll"],
        "nll_pol": ev["nll_polarizing"],
        "nll_con": ev["nll_consensus"],
        "rps": ev["rps"],
        "rps_pol": ev["rps_polarizing"],
        "rps_con": ev["rps_consensus"],
        "brier": ev["brier"],
        "acc": ev["acc"],
        "rmse": ev["rmse"],
        "ece_rpit": ev["pit_all"]["ece_rpit"],
        "ece_rpit_pol": ev["pit_polarizing"]["ece_rpit"],
        "ece_rpit_con": ev["pit_consensus"]["ece_rpit"],
        "cov50_all": ev["pit_all"]["cov50"],
        "cov80_all": ev["pit_all"]["cov80"],
        "cov80_pol": ev["pit_polarizing"]["cov80"],
        "cov80_con": ev["pit_consensus"]["cov80"],
        "cov90_all": ev["pit_all"].get("cov90", float("nan")),
        "cov90_pol": ev["pit_polarizing"].get("cov90", float("nan")),
        "cov90_con": ev["pit_consensus"].get("cov90", float("nan")),
        "ece_ge4": ev["ece_ge4"],
        "ece_pmax": ev["ece_pmax"],
        "sr_pmax_top20": ev["tail_pmax"]["top20"]["surprise_ratio"],
        "sr_pmax_top30": ev["tail_pmax"]["top30"]["surprise_ratio"],
        "sr_ge4_top20": ev["tail_ge4"]["top20"]["surprise_ratio"],
        "sr_ge4_top30": ev["tail_ge4"]["top30"]["surprise_ratio"],
        "n_gt_5_nats": ev["n_gt_5_nats"],
        "n_gt_8_nats": ev["n_gt_8_nats"],
        "n_gt_10_nats": ev["n_gt_10_nats"],
        "max_nll": ev["max_nll"],
        "p999_nll": ev["p999_nll"],
    }


def run_minibatch_stride(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: MinibatchSTRIDEConfig,
    theta_map: Optional[OrdinalParams] = None,
    z_ref_full: Optional[np.ndarray] = None,
    label: str = "MB-STRIDE",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run Minibatch STRIDE on MovieLens-1M (or synthetic MovieLensDataset).

    Timing excludes one-time JIT warmup and all online/offline held-out evaluations.
    """
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D, n = ds.I, ds.J, prior.rank, ds.n_train
    N = int(config.n_particles)
    c = int(config.batch_ker)
    b_tr = int(config.batch_tr)
    s_it = int(config.s_it)
    E_tr = int(config.n_epochs)
    if config.shared_batch_ablation and c != b_tr:
        raise ValueError(f"shared_batch_ablation=True requires batch_ker == batch_tr (got {c} vs {b_tr})")
    if 2 * c > n or 2 * b_tr > n:
        raise ValueError(f"Wrap-padded sampler requires 2*batch_size <= n (got c={c}, b_tr={b_tr}, n={n})")
    if config.use_map_cv and theta_map is None:
        raise ValueError("theta_map must be provided when use_map_cv=True")

    p_dtype = jnp.float32 if config.fast_f32_particles else jnp.float64
    f_tr = float(b_tr) / float(n)
    f_ker = float(c) / float(n)
    m_ep_raw = max(1, n // b_tr)
    n_sub, sub_len = _choose_epoch_chunking(m_ep_raw, config.n_subchunks_per_epoch)
    m_ep_eff = n_sub * sub_len
    T = E_tr * m_ep_eff
    t_tail = int((2 * T) // 3)
    tail_start_ep = int((2 * E_tr) // 3)
    ckpt_ep = int(config.checkpoint_epoch) if (config.checkpoint_epoch is not None and 0 < int(config.checkpoint_epoch) < E_tr) else None
    has_ckpt = ckpt_ep is not None
    T_ckpt = (ckpt_ep * m_ep_eff) if has_ckpt else 0
    t_ckpt_tail = int((2 * T_ckpt) // 3) if has_ckpt else 0
    ckpt_tail_start_ep = int((2 * ckpt_ep) // 3) if has_ckpt else E_tr + 1
    t_ramp = max(1.0, float(config.ramp_epochs) / f_tr)

    h_step = float(config.h_ep) * f_ker
    lam_target = float(config.lam_over_n)
    lam_start_frac = float(config.lam_ramp_start)
    gain_a = float(config.gain_a)
    gain_b_ep = float(config.gain_b_ep)
    z_floor = float(config.z_floor)

    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_target))
    ou = build_ou_precomp(om1, h_step, float(config.c_tame), p_dtype)
    ou_flat = _pack_ou_precomp(ou, D)

    tau_lo_k = tr.tau_lo.astype(p_dtype)
    tau_hi_k = tr.tau_hi.astype(p_dtype)

    map_cv: Optional[MAPControlVariate] = None
    if config.use_map_cv:
        assert theta_map is not None
        map_cv = build_map_control_variate(theta_map, tr, prior, z_floor=z_floor, dtype=p_dtype)

    # Strict apples-to-apples prior-64 z_0 initialization and N(0, I) particle initialization
    key = jr.key(710_000 + int(config.seed) * 131 + N * 29 + c * 3 + b_tr)
    key, k_z0, k_init, k_warm = jr.split(key, 4)

    @jax.jit
    def _prior_z0(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            z1 = sample_std_normal_params(jr.fold_in(k_in, idx), I, J, D)
            m1 = _latent_scores_zeta(z1, tr, prior)
            return acc + _feature_from_scores(m1, tr, prior.sigma0, "ordinal"), None

        s, _ = jax.lax.scan(body, jnp.zeros((n,), dtype=jnp.float64), jnp.arange(config.z0_n_prior_draws))
        return jnp.maximum(s / float(config.z0_n_prior_draws), z_floor)

    z0 = _prior_z0(k_z0)
    bank0_64 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    bank0_flat = _pack_params(jax.tree_util.tree_map(lambda x: x.astype(p_dtype), bank0_64))  # (N, p_theta)

    class _MBState(NamedTuple):
        x: jnp.ndarray         # (N, p_theta) in p_dtype
        z_pair: jnp.ndarray    # (n, 2) float64: [:, 0] = z, [:, 1] = z_acc
        last_t: jnp.ndarray    # (n,) int32
        z_ckpt_acc: jnp.ndarray  # (n,) float64 if has_ckpt else (1,)
        last_t_ckpt: jnp.ndarray # (n,) int32 if has_ckpt else (1,)
        step_t: jnp.ndarray    # () int32

    use_indep_C = bool(config.independent_particle_batches) and (not config.shared_batch_ablation)
    sb64, g2_64, mu0_64 = float(prior.sigma_b), float(prior.gamma2), float(tr.mu0)
    o1, o2, o3 = I, I + J, I + J + I * D

    def _eval_mu_batch_f64(x_bank: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        bi = tr.i_idx[B]
        bj = tr.j_idx[B]
        tlo = tr.tau_lo[B]
        thi = tr.tau_hi[B]
        c1 = tr.is_c1[B]
        c5 = tr.is_c5[B]
        c15 = tr.is_c15[B]

        def _one_p(x1: jnp.ndarray) -> jnp.ndarray:
            za = x1[bi].astype(jnp.float64)
            zb = x1[o1 + bj].astype(jnp.float64)
            zU = x1[o2:o3].reshape(I, D)[bi].astype(jnp.float64)
            zV = x1[o3:].reshape(J, D)[bj].astype(jnp.float64)
            m = mu0_64 + sb64 * (za + zb) + g2_64 * jnp.sum(zU * zV, axis=-1)
            return _ordinal_prob_batch_f64(m, tlo, thi, c1, c5, c15, prior.sigma0)

        phis = jax.vmap(_one_p)(x_bank)  # (N, b_tr) float64
        return jnp.mean(phis, axis=0)

    def _outer_step(st: _MBState, perm_C_pad: jnp.ndarray, perm_B_pad: jnp.ndarray, k_step: jax.Array):
        t = st.step_t
        t_f = t.astype(jnp.float64)
        frac = jnp.minimum(1.0, t_f / t_ramp)
        lam_over_n_t = lam_target * (lam_start_frac + (1.0 - lam_start_frac) * frac)
        z_vec = st.z_pair[:, 0]

        k_ker, k_tr = jr.split(k_step, 2)
        ks_inner = jr.split(k_ker, s_it)

        def _inner_body(carry, k_r):
            xc, min_tf_c = carry
            k_u, k_n = jr.split(k_r, 2)
            ks_n = jr.split(k_n, N)
            if use_indep_C:
                us = jr.randint(k_u, (N,), 0, n, dtype=jnp.int32)

                def _step_p(x1, u1, kn1):
                    C1 = slice_wrap_batch(perm_C_pad, u1, c)
                    g1 = _minibatch_tilt_grad_flat(
                        x1, C1, z_vec, lam_over_n_t, tr, prior,
                        z_floor=z_floor, tau_lo_k=tau_lo_k, tau_hi_k=tau_hi_k,
                        map_cv=map_cv, map_cv_mode=config.map_cv_mode, map_cv_alpha=config.map_cv_alpha,
                    )
                    return _ou_tamed_step_flat(x1, g1, ou_flat, kn1)

                xn, tfs = jax.vmap(_step_p)(xc, us, ks_n)
                u_last = us[0]
            else:
                u_sh = jr.randint(k_u, (), 0, n, dtype=jnp.int32)
                C_sh = slice_wrap_batch(perm_C_pad, u_sh, c)

                def _step_p_sh(x1, kn1):
                    g1 = _minibatch_tilt_grad_flat(
                        x1, C_sh, z_vec, lam_over_n_t, tr, prior,
                        z_floor=z_floor, tau_lo_k=tau_lo_k, tau_hi_k=tau_hi_k,
                        map_cv=map_cv, map_cv_mode=config.map_cv_mode, map_cv_alpha=config.map_cv_alpha,
                    )
                    return _ou_tamed_step_flat(x1, g1, ou_flat, kn1)

                xn, tfs = jax.vmap(_step_p_sh)(xc, ks_n)
                u_last = u_sh
            return (xn, jnp.minimum(min_tf_c, jnp.min(tfs))), u_last

        (x_next, min_tf), u_lasts = jax.lax.scan(
            _inner_body, (st.x, jnp.asarray(1.0, dtype=p_dtype)), ks_inner
        )

        # Tracking batch B_t drawn strictly AFTER x_next is computed (independent unless shared ablation)
        if config.shared_batch_ablation:
            B = slice_wrap_batch(perm_C_pad, u_lasts[-1], b_tr)
        else:
            u_B = jr.randint(k_tr, (), 0, n, dtype=jnp.int32)
            B = slice_wrap_batch(perm_B_pad, u_B, b_tr)

        mu_hat_B = _eval_mu_batch_f64(x_next, B)

        # Exact O(b_tr) Lazy Timestamp Polyak-Ruppert + convex tracking update in one packed (n, 2) scatter!
        zp_B = st.z_pair[B]
        z_B = zp_B[:, 0]
        z_acc_B = zp_B[:, 1]
        last_B = st.last_t[B]
        dt = jnp.maximum(jnp.int32(0), t - last_B).astype(jnp.float64)
        z_acc_B_n = z_acc_B + dt * z_B

        k_ep = t_f * f_tr
        gamma_t = jnp.minimum(0.5, gain_a / (k_ep + gain_b_ep))
        z_B_n = (1.0 - gamma_t) * z_B + gamma_t * mu_hat_B

        z_pair_n = st.z_pair.at[B].set(jnp.stack([z_B_n, z_acc_B_n], axis=-1))
        last_t_n = st.last_t.at[B].set(jnp.maximum(last_B, t))

        if has_ckpt:
            in_ckpt_range = t < jnp.int32(T_ckpt)
            last_cB = st.last_t_ckpt[B]
            dt_c = jnp.where(in_ckpt_range, jnp.maximum(jnp.int32(0), t - last_cB), jnp.int32(0)).astype(jnp.float64)
            zc_acc_n = st.z_ckpt_acc.at[B].add(dt_c * z_B)
            last_c_n = st.last_t_ckpt.at[B].set(jnp.where(in_ckpt_range, jnp.maximum(last_cB, t), last_cB))
        else:
            zc_acc_n = st.z_ckpt_acc
            last_c_n = st.last_t_ckpt

        st_n = _MBState(
            x=x_next, z_pair=z_pair_n, last_t=last_t_n,
            z_ckpt_acc=zc_acc_n, last_t_ckpt=last_c_n,
            step_t=t + jnp.int32(1),
        )
        return st_n, min_tf

    @partial(jax.jit, static_argnames=("n_chunks_run",))
    def run_subchunks(
        st0: _MBState,
        perm_C_pad: jnp.ndarray,
        perm_B_pad: jnp.ndarray,
        rng_k: jax.Array,
        n_chunks_run: int,
    ) -> Tuple[_MBState, jnp.ndarray]:
        ks_sub = jr.split(rng_k, n_chunks_run)

        def _sub_body(st_c: _MBState, k_sub: jax.Array):
            k_scan, k_g = jr.split(k_sub, 2)
            ks_steps = jr.split(k_scan, sub_len)
            st_mid, tfs = jax.lax.scan(
                lambda s, ks: _outer_step(s, perm_C_pad, perm_B_pad, ks), st_c, ks_steps
            )
            if config.do_gauge:
                ks_gp = jr.split(k_g, N)
                bk_mid = _unpack_params(st_mid.x, I, J, D)
                bk_g = jax.vmap(lambda z1, kg1: _apply_minibatch_gauge_one(z1, prior, kg1))(bk_mid, ks_gp)
                st_out = st_mid._replace(x=_pack_params(bk_g))
            else:
                st_out = st_mid
            return st_out, jnp.min(tfs)

        st_f, sub_tfs = jax.lax.scan(_sub_body, st0, ks_sub)
        return st_f, jnp.min(sub_tfs)

    @jax.jit
    def _eval_bank_preds(x_bank: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        bk64 = _unpack_params(x_bank.astype(jnp.float64), I, J, D)
        pv, _ = _eval_pred_batch(bk64, va, prior, "ordinal")
        pt, _ = _eval_pred_batch(bk64, te, prior, "ordinal")
        return pv, pt

    @jax.jit
    def _make_epoch_perms(k_ep: jax.Array) -> Tuple[jnp.ndarray, jnp.ndarray]:
        kc, kb = jr.split(k_ep, 2)
        return make_wrap_padded_perm(kc, n, c), make_wrap_padded_perm(kb, n, b_tr)

    # Split each epoch into two halves so tail runs collect 2 ensemble snapshots per epoch
    n_sub_h1 = max(1, n_sub // 2)
    n_sub_h2 = n_sub - n_sub_h1

    init_state = _MBState(
        x=bank0_flat,
        z_pair=jnp.stack([z0, jnp.zeros((n,), dtype=jnp.float64)], axis=-1),
        last_t=jnp.full((n,), t_tail, dtype=jnp.int32),
        z_ckpt_acc=jnp.zeros((n,), dtype=jnp.float64) if has_ckpt else jnp.zeros((1,), dtype=jnp.float64),
        last_t_ckpt=jnp.full((n,), t_ckpt_tail, dtype=jnp.int32) if has_ckpt else jnp.zeros((1,), dtype=jnp.int32),
        step_t=jnp.int32(0),
    )

    # Warmup-compile ALL JIT shapes BEFORE wall clock starts
    t_jit0 = time.perf_counter()
    kw_p, kw_1, kw_2 = jr.split(k_warm, 3)
    pC_w, pB_w = _make_epoch_perms(kw_p)
    st_w, tf_w = run_subchunks(init_state, pC_w, pB_w, kw_1, n_sub_h1)
    jax.block_until_ready(tf_w)
    if n_sub_h2 > 0 and n_sub_h2 != n_sub_h1:
        _, tf_w2 = run_subchunks(st_w, pC_w, pB_w, kw_2, n_sub_h2)
        jax.block_until_ready(tf_w2)
    pv_w, pt_w = _eval_bank_preds(bank0_flat)
    jax.block_until_ready(pt_w)
    jit_seconds = float(time.perf_counter() - t_jit0)

    # Production training loop (wall clock measures ONLY perm + GPU training scan!)
    from collections import deque

    state = init_state
    train_wall = 0.0
    P_val_tail_sum = np.zeros((va.n, 5), dtype=np.float64)
    P_test_tail_sum = np.zeros((te.n, 5), dtype=np.float64)
    tail_snap_cnt = 0
    # Short-window ensemble (last short_window_epochs epochs = 2 snaps/epoch)
    sw_snaps_cap = max(1, 2 * int(config.short_window_epochs))
    short_val_ring: deque = deque(maxlen=sw_snaps_cap)
    short_test_ring: deque = deque(maxlen=sw_snaps_cap)
    # Optional checkpoint tail accumulator
    P_val_ckpt_sum = np.zeros((va.n, 5), dtype=np.float64) if has_ckpt else None
    P_test_ckpt_sum = np.zeros((te.n, 5), dtype=np.float64) if has_ckpt else None
    ckpt_snap_cnt = 0
    checkpoint_out: Optional[Dict[str, Any]] = None
    # Optional thinned tail draws
    n_save_draws = max(0, int(config.n_save_tail_draws))
    saved_a: List[np.ndarray] = []
    saved_b: List[np.ndarray] = []
    saved_U: List[np.ndarray] = []
    saved_V: List[np.ndarray] = []
    saved_ep: List[np.ndarray] = []
    saved_pid: List[np.ndarray] = []
    if n_save_draws > 0:
        tail_eps = list(range(tail_start_ep, E_tr))
        n_snaps_need = min(len(tail_eps), max(1, math.ceil(n_save_draws / max(1, N))))
        draw_save_eps = set(int(tail_eps[i]) for i in np.linspace(0, len(tail_eps) - 1, n_snaps_need, dtype=int))
    else:
        draw_save_eps = set()

    min_tame_overall = 1.0
    milestones = set(int(e) for e in config.eval_milestones) | {E_tr}
    if has_ckpt and ckpt_ep is not None:
        milestones.add(ckpt_ep)
    trace: List[Dict[str, Any]] = []

    passes_per_outer = (float(s_it * c) + float(b_tr)) / float(n)
    short_start_ep = max(0, E_tr - int(config.short_window_epochs))
    ckpt_short_start_ep = max(0, (ckpt_ep - int(config.short_window_epochs))) if (has_ckpt and ckpt_ep is not None) else E_tr + 1

    for ep in range(E_tr):
        key, k_ep_p, k_h1, k_h2 = jr.split(key, 4)

        t_s0 = time.perf_counter()
        pC, pB = _make_epoch_perms(k_ep_p)
        state, tf1 = run_subchunks(state, pC, pB, k_h1, n_sub_h1)
        jax.block_until_ready(tf1)
        train_wall += time.perf_counter() - t_s0
        min_tame_overall = min(min_tame_overall, float(tf1))

        in_tail_ep = ep >= tail_start_ep
        in_ckpt_tail = has_ckpt and (ckpt_tail_start_ep <= ep < ckpt_ep)
        in_short_any = (ep >= short_start_ep) or (has_ckpt and ckpt_short_start_ep <= ep < ckpt_ep)
        if in_tail_ep or in_ckpt_tail or in_short_any:
            pv_s, pt_s = _eval_bank_preds(state.x)
            pv_np, pt_np = np.asarray(pv_s, dtype=np.float64), np.asarray(pt_s, dtype=np.float64)
            if in_tail_ep:
                P_val_tail_sum += pv_np
                P_test_tail_sum += pt_np
                tail_snap_cnt += 1
            if in_ckpt_tail and P_val_ckpt_sum is not None and P_test_ckpt_sum is not None:
                P_val_ckpt_sum += pv_np
                P_test_ckpt_sum += pt_np
                ckpt_snap_cnt += 1
            if in_short_any:
                short_val_ring.append(pv_np)
                short_test_ring.append(pt_np)

        if n_sub_h2 > 0:
            t_s1 = time.perf_counter()
            state, tf2 = run_subchunks(state, pC, pB, k_h2, n_sub_h2)
            jax.block_until_ready(tf2)
            train_wall += time.perf_counter() - t_s1
            min_tame_overall = min(min_tame_overall, float(tf2))

            if in_tail_ep or in_ckpt_tail or in_short_any:
                pv_s, pt_s = _eval_bank_preds(state.x)
                pv_np, pt_np = np.asarray(pv_s, dtype=np.float64), np.asarray(pt_s, dtype=np.float64)
                if in_tail_ep:
                    P_val_tail_sum += pv_np
                    P_test_tail_sum += pt_np
                    tail_snap_cnt += 1
                if in_ckpt_tail and P_val_ckpt_sum is not None and P_test_ckpt_sum is not None:
                    P_val_ckpt_sum += pv_np
                    P_test_ckpt_sum += pt_np
                    ckpt_snap_cnt += 1
                if in_short_any:
                    short_val_ring.append(pv_np)
                    short_test_ring.append(pt_np)

        ep1 = ep + 1
        if ep in draw_save_eps:
            bk_d = unwhiten(_unpack_params(state.x.astype(jnp.float64), I, J, D), prior)
            saved_a.append(np.asarray(bk_d.a, dtype=np.float32))
            saved_b.append(np.asarray(bk_d.b, dtype=np.float32))
            saved_U.append(np.asarray(bk_d.U, dtype=np.float32))
            saved_V.append(np.asarray(bk_d.V, dtype=np.float32))
            saved_ep.append(np.full((N,), ep1, dtype=np.int64))
            saved_pid.append(np.arange(N, dtype=np.int64))

        if has_ckpt and ckpt_ep is not None and ep1 == ckpt_ep:
            zp_c = np.asarray(state.z_pair[:, 0], dtype=np.float64)
            zc_acc_np = np.asarray(state.z_ckpt_acc, dtype=np.float64)
            lt_c_np = np.asarray(state.last_t_ckpt, dtype=np.int32)
            T_c_cur = int(state.step_t)
            z_bar_c = (zc_acc_np + (T_c_cur - lt_c_np).astype(np.float64) * zp_c) / float(max(1, T_c_cur - t_ckpt_tail))
            pv_c_inst, pt_c_inst = _eval_bank_preds(state.x)
            pv_c_last = np.asarray(pv_c_inst, dtype=np.float64)
            pt_c_last = np.asarray(pt_c_inst, dtype=np.float64)
            pv_c_tail = (P_val_ckpt_sum / float(ckpt_snap_cnt)) if (ckpt_snap_cnt > 0 and P_val_ckpt_sum is not None) else pv_c_last
            pt_c_tail = (P_test_ckpt_sum / float(ckpt_snap_cnt)) if (ckpt_snap_cnt > 0 and P_test_ckpt_sum is not None) else pt_c_last
            pt_c_short = np.mean(list(short_test_ring), axis=0) if len(short_test_ring) > 0 else pt_c_last
            val_ev_c = _clean_eval_summary(evaluate_predictions(pv_c_tail, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            test_ev_c = _clean_eval_summary(evaluate_predictions(pt_c_tail, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            bk_c_th = unwhiten(_unpack_params(state.x.astype(jnp.float64), I, J, D), prior)
            checkpoint_out = {
                "epoch": ep1,
                "step": T_c_cur,
                "data_passes": float(T_c_cur) * passes_per_outer,
                "wall_seconds": float(train_wall),
                "val_nll": val_ev_c["nll"],
                "test_nll": test_ev_c["nll"],
                "val_eval": val_ev_c,
                "test_eval": test_ev_c,
                "drift_dl": float(bregman_d_l(zp_c, z_bar_c, z_floor=1e-12)),
                "z_bar": z_bar_c,
                "z_final": zp_c.copy(),
                "P_val": pv_c_tail,
                "P_test": pt_c_tail,
                "P_test_short": pt_c_short,
                "P_test_last": pt_c_last,
                "final_bank": (
                    np.asarray(bk_c_th.a, dtype=np.float64),
                    np.asarray(bk_c_th.b, dtype=np.float64),
                    np.asarray(bk_c_th.U, dtype=np.float64),
                    np.asarray(bk_c_th.V, dtype=np.float64),
                ),
            }

        if ep1 in milestones:
            # Evaluation excluded from `train_wall`
            if in_tail_ep and tail_snap_cnt > 0:
                pv_cur = P_val_tail_sum / float(tail_snap_cnt)
                pt_cur = P_test_tail_sum / float(tail_snap_cnt)
                pv_inst_j, pt_inst_j = _eval_bank_preds(state.x)
                pv_inst = np.asarray(pv_inst_j, dtype=np.float64)
                pt_inst = np.asarray(pt_inst_j, dtype=np.float64)
                val_nll_cur = _quick_nll_from_probs(pv_cur, ds.val_y)
                test_nll_cur = _quick_nll_from_probs(pt_cur, ds.test_y)
                cov80_cur, cov90_cur = _quick_cov80_cov90_from_probs(pt_cur, ds.test_y)
                val_nll_inst = _quick_nll_from_probs(pv_inst, ds.val_y)
                test_nll_inst = _quick_nll_from_probs(pt_inst, ds.test_y)
            else:
                pv_inst_j, pt_inst_j = _eval_bank_preds(state.x)
                pv_inst = np.asarray(pv_inst_j, dtype=np.float64)
                pt_inst = np.asarray(pt_inst_j, dtype=np.float64)
                val_nll_inst = _quick_nll_from_probs(pv_inst, ds.val_y)
                test_nll_inst = _quick_nll_from_probs(pt_inst, ds.test_y)
                val_nll_cur = val_nll_inst
                test_nll_cur = test_nll_inst
                cov80_cur, cov90_cur = _quick_cov80_cov90_from_probs(pt_inst, ds.test_y)

            cur_step = int(state.step_t)
            row = {
                "epoch": ep1,
                "tracking_epochs_exact": float(cur_step) * f_tr,
                "step": cur_step,
                "data_passes": float(cur_step) * passes_per_outer,
                "wall_seconds": float(train_wall),
                "val_nll": val_nll_cur,
                "test_nll": test_nll_cur,
                "val_nll_inst": val_nll_inst,
                "test_nll_inst": test_nll_inst,
                "cov80_all": cov80_cur,
                "cov90_all": cov90_cur,
                "in_tail": bool(in_tail_ep),
            }
            trace.append(row)
            if verbose and (ep1 in (1, 8, 24, 60, 80, 120, 180, 240, 300) or ep1 == E_tr):
                print(
                    f"  [{label}] ep={ep1:3d}/{E_tr} passes={row['data_passes']:6.1f} "
                    f"val={val_nll_cur:.5f} test={test_nll_cur:.5f} cov80={cov80_cur:.4f} cov90={cov90_cur:.4f} "
                    f"min_tf={min_tame_overall:.3f} | wall={train_wall:.2f}s",
                    flush=True,
                )

    # Single O(n) final flush of Lazy Polyak-Ruppert dual average!
    z_pair_np = np.asarray(state.z_pair, dtype=np.float64)
    z_final = z_pair_np[:, 0]
    z_acc_np = z_pair_np[:, 1]
    last_t_np = np.asarray(state.last_t, dtype=np.int32)
    T_final = int(state.step_t)
    dt_final = (T_final - last_t_np).astype(np.float64)
    z_bar = (z_acc_np + dt_final * z_final) / float(max(1, T_final - t_tail))

    pv_f, pt_f = _eval_bank_preds(state.x)
    P_val_last = np.asarray(pv_f, dtype=np.float64)
    P_test_last = np.asarray(pt_f, dtype=np.float64)
    if tail_snap_cnt > 0:
        P_val = P_val_tail_sum / float(tail_snap_cnt)
        P_test = P_test_tail_sum / float(tail_snap_cnt)
    else:
        P_val = P_val_last
        P_test = P_test_last
    P_val_short = np.mean(list(short_val_ring), axis=0) if len(short_val_ring) > 0 else P_val_last
    P_test_short = np.mean(list(short_test_ring), axis=0) if len(short_test_ring) > 0 else P_test_last

    val_ev_raw = evaluate_predictions(P_val, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    test_ev_raw = evaluate_predictions(P_test, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    val_ev = _clean_eval_summary(val_ev_raw)
    test_ev = _clean_eval_summary(test_ev_raw)

    drift_dl = float(bregman_d_l(z_final, z_bar, z_floor=1e-12))
    dl_vs_full = float(bregman_d_l(z_bar, z_ref_full, z_floor=1e-12)) if z_ref_full is not None else float("nan")
    dl_final_vs_full = float(bregman_d_l(z_final, z_ref_full, z_floor=1e-12)) if z_ref_full is not None else float("nan")

    bk64 = _unpack_params(state.x.astype(jnp.float64), I, J, D)
    bk_th = unwhiten(bk64, prior)
    max_abs_zeta = float(jnp.max(jnp.abs(state.x)))

    if verbose:
        dl_str = f" D_L(mb,full)={dl_vs_full:.5f}" if math.isfinite(dl_vs_full) else ""
        print(
            f"[{label}] DONE | N={N} c={c} b_tr={b_tr} s_it={s_it} h_ep={config.h_ep:.3f} "
            f"cv={config.use_map_cv}({config.map_cv_mode}) | "
            f"val={val_ev['nll']:.5f} test={test_ev['nll']:.5f} rps={test_ev['rps']:.5f} "
            f"cov80={test_ev['cov80_all']:.4f} ece={test_ev['ece_rpit']:.5f} | "
            f"drift={drift_dl:.2e}{dl_str} | wall={train_wall:.2f}s (jit={jit_seconds:.1f}s)",
            flush=True,
        )

    return {
        "method": label,
        "config": {
            "n_particles": N,
            "lam_over_n": lam_target,
            "batch_ker": c,
            "batch_tr": b_tr,
            "s_it": s_it,
            "n_epochs": E_tr,
            "ramp_epochs": float(config.ramp_epochs),
            "lam_ramp_start": lam_start_frac,
            "gain_a": gain_a,
            "gain_b_ep": gain_b_ep,
            "h_ep": float(config.h_ep),
            "h_step": h_step,
            "c_tame": float(config.c_tame),
            "z_floor": z_floor,
            "n_subchunks": n_sub,
            "sub_len": sub_len,
            "T_outer": T_final,
            "t_tail": t_tail,
            "do_gauge": bool(config.do_gauge),
            "use_map_cv": bool(config.use_map_cv),
            "map_cv_mode": config.map_cv_mode,
            "map_cv_alpha": float(config.map_cv_alpha),
            "shared_batch_ablation": bool(config.shared_batch_ablation),
            "independent_particle_batches": bool(use_indep_C),
            "fast_f32_particles": bool(config.fast_f32_particles),
            "seed": int(config.seed),
        },
        "total_data_passes": float(T_final) * passes_per_outer,
        "tracking_epochs_exact": float(T_final) * f_tr,
        "wall_seconds": float(train_wall),
        "jit_seconds": jit_seconds,
        "tail_snapshots": tail_snap_cnt,
        "val_nll": val_ev["nll"],
        "test_nll": test_ev["nll"],
        "val_eval": val_ev,
        "test_eval": test_ev,
        "drift_dl": drift_dl,
        "dl_vs_full": dl_vs_full,
        "dl_final_vs_full": dl_final_vs_full,
        "min_z_bar": float(np.min(z_bar)),
        "n_floored_zbar": int(np.sum(z_bar <= z_floor)),
        "min_tame_factor": float(min_tame_overall),
        "max_abs_zeta": max_abs_zeta,
        "trace": trace,
        "z_bar": z_bar,
        "z_final": z_final,
        "P_val": P_val,
        "P_test": P_test,
        "P_val_short": P_val_short,
        "P_test_short": P_test_short,
        "P_val_last": P_val_last,
        "P_test_last": P_test_last,
        "checkpoint": checkpoint_out,
        "saved_draws": (
            {
                "a": np.concatenate(saved_a, axis=0),
                "b": np.concatenate(saved_b, axis=0),
                "U": np.concatenate(saved_U, axis=0),
                "V": np.concatenate(saved_V, axis=0),
                "epoch_id": np.concatenate(saved_ep, axis=0),
                "particle_id": np.concatenate(saved_pid, axis=0),
            }
            if (n_save_draws > 0 and saved_a) else None
        ),
        "final_bank": (
            np.asarray(bk_th.a, dtype=np.float64),
            np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64),
            np.asarray(bk_th.V, dtype=np.float64),
        ),
    }
