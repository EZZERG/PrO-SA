"""Upgraded Full-Batch STRIDE-v3, Rao-Blackwellized K5/K2b Kernels, Phase-D Woodbury-Newton Polish,
and Zero-Extra-Cost Polyak-Averaged Tilt Mixture Evaluation for MovieLens-1M.

Built directly on top of the verified IEEE float64 zero-padding sorted-edge primitives in
`certify_v3_fast.py` and `certify_v3.py` without modifying any existing training solvers or certifiers.

Key upgrades:
  1. Dynamic-z_t SortedBipartiteData operating natively in user-sorted order (zero scatter/gather overhead).
  2. Composite exact Q_{z_t}-invariant transition:
       K1 (sorted-edge inf-GHMC with O(2)-invariant empirical variance adaptation for BOTH biases & factors)
       + K3 (zero-data 9D GL(2) x R^5 exact gauge sweep every step)
       + K4 (exact joint-amplitude scaling)
       + K5 (exact per-node D_16 32-orientation circular orbit Gibbs with Rao-Blackwellized edge expectations)
       + K2b (100% MAP-free 1D random-direction line DA-iSIR with Rao-Blackwellized edge expectations).
  3. Intra-step averaging across s_it inner transitions + sublinear Ruppert-Polyak dual decay
     alpha_t = c * (t + b)^(-beta) (beta in [0.55, 0.70]) + earlier Phase-B freeze + longer stationary tail
     exporting z_bar, z_bar_lin, 6 contiguous tail sub-block averages z_subblocks, and final_bank.
  4. Optional Phase-D frozen-dual macro-step polish via Damped Woodbury-Newton + zero-cost IS dual-ascent
     line search.
  5. Exact non-adaptive Bidirectional SMCv3 evaluator for the Polyak-averaged tilt mixture
     Q_bar_tilt = (1/L) sum_{l=1}^L Q_{z_l} with exact Jensen-improved primal-dual suboptimality bound.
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

from pro_efp.movielens.certify_v3 import (
    D8Reference,
    SMCv3Config,
    _D_L,
    _bisect_next_tau,
    _clean_eval_scalars,
    _eval_fixed_tau_step,
    _logsumexp_np,
    _make_probe_and_pred_fns,
    _systematic_resample_k_np,
    d8_conditional_base,
    d8_log_components,
    d8_sample_ref,
    gl2_r5_group_sweep,
    omega_from_d_blend_v3,
)
from pro_efp.movielens.certify_v3_fast import (
    D16_MATS,
    SortedBipartiteData,
    _prob_f32_2d,
    _prob_f64,
    build_sorted_bipartite_data,
    fast_bipartite_inf_ghmc_step,
    fast_composite_v3_transition,
    fast_eval_psi_and_phi_u,
    fast_k4_joint_scale_step,
)
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import DeviceEdges, OrdinalParams, PriorSpec, ordinal_all_class_probs
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _latent_scores_zeta,
    bregman_d_l,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    unwhiten,
    whiten,
)


# ---------------------------------------------------------------------------
# Dynamic-z_t SortedBipartiteData helper
# ---------------------------------------------------------------------------


def update_sbd_weights_from_zu(
    sbd: SortedBipartiteData,
    z_u: jnp.ndarray,
    lam_t: jnp.ndarray,
    z_floor: float,
) -> SortedBipartiteData:
    """Update edge weights in `SortedBipartiteData` directly from user-sorted `z_u` (zero CPU round-trip)."""
    u_w = lam_t / jnp.maximum(z_u, z_floor)
    v_w = u_w[sbd.u_to_v]
    lu_w = u_w[sbd.lu_u_pos]
    lv_w = v_w[sbd.lv_v_pos]
    return sbd._replace(
        u_w=u_w,
        u_w32=u_w.astype(jnp.float32),
        v_w=v_w,
        v_w32=v_w.astype(jnp.float32),
        lu_w=lu_w,
        lu_w32=lu_w.astype(jnp.float32),
        lv_w=lv_w,
        lv_w32=lv_w.astype(jnp.float32),
    )


# ---------------------------------------------------------------------------
# Rao-Blackwellized Exact K5 (Per-Node D_16 Circular Orbit Gibbs)
# ---------------------------------------------------------------------------


def _k5_d16_orbit_side_rb(
    U0: jnp.ndarray,            # (B, 2)
    base_mU: jnp.ndarray,       # (B, 2)
    base_sigU: jnp.ndarray,     # (B,)
    bias_self: jnp.ndarray,     # (B,)
    other_b: jnp.ndarray,       # (N_other,)
    other_V: jnp.ndarray,       # (N_other, 2)
    phi_cur: jnp.ndarray,       # (n,) exact float64 current probs
    node_i: jnp.ndarray,        # (n,) sorted int32 in 0..B-1
    nbr_j: jnp.ndarray,         # (n,) int32
    tlo: jnp.ndarray, thi: jnp.ndarray, tlo32: jnp.ndarray, thi32: jnp.ndarray,
    c1: jnp.ndarray, c5: jnp.ndarray, c15: jnp.ndarray,
    w64: jnp.ndarray, w32: jnp.ndarray,
    mu0: float,
    tau: jnp.ndarray,
    prior: PriorSpec,
    key: jax.Array,
    *,
    return_rb: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact per-node D_16 circular orbit Gibbs (32 orientations, DA FP32-Stage1 / FP64-Stage2 MH)
    plus optional Rao-Blackwellized conditional edge expectation sum_k p_i^(k) phi_e(U_i^(k))!
    Returns: (U_new, phi_new, phi_rb, jump_rate, stage2_acc_rate).
    """
    B = int(U0.shape[0])
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)
    g2_32 = jnp.float32(g2)
    tau32 = tau.astype(jnp.float32)
    w_sc64 = tau * w64
    w_sc32 = tau32 * w32

    k_phi, k_cat, k_acc = jr.split(key, 3)
    phi = jr.uniform(k_phi, shape=(B,), minval=0.0, maxval=math.pi, dtype=jnp.float64)
    cp, sp = jnp.cos(phi), jnp.sin(phi)
    R_p = jnp.stack([jnp.stack([cp, -sp], axis=-1), jnp.stack([sp, cp], axis=-1)], axis=-2)
    U_rot = jnp.einsum("bi,bij->bj", U0, R_p)
    U_mid = jnp.einsum("bi,kij->bkj", U_rot, D16_MATS)
    U_all = jnp.einsum("bki,bji->bkj", U_mid, R_p)  # (B, 32, 2); k=0 is identically U0

    r_b = (U_all - base_mU[:, None, :]) / base_sigU[:, None, None]
    log_base = -0.5 * jnp.sum(r_b * r_b, axis=-1)  # (B, 32)

    bc_f64 = mu0 + sb * (bias_self[node_i] + other_b[nbr_j])
    V_f64 = other_V[nbr_j]
    bc32 = bc_f64.astype(jnp.float32)
    V32 = V_f64.astype(jnp.float32)

    U32_ch = U_all.astype(jnp.float32).reshape((B, 4, 8, 2)).transpose((1, 0, 2, 3))

    def s1_body(_, uc):
        ue = uc[node_i]
        m32 = bc32[:, None] + g2_32 * jnp.sum(ue * V32[:, None, :], axis=-1)
        ph32 = _prob_f32_2d(m32, tlo32, thi32, c1, c5, c15, prior.sigma0)
        return None, jax.ops.segment_sum(ph32 * w_sc32[:, None], node_i, num_segments=B, indices_are_sorted=True)

    _, psi_ch = jax.lax.scan(s1_body, None, U32_ch)
    psi_hat = psi_ch.transpose((1, 0, 2)).reshape((B, 32)).astype(jnp.float64)

    log_w = log_base + psi_hat
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -1e300)
    p_w = jax.nn.softmax(log_w, axis=-1)  # (B, 32) float64

    u_g = jr.uniform(k_cat, shape=(B, 32), minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    j_sel = jnp.argmax(log_w - jnp.log(-jnp.log(u_g)), axis=-1)

    b_idx = jnp.arange(B, dtype=jnp.int32)
    U_prop = jnp.where((j_sel == 0)[:, None], U0, U_all[b_idx, j_sel])
    psi_hat_p = psi_hat[b_idx, j_sel]
    psi_hat_0 = psi_hat[:, 0]

    # Stage 2: Exact IEEE float64 MH correction
    m_p = bc_f64 + g2 * jnp.sum(U_prop[node_i] * V_f64, axis=-1)
    phi_p = _prob_f64(m_p, tlo, thi, c1, c5, c15, prior.sigma0)
    psi64_p = jax.ops.segment_sum(phi_p * w_sc64, node_i, num_segments=B, indices_are_sorted=True)
    psi64_0 = jax.ops.segment_sum(phi_cur * w_sc64, node_i, num_segments=B, indices_are_sorted=True)

    log_a2 = (psi64_p - psi_hat_p) - (psi64_0 - psi_hat_0)
    moved = (j_sel != 0)
    ap2 = jnp.where(moved & jnp.isfinite(log_a2), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a2, 0.0))), 0.0)
    acc2 = jr.uniform(k_acc, shape=(B,), dtype=jnp.float64) < ap2

    U_new = jnp.where(acc2[:, None], U_prop, U0)
    phi_new = jnp.where(acc2[node_i], phi_p, phi_cur)
    s2_rate = jnp.sum(acc2.astype(jnp.float64)) / jnp.maximum(jnp.sum(moved.astype(jnp.float64)), 1.0)

    if return_rb:
        pw32_ch = p_w.astype(jnp.float32).reshape((B, 4, 8)).transpose((1, 0, 2))

        def rb_body(acc, inp):
            uc, pwc = inp
            ue = uc[node_i]
            m32 = bc32[:, None] + g2_32 * jnp.sum(ue * V32[:, None, :], axis=-1)
            ph32 = _prob_f32_2d(m32, tlo32, thi32, c1, c5, c15, prior.sigma0)
            return acc + jnp.sum(ph32 * pwc[node_i], axis=-1).astype(jnp.float64), None

        phi_rb, _ = jax.lax.scan(rb_body, jnp.zeros_like(phi_cur), (U32_ch, pw32_ch))
        # Clamp strictly to [0, 1] against tiny fp32 rounding
        phi_rb = jnp.clip(phi_rb, 0.0, 1.0)
    else:
        phi_rb = phi_new

    return U_new, phi_new, phi_rb, jnp.mean(acc2.astype(jnp.float64)), s2_rate


def fast_k5_d16_orbit_sweep_rb(
    zeta: OrdinalParams,
    phi_u_cur: jnp.ndarray,
    sbd: SortedBipartiteData,
    prior: PriorSpec,
    tau: jnp.ndarray,
    base: Any,
    key: jax.Array,
    *,
    return_rb: bool = True,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Bipartite K5 D_16 orbit Gibbs returning exact `phi_u_new` AND symmetric user+movie Rao-Blackwellized
    expectation `phi_rb_u = 0.5 * (phi_rb_user + phi_rb_movie[v_to_u])`!
    Returns: (zeta_new, phi_u_new, phi_rb_u, psi_unsc, jmp_u, jmp_v).
    """
    ku, kv = jr.split(key, 2)
    U_new, phi_u_mid, phi_rb_u1, jmp_u, _ = _k5_d16_orbit_side_rb(
        zeta.U, base.m_U, base.sig_U, zeta.a, zeta.b, zeta.V, phi_u_cur,
        sbd.u_i, sbd.u_j, sbd.u_tlo, sbd.u_thi, sbd.u_tlo32, sbd.u_thi32,
        sbd.u_c1, sbd.u_c5, sbd.u_c15, sbd.u_w, sbd.u_w32, sbd.mu0, tau, prior, ku,
        return_rb=return_rb,
    )
    phi_v_mid = phi_u_mid[sbd.u_to_v]
    V_new, phi_v_new, phi_rb_v, jmp_v, _ = _k5_d16_orbit_side_rb(
        zeta.V, base.m_V, base.sig_V, zeta.b, zeta.a, U_new, phi_v_mid,
        sbd.v_j, sbd.v_i, sbd.v_tlo, sbd.v_thi, sbd.v_tlo32, sbd.v_thi32,
        sbd.v_c1, sbd.v_c5, sbd.v_c15, sbd.v_w, sbd.v_w32, sbd.mu0, tau, prior, kv,
        return_rb=return_rb,
    )
    phi_u_new = phi_v_new[sbd.v_to_u]
    phi_rb_u = 0.5 * (phi_rb_u1 + phi_rb_v[sbd.v_to_u]) if return_rb else phi_u_new
    psi_unsc = jnp.sum(phi_v_new * sbd.v_w)
    return OrdinalParams(a=zeta.a, b=zeta.b, U=U_new, V=V_new), phi_u_new, phi_rb_u, psi_unsc, jmp_u, jmp_v


# ---------------------------------------------------------------------------
# Rao-Blackwellized Exact MAP-Free K2b (1D Random-Direction Line DA-iSIR)
# ---------------------------------------------------------------------------


def _sample_and_logq_1d_mapfree(
    key: jax.Array,
    t0: jnp.ndarray,        # (B,) current coordinate along random unit line
    n_cand: int = 32,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """100% MAP-free state-independent 1D defensive mixture: 0.55 N(0, 1.0^2) + 0.45 N(0, 2.5^2)."""
    B = int(t0.shape[0])
    km1 = int(n_cand) - 1
    k_c, k_z = jr.split(key, 2)
    u = jr.uniform(k_c, shape=(B, km1), dtype=jnp.float64)
    z = jr.normal(k_z, shape=(B, km1), dtype=jnp.float64)
    sig = jnp.where(u < 0.55, 1.0, 2.5)
    t_rest = sig * z
    t_all = jnp.concatenate([t0[:, None], t_rest], axis=1)  # (B, K)

    l0 = math.log(0.55) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (t_all * t_all)
    l1 = math.log(0.45) - 0.5 * math.log(2.0 * math.pi * 6.25) - 0.5 * ((t_all / 2.5) ** 2)
    lmax = jnp.maximum(l0, l1)
    log_q = lmax + jnp.log(jnp.exp(l0 - lmax) + jnp.exp(l1 - lmax))
    return t_all, log_q


def _k2b_mapfree_1d_side_rb(
    x0: jnp.ndarray,            # (B, 3)
    base_m: jnp.ndarray,        # (B, 3)
    base_sig: jnp.ndarray,      # (B, 3)
    other_b: jnp.ndarray,       # (N_other,)
    other_V: jnp.ndarray,       # (N_other, 2)
    phi_cur: jnp.ndarray,       # (n,)
    node_i: jnp.ndarray,        # (n,) sorted in 0..B-1
    nbr_j: jnp.ndarray,         # (n,)
    tlo: jnp.ndarray, thi: jnp.ndarray, tlo32: jnp.ndarray, thi32: jnp.ndarray,
    c1: jnp.ndarray, c5: jnp.ndarray, c15: jnp.ndarray,
    w64: jnp.ndarray, w32: jnp.ndarray,
    mu0: float,
    tau: jnp.ndarray,
    prior: PriorSpec,
    key: jax.Array,
    *,
    n_cand: int = 32,
    k_chunk: int = 8,
    return_rb: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """100% MAP-free exact Delayed-Acceptance 1D random-direction line i-SIR over all B nodes,
    returning both exact IEEE float64 state/phi and Rao-Blackwellized conditional edge expectation!
    """
    B = int(x0.shape[0])
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)
    sb32, g2_32 = jnp.float32(sb), jnp.float32(g2)
    tau32 = tau.astype(jnp.float32)
    w_sc64 = tau * w64
    w_sc32 = tau32 * w32

    k_dir, k_q, k_cat, k_acc2 = jr.split(key, 4)
    g_dir = jr.normal(k_dir, shape=(B, 3), dtype=jnp.float64)
    u_dir = g_dir / jnp.maximum(jnp.linalg.norm(g_dir, axis=-1, keepdims=True), 1e-15)

    t0 = jnp.sum(u_dir * x0, axis=-1)
    x_perp = x0 - t0[:, None] * u_dir

    t_all, log_q = _sample_and_logq_1d_mapfree(k_q, t0, n_cand=n_cand)  # (B, K)
    x_all = x_perp[:, None, :] + t_all[:, :, None] * u_dir[:, None, :]  # (B, K, 3)

    r_b = (x_all - base_m[:, None, :]) / base_sig[:, None, :]
    log_base = -0.5 * jnp.sum(r_b * r_b, axis=-1)  # (B, K)

    b_const_f64 = mu0 + sb * other_b[nbr_j]
    V_nbr_f64 = other_V[nbr_j]
    bc32 = b_const_f64.astype(jnp.float32)
    V32 = V_nbr_f64.astype(jnp.float32)
    xp32 = x_perp.astype(jnp.float32)[node_i]
    ud32 = u_dir.astype(jnp.float32)[node_i]
    mb32 = bc32 + sb32 * xp32[:, 0] + g2_32 * jnp.sum(xp32[:, 1:] * V32, axis=-1)
    al32 = sb32 * ud32[:, 0] + g2_32 * jnp.sum(ud32[:, 1:] * V32, axis=-1)

    assert n_cand % k_chunk == 0
    n_kc = n_cand // k_chunk
    t32_ch = t_all.astype(jnp.float32).reshape((B, n_kc, k_chunk)).transpose((1, 0, 2))

    def s1_body(_, tc):
        m32 = mb32[:, None] + tc[node_i, :] * al32[:, None]
        ph32 = _prob_f32_2d(m32, tlo32, thi32, c1, c5, c15, prior.sigma0)
        return None, jax.ops.segment_sum(ph32 * w_sc32[:, None], node_i, num_segments=B, indices_are_sorted=True)

    _, psi_ch = jax.lax.scan(s1_body, None, t32_ch)
    psi_hat = psi_ch.transpose((1, 0, 2)).reshape((B, n_cand)).astype(jnp.float64)

    log_w = log_base + psi_hat - log_q
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -1e300)
    p_w = jax.nn.softmax(log_w, axis=-1)

    u_g = jr.uniform(k_cat, shape=(B, n_cand), minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    j_sel = jnp.argmax(log_w - jnp.log(-jnp.log(u_g)), axis=-1)

    b_idx = jnp.arange(B, dtype=jnp.int32)
    x_prop = jnp.where((j_sel == 0)[:, None], x0, x_all[b_idx, j_sel])
    psi_hat_p = psi_hat[b_idx, j_sel]
    psi_hat_0 = psi_hat[:, 0]

    m_p = b_const_f64 + sb * x_prop[node_i, 0] + g2 * jnp.sum(x_prop[node_i, 1:] * V_nbr_f64, axis=-1)
    phi_p = _prob_f64(m_p, tlo, thi, c1, c5, c15, prior.sigma0)
    psi64_p = jax.ops.segment_sum(phi_p * w_sc64, node_i, num_segments=B, indices_are_sorted=True)
    psi64_0 = jax.ops.segment_sum(phi_cur * w_sc64, node_i, num_segments=B, indices_are_sorted=True)

    log_a2 = (psi64_p - psi_hat_p) - (psi64_0 - psi_hat_0)
    moved = (j_sel != 0)
    ap2 = jnp.where(moved & jnp.isfinite(log_a2) & jnp.all(jnp.isfinite(x_prop), axis=-1),
                    jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a2, 0.0))), 0.0)
    acc2 = jr.uniform(k_acc2, shape=(B,), dtype=jnp.float64) < ap2

    x_new = jnp.where(acc2[:, None], x_prop, x0)
    phi_new = jnp.where(acc2[node_i], phi_p, phi_cur)
    s2_rate = jnp.sum(acc2.astype(jnp.float64)) / jnp.maximum(jnp.sum(moved.astype(jnp.float64)), 1.0)

    if return_rb:
        pw32_ch = p_w.astype(jnp.float32).reshape((B, n_kc, k_chunk)).transpose((1, 0, 2))

        def rb_body(acc, inp):
            tc, pwc = inp
            m32 = mb32[:, None] + tc[node_i, :] * al32[:, None]
            ph32 = _prob_f32_2d(m32, tlo32, thi32, c1, c5, c15, prior.sigma0)
            return acc + jnp.sum(ph32 * pwc[node_i], axis=-1).astype(jnp.float64), None

        phi_rb, _ = jax.lax.scan(rb_body, jnp.zeros_like(phi_cur), (t32_ch, pw32_ch))
        phi_rb = jnp.clip(phi_rb, 0.0, 1.0)
    else:
        phi_rb = phi_new

    return x_new, phi_new, phi_rb, jnp.mean(acc2.astype(jnp.float64)), s2_rate


def fast_k2b_mapfree_1d_isir_sweep_rb(
    zeta: OrdinalParams,
    phi_u_cur: jnp.ndarray,
    sbd: SortedBipartiteData,
    prior: PriorSpec,
    tau: jnp.ndarray,
    base: Any,
    key: jax.Array,
    *,
    n_cand: int = 32,
    k_chunk: int = 8,
    return_rb: bool = True,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Bipartite 100% MAP-free 1D line DA-iSIR with symmetric user+movie Rao-Blackwellized expectations."""
    ku, kv = jr.split(key, 2)
    x_u = jnp.concatenate([zeta.a[:, None], zeta.U], axis=-1)
    bm_u = jnp.concatenate([base.m_a[:, None], base.m_U], axis=-1)
    bs_u = jnp.stack([base.sig_a, base.sig_U, base.sig_U], axis=-1)
    x_u_new, phi_u_mid, phi_rb_u1, jmp_u, _ = _k2b_mapfree_1d_side_rb(
        x_u, bm_u, bs_u, zeta.b, zeta.V, phi_u_cur, sbd.u_i, sbd.u_j,
        sbd.u_tlo, sbd.u_thi, sbd.u_tlo32, sbd.u_thi32,
        sbd.u_c1, sbd.u_c5, sbd.u_c15, sbd.u_w, sbd.u_w32,
        sbd.mu0, tau, prior, ku, n_cand=n_cand, k_chunk=k_chunk, return_rb=return_rb,
    )
    za_mid, zU_mid = x_u_new[:, 0], x_u_new[:, 1:]
    phi_v_mid = phi_u_mid[sbd.u_to_v]

    x_v = jnp.concatenate([zeta.b[:, None], zeta.V], axis=-1)
    bm_v = jnp.concatenate([base.m_b[:, None], base.m_V], axis=-1)
    bs_v = jnp.stack([base.sig_b, base.sig_V, base.sig_V], axis=-1)
    x_v_new, phi_v_new, phi_rb_v, jmp_v, _ = _k2b_mapfree_1d_side_rb(
        x_v, bm_v, bs_v, za_mid, zU_mid, phi_v_mid, sbd.v_j, sbd.v_i,
        sbd.v_tlo, sbd.v_thi, sbd.v_tlo32, sbd.v_thi32,
        sbd.v_c1, sbd.v_c5, sbd.v_c15, sbd.v_w, sbd.v_w32,
        sbd.mu0, tau, prior, kv, n_cand=n_cand, k_chunk=k_chunk, return_rb=return_rb,
    )
    zb_new, zV_new = x_v_new[:, 0], x_v_new[:, 1:]
    phi_u_new = phi_v_new[sbd.v_to_u]
    phi_rb_u = 0.5 * (phi_rb_u1 + phi_rb_v[sbd.v_to_u]) if return_rb else phi_u_new
    psi_unsc = jnp.sum(phi_v_new * sbd.v_w)
    return OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new), phi_u_new, phi_rb_u, psi_unsc, jmp_u, jmp_v


# ---------------------------------------------------------------------------
# STRIDE-v3 Pure Algorithm 1 Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class STRIDEv3Config:
    n_particles: int = 16
    n_iters: int = 10_000
    s_it: int = 1                      # inner composite sweeps per dual update (intra-step averaged!)
    l_lf: int = 3
    step_jitter: float = 0.15
    target_accept: float = 0.65
    eps_init: float = 0.70
    # Composite kernel schedule (within each inner sweep or strided across inner sweeps)
    k5_stride: int = 2                 # apply K5 (D_16 circular orbit) every k5_stride inner sweeps
    k4_stride: int = 2                 # apply K4 (joint-amplitude scale) every k4_stride inner sweeps
    k4_sig: float = 0.006
    k2b_stride: int = 4                # apply MAP-free K2b (1D line DA-iSIR) every k2b_stride inner sweeps
    k2b_n_cand: int = 32
    k2b_k_chunk: int = 8
    use_rb_dual: bool = True           # use Rao-Blackwellized K5/K2b expectations in dual update!
    adapt_uv_metric: bool = True       # adapt O(2)-invariant empirical (U, V) variance metric as well as (a, b)
    # Three-phase schedule (shorter Phase B, longer frozen Phase C + stationary Polyak tail!)
    lam_over_n: float = 0.18683519977167426
    lam_ramp_start: float = 0.20
    lam_ramp_frac: float = 0.08
    adapt_frac: float = 0.25
    tail_start_frac: float = 0.45
    n_subblocks: int = 6               # export 6 equal tail sub-block averages z_subblocks
    # Sublinear Ruppert-Polyak dual gain alpha_t = min(alpha_max, gain_c / (t + gain_b)^gain_beta)
    gain_c: float = 0.16
    gain_beta: float = 0.60
    gain_b: float = 1000.0
    alpha_max: float = 0.004
    z_floor: float = 1e-4
    z0_n_prior_draws: int = 64
    fast_f32_grad: bool = True
    particle_block: int = 8
    pred_stride: int = 5
    chunk_size: int = 100
    log_every: int = 1000
    seed: int = 0


def _eval_ord_pred_bank(bank: OrdinalParams, edges: DeviceEdges, prior: PriorSpec) -> jnp.ndarray:
    """Mean (n_edges, 5) ordinal predictive probability matrix across particle bank."""
    def _one(z1):
        m = _latent_scores_zeta(z1, edges, prior)
        return ordinal_all_class_probs(
            m, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )
    N = int(bank.a.shape[0])
    def _body(acc, idx):
        z1 = jax.tree_util.tree_map(lambda a: a[idx], bank)
        return acc + _one(z1), None
    tot, _ = jax.lax.scan(_body, jnp.zeros((edges.n, 5), dtype=jnp.float64), jnp.arange(N, dtype=jnp.int32))
    return tot / float(N)


def run_movielens_stride_v3(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: STRIDEv3Config,
    *,
    init_z_orig: Optional[np.ndarray] = None,
    init_bank_zeta: Optional[OrdinalParams] = None,
    init_omega: Optional[BipartiteOmega] = None,
    init_log_eu: Optional[jnp.ndarray] = None,
    init_log_ev: Optional[jnp.ndarray] = None,
    label: str = "STRIDE-v3",
) -> Dict[str, Any]:
    """Run upgraded Pure Algorithm 1 MovieLens-1M STRIDE-v3 with sorted-edge K1..K5,
    Rao-Blackwellized K5/K2b dual expectations, intra-step averaging, O(2)-invariant (a,b,U,V)
    variance adaptation, and sublinear Ruppert-Polyak gain schedule.
    """
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    T = int(config.n_iters)
    s_it = int(config.s_it)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    # Base SortedBipartiteData (weights updated dynamically inside scan!)
    sbd_base = build_sorted_bipartite_data(tr, np.ones(tr.n, dtype=np.float64), max_3d_deg=256)
    orig_from_u_np = np.asarray(sbd_base.orig_from_u, dtype=np.int32)
    # Map orig_id -> u_pos is orig_from_u; inverse map u_pos -> orig_id is u_ord_np
    u_ord_np = np.argsort(orig_from_u_np).astype(np.int32)

    t_ramp = 0 if float(config.lam_ramp_frac) <= 0.0 else max(chunk_size, int(round(float(config.lam_ramp_frac) * T) // chunk_size) * chunk_size)
    t_adapt = 0 if float(config.adapt_frac) <= 0.0 else max(t_ramp + chunk_size, int(round(float(config.adapt_frac) * T) // chunk_size) * chunk_size)
    t_metric = 0 if t_adapt == 0 else t_ramp + max(chunk_size, ((t_adapt - t_ramp) * 3 // 5 // chunk_size) * chunk_size)
    tail_start = int(round(float(config.tail_start_frac) * T) // chunk_size) * chunk_size
    tail_start = max(t_adapt, tail_start)
    tail_len = T - tail_start
    n_sb = int(config.n_subblocks)
    assert tail_len >= n_sb

    z_floor = float(config.z_floor)
    lam_target = float(config.lam_over_n)
    lam_start = float(config.lam_ramp_start) * lam_target
    gain_c, gain_beta, gain_b = float(config.gain_c), float(config.gain_beta), float(config.gain_b)
    alpha_max = float(config.alpha_max)
    target_acc = float(config.target_accept)

    blk = math.gcd(N, max(1, min(int(config.particle_block), N)))
    n_blks = N // blk

    key = jr.key(910_000 + int(config.seed) * 101 + N * 19 + s_it * 7)
    key, k_z0, k_init = jr.split(key, 3)

    if init_z_orig is not None:
        z0_u = jnp.maximum(jnp.asarray(init_z_orig, dtype=jnp.float64)[u_ord_np], z_floor)
    else:
        @jax.jit
        def _prior_z0_u(k_in: jax.Array) -> jnp.ndarray:
            def body(acc, idx):
                z1 = sample_std_normal_params(jr.fold_in(k_in, idx), I, J, D)
                _, ph = fast_eval_psi_and_phi_u(z1, sbd_base, prior)
                return acc + ph, None
            s, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(config.z0_n_prior_draws))
            return jnp.maximum(s / float(config.z0_n_prior_draws), z_floor)
        z0_u = _prior_z0_u(k_z0)

    if init_bank_zeta is not None:
        zeta0 = init_bank_zeta
    else:
        zeta0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))

    @jax.jit
    def _init_phi_bank(bank):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bank)
        _, ph_b = jax.lax.scan(
            lambda _, x: (None, jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd_base, prior)[1])(x)),
            None, zb,
        )
        return ph_b.reshape((N, tr.n))

    phi0 = _init_phi_bank(zeta0)
    om0 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_target))
    om1 = init_omega if init_omega is not None else om0
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    tau1 = jnp.float64(1.0)

    k5_str = int(config.k5_stride)
    k4_str = int(config.k4_stride)
    k2b_str = int(config.k2b_stride)
    use_rb = bool(config.use_rb_dual)

    def _move_blk(bb, ppb, sbd_t, om, eu, ev, do_k5, do_k4, do_k2b, kkb):
        # IMPORTANT: keep jax.lax.cond strictly OUTSIDE jax.vmap so XLA truly skips K5/K2b/K4 on off-stride steps!
        ks_all = jax.vmap(lambda k1: jr.split(k1, 5))(kkb)  # (blk, 5, ...)
        kk1, kk5, kk2b, kk4, kk3 = ks_all[:, 0], ks_all[:, 1], ks_all[:, 2], ks_all[:, 3], ks_all[:, 4]

        zn, pn, _, apu, apv = jax.vmap(
            lambda z1, p1, k1: fast_bipartite_inf_ghmc_step(
                z1, p1, sbd_t, prior, tau1, base1, om, eu, ev, k1,
                l_lf=config.l_lf, step_jitter=config.step_jitter, fast_f32_grad=config.fast_f32_grad,
            )
        )(bb, ppb, kk1)
        pest = pn

        def _do_k5_blk(args):
            zc, pc, kc = args
            z5, p5, prb5, _, j5u, j5v = jax.vmap(
                lambda z1, p1, k1: fast_k5_d16_orbit_sweep_rb(
                    z1, p1, sbd_t, prior, tau1, base1, k1, return_rb=use_rb,
                )
            )(zc, pc, kc)
            return z5, p5, (prb5 if use_rb else p5), jnp.mean(0.5 * (j5u + j5v))

        zn, pn, pest5, jmp5 = jax.lax.cond(
            do_k5, _do_k5_blk, lambda a: (a[0], a[1], a[1], jnp.float64(0.0)), (zn, pn, kk5)
        )
        pest = jnp.where(do_k5, pest5, pest)

        def _do_k2b_blk(args):
            zc, pc, kc = args
            z2, p2, prb2, _, j2u, j2v = jax.vmap(
                lambda z1, p1, k1: fast_k2b_mapfree_1d_isir_sweep_rb(
                    z1, p1, sbd_t, prior, tau1, base1, k1,
                    n_cand=config.k2b_n_cand, k_chunk=config.k2b_k_chunk, return_rb=use_rb,
                )
            )(zc, pc, kc)
            return z2, p2, (prb2 if use_rb else p2), jnp.mean(0.5 * (j2u + j2v))

        zn, pn, pest2, jmp2 = jax.lax.cond(
            do_k2b, _do_k2b_blk, lambda a: (a[0], a[1], a[1], jnp.float64(0.0)), (zn, pn, kk2b)
        )
        if use_rb:
            pest = jnp.where(do_k2b, jnp.where(do_k5, 0.5 * (pest + pest2), pest2), pest)
        else:
            pest = jnp.where(do_k2b, pest2, pest)

        def _do_k4_blk(args):
            zc, pc, kc = args
            z4, p4, _ = jax.vmap(
                lambda z1, p1, k1: fast_k4_joint_scale_step(
                    z1, p1, sbd_t, prior, tau1, base1, k1, sig_s=config.k4_sig,
                )
            )(zc, pc, kc)
            return z4, p4

        zn, pn = jax.lax.cond(do_k4, _do_k4_blk, lambda a: (a[0], a[1]), (zn, pn, kk4))
        zn = jax.vmap(lambda z1, k1: gl2_r5_group_sweep(z1, prior, base1, k1, isotropic_zero_mean=True))(zn, kk3)
        return zn, pn, jnp.mean(pest, axis=0), jnp.mean(apu, axis=0), jnp.mean(apv, axis=0), jmp5, jmp2

    def _move_bank_s_it(bank, phi_bank, sbd_t, om, eu, ev, inner_step_base, rng_step):
        def _inner_body(carry, r):
            bk, ph, mu_acc, apu_acc, apv_acc, j5_acc, j2_acc = carry
            sw_idx = inner_step_base + r
            do_k5 = (k5_str > 0) & (((sw_idx + 1) % k5_str) == 0)
            do_k4 = (k4_str > 0) & (((sw_idx + 1) % k4_str) == 0)
            do_k2b = (k2b_str > 0) & (((sw_idx + 1) % k2b_str) == 0)
            ks = jr.split(jr.fold_in(rng_step, r), N)
            zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bk)
            pb = ph.reshape((n_blks, blk, tr.n))
            kb = ks.reshape((n_blks, blk) + ks.shape[1:])

            def _blk_body(_, inp):
                bb, ppb, kkb = inp
                return None, _move_blk(bb, ppb, sbd_t, om, eu, ev, do_k5, do_k4, do_k2b, kkb)

            _, (zn_b, pn_b, pest_b, apu_b, apv_b, j5_b, j2_b) = jax.lax.scan(_blk_body, None, (zb, pb, kb))
            bk_n = jax.tree_util.tree_map(lambda a: a.reshape((N,) + a.shape[2:]), zn_b)
            ph_n = pn_b.reshape((N, tr.n))
            return (
                bk_n, ph_n,
                mu_acc + jnp.mean(pest_b, axis=0),
                apu_acc + jnp.mean(apu_b, axis=0),
                apv_acc + jnp.mean(apv_b, axis=0),
                j5_acc + jnp.mean(j5_b),
                j2_acc + jnp.mean(j2_b),
            ), None

        (bk_f, ph_f, mu_s, apu_s, apv_s, j5_s, j2_s), _ = jax.lax.scan(
            _inner_body,
            (
                bank, phi_bank,
                jnp.zeros((tr.n,), dtype=jnp.float64),
                jnp.zeros((I,), dtype=jnp.float64),
                jnp.zeros((J,), dtype=jnp.float64),
                jnp.float64(0.0),
                jnp.float64(0.0),
            ),
            jnp.arange(s_it, dtype=jnp.int64),
        )
        inv_s = 1.0 / float(s_it)
        return bk_f, ph_f, mu_s * inv_s, apu_s * inv_s, apv_s * inv_s, j5_s * inv_s, j2_s * inv_s

    class _Carry(NamedTuple):
        bank: OrdinalParams
        phi_bank: jnp.ndarray
        z_u: jnp.ndarray
        log_eu: jnp.ndarray
        log_ev: jnp.ndarray
        z_tail_sum: jnp.ndarray
        z_tail_lin_sum: jnp.ndarray
        z_tail_lin_wsum: jnp.ndarray
        z_tail_cnt: jnp.ndarray
        z_sb_sums: jnp.ndarray       # (n_sb, n)
        z_sb_cnts: jnp.ndarray       # (n_sb,)
        pred_val: jnp.ndarray        # (n_val, 5)
        pred_test: jnp.ndarray       # (n_test, 5)
        pred_cnt: jnp.ndarray
        step_t: jnp.ndarray

    @jax.jit
    def run_chunk(c0: _Carry, om: BipartiteOmega, rng_k: jax.Array):
        def body(st: _Carry, loc_i):
            t = st.step_t
            t_f = t.astype(jnp.float64)
            frac = jnp.minimum(1.0, (t_f + 1.0) / float(max(t_ramp, 1)))
            lam_t = lam_start + (lam_target - lam_start) * frac
            sbd_t = update_sbd_weights_from_zu(sbd_base, st.z_u, lam_t, z_floor)

            bank_n, phi_n, mu_u, apu, apv, j5, j2 = _move_bank_s_it(
                st.bank, st.phi_bank, sbd_t, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev),
                t * jnp.int64(s_it), jr.fold_in(rng_k, loc_i),
            )
            alpha_t = jnp.minimum(alpha_max, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_u_next = (1.0 - alpha_t) * st.z_u + alpha_t * mu_u

            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            in_ad = t < t_adapt
            leu_n = jnp.where(in_ad, jnp.clip(st.log_eu + eta * (apu - target_acc), math.log(1e-3), math.log(3.0)), st.log_eu)
            lev_n = jnp.where(in_ad, jnp.clip(st.log_ev + eta * (apv - target_acc), math.log(1e-3), math.log(3.0)), st.log_ev)

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            tail_pos = jnp.maximum(jnp.int64(0), t_next - jnp.int64(tail_start) - jnp.int64(1))
            w_lin = jnp.where(in_tail, (tail_pos + jnp.int64(1)).astype(jnp.float64), 0.0)
            z_ts_n = jnp.where(in_tail, st.z_tail_sum + z_u_next, st.z_tail_sum)
            z_tl_n = jnp.where(in_tail, st.z_tail_lin_sum + w_lin * z_u_next, st.z_tail_lin_sum)
            z_tlw_n = st.z_tail_lin_wsum + w_lin
            z_tc_n = st.z_tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            sb_idx = jnp.minimum(jnp.int32(n_sb - 1), ((tail_pos * jnp.int64(n_sb)) // jnp.int64(tail_len)).astype(jnp.int32))
            z_sbs_n = jax.lax.cond(
                in_tail,
                lambda a: a[0].at[sb_idx].add(a[1]),
                lambda a: a[0],
                (st.z_sb_sums, z_u_next),
            )
            z_sbc_n = jax.lax.cond(
                in_tail,
                lambda a: a.at[sb_idx].add(jnp.int64(1)),
                lambda a: a,
                st.z_sb_cnts,
            )

            do_pred = in_tail & ((t_next % config.pred_stride) == 0)

            def _add_p(args):
                pv, pt, bn = args
                return pv + _eval_ord_pred_bank(bn, va, prior), pt + _eval_ord_pred_bank(bn, te, prior)

            pv_n, pt_n = jax.lax.cond(do_pred, _add_p, lambda a: (a[0], a[1]), (st.pred_val, st.pred_test, bank_n))
            pcnt_n = st.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            m1_a = jnp.mean(bank_n.a, axis=0)
            m2_a = jnp.mean(bank_n.a * bank_n.a, axis=0)
            m1_b = jnp.mean(bank_n.b, axis=0)
            m2_b = jnp.mean(bank_n.b * bank_n.b, axis=0)
            m2_u = jnp.mean(bank_n.U * bank_n.U, axis=(0, 2))
            m2_v = jnp.mean(bank_n.V * bank_n.V, axis=(0, 2))

            st_n = _Carry(
                bank=bank_n, phi_bank=phi_n, z_u=z_u_next, log_eu=leu_n, log_ev=lev_n,
                z_tail_sum=z_ts_n, z_tail_lin_sum=z_tl_n, z_tail_lin_wsum=z_tlw_n, z_tail_cnt=z_tc_n,
                z_sb_sums=z_sbs_n, z_sb_cnts=z_sbc_n,
                pred_val=pv_n, pred_test=pt_n, pred_cnt=pcnt_n, step_t=t_next,
            )
            return st_n, (jnp.mean(apu), jnp.mean(apv), j5, j2, m1_a, m2_a, m1_b, m2_b, m2_u, m2_v)

        st_f, (apu_h, apv_h, j5_h, j2_h, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
            body, c0, jnp.arange(chunk_size, dtype=jnp.int64)
        )
        return (
            st_f, jnp.mean(apu_h), jnp.mean(apv_h), jnp.mean(j5_h), jnp.mean(j2_h),
            jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
            jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
            jnp.mean(m2u, axis=0), jnp.mean(m2v, axis=0),
        )

    state = _Carry(
        bank=zeta0, phi_bank=phi0, z_u=z0_u,
        log_eu=(init_log_eu if init_log_eu is not None else jnp.full((I,), math.log(config.eps_init), dtype=jnp.float64)),
        log_ev=(init_log_ev if init_log_ev is not None else jnp.full((J,), math.log(config.eps_init), dtype=jnp.float64)),
        z_tail_sum=jnp.zeros((tr.n,), dtype=jnp.float64),
        z_tail_lin_sum=jnp.zeros((tr.n,), dtype=jnp.float64),
        z_tail_lin_wsum=jnp.float64(0.0),
        z_tail_cnt=jnp.int64(0),
        z_sb_sums=jnp.zeros((n_sb, tr.n), dtype=jnp.float64),
        z_sb_cnts=jnp.zeros((n_sb,), dtype=jnp.int64),
        pred_val=jnp.zeros((va.n, 5), dtype=jnp.float64),
        pred_test=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0), step_t=jnp.int64(0),
    )

    m1a_acc = np.zeros((I,), dtype=np.float64); m2a_acc = np.zeros((I,), dtype=np.float64)
    m1b_acc = np.zeros((J,), dtype=np.float64); m2b_acc = np.zeros((J,), dtype=np.float64)
    m2u_acc = np.zeros((I,), dtype=np.float64); m2v_acc = np.zeros((J,), dtype=np.float64)
    m_cnt = 0
    metric_done = (t_metric == 0)
    tail_apu, tail_apv = [], []

    print(
        f"\n=== [{label}] N={N} T={T} s_it={s_it} lam/n={lam_target:.4f} | "
        f"K5_str={k5_str} K4_str={k4_str} K2b_str={k2b_str} RB={use_rb} UV_adapt={config.adapt_uv_metric} | "
        f"alpha=min({alpha_max},{gain_c}/(t+{gain_b})^{gain_beta}) | ramp={t_ramp} adapt={t_adapt} tail={tail_start} ===",
        flush=True,
    )

    for _ in range(T // chunk_size):
        key, k_ch = jr.split(key)
        state, apu_c, apv_c, j5_c, j2_c, m1a, m2a, m1b, m2b, m2u, m2v = run_chunk(state, om1, k_ch)
        jax.block_until_ready(apu_c)
        cur = int(state.step_t)
        if t_ramp < cur <= t_metric:
            m1a_acc += np.asarray(m1a); m2a_acc += np.asarray(m2a)
            m1b_acc += np.asarray(m1b); m2b_acc += np.asarray(m2b)
            m2u_acc += np.asarray(m2u); m2v_acc += np.asarray(m2v)
            m_cnt += 1
        if (not metric_done) and cur >= t_metric and m_cnt > 0:
            va_e = np.maximum(m2a_acc / m_cnt - (m1a_acc / m_cnt) ** 2, 1e-5)
            vb_e = np.maximum(m2b_acc / m_cnt - (m1b_acc / m_cnt) ** 2, 1e-5)
            om0_a = np.asarray(om0.a, dtype=np.float64)
            om0_b = np.asarray(om0.b, dtype=np.float64)
            oma = np.clip(np.sqrt(0.5 * va_e + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
            omb = np.clip(np.sqrt(0.5 * vb_e + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
            if config.adapt_uv_metric:
                vu_e = np.maximum(m2u_acc / m_cnt, 1e-4)
                vv_e = np.maximum(m2v_acc / m_cnt, 1e-4)
                om0_u = np.asarray(om0.u, dtype=np.float64)
                om0_v = np.asarray(om0.v, dtype=np.float64)
                omu = np.clip(np.sqrt(0.5 * vu_e + 0.5 * (om0_u ** 2)), 0.35 * om0_u, np.minimum(3.0 * om0_u, 2.0))
                omv = np.clip(np.sqrt(0.5 * vv_e + 0.5 * (om0_v ** 2)), 0.35 * om0_v, np.minimum(3.0 * om0_v, 2.0))
            else:
                omu = np.asarray(om0.u, dtype=np.float64)
                omv = np.asarray(om0.v, dtype=np.float64)
            om1 = BipartiteOmega(
                a=jnp.asarray(oma, dtype=jnp.float64),
                b=jnp.asarray(omb, dtype=jnp.float64),
                u=jnp.asarray(omu, dtype=jnp.float64),
                v=jnp.asarray(omv, dtype=jnp.float64),
            )
            metric_done = True
            print(
                f"  [{label}] metric frozen @ step {cur} | mean(om_a,b,u,v)="
                f"({oma.mean():.3f},{omb.mean():.3f},{omu.mean():.3f},{omv.mean():.3f})",
                flush=True,
            )
        if cur > tail_start:
            tail_apu.append(float(apu_c)); tail_apv.append(float(apv_c))
        if cur % config.log_every == 0 or cur == T:
            print(
                f"  [{label}] step={cur:6d}/{T} | acc={float(apu_c):.3f}/{float(apv_c):.3f} | "
                f"j5={float(j5_c):.3f} j2b={float(j2_c):.3f} | min_z={float(jnp.min(state.z_u)):.4f} | "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    z_cnt = max(1, int(state.z_tail_cnt))
    p_cnt = max(1, int(state.pred_cnt))

    # Map from user-sorted order back to canonical edge order
    z_bar = (np.asarray(state.z_tail_sum, dtype=np.float64) / float(z_cnt))[orig_from_u_np]
    z_bar_lin = (np.asarray(state.z_tail_lin_sum, dtype=np.float64) / max(float(state.z_tail_lin_wsum), 1.0))[orig_from_u_np]
    z_final = np.asarray(state.z_u, dtype=np.float64)[orig_from_u_np]
    sb_cnts = np.maximum(np.asarray(state.z_sb_cnts, dtype=np.float64), 1.0)
    z_subblocks = (np.asarray(state.z_sb_sums, dtype=np.float64) / sb_cnts[:, None])[:, orig_from_u_np]

    drift_dl = bregman_d_l(z_final, z_bar, z_floor=z_floor)
    sb_spread_dl = float(np.mean([bregman_d_l(z_subblocks[i], z_bar, z_floor=z_floor) for i in range(n_sb)]))

    P_val = np.asarray(state.pred_val, dtype=np.float64) / float(p_cnt)
    P_test = np.asarray(state.pred_test, dtype=np.float64) / float(p_cnt)
    val_eval = _clean_eval_scalars(evaluate_predictions(P_val, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    test_eval = _clean_eval_scalars(evaluate_predictions(P_test, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    bk_th = unwhiten(state.bank, prior)

    print(
        f"[{label}] DONE | valNLL={val_eval['nll']:.5f} testNLL={test_eval['nll']:.5f} | "
        f"RPS={test_eval['rps']:.5f} Cov80={test_eval['cov80_all']:.4f} ECE={test_eval['ece_rpit']:.5f} | "
        f"drift_DL={drift_dl:.3e} sb_spread_DL={sb_spread_dl:.3e} min_z={z_bar.min():.4f} | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "method": label,
        "N": N,
        "T": T,
        "s_it": s_it,
        "lam_over_n": lam_target,
        "gain": (gain_c, gain_beta, gain_b, alpha_max),
        "schedule": {"t_ramp": t_ramp, "t_adapt": t_adapt, "tail_start": tail_start},
        "val_eval": val_eval,
        "test_eval": test_eval,
        "acc_u_tail": float(np.mean(tail_apu)) if tail_apu else float("nan"),
        "acc_v_tail": float(np.mean(tail_apv)) if tail_apv else float("nan"),
        "drift_dl": drift_dl,
        "subblock_spread_dl": sb_spread_dl,
        "min_z_bar": float(z_bar.min()),
        "n_floored_zbar": int(np.sum(z_bar <= z_floor)),
        "wall_seconds": float(wall),
        "z_bar": z_bar,
        "z_bar_lin": z_bar_lin,
        "z_final": z_final,
        "z_subblocks": z_subblocks,
        "P_val": P_val,
        "P_test": P_test,
        "final_bank_zeta": state.bank,
        "final_bank_theta": (
            np.asarray(bk_th.a, dtype=np.float64),
            np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64),
            np.asarray(bk_th.V, dtype=np.float64),
        ),
        "frozen_omega": om1,
        "frozen_log_eu": state.log_eu,
        "frozen_log_ev": state.log_ev,
    }


# ---------------------------------------------------------------------------
# Phase-D Frozen-Dual Polish: Damped Woodbury-Newton + Zero-Cost IS Line Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseDPolishConfig:
    n_macro: int = 5
    n_chains: int = 32
    n_equil: int = 25
    n_keep: int = 96
    n_snaps_woodbury: int = 256         # rank-S empirical covariance snapshots (<= n_chains * n_keep)
    l_lf: int = 3
    step_jitter: float = 0.15
    k5_stride: int = 2
    k4_stride: int = 2
    k2b_stride: int = 4
    use_rb: bool = True
    lam_over_n: float = 0.18683519977167426
    z_floor: float = 1e-4
    c_damp_node: float = 0.35           # full-rank Gershgorin node-load damping floor inside D_0
    max_rel_step: float = 0.35          # clamp |dz|/z <= max_rel_step for safe trust region
    min_is_ess_frac: float = 0.35       # minimum IS ESS/S required for line-search acceptance
    eta_grid: Tuple[float, ...] = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.10, 0.05)
    fast_f32_grad: bool = True
    particle_block: int = 8
    pred_stride: int = 4
    seed: int = 0


def compute_damped_woodbury_newton_step(
    z_cur: np.ndarray,                  # (n,) float64
    mu_hat: np.ndarray,                 # (n,) float64
    var_phi: np.ndarray,                # (n,) float64 per-edge sample variance
    phi_snaps: np.ndarray,              # (S, n) float32 or float64 snapshots from Q_{z_cur}
    u_i_orig: np.ndarray,               # (n,) int32 user indices in orig order
    v_j_orig: np.ndarray,               # (n,) int32 movie indices in orig order
    I: int,
    J: int,
    lam_over_n: float,
    *,
    c_damp_node: float = 0.35,
    max_rel_step: float = 0.35,
    min_is_ess_frac: float = 0.35,
    eta_grid: Sequence[float] = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.10, 0.05),
    z_floor: float = 1e-4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve (D_0 + lam * Sigma_S * H) dz = (mu_hat - z_cur) via exact rank-S Woodbury
    in O(S^2 n + S^3), then select optimal damping eta via zero-cost IS dual-ascent line search!
    """
    n = int(len(z_cur))
    S = int(phi_snaps.shape[0])
    z_eff = np.maximum(np.asarray(z_cur, dtype=np.float64), z_floor)
    r = np.asarray(mu_hat, dtype=np.float64) - z_eff
    lam_h = float(lam_over_n) / (z_eff * z_eff)  # (lam / n) / z_e^2

    # Full-rank node-load damping D_0 >= 1 + c_damp_node * max(q_u[i], q_v[j])
    edge_load = lam_h * np.maximum(np.asarray(var_phi, dtype=np.float64), 0.0)
    q_u = np.bincount(u_i_orig, weights=edge_load, minlength=I)
    q_v = np.bincount(v_j_orig, weights=edge_load, minlength=J)
    d0 = 1.0 + float(c_damp_node) * np.maximum(q_u[u_i_orig], q_v[v_j_orig])
    inv_d0 = 1.0 / d0

    # Rank-S centered snapshot matrix A = (Phi - mean(Phi)) / sqrt(S - 1) in float64 chunks for exactness
    snap_mean = np.mean(phi_snaps, axis=0, dtype=np.float64)
    A = (phi_snaps.astype(np.float64) - snap_mean[None, :]) / math.sqrt(max(S - 1, 1))  # (S, n)

    # Woodbury: (D_0 + A^T A (lam H))^-1 r = D_0^-1 r - D_0^-1 A^T (I_S + A (lam H D_0^-1) A^T)^-1 (A (lam H D_0^-1 r))
    w_scale = lam_h * inv_d0  # (n,)
    Aw = A * np.sqrt(w_scale)[None, :]  # (S, n)
    G_S = Aw @ Aw.T                     # (S, S) symmetric PSD
    G_S[np.diag_indices(S)] += 1.0
    rhs_S = A @ (w_scale * r)           # (S,)
    alpha_S = np.linalg.solve(G_S, rhs_S)
    dz = inv_d0 * (r - A.T @ alpha_S)

    # Trust-region relative clamp
    dz = np.clip(dz, -float(max_rel_step) * z_eff, float(max_rel_step) * z_eff)

    # Zero-cost IS dual-ascent line search on D(z + eta*dz) - D(z) using the exact same S snapshots!
    # D(z)/lam = L(z) + 1 - (1/lam) log Z(z)
    # => [D(z_try) - D(z)] / lam = [L(z_try) - L(z)] - (1/lam) log E_{Q_z}[exp(dpsi)]
    # where dpsi_s = (lam/n) * sum_e (1/z_try_e - 1/z_e) * phi_{s,e}, and L(z) = -mean(log z)
    lam_tot = float(lam_over_n) * float(n)
    best_eta = 0.0
    best_dD = 0.0
    best_ess = 1.0
    best_z = z_eff.copy()
    ls_rows = []

    for eta in eta_grid:
        z_try = np.clip(z_eff + float(eta) * dz, max(z_floor, 1e-6), 1.0 - 1e-12)
        dw = float(lam_over_n) * (1.0 / z_try - 1.0 / z_eff)  # (n,)
        dpsi = phi_snaps.astype(np.float64) @ dw               # (S,)
        dm = float(np.max(dpsi))
        ew = np.exp(dpsi - dm)
        s1 = float(np.sum(ew))
        s2 = float(np.sum(ew * ew))
        ess_frac = (s1 * s1 / max(s2, 1e-300)) / float(S)
        dlogZ = dm + math.log(max(s1, 1e-300)) - math.log(float(S))
        dL = float(np.mean(np.log(z_eff) - np.log(z_try)))     # L(z_try) - L(z) = -mean(log z_try) + mean(log z)
        dD_per_lam = dL - dlogZ / lam_tot
        ls_rows.append({"eta": float(eta), "dD_per_lam": float(dD_per_lam), "ess_frac": float(ess_frac), "dlogZ": float(dlogZ)})
        if ess_frac >= float(min_is_ess_frac) and dD_per_lam > best_dD:
            best_eta = float(eta)
            best_dD = float(dD_per_lam)
            best_ess = float(ess_frac)
            best_z = z_try

    # Fallback: if no Woodbury step passed IS ascent, try tiny damped fixed-point step along inv_d0 * r
    fallback_used = False
    if best_eta == 0.0:
        dz_fp = np.clip(inv_d0 * r, -0.20 * z_eff, 0.20 * z_eff)
        for eta in (0.5, 0.25, 0.125, 0.05):
            z_try = np.clip(z_eff + eta * dz_fp, max(z_floor, 1e-6), 1.0 - 1e-12)
            dw = float(lam_over_n) * (1.0 / z_try - 1.0 / z_eff)
            dpsi = phi_snaps.astype(np.float64) @ dw
            dm = float(np.max(dpsi))
            ew = np.exp(dpsi - dm)
            s1, s2 = float(np.sum(ew)), float(np.sum(ew * ew))
            ess_frac = (s1 * s1 / max(s2, 1e-300)) / float(S)
            dlogZ = dm + math.log(max(s1, 1e-300)) - math.log(float(S))
            dL = float(np.mean(np.log(z_eff) - np.log(z_try)))
            dD_per_lam = dL - dlogZ / lam_tot
            if ess_frac >= float(min_is_ess_frac) and dD_per_lam > best_dD:
                best_eta = float(eta)
                best_dD = float(dD_per_lam)
                best_ess = float(ess_frac)
                best_z = z_try
                fallback_used = True
                break

    info = {
        "eta_chosen": best_eta,
        "dD_per_lam": best_dD,
        "ess_frac": best_ess,
        "fallback_fp": fallback_used,
        "mean_d0": float(np.mean(d0)),
        "max_d0": float(np.max(d0)),
        "step_dl": bregman_d_l(best_z, z_eff, z_floor=z_floor),
        "line_search": ls_rows,
    }
    return best_z, info


def run_phase_d_dual_polish(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_init_orig: np.ndarray,
    config: PhaseDPolishConfig,
    *,
    init_bank_zeta: Optional[OrdinalParams] = None,
    init_omega: Optional[BipartiteOmega] = None,
    init_log_eu: Optional[jnp.ndarray] = None,
    init_log_ev: Optional[jnp.ndarray] = None,
    label: str = "PhaseD-Polish",
) -> Dict[str, Any]:
    """Run K_pol frozen-dual macro-steps with exact K1..K5 + RB expectations + Damped Woodbury-Newton + IS line search."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    M = int(config.n_chains)
    blk = math.gcd(M, max(1, min(int(config.particle_block), M)))
    n_blks = M // blk

    sbd_base = build_sorted_bipartite_data(tr, np.ones(tr.n, dtype=np.float64), max_3d_deg=256)
    orig_from_u_np = np.asarray(sbd_base.orig_from_u, dtype=np.int32)
    u_ord_np = np.argsort(orig_from_u_np).astype(np.int32)
    u_i_orig = np.asarray(tr.i_idx, dtype=np.int32)
    v_j_orig = np.asarray(tr.j_idx, dtype=np.int32)

    om = init_omega if init_omega is not None else jax.tree_util.tree_map(
        lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), config.lam_over_n)
    )
    leu = init_log_eu if init_log_eu is not None else jnp.full((I,), math.log(0.70), dtype=jnp.float64)
    lev = init_log_ev if init_log_ev is not None else jnp.full((J,), math.log(0.70), dtype=jnp.float64)
    need_warm_adapt = (init_log_eu is None)

    key = jr.key(925_000 + int(config.seed) * 101 + M * 13)
    key, k_init = jr.split(key)
    if init_bank_zeta is not None:
        n_in = int(init_bank_zeta.a.shape[0])
        idx_m = np.arange(M) % n_in
        zeta_m = jax.tree_util.tree_map(lambda a: a[idx_m], init_bank_zeta)
        if M > n_in:
            # Tiny jitter on duplicated particles so chains diverge immediately
            key, kj = jr.split(key)
            eps_j = sample_std_normal_params(kj, I, J, D, prefix=(M,))
            mask_dup = (jnp.arange(M) >= n_in).astype(jnp.float64)
            zeta_m = OrdinalParams(
                a=zeta_m.a + 0.02 * mask_dup[:, None] * eps_j.a,
                b=zeta_m.b + 0.02 * mask_dup[:, None] * eps_j.b,
                U=zeta_m.U + 0.02 * mask_dup[:, None, None] * eps_j.U,
                V=zeta_m.V + 0.02 * mask_dup[:, None, None] * eps_j.V,
            )
    else:
        zeta_m = sample_std_normal_params(k_init, I, J, D, prefix=(M,))

    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    tau1 = jnp.float64(1.0)
    use_rb = bool(config.use_rb)

    @partial(jax.jit, static_argnames=("do_k5", "do_k4", "do_k2b", "adapt_eps"))
    def _sweep_m(zm, phm, z_u_j, leu_c, lev_c, rk, do_k5: bool, do_k4: bool, do_k2b: bool, adapt_eps: bool):
        sbd_t = update_sbd_weights_from_zu(sbd_base, z_u_j, lam_j, config.z_floor)
        eu, ev = jnp.exp(leu_c), jnp.exp(lev_c)
        ks = jr.split(rk, M)
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zm)
        pb = phm.reshape((n_blks, blk, tr.n))
        kb = ks.reshape((n_blks, blk) + ks.shape[1:])

        def _one(z1, p1, k1):
            kk1, kk5, kk2b, kk4, kk3 = jr.split(k1, 5)
            zn, pn, _, apu, apv = fast_bipartite_inf_ghmc_step(
                z1, p1, sbd_t, prior, tau1, base1, om, eu, ev, kk1,
                l_lf=config.l_lf, step_jitter=config.step_jitter, fast_f32_grad=config.fast_f32_grad,
            )
            pest = pn
            if do_k5:
                zn, pn, prb5, _, _, _ = fast_k5_d16_orbit_sweep_rb(
                    zn, pn, sbd_t, prior, tau1, base1, kk5, return_rb=use_rb,
                )
                pest = prb5 if use_rb else pn
            if do_k2b:
                zn, pn, prb2, _, _, _ = fast_k2b_mapfree_1d_isir_sweep_rb(
                    zn, pn, sbd_t, prior, tau1, base1, kk2b, n_cand=32, k_chunk=8, return_rb=use_rb,
                )
                if use_rb:
                    pest = 0.5 * (pest + prb2) if do_k5 else prb2
                else:
                    pest = pn
            if do_k4:
                zn, pn, _ = fast_k4_joint_scale_step(zn, pn, sbd_t, prior, tau1, base1, kk4, sig_s=0.006)
            zn = gl2_r5_group_sweep(zn, prior, base1, kk3, isotropic_zero_mean=True)
            return zn, pn, pest, apu, apv

        def _blk(_, inp):
            bb, ppb, kkb = inp
            zn, pn, pest, apu, apv = jax.vmap(_one)(bb, ppb, kkb)
            return None, (
                zn, pn, jnp.mean(pest, axis=0), jnp.mean(pn * pn, axis=0),
                jnp.mean(apu, axis=0), jnp.mean(apv, axis=0),
            )

        _, (zn_b, pn_b, pest_b, p2_b, apu_b, apv_b) = jax.lax.scan(_blk, None, (zb, pb, kb))
        zn = jax.tree_util.tree_map(lambda a: a.reshape((M,) + a.shape[2:]), zn_b)
        pn = pn_b.reshape((M, tr.n))
        apu_m = jnp.mean(apu_b, axis=0)
        apv_m = jnp.mean(apv_b, axis=0)
        if adapt_eps:
            leu_n = jnp.clip(leu_c + 0.12 * (apu_m - 0.65), math.log(1e-3), math.log(3.0))
            lev_n = jnp.clip(lev_c + 0.12 * (apv_m - 0.65), math.log(1e-3), math.log(3.0))
        else:
            leu_n, lev_n = leu_c, lev_c
        return zn, pn, jnp.mean(pest_b, axis=0), jnp.mean(p2_b, axis=0), leu_n, lev_n, jnp.mean(apu_m), jnp.mean(apv_m)

    @jax.jit
    def _eval_phi_m(zm):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zm)
        _, pb = jax.lax.scan(
            lambda _, x: (None, jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd_base, prior)[1])(x)),
            None, zb,
        )
        return pb.reshape((M, tr.n))

    @jax.jit
    def _eval_preds_m(zm):
        return _eval_ord_pred_bank(zm, va, prior), _eval_ord_pred_bank(zm, te, prior)

    z_cur = np.maximum(np.asarray(z_init_orig, dtype=np.float64), config.z_floor)
    phi_m = _eval_phi_m(zeta_m)
    lam_j = jnp.float64(config.lam_over_n)

    # Brief initial step-size warm-up if no frozen (leu, lev) supplied (e.g. MB-STRIDE warm-start!)
    if need_warm_adapt:
        z_u_0 = jnp.asarray(z_cur[u_ord_np], dtype=jnp.float64)
        for wi in range(30):
            key, kw = jr.split(key)
            zeta_m, phi_m, _, _, leu, lev, apu_w, apv_w = _sweep_m(
                zeta_m, phi_m, z_u_0, leu, lev, kw, (wi % 2 == 1), (wi % 2 == 1), (wi % 4 == 3), True
            )
        jax.block_until_ready(apu_w)
        print(f"  [{label}] warm-adapt 30 sweeps | acc={float(apu_w):.3f}/{float(apv_w):.3f}", flush=True)

    history: List[Dict[str, Any]] = []
    best_z = z_cur.copy()
    best_gap = float("inf")
    best_test_eval = None
    best_val_eval = None

    print(
        f"\n=== [{label}] n_macro={config.n_macro} M={M} equil={config.n_equil} keep={config.n_keep} "
        f"S_woodbury={config.n_snaps_woodbury} lam/n={config.lam_over_n:.4f} ===",
        flush=True,
    )

    for m_idx in range(config.n_macro + 1):
        t_m = time.perf_counter()
        z_u_m = jnp.asarray(z_cur[u_ord_np], dtype=jnp.float64)
        # Re-equilibrate warm chains to frozen z_cur
        n_eq = config.n_equil if m_idx > 0 else max(config.n_equil, 35)
        for ei in range(n_eq):
            key, ke = jr.split(key)
            zeta_m, phi_m, _, _, _, _, _, _ = _sweep_m(
                zeta_m, phi_m, z_u_m, leu, lev, ke,
                ((ei + 1) % config.k5_stride == 0),
                ((ei + 1) % config.k4_stride == 0),
                ((ei + 1) % config.k2b_stride == 0),
                False,
            )

        # Collect clean RB mean, per-edge variance, S Woodbury snapshots, and live held-out NLL!
        mu_acc = np.zeros((tr.n,), dtype=np.float64)
        p1_raw_acc = np.zeros((tr.n,), dtype=np.float64)
        p2_raw_acc = np.zeros((tr.n,), dtype=np.float64)
        pv_acc = np.zeros((va.n, 5), dtype=np.float64)
        pt_acc = np.zeros((te.n, 5), dtype=np.float64)
        pcnt = 0

        # Snapshot collection plan: take S_target evenly spaced draws across (keep, chain)
        S_target = min(int(config.n_snaps_woodbury), M * config.n_keep)
        snaps_per_step = max(1, min(M, (S_target + config.n_keep - 1) // config.n_keep))
        snap_stride = max(1, (M * config.n_keep) // S_target)
        snaps_list: List[np.ndarray] = []
        snap_step_interval = max(1, config.n_keep // max(1, S_target // M))

        for ki in range(config.n_keep):
            key, kk = jr.split(key)
            do5 = ((ki + 1) % config.k5_stride == 0)
            do4 = ((ki + 1) % config.k4_stride == 0)
            do2 = ((ki + 1) % config.k2b_stride == 0)
            zeta_m, phi_m, pest_u, p2_u, _, _, apu_c, apv_c = _sweep_m(
                zeta_m, phi_m, z_u_m, leu, lev, kk, do5, do4, do2, False,
            )
            mu_acc += np.asarray(pest_u, dtype=np.float64)
            p1_raw_acc += np.asarray(jnp.mean(phi_m, axis=0), dtype=np.float64)
            p2_raw_acc += np.asarray(p2_u, dtype=np.float64)
            if (ki + 1) % config.pred_stride == 0:
                pvc, ptc = _eval_preds_m(zeta_m)
                pv_acc += np.asarray(pvc, dtype=np.float64)
                pt_acc += np.asarray(ptc, dtype=np.float64)
                pcnt += 1
            if m_idx < config.n_macro and len(snaps_list) * M < S_target and ((ki + 1) % snap_step_interval == 0):
                snaps_list.append(np.asarray(phi_m[:, orig_from_u_np], dtype=np.float32))

        mu_hat = (mu_acc / float(config.n_keep))[orig_from_u_np]
        p1_raw = (p1_raw_acc / float(config.n_keep))[orig_from_u_np]
        p2_raw = (p2_raw_acc / float(config.n_keep))[orig_from_u_np]
        var_phi = np.maximum(p2_raw - p1_raw * p1_raw, 1e-8)

        live_gap = bregman_d_l(mu_hat, z_cur, z_floor=config.z_floor)
        P_val = pv_acc / float(max(pcnt, 1))
        P_test = pt_acc / float(max(pcnt, 1))
        val_ev = _clean_eval_scalars(evaluate_predictions(P_val, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        test_ev = _clean_eval_scalars(evaluate_predictions(P_test, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))

        if live_gap < best_gap:
            best_gap = live_gap
            best_z = z_cur.copy()
            best_val_eval = val_ev
            best_test_eval = test_ev

        row: Dict[str, Any] = {
            "macro_step": m_idx,
            "live_gap_dl": float(live_gap),
            "val_nll": float(val_ev["nll"]),
            "test_nll": float(test_ev["nll"]),
            "rps": float(test_ev["rps"]),
            "cov80_all": float(test_ev["cov80_all"]),
            "ece_rpit": float(test_ev["ece_rpit"]),
            "min_z": float(z_cur.min()),
            "step_wall_s": float(time.perf_counter() - t_m),
        }

        if m_idx < config.n_macro:
            phi_snaps = np.concatenate(snaps_list, axis=0)[:S_target]
            z_next, step_info = compute_damped_woodbury_newton_step(
                z_cur, mu_hat, var_phi, phi_snaps, u_i_orig, v_j_orig, I, J, config.lam_over_n,
                c_damp_node=config.c_damp_node, max_rel_step=config.max_rel_step,
                min_is_ess_frac=config.min_is_ess_frac, eta_grid=config.eta_grid, z_floor=config.z_floor,
            )
            row["woodbury_step"] = step_info
            print(
                f"  [{label}] m={m_idx}/{config.n_macro} | live_G={live_gap:.3e} | "
                f"valNLL={val_ev['nll']:.5f} testNLL={test_ev['nll']:.5f} | "
                f"eta={step_info['eta_chosen']:.2f} dD/lam={step_info['dD_per_lam']:+.3e} "
                f"IS_ESS={step_info['ess_frac']:.2f} step_DL={step_info['step_dl']:.2e} "
                f"(fb={step_info['fallback_fp']}) | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            history.append(row)
            if step_info["eta_chosen"] <= 0.0:
                print(f"  [{label}] Early stop at m={m_idx}: no positive IS dual-ascent step found.", flush=True)
                break
            z_cur = z_next
        else:
            print(
                f"  [{label}] m={m_idx}/{config.n_macro} (FINAL EVAL) | live_G={live_gap:.3e} | "
                f"valNLL={val_ev['nll']:.5f} testNLL={test_ev['nll']:.5f} | "
                f"RPS={test_ev['rps']:.5f} Cov80={test_ev['cov80_all']:.4f} | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            history.append(row)

    wall = time.perf_counter() - t0
    return {
        "method": label,
        "lam_over_n": float(config.lam_over_n),
        "n_chains": M,
        "history": history,
        "z_final": z_cur,
        "z_best": best_z,
        "best_live_gap_dl": float(best_gap),
        "best_val_eval": best_val_eval,
        "best_test_eval": best_test_eval,
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# Zero-Extra-Cost Polyak-Averaged Tilt Mixture Evaluator (Exact Bidirectional SMCv3)
# ---------------------------------------------------------------------------


def evaluate_polyak_tilt_mixture_smc(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar_ref: np.ndarray,
    z_list: Sequence[np.ndarray],
    config: SMCv3Config,
    ref: Optional[D8Reference] = None,
    *,
    label: str = "PolyakTilt-SMCv3",
) -> Dict[str, Any]:
    """Evaluate the Polyak-averaged posterior tilt measure Q_bar_tilt = (1/L) sum_{l=1}^L Q_{z_l}
    at ZERO extra certification cost vs certifying a single z_bar:
      - Pop 0 calibrates (taus, step sizes) once on `z_bar_ref` (strictly discarded from mixture estimators!).
      - For each l = 0..L-1, runs ONE strictly non-adaptive Forward SMC population on `z_list[l]`
        (plus Reverse SMC sandwich on l=0 to verify zero hysteresis!).
      - Returns held-out predictive metrics of Q_bar_tilt AND the exact Jensen-improved primal-dual
        suboptimality upper bound on (J(Q_bar_tilt) - J(Q*)) / lam!
    """
    t0 = time.perf_counter()
    L = len(z_list)
    assert L >= 2
    tr, va, te, diag_one, pred_one, n_pr, n_su = _make_probe_and_pred_fns(ds, prior, z_bar_ref)
    sbd_base = build_sorted_bipartite_data(tr, np.ones(tr.n, dtype=np.float64), max_3d_deg=config.isir_max_3d_cap)
    orig_from_u_np = np.asarray(sbd_base.orig_from_u, dtype=np.int32)
    u_ord_np = np.argsort(orig_from_u_np).astype(np.int32)

    I, J, D = ds.I, ds.J, prior.rank
    M = int(config.n_particles)
    blk = math.gcd(M, max(1, min(M, int(config.particle_chunk))))
    n_blks = M // blk
    lam_j = jnp.float64(config.lam_over_n)

    @jax.jit
    def eval_pop_jit(zeta_m, z_u_j):
        sbd_t = update_sbd_weights_from_zu(sbd_base, z_u_j, lam_j, config.z_floor)
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        def _one(z1):
            p1, phi_u = fast_eval_psi_and_phi_u(z1, sbd_t, prior)
            l0, lpk = d8_log_components(z1, ref)
            return p1, phi_u, l0, lpk
        _, (ps, phis, l0s, lpks) = jax.lax.scan(lambda _, x: (None, jax.vmap(_one)(x)), None, zb)
        return ps.reshape((M,)), phis.reshape((M, sbd_base.n)), l0s.reshape((M,)), lpks.reshape((M, 17))

    @partial(jax.jit, static_argnames=("do_isir", "do_k5", "do_k4"))
    def sweep_pop_jit(zeta_m, phi_m, z_u_j, tau, om, leu, lev, adapt_lr, key, do_isir: bool, do_k5: bool, do_k4: bool):
        sbd_t = update_sbd_weights_from_zu(sbd_base, z_u_j, lam_j, config.z_floor)
        eu, ev = jnp.exp(leu), jnp.exp(lev)
        ks = jr.split(key, M)
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        pb = phi_m.reshape((n_blks, blk, sbd_base.n))
        kb = ks.reshape((n_blks, blk) + ks.shape[1:])

        def _one(z1, p1, k1):
            return fast_composite_v3_transition(
                z1, p1, sbd_t, prior, tau, om, eu, ev, k1,
                ref=ref, l_lf=config.l_lf, step_jitter=config.step_jitter,
                fast_f32_grad=config.fast_f32_grad, do_isir=do_isir,
                isir_mode=config.isir_mode, isir_n_cand=config.isir_n_cand,
                isir_k_chunk=config.isir_k_chunk, do_k3=True,
                do_k4=do_k4, k4_sig=config.k4_sig, do_k5=do_k5,
            )

        def blk_body(_, inp):
            bb, ppb, kk = inp
            zn, pn, psi_u, l0, lpk, apu, apv, ju, jv = jax.vmap(_one)(bb, ppb, kk)
            return None, (zn, pn, psi_u, l0, lpk, jnp.mean(apu, axis=0), jnp.mean(apv, axis=0))

        _, (zn_b, pn_b, psi_b, l0_b, lpk_b, apu_b, apv_b) = jax.lax.scan(blk_body, None, (zb, pb, kb))
        zn = jax.tree_util.tree_map(lambda a: a.reshape((M,) + a.shape[2:]), zn_b)
        pn = pn_b.reshape((M, sbd_base.n))
        apu_m, apv_m = jnp.mean(apu_b, axis=0), jnp.mean(apv_b, axis=0)
        leu_n = jnp.where(adapt_lr > 0.0, jnp.clip(leu + adapt_lr * (apu_m - config.target_accept), math.log(1e-3), math.log(3.0)), leu)
        lev_n = jnp.where(adapt_lr > 0.0, jnp.clip(lev + adapt_lr * (apv_m - config.target_accept), math.log(1e-3), math.log(3.0)), lev)
        return zn, pn, psi_b.reshape((M,)), jnp.mean(pn, axis=0), l0_b.reshape((M,)), lpk_b.reshape((M, 17)), leu_n, lev_n

    @jax.jit
    def eval_pop_pred_jit(zeta_m):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        _, (pvb, ptb) = jax.lax.scan(
            lambda _, x: (None, (jnp.sum(jax.vmap(lambda z1: pred_one(z1, va))(x), axis=0),
                                 jnp.sum(jax.vmap(lambda z1: pred_one(z1, te))(x), axis=0))),
            None, zb,
        )
        return jnp.sum(pvb, axis=0) / float(M), jnp.sum(ptb, axis=0) / float(M)

    def _k_for_tau(tau_next: float) -> int:
        k_lo = int(config.k_rejuv_lo if config.k_rejuv_lo is not None else config.k_rejuv)
        k_mid = int(config.k_rejuv_mid if config.k_rejuv_mid is not None else k_lo)
        k_hi = int(config.k_rejuv_hi if config.k_rejuv_hi is not None else k_mid)
        k_top = int(config.k_rejuv_top if config.k_rejuv_top is not None else k_hi)
        if tau_next < config.tau_mid:
            return k_lo
        if tau_next < config.tau_hi:
            return k_mid
        if tau_next < config.tau_top:
            return k_hi
        return k_top

    def _sweep_flags(idx: int, total: int, is_stage: bool) -> Tuple[bool, bool, bool]:
        is_last = is_stage and (idx == total - 1)
        do_k5 = bool(config.do_k5) and (is_last or ((idx + 1) % max(1, int(config.k5_stride)) == 0))
        do_k4 = bool(config.do_k4) and (is_last or ((idx + 1) % max(1, int(config.k5_stride)) == 0))
        do_isir = is_last or ((idx + 1) % max(1, int(config.isir_stride)) == 0)
        return do_isir, do_k5, do_k4

    alr_zero, alr_adapt = jnp.float64(0.0), jnp.float64(0.15)
    tau1 = jnp.float64(1.0)
    om1 = jax.tree_util.tree_map(
        lambda x: x[0], omega_from_d_blend_v3(d_blend, jnp.array([1.0], dtype=jnp.float64), config.lam_over_n, ref=ref)
    )

    print(
        f"\n=== [{label}] Polyak-Tilt Mixture SMCv3 (L={L} sub-block tilts + 1 cal pop, M={M}, "
        f"ess={config.ess_target:.2f}, l_lf={config.l_lf}, cold={config.n_equil_cold}+{config.n_keep_cold}) ===",
        flush=True,
    )

    # Step 1: Calibration pop 0 on z_bar_ref to freeze (taus_0, k_hist_0, leu_hist_0, lev_hist_0, om_hist_0)
    t_cal = time.perf_counter()
    z_u_ref = jnp.asarray(z_bar_ref[u_ord_np], dtype=jnp.float64)
    rng_cal = np.random.default_rng(960_000 + int(config.seed) * 97)
    key_cal = jr.key(961_000 + int(config.seed) * 97)
    key_cal, ki0 = jr.split(key_cal)
    zm = d8_sample_ref(ki0, ref, prefix=(M,)) if ref is not None else sample_std_normal_params(ki0, I, J, D, prefix=(M,))
    psi_m, phi_m, l0_m, lpk_m = eval_pop_jit(zm, z_u_ref)
    leu = jnp.full((I,), math.log(config.eps_init), dtype=jnp.float64)
    lev = jnp.full((J,), math.log(config.eps_init), dtype=jnp.float64)

    taus_0 = [0.0]
    k_hist_0, leu_hist_0, lev_hist_0, om_hist_0 = [], [], [], []
    tau_cur = 0.0
    while tau_cur < 1.0 - 1e-12 and len(k_hist_0) < config.max_stages:
        tau_next, w_norm, _, _ = _bisect_next_tau(
            np.asarray(psi_m), np.asarray(l0_m), np.asarray(lpk_m), tau_cur, config.ess_target, ref,
        )
        anc = jnp.asarray(_systematic_resample_k_np(w_norm, M, rng_cal), dtype=jnp.int32)
        zm = jax.tree_util.tree_map(lambda a: a[anc], zm)
        phi_m = phi_m[anc]
        om_t = jax.tree_util.tree_map(
            lambda x: x[0], omega_from_d_blend_v3(d_blend, jnp.array([tau_next], dtype=jnp.float64), config.lam_over_n, ref=ref)
        )
        k_s = _k_for_tau(tau_next)
        for rk_i in range(k_s):
            key_cal, ks = jr.split(key_cal)
            do_i, do_5, do_4 = _sweep_flags(rk_i, k_s, is_stage=True)
            zm, phi_m, psi_m, _, l0_m, lpk_m, leu, lev = sweep_pop_jit(
                zm, phi_m, z_u_ref, jnp.float64(tau_next), om_t, leu, lev,
                (alr_adapt if rk_i == 0 else alr_zero), ks, do_i, do_5, do_4,
            )
        taus_0.append(float(tau_next))
        k_hist_0.append(k_s)
        leu_hist_0.append(leu)
        lev_hist_0.append(lev)
        om_hist_0.append(om_t)
        tau_cur = tau_next
    for ai in range(config.n_adapt_cold):
        key_cal, ks = jr.split(key_cal)
        do_i, do_5, do_4 = _sweep_flags(ai, config.n_adapt_cold, is_stage=False)
        zm, phi_m, psi_m, _, l0_m, lpk_m, leu, lev = sweep_pop_jit(
            zm, phi_m, z_u_ref, tau1, om1, leu, lev, alr_adapt, ks, do_i, do_5, do_4,
        )
    leu_cold_0, lev_cold_0 = leu, lev
    jax.block_until_ready(psi_m)
    print(f"  [{label}] Cal pop done | stages={len(k_hist_0)} | t={time.perf_counter()-t_cal:.1f}s", flush=True)

    # Step 2: Strictly non-adaptive Forward SMC on each z_l in z_list (l = 0..L-1)
    S_0 = len(taus_0) - 1
    lam_tot = float(config.lam_over_n) * float(ds.n_train)
    mu_list = np.zeros((L, ds.n_train), dtype=np.float64)
    pv_list = np.zeros((L, va.n, 5), dtype=np.float64)
    pt_list = np.zeros((L, te.n, 5), dtype=np.float64)
    logZ_list = np.zeros((L,), dtype=np.float64)
    dual_list = np.zeros((L,), dtype=np.float64)
    single_gaps = np.zeros((L,), dtype=np.float64)
    single_test_nlls = np.zeros((L,), dtype=np.float64)
    min_ess_list = []
    rev_gap_0 = float("nan")

    for l_idx in range(L):
        t_l = time.perf_counter()
        z_l = np.maximum(np.asarray(z_list[l_idx], dtype=np.float64), config.z_floor)
        z_u_l = jnp.asarray(z_l[u_ord_np], dtype=jnp.float64)
        rng_l = np.random.default_rng(965_000 + int(config.seed) * 1009 + l_idx * 41)
        key_l = jr.key(966_000 + int(config.seed) * 1009 + l_idx * 41)
        key_l, ki_l = jr.split(key_l)

        zm = d8_sample_ref(ki_l, ref, prefix=(M,)) if ref is not None else sample_std_normal_params(ki_l, I, J, D, prefix=(M,))
        psi_m, phi_m, l0_m, lpk_m = eval_pop_jit(zm, z_u_l)
        logZ_l = 0.0
        min_ess = 1.0
        for s in range(S_0):
            w_norm, ess_r, lzi = _eval_fixed_tau_step(
                np.asarray(psi_m), np.asarray(l0_m), np.asarray(lpk_m), taus_0[s], taus_0[s + 1], ref,
            )
            logZ_l += lzi
            min_ess = min(min_ess, ess_r)
            anc = jnp.asarray(_systematic_resample_k_np(w_norm, M, rng_l), dtype=jnp.int32)
            zm = jax.tree_util.tree_map(lambda a: a[anc], zm)
            phi_m = phi_m[anc]
            k_s = k_hist_0[s]
            for rk_i in range(k_s):
                key_l, ks = jr.split(key_l)
                do_i, do_5, do_4 = _sweep_flags(rk_i, k_s, is_stage=True)
                zm, phi_m, psi_m, _, l0_m, lpk_m, _, _ = sweep_pop_jit(
                    zm, phi_m, z_u_l, jnp.float64(taus_0[s + 1]), om_hist_0[s],
                    leu_hist_0[s], lev_hist_0[s], alr_zero, ks, do_i, do_5, do_4,
                )

        # Frozen cold equilibration & collection
        for ei in range(config.n_equil_cold):
            key_l, ks = jr.split(key_l)
            do_i, do_5, do_4 = _sweep_flags(ei, config.n_equil_cold, is_stage=False)
            zm, phi_m, psi_m, _, l0_m, lpk_m, _, _ = sweep_pop_jit(
                zm, phi_m, z_u_l, tau1, om1, leu_cold_0, lev_cold_0, alr_zero, ks, do_i, do_5, do_4,
            )

        phi_acc = np.zeros((sbd_base.n,), dtype=np.float64)
        pv_acc = np.zeros((va.n, 5), dtype=np.float64)
        pt_acc = np.zeros((te.n, 5), dtype=np.float64)
        snap_c = 0
        pcnt = 0
        for ki in range(config.n_keep_cold):
            key_l, ks = jr.split(key_l)
            do_i, do_5, do_4 = _sweep_flags(ki, config.n_keep_cold, is_stage=False)
            zm, phi_m, psi_m, phi_mean, l0_m, lpk_m, _, _ = sweep_pop_jit(
                zm, phi_m, z_u_l, tau1, om1, leu_cold_0, lev_cold_0, alr_zero, ks, do_i, do_5, do_4,
            )
            if (ki + 1) % config.cold_thin == 0:
                phi_acc += np.asarray(phi_mean, dtype=np.float64)
                snap_c += 1
            if (ki + 1) % config.pred_stride == 0:
                pvc, ptc = eval_pop_pred_jit(zm)
                pv_acc += np.asarray(pvc, dtype=np.float64)
                pt_acc += np.asarray(ptc, dtype=np.float64)
                pcnt += 1

        jax.block_until_ready(psi_m)
        mu_l = (phi_acc / float(snap_c))[orig_from_u_np]
        pv_l = pv_acc / float(max(pcnt, 1))
        pt_l = pt_acc / float(max(pcnt, 1))
        mu_list[l_idx] = mu_l
        pv_list[l_idx] = pv_l
        pt_list[l_idx] = pt_l
        logZ_list[l_idx] = logZ_l
        dual_list[l_idx] = float(1.0 - logZ_l / lam_tot - np.mean(np.log(z_l)))
        single_gaps[l_idx] = float(_D_L(mu_l, z_l))
        single_test_nlls[l_idx] = float(-np.mean(np.log(np.maximum(pt_l[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
        min_ess_list.append(min_ess)

        # Run Reverse SMC sandwich on l_idx == 0 to verify zero hysteresis on frozen schedule!
        if config.run_sandwich and l_idx == 0:
            rng_r = np.random.default_rng(968_000 + int(config.seed) * 1009)
            key_r = jr.key(969_000 + int(config.seed) * 1009)
            zm_r, pm_r, psi_r, l0_r, lpk_r = zm, phi_m, psi_m, l0_m, lpk_m
            logZ_inv = 0.0
            for s in range(S_0 - 1, -1, -1):
                w_norm, _, lzi_inv = _eval_fixed_tau_step(
                    np.asarray(psi_r), np.asarray(l0_r), np.asarray(lpk_r), taus_0[s + 1], taus_0[s], ref,
                )
                logZ_inv += lzi_inv
                if s > 0:
                    anc = jnp.asarray(_systematic_resample_k_np(w_norm, M, rng_r), dtype=jnp.int32)
                    zm_r = jax.tree_util.tree_map(lambda a: a[anc], zm_r)
                    pm_r = pm_r[anc]
                    k_s = k_hist_0[s - 1]
                    for rk_i in range(k_s):
                        key_r, ks = jr.split(key_r)
                        do_i, do_5, do_4 = _sweep_flags(rk_i, k_s, is_stage=True)
                        zm_r, pm_r, psi_r, _, l0_r, lpk_r, _, _ = sweep_pop_jit(
                            zm_r, pm_r, z_u_l, jnp.float64(taus_0[s]), om_hist_0[s - 1],
                            leu_hist_0[s - 1], lev_hist_0[s - 1], alr_zero, ks, do_i, do_5, do_4,
                        )
            rev_gap_0 = float(-logZ_inv - logZ_l)

        print(
            f"  [{label}] tilt {l_idx+1}/{L} | minESS={min_ess:.2f} logZ={logZ_l:.2f} D/lam={dual_list[l_idx]:.6f} "
            f"| G_single={single_gaps[l_idx]:.3e} testNLL={single_test_nlls[l_idx]:.5f} | t={time.perf_counter()-t_l:.1f}s",
            flush=True,
        )

    # Pool mixture Q_bar_tilt = (1/L) sum_l Q_{z_l}
    mu_mix = np.mean(mu_list, axis=0)
    P_val_mix = np.mean(pv_list, axis=0)
    P_test_mix = np.mean(pt_list, axis=0)
    val_eval = _clean_eval_scalars(evaluate_predictions(P_val_mix, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    test_eval = _clean_eval_scalars(evaluate_predictions(P_test_mix, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))

    # Exact Jensen log-loss gain & primal-dual suboptimality upper bound!
    L_singles = np.array([-np.mean(np.log(np.maximum(mu_list[l], 1e-300))) for l in range(L)], dtype=np.float64)
    L_mix = float(-np.mean(np.log(np.maximum(mu_mix, 1e-300))))
    jensen_train_gain = float(np.mean(L_singles) - L_mix)
    jensen_test_gain = float(np.mean(single_test_nlls) - test_eval["nll"])

    # Upper bound on (J(Q_bar_tilt) - J(Q*)) / lam using max_l D(z_l)/lam as dual LB:
    # (J(Q_bar_tilt) - J(Q*))/lam <= mean(G_l) - jensen_train_gain - (max(D_l) - mean(D_l))
    dual_ref_lb = float(np.max(dual_list))
    primal_subopt_ub = float(np.mean(single_gaps) - jensen_train_gain - (dual_ref_lb - np.mean(dual_list)))
    # Also compute gap D_L(mu_mix, z_bar_ref) directly!
    gap_mix_vs_zbar = float(_D_L(mu_mix, np.maximum(z_bar_ref, config.z_floor)))

    wall = time.perf_counter() - t0
    print(
        f"[{label}] DONE | Mix testNLL={test_eval['nll']:.5f} (mean single={single_test_nlls.mean():.5f}, "
        f"Jensen test gain={jensen_test_gain:+.5f}) | D_L(mu_mix, z_bar)={gap_mix_vs_zbar:.3e} | "
        f"Primal subopt UB={primal_subopt_ub:.3e} (mean single G={single_gaps.mean():.3e}, "
        f"Jensen train gain={jensen_train_gain:.3e}) | sw_gap_0={rev_gap_0:+.2f} nats | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "label": label,
        "L": L,
        "lam_over_n": float(config.lam_over_n),
        "val_eval": val_eval,
        "test_eval": test_eval,
        "single_test_nlls": single_test_nlls.tolist(),
        "mean_single_test_nll": float(np.mean(single_test_nlls)),
        "jensen_test_gain": jensen_test_gain,
        "single_gaps": single_gaps.tolist(),
        "mean_single_gap": float(np.mean(single_gaps)),
        "jensen_train_gain": jensen_train_gain,
        "gap_mix_vs_zbar": gap_mix_vs_zbar,
        "dual_per_lam_list": dual_list.tolist(),
        "logZ_list": logZ_list.tolist(),
        "primal_subopt_ub_per_lam": primal_subopt_ub,
        "sandwich_gap_tilt0_nats": rev_gap_0,
        "min_ess_list": min_ess_list,
        "wall_seconds": float(wall),
        "mu_mix": mu_mix,
        "P_val": P_val_mix,
        "P_test": P_test_mix,
    }
