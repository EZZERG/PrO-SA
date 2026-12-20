"""Calibrated v2 Baselines for MovieLens-1M PrO-EFP:
  1. `PS-MCMC-Bipartite-PiG`: Exact 1-to-1 matched-kernel Particle-in-Gibbs targeting Pi_{n, N}
     using whitened exact-prior-split (D+1)-D Bipartite Block `inf-GHMC` + blended Fisher metric
     + symmetric step jitter + zero-cost gauge Moves 3--4.
  2. `PS-MCMC-Joint`: Standard global-HMC PS-MCMC targeting Pi_{n, N} jointly over all N * p_theta
     coordinates simultaneously with exact-prior-split `inf-GHMC` + blended Fisher metric + gauge moves.
  3. `Tempered-Bayes`: Exact power posterior Pi(theta) * prod_e p(y_e | theta)^eta via whitened
     Bipartite `inf-GHMC` (with validation-only eta selection).

All three respect arbitrary calibrated `PriorSpec` cutpoints & sigma0 via `build_edges_for_prior`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.model import (
    INV_SQRT2,
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    ordinal_all_class_probs,
    ordinal_logp_and_dlogp_dm,
    ordinal_prob_from_scores,
)
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    LikelihoodKind,
    _apply_gauge_whitened,
    _edge_grad_weight_f32,
    _edge_grad_weight_f64,
    _eval_pred_batch,
    _feature_from_scores,
    _latent_scores_zeta,
    bregman_d_l,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    unwhiten,
)


def _ord_prob_and_dprob_f64(m: jnp.ndarray, edges: DeviceEdges, sigma0: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact IEEE float64 (p_e(m), dp_e/dm) for Ordinal Probit."""
    inv_s0 = 1.0 / float(sigma0)
    u_hi = (edges.tau_hi - m) * inv_s0
    u_lo = (edges.tau_lo - m) * inv_s0
    p = ordinal_prob_from_scores(m, edges, sigma0=sigma0)
    phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
    dp_dm = -inv_s0 * (phi_hi - phi_lo)
    return p, dp_dm


def _ord_prob_and_dprob_f32(m32: jnp.ndarray, edges: DeviceEdges, sigma0: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Branch-safe IEEE float32 (no TF32) (p_e(m), dp_e/dm) for reversible inner PS-MCMC leapfrog."""
    inv_s0 = jnp.float32(1.0 / float(sigma0))
    s = jnp.float32(INV_SQRT2)
    c = jnp.float32(INV_SQRT2PI)
    u_hi = (edges.tau_hi.astype(jnp.float32) - m32) * inv_s0
    u_lo = (edges.tau_lo.astype(jnp.float32) - m32) * inv_s0
    flip = ((u_lo > jnp.float32(0.0)) & (~edges.is_c1)) | edges.is_c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * s
    arg2 = jnp.where(flip, u_hi, -u_lo) * s
    e1 = erfc(arg1)
    e2 = jnp.where(edges.is_c15, jnp.float32(0.0), erfc(arg2))
    p = jnp.maximum(jnp.float32(0.5) * (e1 - e2), jnp.float32(0.0))
    phi_hi = jnp.where(edges.is_c5, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_hi * u_hi))
    phi_lo = jnp.where(edges.is_c1, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_lo * u_lo))
    dp_dm = -inv_s0 * (phi_hi - phi_lo)
    return p, dp_dm


def _ps_edge_grad_f64(
    m: jnp.ndarray,
    s_other: jnp.ndarray,
    lam_over_n: float,
    edges: DeviceEdges,
    sigma0: float,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """Exact IEEE float64 d/dm_e [ (lam/n) * log(s_other_e + phi_e(m_e)) ]."""
    if likelihood == "ordinal":
        phi, dphi = _ord_prob_and_dprob_f64(m, edges, sigma0)
    else:
        inv_s0 = 1.0 / float(sigma0)
        r = (edges.y_int.astype(jnp.float64) - m) * inv_s0
        phi = jnp.exp(-0.5 * r * r)
        dphi = inv_s0 * r * phi
    denom = jnp.maximum(s_other + phi, 1e-300)
    return (float(lam_over_n) / denom) * dphi


def _ps_edge_grad_f32(
    m32: jnp.ndarray,
    s_other32: jnp.ndarray,
    lam_over_n: float,
    edges: DeviceEdges,
    sigma0: float,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """IEEE float32 (no TF32) reversible inner leapfrog gradient for PS-MCMC."""
    if likelihood == "ordinal":
        phi, dphi = _ord_prob_and_dprob_f32(m32, edges, sigma0)
    else:
        inv_s0 = jnp.float32(1.0 / float(sigma0))
        r = (edges.y_int.astype(jnp.float32) - m32) * inv_s0
        phi = jnp.exp(jnp.float32(-0.5) * r * r)
        dphi = inv_s0 * r * phi
    denom = jnp.maximum(s_other32 + phi, jnp.float32(1e-30))
    return (jnp.float32(lam_over_n) / denom) * dphi


# ---------------------------------------------------------------------------
# 1. Exact Matched-Kernel `PS-MCMC-Bipartite-PiG` (Whitened Bipartite inf-GHMC)
# ---------------------------------------------------------------------------


def ps_bipartite_inf_ghmc_step(
    zeta: OrdinalParams,
    phi_cur: jnp.ndarray,
    s_other: jnp.ndarray,        # (n_train,) = sum_{m != k} phi_e(zeta_m)
    lam_over_n: float,
    omega: BipartiteOmega,
    eps_u: jnp.ndarray,          # (I,)
    eps_v: jnp.ndarray,          # (J,)
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    likelihood: LikelihoodKind = "ordinal",
    l_lf: int = 3,
    step_jitter: float = 0.15,
    fast_f32_grad: bool = False,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact conditional whitened (D+1)-D Bipartite Block `inf-GHMC` for particle k in Pi_{n, N}:
        log p(zeta_k | zeta_{-k}) = -0.5 * ||zeta_k||^2 + (lam/n) * sum_e log(s_other_e + phi_e(zeta_k)).
    Exact H_0 cos/sin rotations, symmetric jitter, strict IEEE float64 per-node Horowitz MH.
    Returns: (zeta_new, phi_new, ap_u (I,), ap_v (J,)).
    """
    I, J = edges.I, edges.J
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    lon = float(lam_over_n)
    k_u, k_v = jr.split(key, 2)

    # ---------------- Half-Sweep 1: Users (a_i, u_i) | (b, V) ----------------
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    eu = eps_u * jr.uniform(k_ju, shape=(I,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64) if step_jitter > 0.0 else eps_u
    half_eu = 0.5 * eu
    cs_a, sn_a = jnp.cos(omega.a * eu), jnp.sin(omega.a * eu)
    cs_u, sn_u = jnp.cos(omega.u * eu)[:, None], jnp.sin(omega.u * eu)[:, None]

    b_const_e = edges.mu0 + sb * zeta.b[edges.j_idx]
    zV_e = zeta.V[edges.j_idx]
    m_cur = b_const_e + sb * zeta.a[edges.i_idx] + g2 * jnp.sum(zeta.U[edges.i_idx] * zV_e, axis=-1)

    if fast_f32_grad:
        b_const32 = b_const_e.astype(jnp.float32)
        zV_e32 = zV_e.astype(jnp.float32)
        s_oth32 = s_other.astype(jnp.float32)
        sb32, g2_32 = jnp.float32(sb), jnp.float32(g2)

        def _u_grad(za_c, zU_c, m_c, use_m: bool):
            m32 = m_c.astype(jnp.float32) if use_m else (
                b_const32 + sb32 * za_c.astype(jnp.float32)[edges.i_idx]
                + g2_32 * jnp.sum(zU_c.astype(jnp.float32)[edges.i_idx] * zV_e32, axis=-1)
            )
            w32 = _ps_edge_grad_f32(m32, s_oth32, lon, edges, prior.sigma0, likelihood)
            ga = (sb32 * jax.ops.segment_sum(w32, edges.i_idx, num_segments=I)).astype(jnp.float64)
            gU = (g2_32 * jax.ops.segment_sum(w32[:, None] * zV_e32, edges.i_idx, num_segments=I)).astype(jnp.float64)
            return ga, gU
    else:
        def _u_grad(za_c, zU_c, m_c, use_m: bool):
            m_use = m_c if use_m else (b_const_e + sb * za_c[edges.i_idx] + g2 * jnp.sum(zU_c[edges.i_idx] * zV_e, axis=-1))
            w = _ps_edge_grad_f64(m_use, s_other, lon, edges, prior.sigma0, likelihood)
            ga = sb * jax.ops.segment_sum(w, edges.i_idx, num_segments=I)
            gU = g2 * jax.ops.segment_sum(w[:, None] * zV_e, edges.i_idx, num_segments=I)
            return ga, gU

    psi0_u = lon * jax.ops.segment_sum(jnp.log(jnp.maximum(s_other + phi_cur, 1e-300)), edges.i_idx, num_segments=I)
    pa0 = jr.normal(k_pa, shape=zeta.a.shape, dtype=jnp.float64)
    pU0 = jr.normal(k_pU, shape=zeta.U.shape, dtype=jnp.float64)
    H0_u = 0.5 * (zeta.a * zeta.a + jnp.sum(zeta.U * zeta.U, axis=-1) + pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1)) - psi0_u

    ga0, gU0 = _u_grad(zeta.a, zeta.U, m_cur, True)
    pa = pa0 + half_eu * (omega.a * ga0)
    pU = pU0 + (half_eu * omega.u)[:, None] * gU0
    za_c, zU_c = zeta.a, zeta.U

    def _lf_u(carry, _):
        zac, zUc, pac, pUc = carry
        zan = cs_a * zac + sn_a * pac
        pan = -sn_a * zac + cs_a * pac
        zUn = cs_u * zUc + sn_u * pUc
        pUn = -sn_u * zUc + cs_u * pUc
        gan, gUn = _u_grad(zan, zUn, m_cur, False)
        return (zan, zUn, pan + eu * (omega.a * gan), pUn + (eu * omega.u)[:, None] * gUn), None

    if l_lf > 1:
        (za_c, zU_c, pa, pU), _ = jax.lax.scan(_lf_u, (za_c, zU_c, pa, pU), None, length=l_lf - 1)

    za_p = cs_a * za_c + sn_a * pa
    pa_p = -sn_a * za_c + cs_a * pa
    zU_p = cs_u * zU_c + sn_u * pU
    pU_p = -sn_u * zU_c + cs_u * pU

    m_pu = b_const_e + sb * za_p[edges.i_idx] + g2 * jnp.sum(zU_p[edges.i_idx] * zV_e, axis=-1)
    phi_pu = _feature_from_scores(m_pu, edges, prior.sigma0, likelihood)
    ga_p, gU_p = _u_grad(za_p, zU_p, m_pu, True)
    pa_p = pa_p + half_eu * (omega.a * ga_p)
    pU_p = pU_p + (half_eu * omega.u)[:, None] * gU_p

    psi_pu = lon * jax.ops.segment_sum(jnp.log(jnp.maximum(s_other + phi_pu, 1e-300)), edges.i_idx, num_segments=I)
    Hp_u = 0.5 * (za_p * za_p + jnp.sum(zU_p * zU_p, axis=-1) + pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1)) - psi_pu
    log_a_u = H0_u - Hp_u
    valid_u = jnp.isfinite(log_a_u) & jnp.isfinite(Hp_u) & jnp.isfinite(za_p) & jnp.all(jnp.isfinite(zU_p), axis=-1)
    ap_u = jnp.where(valid_u, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_u, 0.0))), 0.0)
    acc_u = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64) < ap_u

    za_mid = jnp.where(acc_u, za_p, zeta.a)
    zU_mid = jnp.where(acc_u[:, None], zU_p, zeta.U)
    acc_u_e = acc_u[edges.i_idx]
    m_mid = jnp.where(acc_u_e, m_pu, m_cur)
    phi_mid = jnp.where(acc_u_e, phi_pu, phi_cur)

    # ---------------- Half-Sweep 2: Items (b_j, v_j) | (za_mid, zU_mid) ----------------
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    ev = eps_v * jr.uniform(k_jv, shape=(J,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64) if step_jitter > 0.0 else eps_v
    half_ev = 0.5 * ev
    cs_b, sn_b = jnp.cos(omega.b * ev), jnp.sin(omega.b * ev)
    cs_v, sn_v = jnp.cos(omega.v * ev)[:, None], jnp.sin(omega.v * ev)[:, None]

    a_const_e = edges.mu0 + sb * za_mid[edges.i_idx]
    zU_e = zU_mid[edges.i_idx]

    if fast_f32_grad:
        a_const32 = a_const_e.astype(jnp.float32)
        zU_e32 = zU_e.astype(jnp.float32)

        def _v_grad(zb_c, zV_c, m_c, use_m: bool):
            m32 = m_c.astype(jnp.float32) if use_m else (
                a_const32 + sb32 * zb_c.astype(jnp.float32)[edges.j_idx]
                + g2_32 * jnp.sum(zU_e32 * zV_c.astype(jnp.float32)[edges.j_idx], axis=-1)
            )
            w32 = _ps_edge_grad_f32(m32, s_oth32, lon, edges, prior.sigma0, likelihood)
            gb = (sb32 * jax.ops.segment_sum(w32, edges.j_idx, num_segments=J)).astype(jnp.float64)
            gV = (g2_32 * jax.ops.segment_sum(w32[:, None] * zU_e32, edges.j_idx, num_segments=J)).astype(jnp.float64)
            return gb, gV
    else:
        def _v_grad(zb_c, zV_c, m_c, use_m: bool):
            m_use = m_c if use_m else (a_const_e + sb * zb_c[edges.j_idx] + g2 * jnp.sum(zU_e * zV_c[edges.j_idx], axis=-1))
            w = _ps_edge_grad_f64(m_use, s_other, lon, edges, prior.sigma0, likelihood)
            gb = sb * jax.ops.segment_sum(w, edges.j_idx, num_segments=J)
            gV = g2 * jax.ops.segment_sum(w[:, None] * zU_e, edges.j_idx, num_segments=J)
            return gb, gV

    psi0_v = lon * jax.ops.segment_sum(jnp.log(jnp.maximum(s_other + phi_mid, 1e-300)), edges.j_idx, num_segments=J)
    pb0 = jr.normal(k_pb, shape=zeta.b.shape, dtype=jnp.float64)
    pV0 = jr.normal(k_pV, shape=zeta.V.shape, dtype=jnp.float64)
    H0_v = 0.5 * (zeta.b * zeta.b + jnp.sum(zeta.V * zeta.V, axis=-1) + pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1)) - psi0_v

    gb0, gV0 = _v_grad(zeta.b, zeta.V, m_mid, True)
    pb = pb0 + half_ev * (omega.b * gb0)
    pV = pV0 + (half_ev * omega.v)[:, None] * gV0
    zb_c, zV_c = zeta.b, zeta.V

    def _lf_v(carry, _):
        zbc, zVc, pbc, pVc = carry
        zbn = cs_b * zbc + sn_b * pbc
        pbn = -sn_b * zbc + cs_b * pbc
        zVn = cs_v * zVc + sn_v * pVc
        pVn = -sn_v * zVc + cs_v * pVc
        gbn, gVn = _v_grad(zbn, zVn, m_mid, False)
        return (zbn, zVn, pbn + ev * (omega.b * gbn), pVn + (ev * omega.v)[:, None] * gVn), None

    if l_lf > 1:
        (zb_c, zV_c, pb, pV), _ = jax.lax.scan(_lf_v, (zb_c, zV_c, pb, pV), None, length=l_lf - 1)

    zb_p = cs_b * zb_c + sn_b * pb
    pb_p = -sn_b * zb_c + cs_b * pb
    zV_p = cs_v * zV_c + sn_v * pV
    pV_p = -sn_v * zV_c + cs_v * pV

    m_pv = a_const_e + sb * zb_p[edges.j_idx] + g2 * jnp.sum(zU_e * zV_p[edges.j_idx], axis=-1)
    phi_pv = _feature_from_scores(m_pv, edges, prior.sigma0, likelihood)
    gb_p, gV_p = _v_grad(zb_p, zV_p, m_pv, True)
    pb_p = pb_p + half_ev * (omega.b * gb_p)
    pV_p = pV_p + (half_ev * omega.v)[:, None] * gV_p

    psi_pv = lon * jax.ops.segment_sum(jnp.log(jnp.maximum(s_other + phi_pv, 1e-300)), edges.j_idx, num_segments=J)
    Hp_v = 0.5 * (zb_p * zb_p + jnp.sum(zV_p * zV_p, axis=-1) + pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1)) - psi_pv
    log_a_v = H0_v - Hp_v
    valid_v = jnp.isfinite(log_a_v) & jnp.isfinite(Hp_v) & jnp.isfinite(zb_p) & jnp.all(jnp.isfinite(zV_p), axis=-1)
    ap_v = jnp.where(valid_v, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_v, 0.0))), 0.0)
    acc_v = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64) < ap_v

    zb_new = jnp.where(acc_v, zb_p, zeta.b)
    zV_new = jnp.where(acc_v[:, None], zV_p, zeta.V)
    phi_new = jnp.where(acc_v[edges.j_idx], phi_pv, phi_mid)
    return OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new), phi_new, ap_u, ap_v


@dataclass(frozen=True)
class PSMCMCBipartiteConfig:
    n_particles: int = 8
    lam_over_n: float = 0.186835
    n_iters: int = 6_000
    wall_budget_seconds: Optional[float] = None
    l_lf: int = 3
    step_jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.70
    adapt_frac: float = 0.40
    adapt_sigma: bool = True
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = True
    pred_stride: int = 5
    chunk_size: int = 50
    log_every: int = 1_000
    short_window: int = 500
    record_online_trace: bool = False
    seed: int = 0


def run_ps_mcmc_bipartite_pig(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: PSMCMCBipartiteConfig,
    label: str = "PS-MCMC-Bipartite-PiG",
) -> Dict[str, Any]:
    """Run exact matched-kernel `PS-MCMC-Bipartite-PiG` targeting Pi_{n, N} for either fixed
    `n_iters` sweeps OR `wall_budget_seconds` (excluding JIT compilation), averaging predictions
    and induced empirical mixture z_bar strictly over the last third [2B/3, B].
    """
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    chunk_size = int(config.chunk_size)
    lon = float(config.lam_over_n)
    # Exact McLatchie et al. (2026) Product-Space target Pi_{n, N}:
    # log Pi_{n, N} = sum_k log Pi(theta_k) + (N * lam / n) * sum_e log(mean_m phi_e(theta_m))
    # => per-particle conditional curvature scales as (N * lam / n) / N = lam / n!
    coeff_n_lam = float(N) * lon

    key = jr.key(950_000 + int(config.seed) * 73 + N * 13 + D * 5)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))

    @jax.jit
    def _compute_phi_bank(bk: OrdinalParams) -> jnp.ndarray:
        def body(_, z1):
            return None, _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, config.likelihood)
        _, phis = jax.lax.scan(body, None, bk)
        return phis  # (N, n_train)

    @partial(jax.jit, static_argnames=("adapt_eps",))
    def run_chunk(
        bk0: OrdinalParams,
        leu0: jnp.ndarray,
        lev0: jnp.ndarray,
        om: BipartiteOmega,
        step_off: jnp.ndarray,
        rng_k: jax.Array,
        adapt_eps: bool,
    ):
        phi0 = _compute_phi_bank(bk0)
        s_tot0 = jnp.sum(phi0, axis=0)

        def sweep_body(carry, loc_i):
            bk, phib, s_tot, leu, lev = carry
            t = step_off + loc_i
            do_g = ((t + 1) % config.k_gauge) == 0
            ks_p = jr.split(jr.fold_in(rng_k, loc_i), N)
            eu, ev = jnp.exp(leu), jnp.exp(lev)

            def part_body(pcarry, k_idx):
                bkc, phic, stc, apu_s, apv_s = pcarry
                zk = jax.tree_util.tree_map(lambda x: x[k_idx], bkc)
                pk = phic[k_idx]
                s_oth = jnp.maximum(stc - pk, 0.0)
                kh, kg = jr.split(ks_p[k_idx], 2)
                zn, pn, apu, apv = ps_bipartite_inf_ghmc_step(
                    zk, pk, s_oth, coeff_n_lam, om, eu, ev, tr, prior, kh,
                    likelihood=config.likelihood, l_lf=config.l_lf,
                    step_jitter=config.step_jitter, fast_f32_grad=config.fast_f32_grad,
                )
                zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                bk_n = jax.tree_util.tree_map(lambda arr, val: arr.at[k_idx].set(val), bkc, zn)
                phi_n = phic.at[k_idx].set(pn)
                st_n = s_oth + pn
                return (bk_n, phi_n, st_n, apu_s + apu, apv_s + apv), None

            (bk_f, phi_f, st_f, apu_sum, apv_sum), _ = jax.lax.scan(
                part_body,
                (bk, phib, s_tot, jnp.zeros((I,), dtype=jnp.float64), jnp.zeros((J,), dtype=jnp.float64)),
                jnp.arange(N, dtype=jnp.int32),
            )
            apu_m, apv_m = apu_sum / float(N), apv_sum / float(N)
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 25.0)
                leu_n = jnp.clip(leu + eta * (apu_m - config.target_accept), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + eta * (apv_m - config.target_accept), math.log(1e-3), math.log(3.0))
            else:
                leu_n, lev_n = leu, lev

            m1_a = jnp.mean(bk_f.a, axis=0)
            m2_a = jnp.mean(bk_f.a * bk_f.a, axis=0)
            m1_b = jnp.mean(bk_f.b, axis=0)
            m2_b = jnp.mean(bk_f.b * bk_f.b, axis=0)
            return (bk_f, phi_f, st_f, leu_n, lev_n), (
                st_f / float(N), jnp.mean(apu_m), jnp.mean(apv_m), m1_a, m2_a, m1_b, m2_b
            )

        (bk_out, _, _, leu_out, lev_out), (z_hats, apus, apvs, m1a, m2a, m1b, m2b) = jax.lax.scan(
            sweep_body, (bk0, phi0, s_tot0, leu0, lev0), jnp.arange(chunk_size, dtype=jnp.int64)
        )
        # Evaluate predictions on final bank of chunk (or stride)
        pv1, pv2 = _eval_pred_batch(bk_out, va, prior, config.likelihood)
        pt1, pt2 = _eval_pred_batch(bk_out, te, prior, config.likelihood)
        return (
            bk_out, leu_out, lev_out, jnp.mean(z_hats, axis=0), pv1, pv2, pt1, pt2,
            jnp.mean(apus), jnp.mean(apvs),
            jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
            jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
        )

    log_eu = jnp.full((I,), math.log(config.eps_init), dtype=jnp.float64)
    log_ev = jnp.full((J,), math.log(config.eps_init), dtype=jnp.float64)

    # Warmup compile both adapt_eps=True and False BEFORE wall clock starts!
    key, k_w1, k_w2 = jr.split(key, 3)
    w_out = run_chunk(bank0, log_eu, log_ev, om1, jnp.int64(0), k_w1, True)
    jax.block_until_ready(w_out[8])
    w_out2 = run_chunk(bank0, log_eu, log_ev, om1, jnp.int64(0), k_w2, False)
    jax.block_until_ready(w_out2[8])

    t0 = time.perf_counter()
    bank = bank0
    pv_s = (va.n, 5) if config.likelihood == "ordinal" else (va.n,)
    pt_s = (te.n, 5) if config.likelihood == "ordinal" else (te.n,)

    # Store per-chunk prefix sums so we can extract exact last-third [2B/3, B] in wall-clock or step mode!
    z_cum = np.zeros((tr.n,), dtype=np.float64)
    pv1_cum = np.zeros(pv_s, dtype=np.float64)
    pv2_cum = np.zeros((va.n,), dtype=np.float64)
    pt1_cum = np.zeros(pt_s, dtype=np.float64)
    pt2_cum = np.zeros((te.n,), dtype=np.float64)
    snap_third = None

    m1a_acc = np.zeros((I,), dtype=np.float64); m2a_acc = np.zeros((I,), dtype=np.float64)
    m1b_acc = np.zeros((J,), dtype=np.float64); m2b_acc = np.zeros((J,), dtype=np.float64)
    m_cnt = 0
    metric_done = False

    wall_budget = config.wall_budget_seconds
    n_iters_max = int(config.n_iters)
    step = 0
    chunk_cnt = 0
    tail_apu, tail_apv = [], []
    gpu_wall_cum = 0.0

    from pro_efp.movielens.eval import OnlineOrdinalTraceTracker

    rec_trace = bool(config.record_online_trace) and (config.likelihood == "ordinal")
    tracker = (
        OnlineOrdinalTraceTracker(ds.test_y, n_iters_max, chunk_size, short_window=int(config.short_window))
        if rec_trace else None
    )
    if tracker is not None:
        pt0_j, _ = _eval_pred_batch(bank0, te, prior, config.likelihood)
        tracker.record_init(np.asarray(pt0_j, dtype=np.float64))

    while True:
        elapsed = time.perf_counter() - t0
        if wall_budget is not None:
            if elapsed >= wall_budget and chunk_cnt >= 3:
                break
            frac_done = elapsed / max(wall_budget, 1e-6)
        else:
            if step >= n_iters_max:
                break
            frac_done = float(step) / float(max(n_iters_max, 1))

        in_adapt = frac_done < float(config.adapt_frac)
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        bank, log_eu, log_ev, z_ch, pv1, pv2, pt1, pt2, apu_c, apv_c, m1a, m2a, m1b, m2b = run_chunk(
            bank, log_eu, log_ev, om1, jnp.int64(step), k_ch, in_adapt
        )
        jax.block_until_ready(apu_c)
        gpu_wall_cum += time.perf_counter() - t_c0
        step += chunk_size
        chunk_cnt += 1
        elapsed = time.perf_counter() - t0

        pv1_np = np.asarray(pv1, dtype=np.float64)
        pt1_np = np.asarray(pt1, dtype=np.float64)
        z_cum += np.asarray(z_ch, dtype=np.float64)
        pv1_cum += pv1_np
        pv2_cum += np.asarray(pv2, dtype=np.float64)
        pt1_cum += pt1_np
        pt2_cum += np.asarray(pt2, dtype=np.float64)
        if tracker is not None:
            tracker.update(step, gpu_wall_cum, pv1_np, pt1_np)

        if in_adapt and frac_done >= 0.10:
            m1a_acc += np.asarray(m1a); m2a_acc += np.asarray(m2a)
            m1b_acc += np.asarray(m1b); m2b_acc += np.asarray(m2b)
            m_cnt += 1
        if config.adapt_sigma and (not metric_done) and frac_done >= 0.28 and m_cnt > 0:
            va_e = np.maximum(m2a_acc / m_cnt - (m1a_acc / m_cnt) ** 2, 1e-5)
            vb_e = np.maximum(m2b_acc / m_cnt - (m1b_acc / m_cnt) ** 2, 1e-5)
            om0_a, om0_b = np.asarray(om1.a), np.asarray(om1.b)
            oma = np.clip(np.sqrt(0.5 * va_e + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
            omb = np.clip(np.sqrt(0.5 * vb_e + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
            om1 = BipartiteOmega(
                a=jnp.asarray(oma, dtype=jnp.float64), b=jnp.asarray(omb, dtype=jnp.float64),
                u=om1.u, v=om1.v,
            )
            metric_done = True

        frac_now = (elapsed / wall_budget) if (wall_budget is not None) else (float(step) / float(n_iters_max))
        if snap_third is None and frac_now >= (2.0 / 3.0):
            snap_third = (chunk_cnt, z_cum.copy(), pv1_cum.copy(), pv2_cum.copy(), pt1_cum.copy(), pt2_cum.copy())
        if snap_third is not None:
            tail_apu.append(float(apu_c)); tail_apv.append(float(apv_c))
        if (step % config.log_every == 0) or (wall_budget is not None and elapsed >= wall_budget):
            print(
                f"  [{label}] step={step:6d} | acc={float(apu_c):.3f}/{float(apv_c):.3f} | t={elapsed:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    if snap_third is not None and chunk_cnt > snap_third[0]:
        dc = float(chunk_cnt - snap_third[0])
        z_bar = (z_cum - snap_third[1]) / dc
        pv1_m = (pv1_cum - snap_third[2]) / dc
        pv2_m = (pv2_cum - snap_third[3]) / dc
        pt1_m = (pt1_cum - snap_third[4]) / dc
        pt2_m = (pt2_cum - snap_third[5]) / dc
    else:
        dc = float(max(1, chunk_cnt))
        z_bar = z_cum / dc
        pv1_m, pv2_m, pt1_m, pt2_m = pv1_cum / dc, pv2_cum / dc, pt1_cum / dc, pt2_cum / dc

    if config.likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m, 1e-300))))

    bk_th = unwhiten(bank, prior)
    print(
        f"[{label}] DONE | N={N} sweeps={step} | val={val_nll:.5f} test={test_nll:.5f} | "
        f"acc={np.mean(tail_apu) if tail_apu else float(apu_c):.3f}/{np.mean(tail_apv) if tail_apv else float(apv_c):.3f} | wall={wall:.1f}s",
        flush=True,
    )
    out: Dict[str, Any] = {
        "method": label, "likelihood": config.likelihood, "rank": D, "N": N, "sweeps": step,
        "lam_over_n": lon, "val_nll": val_nll, "test_nll": test_nll,
        "acc_u_tail": float(np.mean(tail_apu)) if tail_apu else float(apu_c),
        "acc_v_tail": float(np.mean(tail_apv)) if tail_apv else float(apv_c),
        "wall_seconds": float(wall), "gpu_wall_seconds": float(gpu_wall_cum),
        "z_bar": z_bar, "online_trace": tracker.rows if tracker is not None else None,
        "final_bank": (
            np.asarray(bk_th.a, dtype=np.float64), np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64), np.asarray(bk_th.V, dtype=np.float64),
        ),
    }
    if config.likelihood == "ordinal":
        out["P_val"] = pv1_m
        out["P_test"] = pt1_m
        if tracker is not None:
            pv_sh, pt_sh = tracker.get_short_preds()
            pv_ls, pt_ls = tracker.get_last_preds()
            out["P_val_short"] = pv_sh
            out["P_test_short"] = pt_sh
            out["P_val_last"] = pv_ls
            out["P_test_last"] = pt_ls
    else:
        out["p_dens_val"] = pv1_m; out["cdf_pit_val"] = pv2_m
        out["p_dens_test"] = pt1_m; out["cdf_pit_test"] = pt2_m
    return out


# ---------------------------------------------------------------------------
# 2. Standard-Kernel `PS-MCMC-Joint` (Global HMC on N * p_theta Space)
# ---------------------------------------------------------------------------


def ps_joint_inf_ghmc_step(
    bank: OrdinalParams,         # (N, ...)
    lam_over_n: float,
    omega: BipartiteOmega,       # (I/J,) shared across particles
    eps: jnp.ndarray,            # scalar global step size
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    likelihood: LikelihoodKind = "ordinal",
    l_lf: int = 3,
    step_jitter: float = 0.15,
    fast_f32_grad: bool = False,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray]:
    """Exact global whitened exact-prior-split `inf-GHMC` targeting Pi_{n, N}(zeta_1..zeta_N)
    jointly across all N * p_theta coordinates with a single global MH test.
    Returns: (bank_new, z_hat (n_train,), accept_prob).
    """
    I, J = edges.I, edges.J
    N = bank.a.shape[0]
    sb, g2, lon = float(prior.sigma_b), float(prior.gamma2), float(lam_over_n)
    k_j, k_pa, k_pb, k_pU, k_pV, k_acc = jr.split(key, 6)
    e = eps * jr.uniform(k_j, shape=(), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64) if step_jitter > 0.0 else eps
    half_e = 0.5 * e

    cs_a, sn_a = jnp.cos(omega.a * e)[None, :], jnp.sin(omega.a * e)[None, :]
    cs_b, sn_b = jnp.cos(omega.b * e)[None, :], jnp.sin(omega.b * e)[None, :]
    cs_u, sn_u = jnp.cos(omega.u * e)[None, :, None], jnp.sin(omega.u * e)[None, :, None]
    cs_v, sn_v = jnp.cos(omega.v * e)[None, :, None], jnp.sin(omega.v * e)[None, :, None]

    def _eval_pot_and_zhat(bk: OrdinalParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
        def body(_, z1):
            m1 = _latent_scores_zeta(z1, edges, prior)
            return None, _feature_from_scores(m1, edges, prior.sigma0, likelihood)
        _, phis = jax.lax.scan(body, None, bk)
        s_tot = jnp.sum(phis, axis=0)
        pot = lon * jnp.sum(jnp.log(jnp.maximum(s_tot, 1e-300)))
        return pot, s_tot / float(N)

    def _joint_grad(bk: OrdinalParams) -> OrdinalParams:
        if fast_f32_grad:
            sb32, g2_32 = jnp.float32(sb), jnp.float32(g2)

            def fwd(_, z1):
                m32 = _latent_scores_zeta(z1, edges, prior).astype(jnp.float32)
                p32, dp32 = _ord_prob_and_dprob_f32(m32, edges, prior.sigma0) if likelihood == "ordinal" else (
                    jnp.exp(jnp.float32(-0.5) * (((edges.y_int.astype(jnp.float32) - m32) * jnp.float32(1.0 / prior.sigma0)) ** 2)),
                    jnp.float32(1.0 / prior.sigma0) * ((edges.y_int.astype(jnp.float32) - m32) * jnp.float32(1.0 / prior.sigma0)) * jnp.exp(jnp.float32(-0.5) * (((edges.y_int.astype(jnp.float32) - m32) * jnp.float32(1.0 / prior.sigma0)) ** 2)),
                )
                return None, (p32, dp32)

            _, (p32_b, dp32_b) = jax.lax.scan(fwd, None, bk)
            inv_s32 = jnp.float32(lon) / jnp.maximum(jnp.sum(p32_b, axis=0), jnp.float32(1e-30))

            def bwd(_, inp):
                z1, dp32 = inp
                w32 = inv_s32 * dp32
                ga = (sb32 * jax.ops.segment_sum(w32, edges.i_idx, num_segments=I)).astype(jnp.float64)
                gb = (sb32 * jax.ops.segment_sum(w32, edges.j_idx, num_segments=J)).astype(jnp.float64)
                gU = (g2_32 * jax.ops.segment_sum(w32[:, None] * z1.V.astype(jnp.float32)[edges.j_idx], edges.i_idx, num_segments=I)).astype(jnp.float64)
                gV = (g2_32 * jax.ops.segment_sum(w32[:, None] * z1.U.astype(jnp.float32)[edges.i_idx], edges.j_idx, num_segments=J)).astype(jnp.float64)
                return None, OrdinalParams(a=ga, b=gb, U=gU, V=gV)

            _, grads = jax.lax.scan(bwd, None, (bk, dp32_b))
            return grads
        else:
            def fwd(_, z1):
                m = _latent_scores_zeta(z1, edges, prior)
                if likelihood == "ordinal":
                    p, dp = _ord_prob_and_dprob_f64(m, edges, prior.sigma0)
                else:
                    inv_s0 = 1.0 / float(prior.sigma0)
                    r = (edges.y_int.astype(jnp.float64) - m) * inv_s0
                    p = jnp.exp(-0.5 * r * r)
                    dp = inv_s0 * r * p
                return None, (p, dp)

            _, (p_b, dp_b) = jax.lax.scan(fwd, None, bk)
            inv_s = lon / jnp.maximum(jnp.sum(p_b, axis=0), 1e-300)

            def bwd(_, inp):
                z1, dp = inp
                w = inv_s * dp
                ga = sb * jax.ops.segment_sum(w, edges.i_idx, num_segments=I)
                gb = sb * jax.ops.segment_sum(w, edges.j_idx, num_segments=J)
                gU = g2 * jax.ops.segment_sum(w[:, None] * z1.V[edges.j_idx], edges.i_idx, num_segments=I)
                gV = g2 * jax.ops.segment_sum(w[:, None] * z1.U[edges.i_idx], edges.j_idx, num_segments=J)
                return None, OrdinalParams(a=ga, b=gb, U=gU, V=gV)

            _, grads = jax.lax.scan(bwd, None, (bk, dp_b))
            return grads

    def _quad(z: OrdinalParams) -> jnp.ndarray:
        return 0.5 * (jnp.sum(z.a * z.a) + jnp.sum(z.b * z.b) + jnp.sum(z.U * z.U) + jnp.sum(z.V * z.V))

    def _kick(p: OrdinalParams, g: OrdinalParams, dt: jnp.ndarray) -> OrdinalParams:
        return OrdinalParams(
            a=p.a + dt * (omega.a[None, :] * g.a),
            b=p.b + dt * (omega.b[None, :] * g.b),
            U=p.U + dt * (omega.u[None, :, None] * g.U),
            V=p.V + dt * (omega.v[None, :, None] * g.V),
        )

    def _rot(z: OrdinalParams, p: OrdinalParams) -> Tuple[OrdinalParams, OrdinalParams]:
        zn = OrdinalParams(
            a=cs_a * z.a + sn_a * p.a, b=cs_b * z.b + sn_b * p.b,
            U=cs_u * z.U + sn_u * p.U, V=cs_v * z.V + sn_v * p.V,
        )
        pn = OrdinalParams(
            a=-sn_a * z.a + cs_a * p.a, b=-sn_b * z.b + cs_b * p.b,
            U=-sn_u * z.U + cs_u * p.U, V=-sn_v * z.V + cs_v * p.V,
        )
        return zn, pn

    p0 = OrdinalParams(
        a=jr.normal(k_pa, shape=bank.a.shape, dtype=jnp.float64),
        b=jr.normal(k_pb, shape=bank.b.shape, dtype=jnp.float64),
        U=jr.normal(k_pU, shape=bank.U.shape, dtype=jnp.float64),
        V=jr.normal(k_pV, shape=bank.V.shape, dtype=jnp.float64),
    )
    pot0, zhat0 = _eval_pot_and_zhat(bank)
    H0 = _quad(bank) + _quad(p0) - pot0

    g0 = _joint_grad(bank)
    p = _kick(p0, g0, half_e)
    zc = bank

    def _lf_body(carry, _):
        z_, p_ = carry
        z_, p_ = _rot(z_, p_)
        g_ = _joint_grad(z_)
        p_ = _kick(p_, g_, e)
        return (z_, p_), None

    if l_lf > 1:
        (zc, p), _ = jax.lax.scan(_lf_body, (zc, p), None, length=l_lf - 1)

    zp, pp = _rot(zc, p)
    gp = _joint_grad(zp)
    pp = _kick(pp, gp, half_e)

    potp, zhatp = _eval_pot_and_zhat(zp)
    Hp = _quad(zp) + _quad(pp) - potp
    log_a = H0 - Hp
    valid = jnp.isfinite(log_a) & jnp.isfinite(Hp)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(), dtype=jnp.float64) < ap

    bank_n = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), zp, bank)
    zhat_n = jnp.where(acc, zhatp, zhat0)
    return bank_n, zhat_n, ap


@dataclass(frozen=True)
class PSMCMCJointConfig:
    n_particles: int = 8
    lam_over_n: float = 0.186835
    n_iters: int = 6_000
    wall_budget_seconds: Optional[float] = None
    l_lf: int = 3
    step_jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.08
    adapt_frac: float = 0.40
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = True
    chunk_size: int = 50
    log_every: int = 1_000
    short_window: int = 500
    record_online_trace: bool = False
    seed: int = 0


def run_ps_mcmc_joint(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: PSMCMCJointConfig,
    label: str = "PS-MCMC-Joint",
) -> Dict[str, Any]:
    """Run standard global-HMC `PS-MCMC-Joint` targeting Pi_{n, N} for fixed sweeps or wall-clock budget."""
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    chunk_size = int(config.chunk_size)
    lon = float(config.lam_over_n)
    coeff_n_lam = float(N) * lon

    key = jr.key(960_000 + int(config.seed) * 79 + N * 17 + D * 3)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))

    @partial(jax.jit, static_argnames=("adapt_eps",))
    def run_chunk(bk0: OrdinalParams, le0: jnp.ndarray, step_off: jnp.ndarray, rng_k: jax.Array, adapt_eps: bool):
        def body(carry, loc_i):
            bk, le = carry
            t = step_off + loc_i
            do_g = ((t + 1) % config.k_gauge) == 0
            kh, kg = jr.split(jr.fold_in(rng_k, loc_i), 2)
            bk_n, zhat, ap = ps_joint_inf_ghmc_step(
                bk, coeff_n_lam, om1, jnp.exp(le), tr, prior, kh,
                likelihood=config.likelihood, l_lf=config.l_lf,
                step_jitter=config.step_jitter, fast_f32_grad=config.fast_f32_grad,
            )
            ks_g = jr.split(kg, N)
            bk_n = jax.lax.cond(
                do_g,
                lambda a: jax.vmap(lambda z1, k1: _apply_gauge_whitened(z1, prior, k1))(a[0], a[1]),
                lambda a: a[0],
                (bk_n, ks_g),
            )
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 25.0)
                le_n = jnp.clip(le + eta * (ap - config.target_accept), math.log(1e-4), math.log(2.0))
            else:
                le_n = le
            return (bk_n, le_n), (zhat, ap)

        (bk_f, le_f), (zhats, aps) = jax.lax.scan(body, (bk0, le0), jnp.arange(chunk_size, dtype=jnp.int64))
        pv1, pv2 = _eval_pred_batch(bk_f, va, prior, config.likelihood)
        pt1, pt2 = _eval_pred_batch(bk_f, te, prior, config.likelihood)
        return bk_f, le_f, jnp.mean(zhats, axis=0), pv1, pv2, pt1, pt2, jnp.mean(aps)

    log_e = jnp.float64(math.log(config.eps_init))
    key, kw1, kw2 = jr.split(key, 3)
    jax.block_until_ready(run_chunk(bank0, log_e, jnp.int64(0), kw1, True)[7])
    jax.block_until_ready(run_chunk(bank0, log_e, jnp.int64(0), kw2, False)[7])

    t0 = time.perf_counter()
    bank = bank0
    pv_s = (va.n, 5) if config.likelihood == "ordinal" else (va.n,)
    pt_s = (te.n, 5) if config.likelihood == "ordinal" else (te.n,)
    z_cum = np.zeros((tr.n,), dtype=np.float64)
    pv1_cum = np.zeros(pv_s, dtype=np.float64); pv2_cum = np.zeros((va.n,), dtype=np.float64)
    pt1_cum = np.zeros(pt_s, dtype=np.float64); pt2_cum = np.zeros((te.n,), dtype=np.float64)
    snap_third = None
    wall_budget = config.wall_budget_seconds
    n_iters_max = int(config.n_iters)
    step = 0
    chunk_cnt = 0
    tail_ap = []
    gpu_wall_cum = 0.0

    from pro_efp.movielens.eval import OnlineOrdinalTraceTracker

    rec_trace = bool(config.record_online_trace) and (config.likelihood == "ordinal")
    tracker = (
        OnlineOrdinalTraceTracker(ds.test_y, n_iters_max, chunk_size, short_window=int(config.short_window))
        if rec_trace else None
    )
    if tracker is not None:
        pt0_j, _ = _eval_pred_batch(bank0, te, prior, config.likelihood)
        tracker.record_init(np.asarray(pt0_j, dtype=np.float64))

    while True:
        elapsed = time.perf_counter() - t0
        if wall_budget is not None:
            if elapsed >= wall_budget and chunk_cnt >= 3:
                break
            frac_done = elapsed / max(wall_budget, 1e-6)
        else:
            if step >= n_iters_max:
                break
            frac_done = float(step) / float(max(n_iters_max, 1))

        in_adapt = frac_done < float(config.adapt_frac)
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        bank, log_e, z_ch, pv1, pv2, pt1, pt2, ap_c = run_chunk(bank, log_e, jnp.int64(step), k_ch, in_adapt)
        jax.block_until_ready(ap_c)
        gpu_wall_cum += time.perf_counter() - t_c0
        step += chunk_size
        chunk_cnt += 1
        elapsed = time.perf_counter() - t0

        pv1_np = np.asarray(pv1, dtype=np.float64)
        pt1_np = np.asarray(pt1, dtype=np.float64)
        z_cum += np.asarray(z_ch, dtype=np.float64)
        pv1_cum += pv1_np; pv2_cum += np.asarray(pv2, dtype=np.float64)
        pt1_cum += pt1_np; pt2_cum += np.asarray(pt2, dtype=np.float64)
        if tracker is not None:
            tracker.update(step, gpu_wall_cum, pv1_np, pt1_np)

        frac_now = (elapsed / wall_budget) if (wall_budget is not None) else (float(step) / float(n_iters_max))
        if snap_third is None and frac_now >= (2.0 / 3.0):
            snap_third = (chunk_cnt, z_cum.copy(), pv1_cum.copy(), pv2_cum.copy(), pt1_cum.copy(), pt2_cum.copy())
        if snap_third is not None:
            tail_ap.append(float(ap_c))
        if (step % config.log_every == 0) or (wall_budget is not None and elapsed >= wall_budget):
            print(f"  [{label}] step={step:6d} | acc={float(ap_c):.3f} eps={math.exp(float(log_e)):.4f} | t={elapsed:.1f}s", flush=True)

    wall = time.perf_counter() - t0
    if snap_third is not None and chunk_cnt > snap_third[0]:
        dc = float(chunk_cnt - snap_third[0])
        z_bar = (z_cum - snap_third[1]) / dc
        pv1_m, pv2_m = (pv1_cum - snap_third[2]) / dc, (pv2_cum - snap_third[3]) / dc
        pt1_m, pt2_m = (pt1_cum - snap_third[4]) / dc, (pt2_cum - snap_third[5]) / dc
    else:
        dc = float(max(1, chunk_cnt))
        z_bar = z_cum / dc
        pv1_m, pv2_m, pt1_m, pt2_m = pv1_cum / dc, pv2_cum / dc, pt1_cum / dc, pt2_cum / dc

    if config.likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m, 1e-300))))

    bk_th = unwhiten(bank, prior)
    print(
        f"[{label}] DONE | N={N} sweeps={step} | val={val_nll:.5f} test={test_nll:.5f} | "
        f"acc={np.mean(tail_ap) if tail_ap else float(ap_c):.3f} eps={math.exp(float(log_e)):.4f} | wall={wall:.1f}s",
        flush=True,
    )
    out: Dict[str, Any] = {
        "method": label, "likelihood": config.likelihood, "rank": D, "N": N, "sweeps": step,
        "lam_over_n": lon, "val_nll": val_nll, "test_nll": test_nll,
        "acc_tail": float(np.mean(tail_ap)) if tail_ap else float(ap_c),
        "eps_final": float(math.exp(float(log_e))),
        "wall_seconds": float(wall), "gpu_wall_seconds": float(gpu_wall_cum),
        "z_bar": z_bar, "online_trace": tracker.rows if tracker is not None else None,
        "final_bank": (
            np.asarray(bk_th.a, dtype=np.float64), np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64), np.asarray(bk_th.V, dtype=np.float64),
        ),
    }
    if config.likelihood == "ordinal":
        out["P_val"] = pv1_m
        out["P_test"] = pt1_m
        if tracker is not None:
            pv_sh, pt_sh = tracker.get_short_preds()
            pv_ls, pt_ls = tracker.get_last_preds()
            out["P_val_short"] = pv_sh
            out["P_test_short"] = pt_sh
            out["P_val_last"] = pv_ls
            out["P_test_last"] = pt_ls
    else:
        out["p_dens_val"] = pv1_m; out["cdf_pit_val"] = pv2_m
        out["p_dens_test"] = pt1_m; out["cdf_pit_test"] = pt2_m
    return out


# ---------------------------------------------------------------------------
# 3. Exact `Tempered-Bayes` Power Posterior (Pi(theta) * prod_e p(y_e | theta)^eta)
# ---------------------------------------------------------------------------


def _tempered_bayes_bipartite_step(
    zeta: OrdinalParams,
    lp_cur: jnp.ndarray,
    eta_temp: float,
    omega: BipartiteOmega,
    eps_u: jnp.ndarray,
    eps_v: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    l_lf: int = 3,
    step_jitter: float = 0.15,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact whitened Bipartite `inf-GHMC` for Tempered Bayes: -0.5*||zeta||^2 + eta * sum_e log p(y_e | m_e)."""
    I, J = edges.I, edges.J
    sb, g2, et = float(prior.sigma_b), float(prior.gamma2), float(eta_temp)
    k_u, k_v = jr.split(key, 2)

    # Half-sweep 1: Users
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    eu = eps_u * jr.uniform(k_ju, shape=(I,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    half_eu = 0.5 * eu
    cs_a, sn_a = jnp.cos(omega.a * eu), jnp.sin(omega.a * eu)
    cs_u, sn_u = jnp.cos(omega.u * eu)[:, None], jnp.sin(omega.u * eu)[:, None]
    b_const_e = edges.mu0 + sb * zeta.b[edges.j_idx]
    zV_e = zeta.V[edges.j_idx]

    def _ug(za_c, zU_c):
        m = b_const_e + sb * za_c[edges.i_idx] + g2 * jnp.sum(zU_c[edges.i_idx] * zV_e, axis=-1)
        lp, dlp = ordinal_logp_and_dlogp_dm(m, edges, sigma0=prior.sigma0)
        w = et * dlp
        return lp, sb * jax.ops.segment_sum(w, edges.i_idx, num_segments=I), g2 * jax.ops.segment_sum(w[:, None] * zV_e, edges.i_idx, num_segments=I)

    psi0_u = et * jax.ops.segment_sum(lp_cur, edges.i_idx, num_segments=I)
    pa0 = jr.normal(k_pa, shape=zeta.a.shape, dtype=jnp.float64)
    pU0 = jr.normal(k_pU, shape=zeta.U.shape, dtype=jnp.float64)
    H0_u = 0.5 * (zeta.a * zeta.a + jnp.sum(zeta.U * zeta.U, axis=-1) + pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1)) - psi0_u
    _, ga0, gU0 = _ug(zeta.a, zeta.U)
    pa = pa0 + half_eu * (omega.a * ga0)
    pU = pU0 + (half_eu * omega.u)[:, None] * gU0
    za_c, zU_c = zeta.a, zeta.U

    def _lfu(c, _):
        zac, zUc, pac, pUc = c
        zan, pan = cs_a * zac + sn_a * pac, -sn_a * zac + cs_a * pac
        zUn, pUn = cs_u * zUc + sn_u * pUc, -sn_u * zUc + cs_u * pUc
        _, gan, gUn = _ug(zan, zUn)
        return (zan, zUn, pan + eu * (omega.a * gan), pUn + (eu * omega.u)[:, None] * gUn), None

    if l_lf > 1:
        (za_c, zU_c, pa, pU), _ = jax.lax.scan(_lfu, (za_c, zU_c, pa, pU), None, length=l_lf - 1)
    za_p, pa_p = cs_a * za_c + sn_a * pa, -sn_a * za_c + cs_a * pa
    zU_p, pU_p = cs_u * zU_c + sn_u * pU, -sn_u * zU_c + cs_u * pU
    lp_pu, gap, gUp = _ug(za_p, zU_p)
    pa_p = pa_p + half_eu * (omega.a * gap)
    pU_p = pU_p + (half_eu * omega.u)[:, None] * gUp
    psi_pu = et * jax.ops.segment_sum(lp_pu, edges.i_idx, num_segments=I)
    Hp_u = 0.5 * (za_p * za_p + jnp.sum(zU_p * zU_p, axis=-1) + pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1)) - psi_pu
    log_au = H0_u - Hp_u
    ap_u = jnp.where(jnp.isfinite(log_au), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_au, 0.0))), 0.0)
    acc_u = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64) < ap_u
    za_mid = jnp.where(acc_u, za_p, zeta.a)
    zU_mid = jnp.where(acc_u[:, None], zU_p, zeta.U)
    lp_mid = jnp.where(acc_u[edges.i_idx], lp_pu, lp_cur)

    # Half-sweep 2: Items
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    ev = eps_v * jr.uniform(k_jv, shape=(J,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    half_ev = 0.5 * ev
    cs_b, sn_b = jnp.cos(omega.b * ev), jnp.sin(omega.b * ev)
    cs_v, sn_v = jnp.cos(omega.v * ev)[:, None], jnp.sin(omega.v * ev)[:, None]
    a_const_e = edges.mu0 + sb * za_mid[edges.i_idx]
    zU_e = zU_mid[edges.i_idx]

    def _vg(zb_c, zV_c):
        m = a_const_e + sb * zb_c[edges.j_idx] + g2 * jnp.sum(zU_e * zV_c[edges.j_idx], axis=-1)
        lp, dlp = ordinal_logp_and_dlogp_dm(m, edges, sigma0=prior.sigma0)
        w = et * dlp
        return lp, sb * jax.ops.segment_sum(w, edges.j_idx, num_segments=J), g2 * jax.ops.segment_sum(w[:, None] * zU_e, edges.j_idx, num_segments=J)

    psi0_v = et * jax.ops.segment_sum(lp_mid, edges.j_idx, num_segments=J)
    pb0 = jr.normal(k_pb, shape=zeta.b.shape, dtype=jnp.float64)
    pV0 = jr.normal(k_pV, shape=zeta.V.shape, dtype=jnp.float64)
    H0_v = 0.5 * (zeta.b * zeta.b + jnp.sum(zeta.V * zeta.V, axis=-1) + pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1)) - psi0_v
    _, gb0, gV0 = _vg(zeta.b, zeta.V)
    pb = pb0 + half_ev * (omega.b * gb0)
    pV = pV0 + (half_ev * omega.v)[:, None] * gV0
    zb_c, zV_c = zeta.b, zeta.V

    def _lfv(c, _):
        zbc, zVc, pbc, pVc = c
        zbn, pbn = cs_b * zbc + sn_b * pbc, -sn_b * zbc + cs_b * pbc
        zVn, pVn = cs_v * zVc + sn_v * pVc, -sn_v * zVc + cs_v * pVc
        _, gbn, gVn = _vg(zbn, zVn)
        return (zbn, zVn, pbn + ev * (omega.b * gbn), pVn + (ev * omega.v)[:, None] * gVn), None

    if l_lf > 1:
        (zb_c, zV_c, pb, pV), _ = jax.lax.scan(_lfv, (zb_c, zV_c, pb, pV), None, length=l_lf - 1)
    zb_p, pb_p = cs_b * zb_c + sn_b * pb, -sn_b * zb_c + cs_b * pb
    zV_p, pV_p = cs_v * zV_c + sn_v * pV, -sn_v * zV_c + cs_v * pV
    lp_pv, gbp, gVp = _vg(zb_p, zV_p)
    pb_p = pb_p + half_ev * (omega.b * gbp)
    pV_p = pV_p + (half_ev * omega.v)[:, None] * gVp
    psi_pv = et * jax.ops.segment_sum(lp_pv, edges.j_idx, num_segments=J)
    Hp_v = 0.5 * (zb_p * zb_p + jnp.sum(zV_p * zV_p, axis=-1) + pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1)) - psi_pv
    log_av = H0_v - Hp_v
    ap_v = jnp.where(jnp.isfinite(log_av), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_av, 0.0))), 0.0)
    acc_v = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64) < ap_v
    zb_new = jnp.where(acc_v, zb_p, zeta.b)
    zV_new = jnp.where(acc_v[:, None], zV_p, zeta.V)
    lp_new = jnp.where(acc_v[edges.j_idx], lp_pv, lp_mid)
    return OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new), lp_new, ap_u, ap_v


def run_tempered_bayes_ordinal(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    eta_grid: Sequence[float] = (0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 1.0),
    n_chains: int = 4,
    n_burnin: int = 500,
    n_keep: int = 600,
    thin: int = 2,
    seed: int = 0,
    label: str = "Tempered-Bayes-D2",
) -> Dict[str, Any]:
    """Run exact Tempered Bayes power posterior grid and select best eta strictly on validation NLL."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    grid_rows = []
    best_rec = None

    for e_idx, eta_val in enumerate(eta_grid):
        t_e = time.perf_counter()
        om = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), float(eta_val)))
        key = jr.key(970_000 + int(seed) * 53 + e_idx * 17)
        key, k_i, k_b, k_p = jr.split(key, 4)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(n_chains,))

        @jax.jit
        def run_eta(z_in, kb, kp):
            lp0 = jax.vmap(lambda z1: ordinal_logp_and_dlogp_dm(_latent_scores_zeta(z1, tr, prior), tr, sigma0=prior.sigma0)[0])(z_in)
            leu0 = jnp.full((I,), math.log(0.70), dtype=jnp.float64)
            lev0 = jnp.full((J,), math.log(0.70), dtype=jnp.float64)

            def burn_body(c, idx):
                zk, lpk, leu, lev = c
                ks = jr.split(jr.fold_in(kb, idx), n_chains)
                eu, ev = jnp.exp(leu), jnp.exp(lev)
                do_g = ((idx + 1) % 4) == 0

                def one(z1, lp1, k1):
                    kh, kg = jr.split(k1)
                    zn, lpn, apu, apv = _tempered_bayes_bipartite_step(z1, lp1, float(eta_val), om, eu, ev, tr, prior, kh)
                    zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                    return zn, lpn, apu, apv

                zn, lpn, apu, apv = jax.vmap(one)(zk, lpk, ks)
                step_lr = 0.08 / jnp.sqrt(1.0 + idx.astype(jnp.float64) / 20.0)
                leu_n = jnp.clip(leu + step_lr * (jnp.mean(apu, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + step_lr * (jnp.mean(apv, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
                return (zn, lpn, leu_n, lev_n), None

            (zb, lpb, leuf, levf), _ = jax.lax.scan(burn_body, (z_in, lp0, leu0, lev0), jnp.arange(n_burnin, dtype=jnp.int32))
            euf, evf = jnp.exp(leuf), jnp.exp(levf)

            def prod_body(c, idx):
                zk, lpk, pv_acc, pt_acc = c
                ks = jr.split(jr.fold_in(kp, idx), n_chains)
                do_g = ((idx + 1) % 4) == 0

                def one(z1, lp1, k1):
                    kh, kg = jr.split(k1)
                    zn, lpn, apu, apv = _tempered_bayes_bipartite_step(z1, lp1, float(eta_val), om, euf, evf, tr, prior, kh)
                    zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                    return zn, lpn, jnp.mean(apu), jnp.mean(apv)

                zn, lpn, apu, apv = jax.vmap(one)(zk, lpk, ks)
                do_ev = ((idx + 1) % thin) == 0
                pv_n, pt_n = jax.lax.cond(
                    do_ev,
                    lambda a: (a[0] + _eval_pred_batch(a[2], va, prior, "ordinal")[0], a[1] + _eval_pred_batch(a[2], te, prior, "ordinal")[0]),
                    lambda a: (a[0], a[1]),
                    (pv_acc, pt_acc, zn),
                )
                return (zn, lpn, pv_n, pt_n), (jnp.mean(apu), jnp.mean(apv))

            (_, _, pv_s, pt_s), (apus, apvs) = jax.lax.scan(
                prod_body,
                (zb, lpb, jnp.zeros((va.n, 5), dtype=jnp.float64), jnp.zeros((te.n, 5), dtype=jnp.float64)),
                jnp.arange(n_keep * thin, dtype=jnp.int32),
            )
            return pv_s / float(n_keep), pt_s / float(n_keep), jnp.mean(apus), jnp.mean(apvs)

        P_val, P_test, apu_m, apv_m = run_eta(z0, k_b, k_p)
        P_val_np = np.asarray(P_val, dtype=np.float64)
        P_test_np = np.asarray(P_test, dtype=np.float64)
        val_nll = float(-np.mean(np.log(np.maximum(P_val_np[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(P_test_np[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
        print(
            f"  [{label}] eta={eta_val:.3f} | val={val_nll:.5f} test={test_nll:.5f} | "
            f"acc={float(apu_m):.3f}/{float(apv_m):.3f} | t={time.perf_counter() - t_e:.1f}s",
            flush=True,
        )
        row = {"eta": float(eta_val), "val_nll": val_nll, "test_nll": test_nll, "acc_u": float(apu_m), "acc_v": float(apv_m)}
        grid_rows.append(row)
        if best_rec is None or val_nll < best_rec["val_nll"]:
            best_rec = {
                "method": label, "best_eta": float(eta_val),
                "val_nll": val_nll, "test_nll": test_nll,
                "P_val": P_val_np, "P_test": P_test_np,
            }

    best_rec["grid"] = grid_rows
    best_rec["wall_seconds"] = float(time.perf_counter() - t0)
    print(f"[{label}] BEST (val-selected) eta={best_rec['best_eta']:.3f} | val={best_rec['val_nll']:.5f} test={best_rec['test_nll']:.5f}", flush=True)
    return best_rec


# ---------------------------------------------------------------------------
# 4. Preconditioned Mean-Field Langevin Dynamics (`MFLD`, Whitened Blended Fisher)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MFLDV2Config:
    n_particles: int = 16
    lam_over_n: float = 1.0
    h_step: float = 0.15
    wall_budget_seconds: Optional[float] = 600.0
    n_iters: int = 20_000
    k_gauge: int = 4
    z_floor: float = 1e-4
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = True
    particle_block: int = 8
    chunk_size: int = 100
    log_every: int = 2_000
    short_window: int = 500
    record_online_trace: bool = False
    seed: int = 0


def run_mfld_v2(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: MFLDV2Config,
    label: str = "MFLD",
) -> Dict[str, Any]:
    """Run whitened blended-Fisher Preconditioned Euler-Maruyama Mean-Field Langevin Dynamics (MFLD)
    targeting the N-particle McKean-Vlasov SDE with exact metric P = diag(omega^2):
        zeta^(m)_{t+1} = zeta^(m)_t + h * omega^2 * (-zeta^(m)_t + grad psi_{mu_hat_t}(zeta^(m)_t))
                         + sqrt(2 h) * omega * xi^(m)_t,
    where mu_hat_t = (1/N) sum_{k=1}^N phi(zeta^(k)_t). Automatically halves h on divergence.
    """
    h_cur = float(config.h_step)
    for attempt in range(3):
        res = _run_mfld_v2_once(ds, prior, d_blend, config, h_cur, label=label)
        if not res["diverged"]:
            return res
        h_next = 0.5 * h_cur
        print(f"  [{label}] Diverged at h={h_cur:.3e}; retrying with h={h_next:.3e}", flush=True)
        h_cur = h_next
    return res


def _run_mfld_v2_once(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: MFLDV2Config,
    h_step: float,
    label: str,
) -> Dict[str, Any]:
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    chunk_size = int(config.chunk_size)
    lon = float(config.lam_over_n)
    z_floor = float(config.z_floor)
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)
    s2h = math.sqrt(2.0 * float(h_step))
    h_f = float(h_step)

    p_blk = max(1, min(N, int(config.particle_block)))
    while N % p_blk != 0 and p_blk > 1:
        p_blk -= 1
    n_blks = N // p_blk

    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))
    om_a, om_b, om_u, om_v = om1.a, om1.b, om1.u, om1.v
    om2_a, om2_b, om2_u, om2_v = om_a * om_a, om_b * om_b, om_u * om_u, om_v * om_v

    key = jr.key(980_000 + int(config.seed) * 97 + N * 23 + D * 5)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    sb32, g2_32 = jnp.float32(sb), jnp.float32(g2)

    @jax.jit
    def run_chunk(bk0: OrdinalParams, step_off: jnp.ndarray, rng_k: jax.Array):
        def body(bk: OrdinalParams, loc_i):
            t = step_off + loc_i
            k_step, k_g = jr.split(jr.fold_in(rng_k, loc_i), 2)
            b_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_blks, p_blk) + x.shape[1:]), bk)

            def phi_blk(acc, bb):
                ps = jax.vmap(
                    lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, config.likelihood)
                )(bb)
                return acc + jnp.sum(ps, axis=0), None

            p_sum, _ = jax.lax.scan(phi_blk, jnp.zeros((tr.n,), dtype=jnp.float64), b_blks)
            mu_hat = p_sum / float(N)
            inv_z = lon / jnp.maximum(mu_hat, z_floor)

            if config.fast_f32_grad:
                inv_z32 = inv_z.astype(jnp.float32)

                def one_em(z1, k1):
                    m32 = _latent_scores_zeta(z1, tr, prior).astype(jnp.float32)
                    w32 = _edge_grad_weight_f32(m32, inv_z32, tr, prior.sigma0, config.likelihood)
                    zU32, zV32 = z1.U.astype(jnp.float32), z1.V.astype(jnp.float32)
                    ga = (sb32 * jax.ops.segment_sum(w32, tr.i_idx, num_segments=I)).astype(jnp.float64) - z1.a
                    gb = (sb32 * jax.ops.segment_sum(w32, tr.j_idx, num_segments=J)).astype(jnp.float64) - z1.b
                    gU = (g2_32 * jax.ops.segment_sum(w32[:, None] * zV32[tr.j_idx], tr.i_idx, num_segments=I)).astype(jnp.float64) - z1.U
                    gV = (g2_32 * jax.ops.segment_sum(w32[:, None] * zU32[tr.i_idx], tr.j_idx, num_segments=J)).astype(jnp.float64) - z1.V
                    xi = sample_std_normal_params(k1, I, J, D)
                    return OrdinalParams(
                        a=z1.a + h_f * (om2_a * ga) + s2h * (om_a * xi.a),
                        b=z1.b + h_f * (om2_b * gb) + s2h * (om_b * xi.b),
                        U=z1.U + h_f * (om2_u[:, None] * gU) + s2h * (om_u[:, None] * xi.U),
                        V=z1.V + h_f * (om2_v[:, None] * gV) + s2h * (om_v[:, None] * xi.V),
                    )
            else:
                def one_em(z1, k1):
                    m64 = _latent_scores_zeta(z1, tr, prior)
                    w64 = _edge_grad_weight_f64(m64, inv_z, tr, prior.sigma0, config.likelihood)
                    ga = sb * jax.ops.segment_sum(w64, tr.i_idx, num_segments=I) - z1.a
                    gb = sb * jax.ops.segment_sum(w64, tr.j_idx, num_segments=J) - z1.b
                    gU = g2 * jax.ops.segment_sum(w64[:, None] * z1.V[tr.j_idx], tr.i_idx, num_segments=I) - z1.U
                    gV = g2 * jax.ops.segment_sum(w64[:, None] * z1.U[tr.i_idx], tr.j_idx, num_segments=J) - z1.V
                    xi = sample_std_normal_params(k1, I, J, D)
                    return OrdinalParams(
                        a=z1.a + h_f * (om2_a * ga) + s2h * (om_a * xi.a),
                        b=z1.b + h_f * (om2_b * gb) + s2h * (om_b * xi.b),
                        U=z1.U + h_f * (om2_u[:, None] * gU) + s2h * (om_u[:, None] * xi.U),
                        V=z1.V + h_f * (om2_v[:, None] * gV) + s2h * (om_v[:, None] * xi.V),
                    )

            ks = jr.split(k_step, N).reshape((n_blks, p_blk) + k_step.shape)
            _, b_out = jax.lax.scan(lambda _, inp: (None, jax.vmap(one_em)(inp[0], inp[1])), None, (b_blks, ks))
            bk_n = jax.tree_util.tree_map(lambda x: x.reshape((N,) + x.shape[2:]), b_out)

            if config.k_gauge > 0:
                do_g = ((t + 1) % config.k_gauge) == 0
                ks_g = jr.split(k_g, N)
                bk_n = jax.lax.cond(
                    do_g,
                    lambda a: jax.vmap(lambda z1, k1: _apply_gauge_whitened(z1, prior, k1))(a[0], a[1]),
                    lambda a: a[0],
                    (bk_n, ks_g),
                )
            return bk_n, mu_hat

        bk_f, mus = jax.lax.scan(body, bk0, jnp.arange(chunk_size, dtype=jnp.int64))
        pv1, pv2 = _eval_pred_batch(bk_f, va, prior, config.likelihood)
        pt1, pt2 = _eval_pred_batch(bk_f, te, prior, config.likelihood)
        max_abs = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(bk_f.a)), jnp.max(jnp.abs(bk_f.b))),
            jnp.maximum(jnp.max(jnp.abs(bk_f.U)), jnp.max(jnp.abs(bk_f.V))),
        )
        return bk_f, jnp.mean(mus, axis=0), pv1, pv2, pt1, pt2, max_abs

    # Pre-compile before starting wall clock (identical to PS-MCMC baselines!)
    key, kw = jr.split(key)
    jax.block_until_ready(run_chunk(bank0, jnp.int64(0), kw)[6])

    t0 = time.perf_counter()
    bank = bank0
    pv_s = (va.n, 5) if config.likelihood == "ordinal" else (va.n,)
    pt_s = (te.n, 5) if config.likelihood == "ordinal" else (te.n,)
    z_cum = np.zeros((tr.n,), dtype=np.float64)
    pv1_cum = np.zeros(pv_s, dtype=np.float64); pv2_cum = np.zeros((va.n,), dtype=np.float64)
    pt1_cum = np.zeros(pt_s, dtype=np.float64); pt2_cum = np.zeros((te.n,), dtype=np.float64)
    snap_third = None
    wall_budget = config.wall_budget_seconds
    n_iters_max = int(config.n_iters)
    step = 0
    chunk_cnt = 0
    diverged = False
    gpu_wall_cum = 0.0

    from pro_efp.movielens.eval import OnlineOrdinalTraceTracker

    rec_trace = bool(config.record_online_trace) and (config.likelihood == "ordinal")
    tracker = (
        OnlineOrdinalTraceTracker(ds.test_y, n_iters_max, chunk_size, short_window=int(config.short_window))
        if rec_trace else None
    )
    if tracker is not None:
        pt0_j, _ = _eval_pred_batch(bank0, te, prior, config.likelihood)
        tracker.record_init(np.asarray(pt0_j, dtype=np.float64))

    while True:
        elapsed = time.perf_counter() - t0
        if wall_budget is not None:
            if elapsed >= wall_budget and chunk_cnt >= 3:
                break
        else:
            if step >= n_iters_max:
                break

        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        bank, z_ch, pv1, pv2, pt1, pt2, max_abs_j = run_chunk(bank, jnp.int64(step), k_ch)
        jax.block_until_ready(max_abs_j)
        gpu_wall_cum += time.perf_counter() - t_c0
        ma = float(max_abs_j)
        step += chunk_size
        chunk_cnt += 1
        elapsed = time.perf_counter() - t0
        if (not math.isfinite(ma)) or ma > 500.0:
            diverged = True
            return {"diverged": True, "h_step": h_f, "sweeps": step, "wall_seconds": elapsed}

        pv1_np = np.asarray(pv1, dtype=np.float64)
        pt1_np = np.asarray(pt1, dtype=np.float64)
        z_cum += np.asarray(z_ch, dtype=np.float64)
        pv1_cum += pv1_np; pv2_cum += np.asarray(pv2, dtype=np.float64)
        pt1_cum += pt1_np; pt2_cum += np.asarray(pt2, dtype=np.float64)
        if tracker is not None:
            tracker.update(step, gpu_wall_cum, pv1_np, pt1_np)

        frac_now = (elapsed / wall_budget) if (wall_budget is not None) else (float(step) / float(n_iters_max))
        if snap_third is None and frac_now >= (2.0 / 3.0):
            snap_third = (chunk_cnt, z_cum.copy(), pv1_cum.copy(), pv2_cum.copy(), pt1_cum.copy(), pt2_cum.copy())
        if (step % config.log_every == 0) or (wall_budget is not None and elapsed >= wall_budget):
            print(f"  [{label}] step={step:6d} | h={h_f:.4f} max|zeta|={ma:.2f} | t={elapsed:.1f}s", flush=True)

    wall = time.perf_counter() - t0
    if snap_third is not None and chunk_cnt > snap_third[0]:
        dc = float(chunk_cnt - snap_third[0])
        z_bar = (z_cum - snap_third[1]) / dc
        pv1_m, pv2_m = (pv1_cum - snap_third[2]) / dc, (pv2_cum - snap_third[3]) / dc
        pt1_m, pt2_m = (pt1_cum - snap_third[4]) / dc, (pt2_cum - snap_third[5]) / dc
    else:
        dc = float(max(1, chunk_cnt))
        z_bar = z_cum / dc
        pv1_m, pv2_m, pt1_m, pt2_m = pv1_cum / dc, pv2_cum / dc, pt1_cum / dc, pt2_cum / dc

    if config.likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(pv1_m, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1_m, 1e-300))))

    bk_th = unwhiten(bank, prior)
    print(
        f"[{label}] DONE | N={N} h={h_f:.4f} sweeps={step} | val={val_nll:.5f} test={test_nll:.5f} | wall={wall:.1f}s",
        flush=True,
    )
    out: Dict[str, Any] = {
        "diverged": False,
        "method": label, "likelihood": config.likelihood, "rank": D, "N": N, "sweeps": step,
        "h_step": h_f, "lam_over_n": lon, "val_nll": val_nll, "test_nll": test_nll,
        "wall_seconds": float(wall), "gpu_wall_seconds": float(gpu_wall_cum),
        "z_bar": z_bar, "online_trace": tracker.rows if tracker is not None else None,
        "final_bank": (
            np.asarray(bk_th.a, dtype=np.float64), np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64), np.asarray(bk_th.V, dtype=np.float64),
        ),
    }
    if config.likelihood == "ordinal":
        out["P_val"] = pv1_m
        out["P_test"] = pt1_m
        if tracker is not None:
            pv_sh, pt_sh = tracker.get_short_preds()
            pv_ls, pt_ls = tracker.get_last_preds()
            out["P_val_short"] = pv_sh
            out["P_test_short"] = pt_sh
            out["P_val_last"] = pv_ls
            out["P_test_last"] = pt_ls
    else:
        out["p_dens_val"] = pv1_m; out["cdf_pit_val"] = pv2_m
        out["p_dens_test"] = pt1_m; out["cdf_pit_test"] = pt2_m
    return out
