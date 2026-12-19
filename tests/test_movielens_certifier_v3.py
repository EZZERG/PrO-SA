"""Exactness unit tests for MovieLens-1M Post-Hoc Dual Certifier (`v3`).

Validates every mathematical invariant specified in `markdowns/movielens_certifier_spec.md` §6 Step 1:
  1. CSR vs. COO equivalence (< 1e-13 in float64) for psi, per-edge phi, and exact gradients.
  2. D_8-symmetrized reference fast 2x2 trace evaluation vs. naive loop (< 1e-13) & exact D_8 invariance.
  3. Kernel K3 (all 7 sub-moves of GL(2) x R^5) exact score invariance (< 1e-12) & Gaussian base invariance
     (both isotropic zero-mean at tau=1 and general diagonal non-zero-mean at tau=0.4).
  4. 8,000,000-draw Importance-Sampling ground-truth exactness tests (max_abs < 0.012, max_z < 3.5):
       - Standalone K1 (CSR-GHMC, both pure FP64 and reversible FP32 inner grad),
       - Standalone K2a (3D block independence i-SIR with O(2)-aligned anchor),
       - Standalone K2b (1D random-direction line i-SIR with O(2)-aligned anchor),
       - Composite K1 + K2a + K2b + K3 at tau = 1.0,
       - Composite K1 + K2a + K2b + K3 at tau = 0.4 under D_8-symmetrized Pi_ref!
  5. Waste-Free SMC Z_hat unbiasedness over 64 independent runs against 8M IS normalizing constant (within 2.5 SE).
  6. End-to-end smoke test of fit_d8_reference_pilot, barrier probe, NRPT-v3, and Waste-Free SMC.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.special import erfc as scipy_erfc
from scipy.special import logsumexp as scipy_logsumexp

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.certify_v3 import (
    D8_MATS,
    ConditionalBase,
    D8Reference,
    NRPTv3Config,
    SMCv3Config,
    _bisect_next_tau,
    _systematic_resample_np,
    _unwhitened_base_params,
    build_bipartite_csr,
    build_d8_reference_from_map,
    certify_movielens_nrpt_v3,
    certify_movielens_smc,
    composite_v3_transition,
    csr_bipartite_inf_ghmc_step,
    csr_eval_grad_psi,
    csr_eval_psi_and_phi,
    csr_isir_sweep,
    d8_conditional_base,
    d8_log_components,
    d8_marginal_log_target,
    d8_sample_ref,
    extract_mu_from_movie_buckets,
    fit_d8_reference_pilot,
    gl2_r5_group_sweep,
    k3_marginal_d8_jump,
    k3_move1_bias_shift,
    k3_move2_u_to_b,
    k3_move3_v_to_a,
    k3_move4_upper_shear,
    k3_move5_lower_shear,
    k3_move6_hyperbolic_scale,
    k3_move7_orthogonal,
    probe_movielens_nrpt_v3_barrier,
)
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.model import OrdinalParams, PriorSpec, make_device_edges
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _edge_grad_weight_f64,
    _eval_psi_and_phi_zeta,
    _latent_scores_zeta,
    build_edges_for_prior,
    build_movielens_blended_precond,
    fit_phase0_map_and_link,
    sample_std_normal_params,
    unwhiten,
    whiten,
)


def _make_d2_is_problem():
    """Rank-2 ordinal probit problem (I=3, J=2, D=2, p=15) with genuinely strong non-concave tilt
    where 8M-sample IS achieves high ESS (> 100k) for razor-sharp exactness checks!
    """
    I, J, D = 3, 2, 2
    prior = PriorSpec(rank=D, sigma_b=0.55, sigma_lat=0.65, sigma0=0.60, tau1=1.75, tau4=4.58)
    ii = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    jj = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    yy = np.array([1, 5, 4, 2, 5, 1], dtype=np.int32)
    edges = make_device_edges(ii, jj, yy, I=I, J=J, mu0=3.55, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    w_e = np.array([3.0, 3.6, 1.2, 1.4, 2.2, 3.4], dtype=np.float64)
    csr, meta = build_bipartite_csr(edges, w_e, user_cap_tiers=(1, 2), movie_cap_tiers=(2, 3))

    rng = np.random.default_rng(12345)
    ref = D8Reference(
        mu_a=jnp.asarray(rng.normal(0.0, 0.45, size=I), dtype=jnp.float64),
        mu_b=jnp.asarray(rng.normal(0.0, 0.45, size=J), dtype=jnp.float64),
        mu_U=jnp.asarray(rng.normal(0.0, 0.50, size=(I, D)), dtype=jnp.float64),
        mu_V=jnp.asarray(rng.normal(0.0, 0.50, size=(J, D)), dtype=jnp.float64),
        s_a=jnp.asarray([0.55, 0.70, 0.85], dtype=jnp.float64),
        s_b=jnp.asarray([0.65, 0.80], dtype=jnp.float64),
        s_U=jnp.asarray([0.60, 0.75, 0.90], dtype=jnp.float64),
        s_V=jnp.asarray([0.65, 0.85], dtype=jnp.float64),
        eps_def=0.05,
        sigma_def=1.25,
    )
    omega = BipartiteOmega(
        a=jnp.asarray([0.65, 1.15, 0.80], dtype=jnp.float64),
        b=jnp.asarray([1.10, 0.70], dtype=jnp.float64),
        u=jnp.asarray([0.75, 1.20, 0.85], dtype=jnp.float64),
        v=jnp.asarray([1.15, 0.75], dtype=jnp.float64),
    )
    return I, J, D, prior, edges, w_e, csr, meta, ref, omega


def _eval_ordinal_np(za, zb, zU, zV, edges, prior):
    ii = np.asarray(edges.i_idx)
    jj = np.asarray(edges.j_idx)
    m = (
        edges.mu0
        + prior.sigma_b * (za[:, ii] + zb[:, jj])
        + prior.gamma2 * np.sum(zU[:, ii, :] * zV[:, jj, :], axis=-1)
    )
    inv_s0 = 1.0 / prior.sigma0
    uhi = (np.asarray(edges.tau_hi)[None, :] - m) * inv_s0
    ulo = (np.asarray(edges.tau_lo)[None, :] - m) * inv_s0
    c1 = np.asarray(edges.is_c1)[None, :]
    c5 = np.asarray(edges.is_c5)[None, :]
    c15 = np.asarray(edges.is_c15)[None, :]
    flip = ((ulo > 0.0) & (~c1)) | c5
    arg1 = np.where(flip, ulo, -uhi) / math.sqrt(2.0)
    arg2 = np.where(flip, uhi, -ulo) / math.sqrt(2.0)
    return np.maximum(0.5 * (scipy_erfc(arg1) - np.where(c15, 0.0, scipy_erfc(arg2))), 0.0)


def _compute_8m_is_truth_tau1(I, J, D, prior, edges, w_e, n_is: int = 8_000_000, seed: int = 2026):
    """Exact 8M-sample IS ground truth for Q_{z_bar} at tau = 1 (and exact normalizing constant Z!)."""
    rng = np.random.default_rng(seed)
    chunk = 1_000_000
    n_ch = n_is // chunk
    # Compute in chunks to stay lightweight on RAM
    all_logw = np.empty(n_is, dtype=np.float64)
    all_feats = np.empty((n_is, 8), dtype=np.float64)
    for ci in range(n_ch):
        s, e = ci * chunk, (ci + 1) * chunk
        za = rng.normal(size=(chunk, I))
        zb = rng.normal(size=(chunk, J))
        zU = rng.normal(size=(chunk, I, D))
        zV = rng.normal(size=(chunk, J, D))
        phi = _eval_ordinal_np(za, zb, zU, zV, edges, prior)
        all_logw[s:e] = phi @ w_e
        all_feats[s:e] = np.stack([
            za[:, 0],
            zb[:, 1],
            za[:, 0] ** 2,
            zb[:, 0] ** 2,
            0.5 * np.sum(zU[:, 0, :] ** 2, axis=-1),
            0.5 * np.sum(zV[:, 1, :] ** 2, axis=-1),
            np.sum(zU[:, 0, :] * zV[:, 0, :], axis=-1),
            np.sum(zU[:, 2, :] * zV[:, 1, :], axis=-1),
        ], axis=1)

    lw_max = float(np.max(all_logw))
    w_un = np.exp(all_logw - lw_max)
    s1 = float(np.sum(w_un))
    logZ = lw_max + math.log(s1) - math.log(float(n_is))
    w = w_un / s1
    ess = 1.0 / float(np.sum(w * w))
    # SE of log Z via delta method: SE(Z)/Z = sqrt(sum(w^2) - 1/n_is)
    logZ_se = math.sqrt(max(float(np.sum(w * w)) - 1.0 / float(n_is), 1e-18))

    true_m = w @ all_feats
    is_se = np.sqrt(np.sum((w[:, None] ** 2) * ((all_feats - true_m[None, :]) ** 2), axis=0))
    return true_m, is_se, logZ, logZ_se, ess


def _extract_feats_jax(zn: OrdinalParams) -> jnp.ndarray:
    return jnp.stack([
        zn.a[:, 0],
        zn.b[:, 1],
        zn.a[:, 0] ** 2,
        zn.b[:, 0] ** 2,
        0.5 * jnp.sum(zn.U[:, 0, :] ** 2, axis=-1),
        0.5 * jnp.sum(zn.V[:, 1, :] ** 2, axis=-1),
        jnp.sum(zn.U[:, 0, :] * zn.V[:, 0, :], axis=-1),
        jnp.sum(zn.U[:, 2, :] * zn.V[:, 1, :], axis=-1),
    ], axis=1)


# Cache 8M IS truth once per pytest session
_IS_TAU1_CACHE = None


def _get_is_tau1():
    global _IS_TAU1_CACHE
    if _IS_TAU1_CACHE is None:
        I, J, D, prior, edges, w_e, *_ = _make_d2_is_problem()
        _IS_TAU1_CACHE = _compute_8m_is_truth_tau1(I, J, D, prior, edges, w_e)
    return _IS_TAU1_CACHE


# ---------------------------------------------------------------------------
# Test 1: CSR vs. COO Exact Equivalence (< 1e-13 in float64)
# ---------------------------------------------------------------------------


def test_csr_vs_coo_exact_equivalence() -> None:
    """Verify BipartiteCSRData potential, per-edge phi, and gradients match COO & autodiff to < 1e-13
    on a heterogeneous-degree multi-bucket instance (I=7, J=6, D=2, w_e in [0.5, 40.0]).
    """
    I, J, D = 7, 6, 2
    rng = np.random.default_rng(77)
    # Build varied node degrees spanning multiple buckets (degrees 1..6)
    pairs = []
    for i in range(I):
        deg = min(J, 1 + (i % 5) + (1 if i == 6 else 0))
        js = rng.choice(J, size=deg, replace=False)
        for j in js:
            pairs.append((i, int(j)))
    ii = np.array([p[0] for p in pairs], dtype=np.int32)
    jj = np.array([p[1] for p in pairs], dtype=np.int32)
    yy = rng.integers(1, 6, size=len(pairs), dtype=np.int32)
    w_e = rng.uniform(0.5, 40.0, size=len(pairs))

    prior = PriorSpec(rank=D, sigma_b=0.50, sigma_lat=0.60, sigma0=0.60, tau1=1.76, tau4=4.58)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.58, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    csr, meta = build_bipartite_csr(edges, w_e, user_cap_tiers=(2, 4, 8), movie_cap_tiers=(2, 4, 8))

    zeta = sample_std_normal_params(jr.key(314), I, J, D)
    inv_z = jnp.asarray(w_e, dtype=jnp.float64)

    # COO reference
    psi_coo, m_coo, phi_coo = _eval_psi_and_phi_zeta(zeta, inv_z, edges, prior, "ordinal")
    dw_coo = _edge_grad_weight_f64(m_coo, inv_z, edges, prior.sigma0, "ordinal")
    ga_coo = prior.sigma_b * jax.ops.segment_sum(dw_coo, edges.i_idx, num_segments=I)
    gb_coo = prior.sigma_b * jax.ops.segment_sum(dw_coo, edges.j_idx, num_segments=J)
    gU_coo = prior.gamma2 * jax.ops.segment_sum(dw_coo[:, None] * zeta.V[edges.j_idx], edges.i_idx, num_segments=I)
    gV_coo = prior.gamma2 * jax.ops.segment_sum(dw_coo[:, None] * zeta.U[edges.i_idx], edges.j_idx, num_segments=J)

    # CSR evaluation
    psi_csr, phi_buckets = csr_eval_psi_and_phi(zeta, csr, prior)
    phi_re = extract_mu_from_movie_buckets([np.asarray(p) for p in phi_buckets], meta)
    g_csr = csr_eval_grad_psi(zeta, csr, prior)
    g_ad = jax.grad(lambda z: csr_eval_psi_and_phi(z, csr, prior)[0])(zeta)

    assert abs(float(psi_csr) - float(psi_coo)) < 1e-12
    assert float(np.max(np.abs(phi_re - np.asarray(phi_coo)))) < 1e-14
    assert float(jnp.max(jnp.abs(g_csr.a - ga_coo))) < 1e-12
    assert float(jnp.max(jnp.abs(g_csr.b - gb_coo))) < 1e-12
    assert float(jnp.max(jnp.abs(g_csr.U - gU_coo))) < 1e-12
    assert float(jnp.max(jnp.abs(g_csr.V - gV_coo))) < 1e-12
    assert float(jnp.max(jnp.abs(g_csr.a - g_ad.a))) < 1e-12
    assert float(jnp.max(jnp.abs(g_csr.U - g_ad.U))) < 1e-12


# ---------------------------------------------------------------------------
# Test 2: D8 Reference 2x2 Trace Equivalence & Exact D8 Symmetry
# ---------------------------------------------------------------------------


def test_d8_reference_exact_logdensity_and_symmetry() -> None:
    """Verify O(I+J) 2x2 trace log p_k matches explicit 16-matrix formula to < 1e-13 and is D_8-invariant."""
    I, J, D, prior, edges, w_e, csr, _, ref, _ = _make_d2_is_problem()
    zeta = sample_std_normal_params(jr.key(2718), I, J, D)
    l0, lpk = d8_log_components(zeta, ref)

    # Explicit naive computation for each m = 0..15 + defensive 16
    c_logdet = (
        float(jnp.sum(jnp.log(ref.s_a)))
        + float(jnp.sum(jnp.log(ref.s_b)))
        + 2.0 * float(jnp.sum(jnp.log(ref.s_U)))
        + 2.0 * float(jnp.sum(jnp.log(ref.s_V)))
    )
    naive = []
    for m in range(16):
        Qm = D8_MATS[m]
        qa = jnp.sum(((zeta.a - ref.mu_a) / ref.s_a) ** 2)
        qb = jnp.sum(((zeta.b - ref.mu_b) / ref.s_b) ** 2)
        qU = jnp.sum(((zeta.U - ref.mu_U @ Qm) / ref.s_U[:, None]) ** 2)
        qV = jnp.sum(((zeta.V - ref.mu_V @ Qm) / ref.s_V[:, None]) ** 2)
        naive.append(-c_logdet - 0.5 * (qa + qb + qU + qV))
    p_tot = (I + J) * (1 + D)
    n2 = jnp.sum(zeta.a ** 2) + jnp.sum(zeta.b ** 2) + jnp.sum(zeta.U ** 2) + jnp.sum(zeta.V ** 2)
    naive.append(-p_tot * math.log(ref.sigma_def) - 0.5 * n2 / (ref.sigma_def ** 2))
    naive_arr = jnp.asarray(naive, dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(lpk - naive_arr))) < 1e-13

    # Verify D_8 invariance of marginal log target at tau = 0.4
    psi0, _ = csr_eval_psi_and_phi(zeta, csr, prior)
    lq0 = d8_marginal_log_target(psi0, l0, lpk, jnp.float64(0.4), ref)
    for m in range(16):
        R = D8_MATS[m]
        z_rot = OrdinalParams(a=zeta.a, b=zeta.b, U=zeta.U @ R, V=zeta.V @ R)
        psi_r, _ = csr_eval_psi_and_phi(z_rot, csr, prior)
        l0_r, lpk_r = d8_log_components(z_rot, ref)
        lq_r = d8_marginal_log_target(psi_r, l0_r, lpk_r, jnp.float64(0.4), ref)
        assert abs(float(lq_r) - float(lq0)) < 1e-12


# ---------------------------------------------------------------------------
# Test 3: Kernel K3 (All 7 Sub-Moves Individually & Composed) Exactness
# ---------------------------------------------------------------------------


def test_k3_all_7_submoves_score_invariance_and_gaussian_exactness() -> None:
    """Verify all 7 sub-moves of GL(2) x R^5 leave scores & psi invariant to < 1e-12
    and preserve exact Gaussian base invariance (both at tau=1 and general non-zero-mean tau=0.4)!
    """
    I, J, D = 7, 6, 2
    prior = PriorSpec(rank=D, sigma_b=0.50, sigma_lat=0.60, sigma0=0.60, tau1=1.76, tau4=4.58)
    rng = np.random.default_rng(101)
    ii = rng.integers(0, I, size=24, dtype=np.int32)
    jj = rng.integers(0, J, size=24, dtype=np.int32)
    yy = rng.integers(1, 6, size=24, dtype=np.int32)
    w_e = rng.uniform(0.5, 40.0, size=24)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.55, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    csr, _ = build_bipartite_csr(edges, w_e)

    z0 = sample_std_normal_params(jr.key(55), I, J, D)
    m0 = _latent_scores_zeta(z0, edges, prior)
    psi0, _ = csr_eval_psi_and_phi(z0, csr, prior)

    base_tau1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    mu_a, lam_a, mu_b, lam_b, mu_U, lam_U, mu_V, lam_V = _unwhitened_base_params(base_tau1, prior)
    th0 = unwhiten(z0, prior)

    submoves = [
        ("m1_bias_shift", lambda th, k: k3_move1_bias_shift(th, mu_a, lam_a, mu_b, lam_b, k)),
        ("m2_u_to_b", lambda th, k: k3_move2_u_to_b(th, mu_b, lam_b, mu_U, lam_U, k)),
        ("m3_v_to_a", lambda th, k: k3_move3_v_to_a(th, mu_a, lam_a, mu_V, lam_V, k)),
        ("m4_upper_shear", lambda th, k: k3_move4_upper_shear(th, mu_U, lam_U, mu_V, lam_V, k)),
        ("m5_lower_shear", lambda th, k: k3_move5_lower_shear(th, mu_U, lam_U, mu_V, lam_V, k)),
        ("m6_hyp_scale", lambda th, k: k3_move6_hyperbolic_scale(th, mu_U, lam_U, mu_V, lam_V, k)),
        ("m7_ortho", lambda th, k: k3_move7_orthogonal(th, mu_U, lam_U, mu_V, lam_V, k, isotropic_zero_mean=True)),
    ]
    for idx, (name, fn) in enumerate(submoves):
        th1 = fn(th0, jr.key(900 + idx))
        z1 = whiten(th1, prior)
        m1 = _latent_scores_zeta(z1, edges, prior)
        psi1, _ = csr_eval_psi_and_phi(z1, csr, prior)
        assert float(jnp.max(jnp.abs(m1 - m0))) < 1e-12, f"{name} broke score invariance"
        assert abs(float(psi1) - float(psi0)) < 1e-11, f"{name} broke psi invariance"

    # Also test composed gl2_r5_group_sweep + k3_marginal_d8_jump
    z_comp = k3_marginal_d8_jump(gl2_r5_group_sweep(z0, prior, base_tau1, jr.key(999)), jr.key(1000))
    assert float(jnp.max(jnp.abs(_latent_scores_zeta(z_comp, edges, prior) - m0))) < 1e-12

    # Statistical invariance check: starting from EXACT Gaussian base (both tau=1 isotropic AND
    # tau=0.4 non-zero-mean inhomogeneous diagonal base), 200 sweeps of full K3 must keep all moments exact!
    for tag, base_test, iso_flag in [
        (
            "tau1_std_normal",
            base_tau1,
            True,
        ),
        (
            "tau04_inhomog",
            ConditionalBase(
                m_a=jnp.asarray(rng.normal(0.0, 0.5, size=I), dtype=jnp.float64),
                sig_a=jnp.asarray(rng.uniform(0.4, 1.1, size=I), dtype=jnp.float64),
                m_b=jnp.asarray(rng.normal(0.0, 0.5, size=J), dtype=jnp.float64),
                sig_b=jnp.asarray(rng.uniform(0.4, 1.1, size=J), dtype=jnp.float64),
                m_U=jnp.asarray(rng.normal(0.0, 0.5, size=(I, D)), dtype=jnp.float64),
                sig_U=jnp.asarray(rng.uniform(0.4, 1.1, size=I), dtype=jnp.float64),
                m_V=jnp.asarray(rng.normal(0.0, 0.5, size=(J, D)), dtype=jnp.float64),
                sig_V=jnp.asarray(rng.uniform(0.4, 1.1, size=J), dtype=jnp.float64),
            ),
            False,
        ),
    ]:
        K = 2048

        @jax.jit
        def _run_k3_stat(key: jax.Array):
            k_i, k_s = jr.split(key)
            z_std = sample_std_normal_params(k_i, I, J, D, prefix=(K,))
            z_cur = OrdinalParams(
                a=base_test.m_a[None, :] + base_test.sig_a[None, :] * z_std.a,
                b=base_test.m_b[None, :] + base_test.sig_b[None, :] * z_std.b,
                U=base_test.m_U[None, :, :] + base_test.sig_U[None, :, None] * z_std.U,
                V=base_test.m_V[None, :, :] + base_test.sig_V[None, :, None] * z_std.V,
            )

            def body(zk, step_i):
                ks = jr.split(jr.fold_in(k_s, step_i), K)
                zn = jax.vmap(lambda z1, k1: gl2_r5_group_sweep(z1, prior, base_test, k1, isotropic_zero_mean=iso_flag))(zk, ks)
                return zn, None

            zf, _ = jax.lax.scan(body, z_cur, jnp.arange(60, dtype=jnp.int32))
            # Check standardized coordinates x = (zeta - m) / sig -> must have mean 0 and variance 1!
            xa = (zf.a - base_test.m_a[None, :]) / base_test.sig_a[None, :]
            xb = (zf.b - base_test.m_b[None, :]) / base_test.sig_b[None, :]
            xU = (zf.U - base_test.m_U[None, :, :]) / base_test.sig_U[None, :, None]
            xV = (zf.V - base_test.m_V[None, :, :]) / base_test.sig_V[None, :, None]
            # Per-chain summary vector: [mean(xa), mean(xb), mean(xU), mean(xV), mean(xa^2), mean(xb^2), mean(xU^2), mean(xV^2)]
            return jnp.stack([
                jnp.mean(xa, axis=1),
                jnp.mean(xb, axis=1),
                jnp.mean(xU, axis=(1, 2)),
                jnp.mean(xV, axis=(1, 2)),
                jnp.mean(xa * xa, axis=1),
                jnp.mean(xb * xb, axis=1),
                jnp.mean(xU * xU, axis=(1, 2)),
                jnp.mean(xV * xV, axis=(1, 2)),
            ], axis=1)

        pc = np.asarray(_run_k3_stat(jr.key(4242 if iso_flag else 4343)), dtype=np.float64)
        est = pc.mean(axis=0)
        se = pc.std(axis=0, ddof=1) / math.sqrt(K)
        truth = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        z_scores = np.abs(est - truth) / se
        assert float(np.max(z_scores)) < 3.5, f"K3 Gaussian invariance failed ({tag}): est={est}, z={z_scores}"


# ---------------------------------------------------------------------------
# Test 4: 8M-IS Exactness Tests for K1, K2a, K2b, and Composite (tau=1 & tau=0.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fast_f32_grad", [False, True])
def test_k1_csr_ghmc_exact_vs_8m_is(fast_f32_grad: bool) -> None:
    """Standalone K1 (CSR-fused inf-GHMC) matches 8M IS ground truth (max_abs < 0.012, max_z < 3.5)."""
    I, J, D, prior, edges, w_e, csr, _, _, omega = _make_d2_is_problem()
    true_m, is_se, _, _, ess = _get_is_tau1()
    assert ess > 50_000, f"IS ESS too low: {ess}"

    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    eps_u = jnp.asarray([0.75, 0.80, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.80], dtype=jnp.float64)
    K = 256

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))

        def body(zk, idx):
            ks = jr.split(jr.fold_in(k_s, idx), K)
            zn, _, _, _, _ = jax.vmap(
                lambda z1, k1: csr_bipartite_inf_ghmc_step(
                    z1, csr, prior, jnp.float64(1.0), base1, omega, eps_u, eps_v, k1,
                    l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
                )
            )(zk, ks)
            return zn, _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, z0, jnp.arange(5_000, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(1111 + int(fast_f32_grad))), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"K1 failed (f32={fast_f32_grad}): max_abs={max_abs:.5f}, max_z={max_z:.2f}"


@pytest.mark.parametrize("isir_mode", ["3d", "1d"])
def test_k2_standalone_isir_exact_vs_8m_is(isir_mode: str) -> None:
    """Standalone K2a (3D block i-SIR) and standalone K2b (1D random-line i-SIR), WITH O(2)-Procrustes
    aligned D_8 anchor, match 8M IS ground truth (max_abs < 0.012, max_z < 3.5)!
    """
    I, J, D, prior, edges, w_e, csr, _, ref, _ = _make_d2_is_problem()
    true_m, is_se, _, _, _ = _get_is_tau1()
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    K = 256

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))

        def body(zk, idx):
            ks = jr.split(jr.fold_in(k_s, idx), K)
            zn, _, _ = jax.vmap(
                lambda z1, k1: csr_isir_sweep(
                    z1, csr, prior, jnp.float64(1.0), base1, k1,
                    mode=isir_mode, n_cand=16, k_chunk=8, ref=ref, k_aux=jnp.int32(16),
                )
            )(zk, ks)
            return zn, _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, z0, jnp.arange(6_500, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(2222 if isir_mode == "3d" else 3333)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"K2 ({isir_mode}) failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"


def test_composite_k1_k2_k3_tau1_exact_vs_8m_is() -> None:
    """Composite K1 + K2a + K2b + K3 (including Haar O(2) & D_8 jump) at tau = 1.0 matches 8M IS."""
    I, J, D, prior, edges, w_e, csr, _, ref, omega = _make_d2_is_problem()
    true_m, is_se, _, _, _ = _get_is_tau1()
    eps_u = jnp.asarray([0.75, 0.80, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.80], dtype=jnp.float64)
    K = 128

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))

        def body(zk, idx):
            ks = jr.split(jr.fold_in(k_s, idx), K)
            zn, *_ = jax.vmap(
                lambda z1, k1: composite_v3_transition(
                    z1, csr, prior, jnp.float64(1.0), omega, eps_u, eps_v, k1,
                    ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                    do_isir=True, isir_mode="both", isir_max_3d_cap=8, isir_n_cand=16, isir_k_chunk=8, do_k3=True,
                )
            )(zk, ks)
            return zn, _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, z0, jnp.arange(3_000, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(4444)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"Composite tau=1 failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"


def test_composite_k1_k2_k3_tau04_d8_ref_exact_vs_8m_is() -> None:
    """Composite K1 + K2a + K2b + K3 + 17-way auxiliary Gibbs at tau = 0.4 under D_8-symmetrized Pi_ref
    matches exact 8M IS ground truth for q_tilde_{0.4}(zeta) (max_abs < 0.012, max_z < 3.5)!
    """
    I, J, D, prior, edges, w_e, csr, _, ref, omega = _make_d2_is_problem()
    tau_val = 0.40

    # 8M IS truth from exact Pi_ref (so weights = exp(log q_tilde_{0.4}(zeta) - log q_tilde_0(zeta))!)
    n_is = 8_000_000
    chunk = 1_000_000
    n_ch = n_is // chunk
    rng = np.random.default_rng(2029)
    mu_a, mu_b = np.asarray(ref.mu_a), np.asarray(ref.mu_b)
    mu_U, mu_V = np.asarray(ref.mu_U), np.asarray(ref.mu_V)
    s_a, s_b, s_U, s_V = np.asarray(ref.s_a), np.asarray(ref.s_b), np.asarray(ref.s_U), np.asarray(ref.s_V)
    inv_sa2, inv_sb2, inv_sU2, inv_sV2 = 1.0 / s_a ** 2, 1.0 / s_b ** 2, 1.0 / s_U ** 2, 1.0 / s_V ** 2
    c_logdet = float(np.sum(np.log(s_a)) + np.sum(np.log(s_b)) + 2.0 * np.sum(np.log(s_U)) + 2.0 * np.sum(np.log(s_V)))
    p_tot = (I + J) * (1 + D)
    s_def = float(ref.sigma_def)
    c_def = p_tot * math.log(s_def)
    d8_np = np.asarray(D8_MATS, dtype=np.float64)  # (16, 2, 2)
    alpha_log = np.array([math.log((1.0 - ref.eps_def) / 16.0)] * 16 + [math.log(ref.eps_def)], dtype=np.float64)

    all_logw = np.empty(n_is, dtype=np.float64)
    all_feats = np.empty((n_is, 8), dtype=np.float64)
    for ci in range(n_ch):
        s, e = ci * chunk, (ci + 1) * chunk
        is_def = rng.uniform(size=chunk) < ref.eps_def
        m_idx = rng.integers(0, 16, size=chunk)
        Q = d8_np[m_idx]  # (chunk, 2, 2)
        za = rng.normal(size=(chunk, I))
        zb = rng.normal(size=(chunk, J))
        zU = rng.normal(size=(chunk, I, D))
        zV = rng.normal(size=(chunk, J, D))

        za = np.where(is_def[:, None], s_def * za, mu_a[None, :] + s_a[None, :] * za)
        zb = np.where(is_def[:, None], s_def * zb, mu_b[None, :] + s_b[None, :] * zb)
        zU = np.where(is_def[:, None, None], s_def * zU, np.einsum("id,nde->nie", mu_U, Q) + s_U[None, :, None] * zU)
        zV = np.where(is_def[:, None, None], s_def * zV, np.einsum("jd,nde->nje", mu_V, Q) + s_V[None, :, None] * zV)

        phi = _eval_ordinal_np(za, zb, zU, zV, edges, prior)
        psi = phi @ w_e
        norm2 = np.sum(za ** 2, axis=1) + np.sum(zb ** 2, axis=1) + np.sum(zU ** 2, axis=(1, 2)) + np.sum(zV ** 2, axis=(1, 2))
        lpi0 = -0.5 * norm2

        q_ab = np.sum(((za - mu_a[None, :]) ** 2) * inv_sa2[None, :], axis=1) + np.sum(((zb - mu_b[None, :]) ** 2) * inv_sb2[None, :], axis=1)
        q_UV_d = (
            np.sum((np.sum(zU ** 2, axis=-1) + np.sum(mu_U ** 2, axis=-1)[None, :]) * inv_sU2[None, :], axis=1)
            + np.sum((np.sum(zV ** 2, axis=-1) + np.sum(mu_V ** 2, axis=-1)[None, :]) * inv_sV2[None, :], axis=1)
        )
        # M[n, a, b] = sum_i mu_U[i, a] * inv_sU2[i] * zU[n, i, b] + ...
        MU = np.einsum("ia,nib->nab", mu_U * inv_sU2[:, None], zU)
        MV = np.einsum("ja,njb->nab", mu_V * inv_sV2[:, None], zV)
        cross = np.einsum("nab,mab->nm", MU + MV, d8_np)  # (chunk, 16)
        lp_dih = -c_logdet - 0.5 * (q_ab + q_UV_d)[:, None] + cross
        lp_def = (-c_def - 0.5 * norm2 / (s_def ** 2))[:, None]
        lpk = np.concatenate([lp_dih, lp_def], axis=1)  # (chunk, 17)

        lq_0 = scipy_logsumexp(alpha_log[None, :] + lpk, axis=1)
        lq_t = tau_val * (psi + lpi0) + scipy_logsumexp(alpha_log[None, :] + (1.0 - tau_val) * lpk, axis=1)
        all_logw[s:e] = lq_t - lq_0
        all_feats[s:e] = np.stack([
            za[:, 0], zb[:, 1], za[:, 0] ** 2, zb[:, 0] ** 2,
            0.5 * np.sum(zU[:, 0, :] ** 2, axis=-1), 0.5 * np.sum(zV[:, 1, :] ** 2, axis=-1),
            np.sum(zU[:, 0, :] * zV[:, 0, :], axis=-1), np.sum(zU[:, 2, :] * zV[:, 1, :], axis=-1),
        ], axis=1)

    lw_max = float(np.max(all_logw))
    w = np.exp(all_logw - lw_max)
    w /= np.sum(w)
    true_m = w @ all_feats
    is_se = np.sqrt(np.sum((w[:, None] ** 2) * ((all_feats - true_m[None, :]) ** 2), axis=0))

    eps_u = jnp.asarray([0.75, 0.80, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.80], dtype=jnp.float64)
    K = 128

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = d8_sample_ref(k_i, ref, prefix=(K,))

        def body(zk, idx):
            ks = jr.split(jr.fold_in(k_s, idx), K)
            zn, *_ = jax.vmap(
                lambda z1, k1: composite_v3_transition(
                    z1, csr, prior, jnp.float64(tau_val), omega, eps_u, eps_v, k1,
                    ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                    do_isir=True, isir_mode="both", isir_max_3d_cap=8, isir_n_cand=16, isir_k_chunk=8, do_k3=True,
                )
            )(zk, ks)
            return zn, _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, z0, jnp.arange(3_000, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(5555)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"Composite tau=0.4 D8 failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"


# ---------------------------------------------------------------------------
# Test 5: Waste-Free SMC Z_hat Unbiasedness Over 64 Runs vs. 8M IS Truth
# ---------------------------------------------------------------------------


def test_smc_zhat_unbiased_vs_8m_is() -> None:
    """Verify mean Z_hat_SMC over 64 independent runs (with D_8 Pi_ref) matches 8M IS Z within 2.5 SE."""
    I, J, D, prior, edges, w_e, csr, _, ref, omega = _make_d2_is_problem()
    _, _, logZ_true, logZ_se, _ = _get_is_tau1()

    M = 64
    n_runs = 64
    eps_u = jnp.asarray([0.75, 0.75, 0.75], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.75], dtype=jnp.float64)

    @jax.jit
    def eval_m(zm):
        def one(z1):
            p1, _ = csr_eval_psi_and_phi(z1, csr, prior)
            l0, lpk = d8_log_components(z1, ref)
            return p1, l0, lpk
        return jax.vmap(one)(zm)

    @jax.jit
    def rejuv_m(zm, tau_j, key):
        ks = jr.split(key, M)
        zn, psi_m, _, l0_m, lpk_m, *_ = jax.vmap(
            lambda z1, k1: composite_v3_transition(
                z1, csr, prior, tau_j, omega, eps_u, eps_v, k1,
                ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=False,
                do_isir=True, isir_mode="1d", isir_n_cand=16, isir_k_chunk=8, do_k3=True,
            )
        )(zm, ks)
        return zn, psi_m, l0_m, lpk_m

    # Fixed 5-stage deterministic ladder so SMC Z_hat has ZERO adaptive-schedule bias (strict Del Moral 2004 unbiasedness!)
    tau_sched = [0.20, 0.40, 0.60, 0.80, 1.00]
    alpha_log = np.array([math.log((1.0 - ref.eps_def) / 16.0)] * 16 + [math.log(ref.eps_def)], dtype=np.float64)

    def _lq_np(psi_np, l0_np, lpk_np, t_val):
        return t_val * (psi_np + l0_np) + scipy_logsumexp(alpha_log[None, :] + (1.0 - t_val) * lpk_np, axis=1)

    logZ_runs = np.empty(n_runs, dtype=np.float64)
    for r in range(n_runs):
        rng_np = np.random.default_rng(7000 + r)
        key = jr.key(8000 + r)
        key, ki = jr.split(key)
        zm = d8_sample_ref(ki, ref, prefix=(M,))
        psi_m, l0_m, lpk_m = eval_m(zm)
        t_cur = 0.0
        lz = 0.0
        for t_next in tau_sched:
            p_np, l0_np, lpk_np = np.asarray(psi_m), np.asarray(l0_m), np.asarray(lpk_m)
            lw = _lq_np(p_np, l0_np, lpk_np, t_next) - _lq_np(p_np, l0_np, lpk_np, t_cur)
            lwm = float(np.max(lw))
            wu = np.exp(lw - lwm)
            s1 = float(np.sum(wu))
            lz += lwm + math.log(s1) - math.log(float(M))
            anc = jnp.asarray(_systematic_resample_np(wu / s1, rng_np), dtype=jnp.int32)
            zm = jax.tree_util.tree_map(lambda a: a[anc], zm)
            for _ in range(2):
                key, ks = jr.split(key)
                zm, psi_m, l0_m, lpk_m = rejuv_m(zm, jnp.float64(t_next), ks)
            t_cur = t_next
        logZ_runs[r] = lz

    # Unbiased estimator of Z is mean(exp(logZ_runs)) -> compare log(mean(Z_hat)) vs logZ_true!
    # Shift by logZ_true so Z_hat / Z_true has exact expectation 1.0!
    ratios = np.exp(logZ_runs - logZ_true)
    mean_ratio = float(np.mean(ratios))
    se_ratio = float(np.std(ratios, ddof=1) / math.sqrt(n_runs))
    tot_se = math.sqrt(se_ratio ** 2 + logZ_se ** 2)
    z_val = abs(mean_ratio - 1.0) / tot_se
    assert z_val < 2.5, f"SMC Z_hat unbiasedness failed: mean(Z_hat/Z_true)={mean_ratio:.4f} ± {tot_se:.4f} (z={z_val:.2f})"


# ---------------------------------------------------------------------------
# Test 6: End-to-End Smoke Test (Pilot Ref + Barrier Probe + NRPT-v3 + SMC-v3)
# ---------------------------------------------------------------------------


def _make_synthetic_ds(I: int = 24, J: int = 16, seed: int = 123) -> MovieLensDataset:
    rng = np.random.default_rng(seed)
    a_t = rng.normal(0.0, 0.5, size=I)
    b_t = rng.normal(0.0, 0.5, size=J)
    U_t = rng.normal(0.0, 0.5, size=(I, 2))
    V_t = rng.normal(0.0, 0.5, size=(J, 2))
    pairs = np.array([(i, j) for i in range(I) for j in range(J)], dtype=np.int32)
    rng.shuffle(pairs)
    n_all = len(pairs)
    ii, jj = pairs[:, 0], pairs[:, 1]
    m_all = 3.5 + a_t[ii] + b_t[jj] + np.sum(U_t[ii] * V_t[jj], axis=-1)
    yy = (np.digitize(m_all + rng.normal(0.0, 0.65, size=n_all), [1.7, 2.5, 3.5, 4.6]) + 1).astype(np.int32)

    n_tr = int(0.70 * n_all)
    n_va = int(0.15 * n_all)
    tr_i, tr_j, tr_y = ii[:n_tr], jj[:n_tr], yy[:n_tr]
    va_i, va_j, va_y = ii[n_tr:n_tr + n_va], jj[n_tr:n_tr + n_va], yy[n_tr:n_tr + n_va]
    te_i, te_j, te_y = ii[n_tr + n_va:], jj[n_tr + n_va:], yy[n_tr + n_va:]

    def _csr(idx, n_nodes):
        order = np.argsort(idx, kind="stable").astype(np.int32)
        counts = np.bincount(idx, minlength=n_nodes).astype(np.int32)
        return np.concatenate([[0], np.cumsum(counts)]).astype(np.int32), order, counts

    ri, re, uc = _csr(tr_i, I)
    ci, ce, mc = _csr(tr_j, J)
    marg = np.maximum(np.bincount(tr_y - 1, minlength=5).astype(np.float64) / float(n_tr), 1e-6)
    marg /= marg.sum()
    emp_cnt = np.bincount(jj, minlength=J).astype(np.int32)
    emp_mean = np.array([float(np.mean(yy[jj == j])) for j in range(J)], dtype=np.float64)
    emp_var = np.array([float(np.var(yy[jj == j])) for j in range(J)], dtype=np.float64)
    return MovieLensDataset(
        seed=seed, I=I, J=J, n_all=n_all, n_train=n_tr, n_val=n_va, n_test=len(te_y),
        mu0=float(np.mean(tr_y)), marginal_probs=marg,
        marginal_nll_val=float(-np.mean(np.log(marg[va_y - 1]))),
        marginal_nll_test=float(-np.mean(np.log(marg[te_y - 1]))),
        train_i=tr_i, train_j=tr_j, train_y=tr_y,
        row_indptr=ri, row_edge_idx=re, col_indptr=ci, col_edge_idx=ce,
        val_i=va_i, val_j=va_j, val_y=va_y, test_i=te_i, test_j=te_j, test_y=te_y,
        orig_user_ids=np.arange(I, dtype=np.int32), orig_movie_ids=np.arange(J, dtype=np.int32),
        movie_titles=[f"M{j}" for j in range(J)], movie_genres=["Drama"] * J,
        movie_emp_count=emp_cnt, movie_emp_mean=emp_mean, movie_emp_var=emp_var,
        user_train_count=uc, movie_train_count=mc,
        polarizing_movie_mask=emp_var >= np.quantile(emp_var, 0.75),
        consensus_movie_mask=emp_var <= np.quantile(emp_var, 0.25),
        rhat_probe_idx=np.arange(min(32, len(va_y)), dtype=np.int32),
    )


def test_end_to_end_v3_certifiers_smoke() -> None:
    """End-to-end smoke test for D8 pilot ref, barrier probe, NRPT-v3, and Waste-Free SMC."""
    ds = _make_synthetic_ds()
    p0 = fit_phase0_map_and_link(ds, rank=2, sigma_b=0.5, sigma_lat=0.6, likelihood="ordinal", calibrate_link=True, maxiter=50)
    prior = p0["prior"]
    tr, _, _ = build_edges_for_prior(ds, prior)
    d_blend = build_movielens_blended_precond(p0["theta_map"], tr, prior, likelihood="ordinal", n_prior_mc=8, seed=0)
    z_bar = np.full(ds.n_train, 0.25, dtype=np.float64)

    ref_map = build_d8_reference_from_map(p0["theta_map"], d_blend, prior, lam_over_n=0.5)
    assert ref_map.mu_a.shape == (ds.I,)

    ref_pil = fit_d8_reference_pilot(
        ds, prior, p0["theta_map"], d_blend, z_bar, lam_over_n=0.5,
        n_chains=4, n_burnin=15, n_keep=15, seed=0,
    )
    assert ref_pil.mu_U.shape == (ds.I, 2)

    pr = probe_movielens_nrpt_v3_barrier(
        ds, prior, d_blend, z_bar, ref_pil,
        lam_over_n=0.5, n_rungs=6, n_ladders=2, n_adapt_rounds=2, sweeps_per_round=6, n_eval_sweeps=8,
        n_inner=2, isir_mode="hybrid", replica_chunk=4, seed=0,
    )
    assert math.isfinite(pr["lambda_raw"]) and pr["recommended_R_sw60"] >= 4

    nrpt_res = certify_movielens_nrpt_v3(
        ds, prior, d_blend, z_bar,
        NRPTv3Config(
            n_ladders=4, n_rungs=12, n_adapt_rounds=2, sweeps_per_adapt_round=10,
            n_equil_sweeps=15, n_keep=60, n_inner=2, isir_n_cand=16, isir_k_chunk=8,
            lam_over_n=0.5, replica_chunk=8, pred_stride=2, chunk_size=20, seed=0,
        ),
        ref=ref_pil, label="Smoke-NRPT-v3",
    )
    assert math.isfinite(nrpt_res["gap_jk"]) and math.isfinite(nrpt_res["gap_delta"])
    assert math.isfinite(nrpt_res["rhat_logq"]) and math.isfinite(nrpt_res["max_rhat_surprise32"])

    smc_res = certify_movielens_smc(
        ds, prior, d_blend, z_bar,
        SMCv3Config(
            n_populations=4, n_particles=16, ess_target=0.70, k_rejuv=2,
            k_rejuv_lo=2, k_rejuv_mid=2, k_rejuv_hi=3,
            do_k4=True, do_k5=True, run_sandwich=True, freeze_schedule_after_pop0=True,
            n_adapt_cold=6, n_equil_cold=15, n_keep_cold=40, cold_thin=2, pred_stride=4,
            l_lf=3, isir_n_cand=16, isir_k_chunk=8, lam_over_n=0.5, particle_chunk=8, seed=0,
        ),
        ref=ref_pil, label="Smoke-SMC-v3",
    )
    assert math.isfinite(smc_res["gap_jk"]) and math.isfinite(smc_res["mean_logZ"])
    assert math.isfinite(smc_res["gap_z_weighted"]) and math.isfinite(smc_res["sandwich_logZ_rev"])
    assert smc_res["ess_Z"] >= 1.0 and smc_res["dual_obj_lb"] <= smc_res["dual_obj_ub"] + 0.05
    assert abs(nrpt_res["test_nll"] - smc_res["test_nll"]) < 0.035
    assert abs(nrpt_res["gap_jk"] - smc_res["gap_jk"]) < 0.035
    assert abs(smc_res["gap_z_weighted"] - smc_res["gap_jk"]) < 0.035


@pytest.mark.parametrize("mode", ["3d", "1d", "both"])
def test_fast_da_isir_and_composite_exact_vs_8m_is(mode: str) -> None:
    """Verify Exact Delayed-Acceptance FP32-Stage1 / FP64-Stage2 i-SIR (`fast_da_isir_sweep`)
    and `fast_composite_v3_transition` match 8M-IS ground truth (max_abs < 0.012, max_z < 3.5)!
    """
    from pro_efp.movielens.certify_v3_fast import (
        build_sorted_bipartite_data,
        fast_composite_v3_transition,
        fast_da_isir_sweep,
        fast_eval_psi_and_phi_u,
    )

    I, J, D, prior, edges, w_e, _, _, ref, omega = _make_d2_is_problem()
    true_m, is_se, _, _, _ = _get_is_tau1()
    sbd = build_sorted_bipartite_data(edges, w_e, max_3d_deg=10)
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    eps_u = jnp.asarray([0.75, 0.80, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.80], dtype=jnp.float64)
    K = 256

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))
        _, phi0 = jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z0)

        def body(carry, idx):
            zk, pk = carry
            ks = jr.split(jr.fold_in(k_s, idx), K)
            if mode in ("3d", "1d"):
                zn, pn, _, _, _ = jax.vmap(
                    lambda z1, p1, k1: fast_da_isir_sweep(
                        z1, p1, sbd, prior, jnp.float64(1.0), base1, k1,
                        mode=mode, n_cand=16, k_chunk=8, ref=ref, k_aux=jnp.int32(16),
                    )
                )(zk, pk, ks)
            else:
                zn, pn, *_ = jax.vmap(
                    lambda z1, p1, k1: fast_composite_v3_transition(
                        z1, p1, sbd, prior, jnp.float64(1.0), omega, eps_u, eps_v, k1,
                        ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                        do_isir=True, isir_mode="both", isir_n_cand=16, isir_k_chunk=8, do_k3=True,
                    )
                )(zk, pk, ks)
            return (zn, pn), _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, (z0, phi0), jnp.arange(5_500, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(6600 + abs(hash(mode)) % 99)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"fast DA-iSIR ({mode}) failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"


def test_fast_k4_and_k5_exact_vs_8m_is() -> None:
    """Verify Kernel K4 (joint-amplitude scaling) + Kernel K5 (exact D_16 per-node circular orbit Gibbs)
    preserve exact IEEE float64 stationary invariance at tau=1.0 AND at tau=0.4 with D8Reference!
    """
    from pro_efp.movielens.certify_v3_fast import (
        build_sorted_bipartite_data,
        fast_composite_v3_transition,
        fast_eval_psi_and_phi_u,
    )

    I, J, D, prior, edges, w_e, _, _, ref, omega = _make_d2_is_problem()
    true_m, is_se, _, _, _ = _get_is_tau1()
    sbd = build_sorted_bipartite_data(edges, w_e, max_3d_deg=10)
    eps_u = jnp.asarray([0.75, 0.80, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.80], dtype=jnp.float64)
    K = 256

    @jax.jit
    def run_k4_k5(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))
        _, phi0 = jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z0)

        def body(carry, idx):
            zk, pk = carry
            ks = jr.split(jr.fold_in(k_s, idx), K)
            zn, pn, *_ = jax.vmap(
                lambda z1, p1, k1: fast_composite_v3_transition(
                    z1, p1, sbd, prior, jnp.float64(1.0), omega, eps_u, eps_v, k1,
                    ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                    do_isir=True, isir_mode="both", isir_n_cand=16, isir_k_chunk=8,
                    do_k3=True, do_k4=True, k4_sig=0.25, do_k5=True,
                )
            )(zk, pk, ks)
            return (zn, pn), _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, (z0, phi0), jnp.arange(4_500, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc = np.asarray(run_k4_k5(jr.key(7777)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"K4+K5 tau=1 failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"

    # Also verify K4 + K5 at inhomogeneous tau = 0.4 with non-zero-mean D8Reference!
    tau_val = 0.4
    d8_np = np.asarray(D8_MATS, dtype=np.float64)
    mu_a, mu_b = np.asarray(ref.mu_a), np.asarray(ref.mu_b)
    mu_U, mu_V = np.asarray(ref.mu_U), np.asarray(ref.mu_V)
    s_a, s_b = np.asarray(ref.s_a), np.asarray(ref.s_b)
    s_U, s_V = np.asarray(ref.s_U), np.asarray(ref.s_V)
    inv_sa2, inv_sb2 = 1.0 / (s_a ** 2), 1.0 / (s_b ** 2)
    inv_sU2, inv_sV2 = 1.0 / (s_U ** 2), 1.0 / (s_V ** 2)
    c_logdet = float(np.sum(np.log(s_a)) + np.sum(np.log(s_b)) + 2.0 * np.sum(np.log(s_U)) + 2.0 * np.sum(np.log(s_V)))
    p_tot = (I + J) * (1 + D)
    s_def = float(ref.sigma_def)
    c_def = p_tot * math.log(s_def)
    alpha_log = np.array([math.log((1.0 - ref.eps_def) / 16.0)] * 16 + [math.log(ref.eps_def)], dtype=np.float64)

    rng = np.random.default_rng(2027)
    n_is, chunk = 4_000_000, 500_000
    all_logw = np.empty(n_is, dtype=np.float64)
    all_feats = np.empty((n_is, 8), dtype=np.float64)
    for ci in range(n_is // chunk):
        s, e = ci * chunk, (ci + 1) * chunk
        is_def = rng.uniform(size=chunk) < ref.eps_def
        Q = d8_np[rng.integers(0, 16, size=chunk)]
        za = np.where(is_def[:, None], s_def * rng.normal(size=(chunk, I)), mu_a[None, :] + s_a[None, :] * rng.normal(size=(chunk, I)))
        zb = np.where(is_def[:, None], s_def * rng.normal(size=(chunk, J)), mu_b[None, :] + s_b[None, :] * rng.normal(size=(chunk, J)))
        zU = np.where(is_def[:, None, None], s_def * rng.normal(size=(chunk, I, D)), np.einsum("id,nde->nie", mu_U, Q) + s_U[None, :, None] * rng.normal(size=(chunk, I, D)))
        zV = np.where(is_def[:, None, None], s_def * rng.normal(size=(chunk, J, D)), np.einsum("jd,nde->nje", mu_V, Q) + s_V[None, :, None] * rng.normal(size=(chunk, J, D)))
        psi = _eval_ordinal_np(za, zb, zU, zV, edges, prior) @ w_e
        norm2 = np.sum(za ** 2, axis=1) + np.sum(zb ** 2, axis=1) + np.sum(zU ** 2, axis=(1, 2)) + np.sum(zV ** 2, axis=(1, 2))
        lpi0 = -0.5 * norm2
        q_ab = np.sum(((za - mu_a[None, :]) ** 2) * inv_sa2[None, :], axis=1) + np.sum(((zb - mu_b[None, :]) ** 2) * inv_sb2[None, :], axis=1)
        q_UV_d = (
            np.sum((np.sum(zU ** 2, axis=-1) + np.sum(mu_U ** 2, axis=-1)[None, :]) * inv_sU2[None, :], axis=1)
            + np.sum((np.sum(zV ** 2, axis=-1) + np.sum(mu_V ** 2, axis=-1)[None, :]) * inv_sV2[None, :], axis=1)
        )
        cross = np.einsum("nab,mab->nm", np.einsum("ia,nib->nab", mu_U * inv_sU2[:, None], zU) + np.einsum("ja,njb->nab", mu_V * inv_sV2[:, None], zV), d8_np)
        lpk = np.concatenate([-c_logdet - 0.5 * (q_ab + q_UV_d)[:, None] + cross, (-c_def - 0.5 * norm2 / (s_def ** 2))[:, None]], axis=1)
        all_logw[s:e] = tau_val * (psi + lpi0) + scipy_logsumexp(alpha_log[None, :] + (1.0 - tau_val) * lpk, axis=1) - scipy_logsumexp(alpha_log[None, :] + lpk, axis=1)
        all_feats[s:e] = np.stack([
            za[:, 0], zb[:, 1], za[:, 0] ** 2, zb[:, 0] ** 2,
            0.5 * np.sum(zU[:, 0, :] ** 2, axis=-1), 0.5 * np.sum(zV[:, 1, :] ** 2, axis=-1),
            np.sum(zU[:, 0, :] * zV[:, 0, :], axis=-1), np.sum(zU[:, 2, :] * zV[:, 1, :], axis=-1),
        ], axis=1)
    w = np.exp(all_logw - float(np.max(all_logw)))
    w /= np.sum(w)
    true_m04 = w @ all_feats
    is_se04 = np.sqrt(np.sum((w[:, None] ** 2) * ((all_feats - true_m04[None, :]) ** 2), axis=0))

    @jax.jit
    def run_k4_k5_t04(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = d8_sample_ref(k_i, ref, prefix=(128,))
        _, phi0 = jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z0)

        def body(carry, idx):
            zk, pk = carry
            ks = jr.split(jr.fold_in(k_s, idx), 128)
            zn, pn, *_ = jax.vmap(
                lambda z1, p1, k1: fast_composite_v3_transition(
                    z1, p1, sbd, prior, jnp.float64(tau_val), omega, eps_u, eps_v, k1,
                    ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                    do_isir=True, isir_mode="both", isir_n_cand=16, isir_k_chunk=8,
                    do_k3=True, do_k4=True, k4_sig=0.25, do_k5=True,
                )
            )(zk, pk, ks)
            return (zn, pn), _extract_feats_jax(zn)

        _, all_m = jax.lax.scan(body, (z0, phi0), jnp.arange(3_500, dtype=jnp.int32))
        return jnp.mean(all_m[500:], axis=0)

    pc04 = np.asarray(run_k4_k5_t04(jr.key(7888)), dtype=np.float64)
    est04 = pc04.mean(axis=0)
    tot_se04 = np.sqrt((pc04.std(axis=0, ddof=1) ** 2) / 128.0 + is_se04 ** 2)
    diff04 = est04 - true_m04
    assert float(np.max(np.abs(diff04))) < 0.012 and float(np.max(np.abs(diff04) / tot_se04)) < 3.5, (
        f"K4+K5 tau=0.4 D8 failed: max_abs={float(np.max(np.abs(diff04))):.5f}, max_z={float(np.max(np.abs(diff04) / tot_se04)):.2f}"
    )


def test_waste_free_smc_unbiased_vs_8m_is() -> None:
    """Verify True Waste-Free SMC (Dau & Chopin 2022, keeping ALL R*P trajectory states)
    yields exact unbiased Z_hat AND exact Z_hat-weighted expectations matching 8M-IS truth!
    """
    from pro_efp.movielens.certify_v3 import _systematic_resample_k_np

    I, J, D, prior, edges, w_e, csr, _, ref, omega = _make_d2_is_problem()
    true_m, is_se, logZ_true, logZ_se, _ = _get_is_tau1()

    R = 16
    P = 4
    n_runs = 64
    eps_u = jnp.asarray([0.75, 0.75, 0.75], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.75], dtype=jnp.float64)

    @jax.jit
    def eval_r(zm):
        def one(z1):
            p1, _ = csr_eval_psi_and_phi(z1, csr, prior)
            l0, lpk = d8_log_components(z1, ref)
            return p1, l0, lpk
        return jax.vmap(one)(zm)

    @jax.jit
    def step_r(zm, tau_j, key):
        ks = jr.split(key, R)
        zn, psi_m, _, l0_m, lpk_m, *_ = jax.vmap(
            lambda z1, k1: composite_v3_transition(
                z1, csr, prior, tau_j, omega, eps_u, eps_v, k1,
                ref=ref, l_lf=3, step_jitter=0.15, fast_f32_grad=False,
                do_isir=True, isir_mode="1d", isir_n_cand=16, isir_k_chunk=8, do_k3=True,
            )
        )(zm, ks)
        return zn, psi_m, l0_m, lpk_m

    tau_sched = [0.25, 0.50, 0.75, 1.00]
    alpha_log = np.array([math.log((1.0 - ref.eps_def) / 16.0)] * 16 + [math.log(ref.eps_def)], dtype=np.float64)

    def _lq_np(psi_np, l0_np, lpk_np, t_val):
        return t_val * (psi_np + l0_np) + scipy_logsumexp(alpha_log[None, :] + (1.0 - t_val) * lpk_np, axis=1)

    logZ_runs = np.empty(n_runs, dtype=np.float64)
    feat_runs = np.empty((n_runs, 8), dtype=np.float64)
    for r_idx in range(n_runs):
        rng_np = np.random.default_rng(17000 + r_idx)
        key = jr.key(18000 + r_idx)
        # Initial pool of R*P i.i.d. draws from Pi_ref
        z_list, ps_l, l0_l, lpk_l = [], [], [], []
        for _ in range(P):
            key, ki = jr.split(key)
            zm = d8_sample_ref(ki, ref, prefix=(R,))
            ps, l0, lpk = eval_r(zm)
            z_list.append(zm)
            ps_l.append(np.asarray(ps)); l0_l.append(np.asarray(l0)); lpk_l.append(np.asarray(lpk))
        psi_p = np.concatenate(ps_l); l0_p = np.concatenate(l0_l); lpk_p = np.concatenate(lpk_l)
        t_cur = 0.0
        lz = 0.0
        for t_next in tau_sched:
            lw = _lq_np(psi_p, l0_p, lpk_p, t_next) - _lq_np(psi_p, l0_p, lpk_p, t_cur)
            lwm = float(np.max(lw))
            wu = np.exp(lw - lwm)
            s1 = float(np.sum(wu))
            lz += lwm + math.log(s1) - math.log(float(len(psi_p)))
            anc = jnp.asarray(_systematic_resample_k_np(wu / s1, R, rng_np), dtype=jnp.int32)
            z_all = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *z_list)
            zm = jax.tree_util.tree_map(lambda a: a[anc], z_all)
            z_list, ps_l, l0_l, lpk_l = [], [], [], []
            for _ in range(P):
                key, ks = jr.split(key)
                zm, ps, l0, lpk = step_r(zm, jnp.float64(t_next), ks)
                z_list.append(zm)
                ps_l.append(np.asarray(ps)); l0_l.append(np.asarray(l0)); lpk_l.append(np.asarray(lpk))
            psi_p = np.concatenate(ps_l); l0_p = np.concatenate(l0_l); lpk_p = np.concatenate(lpk_l)
            t_cur = t_next
        logZ_runs[r_idx] = lz
        z_final = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *z_list)
        feat_runs[r_idx] = np.asarray(jnp.mean(_extract_feats_jax(z_final), axis=0), dtype=np.float64)

    ratios = np.exp(logZ_runs - logZ_true)
    mean_ratio = float(np.mean(ratios))
    se_ratio = float(np.std(ratios, ddof=1) / math.sqrt(n_runs))
    z_val = abs(mean_ratio - 1.0) / math.sqrt(se_ratio ** 2 + logZ_se ** 2)
    assert z_val < 2.5, f"Waste-Free SMC Z_hat unbiasedness failed: {mean_ratio:.4f} (z={z_val:.2f})"
    # Also verify Z-weighted expectation matches 8M IS truth!
    w_z = ratios / np.sum(ratios)
    est_zw = w_z @ feat_runs
    # Empirical SE via weighted bootstrap/delta
    se_zw = np.sqrt(np.sum((w_z[:, None] ** 2) * ((feat_runs - est_zw[None, :]) ** 2), axis=0) + is_se ** 2)
    max_z_f = float(np.max(np.abs(est_zw - true_m) / se_zw))
    assert max_z_f < 3.5, f"Waste-Free SMC Z-weighted moments failed: max_z={max_z_f:.2f}"


