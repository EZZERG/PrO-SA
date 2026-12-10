"""Exact detailed-balance, gradient, and end-to-end tests for MovieLens `Bipartite-PT-EFP` & `Bipartite-NRPT`."""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.special import erfc as scipy_erfc

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.model import OrdinalParams, PriorSpec, make_device_edges
from pro_efp.movielens.pt_efp import (
    BiasReference,
    BipartiteNRPTCertConfig,
    BipartiteOmega,
    MovieLensPTEFPConfig,
    _apply_gauge_whitened,
    _edge_grad_weight_f64,
    _eval_psi_and_phi_zeta,
    _feature_from_scores,
    _latent_scores_zeta,
    _tempered_bias_prior_params,
    bipartite_inf_ghmc_step,
    build_bias_reference,
    build_edges_for_prior,
    build_movielens_blended_precond,
    certify_movielens_bipartite_nrpt,
    fit_phase0_map_and_link,
    probe_movielens_nrpt_barrier,
    run_exact_gibbs_baseline,
    run_movielens_pt_efp,
    sample_reference_params,
    sample_std_normal_params,
)
from pro_efp.movielens.ps_baselines_v2 import (
    PSMCMCBipartiteConfig,
    PSMCMCJointConfig,
    ps_bipartite_inf_ghmc_step,
    ps_joint_inf_ghmc_step,
    run_ps_mcmc_bipartite_pig,
    run_ps_mcmc_joint,
    run_tempered_bayes_ordinal,
)


def _make_toy_edges(I: int = 2, J: int = 2, seed: int = 0, cutpoints=(1.7, 2.5, 3.5, 4.6)):
    rng = np.random.default_rng(seed)
    ii = np.array([0, 0, 1, 1], dtype=np.int32)
    jj = np.array([0, 1, 0, 1], dtype=np.int32)
    yy = np.array([1, 5, 4, 2], dtype=np.int32)
    return make_device_edges(ii, jj, yy, I=I, J=J, mu0=3.5, cutpoints=cutpoints)


@pytest.mark.parametrize("likelihood", ["ordinal", "gaussian"])
def test_analytic_whitened_gradient_matches_autodiff(likelihood: str) -> None:
    """Verify exact analytic whitened gradient matches JAX autodiff to < 1e-13."""
    I, J, D = 3, 4, 2
    rng = np.random.default_rng(42)
    ii = np.array([0, 0, 1, 1, 2, 2, 0, 2], dtype=np.int32)
    jj = np.array([0, 1, 1, 2, 2, 3, 3, 0], dtype=np.int32)
    yy = np.array([1, 2, 3, 4, 5, 1, 4, 5], dtype=np.int32)
    prior = PriorSpec(rank=D, sigma_b=0.5, sigma_lat=0.6, sigma0=0.83, tau1=1.72, tau4=4.62)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.55, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    inv_z = jnp.asarray(rng.uniform(0.5, 5.0, size=(len(ii),)), dtype=jnp.float64)
    zeta = sample_std_normal_params(jr.key(11), I, J, D)

    def _psi_fn(z: OrdinalParams) -> jnp.ndarray:
        psi, _, _ = _eval_psi_and_phi_zeta(z, inv_z, edges, prior, likelihood)
        return psi

    g_ad = jax.grad(_psi_fn)(zeta)
    m = _latent_scores_zeta(zeta, edges, prior)
    w = _edge_grad_weight_f64(m, inv_z, edges, prior.sigma0, likelihood)
    ga = prior.sigma_b * jax.ops.segment_sum(w, edges.i_idx, num_segments=I)
    gb = prior.sigma_b * jax.ops.segment_sum(w, edges.j_idx, num_segments=J)
    gU = prior.gamma2 * jax.ops.segment_sum(w[:, None] * zeta.V[edges.j_idx], edges.i_idx, num_segments=I)
    gV = prior.gamma2 * jax.ops.segment_sum(w[:, None] * zeta.U[edges.i_idx], edges.j_idx, num_segments=J)

    assert float(jnp.max(jnp.abs(g_ad.a - ga))) < 1e-13
    assert float(jnp.max(jnp.abs(g_ad.b - gb))) < 1e-13
    assert float(jnp.max(jnp.abs(g_ad.U - gU))) < 1e-13
    assert float(jnp.max(jnp.abs(g_ad.V - gV))) < 1e-13


@pytest.mark.parametrize("likelihood", ["ordinal", "gaussian"])
@pytest.mark.parametrize("fast_f32_grad", [False, True])
def test_bipartite_inf_ghmc_exact_detailed_balance_vs_is(likelihood: str, fast_f32_grad: bool) -> None:
    """Validate exact detailed balance of whitened exact-prior-split Bipartite inf-GHMC
    (with heterogeneous omega < 1 and > 1, step_jitter = 0.15, gauge moves, and BOTH
    pure FP64 and FP32-inner-grad + FP64-MH) against 2M-sample exact importance sampling!
    """
    I, J, D = 2, 2, 1
    prior = PriorSpec(rank=D, sigma_b=0.6, sigma_lat=0.7, sigma0=0.85, tau1=1.7, tau4=4.6)
    edges = _make_toy_edges(I=I, J=J, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    inv_z = jnp.asarray([4.0, 3.5, 2.8, 3.2], dtype=jnp.float64)
    tau = jnp.float64(0.85)
    omega = BipartiteOmega(
        a=jnp.asarray([0.60, 1.25], dtype=jnp.float64),
        b=jnp.asarray([1.15, 0.70], dtype=jnp.float64),
        u=jnp.asarray([0.75, 1.30], dtype=jnp.float64),
        v=jnp.asarray([1.20, 0.65], dtype=jnp.float64),
    )
    eps_u = jnp.asarray([0.85, 0.75], dtype=jnp.float64)
    eps_v = jnp.asarray([0.80, 0.90], dtype=jnp.float64)

    # 8,000,000-sample Importance Sampling ground truth from exact standard normal prior N(0, I_8)
    rng = np.random.default_rng(2026)
    n_is = 8_000_000
    za = rng.normal(size=(n_is, I))
    zb = rng.normal(size=(n_is, J))
    zU = rng.normal(size=(n_is, I, D))
    zV = rng.normal(size=(n_is, J, D))

    ii = np.asarray(edges.i_idx)
    jj = np.asarray(edges.j_idx)
    m_is = (
        edges.mu0
        + prior.sigma_b * (za[:, ii] + zb[:, jj])
        + prior.gamma2 * np.sum(zU[:, ii, :] * zV[:, jj, :], axis=-1)
    )
    if likelihood == "ordinal":
        inv_s0 = 1.0 / prior.sigma0
        uhi = (np.asarray(edges.tau_hi)[None, :] - m_is) * inv_s0
        ulo = (np.asarray(edges.tau_lo)[None, :] - m_is) * inv_s0
        c1 = np.asarray(edges.is_c1)[None, :]
        c5 = np.asarray(edges.is_c5)[None, :]
        c15 = np.asarray(edges.is_c15)[None, :]
        flip = ((ulo > 0.0) & (~c1)) | c5
        arg1 = np.where(flip, ulo, -uhi) / math.sqrt(2.0)
        arg2 = np.where(flip, uhi, -ulo) / math.sqrt(2.0)
        phi_is = np.maximum(0.5 * (scipy_erfc(arg1) - np.where(c15, 0.0, scipy_erfc(arg2))), 0.0)
    else:
        y_is = np.asarray(edges.y_int, dtype=np.float64)[None, :]
        phi_is = np.exp(-0.5 * ((y_is - m_is) / prior.sigma0) ** 2)

    logw = float(tau) * (phi_is @ np.asarray(inv_z))
    logw -= np.max(logw)
    w = np.exp(logw)
    w /= np.sum(w)

    feats = np.stack([
        za[:, 0],
        zb[:, 1],
        za[:, 0] ** 2,
        zb[:, 0] ** 2,
        zU[:, 0, 0] ** 2,
        zV[:, 1, 0] ** 2,
        zU[:, 0, 0] * zV[:, 0, 0],
    ], axis=1)
    true_moments = w @ feats
    is_se = np.sqrt(np.sum((w[:, None] ** 2) * ((feats - true_moments[None, :]) ** 2), axis=0))

    # Run 128 parallel chains for 5,000 sweeps (discard 500 burn-in) with gauge moves every 4 steps
    K = 128

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_std_normal_params(k_i, I, J, D, prefix=(K,))
        _, m0, phi0 = jax.vmap(lambda z1: _eval_psi_and_phi_zeta(z1, inv_z, edges, prior, likelihood))(z0)

        def step_body(carry, idx):
            zk, mk, phik = carry
            ks = jr.split(jr.fold_in(k_s, idx), K)
            do_g = ((idx + 1) % 4) == 0

            def one(z1, m1, p1, k1):
                kh, kg = jr.split(k1)
                zn, mn, pn, _, _, _ = bipartite_inf_ghmc_step(
                    z1, m1, p1, inv_z, tau, omega, eps_u, eps_v, edges, prior, kh,
                    likelihood=likelihood, l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
                )
                zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                return zn, mn, pn

            zn, mn, pn = jax.vmap(one)(zk, mk, phik, ks)
            moms = jnp.stack([
                zn.a[:, 0],
                zn.b[:, 1],
                zn.a[:, 0] ** 2,
                zn.b[:, 0] ** 2,
                zn.U[:, 0, 0] ** 2,
                zn.V[:, 1, 0] ** 2,
                zn.U[:, 0, 0] * zn.V[:, 0, 0],
            ], axis=1)
            return (zn, mn, pn), moms

        _, all_moms = jax.lax.scan(step_body, (z0, m0, phi0), jnp.arange(5_000, dtype=jnp.int32))
        return jnp.mean(all_moms[500:], axis=0)  # (K, 7)

    per_chain = np.asarray(run_chains(jr.key(777)), dtype=np.float64)
    est_moments = per_chain.mean(axis=0)
    mc_se = per_chain.std(axis=0, ddof=1) / math.sqrt(K)
    tot_se = np.sqrt(mc_se ** 2 + is_se ** 2)
    diff = est_moments - true_moments
    max_abs_err = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs_err < 0.012 and max_z < 3.5, (
        f"Exact detailed balance failed ({likelihood}, f32_grad={fast_f32_grad}): "
        f"est={est_moments}, true={true_moments}, max_abs_err={max_abs_err:.5f}, max_z={max_z:.2f}"
    )


def test_gauge_moves_leave_scores_invariant() -> None:
    """Verify whitened gauge Moves 3 & 4 leave every latent score m_e identically invariant."""
    I, J, D = 5, 4, 3
    prior = PriorSpec(rank=D, sigma_b=0.5, sigma_lat=0.6, sigma0=0.80)
    ii = np.array([0, 1, 2, 3, 4, 0, 2, 4], dtype=np.int32)
    jj = np.array([0, 1, 2, 3, 0, 2, 3, 1], dtype=np.int32)
    yy = np.array([1, 2, 3, 4, 5, 3, 2, 4], dtype=np.int32)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.5)
    z0 = sample_std_normal_params(jr.key(9), I, J, D)
    m0 = _latent_scores_zeta(z0, edges, prior)
    z1 = _apply_gauge_whitened(z0, prior, jr.key(10))
    m1 = _latent_scores_zeta(z1, edges, prior)
    assert float(jnp.max(jnp.abs(m0 - m1))) < 1e-13


def _make_synthetic_dataset(I: int = 24, J: int = 16, seed: int = 123) -> MovieLensDataset:
    rng = np.random.default_rng(seed)
    a_t = rng.normal(0.0, 0.5, size=I)
    b_t = rng.normal(0.0, 0.5, size=J)
    U_t = rng.normal(0.0, 0.5, size=(I, 2))
    V_t = rng.normal(0.0, 0.5, size=(J, 2))
    pairs = np.array([(i, j) for i in range(I) for j in range(J)], dtype=np.int32)
    rng.shuffle(pairs)
    n_all = len(pairs)
    ii = pairs[:, 0]
    jj = pairs[:, 1]
    m_all = 3.5 + a_t[ii] + b_t[jj] + np.sum(U_t[ii] * V_t[jj], axis=-1)
    y_star = m_all + rng.normal(0.0, 0.85, size=n_all)
    yy = (np.digitize(y_star, [1.6, 2.5, 3.5, 4.6]) + 1).astype(np.int32)

    n_tr = int(0.70 * n_all)
    n_va = int(0.15 * n_all)
    tr_i, tr_j, tr_y = ii[:n_tr], jj[:n_tr], yy[:n_tr]
    va_i, va_j, va_y = ii[n_tr:n_tr + n_va], jj[n_tr:n_tr + n_va], yy[n_tr:n_tr + n_va]
    te_i, te_j, te_y = ii[n_tr + n_va:], jj[n_tr + n_va:], yy[n_tr + n_va:]

    def _csr(idx, n_nodes):
        order = np.argsort(idx, kind="stable").astype(np.int32)
        counts = np.bincount(idx, minlength=n_nodes).astype(np.int32)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        return indptr, order, counts

    row_indptr, row_edge_idx, u_cnt = _csr(tr_i, I)
    col_indptr, col_edge_idx, m_cnt = _csr(tr_j, J)
    marg = np.bincount(tr_y - 1, minlength=5).astype(np.float64) / float(n_tr)
    marg = np.maximum(marg, 1e-6)
    marg /= np.sum(marg)
    emp_cnt = np.bincount(jj, minlength=J).astype(np.int32)
    emp_mean = np.array([float(np.mean(yy[jj == j])) for j in range(J)], dtype=np.float64)
    emp_var = np.array([float(np.var(yy[jj == j])) for j in range(J)], dtype=np.float64)
    return MovieLensDataset(
        seed=seed, I=I, J=J, n_all=n_all, n_train=n_tr, n_val=n_va, n_test=len(te_y),
        mu0=float(np.mean(tr_y)),
        marginal_probs=marg,
        marginal_nll_val=float(-np.mean(np.log(marg[va_y - 1]))),
        marginal_nll_test=float(-np.mean(np.log(marg[te_y - 1]))),
        train_i=tr_i, train_j=tr_j, train_y=tr_y,
        row_indptr=row_indptr, row_edge_idx=row_edge_idx,
        col_indptr=col_indptr, col_edge_idx=col_edge_idx,
        val_i=va_i, val_j=va_j, val_y=va_y,
        test_i=te_i, test_j=te_j, test_y=te_y,
        orig_user_ids=np.arange(I, dtype=np.int32),
        orig_movie_ids=np.arange(J, dtype=np.int32),
        movie_titles=[f"M{j}" for j in range(J)],
        movie_genres=["Drama"] * J,
        movie_emp_count=emp_cnt, movie_emp_mean=emp_mean, movie_emp_var=emp_var,
        user_train_count=u_cnt, movie_train_count=m_cnt,
        polarizing_movie_mask=emp_var >= np.quantile(emp_var, 0.75),
        consensus_movie_mask=emp_var <= np.quantile(emp_var, 0.25),
        rhat_probe_idx=np.arange(min(32, len(te_y)), dtype=np.int32),
    )


@pytest.mark.parametrize("likelihood", ["ordinal", "gaussian"])
def test_end_to_end_pipeline_smoke(likelihood: str) -> None:
    """Smoke-test Phase-0 MAP/link calibration, Gibbs baseline, NRPT probe, Bipartite-PT-EFP, and NRPT cert."""
    ds = _make_synthetic_dataset()
    p0 = fit_phase0_map_and_link(ds, rank=2, sigma_b=0.5, sigma_lat=0.6, likelihood=likelihood, calibrate_link=True, maxiter=80)
    prior = p0["prior"]
    assert math.isfinite(p0["test_nll"]) and prior.sigma0 > 0.1

    tr, _, _ = build_edges_for_prior(ds, prior)
    d_blend = build_movielens_blended_precond(p0["theta_map"], tr, prior, likelihood=likelihood, n_prior_mc=8, seed=0)

    gibbs = run_exact_gibbs_baseline(
        ds, prior, likelihood=likelihood, n_chains=2, n_burnin=16, n_sweeps=32, thin=2, edge_chunks=2, seed=0
    )
    assert math.isfinite(gibbs["test_nll"])

    pt_cfg = MovieLensPTEFPConfig(
        likelihood=likelihood,
        lam_over_n=0.5,
        n_rungs=6,
        n_cold=1,
        n_iters=40,
        n_inner=1,
        l_lf=2,
        n_ladder_rounds=3,
        gain_c=1.0,
        gain_beta=0.75,
        gain_b=20.0,
        rung_block=4,
        fast_f32_grad=True,
        pred_stride=5,
        chunk_size=10,
        log_every=20,
    )
    pt_res = run_movielens_pt_efp(ds, prior, d_blend, pt_cfg)
    assert math.isfinite(pt_res["test_nll"])
    assert pt_res["z_bar"].shape == (ds.n_train,)
    assert np.all(np.isfinite(pt_res["z_bar"]))

    probe = probe_movielens_nrpt_barrier(
        ds, prior, d_blend, pt_res["z_bar"],
        lam_over_n=0.5, likelihood=likelihood, n_rungs=6, n_ladders=2,
        n_adapt_rounds=3, sweeps_per_round=10, n_eval_sweeps=15, rung_block=4, fast_f32_grad=True, seed=0,
    )
    assert probe["lambda_thermo"] >= 0.0 and probe["recommended_R_sw60"] >= 4

    cert_cfg = BipartiteNRPTCertConfig(
        likelihood=likelihood,
        lam_over_n=0.5,
        n_rungs=6,
        n_ladders=2,
        n_inner=1,
        l_lf=2,
        n_adapt_rounds=3,
        sweeps_per_adapt_round=8,
        n_equil_sweeps=10,
        n_keep=24,
        rung_block=4,
        fast_f32_grad=True,
        chunk_size=12,
    )
    cert_res = certify_movielens_bipartite_nrpt(ds, prior, d_blend, pt_res["z_bar"], cert_cfg)
    assert math.isfinite(cert_res["test_nll"])
    assert math.isfinite(cert_res["rhat_logq"])


@pytest.mark.parametrize("fast_f32_grad", [False, True])
def test_bias_reference_tempered_inf_ghmc_exact_detailed_balance_vs_is(fast_f32_grad: bool) -> None:
    """Verify exact detailed balance of Bias-Reference tempered Bipartite inf-GHMC + tempered gauge
    Moves 3-4 + cached-phi (m_cur=None) at intermediate tau=0.62 against 8M-sample exact IS!
    """
    I, J, D = 2, 2, 1
    prior = PriorSpec(rank=D, sigma_b=0.6, sigma_lat=0.7, sigma0=0.65, tau1=1.7, tau4=4.6)
    edges = _make_toy_edges(I=I, J=J, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    inv_z = jnp.asarray([4.0, 3.5, 2.8, 3.2], dtype=jnp.float64)
    tau = jnp.float64(0.62)
    bref = BiasReference(
        mu_a=jnp.asarray([0.55, -0.40], dtype=jnp.float64),
        s_a=jnp.asarray([0.45, 0.70], dtype=jnp.float64),
        mu_b=jnp.asarray([-0.35, 0.60], dtype=jnp.float64),
        s_b=jnp.asarray([0.65, 0.50], dtype=jnp.float64),
    )
    omega = BipartiteOmega(
        a=jnp.asarray([0.70, 1.15], dtype=jnp.float64),
        b=jnp.asarray([1.10, 0.75], dtype=jnp.float64),
        u=jnp.asarray([0.80, 1.25], dtype=jnp.float64),
        v=jnp.asarray([1.20, 0.70], dtype=jnp.float64),
    )
    eps_u = jnp.asarray([0.80, 0.75], dtype=jnp.float64)
    eps_v = jnp.asarray([0.75, 0.85], dtype=jnp.float64)

    # Exact tempered prior params (m_tau, sig_tau) for IS proposal
    ma, sa, mb, sb_t = _tempered_bias_prior_params(tau, bref)
    ma_np, sa_np = np.asarray(ma), np.asarray(sa)
    mb_np, sb_np = np.asarray(mb), np.asarray(sb_t)

    rng = np.random.default_rng(2027)
    n_is = 8_000_000
    za = ma_np[None, :] + sa_np[None, :] * rng.normal(size=(n_is, I))
    zb = mb_np[None, :] + sb_np[None, :] * rng.normal(size=(n_is, J))
    zU = rng.normal(size=(n_is, I, D))
    zV = rng.normal(size=(n_is, J, D))

    ii, jj = np.asarray(edges.i_idx), np.asarray(edges.j_idx)
    m_is = edges.mu0 + prior.sigma_b * (za[:, ii] + zb[:, jj]) + prior.gamma2 * np.sum(zU[:, ii, :] * zV[:, jj, :], axis=-1)
    inv_s0 = 1.0 / prior.sigma0
    uhi = (np.asarray(edges.tau_hi)[None, :] - m_is) * inv_s0
    ulo = (np.asarray(edges.tau_lo)[None, :] - m_is) * inv_s0
    c1, c5, c15 = np.asarray(edges.is_c1)[None, :], np.asarray(edges.is_c5)[None, :], np.asarray(edges.is_c15)[None, :]
    flip = ((ulo > 0.0) & (~c1)) | c5
    arg1 = np.where(flip, ulo, -uhi) / math.sqrt(2.0)
    arg2 = np.where(flip, uhi, -ulo) / math.sqrt(2.0)
    phi_is = np.maximum(0.5 * (scipy_erfc(arg1) - np.where(c15, 0.0, scipy_erfc(arg2))), 0.0)

    logw = float(tau) * (phi_is @ np.asarray(inv_z))
    logw -= np.max(logw)
    w = np.exp(logw)
    w /= np.sum(w)

    feats = np.stack([
        za[:, 0], za[:, 1], zb[:, 0], zb[:, 1],
        za[:, 0] ** 2, zb[:, 1] ** 2, zU[:, 0, 0] ** 2, zU[:, 0, 0] * zV[:, 0, 0],
    ], axis=1)
    true_m = w @ feats
    is_se = np.sqrt(np.sum((w[:, None] ** 2) * ((feats - true_m[None, :]) ** 2), axis=0))

    K = 128

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        z0 = sample_reference_params(k_i, I, J, D, bias_ref=bref, prefix=(K,))
        _, _, phi0 = jax.vmap(lambda z1: _eval_psi_and_phi_zeta(z1, inv_z, edges, prior, "ordinal"))(z0)

        def step_body(carry, idx):
            zk, phik = carry
            ks = jr.split(jr.fold_in(k_s, idx), K)
            do_g = ((idx + 1) % 4) == 0

            def one(z1, p1, k1):
                kh, kg = jr.split(k1)
                zn, _, pn, _, _, _ = bipartite_inf_ghmc_step(
                    z1, None, p1, inv_z, tau, omega, eps_u, eps_v, edges, prior, kh,
                    likelihood="ordinal", l_lf=3, step_jitter=0.15,
                    fast_f32_grad=fast_f32_grad, bias_ref=bref,
                )
                zn = jax.lax.cond(
                    do_g,
                    lambda a: _apply_gauge_whitened(a[0], prior, a[1], tau=tau, bias_ref=bref),
                    lambda a: a[0],
                    (zn, kg),
                )
                return zn, pn

            zn, pn = jax.vmap(one)(zk, phik, ks)
            moms = jnp.stack([
                zn.a[:, 0], zn.a[:, 1], zn.b[:, 0], zn.b[:, 1],
                zn.a[:, 0] ** 2, zn.b[:, 1] ** 2, zn.U[:, 0, 0] ** 2, zn.U[:, 0, 0] * zn.V[:, 0, 0],
            ], axis=1)
            return (zn, pn), moms

        _, all_moms = jax.lax.scan(step_body, (z0, phi0), jnp.arange(5_000, dtype=jnp.int32))
        return jnp.mean(all_moms[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(888)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.012 and max_z < 3.5, f"Bias-ref detailed balance failed: max_abs={max_abs:.5f}, max_z={max_z:.2f}"


@pytest.mark.parametrize("kernel_kind", ["bipartite_pig", "joint"])
@pytest.mark.parametrize("fast_f32_grad", [False, True])
def test_ps_mcmc_kernels_exact_detailed_balance_vs_is(kernel_kind: str, fast_f32_grad: bool) -> None:
    """Verify exact detailed balance of BOTH `PS-MCMC-Bipartite-PiG` and `PS-MCMC-Joint` targeting
    the exact N=2 particle pseudo-posterior Pi_{n, 2} against 8M-sample exact IS!
    """
    I, J, D, N = 2, 2, 1, 2
    prior = PriorSpec(rank=D, sigma_b=0.6, sigma_lat=0.7, sigma0=0.65, tau1=1.7, tau4=4.6)
    edges = _make_toy_edges(I=I, J=J, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    lam_over_n = 1.5  # strong enough to move moments well away from prior!
    omega = BipartiteOmega(
        a=jnp.asarray([0.75, 1.15], dtype=jnp.float64),
        b=jnp.asarray([1.10, 0.80], dtype=jnp.float64),
        u=jnp.asarray([0.85, 1.20], dtype=jnp.float64),
        v=jnp.asarray([1.15, 0.75], dtype=jnp.float64),
    )

    # 8M IS ground truth for Pi_{n, 2}(zeta_1, zeta_2)
    rng = np.random.default_rng(2028)
    n_is = 8_000_000
    za = rng.normal(size=(n_is, N, I))
    zb = rng.normal(size=(n_is, N, J))
    zU = rng.normal(size=(n_is, N, I, D))
    zV = rng.normal(size=(n_is, N, J, D))

    ii, jj = np.asarray(edges.i_idx), np.asarray(edges.j_idx)
    inv_s0 = 1.0 / prior.sigma0
    c1, c5, c15 = np.asarray(edges.is_c1)[None, :], np.asarray(edges.is_c5)[None, :], np.asarray(edges.is_c15)[None, :]
    s_tot = np.zeros((n_is, len(ii)), dtype=np.float64)
    for m_i in range(N):
        mm = edges.mu0 + prior.sigma_b * (za[:, m_i, ii] + zb[:, m_i, jj]) + prior.gamma2 * np.sum(zU[:, m_i, ii, :] * zV[:, m_i, jj, :], axis=-1)
        uhi = (np.asarray(edges.tau_hi)[None, :] - mm) * inv_s0
        ulo = (np.asarray(edges.tau_lo)[None, :] - mm) * inv_s0
        flip = ((ulo > 0.0) & (~c1)) | c5
        e1 = scipy_erfc(np.where(flip, ulo, -uhi) / math.sqrt(2.0))
        e2 = np.where(c15, 0.0, scipy_erfc(np.where(flip, uhi, -ulo) / math.sqrt(2.0)))
        s_tot += np.maximum(0.5 * (e1 - e2), 0.0)

    logw = lam_over_n * np.sum(np.log(np.maximum(s_tot, 1e-300)), axis=1)
    logw -= np.max(logw)
    w = np.exp(logw)
    w /= np.sum(w)

    # Particle-averaged permutation-invariant moments (plus cross-particle covariance!)
    feats = np.stack([
        np.mean(za[:, :, 0], axis=1),
        np.mean(zb[:, :, 1], axis=1),
        np.mean(za[:, :, 0] ** 2, axis=1),
        np.mean(zb[:, :, 0] ** 2, axis=1),
        np.mean(zU[:, :, 0, 0] ** 2, axis=1),
        za[:, 0, 0] * za[:, 1, 0],  # cross-particle interaction!
    ], axis=1)
    true_m = w @ feats
    is_se = np.sqrt(np.sum((w[:, None] ** 2) * ((feats - true_m[None, :]) ** 2), axis=0))

    K = 96
    eps_u = jnp.asarray([0.75, 0.70], dtype=jnp.float64)
    eps_v = jnp.asarray([0.70, 0.75], dtype=jnp.float64)

    @jax.jit
    def run_chains(key: jax.Array):
        k_i, k_s = jr.split(key)
        bk0 = sample_std_normal_params(k_i, I, J, D, prefix=(K, N))
        phi0 = jax.vmap(jax.vmap(lambda z1: _feature_from_scores(_latent_scores_zeta(z1, edges, prior), edges, prior.sigma0, "ordinal")))(bk0)

        def step_body(carry, idx):
            bkk, phik = carry
            ks = jr.split(jr.fold_in(k_s, idx), K)
            do_g = ((idx + 1) % 4) == 0

            def one(bk1, ph1, k1):
                if kernel_kind == "bipartite_pig":
                    s_tot1 = jnp.sum(ph1, axis=0)
                    ksp = jr.split(k1, N)

                    def pb(pc, pi):
                        bc, phc, stc = pc
                        zk = jax.tree_util.tree_map(lambda x: x[pi], bc)
                        pk = phc[pi]
                        s_oth = jnp.maximum(stc - pk, 0.0)
                        kh, kg = jr.split(ksp[pi], 2)
                        zn, pn, _, _ = ps_bipartite_inf_ghmc_step(
                            zk, pk, s_oth, lam_over_n, omega, eps_u, eps_v, edges, prior, kh,
                            likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
                        )
                        zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                        return (
                            jax.tree_util.tree_map(lambda a, v: a.at[pi].set(v), bc, zn),
                            phc.at[pi].set(pn),
                            s_oth + pn,
                        ), None

                    (bn, phn, _), _ = jax.lax.scan(pb, (bk1, ph1, s_tot1), jnp.arange(N, dtype=jnp.int32))
                    return bn, phn
                else:
                    kh, kg = jr.split(k1, 2)
                    bn, _, _ = ps_joint_inf_ghmc_step(
                        bk1, lam_over_n, omega, jnp.float64(0.55), edges, prior, kh,
                        likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
                    )
                    ksg = jr.split(kg, N)
                    bn = jax.lax.cond(
                        do_g,
                        lambda a: jax.vmap(lambda z1, k_: _apply_gauge_whitened(z1, prior, k_))(a[0], a[1]),
                        lambda a: a[0],
                        (bn, ksg),
                    )
                    return bn, ph1

            bn, phn = jax.vmap(one)(bkk, phik, ks)
            moms = jnp.stack([
                jnp.mean(bn.a[:, :, 0], axis=1),
                jnp.mean(bn.b[:, :, 1], axis=1),
                jnp.mean(bn.a[:, :, 0] ** 2, axis=1),
                jnp.mean(bn.b[:, :, 0] ** 2, axis=1),
                jnp.mean(bn.U[:, :, 0, 0] ** 2, axis=1),
                bn.a[:, 0, 0] * bn.a[:, 1, 0],
            ], axis=1)
            return (bn, phn), moms

        _, all_moms = jax.lax.scan(step_body, (bk0, phi0), jnp.arange(5_000, dtype=jnp.int32))
        return jnp.mean(all_moms[500:], axis=0)

    pc = np.asarray(run_chains(jr.key(999)), dtype=np.float64)
    est = pc.mean(axis=0)
    tot_se = np.sqrt((pc.std(axis=0, ddof=1) ** 2) / K + is_se ** 2)
    diff = est - true_m
    max_abs = float(np.max(np.abs(diff)))
    max_z = float(np.max(np.abs(diff) / tot_se))
    assert max_abs < 0.015 and max_z < 3.5, (
        f"PS-MCMC ({kernel_kind}, f32={fast_f32_grad}) failed detailed balance: "
        f"est={est}, true={true_m}, max_abs={max_abs:.5f}, max_z={max_z:.2f}"
    )


def test_bias_ref_nrpt_and_ps_baselines_smoke() -> None:
    """Smoke-test Bias-Reference NRPT (with phi caching) + PS-MCMC-Bipartite-PiG + PS-MCMC-Joint + Tempered-Bayes."""
    ds = _make_synthetic_dataset()
    p0 = fit_phase0_map_and_link(ds, rank=2, sigma_b=0.5, sigma_lat=0.6, likelihood="ordinal", calibrate_link=True, maxiter=60)
    prior = p0["prior"]
    tr, _, _ = build_edges_for_prior(ds, prior)
    d_blend = build_movielens_blended_precond(p0["theta_map"], tr, prior, likelihood="ordinal", n_prior_mc=8, seed=0)
    bref = build_bias_reference(p0["theta_map"], d_blend, prior, lam_over_n=0.5)

    pt_cfg = MovieLensPTEFPConfig(
        likelihood="ordinal", lam_over_n=0.5, n_rungs=6, n_cold=1, n_iters=40, n_inner=1, l_lf=2,
        n_ladder_rounds=3, gain_c=1.0, gain_beta=0.75, gain_b=20.0, rung_block=4,
        fast_f32_grad=True, pred_stride=5, chunk_size=10, log_every=20,
    )
    pt_res = run_movielens_pt_efp(ds, prior, d_blend, pt_cfg, bias_ref=bref, cache_phi=True)
    assert math.isfinite(pt_res["test_nll"])

    pr = probe_movielens_nrpt_barrier(
        ds, prior, d_blend, pt_res["z_bar"], lam_over_n=0.5, likelihood="ordinal",
        n_rungs=6, n_ladders=2, n_adapt_rounds=3, sweeps_per_round=10, n_eval_sweeps=15,
        rung_block=4, fast_f32_grad=True, bias_ref=bref, cache_phi=True,
    )
    assert math.isfinite(pr["lambda_thermo"])

    cert_cfg = BipartiteNRPTCertConfig(
        likelihood="ordinal", lam_over_n=0.5, n_rungs=6, n_ladders=2, n_inner=1, l_lf=2,
        n_adapt_rounds=3, sweeps_per_adapt_round=8, n_equil_sweeps=10, n_keep=24,
        rung_block=4, fast_f32_grad=True, chunk_size=12,
    )
    cert_res = certify_movielens_bipartite_nrpt(ds, prior, d_blend, pt_res["z_bar"], cert_cfg, bias_ref=bref, cache_phi=True)
    assert math.isfinite(cert_res["test_nll"]) and math.isfinite(cert_res["rhat_logq"])

    pig_res = run_ps_mcmc_bipartite_pig(
        ds, prior, d_blend,
        PSMCMCBipartiteConfig(n_particles=4, lam_over_n=0.5, n_iters=30, chunk_size=10, log_every=30, fast_f32_grad=True),
    )
    assert math.isfinite(pig_res["test_nll"])

    jnt_res = run_ps_mcmc_joint(
        ds, prior, d_blend,
        PSMCMCJointConfig(n_particles=4, lam_over_n=0.5, n_iters=30, chunk_size=10, log_every=30, fast_f32_grad=True),
    )
    assert math.isfinite(jnt_res["test_nll"])

    tb_res = run_tempered_bayes_ordinal(ds, prior, d_blend, eta_grid=(0.25, 0.50), n_chains=2, n_burnin=15, n_keep=15, thin=1)
    assert math.isfinite(tb_res["test_nll"])
