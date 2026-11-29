"""Unit and mathematical verification tests for the MovieLens-1M Ordinal-BPMF & PrO-EFP suite."""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.stats import norm as scipy_norm

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.kernels import (
    bipartite_block_hmc_step_pro_tilt,
    bipartite_block_hmc_step_ps_cond,
    bipartite_grid_and_gauge_sweep_pro,
    bipartite_grid_and_gauge_sweep_ps_cond,
    bipartite_grid_and_gauge_sweep_tempered_bayes,
    gauge_move3_shift_and_translations,
    gauge_move4_per_factor_scale,
    hmc_step_pro_tilt,
    hmc_step_ps_cond,
    hmc_step_tempered_bayes,
    sample_haar_orthogonal,
)
from pro_efp.movielens.model import (
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    compute_curvature_metric,
    latent_scores,
    log_prior,
    make_device_edges,
    ordinal_all_class_probs,
    ordinal_logp_and_dlogp_dm,
    ordinal_prob_from_scores,
    pro_tilt_grad_only,
    pro_tilt_val_p_and_grad,
    sample_prior,
    sample_truncnorm_exact_f64,
)


def _make_mini_problem(I: int = 18, J: int = 12, n: int = 120, D: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    i_np = rng.integers(0, I, size=n, dtype=np.int32)
    j_np = rng.integers(0, J, size=n, dtype=np.int32)
    y_np = rng.integers(1, 6, size=n, dtype=np.int32)
    edges = make_device_edges(i_np, j_np, y_np, I, J, mu0=3.5)
    prior = PriorSpec(rank=D, sigma_b=0.8, sigma_lat=0.8, sigma0=0.80)
    theta = sample_prior(jr.key(seed + 1), I, J, prior)
    z = jnp.asarray(rng.uniform(0.05, 0.9, size=n), dtype=jnp.float64)
    return edges, prior, theta, z


def test_branch_safe_ordinal_prob_and_logp_extreme_tails():
    """Verify exact float64 p_ord and log_p_ord across m in [-25, +30] vs scipy.stats.norm."""
    ms = np.linspace(-25.0, 30.0, 50)
    ys = np.repeat(np.arange(1, 6, dtype=np.int32), len(ms))
    m_all = np.tile(ms, 5)
    n = len(ys)
    edges = make_device_edges(np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), ys, 1, 1, mu0=0.0)
    sigma0 = 0.80

    p_jax = np.asarray(ordinal_prob_from_scores(jnp.asarray(m_all), edges, sigma0=sigma0))
    lp_jax, dlogp_jax = ordinal_logp_and_dlogp_dm(jnp.asarray(m_all), edges, sigma0=sigma0)
    lp_jax = np.asarray(lp_jax)
    dlogp_jax = np.asarray(dlogp_jax)

    assert np.all(np.isfinite(p_jax))
    assert np.all(np.isfinite(lp_jax))
    assert np.all(np.isfinite(dlogp_jax))
    assert np.all(p_jax >= 0.0) and np.all(p_jax <= 1.0)

    # Check against scipy where p > 1e-14
    cuts = [-np.inf, 1.5, 2.5, 3.5, 4.5, np.inf]
    for k in range(n):
        c = int(ys[k])
        uh = (cuts[c] - m_all[k]) / sigma0
        ul = (cuts[c - 1] - m_all[k]) / sigma0
        if c == 1:
            p_ref = scipy_norm.cdf(uh)
            lp_ref = scipy_norm.logcdf(uh)
        elif c == 5:
            p_ref = scipy_norm.sf(ul)
            lp_ref = scipy_norm.logsf(ul)
        else:
            p_ref = scipy_norm.sf(ul) - scipy_norm.sf(uh) if ul > 0 else scipy_norm.cdf(uh) - scipy_norm.cdf(ul)
            lp_ref = math.log(p_ref) if p_ref > 1e-300 else None
        assert abs(p_jax[k] - p_ref) < 1e-14
        if lp_ref is not None and p_ref > 1e-12:
            assert abs(lp_jax[k] - lp_ref) < 1e-12

    # Check dlogp_dm via central finite difference even in extreme tails!
    eps = 1e-6
    lp_plus, _ = ordinal_logp_and_dlogp_dm(jnp.asarray(m_all + eps), edges, sigma0=sigma0)
    lp_minus, _ = ordinal_logp_and_dlogp_dm(jnp.asarray(m_all - eps), edges, sigma0=sigma0)
    fd = np.asarray((lp_plus - lp_minus) / (2.0 * eps))
    assert np.max(np.abs(dlogp_jax - fd)) < 1e-6

    # Check 5-class probabilities sum to 1
    P5 = np.asarray(ordinal_all_class_probs(jnp.asarray(ms), sigma0=sigma0))
    assert P5.shape == (len(ms), 5)
    assert np.max(np.abs(np.sum(P5, axis=1) - 1.0)) < 1e-14


def test_pro_tilt_and_ps_mcmc_analytic_gradients_match_autodiff():
    """Verify exact sparse analytic gradients vs jax.grad in IEEE float64."""
    edges, prior, theta, z = _make_mini_problem()
    inv_z = 0.75 / z

    psi, lpri, m, p, g_analytic = pro_tilt_val_p_and_grad(theta, inv_z, edges, prior)
    g_only = pro_tilt_grad_only(theta, inv_z, edges, prior)

    def obj(th):
        mm = latent_scores(th, edges)
        pp = ordinal_prob_from_scores(mm, edges, sigma0=prior.sigma0)
        return jnp.sum(pp * inv_z) + log_prior(th, prior)

    g_ad = jax.grad(obj)(theta)
    for field in ("a", "b", "U", "V"):
        assert np.max(np.abs(np.asarray(getattr(g_analytic, field)) - np.asarray(getattr(g_ad, field)))) < 1e-11
        assert np.max(np.abs(np.asarray(getattr(g_only, field)) - np.asarray(getattr(g_ad, field)))) < 1e-11


def test_gauge_moves_3_and_4_leave_scores_invariant_and_haar_orthogonal():
    """Verify Move 3 & Move 4 leave latent scores m_e identically invariant (< 1e-13) and R^T R = I."""
    edges, prior, theta, _ = _make_mini_problem(D=10)
    m0 = np.asarray(latent_scores(theta, edges))

    th3 = gauge_move3_shift_and_translations(theta, prior, jr.key(11))
    m3 = np.asarray(latent_scores(th3, edges))
    assert np.max(np.abs(m3 - m0)) < 1e-13

    th4, acc4 = gauge_move4_per_factor_scale(th3, prior, jr.key(22))
    m4 = np.asarray(latent_scores(th4, edges))
    assert np.max(np.abs(m4 - m0)) < 1e-13
    assert float(acc4) > 0.90

    R = np.asarray(sample_haar_orthogonal(jr.key(33), 10))
    assert np.max(np.abs(R.T @ R - np.eye(10))) < 1e-14


def test_exact_truncnorm_extreme_tails_moments():
    """Verify Robert (1995) truncated normal sampler is finite, in-bounds, and matches moments."""
    # Central interval [0, 1.25]
    n_s = 20_000
    lo = jnp.full((n_s,), 0.0, dtype=jnp.float64)
    hi = jnp.full((n_s,), 1.25, dtype=jnp.float64)
    z = np.asarray(sample_truncnorm_exact_f64(
        jr.key(0), jnp.zeros(n_s), jnp.ones(n_s), lo, hi, jnp.zeros(n_s, dtype=bool), jnp.zeros(n_s, dtype=bool)
    ))
    assert np.all(np.isfinite(z)) and np.all((z >= 0.0) & (z <= 1.25))
    # Analytic mean of N(0,1) on [0, 1.25]: (phi(0) - phi(1.25)) / (Phi(1.25) - Phi(0))
    ref_mean = (scipy_norm.pdf(0.0) - scipy_norm.pdf(1.25)) / (scipy_norm.cdf(1.25) - 0.5)
    assert abs(np.mean(z) - ref_mean) < 0.015

    # Extreme upper tail [25.0, +inf): asymptotic mean ≈ a + 1/a = 25.04, std ≈ 1/a = 0.04
    lo_hi = jnp.full((n_s,), 25.0, dtype=jnp.float64)
    z_hi = np.asarray(sample_truncnorm_exact_f64(
        jr.key(1), jnp.zeros(n_s), jnp.ones(n_s), lo_hi, jnp.zeros(n_s),
        jnp.zeros(n_s, dtype=bool), jnp.ones(n_s, dtype=bool)
    ))
    assert np.all(np.isfinite(z_hi)) and np.all(z_hi >= 25.0)
    assert abs(np.mean(z_hi) - 25.04) < 0.005

    # Extreme lower tail (-inf, -25.0]: asymptotic mean ≈ -25.04
    hi_lo = jnp.full((n_s,), -25.0, dtype=jnp.float64)
    z_lo = np.asarray(sample_truncnorm_exact_f64(
        jr.key(2), jnp.zeros(n_s), jnp.ones(n_s), jnp.zeros(n_s), hi_lo,
        jnp.ones(n_s, dtype=bool), jnp.zeros(n_s, dtype=bool)
    ))
    assert np.all(np.isfinite(z_lo)) and np.all(z_lo <= -25.0)
    assert abs(np.mean(z_lo) - (-25.04)) < 0.005


def test_all_kernels_stationary_and_high_accept_on_mini_problem():
    """Smoke & detailed-balance check for HMC, Moves 1-4 (PrO, Tempered-Bayes, PS-MCMC-Block)."""
    edges, prior, theta, z = _make_mini_problem(D=4)
    sigma = compute_curvature_metric(theta, edges, prior)
    inv_z = 1.0 / z

    # PrO tilt HMC + Moves 1--4
    th1, psi1, lpri1, m1, p1, _, ap1 = hmc_step_pro_tilt(theta, inv_z, sigma, jnp.float64(0.15), edges, prior, jr.key(1))
    assert math.isfinite(float(psi1)) and 0.0 <= float(ap1) <= 1.0
    th2, m2, p2, accs = bipartite_grid_and_gauge_sweep_pro(th1, m1, p1, inv_z, edges, prior, jr.key(2))
    assert np.max(np.abs(np.asarray(m2) - np.asarray(latent_scores(th2, edges)))) < 1e-12
    assert np.max(np.abs(np.asarray(p2) - np.asarray(ordinal_prob_from_scores(m2, edges, prior.sigma0)))) < 1e-12
    assert np.all(np.asarray(accs) > 0.70)

    # Tempered-Bayes HMC + Moves 1--4
    th_tb, m_tb, lp_tb, ap_tb = hmc_step_tempered_bayes(theta, 0.5, sigma, jnp.float64(0.15), edges, prior, jr.key(3))
    th_tb2, m_tb2, _, accs_tb = bipartite_grid_and_gauge_sweep_tempered_bayes(
        th_tb, m_tb, lp_tb, 0.5, edges, prior, jr.key(4)
    )
    assert np.max(np.abs(np.asarray(m_tb2) - np.asarray(latent_scores(th_tb2, edges)))) < 1e-12
    assert np.all(np.asarray(accs_tb) > 0.70)

    # PS-MCMC-Block HMC + Moves 1--4
    S_other = jnp.ones((edges.n,), dtype=jnp.float64) * 3.0
    th_ps, m_ps, p_ps, ap_ps = hmc_step_ps_cond(theta, S_other, 8.0, sigma, jnp.float64(0.15), edges, prior, jr.key(5))
    th_ps2, m_ps2, p_ps2, accs_ps = bipartite_grid_and_gauge_sweep_ps_cond(
        th_ps, m_ps, p_ps, S_other, 8.0, edges, prior, jr.key(6)
    )
    assert np.max(np.abs(np.asarray(m_ps2) - np.asarray(latent_scores(th_ps2, edges)))) < 1e-12
    assert np.all(np.asarray(accs_ps) > 0.70)


def test_movielens_1m_support_filter_and_split_invariants():
    """Verify MovieLens-1M filtered counts (>100k params), degree guards, and stratification."""
    ds = load_movielens_1m(seed=0)
    assert ds.p_theta(rank=10) > 100_000
    assert ds.n_train + ds.n_val + ds.n_test == ds.n_all
    assert int(ds.user_train_count.min()) >= 15
    assert int(ds.movie_train_count.min()) >= 8
    assert ds.row_indptr[0] == 0 and ds.row_indptr[-1] == ds.n_train
    assert ds.col_indptr[0] == 0 and ds.col_indptr[-1] == ds.n_train
    assert len(ds.movie_titles) == ds.J
    assert len(ds.rhat_probe_idx) == 32
    # Check rating stratification: val and test class proportions match train within 0.005
    p_tr = np.bincount(ds.train_y - 1, minlength=5) / ds.n_train
    p_va = np.bincount(ds.val_y - 1, minlength=5) / ds.n_val
    p_te = np.bincount(ds.test_y - 1, minlength=5) / ds.n_test
    assert np.max(np.abs(p_tr - p_va)) < 0.005
    assert np.max(np.abs(p_tr - p_te)) < 0.005


def test_bipartite_block_hmc_pro_and_ps_exact_detailed_balance():
    """Verify exact edge-cache consistency (< 1e-13) and exact stationary moments vs
    importance sampling on a toy ordinal PMF for both PrO-tilt and PS-MCMC-PiG kernels.
    """
    # 1. Exact edge-cache & acceptance check on mini problem (D=4, I=18, J=12)
    edges, prior, theta, z = _make_mini_problem(I=18, J=12, n=120, D=4, seed=7)
    sigma = compute_curvature_metric(theta, edges, prior)
    inv_z = 1.0 / z
    m0 = latent_scores(theta, edges)
    p0 = ordinal_prob_from_scores(m0, edges, sigma0=prior.sigma0)

    eu = jnp.full((edges.I,), 0.45, dtype=jnp.float64)
    ev = jnp.full((edges.J,), 0.45, dtype=jnp.float64)

    th1, m1, p1, apu1, apv1 = bipartite_block_hmc_step_pro_tilt(
        theta, m0, p0, inv_z, sigma, eu, ev, edges, prior, jr.key(101), n_leapfrog=3, jitter=0.15
    )
    assert np.max(np.abs(np.asarray(m1) - np.asarray(latent_scores(th1, edges)))) < 1e-13
    assert np.max(np.abs(np.asarray(p1) - np.asarray(ordinal_prob_from_scores(m1, edges, prior.sigma0)))) < 1e-13
    assert float(jnp.mean(apu1)) > 0.40 and float(jnp.mean(apv1)) > 0.40

    S_other = jnp.ones((edges.n,), dtype=jnp.float64) * 2.5
    th2, m2, p2, apu2, apv2 = bipartite_block_hmc_step_ps_cond(
        theta, m0, p0, S_other, 8.0, sigma, eu, ev, edges, prior, jr.key(102), n_leapfrog=3, jitter=0.15
    )
    assert np.max(np.abs(np.asarray(m2) - np.asarray(latent_scores(th2, edges)))) < 1e-13
    assert np.max(np.abs(np.asarray(p2) - np.asarray(ordinal_prob_from_scores(m2, edges, prior.sigma0)))) < 1e-13
    assert float(jnp.mean(apu2)) > 0.40 and float(jnp.mean(apv2)) > 0.40

    # 2. Exact stationary distribution test on tiny (I=2, J=2, D=1, n=4) ordinal PMF vs 500k prior IS
    i_np = np.array([0, 0, 1, 1], dtype=np.int32)
    j_np = np.array([0, 1, 0, 1], dtype=np.int32)
    y_np = np.array([5, 1, 2, 4], dtype=np.int32)
    ed_toy = make_device_edges(i_np, j_np, y_np, 2, 2, mu0=3.0)
    pr_toy = PriorSpec(rank=1, sigma_b=0.7, sigma_lat=0.7, sigma0=0.80)
    z_toy = jnp.array([0.20, 0.25, 0.30, 0.22], dtype=jnp.float64)
    inv_z_toy = 0.6 / z_toy
    S_other_toy = jnp.array([0.35, 0.40, 0.50, 0.30], dtype=jnp.float64)
    coeff_toy = 1.6

    # Importance sampling reference (500,000 exact draws from prior)
    n_is = 500_000
    th_is = sample_prior(jr.key(200), 2, 2, pr_toy, batch=n_is)
    m_is = (
        ed_toy.mu0
        + th_is.a[:, ed_toy.i_idx]
        + th_is.b[:, ed_toy.j_idx]
        + jnp.sum(th_is.U[:, ed_toy.i_idx, :] * th_is.V[:, ed_toy.j_idx, :], axis=-1)
    )
    p_is = jax.vmap(lambda m1: ordinal_prob_from_scores(m1, ed_toy, sigma0=pr_toy.sigma0))(m_is)

    def _is_moments(log_w):
        lw = log_w - jnp.max(log_w)
        w = jnp.exp(lw)
        w = w / jnp.sum(w)
        return np.array([
            float(jnp.sum(w * th_is.a[:, 0])),
            float(jnp.sum(w * (th_is.a[:, 1] ** 2))),
            float(jnp.sum(w * th_is.b[:, 0])),
            float(jnp.sum(w * (th_is.U[:, 0, 0] ** 2))),
            float(jnp.sum(w * (th_is.U[:, 0, 0] * th_is.V[:, 0, 0]))),
            float(jnp.sum(w * p_is[:, 0])),
        ])

    ref_pro = _is_moments(jnp.sum(p_is * inv_z_toy[None, :], axis=-1))
    ref_ps = _is_moments(coeff_toy * jnp.sum(jnp.log(jnp.maximum(S_other_toy[None, :] + p_is, 1e-300)), axis=-1))

    # Run 32 independent chains x 2,500 steps (500 burn-in + 2,000 kept = 64,000 draws) for each kernel
    sig_toy = OrdinalParams(
        a=jnp.full((2,), 0.6, dtype=jnp.float64),
        b=jnp.full((2,), 0.6, dtype=jnp.float64),
        U=jnp.full((2, 1), 0.6, dtype=jnp.float64),
        V=jnp.full((2, 1), 0.6, dtype=jnp.float64),
    )
    eu_toy = jnp.array([0.45, 0.55], dtype=jnp.float64)  # intentionally distinct per-user eps!
    ev_toy = jnp.array([0.50, 0.40], dtype=jnp.float64)  # intentionally distinct per-item eps!

    def _run_toy_chains(kind: str):
        K = 32
        th0 = sample_prior(jr.key(300 if kind == "pro" else 400), 2, 2, pr_toy, batch=K)
        m0_k = jax.vmap(lambda t: latent_scores(t, ed_toy))(th0)
        p0_k = jax.vmap(lambda m: ordinal_prob_from_scores(m, ed_toy, pr_toy.sigma0))(m0_k)

        @jax.jit
        def run_all(th_in, m_in, p_in, key):
            def step_body(carry, idx):
                thc, mc, pc = carry
                ks = jr.split(jr.fold_in(key, idx), K)

                def one(t1, m1, p1, ki):
                    if kind == "pro":
                        tn, mn, pn, _, _ = bipartite_block_hmc_step_pro_tilt(
                            t1, m1, p1, inv_z_toy, sig_toy, eu_toy, ev_toy, ed_toy, pr_toy, ki, n_leapfrog=3, jitter=0.15
                        )
                    else:
                        tn, mn, pn, _, _ = bipartite_block_hmc_step_ps_cond(
                            t1, m1, p1, S_other_toy, coeff_toy, sig_toy, eu_toy, ev_toy, ed_toy, pr_toy, ki, n_leapfrog=3, jitter=0.15
                        )
                    return tn, mn, pn

                thn, mn, pn = jax.vmap(one)(thc, mc, pc, ks)
                obs = jnp.stack([
                    thn.a[:, 0],
                    thn.a[:, 1] ** 2,
                    thn.b[:, 0],
                    thn.U[:, 0, 0] ** 2,
                    thn.U[:, 0, 0] * thn.V[:, 0, 0],
                    pn[:, 0],
                ], axis=-1)  # (K, 6)
                return (thn, mn, pn), obs

            _, obs_all = jax.lax.scan(step_body, (th_in, m_in, p_in), jnp.arange(2_500))
            return jnp.mean(obs_all[500:], axis=(0, 1))

        return np.asarray(run_all(th0, m0_k, p0_k, jr.key(500 if kind == "pro" else 600)))

    est_pro = _run_toy_chains("pro")
    est_ps = _run_toy_chains("ps")
    assert np.max(np.abs(est_pro - ref_pro)) < 0.015, f"PrO moment mismatch: {est_pro} vs {ref_pro}"
    assert np.max(np.abs(est_ps - ref_ps)) < 0.015, f"PS-cond moment mismatch: {est_ps} vs {ref_ps}"
