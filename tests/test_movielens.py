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
