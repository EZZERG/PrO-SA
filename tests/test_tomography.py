"""Unit tests for Experiment 2 (Continuum X-Ray Tomography) operators,
exact analytical gradients, exact-prior-split reversibility & detailed balance,
PS-MCMC conditional consistency, and GP-Sinogram / PrO-GP exactness.
"""

from __future__ import annotations

import math

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pro_efp.tomography.certify import bregman_d_l, compute_gap_summary
from pro_efp.tomography.eval import build_gaussian_match_params, evaluate_mixture_predictions
from pro_efp.tomography.kernels import (
    _ps_joint_potential_and_grad,
    apply_inv_sqrt_mass,
    inf_ghmc_step_batched,
    prior_exact_rotation,
    subspace_ensemble_hop_step,
)
from pro_efp.tomography.model import (
    TRAIN_ANGLE_IDXS,
    SubspacePrecond,
    build_dataset,
    build_model,
    build_ray_matrix_csr,
    build_subspace_precond,
    dct2_ortho,
    idct2_ortho,
)
from pro_efp.tomography.pro_gp import fit_gp_sinogram, run_pro_gp_replica_gibbs, sinogram_kernel_np


def test_dct2_and_prior_adjoint_identity():
    rng = np.random.default_rng(0)
    ds = build_dataset(scenario="2A", s_train=4, sigma=0.020, m_true=64, q_quad=256)
    model = build_model(ds, M=32, q_quad=256)
    zeta = jnp.asarray(rng.normal(size=(32, 32)), dtype=jnp.float64)
    G = jnp.asarray(rng.normal(size=(32, 32)), dtype=jnp.float64)

    # Check exact DCT-II / IDCT-II inverse
    rt = idct2_ortho(dct2_ortho(zeta))
    assert float(jnp.max(jnp.abs(rt - zeta))) < 1e-13

    # Check exact adjoint: <G, L_M zeta> == <L_M^T G, zeta>
    lhs = float(jnp.sum(G * model.zeta_to_theta(zeta)))
    rhs = float(jnp.sum(model.theta_grad_to_zeta_grad(G) * zeta))
    assert abs(lhs - rhs) < 1e-11 * max(1.0, abs(lhs))


def test_ray_matrix_chord_lengths_mesh_invariant():
    W32, _ = build_ray_matrix_csr(32, TRAIN_ANGLE_IDXS, q_quad=512)
    W64, _ = build_ray_matrix_csr(64, TRAIN_ANGLE_IDXS, q_quad=512)
    W128, _ = build_ray_matrix_csr(128, TRAIN_ANGLE_IDXS, q_quad=512)
    c32 = np.asarray(W32.sum(axis=1)).ravel()
    c64 = np.asarray(W64.sum(axis=1)).ravel()
    c128 = np.asarray(W128.sum(axis=1)).ravel()
    # Exact identical chord lengths across all mesh resolutions!
    assert np.max(np.abs(c32 - c64)) < 1e-13
    assert np.max(np.abs(c64 - c128)) < 1e-13


def test_analytical_gradients_match_jax_autodiff():
    rng = np.random.default_rng(1)
    ds = build_dataset(scenario="2A", s_train=4, sigma=0.025, m_true=64, q_quad=256)
    model = build_model(ds, M=16, q_quad=256)

    zeta = jnp.asarray(rng.normal(size=(16, 16)) * 0.5, dtype=jnp.float64)
    z_dual = jnp.asarray(rng.uniform(0.05, 0.9, size=(ds.s_train, ds.j_train)), dtype=jnp.float64)

    # 1. Bayes potential gradient
    def _bayes_val(z):
        theta = model.zeta_to_theta(z)
        F = model.forward_from_theta(theta, split="train")
        return -0.5 * 0.7 / (model.sigma**2) * jnp.sum((model.y_train - F[None, :]) ** 2)

    psi_b, g_b = model.bayes_potential_and_grad(zeta, lam_scale=0.7)
    g_auto_b = jax.grad(_bayes_val)(zeta)
    assert float(jnp.max(jnp.abs(g_b - g_auto_b))) < 1e-10 * float(jnp.max(jnp.abs(g_auto_b)))

    # 2. EFP tilt gradient
    def _efp_val(z):
        F = model.forward_from_zeta(z, split="train")
        phi = model.normalized_phi_from_F(F)
        return (123.4 / float(model.n_train)) * jnp.sum(phi / jnp.maximum(z_dual, 1e-4))

    psi_e, g_e, _ = model.efp_tilt_and_grad(zeta, z_dual, lam=123.4, z_floor=1e-4)
    g_auto_e = jax.grad(_efp_val)(zeta)
    assert float(jnp.max(jnp.abs(g_e - g_auto_e))) < 1e-10 * float(jnp.max(jnp.abs(g_auto_e)))

    # 3. PS-MCMC joint potential & gradient (N=1 == Bayes, and N=4 == autodiff)
    psi_ps1, g_ps1, _ = _ps_joint_potential_and_grad(model, zeta[None, :, :], lam=float(model.n_train))
    psi_b1, g_b1 = model.bayes_potential_and_grad(zeta, lam_scale=1.0)
    assert abs(float(psi_ps1) - float(psi_b1)) < 1e-10
    assert float(jnp.max(jnp.abs(g_ps1[0] - g_b1))) < 1e-10

    z_bank = jnp.asarray(rng.normal(size=(4, 16, 16)) * 0.5, dtype=jnp.float64)

    def _ps4_val(zb):
        F = model.forward_from_zeta(zb, split="train")
        lp = model.log_normalized_phi_from_F(F)
        return 4.0 * (500.0 / float(model.n_train)) * jnp.sum(
            jax.scipy.special.logsumexp(lp, axis=0) - math.log(4.0)
        )

    psi_ps4, g_ps4, _ = _ps_joint_potential_and_grad(model, z_bank, lam=500.0)
    g_auto_ps4 = jax.grad(_ps4_val)(z_bank)
    assert abs(float(psi_ps4) - float(_ps4_val(z_bank))) < 1e-10
    assert float(jnp.max(jnp.abs(g_ps4 - g_auto_ps4))) < 1e-10 * float(jnp.max(jnp.abs(g_auto_ps4)))


def test_subspace_precond_exact_reversibility_and_detailed_balance():
    rng = np.random.default_rng(7)
    M, K, r = 8, 4, 6
    A = rng.normal(size=(K * K, K * K))
    H = A.T @ A
    eigvals, Q = np.linalg.eigh(H)
    pc = SubspacePrecond(
        K=K,
        Q=jnp.asarray(Q[:, -r:], dtype=jnp.float64),
        eigvals=jnp.asarray(eigvals[-r:], dtype=jnp.float64),
        scale=1.5,
        zeta_map=jnp.zeros((M, M), dtype=jnp.float64),
    )

    zeta = jnp.asarray(rng.normal(size=(3, M, M)), dtype=jnp.float64)
    p = jnp.asarray(rng.normal(size=(3, M, M)), dtype=jnp.float64)
    delta = jnp.asarray(0.23, dtype=jnp.float64)

    # 1. Exact H_0 conservation and time reversibility of prior_exact_rotation
    h0_before = 0.5 * jnp.sum(zeta * zeta + p * p, axis=(-1, -2))
    z1, p1 = prior_exact_rotation(zeta, p, delta, pc)
    h0_after = 0.5 * jnp.sum(z1 * z1 + p1 * p1, axis=(-1, -2))
    assert float(jnp.max(jnp.abs(h0_before - h0_after))) < 1e-13

    z_back, p_back = prior_exact_rotation(z1, -p1, delta, pc)
    assert float(jnp.max(jnp.abs(z_back - zeta))) < 1e-13
    assert float(jnp.max(jnp.abs(-p_back - p))) < 1e-13

    # 2. Exact stationary distribution check on coupled quadratic+quartic toy target
    # Target: exp(-0.5 * a * z_{0,0}^2 - b * z_{0,0}^4 + c * z_{0,0} - 0.5 * ||z||^2)
    # Marginally z_{0,0} has density proportional to exp(-0.5*(1+a)*x^2 - b*x^4 + c*x),
    # all other entries independent N(0, 1)!
    a_q, b_q, c_q = 3.0, 0.4, 0.8

    def _toy_pot(zb):
        x = zb[:, 0, 0]
        psi = -0.5 * a_q * (x**2) - b_q * (x**4) + c_q * x
        gx = -a_q * x - 4.0 * b_q * (x**3) + c_q
        g = jnp.zeros_like(zb).at[:, 0, 0].set(gx)
        return psi, g

    # Exact 1D quadrature for E[x] and E[x^2]
    grid = np.linspace(-6.0, 6.0, 20001)
    logw = -0.5 * (1.0 + a_q) * (grid**2) - b_q * (grid**4) + c_q * grid
    w = np.exp(logw - np.max(logw))
    w /= np.sum(w)
    ex_true = float(np.sum(w * grid))
    ex2_true = float(np.sum(w * (grid**2)))

    B = 128
    key = jr.PRNGKey(42)
    z0 = jr.normal(key, shape=(B, M, M), dtype=jnp.float64)
    p0 = jr.normal(jr.PRNGKey(43), shape=(B, M, M), dtype=jnp.float64)

    @jax.jit
    def _run(zi, pi, ki):
        def _body(carry, _):
            zc, pm, k = carry
            k, ks = jr.split(k)
            zn, pn, _, _ = inf_ghmc_step_batched(
                zc, pm, _toy_pot, jnp.asarray(0.4), pc, ks, l_lf=3, gamma_mom=0.8
            )
            return (zn, pn, k), zn[:, 0, 0]

        _, xs = jax.lax.scan(_body, (zi, pi, ki), None, length=1200)
        return xs

    xs = np.asarray(_run(z0, p0, jr.PRNGKey(44)))[400:]  # discard burn-in
    assert abs(float(np.mean(xs)) - ex_true) < 0.015
    assert abs(float(np.mean(xs**2)) - ex2_true) < 0.015


def test_gp_sinogram_exact_replicate_likelihood_and_replica_gibbs_k1():
    # Small synthetic dataset to verify exact closed-form GP marginal likelihood vs full (SJ x SJ) GP
    ds = build_dataset(scenario="2B", s_train=3, sigma=0.03, m_true=64, q_quad=128)
    # Test on first 12 rays so full 36x36 covariance is trivial
    S, J = 3, 12
    y_sub = ds.y_train[:S, :J]
    X_sub = ds.x_train[:J]
    amp, la, lr, sgp = 0.12, 0.4, 0.15, 0.04
    m0 = float(np.mean(y_sub))

    # Full n x n Gaussian marginal log-likelihood
    X_rep = np.tile(X_sub, (S, 1))  # (S*J, 2)
    y_rep = y_sub.ravel()
    K_full = sinogram_kernel_np(X_rep, X_rep, amp, la, lr, symmetrize=True) + (sgp**2) * np.eye(S * J)
    L_full = np.linalg.cholesky(K_full)
    d_full = y_rep - m0
    ll_full = -0.5 * (
        float(np.sum(np.linalg.solve(L_full, d_full) ** 2))
        + 2.0 * float(np.sum(np.log(np.diag(L_full))))
        + (S * J) * math.log(2.0 * math.pi)
    )

    # Section 2.2 Step 3 compressed formula
    ybar = np.mean(y_sub, axis=0)
    ss = float(np.sum((y_sub - ybar[None, :]) ** 2))
    G = sinogram_kernel_np(X_sub, X_sub, amp, la, lr, symmetrize=True)
    C = G + (sgp**2 / float(S)) * np.eye(J)
    L_c = np.linalg.cholesky(C)
    ll_comp = (
        -0.5
        * (
            float(np.sum(np.linalg.solve(L_c, ybar - m0) ** 2))
            + 2.0 * float(np.sum(np.log(np.diag(L_c))))
            + J * math.log(2.0 * math.pi)
        )
        - 0.5 * J * (S - 1) * math.log(2.0 * math.pi * sgp**2)
        - 0.5 * J * math.log(float(S))
        - ss / (2.0 * sgp**2)
    )
    assert abs(ll_full - ll_comp) < 1e-10

    # Also verify Replica-Gibbs at K_p = 1 recovers closed-form GP-Sinogram test NLL!
    gp_fit = fit_gp_sinogram(ds)
    rg1 = run_pro_gp_replica_gibbs(ds, gp_fit, sigma=gp_fit.sigma_gp, K_p=1, n_burn=20, n_keep=150, m_draw=150, seed=0)
    ev_gp = evaluate_mixture_predictions(ds.y_test, gp_fit.mu_test[None, :], gp_fit.std_test[None, :], n_hpd_sim=200)
    ev_rg1 = evaluate_mixture_predictions(ds.y_test, rg1.mu_test_draws, rg1.std_test_draws, n_hpd_sim=200)
    assert abs(ev_gp.nll - ev_rg1.nll) < 0.01


def test_eval_gaussian_match_and_gap_helpers():
    rng = np.random.default_rng(0)
    mu = rng.normal(0.2, 0.05, size=(128, 16))
    sig = np.full((128,), 0.02)
    gm_mu, gm_sig = build_gaussian_match_params(mu, sig)
    assert gm_mu.shape == (1, 16)
    assert gm_sig.shape == (1, 16)
    assert np.allclose(gm_sig[0] ** 2, 0.02**2 + np.var(mu, axis=0))

    z = rng.uniform(0.1, 0.9, size=(4, 16))
    assert bregman_d_l(z, z) < 1e-15
    mu_chains = z[None, :, :] + rng.normal(0, 1e-3, size=(8, 4, 16))
    gs = compute_gap_summary(mu_chains, z)
    assert gs["gap_plug"] >= 0.0
    assert np.isfinite(gs["gap_split"]) and np.isfinite(gs["jk_se"])


def test_subspace_ensemble_hop_bimodal_exact_detailed_balance():
    """Verify Subspace Ensemble-IMH + DE-MC recovers exact asymmetric bimodal weights (0.7 / 0.3)."""
    M, K = 8, 4
    # Asymmetric separated 2-mode mixture on z_{0,0}: 0.7 * N(+3.0, 0.25^2) + 0.3 * N(-3.0, 0.25^2)
    # Local HMC with small step would stay trapped forever, while subspace hop equilibrates exact 0.70/0.30!
    sig_m = 0.25
    w_pos = 0.70
    w_neg = 0.30

    def _log_mix_pot(zb):
        x = zb[:, 0, 0]
        lp1 = math.log(w_pos) - 0.5 * ((x - 3.0) / sig_m) ** 2
        lp2 = math.log(w_neg) - 0.5 * ((x + 3.0) / sig_m) ** 2
        # Target density is exp(psi(z) - 0.5*||z||^2), so add +0.5*x^2 to cancel standard normal on z_{0,0}
        return jnp.logaddexp(lp1, lp2) + 0.5 * (x * x)

    def _pot_grad(zb):
        return _log_mix_pot(zb), jax.grad(lambda z: jnp.sum(_log_mix_pot(z)))(zb)

    pc = SubspacePrecond(
        K=K,
        Q=jnp.eye(K * K, dtype=jnp.float64)[:, :4],
        eigvals=jnp.array([15.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
        scale=1.0,
        zeta_map=jnp.zeros((M, M), dtype=jnp.float64),
    )

    # Deliberately initialize 90% in the MINORITY negative mode and only 10% in positive mode!
    N = 40
    z0 = np.random.default_rng(123).normal(size=(N, M, M))
    z0[:36, 0, 0] = -3.0 + 0.2 * np.random.default_rng(124).normal(size=36)
    z0[36:, 0, 0] = +3.0 + 0.2 * np.random.default_rng(125).normal(size=4)
    z0_j = jnp.asarray(z0, dtype=jnp.float64)
    p0_j = jr.normal(jr.PRNGKey(5), shape=(N, M, M), dtype=jnp.float64)

    @jax.jit
    def _run(zi, pi, ki):
        def _body(carry, _):
            zc, pm, k = carry
            k, k1, k2 = jr.split(k, 3)
            zn, pn, _, _ = inf_ghmc_step_batched(zc, pm, _pot_grad, jnp.asarray(0.4), pc, k1, l_lf=2)
            zn, a_imh, a_de = subspace_ensemble_hop_step(zn, _log_mix_pot, pc, k2, r_hop=4, imh_scale=1.0)
            return (zn, pn, k), (zn[:, 0, 0], a_imh, a_de)

        _, (xs, imhs, des) = jax.lax.scan(_body, (zi, pi, ki), None, length=800)
        return xs, jnp.mean(imhs[200:]), jnp.mean(des[200:])

    xs, imh_acc, de_acc = _run(z0_j, p0_j, jr.PRNGKey(6))
    xs_tail = np.asarray(xs[200:])
    frac_pos = float(np.mean(xs_tail > 0.0))
    mean_x = float(np.mean(xs_tail))
    true_mean = w_pos * 3.0 + w_neg * (-3.0)
    assert float(imh_acc) > 0.25
    assert float(de_acc) > 0.10
    assert abs(frac_pos - w_pos) < 0.025, f"Expected {w_pos}, got {frac_pos}"
    assert abs(mean_x - true_mean) < 0.15, f"Expected {true_mean}, got {mean_x}"


def test_stempo_fanbeam_mesh_invariance_and_linear_gradients():
    """Verify STEMPO fan-beam ray chord lengths are mesh-invariant and linear/linear_signed grads match autodiff."""
    from pro_efp.tomography.stempo import build_fanbeam_ray_matrix_csr

    dirs = (0, 5, 10, 20, 30)
    W32, _ = build_fanbeam_ray_matrix_csr(32, dirs, angle_sign=-1.0, q_quad=512)
    W64, _ = build_fanbeam_ray_matrix_csr(64, dirs, angle_sign=-1.0, q_quad=512)
    W128, _ = build_fanbeam_ray_matrix_csr(128, dirs, angle_sign=-1.0, q_quad=512)
    c32 = np.asarray(W32.sum(axis=1)).ravel()
    c64 = np.asarray(W64.sum(axis=1)).ravel()
    c128 = np.asarray(W128.sum(axis=1)).ravel()
    assert np.max(np.abs(c32 - c64)) < 1e-12
    assert np.max(np.abs(c64 - c128)) < 1e-12
    assert np.max(c64) > 80.0  # square side L_omega ~ 83.06 mm -> diagonal ~ 117 mm

    # Check exact analytical vs JAX autodiff gradients for linear and linear_signed forward modes
    ds = build_dataset(scenario="2A", s_train=4, sigma=0.05)
    for fmode in ("linear", "linear_signed"):
        base = build_model(ds, M=16)
        m = base.__class__(**{**base.__dict__, "forward_mode": fmode})
        key = jr.PRNGKey(11)
        z = jr.normal(key, shape=(16, 16), dtype=jnp.float64) * 0.3

        def _bayes_psi(zb):
            F = m.forward_from_zeta(zb, split="train")
            diff = m.y_train - F[None, :]
            return -0.5 * jnp.sum(diff * diff) / (m.sigma**2)

        psi_a, g_a = m.bayes_potential_and_grad(z)
        g_ad = jax.grad(_bayes_psi)(z)
        assert abs(float(psi_a) - float(_bayes_psi(z))) < 1e-10
        assert float(jnp.max(jnp.abs(g_a - g_ad))) < 1e-8

        z_tilde = jnp.full((m.s_train, m.j_train), 0.25, dtype=jnp.float64)
        lam = float(m.n_train)

        def _efp_psi(zb):
            F = m.forward_from_zeta(zb, split="train")
            phi = m.normalized_phi_from_F(F)
            return (lam / float(m.n_train)) * jnp.sum(phi / z_tilde)

        psi_e, g_e, _ = m.efp_tilt_and_grad(z, z_tilde, lam)
        g_e_ad = jax.grad(_efp_psi)(z)
        assert abs(float(psi_e) - float(_efp_psi(z))) < 1e-10
        assert float(jnp.max(jnp.abs(g_e - g_e_ad))) < 1e-8


def test_upgraded_precond_jitter_detailed_balance_and_inner_steps():
    """Verify blended/prior precond modes, step-jitter HMC detailed balance, and n_inner / adapt_ladder smoke."""
    from pro_efp.tomography.certify import certify_deo_nrpt
    from pro_efp.tomography.kernels import run_efp_ghmc, run_pt_efp_ghmc

    # 1. Exact stationary distribution check for jittered full-refresh HMC (gamma_mom=0.0, step_jitter=0.2)
    rng = np.random.default_rng(19)
    M, K, r = 8, 4, 4
    A = rng.normal(size=(K * K, K * K))
    eigvals, Q = np.linalg.eigh(A.T @ A)
    pc = SubspacePrecond(
        K=K,
        Q=jnp.asarray(Q[:, -r:], dtype=jnp.float64),
        eigvals=jnp.asarray(eigvals[-r:], dtype=jnp.float64),
        scale=1.0,
        zeta_map=jnp.zeros((M, M), dtype=jnp.float64),
    )
    a_q, b_q, c_q = 2.5, 0.3, -0.6

    def _toy_pot(zb):
        x = zb[:, 0, 0]
        psi = -0.5 * a_q * (x**2) - b_q * (x**4) + c_q * x
        g = jnp.zeros_like(zb).at[:, 0, 0].set(-a_q * x - 4.0 * b_q * (x**3) + c_q)
        return psi, g

    grid = np.linspace(-6.0, 6.0, 20001)
    logw = -0.5 * (1.0 + a_q) * (grid**2) - b_q * (grid**4) + c_q * grid
    w = np.exp(logw - np.max(logw))
    w /= np.sum(w)
    ex_true = float(np.sum(w * grid))
    ex2_true = float(np.sum(w * (grid**2)))

    B = 128
    z0 = jr.normal(jr.PRNGKey(101), shape=(B, M, M), dtype=jnp.float64)
    p0 = jr.normal(jr.PRNGKey(102), shape=(B, M, M), dtype=jnp.float64)

    @jax.jit
    def _run_jit(zi, pi, ki):
        def _body(carry, _):
            zc, pm, k = carry
            k, ks = jr.split(k)
            zn, pn, _, _ = inf_ghmc_step_batched(
                zc, pm, _toy_pot, jnp.asarray(0.45), pc, ks,
                l_lf=4, gamma_mom=0.0, step_jitter=0.20,
            )
            return (zn, pn, k), zn[:, 0, 0]

        _, xs = jax.lax.scan(_body, (zi, pi, ki), None, length=1000)
        return xs

    xs = np.asarray(_run_jit(z0, p0, jr.PRNGKey(103)))[300:]
    assert abs(float(np.mean(xs)) - ex_true) < 0.015
    assert abs(float(np.mean(xs**2)) - ex2_true) < 0.015

    # 2. Blended/prior preconditioner + n_inner / post_ramp_adapt / adapt_ladder smoke on M=16
    ds = build_dataset(scenario="2A", s_train=4, sigma=0.04, m_true=64, q_quad=128)
    m = build_model(ds, M=16, q_quad=128)
    pc_pri = build_subspace_precond(m, K_max=8, max_rank=32, precond_mode="prior")
    pc_bld = build_subspace_precond(m, K_max=8, max_rank=32, precond_mode="blended")
    assert pc_pri.Q.shape[1] > 0 and pc_bld.Q.shape[1] > 0
    assert float(jnp.min(pc_bld.eigvals)) > 0.0

    r_efp = run_efp_ghmc(
        m, pc_bld, N=2, T=80, lam=50.0, l_lf=2, gamma_mom=0.0,
        n_inner=2, step_jitter=0.15, post_ramp_adapt=True, seed=0,
    )
    assert np.all(np.isfinite(r_efp.z_bar)) and np.all(np.isfinite(r_efp.f_test_draws))

    r_pt = run_pt_efp_ghmc(
        m, pc_bld, n_cold=1, n_rungs=4, T=60, lam=50.0, l_lf=2, gamma_mom=0.0,
        n_inner=2, step_jitter=0.15, adapt_ladder=True, seed=1,
    )
    assert np.all(np.isfinite(r_pt.z_bar)) and np.all(np.isfinite(r_pt.f_test_draws))

    cert = certify_deo_nrpt(
        m, pc_bld, r_efp.z_bar, lam=50.0, n_ladders=2, n_rungs=4,
        n_adapt=20, n_keep=40, l_lf=2, gamma_mom=0.0, n_inner=2, step_jitter=0.15, seed=2,
    )
    assert np.isfinite(cert.gap_split) and np.isfinite(cert.gap_plug)



