"""Unit and fixture tests for the MILE leukemia experiment and Newton dual solver."""

from __future__ import annotations

import math
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.core import energy_and_grad_U_N, log_q_tilde_and_grad
from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    bank_ghmc_step,
    bank_mala_step,
    bank_pcn_step,
    evaluate_pro_certificate,
    log_half_cauchy_to_normal,
    normal_to_log_half_cauchy,
    paired_stage1_contrasts,
    paired_stage2_stratified_bootstrap,
    run_mile_efp_kernel,
    run_mile_mclatchie2026,
    run_mile_newton,
    run_mile_ordinary_bayes,
    run_mile_prevalence,
    run_mile_verifications,
    run_mile_wgf,
    score_predictions_from_probabilities,
)
from pro_efp.newton import (
    discrete_support_moments,
    normalized_duality_gap,
    rms_fixed_point_residual,
    solve_newton_pro_log_score,
    unnormalized_duality_gap,
)


def test_required_pre_run_verifications():
    res = run_mile_verifications()
    assert res["all_passed"] is True
    assert res["fold_isolation"]["passed"] is True
    assert res["nll_fixture"]["passed"] is True
    assert res["mclatchie_m1_ordinary_bayes_limit"]["passed"] is True
    assert res["single_atom_certificate_fixture"]["passed"] is True


def test_half_cauchy_normal_transport_bijection():
    zs = jnp.linspace(-20.0, 20.0, 401, dtype=jnp.float64)
    xs = normal_to_log_half_cauchy(zs)
    zs_rec = log_half_cauchy_to_normal(xs)
    assert float(jnp.max(jnp.abs(zs - zs_rec))) < 1e-13

    rng = np.random.default_rng(123)
    X = rng.normal(size=(16, 12))
    y = rng.integers(0, 2, size=(16,))
    model = RegularizedHorseshoeLogisticModel(X, y, p0=3.0)
    w = jax.random.normal(jax.random.PRNGKey(7), shape=(8, model.d), dtype=jnp.float64)
    th = model.white_to_theta(w)
    w_rec = model.theta_to_white(th)
    assert float(jnp.max(jnp.abs(w - w_rec))) < 1e-13


def test_regularized_horseshoe_gradients_match_autodiff_and_finite_diff():
    rng = np.random.default_rng(2026)
    n, p, N = 15, 8, 4
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, size=(n,))
    model = RegularizedHorseshoeLogisticModel(X, y, p0=3.0)

    th_bank = model.sample_prior(jax.random.PRNGKey(11), N)
    log_z = jnp.log(jnp.linspace(0.3, 0.8, n, dtype=jnp.float64))

    # 1. Check bank_log_q_and_grad against jax.grad and central finite differences
    lq_bank, glq_bank, lphi_bank = model.bank_log_q_and_grad(th_bank, log_z)

    for j in range(N):
        th_j = th_bank[j]
        lq_single, glq_single, lphi_single = log_q_tilde_and_grad(th_j, log_z, model)
        assert float(jnp.abs(lq_bank[j] - lq_single)) < 1e-13
        assert float(jnp.max(jnp.abs(glq_bank[j] - glq_single))) < 1e-13
        assert float(jnp.max(jnp.abs(lphi_bank[j] - lphi_single))) < 1e-13

        auto_grad = jax.grad(lambda th: model.bank_log_q_only(th[None, :], log_z)[0][0])(th_j)
        assert float(jnp.max(jnp.abs(glq_bank[j] - auto_grad))) < 1e-12

    # Central finite difference check on particle 0
    eps = 1e-6
    th0 = np.asarray(th_bank[0], dtype=np.float64)
    fd_grad = np.zeros_like(th0)
    for k in range(model.d):
        e = np.zeros_like(th0)
        e[k] = eps
        f_plus = float(model.log_q_tilde_only_single(jnp.asarray(th0 + e), log_z)[0])
        f_minus = float(model.log_q_tilde_only_single(jnp.asarray(th0 - e), log_z)[0])
        fd_grad[k] = (f_plus - f_minus) / (2.0 * eps)
    assert float(np.max(np.abs(np.asarray(glq_bank[0]) - fd_grad))) < 1e-7

    # 2. Check bank_energy_and_grad_U_N against autodiff of U_N
    U_val, gU_val, _, _ = energy_and_grad_U_N(th_bank, model)
    auto_gU = jax.grad(lambda tb: model.bank_energy_and_grad_U_N(tb)[0])(th_bank)
    assert float(jnp.max(jnp.abs(gU_val - auto_gU))) < 1e-12

    # 3. Check bank_ordinary_bayes_log_post_and_grad against autodiff
    lp_ob, glp_ob, _ = model.bank_ordinary_bayes_log_post_and_grad(th_bank)
    auto_glp_ob = jax.grad(lambda tb: jnp.sum(model.bank_ordinary_bayes_log_post_and_grad(tb)[0]))(
        th_bank
    )
    assert float(jnp.max(jnp.abs(glp_ob - auto_glp_ob))) < 1e-12


def test_newton_solver_discrete_support_and_reference_reweighting():
    rng = np.random.default_rng(99)
    M, n = 128, 20
    Phi = rng.uniform(0.1, 0.9, size=(M, n))
    lam = float(n)

    res = solve_newton_pro_log_score(n=n, lam=lam, Phi_atoms=Phi, tol=1e-12, max_iter=100)
    assert res["status"] == "converged"
    assert res["gap_unnormalized"] <= 1e-12
    assert res["rms_residual"] <= math.sqrt(2.0 * res["gap_normalized"])
    assert res["rms_residual"] < 5e-7
    assert np.isclose(np.sum(res["q_weights"]), 1.0, atol=1e-14)

    # Test reference tilt reweighting (newton_baseline_implementation.md eq. 71-76):
    # If draws were weighted by w_j propto exp(<eta_ref, Phi^(j)>), passing z_ref undo-weights them
    z_ref = np.full(n, 0.6, dtype=np.float64)
    eta_ref = (lam / float(n)) / z_ref
    tilted_weights = np.exp(Phi @ eta_ref)
    tilted_weights /= np.sum(tilted_weights)

    res_ref = solve_newton_pro_log_score(
        n=n,
        lam=lam,
        Phi_atoms=Phi,
        weights=tilted_weights,
        z_ref=z_ref,
        tol=1e-12,
        max_iter=100,
    )
    assert res_ref["status"] == "converged"
    assert np.max(np.abs(res["z"] - res_ref["z"])) < 1e-10


def test_all_mile_runners_smoke():
    rng = np.random.default_rng(7)
    n_tr, n_te, p = 24, 8, 16
    X_tr = rng.normal(size=(n_tr, p))
    y_tr = np.array([0] * 18 + [1] * 6, dtype=np.int64)
    X_te = rng.normal(size=(n_te, p))
    y_te = np.array([0] * 6 + [1] * 2, dtype=np.int64)

    model = RegularizedHorseshoeLogisticModel(X_tr, y_tr, p0=4.0)

    for ktype in ("mala", "ghmc", "pcn"):
        out = run_mile_efp_kernel(
            model=model,
            X_test=X_te,
            y_test=y_te,
            kernel_type=ktype,
            fold=0,
            fit_seed=11,
            N=8,
            T=20,
            warmup_steps=10,
            checkpoint_steps=(10, 20),
            pred_K_chains=4,
            pred_B_warmup=10,
            pred_M_samples=16,
        )
        assert out["status"] == "completed"
        assert np.all(out["z_final"] > 0.0)
        assert math.isfinite(out["predictions"]["nll_pooled"])
        cert = evaluate_pro_certificate(
            z=out["z_final"],
            phi_draws=out["terminal_pred_phi_draws"],
            num_checkpoints_in_family=2,
        )
        assert math.isfinite(cert["G_hat"])
        assert math.isfinite(cert["R_hat"])

    wgf_out = run_mile_wgf(
        model=model, X_test=X_te, y_test=y_te, fold=0, fit_seed=11, N=8, T=20, h=1e-3, checkpoint_steps=(10, 20)
    )
    assert wgf_out["status"] == "completed"
    assert math.isfinite(wgf_out["predictions"]["nll_pooled"])

    mc_out = run_mile_mclatchie2026(
        model=model, X_test=X_te, y_test=y_te, fold=0, fit_seed=11, m=8, S_sweeps=16, L_f=2, checkpoint_steps=(8, 16)
    )
    assert mc_out["status"] == "completed"
    assert math.isfinite(mc_out["predictions"]["nll_pooled"])

    newt_out = run_mile_newton(
        model=model, X_test=X_te, y_test=y_te, fold=0, fit_seed=11, M_support=64, batch_size=32
    )
    assert newt_out["status"] == "converged"
    assert math.isfinite(newt_out["predictions"]["nll_pooled"])

    ob_out = run_mile_ordinary_bayes(
        model=model, X_test=X_te, y_test=y_te, fold=0, fit_seed=11, K_chains=4, B_warmup=10, M_samples=16, L_f=2
    )
    assert ob_out["status"] == "completed"
    assert math.isfinite(ob_out["predictions"]["nll_pooled"])

    prev_out = run_mile_prevalence(y_tr, y_te)
    assert prev_out["status"] == "completed"
    assert math.isfinite(prev_out["predictions"]["nll_pooled"])
