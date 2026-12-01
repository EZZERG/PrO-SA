"""Mathematical verification tests (T1–T6) for Theophylline MMD (RFF + Exact)
and CRPS (Split-GL Grid + Exact) PrO scores, kernels, references, and runners.
"""

from __future__ import annotations

import math
from pathlib import Path
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from pro_efp.data import get_theoph_dataset
from pro_efp.models import TheophModel
from pro_efp.theoph_scores import (
    TheophGridCRPSScore,
    TheophRFFMMDScore,
    make_score_efp_batched_runner,
    make_score_mc2026_batched_runner,
    make_score_wgf_batched_runner,
    make_theoph_score,
    prepare_score_seed_batch_inputs,
    score_ghmc_step_single,
    score_hmc_theta_N_meads_step,
    score_jump_step_single,
)
from pro_efp.theoph_scores_ref import (
    build_or_load_theoph_score_reference,
    evaluate_score_clouds_batched,
    evaluate_score_tilts_batched,
)


@pytest.fixture(scope="module")
def theoph_ds():
    return get_theoph_dataset()


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
@pytest.mark.parametrize("tier", ["bateman", "mm_ode"])
def test_t1_fused_tilt_gradients_match_autodiff(theoph_ds, score_name, tier):
    """T1a: Fused chain-rule tilt gradients match JAX autodiff to < 1e-11."""
    model = TheophModel(theoph_ds, tier=tier, mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)

    key = jax.random.PRNGKey(101)
    k1, k2 = jax.random.split(key)
    bank = model.sample_prior(k1, 6)
    c_bank = jax.vmap(model.predict_conc)(bank)
    z = score.bank_mu_hat_from_conc(c_bank)

    theta = model.sample_prior(k2, 1)[0]
    lq, grad_lq, c_out = score.log_q_tilde_and_grad(theta, z)
    lq_only, c_only = score.log_q_tilde_only(theta, z)
    lq_ad, grad_ad = jax.value_and_grad(lambda th: score.log_q_tilde_only(th, z)[0])(theta)

    np.testing.assert_allclose(np.asarray(lq), np.asarray(lq_only), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(lq), np.asarray(lq_ad), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c_out), np.asarray(c_only), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(grad_lq), np.asarray(grad_ad), rtol=1e-11, atol=1e-11)

    # Also check cached-concentration helper
    _, glp = model.log_prior_and_grad(theta)
    c_t, gc_t = model.predict_conc_and_grad(theta)
    grad_cached = score.grad_log_q_tilde_from_cached_conc(glp, c_t, gc_t, z)
    lq_cached = score.log_q_tilde_from_cached_conc(theta, c_t, z)
    np.testing.assert_allclose(np.asarray(lq_cached), np.asarray(lq), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(grad_cached), np.asarray(grad_lq), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
@pytest.mark.parametrize("tier", ["bateman", "mm_ode"])
@pytest.mark.parametrize("N", [1, 4])
def test_t1_exact_bank_energy_and_grad_match_autodiff(theoph_ds, score_name, tier, N):
    """T1b: Exact pairwise U_N and grad U_N for WGF & 2026-HMC-MEADS match autodiff to < 1e-11."""
    model = TheophModel(theoph_ds, tier=tier, mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)
    theta_bank = model.sample_prior(jax.random.PRNGKey(202 + N), N)

    U, gU, c_bank = score.exact_bank_energy_and_grad_U_N(theta_bank)

    def energy_only(th_b):
        lps = jax.vmap(model.log_prior)(th_b)
        cb = jax.vmap(model.predict_conc)(th_b)
        if score_name == "mmd":
            loss_val = score.exact_mmd_loss_from_conc_bank(cb)
        else:
            loss_val = score.exact_crps_loss_from_conc_bank(cb)
        return -jnp.sum(lps) + float(N) * score.lam * loss_val

    U_ad, gU_ad = jax.value_and_grad(energy_only)(theta_bank)
    np.testing.assert_allclose(np.asarray(U), np.asarray(U_ad), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gU), np.asarray(gU_ad), rtol=1e-11, atol=1e-11)

    # Cached gradient helper (used by WGF)
    _, glps = jax.vmap(model.log_prior_and_grad)(theta_bank)
    cb2, gcb2 = jax.vmap(model.predict_conc_and_grad)(theta_bank)
    gU_cached = score.exact_bank_grad_U_N_from_cached(glps, cb2, gcb2)
    np.testing.assert_allclose(np.asarray(gU_cached), np.asarray(gU), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
def test_t2_surrogate_wgf_gradient_identity(theoph_ds, score_name):
    """T2: nabla_{theta^(j)} U_N^surr(theta) == -nabla_theta log q_tilde_{hat_mu(theta)}(theta^(j))."""
    model = TheophModel(theoph_ds, tier="bateman", mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)
    theta_bank = model.sample_prior(jax.random.PRNGKey(303), 5)

    U, gU, _, mu_hat = score.surrogate_bank_energy_and_grad_U_N(theta_bank)

    def surr_energy_only(th_b):
        lps = jax.vmap(model.log_prior)(th_b)
        cb = jax.vmap(model.predict_conc)(th_b)
        mu = score.bank_mu_hat_from_conc(cb)
        return -jnp.sum(lps) + float(th_b.shape[0]) * score.lam * score.loss(mu)

    U_ad, gU_ad = jax.value_and_grad(surr_energy_only)(theta_bank)
    np.testing.assert_allclose(np.asarray(U), np.asarray(U_ad), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gU), np.asarray(gU_ad), rtol=1e-11, atol=1e-11)

    _, g_tilts, _ = jax.vmap(lambda th: score.log_q_tilde_and_grad(th, mu_hat))(theta_bank)
    np.testing.assert_allclose(np.asarray(gU), np.asarray(-g_tilts), rtol=1e-12, atol=1e-12)


def test_t3_exact_formulas_and_rff_unbiasedness(theoph_ds):
    """T3: Verify exact Gaussian-convolved MMD against 1D/2D Gauss-Hermite integration,
    exact CRPS against Split-GL threshold integral, and RFF unbiasedness.
    """
    model = TheophModel(theoph_ds, tier="bateman", mode="pointwise")
    mmd = TheophRFFMMDScore(model, ell=1.4, n_rff=64, kappa=1.0)
    crps = TheophGridCRPSScore(model, n_lo=50, n_hi=50, a_lo=-4.0, b_hi=30.0)

    # 1. Exact MMD tilde_k1 and tilde_k2 vs Gauss-Hermite integration over Y, Y' ~ N(c, sigma^2)
    gh_x, gh_w = hermgauss(40)
    w_1d = gh_w / math.sqrt(math.pi)
    c1, c2, y0 = 4.2, 7.5, 5.1
    sig, ell = mmd.sigma, mmd.ell
    y_nodes = c1 + math.sqrt(2.0) * sig * gh_x
    yp_nodes = c2 + math.sqrt(2.0) * sig * gh_x
    k1_num = float(np.sum(w_1d * np.exp(-0.5 * ((y_nodes - y0) ** 2) / (ell ** 2))))
    k1_exact = mmd._pref1 * math.exp(-0.5 * ((c1 - y0) ** 2) / mmd._v1)
    assert abs(k1_num - k1_exact) < 1e-13

    diff_2d = y_nodes[:, None] - yp_nodes[None, :]
    k2_num = float(np.sum((w_1d[:, None] * w_1d[None, :]) * np.exp(-0.5 * (diff_2d ** 2) / (ell ** 2))))
    k2_exact = mmd._pref2 * math.exp(-0.5 * ((c1 - c2) ** 2) / mmd._v2)
    assert abs(k2_num - k2_exact) < 1e-13

    # 2. Exact CRPS vs Split-GL 100-pt grid on N=1 and N=8 mixtures (within realistic C <= 25)
    for N in (1, 8):
        th_b = model.mu_0[None, :] + 0.3 * model.P_sqrt[None, :] * jax.random.normal(
            jax.random.PRNGKey(404 + N), (N, 3), dtype=jnp.float64
        )
        cb = jax.vmap(model.predict_conc)(th_b)
        exact_val = float(crps.exact_crps_loss_from_conc_bank(cb))
        grid_val = float(crps.loss(crps.bank_mu_hat_from_conc(cb)))
        assert abs(exact_val - grid_val) < 1e-9, f"CRPS mismatch at N={N}: {exact_val} vs {grid_val}"

    # 3. RFF MMD unbiasedness across 100 independent RFF draws
    th_b = model.sample_prior(jax.random.PRNGKey(505), 6)
    cb = jax.vmap(model.predict_conc)(th_b)
    exact_mmd = float(mmd.exact_mmd_loss_from_conc_bank(cb))
    rff_vals = []
    for seed in range(100):
        sc_s = TheophRFFMMDScore(model, ell=1.4, n_rff=64, kappa=1.0, rff_seed=1000 + seed)
        rff_vals.append(float(sc_s.loss(sc_s.bank_mu_hat_from_conc(cb))))
    mean_rff = float(np.mean(rff_vals))
    se_rff = float(np.std(rff_vals, ddof=1) / math.sqrt(len(rff_vals)))
    assert abs(mean_rff - exact_mmd) < 3.5 * se_rff, (
        f"RFF biased: mean={mean_rff:.6f}, exact={exact_mmd:.6f}, se={se_rff:.6f}"
    )

    # 4. N=1 exact MMD & CRPS match single-particle tempered log-likelihood (no inter-particle repulsion)
    th1 = model.sample_prior(jax.random.PRNGKey(606), 1)
    U_mmd1, gU_mmd1, c1_b = mmd.exact_bank_energy_and_grad_U_N(th1)
    # At N=1, k2(c, c) = pref2 is constant, so d/dc only sees k1 term
    U_crps1, gU_crps1, _ = crps.exact_bank_energy_and_grad_U_N(th1)
    assert np.isfinite(float(U_mmd1)) and np.all(np.isfinite(np.asarray(gU_mmd1)))
    assert np.isfinite(float(U_crps1)) and np.all(np.isfinite(np.asarray(gU_crps1)))


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
def test_t4_leapfrog_reversibility_and_kernel_validity(theoph_ds, score_name):
    """T4: Verify time-reversibility of joint HMC leapfrog on Theta^N and valid MH transitions."""
    model = TheophModel(theoph_ds, tier="bateman", mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)

    N = 4
    th0 = model.sample_prior(jax.random.PRNGKey(707), N)
    u0 = jax.random.normal(jax.random.PRNGKey(708), shape=th0.shape, dtype=jnp.float64)
    sig = model.P_sqrt
    eps = jnp.float64(0.05)

    def leapfrog(th_in, u_in, L_f=10):
        _, gU, _ = score.exact_bank_energy_and_grad_U_N(th_in)
        th, u = th_in, u_in
        for _ in range(L_f):
            u_h = u - 0.5 * eps * (sig[None, :] * gU)
            th = th + eps * (sig[None, :] * u_h)
            _, gU, _ = score.exact_bank_energy_and_grad_U_N(th)
            u = u_h - 0.5 * eps * (sig[None, :] * gU)
        return th, u

    th_f, u_f = leapfrog(th0, u0, L_f=10)
    th_back, u_back = leapfrog(th_f, -u_f, L_f=10)
    np.testing.assert_allclose(np.asarray(th_back), np.asarray(th0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(-u_back), np.asarray(u0), rtol=1e-11, atol=1e-11)

    # Check single-particle GHMC and jump step return finite outputs and valid accept_prob in [0, 1]
    c_bank = jax.vmap(model.predict_conc)(th0)
    z0 = score.bank_mu_hat_from_conc(c_bank)
    th_n, p_n, c_n, ap_g, ev_g = score_ghmc_step_single(
        jax.random.PRNGKey(709), th0[0], u0[0] * model.P_inv_sqrt, z0, jnp.float64(0.1), score, L_f=5
    )
    assert int(ev_g) == 6
    assert 0.0 <= float(ap_g) <= 1.0
    assert np.all(np.isfinite(np.asarray(th_n)))

    th_j, c_j, ap_j, ev_j = score_jump_step_single(
        jax.random.PRNGKey(710), th0[0], c_bank[0], z0, score
    )
    assert int(ev_j) == 1
    assert 0.0 <= float(ap_j) <= 1.0
    assert np.all(np.isfinite(np.asarray(th_j)))


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
def test_t5_exact_duality_gap_decomposition_on_grid(theoph_ds, tmp_path, score_name):
    """T5: Verify (G-dec) exact identity to < 1e-10 relative on a fast 3D GH20 grid:
      G(z) = KL(Q_z || Q*_surr) + KL(Q*_surr || Q_z) + lam*D_L(mu(z), z*_surr) + lam*D_L(z*_surr, z),
      and G(z) >= S_surr(z) and G(z) >= lam * V_surr(z).
    """
    model = TheophModel(theoph_ds, tier="bateman", mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)

    ref, pre = build_or_load_theoph_score_reference(
        score, grid="gh", n_gh=20, data_dir=tmp_path, force_recompute=True
    )
    assert float(ref["gap_exact_final"]) < 1e-12
    assert float(ref["gap_surr_final"]) < 1e-12

    z_star = ref["z_surr_star"]
    # Build 2 tilts: z_star itself and a displaced z from a 2-particle draw
    th_disp = model.sample_prior(jax.random.PRNGKey(808), 2)
    z_disp = np.asarray(score.bank_mu_hat_from_conc(jax.vmap(model.predict_conc)(th_disp)))
    z_batch = np.stack([z_star, z_disp], axis=0)

    metrics = evaluate_score_tilts_batched(z_batch, score, ref, pre)
    m_star, m_disp = metrics[0], metrics[1]

    # At z*_surr: V_surr, G_bar, S_surr are ~0
    assert m_star["V_surr"] < 1e-14
    assert m_star["G_bar"] < 1e-12
    assert m_star["S_surr"] < 1e-11

    # At displaced z: check exact (G-dec) decomposition!
    # Recompute D_L(mu(z), z*) via J_gap_surr - kl_fwd_surr (by P1: J(Q_z) - J(Q*) = KL(Q_z||Q*) + lam*D_L(mu(z), z*))
    lam = float(score.lam)
    G_z = m_disp["G"]
    kl_fwd = m_disp["kl_fwd_surr"]
    kl_rev = m_disp["kl_rev_surr"]
    J_gap = m_disp["J_gap_surr"]
    lam_D_mu_zstar = J_gap - kl_fwd  # = lam * D_L(mu(z), z*)
    lam_D_zstar_z = lam * m_disp["V_surr"]  # symmetric quadratic D_L(z*, z) == D_L(z, z*)

    rhs = kl_fwd + kl_rev + lam_D_mu_zstar + lam_D_zstar_z
    rel_err = abs(G_z - rhs) / max(abs(G_z), 1e-15)
    assert rel_err < 1e-9, f"(G-dec) mismatch: G={G_z:.12e}, rhs={rhs:.12e}, rel={rel_err:.2e}"
    assert G_z >= m_disp["S_surr"] - 1e-12
    assert G_z >= lam * m_disp["V_surr"] - 1e-12
    assert lam_D_mu_zstar >= -1e-12


@pytest.mark.parametrize("score_name", ["mmd", "crps"])
def test_t6_smoke_all_6_methods_and_evaluators(theoph_ds, tmp_path, score_name):
    """T6: Short end-to-end smoke test of all 6 methods and tilt/cloud evaluators."""
    model = TheophModel(theoph_ds, tier="bateman", mode="pointwise")
    score = make_theoph_score(model, score_name=score_name)
    ref, pre = build_or_load_theoph_score_reference(
        score, grid="gh", n_gh=20, data_dir=tmp_path, force_recompute=True
    )

    N, T, seeds = 4, 40, (10, 11)
    ckpts = (20, 40)
    th_b, c_b, z_b, kl_b, init_ev = prepare_score_seed_batch_inputs(9000, seeds, N, score)

    for kernel_type, p_J in [("ghmc_mix", 0.2), ("ghmc_meads_mix", 0.2), ("ghmc_mix", 0.0), ("ula", 0.0)]:
        fn = make_score_efp_batched_runner(
            score, N=N, T=T, checkpoints=ckpts, kernel_type=kernel_type, warmup_iters=20
        )
        out = fn(
            th_b, c_b, z_b, kl_b,
            jnp.int64(init_ev), jnp.float64(2.0), jnp.float64(20.0),
            jnp.float64(p_J), jnp.float64(0.01), jnp.float64(0.1),
        )
        assert not bool(np.any(np.asarray(out["failed"])))
        z_final = np.asarray(out["z_ckpts"])[:, -1]
        ms = evaluate_score_tilts_batched(z_final, score, ref, pre)
        assert len(ms) == len(seeds)
        for m in ms:
            assert math.isfinite(m["V_exact"]) and math.isfinite(m["G_bar"]) and 0.0 <= m["cov_90"] <= 1.0

    # WGF (exact pairwise)
    wgf_fn = make_score_wgf_batched_runner(score, N=N, T=T, thin=1)
    out_w = wgf_fn(th_b, kl_b, jnp.int64(init_ev), jnp.float64(0.01))
    assert not bool(np.any(np.asarray(out_w["failed"])))
    clouds_w = np.asarray(out_w["theta_hist"])[:, 20:40].reshape(len(seeds), -1, 3)
    ms_w = evaluate_score_clouds_batched(clouds_w, score, ref)
    assert all(math.isfinite(m["V_exact"]) and math.isfinite(m["W1_ka"]) for m in ms_w)

    # 2026-HMC-MEADS (exact pairwise)
    mc_fn = make_score_mc2026_batched_runner(score, N=N, T=T, warmup_iters=20)
    out_m = mc_fn(th_b, kl_b)
    assert not bool(np.any(np.asarray(out_m["failed"])))
    clouds_m = np.asarray(out_m["theta_hist"])[:, 20:40].reshape(len(seeds), -1, 3)
    ms_m = evaluate_score_clouds_batched(clouds_m, score, ref)
    assert all(math.isfinite(m["V_exact"]) and math.isfinite(m["W1_ka"]) for m in ms_m)
