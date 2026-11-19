"""Unit & mathematical verification tests for Follow-Up v2 (EHT Sgr A* PrO Specification)."""

from __future__ import annotations

import math

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.core import bank_log_mu_hat
from pro_efp.sgra.data import (
    compute_az_lm_gaussian_audit,
    make_dataset_with_fixed_var_floor,
    make_followup_v2_data_config,
    preprocess_sgra_097_lo_hops,
)
from pro_efp.sgra.evaluator import (
    build_symmetric_ring_ref,
    evaluate_checkpoint_nrpt_budget,
    fit_block_eigenspace_metric,
    sample_posterior_pt4,
)
from pro_efp.sgra.kernels import (
    BlockPrecond,
    KERNEL_COST_PER_PARTICLE_STEP,
    get_compiled_chunk_runner,
    init_efp_state,
)
from pro_efp.sgra.metrics_v2 import (
    align_sky_images_to_center,
    benchmark_fwd_vs_vg,
    compute_aligned_sky_diagnostics,
    compute_full_predictive_metrics,
    compute_hdr90_amplitudes,
    compute_hdr90_closure_phases,
    compute_heteroscedastic_crps,
    ring_diameter_from_images,
)
from pro_efp.sgra.model import DIM_K, GRID_N, SgrAResolveModel
from pro_efp.sgra.synthetic import (
    build_synthetic_s0,
    build_synthetic_s1a,
    build_synthetic_s1b,
    construct_four_mixture_skies,
)
from pro_efp.sgra.var_model import (
    M3_FIXED_PHI,
    eval_m3_sigma_and_kappa_from_z,
    log_prior_z_phi,
    m3_data_pot_and_grad_xi_batch,
    m3_ell_from_observables,
    pack_phi_to_z,
    sample_m3_bayes_varfitted_nrpt,
    unpack_phi_from_z,
)
from pro_efp.sgra.warmstart import WarmStartBundle


@pytest.fixture(scope="module")
def ds_bstd():
    cfg = make_followup_v2_data_config("B_std", "interleaved")
    return preprocess_sgra_097_lo_hops(config=cfg)


@pytest.fixture(scope="module")
def model_bstd(ds_bstd):
    return SgrAResolveModel(ds_bstd, lam=0.25 * float(ds_bstd.n_train), unit_flux=True)


def test_data_cleaning_budgets_and_splits(ds_bstd):
    # Legacy behavior completely preserved
    ds_leg = preprocess_sgra_097_lo_hops()
    assert ds_leg.n_train == 398
    assert ds_leg.n_test == 80
    assert not ds_leg.unit_flux

    # Phase 0 AZ-LM audit
    audit = compute_az_lm_gaussian_audit()
    assert audit["raw_az_lm_ratio"]["count"] > 500
    assert 0.95 < audit["raw_az_lm_ratio"]["mean"] < 1.05
    assert audit["scan_avg_az_lm_ratio"]["count"] == 20

    # B_std Interleaved: 20 AZ-LM amps dropped (16 train, 4 test), all 95 CPs kept
    assert ds_bstd.unit_flux is True
    assert ds_bstd.F0 == 1.0
    assert len(ds_bstd.train_amp_obs) == 305
    assert len(ds_bstd.train_cp_psi) == 77
    assert ds_bstd.n_train == 382
    assert len(ds_bstd.test_amp_obs) == 58
    assert len(ds_bstd.test_cp_psi) == 18
    assert ds_bstd.n_test == 76

    # B_high strictly inflates amplitude sigma and reduces CP kappa
    ds_bhigh = preprocess_sgra_097_lo_hops(
        config=make_followup_v2_data_config("B_high", "interleaved")
    )
    assert np.all(ds_bhigh.train_amp_sigma > ds_bstd.train_amp_sigma)
    assert np.all(ds_bhigh.train_cp_kappa < ds_bstd.train_cp_kappa)

    # B_lm_gain inflates LM amplitude sigma only, preserves non-LM amp sigma and CP kappa
    ds_lm = preprocess_sgra_097_lo_hops(
        config=make_followup_v2_data_config("B_lm_gain", "interleaved")
    )
    assert np.all(ds_lm.train_amp_sigma[ds_lm.train_amp_is_lm] > ds_bstd.train_amp_sigma[ds_bstd.train_amp_is_lm])
    np.testing.assert_allclose(
        ds_lm.train_amp_sigma[~ds_lm.train_amp_is_lm],
        ds_bstd.train_amp_sigma[~ds_bstd.train_amp_is_lm],
        rtol=1e-13,
    )
    np.testing.assert_allclose(ds_lm.train_cp_kappa, ds_bstd.train_cp_kappa, rtol=1e-13)

    # Contiguous split: scans 18..25 held out, >=2 7-station scans retained in train
    ds_cont = preprocess_sgra_097_lo_hops(
        config=make_followup_v2_data_config("B_std", "contiguous")
    )
    tr_scans = set(ds_cont.train_amp_scan.tolist()) | set(ds_cont.train_cp_scan.tolist())
    te_scans = set(ds_cont.test_amp_scan.tolist()) | set(ds_cont.test_cp_scan.tolist())
    assert len(tr_scans & te_scans) == 0
    assert te_scans == set(range(18, 26))
    assert len(set(audit["seven_station_scans"]) & tr_scans) >= 2
    assert len(ds_cont.test_amp_obs) > 0 and len(ds_cont.test_cp_psi) > 0

    # M3-fixed variance inflation
    ds_m3f = make_dataset_with_fixed_var_floor(ds_bstd, **M3_FIXED_PHI)
    assert np.all(ds_m3f.train_amp_sigma > ds_bstd.train_amp_sigma)
    assert np.all(ds_m3f.test_amp_sigma > ds_bstd.test_amp_sigma)
    assert np.all(ds_m3f.train_cp_kappa < ds_bstd.train_cp_kappa)


def test_unit_flux_zero_baseline_and_dc_invariance(model_bstd):
    assert model_bstd.F0 == 1.0
    assert np.isclose(model_bstd.amp_eps_sq, 1e-16, rtol=1e-14)
    assert np.isclose(model_bstd.cp_eps_sq, 1e-36, rtol=1e-14)

    # |V(0,0)| == 1.0 to machine precision for random theta ~ N(0, I_k) (and large scales)
    xi = jax.random.normal(jax.random.PRNGKey(101), shape=(32, DIM_K), dtype=jnp.float64)
    xi_large = 5.0 * xi
    v00 = np.asarray(model_bstd.zero_baseline_visibility_batch(xi))
    v00_large = np.asarray(model_bstd.zero_baseline_visibility_batch(xi_large))
    np.testing.assert_allclose(v00, np.ones(32), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(v00_large, np.ones(32), atol=1e-14, rtol=1e-14)

    # Shift in DC coordinate xi[:, 0] leaves sky image and likelihood strictly invariant
    xi_dc_shift = xi.at[:, 0].add(7.5)
    img_a = np.asarray(model_bstd.sky_images_batch(xi))
    img_b = np.asarray(model_bstd.sky_images_batch(xi_dc_shift))
    np.testing.assert_allclose(img_a, img_b, atol=1e-14, rtol=1e-13)

    # Data gradient wrt DC coordinate xi[:, 0] is identically zero
    _, g_data, _ = model_bstd.bayes_data_pot_and_grad_batch(xi[:4], 1.0)
    np.testing.assert_allclose(np.asarray(g_data[:, 0]), np.zeros(4), atol=1e-12)


def test_m3_gradients_fixed_equivalence_and_prior_invariance(ds_bstd, model_bstd):
    # 1. At fixed phi, M3 likelihood matches M3-fixed dataset likelihood to machine precision
    ds_m3f = make_dataset_with_fixed_var_floor(ds_bstd, **M3_FIXED_PHI)
    model_m3f = SgrAResolveModel(ds_m3f, lam=0.25 * float(ds_m3f.n_train), unit_flux=True)
    z_fixed = jnp.asarray(pack_phi_to_z(**M3_FIXED_PHI), dtype=jnp.float64)

    xi = 0.2 * jax.random.normal(jax.random.PRNGKey(202), shape=(4, DIM_K), dtype=jnp.float64)
    z_b = jnp.broadcast_to(z_fixed[None, :], (4, 4))
    ma, _, cd = model_bstd.observables_and_cosdiff_batch(xi, split="train")
    ell_m3 = np.asarray(m3_ell_from_observables(model_bstd, ma, cd, z_b, split="train"))
    ell_ref = np.asarray(model_m3f.ell_train_batch(xi))
    np.testing.assert_allclose(ell_m3, ell_ref, rtol=1e-12, atol=1e-12)

    # 2. Finite-difference gradient check wrt BOTH xi and z_phi
    u0, g_xi, _, _ = m3_data_pot_and_grad_xi_batch(model_bstd, xi, z_b)
    assert bool(jnp.all(jnp.isfinite(u0))) and bool(jnp.all(jnp.isfinite(g_xi)))

    v_xi = jax.random.normal(jax.random.PRNGKey(203), shape=xi.shape, dtype=jnp.float64)
    v_xi = v_xi / jnp.linalg.norm(v_xi)
    eps_fd = 1e-6
    u_p, _, _, _ = m3_data_pot_and_grad_xi_batch(model_bstd, xi + eps_fd * v_xi, z_b)
    u_m, _, _, _ = m3_data_pot_and_grad_xi_batch(model_bstd, xi - eps_fd * v_xi, z_b)
    np.testing.assert_allclose(
        float(jnp.sum(g_xi * v_xi)),
        float(jnp.sum(u_p - u_m) / (2.0 * eps_fd)),
        rtol=1e-6,
        atol=1e-8,
    )

    def _phi_obj(zp):
        ell = m3_ell_from_observables(model_bstd, ma[:1], cd[:1], zp[None, :], split="train")
        return -log_prior_z_phi(zp) - jnp.sum(ell)

    g_zp = jax.grad(_phi_obj)(z_fixed)
    assert bool(jnp.all(jnp.isfinite(g_zp)))
    v_zp = jnp.array([0.4, -0.5, 0.3, -0.7], dtype=jnp.float64)
    fd_zp = float((_phi_obj(z_fixed + eps_fd * v_zp) - _phi_obj(z_fixed - eps_fd * v_zp)) / (2.0 * eps_fd))
    np.testing.assert_allclose(float(jnp.sum(g_zp * v_zp)), fd_zp, rtol=1e-6, atol=1e-8)

    # 3. Prior invariance at lik_scale=0: M3 NRPT recovers exact prior means & log Z == 0
    rng = np.random.default_rng(707)
    bank = 0.1 * rng.standard_normal((32, DIM_K))
    res0 = sample_m3_bayes_varfitted_nrpt(
        model=model_bstd,
        xi_map=0.1 * rng.standard_normal(DIM_K),
        bank_theta=bank,
        n_ladders=4,
        m_rep=6,
        n_warmup=200,
        n_retained=400,
        n_thin_draws=400,
        lik_scale=0.0,
        eval_seed=303,
    )
    assert abs(res0["log_z_bar"]) < 0.25
    # Uniform(2.2, 3.2) has mean 2.7; Uniform(1.5, 2.5) has mean 2.0
    assert abs(res0["phi_summary"]["b"]["mean"] - 2.7) < 0.15
    assert abs(res0["phi_summary"]["c"]["mean"] - 2.0) < 0.15
    assert abs(math.log(res0["phi_summary"]["a4"]["mean"]) - (math.log(0.02) + 0.125)) < 0.25


def test_hdr_circular_wrapping_crps_and_sky_alignment(model_bstd):
    # 1. Heteroscedastic CRPS vs Monte Carlo ground truth on 2-component Gaussian mixture
    rng = np.random.default_rng(404)
    s_cnt = 100
    mu = np.concatenate([np.full((50, 2), -0.2), np.full((50, 2), 0.3)], axis=0)
    sig = np.concatenate([np.full((50, 2), 0.05), np.full((50, 2), 0.12)], axis=0)
    obs = np.array([0.05, 0.25])
    crps_exact = compute_heteroscedastic_crps(mu, obs, sig)
    # MC check: E|X - y| - 0.5 E|X - X'|
    m_mc = 40_000
    idx1 = rng.integers(0, s_cnt, size=(m_mc, 2))
    idx2 = rng.integers(0, s_cnt, size=(m_mc, 2))
    x1 = rng.normal(mu[idx1, np.arange(2)], sig[idx1, np.arange(2)])
    x2 = rng.normal(mu[idx2, np.arange(2)], sig[idx2, np.arange(2)])
    crps_mc = float(np.mean(np.abs(x1 - obs[None, :]) - 0.5 * np.abs(x1 - x2)))
    np.testing.assert_allclose(crps_exact, crps_mc, rtol=0.02)

    # 2. Amplitude HDR: unimodal vs bimodal
    mu_amp_test = np.zeros((200, 2))
    mu_amp_test[:, 0] = 0.5  # unimodal
    mu_amp_test[:100, 1] = 0.2
    mu_amp_test[100:, 1] = 0.8  # bimodal separated by 12 sigma
    sig_amp_test = np.full(2, 0.05)
    obs_amp_test = np.array([0.5, 0.2])
    hdr_a = compute_hdr90_amplitudes(mu_amp_test, obs_amp_test, sig_amp_test, seed=10)
    assert hdr_a["n_comps_amp"][0] == 1
    assert hdr_a["n_comps_amp"][1] == 2
    assert np.isclose(hdr_a["widths_amp"][0], 2.0 * 1.64485 * 0.05, rtol=0.08)
    assert hdr_a["hdr90_cov_amp"] == 1.0
    assert hdr_a["hdr90_multimodal_amp"] == 0.5

    # 3. Closure-phase circular HDR wrapping!
    # Datum 0: unimodal centered at pi (splits across -pi and +pi) -> MUST merge to 1 component!
    # Datum 1: bimodal with modes at 0 and pi -> MUST have 2 components!
    psi_cp_test = np.zeros((200, 2))
    psi_cp_test[:, 0] = math.pi
    psi_cp_test[:100, 1] = 0.0
    psi_cp_test[100:, 1] = math.pi
    kap_cp_test = np.array([25.0, 25.0])
    obs_cp_test = np.array([-math.pi + 0.02, 0.01])
    hdr_c = compute_hdr90_closure_phases(psi_cp_test, obs_cp_test, kap_cp_test, seed=11)
    assert hdr_c["n_comps_cp"][0] == 1, f"Wraparound unimodal failed: {hdr_c['n_comps_cp']}"
    assert hdr_c["n_comps_cp"][1] == 2, f"Bimodal CP failed: {hdr_c['n_comps_cp']}"
    assert hdr_c["hdr90_cov_cp"] == 1.0
    assert hdr_c["hdr90_multimodal_cp"] == 0.5

    # 4. Translation-aligned sky image & d_ring preservation
    ag, bg = np.meshgrid(model_bstd.alpha_uas, model_bstd.beta_uas, indexing="ij")
    r_shifted = np.hypot(ag - 15.0, bg + 10.0)
    ring_img = np.exp(-0.5 * np.square((r_shifted - 25.0) / 4.0))
    ring_img /= np.sum(ring_img)
    aligned, offsets = align_sky_images_to_center(model_bstd, ring_img[None, :, :])
    np.testing.assert_allclose(offsets[0], [15.0, -10.0], atol=0.3)
    al_flux = np.sum(aligned[0])
    al_a = np.sum(aligned[0] * ag) / al_flux
    al_b = np.sum(aligned[0] * bg) / al_flux
    assert abs(al_a) < 0.5 and abs(al_b) < 0.5
    d_orig = float(ring_diameter_from_images(model_bstd, ring_img)[0])
    d_al = float(ring_diameter_from_images(model_bstd, aligned[0])[0])
    assert abs(d_orig - 50.0) < 2.0
    assert abs(d_al - 50.0) < 2.0


def test_synthetic_generators_and_end_to_end_smoke(ds_bstd, model_bstd):
    # Synthetic sky separation & oracle checks
    thetas_4, meta_4 = construct_four_mixture_skies(model_bstd, min_sep_med=3.0)
    assert meta_4["sep_med_train"] >= 3.0
    assert meta_4["sep_med_test"] >= 3.0

    ds_s0, m_s0 = build_synthetic_s0(ds_bstd, model_bstd, thetas_4[0], seed=4200)
    ds_s1a, m_s1a = build_synthetic_s1a(ds_bstd, model_bstd, thetas_4, seed=4201)
    ds_s1b, m_s1b = build_synthetic_s1b(ds_bstd, model_bstd, thetas_4, seed=4202)
    for meta in (m_s0, m_s1a, m_s1b):
        assert math.isfinite(meta["oracle_test_nll"])
        assert math.isfinite(meta["oracle_test_nll_amp"])
        assert math.isfinite(meta["oracle_test_nll_cp"])
    assert ds_s0.n_train == ds_bstd.n_train
    assert ds_s1a.n_test == ds_bstd.n_test
    assert ds_s1b.n_test == ds_bstd.n_test

    # Quick T=200 smoke test across EFP kernels, PT-4, NRPT-quarter, M3, full metrics, and benchmark
    rng = np.random.default_rng(505)
    n_p = 8
    th0 = jnp.asarray(0.08 * rng.standard_normal((n_p, DIM_K)), dtype=jnp.float64)
    ell0 = model_bstd.ell_train_batch(th0)
    s0 = jnp.maximum(bank_log_mu_hat(ell0), -3.0)
    _, g0, _ = model_bstd.U_s_and_grad_batch(th0, s0)
    q_l, lam_l, var_h = fit_block_eigenspace_metric(np.asarray(g0))
    xi_sym = build_symmetric_ring_ref(model_bstd, np.asarray(th0[0]), damping=0.85)
    precond = BlockPrecond(
        q_low=jnp.asarray(q_l, dtype=jnp.float64),
        omega_low=jnp.asarray(1.0 / np.sqrt(1.0 + lam_l), dtype=jnp.float64),
        omega_high=jnp.asarray(1.0 / np.sqrt(1.0 + var_h), dtype=jnp.float64),
        xi_sym=jnp.asarray(xi_sym, dtype=jnp.float64),
    )

    for meth, sp in [
        ("efp_pcn", 0.02),
        ("efp_sghmc", 0.02),
        ("efp_phmc", 0.03),
        ("mfld", 0.02),
        ("restarted_efp_phmc", 0.03),
    ]:
        assert meth in KERNEL_COST_PER_PARTICLE_STEP
        st0 = init_efp_state(th0, ell0, s0, seed=0)
        runner = get_compiled_chunk_runner(
            model_bstd, method=meth, n_particles=n_p, n_blocks=2, subblock_steps=100, c_batch=256
        )
        st_end, diags = runner(
            st0, th0, precond, jnp.float64(sp), jnp.float64(2.0), jnp.float64(500.0), jnp.float64(0.0), jax.random.PRNGKey(606)
        )
        assert int(st_end.step_t) == 200
        assert "online_log_ratio_res" in diags
        assert "s_min" in diags

    bundle = WarmStartBundle(
        lam=float(model_bstd.lam),
        beta_match=0.25,
        xi_map=np.asarray(th0[0]),
        xi_sym=xi_sym,
        map_red_chi2=1.0,
        map_red_chi2_amp=1.0,
        map_red_chi2_cp=1.0,
        q_low=q_l,
        lam_low=lam_l,
        var_high=var_h,
        omega_low=1.0 / np.sqrt(1.0 + lam_l),
        omega_high=1.0 / np.sqrt(1.0 + var_h),
        theta_pool=np.repeat(np.asarray(th0), 16, axis=0),
        ell_pool=np.repeat(np.asarray(ell0), 16, axis=0),
        s_mb_pool=np.asarray(s0),
        s_ref_pool=np.asarray(s0),
        s0_pool=np.asarray(s0),
        min_s0_minus_ell_max=-3.0,
        n_floored_s0=0,
        eps_phmc=0.04,
        eps_pmala=0.05,
        beta_pcn=0.02,
        cal_accept_phmc=0.75,
        cal_accept_pmala=0.60,
        cal_accept_pcn=0.30,
        burnin_accept_mb=0.70,
        elapsed_sec=1.0,
    )

    pt4 = sample_posterior_pt4(
        model_bstd, bundle, mode="tilt", aux_param=np.asarray(s0),
        bank_theta=np.asarray(th0), n_warmup=100, n_retained=100, m_rep=4, n_thin_thetas=64, eval_seed=12
    )
    assert pt4["thinned_theta_draws"].shape[0] == 64

    nrpt_q = evaluate_checkpoint_nrpt_budget(
        model_bstd, bundle, np.asarray(s0), np.asarray(th0), budget="quarter",
        n_warmup_override=100, n_retained_override=125, n_thin_thetas=64, eval_seed=13
    )
    assert np.isfinite(nrpt_q["gap_debiased"])
    assert nrpt_q["n_retained"] == 125

    pred_m = compute_full_predictive_metrics(model_bstd, pt4["thinned_theta_draws"], seed=14)
    assert math.isfinite(pred_m["test_nll"])
    assert 0.0 <= pred_m["hdr90_cov_comb"] <= 1.0
    assert pred_m["pit_amp"].shape == (model_bstd.n_amp_test,)

    sky_d = compute_aligned_sky_diagnostics(model_bstd, pt4["thinned_theta_draws"][:16])
    assert sky_d["mean_img_aligned"].shape == (GRID_N, GRID_N)
    assert math.isfinite(sky_d["d_ring_mean_aligned"])

    bench = benchmark_fwd_vs_vg(model_bstd, n_particles=16, n_iters=20)
    assert bench["c_vg"] > 0.0
