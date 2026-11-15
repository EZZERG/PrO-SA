"""Unit and mathematical verification tests for Sgr A* static RESOLVE PrO Follow-Up Suite (k=2304)."""

from __future__ import annotations

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.core import bank_log_mu_hat
from pro_efp.sgra.data import preprocess_sgra_097_lo_hops
from pro_efp.sgra.evaluator import (
    _run_nrpt_pass,
    build_symmetric_ring_ref,
    compute_direct_bank_metrics,
    compute_domain_diagnostics,
    compute_gaussian_mixture_crps,
    compute_rank_split_rhat_and_bulk_ess,
    estimate_log_z_bar_and_ss,
    fit_block_eigenspace_metric,
)
from pro_efp.sgra.kernels import (
    BlockPrecond,
    _from_eig_coords,
    _hybrid_inner_transitions,
    _omega_eig,
    _pcn_inner_transitions,
    _to_eig_coords,
    extract_s_bar_tail,
    get_compiled_chunk_runner,
    init_efp_state,
)
from pro_efp.sgra.model import DIM_K, GRID_N, SgrAResolveModel
from pro_efp.sgra.warmstart import WarmStartBundle, extract_seed_slice


@pytest.fixture(scope="module")
def dataset():
    return preprocess_sgra_097_lo_hops()


@pytest.fixture(scope="module")
def model(dataset):
    return SgrAResolveModel(dataset, lam=0.25 * float(dataset.n_train))


def _make_test_precond(model: SgrAResolveModel, theta: jnp.ndarray, s: jnp.ndarray) -> BlockPrecond:
    _, g0, _ = model.U_s_and_grad_batch(theta, s)
    q_low, lam_low, var_high = fit_block_eigenspace_metric(np.asarray(g0))
    omega_low = 1.0 / np.sqrt(1.0 + lam_low)
    omega_high = 1.0 / np.sqrt(1.0 + var_high)
    xi_sym = build_symmetric_ring_ref(model, np.asarray(theta[0]), damping=0.85)
    return BlockPrecond(
        q_low=jnp.asarray(q_low, dtype=jnp.float64),
        omega_low=jnp.asarray(omega_low, dtype=jnp.float64),
        omega_high=jnp.asarray(omega_high, dtype=jnp.float64),
        xi_sym=jnp.asarray(xi_sym, dtype=jnp.float64),
    )


def test_float64_and_analytical_loglik_ceiling(dataset, model):
    assert jnp.zeros(1).dtype == jnp.float64
    assert model.F_cat_train.dtype == jnp.float64
    assert model.F_cat_test.dtype == jnp.float64
    assert model.f_cat_train_bytes < 25 * 1024 * 1024

    assert dataset.n_scans == 42
    assert dataset.n_train == 398
    assert dataset.n_test == 80
    tr_scans = set(dataset.train_amp_scan.tolist()) | set(dataset.train_cp_scan.tolist())
    te_scans = set(dataset.test_amp_scan.tolist()) | set(dataset.test_cp_scan.tolist())
    assert len(tr_scans & te_scans) == 0

    xi = 0.25 * jax.random.normal(jax.random.PRNGKey(11), shape=(16, DIM_K), dtype=jnp.float64)
    ell = np.asarray(model.ell_train_batch(xi))
    ell_max = np.asarray(model.ell_train_analytical_max())
    assert ell_max.shape == (dataset.n_train,)
    assert np.all(ell <= ell_max[None, :] + 1e-12)


def test_hartley_orthogonality_and_spectrum_normalization(model):
    w = np.asarray(model.W_1d)
    assert w.shape == (GRID_N, GRID_N)
    np.testing.assert_allclose(w, w.T, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(w @ w, np.eye(GRID_N), atol=1e-13, rtol=1e-13)

    t_spec = np.asarray(model.T_spec)
    assert np.isclose(t_spec[0, 0], 0.6, atol=1e-14)
    non_dc_sq = np.sum(np.square(t_spec)) - t_spec[0, 0] ** 2
    np.testing.assert_allclose(non_dc_sq / float(DIM_K), 1.5 ** 2, rtol=1e-13)


def test_single_pass_gradient_and_n1_mfld_collapse_to_matched_bayes(model):
    k1, k2 = jax.random.split(jax.random.PRNGKey(42), 2)
    xi = 0.2 * jax.random.normal(k1, shape=(6, DIM_K), dtype=jnp.float64)
    ell0 = model.ell_train_batch(xi)
    s = bank_log_mu_hat(ell0)

    u_val, grad_u, ell_aux = model.U_s_and_grad_batch(xi, s)
    np.testing.assert_allclose(np.asarray(ell_aux), np.asarray(ell0), atol=1e-13, rtol=1e-13)

    v_dir = jax.random.normal(k2, shape=xi.shape, dtype=jnp.float64)
    v_dir = v_dir / jnp.linalg.norm(v_dir)
    eps_fd = 1e-6
    u_plus, _, _ = model.U_s_and_grad_batch(xi + eps_fd * v_dir, s)
    u_minus, _, _ = model.U_s_and_grad_batch(xi - eps_fd * v_dir, s)
    fd_dir = float(jnp.sum(u_plus - u_minus) / (2.0 * eps_fd))
    ad_dir = float(jnp.sum(grad_u * v_dir))
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-7, atol=1e-9)

    # Verify N = 1 MFLD drift gradient collapses identically to Matched-Bayes data-potential gradient!
    xi_single = xi[:1]
    beta_mb = float(model.lam) / float(model.n_train)
    _, grad_mb, _ = model.bayes_data_pot_and_grad_batch(xi_single, beta_mb)

    def _u_mfld_n1(x_b):
        ell_b = model.ell_train_batch(x_b)
        s_emp = jax.lax.stop_gradient(bank_log_mu_hat(ell_b))
        return -beta_mb * jnp.sum(jnp.exp(ell_b - s_emp[None, :]))

    grad_mfld_n1 = jax.grad(_u_mfld_n1)(xi_single)
    np.testing.assert_allclose(
        np.asarray(grad_mfld_n1), np.asarray(grad_mb), rtol=1e-12, atol=1e-12
    )


def test_m_block_isometry_and_symplectic_reversibility(model):
    k_x, k_v = jax.random.split(jax.random.PRNGKey(77))
    xi0 = 0.08 * jax.random.normal(k_x, shape=(16, DIM_K), dtype=jnp.float64)
    vu0 = jax.random.normal(k_v, shape=(16, DIM_K), dtype=jnp.float64)
    s = jnp.maximum(bank_log_mu_hat(model.ell_train_batch(xi0)), -6.0)
    precond = _make_test_precond(model, xi0, s)

    # 1. Exact orthogonal isometry: ||y||^2 == ||xi||^2 and O^T(O(xi)) == xi
    y0 = _to_eig_coords(xi0, precond.q_low)
    xi_roundtrip = _from_eig_coords(y0, precond.q_low)
    np.testing.assert_allclose(np.asarray(xi_roundtrip), np.asarray(xi0), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        np.sum(np.asarray(y0) ** 2, axis=1),
        np.sum(np.asarray(xi0) ** 2, axis=1),
        rtol=1e-13,
        atol=1e-13,
    )

    # 2. Zero-tilt conserves H_0 = 0.5 ||y||^2 + 0.5 ||vu||^2 to machine precision
    eps = jnp.float64(0.03)
    omega_y = _omega_eig(precond)
    cos_a = jnp.cos(omega_y * eps)[None, :]
    sin_a = jnp.sin(omega_y * eps)[None, :]
    y_rot = cos_a * y0 + sin_a * vu0
    vu_rot = -sin_a * y0 + cos_a * vu0
    h0 = 0.5 * jnp.sum(y0 * y0, axis=1) + 0.5 * jnp.sum(vu0 * vu0, axis=1)
    h1 = 0.5 * jnp.sum(y_rot * y_rot, axis=1) + 0.5 * jnp.sum(vu_rot * vu_rot, axis=1)
    np.testing.assert_allclose(np.asarray(h1), np.asarray(h0), rtol=1e-14, atol=1e-13)

    # 3. Full M_block Split-Prior HMC (L_lf = 2) time-reversibility
    kick = (0.5 * eps * omega_y)[None, :]

    def block_leapfrog_2(x_in, v_in):
        y_c = _to_eig_coords(x_in, precond.q_low)
        v_c = v_in
        _, g_c, _ = model.U_s_and_grad_batch(x_in, s)
        for _ in range(2):
            gy_c = _to_eig_coords(g_c, precond.q_low)
            v_h = v_c - kick * gy_c
            y_n = cos_a * y_c + sin_a * v_h
            v_r = -sin_a * y_c + cos_a * v_h
            x_n = _from_eig_coords(y_n, precond.q_low)
            _, g_n, _ = model.U_s_and_grad_batch(x_n, s)
            gy_n = _to_eig_coords(g_n, precond.q_low)
            v_c = v_r - kick * gy_n
            y_c, g_c = y_n, g_n
        return _from_eig_coords(y_c, precond.q_low), v_c

    xi_fwd, vu_fwd = block_leapfrog_2(xi0[:4], vu0[:4])
    xi_rev, vu_rev = block_leapfrog_2(xi_fwd, -vu_fwd)
    np.testing.assert_allclose(np.asarray(xi_rev), np.asarray(xi0[:4]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(vu_rev), np.asarray(-vu0[:4]), rtol=1e-10, atol=1e-10)


def test_pcn_90_10_mixture_leaves_standard_prior_invariant(dataset):
    # At lam = 0 (U_s == 0), Q_z == Pi == N(0, I_k), even when Pi_ref = N(xi_sym, I_k) is shifted!
    zero_model = SgrAResolveModel(dataset, lam=0.0)
    xi_sym = jnp.zeros(DIM_K, dtype=jnp.float64).at[:8].set(1.25)
    n_chains = 256
    # Start chains at shifted xi_sym; stationary distribution MUST relax back to mean 0, var 1!
    th = xi_sym[None, :] + jax.random.normal(
        jax.random.PRNGKey(303), shape=(n_chains, DIM_K), dtype=jnp.float64
    )
    ell = zero_model.ell_train_batch(th)
    s = jnp.zeros(dataset.n_train, dtype=jnp.float64)

    @jax.jit
    def _run_prior_pcn(th_in, ell_in):
        def body(carry, idx):
            tc, ec = carry
            tn, en, _ = _pcn_inner_transitions(
                jax.random.fold_in(jax.random.PRNGKey(909), idx),
                tc,
                ec,
                s,
                jnp.float64(0.30),
                xi_sym,
                4,
                zero_model,
                global_prob=0.25,
            )
            return (tn, en), None

        (th_f, _), _ = jax.lax.scan(body, (th_in, ell_in), jnp.arange(60))
        return th_f

    th_end = np.asarray(_run_prior_pcn(th, ell))
    mean_shifted_coords = np.mean(th_end[:, :8], axis=0)
    var_shifted_coords = np.var(th_end[:, :8], axis=0, ddof=1)
    assert np.max(np.abs(mean_shifted_coords)) < 0.22
    assert np.all((var_shifted_coords > 0.70) & (var_shifted_coords < 1.35))


def test_extract_seed_slice_and_domain_diagnostics(model):
    rng = np.random.default_rng(55)
    pool = 0.05 * rng.standard_normal((720, DIM_K))
    ell_pool = np.asarray(model.ell_train_batch(jnp.asarray(pool[:64])))
    ell_pool_full = np.repeat(ell_pool, 12, axis=0)[:720]
    xi_sym = build_symmetric_ring_ref(model, pool[0], damping=0.85)
    q_low = np.eye(473, dtype=np.float64)
    lam_low = np.ones(473, dtype=np.float64)
    var_high = np.ones(1831, dtype=np.float64)
    s0 = np.full(model.n_train, -2.0, dtype=np.float64)

    bundle = WarmStartBundle(
        lam=float(model.lam),
        beta_match=0.25,
        xi_map=pool[0],
        xi_sym=xi_sym,
        map_red_chi2=1.0,
        map_red_chi2_amp=1.0,
        map_red_chi2_cp=1.0,
        q_low=q_low,
        lam_low=lam_low,
        var_high=var_high,
        omega_low=1.0 / np.sqrt(1.0 + lam_low),
        omega_high=1.0 / np.sqrt(1.0 + var_high),
        theta_pool=pool,
        ell_pool=ell_pool_full,
        s_mb_pool=s0,
        s_ref_pool=s0,
        s0_pool=s0,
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

    # N = 1 slice
    th1_a, ell1_a, s1_a = extract_seed_slice(bundle, model, seed=2, N=1)
    th1_b, _, _ = extract_seed_slice(bundle, model, seed=2, N=1)
    assert th1_a.shape == (1, DIM_K)
    np.testing.assert_array_equal(np.asarray(th1_a), np.asarray(th1_b))
    np.testing.assert_array_equal(np.asarray(s1_a), s0)

    # N = 4 and N = 128 slices
    for n_test in (4, 16, 64, 128):
        th_n, ell_n, _ = extract_seed_slice(bundle, model, seed=2, N=n_test)
        assert th_n.shape == (n_test, DIM_K)
        assert ell_n.shape == (n_test, model.n_train)

    # Experiment 3 domain diagnostics smoke test
    dom = compute_domain_diagnostics(model, pool[:24], sky_draws_ring=pool[:16], eval_seed=99)
    assert dom["train_pred_chi2"] > 0.0 and np.isfinite(dom["train_pred_chi2"])
    assert 0.0 <= dom["train_cov90"] <= 1.0
    assert dom["test_pred_chi2"] > 0.0 and np.isfinite(dom["test_pred_chi2"])
    assert 0.0 <= dom["test_cov90"] <= 1.0
    assert 0.0 <= dom["ring_diam_mean"] <= 110.0
    assert dom["ring_diam_sd"] >= 0.0


def test_all_kernel_runners_and_tail_zavg_accumulation(model):
    n_p = 4
    theta_0 = 0.05 * jax.random.normal(jax.random.PRNGKey(9), shape=(n_p, DIM_K), dtype=jnp.float64)
    ell_0 = model.ell_train_batch(theta_0)
    s_0 = jnp.maximum(bank_log_mu_hat(ell_0), -2.0)
    precond = _make_test_precond(model, theta_0, s_0)

    methods_and_steps = [
        ("efp_phmc", 0.04),
        ("efp_pmala_r2", 0.05),
        ("efp_pmala_r1", 0.05),
        ("efp_pcn", 0.03),
        ("efp_sghmc", 0.02),
        ("efp_ula", 0.01),
        ("restarted_efp_phmc", 0.04),
        ("mfld", 0.02),
    ]
    for m_name, sp in methods_and_steps:
        # Start at step_t = 49_998 and run 4 steps (crossing 50_000 -> 50_002) to verify online tail accumulator!
        st0 = init_efp_state(theta_0, ell_0, s_0, seed=0)._replace(step_t=jnp.int64(49_998))
        runner = get_compiled_chunk_runner(
            model,
            method=m_name,
            n_particles=n_p,
            n_blocks=2,
            subblock_steps=2,
            c_batch=256,
        )
        st_end, diags = runner(
            st0,
            theta_0,
            precond,
            jnp.float64(sp),
            jnp.float64(2.0),
            jnp.float64(500.0),
            jnp.float64(0.01),
            jax.random.PRNGKey(100),
        )
        assert int(st_end.step_t) == 50_002
        assert int(st_end.z_acc_count) == 2
        s_bar = extract_s_bar_tail(st_end)
        assert s_bar.shape == (model.n_train,)
        assert np.all(np.isfinite(s_bar))
        assert bool(jnp.all(jnp.isfinite(st_end.theta)))
        assert bool(jnp.all(jnp.isfinite(diags["online_bank_train_nll"])))

    # Also smoke-check N = 1 EFP-pHMC and N = 1 MFLD
    for m_n1 in ("efp_phmc", "mfld"):
        st_n1 = init_efp_state(theta_0[:1], ell_0[:1], s_0, seed=0)
        run_n1 = get_compiled_chunk_runner(
            model, method=m_n1, n_particles=1, n_blocks=1, subblock_steps=3, c_batch=256
        )
        st_n1_end, _ = run_n1(
            st_n1,
            theta_0[:1],
            precond,
            jnp.float64(0.03),
            jnp.float64(2.0),
            jnp.float64(500.0),
            jnp.float64(0.01),
            jax.random.PRNGKey(202),
        )
        assert int(st_n1_end.step_t) == 3
        assert st_n1_end.theta.shape == (1, DIM_K)
        assert bool(jnp.all(jnp.isfinite(st_n1_end.s)))


def test_nrpt_bar_and_evaluator_smoke(dataset):
    model_q = SgrAResolveModel(dataset, lam=0.25 * float(dataset.n_train))
    rng = np.random.default_rng(2026)
    k_dim = DIM_K
    xi_map = 0.15 * rng.standard_normal(k_dim)
    sigma_ref_sq = rng.uniform(0.25, 1.0, size=k_dim)
    tau_ref = 1.0 / sigma_ref_sq
    half_log_sig2_sum = 0.5 * float(np.sum(np.log(sigma_ref_sq)))

    m_rep = 12
    betas = np.linspace(0.0, 1.0, m_rep + 1)
    n_r, n_c = 400, 8
    dpsi_draws = np.empty((n_r, n_c, m_rep + 1), dtype=np.float64)
    for m_i, b_val in enumerate(betas):
        tau_b = b_val + (1.0 - b_val) * tau_ref
        c_b = ((1.0 - b_val) * tau_ref * xi_map) / tau_b
        std_b = 1.0 / np.sqrt(tau_b)
        x_draws = c_b[None, None, :] + std_b[None, None, :] * rng.standard_normal(
            (n_r, n_c, k_dim)
        )
        diff_ref = x_draws - xi_map[None, None, :]
        dpsi_draws[:, :, m_i] = (
            -0.5 * np.sum(x_draws * x_draws, axis=2)
            + 0.5 * np.sum((diff_ref * diff_ref) * tau_ref[None, None, :], axis=2)
            + half_log_sig2_sum
        )

    log_z_bar, _ = estimate_log_z_bar_and_ss(dpsi_draws, betas)
    assert abs(log_z_bar) < 0.30

    iid_chains = rng.standard_normal((16, 500))
    rhat, ess = compute_rank_split_rhat_and_bulk_ess(iid_chains)
    assert 0.98 <= rhat <= 1.02
    assert ess > 5000.0

    crps_val = compute_gaussian_mixture_crps(
        np.ones((32, 10), dtype=np.float64),
        np.ones((10,), dtype=np.float64),
        np.full((10,), 0.1, dtype=np.float64),
    )
    expected_crps = 0.1 * (np.sqrt(2.0 / np.pi) - 1.0 / np.sqrt(np.pi))
    np.testing.assert_allclose(crps_val, expected_crps, rtol=1e-12)

    bank = 0.05 * rng.standard_normal((32, DIM_K))
    _, _, ell_b = model_q.bayes_data_pot_and_grad_batch(jnp.asarray(bank), 0.25)
    s_vec = np.maximum(np.asarray(bank_log_mu_hat(ell_b)), -12.0)
    raw_tilt = _run_nrpt_pass(
        model=model_q,
        xi_map=0.05 * rng.standard_normal(DIM_K),
        mode="tilt",
        aux_param=s_vec,
        bank_theta=bank,
        n_warmup=100,
        n_retained=100,
        m_rep=4,
        l_eval=4,
        eval_seed=123,
    )
    assert raw_tilt["psi_chains"].shape == (16, 100)
    assert np.isfinite(raw_tilt["log_z_bar"])
    bm = compute_direct_bank_metrics(model_q, bank[:16])
    assert np.isfinite(bm["bank_train_nll"])


def test_endpoint_nrpt_inflated_top8_ref_normalization_and_32_chains(dataset, model):
    rng = np.random.default_rng(31415)
    xi_map = 0.25 * rng.standard_normal(DIM_K)
    bank = 0.10 * rng.standard_normal((32, DIM_K))
    _, g_b, _ = model.bayes_data_pot_and_grad_batch(jnp.asarray(bank), 0.25)
    q_low, _, _ = fit_block_eigenspace_metric(np.asarray(g_b))
    u8_ref_low = q_low[:, -8:]

    # At beta_bayes = 0.0 (U == 0), pi_1 == N(0, I_k) is normalized -> exact log Z_1 == 0.0!
    # Any error in +8*log(1.5) = +3.2437 or tau8_m1 quadratic correction shifts log_z_bar by O(3) nats.
    raw_zero = _run_nrpt_pass(
        model=model,
        xi_map=xi_map,
        mode="bayes",
        aux_param=0.0,
        bank_theta=bank,
        n_warmup=200,
        n_retained=300,
        m_rep=8,
        l_eval=4,
        c_per_cohort=16,
        top8_ref_sd=1.5,
        u8_ref_low=u8_ref_low,
        eval_seed=4242,
    )
    assert raw_zero["n_chains"] == 32
    assert raw_zero["psi_chains"].shape == (32, 300)
    assert np.isclose(raw_zero["top8_ref_var"], 2.25)
    assert abs(raw_zero["log_z_bar"]) < 0.08
    assert abs(raw_zero["log_z_ss"]) < 0.12

    # Top rung (beta = 1) must relax from SD=1.5 back to standard N(0, I_8) along u8_ref_low
    from pro_efp.sgra.evaluator import IDX_LOW

    proj_top = raw_zero["retained_xi_pool"][:, IDX_LOW] @ u8_ref_low
    var_top = np.var(proj_top, axis=0, ddof=1)
    assert np.all((var_top > 0.65) & (var_top < 1.40))


def test_hybrid_r4_reversibility_and_n1_n4_chunk_runner(dataset, model):
    from pro_efp.sgra.evaluator import IDX_LOW

    # 1. Exact standard-prior invariance at lam = 0 across all 3 branches (pHMC + macro U_8 + Pi_ref)
    zero_model = SgrAResolveModel(dataset, lam=0.0)
    k_init = jax.random.PRNGKey(515)
    th_ref = 0.1 * jax.random.normal(k_init, shape=(16, DIM_K), dtype=jnp.float64)
    s_zero = jnp.zeros(dataset.n_train, dtype=jnp.float64)
    precond = _make_test_precond(model, th_ref, s_zero)
    u8_low = np.asarray(precond.q_low[:, -8:])

    # Shift xi_sym strongly along top-8 eigenvectors so any MH ratio bug biases mean/variance
    xi_sym_np = np.zeros(DIM_K, dtype=np.float64)
    xi_sym_np[IDX_LOW] = u8_low @ np.full(8, 1.35, dtype=np.float64)
    precond_shifted = precond._replace(xi_sym=jnp.asarray(xi_sym_np, dtype=jnp.float64))

    n_chains = 256
    th_start = precond_shifted.xi_sym[None, :] + jax.random.normal(
        jax.random.PRNGKey(616), shape=(n_chains, DIM_K), dtype=jnp.float64
    )
    ell_start = zero_model.ell_train_batch(th_start)

    @jax.jit
    def _run_prior_hybrid(th_in, ell_in):
        def body(carry, idx):
            tc, ec = carry
            tn, en, _ = _hybrid_inner_transitions(
                jax.random.fold_in(jax.random.PRNGKey(717), idx),
                tc,
                ec,
                s_zero,
                precond_shifted,
                jnp.float64(0.05),
                4,
                zero_model,
            )
            return (tn, en), None

        (th_f, _), _ = jax.lax.scan(body, (th_in, ell_in), jnp.arange(120))
        return th_f

    th_end = np.asarray(_run_prior_hybrid(th_start, ell_start))
    proj_end = th_end[:, IDX_LOW] @ u8_low
    assert np.max(np.abs(np.mean(proj_end, axis=0))) < 0.22
    var_proj = np.var(proj_end, axis=0, ddof=1)
    assert np.all((var_proj > 0.70) & (var_proj < 1.35))

    # 2. Verify N = 1 (lax.switch path) and N = 4 (batched path) + dynamic tail window on full model
    s_real = jnp.maximum(bank_log_mu_hat(model.ell_train_batch(th_ref[:4])), -3.5)
    for n_p in (1, 4):
        th0 = th_ref[:n_p]
        ell0 = model.ell_train_batch(th0)
        th_h, ell_h, acc_h = _hybrid_inner_transitions(
            jax.random.PRNGKey(818 + n_p),
            th0,
            ell0,
            s_real,
            precond,
            jnp.float64(0.04),
            4,
            model,
        )
        np.testing.assert_allclose(
            np.asarray(ell_h), np.asarray(model.ell_train_batch(th_h)), rtol=1e-13, atol=1e-13
        )
        assert float(acc_h) > 0.20

        st0 = init_efp_state(th0, ell0, s_real, seed=0)._replace(step_t=jnp.int64(249_998))
        runner = get_compiled_chunk_runner(
            model, method="efp_hybrid_r4", n_particles=n_p, n_blocks=2, subblock_steps=2
        )
        st_end, diags = runner(
            st0,
            th0,
            precond,
            jnp.float64(0.04),
            jnp.float64(2.0),
            jnp.float64(2000.0),
            jnp.float64(0.0),
            jax.random.PRNGKey(919 + n_p),
            jnp.int64(250_000),
            jnp.int64(500_000),
        )
        assert int(st_end.step_t) == 250_002
        assert int(st_end.z_acc_count) == 2
        assert np.all(np.isfinite(extract_s_bar_tail(st_end)))
        assert bool(jnp.all(jnp.isfinite(diags["online_bank_train_nll"])))
