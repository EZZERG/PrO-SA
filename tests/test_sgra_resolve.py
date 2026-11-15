"""Unit and mathematical verification tests for Sgr A* static RESOLVE PrO experiment (k=2304)."""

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
    compute_gaussian_mixture_crps,
    compute_rank_split_rhat_and_bulk_ess,
    estimate_log_z_bar_and_ss,
    fit_block_eigenspace_metric,
)
from pro_efp.sgra.kernels import (
    _meads_cross_fold_params,
    get_compiled_chunk_runner,
    init_efp_state,
)
from pro_efp.sgra.model import DIM_K, GRID_N, SgrAResolveModel


@pytest.fixture(scope="module")
def dataset():
    return preprocess_sgra_097_lo_hops()


@pytest.fixture(scope="module")
def model(dataset):
    return SgrAResolveModel(dataset)


def test_float64_and_l2_resident_fourier_matrix(dataset, model):
    assert jnp.zeros(1).dtype == jnp.float64
    assert model.F_cat_train.dtype == jnp.float64
    assert model.F_cat_test.dtype == jnp.float64
    assert model.f_cat_train_bytes < 25 * 1024 * 1024

    # Dataset scan-level structure & zero train/test scan leakage
    assert dataset.n_scans == 42
    assert dataset.n_train == 398
    assert dataset.n_test == 80
    tr_scans = set(dataset.train_amp_scan.tolist()) | set(dataset.train_cp_scan.tolist())
    te_scans = set(dataset.test_amp_scan.tolist()) | set(dataset.test_cp_scan.tolist())
    assert len(tr_scans & te_scans) == 0
    assert all((s % 5 == 3) for s in te_scans)
    assert all((s % 5 != 3) for s in tr_scans)


def test_hartley_orthogonality_and_spectrum_normalization(model):
    w = np.asarray(model.W_1d)
    assert w.shape == (GRID_N, GRID_N)
    np.testing.assert_allclose(w, w.T, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(w @ w, np.eye(GRID_N), atol=1e-13, rtol=1e-13)

    t_spec = np.asarray(model.T_spec)
    assert np.isclose(t_spec[0, 0], 0.6, atol=1e-14)
    non_dc_sq = np.sum(np.square(t_spec)) - t_spec[0, 0] ** 2
    np.testing.assert_allclose(non_dc_sq / float(DIM_K), 1.5 ** 2, rtol=1e-13)

    xi = jax.random.normal(jax.random.PRNGKey(0), shape=(4, DIM_K), dtype=jnp.float64)
    imgs = np.asarray(model.sky_images_batch(xi))
    assert imgs.shape == (4, GRID_N, GRID_N)
    assert np.all(np.isfinite(imgs)) and np.all(imgs > 0.0)


def test_single_pass_gradient_and_mfld_gibbs_identity(model):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 3)
    xi = 0.2 * jax.random.normal(k1, shape=(6, DIM_K), dtype=jnp.float64)
    ell0 = model.ell_train_batch(xi)
    s = bank_log_mu_hat(ell0)

    u_val, grad_u, ell_aux = model.U_s_and_grad_batch(xi, s)
    np.testing.assert_allclose(np.asarray(ell_aux), np.asarray(ell0), atol=1e-13, rtol=1e-13)

    # Central finite-difference directional derivative check in float64
    v_dir = jax.random.normal(k2, shape=xi.shape, dtype=jnp.float64)
    v_dir = v_dir / jnp.linalg.norm(v_dir)
    eps_fd = 1e-6
    u_plus, _, _ = model.U_s_and_grad_batch(xi + eps_fd * v_dir, s)
    u_minus, _, _ = model.U_s_and_grad_batch(xi - eps_fd * v_dir, s)
    fd_dir = float(jnp.sum(u_plus - u_minus) / (2.0 * eps_fd))
    ad_dir = float(jnp.sum(grad_u * v_dir))
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-7, atol=1e-9)

    # MATH_BLUEPRINT T2 identity: MFLD drift gradient == grad_{theta^(j)} U_N^data(theta)
    n_p = xi.shape[0]
    u_n_data_fn = lambda x_b: -(float(n_p) * model.lam / float(model.n_train)) * jnp.sum(
        bank_log_mu_hat(model.ell_train_batch(x_b))
    )
    grad_gibbs = jax.grad(u_n_data_fn)(xi)
    _, grad_tilt_at_s_emp, _ = model.U_s_and_grad_batch(xi, s)
    np.testing.assert_allclose(
        np.asarray(grad_gibbs), np.asarray(grad_tilt_at_s_emp), rtol=1e-12, atol=1e-12
    )

    # Exact algebraic unbiasedness of minibatch gradient over all cyclic shifts of size 256
    acc_mb = np.zeros_like(np.asarray(grad_u[:2]))
    idx_base = jnp.arange(model.n_train, dtype=jnp.int32)
    for shift in range(model.n_train):
        b_idx = jnp.roll(idx_base, shift)[:256]
        _, g_mb, _ = model.U_s_minibatch_and_grad_batch(xi[:2], s, b_idx)
        acc_mb += np.asarray(g_mb)
    mean_mb = acc_mb / float(model.n_train)
    np.testing.assert_allclose(mean_mb, np.asarray(grad_u[:2]), rtol=1e-12, atol=1e-11)


def test_split_hmc_symplectic_reversibility_and_zero_tilt_exactness(model):
    key = jax.random.PRNGKey(77)
    k_x, k_v, k_m = jax.random.split(key, 3)
    xi0 = 0.05 * jax.random.normal(k_x, shape=(4, DIM_K), dtype=jnp.float64)
    vu0 = jax.random.normal(k_v, shape=(4, DIM_K), dtype=jnp.float64)
    # Realistic preconditioner scale matching U_s gradients so 2 leapfrog steps stay in float64 range
    s = jnp.maximum(bank_log_mu_hat(model.ell_train_batch(xi0)), -12.0)
    _, g0_init, _ = model.U_s_and_grad_batch(xi0, s)
    m_diag = 1.0 + jnp.clip(jnp.mean(jnp.square(g0_init), axis=0), 0.0, 1000.0)
    omega = jax.lax.rsqrt(m_diag)
    eps = jnp.float64(0.005)

    # 1. Zero-tilt (lam = 0) conserves H = 0.5 ||xi||^2 + 0.5 ||vu||^2 to machine precision
    ang = omega[None, :] * eps
    cos_a, sin_a = jnp.cos(ang), jnp.sin(ang)
    xi_rot = cos_a * xi0 + sin_a * vu0
    vu_rot = -sin_a * xi0 + cos_a * vu0
    h0 = 0.5 * jnp.sum(xi0 * xi0, axis=1) + 0.5 * jnp.sum(vu0 * vu0, axis=1)
    h1 = 0.5 * jnp.sum(xi_rot * xi_rot, axis=1) + 0.5 * jnp.sum(vu_rot * vu_rot, axis=1)
    np.testing.assert_allclose(np.asarray(h1), np.asarray(h0), rtol=1e-14, atol=1e-13)

    # 2. Full Split-Prior HMC (L_lf = 2) time-reversibility: step forward, negate vu, step forward -> (xi0, -vu0)
    def leapfrog_2(x_in, v_in):
        _, g, _ = model.U_s_and_grad_batch(x_in, s)
        x_c, v_c, g_c = x_in, v_in, g
        for _ in range(2):
            v_h = v_c - 0.5 * eps * (omega[None, :] * g_c)
            x_n = cos_a * x_c + sin_a * v_h
            v_r = -sin_a * x_c + cos_a * v_h
            _, g_n, _ = model.U_s_and_grad_batch(x_n, s)
            v_c = v_r - 0.5 * eps * (omega[None, :] * g_n)
            x_c, g_c = x_n, g_n
        return x_c, v_c

    xi_fwd, vu_fwd = leapfrog_2(xi0, vu0)
    xi_rev, vu_rev = leapfrog_2(xi_fwd, -vu_fwd)
    np.testing.assert_allclose(np.asarray(xi_rev), np.asarray(xi0), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(vu_rev), np.asarray(-vu0), rtol=1e-11, atol=1e-12)


def test_meads_cross_fold_independence():
    rng = np.random.default_rng(123)
    pos_4 = jnp.asarray(rng.standard_normal((4, 4, 64)), dtype=jnp.float64)
    fg_4 = jnp.asarray(rng.standard_normal((4, 4, 64)), dtype=jnp.float64)
    oth = jnp.array([1, 2, 3], dtype=jnp.int32)

    s1, e1, r1 = _meads_cross_fold_params(
        pos_4[oth].reshape(12, 64), fg_4[oth].reshape(12, 64), jnp.int64(10)
    )
    # Perturb fold 0 arbitrarily and confirm fold 0's proposal params are bit-for-bit unchanged
    pos_4_pert = pos_4.at[0].set(1000.0 * pos_4[0] + 42.0)
    fg_4_pert = fg_4.at[0].set(-999.0 * fg_4[0])
    s2, e2, r2 = _meads_cross_fold_params(
        pos_4_pert[oth].reshape(12, 64), fg_4_pert[oth].reshape(12, 64), jnp.int64(10)
    )
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    np.testing.assert_array_equal(np.asarray(e1), np.asarray(e2))
    np.testing.assert_array_equal(np.asarray(r1), np.asarray(r2))


def test_nrpt_bar_exact_gaussian_normalization():
    # Exact bridge from Pi_ref = N(xi_map, diag(sigma_ref^2)) to Pi = N(0, I_k) at U_s == 0
    # True log(Z_1 / Z_0) == 0.0 because both Pi and Pi_ref are normalized densities!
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

    log_z_bar, log_z_ss = estimate_log_z_bar_and_ss(dpsi_draws, betas)
    assert abs(log_z_bar) < 0.30
    assert abs(log_z_ss) < 1.50

    # Also smoke-check Rhat/ESS and Gaussian-mixture CRPS
    iid_chains = rng.standard_normal((16, 500))
    rhat, ess = compute_rank_split_rhat_and_bulk_ess(iid_chains)
    assert 0.98 <= rhat <= 1.02
    assert ess > 5000.0

    crps_val = compute_gaussian_mixture_crps(
        np.ones((32, 10), dtype=np.float64),
        np.ones((10,), dtype=np.float64),
        np.full((10,), 0.1, dtype=np.float64),
    )
    # For N(y, sigma^2) evaluated at y, CRPS == sigma * (1/sqrt(pi)) * ... wait: E|X-y| - 0.5 E|X-X'|
    # = sigma * sqrt(2/pi) - 0.5 * (sqrt(2)*sigma * sqrt(2/pi)) = sigma * (sqrt(2/pi) - 1/sqrt(pi)) > 0
    expected_crps = 0.1 * (np.sqrt(2.0 / np.pi) - 1.0 / np.sqrt(np.pi))
    np.testing.assert_allclose(crps_val, expected_crps, rtol=1e-12)


def test_all_nine_kernel_runners_smoke(model):
    n_p = 16
    theta_0 = 0.05 * jax.random.normal(jax.random.PRNGKey(9), shape=(n_p, DIM_K), dtype=jnp.float64)
    ell_0 = model.ell_train_batch(theta_0)
    s_0 = jnp.maximum(bank_log_mu_hat(ell_0), -2.0)
    _, g0, _ = model.U_s_and_grad_batch(theta_0, s_0)
    m_diag = 1.0 + jnp.clip(jnp.mean(jnp.square(g0), axis=0), 0.0, 1000.0)
    omega = jax.lax.rsqrt(m_diag)

    methods_and_steps = [
        ("efp_phmc", 0.04),
        ("efp_pmala_r2", 0.05),
        ("efp_pmala_r1", 0.05),
        ("efp_ghmc_meads", 0.04),
        ("efp_pcn", 0.03),
        ("efp_sghmc", 0.02),
        ("efp_ula", 0.01),
        ("restarted_efp_phmc", 0.04),
        ("mfld", 0.02),
    ]
    for m_name, sp in methods_and_steps:
        st0 = init_efp_state(theta_0, ell_0, s_0, seed=0)
        runner = get_compiled_chunk_runner(
            model,
            method=m_name,
            n_particles=n_p,
            n_blocks=2,
            subblock_steps=5,
            c_batch=256,
        )
        st_end, diags = runner(
            st0,
            theta_0,
            omega,
            jnp.float64(sp),
            jnp.float64(2.0),
            jnp.float64(500.0),
            jnp.float64(0.01),
            jax.random.PRNGKey(100),
        )
        assert int(st_end.step_t) == 10
        assert st_end.theta.dtype == jnp.float64
        assert st_end.s.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(st_end.theta)))
        assert bool(jnp.all(jnp.isfinite(st_end.s)))
        assert bool(jnp.all(jnp.isfinite(diags["online_bank_train_nll"])))


def test_block_eigenspace_nrpt_and_symmetric_ref_smoke(dataset):
    model_q = SgrAResolveModel(dataset, lam=0.25 * float(dataset.n_train))
    rng = np.random.default_rng(7)
    xi_map = 0.05 * rng.standard_normal(DIM_K)
    xi_sym = build_symmetric_ring_ref(model_q, xi_map, damping=0.85)
    assert xi_sym.shape == (DIM_K,)
    assert np.all(np.isfinite(xi_sym))

    bank = 0.05 * rng.standard_normal((32, DIM_K))
    _, g_b, ell_b = model_q.bayes_data_pot_and_grad_batch(jnp.asarray(bank), 0.25)
    q_low, lam_low, var_high = fit_block_eigenspace_metric(np.asarray(g_b))
    assert q_low.shape == (473, 473)
    np.testing.assert_allclose(q_low.T @ q_low, np.eye(473), atol=1e-12)
    assert lam_low.shape == (473,) and np.all(lam_low >= 0.0)
    assert var_high.shape == (1831,) and np.all(var_high >= 0.0)

    bm = compute_direct_bank_metrics(model_q, bank[:16])
    assert np.isfinite(bm["bank_train_nll"]) and np.isfinite(bm["bank_test_nll"])

    s_vec = np.maximum(np.asarray(bank_log_mu_hat(ell_b)), -12.0)
    raw_tilt = _run_nrpt_pass(
        model=model_q,
        xi_map=xi_map,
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
    assert raw_tilt["retained_xi_pool"].shape == (16, DIM_K)
    assert np.isfinite(raw_tilt["log_z_bar"])
    assert 0.0 <= raw_tilt["min_swap_accept"] <= 1.0
