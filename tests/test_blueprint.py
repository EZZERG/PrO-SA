"""Mandatory test suite T1–T15 (MATH_BLUEPRINT.md §10)."""

from __future__ import annotations

import math
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from pro_efp.calibration_models import (
    gaussian_control_stability_bound,
    gaussian_control_wgf_stationary_var,
    nig_exact_closed_forms,
    run_gaussian_control_deterministic,
    run_nig_efp_hold_refresh,
    simulate_gaussian_control_stochastic,
)
from pro_efp.core import (
    bank_log_mu_hat,
    bregman_div_from_log,
    energy_and_grad_U_N,
    grad_log_q_tilde_from_log_phi,
    log_eta,
    log_q_tilde_and_grad,
    recursion_update_log_z,
)
from pro_efp.data import (
    get_exp1_dataset,
    get_exp2_gaussian_dataset,
    get_exp2_logistic_dataset,
    get_exp3_dataset,
)
from pro_efp.kernels import (
    blocked_gibbs_sweep,
    efp_mala_mixture_step_single,
    ghmc_step_single,
    hmc_theta_N_step,
    hold_refresh_step_1d_single,
    init_dual_averaging,
    jump_step_single,
    leapfrog_integrate_tilt,
    mala_step_single,
    poisson_gibbs_step_single,
    ula_step_from_cached_grad,
)
from pro_efp.metrics import (
    bregman_div_from_log_np,
    exp1_evaluate_tilt_metrics,
    validate_w1_ks_gaussian,
)
from pro_efp.methods import init_bank_and_z0, make_mc2026_scan_fn, make_recursion_scan_fn, make_seed_keys
from pro_efp.models import (
    GaussianLocation1D,
    GaussianRegressionModel,
    LearnableVarianceModel,
    LogisticRegressionModel,
)
from pro_efp.reference import build_or_load_exp1_reference, build_piecewise_simpson_1d, simpson_weights_1d


def _central_diff_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x, dtype=np.float64)
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx.flat[i] = eps
        f_plus = float(np.asarray(f(jnp.asarray(x + dx))))
        f_minus = float(np.asarray(f(jnp.asarray(x - dx))))
        grad.flat[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(float(np.max(np.abs(b))), 1e-12)
    return float(np.max(np.abs(a - b)) / denom)


def _batch_means_se(x: np.ndarray, num_batches: int = 25) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = (x.shape[0] // num_batches) * num_batches
    batches = x[:n].reshape(num_batches, -1)
    b_means = np.mean(batches, axis=1)
    return float(np.std(b_means, ddof=1) / math.sqrt(float(num_batches)))


# ===========================================================================
# FAST TIER (default; seconds)
# ===========================================================================

def test_t1_finite_differences():
    """T1: Finite-difference check of grad log pi, grad log Phi_i, grad log q_tilde_z
    for every model of Section 6 (including Exp. 3 at s = log 10^{-6} and s = log 10^2)
    and of grad_{theta^(j)} U_N (< 10^{-6} relative).
    """
    rng = np.random.Generator(np.random.PCG64(101))

    # 1. Exp 1 model
    ds1 = get_exp1_dataset("separated", seed=0)
    m1 = GaussianLocation1D(ds1["x"], float(ds1["s0"]), float(ds1["tau"]), float(ds1["lam"]))
    # 2. Exp 2 Gaussian d=2 and d=8
    ds2g = get_exp2_gaussian_dataset(d=2, seed=0)
    m2g = GaussianRegressionModel(ds2g["X"], ds2g["y"], float(ds2g["sigma"]), float(ds2g["tau"]), float(ds2g["lam"]))
    # 3. Exp 2 Logistic d=64
    ds2l = get_exp2_logistic_dataset(d=64, seed=0)
    m2l = LogisticRegressionModel(ds2l["X"], ds2l["y"], float(ds2l["tau"]), float(ds2l["lam"]))
    # 4. Exp 3 Learnable variance
    ds3 = get_exp3_dataset(seed=0)
    m3 = LearnableVarianceModel(ds3["y"], b_v=0.004, a_v=float(ds3["a_v"]), tau_nu=float(ds3["tau_nu"]), lam=float(ds3["lam"]))

    test_cases = [
        (m1, np.array([0.85], dtype=np.float64), 1e-6),
        (m2g, np.array([0.6, -1.1], dtype=np.float64), 1e-6),
        (m2l, rng.normal(scale=0.5, size=64).astype(np.float64), 1e-6),
        (m3, np.array([-0.4, 0.2], dtype=np.float64), 1e-6),
        (m3, np.array([float(ds3["y"][12]) + 5e-4, math.log(1e-6)], dtype=np.float64), 1e-8),
        (m3, np.array([-0.8, math.log(1e2)], dtype=np.float64), 1e-6),
    ]

    for model, th_np, fd_eps in test_cases:
        th = jnp.asarray(th_np, dtype=jnp.float64)
        _, g_pi = model.log_prior_and_grad(th)
        fd_pi = _central_diff_grad(model.log_prior, th_np, eps=fd_eps)
        assert _rel_err(g_pi, fd_pi) < 1e-6

        lp, g_phi = model.log_phi_and_grad(th)
        for i in [0, model.n // 2, model.n - 1]:
            fd_phi_i = _central_diff_grad(lambda t, idx=i: model.log_phi(t)[idx], th_np, eps=fd_eps)
            assert _rel_err(g_phi[i], fd_phi_i) < 1e-6

        # Use realistic log_z so exp(log_phi - log_z) is well-scaled
        log_z = jnp.asarray(np.maximum(np.asarray(lp), -5.0) + rng.uniform(-0.2, 0.2, size=model.n), dtype=jnp.float64)
        _, g_q, _ = log_q_tilde_and_grad(th, log_z, model)
        fd_q = _central_diff_grad(lambda t: log_q_tilde_and_grad(t, log_z, model)[0], th_np, eps=fd_eps)
        assert _rel_err(g_q, fd_q) < 1e-6

        # Check grad U_N on a random bank of N = 4
        bank_np = rng.normal(scale=0.5, size=(4, model.d)).astype(np.float64)
        bank_np[0] = th_np
        U_val, gU_val, _, _ = energy_and_grad_U_N(jnp.asarray(bank_np), model)
        fd_U = _central_diff_grad(lambda b: energy_and_grad_U_N(b, model)[0], bank_np, eps=fd_eps)
        assert _rel_err(gU_val, fd_U) < 1e-6


def test_t2_drift_identity():
    """T2: WGF leave-in drift == -grad_{theta^(j)} U_N(theta) at random banks (< 10^{-12} relative)."""
    rng = np.random.Generator(np.random.PCG64(202))
    ds1 = get_exp1_dataset("separated", seed=0)
    m1 = GaussianLocation1D(ds1["x"], float(ds1["s0"]))
    ds2 = get_exp2_gaussian_dataset(d=2, seed=0)
    m2 = GaussianRegressionModel(ds2["X"], ds2["y"])
    ds3 = get_exp3_dataset(seed=0)
    m3 = LearnableVarianceModel(ds3["y"], b_v=0.04)

    for model in (m1, m2, m3):
        for N in (1, 4, 8):
            bank = jnp.asarray(rng.normal(scale=1.2, size=(N, model.d)), dtype=jnp.float64)
            _, grad_U, lp_bank, log_mu = energy_and_grad_U_N(bank, model)
            # Compute WGF leave-in drift directly from eq. (WGF):
            # nabla log pi(theta^(j)) + (lam / n) sum_i nabla_theta Phi_i(theta^(j)) / hat_mu_i
            _, glp_bank = jax.vmap(model.log_prior_and_grad)(bank)
            _, glphi_bank = jax.vmap(model.log_phi_and_grad)(bank)
            wgf_drift = jax.vmap(
                lambda gp, lp, glp: grad_log_q_tilde_from_log_phi(gp, lp, glp, log_mu, model.lam)
            )(glp_bank, lp_bank, glphi_bank)
            assert _rel_err(wgf_drift, -grad_U) < 1e-12


def test_t3_shared_noise_identity():
    """T3: Shared-noise identity: EFP-ULA with alpha_t == 1 and z_0 = hat_mu(theta_0)
    reproduces the WGF path (same xi) to < 10^{-12} relative for 1000 steps.
    """
    ds = get_exp1_dataset("smooth", seed=0)
    model = GaussianLocation1D(ds["x"], float(ds["s0"]))
    N = 4
    T = 1000
    h = 2.0 ** -6

    k_bank, k_z0, k_loop = make_seed_keys(1, 0)
    theta_0, log_phi_0, log_z_0, _ = init_bank_and_z0(
        k_bank, k_z0, N, model, init_mode="prior", z0_mode="bank"
    )

    efp_ula_fn = make_recursion_scan_fn(
        model=model, N=N, T=T, kernel_type="ula", gain_type="constant", const_alpha=1.0, ula_h=h
    )
    wgf_fn = make_recursion_scan_fn(
        model=model, N=N, T=T, kernel_type="ula", gain_type="wgf", ula_h=h
    )

    out_efp = efp_ula_fn(theta_0, log_phi_0, log_z_0, k_loop, 0)
    out_wgf = wgf_fn(theta_0, log_phi_0, log_z_0, k_loop, 0)

    th_efp = np.asarray(out_efp["theta_hist"])
    th_wgf = np.asarray(out_wgf["theta_hist"])
    assert _rel_err(th_efp, th_wgf) < 1e-12
    assert np.array_equal(th_efp, th_wgf)


def test_t4b_fixed_point_self_consistency():
    """T4b: Fixed-point self-consistency of each reference z* in a code path separate from the solver
    (<= 10^{-12} relative) across all three dataset seeds (0, 1, 2).
    """
    for seed in (0, 1, 2):
        for target in ("smooth", "separated"):
            ds = get_exp1_dataset(target, seed=seed)
            ref = build_or_load_exp1_reference(target, seed=seed)
            z_star = np.asarray(ref["z_star"], dtype=np.float64)
            grid = np.asarray(ref["grid"], dtype=np.float64)
            w = np.asarray(ref["w"], dtype=np.float64)
            x = np.asarray(ds["x"], dtype=np.float64)
            s0 = float(ds["s0"])
            tau = float(ds["tau"])
            lam = float(ds["lam"])
            n = x.shape[0]

            # Independent code path from scratch:
            log_pi = -0.5 * (grid ** 2) / (tau ** 2) - 0.5 * math.log(2.0 * math.pi * (tau ** 2))
            log_Phi = -0.5 * ((grid[:, None] - x[None, :]) ** 2) / (s0 ** 2) - 0.5 * math.log(
                2.0 * math.pi * (s0 ** 2)
            )
            Phi = np.exp(log_Phi)
            log_q_tilde = log_pi + (lam / float(n)) * np.sum(Phi / z_star[None, :], axis=1)
            log_Z = float(logsumexp(np.log(w) + log_q_tilde))
            q_star = np.exp(log_q_tilde - log_Z)
            mu_z_star = np.sum((w * q_star)[:, None] * Phi, axis=0)
            rel_res = float(np.max(np.abs(z_star - mu_z_star)) / np.max(np.abs(z_star)))
            assert rel_res <= 1e-12

    from scipy.special import gammaln
    from pro_efp.reference import build_or_load_exp3_reference, simpson_weights_1d

    for seed in (0, 1, 2):
        ds3 = get_exp3_dataset(seed=seed)
        y3 = np.asarray(ds3["y"], dtype=np.float64)
        lam3 = float(ds3["lam"])
        tau_nu = float(ds3["tau_nu"])
        a_v = float(ds3["a_v"])
        n3 = y3.shape[0]
        for b_v in (0.04, 0.004):
            ref3 = build_or_load_exp3_reference(b_v=b_v, seed=seed)
            z_star3 = np.asarray(ref3["z_star"], dtype=np.float64)
            s_grid, w_s = simpson_weights_1d(math.log(1e-7), math.log(1e2), 181)
            nu_l, s_l, w_l = [], [], []
            for s_val, ws_val in zip(s_grid, w_s):
                sig = math.exp(0.5 * float(s_val))
                radii = np.full_like(y3, 12.0 * sig)
                spacings = np.full_like(y3, sig / 12.0)
                gl, wl = build_piecewise_simpson_1d(-14.0, 0.0, 0.1, y3, radii, spacings)
                gr, wr = build_piecewise_simpson_1d(0.0, 14.0, 0.1, y3, radii, spacings)
                g_row = np.concatenate([gl, gr[1:]])
                w_row = np.concatenate([wl[:-1], [wl[-1] + wr[0]], wr[1:]])
                nu_l.append(g_row)
                s_l.append(np.full_like(g_row, s_val))
                w_l.append(ws_val * w_row)
            nu_all = np.concatenate(nu_l)
            s_all = np.concatenate(s_l)
            w_all = np.concatenate(w_l)
            v_all = np.exp(s_all)
            log_pi3 = (
                -0.5 * math.log(2.0 * math.pi * (tau_nu ** 2))
                - 0.5 * (nu_all ** 2) / (tau_nu ** 2)
                + a_v * math.log(b_v)
                - float(gammaln(a_v))
                - a_v * s_all
                - b_v / v_all
            )
            Phi3 = np.exp(
                -0.5 * math.log(2.0 * math.pi)
                - 0.5 * s_all[:, None]
                - 0.5 * ((y3[None, :] - nu_all[:, None]) ** 2) / v_all[:, None]
            )
            log_q_t3 = log_pi3 + (lam3 / float(n3)) * np.sum(Phi3 / z_star3[None, :], axis=1)
            log_Z3 = float(logsumexp(np.log(w_all) + log_q_t3))
            q_star3 = np.exp(log_q_t3 - log_Z3)
            mu_z_star3 = np.sum((w_all * q_star3)[:, None] * Phi3, axis=0)
            rel_res3 = float(np.max(np.abs(z_star3 - mu_z_star3)) / np.max(np.abs(z_star3)))
            assert rel_res3 <= 1e-12

    from pro_efp.reference import build_or_load_exp2_d2_reference, exp2_d2_rotation_matrix

    for seed in (0, 1, 2):
        ds2 = get_exp2_gaussian_dataset(d=2, seed=seed)
        ref2 = build_or_load_exp2_d2_reference(seed=seed)
        z_star2 = np.asarray(ref2["z_star"], dtype=np.float64)
        u_grid2 = np.asarray(ref2["u_grid"], dtype=np.float64)
        w2 = np.asarray(ref2["w1"], dtype=np.float64)
        R2 = exp2_d2_rotation_matrix()
        X_rot2 = np.asarray(ds2["X"], dtype=np.float64) @ R2
        y2 = np.asarray(ds2["y"], dtype=np.float64)
        sig2_val = float(ds2["sigma"]) ** 2
        tau2_val = float(ds2["tau"]) ** 2
        lam2 = float(ds2["lam"])
        n2 = y2.shape[0]

        # Independent code path from scratch on the 2101x2101 grid in row blocks
        eta2_star = jnp.asarray((lam2 / float(n2)) * (1.0 / z_star2), dtype=jnp.float64)
        Xr_j = jnp.asarray(X_rot2, dtype=jnp.float64)
        y2_j = jnp.asarray(y2, dtype=jnp.float64)
        u2_j = jnp.asarray(u_grid2, dtype=jnp.float64)
        lw2_j = jnp.asarray(np.log(w2), dtype=jnp.float64)
        c_phi2 = -0.5 * math.log(2.0 * math.pi * sig2_val)
        c_pri2 = -math.log(2.0 * math.pi * tau2_val)

        @jax.jit
        def _independent_exp2_check(Xr_in, y_in, eta_in):
            u1_blocks = jnp.pad(u2_j, (0, 6), constant_values=0.0).reshape(7, 301)
            lw1_blocks = jnp.pad(lw2_j, (0, 6), constant_values=-jnp.inf).reshape(7, 301)

            def lse_step(acc, inp):
                u1_b, lw1_b = inp
                pred = u1_b[:, None, None] * Xr_in[None, :, 0] + u2_j[None, :, None] * Xr_in[None, :, 1]
                phi = jnp.exp(c_phi2 - 0.5 * ((y_in[None, None, :] - pred) ** 2) / sig2_val)
                lpri = c_pri2 - 0.5 * (u1_b[:, None] ** 2 + u2_j[None, :] ** 2) / tau2_val
                ell = lpri + jnp.einsum("ijk,k->ij", phi, eta_in)
                lw = lw1_b[:, None] + lw2_j[None, :]
                return jnp.logaddexp(acc, jax.nn.logsumexp(lw + ell)), None

            lse2, _ = jax.lax.scan(lse_step, jnp.array(-jnp.inf, dtype=jnp.float64), (u1_blocks, lw1_blocks))

            def mu_step(mu_acc, inp):
                u1_b, lw1_b = inp
                pred = u1_b[:, None, None] * Xr_in[None, :, 0] + u2_j[None, :, None] * Xr_in[None, :, 1]
                phi = jnp.exp(c_phi2 - 0.5 * ((y_in[None, None, :] - pred) ** 2) / sig2_val)
                lpri = c_pri2 - 0.5 * (u1_b[:, None] ** 2 + u2_j[None, :] ** 2) / tau2_val
                ell = lpri + jnp.einsum("ijk,k->ij", phi, eta_in)
                wq = jnp.exp(lw1_b[:, None] + lw2_j[None, :] + ell - lse2)
                return mu_acc + jnp.einsum("ij,ijk->k", wq, phi), None

            mu2, _ = jax.lax.scan(mu_step, jnp.zeros(n2, dtype=jnp.float64), (u1_blocks, lw1_blocks))
            return mu2

        mu_z_star2 = np.asarray(_independent_exp2_check(Xr_j, y2_j, eta2_star), dtype=np.float64)
        rel_res2 = float(np.max(np.abs(z_star2 - mu_z_star2)) / np.max(np.abs(z_star2)))
        assert rel_res2 <= 1e-12


def test_t5_gap_identities():
    """T5: Gap identities on the Exp. 1 grid at 50 random z (log-uniform within a factor 10 of z*):
    (G-dec) holds to 10^{-10} relative, S(z) <= G(z), and G(z*) == 0.
    """
    rng = np.random.Generator(np.random.PCG64(505))
    for target in ("smooth", "separated"):
        ds = get_exp1_dataset(target, seed=0)
        ref = build_or_load_exp1_reference(target, seed=0)
        log_z_star = ref["log_z_star"]

        # Check at z = z*
        m_star = exp1_evaluate_tilt_metrics(log_z_star, ref, ds)
        assert abs(m_star["G"]) < 1e-12
        assert abs(m_star["S"]) < 1e-12

        # Check at 50 random z log-uniform within factor 10 of z*
        for _ in range(50):
            perturb = rng.uniform(-math.log(10.0), math.log(10.0), size=log_z_star.shape)
            log_z = log_z_star + perturb
            m = exp1_evaluate_tilt_metrics(log_z, ref, ds)
            assert m["g_dec_rel_err"] < 1e-10
            assert m["S"] <= m["G"] * (1.0 + 1e-12)
            assert m["kl_fwd"] <= m["G"] * (1.0 + 1e-12)
            assert m["kl_rev"] <= m["G"] * (1.0 + 1e-12)
            assert m["J_gap"] <= m["G"] * (1.0 + 1e-12)


def test_t7_ghmc_reversibility():
    """T7: GHMC reversibility: with the momentum flip, the leapfrog map composed with negation
    is an involution to 10^{-12}, and energy error scales as O(eps^2).
    """
    ds = get_exp3_dataset(seed=0)
    model = LearnableVarianceModel(ds["y"], b_v=0.04)
    theta_0 = jnp.array([-0.5, -1.2], dtype=jnp.float64)
    p_0 = jnp.array([0.4, -0.7], dtype=jnp.float64)
    log_z = model.log_phi(theta_0)
    L_f = 5

    log_q_0, grad_0, _ = log_q_tilde_and_grad(theta_0, log_z, model)
    H_0 = -log_q_0 + 0.5 * jnp.sum((p_0 * p_0) * model.P_diag)

    eps_small = jnp.float64(0.02)
    th_1, p_1, grad_1, log_q_1, _ = leapfrog_integrate_tilt(
        theta_0, p_0, grad_0, log_z, eps_small, L_f, model
    )
    # Negate momentum and apply leapfrog again
    th_back, p_back_neg, _, _, _ = leapfrog_integrate_tilt(
        th_1, -p_1, grad_1, log_z, eps_small, L_f, model
    )
    p_back = -p_back_neg

    assert _rel_err(th_back, theta_0) < 1e-12
    assert _rel_err(p_back, p_0) < 1e-12

    # Check O(eps^2) global energy error scaling at fixed physical trajectory time tau = L_f * eps
    eps_a = jnp.float64(2e-3)
    eps_b = jnp.float64(1e-3)
    _, p_a, _, lq_a, _ = leapfrog_integrate_tilt(theta_0, p_0, grad_0, log_z, eps_a, 5, model)
    _, p_b, _, lq_b, _ = leapfrog_integrate_tilt(theta_0, p_0, grad_0, log_z, eps_b, 10, model)
    H_a = -lq_a + 0.5 * jnp.sum((p_a * p_a) * model.P_diag)
    H_b = -lq_b + 0.5 * jnp.sum((p_b * p_b) * model.P_diag)
    err_a = float(jnp.abs(H_a - H_0))
    err_b = float(jnp.abs(H_b - H_0))
    ratio = err_a / err_b
    assert 3.9 <= ratio <= 4.1


def test_t8_independence_proposal_normalization():
    """T8: int g = 1 numerically (grid) for each experiment; g evaluated in the same coordinates
    and reference measure as q_tilde_z (including Exp. 3 Jacobian) to 10^{-8}.
    """
    # Exp 1
    ds1 = get_exp1_dataset("separated", seed=0)
    m1 = GaussianLocation1D(ds1["x"], float(ds1["s0"]))
    grid1, w1 = simpson_weights_1d(-25.0, 25.0, 4001)
    log_g1 = np.asarray(jax.vmap(m1.log_g)(jnp.asarray(grid1)[:, None]))
    int_g1 = float(np.sum(w1 * np.exp(log_g1)))
    assert abs(int_g1 - 1.0) < 1e-8

    # Exp 2 (d = 2)
    ds2 = get_exp2_gaussian_dataset(d=2, seed=0)
    m2 = GaussianRegressionModel(ds2["X"], ds2["y"])
    g2, w2 = simpson_weights_1d(-24.0, 24.0, 401)
    G1, G2 = np.meshgrid(g2, g2, indexing="ij")
    pts2 = jnp.asarray(np.column_stack([G1.ravel(), G2.ravel()]))
    log_g2 = np.asarray(jax.vmap(m2.log_g)(pts2)).reshape(401, 401)
    int_g2 = float(np.sum((w2[:, None] * w2[None, :]) * np.exp(log_g2)))
    assert abs(int_g2 - 1.0) < 1e-8

    # Exp 3 (d = 2, with Jacobian in (nu, s)):
    # Piecewise-Simpson grid in nu with refined segments +/- 12 varsigma_i around every observation y_i
    ds3 = get_exp3_dataset(seed=0)
    m3 = LearnableVarianceModel(ds3["y"], b_v=0.04)
    y_np = np.asarray(ds3["y"], dtype=np.float64)
    vs_np = np.asarray(m3.varsigma, dtype=np.float64)
    g_nu, w_nu = build_piecewise_simpson_1d(
        a=-18.0,
        b=18.0,
        base_spacing=0.05,
        centers=y_np,
        radii=12.0 * vs_np,
        fine_spacings=vs_np / 12.0,
    )
    g_s, w_s = simpson_weights_1d(-24.0, 12.0, 801)
    GN, GS = np.meshgrid(g_nu, g_s, indexing="ij")
    pts3 = jnp.asarray(np.column_stack([GN.ravel(), GS.ravel()]))
    log_g3 = np.asarray(jax.vmap(m3.log_g)(pts3)).reshape(g_nu.size, g_s.size)
    int_g3 = float(np.sum((w_nu[:, None] * w_s[None, :]) * np.exp(log_g3)))
    assert abs(int_g3 - 1.0) < 1e-8


def test_t9_multinomial_and_poisson_augmentation_toy():
    """T9: On a 3-point toy Theta with N=2, enumerate q_{n,N} and exact tilt Q_z exactly
    and verify the blocked-Gibbs chain's empirical law and the Poisson-Gibbs chain's law
    within 3 s.e.
    """
    # 3-point discrete parameter space Theta = {0, 1, 2}, n = 2 observations, N = 2, alpha = 2
    prior = np.array([0.25, 0.45, 0.30], dtype=np.float64)
    Phi = np.array(
        [
            [0.8, 0.2],
            [0.4, 0.5],
            [0.1, 0.9],
        ],
        dtype=np.float64,
    )  # shape (3, 2)
    alpha = 2
    n = 2
    N = 2
    lam = float(alpha * n) / float(N)  # lam = 2.0

    # 1. Exact enumeration of q_{n,2}(theta_1, theta_2) on {0,1,2}^2
    joint = np.zeros((3, 3), dtype=np.float64)
    for j1 in range(3):
        for j2 in range(3):
            mu_hat = 0.5 * (Phi[j1] + Phi[j2])
            joint[j1, j2] = prior[j1] * prior[j2] * np.prod(mu_hat ** alpha)
    joint /= np.sum(joint)
    exact_marginal_gibbs = np.sum(joint, axis=1)

    # Run blocked Gibbs on the 3-point space
    log_Phi_jnp = jnp.log(jnp.asarray(Phi))
    log_prior_jnp = jnp.log(jnp.asarray(prior))

    from functools import partial

    @partial(jax.jit, static_argnums=(1,))
    def run_toy_blocked_gibbs(key, steps):
        def body(th_pair, t):
            sk = jax.random.fold_in(key, t)
            k_c, k1, k2 = jax.random.split(sk, 3)
            lp_bank = log_Phi_jnp[th_pair]  # (2, 2)
            from pro_efp.kernels import sample_multinomial_counts_scatter
            counts = sample_multinomial_counts_scatter(k_c, lp_bank, alpha=alpha)  # (2, 2)

            def draw_theta(k_p, c_vec):
                # log pi(theta) + sum_i c_i log Phi_i(theta)
                logits = log_prior_jnp + jnp.sum(log_Phi_jnp * c_vec[None, :], axis=1)
                return jax.random.categorical(k_p, logits)

            th1 = draw_theta(k1, counts[:, 0])
            th2 = draw_theta(k2, counts[:, 1])
            next_pair = jnp.array([th1, th2], dtype=jnp.int64)
            return next_pair, next_pair

        init_pair = jnp.array([0, 1], dtype=jnp.int64)
        _, hist = jax.lax.scan(body, init_pair, jnp.arange(steps, dtype=jnp.int64))
        return hist

    hist_bg = np.asarray(run_toy_blocked_gibbs(jax.random.PRNGKey(901), 20000))[2000:]
    for state_k in range(3):
        ind = (hist_bg[:, 0] == state_k).astype(np.float64)
        emp = float(np.mean(ind))
        se = _batch_means_se(ind)
        assert abs(emp - exact_marginal_gibbs[state_k]) <= 3.0 * max(se, 1e-3)

    # 2. Exact tilt Q_z on the 3-point space vs Poisson-Gibbs chain
    z_toy = np.array([0.35, 0.55], dtype=np.float64)
    eta_toy = (lam / float(n)) / z_toy
    unnorm_qz = prior * np.exp(Phi @ eta_toy)
    exact_qz = unnorm_qz / np.sum(unnorm_qz)
    eta_jnp = jnp.asarray(eta_toy)

    @partial(jax.jit, static_argnums=(1,))
    def run_toy_poisson_gibbs(key, steps):
        def body(th, t):
            sk = jax.random.fold_in(key, t)
            k_p, k_th = jax.random.split(sk)
            rates = eta_jnp * jnp.exp(log_Phi_jnp[th])
            c = jax.random.poisson(k_p, rates, shape=(2,), dtype=jnp.int64)
            logits = log_prior_jnp + jnp.sum(log_Phi_jnp * c[None, :], axis=1)
            th_next = jax.random.categorical(k_th, logits).astype(jnp.int64)
            return th_next, th_next

        _, hist = jax.lax.scan(body, jnp.int64(0), jnp.arange(steps, dtype=jnp.int64))
        return hist

    hist_pg = np.asarray(run_toy_poisson_gibbs(jax.random.PRNGKey(902), 20000))[2000:]
    for state_k in range(3):
        ind = (hist_pg == state_k).astype(np.float64)
        emp = float(np.mean(ind))
        se = _batch_means_se(ind)
        assert abs(emp - exact_qz[state_k]) <= 3.0 * max(se, 1e-3)


def test_t12_cost_ledger():
    """T12: Hand-counted evaluations for one iteration of each method equal the ledger:
    MALA: 2 per particle; GHMC: L_f + 1 per particle; ULA: 1 per particle;
    jump: 1 per particle; Poisson-Gibbs: 1 per particle; blocked Gibbs: N per sweep; HMC: N * L_f.
    """
    ds = get_exp1_dataset("smooth", seed=0)
    model = GaussianLocation1D(ds["x"], float(ds["s0"]))
    key = jax.random.PRNGKey(1212)
    N = 8
    L_f_ghmc = 5
    L_f_hmc = 10

    th_single = jnp.array([0.2], dtype=jnp.float64)
    p_single = jnp.array([0.1], dtype=jnp.float64)
    lp_single = model.log_phi(th_single)
    log_z = lp_single

    # Single-particle kernels
    _, _, _, ev_mala = mala_step_single(key, th_single, log_z, jnp.float64(0.1), model)
    assert int(ev_mala) == 2

    _, _, _, _, ev_ghmc = ghmc_step_single(
        key, th_single, p_single, log_z, jnp.float64(0.05), model, L_f=L_f_ghmc
    )
    assert int(ev_ghmc) == L_f_ghmc + 1

    _, _, _, ev_jump = jump_step_single(key, th_single, lp_single, log_z, model)
    assert int(ev_jump) == 1

    _, _, ev_pg = poisson_gibbs_step_single(key, th_single, lp_single, log_z, model)
    assert int(ev_pg) == 1

    # Bank-level 1-step scan checks
    th_bank = model.sample_prior(key, N)
    lp_bank = jax.vmap(model.log_phi)(th_bank)
    lz_bank = bank_log_mu_hat(lp_bank)

    # EFP local-only MALA (p_J = 0): 2N per step
    fn_mala = make_recursion_scan_fn(model, N=N, T=1, kernel_type="mala_mix", p_J=0.0)
    out_mala = fn_mala(th_bank, lp_bank, lz_bank, key, 0)
    assert int(out_mala["evals_final"]) == 2 * N

    # EFP pure jump (p_J = 1): 1N per step
    fn_jump = make_recursion_scan_fn(model, N=N, T=1, kernel_type="mala_mix", p_J=1.0)
    out_jump = fn_jump(th_bank, lp_bank, lz_bank, key, 0)
    assert int(out_jump["evals_final"]) == 1 * N

    # EFP GHMC (p_J = 0): (L_f + 1) * N per step
    fn_ghmc = make_recursion_scan_fn(
        model, N=N, T=1, kernel_type="ghmc_mix", p_J=0.0, ghmc_L_f=L_f_ghmc
    )
    out_ghmc = fn_ghmc(th_bank, lp_bank, lz_bank, key, 0)
    assert int(out_ghmc["evals_final"]) == (L_f_ghmc + 1) * N

    # ULA / WGF: N per step
    fn_ula = make_recursion_scan_fn(model, N=N, T=1, kernel_type="ula", gain_type="wgf")
    out_ula = fn_ula(th_bank, lp_bank, lz_bank, key, 0)
    assert int(out_ula["evals_final"]) == N

    # Blocked Gibbs: N per sweep
    _, _, _, ev_bg = blocked_gibbs_sweep(key, th_bank, alpha=1, model=model)
    assert int(ev_bg) == N

    # HMC on Theta^N: N * L_f per trajectory
    U0, gU0, lp0, lmu0 = energy_and_grad_U_N(th_bank, model)
    _, _, _, _, _, _, ev_hmc = hmc_theta_N_step(
        key, th_bank, U0, gU0, lp0, lmu0, jnp.float64(0.05), model, L_f=L_f_hmc
    )
    assert int(ev_hmc) == N * L_f_hmc


def test_t13_log_space_update():
    """T13: logaddexp form of (R) equals the linear-space form on well-scaled inputs (< 10^{-14} relative)
    and stays finite when log hat_mu_i = -800.
    """
    rng = np.random.Generator(np.random.PCG64(1313))
    z = rng.uniform(0.05, 5.0, size=64).astype(np.float64)
    mu_hat = rng.uniform(0.05, 5.0, size=64).astype(np.float64)
    alpha = 0.15

    linear_next = (1.0 - alpha) * z + alpha * mu_hat
    log_next = np.asarray(
        recursion_update_log_z(jnp.log(z), jnp.log(mu_hat), alpha)
    )
    assert _rel_err(np.exp(log_next), linear_next) < 1e-14

    # Underflow test: log hat_mu_i = -800 (where exp(-800) == 0.0 in float64)
    log_z_extreme = jnp.full((16,), -750.0, dtype=jnp.float64)
    log_mu_extreme = jnp.full((16,), -800.0, dtype=jnp.float64)
    log_next_extreme = recursion_update_log_z(log_z_extreme, log_mu_extreme, 0.2)
    assert bool(jnp.all(jnp.isfinite(log_next_extreme)))
    # Check exact value when both are -800: log((1-a)e^{-800} + a e^{-800}) = -800
    log_same = recursion_update_log_z(log_mu_extreme, log_mu_extreme, 0.2)
    assert float(jnp.max(jnp.abs(log_same - (-800.0)))) < 1e-13


def test_t15_blocked_gibbs_compiled_vs_eager():
    """T15 (fast): Blocked Gibbs compiled vs eager: one sweep from the same state and keys,
    compiled and uncompiled, at every alpha used (1, 8, 16), identical counts and particle draws.
    """
    ds1 = get_exp1_dataset("separated", seed=0)
    m1 = GaussianLocation1D(ds1["x"], float(ds1["s0"]))
    ds2 = get_exp2_gaussian_dataset(d=2, seed=0)
    m2 = GaussianRegressionModel(ds2["X"], ds2["y"])
    ds3 = get_exp3_dataset(seed=0)
    m3 = LearnableVarianceModel(ds3["y"], b_v=0.04)

    for model, semi in [(m1, False), (m2, False), (m3, True)]:
        for alpha in (1, 8, 16):
            N = 8
            key = jax.random.PRNGKey(1500 + alpha)
            k_init, k_sweep = jax.random.split(key)
            th_bank = model.sample_prior(k_init, N)

            def sweep_fn(k, th):
                return blocked_gibbs_sweep(k, th, alpha=alpha, model=model, semi_conjugate=semi)

            jit_sweep_fn = jax.jit(sweep_fn)

            with jax.disable_jit():
                th_eager, c_eager, lp_eager, ev_eager = sweep_fn(k_sweep, th_bank)

            th_comp, c_comp, lp_comp, ev_comp = jit_sweep_fn(k_sweep, th_bank)

            assert np.array_equal(np.asarray(c_eager), np.asarray(c_comp))
            assert _rel_err(np.asarray(th_eager), np.asarray(th_comp)) < 1e-13
            assert int(ev_eager) == int(ev_comp)


def test_w1_ks_gaussian_validation():
    """Validate 1-D W_1 and KS rules against exact Gaussian closed forms (MATH_BLUEPRINT.md §8)."""
    res = validate_w1_ks_gaussian()
    assert res["w1_err"] < 1e-6
    assert res["ks_err"] < 1e-5


# ===========================================================================
# SLOW TIER (opt-in statistical & grid-doubling tests; pytest -m slow)
# ===========================================================================

@pytest.mark.slow
def test_t4_reference_grid_doubling_and_widening():
    """T4: Reference solver residual <= 10^{-12} and stability under grid-doubling and domain-widening
    across all three dataset seeds (0, 1, 2).
    """
    for seed in (0, 1, 2):
        for target in ("smooth", "separated"):
            ref = build_or_load_exp1_reference(target, seed=seed, verify_refinement=True)
            assert float(ref["rel_residual"]) <= 1e-12
            assert float(ref["rel_diff_z_double"]) <= 1e-12
            assert float(ref["abs_diff_wA_double"]) <= 1e-11
            # At [-15, 15] (5 prior s.d.), tail mass is ~5.7e-7, so widening by 50% moves z* by < 1e-9 (all reported digits unchanged)
            assert float(ref["rel_diff_z_wide"]) <= 1e-9
            assert float(ref["abs_diff_wA_wide"]) <= 1e-9
            assert float(ref["abs_diff_wA_qn2_double"]) <= 1e-8
            assert float(ref["rel_diff_z_qn2_double"]) <= 1e-12

    from pro_efp.reference import build_or_load_exp2_d2_reference, build_or_load_exp3_reference

    for seed in (0, 1, 2):
        ref2 = build_or_load_exp2_d2_reference(seed=seed, verify_refinement=True)
        assert float(ref2["rel_residual"]) <= 1e-12
        assert float(ref2["rel_diff_z_double"]) <= 1e-10
        assert float(ref2["abs_diff_wA_double"]) <= 1e-8
        assert float(ref2["rel_diff_z_wide"]) <= 1e-10
        assert float(ref2["abs_diff_wA_wide"]) <= 1e-10

        for b_v in (0.04, 0.004):
            ref3 = build_or_load_exp3_reference(b_v=b_v, seed=seed, verify_refinement=True)
            assert float(ref3["rel_residual"]) <= 1e-12
            assert float(ref3["rel_diff_z_double"]) <= 1e-8
            assert float(ref3["abs_diff_wA_double"]) <= 1e-8
            assert float(ref3["rel_diff_z_wide"]) <= 1e-10
            assert float(ref3["abs_diff_wA_wide"]) <= 1e-10


@pytest.mark.slow
def test_t6_and_t15_kernel_invariance_at_frozen_z():
    """T6 & T15 (slow): Kernel invariance at frozen z = z* (Exp. 1 separated target):
    MALA (within-mode), MALA+jump, Poisson-Gibbs, hold/refresh; GHMC on Exp. 3;
    HMC on Theta^2 vs exact bar_q_{n,2}; Blocked Gibbs (N=8) vs HMC on Theta^8.
    """
    ds = get_exp1_dataset("separated", seed=0)
    ref = build_or_load_exp1_reference("separated", seed=0)
    model = GaussianLocation1D(ds["x"], float(ds["s0"]), float(ds["tau"]), float(ds["lam"]))
    log_z_star = jnp.asarray(ref["log_z_star"], dtype=jnp.float64)
    z_star = np.asarray(ref["z_star"], dtype=np.float64)
    w_star_A = float(ref["w_star_A"])

    # 1. MALA + jump at frozen z*
    eval_fn = make_recursion_scan_fn(
        model=model, N=8, T=6000, kernel_type="mala_mix", gain_type="constant", const_alpha=0.0, p_J=0.2
    )
    k_b, k_z, k_l = make_seed_keys(60, 1)
    th0 = model.sample_prior(k_b, 8)
    lp0 = jax.vmap(model.log_phi)(th0)
    out_mj = eval_fn(th0, lp0, log_z_star, k_l, 0)
    th_mj = np.asarray(out_mj["theta_hist"])[1500:, :, 0].ravel()
    wA_mj = float(np.mean(th_mj < 0.0))
    se_wA_mj = _batch_means_se((np.asarray(out_mj["theta_hist"])[1500:, :, 0] < 0.0).mean(axis=1))
    assert abs(wA_mj - w_star_A) <= 3.5 * max(se_wA_mj, 0.005)

    # 2. Local-only MALA within-mode feature means (start one chain in each mode)
    grid = ref["grid"]
    w = ref["w"]
    q_star = ref["q_star"]
    left_mask = grid < 0.0
    right_mask = grid > 0.0
    log_Phi_grid_np = (
        -0.5 * ((grid[:, None] - ds["x"][None, :]) ** 2) / (float(ds["s0"]) ** 2)
        - 0.5 * math.log(2.0 * math.pi * (float(ds["s0"]) ** 2))
    )
    Phi_grid = np.exp(log_Phi_grid_np)
    wq_left = (w * q_star)[left_mask]
    wq_left /= np.sum(wq_left)
    z_star_left = np.sum(wq_left[:, None] * Phi_grid[left_mask], axis=0)

    fn_local = make_recursion_scan_fn(
        model=model, N=4, T=5000, kernel_type="mala_mix", gain_type="constant", const_alpha=0.0, p_J=0.0
    )
    th0_left = jnp.full((4, 1), -1.5, dtype=jnp.float64)
    lp0_left = jax.vmap(model.log_phi)(th0_left)
    out_loc_l = fn_local(th0_left, lp0_left, log_z_star, jax.random.PRNGKey(602), 0)
    # Restrict to draws that stayed in left mode
    th_loc_l = np.asarray(out_loc_l["theta_hist"])[1000:, :, 0]
    in_left = th_loc_l < 0.0
    if np.all(in_left):
        mu_hist_l = np.exp(np.asarray(out_loc_l["log_mu_hist"])[1000:])
        mean_mu_l = np.mean(mu_hist_l, axis=0)
        assert _rel_err(mean_mu_l, z_star_left) < 0.05

    # 3. Poisson-Gibbs at frozen z*
    fn_pg = make_recursion_scan_fn(
        model=model, N=8, T=5000, kernel_type="poisson_gibbs", gain_type="constant", const_alpha=0.0
    )
    out_pg = fn_pg(th0, lp0, log_z_star, jax.random.PRNGKey(603), 0)
    wA_pg = float(np.mean(np.asarray(out_pg["theta_hist"])[1000:, :, 0] < 0.0))
    se_pg = _batch_means_se((np.asarray(out_pg["theta_hist"])[1000:, :, 0] < 0.0).mean(axis=1))
    assert abs(wA_pg - w_star_A) <= 3.5 * max(se_pg, 0.01)

    # 4. Hold/refresh at frozen z*
    log_prior_grid = jnp.asarray(
        -0.5 * (grid ** 2) / (float(ds["tau"]) ** 2) - 0.5 * math.log(2.0 * math.pi * (float(ds["tau"]) ** 2))
    )
    log_phi_grid = jnp.asarray(log_Phi_grid_np)
    fn_hr = make_recursion_scan_fn(
        model=model,
        N=4,
        T=4000,
        kernel_type="hold_refresh",
        gain_type="constant",
        const_alpha=0.0,
        hold_refresh_grid=(jnp.asarray(grid), log_prior_grid, log_phi_grid),
    )
    out_hr = fn_hr(th0[:4], lp0[:4], log_z_star, jax.random.PRNGKey(604), 0)
    wA_hr = float(np.mean(np.asarray(out_hr["theta_hist"])[500:, :, 0] < 0.0))
    se_hr = _batch_means_se((np.asarray(out_hr["theta_hist"])[500:, :, 0] < 0.0).mean(axis=1))
    assert abs(wA_hr - w_star_A) <= 3.5 * max(se_hr, 0.008)

    # 5. HMC on Theta^2 (with jump to mix across modes) vs exact bar_q_{n,2}
    fn_hmc2 = make_mc2026_scan_fn(
        model=model, N=2, T=6000, sampler_type="hmc", with_single_jump=True
    )
    out_hmc2 = fn_hmc2(th0[:2], jax.random.PRNGKey(605))
    wA_hmc2 = float(np.mean(np.asarray(out_hmc2["theta_hist"])[1500:, :, 0] < 0.0))
    se_hmc2 = _batch_means_se((np.asarray(out_hmc2["theta_hist"])[1500:, :, 0] < 0.0).mean(axis=1))
    assert abs(wA_hmc2 - float(ref["w_A_qn2"])) <= 3.5 * max(se_hmc2, 0.01)

    # 6. Blocked Gibbs (N=8) vs HMC on Theta^8 (same target q_{n,8})
    fn_bg8 = make_mc2026_scan_fn(model=model, N=8, T=5000, sampler_type="blocked_gibbs", alpha=1)
    fn_hmc8 = make_mc2026_scan_fn(
        model=model, N=8, T=5000, sampler_type="hmc", with_single_jump=True
    )
    out_bg8 = fn_bg8(th0, jax.random.PRNGKey(606))
    out_hmc8 = fn_hmc8(th0, jax.random.PRNGKey(607))
    wA_bg8 = float(np.mean(np.asarray(out_bg8["theta_hist"])[1500:, :, 0] < 0.0))
    wA_hmc8 = float(np.mean(np.asarray(out_hmc8["theta_hist"])[1500:, :, 0] < 0.0))
    se_bg8 = _batch_means_se((np.asarray(out_bg8["theta_hist"])[1500:, :, 0] < 0.0).mean(axis=1))
    se_hmc8 = _batch_means_se((np.asarray(out_hmc8["theta_hist"])[1500:, :, 0] < 0.0).mean(axis=1))
    comb_se = math.sqrt(se_bg8 ** 2 + se_hmc8 ** 2 + 0.005 ** 2)
    assert abs(wA_bg8 - wA_hmc8) <= 3.5 * comb_se


@pytest.mark.slow
def test_t10_gaussian_control():
    """T10: Gaussian control (9.1): stability boundaries, deterministic test vector
    1, 0.5, 0.0475, -0.3417625, and finite-bank stationary variance for N in {1, 4, 16}.
    """
    # 1. Deterministic test vector (c=9, h=0.05, alpha=0.1, b=0, theta_bar_0=z_0=1)
    th_bar, _ = run_gaussian_control_deterministic(
        c=9.0, h=0.05, alpha=0.1, b=0.0, theta_bar_0=1.0, z_0=1.0, T=3
    )
    expected_vec = np.array([1.0, 0.5, 0.0475, -0.3417625], dtype=np.float64)
    assert np.max(np.abs(th_bar - expected_vec)) < 1e-15

    # 2. Stability boundaries (c = 9):
    # WGF (alpha = 1): h_max = 2 / (1 + 9) = 0.2
    h_wgf_crit = gaussian_control_stability_bound(c=9.0, alpha=1.0)
    assert abs(h_wgf_crit - 0.2) < 1e-15
    th_stable_wgf, _ = run_gaussian_control_deterministic(9.0, 0.18, 1.0, 0.0, 1.0, 1.0, 200)
    th_unstable_wgf, _ = run_gaussian_control_deterministic(9.0, 0.22, 1.0, 0.0, 1.0, 1.0, 200)
    assert abs(th_stable_wgf[-1]) < 1e-6
    assert abs(th_unstable_wgf[-1]) > 1e5

    # Constant-gain EFP-ULA (alpha = 0.1, c = 9): h_max = 2(1.9) / (1.9 + 0.9) = 3.8 / 2.8
    h_efp_crit = gaussian_control_stability_bound(c=9.0, alpha=0.1)
    th_stable_efp, _ = run_gaussian_control_deterministic(
        9.0, 0.9 * h_efp_crit, 0.1, 0.0, 1.0, 1.0, 400
    )
    th_unstable_efp, _ = run_gaussian_control_deterministic(
        9.0, 1.1 * h_efp_crit, 0.1, 0.0, 1.0, 1.0, 400
    )
    assert abs(th_stable_efp[-1]) < 1e-4
    assert abs(th_unstable_efp[-1]) > 1e5

    # 3. Finite-bank stationary one-particle variance for N in {1, 4, 16}, c = 9, h in {0.01, 0.05}
    for N in (1, 4, 16):
        for h in (0.01, 0.05):
            exact_var = gaussian_control_wgf_stationary_var(N=N, c=9.0, h=h)
            sim = simulate_gaussian_control_stochastic(
                jax.random.PRNGKey(1000 + 10 * N + int(100 * h)),
                N=N,
                c=9.0,
                h=h,
                alpha=1.0,
                b=0.0,
                T=40000,
            )
            samples = np.asarray(sim["theta_hist"])[5000:, 0]
            emp_var = float(np.var(samples))
            se_var = _batch_means_se((samples - np.mean(samples)) ** 2)
            assert abs(emp_var - exact_var) <= 3.5 * max(se_var, 0.005)


@pytest.mark.slow
def test_t11_appendix_h3():
    """T11: Appendix H.3 (9.2): E_{Q_{z_T}}[sigma^{-2}] at lam=4 vs (a_0 + 2)/beta_0;
    empirical variance of sqrt(t)(z_t - z*) vs Sigma_a.
    """
    info = nig_exact_closed_forms(lam=4.0)
    assert abs(info["e_inv_sigma2_quad"] - info["e_inv_sigma2_exact"]) < 1e-6

    num_reps = 2000
    T = 2000
    keys = jax.random.split(jax.random.PRNGKey(1111), num_reps)
    run_batch = jax.jit(jax.vmap(lambda k: run_nig_efp_hold_refresh(k, T=T, lam=4.0)[0]))
    z_T_reps = np.asarray(run_batch(keys))

    z_star = info["z_star"]
    scaled_diffs = math.sqrt(float(T)) * (z_T_reps - z_star)
    emp_var = float(np.var(scaled_diffs, ddof=1))
    # Within 15% of asymptotic CLT variance Sigma_a at T = 2000
    assert abs(emp_var - info["Sigma_a"]) / info["Sigma_a"] < 0.15


@pytest.mark.slow
def test_t14_loss_of_expectation_guard():
    """T14: Loss-of-expectation guard (1.6), Exp. 1 separated grid:
    (i) J_PrO(Q) < J_Gibbs(Q) strictly for Q in {Pi, Q*, q_{n,1}} and J_PrO(Q*) < J_PrO(q_{n,1});
    (ii) EFP with hold/refresh at N=1 has V(z_T) < 10^{-3} while D_L(E_{q_{n,1}}Phi, z*) stays bounded away from 0;
    (iii) NLL routine applied to a two-component cloud returns -log of the mixture density.
    """
    ds = get_exp1_dataset("separated", seed=0)
    ref = build_or_load_exp1_reference("separated", seed=0)
    grid = ref["grid"]
    w = ref["w"]
    x = ds["x"]
    s0 = float(ds["s0"])
    tau = float(ds["tau"])
    lam = float(ds["lam"])

    log_pi = -0.5 * (grid ** 2) / (tau ** 2) - 0.5 * math.log(2.0 * math.pi * (tau ** 2))
    pi_dens = np.exp(log_pi)
    log_Phi = -0.5 * ((grid[:, None] - x[None, :]) ** 2) / (s0 ** 2) - 0.5 * math.log(
        2.0 * math.pi * (s0 ** 2)
    )
    Phi = np.exp(log_Phi)
    L_of_Phi = -np.mean(log_Phi, axis=1)  # L(Phi(theta)) for each theta_g

    def objectives(q_dens):
        wq = w * q_dens
        wq /= np.sum(wq)
        m_Q = np.sum(wq[:, None] * Phi, axis=0)
        L_mQ = float(-np.mean(np.log(m_Q)))
        E_L_Phi = float(np.sum(wq * L_of_Phi))
        kl = float(np.sum(wq * (np.log(np.maximum(q_dens, 1e-300)) - log_pi)))
        return lam * L_mQ + kl, lam * E_L_Phi + kl

    J_pro_pi, J_gibbs_pi = objectives(pi_dens)
    J_pro_star, J_gibbs_star = objectives(ref["q_star"])
    J_pro_qn1, J_gibbs_qn1 = objectives(ref["q_qn1_grid"])

    assert J_pro_pi < J_gibbs_pi - 1e-3
    assert J_pro_star < J_gibbs_star - 1e-3
    assert J_pro_qn1 < J_gibbs_qn1 - 1e-3
    assert J_pro_star < J_pro_qn1 - 1.0

    # (ii) EFP with hold/refresh at N=1
    model = GaussianLocation1D(x, s0, tau, lam)
    fn_hr = make_recursion_scan_fn(
        model=model,
        N=1,
        T=25000,
        kernel_type="hold_refresh",
        gain_type="efp",
        gain_a=2.0,
        gain_b=20.0,
        hold_refresh_grid=(jnp.asarray(grid), jnp.asarray(log_pi), jnp.asarray(log_Phi)),
    )
    k_b, k_z, k_l = make_seed_keys(14, 0)
    th0, lp0, lz0, ev0 = init_bank_and_z0(k_b, k_z, 1, model)
    out_hr = fn_hr(th0, lp0, lz0, k_l, ev0)
    V_efp_n1 = bregman_div_from_log_np(np.asarray(out_hr["log_z_final"]), ref["log_z_star"])
    V_qn1 = bregman_div_from_log_np(ref["log_z_qn1"], ref["log_z_star"])
    assert V_efp_n1 < 1e-3
    assert V_qn1 > 1.0

    # (iii) NLL of a 2-component cloud {-1.5, +1.5} at test point x_test = 1.5
    pts = np.array([[-1.5, +1.5]], dtype=np.float64)
    x_test = 1.5
    p1 = math.exp(-0.5 * ((x_test - (-1.5)) ** 2) / (s0 ** 2)) / math.sqrt(2.0 * math.pi * (s0 ** 2))
    p2 = math.exp(-0.5 * ((x_test - 1.5) ** 2) / (s0 ** 2)) / math.sqrt(2.0 * math.pi * (s0 ** 2))
    hand_nll = -math.log(0.5 * (p1 + p2))
    wrong_jensen_nll = 0.5 * (-math.log(p1) - math.log(p2))

    # Check using our cloud NLL logic on a 1-node test point
    ref_single = dict(ref)
    ref_single["gh_nodes"] = np.array([x_test], dtype=np.float64)
    ref_single["gh_weights"] = np.array([1.0], dtype=np.float64)
    from pro_efp.metrics import exp1_evaluate_cloud_metrics_batched
    res_cloud = exp1_evaluate_cloud_metrics_batched(pts, ref["log_z_star"][None, :], ref_single, ds)[0]
    assert abs(res_cloud["nll"] - hand_nll) < 1e-14
    assert abs(res_cloud["nll"] - wrong_jensen_nll) > 1.0
