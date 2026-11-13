"""MILE EFP outer-iteration convergence experiment (markdowns/MILE_EFP_outer_iterations.md).

Implements the follow-up whole-genome Stage I outer-iteration study (p = 54,613 probes,
d = 109,228 unconstrained parameters, lambda_n = 10 * sqrt(n), z_{0,i} = 1/2,
alpha_t = 2 / (t + 20), T = 20,000 outer iterations, checkpoints every 1,000 outer steps):

  - Order 1 (Improve mixing):
      GHMC+MEADS with N = 32 and K in {1, 4, 16}. Records actual adaptation settings
      and compares against the archived MILE row (EFP-GHMC with dual averaging).
  - Order 2 (Test new kernels at N = 32, K = 4):
      * Blocked elliptical slice (Blocked-ESS): Joint ESS update of Gaussian block
        (a / 2.5, u) at fixed horseshoe scales with cached current and auxiliary
        patient logits, followed by a 1D slice update of log(tau) and blocked MALA
        updates of all log(h_j) in blocks of 64 (including scale Jacobians).
      * Replica-exchange GHMC+MEADS (PT-GHMC+MEADS): N particles per inverse
        temperature b in {0, 0.25, 0.5, 0.75, 1} targeting exp(b S_z) Pi where
        S_z = (10 / sqrt(n)) sum_i Phi_i / z_i. Each sweep advances every level and
        attempts adjacent Metropolis swaps; only b = 1 particles enter the EFP update.
  - Order 3 (Test particle count at N = 128, K = 4):
      Repeats GHMC+MEADS, Blocked-ESS, and PT-GHMC+MEADS at N = 128, K = 4.
  - Frozen-target certificate & decision rule:
      Evaluates normalized continuous-prior gap G_hat(z) and simultaneous upper bound
      U_G(z) across the 20 checkpoints (t = 1000, 2000, ..., 20000) with independent,
      dispersed frozen-target chains, ranks configurations by median iterations to
      U_G <= 1e-3 and U_G <= 5e-5 across seeds (flagging unresolved certificates),
      confirms leading configurations alongside GHMC+MEADS on Folds 1-4, and scores
      held-out posterior predictive NLL.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401 - enforce float64 and non-preallocating GPU allocator
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    compute_split_rhat_and_ess,
    evaluate_pro_certificate,
    make_mile_seed_keys,
    score_predictions_from_log_c14_draws,
)
from pro_efp.newton import normalized_duality_gap, rms_fixed_point_residual


OUTER_CHECKPOINT_STEPS: Tuple[int, ...] = tuple(range(1000, 20001, 1000))
PT_BETAS_DEFAULT: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def max_eig_sym_power(mat: jnp.ndarray, num_iters: int = 6) -> jnp.ndarray:
    """Fast 6-step power iteration for the largest eigenvalue of a symmetric PSD matrix."""
    n_dim = mat.shape[0]
    v = jnp.ones((n_dim,), dtype=jnp.float32) / np.float32(math.sqrt(float(n_dim)))
    for _ in range(num_iters):
        v = jnp.matmul(mat, v)
        v = v / jnp.maximum(jnp.linalg.norm(v), np.float32(1e-12))
    return jnp.dot(v, jnp.matmul(mat, v))


def make_fold_primitives(
    model: RegularizedHorseshoeLogisticModel,
    X_test: Optional[np.ndarray | jnp.ndarray] = None,
) -> Dict[str, Any]:
    """Build compiled GPU primitives for a given Stage I fold."""
    p = model.p
    d = model.d
    n = model.n
    c_f32 = np.float32(model.c)
    c_f64 = np.float64(model.c)
    log_tau0_f32 = np.float32(model.log_tau0)
    log_s2_f32 = np.float32(model.log_s2)
    intercept_scale_f32 = np.float32(model.intercept_scale)
    intercept_var_f64 = np.float64(model.intercept_var)
    inv_intercept_var_f32 = np.float32(-1.0 / model.intercept_var)
    log_prior_const_f64 = np.float64(model._log_prior_const)

    X_f32 = jnp.asarray(model.X, dtype=jnp.float32)
    signs_f32 = jnp.asarray(model.signs, dtype=jnp.float32)
    X_te_f32 = (
        jnp.asarray(X_test, dtype=jnp.float32)
        if X_test is not None
        else X_f32[:1, :]
    )

    y_tr = np.asarray(model.y, dtype=np.int64)
    y_bar = float(np.mean(y_tr))
    z_prev = np.where(y_tr == 1, y_bar, 1.0 - y_bar)
    lz_prev_f32 = jnp.asarray(np.log(z_prev), dtype=jnp.float32)

    # Padding constants for 64-probe blocked MALA updates of ell_{1:p}
    block_size = 64
    n_blocks = (p + block_size - 1) // block_size
    p_pad = n_blocks * block_size
    pad_len = p_pad - p
    X_pad_T = jnp.pad(X_f32, ((0, 0), (0, pad_len))).T.reshape(n_blocks, block_size, n)
    valid_mask_blocks = (
        (jnp.arange(p_pad) < p).reshape(n_blocks, block_size).astype(jnp.float32)
    )

    @jax.jit
    def eval_forward_f32(theta_f32: jnp.ndarray):
        a = theta_f32[:, 0]
        u = theta_f32[:, 1 : 1 + p]
        ell = theta_f32[:, 1 + p : 1 + 2 * p]
        log_tau = theta_f32[:, 1 + 2 * p]
        x_tau = log_tau - log_tau0_f32

        log_h2 = np.float32(2.0) * (log_tau[:, None] + ell)
        log_tilde_h2 = log_s2_f32 + log_h2 - jnp.logaddexp(log_s2_f32, log_h2)
        tilde_h = jnp.exp(np.float32(0.5) * log_tilde_h2)
        beta = tilde_h * u

        v = a[:, None] + jnp.matmul(beta, X_f32.T, precision=jax.lax.Precision.HIGHEST)
        sv = signs_f32[None, :] * v
        log_phi = -jax.nn.softplus(-sv)

        lp_a = np.float64(-0.5 / intercept_var_f64) * (a.astype(jnp.float64) ** 2)
        lp_u = -0.5 * jnp.sum(u * u, axis=1, dtype=jnp.float64)
        lp_ell = jnp.sum(
            ell - jax.nn.softplus(np.float32(2.0) * ell), axis=1, dtype=jnp.float64
        )
        xt_64 = x_tau.astype(jnp.float64)
        lp_tau = xt_64 - jax.nn.softplus(2.0 * xt_64)
        log_prior = log_prior_const_f64 + lp_a + lp_u + lp_ell + lp_tau
        return v, log_phi, log_prior

    @jax.jit
    def eval_grad_from_forward_f32(
        theta_f32: jnp.ndarray,
        v: jnp.ndarray,
        log_phi: jnp.ndarray,
        log_prior: jnp.ndarray,
        log_z_f32: jnp.ndarray,
        beta_temp: jnp.ndarray | float = np.float32(1.0),
    ):
        b_f32 = jnp.asarray(beta_temp, dtype=jnp.float32)
        b_f64 = b_f32.astype(jnp.float64)
        a = theta_f32[:, 0]
        u = theta_f32[:, 1 : 1 + p]
        ell = theta_f32[:, 1 + p : 1 + 2 * p]
        log_tau = theta_f32[:, 1 + 2 * p]
        x_tau = log_tau - log_tau0_f32

        log_h2 = np.float32(2.0) * (log_tau[:, None] + ell)
        log_tilde_h2 = log_s2_f32 + log_h2 - jnp.logaddexp(log_s2_f32, log_h2)
        tilde_h = jnp.exp(np.float32(0.5) * log_tilde_h2)
        w_shrink = jax.nn.sigmoid(log_s2_f32 - log_h2)
        beta = tilde_h * u

        sv = signs_f32[None, :] * v
        one_minus_phi = jax.nn.sigmoid(-sv)
        ratios_f32 = jnp.exp(log_phi - log_z_f32[None, :])
        psi = c_f64 * jnp.sum(ratios_f32, axis=1, dtype=jnp.float64)
        log_q = log_prior + b_f64 * psi

        g_lp_a = inv_intercept_var_f32 * a
        g_lp_u = -u
        g_lp_ell = -jnp.tanh(ell)
        g_lp_tau = -jnp.tanh(x_tau)

        g_v = (b_f32 * c_f32 * ratios_f32) * signs_f32[None, :] * one_minus_phi
        g_a = g_lp_a + jnp.sum(g_v, axis=1)
        g_beta = jnp.matmul(g_v, X_f32, precision=jax.lax.Precision.HIGHEST)
        g_u = g_lp_u + g_beta * tilde_h
        bw = g_beta * beta * w_shrink
        g_ell = g_lp_ell + bw
        g_tau = g_lp_tau + jnp.sum(bw, axis=1)
        grad_log_q = jnp.concatenate(
            [g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1
        )
        return log_q, grad_log_q

    @jax.jit
    def meads_stats_fast(
        theta_f32: jnp.ndarray, grad_log_q_f32: jnp.ndarray, t_step: jnp.ndarray
    ):
        N_p = theta_f32.shape[0]
        scale_factor = np.float32(math.sqrt(float(d) / float(N_p)))
        pos_sigma = jnp.maximum(jnp.std(theta_f32, axis=0), np.float32(1e-4))
        z_centred = (
            theta_f32 - jnp.mean(theta_f32, axis=0, keepdims=True)
        ) / pos_sigma[None, :]
        gram_p = (
            jnp.matmul(z_centred, z_centred.T, precision=jax.lax.Precision.HIGHEST)
            / np.float32(N_p)
        )
        eig_p = max_eig_sym_power(gram_p)
        lam_p = jnp.maximum(eig_p / scale_factor, np.float32(1e-6))

        scaled_g = -grad_log_q_f32 * pos_sigma[None, :]
        gram_g = (
            jnp.matmul(scaled_g, scaled_g.T, precision=jax.lax.Precision.HIGHEST)
            / np.float32(N_p)
        )
        eig_g = max_eig_sym_power(gram_g)
        lam_g = jnp.maximum(eig_g / scale_factor, np.float32(1e-6))

        eps = jnp.clip(
            np.float32(0.5) / jnp.sqrt(lam_g), np.float32(1e-6), np.float32(0.25)
        )
        t_f32 = jnp.maximum(t_step.astype(jnp.float32), np.float32(1.0))
        gamma = jnp.maximum(
            np.float32(1.0) / jnp.sqrt(lam_p), np.float32(1.0) / (t_f32 * eps)
        )
        rho = jnp.exp(-gamma * eps)
        return pos_sigma, eps, rho

    @jax.jit
    def ghmc_step_with_meads(
        key: jax.Array,
        th: jnp.ndarray,
        mom: jnp.ndarray,
        v_c: jnp.ndarray,
        lphi_c: jnp.ndarray,
        lp_c: jnp.ndarray,
        lq_c: jnp.ndarray,
        glq_c: jnp.ndarray,
        lz_f32: jnp.ndarray,
        pos_sigma: jnp.ndarray,
        eps: jnp.ndarray,
        rho: jnp.ndarray,
        beta_temp: jnp.ndarray | float = np.float32(1.0),
    ):
        k_n, k_u = jax.random.split(key)
        xi = jax.random.normal(k_n, shape=th.shape, dtype=jnp.float32)
        mom_p = (
            rho * mom
            + jnp.sqrt(jnp.maximum(np.float32(1.0) - rho * rho, np.float32(0.0))) * xi
        )
        mom_h = mom_p + np.float32(0.5) * eps * (pos_sigma[None, :] * glq_c)
        th_pr = th + eps * (pos_sigma[None, :] * mom_h)

        v_pr, lphi_pr, lp_pr = eval_forward_f32(th_pr)
        lq_pr, glq_pr = eval_grad_from_forward_f32(
            th_pr, v_pr, lphi_pr, lp_pr, lz_f32, beta_temp
        )
        mom_pr = mom_h + np.float32(0.5) * eps * (pos_sigma[None, :] * glq_pr)

        kin_c = 0.5 * jnp.sum(mom_p * mom_p, axis=1, dtype=jnp.float64)
        kin_pr = 0.5 * jnp.sum(mom_pr * mom_pr, axis=1, dtype=jnp.float64)
        log_a = (lq_pr - kin_pr) - (lq_c - kin_c)
        acc = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        u = jax.random.uniform(k_u, shape=(th.shape[0],), dtype=jnp.float64)
        accepted = u < acc

        th_n = jnp.where(accepted[:, None], th_pr, th)
        mom_n = jnp.where(accepted[:, None], mom_pr, -mom_p)
        v_n = jnp.where(accepted[:, None], v_pr, v_c)
        lphi_n = jnp.where(accepted[:, None], lphi_pr, lphi_c)
        lp_n = jnp.where(accepted, lp_pr, lp_c)
        lq_n = jnp.where(accepted, lq_pr, lq_c)
        glq_n = jnp.where(accepted[:, None], glq_pr, glq_c)
        return th_n, mom_n, v_n, lphi_n, lp_n, lq_n, glq_n, jnp.mean(acc)

    @jax.jit
    def ess_gaussian_step(
        key: jax.Array,
        th: jnp.ndarray,
        v_c: jnp.ndarray,
        lphi_c: jnp.ndarray,
        lz_f32: jnp.ndarray,
    ):
        """Elliptical slice sampling on (a / 2.5, u_{1:p}) at fixed horseshoe scales."""
        N_p = th.shape[0]
        a0 = th[:, 0]
        u0 = th[:, 1 : 1 + p]
        ell = th[:, 1 + p : 1 + 2 * p]
        log_tau = th[:, 1 + 2 * p]

        log_h2 = np.float32(2.0) * (log_tau[:, None] + ell)
        log_tilde_h2 = log_s2_f32 + log_h2 - jnp.logaddexp(log_s2_f32, log_h2)
        tilde_h = jnp.exp(np.float32(0.5) * log_tilde_h2)

        k_nu, k_y, k_phi, k_c = jax.random.split(key, 4)
        nu_raw = jax.random.normal(k_nu, shape=(N_p, 1 + p), dtype=jnp.float32)
        a_nu = nu_raw[:, 0] * intercept_scale_f32
        u_nu = nu_raw[:, 1:]
        v_nu = a_nu[:, None] + jnp.matmul(
            tilde_h * u_nu, X_f32.T, precision=jax.lax.Precision.HIGHEST
        )

        ll0 = c_f64 * jnp.sum(
            jnp.exp(lphi_c - lz_f32[None, :]), axis=1, dtype=jnp.float64
        )
        log_y = ll0 - jax.random.exponential(k_y, shape=(N_p,), dtype=jnp.float64)

        two_pi = np.float32(2.0 * math.pi)
        phi_c = jax.random.uniform(
            k_phi, shape=(N_p,), minval=0.0, maxval=two_pi, dtype=jnp.float32
        )
        pmin_c = phi_c - two_pi
        pmax_c = phi_c
        v_cur = v_c
        lphi_cur = lphi_c
        done_c = jnp.zeros((N_p,), dtype=jnp.bool_)
        n_ev = jnp.int32(0)

        for _ in range(8):
            c_p = jnp.cos(phi_c)[:, None]
            s_p = jnp.sin(phi_c)[:, None]
            v_p = c_p * v_c + s_p * v_nu
            lphi_p = -jax.nn.softplus(-signs_f32[None, :] * v_p)
            ll_p = c_f64 * jnp.sum(
                jnp.exp(lphi_p - lz_f32[None, :]), axis=1, dtype=jnp.float64
            )
            acc = done_c | (ll_p >= log_y)
            v_cur = jnp.where((acc & ~done_c)[:, None], v_p, v_cur)
            lphi_cur = jnp.where((acc & ~done_c)[:, None], lphi_p, lphi_cur)

            pmin_c = jnp.where(~acc & (phi_c < 0.0), phi_c, pmin_c)
            pmax_c = jnp.where(~acc & (phi_c >= 0.0), phi_c, pmax_c)
            k_c, sk = jax.random.split(k_c)
            u_r = jax.random.uniform(sk, shape=(N_p,), dtype=jnp.float32)
            phi_c = jnp.where(acc, phi_c, pmin_c + u_r * (pmax_c - pmin_c))
            n_ev = n_ev + jnp.sum((~done_c).astype(jnp.int32), dtype=jnp.int32)
            done_c = acc

        phi_f = jnp.where(done_c, phi_c, np.float32(0.0))
        v_f = jnp.where(done_c[:, None], v_cur, v_c)
        lphi_f = jnp.where(done_c[:, None], lphi_cur, lphi_c)

        c_f = jnp.cos(phi_f)
        s_f = jnp.sin(phi_f)
        a_f = c_f * a0 + s_f * a_nu
        u_f = c_f[:, None] * u0 + s_f[:, None] * u_nu
        th_f = jnp.concatenate([a_f[:, None], u_f, ell, log_tau[:, None]], axis=1)
        return th_f, v_f, lphi_f, n_ev

    @jax.jit
    def slice_log_tau_step(
        key: jax.Array,
        th: jnp.ndarray,
        v_c: jnp.ndarray,
        lphi_c: jnp.ndarray,
        lz_f32: jnp.ndarray,
    ):
        """1D slice update of log(tau) with scale Jacobian."""
        N_p = th.shape[0]
        w_f32 = np.float32(0.5)
        a = th[:, 0]
        u = th[:, 1 : 1 + p]
        ell = th[:, 1 + p : 1 + 2 * p]
        lt0 = th[:, 1 + 2 * p]
        xt0 = (lt0 - log_tau0_f32).astype(jnp.float64)
        lp_tau0 = xt0 - jax.nn.softplus(2.0 * xt0)
        psi0 = c_f64 * jnp.sum(
            jnp.exp(lphi_c - lz_f32[None, :]), axis=1, dtype=jnp.float64
        )
        log_f0 = lp_tau0 + psi0

        k_v, k_b, k_c = jax.random.split(key, 3)
        log_y = log_f0 - jax.random.exponential(k_v, shape=(N_p,), dtype=jnp.float64)
        u_b = jax.random.uniform(k_b, shape=(N_p,), dtype=jnp.float32)
        L_c = lt0 - u_b * w_f32
        R_c = L_c + w_f32

        lt_c = lt0
        v_cur = v_c
        lphi_cur = lphi_c
        done_c = jnp.zeros((N_p,), dtype=jnp.bool_)
        n_ev = jnp.int32(0)

        for _ in range(5):
            k_c, sk = jax.random.split(k_c)
            u_s = jax.random.uniform(sk, shape=(N_p,), dtype=jnp.float32)
            lt_p = jnp.where(done_c, lt_c, L_c + u_s * (R_c - L_c))
            xt = (lt_p - log_tau0_f32).astype(jnp.float64)
            lpt = xt - jax.nn.softplus(2.0 * xt)
            lh2 = np.float32(2.0) * (lt_p[:, None] + ell)
            lth2 = log_s2_f32 + lh2 - jnp.logaddexp(log_s2_f32, lh2)
            th_tilde = jnp.exp(np.float32(0.5) * lth2)
            v_p = a[:, None] + jnp.matmul(
                th_tilde * u, X_f32.T, precision=jax.lax.Precision.HIGHEST
            )
            lphi_p = -jax.nn.softplus(-signs_f32[None, :] * v_p)
            psi_p = c_f64 * jnp.sum(
                jnp.exp(lphi_p - lz_f32[None, :]), axis=1, dtype=jnp.float64
            )
            lf_p = lpt + psi_p
            acc = done_c | (lf_p >= log_y)
            L_c = jnp.where(~acc & (lt_p < lt0), lt_p, L_c)
            R_c = jnp.where(~acc & (lt_p >= lt0), lt_p, R_c)
            lt_c = jnp.where(acc & ~done_c, lt_p, lt_c)
            v_cur = jnp.where((acc & ~done_c)[:, None], v_p, v_cur)
            lphi_cur = jnp.where((acc & ~done_c)[:, None], lphi_p, lphi_cur)
            n_ev = n_ev + jnp.sum((~done_c).astype(jnp.int32), dtype=jnp.int32)
            done_c = acc

        th_f = jnp.concatenate([a[:, None], u, ell, lt_c[:, None]], axis=1)
        return th_f, v_cur, lphi_cur, n_ev

    @jax.jit
    def blocked_mala_ell_sweep(
        key: jax.Array,
        th: jnp.ndarray,
        v_c: jnp.ndarray,
        lphi_c: jnp.ndarray,
        lz_f32: jnp.ndarray,
        h_step: float = 0.03,
    ):
        """Blocked MALA updates of all log(h_j) in blocks of 64 (including scale Jacobians)."""
        N_p = th.shape[0]
        h_f32 = jnp.asarray(h_step, dtype=jnp.float32)
        h_f64 = h_f32.astype(jnp.float64)
        half_h2 = np.float32(0.5) * h_f32 * h_f32
        inv_2h2 = -0.5 / (h_f64 * h_f64)

        a = th[:, 0]
        u = th[:, 1 : 1 + p]
        ell = th[:, 1 + p : 1 + 2 * p]
        lt = th[:, 1 + 2 * p]

        sv_c = signs_f32[None, :] * v_c
        omp_c = jax.nn.sigmoid(-sv_c)
        rat_c = jnp.exp(lphi_c - lz_f32[None, :])
        gv_c = (c_f32 * rat_c) * signs_f32[None, :] * omp_c
        gb_c = jnp.matmul(gv_c, X_f32, precision=jax.lax.Precision.HIGHEST)

        lh2_c = np.float32(2.0) * (lt[:, None] + ell)
        lth2_c = log_s2_f32 + lh2_c - jnp.logaddexp(log_s2_f32, lh2_c)
        th_c = jnp.exp(np.float32(0.5) * lth2_c)
        ws_c = jax.nn.sigmoid(log_s2_f32 - lh2_c)
        beta_c = th_c * u
        g_ell_c = -jnp.tanh(ell) + gb_c * beta_c * ws_c

        ell_b = jnp.pad(ell, ((0, 0), (0, pad_len))).reshape(N_p, n_blocks, block_size)
        u_b = jnp.pad(u, ((0, 0), (0, pad_len))).reshape(N_p, n_blocks, block_size)
        g_ell_b_c = jnp.pad(g_ell_c, ((0, 0), (0, pad_len))).reshape(
            N_p, n_blocks, block_size
        )
        beta_b_c = jnp.pad(beta_c, ((0, 0), (0, pad_len))).reshape(
            N_p, n_blocks, block_size
        )
        mask_b = valid_mask_blocks[None, :, :]

        k_n, k_u = jax.random.split(key)
        xi_b = (
            jax.random.normal(k_n, shape=(N_p, n_blocks, block_size), dtype=jnp.float32)
            * mask_b
        )
        mean_f = ell_b + half_h2 * g_ell_b_c
        ell_b_p = mean_f + h_f32 * xi_b

        lh2_p = np.float32(2.0) * (lt[:, None, None] + ell_b_p)
        lth2_p = log_s2_f32 + lh2_p - jnp.logaddexp(log_s2_f32, lh2_p)
        th_p = jnp.exp(np.float32(0.5) * lth2_p)
        ws_p = jax.nn.sigmoid(log_s2_f32 - lh2_p)
        beta_b_p = th_p * u_b * mask_b

        d_beta_b = beta_b_p - beta_b_c
        dv_b = jnp.einsum(
            "nbk,bki->nbi", d_beta_b, X_pad_T, precision=jax.lax.Precision.HIGHEST
        )
        v_b_p = v_c[:, None, :] + dv_b
        sv_b_p = signs_f32[None, None, :] * v_b_p
        lphi_b_p = -jax.nn.softplus(-sv_b_p)
        omp_b_p = jax.nn.sigmoid(-sv_b_p)
        rat_b_p = jnp.exp(lphi_b_p - lz_f32[None, None, :])

        ll_c = c_f64 * jnp.sum(rat_c, axis=1, dtype=jnp.float64)[:, None]
        ll_b_p = c_f64 * jnp.sum(rat_b_p, axis=2, dtype=jnp.float64)

        lp_b_c = jnp.sum(
            (ell_b - jax.nn.softplus(np.float32(2.0) * ell_b)) * mask_b,
            axis=2,
            dtype=jnp.float64,
        )
        lp_b_p = jnp.sum(
            (ell_b_p - jax.nn.softplus(np.float32(2.0) * ell_b_p)) * mask_b,
            axis=2,
            dtype=jnp.float64,
        )

        gv_b_p = (c_f32 * rat_b_p) * signs_f32[None, None, :] * omp_b_p
        gb_b_p = jnp.einsum(
            "nbi,bki->nbk", gv_b_p, X_pad_T, precision=jax.lax.Precision.HIGHEST
        )
        g_ell_b_p = (-jnp.tanh(ell_b_p) + gb_b_p * beta_b_p * ws_p) * mask_b
        mean_r = ell_b_p + half_h2 * g_ell_b_p

        lq_f = inv_2h2 * jnp.sum((ell_b_p - mean_f) ** 2, axis=2, dtype=jnp.float64)
        lq_r = inv_2h2 * jnp.sum((ell_b - mean_r) ** 2, axis=2, dtype=jnp.float64)

        log_a = (ll_b_p + lp_b_p + lq_r) - (ll_c + lp_b_c + lq_f)
        acc = jnp.where(
            jnp.isnan(log_a),
            0.0,
            jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))),
        )
        u_r = jax.random.uniform(k_u, shape=(N_p, n_blocks), dtype=jnp.float64)
        accepted = u_r < acc

        ell_b_n = jnp.where(accepted[:, :, None], ell_b_p, ell_b)
        ell_n = ell_b_n.reshape(N_p, p_pad)[:, :p]
        beta_n = jnp.where(accepted[:, :, None], beta_b_p, beta_b_c).reshape(
            N_p, p_pad
        )[:, :p]
        v_n = a[:, None] + jnp.matmul(
            beta_n, X_f32.T, precision=jax.lax.Precision.HIGHEST
        )
        lphi_n = -jax.nn.softplus(-signs_f32[None, :] * v_n)
        th_out = jnp.concatenate([a[:, None], u, ell_n, lt[:, None]], axis=1)
        return th_out, v_n, lphi_n, jnp.mean(acc)

    @jax.jit
    def eval_test_log_c14(theta_f32: jnp.ndarray) -> jnp.ndarray:
        a = theta_f32[:, 0]
        u = theta_f32[:, 1 : 1 + p]
        ell = theta_f32[:, 1 + p : 1 + 2 * p]
        log_tau = theta_f32[:, 1 + 2 * p]
        log_h2 = np.float32(2.0) * (log_tau[:, None] + ell)
        log_tilde_h2 = log_s2_f32 + log_h2 - jnp.logaddexp(log_s2_f32, log_h2)
        tilde_h = jnp.exp(np.float32(0.5) * log_tilde_h2)
        beta = tilde_h * u
        v_te = a[:, None] + jnp.matmul(
            beta, X_te_f32.T, precision=jax.lax.Precision.HIGHEST
        )
        return -jax.nn.softplus(-v_te)

    return {
        "p": p,
        "d": d,
        "n": n,
        "c_f32": c_f32,
        "c_f64": c_f64,
        "log_tau0_f32": log_tau0_f32,
        "lz_prev_f32": lz_prev_f32,
        "n_blocks": n_blocks,
        "eval_forward_f32": eval_forward_f32,
        "eval_grad_from_forward_f32": eval_grad_from_forward_f32,
        "meads_stats_fast": meads_stats_fast,
        "ghmc_step_with_meads": ghmc_step_with_meads,
        "ess_gaussian_step": ess_gaussian_step,
        "slice_log_tau_step": slice_log_tau_step,
        "blocked_mala_ell_sweep": blocked_mala_ell_sweep,
        "eval_test_log_c14": eval_test_log_c14,
    }


# ---------------------------------------------------------------------------
# 2. Outer-Iteration EFP Runners (T = 20,000, Checkpoints Every 1,000 Steps)
# ---------------------------------------------------------------------------

def run_efp_ghmc_meads_multi_seed(
    model: RegularizedHorseshoeLogisticModel,
    fold: int,
    fit_seeds: Sequence[int] = (11, 29, 47),
    N: int = 32,
    K_sweeps: int = 4,
    T: int = 20000,
    checkpoint_every: int = 1000,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    split_seed: int = 2026,
    prims: Optional[Dict[str, Any]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Run GHMC+MEADS for T outer iterations across fit_seeds."""
    if prims is None:
        prims = make_fold_primitives(model)
    d = prims["d"]
    n = prims["n"]
    eval_forward_f32 = prims["eval_forward_f32"]
    eval_grad_from_forward_f32 = prims["eval_grad_from_forward_f32"]
    meads_stats_fast = prims["meads_stats_fast"]
    ghmc_step_with_meads = prims["ghmc_step_with_meads"]

    seeds_list = [int(s) for s in fit_seeds]
    n_chunks = T // checkpoint_every
    log_N = math.log(float(N))

    @jax.jit
    def _run_chunk(th, mom, lz, key, t_offset):
        v0, lphi0, lp0 = eval_forward_f32(th)

        def outer_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, lz_c, k_c, acc_sum, _, _, _ = carry
            t_glob = t_offset + t_idx
            lz_f32 = lz_c.astype(jnp.float32)
            lq_k, glq_k = eval_grad_from_forward_f32(th_c, v_c, lphi_c, lp_c, lz_f32)
            ps, ep, rh = meads_stats_fast(th_c, glq_k, t_glob * K_sweeps + 1)

            acc_k = jnp.float64(0.0)
            for _ in range(K_sweeps):
                k_c, sk = jax.random.split(k_c)
                th_c, mom_c, v_c, lphi_c, lp_c, lq_k, glq_k, acc_step = (
                    ghmc_step_with_meads(
                        sk, th_c, mom_c, v_c, lphi_c, lp_c, lq_k, glq_k, lz_f32, ps, ep, rh
                    )
                )
                acc_k = acc_k + acc_step

            lmu_hat = (
                jax.scipy.special.logsumexp(lphi_c.astype(jnp.float64), axis=0) - log_N
            )
            alpha_t = gain_a / (t_glob.astype(jnp.float64) + gain_b)
            lz_next = jnp.log(
                (1.0 - alpha_t) * jnp.exp(lz_c) + alpha_t * jnp.exp(lmu_hat)
            )
            return (
                th_c,
                mom_c,
                v_c,
                lphi_c,
                lp_c,
                lz_next,
                k_c,
                acc_sum + acc_k / float(K_sweeps),
                ep,
                rh,
                jnp.mean(ps),
            )

        init_outer = (
            th,
            mom,
            v0,
            lphi0,
            lp0,
            lz,
            key,
            jnp.float64(0.0),
            jnp.float32(0.0),
            jnp.float32(0.0),
            jnp.float32(0.0),
        )
        th_o, mom_o, _, _, _, lz_o, key_o, acc_tot, ep_o, rh_o, psm_o = (
            jax.lax.fori_loop(0, checkpoint_every, outer_body, init_outer)
        )
        return (
            th_o,
            mom_o,
            lz_o,
            key_o,
            acc_tot / float(checkpoint_every),
            ep_o,
            rh_o,
            psm_o,
        )

    out: Dict[int, Dict[str, Any]] = {}
    config_name = f"GHMC+MEADS (N={N}, K={K_sweeps})"

    for s in seeds_list:
        k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
        k_mom, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(N, d), dtype=jnp.float64)
        th = model.white_to_theta(w_0).astype(jnp.float32)
        mom = jax.random.normal(k_mom, shape=(N, d), dtype=jnp.float32)
        lz = jnp.full((n,), math.log(0.5), dtype=jnp.float64)

        cks: List[Dict[str, Any]] = []
        cum_el = 0.0
        for c_idx in range(n_chunks):
            t_c0 = time.perf_counter()
            t_offset = jnp.int32(c_idx * checkpoint_every)
            th, mom, lz, k_loop, acc_c, ep_c, rh_c, psm_c = _run_chunk(
                th, mom, lz, k_loop, t_offset
            )
            jax.block_until_ready(lz)
            cum_el += time.perf_counter() - t_c0

            step_now = (c_idx + 1) * checkpoint_every
            lz_np = np.asarray(lz, dtype=np.float64)
            evals_now = int(N + step_now * N * K_sweeps)
            cks.append(
                {
                    "step": int(step_now),
                    "fit_elapsed_s": float(cum_el),
                    "evals": evals_now,
                    "log_z": lz_np.copy(),
                    "z": np.exp(lz_np),
                    "mean_accept": float(acc_c),
                    "meads_eps": float(ep_c),
                    "meads_rho": float(rh_c),
                    "meads_pos_sigma_mean": float(psm_c),
                }
            )

        out[s] = {
            "config_name": config_name,
            "kernel": "GHMC+MEADS",
            "fold": int(fold),
            "fit_seed": int(s),
            "N": int(N),
            "K": int(K_sweeps),
            "T": int(T),
            "status": "completed",
            "z_final": cks[-1]["z"],
            "log_z_final": cks[-1]["log_z"],
            "theta_final": np.asarray(th, dtype=np.float32),
            "fit_elapsed_s": float(cks[-1]["fit_elapsed_s"]),
            "fit_evals": int(cks[-1]["evals"]),
            "mean_accept": float(np.mean([c["mean_accept"] for c in cks])),
            "terminal_meads_eps": float(cks[-1]["meads_eps"]),
            "terminal_meads_rho": float(cks[-1]["meads_rho"]),
            "terminal_meads_pos_sigma_mean": float(cks[-1]["meads_pos_sigma_mean"]),
            "pred_key": k_pred,
            "checkpoints": cks,
            "adaptation_metadata": {
                "scheme": "MEADS (Hoffman & Sountsov 2022, AISTATS v151)",
                "position_scale": "pos_sigma = max(std(theta, axis=0), 1e-4)",
                "step_size_rule": "eps = clip(0.5 / sqrt(lam_g), 1e-6, 0.25) where lam_g = max_eig(gram_g) / sqrt(d / N)",
                "damping_rule": "gamma = max(1 / sqrt(lam_p), 1 / (t_meads * eps)), rho = exp(-gamma * eps)",
                "prior_initialization": "full continuous regularized horseshoe prior white_to_theta(w_0)",
                "archived_mile_row_comparison": (
                    "Archived EFP-GHMC row in mile_summary.json used N=32, K=1, L_f=2, fixed rho=0.90, "
                    "dual averaging step size adaptation over warmup_steps=90 of T=300 outer steps, "
                    "and clipped active-subspace initialization white_to_active_theta."
                ),
            },
        }
    return out


def run_efp_blocked_ess_multi_seed(
    model: RegularizedHorseshoeLogisticModel,
    fold: int,
    fit_seeds: Sequence[int] = (11, 29, 47),
    N: int = 32,
    K_sweeps: int = 4,
    T: int = 20000,
    checkpoint_every: int = 1000,
    h_step: float = 0.03,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    split_seed: int = 2026,
    prims: Optional[Dict[str, Any]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Run Blocked-ESS for T outer iterations across fit_seeds."""
    if prims is None:
        prims = make_fold_primitives(model)
    d = prims["d"]
    n = prims["n"]
    eval_forward_f32 = prims["eval_forward_f32"]
    ess_gaussian_step = prims["ess_gaussian_step"]
    slice_log_tau_step = prims["slice_log_tau_step"]
    blocked_mala_ell_sweep = prims["blocked_mala_ell_sweep"]

    seeds_list = [int(s) for s in fit_seeds]
    n_chunks = T // checkpoint_every
    log_N = math.log(float(N))

    @jax.jit
    def _run_chunk(th, lz, key, t_offset):
        v0, lphi0, _ = eval_forward_f32(th)

        def outer_body(t_idx, carry):
            th_c, v_c, lphi_c, lz_c, k_c, acc_sum, ess_ev_sum, sl_ev_sum = carry
            t_glob = t_offset + t_idx
            lz_f32 = lz_c.astype(jnp.float32)

            acc_k = jnp.float64(0.0)
            ess_ev_k = jnp.int32(0)
            sl_ev_k = jnp.int32(0)
            for _ in range(K_sweeps):
                k_c, k1, k2, k3 = jax.random.split(k_c, 4)
                th_c, v_c, lphi_c, n_ess = ess_gaussian_step(
                    k1, th_c, v_c, lphi_c, lz_f32
                )
                th_c, v_c, lphi_c, n_sl = slice_log_tau_step(
                    k2, th_c, v_c, lphi_c, lz_f32
                )
                th_c, v_c, lphi_c, acc_b = blocked_mala_ell_sweep(
                    k3, th_c, v_c, lphi_c, lz_f32, h_step
                )
                acc_k = acc_k + acc_b
                ess_ev_k = ess_ev_k + n_ess
                sl_ev_k = sl_ev_k + n_sl

            lmu_hat = (
                jax.scipy.special.logsumexp(lphi_c.astype(jnp.float64), axis=0) - log_N
            )
            alpha_t = gain_a / (t_glob.astype(jnp.float64) + gain_b)
            lz_next = jnp.log(
                (1.0 - alpha_t) * jnp.exp(lz_c) + alpha_t * jnp.exp(lmu_hat)
            )
            return (
                th_c,
                v_c,
                lphi_c,
                lz_next,
                k_c,
                acc_sum + acc_k / float(K_sweeps),
                ess_ev_sum + ess_ev_k,
                sl_ev_sum + sl_ev_k,
            )

        init_outer = (
            th,
            v0,
            lphi0,
            lz,
            key,
            jnp.float64(0.0),
            jnp.int32(0),
            jnp.int32(0),
        )
        th_o, _, _, lz_o, key_o, acc_tot, ess_ev_tot, sl_ev_tot = jax.lax.fori_loop(
            0, checkpoint_every, outer_body, init_outer
        )
        return (
            th_o,
            lz_o,
            key_o,
            acc_tot / float(checkpoint_every),
            ess_ev_tot,
            sl_ev_tot,
        )

    out: Dict[int, Dict[str, Any]] = {}
    config_name = f"Blocked-ESS (N={N}, K={K_sweeps})"

    for s in seeds_list:
        k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
        _, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(N, d), dtype=jnp.float64)
        th = model.white_to_theta(w_0).astype(jnp.float32)
        lz = jnp.full((n,), math.log(0.5), dtype=jnp.float64)

        cks: List[Dict[str, Any]] = []
        cum_el = 0.0
        for c_idx in range(n_chunks):
            t_c0 = time.perf_counter()
            t_offset = jnp.int32(c_idx * checkpoint_every)
            th, lz, k_loop, acc_c, ess_ev_c, sl_ev_c = _run_chunk(
                th, lz, k_loop, t_offset
            )
            jax.block_until_ready(lz)
            cum_el += time.perf_counter() - t_c0

            step_now = (c_idx + 1) * checkpoint_every
            lz_np = np.asarray(lz, dtype=np.float64)
            evals_now = int(N + step_now * N * K_sweeps * 3)
            cks.append(
                {
                    "step": int(step_now),
                    "fit_elapsed_s": float(cum_el),
                    "evals": evals_now,
                    "log_z": lz_np.copy(),
                    "z": np.exp(lz_np),
                    "mean_accept": float(acc_c),
                    "ess_angle_evals_per_particle_sweep": float(
                        int(ess_ev_c) / float(checkpoint_every * K_sweeps * N)
                    ),
                    "slice_tau_evals_per_particle_sweep": float(
                        int(sl_ev_c) / float(checkpoint_every * K_sweeps * N)
                    ),
                }
            )

        out[s] = {
            "config_name": config_name,
            "kernel": "Blocked-ESS",
            "fold": int(fold),
            "fit_seed": int(s),
            "N": int(N),
            "K": int(K_sweeps),
            "T": int(T),
            "status": "completed",
            "z_final": cks[-1]["z"],
            "log_z_final": cks[-1]["log_z"],
            "theta_final": np.asarray(th, dtype=np.float32),
            "fit_elapsed_s": float(cks[-1]["fit_elapsed_s"]),
            "fit_evals": int(cks[-1]["evals"]),
            "mean_accept": float(np.mean([c["mean_accept"] for c in cks])),
            "ess_angle_evals_per_particle_sweep": float(
                np.mean([c["ess_angle_evals_per_particle_sweep"] for c in cks])
            ),
            "slice_tau_evals_per_particle_sweep": float(
                np.mean([c["slice_tau_evals_per_particle_sweep"] for c in cks])
            ),
            "pred_key": k_pred,
            "checkpoints": cks,
            "adaptation_metadata": {
                "scheme": "Blocked-ESS (Murray, Adams & MacKay 2010 + Slice log(tau) + 64-probe Blocked MALA)",
                "gaussian_block": "Joint ESS on (a / 2.5, u_{1:p}) caching v_cur and v_aux logits",
                "global_scale": "1D shrinkage slice sampler on log(tau) with scale Jacobian",
                "local_scales": f"Blocked MALA on ell_{{1:p}} = log(h_{{1:p}}) in {prims['n_blocks']} blocks of 64 (h_step={h_step}) with scale Jacobians",
            },
        }
    return out


def run_efp_pt_ghmc_meads_multi_seed(
    model: RegularizedHorseshoeLogisticModel,
    fold: int,
    fit_seeds: Sequence[int] = (11, 29, 47),
    N: int = 32,
    K_sweeps: int = 4,
    T: int = 20000,
    checkpoint_every: int = 1000,
    betas: Sequence[float] = PT_BETAS_DEFAULT,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    split_seed: int = 2026,
    prims: Optional[Dict[str, Any]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Run Replica-Exchange GHMC+MEADS (PT-GHMC+MEADS) for T outer iterations."""
    if prims is None:
        prims = make_fold_primitives(model)
    d = prims["d"]
    n = prims["n"]
    c_f64 = prims["c_f64"]
    eval_forward_f32 = prims["eval_forward_f32"]
    eval_grad_from_forward_f32 = prims["eval_grad_from_forward_f32"]
    meads_stats_fast = prims["meads_stats_fast"]
    ghmc_step_with_meads = prims["ghmc_step_with_meads"]

    betas_tuple = tuple(float(b) for b in betas)
    R = len(betas_tuple)
    betas_f32 = jnp.asarray(betas_tuple, dtype=jnp.float32)
    betas_f64 = jnp.asarray(betas_tuple, dtype=jnp.float64)
    log_N = math.log(float(N))

    @jax.jit
    def _swap_all_pairs(
        key: jax.Array,
        th_r: jnp.ndarray,
        mom_r: jnp.ndarray,
        v_r: jnp.ndarray,
        lphi_r: jnp.ndarray,
        lp_r: jnp.ndarray,
        S_z: jnp.ndarray,
    ):
        k01, k23, k12, k34 = jax.random.split(key, 4)
        perm = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[:, None], (R, N))

        def try_pair(k_p, perm_c, S_c, ia, ib):
            db = betas_f64[ib] - betas_f64[ia]
            dS = S_c[ia] - S_c[ib]
            log_a = db * dS
            acc = jnp.where(
                jnp.isnan(log_a),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))),
            )
            sw = jax.random.uniform(k_p, shape=(N,), dtype=jnp.float64) < acc
            pa = jnp.where(sw, perm_c[ib], perm_c[ia])
            pb = jnp.where(sw, perm_c[ia], perm_c[ib])
            Sa = jnp.where(sw, S_c[ib], S_c[ia])
            Sb = jnp.where(sw, S_c[ia], S_c[ib])
            perm_n = perm_c.at[ia].set(pa).at[ib].set(pb)
            S_n = S_c.at[ia].set(Sa).at[ib].set(Sb)
            return perm_n, S_n, jnp.mean(acc)

        perm, S_z, sw01 = try_pair(k01, perm, S_z, 0, 1)
        perm, S_z, sw23 = try_pair(k23, perm, S_z, 2, 3)
        perm, S_z, sw12 = try_pair(k12, perm, S_z, 1, 2)
        perm, S_z, sw34 = try_pair(k34, perm, S_z, 3, 4)

        p3 = perm[:, :, None]
        th_o = jnp.take_along_axis(th_r, p3, axis=0)
        mom_o = jnp.take_along_axis(mom_r, p3, axis=0)
        v_o = jnp.take_along_axis(v_r, p3, axis=0)
        lphi_o = jnp.take_along_axis(lphi_r, p3, axis=0)
        lp_o = jnp.take_along_axis(lp_r, perm, axis=0)
        return th_o, mom_o, v_o, lphi_o, lp_o, jnp.stack([sw01, sw12, sw23, sw34])

    eval_forward_all_levels = jax.jit(jax.vmap(eval_forward_f32))
    eval_grad_all_levels = jax.jit(
        jax.vmap(eval_grad_from_forward_f32, in_axes=(0, 0, 0, 0, None, 0))
    )
    meads_stats_all_levels = jax.jit(
        jax.vmap(meads_stats_fast, in_axes=(0, 0, None))
    )
    ghmc_step_all_levels = jax.jit(
        jax.vmap(
            ghmc_step_with_meads,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None, 0, 0, 0, 0),
        )
    )

    @jax.jit
    def _run_pt_chunk_single(th_r, mom_r, lz, key, t_offset):
        v_r0, lphi_r0, lp_r0 = eval_forward_all_levels(th_r)

        def outer_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, lz_c, k_c, ghmc_acc_sum, sw_pair_sum = carry
            t_glob = t_offset + t_idx
            lz_f32 = lz_c.astype(jnp.float32)

            lq_0, glq_0 = eval_grad_all_levels(
                th_c, v_c, lphi_c, lp_c, lz_f32, betas_f32
            )
            ps_r, ep_r, rh_r = meads_stats_all_levels(
                th_c, glq_0, t_glob * K_sweeps + 1
            )

            g_acc_k = jnp.float64(0.0)
            sw_k = jnp.zeros((4,), dtype=jnp.float64)
            for k_idx in range(K_sweeps):
                k_c, k_adv, k_sw = jax.random.split(k_c, 3)
                lvl_keys = jax.random.split(k_adv, R)
                if k_idx == 0:
                    lq_c, glq_c = lq_0, glq_0
                else:
                    lq_c, glq_c = eval_grad_all_levels(
                        th_c, v_c, lphi_c, lp_c, lz_f32, betas_f32
                    )

                th_c, mom_c, v_c, lphi_c, lp_c, _, _, acc_lvls = ghmc_step_all_levels(
                    lvl_keys,
                    th_c,
                    mom_c,
                    v_c,
                    lphi_c,
                    lp_c,
                    lq_c,
                    glq_c,
                    lz_f32,
                    ps_r,
                    ep_r,
                    rh_r,
                    betas_f32,
                )
                S_z = c_f64 * jnp.sum(
                    jnp.exp(lphi_c - lz_f32[None, None, :]), axis=2, dtype=jnp.float64
                )
                th_c, mom_c, v_c, lphi_c, lp_c, sw_vec = _swap_all_pairs(
                    k_sw, th_c, mom_c, v_c, lphi_c, lp_c, S_z
                )
                g_acc_k = g_acc_k + jnp.mean(acc_lvls)
                sw_k = sw_k + sw_vec

            # Only b = 1 particles (index R - 1 = 4) enter the EFP update
            lmu_hat = (
                jax.scipy.special.logsumexp(lphi_c[R - 1].astype(jnp.float64), axis=0)
                - log_N
            )
            alpha_t = gain_a / (t_glob.astype(jnp.float64) + gain_b)
            lz_next = jnp.log(
                (1.0 - alpha_t) * jnp.exp(lz_c) + alpha_t * jnp.exp(lmu_hat)
            )
            return (
                th_c,
                mom_c,
                v_c,
                lphi_c,
                lp_c,
                lz_next,
                k_c,
                ghmc_acc_sum + g_acc_k / float(K_sweeps),
                sw_pair_sum + sw_k / float(K_sweeps),
            )

        init_outer = (
            th_r,
            mom_r,
            v_r0,
            lphi_r0,
            lp_r0,
            lz,
            key,
            jnp.float64(0.0),
            jnp.zeros((4,), dtype=jnp.float64),
        )
        th_o, mom_o, _, _, _, lz_o, key_o, g_acc_tot, sw_tot = jax.lax.fori_loop(
            0, checkpoint_every, outer_body, init_outer
        )
        return (
            th_o,
            mom_o,
            lz_o,
            key_o,
            g_acc_tot / float(checkpoint_every),
            sw_tot / float(checkpoint_every),
        )

    seeds_list = [int(s) for s in fit_seeds]
    n_chunks = T // checkpoint_every
    out: Dict[int, Dict[str, Any]] = {}
    config_name = f"PT-GHMC+MEADS (N={N}, K={K_sweeps})"

    for s in seeds_list:
        k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
        k_mom, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(R, N, d), dtype=jnp.float64)
        th_r = (
            model.white_to_theta(w_0.reshape(R * N, d))
            .reshape(R, N, d)
            .astype(jnp.float32)
        )
        mom_r = jax.random.normal(k_mom, shape=(R, N, d), dtype=jnp.float32)
        lz = jnp.full((n,), math.log(0.5), dtype=jnp.float64)

        cks: List[Dict[str, Any]] = []
        cum_el = 0.0
        for c_idx in range(n_chunks):
            t_c0 = time.perf_counter()
            t_offset = jnp.int32(c_idx * checkpoint_every)
            th_r, mom_r, lz, k_loop, g_acc_c, sw_c = _run_pt_chunk_single(
                th_r, mom_r, lz, k_loop, t_offset
            )
            jax.block_until_ready(lz)
            cum_el += time.perf_counter() - t_c0

            step_now = (c_idx + 1) * checkpoint_every
            lz_np = np.asarray(lz, dtype=np.float64)
            sw_np = np.asarray(sw_c, dtype=np.float64)
            evals_now = int(R * N + step_now * R * N * K_sweeps)
            cks.append(
                {
                    "step": int(step_now),
                    "fit_elapsed_s": float(cum_el),
                    "evals": evals_now,
                    "log_z": lz_np.copy(),
                    "z": np.exp(lz_np),
                    "mean_accept": float(g_acc_c),
                    "swap_accept_mean": float(np.mean(sw_np)),
                    "swap_accept_pairs": {
                        "0.00<->0.25": float(sw_np[0]),
                        "0.25<->0.50": float(sw_np[1]),
                        "0.50<->0.75": float(sw_np[2]),
                        "0.75<->1.00": float(sw_np[3]),
                    },
                }
            )

        pair_keys = ("0.00<->0.25", "0.25<->0.50", "0.50<->0.75", "0.75<->1.00")
        mean_pairs = {
            pk: float(np.mean([c["swap_accept_pairs"][pk] for c in cks]))
            for pk in pair_keys
        }
        out[s] = {
            "config_name": config_name,
            "kernel": "PT-GHMC+MEADS",
            "fold": int(fold),
            "fit_seed": int(s),
            "N": int(N),
            "K": int(K_sweeps),
            "T": int(T),
            "betas": list(betas_tuple),
            "status": "completed",
            "z_final": cks[-1]["z"],
            "log_z_final": cks[-1]["log_z"],
            "theta_final": np.asarray(th_r[R - 1], dtype=np.float32),
            "fit_elapsed_s": float(cks[-1]["fit_elapsed_s"]),
            "fit_evals": int(cks[-1]["evals"]),
            "mean_accept": float(np.mean([c["mean_accept"] for c in cks])),
            "swap_accept_mean": float(np.mean([c["swap_accept_mean"] for c in cks])),
            "swap_accept_by_pair": mean_pairs,
            "pred_key": k_pred,
            "checkpoints": cks,
            "adaptation_metadata": {
                "scheme": "Replica-Exchange GHMC+MEADS (Earl & Deem 2005 + Hoffman & Sountsov 2022)",
                "inverse_temperatures": list(betas_tuple),
                "swap_schedule": "Adjacent Metropolis swaps on (0,1),(2,3) and (1,2),(3,4) each sweep; only b=1 particles enter EFP update",
                "mean_swap_acceptance": float(np.mean([c["swap_accept_mean"] for c in cks])),
                "swap_acceptance_by_pair": mean_pairs,
            },
        }
    return out


# ---------------------------------------------------------------------------
# 3. Independent Frozen-Target Certificate & Held-Out Predictive NLL Scorer
# ---------------------------------------------------------------------------

def build_frozen_cert_and_pred_samplers(
    model: RegularizedHorseshoeLogisticModel,
    prims: Dict[str, Any],
    K_chains: int = 32,
    B_bridge: int = 250,
    B_equil: int = 650,
    M_samples: int = 250,
    thin: int = 2,
):
    """Build compiled independent frozen-target samplers for certificate and test NLL."""
    d = prims["d"]
    eval_forward_f32 = prims["eval_forward_f32"]
    eval_grad_from_forward_f32 = prims["eval_grad_from_forward_f32"]
    meads_stats_fast = prims["meads_stats_fast"]
    ghmc_step_with_meads = prims["ghmc_step_with_meads"]
    eval_test_log_c14 = prims["eval_test_log_c14"]
    lz_prev_f32 = prims["lz_prev_f32"]
    log_tau0_f32 = prims["log_tau0_f32"]

    def _run_warmup(lz_targ_f32, k_init, k_mom, k_b, k_e):
        w_r = jax.random.normal(k_init, shape=(K_chains, d), dtype=jnp.float64)
        th0 = model.white_to_theta(w_r).astype(jnp.float32)
        th0 = th0.at[:, -1].set(
            log_tau0_f32
            + np.float32(0.70)
            + np.float32(0.15) * w_r[:, -1].astype(jnp.float32)
        )
        mom0 = jax.random.normal(k_mom, shape=(K_chains, d), dtype=jnp.float32)

        v0, lphi0, lp0 = eval_forward_f32(th0)

        def bridge_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, k_c = carry
            w_t = (t_idx + 1).astype(jnp.float32) / np.float32(B_bridge)
            lz_curr = (np.float32(1.0) - w_t) * lz_prev_f32 + w_t * lz_targ_f32
            lq_c, glq_c = eval_grad_from_forward_f32(
                th_c, v_c, lphi_c, lp_c, lz_curr
            )
            ps, ep, rh = meads_stats_fast(th_c, glq_c, t_idx + 1)
            k_c, sk = jax.random.split(k_c)
            th_n, mom_n, v_n, lphi_n, lp_n, _, _, _ = ghmc_step_with_meads(
                sk, th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, lz_curr, ps, ep, rh
            )
            return (th_n, mom_n, v_n, lphi_n, lp_n, k_c)

        th_b, mom_b, v_b, lphi_b, lp_b, _ = jax.lax.fori_loop(
            0, B_bridge, bridge_body, (th0, mom0, v0, lphi0, lp0, k_b)
        )

        lq_b, glq_b = eval_grad_from_forward_f32(
            th_b, v_b, lphi_b, lp_b, lz_targ_f32
        )

        def equil_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, k_c = carry
            ps, ep, rh = meads_stats_fast(th_c, glq_c, B_bridge + t_idx + 1)
            k_c, sk = jax.random.split(k_c)
            th_n, mom_n, v_n, lphi_n, lp_n, lq_n, glq_n, _ = ghmc_step_with_meads(
                sk,
                th_c,
                mom_c,
                v_c,
                lphi_c,
                lp_c,
                lq_c,
                glq_c,
                lz_targ_f32,
                ps,
                ep,
                rh,
            )
            return (th_n, mom_n, v_n, lphi_n, lp_n, lq_n, glq_n, k_c)

        ec = jax.lax.fori_loop(
            0,
            B_equil,
            equil_body,
            (th_b, mom_b, v_b, lphi_b, lp_b, lq_b, glq_b, k_e),
        )
        ps_f, ep_f, rh_f = meads_stats_fast(
            ec[0], ec[6], jnp.int32(B_bridge + B_equil)
        )
        return ec[:7], ps_f, ep_f, rh_f

    @jax.jit
    def sample_cert_only(lz_target: jnp.ndarray, key: jax.Array):
        k_init, k_mom, k_b, k_e, k_s = jax.random.split(key, 5)
        lz_targ_f32 = lz_target.astype(jnp.float32)
        ec7, ps_f, ep_f, rh_f = _run_warmup(lz_targ_f32, k_init, k_mom, k_b, k_e)

        def samp_body(carry, sk):
            th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c = carry
            k_curr = sk
            for _ in range(thin):
                k_curr, sk_in = jax.random.split(k_curr)
                th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, _ = ghmc_step_with_meads(
                    sk_in,
                    th_c,
                    mom_c,
                    v_c,
                    lphi_c,
                    lp_c,
                    lq_c,
                    glq_c,
                    lz_targ_f32,
                    ps_f,
                    ep_f,
                    rh_f,
                )
            return (th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c), jnp.exp(lphi_c)

        _, phi_h = jax.lax.scan(
            samp_body, ec7, jax.random.split(k_s, M_samples)
        )
        return jnp.swapaxes(phi_h, 0, 1)

    @jax.jit
    def sample_cert_and_test(lz_target: jnp.ndarray, key: jax.Array):
        k_init, k_mom, k_b, k_e, k_s = jax.random.split(key, 5)
        lz_targ_f32 = lz_target.astype(jnp.float32)
        ec7, ps_f, ep_f, rh_f = _run_warmup(lz_targ_f32, k_init, k_mom, k_b, k_e)

        def samp_body(carry, sk):
            th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c = carry
            k_curr = sk
            for _ in range(thin):
                k_curr, sk_in = jax.random.split(k_curr)
                th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, _ = ghmc_step_with_meads(
                    sk_in,
                    th_c,
                    mom_c,
                    v_c,
                    lphi_c,
                    lp_c,
                    lq_c,
                    glq_c,
                    lz_targ_f32,
                    ps_f,
                    ep_f,
                    rh_f,
                )
            lp_te = eval_test_log_c14(th_c)
            return (th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c), (
                jnp.exp(lphi_c),
                lp_te,
            )

        _, (phi_h, te_h) = jax.lax.scan(
            samp_body, ec7, jax.random.split(k_s, M_samples)
        )
        return jnp.swapaxes(phi_h, 0, 1), jnp.swapaxes(te_h, 0, 1)

    evals_per_call = int(K_chains * (1 + B_bridge + B_equil + thin * M_samples))
    return {
        "sample_cert_only": sample_cert_only,
        "sample_cert_and_test": sample_cert_and_test,
        "evals_per_call": evals_per_call,
        "K_chains": K_chains,
        "B_bridge": B_bridge,
        "B_equil": B_equil,
        "M_samples": M_samples,
        "thin": thin,
    }


def compute_extended_certificate(
    z: np.ndarray,
    phi_draws: np.ndarray,
    z_ref: Optional[np.ndarray] = None,
    num_checkpoints_in_family: int = 20,
    confidence_level: float = 0.95,
    num_batches_per_chain: int = 5,
    max_acceptable_rhat: float = 1.15,
) -> Dict[str, Any]:
    """Compute standard PrO certificate plus simultaneous upper bound U_G_simultaneous_ci
    (which evaluates the simultaneous Student-t upper bound whenever min_lower_endpoint > 0,
    even if split-Rhat exceeds 1.15, while preserving the strict bound_resolved flag).
    """
    cert = evaluate_pro_certificate(
        z=z,
        phi_draws=phi_draws,
        z_ref=z_ref,
        confidence_level=confidence_level,
        num_checkpoints_in_family=num_checkpoints_in_family,
        num_batches_per_chain=num_batches_per_chain,
        max_acceptable_rhat=max_acceptable_rhat,
    )
    draws = np.asarray(phi_draws, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    K, M, n = draws.shape
    chain_means = np.mean(draws, axis=1)
    mu_hat = np.mean(chain_means, axis=0)

    B_bm = max(1, min(int(num_batches_per_chain), M // 4))
    batch_len = M // B_bm
    trimmed = draws[:, : B_bm * batch_len, :].reshape(K, B_bm, batch_len, n)
    batch_means = np.mean(trimmed, axis=2).reshape(K * B_bm, n)
    se_bm = np.std(batch_means, axis=0, ddof=1) / math.sqrt(float(K * B_bm))
    se_chain = np.std(chain_means, axis=0, ddof=1) / math.sqrt(float(K))
    se_coord = np.maximum(se_bm, se_chain)
    df = max(K * B_bm - 1, 1)

    alpha_total = 1.0 - float(confidence_level)
    m_tests = max(1, int(n) * max(1, int(num_checkpoints_in_family)))
    alpha_per_tail = alpha_total / float(2 * m_tests)
    t_crit = float(student_t.ppf(1.0 - alpha_per_tail, df=df))

    ell = mu_hat - t_crit * se_coord
    u = mu_hat + t_crit * se_coord
    min_ell = float(np.min(ell))

    if min_ell > 0.0:
        u_l = np.log(ell) - np.log(z_arr)
        u_u = np.log(u) - np.log(z_arr)
        h_l = np.expm1(u_l) - u_l
        h_u = np.expm1(u_u) - u_u
        ug_sim = float(np.mean(np.maximum(h_l, h_u)))
    else:
        ug_sim = float("nan")

    cert["U_G_simultaneous_ci"] = ug_sim
    return cert


def evaluate_seed_run_checkpoints_and_predictions(
    seed_run: Dict[str, Any],
    samplers: Dict[str, Any],
    y_test: np.ndarray,
    z_ref: Optional[np.ndarray] = None,
    num_checkpoints_in_family: int = 20,
    base_eval_seed: int = 70000,
) -> Dict[str, Any]:
    """Evaluate all 20 checkpoints and terminal held-out NLL for a single (config, seed) run."""
    cks = seed_run["checkpoints"]
    n_cks = len(cks)
    sample_cert_only = samplers["sample_cert_only"]
    sample_cert_and_test = samplers["sample_cert_and_test"]
    evals_per_call = samplers["evals_per_call"]

    fold = int(seed_run["fold"])
    fit_seed = int(seed_run["fit_seed"])
    cfg_hash = sum(ord(ch) for ch in seed_run["config_name"]) % 997

    ck_records: List[Dict[str, Any]] = []
    pred_scores: Optional[Dict[str, Any]] = None
    pred_elapsed_s = 0.0

    for idx, ck in enumerate(cks):
        is_terminal = idx == (n_cks - 1)
        step = int(ck["step"])
        ev_seed = (
            base_eval_seed
            + fold * 100000
            + fit_seed * 1000
            + cfg_hash * 37
            + (idx + 1)
        )
        ev_key = jax.random.PRNGKey(int(ev_seed))
        lz_jnp = jnp.asarray(ck["log_z"], dtype=jnp.float64)

        t0 = time.perf_counter()
        if is_terminal:
            phi_d, te_d = sample_cert_and_test(lz_jnp, ev_key)
            jax.block_until_ready(phi_d)
            cert_el = time.perf_counter() - t0
            pred_elapsed_s = cert_el
            phi_np = np.asarray(phi_d, dtype=np.float64)
            te_np = np.asarray(te_d, dtype=np.float64)
            pred_scores = score_predictions_from_log_c14_draws(te_np, y_test)
        else:
            phi_d = sample_cert_only(lz_jnp, ev_key)
            jax.block_until_ready(phi_d)
            cert_el = time.perf_counter() - t0
            phi_np = np.asarray(phi_d, dtype=np.float64)

        cert = compute_extended_certificate(
            z=ck["z"],
            phi_draws=phi_np,
            z_ref=z_ref,
            num_checkpoints_in_family=num_checkpoints_in_family,
        )
        ck_records.append(
            {
                "step": step,
                "fit_elapsed_s": float(ck["fit_elapsed_s"]),
                "cert_elapsed_s": float(cert_el),
                "fit_evals": int(ck["evals"]),
                "cert_evals": int(evals_per_call),
                "mean_accept": float(ck["mean_accept"]),
                "certificate": cert,
            }
        )

    seed_run["checkpoint_certificates"] = ck_records
    seed_run["certificate"] = ck_records[-1]["certificate"]
    seed_run["predictions"] = pred_scores
    seed_run["pred_sampling_elapsed_s"] = float(pred_elapsed_s)
    seed_run["pred_evals"] = int(evals_per_call)
    seed_run["total_elapsed_s"] = float(seed_run["fit_elapsed_s"] + pred_elapsed_s)
    seed_run["total_evals"] = int(seed_run["fit_evals"] + evals_per_call)
    return seed_run


# ---------------------------------------------------------------------------
# 4. Decision Rule Ranking Across Configurations & Seeds
# ---------------------------------------------------------------------------

def summarize_and_rank_configurations(
    config_runs: Dict[str, Dict[int, Dict[str, Any]]],
    thresh_1: float = 1e-3,
    thresh_2: float = 5e-5,
) -> Dict[str, Any]:
    """Apply the MILE_EFP_outer_iterations.md decision rule across all configurations:
      - Report first checkpoint with U_G <= 1e-3 and with U_G <= 5e-5 (using simultaneous
        bounds across checkpoints).
      - Rank by median iterations to the first threshold across seeds, counting misses as
        +inf and flagging unresolved certificates. Report ties.
      - Also report first checkpoint with G_hat <= 1e-3 and G_hat <= 5e-5, min G_hat, and
        terminal G_hat / R_hat / NLL for full diagnostic transparency.
    """
    summaries: Dict[str, Dict[str, Any]] = {}

    for cfg_name, seed_dict in config_runs.items():
        seeds = sorted(seed_dict.keys())
        first_ug_1e3_per_seed: Dict[int, float] = {}
        first_ug_5e5_per_seed: Dict[int, float] = {}
        first_ug_sim_1e3_per_seed: Dict[int, float] = {}
        first_ghat_1e3_per_seed: Dict[int, float] = {}
        first_ghat_5e5_per_seed: Dict[int, float] = {}
        min_ghat_per_seed: Dict[int, float] = {}
        min_ghat_step_per_seed: Dict[int, int] = {}
        term_ghat_per_seed: Dict[int, float] = {}
        term_rhat_per_seed: Dict[int, float] = {}
        n_resolved_cks_per_seed: Dict[int, int] = {}
        n_pos_ell_cks_per_seed: Dict[int, int] = {}

        for s in seeds:
            cks = seed_dict[s]["checkpoint_certificates"]
            f_ug1 = float("inf")
            f_ug2 = float("inf")
            f_ugs1 = float("inf")
            f_gh1 = float("inf")
            f_gh2 = float("inf")
            min_g = float("inf")
            min_g_st = int(cks[-1]["step"])
            n_res = 0
            n_pos = 0

            for ck in cks:
                st = int(ck["step"])
                c = ck["certificate"]
                gh = float(c["G_hat"])
                ug = float(c["U_G"])
                ugs = float(c.get("U_G_simultaneous_ci", float("nan")))
                resolved = bool(c["bound_resolved"])
                if resolved:
                    n_res += 1
                    if math.isfinite(ug) and ug <= thresh_1 and math.isinf(f_ug1):
                        f_ug1 = float(st)
                    if math.isfinite(ug) and ug <= thresh_2 and math.isinf(f_ug2):
                        f_ug2 = float(st)
                if float(c.get("min_lower_endpoint", -1.0)) > 0.0:
                    n_pos += 1
                    if math.isfinite(ugs) and ugs <= thresh_1 and math.isinf(f_ugs1):
                        f_ugs1 = float(st)
                if math.isfinite(gh):
                    if gh <= thresh_1 and math.isinf(f_gh1):
                        f_gh1 = float(st)
                    if gh <= thresh_2 and math.isinf(f_gh2):
                        f_gh2 = float(st)
                    if gh < min_g:
                        min_g = gh
                        min_g_st = st

            first_ug_1e3_per_seed[s] = f_ug1
            first_ug_5e5_per_seed[s] = f_ug2
            first_ug_sim_1e3_per_seed[s] = f_ugs1
            first_ghat_1e3_per_seed[s] = f_gh1
            first_ghat_5e5_per_seed[s] = f_gh2
            min_ghat_per_seed[s] = min_g
            min_ghat_step_per_seed[s] = min_g_st
            term_ghat_per_seed[s] = float(cks[-1]["certificate"]["G_hat"])
            term_rhat_per_seed[s] = float(cks[-1]["certificate"]["R_hat"])
            n_resolved_cks_per_seed[s] = n_res
            n_pos_ell_cks_per_seed[s] = n_pos

        med_ug_1e3 = float(np.median(list(first_ug_1e3_per_seed.values())))
        med_ug_5e5 = float(np.median(list(first_ug_5e5_per_seed.values())))
        med_ghat_1e3 = float(np.median(list(first_ghat_1e3_per_seed.values())))
        med_ghat_5e5 = float(np.median(list(first_ghat_5e5_per_seed.values())))
        mean_min_ghat = float(np.mean(list(min_ghat_per_seed.values())))
        se_min_ghat = float(
            np.std(list(min_ghat_per_seed.values()), ddof=1) / math.sqrt(len(seeds))
            if len(seeds) > 1
            else 0.0
        )
        mean_term_ghat = float(np.mean(list(term_ghat_per_seed.values())))
        se_term_ghat = float(
            np.std(list(term_ghat_per_seed.values()), ddof=1) / math.sqrt(len(seeds))
            if len(seeds) > 1
            else 0.0
        )
        mean_term_rhat = float(np.mean(list(term_rhat_per_seed.values())))

        total_cks = sum(len(seed_dict[s]["checkpoint_certificates"]) for s in seeds)
        tot_resolved = sum(n_resolved_cks_per_seed.values())
        tot_pos_ell = sum(n_pos_ell_cks_per_seed.values())

        # Aggregate held-out predictions across seeds on this fold
        pat_nlls = np.stack(
            [seed_dict[s]["predictions"]["patient_nll"] for s in seeds], axis=0
        )
        mean_pat_nll = np.mean(pat_nlls, axis=0)
        nll_pooled_seeds = [
            float(seed_dict[s]["predictions"]["nll_pooled"]) for s in seeds
        ]
        nll_c13_seeds = [float(seed_dict[s]["predictions"]["nll_c13"]) for s in seeds]
        nll_c14_seeds = [float(seed_dict[s]["predictions"]["nll_c14"]) for s in seeds]

        s0_run = seed_dict[seeds[0]]
        summaries[cfg_name] = {
            "config_name": cfg_name,
            "kernel": s0_run["kernel"],
            "N": int(s0_run["N"]),
            "K": int(s0_run["K"]),
            "T": int(s0_run["T"]),
            "median_iter_U_G_le_1e3": med_ug_1e3,
            "median_iter_U_G_le_5e5": med_ug_5e5,
            "median_iter_G_hat_le_1e3": med_ghat_1e3,
            "median_iter_G_hat_le_5e5": med_ghat_5e5,
            "first_step_U_G_le_1e3_by_seed": {
                str(k): v for k, v in first_ug_1e3_per_seed.items()
            },
            "first_step_U_G_le_5e5_by_seed": {
                str(k): v for k, v in first_ug_5e5_per_seed.items()
            },
            "first_step_U_G_sim_le_1e3_by_seed": {
                str(k): v for k, v in first_ug_sim_1e3_per_seed.items()
            },
            "first_step_G_hat_le_1e3_by_seed": {
                str(k): v for k, v in first_ghat_1e3_per_seed.items()
            },
            "first_step_G_hat_le_5e5_by_seed": {
                str(k): v for k, v in first_ghat_5e5_per_seed.items()
            },
            "min_G_hat_by_seed": {str(k): v for k, v in min_ghat_per_seed.items()},
            "min_G_hat_step_by_seed": {
                str(k): v for k, v in min_ghat_step_per_seed.items()
            },
            "min_G_hat_mean": mean_min_ghat,
            "min_G_hat_se": se_min_ghat,
            "terminal_G_hat_by_seed": {
                str(k): v for k, v in term_ghat_per_seed.items()
            },
            "terminal_G_hat_mean": mean_term_ghat,
            "terminal_G_hat_se": se_term_ghat,
            "terminal_R_hat_mean": mean_term_rhat,
            "n_resolved_checkpoints": int(tot_resolved),
            "n_positive_lower_endpoint_checkpoints": int(tot_pos_ell),
            "n_total_checkpoints": int(total_cks),
            "unresolved_certificate_flag": bool(tot_resolved < total_cks),
            "nll_pooled_mean": float(np.mean(nll_pooled_seeds)),
            "nll_pooled_se": float(
                np.std(nll_pooled_seeds, ddof=1) / math.sqrt(len(seeds))
                if len(seeds) > 1
                else 0.0
            ),
            "nll_c13_mean": float(np.mean(nll_c13_seeds)),
            "nll_c14_mean": float(np.mean(nll_c14_seeds)),
            "seed_averaged_patient_nll_pooled": float(np.mean(mean_pat_nll)),
            "fit_elapsed_s_mean": float(
                np.mean([seed_dict[s]["fit_elapsed_s"] for s in seeds])
            ),
            "fit_evals_mean": int(
                round(float(np.mean([seed_dict[s]["fit_evals"] for s in seeds])))
            ),
            "mean_accept": float(
                np.mean([seed_dict[s]["mean_accept"] for s in seeds])
            ),
            "swap_accept_mean": (
                float(np.mean([seed_dict[s]["swap_accept_mean"] for s in seeds]))
                if "swap_accept_mean" in s0_run
                else None
            ),
            "swap_accept_by_pair": s0_run.get("swap_accept_by_pair", None),
            "adaptation_metadata": s0_run.get("adaptation_metadata", {}),
        }

    # Primary sort key: median_iter_U_G_le_1e3, then median_iter_U_G_le_5e5, then median_iter_G_hat_le_1e3, then min_G_hat_mean
    ranked_names = sorted(
        summaries.keys(),
        key=lambda name: (
            summaries[name]["median_iter_U_G_le_1e3"],
            summaries[name]["median_iter_U_G_le_5e5"],
            summaries[name]["median_iter_G_hat_le_1e3"],
            summaries[name]["min_G_hat_mean"],
        ),
    )

    # Identify ties on the primary decision criterion (median_iter_U_G_le_1e3, median_iter_U_G_le_5e5)
    primary_ties: Dict[str, List[str]] = {}
    for name in ranked_names:
        k1 = summaries[name]["median_iter_U_G_le_1e3"]
        k2 = summaries[name]["median_iter_U_G_le_5e5"]
        key_str = f"U_G<=1e-3:{k1}, U_G<=5e-5:{k2}"
        primary_ties.setdefault(key_str, []).append(name)

    for rank_idx, name in enumerate(ranked_names, start=1):
        summaries[name]["rank"] = rank_idx
        k1 = summaries[name]["median_iter_U_G_le_1e3"]
        k2 = summaries[name]["median_iter_U_G_le_5e5"]
        key_str = f"U_G<=1e-3:{k1}, U_G<=5e-5:{k2}"
        tied_group = primary_ties[key_str]
        summaries[name]["tied_on_U_G_thresholds_with"] = [
            other for other in tied_group if other != name
        ]

    return {
        "ranked_config_names": ranked_names,
        "configs": summaries,
        "ties_on_U_G_thresholds": {
            k: v for k, v in primary_ties.items() if len(v) > 1
        },
    }
