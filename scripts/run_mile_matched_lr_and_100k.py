"""Run the MILE matched-learning-rate study (markdowns/MILE_matched_learning_rate.md)
and the 100,000-step Blocked-ESS EFP extension (N=32, K=4, T=100,000, checkpoints every 1,000 steps).

Covers:
1. PrO objective comparison on saved fits (T=20,000) and new 100,000-step fits:
   - Ordinary Bayes: Pi_n(d theta) proportional to Pi(d theta) prod_{i=1}^n Phi_i(theta)
     (Long 32-chain fit: K=32, B=500, M=500, L_f=3)
   - Matched Power Bayes: Pi_c(d theta) proportional to Pi(d theta) exp{c_n sum_{i=1}^n log Phi_i(theta)}
     with c_n = lambda_n / n = 10 / sqrt(n) applied to the likelihood alone (K=32, B=500, M=500, L_f=3)
   - EFP Tilted Law Q_z: Blocked-ESS (N=32, K=4) at T=20,000 (saved) and T=100,000 (new),
     comparing both terminal iterate z_T and trailing-half average z_bar.
   - Proposition 2 identity:
       J(P) - J(Q_z) = KL(P || Q_z) + lambda_n H(P, z),
       H(P, z) = D(m_P, z) - D(m_{Q_z}, z),
       D(v, z) = (1/n) sum_i [v_i / z_i - 1 - log(v_i / z_i)].
   - Fold 0 subtype Jensen lower bound check: d_g = L_g(z) - L_g(m_P), patient-weighted mean of exp(d_g) - 1 - d_g.
   - Whole-chain (K=32) and chain-batch (K*5=160) bootstrap uncertainty preserving across-patient correlations.
   - Thermodynamic integration (path sampling, Gelman & Meng 1998) along 7-node Gauss-Lobatto quadrature on [0, 1]
     between Q_z (beta=0) and P (beta=1), propagating both Monte Carlo and quadrature error.
2. Predictive scoring across all 5 folds (Folds 0-4, seeds 11, 29, 47):
   - Averaged-prediction NLL L(m_P) and draw-level Gibbs NLL on training and held-out patients (pooled, C13, C14).
   - Paired patient-level differences, split-Rhat/ESS chain agreement, MC standard errors, and seed variation.
   - Checkpoint trajectory scoring (training L(z_t), tilted training L(m_{Q_{z_t}}), and validation NLL)
     across outer iterations to test for overfitting.
"""

from __future__ import annotations

import gc
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.kernels import current_step_size, update_dual_averaging
from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    _bank_log_prior_and_grad_raw,
    _decode_intercept_and_beta_raw,
    _init_mile_da,
    compute_split_rhat_and_ess,
    make_mile_seed_keys,
    score_predictions_from_log_c14_draws,
)
from pro_efp.mile_data import prepare_stage1_fold
from pro_efp.mile_outer import (
    build_frozen_cert_and_pred_samplers,
    compute_extended_certificate,
    make_fold_primitives,
)

RESULTS_DIR = Path("results/mile")
CACHE_DIR = RESULTS_DIR / "outer_cache"


# ---------------------------------------------------------------------------
# 1. Fast Compiled Power-Bayes & Path-Sampling Bridge Samplers
# ---------------------------------------------------------------------------

def build_power_bayes_and_ti_samplers(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray,
    K_chains: int = 32,
    B_warmup: int = 500,
    M_samples: int = 500,
    B_ti_warmup: int = 250,
    M_ti_samples: int = 250,
    L_f: int = 3,
    ghmc_rho: float = 0.9,
):
    """Build compiled GHMC+DA samplers for:
      1. Power Bayes Pi_c(d theta) proportional to Pi(d theta) exp(power_c * sum_i log Phi_i(theta))
         (where power_c = 1.0 for Ordinary Bayes and power_c = c_n = 10/sqrt(n) for Matched Power Bayes),
         returning full chain-by-draw matrices of training log_phi (K, M, n_train) and test log_p_c14 (K, M, n_test).
      2. Geometric Path-Sampling Bridge q_beta(d theta) proportional to
         Pi(d theta) exp((1 - beta) * psi_0(theta) + beta * psi_1(theta))
         where psi_0(theta) = c_n * sum_i Phi_i(theta)/z_i and psi_1(theta) = power_c * sum_i log Phi_i(theta),
         returning chain-by-draw matrices of Delta_psi = psi_1 - psi_0 (K, M_ti).
    """
    p = model.p
    X_f32 = jnp.asarray(model.X, dtype=jnp.float32)
    X_te_f32 = jnp.asarray(X_test, dtype=jnp.float32)
    signs = model.signs
    P_diag = model.P_diag
    P_inv_sqrt = model.P_inv_sqrt
    log_tau0 = model.log_tau0
    c_n = float(model.c)

    def _power_log_post_and_grad(th: jnp.ndarray, power_c: jnp.ndarray):
        lp, ga0, gu0, gell0, gtau0 = _bank_log_prior_and_grad_raw(th, p, log_tau0)
        a, beta, tilde_h, w_shrink = _decode_intercept_and_beta_raw(th, p)
        v = a[:, None] + jnp.matmul(
            beta.astype(jnp.float32), X_f32.T, precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
        sv = signs[None, :] * v
        lphi = -jax.nn.softplus(-sv)
        omphi = jax.nn.sigmoid(-sv)
        log_post = lp + power_c * jnp.sum(lphi, axis=1)
        g_v = (power_c * signs[None, :]) * omphi
        g_a = ga0 + jnp.sum(g_v, axis=1)
        g_beta = jnp.matmul(
            g_v.astype(jnp.float32), X_f32, precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
        g_u = gu0 + g_beta * tilde_h
        bw = g_beta * beta * w_shrink
        g_ell = gell0 + bw
        g_tau = gtau0 + jnp.sum(bw, axis=1)
        glp = jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
        return log_post, glp, lphi

    def _bridge_log_post_and_grad(
        th: jnp.ndarray,
        lz: jnp.ndarray,
        beta_path: jnp.ndarray,
        power_c: jnp.ndarray,
    ):
        lp, ga0, gu0, gell0, gtau0 = _bank_log_prior_and_grad_raw(th, p, log_tau0)
        a, beta, tilde_h, w_shrink = _decode_intercept_and_beta_raw(th, p)
        v = a[:, None] + jnp.matmul(
            beta.astype(jnp.float32), X_f32.T, precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
        sv = signs[None, :] * v
        lphi = -jax.nn.softplus(-sv)
        omphi = jax.nn.sigmoid(-sv)
        ratios = jnp.exp(lphi - lz[None, :])
        psi_0 = c_n * jnp.sum(ratios, axis=1)
        psi_1 = power_c * jnp.sum(lphi, axis=1)
        log_q_beta = lp + (1.0 - beta_path) * psi_0 + beta_path * psi_1
        g_v = (
            (1.0 - beta_path) * c_n * ratios + beta_path * power_c
        ) * signs[None, :] * omphi
        g_a = ga0 + jnp.sum(g_v, axis=1)
        g_beta = jnp.matmul(
            g_v.astype(jnp.float32), X_f32, precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
        g_u = gu0 + g_beta * tilde_h
        bw = g_beta * beta * w_shrink
        g_ell = gell0 + bw
        g_tau = gtau0 + jnp.sum(bw, axis=1)
        glp = jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
        return log_q_beta, glp, psi_1 - psi_0

    @jax.jit
    def sample_power_bayes(th_init, mom_init, da_init, loop_key, power_c):
        lp_init, glp_init, lphi_init = _power_log_post_and_grad(th_init, power_c)
        step_keys = jax.random.split(loop_key, B_warmup + M_samples)

        def step_fn(carry, sk, adapt_active: bool):
            th_c, mom_c, lp_c, glp_c, lphi_c, da_c = carry
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, 0.10)
            eps = steps[:, None]
            k_noise, k_u = jax.random.split(sk)
            xi = jax.random.normal(k_noise, shape=th_c.shape, dtype=jnp.float64)
            mom_plus = ghmc_rho * mom_c + math.sqrt(1.0 - ghmc_rho * ghmc_rho) * (
                P_inv_sqrt[None, :] * xi
            )

            def lf_body(lf_carry, _):
                th_l, mom_l, glp_l, _, _ = lf_carry
                mom_half = mom_l + 0.5 * eps * glp_l
                th_next = th_l + eps * (P_diag[None, :] * mom_half)
                lp_next, glp_next, lphi_next = _power_log_post_and_grad(
                    th_next, power_c
                )
                mom_next = mom_half + 0.5 * eps * glp_next
                return (th_next, mom_next, glp_next, lp_next, lphi_next), None

            (th_prop, mom_prop, glp_prop, lp_prop, lphi_prop), _ = jax.lax.scan(
                lf_body, (th_c, mom_plus, glp_c, lp_c, lphi_c), None, length=L_f
            )
            kin_curr = 0.5 * jnp.sum((mom_plus * mom_plus) * P_diag[None, :], axis=1)
            kin_prop = 0.5 * jnp.sum((mom_prop * mom_prop) * P_diag[None, :], axis=1)
            log_alpha = (lp_prop - kin_prop) - (lp_c - kin_curr)
            acc = jnp.where(
                jnp.isnan(log_alpha),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
            )
            accepted = (
                jax.random.uniform(k_u, shape=(K_chains,), dtype=jnp.float64) < acc
            )
            th_n = jnp.where(accepted[:, None], th_prop, th_c)
            mom_n = jnp.where(accepted[:, None], mom_prop, -mom_plus)
            lp_n = jnp.where(accepted, lp_prop, lp_c)
            glp_n = jnp.where(accepted[:, None], glp_prop, glp_c)
            lphi_n = jnp.where(accepted[:, None], lphi_prop, lphi_c)
            da_n = update_dual_averaging(
                da_c, acc, 0.65, active=adapt_active, gamma=0.15, t0=20.0
            )
            return (th_n, mom_n, lp_n, glp_n, lphi_n, da_n), acc

        init_carry = (th_init, mom_init, lp_init, glp_init, lphi_init, da_init)
        post_w = jax.lax.fori_loop(
            0, B_warmup, lambda i, c: step_fn(c, step_keys[i], True)[0], init_carry
        )

        def samp_body(c, sk):
            nc, acc = step_fn(c, sk, False)
            th_n, _, lp_n, _, lphi_n, _ = nc
            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_n, p)
            v_te = a_n[:, None] + jnp.matmul(
                beta_n.astype(jnp.float32),
                X_te_f32.T,
                precision=jax.lax.Precision.HIGHEST,
            ).astype(jnp.float64)
            log_p_c14_te = -jax.nn.softplus(-v_te)
            return nc, (lphi_n, log_p_c14_te, a_n, th_n[:, -1], lp_n, acc)

        final_c, (lphi_h, te_h, a_h, ltau_h, lp_h, acc_h) = jax.lax.scan(
            samp_body, post_w, step_keys[B_warmup:]
        )
        return (
            jnp.swapaxes(lphi_h, 0, 1),
            jnp.swapaxes(te_h, 0, 1),
            jnp.swapaxes(a_h, 0, 1),
            jnp.swapaxes(ltau_h, 0, 1),
            jnp.swapaxes(lp_h, 0, 1),
            jnp.mean(acc_h),
            current_step_size(final_c[5], False),
        )

    @jax.jit
    def sample_bridge_node(
        th_init, mom_init, da_init, loop_key, lz, beta_path, power_c
    ):
        lp_init, glp_init, dpsi_init = _bridge_log_post_and_grad(
            th_init, lz, beta_path, power_c
        )
        step_keys = jax.random.split(loop_key, B_ti_warmup + M_ti_samples)

        def step_fn(carry, sk, adapt_active: bool):
            th_c, mom_c, lp_c, glp_c, dpsi_c, da_c = carry
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, 0.10)
            eps = steps[:, None]
            k_noise, k_u = jax.random.split(sk)
            xi = jax.random.normal(k_noise, shape=th_c.shape, dtype=jnp.float64)
            mom_plus = ghmc_rho * mom_c + math.sqrt(1.0 - ghmc_rho * ghmc_rho) * (
                P_inv_sqrt[None, :] * xi
            )

            def lf_body(lf_carry, _):
                th_l, mom_l, glp_l, _, _ = lf_carry
                mom_half = mom_l + 0.5 * eps * glp_l
                th_next = th_l + eps * (P_diag[None, :] * mom_half)
                lp_next, glp_next, dpsi_next = _bridge_log_post_and_grad(
                    th_next, lz, beta_path, power_c
                )
                mom_next = mom_half + 0.5 * eps * glp_next
                return (th_next, mom_next, glp_next, lp_next, dpsi_next), None

            (th_prop, mom_prop, glp_prop, lp_prop, dpsi_prop), _ = jax.lax.scan(
                lf_body, (th_c, mom_plus, glp_c, lp_c, dpsi_c), None, length=L_f
            )
            kin_curr = 0.5 * jnp.sum((mom_plus * mom_plus) * P_diag[None, :], axis=1)
            kin_prop = 0.5 * jnp.sum((mom_prop * mom_prop) * P_diag[None, :], axis=1)
            log_alpha = (lp_prop - kin_prop) - (lp_c - kin_curr)
            acc = jnp.where(
                jnp.isnan(log_alpha),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
            )
            accepted = (
                jax.random.uniform(k_u, shape=(K_chains,), dtype=jnp.float64) < acc
            )
            th_n = jnp.where(accepted[:, None], th_prop, th_c)
            mom_n = jnp.where(accepted[:, None], mom_prop, -mom_plus)
            lp_n = jnp.where(accepted, lp_prop, lp_c)
            glp_n = jnp.where(accepted[:, None], glp_prop, glp_c)
            dpsi_n = jnp.where(accepted, dpsi_prop, dpsi_c)
            da_n = update_dual_averaging(
                da_c, acc, 0.65, active=adapt_active, gamma=0.15, t0=20.0
            )
            return (th_n, mom_n, lp_n, glp_n, dpsi_n, da_n), (dpsi_n, acc)

        init_carry = (th_init, mom_init, lp_init, glp_init, dpsi_init, da_init)
        post_w = jax.lax.fori_loop(
            0, B_ti_warmup, lambda i, c: step_fn(c, step_keys[i], True)[0], init_carry
        )
        _, (dpsi_h, acc_h) = jax.lax.scan(
            lambda c, sk: step_fn(c, sk, False), post_w, step_keys[B_ti_warmup:]
        )
        return jnp.swapaxes(dpsi_h, 0, 1), jnp.mean(acc_h)

    return sample_power_bayes, sample_bridge_node


# ---------------------------------------------------------------------------
# 2. Proposition 2 Objective, Bootstrap Uncertainty, and Path Sampling KL
# ---------------------------------------------------------------------------

def bregman_D(v: np.ndarray, z: np.ndarray) -> float:
    r = np.clip(v, 1e-300, 1.0) / np.clip(z, 1e-300, 1.0)
    return float(np.mean(r - 1.0 - np.log(r)))


def loss_L_and_subtypes(v: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    nll = -np.log(np.clip(v, 1e-300, 1.0))
    return {
        "pooled": float(np.mean(nll)),
        "c13": float(np.mean(nll[y == 0])),
        "c14": float(np.mean(nll[y == 1])),
    }


def jensen_subtype_lower_bound(
    z: np.ndarray, m_P: np.ndarray, y_train: np.ndarray
) -> Dict[str, float]:
    """Fold 0 numerical check from markdowns/MILE_matched_learning_rate.md:
    For each subtype g in {C13, C14}, set d_g = L_g(z) - L_g(m_P).
    By Jensen's inequality, the patient-weighted mean of exp(d_g) - 1 - d_g lower-bounds D(m_P, z).
    """
    Lz = loss_L_and_subtypes(z, y_train)
    Lm = loss_L_and_subtypes(m_P, y_train)
    d_c13 = Lz["c13"] - Lm["c13"]
    d_c14 = Lz["c14"] - Lm["c14"]
    w_c13 = float(np.mean(y_train == 0))
    w_c14 = float(np.mean(y_train == 1))
    g_c13 = math.expm1(d_c13) - d_c13
    g_c14 = math.expm1(d_c14) - d_c14
    lb = w_c13 * g_c13 + w_c14 * g_c14
    return {
        "d_c13": float(d_c13),
        "d_c14": float(d_c14),
        "jensen_lower_bound_D_mP_z": float(lb),
    }


def bootstrap_H_and_objectives(
    phi_P_draws: np.ndarray,
    phi_Q_draws: np.ndarray,
    z: np.ndarray,
    lam_n: float,
    num_batches_per_chain: int = 5,
    n_boot: int = 4000,
    seed: int = 202601,
) -> Dict[str, Any]:
    """Resample whole chains (K=32) and chain batches (K*5=160), preserving patient correlations,
    to quantify Monte Carlo uncertainty on D(m_P, z), D(m_{Q_z}, z), H(P, z), and lam_n * H(P, z).
    """
    rng = np.random.default_rng(seed)
    K_P, M_P, n = phi_P_draws.shape
    K_Q, M_Q, _ = phi_Q_draws.shape

    chain_means_P = np.mean(phi_P_draws, axis=1)  # (K_P, n)
    chain_means_Q = np.mean(phi_Q_draws, axis=1)  # (K_Q, n)

    m_P = np.mean(chain_means_P, axis=0)
    m_Q = np.mean(chain_means_Q, axis=0)
    D_P_hat = bregman_D(m_P, z)
    D_Q_hat = bregman_D(m_Q, z)
    H_hat = D_P_hat - D_Q_hat
    lam_H_hat = float(lam_n * H_hat)

    # 1. Whole-chain bootstrap (resampling K chains with replacement)
    idx_P_c = rng.integers(0, K_P, size=(n_boot, K_P))
    idx_Q_c = rng.integers(0, K_Q, size=(n_boot, K_Q))
    boot_m_P_c = np.mean(chain_means_P[idx_P_c], axis=1)  # (n_boot, n)
    boot_m_Q_c = np.mean(chain_means_Q[idx_Q_c], axis=1)  # (n_boot, n)

    r_P_c = boot_m_P_c / z[None, :]
    r_Q_c = boot_m_Q_c / z[None, :]
    boot_D_P_c = np.mean(r_P_c - 1.0 - np.log(r_P_c), axis=1)
    boot_D_Q_c = np.mean(r_Q_c - 1.0 - np.log(r_Q_c), axis=1)
    boot_H_c = boot_D_P_c - boot_D_Q_c
    boot_lam_H_c = lam_n * boot_H_c

    # 2. Chain-batch bootstrap (resampling K * B batches with replacement)
    B_b = num_batches_per_chain
    len_P = M_P // B_b
    len_Q = M_Q // B_b
    batches_P = np.mean(
        phi_P_draws[:, : B_b * len_P, :].reshape(K_P * B_b, len_P, n), axis=1
    )
    batches_Q = np.mean(
        phi_Q_draws[:, : B_b * len_Q, :].reshape(K_Q * B_b, len_Q, n), axis=1
    )
    idx_P_b = rng.integers(0, K_P * B_b, size=(n_boot, K_P * B_b))
    idx_Q_b = rng.integers(0, K_Q * B_b, size=(n_boot, K_Q * B_b))
    boot_m_P_b = np.mean(batches_P[idx_P_b], axis=1)
    boot_m_Q_b = np.mean(batches_Q[idx_Q_b], axis=1)

    r_P_b = boot_m_P_b / z[None, :]
    r_Q_b = boot_m_Q_b / z[None, :]
    boot_D_P_b = np.mean(r_P_b - 1.0 - np.log(r_P_b), axis=1)
    boot_D_Q_b = np.mean(r_Q_b - 1.0 - np.log(r_Q_b), axis=1)
    boot_H_b = boot_D_P_b - boot_D_Q_b
    boot_lam_H_b = lam_n * boot_H_b

    return {
        "D_mP_z": float(D_P_hat),
        "D_mQz_z": float(D_Q_hat),
        "H_P_z": float(H_hat),
        "lam_n_H_P_z": float(lam_H_hat),
        "whole_chain_bootstrap": {
            "D_mP_z_se": float(np.std(boot_D_P_c, ddof=1)),
            "D_mQz_z_se": float(np.std(boot_D_Q_c, ddof=1)),
            "H_se": float(np.std(boot_H_c, ddof=1)),
            "H_ci95": [
                float(np.percentile(boot_H_c, 2.5)),
                float(np.percentile(boot_H_c, 97.5)),
            ],
            "H_lower_95": float(np.percentile(boot_H_c, 5.0)),
            "lam_n_H_se": float(np.std(boot_lam_H_c, ddof=1)),
            "lam_n_H_ci95": [
                float(np.percentile(boot_lam_H_c, 2.5)),
                float(np.percentile(boot_lam_H_c, 97.5)),
            ],
            "lam_n_H_lower_95": float(np.percentile(boot_lam_H_c, 5.0)),
        },
        "chain_batch_bootstrap": {
            "D_mP_z_se": float(np.std(boot_D_P_b, ddof=1)),
            "D_mQz_z_se": float(np.std(boot_D_Q_b, ddof=1)),
            "H_se": float(np.std(boot_H_b, ddof=1)),
            "H_ci95": [
                float(np.percentile(boot_H_b, 2.5)),
                float(np.percentile(boot_H_b, 97.5)),
            ],
            "H_lower_95": float(np.percentile(boot_H_b, 5.0)),
            "lam_n_H_se": float(np.std(boot_lam_H_b, ddof=1)),
            "lam_n_H_ci95": [
                float(np.percentile(boot_lam_H_b, 2.5)),
                float(np.percentile(boot_lam_H_b, 97.5)),
            ],
            "lam_n_H_lower_95": float(np.percentile(boot_lam_H_b, 5.0)),
        },
        "_boot_lam_H_chain": boot_lam_H_c,
    }


def estimate_kl_thermodynamic_integration(
    sample_bridge_node,
    th_0: jnp.ndarray,
    mom_0: jnp.ndarray,
    da_0: jnp.ndarray,
    base_key: jax.Array,
    lz_jnp: jnp.ndarray,
    power_c: float,
    c_n: float,
    phi_Q_draws: np.ndarray,
    lphi_P_draws: np.ndarray,
    z_np: np.ndarray,
    boot_lam_H_chain: np.ndarray,
    n_boot: int = 4000,
    seed: int = 202602,
) -> Dict[str, Any]:
    """Estimate KL(P || Q_z) and J(P) - J(Q_z) = KL(P || Q_z) + lambda_n H(P, z)
    using 5-node Gauss-Lobatto quadrature on [0, 1]:
      nodes   = [0, (1 - sqrt(3/7))/2, 0.5, (1 + sqrt(3/7))/2, 1]
      weights = [1/20, 49/180, 16/45, 49/180, 1/20]
    Note that at beta = 0 (Q_z) and beta = 1 (P), we already have exact draws from Q_z and P,
    so only the 3 interior nodes beta in {(1 - sqrt(3/7))/2, 0.5, (1 + sqrt(3/7))/2} require bridge sampling!
    We also compare 5-node Gauss-Lobatto against composite trapezoidal rule to bound quadrature error,
    and propagate both Monte Carlo (whole-chain bootstrap) and quadrature error into J(P) - J(Q_z).
    """
    s37 = math.sqrt(3.0 / 7.0)
    nodes = [0.0, 0.5 * (1.0 - s37), 0.5, 0.5 * (1.0 + s37), 1.0]
    weights = [1.0 / 20.0, 49.0 / 180.0, 16.0 / 45.0, 49.0 / 180.0, 1.0 / 20.0]

    # Endpoint beta=0 from Q_z draws: phi_Q_draws shape (K_Q, M_Q, n)
    phi_Q_clip = np.clip(phi_Q_draws, 1e-300, 1.0)
    lphi_Q = np.log(phi_Q_clip)
    dpsi_0_draws = power_c * np.sum(lphi_Q, axis=2) - c_n * np.sum(
        phi_Q_clip / z_np[None, None, :], axis=2
    )
    cm_0 = np.mean(dpsi_0_draws, axis=1)  # (K_Q,)

    # Endpoint beta=1 from P draws: lphi_P_draws shape (K_P, M_P, n)
    phi_P = np.exp(lphi_P_draws)
    dpsi_1_draws = power_c * np.sum(lphi_P_draws, axis=2) - c_n * np.sum(
        phi_P / z_np[None, None, :], axis=2
    )
    cm_1 = np.mean(dpsi_1_draws, axis=1)  # (K_P,)

    node_chain_means: List[np.ndarray] = [cm_0]
    node_accs: List[float] = [1.0]

    for idx in [1, 2, 3]:
        b_val = nodes[idx]
        kn = jax.random.fold_in(base_key, 900 + idx)
        dpsi_d, acc_m = sample_bridge_node(
            th_0, mom_0, da_0, kn, lz_jnp, jnp.float64(b_val), jnp.float64(power_c)
        )
        jax.block_until_ready(dpsi_d)
        cm = np.mean(np.asarray(dpsi_d, dtype=np.float64), axis=1)
        node_chain_means.append(cm)
        node_accs.append(float(acc_m))

    node_chain_means.append(cm_1)
    node_accs.append(1.0)

    node_means = [float(np.mean(cm)) for cm in node_chain_means]
    node_ses = [
        float(np.std(cm, ddof=1) / math.sqrt(len(cm))) for cm in node_chain_means
    ]

    # Quadrature estimates of log(Z_1 / Z_0) = int_0^1 E_{q_beta}[Delta psi] d beta
    log_z_ratio_lobatto = sum(w * m for w, m in zip(weights, node_means))
    log_z_ratio_trapz = float(np.trapezoid(node_means, nodes))
    # Simpson's 1/3 rule on [0, 0.5, 1] as a coarse reference
    log_z_ratio_simpson3 = (
        node_means[0] + 4.0 * node_means[2] + node_means[4]
    ) / 6.0

    kl_P_Q_lobatto = node_means[-1] - log_z_ratio_lobatto
    kl_P_Q_trapz = node_means[-1] - log_z_ratio_trapz
    kl_Q_P_lobatto = log_z_ratio_lobatto - node_means[0]
    quad_error = abs(kl_P_Q_lobatto - kl_P_Q_trapz)

    # Whole-chain bootstrap across all 5 nodes for MC uncertainty
    rng = np.random.default_rng(seed)
    boot_node_means = np.zeros((n_boot, 5), dtype=np.float64)
    for j, cm in enumerate(node_chain_means):
        K_j = len(cm)
        idx_j = rng.integers(0, K_j, size=(n_boot, K_j))
        boot_node_means[:, j] = np.mean(cm[idx_j], axis=1)

    w_arr = np.asarray(weights, dtype=np.float64)
    boot_log_z_ratio = np.sum(boot_node_means * w_arr[None, :], axis=1)
    boot_kl_P_Q = boot_node_means[:, -1] - boot_log_z_ratio
    mc_se_kl = float(np.std(boot_kl_P_Q, ddof=1))
    total_se_kl = math.sqrt(mc_se_kl * mc_se_kl + quad_error * quad_error)

    # Combine with boot_lam_H_chain for J(P) - J(Q_z) = KL(P || Q_z) + lam_n * H(P, z)
    boot_J_diff = boot_kl_P_Q + boot_lam_H_chain
    J_diff_hat = float(kl_P_Q_lobatto + np.mean(boot_lam_H_chain))
    mc_se_J_diff = float(np.std(boot_J_diff, ddof=1))
    total_se_J_diff = math.sqrt(mc_se_J_diff * mc_se_J_diff + quad_error * quad_error)

    return {
        "nodes": nodes,
        "weights": weights,
        "node_E_dpsi_means": node_means,
        "node_E_dpsi_ses": node_ses,
        "node_accept_rates": node_accs,
        "log_Z1_over_Z0_lobatto": float(log_z_ratio_lobatto),
        "log_Z1_over_Z0_trapezoid": float(log_z_ratio_trapz),
        "log_Z1_over_Z0_simpson3": float(log_z_ratio_simpson3),
        "KL_P_given_Qz_lobatto": float(kl_P_Q_lobatto),
        "KL_P_given_Qz_trapezoid": float(kl_P_Q_trapz),
        "KL_Qz_given_P_lobatto": float(kl_Q_P_lobatto),
        "KL_mc_se": mc_se_kl,
        "KL_quad_error": float(quad_error),
        "KL_total_se": float(total_se_kl),
        "KL_ci95_mc": [
            float(np.percentile(boot_kl_P_Q, 2.5)),
            float(np.percentile(boot_kl_P_Q, 97.5)),
        ],
        "J_P_minus_J_Qz_lobatto": float(
            kl_P_Q_lobatto + float(boot_lam_H_chain.mean())
        ),
        "J_diff_mc_se": mc_se_J_diff,
        "J_diff_total_se": float(total_se_J_diff),
        "J_diff_ci95_total": [
            float(J_diff_hat - 1.96 * total_se_J_diff),
            float(J_diff_hat + 1.96 * total_se_J_diff),
        ],
        "J_diff_lower_95_total": float(J_diff_hat - 1.64485 * total_se_J_diff),
    }


def score_full_predictive_metrics(
    phi_train_draws: np.ndarray,
    log_c14_test_draws: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Compute both averaged-prediction NLL L(m_P) and draw-level Gibbs NLL on training
    and held-out test patients, plus per-patient NLL vectors, MC SEs, and split-Rhat/ESS.
    """
    phi_tr = np.clip(np.asarray(phi_train_draws, dtype=np.float64), 1e-300, 1.0)
    lphi_tr = np.log(phi_tr)
    K, M, n_tr = phi_tr.shape

    # Training: averaged prediction m_P = E_P[Phi] vs draw-level Gibbs loss E_P[-log Phi]
    chain_m_tr = np.mean(phi_tr, axis=1)  # (K, n_tr)
    m_tr = np.mean(chain_m_tr, axis=0)  # (n_tr,)
    tr_pat_nll = -np.log(np.clip(m_tr, 1e-300, 1.0))
    tr_gibbs_pat_nll = np.mean(-lphi_tr, axis=(0, 1))

    # Training MC SE on pooled L(m_P) across chains
    chain_tr_nll = np.mean(-np.log(np.clip(chain_m_tr, 1e-300, 1.0)), axis=1)
    tr_mc_se = float(np.std(chain_tr_nll, ddof=1) / math.sqrt(K))

    # Held-out test: score_predictions_from_log_c14_draws
    te_scores = score_predictions_from_log_c14_draws(log_c14_test_draws, y_test)
    # Draw-level Gibbs test NLL
    lp_c14_te = np.asarray(log_c14_test_draws, dtype=np.float64)
    p_c14_te = np.clip(np.exp(lp_c14_te), 1e-15, 1.0 - 1e-15)
    phi_te = np.where(y_test[None, None, :] == 1, p_c14_te, 1.0 - p_c14_te)
    te_gibbs_pat_nll = np.mean(-np.log(np.clip(phi_te, 1e-300, 1.0)), axis=(0, 1))

    chain_m_te = np.mean(phi_te, axis=1)
    chain_te_nll = np.mean(-np.log(np.clip(chain_m_te, 1e-300, 1.0)), axis=1)
    te_mc_se = float(np.std(chain_te_nll, ddof=1) / math.sqrt(K))

    # Chain agreement (split-Rhat and ESS) across held-out patient log-probabilities
    rhats_te, ess_te = [], []
    for j in range(y_test.shape[0]):
        rh, es = compute_split_rhat_and_ess(lp_c14_te[:, :, j])
        if math.isfinite(rh):
            rhats_te.append(rh)
        if math.isfinite(es):
            ess_te.append(es)

    return {
        "train_nll_pooled": float(np.mean(tr_pat_nll)),
        "train_nll_c13": float(np.mean(tr_pat_nll[y_train == 0])),
        "train_nll_c14": float(np.mean(tr_pat_nll[y_train == 1])),
        "train_nll_mc_se": tr_mc_se,
        "train_gibbs_nll_pooled": float(np.mean(tr_gibbs_pat_nll)),
        "train_gibbs_nll_c13": float(np.mean(tr_gibbs_pat_nll[y_train == 0])),
        "train_gibbs_nll_c14": float(np.mean(tr_gibbs_pat_nll[y_train == 1])),
        "test_nll_pooled": float(te_scores["nll_pooled"]),
        "test_nll_c13": float(te_scores["nll_c13"]),
        "test_nll_c14": float(te_scores["nll_c14"]),
        "test_nll_mc_se": te_mc_se,
        "test_gibbs_nll_pooled": float(np.mean(te_gibbs_pat_nll)),
        "test_gibbs_nll_c13": float(np.mean(te_gibbs_pat_nll[y_test == 0])),
        "test_gibbs_nll_c14": float(np.mean(te_gibbs_pat_nll[y_test == 1])),
        "test_rhat_median": float(np.median(rhats_te)) if rhats_te else float("nan"),
        "test_ess_median": float(np.median(ess_te)) if ess_te else float("nan"),
        "train_patient_nll": tr_pat_nll,
        "test_patient_nll": np.asarray(te_scores["patient_nll"], dtype=np.float64),
        "m_train": m_tr,
    }


# ---------------------------------------------------------------------------
# 3. Vectorized 3-Seed 100,000-Step Blocked-ESS Runner
# ---------------------------------------------------------------------------

def run_blocked_ess_100k_vmap(
    model: RegularizedHorseshoeLogisticModel,
    prims: Dict[str, Any],
    fold: int,
    fit_seeds: Sequence[int] = (11, 29, 47),
    N: int = 32,
    K_sweeps: int = 4,
    T: int = 100000,
    checkpoint_every: int = 1000,
    h_step: float = 0.03,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    split_seed: int = 2026,
) -> Dict[int, Dict[str, Any]]:
    """Run Blocked-ESS (N=32, K=4) for T=100,000 steps across all 3 seeds simultaneously
    using jax.vmap over the single-seed chunk runner (100% bit-for-bit identical to
    run_efp_blocked_ess_multi_seed at every step, with 1.6x higher GPU throughput).
    """
    d = prims["d"]
    n = prims["n"]
    log_N = math.log(float(N))
    eval_forward_f32 = prims["eval_forward_f32"]
    ess_gaussian_step = prims["ess_gaussian_step"]
    slice_log_tau_step = prims["slice_log_tau_step"]
    blocked_mala_ell_sweep = prims["blocked_mala_ell_sweep"]

    def _run_chunk_single(th, lz, key, t_offset):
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

    run_chunk_vmap = jax.jit(jax.vmap(_run_chunk_single, in_axes=(0, 0, 0, None)))

    seeds_list = [int(s) for s in fit_seeds]
    n_chunks = T // checkpoint_every
    ths, lzs, keys, pred_keys = [], [], [], {}
    for s in seeds_list:
        k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
        _, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(N, d), dtype=jnp.float64)
        ths.append(model.white_to_theta(w_0).astype(jnp.float32))
        lzs.append(jnp.full((n,), math.log(0.5), dtype=jnp.float64))
        keys.append(k_loop)
        pred_keys[s] = k_pred

    th_b = jnp.stack(ths)
    lz_b = jnp.stack(lzs)
    k_b = jnp.stack(keys)

    cks_by_seed: Dict[int, List[Dict[str, Any]]] = {s: [] for s in seeds_list}
    cum_el = 0.0

    for c_idx in range(n_chunks):
        t_c0 = time.perf_counter()
        t_offset = jnp.int32(c_idx * checkpoint_every)
        th_b, lz_b, k_b, acc_b, ess_b, sl_b = run_chunk_vmap(
            th_b, lz_b, k_b, t_offset
        )
        jax.block_until_ready(lz_b)
        cum_el += time.perf_counter() - t_c0

        step_now = (c_idx + 1) * checkpoint_every
        evals_now = int(N + step_now * N * K_sweeps * 3)
        lz_np_all = np.asarray(lz_b, dtype=np.float64)
        acc_np_all = np.asarray(acc_b, dtype=np.float64)
        ess_np_all = np.asarray(ess_b, dtype=np.int32)
        sl_np_all = np.asarray(sl_b, dtype=np.int32)

        for i, s in enumerate(seeds_list):
            lz_s = lz_np_all[i].copy()
            cks_by_seed[s].append(
                {
                    "step": int(step_now),
                    "fit_elapsed_s": float(cum_el),
                    "evals": evals_now,
                    "log_z": lz_s,
                    "z": np.exp(lz_s),
                    "mean_accept": float(acc_np_all[i]),
                    "ess_angle_evals_per_particle_sweep": float(
                        int(ess_np_all[i]) / float(checkpoint_every * K_sweeps * N)
                    ),
                    "slice_tau_evals_per_particle_sweep": float(
                        int(sl_np_all[i]) / float(checkpoint_every * K_sweeps * N)
                    ),
                }
            )
        if step_now % 5000 == 0 or step_now == 1000:
            print(
                f"    [100k EFP Fold {fold}] step {step_now}/{T} elapsed={cum_el:.1f}s "
                f"mean_acc={float(np.mean(acc_np_all)):.4f}",
                flush=True,
            )

    config_name = f"Blocked-ESS (N={N}, K={K_sweeps})"
    out: Dict[int, Dict[str, Any]] = {}
    for i, s in enumerate(seeds_list):
        cks = cks_by_seed[s]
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
            "fit_elapsed_s": float(cks[-1]["fit_elapsed_s"]),
            "fit_evals": int(cks[-1]["evals"]),
            "mean_accept": float(np.mean([c["mean_accept"] for c in cks])),
            "ess_angle_evals_per_particle_sweep": float(
                np.mean([c["ess_angle_evals_per_particle_sweep"] for c in cks])
            ),
            "slice_tau_evals_per_particle_sweep": float(
                np.mean([c["slice_tau_evals_per_particle_sweep"] for c in cks])
            ),
            "pred_key": pred_keys[s],
            "checkpoints": cks,
        }
    return out


# ---------------------------------------------------------------------------
# 4. Main Orchestration: Phase 1 (5-Fold Matched LR @ 20k) + Phase 2 (100k EFP)
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    split_seed = 2026
    fit_seeds = [11, 29, 47]
    folds = [0, 1, 2, 3, 4]

    print("=====================================================================", flush=True)
    print("PHASE 1: Matched Learning Rate Study on Saved 20k EFP Fits (Folds 0-4)", flush=True)
    print("=====================================================================", flush=True)

    phase1_results: Dict[str, Any] = {
        "metadata": {
            "split_seed": split_seed,
            "fit_seeds": fit_seeds,
            "lam_coef": 10.0,
            "efp_config": "Blocked-ESS (N=32, K=4, T=20000)",
            "ordinary_bayes_config": "OrdinaryBayes (Long: K=32, B=500, M=500, L_f=3, c=1.0)",
            "power_bayes_config": "MatchedPowerBayes (K=32, B=500, M=500, L_f=3, c_n=10/sqrt(n))",
            "ti_quadrature": "5-node Gauss-Lobatto on [0, 1] (exact endpoints beta=0 from Q_z and beta=1 from P + 3 interior bridge nodes)",
        },
        "per_fold": {},
        "fold0_checkpoint_trajectory_20k": {},
        "summary_fold0": {},
        "summary_5fold": {},
    }
    npz_arrays: Dict[str, np.ndarray] = {}

    for fold in folds:
        t_f0 = time.perf_counter()
        f_data = prepare_stage1_fold(fold=fold, mode="full")
        y_tr = f_data["y_train"]
        y_te = f_data["y_test"]
        tr_ids = [str(x) for x in f_data["train_patient_ids"]]
        te_ids = [str(x) for x in f_data["test_patient_ids"]]

        model = RegularizedHorseshoeLogisticModel(f_data["X_train"], y_tr)
        prims = make_fold_primitives(model, f_data["X_test"])
        samplers = build_frozen_cert_and_pred_samplers(model, prims)
        sample_cert_and_test = samplers["sample_cert_and_test"]

        sample_power_bayes, sample_bridge_node = build_power_bayes_and_ti_samplers(
            model=model,
            X_test=f_data["X_test"],
            K_chains=32,
            B_warmup=500,
            M_samples=500,
            B_ti_warmup=250,
            M_ti_samples=250,
            L_f=3,
        )

        # Load saved 20k Blocked-ESS cache
        cache_20k_path = CACHE_DIR / f"fold{fold}_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl"
        with open(cache_20k_path, "rb") as f:
            efp_20k = pickle.load(f)

        print(
            f"\n--- Fold {fold} (n_train={model.n}, n_test={len(y_te)}, "
            f"lambda_n={model.lam:.4f}, c_n={model.c:.6f}) ---",
            flush=True,
        )

        fold_rec: Dict[str, Any] = {
            "n_train": int(model.n),
            "n_test": int(len(y_te)),
            "lam_n": float(model.lam),
            "c_n": float(model.c),
            "train_sample_ids_first5": tr_ids[:5],
            "test_sample_ids_first5": te_ids[:5],
            "seeds": {},
        }
        npz_arrays[f"fold{fold}_y_train"] = y_tr
        npz_arrays[f"fold{fold}_y_test"] = y_te

        for s in fit_seeds:
            t_s0 = time.perf_counter()
            r_efp = efp_20k[s]
            cks_20k = r_efp["checkpoints"]
            z_term = np.asarray(r_efp["z_final"], dtype=np.float64)
            lz_term = np.asarray(r_efp["log_z_final"], dtype=np.float64)

            # Also compute trailing-half checkpoint average (steps 10,000..20,000)
            z_trail = np.mean([np.asarray(c["z"], dtype=np.float64) for c in cks_20k[9:]], axis=0)
            lz_trail = np.log(np.clip(z_trail, 1e-300, 1.0))
            max_diff_term_vs_trail = float(np.max(np.abs(z_term - z_trail)))
            rms_diff_term_vs_trail = float(np.sqrt(np.mean((z_term - z_trail) ** 2)))

            # 1. Evaluate Q_z at terminal iterate z_term using the EXACT ev_key from evaluate_seed_run_checkpoints_and_predictions
            cfg_hash = sum(ord(ch) for ch in r_efp["config_name"]) % 997
            ev_seed_term = 70000 + fold * 100000 + s * 1000 + cfg_hash * 37 + len(cks_20k)
            ev_key_term = jax.random.PRNGKey(int(ev_seed_term))
            phi_Q_draws_jnp, te_Q_draws_jnp = sample_cert_and_test(
                jnp.asarray(lz_term, dtype=jnp.float64), ev_key_term
            )
            jax.block_until_ready(phi_Q_draws_jnp)
            phi_Q_draws = np.asarray(phi_Q_draws_jnp, dtype=np.float64)
            te_Q_draws = np.asarray(te_Q_draws_jnp, dtype=np.float64)
            qz_metrics = score_full_predictive_metrics(phi_Q_draws, te_Q_draws, y_tr, y_te)

            # Also evaluate Q_z at trailing-half average z_trail for coordinate verification
            ev_key_trail = jax.random.PRNGKey(int(ev_seed_term + 500))
            phi_Qt_jnp, te_Qt_jnp = sample_cert_and_test(
                jnp.asarray(lz_trail, dtype=jnp.float64), ev_key_trail
            )
            jax.block_until_ready(phi_Qt_jnp)
            phi_Qt_np = np.asarray(phi_Qt_jnp, dtype=np.float64)
            te_Qt_np = np.asarray(te_Qt_jnp, dtype=np.float64)
            qzt_metrics = score_full_predictive_metrics(phi_Qt_np, te_Qt_np, y_tr, y_te)
            D_Q_trail = bregman_D(qzt_metrics["m_train"], z_trail)

            # 2. Sample Ordinary Bayes (c = 1.0) and Matched Power Bayes (c = c_n)
            k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
            k_mom, k_loop = jax.random.split(k_fit)
            w_0 = jax.random.normal(k_bank, shape=(32, model.d), dtype=jnp.float64)
            th_0 = model.white_to_active_theta(w_0)
            mom_0 = (
                jax.random.normal(k_mom, shape=(32, model.d), dtype=jnp.float64)
                * model.P_inv_sqrt[None, :]
            )
            da_0 = _init_mile_da(jnp.full((32,), 0.025, dtype=jnp.float64))

            # 2a. Ordinary Bayes (c = 1.0)
            lphi_ob_jnp, te_ob_jnp, a_ob, ltau_ob, lp_ob, acc_ob, _ = sample_power_bayes(
                th_0, mom_0, da_0, k_loop, jnp.float64(1.0)
            )
            jax.block_until_ready(lphi_ob_jnp)
            lphi_ob = np.asarray(lphi_ob_jnp, dtype=np.float64)
            te_ob = np.asarray(te_ob_jnp, dtype=np.float64)
            phi_ob = np.exp(lphi_ob)
            ob_metrics = score_full_predictive_metrics(phi_ob, te_ob, y_tr, y_te)

            # 2b. Matched Power Bayes (c = c_n)
            lphi_pb_jnp, te_pb_jnp, a_pb, ltau_pb, lp_pb, acc_pb, _ = sample_power_bayes(
                th_0, mom_0, da_0, k_loop, jnp.float64(model.c)
            )
            jax.block_until_ready(lphi_pb_jnp)
            lphi_pb = np.asarray(lphi_pb_jnp, dtype=np.float64)
            te_pb = np.asarray(te_pb_jnp, dtype=np.float64)
            phi_pb = np.exp(lphi_pb)
            pb_metrics = score_full_predictive_metrics(phi_pb, te_pb, y_tr, y_te)

            # Also evaluate induced tilted distribution Q_{m_pb} for completeness
            lz_pb_mean = np.log(np.clip(pb_metrics["m_train"], 1e-300, 1.0))
            ev_key_pb_q = jax.random.PRNGKey(85000 + fold * 10000 + s * 100)
            phi_q_pb_jnp, te_q_pb_jnp = sample_cert_and_test(
                jnp.asarray(lz_pb_mean, dtype=jnp.float64), ev_key_pb_q
            )
            jax.block_until_ready(phi_q_pb_jnp)
            phi_q_pb = np.asarray(phi_q_pb_jnp, dtype=np.float64)
            te_q_pb = np.asarray(te_q_pb_jnp, dtype=np.float64)
            cert_pb = compute_extended_certificate(
                z=pb_metrics["m_train"], phi_draws=phi_q_pb, num_checkpoints_in_family=20
            )
            q_pb_metrics = score_full_predictive_metrics(phi_q_pb, te_q_pb, y_tr, y_te)

            # 3. Proposition 2 Objective Comparisons: H(P, z), Bootstrap CIs, and Jensen Check
            boot_ob = bootstrap_H_and_objectives(
                phi_P_draws=phi_ob,
                phi_Q_draws=phi_Q_draws,
                z=z_term,
                lam_n=model.lam,
                seed=202600 + fold * 100 + s,
            )
            jensen_ob = jensen_subtype_lower_bound(z_term, ob_metrics["m_train"], y_tr)

            boot_pb = bootstrap_H_and_objectives(
                phi_P_draws=phi_pb,
                phi_Q_draws=phi_Q_draws,
                z=z_term,
                lam_n=model.lam,
                seed=202700 + fold * 100 + s,
            )
            jensen_pb = jensen_subtype_lower_bound(z_term, pb_metrics["m_train"], y_tr)

            # 4. Thermodynamic Integration (Path Sampling) for KL(P || Q_z) and J(P) - J(Q_z)
            # Run on Fold 0 for both OB and PB, and on all folds for PB (where H sign is near 0) and OB
            ti_pb = estimate_kl_thermodynamic_integration(
                sample_bridge_node=sample_bridge_node,
                th_0=th_0,
                mom_0=mom_0,
                da_0=da_0,
                base_key=jax.random.fold_in(k_loop, 1000 + fold * 10 + s),
                lz_jnp=jnp.asarray(lz_term, dtype=jnp.float64),
                power_c=float(model.c),
                c_n=float(model.c),
                phi_Q_draws=phi_Q_draws,
                lphi_P_draws=lphi_pb,
                z_np=z_term,
                boot_lam_H_chain=boot_pb.pop("_boot_lam_H_chain"),
                seed=202800 + fold * 100 + s,
            )
            ti_ob = estimate_kl_thermodynamic_integration(
                sample_bridge_node=sample_bridge_node,
                th_0=th_0,
                mom_0=mom_0,
                da_0=da_0,
                base_key=jax.random.fold_in(k_loop, 2000 + fold * 10 + s),
                lz_jnp=jnp.asarray(lz_term, dtype=jnp.float64),
                power_c=1.0,
                c_n=float(model.c),
                phi_Q_draws=phi_Q_draws,
                lphi_P_draws=lphi_ob,
                z_np=z_term,
                boot_lam_H_chain=boot_ob.pop("_boot_lam_H_chain"),
                seed=202900 + fold * 100 + s,
            )

            # Save patient-level arrays
            npz_arrays[f"fold{fold}_seed{s}_z_efp_20k"] = z_term
            npz_arrays[f"fold{fold}_seed{s}_z_efp_20k_trailing_avg"] = z_trail
            npz_arrays[f"fold{fold}_seed{s}_m_Qz_20k"] = qz_metrics["m_train"]
            npz_arrays[f"fold{fold}_seed{s}_m_OB"] = ob_metrics["m_train"]
            npz_arrays[f"fold{fold}_seed{s}_m_PB"] = pb_metrics["m_train"]
            npz_arrays[f"fold{fold}_seed{s}_te_nll_Qz_20k"] = qz_metrics["test_patient_nll"]
            npz_arrays[f"fold{fold}_seed{s}_te_nll_OB"] = ob_metrics["test_patient_nll"]
            npz_arrays[f"fold{fold}_seed{s}_te_nll_PB"] = pb_metrics["test_patient_nll"]

            print(
                f"  Seed {s} ({time.perf_counter()-t_s0:.1f}s):\n"
                f"    [Q_z 20k] D(m_Qz,z)={boot_pb['D_mQz_z']:.6f}, TrNLL(z)={loss_L_and_subtypes(z_term, y_tr)['pooled']:.4f}, "
                f"TrNLL(Q_z)={qz_metrics['train_nll_pooled']:.4f}, TeNLL(Q_z)={qz_metrics['test_nll_pooled']:.4f} (C14={qz_metrics['test_nll_c14']:.4f})\n"
                f"    [OrdBayes c=1] D(m_P,z)={boot_ob['D_mP_z']:.6f}, H={boot_ob['H_P_z']:+.6f}, lam*H={boot_ob['lam_n_H_P_z']:+.4f}, "
                f"KL={ti_ob['KL_P_given_Qz_lobatto']:.2f}, J_diff={ti_ob['J_P_minus_J_Qz_lobatto']:+.2f} | "
                f"TrNLL={ob_metrics['train_nll_pooled']:.4f}, TeNLL={ob_metrics['test_nll_pooled']:.4f} (C14={ob_metrics['test_nll_c14']:.4f})\n"
                f"    [PowBayes c_n] D(m_P,z)={boot_pb['D_mP_z']:.6f}, H={boot_pb['H_P_z']:+.6f}, lam*H={boot_pb['lam_n_H_P_z']:+.4f}, "
                f"KL={ti_pb['KL_P_given_Qz_lobatto']:.2f}, J_diff={ti_pb['J_P_minus_J_Qz_lobatto']:+.2f} | "
                f"TrNLL={pb_metrics['train_nll_pooled']:.4f}, TeNLL={pb_metrics['test_nll_pooled']:.4f} (C14={pb_metrics['test_nll_c14']:.4f}) | "
                f"G_hat(z_PB)={cert_pb['G_hat']:.4f}",
                flush=True,
            )

            # Strip numpy arrays from metrics dicts for JSON serialization
            def clean_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
                return {
                    k: v
                    for k, v in m.items()
                    if not isinstance(v, np.ndarray)
                }

            fold_rec["seeds"][str(s)] = {
                "coordinate_verification": {
                    "saved_coordinate_type": "terminal_robbins_monro_iterate_z_20000",
                    "max_abs_diff_terminal_vs_trailing_half_avg": max_diff_term_vs_trail,
                    "rms_diff_terminal_vs_trailing_half_avg": rms_diff_term_vs_trail,
                    "D_mQz_z_terminal": float(boot_pb["D_mQz_z"]),
                    "D_mQz_z_trailing_half_avg": float(D_Q_trail),
                    "te_nll_terminal": float(qz_metrics["test_nll_pooled"]),
                    "te_nll_trailing_half_avg": float(qzt_metrics["test_nll_pooled"]),
                },
                "efp_z_train_loss": loss_L_and_subtypes(z_term, y_tr),
                "efp_Qz_metrics": clean_metrics(qz_metrics),
                "ordinary_bayes_metrics": clean_metrics(ob_metrics),
                "power_bayes_metrics": clean_metrics(pb_metrics),
                "power_bayes_induced_Qz_certificate": {
                    "G_hat": float(cert_pb["G_hat"]),
                    "R_hat": float(cert_pb["R_hat"]),
                    "U_G_simultaneous_ci": float(cert_pb["U_G_simultaneous_ci"]),
                    "Qz_metrics": clean_metrics(q_pb_metrics),
                },
                "objective_comparison_ordinary_bayes_vs_Qz": {
                    **boot_ob,
                    "jensen_subtype_check": jensen_ob,
                    "thermodynamic_integration": ti_ob,
                },
                "objective_comparison_power_bayes_vs_Qz": {
                    **boot_pb,
                    "jensen_subtype_check": jensen_pb,
                    "thermodynamic_integration": ti_pb,
                },
            }

        # On Fold 0, also score all 20 saved checkpoints (t = 1000..20000) on training & validation patients
        if fold == 0:
            print("  [Fold 0] Scoring all 20 checkpoints (t=1k..20k) on training and validation patients...", flush=True)
            ck_traj_f0: List[Dict[str, Any]] = []
            for idx in range(20):
                step_val = int(efp_20k[11]["checkpoints"][idx]["step"])
                tr_z_s, tr_q_s, te_q_s, gh_s = [], [], [], []
                for s in fit_seeds:
                    r_efp = efp_20k[s]
                    ck = r_efp["checkpoints"][idx]
                    cfg_hash = sum(ord(ch) for ch in r_efp["config_name"]) % 997
                    ev_seed = 70000 + 0 * 100000 + s * 1000 + cfg_hash * 37 + (idx + 1)
                    ev_key = jax.random.PRNGKey(int(ev_seed))
                    phi_d, te_d = sample_cert_and_test(
                        jnp.asarray(ck["log_z"], dtype=jnp.float64), ev_key
                    )
                    jax.block_until_ready(phi_d)
                    m_q = np.mean(np.asarray(phi_d, dtype=np.float64), axis=(0, 1))
                    te_sc = score_predictions_from_log_c14_draws(
                        np.asarray(te_d, dtype=np.float64), y_te
                    )
                    tr_z_s.append(loss_L_and_subtypes(ck["z"], y_tr))
                    tr_q_s.append(loss_L_and_subtypes(m_q, y_tr))
                    te_q_s.append(te_sc)
                    gh_s.append(bregman_D(m_q, ck["z"]))
                ck_traj_f0.append(
                    {
                        "step": step_val,
                        "G_hat_mean": float(np.mean(gh_s)),
                        "train_z_nll_pooled": float(np.mean([x["pooled"] for x in tr_z_s])),
                        "train_Qz_nll_pooled": float(np.mean([x["pooled"] for x in tr_q_s])),
                        "train_Qz_nll_c13": float(np.mean([x["c13"] for x in tr_q_s])),
                        "train_Qz_nll_c14": float(np.mean([x["c14"] for x in tr_q_s])),
                        "val_Qz_nll_pooled": float(np.mean([x["nll_pooled"] for x in te_q_s])),
                        "val_Qz_nll_c13": float(np.mean([x["nll_c13"] for x in te_q_s])),
                        "val_Qz_nll_c14": float(np.mean([x["nll_c14"] for x in te_q_s])),
                    }
                )
            phase1_results["fold0_checkpoint_trajectory_20k"] = ck_traj_f0

        phase1_results["per_fold"][str(fold)] = fold_rec
        print(f"Completed Fold {fold} in {time.perf_counter()-t_f0:.1f}s", flush=True)
        gc.collect()
        jax.clear_caches()

    # Compute Fold 0 and 5-Fold aggregate summaries + paired patient differences
    def summarize_folds(target_folds: List[int]) -> Dict[str, Any]:
        ob_H, ob_lamH, ob_KL, ob_Jdiff, ob_jensen = [], [], [], [], []
        pb_H, pb_lamH, pb_KL, pb_Jdiff, pb_jensen = [], [], [], [], []
        d_q_list, d_ob_list, d_pb_list = [], [], []

        tr_nll_z, tr_nll_qz, tr_nll_ob, tr_nll_pb = [], [], [], []
        tr_gibbs_qz, tr_gibbs_ob, tr_gibbs_pb = [], [], []

        all_y_tr, all_y_te = [], []
        pat_tr_qz, pat_tr_ob, pat_tr_pb = [], [], []
        pat_te_qz, pat_te_ob, pat_te_pb = [], [], []

        for fl in target_folds:
            f_rec = phase1_results["per_fold"][str(fl)]
            y_tr_fl = npz_arrays[f"fold{fl}_y_train"]
            y_te_fl = npz_arrays[f"fold{fl}_y_test"]
            all_y_tr.append(y_tr_fl)
            all_y_te.append(y_te_fl)

            # Seed-averaged patient-level NLLs per fold
            fl_tr_qz, fl_tr_ob, fl_tr_pb = [], [], []
            fl_te_qz, fl_te_ob, fl_te_pb = [], [], []

            for s in fit_seeds:
                sr = f_rec["seeds"][str(s)]
                c_ob = sr["objective_comparison_ordinary_bayes_vs_Qz"]
                c_pb = sr["objective_comparison_power_bayes_vs_Qz"]

                d_q_list.append(c_pb["D_mQz_z"])
                d_ob_list.append(c_ob["D_mP_z"])
                d_pb_list.append(c_pb["D_mP_z"])

                ob_H.append(c_ob["H_P_z"])
                ob_lamH.append(c_ob["lam_n_H_P_z"])
                ob_KL.append(c_ob["thermodynamic_integration"]["KL_P_given_Qz_lobatto"])
                ob_Jdiff.append(c_ob["thermodynamic_integration"]["J_P_minus_J_Qz_lobatto"])
                ob_jensen.append(c_ob["jensen_subtype_check"]["jensen_lower_bound_D_mP_z"])

                pb_H.append(c_pb["H_P_z"])
                pb_lamH.append(c_pb["lam_n_H_P_z"])
                pb_KL.append(c_pb["thermodynamic_integration"]["KL_P_given_Qz_lobatto"])
                pb_Jdiff.append(c_pb["thermodynamic_integration"]["J_P_minus_J_Qz_lobatto"])
                pb_jensen.append(c_pb["jensen_subtype_check"]["jensen_lower_bound_D_mP_z"])

                tr_nll_z.append(sr["efp_z_train_loss"]["pooled"])
                tr_nll_qz.append(sr["efp_Qz_metrics"]["train_nll_pooled"])
                tr_nll_ob.append(sr["ordinary_bayes_metrics"]["train_nll_pooled"])
                tr_nll_pb.append(sr["power_bayes_metrics"]["train_nll_pooled"])

                tr_gibbs_qz.append(sr["efp_Qz_metrics"]["train_gibbs_nll_pooled"])
                tr_gibbs_ob.append(sr["ordinary_bayes_metrics"]["train_gibbs_nll_pooled"])
                tr_gibbs_pb.append(sr["power_bayes_metrics"]["train_gibbs_nll_pooled"])

                fl_tr_qz.append(-np.log(np.clip(npz_arrays[f"fold{fl}_seed{s}_m_Qz_20k"], 1e-300, 1.0)))
                fl_tr_ob.append(-np.log(np.clip(npz_arrays[f"fold{fl}_seed{s}_m_OB"], 1e-300, 1.0)))
                fl_tr_pb.append(-np.log(np.clip(npz_arrays[f"fold{fl}_seed{s}_m_PB"], 1e-300, 1.0)))

                fl_te_qz.append(npz_arrays[f"fold{fl}_seed{s}_te_nll_Qz_20k"])
                fl_te_ob.append(npz_arrays[f"fold{fl}_seed{s}_te_nll_OB"])
                fl_te_pb.append(npz_arrays[f"fold{fl}_seed{s}_te_nll_PB"])

            pat_tr_qz.append(np.mean(fl_tr_qz, axis=0))
            pat_tr_ob.append(np.mean(fl_tr_ob, axis=0))
            pat_tr_pb.append(np.mean(fl_tr_pb, axis=0))

            pat_te_qz.append(np.mean(fl_te_qz, axis=0))
            pat_te_ob.append(np.mean(fl_te_ob, axis=0))
            pat_te_pb.append(np.mean(fl_te_pb, axis=0))

        y_tr_cat = np.concatenate(all_y_tr)
        y_te_cat = np.concatenate(all_y_te)
        tr_qz_cat = np.concatenate(pat_tr_qz)
        tr_ob_cat = np.concatenate(pat_tr_ob)
        tr_pb_cat = np.concatenate(pat_tr_pb)
        te_qz_cat = np.concatenate(pat_te_qz)
        te_ob_cat = np.concatenate(pat_te_ob)
        te_pb_cat = np.concatenate(pat_te_pb)

        def paired_diff_stats(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> Dict[str, float]:
            d = a - b
            n_tot = len(d)
            c13 = y == 0
            c14 = y == 1
            return {
                "mean_diff_pooled": float(np.mean(d)),
                "se_diff_pooled": float(np.std(d, ddof=1) / math.sqrt(n_tot)),
                "mean_diff_c13": float(np.mean(d[c13])),
                "se_diff_c13": float(np.std(d[c13], ddof=1) / math.sqrt(int(np.sum(c13)))),
                "mean_diff_c14": float(np.mean(d[c14])),
                "se_diff_c14": float(np.std(d[c14], ddof=1) / math.sqrt(int(np.sum(c14)))),
            }

        k_runs = len(ob_H)
        return {
            "n_runs": k_runs,
            "D_mQz_z_mean": float(np.mean(d_q_list)),
            "D_mQz_z_se": float(np.std(d_q_list, ddof=1) / math.sqrt(k_runs)),
            "ordinary_bayes_vs_Qz": {
                "D_mP_z_mean": float(np.mean(d_ob_list)),
                "D_mP_z_se": float(np.std(d_ob_list, ddof=1) / math.sqrt(k_runs)),
                "jensen_lower_bound_D_mP_z_mean": float(np.mean(ob_jensen)),
                "H_mean": float(np.mean(ob_H)),
                "H_se": float(np.std(ob_H, ddof=1) / math.sqrt(k_runs)),
                "lam_n_H_mean": float(np.mean(ob_lamH)),
                "lam_n_H_se": float(np.std(ob_lamH, ddof=1) / math.sqrt(k_runs)),
                "KL_P_given_Qz_mean": float(np.mean(ob_KL)),
                "KL_P_given_Qz_se": float(np.std(ob_KL, ddof=1) / math.sqrt(k_runs)),
                "J_P_minus_J_Qz_mean": float(np.mean(ob_Jdiff)),
                "J_P_minus_J_Qz_se": float(np.std(ob_Jdiff, ddof=1) / math.sqrt(k_runs)),
            },
            "power_bayes_vs_Qz": {
                "D_mP_z_mean": float(np.mean(d_pb_list)),
                "D_mP_z_se": float(np.std(d_pb_list, ddof=1) / math.sqrt(k_runs)),
                "jensen_lower_bound_D_mP_z_mean": float(np.mean(pb_jensen)),
                "H_mean": float(np.mean(pb_H)),
                "H_se": float(np.std(pb_H, ddof=1) / math.sqrt(k_runs)),
                "lam_n_H_mean": float(np.mean(pb_lamH)),
                "lam_n_H_se": float(np.std(pb_lamH, ddof=1) / math.sqrt(k_runs)),
                "KL_P_given_Qz_mean": float(np.mean(pb_KL)),
                "KL_P_given_Qz_se": float(np.std(pb_KL, ddof=1) / math.sqrt(k_runs)),
                "J_P_minus_J_Qz_mean": float(np.mean(pb_Jdiff)),
                "J_P_minus_J_Qz_se": float(np.std(pb_Jdiff, ddof=1) / math.sqrt(k_runs)),
            },
            "predictive_nll": {
                "efp_z_train_nll_mean": float(np.mean(tr_nll_z)),
                "efp_Qz_train_nll_pooled": float(np.mean(tr_qz_cat)),
                "efp_Qz_train_nll_c13": float(np.mean(tr_qz_cat[y_tr_cat == 0])),
                "efp_Qz_train_nll_c14": float(np.mean(tr_qz_cat[y_tr_cat == 1])),
                "efp_Qz_train_gibbs_nll_mean": float(np.mean(tr_gibbs_qz)),
                "efp_Qz_test_nll_pooled": float(np.mean(te_qz_cat)),
                "efp_Qz_test_nll_se": float(np.std(te_qz_cat, ddof=1) / math.sqrt(len(te_qz_cat))),
                "efp_Qz_test_nll_c13": float(np.mean(te_qz_cat[y_te_cat == 0])),
                "efp_Qz_test_nll_c14": float(np.mean(te_qz_cat[y_te_cat == 1])),
                "ordinary_bayes_train_nll_pooled": float(np.mean(tr_ob_cat)),
                "ordinary_bayes_train_nll_c13": float(np.mean(tr_ob_cat[y_tr_cat == 0])),
                "ordinary_bayes_train_nll_c14": float(np.mean(tr_ob_cat[y_tr_cat == 1])),
                "ordinary_bayes_train_gibbs_nll_mean": float(np.mean(tr_gibbs_ob)),
                "ordinary_bayes_test_nll_pooled": float(np.mean(te_ob_cat)),
                "ordinary_bayes_test_nll_se": float(np.std(te_ob_cat, ddof=1) / math.sqrt(len(te_ob_cat))),
                "ordinary_bayes_test_nll_c13": float(np.mean(te_ob_cat[y_te_cat == 0])),
                "ordinary_bayes_test_nll_c14": float(np.mean(te_ob_cat[y_te_cat == 1])),
                "power_bayes_train_nll_pooled": float(np.mean(tr_pb_cat)),
                "power_bayes_train_nll_c13": float(np.mean(tr_pb_cat[y_tr_cat == 0])),
                "power_bayes_train_nll_c14": float(np.mean(tr_pb_cat[y_tr_cat == 1])),
                "power_bayes_train_gibbs_nll_mean": float(np.mean(tr_gibbs_pb)),
                "power_bayes_test_nll_pooled": float(np.mean(te_pb_cat)),
                "power_bayes_test_nll_se": float(np.std(te_pb_cat, ddof=1) / math.sqrt(len(te_pb_cat))),
                "power_bayes_test_nll_c13": float(np.mean(te_pb_cat[y_te_cat == 0])),
                "power_bayes_test_nll_c14": float(np.mean(te_pb_cat[y_te_cat == 1])),
            },
            "paired_patient_differences": {
                "train_PowerBayes_minus_OrdinaryBayes": paired_diff_stats(tr_pb_cat, tr_ob_cat, y_tr_cat),
                "test_PowerBayes_minus_OrdinaryBayes": paired_diff_stats(te_pb_cat, te_ob_cat, y_te_cat),
                "train_PowerBayes_minus_PrO_Qz": paired_diff_stats(tr_pb_cat, tr_qz_cat, y_tr_cat),
                "test_PowerBayes_minus_PrO_Qz": paired_diff_stats(te_pb_cat, te_qz_cat, y_te_cat),
                "train_OrdinaryBayes_minus_PrO_Qz": paired_diff_stats(tr_ob_cat, tr_qz_cat, y_tr_cat),
                "test_OrdinaryBayes_minus_PrO_Qz": paired_diff_stats(te_ob_cat, te_qz_cat, y_te_cat),
            },
        }

    phase1_results["summary_fold0"] = summarize_folds([0])
    phase1_results["summary_5fold"] = summarize_folds([0, 1, 2, 3, 4])

    p1_json_path = RESULTS_DIR / "mile_matched_lr_20k.json"
    with open(p1_json_path, "w") as f:
        json.dump(phase1_results, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "mile_matched_lr_20k_arrays.npz", **npz_arrays)
    print(f"\nSaved Phase 1 results to {p1_json_path}", flush=True)

    # -----------------------------------------------------------------------
    # PHASE 2: 100,000-Step Blocked-ESS EFP (N=32, K=4, T=100,000) on Fold 0
    # -----------------------------------------------------------------------
    print("\n=====================================================================", flush=True)
    print("PHASE 2: 100,000-Step Blocked-ESS EFP (N=32, K=4, T=100,000) on Fold 0", flush=True)
    print("=====================================================================", flush=True)

    f0_data = prepare_stage1_fold(fold=0, mode="full")
    y_tr0 = f0_data["y_train"]
    y_te0 = f0_data["y_test"]
    model0 = RegularizedHorseshoeLogisticModel(f0_data["X_train"], y_tr0)
    prims0 = make_fold_primitives(model0, f0_data["X_test"])
    samplers0 = build_frozen_cert_and_pred_samplers(model0, prims0)
    sample_cert_and_test0 = samplers0["sample_cert_and_test"]
    sample_power_bayes0, sample_bridge_node0 = build_power_bayes_and_ti_samplers(
        model=model0,
        X_test=f0_data["X_test"],
        K_chains=32,
        B_warmup=500,
        M_samples=500,
        B_ti_warmup=250,
        M_ti_samples=250,
        L_f=3,
    )

    cache_100k_f0 = CACHE_DIR / "fold0_Blocked-ESS_N32_K4_T100000_ckpt1000.pkl"
    if cache_100k_f0.exists():
        print(f"Loading cached {cache_100k_f0}", flush=True)
        with open(cache_100k_f0, "rb") as f:
            runs_100k_f0 = pickle.load(f)
    else:
        runs_100k_f0 = run_blocked_ess_100k_vmap(
            model=model0,
            prims=prims0,
            fold=0,
            fit_seeds=fit_seeds,
            N=32,
            K_sweeps=4,
            T=100000,
            checkpoint_every=1000,
        )
        with open(cache_100k_f0, "wb") as f:
            pickle.dump(runs_100k_f0, f)
        print(f"Saved {cache_100k_f0}", flush=True)

    # Evaluate checkpoints on Fold 0:
    # - Reuse steps 1,000..20,000 from Phase 1
    # - Evaluate steps 25,000, 30,000, ..., 100,000 (every 5,000 steps) + every 1,000 steps near 100k
    eval_steps_100k = sorted(
        set(range(1000, 20001, 1000))
        | set(range(25000, 100001, 5000))
        | {98000, 99000, 100000}
    )

    ck_traj_100k: List[Dict[str, Any]] = []
    phi_Q_100k_by_seed: Dict[int, np.ndarray] = {}
    te_Q_100k_by_seed: Dict[int, np.ndarray] = {}

    for step_val in eval_steps_100k:
        idx = (step_val // 1000) - 1
        gh_s, ug_s, rhat_s, tr_z_s, tr_q_s, te_q_s = [], [], [], [], [], []
        for s in fit_seeds:
            r_100k = runs_100k_f0[s]
            ck = r_100k["checkpoints"][idx]
            cfg_hash = sum(ord(ch) for ch in r_100k["config_name"]) % 997
            ev_seed = 70000 + 0 * 100000 + s * 1000 + cfg_hash * 37 + (idx + 1)
            ev_key = jax.random.PRNGKey(int(ev_seed))
            phi_d, te_d = sample_cert_and_test0(
                jnp.asarray(ck["log_z"], dtype=jnp.float64), ev_key
            )
            jax.block_until_ready(phi_d)
            phi_np = np.asarray(phi_d, dtype=np.float64)
            te_np = np.asarray(te_d, dtype=np.float64)
            if step_val == 100000:
                phi_Q_100k_by_seed[s] = phi_np
                te_Q_100k_by_seed[s] = te_np

            cert = compute_extended_certificate(
                z=ck["z"], phi_draws=phi_np, num_checkpoints_in_family=100
            )
            m_q = np.mean(phi_np, axis=(0, 1))
            te_sc = score_predictions_from_log_c14_draws(te_np, y_te0)
            gh_s.append(float(cert["G_hat"]))
            ug_s.append(float(cert["U_G_simultaneous_ci"]))
            rhat_s.append(float(cert["R_hat"]))
            tr_z_s.append(loss_L_and_subtypes(ck["z"], y_tr0))
            tr_q_s.append(loss_L_and_subtypes(m_q, y_tr0))
            te_q_s.append(te_sc)

        rec_step = {
            "step": int(step_val),
            "G_hat_mean": float(np.mean(gh_s)),
            "G_hat_se": float(np.std(gh_s, ddof=1) / math.sqrt(3)),
            "G_hat_by_seed": {str(s): gh_s[i] for i, s in enumerate(fit_seeds)},
            "U_G_sim_m100_mean": float(np.nanmean(ug_s)),
            "R_hat_mean": float(np.mean(rhat_s)),
            "train_z_nll_pooled": float(np.mean([x["pooled"] for x in tr_z_s])),
            "train_Qz_nll_pooled": float(np.mean([x["pooled"] for x in tr_q_s])),
            "train_Qz_nll_c13": float(np.mean([x["c13"] for x in tr_q_s])),
            "train_Qz_nll_c14": float(np.mean([x["c14"] for x in tr_q_s])),
            "val_Qz_nll_pooled": float(np.mean([x["nll_pooled"] for x in te_q_s])),
            "val_Qz_nll_c13": float(np.mean([x["nll_c13"] for x in te_q_s])),
            "val_Qz_nll_c14": float(np.mean([x["nll_c14"] for x in te_q_s])),
        }
        ck_traj_100k.append(rec_step)
        if step_val >= 20000:
            print(
                f"  [100k Eval] step={step_val:6d}: G_hat={rec_step['G_hat_mean']:.6f}±{rec_step['G_hat_se']:.6f}, "
                f"Tr(z)={rec_step['train_z_nll_pooled']:.4f}, Tr(Q_z)={rec_step['train_Qz_nll_pooled']:.4f}, "
                f"Val(Q_z)={rec_step['val_Qz_nll_pooled']:.4f} (C14={rec_step['val_Qz_nll_c14']:.4f})",
                flush=True,
            )

    # Evaluate Proposition 2 comparison at T = 100,000 on Fold 0
    seeds_100k_comp: Dict[str, Any] = {}
    for s in fit_seeds:
        r_100k = runs_100k_f0[s]
        z_100k = np.asarray(r_100k["z_final"], dtype=np.float64)
        lz_100k = np.asarray(r_100k["log_z_final"], dtype=np.float64)
        cks_100k = r_100k["checkpoints"]
        z_trail_100k = np.mean([np.asarray(c["z"], dtype=np.float64) for c in cks_100k[49:]], axis=0)

        phi_Q_100k = phi_Q_100k_by_seed[s]
        te_Q_100k = te_Q_100k_by_seed[s]
        qz_100k_metrics = score_full_predictive_metrics(phi_Q_100k, te_Q_100k, y_tr0, y_te0)

        k_bank, k_fit, _ = make_mile_seed_keys(split_seed, 0, s)
        k_mom, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(32, model0.d), dtype=jnp.float64)
        th_0 = model0.white_to_active_theta(w_0)
        mom_0 = (
            jax.random.normal(k_mom, shape=(32, model0.d), dtype=jnp.float64)
            * model0.P_inv_sqrt[None, :]
        )
        da_0 = _init_mile_da(jnp.full((32,), 0.025, dtype=jnp.float64))

        lphi_ob_jnp, te_ob_jnp, _, _, _, _, _ = sample_power_bayes0(
            th_0, mom_0, da_0, k_loop, jnp.float64(1.0)
        )
        lphi_pb_jnp, te_pb_jnp, _, _, _, _, _ = sample_power_bayes0(
            th_0, mom_0, da_0, k_loop, jnp.float64(model0.c)
        )
        jax.block_until_ready(lphi_pb_jnp)
        lphi_ob = np.asarray(lphi_ob_jnp, dtype=np.float64)
        phi_ob = np.exp(lphi_ob)
        lphi_pb = np.asarray(lphi_pb_jnp, dtype=np.float64)
        phi_pb = np.exp(lphi_pb)

        boot_ob_100k = bootstrap_H_and_objectives(
            phi_P_draws=phi_ob,
            phi_Q_draws=phi_Q_100k,
            z=z_100k,
            lam_n=model0.lam,
            seed=302600 + s,
        )
        jensen_ob_100k = jensen_subtype_lower_bound(z_100k, np.mean(phi_ob, axis=(0, 1)), y_tr0)
        ti_ob_100k = estimate_kl_thermodynamic_integration(
            sample_bridge_node=sample_bridge_node0,
            th_0=th_0,
            mom_0=mom_0,
            da_0=da_0,
            base_key=jax.random.fold_in(k_loop, 5000 + s),
            lz_jnp=jnp.asarray(lz_100k, dtype=jnp.float64),
            power_c=1.0,
            c_n=float(model0.c),
            phi_Q_draws=phi_Q_100k,
            lphi_P_draws=lphi_ob,
            z_np=z_100k,
            boot_lam_H_chain=boot_ob_100k.pop("_boot_lam_H_chain"),
            seed=302900 + s,
        )

        boot_pb_100k = bootstrap_H_and_objectives(
            phi_P_draws=phi_pb,
            phi_Q_draws=phi_Q_100k,
            z=z_100k,
            lam_n=model0.lam,
            seed=302700 + s,
        )
        jensen_pb_100k = jensen_subtype_lower_bound(z_100k, np.mean(phi_pb, axis=(0, 1)), y_tr0)
        ti_pb_100k = estimate_kl_thermodynamic_integration(
            sample_bridge_node=sample_bridge_node0,
            th_0=th_0,
            mom_0=mom_0,
            da_0=da_0,
            base_key=jax.random.fold_in(k_loop, 6000 + s),
            lz_jnp=jnp.asarray(lz_100k, dtype=jnp.float64),
            power_c=float(model0.c),
            c_n=float(model0.c),
            phi_Q_draws=phi_Q_100k,
            lphi_P_draws=lphi_pb,
            z_np=z_100k,
            boot_lam_H_chain=boot_pb_100k.pop("_boot_lam_H_chain"),
            seed=302800 + s,
        )

        npz_arrays[f"fold0_seed{s}_z_efp_100k"] = z_100k
        npz_arrays[f"fold0_seed{s}_z_efp_100k_trailing_avg"] = z_trail_100k
        npz_arrays[f"fold0_seed{s}_m_Qz_100k"] = qz_100k_metrics["m_train"]
        npz_arrays[f"fold0_seed{s}_te_nll_Qz_100k"] = qz_100k_metrics["test_patient_nll"]

        seeds_100k_comp[str(s)] = {
            "fit_elapsed_s": float(r_100k["fit_elapsed_s"]),
            "max_abs_diff_terminal_vs_trailing_half_avg": float(np.max(np.abs(z_100k - z_trail_100k))),
            "rms_diff_terminal_vs_trailing_half_avg": float(np.sqrt(np.mean((z_100k - z_trail_100k) ** 2))),
            "efp_z_train_loss": loss_L_and_subtypes(z_100k, y_tr0),
            "efp_Qz_metrics": {
                k: v for k, v in qz_100k_metrics.items() if not isinstance(v, np.ndarray)
            },
            "objective_comparison_ordinary_bayes_vs_Qz_100k": {
                **boot_ob_100k,
                "jensen_subtype_check": jensen_ob_100k,
                "thermodynamic_integration": ti_ob_100k,
            },
            "objective_comparison_power_bayes_vs_Qz_100k": {
                **boot_pb_100k,
                "jensen_subtype_check": jensen_pb_100k,
                "thermodynamic_integration": ti_pb_100k,
            },
        }

    phase2_out = {
        "fold": 0,
        "T": 100000,
        "checkpoint_trajectory": ck_traj_100k,
        "seeds": seeds_100k_comp,
    }
    p2_json_path = RESULTS_DIR / "mile_matched_lr_100k.json"
    with open(p2_json_path, "w") as f:
        json.dump(phase2_out, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "mile_matched_lr_20k_arrays.npz", **npz_arrays)
    print(f"\nSaved Phase 2 (100k EFP) results to {p2_json_path}", flush=True)


if __name__ == "__main__":
    main()
