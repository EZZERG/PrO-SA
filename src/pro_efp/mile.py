"""High-dimensional PrO fitting on MILE leukemia expression data (markdowns/MILE_leukemia_experiment.md).

Implements:
  - RegularizedHorseshoeLogisticModel (2p + 2 unconstrained parameters, exact Jacobians,
    matrix-matrix GPU evaluation of tilt log-densities and gradients, and verified
    HalfCauchy <-> Gaussian transport for pCN).
  - Vectorized GPU runners (with dynamic array arguments and module-level XLA compilation cache) for:
      * EFP-MALA
      * EFP-GHMC
      * EFP-pCN
      * WGF (interacting-particle ULA log-score flow)
      * McLatchie2026 (joint finite-particle HMC on Theta^m with exponent m)
      * Newton (damped Cholesky dual solver on fixed prior support + continuous tilt evaluation)
      * OrdinaryBayes (full posterior HMC/GHMC with split-Rhat and ESS diagnostics)
      * Prevalence (training-fold C14 fraction baseline)
  - Independent frozen-tilt posterior sampler and PrO certificate calculator (G_hat, R_hat,
    chain-aware batch-means intervals with multiplicity correction, U_G, M(z)sqrt(2 U_G),
    and distance to reference z_ref).
  - Held-out posterior predictive NLL scorer, patient-paired contrasts, and subtype-stratified
    paired patient bootstrap.
  - Pre-run verification fixtures (fold isolation, NLL fixture, McLatchie m=1 Ordinary Bayes
    equivalence, and 1-atom certificate fixture).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401 - enforce float64 and non-preallocating GPU allocator
import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

from pro_efp.core import (
    bank_log_mu_hat,
    energy_and_grad_U_N,
    recursion_update_log_z,
)
from pro_efp.kernels import (
    DualAveragingState,
    current_step_size,
    hmc_theta_N_step,
    init_dual_averaging,
    update_dual_averaging,
)
from pro_efp.newton import (
    normalized_duality_gap,
    rms_fixed_point_residual,
    solve_newton_pro_log_score,
)

LOG_2PI = math.log(2.0 * math.pi)
LOG_2_OVER_PI = math.log(2.0 / math.pi)
PI_SQ_OVER_4 = (math.pi * math.pi) / 4.0
DEFAULT_SLAB_SCALE = 2.0
DEFAULT_LOG_S2 = math.log(DEFAULT_SLAB_SCALE * DEFAULT_SLAB_SCALE)
DEFAULT_INTERCEPT_SCALE = 2.5
DEFAULT_INTERCEPT_VAR = DEFAULT_INTERCEPT_SCALE * DEFAULT_INTERCEPT_SCALE

_MILE_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


# ---------------------------------------------------------------------------
# 1. Exact Half-Cauchy (on log scale) <-> Standard Normal transport bijection
# ---------------------------------------------------------------------------

def log_half_cauchy_to_normal(x: jnp.ndarray) -> jnp.ndarray:
    """Transport x = log(h / gamma) where h ~ HalfCauchy(gamma) to zeta ~ N(0, 1)."""
    s = jnp.where(x >= 0.0, 1.0, -1.0)
    u_tail = (2.0 / math.pi) * jnp.arctan(jnp.exp(-jnp.abs(x)))
    u_clipped = jnp.clip(u_tail, 1e-300, 0.5)
    return -s * ndtri(u_clipped)


def normal_to_log_half_cauchy(zeta: jnp.ndarray) -> jnp.ndarray:
    """Inverse transport from zeta ~ N(0, 1) to x = log(h / gamma) where h ~ HalfCauchy(gamma)."""
    s = jnp.where(zeta >= 0.0, 1.0, -1.0)
    u_tail = ndtr(-jnp.abs(zeta))
    u_clipped = jnp.clip(u_tail, 1e-300, 0.5)
    return -s * jnp.log(jnp.tan((0.5 * math.pi) * u_clipped))


# ---------------------------------------------------------------------------
# 2. Pure Array Primitives for Fast XLA Compilation (No Captured Large Constants)
# ---------------------------------------------------------------------------

def _white_to_theta_raw(
    w: jnp.ndarray,
    p: int,
    log_tau0: float | jnp.ndarray,
    intercept_scale: float = DEFAULT_INTERCEPT_SCALE,
) -> jnp.ndarray:
    a = w[..., 0:1] * intercept_scale
    u = w[..., 1 : 1 + p]
    w_ell = w[..., 1 + p : 1 + 2 * p]
    w_tau = w[..., 1 + 2 * p : 2 + 2 * p]
    ell = normal_to_log_half_cauchy(w_ell)
    ell_tau = log_tau0 + normal_to_log_half_cauchy(w_tau)
    return jnp.concatenate([a, u, ell, ell_tau], axis=-1)


def _theta_to_white_raw(
    theta: jnp.ndarray,
    p: int,
    log_tau0: float | jnp.ndarray,
    intercept_scale: float = DEFAULT_INTERCEPT_SCALE,
) -> jnp.ndarray:
    a = theta[..., 0:1] / intercept_scale
    u = theta[..., 1 : 1 + p]
    ell = theta[..., 1 + p : 1 + 2 * p]
    ell_tau = theta[..., 1 + 2 * p : 2 + 2 * p] - log_tau0
    w_ell = log_half_cauchy_to_normal(ell)
    w_tau = log_half_cauchy_to_normal(ell_tau)
    return jnp.concatenate([a, u, w_ell, w_tau], axis=-1)


def _decode_intercept_and_beta_raw(
    theta: jnp.ndarray,
    p: int,
    log_s2: float = DEFAULT_LOG_S2,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    a = theta[..., 0]
    u = theta[..., 1 : 1 + p]
    ell = theta[..., 1 + p : 1 + 2 * p]
    ell_tau = theta[..., 1 + 2 * p]

    two_lt_lj = 2.0 * (ell_tau[..., None] + ell)
    log_th2 = log_s2 + two_lt_lj - jnp.logaddexp(log_s2, two_lt_lj)
    tilde_h = jnp.exp(0.5 * log_th2)
    w_shrink = jax.nn.sigmoid(log_s2 - two_lt_lj)
    beta = u * tilde_h
    return a, beta, tilde_h, w_shrink


def _bank_log_prior_and_grad_raw(
    theta_bank: jnp.ndarray,
    p: int,
    log_tau0: float | jnp.ndarray,
    intercept_var: float = DEFAULT_INTERCEPT_VAR,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    a = theta_bank[:, 0]
    u = theta_bank[:, 1 : 1 + p]
    ell = theta_bank[:, 1 + p : 1 + 2 * p]
    x_tau = theta_bank[:, 1 + 2 * p] - log_tau0

    log_prior_const = (
        -0.5 * math.log(2.0 * math.pi * intercept_var)
        - 0.5 * float(p) * LOG_2PI
        + float(p + 1) * LOG_2_OVER_PI
    )
    lp_a = -0.5 * (a * a) / intercept_var
    lp_u = -0.5 * jnp.sum(u * u, axis=1)
    lp_ell = jnp.sum(ell - jax.nn.softplus(2.0 * ell), axis=1)
    lp_tau = x_tau - jax.nn.softplus(2.0 * x_tau)
    log_prior = log_prior_const + lp_a + lp_u + lp_ell + lp_tau

    g_lp_a = -a / intercept_var
    g_lp_u = -u
    g_lp_ell = -jnp.tanh(ell)
    g_lp_tau = -jnp.tanh(x_tau)
    return log_prior, g_lp_a, g_lp_u, g_lp_ell, g_lp_tau


def _bank_log_phi_raw(
    theta_bank: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    p: int,
    log_s2: float = DEFAULT_LOG_S2,
) -> jnp.ndarray:
    a, beta, _, _ = _decode_intercept_and_beta_raw(theta_bank, p, log_s2)
    v = a[:, None] + jnp.matmul(beta, X.T)
    sv = signs[None, :] * v
    return -jax.nn.softplus(-sv)


def _bank_log_q_and_grad_raw(
    theta_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    c: float | jnp.ndarray,
    p: int,
    log_s2: float = DEFAULT_LOG_S2,
    intercept_var: float = DEFAULT_INTERCEPT_VAR,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    log_prior, g_lp_a, g_lp_u, g_lp_ell, g_lp_tau = _bank_log_prior_and_grad_raw(
        theta_bank, p, log_tau0, intercept_var
    )
    a, beta, tilde_h, w_shrink = _decode_intercept_and_beta_raw(theta_bank, p, log_s2)

    v = a[:, None] + jnp.matmul(beta, X.T)
    sv = signs[None, :] * v
    log_phi = -jax.nn.softplus(-sv)
    one_minus_phi = jax.nn.sigmoid(-sv)

    ratios = jnp.exp(log_phi - log_z[None, :])
    psi = c * jnp.sum(ratios, axis=1)
    log_q = log_prior + psi

    g_v = (c * ratios) * signs[None, :] * one_minus_phi
    g_a = g_lp_a + jnp.sum(g_v, axis=1)
    g_beta = jnp.matmul(g_v, X)

    g_u = g_lp_u + g_beta * tilde_h
    bw = g_beta * beta * w_shrink
    g_ell = g_lp_ell + bw
    g_tau = g_lp_tau + jnp.sum(bw, axis=1)

    grad_log_q = jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
    return log_q, grad_log_q, log_phi


def _bank_energy_and_grad_U_N_raw(
    theta_bank: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    c: float | jnp.ndarray,
    p: int,
    log_s2: float = DEFAULT_LOG_S2,
    intercept_var: float = DEFAULT_INTERCEPT_VAR,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    N = theta_bank.shape[0]
    log_prior, g_lp_a, g_lp_u, g_lp_ell, g_lp_tau = _bank_log_prior_and_grad_raw(
        theta_bank, p, log_tau0, intercept_var
    )
    a, beta, tilde_h, w_shrink = _decode_intercept_and_beta_raw(theta_bank, p, log_s2)

    v = a[:, None] + jnp.matmul(beta, X.T)
    sv = signs[None, :] * v
    log_phi_bank = -jax.nn.softplus(-sv)
    one_minus_phi = jax.nn.sigmoid(-sv)

    log_mu_hat = bank_log_mu_hat(log_phi_bank)
    U_N = -jnp.sum(log_prior) - (float(N) * c) * jnp.sum(log_mu_hat)

    ratios = jnp.exp(log_phi_bank - log_mu_hat[None, :])
    g_v = (c * ratios) * signs[None, :] * one_minus_phi
    g_a = g_lp_a + jnp.sum(g_v, axis=1)
    g_beta = jnp.matmul(g_v, X)
    g_u = g_lp_u + g_beta * tilde_h
    bw = g_beta * beta * w_shrink
    g_ell = g_lp_ell + bw
    g_tau = g_lp_tau + jnp.sum(bw, axis=1)

    grad_log_q = jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
    grad_U_N = -grad_log_q
    return U_N, grad_U_N, log_phi_bank, log_mu_hat


def _bank_ordinary_bayes_log_post_and_grad_raw(
    theta_bank: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    p: int,
    log_s2: float = DEFAULT_LOG_S2,
    intercept_var: float = DEFAULT_INTERCEPT_VAR,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    log_prior, g_lp_a, g_lp_u, g_lp_ell, g_lp_tau = _bank_log_prior_and_grad_raw(
        theta_bank, p, log_tau0, intercept_var
    )
    a, beta, tilde_h, w_shrink = _decode_intercept_and_beta_raw(theta_bank, p, log_s2)

    v = a[:, None] + jnp.matmul(beta, X.T)
    sv = signs[None, :] * v
    log_phi_bank = -jax.nn.softplus(-sv)
    one_minus_phi = jax.nn.sigmoid(-sv)

    log_post = log_prior + jnp.sum(log_phi_bank, axis=1)

    g_v = signs[None, :] * one_minus_phi
    g_a = g_lp_a + jnp.sum(g_v, axis=1)
    g_beta = jnp.matmul(g_v, X)
    g_u = g_lp_u + g_beta * tilde_h
    bw = g_beta * beta * w_shrink
    g_ell = g_lp_ell + bw
    g_tau = g_lp_tau + jnp.sum(bw, axis=1)

    grad_log_post = jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
    return log_post, grad_log_post, log_phi_bank


# ---------------------------------------------------------------------------
# 3. Shared Statistical Model Class
# ---------------------------------------------------------------------------

class RegularizedHorseshoeLogisticModel:
    """Noncentered regularized horseshoe logistic regression model (MILE_leukemia_experiment.md)."""

    def __init__(
        self,
        X: np.ndarray | jnp.ndarray,
        y: np.ndarray | jnp.ndarray,
        p0: float = 10.0,
        slab_scale: float = DEFAULT_SLAB_SCALE,
        intercept_scale: float = DEFAULT_INTERCEPT_SCALE,
        lam_coef: float = 10.0,
        lam: Optional[float] = None,
    ):
        X_np = np.asarray(X, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64)
        if X_np.ndim != 2:
            raise ValueError(f"Expected 2-D design matrix X, got shape {X_np.shape}")
        n, p = X_np.shape
        if y_np.shape != (n,):
            raise ValueError(f"Expected label vector y of shape ({n},), got {y_np.shape}")

        self.n = int(n)
        self.p = int(p)
        self.d = 2 * self.p + 2
        self.lam_coef = float(lam_coef)
        self.lam = (
            self.lam_coef * math.sqrt(float(self.n))
            if lam is None
            else float(lam)
        )
        self.c = self.lam / float(self.n)

        self.p0 = float(p0)
        self.slab_scale = float(slab_scale)
        self.log_s2 = math.log(self.slab_scale * self.slab_scale)
        self.intercept_scale = float(intercept_scale)
        self.intercept_var = self.intercept_scale * self.intercept_scale

        self.y_bar = float(np.mean(y_np))
        eff_p0 = min(self.p0, 0.5 * float(self.p))
        denom = math.sqrt(max(float(self.n) * self.y_bar * (1.0 - self.y_bar), 1e-12))
        self.tau0 = (eff_p0 / max(float(self.p) - eff_p0, 1.0)) / denom
        self.log_tau0 = math.log(self.tau0)

        self.X = jnp.asarray(X_np, dtype=jnp.float64)
        self.y = jnp.asarray(y_np, dtype=jnp.float64)
        self.signs = jnp.asarray(2.0 * y_np - 1.0, dtype=jnp.float64)

        p_diag_np = np.empty(self.d, dtype=np.float64)
        p_diag_np[0] = 0.05
        p_diag_np[1 : 1 + self.p] = 1.0
        p_diag_np[1 + self.p : 1 + 2 * self.p] = PI_SQ_OVER_4
        p_diag_np[1 + 2 * self.p] = 0.25

        self.P_diag = jnp.asarray(p_diag_np, dtype=jnp.float64)
        self.P_sqrt = jnp.sqrt(self.P_diag)
        self.P_inv = 1.0 / self.P_diag
        self.P_inv_sqrt = 1.0 / self.P_sqrt

        self._log_prior_const = (
            -0.5 * math.log(2.0 * math.pi * self.intercept_var)
            - 0.5 * float(self.p) * LOG_2PI
            + float(self.p + 1) * LOG_2_OVER_PI
        )

    def theta_to_white(self, theta: jnp.ndarray) -> jnp.ndarray:
        return _theta_to_white_raw(theta, self.p, self.log_tau0, self.intercept_scale)

    def white_to_theta(self, w: jnp.ndarray) -> jnp.ndarray:
        return _white_to_theta_raw(w, self.p, self.log_tau0, self.intercept_scale)

    def white_to_active_theta(self, w: jnp.ndarray) -> jnp.ndarray:
        a0 = -1.5 + 0.25 * w[..., 0:1]
        u0 = w[..., 1 : 1 + self.p]
        ell0 = 0.5 * w[..., 1 + self.p : 1 + 2 * self.p]
        tau_center = -0.5 * math.log(float(self.p))
        ltau0 = tau_center + 0.25 * w[..., 1 + 2 * self.p : 2 + 2 * self.p]
        return jnp.concatenate([a0, u0, ell0, ltau0], axis=-1)

    def sample_prior(self, key: jax.Array, N: int) -> jnp.ndarray:
        w = jax.random.normal(key, shape=(N, self.d), dtype=jnp.float64)
        return self.white_to_theta(w)

    def decode_intercept_and_beta(
        self, theta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _decode_intercept_and_beta_raw(theta, self.p, self.log_s2)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        lp, _, _, _, _ = _bank_log_prior_and_grad_raw(
            theta[None, :], self.p, self.log_tau0, self.intercept_var
        )
        return lp[0]

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        lp, ga, gu, gell, gtau = _bank_log_prior_and_grad_raw(
            theta[None, :], self.p, self.log_tau0, self.intercept_var
        )
        grad = jnp.concatenate([ga, gu[0], gell[0], gtau], axis=0)
        return lp[0], grad

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        return _bank_log_phi_raw(theta[None, :], self.X, self.signs, self.p, self.log_s2)[0]

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        a, beta, tilde_h, w_shrink = self.decode_intercept_and_beta(theta)
        v = a + self.X @ beta
        sv = self.signs * v
        log_phi = -jax.nn.softplus(-sv)
        g_v = self.signs * jax.nn.sigmoid(-sv)

        g_a = g_v[:, None]
        g_beta = g_v[:, None] * self.X
        g_u = g_beta * tilde_h[None, :]
        bw = g_beta * (beta * w_shrink)[None, :]
        g_ell = bw
        g_tau = jnp.sum(bw, axis=1, keepdims=True)
        grad_log_phi = jnp.concatenate([g_a, g_u, g_ell, g_tau], axis=1)
        return log_phi, grad_log_phi

    def log_q_tilde_only_single(
        self, theta: jnp.ndarray, log_z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        lq, lphi = self.bank_log_q_only(theta[None, :], log_z)
        return lq[0], lphi[0]

    def log_q_tilde_and_grad_single(
        self, theta: jnp.ndarray, log_z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        lq, glq, lphi = self.bank_log_q_and_grad(theta[None, :], log_z)
        return lq[0], glq[0], lphi[0]

    def bank_log_prior_and_grad(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _bank_log_prior_and_grad_raw(
            theta_bank, self.p, self.log_tau0, self.intercept_var
        )

    def bank_log_phi(self, theta_bank: jnp.ndarray) -> jnp.ndarray:
        return _bank_log_phi_raw(theta_bank, self.X, self.signs, self.p, self.log_s2)

    def bank_log_q_only(
        self, theta_bank: jnp.ndarray, log_z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        log_prior, _, _, _, _ = self.bank_log_prior_and_grad(theta_bank)
        log_phi = self.bank_log_phi(theta_bank)
        ratios = jnp.exp(log_phi - log_z[None, :])
        log_q = log_prior + self.c * jnp.sum(ratios, axis=1)
        return log_q, log_phi

    def bank_log_q_and_grad(
        self, theta_bank: jnp.ndarray, log_z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _bank_log_q_and_grad_raw(
            theta_bank,
            log_z,
            self.X,
            self.signs,
            self.log_tau0,
            self.c,
            self.p,
            self.log_s2,
            self.intercept_var,
        )

    def bank_energy_and_grad_U_N(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _bank_energy_and_grad_U_N_raw(
            theta_bank,
            self.X,
            self.signs,
            self.log_tau0,
            self.c,
            self.p,
            self.log_s2,
            self.intercept_var,
        )

    def bank_ordinary_bayes_log_post_and_grad(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _bank_ordinary_bayes_log_post_and_grad_raw(
            theta_bank,
            self.X,
            self.signs,
            self.log_tau0,
            self.p,
            self.log_s2,
            self.intercept_var,
        )


# ---------------------------------------------------------------------------
# 4. Raw Batched Transition Kernels (No Captured Model Constants)
# ---------------------------------------------------------------------------

def _mala_step_raw(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    P_diag: jnp.ndarray,
    P_sqrt: jnp.ndarray,
    P_inv: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    c: float | jnp.ndarray,
    p: int,
    cached_curr: Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = None,
):
    N = theta_bank.shape[0]
    k_noise, k_u = jax.random.split(key)

    if cached_curr is None:
        lq_curr, glq_curr, lphi_curr = _bank_log_q_and_grad_raw(
            theta_bank, log_z, X, signs, log_tau0, c, p
        )
        init_evals = N
    else:
        lq_curr, glq_curr, lphi_curr = cached_curr
        init_evals = 0

    eps = step_sizes[:, None]
    eps2 = eps * eps
    xi = jax.random.normal(k_noise, shape=theta_bank.shape, dtype=jnp.float64)
    mean_fwd = theta_bank + 0.5 * eps2 * (P_diag[None, :] * glq_curr)
    theta_prop = mean_fwd + eps * (P_sqrt[None, :] * xi)

    lq_prop, glq_prop, lphi_prop = _bank_log_q_and_grad_raw(
        theta_prop, log_z, X, signs, log_tau0, c, p
    )
    mean_rev = theta_prop + 0.5 * eps2 * (P_diag[None, :] * glq_prop)

    diff_fwd = theta_prop - mean_fwd
    diff_rev = theta_bank - mean_rev
    log_q_fwd = -0.5 * jnp.sum((diff_fwd * diff_fwd) * P_inv[None, :], axis=1) / (
        step_sizes * step_sizes
    )
    log_q_rev = -0.5 * jnp.sum((diff_rev * diff_rev) * P_inv[None, :], axis=1) / (
        step_sizes * step_sizes
    )

    log_alpha = (lq_prop + log_q_rev) - (lq_curr + log_q_fwd)
    accept_probs = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_u, shape=(N,), dtype=jnp.float64)
    accepted = u < accept_probs

    theta_next = jnp.where(accepted[:, None], theta_prop, theta_bank)
    lq_next = jnp.where(accepted, lq_prop, lq_curr)
    glq_next = jnp.where(accepted[:, None], glq_prop, glq_curr)
    lphi_next = jnp.where(accepted[:, None], lphi_prop, lphi_curr)
    return (
        theta_next,
        lq_next,
        glq_next,
        lphi_next,
        accept_probs,
        jnp.int64(init_evals + N),
    )


def _ghmc_step_raw(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    mom_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    P_diag: jnp.ndarray,
    P_inv_sqrt: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    c: float | jnp.ndarray,
    p: int,
    L_f: int = 2,
    rho: float = 0.9,
    cached_curr: Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = None,
):
    N = theta_bank.shape[0]
    k_noise, k_u = jax.random.split(key)

    if cached_curr is None:
        lq_curr, glq_curr, lphi_curr = _bank_log_q_and_grad_raw(
            theta_bank, log_z, X, signs, log_tau0, c, p
        )
        init_evals = N
    else:
        lq_curr, glq_curr, lphi_curr = cached_curr
        init_evals = 0

    eps = step_sizes[:, None]
    xi = jax.random.normal(k_noise, shape=theta_bank.shape, dtype=jnp.float64)
    mom_plus = rho * mom_bank + math.sqrt(max(1.0 - rho * rho, 0.0)) * (
        P_inv_sqrt[None, :] * xi
    )

    def leapfrog_body(carry, _):
        th, mom, glq, _, _ = carry
        mom_half = mom + 0.5 * eps * glq
        th_next = th + eps * (P_diag[None, :] * mom_half)
        lq_next, glq_next, lphi_next = _bank_log_q_and_grad_raw(
            th_next, log_z, X, signs, log_tau0, c, p
        )
        mom_next = mom_half + 0.5 * eps * glq_next
        return (th_next, mom_next, glq_next, lq_next, lphi_next), None

    init_lf = (theta_bank, mom_plus, glq_curr, lq_curr, lphi_curr)
    (th_prop, mom_prop, glq_prop, lq_prop, lphi_prop), _ = jax.lax.scan(
        leapfrog_body, init_lf, None, length=L_f
    )

    kin_curr = 0.5 * jnp.sum((mom_plus * mom_plus) * P_diag[None, :], axis=1)
    kin_prop = 0.5 * jnp.sum((mom_prop * mom_prop) * P_diag[None, :], axis=1)
    log_alpha = (lq_prop - kin_prop) - (lq_curr - kin_curr)
    accept_probs = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_u, shape=(N,), dtype=jnp.float64)
    accepted = u < accept_probs

    theta_next = jnp.where(accepted[:, None], th_prop, theta_bank)
    mom_next = jnp.where(accepted[:, None], mom_prop, -mom_plus)
    lq_next = jnp.where(accepted, lq_prop, lq_curr)
    glq_next = jnp.where(accepted[:, None], glq_prop, glq_curr)
    lphi_next = jnp.where(accepted[:, None], lphi_prop, lphi_curr)
    return (
        theta_next,
        mom_next,
        lq_next,
        glq_next,
        lphi_next,
        accept_probs,
        jnp.int64(init_evals + N * L_f),
    )


def _pcn_step_raw(
    key: jax.Array,
    w_bank: jnp.ndarray,
    theta_bank: jnp.ndarray,
    log_phi_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    X: jnp.ndarray,
    signs: jnp.ndarray,
    log_tau0: float | jnp.ndarray,
    c: float | jnp.ndarray,
    p: int,
):
    N = w_bank.shape[0]
    k_noise, k_u = jax.random.split(key)

    beta = jnp.clip(step_sizes, 1e-5, 0.9999)[:, None]
    rho = jnp.sqrt(jnp.maximum(1.0 - beta * beta, 0.0))

    xi = jax.random.normal(k_noise, shape=w_bank.shape, dtype=jnp.float64)
    w_prop = rho * w_bank + beta * xi
    theta_prop = _white_to_theta_raw(w_prop, p, log_tau0)
    log_phi_prop = _bank_log_phi_raw(theta_prop, X, signs, p)

    psi_curr = c * jnp.sum(jnp.exp(log_phi_bank - log_z[None, :]), axis=1)
    psi_prop = c * jnp.sum(jnp.exp(log_phi_prop - log_z[None, :]), axis=1)

    log_alpha = psi_prop - psi_curr
    accept_probs = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_u, shape=(N,), dtype=jnp.float64)
    accepted = u < accept_probs

    w_next = jnp.where(accepted[:, None], w_prop, w_bank)
    theta_next = jnp.where(accepted[:, None], theta_prop, theta_bank)
    log_phi_next = jnp.where(accepted[:, None], log_phi_prop, log_phi_bank)
    return w_next, theta_next, log_phi_next, accept_probs, jnp.int64(N)


# Public convenience wrappers preserving the model-based signature:
def bank_mala_step(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    model: RegularizedHorseshoeLogisticModel,
    cached_curr: Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = None,
):
    return _mala_step_raw(
        key,
        theta_bank,
        log_z,
        step_sizes,
        model.X,
        model.signs,
        model.P_diag,
        model.P_sqrt,
        model.P_inv,
        model.log_tau0,
        model.c,
        model.p,
        cached_curr=cached_curr,
    )


def bank_ghmc_step(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    mom_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    model: RegularizedHorseshoeLogisticModel,
    L_f: int = 2,
    rho: float = 0.9,
    cached_curr: Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = None,
):
    return _ghmc_step_raw(
        key,
        theta_bank,
        mom_bank,
        log_z,
        step_sizes,
        model.X,
        model.signs,
        model.P_diag,
        model.P_inv_sqrt,
        model.log_tau0,
        model.c,
        model.p,
        L_f=L_f,
        rho=rho,
        cached_curr=cached_curr,
    )


def bank_pcn_step(
    key: jax.Array,
    w_bank: jnp.ndarray,
    theta_bank: jnp.ndarray,
    log_phi_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    step_sizes: jnp.ndarray,
    model: RegularizedHorseshoeLogisticModel,
):
    return _pcn_step_raw(
        key,
        w_bank,
        theta_bank,
        log_phi_bank,
        log_z,
        step_sizes,
        model.X,
        model.signs,
        model.log_tau0,
        model.c,
        model.p,
    )


# ---------------------------------------------------------------------------
# 5. Cached JIT Builders for Frozen-Tilt Sampler and All Runners
# ---------------------------------------------------------------------------

def _init_mile_da(step_0: float | jnp.ndarray) -> DualAveragingState:
    s0 = jnp.asarray(step_0, dtype=jnp.float64)
    log_s0 = jnp.log(s0)
    return DualAveragingState(
        log_step=log_s0,
        log_step_bar=log_s0,
        h_bar=jnp.zeros_like(s0, dtype=jnp.float64),
        mu=jnp.log(1.5 * s0),
        count=jnp.zeros_like(s0, dtype=jnp.int64),
    )


def _get_frozen_tilt_sampler_jit(
    p: int,
    K_chains: int,
    B_warmup: int,
    M_samples: int,
    kernel_type: str,
    ghmc_L_f: int,
    ghmc_rho: float,
    target_accept: float,
):
    cache_key = (
        "frozen_tilt",
        int(p),
        int(K_chains),
        int(B_warmup),
        int(M_samples),
        str(kernel_type),
        int(ghmc_L_f),
        float(ghmc_rho),
        float(target_accept),
    )
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    total_steps = B_warmup + M_samples

    def _run(
        w_init,
        th_init,
        mom_init,
        lq0,
        glq0,
        lphi0,
        da_init,
        lz,
        X,
        signs,
        X_te,
        P_diag,
        P_sqrt,
        P_inv,
        P_inv_sqrt,
        log_tau0,
        c,
        loop_key,
        init_evals,
    ):
        step_keys = jax.random.split(loop_key, total_steps)

        def step_fn(t_idx, carry, sk, adapt_active: bool):
            w_c, th_c, mom_c, lq_c, glq_c, lphi_c, da_c, cum_evals = carry
            max_step = 0.9999 if kernel_type == "pcn" else 0.10
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, max_step)

            if kernel_type == "ghmc":
                th_n, mom_n, lq_n, glq_n, lphi_n, acc, s_evals = _ghmc_step_raw(
                    sk,
                    th_c,
                    mom_c,
                    lz,
                    steps,
                    X,
                    signs,
                    P_diag,
                    P_inv_sqrt,
                    log_tau0,
                    c,
                    p,
                    L_f=ghmc_L_f,
                    rho=ghmc_rho,
                    cached_curr=(lq_c, glq_c, lphi_c),
                )
                w_n = w_c
            elif kernel_type == "mala":
                th_n, lq_n, glq_n, lphi_n, acc, s_evals = _mala_step_raw(
                    sk,
                    th_c,
                    lz,
                    steps,
                    X,
                    signs,
                    P_diag,
                    P_sqrt,
                    P_inv,
                    log_tau0,
                    c,
                    p,
                    cached_curr=(lq_c, glq_c, lphi_c),
                )
                w_n = w_c
                mom_n = mom_c
            else:
                w_n, th_n, lphi_n, acc, s_evals = _pcn_step_raw(
                    sk, w_c, th_c, lphi_c, lz, steps, X, signs, log_tau0, c, p
                )
                lq_n = lq_c
                glq_n = glq_c
                mom_n = mom_c

            da_n = update_dual_averaging(
                da_c, acc, target_accept, active=adapt_active, gamma=0.15, t0=20.0
            )
            return (w_n, th_n, mom_n, lq_n, glq_n, lphi_n, da_n, cum_evals + s_evals), acc

        # Phase 1: Warm-up via fori_loop (zero history memory allocation)
        def warmup_body(t_idx, carry):
            new_carry, _ = step_fn(t_idx, carry, step_keys[t_idx], True)
            return new_carry

        init_carry = (
            w_init,
            th_init,
            mom_init,
            lq0,
            glq0,
            lphi0,
            da_init,
            jnp.int64(init_evals),
        )
        post_warmup_carry = jax.lax.fori_loop(0, B_warmup, warmup_body, init_carry)

        # Phase 2: Post-warmup sampling via scan
        def sample_body(carry, sk):
            new_carry, acc = step_fn(B_warmup, carry, sk, False)
            th_n = new_carry[1]
            lphi_n = new_carry[5]
            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_n, p)
            v_te = a_n[:, None] + jnp.matmul(beta_n, X_te.T)
            log_p_c14_te = -jax.nn.softplus(-v_te)
            return new_carry, (lphi_n, log_p_c14_te, a_n, th_n[:, -1], acc)

        final_carry, hist = jax.lax.scan(
            sample_body, post_warmup_carry, step_keys[B_warmup:]
        )
        return final_carry[-1], current_step_size(final_carry[6], False), hist

    compiled = jax.jit(_run)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def sample_frozen_tilt(
    model: RegularizedHorseshoeLogisticModel,
    log_z: np.ndarray | jnp.ndarray,
    seed: int = 101,
    K_chains: int = 8,
    B_warmup: int = 150,
    M_samples: int = 200,
    kernel_type: str = "ghmc",
    init_step: float = 0.03,
    ghmc_L_f: int = 2,
    ghmc_rho: float = 0.9,
    target_accept: Optional[float] = None,
    X_test: Optional[np.ndarray | jnp.ndarray] = None,
) -> Dict[str, Any]:
    """Run K_chains independent Markov chains initialized from Pi targeting Q_z at frozen log_z."""
    t0 = time.perf_counter()
    lz = jnp.asarray(log_z, dtype=jnp.float64)
    has_test = X_test is not None
    X_te = jnp.asarray(X_test, dtype=jnp.float64) if has_test else model.X[:1, :]

    if target_accept is None:
        if kernel_type == "ghmc":
            target_accept = 0.65
        elif kernel_type == "mala":
            target_accept = 0.574
        else:
            target_accept = 0.234

    root_key = jax.random.PRNGKey(int(seed))
    k_init, k_mom, k_loop = jax.random.split(root_key, 3)

    w_raw = jax.random.normal(k_init, shape=(K_chains, model.d), dtype=jnp.float64)
    th_init = model.white_to_active_theta(w_raw) if kernel_type != "pcn" else model.white_to_theta(w_raw)
    w_init = model.theta_to_white(th_init) if kernel_type != "pcn" else w_raw
    mom_init = (
        jax.random.normal(k_mom, shape=(K_chains, model.d), dtype=jnp.float64)
        * model.P_inv_sqrt[None, :]
    )
    da_init = _init_mile_da(jnp.full((K_chains,), init_step, dtype=jnp.float64))

    if kernel_type in ("mala", "ghmc"):
        lq0, glq0, lphi0 = model.bank_log_q_and_grad(th_init, lz)
        init_evals = K_chains
    else:
        lphi0 = model.bank_log_phi(th_init)
        lq0 = jnp.zeros((K_chains,), dtype=jnp.float64)
        glq0 = jnp.zeros_like(th_init)
        init_evals = K_chains

    runner = _get_frozen_tilt_sampler_jit(
        model.p,
        K_chains,
        B_warmup,
        M_samples,
        kernel_type,
        ghmc_L_f,
        ghmc_rho,
        target_accept,
    )
    total_evals, final_steps, (lphi_h, te_lp_h, a_h, ltau_h, acc_h) = runner(
        w_init,
        th_init,
        mom_init,
        lq0,
        glq0,
        lphi0,
        da_init,
        lz,
        model.X,
        model.signs,
        X_te,
        model.P_diag,
        model.P_sqrt,
        model.P_inv,
        model.P_inv_sqrt,
        model.log_tau0,
        model.c,
        k_loop,
        init_evals,
    )
    jax.block_until_ready(lphi_h)
    lphi_post = np.asarray(jnp.swapaxes(lphi_h, 0, 1), dtype=np.float64)  # (K, M, n)
    te_post = (
        np.asarray(jnp.swapaxes(te_lp_h, 0, 1), dtype=np.float64)
        if has_test
        else None
    )
    a_post = np.asarray(jnp.swapaxes(a_h, 0, 1), dtype=np.float64)
    ltau_post = np.asarray(jnp.swapaxes(ltau_h, 0, 1), dtype=np.float64)
    acc_post = float(np.mean(np.asarray(acc_h, dtype=np.float64)))
    elapsed = time.perf_counter() - t0

    return {
        "log_phi_draws": lphi_post,
        "test_log_c14_draws": te_post,
        "intercept_draws": a_post,
        "log_tau_draws": ltau_post,
        "eval_count": int(total_evals),
        "mean_accept": acc_post,
        "adapted_step_mean": float(np.mean(np.asarray(final_steps))),
        "elapsed_s": elapsed,
    }


def compute_split_rhat_and_ess(chains_2d: np.ndarray) -> Tuple[float, float]:
    """Compute Gelman-Rubin split-Rhat and bulk ESS for an array of shape (K, M)."""
    arr = np.asarray(chains_2d, dtype=np.float64)
    K, M = arr.shape
    half = M // 2
    if half < 2:
        return float("nan"), float("nan")
    split = np.concatenate([arr[:, :half], arr[:, 2 * half - half : 2 * half]], axis=0)
    m_chains, n_steps = split.shape

    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n_steps * np.var(chain_means, ddof=1))
    if W <= 1e-30:
        return 1.0, float(m_chains * n_steps)
    var_hat = ((n_steps - 1.0) / float(n_steps)) * W + (1.0 / float(n_steps)) * B
    rhat = math.sqrt(max(var_hat / W, 0.0))

    centered = split - chain_means[:, None]
    rho1_num = float(np.mean(centered[:, :-1] * centered[:, 1:]))
    rho1 = np.clip(rho1_num / max(var_hat, 1e-30), -0.99, 0.99)
    ess = (m_chains * n_steps) * (1.0 - rho1) / max(1.0 + rho1, 1e-6)
    return float(rhat), float(min(ess, float(m_chains * n_steps)))


def evaluate_pro_certificate(
    z: np.ndarray,
    phi_draws: Optional[np.ndarray] = None,
    exact_mu: Optional[np.ndarray] = None,
    z_ref: Optional[np.ndarray] = None,
    confidence_level: float = 0.95,
    num_checkpoints_in_family: int = 1,
    num_batches_per_chain: int = 5,
    max_acceptable_rhat: float = 1.15,
) -> Dict[str, Any]:
    """Compute the PrO fitting certificate at frozen coordinate z (MILE_leukemia_experiment.md)."""
    z_arr = np.asarray(z, dtype=np.float64)
    n = z_arr.shape[0]
    if np.any(z_arr <= 0.0) or not np.all(np.isfinite(z_arr)):
        return {
            "status": "invalid_z",
            "G_hat": float("nan"),
            "G_se": float("nan"),
            "U_G": float("nan"),
            "R_hat": float("nan"),
            "M_z": float("nan"),
            "rms_error_bound_plugin": float("nan"),
            "rms_error_bound_upper": float("nan"),
            "dist_to_ref": float("nan"),
            "bound_resolved": False,
            "meets_1pct_threshold": False,
        }

    M_z = float(max(1.0, float(np.max(z_arr))))
    dist_to_ref = (
        rms_fixed_point_residual(z_arr, np.asarray(z_ref, dtype=np.float64))
        if z_ref is not None
        else float("nan")
    )

    if exact_mu is not None:
        mu_arr = np.asarray(exact_mu, dtype=np.float64)
        G_val = normalized_duality_gap(z_arr, mu_arr)
        R_val = rms_fixed_point_residual(z_arr, mu_arr)
        err_bound = float(M_z * math.sqrt(max(2.0 * G_val, 0.0)))
        return {
            "status": "exact",
            "G_hat": float(G_val),
            "G_se": 0.0,
            "U_G": float(G_val),
            "R_hat": float(R_val),
            "M_z": M_z,
            "rms_error_bound_plugin": err_bound,
            "rms_error_bound_upper": err_bound,
            "dist_to_ref": dist_to_ref,
            "rhat_median": 1.0,
            "rhat_max": 1.0,
            "ess_median": float("inf"),
            "min_lower_endpoint": float(np.min(mu_arr)),
            "confidence_level": 1.0,
            "bound_resolved": True,
            "meets_1pct_threshold": bool(err_bound <= 0.01 + 1e-15),
        }

    if phi_draws is None:
        raise ValueError("Must provide either phi_draws or exact_mu.")

    draws = np.asarray(phi_draws, dtype=np.float64)
    if draws.ndim != 3 or draws.shape[2] != n:
        raise ValueError(f"Expected phi_draws of shape (K, M, {n}), got {draws.shape}")
    K, M, _ = draws.shape

    chain_means = np.mean(draws, axis=1)  # (K, n)
    mu_hat = np.mean(chain_means, axis=0)  # (n,)

    G_hat = normalized_duality_gap(z_arr, mu_hat)
    R_hat = rms_fixed_point_residual(z_arr, mu_hat)

    if K >= 2:
        jk_vals = np.empty(K, dtype=np.float64)
        for k in range(K):
            mask = np.arange(K) != k
            mu_loo = np.mean(chain_means[mask], axis=0)
            jk_vals[k] = normalized_duality_gap(z_arr, mu_loo)
        jk_mean = float(np.mean(jk_vals))
        G_se = float(math.sqrt(((K - 1.0) / float(K)) * np.sum((jk_vals - jk_mean) ** 2)))
    else:
        G_se = float("nan")

    rhats = np.empty(n, dtype=np.float64)
    esses = np.empty(n, dtype=np.float64)
    for i in range(n):
        rhats[i], esses[i] = compute_split_rhat_and_ess(draws[:, :, i])
    rhat_med = float(np.nanmedian(rhats))
    rhat_max = float(np.nanmax(rhats))
    ess_med = float(np.nanmedian(esses))

    B_bm = max(1, min(int(num_batches_per_chain), M // 4))
    batch_len = M // B_bm
    trimmed = draws[:, : B_bm * batch_len, :].reshape(K, B_bm, batch_len, n)
    batch_means = np.mean(trimmed, axis=2).reshape(K * B_bm, n)

    se_bm = np.std(batch_means, axis=0, ddof=1) / math.sqrt(float(K * B_bm))
    if K >= 2:
        se_chain = np.std(chain_means, axis=0, ddof=1) / math.sqrt(float(K))
        se_coord = np.maximum(se_bm, se_chain)
        df = max(K * B_bm - 1, 1)
    else:
        se_coord = se_bm
        df = max(B_bm - 1, 1)

    alpha_total = 1.0 - float(confidence_level)
    m_tests = max(1, int(n) * max(1, int(num_checkpoints_in_family)))
    alpha_per_tail = alpha_total / float(2 * m_tests)
    t_crit = float(student_t.ppf(1.0 - alpha_per_tail, df=df))

    ell = mu_hat - t_crit * se_coord
    u = mu_hat + t_crit * se_coord
    min_ell = float(np.min(ell))
    mixing_ok = bool(np.isfinite(rhat_med) and (rhat_med <= max_acceptable_rhat))

    if min_ell > 0.0 and mixing_ok:
        u_l = np.log(ell) - np.log(z_arr)
        u_u = np.log(u) - np.log(z_arr)
        h_l = np.expm1(u_l) - u_l
        h_u = np.expm1(u_u) - u_u
        U_G = float(np.mean(np.maximum(h_l, h_u)))
        err_upper = float(M_z * math.sqrt(max(2.0 * U_G, 0.0)))
        bound_resolved = True
        status = "resolved"
    else:
        U_G = float("nan")
        err_upper = float("nan")
        bound_resolved = False
        status = "nonpositive_lower_endpoint" if min_ell <= 0.0 else "inadequate_mixing"

    err_plugin = float(M_z * math.sqrt(max(2.0 * G_hat, 0.0)))

    return {
        "status": status,
        "G_hat": float(G_hat),
        "G_se": float(G_se),
        "U_G": float(U_G),
        "R_hat": float(R_hat),
        "M_z": M_z,
        "rms_error_bound_plugin": err_plugin,
        "rms_error_bound_upper": err_upper,
        "dist_to_ref": dist_to_ref,
        "rhat_median": rhat_med,
        "rhat_max": rhat_max,
        "ess_median": ess_med,
        "min_lower_endpoint": min_ell,
        "confidence_level": float(confidence_level),
        "bound_resolved": bound_resolved,
        "meets_1pct_threshold": bool(bound_resolved and (err_upper <= 0.01)),
    }


# ---------------------------------------------------------------------------
# 6. Held-out Predictive NLL Scorer and Paired Patient Comparisons
# ---------------------------------------------------------------------------

def score_predictions_from_log_c14_draws(
    log_p_c14_draws: np.ndarray,
    y_true: np.ndarray,
    log_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute held-out posterior predictive probabilities and observed-label NLL
    by averaging probabilities over the posterior BEFORE taking the logarithm.
    """
    lp1 = np.asarray(log_p_c14_draws, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    n_pat = y_arr.shape[0]

    if lp1.ndim == 3:
        K, M, _ = lp1.shape
        lp1_flat = lp1.reshape(K * M, n_pat)
    elif lp1.ndim == 2:
        K = 1
        M = lp1.shape[0]
        lp1_flat = lp1
    else:
        raise ValueError(f"Expected 2-D or 3-D log_p_c14_draws, got {lp1.shape}")

    S = lp1_flat.shape[0]
    if log_weights is None:
        lw = np.full((S, 1), -math.log(float(S)), dtype=np.float64)
    else:
        lw_in = np.asarray(log_weights, dtype=np.float64).reshape(S, 1)
        lw = lw_in - float(logsumexp(lw_in))

    with np.errstate(divide="ignore", invalid="ignore"):
        lp0_flat = np.where(
            lp1_flat < -1e-7,
            np.log1p(-np.exp(lp1_flat)),
            np.log(np.maximum(-np.expm1(lp1_flat), 1e-300)),
        )

    log_q_c14 = logsumexp(lw + lp1_flat, axis=0)
    log_q_c13 = logsumexp(lw + lp0_flat, axis=0)
    q_c14 = np.exp(log_q_c14)

    log_q_obs = np.where(y_arr == 1, log_q_c14, log_q_c13)
    patient_nll = -log_q_obs

    if lp1.ndim == 3 and K >= 2 and log_weights is None:
        chain_nlls = np.empty(K, dtype=np.float64)
        for k in range(K):
            l_c14_k = logsumexp(lp1[k], axis=0) - math.log(float(M))
            lp0_k = lp0_flat.reshape(K, M, n_pat)[k]
            l_c13_k = logsumexp(lp0_k, axis=0) - math.log(float(M))
            l_obs_k = np.where(y_arr == 1, l_c14_k, l_c13_k)
            chain_nlls[k] = float(-np.mean(l_obs_k))
        mc_se = float(np.std(chain_nlls, ddof=1) / math.sqrt(float(K)))
    else:
        mc_se = 0.0

    c13_mask = y_arr == 0
    c14_mask = y_arr == 1
    return {
        "prob_c14": q_c14,
        "log_prob_c14": log_q_c14,
        "log_prob_obs": log_q_obs,
        "patient_nll": patient_nll,
        "nll_pooled": float(np.mean(patient_nll)),
        "nll_c13": float(np.mean(patient_nll[c13_mask])) if np.any(c13_mask) else float("nan"),
        "nll_c14": float(np.mean(patient_nll[c14_mask])) if np.any(c14_mask) else float("nan"),
        "n_scored": int(n_pat),
        "n_c13": int(np.sum(c13_mask)),
        "n_c14": int(np.sum(c14_mask)),
        "mc_se": mc_se,
    }


def score_predictions_from_probabilities(
    prob_c14_draws: np.ndarray,
    y_true: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    probs = np.asarray(prob_c14_draws, dtype=np.float64)
    log_p_c14 = np.log(probs)
    log_w = np.log(np.asarray(weights, dtype=np.float64)) if weights is not None else None
    return score_predictions_from_log_c14_draws(log_p_c14, y_true, log_weights=log_w)


def paired_stage1_contrasts(
    patient_nll_a: np.ndarray,
    patient_nll_b: np.ndarray,
    y_true: np.ndarray,
    fold_ids: np.ndarray,
) -> Dict[str, Any]:
    diff = np.asarray(patient_nll_a, dtype=np.float64) - np.asarray(patient_nll_b, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    f_arr = np.asarray(fold_ids, dtype=np.int64)

    n_tot = diff.shape[0]
    c13_mask = y_arr == 0
    c14_mask = y_arr == 1

    per_fold = {}
    for f in sorted(np.unique(f_arr).tolist()):
        f_mask = f_arr == f
        per_fold[int(f)] = {
            "mean_diff": float(np.mean(diff[f_mask])),
            "se_diff": float(np.std(diff[f_mask], ddof=1) / math.sqrt(float(np.sum(f_mask)))),
            "c13_diff": float(np.mean(diff[f_mask & c13_mask])),
            "c14_diff": float(np.mean(diff[f_mask & c14_mask])),
            "n_patients": int(np.sum(f_mask)),
        }

    return {
        "mean_diff_pooled": float(np.mean(diff)),
        "se_diff_pooled": float(np.std(diff, ddof=1) / math.sqrt(float(n_tot))),
        "mean_diff_c13": float(np.mean(diff[c13_mask])),
        "mean_diff_c14": float(np.mean(diff[c14_mask])),
        "n_patients": int(n_tot),
        "per_fold": per_fold,
    }


def paired_stage2_stratified_bootstrap(
    seed_patient_nlls_a: np.ndarray,
    seed_patient_nlls_b: np.ndarray,
    y_true: np.ndarray,
    patient_ids: Sequence[str],
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    nll_a = np.asarray(seed_patient_nlls_a, dtype=np.float64)
    nll_b = np.asarray(seed_patient_nlls_b, dtype=np.float64)
    if nll_a.ndim == 1:
        nll_a = nll_a[None, :]
        nll_b = nll_b[None, :]

    mean_a = np.mean(nll_a, axis=0)
    mean_b = np.mean(nll_b, axis=0)
    diff = mean_a - mean_b

    y_arr = np.asarray(y_true, dtype=np.int64)
    idx_c13 = np.where(y_arr == 0)[0]
    idx_c14 = np.where(y_arr == 1)[0]
    n_c13 = idx_c13.shape[0]
    n_c14 = idx_c14.shape[0]
    n_tot = n_c13 + n_c14

    rng = np.random.default_rng(boot_seed)
    boot_c13 = diff[idx_c13[rng.integers(0, n_c13, size=(n_boot, n_c13))]]
    boot_c14 = diff[idx_c14[rng.integers(0, n_c14, size=(n_boot, n_c14))]]

    boot_pooled_means = (np.sum(boot_c13, axis=1) + np.sum(boot_c14, axis=1)) / float(n_tot)
    boot_c13_means = np.mean(boot_c13, axis=1)
    boot_c14_means = np.mean(boot_c14, axis=1)

    c14_individual = []
    for idx in idx_c14:
        c14_individual.append(
            {
                "patient_id": str(patient_ids[idx]),
                "nll_a": float(mean_a[idx]),
                "nll_b": float(mean_b[idx]),
                "diff_a_minus_b": float(diff[idx]),
            }
        )

    return {
        "mean_diff_pooled": float(np.mean(diff)),
        "ci95_pooled": [
            float(np.percentile(boot_pooled_means, 2.5)),
            float(np.percentile(boot_pooled_means, 97.5)),
        ],
        "mean_diff_c13": float(np.mean(diff[idx_c13])),
        "ci95_c13": [
            float(np.percentile(boot_c13_means, 2.5)),
            float(np.percentile(boot_c13_means, 97.5)),
        ],
        "mean_diff_c14": float(np.mean(diff[idx_c14])),
        "ci95_c14": [
            float(np.percentile(boot_c14_means, 2.5)),
            float(np.percentile(boot_c14_means, 97.5)),
        ],
        "n_patients": int(n_tot),
        "n_c13": int(n_c13),
        "n_c14": int(n_c14),
        "c14_individual_contributions": c14_individual,
    }


# ---------------------------------------------------------------------------
# 7. Method Runners for MILE Experiment (Cached JIT Loops)
# ---------------------------------------------------------------------------

def make_mile_seed_keys(
    split_seed: int, fold: int, fit_seed: int
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    combined = int(split_seed) * 1_000_000 + int(fold + 1) * 10_000 + int(fit_seed)
    root = jax.random.PRNGKey(combined)
    k_bank, k_fit, k_pred = jax.random.split(root, 3)
    return k_bank, k_fit, k_pred


def _get_efp_scan_jit(
    p: int,
    N: int,
    T: int,
    warmup_steps: int,
    kernel_type: str,
    ghmc_L_f: int,
    ghmc_rho: float,
    gain_a: float,
    gain_b: float,
    target_acc: float,
):
    cache_key = (
        "efp",
        int(p),
        int(N),
        int(T),
        int(warmup_steps),
        str(kernel_type),
        int(ghmc_L_f),
        float(ghmc_rho),
        float(gain_a),
        float(gain_b),
        float(target_acc),
    )
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    def _scan_efp(
        w_init,
        th_init,
        mom_init,
        lz_init,
        lphi_init,
        da_init,
        X,
        signs,
        P_diag,
        P_sqrt,
        P_inv,
        P_inv_sqrt,
        log_tau0,
        c,
        loop_key,
    ):
        step_keys = jax.random.split(loop_key, T)

        def step_fn(carry, inp):
            t_idx, sk = inp
            w_c, th_c, mom_c, lz_c, lphi_c, da_c, cum_evals = carry
            adapt_active = t_idx < warmup_steps
            max_step = 0.9999 if kernel_type == "pcn" else 0.10
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, max_step)

            if kernel_type == "ghmc":
                th_n, mom_n, _, _, lphi_n, acc, s_evals = _ghmc_step_raw(
                    sk,
                    th_c,
                    mom_c,
                    lz_c,
                    steps,
                    X,
                    signs,
                    P_diag,
                    P_inv_sqrt,
                    log_tau0,
                    c,
                    p,
                    L_f=ghmc_L_f,
                    rho=ghmc_rho,
                    cached_curr=None,
                )
                w_n = w_c
            elif kernel_type == "mala":
                th_n, _, _, lphi_n, acc, s_evals = _mala_step_raw(
                    sk,
                    th_c,
                    lz_c,
                    steps,
                    X,
                    signs,
                    P_diag,
                    P_sqrt,
                    P_inv,
                    log_tau0,
                    c,
                    p,
                    cached_curr=None,
                )
                w_n = w_c
                mom_n = mom_c
            else:
                w_n, th_n, lphi_n, acc, s_evals = _pcn_step_raw(
                    sk, w_c, th_c, lphi_c, lz_c, steps, X, signs, log_tau0, c, p
                )
                mom_n = mom_c

            da_n = update_dual_averaging(
                da_c, acc, target_acc, active=adapt_active, gamma=0.15, t0=20.0
            )
            lmu_hat = bank_log_mu_hat(lphi_n)
            alpha_t = gain_a / (t_idx.astype(jnp.float64) + gain_b)
            lz_n = recursion_update_log_z(lz_c, lmu_hat, alpha_t)
            evals_n = cum_evals + s_evals

            new_carry = (w_n, th_n, mom_n, lz_n, lphi_n, da_n, evals_n)
            hist_out = (lz_n, lmu_hat, evals_n, jnp.mean(acc))
            return new_carry, hist_out

        init_carry = (w_init, th_init, mom_init, lz_init, lphi_init, da_init, jnp.int64(N))
        final_carry, hist = jax.lax.scan(
            step_fn, init_carry, (jnp.arange(T, dtype=jnp.int64), step_keys)
        )
        return final_carry, current_step_size(final_carry[5], False), hist

    compiled = jax.jit(_scan_efp)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def run_mile_efp_kernel(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray | jnp.ndarray,
    y_test: np.ndarray,
    kernel_type: str,
    fold: int,
    fit_seed: int,
    N: int = 32,
    T: int = 400,
    warmup_steps: int = 100,
    init_step: float = 0.03,
    ghmc_L_f: int = 2,
    ghmc_rho: float = 0.9,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    checkpoint_steps: Sequence[int] = (100, 200, 300, 400),
    pred_K_chains: int = 8,
    pred_B_warmup: int = 120,
    pred_M_samples: int = 150,
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Run persistent-particle EFP (Algorithm 1) with MALA, GHMC, or pCN kernel."""
    t0 = time.perf_counter()
    k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, fit_seed)
    k_mom, k_loop = jax.random.split(k_fit)

    w_raw = jax.random.normal(k_bank, shape=(N, model.d), dtype=jnp.float64)
    theta_0 = (
        model.white_to_active_theta(w_raw)
        if kernel_type != "pcn"
        else model.white_to_theta(w_raw)
    )
    w_0 = model.theta_to_white(theta_0) if kernel_type != "pcn" else w_raw
    mom_0 = (
        jax.random.normal(k_mom, shape=(N, model.d), dtype=jnp.float64)
        * model.P_inv_sqrt[None, :]
    )
    log_z_0 = jnp.full((model.n,), math.log(0.5), dtype=jnp.float64)
    da_0 = _init_mile_da(jnp.full((N,), init_step, dtype=jnp.float64))

    if kernel_type == "ghmc":
        target_acc = 0.65
    elif kernel_type == "mala":
        target_acc = 0.574
    elif kernel_type == "pcn":
        target_acc = 0.234
    else:
        raise ValueError(f"Unsupported EFP kernel: {kernel_type}")

    lphi_0 = model.bank_log_phi(theta_0)
    scan_fn = _get_efp_scan_jit(
        model.p,
        N,
        T,
        warmup_steps,
        kernel_type,
        ghmc_L_f,
        ghmc_rho,
        gain_a,
        gain_b,
        target_acc,
    )
    final_carry, adapted_steps, (lz_hist, lmu_hist, evals_hist, acc_hist) = scan_fn(
        w_0,
        theta_0,
        mom_0,
        log_z_0,
        lphi_0,
        da_0,
        model.X,
        model.signs,
        model.P_diag,
        model.P_sqrt,
        model.P_inv,
        model.P_inv_sqrt,
        model.log_tau0,
        model.c,
        k_loop,
    )
    jax.block_until_ready(lz_hist)
    fit_only_elapsed_s = time.perf_counter() - t0

    lz_hist_np = np.asarray(lz_hist, dtype=np.float64)
    evals_hist_np = np.asarray(evals_hist, dtype=np.int64)
    acc_hist_np = np.asarray(acc_hist, dtype=np.float64)

    log_z_T = lz_hist_np[-1]
    z_T = np.exp(log_z_T)

    pred_seed = int(jax.random.randint(k_pred, (), 1, 1_000_000_000))
    pred_out = sample_frozen_tilt(
        model=model,
        log_z=log_z_T,
        seed=pred_seed,
        K_chains=pred_K_chains,
        B_warmup=pred_B_warmup,
        M_samples=pred_M_samples,
        kernel_type="ghmc",
        init_step=init_step if kernel_type != "pcn" else 0.03,
        ghmc_L_f=ghmc_L_f,
        ghmc_rho=ghmc_rho,
        X_test=X_test,
    )
    total_elapsed_s = time.perf_counter() - t0
    pred_scores = score_predictions_from_log_c14_draws(
        pred_out["test_log_c14_draws"], y_test
    )

    checkpoints = []
    for ck in checkpoint_steps:
        idx = min(max(int(ck) - 1, 0), T - 1)
        frac = float(idx + 1) / float(T)
        checkpoints.append(
            {
                "step": int(idx + 1),
                "fit_elapsed_s": float(fit_only_elapsed_s * frac),
                "total_elapsed_s": float(
                    fit_only_elapsed_s * frac
                    + (pred_out["elapsed_s"] if idx == T - 1 else 0.0)
                ),
                "evals": int(evals_hist_np[idx]),
                "z": np.exp(lz_hist_np[idx]),
                "log_z": lz_hist_np[idx],
            }
        )

    method_name = {
        "mala": "EFP-MALA",
        "ghmc": "EFP-GHMC",
        "pcn": "EFP-pCN",
    }[kernel_type]

    return {
        "method": method_name,
        "kernel_type": kernel_type,
        "status": "completed",
        "z_final": z_T,
        "log_z_final": log_z_T,
        "certificate_target": "continuous_prior_tilt",
        "fit_elapsed_s": fit_only_elapsed_s,
        "pred_sampling_elapsed_s": pred_out["elapsed_s"],
        "total_elapsed_s": total_elapsed_s,
        "fit_evals": int(evals_hist_np[-1]),
        "pred_evals": int(pred_out["eval_count"]),
        "total_evals": int(evals_hist_np[-1]) + int(pred_out["eval_count"]),
        "mean_accept": float(np.mean(acc_hist_np[warmup_steps:])),
        "adapted_step_mean": float(np.mean(np.asarray(adapted_steps))),
        "terminal_pred_phi_draws": np.exp(pred_out["log_phi_draws"]),
        "predictions": pred_scores,
        "checkpoints": checkpoints,
        "settings": {
            "N": N,
            "T": T,
            "warmup_steps": warmup_steps,
            "gain_schedule": f"{gain_a}/(t+{gain_b})",
            "z0": 0.5,
            "init_step": init_step,
            "ghmc_L_f": ghmc_L_f if kernel_type == "ghmc" else None,
            "ghmc_rho": ghmc_rho if kernel_type == "ghmc" else None,
            "pred_K_chains": pred_K_chains,
            "pred_B_warmup": pred_B_warmup,
            "pred_M_samples": pred_M_samples,
        },
    }


def _get_wgf_scan_jit(p: int, N: int, T: int, h: float):
    cache_key = ("wgf", int(p), int(N), int(T), float(h))
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    def _scan_wgf(th_init, X, signs, X_te, P_diag, P_sqrt, P_inv_sqrt, log_tau0, c, loop_key):
        step_keys = jax.random.split(loop_key, T)

        def step_fn(carry, inp):
            _, sk = inp
            th_c, cum_evals, div_flag = carry

            _, grad_U, _, _ = _bank_energy_and_grad_U_N_raw(
                th_c, X, signs, log_tau0, c, p
            )
            grad_log_q = -grad_U

            xi = jax.random.normal(sk, shape=th_c.shape, dtype=jnp.float64)
            drift = h * (P_diag[None, :] * grad_log_q)
            diff = math.sqrt(2.0 * h) * (P_sqrt[None, :] * xi)
            th_cand = th_c + drift + diff

            scaled_inf = jnp.max(jnp.abs(th_cand * P_inv_sqrt[None, :]))
            step_div = (~jnp.all(jnp.isfinite(th_cand))) | (scaled_inf > 1e3)
            div_next = div_flag | step_div
            th_next = jnp.where(div_next, th_c, th_cand)

            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_next, p)
            v_tr = a_n[:, None] + jnp.matmul(beta_n, X.T)
            lphi_next = -jax.nn.softplus(-signs[None, :] * v_tr)
            lmu_next = bank_log_mu_hat(lphi_next)

            v_te = a_n[:, None] + jnp.matmul(beta_n, X_te.T)
            l_c14_te_bank = jax.nn.logsumexp(-jax.nn.softplus(-v_te), axis=0) - math.log(float(N))

            evals_next = cum_evals + jnp.int64(N)
            return (th_next, evals_next, div_next), (lmu_next, l_c14_te_bank, evals_next, div_next)

        init_carry = (th_init, jnp.int64(0), jnp.bool_(False))
        final_carry, hist = jax.lax.scan(
            step_fn, init_carry, (jnp.arange(T, dtype=jnp.int64), step_keys)
        )
        return final_carry, hist

    compiled = jax.jit(_scan_wgf)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def run_mile_wgf(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray | jnp.ndarray,
    y_test: np.ndarray,
    fold: int,
    fit_seed: int,
    N: int = 32,
    T: int = 400,
    h: float = 5e-4,
    checkpoint_steps: Sequence[int] = (100, 200, 300, 400),
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Run the repository's interacting-particle WGF implementation (MATH_BLUEPRINT.md §4)."""
    t0 = time.perf_counter()
    k_bank, k_fit, _ = make_mile_seed_keys(split_seed, fold, fit_seed)
    X_te = jnp.asarray(X_test, dtype=jnp.float64)

    w_0 = jax.random.normal(k_bank, shape=(N, model.d), dtype=jnp.float64)
    theta_0 = model.white_to_active_theta(w_0)

    scan_fn = _get_wgf_scan_jit(model.p, N, T, h)
    (_, evals_final, div_final), (lmu_hist, te_l_c14_hist, evals_hist, _) = scan_fn(
        theta_0,
        model.X,
        model.signs,
        X_te,
        model.P_diag,
        model.P_sqrt,
        model.P_inv_sqrt,
        model.log_tau0,
        model.c,
        k_fit,
    )
    jax.block_until_ready(lmu_hist)
    elapsed_s = time.perf_counter() - t0

    lmu_hist_np = np.asarray(lmu_hist, dtype=np.float64)
    te_hist_np = np.asarray(te_l_c14_hist, dtype=np.float64)
    evals_hist_np = np.asarray(evals_hist, dtype=np.int64)
    diverged = bool(div_final)

    burn = T // 2
    log_z_wgf = logsumexp(lmu_hist_np[burn:], axis=0) - math.log(float(T - burn))
    z_wgf = np.exp(log_z_wgf)

    pred_scores = score_predictions_from_log_c14_draws(te_hist_np[burn:], y_test)

    checkpoints = []
    for ck in checkpoint_steps:
        idx = min(max(int(ck) - 1, 0), T - 1)
        b_ck = idx // 2
        lz_ck = logsumexp(lmu_hist_np[b_ck : idx + 1], axis=0) - math.log(float(idx + 1 - b_ck))
        frac = float(idx + 1) / float(T)
        checkpoints.append(
            {
                "step": int(idx + 1),
                "fit_elapsed_s": float(elapsed_s * frac),
                "total_elapsed_s": float(elapsed_s * frac),
                "evals": int(evals_hist_np[idx]),
                "z": np.exp(lz_ck),
                "log_z": lz_ck,
            }
        )

    return {
        "method": "WGF",
        "status": "diverged" if diverged else "completed",
        "z_final": z_wgf,
        "log_z_final": log_z_wgf,
        "certificate_target": "induced_tilt_from_particle_cloud",
        "fit_elapsed_s": elapsed_s,
        "pred_sampling_elapsed_s": 0.0,
        "total_elapsed_s": elapsed_s,
        "fit_evals": int(evals_final),
        "pred_evals": 0,
        "total_evals": int(evals_final),
        "predictions": pred_scores,
        "checkpoints": checkpoints,
        "settings": {
            "N": N,
            "T": T,
            "h": h,
            "horizon": float(T * h),
            "burn_in_steps": burn,
            "gain_schedule": "alpha_t = 1 (empirical particle measure)",
        },
    }


def _get_mclatchie_scan_jit(p: int, m: int, S_sweeps: int, L_f: int):
    cache_key = ("mclatchie", int(p), int(m), int(S_sweeps), int(L_f))
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    warmup = S_sweeps // 2

    def _scan_mc2026(
        th_init,
        U_init,
        gU_init,
        lphi_init,
        lmu_init,
        da_init,
        X,
        signs,
        X_te,
        P_diag,
        P_inv_sqrt,
        log_tau0,
        c,
        loop_key,
    ):
        step_keys = jax.random.split(loop_key, S_sweeps)

        def step_fn(carry, inp):
            t_idx, sk = inp
            th_c, U_c, gU_c, lphi_c, lmu_c, da_c, cum_evals = carry
            adapt_active = t_idx < warmup
            eps = current_step_size(da_c, adapt_active)

            k_mom, k_acc = jax.random.split(sk)
            xi = jax.random.normal(k_mom, shape=th_c.shape, dtype=jnp.float64)
            p_init = xi * P_inv_sqrt[None, :]

            def lf_body(lf_carry, _):
                th_l, mom_l, gU_l, _, _, _ = lf_carry
                mom_half = mom_l - 0.5 * eps * gU_l
                th_next = th_l + eps * (mom_half * P_diag[None, :])
                U_next, gU_next, lp_next, lmu_next = _bank_energy_and_grad_U_N_raw(
                    th_next, X, signs, log_tau0, c, p
                )
                mom_next = mom_half - 0.5 * eps * gU_next
                return (th_next, mom_next, gU_next, U_next, lp_next, lmu_next), None

            (th_prop, p_prop, gU_prop, U_prop, lp_prop, lmu_prop), _ = jax.lax.scan(
                lf_body, (th_c, p_init, gU_c, U_c, lphi_c, lmu_c), None, length=L_f
            )

            kin_curr = 0.5 * jnp.sum((p_init * p_init) * P_diag[None, :])
            kin_prop = 0.5 * jnp.sum((p_prop * p_prop) * P_diag[None, :])
            log_alpha = (U_c + kin_curr) - (U_prop + kin_prop)
            acc = jnp.where(
                jnp.isnan(log_alpha),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
            )
            u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
            accepted = u < acc

            th_n = jnp.where(accepted, th_prop, th_c)
            U_n = jnp.where(accepted, U_prop, U_c)
            gU_n = jnp.where(accepted, gU_prop, gU_c)
            lphi_n = jnp.where(accepted, lp_prop, lphi_c)
            lmu_n = jnp.where(accepted, lmu_prop, lmu_c)

            da_n = update_dual_averaging(
                da_c, acc, 0.8, active=adapt_active, gamma=0.15, t0=20.0
            )

            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_n, p)
            v_te = a_n[:, None] + jnp.matmul(beta_n, X_te.T)
            l_c14_te_bank = jax.nn.logsumexp(-jax.nn.softplus(-v_te), axis=0) - math.log(float(m))

            evals_n = cum_evals + jnp.int64(m * L_f)
            return (th_n, U_n, gU_n, lphi_n, lmu_n, da_n, evals_n), (
                lmu_n,
                l_c14_te_bank,
                evals_n,
                acc,
            )

        init_carry = (th_init, U_init, gU_init, lphi_init, lmu_init, da_init, jnp.int64(m))
        final_carry, hist = jax.lax.scan(
            step_fn, init_carry, (jnp.arange(S_sweeps, dtype=jnp.int64), step_keys)
        )
        return final_carry, current_step_size(final_carry[5], False), hist

    compiled = jax.jit(_scan_mc2026)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def run_mile_mclatchie2026(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray | jnp.ndarray,
    y_test: np.ndarray,
    fold: int,
    fit_seed: int,
    m: int = 32,
    S_sweeps: int = 160,
    L_f: int = 3,
    init_step: float = 0.02,
    checkpoint_steps: Sequence[int] = (40, 80, 120, 160),
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Run the repository's McLatchie et al. (2026) joint finite-particle HMC method."""
    t0 = time.perf_counter()
    k_bank, k_fit, _ = make_mile_seed_keys(split_seed, fold, fit_seed)
    X_te = jnp.asarray(X_test, dtype=jnp.float64)

    w_0 = jax.random.normal(k_bank, shape=(m, model.d), dtype=jnp.float64)
    theta_0 = model.white_to_active_theta(w_0)
    U_0, gU_0, lphi_0, lmu_0 = energy_and_grad_U_N(theta_0, model)
    da_0 = _init_mile_da(init_step)
    warmup = S_sweeps // 2

    scan_fn = _get_mclatchie_scan_jit(model.p, m, S_sweeps, L_f)
    final_carry, adapted_eps, (lmu_hist, te_l_c14_hist, evals_hist, acc_hist) = scan_fn(
        theta_0,
        U_0,
        gU_0,
        lphi_0,
        lmu_0,
        da_0,
        model.X,
        model.signs,
        X_te,
        model.P_diag,
        model.P_inv_sqrt,
        model.log_tau0,
        model.c,
        k_fit,
    )
    jax.block_until_ready(lmu_hist)
    elapsed_s = time.perf_counter() - t0

    lmu_hist_np = np.asarray(lmu_hist, dtype=np.float64)
    te_hist_np = np.asarray(te_l_c14_hist, dtype=np.float64)
    evals_hist_np = np.asarray(evals_hist, dtype=np.int64)
    acc_hist_np = np.asarray(acc_hist, dtype=np.float64)

    log_z_mc = logsumexp(lmu_hist_np[warmup:], axis=0) - math.log(float(S_sweeps - warmup))
    z_mc = np.exp(log_z_mc)

    pred_scores = score_predictions_from_log_c14_draws(te_hist_np[warmup:], y_test)

    checkpoints = []
    for ck in checkpoint_steps:
        idx = min(max(int(ck) - 1, 0), S_sweeps - 1)
        b_ck = idx // 2
        lz_ck = logsumexp(lmu_hist_np[b_ck : idx + 1], axis=0) - math.log(float(idx + 1 - b_ck))
        frac = float(idx + 1) / float(S_sweeps)
        checkpoints.append(
            {
                "step": int(idx + 1),
                "fit_elapsed_s": float(elapsed_s * frac),
                "total_elapsed_s": float(elapsed_s * frac),
                "evals": int(evals_hist_np[idx]),
                "z": np.exp(lz_ck),
                "log_z": lz_ck,
            }
        )

    return {
        "method": "McLatchie2026",
        "status": "completed",
        "z_final": z_mc,
        "log_z_final": log_z_mc,
        "certificate_target": "induced_tilt_from_particle_cloud",
        "fit_elapsed_s": elapsed_s,
        "pred_sampling_elapsed_s": 0.0,
        "total_elapsed_s": elapsed_s,
        "fit_evals": int(evals_hist_np[-1]),
        "pred_evals": 0,
        "total_evals": int(evals_hist_np[-1]),
        "mean_accept": float(np.mean(acc_hist_np[warmup:])),
        "adapted_step_mean": float(adapted_eps),
        "predictions": pred_scores,
        "checkpoints": checkpoints,
        "settings": {
            "m": m,
            "exponent_m_lam_over_n": int(round(m * model.c)),
            "S_sweeps": S_sweeps,
            "warmup_sweeps": warmup,
            "L_f": L_f,
            "init_step": init_step,
        },
    }


def _get_prior_batch_jit(p: int, batch_size: int):
    cache_key = ("newton_prior_batch", int(p), int(batch_size))
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    d = 2 * p + 2

    def _eval_batch(b_key, X, signs, X_te, log_tau0):
        w = jax.random.normal(b_key, shape=(batch_size, d), dtype=jnp.float64)
        th = _white_to_theta_raw(w, p, log_tau0)
        a, beta, _, _ = _decode_intercept_and_beta_raw(th, p)
        v_tr = a[:, None] + jnp.matmul(beta, X.T)
        lphi_tr = -jax.nn.softplus(-signs[None, :] * v_tr)
        v_te = a[:, None] + jnp.matmul(beta, X_te.T)
        lp_c14_te = -jax.nn.softplus(-v_te)
        return jnp.exp(lphi_tr), lp_c14_te

    compiled = jax.jit(_eval_batch)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def run_mile_newton(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray | jnp.ndarray,
    y_test: np.ndarray,
    fold: int,
    fit_seed: int,
    M_support: int = 4096,
    batch_size: int = 512,
    tol: float = 1e-10,
    max_iter: int = 200,
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Run the Newton log-score dual solver (markdowns/newton_baseline_implementation.md)."""
    t0 = time.perf_counter()
    k_bank, _, _ = make_mile_seed_keys(split_seed, fold, fit_seed)
    X_te = jnp.asarray(X_test, dtype=jnp.float64)

    batch_fn = _get_prior_batch_jit(model.p, batch_size)
    n_batches = math.ceil(M_support / batch_size)
    b_keys = jax.random.split(jax.random.fold_in(k_bank, 777), n_batches)
    phi_list = []
    te_lp_list = []
    for b_idx in range(n_batches):
        phi_b, te_b = batch_fn(b_keys[b_idx], model.X, model.signs, X_te, model.log_tau0)
        phi_list.append(np.asarray(phi_b, dtype=np.float64))
        te_lp_list.append(np.asarray(te_b, dtype=np.float64))

    Phi_atoms = np.concatenate(phi_list, axis=0)[:M_support]
    te_lp_atoms = np.concatenate(te_lp_list, axis=0)[:M_support]

    newton_res = solve_newton_pro_log_score(
        n=model.n,
        lam=model.lam,
        Phi_atoms=Phi_atoms,
        tol=tol,
        max_iter=max_iter,
        start_time_s=t0,
    )
    elapsed_s = time.perf_counter() - t0

    q_weights = newton_res["q_weights"]
    log_q_weights = np.log(np.maximum(q_weights, 1e-300))
    pred_scores = score_predictions_from_log_c14_draws(
        te_lp_atoms, y_test, log_weights=log_q_weights
    )

    checkpoints = []
    for h_entry in newton_res["history"]:
        checkpoints.append(
            {
                "step": int(h_entry["iter"]),
                "fit_elapsed_s": float(h_entry["elapsed_s"]),
                "total_elapsed_s": float(h_entry["elapsed_s"]),
                "evals": int(M_support),
                "z": h_entry["z"],
                "log_z": np.log(h_entry["z"]),
                "discrete_gap_normalized": float(h_entry["gap_normalized"]),
                "discrete_rms_residual": float(h_entry["rms_residual"]),
            }
        )

    return {
        "method": "Newton",
        "status": newton_res["status"],
        "z_final": newton_res["z"],
        "log_z_final": newton_res["log_z"],
        "certificate_target": f"continuous_prior_tilt_and_discrete_Pi_M{M_support}",
        "discrete_support_type": f"fixed_prior_draws_M{M_support}",
        "discrete_gap_normalized": float(newton_res["gap_normalized"]),
        "discrete_gap_unnormalized": float(newton_res["gap_unnormalized"]),
        "discrete_rms_residual": float(newton_res["rms_residual"]),
        "newton_iterations": int(newton_res["iterations"]),
        "fit_elapsed_s": elapsed_s,
        "pred_sampling_elapsed_s": 0.0,
        "total_elapsed_s": elapsed_s,
        "fit_evals": int(M_support),
        "pred_evals": 0,
        "total_evals": int(M_support),
        "predictions": pred_scores,
        "checkpoints": checkpoints,
        "settings": {
            "M_support": M_support,
            "tol": tol,
            "max_iter": max_iter,
            "integration_representation": f"fixed_finite_prior_approximation_M={M_support}",
        },
    }


def _get_ordinary_bayes_scan_jit(
    p: int, K_chains: int, B_warmup: int, M_samples: int, L_f: int, ghmc_rho: float
):
    cache_key = (
        "ordinary_bayes",
        int(p),
        int(K_chains),
        int(B_warmup),
        int(M_samples),
        int(L_f),
        float(ghmc_rho),
    )
    if cache_key in _MILE_JIT_CACHE:
        return _MILE_JIT_CACHE[cache_key]

    total_steps = B_warmup + M_samples

    def _scan_ob(
        th_init,
        mom_init,
        lp_init,
        glp_init,
        da_init,
        X,
        signs,
        X_te,
        P_diag,
        P_inv_sqrt,
        log_tau0,
        loop_key,
    ):
        step_keys = jax.random.split(loop_key, total_steps)

        def step_fn(carry, sk, adapt_active: bool):
            th_c, mom_c, lp_c, glp_c, da_c, cum_evals = carry
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, 0.10)
            eps = steps[:, None]

            k_noise, k_u = jax.random.split(sk)
            xi = jax.random.normal(k_noise, shape=th_c.shape, dtype=jnp.float64)
            mom_plus = ghmc_rho * mom_c + math.sqrt(max(1.0 - ghmc_rho * ghmc_rho, 0.0)) * (
                P_inv_sqrt[None, :] * xi
            )

            def lf_body(lf_carry, _):
                th_l, mom_l, glp_l, _ = lf_carry
                mom_half = mom_l + 0.5 * eps * glp_l
                th_next = th_l + eps * (P_diag[None, :] * mom_half)
                lp_next, glp_next, _ = _bank_ordinary_bayes_log_post_and_grad_raw(
                    th_next, X, signs, log_tau0, p
                )
                mom_next = mom_half + 0.5 * eps * glp_next
                return (th_next, mom_next, glp_next, lp_next), None

            (th_prop, mom_prop, glp_prop, lp_prop), _ = jax.lax.scan(
                lf_body, (th_c, mom_plus, glp_c, lp_c), None, length=L_f
            )

            kin_curr = 0.5 * jnp.sum((mom_plus * mom_plus) * P_diag[None, :], axis=1)
            kin_prop = 0.5 * jnp.sum((mom_prop * mom_prop) * P_diag[None, :], axis=1)
            log_alpha = (lp_prop - kin_prop) - (lp_c - kin_curr)
            acc = jnp.where(
                jnp.isnan(log_alpha),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
            )
            u = jax.random.uniform(k_u, shape=(K_chains,), dtype=jnp.float64)
            accepted = u < acc

            th_n = jnp.where(accepted[:, None], th_prop, th_c)
            mom_n = jnp.where(accepted[:, None], mom_prop, -mom_plus)
            lp_n = jnp.where(accepted, lp_prop, lp_c)
            glp_n = jnp.where(accepted[:, None], glp_prop, glp_c)
            da_n = update_dual_averaging(
                da_c, acc, 0.65, active=adapt_active, gamma=0.15, t0=20.0
            )

            evals_n = cum_evals + jnp.int64(K_chains * L_f)
            return (th_n, mom_n, lp_n, glp_n, da_n, evals_n), acc

        init_carry = (th_init, mom_init, lp_init, glp_init, da_init, jnp.int64(K_chains))

        def warmup_body(t_idx, carry):
            new_carry, _ = step_fn(carry, step_keys[t_idx], True)
            return new_carry

        post_warmup_carry = jax.lax.fori_loop(0, B_warmup, warmup_body, init_carry)

        def sample_body(carry, sk):
            new_carry, acc = step_fn(carry, sk, False)
            th_n = new_carry[0]
            lp_n = new_carry[2]
            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_n, p)
            v_te = a_n[:, None] + jnp.matmul(beta_n, X_te.T)
            log_p_c14_te = -jax.nn.softplus(-v_te)
            return new_carry, (log_p_c14_te, a_n, th_n[:, -1], lp_n, acc)

        final_carry, hist = jax.lax.scan(
            sample_body, post_warmup_carry, step_keys[B_warmup:]
        )
        return final_carry[-1], current_step_size(final_carry[4], False), hist

    compiled = jax.jit(_scan_ob)
    _MILE_JIT_CACHE[cache_key] = compiled
    return compiled


def run_mile_ordinary_bayes(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray | jnp.ndarray,
    y_test: np.ndarray,
    fold: int,
    fit_seed: int,
    K_chains: int = 8,
    B_warmup: int = 150,
    M_samples: int = 200,
    L_f: int = 3,
    ghmc_rho: float = 0.9,
    init_step: float = 0.025,
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Fit the ordinary Bayes posterior proportional to prod_{i=1}^n Phi_i(theta) Pi(d theta)."""
    t0 = time.perf_counter()
    k_bank, k_fit, _ = make_mile_seed_keys(split_seed, fold, fit_seed)
    k_mom, k_loop = jax.random.split(k_fit)
    X_te = jnp.asarray(X_test, dtype=jnp.float64)

    w_0 = jax.random.normal(k_bank, shape=(K_chains, model.d), dtype=jnp.float64)
    th_0 = model.white_to_active_theta(w_0)
    mom_0 = (
        jax.random.normal(k_mom, shape=(K_chains, model.d), dtype=jnp.float64)
        * model.P_inv_sqrt[None, :]
    )
    lp0, glp0, _ = model.bank_ordinary_bayes_log_post_and_grad(th_0)
    da_0 = _init_mile_da(jnp.full((K_chains,), init_step, dtype=jnp.float64))

    scan_fn = _get_ordinary_bayes_scan_jit(
        model.p, K_chains, B_warmup, M_samples, L_f, ghmc_rho
    )
    total_evals, adapted_steps, (te_lp_h, a_h, ltau_h, lp_h, acc_h) = scan_fn(
        th_0,
        mom_0,
        lp0,
        glp0,
        da_0,
        model.X,
        model.signs,
        X_te,
        model.P_diag,
        model.P_inv_sqrt,
        model.log_tau0,
        k_loop,
    )
    jax.block_until_ready(te_lp_h)
    elapsed_s = time.perf_counter() - t0

    te_post = np.asarray(jnp.swapaxes(te_lp_h, 0, 1), dtype=np.float64)
    a_post = np.asarray(jnp.swapaxes(a_h, 0, 1), dtype=np.float64)
    ltau_post = np.asarray(jnp.swapaxes(ltau_h, 0, 1), dtype=np.float64)
    lp_post = np.asarray(jnp.swapaxes(lp_h, 0, 1), dtype=np.float64)
    acc_post = float(np.mean(np.asarray(acc_h, dtype=np.float64)))

    rhat_a, ess_a = compute_split_rhat_and_ess(a_post)
    rhat_tau, ess_tau = compute_split_rhat_and_ess(ltau_post)
    rhat_lp, ess_lp = compute_split_rhat_and_ess(lp_post)

    pred_scores = score_predictions_from_log_c14_draws(te_post, y_test)

    return {
        "method": "OrdinaryBayes",
        "status": "completed",
        "z_final": None,
        "log_z_final": None,
        "certificate_target": "inapplicable",
        "fit_elapsed_s": elapsed_s,
        "pred_sampling_elapsed_s": 0.0,
        "total_elapsed_s": elapsed_s,
        "fit_evals": int(total_evals),
        "pred_evals": 0,
        "total_evals": int(total_evals),
        "mean_accept": acc_post,
        "adapted_step_mean": float(np.mean(np.asarray(adapted_steps))),
        "diagnostics": {
            "rhat_intercept": rhat_a,
            "ess_intercept": ess_a,
            "rhat_log_tau": rhat_tau,
            "ess_log_tau": ess_tau,
            "rhat_log_post": rhat_lp,
            "ess_log_post": ess_lp,
        },
        "predictions": pred_scores,
        "checkpoints": [],
        "settings": {
            "K_chains": K_chains,
            "B_warmup": B_warmup,
            "M_samples": M_samples,
            "L_f": L_f,
            "ghmc_rho": ghmc_rho,
            "init_step": init_step,
        },
    }


def run_mile_prevalence(
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Training-prevalence reference baseline."""
    t0 = time.perf_counter()
    p_c14 = float(np.mean(np.asarray(y_train, dtype=np.float64)))
    n_test = int(len(y_test))
    log_p_c14_draws = np.full((1, n_test), math.log(p_c14), dtype=np.float64)
    pred_scores = score_predictions_from_log_c14_draws(log_p_c14_draws, y_test)
    elapsed_s = time.perf_counter() - t0
    return {
        "method": "Prevalence",
        "status": "completed",
        "z_final": None,
        "log_z_final": None,
        "certificate_target": "inapplicable",
        "fit_elapsed_s": elapsed_s,
        "pred_sampling_elapsed_s": 0.0,
        "total_elapsed_s": elapsed_s,
        "fit_evals": 0,
        "pred_evals": 0,
        "total_evals": 0,
        "predictions": pred_scores,
        "checkpoints": [],
        "settings": {"train_c14_prevalence": p_c14},
    }


# ---------------------------------------------------------------------------
# 8. Required Pre-Run Verification Fixtures (MILE_leukemia_experiment.md §138)
# ---------------------------------------------------------------------------

def run_mile_verifications() -> Dict[str, Any]:
    """Execute all four pre-run verifications mandated by MILE_leukemia_experiment.md."""
    from pro_efp.mile_data import (
        fit_and_apply_fold_preprocessor,
        load_raw_mile_cohort,
        make_stratified_folds,
        prepare_stage1_fold,
    )

    s1_raw = load_raw_mile_cohort(stage=1)
    fold_ids = make_stratified_folds(s1_raw["labels"], s1_raw["gsms"])
    train_idx = np.where(fold_ids != 0)[0]
    test_idx = np.where(fold_ids == 0)[0]

    prep_orig = fit_and_apply_fold_preprocessor(
        X_train_raw=s1_raw["X"][train_idx],
        X_eval_raw=s1_raw["X"][test_idx],
        probe_ids=s1_raw["probe_ids"],
        is_control=s1_raw["is_control"],
        top_k_variance=2000,
    )
    X_corrupted = s1_raw["X"].copy()
    X_corrupted[test_idx] = X_corrupted[test_idx] * -99.0 + 12345.0
    prep_perturbed = fit_and_apply_fold_preprocessor(
        X_train_raw=X_corrupted[train_idx],
        X_eval_raw=X_corrupted[test_idx],
        probe_ids=s1_raw["probe_ids"],
        is_control=s1_raw["is_control"],
        top_k_variance=2000,
    )
    f0_full = prepare_stage1_fold(fold=0, mode="full")
    fold_isolation_ok = bool(
        np.array_equal(prep_orig["feature_ids"], prep_perturbed["feature_ids"])
        and np.array_equal(prep_orig["train_medians"], prep_perturbed["train_medians"])
        and np.array_equal(prep_orig["train_mean"], prep_perturbed["train_mean"])
        and np.array_equal(prep_orig["train_std"], prep_perturbed["train_std"])
        and np.array_equal(prep_orig["X_train"], prep_perturbed["X_train"])
        and len(np.unique(fold_ids)) == 5
        and int(np.sum(fold_ids >= 0)) == 399
    )

    nll_fix = score_predictions_from_probabilities(
        prob_c14_draws=np.array([[0.8], [0.2]], dtype=np.float64),
        y_true=np.array([1], dtype=np.int64),
        weights=np.array([0.75, 0.25], dtype=np.float64),
    )
    expected_nll = -math.log(0.65)
    nll_err = abs(nll_fix["nll_pooled"] - expected_nll)
    nll_fixture_ok = bool(nll_err < 1e-15)

    rng = np.random.default_rng(42)
    X_small = rng.normal(size=(24, 16))
    y_small = rng.integers(0, 2, size=(24,))
    model_sqrtn = RegularizedHorseshoeLogisticModel(X_small, y_small, p0=4.0)
    sqrtn_scaling_ok = abs(model_sqrtn.lam - model_sqrtn.lam_coef * math.sqrt(24.0)) < 1e-14
    model_small = RegularizedHorseshoeLogisticModel(
        X_small, y_small, p0=4.0, lam=float(len(y_small))
    )
    theta_1 = model_small.sample_prior(jax.random.PRNGKey(99), 1)

    U_1, grad_U_1, lphi_1, lmu_1 = energy_and_grad_U_N(theta_1, model_small)
    lp_ob, glp_ob, _ = model_small.bank_ordinary_bayes_log_post_and_grad(theta_1)

    energy_diff = float(jnp.max(jnp.abs(U_1 - (-lp_ob[0]))))
    grad_diff = float(jnp.max(jnp.abs(grad_U_1[0] - (-glp_ob[0]))))

    _, _, _, _, _, acc_mc, _ = hmc_theta_N_step(
        jax.random.PRNGKey(123),
        theta_1,
        U_1,
        grad_U_1,
        lphi_1,
        lmu_1,
        jnp.float64(0.02),
        model_small,
        L_f=4,
    )
    mclatchie_m1_ok = bool(
        sqrtn_scaling_ok and energy_diff < 1e-13 and grad_diff < 1e-13 and float(acc_mc) > 0.0
    )

    cert_z05 = evaluate_pro_certificate(
        z=np.array([0.5]),
        exact_mu=np.array([0.4]),
        z_ref=np.array([0.4]),
    )
    cert_z04 = evaluate_pro_certificate(
        z=np.array([0.4]),
        exact_mu=np.array([0.4]),
        z_ref=np.array([0.4]),
    )
    newton_1atom = solve_newton_pro_log_score(
        n=1,
        lam=1.0,
        Phi_atoms=np.array([[0.4]]),
        z0=np.array([0.5]),
        tol=1e-15,
    )
    expected_G_05 = 0.8 - 1.0 - math.log(0.8)
    cert_fixture_ok = bool(
        abs(cert_z05["G_hat"] - expected_G_05) < 1e-15
        and abs(cert_z05["R_hat"] - 0.1) < 1e-15
        and abs(cert_z05["dist_to_ref"] - 0.1) < 1e-15
        and abs(cert_z04["G_hat"]) < 1e-15
        and abs(cert_z04["R_hat"]) < 1e-15
        and abs(cert_z04["dist_to_ref"]) < 1e-15
        and abs(float(newton_1atom["z"][0]) - 0.4) < 1e-15
    )

    all_passed = bool(
        fold_isolation_ok and nll_fixture_ok and mclatchie_m1_ok and cert_fixture_ok
    )
    if not all_passed:
        raise RuntimeError(
            f"Pre-run verification failed: fold_isolation={fold_isolation_ok}, "
            f"nll={nll_fixture_ok}, mclatchie_m1={mclatchie_m1_ok}, cert={cert_fixture_ok}"
        )

    return {
        "all_passed": all_passed,
        "fold_isolation": {
            "passed": fold_isolation_ok,
            "fold0_n_train": f0_full["n_train"],
            "fold0_n_test": f0_full["n_test"],
            "fold0_p": f0_full["p"],
        },
        "nll_fixture": {
            "passed": nll_fixture_ok,
            "computed_nll": nll_fix["nll_pooled"],
            "expected_nll": expected_nll,
            "abs_error": nll_err,
        },
        "mclatchie_m1_ordinary_bayes_limit": {
            "passed": mclatchie_m1_ok,
            "max_abs_energy_diff": energy_diff,
            "max_abs_grad_diff": grad_diff,
            "hmc_step_accept_prob": float(acc_mc),
        },
        "single_atom_certificate_fixture": {
            "passed": cert_fixture_ok,
            "at_z_0.5": {
                "G": cert_z05["G_hat"],
                "expected_G": expected_G_05,
                "R": cert_z05["R_hat"],
                "d_z_zstar": cert_z05["dist_to_ref"],
                "rms_bound": cert_z05["rms_error_bound_upper"],
            },
            "at_z_0.4": {
                "G": cert_z04["G_hat"],
                "R": cert_z04["R_hat"],
                "d_z_zstar": cert_z04["dist_to_ref"],
            },
            "newton_from_z_0.5": {
                "z_star": float(newton_1atom["z"][0]),
                "iterations": int(newton_1atom["iterations"]),
                "G_final": float(newton_1atom["gap_normalized"]),
            },
        },
    }
