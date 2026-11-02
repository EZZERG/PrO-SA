"""Markov kernels, step-size adaptation, and particle transitions (MATH_BLUEPRINT.md §2–5, §11)."""

from __future__ import annotations

from typing import NamedTuple, Tuple
import math
import jax
import jax.numpy as jnp

from pro_efp.core import (
    bank_log_mu_hat,
    energy_and_grad_U_N,
    grad_log_q_tilde_from_log_phi,
    log_eta,
    log_q_tilde_and_grad,
    log_q_tilde_from_log_phi,
    log_q_tilde_only,
)


class DualAveragingState(NamedTuple):
    """Hoffman & Gelman (2014) dual averaging state."""
    log_step: jnp.ndarray      # current log step size
    log_step_bar: jnp.ndarray  # averaged log step size
    h_bar: jnp.ndarray         # running average of (target_accept - accept_prob)
    mu: jnp.ndarray            # log(10 * step_0)
    count: jnp.ndarray         # integer count of adaptation updates


def init_dual_averaging(step_0: float | jnp.ndarray) -> DualAveragingState:
    step_0_arr = jnp.asarray(step_0, dtype=jnp.float64)
    log_s0 = jnp.log(step_0_arr)
    return DualAveragingState(
        log_step=log_s0,
        log_step_bar=log_s0,
        h_bar=jnp.zeros_like(step_0_arr, dtype=jnp.float64),
        mu=jnp.log(10.0 * step_0_arr),
        count=jnp.zeros_like(step_0_arr, dtype=jnp.int64),
    )


def update_dual_averaging(
    state: DualAveragingState,
    accept_prob: jnp.ndarray,
    target_accept: float,
    active: jnp.ndarray | bool = True,
    gamma: float = 0.05,
    t0: float = 10.0,
    kappa: float = 0.75,
) -> DualAveragingState:
    """Update dual averaging state where `active` is True (Hoffman & Gelman 2014)."""
    active_b = jnp.asarray(active, dtype=jnp.bool_)
    m = (state.count + 1).astype(jnp.float64)
    w = 1.0 / (m + t0)
    h_bar_new = (1.0 - w) * state.h_bar + w * (target_accept - accept_prob)
    log_step_new = state.mu - (jnp.sqrt(m) / gamma) * h_bar_new
    m_kappa = jnp.power(m, -kappa)
    log_step_bar_new = m_kappa * log_step_new + (1.0 - m_kappa) * state.log_step_bar

    return DualAveragingState(
        log_step=jnp.where(active_b, log_step_new, state.log_step),
        log_step_bar=jnp.where(active_b, log_step_bar_new, state.log_step_bar),
        h_bar=jnp.where(active_b, h_bar_new, state.h_bar),
        mu=state.mu,
        count=jnp.where(active_b, state.count + 1, state.count),
    )


def current_step_size(state: DualAveragingState, is_warmup: bool | jnp.ndarray) -> jnp.ndarray:
    """Return active step size during warm-up and frozen averaged step size afterwards."""
    return jnp.exp(jnp.where(is_warmup, state.log_step, state.log_step_bar))


# ---------------------------------------------------------------------------
# Section 2.4: Preconditioned MALA
# ---------------------------------------------------------------------------

def mala_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    log_z: jnp.ndarray,
    h: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One preconditioned MALA transition on a single particle (MATH_BLUEPRINT.md §2.4).

    Recomputes gradient at current theta and z (1 eval) and at proposed theta' (1 eval) -> 2 evals.
    Returns:
      theta_next: shape (d,)
      log_phi_next: shape (n,)
      accept_prob: scalar a_MALA in [0, 1]
      evals: int64 scalar (2)
    """
    k_prop, k_acc = jax.random.split(key)

    # 1. Recompute at current theta and current z (MUST per §2.4)
    log_q_curr, grad_curr, log_phi_curr = log_q_tilde_and_grad(theta, log_z, model)

    # 2. Propose theta' = m_z(theta) + sqrt(h) P^{1/2} xi
    m_curr = theta + 0.5 * h * (model.P_diag * grad_curr)
    xi = jax.random.normal(k_prop, shape=theta.shape, dtype=jnp.float64)
    theta_prop = m_curr + jnp.sqrt(h) * (model.P_sqrt * xi)

    # 3. Evaluate at proposed theta'
    log_q_prop, grad_prop, log_phi_prop = log_q_tilde_and_grad(theta_prop, log_z, model)
    m_prop = theta_prop + 0.5 * h * (model.P_diag * grad_prop)

    # 4. Proposal log-densities (constants cancel)
    diff_fwd = theta_prop - m_curr
    log_g_fwd = -0.5 / h * jnp.sum((diff_fwd * diff_fwd) * model.P_inv)

    diff_rev = theta - m_prop
    log_g_rev = -0.5 / h * jnp.sum((diff_rev * diff_rev) * model.P_inv)

    log_alpha = (log_q_prop - log_q_curr) + (log_g_rev - log_g_fwd)
    # Handle NaN proposals cleanly as 0 acceptance probability while preserving exactness
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
    accepted = u < accept_prob

    theta_next = jnp.where(accepted, theta_prop, theta)
    log_phi_next = jnp.where(accepted, log_phi_prop, log_phi_curr)
    return theta_next, log_phi_next, accept_prob, jnp.int64(2)


# ---------------------------------------------------------------------------
# Section 2.5: Generalised HMC with persistent momentum
# ---------------------------------------------------------------------------

def leapfrog_integrate_tilt(
    theta: jnp.ndarray,
    p: jnp.ndarray,
    grad_log_q_init: jnp.ndarray,
    log_z: jnp.ndarray,
    eps: jnp.ndarray,
    L_f: int,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run L_f leapfrog steps on H_z(theta, p) = -log q_tilde_z(theta) + 0.5 p^T M^{-1} p, M = P^{-1}.
    Reuses grad_log_q_init for the first half-step; performs L_f full-data evaluations.
    """
    def body_fn(carry, _):
        th, mom, grad_curr, _, _ = carry
        mom_half = mom + 0.5 * eps * grad_curr
        th_next = th + eps * (model.P_diag * mom_half)  # M^{-1} = P
        log_q_next, grad_next, log_phi_next = log_q_tilde_and_grad(th_next, log_z, model)
        mom_next = mom_half + 0.5 * eps * grad_next
        return (th_next, mom_next, grad_next, log_q_next, log_phi_next), None

    init_carry = (
        theta,
        p,
        grad_log_q_init,
        jnp.zeros((), dtype=jnp.float64),
        jnp.zeros((model.n,), dtype=jnp.float64),
    )
    (theta_prop, p_prop, grad_prop, log_q_prop, log_phi_prop), _ = jax.lax.scan(
        body_fn, init_carry, None, length=L_f
    )
    return theta_prop, p_prop, grad_prop, log_q_prop, log_phi_prop


def ghmc_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    p: jnp.ndarray,
    log_z: jnp.ndarray,
    eps: jnp.ndarray,
    model,
    L_f: int = 5,
    rho: float = 0.9,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One persistent-momentum GHMC transition on a single particle (MATH_BLUEPRINT.md §2.5).

    1. Partial momentum refresh: p <- rho * p + sqrt(1 - rho^2) M^{1/2} xi, M = P^{-1}.
    2. L_f leapfrog steps of size eps.
    3. Accept (theta', p') with prob min{1, exp(H_z(theta, p) - H_z(theta', p'))};
       ON REJECTION SET (theta, -p) (momentum flip; MUST).
    Costs L_f + 1 full-data evaluations.
    """
    k_ref, k_acc = jax.random.split(key)

    # Recompute at current theta and current z (1 evaluation)
    log_q_curr, grad_curr, log_phi_curr = log_q_tilde_and_grad(theta, log_z, model)

    # 1. Partial refresh (M = P^{-1}, so M^{1/2} = P^{-1/2})
    xi = jax.random.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p_ref = rho * p + math.sqrt(1.0 - rho * rho) * (model.P_inv_sqrt * xi)

    # 2. Leapfrog L_f steps (L_f evaluations)
    theta_prop, p_prop, _, log_q_prop, log_phi_prop = leapfrog_integrate_tilt(
        theta, p_ref, grad_curr, log_z, eps, L_f, model
    )

    # 3. Energies and MH accept/reject (M^{-1} = P_diag)
    kin_curr = 0.5 * jnp.sum((p_ref * p_ref) * model.P_diag)
    kin_prop = 0.5 * jnp.sum((p_prop * p_prop) * model.P_diag)
    H_curr = -log_q_curr + kin_curr
    H_prop = -log_q_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
    accepted = u < accept_prob

    theta_next = jnp.where(accepted, theta_prop, theta)
    # MUST: on rejection set (theta, -p_ref)
    p_next = jnp.where(accepted, p_prop, -p_ref)
    log_phi_next = jnp.where(accepted, log_phi_prop, log_phi_curr)
    return theta_next, p_next, log_phi_next, accept_prob, jnp.int64(L_f + 1)


# ---------------------------------------------------------------------------
# Section 2.6: Defensive independence jump move & Mixture kernel
# ---------------------------------------------------------------------------

def jump_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One defensive independence jump move on a single particle (MATH_BLUEPRINT.md §2.6).

    Uses cached log_phi_curr at current theta and evaluates log_phi at proposed vartheta ~ g.
    Costs 1 full-data evaluation.
    """
    k_prop, k_acc = jax.random.split(key)
    theta_prop = model.sample_g(k_prop)

    # Current log q_tilde from cached log_phi_curr (0 full-data evaluations)
    log_prior_curr = model.log_prior(theta)
    log_q_curr = log_q_tilde_from_log_phi(log_prior_curr, log_phi_curr, log_z, model.lam)

    # Proposed log q_tilde (1 full-data evaluation)
    log_q_prop, log_phi_prop = log_q_tilde_only(theta_prop, log_z, model)

    log_g_curr = model.log_g(theta)
    log_g_prop = model.log_g(theta_prop)

    log_alpha = (log_q_prop - log_q_curr) + (log_g_curr - log_g_prop)
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
    accepted = u < accept_prob

    theta_next = jnp.where(accepted, theta_prop, theta)
    log_phi_next = jnp.where(accepted, log_phi_prop, log_phi_curr)
    return theta_next, log_phi_next, accept_prob, jnp.int64(1)


def efp_mala_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    da_state: DualAveragingState,
    is_warmup: bool | jnp.ndarray,
    p_J: float,
    model,
    target_accept: float = 0.574,
) -> Tuple[jnp.ndarray, jnp.ndarray, DualAveragingState, jnp.ndarray]:
    """EFP mixture transition (MALA with prob 1 - p_J, jump with prob p_J; MATH_BLUEPRINT.md §2.4, §2.6)."""
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J
    h = current_step_size(da_state, is_warmup)

    def run_jump(k):
        th_n, lp_n, acc_p, ev = jump_step_single(k, theta, log_phi_curr, log_z, model)
        return th_n, lp_n, da_state, ev

    def run_mala(k):
        th_n, lp_n, acc_p, ev = mala_step_single(k, theta, log_z, h, model)
        da_next = update_dual_averaging(
            da_state, acc_p, target_accept=target_accept, active=is_warmup
        )
        return th_n, lp_n, da_next, ev

    return jax.lax.cond(do_jump, run_jump, run_mala, k_move)


def efp_ghmc_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    p: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    da_state: DualAveragingState,
    is_warmup: bool | jnp.ndarray,
    p_J: float,
    model,
    L_f: int = 5,
    rho: float = 0.9,
    target_accept: float = 0.65,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, DualAveragingState, jnp.ndarray]:
    """EFP mixture transition (GHMC with prob 1 - p_J, jump with prob p_J; MATH_BLUEPRINT.md §2.5, §2.6)."""
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J
    eps = current_step_size(da_state, is_warmup)

    def run_jump(k):
        th_n, lp_n, acc_p, ev = jump_step_single(k, theta, log_phi_curr, log_z, model)
        return th_n, p, lp_n, da_state, ev

    def run_ghmc(k):
        th_n, p_n, lp_n, acc_p, ev = ghmc_step_single(
            k, theta, p, log_z, eps, model, L_f=L_f, rho=rho
        )
        da_next = update_dual_averaging(
            da_state, acc_p, target_accept=target_accept, active=is_warmup
        )
        return th_n, p_n, lp_n, da_next, ev

    return jax.lax.cond(do_jump, run_jump, run_ghmc, k_move)


# ---------------------------------------------------------------------------
# Section 2.5b: Preconditioned GHMC + Standard MEADS Adaptation (FOLLOWUP_3.md §1–2)
# ---------------------------------------------------------------------------

def maximum_eigenvalue(matrix: jnp.ndarray) -> jnp.ndarray:
    """Estimate the largest eigenvalue of (1/K) X^T X via tr(C^2) / tr(C)
    where C = (1/K) X X^T (Hoffman & Sountsov 2022 / BlackJAX meads_adaptation).
    """
    K = matrix.shape[0]
    C = (matrix @ matrix.T) / float(K)
    tr_C = jnp.trace(C)
    tr_C2 = jnp.sum(C * C)
    ratio = jnp.where(tr_C > 1e-30, tr_C2 / jnp.maximum(tr_C, 1e-30), 1.0)
    return jnp.where(jnp.isfinite(ratio) & (ratio > 1e-30), ratio, 1.0)


def meads_determine_parameters(
    positions: jnp.ndarray,
    grads: jnp.ndarray,
    t_step: jnp.ndarray,
    step_size_multiplier: float = 0.5,
    damping_slowdown: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Standard MEADS parameter determination (Hoffman & Sountsov 2022, Alg. 3; BlackJAX meads_adaptation).
    Given ensemble positions (K, d) and gradients (K, d) at 1-based warm-up step t_step:
      - pos_sigma = std(positions, axis=0) -> diagonal preconditioner P = diag(pos_sigma^2)
      - eps = min(step_size_multiplier / sqrt(max_eig(grads * pos_sigma)), 1.0)
      - gamma = max(1 / sqrt(max_eig((positions - mean) / pos_sigma)), damping_slowdown / (t_step * eps))
      - alpha = min(1.0, gamma * eps)  (damping parameter)
      - rho = exp(-gamma * eps)        (momentum persistence)
    Returns (eps, gamma, alpha, rho, pos_sigma).
    """
    pos_mean = jnp.mean(positions, axis=0)
    pos_sigma = jnp.std(positions, axis=0)
    pos_sigma = jnp.where(jnp.isfinite(pos_sigma) & (pos_sigma > 1e-6), pos_sigma, 1.0)

    scaled_grads = grads * pos_sigma[None, :]
    scaled_grads = jnp.where(jnp.isfinite(scaled_grads), scaled_grads, 0.0)
    lam_g = maximum_eigenvalue(scaled_grads)
    eps = jnp.clip(step_size_multiplier / jnp.sqrt(lam_g), 1e-6, 1.0)

    scaled_pos = (positions - pos_mean[None, :]) / pos_sigma[None, :]
    scaled_pos = jnp.where(jnp.isfinite(scaled_pos), scaled_pos, 0.0)
    lam_p = maximum_eigenvalue(scaled_pos)
    t_f = jnp.maximum(t_step.astype(jnp.float64), 1.0)
    gamma = jnp.maximum(1.0 / jnp.sqrt(lam_p), damping_slowdown / (t_f * eps))
    alpha = jnp.minimum(1.0, gamma * eps)
    rho = jnp.exp(-gamma * eps)
    return eps, gamma, alpha, rho, pos_sigma


def ghmc_step_precond_single(
    key: jax.Array,
    theta: jnp.ndarray,
    u: jnp.ndarray,
    log_z: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    model,
    L_f: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One persistent-momentum GHMC transition with diagonal preconditioner P = diag(pos_sigma^2)
    and unit-scale momentum u ~ N(0, I_d), L_f leapfrog steps, and momentum flip on rejection.
    Costs L_f + 1 full-data evaluations.
    """
    k_ref, k_acc = jax.random.split(key)
    log_q_curr, grad_curr, log_phi_curr = log_q_tilde_and_grad(theta, log_z, model)

    xi = jax.random.normal(k_ref, shape=u.shape, dtype=jnp.float64)
    u_ref = rho * u + jnp.sqrt(jnp.maximum(1.0 - rho * rho, 0.0)) * xi

    def body_fn(carry, _):
        th, mom, g_curr, _, _ = carry
        mom_half = mom + 0.5 * eps * (pos_sigma * g_curr)
        th_n = th + eps * (pos_sigma * mom_half)
        lq_n, g_n, lp_n = log_q_tilde_and_grad(th_n, log_z, model)
        mom_n = mom_half + 0.5 * eps * (pos_sigma * g_n)
        return (th_n, mom_n, g_n, lq_n, lp_n), None

    init_carry = (
        theta,
        u_ref,
        grad_curr,
        jnp.zeros((), dtype=jnp.float64),
        jnp.zeros((model.n,), dtype=jnp.float64),
    )
    (theta_prop, u_prop, _, log_q_prop, log_phi_prop), _ = jax.lax.scan(
        body_fn, init_carry, None, length=L_f
    )

    kin_curr = 0.5 * jnp.sum(u_ref * u_ref)
    kin_prop = 0.5 * jnp.sum(u_prop * u_prop)
    H_curr = -log_q_curr + kin_curr
    H_prop = -log_q_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob

    theta_next = jnp.where(accepted, theta_prop, theta)
    u_next = jnp.where(accepted, u_prop, -u_ref)
    log_phi_next = jnp.where(accepted, log_phi_prop, log_phi_curr)
    return theta_next, u_next, log_phi_next, accept_prob, jnp.int64(L_f + 1)


def efp_ghmc_meads_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    u: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    p_J: float | jnp.ndarray,
    model,
    L_f: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """EFP-MEADS mixture transition: preconditioned GHMC with prob 1 - p_J, jump with prob p_J."""
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J

    def run_jump(k):
        th_n, lp_n, acc_p, ev = jump_step_single(k, theta, log_phi_curr, log_z, model)
        return th_n, u, lp_n, acc_p, ev

    def run_ghmc(k):
        return ghmc_step_precond_single(
            k, theta, u, log_z, eps, rho, pos_sigma, model, L_f=L_f
        )

    return jax.lax.cond(do_jump, run_jump, run_ghmc, k_move)


def efp_ghmc_p_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    u: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    da_state: DualAveragingState,
    is_warmup: bool | jnp.ndarray,
    pos_sigma: jnp.ndarray,
    p_J: float | jnp.ndarray,
    model,
    L_f: int = 5,
    rho: float = 0.9,
    target_accept: float = 0.65,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, DualAveragingState, jnp.ndarray]:
    """EFP-GHMC-P mixture transition: GHMC + jump with MEADS diagonal P = diag(pos_sigma^2) only,
    step size eps adapted via dual averaging, fixed rho = 0.9, L_f = 5 (FOLLOWUP_3.md §2).
    """
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J
    eps = current_step_size(da_state, is_warmup)

    def run_jump(k):
        th_n, lp_n, acc_p, ev = jump_step_single(k, theta, log_phi_curr, log_z, model)
        return th_n, u, lp_n, da_state, ev

    def run_ghmc(k):
        th_n, u_n, lp_n, acc_p, ev = ghmc_step_precond_single(
            k, theta, u, log_z, eps, jnp.float64(rho), pos_sigma, model, L_f=L_f
        )
        da_next = update_dual_averaging(
            da_state, acc_p, target_accept=target_accept, active=is_warmup
        )
        return th_n, u_n, lp_n, da_next, ev

    return jax.lax.cond(do_jump, run_jump, run_ghmc, k_move)


# ---------------------------------------------------------------------------
# Section 2.7: Poisson-augmented Gibbs
# ---------------------------------------------------------------------------

_POIS_K_MAX = 128
_POIS_KS = jnp.arange(_POIS_K_MAX + 1, dtype=jnp.float64)
_POIS_LOG_FACT = jax.scipy.special.gammaln(_POIS_KS + 1.0)


def sample_poisson_bounded_icdf(key: jax.Array, log_rates: jnp.ndarray) -> jnp.ndarray:
    """Exact float64 bounded inverse-CDF Poisson sampler (HANDOVER.md §4).
    For rates mu <= 65, P(Poisson(mu) > 128) < 1e-12; avoids GPU while_loop stall and float32 truncation.
    """
    rates = jnp.exp(log_rates)
    u = jax.random.uniform(key, shape=rates.shape, dtype=jnp.float64)
    log_pmf = -rates[..., None] + _POIS_KS * log_rates[..., None] - _POIS_LOG_FACT
    cdf = jnp.cumsum(jnp.exp(log_pmf), axis=-1)
    return jnp.sum(u[..., None] > cdf, axis=-1).astype(jnp.int64)


def poisson_gibbs_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    model,
    semi_conjugate: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One Poisson-augmented Gibbs transition on a single particle (MATH_BLUEPRINT.md §2.7).
    c_i | theta ~ Poisson(eta_i(z) Phi_i(theta)), theta | c ~ count-weighted posterior.
    Costs 1 full-data evaluation per particle.
    """
    k_pois, k_cond = jax.random.split(key)
    log_rates = log_eta(log_z, model.lam) + log_phi_curr
    counts = sample_poisson_bounded_icdf(k_pois, log_rates)

    if semi_conjugate:
        theta_next = model.sample_count_posterior_subsweep(k_cond, theta, counts)
    else:
        theta_next = model.sample_count_posterior(k_cond, counts)

    log_phi_next = model.log_phi(theta_next)
    return theta_next, log_phi_next, jnp.int64(1)


# ---------------------------------------------------------------------------
# Section 2.8: Hold/refresh kernel (Calibration / exact 1-D grid inverse-CDF)
# ---------------------------------------------------------------------------

def sample_1d_grid_tilt_icdf(
    key: jax.Array,
    log_z: jnp.ndarray,
    grid: jnp.ndarray,
    log_prior_grid: jnp.ndarray,
    log_phi_grid: jnp.ndarray,
    lam: float,
) -> jnp.ndarray:
    """Exact draw from 1-D grid tilt Q_z via piecewise-trapezoidal/Simpson inverse CDF."""
    n = log_z.shape[0]
    ratios = jnp.exp(log_phi_grid - log_z[None, :])
    ell = log_prior_grid + (lam / float(n)) * jnp.sum(ratios, axis=1)
    q_unnorm = jnp.exp(ell - jnp.max(ell))
    h = grid[1] - grid[0]
    trap = 0.5 * h * (q_unnorm[:-1] + q_unnorm[1:])
    cdf = jnp.concatenate([jnp.array([0.0], dtype=jnp.float64), jnp.cumsum(trap)])
    cdf = cdf / cdf[-1]
    u = jax.random.uniform(key, shape=(), dtype=jnp.float64)
    idx = jnp.clip(jnp.searchsorted(cdf, u, side="right") - 1, 0, grid.shape[0] - 2)
    c_low = cdf[idx]
    c_high = cdf[idx + 1]
    frac = jnp.where(c_high > c_low, (u - c_low) / (c_high - c_low), 0.0)
    th = grid[idx] + frac * h
    return jnp.array([th], dtype=jnp.float64)


def hold_refresh_step_1d_single(
    key: jax.Array,
    theta: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_z: jnp.ndarray,
    grid: jnp.ndarray,
    log_prior_grid: jnp.ndarray,
    log_phi_grid: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """K_z = 0.5 I + 0.5 Q_z on 1-D grid (MATH_BLUEPRINT.md §2.8)."""
    k_coin, k_draw = jax.random.split(key)
    refresh = jax.random.uniform(k_coin, shape=(), dtype=jnp.float64) < 0.5
    theta_new = sample_1d_grid_tilt_icdf(
        k_draw, log_z, grid, log_prior_grid, log_phi_grid, model.lam
    )
    theta_next = jnp.where(refresh, theta_new, theta)
    log_phi_next = jnp.where(refresh, model.log_phi(theta_new), log_phi_curr)
    return theta_next, log_phi_next


# ---------------------------------------------------------------------------
# Sections 3 & 4: Unadjusted Langevin (EFP-ULA and WGF)
# ---------------------------------------------------------------------------

def ula_step_from_cached_grad(
    theta_bank: jnp.ndarray,
    grad_log_prior_bank: jnp.ndarray,
    log_phi_bank: jnp.ndarray,
    grad_log_phi_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    h: float | jnp.ndarray,
    xi_bank: jnp.ndarray,
    model,
) -> jnp.ndarray:
    """Shared ULA bank transition (MATH_BLUEPRINT.md §3, §4):
    theta^(j)_{t+1} = theta^(j)_t + h P nabla_theta log q_tilde_{z_t}(theta^(j)_t) + sqrt(2h) P^{1/2} xi^(j)_t.
    Uses identical arithmetic for EFP-ULA and WGF so T3 holds bit-for-bit.
    """
    grad_q_fn = jax.vmap(
        lambda gp, lp, glp: grad_log_q_tilde_from_log_phi(gp, lp, glp, log_z, model.lam)
    )
    grad_log_q_bank = grad_q_fn(grad_log_prior_bank, log_phi_bank, grad_log_phi_bank)
    drift = h * (grad_log_q_bank * model.P_diag[None, :])
    diffusion = jnp.sqrt(2.0 * h) * (xi_bank * model.P_sqrt[None, :])
    return theta_bank + drift + diffusion


def wgf_leave_one_out_step_bank(
    theta_bank: jnp.ndarray,
    grad_log_prior_bank: jnp.ndarray,
    log_phi_bank: jnp.ndarray,
    grad_log_phi_bank: jnp.ndarray,
    h: float | jnp.ndarray,
    xi_bank: jnp.ndarray,
    model,
) -> jnp.ndarray:
    """Optional leave-one-out WGF step (MATH_BLUEPRINT.md §4):
    hat_mu^{(-j)}_{t,i} = (1 / (N - 1)) sum_{l != j} Phi_i(theta^(l)_t).
    """
    N = theta_bank.shape[0]
    if N <= 1:
        raise ValueError("leave_one_out WGF is undefined at N = 1.")

    def single_j(j):
        mask = jnp.arange(N) != j
        # Mask out particle j in logsumexp via -inf
        masked_lp = jnp.where(mask[:, None], log_phi_bank, -jnp.inf)
        log_mu_loo = jax.nn.logsumexp(masked_lp, axis=0) - math.log(float(N - 1))
        grad_q = grad_log_q_tilde_from_log_phi(
            grad_log_prior_bank[j], log_phi_bank[j], grad_log_phi_bank[j], log_mu_loo, model.lam
        )
        return (
            theta_bank[j]
            + h * (model.P_diag * grad_q)
            + jnp.sqrt(2.0 * h) * (model.P_sqrt * xi_bank[j])
        )

    return jax.vmap(single_j)(jnp.arange(N))


# ---------------------------------------------------------------------------
# Section 5.1: Blocked Gibbs on Theta^N (integer alpha = N * lam / n)
# ---------------------------------------------------------------------------

def sample_multinomial_counts_scatter(
    key: jax.Array,
    log_phi_bank: jnp.ndarray,
    alpha: int,
) -> jnp.ndarray:
    """Sample c_{i.} | theta ~ Multinomial(alpha; rho_{i1}, ..., rho_{iN}) for i=1,...,n
    (MATH_BLUEPRINT.md §5.1).

    Computes log_rho from log_phi_bank (shape (N, n)) with per-i logsumexp, draws alpha
    categorical indices per datum i, and builds counts by integer scatter-add (never a sum
    of float one-hots) so compiled and eager sweeps match identically (Test T15).
    Returns counts of shape (n, N) with dtype int64.
    """
    N, n = log_phi_bank.shape
    log_phi_in = log_phi_bank.T  # (n, N)
    log_norm = jax.nn.logsumexp(log_phi_in, axis=1, keepdims=True)  # (n, 1)
    log_rho = log_phi_in - log_norm  # (n, N)

    # Draw categorical indices of shape (alpha, n) in [0, N-1] using explicit inverse-CDF in float64
    # so CPU/GPU and eager/jit produce identical integer indices from the same key.
    u = jax.random.uniform(key, shape=(alpha, n), dtype=jnp.float64)
    probs = jnp.exp(log_rho)  # (n, N)
    cdf = jnp.cumsum(probs, axis=1)  # (n, N)
    cdf = cdf.at[:, -1].set(1.0)
    # Compare u[:, :, None] > cdf[None, :, :] -> sum along last axis gives index in {0, ..., N-1}
    draws = jnp.sum(u[:, :, None] > cdf[None, :, :], axis=2, dtype=jnp.int64)  # (alpha, n)

    counts = jnp.zeros((n, N), dtype=jnp.int64)
    row_idx = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int64)[None, :], (alpha, n))
    counts = counts.at[row_idx, draws].add(jnp.ones((alpha, n), dtype=jnp.int64))
    return counts


def blocked_gibbs_sweep(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    alpha: int,
    model,
    semi_conjugate: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One blocked Gibbs sweep on Theta^N (MATH_BLUEPRINT.md §5.1).
    Returns (theta_bank_next, counts, log_phi_bank_curr, evals=N).
    """
    N = theta_bank.shape[0]
    k_counts, k_particles = jax.random.split(key)

    # 1. Evaluate log_Phi for all N particles (N full-data evaluations)
    log_phi_bank = jax.vmap(model.log_phi)(theta_bank)  # (N, n)

    # 2. Sample multinomial counts c of shape (n, N)
    counts = sample_multinomial_counts_scatter(k_counts, log_phi_bank, alpha=alpha)

    # 3. Sample theta^(j) | c_{.j} independently for j = 1, ..., N
    p_keys = jax.random.split(k_particles, N)
    if semi_conjugate:
        theta_next = jax.vmap(model.sample_count_posterior_subsweep)(
            p_keys, theta_bank, counts.T
        )
    else:
        theta_next = jax.vmap(model.sample_count_posterior)(p_keys, counts.T)

    return theta_next, counts, log_phi_bank, jnp.int64(N)


# ---------------------------------------------------------------------------
# Section 5.2: Joint HMC on Theta^N
# ---------------------------------------------------------------------------

def hmc_theta_N_step(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    U_curr: jnp.ndarray,
    grad_U_curr: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_mu_curr: jnp.ndarray,
    eps: jnp.ndarray,
    model,
    L_f: int = 10,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """One joint HMC trajectory on Theta^N targeting q_{n,N} (MATH_BLUEPRINT.md §5.2).
    Costs N * L_f full-data evaluations.
    """
    N = theta_bank.shape[0]
    k_mom, k_acc = jax.random.split(key)

    # Full momentum refresh p ~ N(0, M_N) with M_N = I_N otimes P^{-1}
    xi = jax.random.normal(k_mom, shape=theta_bank.shape, dtype=jnp.float64)
    p_init = xi * model.P_inv_sqrt[None, :]

    def leapfrog_body(carry, _):
        th, mom, gU, _, _, _ = carry
        # Note: force is -grad_U
        mom_half = mom - 0.5 * eps * gU
        th_next = th + eps * (mom_half * model.P_diag[None, :])
        U_next, gU_next, lp_next, lmu_next = energy_and_grad_U_N(th_next, model)
        mom_next = mom_half - 0.5 * eps * gU_next
        return (th_next, mom_next, gU_next, U_next, lp_next, lmu_next), None

    init_carry = (theta_bank, p_init, grad_U_curr, U_curr, log_phi_curr, log_mu_curr)
    (th_prop, p_prop, gU_prop, U_prop, lp_prop, lmu_prop), _ = jax.lax.scan(
        leapfrog_body, init_carry, None, length=L_f
    )

    kin_curr = 0.5 * jnp.sum((p_init * p_init) * model.P_diag[None, :])
    kin_prop = 0.5 * jnp.sum((p_prop * p_prop) * model.P_diag[None, :])
    H_curr = U_curr + kin_curr
    H_prop = U_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
    accepted = u < accept_prob

    th_next = jnp.where(accepted, th_prop, theta_bank)
    U_next = jnp.where(accepted, U_prop, U_curr)
    gU_next = jnp.where(accepted, gU_prop, grad_U_curr)
    lp_next = jnp.where(accepted, lp_prop, log_phi_curr)
    lmu_next = jnp.where(accepted, lmu_prop, log_mu_curr)
    return th_next, U_next, gU_next, lp_next, lmu_next, accept_prob, jnp.int64(N * L_f)


def hmc_theta_N_meads_step(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    u_bank: jnp.ndarray,
    U_curr: jnp.ndarray,
    grad_U_curr: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_mu_curr: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    model,
    L_f: int = 10,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """One joint GHMC/HMC trajectory on Theta^N tuned by MEADS (FOLLOWUP_3.md §2).
    Uses diagonal preconditioner P = diag(pos_sigma^2), step size eps, and persistence rho,
    with momentum flip on rejection. Costs N * L_f full-data evaluations.
    """
    N = theta_bank.shape[0]
    k_mom, k_acc = jax.random.split(key)

    xi = jax.random.normal(k_mom, shape=theta_bank.shape, dtype=jnp.float64)
    u_ref = rho * u_bank + jnp.sqrt(jnp.maximum(1.0 - rho * rho, 0.0)) * xi
    sig_b = pos_sigma[None, :] if pos_sigma.ndim == 1 else pos_sigma

    def leapfrog_body(carry, _):
        th, mom, gU, _, _, _ = carry
        # Force is -grad_U
        mom_half = mom - 0.5 * eps * (sig_b * gU)
        th_next = th + eps * (sig_b * mom_half)
        U_next, gU_next, lp_next, lmu_next = energy_and_grad_U_N(th_next, model)
        mom_next = mom_half - 0.5 * eps * (sig_b * gU_next)
        return (th_next, mom_next, gU_next, U_next, lp_next, lmu_next), None

    init_carry = (theta_bank, u_ref, grad_U_curr, U_curr, log_phi_curr, log_mu_curr)
    (th_prop, u_prop, gU_prop, U_prop, lp_prop, lmu_prop), _ = jax.lax.scan(
        leapfrog_body, init_carry, None, length=L_f
    )

    kin_curr = 0.5 * jnp.sum(u_ref * u_ref)
    kin_prop = 0.5 * jnp.sum(u_prop * u_prop)
    H_curr = U_curr + kin_curr
    H_prop = U_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob

    th_next = jnp.where(accepted, th_prop, theta_bank)
    u_next = jnp.where(accepted, u_prop, -u_ref)
    U_next = jnp.where(accepted, U_prop, U_curr)
    gU_next = jnp.where(accepted, gU_prop, grad_U_curr)
    lp_next = jnp.where(accepted, lp_prop, log_phi_curr)
    lmu_next = jnp.where(accepted, lmu_prop, log_mu_curr)
    return th_next, u_next, U_next, gU_next, lp_next, lmu_next, accept_prob, jnp.int64(N * L_f)


def theta_N_single_particle_jump(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    U_curr: jnp.ndarray,
    grad_U_curr: jnp.ndarray,
    log_phi_curr: jnp.ndarray,
    log_mu_curr: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-particle jump move on Theta^N for the Exp. 1 ablation (2026-HMC + jump at N=4)."""
    N = theta_bank.shape[0]
    k_idx, k_prop, k_acc = jax.random.split(key, 3)
    j = jax.random.randint(k_idx, shape=(), minval=0, maxval=N)
    vartheta = model.sample_g(k_prop)
    theta_prop = theta_bank.at[j].set(vartheta)

    U_prop, gU_prop, lp_prop, lmu_prop = energy_and_grad_U_N(theta_prop, model)
    log_g_old = model.log_g(theta_bank[j])
    log_g_new = model.log_g(vartheta)

    log_alpha = (U_curr - U_prop) + (log_g_old - log_g_new)
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
    accepted = u < accept_prob

    th_next = jnp.where(accepted, theta_prop, theta_bank)
    U_next = jnp.where(accepted, U_prop, U_curr)
    gU_next = jnp.where(accepted, gU_prop, grad_U_curr)
    lp_next = jnp.where(accepted, lp_prop, log_phi_curr)
    lmu_next = jnp.where(accepted, lmu_prop, log_mu_curr)
    return th_next, U_next, gU_next, lp_next, lmu_next, jnp.int64(N)


# ---------------------------------------------------------------------------
# Section 5.3: Metropolis-within-Gibbs with counts (integer alpha, non-conjugate)
# ---------------------------------------------------------------------------

def mwg_with_counts_sweep(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    da_state_bank: DualAveragingState,
    is_warmup: bool | jnp.ndarray,
    alpha: int,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, DualAveragingState, jnp.ndarray]:
    """One Metropolis-within-Gibbs-with-counts sweep on Theta^N (MATH_BLUEPRINT.md §5.3).
    Draws multinomial counts c_{i.} ~ Multinomial(alpha; rho_{i.}), then updates each particle j:
      - if sum_i c_{ij} == 0: exact draw from prior Pi;
      - if sum_i c_{ij} > 0: k_MwG = 1 preconditioned MALA transition targeting
        pi(theta) prod_i Phi_i(theta)^{c_{ij}}.
    Returns (theta_next, log_phi_next, da_state_next, step_evals).
    """
    N = theta_bank.shape[0]
    k_counts, k_particles = jax.random.split(key)

    log_prior_curr, grad_prior_curr = jax.vmap(model.log_prior_and_grad)(theta_bank)
    log_phi_curr, grad_phi_curr = jax.vmap(model.log_phi_and_grad)(theta_bank)

    counts = sample_multinomial_counts_scatter(k_counts, log_phi_curr, alpha=alpha)  # (n, N)
    counts_p = counts.T  # (N, n)

    def single_particle_step(p_key, th_j, lpri_j, glpri_j, lphi_j, glphi_j, c_j, da_j):
        k_pri, k_prop, k_acc = jax.random.split(p_key, 3)
        c_f = c_j.astype(jnp.float64)
        has_counts = jnp.sum(c_j) > 0

        # Prior branch (when sum_i c_{ij} == 0)
        th_pri = model.sample_prior(k_pri, 1)[0]
        lphi_pri = model.log_phi(th_pri)

        # MALA branch targeting log pi(theta) + sum_i c_{ij} log Phi_i(theta)
        h_j = current_step_size(da_j, is_warmup)
        log_t_curr = lpri_j + jnp.dot(c_f, lphi_j)
        grad_t_curr = glpri_j + jnp.einsum("i,id->d", c_f, glphi_j)
        m_curr = th_j + 0.5 * h_j * (model.P_diag * grad_t_curr)
        xi = jax.random.normal(k_prop, shape=th_j.shape, dtype=jnp.float64)
        th_prop = m_curr + jnp.sqrt(h_j) * (model.P_sqrt * xi)

        lpri_prop, glpri_prop = model.log_prior_and_grad(th_prop)
        lphi_prop, glphi_prop = model.log_phi_and_grad(th_prop)
        log_t_prop = lpri_prop + jnp.dot(c_f, lphi_prop)
        grad_t_prop = glpri_prop + jnp.einsum("i,id->d", c_f, glphi_prop)
        m_prop = th_prop + 0.5 * h_j * (model.P_diag * grad_t_prop)

        diff_fwd = th_prop - m_curr
        log_g_fwd = -0.5 / h_j * jnp.sum((diff_fwd * diff_fwd) * model.P_inv)
        diff_rev = th_j - m_prop
        log_g_rev = -0.5 / h_j * jnp.sum((diff_rev * diff_rev) * model.P_inv)

        log_alpha = (log_t_prop - log_t_curr) + (log_g_rev - log_g_fwd)
        accept_prob = jnp.where(
            jnp.isnan(log_alpha),
            0.0,
            jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
        )
        u = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64)
        accepted = u < accept_prob

        th_mala = jnp.where(accepted, th_prop, th_j)
        lphi_mala = jnp.where(accepted, lphi_prop, lphi_j)
        da_next = update_dual_averaging(
            da_j, accept_prob, target_accept=0.574, active=jnp.bool_(is_warmup) & has_counts
        )

        th_out = jnp.where(has_counts, th_mala, th_pri)
        lphi_out = jnp.where(has_counts, lphi_mala, lphi_pri)
        ev_out = jnp.where(has_counts, jnp.int64(2), jnp.int64(1))
        return th_out, lphi_out, da_next, ev_out

    p_keys = jax.random.split(k_particles, N)
    th_next, lp_next, da_next, ev_vec = jax.vmap(single_particle_step)(
        p_keys,
        theta_bank,
        log_prior_curr,
        grad_prior_curr,
        log_phi_curr,
        grad_phi_curr,
        counts_p,
        da_state_bank,
    )
    return th_next, lp_next, da_next, jnp.sum(ev_vec)

