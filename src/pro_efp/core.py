"""Core mathematical objects: loss, Bregman divergence, tilt, recursion, and U_N (MATH_BLUEPRINT.md §1)."""

from __future__ import annotations

from typing import Tuple
import jax
import jax.numpy as jnp


def loss_L_from_log_z(log_z: jnp.ndarray) -> jnp.ndarray:
    """L(z) = - (1/n) sum_{i=1}^n log z_i."""
    return -jnp.mean(log_z, axis=-1)


def loss_L(z: jnp.ndarray) -> jnp.ndarray:
    """L(z) = - (1/n) sum_{i=1}^n log z_i."""
    return loss_L_from_log_z(jnp.log(z))


def grad_L_from_log_z(log_z: jnp.ndarray) -> jnp.ndarray:
    """partial_i L(z) = - 1 / (n z_i)."""
    n = log_z.shape[-1]
    return -jnp.exp(-log_z) / float(n)


def hess_L_diag_from_log_z(log_z: jnp.ndarray) -> jnp.ndarray:
    """Diag of H(z) = nabla^2 L(z) = diag(1 / (n z_i^2))."""
    n = log_z.shape[-1]
    return jnp.exp(-2.0 * log_z) / float(n)


def bregman_div_from_log(log_z_prime: jnp.ndarray, log_z: jnp.ndarray) -> jnp.ndarray:
    """D_L(z', z) = (1/n) sum_{i=1}^n [ z'_i / z_i - 1 - log(z'_i / z_i) ]."""
    diff = log_z_prime - log_z
    return jnp.mean(jnp.expm1(diff) - diff, axis=-1)


def bregman_div(z_prime: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    """D_L(z', z) from positive coordinates z', z."""
    return bregman_div_from_log(jnp.log(z_prime), jnp.log(z))


def log_eta(log_z: jnp.ndarray, lam: float) -> jnp.ndarray:
    """log eta_i(z) = log(lam / n) - log z_i."""
    n = log_z.shape[-1]
    return jnp.log(lam / float(n)) - log_z


def log_q_tilde_from_log_phi(
    log_prior: jnp.ndarray,
    log_phi: jnp.ndarray,
    log_z: jnp.ndarray,
    lam: float,
) -> jnp.ndarray:
    """Unnormalised log tilt density:
    log q_tilde_z(theta) = log pi(theta) + (lam / n) sum_{i=1}^n exp(log Phi_i(theta) - log z_i).
    """
    n = log_z.shape[-1]
    ratios = jnp.exp(log_phi - log_z)
    return log_prior + (lam / float(n)) * jnp.sum(ratios, axis=-1)


def grad_log_q_tilde_from_log_phi(
    grad_log_prior: jnp.ndarray,
    log_phi: jnp.ndarray,
    grad_log_phi: jnp.ndarray,
    log_z: jnp.ndarray,
    lam: float,
) -> jnp.ndarray:
    """Gradient of unnormalised log tilt density:
    nabla_theta log q_tilde_z(theta) = nabla log pi(theta)
        + (lam / n) sum_{i=1}^n exp(log Phi_i(theta) - log z_i) nabla_theta log Phi_i(theta).
    """
    n = log_z.shape[-1]
    ratios = jnp.exp(log_phi - log_z)  # (..., n)
    weighted_grad = jnp.sum(ratios[..., :, None] * grad_log_phi, axis=-2)
    return grad_log_prior + (lam / float(n)) * weighted_grad


def log_q_tilde_and_grad(
    theta: jnp.ndarray,
    log_z: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate log q_tilde_z(theta), grad_theta log q_tilde_z(theta), and log_phi(theta) in one pass.
    Costs 1 full-data evaluation per particle.
    """
    if hasattr(model, "log_q_tilde_and_grad_single"):
        return model.log_q_tilde_and_grad_single(theta, log_z)
    log_prior, grad_log_prior = model.log_prior_and_grad(theta)
    log_phi, grad_log_phi = model.log_phi_and_grad(theta)
    log_q = log_q_tilde_from_log_phi(log_prior, log_phi, log_z, model.lam)
    grad_log_q = grad_log_q_tilde_from_log_phi(
        grad_log_prior, log_phi, grad_log_phi, log_z, model.lam
    )
    return log_q, grad_log_q, log_phi


def log_q_tilde_only(
    theta: jnp.ndarray,
    log_z: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate log q_tilde_z(theta) and log_phi(theta) without gradients.
    Costs 1 full-data evaluation per particle.
    """
    if hasattr(model, "log_q_tilde_only_single"):
        return model.log_q_tilde_only_single(theta, log_z)
    log_prior = model.log_prior(theta)
    log_phi = model.log_phi(theta)
    log_q = log_q_tilde_from_log_phi(log_prior, log_phi, log_z, model.lam)
    return log_q, log_phi


def bank_log_mu_hat(log_phi_bank: jnp.ndarray) -> jnp.ndarray:
    """Compute log hat_mu_i(theta_bank) = log( (1/N) sum_{j=1}^N Phi_i(theta^(j)) ).
    log_phi_bank has shape (N, n). Returns shape (n,).
    """
    N = log_phi_bank.shape[0]
    return jax.nn.logsumexp(log_phi_bank, axis=0) - jnp.log(float(N))


def recursion_update_log_z(
    log_z: jnp.ndarray,
    log_mu_hat: jnp.ndarray,
    alpha_t: float | jnp.ndarray,
) -> jnp.ndarray:
    """Generic recursion (R) in log space (MATH_BLUEPRINT.md §1.5):
    log z_{t+1} = logaddexp(log(1 - alpha_t) + log z_t, log alpha_t + log hat_mu(theta_{t+1})).
    For alpha_t == 1, returns log_mu_hat directly.
    """
    alpha_t = jnp.asarray(alpha_t, dtype=jnp.float64)
    one_minus_alpha = jnp.maximum(1.0 - alpha_t, 0.0)
    log_one_minus_alpha = jnp.where(alpha_t >= 1.0, -jnp.inf, jnp.log1p(-alpha_t))
    log_alpha = jnp.where(alpha_t <= 0.0, -jnp.inf, jnp.log(alpha_t))
    updated = jnp.logaddexp(log_one_minus_alpha + log_z, log_alpha + log_mu_hat)
    return jnp.where(alpha_t >= 1.0, log_mu_hat, updated)


def energy_and_grad_U_N(
    theta_bank: jnp.ndarray,
    model,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Finite-particle Gibbs measure energy U_N(theta) and gradient nabla_{theta^(j)} U_N(theta)
    (MATH_BLUEPRINT.md §1.5 eq. U-grad).

    theta_bank: shape (N, d)
    Returns:
      U_N: scalar energy
      grad_U_N: shape (N, d), where grad_U_N[j] = -nabla_theta log q_tilde_{hat_mu(theta)}(theta^(j))
      log_phi_bank: shape (N, n)
      log_mu_hat: shape (n,)
    """
    if hasattr(model, "bank_energy_and_grad_U_N"):
        return model.bank_energy_and_grad_U_N(theta_bank)
    N = theta_bank.shape[0]
    n = model.n
    lam = model.lam

    log_prior_fn = jax.vmap(model.log_prior_and_grad)
    log_phi_fn = jax.vmap(model.log_phi_and_grad)

    log_priors, grad_log_priors = log_prior_fn(theta_bank)  # (N,), (N, d)
    log_phi_bank, grad_log_phi_bank = log_phi_fn(theta_bank)  # (N, n), (N, n, d)

    log_mu_hat = bank_log_mu_hat(log_phi_bank)  # (n,)
    U_N = -jnp.sum(log_priors) - (float(N) * lam / float(n)) * jnp.sum(log_mu_hat)

    # By (U-grad): nabla_{theta^(j)} U_N = -nabla_theta log q_tilde_{hat_mu}(theta^(j))
    grad_log_q_fn = jax.vmap(
        lambda gp, lp, glp: grad_log_q_tilde_from_log_phi(gp, lp, glp, log_mu_hat, lam)
    )
    grad_log_q = grad_log_q_fn(grad_log_priors, log_phi_bank, grad_log_phi_bank)
    grad_U_N = -grad_log_q
    return U_N, grad_U_N, log_phi_bank, log_mu_hat
