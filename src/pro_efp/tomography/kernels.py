"""Exact-prior-split preconditioned inf-GHMC, Bayes, Bayes-LearnSigma, EFP-GHMC,
and Product-Space MCMC (PS-MCMC-Joint-HMC, PS-MCMC-Joint, PS-MCMC-Gibbs) solvers
for Experiment 2 (Continuum Function-Space X-Ray Tomography).

All states, momenta, dual coordinates, log-densities, and Metropolis tests run
in strict IEEE float64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, Literal, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.tomography.model import (
    SubspacePrecond,
    TomographyModel,
    make_identity_precond,
)


# ---------------------------------------------------------------------------
# Subspace-Eigen Exact-Prior-Split inf-GHMC Primitives
# ---------------------------------------------------------------------------


def apply_inv_sqrt_mass(
    arr: jnp.ndarray,
    precond: SubspacePrecond,
    scale_override: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Apply M(c)^{-1/2} = I + Q diag((1 + c*d)^{-1/2} - 1) Q^T to arr (..., M, M).

    Works for both square Q (K^2, K^2) and thin low-rank Q (K^2, r) with Q^T Q = I_r.
    """
    K = precond.K
    scale = precond.scale if scale_override is None else scale_override
    delta_m = (1.0 / jnp.sqrt(1.0 + scale * precond.eigvals)) - 1.0  # (r,)
    Q = precond.Q  # (K^2, r)

    low = arr[..., :K, :K]
    batch_shape = arr.shape[:-2]
    low_flat = low.reshape(batch_shape + (K * K,))
    corr = ((low_flat @ Q) * delta_m) @ Q.T
    low_out = low + corr.reshape(batch_shape + (K, K))
    return arr.at[..., :K, :K].set(low_out)


def prior_exact_rotation(
    zeta: jnp.ndarray,
    p: jnp.ndarray,
    delta: jnp.ndarray,
    precond: SubspacePrecond,
    scale_override: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Hamiltonian flow of H_0 = 0.5*(||zeta||^2 + ||p||^2) under M(c) = I + Q diag(c*d) Q^T.

    Modes in span(Q) rotate at omega_j = (1 + c*d_j)^{-1/2}; all orthogonal modes
    (both inside K x K and high-frequency modes) rotate at exact omega = 1.
    Supports shapes (M, M) and (B, M, M) with thin Q of shape (K^2, r).
    """
    K = precond.K
    scale = precond.scale if scale_override is None else scale_override
    omega = 1.0 / jnp.sqrt(1.0 + scale * precond.eigvals)  # (r,)
    Q = precond.Q  # (K^2, r)

    cd = jnp.cos(delta)
    sd = jnp.sin(delta)
    z_out = cd * zeta + sd * p
    p_out = -sd * zeta + cd * p

    batch_shape = zeta.shape[:-2]
    z_low = zeta[..., :K, :K].reshape(batch_shape + (K * K,))
    p_low = p[..., :K, :K].reshape(batch_shape + (K * K,))
    zt = z_low @ Q  # (..., r)
    pt = p_low @ Q  # (..., r)

    # Squeeze delta to scalar or (..., 1) for broadcasting against (r,)
    d_rad = delta if delta.ndim == 0 else jnp.reshape(delta, batch_shape + (1,))
    dc = jnp.cos(omega * d_rad) - jnp.cos(d_rad)
    ds = jnp.sin(omega * d_rad) - jnp.sin(d_rad)

    dz_sub = (dc * zt + ds * pt) @ Q.T
    dp_sub = (-ds * zt + dc * pt) @ Q.T

    z_out = z_out.at[..., :K, :K].add(dz_sub.reshape(batch_shape + (K, K)))
    p_out = p_out.at[..., :K, :K].add(dp_sub.reshape(batch_shape + (K, K)))
    return z_out, p_out


def inf_ghmc_step_batched(
    zeta: jnp.ndarray,            # (B, M, M)
    p: jnp.ndarray,               # (B, M, M)
    potential_and_grad_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    delta: jnp.ndarray,           # scalar or (B,)
    precond: SubspacePrecond,
    key: jax.Array,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    scale_override: Optional[jnp.ndarray] = None,
    step_jitter: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched independent exact-prior-split inf-GHMC step for B particles.

    Targets q(zeta) proportional to exp(psi(zeta) - 0.5*||zeta||^2) independently
    for each particle b = 0..B-1. When `step_jitter > 0`, draws an independent
    multiplicative step-size factor U(1 - jitter, 1 + jitter) per trajectory
    (mixture of exact detailed-balance kernels -> strictly exact detailed balance).
    Returns: (zeta_new, p_new, accept_prob (B,), accepted (B,)).
    """
    k_ref, k_mh, k_jit = jr.split(key, 3)
    xi = jr.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p0 = gamma_mom * p + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

    psi0, g0 = potential_and_grad_fn(zeta)  # (B,), (B, M, M)
    h0 = 0.5 * jnp.sum(zeta * zeta + p0 * p0, axis=(-1, -2)) - psi0

    # Broadcast delta if scalar, with optional symmetric jitter to prevent harmonic resonance
    d = jnp.asarray(delta, dtype=jnp.float64)
    if step_jitter > 0.0:
        jf = jr.uniform(
            k_jit,
            shape=(zeta.shape[0],),
            minval=1.0 - float(step_jitter),
            maxval=1.0 + float(step_jitter),
            dtype=jnp.float64,
        )
        d = d * jf
    d_grid = d if d.ndim == 0 else d[:, None, None]

    # Leapfrog splitting: L_lf iterations of (half-kick, exact prior rot, half-kick)
    # Adjacent half-kicks combine cleanly: half-kick, (rot, full-kick) x (L-1), rot, half-kick.
    z_cur = zeta
    p_cur = p0 + 0.5 * d_grid * apply_inv_sqrt_mass(g0, precond, scale_override)

    def _middle_body(carry, _):
        zc, pc = carry
        zc, pc = prior_exact_rotation(zc, pc, d_grid, precond, scale_override)
        _, gc = potential_and_grad_fn(zc)
        pc = pc + d_grid * apply_inv_sqrt_mass(gc, precond, scale_override)
        return (zc, pc), None

    if l_lf > 1:
        (z_cur, p_cur), _ = jax.lax.scan(_middle_body, (z_cur, p_cur), None, length=l_lf - 1)

    z_prop, p_prop = prior_exact_rotation(z_cur, p_cur, d_grid, precond, scale_override)
    psi_prop, g_prop = potential_and_grad_fn(z_prop)
    p_prop = p_prop + 0.5 * d_grid * apply_inv_sqrt_mass(g_prop, precond, scale_override)

    h_prop = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop, axis=(-1, -2)) - psi_prop
    log_acc = h0 - h_prop
    finite = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(z_prop), axis=(-1, -2))
    log_acc = jnp.where(finite, log_acc, -jnp.inf)
    acc_prob = jnp.exp(jnp.minimum(0.0, log_acc))

    u = jr.uniform(k_mh, shape=(zeta.shape[0],), dtype=jnp.float64)
    accepted = u < acc_prob
    mask = accepted[:, None, None]
    zeta_new = jnp.where(mask, z_prop, zeta)
    # Horowitz (1991) GHMC detailed balance: flip momentum on rejection
    p_new = jnp.where(mask, p_prop, -p0)
    return zeta_new, p_new, acc_prob, accepted


# ---------------------------------------------------------------------------
# Strictly Q_z-Invariant Red-Black Subspace Mode-Hopping Moves (Unique to EFP)
# ---------------------------------------------------------------------------


def _subspace_project(zeta: jnp.ndarray, Q_sub: jnp.ndarray, K: int) -> jnp.ndarray:
    """Project (B, M, M) onto r_hop-dim subspace Q_sub (K^2, r_hop) -> (B, r_hop)."""
    B = zeta.shape[0]
    return zeta[:, :K, :K].reshape((B, K * K)) @ Q_sub


def _subspace_replace(
    zeta: jnp.ndarray,
    alpha_old: jnp.ndarray,
    alpha_new: jnp.ndarray,
    Q_sub: jnp.ndarray,
    K: int,
) -> jnp.ndarray:
    """Replace only the Q_sub projection of zeta (leaving orthogonal complement untouched)."""
    B = zeta.shape[0]
    delta_low = ((alpha_new - alpha_old) @ Q_sub.T).reshape((B, K, K))
    return zeta.at[:, :K, :K].add(delta_low)


def subspace_ensemble_hop_step(
    zeta: jnp.ndarray,            # (N, M, M), N >= 4
    potential_only_fn: Callable[[jnp.ndarray], jnp.ndarray],
    precond: SubspacePrecond,
    key: jax.Array,
    r_hop: int = 32,
    imh_scale: float = 1.0,
    scale_override: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact Q_z^{otimes N}-invariant red-black Subspace Ensemble-IMH + Subspace DE-MC move.

    Because EFP's N particles target the independent product Q_{z_t}^{otimes N} given z_t,
    partitioning particles into disjoint halves A and B and updating A | B then B | A
    satisfies exact detailed balance for Q_{z_t}^{otimes N} with ZERO gradients:
      1. Subspace Ensemble-IMH (SKDIM): proposes alpha' ~ (1/|B|) sum_{q in B} N(alpha_q, diag(v))
         on the top r_hop data-informed modes (v_j = imh_scale^2 / (1 + c*d_j)) with exact
         Gaussian-mixture MH ratio. Instantly rescues dead flat-tail prior particles and
         teleports across separated respiratory phase modes.
      2. Subspace DE-MC (gamma = 1.0): proposes alpha' = alpha + (alpha_{q1} - alpha_{q2})
         for distinct q1 != q2 in B on the top r_hop modes (exact symmetric MH ratio).
    High-frequency orthogonal modes are untouched, keeping acceptance 100% mesh-invariant
    as M = 64 -> 512!
    """
    N = zeta.shape[0]
    if N < 4:
        return zeta, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)

    K = precond.K
    r = min(int(r_hop), int(precond.Q.shape[1]))
    Q_sub = precond.Q[:, :r]  # (K^2, r) orthonormal
    scale = precond.scale if scale_override is None else scale_override
    # Exact within-mode proposal variance v_j = imh_scale^2 / (1 + c * d_j)
    v_diag = (imh_scale * imh_scale) / (1.0 + scale * precond.eigvals[:r])  # (r,)
    inv_v = 1.0 / v_diag

    half = N // 2
    idx_A = jnp.arange(0, half)
    idx_B = jnp.arange(half, N)

    def _log_mix_g(alpha_eval: jnp.ndarray, alpha_ref: jnp.ndarray) -> jnp.ndarray:
        """Exact log mixture density (up to shared norm const) of alpha_eval (B1, r) under ref (B2, r)."""
        diff = alpha_eval[:, None, :] - alpha_ref[None, :, :]  # (B1, B2, r)
        quad = -0.5 * jnp.sum((diff * diff) * inv_v[None, None, :], axis=-1)  # (B1, B2)
        return jax.scipy.special.logsumexp(quad, axis=-1) - math.log(float(alpha_ref.shape[0]))

    def _update_half_imh(z_act: jnp.ndarray, z_ref: jnp.ndarray, k_h: jax.Array):
        k_q, k_eps, k_u = jr.split(k_h, 3)
        n_act = z_act.shape[0]
        n_ref = z_ref.shape[0]
        a_act = _subspace_project(z_act, Q_sub, K)  # (n_act, r)
        a_ref = _subspace_project(z_ref, Q_sub, K)  # (n_ref, r)

        q_idx = jr.randint(k_q, shape=(n_act,), minval=0, maxval=n_ref)
        a_prop = a_ref[q_idx] + jr.normal(k_eps, shape=(n_act, r), dtype=jnp.float64) * jnp.sqrt(v_diag)[None, :]
        z_prop = _subspace_replace(z_act, a_act, a_prop, Q_sub, K)

        psi_cur = potential_only_fn(z_act)
        psi_prop = potential_only_fn(z_prop)
        # Note: ||z_perp||^2 cancels identically; only ||a||^2 changes in prior -0.5*||z||^2!
        logq_cur = psi_cur - 0.5 * jnp.sum(a_act * a_act, axis=-1)
        logq_prop = psi_prop - 0.5 * jnp.sum(a_prop * a_prop, axis=-1)

        logg_cur = _log_mix_g(a_act, a_ref)
        logg_prop = _log_mix_g(a_prop, a_ref)
        log_acc = (logq_prop - logg_prop) - (logq_cur - logg_cur)
        log_acc = jnp.where(jnp.isfinite(log_acc), log_acc, -jnp.inf)
        acc_p = jnp.exp(jnp.minimum(0.0, log_acc))
        acc = jr.uniform(k_u, shape=(n_act,), dtype=jnp.float64) < acc_p
        return jnp.where(acc[:, None, None], z_prop, z_act), jnp.mean(acc_p)

    def _update_half_demc(z_act: jnp.ndarray, z_ref: jnp.ndarray, k_h: jax.Array):
        k_q1, k_q2, k_u = jr.split(k_h, 3)
        n_act = z_act.shape[0]
        n_ref = z_ref.shape[0]
        a_act = _subspace_project(z_act, Q_sub, K)
        a_ref = _subspace_project(z_ref, Q_sub, K)

        # Draw distinct pairs (q1, q2) in ref: q1 uniform, q2 = (q1 + 1 + rand(n_ref-1)) % n_ref
        q1 = jr.randint(k_q1, shape=(n_act,), minval=0, maxval=n_ref)
        off = jr.randint(k_q2, shape=(n_act,), minval=1, maxval=max(2, n_ref))
        q2 = (q1 + off) % n_ref
        a_prop = a_act + (a_ref[q1] - a_ref[q2])
        z_prop = _subspace_replace(z_act, a_act, a_prop, Q_sub, K)

        psi_cur = potential_only_fn(z_act)
        psi_prop = potential_only_fn(z_prop)
        logq_cur = psi_cur - 0.5 * jnp.sum(a_act * a_act, axis=-1)
        logq_prop = psi_prop - 0.5 * jnp.sum(a_prop * a_prop, axis=-1)
        log_acc = logq_prop - logq_cur
        log_acc = jnp.where(jnp.isfinite(log_acc), log_acc, -jnp.inf)
        acc_p = jnp.exp(jnp.minimum(0.0, log_acc))
        acc = jr.uniform(k_u, shape=(n_act,), dtype=jnp.float64) < acc_p
        return jnp.where(acc[:, None, None], z_prop, z_act), jnp.mean(acc_p)

    k1, k2, k3, k4 = jr.split(key, 4)
    # 1. Subspace Ensemble-IMH (A | B then B | A)
    zA, acc_imh_A = _update_half_imh(zeta[idx_A], zeta[idx_B], k1)
    zeta = zeta.at[idx_A].set(zA)
    zB, acc_imh_B = _update_half_imh(zeta[idx_B], zeta[idx_A], k2)
    zeta = zeta.at[idx_B].set(zB)

    # 2. Subspace DE-MC mode-hop (A | B then B | A)
    zA2, acc_de_A = _update_half_demc(zeta[idx_A], zeta[idx_B], k3)
    zeta = zeta.at[idx_A].set(zA2)
    zB2, acc_de_B = _update_half_demc(zeta[idx_B], zeta[idx_A], k4)
    zeta = zeta.at[idx_B].set(zB2)

    return zeta, 0.5 * (acc_imh_A + acc_imh_B), 0.5 * (acc_de_A + acc_de_B)


# ---------------------------------------------------------------------------
# Hoffman-Gelman Dual Averaging for Step Size
# ---------------------------------------------------------------------------


class DualAvgState(NamedTuple):
    log_eps: jnp.ndarray
    log_eps_bar: jnp.ndarray
    H_bar: jnp.ndarray
    mu: jnp.ndarray
    t: jnp.ndarray


def init_dual_avg(eps0: float) -> DualAvgState:
    le = jnp.asarray(math.log(eps0), dtype=jnp.float64)
    return DualAvgState(
        log_eps=le,
        log_eps_bar=le,
        H_bar=jnp.asarray(0.0, dtype=jnp.float64),
        mu=jnp.asarray(math.log(10.0 * eps0), dtype=jnp.float64),
        t=jnp.asarray(0, dtype=jnp.int64),
    )


def update_dual_avg(
    state: DualAvgState,
    accept_stat: jnp.ndarray,
    target_accept: float = 0.65,
    gamma: float = 0.05,
    t0: float = 10.0,
    kappa: float = 0.75,
    log_eps_min: float = math.log(1e-5),
    log_eps_max: float = math.log(2.5),
) -> DualAvgState:
    t = state.t + 1
    w = 1.0 / (t.astype(jnp.float64) + t0)
    H_bar = (1.0 - w) * state.H_bar + w * (target_accept - accept_stat)
    log_eps = jnp.clip(
        state.mu - (jnp.sqrt(t.astype(jnp.float64)) / gamma) * H_bar,
        log_eps_min,
        log_eps_max,
    )
    m = t.astype(jnp.float64) ** (-kappa)
    log_eps_bar = m * log_eps + (1.0 - m) * state.log_eps_bar
    return DualAvgState(log_eps=log_eps, log_eps_bar=log_eps_bar, H_bar=H_bar, mu=state.mu, t=t)


# ---------------------------------------------------------------------------
# Bayes & Tempered-Bayes Solver (inf-GHMC)
# ---------------------------------------------------------------------------


@dataclass
class BayesResult:
    name: str
    lam_scale: float
    f_val_draws: np.ndarray    # (M_draw, J_val)
    f_test_draws: np.ndarray   # (M_draw, J_test)
    sigma_draws: np.ndarray    # (M_draw,)
    zeta_draws: np.ndarray     # (K_save, M, M) for Bayes-start two-start check
    delta_frozen: float
    accept_tail: float
    rhat_logp: float
    wall_time: float
    grad_evals: int


def compute_split_rhat(chains_1d: np.ndarray) -> float:
    """Split-Rhat on array of shape (n_chains, n_samples)."""
    C, S = chains_1d.shape
    half = S // 2
    if half < 2 or C < 1:
        return float("nan")
    split = np.concatenate([chains_1d[:, :half], chains_1d[:, half : 2 * half]], axis=0)
    m, n = split.shape
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n * np.var(chain_means, ddof=1))
    if W <= 0.0:
        return 1.0
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


def run_bayes_inf_ghmc(
    model: TomographyModel,
    precond: SubspacePrecond,
    lam_scale: float = 1.0,
    n_chains: int = 8,
    n_warmup: int = 4000,
    n_keep: int = 6000,
    m_draw: int = 512,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    seed: int = 0,
    name: str = "Bayes",
) -> BayesResult:
    """Run Bayes (lam_scale=1.0) or Tempered-Bayes via preconditioned inf-GHMC."""
    t0 = time.perf_counter()
    pc = precond.with_scale(lam_scale)
    M = model.M

    key = jr.PRNGKey(seed)
    k_init, k_p, k_warm, k_keep = jr.split(key, 4)
    # Start near MAP + prior-scaled jitter across chains
    zeta0 = pc.zeta_map[None, :, :] + 0.1 * apply_inv_sqrt_mass(
        jr.normal(k_init, shape=(n_chains, M, M), dtype=jnp.float64), pc
    )
    p0 = jr.normal(k_p, shape=(n_chains, M, M), dtype=jnp.float64)

    dyn = model.dyn
    n_adapt = max(1, n_warmup // 2)
    da0 = init_dual_avg(0.35)

    @jax.jit
    def _run_warmup(z_init, p_init, da_init, key_w, d, pc_in):
        m = model.rebind(d)
        _pg = lambda zb: m.bayes_potential_and_grad(zb, lam_scale=lam_scale)

        def _body(carry, idx):
            zc, pc_m, da, k = carry
            k, ks = jr.split(k)
            eps = jnp.where(idx < n_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))
            zn, pn, acc_p, _ = inf_ghmc_step_batched(
                zc, pc_m, _pg, eps, pc_in, ks, l_lf=l_lf, gamma_mom=gamma_mom
            )
            da_new = update_dual_avg(da, jnp.mean(acc_p), target_accept=0.65)
            da = jax.tree.map(lambda a, b: jnp.where(idx < n_adapt, a, b), da_new, da)
            return (zn, pn, da, k), acc_p

        (zf, pf, daf, _), _ = jax.lax.scan(
            _body, (z_init, p_init, da_init, key_w), jnp.arange(n_warmup)
        )
        return zf, pf, jnp.exp(daf.log_eps_bar)

    z_w, p_w, delta_frozen = _run_warmup(zeta0, p0, da0, k_warm, dyn, pc)
    delta_frozen_f = float(delta_frozen)

    # Retained draws: thin uniformly to get m_draw total across n_chains
    n_snaps = max(1, m_draw // n_chains)
    stride = max(1, n_keep // n_snaps)
    n_actual_keep = n_snaps * stride

    @jax.jit
    def _run_keep(z_init, p_init, delta_val, key_k, d, pc_in):
        m = model.rebind(d)
        _pg = lambda zb: m.bayes_potential_and_grad(zb, lam_scale=lam_scale)

        def _chunk(carry, _):
            zc, pc_m, k = carry

            def _inner(ic, _):
                zi, pi, ki = ic
                ki, ks = jr.split(ki)
                zn, pn, acc_p, _ = inf_ghmc_step_batched(
                    zi, pi, _pg, delta_val, pc_in, ks, l_lf=l_lf, gamma_mom=gamma_mom
                )
                return (zn, pn, ki), jnp.mean(acc_p)

            (zf, pf, kf), accs = jax.lax.scan(_inner, (zc, pc_m, k), None, length=stride)
            psi_f, _ = _pg(zf)
            logp = psi_f - 0.5 * jnp.sum(zf * zf, axis=(-1, -2))
            f_val = m.forward_from_zeta(zf, split="val")
            f_test = m.forward_from_zeta(zf, split="test")
            return (zf, pf, kf), (f_val, f_test, logp, jnp.mean(accs), zf)

        _, (fv, ft, lp, accs, zs) = jax.lax.scan(_chunk, (z_init, p_init, key_k), None, length=n_snaps)
        return fv, ft, lp, accs, zs

    fv, ft, lp, accs, zs = _run_keep(z_w, p_w, delta_frozen, k_keep, dyn, pc)
    fv.block_until_ready()
    wall = time.perf_counter() - t0

    fv_np = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))[:m_draw]
    ft_np = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))[:m_draw]
    lp_np = np.asarray(lp, dtype=np.float64).T  # (n_chains, n_snaps)
    zs_np = np.asarray(zs, dtype=np.float64).reshape((-1, M, M))
    # Keep 64 evenly spaced draws for Bayes-init two-start check
    save_idx = np.linspace(0, len(zs_np) - 1, min(64, len(zs_np))).astype(int)

    return BayesResult(
        name=name,
        lam_scale=float(lam_scale),
        f_val_draws=fv_np,
        f_test_draws=ft_np,
        sigma_draws=np.full(len(ft_np), model.sigma, dtype=np.float64),
        zeta_draws=zs_np[save_idx],
        delta_frozen=delta_frozen_f,
        accept_tail=float(jnp.mean(accs)),
        rhat_logp=compute_split_rhat(lp_np),
        wall_time=wall,
        grad_evals=int(n_chains * (n_warmup + n_actual_keep) * (l_lf + 1)),
    )


def run_bayes_learn_sigma(
    model: TomographyModel,
    precond: SubspacePrecond,
    n_chains: int = 8,
    n_warmup: int = 4000,
    n_keep: int = 6000,
    m_draw: int = 512,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    seed: int = 0,
    name: str = "Bayes-LearnSigma",
) -> BayesResult:
    """Bayes jointly inferring (zeta, log sigma_eps) under log sigma_eps ~ N(log sigma, 1^2).

    Exact Gibbs-MH alternation:
      1. Preconditioned inf-GHMC on zeta | sigma_eps (exact detailed balance).
      2. Exact 1D Metropolis-Hastings on log sigma_eps | zeta (since SSE is a scalar).
    """
    t0 = time.perf_counter()
    M = model.M
    n_obs = float(model.n_train)
    log_sig0 = math.log(model.sigma)

    key = jr.PRNGKey(seed)
    k_init, k_p, k_warm, k_keep = jr.split(key, 4)
    zeta0 = precond.zeta_map[None, :, :] + 0.1 * apply_inv_sqrt_mass(
        jr.normal(k_init, shape=(n_chains, M, M), dtype=jnp.float64), precond
    )
    p0 = jr.normal(k_p, shape=(n_chains, M, M), dtype=jnp.float64)
    log_sig_init = jnp.full((n_chains,), log_sig0, dtype=jnp.float64)

    def _one_gibbs_step(m, pc_in, zc, pc_m, log_sig, eps_z, key_s):
        k_z, k_s1, k_s2 = jr.split(key_s, 3)
        sig_cur = jnp.exp(log_sig)  # (C,)

        def _pot_grad_ls(z_b):
            theta = m.zeta_to_theta(z_b)
            F = m.forward_from_theta(theta, split="train")  # (C, J)
            diff = m.y_train[None, :, :] - F[:, None, :]  # (C, S, J)
            inv_s2 = 1.0 / (sig_cur * sig_cur)  # (C,)
            psi = -0.5 * inv_s2 * jnp.sum(diff * diff, axis=(-1, -2))
            dpsi_dF = inv_s2[:, None] * jnp.sum(diff, axis=-2)
            gz = m.pullback_F_grad_to_zeta(theta, F, dpsi_dF)
            return psi, gz

        zn, pn, acc_p, _ = inf_ghmc_step_batched(
            zc, pc_m, _pot_grad_ls, eps_z, pc_in, k_z, l_lf=l_lf, gamma_mom=gamma_mom
        )

        F_new = m.forward_from_zeta(zn, split="train")
        sse = jnp.sum((m.y_train[None, :, :] - F_new[:, None, :]) ** 2, axis=(-1, -2))

        def _logp_ls(ls):
            s2 = jnp.exp(2.0 * ls)
            return -n_obs * ls - 0.5 * sse / s2 - 0.5 * ((ls - log_sig0) ** 2)

        def _mh_sig(carry, _):
            ls_c, ks = carry
            ks, kp, ku = jr.split(ks, 3)
            ls_p = ls_c + 0.05 * jr.normal(kp, shape=ls_c.shape, dtype=jnp.float64)
            la = _logp_ls(ls_p) - _logp_ls(ls_c)
            acc = jnp.log(jr.uniform(ku, shape=ls_c.shape, dtype=jnp.float64)) < la
            return (jnp.where(acc, ls_p, ls_c), ks), None

        (log_sig_new, _), _ = jax.lax.scan(_mh_sig, (log_sig, k_s1), None, length=5)
        return zn, pn, log_sig_new, acc_p, sse

    dyn = model.dyn
    n_adapt = max(1, n_warmup // 2)
    da0 = init_dual_avg(0.35)

    @jax.jit
    def _run_warmup(z_init, p_init, ls_init, da_init, kw, d, pc_in):
        m = model.rebind(d)

        def _body(carry, idx):
            zc, pm, ls, da, k = carry
            k, ks = jr.split(k)
            eps = jnp.where(idx < n_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))
            zn, pn, ls_n, acc_p, _ = _one_gibbs_step(m, pc_in, zc, pm, ls, eps, ks)
            da_new = update_dual_avg(da, jnp.mean(acc_p), target_accept=0.65)
            da = jax.tree.map(lambda a, b: jnp.where(idx < n_adapt, a, b), da_new, da)
            return (zn, pn, ls_n, da, k), None

        (zf, pf, lsf, daf, _), _ = jax.lax.scan(
            _body, (z_init, p_init, ls_init, da_init, kw), jnp.arange(n_warmup)
        )
        return zf, pf, lsf, jnp.exp(daf.log_eps_bar)

    z_w, p_w, ls_w, delta_frozen = _run_warmup(zeta0, p0, log_sig_init, da0, k_warm, dyn, precond)

    n_snaps = max(1, m_draw // n_chains)
    stride = max(1, n_keep // n_snaps)
    n_actual_keep = n_snaps * stride

    @jax.jit
    def _run_keep(z_init, p_init, ls_init, delta_val, kk, d, pc_in):
        m = model.rebind(d)

        def _chunk(carry, _):
            zc, pm, ls, k = carry

            def _inner(ic, _):
                zi, pi, lsi, ki = ic
                ki, ks = jr.split(ki)
                zn, pn, lsn, acc_p, sse = _one_gibbs_step(m, pc_in, zi, pi, lsi, delta_val, ks)
                return (zn, pn, lsn, ki), (jnp.mean(acc_p), sse)

            (zf, pf, lsf, kf), (accs, sses) = jax.lax.scan(
                _inner, (zc, pm, ls, k), None, length=stride
            )
            sig_f = jnp.exp(lsf)
            logp = (
                -n_obs * lsf
                - 0.5 * sses[-1] / (sig_f * sig_f)
                - 0.5 * jnp.sum(zf * zf, axis=(-1, -2))
                - 0.5 * ((lsf - log_sig0) ** 2)
            )
            f_val = m.forward_from_zeta(zf, split="val")
            f_test = m.forward_from_zeta(zf, split="test")
            return (zf, pf, lsf, kf), (f_val, f_test, sig_f, logp, jnp.mean(accs))

        _, (fv, ft, sigs, lp, accs) = jax.lax.scan(
            _chunk, (z_init, p_init, ls_init, kk), None, length=n_snaps
        )
        return fv, ft, sigs, lp, accs

    fv, ft, sigs, lp, accs = _run_keep(z_w, p_w, ls_w, delta_frozen, k_keep, dyn, precond)
    fv.block_until_ready()
    wall = time.perf_counter() - t0

    fv_np = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))[:m_draw]
    ft_np = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))[:m_draw]
    sig_np = np.asarray(sigs, dtype=np.float64).reshape((-1,))[:m_draw]
    lp_np = np.asarray(lp, dtype=np.float64).T

    return BayesResult(
        name=name,
        lam_scale=1.0,
        f_val_draws=fv_np,
        f_test_draws=ft_np,
        sigma_draws=sig_np,
        zeta_draws=np.empty((0, M, M), dtype=np.float64),
        delta_frozen=float(delta_frozen),
        accept_tail=float(jnp.mean(accs)),
        rhat_logp=compute_split_rhat(lp_np),
        wall_time=wall,
        grad_evals=int(n_chains * (n_warmup + n_actual_keep) * (l_lf + 1)),
    )


# ---------------------------------------------------------------------------
# EFP-GHMC Solver (Algorithm 1 with Preconditioned Exact-Prior-Split inf-GHMC)
# ---------------------------------------------------------------------------


@dataclass
class EFPResult:
    name: str
    N: int
    T: int
    lam: float
    gain_c: float
    gain_beta: float
    init_mode: str
    z_bar: np.ndarray          # (S_tr, J_tr) dimensionless normalized dual coord
    z_final: np.ndarray        # (S_tr, J_tr)
    bank_final: np.ndarray     # (N, M, M) final particles for Cloud-Chains
    f_val_draws: np.ndarray    # (M_draw, J_val) from cloud_last_third
    f_test_draws: np.ndarray   # (M_draw, J_test) from cloud_last_third
    sigma_draws: np.ndarray    # (M_draw,)
    delta_frozen: float
    accept_tail: float
    min_z_bar: float
    n_floored_z_bar: int
    wall_time: float
    grad_evals: int
    hop_imh_acc: float = 0.0
    hop_demc_acc: float = 0.0


def init_z0_from_prior(
    model: TomographyModel,
    key: jax.Array,
    n_prior_draws: int = 64,
) -> jnp.ndarray:
    """Compute dimensionless z0 = mean_{k=1..64} phi_tilde(L_M zeta_k) from prior."""
    z_pr = jr.normal(key, shape=(n_prior_draws, model.M, model.M), dtype=jnp.float64)
    F_pr = model.forward_from_zeta(z_pr, split="train")
    phi_pr = model.normalized_phi_from_F(F_pr)
    return jnp.mean(phi_pr, axis=0)


def run_efp_ghmc(
    model: TomographyModel,
    precond: SubspacePrecond,
    N: int = 32,
    T: int = 20000,
    lam: Optional[float] = None,
    gain_c: float = 2.0,
    gain_beta: float = 1.0,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    n_inner: int = 1,
    step_jitter: float = 0.0,
    post_ramp_adapt: bool = False,
    hop_every: int = 0,
    r_hop: int = 48,
    r_hop_wide: Optional[int] = None,
    imh_scale: float = 1.0,
    m_draw: int = 512,
    init_mode: Literal["prior", "bayes"] = "prior",
    bayes_init_zetas: Optional[np.ndarray] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> EFPResult:
    """Run Algorithm 1 (`EFP-GHMC`) in strict float64 with exact-prior-split inf-GHMC.

    Supports `n_inner >= 1` inner inf-GHMC transitions per outer dual update (with
    Rao-Blackwellized inner-chain averaging of normalized features phi_tilde to slash
    Markovian SA bias and gradient variance), optional trajectory step jitter, and
    optional `post_ramp_adapt=True` (resets dual averaging after the lambda ramp so
    step size freezes at stationary acceptance ~0.65).
    """
    t0 = time.perf_counter()
    if lam is None:
        lam = float(model.n_train)
    lam_ratio = float(lam) / float(model.n_train)
    pc = precond.with_scale(lam_ratio)
    M = model.M
    n_in = max(1, int(n_inner))
    use_hop = (hop_every > 0) and (N >= 4)
    r_max = int(pc.Q.shape[1])
    r_narrow = min(int(r_hop), r_max)
    r_wide = min(r_max if r_hop_wide is None else int(r_hop_wide), r_max)

    key = jr.PRNGKey(seed)
    k_z0, k_init, k_p, k_run = jr.split(key, 4)
    z0_prior = init_z0_from_prior(model, k_z0, n_prior_draws=64)

    if init_mode == "prior":
        zeta0 = jr.normal(k_init, shape=(N, M, M), dtype=jnp.float64)
        z0 = z0_prior
    elif init_mode == "bayes":
        if bayes_init_zetas is None or len(bayes_init_zetas) == 0:
            raise ValueError("bayes_init_zetas must be provided when init_mode='bayes'")
        idx = np.arange(N) % len(bayes_init_zetas)
        zeta0 = jnp.asarray(bayes_init_zetas[idx], dtype=jnp.float64)
        # Sgr A* Fix A: 50/50 interior mixture of Bayes + Prior draws for z0 to avoid 1e-6 cliff
        F_b = model.forward_from_zeta(jnp.asarray(bayes_init_zetas, dtype=jnp.float64), split="train")
        z0_bayes = jnp.mean(model.normalized_phi_from_F(F_b), axis=0)
        z0 = 0.5 * z0_bayes + 0.5 * z0_prior
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    p0 = jr.normal(k_p, shape=(N, M, M), dtype=jnp.float64)
    da0 = init_dual_avg(0.35)

    t_ramp = max(1, int(0.10 * T))
    t_adapt = max(1, int(0.40 * T)) if post_ramp_adapt else max(1, int(0.20 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start

    # Subsample snapshots uniformly across last third so total draws >= m_draw
    n_snaps = max(1, (m_draw + N - 1) // N)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    dyn = model.dyn

    def _step_one(m, pc_in, carry, t_idx):
        zc, pm, z_dual, da, k = carry
        k, ks, kh = jr.split(k, 3)
        frac = jnp.minimum(1.0, (t_idx.astype(jnp.float64) + 1.0) / float(t_ramp))
        lam_t = lam * (0.2 + 0.8 * frac)
        if post_ramp_adapt:
            # Reset dual averaging cleanly once lambda ramp finishes so transient never pollutes delta
            da_reset = DualAvgState(
                log_eps=da.log_eps,
                log_eps_bar=da.log_eps,
                H_bar=jnp.asarray(0.0, dtype=jnp.float64),
                mu=da.log_eps + math.log(10.0),
                t=jnp.asarray(0, dtype=jnp.int64),
            )
            da = jax.tree.map(lambda a, b: jnp.where(t_idx == t_ramp, a, b), da_reset, da)
        eps = jnp.where(t_idx < t_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))

        def _pot_grad(zb):
            psi, g, _ = m.efp_tilt_and_grad(zb, z_dual, lam_t, z_floor=z_floor)
            return psi, g

        if n_in == 1:
            zn, pn, acc_p, _ = inf_ghmc_step_batched(
                zc, pm, _pot_grad, eps, pc_in, ks, l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter
            )
            mean_acc = jnp.mean(acc_p)
            F_n = m.forward_from_zeta(zn, split="train")
            mu_hat = jnp.mean(m.normalized_phi_from_F(F_n), axis=0)
        else:
            def _inner_mcmc(ic, _):
                za, pa, ki, mu_acc, a_acc = ic
                ki, k_step = jr.split(ki)
                zb, pb, ap, _ = inf_ghmc_step_batched(
                    za, pa, _pot_grad, eps, pc_in, k_step, l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter
                )
                Fb = m.forward_from_zeta(zb, split="train")
                mb = jnp.mean(m.normalized_phi_from_F(Fb), axis=0)
                return (zb, pb, ki, mu_acc + mb, a_acc + jnp.mean(ap)), None

            mu0_acc = jnp.zeros_like(z_dual)
            (zn, pn, _, mu_tot, acc_tot), _ = jax.lax.scan(
                _inner_mcmc, (zc, pm, ks, mu0_acc, jnp.asarray(0.0, dtype=jnp.float64)), None, length=n_in
            )
            mu_hat = mu_tot / float(n_in)
            mean_acc = acc_tot / float(n_in)

        if use_hop:
            def _do_hop(operand):
                z_in, k_in, hop_num = operand
                pot_only = lambda zb: m.efp_tilt_only(zb, z_dual, lam_t, z_floor=z_floor)
                use_wide = (hop_num % 2) == 0
                return jax.lax.cond(
                    use_wide,
                    lambda op: subspace_ensemble_hop_step(
                        op[0], pot_only, pc_in, op[1], r_hop=r_wide, imh_scale=imh_scale
                    ),
                    lambda op: subspace_ensemble_hop_step(
                        op[0], pot_only, pc_in, op[1], r_hop=r_narrow, imh_scale=imh_scale
                    ),
                    (z_in, k_in),
                )

            def _no_hop(operand):
                z_in, _, _ = operand
                return z_in, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)

            do_it = ((t_idx + 1) % hop_every) == 0
            hop_num = (t_idx + 1) // hop_every
            zn, acc_imh, acc_de = jax.lax.cond(do_it, _do_hop, _no_hop, (zn, kh, hop_num))
            if n_in == 1:
                F_n = m.forward_from_zeta(zn, split="train")
                mu_hat = jnp.mean(m.normalized_phi_from_F(F_n), axis=0)
        else:
            acc_imh = jnp.asarray(0.0, dtype=jnp.float64)
            acc_de = jnp.asarray(0.0, dtype=jnp.float64)

        gamma_t = gain_c * ((t_idx.astype(jnp.float64) + gain_b) ** (-gain_beta))
        gamma_t = jnp.minimum(gamma_t, 1.0)
        z_dual_new = (1.0 - gamma_t) * z_dual + gamma_t * mu_hat

        da_new = update_dual_avg(da, mean_acc, target_accept=0.65)
        da = jax.tree.map(lambda a, b: jnp.where(t_idx < t_adapt, a, b), da_new, da)
        return (zn, pn, z_dual_new, da, k), (mean_acc, acc_imh, acc_de)

    @jax.jit
    def _run_prefix(zc, pm, z_dual, da, k, d, pc_in):
        m = model.rebind(d)
        (zf, pf, zdf, daf, kf), _ = jax.lax.scan(
            lambda c, t: _step_one(m, pc_in, c, t),
            (zc, pm, z_dual, da, k),
            jnp.arange(t_prefix, dtype=jnp.int64),
        )
        return zf, pf, zdf, daf, kf

    @jax.jit
    def _run_tail(zc, pm, z_dual, da, k, d, pc_in):
        m = model.rebind(d)

        def _chunk(carry, c_idx):
            zi, pi, zdi, dai, ki, z_sum = carry
            t_start = t_prefix + c_idx * tail_stride

            def _inner(ic, offset):
                z_a, p_a, zd_a, da_a, k_a, zs_a = ic
                t_now = t_start + offset
                (z_b, p_b, zd_b, da_b, k_b), (acc_m, a_imh, a_de) = _step_one(
                    m, pc_in, (z_a, p_a, zd_a, da_a, k_a), t_now
                )
                return (z_b, p_b, zd_b, da_b, k_b, zs_a + zd_b), (acc_m, a_imh, a_de)

            (zf, pf, zdf, daf, kf, z_sum_f), (accs, imhs, des) = jax.lax.scan(
                _inner,
                (zi, pi, zdi, dai, ki, z_sum),
                jnp.arange(tail_stride, dtype=jnp.int64),
            )
            f_val = m.forward_from_zeta(zf, split="val")
            f_test = m.forward_from_zeta(zf, split="test")
            return (zf, pf, zdf, daf, kf, z_sum_f), (
                f_val,
                f_test,
                jnp.mean(accs),
                jnp.sum(imhs),
                jnp.sum(des),
            )

        z_sum0 = jnp.zeros_like(z_dual)
        (zf, pf, zdf, daf, _, z_sum_tot), (fv, ft, accs, imh_sums, de_sums) = jax.lax.scan(
            _chunk,
            (zc, pm, z_dual, da, k, z_sum0),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        n_tail_steps = n_tail_chunks * tail_stride
        z_bar = z_sum_tot / float(n_tail_steps)
        n_hops = max(1.0, float(n_tail_steps // hop_every)) if use_hop else 1.0
        return (
            zf,
            zdf,
            z_bar,
            jnp.exp(daf.log_eps_bar),
            fv,
            ft,
            jnp.mean(accs),
            jnp.sum(imh_sums) / n_hops,
            jnp.sum(de_sums) / n_hops,
        )

    zp, pp, zdp, dap, kp = _run_prefix(zeta0, p0, z0, da0, k_run, dyn, pc)
    zf, zdf, z_bar, delta_frozen, fv, ft, acc_tail, acc_imh_t, acc_de_t = _run_tail(
        zp, pp, zdp, dap, kp, dyn, pc
    )
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    fv_all = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    z_final_np = np.asarray(zdf, dtype=np.float64)
    bank_np = np.asarray(zf, dtype=np.float64)

    return EFPResult(
        name=name or f"EFP-GHMC(N={N})",
        N=int(N),
        T=int(T),
        lam=float(lam),
        gain_c=float(gain_c),
        gain_beta=float(gain_beta),
        init_mode=init_mode,
        z_bar=z_bar_np,
        z_final=z_final_np,
        bank_final=bank_np,
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        delta_frozen=float(delta_frozen),
        accept_tail=float(acc_tail),
        min_z_bar=float(np.min(z_bar_np)),
        n_floored_z_bar=int(np.sum(z_bar_np < z_floor)),
        wall_time=wall,
        grad_evals=int(N * T * n_in * (l_lf + 1)),
        hop_imh_acc=float(acc_imh_t),
        hop_demc_acc=float(acc_de_t),
    )


def _adapt_pt_ladder_taus(taus: np.ndarray, mean_reject_rates: np.ndarray) -> np.ndarray:
    """Syed et al. (2022) monotone communication-barrier quantile update for tau_0=0..tau_{R-1}=1."""
    R = len(taus)
    rej = np.clip(mean_reject_rates, 1e-4, 1.0 - 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(rej)])
    total = float(cum[-1])
    if total <= 1e-8 or not np.isfinite(total):
        return taus
    targets = np.linspace(0.0, total, R)
    new_taus = np.interp(targets, cum, taus)
    new_taus[0] = 0.0
    new_taus[-1] = 1.0
    for i in range(1, R - 1):
        new_taus[i] = max(new_taus[i], new_taus[i - 1] + 1e-6)
    return new_taus


def run_pt_efp_ghmc(
    model: TomographyModel,
    precond: SubspacePrecond,
    n_cold: int = 8,
    n_rungs: int = 16,
    T: int = 15000,
    lam: Optional[float] = None,
    gain_c: float = 2.0,
    gain_beta: float = 1.0,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    n_inner: int = 1,
    step_jitter: float = 0.0,
    adapt_ladder: bool = False,
    n_ladder_rounds: int = 5,
    m_draw: int = 512,
    init_mode: Literal["prior", "bayes"] = "prior",
    bayes_init_zetas: Optional[np.ndarray] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> EFPResult:
    """Parallel-Tempered PrO-EFP (`PT-EFP`) in single-particle space Theta.

    Runs `n_cold` independent DEO-NRPT ladders of `n_rungs` temperatures
    (tau_0 = 0.0 exact i.i.d. prior regeneration -> tau_{R-1} = 1.0) targeting
    q_{z_t, tau}(zeta) proportional to exp(tau * psi_{z_t}(zeta)) P_0(zeta).
    When `adapt_ladder=True`, adapts the temperature ladder via Syed et al. (2022)
    communication-barrier rounds during the adaptation window and freezes it strictly
    for the rest of the run. Supports `n_inner >= 1` local inf-GHMC steps per swap
    to decorrelate energies and restore ballistic DEO round trips.
    """
    t0 = time.perf_counter()
    if lam is None:
        lam = float(model.n_train)
    lam_ratio = float(lam) / float(model.n_train)
    M = model.M
    R = int(n_rungs)
    L_lad = int(n_cold)
    n_in = max(1, int(n_inner))

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid**2.5
    taus_np[0] = 0.0
    taus_np[-1] = 1.0

    key = jr.PRNGKey(seed)
    k_z0, k_init, k_p, k_run = jr.split(key, 4)
    z0_prior = init_z0_from_prior(model, k_z0, n_prior_draws=64)

    zeta0 = jr.normal(k_init, shape=(L_lad, R, M, M), dtype=jnp.float64)
    if init_mode == "bayes":
        if bayes_init_zetas is None or len(bayes_init_zetas) == 0:
            raise ValueError("bayes_init_zetas must be provided when init_mode='bayes'")
        idx = np.arange(L_lad) % len(bayes_init_zetas)
        z_b_init = jnp.asarray(bayes_init_zetas[idx], dtype=jnp.float64)
        zeta0 = zeta0.at[:, R - 1].set(z_b_init)
        F_b = model.forward_from_zeta(jnp.asarray(bayes_init_zetas, dtype=jnp.float64), split="train")
        z0 = 0.5 * jnp.mean(model.normalized_phi_from_F(F_b), axis=0) + 0.5 * z0_prior
    else:
        z0 = z0_prior

    p0 = jr.normal(k_p, shape=(L_lad, R, M, M), dtype=jnp.float64)
    log_eps0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

    t_ramp = max(1, int(0.10 * T))
    t_adapt = max(1, int(0.40 * T)) if adapt_ladder else max(1, int(0.20 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start
    n_snaps = max(1, (m_draw + L_lad - 1) // L_lad)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    pair_idx = jnp.arange(R - 1)
    base_idx = jnp.broadcast_to(jnp.arange(R)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad)[:, None]

    dyn = model.dyn

    def _step_one(m, pc_in, taus_in, carry, t_idx):
        zeta_lr, p_lr, z_dual, log_eps_r, k = carry
        k, k_reg, k_hmc, k_sw = jr.split(k, 4)

        frac = jnp.minimum(1.0, (t_idx.astype(jnp.float64) + 1.0) / float(t_ramp))
        lam_t = lam * (0.2 + 0.8 * frac)
        eps_r = jnp.exp(log_eps_r)

        zeta_lr = zeta_lr.at[:, 0].set(jr.normal(k_reg, shape=(L_lad, M, M), dtype=jnp.float64))
        keys_r = jr.split(k_hmc, R)

        def _upd_rung(z_l, p_l, tau_r, d_r, kr):
            scale_r = tau_r * lam_ratio

            def _pot_r(zb):
                psi, g, _ = m.efp_tilt_and_grad(zb, z_dual, lam_t, z_floor=z_floor)
                return tau_r * psi, tau_r * g

            if n_in == 1:
                zn, pn, acc_p, _ = inf_ghmc_step_batched(
                    z_l, p_l, _pot_r, d_r, pc_in, kr,
                    l_lf=l_lf, gamma_mom=gamma_mom, scale_override=scale_r, step_jitter=step_jitter,
                )
                acc_m = jnp.mean(acc_p)
            else:
                def _inner_r(ic, _):
                    za, pa, ki, a_acc = ic
                    ki, ks = jr.split(ki)
                    zb, pb, ap, _ = inf_ghmc_step_batched(
                        za, pa, _pot_r, d_r, pc_in, ks,
                        l_lf=l_lf, gamma_mom=gamma_mom, scale_override=scale_r, step_jitter=step_jitter,
                    )
                    return (zb, pb, ki, a_acc + jnp.mean(ap)), None

                (zn, pn, _, a_tot), _ = jax.lax.scan(
                    _inner_r, (z_l, p_l, kr, jnp.asarray(0.0, dtype=jnp.float64)), None, length=n_in
                )
                acc_m = a_tot / float(n_in)

            is_zero = tau_r == 0.0
            zn = jnp.where(is_zero, z_l, zn)
            acc_out = jnp.where(is_zero, jnp.asarray(1.0, dtype=jnp.float64), acc_m)
            psi_base = m.efp_tilt_only(zn, z_dual, lam_t, z_floor=z_floor)
            return zn, pn, psi_base, acc_out

        zn_rl, pn_rl, psi_rl, acc_r = jax.vmap(_upd_rung)(
            jnp.swapaxes(zeta_lr, 0, 1), jnp.swapaxes(p_lr, 0, 1), taus_in, eps_r, keys_r
        )
        zeta_lr = jnp.swapaxes(zn_rl, 0, 1)
        p_lr = jnp.swapaxes(pn_rl, 0, 1)
        psi_lr = jnp.swapaxes(psi_rl, 0, 1)

        d_tau = taus_in[1:] - taus_in[:-1]
        parity = t_idx % 2
        log_alpha = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
        sw_prob = jnp.exp(jnp.minimum(0.0, log_alpha))
        active = (pair_idx % 2) == parity
        do_swap = (jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_prob) & active[None, :]
        left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
        right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
        perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))
        zeta_lr = zeta_lr[lad_rows, perm]
        p_lr = p_lr[lad_rows, perm]

        z_cold = zeta_lr[:, R - 1]
        F_cold = m.forward_from_zeta(z_cold, split="train")
        mu_hat = jnp.mean(m.normalized_phi_from_F(F_cold), axis=0)
        gamma_t = jnp.minimum(1.0, gain_c * ((t_idx.astype(jnp.float64) + gain_b) ** (-gain_beta)))
        z_dual_new = (1.0 - gamma_t) * z_dual + gamma_t * mu_hat

        eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, (t_idx - t_ramp).astype(jnp.float64)) / 25.0)
        le_cand = jnp.clip(log_eps_r + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
        log_eps_new = jnp.where(t_idx < t_adapt, le_cand, log_eps_r)
        mean_sw = jnp.sum(jnp.mean(sw_prob, axis=0) * active.astype(jnp.float64)) / jnp.maximum(
            jnp.sum(active.astype(jnp.float64)), 1.0
        )
        return (zeta_lr, p_lr, z_dual_new, log_eps_new, k), (acc_r[R - 1], mean_sw, jnp.mean(sw_prob, axis=0), active.astype(jnp.float64))

    @jax.jit
    def _run_segment(zc, pm, zd, le, k, t_start, n_steps_arr, taus_in, d, pc_in):
        m = model.rebind(d)
        (zf, pf, zdf, lef, kf), (_, _, sw_h, act_h) = jax.lax.scan(
            lambda c, off: _step_one(m, pc_in, taus_in, c, t_start + off),
            (zc, pm, zd, le, k),
            n_steps_arr,
        )
        sw_per_pair = jnp.sum(sw_h * act_h, axis=0) / jnp.maximum(jnp.sum(act_h, axis=0), 1.0)
        return zf, pf, zdf, lef, kf, sw_per_pair

    @jax.jit
    def _run_tail(zc, pm, zd, le, k, taus_in, d, pc_in):
        m = model.rebind(d)

        def _chunk(carry, c_idx):
            zi, pi, zdi, lei, ki, z_sum = carry
            t_start = t_prefix + c_idx * tail_stride

            def _inner(ic, off):
                za, pa, zda, lea, ka, zsa = ic
                (zb, pb, zdb, leb, kb), (acc_c, sw_m, _, _) = _step_one(
                    m, pc_in, taus_in, (za, pa, zda, lea, ka), t_start + off
                )
                return (zb, pb, zdb, leb, kb, zsa + zdb), (acc_c, sw_m)

            (zf, pf, zdf, lef, kf, zsf), (accs, sws) = jax.lax.scan(
                _inner,
                (zi, pi, zdi, lei, ki, z_sum),
                jnp.arange(tail_stride, dtype=jnp.int64),
            )
            z_cold_f = zf[:, R - 1]
            fv = m.forward_from_zeta(z_cold_f, split="val")
            ft = m.forward_from_zeta(z_cold_f, split="test")
            return (zf, pf, zdf, lef, kf, zsf), (fv, ft, jnp.mean(accs), jnp.mean(sws))

        z_sum0 = jnp.zeros_like(zd)
        (zf, _, zdf, lef, _, z_sum_tot), (fv, ft, accs, sws) = jax.lax.scan(
            _chunk,
            (zc, pm, zd, le, k, z_sum0),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        z_bar = z_sum_tot / float(n_tail_chunks * tail_stride)
        return zf[:, R - 1], zdf, z_bar, jnp.exp(lef[R - 1]), fv, ft, jnp.mean(accs), jnp.mean(sws)

    zp, pp, zdp, lep, kp = zeta0, p0, z0, log_eps0, k_run
    if adapt_ladder and t_adapt > t_ramp:
        # First run through t_ramp, then adapt ladder in n_ladder_rounds over [t_ramp, t_adapt], then run [t_adapt, t_prefix]
        zp, pp, zdp, lep, kp, _ = _run_segment(
            zp, pp, zdp, lep, kp, jnp.asarray(0, dtype=jnp.int64),
            jnp.arange(t_ramp, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64), dyn, precond,
        )
        adapt_len = t_adapt - t_ramp
        rd_steps = max(20, adapt_len // n_ladder_rounds)
        t_cur = t_ramp
        for rd in range(n_ladder_rounds):
            n_st = rd_steps if rd < n_ladder_rounds - 1 else (t_adapt - t_cur)
            if n_st <= 0:
                break
            zp, pp, zdp, lep, kp, sw_pair = _run_segment(
                zp, pp, zdp, lep, kp, jnp.asarray(t_cur, dtype=jnp.int64),
                jnp.arange(n_st, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64), dyn, precond,
            )
            t_cur += n_st
            if rd < n_ladder_rounds - 1:
                taus_np = _adapt_pt_ladder_taus(taus_np, 1.0 - np.asarray(sw_pair, dtype=np.float64))
        rem_prefix = t_prefix - t_cur
        if rem_prefix > 0:
            zp, pp, zdp, lep, kp, _ = _run_segment(
                zp, pp, zdp, lep, kp, jnp.asarray(t_cur, dtype=jnp.int64),
                jnp.arange(rem_prefix, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64), dyn, precond,
            )
    else:
        zp, pp, zdp, lep, kp, _ = _run_segment(
            zp, pp, zdp, lep, kp, jnp.asarray(0, dtype=jnp.int64),
            jnp.arange(t_prefix, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64), dyn, precond,
        )

    taus_frozen = jnp.asarray(taus_np, dtype=jnp.float64)
    bank_cold, zdf, z_bar, delta_frozen, fv, ft, acc_tail, mean_sw_tail = _run_tail(
        zp, pp, zdp, lep, kp, taus_frozen, dyn, precond
    )
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    fv_all = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    return EFPResult(
        name=name or f"PT-EFP(N={L_lad},R={R})",
        N=int(L_lad),
        T=int(T),
        lam=float(lam),
        gain_c=float(gain_c),
        gain_beta=float(gain_beta),
        init_mode=init_mode,
        z_bar=z_bar_np,
        z_final=np.asarray(zdf, dtype=np.float64),
        bank_final=np.asarray(bank_cold, dtype=np.float64),
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        delta_frozen=float(delta_frozen),
        accept_tail=float(acc_tail),
        min_z_bar=float(np.min(z_bar_np)),
        n_floored_z_bar=int(np.sum(z_bar_np < z_floor)),
        wall_time=wall,
        grad_evals=int(L_lad * (R - 1) * T * n_in * (l_lf + 1)),
        hop_imh_acc=float(mean_sw_tail),
        hop_demc_acc=0.0,
    )


# ---------------------------------------------------------------------------
# Product-Space MCMC Baselines (McLatchie et al., 2026)
# ---------------------------------------------------------------------------


@dataclass
class PSMCMCResult:
    name: str
    variant: str               # "joint_inf_ghmc", "gibbs_inf_ghmc", "joint_hmc_zeta", "joint_hmc_theta"
    N: int
    T: int
    lam: float
    z_bar: np.ndarray          # (S_tr, J_tr) exported mean normalized feature over last third
    bank_final: np.ndarray     # (N, M, M) final particles in whitened zeta coords
    f_val_draws: np.ndarray    # (M_draw, J_val)
    f_test_draws: np.ndarray   # (M_draw, J_test)
    sigma_draws: np.ndarray    # (M_draw,)
    delta_frozen: float
    accept_tail: float
    min_z_bar: float
    wall_time: float
    grad_evals: int


def _ps_joint_potential_and_grad(
    model: TomographyModel,
    zeta_bank: jnp.ndarray,    # (N, M, M)
    lam: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact log-space potential & gradient of Product-Space target Pi_{n,N}(zeta^{1:N}).

    Potential (excluding Gaussian prior -0.5 sum ||zeta^{(p)}||^2):
        Psi(zeta^{1:N}) = (N * lam / n) * sum_{s,j} log( (1/N) sum_{p=1}^N phi_tilde_{s,j}(zeta^{(p)}) )
    Uses exact logsumexp & softmax to eliminate underflow for all N >= 1.
    At N = 1, reduces identically to standard Bayes log-likelihood!
    """
    N = zeta_bank.shape[0]
    coeff = float(N) * (float(lam) / float(model.n_train))
    inv_s2 = 1.0 / (model.sigma * model.sigma)

    theta = model.zeta_to_theta(zeta_bank)              # (N, M, M)
    F = model.forward_from_theta(theta, split="train")  # (N, J)
    diff = model.y_train[None, :, :] - F[:, None, :]    # (N, S, J)
    log_phi = -0.5 * inv_s2 * (diff * diff)             # (N, S, J)

    lse = jax.scipy.special.logsumexp(log_phi, axis=0)  # (S, J)
    log_mu = lse - math.log(float(N))
    psi = coeff * jnp.sum(log_mu)

    # Exact softmax responsibilities w[p, s, j] = phi[p,s,j] / sum_q phi[q,s,j]
    w = jnp.exp(log_phi - lse[None, :, :])              # (N, S, J)
    dpsi_dF = (coeff * inv_s2) * jnp.sum(w * diff, axis=1)  # (N, J)
    grad_zeta = model.pullback_F_grad_to_zeta(theta, F, dpsi_dF)
    mu_hat = jnp.exp(log_mu)                            # (S, J)
    return psi, grad_zeta, mu_hat


def run_ps_mcmc_joint(
    model: TomographyModel,
    precond: SubspacePrecond,
    N: int = 8,
    T: int = 20000,
    lam: Optional[float] = None,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    target_accept: float = 0.70,
    post_ramp_adapt: bool = False,
    step_jitter: float = 0.0,
    m_draw: int = 512,
    use_exact_prior_split: bool = True,
    seed: int = 0,
    name: Optional[str] = None,
) -> PSMCMCResult:
    """Joint N-particle Product-Space MCMC targeting Pi_{n,N}(zeta^{1:N}).

    - use_exact_prior_split=True: Upgraded `PS-MCMC-Joint` using our preconditioned
      exact-prior-split inf-GHMC jointly on Theta^N (mesh-invariant in M, still
      O(N^{-1/4}) step-size scaling + O(lam/N) finite-N Jensen bias).
    - use_exact_prior_split=False: Vanilla `PS-MCMC-Joint-HMC-Whitened` using
      standard Euclidean leapfrog HMC on R^{N M^2} with identity mass (degrades
      as O((N M^2)^{-1/4}) with both mesh dimension M and particle count N).
    """
    t0 = time.perf_counter()
    if lam is None:
        lam = float(model.n_train)
    lam_ratio = float(lam) / float(model.n_train)
    pc = precond.with_scale(lam_ratio) if use_exact_prior_split else make_identity_precond(model.M)
    M = model.M
    n_in = 1

    key = jr.PRNGKey(seed)
    k_init, k_p, k_run = jr.split(key, 3)
    zeta0 = jr.normal(k_init, shape=(N, M, M), dtype=jnp.float64)
    p0 = jr.normal(k_p, shape=(N, M, M), dtype=jnp.float64)
    eps0 = 0.25 if use_exact_prior_split else min(0.05, 0.5 / ((N * M * M) ** 0.25))
    da0 = init_dual_avg(eps0)

    t_burn_reset = max(1, int(0.15 * T))
    t_adapt = max(1, int(0.45 * T)) if post_ramp_adapt else max(1, int(0.25 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start
    n_snaps = max(1, (m_draw + N - 1) // N)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    dyn = model.dyn

    def _joint_step_exact_split(m, pc_in, zc, pm, eps, ks):
        k_ref, k_mh = jr.split(ks)
        xi = jr.normal(k_ref, shape=pm.shape, dtype=jnp.float64)
        p_cur0 = gamma_mom * pm + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

        psi0, g0, mu0 = _ps_joint_potential_and_grad(m, zc, lam)
        h0 = 0.5 * jnp.sum(zc * zc + p_cur0 * p_cur0) - psi0

        z_c = zc
        p_c = p_cur0 + 0.5 * eps * apply_inv_sqrt_mass(g0, pc_in)

        def _mid(carry, _):
            za, pa = carry
            za, pa = prior_exact_rotation(za, pa, eps, pc_in)
            _, ga, _ = _ps_joint_potential_and_grad(m, za, lam)
            pa = pa + eps * apply_inv_sqrt_mass(ga, pc_in)
            return (za, pa), None

        if l_lf > 1:
            (z_c, p_c), _ = jax.lax.scan(_mid, (z_c, p_c), None, length=l_lf - 1)

        z_prop, p_prop = prior_exact_rotation(z_c, p_c, eps, pc_in)
        psi_p, g_p, mu_p = _ps_joint_potential_and_grad(m, z_prop, lam)
        p_prop = p_prop + 0.5 * eps * apply_inv_sqrt_mass(g_p, pc_in)

        h_p = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - psi_p
        log_acc = h0 - h_p
        finite = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(z_prop))
        log_acc = jnp.where(finite, log_acc, -jnp.inf)
        acc_prob = jnp.exp(jnp.minimum(0.0, log_acc))
        accepted = jr.uniform(k_mh, dtype=jnp.float64) < acc_prob
        zn = jnp.where(accepted, z_prop, zc)
        pn = jnp.where(accepted, p_prop, -p_cur0)
        mu_n = jnp.where(accepted, mu_p, mu0)
        return zn, pn, acc_prob, mu_n

    def _joint_step_euclidean_hmc(m, pc_in, zc, pm, eps, ks):
        """Standard Euclidean leapfrog HMC on R^{N M^2} (no exact prior split)."""
        k_ref, k_mh = jr.split(ks)
        p_cur0 = jr.normal(k_ref, shape=pm.shape, dtype=jnp.float64)
        psi0, g0, mu0 = _ps_joint_potential_and_grad(m, zc, lam)
        h0 = 0.5 * jnp.sum(zc * zc + p_cur0 * p_cur0) - psi0

        z_c = zc
        p_c = p_cur0 + 0.5 * eps * (g0 - zc)

        def _mid(carry, _):
            za, pa = carry
            za = za + eps * pa
            _, ga, _ = _ps_joint_potential_and_grad(m, za, lam)
            pa = pa + eps * (ga - za)
            return (za, pa), None

        if l_lf > 1:
            (z_c, p_c), _ = jax.lax.scan(_mid, (z_c, p_c), None, length=l_lf - 1)

        z_prop = z_c + eps * p_c
        psi_p, g_p, mu_p = _ps_joint_potential_and_grad(m, z_prop, lam)
        p_prop = p_c + 0.5 * eps * (g_p - z_prop)

        h_p = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - psi_p
        log_acc = h0 - h_p
        finite = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(z_prop))
        log_acc = jnp.where(finite, log_acc, -jnp.inf)
        acc_prob = jnp.exp(jnp.minimum(0.0, log_acc))
        accepted = jr.uniform(k_mh, dtype=jnp.float64) < acc_prob
        zn = jnp.where(accepted, z_prop, zc)
        pn = jnp.where(accepted, p_prop, -p_cur0)
        mu_n = jnp.where(accepted, mu_p, mu0)
        return zn, pn, acc_prob, mu_n

    step_kernel = _joint_step_exact_split if use_exact_prior_split else _joint_step_euclidean_hmc

    def _step_one(m, pc_in, carry, t_idx):
        zc, pm, da, k = carry
        k, ks, kj = jr.split(k, 3)
        if post_ramp_adapt:
            da_reset = DualAvgState(
                log_eps=da.log_eps,
                log_eps_bar=da.log_eps,
                H_bar=jnp.asarray(0.0, dtype=jnp.float64),
                mu=da.log_eps + math.log(10.0),
                t=jnp.asarray(0, dtype=jnp.int64),
            )
            da = jax.tree.map(lambda a, b: jnp.where(t_idx == t_burn_reset, a, b), da_reset, da)
        eps = jnp.where(t_idx < t_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))
        if step_jitter > 0.0:
            jf = jr.uniform(kj, minval=1.0 - float(step_jitter), maxval=1.0 + float(step_jitter), dtype=jnp.float64)
            eps_use = eps * jf
        else:
            eps_use = eps
        zn, pn, acc_p, mu_n = step_kernel(m, pc_in, zc, pm, eps_use, ks)
        da_new = update_dual_avg(da, acc_p, target_accept=target_accept)
        da = jax.tree.map(lambda a, b: jnp.where(t_idx < t_adapt, a, b), da_new, da)
        return (zn, pn, da, k), (acc_p, mu_n)

    @jax.jit
    def _run_prefix(zc, pm, da, k, d, pc_in):
        m = model.rebind(d)

        def _body(carry, t_idx):
            nc, _ = _step_one(m, pc_in, carry, t_idx)
            return nc, None

        (zf, pf, daf, kf), _ = jax.lax.scan(
            _body, (zc, pm, da, k), jnp.arange(t_prefix, dtype=jnp.int64)
        )
        return zf, pf, daf, kf

    @jax.jit
    def _run_tail(zc, pm, da, k, d, pc_in):
        m = model.rebind(d)

        def _chunk(carry, c_idx):
            zi, pi, dai, ki, mu_sum = carry
            t_start = t_prefix + c_idx * tail_stride

            def _inner(ic, offset):
                za, pa, daa, ka, msa = ic
                (zb, pb, dab, kb), (acc_p, mu_b) = _step_one(m, pc_in, (za, pa, daa, ka), t_start + offset)
                return (zb, pb, dab, kb, msa + mu_b), acc_p

            (zf, pf, daf, kf, msf), accs = jax.lax.scan(
                _inner,
                (zi, pi, dai, ki, mu_sum),
                jnp.arange(tail_stride, dtype=jnp.int64),
            )
            f_val = m.forward_from_zeta(zf, split="val")
            f_test = m.forward_from_zeta(zf, split="test")
            return (zf, pf, daf, kf, msf), (f_val, f_test, jnp.mean(accs))

        mu_sum0 = jnp.zeros((model.s_train, model.j_train), dtype=jnp.float64)
        (zf, _, daf, _, mu_tot), (fv, ft, accs) = jax.lax.scan(
            _chunk,
            (zc, pm, da, k, mu_sum0),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        z_bar = mu_tot / float(n_tail_chunks * tail_stride)
        return zf, z_bar, jnp.exp(daf.log_eps_bar), fv, ft, jnp.mean(accs)

    zp, pp, dap, kp = _run_prefix(zeta0, p0, da0, k_run, dyn, pc)
    zf, z_bar, delta_frozen, fv, ft, acc_tail = _run_tail(zp, pp, dap, kp, dyn, pc)
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    fv_all = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    variant = "joint_inf_ghmc" if use_exact_prior_split else "joint_hmc_zeta"
    default_name = f"PS-MCMC-Joint(N={N})" if use_exact_prior_split else f"PS-MCMC-Joint-HMC-Zeta(N={N})"

    return PSMCMCResult(
        name=name or default_name,
        variant=variant,
        N=int(N),
        T=int(T),
        lam=float(lam),
        z_bar=z_bar_np,
        bank_final=np.asarray(zf, dtype=np.float64),
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        delta_frozen=float(delta_frozen),
        accept_tail=float(acc_tail),
        min_z_bar=float(np.min(z_bar_np)),
        wall_time=wall,
        grad_evals=int(N * T * n_in * (l_lf + 1)),
    )


def run_ps_mcmc_gibbs(
    model: TomographyModel,
    precond: SubspacePrecond,
    N: int = 8,
    T: int = 20000,
    lam: Optional[float] = None,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    target_accept: float = 0.65,
    post_ramp_adapt: bool = False,
    step_jitter: float = 0.0,
    m_draw: int = 512,
    seed: int = 0,
    name: Optional[str] = None,
) -> PSMCMCResult:
    """Particle-in-Gibbs Product-Space MCMC targeting Pi_{n,N}(zeta^{1:N}).

    Sequentially updates each particle zeta^{(p)} | zeta^{(-p)} using our exact
    preconditioned exact-prior-split inf-GHMC kernel. Uses an exact O(n) prefix/suffix
    logaddexp scan to compute log_S_other = log sum_{q != p} phi_tilde^{(q)} with
    zero underflow, zero subtraction cancellation, and zero drift.
    """
    t0 = time.perf_counter()
    if lam is None:
        lam = float(model.n_train)
    lam_ratio = float(lam) / float(model.n_train)
    coeff = float(N) * lam_ratio
    inv_s2 = 1.0 / (model.sigma * model.sigma)
    pc = precond.with_scale(lam_ratio)
    M = model.M
    n_in = 1

    key = jr.PRNGKey(seed)
    k_init, k_p, k_run = jr.split(key, 3)
    zeta0 = jr.normal(k_init, shape=(N, M, M), dtype=jnp.float64)
    p0 = jr.normal(k_p, shape=(N, M, M), dtype=jnp.float64)
    da0 = init_dual_avg(0.35)

    F0 = model.forward_from_zeta(zeta0, split="train")
    log_phi0 = model.log_normalized_phi_from_F(F0)  # (N, S, J)

    t_burn_reset = max(1, int(0.15 * T))
    t_adapt = max(1, int(0.45 * T)) if post_ramp_adapt else max(1, int(0.25 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start
    n_snaps = max(1, (m_draw + N - 1) // N)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    dyn = model.dyn

    def _cond_pot_and_grad(m, zeta_single: jnp.ndarray, log_S_other: jnp.ndarray):
        """Exact single-particle conditional log Pi_{n,N}(zeta | zeta^{(-p)}) (excl. prior)."""
        theta = m.zeta_to_theta(zeta_single)
        F = m.forward_from_theta(theta, split="train")  # (J,)
        diff = m.y_train - F[None, :]                   # (S, J)
        lp = -0.5 * inv_s2 * (diff * diff)              # (S, J)
        log_denom = jnp.logaddexp(log_S_other, lp)      # (S, J)
        psi = coeff * jnp.sum(log_denom)
        w = jnp.exp(lp - log_denom)
        dpsi_dF = (coeff * inv_s2) * jnp.sum(w * diff, axis=0)  # (J,)
        gz = m.pullback_F_grad_to_zeta(theta, F, dpsi_dF)
        return psi, gz, lp

    def _single_inf_ghmc(m, pc_in, z_s, p_s, log_S_other, lp_cur, eps, ks):
        k_ref, k_mh = jr.split(ks)
        xi = jr.normal(k_ref, shape=p_s.shape, dtype=jnp.float64)
        p_cur0 = gamma_mom * p_s + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

        psi0, g0, _ = _cond_pot_and_grad(m, z_s, log_S_other)
        h0 = 0.5 * jnp.sum(z_s * z_s + p_cur0 * p_cur0) - psi0

        zc = z_s
        pc_m = p_cur0 + 0.5 * eps * apply_inv_sqrt_mass(g0, pc_in)

        def _mid(carry, _):
            za, pa = carry
            za, pa = prior_exact_rotation(za, pa, eps, pc_in)
            _, ga, _ = _cond_pot_and_grad(m, za, log_S_other)
            pa = pa + eps * apply_inv_sqrt_mass(ga, pc_in)
            return (za, pa), None

        if l_lf > 1:
            (zc, pc_m), _ = jax.lax.scan(_mid, (zc, pc_m), None, length=l_lf - 1)

        z_prop, p_prop = prior_exact_rotation(zc, pc_m, eps, pc_in)
        psi_p, g_p, lp_p = _cond_pot_and_grad(m, z_prop, log_S_other)
        p_prop = p_prop + 0.5 * eps * apply_inv_sqrt_mass(g_p, pc_in)

        h_p = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - psi_p
        log_acc = h0 - h_p
        finite = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(z_prop))
        log_acc = jnp.where(finite, log_acc, -jnp.inf)
        acc_prob = jnp.exp(jnp.minimum(0.0, log_acc))
        accepted = jr.uniform(k_mh, dtype=jnp.float64) < acc_prob
        zn = jnp.where(accepted, z_prop, z_s)
        pn = jnp.where(accepted, p_prop, -p_cur0)
        lpn = jnp.where(accepted, lp_p, lp_cur)
        return zn, pn, lpn, acc_prob

    def _sweep_one(m, pc_in, carry, t_idx):
        z_bank, p_bank, lp_bank, da, k = carry
        if post_ramp_adapt:
            da_reset = DualAvgState(
                log_eps=da.log_eps,
                log_eps_bar=da.log_eps,
                H_bar=jnp.asarray(0.0, dtype=jnp.float64),
                mu=da.log_eps + math.log(10.0),
                t=jnp.asarray(0, dtype=jnp.int64),
            )
            da = jax.tree.map(lambda a, b: jnp.where(t_idx == t_burn_reset, a, b), da_reset, da)
        eps = jnp.where(t_idx < t_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))

        neg_inf = jnp.full((model.s_train, model.j_train), -jnp.inf, dtype=jnp.float64)

        def _rev_body(acc, lp_q):
            return jnp.logaddexp(acc, lp_q), acc

        _, suffix_rev = jax.lax.scan(_rev_body, neg_inf, lp_bank[::-1])
        suffix = suffix_rev[::-1]

        def _p_body(p_carry, inputs):
            prefix, ki = p_carry
            z_p, p_p, lp_p, suf_p = inputs
            ki, ks, kj = jr.split(ki, 3)
            eps_use = (
                eps * jr.uniform(kj, minval=1.0 - float(step_jitter), maxval=1.0 + float(step_jitter), dtype=jnp.float64)
                if step_jitter > 0.0
                else eps
            )
            log_S_other = jnp.logaddexp(prefix, suf_p)
            zn, pn, lpn, acc_p = _single_inf_ghmc(m, pc_in, z_p, p_p, log_S_other, lp_p, eps_use, ks)
            prefix_new = jnp.logaddexp(prefix, lpn)
            return (prefix_new, ki), (zn, pn, lpn, acc_p)

        (log_sum_all, k_out), (z_new, p_new, lp_new, accs) = jax.lax.scan(
            _p_body, (neg_inf, k), (z_bank, p_bank, lp_bank, suffix)
        )
        mean_acc = jnp.mean(accs)
        da_new = update_dual_avg(da, mean_acc, target_accept=target_accept)
        da = jax.tree.map(lambda a, b: jnp.where(t_idx < t_adapt, a, b), da_new, da)
        mu_hat = jnp.exp(log_sum_all - math.log(float(N)))
        return (z_new, p_new, lp_new, da, k_out), (mean_acc, mu_hat)

    @jax.jit
    def _run_prefix(zb, pb, lpb, da, k, d, pc_in):
        m = model.rebind(d)

        def _body(carry, t_idx):
            nc, _ = _sweep_one(m, pc_in, carry, t_idx)
            return nc, None

        (zf, pf, lpf, daf, kf), _ = jax.lax.scan(
            _body, (zb, pb, lpb, da, k), jnp.arange(t_prefix, dtype=jnp.int64)
        )
        return zf, pf, lpf, daf, kf

    @jax.jit
    def _run_tail(zb, pb, lpb, da, k, d, pc_in):
        m = model.rebind(d)

        def _chunk(carry, c_idx):
            zi, pi, lpi, dai, ki, mu_sum = carry
            t_start = t_prefix + c_idx * tail_stride

            def _inner(ic, offset):
                za, pa, lpa, daa, ka, msa = ic
                (zb_, pb_, lpb_, dab, kb), (acc_m, mu_b) = _sweep_one(
                    m, pc_in, (za, pa, lpa, daa, ka), t_start + offset
                )
                return (zb_, pb_, lpb_, dab, kb, msa + mu_b), acc_m

            (zf, pf, lpf, daf, kf, msf), accs = jax.lax.scan(
                _inner,
                (zi, pi, lpi, dai, ki, mu_sum),
                jnp.arange(tail_stride, dtype=jnp.int64),
            )
            f_val = m.forward_from_zeta(zf, split="val")
            f_test = m.forward_from_zeta(zf, split="test")
            return (zf, pf, lpf, daf, kf, msf), (f_val, f_test, jnp.mean(accs))

        mu_sum0 = jnp.zeros((model.s_train, model.j_train), dtype=jnp.float64)
        (zf, _, _, daf, _, mu_tot), (fv, ft, accs) = jax.lax.scan(
            _chunk,
            (zb, pb, lpb, da, k, mu_sum0),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        z_bar = mu_tot / float(n_tail_chunks * tail_stride)
        return zf, z_bar, jnp.exp(daf.log_eps_bar), fv, ft, jnp.mean(accs)

    zp, pp, lpp, dap, kp = _run_prefix(zeta0, p0, log_phi0, da0, k_run, dyn, pc)
    zf, z_bar, delta_frozen, fv, ft, acc_tail = _run_tail(zp, pp, lpp, dap, kp, dyn, pc)
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    fv_all = np.asarray(fv, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    return PSMCMCResult(
        name=name or f"PS-MCMC-Gibbs(N={N})",
        variant="gibbs_inf_ghmc",
        N=int(N),
        T=int(T),
        lam=float(lam),
        z_bar=z_bar_np,
        bank_final=np.asarray(zf, dtype=np.float64),
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        delta_frozen=float(delta_frozen),
        accept_tail=float(acc_tail),
        min_z_bar=float(np.min(z_bar_np)),
        wall_time=wall,
        grad_evals=int(N * T * n_in * (l_lf + 1)),
    )
