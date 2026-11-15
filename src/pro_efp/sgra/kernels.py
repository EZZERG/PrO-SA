"""Persistent-Particle EFP kernels (pHMC, pMALA, GHMC-MEADS, pCN, SGHMC) and baselines (§5.3, §6, §7.1)."""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp

from pro_efp.core import bank_log_mu_hat, recursion_update_log_z
from pro_efp.kernels import maximum_eigenvalue
from pro_efp.sgra.model import SgrAResolveModel


GAIN_A_DEFAULT = 2.0
GAIN_B_DEFAULT = 500.0
SUBBLOCK_STEPS = 500

_CHUNK_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


class EFPState(NamedTuple):
    """Persistent state carried across outer EFP chunks."""

    theta: jnp.ndarray       # (N, 2304) persistent particle bank
    vel_u: jnp.ndarray       # (N, 2304) persistent whitened momentum (used by GHMC-MEADS & SGHMC)
    ell: jnp.ndarray         # (N, n_train) cached training log-likelihoods at theta
    s: jnp.ndarray           # (n_train,) log-coordinates s_t = log z_t
    step_t: jnp.ndarray      # int64 scalar outer step counter t


def init_efp_state(
    theta_0: jnp.ndarray,
    ell_0: jnp.ndarray,
    s_0: jnp.ndarray,
    seed: int,
) -> EFPState:
    k_vel = jax.random.PRNGKey(700_000 + int(seed))
    vel_0 = jax.random.normal(k_vel, shape=theta_0.shape, dtype=jnp.float64)
    return EFPState(
        theta=jnp.asarray(theta_0, dtype=jnp.float64),
        vel_u=vel_0,
        ell=jnp.asarray(ell_0, dtype=jnp.float64),
        s=jnp.asarray(s_0, dtype=jnp.float64),
        step_t=jnp.int64(0),
    )


# ---------------------------------------------------------------------------
# Individual outer-step kernel transitions
# ---------------------------------------------------------------------------


def _split_hmc_inner_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    s: jnp.ndarray,
    omega: jnp.ndarray,
    eps: jnp.ndarray,
    r_in: int,
    l_lf: int,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run r_in transitions of frozen-diagonal Split-Prior HMC (L_lf=2) or pMALA (L_lf=1) at fixed s."""
    u_init, g_init, ell_init = model.U_s_and_grad_batch(theta, s)
    ang = omega[None, :] * eps
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)

    def r_body(carry, r_idx):
        th_c, u_c, g_c, ell_c, acc_sum = carry
        rk = jax.random.fold_in(key, r_idx)
        k_v, k_u = jax.random.split(rk)
        vu0 = jax.random.normal(k_v, shape=th_c.shape, dtype=jnp.float64)

        def lf_body(lf_carry, _):
            x_k, vu_k, g_k, _, _ = lf_carry
            vu_h = vu_k - 0.5 * eps * (omega[None, :] * g_k)
            x_n = cos_a * x_k + sin_a * vu_h
            vu_r = -sin_a * x_k + cos_a * vu_h
            u_n, g_n, ell_n = model.U_s_and_grad_batch(x_n, s)
            vu_n = vu_r - 0.5 * eps * (omega[None, :] * g_n)
            return (x_n, vu_n, g_n, u_n, ell_n), None

        (th_p, vu_p, g_p, u_p, ell_p), _ = jax.lax.scan(
            lf_body, (th_c, vu0, g_c, u_c, ell_c), None, length=l_lf
        )

        h_c = u_c + 0.5 * jnp.sum(th_c * th_c, axis=1) + 0.5 * jnp.sum(vu0 * vu0, axis=1)
        h_p = u_p + 0.5 * jnp.sum(th_p * th_p, axis=1) + 0.5 * jnp.sum(vu_p * vu_p, axis=1)
        log_a = h_c - h_p
        acc_p = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        acc_mask = jax.random.uniform(k_u, shape=(th_c.shape[0],), dtype=jnp.float64) < acc_p

        th_n = jnp.where(acc_mask[:, None], th_p, th_c)
        u_n = jnp.where(acc_mask, u_p, u_c)
        g_n = jnp.where(acc_mask[:, None], g_p, g_c)
        ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
        return (th_n, u_n, g_n, ell_n, acc_sum + jnp.mean(acc_p)), None

    (th_out, _, _, ell_out, acc_tot), _ = jax.lax.scan(
        r_body, (theta, u_init, g_init, ell_init, jnp.float64(0.0)), jnp.arange(r_in)
    )
    return th_out, ell_out, acc_tot / float(r_in)


def _meads_cross_fold_params(
    pos_other: jnp.ndarray,
    full_grad_other: jnp.ndarray,
    t_step_1based: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (sigma_{-f}, eps_{-f}, rho_{-f}) strictly from the other 3 folds (§6.3)."""
    pos_mean = jnp.mean(pos_other, axis=0)
    pos_sigma = jnp.std(pos_other, axis=0)
    pos_sigma = jnp.where(jnp.isfinite(pos_sigma) & (pos_sigma > 1e-6), pos_sigma, 1.0)

    scaled_g = full_grad_other * pos_sigma[None, :]
    scaled_g = jnp.where(jnp.isfinite(scaled_g), scaled_g, 0.0)
    lam_g = maximum_eigenvalue(scaled_g)
    eps = jnp.clip(0.5 / jnp.sqrt(lam_g), 1e-5, 0.5)

    scaled_p = (pos_other - pos_mean[None, :]) / pos_sigma[None, :]
    scaled_p = jnp.where(jnp.isfinite(scaled_p), scaled_p, 0.0)
    lam_p = maximum_eigenvalue(scaled_p)
    t_f = jnp.maximum(t_step_1based.astype(jnp.float64), 1.0)
    gamma = jnp.maximum(1.0 / jnp.sqrt(lam_p), 1.0 / (t_f * eps))
    alpha_damp = jnp.minimum(1.0, gamma * eps)
    rho = jnp.sqrt(jnp.maximum(1.0 - alpha_damp * alpha_damp, 0.0))
    return pos_sigma, eps, rho


def _ghmc_meads_4fold_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    vel_u: jnp.ndarray,
    s: jnp.ndarray,
    t_step: jnp.ndarray,
    r_in: int,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """4-fold cross-bank persistent-momentum GHMC with r_in=2, L_lf=1 (§6.3).

    Updates folds f = 0, 1, 2, 3 sequentially so each fold's proposal parameters
    (sigma_{-f}, eps_{-f}, rho_{-f}) depend strictly on the stationary other 3 folds,
    preserving exact Q_{z_t} invariance per fold.
    """
    n_particles, k_dim = theta.shape
    if n_particles % 4 != 0:
        raise ValueError(f"GHMC-MEADS 4-fold requires N divisible by 4, got N={n_particles}.")
    f_size = n_particles // 4

    u_init, g_u_init, ell_init = model.U_s_and_grad_batch(theta, s)
    # Full potential energy V(xi) = 0.5 ||xi||^2 + U_s(xi), full gradient = xi + grad U_s(xi)
    pot_init = 0.5 * jnp.sum(theta * theta, axis=1) + u_init
    fgrad_init = theta + g_u_init

    th_4 = theta.reshape(4, f_size, k_dim)
    vu_4 = vel_u.reshape(4, f_size, k_dim)
    pot_4 = pot_init.reshape(4, f_size)
    fg_4 = fgrad_init.reshape(4, f_size, k_dim)
    ell_4 = ell_init.reshape(4, f_size, model.n_train)

    other_indices = jnp.array(
        [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=jnp.int32
    )

    def r_body(r_carry, r_idx):
        th_c4, vu_c4, pot_c4, fg_c4, ell_c4, acc_r = r_carry
        rk = jax.random.fold_in(key, r_idx)

        def fold_body(f_carry, f_idx):
            th_f4, vu_f4, pot_f4, fg_f4, ell_f4, acc_f = f_carry
            oth = other_indices[f_idx]
            pos_oth = th_f4[oth].reshape(3 * f_size, k_dim)
            fg_oth = fg_f4[oth].reshape(3 * f_size, k_dim)
            sig_m, eps_m, rho_m = _meads_cross_fold_params(pos_oth, fg_oth, t_step + 1)

            fk = jax.random.fold_in(rk, f_idx)
            k_ref, k_acc = jax.random.split(fk)

            th_sub = th_f4[f_idx]
            vu_sub = vu_f4[f_idx]
            pot_sub = pot_f4[f_idx]
            fg_sub = fg_f4[f_idx]
            ell_sub = ell_f4[f_idx]

            zeta = jax.random.normal(k_ref, shape=vu_sub.shape, dtype=jnp.float64)
            vu_ref = rho_m * vu_sub + jnp.sqrt(jnp.maximum(1.0 - rho_m * rho_m, 0.0)) * zeta

            # 1 reversible leapfrog step with diagonal scale sig_m
            vu_half = vu_ref - 0.5 * eps_m * (sig_m[None, :] * fg_sub)
            th_prop = th_sub + eps_m * (sig_m[None, :] * vu_half)
            u_prop, g_u_prop, ell_prop = model.U_s_and_grad_batch(th_prop, s)
            pot_prop = 0.5 * jnp.sum(th_prop * th_prop, axis=1) + u_prop
            fg_prop = th_prop + g_u_prop
            vu_prop = vu_half - 0.5 * eps_m * (sig_m[None, :] * fg_prop)

            h_curr = pot_sub + 0.5 * jnp.sum(vu_ref * vu_ref, axis=1)
            h_prop = pot_prop + 0.5 * jnp.sum(vu_prop * vu_prop, axis=1)
            log_a = h_curr - h_prop
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_mask = jax.random.uniform(k_acc, shape=(f_size,), dtype=jnp.float64) < acc_p

            th_next = jnp.where(acc_mask[:, None], th_prop, th_sub)
            # Reversible GHMC: flip refreshed momentum on rejection
            vu_next = jnp.where(acc_mask[:, None], vu_prop, -vu_ref)
            pot_next = jnp.where(acc_mask, pot_prop, pot_sub)
            fg_next = jnp.where(acc_mask[:, None], fg_prop, fg_sub)
            ell_next = jnp.where(acc_mask[:, None], ell_prop, ell_sub)

            return (
                th_f4.at[f_idx].set(th_next),
                vu_f4.at[f_idx].set(vu_next),
                pot_f4.at[f_idx].set(pot_next),
                fg_f4.at[f_idx].set(fg_next),
                ell_f4.at[f_idx].set(ell_next),
                acc_f + jnp.mean(acc_p),
            ), None

        (th_n4, vu_n4, pot_n4, fg_n4, ell_n4, acc_f_sum), _ = jax.lax.scan(
            fold_body, (th_c4, vu_c4, pot_c4, fg_c4, ell_c4, jnp.float64(0.0)), jnp.arange(4)
        )
        return (th_n4, vu_n4, pot_n4, fg_n4, ell_n4, acc_r + acc_f_sum / 4.0), None

    (th_out4, vu_out4, _, _, ell_out4, acc_tot), _ = jax.lax.scan(
        r_body, (th_4, vu_4, pot_4, fg_4, ell_4, jnp.float64(0.0)), jnp.arange(r_in)
    )
    return (
        th_out4.reshape(n_particles, k_dim),
        vu_out4.reshape(n_particles, k_dim),
        ell_out4.reshape(n_particles, model.n_train),
        acc_tot / float(r_in),
    )


def _pcn_inner_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    cached_ell: jnp.ndarray,
    s: jnp.ndarray,
    beta_pcn: jnp.ndarray,
    r_in: int,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Gradient-free pCN transitions carrying cached_ell with zero redundant matmuls (§6.4)."""
    c_w = float(model.lam) / float(model.n_train)
    u_init = -c_w * jnp.sum(jnp.exp(cached_ell - s[None, :]), axis=1)
    rho_pcn = jnp.sqrt(1.0 - beta_pcn * beta_pcn)

    def r_body(carry, r_idx):
        th_c, ell_c, u_c, acc_sum = carry
        rk = jax.random.fold_in(key, r_idx)
        k_z, k_u = jax.random.split(rk)
        zeta = jax.random.normal(k_z, shape=th_c.shape, dtype=jnp.float64)
        th_p = rho_pcn * th_c + beta_pcn * zeta
        ell_p = model.ell_train_batch(th_p)
        u_p = -c_w * jnp.sum(jnp.exp(ell_p - s[None, :]), axis=1)
        log_a = u_c - u_p
        acc_p = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        acc_mask = jax.random.uniform(k_u, shape=(th_c.shape[0],), dtype=jnp.float64) < acc_p

        th_n = jnp.where(acc_mask[:, None], th_p, th_c)
        ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
        u_n = jnp.where(acc_mask, u_p, u_c)
        return (th_n, ell_n, u_n, acc_sum + jnp.mean(acc_p)), None

    (th_out, ell_out, _, acc_tot), _ = jax.lax.scan(
        r_body, (theta, cached_ell, u_init, jnp.float64(0.0)), jnp.arange(r_in)
    )
    return th_out, ell_out, acc_tot / float(r_in)


def _sghmc_obabo_step(
    key: jax.Array,
    theta: jnp.ndarray,
    vel_u: jnp.ndarray,
    s: jnp.ndarray,
    omega: jnp.ndarray,
    delta_sg: jnp.ndarray,
    alpha_t: jnp.ndarray,
    c_batch: int,
    l_lf: int,
    gamma_fric: float,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Minibatch Tamed Split-Prior OBABO SGHMC + shared-batch balanced block update (§6.5)."""
    k_batch, k_obabo = jax.random.split(key)
    batch_idx = jax.random.choice(k_batch, model.n_train, shape=(c_batch,), replace=False)

    ang = omega[None, :] * delta_sg
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)
    eta_o = jnp.exp(-0.5 * gamma_fric * delta_sg)
    noise_o = jnp.sqrt(jnp.maximum(1.0 - eta_o * eta_o, 0.0))

    def _tamed_whitened_grad(g_raw: jnp.ndarray) -> jnp.ndarray:
        gw = omega[None, :] * g_raw
        return gw / (1.0 + delta_sg * jnp.abs(gw))

    _, g0_raw, ell_sub0 = model.U_s_minibatch_and_grad_batch(theta, s, batch_idx)
    gw0 = _tamed_whitened_grad(g0_raw)

    def lf_body(carry, lf_idx):
        x_c, vu_c, gw_c, _ = carry
        sk = jax.random.fold_in(k_obabo, lf_idx)
        k_o1, k_o2 = jax.random.split(sk)
        z1 = jax.random.normal(k_o1, shape=vu_c.shape, dtype=jnp.float64)
        z2 = jax.random.normal(k_o2, shape=vu_c.shape, dtype=jnp.float64)

        # O -> B -> A -> B -> O
        vu_o1 = eta_o * vu_c + noise_o * z1
        vu_b1 = vu_o1 - 0.5 * delta_sg * gw_c
        x_n = cos_a * x_c + sin_a * vu_b1
        vu_a = -sin_a * x_c + cos_a * vu_b1
        _, gn_raw, ell_sub_n = model.U_s_minibatch_and_grad_batch(x_n, s, batch_idx)
        gw_n = _tamed_whitened_grad(gn_raw)
        vu_b2 = vu_a - 0.5 * delta_sg * gw_n
        vu_o2 = eta_o * vu_b2 + noise_o * z2
        return (x_n, vu_o2, gw_n, ell_sub_n), None

    (th_out, vu_out, _, ell_sub_out), _ = jax.lax.scan(
        lf_body, (theta, vel_u, gw0, ell_sub0), jnp.arange(l_lf)
    )

    # Shared-batch balanced block update on i in C_t with gain beta_t = alpha_t / f_tr
    f_tr = float(c_batch) / float(model.n_train)
    beta_t = jnp.minimum(1.0, alpha_t / f_tr)
    log_mu_sub = bank_log_mu_hat(ell_sub_out)
    s_sub_updated = recursion_update_log_z(s[batch_idx], log_mu_sub, beta_t)
    s_next = s.at[batch_idx].set(s_sub_updated)
    return th_out, vu_out, s_next, jnp.float64(1.0)


def _split_ula_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    s: jnp.ndarray,
    omega: jnp.ndarray,
    eps: jnp.ndarray,
    r_in: int,
    refresh_s_empirical: bool,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Unadjusted Split-Prior Langevin transitions for EFP-ULA (refresh_s_empirical=False)
    and MFLD (refresh_s_empirical=True, updating s_emp at every single gradient step) (§7.1).
    """
    ang = omega[None, :] * eps
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)

    def r_body(th_c, r_idx):
        rk = jax.random.fold_in(key, r_idx)
        zeta = jax.random.normal(rk, shape=th_c.shape, dtype=jnp.float64)
        if refresh_s_empirical:
            # MFLD: drift uses current empirical log-mean s_emp(th_c)
            def _u_mfld(x_b):
                ell_b = model.ell_train_batch(x_b)
                s_emp = jax.lax.stop_gradient(bank_log_mu_hat(ell_b))
                c_w = float(model.lam) / float(model.n_train)
                u_v = -c_w * jnp.sum(jnp.exp(ell_b - s_emp[None, :]), axis=1)
                return jnp.sum(u_v)

            g_c = jax.grad(_u_mfld)(th_c)
        else:
            _, g_c, _ = model.U_s_and_grad_batch(th_c, s)

        vu_half = zeta - 0.5 * eps * (omega[None, :] * g_c)
        th_n = cos_a * th_c + sin_a * vu_half
        return th_n, None

    th_out, _ = jax.lax.scan(r_body, theta, jnp.arange(r_in))
    ell_out = model.ell_train_batch(th_out)
    return th_out, ell_out


# ---------------------------------------------------------------------------
# Compiled Chunk Runner (Nested scan: n_blocks x 500 outer steps)
# ---------------------------------------------------------------------------


def get_compiled_chunk_runner(
    model: SgrAResolveModel,
    method: str,
    n_particles: int,
    n_blocks: int = 20,
    subblock_steps: int = SUBBLOCK_STEPS,
    c_batch: int = 256,
    save_block_thetas: bool = False,
):
    """Build and cache a JIT-compiled chunk runner of length n_blocks * subblock_steps."""
    cache_key = (
        id(model),
        method,
        int(n_particles),
        int(n_blocks),
        int(subblock_steps),
        int(c_batch),
        bool(save_block_thetas),
    )
    if cache_key in _CHUNK_JIT_CACHE:
        return _CHUNK_JIT_CACHE[cache_key]

    @jax.jit
    def _run_chunk(
        state: EFPState,
        theta_0_ref: jnp.ndarray,
        omega: jnp.ndarray,
        step_param: jnp.ndarray,
        gain_a: jnp.ndarray,
        gain_b: jnp.ndarray,
        const_alpha: jnp.ndarray,
        base_key: jax.Array,
    ):
        def block_fn(b_state: EFPState, blk_idx: jnp.ndarray):
            def inner_step(c_carry, sub_idx):
                st, _, _, acc_acc = c_carry
                t_curr = st.step_t
                s_prev = st.s
                step_key = jax.random.fold_in(base_key, t_curr)

                if method in ("efp_ula",):
                    alpha_t = const_alpha
                else:
                    alpha_t = gain_a / (t_curr.astype(jnp.float64) + gain_b)

                if method == "efp_phmc":
                    th_n, ell_n, acc_t = _split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, omega, step_param, 1, 2, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "restarted_efp_phmc":
                    # Persistence ablation (§7.1.2): reset theta_t <- theta_0 at start of every step
                    th_n, ell_n, acc_t = _split_hmc_inner_transitions(
                        step_key, theta_0_ref, s_prev, omega, step_param, 1, 2, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pmala_r2":
                    th_n, ell_n, acc_t = _split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, omega, step_param, 2, 1, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pmala_r1":
                    th_n, ell_n, acc_t = _split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, omega, step_param, 1, 1, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_ghmc_meads":
                    th_n, vu_n, ell_n, acc_t = _ghmc_meads_4fold_transitions(
                        step_key, st.theta, st.vel_u, s_prev, t_curr, 2, model
                    )
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pcn":
                    th_n, ell_n, acc_t = _pcn_inner_transitions(
                        step_key, st.theta, st.ell, s_prev, step_param, 4, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_sghmc":
                    th_n, vu_n, s_n, acc_t = _sghmc_obabo_step(
                        step_key,
                        st.theta,
                        st.vel_u,
                        s_prev,
                        omega,
                        step_param,
                        alpha_t,
                        c_batch,
                        2,
                        1.0,
                        model,
                    )
                    # Note: full ell is only refreshed once per 500-step block for online diagnostics
                    ell_n = st.ell
                    log_mu = s_n
                elif method == "efp_ula":
                    th_n, ell_n = _split_ula_transitions(
                        step_key, st.theta, s_prev, omega, step_param, 2, False, model
                    )
                    vu_n = st.vel_u
                    acc_t = jnp.float64(1.0)
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "mfld":
                    # 2 MFLD gradient steps per outer-step equivalent (200k grad steps = 100k outer steps)
                    th_n, ell_n = _split_ula_transitions(
                        step_key, st.theta, s_prev, omega, step_param, 2, True, model
                    )
                    vu_n = st.vel_u
                    acc_t = jnp.float64(1.0)
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = log_mu
                else:
                    raise ValueError(f"Unknown method: {method}")

                next_st = EFPState(
                    theta=th_n,
                    vel_u=vu_n,
                    ell=ell_n,
                    s=s_n,
                    step_t=t_curr + jnp.int64(1),
                )
                return (next_st, s_prev, log_mu, acc_acc + acc_t), None

            init_inner = (
                b_state,
                b_state.s,
                b_state.s,
                jnp.float64(0.0),
            )
            (end_st, last_s_prev, last_log_mu, acc_sum), _ = jax.lax.scan(
                inner_step, init_inner, jnp.arange(subblock_steps)
            )

            # For SGHMC, compute exact bank log_mu at the 500-step boundary
            if method == "efp_sghmc":
                ell_full_end = model.ell_train_batch(end_st.theta)
                end_st = EFPState(
                    theta=end_st.theta,
                    vel_u=end_st.vel_u,
                    ell=ell_full_end,
                    s=end_st.s,
                    step_t=end_st.step_t,
                )
                last_log_mu = bank_log_mu_hat(ell_full_end)

            # Online 500-step diagnostics (§5.3)
            mean_acc = acc_sum / float(subblock_steps)
            rel_res = 0.5 * jnp.mean(jnp.square(jnp.expm1(last_log_mu - last_s_prev)))
            feat_res = jnp.mean(
                jnp.square(jnp.exp(last_log_mu) - jnp.exp(last_s_prev))
            )
            bank_train_nll = -jnp.mean(last_log_mu)

            ell_te, _ = model.ell_test_and_amps_batch(end_st.theta)
            log_mu_te = bank_log_mu_hat(ell_te)
            bank_test_nll = -jnp.mean(log_mu_te)

            diag_out = {
                "step_t": end_st.step_t,
                "mean_accept": mean_acc,
                "online_rel_res": rel_res,
                "online_feat_res": feat_res,
                "online_bank_train_nll": bank_train_nll,
                "online_bank_test_nll": bank_test_nll,
                "s_snapshot": end_st.s,
            }
            if save_block_thetas:
                diag_out["theta_snapshot"] = end_st.theta
            return end_st, diag_out

        final_state, block_diags = jax.lax.scan(
            block_fn, state, jnp.arange(n_blocks)
        )
        return final_state, block_diags

    _CHUNK_JIT_CACHE[cache_key] = _run_chunk
    return _run_chunk
