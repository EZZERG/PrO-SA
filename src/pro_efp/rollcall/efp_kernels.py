"""Phase 2 PrO-EFP (Algorithm 1) MCMC Kernel Suite (Float64 JAX GPU).

Implements five exact time-homogeneous persistent-particle EFP kernels inside the
Algorithm 1 stochastic approximation recursion:
    z_{t+1} = (1 - alpha_t) z_t + alpha_t mu_hat_{t+1},   alpha_t = gain_a / (t + gain_b)
all sharing identical initialization, z_0 floor, last-third z_bar averaging, last-third
direct particle-cloud test predictions, final-step snapshot predictions, and exact
gradient/forward evaluation accounting:

1. `ghmc_meads`  (r_in = 2 default): Persistent-momentum Non-Reversible Generalized HMC
   (Neal 2020 / Hoffman & Sountsov 2022) with MEADS adaptation of diagonal scale sigma,
   step size eps, persistence alpha, and non-reversible slice shift delta during warmup,
   frozen at t = adapt_iters for exact time-homogeneous production.
2. `hmc_adapted` (L = 10, r_in = 1): Standard Algorithm 1 HMC with two-stage warmup
   adaptation of the diagonal mass matrix M^{-1} from the evolving multimodal bank
   (fixing IDEAL-1D's 30x-100x too-narrow fixed metric).
3. `pcn`         (r_in = 4): Gradient-free exact Gaussian-prior preconditioned
   Crank-Nicolson kernel (0 gradient evaluations).
4. `inf_mala`    (r_in = 2): Exact Gaussian-prior Crank-Nicolson Langevin (Cotter et al.
   2013) with analytic grad psi_z.
5. `pmala`       (r_in = 2): Warmup-adapted diagonal-metric Metropolis-adjusted Langevin
   (clean bridge between unadjusted MFLD and persistent-momentum GHMC).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.qz_samplers import INV_SQRT_2PI, pack_theta, unpack_theta_jnp


@dataclass(frozen=True)
class EFPKernelConfig:
    kernel: str = "ghmc_meads"   # "ghmc_meads" | "hmc_adapted" | "pcn" | "inf_mala" | "pmala"
    n_particles: int = 8
    n_iters: int = 20_000
    r_in: int = 2                # inner MCMC steps per outer step (1 for hmc_adapted, 2 for ghmc/inf_mala/pmala, 4 for pcn)
    n_leapfrog: int = 10         # used only by hmc_adapted (GHMC uses L=1 velocity-Verlet per inner step)
    adapt_iters: int = 2_000
    target_accept: Optional[float] = None
    z0_floor: float = 0.1
    gain_a: float = 2.0
    gain_b: float = 500.0
    item_prec: float = 1.0
    lam_scale: float = 1.0
    meads_step_mult: float = 0.5
    meads_damping_slowdown: float = 1.0
    chunk_size: int = 100
    log_every: int = 2_000
    particle_block: int = 16     # vmap block size to cap GPU peak memory at N=64 on House
    seed: int = 0


def _eval_split_with_inv_z(
    theta: jnp.ndarray,        # (dim,)
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    prior_prec: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return (psi, log_pri, g_psi, g_pri, p_mat) for one flat theta."""
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    p_mat = jax.scipy.special.ndtr(s_mat * m)
    psi = jnp.sum(p_mat * inv_z_mat)
    log_pri = -0.5 * jnp.sum(prior_prec * theta * theta)

    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (s_mat * inv_z_mat) * phi
    gx = w @ beta
    gb = w.T @ x
    ga = -jnp.sum(w, axis=0)
    g_psi = jnp.concatenate([gx, gb, ga], axis=0)
    g_pri = -prior_prec * theta
    return psi, log_pri, g_psi, g_pri, p_mat


def _eval_psi_p_only(
    theta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    p_mat = jax.scipy.special.ndtr(s_mat * m)
    psi = jnp.sum(p_mat * inv_z_mat)
    return psi, p_mat


def _max_eig_gram(mat: jnp.ndarray) -> jnp.ndarray:
    """Exact largest eigenvalue of (1/N) mat^T mat via smaller N x N Gram matrix (N <= 64 << d)."""
    n_rows = mat.shape[0]
    gram = (mat @ mat.T) / float(n_rows)
    eigs = jnp.linalg.eigvalsh(gram)
    return jnp.maximum(eigs[-1], 1e-12)


class _EFPCarry(NamedTuple):
    bank: jnp.ndarray              # (N, dim)
    vel_u: jnp.ndarray             # (N, dim) persistent whitened momentum (for GHMC)
    slice_s: jnp.ndarray           # (N,) persistent non-reversible slice in [-1, 1) (for GHMC)
    z_mat: jnp.ndarray             # (I, J)
    z_tail_sum: jnp.ndarray        # (I, J)
    pi_test_tail_sum: jnp.ndarray  # (n_test,)
    lse_yea_tail: jnp.ndarray      # (n_test,)
    lse_nay_tail: jnp.ndarray      # (n_test,)
    tail_count: jnp.ndarray        # int64
    sigma: jnp.ndarray             # (dim,) current diagonal scale = sqrt(M^{-1})
    log_step: jnp.ndarray          # float64 log step size (eps for HMC/GHMC, beta for pCN, delta/h for MALA)
    log_step_avg_sum: jnp.ndarray  # float64
    log_step_avg_cnt: jnp.ndarray  # int64
    ghmc_alpha: jnp.ndarray        # float64 momentum damping alpha in (0, 1]
    ghmc_delta: jnp.ndarray        # float64 slice shift delta = alpha / 2
    # Running Welford/EMA moments across warmup for stable sigma adaptation even at N=8
    w_cnt: jnp.ndarray             # float64
    w_mean: jnp.ndarray            # (dim,)
    w_m2: jnp.ndarray              # (dim,)
    step_t: jnp.ndarray            # int64


def run_efp_kernel(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv_init: Dict[str, np.ndarray],
    config: EFPKernelConfig = EFPKernelConfig(),
) -> Dict[str, Any]:
    """Run one of the 5 PrO-EFP kernels for T outer iterations in float64 JAX GPU."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    N = int(config.n_particles)
    T = int(config.n_iters)
    r_in = int(config.r_in)
    L = int(config.n_leapfrog)
    kernel = str(config.kernel)
    assert kernel in ("ghmc_meads", "hmc_adapted", "pcn", "inf_mala", "pmala")
    adapt_iters = int(config.adapt_iters)
    tail_start = (2 * T) // 3
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    if config.target_accept is not None:
        target_acc = float(config.target_accept)
    elif kernel == "ghmc_meads":
        target_acc = 0.90
    elif kernel == "hmc_adapted":
        target_acc = 0.80
    elif kernel == "pcn":
        target_acc = 0.234
    else:
        target_acc = 0.574

    # Block layout for low peak GPU memory at N=64 on House
    blk = min(N, int(config.particle_block))
    assert N % blk == 0, f"N={N} must be divisible by particle_block={blk}"
    n_blocks = N // blk

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    log_N = math.log(float(N))

    prior_prec_np = np.empty(dim, dtype=np.float64)
    prior_prec_np[:I] = 1.0
    prior_prec_np[I:] = float(config.item_prec)
    prior_var_np = 1.0 / prior_prec_np
    prior_prec = jnp.asarray(prior_prec_np, dtype=jnp.float64)
    prior_var = jnp.asarray(prior_var_np, dtype=jnp.float64)
    prior_std = jnp.asarray(np.sqrt(prior_var_np), dtype=jnp.float64)

    # Initial sigma from IDEAL-1D M^{-1} (will be adapted during warmup for adapted kernels)
    m_inv_flat = np.concatenate([
        np.maximum(np.asarray(m_inv_init["x"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["beta"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["alpha"], dtype=np.float64), 1e-6),
    ])
    sigma0 = jnp.asarray(np.sqrt(m_inv_flat), dtype=jnp.float64)
    if kernel in ("pcn", "inf_mala"):
        sigma0 = prior_std

    x0, b0, a0 = init_draws
    init_bank_np = pack_theta(x0, b0, a0)
    assert init_bank_np.shape == (N, dim)
    init_bank = jnp.asarray(init_bank_np, dtype=jnp.float64)

    # Initial z_0: bank average of p_theta(y_e), floored at z0_floor
    def _eval_p_bank(th_batch):
        def _blk_p(th_b):
            return jax.vmap(lambda t: _eval_psi_p_only(t, I, J, s_mat, jnp.zeros_like(s_mat))[1])(th_b)
        blocks = th_batch.reshape((n_blocks, blk, dim))
        p_sum = jax.lax.scan(lambda acc, b: (acc + jnp.sum(_blk_p(b), axis=0), None), jnp.zeros((I, J), dtype=jnp.float64), blocks)[0]
        return p_sum / float(N)

    p0_mean = jax.jit(_eval_p_bank)(init_bank)
    z0_mat = jnp.where(train_mask, jnp.maximum(p0_mean, float(config.z0_floor)), 1.0)

    # ---- Inner Single-Particle Transition Kernels ----

    def _ghmc_one_particle(th, u, sl, inv_z_mat, sigma, eps, alpha, delta, key):
        """r_in consecutive Non-Reversible GHMC steps (Neal 2020 / MEADS) on one particle."""
        def inner_step(carry, sub_idx):
            th_c, u_c, sl_c = carry
            k_i = jr.fold_in(key, sub_idx)
            # 1. Partial momentum refreshment (preserves N(0, I))
            xi = jr.normal(k_i, shape=(dim,), dtype=jnp.float64)
            u_ref = u_c * jnp.sqrt(jnp.maximum(1.0 - alpha, 0.0)) + jnp.sqrt(alpha) * xi
            # 2. Non-reversible slice shift in [-1, 1)
            sl_ref = ((sl_c + 1.0 + delta) % 2.0) - 1.0

            # 3. Single velocity-Verlet step
            psi0, lpri0, gp0, gpr0, p0 = _eval_split_with_inv_z(th_c, I, J, s_mat, inv_z_mat, prior_prec)
            lq0 = psi0 + lpri0
            g0 = gp0 + gpr0
            h0 = -lq0 + 0.5 * jnp.sum(u_ref * u_ref)

            half_eps = 0.5 * eps
            u_mid = u_ref + half_eps * (sigma * g0)
            th_p = th_c + eps * (sigma * u_mid)
            psi_p, lpri_p, gp_p, gpr_p, p_p = _eval_split_with_inv_z(th_p, I, J, s_mat, inv_z_mat, prior_prec)
            lq_p = psi_p + lpri_p
            g_p = gp_p + gpr_p
            u_p = u_mid + half_eps * (sigma * g_p)
            h_p = -lq_p + 0.5 * jnp.sum(u_p * u_p)

            delta_e = h0 - h_p  # log_a = H_0 - H_p
            valid = jnp.isfinite(delta_e) & jnp.isfinite(lq_p) & jnp.all(jnp.isfinite(th_p))
            p_acc = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(delta_e, 0.0))), 0.0)
            # Non-reversible slice acceptance (Neal 2020 / BlackJAX exact):
            do_acc = valid & (jnp.log(jnp.maximum(jnp.abs(sl_ref), 1e-300)) <= delta_e)
            sl_n = jnp.where(do_acc, sl_ref * jnp.exp(jnp.clip(-delta_e, -50.0, 50.0)), sl_ref)
            # Keep forward momentum on accept; flip momentum on reject for exact detailed balance!
            th_n = jnp.where(do_acc, th_p, th_c)
            u_n = jnp.where(do_acc, u_p, -u_ref)
            p_n = jnp.where(do_acc, p_p, p0)
            g_n = jnp.where(do_acc, g_p, g0)
            return (th_n, u_n, sl_n), (p_n, p_acc, g_n)

        (th_f, u_f, sl_f), (p_hist, acc_hist, g_hist) = jax.lax.scan(
            inner_step, (th, u, sl), jnp.arange(r_in)
        )
        return th_f, u_f, sl_f, p_hist[-1], jnp.mean(acc_hist), g_hist[-1]

    def _hmc_one_particle(th, inv_z_mat, sigma, eps, key):
        k_u, k_acc = jr.split(key)
        u0 = jr.normal(k_u, shape=(dim,), dtype=jnp.float64)
        psi0, lpri0, gp0, gpr0, p0 = _eval_split_with_inv_z(th, I, J, s_mat, inv_z_mat, prior_prec)
        lq0 = psi0 + lpri0
        h0 = -lq0 + 0.5 * jnp.sum(u0 * u0)
        half_eps = 0.5 * eps
        u_c = u0 + half_eps * (sigma * (gp0 + gpr0))

        def lf_body(carry, idx):
            tc, u_ = carry
            tn = tc + eps * (sigma * u_)
            psn, lpn, gpn, gprn, pm = _eval_split_with_inv_z(tn, I, J, s_mat, inv_z_mat, prior_prec)
            sm = jnp.where(idx == (L - 1), half_eps, eps)
            un = u_ + sm * (sigma * (gpn + gprn))
            return (tn, un), (psn + lpn, pm)

        (th_p, u_p), (lq_h, p_h) = jax.lax.scan(lf_body, (th, u_c), jnp.arange(L))
        lqp, pp = lq_h[-1], p_h[-1]
        hp = -lqp + 0.5 * jnp.sum(u_p * u_p)
        log_a = h0 - hp
        valid = jnp.isfinite(log_a) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(th_p))
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
        return jnp.where(acc, th_p, th), jnp.where(acc, pp, p0), ap

    def _pcn_one_particle(th, inv_z_mat, beta_step, key):
        psi0, p0 = _eval_psi_p_only(th, I, J, s_mat, inv_z_mat)

        def inner_step(carry, sub_idx):
            tc, psic, pc = carry
            k_xi, k_ac = jr.split(jr.fold_in(key, sub_idx))
            b = jnp.clip(beta_step, 1e-6, 0.9999)
            a = jnp.sqrt(jnp.maximum(1.0 - b * b, 1e-12))
            tp = a * tc + b * (jr.normal(k_xi, shape=(dim,), dtype=jnp.float64) * prior_std)
            psip, pp = _eval_psi_p_only(tp, I, J, s_mat, inv_z_mat)
            la = psip - psic
            ap = jnp.where(jnp.isfinite(la), jnp.minimum(1.0, jnp.exp(jnp.minimum(la, 0.0))), 0.0)
            acc = jr.uniform(k_ac, dtype=jnp.float64) < ap
            return (jnp.where(acc, tp, tc), jnp.where(acc, psip, psic), jnp.where(acc, pp, pc)), ap

        (th_f, _, p_f), accs = jax.lax.scan(inner_step, (th, psi0, p0), jnp.arange(r_in))
        return th_f, p_f, jnp.mean(accs)

    def _infmala_one_particle(th, inv_z_mat, delta, key):
        psi0, _, gp0, _, p0 = _eval_split_with_inv_z(th, I, J, s_mat, inv_z_mat, prior_prec)

        def inner_step(carry, sub_idx):
            tc, psic, gpc, pc = carry
            k_xi, k_ac = jr.split(jr.fold_in(key, sub_idx))
            denom = 1.0 + 0.5 * delta
            a = (1.0 - 0.5 * delta) / denom
            b = delta / denom
            c = jnp.sqrt(2.0 * delta) / denom
            tp = a * tc + b * (prior_var * gpc) + c * (jr.normal(k_xi, shape=(dim,), dtype=jnp.float64) * prior_std)
            psip, _, gpp, _, pp = _eval_split_with_inv_z(tp, I, J, s_mat, inv_z_mat, prior_prec)

            def _rho(t1, t2, ps1, g1):
                return (
                    ps1
                    + 0.5 * jnp.sum((t2 - t1) * g1)
                    + 0.25 * delta * jnp.sum((t1 + t2) * g1)
                    - 0.25 * delta * jnp.sum(prior_var * g1 * g1)
                )

            la = _rho(tp, tc, psip, gpp) - _rho(tc, tp, psic, gpc)
            valid = jnp.isfinite(la) & jnp.isfinite(psip) & jnp.all(jnp.isfinite(tp))
            ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(la, 0.0))), 0.0)
            acc = jr.uniform(k_ac, dtype=jnp.float64) < ap
            return (
                jnp.where(acc, tp, tc),
                jnp.where(acc, psip, psic),
                jnp.where(acc, gpp, gpc),
                jnp.where(acc, pp, pc),
            ), ap

        (th_f, _, _, p_f), accs = jax.lax.scan(inner_step, (th, psi0, gp0, p0), jnp.arange(r_in))
        return th_f, p_f, jnp.mean(accs)

    def _pmala_one_particle(th, inv_z_mat, sigma, h_step, key):
        psi0, lpri0, gp0, gpr0, p0 = _eval_split_with_inv_z(th, I, J, s_mat, inv_z_mat, prior_prec)
        lq0, g0 = psi0 + lpri0, gp0 + gpr0
        inv_m = sigma * sigma
        m_diag = 1.0 / inv_m

        def inner_step(carry, sub_idx):
            tc, lqc, gc, pc = carry
            k_xi, k_ac = jr.split(jr.fold_in(key, sub_idx))
            mu_c = tc + 0.5 * h_step * (inv_m * gc)
            tp = mu_c + jnp.sqrt(h_step) * (sigma * jr.normal(k_xi, shape=(dim,), dtype=jnp.float64))
            psip, lpp, gpp, gprp, pp = _eval_split_with_inv_z(tp, I, J, s_mat, inv_z_mat, prior_prec)
            lqp, gp = psip + lpp, gpp + gprp
            mu_p = tp + 0.5 * h_step * (inv_m * gp)
            df = tp - mu_c
            dr = tc - mu_p
            la = (lqp - lqc) + (-0.5 / h_step) * (jnp.sum(dr * dr * m_diag) - jnp.sum(df * df * m_diag))
            valid = jnp.isfinite(la) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(tp))
            ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(la, 0.0))), 0.0)
            acc = jr.uniform(k_ac, dtype=jnp.float64) < ap
            return (
                jnp.where(acc, tp, tc),
                jnp.where(acc, lqp, lqc),
                jnp.where(acc, gp, gc),
                jnp.where(acc, pp, pc),
            ), ap

        (th_f, _, _, p_f), accs = jax.lax.scan(inner_step, (th, lq0, g0, p0), jnp.arange(r_in))
        return th_f, p_f, jnp.mean(accs)

    # Initial step sizes and bounds per kernel
    init_step_map = {
        "ghmc_meads": 0.10,
        "hmc_adapted": 0.15,
        "pcn": 0.01,
        "inf_mala": 0.002,
        "pmala": 0.04,
    }
    log_step_lo = math.log(1e-6)
    log_step_hi = math.log(0.999) if kernel == "pcn" else math.log(5.0)
    lam_scale = float(config.lam_scale)
    gain_a = float(config.gain_a)
    gain_b = float(config.gain_b)
    avg_start = max(adapt_iters - 400, int(0.75 * adapt_iters))
    # Two metric refresh checkpoints during warmup (at 40% and 70% of adapt_iters)
    m_upd_1 = int(0.40 * adapt_iters)
    m_upd_2 = int(0.70 * adapt_iters)

    @jax.jit
    def run_chunk(carry0: _EFPCarry, rng_key: jax.Array):
        def body(st: _EFPCarry, local_idx: jnp.ndarray):
            t = st.step_t
            t_f = t.astype(jnp.float64)
            step_val = jnp.exp(st.log_step)
            inv_z_mat = jnp.where(train_mask, lam_scale / st.z_mat, 0.0)
            ks_all = jr.split(jr.fold_in(rng_key, local_idx), N).reshape((n_blocks, blk))
            bank_blks = st.bank.reshape((n_blocks, blk, dim))
            u_blks = st.vel_u.reshape((n_blocks, blk, dim))
            sl_blks = st.slice_s.reshape((n_blocks, blk))

            # Advance all N particles in memory-safe blocks of size `blk`
            def blk_scan(p_sum_acc, blk_in):
                th_b, u_b, sl_b, k_b = blk_in
                if kernel == "ghmc_meads":
                    th_n, u_n, sl_n, p_b, acc_b, g_b = jax.vmap(
                        lambda th_i, u_i, sl_i, k_i: _ghmc_one_particle(
                            th_i, u_i, sl_i, inv_z_mat, st.sigma, step_val, st.ghmc_alpha, st.ghmc_delta, k_i
                        )
                    )(th_b, u_b, sl_b, k_b)
                elif kernel == "hmc_adapted":
                    th_n, p_b, acc_b = jax.vmap(
                        lambda th_i, k_i: _hmc_one_particle(th_i, inv_z_mat, st.sigma, step_val, k_i)
                    )(th_b, k_b)
                    u_n, sl_n, g_b = u_b, sl_b, jnp.zeros_like(th_b)
                elif kernel == "pcn":
                    th_n, p_b, acc_b = jax.vmap(
                        lambda th_i, k_i: _pcn_one_particle(th_i, inv_z_mat, step_val, k_i)
                    )(th_b, k_b)
                    u_n, sl_n, g_b = u_b, sl_b, jnp.zeros_like(th_b)
                elif kernel == "inf_mala":
                    th_n, p_b, acc_b = jax.vmap(
                        lambda th_i, k_i: _infmala_one_particle(th_i, inv_z_mat, step_val, k_i)
                    )(th_b, k_b)
                    u_n, sl_n, g_b = u_b, sl_b, jnp.zeros_like(th_b)
                else:  # pmala
                    th_n, p_b, acc_b = jax.vmap(
                        lambda th_i, k_i: _pmala_one_particle(th_i, inv_z_mat, st.sigma, step_val, k_i)
                    )(th_b, k_b)
                    u_n, sl_n, g_b = u_b, sl_b, jnp.zeros_like(th_b)

                p_sum_n = p_sum_acc + jnp.sum(p_b, axis=0)
                return p_sum_n, (th_n, u_n, sl_n, acc_b, g_b)

            p_sum_tot, (th_bs, u_bs, sl_bs, acc_bs, g_bs) = jax.lax.scan(
                blk_scan, jnp.zeros((I, J), dtype=jnp.float64), (bank_blks, u_blks, sl_blks, ks_all)
            )
            bank_n = th_bs.reshape((N, dim))
            vel_u_n = u_bs.reshape((N, dim))
            slice_s_n = sl_bs.reshape((N,))
            grads_n = g_bs.reshape((N, dim))
            mean_acc = jnp.mean(acc_bs)
            mu_hat_n = p_sum_tot / float(N)

            # Dual coordinate update
            alpha_t = gain_a / (t_f + gain_b)
            z_next = jnp.where(train_mask, (1.0 - alpha_t) * st.z_mat + alpha_t * mu_hat_n, 1.0)

            # Online Welford variance accumulation across warmup window (pooled over all N particles)
            in_adapt = t < adapt_iters
            # Reset Welford buffer right after first metric refresh so second window reflects dispersed bank
            reset_w = t == m_upd_1
            w_cnt_c = jnp.where(reset_w, jnp.float64(0.0), st.w_cnt)
            w_mean_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_mean)
            w_m2_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_m2)

            b_mean = jnp.mean(bank_n, axis=0)
            b_m2 = jnp.sum((bank_n - b_mean[None, :]) ** 2, axis=0)
            n_f = float(N)
            new_cnt = w_cnt_c + n_f
            delta_m = b_mean - w_mean_c
            new_mean = w_mean_c + delta_m * (n_f / new_cnt)
            new_m2 = w_m2_c + b_m2 + (delta_m * delta_m) * (w_cnt_c * n_f / new_cnt)

            w_cnt_n = jnp.where(in_adapt, new_cnt, st.w_cnt)
            w_mean_n = jnp.where(in_adapt, new_mean, st.w_mean)
            w_m2_n = jnp.where(in_adapt, new_m2, st.w_m2)

            # Update diagonal sigma at m_upd_1 and m_upd_2 for adapted kernels (frozen afterwards!)
            do_sig_upd = (t == m_upd_1) | (t == m_upd_2)
            emp_var_w = w_m2_n / jnp.maximum(w_cnt_n - 1.0, 1.0)
            # Blend 90% empirical + 10% prior variance and clip safely
            sigma_cand = jnp.sqrt(jnp.clip(0.90 * emp_var_w + 0.10 * prior_var, 1e-4, 9.0))
            if kernel in ("ghmc_meads", "hmc_adapted", "pmala"):
                sigma_n = jnp.where(do_sig_upd, sigma_cand, st.sigma)
                # Smoothly rescale log_step inversely with median sigma jump so acceptance stays near target
                sig_ratio = jnp.median(st.sigma) / jnp.maximum(jnp.median(sigma_cand), 1e-6)
                scale_exp = 2.0 if kernel == "pmala" else 1.0
                log_step_base = jnp.where(
                    do_sig_upd,
                    jnp.clip(st.log_step + scale_exp * jnp.log(sig_ratio), log_step_lo, log_step_hi),
                    st.log_step,
                )
            else:
                sigma_n = st.sigma
                log_step_base = st.log_step

            # Step-size & MEADS damping adaptation during warmup, frozen at adapt_iters - 1
            eta_t = 0.08 / jnp.power(1.0 + t_f / 200.0, 0.55)
            log_step_rm = jnp.clip(log_step_base + eta_t * (mean_acc - target_acc), log_step_lo, log_step_hi)

            if kernel == "ghmc_meads":
                # MEADS heuristic for damping alpha and delta (Hoffman & Sountsov 2022 Algorithm 3):
                # gamma = max(1 / sqrt(lambda_max(Cov(theta / sigma))), slowdown / ((t+1)*eps))
                # alpha = 1 - exp(-2 * eps * gamma), delta = alpha / 2
                pos_wh = (bank_n - jnp.mean(bank_n, axis=0, keepdims=True)) / jnp.maximum(sigma_n[None, :], 1e-4)
                lmax_pos = _max_eig_gram(pos_wh)
                eps_cur = jnp.exp(log_step_rm)
                gamma_meads = jnp.maximum(
                    1.0 / jnp.sqrt(lmax_pos),
                    float(config.meads_damping_slowdown) / ((t_f + 1.0) * jnp.maximum(eps_cur, 1e-4)),
                )
                # Keep alpha in [0.05, 0.80] for smooth persistent ballistic momentum
                alpha_cand = jnp.clip(1.0 - jnp.exp(-2.0 * eps_cur * gamma_meads), 0.05, 0.80)
                # Smoothly EMA-track alpha during warmup so N=8 has low variance, then freeze at adapt_iters
                ghmc_alpha_upd = 0.98 * st.ghmc_alpha + 0.02 * alpha_cand
                ghmc_alpha_n = jnp.where(in_adapt, ghmc_alpha_upd, st.ghmc_alpha)
                ghmc_delta_n = jnp.where(in_adapt, 0.5 * ghmc_alpha_upd, st.ghmc_delta)
            else:
                ghmc_alpha_n = st.ghmc_alpha
                ghmc_delta_n = st.ghmc_delta

            in_avg_win = (t >= avg_start) & (t < adapt_iters)
            avg_sum_n = st.log_step_avg_sum + jnp.where(in_avg_win, log_step_rm, 0.0)
            avg_cnt_n = st.log_step_avg_cnt + jnp.where(in_avg_win, jnp.int64(1), jnp.int64(0))
            is_freeze = t == (adapt_iters - 1)
            log_step_frz = avg_sum_n / jnp.maximum(avg_cnt_n.astype(jnp.float64), 1.0)
            log_step_n = jnp.where(is_freeze, log_step_frz, jnp.where(in_adapt, log_step_rm, st.log_step))

            # Last-third accumulation of z_bar AND direct particle-cloud test predictions
            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            z_tail_sum_n = st.z_tail_sum + jnp.where(in_tail, z_next, 0.0)
            xb, bb, ab = unpack_theta_jnp(bank_n, I, J)
            m_te = xb[:, te_i] * bb[:, te_j] - ab[:, te_j]  # (N, n_test)
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _EFPCarry(
                bank=bank_n,
                vel_u=vel_u_n,
                slice_s=slice_s_n,
                z_mat=z_next,
                z_tail_sum=z_tail_sum_n,
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                sigma=sigma_n,
                log_step=log_step_n,
                log_step_avg_sum=avg_sum_n,
                log_step_avg_cnt=avg_cnt_n,
                ghmc_alpha=ghmc_alpha_n,
                ghmc_delta=ghmc_delta_n,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                step_t=t_next,
            )
            return st_n, mean_acc

        st_f, acc_h = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        return st_f, jnp.mean(acc_h)

    key = jr.key(808_000 + int(config.seed) * 97 + N * 13 + r_in)
    key, k_u0, k_s0 = jr.split(key, 3)
    state = _EFPCarry(
        bank=init_bank,
        vel_u=jr.normal(k_u0, shape=(N, dim), dtype=jnp.float64),
        slice_s=jr.uniform(k_s0, shape=(N,), minval=-1.0, maxval=1.0, dtype=jnp.float64),
        z_mat=z0_mat,
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        sigma=sigma0,
        log_step=jnp.float64(math.log(init_step_map[kernel])),
        log_step_avg_sum=jnp.float64(0.0),
        log_step_avg_cnt=jnp.int64(0),
        ghmc_alpha=jnp.float64(0.30),
        ghmc_delta=jnp.float64(0.15),
        w_cnt=jnp.float64(0.0),
        w_mean=jnp.zeros((dim,), dtype=jnp.float64),
        w_m2=jnp.zeros((dim,), dtype=jnp.float64),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    acc_window = []
    frozen_accs = []
    history = []

    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        state, ma_j = run_chunk(state, k_ch)
        jax.block_until_ready(ma_j)
        cur_step = int(state.step_t)
        acc_v = float(ma_j)
        acc_window.append(acc_v)
        if cur_step > adapt_iters:
            frozen_accs.append(acc_v)
        if cur_step % config.log_every == 0 or cur_step == T:
            z_np = np.asarray(state.z_mat, dtype=np.float64)[ds.train_mask]
            sig_x_med = float(np.median(np.asarray(state.sigma[:I])))
            el = time.perf_counter() - t0
            rec = {
                "step": cur_step,
                "step_size": float(jnp.exp(state.log_step)),
                "accept": float(np.mean(acc_window)),
                "sigma_x_med": sig_x_med,
                "ghmc_alpha": float(state.ghmc_alpha),
                "z_min": float(np.min(z_np)),
                "wall_seconds": float(el),
            }
            history.append(rec)
            print(
                f"[EFP-{kernel} N={N} r={r_in} T={T//1000}k] step={cur_step:6d}/{T} | "
                f"step={rec['step_size']:.4f} acc={rec['accept']:.3f} sig_x={sig_x_med:.3f} "
                f"a={rec['ghmc_alpha']:.3f} z_min={rec['z_min']:.3e} | t={el:.1f}s",
                flush=True,
            )
            acc_window.clear()

    wall = time.perf_counter() - t0
    tail_cnt = int(state.tail_count)
    assert tail_cnt == T - tail_start
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    log_z_bar_obs = np.log(np.maximum(z_bar_obs, 1e-300))
    z_final_obs = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]

    # Stationarity check D_L(z_final, z_bar)
    ratio_fb = np.maximum(z_final_obs, 1e-300) / np.maximum(z_bar_obs, 1e-300)
    dl_final_bar = float(np.mean(ratio_fb - 1.0 - np.log(ratio_fb)))

    # Last-third direct particle-cloud predictions
    log_tail = math.log(float(tail_cnt))
    bank_pi = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt = np.where(ds.test_y == 1, bank_lpy, bank_lpn)

    # Single final-step snapshot predictions (at t = T)
    final_bank_np = np.asarray(state.bank, dtype=np.float64)
    fx, fb, fa = final_bank_np[:, :I], final_bank_np[:, I : I + J], final_bank_np[:, I + J :]
    m_snap = fx[:, ds.test_i] * fb[:, ds.test_j] - fa[:, ds.test_j]
    snap_pi = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_snap)), axis=0), dtype=np.float64)
    snap_lpy = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpn = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpt = np.where(ds.test_y == 1, snap_lpy, snap_lpn)

    # Exact gradient & forward eval counts
    if kernel == "ghmc_meads":
        grad_evals = N * T * (2 * r_in)   # init + proposal per inner step (could cache 1, conservative exact count)
        fwd_evals = 0
    elif kernel == "hmc_adapted":
        grad_evals = N * T * (L + 1)
        fwd_evals = 0
    elif kernel == "pcn":
        grad_evals = 0
        fwd_evals = N * T * (r_in + 1)
    else:  # inf_mala or pmala
        grad_evals = N * T * (r_in + 1)
        fwd_evals = 0

    return {
        "kernel": kernel,
        "N": N,
        "T": T,
        "r_in": r_in,
        "L": L if kernel == "hmc_adapted" else 1,
        "step_size_frozen": float(jnp.exp(state.log_step)),
        "mean_frozen_accept": float(np.mean(frozen_accs)) if frozen_accs else float("nan"),
        "ghmc_alpha_frozen": float(state.ghmc_alpha),
        "ghmc_delta_frozen": float(state.ghmc_delta),
        "sigma_x_med_frozen": float(np.median(np.asarray(state.sigma[:I]))),
        "bank_x_var_med": float(np.median(np.var(fx, axis=0))),
        "z_min": float(np.min(z_bar_obs)),
        "dl_final_bar": dl_final_bar,
        "grad_evals_total": int(grad_evals),
        "fwd_evals_total": int(fwd_evals),
        "wall_seconds": float(wall),
        "history": history,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": log_z_bar_obs,
        "z_final_obs": z_final_obs,
        "bank_pi_hat_test": bank_pi,
        "bank_log_pi_yea_test": bank_lpy,
        "bank_log_pi_nay_test": bank_lpn,
        "bank_log_p_true_test": bank_lpt,
        "snap_pi_hat_test": snap_pi,
        "snap_log_pi_yea_test": snap_lpy,
        "snap_log_pi_nay_test": snap_lpn,
        "snap_log_p_true_test": snap_lpt,
        "final_bank": final_bank_np,
    }
