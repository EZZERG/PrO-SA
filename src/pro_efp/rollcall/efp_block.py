"""Upgraded Algorithm 1 (PrO-EFP) with Exact Block-Gibbs + Adapted HMC, z-Floor,
Lambda-Ramp (0.3n -> n), and Post-Averaging Continuation from z_bar.

Directly implements all levers from `markdowns/q_z_sampling_recommendations.md`:
  - Alternating exact Block-Gibbs sweeps (instant barrier teleportation for x, alpha,
    cutpoint-fixed beta, direct beta, exact shift, exact scale) with adapted-metric HMC.
  - Bounded tilt weights: inv_z_e = (lam_t / n) / max(z_e, z_floor).
  - Smooth lambda ramp from lam_ramp_start (0.3) to lam_scale (1.0) over the first 20%
    of iterations, with HMC metric/step adaptation completed AFTER lambda reaches 1.0.
  - Saves four dual-coordinate outputs for frozen-Q_z comparison:
      1. z_bar_obs       : last-third average (t > 2T/3)
      2. z_short_avg_obs : average of the last `short_avg_window` iterates (e.g. 2000)
      3. z_final_obs     : single last iterate z_T of the main run
      4. z_cont_final_obs & z_cont_avg_obs : continuation from z_bar for `n_cont_iters` steps
  - Also computes exact log-space direct particle-cloud predictions (last third + snapshot).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.rollcall.block_gibbs import BlockGridSpec, exact_block_sweep
from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.qz_samplers import pack_theta, unpack_theta_jnp
from pro_efp.rollcall.trace_util import build_rollcall_online_trace


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class BlockEFPConfig:
    n_particles: int = 8
    n_iters: int = 20_000
    n_cont_iters: int = 4_000        # Claude Sec. 2: continue from z_bar before freezing
    short_avg_window: int = 2_000    # average of last few iterates
    block_every: int = 2             # 2 => alternate Block-Gibbs & HMC; 1 => both every step
    s_it: int = 1                    # inner kernel transitions per outer dual update
    hmc_leapfrog: int = 8            # 0 => pure Block-Gibbs (no HMC)
    target_accept: float = 0.80
    lam_scale: float = 1.0
    lam_ramp_start: float = 0.30     # Claude Sec. 3: ramp 0.3n -> n over first 20%
    lam_ramp_frac: float = 0.20
    t_ramp_steps: Optional[int] = None       # optional explicit ramp length (overrides lam_ramp_frac)
    t_adapt_end_steps: Optional[int] = None  # optional explicit end of HMC adaptation
    z_floor: float = 1e-3            # Claude Sec. 3: bound weights 1 / max(z_e, 1e-3)
    z0_floor: float = 0.05
    gain_a: float = 2.0
    gain_b: float = 500.0
    gain_power: float = 1.0          # alpha_t = gain_a / (t + gain_b)^gain_power
    item_prec: float = 1.0
    n_grid: int = 512
    grid_chunk: int = 64
    particle_block: int = 8          # vmap block size over N particles (bounds GPU VRAM)
    use_n1_barrier: bool = True      # Commit e6591b1 XLA fusion barrier for N=1 (1.7x speedup)
    chunk_size: int = 100
    log_every: int = 2_000
    n_save_tail_draws: int = 0       # if >0, save >=n_save_tail_draws thinned draws from [2T/3, T)
    seed: int = 0


def _eval_split_with_inv_z(
    theta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    prior_prec: jnp.ndarray,
    use_barrier: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    psi = jnp.sum(p_mat * inv_z_mat)
    log_pri = -0.5 * jnp.sum(prior_prec * theta * theta)
    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (s_mat * inv_z_mat) * phi
    if use_barrier:
        w = jax.lax.optimization_barrier(w)
    g_psi = jnp.concatenate([w @ beta, w.T @ x, -jnp.sum(w, axis=0)], axis=0)
    if use_barrier:
        g_psi = jax.lax.optimization_barrier(g_psi)
    g_pri = -prior_prec * theta
    return psi, log_pri, g_psi, g_pri, p_mat


def _eval_p_only(theta: jnp.ndarray, I: int, J: int, s_mat: jnp.ndarray) -> jnp.ndarray:
    x, beta, alpha = unpack_theta_jnp(theta, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    return jax.scipy.special.ndtr(s_mat * m)


class _BlockEFPCarry(NamedTuple):
    bank: jnp.ndarray              # (N, dim)
    z_mat: jnp.ndarray             # (I, J)
    z_tail_sum: jnp.ndarray        # (I, J) last-third average
    z_short_sum: jnp.ndarray       # (I, J) last short_avg_window average
    pi_test_tail_sum: jnp.ndarray  # (n_test,)
    lse_yea_tail: jnp.ndarray      # (n_test,)
    lse_nay_tail: jnp.ndarray      # (n_test,)
    pi_test_short_sum: jnp.ndarray # (n_test,)
    lse_yea_short: jnp.ndarray     # (n_test,)
    lse_nay_short: jnp.ndarray     # (n_test,)
    tail_count: jnp.ndarray        # int64
    short_count: jnp.ndarray       # int64
    sigma: jnp.ndarray             # (dim,) HMC diag metric sqrt(M^{-1})
    log_step: jnp.ndarray          # scalar HMC log(eps)
    log_step_avg_sum: jnp.ndarray
    log_step_avg_cnt: jnp.ndarray
    w_cnt: jnp.ndarray             # Welford count
    w_mean: jnp.ndarray            # (dim,)
    w_m2: jnp.ndarray              # (dim,)
    step_t: jnp.ndarray            # int64


def run_block_efp(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv_init: Dict[str, np.ndarray],
    config: BlockEFPConfig = BlockEFPConfig(),
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Run upgraded Algorithm 1 (Block-Gibbs + Adapted HMC, z_floor, lambda-ramp, continuation)."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    N = int(config.n_particles)
    T = int(config.n_iters)
    T_cont = int(config.n_cont_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    assert T_cont % chunk_size == 0

    L = int(config.hmc_leapfrog)
    block_every = int(config.block_every)
    s_it = max(1, int(config.s_it))
    assert block_every >= 1
    z_floor = float(config.z_floor)
    lam_target = float(config.lam_scale)
    lam_start = float(config.lam_ramp_start)
    if config.t_ramp_steps is not None:
        ramp_iters = max(0, min(int(config.t_ramp_steps), T // 2))
    else:
        ramp_iters = int(round(float(config.lam_ramp_frac) * T))
    # Adapt HMC metric/step AFTER lambda finishes ramping to 1.0!
    adapt_start = ramp_iters
    if config.t_adapt_end_steps is not None:
        adapt_end = min(max(adapt_start + 10, int(config.t_adapt_end_steps)), max(adapt_start + 10, (2 * T) // 3))
    else:
        adapt_dur = min(max(2_000, int(0.10 * T)), max(T - ramp_iters - T // 3, 1_000))
        adapt_end = min(adapt_start + adapt_dur, T - T // 3)
    m_upd_1 = adapt_start + int(0.40 * (adapt_end - adapt_start))
    m_upd_2 = adapt_start + int(0.70 * (adapt_end - adapt_start))
    avg_start = adapt_start + int(0.75 * (adapt_end - adapt_start))
    tail_start = (2 * T) // 3
    short_start = max(0, T - int(config.short_avg_window))
    save_tail_n = max(0, int(config.n_save_tail_draws))

    blk = math.gcd(N, max(1, min(N, int(config.particle_block))))
    n_blocks = N // blk
    log_N = math.log(float(N))

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    prior_prec_np = np.empty(dim, dtype=np.float64)
    prior_prec_np[:I] = 1.0
    prior_prec_np[I:] = float(config.item_prec)
    prior_var_np = 1.0 / prior_prec_np
    prior_prec = jnp.asarray(prior_prec_np, dtype=jnp.float64)
    prior_var = jnp.asarray(prior_var_np, dtype=jnp.float64)

    m_inv_flat = np.concatenate([
        np.maximum(np.asarray(m_inv_init["x"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["beta"], dtype=np.float64), 1e-6),
        np.maximum(np.asarray(m_inv_init["alpha"], dtype=np.float64), 1e-6),
    ])
    sigma0 = jnp.asarray(np.sqrt(m_inv_flat), dtype=jnp.float64)

    x0, b0, a0 = init_draws
    init_bank = jnp.asarray(pack_theta(x0, b0, a0), dtype=jnp.float64)
    assert init_bank.shape == (N, dim)

    # Initial z_0 floored at z0_floor
    def _eval_p_bank(th_batch):
        blocks = th_batch.reshape((n_blocks, blk, dim))
        p_sum = jax.lax.scan(
            lambda acc, b: (acc + jnp.sum(jax.vmap(lambda t: _eval_p_only(t, I, J, s_mat))(b), axis=0), None),
            jnp.zeros((I, J), dtype=jnp.float64),
            blocks,
        )[0]
        return p_sum / float(N)

    p0_mean = jax.jit(_eval_p_bank)(init_bank)
    z0_mat = jnp.where(train_mask, jnp.maximum(p0_mean, float(config.z0_floor)), 1.0)

    bg_spec = BlockGridSpec(
        n_grid_x=config.n_grid, x_grid_chunk=config.grid_chunk,
        n_grid_b=config.n_grid, b_grid_chunk=config.grid_chunk,
        n_grid_a=config.n_grid, a_grid_chunk=config.grid_chunk,
    )
    tau1 = jnp.float64(1.0)
    item_prec_f = float(config.item_prec)
    use_barrier = bool(config.use_n1_barrier and (N == 1))

    def _hmc_one_particle(th, inv_z_mat, sigma, eps, key):
        k_u, k_acc = jr.split(key)
        psi0, lpri0, gp0, gpr0, p0 = _eval_split_with_inv_z(
            th, I, J, s_mat, inv_z_mat, prior_prec, use_barrier=use_barrier
        )
        lq0 = psi0 + lpri0
        g0 = gp0 + gpr0
        u0 = jr.normal(k_u, shape=(dim,), dtype=jnp.float64)
        h0 = -lq0 + 0.5 * jnp.sum(u0 * u0)
        half_eps = 0.5 * eps
        u_c = u0 + half_eps * (sigma * g0)

        def lf_body(carry, idx):
            tc, uc = carry
            tn = tc + eps * (sigma * uc)
            psin, lpn, gpn, gprn, p_n = _eval_split_with_inv_z(
                tn, I, J, s_mat, inv_z_mat, prior_prec, use_barrier=use_barrier
            )
            sm = jnp.where(idx == (L - 1), half_eps, eps)
            un = uc + sm * (sigma * (gpn + gprn))
            return (tn, un), (psin + lpn, p_n)

        (tp, up), (lqs, ps) = jax.lax.scan(lf_body, (th, u_c), jnp.arange(L))
        lqp, pp = lqs[-1], ps[-1]
        hp = -lqp + 0.5 * jnp.sum(up * up)
        log_a = h0 - hp
        valid = jnp.isfinite(log_a) & jnp.isfinite(lqp) & jnp.all(jnp.isfinite(tp))
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
        return jnp.where(acc, tp, th), jnp.where(acc, pp, p0), ap

    def _block_one_particle(th, inv_z_mat, key):
        th_n, accs = exact_block_sweep(th, I, J, s_mat, inv_z_mat, tau1, item_prec_f, bg_spec, key)
        p_n = _eval_p_only(th_n, I, J, s_mat)
        return th_n, p_n, accs[0]  # track x-accept

    def _both_one_particle(th, inv_z_mat, sigma, eps, key):
        k_b, k_h = jr.split(key)
        th_b, accs = exact_block_sweep(th, I, J, s_mat, inv_z_mat, tau1, item_prec_f, bg_spec, k_b)
        if L > 0:
            th_h, p_h, ap_h = _hmc_one_particle(th_b, inv_z_mat, sigma, eps, k_h)
            return th_h, p_h, ap_h
        p_b = _eval_p_only(th_b, I, J, s_mat)
        return th_b, p_b, accs[0]

    def _move_bank(bank, inv_z_mat, sigma, eps, do_block, key):
        ks_all = jr.split(key, N).reshape((n_blocks, blk) + key.shape)
        bank_blks = bank.reshape((n_blocks, blk, dim))

        def blk_scan(p_sum_acc, blk_inp):
            th_b, k_b = blk_inp
            if block_every == 1:
                th_n, p_b, acc_b = jax.vmap(
                    lambda ti, ki: _both_one_particle(ti, inv_z_mat, sigma, eps, ki)
                )(th_b, k_b)
            elif L == 0:
                th_n, p_b, acc_b = jax.vmap(
                    lambda ti, ki: _block_one_particle(ti, inv_z_mat, ki)
                )(th_b, k_b)
            else:
                th_n, p_b, acc_b = jax.lax.cond(
                    do_block,
                    lambda _: jax.vmap(lambda ti, ki: _block_one_particle(ti, inv_z_mat, ki))(th_b, k_b),
                    lambda _: jax.vmap(lambda ti, ki: _hmc_one_particle(ti, inv_z_mat, sigma, eps, ki))(th_b, k_b),
                    operand=None,
                )
            return p_sum_acc + jnp.sum(p_b, axis=0), (th_n, acc_b)

        p_sum_tot, (th_bs, acc_bs) = jax.lax.scan(
            blk_scan, jnp.zeros((I, J), dtype=jnp.float64), (bank_blks, ks_all)
        )
        return th_bs.reshape((N, dim)), p_sum_tot / float(N), jnp.mean(acc_bs)

    def _move_bank_s_it(bank, inv_z_mat, sigma, eps, t_outer, key):
        if s_it == 1:
            do_b = (t_outer % block_every) == 0
            bn, mn, ma = _move_bank(bank, inv_z_mat, sigma, eps, do_b, key)
            is_h = (L > 0) & ((block_every == 1) | (~do_b))
            return bn, mn, ma, is_h

        ks_s = jr.split(key, s_it)

        def _s_body(carry, inp):
            bk_c, h_acc_s, h_cnt_s = carry
            r_idx, k_r = inp
            sw_idx = t_outer * jnp.int64(s_it) + r_idx
            do_b = (sw_idx % block_every) == 0
            bk_n, mu_n, acc_n = _move_bank(bk_c, inv_z_mat, sigma, eps, do_b, k_r)
            is_h = (L > 0) & ((block_every == 1) | (~do_b))
            h_f = is_h.astype(jnp.float64)
            return (bk_n, h_acc_s + acc_n * h_f, h_cnt_s + h_f), (mu_n, acc_n)

        (bk_f, h_acc_tot, h_cnt_tot), (mus, accs) = jax.lax.scan(
            _s_body,
            (bank, jnp.float64(0.0), jnp.float64(0.0)),
            (jnp.arange(s_it, dtype=jnp.int64), ks_s),
        )
        has_hmc = h_cnt_tot > 0.0
        mean_acc_out = jnp.where(has_hmc, h_acc_tot / jnp.maximum(h_cnt_tot, 1.0), jnp.mean(accs))
        return bk_f, mus[-1], mean_acc_out, has_hmc

    log_step_lo = math.log(1e-4)
    log_step_hi = math.log(2.0)
    gain_a = float(config.gain_a)
    gain_b = float(config.gain_b)
    gain_power = float(config.gain_power)
    target_acc = float(config.target_accept)

    @jax.jit
    def run_main_chunk(carry0: _BlockEFPCarry, rng_key: jax.Array):
        def body(carry_in, local_idx: jnp.ndarray):
            if record_online_trace:
                st, lpt_acc, pi_acc = carry_in
            else:
                st = carry_in
            t = st.step_t
            t_f = t.astype(jnp.float64)
            # Smooth lambda ramp from lam_start -> lam_target over first ramp_iters
            ramp_prog = jnp.minimum(t_f / float(max(ramp_iters, 1)), 1.0)
            lam_t = lam_start + (lam_target - lam_start) * ramp_prog
            # Bounded tilt weights: lam_t / max(z_e, z_floor)
            z_safe = jnp.maximum(st.z_mat, z_floor if z_floor > 0.0 else 1e-300)
            inv_z_mat = jnp.where(train_mask, lam_t / z_safe, 0.0)

            eps_val = jnp.exp(st.log_step)
            bank_n, mu_hat_n, mean_acc, is_hmc_step = _move_bank_s_it(
                st.bank, inv_z_mat, st.sigma, eps_val, t, jr.fold_in(rng_key, local_idx)
            )

            # Dual coordinate update
            alpha_t = gain_a / jnp.power(t_f + gain_b, gain_power)
            z_next = jnp.where(train_mask, (1.0 - alpha_t) * st.z_mat + alpha_t * mu_hat_n, 1.0)

            # Online Welford metric adaptation AFTER lambda ramp completes (adapt_start <= t < adapt_end)
            in_adapt = (t >= adapt_start) & (t < adapt_end)
            reset_w = (t == adapt_start) | (t == m_upd_1)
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

            do_sig_upd = (t == m_upd_1) | (t == m_upd_2)
            emp_var_w = w_m2_n / jnp.maximum(w_cnt_n - 1.0, 1.0)
            sigma_cand = jnp.sqrt(jnp.clip(0.90 * emp_var_w + 0.10 * prior_var, 1e-4, 9.0))
            sigma_n = jnp.where(do_sig_upd, sigma_cand, st.sigma)
            sig_ratio = jnp.median(st.sigma) / jnp.maximum(jnp.median(sigma_cand), 1e-6)
            log_step_base = jnp.where(
                do_sig_upd,
                jnp.clip(st.log_step + jnp.log(sig_ratio), log_step_lo, log_step_hi),
                st.log_step,
            )

            # Update HMC step size ONLY on HMC steps (or during ramp + adapt)
            eta_t = 0.08 / jnp.power(1.0 + jnp.maximum(t_f - float(adapt_start), 0.0) / 200.0, 0.55)
            do_rm = (t < adapt_end) & is_hmc_step
            log_step_rm = jnp.where(
                do_rm,
                jnp.clip(log_step_base + eta_t * (mean_acc - target_acc), log_step_lo, log_step_hi),
                log_step_base,
            )

            in_avg = (t >= avg_start) & (t < adapt_end) & is_hmc_step
            avg_sum_n = st.log_step_avg_sum + jnp.where(in_avg, log_step_rm, 0.0)
            avg_cnt_n = st.log_step_avg_cnt + jnp.where(in_avg, jnp.int64(1), jnp.int64(0))
            is_freeze = t == (adapt_end - 1)
            log_step_frz = jnp.where(avg_cnt_n > 0, avg_sum_n / jnp.maximum(avg_cnt_n.astype(jnp.float64), 1.0), log_step_rm)
            log_step_n = jnp.where(is_freeze, log_step_frz, jnp.where(t < adapt_end, log_step_rm, st.log_step))

            # Accumulate last-third z_bar, short-window z_short, and particle-cloud test predictions
            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            in_short = t_next > short_start
            xb, bb, ab = unpack_theta_jnp(bank_n, I, J)
            m_te = xb[:, te_i] * bb[:, te_j] - ab[:, te_j]
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _BlockEFPCarry(
                bank=bank_n,
                z_mat=z_next,
                z_tail_sum=st.z_tail_sum + jnp.where(in_tail, z_next, 0.0),
                z_short_sum=st.z_short_sum + jnp.where(in_short, z_next, 0.0),
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                pi_test_short_sum=st.pi_test_short_sum + jnp.where(in_short, pi_te, 0.0),
                lse_yea_short=jnp.where(in_short, jnp.logaddexp(st.lse_yea_short, lse_y), st.lse_yea_short),
                lse_nay_short=jnp.where(in_short, jnp.logaddexp(st.lse_nay_short, lse_n), st.lse_nay_short),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                short_count=st.short_count + jnp.where(in_short, jnp.int64(1), jnp.int64(0)),
                sigma=sigma_n,
                log_step=log_step_n,
                log_step_avg_sum=avg_sum_n,
                log_step_avg_cnt=avg_cnt_n,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                step_t=t_next,
            )
            aux = (mean_acc, is_hmc_step.astype(jnp.float64), bank_n[0].astype(jnp.float32)) if save_tail_n > 0 else (mean_acc, is_hmc_step.astype(jnp.float64))
            if record_online_trace:
                lpt_acc_n = jnp.logaddexp(lpt_acc, jnp.where(te_y_mask, lse_y, lse_n))
                pi_acc_n = pi_acc + pi_te
                return (st_n, lpt_acc_n, pi_acc_n), aux
            return st_n, aux

        if record_online_trace:
            lpt_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            pi_init_acc = jnp.zeros((ds.n_test,), dtype=jnp.float64)
            (st_f, lpt_acc_f, pi_acc_f), outs = jax.lax.scan(
                body, (carry0, lpt_init_acc, pi_init_acc), jnp.arange(chunk_size)
            )
            acc_h, is_hmc_h = outs[0], outs[1]
            hmc_acc = jnp.sum(acc_h * is_hmc_h) / jnp.maximum(jnp.sum(is_hmc_h), 1.0)
            lpt_chunk = lpt_acc_f - math.log(float(chunk_size))
            pi_chunk = pi_acc_f / float(chunk_size)
            if save_tail_n > 0:
                return st_f, hmc_acc, jnp.mean(acc_h), lpt_chunk, pi_chunk, outs[2]
            return st_f, hmc_acc, jnp.mean(acc_h), lpt_chunk, pi_chunk
        st_f, outs = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        acc_h, is_hmc_h = outs[0], outs[1]
        hmc_acc = jnp.sum(acc_h * is_hmc_h) / jnp.maximum(jnp.sum(is_hmc_h), 1.0)
        if save_tail_n > 0:
            return st_f, hmc_acc, jnp.mean(acc_h), outs[2]
        return st_f, hmc_acc, jnp.mean(acc_h)

    @jax.jit
    def run_cont_chunk(
        bank0: jnp.ndarray,
        z0: jnp.ndarray,
        z_avg_sum0: jnp.ndarray,
        z_avg_cnt0: jnp.ndarray,
        sigma: jnp.ndarray,
        eps_val: jnp.ndarray,
        step_offset: jnp.ndarray,
        cont_avg_start: jnp.ndarray,
        rng_key: jax.Array,
    ):
        """Claude Sec. 2: continue recursion from z_bar for a few thousand steps before freezing!"""
        def body(carry, local_idx):
            bk, zm, zs, zc = carry
            s = step_offset + local_idx
            t_eff = float(T) + s.astype(jnp.float64)
            z_safe = jnp.maximum(zm, z_floor if z_floor > 0.0 else 1e-300)
            inv_z_mat = jnp.where(train_mask, lam_target / z_safe, 0.0)
            do_block = (s % block_every) == 0
            bk_n, mu_n, ap = _move_bank(bk, inv_z_mat, sigma, eps_val, do_block, jr.fold_in(rng_key, local_idx))
            alpha_s = gain_a / jnp.power(t_eff + gain_b, gain_power)
            z_n = jnp.where(train_mask, (1.0 - alpha_s) * zm + alpha_s * mu_n, 1.0)
            in_ca = (s + 1) > cont_avg_start
            return (
                bk_n,
                z_n,
                zs + jnp.where(in_ca, z_n, 0.0),
                zc + jnp.where(in_ca, jnp.int64(1), jnp.int64(0)),
            ), ap

        (bk_f, z_f, zs_f, zc_f), aps = jax.lax.scan(body, (bank0, z0, z_avg_sum0, z_avg_cnt0), jnp.arange(chunk_size))
        return bk_f, z_f, zs_f, zc_f, jnp.mean(aps)

    state = _BlockEFPCarry(
        bank=init_bank,
        z_mat=z0_mat,
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        z_short_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        pi_test_short_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        short_count=jnp.int64(0),
        sigma=sigma0,
        log_step=jnp.float64(math.log(0.15)),
        log_step_avg_sum=jnp.float64(0.0),
        log_step_avg_cnt=jnp.int64(0),
        w_cnt=jnp.float64(0.0),
        w_mean=jnp.zeros((dim,), dtype=jnp.float64),
        w_m2=jnp.zeros((dim,), dtype=jnp.float64),
        step_t=jnp.int64(0),
    )

    key = jr.key(950_000 + int(config.seed) * 31 + N * 7 + (s_it - 1) * 1009)
    n_chunks = T // chunk_size
    acc_win = []
    history = []
    lpt_blocks: List[np.ndarray] = []
    pi_blocks: List[np.ndarray] = []
    wall_blocks: List[float] = []
    tail_draws_buf: List[np.ndarray] = []
    tail_draw_stride = max(1, (T - tail_start) // max(1, save_tail_n)) if save_tail_n > 0 else 0
    gpu_wall_cum = 0.0
    lpt_init_np = None
    pi_init_np = None

    if record_online_trace:
        # Compute step-0 init NLL/pi and pre-compile chunk kernel so wall_blocks excludes JIT compile
        xi0, bi0, ai0 = unpack_theta_jnp(init_bank, I, J)
        m_te0 = xi0[:, te_i] * bi0[:, te_j] - ai0[:, te_j]
        pi_init_np = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te0), axis=0), dtype=np.float64)
        lpy0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te0), axis=0) - log_N
        lpn0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te0), axis=0) - log_N
        lpt_init_np = np.asarray(jnp.where(te_y_mask, lpy0, lpn0), dtype=np.float64)
        compiled_chunk = run_main_chunk.lower(state, key).compile()
    else:
        compiled_chunk = run_main_chunk

    for ch_i in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if record_online_trace:
            if save_tail_n > 0:
                state, hmc_a_j, all_a_j, lpt_ch_j, pi_ch_j, th_ch_j = compiled_chunk(state, k_ch)
            else:
                state, hmc_a_j, all_a_j, lpt_ch_j, pi_ch_j = compiled_chunk(state, k_ch)
                th_ch_j = None
            jax.block_until_ready(lpt_ch_j)
            gpu_wall_cum += time.perf_counter() - t_c0
            lpt_blocks.append(np.asarray(lpt_ch_j, dtype=np.float64))
            pi_blocks.append(np.asarray(pi_ch_j, dtype=np.float64))
            wall_blocks.append(float(gpu_wall_cum))
        else:
            if save_tail_n > 0:
                state, hmc_a_j, all_a_j, th_ch_j = compiled_chunk(state, k_ch)
            else:
                state, hmc_a_j, all_a_j = compiled_chunk(state, k_ch)
                th_ch_j = None
            jax.block_until_ready(all_a_j)
        cur_step = int(state.step_t)
        if save_tail_n > 0 and th_ch_j is not None and cur_step > tail_start:
            g_steps = ch_i * chunk_size + np.arange(1, chunk_size + 1)
            rel = g_steps - tail_start - 1
            keep_m = (g_steps > tail_start) & ((rel % tail_draw_stride) == 0)
            if np.any(keep_m):
                tail_draws_buf.append(np.asarray(th_ch_j, dtype=np.float32)[keep_m])
        acc_win.append(float(hmc_a_j))
        if cur_step % config.log_every == 0 or cur_step == T:
            el = time.perf_counter() - t0
            z_np = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]
            rec = {
                "step": cur_step,
                "eps": float(jnp.exp(state.log_step)),
                "hmc_acc": float(np.mean(acc_win)),
                "sig_x_med": float(np.median(np.asarray(state.sigma[:I]))),
                "z_min": float(np.min(z_np)),
                "n_floored": int(np.sum(z_np < z_floor)) if z_floor > 0 else 0,
                "wall_s": float(el),
            }
            history.append(rec)
            print(
                f"[Block-EFP N={N} T={T//1000}k s_it={s_it} blk={block_every} L={L}] step={cur_step:6d}/{T} | "
                f"eps={rec['eps']:.4f} hmc_acc={rec['hmc_acc']:.3f} sig_x={rec['sig_x_med']:.3f} "
                f"z_min={rec['z_min']:.2e} floored={rec['n_floored']} | t={el:.1f}s",
                flush=True,
            )
            acc_win.clear()

    tail_cnt = int(state.tail_count)
    short_cnt = int(state.short_count)
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_mat = np.where(ds.train_mask, z_bar_mat, 1.0)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    z_short_obs = (np.asarray(state.z_short_sum, dtype=np.float64) / float(short_cnt))[ds.train_i, ds.train_j]
    z_final_obs = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]

    # Claude Section 2: Continuation from z_bar for T_cont steps!
    if T_cont > 0:
        bk_c = state.bank
        z_c = jnp.asarray(z_bar_mat, dtype=jnp.float64)
        zs_c = jnp.zeros((I, J), dtype=jnp.float64)
        zc_c = jnp.int64(0)
        cont_avg_start = jnp.int64(max(0, T_cont - min(1_000, T_cont // 2)))
        eps_frz = jnp.exp(state.log_step)
        for ch_i in range(T_cont // chunk_size):
            key, k_c = jr.split(key)
            bk_c, z_c, zs_c, zc_c, _ = run_cont_chunk(
                bk_c, z_c, zs_c, zc_c, state.sigma, eps_frz,
                jnp.int64(ch_i * chunk_size), cont_avg_start, k_c,
            )
        jax.block_until_ready(z_c)
        z_cont_final_obs = np.asarray(z_c, dtype=np.float64)[ds.train_i, ds.train_j]
        z_cont_avg_obs = (np.asarray(zs_c, dtype=np.float64) / float(int(zc_c)))[ds.train_i, ds.train_j]
        final_bank_np = np.asarray(bk_c, dtype=np.float64)
    else:
        z_cont_final_obs = z_final_obs.copy()
        z_cont_avg_obs = z_short_obs.copy()
        final_bank_np = np.asarray(state.bank, dtype=np.float64)

    wall = time.perf_counter() - t0

    # Last-third direct particle-cloud test predictions
    log_tail = math.log(float(tail_cnt))
    bank_pi = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt = np.where(ds.test_y == 1, bank_lpy, bank_lpn)

    # Short-window particle-cloud test predictions
    log_short = math.log(float(max(short_cnt, 1)))
    short_pi = np.asarray(state.pi_test_short_sum, dtype=np.float64) / float(max(short_cnt, 1))
    short_lpy = np.asarray(state.lse_yea_short, dtype=np.float64) - log_short
    short_lpn = np.asarray(state.lse_nay_short, dtype=np.float64) - log_short
    short_lpt = np.where(ds.test_y == 1, short_lpy, short_lpn)

    # Single final snapshot predictions
    fx, fb, fa = final_bank_np[:, :I], final_bank_np[:, I : I + J], final_bank_np[:, I + J :]
    m_snap = fx[:, ds.test_i] * fb[:, ds.test_j] - fa[:, ds.test_j]
    snap_pi = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_snap)), axis=0), dtype=np.float64)
    snap_lpy = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpn = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpt = np.where(ds.test_y == 1, snap_lpy, snap_lpn)

    out_dict: Dict[str, Any] = {
        "N": N,
        "T": T,
        "s_it": s_it,
        "T_cont": T_cont,
        "block_every": block_every,
        "L": L,
        "z_floor": z_floor,
        "lam_ramp_start": lam_start,
        "lam_ramp_frac": float(config.lam_ramp_frac),
        "gain_a": gain_a,
        "gain_b": gain_b,
        "gain_power": gain_power,
        "step_size_frozen": float(jnp.exp(state.log_step)),
        "sigma_x_med_frozen": float(np.median(np.asarray(state.sigma[:I]))),
        "z_bar_min": float(np.min(z_bar_obs)),
        "z_cont_min": float(np.min(z_cont_final_obs)),
        "n_z_bar_floored": int(np.sum(z_bar_obs < z_floor)) if z_floor > 0 else 0,
        "wall_seconds": float(wall),
        "history": history,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": np.log(np.maximum(z_bar_obs, 1e-300)),
        "z_short_avg_obs": z_short_obs,
        "log_z_short_avg_obs": np.log(np.maximum(z_short_obs, 1e-300)),
        "z_final_obs": z_final_obs,
        "log_z_final_obs": np.log(np.maximum(z_final_obs, 1e-300)),
        "z_cont_final_obs": z_cont_final_obs,
        "log_z_cont_final_obs": np.log(np.maximum(z_cont_final_obs, 1e-300)),
        "z_cont_avg_obs": z_cont_avg_obs,
        "log_z_cont_avg_obs": np.log(np.maximum(z_cont_avg_obs, 1e-300)),
        "bank_pi_hat_test": bank_pi,
        "bank_log_pi_yea_test": bank_lpy,
        "bank_log_pi_nay_test": bank_lpn,
        "bank_log_p_true_test": bank_lpt,
        "short_pi_hat_test": short_pi,
        "short_log_pi_yea_test": short_lpy,
        "short_log_pi_nay_test": short_lpn,
        "short_log_p_true_test": short_lpt,
        "snap_pi_hat_test": snap_pi,
        "snap_log_pi_yea_test": snap_lpy,
        "snap_log_pi_nay_test": snap_lpn,
        "snap_log_p_true_test": snap_lpt,
        "final_bank": final_bank_np,
        "gpu_wall_seconds": float(gpu_wall_cum) if record_online_trace else float(wall),
        "online_trace": (
            build_rollcall_online_trace(
                lpt_blocks, wall_blocks, chunk_size=chunk_size,
                window_mode="last_third", log_p_true_init=lpt_init_np,
                pi_blocks=pi_blocks, pi_init=pi_init_np, y_test=ds.test_y,
            )
            if record_online_trace else None
        ),
    }
    if save_tail_n > 0 and tail_draws_buf:
        th_tail = np.concatenate(tail_draws_buf, axis=0)[:save_tail_n]
        out_dict["tail_x_draws"] = th_tail[:, :I]
        out_dict["tail_beta_draws"] = th_tail[:, I : I + J]
        out_dict["tail_alpha_draws"] = th_tail[:, I + J :]
    return out_dict
