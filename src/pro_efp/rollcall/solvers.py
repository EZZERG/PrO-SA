"""Float64 JAX GPU solvers for PrO ideal points: Algorithm 1, MFLD, and Fresh-Chain Gap Evaluator."""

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
from scipy.special import logsumexp

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.trace_util import build_rollcall_online_trace
from pro_efp.sgra.evaluator import compute_rank_split_rhat_and_bulk_ess


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
LOG_INV_SQRT_2PI = -0.5 * math.log(2.0 * math.pi)


class ThetaState(NamedTuple):
    x: jnp.ndarray      # (I,) or (N, I) float64
    beta: jnp.ndarray   # (J,) or (N, J) float64
    alpha: jnp.ndarray  # (J,) or (N, J) float64


class DiagMetric(NamedTuple):
    """Diagonal metric M with M^{-1} = diag(v) = IDEAL-1D posterior variances."""
    inv_m_x: jnp.ndarray      # v_x = Var(x)
    inv_m_beta: jnp.ndarray   # v_beta = Var(beta)
    inv_m_alpha: jnp.ndarray  # v_alpha = Var(alpha)
    sigma_x: jnp.ndarray      # sqrt(v_x) = diag(M^{-1/2})
    sigma_beta: jnp.ndarray   # sqrt(v_beta)
    sigma_alpha: jnp.ndarray  # sqrt(v_alpha)


def build_diag_metric(m_inv: Dict[str, np.ndarray], var_floor: float = 1e-8) -> DiagMetric:
    vx = np.maximum(np.asarray(m_inv["x"], dtype=np.float64), var_floor)
    vb = np.maximum(np.asarray(m_inv["beta"], dtype=np.float64), var_floor)
    va = np.maximum(np.asarray(m_inv["alpha"], dtype=np.float64), var_floor)
    return DiagMetric(
        inv_m_x=jnp.asarray(vx, dtype=jnp.float64),
        inv_m_beta=jnp.asarray(vb, dtype=jnp.float64),
        inv_m_alpha=jnp.asarray(va, dtype=jnp.float64),
        sigma_x=jnp.asarray(np.sqrt(vx), dtype=jnp.float64),
        sigma_beta=jnp.asarray(np.sqrt(vb), dtype=jnp.float64),
        sigma_alpha=jnp.asarray(np.sqrt(va), dtype=jnp.float64),
    )


def log_q_and_grad_from_inv_z(
    theta: ThetaState,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    item_prec: float,
) -> Tuple[jnp.ndarray, ThetaState, jnp.ndarray]:
    """Evaluate unnormalized log Q_z(theta) = psi_z(theta) + log pi(theta), its exact analytic
    gradient, and p_mat = Phi(s_ij * m_ij(theta)) on (I, J).

    Here inv_z_mat = (lam / n) / z_ij on O (with lam = n so lam / n = 1) and 0 outside O.
    """
    m = theta.x[:, None] * theta.beta[None, :] - theta.alpha[None, :]
    u = s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    psi = jnp.sum(p_mat * inv_z_mat)

    log_prior = -0.5 * jnp.sum(theta.x * theta.x) - 0.5 * item_prec * (
        jnp.sum(theta.beta * theta.beta) + jnp.sum(theta.alpha * theta.alpha)
    )
    log_q = psi + log_prior

    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (s_mat * inv_z_mat) * phi
    gx = w @ theta.beta - theta.x
    gb = w.T @ theta.x - item_prec * theta.beta
    ga = -jnp.sum(w, axis=0) - item_prec * theta.alpha
    return log_q, ThetaState(x=gx, beta=gb, alpha=ga), p_mat


def log_q_and_grad_from_log_z(
    theta: ThetaState,
    s_mat: jnp.ndarray,
    train_mask: jnp.ndarray,
    log_z_mat: jnp.ndarray,
    item_prec: float,
    lam_scale: float = 1.0,
) -> Tuple[jnp.ndarray, ThetaState, jnp.ndarray, jnp.ndarray]:
    """Log-space stable log Q_z(theta) and gradient for arbitrary positive z (even z < 1e-300).

    Returns (log_q, grad, p_mat, log_p_mat).
    """
    m = theta.x[:, None] * theta.beta[None, :] - theta.alpha[None, :]
    u = s_mat * m
    log_p = jax.scipy.special.log_ndtr(u)
    p_mat = jnp.exp(log_p)
    # Clip log ratio upper bound only against overflow if extreme leapfrog proposal diverges
    ratio_p = jnp.where(train_mask, lam_scale * jnp.exp(log_p - log_z_mat), 0.0)
    psi = jnp.sum(ratio_p)

    log_prior = -0.5 * jnp.sum(theta.x * theta.x) - 0.5 * item_prec * (
        jnp.sum(theta.beta * theta.beta) + jnp.sum(theta.alpha * theta.alpha)
    )
    log_q = psi + log_prior

    log_phi = LOG_INV_SQRT_2PI - 0.5 * m * m
    w = jnp.where(train_mask, lam_scale * s_mat * jnp.exp(log_phi - log_z_mat), 0.0)
    gx = w @ theta.beta - theta.x
    gb = w.T @ theta.x - item_prec * theta.beta
    ga = -jnp.sum(w, axis=0) - item_prec * theta.alpha
    return log_q, ThetaState(x=gx, beta=gb, alpha=ga), p_mat, log_p


# ---------------------------------------------------------------------------
# Algorithm 1: Persistent-particle EFP with 10-step HMC (r_in = 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Alg1Config:
    n_particles: int = 8
    n_iters: int = 20_000
    n_leapfrog: int = 10
    adapt_iters: int = 2_000
    target_accept: float = 0.8
    eps_init: float = 0.1
    z0_floor: float = 0.1
    gain_a: float = 2.0
    gain_b: float = 500.0
    item_prec: float = 0.04  # 1 / 25 (pscl default)
    lam_scale: float = 1.0   # lambda / n (default 1.0 => lambda = n)
    chunk_size: int = 100
    log_every: int = 1_000
    seed: int = 0


class _Alg1Carry(NamedTuple):
    bank: ThetaState        # (N, ...)
    z_mat: jnp.ndarray      # (I, J) float64 (only active on train_mask, 1.0 outside)
    z_tail_sum: jnp.ndarray # (I, J) float64 sum over last third
    pi_test_tail_sum: jnp.ndarray   # (n_test,) float64 diagnostic bank test preds over last third
    lse_yea_tail: jnp.ndarray       # (n_test,) float64
    lse_nay_tail: jnp.ndarray       # (n_test,) float64
    tail_count: jnp.ndarray # int64
    log_eps: jnp.ndarray    # float64 current log step size
    log_eps_avg_sum: jnp.ndarray  # float64 sum of log_eps over [adapt_iters-500, adapt_iters)
    log_eps_avg_cnt: jnp.ndarray  # int64
    step_t: jnp.ndarray     # int64


def run_algorithm1(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv: Dict[str, np.ndarray],
    config: Alg1Config = Alg1Config(),
) -> Dict[str, Any]:
    """Run Algorithm 1 (spec: N=8, r_in=1, L=10 HMC, adapt eps to 0.8 for 2000 iters, T=20000)."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    T = int(config.n_iters)
    L = int(config.n_leapfrog)
    adapt_iters = int(config.adapt_iters)
    avg_start = max(adapt_iters - 500, adapt_iters // 2)
    tail_start = (2 * T) // 3  # last third: t_next in {tail_start + 1, ..., T}
    item_prec = float(config.item_prec)
    target_acc = float(config.target_accept)
    gain_a = float(config.gain_a)
    gain_b = float(config.gain_b)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    metric = build_diag_metric(m_inv)
    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    log_N = math.log(float(N))

    x0, b0, a0 = init_draws
    assert x0.shape == (N, I) and b0.shape == (N, J) and a0.shape == (N, J)
    init_bank = ThetaState(
        x=jnp.asarray(x0, dtype=jnp.float64),
        beta=jnp.asarray(b0, dtype=jnp.float64),
        alpha=jnp.asarray(a0, dtype=jnp.float64),
    )

    # Initial z_0: bank average of p_theta(y_e), floored at 0.1
    def _eval_p_one(th: ThetaState) -> jnp.ndarray:
        m = th.x[:, None] * th.beta[None, :] - th.alpha[None, :]
        return jax.scipy.special.ndtr(s_mat * m)

    p0_mean = jnp.mean(jax.vmap(_eval_p_one)(init_bank), axis=0)
    z0_mat = jnp.where(train_mask, jnp.maximum(p0_mean, float(config.z0_floor)), 1.0)

    def hmc_step_one(
        th: ThetaState,
        key: jax.Array,
        inv_z_mat: jnp.ndarray,
        eps: jnp.ndarray,
    ) -> Tuple[ThetaState, jnp.ndarray, jnp.ndarray]:
        kx, kb, ka, kacc = jr.split(key, 4)
        # Whitened momentum u ~ N(0, I), p = M^{1/2} u, K(u) = 0.5 ||u||^2
        ux = jr.normal(kx, shape=(I,), dtype=jnp.float64)
        ub = jr.normal(kb, shape=(J,), dtype=jnp.float64)
        ua = jr.normal(ka, shape=(J,), dtype=jnp.float64)
        kin0 = 0.5 * (jnp.sum(ux * ux) + jnp.sum(ub * ub) + jnp.sum(ua * ua))

        lq0, g0, p0 = log_q_and_grad_from_inv_z(th, s_mat, inv_z_mat, item_prec)
        h0 = -lq0 + kin0

        half_eps = 0.5 * eps
        # Initial half-step for momentum
        ux_c = ux + half_eps * (metric.sigma_x * g0.x)
        ub_c = ub + half_eps * (metric.sigma_beta * g0.beta)
        ua_c = ua + half_eps * (metric.sigma_alpha * g0.alpha)

        def lf_body(carry, idx):
            th_c, ux_, ub_, ua_ = carry
            th_n = ThetaState(
                x=th_c.x + eps * (metric.sigma_x * ux_),
                beta=th_c.beta + eps * (metric.sigma_beta * ub_),
                alpha=th_c.alpha + eps * (metric.sigma_alpha * ua_),
            )
            lq_n, g_n, p_n = log_q_and_grad_from_inv_z(th_n, s_mat, inv_z_mat, item_prec)
            step_m = jnp.where(idx == (L - 1), half_eps, eps)
            ux_n = ux_ + step_m * (metric.sigma_x * g_n.x)
            ub_n = ub_ + step_m * (metric.sigma_beta * g_n.beta)
            ua_n = ua_ + step_m * (metric.sigma_alpha * g_n.alpha)
            return (th_n, ux_n, ub_n, ua_n), (lq_n, p_n)

        (th_p, ux_p, ub_p, ua_p), (lq_hist, p_hist) = jax.lax.scan(
            lf_body, (th, ux_c, ub_c, ua_c), jnp.arange(L)
        )
        lq_p = lq_hist[-1]
        p_p = p_hist[-1]
        kin_p = 0.5 * (jnp.sum(ux_p * ux_p) + jnp.sum(ub_p * ub_p) + jnp.sum(ua_p * ua_p))
        h_p = -lq_p + kin_p

        log_a = h0 - h_p
        valid = (
            jnp.isfinite(log_a)
            & jnp.isfinite(lq_p)
            & jnp.all(jnp.isfinite(th_p.x))
            & jnp.all(jnp.isfinite(th_p.beta))
            & jnp.all(jnp.isfinite(th_p.alpha))
        )
        acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        accept = jr.uniform(kacc, dtype=jnp.float64) < acc_prob

        th_next = ThetaState(
            x=jnp.where(accept, th_p.x, th.x),
            beta=jnp.where(accept, th_p.beta, th.beta),
            alpha=jnp.where(accept, th_p.alpha, th.alpha),
        )
        p_next = jnp.where(accept, p_p, p0)
        return th_next, p_next, acc_prob

    log_eps_lo = math.log(1e-5)
    log_eps_hi = math.log(50.0)
    lam_scale = float(config.lam_scale)

    @jax.jit
    def run_chunk(carry0: _Alg1Carry, rng_key: jax.Array):
        def body(st: _Alg1Carry, local_idx: jnp.ndarray):
            t = st.step_t  # 0..T-1
            t_f = t.astype(jnp.float64)
            ks = jr.split(jr.fold_in(rng_key, local_idx), N)
            eps_c = jnp.exp(st.log_eps)

            inv_z_mat = jnp.where(train_mask, lam_scale / st.z_mat, 0.0)
            bank_n, p_bank_n, accs = jax.vmap(
                lambda th_k, k_k: hmc_step_one(th_k, k_k, inv_z_mat, eps_c)
            )(st.bank, ks)
            mean_acc = jnp.mean(accs)
            mu_hat_n = jnp.mean(p_bank_n, axis=0)  # (I, J)

            # Recursion: z_{t+1} = (1 - alpha_t) z_t + alpha_t mu_hat_{t+1}, alpha_t = 2 / (t + 500)
            alpha_t = gain_a / (t_f + gain_b)
            z_next = jnp.where(train_mask, (1.0 - alpha_t) * st.z_mat + alpha_t * mu_hat_n, 1.0)

            # Robbins-Monro step-size adaptation over first adapt_iters iterations, then freeze at tail average
            eta_t = 0.05 / jnp.power(1.0 + t_f / 200.0, 0.6)
            log_eps_upd = jnp.clip(st.log_eps + eta_t * (mean_acc - target_acc), log_eps_lo, log_eps_hi)
            in_adapt = t < adapt_iters
            in_avg_win = (t >= avg_start) & (t < adapt_iters)
            avg_sum_n = st.log_eps_avg_sum + jnp.where(in_avg_win, log_eps_upd, 0.0)
            avg_cnt_n = st.log_eps_avg_cnt + jnp.where(in_avg_win, jnp.int64(1), jnp.int64(0))
            is_freeze_step = t == (adapt_iters - 1)
            log_eps_frozen = avg_sum_n / jnp.maximum(avg_cnt_n.astype(jnp.float64), 1.0)
            log_eps_n = jnp.where(
                is_freeze_step,
                log_eps_frozen,
                jnp.where(in_adapt, log_eps_upd, st.log_eps),
            )

            # Average z_{t+1} over the last third: t_next = t + 1 > tail_start
            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            z_tail_sum_n = st.z_tail_sum + jnp.where(in_tail, z_next, 0.0)
            m_te_b = bank_n.x[:, te_i] * bank_n.beta[:, te_j] - bank_n.alpha[:, te_j]
            pi_te_b = jnp.mean(jax.scipy.special.ndtr(m_te_b), axis=0)
            lse_y_b = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te_b), axis=0) - log_N
            lse_n_b = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te_b), axis=0) - log_N
            pi_test_tail_sum_n = st.pi_test_tail_sum + jnp.where(in_tail, pi_te_b, 0.0)
            lse_yea_tail_n = jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y_b), st.lse_yea_tail)
            lse_nay_tail_n = jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n_b), st.lse_nay_tail)
            tail_count_n = st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            st_n = _Alg1Carry(
                bank=bank_n,
                z_mat=z_next,
                z_tail_sum=z_tail_sum_n,
                pi_test_tail_sum=pi_test_tail_sum_n,
                lse_yea_tail=lse_yea_tail_n,
                lse_nay_tail=lse_nay_tail_n,
                tail_count=tail_count_n,
                log_eps=log_eps_n,
                log_eps_avg_sum=avg_sum_n,
                log_eps_avg_cnt=avg_cnt_n,
                step_t=t_next,
            )
            return st_n, (mean_acc, jnp.max(jnp.abs(mu_hat_n - st.z_mat) * train_mask))

        st_f, (accs_c, diffs_c) = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        return st_f, jnp.mean(accs_c), jnp.mean(diffs_c)

    state = _Alg1Carry(
        bank=init_bank,
        z_mat=z0_mat,
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        log_eps=jnp.float64(math.log(float(config.eps_init))),
        log_eps_avg_sum=jnp.float64(0.0),
        log_eps_avg_cnt=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    key = jr.key(10_000 + int(config.seed))
    history = []
    acc_window = []
    frozen_accs = []

    n_chunks = T // chunk_size
    for ch_idx in range(n_chunks):
        key, k_ch = jr.split(key)
        state, mean_acc_j, mean_diff_j = run_chunk(state, k_ch)
        jax.block_until_ready(mean_acc_j)
        cur_step = int(state.step_t)
        acc_val = float(mean_acc_j)
        acc_window.append(acc_val)
        if cur_step > adapt_iters:
            frozen_accs.append(acc_val)

        if cur_step % config.log_every == 0 or cur_step == T:
            z_np = np.asarray(state.z_mat, dtype=np.float64)
            z_obs = z_np[ds.train_mask]
            elapsed = time.perf_counter() - t0
            rec = {
                "step": cur_step,
                "eps": float(jnp.exp(state.log_eps)),
                "accept_rate": float(np.mean(acc_window)),
                "z_min": float(np.min(z_obs)),
                "z_p01": float(np.quantile(z_obs, 0.01)),
                "z_med": float(np.median(z_obs)),
                "mean_max_step_diff": float(mean_diff_j),
                "wall_seconds": float(elapsed),
            }
            history.append(rec)
            print(
                f"[Alg1 N={N}] step={cur_step:5d}/{T} | eps={rec['eps']:.5f} | "
                f"acc={rec['accept_rate']:.3f} | z_min={rec['z_min']:.3e} | t={elapsed:.1f}s",
                flush=True,
            )
            acc_window.clear()

    wall_seconds = time.perf_counter() - t0
    tail_cnt = int(state.tail_count)
    assert tail_cnt == T - tail_start
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_mat = np.where(ds.train_mask, z_bar_mat, 1.0)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    log_z_bar_obs = np.log(z_bar_obs)
    eps_frozen = float(jnp.exp(state.log_eps))
    log_tail = math.log(float(tail_cnt))
    bank_pi_test = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy_test = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn_test = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt_test = np.where(ds.test_y == 1, bank_lpy_test, bank_lpn_test)

    return {
        "method": "Algorithm 1",
        "N": N,
        "T": T,
        "L": L,
        "eps_frozen": eps_frozen,
        "mean_frozen_accept": float(np.mean(frozen_accs)) if frozen_accs else float("nan"),
        "tail_count": tail_cnt,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": log_z_bar_obs,
        "z_bar_mat": z_bar_mat,
        "z_final_obs": np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j],
        "bank_pi_hat_test": bank_pi_test,
        "bank_log_pi_yea_test": bank_lpy_test,
        "bank_log_pi_nay_test": bank_lpn_test,
        "bank_log_p_true_test": bank_lpt_test,
        "final_bank": {
            "x": np.asarray(state.bank.x, dtype=np.float64),
            "beta": np.asarray(state.bank.beta, dtype=np.float64),
            "alpha": np.asarray(state.bank.alpha, dtype=np.float64),
        },
        "history": history,
        "wall_seconds": float(wall_seconds),
    }


# ---------------------------------------------------------------------------
# MFLD: N interacting Langevin particles (N=8 and N=64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MFLDConfig:
    n_particles: int = 8
    n_iters: int = 20_000
    item_prec: float = 0.04
    lam_scale: float = 1.0   # lambda / n
    chunk_size: int = 100
    log_every: int = 2_000
    particle_block: int = 8  # process particles in blocks to bound GPU VRAM
    max_abs_param_bound: float = 1e4
    seed: int = 0


class _MFLDCarry(NamedTuple):
    bank: ThetaState
    z_sum: jnp.ndarray         # (I, J) float64 sum of mu_hat_t over second half
    log_z_lse: jnp.ndarray     # (I, J) float64 logsumexp of log_mu_hat_t over second half
    pi_test_sum: jnp.ndarray   # (n_test,) float64 sum of test Yea probs over second half
    lse_yea_test: jnp.ndarray  # (n_test,) float64 logsumexp of test log Phi(m)
    lse_nay_test: jnp.ndarray  # (n_test,) float64 logsumexp of test log Phi(-m)
    half_count: jnp.ndarray    # int64
    step_t: jnp.ndarray        # int64


def _run_mfld_once(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv: Dict[str, np.ndarray],
    h_step: float,
    config: MFLDConfig,
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Execute one MFLD run at fixed step size h_step; returns dict with diverged flag."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    T = int(config.n_iters)
    half_start = T // 2  # second half: t in {T//2, ..., T-1} (exact T/2 iterates)
    item_prec = float(config.item_prec)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    block = min(N, int(config.particle_block))
    assert N % block == 0
    n_blocks = N // block
    log_N = math.log(float(N))

    metric = build_diag_metric(m_inv)
    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    x0, b0, a0 = init_draws
    assert x0.shape == (N, I) and b0.shape == (N, J) and a0.shape == (N, J)
    init_bank = ThetaState(
        x=jnp.asarray(x0, dtype=jnp.float64),
        beta=jnp.asarray(b0, dtype=jnp.float64),
        alpha=jnp.asarray(a0, dtype=jnp.float64),
    )

    h_j = jnp.float64(h_step)
    sqrt_2h_j = jnp.float64(math.sqrt(2.0 * h_step))

    def _block_log_p(th_b: ThetaState):
        # th_b: (B, ...)
        m_b = th_b.x[:, :, None] * th_b.beta[:, None, :] - th_b.alpha[:, None, :]
        u_b = s_mat[None, :, :] * m_b
        log_p_b = jax.scipy.special.log_ndtr(u_b)
        return jax.scipy.special.logsumexp(log_p_b, axis=0)

    def _block_grad_and_test(th_b: ThetaState, log_mu_t: jnp.ndarray):
        # Compute analytic gradient of psi_{mu_hat_t}(theta^k) + log pi(theta^k) and test preds
        m_b = th_b.x[:, :, None] * th_b.beta[:, None, :] - th_b.alpha[:, None, :]
        log_phi_b = LOG_INV_SQRT_2PI - 0.5 * m_b * m_b
        # Log-space stable ratio (lambda/n) * phi(m_k) / mu_hat_t (zero 0/0 NaNs!)
        lam_scale = float(config.lam_scale)
        w_b = jnp.where(
            train_mask[None, :, :],
            lam_scale * s_mat[None, :, :] * jnp.exp(log_phi_b - log_mu_t[None, :, :]),
            0.0,
        )
        gx_b = jnp.einsum("bij,bj->bi", w_b, th_b.beta) - th_b.x
        gb_b = jnp.einsum("bij,bi->bj", w_b, th_b.x) - item_prec * th_b.beta
        ga_b = -jnp.sum(w_b, axis=1) - item_prec * th_b.alpha

        m_te_b = th_b.x[:, te_i] * th_b.beta[:, te_j] - th_b.alpha[:, te_j]  # (B, n_test)
        p_te_sum = jnp.sum(jax.scipy.special.ndtr(m_te_b), axis=0)
        lse_yea = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te_b), axis=0)
        lse_nay = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te_b), axis=0)
        return ThetaState(x=gx_b, beta=gb_b, alpha=ga_b), p_te_sum, lse_yea, lse_nay

    def _one_mfld_step(st: _MFLDCarry, step_key: jax.Array):
        t = st.step_t
        # Reshape bank to (n_blocks, block, ...)
        bank_blk = ThetaState(
            x=st.bank.x.reshape(n_blocks, block, I),
            beta=st.bank.beta.reshape(n_blocks, block, J),
            alpha=st.bank.alpha.reshape(n_blocks, block, J),
        )

        # Pass 1: log_mu_t = logsumexp_k log_ndtr(u_k) - log(N)
        if n_blocks == 1:
            lse_p = _block_log_p(ThetaState(x=bank_blk.x[0], beta=bank_blk.beta[0], alpha=bank_blk.alpha[0]))
        else:
            def p1_body(acc_lse, th_b):
                return jnp.logaddexp(acc_lse, _block_log_p(th_b)), None
            lse_p, _ = jax.lax.scan(p1_body, jnp.full((I, J), -jnp.inf, dtype=jnp.float64), bank_blk)
        log_mu_t = lse_p - log_N
        mu_t = jnp.exp(log_mu_t)

        # Pass 2: gradients & test predictions
        if n_blocks == 1:
            g_blk, p_te_sum, lse_y, lse_n = _block_grad_and_test(
                ThetaState(x=bank_blk.x[0], beta=bank_blk.beta[0], alpha=bank_blk.alpha[0]),
                log_mu_t,
            )
            grad_all = g_blk
        else:
            def p2_body(acc, th_b):
                p_acc, ly_acc, ln_acc = acc
                g_b, p_b, ly_b, ln_b = _block_grad_and_test(th_b, log_mu_t)
                return (p_acc + p_b, jnp.logaddexp(ly_acc, ly_b), jnp.logaddexp(ln_acc, ln_b)), g_b

            init_p2 = (
                jnp.zeros((ds.n_test,), dtype=jnp.float64),
                jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
                jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
            )
            (p_te_sum, lse_y, lse_n), g_blks = jax.lax.scan(p2_body, init_p2, bank_blk)
            grad_all = ThetaState(
                x=g_blks.x.reshape(N, I),
                beta=g_blks.beta.reshape(N, J),
                alpha=g_blks.alpha.reshape(N, J),
            )

        # Euler-Maruyama Langevin update with metric M (M^{-1} = inv_m, M^{-1/2} = sigma)
        kx, kb, ka = jr.split(step_key, 3)
        xi_x = jr.normal(kx, shape=(N, I), dtype=jnp.float64)
        xi_b = jr.normal(kb, shape=(N, J), dtype=jnp.float64)
        xi_a = jr.normal(ka, shape=(N, J), dtype=jnp.float64)

        bank_next = ThetaState(
            x=st.bank.x + h_j * (grad_all.x * metric.inv_m_x[None, :]) + sqrt_2h_j * (xi_x * metric.sigma_x[None, :]),
            beta=st.bank.beta + h_j * (grad_all.beta * metric.inv_m_beta[None, :]) + sqrt_2h_j * (xi_b * metric.sigma_beta[None, :]),
            alpha=st.bank.alpha + h_j * (grad_all.alpha * metric.inv_m_alpha[None, :]) + sqrt_2h_j * (xi_a * metric.sigma_alpha[None, :]),
        )

        # Second-half averaging (t >= T // 2) over particles and time
        in_half = t >= half_start
        z_sum_n = st.z_sum + jnp.where(in_half, jnp.where(train_mask, mu_t, 0.0), 0.0)
        log_z_lse_n = jnp.where(in_half, jnp.logaddexp(st.log_z_lse, log_mu_t), st.log_z_lse)
        pi_test_sum_n = st.pi_test_sum + jnp.where(in_half, p_te_sum / float(N), 0.0)
        lse_yea_n = jnp.where(in_half, jnp.logaddexp(st.lse_yea_test, lse_y - log_N), st.lse_yea_test)
        lse_nay_n = jnp.where(in_half, jnp.logaddexp(st.lse_nay_test, lse_n - log_N), st.lse_nay_test)
        half_cnt_n = st.half_count + jnp.where(in_half, jnp.int64(1), jnp.int64(0))

        max_abs = jnp.maximum(
            jnp.max(jnp.abs(bank_next.x)),
            jnp.maximum(jnp.max(jnp.abs(bank_next.beta)), jnp.max(jnp.abs(bank_next.alpha))),
        )
        out_aux = (max_abs, jnp.where(te_y_mask, lse_y - log_N, lse_n - log_N), p_te_sum / float(N)) if record_online_trace else max_abs
        return (
            _MFLDCarry(
                bank=bank_next,
                z_sum=z_sum_n,
                log_z_lse=log_z_lse_n,
                pi_test_sum=pi_test_sum_n,
                lse_yea_test=lse_yea_n,
                lse_nay_test=lse_nay_n,
                half_count=half_cnt_n,
                step_t=t + jnp.int64(1),
            ),
            out_aux,
        )

    @jax.jit
    def run_chunk(carry0: _MFLDCarry, rng_key: jax.Array):
        if record_online_trace:
            def body_tr(carry_in, idx):
                st, lpt_acc, pi_acc = carry_in
                st_n, (ma, lpt_step, pi_step) = _one_mfld_step(st, jr.fold_in(rng_key, idx))
                return (st_n, jnp.logaddexp(lpt_acc, lpt_step), pi_acc + pi_step), ma

            lpt_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            pi_init_acc = jnp.zeros((ds.n_test,), dtype=jnp.float64)
            (st_f, lpt_acc_f, pi_acc_f), max_abs_hist = jax.lax.scan(
                body_tr, (carry0, lpt_init_acc, pi_init_acc), jnp.arange(chunk_size)
            )
            lpt_ch = lpt_acc_f - math.log(float(chunk_size))
            pi_ch = pi_acc_f / float(chunk_size)
            return st_f, jnp.max(max_abs_hist), lpt_ch, pi_ch
        def body(st, idx):
            return _one_mfld_step(st, jr.fold_in(rng_key, idx))
        st_f, max_abs_hist = jax.lax.scan(body, carry0, jnp.arange(chunk_size))
        return st_f, jnp.max(max_abs_hist)

    state = _MFLDCarry(
        bank=init_bank,
        z_sum=jnp.zeros((I, J), dtype=jnp.float64),
        log_z_lse=jnp.full((I, J), -jnp.inf, dtype=jnp.float64),
        pi_test_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        half_count=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    key = jr.key(20_000 + N * 37 + int(config.seed))
    history = []
    diverged = False
    n_chunks = T // chunk_size
    lpt_blocks, pi_blocks, wall_blocks = [], [], []
    gpu_wall_cum = 0.0
    lpt_init_np = None
    pi_init_np = None

    if record_online_trace:
        m_te0 = init_bank.x[:, te_i] * init_bank.beta[:, te_j] - init_bank.alpha[:, te_j]
        pi_init_np = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te0), axis=0), dtype=np.float64)
        lpy0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te0), axis=0) - log_N
        lpn0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te0), axis=0) - log_N
        lpt_init_np = np.asarray(jnp.where(te_y_mask, lpy0, lpn0), dtype=np.float64)
        compiled_chunk = run_chunk.lower(state, key).compile()
    else:
        compiled_chunk = run_chunk

    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if record_online_trace:
            state, max_abs_j, lpt_ch_j, pi_ch_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(lpt_ch_j)
            gpu_wall_cum += time.perf_counter() - t_c0
            lpt_blocks.append(np.asarray(lpt_ch_j, dtype=np.float64))
            pi_blocks.append(np.asarray(pi_ch_j, dtype=np.float64))
            wall_blocks.append(float(gpu_wall_cum))
        else:
            state, max_abs_j = compiled_chunk(state, k_ch)
            jax.block_until_ready(max_abs_j)
        max_abs = float(max_abs_j)
        cur_step = int(state.step_t)

        if not math.isfinite(max_abs) or max_abs > config.max_abs_param_bound:
            diverged = True
            print(f"[MFLD N={N}] DIVERGED at step {cur_step} (h={h_step:.3e}, max_abs={max_abs})", flush=True)
            break

        if cur_step % config.log_every == 0 or cur_step == T:
            elapsed = time.perf_counter() - t0
            rec = {
                "step": cur_step,
                "h": float(h_step),
                "max_abs_param": max_abs,
                "wall_seconds": float(elapsed),
            }
            history.append(rec)
            print(
                f"[MFLD N={N}] step={cur_step:5d}/{T} | h={h_step:.3e} | "
                f"max|theta|={max_abs:.2f} | t={elapsed:.1f}s",
                flush=True,
            )

    wall_seconds = time.perf_counter() - t0
    if diverged:
        return {
            "diverged": True,
            "h_used": float(h_step),
            "wall_seconds": float(wall_seconds),
            "history": history,
        }

    half_cnt = int(state.half_count)
    assert half_cnt == T - half_start
    log_half = math.log(float(half_cnt))

    log_z_mat = np.asarray(state.log_z_lse, dtype=np.float64) - log_half
    log_z_mat = np.where(ds.train_mask, log_z_mat, 0.0)
    z_mat = np.asarray(state.z_sum, dtype=np.float64) / float(half_cnt)
    z_mat = np.where(ds.train_mask, z_mat, 1.0)
    z_obs = z_mat[ds.train_i, ds.train_j]
    log_z_obs = log_z_mat[ds.train_i, ds.train_j]

    pi_hat_test = np.asarray(state.pi_test_sum, dtype=np.float64) / float(half_cnt)
    log_pi_yea_test = np.asarray(state.lse_yea_test, dtype=np.float64) - log_half
    log_pi_nay_test = np.asarray(state.lse_nay_test, dtype=np.float64) - log_half
    log_p_true_test = np.where(ds.test_y == 1, log_pi_yea_test, log_pi_nay_test)

    xf_m = np.asarray(state.bank.x, dtype=np.float64)
    bf_m = np.asarray(state.bank.beta, dtype=np.float64)
    af_m = np.asarray(state.bank.alpha, dtype=np.float64)
    m_snap_m = xf_m[:, ds.test_i] * bf_m[:, ds.test_j] - af_m[:, ds.test_j]
    snap_pi_test = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_snap_m)), axis=0), dtype=np.float64)
    snap_lpy_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_snap_m)), axis=0) - log_N, dtype=np.float64)
    snap_lpn_test = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_snap_m)), axis=0) - log_N, dtype=np.float64)
    snap_lpt_test = np.where(ds.test_y == 1, snap_lpy_test, snap_lpn_test)

    return {
        "diverged": False,
        "method": f"MFLD (N={N})",
        "N": N,
        "T": T,
        "h_used": float(h_step),
        "half_count": half_cnt,
        "z_obs": z_obs,
        "log_z_obs": log_z_obs,
        "z_mat": z_mat,
        "log_z_mat": log_z_mat,
        "pi_hat_test": pi_hat_test,
        "log_pi_yea_test": log_pi_yea_test,
        "log_pi_nay_test": log_pi_nay_test,
        "log_p_true_test": log_p_true_test,
        "snap_pi_hat_test": snap_pi_test,
        "snap_log_pi_yea_test": snap_lpy_test,
        "snap_log_pi_nay_test": snap_lpn_test,
        "snap_log_p_true_test": snap_lpt_test,
        "test_acc": float(np.mean((pi_hat_test >= 0.5) == (ds.test_y == 1))),
        "final_bank": {
            "x": xf_m,
            "beta": bf_m,
            "alpha": af_m,
        },
        "history": history,
        "wall_seconds": float(wall_seconds),
        "gpu_wall_seconds": float(gpu_wall_cum) if record_online_trace else float(wall_seconds),
        "online_trace": (
            build_rollcall_online_trace(
                lpt_blocks, wall_blocks, chunk_size=chunk_size,
                window_mode="second_half", log_p_true_init=lpt_init_np,
                pi_blocks=pi_blocks, pi_init=pi_init_np, y_test=ds.test_y,
            )
            if record_online_trace else None
        ),
    }


def run_mfld(
    ds: RollcallDataset,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv: Dict[str, np.ndarray],
    eps_alg1: float,
    config: MFLDConfig = MFLDConfig(),
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Run MFLD with h = eps^2 / 2; halve h once if the run diverges (spec line 107)."""
    h0 = 0.5 * (float(eps_alg1) ** 2)
    res = _run_mfld_once(ds, init_draws, m_inv, h0, config, record_online_trace=record_online_trace)
    res["h_initial"] = h0
    res["h_halved"] = False
    if res["diverged"]:
        h1 = 0.5 * h0
        print(f"[MFLD N={config.n_particles}] Retrying with halved step size h={h1:.3e}", flush=True)
        res = _run_mfld_once(ds, init_draws, m_inv, h1, config, record_online_trace=record_online_trace)
        res["h_initial"] = h0
        res["h_halved"] = True
        if res["diverged"]:
            raise RuntimeError(
                f"MFLD (N={config.n_particles}) diverged even after halving h from {h0:.3e} to {h1:.3e}!"
            )
    return res


# ---------------------------------------------------------------------------
# Fresh-Chain Frozen-z HMC Evaluator (Gap, Appendix L.4 Plug-in Bias, Test Preds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FreshChainConfig:
    n_chains: int = 8
    n_warmup: int = 500
    n_keep: int = 2_000
    n_leapfrog: int = 10
    target_accept: float = 0.8
    item_prec: float = 0.04
    lam_scale: float = 1.0   # lambda / n
    chunk_size: int = 100
    seed: int = 0


class _FreshChainState(NamedTuple):
    theta: ThetaState    # (K, ...)
    log_q: jnp.ndarray   # (K,)
    grad: ThetaState     # (K, ...)
    p_mat: jnp.ndarray   # (K, I, J)
    log_p_mat: jnp.ndarray  # (K, I, J)


def run_fresh_chains_eval(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_draws: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv: Dict[str, np.ndarray],
    eps_init: float,
    label: str = "solver",
    config: FreshChainConfig = FreshChainConfig(),
) -> Dict[str, Any]:
    """Run K=8 fresh HMC chains targeting frozen Q_z (500 warmup + 2000 kept) to estimate:
      - G(z) / lambda (plug-in gap)
      - Appendix L.4 plug-in bias: both direct between-chain (1/2n) sum_e Var(mu_hat_e)/mu_hat_e^2
        and formula mean_e(cv_e^2) / (2 n_eff)
      - Unbiased split-panel product gap (chains 0..3 vs 4..7) and jackknife SE
      - Exact test predictive probabilities (linear and log-space)
      - MCMC diagnostics (rank-normalized split-Rhat, bulk ESS, acceptance rate)
    """
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    K = int(config.n_chains)
    n_warmup = int(config.n_warmup)
    n_keep = int(config.n_keep)
    L = int(config.n_leapfrog)
    item_prec = float(config.item_prec)
    target_acc = float(config.target_accept)
    chunk_size = int(config.chunk_size)
    assert n_keep % chunk_size == 0

    metric = build_diag_metric(m_inv)
    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)

    log_z_obs_np = np.asarray(log_z_obs, dtype=np.float64)
    log_z_mat_np = np.zeros((I, J), dtype=np.float64)
    log_z_mat_np[ds.train_i, ds.train_j] = log_z_obs_np
    log_z_mat = jnp.asarray(log_z_mat_np, dtype=jnp.float64)

    # Check if we can use the fast inv_z path safely (when min(log_z) > -500 -> z > 7e-218)
    lam_scale = float(config.lam_scale)
    use_fast_inv_z = bool(np.min(log_z_obs_np) > -500.0)
    inv_z_mat_np = np.zeros((I, J), dtype=np.float64)
    if use_fast_inv_z:
        inv_z_mat_np[ds.train_i, ds.train_j] = lam_scale * np.exp(-log_z_obs_np)
    inv_z_mat = jnp.asarray(inv_z_mat_np, dtype=jnp.float64)

    def eval_target(th: ThetaState):
        if use_fast_inv_z:
            lq, g, p_m = log_q_and_grad_from_inv_z(th, s_mat, inv_z_mat, item_prec)
            m = th.x[:, None] * th.beta[None, :] - th.alpha[None, :]
            lp_m = jax.scipy.special.log_ndtr(s_mat * m)
            return lq, g, p_m, lp_m
        return log_q_and_grad_from_log_z(th, s_mat, train_mask, log_z_mat, item_prec, lam_scale=lam_scale)

    def hmc_step_frozen(ch: _FreshChainState, key: jax.Array, eps: jnp.ndarray):
        kx, kb, ka, kacc = jr.split(key, 4)
        ux = jr.normal(kx, shape=(I,), dtype=jnp.float64)
        ub = jr.normal(kb, shape=(J,), dtype=jnp.float64)
        ua = jr.normal(ka, shape=(J,), dtype=jnp.float64)
        kin0 = 0.5 * (jnp.sum(ux * ux) + jnp.sum(ub * ub) + jnp.sum(ua * ua))
        h0 = -ch.log_q + kin0

        half_eps = 0.5 * eps
        ux_c = ux + half_eps * (metric.sigma_x * ch.grad.x)
        ub_c = ub + half_eps * (metric.sigma_beta * ch.grad.beta)
        ua_c = ua + half_eps * (metric.sigma_alpha * ch.grad.alpha)

        def lf_body(carry, idx):
            th_c, ux_, ub_, ua_ = carry
            th_n = ThetaState(
                x=th_c.x + eps * (metric.sigma_x * ux_),
                beta=th_c.beta + eps * (metric.sigma_beta * ub_),
                alpha=th_c.alpha + eps * (metric.sigma_alpha * ua_),
            )
            lq_n, g_n, p_n, lp_n = eval_target(th_n)
            step_m = jnp.where(idx == (L - 1), half_eps, eps)
            ux_n = ux_ + step_m * (metric.sigma_x * g_n.x)
            ub_n = ub_ + step_m * (metric.sigma_beta * g_n.beta)
            ua_n = ua_ + step_m * (metric.sigma_alpha * g_n.alpha)
            return (th_n, ux_n, ub_n, ua_n), (lq_n, g_n, p_n, lp_n)

        (th_p, ux_p, ub_p, ua_p), (lq_h, g_h, p_h, lp_h) = jax.lax.scan(
            lf_body, (ch.theta, ux_c, ub_c, ua_c), jnp.arange(L)
        )
        lq_p = lq_h[-1]
        g_p = ThetaState(x=g_h.x[-1], beta=g_h.beta[-1], alpha=g_h.alpha[-1])
        p_p = p_h[-1]
        lp_p = lp_h[-1]
        kin_p = 0.5 * (jnp.sum(ux_p * ux_p) + jnp.sum(ub_p * ub_p) + jnp.sum(ua_p * ua_p))
        h_p = -lq_p + kin_p

        log_a = h0 - h_p
        valid = (
            jnp.isfinite(log_a)
            & jnp.isfinite(lq_p)
            & jnp.all(jnp.isfinite(th_p.x))
            & jnp.all(jnp.isfinite(th_p.beta))
            & jnp.all(jnp.isfinite(th_p.alpha))
        )
        acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        accept = jr.uniform(kacc, dtype=jnp.float64) < acc_prob

        ch_next = _FreshChainState(
            theta=ThetaState(
                x=jnp.where(accept, th_p.x, ch.theta.x),
                beta=jnp.where(accept, th_p.beta, ch.theta.beta),
                alpha=jnp.where(accept, th_p.alpha, ch.theta.alpha),
            ),
            log_q=jnp.where(accept, lq_p, ch.log_q),
            grad=ThetaState(
                x=jnp.where(accept, g_p.x, ch.grad.x),
                beta=jnp.where(accept, g_p.beta, ch.grad.beta),
                alpha=jnp.where(accept, g_p.alpha, ch.grad.alpha),
            ),
            p_mat=jnp.where(accept, p_p, ch.p_mat),
            log_p_mat=jnp.where(accept, lp_p, ch.log_p_mat),
        )
        return ch_next, acc_prob

    # Initialize K chains from distinct IDEAL-1D draws
    x0, b0, a0 = init_draws
    assert x0.shape == (K, I) and b0.shape == (K, J) and a0.shape == (K, J)
    init_th = ThetaState(
        x=jnp.asarray(x0, dtype=jnp.float64),
        beta=jnp.asarray(b0, dtype=jnp.float64),
        alpha=jnp.asarray(a0, dtype=jnp.float64),
    )
    lq0, g0, p0, lp0 = jax.jit(jax.vmap(eval_target))(init_th)
    chains = _FreshChainState(theta=init_th, log_q=lq0, grad=g0, p_mat=p0, log_p_mat=lp0)

    # Warm-up: 500 steps (adapt eps over first 400 steps, freeze at avg of 250..399, run 400..499 frozen)
    adapt_end = min(400, max(n_warmup - 100, n_warmup // 2))
    avg_start = max(adapt_end - 150, adapt_end // 2)
    log_eps_lo = math.log(1e-5)
    log_eps_hi = math.log(50.0)

    @jax.jit
    def run_warmup(ch0: _FreshChainState, log_eps0: jnp.ndarray, rng_key: jax.Array):
        def body(carry, step_idx):
            cc, le, le_sum, le_cnt = carry
            ks = jr.split(jr.fold_in(rng_key, step_idx), K)
            eps_c = jnp.exp(le)
            cn, accs = jax.vmap(lambda c_k, k_k: hmc_step_frozen(c_k, k_k, eps_c))(cc, ks)
            ma = jnp.mean(accs)
            eta = 0.08 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 50.0, 0.6)
            le_upd = jnp.clip(le + eta * (ma - target_acc), log_eps_lo, log_eps_hi)
            in_ad = step_idx < adapt_end
            in_av = (step_idx >= avg_start) & (step_idx < adapt_end)
            le_sum_n = le_sum + jnp.where(in_av, le_upd, 0.0)
            le_cnt_n = le_cnt + jnp.where(in_av, jnp.int64(1), jnp.int64(0))
            is_frz = step_idx == (adapt_end - 1)
            le_frz = le_sum_n / jnp.maximum(le_cnt_n.astype(jnp.float64), 1.0)
            le_n = jnp.where(is_frz, le_frz, jnp.where(in_ad, le_upd, le))
            return (cn, le_n, le_sum_n, le_cnt_n), ma

        (cf, le_f, _, _), acc_hist = jax.lax.scan(
            body,
            (ch0, log_eps0, jnp.float64(0.0), jnp.int64(0)),
            jnp.arange(n_warmup),
        )
        return cf, le_f, acc_hist

    key = jr.key(30_000 + int(config.seed))
    key, k_wu = jr.split(key)
    chains, log_eps_prod, wu_accs = run_warmup(chains, jnp.float64(math.log(max(eps_init, 1e-5))), k_wu)
    jax.block_until_ready(log_eps_prod)
    eps_prod = float(jnp.exp(log_eps_prod))
    wu_tail_acc = float(np.mean(np.asarray(wu_accs[adapt_end:])))

    # Select 24 representative parameters across (x, beta, alpha) for Rhat/ESS diagnostics
    rep_x_idx = jnp.asarray(np.linspace(0, I - 1, min(16, I), dtype=np.int32))
    rep_b_idx = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))
    rep_a_idx = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))

    # Production accumulators
    class _ProdAcc(NamedTuple):
        chains: _FreshChainState
        sum_p_chain: jnp.ndarray   # (K, I, J)
        sum_p2_all: jnp.ndarray    # (I, J)
        lse_p_chain: jnp.ndarray   # (K, I, J)
        sum_pi_test: jnp.ndarray   # (n_test,)
        lse_yea_test: jnp.ndarray  # (n_test,)
        lse_nay_test: jnp.ndarray  # (n_test,)

    eps_prod_j = jnp.float64(eps_prod)

    @jax.jit
    def run_prod_chunk(acc0: _ProdAcc, rng_key: jax.Array):
        def body(acc: _ProdAcc, idx):
            ks = jr.split(jr.fold_in(rng_key, idx), K)
            cn, accs = jax.vmap(lambda c_k, k_k: hmc_step_frozen(c_k, k_k, eps_prod_j))(acc.chains, ks)

            # Update training-vote moment accumulators
            sum_p_n = acc.sum_p_chain + cn.p_mat
            sum_p2_n = acc.sum_p2_all + jnp.sum(cn.p_mat * cn.p_mat, axis=0)
            lse_p_n = jnp.logaddexp(acc.lse_p_chain, cn.log_p_mat)

            # Test predictive probabilities across K chains
            m_te = cn.theta.x[:, te_i] * cn.theta.beta[:, te_j] - cn.theta.alpha[:, te_j]  # (K, n_test)
            sum_pi_te_n = acc.sum_pi_test + jnp.sum(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y_n = jnp.logaddexp(acc.lse_yea_test, jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0))
            lse_n_n = jnp.logaddexp(acc.lse_nay_test, jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0))

            # Diagnostics snapshot (K, 1 + 16 + 16 + 16)
            diag_vec = jnp.concatenate(
                [
                    cn.log_q[:, None],
                    cn.theta.x[:, rep_x_idx],
                    cn.theta.beta[:, rep_b_idx],
                    cn.theta.alpha[:, rep_a_idx],
                ],
                axis=1,
            )
            acc_n = _ProdAcc(
                chains=cn,
                sum_p_chain=sum_p_n,
                sum_p2_all=sum_p2_n,
                lse_p_chain=lse_p_n,
                sum_pi_test=sum_pi_te_n,
                lse_yea_test=lse_y_n,
                lse_nay_test=lse_n_n,
            )
            return acc_n, (jnp.mean(accs), diag_vec)

        acc_f, (acc_hist, diag_hist) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
        return acc_f, jnp.mean(acc_hist), diag_hist

    prod_acc = _ProdAcc(
        chains=chains,
        sum_p_chain=jnp.zeros((K, I, J), dtype=jnp.float64),
        sum_p2_all=jnp.zeros((I, J), dtype=jnp.float64),
        lse_p_chain=jnp.full((K, I, J), -jnp.inf, dtype=jnp.float64),
        sum_pi_test=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
    )

    prod_accs = []
    diag_chunks = []
    n_chunks = n_keep // chunk_size
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        prod_acc, mean_a_j, diag_c = run_prod_chunk(prod_acc, k_ch)
        jax.block_until_ready(mean_a_j)
        prod_accs.append(float(mean_a_j))
        diag_chunks.append(np.asarray(diag_c, dtype=np.float64))

    wall_seconds = time.perf_counter() - t0
    total_draws = K * n_keep

    # Extract per-chain and pooled training vote expectations on O
    mu_chains = np.asarray(prod_acc.sum_p_chain, dtype=np.float64)[:, ds.train_i, ds.train_j] / float(n_keep)  # (K, n)
    log_mu_chains = (
        np.asarray(prod_acc.lse_p_chain, dtype=np.float64)[:, ds.train_i, ds.train_j] - math.log(float(n_keep))
    )
    mu_hat = np.mean(mu_chains, axis=0)  # (n,)
    log_mu_hat = logsumexp(log_mu_chains, axis=0) - math.log(float(K))  # (n,)

    # Plug-in gap G(z)/lambda = (1/n) sum_e [ mu_e/z_e - 1 - log(mu_e/z_e) ]
    diff_log = log_mu_hat - log_z_obs_np
    gap_plugin = float(np.mean(np.expm1(diff_log) - diff_log))

    # Leave-one-chain-out jackknife SE for plug-in gap
    jk_gaps = np.empty(K, dtype=np.float64)
    for k in range(K):
        m = np.arange(K) != k
        lmu_loo = logsumexp(log_mu_chains[m], axis=0) - math.log(float(K - 1))
        d_loo = lmu_loo - log_z_obs_np
        jk_gaps[k] = float(np.mean(np.expm1(d_loo) - d_loo))
    gap_jk_se = float(math.sqrt(((K - 1.0) / float(K)) * np.sum((jk_gaps - np.mean(jk_gaps)) ** 2)))

    # Unbiased two-panel product gap (chains 0..K/2-1 vs K/2..K-1)
    half_K = K // 2
    lmu_A = logsumexp(log_mu_chains[:half_K], axis=0) - math.log(float(half_K))
    lmu_B = logsumexp(log_mu_chains[half_K:], axis=0) - math.log(float(K - half_K))
    rel_A = np.expm1(lmu_A - log_z_obs_np)
    rel_B = np.expm1(lmu_B - log_z_obs_np)
    gap_split_prod = float(0.5 * np.mean(rel_A * rel_B))

    # Appendix L.4 plug-in bias:
    # 1. Exact between-chain variance estimate: (1 / 2n) sum_e Var_hat(mu_hat_e) / mu_hat_e^2
    #    where Var_hat(mu_hat_e) = (1 / K) * sample_var_k(mu_chains[k, e])
    var_mu_hat = np.var(mu_chains, axis=0, ddof=1) / float(K)  # (n,)
    safe_mu2 = np.maximum(mu_hat * mu_hat, 1e-300)
    plugin_bias_direct = float(0.5 * np.mean(var_mu_hat / safe_mu2))

    # 2. Explicit cv_e^2 = Var_{Q_z}(p_e) / mu_e^2 and n_eff from parameter chains
    p2_mean = np.asarray(prod_acc.sum_p2_all, dtype=np.float64)[ds.train_i, ds.train_j] / float(total_draws)
    var_p_obs = np.maximum(p2_mean - mu_hat * mu_hat, 0.0)
    cv2_obs = var_p_obs / safe_mu2
    mean_cv2 = float(np.mean(cv2_obs))

    # MCMC diagnostics: rank-normalized split-Rhat and bulk ESS across the K=8 chains
    diag_arr = np.concatenate(diag_chunks, axis=0).transpose(1, 0, 2)  # (K, n_keep, D_rep)
    rhat_logq, ess_logq = compute_rank_split_rhat_and_bulk_ess(diag_arr[:, :, 0])
    param_rhats = []
    param_esses = []
    for d_i in range(1, diag_arr.shape[2]):
        rh, es = compute_rank_split_rhat_and_bulk_ess(diag_arr[:, :, d_i])
        if math.isfinite(rh):
            param_rhats.append(rh)
        if math.isfinite(es):
            param_esses.append(es)
    max_rhat_param = float(max(param_rhats)) if param_rhats else float("nan")
    med_ess_param = float(np.median(param_esses)) if param_esses else float("nan")
    min_ess_param = float(min(param_esses)) if param_esses else float("nan")

    # Implied n_eff from mean(cv_e^2) / (2 * plugin_bias_direct) and from parameter bulk ESS
    n_eff_implied = float(mean_cv2 / (2.0 * plugin_bias_direct)) if plugin_bias_direct > 0 else float("inf")
    plugin_bias_from_med_ess = float(mean_cv2 / (2.0 * med_ess_param)) if med_ess_param > 0 else float("nan")
    plugin_bias_from_logq_ess = float(mean_cv2 / (2.0 * ess_logq)) if ess_logq > 0 else float("nan")

    # Test predictions from the 8 fresh chains
    log_tot = math.log(float(total_draws))
    pi_hat_test = np.asarray(prod_acc.sum_pi_test, dtype=np.float64) / float(total_draws)
    log_pi_yea_test = np.asarray(prod_acc.lse_yea_test, dtype=np.float64) - log_tot
    log_pi_nay_test = np.asarray(prod_acc.lse_nay_test, dtype=np.float64) - log_tot
    log_p_true_test = np.where(ds.test_y == 1, log_pi_yea_test, log_pi_nay_test)

    # Check reflection-half consistency across final chain states
    x_fin = np.asarray(prod_acc.chains.theta.x, dtype=np.float64)
    ref_x = np.asarray(x0[0], dtype=np.float64)
    fin_corrs = [float(np.corrcoef(x_fin[k], ref_x)[0, 1]) for k in range(K)]

    print(
        f"[Fresh {label}] eps={eps_prod:.5f} | acc={np.mean(prod_accs):.3f} | "
        f"gap={gap_plugin:.3e} | L4_bias={plugin_bias_direct:.3e} (cv2/2neff={plugin_bias_from_med_ess:.3e}) | "
        f"split_gap={gap_split_prod:.3e} | Rhat_lq={rhat_logq:.4f} maxRhat={max_rhat_param:.4f} "
        f"medESS={med_ess_param:.0f} | t={wall_seconds:.1f}s",
        flush=True,
    )

    return {
        "label": label,
        "n_chains": K,
        "n_warmup": n_warmup,
        "n_keep": n_keep,
        "eps_prod": eps_prod,
        "warmup_tail_accept": wu_tail_acc,
        "prod_accept": float(np.mean(prod_accs)),
        "gap_plugin": gap_plugin,
        "gap_jk_se": gap_jk_se,
        "gap_split_prod": gap_split_prod,
        "gap_bias_corrected": float(gap_plugin - plugin_bias_direct),
        "plugin_bias_direct": plugin_bias_direct,
        "plugin_bias_from_med_ess": plugin_bias_from_med_ess,
        "plugin_bias_from_logq_ess": plugin_bias_from_logq_ess,
        "mean_cv2": mean_cv2,
        "n_eff_implied": n_eff_implied,
        "rhat_logq": float(rhat_logq),
        "ess_logq": float(ess_logq),
        "max_rhat_param": max_rhat_param,
        "med_ess_param": med_ess_param,
        "min_ess_param": min_ess_param,
        "min_final_chain_corr": float(min(fin_corrs)),
        "pi_hat_test": pi_hat_test,
        "log_pi_yea_test": log_pi_yea_test,
        "log_pi_nay_test": log_pi_nay_test,
        "log_p_true_test": log_p_true_test,
        "test_acc": float(np.mean((pi_hat_test >= 0.5) == (ds.test_y == 1))),
        "wall_seconds": float(wall_seconds),
    }
