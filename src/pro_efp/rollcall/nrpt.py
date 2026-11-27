"""Independent Non-Reversible Parallel Tempering (NRPT-HMC) evaluator for multimodal frozen Q_z."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.special import logsumexp

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.solvers import (
    INV_SQRT_2PI,
    ThetaState,
    build_diag_metric,
)
from pro_efp.sgra.evaluator import compute_rank_split_rhat_and_bulk_ess


@dataclass(frozen=True)
class NRPTConfig:
    n_replicates: int = 4       # independent PT ladders (for Rhat, L.4 bias, split-panel gap)
    n_temps: int = 32           # rungs from tau_min to 1.0
    tau_min: float = 0.35       # cold enough to mix fast (Rhat ~ 1.01) while minimizing barrier
    n_leapfrog: int = 5
    n_warmup_adapt: int = 300   # adapt eps + equal-swap-rate ladder
    n_warmup_equil: int = 300   # equilibrate frozen ladder
    n_keep: int = 2_000         # kept DEO rounds at tau = 1.0 per replicate
    target_accept: float = 0.8
    item_prec: float = 1.0
    lam_scale: float = 1.0
    chunk_size: int = 100
    seed: int = 0


class _RungCache(NamedTuple):
    theta: ThetaState
    psi: jnp.ndarray            # scalar unscaled psi_z(theta)
    log_pri: jnp.ndarray        # scalar log pi(theta)
    g_psi: ThetaState           # grad psi_z(theta)
    g_pri: ThetaState           # grad log pi(theta)
    p_mat: jnp.ndarray          # (I, J)
    log_p_mat: jnp.ndarray      # (I, J)


def _eval_split(
    th: ThetaState,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    item_prec: float,
) -> _RungCache:
    """Evaluate psi_z, log_pi, and their separate gradients so tempering tau*psi + log_pi is swap-invariant."""
    m = th.x[:, None] * th.beta[None, :] - th.alpha[None, :]
    u = s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    log_p_mat = jax.scipy.special.log_ndtr(u)
    psi = jnp.sum(p_mat * inv_z_mat)

    log_pri = -0.5 * jnp.sum(th.x * th.x) - 0.5 * item_prec * (
        jnp.sum(th.beta * th.beta) + jnp.sum(th.alpha * th.alpha)
    )

    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (s_mat * inv_z_mat) * phi
    g_psi = ThetaState(
        x=w @ th.beta,
        beta=w.T @ th.x,
        alpha=-jnp.sum(w, axis=0),
    )
    g_pri = ThetaState(
        x=-th.x,
        beta=-item_prec * th.beta,
        alpha=-item_prec * th.alpha,
    )
    return _RungCache(
        theta=th,
        psi=psi,
        log_pri=log_pri,
        g_psi=g_psi,
        g_pri=g_pri,
        p_mat=p_mat,
        log_p_mat=log_p_mat,
    )


def _adapt_ladder_syed(taus: np.ndarray, mean_swap_acc: np.ndarray) -> np.ndarray:
    """Syed et al. (2022) equal-rejection-rate temperature schedule update."""
    R = len(taus)
    rej = np.clip(1.0 - np.asarray(mean_swap_acc, dtype=np.float64), 1e-4, 0.999)
    cum = np.concatenate([[0.0], np.cumsum(rej)])
    total_lam = float(cum[-1])
    if total_lam <= 1e-8:
        return taus.copy()
    targets = np.linspace(0.0, total_lam, R)
    new_taus = np.interp(targets, cum, taus)
    new_taus[0] = float(taus[0])
    new_taus[-1] = 1.0
    # Ensure strict monotonicity
    for r in range(1, R - 1):
        new_taus[r] = max(new_taus[r], new_taus[r - 1] + 1e-5)
    return new_taus


def run_nrpt_frozen_eval(
    ds: RollcallDataset,
    log_z_obs: np.ndarray,
    init_draws_pool: Tuple[np.ndarray, np.ndarray, np.ndarray],
    m_inv: Dict[str, np.ndarray],
    eps_init: float,
    label: str = "solver",
    config: NRPTConfig = NRPTConfig(),
) -> Dict[str, Any]:
    """Run K_rep independent DEO NRPT-HMC ladders targeting frozen Q_z at tau=1.0."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    R = int(config.n_temps)
    assert R >= 4 and R % 2 == 0
    K_rep = int(config.n_replicates)
    L = int(config.n_leapfrog)
    item_prec = float(config.item_prec)
    lam_scale = float(config.lam_scale)
    target_acc = float(config.target_accept)
    chunk_size = int(config.chunk_size)
    assert config.n_keep % chunk_size == 0

    metric = build_diag_metric(m_inv)
    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)

    log_z_obs_np = np.asarray(log_z_obs, dtype=np.float64)
    inv_z_mat_np = np.zeros((I, J), dtype=np.float64)
    inv_z_mat_np[ds.train_i, ds.train_j] = lam_scale * np.exp(-log_z_obs_np)
    inv_z_mat = jnp.asarray(inv_z_mat_np, dtype=jnp.float64)

    def hmc_rung_step(rc: _RungCache, tau: jnp.ndarray, eps: jnp.ndarray, key: jax.Array):
        kx, kb, ka, kacc = jr.split(key, 4)
        ux = jr.normal(kx, shape=(I,), dtype=jnp.float64)
        ub = jr.normal(kb, shape=(J,), dtype=jnp.float64)
        ua = jr.normal(ka, shape=(J,), dtype=jnp.float64)
        kin0 = 0.5 * (jnp.sum(ux * ux) + jnp.sum(ub * ub) + jnp.sum(ua * ua))
        lq0 = tau * rc.psi + rc.log_pri
        h0 = -lq0 + kin0

        half_eps = 0.5 * eps
        gx0 = tau * rc.g_psi.x + rc.g_pri.x
        gb0 = tau * rc.g_psi.beta + rc.g_pri.beta
        ga0 = tau * rc.g_psi.alpha + rc.g_pri.alpha
        ux_c = ux + half_eps * (metric.sigma_x * gx0)
        ub_c = ub + half_eps * (metric.sigma_beta * gb0)
        ua_c = ua + half_eps * (metric.sigma_alpha * ga0)

        def lf_body(carry, idx):
            th_c, ux_, ub_, ua_ = carry
            th_n = ThetaState(
                x=th_c.x + eps * (metric.sigma_x * ux_),
                beta=th_c.beta + eps * (metric.sigma_beta * ub_),
                alpha=th_c.alpha + eps * (metric.sigma_alpha * ua_),
            )
            rc_n = _eval_split(th_n, s_mat, inv_z_mat, item_prec)
            sm = jnp.where(idx == (L - 1), half_eps, eps)
            gxn = tau * rc_n.g_psi.x + rc_n.g_pri.x
            gbn = tau * rc_n.g_psi.beta + rc_n.g_pri.beta
            gan = tau * rc_n.g_psi.alpha + rc_n.g_pri.alpha
            return (
                th_n,
                ux_ + sm * (metric.sigma_x * gxn),
                ub_ + sm * (metric.sigma_beta * gbn),
                ua_ + sm * (metric.sigma_alpha * gan),
            ), rc_n

        (_, uxp, ubp, uap), rc_hist = jax.lax.scan(
            lf_body, (rc.theta, ux_c, ub_c, ua_c), jnp.arange(L)
        )
        rc_p = jax.tree_util.tree_map(lambda a: a[-1], rc_hist)
        lqp = tau * rc_p.psi + rc_p.log_pri
        kinp = 0.5 * (jnp.sum(uxp * uxp) + jnp.sum(ubp * ubp) + jnp.sum(uap * uap))
        h_p = -lqp + kinp

        log_a = h0 - h_p
        valid = (
            jnp.isfinite(log_a)
            & jnp.isfinite(lqp)
            & jnp.all(jnp.isfinite(rc_p.theta.x))
            & jnp.all(jnp.isfinite(rc_p.theta.beta))
            & jnp.all(jnp.isfinite(rc_p.theta.alpha))
        )
        ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc = jr.uniform(kacc, dtype=jnp.float64) < ap
        rc_next = jax.tree_util.tree_map(lambda p_v, c_v: jnp.where(acc, p_v, c_v), rc_p, rc)
        return rc_next, ap

    # DEO adjacent swap pass on a single ladder of R rungs
    def deo_swap_pass(
        ladder: _RungCache,
        idx_track: jnp.ndarray,  # (R,) replica origin index for round-trip tracking
        taus: jnp.ndarray,       # (R,)
        parity: jnp.ndarray,     # 0 for even (0-1, 2-3, ...), 1 for odd (1-2, 3-4, ...)
        key: jax.Array,
    ):
        # Compute acceptance probs for all R-1 adjacent pairs
        d_tau = taus[1:] - taus[:-1]               # (R-1,)
        d_psi = ladder.psi[:-1] - ladder.psi[1:]   # (R-1,)
        log_a = d_tau * d_psi
        ap_all = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        u = jr.uniform(key, shape=(R - 1,), dtype=jnp.float64)
        pair_active = (jnp.arange(R - 1) % 2) == parity
        do_swap = pair_active & (u < ap_all)  # (R-1,)

        # Build permutation perm[r] = partner if swapped else r
        perm = jnp.arange(R, dtype=jnp.int32)
        swap_left = jnp.concatenate([do_swap, jnp.array([False])])   # r swaps with r+1
        swap_right = jnp.concatenate([jnp.array([False]), do_swap])  # r swaps with r-1
        perm = jnp.where(swap_left, perm + 1, jnp.where(swap_right, perm - 1, perm))

        ladder_n = jax.tree_util.tree_map(lambda arr: arr[perm], ladder)
        idx_n = idx_track[perm]
        return ladder_n, idx_n, jnp.where(pair_active, ap_all, 0.0), pair_active.astype(jnp.float64)

    @jax.jit
    def run_adapt_stage(ladder0: _RungCache, taus: jnp.ndarray, log_eps0: jnp.ndarray, rng_key: jax.Array):
        def body(carry, step_idx):
            lad, le, swap_sum, swap_cnt = carry
            k_hmc, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            ks = jr.split(k_hmc, R)
            eps_c = jnp.exp(le)
            lad_m, hmc_accs = jax.vmap(hmc_rung_step, in_axes=(0, 0, None, 0))(lad, taus, eps_c, ks)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = deo_swap_pass(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            ma = jnp.mean(hmc_accs)
            eta = 0.08 / jnp.power(1.0 + step_idx.astype(jnp.float64) / 40.0, 0.6)
            le_n = jnp.clip(le + eta * (ma - target_acc), math.log(1e-4), math.log(5.0))
            return (lad_n, le_n, swap_sum + sw_ap, swap_cnt + sw_act), ma

        (lad_f, le_f, sw_sum, sw_cnt), hmc_h = jax.lax.scan(
            body,
            (ladder0, log_eps0, jnp.zeros(R - 1, dtype=jnp.float64), jnp.zeros(R - 1, dtype=jnp.float64)),
            jnp.arange(config.n_warmup_adapt),
        )
        mean_sw = sw_sum / jnp.maximum(sw_cnt, 1.0)
        return lad_f, le_f, mean_sw, jnp.mean(hmc_h[-50:])

    rep_x_idx = jnp.asarray(np.linspace(0, I - 1, min(16, I), dtype=np.int32))
    rep_b_idx = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))
    rep_a_idx = jnp.asarray(np.linspace(0, J - 1, min(16, J), dtype=np.int32))

    @jax.jit
    def run_equil_stage(ladder0: _RungCache, taus: jnp.ndarray, eps: jnp.ndarray, rng_key: jax.Array):
        def body(lad, step_idx):
            k_hmc, k_sw = jr.split(jr.fold_in(rng_key, step_idx))
            ks = jr.split(k_hmc, R)
            lad_m, hmc_accs = jax.vmap(hmc_rung_step, in_axes=(0, 0, None, 0))(lad, taus, eps, ks)
            parity = (step_idx % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = deo_swap_pass(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return lad_n, (jnp.mean(hmc_accs), sw_ap, sw_act)

        lad_f, (acc_h, sw_ap_h, sw_act_h) = jax.lax.scan(body, ladder0, jnp.arange(config.n_warmup_equil))
        mean_sw = jnp.sum(sw_ap_h, axis=0) / jnp.maximum(jnp.sum(sw_act_h, axis=0), 1.0)
        return lad_f, jnp.mean(acc_h), mean_sw

    class _RepAcc(NamedTuple):
        ladder: _RungCache
        visited_cold: jnp.ndarray   # (R,) bool: replica currently moving from cold->hot or hot->cold
        rt_count: jnp.ndarray       # int64 completed cold->hot->cold round trips
        sum_p: jnp.ndarray          # (I, J) at tau=1.0
        sum_p2: jnp.ndarray         # (I, J) at tau=1.0
        lse_p: jnp.ndarray          # (I, J) at tau=1.0
        sum_pi_test: jnp.ndarray    # (n_test,) at tau=1.0
        lse_yea_test: jnp.ndarray   # (n_test,)
        lse_nay_test: jnp.ndarray   # (n_test,)
        swap_sum: jnp.ndarray       # (R-1,)
        swap_cnt: jnp.ndarray       # (R-1,)

    @jax.jit
    def run_prod_chunk(acc0: _RepAcc, taus: jnp.ndarray, eps: jnp.ndarray, rng_key: jax.Array, step_offset: jnp.ndarray):
        def body(acc: _RepAcc, local_idx):
            step_idx = step_offset + local_idx
            k_hmc, k_sw = jr.split(jr.fold_in(rng_key, local_idx))
            ks = jr.split(k_hmc, R)
            lad_m, hmc_accs = jax.vmap(hmc_rung_step, in_axes=(0, 0, None, 0))(acc.ladder, taus, eps, ks)
            parity = (step_idx % 2).astype(jnp.int32)
            # Track round trips: flag[r] = 1 means replica last touched cold (r=R-1), 0 means last touched hot (r=0)
            lad_n, vc_swapped, sw_ap, sw_act = deo_swap_pass(lad_m, acc.visited_cold, taus, parity, k_sw)
            # If replica at hot end (0) came from cold (1), that's half-trip -> set 0
            # If replica at cold end (R-1) came from hot (0), that completes a round trip -> increment rt_count and set 1
            completed_rt = jnp.where(vc_swapped[R - 1] == 0, jnp.int64(1), jnp.int64(0))
            vc_n = vc_swapped.at[0].set(jnp.int32(0)).at[R - 1].set(jnp.int32(1))

            # Collect cold rung (r = R - 1, tau = 1.0)
            cold_p = lad_n.p_mat[R - 1]
            cold_lp = lad_n.log_p_mat[R - 1]
            cold_x = lad_n.theta.x[R - 1]
            cold_b = lad_n.theta.beta[R - 1]
            cold_a = lad_n.theta.alpha[R - 1]
            cold_lq = lad_n.psi[R - 1] + lad_n.log_pri[R - 1]

            m_te = cold_x[te_i] * cold_b[te_j] - cold_a[te_j]
            sum_pi_n = acc.sum_pi_test + jax.scipy.special.ndtr(m_te)
            lse_y_n = jnp.logaddexp(acc.lse_yea_test, jax.scipy.special.log_ndtr(m_te))
            lse_n_n = jnp.logaddexp(acc.lse_nay_test, jax.scipy.special.log_ndtr(-m_te))

            diag_vec = jnp.concatenate(
                [jnp.array([cold_lq], dtype=jnp.float64), cold_x[rep_x_idx], cold_b[rep_b_idx], cold_a[rep_a_idx]]
            )
            acc_n = _RepAcc(
                ladder=lad_n,
                visited_cold=vc_n,
                rt_count=acc.rt_count + completed_rt,
                sum_p=acc.sum_p + cold_p,
                sum_p2=acc.sum_p2 + cold_p * cold_p,
                lse_p=jnp.logaddexp(acc.lse_p, cold_lp),
                sum_pi_test=sum_pi_n,
                lse_yea_test=lse_y_n,
                lse_nay_test=lse_n_n,
                swap_sum=acc.swap_sum + sw_ap,
                swap_cnt=acc.swap_cnt + sw_act,
            )
            return acc_n, (hmc_accs[R - 1], diag_vec)

        acc_f, (cold_accs, diag_h) = jax.lax.scan(body, acc0, jnp.arange(chunk_size))
        return acc_f, jnp.mean(cold_accs), diag_h

    # Run K_rep independent NRPT replicates (each initialized from R distinct IDEAL-1D draws)
    x_pool, b_pool, a_pool = init_draws_pool
    n_pool = int(x_pool.shape[0])

    # Shared ladder calibration on replicate 0, then frozen identical ladder across all K_rep replicates
    key = jr.key(77_000 + int(config.seed))
    taus_np = np.linspace(float(config.tau_min), 1.0, R, dtype=np.float64)

    def _init_ladder(rep_idx: int) -> _RungCache:
        idx = (np.floor(np.linspace(0, n_pool - 1, R, endpoint=False)).astype(np.int64) + rep_idx * 17) % n_pool
        th = ThetaState(
            x=jnp.asarray(x_pool[idx], dtype=jnp.float64),
            beta=jnp.asarray(b_pool[idx], dtype=jnp.float64),
            alpha=jnp.asarray(a_pool[idx], dtype=jnp.float64),
        )
        return jax.jit(jax.vmap(lambda t: _eval_split(t, s_mat, inv_z_mat, item_prec)))(th)

    # Two rounds of Syed ladder adaptation on replicate 0
    lad_cal = _init_ladder(0)
    le_cal = jnp.float64(math.log(max(eps_init, 1e-4)))
    for _ in range(2):
        key, k_ad = jr.split(key)
        lad_cal, le_cal, mean_sw_j, _ = run_adapt_stage(lad_cal, jnp.asarray(taus_np), le_cal, k_ad)
        jax.block_until_ready(mean_sw_j)
        taus_np = _adapt_ladder_syed(taus_np, np.asarray(mean_sw_j, dtype=np.float64))
    eps_prod = float(jnp.exp(le_cal))
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    eps_prod_j = jnp.float64(eps_prod)

    mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    log_mu_reps = np.empty((K_rep, ds.n_train), dtype=np.float64)
    sum_p2_tot = np.zeros(ds.n_train, dtype=np.float64)
    sum_pi_tot = np.zeros(ds.n_test, dtype=np.float64)
    lse_yea_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    lse_nay_tot = np.full(ds.n_test, -np.inf, dtype=np.float64)
    diag_reps = []
    cold_accs_all = []
    min_swaps = []
    mean_swaps = []
    rt_counts = []
    final_cold_x = []

    n_chunks = config.n_keep // chunk_size
    for rep in range(K_rep):
        lad_r = lad_cal if rep == 0 else _init_ladder(rep)
        key, k_eq = jr.split(key)
        lad_r, _, _ = run_equil_stage(lad_r, taus_j, eps_prod_j, k_eq)
        acc_r = _RepAcc(
            ladder=lad_r,
            visited_cold=jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0)),
            rt_count=jnp.int64(0),
            sum_p=jnp.zeros((I, J), dtype=jnp.float64),
            sum_p2=jnp.zeros((I, J), dtype=jnp.float64),
            lse_p=jnp.full((I, J), -jnp.inf, dtype=jnp.float64),
            sum_pi_test=jnp.zeros((ds.n_test,), dtype=jnp.float64),
            lse_yea_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
            lse_nay_test=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
            swap_sum=jnp.zeros((R - 1,), dtype=jnp.float64),
            swap_cnt=jnp.zeros((R - 1,), dtype=jnp.float64),
        )
        rep_diags = []
        for ch_i in range(n_chunks):
            key, k_ch = jr.split(key)
            acc_r, ca_j, d_c = run_prod_chunk(acc_r, taus_j, eps_prod_j, k_ch, jnp.int64(ch_i * chunk_size))
            jax.block_until_ready(ca_j)
            cold_accs_all.append(float(ca_j))
            rep_diags.append(np.asarray(d_c, dtype=np.float64))

        mu_reps[rep] = np.asarray(acc_r.sum_p, dtype=np.float64)[ds.train_i, ds.train_j] / float(config.n_keep)
        log_mu_reps[rep] = np.asarray(acc_r.lse_p, dtype=np.float64)[ds.train_i, ds.train_j] - math.log(float(config.n_keep))
        sum_p2_tot += np.asarray(acc_r.sum_p2, dtype=np.float64)[ds.train_i, ds.train_j]
        sum_pi_tot += np.asarray(acc_r.sum_pi_test, dtype=np.float64)
        lse_yea_tot = np.logaddexp(lse_yea_tot, np.asarray(acc_r.lse_yea_test, dtype=np.float64))
        lse_nay_tot = np.logaddexp(lse_nay_tot, np.asarray(acc_r.lse_nay_test, dtype=np.float64))
        diag_reps.append(np.concatenate(rep_diags, axis=0))
        sw_rates = np.asarray(acc_r.swap_sum / jnp.maximum(acc_r.swap_cnt, 1.0), dtype=np.float64)
        min_swaps.append(float(np.min(sw_rates)))
        mean_swaps.append(float(np.mean(sw_rates)))
        rt_counts.append(int(acc_r.rt_count))
        final_cold_x.append(np.asarray(acc_r.ladder.theta.x[R - 1], dtype=np.float64))

    wall_seconds = time.perf_counter() - t0
    total_draws = K_rep * config.n_keep

    mu_hat = np.mean(mu_reps, axis=0)
    log_mu_hat = logsumexp(log_mu_reps, axis=0) - math.log(float(K_rep))
    diff_log = log_mu_hat - log_z_obs_np
    gap_plugin = float(np.mean(np.expm1(diff_log) - diff_log))

    # Split-panel unbiased gap (first half of replicates vs second half)
    half = K_rep // 2
    lmu_A = logsumexp(log_mu_reps[:half], axis=0) - math.log(float(half))
    lmu_B = logsumexp(log_mu_reps[half:], axis=0) - math.log(float(K_rep - half))
    gap_split_prod = float(0.5 * np.mean(np.expm1(lmu_A - log_z_obs_np) * np.expm1(lmu_B - log_z_obs_np)))

    # Appendix L.4 plug-in bias
    var_mu_hat = np.var(mu_reps, axis=0, ddof=1) / float(K_rep)
    safe_mu2 = np.maximum(mu_hat * mu_hat, 1e-300)
    plugin_bias_direct = float(0.5 * np.mean(var_mu_hat / safe_mu2))

    p2_mean = sum_p2_tot / float(total_draws)
    cv2_obs = np.maximum(p2_mean - mu_hat * mu_hat, 0.0) / safe_mu2
    mean_cv2 = float(np.mean(cv2_obs))

    # MCMC diagnostics across the K_rep independent PT replicates
    diag_arr = np.stack(diag_reps, axis=0)  # (K_rep, n_keep, D_rep)
    rhat_logq, ess_logq = compute_rank_split_rhat_and_bulk_ess(diag_arr[:, :, 0])
    param_rhats, param_esses = [], []
    for d_i in range(1, diag_arr.shape[2]):
        rh, es = compute_rank_split_rhat_and_bulk_ess(diag_arr[:, :, d_i])
        if math.isfinite(rh):
            param_rhats.append(rh)
        if math.isfinite(es):
            param_esses.append(es)
    max_rhat_param = float(max(param_rhats))
    med_ess_param = float(np.median(param_esses))

    log_tot = math.log(float(total_draws))
    pi_hat_test = sum_pi_tot / float(total_draws)
    log_pi_yea_test = lse_yea_tot - log_tot
    log_pi_nay_test = lse_nay_tot - log_tot
    log_p_true_test = np.where(ds.test_y == 1, log_pi_yea_test, log_pi_nay_test)

    print(
        f"[NRPT {label}] R={R} tau0={config.tau_min:.2f} eps={eps_prod:.4f} acc={np.mean(cold_accs_all):.3f} "
        f"swap=[min={min(min_swaps):.2f}, mean={np.mean(mean_swaps):.2f}] RTs={rt_counts} | "
        f"gap={gap_plugin:.3e} L4={plugin_bias_direct:.3e} split={gap_split_prod:.3e} | "
        f"Rhat_lq={rhat_logq:.4f} maxRhat={max_rhat_param:.4f} medESS={med_ess_param:.0f} | t={wall_seconds:.1f}s",
        flush=True,
    )

    return {
        "label": label,
        "n_replicates": K_rep,
        "n_temps": R,
        "tau_min": float(config.tau_min),
        "taus": taus_np.tolist(),
        "eps_prod": eps_prod,
        "cold_accept": float(np.mean(cold_accs_all)),
        "min_swap_rate": float(min(min_swaps)),
        "mean_swap_rate": float(np.mean(mean_swaps)),
        "round_trips_per_rep": rt_counts,
        "gap_plugin": gap_plugin,
        "gap_split_prod": gap_split_prod,
        "gap_bias_corrected": float(gap_plugin - plugin_bias_direct),
        "plugin_bias_direct": plugin_bias_direct,
        "plugin_bias_from_med_ess": float(mean_cv2 / (2.0 * med_ess_param)),
        "mean_cv2": mean_cv2,
        "rhat_logq": float(rhat_logq),
        "ess_logq": float(ess_logq),
        "max_rhat_param": max_rhat_param,
        "med_ess_param": med_ess_param,
        "pi_hat_test": pi_hat_test,
        "log_pi_yea_test": log_pi_yea_test,
        "log_pi_nay_test": log_pi_nay_test,
        "log_p_true_test": log_p_true_test,
        "wall_seconds": float(wall_seconds),
    }
