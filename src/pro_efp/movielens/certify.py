"""Multi-Basin Frozen-Q_{z_bar} Certification (§4.1):
  1. Block-NRPT (Primary Certifier): 4 independent DEO Parallel Tempering ladders (2 Panel A, 2 Panel B),
     R = 40 rungs tau_0 = 0.02 -> tau_R = 1.0, Syed ladder adaptation (1,000 sweeps) + 3,000 retained sweeps
     with Block-EFP's full HMC + Moves 1--4 kernel at every rung.
  2. Prior-BG (K = 32 Independent Prior-Started Chains: 16 Panel A, 16 Panel B at tau = 1;
     1,500 warm-up + 500 retained sweeps = 16,000 draws), plus 8-chain Bayes-10 negative control.
  3. Exact Duality-Gap Estimators (G_plug, G_split, G_quad, leave-one-chain-out jackknife SE) and
     rotation-invariant rank-normalized split-Rhat (log q + 32 held-out rating expectations).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.stats import norm as scipy_norm

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.kernels import (
    DualAvgState,
    bipartite_block_hmc_step_pro_tilt,
    bipartite_grid_and_gauge_sweep_pro,
    finalize_welford_sigma,
    gauge_move3_shift_and_translations,
    gauge_move4_per_factor_scale,
    hmc_step_pro_tilt,
    init_dual_avg,
    init_dual_avg_vec,
    init_welford_per_particle,
    update_dual_avg,
    update_dual_avg_vec,
    update_welford_per_particle,
)
from pro_efp.movielens.model import (
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    log_prior,
    ordinal_all_class_probs,
    ordinal_prob_from_scores,
    sample_prior,
)


# ---------------------------------------------------------------------------
# Diagnostics: Rank-Normalized Split-Rhat, Bulk ESS, & Duality Gap Estimators
# ---------------------------------------------------------------------------


def rank_split_rhat_and_ess(chains: np.ndarray) -> Tuple[float, float]:
    """Vehtari et al. (2021) rank-normalized split-Rhat and bulk ESS for shape (M, S)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 8:
        return float("nan"), float("nan")
    M, S = arr.shape
    half = S // 2
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)  # (2M, half)
    m2, n = split.shape
    flat = split.ravel()
    if not np.all(np.isfinite(flat)) or np.std(flat) < 1e-15:
        return 1.0, float(m2 * n)

    # Rank-normalize via Blom's formula
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty_like(flat)
    ranks[order] = np.arange(1, flat.size + 1, dtype=np.float64)
    z = scipy_norm.ppf((ranks - 0.375) / (flat.size + 0.25)).reshape((m2, n))

    chain_means = np.mean(z, axis=1)
    W = float(np.mean(np.var(z, axis=1, ddof=1)))
    B = float(n * np.var(chain_means, ddof=1))
    if W <= 0.0:
        return 1.0, float(m2 * n)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    rhat = math.sqrt(max(var_hat / W, 1.0))

    # Geyer initial positive sequence bulk ESS via FFT autocorrelation
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    zc = z - chain_means[:, None]
    f = np.fft.rfft(zc, n=n_fft, axis=1)
    acf_sum = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :n] / float(n)
    mean_acov = np.mean(acf_sum, axis=0)
    rho = 1.0 - (W - mean_acov) / var_hat
    rho[0] = 1.0
    tau = -1.0
    for k in range(0, n - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    ess = float(m2 * n) / max(tau, 1.0)
    return float(rhat), float(ess)


def _D_L(u: np.ndarray, z_eff: np.ndarray) -> float:
    """Exact Itakura-Saito / log-score Bregman divergence D_L(u, z) = mean(u/z - 1 - log(u/z)) (§4.1)."""
    ratio = np.maximum(u, 1e-300) / np.maximum(z_eff, 1e-300)
    return float(np.mean(ratio - 1.0 - np.log(ratio)))


def summarize_certification(
    ds: MovieLensDataset,
    z_bar: np.ndarray,
    z_floor: float,
    mu_chains: np.ndarray,          # (K, n_train) float64
    P_val_chains: np.ndarray,       # (K, n_val, 5) float64
    P_test_chains: np.ndarray,      # (K, n_test, 5) float64
    diag_chains: np.ndarray,        # (K, S, 33) float64: col 0 = log_q, cols 1..32 = 32 test probs
    label: str,
    wall_seconds: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute all §4.1 duality-gap estimators (plug, split, quad, jackknife SE), R-hat, and NLL."""
    K = int(mu_chains.shape[0])
    assert K >= 2 and K % 2 == 0
    z_eff = np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor))

    half = K // 2
    mu_A = np.mean(mu_chains[:half], axis=0)
    mu_B = np.mean(mu_chains[half:], axis=0)
    mu_hat = 0.5 * (mu_A + mu_B)

    # Exact §4.1 estimators
    g_plug = _D_L(mu_hat, z_eff)
    g_A = _D_L(mu_A, z_eff)
    g_B = _D_L(mu_B, z_eff)
    g_split = 2.0 * g_plug - 0.5 * (g_A + g_B)
    g_quad = float(0.5 * np.mean((mu_A / z_eff - 1.0) * (mu_B / z_eff - 1.0)))

    # Leave-one-chain-out jackknife SE for G_plug
    jk_vals = np.empty(K, dtype=np.float64)
    mu_sum = np.sum(mu_chains, axis=0)
    for k in range(K):
        mu_loo = (mu_sum - mu_chains[k]) / float(K - 1)
        jk_vals[k] = _D_L(mu_loo, z_eff)
    g_jk_se = float(math.sqrt(((K - 1.0) / float(K)) * np.sum((jk_vals - np.mean(jk_vals)) ** 2)))

    # Rotation-invariant R-hat over log_q and 32 held-out rating expectations
    rhat_logq, ess_logq = rank_split_rhat_and_ess(diag_chains[:, :, 0])
    probe_rhats, probe_ess = [], []
    for p_i in range(1, diag_chains.shape[2]):
        rh, es = rank_split_rhat_and_ess(diag_chains[:, :, p_i])
        if math.isfinite(rh):
            probe_rhats.append(rh)
        if math.isfinite(es):
            probe_ess.append(es)
    max_rhat_probe = float(max(probe_rhats)) if probe_rhats else float("nan")
    med_rhat_probe = float(np.median(probe_rhats)) if probe_rhats else float("nan")
    med_ess_probe = float(np.median(probe_ess)) if probe_ess else float("nan")

    P_val = np.mean(P_val_chains, axis=0)
    P_test = np.mean(P_test_chains, axis=0)
    val_nll = float(-np.mean(np.log(np.maximum(P_val[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    panel_A_nll = float(-np.mean(np.log(np.maximum(np.mean(P_test_chains[:half], axis=0)[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    panel_B_nll = float(-np.mean(np.log(np.maximum(np.mean(P_test_chains[half:], axis=0)[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))

    out: Dict[str, Any] = {
        "label": label,
        "n_chains": K,
        "z_floor": float(z_floor),
        "gap_plug": g_plug,
        "gap_split": g_split,
        "gap_quad": g_quad,
        "gap_jk_se": g_jk_se,
        "rhat_logq": rhat_logq,
        "ess_logq": ess_logq,
        "max_rhat_probe32": max_rhat_probe,
        "med_rhat_probe32": med_rhat_probe,
        "med_ess_probe32": med_ess_probe,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "panel_A_test_nll": panel_A_nll,
        "panel_B_test_nll": panel_B_nll,
        "P_val": P_val,
        "P_test": P_test,
        "wall_seconds": float(wall_seconds),
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Syed et al. (2022) Non-Reversible PT Temperature Ladder Adaptation
# ---------------------------------------------------------------------------


def _adapt_ladder_syed(taus: np.ndarray, swap_rates: np.ndarray) -> np.ndarray:
    """Equalize rejection barriers Lambda(tau) = int (1 - alpha(tau)) d tau (Syed et al. 2022)."""
    R = len(taus)
    rej = np.clip(1.0 - np.asarray(swap_rates, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    cum_lam = np.concatenate([[0.0], np.cumsum(rej)])
    total_lam = cum_lam[-1]
    if total_lam <= 0.0:
        return taus.copy()
    targets = np.linspace(0.0, total_lam, R)
    new_taus = np.interp(targets, cum_lam, taus)
    new_taus[0] = taus[0]
    new_taus[-1] = taus[-1]
    # Enforce strict monotonicity
    for r in range(1, R - 1):
        new_taus[r] = max(new_taus[r], new_taus[r - 1] + 1e-5)
    for r in range(R - 2, 0, -1):
        new_taus[r] = min(new_taus[r], new_taus[r + 1] - 1e-5)
    return new_taus


# ---------------------------------------------------------------------------
# 1. Block-NRPT Primary Certifier (§4.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockNRPTConfig:
    n_ladders: int = 4               # 2 Panel A, 2 Panel B (§4.1)
    n_temps: int = 40                # R = 40 rungs tau_0=0.02 -> tau_R=1.0 (§4.1)
    tau_min: float = 0.02
    n_adapt_rounds: int = 4
    n_adapt_sweeps_per_round: int = 200
    n_equil_sweeps: int = 200        # total adaptation + equil = 1,000 sweeps (§4.1)
    n_keep: int = 3_000              # 3,000 retained sweeps per ladder (§4.1)
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    hmc_leapfrog: int = 4
    k_grid: int = 4                  # Block-EFP's kernel schedule (HMC every sweep + Moves 1--4 every k_grid)
    n_grid: int = 96
    grid_chunk: int = 48
    n_haar_cols: int = 2
    target_accept: float = 0.65
    eps_init: float = 0.25
    rung_block: int = 1              # 1-rung scan is fastest & lowest VRAM on RTX 4090
    chunk_size: int = 100
    seed: int = 0


class _LadderState(NamedTuple):
    theta: OrdinalParams    # batched (R, ...)
    psi: jnp.ndarray        # (R,) unscaled psi_z = (lam/n) * sum_e p_e / max(z_e, z_floor)
    log_pri: jnp.ndarray    # (R,)


def run_block_nrpt_certification(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    z_bar: np.ndarray,
    config: BlockNRPTConfig = BlockNRPTConfig(),
    label: str = "Block-NRPT",
) -> Dict[str, Any]:
    """Run 4 independent DEO Non-Reversible PT ladders certifying frozen Q_{z_bar} (§4.1)."""
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    R = int(config.n_temps)
    K_lad = int(config.n_ladders)
    assert R >= 4 and R % 2 == 0
    assert K_lad >= 2 and K_lad % 2 == 0
    assert config.n_keep % config.chunk_size == 0

    r_blk = math.gcd(R, max(1, min(R, int(config.rung_block))))
    n_r_blks = R // r_blk

    inv_z_base = jnp.asarray(
        float(config.lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor)),
        dtype=jnp.float64,
    )
    probe_i = jnp.asarray(ds.test_i[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_j = jnp.asarray(ds.test_j[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_y = jnp.asarray(ds.test_y[ds.rhat_probe_idx], dtype=jnp.int32)

    def _eval_unscaled(th: OrdinalParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
        p = ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0)
        return jnp.sum(p * inv_z_base), log_prior(th, prior)

    def _move_all_rungs(lad: _LadderState, taus: jnp.ndarray, eps_r: jnp.ndarray, do_grid: jnp.ndarray, key: jax.Array):
        k_h, k_g = jr.split(key)
        ks_h = jr.split(k_h, R).reshape((n_r_blks, r_blk) + k_h.shape)
        ks_g = jr.split(k_g, R).reshape((n_r_blks, r_blk) + k_g.shape)
        th_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_r_blks, r_blk) + x.shape[1:]), lad.theta)
        tau_blks = taus.reshape((n_r_blks, r_blk))
        eps_blks = eps_r.reshape((n_r_blks, r_blk))

        def one_hmc(th, tau, eps, ki):
            th_n, psi_sc, lpri_n, m_n, p_n, _, ap = hmc_step_pro_tilt(
                th, tau * inv_z_base, sigma_metric, eps, tr, prior, ki, n_leapfrog=config.hmc_leapfrog
            )
            psi_unsc = psi_sc / jnp.maximum(tau, 1e-12)
            return th_n, psi_unsc, lpri_n, m_n, p_n, ap

        def one_grid(th, m_c, p_c, tau, ki):
            th_n, _, p_n, _ = bipartite_grid_and_gauge_sweep_pro(
                th, m_c, p_c, tau * inv_z_base, tr, prior, ki,
                n_grid=config.n_grid, grid_chunk=config.grid_chunk, n_haar_cols=config.n_haar_cols,
            )
            return th_n, jnp.sum(p_n * inv_z_base), log_prior(th_n, prior)

        def blk_body(_, inp):
            b_th, b_tau, b_eps, b_kh, b_kg = inp
            th_h, psi_h, lpri_h, m_h, p_h, ap_h = jax.vmap(one_hmc)(b_th, b_tau, b_eps, b_kh)

            def do_g(args):
                ti, mi, pi, taui, kgi = args

                def p_scan(_, pinp):
                    return None, one_grid(*pinp)

                _, (th_g, psi_g, lpri_g) = jax.lax.scan(p_scan, None, (ti, mi, pi, taui, kgi))
                return th_g, psi_g, lpri_g

            th_f, psi_f, lpri_f = jax.lax.cond(
                do_grid, do_g, lambda x: (x[0], psi_h, lpri_h), (th_h, m_h, p_h, b_tau, b_kg)
            )
            return None, (_LadderState(th_f, psi_f, lpri_f), ap_h)

        _, (lad_blks, ap_blks) = jax.lax.scan(blk_body, None, (th_blks, tau_blks, eps_blks, ks_h, ks_g))
        lad_out = jax.tree_util.tree_map(lambda x: x.reshape((R,) + x.shape[2:]), lad_blks)
        return lad_out, ap_blks.reshape((R,))

    def _deo_swap(lad: _LadderState, flag: jnp.ndarray, taus: jnp.ndarray, parity: jnp.ndarray, key: jax.Array):
        d_tau = taus[1:] - taus[:-1]
        d_psi = lad.psi[:-1] - lad.psi[1:]
        log_a = d_tau * d_psi
        ap_all = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        u = jr.uniform(key, shape=(R - 1,), dtype=jnp.float64)
        pair_active = (jnp.arange(R - 1) % 2) == parity
        do_swap = pair_active & (u < ap_all)

        perm = jnp.arange(R, dtype=jnp.int32)
        swap_l = jnp.concatenate([do_swap, jnp.array([False])])
        swap_r = jnp.concatenate([jnp.array([False]), do_swap])
        perm = jnp.where(swap_l, perm + 1, jnp.where(swap_r, perm - 1, perm))
        return (
            jax.tree_util.tree_map(lambda a: a[perm], lad),
            flag[perm],
            jnp.where(pair_active, ap_all, 0.0),
            pair_active.astype(jnp.float64),
        )

    @jax.jit
    def init_ladder(key: jax.Array) -> _LadderState:
        th = sample_prior(key, I, J, prior, batch=R)
        psi, lpri = jax.vmap(_eval_unscaled)(th)
        return _LadderState(th, psi, lpri)

    @jax.jit
    def run_adapt_round(lad0: _LadderState, da0: DualAvgState, taus: jnp.ndarray, key: jax.Array):
        def body(carry, step_i):
            lad, da, sw_s, sw_c = carry
            k_m, k_sw = jr.split(jr.fold_in(key, step_i))
            eps_r = jnp.exp(da.log_eps)
            do_grid = ((step_i + 1) % config.k_grid) == 0
            lad_m, ap_r = _move_all_rungs(lad, taus, eps_r, do_grid, k_m)
            da_n = jax.vmap(lambda d, a: update_dual_avg(d, a, target_accept=config.target_accept))(da, ap_r)
            parity = (step_i % 2).astype(jnp.int32)
            lad_n, _, sw_ap, sw_act = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return (lad_n, da_n, sw_s + sw_ap, sw_c + sw_act), jnp.mean(ap_r)

        (lad_f, da_f, sw_s, sw_c), aps = jax.lax.scan(
            body,
            (lad0, da0, jnp.zeros(R - 1, dtype=jnp.float64), jnp.zeros(R - 1, dtype=jnp.float64)),
            jnp.arange(config.n_adapt_sweeps_per_round),
        )
        return lad_f, da_f, sw_s / jnp.maximum(sw_c, 1.0), jnp.mean(aps)

    @jax.jit
    def run_equil(lad0: _LadderState, taus: jnp.ndarray, eps_r: jnp.ndarray, key: jax.Array):
        def body(lad, step_i):
            k_m, k_sw = jr.split(jr.fold_in(key, step_i))
            do_grid = ((step_i + 1) % config.k_grid) == 0
            lad_m, _ = _move_all_rungs(lad, taus, eps_r, do_grid, k_m)
            parity = (step_i % 2).astype(jnp.int32)
            lad_n, _, _, _ = _deo_swap(lad_m, jnp.arange(R, dtype=jnp.int32), taus, parity, k_sw)
            return lad_n, None

        lad_f, _ = jax.lax.scan(body, lad0, jnp.arange(config.n_equil_sweeps))
        return lad_f

    class _ProdAcc(NamedTuple):
        lad: _LadderState
        visited_cold: jnp.ndarray
        rt_count: jnp.ndarray
        sum_p: jnp.ndarray
        sum_P_val: jnp.ndarray
        sum_P_test: jnp.ndarray
        swap_sum: jnp.ndarray
        swap_cnt: jnp.ndarray

    @jax.jit
    def run_prod_chunk(acc0: _ProdAcc, taus: jnp.ndarray, eps_r: jnp.ndarray, key: jax.Array, step_offset: jnp.ndarray):
        def body(acc: _ProdAcc, local_i):
            step_i = step_offset + local_i
            k_m, k_sw = jr.split(jr.fold_in(key, local_i))
            do_grid = ((step_i + 1) % config.k_grid) == 0
            lad_m, ap_r = _move_all_rungs(acc.lad, taus, eps_r, do_grid, k_m)
            parity = (step_i % 2).astype(jnp.int32)
            lad_n, vc_sw, sw_ap, sw_act = _deo_swap(lad_m, acc.visited_cold, taus, parity, k_sw)
            done_rt = jnp.where(vc_sw[R - 1] == 0, jnp.int64(1), jnp.int64(0))
            vc_n = vc_sw.at[0].set(jnp.int32(0)).at[R - 1].set(jnp.int32(1))

            # Cold rung (index R - 1, tau = 1.0)
            cold_th = jax.tree_util.tree_map(lambda x: x[R - 1], lad_n.theta)
            cold_lq = lad_n.psi[R - 1] + lad_n.log_pri[R - 1]
            p_tr = ordinal_prob_from_scores(latent_scores(cold_th, tr), tr, sigma0=prior.sigma0)
            P_va = ordinal_all_class_probs(latent_scores(cold_th, va), sigma0=prior.sigma0)
            P_te = ordinal_all_class_probs(latent_scores(cold_th, te), sigma0=prior.sigma0)
            m_pr = te.mu0 + cold_th.a[probe_i] + cold_th.b[probe_j] + jnp.sum(cold_th.U[probe_i] * cold_th.V[probe_j], axis=-1)
            P_pr = ordinal_all_class_probs(m_pr, sigma0=prior.sigma0)
            p_pr = P_pr[jnp.arange(32), probe_y - 1]
            dv = jnp.concatenate([jnp.array([cold_lq], dtype=jnp.float64), p_pr])

            acc_n = _ProdAcc(
                lad=lad_n,
                visited_cold=vc_n,
                rt_count=acc.rt_count + done_rt,
                sum_p=acc.sum_p + p_tr,
                sum_P_val=acc.sum_P_val + P_va,
                sum_P_test=acc.sum_P_test + P_te,
                swap_sum=acc.swap_sum + sw_ap,
                swap_cnt=acc.swap_cnt + sw_act,
            )
            return acc_n, (dv, jnp.mean(ap_r))

        acc_f, (diag_c, aps) = jax.lax.scan(body, acc0, jnp.arange(config.chunk_size))
        return acc_f, diag_c, jnp.mean(aps)

    # Geometric initial ladder from tau_min = 0.02 -> 1.0
    taus_np = np.geomspace(float(config.tau_min), 1.0, R)
    root_key = jr.key(600_000 + int(config.seed) * 1000)
    k_cal, k_reps = jr.split(root_key)
    lad_cal = init_ladder(k_cal)
    # Per-rung DualAvgState (hot rungs need larger eps than cold rungs!)
    eps0_r = float(config.eps_init) / np.sqrt(np.maximum(taus_np, 0.05))
    da_cal = jax.vmap(lambda e: init_dual_avg(e))(jnp.asarray(np.clip(eps0_r, 0.05, 1.5), dtype=jnp.float64))

    for ad_r in range(config.n_adapt_rounds):
        lad_cal, da_cal, sw_j, ap_j = run_adapt_round(
            lad_cal, da_cal, jnp.asarray(taus_np, dtype=jnp.float64), jr.fold_in(k_cal, ad_r + 1)
        )
        jax.block_until_ready(sw_j)
        sw_np = np.asarray(sw_j, dtype=np.float64)
        print(
            f"  [{label}] adapt {ad_r + 1}/{config.n_adapt_rounds} | "
            f"swap=[{sw_np.min():.3f}, {sw_np.mean():.3f}, {sw_np.max():.3f}] "
            f"hmc_acc={float(ap_j):.3f} | elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        taus_np = _adapt_ladder_syed(taus_np, sw_np)

    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    eps_frozen_r = jnp.exp(da_cal.log_eps_bar)
    t_adapt = time.perf_counter() - t0

    mu_reps = np.empty((K_lad, ds.n_train), dtype=np.float64)
    P_val_reps = np.empty((K_lad, ds.n_val, 5), dtype=np.float64)
    P_test_reps = np.empty((K_lad, ds.n_test, 5), dtype=np.float64)
    diag_reps = np.empty((K_lad, config.n_keep, 33), dtype=np.float64)
    rt_counts, min_swaps, mean_swaps = [], [], []
    n_chunks = config.n_keep // config.chunk_size

    for rep in range(K_lad):
        k_ri, k_eq, k_pr = jr.split(jr.fold_in(k_reps, rep), 3)
        lad_r = lad_cal if rep == 0 else init_ladder(k_ri)
        lad_r = run_equil(lad_r, taus_j, eps_frozen_r, k_eq)
        acc_r = _ProdAcc(
            lad=lad_r,
            visited_cold=jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0)),
            rt_count=jnp.int64(0),
            sum_p=jnp.zeros((tr.n,), dtype=jnp.float64),
            sum_P_val=jnp.zeros((va.n, 5), dtype=jnp.float64),
            sum_P_test=jnp.zeros((te.n, 5), dtype=jnp.float64),
            swap_sum=jnp.zeros((R - 1,), dtype=jnp.float64),
            swap_cnt=jnp.zeros((R - 1,), dtype=jnp.float64),
        )
        for ch_i in range(n_chunks):
            acc_r, d_c, ap_c = run_prod_chunk(
                acc_r, taus_j, eps_frozen_r, jr.fold_in(k_pr, ch_i), jnp.int64(ch_i * config.chunk_size)
            )
            jax.block_until_ready(ap_c)
            diag_reps[rep, ch_i * config.chunk_size : (ch_i + 1) * config.chunk_size] = np.asarray(d_c, dtype=np.float64)

        mu_reps[rep] = np.asarray(acc_r.sum_p, dtype=np.float64) / float(config.n_keep)
        P_val_reps[rep] = np.asarray(acc_r.sum_P_val, dtype=np.float64) / float(config.n_keep)
        P_test_reps[rep] = np.asarray(acc_r.sum_P_test, dtype=np.float64) / float(config.n_keep)
        sw_rates = np.asarray(acc_r.swap_sum / jnp.maximum(acc_r.swap_cnt, 1.0), dtype=np.float64)
        min_swaps.append(float(np.min(sw_rates)))
        mean_swaps.append(float(np.mean(sw_rates)))
        rt_counts.append(int(acc_r.rt_count))
        print(
            f"  [{label}] ladder {rep + 1}/{K_lad} done | swap=[{min_swaps[-1]:.2f},{mean_swaps[-1]:.2f}] "
            f"RT={rt_counts[-1]} | elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    wall = time.perf_counter() - t0
    total_rts = int(sum(rt_counts))
    extra = {
        "n_temps": R,
        "tau_min": float(config.tau_min),
        "n_keep": config.n_keep,
        "total_draws": int(K_lad * config.n_keep),
        "taus": taus_np.tolist(),
        "min_swap_rate": float(min(min_swaps)),
        "mean_swap_rate": float(np.mean(mean_swaps)),
        "round_trips_per_ladder": rt_counts,
        "total_round_trips": total_rts,
        "adapt_seconds": float(t_adapt),
    }
    res = summarize_certification(
        ds, z_bar, config.z_floor, mu_reps, P_val_reps, P_test_reps, diag_reps,
        label=label, wall_seconds=wall, extra=extra,
    )
    res["certified"] = bool((res["rhat_logq"] < 1.05) and (total_rts >= 10))
    print(
        f"[{label}] DONE | certified={res['certified']} (Rhat_lq={res['rhat_logq']:.4f}, RTs={total_rts}) | "
        f"G_plug={res['gap_plug']:.3e}, G_split={res['gap_split']:.3e}, G_quad={res['gap_quad']:.3e} (SE={res['gap_jk_se']:.2e}) | "
        f"test NLL={res['test_nll']:.5f} (A={res['panel_A_test_nll']:.5f}, B={res['panel_B_test_nll']:.5f}) | wall={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 2. Prior-BG (K=32 Prior-Started Chains) & Bayes-10 Negative Control (§4.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriorBGConfig:
    n_chains: int = 32              # 16 Panel A, 16 Panel B (§4.1); 8 for Bayes-10 neg control
    n_warmup: int = 1_500
    n_keep: int = 500               # 32 * 500 = 16,000 draws (§4.1)
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    hmc_leapfrog: int = 4
    k_grid: int = 4
    n_grid: int = 96
    grid_chunk: int = 48
    n_haar_cols: int = 2
    target_accept: float = 0.65
    eps_init: float = 0.25
    chain_block: int = 1
    chunk_size: int = 100
    seed: int = 0


def run_prior_bg_certification(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    z_bar: np.ndarray,
    config: PriorBGConfig = PriorBGConfig(),
    init_draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    label: str = "Prior-BG",
) -> Dict[str, Any]:
    """Run K independent chains at tau=1 targeting frozen Q_{z_bar} using HMC + Moves 1--4 (§4.1)."""
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    K = int(config.n_chains)
    assert K >= 2 and K % 2 == 0
    assert config.n_keep % config.chunk_size == 0

    c_blk = math.gcd(K, max(1, min(K, int(config.chain_block))))
    n_c_blks = K // c_blk

    inv_z_sc = jnp.asarray(
        float(config.lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor)),
        dtype=jnp.float64,
    )
    probe_i = jnp.asarray(ds.test_i[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_j = jnp.asarray(ds.test_j[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_y = jnp.asarray(ds.test_y[ds.rhat_probe_idx], dtype=jnp.int32)

    def _step_chains(th_k: OrdinalParams, eps: jnp.ndarray, do_grid: jnp.ndarray, key: jax.Array):
        k_h, k_g = jr.split(key)
        ks_h = jr.split(k_h, K).reshape((n_c_blks, c_blk) + k_h.shape)
        ks_g = jr.split(k_g, K).reshape((n_c_blks, c_blk) + k_g.shape)
        th_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_c_blks, c_blk) + x.shape[1:]), th_k)

        def one_hmc(th, ki):
            th_n, psi_n, lpri_n, m_n, p_n, _, ap = hmc_step_pro_tilt(
                th, inv_z_sc, sigma_metric, eps, tr, prior, ki, n_leapfrog=config.hmc_leapfrog
            )
            return th_n, psi_n, lpri_n, m_n, p_n, ap

        def one_grid(th, m_c, p_c, ki):
            th_n, _, p_n, _ = bipartite_grid_and_gauge_sweep_pro(
                th, m_c, p_c, inv_z_sc, tr, prior, ki,
                n_grid=config.n_grid, grid_chunk=config.grid_chunk, n_haar_cols=config.n_haar_cols,
            )
            return th_n, jnp.sum(p_n * inv_z_sc), log_prior(th_n, prior), p_n

        def blk_body(_, inp):
            b_th, b_kh, b_kg = inp
            th_h, psi_h, lpri_h, m_h, p_h, ap_h = jax.vmap(one_hmc)(b_th, b_kh)

            def do_g(args):
                ti, mi, pi, kgi = args

                def p_scan(_, pinp):
                    return None, one_grid(*pinp)

                _, (th_g, psi_g, lpri_g, p_g) = jax.lax.scan(p_scan, None, (ti, mi, pi, kgi))
                return th_g, psi_g, lpri_g, p_g

            th_f, psi_f, lpri_f, p_f = jax.lax.cond(
                do_grid, do_g, lambda x: (x[0], psi_h, lpri_h, x[2]), (th_h, m_h, p_h, b_kg)
            )
            return None, (th_f, psi_f + lpri_f, p_f, ap_h)

        _, (th_o, lq_o, p_o, ap_o) = jax.lax.scan(blk_body, None, (th_blks, ks_h, ks_g))
        th_out = jax.tree_util.tree_map(lambda x: x.reshape((K,) + x.shape[2:]), th_o)
        return th_out, lq_o.reshape((K,)), p_o.reshape((K, tr.n)), jnp.mean(ap_o)

    @partial(jax.jit, static_argnames=("n_steps",))
    def run_warmup_chunk(th0: OrdinalParams, da0: DualAvgState, key: jax.Array, step_offset: jnp.ndarray, n_steps: int = 100):
        def body(carry, local_i):
            th, da = carry
            step_i = step_offset + local_i
            eps = jnp.exp(da.log_eps)
            do_grid = ((step_i + 1) % config.k_grid) == 0
            th_n, _, _, ap = _step_chains(th, eps, do_grid, jr.fold_in(key, local_i))
            da_n = update_dual_avg(da, ap, target_accept=config.target_accept)
            return (th_n, da_n), ap

        (th_f, da_f), aps = jax.lax.scan(body, (th0, da0), jnp.arange(n_steps))
        return th_f, da_f, jnp.mean(aps)

    class _BGAcc(NamedTuple):
        th: OrdinalParams
        sum_p: jnp.ndarray         # (K, n_train)
        sum_P_val: jnp.ndarray     # (K, n_val, 5)
        sum_P_test: jnp.ndarray    # (K, n_test, 5)

    @jax.jit
    def run_prod_chunk(acc0: _BGAcc, eps_frozen: jnp.ndarray, key: jax.Array, step_offset: jnp.ndarray):
        def body(acc: _BGAcc, local_i):
            step_i = step_offset + local_i
            do_grid = ((step_i + 1) % config.k_grid) == 0
            th_n, lq_n, p_n, ap = _step_chains(acc.th, eps_frozen, do_grid, jr.fold_in(key, local_i))

            def eval_one(th1, lq1):
                P_va = ordinal_all_class_probs(latent_scores(th1, va), sigma0=prior.sigma0)
                P_te = ordinal_all_class_probs(latent_scores(th1, te), sigma0=prior.sigma0)
                m_pr = te.mu0 + th1.a[probe_i] + th1.b[probe_j] + jnp.sum(th1.U[probe_i] * th1.V[probe_j], axis=-1)
                P_pr = ordinal_all_class_probs(m_pr, sigma0=prior.sigma0)
                p_pr = P_pr[jnp.arange(32), probe_y - 1]
                dv = jnp.concatenate([jnp.array([lq1], dtype=jnp.float64), p_pr])
                return P_va, P_te, dv

            # Scan over K chains to avoid materializing (K, n_test, 5) intermediates simultaneously
            def ch_scan(_, inp):
                return None, eval_one(inp[0], inp[1])

            _, (P_va_k, P_te_k, dv_k) = jax.lax.scan(ch_scan, None, (th_n, lq_n))
            acc_n = _BGAcc(
                th=th_n,
                sum_p=acc.sum_p + p_n,
                sum_P_val=acc.sum_P_val + P_va_k,
                sum_P_test=acc.sum_P_test + P_te_k,
            )
            return acc_n, (dv_k, ap)

        acc_f, (diag_c, aps) = jax.lax.scan(body, acc0, jnp.arange(config.chunk_size))
        return acc_f, diag_c, jnp.mean(aps)

    root_key = jr.key(700_000 + int(config.seed) * 1000 + K)
    k_init, k_w, k_p = jr.split(root_key, 3)
    if init_draws is None:
        th = sample_prior(k_init, I, J, prior, batch=K)
    else:
        idx = np.arange(K) % len(init_draws)
        th = OrdinalParams(
            a=jnp.asarray(np.stack([init_draws[i][0] for i in idx], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([init_draws[i][1] for i in idx], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([init_draws[i][2] for i in idx], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([init_draws[i][3] for i in idx], axis=0), dtype=jnp.float64),
        )

    da = init_dual_avg(config.eps_init)
    n_wc = config.n_warmup // 100
    for wc in range(n_wc):
        th, da, ap_w = run_warmup_chunk(th, da, jr.fold_in(k_w, wc), jnp.int32(wc * 100), n_steps=100)
        jax.block_until_ready(ap_w)
    eps_frozen = jnp.exp(da.log_eps_bar)
    t_warm = time.perf_counter() - t0
    print(f"  [{label}] warmup done ({config.n_warmup} sweeps) | eps={float(eps_frozen):.4f} | t={t_warm:.1f}s", flush=True)

    acc = _BGAcc(
        th=th,
        sum_p=jnp.zeros((K, tr.n), dtype=jnp.float64),
        sum_P_val=jnp.zeros((K, va.n, 5), dtype=jnp.float64),
        sum_P_test=jnp.zeros((K, te.n, 5), dtype=jnp.float64),
    )
    diag_list = []
    n_chunks = config.n_keep // config.chunk_size
    for ch_i in range(n_chunks):
        acc, d_c, ap_c = run_prod_chunk(
            acc, eps_frozen, jr.fold_in(k_p, ch_i), jnp.int32(config.n_warmup + ch_i * config.chunk_size)
        )
        jax.block_until_ready(ap_c)
        diag_list.append(np.asarray(d_c, dtype=np.float64))  # (chunk_size, K, 33)

    wall = time.perf_counter() - t0
    diag_chains = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)  # (K, n_keep, 33)
    mu_chains = np.asarray(acc.sum_p, dtype=np.float64) / float(config.n_keep)
    P_val_chains = np.asarray(acc.sum_P_val, dtype=np.float64) / float(config.n_keep)
    P_test_chains = np.asarray(acc.sum_P_test, dtype=np.float64) / float(config.n_keep)

    extra = {
        "n_warmup": config.n_warmup,
        "n_keep": config.n_keep,
        "total_draws": int(K * config.n_keep),
        "eps_frozen": float(eps_frozen),
        "init_source": "prior" if init_draws is None else "bayes10",
        "warmup_seconds": float(t_warm),
    }
    res = summarize_certification(
        ds, z_bar, config.z_floor, mu_chains, P_val_chains, P_test_chains, diag_chains,
        label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] DONE (K={K}, keep={config.n_keep}, init={extra['init_source']}) | "
        f"Rhat_lq={res['rhat_logq']:.4f} maxRhat32={res['max_rhat_probe32']:.4f} | "
        f"G_plug={res['gap_plug']:.3e} G_split={res['gap_split']:.3e} G_quad={res['gap_quad']:.3e} | "
        f"test NLL={res['test_nll']:.5f} | wall={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 3. Bipartite Block-HMC Frozen-Q_z Certifier (Prior Starts & Cloud Starts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BipartiteFrozenQZConfig:
    n_chains: int = 16
    n_warmup: int = 1_000
    n_keep: int = 500
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    hmc_leapfrog: int = 3
    jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.50
    use_welford: bool = True
    welford_emp_weight: float = 0.50
    chunk_size: int = 100
    seed: int = 0


def run_bipartite_frozen_qz(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_map: OrdinalParams,
    z_target: np.ndarray,
    config: BipartiteFrozenQZConfig = BipartiteFrozenQZConfig(),
    init_draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    init_tag: Optional[str] = None,
    label: str = "Bipartite-FrozenQz",
) -> Dict[str, Any]:
    """Sample frozen Q_z with K independent chains using per-user/per-item 11D Block-HMC + Moves 3--4.

    Supports two-start certification (init_draws=None for prior starts vs init_draws=cloud bank).
    Uses two-stage warmup (first half adapts within-chain Welford RMS; second half adapts per-node
    step sizes eps_u (I,), eps_v (J,) with fixed metric), then runs production strictly frozen.
    """
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    K = int(config.n_chains)
    assert K >= 2 and K % 2 == 0
    assert config.n_warmup % 100 == 0 and config.n_keep % config.chunk_size == 0

    z_eff = jnp.maximum(jnp.asarray(z_target, dtype=jnp.float64), config.z_floor)
    inv_z_sc = float(config.lam_over_n) / z_eff

    probe_idx = jnp.asarray(ds.rhat_probe_idx, dtype=jnp.int32)
    probe_i = te.i_idx[probe_idx]
    probe_j = te.j_idx[probe_idx]
    probe_y = te.y_int[probe_idx]

    @jax.jit
    def init_mp(th_k: OrdinalParams):
        def body(_, th1):
            m = latent_scores(th1, tr)
            p = ordinal_prob_from_scores(m, tr, sigma0=prior.sigma0)
            return None, (m, p)

        _, (m_k, p_k) = jax.lax.scan(body, None, th_k)
        return m_k, p_k

    def _step_chains(
        th_k: OrdinalParams,
        m_k: jnp.ndarray,
        p_k: jnp.ndarray,
        sigma_act: OrdinalParams,
        eps_u: jnp.ndarray,
        eps_v: jnp.ndarray,
        do_gauge: jnp.ndarray,
        key: jax.Array,
    ):
        ks = jr.split(key, K)

        def one_chain(_, inp):
            th1, m1, p1, ki = inp
            k_h, k_g3, k_g4 = jr.split(ki, 3)
            th_n, m_n, p_n, ap_u, ap_v = bipartite_block_hmc_step_pro_tilt(
                th1, m1, p1, inv_z_sc, sigma_act, eps_u, eps_v,
                tr, prior, k_h, n_leapfrog=config.hmc_leapfrog, jitter=config.jitter,
            )

            def apply_g(th_in):
                th_g = gauge_move3_shift_and_translations(th_in, prior, k_g3)
                th_g, _ = gauge_move4_per_factor_scale(th_g, prior, k_g4)
                return th_g

            th_n = jax.lax.cond(do_gauge, apply_g, lambda x: x, th_n)
            lq_n = jnp.sum(p_n * inv_z_sc) + log_prior(th_n, prior)
            return None, (th_n, m_n, p_n, lq_n, ap_u, ap_v)

        _, (th_o, m_o, p_o, lq_o, apu_o, apv_o) = jax.lax.scan(one_chain, None, (th_k, m_k, p_k, ks))
        return th_o, m_o, p_o, lq_o, jnp.mean(apu_o, axis=0), jnp.mean(apv_o, axis=0)

    @partial(jax.jit, static_argnames=("n_steps",))
    def run_warmup_chunk(
        th0: OrdinalParams,
        m0: jnp.ndarray,
        p0: jnp.ndarray,
        sigma_act: OrdinalParams,
        da_u0: DualAvgState,
        da_v0: DualAvgState,
        wf0,
        do_wf: jnp.ndarray,
        key: jax.Array,
        step_offset: jnp.ndarray,
        n_steps: int = 100,
    ):
        def body(carry, local_i):
            th, mc, pc, dau, dav, wf = carry
            step_i = step_offset + local_i
            eu = jnp.exp(dau.log_eps)
            ev = jnp.exp(dav.log_eps)
            do_g = ((step_i + 1) % config.k_gauge) == 0
            th_n, m_n, p_n, lq_n, apu, apv = _step_chains(th, mc, pc, sigma_act, eu, ev, do_g, jr.fold_in(key, local_i))
            dau_n = update_dual_avg_vec(dau, apu, target_accept=config.target_accept)
            dav_n = update_dual_avg_vec(dav, apv, target_accept=config.target_accept)
            wf_upd = update_welford_per_particle(wf, th_n)
            wf_n = jax.tree_util.tree_map(lambda a, b: jnp.where(do_wf, a, b), wf_upd, wf)
            return (th_n, m_n, p_n, dau_n, dav_n, wf_n), (jnp.mean(lq_n), jnp.mean(apu), jnp.mean(apv))

        (th_f, m_f, p_f, dau_f, dav_f, wf_f), (lqs, apus, apvs) = jax.lax.scan(
            body, (th0, m0, p0, da_u0, da_v0, wf0), jnp.arange(n_steps)
        )
        return th_f, m_f, p_f, dau_f, dav_f, wf_f, lqs[-1], jnp.mean(apus), jnp.mean(apvs)

    class _Acc(NamedTuple):
        th: OrdinalParams
        m_k: jnp.ndarray
        p_k: jnp.ndarray
        sum_p: jnp.ndarray
        sum_P_val: jnp.ndarray
        sum_P_test: jnp.ndarray

    @jax.jit
    def run_prod_chunk(
        acc0: _Acc,
        sigma_act: OrdinalParams,
        eu_frozen: jnp.ndarray,
        ev_frozen: jnp.ndarray,
        key: jax.Array,
        step_offset: jnp.ndarray,
    ):
        def body(acc: _Acc, local_i):
            step_i = step_offset + local_i
            do_g = ((step_i + 1) % config.k_gauge) == 0
            th_n, m_n, p_n, lq_n, apu, apv = _step_chains(
                acc.th, acc.m_k, acc.p_k, sigma_act, eu_frozen, ev_frozen, do_g, jr.fold_in(key, local_i)
            )

            def eval_one(_, inp):
                th1, lq1 = inp
                P_va = ordinal_all_class_probs(latent_scores(th1, va), sigma0=prior.sigma0)
                P_te = ordinal_all_class_probs(latent_scores(th1, te), sigma0=prior.sigma0)
                m_pr = te.mu0 + th1.a[probe_i] + th1.b[probe_j] + jnp.sum(th1.U[probe_i] * th1.V[probe_j], axis=-1)
                P_pr = ordinal_all_class_probs(m_pr, sigma0=prior.sigma0)
                p_pr = P_pr[jnp.arange(32), probe_y - 1]
                dv = jnp.concatenate([jnp.array([lq1], dtype=jnp.float64), p_pr])
                return None, (P_va, P_te, dv)

            _, (P_va_k, P_te_k, dv_k) = jax.lax.scan(eval_one, None, (th_n, lq_n))
            acc_n = _Acc(
                th=th_n, m_k=m_n, p_k=p_n,
                sum_p=acc.sum_p + p_n,
                sum_P_val=acc.sum_P_val + P_va_k,
                sum_P_test=acc.sum_P_test + P_te_k,
            )
            return acc_n, (dv_k, jnp.mean(apu), jnp.mean(apv))

        acc_f, (diag_c, apus, apvs) = jax.lax.scan(body, acc0, jnp.arange(config.chunk_size))
        return acc_f, diag_c, jnp.mean(apus), jnp.mean(apvs)

    root_key = jr.key(900_000 + int(config.seed) * 1000 + K * 13 + int(round(config.lam_over_n * 100)))
    k_init, k_w, k_p = jr.split(root_key, 3)
    if init_draws is None:
        th = sample_prior(k_init, I, J, prior, batch=K)
        src_name = init_tag or "prior"
    else:
        idx = np.arange(K) % len(init_draws)
        th = OrdinalParams(
            a=jnp.asarray(np.stack([init_draws[i][0] for i in idx], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([init_draws[i][1] for i in idx], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([init_draws[i][2] for i in idx], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([init_draws[i][3] for i in idx], axis=0), dtype=jnp.float64),
        )
        src_name = init_tag or "cloud"

    m_k, p_k = init_mp(th)
    sigma_act = sigma_map
    da_u = init_dual_avg_vec(config.eps_init, (I,))
    da_v = init_dual_avg_vec(config.eps_init, (J,))
    wf = init_welford_per_particle(th)

    n_wc = config.n_warmup // 100
    half_wc = max(1, n_wc // 2)
    lq_trace: List[Dict[str, float]] = []

    for wc in range(n_wc):
        do_wf = config.use_welford and (wc >= 1) and (wc < half_wc)
        th, m_k, p_k, da_u, da_v, wf, lq_end, apu_w, apv_w = run_warmup_chunk(
            th, m_k, p_k, sigma_act, da_u, da_v, wf, jnp.bool_(do_wf),
            jr.fold_in(k_w, wc), jnp.int32(wc * 100), n_steps=100,
        )
        jax.block_until_ready(lq_end)
        sw = (wc + 1) * 100
        lq_trace.append({"sweep": float(sw), "mean_log_q": float(lq_end), "acc_u": float(apu_w), "acc_v": float(apv_w)})
        if (wc + 1) == half_wc:
            if config.use_welford and float(wf.count) > 20.0:
                sigma_act = finalize_welford_sigma(wf, sigma_map, emp_weight=config.welford_emp_weight)
            da_u = init_dual_avg_vec(jnp.exp(da_u.log_eps), (I,))
            da_v = init_dual_avg_vec(jnp.exp(da_v.log_eps), (J,))

    eu_frozen = jnp.exp(da_u.log_eps_bar)
    ev_frozen = jnp.exp(da_v.log_eps_bar)
    t_warm = time.perf_counter() - t0
    print(
        f"  [{label}] warmup done ({config.n_warmup} sw, init={src_name}) | "
        f"eps_u_med={float(jnp.median(eu_frozen)):.4f} eps_v_med={float(jnp.median(ev_frozen)):.4f} | "
        f"log_q={lq_trace[-1]['mean_log_q']:.1f} | t={t_warm:.1f}s",
        flush=True,
    )

    acc = _Acc(
        th=th, m_k=m_k, p_k=p_k,
        sum_p=jnp.zeros((K, tr.n), dtype=jnp.float64),
        sum_P_val=jnp.zeros((K, va.n, 5), dtype=jnp.float64),
        sum_P_test=jnp.zeros((K, te.n, 5), dtype=jnp.float64),
    )
    diag_list = []
    apu_p_list, apv_p_list = [], []
    n_chunks = config.n_keep // config.chunk_size
    for ch_i in range(n_chunks):
        acc, d_c, apu_c, apv_c = run_prod_chunk(
            acc, sigma_act, eu_frozen, ev_frozen,
            jr.fold_in(k_p, ch_i), jnp.int32(config.n_warmup + ch_i * config.chunk_size),
        )
        jax.block_until_ready(apu_c)
        d_np = np.asarray(d_c, dtype=np.float64)
        diag_list.append(d_np)
        apu_p_list.append(float(apu_c))
        apv_p_list.append(float(apv_c))
        sw = config.n_warmup + (ch_i + 1) * config.chunk_size
        lq_trace.append({
            "sweep": float(sw),
            "mean_log_q": float(np.mean(d_np[-1, :, 0])),
            "acc_u": float(apu_c),
            "acc_v": float(apv_c),
        })

    wall = time.perf_counter() - t0
    diag_chains = np.concatenate(diag_list, axis=0).transpose(1, 0, 2)  # (K, n_keep, 33)
    mu_chains = np.asarray(acc.sum_p, dtype=np.float64) / float(config.n_keep)
    P_val_chains = np.asarray(acc.sum_P_val, dtype=np.float64) / float(config.n_keep)
    P_test_chains = np.asarray(acc.sum_P_test, dtype=np.float64) / float(config.n_keep)

    mean_lq_prod = float(np.mean(diag_chains[:, :, 0]))
    sd_lq_prod = float(np.std(np.mean(diag_chains[:, :, 0], axis=1)))
    extra = {
        "sampler": "bipartite_block_hmc",
        "lam_over_n": float(config.lam_over_n),
        "n_warmup": int(config.n_warmup),
        "n_keep": int(config.n_keep),
        "total_draws": int(K * config.n_keep),
        "eps_u_med": float(jnp.median(eu_frozen)),
        "eps_v_med": float(jnp.median(ev_frozen)),
        "acc_u_prod": float(np.mean(apu_p_list)),
        "acc_v_prod": float(np.mean(apv_p_list)),
        "mean_log_q_prod": mean_lq_prod,
        "between_chain_sd_log_q": sd_lq_prod,
        "init_source": src_name,
        "warmup_seconds": float(t_warm),
        "log_q_trace": lq_trace,
    }
    res = summarize_certification(
        ds, z_target, config.z_floor, mu_chains, P_val_chains, P_test_chains, diag_chains,
        label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] DONE (K={K}, keep={config.n_keep}, init={src_name}) | "
        f"log_q={mean_lq_prod:.1f}±{sd_lq_prod:.1f} | "
        f"Rhat_lq={res['rhat_logq']:.4f} maxRhat32={res['max_rhat_probe32']:.4f} | "
        f"G_plug={res['gap_plug']:.3e} G_split={res['gap_split']:.3e} G_quad={res['gap_quad']:.3e} | "
        f"test NLL={res['test_nll']:.5f} | wall={wall:.1f}s",
        flush=True,
    )
    return res
