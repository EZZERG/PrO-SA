"""PrO Solvers for MovieLens-1M (§3.1 & §3.2):
  1. Block-EFP (Algorithm 1 with Bipartite Haar-Rotated Grid-IMH + Preconditioned HMC)
     + EFP-HMC-Only ablation (without Moves 1--2)
     + Two-start check (Bayes-10 initialization vs Prior Pi initialization)
  2. MFLD (McLatchie et al., 2025: Preconditioned Euler-Maruyama with M_diag, h = eps^2 / 2)
  3. PS-MCMC-Joint (McLatchie et al., 2026: Joint N-particle HMC on Theta^N targeting Pi_{n,N})
  4. PS-MCMC-Block (Particle-in-Gibbs updating theta^(p) | theta^(-p) via HMC + Moves 1--4)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.kernels import (
    DualAvgState,
    _pytree_dot,
    _sample_unit_momenta,
    bipartite_grid_and_gauge_sweep_pro,
    bipartite_grid_and_gauge_sweep_ps_cond,
    gauge_move3_shift_and_translations,
    gauge_move4_per_factor_scale,
    hmc_step_pro_tilt,
    hmc_step_ps_cond,
    init_dual_avg,
    update_dual_avg,
)
from pro_efp.movielens.model import (
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    log_prior,
    ordinal_all_class_probs,
    ordinal_prob_from_scores,
    pro_tilt_val_p_and_grad,
    sample_prior,
    sparse_backprop_from_edge_weights,
)


def _stack_saved_draws(
    draws: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], N: int
) -> OrdinalParams:
    idx = np.arange(N) % len(draws)
    return OrdinalParams(
        a=jnp.asarray(np.stack([draws[i][0] for i in idx], axis=0), dtype=jnp.float64),
        b=jnp.asarray(np.stack([draws[i][1] for i in idx], axis=0), dtype=jnp.float64),
        U=jnp.asarray(np.stack([draws[i][2] for i in idx], axis=0), dtype=jnp.float64),
        V=jnp.asarray(np.stack([draws[i][3] for i in idx], axis=0), dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# 1. Block-EFP & EFP-HMC-Only (§3.1, §3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockEFPConfig:
    n_particles: int = 32
    n_iters: int = 20_000
    lam_over_n: float = 1.0          # lambda / n in {0.25, 0.5, 1.0}
    lam_ramp_start: float = 0.30     # ramp 0.3*lam -> lam over 0 <= t < 0.10*T
    lam_ramp_frac: float = 0.10
    adapt_end_frac: float = 0.20     # adapt eps via dual averaging through 0.20*T, then freeze!
    hmc_leapfrog: int = 4
    k_grid: int = 4                  # Moves 1--4 every k_grid iterations
    n_grid: int = 96
    grid_chunk: int = 48
    n_haar_cols: int = 2
    target_accept: float = 0.65
    eps_init: float = 0.25
    gain_a: float = 2.0              # gamma_t = 2 / (t + 500)
    gain_b: float = 500.0
    z_floor: float = 1e-4            # safety floor z_floor = 1e-4 (§2.2)
    z0_n_prior_draws: int = 64       # z_0 from 64 prior draws (§3.1)
    hmc_only: bool = False           # True -> EFP-HMC-Only ablation (skip Moves 1--2, keep HMC + Moves 3--4)
    particle_block: int = 1          # 1-particle scan is fastest & lowest VRAM on RTX 4090 (5.28 ms/call)
    chunk_size: int = 200
    pred_stride: int = 10            # evaluate 5-class val/test cloud every pred_stride iters in last third
    log_every: int = 2_000
    seed: int = 0


def run_block_efp(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    config: BlockEFPConfig = BlockEFPConfig(),
    init_draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    label: str = "Block-EFP",
) -> Dict[str, Any]:
    """Run Algorithm 1 (Block-EFP or EFP-HMC-Only) on MovieLens-1M in strict IEEE float64."""
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    ramp_iters = max(1, int(round(config.lam_ramp_frac * T)))
    adapt_end = max(ramp_iters + 1, int(round(config.adapt_end_frac * T)))
    tail_start = (2 * T) // 3
    z_floor = float(config.z_floor)
    lam_target = float(config.lam_over_n)

    p_blk = math.gcd(N, max(1, min(N, int(config.particle_block))))
    n_p_blks = N // p_blk

    root_key = jr.key(300_000 + int(config.seed) * 1000 + N * 10 + (1 if config.hmc_only else 0))
    k_init, k_z0, k_loop = jr.split(root_key, 3)

    # Initialize particles from Prior Pi (or Bayes-10 draws for two-start check)
    if init_draws is None:
        bank0 = sample_prior(k_init, I, J, prior, batch=N)
    else:
        bank0 = _stack_saved_draws(init_draws, N)

    # Initialize z_0 from 64 prior draws (or from init_draws if two-start check)
    @jax.jit
    def compute_z0(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            th = sample_prior(jr.fold_in(k_in, idx), I, J, prior)
            p = ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0)
            return acc + p, None

        p_sum, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(config.z0_n_prior_draws))
        return p_sum / float(config.z0_n_prior_draws)

    @jax.jit
    def compute_z0_from_bank(bank_in: OrdinalParams) -> jnp.ndarray:
        def body(acc, th):
            p = ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0)
            return acc + p, None

        p_sum, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), bank_in)
        return p_sum / float(N)

    if init_draws is None:
        z0 = compute_z0(k_z0)
    else:
        z0 = compute_z0_from_bank(bank0)
    z0 = jnp.maximum(z0, z_floor)

    # Carry state
    class _Carry(NamedTuple):
        bank: OrdinalParams
        z: jnp.ndarray                 # (n_train,) float64
        z_tail_sum: jnp.ndarray        # (n_train,) float64
        tail_z_cnt: jnp.ndarray        # int64
        P_val_tail_sum: jnp.ndarray    # (n_val, 5) float64
        P_test_tail_sum: jnp.ndarray   # (n_test, 5) float64
        tail_pred_cnt: jnp.ndarray     # int64
        da: DualAvgState
        eps_frozen: jnp.ndarray
        step_t: jnp.ndarray            # int64

    def _hmc_one(th, inv_z_sc, eps, key):
        th_n, _, _, m_n, p_n, _, ap = hmc_step_pro_tilt(
            th, inv_z_sc, sigma_metric, eps, tr, prior, key, n_leapfrog=config.hmc_leapfrog, init_cache=None
        )
        return th_n, m_n, p_n, ap

    def _grid_one(th, m_c, p_c, inv_z_sc, key):
        if config.hmc_only:
            # EFP-HMC-Only ablation (§3.2): skip Moves 1--2, still allow exact gauge Moves 3--4
            k3, k4 = jr.split(key)
            th_n = gauge_move3_shift_and_translations(th, prior, k3)
            th_n, acc_sc = gauge_move4_per_factor_scale(th_n, prior, k4)
            return th_n, p_c, jnp.array([0.0, 0.0, 0.0, 0.0, acc_sc], dtype=jnp.float64)
        th_n, _, p_n, accs = bipartite_grid_and_gauge_sweep_pro(
            th, m_c, p_c, inv_z_sc, tr, prior, key,
            n_grid=config.n_grid, grid_chunk=config.grid_chunk, n_haar_cols=config.n_haar_cols,
        )
        return th_n, p_n, accs

    def _move_bank_one_step(bank: OrdinalParams, inv_z_sc: jnp.ndarray, eps: jnp.ndarray, do_grid: jnp.ndarray, key: jax.Array):
        k_hmc, k_grd = jr.split(key)
        ks_h = jr.split(k_hmc, N)
        ks_g = jr.split(k_grd, N)

        # Reshape bank into (n_p_blks, p_blk, ...) for peak GPU occupancy without OOM
        bank_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_p_blks, p_blk) + x.shape[1:]), bank)
        kh_blks = ks_h.reshape((n_p_blks, p_blk) + ks_h.shape[1:])
        kg_blks = ks_g.reshape((n_p_blks, p_blk) + ks_g.shape[1:])

        def blk_body(p_sum_acc, inp):
            b_th, b_kh, b_kg = inp
            # 1. Every iteration: Preconditioned HMC step (vmap over p_blk)
            th_h, m_h, p_h, ap_h = jax.vmap(lambda ti, ki: _hmc_one(ti, inv_z_sc, eps, ki))(b_th, b_kh)

            # 2. Every k_grid iterations: Moves 1--4 (scan per particle inside block to bound G*n VRAM!)
            def do_grid_blk(args):
                th_in, m_in, p_in, kg_in = args

                def one_p(_, pinp):
                    return None, _grid_one(pinp[0], pinp[1], pinp[2], inv_z_sc, pinp[3])

                _, (th_g, p_g, acc_g) = jax.lax.scan(one_p, None, (th_in, m_in, p_in, kg_in))
                return th_g, p_g, jnp.mean(acc_g, axis=0)

            def skip_grid_blk(args):
                th_in, _, p_in, _ = args
                return th_in, p_in, jnp.zeros((5,), dtype=jnp.float64)

            th_f, p_f, gacc_f = jax.lax.cond(do_grid, do_grid_blk, skip_grid_blk, (th_h, m_h, p_h, b_kg))
            return p_sum_acc + jnp.sum(p_f, axis=0), (th_f, jnp.mean(ap_h), gacc_f)

        p_sum, (th_blks_out, ap_blks, gacc_blks) = jax.lax.scan(
            blk_body, jnp.zeros((tr.n,), dtype=jnp.float64), (bank_blks, kh_blks, kg_blks)
        )
        bank_new = jax.tree_util.tree_map(lambda x: x.reshape((N,) + x.shape[2:]), th_blks_out)
        mu_hat = p_sum / float(N)
        return bank_new, mu_hat, jnp.mean(ap_blks), jnp.mean(gacc_blks, axis=0)

    def _eval_bank_probs(bank: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
        def body(acc, th):
            return acc + ordinal_all_class_probs(latent_scores(th, edges), sigma0=prior.sigma0), None

        P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), bank)
        return P_sum / float(N)

    @jax.jit
    def run_chunk(carry0: _Carry, key_chunk: jax.Array):
        def step_body(c: _Carry, local_i):
            t = c.step_t
            k_step = jr.fold_in(key_chunk, local_i)

            # Linear lambda ramp from 0.3*lam -> lam over 0 <= t < 0.10*T (§3.1)
            frac = jnp.minimum(t.astype(jnp.float64) / float(ramp_iters), 1.0)
            lam_t = lam_target * (config.lam_ramp_start + (1.0 - config.lam_ramp_start) * frac)
            inv_z_sc = lam_t / jnp.maximum(c.z, z_floor)

            # Active eps: dual averaging through t < 0.20*T, frozen thereafter
            in_adapt = t < adapt_end
            eps_use = jnp.where(in_adapt, jnp.exp(c.da.log_eps), c.eps_frozen)
            do_grid = ((t + 1) % config.k_grid) == 0

            bank_n, mu_hat, ap_hmc, g_acc = _move_bank_one_step(c.bank, inv_z_sc, eps_use, do_grid, k_step)

            # Full-batch dual update: z_{t+1} = (1 - gamma_t) z_t + gamma_t * mu_hat, gamma_t = 2 / (t + 500)
            gamma_t = config.gain_a / (t.astype(jnp.float64) + config.gain_b)
            z_n = (1.0 - gamma_t) * c.z + gamma_t * mu_hat

            # Dual averaging update (reset DA averaging right when lambda finishes ramping so frozen eps is exact!)
            is_ramp_end = t == ramp_iters
            da_base = jax.lax.cond(
                is_ramp_end,
                lambda d: init_dual_avg(jnp.exp(d.log_eps)),
                lambda d: d,
                c.da,
            )
            da_upd = update_dual_avg(da_base, ap_hmc, target_accept=config.target_accept)
            da_n = jax.tree_util.tree_map(lambda a, b: jnp.where(in_adapt, a, b), da_upd, c.da)
            eps_frozen_n = jnp.where(t == (adapt_end - 1), jnp.exp(da_n.log_eps_bar), c.eps_frozen)

            # Accumulate z_bar over last third (t + 1 > 2T/3)
            t_next = t + 1
            in_tail = t_next > tail_start
            z_tail_n = jnp.where(in_tail, c.z_tail_sum + z_n, c.z_tail_sum)
            tail_z_cnt_n = c.tail_z_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            # Accumulate cloud_last_third 5-class probabilities every pred_stride steps in last third
            do_pred = in_tail & ((t_next % config.pred_stride) == 0)

            def add_pred(args):
                pv, pt, b_in = args
                return pv + _eval_bank_probs(b_in, va), pt + _eval_bank_probs(b_in, te)

            def skip_pred(args):
                return args[0], args[1]

            P_val_n, P_test_n = jax.lax.cond(do_pred, add_pred, skip_pred, (c.P_val_tail_sum, c.P_test_tail_sum, bank_n))
            tail_pred_cnt_n = c.tail_pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            c_next = _Carry(
                bank=bank_n,
                z=z_n,
                z_tail_sum=z_tail_n,
                tail_z_cnt=tail_z_cnt_n,
                P_val_tail_sum=P_val_n,
                P_test_tail_sum=P_test_n,
                tail_pred_cnt=tail_pred_cnt_n,
                da=da_n,
                eps_frozen=eps_frozen_n,
                step_t=t_next,
            )
            return c_next, (ap_hmc, g_acc, jnp.min(z_n), jnp.mean(z_n < z_floor))

        c_f, (aps, gaccs, zmins, zfls) = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(aps), jnp.sum(gaccs, axis=0), jnp.min(zmins), jnp.max(zfls)

    carry = _Carry(
        bank=bank0,
        z=z0,
        z_tail_sum=jnp.zeros((tr.n,), dtype=jnp.float64),
        tail_z_cnt=jnp.int64(0),
        P_val_tail_sum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_tail_sum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        tail_pred_cnt=jnp.int64(0),
        da=init_dual_avg(config.eps_init),
        eps_frozen=jnp.float64(config.eps_init),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    hmc_acc_hist = []
    grid_acc_sum = np.zeros(5, dtype=np.float64)
    grid_calls = 0

    for ch in range(n_chunks):
        carry, ap_c, gacc_c, zmin_c, zfl_c = run_chunk(carry, jr.fold_in(k_loop, ch))
        jax.block_until_ready(ap_c)
        hmc_acc_hist.append(float(ap_c))
        grid_acc_sum += np.asarray(gacc_c, dtype=np.float64)
        grid_calls += chunk_size // config.k_grid
        cur_step = (ch + 1) * chunk_size
        if cur_step % config.log_every == 0 or cur_step == T:
            eps_cur = float(jnp.exp(carry.da.log_eps)) if cur_step < adapt_end else float(carry.eps_frozen)
            print(
                f"  [{label}] step={cur_step:5d}/{T} | eps={eps_cur:.4f} acc_hmc={float(ap_c):.3f} | "
                f"min_z={float(zmin_c):.3e} frac_floor={float(zfl_c):.2e} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # Export estimators (§3.1)
    tail_z_cnt = max(1, int(carry.tail_z_cnt))
    tail_pred_cnt = max(1, int(carry.tail_pred_cnt))
    z_bar = np.asarray(carry.z_tail_sum, dtype=np.float64) / float(tail_z_cnt)
    z_final = np.asarray(carry.z, dtype=np.float64)
    P_val_avg = np.asarray(carry.P_val_tail_sum, dtype=np.float64) / float(tail_pred_cnt)
    P_test_avg = np.asarray(carry.P_test_tail_sum, dtype=np.float64) / float(tail_pred_cnt)

    # Also compute final snapshot predictions (for diagnostics & particle-splitting anatomy!)
    P_test_snap = np.asarray(jax.jit(lambda b: _eval_bank_probs(b, te))(carry.bank), dtype=np.float64)
    wall = time.perf_counter() - t0

    val_nll = float(-np.mean(np.log(np.maximum(P_val_avg[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test_avg[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    snap_nll = float(-np.mean(np.log(np.maximum(P_test_snap[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    mean_gacc = grid_acc_sum / max(1, grid_calls)
    n_floored_zbar = int(np.sum(z_bar <= z_floor))

    print(
        f"[{label}] DONE (N={N}, T={T}, lam/n={lam_target}) | cloud val NLL={val_nll:.5f} | "
        f"cloud test NLL={test_nll:.5f} (snap={snap_nll:.5f}) | eps_frozen={float(carry.eps_frozen):.4f} | "
        f"min(z_bar)={z_bar.min():.3e} (floored={n_floored_zbar}) | wall={wall:.1f}s",
        flush=True,
    )

    return {
        "method": label,
        "N": N,
        "T": T,
        "lam_over_n": lam_target,
        "hmc_only": bool(config.hmc_only),
        "P_val": P_val_avg,
        "P_test": P_test_avg,
        "P_test_snap": P_test_snap,
        "z_bar": z_bar,
        "z_final": z_final,
        "min_z_bar": float(z_bar.min()),
        "n_floored_zbar": n_floored_zbar,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "snap_nll": snap_nll,
        "eps_frozen": float(carry.eps_frozen),
        "hmc_accept_tail": float(np.mean(hmc_acc_hist[len(hmc_acc_hist) // 3 :])),
        "grid_accept": mean_gacc.tolist(),
        "final_bank": (
            np.asarray(carry.bank.a, dtype=np.float64),
            np.asarray(carry.bank.b, dtype=np.float64),
            np.asarray(carry.bank.U, dtype=np.float64),
            np.asarray(carry.bank.V, dtype=np.float64),
        ),
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# 2. MFLD (McLatchie et al., 2025: Preconditioned Euler-Maruyama, h = eps^2/2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MFLDConfig:
    n_particles: int = 32
    n_iters: int = 20_000
    lam_over_n: float = 1.0
    eps_hmc: float = 0.25         # h = eps_hmc^2 / 2 (§3.2)
    z_floor: float = 1e-4
    particle_block: int = 4
    chunk_size: int = 200
    pred_stride: int = 10
    log_every: int = 2_000
    seed: int = 0


def run_mfld(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    config: MFLDConfig = MFLDConfig(),
    label: str = "MFLD",
) -> Dict[str, Any]:
    """Run MFLD (Preconditioned Euler-Maruyama with M_diag, h = eps^2/2, T=20,000; §3.2).

    Exports second-half particle average (P_val, P_test) and z_bar_MFLD.
    Automatically halves h once if an Euler-Maruyama run diverges.
    """
    h0 = 0.5 * (float(config.eps_hmc) ** 2)
    res = _run_mfld_once(ds, prior, sigma_metric, h0, config, label=label)
    if res["diverged"]:
        h1 = 0.5 * h0
        print(f"  [{label}] Diverged at h={h0:.3e}; retrying with h={h1:.3e}", flush=True)
        res = _run_mfld_once(ds, prior, sigma_metric, h1, config, label=label)
    if res["diverged"]:
        h2 = 0.25 * h0
        print(f"  [{label}] Diverged at h={h1:.3e}; retrying with h={h2:.3e}", flush=True)
        res = _run_mfld_once(ds, prior, sigma_metric, h2, config, label=label)
    return res


def _run_mfld_once(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    h_step: float,
    config: MFLDConfig,
    label: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    half_start = T // 2
    lam_over_n = float(config.lam_over_n)
    z_floor = float(config.z_floor)
    sqrt_2h = math.sqrt(2.0 * h_step)

    p_blk = math.gcd(N, max(1, min(N, int(config.particle_block))))
    n_p_blks = N // p_blk

    # Preconditioner P = M_diag^{-1} = sigma^2, P^{1/2} = sigma
    m_inv = jax.tree_util.tree_map(lambda s: s * s, sigma_metric)

    root_key = jr.key(400_000 + int(config.seed) * 1000 + N * 10)
    k_init, k_loop = jr.split(root_key)
    bank0 = sample_prior(k_init, I, J, prior, batch=N)

    class _MCarry(NamedTuple):
        bank: OrdinalParams
        z_half_sum: jnp.ndarray
        half_z_cnt: jnp.ndarray
        P_val_sum: jnp.ndarray
        P_test_sum: jnp.ndarray
        half_pred_cnt: jnp.ndarray
        step_t: jnp.ndarray

    def _eval_p_mean(bank: OrdinalParams) -> jnp.ndarray:
        bank_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_p_blks, p_blk) + x.shape[1:]), bank)

        def body(acc, b_th):
            ps = jax.vmap(lambda th: ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0))(b_th)
            return acc + jnp.sum(ps, axis=0), None

        p_sum, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), bank_blks)
        return p_sum / float(N)

    def _eval_bank_probs(bank: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
        def body(acc, th):
            return acc + ordinal_all_class_probs(latent_scores(th, edges), sigma0=prior.sigma0), None

        P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), bank)
        return P_sum / float(N)

    @jax.jit
    def run_chunk(carry0: _MCarry, key_chunk: jax.Array):
        def step_body(c: _MCarry, local_i):
            k_step = jr.fold_in(key_chunk, local_i)
            # Leave-in empirical predictive mu_hat(theta_t) (MATH_BLUEPRINT §4)
            mu_hat = _eval_p_mean(c.bank)
            inv_mu_sc = lam_over_n / jnp.maximum(mu_hat, z_floor)

            ks = jr.split(k_step, N).reshape((n_p_blks, p_blk) + k_step.shape)
            bank_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_p_blks, p_blk) + x.shape[1:]), c.bank)

            def euler_one(th, ki):
                # Gradient of psi_{mu_hat}(theta) + log pi(theta)
                g = sparse_backprop_from_edge_weights(
                    -(inv_mu_sc / prior.sigma0)
                    * (
                        jnp.where(tr.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * ((tr.tau_hi - latent_scores(th, tr)) / prior.sigma0) ** 2))
                        - jnp.where(tr.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * ((tr.tau_lo - latent_scores(th, tr)) / prior.sigma0) ** 2))
                    ),
                    th,
                    tr,
                    prior,
                )
                xi = _sample_unit_momenta(ki, th)
                return jax.tree_util.tree_map(
                    lambda t_i, mi, si, gi, xii: t_i + h_step * mi * gi + sqrt_2h * si * xii,
                    th, m_inv, sigma_metric, g, xi,
                )

            def blk_body(_, inp):
                return None, jax.vmap(euler_one)(inp[0], inp[1])

            _, bank_blks_n = jax.lax.scan(blk_body, None, (bank_blks, ks))
            bank_n = jax.tree_util.tree_map(lambda x: x.reshape((N,) + x.shape[2:]), bank_blks_n)

            t_next = c.step_t + 1
            in_half = t_next > half_start
            # Accumulate z_bar_MFLD using mu_hat_t (exact second-half mean)
            z_sum_n = jnp.where(in_half, c.z_half_sum + mu_hat, c.z_half_sum)
            z_cnt_n = c.half_z_cnt + jnp.where(in_half, jnp.int64(1), jnp.int64(0))

            do_pred = in_half & ((t_next % config.pred_stride) == 0)

            def add_pred(args):
                pv, pt, b_in = args
                return pv + _eval_bank_probs(b_in, va), pt + _eval_bank_probs(b_in, te)

            P_val_n, P_test_n = jax.lax.cond(
                do_pred, add_pred, lambda x: (x[0], x[1]), (c.P_val_sum, c.P_test_sum, bank_n)
            )
            pred_cnt_n = c.half_pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            return (
                _MCarry(
                    bank=bank_n,
                    z_half_sum=z_sum_n,
                    half_z_cnt=z_cnt_n,
                    P_val_sum=P_val_n,
                    P_test_sum=P_test_n,
                    half_pred_cnt=pred_cnt_n,
                    step_t=t_next,
                ),
                jnp.min(mu_hat),
            )

        c_f, zmins = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        max_abs = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(c_f.bank.a)), jnp.max(jnp.abs(c_f.bank.b))),
            jnp.maximum(jnp.max(jnp.abs(c_f.bank.U)), jnp.max(jnp.abs(c_f.bank.V))),
        )
        return c_f, jnp.min(zmins), max_abs

    carry = _MCarry(
        bank=bank0,
        z_half_sum=jnp.zeros((tr.n,), dtype=jnp.float64),
        half_z_cnt=jnp.int64(0),
        P_val_sum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_sum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        half_pred_cnt=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    diverged = False
    for ch in range(n_chunks):
        carry, zmin_c, max_abs = run_chunk(carry, jr.fold_in(k_loop, ch))
        jax.block_until_ready(max_abs)
        ma = float(max_abs)
        cur_step = (ch + 1) * chunk_size
        if (not math.isfinite(ma)) or ma > 500.0:
            diverged = True
            print(f"  [{label}] DIVERGED at step {cur_step} (h={h_step:.3e}, max_abs={ma})", flush=True)
            break
        if cur_step % config.log_every == 0 or cur_step == T:
            print(
                f"  [{label}] step={cur_step:5d}/{T} | h={h_step:.3e} | max_abs={ma:.2f} "
                f"min_mu={float(zmin_c):.3e} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    if diverged:
        return {"method": label, "diverged": True, "h_step": h_step, "wall_seconds": time.perf_counter() - t0}

    z_cnt = max(1, int(carry.half_z_cnt))
    pred_cnt = max(1, int(carry.half_pred_cnt))
    z_bar = np.asarray(carry.z_half_sum, dtype=np.float64) / float(z_cnt)
    P_val_avg = np.asarray(carry.P_val_sum, dtype=np.float64) / float(pred_cnt)
    P_test_avg = np.asarray(carry.P_test_sum, dtype=np.float64) / float(pred_cnt)
    wall = time.perf_counter() - t0

    val_nll = float(-np.mean(np.log(np.maximum(P_val_avg[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test_avg[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    print(
        f"[{label}] DONE (N={N}, T={T}, h={h_step:.3e}) | val NLL={val_nll:.5f} | "
        f"test NLL={test_nll:.5f} | min(z_bar)={z_bar.min():.3e} | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "method": label,
        "diverged": False,
        "N": N,
        "T": T,
        "lam_over_n": lam_over_n,
        "h_step": float(h_step),
        "P_val": P_val_avg,
        "P_test": P_test_avg,
        "z_bar": z_bar,
        "min_z_bar": float(z_bar.min()),
        "n_floored_zbar": int(np.sum(z_bar <= z_floor)),
        "val_nll": val_nll,
        "test_nll": test_nll,
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# 3. PS-MCMC-Joint: Joint N-Particle HMC on Theta^N targeting Pi_{n,N} (§3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSMCMCJointConfig:
    n_particles: int = 32
    n_iters: int = 8_000          # compute-matched to Block-EFP
    lam_over_n: float = 1.0
    hmc_leapfrog: int = 4
    adapt_frac: float = 0.25
    burnin_frac: float = 0.50
    target_accept: float = 0.75
    eps_init: float = 0.10
    particle_block: int = 4
    chunk_size: int = 100
    pred_stride: int = 5
    log_every: int = 1_000
    seed: int = 0


def run_ps_mcmc_joint(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    config: PSMCMCJointConfig = PSMCMCJointConfig(),
    label: str = "PS-MCMC-Joint",
) -> Dict[str, Any]:
    """Joint N-particle HMC on Theta^N targeting Pi_{n,N}(theta) proportional to
    exp((N * lam / n) * sum_e log mu_hat_e(theta)) * prod_p Pi(theta^(p)) (McLatchie et al. 2026).
    """
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    adapt_end = int(round(config.adapt_frac * T))
    burnin_end = int(round(config.burnin_frac * T))
    coeff = float(N) * float(config.lam_over_n)  # N * lam / n (MATH_BLUEPRINT eq. 112)
    lam_over_n = float(config.lam_over_n)
    inv_s0 = 1.0 / prior.sigma0

    p_blk = math.gcd(N, max(1, min(N, int(config.particle_block))))
    n_p_blks = N // p_blk

    def _joint_val_and_grad(bank: OrdinalParams) -> Tuple[jnp.ndarray, jnp.ndarray, OrdinalParams]:
        bank_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_p_blks, p_blk) + x.shape[1:]), bank)

        # Pass 1: compute mu_hat = (1/N) sum_p p(theta^(p)) and sum log_prior
        def p1_body(acc, b_th):
            p_acc, lp_acc = acc

            def one_p(th):
                m = latent_scores(th, tr)
                return ordinal_prob_from_scores(m, tr, sigma0=prior.sigma0), log_prior(th, prior)

            ps, lps = jax.vmap(one_p)(b_th)
            return (p_acc + jnp.sum(ps, axis=0), lp_acc + jnp.sum(lps)), None

        (p_sum, lpri_sum), _ = jax.lax.scan(
            p1_body, (jnp.zeros((tr.n,), dtype=jnp.float64), jnp.float64(0.0)), bank_blks
        )
        mu_hat = p_sum / float(N)
        lq = coeff * jnp.sum(jnp.log(jnp.maximum(mu_hat, 1e-300))) + lpri_sum
        inv_mu_sc = lam_over_n / jnp.maximum(mu_hat, 1e-300)

        # Pass 2: exact particle gradients grad_{theta^(p)} log Pi_{n,N} = (lam/n) sum_e grad p / mu_hat + grad log pi
        def p2_body(_, b_th):
            def one_g(th):
                m = latent_scores(th, tr)
                u_hi = (tr.tau_hi - m) * inv_s0
                u_lo = (tr.tau_lo - m) * inv_s0
                phi_hi = jnp.where(tr.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
                phi_lo = jnp.where(tr.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
                w = -(inv_mu_sc * inv_s0) * (phi_hi - phi_lo)
                return sparse_backprop_from_edge_weights(w, th, tr, prior)

            return None, jax.vmap(one_g)(b_th)

        _, g_blks = jax.lax.scan(p2_body, None, bank_blks)
        g_bank = jax.tree_util.tree_map(lambda x: x.reshape((N,) + x.shape[2:]), g_blks)
        return lq, mu_hat, g_bank

    def _eval_bank_probs(bank: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
        def body(acc, th):
            return acc + ordinal_all_class_probs(latent_scores(th, edges), sigma0=prior.sigma0), None

        P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), bank)
        return P_sum / float(N)

    class _JCarry(NamedTuple):
        bank: OrdinalParams
        lq: jnp.ndarray
        mu_hat: jnp.ndarray
        grad: OrdinalParams
        z_sum: jnp.ndarray
        z_cnt: jnp.ndarray
        P_val_sum: jnp.ndarray
        P_test_sum: jnp.ndarray
        pred_cnt: jnp.ndarray
        da: DualAvgState
        eps_frozen: jnp.ndarray
        step_t: jnp.ndarray

    sigma_b = jax.tree_util.tree_map(lambda s: s[None, ...], sigma_metric)

    @jax.jit
    def run_chunk(carry0: _JCarry, key_chunk: jax.Array):
        def step_body(c: _JCarry, local_i):
            t = c.step_t
            k_u, k_acc = jr.split(jr.fold_in(key_chunk, local_i))
            in_adapt = t < adapt_end
            eps = jnp.where(in_adapt, jnp.exp(c.da.log_eps), c.eps_frozen)
            half_eps = 0.5 * eps

            u0 = _sample_unit_momenta(k_u, c.bank)
            h0 = -c.lq + 0.5 * _pytree_dot(u0, u0)
            u = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u0, sigma_b, c.grad)
            th = c.bank

            def lf_body(carry, idx):
                tc, uc = carry
                tn = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), tc, sigma_b, uc)
                lqn, mun, gn = _joint_val_and_grad(tn)
                sm = jnp.where(idx == (config.hmc_leapfrog - 1), half_eps, eps)
                un = jax.tree_util.tree_map(lambda ui, si, gi: ui + sm * (si * gi), uc, sigma_b, gn)
                return (tn, un), (lqn, mun, gn)

            (th_p, u_p), (lqs, mus, gs) = jax.lax.scan(lf_body, (th, u), jnp.arange(config.hmc_leapfrog))
            lq_p = lqs[-1]
            mu_p = mus[-1]
            g_p = jax.tree_util.tree_map(lambda x: x[-1], gs)
            h_p = -lq_p + 0.5 * _pytree_dot(u_p, u_p)
            log_a = h0 - h_p
            valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p)
            ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            acc = jr.uniform(k_acc, dtype=jnp.float64) < ap

            bank_n = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), th_p, c.bank)
            lq_n = jnp.where(acc, lq_p, c.lq)
            mu_n = jnp.where(acc, mu_p, c.mu_hat)
            g_n = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), g_p, c.grad)

            da_upd = update_dual_avg(c.da, ap, target_accept=config.target_accept)
            da_n = jax.tree_util.tree_map(lambda a, b: jnp.where(in_adapt, a, b), da_upd, c.da)
            eps_frozen_n = jnp.where(t == (adapt_end - 1), jnp.exp(da_n.log_eps_bar), c.eps_frozen)

            t_next = t + 1
            in_keep = t_next > burnin_end
            z_sum_n = jnp.where(in_keep, c.z_sum + mu_n, c.z_sum)
            z_cnt_n = c.z_cnt + jnp.where(in_keep, jnp.int64(1), jnp.int64(0))
            do_pred = in_keep & ((t_next % config.pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (x[0] + _eval_bank_probs(x[2], va), x[1] + _eval_bank_probs(x[2], te)),
                lambda x: (x[0], x[1]),
                (c.P_val_sum, c.P_test_sum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))
            return (
                _JCarry(
                    bank=bank_n, lq=lq_n, mu_hat=mu_n, grad=g_n,
                    z_sum=z_sum_n, z_cnt=z_cnt_n, P_val_sum=P_val_n, P_test_sum=P_test_n, pred_cnt=pred_cnt_n,
                    da=da_n, eps_frozen=eps_frozen_n, step_t=t_next,
                ),
                ap,
            )

        c_f, aps = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(aps)

    root_key = jr.key(500_000 + int(config.seed) * 1000 + N * 10)
    k_init, k_loop = jr.split(root_key)
    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    lq0, mu0_hat, g0 = jax.jit(_joint_val_and_grad)(bank0)

    carry = _JCarry(
        bank=bank0, lq=lq0, mu_hat=mu0_hat, grad=g0,
        z_sum=jnp.zeros((tr.n,), dtype=jnp.float64), z_cnt=jnp.int64(0),
        P_val_sum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_sum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da=init_dual_avg(config.eps_init),
        eps_frozen=jnp.float64(config.eps_init),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    accs = []
    for ch in range(n_chunks):
        carry, ap_c = run_chunk(carry, jr.fold_in(k_loop, ch))
        jax.block_until_ready(ap_c)
        accs.append(float(ap_c))
        cur_step = (ch + 1) * chunk_size
        if cur_step % config.log_every == 0 or cur_step == T:
            eps_c = float(jnp.exp(carry.da.log_eps)) if cur_step < adapt_end else float(carry.eps_frozen)
            print(
                f"  [{label}] step={cur_step:5d}/{T} | eps={eps_c:.4f} acc={float(ap_c):.3f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    z_bar = np.asarray(carry.z_sum, dtype=np.float64) / float(max(1, int(carry.z_cnt)))
    P_val = np.asarray(carry.P_val_sum, dtype=np.float64) / float(max(1, int(carry.pred_cnt)))
    P_test = np.asarray(carry.P_test_sum, dtype=np.float64) / float(max(1, int(carry.pred_cnt)))
    val_nll = float(-np.mean(np.log(np.maximum(P_val[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    wall = time.perf_counter() - t0
    print(
        f"[{label}] DONE (N={N}, T={T}) | val NLL={val_nll:.5f} | test NLL={test_nll:.5f} | "
        f"eps_frozen={float(carry.eps_frozen):.4f} | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "method": label,
        "N": N,
        "T": T,
        "lam_over_n": lam_over_n,
        "P_val": P_val,
        "P_test": P_test,
        "z_bar": z_bar,
        "min_z_bar": float(z_bar.min()),
        "val_nll": val_nll,
        "test_nll": test_nll,
        "eps_frozen": float(carry.eps_frozen),
        "accept_tail": float(np.mean(accs[len(accs) // 2 :])),
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# 4. PS-MCMC-Block: Particle-in-Gibbs theta^(p) | theta^(-p) via HMC + Moves 1--4
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSMCMCBlockConfig:
    n_particles: int = 32
    n_sweeps: int = 8_000         # compute-matched to Block-EFP
    lam_over_n: float = 1.0
    hmc_leapfrog: int = 4
    k_grid: int = 4
    n_grid: int = 96
    grid_chunk: int = 48
    n_haar_cols: int = 2
    adapt_frac: float = 0.25
    burnin_frac: float = 0.50
    target_accept: float = 0.65
    eps_init: float = 0.25
    chunk_size: int = 100
    pred_stride: int = 5
    log_every: int = 1_000
    seed: int = 0


def run_ps_mcmc_block(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    config: PSMCMCBlockConfig = PSMCMCBlockConfig(),
    label: str = "PS-MCMC-Block",
) -> Dict[str, Any]:
    """Particle-in-Gibbs updating theta^(p) | theta^(-p) sequentially via HMC + Moves 1--4
    using cached S_all = sum_q p_{theta^(q)}(y_e) and S_other = S_all - p_{theta^(p)} (§3.2).
    """
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    T = int(config.n_sweeps)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    adapt_end = int(round(config.adapt_frac * T))
    burnin_end = int(round(config.burnin_frac * T))
    coeff = float(N) * float(config.lam_over_n)

    def _eval_bank_probs(bank: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
        def body(acc, th):
            return acc + ordinal_all_class_probs(latent_scores(th, edges), sigma0=prior.sigma0), None

        P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), bank)
        return P_sum / float(N)

    @jax.jit
    def init_p_bank(bank: OrdinalParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
        def body(_, th):
            p = ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0)
            return None, p

        _, p_bank = jax.lax.scan(body, None, bank)  # (N, n_train) -> 204 MB at N=32, fits easily!
        return p_bank, jnp.sum(p_bank, axis=0)

    class _BCarry(NamedTuple):
        bank: OrdinalParams
        p_bank: jnp.ndarray            # (N, n_train) float64
        S_all: jnp.ndarray             # (n_train,) float64
        z_sum: jnp.ndarray
        z_cnt: jnp.ndarray
        P_val_sum: jnp.ndarray
        P_test_sum: jnp.ndarray
        pred_cnt: jnp.ndarray
        da: DualAvgState
        eps_frozen: jnp.ndarray
        step_t: jnp.ndarray

    @jax.jit
    def run_chunk(carry0: _BCarry, key_chunk: jax.Array):
        def sweep_body(c: _BCarry, local_i):
            t = c.step_t
            k_sw = jr.fold_in(key_chunk, local_i)
            in_adapt = t < adapt_end
            eps = jnp.where(in_adapt, jnp.exp(c.da.log_eps), c.eps_frozen)
            do_grid = ((t + 1) % config.k_grid) == 0

            # Sequential particle-in-Gibbs pass over p = 0..N-1 with exact S_other cache
            def particle_body(p_carry, p_idx):
                bank_c, p_bank_c, S_c = p_carry
                th_p = jax.tree_util.tree_map(lambda x: x[p_idx], bank_c)
                p_old = p_bank_c[p_idx]
                S_other = jnp.maximum(S_c - p_old, 0.0)
                k_h, k_g = jr.split(jr.fold_in(k_sw, p_idx))

                th_n, m_n, p_n, ap_h = hmc_step_ps_cond(
                    th_p, S_other, coeff, sigma_metric, eps, tr, prior, k_h, n_leapfrog=config.hmc_leapfrog
                )
                th_n, m_n, p_n, _ = jax.lax.cond(
                    do_grid,
                    lambda x: bipartite_grid_and_gauge_sweep_ps_cond(
                        x[0], x[1], x[2], S_other, coeff, tr, prior, k_g,
                        n_grid=config.n_grid, grid_chunk=config.grid_chunk, n_haar_cols=config.n_haar_cols,
                    ),
                    lambda x: (x[0], x[1], x[2], jnp.zeros(5, dtype=jnp.float64)),
                    (th_n, m_n, p_n),
                )
                bank_u = jax.tree_util.tree_map(lambda arr, val: arr.at[p_idx].set(val), bank_c, th_n)
                p_bank_u = p_bank_c.at[p_idx].set(p_n)
                S_u = S_other + p_n
                return (bank_u, p_bank_u, S_u), ap_h

            (bank_n, p_bank_n, S_n), aps_p = jax.lax.scan(
                particle_body, (c.bank, c.p_bank, c.S_all), jnp.arange(N)
            )
            # Periodic exact recomputation of S_n to prevent floating-point drift
            S_n = jnp.sum(p_bank_n, axis=0)
            mu_n = S_n / float(N)
            ap_mean = jnp.mean(aps_p)

            da_upd = update_dual_avg(c.da, ap_mean, target_accept=config.target_accept)
            da_n = jax.tree_util.tree_map(lambda a, b: jnp.where(in_adapt, a, b), da_upd, c.da)
            eps_frozen_n = jnp.where(t == (adapt_end - 1), jnp.exp(da_n.log_eps_bar), c.eps_frozen)

            t_next = t + 1
            in_keep = t_next > burnin_end
            z_sum_n = jnp.where(in_keep, c.z_sum + mu_n, c.z_sum)
            z_cnt_n = c.z_cnt + jnp.where(in_keep, jnp.int64(1), jnp.int64(0))
            do_pred = in_keep & ((t_next % config.pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (x[0] + _eval_bank_probs(x[2], va), x[1] + _eval_bank_probs(x[2], te)),
                lambda x: (x[0], x[1]),
                (c.P_val_sum, c.P_test_sum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))
            return (
                _BCarry(
                    bank=bank_n, p_bank=p_bank_n, S_all=S_n,
                    z_sum=z_sum_n, z_cnt=z_cnt_n, P_val_sum=P_val_n, P_test_sum=P_test_n, pred_cnt=pred_cnt_n,
                    da=da_n, eps_frozen=eps_frozen_n, step_t=t_next,
                ),
                ap_mean,
            )

        c_f, aps = jax.lax.scan(sweep_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(aps)

    root_key = jr.key(550_000 + int(config.seed) * 1000 + N * 10)
    k_init, k_loop = jr.split(root_key)
    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    p_bank0, S0 = init_p_bank(bank0)

    carry = _BCarry(
        bank=bank0, p_bank=p_bank0, S_all=S0,
        z_sum=jnp.zeros((tr.n,), dtype=jnp.float64), z_cnt=jnp.int64(0),
        P_val_sum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_sum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da=init_dual_avg(config.eps_init),
        eps_frozen=jnp.float64(config.eps_init),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    accs = []
    for ch in range(n_chunks):
        carry, ap_c = run_chunk(carry, jr.fold_in(k_loop, ch))
        jax.block_until_ready(ap_c)
        accs.append(float(ap_c))
        cur_step = (ch + 1) * chunk_size
        if cur_step % config.log_every == 0 or cur_step == T:
            eps_c = float(jnp.exp(carry.da.log_eps)) if cur_step < adapt_end else float(carry.eps_frozen)
            print(
                f"  [{label}] sweep={cur_step:5d}/{T} | eps={eps_c:.4f} acc={float(ap_c):.3f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    z_bar = np.asarray(carry.z_sum, dtype=np.float64) / float(max(1, int(carry.z_cnt)))
    P_val = np.asarray(carry.P_val_sum, dtype=np.float64) / float(max(1, int(carry.pred_cnt)))
    P_test = np.asarray(carry.P_test_sum, dtype=np.float64) / float(max(1, int(carry.pred_cnt)))
    val_nll = float(-np.mean(np.log(np.maximum(P_val[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    wall = time.perf_counter() - t0
    print(
        f"[{label}] DONE (N={N}, T={T}) | val NLL={val_nll:.5f} | test NLL={test_nll:.5f} | "
        f"eps_frozen={float(carry.eps_frozen):.4f} | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "method": label,
        "N": N,
        "T": T,
        "lam_over_n": float(config.lam_over_n),
        "P_val": P_val,
        "P_test": P_test,
        "z_bar": z_bar,
        "min_z_bar": float(z_bar.min()),
        "val_nll": val_nll,
        "test_nll": test_nll,
        "eps_frozen": float(carry.eps_frozen),
        "accept_tail": float(np.mean(accs[len(accs) // 2 :])),
        "wall_seconds": float(wall),
    }
