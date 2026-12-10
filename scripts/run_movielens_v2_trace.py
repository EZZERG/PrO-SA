"""Convergence & Wall-Clock Trace Runner for MovieLens-1M (Seed 0, lambda = n, matched N = 4, T = 20,000).

Executes all four PrO solvers with exact production hyperparameters and PRNG streams:
  1. STRIDE (`efp`, Bipartite inf-GHMC PrO-EFP)
  2. PP-MCMC-Bip (`ps_bip`, Bipartite Particle-in-Gibbs targeting Pi_{n, N})
  3. PP-MCMC-Joint (`ps_joint`, Global HMC targeting Pi_{n, N})
  4. MFLD (`mfld`, h=0.10, Preconditioned Euler-Maruyama MFLD)

Records pure GPU wall-clock time per 100-sweep block (JIT compile warmed up beforehand;
all CPU metric evaluation performed after each solver's GPU loop stops so timing is
100% distortion-free).

Saves: `results/movielens_v2/seed0/lam1_matched_N4/trace_N4_T20k.json`
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""

from functools import partial
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams
from pro_efp.movielens.ps_baselines_v2 import (
    ps_bipartite_inf_ghmc_step,
    ps_joint_inf_ghmc_step,
)
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _apply_gauge_whitened,
    _edge_grad_weight_f32,
    _eval_pred_batch,
    _eval_psi_and_phi_zeta,
    _feature_from_scores,
    _latent_scores_zeta,
    bipartite_inf_ghmc_step,
    bregman_d_l,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
)
from run_movielens_v2_benchmark import clean_ord_eval, fit_or_load_phase0_locked, seed_dir


SEED = 0
N_PARTICLES = 4
T_ITERS = 20_000
LAM_OVER_N = 1.0
BLOCK_SIZE = 100
N_BLOCKS = T_ITERS // BLOCK_SIZE  # 200 blocks
Z_FLOOR = 1e-4

# 59 checkpoints: dense early transient (0..2000), then every 400 sweeps to 20,000
CKPT_BLOCKS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20] + list(range(24, N_BLOCKS + 1, 4))


def _evaluate_trace_blocks(
    ds,
    z_ref: np.ndarray,
    wall_blk: List[float],
    P_blk: List[np.ndarray],
    z_blk: List[np.ndarray],
    name: str,
) -> List[Dict[str, Any]]:
    """Compute exact running-last-third [2t/3, t] and instantaneous metrics at CKPT_BLOCKS."""
    n_b = len(P_blk) - 1  # excludes block 0
    assert n_b == N_BLOCKS
    P_cum = [np.zeros_like(P_blk[0], dtype=np.float64)]
    z_cum = [np.zeros_like(z_blk[0], dtype=np.float64)]
    for b in range(1, n_b + 1):
        P_cum.append(P_cum[-1] + P_blk[b])
        z_cum.append(z_cum[-1] + z_blk[b])

    idx_te = np.arange(ds.n_test)
    y0_te = ds.test_y - 1
    rows: List[Dict[str, Any]] = []
    for B in CKPT_BLOCKS:
        if B == 0:
            P_tail = P_blk[0]
            z_tail = z_blk[0]
            P_inst = P_blk[0]
            z_inst = z_blk[0]
        else:
            b_start = (2 * B) // 3
            cnt = float(B - b_start)
            P_tail = (P_cum[B] - P_cum[b_start]) / cnt
            z_tail = (z_cum[B] - z_cum[b_start]) / cnt
            P_inst = P_blk[B]
            z_inst = z_blk[B]

        ev = clean_ord_eval(evaluate_predictions(
            P_tail, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask
        ))
        inst_nll = float(-np.mean(np.log(np.maximum(P_inst[idx_te, y0_te], 1e-300))))
        tail_dl = float(bregman_d_l(z_tail, z_ref, z_floor=Z_FLOOR))
        inst_dl = float(bregman_d_l(z_inst, z_ref, z_floor=Z_FLOOR))
        rows.append({
            "step": int(B * BLOCK_SIZE),
            "wall_s": float(wall_blk[B]),
            "tail_nll": float(ev["nll"]),
            "tail_nll_pol": float(ev["nll_pol"]),
            "tail_nll_con": float(ev["nll_con"]),
            "tail_rps": float(ev["rps"]),
            "tail_brier": float(ev["brier"]),
            "tail_cov80": float(ev["cov80_all"]),
            "tail_cov80_pol": float(ev["cov80_pol"]),
            "tail_ece_rpit": float(ev["ece_rpit"]),
            "tail_dl": tail_dl,
            "inst_nll": inst_nll,
            "inst_dl": inst_dl,
        })
    last = rows[-1]
    print(
        f"  [{name}] TRACE EVALUATED ({len(rows)} pts) | final step={last['step']} wall={last['wall_s']:.1f}s | "
        f"tail_NLL={last['tail_nll']:.5f} Cov80={last['tail_cov80']:.4f} ECE={last['tail_ece_rpit']:.4f} "
        f"D_L={last['tail_dl']:.3e}",
        flush=True,
    )
    return rows


def trace_stride(ds, prior, d_blend, tr, te, z_ref: np.ndarray) -> Dict[str, Any]:
    """Trace STRIDE (PrO-EFP Bipartite inf-GHMC, N=4, T=20k, lambda=n)."""
    print("\n=== [1/4] Tracing STRIDE (N=4, T=20k, lam=n) ===", flush=True)
    I, J, D = ds.I, ds.J, prior.rank
    N, T, chunk_size = N_PARTICLES, T_ITERS, BLOCK_SIZE
    t_ramp = 2_000
    t_adapt = 8_000
    t_metric = 5_600
    lam_target = LAM_OVER_N
    lam_start = 0.20 * lam_target
    gain_c, gain_beta, gain_b = 1.5, 1.0, 500.0
    target_acc = 0.65

    key = jr.key(830_000 + SEED * 101 + N * 19 + D * 7)
    key, k_z0, k_init = jr.split(key, 3)

    @jax.jit
    def _prior_z0(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            z1 = sample_std_normal_params(jr.fold_in(k_in, idx), I, J, D)
            m1 = _latent_scores_zeta(z1, tr, prior)
            return acc + _feature_from_scores(m1, tr, prior.sigma0, "ordinal"), None
        s, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(64))
        return jnp.maximum(s / 64.0, Z_FLOOR)

    z0 = _prior_z0(k_z0)
    zeta0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_target))

    def _move_one(z1, inv_z_base, om, eu, ev, do_g, k1):
        _, m0, phi0 = _eval_psi_and_phi_zeta(z1, inv_z_base, tr, prior, "ordinal")
        zn, _, phin, _, apu, apv = bipartite_inf_ghmc_step(
            z1, m0, phi0, inv_z_base, jnp.float64(1.0), om, eu, ev, tr, prior, jr.fold_in(k1, 0),
            likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=True, use_barrier=False,
        )
        zn = jax.lax.cond(
            do_g,
            lambda args: _apply_gauge_whitened(args[0], prior, args[1]),
            lambda args: args[0],
            (zn, jr.fold_in(k1, 99991)),
        )
        return zn, phin, apu, apv

    def _move_bank(bank, inv_z_base, om, eu, ev, do_g, k_all):
        ks = jr.split(k_all, N)
        zn, phin, apu, apv = jax.vmap(lambda z1, k1: _move_one(z1, inv_z_base, om, eu, ev, do_g, k1))(bank, ks)
        return zn, jnp.mean(phin, axis=0), jnp.mean(apu, axis=0), jnp.mean(apv, axis=0)

    class _Carry(NamedTuple):
        bank: OrdinalParams
        z: jnp.ndarray
        log_eu: jnp.ndarray
        log_ev: jnp.ndarray
        step_t: jnp.ndarray

    @jax.jit
    def run_chunk(c0: _Carry, om: BipartiteOmega, rng_k: jax.Array):
        def body(carry, loc_i):
            st, z_sum = carry
            t = st.step_t
            t_f = t.astype(jnp.float64)
            frac = jnp.minimum(1.0, (t_f + 1.0) / float(t_ramp))
            lam_t = lam_start + (lam_target - lam_start) * frac
            inv_z_base = lam_t / jnp.maximum(st.z, Z_FLOOR)
            do_g = ((t + 1) % 4) == 0

            bank_n, mu_hat, apu, apv = _move_bank(
                st.bank, inv_z_base, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev), do_g, jr.fold_in(rng_k, loc_i)
            )
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = (1.0 - gamma_t) * st.z + gamma_t * mu_hat

            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            in_ad = t < t_adapt
            leu_n = jnp.where(in_ad, jnp.clip(st.log_eu + eta * (apu - target_acc), math.log(1e-3), math.log(3.0)), st.log_eu)
            lev_n = jnp.where(in_ad, jnp.clip(st.log_ev + eta * (apv - target_acc), math.log(1e-3), math.log(3.0)), st.log_ev)

            m1_a = jnp.mean(bank_n.a, axis=0)
            m2_a = jnp.mean(bank_n.a * bank_n.a, axis=0)
            m1_b = jnp.mean(bank_n.b, axis=0)
            m2_b = jnp.mean(bank_n.b * bank_n.b, axis=0)
            st_n = _Carry(bank=bank_n, z=z_next, log_eu=leu_n, log_ev=lev_n, step_t=t + jnp.int64(1))
            return (st_n, z_sum + z_next), (jnp.mean(apu), jnp.mean(apv), m1_a, m2_a, m1_b, m2_b)

        (st_f, z_sum_f), (apuh, apvh, m1a, m2a, m1b, m2b) = jax.lax.scan(
            body, (c0, jnp.zeros((tr.n,), dtype=jnp.float64)), jnp.arange(chunk_size, dtype=jnp.int64)
        )
        pt_end, _ = _eval_pred_batch(st_f.bank, te, prior, "ordinal")
        return (
            st_f, z_sum_f / float(chunk_size), pt_end, jnp.mean(apuh), jnp.mean(apvh),
            jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0), jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
        )

    state0 = _Carry(
        bank=zeta0, z=z0,
        log_eu=jnp.full((I,), math.log(0.70), dtype=jnp.float64),
        log_ev=jnp.full((J,), math.log(0.70), dtype=jnp.float64),
        step_t=jnp.int64(0),
    )

    # Warmup JIT before wall clock starts (using dummy key so main PRNG stream is untouched!)
    jax.block_until_ready(run_chunk(state0, om1, jr.key(999_001))[3])
    pt0, _ = _eval_pred_batch(zeta0, te, prior, "ordinal")
    jax.block_until_ready(pt0)

    wall_blk = [0.0]
    P_blk = [np.asarray(pt0, dtype=np.float64)]
    z_blk = [np.asarray(z0, dtype=np.float64)]

    state = state0
    m1a_acc = np.zeros((I,), dtype=np.float64); m2a_acc = np.zeros((I,), dtype=np.float64)
    m1b_acc = np.zeros((J,), dtype=np.float64); m2b_acc = np.zeros((J,), dtype=np.float64)
    m_cnt = 0
    metric_done = False

    t0 = time.perf_counter()
    for b in range(1, N_BLOCKS + 1):
        key, k_ch = jr.split(key)
        state, z_ch, pt_ch, apu_c, apv_c, m1a, m2a, m1b, m2b = run_chunk(state, om1, k_ch)
        jax.block_until_ready(apu_c)
        elapsed = time.perf_counter() - t0
        cur = int(state.step_t)

        wall_blk.append(float(elapsed))
        P_blk.append(np.asarray(pt_ch, dtype=np.float64))
        z_blk.append(np.asarray(z_ch, dtype=np.float64))

        if t_ramp < cur <= t_metric:
            m1a_acc += np.asarray(m1a); m2a_acc += np.asarray(m2a)
            m1b_acc += np.asarray(m1b); m2b_acc += np.asarray(m2b)
            m_cnt += 1
        if (not metric_done) and cur >= t_metric and m_cnt > 0:
            va_e = np.maximum(m2a_acc / m_cnt - (m1a_acc / m_cnt) ** 2, 1e-5)
            vb_e = np.maximum(m2b_acc / m_cnt - (m1b_acc / m_cnt) ** 2, 1e-5)
            om0_a, om0_b = np.asarray(om1.a, dtype=np.float64), np.asarray(om1.b, dtype=np.float64)
            oma = np.clip(np.sqrt(0.5 * va_e + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
            omb = np.clip(np.sqrt(0.5 * vb_e + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
            om1 = BipartiteOmega(a=jnp.asarray(oma, dtype=jnp.float64), b=jnp.asarray(omb, dtype=jnp.float64), u=om1.u, v=om1.v)
            metric_done = True

        if cur % 4_000 == 0:
            print(f"  [STRIDE] step={cur:5d}/{T} | acc={float(apu_c):.3f}/{float(apv_c):.3f} | t={elapsed:.1f}s", flush=True)

    wall_total = time.perf_counter() - t0
    rows = _evaluate_trace_blocks(ds, z_ref, wall_blk, P_blk, z_blk, "STRIDE")
    del wall_blk, P_blk, z_blk
    gc.collect()
    return {"method": "STRIDE", "N": N, "T": T, "lam_over_n": lam_target, "wall_seconds": float(wall_total), "trace": rows}


def trace_pp_bip(ds, prior, d_blend, tr, te, z_ref: np.ndarray) -> Dict[str, Any]:
    """Trace PP-MCMC-Bip (PS-MCMC-Bipartite-PiG, N=4, T=20k, lambda=n)."""
    print("\n=== [2/4] Tracing PP-MCMC-Bip (N=4, T=20k, lam=n) ===", flush=True)
    I, J, D = ds.I, ds.J, prior.rank
    N, T, chunk_size = N_PARTICLES, T_ITERS, 50
    lon = LAM_OVER_N
    coeff_n_lam = float(N) * lon

    key = jr.key(950_000 + SEED * 73 + N * 13 + D * 5)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))

    @jax.jit
    def _compute_phi_bank(bk: OrdinalParams) -> jnp.ndarray:
        def body(_, z1):
            return None, _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, "ordinal")
        _, phis = jax.lax.scan(body, None, bk)
        return phis

    @partial(jax.jit, static_argnames=("adapt_eps",))
    def run_chunk(bk0, leu0, lev0, om, step_off, rng_k, adapt_eps: bool):
        phi0 = _compute_phi_bank(bk0)
        s_tot0 = jnp.sum(phi0, axis=0)

        def sweep_body(carry, loc_i):
            bk, phib, s_tot, leu, lev = carry
            t = step_off + loc_i
            do_g = ((t + 1) % 4) == 0
            ks_p = jr.split(jr.fold_in(rng_k, loc_i), N)
            eu, ev = jnp.exp(leu), jnp.exp(lev)

            def part_body(pcarry, k_idx):
                bkc, phic, stc, apu_s, apv_s = pcarry
                zk = jax.tree_util.tree_map(lambda x: x[k_idx], bkc)
                pk = phic[k_idx]
                s_oth = jnp.maximum(stc - pk, 0.0)
                kh, kg = jr.split(ks_p[k_idx], 2)
                zn, pn, apu, apv = ps_bipartite_inf_ghmc_step(
                    zk, pk, s_oth, coeff_n_lam, om, eu, ev, tr, prior, kh,
                    likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                )
                zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, kg))
                bk_n = jax.tree_util.tree_map(lambda arr, val: arr.at[k_idx].set(val), bkc, zn)
                phi_n = phic.at[k_idx].set(pn)
                st_n = s_oth + pn
                return (bk_n, phi_n, st_n, apu_s + apu, apv_s + apv), None

            (bk_f, phi_f, st_f, apu_sum, apv_sum), _ = jax.lax.scan(
                part_body,
                (bk, phib, s_tot, jnp.zeros((I,), dtype=jnp.float64), jnp.zeros((J,), dtype=jnp.float64)),
                jnp.arange(N, dtype=jnp.int32),
            )
            apu_m, apv_m = apu_sum / float(N), apv_sum / float(N)
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 25.0)
                leu_n = jnp.clip(leu + eta * (apu_m - 0.65), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + eta * (apv_m - 0.65), math.log(1e-3), math.log(3.0))
            else:
                leu_n, lev_n = leu, lev
            m1_a = jnp.mean(bk_f.a, axis=0); m2_a = jnp.mean(bk_f.a * bk_f.a, axis=0)
            m1_b = jnp.mean(bk_f.b, axis=0); m2_b = jnp.mean(bk_f.b * bk_f.b, axis=0)
            return (bk_f, phi_f, st_f, leu_n, lev_n), (st_f / float(N), jnp.mean(apu_m), jnp.mean(apv_m), m1_a, m2_a, m1_b, m2_b)

        (bk_out, _, _, leu_out, lev_out), (z_hats, apus, apvs, m1a, m2a, m1b, m2b) = jax.lax.scan(
            sweep_body, (bk0, phi0, s_tot0, leu0, lev0), jnp.arange(chunk_size, dtype=jnp.int64)
        )
        pt1, _ = _eval_pred_batch(bk_out, te, prior, "ordinal")
        return (
            bk_out, leu_out, lev_out, jnp.mean(z_hats, axis=0), pt1,
            jnp.mean(apus), jnp.mean(apvs),
            jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0), jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
        )

    log_eu = jnp.full((I,), math.log(0.70), dtype=jnp.float64)
    log_ev = jnp.full((J,), math.log(0.70), dtype=jnp.float64)
    key, k_w1, k_w2 = jr.split(key, 3)
    jax.block_until_ready(run_chunk(bank0, log_eu, log_ev, om1, jnp.int64(0), k_w1, True)[5])
    jax.block_until_ready(run_chunk(bank0, log_eu, log_ev, om1, jnp.int64(0), k_w2, False)[5])

    pt0, _ = _eval_pred_batch(bank0, te, prior, "ordinal")
    z0 = jnp.mean(_compute_phi_bank(bank0), axis=0)
    jax.block_until_ready(pt0)
    wall_blk = [0.0]
    P_blk = [np.asarray(pt0, dtype=np.float64)]
    z_blk = [np.asarray(z0, dtype=np.float64)]

    bank = bank0
    m1a_acc = np.zeros((I,), dtype=np.float64); m2a_acc = np.zeros((I,), dtype=np.float64)
    m1b_acc = np.zeros((J,), dtype=np.float64); m2b_acc = np.zeros((J,), dtype=np.float64)
    m_cnt = 0
    metric_done = False

    step = 0
    z_pair = None
    pt_pair = None
    t0 = time.perf_counter()
    while step < T:
        frac_done = float(step) / float(T)
        in_adapt = frac_done < 0.40
        key, k_ch = jr.split(key)
        bank, log_eu, log_ev, z_ch, pt1, apu_c, apv_c, m1a, m2a, m1b, m2b = run_chunk(
            bank, log_eu, log_ev, om1, jnp.int64(step), k_ch, in_adapt
        )
        jax.block_until_ready(apu_c)
        step += chunk_size
        elapsed = time.perf_counter() - t0

        if in_adapt and frac_done >= 0.10:
            m1a_acc += np.asarray(m1a); m2a_acc += np.asarray(m2a)
            m1b_acc += np.asarray(m1b); m2b_acc += np.asarray(m2b)
            m_cnt += 1
        if (not metric_done) and frac_done >= 0.28 and m_cnt > 0:
            va_e = np.maximum(m2a_acc / m_cnt - (m1a_acc / m_cnt) ** 2, 1e-5)
            vb_e = np.maximum(m2b_acc / m_cnt - (m1b_acc / m_cnt) ** 2, 1e-5)
            om0_a, om0_b = np.asarray(om1.a), np.asarray(om1.b)
            oma = np.clip(np.sqrt(0.5 * va_e + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
            omb = np.clip(np.sqrt(0.5 * vb_e + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
            om1 = BipartiteOmega(a=jnp.asarray(oma, dtype=jnp.float64), b=jnp.asarray(omb, dtype=jnp.float64), u=om1.u, v=om1.v)
            metric_done = True

        # Pair two 50-step chunks into one 100-step block
        if z_pair is None:
            z_pair = np.asarray(z_ch, dtype=np.float64)
            pt_pair = np.asarray(pt1, dtype=np.float64)
        else:
            wall_blk.append(float(elapsed))
            z_blk.append(0.5 * (z_pair + np.asarray(z_ch, dtype=np.float64)))
            P_blk.append(0.5 * (pt_pair + np.asarray(pt1, dtype=np.float64)))
            z_pair = None
            pt_pair = None

        if step % 4_000 == 0:
            print(f"  [PP-Bip] step={step:5d}/{T} | acc={float(apu_c):.3f}/{float(apv_c):.3f} | t={elapsed:.1f}s", flush=True)

    wall_total = time.perf_counter() - t0
    rows = _evaluate_trace_blocks(ds, z_ref, wall_blk, P_blk, z_blk, "PP-MCMC-Bip")
    del wall_blk, P_blk, z_blk
    gc.collect()
    return {"method": "PP-MCMC-Bip", "N": N, "T": T, "lam_over_n": lon, "wall_seconds": float(wall_total), "trace": rows}


def trace_pp_joint(ds, prior, d_blend, tr, te, z_ref: np.ndarray) -> Dict[str, Any]:
    """Trace PP-MCMC-Joint (PS-MCMC-Joint Global HMC, N=4, T=20k, lambda=n)."""
    print("\n=== [3/4] Tracing PP-MCMC-Joint (N=4, T=20k, lam=n) ===", flush=True)
    I, J, D = ds.I, ds.J, prior.rank
    N, T, chunk_size = N_PARTICLES, T_ITERS, 50
    lon = LAM_OVER_N
    coeff_n_lam = float(N) * lon

    key = jr.key(960_000 + SEED * 79 + N * 17 + D * 3)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))

    @jax.jit
    def _mean_phi(bk: OrdinalParams) -> jnp.ndarray:
        def body(_, z1):
            return None, _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, "ordinal")
        _, phis = jax.lax.scan(body, None, bk)
        return jnp.mean(phis, axis=0)

    @partial(jax.jit, static_argnames=("adapt_eps",))
    def run_chunk(bk0, le0, step_off, rng_k, adapt_eps: bool):
        def body(carry, loc_i):
            bk, le = carry
            t = step_off + loc_i
            do_g = ((t + 1) % 4) == 0
            kh, kg = jr.split(jr.fold_in(rng_k, loc_i), 2)
            bk_n, zhat, ap = ps_joint_inf_ghmc_step(
                bk, coeff_n_lam, om1, jnp.exp(le), tr, prior, kh,
                likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=True,
            )
            ks_g = jr.split(kg, N)
            bk_n = jax.lax.cond(
                do_g,
                lambda a: jax.vmap(lambda z1, k1: _apply_gauge_whitened(z1, prior, k1))(a[0], a[1]),
                lambda a: a[0],
                (bk_n, ks_g),
            )
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 25.0)
                le_n = jnp.clip(le + eta * (ap - 0.65), math.log(1e-4), math.log(2.0))
            else:
                le_n = le
            return (bk_n, le_n), (zhat, ap)

        (bk_f, le_f), (zhats, aps) = jax.lax.scan(body, (bk0, le0), jnp.arange(chunk_size, dtype=jnp.int64))
        pt1, _ = _eval_pred_batch(bk_f, te, prior, "ordinal")
        return bk_f, le_f, jnp.mean(zhats, axis=0), pt1, jnp.mean(aps)

    log_e = jnp.float64(math.log(0.08))
    key, kw1, kw2 = jr.split(key, 3)
    jax.block_until_ready(run_chunk(bank0, log_e, jnp.int64(0), kw1, True)[4])
    jax.block_until_ready(run_chunk(bank0, log_e, jnp.int64(0), kw2, False)[4])

    pt0, _ = _eval_pred_batch(bank0, te, prior, "ordinal")
    z0 = _mean_phi(bank0)
    jax.block_until_ready(pt0)
    wall_blk = [0.0]
    P_blk = [np.asarray(pt0, dtype=np.float64)]
    z_blk = [np.asarray(z0, dtype=np.float64)]

    bank = bank0
    step = 0
    z_pair = None
    pt_pair = None
    t0 = time.perf_counter()
    while step < T:
        frac_done = float(step) / float(T)
        in_adapt = frac_done < 0.40
        key, k_ch = jr.split(key)
        bank, log_e, z_ch, pt1, ap_c = run_chunk(bank, log_e, jnp.int64(step), k_ch, in_adapt)
        jax.block_until_ready(ap_c)
        step += chunk_size
        elapsed = time.perf_counter() - t0

        if z_pair is None:
            z_pair = np.asarray(z_ch, dtype=np.float64)
            pt_pair = np.asarray(pt1, dtype=np.float64)
        else:
            wall_blk.append(float(elapsed))
            z_blk.append(0.5 * (z_pair + np.asarray(z_ch, dtype=np.float64)))
            P_blk.append(0.5 * (pt_pair + np.asarray(pt1, dtype=np.float64)))
            z_pair = None
            pt_pair = None

        if step % 4_000 == 0:
            print(f"  [PP-Joint] step={step:5d}/{T} | acc={float(ap_c):.3f} eps={math.exp(float(log_e)):.4f} | t={elapsed:.1f}s", flush=True)

    wall_total = time.perf_counter() - t0
    rows = _evaluate_trace_blocks(ds, z_ref, wall_blk, P_blk, z_blk, "PP-MCMC-Joint")
    del wall_blk, P_blk, z_blk
    gc.collect()
    return {"method": "PP-MCMC-Joint", "N": N, "T": T, "lam_over_n": lon, "wall_seconds": float(wall_total), "trace": rows}


def trace_mfld(ds, prior, d_blend, tr, te, z_ref: np.ndarray) -> Dict[str, Any]:
    """Trace MFLD (Preconditioned Euler-Maruyama h=0.10, N=4, T=20k, lambda=n)."""
    print("\n=== [4/4] Tracing MFLD (N=4, h=0.10, T=20k, lam=n) ===", flush=True)
    I, J, D = ds.I, ds.J, prior.rank
    N, T, chunk_size = N_PARTICLES, T_ITERS, BLOCK_SIZE
    lon = LAM_OVER_N
    h_f = 0.10
    s2h = math.sqrt(2.0 * h_f)
    sb32, g2_32 = jnp.float32(prior.sigma_b), jnp.float32(prior.gamma2)

    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lon))
    om_a, om_b, om_u, om_v = om1.a, om1.b, om1.u, om1.v
    om2_a, om2_b, om2_u, om2_v = om_a * om_a, om_b * om_b, om_u * om_u, om_v * om_v

    key = jr.key(980_000 + SEED * 97 + N * 23 + D * 5)
    key, k_init = jr.split(key)
    bank0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))

    @jax.jit
    def _mean_phi(bk: OrdinalParams) -> jnp.ndarray:
        ps = jax.vmap(lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, "ordinal"))(bk)
        return jnp.mean(ps, axis=0)

    @jax.jit
    def run_chunk(bk0: OrdinalParams, step_off: jnp.ndarray, rng_k: jax.Array):
        def body(bk: OrdinalParams, loc_i):
            t = step_off + loc_i
            k_step, k_g = jr.split(jr.fold_in(rng_k, loc_i), 2)
            ps = jax.vmap(lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, "ordinal"))(bk)
            mu_hat = jnp.mean(ps, axis=0)
            inv_z32 = (lon / jnp.maximum(mu_hat, Z_FLOOR)).astype(jnp.float32)

            def one_em(z1, k1):
                m32 = _latent_scores_zeta(z1, tr, prior).astype(jnp.float32)
                w32 = _edge_grad_weight_f32(m32, inv_z32, tr, prior.sigma0, "ordinal")
                zU32, zV32 = z1.U.astype(jnp.float32), z1.V.astype(jnp.float32)
                ga = (sb32 * jax.ops.segment_sum(w32, tr.i_idx, num_segments=I)).astype(jnp.float64) - z1.a
                gb = (sb32 * jax.ops.segment_sum(w32, tr.j_idx, num_segments=J)).astype(jnp.float64) - z1.b
                gU = (g2_32 * jax.ops.segment_sum(w32[:, None] * zV32[tr.j_idx], tr.i_idx, num_segments=I)).astype(jnp.float64) - z1.U
                gV = (g2_32 * jax.ops.segment_sum(w32[:, None] * zU32[tr.i_idx], tr.j_idx, num_segments=J)).astype(jnp.float64) - z1.V
                xi = sample_std_normal_params(k1, I, J, D)
                return OrdinalParams(
                    a=z1.a + h_f * (om2_a * ga) + s2h * (om_a * xi.a),
                    b=z1.b + h_f * (om2_b * gb) + s2h * (om_b * xi.b),
                    U=z1.U + h_f * (om2_u[:, None] * gU) + s2h * (om_u[:, None] * xi.U),
                    V=z1.V + h_f * (om2_v[:, None] * gV) + s2h * (om_v[:, None] * xi.V),
                )

            bk_n = jax.vmap(one_em)(bk, jr.split(k_step, N))
            do_g = ((t + 1) % 4) == 0
            ks_g = jr.split(k_g, N)
            bk_n = jax.lax.cond(
                do_g,
                lambda a: jax.vmap(lambda z1, k1: _apply_gauge_whitened(z1, prior, k1))(a[0], a[1]),
                lambda a: a[0],
                (bk_n, ks_g),
            )
            return bk_n, mu_hat

        bk_f, mus = jax.lax.scan(body, bk0, jnp.arange(chunk_size, dtype=jnp.int64))
        pt1, _ = _eval_pred_batch(bk_f, te, prior, "ordinal")
        return bk_f, jnp.mean(mus, axis=0), pt1

    key, kw = jr.split(key)
    jax.block_until_ready(run_chunk(bank0, jnp.int64(0), kw)[2])

    pt0, _ = _eval_pred_batch(bank0, te, prior, "ordinal")
    z0 = _mean_phi(bank0)
    jax.block_until_ready(pt0)
    wall_blk = [0.0]
    P_blk = [np.asarray(pt0, dtype=np.float64)]
    z_blk = [np.asarray(z0, dtype=np.float64)]

    bank = bank0
    t0 = time.perf_counter()
    for b in range(1, N_BLOCKS + 1):
        step_off = (b - 1) * chunk_size
        key, k_ch = jr.split(key)
        bank, z_ch, pt1 = run_chunk(bank, jnp.int64(step_off), k_ch)
        jax.block_until_ready(pt1)
        elapsed = time.perf_counter() - t0
        wall_blk.append(float(elapsed))
        z_blk.append(np.asarray(z_ch, dtype=np.float64))
        P_blk.append(np.asarray(pt1, dtype=np.float64))
        cur = b * chunk_size
        if cur % 4_000 == 0:
            print(f"  [MFLD] step={cur:5d}/{T} | t={elapsed:.1f}s", flush=True)

    wall_total = time.perf_counter() - t0
    rows = _evaluate_trace_blocks(ds, z_ref, wall_blk, P_blk, z_blk, "MFLD")
    del wall_blk, P_blk, z_blk
    gc.collect()
    return {"method": "MFLD", "N": N, "T": T, "h_step": h_f, "lam_over_n": lon, "wall_seconds": float(wall_total), "trace": rows}


def main() -> None:
    t_all = time.perf_counter()
    ds = load_movielens_1m(seed=SEED)
    sdir = seed_dir(SEED)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, SEED)
    tr, _, te = build_edges_for_prior(ds, prior)

    ref_path = sdir / "lam1_matched_N16/efp_N16_T20k_outputs.npz"
    z_ref = np.load(ref_path)["z_bar"]

    out_path = sdir / "lam1_matched_N4/trace_N4_T20k.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload: Dict[str, Any] = {
            "seed": SEED,
            "N": N_PARTICLES,
            "T": T_ITERS,
            "lam_over_n": LAM_OVER_N,
            "block_size": BLOCK_SIZE,
            "z_ref_source": str(ref_path),
            "solvers": {},
        }

    for slug, fn in [
        ("stride", trace_stride),
        ("pp_bip", trace_pp_bip),
        ("pp_joint", trace_pp_joint),
        ("mfld", trace_mfld),
    ]:
        if slug in payload["solvers"]:
            print(f"Skipping {slug} (already in {out_path})", flush=True)
            continue
        payload["solvers"][slug] = fn(ds, prior, d_blend, tr, te, z_ref)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved checkpoint JSON -> {out_path}", flush=True)

    print(f"\n[ALL 4 TRACES DONE] total_wall={(time.perf_counter() - t_all) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
