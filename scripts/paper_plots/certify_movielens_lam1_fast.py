#!/usr/bin/env python3
"""Fast Two-Start Untempered Multi-Chain Bipartite inf-GHMC frozen-Q_{z_bar} certifier for MovieLens-1M (lambda = n).

Design (exact detailed balance during frozen equilibration & sampling):
  - K = 16 independent chains processed in particle_block = 8 via jax.vmap + jax.lax.scan:
      * Panel A (chains 0..7):  blind i.i.d. prior N(0, I) initialization
      * Panel B (chains 8..15): solver final_bank initialization (Two-Start mixing audit!)
  - Phase 1 (n_adapt = 600): adapt per-node step sizes (log_eu, log_ev) toward 0.65; refine bias
    preconditioner omega_{a,b} once at step 300 (keeping U,V at blended Fisher); freeze at 600.
  - Phase 2 (n_equil = 600): strictly frozen equilibration under exact detailed balance.
  - Phase 3 (n_keep = 2000): strictly frozen sampling, accumulating per-chain mu_k, strided P_val_k
    & P_test_k (every pred_stride = 5 sweeps), and per-sweep exact [log_q, 32 held-out probes].

Reports three complementary summaries per target (saved to results/paper_plots/movielens/):
  1. two_start:  all 16 chains (Panel A = 8 prior-init vs Panel B = 8 bank-init) — strict mixing test!
  2. prior_only: 8 blind prior-init chains (4 vs 4 split panels) — zero warm-start bias
  3. bank_only:  8 bank-init chains (4 vs 4 split panels) — upper/lower diagnostic contrast
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.certify import _D_L, rank_split_rhat_and_ess, summarize_certification
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams, ordinal_all_class_probs
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _apply_gauge_whitened,
    _feature_from_scores,
    _latent_scores_zeta,
    bipartite_inf_ghmc_step,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    whiten,
)
from run_movielens_v2_benchmark import fit_or_load_phase0_locked, seed_dir


OUT_DIR = ROOT / "results" / "paper_plots" / "movielens" / "lam1_fast_certs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _load_target(seed: int, slug: str) -> Tuple[np.ndarray, OrdinalParams]:
    sdir = seed_dir(seed)
    mapping = {
        "stride_N16": ("lam1_matched_N16/efp_N16_T20k_outputs.npz", "lam1_matched_N16/efp_N16_T20k_final_bank.npz"),
        "stride_N4":  ("lam1_matched_N4/efp_N4_T20k_outputs.npz",   "lam1_matched_N4/efp_N4_T20k_final_bank.npz"),
        "stride_N1":  ("lam1_matched_N1/efp_N1_T20k_outputs.npz",   "lam1_matched_N1/efp_N1_T20k_final_bank.npz"),
        "pp_bip_N16": ("lam1_matched_N16/ps_bip_N16_T20k_probs.npz","lam1_matched_N16/ps_bip_N16_T20k_final_bank.npz"),
        "pp_joint_N16": ("lam1_matched_N16/ps_joint_N16_T20k_probs.npz", "lam1_matched_N16/ps_joint_N16_T20k_final_bank.npz"),
        "mfld_N16":   ("lam1_matched_N16/mfld_N16_T20k_probs.npz",  "lam1_matched_N16/mfld_N16_T20k_final_bank.npz"),
    }
    if slug not in mapping:
        raise ValueError(f"Unknown target slug: {slug}. Choose from {list(mapping.keys())}")
    z_rel, b_rel = mapping[slug]
    z_bar = np.asarray(np.load(sdir / z_rel)["z_bar"], dtype=np.float64)
    fb = np.load(sdir / b_rel)
    bank = OrdinalParams(
        a=jnp.asarray(fb["a"], dtype=jnp.float64),
        b=jnp.asarray(fb["b"], dtype=jnp.float64),
        U=jnp.asarray(fb["U"], dtype=jnp.float64),
        V=jnp.asarray(fb["V"], dtype=jnp.float64),
    )
    return z_bar, bank


def run_fast_twostart_cert(
    ds,
    prior,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    final_bank_theta: OrdinalParams,
    *,
    slug: str,
    seed: int = 0,
    lam_over_n: float = 1.0,
    z_floor: float = 1e-4,
    n_chains_per_start: int = 8,
    particle_block: int = 8,
    n_adapt: int = 600,
    n_equil: int = 600,
    n_keep: int = 2000,
    chunk_size: int = 100,
    pred_stride: int = 5,
    l_lf: int = 3,
    step_jitter: float = 0.15,
    k_gauge: int = 4,
    eps_init: float = 0.70,
    target_accept: float = 0.65,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    K_half = int(n_chains_per_start)
    K = 2 * K_half
    blk = math.gcd(K, max(1, min(K, int(particle_block))))
    n_blks = K // blk
    assert n_adapt % chunk_size == 0
    assert n_equil % chunk_size == 0
    assert n_keep % chunk_size == 0

    inv_z_base = jnp.asarray(
        float(lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor)),
        dtype=jnp.float64,
    )

    # Initial diagonal blended-Fisher preconditioner at tau = 1.0
    om0_r = omega_from_d_blend(d_blend, jnp.array([1.0], dtype=jnp.float64), lam_over_n)
    om1 = BipartiteOmega(a=om0_r.a[0], b=om0_r.b[0], u=om0_r.u[0], v=om0_r.v[0])

    # Build Two-Start initial states in whitened coordinates:
    #   chains [0..K_half-1]       = blind i.i.d. prior N(0, I)
    #   chains [K_half..2*K_half-1] = whitened draws from solver final_bank
    key = jr.key(777_000 + int(seed) * 97 + abs(hash(slug)) % 997)
    key, k_pri, k_jit = jr.split(key, 3)
    z_pri = sample_std_normal_params(k_pri, I, J, D, prefix=(K_half,))

    n_fb = int(final_bank_theta.a.shape[0])
    idx_fb = np.arange(K_half) % n_fb
    fb_sel = jax.tree_util.tree_map(lambda arr: arr[idx_fb], final_bank_theta)
    z_fb = jax.vmap(lambda th1: whiten(th1, prior))(fb_sel)
    if n_fb < K_half:
        # Tiny symmetric perturbation if tiling N=1 or N=4 so bank chains diverge cleanly
        eps_noise = sample_std_normal_params(k_jit, I, J, D, prefix=(K_half,))
        z_fb = jax.tree_util.tree_map(lambda a, e: a + 0.02 * e, z_fb, eps_noise)

    zeta0 = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b], axis=0), z_pri, z_fb)

    # 32 held-out predictive probes for rotation-invariant R-hat
    probe_idx = jnp.asarray(ds.rhat_probe_idx, dtype=jnp.int32)
    n_pr = int(probe_idx.shape[0])
    probe_i, probe_j, probe_y = te.i_idx[probe_idx], te.j_idx[probe_idx], te.y_int[probe_idx]
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)

    def _one_probe_diag(z1: OrdinalParams, psi1: jnp.ndarray) -> jnp.ndarray:
        lpri = -0.5 * (jnp.sum(z1.a * z1.a) + jnp.sum(z1.b * z1.b) + jnp.sum(z1.U * z1.U) + jnp.sum(z1.V * z1.V))
        lq = psi1 + lpri
        m_pr = te.mu0 + sb * (z1.a[probe_i] + z1.b[probe_j]) + g2 * jnp.sum(z1.U[probe_i] * z1.V[probe_j], axis=-1)
        P_pr = ordinal_all_class_probs(
            m_pr, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )
        p_pr = P_pr[jnp.arange(n_pr), probe_y - 1]
        return jnp.concatenate([jnp.array([lq], dtype=jnp.float64), p_pr])

    def _pred_probs_one(z1: OrdinalParams, edges) -> jnp.ndarray:
        m = _latent_scores_zeta(z1, edges, prior)
        return ordinal_all_class_probs(
            m, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )

    def _move_one(z1, om, eu, ev, do_g, k1):
        m0 = _latent_scores_zeta(z1, tr, prior)
        phi0 = _feature_from_scores(m0, tr, prior.sigma0, "ordinal")
        zn, _, phin, psi_n, apu, apv = bipartite_inf_ghmc_step(
            z1, m0, phi0, inv_z_base, jnp.float64(1.0), om, eu, ev, tr, prior, k1,
            likelihood="ordinal", l_lf=l_lf, step_jitter=step_jitter,
            fast_f32_grad=True, use_barrier=False,
        )
        zn = jax.lax.cond(
            do_g,
            lambda args: _apply_gauge_whitened(args[0], prior, args[1]),
            lambda args: args[0],
            (zn, jr.fold_in(k1, 99991)),
        )
        diag1 = _one_probe_diag(zn, psi_n)
        return zn, phin, diag1, apu, apv

    def _move_all(bank, om, eu, ev, do_g, k_all):
        ks = jr.split(k_all, K)
        b_blks = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bank)
        k_blks = ks.reshape((n_blks, blk) + ks.shape[1:])

        def blk_body(_, inp):
            bb, kb = inp
            zn, phin, dg, apu, apv = jax.vmap(lambda z1, k1: _move_one(z1, om, eu, ev, do_g, k1))(bb, kb)
            return None, (zn, phin, dg, apu, apv)

        _, (zn_b, phin_b, dg_b, apu_b, apv_b) = jax.lax.scan(blk_body, None, (b_blks, k_blks))
        bank_n = jax.tree_util.tree_map(lambda a: a.reshape((K,) + a.shape[2:]), zn_b)
        phi_n = phin_b.reshape((K, tr.n))
        dg_n = dg_b.reshape((K, 1 + n_pr))
        apu_n = apu_b.reshape((K, I))
        apv_n = apv_b.reshape((K, J))
        return bank_n, phi_n, dg_n, apu_n, apv_n

    def _eval_pred_all(bank, edges) -> jnp.ndarray:
        b_blks = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bank)
        _, p_b = jax.lax.scan(lambda _, bb: (None, jax.vmap(lambda z1: _pred_probs_one(z1, edges))(bb)), None, b_blks)
        return p_b.reshape((K, edges.n, 5))

    @partial(jax.jit, static_argnames=("n_steps", "adapt_eps"))
    def run_adapt_or_eq(bk0, leu0, lev0, om, step_off, rng_k, n_steps: int, adapt_eps: bool):
        z_a0 = jnp.zeros((I,), dtype=jnp.float64)
        z_b0 = jnp.zeros((J,), dtype=jnp.float64)

        def body(carry, loc_i):
            bk, leu, lev, s1a, s2a, s1b, s2b = carry
            t = step_off + loc_i
            do_g = ((t + 1) % k_gauge) == 0
            k_sw = jr.fold_in(rng_k, loc_i)
            bk_n, _, dg_n, apu, apv = _move_all(bk, om, jnp.exp(leu), jnp.exp(lev), do_g, k_sw)
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 25.0)
                leu_n = jnp.clip(leu + eta * (jnp.mean(apu, axis=0) - target_accept), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + eta * (jnp.mean(apv, axis=0) - target_accept), math.log(1e-3), math.log(3.0))
            else:
                leu_n, lev_n = leu, lev
            return (
                bk_n, leu_n, lev_n,
                s1a + jnp.mean(bk_n.a, axis=0), s2a + jnp.mean(bk_n.a * bk_n.a, axis=0),
                s1b + jnp.mean(bk_n.b, axis=0), s2b + jnp.mean(bk_n.b * bk_n.b, axis=0),
            ), (jnp.mean(apu), jnp.mean(apv), dg_n[:, 0])

        (bk_f, leuf, levf, s1a, s2a, s1b, s2b), (apuh, apvh, lqs) = jax.lax.scan(
            body, (bk0, leu0, lev0, z_a0, z_a0, z_b0, z_b0), jnp.arange(n_steps, dtype=jnp.int32)
        )
        inv_s = 1.0 / float(n_steps)
        return (
            bk_f, leuf, levf, jnp.mean(apuh), jnp.mean(apvh),
            s1a * inv_s, s2a * inv_s, s1b * inv_s, s2b * inv_s, lqs,
        )

    @jax.jit
    def run_keep_chunk(bk0, eu, ev, om, step_off, rng_k):
        def body(carry, loc_i):
            bk, mu_acc, pv_acc, pt_acc, pcnt = carry
            t = step_off + loc_i
            do_g = ((t + 1) % k_gauge) == 0
            k_sw = jr.fold_in(rng_k, loc_i)
            bk_n, phi_n, dg_n, apu, apv = _move_all(bk, om, eu, ev, do_g, k_sw)
            mu_n = mu_acc + phi_n
            do_p = ((t + 1) % pred_stride) == 0

            def _add_pred(args):
                pv_c, pt_c, b_c = args
                return pv_c + _eval_pred_all(b_c, va), pt_c + _eval_pred_all(b_c, te)

            pv_n, pt_n = jax.lax.cond(do_p, _add_pred, lambda a: (a[0], a[1]), (pv_acc, pt_acc, bk_n))
            pcnt_n = pcnt + jnp.where(do_p, jnp.int32(1), jnp.int32(0))
            return (bk_n, mu_n, pv_n, pt_n, pcnt_n), (dg_n, jnp.mean(apu), jnp.mean(apv))

        mu0 = jnp.zeros((K, tr.n), dtype=jnp.float64)
        pv0 = jnp.zeros((K, va.n, 5), dtype=jnp.float64)
        pt0 = jnp.zeros((K, te.n, 5), dtype=jnp.float64)
        (bk_f, mu_s, pv_s, pt_s, pcnt_f), (dgs, apus, apvs) = jax.lax.scan(
            body, (bk0, mu0, pv0, pt0, jnp.int32(0)), jnp.arange(chunk_size, dtype=jnp.int32)
        )
        # dgs: (chunk_size, K, 33) -> (K, chunk_size, 33)
        return bk_f, mu_s, pv_s, pt_s, pcnt_f, jnp.transpose(dgs, (1, 0, 2)), jnp.mean(apus), jnp.mean(apvs)

    log_eu = jnp.full((I,), math.log(eps_init), dtype=jnp.float64)
    log_ev = jnp.full((J,), math.log(eps_init), dtype=jnp.float64)
    zeta = zeta0

    print(f"\n=== [{slug} seed={seed} lam=n] Fast Two-Start Frozen-Q_z Cert (K={K}={K_half} prior + {K_half} bank) ===", flush=True)
    # Phase 1: Adaptation (refine bias omega halfway through, then lock step sizes)
    half_ad = n_adapt // 2
    key, k1, k2 = jr.split(key, 3)
    zeta, log_eu, log_ev, apu1, apv1, m1a, m2a, m1b, m2b, lq_ad1 = run_adapt_or_eq(
        zeta, log_eu, log_ev, om1, jnp.int32(0), k1, half_ad, True
    )
    jax.block_until_ready(apu1)
    # Empirical bias variance blend (exact same rule as run_movielens_efp_bipartite_inf_ghmc)
    va_e = np.maximum(np.asarray(m2a) - np.asarray(m1a) ** 2, 1e-5)
    vb_e = np.maximum(np.asarray(m2b) - np.asarray(m1b) ** 2, 1e-5)
    om0_a = np.asarray(om1.a, dtype=np.float64)
    om0_b = np.asarray(om1.b, dtype=np.float64)
    om1 = BipartiteOmega(
        a=jnp.asarray(np.clip(np.sqrt(0.5 * va_e + 0.5 * om0_a ** 2), 0.35 * om0_a, 3.0 * om0_a), dtype=jnp.float64),
        b=jnp.asarray(np.clip(np.sqrt(0.5 * vb_e + 0.5 * om0_b ** 2), 0.35 * om0_b, 3.0 * om0_b), dtype=jnp.float64),
        u=om1.u,
        v=om1.v,
    )
    zeta, log_eu, log_ev, apu2, apv2, _, _, _, _, lq_ad2 = run_adapt_or_eq(
        zeta, log_eu, log_ev, om1, jnp.int32(half_ad), k2, n_adapt - half_ad, True
    )
    jax.block_until_ready(apu2)
    lq_ad2_np = np.asarray(lq_ad2)
    print(
        f"  [Adapt {n_adapt}] acc={float(apu2):.3f}/{float(apv2):.3f} | "
        f"log_q(prior)={lq_ad2_np[-1, :K_half].mean():.1f} vs log_q(bank)={lq_ad2_np[-1, K_half:].mean():.1f} | "
        f"t={time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Phase 2: Frozen equilibration
    key, k_eq = jr.split(key)
    zeta, log_eu, log_ev, apu_eq, apv_eq, _, _, _, _, lq_eq = run_adapt_or_eq(
        zeta, log_eu, log_ev, om1, jnp.int32(n_adapt), k_eq, n_equil, False
    )
    jax.block_until_ready(apu_eq)
    lq_eq_np = np.asarray(lq_eq)
    print(
        f"  [Equil {n_equil}] acc={float(apu_eq):.3f}/{float(apv_eq):.3f} | "
        f"log_q(prior)={lq_eq_np[-1, :K_half].mean():.1f} vs log_q(bank)={lq_eq_np[-1, K_half:].mean():.1f} | "
        f"t={time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Phase 3: Frozen sampling
    eu_f, ev_f = jnp.exp(log_eu), jnp.exp(log_ev)
    mu_acc_np = np.zeros((K, tr.n), dtype=np.float64)
    pv_acc_np = np.zeros((K, va.n, 5), dtype=np.float64)
    pt_acc_np = np.zeros((K, te.n, 5), dtype=np.float64)
    pcnt_tot = 0
    diag_chunks: List[np.ndarray] = []
    apu_list, apv_list = [], []

    n_chunks = n_keep // chunk_size
    for c_i in range(n_chunks):
        key, k_ch = jr.split(key)
        step_off = n_adapt + n_equil + c_i * chunk_size
        zeta, mu_c, pv_c, pt_c, pcnt_c, dg_c, apu_c, apv_c = run_keep_chunk(
            zeta, eu_f, ev_f, om1, jnp.int32(step_off), k_ch
        )
        jax.block_until_ready(apu_c)
        mu_acc_np += np.asarray(mu_c, dtype=np.float64)
        pv_acc_np += np.asarray(pv_c, dtype=np.float64)
        pt_acc_np += np.asarray(pt_c, dtype=np.float64)
        pcnt_tot += int(pcnt_c)
        diag_chunks.append(np.asarray(dg_c, dtype=np.float64))
        apu_list.append(float(apu_c))
        apv_list.append(float(apv_c))
        if (c_i + 1) % 5 == 0 or (c_i + 1) == n_chunks:
            dg_last = diag_chunks[-1][:, :, 0]
            print(
                f"  [Keep {(c_i+1)*chunk_size:4d}/{n_keep}] acc={apu_list[-1]:.3f}/{apv_list[-1]:.3f} | "
                f"log_q(prior)={dg_last[:K_half].mean():.1f}±{dg_last[:K_half].mean(1).std():.1f} vs "
                f"log_q(bank)={dg_last[K_half:].mean():.1f}±{dg_last[K_half:].mean(1).std():.1f} | "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    mu_chains = mu_acc_np / float(n_keep)
    pv_chains = pv_acc_np / float(max(pcnt_tot, 1))
    pt_chains = pt_acc_np / float(max(pcnt_tot, 1))
    diag_chains = np.concatenate(diag_chunks, axis=1)  # (K, n_keep, 33)

    # 1. Full Two-Start summary (Panel A = 8 prior-init, Panel B = 8 bank-init)
    sum_2s = summarize_certification(
        ds, z_bar, z_floor, mu_chains, pv_chains, pt_chains, diag_chains,
        label=f"FastTwoStart-{slug}-s{seed}", wall_seconds=wall_s,
    )
    # 2. Pure Prior-Init summary (chains 0..7, split 4 vs 4)
    sum_pri = summarize_certification(
        ds, z_bar, z_floor, mu_chains[:K_half], pv_chains[:K_half], pt_chains[:K_half], diag_chains[:K_half],
        label=f"FastPrior-{slug}-s{seed}", wall_seconds=wall_s,
    )
    # 3. Pure Bank-Init summary (chains 8..15, split 4 vs 4)
    sum_bnk = summarize_certification(
        ds, z_bar, z_floor, mu_chains[K_half:], pv_chains[K_half:], pt_chains[K_half:], diag_chains[K_half:],
        label=f"FastBank-{slug}-s{seed}", wall_seconds=wall_s,
    )

    mu_pri = np.mean(mu_chains[:K_half], axis=0)
    mu_bnk = np.mean(mu_chains[K_half:], axis=0)
    dl_pri_vs_bnk = _D_L(mu_pri, np.maximum(mu_bnk, 1e-12))
    dl_bnk_vs_pri = _D_L(mu_bnk, np.maximum(mu_pri, 1e-12))

    P_pri = np.mean(pt_chains[:K_half], axis=0)
    P_bnk = np.mean(pt_chains[K_half:], axis=0)
    mean_tv_pri_vs_bnk = float(np.mean(0.5 * np.sum(np.abs(P_pri - P_bnk), axis=-1)))

    lq_pri = diag_chains[:K_half, :, 0]
    lq_bnk = diag_chains[K_half:, :, 0]

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("P_val", "P_test")}

    eval_2s = evaluate_predictions(sum_2s["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    eval_pri = evaluate_predictions(sum_pri["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    eval_bnk = evaluate_predictions(sum_bnk["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)

    # Keep only scalar fields in test_eval
    def _clean_ev(ev: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in ev.items() if not isinstance(v, (np.ndarray, list, dict))}

    result = {
        "slug": slug,
        "seed": int(seed),
        "lam_over_n": float(lam_over_n),
        "z_floor": float(z_floor),
        "config": {
            "K_total": K, "K_prior": K_half, "K_bank": K_half, "particle_block": blk,
            "n_adapt": n_adapt, "n_equil": n_equil, "n_keep": n_keep, "pred_stride": pred_stride,
            "l_lf": l_lf, "step_jitter": step_jitter, "k_gauge": k_gauge,
        },
        "acc_u_keep": float(np.mean(apu_list)),
        "acc_v_keep": float(np.mean(apv_list)),
        "wall_seconds": float(wall_s),
        "two_start_diagnostics": {
            "log_q_prior_mean": float(lq_pri.mean()),
            "log_q_prior_chain_sd": float(lq_pri.mean(axis=1).std(ddof=1)),
            "log_q_bank_mean": float(lq_bnk.mean()),
            "log_q_bank_chain_sd": float(lq_bnk.mean(axis=1).std(ddof=1)),
            "log_q_diff_prior_minus_bank": float(lq_pri.mean() - lq_bnk.mean()),
            "dl_mu_prior_to_bank": float(dl_pri_vs_bnk),
            "dl_mu_bank_to_prior": float(dl_bnk_vs_pri),
            "mean_test_tv_prior_vs_bank": float(mean_tv_pri_vs_bnk),
            "per_chain_log_q_means": [float(x) for x in diag_chains[:, :, 0].mean(axis=1)],
        },
        "two_start": _strip(sum_2s),
        "prior_only": _strip(sum_pri),
        "bank_only": _strip(sum_bnk),
        "test_eval_two_start": _clean_ev(eval_2s),
        "test_eval_prior_only": _clean_ev(eval_pri),
        "test_eval_bank_only": _clean_ev(eval_bnk),
    }

    out_p = OUT_DIR / f"fast_cert_{slug}_s{seed}.json"
    out_p.write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    print(f"\n  [SAVED] {out_p} (wall={wall_s:.1f}s)")
    print(f"  TWO-START (16 ch: 8 pri vs 8 bnk): G_plug={sum_2s['gap_plug']:.4e}  G_split={sum_2s['gap_split']:.4e} ± {sum_2s['gap_jk_se']:.2e}  G_quad={sum_2s['gap_quad']:.4e}  Rhat_lq={sum_2s['rhat_logq']:.4f} (ESS={sum_2s['ess_logq']:.0f})  maxR32={sum_2s['max_rhat_probe32']:.4f}  NLL={sum_2s['test_nll']:.5f}")
    print(f"  PRIOR-ONLY (8 ch: 4 vs 4):         G_plug={sum_pri['gap_plug']:.4e}  G_split={sum_pri['gap_split']:.4e} ± {sum_pri['gap_jk_se']:.2e}  G_quad={sum_pri['gap_quad']:.4e}  Rhat_lq={sum_pri['rhat_logq']:.4f} (ESS={sum_pri['ess_logq']:.0f})  maxR32={sum_pri['max_rhat_probe32']:.4f}  NLL={sum_pri['test_nll']:.5f}")
    print(f"  BANK-ONLY  (8 ch: 4 vs 4):         G_plug={sum_bnk['gap_plug']:.4e}  G_split={sum_bnk['gap_split']:.4e} ± {sum_bnk['gap_jk_se']:.2e}  G_quad={sum_bnk['gap_quad']:.4e}  Rhat_lq={sum_bnk['rhat_logq']:.4f} (ESS={sum_bnk['ess_logq']:.0f})  maxR32={sum_bnk['max_rhat_probe32']:.4f}  NLL={sum_bnk['test_nll']:.5f}")
    print(f"  PRIOR vs BANK CHECK:               d_logq={lq_pri.mean() - lq_bnk.mean():+.1f}  D_L(pri||bnk)={dl_pri_vs_bnk:.3e}  TV={mean_tv_pri_vs_bnk:.5f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--targets", type=str, default="stride_N16")
    parser.add_argument("--n-adapt", type=int, default=600)
    parser.add_argument("--n-equil", type=int, default=600)
    parser.add_argument("--n-keep", type=int, default=2000)
    args = parser.parse_args()

    ds = load_movielens_1m(seed=args.seed)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, args.seed)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    all_res = {}
    for slug in targets:
        z_bar, fb = _load_target(args.seed, slug)
        all_res[slug] = run_fast_twostart_cert(
            ds, prior, d_blend, z_bar, fb,
            slug=slug, seed=args.seed,
            n_adapt=args.n_adapt, n_equil=args.n_equil, n_keep=args.n_keep,
        )
    if len(targets) > 1:
        sp = OUT_DIR / f"fast_cert_summary_s{args.seed}.json"
        sp.write_text(json.dumps(all_res, indent=2, default=_json_default), encoding="utf-8")
        print(f"\n[SAVED SUMMARY] {sp}", flush=True)


if __name__ == "__main__":
    main()
