#!/usr/bin/env python3
"""Collect the 64 MovieLens-1M draws (seed 0, lambda = n) required for ML9 (`ml9_rating_strip`):

1. `results/paper_plots/movielens/ml9_stride_N16_64draws.npz`:
   - 64 STRIDE draws: the 16 particles of the converged N = 16 (lambda = n, seed 0) run
     at 4 widely spaced tail iterations (t = 20k, 21k, 22k, 23k; 1,000 sweeps apart),
     starting directly from `efp_N16_T20k_final_bank.npz` + `z_final`.
2. `results/paper_plots/movielens/ml9_bayes_d2_flex_64draws.npz`:
   - 64 draws from the exact seed-0 Gibbs sampler of Bayes (D = 2, learnt sigma_0)
     (16 evenly spaced draws per chain across 4 chains), cross-checked against cached
     `baseline_bayes_D2_flex_probs.npz`.
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import math
from pathlib import Path
import sys
import time
from typing import NamedTuple

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from paper_plots.style import DATA_ROOT
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.model import OrdinalParams, latent_scores, ordinal_all_class_probs
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _apply_gauge_whitened,
    _eval_psi_and_phi_zeta,
    bipartite_inf_ghmc_step,
    build_edges_for_prior,
    fit_phase0_map_and_link,
    omega_from_d_blend,
    run_exact_gibbs_baseline,
    unwhiten,
    whiten,
)
from run_movielens_v2_benchmark import (
    LOCKED_SIGMA_B,
    LOCKED_SIGMA_LAT,
    fit_or_load_phase0_locked,
    seed_dir,
)

ML_DIR = DATA_ROOT / "movielens"
ML_DIR.mkdir(parents=True, exist_ok=True)


def collect_stride_64draws() -> None:
    out_p = ML_DIR / "ml9_stride_N16_64draws.npz"
    if out_p.exists():
        print(f"[SKIP] {out_p} already exists.", flush=True)
        return

    t0 = time.perf_counter()
    print("\n=== Collecting 64 STRIDE (N=16, lam=n, seed=0) tail draws (4 snaps x 16 particles) ===", flush=True)
    ds = load_movielens_1m(seed=0)
    sdir = seed_dir(0)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, 0)
    tr, _, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank

    fb = np.load(sdir / "lam1_matched_N16/efp_N16_T20k_final_bank.npz")
    eo = np.load(sdir / "lam1_matched_N16/efp_N16_T20k_outputs.npz")
    th0 = OrdinalParams(
        a=jnp.asarray(fb["a"], dtype=jnp.float64),
        b=jnp.asarray(fb["b"], dtype=jnp.float64),
        U=jnp.asarray(fb["U"], dtype=jnp.float64),
        V=jnp.asarray(fb["V"], dtype=jnp.float64),
    )
    zeta0 = whiten(th0, prior)
    z_cur = jnp.asarray(eo["z_final"], dtype=jnp.float64)
    N = int(th0.a.shape[0])
    assert N == 16

    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), 1.0))
    z_floor = 1e-4
    gain_c, gain_beta, gain_b = 1.5, 1.0, 500.0
    target_acc = 0.65
    blk = 8
    n_blks = N // blk
    chunk_size = 100

    def _move_one(z1, inv_z_base, om, eu, ev, do_g, k1):
        _, m0, phi0 = _eval_psi_and_phi_zeta(z1, inv_z_base, tr, prior, "ordinal")
        zn, _, phin, _, apu, apv = bipartite_inf_ghmc_step(
            z1, m0, phi0, inv_z_base, jnp.float64(1.0), om, eu, ev, tr, prior, k1,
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
        b_blks = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bank)
        k_blks = ks.reshape((n_blks, blk) + ks.shape[1:])

        def blk_body(_, inp):
            bb, kb = inp
            zn, phin, apu, apv = jax.vmap(lambda z1, k1: _move_one(z1, inv_z_base, om, eu, ev, do_g, k1))(bb, kb)
            return None, (zn, phin, apu, apv)

        _, (zn_b, phin_b, apu_b, apv_b) = jax.lax.scan(blk_body, None, (b_blks, k_blks))
        bank_n = jax.tree_util.tree_map(lambda a: a.reshape((N,) + a.shape[2:]), zn_b)
        phi_n = phin_b.reshape((N, tr.n))
        apu_n = apu_b.reshape((N, I))
        apv_n = apv_b.reshape((N, J))
        return bank_n, jnp.mean(phi_n, axis=0), jnp.mean(apu_n, axis=0), jnp.mean(apv_n, axis=0)

    class _State(NamedTuple):
        bank: OrdinalParams
        z: jnp.ndarray
        log_eu: jnp.ndarray
        log_ev: jnp.ndarray
        step_t: jnp.ndarray

    @jax.jit
    def run_chunk(st0: _State, om: BipartiteOmega, adapt_eps: jnp.ndarray, rng_k: jax.Array):
        def body(st: _State, loc_i):
            t = st.step_t
            t_f = t.astype(jnp.float64)
            inv_z_base = 1.0 / jnp.maximum(st.z, z_floor)
            do_g = ((t + 1) % 4) == 0
            bank_n, mu_hat, apu, apv = _move_bank(
                st.bank, inv_z_base, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev), do_g, jr.fold_in(rng_k, loc_i)
            )
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = (1.0 - gamma_t) * st.z + gamma_t * mu_hat
            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - 20_000.0) / 25.0)
            leu_n = jnp.where(adapt_eps, jnp.clip(st.log_eu + eta * (apu - target_acc), math.log(1e-3), math.log(3.0)), st.log_eu)
            lev_n = jnp.where(adapt_eps, jnp.clip(st.log_ev + eta * (apv - target_acc), math.log(1e-3), math.log(3.0)), st.log_ev)
            return _State(bank=bank_n, z=z_next, log_eu=leu_n, log_ev=lev_n, step_t=t + jnp.int64(1)), (jnp.mean(apu), jnp.mean(apv))

        st_f, (apu_h, apv_h) = jax.lax.scan(body, st0, jnp.arange(chunk_size, dtype=jnp.int64))
        return st_f, jnp.mean(apu_h), jnp.mean(apv_h)

    state = _State(
        bank=zeta0,
        z=z_cur,
        log_eu=jnp.full((I,), math.log(0.70), dtype=jnp.float64),
        log_ev=jnp.full((J,), math.log(0.70), dtype=jnp.float64),
        step_t=jnp.int64(20_000),
    )

    # Snapshot 0: exact converged final bank at t = 20,000
    snap_iters = [20_000]
    snaps_a = [np.asarray(fb["a"], dtype=np.float64)]
    snaps_b = [np.asarray(fb["b"], dtype=np.float64)]
    snaps_U = [np.asarray(fb["U"], dtype=np.float64)]
    snaps_V = [np.asarray(fb["V"], dtype=np.float64)]

    key = jr.key(991_000)
    # 30 chunks = 3,000 tail iterations (adapt eps during first 4 chunks = 400 steps to match ~0.65 acc,
    # then hold eps fixed for remaining 2,600 steps; save banks at t = 21k, 22k, 23k)
    for ch in range(1, 31):
        key, k_ch = jr.split(key)
        adapt_flag = jnp.bool_(ch <= 4)
        state, apu_c, apv_c = run_chunk(state, om1, adapt_flag, k_ch)
        jax.block_until_ready(apu_c)
        cur = int(state.step_t)
        if ch in (4, 10, 20, 30):
            print(f"  [STRIDE tail] t={cur} | acc_u={float(apu_c):.3f} acc_v={float(apv_c):.3f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if cur in (21_000, 22_000, 23_000):
            th_cur = unwhiten(state.bank, prior)
            snap_iters.append(cur)
            snaps_a.append(np.asarray(th_cur.a, dtype=np.float64))
            snaps_b.append(np.asarray(th_cur.b, dtype=np.float64))
            snaps_U.append(np.asarray(th_cur.U, dtype=np.float64))
            snaps_V.append(np.asarray(th_cur.V, dtype=np.float64))

    a_all = np.concatenate(snaps_a, axis=0)  # (64, I)
    b_all = np.concatenate(snaps_b, axis=0)  # (64, J)
    U_all = np.concatenate(snaps_U, axis=0)  # (64, I, 2)
    V_all = np.concatenate(snaps_V, axis=0)  # (64, J, 2)
    iter_id = np.repeat(np.array(snap_iters, dtype=np.int64), N)
    particle_id = np.tile(np.arange(N, dtype=np.int64), len(snap_iters))

    # Sanity check: 64-draw mixture held-out NLL on test set
    @jax.jit
    def _eval_64_nll(a64, b64, U64, V64):
        def body(acc, idx):
            th1 = OrdinalParams(a=a64[idx], b=b64[idx], U=U64[idx], V=V64[idx])
            m = latent_scores(th1, te)
            P = ordinal_all_class_probs(m, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4)
            return acc + P, None
        P_sum, _ = jax.lax.scan(body, jnp.zeros((te.n, 5), dtype=jnp.float64), jnp.arange(a64.shape[0]))
        return P_sum / float(a64.shape[0])

    P64 = np.asarray(_eval_64_nll(
        jnp.asarray(a_all), jnp.asarray(b_all), jnp.asarray(U_all), jnp.asarray(V_all)
    ), dtype=np.float64)
    nll64 = float(-np.mean(np.log(np.maximum(P64[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    print(f"  [STRIDE 64-draw check] test NLL (64 draws) = {nll64:.5f} (ref full tail = 1.16075)", flush=True)

    np.savez_compressed(
        out_p,
        a=a_all.astype(np.float32),
        b=b_all.astype(np.float32),
        U=U_all.astype(np.float32),
        V=V_all.astype(np.float32),
        iter_id=iter_id,
        particle_id=particle_id,
        mu0=np.float64(ds.mu0),
        sigma0=np.float64(prior.sigma0),
        tau1=np.float64(prior.tau1),
        tau2=np.float64(prior.tau2),
        tau3=np.float64(prior.tau3),
        tau4=np.float64(prior.tau4),
        test_nll_64=np.float64(nll64),
    )
    print(f"[SAVED] {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


def collect_bayes_d2_flex_64draws() -> None:
    out_p = ML_DIR / "ml9_bayes_d2_flex_64draws.npz"
    if out_p.exists():
        print(f"[SKIP] {out_p} already exists.", flush=True)
        return

    t0 = time.perf_counter()
    print("\n=== Collecting 64 Bayes (D=2, learnt sigma0, seed=0) Gibbs draws ===", flush=True)
    ds = load_movielens_1m(seed=0)
    sdir = seed_dir(0)
    p0_f = fit_phase0_map_and_link(
        ds, rank=2, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        likelihood="ordinal", calibrate_link=True, seed=0,
    )
    pr_f = p0_f["prior"]
    bres = run_exact_gibbs_baseline(
        ds, pr_f, likelihood="ordinal", n_chains=4, n_burnin=800, n_sweeps=1_600, thin=4,
        save_n_draws=64, seed=0, label="Bayes-D2-Flex-ML9-s0",
    )
    draws = bres["saved_draws"]
    assert len(draws) == 64, f"Expected 64 draws, got {len(draws)}"

    # Cross-check against cached baseline_bayes_D2_flex_probs.npz
    p_cached = np.load(sdir / "baseline_bayes_D2_flex_probs.npz")["P_test"]
    max_diff = float(np.max(np.abs(bres["P_test"] - p_cached)))
    print(f"  [Bayes-D2-Flex check] max |P_test - cached| = {max_diff:.3e} | test NLL = {bres['test_nll']:.5f}", flush=True)

    np.savez_compressed(
        out_p,
        a=np.stack([d[0] for d in draws]).astype(np.float32),
        b=np.stack([d[1] for d in draws]).astype(np.float32),
        U=np.stack([d[2] for d in draws]).astype(np.float32),
        V=np.stack([d[3] for d in draws]).astype(np.float32),
        mu0=np.float64(ds.mu0),
        sigma0=np.float64(pr_f.sigma0),
        tau1=np.float64(pr_f.tau1),
        tau2=np.float64(pr_f.tau2),
        tau3=np.float64(pr_f.tau3),
        tau4=np.float64(pr_f.tau4),
        max_diff_cached_probs=np.float64(max_diff),
    )
    print(f"[SAVED] {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    collect_stride_64draws()
    collect_bayes_d2_flex_64draws()


if __name__ == "__main__":
    main()
