"""Production Benchmark Runner for Elevated MovieLens-1M PrO-EFP (v2).

Locked Statistical Model (genuinely high-dimensional parametric space, single principled lambda):
  - Data: Full MovieLens-1M (I=6,034 users, J=3,260 movies, n_train=798,742 ratings).
  - Likelihood: Proper 5-class Ordinal Probit PMF, rank D=2 (p_theta = 27,882 parameters),
    intrinsic human repeat-rating scale sigma0 = 0.60 stars, interior integer-bin cutpoints
    (tau2=2.5, tau3=3.5), outer cutpoints (tau1, tau4) calibrated strictly on training split.
  - Regularization: Principled high-dimensional PAC-Bayes scaling lambda = sqrt(n * p_theta)
    (= 149,233 = 0.18684 * n).

Stages (--stage):
  probe     : Phase-0 training calibration, Bias-Reference NRPT speed & barrier probe (locks R)
  efp_suite : PrO-EFP N=1 (Bipartite-PT-EFP Prior & Bayes two-start + untempered N=1) and
              higher-N (Bipartite-PT-EFP N_cold=4 + untempered N=4, 8, 16)
  baselines : Exact Gibbs Bayes-D2 (same model), Bayes-D2-Flex (sigma0 calibrated),
              Bayes-D10-Flex (102k params), Tempered-Bayes-D2 (val-tuned eta),
              PS-MCMC-Joint (standard global HMC), PS-MCMC-Bipartite-PiG (matched kernel)
  certify   : Standalone 4-ladder Bias-Reference Bipartite-NRPT frozen-Q_{z_bar} certification
              for every exported PrO-EFP solution (plus PS-MCMC induced z_bar check)
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset, load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions, paired_bootstrap_diff
from pro_efp.movielens.model import (
    OrdinalParams,
    PriorSpec,
    latent_scores,
    log_prior,
    ordinal_prob_dynamic_cuts,
)
from pro_efp.movielens.pt_efp import (
    BiasReference,
    BipartiteNRPTCertConfig,
    BipartiteOmega,
    MovieLensEFPGHMCConfig,
    MovieLensPTEFPConfig,
    _compute_phi_lr,
    _make_batched_ladder_mover,
    bregman_d_l,
    build_bias_reference,
    build_edges_for_prior,
    build_movielens_blended_precond,
    fit_cold_bias_reference,
    certify_movielens_bipartite_nrpt,
    fit_phase0_map_and_link,
    omega_from_d_blend,
    probe_movielens_nrpt_barrier,
    run_exact_gibbs_baseline,
    run_movielens_efp_bipartite_inf_ghmc,
    run_movielens_pt_efp,
    sample_reference_params,
)
from pro_efp.movielens.ps_baselines_v2 import (
    MFLDV2Config,
    PSMCMCBipartiteConfig,
    PSMCMCJointConfig,
    run_mfld_v2,
    run_ps_mcmc_bipartite_pig,
    run_ps_mcmc_joint,
    run_tempered_bayes_ordinal,
)

LOCKED_RANK = 2
LOCKED_SIGMA_B = 0.50
LOCKED_SIGMA_LAT = 0.60
LOCKED_SIGMA0 = 0.60


def seed_dir(seed: int) -> Path:
    d = Path(f"results/movielens_v2/seed{seed}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def lam_pac_bayes_frac(ds: MovieLensDataset, rank: int = LOCKED_RANK) -> float:
    p_theta = (rank + 1) * (ds.I + ds.J)
    return float(math.sqrt(float(ds.n_train) * float(p_theta)) / float(ds.n_train))


def clean_ord_eval(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nll": ev["nll"],
        "nll_pol": ev["nll_polarizing"],
        "nll_con": ev["nll_consensus"],
        "rps": ev["rps"],
        "rps_pol": ev["rps_polarizing"],
        "rps_con": ev["rps_consensus"],
        "brier": ev["brier"],
        "acc": ev["acc"],
        "rmse": ev["rmse"],
        "ece_rpit": ev["pit_all"]["ece_rpit"],
        "ece_rpit_pol": ev["pit_polarizing"]["ece_rpit"],
        "ece_rpit_con": ev["pit_consensus"]["ece_rpit"],
        "cov50_all": ev["pit_all"]["cov50"],
        "cov80_all": ev["pit_all"]["cov80"],
        "cov80_pol": ev["pit_polarizing"]["cov80"],
        "cov80_con": ev["pit_consensus"]["cov80"],
        "ece_ge4": ev["ece_ge4"],
        "ece_pmax": ev["ece_pmax"],
        "sr_pmax_top20": ev["tail_pmax"]["top20"]["surprise_ratio"],
        "sr_pmax_top30": ev["tail_pmax"]["top30"]["surprise_ratio"],
        "sr_ge4_top20": ev["tail_ge4"]["top20"]["surprise_ratio"],
        "sr_ge4_top30": ev["tail_ge4"]["top30"]["surprise_ratio"],
        "n_gt_5_nats": ev["n_gt_5_nats"],
        "n_gt_8_nats": ev["n_gt_8_nats"],
        "n_gt_10_nats": ev["n_gt_10_nats"],
        "max_nll": ev["max_nll"],
        "p999_nll": ev["p999_nll"],
    }


def fit_or_load_phase0_locked(ds: MovieLensDataset, seed: int) -> Tuple[PriorSpec, OrdinalParams, BipartiteOmega, BiasReference, Dict[str, Any]]:
    """Training-only Phase-0 calibration for the locked D=2, sigma0=0.60 Ordinal Probit model:
    calibrates outer cutpoints (tau1, tau4) jointly with theta_MAP strictly on the training split
    while keeping sigma0 = 0.60 fixed, then builds blended Fisher `d_blend` and Bias-Reference `pi_0`.
    """
    sdir = seed_dir(seed)
    meta_p = sdir / "phase0_locked.json"
    arr_p = sdir / "phase0_locked_arrays.npz"
    lam_frac = lam_pac_bayes_frac(ds, LOCKED_RANK)

    if meta_p.exists() and arr_p.exists():
        meta = json.loads(meta_p.read_text())
        pr_d = meta["prior"]
        prior = PriorSpec(
            rank=pr_d["rank"], sigma_b=pr_d["sigma_b"], sigma_lat=pr_d["sigma_lat"],
            sigma0=pr_d["sigma0"], tau1=pr_d["tau1"], tau2=pr_d["tau2"], tau3=pr_d["tau3"], tau4=pr_d["tau4"],
        )
        arr = np.load(arr_p)
        th_map = OrdinalParams(
            a=jnp.asarray(arr["map_a"], dtype=jnp.float64),
            b=jnp.asarray(arr["map_b"], dtype=jnp.float64),
            U=jnp.asarray(arr["map_U"], dtype=jnp.float64),
            V=jnp.asarray(arr["map_V"], dtype=jnp.float64),
        )
        d_blend = BipartiteOmega(
            a=jnp.asarray(arr["da"], dtype=jnp.float64),
            b=jnp.asarray(arr["db"], dtype=jnp.float64),
            u=jnp.asarray(arr["du"], dtype=jnp.float64),
            v=jnp.asarray(arr["dv"], dtype=jnp.float64),
        )
        bref = build_bias_reference(th_map, d_blend, prior, lam_over_n=lam_frac, s_mult=2.0, s_min=0.20, s_max=1.0)
        return prior, th_map, d_blend, bref, meta

    t0 = time.perf_counter()
    I, J, D = ds.I, ds.J, LOCKED_RANK
    # Step 1: Calibrate empirical ordinal rating scale (tau1, tau4) unconstrained strictly on training split!
    p0_scale = fit_phase0_map_and_link(
        ds, rank=D, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        likelihood="ordinal", calibrate_link=True, seed=seed,
    )
    t1_fit = float(p0_scale["prior"].tau1)
    t4_fit = float(p0_scale["prior"].tau4)
    sig_flex = float(p0_scale["prior"].sigma0)

    # Step 2: Freeze calibrated ordinal scale (tau1, 2.5, 3.5, tau4) with intrinsic human repeat-rating noise sigma0 = 0.60!
    prior = PriorSpec(
        rank=D, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        sigma0=LOCKED_SIGMA0, tau1=t1_fit, tau4=t4_fit,
    )
    tr, _, _ = build_edges_for_prior(ds, prior)
    o1, o2, o3, o4 = I, I + J, I + J + I * D, I + J + (I + J) * D
    inv_n = 1.0 / float(tr.n)

    from pro_efp.movielens.model import ordinal_logp_and_dlogp_dm, sparse_backprop_from_edge_weights

    @jax.jit
    def obj_and_grad(v: jnp.ndarray):
        th = OrdinalParams(a=v[:o1], b=v[o1:o2], U=v[o2:o3].reshape(I, D), V=v[o3:o4].reshape(J, D))
        m = latent_scores(th, tr)
        lp, dlp = ordinal_logp_and_dlogp_dm(m, tr, sigma0=prior.sigma0)
        lpost = jnp.sum(lp) + log_prior(th, prior)
        g = sparse_backprop_from_edge_weights(dlp, th, tr, prior)
        gv = jnp.concatenate([g.a, g.b, g.U.ravel(), g.V.ravel()])
        return -lpost * inv_n, -gv * inv_n

    th0 = p0_scale["theta_map"]
    x0 = np.concatenate([
        np.asarray(th0.a), np.asarray(th0.b), np.asarray(th0.U).ravel(), np.asarray(th0.V).ravel(),
    ])

    def fg(x: np.ndarray):
        v, g = obj_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(fg, x0, method="L-BFGS-B", jac=True, options={"maxiter": 300, "ftol": 1e-11})
    th_map = OrdinalParams(
        a=jnp.asarray(res.x[:o1], dtype=jnp.float64),
        b=jnp.asarray(res.x[o1:o2], dtype=jnp.float64),
        U=jnp.asarray(res.x[o2:o3].reshape(I, D), dtype=jnp.float64),
        V=jnp.asarray(res.x[o3:o4].reshape(J, D), dtype=jnp.float64),
    )
    d_blend = build_movielens_blended_precond(th_map, tr, prior, likelihood="ordinal", n_prior_mc=32, seed=seed)
    bref = build_bias_reference(th_map, d_blend, prior, lam_over_n=lam_frac, s_mult=2.0, s_min=0.20, s_max=1.0)
    wall = time.perf_counter() - t0

    meta = {
        "seed": int(seed),
        "p_theta": (D + 1) * (I + J),
        "n_train": int(ds.n_train),
        "lam_over_n": lam_frac,
        "lam_abs": lam_frac * float(ds.n_train),
        "sigma0_flex_ref": sig_flex,
        "prior": {
            "rank": D, "sigma_b": prior.sigma_b, "sigma_lat": prior.sigma_lat,
            "gamma": prior.gamma, "sigma0": prior.sigma0,
            "tau1": prior.tau1, "tau2": prior.tau2, "tau3": prior.tau3, "tau4": prior.tau4,
        },
        "map_nit": int(res.nit),
        "map_success": bool(res.success),
        "wall_seconds": float(wall),
    }
    meta_p.write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        arr_p,
        map_a=np.asarray(th_map.a), map_b=np.asarray(th_map.b),
        map_U=np.asarray(th_map.U), map_V=np.asarray(th_map.V),
        da=np.asarray(d_blend.a), db=np.asarray(d_blend.b),
        du=np.asarray(d_blend.u), dv=np.asarray(d_blend.v),
        bref_mu_a=np.asarray(bref.mu_a), bref_s_a=np.asarray(bref.s_a),
        bref_mu_b=np.asarray(bref.mu_b), bref_s_b=np.asarray(bref.s_b),
    )
    print(
        f"[Phase-0 seed={seed}] tau1={t1_fit:.4f} tau4={t4_fit:.4f} sigma0={LOCKED_SIGMA0:.2f} | "
        f"lam={meta['lam_abs']:,.0f} ({lam_frac:.5f}*n) | wall={wall:.1f}s",
        flush=True,
    )
    return prior, th_map, d_blend, bref, meta


def stage_probe(seed: int = 0) -> None:
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    tr, _, _ = build_edges_for_prior(ds, prior)

    print("\n=== Step 3A: Cached-phi GPU Speed Benchmark (R=96, L_lad=1, D=2 Ordinal, Bias-Ref) ===", flush=True)
    R_bm = 96
    taus_bm = jnp.asarray(np.linspace(0.0, 1.0, R_bm) ** 2.5, dtype=jnp.float64)
    om_bm = omega_from_d_blend(d_blend, taus_bm, lam_frac, bias_ref=bref)
    eu_bm = jnp.full((R_bm, ds.I), 0.70, dtype=jnp.float64)
    ev_bm = jnp.full((R_bm, ds.J), 0.70, dtype=jnp.float64)
    z0_bm = sample_reference_params(jr.key(42), ds.I, ds.J, prior.rank, bias_ref=bref, prefix=(1, R_bm))
    inv_z_bm = jnp.ones((tr.n,), dtype=jnp.float64) * 3.0

    speed_rows = []
    for cache_phi in (False, True):
        mover = _make_batched_ladder_mover(
            tr, prior, 1, R_bm, n_inner=1, l_lf=3, step_jitter=0.15,
            likelihood="ordinal", fast_f32_grad=True, use_barrier=False,
            rung_block=8, bias_ref=bref, cache_phi=cache_phi,
        )

        @jax.jit
        def run_10(z_in, key):
            phi0 = _compute_phi_lr(z_in, tr, prior, "ordinal") if cache_phi else jnp.zeros((1,), dtype=jnp.float64)

            def body(carry, i):
                zc, phic = carry
                if cache_phi:
                    zn, veff, _, _, phin = mover(zc, inv_z_bm, taus_bm, om_bm, eu_bm, ev_bm, jnp.bool_(False), jr.fold_in(key, i), phi_lr=phic)
                else:
                    zn, veff, _, _ = mover(zc, inv_z_bm, taus_bm, om_bm, eu_bm, ev_bm, jnp.bool_(False), jr.fold_in(key, i))
                    phin = phic
                return (zn, phin), jnp.mean(veff)

            (zf, _), vs = jax.lax.scan(body, (z_in, phi0), jnp.arange(10, dtype=jnp.int32))
            return zf, vs[-1]

        _, v0 = run_10(z0_bm, jr.key(1))
        jax.block_until_ready(v0)
        t0 = time.perf_counter()
        _, v1 = run_10(z0_bm, jr.key(2))
        jax.block_until_ready(v1)
        ms_lad = 1000.0 * (time.perf_counter() - t0) / 10.0
        ms_rung = ms_lad / float(R_bm - 1)
        print(
            f"  cache_phi={str(cache_phi):5s} | {ms_lad:6.1f} ms/lad ({ms_rung:5.2f} ms/rung) | "
            f"T=20k R=96: {ms_rung*95*20000/60000:5.1f}m | T=20k R=128: {ms_rung*127*20000/60000:5.1f}m",
            flush=True,
        )
        speed_rows.append({"cache_phi": cache_phi, "ms_lad_R96": ms_lad, "ms_rung": ms_rung})

    # Quick warm EFP z_bar (N=8, T=4000) to get exact target z_bar for Bias-Reference NRPT probe
    warm_z_p = sdir / "probe_warm_z.npz"
    if warm_z_p.exists():
        z_probe_target = np.load(warm_z_p)["z_bar"]
    else:
        print("\n=== Step 3B: Warm N=8, T=4,000 EFP to Obtain Target z_bar for Bias-Ref Probe ===", flush=True)
        wcfg = MovieLensEFPGHMCConfig(
            n_particles=8, n_iters=4_000, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            lam_over_n=lam_frac, gain_c=0.50, gain_beta=0.75, gain_b=200.0,
            likelihood="ordinal", fast_f32_grad=True, particle_block=8,
            pred_stride=5, chunk_size=100, log_every=2_000, seed=seed,
        )
        wres = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, wcfg, label=f"warm_s{seed}")
        ev_w = clean_ord_eval(evaluate_predictions(wres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        print(f"  [Warm EFP] test_eval={ev_w}", flush=True)
        z_probe_target = wres["z_bar"]
        np.savez_compressed(warm_z_p, z_bar=z_probe_target)

    print("\n=== Step 3C: Bias-Reference NRPT Barrier Probes (R=96 and R=128, L_lad=2, tau_0=0.0) ===", flush=True)
    probes = {}
    for R_p in (96, 128):
        pr = probe_movielens_nrpt_barrier(
            ds, prior, d_blend, z_probe_target, lam_over_n=lam_frac, likelihood="ordinal",
            n_rungs=R_p, n_ladders=2, n_adapt_rounds=5, sweeps_per_round=50, n_eval_sweeps=100,
            n_inner=1, l_lf=3, step_jitter=0.15, z_floor=1e-4,
            fast_f32_grad=True, rung_block=8, bias_ref=bref, cache_phi=False,
            seed=seed, label=f"BiasRef-Probe-R{R_p}",
        )
        probes[f"R{R_p}"] = pr

    out = {"speed": speed_rows, "probes": probes, "phase0": meta}
    (sdir / "stage3_biasref_probe.json").write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {sdir / 'stage3_biasref_probe.json'}", flush=True)


def stage_baselines(seed: int = 0, wall_budget_ps: float = 1200.0) -> None:
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    summary: Dict[str, Any] = {}

    # 1. Exact Gibbs Bayes-D2 (exact same model: D=2, sigma0=0.60, calibrated tau1/tau4!)
    b_same_p = sdir / "baseline_bayes_D2_same.json"
    if not b_same_p.exists():
        print(f"\n=== [Seed {seed}] Exact Gibbs Bayes-D2 (Same Model: sigma0=0.60) ===", flush=True)
        bres = run_exact_gibbs_baseline(
            ds, prior, likelihood="ordinal", n_chains=4, n_burnin=800, n_sweeps=1_600, thin=4,
            save_n_draws=32, seed=seed, label=f"Bayes-D2-s{seed}",
        )
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / "baseline_bayes_D2_same_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"])
        draws = bres["saved_draws"]
        np.savez_compressed(
            sdir / "baseline_bayes_D2_same_draws.npz",
            a=np.stack([d[0] for d in draws]), b=np.stack([d[1] for d in draws]),
            U=np.stack([d[2] for d in draws]), V=np.stack([d[3] for d in draws]),
        )
        rec = {"method": "Bayes-D2 (same model)", "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": bres["wall_seconds"]}
        b_same_p.write_text(json.dumps(rec, indent=2))
        print(f"  [Bayes-D2] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    summary["bayes_D2_same"] = json.loads(b_same_p.read_text())

    # 2. Exact Gibbs Bayes-D2-Flex (sigma0 + tau1/tau4 calibrated on train!)
    b_flex_p = sdir / "baseline_bayes_D2_flex.json"
    if not b_flex_p.exists():
        print(f"\n=== [Seed {seed}] Exact Gibbs Bayes-D2-Flex (sigma0 & cutpoints calibrated) ===", flush=True)
        p0_f = fit_phase0_map_and_link(ds, rank=2, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT, likelihood="ordinal", calibrate_link=True, seed=seed)
        pr_f = p0_f["prior"]
        bres = run_exact_gibbs_baseline(
            ds, pr_f, likelihood="ordinal", n_chains=4, n_burnin=800, n_sweeps=1_600, thin=4,
            save_n_draws=16, seed=seed, label=f"Bayes-D2-Flex-s{seed}",
        )
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / "baseline_bayes_D2_flex_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"])
        rec = {
            "method": "Bayes-D2-Flex", "sigma0_fit": pr_f.sigma0, "tau1_fit": pr_f.tau1, "tau4_fit": pr_f.tau4,
            "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": bres["wall_seconds"],
        }
        b_flex_p.write_text(json.dumps(rec, indent=2))
        print(f"  [Bayes-D2-Flex] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    summary["bayes_D2_flex"] = json.loads(b_flex_p.read_text())

    # 3. Exact Gibbs Bayes-D10-Flex (rank 10, 102k params reference!)
    b_d10_p = sdir / "baseline_bayes_D10_flex.json"
    if not b_d10_p.exists():
        print(f"\n=== [Seed {seed}] Exact Gibbs Bayes-D10-Flex (p_theta=102,234 reference) ===", flush=True)
        p0_10 = fit_phase0_map_and_link(ds, rank=10, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT, likelihood="ordinal", calibrate_link=True, seed=seed)
        pr_10 = p0_10["prior"]
        bres = run_exact_gibbs_baseline(
            ds, pr_10, likelihood="ordinal", n_chains=4, n_burnin=1_000, n_sweeps=2_000, thin=4,
            save_n_draws=4, seed=seed, label=f"Bayes-D10-Flex-s{seed}",
        )
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / "baseline_bayes_D10_flex_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"])
        rec = {
            "method": "Bayes-D10-Flex", "sigma0_fit": pr_10.sigma0, "tau1_fit": pr_10.tau1, "tau4_fit": pr_10.tau4,
            "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": bres["wall_seconds"],
        }
        b_d10_p.write_text(json.dumps(rec, indent=2))
        print(f"  [Bayes-D10-Flex] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    summary["bayes_D10_flex"] = json.loads(b_d10_p.read_text())

    # 4. Exact Tempered-Bayes-D2 (power posterior, eta selected strictly on val!)
    tb_p = sdir / "baseline_tempered_bayes_D2.json"
    if not tb_p.exists():
        print(f"\n=== [Seed {seed}] Exact Tempered-Bayes-D2 (val-selected eta) ===", flush=True)
        tbres = run_tempered_bayes_ordinal(
            ds, prior, d_blend, eta_grid=(0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 1.0),
            n_chains=4, n_burnin=400, n_keep=500, thin=2, seed=seed, label=f"Tempered-Bayes-D2-s{seed}",
        )
        ev_v = clean_ord_eval(evaluate_predictions(tbres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(tbres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / "baseline_tempered_bayes_D2_probs.npz", P_val=tbres["P_val"], P_test=tbres["P_test"])
        rec = {
            "method": "Tempered-Bayes-D2", "best_eta": tbres["best_eta"], "grid": tbres["grid"],
            "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": tbres["wall_seconds"],
        }
        tb_p.write_text(json.dumps(rec, indent=2))
        print(f"  [Tempered-Bayes] eta={tbres['best_eta']:.2f} NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    summary["tempered_bayes_D2"] = json.loads(tb_p.read_text())

    # 5. PS-MCMC-Joint (standard global HMC kernel, N=8 and N=16 on seed 0, equal wall-clock budget)
    joint_ns = (8, 16) if seed == 0 else (8,)
    for n_j in joint_ns:
        ps_j_p = sdir / f"baseline_ps_mcmc_joint_N{n_j}.json"
        if not ps_j_p.exists():
            print(f"\n=== [Seed {seed}] PS-MCMC-Joint (N={n_j}, budget={wall_budget_ps:.0f}s) ===", flush=True)
            jcfg = PSMCMCJointConfig(
                n_particles=n_j, lam_over_n=lam_frac, wall_budget_seconds=wall_budget_ps,
                l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.05,
                adapt_frac=0.40, likelihood="ordinal", fast_f32_grad=True,
                chunk_size=50, log_every=500, seed=seed,
            )
            jres = run_ps_mcmc_joint(ds, prior, d_blend, jcfg, label=f"PS-MCMC-Joint-N{n_j}-s{seed}")
            ev_v = clean_ord_eval(evaluate_predictions(jres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_t = clean_ord_eval(evaluate_predictions(jres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            np.savez_compressed(sdir / f"baseline_ps_mcmc_joint_N{n_j}_probs.npz", P_val=jres["P_val"], P_test=jres["P_test"], z_bar=jres["z_bar"])
            rec = {
                "method": f"PS-MCMC-Joint (N={n_j})", "N": n_j, "sweeps": jres["sweeps"],
                "acc_tail": jres["acc_tail"], "eps_final": jres["eps_final"],
                "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": jres["wall_seconds"],
            }
            ps_j_p.write_text(json.dumps(rec, indent=2))
            print(f"  [PS-MCMC-Joint N={n_j}] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
        summary[f"ps_mcmc_joint_N{n_j}"] = json.loads(ps_j_p.read_text())

    # 6. PS-MCMC-Bipartite-PiG (exact matched kernel, N=8 and N=16 on seed 0; N=8 on seeds 1,2)
    pig_ns = (8, 16) if seed == 0 else (8,)
    for n_p in pig_ns:
        ps_b_p = sdir / f"baseline_ps_mcmc_bipartite_N{n_p}.json"
        if not ps_b_p.exists():
            print(f"\n=== [Seed {seed}] PS-MCMC-Bipartite-PiG (N={n_p}, budget={wall_budget_ps:.0f}s) ===", flush=True)
            bcfg = PSMCMCBipartiteConfig(
                n_particles=n_p, lam_over_n=lam_frac, wall_budget_seconds=wall_budget_ps,
                l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
                adapt_frac=0.40, adapt_sigma=True, likelihood="ordinal", fast_f32_grad=True,
                chunk_size=50, log_every=500, seed=seed,
            )
            bres = run_ps_mcmc_bipartite_pig(ds, prior, d_blend, bcfg, label=f"PS-MCMC-Bipartite-N{n_p}-s{seed}")
            ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            np.savez_compressed(sdir / f"baseline_ps_mcmc_bipartite_N{n_p}_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"], z_bar=bres["z_bar"])
            rec = {
                "method": f"PS-MCMC-Bipartite-PiG (N={n_p})", "N": n_p, "sweeps": bres["sweeps"],
                "acc_u_tail": bres["acc_u_tail"], "acc_v_tail": bres["acc_v_tail"],
                "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": bres["wall_seconds"],
            }
            ps_b_p.write_text(json.dumps(rec, indent=2))
            print(f"  [PS-MCMC-Bipartite N={n_p}] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
        summary[f"ps_mcmc_bipartite_N{n_p}"] = json.loads(ps_b_p.read_text())

    (sdir / "baselines_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {sdir / 'baselines_summary.json'}", flush=True)


def stage_efp_suite(
    seed: int = 0,
    r_rungs: int = 128,
    t_pt_n1: int = 20_000,
    t_pt_n4: int = 6_000,
    slugs: List[str] | None = None,
) -> None:
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    sum_p = sdir / "efp_suite_summary.json"
    summary: Dict[str, Any] = json.loads(sum_p.read_text()) if sum_p.exists() else {}
    want = set(slugs) if slugs else None

    # Helper to save an EFP / PT-EFP run cleanly
    def _save_efp(slug: str, res: Dict[str, Any]) -> Dict[str, Any]:
        ev_v = clean_ord_eval(evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(
            sdir / f"{slug}_outputs.npz",
            z_bar=res["z_bar"], z_final=res["z_final"], P_val=res["P_val"], P_test=res["P_test"],
        )
        rec = {k: v for k, v in res.items() if k not in ("z_bar", "z_final", "P_val", "P_test", "final_bank", "final_cold_bank")}
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        (sdir / f"{slug}.json").write_text(json.dumps(rec, indent=2))
        print(
            f"  [SAVED {slug}] test NLL={ev_t['nll']:.5f} RPS={ev_t['rps']:.4f} ECE={ev_t['ece_rpit']:.4f} "
            f"Cov80={ev_t['cov80_all']:.3f}(p={ev_t['cov80_pol']:.3f}/c={ev_t['cov80_con']:.3f}) "
            f">5={ev_t['n_gt_5_nats']} >8={ev_t['n_gt_8_nats']} drift_DL={res['drift_dl']:.2e}",
            flush=True,
        )
        return rec

    # A. Untempered Bipartite-EFP (R=1) particle-count scaling: N in {1, 4, 8, 16} (all Two-Invariant beta=1.0, T=20,000!)
    untemp_specs = [
        ("efp_untemp_N1", 1, 20_000, 1.8, 1.0, 500.0, "prior"),
        ("efp_untemp_N4", 4, 20_000, 1.5, 1.0, 500.0, "prior"),
        ("efp_untemp_N8", 8, 20_000, 1.5, 1.0, 500.0, "prior"),
        ("efp_untemp_N16", 16, 20_000, 1.5, 1.0, 500.0, "prior"),
        ("efp_untemp_N16_bayes", 16, 20_000, 1.5, 1.0, 500.0, "bayes"),
    ] if seed == 0 else [
        ("efp_untemp_N1", 1, 20_000, 1.8, 1.0, 500.0, "prior"),
        ("efp_untemp_N16", 16, 20_000, 1.5, 1.0, 500.0, "prior"),
    ]
    for slug, n_p, n_it, gc, gb, gshift, init_m in untemp_specs:
        if want is not None and slug not in want:
            continue
        jp = sdir / f"{slug}.json"
        if jp.exists():
            summary[slug] = json.loads(jp.read_text())
            continue
        b_draws = None
        if init_m == "bayes":
            b_draws_p = sdir / "baseline_bayes_D2_same_draws.npz"
            if not b_draws_p.exists():
                raise FileNotFoundError(f"Run --stage baselines first to generate {b_draws_p} for Bayes-start!")
            bd = np.load(b_draws_p)
            b_draws = [(bd["a"][i], bd["b"][i], bd["U"][i], bd["V"][i]) for i in range(bd["a"].shape[0])]
        print(f"\n=== [Seed {seed}] Untempered Bipartite-EFP ({slug}: N={n_p}, T={n_it}, init={init_m}, beta={gb}) ===", flush=True)
        cfg = MovieLensEFPGHMCConfig(
            n_particles=n_p, n_iters=n_it, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            lam_over_n=lam_frac, gain_c=gc, gain_beta=gb, gain_b=gshift,
            likelihood="ordinal", fast_f32_grad=True, particle_block=min(n_p, 8),
            pred_stride=5, chunk_size=100, log_every=2_000, init_mode=init_m,
            seed=(100 + seed if init_m == "bayes" else seed),
        )
        res = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg, bayes_init_draws=b_draws, label=f"{slug}-s{seed}")
        summary[slug] = _save_efp(slug, res)

    # B. Primary Champion: Bipartite-PT-EFP (N_cold=1, Prior-start, High-T, Bias-Reference DEO-NRPT)
    slug_pt1 = "pt_efp_N1_prior"
    if (want is None or slug_pt1 in want):
        if not (sdir / f"{slug_pt1}.json").exists():
            print(f"\n=== [Seed {seed}] Bipartite-PT-EFP (N_cold=1, Prior-start, R={r_rungs}, T={t_pt_n1}) ===", flush=True)
            pt_cfg = MovieLensPTEFPConfig(
                n_cold=1, n_rungs=r_rungs, n_iters=t_pt_n1, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
                target_accept=0.65, eps_init=0.70, adapt_ladder=True, n_ladder_rounds=5, adapt_sigma=True,
                lam_over_n=lam_frac, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                gain_c=1.8, gain_beta=1.0, gain_b=500.0,
                likelihood="ordinal", fast_f32_grad=True, rung_block=8,
                pred_stride=5, chunk_size=50, log_every=2_000, init_mode="prior", seed=seed,
            )
            res = run_movielens_pt_efp(ds, prior, d_blend, pt_cfg, bias_ref=bref, cache_phi=False, label=f"{slug_pt1}-s{seed}")
            summary[slug_pt1] = _save_efp(slug_pt1, res)
        else:
            summary[slug_pt1] = json.loads((sdir / f"{slug_pt1}.json").read_text())

    # C. Seed 0 extras: Two-Start (Bayes-start) check AND Higher-N PT-EFP (N_cold=4)
    if seed == 0:
        slug_pt1b = "pt_efp_N1_bayes"
        if (want is None or slug_pt1b in want):
            if not (sdir / f"{slug_pt1b}.json").exists():
                b_draws_p = sdir / "baseline_bayes_D2_same_draws.npz"
                if not b_draws_p.exists():
                    raise FileNotFoundError(f"Run --stage baselines first to generate {b_draws_p} for Bayes-start!")
                bd = np.load(b_draws_p)
                b_draws = [(bd["a"][i], bd["b"][i], bd["U"][i], bd["V"][i]) for i in range(bd["a"].shape[0])]
                print(f"\n=== [Seed 0] Two-Start Check: Bipartite-PT-EFP (N_cold=1, Bayes-start, R={r_rungs}, T={t_pt_n1}) ===", flush=True)
                pt_cfg_b = MovieLensPTEFPConfig(
                    n_cold=1, n_rungs=r_rungs, n_iters=t_pt_n1, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
                    target_accept=0.65, eps_init=0.70, adapt_ladder=True, n_ladder_rounds=5, adapt_sigma=True,
                    lam_over_n=lam_frac, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                    gain_c=1.8, gain_beta=1.0, gain_b=500.0,
                    likelihood="ordinal", fast_f32_grad=True, rung_block=8,
                    pred_stride=5, chunk_size=50, log_every=2_000, init_mode="bayes", seed=100 + seed,
                )
                res = run_movielens_pt_efp(
                    ds, prior, d_blend, pt_cfg_b, bayes_init_draws=b_draws, bias_ref=bref, cache_phi=False, label=f"{slug_pt1b}-s{seed}"
                )
                summary[slug_pt1b] = _save_efp(slug_pt1b, res)
            else:
                summary[slug_pt1b] = json.loads((sdir / f"{slug_pt1b}.json").read_text())

        slug_pt4 = "pt_efp_N4_prior"
        if (want is None or slug_pt4 in want):
            if not (sdir / f"{slug_pt4}.json").exists():
                print(f"\n=== [Seed 0] Higher-N PT-EFP: Bipartite-PT-EFP (N_cold=4, R={r_rungs}, T={t_pt_n4}) ===", flush=True)
                pt_cfg4 = MovieLensPTEFPConfig(
                    n_cold=4, n_rungs=r_rungs, n_iters=t_pt_n4, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
                    target_accept=0.65, eps_init=0.70, adapt_ladder=True, n_ladder_rounds=5, adapt_sigma=True,
                    lam_over_n=lam_frac, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                    gain_c=2.4, gain_beta=0.90, gain_b=300.0,
                    likelihood="ordinal", fast_f32_grad=True, rung_block=8,
                    pred_stride=5, chunk_size=50, log_every=1_000, init_mode="prior", seed=seed,
                )
                res = run_movielens_pt_efp(ds, prior, d_blend, pt_cfg4, bias_ref=bref, cache_phi=False, label=f"{slug_pt4}-s{seed}")
                summary[slug_pt4] = _save_efp(slug_pt4, res)
            else:
                summary[slug_pt4] = json.loads((sdir / f"{slug_pt4}.json").read_text())

    (sdir / "efp_suite_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {sdir / 'efp_suite_summary.json'}", flush=True)


def stage_certify(
    seed: int = 0,
    r_rungs: int = 128,
    n_keep: int = 1_800,
    n_equil: int = 600,
    n_inner: int = 1,
    adapt_sweeps: int = 80,
    slugs: List[str] | None = None,
) -> None:
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]

    if slugs is None:
        slugs = (
            ["efp_untemp_N16", "pt_efp_N1_prior", "baseline_ps_mcmc_bipartite_N16"]
            if seed == 0
            else ["pt_efp_N1_prior", "efp_untemp_N16"]
        )

    cert_sum_p = sdir / "cert_summary.json"
    certs: Dict[str, Any] = json.loads(cert_sum_p.read_text()) if cert_sum_p.exists() else {}
    for slug in slugs:
        out_npz = sdir / f"{slug}_outputs.npz"
        if not out_npz.exists():
            out_npz = sdir / f"{slug}_probs.npz"
        if not out_npz.exists():
            print(f"  [SKIP] {slug} npz not found.", flush=True)
            continue
        cert_json = sdir / f"cert_{slug}.json"
        if cert_json.exists():
            certs[slug] = json.loads(cert_json.read_text())
            continue

        z_bar = np.load(out_npz)["z_bar"]
        print(f"\n=== [Seed {seed}] Fitting Training-Only Cold Bias Reference for {slug} (blind (U,V)~N(0,I)) ===", flush=True)
        bref_cert = fit_cold_bias_reference(
            ds, prior, d_blend, z_bar, lam_over_n=lam_frac, likelihood="ordinal",
            n_chains=4, n_burnin=150, n_keep=150, s_mult=1.20, s_min=0.12, s_max=1.0,
            z_floor=1e-4, fast_f32_grad=True, seed=seed,
        )
        print(
            f"=== [Seed {seed}] 4-Ladder Bias-Ref Bipartite-NRPT Certification: {slug} "
            f"(R={r_rungs}, ni={n_inner}, K=4, eq={n_equil}, keep={n_keep}) ===",
            flush=True,
        )
        ccfg = BipartiteNRPTCertConfig(
            n_ladders=4, n_rungs=r_rungs, n_adapt_rounds=4, sweeps_per_adapt_round=adapt_sweeps,
            n_equil_sweeps=n_equil, n_keep=n_keep, n_inner=n_inner, l_lf=3, step_jitter=0.15, k_gauge=4,
            target_accept=0.65, eps_init=0.70, adapt_sigma=True, lam_over_n=lam_frac, z_floor=1e-4,
            likelihood="ordinal", fast_f32_grad=True, rung_block=8, chunk_size=50, seed=seed,
        )
        cres = certify_movielens_bipartite_nrpt(
            ds, prior, d_blend, z_bar, ccfg, bias_ref=bref_cert, cache_phi=False, label=f"Cert-{slug}-s{seed}"
        )
        ev_v = clean_ord_eval(evaluate_predictions(cres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(cres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / f"cert_{slug}_probs.npz", P_val=cres["P_val"], P_test=cres["P_test"])
        rec = {k: v for k, v in cres.items() if k not in ("P_val", "P_test")}
        rec["passed_strict"] = bool(
            (rec["rhat_logq"] < 1.03) and (rec["max_rhat_probe32"] < 1.10) and (rec["total_round_trips"] >= 10)
        )
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        cert_json.write_text(json.dumps(rec, indent=2))
        certs[slug] = rec
        print(
            f"  [CERT {slug}] Frozen NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f} | "
            f"G_plug={rec['gap_plug']:.2e} G_split={rec['gap_split']:.2e} (SE={rec['gap_jk_se']:.1e}) | "
            f"Rhat_lq={rec['rhat_logq']:.4f} maxR32={rec['max_rhat_probe32']:.4f} "
            f"RTs={rec['total_round_trips']} sw={rec['mean_swap_rate']:.3f} strict={rec['passed_strict']}",
            flush=True,
        )

    (sdir / "cert_summary.json").write_text(json.dumps(certs, indent=2))
    print(f"[SAVED] {sdir / 'cert_summary.json'}", flush=True)


def stage_mfld(seed: int = 0, wall_budget: float = 600.0, slugs: List[str] | None = None) -> None:
    """Run whitened blended-Fisher Preconditioned MFLD across N in {1, 8, 16, 32, 64} (plus h=0.05 at N=64)."""
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    want = set(slugs) if slugs else None
    sum_p = sdir / "mfld_summary.json"
    summary: Dict[str, Any] = json.loads(sum_p.read_text()) if sum_p.exists() else {}

    # Val-optimal h* = 0.10 from 5k-step validation sweep, plus h = 0.05 ablation at N = 64!
    specs = [
        ("baseline_mfld_N1", 1, 0.10, 60.0),
        ("baseline_mfld_N8", 8, 0.10, wall_budget),
        ("baseline_mfld_N16", 16, 0.10, wall_budget),
        ("baseline_mfld_N32", 32, 0.10, wall_budget),
        ("baseline_mfld_N64", 64, 0.10, wall_budget),
        ("baseline_mfld_N64_h005", 64, 0.05, wall_budget),
    ]
    z_ref_p = sdir / "efp_untemp_N16_outputs.npz"
    z_ref = np.load(z_ref_p)["z_bar"] if z_ref_p.exists() else None

    for slug, n_p, h_val, bud in specs:
        if want is not None and slug not in want:
            continue
        jp = sdir / f"{slug}.json"
        if jp.exists():
            summary[slug] = json.loads(jp.read_text())
            continue
        print(f"\n=== [Seed {seed}] Whitened Blended-Fisher MFLD ({slug}: N={n_p}, h={h_val:.3f}, budget={bud:.0f}s) ===", flush=True)
        mcfg = MFLDV2Config(
            n_particles=n_p, lam_over_n=lam_frac, h_step=h_val, wall_budget_seconds=bud,
            k_gauge=4, z_floor=1e-4, likelihood="ordinal", fast_f32_grad=True,
            particle_block=min(n_p, 8), chunk_size=100, log_every=2_000, seed=seed,
        )
        mres = run_mfld_v2(ds, prior, d_blend, mcfg, label=f"{slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(mres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(mres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / f"{slug}_probs.npz", P_val=mres["P_val"], P_test=mres["P_test"], z_bar=mres["z_bar"])
        dl_ref = bregman_d_l(mres["z_bar"], z_ref, 1e-4) if z_ref is not None else float("nan")
        rec = {
            "method": f"MFLD (N={n_p}, h={h_val:.2f})", "N": n_p, "h_step": mres["h_step"],
            "sweeps": mres["sweeps"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": mres["wall_seconds"],
        }
        jp.write_text(json.dumps(rec, indent=2))
        summary[slug] = rec
        print(
            f"  [SAVED {slug}] NLL={ev_t['nll']:.5f} RPS={ev_t['rps']:.4f} ECE={ev_t['ece_rpit']:.4f} "
            f"Cov80={ev_t['cov80_all']:.3f} >5={ev_t['n_gt_5_nats']} D_L={dl_ref:.3e}",
            flush=True,
        )

    sum_p.write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {sum_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("probe", "baselines", "efp_suite", "certify", "mfld"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--r-rungs", type=int, default=128)
    ap.add_argument("--t-pt-n1", type=int, default=20_000)
    ap.add_argument("--t-pt-n4", type=int, default=10_000)
    ap.add_argument("--n-keep", type=int, default=1_800)
    ap.add_argument("--n-equil", type=int, default=600)
    ap.add_argument("--n-inner", type=int, default=1)
    ap.add_argument("--adapt-sweeps", type=int, default=80)
    ap.add_argument("--wall-budget-ps", type=float, default=600.0)
    ap.add_argument("--slugs", nargs="*", default=None)
    args = ap.parse_args()

    if args.stage == "probe":
        stage_probe(seed=args.seed)
    elif args.stage == "baselines":
        stage_baselines(seed=args.seed, wall_budget_ps=args.wall_budget_ps)
    elif args.stage == "efp_suite":
        stage_efp_suite(
            seed=args.seed, r_rungs=args.r_rungs, t_pt_n1=args.t_pt_n1, t_pt_n4=args.t_pt_n4, slugs=args.slugs
        )
    elif args.stage == "certify":
        stage_certify(
            seed=args.seed, r_rungs=args.r_rungs, n_keep=args.n_keep,
            n_equil=args.n_equil, n_inner=args.n_inner, adapt_sweeps=args.adapt_sweeps, slugs=args.slugs,
        )
    elif args.stage == "mfld":
        stage_mfld(seed=args.seed, wall_budget=args.wall_budget_ps, slugs=args.slugs)


if __name__ == "__main__":
    main()
