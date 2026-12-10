"""Multi-Seed (5-Seed) Production Benchmark Runner for MovieLens-1M PrO-EFP v2.

Reuses locked seed=0 results and runs seeds 1, 2, 3, 4 for one representative per method
(plus both PS-MCMC kernels: global-HMC Joint and matched Bipartite-PiG), saving BOTH
tail-averaged clouds, exact last-iterate particle clouds (with `final_bank`), AND
independent 4-ladder Bipartite-NRPT certified frozen tilts Q_{z_bar}.

Usage:
  XLA_FLAGS="" python scripts/run_movielens_v2_multiseed.py --phase solvers --seeds 1 2 3 4
  XLA_FLAGS="" python scripts/run_movielens_v2_multiseed.py --phase certify --seeds 1 2 3 4
  XLA_FLAGS="" python scripts/run_movielens_v2_multiseed.py --phase all --seeds 1 2 3 4
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax.numpy as jnp
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams
from pro_efp.movielens.ps_baselines_v2 import (
    MFLDV2Config,
    PSMCMCBipartiteConfig,
    PSMCMCJointConfig,
    run_mfld_v2,
    run_ps_mcmc_bipartite_pig,
    run_ps_mcmc_joint,
    run_tempered_bayes_ordinal,
)
from pro_efp.movielens.pt_efp import (
    BipartiteNRPTCertConfig,
    MovieLensEFPGHMCConfig,
    _eval_pred_batch,
    bregman_d_l,
    build_edges_for_prior,
    certify_movielens_bipartite_nrpt,
    fit_cold_bias_reference,
    fit_phase0_map_and_link,
    run_exact_gibbs_baseline,
    run_movielens_efp_bipartite_inf_ghmc,
    whiten,
)
from run_movielens_v2_benchmark import (
    LOCKED_SIGMA_B,
    LOCKED_SIGMA_LAT,
    clean_ord_eval,
    fit_or_load_phase0_locked,
    seed_dir,
)


def _eval_last_iterate(final_bank, ds, prior, va, te) -> Dict[str, Any]:
    """Evaluate exact single-snapshot last-iterate particle cloud."""
    fa, fb, fU, fV = final_bank
    bk_th = OrdinalParams(
        a=jnp.asarray(fa, dtype=jnp.float64),
        b=jnp.asarray(fb, dtype=jnp.float64),
        U=jnp.asarray(fU, dtype=jnp.float64),
        V=jnp.asarray(fV, dtype=jnp.float64),
    )
    bk_zeta = whiten(bk_th, prior)
    pv_last, _ = _eval_pred_batch(bk_zeta, va, prior, "ordinal")
    pt_last, _ = _eval_pred_batch(bk_zeta, te, prior, "ordinal")
    P_val_last = np.asarray(pv_last, dtype=jnp.float64)
    P_test_last = np.asarray(pt_last, dtype=jnp.float64)
    ev_v = clean_ord_eval(evaluate_predictions(P_val_last, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    ev_t = clean_ord_eval(evaluate_predictions(P_test_last, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    return {"P_val_last": P_val_last, "P_test_last": P_test_last, "val_eval": ev_v, "test_eval": ev_t}


def run_solvers_for_seed(seed: int, n_iters_matched: int = 20_000) -> None:
    t_seed = time.perf_counter()
    print(f"\n======================================================================", flush=True)
    print(f"=== [MULTI-SEED PHASE 1: MATCHED N=16, T={n_iters_matched} SOLVERS] SEED {seed} (XLA_FLAGS={os.environ.get('XLA_FLAGS')!r}) ===", flush=True)
    print(f"======================================================================", flush=True)

    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    mdir = sdir / "matched_N16"
    mdir.mkdir(parents=True, exist_ok=True)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    _, va, te = build_edges_for_prior(ds, prior)
    t_tag = f"T{n_iters_matched // 1000}k"

    base_sum_p = sdir / "baselines_summary.json"
    base_summary: Dict[str, Any] = json.loads(base_sum_p.read_text()) if base_sum_p.exists() else {}

    # 1. Exact Gibbs Bayes-D2 (same model: D=2, sigma0=0.60)
    b_same_p = sdir / "baseline_bayes_D2_same.json"
    if not b_same_p.exists():
        print(f"\n--- [Seed {seed}] 1/8: Bayes-D2 (exact Gibbs, sigma0=0.60) ---", flush=True)
        bres = run_exact_gibbs_baseline(
            ds, prior, likelihood="ordinal", n_chains=4, n_burnin=800, n_sweeps=1_600, thin=4,
            save_n_draws=32, seed=seed, label=f"Bayes-D2-s{seed}",
        )
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(sdir / "baseline_bayes_D2_same_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"])
        rec = {"method": "Bayes-D2 (same model)", "val_eval": ev_v, "test_eval": ev_t, "wall_seconds": bres["wall_seconds"]}
        b_same_p.write_text(json.dumps(rec, indent=2))
        print(f"  [Bayes-D2 s{seed}] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f} >5={ev_t['n_gt_5_nats']}", flush=True)
    base_summary["bayes_D2_same"] = json.loads(b_same_p.read_text())

    # 2. Exact Gibbs Bayes-D2-Flex (sigma0 & cutpoints calibrated on train)
    b_flex_p = sdir / "baseline_bayes_D2_flex.json"
    if not b_flex_p.exists():
        print(f"\n--- [Seed {seed}] 2/8: Bayes-D2-Flex (sigma0 calibrated) ---", flush=True)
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
        print(f"  [Bayes-D2-Flex s{seed}] sigma0={pr_f.sigma0:.4f} NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    base_summary["bayes_D2_flex"] = json.loads(b_flex_p.read_text())

    # 3. Exact Gibbs Bayes-D10-Flex (rank 10 reference)
    b_d10_p = sdir / "baseline_bayes_D10_flex.json"
    if not b_d10_p.exists():
        print(f"\n--- [Seed {seed}] 3/8: Bayes-D10-Flex (rank 10, 102k params) ---", flush=True)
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
        print(f"  [Bayes-D10-Flex s{seed}] NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    base_summary["bayes_D10_flex"] = json.loads(b_d10_p.read_text())

    # 4. Exact Tempered-Bayes-D2 (locked at seed-0 val-selected eta=0.25)
    tb_p = sdir / "baseline_tempered_bayes_D2.json"
    if not tb_p.exists():
        print(f"\n--- [Seed {seed}] 4/8: Tempered-Bayes-D2 (locked eta=0.25) ---", flush=True)
        tbres = run_tempered_bayes_ordinal(
            ds, prior, d_blend, eta_grid=(0.25,),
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
        print(f"  [Tempered-Bayes s{seed}] eta={tbres['best_eta']:.2f} NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f}", flush=True)
    base_summary["tempered_bayes_D2"] = json.loads(tb_p.read_text())

    # 5. PrO-EFP (N=16, Prior, T=20,000, beta=1.0) — run BEFORE baselines' D_L check so z_ref exists immediately!
    efp_p = sdir / "efp_untemp_N16.json"
    if not efp_p.exists():
        print(f"\n--- [Seed {seed}] 5/8: PrO-EFP (N=16, Prior, T=20,000, beta=1.0) ---", flush=True)
        cfg16 = MovieLensEFPGHMCConfig(
            n_particles=16, n_iters=20_000, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            lam_over_n=lam_frac, gain_c=1.5, gain_beta=1.0, gain_b=500.0,
            likelihood="ordinal", fast_f32_grad=True, particle_block=8,
            pred_stride=5, chunk_size=100, log_every=4_000, init_mode="prior", seed=seed,
        )
        res = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg16, label=f"efp_untemp_N16-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(res["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            sdir / "efp_untemp_N16_outputs.npz",
            z_bar=res["z_bar"], z_final=res["z_final"], P_val=res["P_val"], P_test=res["P_test"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = res["final_bank"]
        np.savez_compressed(sdir / "efp_untemp_N16_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        rec = {k: v for k, v in res.items() if k not in ("z_bar", "z_final", "P_val", "P_test", "final_bank", "final_cold_bank")}
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        rec["last_iter_val"] = last_ev["val_eval"]
        rec["last_iter_test"] = last_ev["test_eval"]
        efp_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PrO-EFP N=16 s{seed}] Tail NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f} >5={ev_t['n_gt_5_nats']} | "
            f"Last NLL={last_ev['test_eval']['nll']:.5f} | drift_DL={res['drift_dl']:.2e}",
            flush=True,
        )
    z_ref = np.load(sdir / "efp_untemp_N16_outputs.npz")["z_bar"]

    # 6. PS-MCMC-Joint (N=16, global HMC, matched T)
    ps_j_slug = f"ps_joint_N16_{t_tag}"
    ps_j_p = mdir / f"{ps_j_slug}.json"
    if not ps_j_p.exists():
        print(f"\n--- [Seed {seed}] 6/8: PS-MCMC-Joint (N=16, global HMC, T={n_iters_matched}) ---", flush=True)
        jcfg = PSMCMCJointConfig(
            n_particles=16, lam_over_n=lam_frac, wall_budget_seconds=None, n_iters=n_iters_matched,
            l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.05,
            adapt_frac=0.40, likelihood="ordinal", fast_f32_grad=True,
            chunk_size=50, log_every=4_000, seed=seed,
        )
        jres = run_ps_mcmc_joint(ds, prior, d_blend, jcfg, label=f"{ps_j_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(jres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(jres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(jres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{ps_j_slug}_probs.npz",
            P_val=jres["P_val"], P_test=jres["P_test"], z_bar=jres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = jres["final_bank"]
        np.savez_compressed(mdir / f"{ps_j_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(jres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"PS-MCMC-Joint (N=16, T={n_iters_matched})", "N": 16, "sweeps": jres["sweeps"],
            "acc_tail": jres["acc_tail"], "eps_final": jres["eps_final"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": jres["wall_seconds"],
        }
        ps_j_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PS-Joint N=16 {t_tag} s{seed}] Tail NLL={ev_t['nll']:.5f} | "
            f"Last NLL={last_ev['test_eval']['nll']:.5f} Cov80={last_ev['test_eval']['cov80_all']:.3f} >5={last_ev['test_eval']['n_gt_5_nats']} | "
            f"D_L={dl_ref:.3e} | wall={jres['wall_seconds']:.1f}s",
            flush=True,
        )
    base_summary[ps_j_slug] = json.loads(ps_j_p.read_text())

    # 7. PS-MCMC-Bipartite-PiG (N=16, matched kernel, matched T)
    ps_b_slug = f"ps_bip_N16_{t_tag}"
    ps_b_p = mdir / f"{ps_b_slug}.json"
    if not ps_b_p.exists():
        print(f"\n--- [Seed {seed}] 7/8: PS-MCMC-Bipartite-PiG (N=16, matched kernel, T={n_iters_matched}) ---", flush=True)
        bcfg = PSMCMCBipartiteConfig(
            n_particles=16, lam_over_n=lam_frac, wall_budget_seconds=None, n_iters=n_iters_matched,
            l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
            adapt_frac=0.40, adapt_sigma=True, likelihood="ordinal", fast_f32_grad=True,
            chunk_size=50, log_every=4_000, seed=seed,
        )
        bres = run_ps_mcmc_bipartite_pig(ds, prior, d_blend, bcfg, label=f"{ps_b_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(bres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{ps_b_slug}_probs.npz",
            P_val=bres["P_val"], P_test=bres["P_test"], z_bar=bres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = bres["final_bank"]
        np.savez_compressed(mdir / f"{ps_b_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(bres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"PS-MCMC-Bipartite-PiG (N=16, T={n_iters_matched})", "N": 16, "sweeps": bres["sweeps"],
            "acc_u_tail": bres["acc_u_tail"], "acc_v_tail": bres["acc_v_tail"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": bres["wall_seconds"],
        }
        ps_b_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PS-Bip N=16 {t_tag} s{seed}] Tail NLL={ev_t['nll']:.5f} | "
            f"Last NLL={last_ev['test_eval']['nll']:.5f} Cov80={last_ev['test_eval']['cov80_all']:.3f} >5={last_ev['test_eval']['n_gt_5_nats']} | "
            f"D_L={dl_ref:.3e} | wall={bres['wall_seconds']:.1f}s",
            flush=True,
        )
    base_summary[ps_b_slug] = json.loads(ps_b_p.read_text())

    # 8. Whitened Blended-Fisher MFLD (N=16, h=0.10, matched T)
    mf_slug = f"mfld_N16_{t_tag}"
    mf_p = mdir / f"{mf_slug}.json"
    if not mf_p.exists():
        print(f"\n--- [Seed {seed}] 8/8: MFLD (N=16, h=0.10, T={n_iters_matched}) ---", flush=True)
        mcfg = MFLDV2Config(
            n_particles=16, lam_over_n=lam_frac, h_step=0.10, wall_budget_seconds=None, n_iters=n_iters_matched,
            k_gauge=4, z_floor=1e-4, likelihood="ordinal", fast_f32_grad=True,
            particle_block=8, chunk_size=100, log_every=4_000, seed=seed,
        )
        mres = run_mfld_v2(ds, prior, d_blend, mcfg, label=f"{mf_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(mres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(mres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(mres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{mf_slug}_probs.npz",
            P_val=mres["P_val"], P_test=mres["P_test"], z_bar=mres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = mres["final_bank"]
        np.savez_compressed(mdir / f"{mf_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(mres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"MFLD (N=16, h=0.10, T={n_iters_matched})", "N": 16, "h_step": mres["h_step"],
            "sweeps": mres["sweeps"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": mres["wall_seconds"],
        }
        mf_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [MFLD N=16 {t_tag} s{seed}] Tail NLL={ev_t['nll']:.5f} | "
            f"Last NLL={last_ev['test_eval']['nll']:.5f} Cov80={last_ev['test_eval']['cov80_all']:.3f} >5={last_ev['test_eval']['n_gt_5_nats']} | "
            f"D_L={dl_ref:.3e} | wall={mres['wall_seconds']:.1f}s",
            flush=True,
        )
    base_summary[mf_slug] = json.loads(mf_p.read_text())
    base_sum_p.write_text(json.dumps(base_summary, indent=2))

    print(f"\n[SOLVERS SEED {seed} COMPLETE] wall={(time.perf_counter() - t_seed) / 60.0:.1f} min", flush=True)


def run_certs_for_seed(
    seed: int,
    slugs: List[str],
    r_rungs: int = 152,
    adapt_sweeps: int = 80,
    n_equil: int = 400,
    n_keep: int = 1_600,
) -> None:
    t_seed = time.perf_counter()
    print(f"\n======================================================================", flush=True)
    print(f"=== [MULTI-SEED PHASE 2: 4-LADDER NRPT CERTS] SEED {seed} ({slugs}) ===", flush=True)
    print(f"======================================================================", flush=True)

    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    mdir = sdir / "matched_N16"
    mdir.mkdir(parents=True, exist_ok=True)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]

    cert_sum_p = mdir / "cert_summary_matched_N16.json"
    certs: Dict[str, Any] = json.loads(cert_sum_p.read_text()) if cert_sum_p.exists() else {}

    for slug in slugs:
        if slug == "efp_untemp_N16":
            out_npz = sdir / f"{slug}_outputs.npz"
            cert_json = sdir / f"cert_{slug}.json"
            cert_probs_npz = sdir / f"cert_{slug}_probs.npz"
        else:
            out_npz = mdir / f"{slug}_probs.npz"
            if not out_npz.exists():
                out_npz = mdir / f"{slug}_outputs.npz"
            cert_json = mdir / f"cert_{slug}.json"
            cert_probs_npz = mdir / f"cert_{slug}_probs.npz"
        if not out_npz.exists():
            print(f"  [SKIP] {slug} npz not found for seed {seed} ({out_npz}).", flush=True)
            continue
        if cert_json.exists():
            certs[slug] = json.loads(cert_json.read_text())
            print(f"  [CACHED] {cert_json}", flush=True)
            continue

        z_bar = np.load(out_npz)["z_bar"]
        print(f"\n--- [Seed {seed}] Cold Bias Reference + 4-Ladder NRPT Cert: {slug} (R={r_rungs}, eq={n_equil}, keep={n_keep}) ---", flush=True)
        bref_cert = fit_cold_bias_reference(
            ds, prior, d_blend, z_bar, lam_over_n=lam_frac, likelihood="ordinal",
            n_chains=4, n_burnin=150, n_keep=150, s_mult=1.20, s_min=0.12, s_max=1.0,
            z_floor=1e-4, fast_f32_grad=True, seed=seed,
        )
        ccfg = BipartiteNRPTCertConfig(
            n_ladders=4, n_rungs=r_rungs, n_adapt_rounds=4, sweeps_per_adapt_round=adapt_sweeps,
            n_equil_sweeps=n_equil, n_keep=n_keep, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            target_accept=0.65, eps_init=0.70, adapt_sigma=True, lam_over_n=lam_frac, z_floor=1e-4,
            likelihood="ordinal", fast_f32_grad=True, rung_block=8, chunk_size=50, seed=seed,
        )
        cres = certify_movielens_bipartite_nrpt(
            ds, prior, d_blend, z_bar, ccfg, bias_ref=bref_cert, cache_phi=False, label=f"Cert-{slug}-s{seed}"
        )
        ev_v = clean_ord_eval(evaluate_predictions(cres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(cres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        np.savez_compressed(cert_probs_npz, P_val=cres["P_val"], P_test=cres["P_test"])
        rec = {k: v for k, v in cres.items() if k not in ("P_val", "P_test")}
        rec["passed_strict"] = bool(
            (rec["rhat_logq"] < 1.03) and (rec["max_rhat_probe32"] < 1.10) and (rec["total_round_trips"] >= 10)
        )
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        cert_json.write_text(json.dumps(rec, indent=2))
        certs[slug] = rec
        cert_sum_p.write_text(json.dumps(certs, indent=2))
        print(
            f"  [CERT {slug} s{seed}] Frozen NLL={ev_t['nll']:.5f} ECE={ev_t['ece_rpit']:.4f} "
            f"Cov80={ev_t['cov80_all']:.3f} ({ev_t['cov80_pol']:.3f}/{ev_t['cov80_con']:.3f}) >5={ev_t['n_gt_5_nats']} | "
            f"G_plug={rec['gap_plug']:.2e} G_split={rec['gap_split']:.2e} (SE={rec['gap_jk_se']:.1e}) | "
            f"Rhat_lq={rec['rhat_logq']:.4f} maxR32={rec['max_rhat_probe32']:.4f} sw={rec['mean_swap_rate']:.3f}",
            flush=True,
        )

    print(f"\n[CERTS SEED {seed} COMPLETE] wall={(time.perf_counter() - t_seed) / 60.0:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("solvers", "certify", "all"), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-iters", type=int, default=20_000)
    ap.add_argument("--cert-slugs", nargs="+", default=["efp_untemp_N16", "mfld_N16_T20k", "ps_bip_N16_T20k"])
    ap.add_argument("--r-rungs", type=int, default=152)
    ap.add_argument("--adapt-sweeps", type=int, default=80)
    ap.add_argument("--n-equil", type=int, default=400)
    ap.add_argument("--n-keep", type=int, default=1_600)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.phase in ("solvers", "all"):
        for s in args.seeds:
            run_solvers_for_seed(s, n_iters_matched=args.n_iters)
    if args.phase in ("certify", "all"):
        for s in args.seeds:
            run_certs_for_seed(
                s, slugs=args.cert_slugs, r_rungs=args.r_rungs,
                adapt_sweeps=args.adapt_sweeps, n_equil=args.n_equil, n_keep=args.n_keep,
            )
    print(f"\n[ALL REQUESTED PHASES DONE] total_wall={(time.perf_counter() - t0) / 3600.0:.2f} hr", flush=True)


if __name__ == "__main__":
    main()
