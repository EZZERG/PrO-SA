"""Stage 0 + Stage 1 Pilot for Elevated MovieLens-1M PrO-EFP (`Bipartite-PT-EFP` & `Bipartite-NRPT`).

Runs:
  --part speed        : Stage 0 GPU micro-benchmark (ms/rung-sweep across D, likelihood, f32_grad, rung_block)
  --part phase0       : Phase-0 link calibration (Calibrated Ordinal vs Gaussian, D in {2, 3, 10}) + exact Bayes-D Gibbs
  --part pilot_lambda : Multi-lambda pilot (starting with sqrt(n*p), 0.5n, n, plus sqrt(n) confirmation!) + 60s NRPT probes
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import PriorSpec
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    MovieLensEFPGHMCConfig,
    _make_batched_ladder_mover,
    build_edges_for_prior,
    build_movielens_blended_precond,
    evaluate_gaussian_predictions,
    fit_phase0_map_and_link,
    omega_from_d_blend,
    probe_movielens_nrpt_barrier,
    run_exact_gibbs_baseline,
    run_movielens_efp_bipartite_inf_ghmc,
    sample_std_normal_params,
)

OUT_DIR = Path("results/movielens_v2/pilot")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_ord_ev(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nll": ev["nll"],
        "nll_pol": ev["nll_polarizing"],
        "nll_con": ev["nll_consensus"],
        "rps": ev["rps"],
        "brier": ev["brier"],
        "rmse": ev["rmse"],
        "ece_rpit": ev["pit_all"]["ece_rpit"],
        "cov80_all": ev["pit_all"]["cov80"],
        "cov80_pol": ev["pit_polarizing"]["cov80"],
        "cov80_con": ev["pit_consensus"]["cov80"],
        "sr_pmax_top20": ev["tail_pmax"]["top20"]["surprise_ratio"],
        "sr_ge4_top20": ev["tail_ge4"]["top20"]["surprise_ratio"],
        "n_gt_5_nats": ev["n_gt_5_nats"],
        "n_gt_8_nats": ev["n_gt_8_nats"],
        "max_nll": ev["max_nll"],
    }


def _clean_gauss_ev(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nll": ev["nll"],
        "nll_pol": ev["nll_pol"],
        "nll_con": ev["nll_con"],
        "ece_pit": ev["pit_all"]["ece_pit"],
        "cov80_all": ev["pit_all"]["cov80"],
        "cov80_pol": ev["pit_polarizing"]["cov80"],
        "cov80_con": ev["pit_consensus"]["cov80"],
        "cov90_all": ev["pit_all"]["cov90"],
        "cov90_pol": ev["pit_polarizing"]["cov90"],
        "cov90_con": ev["pit_consensus"]["cov90"],
        "n_gt_5_nats": ev["n_gt_5_nats"],
        "n_gt_8_nats": ev["n_gt_8_nats"],
        "max_nll": ev["max_nll"],
    }


def run_speed_microbench() -> None:
    ds = load_movielens_1m(seed=0)
    print("\n=== Stage 0 GPU Micro-Benchmark (R=64 ladder, L_blk=3, full MovieLens-1M n=798,742) ===", flush=True)
    rows = []
    R = 64
    L_lad = 1
    n_sweeps = 12
    for D in (2, 3, 10):
        prior = PriorSpec(rank=D, sigma_b=0.5, sigma_lat=0.6, sigma0=0.83, tau1=1.73, tau4=4.62)
        tr, _, _ = build_edges_for_prior(ds, prior)
        inv_z = jnp.ones((tr.n,), dtype=jnp.float64) * 3.0
        taus = jnp.asarray(np.linspace(0.0, 1.0, R) ** 2.5, dtype=jnp.float64)
        om = BipartiteOmega(
            a=jnp.ones((R, ds.I), dtype=jnp.float64) * 0.5,
            b=jnp.ones((R, ds.J), dtype=jnp.float64) * 0.5,
            u=jnp.ones((R, ds.I), dtype=jnp.float64) * 0.5,
            v=jnp.ones((R, ds.J), dtype=jnp.float64) * 0.5,
        )
        eu = jnp.full((R, ds.I), 0.70, dtype=jnp.float64)
        ev = jnp.full((R, ds.J), 0.70, dtype=jnp.float64)
        z0 = sample_std_normal_params(jr.key(10 + D), ds.I, ds.J, D, prefix=(L_lad, R))

        for lik in ("ordinal", "gaussian"):
            if D == 3 and lik == "gaussian":
                continue
            for f32 in (False, True):
                for rblk in (1, 4, 8):
                    if D == 10 and rblk == 1 and not f32:
                        pass
                    elif D == 3 and rblk == 4:
                        continue
                    mover = _make_batched_ladder_mover(
                        tr, prior, L_lad, R, n_inner=1, l_lf=3, step_jitter=0.15,
                        likelihood=lik, fast_f32_grad=f32, use_barrier=False, rung_block=rblk,
                    )

                    @jax.jit
                    def run_n(z_in, key):
                        def body(zc, i):
                            zn, psi, _, _ = mover(zc, inv_z, taus, om, eu, ev, jnp.bool_(False), jr.fold_in(key, i))
                            return zn, jnp.mean(psi)

                        zf, ps = jax.lax.scan(body, z_in, jnp.arange(n_sweeps, dtype=jnp.int32))
                        return zf, ps[-1]

                    # Warmup compile
                    _, p0 = run_n(z0, jr.key(100))
                    jax.block_until_ready(p0)
                    t0 = time.perf_counter()
                    _, p1 = run_n(z0, jr.key(101))
                    jax.block_until_ready(p1)
                    dt = time.perf_counter() - t0
                    ms_ladder = 1000.0 * dt / n_sweeps
                    ms_rung = ms_ladder / float(R - 1)
                    min_R96_20k = (ms_rung * 95.0 * 20_000.0) / 60_000.0
                    min_R192_20k = (ms_rung * 191.0 * 20_000.0) / 60_000.0
                    print(
                        f"  D={D:2d} {lik:8s} f32={str(f32):5s} rblk={rblk:2d} | "
                        f"{ms_ladder:6.1f} ms/lad ({ms_rung:5.2f} ms/rung) | "
                        f"est T=20k: R96={min_R96_20k:5.1f}m, R192={min_R192_20k:5.1f}m",
                        flush=True,
                    )
                    rows.append({
                        "D": D, "likelihood": lik, "fast_f32_grad": f32, "rung_block": rblk,
                        "ms_per_ladder_R64": ms_ladder, "ms_per_active_rung": ms_rung,
                        "est_min_R96_T20k": min_R96_20k, "est_min_R192_T20k": min_R192_20k,
                    })

    (OUT_DIR / "stage0_speed_microbench.json").write_text(json.dumps(rows, indent=2))
    print(f"[SAVED] {OUT_DIR / 'stage0_speed_microbench.json'}", flush=True)


def run_phase0_models() -> None:
    ds = load_movielens_1m(seed=0)
    print("\n=== Stage 1A: Phase-0 Link Calibration & Exact Bayes-D Baselines (Seed 0) ===", flush=True)
    summary: Dict[str, Any] = {}

    specs = [
        ("ord_cal_D2", "ordinal", 2, True, 0.5, 0.6),
        ("ord_cal_D3", "ordinal", 3, True, 0.5, 0.6),
        ("ord_cal_D10", "ordinal", 10, True, 0.5, 0.6),
        ("gauss_cal_D2", "gaussian", 2, True, 0.5, 0.6),
        ("gauss_cal_D3", "gaussian", 3, True, 0.5, 0.6),
        ("gauss_cal_D10", "gaussian", 10, True, 0.5, 0.6),
    ]

    for tag, lik, D, cal, sb, slat in specs:
        p_json = OUT_DIR / f"phase0_{tag}.json"
        if p_json.exists():
            print(f"  [SKIP] {tag} already cached.", flush=True)
            summary[tag] = json.loads(p_json.read_text())
            continue

        print(f"\n--- Fitting {tag} (D={D}, p_theta={(D+1)*(ds.I+ds.J):,d}, {lik}, cal={cal}) ---", flush=True)
        mres = fit_phase0_map_and_link(ds, rank=D, sigma_b=sb, sigma_lat=slat, likelihood=lik, calibrate_link=cal, seed=0)
        prior: PriorSpec = mres["prior"]
        print(
            f"  MAP: train={mres['train_nll']:.5f} val={mres['val_nll']:.5f} test={mres['test_nll']:.5f} "
            f"RMSE={mres['test_rmse']:.4f} | sigma0={prior.sigma0:.4f} tau1={prior.tau1:.4f} tau4={prior.tau4:.4f} | "
            f"wall={mres['wall_seconds']:.1f}s",
            flush=True,
        )

        # Blended whitened Fisher preconditioner
        tr, _, _ = build_edges_for_prior(ds, prior)
        d_blend = build_movielens_blended_precond(mres["theta_map"], tr, prior, likelihood=lik, n_prior_mc=32, seed=0)
        np.savez_compressed(
            OUT_DIR / f"precond_{tag}.npz",
            da=np.asarray(d_blend.a), db=np.asarray(d_blend.b),
            du=np.asarray(d_blend.u), dv=np.asarray(d_blend.v),
            map_a=np.asarray(mres["theta_map"].a), map_b=np.asarray(mres["theta_map"].b),
            map_U=np.asarray(mres["theta_map"].U), map_V=np.asarray(mres["theta_map"].V),
        )

        # Exact Gibbs Bayes-D baseline
        n_burn = 600 if D <= 3 else 1_000
        n_sw = 1_200 if D <= 3 else 2_000
        bres = run_exact_gibbs_baseline(
            ds, prior, likelihood=lik, n_chains=4, n_burnin=n_burn, n_sweeps=n_sw, thin=4,
            save_n_draws=16, seed=0, label=f"Bayes-{tag}",
        )
        if lik == "ordinal":
            ev_t = _clean_ord_ev(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_v = _clean_ord_ev(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            np.savez_compressed(OUT_DIR / f"bayes_{tag}_probs.npz", P_val=bres["P_val"], P_test=bres["P_test"])
        else:
            ev_t = _clean_gauss_ev(evaluate_gaussian_predictions(bres["p_dens_test"], bres["cdf_pit_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_v = _clean_gauss_ev(evaluate_gaussian_predictions(bres["p_dens_val"], bres["cdf_pit_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            np.savez_compressed(
                OUT_DIR / f"bayes_{tag}_probs.npz",
                p_dens_val=bres["p_dens_val"], cdf_pit_val=bres["cdf_pit_val"],
                p_dens_test=bres["p_dens_test"], cdf_pit_test=bres["cdf_pit_test"],
            )

        # Save Bayes posterior draws for later Two-Start (Prior vs Bayes) verification
        draws = bres["saved_draws"]
        np.savez_compressed(
            OUT_DIR / f"bayes_{tag}_draws.npz",
            a=np.stack([d[0] for d in draws], axis=0),
            b=np.stack([d[1] for d in draws], axis=0),
            U=np.stack([d[2] for d in draws], axis=0),
            V=np.stack([d[3] for d in draws], axis=0),
        )

        rec = {
            "tag": tag,
            "likelihood": lik,
            "rank": D,
            "p_theta": (D + 1) * (ds.I + ds.J),
            "prior": {
                "rank": D, "sigma_b": prior.sigma_b, "sigma_lat": prior.sigma_lat,
                "gamma": prior.gamma, "sigma0": prior.sigma0,
                "tau1": prior.tau1, "tau2": prior.tau2, "tau3": prior.tau3, "tau4": prior.tau4,
            },
            "map": {k: v for k, v in mres.items() if k not in ("prior", "theta_map")},
            "bayes_val_eval": ev_v,
            "bayes_test_eval": ev_t,
            "bayes_wall_seconds": bres["wall_seconds"],
        }
        p_json.write_text(json.dumps(rec, indent=2))
        summary[tag] = rec
        print(f"  [Bayes-{tag}] test_eval={ev_t}", flush=True)

    (OUT_DIR / "phase0_all_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {OUT_DIR / 'phase0_all_summary.json'}", flush=True)


def run_pilot_lambda(fast_f32_grad: bool = True, rung_block: int = 8) -> None:
    ds = load_movielens_1m(seed=0)
    p0_all = json.loads((OUT_DIR / "phase0_all_summary.json").read_text())
    n_tr = float(ds.n_train)

    print("\n=== Stage 1B: Multi-Lambda Pilot + 60s Thermodynamic NRPT Barrier Probes ===", flush=True)
    # Priority order: start with the lambda most likely to yield great results, then sweep!
    # 1. ord_cal_D2 at sqrt(n*p), 0.5n, n, 0.05n, sqrt(n)
    # 2. gauss_cal_D2 at sqrt(n*p), 0.5n, n, sqrt(n)
    # 3. ord_cal_D10 at sqrt(n*p) and n (checking whether calibrated cutpoints fix D=10 ECE!)
    p_d2 = 3 * (ds.I + ds.J)
    p_d10 = 11 * (ds.I + ds.J)
    lam_sp_d2 = math.sqrt(n_tr * p_d2) / n_tr
    lam_sp_d10 = math.sqrt(n_tr * p_d10) / n_tr
    lam_sqn = math.sqrt(n_tr) / n_tr

    jobs = [
        # Start with most promising: D=2 Calibrated Ordinal at sqrt(n*p), 0.5n, n, then lower lambdas incl. sqrt(n)
        ("ord_cal_D2", "sqrt_np", lam_sp_d2, 64),
        ("ord_cal_D2", "0p5n", 0.50, 64),
        ("ord_cal_D2", "1p0n", 1.00, 64),
        ("ord_cal_D2", "0p05n", 0.05, 32),
        ("ord_cal_D2", "sqrt_n", lam_sqn, 16),
        # Compare with D=2 Gaussian PMF across same key lambdas
        ("gauss_cal_D2", "sqrt_np", lam_sp_d2, 64),
        ("gauss_cal_D2", "0p5n", 0.50, 64),
        ("gauss_cal_D2", "1p0n", 1.00, 64),
        ("gauss_cal_D2", "0p05n", 0.05, 32),
        ("gauss_cal_D2", "sqrt_n", lam_sqn, 16),
        # Check D=10 Calibrated Ordinal & Gaussian at sqrt(n*p) and n (to isolate cutpoint vs rank effect!)
        ("ord_cal_D10", "sqrt_np", lam_sp_d10, 64),
        ("ord_cal_D10", "1p0n", 1.00, 64),
        ("gauss_cal_D10", "sqrt_np", lam_sp_d10, 64),
        ("gauss_cal_D10", "1p0n", 1.00, 64),
    ]

    results_all = []
    for tag, lam_name, lam_frac, r_probe in jobs:
        run_slug = f"pilot_{tag}_lam_{lam_name}"
        out_p = OUT_DIR / f"{run_slug}.json"
        if out_p.exists():
            print(f"  [SKIP] {run_slug} already complete.", flush=True)
            results_all.append(json.loads(out_p.read_text()))
            continue

        meta = p0_all[tag]
        pr_d = meta["prior"]
        prior = PriorSpec(
            rank=pr_d["rank"], sigma_b=pr_d["sigma_b"], sigma_lat=pr_d["sigma_lat"],
            sigma0=pr_d["sigma0"], tau1=pr_d["tau1"], tau2=pr_d["tau2"], tau3=pr_d["tau3"], tau4=pr_d["tau4"],
        )
        lik = meta["likelihood"]
        pc = np.load(OUT_DIR / f"precond_{tag}.npz")
        d_blend = BipartiteOmega(
            a=jnp.asarray(pc["da"], dtype=jnp.float64),
            b=jnp.asarray(pc["db"], dtype=jnp.float64),
            u=jnp.asarray(pc["du"], dtype=jnp.float64),
            v=jnp.asarray(pc["dv"], dtype=jnp.float64),
        )

        print(
            f"\n=== Running {run_slug} | p_theta={meta['p_theta']:,d} | "
            f"lam={lam_frac*n_tr:,.0f} ({lam_frac:.5f}*n, lam/p={lam_frac*n_tr/meta['p_theta']:.3f}) ===",
            flush=True,
        )
        # Fast N=8, T=6,000 untempered Bipartite-infGHMC EFP (S_T = 13.7 via (0.5, 0.75, 200))
        cfg = MovieLensEFPGHMCConfig(
            n_particles=8,
            n_iters=6_000,
            n_inner=1,
            l_lf=3,
            step_jitter=0.15,
            k_gauge=4,
            lam_over_n=lam_frac,
            gain_c=0.50,
            gain_beta=0.75,
            gain_b=200.0,
            likelihood=lik,
            fast_f32_grad=fast_f32_grad,
            particle_block=8,
            pred_stride=5,
            chunk_size=100,
            log_every=2_000,
            seed=0,
        )
        eres = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg, label=run_slug)

        if lik == "ordinal":
            ev_t = _clean_ord_ev(evaluate_predictions(eres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_v = _clean_ord_ev(evaluate_predictions(eres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        else:
            ev_t = _clean_gauss_ev(evaluate_gaussian_predictions(eres["p_dens_test"], eres["cdf_pit_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_v = _clean_gauss_ev(evaluate_gaussian_predictions(eres["p_dens_val"], eres["cdf_pit_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))

        # Check singular value condensation across the 8 particles
        _, _, bU, bV = eres["final_bank"]
        u_norms = np.linalg.norm(bU, axis=(1, 2))
        v_norms = np.linalg.norm(bV, axis=(1, 2))
        sv_u_mean = np.mean([np.linalg.svd(bU[k], compute_uv=False) for k in range(bU.shape[0])], axis=0)
        sv_v_mean = np.mean([np.linalg.svd(bV[k], compute_uv=False) for k in range(bV.shape[0])], axis=0)

        bayes_nll = meta["bayes_test_eval"]["nll"]
        delta_vs_bayes = ev_t["nll"] - bayes_nll
        print(
            f"  [Compare vs Bayes-{tag}] EFP NLL={ev_t['nll']:.5f} vs Bayes={bayes_nll:.5f} "
            f"(Delta={delta_vs_bayes:+.5f}) | ECE={ev_t.get('ece_rpit', ev_t.get('ece_pit')):.5f} "
            f"(Bayes={meta['bayes_test_eval'].get('ece_rpit', meta['bayes_test_eval'].get('ece_pit')):.5f}) | "
            f"||U||={u_norms.mean():.2f}+/-{u_norms.std():.2f} sv(U)={np.round(sv_u_mean, 1)}",
            flush=True,
        )

        # Save z_bar for reuse
        np.savez_compressed(OUT_DIR / f"{run_slug}_z.npz", z_bar=eres["z_bar"], z_final=eres["z_final"])

        # 60-second NRPT barrier probe (tau_0 = 0.0) on z_bar!
        probe_res = probe_movielens_nrpt_barrier(
            ds, prior, d_blend, eres["z_bar"], lam_over_n=lam_frac, likelihood=lik,
            n_rungs=r_probe, n_ladders=2, n_adapt_rounds=4, sweeps_per_round=40, n_eval_sweeps=80,
            n_inner=1, l_lf=3, step_jitter=0.15, z_floor=1e-4,
            fast_f32_grad=fast_f32_grad, rung_block=rung_block, seed=0, label=f"probe_{run_slug}",
        )

        rec = {
            "slug": run_slug,
            "tag": tag,
            "likelihood": lik,
            "rank": prior.rank,
            "p_theta": meta["p_theta"],
            "lam_name": lam_name,
            "lam_over_n": lam_frac,
            "lam_abs": lam_frac * n_tr,
            "lam_over_p": lam_frac * n_tr / float(meta["p_theta"]),
            "bayes_test_eval": meta["bayes_test_eval"],
            "efp_val_eval": ev_v,
            "efp_test_eval": ev_t,
            "delta_nll_vs_bayes": delta_vs_bayes,
            "u_norm_mean": float(u_norms.mean()),
            "u_norm_std": float(u_norms.std()),
            "v_norm_mean": float(v_norms.mean()),
            "v_norm_std": float(v_norms.std()),
            "sv_u_mean": sv_u_mean.tolist(),
            "sv_v_mean": sv_v_mean.tolist(),
            "drift_dl": eres["drift_dl"],
            "min_z_bar": eres["min_z_bar"],
            "n_floored_zbar": eres["n_floored_zbar"],
            "efp_wall_seconds": eres["wall_seconds"],
            "nrpt_probe": probe_res,
        }
        out_p.write_text(json.dumps(rec, indent=2))
        results_all.append(rec)

    (OUT_DIR / "pilot_lambda_summary.json").write_text(json.dumps(results_all, indent=2))
    print(f"\n[SAVED] {OUT_DIR / 'pilot_lambda_summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("speed", "phase0", "pilot_lambda", "all"), default="all")
    ap.add_argument("--no-f32", action="store_true")
    ap.add_argument("--rung-block", type=int, default=8)
    args = ap.parse_args()

    if args.part in ("speed", "all"):
        run_speed_microbench()
    if args.part in ("phase0", "all"):
        run_phase0_models()
    if args.part in ("pilot_lambda", "all"):
        run_pilot_lambda(fast_f32_grad=not args.no_f32, rung_block=args.rung_block)


if __name__ == "__main__":
    main()
