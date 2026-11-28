"""Phase-0 Hyperparameter & Sanity Gate (§0.2) + Weight lambda Selection (§2.2) for MovieLens-1M."""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")  # Prevent pro_efp.config from enabling 80x-slower GPU deterministic scatter

import argparse
import json
from pathlib import Path
import time

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import (
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    compute_curvature_metric,
    fit_map_lbfgs,
    latent_scores,
    ordinal_all_class_probs,
)
from pro_efp.movielens.pro_solvers import BlockEFPConfig, run_block_efp


OUT_DIR = Path("results/movielens/seed0")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-grid", action="store_true", help="Fit only the already-identified best (0.5, 0.6) and load logged 9-point grid.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    ds = load_movielens_1m(seed=0)
    tr, va, te = build_train_val_test_edges(ds)
    print(
        f"=== MovieLens-1M Seed 0 ===\n"
        f"I={ds.I}, J={ds.J}, n_all={ds.n_all}, n_train={ds.n_train}, n_val={ds.n_val}, n_test={ds.n_test}\n"
        f"p_theta(D=10)={ds.p_theta(10)}, p_theta(D=20)={ds.p_theta(20)}, mu0={ds.mu0:.5f}\n"
        f"Marginal NLL: val={ds.marginal_nll_val:.5f}, test={ds.marginal_nll_test:.5f}",
        flush=True,
    )

    # 1. Phase-0 MAP Grid Search (§0.2) — skip if already saved
    if (OUT_DIR / "phase0_map.json").exists() and (OUT_DIR / "map_and_metric.npz").exists():
        print("[SKIP] Phase-0 MAP & curvature metric already saved; loading.", flush=True)
        phase0_meta = json.loads((OUT_DIR / "phase0_map.json").read_text())
        hp = phase0_meta["selected_hyperparams"]
        best_prior = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])
        mm = np.load(OUT_DIR / "map_and_metric.npz")
        sigma_metric = OrdinalParams(
            a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
            b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
            U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
            V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
        )
    else:
        sigma_b_grid = [0.5, 0.8, 1.2]
        sigma_lat_grid = [0.6, 0.8, 1.0]
        grid_rows = []
        best_res = None
        best_prior = None

        print("\n=== Phase-0: Rank-10 MAP L-BFGS Grid (9 configs) ===", flush=True)
        for sb in sigma_b_grid:
            for slat in sigma_lat_grid:
                prior = PriorSpec(rank=10, sigma_b=sb, sigma_lat=slat)
                res = fit_map_lbfgs(tr, va, prior, seed=0, maxiter=400)
                row = {
                    "sigma_b": sb,
                    "sigma_lat": slat,
                    "gamma": prior.gamma,
                    "train_nll": res["train_nll"],
                    "val_nll": res["val_nll"],
                    "margin_vs_marginal": ds.marginal_nll_val - res["val_nll"],
                    "nit": res["nit"],
                    "success": res["success"],
                    "grad_inf_norm": res["grad_inf_norm"],
                    "wall_seconds": res["wall_seconds"],
                }
                grid_rows.append(row)
                print(
                    f"  sigma_b={sb:.1f}, sigma_lat={slat:.1f} (gamma={prior.gamma:.4f}) | "
                    f"train NLL={res['train_nll']:.5f}, val NLL={res['val_nll']:.5f} "
                    f"(beat marginal by {row['margin_vs_marginal']:.4f}) | nit={res['nit']} t={res['wall_seconds']:.1f}s",
                    flush=True,
                )
                if best_res is None or res["val_nll"] < best_res["val_nll"]:
                    best_res = res
                    best_prior = prior

        assert best_res is not None and best_prior is not None

        res_check = fit_map_lbfgs(tr, va, best_prior, seed=1, maxiter=400)
        print(
            f"\nSelected frozen hyperparameters: sigma_b={best_prior.sigma_b}, sigma_lat={best_prior.sigma_lat} "
            f"(gamma={best_prior.gamma:.5f})\n"
            f"  MAP val NLL (init 0) = {best_res['val_nll']:.5f}, (init 1) = {res_check['val_nll']:.5f}",
            flush=True,
        )
        if res_check["val_nll"] < best_res["val_nll"]:
            best_res = res_check

        th_map = best_res["theta_map"]
        P_val_map = np.asarray(
            jax.jit(lambda th: ordinal_all_class_probs(latent_scores(th, va), sigma0=best_prior.sigma0))(th_map),
            dtype=np.float64,
        )
        P_test_map = np.asarray(
            jax.jit(lambda th: ordinal_all_class_probs(latent_scores(th, te), sigma0=best_prior.sigma0))(th_map),
            dtype=np.float64,
        )
        ev_val_map = evaluate_predictions(P_val_map, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_test_map = evaluate_predictions(P_test_map, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)

        beat_marginal = ds.marginal_nll_val - ev_val_map["nll"]
        beat_nominal = 1.47 - ev_val_map["nll"]
        assert beat_nominal > 0.25 and beat_marginal > 0.20, f"Phase-0 gate failed: val NLL={ev_val_map['nll']}"

        sigma_metric = jax.jit(lambda th: compute_curvature_metric(th, tr, best_prior))(th_map)
        np.savez_compressed(
            OUT_DIR / "map_and_metric.npz",
            a=np.asarray(th_map.a, dtype=np.float64),
            b=np.asarray(th_map.b, dtype=np.float64),
            U=np.asarray(th_map.U, dtype=np.float64),
            V=np.asarray(th_map.V, dtype=np.float64),
            sig_a=np.asarray(sigma_metric.a, dtype=jnp.float64),
            sig_b=np.asarray(sigma_metric.b, dtype=jnp.float64),
            sig_U=np.asarray(sigma_metric.U, dtype=jnp.float64),
            sig_V=np.asarray(sigma_metric.V, dtype=jnp.float64),
            P_val=P_val_map,
            P_test=P_test_map,
        )

        def _clean_ev(ev: dict) -> dict:
            return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}

        phase0_meta = {
            "dataset": {
                "seed": 0, "I": ds.I, "J": ds.J, "n_all": ds.n_all,
                "n_train": ds.n_train, "n_val": ds.n_val, "n_test": ds.n_test,
                "p_theta_D10": ds.p_theta(10), "p_theta_D20": ds.p_theta(20), "mu0": ds.mu0,
                "marginal_probs": ds.marginal_probs.tolist(),
                "marginal_nll_val": ds.marginal_nll_val, "marginal_nll_test": ds.marginal_nll_test,
            },
            "grid_rows": grid_rows,
            "selected_hyperparams": {
                "sigma_b": best_prior.sigma_b, "sigma_lat": best_prior.sigma_lat,
                "gamma_D10": best_prior.gamma, "sigma0": best_prior.sigma0,
            },
            "map_val_eval": _clean_ev(ev_val_map),
            "map_test_eval": _clean_ev(ev_test_map),
        }
        (OUT_DIR / "phase0_map.json").write_text(json.dumps(phase0_meta, indent=2))

    # 2. Weight lambda Selection (§2.2): lam/n in {0.25, 0.5, 1.0} via Block-EFP (N=8, T=8,000)
    print("\n=== Phase-0B: Weight lambda/n Selection via Block-EFP (N=8, T=8,000) ===", flush=True)
    lam_results = []
    for lam_over_n in [0.25, 0.5, 1.0]:
        cand_json = OUT_DIR / f"lam_select_lam{lam_over_n:g}.json"
        if cand_json.exists() and (OUT_DIR / f"lam_select_lam{lam_over_n:g}.npz").exists():
            print(f"[SKIP] lam/n={lam_over_n:g} already saved.", flush=True)
            lam_results.append(json.loads(cand_json.read_text()))
            continue
        cfg = BlockEFPConfig(
            n_particles=8,
            n_iters=8_000,
            lam_over_n=lam_over_n,
            seed=0,
            log_every=2_000,
        )
        res = run_block_efp(ds, best_prior, sigma_metric, cfg, label=f"Block-EFP-N8-lam{lam_over_n:g}")
        ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / f"lam_select_lam{lam_over_n:g}.npz",
            P_val=res["P_val"],
            P_test=res["P_test"],
            z_bar=res["z_bar"],
            z_final=res["z_final"],
        )
        row = {
            "lam_over_n": lam_over_n,
            "val_nll": res["val_nll"],
            "test_nll": res["test_nll"],
            "snap_nll": res["snap_nll"],
            "val_rps": ev_v["rps"],
            "test_rps": ev_t["rps"],
            "test_ece_rpit": ev_t["pit_all"]["ece_rpit"],
            "eps_frozen": res["eps_frozen"],
            "hmc_accept_tail": res["hmc_accept_tail"],
            "grid_accept": res["grid_accept"],
            "min_z_bar": res["min_z_bar"],
            "n_floored_zbar": res["n_floored_zbar"],
            "wall_seconds": res["wall_seconds"],
        }
        cand_json.write_text(json.dumps(row, indent=2))
        lam_results.append(row)

    best_lam_row = min(lam_results, key=lambda r: r["val_nll"])
    lam_summary = {
        "candidates": lam_results,
        "selected_lam_val_over_n": best_lam_row["lam_over_n"],
        "total_wall_seconds": time.perf_counter() - t_start,
    }
    (OUT_DIR / "phase0_lambda_selection.json").write_text(json.dumps(lam_summary, indent=2))
    print(
        f"\n=== Phase-0 COMPLETE ===\n"
        f"Selected lam_val / n = {best_lam_row['lam_over_n']} (val NLL={best_lam_row['val_nll']:.5f}, test NLL={best_lam_row['test_nll']:.5f})\n"
        f"Total wall time: {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
