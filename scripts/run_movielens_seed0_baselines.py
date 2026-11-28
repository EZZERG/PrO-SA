"""Seed-0 Reference Bayesian Baselines (§3.2):
  1. Ordinal-BPMF-10 (Bayes-10, D=10, exact Albert-Chib Gibbs)
  2. Ordinal-BPMF-20 (Bayes-20, D=20, exact Albert-Chib Gibbs)
  3. Ordinal-BPMF-10-Flex (D=10 + learned sigma_eps & free outer cutpoints tau_1, tau_4)
  4. Tempered-Bayes-10 (at lam = lam_val, 4 chains of HMC + Moves 1--4)
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")  # Prevent pro_efp.config from enabling 80x-slower GPU deterministic scatter

import json
from pathlib import Path
import time

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax.numpy as jnp

from pro_efp.movielens.baselines import (
    AlbertChibConfig,
    TemperedBayesConfig,
    run_albert_chib_gibbs,
    run_tempered_bayes,
)
from pro_efp.movielens.certify import rank_split_rhat_and_ess
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams, PriorSpec


OUT_DIR = Path("results/movielens/seed0")


def _clean_ev(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}


def _chain_rhat_summary(diag_chains: np.ndarray, probe_start: int = 4) -> dict:
    rh_lq, ess_lq = rank_split_rhat_and_ess(diag_chains[:, :, 0])
    pr_rh = [rank_split_rhat_and_ess(diag_chains[:, :, k])[0] for k in range(probe_start, diag_chains.shape[2])]
    pr_rh = [x for x in pr_rh if np.isfinite(x)]
    return {
        "rhat_logpost": float(rh_lq),
        "ess_logpost": float(ess_lq),
        "max_rhat_probe32": float(max(pr_rh)) if pr_rh else float("nan"),
        "med_rhat_probe32": float(np.median(pr_rh)) if pr_rh else float("nan"),
    }


def main() -> None:
    t0 = time.perf_counter()
    ds = load_movielens_1m(seed=0)
    phase0 = json.loads((OUT_DIR / "phase0_map.json").read_text())
    lam_sel = json.loads((OUT_DIR / "phase0_lambda_selection.json").read_text())
    hp = phase0["selected_hyperparams"]
    lam_val_over_n = float(lam_sel["selected_lam_val_over_n"])

    prior10 = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])
    prior20 = PriorSpec(rank=20, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])

    mm = np.load(OUT_DIR / "map_and_metric.npz")
    sigma_metric = OrdinalParams(
        a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
        b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
        U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
        V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
    )

    # 1. Ordinal-BPMF-10 (Bayes-10)
    b10_json = OUT_DIR / "bayes10.json"
    if not b10_json.exists():
        print("\n=== Running Ordinal-BPMF-10 (Bayes-10) ===", flush=True)
        res10 = run_albert_chib_gibbs(ds, prior10, AlbertChibConfig(seed=0), flex=False, label="Bayes-10")
        ev_v = evaluate_predictions(res10["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(res10["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / "bayes10_probs.npz",
            P_val=res10["P_val"],
            P_test=res10["P_test"],
            z_train=res10["z_train"],
            diag_chains=res10["diag_chains"],
        )
        # Save 64 thinned posterior draws for two-start check and Bayes-10 negative control
        draws = res10["saved_draws"]
        np.savez_compressed(
            OUT_DIR / "bayes10_draws.npz",
            a=np.stack([d[0] for d in draws], axis=0),
            b=np.stack([d[1] for d in draws], axis=0),
            U=np.stack([d[2] for d in draws], axis=0),
            V=np.stack([d[3] for d in draws], axis=0),
        )
        meta10 = {
            "method": "Bayes-10",
            "rank": 10,
            "total_draws": res10["total_draws"],
            "wall_seconds": res10["wall_seconds"],
            "diagnostics": _chain_rhat_summary(res10["diag_chains"], probe_start=4),
            "val_eval": _clean_ev(ev_v),
            "test_eval": _clean_ev(ev_t),
        }
        b10_json.write_text(json.dumps(meta10, indent=2))
    else:
        print("[SKIP] Bayes-10 already complete.", flush=True)

    # 2. Ordinal-BPMF-10-Flex
    bflex_json = OUT_DIR / "bayes10_flex.json"
    if not bflex_json.exists():
        print("\n=== Running Ordinal-BPMF-10-Flex ===", flush=True)
        resf = run_albert_chib_gibbs(ds, prior10, AlbertChibConfig(seed=0), flex=True, label="Bayes-10-Flex")
        ev_v = evaluate_predictions(resf["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(resf["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / "bayes10_flex_probs.npz",
            P_val=resf["P_val"],
            P_test=resf["P_test"],
            z_train=resf["z_train"],
            diag_chains=resf["diag_chains"],
        )
        metaf = {
            "method": "Bayes-10-Flex",
            "rank": 10,
            "total_draws": resf["total_draws"],
            "wall_seconds": resf["wall_seconds"],
            "flex_accept_rate": resf["flex_accept_rate"],
            "sigma_eps_mean": resf["sigma_eps_mean"],
            "sigma_eps_sd": resf["sigma_eps_sd"],
            "tau1_mean": resf["tau1_mean"],
            "tau1_sd": resf["tau1_sd"],
            "tau4_mean": resf["tau4_mean"],
            "tau4_sd": resf["tau4_sd"],
            "diagnostics": _chain_rhat_summary(resf["diag_chains"], probe_start=4),
            "val_eval": _clean_ev(ev_v),
            "test_eval": _clean_ev(ev_t),
        }
        bflex_json.write_text(json.dumps(metaf, indent=2))
    else:
        print("[SKIP] Bayes-10-Flex already complete.", flush=True)

    # 3. Ordinal-BPMF-20 (Bayes-20)
    b20_json = OUT_DIR / "bayes20.json"
    if not b20_json.exists():
        print("\n=== Running Ordinal-BPMF-20 (Bayes-20) ===", flush=True)
        res20 = run_albert_chib_gibbs(ds, prior20, AlbertChibConfig(seed=0), flex=False, label="Bayes-20")
        ev_v = evaluate_predictions(res20["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(res20["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / "bayes20_probs.npz",
            P_val=res20["P_val"],
            P_test=res20["P_test"],
            z_train=res20["z_train"],
            diag_chains=res20["diag_chains"],
        )
        meta20 = {
            "method": "Bayes-20",
            "rank": 20,
            "total_draws": res20["total_draws"],
            "wall_seconds": res20["wall_seconds"],
            "diagnostics": _chain_rhat_summary(res20["diag_chains"], probe_start=4),
            "val_eval": _clean_ev(ev_v),
            "test_eval": _clean_ev(ev_t),
        }
        b20_json.write_text(json.dumps(meta20, indent=2))
    else:
        print("[SKIP] Bayes-20 already complete.", flush=True)

    # 4. Tempered-Bayes-10 (at lam_val / n; if lam_val == n, run at 0.5 as tempering reference too!)
    alpha_tb = lam_val_over_n if lam_val_over_n < 0.999 else 0.5
    tb_json = OUT_DIR / f"tempered_bayes10_a{alpha_tb:g}.json"
    if not tb_json.exists():
        print(f"\n=== Running Tempered-Bayes-10 (alpha={alpha_tb:g}) ===", flush=True)
        restb = run_tempered_bayes(
            ds, prior10, sigma_metric, alpha=alpha_tb, config=TemperedBayesConfig(seed=0),
            label=f"Tempered-Bayes-10(a={alpha_tb:g})",
        )
        ev_v = evaluate_predictions(restb["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(restb["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / f"tempered_bayes10_a{alpha_tb:g}_probs.npz",
            P_val=restb["P_val"],
            P_test=restb["P_test"],
            diag_chains=restb["diag_chains"],
        )
        metatb = {
            "method": f"Tempered-Bayes-10(a={alpha_tb:g})",
            "alpha": alpha_tb,
            "total_draws": restb["total_draws"],
            "hmc_accept": restb["hmc_accept"],
            "eps_frozen_mean": restb["eps_frozen_mean"],
            "wall_seconds": restb["wall_seconds"],
            "diagnostics": _chain_rhat_summary(restb["diag_chains"], probe_start=1),
            "val_eval": _clean_ev(ev_v),
            "test_eval": _clean_ev(ev_t),
        }
        tb_json.write_text(json.dumps(metatb, indent=2))
    else:
        print("[SKIP] Tempered-Bayes-10 already complete.", flush=True)

    print(f"\n=== Seed-0 Bayesian Baselines COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
