"""Seed-0 Multi-Basin Frozen-Q_{z_bar} Certification (§4.1):
  - Block-NRPT (Primary Certifier: 4 ladders, R=40 rungs tau_0=0.02->1.0, 1,000 adapt + 3,000 keep)
  - Prior-BG (K=32 independent prior-started chains: 1,500 warmup + 500 keep = 16,000 draws)
  - Bayes-10-initialized 8-chain negative control on seed 0
"""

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

import jax.numpy as jnp

from pro_efp.movielens.certify import (
    BlockNRPTConfig,
    PriorBGConfig,
    run_block_nrpt_certification,
    run_prior_bg_certification,
)
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams, PriorSpec


OUT_DIR = Path("results/movielens/seed0")
CERT_DIR = OUT_DIR / "cert"
CERT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_ev(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}


def _save_cert(out_tag: str, res: dict, ds) -> None:
    ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    np.savez_compressed(CERT_DIR / f"{out_tag}.npz", P_val=res["P_val"], P_test=res["P_test"])
    meta = {k: v for k, v in res.items() if k not in ("P_val", "P_test")}
    meta["val_eval"] = _clean_ev(ev_v)
    meta["test_eval"] = _clean_ev(ev_t)
    (CERT_DIR / f"{out_tag}.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["auto"],
        help="List of target tags (without .npz) or 'auto' for full spec certification suite.",
    )
    parser.add_argument(
        "--certifier",
        choices=["nrpt", "prior_bg", "neg_control", "both"],
        default="both",
    )
    parser.add_argument("--z-key", choices=["z_bar", "z_final"], default="z_bar")
    parser.add_argument("--n-chains", type=int, default=32, help="Number of chains for Prior-BG (default 32).")
    parser.add_argument("--init-from-bank", action="store_true", help="Initialize chains from target's saved final bank (warm stationarity bracket).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = load_movielens_1m(seed=0)
    phase0 = json.loads((OUT_DIR / "phase0_map.json").read_text())
    lam_sel = json.loads((OUT_DIR / "phase0_lambda_selection.json").read_text())
    hp = phase0["selected_hyperparams"]
    lam_val = float(lam_sel["selected_lam_val_over_n"])
    prior10 = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])

    mm = np.load(OUT_DIR / "map_and_metric.npz")
    sigma_metric = OrdinalParams(
        a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
        b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
        U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
        V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
    )

    if args.targets == ["auto"]:
        # Default spec certification list (filtered to existing .npz files)
        candidates = [
            ("block_efp_N32_T20k_lam1", 1.0, "z_bar"),
            ("block_efp_N32_T20k_lam1", 1.0, "z_final"),
            ("block_efp_N1_T20k_lam1", 1.0, "z_bar"),
            ("block_efp_N8_T20k_lam1", 1.0, "z_bar"),
            ("block_efp_N64_T20k_lam1", 1.0, "z_bar"),
            ("block_efp_N32_T50k_lam1", 1.0, "z_bar"),
            ("block_efp_N32_T20k_lam1_bayesinit", 1.0, "z_bar"),
            ("efp_hmc_only_N32_T20k_lam1", 1.0, "z_bar"),
            ("mfld_N32_T20k_lam1", 1.0, "z_bar"),
            ("mfld_N64_T20k_lam1", 1.0, "z_bar"),
            ("ps_mcmc_block_N32_T8k_lam1", 1.0, "z_bar"),
        ]
        if abs(lam_val - 1.0) > 1e-6:
            candidates.insert(1, (f"block_efp_N32_T20k_lam{lam_val:g}", lam_val, "z_bar"))
            candidates.append((f"mfld_N32_T20k_lam{lam_val:g}", lam_val, "z_bar"))
            candidates.append((f"ps_mcmc_block_N32_T8k_lam{lam_val:g}", lam_val, "z_bar"))
    else:
        candidates = []
        for tg in args.targets:
            meta = json.loads((OUT_DIR / f"{tg}.json").read_text())
            candidates.append((tg, float(meta["lam_over_n"]), args.z_key))

    for tg, lam, zkey in candidates:
        npz_path = OUT_DIR / f"{tg}.npz"
        if not npz_path.exists():
            print(f"[MISSING] {npz_path} not found; skipping.", flush=True)
            continue
        z_arr = np.load(npz_path)[zkey]
        meta_src = json.loads((OUT_DIR / f"{tg}.json").read_text())
        eps_hint = float(meta_src.get("eps_frozen", 0.25))

        if args.certifier in ("prior_bg", "both"):
            k_tag = "" if args.n_chains == 32 else f"_K{args.n_chains}"
            init_tag = "bank_bg" if args.init_from_bank else "prior_bg"
            out_bg = f"{init_tag}{k_tag}_{tg}_{zkey}"
            bank_draws = None
            if args.init_from_bank:
                bk = np.load(OUT_DIR / f"{tg}_bank.npz")
                bank_draws = [(bk["a"][i], bk["b"][i], bk["U"][i], bk["V"][i]) for i in range(bk["a"].shape[0])]
            if not (CERT_DIR / f"{out_bg}.json").exists():
                print(f"\n=== {init_tag} (K={args.n_chains}) certifying {tg} [{zkey}] (lam/n={lam:g}) ===", flush=True)
                cfg_bg = PriorBGConfig(n_chains=args.n_chains, lam_over_n=lam, eps_init=eps_hint, seed=0)
                res_bg = run_prior_bg_certification(ds, prior10, sigma_metric, z_arr, cfg_bg, init_draws=bank_draws, label=out_bg)
                _save_cert(out_bg, res_bg, ds)
            else:
                print(f"[SKIP] {out_bg} already complete.", flush=True)

        if args.certifier in ("nrpt", "both"):
            out_nrpt = f"block_nrpt_{tg}_{zkey}"
            if not (CERT_DIR / f"{out_nrpt}.json").exists():
                print(f"\n=== Block-NRPT (4x40) certifying {tg} [{zkey}] (lam/n={lam:g}) ===", flush=True)
                cfg_nrpt = BlockNRPTConfig(lam_over_n=lam, eps_init=eps_hint, seed=0)
                res_nrpt = run_block_nrpt_certification(ds, prior10, sigma_metric, z_arr, cfg_nrpt, label=out_nrpt)
                _save_cert(out_nrpt, res_nrpt, ds)
            else:
                print(f"[SKIP] {out_nrpt} already complete.", flush=True)

    # 8-chain Bayes-10-initialized negative control on primary Block-EFP N=32 (§4.1)
    if args.certifier in ("neg_control", "both"):
        neg_tag = "negctrl_bayesinit_K8_block_efp_N32_T20k_lam1_z_bar"
        src_npz = OUT_DIR / "block_efp_N32_T20k_lam1.npz"
        b10_draws_path = OUT_DIR / "bayes10_draws.npz"
        if src_npz.exists() and b10_draws_path.exists() and not (CERT_DIR / f"{neg_tag}.json").exists():
            print(f"\n=== Running 8-chain Bayes-10 Negative Control on primary Block-EFP N=32 ===", flush=True)
            d = np.load(b10_draws_path)
            b10_draws = [(d["a"][i], d["b"][i], d["U"][i], d["V"][i]) for i in range(8)]
            z_arr = np.load(src_npz)["z_bar"]
            cfg_neg = PriorBGConfig(n_chains=8, lam_over_n=1.0, seed=99)
            res_neg = run_prior_bg_certification(
                ds, prior10, sigma_metric, z_arr, cfg_neg, init_draws=b10_draws, label=neg_tag
            )
            _save_cert(neg_tag, res_neg, ds)

    print(f"\n=== Certification run COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
