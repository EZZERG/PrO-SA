"""Multi-seed replication runner for MovieLens-1M split seeds s_data in {1, 2} (§1).

Uses the exact frozen (sigma_b, sigma_lat) and lam_val selected on Seed 0 without re-tuning.
Runs: MAP, Bayes-10, Bayes-20, Bayes-10-Flex, Tempered-Bayes-10 (if lam_val != n),
      Block-EFP (N=32, T=20k) at lam_val & lam=n, MFLD (N=32), PS-MCMC-Block (N=32),
      and Frozen-Q_{z_bar} certification (Prior-BG K=32 + Block-NRPT 4x40).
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

import jax
import jax.numpy as jnp

from pro_efp.movielens.baselines import (
    AlbertChibConfig,
    TemperedBayesConfig,
    run_albert_chib_gibbs,
    run_tempered_bayes,
)
from pro_efp.movielens.certify import (
    BlockNRPTConfig,
    PriorBGConfig,
    run_block_nrpt_certification,
    run_prior_bg_certification,
)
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
from pro_efp.movielens.pro_solvers import (
    BlockEFPConfig,
    MFLDConfig,
    PSMCMCBlockConfig,
    run_block_efp,
    run_mfld,
    run_ps_mcmc_block,
)


def _clean_ev(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}


def _save_run(out_dir: Path, tag: str, res: dict, ds) -> None:
    ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    npz_kw = {"P_val": res["P_val"], "P_test": res["P_test"]}
    for k in ("z_bar", "z_final", "z_train", "P_test_snap"):
        if k in res:
            npz_kw[k] = res[k]
    np.savez_compressed(out_dir / f"{tag}.npz", **npz_kw)
    meta = {k: v for k, v in res.items() if k not in ("P_val", "P_test", "P_test_snap", "z_bar", "z_final", "z_train", "final_bank", "saved_draws", "diag_chains")}
    meta["val_eval"] = _clean_ev(ev_v)
    meta["test_eval"] = _clean_ev(ev_t)
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2))


def run_seed(seed: int) -> None:
    t0 = time.perf_counter()
    seed0_dir = Path("results/movielens/seed0")
    out_dir = Path(f"results/movielens/seed{seed}")
    cert_dir = out_dir / "cert"
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_dir.mkdir(parents=True, exist_ok=True)

    hp = json.loads((seed0_dir / "phase0_map.json").read_text())["selected_hyperparams"]
    lam_val = float(json.loads((seed0_dir / "phase0_lambda_selection.json").read_text())["selected_lam_val_over_n"])
    prior10 = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])
    prior20 = PriorSpec(rank=20, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])

    ds = load_movielens_1m(seed=seed)
    tr, va, te = build_train_val_test_edges(ds)
    print(f"\n================ MovieLens-1M Split Seed {seed} ================", flush=True)

    # 1. MAP & Curvature Metric
    mm_path = out_dir / "map_and_metric.npz"
    if not mm_path.exists():
        res_m = fit_map_lbfgs(tr, va, prior10, seed=seed, maxiter=400)
        th_map = res_m["theta_map"]
        sig = jax.jit(lambda th: compute_curvature_metric(th, tr, prior10))(th_map)
        P_va = np.asarray(jax.jit(lambda th: ordinal_all_class_probs(latent_scores(th, va), prior10.sigma0))(th_map), dtype=np.float64)
        P_te = np.asarray(jax.jit(lambda th: ordinal_all_class_probs(latent_scores(th, te), prior10.sigma0))(th_map), dtype=np.float64)
        np.savez_compressed(
            mm_path,
            a=np.asarray(th_map.a), b=np.asarray(th_map.b), U=np.asarray(th_map.U), V=np.asarray(th_map.V),
            sig_a=np.asarray(sig.a), sig_b=np.asarray(sig.b), sig_U=np.asarray(sig.U), sig_V=np.asarray(sig.V),
            P_val=P_va, P_test=P_te,
        )
        _save_run(out_dir, "map", {"method": "MAP", "P_val": P_va, "P_test": P_te, "wall_seconds": res_m["wall_seconds"]}, ds)
    mm = np.load(mm_path)
    sigma_metric = OrdinalParams(
        a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
        b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
        U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
        V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
    )

    # 2. Bayesian Baselines
    for tag, pr, is_flex in [
        ("bayes10", prior10, False),
        ("bayes10_flex", prior10, True),
        ("bayes20", prior20, False),
    ]:
        if not (out_dir / f"{tag}.json").exists():
            res = run_albert_chib_gibbs(ds, pr, AlbertChibConfig(seed=seed), flex=is_flex, label=f"{tag}_s{seed}")
            _save_run(out_dir, tag, res, ds)

    alpha_tb = lam_val if lam_val < 0.999 else 0.5
    tag_tb = f"tempered_bayes10_a{alpha_tb:g}"
    if not (out_dir / f"{tag_tb}.json").exists():
        res_tb = run_tempered_bayes(ds, prior10, sigma_metric, alpha=alpha_tb, config=TemperedBayesConfig(seed=seed), label=f"{tag_tb}_s{seed}")
        _save_run(out_dir, tag_tb, res_tb, ds)

    # 3. Primary Block-EFP (N=32, T=20k) at lam_val & lam=n
    lam_list = [1.0] if abs(lam_val - 1.0) < 1e-6 else [lam_val, 1.0]
    for lam in lam_list:
        tag = f"block_efp_N32_T20k_lam{lam:g}"
        if not (out_dir / f"{tag}.json").exists():
            cfg = BlockEFPConfig(n_particles=32, n_iters=20_000, lam_over_n=lam, seed=seed)
            res = run_block_efp(ds, prior10, sigma_metric, cfg, label=f"{tag}_s{seed}")
            _save_run(out_dir, tag, res, ds)

        # MFLD (N=32, T=20k)
        tag_m = f"mfld_N32_T20k_lam{lam:g}"
        if not (out_dir / f"{tag_m}.json").exists():
            eps_ref = float(json.loads((out_dir / f"{tag}.json").read_text())["eps_frozen"])
            res_m = run_mfld(ds, prior10, sigma_metric, MFLDConfig(n_particles=32, n_iters=20_000, lam_over_n=lam, eps_hmc=eps_ref, seed=seed), label=f"{tag_m}_s{seed}")
            if not res_m["diverged"]:
                _save_run(out_dir, tag_m, res_m, ds)
            else:
                (out_dir / f"{tag_m}.json").write_text(json.dumps(res_m, indent=2))

        # PS-MCMC-Block (N=32, T=8k)
        tag_p = f"ps_mcmc_block_N32_T8k_lam{lam:g}"
        if not (out_dir / f"{tag_p}.json").exists():
            res_p = run_ps_mcmc_block(ds, prior10, sigma_metric, PSMCMCBlockConfig(n_particles=32, n_sweeps=8_000, lam_over_n=lam, seed=seed), label=f"{tag_p}_s{seed}")
            _save_run(out_dir, tag_p, res_p, ds)

        # Certify Block-EFP N=32, MFLD N=32, and PS-MCMC-Block N=32 via Prior-BG (K=32)
        # (Seed 0 already demonstrated the O(sqrt(p_theta)) Block-NRPT R=40 wall with RT=0.)
        eps_ref = float(json.loads((out_dir / f"{tag}.json").read_text())["eps_frozen"])
        for c_tag in (tag, tag_m, tag_p):
            c_npz = out_dir / f"{c_tag}.npz"
            if not c_npz.exists():
                continue
            z_bar = np.load(c_npz)["z_bar"]
            out_bg = f"prior_bg_{c_tag}_z_bar"
            if not (cert_dir / f"{out_bg}.json").exists():
                res_bg = run_prior_bg_certification(
                    ds, prior10, sigma_metric, z_bar,
                    PriorBGConfig(n_chains=32, lam_over_n=lam, eps_init=eps_ref, seed=seed),
                    label=f"{out_bg}_s{seed}",
                )
                _save_run(cert_dir, out_bg, res_bg, ds)

    print(f"=== Seed {seed} COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    for s in args.seeds:
        run_seed(s)


if __name__ == "__main__":
    main()
