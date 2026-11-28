"""Seed-0 PrO Solvers, Scaling, Horizons, Two-Start, & Competing PrO Baselines (§3.1 & §3.2).

Run by part via `--part {efp_primary,efp_scaling,efp_ablation,mfld,ps_mcmc,all}`.
Each run saves immediately to results/movielens/seed0/ and resumes cleanly if interrupted.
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

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams, PriorSpec
from pro_efp.movielens.pro_solvers import (
    BlockEFPConfig,
    MFLDConfig,
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_block_efp,
    run_mfld,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
)


OUT_DIR = Path("results/movielens/seed0")


def _clean_ev(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}


def _save_pro_run(tag: str, res: dict, ds) -> None:
    ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    npz_kwargs = {
        "P_val": res["P_val"],
        "P_test": res["P_test"],
        "z_bar": res["z_bar"],
    }
    if "z_final" in res:
        npz_kwargs["z_final"] = res["z_final"]
    if "P_test_snap" in res:
        npz_kwargs["P_test_snap"] = res["P_test_snap"]
    np.savez_compressed(OUT_DIR / f"{tag}.npz", **npz_kwargs)
    if "final_bank" in res:
        fb = res["final_bank"]
        np.savez_compressed(OUT_DIR / f"{tag}_bank.npz", a=fb[0], b=fb[1], U=fb[2], V=fb[3])

    meta = {k: v for k, v in res.items() if k not in ("P_val", "P_test", "P_test_snap", "z_bar", "z_final", "final_bank")}
    meta["val_eval"] = _clean_ev(ev_v)
    meta["test_eval"] = _clean_ev(ev_t)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(meta, indent=2))


def _load_bayes10_draws() -> list:
    d = np.load(OUT_DIR / "bayes10_draws.npz")
    return [(d["a"][i], d["b"][i], d["U"][i], d["V"][i]) for i in range(d["a"].shape[0])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=["efp_primary", "efp_scaling", "efp_scaling_small", "efp_scaling_64", "efp_horizon", "efp_ablation", "efp_hmc_only", "efp_bayesinit", "mfld", "ps_mcmc", "all"],
        default="all",
    )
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

    lam_list = [1.0] if abs(lam_val - 1.0) < 1e-6 else [lam_val, 1.0]

    # 1. Primary Block-EFP (N=32, T=20,000) at both lam=lam_val and lam=n
    if args.part in ("efp_primary", "all"):
        for lam in lam_list:
            tag = f"block_efp_N32_T20k_lam{lam:g}"
            if not (OUT_DIR / f"{tag}.json").exists():
                print(f"\n=== Running {tag} ===", flush=True)
                cfg = BlockEFPConfig(n_particles=32, n_iters=20_000, lam_over_n=lam, seed=0)
                res = run_block_efp(ds, prior10, sigma_metric, cfg, label=tag)
                _save_pro_run(tag, res, ds)
            else:
                print(f"[SKIP] {tag} already complete.", flush=True)

    # 2. Seed-0 Particle Scaling Study: N in {1, 8, 64} at T=20,000 (lam = n; N=32 already done)
    if args.part in ("efp_scaling", "efp_scaling_small", "efp_scaling_64", "all"):
        ns_run = (1, 8) if args.part == "efp_scaling_small" else ((64,) if args.part == "efp_scaling_64" else (1, 8, 64))
        for N in ns_run:
            tag = f"block_efp_N{N}_T20k_lam1"
            if not (OUT_DIR / f"{tag}.json").exists():
                print(f"\n=== Running {tag} ===", flush=True)
                cfg = BlockEFPConfig(n_particles=N, n_iters=20_000, lam_over_n=1.0, seed=0)
                res = run_block_efp(ds, prior10, sigma_metric, cfg, label=tag)
                _save_pro_run(tag, res, ds)
            else:
                print(f"[SKIP] {tag} already complete.", flush=True)

    # 3. Seed-0 T=50,000 Horizon Check (N=32, lam=n)
    if args.part in ("efp_horizon", "all"):
        tag = "block_efp_N32_T50k_lam1"
        if not (OUT_DIR / f"{tag}.json").exists():
            print(f"\n=== Running {tag} ===", flush=True)
            cfg = BlockEFPConfig(n_particles=32, n_iters=50_000, lam_over_n=1.0, seed=0, log_every=5_000)
            res = run_block_efp(ds, prior10, sigma_metric, cfg, label=tag)
            _save_pro_run(tag, res, ds)
        else:
            print(f"[SKIP] {tag} already complete.", flush=True)

    # 4. Seed-0 Ablations: Two-Start Check (Bayes-10 init) & EFP-HMC-Only (no Moves 1--2)
    if args.part in ("efp_ablation", "efp_bayesinit", "all"):
        tag_2s = "block_efp_N32_T20k_lam1_bayesinit"
        if not (OUT_DIR / f"{tag_2s}.json").exists():
            print(f"\n=== Running {tag_2s} (Two-Start Check) ===", flush=True)
            draws = _load_bayes10_draws()
            cfg = BlockEFPConfig(n_particles=32, n_iters=20_000, lam_over_n=1.0, seed=10)
            res = run_block_efp(ds, prior10, sigma_metric, cfg, init_draws=draws, label=tag_2s)
            _save_pro_run(tag_2s, res, ds)
        else:
            print(f"[SKIP] {tag_2s} already complete.", flush=True)

    if args.part in ("efp_ablation", "efp_hmc_only", "all"):
        tag_hmc = "efp_hmc_only_N32_T20k_lam1"
        if not (OUT_DIR / f"{tag_hmc}.json").exists():
            print(f"\n=== Running {tag_hmc} (EFP-HMC-Only Ablation) ===", flush=True)
            cfg = BlockEFPConfig(n_particles=32, n_iters=20_000, lam_over_n=1.0, hmc_only=True, seed=0)
            res = run_block_efp(ds, prior10, sigma_metric, cfg, label=tag_hmc)
            _save_pro_run(tag_hmc, res, ds)
        else:
            print(f"[SKIP] {tag_hmc} already complete.", flush=True)

    # 5. MFLD (N in {8, 32, 64}, T=20,000, h = eps^2 / 2 from Block-EFP N=32)
    if args.part in ("mfld", "all"):
        # Read frozen eps from Block-EFP N=32
        def _get_eps(lam: float) -> float:
            p = OUT_DIR / f"block_efp_N32_T20k_lam{lam:g}.json"
            if p.exists():
                return float(json.loads(p.read_text())["eps_frozen"])
            return 0.25

        for N in (8, 32, 64):
            tag = f"mfld_N{N}_T20k_lam1"
            if not (OUT_DIR / f"{tag}.json").exists():
                eps_ref = _get_eps(1.0)
                print(f"\n=== Running {tag} (eps_hmc={eps_ref:.4f}, h={0.5*eps_ref**2:.4e}) ===", flush=True)
                cfg = MFLDConfig(n_particles=N, n_iters=20_000, lam_over_n=1.0, eps_hmc=eps_ref, seed=0)
                res = run_mfld(ds, prior10, sigma_metric, cfg, label=tag)
                if not res["diverged"]:
                    _save_pro_run(tag, res, ds)
                else:
                    (OUT_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2))
            else:
                print(f"[SKIP] {tag} already complete.", flush=True)

        if abs(lam_val - 1.0) > 1e-6:
            tag = f"mfld_N32_T20k_lam{lam_val:g}"
            if not (OUT_DIR / f"{tag}.json").exists():
                eps_ref = _get_eps(lam_val)
                print(f"\n=== Running {tag} (eps_hmc={eps_ref:.4f}) ===", flush=True)
                cfg = MFLDConfig(n_particles=32, n_iters=20_000, lam_over_n=lam_val, eps_hmc=eps_ref, seed=0)
                res = run_mfld(ds, prior10, sigma_metric, cfg, label=tag)
                if not res["diverged"]:
                    _save_pro_run(tag, res, ds)
                else:
                    (OUT_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2))

    # 6. PS-MCMC-Joint & PS-MCMC-Block (N in {8, 32}, compute-matched budgets)
    if args.part in ("ps_mcmc", "all"):
        # Compute-matched budgets:
        # Block-EFP (20k) does 20k * (4 HMC grad + 0.25 * 6 Grid-IMH) ≈ 20k steps.
        # PS-MCMC-Joint does 4 leapfrog steps * (1 p-pass + 1 grad-pass) = ~2x cost per step -> 10,000 steps matches compute!
        # PS-MCMC-Block does sequential particle HMC (4 lf * full p+grad) + Moves 1--4 -> 8,000 sweeps matches compute!
        for N, T_joint, T_block in [(8, 10_000, 8_000), (32, 10_000, 8_000)]:
            tag_j = f"ps_mcmc_joint_N{N}_T{T_joint // 1000}k_lam1"
            if not (OUT_DIR / f"{tag_j}.json").exists():
                print(f"\n=== Running {tag_j} ===", flush=True)
                cfg_j = PSMCMCJointConfig(n_particles=N, n_iters=T_joint, lam_over_n=1.0, seed=0)
                res_j = run_ps_mcmc_joint(ds, prior10, sigma_metric, cfg_j, label=tag_j)
                _save_pro_run(tag_j, res_j, ds)
            else:
                print(f"[SKIP] {tag_j} already complete.", flush=True)

            tag_b = f"ps_mcmc_block_N{N}_T{T_block // 1000}k_lam1"
            if not (OUT_DIR / f"{tag_b}.json").exists():
                print(f"\n=== Running {tag_b} ===", flush=True)
                cfg_b = PSMCMCBlockConfig(n_particles=N, n_sweeps=T_block, lam_over_n=1.0, seed=0)
                res_b = run_ps_mcmc_block(ds, prior10, sigma_metric, cfg_b, label=tag_b)
                _save_pro_run(tag_b, res_b, ds)
            else:
                print(f"[SKIP] {tag_b} already complete.", flush=True)

        if abs(lam_val - 1.0) > 1e-6:
            tag_b = f"ps_mcmc_block_N32_T8k_lam{lam_val:g}"
            if not (OUT_DIR / f"{tag_b}.json").exists():
                print(f"\n=== Running {tag_b} ===", flush=True)
                cfg_b = PSMCMCBlockConfig(n_particles=32, n_sweeps=8_000, lam_over_n=lam_val, seed=0)
                res_b = run_ps_mcmc_block(ds, prior10, sigma_metric, cfg_b, label=tag_b)
                _save_pro_run(tag_b, res_b, ds)

    print(f"\n=== Seed-0 PrO part={args.part} COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
