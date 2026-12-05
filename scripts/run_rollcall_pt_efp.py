#!/usr/bin/env python3
"""Run Adaptive-Ladder DEO-NRPT-GHMC (`PT-EFP`) or Plain `EFP-GHMC` on 106th Congress
roll-call data, score direct-cloud + snapshot predictions, and optionally certify exported
`z_bar` under the EXACT same gold-standard `Block-NRPT` certifier as `Block-EFP`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.block_gibbs import BlockNRPTConfig, run_qz_block_nrpt
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff
from pro_efp.rollcall.pt_efp import (
    RollcallEFPGHMCConfig,
    RollcallPTEFPConfig,
    bregman_d_l,
    build_rollcall_diag_precond,
    run_rollcall_efp_ghmc,
    run_rollcall_pt_efp_ghmc,
)


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def _compute_floored_gap(log_mu: np.ndarray, log_z: np.ndarray, z_floor: float) -> float:
    lz_eff = np.maximum(log_z, math.log(z_floor)) if z_floor > 0.0 else log_z
    dl = log_mu - lz_eff
    return float(np.mean(np.expm1(dl) - dl))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    parser.add_argument("--mode", type=str, default="pt_efp", choices=["pt_efp", "efp_ghmc"])
    parser.add_argument("--N", type=int, default=1)
    parser.add_argument("--R", type=int, default=96)
    parser.add_argument("--tau-min", type=float, default=0.0)
    parser.add_argument("--T", type=int, default=20_000)
    parser.add_argument("--l-lf", type=int, default=5)
    parser.add_argument("--n-inner", type=int, default=2)
    parser.add_argument("--gamma-mom", type=float, default=0.0)
    parser.add_argument("--step-jitter", type=float, default=0.15)
    parser.add_argument("--gain-c", type=float, default=2.0)
    parser.add_argument("--gain-beta", type=float, default=1.0)
    parser.add_argument("--gain-b", type=float, default=500.0)
    parser.add_argument("--z-floor", type=float, default=1e-3)
    parser.add_argument("--init-mode", type=str, default="prior", choices=["prior", "bayes"])
    parser.add_argument("--no-adapt-ladder", action="store_true")
    parser.add_argument("--no-adapt-sigma", action="store_true")
    parser.add_argument("--ladder-block", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--slug-suffix", type=str, default="")
    parser.add_argument("--out-subdir", type=str, default="pt_efp_ghmc")
    parser.add_argument("--certify", action="store_true")
    parser.add_argument("--nrpt-temps", type=int, default=44)
    parser.add_argument("--nrpt-tau-min", type=float, default=0.30)
    parser.add_argument("--nrpt-keep", type=int, default=3_000)
    parser.add_argument("--nrpt-rung-block", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = RESULTS_ROOT / f"{args.chamber}_bpv1p0"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=args.chamber, seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=1.0)
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    beta_tag = f"c{args.gain_c:g}_b{args.gain_beta:g}".replace(".", "p")
    if args.mode == "pt_efp":
        slug = (
            f"pt_efp_ghmc_N{args.N}_R{args.R}_T{args.T // 1000}k_ni{args.n_inner}_L{args.l_lf}_"
            f"{beta_tag}_{args.init_mode}{args.slug_suffix}"
        )
    else:
        slug = (
            f"efp_ghmc_N{args.N}_T{args.T // 1000}k_ni{args.n_inner}_L{args.l_lf}_"
            f"{beta_tag}_{args.init_mode}{args.slug_suffix}"
        )
    npz_p = out_dir / f"{slug}.npz"
    meta_p = out_dir / f"{slug}_meta.json"
    summary_p = out_dir / f"{slug}_full_summary.json"

    if npz_p.exists() and meta_p.exists():
        print(f"[Cached {args.chamber}/{slug}] Loading from {npz_p}", flush=True)
        d = np.load(npz_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        print(f"\n==================== {args.mode.upper()}: {args.chamber} / {slug} ====================", flush=True)
        d_precond = build_rollcall_diag_precond(ds, ref_draws=ideal_pool, item_prec=1.0, seed=args.seed)
        if args.mode == "pt_efp":
            cfg = RollcallPTEFPConfig(
                n_cold=args.N,
                n_rungs=args.R,
                tau_min=args.tau_min,
                n_iters=args.T,
                l_lf=args.l_lf,
                n_inner=args.n_inner,
                gamma_mom=args.gamma_mom,
                step_jitter=args.step_jitter,
                adapt_ladder=not args.no_adapt_ladder,
                adapt_sigma=not args.no_adapt_sigma,
                z_floor=args.z_floor,
                gain_c=args.gain_c,
                gain_beta=args.gain_beta,
                gain_b=args.gain_b,
                init_mode=args.init_mode,
                ladder_block=args.ladder_block,
                chunk_size=args.chunk_size,
                log_every=max(args.chunk_size, args.T // 10),
                seed=args.seed,
            )
            res = run_rollcall_pt_efp_ghmc(ds, d_precond, bayes_init_draws=ideal_pool, config=cfg)
        else:
            cfg = RollcallEFPGHMCConfig(
                n_particles=args.N,
                n_iters=args.T,
                l_lf=args.l_lf,
                n_inner=args.n_inner,
                gamma_mom=args.gamma_mom,
                step_jitter=args.step_jitter,
                adapt_sigma=not args.no_adapt_sigma,
                z_floor=args.z_floor,
                gain_c=args.gain_c,
                gain_beta=args.gain_beta,
                gain_b=args.gain_b,
                init_mode=args.init_mode,
                chunk_size=args.chunk_size,
                log_every=max(args.chunk_size, args.T // 10),
                seed=args.seed,
            )
            res = run_rollcall_efp_ghmc(ds, d_precond, bayes_init_draws=ideal_pool, config=cfg)

        np.savez(
            npz_p,
            z_bar_obs=res["z_bar_obs"],
            log_z_bar_obs=res["log_z_bar_obs"],
            z_final_obs=res["z_final_obs"],
            log_z_final_obs=res["log_z_final_obs"],
            bank_pi_hat_test=res["bank_pi_hat_test"],
            bank_log_pi_yea_test=res["bank_log_pi_yea_test"],
            bank_log_pi_nay_test=res["bank_log_pi_nay_test"],
            bank_log_p_true_test=res["bank_log_p_true_test"],
            snap_pi_hat_test=res["snap_pi_hat_test"],
            snap_log_pi_yea_test=res["snap_log_pi_yea_test"],
            snap_log_pi_nay_test=res["snap_log_pi_nay_test"],
            snap_log_p_true_test=res["snap_log_p_true_test"],
            final_bank=res["final_bank"],
        )
        meta = _strip_arrays(res)
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        d = np.load(npz_p)

    # Compare z_bar against Senate Block-EFP N=64 reference if present
    ref_npz = run_dir / "block_efp_push" / "block_efp_N64_T20k_blk2_L8.npz"
    ref_dist: Dict[str, float] = {}
    if ref_npz.exists():
        z_ref = np.load(ref_npz)["z_bar_obs"]
        z_bar = d["z_bar_obs"]
        ref_dist = {
            "rms_vs_block_efp_N64": float(np.sqrt(np.mean((z_bar - z_ref) ** 2))),
            "d_l_ref_to_z": bregman_d_l(z_ref, z_bar),
            "d_l_z_to_ref": bregman_d_l(z_bar, z_ref),
        }

    bm = compute_test_metrics(
        ds.test_y, d["bank_pi_hat_test"], d["bank_log_pi_yea_test"],
        d["bank_log_pi_nay_test"], d["bank_log_p_true_test"], n_bins=20,
    )
    b_boot = paired_bootstrap_nll_diff(bm["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
    bm.pop("nll_vec", None)

    sm = compute_test_metrics(
        ds.test_y, d["snap_pi_hat_test"], d["snap_log_pi_yea_test"],
        d["snap_log_pi_nay_test"], d["snap_log_p_true_test"], n_bins=20,
    )
    s_boot = paired_bootstrap_nll_diff(sm["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
    sm.pop("nll_vec", None)

    ref_str = (
        f" | rms_vs_z*={ref_dist['rms_vs_block_efp_N64']:.5f} DL={ref_dist['d_l_ref_to_z']:.2e}"
        if ref_dist
        else ""
    )
    print(
        f"[{slug} CLOUD] last-1/3 NLL={bm['nll']:.5f} ({b_boot['diff']:+.5f}±{b_boot['se']:.5f}, {b_boot['z_score']:+.1f}σ) "
        f"Brier={bm['brier']:.5f} ECE={bm['ece']:.5f} acc={bm['test_acc']:.4f} | snap NLL={sm['nll']:.5f} "
        f"| drift={meta.get('drift_DL', float('nan')):.2e}{ref_str}",
        flush=True,
    )

    summary: Dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
    summary.update({
        "chamber": args.chamber,
        "slug": slug,
        "pt_meta": meta,
        "ref_dist": ref_dist,
        "cloud_last_third": {**bm, "bootstrap_vs_ideal1d": b_boot},
        "cloud_final_snapshot": {**sm, "bootstrap_vs_ideal1d": s_boot},
    })
    summary.setdefault("frozen_Qz", {})
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.certify:
        return

    log_z = d["log_z_bar_obs"]
    cert_json = out_dir / f"{slug}_z_bar_block_nrpt.json"
    cert_npz = out_dir / f"{slug}_z_bar_block_nrpt.npz"
    if cert_json.exists():
        print(f"[Cached Block-NRPT] {cert_json}", flush=True)
        nr = json.loads(cert_json.read_text(encoding="utf-8"))
    else:
        print(f"\n--- Block-NRPT on {args.chamber}/{slug} [z_bar] (z_floor={args.z_floor}) ---", flush=True)
        cfg_nr = BlockNRPTConfig(
            n_replicates=4,
            n_temps=args.nrpt_temps,
            tau_min=args.nrpt_tau_min,
            n_adapt_rounds=3,
            n_adapt_steps_per_round=120,
            n_warmup_equil=200,
            n_keep=args.nrpt_keep,
            item_prec=1.0,
            lam_scale=1.0,
            z_floor=args.z_floor,
            rung_block=args.nrpt_rung_block,
            seed=args.seed + 50,
        )
        res_nr = run_qz_block_nrpt(
            ds, log_z, config=cfg_nr, init_draws_pool=ideal_pool,
            ref_nll_ideal1d=ref_nll, label=f"Block-NRPT ({slug}/z_bar)",
        )
        res_nr["gap_floored"] = _compute_floored_gap(res_nr["log_mu_hat"], log_z, args.z_floor)
        print(f"    floored gap (z_floor={args.z_floor:.0e}) = {res_nr['gap_floored']:.3e}", flush=True)
        np.savez(
            cert_npz,
            mu_hat=res_nr["mu_hat"],
            log_mu_hat=res_nr["log_mu_hat"],
            pi_hat_test=res_nr["pi_hat_test"],
            log_pi_yea_test=res_nr["log_pi_yea_test"],
            log_pi_nay_test=res_nr["log_pi_nay_test"],
            log_p_true_test=res_nr["log_p_true_test"],
        )
        nr = _strip_arrays(res_nr)
        cert_json.write_text(json.dumps(nr, indent=2), encoding="utf-8")

    summary["frozen_Qz"].setdefault("z_bar", {})["block_nrpt"] = nr
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone! Saved full summary to {summary_p}", flush=True)


if __name__ == "__main__":
    main()
