#!/usr/bin/env python3
"""Run Upgraded Block-EFP (Algorithm 1 with Block-Gibbs + HMC, z-floor, lambda-ramp, continuation)
and evaluate ALL frozen-Q_z variants (z_bar, z_short_avg, z_T, z_cont_final, z_cont_avg)
via high-sample Block-NRPT (and optional standalone Block-Gibbs).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.block_gibbs import (
    BlockGibbsQzConfig,
    BlockNRPTConfig,
    run_qz_block_gibbs,
    run_qz_block_nrpt,
)
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.efp_block import BlockEFPConfig, run_block_efp
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def _compute_floored_gap(log_mu: np.ndarray, log_z: np.ndarray, z_floor: float) -> float:
    lz_eff = np.maximum(log_z, math.log(z_floor)) if z_floor > 0.0 else log_z
    dl = log_mu - lz_eff
    return float(np.mean(np.expm1(dl) - dl))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, required=True, choices=["senate", "house"])
    parser.add_argument("--N", type=int, default=8)
    parser.add_argument("--T", type=int, default=20_000)
    parser.add_argument("--T-cont", type=int, default=4_000)
    parser.add_argument("--short-window", type=int, default=2_000)
    parser.add_argument("--block-every", type=int, default=2)
    parser.add_argument("--hmc-leapfrog", type=int, default=8)
    parser.add_argument("--z-floor", type=float, default=1e-3)
    parser.add_argument("--lam-ramp-start", type=float, default=0.30)
    parser.add_argument("--lam-ramp-frac", type=float, default=0.20)
    parser.add_argument("--gain-a", type=float, default=2.0)
    parser.add_argument("--gain-b", type=float, default=500.0)
    parser.add_argument("--gain-power", type=float, default=1.0)
    parser.add_argument("--particle-block", type=int, default=8)
    parser.add_argument("--z-variants", type=str, default="z_bar,z_short_avg,z_final,z_cont_final,z_cont_avg")
    parser.add_argument("--certifier", type=str, default="block_nrpt", choices=["none", "block_nrpt", "block_gibbs", "both"])
    parser.add_argument("--nrpt-temps", type=int, default=44)
    parser.add_argument("--nrpt-tau-min", type=float, default=0.30)
    parser.add_argument("--nrpt-keep", type=int, default=4_000)
    parser.add_argument("--nrpt-adapt-rounds", type=int, default=3)
    parser.add_argument("--nrpt-rung-block", type=int, default=4)
    parser.add_argument("--bg-chains", type=int, default=8)
    parser.add_argument("--bg-warmup", type=int, default=1_000)
    parser.add_argument("--bg-keep", type=int, default=6_000)
    parser.add_argument("--qz-init", type=str, default="ideal", choices=["ideal", "prior"])
    parser.add_argument("--qz-tag", type=str, default="")
    parser.add_argument("--out-subdir", type=str, default="block_efp_push")
    parser.add_argument("--slug-suffix", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = RESULTS_ROOT / f"{args.chamber}_bpv1p0"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=args.chamber, seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=1.0)
    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=args.N, offset=0)
    init_8 = select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=0)
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    slug = f"block_efp_N{args.N}_T{args.T//1000}k_blk{args.block_every}_L{args.hmc_leapfrog}{args.slug_suffix}"
    npz_p = out_dir / f"{slug}.npz"
    meta_p = out_dir / f"{slug}_meta.json"
    summary_p = out_dir / f"{slug}_full_summary.json"

    if npz_p.exists() and meta_p.exists():
        print(f"[Cached {args.chamber}/{slug}] Loading from {npz_p}", flush=True)
        d = np.load(npz_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        print(f"\n==================== BLOCK-EFP: {args.chamber} / {slug} ====================", flush=True)
        cfg = BlockEFPConfig(
            n_particles=args.N,
            n_iters=args.T,
            n_cont_iters=args.T_cont,
            short_avg_window=args.short_window,
            block_every=args.block_every,
            hmc_leapfrog=args.hmc_leapfrog,
            z_floor=args.z_floor,
            lam_ramp_start=args.lam_ramp_start,
            lam_ramp_frac=args.lam_ramp_frac,
            gain_a=args.gain_a,
            gain_b=args.gain_b,
            gain_power=args.gain_power,
            particle_block=min(args.N, args.particle_block),
            log_every=max(2_000, args.T // 10),
            seed=args.seed,
        )
        res = run_block_efp(ds, init_N, m_inv, config=cfg)
        np.savez(
            npz_p,
            z_bar_obs=res["z_bar_obs"],
            log_z_bar_obs=res["log_z_bar_obs"],
            z_short_avg_obs=res["z_short_avg_obs"],
            log_z_short_avg_obs=res["log_z_short_avg_obs"],
            z_final_obs=res["z_final_obs"],
            log_z_final_obs=res["log_z_final_obs"],
            z_cont_final_obs=res["z_cont_final_obs"],
            log_z_cont_final_obs=res["log_z_cont_final_obs"],
            z_cont_avg_obs=res["z_cont_avg_obs"],
            log_z_cont_avg_obs=res["log_z_cont_avg_obs"],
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

    # Score direct particle-cloud predictions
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

    print(
        f"[{slug} CLOUD] last-1/3 NLL={bm['nll']:.5f} ({b_boot['diff']:+.5f}±{b_boot['se']:.5f}, {b_boot['z_score']:+.1f}σ) "
        f"Brier={bm['brier']:.5f} ECE={bm['ece']:.5f} acc={bm['test_acc']:.4f} | snap NLL={sm['nll']:.5f}",
        flush=True,
    )

    summary: Dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
    summary.update({
        "chamber": args.chamber,
        "slug": slug,
        "efp_meta": meta,
        "cloud_last_third": {**bm, "bootstrap_vs_ideal1d": b_boot},
        "cloud_final_snapshot": {**sm, "bootstrap_vs_ideal1d": s_boot},
    })
    summary.setdefault("frozen_Qz", {})
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.certifier == "none":
        return

    variants = [v.strip() for v in args.z_variants.split(",") if v.strip()]
    key_map = {
        "z_bar": "log_z_bar_obs",
        "z_short_avg": "log_z_short_avg_obs",
        "z_final": "log_z_final_obs",
        "z_cont_final": "log_z_cont_final_obs",
        "z_cont_avg": "log_z_cont_avg_obs",
    }

    for vname in variants:
        log_z = d[key_map[vname]]
        vent = summary["frozen_Qz"].get(vname, {})
        qtag = f"_{args.qz_tag}" if args.qz_tag else ""
        nrpt_key = f"block_nrpt{qtag}"
        bg_key = f"block_gibbs{qtag}"

        if args.certifier in ("block_nrpt", "both"):
            jp = out_dir / f"{slug}_{vname}_{nrpt_key}.json"
            npzp = out_dir / f"{slug}_{vname}_{nrpt_key}.npz"
            if jp.exists() and npzp.exists():
                bmeta = json.loads(jp.read_text(encoding="utf-8"))
                print(f"[Cached {slug}/{vname} {nrpt_key}] gap={bmeta['gap_plugin']:.3e} (fl={bmeta.get('gap_floored',0):.3e}) NLL={bmeta['nll']:.5f}", flush=True)
            else:
                print(f"\n--- {nrpt_key} on {args.chamber}/{slug} [{vname}] (z_floor={args.z_floor}, init={args.qz_init}) ---", flush=True)
                bn_cfg = BlockNRPTConfig(
                    n_replicates=4,
                    n_temps=args.nrpt_temps,
                    tau_min=args.nrpt_tau_min,
                    n_adapt_rounds=args.nrpt_adapt_rounds,
                    n_adapt_steps_per_round=120,
                    n_warmup_equil=200,
                    n_keep=args.nrpt_keep,
                    item_prec=1.0,
                    z_floor=args.z_floor,
                    n_grid=512,
                    grid_chunk=64,
                    rung_block=args.nrpt_rung_block,
                    chunk_size=100,
                    seed=args.seed,
                )
                bn_pool = None if args.qz_init == "prior" else ideal_pool
                bn = run_qz_block_nrpt(
                    ds, log_z, config=bn_cfg, init_draws_pool=bn_pool,
                    ref_nll_ideal1d=ref_nll, label=f"Block-NRPT{qtag} ({slug}/{vname})",
                )
                gap_fl = _compute_floored_gap(bn["log_mu_hat"], log_z, args.z_floor)
                np.savez(
                    npzp,
                    mu_hat=bn["mu_hat"], log_mu_hat=bn["log_mu_hat"],
                    pi_hat_test=bn["pi_hat_test"], log_pi_yea_test=bn["log_pi_yea_test"],
                    log_pi_nay_test=bn["log_pi_nay_test"], log_p_true_test=bn["log_p_true_test"],
                )
                bmeta = _strip_arrays(bn)
                bmeta["gap_floored"] = gap_fl
                bmeta["qz_init"] = args.qz_init
                jp.write_text(json.dumps(bmeta, indent=2), encoding="utf-8")
                print(f"    floored gap (z_floor={args.z_floor:.0e}) = {gap_fl:.3e}", flush=True)
            vent[nrpt_key] = bmeta

        if args.certifier in ("block_gibbs", "both"):
            jp = out_dir / f"{slug}_{vname}_{bg_key}.json"
            npzp = out_dir / f"{slug}_{vname}_{bg_key}.npz"
            if jp.exists() and npzp.exists():
                gmeta = json.loads(jp.read_text(encoding="utf-8"))
                print(f"[Cached {slug}/{vname} {bg_key}] gap={gmeta['gap_plugin']:.3e} NLL={gmeta['nll']:.5f}", flush=True)
            else:
                print(f"\n--- {bg_key} on {args.chamber}/{slug} [{vname}] (z_floor={args.z_floor}, K={args.bg_chains}, init={args.qz_init}) ---", flush=True)
                if args.qz_init == "prior":
                    rng_p = np.random.default_rng(70700 + args.seed)
                    init_bg = (
                        rng_p.standard_normal((args.bg_chains, ds.I)),
                        rng_p.standard_normal((args.bg_chains, ds.J)),
                        rng_p.standard_normal((args.bg_chains, ds.J)),
                    )
                else:
                    init_bg = select_distinct_ideal1d_draws(ideal1d, n_draws=args.bg_chains, offset=0)
                bg_cfg = BlockGibbsQzConfig(
                    n_chains=args.bg_chains, n_warmup=args.bg_warmup, n_keep=args.bg_keep, sweeps_per_draw=1,
                    item_prec=1.0, z_floor=args.z_floor, n_grid=512, grid_chunk=64,
                    chunk_size=100, seed=args.seed,
                )
                bg = run_qz_block_gibbs(
                    ds, log_z, init_bg, config=bg_cfg,
                    ref_nll_ideal1d=ref_nll, label=f"Block-Gibbs{qtag} ({slug}/{vname})",
                )
                gap_fl = _compute_floored_gap(bg["log_mu_hat"], log_z, args.z_floor)
                np.savez(
                    npzp,
                    mu_hat=bg["mu_hat"], log_mu_hat=bg["log_mu_hat"],
                    pi_hat_test=bg["pi_hat_test"], log_pi_yea_test=bg["log_pi_yea_test"],
                    log_pi_nay_test=bg["log_pi_nay_test"], log_p_true_test=bg["log_p_true_test"],
                )
                gmeta = _strip_arrays(bg)
                gmeta["gap_floored"] = gap_fl
                gmeta["qz_init"] = args.qz_init
                jp.write_text(json.dumps(gmeta, indent=2), encoding="utf-8")
            vent[bg_key] = gmeta

        summary["frozen_Qz"][vname] = vent
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nDone! Saved full summary to {summary_p}", flush=True)


if __name__ == "__main__":
    main()
