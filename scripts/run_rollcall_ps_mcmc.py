#!/usr/bin/env python3
"""Run kernel-matched PS-MCMC-Block (Particle-in-Gibbs targeting Pi_{n,N}) on 106th Senate
for N in {1, 8, 64}, score direct-cloud + snapshot predictions, and certify exported z_bar
under the EXACT same gold-standard Block-NRPT certifier as Block-EFP.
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
from pro_efp.rollcall.ps_mcmc import (
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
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
    parser.add_argument("--variant", type=str, default="block", choices=["block", "joint"])
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--T", type=int, default=20_000)
    parser.add_argument("--block-every", type=int, default=2)
    parser.add_argument("--hmc-leapfrog", type=int, default=8)
    parser.add_argument("--particle-block", type=int, default=8)
    parser.add_argument("--certify", action="store_true")
    parser.add_argument("--nrpt-temps", type=int, default=44)
    parser.add_argument("--nrpt-tau-min", type=float, default=0.30)
    parser.add_argument("--nrpt-keep", type=int, default=4_000)
    parser.add_argument("--nrpt-rung-block", type=int, default=4)
    parser.add_argument("--z-floor", type=float, default=1e-3)
    parser.add_argument("--out-subdir", type=str, default="ps_mcmc_comparison")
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
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    if args.variant == "joint":
        slug = f"ps_mcmc_joint_N{args.N}_T{args.T // 1000}k_L{args.hmc_leapfrog}"
    else:
        slug = f"ps_mcmc_block_N{args.N}_T{args.T // 1000}k_blk{args.block_every}_L{args.hmc_leapfrog}"
    npz_p = out_dir / f"{slug}.npz"
    meta_p = out_dir / f"{slug}_meta.json"
    summary_p = out_dir / f"{slug}_full_summary.json"

    if npz_p.exists() and meta_p.exists():
        print(f"[Cached {args.chamber}/{slug}] Loading from {npz_p}", flush=True)
        d = np.load(npz_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        print(f"\n==================== PS-MCMC-{args.variant.upper()}: {args.chamber} / {slug} ====================", flush=True)
        if args.variant == "joint":
            cfg = PSMCMCJointConfig(
                n_particles=args.N,
                n_iters=args.T,
                lam_scale=1.0,
                hmc_leapfrog=args.hmc_leapfrog,
                item_prec=1.0,
                particle_block=min(args.N, args.particle_block),
                log_every=max(1_000, args.T // 10),
                seed=args.seed,
            )
            res = run_ps_mcmc_joint(ds, init_N, m_inv, config=cfg)
        else:
            cfg = PSMCMCBlockConfig(
                n_particles=args.N,
                n_sweeps=args.T,
                lam_scale=1.0,
                block_every=args.block_every,
                hmc_leapfrog=args.hmc_leapfrog,
                item_prec=1.0,
                log_every=max(1_000, args.T // 10),
                seed=args.seed,
            )
            res = run_ps_mcmc_block(ds, init_N, m_inv, config=cfg)
        np.savez(
            npz_p,
            z_bar_obs=res["z_bar_obs"],
            log_z_bar_obs=res["log_z_bar_obs"],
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
        "ps_meta": meta,
        "cloud_last_third": {**bm, "bootstrap_vs_ideal1d": b_boot},
        "cloud_final_snapshot": {**sm, "bootstrap_vs_ideal1d": s_boot},
    })
    summary.setdefault("frozen_Qz", {})
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.certify:
        return

    log_z = d["log_z_bar_obs"]
    jp = out_dir / f"{slug}_z_bar_block_nrpt.json"
    npzp = out_dir / f"{slug}_z_bar_block_nrpt.npz"
    if jp.exists() and npzp.exists():
        bmeta = json.loads(jp.read_text(encoding="utf-8"))
        print(f"[Cached {slug}/z_bar Block-NRPT] gap={bmeta['gap_plugin']:.3e} NLL={bmeta['nll']:.5f}", flush=True)
    else:
        print(f"\n--- Block-NRPT on {args.chamber}/{slug} [z_bar] (z_floor={args.z_floor}) ---", flush=True)
        bn_cfg = BlockNRPTConfig(
            n_replicates=4,
            n_temps=args.nrpt_temps,
            tau_min=args.nrpt_tau_min,
            n_adapt_rounds=3,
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
        bn = run_qz_block_nrpt(
            ds, log_z, config=bn_cfg, init_draws_pool=ideal_pool,
            ref_nll_ideal1d=ref_nll, label=f"Block-NRPT ({slug}/z_bar)",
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
        jp.write_text(json.dumps(bmeta, indent=2), encoding="utf-8")
        print(f"    floored gap (z_floor={args.z_floor:.0e}) = {gap_fl:.3e}", flush=True)

    summary["frozen_Qz"]["z_bar"] = {"block_nrpt": bmeta}
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone! Saved full summary to {summary_p}", flush=True)


if __name__ == "__main__":
    main()
