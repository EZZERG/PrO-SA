#!/usr/bin/env python3
"""Phase 3A: Certify existing 106th House (bpv=1.0) targets via NRPT-v2 (per-rung M_r^{-1})."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.qz_samplers import NRPTv2Config, run_qz_nrpt_v2


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bpv", type=float, default=1.0)
    parser.add_argument("--targets", type=str, default="alg1_N8,mfld_N8,mfld_N64")
    parser.add_argument("--n-temps", type=int, default=64)
    parser.add_argument("--tau-min", type=float, default=0.35)
    parser.add_argument("--n-leapfrog", type=int, default=5)
    parser.add_argument("--n-warmup-equil", type=int, default=250)
    parser.add_argument("--n-keep", type=int, default=1200)
    parser.add_argument("--n-replicates", type=int, default=4)
    parser.add_argument("--rung-block", type=int, default=16)
    parser.add_argument("--out-subdir", type=str, default="phase3_house_nrpt_cert")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    bpv_tag = "bpv0p04" if abs(args.bpv - 0.04) < 1e-12 else f"bpv{str(args.bpv).replace('.', 'p')}"
    run_dir = RESULTS_ROOT / f"house_{bpv_tag}"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber="house", seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=args.bpv)
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    summary_path = out_dir / "house_nrpt_summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "chamber": "house",
        "bpv": args.bpv,
        "tau_min": args.tau_min,
        "n_temps": args.n_temps,
        "targets": {},
    }

    for slug in [s.strip() for s in args.targets.split(",") if s.strip()]:
        jp = out_dir / f"{slug}_nrpt.json"
        npzp = out_dir / f"{slug}_nrpt.npz"
        if jp.exists() and npzp.exists():
            meta = json.loads(jp.read_text(encoding="utf-8"))
            summary["targets"][slug] = meta
            print(f"[Cached house/{slug}] gap={meta['gap_plugin']:.3e} (split={meta['gap_split_prod']:.3e}) NLL={meta['nll']:.5f}", flush=True)
            continue

        npz = np.load(run_dir / f"{slug}.npz")
        log_z_obs = npz["log_z_bar_obs"] if "log_z_bar_obs" in npz else npz["log_z_obs"]
        print(f"\n==================== PHASE 3A HOUSE NRPT-v2: house_{bpv_tag} / {slug} ====================", flush=True)
        cfg = NRPTv2Config(
            n_replicates=args.n_replicates,
            n_temps=args.n_temps,
            tau_min=args.tau_min,
            n_leapfrog=args.n_leapfrog,
            n_adapt_rounds=3,
            n_adapt_steps_per_round=150,
            n_warmup_equil=args.n_warmup_equil,
            n_keep=args.n_keep,
            rung_block=args.rung_block,
            item_prec=args.bpv,
            chunk_size=100,
            seed=args.seed,
        )
        res = run_qz_nrpt_v2(
            ds, log_z_obs, config=cfg, init_draws_pool=ideal_pool,
            ref_nll_ideal1d=ref_nll, label=f"House-NRPT-v2 ({slug})",
        )
        np.savez(
            npzp,
            mu_hat=res["mu_hat"],
            log_mu_hat=res["log_mu_hat"],
            pi_hat_test=res["pi_hat_test"],
            log_pi_yea_test=res["log_pi_yea_test"],
            log_pi_nay_test=res["log_pi_nay_test"],
            log_p_true_test=res["log_p_true_test"],
        )
        meta = _strip_arrays(res)
        jp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary["targets"][slug] = meta
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nPhase 3A complete! Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
