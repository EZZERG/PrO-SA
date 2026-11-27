#!/usr/bin/env python3
"""Phase 2 & 3 PrO-EFP Kernel Shootout Runner (Senate & House, bpv=1.0, lambda=n).

Runs configurable PrO-EFP kernels (ghmc_meads r_in=2, hmc_adapted, pcn, inf_mala, pmala)
at N in {8, 64} and T in {20k, 100k}, caches every run incrementally to disk, scores both
direct particle-cloud predictions (last-third AND final snapshot) and certified frozen-Q_z
gap & predictions using the Phase 1 winning evaluator (Tempered SMC and/or NRPT-v2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import (
    run_or_load_pscl_ideal,
    select_distinct_ideal1d_draws,
)
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.efp_kernels import EFPKernelConfig, run_efp_kernel
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff
from pro_efp.rollcall.qz_samplers import (
    NRPTv2Config,
    TemperedSMCConfig,
    run_qz_nrpt_v2,
    run_qz_tempered_smc,
)


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def _parse_specs(spec_str: str) -> List[Tuple[str, int, int, int]]:
    """Parse specs like 'ghmc_meads:8:20000:2,ghmc_meads:64:20000:2,ghmc_meads:8:100000:2'."""
    out = []
    for tok in spec_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        kern = parts[0]
        N = int(parts[1])
        T = int(parts[2])
        r_in = int(parts[3]) if len(parts) > 3 else (1 if kern == "hmc_adapted" else (4 if kern == "pcn" else 2))
        out.append((kern, N, T, r_in))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    parser.add_argument("--bpv", type=float, default=1.0)
    parser.add_argument(
        "--specs",
        type=str,
        default=(
            "ghmc_meads:8:20000:2,ghmc_meads:64:20000:2,ghmc_meads:8:100000:2,"
            "hmc_adapted:8:20000:1,hmc_adapted:64:20000:1,hmc_adapted:8:100000:1,"
            "inf_mala:8:20000:2,inf_mala:64:20000:2,"
            "pmala:8:20000:2,pmala:64:20000:2,"
            "pcn:8:20000:4,pcn:64:20000:4"
        ),
    )
    parser.add_argument("--out-subdir", type=str, default="phase2_efp_shootout")
    parser.add_argument("--certifier", type=str, default="smc_and_nrpt", choices=["none", "smc", "nrpt", "smc_and_nrpt"])
    parser.add_argument("--smc-particles", type=int, default=256)
    parser.add_argument("--nrpt-temps", type=int, default=64)
    parser.add_argument("--nrpt-tau-min", type=float, default=0.30)
    parser.add_argument("--nrpt-leapfrog", type=int, default=6)
    parser.add_argument("--nrpt-adapt-steps", type=int, default=200)
    parser.add_argument("--nrpt-warmup-equil", type=int, default=300)
    parser.add_argument("--nrpt-keep", type=int, default=2_500)
    parser.add_argument("--nrpt-rung-block", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    bpv_tag = "bpv0p04" if abs(args.bpv - 0.04) < 1e-12 else f"bpv{str(args.bpv).replace('.', 'p')}"
    run_dir = RESULTS_ROOT / f"{args.chamber}_{bpv_tag}"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=args.chamber, seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=args.bpv)
    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    # Reference MFLD N=64 z for direct dual-coordinate distance tracking
    mfld64_npz = np.load(run_dir / "mfld_N64.npz")
    log_z_mfld64 = mfld64_npz["log_z_obs"]

    specs = _parse_specs(args.specs)
    summary_path = out_dir / "phase2_summary.json"
    if summary_path.exists() and not args.force:
        all_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        all_summary = {"chamber": args.chamber, "bpv": args.bpv, "runs": {}}

    for kern, N, T, r_in in specs:
        slug = f"{kern}_N{N}_T{T//1000}k_r{r_in}"
        print(f"\n==================== PHASE 2/3 EFP: {args.chamber} {bpv_tag} / {slug} ====================", flush=True)
        npz_path = out_dir / f"{slug}.npz"
        meta_path = out_dir / f"{slug}_meta.json"

        if npz_path.exists() and meta_path.exists() and not args.force:
            print(f"[{slug}] Loading cached EFP run from {npz_path}", flush=True)
            d_npz = np.load(npz_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            log_z_bar_obs = d_npz["log_z_bar_obs"]
            bank_pi = d_npz["bank_pi_hat_test"]
            bank_lpy = d_npz["bank_log_pi_yea_test"]
            bank_lpn = d_npz["bank_log_pi_nay_test"]
            bank_lpt = d_npz["bank_log_p_true_test"]
            snap_pi = d_npz["snap_pi_hat_test"]
            snap_lpy = d_npz["snap_log_pi_yea_test"]
            snap_lpn = d_npz["snap_log_pi_nay_test"]
            snap_lpt = d_npz["snap_log_p_true_test"]
        else:
            init_draws = select_distinct_ideal1d_draws(ideal1d, n_draws=N, offset=0)
            cfg = EFPKernelConfig(
                kernel=kern,
                n_particles=N,
                n_iters=T,
                r_in=r_in,
                n_leapfrog=10,
                adapt_iters=min(2_000, T // 4),
                item_prec=args.bpv,
                lam_scale=1.0,
                chunk_size=100,
                log_every=max(2_000, T // 10),
                particle_block=16 if args.chamber == "house" else min(N, 32),
                seed=args.seed,
            )
            res = run_efp_kernel(ds, init_draws, m_inv, config=cfg)
            np.savez(
                npz_path,
                z_bar_obs=res["z_bar_obs"],
                log_z_bar_obs=res["log_z_bar_obs"],
                z_final_obs=res["z_final_obs"],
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
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            log_z_bar_obs = res["log_z_bar_obs"]
            bank_pi, bank_lpy, bank_lpn, bank_lpt = (
                res["bank_pi_hat_test"], res["bank_log_pi_yea_test"],
                res["bank_log_pi_nay_test"], res["bank_log_p_true_test"],
            )
            snap_pi, snap_lpy, snap_lpn, snap_lpt = (
                res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                res["snap_log_pi_nay_test"], res["snap_log_p_true_test"],
            )

        # Evaluate direct particle-cloud predictions (last third AND final snapshot)
        bm = compute_test_metrics(ds.test_y, bank_pi, bank_lpy, bank_lpn, bank_lpt, n_bins=20)
        b_boot = paired_bootstrap_nll_diff(bm["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
        bm.pop("nll_vec", None)

        sm = compute_test_metrics(ds.test_y, snap_pi, snap_lpy, snap_lpn, snap_lpt, n_bins=20)
        s_boot = paired_bootstrap_nll_diff(sm["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
        sm.pop("nll_vec", None)

        dl_vs_mfld64 = float(np.mean(np.expm1(log_z_bar_obs - log_z_mfld64) - (log_z_bar_obs - log_z_mfld64)))
        print(
            f"[{slug} CLOUD] last-1/3 NLL={bm['nll']:.5f} ({b_boot['diff']:+.5f}±{b_boot['se']:.5f}, {b_boot['z_score']:+.1f}σ) "
            f"Brier={bm['brier']:.5f} ECE={bm['ece']:.5f} | snap NLL={sm['nll']:.5f} | D_L(z, mfld64)={dl_vs_mfld64:.3e}",
            flush=True,
        )

        entry = all_summary["runs"].get(slug, {})
        entry.update({
            "slug": slug,
            "efp_meta": meta,
            "dl_vs_mfld64": dl_vs_mfld64,
            "cloud_last_third": {**bm, "bootstrap_vs_ideal1d": b_boot},
            "cloud_final_snapshot": {**sm, "bootstrap_vs_ideal1d": s_boot},
        })

        # Certified frozen-Q_z evaluation (cached per certifier!)
        smc_taus_for_nrpt = None
        if args.certifier in ("smc", "smc_and_nrpt"):
            smc_json = out_dir / f"{slug}_cert_smc.json"
            if smc_json.exists() and not args.force:
                smc_res = json.loads(smc_json.read_text(encoding="utf-8"))
                print(f"[{slug}] Loaded cached SMC cert: gap={smc_res['gap_plugin']:.3e} NLL={smc_res['nll']:.5f}", flush=True)
            else:
                smc_cfg = TemperedSMCConfig(
                    n_replicates=4,
                    n_particles=args.smc_particles,
                    tau_min=0.30,
                    equil_steps_tau_min=48,
                    ess_target_frac=0.75,
                    n_hmc_steps=8,
                    n_leapfrog=6,
                    use_de_hop=True,
                    item_prec=args.bpv,
                    seed=args.seed,
                )
                smc_full = run_qz_tempered_smc(
                    ds, log_z_bar_obs, config=smc_cfg, init_draws_pool=ideal_pool,
                    ref_nll_ideal1d=ref_nll, label=f"SMC-cert ({slug})",
                )
                np.savez(
                    out_dir / f"{slug}_cert_smc.npz",
                    mu_hat=smc_full["mu_hat"],
                    log_mu_hat=smc_full["log_mu_hat"],
                    pi_hat_test=smc_full["pi_hat_test"],
                    log_pi_yea_test=smc_full["log_pi_yea_test"],
                    log_pi_nay_test=smc_full["log_pi_nay_test"],
                    log_p_true_test=smc_full["log_p_true_test"],
                )
                smc_res = _strip_arrays(smc_full)
                smc_json.write_text(json.dumps(smc_res, indent=2), encoding="utf-8")
            entry["cert_smc"] = smc_res
            smc_taus_for_nrpt = np.asarray(smc_res["tau_schedule_rep0"], dtype=np.float64)

        if args.certifier in ("nrpt", "smc_and_nrpt"):
            nrpt_json = out_dir / f"{slug}_cert_nrpt.json"
            if nrpt_json.exists() and not args.force:
                nrpt_res = json.loads(nrpt_json.read_text(encoding="utf-8"))
                print(f"[{slug}] Loaded cached NRPT cert: gap={nrpt_res['gap_plugin']:.3e} NLL={nrpt_res['nll']:.5f}", flush=True)
            else:
                nrpt_cfg = NRPTv2Config(
                    n_replicates=4,
                    n_temps=args.nrpt_temps,
                    tau_min=args.nrpt_tau_min,
                    n_leapfrog=args.nrpt_leapfrog,
                    n_adapt_rounds=3,
                    n_adapt_steps_per_round=args.nrpt_adapt_steps,
                    n_warmup_equil=args.nrpt_warmup_equil,
                    n_keep=args.nrpt_keep,
                    rung_block=args.nrpt_rung_block,
                    item_prec=args.bpv,
                    seed=args.seed,
                )
                nrpt_full = run_qz_nrpt_v2(
                    ds, log_z_bar_obs, config=nrpt_cfg, initial_taus=smc_taus_for_nrpt,
                    init_draws_pool=ideal_pool, ref_nll_ideal1d=ref_nll, label=f"NRPT-cert ({slug})",
                )
                np.savez(
                    out_dir / f"{slug}_cert_nrpt.npz",
                    mu_hat=nrpt_full["mu_hat"],
                    log_mu_hat=nrpt_full["log_mu_hat"],
                    pi_hat_test=nrpt_full["pi_hat_test"],
                    log_pi_yea_test=nrpt_full["log_pi_yea_test"],
                    log_pi_nay_test=nrpt_full["log_pi_nay_test"],
                    log_p_true_test=nrpt_full["log_p_true_test"],
                )
                nrpt_res = _strip_arrays(nrpt_full)
                nrpt_json.write_text(json.dumps(nrpt_res, indent=2), encoding="utf-8")
            entry["cert_nrpt"] = nrpt_res

        all_summary["runs"][slug] = entry
        summary_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")

    print(f"\nPhase 2/3 complete! Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
