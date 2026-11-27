#!/usr/bin/env python3
"""Phase 1b: Stabilized Frozen-Q_z Certification Shootout (above the tau=0.045 spin-glass transition).

Tests our improved recipes on 106th Senate (bpv=1.0) for alg1_N8 and mfld_N64:
  1. Tempered SMC (tau: 0.30 -> 1.0, P=256, n_hmc=8, L=6, DE-hop)
  2. NRPT-v2 (tau0 = 0.30, R=48, L=8, per-rung adapted M_r^{-1}, n_keep=3000)
  3. GHMC + MEADS (polished to acc=0.90, K=32, n_keep=8000, both diag and +DE)
  4. MCLMC (fixed bug, K=8, n_keep=4000)
  5. Window-Adapted NUTS (K=16, n_keep=1500)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.qz_samplers import (
    NRPTv2Config,
    TemperedSMCConfig,
    pack_theta,
    run_qz_ghmc_meads,
    run_qz_mclmc,
    run_qz_nrpt_v2,
    run_qz_nuts,
    run_qz_tempered_smc,
)


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    parser.add_argument("--bpv", type=float, default=1.0)
    parser.add_argument("--targets", type=str, default="alg1_N8,mfld_N64")
    parser.add_argument("--out-subdir", type=str, default="phase1b_stabilized_qz")
    parser.add_argument("--tau-min", type=float, default=0.30)
    parser.add_argument("--fast-cert-only", action="store_true", help="Run only SMC + NRPT-v2 + polished GHMC+MEADS")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    bpv_tag = "bpv0p04" if abs(args.bpv - 0.04) < 1e-12 else f"bpv{str(args.bpv).replace('.', 'p')}"
    run_dir = RESULTS_ROOT / f"{args.chamber}_{bpv_tag}"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=args.chamber, seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=args.bpv)
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    init32_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=32, offset=50))
    init16_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=16, offset=120))
    init8_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=90))

    summary_path = out_dir / "phase1b_summary.json"
    summary: Dict[str, Any] = {"chamber": args.chamber, "bpv": args.bpv, "tau_min": args.tau_min, "targets": {}}

    for slug in [s.strip() for s in args.targets.split(",") if s.strip()]:
        npz = np.load(run_dir / f"{slug}.npz")
        log_z_obs = npz["log_z_bar_obs"] if "log_z_bar_obs" in npz else npz["log_z_obs"]
        print(f"\n==================== PHASE 1B STABILIZED Q_z: {args.chamber} {bpv_tag} / {slug} ====================", flush=True)
        t_dir = out_dir / slug
        t_dir.mkdir(parents=True, exist_ok=True)
        tout: Dict[str, Any] = {}

        def _save(name: str, res: Dict[str, Any]) -> None:
            tout[name] = _strip_arrays(res)
            np.savez(
                t_dir / f"{name}.npz",
                mu_hat=res["mu_hat"],
                log_mu_hat=res["log_mu_hat"],
                pi_hat_test=res["pi_hat_test"],
                log_pi_yea_test=res["log_pi_yea_test"],
                log_pi_nay_test=res["log_pi_nay_test"],
                log_p_true_test=res["log_p_true_test"],
            )
            (t_dir / f"{name}.json").write_text(json.dumps(tout[name], indent=2), encoding="utf-8")

        def _load_if_cached(name: str):
            jp = t_dir / f"{name}.json"
            npzp = t_dir / f"{name}.npz"
            if jp.exists() and npzp.exists():
                meta = json.loads(jp.read_text(encoding="utf-8"))
                d = np.load(npzp)
                meta["log_mu_hat"] = d["log_mu_hat"]
                meta["pi_hat_test"] = d["pi_hat_test"]
                tout[name] = _strip_arrays(meta)
                print(f"[Cached {slug}/{name}] NLL={meta['nll']:.5f} gap={meta['gap_plugin']:.3e} (split={meta['gap_split_prod']:.3e})", flush=True)
                return meta
            return None

        # 1. Warm-basin Tempered SMC (tau_min=0.30 -> 1.0, strong rejuvenation n_hmc=8, L=6)
        res_smc = _load_if_cached("smc_warm")
        if res_smc is None:
            smc_cfg = TemperedSMCConfig(
                n_replicates=4,
                n_particles=256 if args.chamber == "senate" else 128,
                tau_min=args.tau_min,
                equil_steps_tau_min=48,
                ess_target_frac=0.75,
                n_hmc_steps=8,
                n_leapfrog=6,
                use_de_hop=True,
                item_prec=args.bpv,
                seed=args.seed,
            )
            res_smc = run_qz_tempered_smc(
                ds, log_z_obs, config=smc_cfg, init_draws_pool=ideal_pool,
                ref_nll_ideal1d=ref_nll, label=f"SMC-warm(tau0={args.tau_min}) {slug}",
            )
            _save("smc_warm", res_smc)

        # 2. Upgraded NRPT-v2 (tau_min=0.30 -> 1.0, R=48 rungs, L=8, per-rung adapted M_r^{-1})
        res_nrpt = _load_if_cached("nrpt_v2_warm")
        if res_nrpt is None:
            smc_taus = np.asarray(res_smc["tau_schedule_rep0"], dtype=np.float64)
            nrpt_cfg = NRPTv2Config(
                n_replicates=4,
                n_temps=48 if args.chamber == "senate" else 64,
                tau_min=args.tau_min,
                n_leapfrog=8,
                n_adapt_rounds=3,
                n_adapt_steps_per_round=200,
                n_warmup_equil=300,
                n_keep=3_000 if args.chamber == "senate" else 1_500,
                item_prec=args.bpv,
                seed=args.seed,
            )
            res_nrpt = run_qz_nrpt_v2(
                ds, log_z_obs, config=nrpt_cfg, initial_taus=smc_taus, init_draws_pool=ideal_pool,
                ref_nll_ideal1d=ref_nll, label=f"NRPT-v2(tau0={args.tau_min}) {slug}",
            )
            _save("nrpt_v2_warm", res_nrpt)

        # Direct SMC vs NRPT agreement!
        dl_sn = float(np.mean(np.expm1(res_smc["log_mu_hat"] - res_nrpt["log_mu_hat"]) - (res_smc["log_mu_hat"] - res_nrpt["log_mu_hat"])))
        rms_pi = float(np.sqrt(np.mean((res_smc["pi_hat_test"] - res_nrpt["pi_hat_test"]) ** 2)))
        print(
            f"[Agreement {slug}] SMC-warm vs NRPT-v2: "
            f"NLL {res_smc['nll']:.5f} vs {res_nrpt['nll']:.5f} | "
            f"gap {res_smc['gap_plugin']:.3e} vs {res_nrpt['gap_plugin']:.3e} (split {res_smc['gap_split_prod']:.3e} vs {res_nrpt['gap_split_prod']:.3e}) | "
            f"D_L(mu_smc, mu_nrpt)={dl_sn:.3e} | RMS(pi_test)={rms_pi:.4f}",
            flush=True,
        )
        tout["smc_vs_nrpt_agreement"] = {"dl_mu": dl_sn, "rms_pi_diff": rms_pi}

        # 3. GHMC + MEADS polished aggressively to acc=0.88 (fixes acc=0.999 conservatism!)
        res_ghmc_pol = run_qz_ghmc_meads(
            ds, log_z_obs, init32_ideal, item_prec=args.bpv,
            n_warmup=1_500, n_keep=8_000, thin=2, polish_accept_target=0.88, polish_steps=600,
            use_de_hop=False, ref_nll_ideal1d=ref_nll, label=f"GHMC+MEADS-pol88 {slug}", seed=args.seed,
        )
        _save("ghmc_meads_pol88", res_ghmc_pol)

        if not args.fast_cert_only:
            # 4. GHMC + MEADS polished + DE mode-hopping
            res_ghmc_de = run_qz_ghmc_meads(
                ds, log_z_obs, init32_ideal, item_prec=args.bpv,
                n_warmup=1_500, n_keep=8_000, thin=2, polish_accept_target=0.88, polish_steps=600,
                use_de_hop=True, de_every=25, ref_nll_ideal1d=ref_nll, label=f"GHMC+MEADS-pol88+DE {slug}", seed=args.seed + 1,
            )
            _save("ghmc_meads_pol88_de", res_ghmc_de)

            # 5. MCLMC (fixed)
            res_mclmc = run_qz_mclmc(
                ds, log_z_obs, init8_ideal, item_prec=args.bpv,
                n_warmup=2_000, n_keep=4_000, thin=2,
                ref_nll_ideal1d=ref_nll, label=f"MCLMC {slug}", seed=args.seed,
            )
            _save("mclmc", res_mclmc)

            # 6. Window-Adapted NUTS (K=16 chains, n_keep=1000)
            res_nuts16 = run_qz_nuts(
                ds, log_z_obs, init16_ideal, item_prec=args.bpv,
                n_warmup=500, n_keep=1_000, max_num_doublings=7,
                ref_nll_ideal1d=ref_nll, label=f"NUTS-K16 {slug}", seed=args.seed,
            )
            _save("nuts_K16", res_nuts16)

        summary["targets"][slug] = tout
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nPhase 1b complete! Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
