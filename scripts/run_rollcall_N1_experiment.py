#!/usr/bin/env python3
"""N=1 Experiment: PrO-EFP (best setup: hmc_adapted) vs Vanilla MFLD (N=1).

Tests:
  1. Direct trajectory-averaged & final-snapshot predictions at N=1.
  2. Whether frozen Q_z sampling becomes unimodal / easier at N=1 — evaluated via
     BOTH single-temperature Cold HMC (K=8) AND certified NRPT-v2.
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
from pro_efp.rollcall.efp_kernels import EFPKernelConfig, run_efp_kernel
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff
from pro_efp.rollcall.qz_samplers import NRPTv2Config, run_qz_nrpt_v2
from pro_efp.rollcall.solvers import (
    FreshChainConfig,
    MFLDConfig,
    run_fresh_chains_eval,
    run_mfld,
)


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, dict) and any(isinstance(vv, np.ndarray) for vv in v.values()):
            continue
        out[k] = v
    return out


def _score_preds(ds, ref_nll, pi, lpy, lpn, lpt) -> Dict[str, Any]:
    m = compute_test_metrics(ds.test_y, pi, lpy, lpn, lpt, n_bins=20)
    boot = paired_bootstrap_nll_diff(m["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
    m.pop("nll_vec", None)
    m.pop("bins", None)
    m["bootstrap_vs_ideal1d"] = boot
    return m


def run_chamber(chamber: str, seed: int = 0) -> None:
    run_dir = RESULTS_ROOT / f"{chamber}_bpv1p0"
    out_dir = run_dir / "n1_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=chamber, seed=seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=1.0)
    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    init_1 = select_distinct_ideal1d_draws(ideal1d, n_draws=1, offset=0)
    init_8 = select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=0)
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    base_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    eps_alg1_ref = float(base_summary["alg1_diag"]["eps_frozen"])

    T_efp = 100_000 if chamber == "senate" else 20_000
    T_mfld = 20_000

    summary_path = out_dir / "n1_summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "chamber": chamber,
        "bpv": 1.0,
        "T_efp": T_efp,
        "T_mfld": T_mfld,
        "methods": {},
    }

    # =========================================================================
    # 1. PrO-EFP (N=1, best setup: hmc_adapted)
    # =========================================================================
    efp_slug = f"efp_hmc_adapted_N1_T{T_efp//1000}k"
    efp_npz = out_dir / f"{efp_slug}.npz"
    efp_meta_p = out_dir / f"{efp_slug}_meta.json"
    if efp_npz.exists() and efp_meta_p.exists():
        print(f"[{chamber}] Loading cached {efp_slug}", flush=True)
        d_efp = np.load(efp_npz)
        efp_meta = json.loads(efp_meta_p.read_text(encoding="utf-8"))
    else:
        print(f"\n==================== {chamber.upper()} N=1 PrO-EFP ({efp_slug}) ====================", flush=True)
        cfg_efp = EFPKernelConfig(
            kernel="hmc_adapted",
            n_particles=1,
            n_iters=T_efp,
            r_in=1,
            n_leapfrog=10,
            adapt_iters=min(2_000, T_efp // 4),
            item_prec=1.0,
            lam_scale=1.0,
            chunk_size=100,
            log_every=max(2_000, T_efp // 10),
            particle_block=1,
            seed=seed,
        )
        res_efp = run_efp_kernel(ds, init_1, m_inv, config=cfg_efp)
        np.savez(
            efp_npz,
            z_bar_obs=res_efp["z_bar_obs"],
            log_z_bar_obs=res_efp["log_z_bar_obs"],
            z_final_obs=res_efp["z_final_obs"],
            bank_pi_hat_test=res_efp["bank_pi_hat_test"],
            bank_log_pi_yea_test=res_efp["bank_log_pi_yea_test"],
            bank_log_pi_nay_test=res_efp["bank_log_pi_nay_test"],
            bank_log_p_true_test=res_efp["bank_log_p_true_test"],
            snap_pi_hat_test=res_efp["snap_pi_hat_test"],
            snap_log_pi_yea_test=res_efp["snap_log_pi_yea_test"],
            snap_log_pi_nay_test=res_efp["snap_log_pi_nay_test"],
            snap_log_p_true_test=res_efp["snap_log_p_true_test"],
            final_bank=res_efp["final_bank"],
        )
        efp_meta = _strip_arrays(res_efp)
        efp_meta_p.write_text(json.dumps(efp_meta, indent=2), encoding="utf-8")
        d_efp = np.load(efp_npz)

    efp_cloud = _score_preds(
        ds, ref_nll,
        d_efp["bank_pi_hat_test"], d_efp["bank_log_pi_yea_test"],
        d_efp["bank_log_pi_nay_test"], d_efp["bank_log_p_true_test"],
    )
    efp_snap = _score_preds(
        ds, ref_nll,
        d_efp["snap_pi_hat_test"], d_efp["snap_log_pi_yea_test"],
        d_efp["snap_log_pi_nay_test"], d_efp["snap_log_p_true_test"],
    )
    print(
        f"[{chamber}/{efp_slug} CLOUD] last-1/3 NLL={efp_cloud['nll']:.5f} Brier={efp_cloud['brier']:.5f} "
        f"ECE={efp_cloud['ece']:.5f} acc={efp_cloud['test_acc']:.4f} | single-snap NLL={efp_snap['nll']:.5f}",
        flush=True,
    )

    # =========================================================================
    # 2. Vanilla MFLD (N=1, T=20k)
    # =========================================================================
    mfld_slug = f"mfld_N1_T{T_mfld//1000}k"
    mfld_npz = out_dir / f"{mfld_slug}.npz"
    mfld_meta_p = out_dir / f"{mfld_slug}_meta.json"
    if mfld_npz.exists() and mfld_meta_p.exists():
        print(f"[{chamber}] Loading cached {mfld_slug}", flush=True)
        d_mfld = np.load(mfld_npz)
        mfld_meta = json.loads(mfld_meta_p.read_text(encoding="utf-8"))
    else:
        print(f"\n==================== {chamber.upper()} N=1 VANILLA MFLD ({mfld_slug}) ====================", flush=True)
        cfg_mfld = MFLDConfig(
            n_particles=1,
            n_iters=T_mfld,
            item_prec=1.0,
            lam_scale=1.0,
            chunk_size=100,
            log_every=2_000,
            particle_block=1,
            seed=seed,
        )
        res_mfld = run_mfld(ds, init_1, m_inv, eps_alg1=eps_alg1_ref, config=cfg_mfld)
        np.savez(
            mfld_npz,
            z_obs=res_mfld["z_obs"],
            log_z_obs=res_mfld["log_z_obs"],
            pi_hat_test=res_mfld["pi_hat_test"],
            log_pi_yea_test=res_mfld["log_pi_yea_test"],
            log_pi_nay_test=res_mfld["log_pi_nay_test"],
            log_p_true_test=res_mfld["log_p_true_test"],
            final_x=res_mfld["final_bank"]["x"],
            final_beta=res_mfld["final_bank"]["beta"],
            final_alpha=res_mfld["final_bank"]["alpha"],
        )
        mfld_meta = _strip_arrays(res_mfld)
        mfld_meta_p.write_text(json.dumps(mfld_meta, indent=2), encoding="utf-8")
        d_mfld = np.load(mfld_npz)

    mfld_cloud = _score_preds(
        ds, ref_nll,
        d_mfld["pi_hat_test"], d_mfld["log_pi_yea_test"],
        d_mfld["log_pi_nay_test"], d_mfld["log_p_true_test"],
    )
    print(
        f"[{chamber}/{mfld_slug} TRAJ] 2nd-half NLL={mfld_cloud['nll']:.5f} Brier={mfld_cloud['brier']:.5f} "
        f"ECE={mfld_cloud['ece']:.5f} acc={mfld_cloud['test_acc']:.4f}",
        flush=True,
    )

    # =========================================================================
    # 3. Frozen-Q_z Certification via BOTH Cold HMC (K=8) AND NRPT-v2
    # =========================================================================
    if chamber == "senate":
        nrpt_cfg = NRPTv2Config(
            n_replicates=4, n_temps=44, tau_min=0.30, n_leapfrog=6,
            n_adapt_rounds=3, n_adapt_steps_per_round=200, n_warmup_equil=300,
            n_keep=2000, rung_block=44, item_prec=1.0, seed=seed,
        )
    else:
        nrpt_cfg = NRPTv2Config(
            n_replicates=4, n_temps=80, tau_min=0.25, n_leapfrog=5,
            n_adapt_rounds=3, n_adapt_steps_per_round=150, n_warmup_equil=250,
            n_keep=1200, rung_block=16, item_prec=1.0, seed=seed,
        )

    fresh_cfg = FreshChainConfig(
        n_chains=8, n_warmup=500, n_keep=2_000, n_leapfrog=10,
        target_accept=0.80, item_prec=1.0, lam_scale=1.0, chunk_size=100, seed=seed,
    )

    targets_to_eval = [
        (efp_slug, "z_bar", d_efp["log_z_bar_obs"], {"efp_meta": efp_meta, "cloud_last_third": efp_cloud, "cloud_final_snapshot": efp_snap}),
        (mfld_slug, "z_avg", d_mfld["log_z_obs"], {"mfld_meta": mfld_meta, "cloud_second_half": mfld_cloud}),
    ]
    # Also evaluate last-iterate z_T on Senate EFP N=1 (fast: ~2 min!)
    if chamber == "senate":
        targets_to_eval.append(
            (f"{efp_slug}_zT", "z_T", np.log(np.maximum(d_efp["z_final_obs"], 1e-300)), {"source": efp_slug})
        )

    for slug, z_kind, log_z_obs, base_info in targets_to_eval:
        ent = summary["methods"].get(slug, {})
        ent.update(base_info)

        # (a) Cold HMC (K=8) — directly checks if Q_z is unimodal!
        cold_jp = out_dir / f"{slug}_cold_hmc.json"
        if cold_jp.exists():
            cold_meta = json.loads(cold_jp.read_text(encoding="utf-8"))
            print(f"[Cached {chamber}/{slug} Cold-HMC] gap={cold_meta['gap_plugin']:.3e} NLL={cold_meta['test_metrics']['nll']:.5f} Rhat_lq={cold_meta['rhat_logq']:.3f}", flush=True)
        else:
            print(f"\n--- Cold-HMC (K=8) on {chamber}/{slug} ({z_kind}) ---", flush=True)
            fc = run_fresh_chains_eval(
                ds, log_z_obs, init_8, m_inv, eps_init=eps_alg1_ref,
                label=f"{chamber}/{slug} ({z_kind})", config=fresh_cfg,
            )
            fc_tm = _score_preds(
                ds, ref_nll,
                fc["pi_hat_test"], fc["log_pi_yea_test"],
                fc["log_pi_nay_test"], fc["log_p_true_test"],
            )
            cold_meta = _strip_arrays(fc)
            cold_meta["test_metrics"] = fc_tm
            cold_jp.write_text(json.dumps(cold_meta, indent=2), encoding="utf-8")
            print(
                f"[Cold-HMC {chamber}/{slug}] gap={cold_meta['gap_plugin']:.3e} (split={cold_meta['gap_split_prod']:.3e}) | "
                f"NLL={fc_tm['nll']:.5f} Brier={fc_tm['brier']:.5f} ECE={fc_tm['ece']:.5f} | "
                f"Rhat_lq={cold_meta['rhat_logq']:.4f} maxRhat={cold_meta['max_rhat_param']:.4f} medESS={cold_meta['med_ess_param']:.0f}",
                flush=True,
            )
        ent["cold_hmc_Qz"] = cold_meta

        # (b) Certified NRPT-v2
        nrpt_jp = out_dir / f"{slug}_nrpt.json"
        nrpt_npzp = out_dir / f"{slug}_nrpt.npz"
        if nrpt_jp.exists() and nrpt_npzp.exists():
            nrpt_meta = json.loads(nrpt_jp.read_text(encoding="utf-8"))
            print(f"[Cached {chamber}/{slug} NRPT-v2] gap={nrpt_meta['gap_plugin']:.3e} NLL={nrpt_meta['nll']:.5f} Rhat_lq={nrpt_meta['rhat_logq']:.3f}", flush=True)
        else:
            print(f"\n--- NRPT-v2 on {chamber}/{slug} ({z_kind}) ---", flush=True)
            nr = run_qz_nrpt_v2(
                ds, log_z_obs, config=nrpt_cfg, init_draws_pool=ideal_pool,
                ref_nll_ideal1d=ref_nll, label=f"NRPT-N1 ({chamber}/{slug})",
            )
            np.savez(
                nrpt_npzp,
                mu_hat=nr["mu_hat"], log_mu_hat=nr["log_mu_hat"],
                pi_hat_test=nr["pi_hat_test"], log_pi_yea_test=nr["log_pi_yea_test"],
                log_pi_nay_test=nr["log_pi_nay_test"], log_p_true_test=nr["log_p_true_test"],
            )
            nrpt_meta = _strip_arrays(nr)
            nrpt_jp.write_text(json.dumps(nrpt_meta, indent=2), encoding="utf-8")
        ent["nrpt_Qz"] = nrpt_meta

        summary["methods"][slug] = ent
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{chamber.upper()} N=1 experiment complete! Saved summary to {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chambers", type=str, default="senate")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for ch in [c.strip() for c in args.chambers.split(",") if c.strip()]:
        run_chamber(ch, seed=args.seed)


if __name__ == "__main__":
    main()
