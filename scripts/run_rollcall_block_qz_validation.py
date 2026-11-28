#!/usr/bin/env python3
"""Step 2 Validation: Exact Block-Gibbs & Block-NRPT on certified Senate frozen-Q_z targets.

Verifies Claude Section 4:
  - With z frozen, mu_hat matches certified NRPT-v2 on hmc_adapted_N8_T100k_r1 and mfld_N64.
  - Compares standalone Exact Block-Gibbs (K=8, n_keep=6000 = 48,000 draws!) vs
    Block-NRPT (R=44, tau0=0.30, K_rep=4, n_keep=3000 = 12,000 draws) vs NRPT-v2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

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


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall/senate_bpv1p0")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def main() -> None:
    ds = load_rollcall_dataset(chamber="senate", seed=0)
    ideal1d = run_or_load_pscl_ideal(ds, RESULTS_ROOT / "pscl_ideal_1d", d=1, bpv=1.0)
    ref_nll = -ideal1d["log_p_true_test"]
    init_8 = select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=0)
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    out_dir = RESULTS_ROOT / "block_qz_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        (
            "hmc_adapted_N8_T100k_r1",
            RESULTS_ROOT / "phase2_efp_shootout/hmc_adapted_N8_T100k_r1.npz",
            RESULTS_ROOT / "phase2_efp_shootout/hmc_adapted_N8_T100k_r1_cert_nrpt.npz",
            RESULTS_ROOT / "phase2_efp_shootout/hmc_adapted_N8_T100k_r1_cert_nrpt.json",
        ),
        (
            "mfld_N64",
            RESULTS_ROOT / "mfld_N64.npz",
            RESULTS_ROOT / "phase1b_stabilized_qz/mfld_N64/nrpt_v2_warm.npz",
            RESULTS_ROOT / "phase1b_stabilized_qz/mfld_N64/nrpt_v2_warm.json",
        ),
    ]

    summary: Dict[str, Any] = {}
    for slug, z_p, ref_npz_p, ref_json_p in targets:
        zd = np.load(z_p)
        log_z = zd["log_z_bar_obs"] if "log_z_bar_obs" in zd else zd["log_z_obs"]
        ref_mu = np.load(ref_npz_p)["mu_hat"]
        ref_meta = json.loads(ref_json_p.read_text(encoding="utf-8"))

        print(f"\n==================== VALIDATION: senate / {slug} ====================", flush=True)
        print(
            f"[REF NRPT-v2 ({slug})] gap={ref_meta['gap_plugin']:.3e} (split={ref_meta['gap_split_prod']:.3e}) "
            f"NLL={ref_meta['nll']:.5f} ECE={ref_meta['ece']:.5f} Rhat_lq={ref_meta['rhat_logq']:.4f} "
            f"maxR={ref_meta['max_rhat_inv']:.4f} medESS={ref_meta['med_ess_inv']:.0f}",
            flush=True,
        )

        # 1. Standalone Exact Block-Gibbs (K=8, n_keep=6000 => 48,000 draws!)
        bg_cfg = BlockGibbsQzConfig(
            n_chains=8, n_warmup=1_000, n_keep=6_000, sweeps_per_draw=1,
            item_prec=1.0, z_floor=0.0, n_grid=512, grid_chunk=64, chunk_size=200, seed=0,
        )
        bg = run_qz_block_gibbs(ds, log_z, init_8, config=bg_cfg, ref_nll_ideal1d=ref_nll, label=f"BlockGibbs ({slug})")
        rms_bg = float(np.sqrt(np.mean((bg["mu_hat"] - ref_mu) ** 2)))
        corr_bg = float(np.corrcoef(bg["mu_hat"], ref_mu)[0, 1])
        print(f"  -> vs NRPT-v2 ref: RMS(mu_hat)={rms_bg:.5f}, corr(mu_hat)={corr_bg:.6f}", flush=True)

        # 2. Block-NRPT (R=44, tau0=0.30, K_rep=4, n_keep=3000 => 12,000 cold draws!)
        bn_cfg = BlockNRPTConfig(
            n_replicates=4, n_temps=44, tau_min=0.30, n_adapt_rounds=3,
            n_adapt_steps_per_round=120, n_warmup_equil=200, n_keep=3_000,
            item_prec=1.0, z_floor=0.0, n_grid=512, grid_chunk=64, rung_block=4, chunk_size=100, seed=0,
        )
        bn = run_qz_block_nrpt(ds, log_z, config=bn_cfg, init_draws_pool=ideal_pool, ref_nll_ideal1d=ref_nll, label=f"Block-NRPT ({slug})")
        rms_bn = float(np.sqrt(np.mean((bn["mu_hat"] - ref_mu) ** 2)))
        corr_bn = float(np.corrcoef(bn["mu_hat"], ref_mu)[0, 1])
        print(f"  -> vs NRPT-v2 ref: RMS(mu_hat)={rms_bn:.5f}, corr(mu_hat)={corr_bn:.6f}", flush=True)

        summary[slug] = {
            "ref_nrpt_v2": ref_meta,
            "block_gibbs": {**_strip_arrays(bg), "rms_mu_vs_ref": rms_bg, "corr_mu_vs_ref": corr_bg},
            "block_nrpt": {**_strip_arrays(bn), "rms_mu_vs_ref": rms_bn, "corr_mu_vs_ref": corr_bn},
        }
        (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nValidation complete! Saved to {out_dir / 'validation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
