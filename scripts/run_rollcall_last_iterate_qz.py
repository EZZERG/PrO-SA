#!/usr/bin/env python3
"""Evaluate frozen Q_{z_T} (last iterate z_T) via NRPT-v2 and compare directly vs Q_{z_bar} (averaged)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.qz_samplers import NRPTv2Config, run_qz_nrpt_v2


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def run_chamber(
    chamber: str,
    subdir: str,
    slugs: List[str],
    nrpt_cfg: NRPTv2Config,
) -> Dict[str, Any]:
    run_dir = RESULTS_ROOT / f"{chamber}_bpv1p0"
    efp_dir = run_dir / subdir
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=1.0)
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    out: Dict[str, Any] = {}
    for slug in slugs:
        npz = np.load(efp_dir / f"{slug}.npz")
        log_z_final = np.log(np.maximum(npz["z_final_obs"], 1e-300))
        jp = efp_dir / f"{slug}_cert_nrpt_last_iter.json"
        npzp = efp_dir / f"{slug}_cert_nrpt_last_iter.npz"

        if jp.exists() and npzp.exists():
            meta = json.loads(jp.read_text(encoding="utf-8"))
            print(f"[Cached {chamber}/{slug} z_T] gap={meta['gap_plugin']:.3e} NLL={meta['nll']:.5f}", flush=True)
        else:
            print(f"\n==================== LAST-ITERATE Q_{{z_T}} ({chamber} / {slug}) ====================", flush=True)
            res = run_qz_nrpt_v2(
                ds,
                log_z_final,
                config=nrpt_cfg,
                init_draws_pool=ideal_pool,
                ref_nll_ideal1d=ref_nll,
                label=f"NRPT-zT ({chamber}/{slug})",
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

        avg_jp = efp_dir / f"{slug}_cert_nrpt.json"
        avg_meta = json.loads(avg_jp.read_text(encoding="utf-8")) if avg_jp.exists() else None
        out[slug] = {"last_iter_zT": meta, "averaged_z_bar": avg_meta}

        if avg_meta is not None:
            print(
                f"  >>> COMPARE {chamber}/{slug}:\n"
                f"      z_bar (avg): gap={avg_meta['gap_plugin']:.3e} (split={avg_meta['gap_split_prod']:.3e}) "
                f"NLL={avg_meta['nll']:.5f} Brier={avg_meta['brier']:.5f} ECE={avg_meta['ece']:.5f} Rhat={avg_meta['rhat_logq']:.3f}\n"
                f"      z_T  (last): gap={meta['gap_plugin']:.3e} (split={meta['gap_split_prod']:.3e}) "
                f"NLL={meta['nll']:.5f} Brier={meta['brier']:.5f} ECE={meta['ece']:.5f} Rhat={meta['rhat_logq']:.3f}",
                flush=True,
            )
    return out


def main() -> None:
    sen_cfg = NRPTv2Config(
        n_replicates=4,
        n_temps=44,
        tau_min=0.30,
        n_leapfrog=6,
        n_adapt_rounds=3,
        n_adapt_steps_per_round=200,
        n_warmup_equil=300,
        n_keep=2000,
        rung_block=44,  # Senate I*J is small; full vmap fits easily
        item_prec=1.0,
        seed=0,
    )
    sen_out = run_chamber(
        "senate",
        "phase2_efp_shootout",
        ["hmc_adapted_N8_T100k_r1", "ghmc_meads_N8_T100k_r2", "pmala_N64_T20k_r2"],
        sen_cfg,
    )

    house_cfg = NRPTv2Config(
        n_replicates=4,
        n_temps=80,
        tau_min=0.25,
        n_leapfrog=5,
        n_adapt_rounds=3,
        n_adapt_steps_per_round=150,
        n_warmup_equil=250,
        n_keep=1200,
        rung_block=16,
        item_prec=1.0,
        seed=0,
    )
    house_out = run_chamber(
        "house",
        "phase3_house_efp",
        ["hmc_adapted_N8_T20k_r1"],
        house_cfg,
    )

    summary_path = RESULTS_ROOT / "last_iterate_qz_comparison.json"
    summary_path.write_text(
        json.dumps({"senate": sen_out, "house": house_out}, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone! Saved comparison to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
