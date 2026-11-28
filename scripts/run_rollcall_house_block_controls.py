#!/usr/bin/env python3
"""Apples-to-apples House frozen-Q_z comparison under unbiased prior-initialized Block-Gibbs.

Evaluates:
  1. New Block-EFP (N=8, T=200k) z_bar at K=64 (64,000 draws) -> K=8 -> K=32 -> K=64 scaling
  2. New Block-EFP (N=8, T=20k)  z_bar at K=32 (32,000 draws) -> 20k vs 200k comparison
  3. Old MFLD (N=64, T=20k)      mu_bar at K=32 (32,000 draws) -> negative control
  4. Old GHMC+MEADS (N=64, 20k)  z_bar  at K=32 (32,000 draws) -> negative control
  5. Old HMC-adapted (N=8, 20k)  z_bar  at K=32 (32,000 draws) -> negative control
All use the exact same unbiased Gaussian prior initialization and z_floor=1e-3 (reported explicitly).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.block_gibbs import BlockGibbsQzConfig, run_qz_block_gibbs
from pro_efp.rollcall.data import load_rollcall_dataset


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall/house_bpv1p0")
OUT_DIR = RESULTS_ROOT / "block_efp_push" / "house_prior_bg_comparison"


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def _floored_gap(log_mu: np.ndarray, log_z: np.ndarray, z_floor: float) -> float:
    lz = np.maximum(log_z, math.log(z_floor)) if z_floor > 0.0 else log_z
    dl = log_mu - lz
    return float(np.mean(np.expm1(dl) - dl))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_rollcall_dataset(chamber="house", seed=0)
    ideal1d = run_or_load_pscl_ideal(ds, RESULTS_ROOT / "pscl_ideal_1d", d=1, bpv=1.0)
    ref_nll = -ideal1d["log_p_true_test"]
    z_floor = 1e-3

    jobs = [
        (
            "block_efp_N8_T200k_z_bar_priorK64",
            RESULTS_ROOT / "block_efp_push" / "block_efp_N8_T200k_blk4_L4.npz",
            "log_z_bar_obs",
            64,
        ),
        (
            "block_efp_N8_T20k_z_bar_priorK32",
            RESULTS_ROOT / "block_efp_push" / "block_efp_N8_T20k_blk4_L4.npz",
            "log_z_bar_obs",
            32,
        ),
        (
            "old_mfld_N64_T20k_priorK32",
            RESULTS_ROOT / "mfld_N64.npz",
            "log_z_obs",
            32,
        ),
        (
            "old_ghmc_meads_N64_T20k_priorK32",
            RESULTS_ROOT / "phase3_house_efp" / "ghmc_meads_N64_T20k_r2.npz",
            "log_z_bar_obs",
            32,
        ),
        (
            "old_hmc_adapted_N8_T20k_priorK32",
            RESULTS_ROOT / "phase3_house_efp" / "hmc_adapted_N8_T20k_r1.npz",
            "log_z_bar_obs",
            32,
        ),
    ]

    summary_p = OUT_DIR / "house_prior_bg_summary.json"
    summary: Dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    for name, npz_path, key, K in jobs:
        jp = OUT_DIR / f"{name}.json"
        npzp = OUT_DIR / f"{name}.npz"
        if jp.exists() and npzp.exists():
            meta = json.loads(jp.read_text(encoding="utf-8"))
            print(f"[Cached {name}] gap={meta['gap_plugin']:.3e} (fl={meta['gap_floored']:.3e}) NLL={meta['nll']:.5f}", flush=True)
            summary[name] = meta
            continue

        d = np.load(npz_path)
        log_z = np.asarray(d[key], dtype=np.float64)
        n_floored = int(np.sum(log_z < math.log(z_floor)))
        print(f"\n=== {name} (K={K}, z_floor={z_floor}, n_z_floored={n_floored}, min_z={math.exp(float(log_z.min())):.2e}) ===", flush=True)

        rng = np.random.default_rng(70700)
        init_bg = (
            rng.standard_normal((K, ds.I)),
            rng.standard_normal((K, ds.J)),
            rng.standard_normal((K, ds.J)),
        )
        cfg = BlockGibbsQzConfig(
            n_chains=K, n_warmup=500, n_keep=1_000, sweeps_per_draw=1,
            item_prec=1.0, z_floor=z_floor, n_grid=512, grid_chunk=64,
            chunk_size=100, seed=0,
        )
        res = run_qz_block_gibbs(ds, log_z, init_bg, config=cfg, ref_nll_ideal1d=ref_nll, label=name)
        gap_fl = _floored_gap(res["log_mu_hat"], log_z, z_floor)
        np.savez(
            npzp,
            mu_hat=res["mu_hat"], log_mu_hat=res["log_mu_hat"],
            pi_hat_test=res["pi_hat_test"], log_pi_yea_test=res["log_pi_yea_test"],
            log_pi_nay_test=res["log_pi_nay_test"], log_p_true_test=res["log_p_true_test"],
        )
        meta = _strip_arrays(res)
        meta["gap_floored"] = gap_fl
        meta["n_z_floored"] = n_floored
        meta["min_z"] = float(math.exp(float(log_z.min())))
        meta["qz_init"] = "prior"
        jp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"    floored_gap={gap_fl:.3e} | n_z_floored={n_floored}", flush=True)
        summary[name] = meta
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll done! Summary saved to {summary_p}", flush=True)


if __name__ == "__main__":
    main()
