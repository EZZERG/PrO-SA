#!/usr/bin/env python3
"""Phase 2: Run missing Roll-Call (106th U.S. Congress, lambda = n, seed 0) experiments.

Two independent, incrementally-saved sub-stages (selectable via --only):
  1. `traces`: Warmup-excluded GPU online NLL vs iteration & wall-clock traces
     (`record_online_trace=True`) for:
       - Senate: STRIDE (Block) N in {1, 8, 16}, STRIDE (NRPT) N=1 (R=96, T=30k),
                 PP-MCMC (Block) N in {8, 16}, PP-MCMC (Joint) N in {8, 16},
                 MFLD N in {8, 16}
       - House:  STRIDE (Block) N in {1, 16}, PP-MCMC (Block) N=16,
                 PP-MCMC (Joint) N=16, MFLD N=16
     Saved incrementally to `results/paper_plots/rollcall/{chamber}_seed0_online_traces.json`.
  2. `certs`: Missing tilt Q_{z_bar} certifications loading existing Stage-1 `z_bar`
     from `results/rollcall_multiseed/{chamber}_bpv1p0/seed0/{slug}.npz`:
       - Senate (Block-NRPT, K=4, L=44, tau_min=0.30, keep=3000):
           stride_block_N16_T20k, pp_block_N16_T20k, pp_joint_N16_T20k,
           mfld_N16_T20k, mfld_N8_T20k
         (merged alongside the 10 already-curated N in {1, 8, 64} certs)
       - House (Prior-BG, K=32, warmup=500, keep=1000):
           stride_block_N1_T20k, pp_block_N16_T20k, pp_joint_N16_T20k, mfld_N16_T20k
         (merged alongside already-curated stride_block_N16_T20k, also backfilling qz_ece)
     Saved incrementally to `results/paper_plots/rollcall/{chamber}_seed0_qz_certs.json`
     and `results/rollcall_multiseed/{chamber}_bpv1p0/seed0/stage2_cert/`.
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import pro_efp.config  # noqa: F401
import jax
import numpy as np

from paper_plots.style import DATA_ROOT, update_manifest
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.block_gibbs import (
    BlockGibbsQzConfig,
    BlockNRPTConfig,
    run_qz_block_gibbs,
    run_qz_block_nrpt,
)
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.efp_block import BlockEFPConfig, run_block_efp
from pro_efp.rollcall.eval import compute_test_metrics
from pro_efp.rollcall.ps_mcmc import (
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
)
from pro_efp.rollcall.pt_efp import (
    RollcallPTEFPConfig,
    build_rollcall_diag_precond,
    run_rollcall_pt_efp_ghmc,
)
from pro_efp.rollcall.solvers import MFLDConfig, run_mfld

RC_DIR = DATA_ROOT / "rollcall"
RC_DIR.mkdir(parents=True, exist_ok=True)
MS_ROOT = ROOT / "results/rollcall_multiseed"

MFLD_EPS_BY_CHAMBER = {
    "senate": 0.2674574587690604,
    "house": 0.26257049318084785,
}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _load_seed0_context(chamber: str):
    sdir = MS_ROOT / f"{chamber}_bpv1p0/seed0"
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=0)
    ideal2d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_2d", d=2, bpv=1.0, seed=0)
    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)
    return sdir, ds, ideal1d, ideal2d, m_inv, ref_nll, ideal_pool


def run_traces(chamber: str) -> None:
    print(f"\n================ ROLL-CALL ONLINE TRACES ({chamber.upper()}, seed=0, lam=n) ================", flush=True)
    sdir, ds, ideal1d, ideal2d, m_inv, ref_nll, ideal_pool = _load_seed0_context(chamber)
    blk_every = 2 if chamber == "senate" else 4
    hmc_L = 8 if chamber == "senate" else 4
    eps_mfld = MFLD_EPS_BY_CHAMBER[chamber]

    out_path = RC_DIR / f"{chamber}_seed0_online_traces.json"
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "chamber": chamber,
            "seed": 0,
            "lam": float(ds.n_train),
            "n_train": int(ds.n_train),
            "n_test": int(ds.n_test),
            "I": int(ds.I),
            "J": int(ds.J),
            "refs": {
                "ideal_1d_nll": float(np.mean(ref_nll)),
                "ideal_2d_nll": float(-np.mean(ideal2d["log_p_true_test"])),
            },
            "solvers": {},
        }

    # Build solver schedule (skip N=1 for baselines per locked high-N policy)
    if chamber == "senate":
        jobs: List[Tuple[str, str, int, int]] = [
            ("stride_block_N1_T20k", "stride_block", 1, 20_000),
            ("stride_block_N8_T20k", "stride_block", 8, 20_000),
            ("stride_block_N16_T20k", "stride_block", 16, 20_000),
            ("mfld_N8_T20k", "mfld", 8, 20_000),
            ("mfld_N16_T20k", "mfld", 16, 20_000),
            ("pp_joint_N8_T20k", "pp_joint", 8, 20_000),
            ("pp_joint_N16_T20k", "pp_joint", 16, 20_000),
            ("pp_block_N8_T20k", "pp_block", 8, 20_000),
            ("pp_block_N16_T20k", "pp_block", 16, 20_000),
            ("stride_nrpt_N1_T30k", "stride_nrpt", 1, 30_000),
        ]
    else:
        jobs = [
            ("stride_block_N1_T20k", "stride_block", 1, 20_000),
            ("mfld_N16_T20k", "mfld", 16, 20_000),
            ("pp_joint_N16_T20k", "pp_joint", 16, 20_000),
            ("stride_block_N16_T20k", "stride_block", 16, 20_000),
            ("pp_block_N16_T20k", "pp_block", 16, 20_000),
        ]

    for slug, kind, N_val, T_val in jobs:
        if slug in payload["solvers"]:
            print(f"  [SKIP] {slug} already present in {out_path.name}", flush=True)
            continue
        print(f"\n--- [{chamber} trace] Running {slug} ({kind}, N={N_val}, T={T_val}) ---", flush=True)
        t0 = time.perf_counter()
        if kind == "stride_block":
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = BlockEFPConfig(
                n_particles=N_val,
                n_iters=T_val,
                n_cont_iters=0,  # Pure T=20k timing & trace
                short_avg_window=2_000,
                block_every=blk_every,
                hmc_leapfrog=hmc_L,
                z_floor=1e-3,
                lam_ramp_start=0.30,
                lam_ramp_frac=0.20,
                gain_a=2.0,
                gain_b=500.0,
                gain_power=1.0,
                particle_block=min(N_val, 8),
                log_every=max(4_000, T_val // 5),
                seed=0,
            )
            res = run_block_efp(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
        elif kind == "pp_block":
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = PSMCMCBlockConfig(
                n_particles=N_val,
                n_sweeps=T_val,
                lam_scale=1.0,
                block_every=blk_every,
                hmc_leapfrog=hmc_L,
                item_prec=1.0,
                log_every=max(4_000, T_val // 5),
                seed=0,
            )
            res = run_ps_mcmc_block(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
        elif kind == "pp_joint":
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = PSMCMCJointConfig(
                n_particles=N_val,
                n_iters=T_val,
                lam_scale=1.0,
                hmc_leapfrog=hmc_L,
                item_prec=1.0,
                particle_block=min(N_val, 8),
                log_every=max(4_000, T_val // 5),
                seed=0,
            )
            res = run_ps_mcmc_joint(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
        elif kind == "mfld":
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = MFLDConfig(
                n_particles=N_val,
                n_iters=T_val,
                item_prec=1.0,
                lam_scale=1.0,
                chunk_size=100,
                log_every=max(4_000, T_val // 5),
                particle_block=min(N_val, 8),
                seed=0,
            )
            res = run_mfld(ds, init_N, m_inv, eps_alg1=eps_mfld, config=cfg, record_online_trace=True)
            ens_nll = float(-np.mean(res["log_p_true_test"]))
        elif kind == "stride_nrpt":
            d_precond = build_rollcall_diag_precond(ds, ref_draws=ideal_pool, item_prec=1.0, seed=0)
            cfg = RollcallPTEFPConfig(
                n_cold=1,
                n_rungs=96,
                tau_min=0.0,
                n_iters=T_val,
                l_lf=5,
                n_inner=2,
                gamma_mom=0.0,
                step_jitter=0.15,
                adapt_ladder=True,
                adapt_sigma=True,
                z_floor=1e-3,
                gain_c=2.0,
                gain_beta=1.0,
                gain_b=500.0,
                init_mode="prior",
                ladder_block=4,
                chunk_size=100,
                log_every=6_000,
                seed=0,
            )
            res = run_rollcall_pt_efp_ghmc(
                ds, d_precond, bayes_init_draws=ideal_pool, config=cfg, record_online_trace=True
            )
            ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
        else:
            raise ValueError(kind)

        trace = res["online_trace"]
        gpu_wall = float(res.get("gpu_wall_seconds", res.get("wall_seconds", time.perf_counter() - t0)))
        payload["solvers"][slug] = {
            "slug": slug,
            "kind": kind,
            "N": int(N_val),
            "T": int(T_val),
            "wall_seconds": float(res.get("wall_seconds", time.perf_counter() - t0)),
            "gpu_wall_seconds": gpu_wall,
            "final_ens_nll": ens_nll,
            "trace": trace,
        }
        out_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
        last_pt = trace["points"][-1] if isinstance(trace, dict) and "points" in trace else trace[-1]
        print(
            f"  [SAVED {slug}] gpu_wall={gpu_wall:.1f}s | final_ens_nll={ens_nll:.5f} | trace_last={last_pt}",
            flush=True,
        )
        del res
        jax.clear_caches()
        gc.collect()


def run_certs(chamber: str) -> None:
    print(f"\n================ ROLL-CALL TILT Q_z CERTS ({chamber.upper()}, seed=0, lam=n) ================", flush=True)
    sdir, ds, ideal1d, _, _, ref_nll, ideal_pool = _load_seed0_context(chamber)
    cert_dir = sdir / "stage2_cert"
    cert_dir.mkdir(parents=True, exist_ok=True)
    stage1 = json.loads((sdir / "stage1_summary.json").read_text(encoding="utf-8"))

    cert_path = RC_DIR / f"{chamber}_seed0_qz_certs.json"
    certs: Dict[str, Any] = json.loads(cert_path.read_text(encoding="utf-8")) if cert_path.exists() else {}

    # Backfill House cached stride_block_N16_T20k ECE & ensemble stats from existing fit_viz_draws
    if chamber == "house" and "stride_block_N16_T20k" in certs:
        rec = certs["stride_block_N16_T20k"]
        if "qz_ece" not in rec or "ens_nll_seed0" not in rec:
            fz = np.load(sdir / "fit_viz_draws/stride_N16_qz_draws.npz")
            pi_qz = np.asarray(fz["pi_hat_test_qz"], dtype=np.float64)
            lpy = np.log(np.clip(pi_qz, 1e-300, 1.0))
            lpn = np.log(np.clip(1.0 - pi_qz, 1e-300, 1.0))
            lpt = np.where(ds.test_y == 1, lpy, lpn)
            tm = compute_test_metrics(ds.test_y, pi_qz, lpy, lpn, lpt, n_bins=20)
            rec["qz_ece"] = float(tm["ece"])
            rec["qz_brier"] = float(tm["brier"])
            s1_m = stage1["methods"]["stride_N16_T20k"]
            rec["ens_nll_seed0"] = float(s1_m["cloud"]["nll"])
            rec["ens_ece_seed0"] = float(s1_m["cloud"]["ece_20"])
            rec["wall_s_seed0"] = float(s1_m["wall_seconds"])
            cert_path.write_text(json.dumps(certs, indent=2), encoding="utf-8")
            print(f"  [BACKFILLED] house stride_block_N16_T20k qz_ece={rec['qz_ece']:.5f}", flush=True)

    # Targets: (cert_key, stage1_slug)
    if chamber == "senate":
        targets = [
            ("stride_block_N16_T20k", "stride_N16_T20k"),
            ("pp_block_N16_T20k", "pp_block_N16_T20k"),
            ("pp_joint_N16_T20k", "pp_joint_N16_T20k"),
            ("mfld_N16_T20k", "mfld_N16_T20k"),
            ("mfld_N8_T20k", "mfld_N8_T20k"),
        ]
    else:
        targets = [
            ("stride_block_N1_T20k", "stride_N1_T20k"),
            ("pp_block_N16_T20k", "pp_block_N16_T20k"),
            ("pp_joint_N16_T20k", "pp_joint_N16_T20k"),
            ("mfld_N16_T20k", "mfld_N16_T20k"),
        ]

    for cert_key, s1_slug in targets:
        if cert_key in certs:
            print(f"  [SKIP] {cert_key} already certified in {cert_path.name}", flush=True)
            continue
        npz_p = sdir / f"{s1_slug}.npz"
        if not npz_p.exists():
            raise FileNotFoundError(f"Missing Stage-1 npz: {npz_p}")
        d = np.load(npz_p)
        log_z = d["log_z_bar_obs"] if "log_z_bar_obs" in d else d["log_z_obs"]

        c_json = cert_dir / f"{s1_slug}_cert.json"
        c_npz = cert_dir / f"{s1_slug}_cert.npz"
        if c_json.exists():
            res_meta = json.loads(c_json.read_text(encoding="utf-8"))
            print(f"  [LOAD CACHED] {c_json.name}", flush=True)
        else:
            print(f"\n--- [{chamber} cert] Certifying {cert_key} from {npz_p.name} ---", flush=True)
            if chamber == "senate":
                cfg = BlockNRPTConfig(
                    n_replicates=4,
                    n_temps=44,
                    tau_min=0.30,
                    n_adapt_rounds=3,
                    n_adapt_steps_per_round=120,
                    n_warmup_equil=250,
                    n_keep=3_000,
                    rung_block=4,
                    item_prec=1.0,
                    lam_scale=1.0,
                    z_floor=1e-3,
                    seed=0,
                )
                res = run_qz_block_nrpt(
                    ds, log_z, config=cfg, init_draws_pool=ideal_pool,
                    ref_nll_ideal1d=ref_nll, label=f"Block-NRPT (s0/{cert_key})",
                )
            else:
                cfg = BlockGibbsQzConfig(
                    n_chains=32,
                    n_warmup=500,
                    n_keep=1_000,
                    item_prec=1.0,
                    lam_scale=1.0,
                    z_floor=1e-3,
                    seed=0,
                )
                rng_bg = np.random.default_rng(12345)
                init_bg = (
                    rng_bg.normal(size=(32, ds.I)),
                    rng_bg.normal(size=(32, ds.J)),
                    rng_bg.normal(size=(32, ds.J)),
                )
                res = run_qz_block_gibbs(
                    ds, log_z, init_draws=init_bg, config=cfg,
                    ref_nll_ideal1d=ref_nll, label=f"Prior-BG (s0/{cert_key})",
                )
            np.savez(
                c_npz,
                mu_hat=res["mu_hat"],
                log_mu_hat=res["log_mu_hat"],
                pi_hat_test=res["pi_hat_test"],
                log_pi_yea_test=res["log_pi_yea_test"],
                log_pi_nay_test=res["log_pi_nay_test"],
                log_p_true_test=res["log_p_true_test"],
            )
            res_meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
            c_json.write_text(json.dumps(res_meta, indent=2, default=_json_default), encoding="utf-8")
            del res
            jax.clear_caches()
            gc.collect()

        s1_m = stage1["methods"][s1_slug]
        certs[cert_key] = {
            "certifier": "Block-NRPT" if chamber == "senate" else "Prior-BG (K=32)",
            "qz_nll": float(res_meta["nll"]),
            "qz_ece": float(res_meta["ece"]),
            "qz_brier": float(res_meta["brier"]),
            "gap_plugin": float(res_meta["gap_plugin"]),
            "gap_split": float(res_meta.get("gap_split", float("nan"))),
            "rhat_logq": float(res_meta.get("rhat_logq", float("nan"))),
            "wall_s_cert": float(res_meta.get("wall_seconds", float("nan"))),
            "source": str(c_json.relative_to(ROOT)),
            "ens_nll_seed0": float(s1_m["cloud"]["nll"]),
            "ens_ece_seed0": float(s1_m["cloud"]["ece_20"]),
            "wall_s_seed0": float(s1_m["wall_seconds"]),
        }
        cert_path.write_text(json.dumps(certs, indent=2, default=_json_default), encoding="utf-8")
        print(
            f"  [SAVED CERT {cert_key}] qz_nll={certs[cert_key]['qz_nll']:.5f} "
            f"ens_nll={certs[cert_key]['ens_nll_seed0']:.5f} gap={certs[cert_key]['gap_plugin']:.3e} "
            f"qz_ece={certs[cert_key]['qz_ece']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", choices=["senate", "house"], required=True)
    parser.add_argument("--only", choices=["traces", "certs", "both"], default="both")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.only in ("traces", "both"):
        run_traces(args.chamber)
    if args.only in ("certs", "both"):
        run_certs(args.chamber)

    update_manifest("datasets", f"rollcall_{args.chamber}_phase2", {
        "online_traces": f"results/paper_plots/rollcall/{args.chamber}_seed0_online_traces.json",
        "qz_certs": f"results/paper_plots/rollcall/{args.chamber}_seed0_qz_certs.json",
        "wall_s": float(time.perf_counter() - t_all),
    })
    print(f"\n[ROLL-CALL {args.chamber.upper()} ({args.only}) DONE in {(time.perf_counter() - t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
