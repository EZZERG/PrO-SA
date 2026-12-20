#!/usr/bin/env python3
"""Job 2 — 106th U.S. Senate Roll-Call (dim = 1,182, n_train = 42,222, lambda = n).

Clean, self-contained, per-task atomically saved & resumable entrypoint fulfilling
`markdowns/final_experiments_hopefully.md` (Job 2):

- Seeds: 10 independent 80/20 splits (`0..9` default via `--seeds`), `bpv = 1.0`, `lambda = n`.
  (Optional Appendix: `--include-house` runs 106th House `lambda = n`, `N in {1, 8, 16}`.)
- STRIDE (`N = 1`, `a = 2.0, b = 500`):
    * Verified kernel: `STRIDE-NRPT` (`NRPT-GHMC`, `N = 1, R = 96, n_inner = 2, L = 5`,
      blind prior `tau_0 = 0`, zero block moves, `T = 120k`, checkpoints at `30k, 60k, 120k`).
    * Fast matched-kernel STRIDE: `STRIDE (Block-EFP, N = 1)` with `s_it = 1` (`T = 20k` & `T = 200k`)
      + extra `s_it = 2` curve (`T = 100k`, matched `200k` transitions).
- Baselines (`T = 20k`):
    * Bayes: `IDEAL-1D` (k=1), `IDEAL-2D` (k=2), `DW-NOMINATE*` (ref).
    * Particle PrO: `PP-MCMC-Block` (`N = 1, 8, 16` + Seed-0 `N = 64`),
      `PP-MCMC-Joint` (`N = 1, 8, 16`), `MFLD` (`N = 1, 8, 16`).
- Certifier (`Block-NRPT`, `K = 4` ladders x `R = 44`, `n_keep = 3,000`, `z_floor = 1e-3`):
    * All 10 seeds: `STRIDE-NRPT (N=1, T=120k)`, `STRIDE (Block-EFP, N=1, s_it=1, T=200k)`,
      `PP-MCMC-Block (N=16)`, `PP-MCMC-Joint (N=16)`.
    * Seed 0 extras: `STRIDE-NRPT` `z_final` + `T=30k, 60k` checkpoints, `STRIDE Block-EFP`
      (`s_it=1 T=20k`, `s_it=2 T=100k`), `PP-MCMC-Block (N=1, N=64)`, `PP-MCMC-Joint (N=1)`.
- 5-Way Predictive Comparison (Seed 0):
    * `Q_{z_T}` vs `Q_{z_bar}` vs `last-iter (t=T)` vs `short-window (500)` vs `tail ([2T/3, T))`
      ensembles on `STRIDE-NRPT (N=1, T=120k)` (+ `Block-EFP` & `PP-MCMC-Block N=16`).
- Plot-data exports:
    * Online held-out NLL & coverage traces vs iteration AND pure GPU wall-clock (excl. JIT).
    * Final held-out predictive PMFs (`pi_hat_test`, `log_pi_yea`, `log_pi_nay`) and `>= 200`
      thinned posterior/tilt draws (`x_draws`, `beta_draws`, `alpha_draws`) + senator metadata.
    * Matched-kernel wall-clock timing logs on identical hardware.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pro_efp.config  # noqa: F401,E402  (strict IEEE float64 + deterministic XLA)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from final_experiments.common import (  # noqa: E402
    atomic_save_csv,
    atomic_save_json,
    atomic_save_npz,
    detect_hardware_info,
    is_complete,
    load_json,
    log,
    parse_seeds,
)
from pro_efp.rollcall.baselines import (  # noqa: E402
    evaluate_dw_nominate,
    run_or_load_pscl_ideal,
    select_distinct_ideal1d_draws,
)
from pro_efp.rollcall.block_gibbs import (  # noqa: E402
    BlockGibbsQzConfig,
    BlockNRPTConfig,
    run_qz_block_gibbs,
    run_qz_block_nrpt,
)
from pro_efp.rollcall.data import RollcallDataset, load_rollcall_dataset, write_train_matrix_csv  # noqa: E402
from pro_efp.rollcall.efp_block import BlockEFPConfig, run_block_efp  # noqa: E402
from pro_efp.rollcall.eval import compute_full_stage1_metrics, contested_consensus_masks  # noqa: E402
from pro_efp.rollcall.ps_mcmc import (  # noqa: E402
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
)
from pro_efp.rollcall.pt_efp import (  # noqa: E402
    RollcallPTEFPConfig,
    build_rollcall_diag_precond,
    run_rollcall_pt_efp_ghmc,
)
from pro_efp.rollcall.solvers import MFLDConfig, run_mfld  # noqa: E402


R_SCRIPT = REPO_ROOT / "src" / "pro_efp" / "rollcall" / "run_pscl_ideal.R"
ROLLCALL_DATA_DIR = REPO_ROOT / "data" / "rollcall"

# Frozen Alg-1 step sizes used to set MFLD h = 0.5 * eps^2 identically across splits
MFLD_EPS_BY_CHAMBER = {
    "senate": 0.2674574587690604,
    "house": 0.26257049318084785,
}


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def _load_member_metadata(chamber: str, ds: RollcallDataset) -> Dict[str, np.ndarray]:
    prefix = "S106" if chamber == "senate" else "H106"
    ch_cap = "Senate" if chamber == "senate" else "House"
    mem = pd.read_csv(ROLLCALL_DATA_DIR / f"{prefix}_members.csv")
    mem = mem[(mem["congress"] == 106) & (mem["chamber"] == ch_cap)].drop_duplicates("icpsr").set_index("icpsr")
    return {
        "leg_names": np.array([str(mem.loc[int(ic), "bioname"]) for ic in ds.icpsr_ids], dtype=object),
        "leg_party": np.array([int(mem.loc[int(ic), "party_code"]) for ic in ds.icpsr_ids], dtype=np.int32),
        "leg_state": np.array([str(mem.loc[int(ic), "state_abbrev"]) for ic in ds.icpsr_ids], dtype=object),
        "leg_icpsr": np.asarray(ds.icpsr_ids, dtype=np.int64),
        "leg_dim1": np.array([float(mem.loc[int(ic), "nominate_dim1"]) for ic in ds.icpsr_ids], dtype=np.float64),
        "leg_dim2": np.array([float(mem.loc[int(ic), "nominate_dim2"]) for ic in ds.icpsr_ids], dtype=np.float64),
    }


def _launch_parallel_pscl_ideal(
    chamber: str,
    seeds: List[int],
    out_dir: Path,
    *,
    bpv: float = 1.0,
    maxiter: int = 100_000,
    burnin: int = 20_000,
    thin: int = 100,
    max_workers: int = 8,
) -> None:
    """Spawn missing R `pscl::ideal` 1D & 2D jobs concurrently on CPU before GPU work."""
    jobs: List[Tuple[int, int, Path, Path]] = []
    for s in seeds:
        ds = load_rollcall_dataset(chamber=chamber, data_dir=ROLLCALL_DATA_DIR, seed=s)
        sdir = out_dir / chamber / f"seed{s}"
        for d in (1, 2):
            idir = sdir / f"pscl_ideal_{d}d"
            if is_complete([idir / "meta.json", idir / "x_draws.bin", idir / "beta_draws.bin"]):
                continue
            idir.mkdir(parents=True, exist_ok=True)
            train_csv = idir / "train_votes.csv"
            write_train_matrix_csv(ds, train_csv)
            jobs.append((s, d, train_csv, idir))

    if not jobs:
        log(f"[{chamber}] All pscl::ideal 1D/2D fits cached — skipping R launch.")
        return

    n_par = max(1, min(int(max_workers), len(jobs), os.cpu_count() or 4))
    log(f"[{chamber}] Launching {len(jobs)} pscl::ideal R jobs (concurrency={n_par}, maxiter={maxiter})...")
    running: List[Tuple[int, int, subprocess.Popen]] = []
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < n_par:
            s, d, train_csv, idir = queue.pop(0)
            cmd = [
                "Rscript", str(R_SCRIPT),
                str(train_csv), str(idir),
                str(d), str(maxiter), str(burnin), str(thin), str(bpv), str(s),
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            running.append((s, d, proc))
        next_running = []
        for s, d, proc in running:
            ret = proc.poll()
            if ret is None:
                next_running.append((s, d, proc))
            else:
                out_txt = proc.stdout.read() if proc.stdout else ""
                if ret != 0:
                    raise RuntimeError(f"pscl::ideal failed (chamber={chamber}, seed={s}, d={d}, rc={ret}):\n{out_txt}")
                log(f"  [{chamber}] pscl::ideal d={d} seed={s} finished.")
        running = next_running
        if running:
            time.sleep(0.5)


def _save_solver_artifacts(
    seed_dir: Path,
    slug: str,
    meta: Dict[str, Any],
    arrays: Dict[str, Any],
    trace: Optional[List[Dict[str, Any]]] = None,
) -> None:
    atomic_save_npz(seed_dir / f"{slug}_arrays.npz", **arrays)
    if trace is not None:
        atomic_save_json(seed_dir / f"{slug}_trace.json", trace)
    atomic_save_json(seed_dir / f"{slug}_meta.json", meta)


def _eval_and_pack_metrics(
    ds: RollcallDataset,
    pi: np.ndarray,
    lpy: np.ndarray,
    lpn: np.ndarray,
    lpt: np.ndarray,
    ref_nll_vec: np.ndarray,
    is_cont: np.ndarray,
    is_cons: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    return compute_full_stage1_metrics(ds, pi, lpy, lpn, lpt, ref_nll_vec, is_cont, is_cons, boot_seed=seed)


# ---------------------------------------------------------------------------
# Per-Seed Senate Runner (Fit + Certify + 5-Way)
# ---------------------------------------------------------------------------


def run_chamber_seed(
    chamber: str,
    seed: int,
    out_dir: Path,
    *,
    smoke: bool,
    stage: str,
) -> None:
    """Run all fits and certifications for one `(chamber, seed)` with atomic per-task save & resume."""
    t_seed = time.perf_counter()
    ds = load_rollcall_dataset(chamber=chamber, data_dir=ROLLCALL_DATA_DIR, seed=seed)
    seed_dir = out_dir / chamber / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    is_cont, is_cons = contested_consensus_masks(ds)
    is_senate = (chamber == "senate")

    # Hyperparameters (Production vs --smoke)
    if smoke:
        T_base = 60
        T_nrpt = 120
        nrpt_ckpts = (60, 120)
        nrpt_rungs = 8
        nrpt_ramp, nrpt_adapt = 20, 40
        T_blk_long = 120
        T_blk_s2 = 60
        blk_ramp, blk_adapt = 20, 40
        short_win = 20
        chunk_sz = 20
        cert_K, cert_R, cert_ad_rds, cert_ad_st, cert_wu, cert_keep, cert_chunk = 2, 8, 1, 20, 20, 40, 20
        ideal_maxiter, ideal_burnin, ideal_thin = 2_000, 400, 10
        n_save_draws_rep = 20
        n_save_tail = 20
    else:
        T_base = 20_000
        T_nrpt = 120_000
        nrpt_ckpts = (30_000, 60_000, 120_000)
        nrpt_rungs = 96
        nrpt_ramp, nrpt_adapt = 3_000, 12_000
        T_blk_long = 200_000
        T_blk_s2 = 100_000
        blk_ramp, blk_adapt = 4_000, 10_000
        short_win = 500
        chunk_sz = 100
        cert_K, cert_R, cert_ad_rds, cert_ad_st, cert_wu, cert_keep, cert_chunk = 4, 44, 3, 120, 200, 3_000, 100
        ideal_maxiter, ideal_burnin, ideal_thin = 100_000, 20_000, 100
        n_save_draws_rep = 200 if seed == 0 else 0  # 4 * 200 = 800 draws on Seed 0
        n_save_tail = 400 if seed == 0 else 0

    block_every = 2 if is_senate else 4
    hmc_L = 8 if is_senate else 4
    mfld_eps = MFLD_EPS_BY_CHAMBER[chamber]

    log(f"\n=== [{chamber.upper()} | seed={seed}] I={ds.I}, J={ds.J}, dim={ds.I + 2 * ds.J}, n_tr={ds.n_train}, n_te={ds.n_test} ===")

    # 1. Load / Run Bayes Baselines (IDEAL-1D, IDEAL-2D, DW-NOMINATE*)
    ideal1d = run_or_load_pscl_ideal(
        ds, seed_dir / "pscl_ideal_1d", d=1, bpv=1.0,
        maxiter=ideal_maxiter, burnin=ideal_burnin, thin=ideal_thin, seed=seed,
    )
    ideal2d = run_or_load_pscl_ideal(
        ds, seed_dir / "pscl_ideal_2d", d=2, bpv=1.0,
        maxiter=ideal_maxiter, burnin=ideal_burnin, thin=ideal_thin, seed=seed,
    )
    dw = evaluate_dw_nominate(ds)
    ref_nll_vec = -np.asarray(ideal1d["log_p_true_test"], dtype=np.float64)
    m_inv = ideal1d["M_inv"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=min(400, ideal1d["x_draws"].shape[0]), offset=0)

    # Save baseline metrics JSON + raw test predictions NPZ atomically (all seeds!)
    base_metrics_path = seed_dir / "baselines_meta.json"
    base_preds_path = seed_dir / "baselines_preds.npz"
    if not is_complete([base_metrics_path, base_preds_path]):
        b_meta = {
            "seed": int(seed), "chamber": chamber, "I": int(ds.I), "J": int(ds.J),
            "dim": int(ds.I + 2 * ds.J), "n_train": int(ds.n_train), "n_test": int(ds.n_test),
            "lam": float(ds.n_train),
            "ideal_1d": {
                "wall_seconds": float(ideal1d["wall_seconds"]),
                "metrics": _eval_and_pack_metrics(
                    ds, ideal1d["pi_hat_test"], ideal1d["log_pi_yea_test"],
                    ideal1d["log_pi_nay_test"], ideal1d["log_p_true_test"],
                    ref_nll_vec, is_cont, is_cons, seed,
                ),
            },
            "ideal_2d": {
                "wall_seconds": float(ideal2d["wall_seconds"]),
                "metrics": _eval_and_pack_metrics(
                    ds, ideal2d["pi_hat_test"], ideal2d["log_pi_yea_test"],
                    ideal2d["log_pi_nay_test"], ideal2d["log_p_true_test"],
                    ref_nll_vec, is_cont, is_cons, seed,
                ),
            },
            "dw_nominate": {
                "wall_seconds": None,
                "metrics": _eval_and_pack_metrics(
                    ds, dw["pi_hat_test_clipped"], dw["log_pi_yea_test"],
                    dw["log_pi_nay_test"], dw["log_p_true_test"],
                    ref_nll_vec, is_cont, is_cons, seed,
                ),
            },
        }
        atomic_save_npz(
            base_preds_path,
            y_test=np.asarray(ds.test_y, dtype=np.int8),
            i_test=np.asarray(ds.test_i, dtype=np.int32),
            j_test=np.asarray(ds.test_j, dtype=np.int32),
            ideal1d_pi_hat_test=np.asarray(ideal1d["pi_hat_test"], dtype=np.float64),
            ideal1d_log_pi_yea_test=np.asarray(ideal1d["log_pi_yea_test"], dtype=np.float64),
            ideal1d_log_pi_nay_test=np.asarray(ideal1d["log_pi_nay_test"], dtype=np.float64),
            ideal1d_log_p_true_test=np.asarray(ideal1d["log_p_true_test"], dtype=np.float64),
            ideal2d_pi_hat_test=np.asarray(ideal2d["pi_hat_test"], dtype=np.float64),
            ideal2d_log_pi_yea_test=np.asarray(ideal2d["log_pi_yea_test"], dtype=np.float64),
            ideal2d_log_pi_nay_test=np.asarray(ideal2d["log_pi_nay_test"], dtype=np.float64),
            ideal2d_log_p_true_test=np.asarray(ideal2d["log_p_true_test"], dtype=np.float64),
            dw_pi_hat_test=np.asarray(dw["pi_hat_test_clipped"], dtype=np.float64),
            dw_log_pi_yea_test=np.asarray(dw["log_pi_yea_test"], dtype=np.float64),
            dw_log_pi_nay_test=np.asarray(dw["log_pi_nay_test"], dtype=np.float64),
            dw_log_p_true_test=np.asarray(dw["log_p_true_test"], dtype=np.float64),
        )
        atomic_save_json(base_metrics_path, b_meta)

    # =========================================================================
    # STAGE A: SOLVER FITS
    # =========================================================================
    if stage in ("all", "fit"):
        # ---- A1. STRIDE-NRPT (Verified universal kernel: R=96, n_inner=2, L=5, tau_0=0, T=120k) ----
        if is_senate:
            slug = f"stride_nrpt_N1_T{T_nrpt // 1000}k" if not smoke else f"stride_nrpt_N1_T{T_nrpt}"
            if not is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
                log(f"  [Fit] {slug} (seed={seed})...")
                d_precond = build_rollcall_diag_precond(ds, ref_draws=ideal_pool, item_prec=1.0, n_prior_mc=32, seed=seed)
                cfg = RollcallPTEFPConfig(
                    n_cold=1, n_rungs=nrpt_rungs, tau_min=0.0, n_iters=T_nrpt,
                    l_lf=5, n_inner=2, gamma_mom=0.0, step_jitter=0.15, target_accept=0.65,
                    adapt_ladder=True, n_ladder_rounds=5, adapt_sigma=True,
                    lam_scale=1.0, lam_ramp_start=0.20,
                    t_ramp_steps=nrpt_ramp, t_adapt_steps=nrpt_adapt,
                    short_window=short_win, checkpoint_steps=nrpt_ckpts,
                    n_save_tail_draws=n_save_tail,
                    z_floor=1e-3, z0_floor=0.05, gain_c=2.0, gain_beta=1.0, gain_b=500.0,
                    item_prec=1.0, init_mode="prior", ladder_block=4,
                    chunk_size=chunk_sz, log_every=max(chunk_sz, T_nrpt // 12), seed=seed,
                )
                res = run_rollcall_pt_efp_ghmc(ds, d_precond, bayes_init_draws=ideal_pool, config=cfg, record_online_trace=True)
                m_tail = _eval_and_pack_metrics(
                    ds, res["bank_pi_hat_test"], res["bank_log_pi_yea_test"],
                    res["bank_log_pi_nay_test"], res["bank_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
                )
                m_short = _eval_and_pack_metrics(
                    ds, res["short_pi_hat_test"], res["short_log_pi_yea_test"],
                    res["short_log_pi_nay_test"], res["short_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
                )
                m_snap = _eval_and_pack_metrics(
                    ds, res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                    res["snap_log_pi_nay_test"], res["snap_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
                )
                meta = {
                    "slug": slug, "kind": "stride_nrpt", "method": "STRIDE-NRPT", "N": 1, "T": int(T_nrpt),
                    "R": int(nrpt_rungs), "n_inner": 2, "L": 5, "s_it": 1, "seed": int(seed),
                    "gain_a": 2.0, "gain_b": 500.0,
                    "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                    "acc_cold_tail": float(res["acc_cold_tail"]),
                    "min_swap_tail": float(res["min_swap_tail"]), "mean_swap_tail": float(res["mean_swap_tail"]),
                    "round_trips_tail": int(res["round_trips_tail"]), "drift_DL": float(res["drift_DL"]),
                    "taus_frozen": res.get("taus_frozen"),
                    "step_size_cold_frozen": float(res.get("step_size_cold_frozen", float("nan"))),
                    "metrics_tail": m_tail, "metrics_short": m_short, "metrics_snap": m_snap,
                    "checkpoints_summary": {},
                }
                arrs: Dict[str, Any] = {
                    "z_bar_obs": res["z_bar_obs"], "log_z_bar_obs": res["log_z_bar_obs"],
                    "z_final_obs": res["z_final_obs"], "log_z_final_obs": res["log_z_final_obs"],
                    "taus_frozen": np.asarray(res.get("taus_frozen", []), dtype=np.float64),
                    "bank_pi_hat_test": res["bank_pi_hat_test"],
                    "bank_log_pi_yea_test": res["bank_log_pi_yea_test"],
                    "bank_log_pi_nay_test": res["bank_log_pi_nay_test"],
                    "bank_log_p_true_test": res["bank_log_p_true_test"],
                    "short_pi_hat_test": res["short_pi_hat_test"],
                    "short_log_pi_yea_test": res["short_log_pi_yea_test"],
                    "short_log_pi_nay_test": res["short_log_pi_nay_test"],
                    "short_log_p_true_test": res["short_log_p_true_test"],
                    "snap_pi_hat_test": res["snap_pi_hat_test"],
                    "snap_log_pi_yea_test": res["snap_log_pi_yea_test"],
                    "snap_log_pi_nay_test": res["snap_log_pi_nay_test"],
                    "snap_log_p_true_test": res["snap_log_p_true_test"],
                    "final_bank": res["final_bank"],
                }
                if "tail_x_draws" in res:
                    arrs["tail_x_draws"] = res["tail_x_draws"]
                    arrs["tail_beta_draws"] = res["tail_beta_draws"]
                    arrs["tail_alpha_draws"] = res["tail_alpha_draws"]
                # Persist each checkpoint (30k, 60k, 120k) atomically too!
                for c_st, cd in (res.get("checkpoints") or {}).items():
                    c_tag = f"T{c_st // 1000}k" if not smoke else f"T{c_st}"
                    c_slug = f"stride_nrpt_N1_{c_tag}_ckpt"
                    m_c = _eval_and_pack_metrics(
                        ds, cd["bank_pi_hat_test"], cd["bank_log_pi_yea_test"],
                        cd["bank_log_pi_nay_test"], cd["bank_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
                    )
                    meta["checkpoints_summary"][str(c_st)] = {
                        "step": int(c_st), "gpu_wall_seconds": float(cd["gpu_wall_seconds"]),
                        "drift_DL": float(cd["drift_DL"]), "tail_nll": float(m_c["nll"]),
                        "pit_cov80": float(m_c["pit_cov80"]), "pit_cov90": float(m_c["pit_cov90"]),
                    }
                    atomic_save_npz(
                        seed_dir / f"{c_slug}_arrays.npz",
                        z_bar_obs=cd["z_bar_obs"], log_z_bar_obs=cd["log_z_bar_obs"],
                        z_final_obs=cd["z_final_obs"], log_z_final_obs=cd["log_z_final_obs"],
                        bank_pi_hat_test=cd["bank_pi_hat_test"], bank_log_pi_yea_test=cd["bank_log_pi_yea_test"],
                        bank_log_pi_nay_test=cd["bank_log_pi_nay_test"], bank_log_p_true_test=cd["bank_log_p_true_test"],
                        short_pi_hat_test=cd["short_pi_hat_test"], short_log_pi_yea_test=cd["short_log_pi_yea_test"],
                        short_log_pi_nay_test=cd["short_log_pi_nay_test"], short_log_p_true_test=cd["short_log_p_true_test"],
                        snap_pi_hat_test=cd["snap_pi_hat_test"], snap_log_pi_yea_test=cd["snap_log_pi_yea_test"],
                        snap_log_pi_nay_test=cd["snap_log_pi_nay_test"], snap_log_p_true_test=cd["snap_log_p_true_test"],
                        final_bank=cd["final_bank"],
                    )
                _save_solver_artifacts(seed_dir, slug, meta, arrs, trace=res["online_trace"])
                del res
                gc.collect()
            else:
                log(f"  [Skip] {slug} (seed={seed}) already complete.")

        # ---- A2. STRIDE (Block-EFP): Senate N in {1, 8, 16} (+ N=1 long 200k & s_it=2 100k); House N=16 only ----
        if is_senate:
            blk_runs = [
                (1, T_base, 1, f"stride_block_N1_T{T_base // 1000}k" if not smoke else f"stride_block_N1_T{T_base}"),
                (1, T_blk_long, 1, f"stride_block_N1_s1_T{T_blk_long // 1000}k" if not smoke else f"stride_block_N1_s1_T{T_blk_long}"),
                (1, T_blk_s2, 2, f"stride_block_N1_s2_T{T_blk_s2 // 1000}k" if not smoke else f"stride_block_N1_s2_T{T_blk_s2}"),
            ] + [
                (N_s, T_base, 1, f"stride_block_N{N_s}_T{T_base // 1000}k" if not smoke else f"stride_block_N{N_s}_T{T_base}")
                for N_s in ([8] if smoke else [8, 16])
            ]
        else:
            blk_runs = [
                (N_h, T_base, 1, f"stride_block_N{N_h}_T{T_base // 1000}k" if not smoke else f"stride_block_N{N_h}_T{T_base}")
                for N_h in ([8] if smoke else [16])
            ]

        for N_b, T_b, sit_b, slug in blk_runs:
            if is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
                log(f"  [Skip] {slug} (seed={seed}) already complete.")
                continue
            log(f"  [Fit] {slug} (N={N_b}, T={T_b}, s_it={sit_b}, seed={seed})...")
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_b, offset=0)
            cfg = BlockEFPConfig(
                n_particles=N_b, n_iters=T_b, n_cont_iters=0,
                short_avg_window=short_win, block_every=block_every, s_it=sit_b,
                hmc_leapfrog=hmc_L, target_accept=0.80, lam_scale=1.0,
                lam_ramp_start=0.30, t_ramp_steps=blk_ramp, t_adapt_end_steps=blk_adapt,
                z_floor=1e-3, z0_floor=0.05, gain_a=2.0, gain_b=500.0, gain_power=1.0,
                item_prec=1.0, n_grid=512, grid_chunk=64, particle_block=min(N_b, 8),
                use_n1_barrier=True, chunk_size=chunk_sz, log_every=max(chunk_sz, T_b // 10),
                n_save_tail_draws=(n_save_tail if (N_b == 1 and T_b >= T_blk_s2) else 0),
                seed=seed,
            )
            res = run_block_efp(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            m_tail = _eval_and_pack_metrics(
                ds, res["bank_pi_hat_test"], res["bank_log_pi_yea_test"],
                res["bank_log_pi_nay_test"], res["bank_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_short = _eval_and_pack_metrics(
                ds, res["short_pi_hat_test"], res["short_log_pi_yea_test"],
                res["short_log_pi_nay_test"], res["short_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_snap = _eval_and_pack_metrics(
                ds, res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                res["snap_log_pi_nay_test"], res["snap_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            meta = {
                "slug": slug, "kind": "stride_block", "method": f"STRIDE (Block, s_it={sit_b})",
                "N": int(N_b), "T": int(T_b), "s_it": int(sit_b), "seed": int(seed),
                "gain_a": 2.0, "gain_b": 500.0,
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                "step_size_frozen": float(res["step_size_frozen"]),
                "z_bar_min": float(res["z_bar_min"]), "n_z_bar_floored": int(res["n_z_bar_floored"]),
                "metrics_tail": m_tail, "metrics_short": m_short, "metrics_snap": m_snap,
            }
            arrs = {
                "z_bar_obs": res["z_bar_obs"], "log_z_bar_obs": res["log_z_bar_obs"],
                "z_final_obs": res["z_final_obs"], "log_z_final_obs": res["log_z_final_obs"],
                "bank_pi_hat_test": res["bank_pi_hat_test"], "bank_log_pi_yea_test": res["bank_log_pi_yea_test"],
                "bank_log_pi_nay_test": res["bank_log_pi_nay_test"], "bank_log_p_true_test": res["bank_log_p_true_test"],
                "short_pi_hat_test": res["short_pi_hat_test"], "short_log_pi_yea_test": res["short_log_pi_yea_test"],
                "short_log_pi_nay_test": res["short_log_pi_nay_test"], "short_log_p_true_test": res["short_log_p_true_test"],
                "snap_pi_hat_test": res["snap_pi_hat_test"], "snap_log_pi_yea_test": res["snap_log_pi_yea_test"],
                "snap_log_pi_nay_test": res["snap_log_pi_nay_test"], "snap_log_p_true_test": res["snap_log_p_true_test"],
                "final_bank": res["final_bank"],
            }
            if "tail_x_draws" in res:
                arrs["tail_x_draws"] = res["tail_x_draws"]
                arrs["tail_beta_draws"] = res["tail_beta_draws"]
                arrs["tail_alpha_draws"] = res["tail_alpha_draws"]
            _save_solver_artifacts(seed_dir, slug, meta, arrs, trace=res["online_trace"])
            del res
            gc.collect()

        # ---- A3. PP-MCMC-Block (Senate N in {8, 16} + Seed-0 N=64; House N=16 only; no N=1) ----
        base_Ns = ([8] if smoke else ([8, 16] if is_senate else [16]))
        pp_blk_Ns = list(base_Ns) + ([64] if (is_senate and seed == 0 and not smoke) else ([16] if (is_senate and seed == 0 and smoke) else []))
        for N_p in pp_blk_Ns:
            slug = f"pp_block_N{N_p}_T{T_base // 1000}k" if not smoke else f"pp_block_N{N_p}_T{T_base}"
            if is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
                log(f"  [Skip] {slug} (seed={seed}) already complete.")
                continue
            log(f"  [Fit] {slug} (seed={seed})...")
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_p, offset=0)
            cfg = PSMCMCBlockConfig(
                n_particles=N_p, n_sweeps=T_base, lam_scale=1.0,
                block_every=block_every, hmc_leapfrog=hmc_L, target_accept=0.80,
                adapt_frac=0.25, tail_frac=1.0 / 3.0, short_window=short_win,
                item_prec=1.0, n_grid=512, grid_chunk=64,
                chunk_size=chunk_sz, log_every=max(chunk_sz, T_base // 10), seed=seed,
            )
            res = run_ps_mcmc_block(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            m_tail = _eval_and_pack_metrics(
                ds, res["bank_pi_hat_test"], res["bank_log_pi_yea_test"],
                res["bank_log_pi_nay_test"], res["bank_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_short = _eval_and_pack_metrics(
                ds, res["short_pi_hat_test"], res["short_log_pi_yea_test"],
                res["short_log_pi_nay_test"], res["short_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_snap = _eval_and_pack_metrics(
                ds, res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                res["snap_log_pi_nay_test"], res["snap_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            meta = {
                "slug": slug, "kind": "pp_block", "method": "PP-MCMC (Block)",
                "N": int(N_p), "T": int(T_base), "seed": int(seed),
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                "step_size_frozen": float(res["step_size_frozen"]), "z_bar_min": float(res["z_bar_min"]),
                "metrics_tail": m_tail, "metrics_short": m_short, "metrics_snap": m_snap,
            }
            arrs = {
                "z_bar_obs": res["z_bar_obs"], "log_z_bar_obs": res["log_z_bar_obs"],
                "z_final_obs": res["z_final_obs"], "log_z_final_obs": res["log_z_final_obs"],
                "bank_pi_hat_test": res["bank_pi_hat_test"], "bank_log_pi_yea_test": res["bank_log_pi_yea_test"],
                "bank_log_pi_nay_test": res["bank_log_pi_nay_test"], "bank_log_p_true_test": res["bank_log_p_true_test"],
                "short_pi_hat_test": res["short_pi_hat_test"], "short_log_pi_yea_test": res["short_log_pi_yea_test"],
                "short_log_pi_nay_test": res["short_log_pi_nay_test"], "short_log_p_true_test": res["short_log_p_true_test"],
                "snap_pi_hat_test": res["snap_pi_hat_test"], "snap_log_pi_yea_test": res["snap_log_pi_yea_test"],
                "snap_log_pi_nay_test": res["snap_log_pi_nay_test"], "snap_log_p_true_test": res["snap_log_p_true_test"],
                "final_bank": res["final_bank"],
            }
            _save_solver_artifacts(seed_dir, slug, meta, arrs, trace=res["online_trace"])
            del res
            gc.collect()

        # ---- A4. PP-MCMC-Joint (Senate N in {8, 16}; House N=16 only; no N=1) ----
        for N_j in base_Ns:
            slug = f"pp_joint_N{N_j}_T{T_base // 1000}k" if not smoke else f"pp_joint_N{N_j}_T{T_base}"
            if is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
                log(f"  [Skip] {slug} (seed={seed}) already complete.")
                continue
            log(f"  [Fit] {slug} (seed={seed})...")
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_j, offset=0)
            cfg = PSMCMCJointConfig(
                n_particles=N_j, n_iters=T_base, lam_scale=1.0,
                hmc_leapfrog=hmc_L, target_accept=0.75, adapt_frac=0.25, tail_frac=1.0 / 3.0,
                short_window=short_win, item_prec=1.0, particle_block=min(N_j, 8),
                chunk_size=chunk_sz, log_every=max(chunk_sz, T_base // 10), seed=seed,
            )
            res = run_ps_mcmc_joint(ds, init_N, m_inv, config=cfg, record_online_trace=True)
            m_tail = _eval_and_pack_metrics(
                ds, res["bank_pi_hat_test"], res["bank_log_pi_yea_test"],
                res["bank_log_pi_nay_test"], res["bank_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_short = _eval_and_pack_metrics(
                ds, res["short_pi_hat_test"], res["short_log_pi_yea_test"],
                res["short_log_pi_nay_test"], res["short_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_snap = _eval_and_pack_metrics(
                ds, res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                res["snap_log_pi_nay_test"], res["snap_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            meta = {
                "slug": slug, "kind": "pp_joint", "method": "PP-MCMC (Joint)",
                "N": int(N_j), "T": int(T_base), "seed": int(seed),
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                "step_size_frozen": float(res["step_size_frozen"]), "z_bar_min": float(res["z_bar_min"]),
                "metrics_tail": m_tail, "metrics_short": m_short, "metrics_snap": m_snap,
            }
            arrs = {
                "z_bar_obs": res["z_bar_obs"], "log_z_bar_obs": res["log_z_bar_obs"],
                "z_final_obs": res["z_final_obs"], "log_z_final_obs": res["log_z_final_obs"],
                "bank_pi_hat_test": res["bank_pi_hat_test"], "bank_log_pi_yea_test": res["bank_log_pi_yea_test"],
                "bank_log_pi_nay_test": res["bank_log_pi_nay_test"], "bank_log_p_true_test": res["bank_log_p_true_test"],
                "short_pi_hat_test": res["short_pi_hat_test"], "short_log_pi_yea_test": res["short_log_pi_yea_test"],
                "short_log_pi_nay_test": res["short_log_pi_nay_test"], "short_log_p_true_test": res["short_log_p_true_test"],
                "snap_pi_hat_test": res["snap_pi_hat_test"], "snap_log_pi_yea_test": res["snap_log_pi_yea_test"],
                "snap_log_pi_nay_test": res["snap_log_pi_nay_test"], "snap_log_p_true_test": res["snap_log_p_true_test"],
                "final_bank": res["final_bank"],
            }
            _save_solver_artifacts(seed_dir, slug, meta, arrs, trace=res["online_trace"])
            del res
            gc.collect()

        # ---- A5. MFLD (Senate N in {8, 16}; House N=16 only; no N=1) ----
        for N_m in base_Ns:
            slug = f"mfld_N{N_m}_T{T_base // 1000}k" if not smoke else f"mfld_N{N_m}_T{T_base}"
            if is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
                log(f"  [Skip] {slug} (seed={seed}) already complete.")
                continue
            log(f"  [Fit] {slug} (seed={seed})...")
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_m, offset=0)
            cfg = MFLDConfig(
                n_particles=N_m, n_iters=T_base, item_prec=1.0, lam_scale=1.0,
                chunk_size=chunk_sz, log_every=max(chunk_sz, T_base // 10),
                particle_block=min(N_m, 8), seed=seed,
            )
            res = run_mfld(ds, init_N, m_inv, eps_alg1=mfld_eps, config=cfg, record_online_trace=True)
            m_tail = _eval_and_pack_metrics(
                ds, res["pi_hat_test"], res["log_pi_yea_test"],
                res["log_pi_nay_test"], res["log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            m_snap = _eval_and_pack_metrics(
                ds, res["snap_pi_hat_test"], res["snap_log_pi_yea_test"],
                res["snap_log_pi_nay_test"], res["snap_log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            fb = res["final_bank"]
            fb_flat = np.concatenate([fb["x"], fb["beta"], fb["alpha"]], axis=1)
            meta = {
                "slug": slug, "kind": "mfld", "method": "MFLD",
                "N": int(N_m), "T": int(T_base), "seed": int(seed),
                "h_used": float(res["h_used"]), "h_halved": bool(res["h_halved"]),
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                "metrics_tail": m_tail, "metrics_snap": m_snap,
            }
            arrs = {
                "z_bar_obs": res["z_obs"], "log_z_bar_obs": res["log_z_obs"],
                "bank_pi_hat_test": res["pi_hat_test"], "bank_log_pi_yea_test": res["log_pi_yea_test"],
                "bank_log_pi_nay_test": res["log_pi_nay_test"], "bank_log_p_true_test": res["log_p_true_test"],
                "snap_pi_hat_test": res["snap_pi_hat_test"], "snap_log_pi_yea_test": res["snap_log_pi_yea_test"],
                "snap_log_pi_nay_test": res["snap_log_pi_nay_test"], "snap_log_p_true_test": res["snap_log_p_true_test"],
                "final_bank": fb_flat,
            }
            _save_solver_artifacts(seed_dir, slug, meta, arrs, trace=res["online_trace"])
            del res
            gc.collect()

    # =========================================================================
    # STAGE B: POST-HOC CERTIFICATION (`Block-NRPT`, K=4 ladders x R=44)
    # =========================================================================
    if stage in ("all", "cert") and is_senate:
        s_nrpt = f"stride_nrpt_N1_T{T_nrpt // 1000}k" if not smoke else f"stride_nrpt_N1_T{T_nrpt}"
        s_b20 = f"stride_block_N1_T{T_base // 1000}k" if not smoke else f"stride_block_N1_T{T_base}"
        s_b200 = f"stride_block_N1_s1_T{T_blk_long // 1000}k" if not smoke else f"stride_block_N1_s1_T{T_blk_long}"
        s_bs2 = f"stride_block_N1_s2_T{T_blk_s2 // 1000}k" if not smoke else f"stride_block_N1_s2_T{T_blk_s2}"
        n_hi = 8 if smoke else 16
        s_b16 = f"stride_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"stride_block_N{n_hi}_T{T_base}"
        s_pp16 = f"pp_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"pp_block_N{n_hi}_T{T_base}"
        s_pj16 = f"pp_joint_N{n_hi}_T{T_base // 1000}k" if not smoke else f"pp_joint_N{n_hi}_T{T_base}"
        s_pp64 = f"pp_block_N{16 if smoke else 64}_T{T_base // 1000}k" if not smoke else f"pp_block_N{16 if smoke else 64}_T{T_base}"

        # (cert_key, source_arrays_stem, z_field, save_draws_per_rep)
        cert_targets: List[Tuple[str, str, str, int]] = [
            (f"{s_nrpt}_zbar", s_nrpt, "log_z_bar_obs", n_save_draws_rep),
            (f"{s_b200}_zbar", s_b200, "log_z_bar_obs", n_save_draws_rep),
            (f"{s_b16}_zbar", s_b16, "log_z_bar_obs", n_save_draws_rep),
            (f"{s_pp16}_zbar", s_pp16, "log_z_bar_obs", n_save_draws_rep),
            (f"{s_pj16}_zbar", s_pj16, "log_z_bar_obs", (n_save_draws_rep if seed == 0 else 0)),
        ]
        if seed == 0:
            # Seed-0 extra certs: z_final (5-way), NRPT checkpoints (30k, 60k), Block-EFP s_it=1 T=20k & s_it=2 T=100k, PP N=64
            cert_targets.extend([
                (f"{s_nrpt}_zfinal", s_nrpt, "log_z_final_obs", n_save_draws_rep),
                (f"{s_b20}_zbar", s_b20, "log_z_bar_obs", 0),
                (f"{s_bs2}_zbar", s_bs2, "log_z_bar_obs", n_save_draws_rep),
                (f"{s_pp64}_zbar", s_pp64, "log_z_bar_obs", 0),
            ])
            for c_st in nrpt_ckpts[:-1]:
                c_tag = f"T{c_st // 1000}k" if not smoke else f"T{c_st}"
                c_stem = f"stride_nrpt_N1_{c_tag}_ckpt"
                cert_targets.append((f"stride_nrpt_N1_{c_tag}_zbar", c_stem, "log_z_bar_obs", 0))

        for c_idx, (cert_key, src_stem, z_field, n_save_rep) in enumerate(cert_targets):
            cert_json = seed_dir / f"cert_{cert_key}.json"
            cert_npz = seed_dir / f"cert_{cert_key}_arrays.npz"
            if is_complete([cert_json, cert_npz]):
                log(f"  [Skip Cert] {cert_key} (seed={seed}) already complete.")
                continue
            src_arr_p = seed_dir / f"{src_stem}_arrays.npz"
            if not src_arr_p.exists():
                log(f"  [Warn Cert] Source {src_arr_p.name} missing — skipping {cert_key}.")
                continue
            src_z = np.load(src_arr_p)
            log_z_vec = np.asarray(src_z[z_field], dtype=np.float64)
            src_meta_p = seed_dir / f"{src_stem}_meta.json"
            src_meta = load_json(src_meta_p) if src_meta_p.exists() else {}

            log(f"  [Cert Block-NRPT] {cert_key} (seed={seed}, K={cert_K}xR={cert_R}, keep={cert_keep})...")
            ccfg = BlockNRPTConfig(
                n_replicates=cert_K, n_temps=cert_R, tau_min=0.30,
                n_adapt_rounds=cert_ad_rds, n_adapt_steps_per_round=cert_ad_st,
                n_warmup_equil=cert_wu, n_keep=cert_keep,
                item_prec=1.0, lam_scale=1.0, z_floor=1e-3,
                n_grid=512, grid_chunk=64, rung_block=4, chunk_size=cert_chunk,
                n_save_draws_per_rep=n_save_rep,
                seed=seed * 100 + c_idx,
            )
            cres = run_qz_block_nrpt(
                ds, log_z_vec, config=ccfg, init_draws_pool=ideal_pool,
                ref_nll_ideal1d=ref_nll_vec, label=f"Block-NRPT[{cert_key}|s{seed}]",
            )
            full_m = _eval_and_pack_metrics(
                ds, cres["pi_hat_test"], cres["log_pi_yea_test"],
                cres["log_pi_nay_test"], cres["log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            c_meta = {
                "cert_key": cert_key, "source_slug": src_stem, "z_field": z_field,
                "seed": int(seed), "certifier": "Block-NRPT",
                "qz_nll": float(full_m["nll"]), "qz_ece": float(full_m["ece_20"]),
                "qz_rpit_ece": float(full_m["rpit_ece"]),
                "qz_pit_cov80": float(full_m["pit_cov80"]), "qz_pit_cov90": float(full_m["pit_cov90"]),
                "qz_leg_cov80": float(full_m["leg_cov80"]), "qz_leg_cov90": float(full_m["leg_cov90"]),
                "qz_rc_cov80": float(full_m["rc_cov80"]), "qz_rc_cov90": float(full_m["rc_cov90"]),
                "qz_brier": float(full_m["brier"]), "qz_acc": float(full_m["test_acc"]),
                "gap_plugin": float(cres["gap_plugin"]), "gap_floored": float(cres["gap_floored"]),
                "gap_split": float(cres["gap_split_prod"]),
                "gap_bias_corrected": float(cres["gap_bias_corrected"]),
                "plugin_bias_direct": float(cres["plugin_bias_direct"]),
                "gap_se": float(cres["gap_jk_se"]),
                "rhat_logq": float(cres["rhat_logq"]), "ess_logq": float(cres["ess_logq"]),
                "rhat_psi": float(cres["rhat_psi"]),
                "max_rhat_inv": float(cres["max_rhat_inv"]), "med_ess_inv": float(cres["med_ess_inv"]),
                "min_swap_rate": float(cres["min_swap_rate"]), "mean_swap_rate": float(cres["mean_swap_rate"]),
                "round_trips_per_rep": cres.get("round_trips_per_rep"),
                "total_round_trips": int(cres["total_round_trips"]),
                "taus_frozen": cres.get("taus"),
                "cert_wall_s": float(cres["wall_seconds"]),
                "ens_nll": float(src_meta.get("metrics_tail", {}).get("nll", float("nan"))),
                "ens_ece": float(src_meta.get("metrics_tail", {}).get("ece_20", float("nan"))),
                "wall_s": float(src_meta.get("gpu_wall_seconds", src_meta.get("wall_seconds", float("nan")))),
                "full_metrics": full_m,
            }
            c_arrs: Dict[str, Any] = {
                "mu_hat": cres["mu_hat"], "log_mu_hat": cres["log_mu_hat"],
                "pi_hat_test": cres["pi_hat_test"], "log_pi_yea_test": cres["log_pi_yea_test"],
                "log_pi_nay_test": cres["log_pi_nay_test"], "log_p_true_test": cres["log_p_true_test"],
            }
            if "x_draws" in cres:
                c_arrs["x_draws"] = cres["x_draws"]
                c_arrs["beta_draws"] = cres["beta_draws"]
                c_arrs["alpha_draws"] = cres["alpha_draws"]
            atomic_save_npz(cert_npz, **c_arrs)
            atomic_save_json(cert_json, c_meta)
            del cres
            gc.collect()

    elif stage in ("all", "cert") and (not is_senate) and seed == 0:
        # Optional Appendix House Seed-0 Prior-initialized Block-Gibbs reference cert (dagger)
        n_hi = 8 if smoke else 16
        for slug_h in [
            f"stride_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"stride_block_N{n_hi}_T{T_base}",
            f"pp_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"pp_block_N{n_hi}_T{T_base}",
        ]:
            cj = seed_dir / f"cert_{slug_h}_zbar.json"
            cn = seed_dir / f"cert_{slug_h}_zbar_arrays.npz"
            if is_complete([cj, cn]) or not (seed_dir / f"{slug_h}_arrays.npz").exists():
                continue
            lz_h = np.asarray(np.load(seed_dir / f"{slug_h}_arrays.npz")["log_z_bar_obs"], dtype=np.float64)
            bg_cfg = BlockGibbsQzConfig(
                n_chains=4 if smoke else 8, n_warmup=20 if smoke else 200,
                n_keep=40 if smoke else 1_500, sweeps_per_draw=1, item_prec=1.0,
                lam_scale=1.0, z_floor=1e-3, chunk_size=cert_chunk, seed=seed,
            )
            cres = run_qz_block_gibbs(ds, lz_h, init_draws=None, config=bg_cfg, ref_nll_ideal1d=ref_nll_vec, label=f"House-PriorBG[{slug_h}]")
            full_m = _eval_and_pack_metrics(
                ds, cres["pi_hat_test"], cres["log_pi_yea_test"],
                cres["log_pi_nay_test"], cres["log_p_true_test"], ref_nll_vec, is_cont, is_cons, seed,
            )
            atomic_save_npz(cn, pi_hat_test=cres["pi_hat_test"], log_pi_yea_test=cres["log_pi_yea_test"],
                            log_pi_nay_test=cres["log_pi_nay_test"], log_p_true_test=cres["log_p_true_test"])
            atomic_save_json(cj, {
                "cert_key": f"{slug_h}_zbar", "seed": 0, "certifier": "Prior-BG (dagger)",
                "qz_nll": float(full_m["nll"]), "gap_plugin": float(cres["gap_plugin"]),
                "gap_split": float(cres["gap_split_prod"]), "rhat_logq": float(cres["rhat_logq"]),
                "cert_wall_s": float(cres["wall_seconds"]), "full_metrics": full_m,
            })

    log(f"=== [{chamber.upper()} | seed={seed}] DONE in {time.perf_counter() - t_seed:.1f}s ===")


# ---------------------------------------------------------------------------
# Aggregation & Plot-Data Export (exact schemas for all paper figures)
# ---------------------------------------------------------------------------


def aggregate_chamber_exports(chamber: str, seeds: List[int], out_dir: Path, smoke: bool) -> None:
    log(f"\n=== [{chamber.upper()}] Aggregating multi-seed tables, online traces, certs, 5-way & Seed-0 diagnostics ===")
    ch_dir = out_dir / chamber
    per_seed_rows: List[Dict[str, Any]] = []
    online_traces: Dict[str, Any] = {"chamber": chamber, "lam_rule": "n", "seeds": {}}
    qz_certs: Dict[str, Any] = {"chamber": chamber, "certifier": "Block-NRPT", "seeds": {}}
    timing_rows: List[Dict[str, Any]] = []

    for s in seeds:
        sdir = ch_dir / f"seed{s}"
        bm_p = sdir / "baselines_meta.json"
        if not bm_p.exists():
            continue
        bm = load_json(bm_p)
        online_traces["seeds"][str(s)] = {
            "seed": int(s), "lam": float(bm["lam"]), "n_train": int(bm["n_train"]), "n_test": int(bm["n_test"]),
            "refs": {
                "ideal_1d_nll": float(bm["ideal_1d"]["metrics"]["nll"]),
                "ideal_2d_nll": float(bm["ideal_2d"]["metrics"]["nll"]),
                "dw_nominate_nll": float(bm["dw_nominate"]["metrics"]["nll"]),
            },
            "solvers": {},
        }
        qz_certs["seeds"][str(s)] = {}

        # Baseline rows
        for b_slug, b_name, b_key in [
            ("ideal_1d", "IDEAL-1D", "ideal_1d"),
            ("ideal_2d", "IDEAL-2D", "ideal_2d"),
            ("dw_nominate", "DW-NOMINATE*", "dw_nominate"),
        ]:
            m = bm[b_key]["metrics"]
            per_seed_rows.append({
                "chamber": chamber, "seed": int(s), "slug": b_slug, "method": b_name,
                "N": None, "T": None, "s_it": None,
                "nll": m["nll"], "delta_nll_vs_ideal1d": m["delta_nll_vs_ideal1d"],
                "nll_contested": m["nll_contested"], "nll_consensus": m["nll_consensus"],
                "brier": m["brier"], "acc": m["test_acc"], "ece20": m["ece_20"],
                "rpit_ece": m["rpit_ece"], "pit_cov80": m["pit_cov80"], "pit_cov90": m["pit_cov90"],
                "leg_cov80": m["leg_cov80"], "leg_cov90": m["leg_cov90"],
                "rc_cov80": m["rc_cov80"], "rc_cov90": m["rc_cov90"],
                "sr90": m["sr90"], "max_nll": m["max_nll"],
                "n_gt_5_nats": m["n_gt_5_nats"], "n_gt_10_nats": m["n_gt_10_nats"],
                "snap_nll": float("nan"), "short_nll": float("nan"),
                "wall_s": bm[b_key]["wall_seconds"], "gpu_wall_s": bm[b_key]["wall_seconds"],
            })

        # Solver rows & online traces
        for mp in sorted(sdir.glob("*_meta.json")):
            if mp.name == "baselines_meta.json":
                continue
            sm = load_json(mp)
            slug = sm["slug"]
            mt = sm["metrics_tail"]
            ms_sh = sm.get("metrics_short") or {}
            ms_sn = sm.get("metrics_snap") or {}
            per_seed_rows.append({
                "chamber": chamber, "seed": int(s), "slug": slug, "method": sm["method"],
                "N": sm.get("N"), "T": sm.get("T"), "s_it": sm.get("s_it", 1),
                "nll": mt["nll"], "delta_nll_vs_ideal1d": mt["delta_nll_vs_ideal1d"],
                "nll_contested": mt["nll_contested"], "nll_consensus": mt["nll_consensus"],
                "brier": mt["brier"], "acc": mt["test_acc"], "ece20": mt["ece_20"],
                "rpit_ece": mt["rpit_ece"], "pit_cov80": mt["pit_cov80"], "pit_cov90": mt["pit_cov90"],
                "leg_cov80": mt["leg_cov80"], "leg_cov90": mt["leg_cov90"],
                "rc_cov80": mt["rc_cov80"], "rc_cov90": mt["rc_cov90"],
                "sr90": mt["sr90"], "max_nll": mt["max_nll"],
                "n_gt_5_nats": mt["n_gt_5_nats"], "n_gt_10_nats": mt["n_gt_10_nats"],
                "snap_nll": ms_sn.get("nll", float("nan")),
                "short_nll": ms_sh.get("nll", float("nan")),
                "wall_s": sm.get("wall_seconds", float("nan")),
                "gpu_wall_s": sm.get("gpu_wall_seconds", sm.get("wall_seconds", float("nan"))),
            })
            tr_p = sdir / f"{slug}_trace.json"
            if tr_p.exists():
                online_traces["seeds"][str(s)]["solvers"][slug] = {
                    "slug": slug, "kind": sm["kind"], "N": sm.get("N"), "T": sm.get("T"),
                    "s_it": sm.get("s_it", 1),
                    "wall_seconds": sm.get("wall_seconds"), "gpu_wall_seconds": sm.get("gpu_wall_seconds"),
                    "final_ens_nll": mt["nll"],
                    "trace": load_json(tr_p),
                }

        # Certifier records
        for cp in sorted(sdir.glob("cert_*.json")):
            cm = load_json(cp)
            qz_certs["seeds"][str(s)][cm["cert_key"]] = cm

    df_ps = pd.DataFrame(per_seed_rows)
    atomic_save_csv(out_dir / f"{chamber}_per_seed.csv", df_ps)

    # Multi-seed summary CSV
    if len(df_ps):
        num_cols = [
            "nll", "delta_nll_vs_ideal1d", "nll_contested", "nll_consensus", "brier", "acc",
            "ece20", "rpit_ece", "pit_cov80", "pit_cov90", "leg_cov80", "leg_cov90",
            "rc_cov80", "rc_cov90", "sr90", "max_nll", "n_gt_5_nats", "n_gt_10_nats",
            "snap_nll", "short_nll", "wall_s", "gpu_wall_s",
        ]
        sum_rows = []
        for slug, grp in df_ps.groupby("slug", sort=False):
            row: Dict[str, Any] = {
                "chamber": chamber, "slug": slug, "method": grp["method"].iloc[0],
                "N": grp["N"].iloc[0], "T": grp["T"].iloc[0], "s_it": grp["s_it"].iloc[0],
                "n_seeds": int(len(grp)),
                "wins_vs_ideal1d": int((grp["delta_nll_vs_ideal1d"] < 0).sum()),
            }
            for col in num_cols:
                vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            sum_rows.append(row)
        df_sum = pd.DataFrame(sum_rows)
        atomic_save_csv(out_dir / f"{chamber}_summary.csv", df_sum)

        # Matched-kernel GPU timing JSON
        for _, r in df_sum.iterrows():
            s0_hit = df_ps[(df_ps["slug"] == r["slug"]) & (df_ps["seed"] == seeds[0])]
            timing_rows.append({
                "slug": r["slug"], "method": r["method"], "N": r["N"], "T": r["T"], "s_it": r["s_it"],
                "gpu_wall_seed0_s": float(s0_hit["gpu_wall_s"].iloc[0]) if len(s0_hit) else float("nan"),
                "gpu_wall_mean_s": float(r["gpu_wall_s_mean"]),
                "gpu_wall_sd_s": float(r["gpu_wall_s_sd"]),
                "nll_mean": float(r["nll_mean"]), "nll_sd": float(r["nll_sd"]),
            })
        atomic_save_json(
            out_dir / "runtime" / f"{chamber}_timings.json",
            {"hardware": detect_hardware_info(), "chamber": chamber, "records": timing_rows},
        )

    atomic_save_json(out_dir / f"{chamber}_online_traces.json", online_traces)
    atomic_save_json(out_dir / f"{chamber}_qz_certs.json", qz_certs)
    if "0" in online_traces["seeds"]:
        atomic_save_json(out_dir / f"{chamber}_seed0_online_traces.json", online_traces["seeds"]["0"])
    if "0" in qz_certs["seeds"]:
        atomic_save_json(out_dir / f"{chamber}_seed0_qz_certs.json", qz_certs["seeds"]["0"])

    # Seed-0 5-way comparison table + Plot-6b / Fig-1b predictive & senator-draws archive
    s0_dir = ch_dir / "seed0"
    if s0_dir.exists() and (s0_dir / "baselines_meta.json").exists():
        ds0 = load_rollcall_dataset(chamber=chamber, data_dir=ROLLCALL_DATA_DIR, seed=0)
        mem0 = _load_member_metadata(chamber, ds0)
        ideal1d_0 = run_or_load_pscl_ideal(ds0, s0_dir / "pscl_ideal_1d", d=1, bpv=1.0, seed=0)
        ideal2d_0 = run_or_load_pscl_ideal(ds0, s0_dir / "pscl_ideal_2d", d=2, bpv=1.0, seed=0)

        diag_arrays: Dict[str, Any] = {
            "y_test": np.asarray(ds0.test_y, dtype=np.int8),
            "i_test": np.asarray(ds0.test_i, dtype=np.int32),
            "j_test": np.asarray(ds0.test_j, dtype=np.int32),
            **mem0,
            "pi_ideal1d": np.asarray(ideal1d_0["pi_hat_test"], dtype=np.float64),
            "pi_ideal2d": np.asarray(ideal2d_0["pi_hat_test"], dtype=np.float64),
            "x_draws_ideal1d": np.asarray(ideal1d_0["x_draws"], dtype=np.float32),
        }

        # Pack all solver PMFs + tail draws
        for ap in sorted(s0_dir.glob("*_arrays.npz")):
            if ap.name.startswith("cert_") or ap.name.endswith("_ckpt_arrays.npz"):
                continue
            slug = ap.name[: -len("_arrays.npz")]
            z = np.load(ap)
            if "bank_pi_hat_test" in z.files:
                diag_arrays[f"pi_{slug}"] = np.asarray(z["bank_pi_hat_test"], dtype=np.float64)
            if "tail_x_draws" in z.files:
                diag_arrays[f"x_draws_{slug}_tail"] = np.asarray(z["tail_x_draws"], dtype=np.float32)
            if "final_bank" in z.files and slug.startswith("pp_block_N64"):
                fb64 = np.asarray(z["final_bank"], dtype=np.float32)
                diag_arrays["x_draws_pp_block_n64_final"] = fb64[:, : ds0.I]

        # Pack all certified Q_z PMFs + thinned Q_z draws (>= 200 draws!)
        for cp in sorted(s0_dir.glob("cert_*_arrays.npz")):
            ckey = cp.name[len("cert_") : -len("_arrays.npz")]
            z = np.load(cp)
            if "pi_hat_test" in z.files:
                diag_arrays[f"pi_qz_{ckey}"] = np.asarray(z["pi_hat_test"], dtype=np.float64)
            if "x_draws" in z.files:
                diag_arrays[f"x_draws_qz_{ckey}"] = np.asarray(z["x_draws"], dtype=np.float32)
                diag_arrays[f"beta_draws_qz_{ckey}"] = np.asarray(z["beta_draws"], dtype=np.float32)
                diag_arrays[f"alpha_draws_qz_{ckey}"] = np.asarray(z["alpha_draws"], dtype=np.float32)

        atomic_save_npz(out_dir / f"{chamber}_seed0_pred_diagnostics.npz", **diag_arrays)

        # Build 5-way comparison CSV/JSON on Seed 0
        fiveway_rows: List[Dict[str, Any]] = []
        T_nrpt = 120 if smoke else 120_000
        T_base = 60 if smoke else 20_000
        T_blk_long = 120 if smoke else 200_000
        T_blk_s2 = 60 if smoke else 100_000
        n_hi = 8 if smoke else 16
        cand_slugs = [
            f"stride_nrpt_N1_T{T_nrpt // 1000}k" if not smoke else f"stride_nrpt_N1_T{T_nrpt}",
            f"stride_block_N1_s1_T{T_blk_long // 1000}k" if not smoke else f"stride_block_N1_s1_T{T_blk_long}",
            f"stride_block_N1_s2_T{T_blk_s2 // 1000}k" if not smoke else f"stride_block_N1_s2_T{T_blk_s2}",
            f"stride_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"stride_block_N{n_hi}_T{T_base}",
            f"pp_block_N{n_hi}_T{T_base // 1000}k" if not smoke else f"pp_block_N{n_hi}_T{T_base}",
        ]
        for slug in cand_slugs:
            mp = s0_dir / f"{slug}_meta.json"
            if not mp.exists():
                continue
            sm = load_json(mp)
            for est_label, m_key in [
                ("ens_last_iter", "metrics_snap"),
                ("ens_short_500", "metrics_short"),
                ("ens_tail_last_third", "metrics_tail"),
            ]:
                if m_key in sm and sm[m_key]:
                    m = sm[m_key]
                    fiveway_rows.append({
                        "solver": slug, "estimator": est_label,
                        "nll": m["nll"], "ece_20": m["ece_20"], "rpit_ece": m["rpit_ece"],
                        "pit_cov80": m["pit_cov80"], "pit_cov90": m["pit_cov90"],
                        "leg_cov80": m["leg_cov80"], "leg_cov90": m["leg_cov90"],
                        "brier": m["brier"], "test_acc": m["test_acc"], "gap_plugin": float("nan"),
                    })
            for est_label, c_sfx in [("Q_z_bar", "zbar"), ("Q_z_final", "zfinal")]:
                cp = s0_dir / f"cert_{slug}_{c_sfx}.json"
                if cp.exists():
                    cm = load_json(cp)
                    m = cm["full_metrics"]
                    fiveway_rows.append({
                        "solver": slug, "estimator": est_label,
                        "nll": m["nll"], "ece_20": m["ece_20"], "rpit_ece": m["rpit_ece"],
                        "pit_cov80": m["pit_cov80"], "pit_cov90": m["pit_cov90"],
                        "leg_cov80": m["leg_cov80"], "leg_cov90": m["leg_cov90"],
                        "brier": m["brier"], "test_acc": m["test_acc"],
                        "gap_plugin": float(cm["gap_plugin"]),
                    })
        if fiveway_rows:
            atomic_save_csv(out_dir / f"{chamber}_five_way_seed0.csv", pd.DataFrame(fiveway_rows))
            atomic_save_json(out_dir / f"{chamber}_five_way_seed0.json", fiveway_rows)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Job 2 — 106th U.S. Senate Roll-Call (Final Paper Suite)")
    p.add_argument("--seeds", type=str, default=None, help="Seed range, e.g. '0..9' (default '0..9', or '0' under --smoke)")
    p.add_argument("--out-dir", type=str, default=None, help="Isolated output directory")
    p.add_argument("--smoke", action="store_true", help="Low-T end-to-end smoke test")
    p.add_argument("--stage", choices=["all", "fit", "cert"], default="all", help="Run fits, certs, or both (default: all)")
    p.add_argument("--include-house", action="store_true", help="Also run optional Appendix 106th House (N in {1, 8, 16})")
    p.add_argument("--r-workers", type=int, default=8, help="Max concurrent R pscl::ideal processes on CPU")
    args = p.parse_args(argv)

    smoke = bool(args.smoke)
    seeds = parse_seeds(args.seeds if args.seeds is not None else ("0" if smoke else "0..9"))
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "final_suite" / ("job2_senate_smoke" if smoke else "job2_senate"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    chambers = ["senate", "house"] if args.include_house else ["senate"]
    log(f"=== Job 2 (Roll-Call) START | smoke={smoke} | stage={args.stage} | chambers={chambers} | seeds={seeds} | out_dir={out_dir} ===")
    atomic_save_json(
        out_dir / "job_meta.json",
        {"job": "job2_senate", "smoke": smoke, "stage": args.stage, "chambers": chambers, "seeds": seeds, "hardware": detect_hardware_info()},
    )

    ideal_maxiter, ideal_burnin, ideal_thin = (2_000, 400, 10) if smoke else (100_000, 20_000, 100)
    for ch in chambers:
        _launch_parallel_pscl_ideal(
            ch, seeds, out_dir, bpv=1.0,
            maxiter=ideal_maxiter, burnin=ideal_burnin, thin=ideal_thin, max_workers=args.r_workers,
        )
        for s in seeds:
            run_chamber_seed(ch, s, out_dir, smoke=smoke, stage=args.stage)
        aggregate_chamber_exports(ch, seeds, out_dir, smoke=smoke)

    log(f"=== Job 2 (Roll-Call) COMPLETE in {time.perf_counter() - t0:.1f}s | outputs in {out_dir} ===")


if __name__ == "__main__":
    main()
