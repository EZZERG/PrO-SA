#!/usr/bin/env python3
"""5-seed (independent 80/20 data splits, seeds 0..4) Rollcall Stage 1 & Stage 2 benchmark runner.

Stage 1 (`--stage stage1`):
  - Runs (or imports cached Seed 0) across 5 independent 80/20 splits (seeds 0..4), bpv=1.0, lam=n:
      * IDEAL-1D (Bayes 1D, CRAN pscl::ideal — parallelized across CPU cores)
      * IDEAL-2D (Bayes 2D, CRAN pscl::ideal — parallelized across CPU cores)
      * DW-NOMINATE* (2D Voteview reference on exact test split)
      * Matched N=1 & N=8 (T=20k):
          - STRIDE (Block-EFP, blk=2/L=8 Senate; blk=4/L=4 House)
          - PP-MCMC-Block (PS-MCMC-Block, matched kernel)
          - PP-MCMC-Joint (PS-MCMC-Joint)
          - MFLD
      * STRIDE-NRPT (PT-EFP-GHMC, N=1, R=96, T=30k, ni=2, L=5 — Senate default; optional via --no-nrpt)
  - Saves every exported `z_bar` / `.npz` cleanly under:
      results/rollcall_multiseed/{chamber}_bpv1p0/seed{s}/
    so Stage 2 certification can run directly without re-running any solver.
  - Computes full NLL, paired delta-NLL vs IDEAL-1D, Brier, Accuracy, 20-bin ECE,
    exact non-randomized PIT calibration (rPIT-ECE, Cov80 All/Contested/Consensus, Cov90),
    exact Poisson-Binomial legislator & rollcall vote-total coverage (Leg-Cov80/90, RC-Cov80/90),
    confident-tail surprise ratio (SR90), tail shocks (>5/>10 nats), and Last-Iter Snapshot NLL.

Stage 2 (`--stage certify`):
  - Runs gold-standard Block-NRPT certification (Senate) or prior-BG certification (House)
    on the saved Stage 1 `z_bar` files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr

from pro_efp.plot_labels import display_name
from pro_efp.rollcall.baselines import (
    evaluate_dw_nominate,
    run_or_load_pscl_ideal,
    select_distinct_ideal1d_draws,
)
from pro_efp.rollcall.block_gibbs import (
    BlockGibbsQzConfig,
    BlockNRPTConfig,
    run_qz_block_gibbs,
    run_qz_block_nrpt,
)
from pro_efp.rollcall.data import RollcallDataset, load_rollcall_dataset, write_train_matrix_csv
from pro_efp.rollcall.efp_block import BlockEFPConfig, run_block_efp
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff
from pro_efp.rollcall.ps_mcmc import (
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
)
from pro_efp.rollcall.pt_efp import (
    RollcallPTEFPConfig,
    bregman_d_l,
    build_rollcall_diag_precond,
    run_rollcall_pt_efp_ghmc,
)
from pro_efp.rollcall.solvers import MFLDConfig, run_mfld


RESULTS_MS_ROOT = ROOT_DIR / "results/rollcall_multiseed"
SEED0_LEGACY_ROOT = ROOT_DIR / "results/rollcall"
R_SCRIPT = ROOT_DIR / "src/pro_efp/rollcall/run_pscl_ideal.R"

# Seed-0 Alg-1 frozen step size used to set MFLD h = 0.5 * eps^2 identically across splits
MFLD_EPS_BY_CHAMBER = {
    "senate": 0.2674574587690604,
    "house": 0.26257049318084785,
}


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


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


# ---------------------------------------------------------------------------
# Exact binary calibration & coverage metrics
# ---------------------------------------------------------------------------

def exact_pit_cov(y: np.ndarray, pi: np.ndarray, alpha: float) -> float:
    """Exact (Rao-Blackwellized non-randomized) PIT central (1 - alpha) coverage for binary y in {0, 1}."""
    lo, hi = 0.5 * alpha, 1.0 - 0.5 * alpha
    f_lo = np.where(y == 1, 1.0 - pi, 0.0)
    f_hi = np.where(y == 1, 1.0, 1.0 - pi)
    p_true = np.maximum(f_hi - f_lo, 1e-300)
    ov = np.maximum(0.0, np.minimum(f_hi, hi) - np.maximum(f_lo, lo))
    return float(np.mean(ov / p_true))


def exact_pit_ece(y: np.ndarray, pi: np.ndarray) -> float:
    """Exact (non-randomized) PIT ECE over 19 uniform quantiles 0.05..0.95 (matching MovieLens eval.py)."""
    grid = np.arange(1, 20, dtype=np.float64) * 0.05
    f_lo = np.where(y == 1, 1.0 - pi, 0.0)[:, None]
    f_hi = np.where(y == 1, 1.0, 1.0 - pi)[:, None]
    p_true = np.maximum(f_hi - f_lo, 1e-300)
    cdf = np.clip((grid[None, :] - f_lo) / p_true, 0.0, 1.0)
    return float(np.mean(np.abs(np.mean(cdf, axis=0) - grid)))


def exact_poisson_binomial_group_cov(
    y_te: np.ndarray,
    pi_te: np.ndarray,
    grp_idx: np.ndarray,
    n_grp: int,
    alphas: Sequence[float] = (0.20, 0.10),
) -> Dict[float, float]:
    """Exact Poisson-Binomial central (1 - alpha) interval coverage of held-out Yea totals per group."""
    hits: Dict[float, List[float]] = {a: [] for a in alphas}
    for g in range(n_grp):
        m = grp_idx == g
        if not np.any(m):
            continue
        ps = pi_te[m]
        k_obs = int(np.sum(y_te[m]))
        pmf = np.array([1.0], dtype=np.float64)
        for p in ps:
            p_c = float(np.clip(p, 0.0, 1.0))
            pmf = np.pad(pmf, (0, 1)) * (1.0 - p_c) + np.pad(pmf, (1, 0)) * p_c
        cdf = np.cumsum(pmf)
        for a in alphas:
            k_lo = int(np.searchsorted(cdf, 0.5 * a))
            k_hi = int(np.searchsorted(cdf, 1.0 - 0.5 * a))
            hits[a].append(1.0 if (k_lo <= k_obs <= k_hi) else 0.0)
    return {a: float(np.mean(hits[a])) if hits[a] else float("nan") for a in alphas}


def contested_consensus_masks(ds: RollcallDataset) -> Tuple[np.ndarray, np.ndarray]:
    """Top-quartile (contested) and bottom-quartile (consensus) bills by training vote variance p(1-p)."""
    tr_p = np.zeros(ds.J, dtype=np.float64)
    for j in range(ds.J):
        m = ds.train_j == j
        tr_p[j] = float(np.mean(ds.train_y[m])) if np.any(m) else 0.5
    tr_var = tr_p * (1.0 - tr_p)
    q75 = float(np.quantile(tr_var, 0.75))
    q25 = float(np.quantile(tr_var, 0.25))
    return (tr_var >= q75)[ds.test_j], (tr_var <= q25)[ds.test_j]


def compute_full_stage1_metrics(
    ds: RollcallDataset,
    pi_hat: np.ndarray,
    log_pi_yea: np.ndarray,
    log_pi_nay: np.ndarray,
    log_p_true: np.ndarray,
    ref_nll_vec: np.ndarray,
    is_contested: np.ndarray,
    is_consensus: np.ndarray,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Compute complete Stage-1 NLL, calibration, PIT coverage, and Poisson-Binomial coverage metrics."""
    base = compute_test_metrics(ds.test_y, pi_hat, log_pi_yea, log_pi_nay, log_p_true, n_bins=20)
    nll_vec = base.pop("nll_vec")
    boot = paired_bootstrap_nll_diff(nll_vec, ref_nll_vec, n_resamples=1_000, seed=boot_seed)

    y = ds.test_y
    pi = np.asarray(pi_hat, dtype=np.float64)
    n_gt_5 = int(np.sum(nll_vec > 5.0))
    n_gt_10 = int(np.sum(nll_vec > 10.0))

    pit_cov80_all = exact_pit_cov(y, pi, 0.20)
    pit_cov90_all = exact_pit_cov(y, pi, 0.10)
    pit_cov80_cont = exact_pit_cov(y[is_contested], pi[is_contested], 0.20)
    pit_cov80_cons = exact_pit_cov(y[is_consensus], pi[is_consensus], 0.20)
    pit_ece_all = exact_pit_ece(y, pi)
    pit_ece_cont = exact_pit_ece(y[is_contested], pi[is_contested])

    nll_cont = float(np.mean(nll_vec[is_contested]))
    nll_cons = float(np.mean(nll_vec[is_consensus]))

    # Confident-tail surprise ratio (p_max >= 0.90)
    pmax = np.maximum(pi, 1.0 - pi)
    mask90 = pmax >= 0.90
    if np.any(mask90):
        err_emp90 = float(np.mean(((pi >= 0.5) != (y == 1))[mask90]))
        err_exp90 = float(np.mean((1.0 - pmax)[mask90]))
        sr90 = err_emp90 / max(err_exp90, 1e-12)
        frac90 = float(np.mean(mask90))
    else:
        err_emp90, err_exp90, sr90, frac90 = float("nan"), float("nan"), float("nan"), 0.0

    leg_cov = exact_poisson_binomial_group_cov(y, pi, ds.test_i, ds.I, alphas=(0.20, 0.10))
    rc_cov = exact_poisson_binomial_group_cov(y, pi, ds.test_j, ds.J, alphas=(0.20, 0.10))

    return {
        "nll": float(base["nll"]),
        "nll_contested": nll_cont,
        "nll_consensus": nll_cons,
        "delta_nll_vs_ideal1d": float(boot["diff"]),
        "delta_nll_se": float(boot["se"]),
        "delta_nll_z": float(boot["z_score"]),
        "brier": float(base["brier"]),
        "test_acc": float(base["test_acc"]),
        "ece_20": float(base["ece"]),
        "rpit_ece": pit_ece_all,
        "rpit_ece_contested": pit_ece_cont,
        "pit_cov80": pit_cov80_all,
        "pit_cov80_contested": pit_cov80_cont,
        "pit_cov80_consensus": pit_cov80_cons,
        "pit_cov90": pit_cov90_all,
        "leg_cov80": leg_cov[0.20],
        "leg_cov90": leg_cov[0.10],
        "rc_cov80": rc_cov[0.20],
        "rc_cov90": rc_cov[0.10],
        "sr90": float(sr90),
        "err_emp90": float(err_emp90),
        "err_exp90": float(err_exp90),
        "frac_conf90": float(frac90),
        "max_nll": float(base["max_nll"]),
        "p999_nll": float(base["p999_nll"]),
        "n_gt_5_nats": n_gt_5,
        "n_gt_10_nats": n_gt_10,
        "bins": base["bins"],
    }


def _snap_preds_from_mfld_bank(
    ds: RollcallDataset,
    x: np.ndarray,
    beta: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact single-snapshot test predictions from an MFLD final particle bank."""
    N = int(x.shape[0])
    log_N = math.log(float(N))
    m = x[:, ds.test_i] * beta[:, ds.test_j] - alpha[:, ds.test_j]
    pi = np.mean(ndtr(m), axis=0)
    lpy = logsumexp(log_ndtr(m), axis=0) - log_N
    lpn = logsumexp(log_ndtr(-m), axis=0) - log_N
    lpt = np.where(ds.test_y == 1, lpy, lpn)
    return pi, lpy, lpn, lpt


# ---------------------------------------------------------------------------
# Parallel CPU launch for CRAN pscl::ideal (IDEAL-1D & IDEAL-2D)
# ---------------------------------------------------------------------------

def launch_parallel_pscl_ideal(
    chamber: str,
    seeds: Sequence[int],
    ms_chamber_dir: Path,
    bpv: float = 1.0,
    maxiter: int = 100_000,
    burnin: int = 20_000,
    thin: int = 100,
) -> None:
    """Ensure IDEAL-1D & IDEAL-2D exist for all requested seeds, running missing ones in parallel on CPU."""
    procs: List[Tuple[str, subprocess.Popen]] = []
    env = os.environ.copy()
    env["LC_ALL"] = "C"

    for s in seeds:
        sdir = ms_chamber_dir / f"seed{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        # Seed 0: symlink/reuse existing cached pscl_ideal_1d and pscl_ideal_2d if present
        legacy_dir = SEED0_LEGACY_ROOT / f"{chamber}_bpv1p0"
        ds = load_rollcall_dataset(chamber=chamber, seed=s)

        for d_dim in (1, 2):
            out_dir = sdir / f"pscl_ideal_{d_dim}d"
            meta_f = out_dir / "meta.json"
            x_bin = out_dir / "x_draws.bin"
            b_bin = out_dir / "beta_draws.bin"

            if meta_f.exists() and x_bin.exists() and b_bin.exists():
                print(f"[IDEAL-{d_dim}D seed={s}] Already cached.", flush=True)
                continue

            if s == 0:
                leg_ideal = legacy_dir / f"pscl_ideal_{d_dim}d"
                if (leg_ideal / "meta.json").exists() and (leg_ideal / "x_draws.bin").exists():
                    if not out_dir.exists():
                        os.symlink(leg_ideal, out_dir)
                    print(f"[IDEAL-{d_dim}D seed=0] Linked existing cache from {leg_ideal}", flush=True)
                    continue

            train_csv = sdir / "train_matrix.csv"
            if not train_csv.exists():
                write_train_matrix_csv(ds, train_csv)
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "Rscript",
                str(R_SCRIPT),
                str(train_csv),
                str(out_dir),
                str(int(d_dim)),
                str(int(maxiter)),
                str(int(burnin)),
                str(int(thin)),
                f"{float(bpv):.12g}",
                str(int(s)),
            ]
            log_p = out_dir / "r_stdout.log"
            lf = open(log_p, "w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            procs.append((f"IDEAL-{d_dim}D seed={s}", p, lf))
            print(f"[IDEAL-{d_dim}D seed={s}] Launched parallel Rscript (pid={p.pid})", flush=True)

    if procs:
        t0 = time.perf_counter()
        print(f"Waiting for {len(procs)} parallel R pscl::ideal jobs on CPU...", flush=True)
        for tag, p, lf in procs:
            rc = p.wait()
            lf.close()
            if rc != 0:
                raise RuntimeError(f"{tag} failed with exit code {rc}")
            print(f"  [DONE] {tag} ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
        print(f"All {len(procs)} pscl::ideal jobs completed in {time.perf_counter() - t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Seed-0 legacy cache mapping (exact hyperparameter parity)
# ---------------------------------------------------------------------------

def _legacy_seed0_paths(chamber: str, slug: str) -> Optional[Tuple[Path, Path]]:
    leg = SEED0_LEGACY_ROOT / f"{chamber}_bpv1p0"
    if chamber == "senate":
        mapping = {
            "stride_N1_T20k": (
                leg / "block_efp_push/block_efp_N1_T20k_blk2_L8.npz",
                leg / "block_efp_push/block_efp_N1_T20k_blk2_L8_meta.json",
            ),
            "stride_N8_T20k": (
                leg / "block_efp_push/block_efp_N8_T20k_blk2_L8.npz",
                leg / "block_efp_push/block_efp_N8_T20k_blk2_L8_meta.json",
            ),
            "pp_block_N1_T20k": (
                leg / "ps_mcmc_comparison/ps_mcmc_block_N1_T20k_blk2_L8.npz",
                leg / "ps_mcmc_comparison/ps_mcmc_block_N1_T20k_blk2_L8_meta.json",
            ),
            "pp_block_N8_T20k": (
                leg / "ps_mcmc_comparison/ps_mcmc_block_N8_T20k_blk2_L8.npz",
                leg / "ps_mcmc_comparison/ps_mcmc_block_N8_T20k_blk2_L8_meta.json",
            ),
            "pp_joint_N1_T20k": (
                leg / "ps_mcmc_comparison/ps_mcmc_joint_N1_T20k_L8.npz",
                leg / "ps_mcmc_comparison/ps_mcmc_joint_N1_T20k_L8_meta.json",
            ),
            "pp_joint_N8_T20k": (
                leg / "ps_mcmc_comparison/ps_mcmc_joint_N8_T20k_L8.npz",
                leg / "ps_mcmc_comparison/ps_mcmc_joint_N8_T20k_L8_meta.json",
            ),
            "mfld_N1_T20k": (
                leg / "n1_ablation/mfld_N1_T20k.npz",
                leg / "n1_ablation/mfld_N1_T20k_meta.json",
            ),
            "mfld_N8_T20k": (
                leg / "mfld_N8.npz",
                leg / "mfld_N8_meta.json",
            ),
            "stride_nrpt_N1_T30k": (
                leg / "pt_efp_ghmc/pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior.npz",
                leg / "pt_efp_ghmc/pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior_meta.json",
            ),
        }
    else:
        mapping = {
            "stride_N8_T20k": (
                leg / "block_efp_push/block_efp_N8_T20k_blk4_L4.npz",
                leg / "block_efp_push/block_efp_N8_T20k_blk4_L4_meta.json",
            ),
            "mfld_N1_T20k": (
                leg / "n1_ablation/mfld_N1_T20k.npz",
                leg / "n1_ablation/mfld_N1_T20k_meta.json",
            ),
            "mfld_N8_T20k": (
                leg / "mfld_N8.npz",
                leg / "mfld_N8_meta.json",
            ),
        }
    pair = mapping.get(slug)
    if pair is not None and pair[0].exists() and pair[1].exists():
        return pair
    return None


def _ensure_seed0_linked(chamber: str, seed: int, slug: str, npz_p: Path, meta_p: Path) -> bool:
    if seed != 0 or (npz_p.exists() and meta_p.exists()):
        return False
    leg_pair = _legacy_seed0_paths(chamber, slug)
    if leg_pair is None:
        return False
    if not npz_p.exists():
        os.symlink(leg_pair[0], npz_p)
    if not meta_p.exists():
        os.symlink(leg_pair[1], meta_p)
    print(f"[seed=0 {slug}] Linked cached Seed-0 artifact -> {leg_pair[0].name}", flush=True)
    return True


# ---------------------------------------------------------------------------
# Stage 1: Run all methods for one seed and evaluate NLL & coverage
# ---------------------------------------------------------------------------

def run_stage1_for_seed(
    chamber: str,
    seed: int,
    ms_chamber_dir: Path,
    *,
    include_nrpt: bool = True,
    nrpt_T: int = 30_000,
    nrpt_R: int = 96,
    T_main: int = 20_000,
    n_list: Sequence[int] = (1, 8),
) -> Dict[str, Any]:
    sdir = ms_chamber_dir / f"seed{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    ds = load_rollcall_dataset(chamber=chamber, seed=seed)
    is_cont, is_cons = contested_consensus_masks(ds)

    ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=seed)
    ideal2d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_2d", d=2, bpv=1.0, seed=seed)
    dw = evaluate_dw_nominate(ds)

    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

    # Chamber-matched kernel settings (exact match to Seed-0 production runs)
    blk_every = 2 if chamber == "senate" else 4
    hmc_L = 8 if chamber == "senate" else 4
    t_cont = 4_000
    eps_mfld = MFLD_EPS_BY_CHAMBER[chamber]

    seed_results: Dict[str, Any] = {
        "chamber": chamber,
        "seed": int(seed),
        "I": int(ds.I),
        "J": int(ds.J),
        "n_train": int(ds.n_train),
        "n_test": int(ds.n_test),
        "methods": {},
    }

    # 1. Baselines: IDEAL-1D, IDEAL-2D, DW-NOMINATE*
    for b_slug, b_label, b_data, b_wall in [
        ("ideal_1d", "IDEAL-1D (Bayes)", ideal1d, float(ideal1d["wall_seconds"])),
        ("ideal_2d", "IDEAL-2D (Bayes 2D)", ideal2d, float(ideal2d["wall_seconds"])),
        ("dw_nominate", "DW-NOMINATE*", dw, float("nan")),
    ]:
        ev = compute_full_stage1_metrics(
            ds,
            b_data["pi_hat_test"],
            b_data["log_pi_yea_test"],
            b_data["log_pi_nay_test"],
            b_data["log_p_true_test"],
            ref_nll,
            is_cont,
            is_cons,
            boot_seed=seed,
        )
        seed_results["methods"][b_slug] = {
            "slug": b_slug,
            "display_label": b_label,
            "N": None,
            "T": None,
            "wall_seconds": b_wall,
            "cloud": ev,
            "snapshot": None,
        }
        print(
            f"  [seed={seed} {b_slug:20s}] NLL={ev['nll']:.5f} (Δ={ev['delta_nll_vs_ideal1d']:+.5f}) "
            f"ECE20={ev['ece_20']:.5f} rPIT-ECE={ev['rpit_ece']:.5f} "
            f"Cov80={ev['pit_cov80']:.4f} Leg90={ev['leg_cov90']:.3f} Acc={ev['test_acc']*100:.2f}%",
            flush=True,
        )

    # Helper to evaluate & record any saved PrO solver
    def _record_pro(
        slug: str,
        label: str,
        N_val: int,
        T_val: int,
        npz_p: Path,
        meta_p: Path,
        is_mfld: bool = False,
    ) -> None:
        d = np.load(npz_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if is_mfld:
            pi_c, lpy_c, lpn_c, lpt_c = d["pi_hat_test"], d["log_pi_yea_test"], d["log_pi_nay_test"], d["log_p_true_test"]
            pi_s, lpy_s, lpn_s, lpt_s = _snap_preds_from_mfld_bank(ds, d["final_x"], d["final_beta"], d["final_alpha"])
            z_min = float(np.min(d["z_obs"]))
            n_fl = int(np.sum(d["z_obs"] < 1e-3))
        else:
            pi_c, lpy_c, lpn_c, lpt_c = d["bank_pi_hat_test"], d["bank_log_pi_yea_test"], d["bank_log_pi_nay_test"], d["bank_log_p_true_test"]
            pi_s, lpy_s, lpn_s, lpt_s = d["snap_pi_hat_test"], d["snap_log_pi_yea_test"], d["snap_log_pi_nay_test"], d["snap_log_p_true_test"]
            z_min = float(np.min(d["z_bar_obs"]))
            n_fl = int(np.sum(d["z_bar_obs"] < 1e-3))

        ev_c = compute_full_stage1_metrics(ds, pi_c, lpy_c, lpn_c, lpt_c, ref_nll, is_cont, is_cons, boot_seed=seed)
        ev_s = compute_full_stage1_metrics(ds, pi_s, lpy_s, lpn_s, lpt_s, ref_nll, is_cont, is_cons, boot_seed=seed)
        ev_s.pop("bins", None)  # keep summary JSON compact
        wall = float(meta.get("wall_seconds", float("nan")))

        seed_results["methods"][slug] = {
            "slug": slug,
            "display_label": label,
            "N": int(N_val),
            "T": int(T_val),
            "wall_seconds": wall,
            "z_bar_min": z_min,
            "n_z_bar_below_1e3": n_fl,
            "npz_path": str(npz_p),
            "meta_path": str(meta_p),
            "cloud": ev_c,
            "snapshot": ev_s,
        }
        print(
            f"  [seed={seed} {slug:20s}] NLL={ev_c['nll']:.5f} (Δ={ev_c['delta_nll_vs_ideal1d']:+.5f}, snap={ev_s['nll']:.5f}) "
            f"ECE20={ev_c['ece_20']:.5f} rPIT-ECE={ev_c['rpit_ece']:.5f} "
            f"Cov80={ev_c['pit_cov80']:.4f} Leg90={ev_c['leg_cov90']:.3f} Acc={ev_c['test_acc']*100:.2f}% wall={wall:.1f}s",
            flush=True,
        )

    # 2. MFLD (N in n_list) — fastest first
    for N_val in n_list:
        slug = f"mfld_N{N_val}_T{T_main // 1000}k"
        npz_p = sdir / f"{slug}.npz"
        meta_p = sdir / f"{slug}_meta.json"
        _ensure_seed0_linked(chamber, seed, slug, npz_p, meta_p)
        if not (npz_p.exists() and meta_p.exists()):
            print(f"\n--- [seed={seed}] Running {slug} ---", flush=True)
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = MFLDConfig(
                n_particles=N_val,
                n_iters=T_main,
                item_prec=1.0,
                lam_scale=1.0,
                chunk_size=100,
                log_every=max(2_000, T_main // 10),
                particle_block=min(N_val, 8),
                seed=seed,
            )
            res = run_mfld(ds, init_N, m_inv, eps_alg1=eps_mfld, config=cfg)
            np.savez(
                npz_p,
                z_obs=res["z_obs"],
                log_z_obs=res["log_z_obs"],
                pi_hat_test=res["pi_hat_test"],
                log_pi_yea_test=res["log_pi_yea_test"],
                log_pi_nay_test=res["log_pi_nay_test"],
                log_p_true_test=res["log_p_true_test"],
                final_x=res["final_bank"]["x"],
                final_beta=res["final_bank"]["beta"],
                final_alpha=res["final_bank"]["alpha"],
            )
            mm = {
                k: v for k, v in res.items()
                if k not in (
                    "z_obs", "log_z_obs", "z_mat", "log_z_mat",
                    "pi_hat_test", "log_pi_yea_test", "log_pi_nay_test", "log_p_true_test", "final_bank",
                )
            }
            meta_p.write_text(json.dumps(mm, indent=2, default=_json_default), encoding="utf-8")
        _record_pro(slug, f"{display_name('mfld')} (N={N_val})", N_val, T_main, npz_p, meta_p, is_mfld=True)

    # 3. STRIDE (Block-EFP, N in n_list)
    for N_val in n_list:
        slug = f"stride_N{N_val}_T{T_main // 1000}k"
        npz_p = sdir / f"{slug}.npz"
        meta_p = sdir / f"{slug}_meta.json"
        _ensure_seed0_linked(chamber, seed, slug, npz_p, meta_p)
        if not (npz_p.exists() and meta_p.exists()):
            print(f"\n--- [seed={seed}] Running {slug} (Block-EFP blk={blk_every}, L={hmc_L}) ---", flush=True)
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = BlockEFPConfig(
                n_particles=N_val,
                n_iters=T_main,
                n_cont_iters=t_cont,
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
                log_every=max(2_000, T_main // 10),
                seed=seed,
            )
            res = run_block_efp(ds, init_N, m_inv, config=cfg)
            np.savez(
                npz_p,
                z_bar_obs=res["z_bar_obs"],
                log_z_bar_obs=res["log_z_bar_obs"],
                z_short_avg_obs=res["z_short_avg_obs"],
                log_z_short_avg_obs=res["log_z_short_avg_obs"],
                z_final_obs=res["z_final_obs"],
                log_z_final_obs=res["log_z_final_obs"],
                z_cont_final_obs=res["z_cont_final_obs"],
                log_z_cont_final_obs=res["log_z_cont_final_obs"],
                z_cont_avg_obs=res["z_cont_avg_obs"],
                log_z_cont_avg_obs=res["log_z_cont_avg_obs"],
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
            meta_p.write_text(json.dumps(_strip_arrays(res), indent=2, default=_json_default), encoding="utf-8")
        _record_pro(slug, f"{display_name('stride')} (N={N_val})", N_val, T_main, npz_p, meta_p)

    # 4. PP-MCMC-Joint (PS-MCMC-Joint, N in n_list)
    for N_val in n_list:
        slug = f"pp_joint_N{N_val}_T{T_main // 1000}k"
        npz_p = sdir / f"{slug}.npz"
        meta_p = sdir / f"{slug}_meta.json"
        _ensure_seed0_linked(chamber, seed, slug, npz_p, meta_p)
        if not (npz_p.exists() and meta_p.exists()):
            print(f"\n--- [seed={seed}] Running {slug} (PS-MCMC-Joint L={hmc_L}) ---", flush=True)
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = PSMCMCJointConfig(
                n_particles=N_val,
                n_iters=T_main,
                lam_scale=1.0,
                hmc_leapfrog=hmc_L,
                item_prec=1.0,
                particle_block=min(N_val, 8),
                log_every=max(2_000, T_main // 10),
                seed=seed,
            )
            res = run_ps_mcmc_joint(ds, init_N, m_inv, config=cfg)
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
            meta_p.write_text(json.dumps(_strip_arrays(res), indent=2, default=_json_default), encoding="utf-8")
        _record_pro(slug, f"{display_name('pp_joint')} (N={N_val})", N_val, T_main, npz_p, meta_p)

    # 5. PP-MCMC-Block (PS-MCMC-Block, N in n_list)
    for N_val in n_list:
        slug = f"pp_block_N{N_val}_T{T_main // 1000}k"
        npz_p = sdir / f"{slug}.npz"
        meta_p = sdir / f"{slug}_meta.json"
        _ensure_seed0_linked(chamber, seed, slug, npz_p, meta_p)
        if not (npz_p.exists() and meta_p.exists()):
            print(f"\n--- [seed={seed}] Running {slug} (PS-MCMC-Block blk={blk_every}, L={hmc_L}) ---", flush=True)
            init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
            cfg = PSMCMCBlockConfig(
                n_particles=N_val,
                n_sweeps=T_main,
                lam_scale=1.0,
                block_every=blk_every,
                hmc_leapfrog=hmc_L,
                item_prec=1.0,
                log_every=max(2_000, T_main // 10),
                seed=seed,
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
            meta_p.write_text(json.dumps(_strip_arrays(res), indent=2, default=_json_default), encoding="utf-8")
        _record_pro(slug, f"PP-MCMC-Block (N={N_val})", N_val, T_main, npz_p, meta_p)

    # 6. STRIDE-NRPT (PT-EFP-GHMC, N=1, R=96, T=30k)
    if include_nrpt:
        slug = f"stride_nrpt_N1_T{nrpt_T // 1000}k"
        npz_p = sdir / f"{slug}.npz"
        meta_p = sdir / f"{slug}_meta.json"
        _ensure_seed0_linked(chamber, seed, slug, npz_p, meta_p)
        if not (npz_p.exists() and meta_p.exists()):
            print(f"\n--- [seed={seed}] Running {slug} (PT-EFP-GHMC N=1, R={nrpt_R}, T={nrpt_T}) ---", flush=True)
            d_precond = build_rollcall_diag_precond(ds, ref_draws=ideal_pool, item_prec=1.0, seed=seed)
            cfg = RollcallPTEFPConfig(
                n_cold=1,
                n_rungs=nrpt_R,
                tau_min=0.0,
                n_iters=nrpt_T,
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
                log_every=max(3_000, nrpt_T // 10),
                seed=seed,
            )
            res = run_rollcall_pt_efp_ghmc(ds, d_precond, bayes_init_draws=ideal_pool, config=cfg)
            np.savez(
                npz_p,
                z_bar_obs=res["z_bar_obs"],
                log_z_bar_obs=res["log_z_bar_obs"],
                z_final_obs=res["z_final_obs"],
                log_z_final_obs=res["log_z_final_obs"],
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
            meta_p.write_text(json.dumps(_strip_arrays(res), indent=2, default=_json_default), encoding="utf-8")
        _record_pro(slug, f"{display_name('stride_nrpt')} (N=1)", 1, nrpt_T, npz_p, meta_p)

    # Dual-coordinate Bregman distance D_L(z_bar || z_ref) vs STRIDE (N=8) on the same split
    ref_slug = f"stride_N{max(n_list)}_T{T_main // 1000}k"
    if ref_slug in seed_results["methods"]:
        z_ref = np.load(seed_results["methods"][ref_slug]["npz_path"])["z_bar_obs"]
        for sl, mrec in seed_results["methods"].items():
            if "npz_path" not in mrec:
                continue
            dd = np.load(mrec["npz_path"])
            z_cur = dd["z_bar_obs"] if "z_bar_obs" in dd else dd["z_obs"]
            mrec["dl_vs_stride_ref"] = float(bregman_d_l(z_cur, z_ref))
            mrec["rms_vs_stride_ref"] = float(np.sqrt(np.mean((z_cur - z_ref) ** 2)))

    out_json = sdir / "stage1_summary.json"
    out_json.write_text(json.dumps(seed_results, indent=2, default=_json_default), encoding="utf-8")
    return seed_results


# ---------------------------------------------------------------------------
# Stage 2: Certification on saved Stage-1 z_bar files
# ---------------------------------------------------------------------------

def run_stage2_certify(
    chamber: str,
    seeds: Sequence[int],
    ms_chamber_dir: Path,
    *,
    target_slugs: Sequence[str],
    nrpt_temps: int = 44,
    nrpt_tau_min: float = 0.30,
    nrpt_keep: int = 3_000,
    bg_chains: int = 32,
    bg_warmup: int = 500,
    bg_keep: int = 1_000,
) -> Dict[str, Any]:
    """Certify frozen Q_{z_bar} across seeds (Block-NRPT for Senate, prior-BG for House)."""
    cert_all: Dict[str, Any] = {"chamber": chamber, "seeds": list(seeds), "targets": {}}
    for s in seeds:
        sdir = ms_chamber_dir / f"seed{s}"
        cert_dir = sdir / "stage2_cert"
        cert_dir.mkdir(parents=True, exist_ok=True)
        ds = load_rollcall_dataset(chamber=chamber, seed=s)
        is_cont, is_cons = contested_consensus_masks(ds)
        ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=s)
        ref_nll = -ideal1d["log_p_true_test"]
        ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)

        for slug in target_slugs:
            npz_p = sdir / f"{slug}.npz"
            if not npz_p.exists():
                print(f"[MISSING] {npz_p}; skipping Stage-2 cert.", flush=True)
                continue
            d = np.load(npz_p)
            log_z = d["log_z_bar_obs"] if "log_z_bar_obs" in d else d["log_z_obs"]
            c_json = cert_dir / f"{slug}_cert.json"
            c_npz = cert_dir / f"{slug}_cert.npz"

            if c_json.exists() and c_npz.exists():
                meta = json.loads(c_json.read_text(encoding="utf-8"))
                print(f"[Cached Stage-2 seed={s} {slug}] gap={meta['gap_plugin']:.3e} NLL={meta['nll']:.5f}", flush=True)
            else:
                print(f"\n=== Stage-2 Cert ({chamber}, seed={s}, {slug}) ===", flush=True)
                if chamber == "senate":
                    cfg = BlockNRPTConfig(
                        n_replicates=4,
                        n_temps=nrpt_temps,
                        tau_min=nrpt_tau_min,
                        n_adapt_rounds=3,
                        n_adapt_steps_per_round=120,
                        n_warmup_equil=250,
                        n_keep=nrpt_keep,
                        rung_block=4,
                        item_prec=1.0,
                        lam_scale=1.0,
                        z_floor=1e-3,
                        seed=s,
                    )
                    res = run_qz_block_nrpt(
                        ds, log_z, config=cfg, init_draws_pool=ideal_pool,
                        ref_nll_ideal1d=ref_nll, label=f"Block-NRPT (s{s}/{slug})",
                    )
                else:
                    cfg = BlockGibbsQzConfig(
                        n_chains=bg_chains,
                        n_warmup=bg_warmup,
                        n_keep=bg_keep,
                        item_prec=1.0,
                        lam_scale=1.0,
                        z_floor=1e-3,
                        seed=s,
                    )
                    res = run_qz_block_gibbs(
                        ds, log_z, init_draws=None, config=cfg,
                        ref_nll_ideal1d=ref_nll, label=f"Prior-BG (s{s}/{slug})",
                    )
                ev = compute_full_stage1_metrics(
                    ds, res["pi_hat_test"], res["log_pi_yea_test"], res["log_pi_nay_test"],
                    res["log_p_true_test"], ref_nll, is_cont, is_cons, boot_seed=s,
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
                meta = _strip_arrays(res)
                meta["stage1_style_eval"] = ev
                c_json.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")

            cert_all["targets"].setdefault(slug, {})[str(s)] = meta

    out_p = ms_chamber_dir / "stage2_cert_aggregate.json"
    out_p.write_text(json.dumps(cert_all, indent=2, default=_json_default), encoding="utf-8")
    return cert_all


# ---------------------------------------------------------------------------
# Aggregate 5-seed Stage 1 summary & print clean Markdown table
# ---------------------------------------------------------------------------

def aggregate_stage1(chamber: str, seeds: Sequence[int], ms_chamber_dir: Path) -> Dict[str, Any]:
    per_seed: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        p = ms_chamber_dir / f"seed{s}/stage1_summary.json"
        if p.exists():
            per_seed[s] = json.loads(p.read_text(encoding="utf-8"))

    if not per_seed:
        raise FileNotFoundError(f"No stage1_summary.json found under {ms_chamber_dir}")

    # Preserve method ordering from the first seed
    first = per_seed[min(per_seed.keys())]
    slugs = list(first["methods"].keys())
    scalar_keys = [
        "nll", "nll_contested", "nll_consensus", "delta_nll_vs_ideal1d",
        "brier", "test_acc", "ece_20", "rpit_ece", "rpit_ece_contested",
        "pit_cov80", "pit_cov80_contested", "pit_cov80_consensus", "pit_cov90",
        "leg_cov80", "leg_cov90", "rc_cov80", "rc_cov90",
        "sr90", "max_nll", "n_gt_5_nats", "n_gt_10_nats",
    ]

    agg_methods: Dict[str, Any] = {}
    for sl in slugs:
        recs = [per_seed[s]["methods"][sl] for s in sorted(per_seed.keys()) if sl in per_seed[s]["methods"]]
        if not recs:
            continue
        m_agg: Dict[str, Any] = {
            "slug": sl,
            "display_label": recs[0]["display_label"],
            "N": recs[0]["N"],
            "T": recs[0]["T"],
            "n_seeds": len(recs),
            "seeds": [s for s in sorted(per_seed.keys()) if sl in per_seed[s]["methods"]],
            "wall_mean": float(np.nanmean([r["wall_seconds"] for r in recs])),
            "cloud": {},
            "snapshot": {},
            "per_seed_nll": [float(r["cloud"]["nll"]) for r in recs],
            "per_seed_delta_nll": [float(r["cloud"]["delta_nll_vs_ideal1d"]) for r in recs],
            "wins_vs_ideal1d": int(sum(1 for r in recs if r["cloud"]["delta_nll_vs_ideal1d"] < 0.0)),
        }
        for k in scalar_keys:
            vals = np.array([r["cloud"][k] for r in recs], dtype=np.float64)
            m_agg["cloud"][k] = {
                "mean": float(np.nanmean(vals)),
                "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        # Average reliability bins across seeds
        n_bins = len(recs[0]["cloud"]["bins"])
        avg_bins = []
        for b_i in range(n_bins):
            avg_bins.append(
                {
                    "bin": b_i + 1,
                    "logit_pi_bar": float(np.mean([r["cloud"]["bins"][b_i]["logit_pi_bar"] for r in recs])),
                    "logit_y_bar": float(np.mean([r["cloud"]["bins"][b_i]["logit_y_bar"] for r in recs])),
                    "pi_bar": float(np.mean([r["cloud"]["bins"][b_i]["pi_bar"] for r in recs])),
                    "y_bar": float(np.mean([r["cloud"]["bins"][b_i]["y_bar"] for r in recs])),
                }
            )
        m_agg["cloud"]["bins_mean"] = avg_bins

        # Snapshot NLL & ECE
        if recs[0]["snapshot"] is not None:
            for k in ("nll", "ece_20", "rpit_ece", "pit_cov80", "leg_cov90"):
                vals = np.array([r["snapshot"][k] for r in recs], dtype=np.float64)
                m_agg["snapshot"][k] = {
                    "mean": float(np.nanmean(vals)),
                    "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
        if "dl_vs_stride_ref" in recs[0]:
            vals = np.array([r["dl_vs_stride_ref"] for r in recs], dtype=np.float64)
            m_agg["dl_vs_stride_ref"] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        agg_methods[sl] = m_agg

    agg = {
        "chamber": chamber,
        "seeds": sorted(per_seed.keys()),
        "n_seeds": len(per_seed),
        "methods": agg_methods,
    }
    agg_path = ms_chamber_dir / "stage1_5seed_aggregate.json"
    agg_path.write_text(json.dumps(agg, indent=2, default=_json_default), encoding="utf-8")

    # Print summary table
    print(f"\n================ {chamber.upper()} STAGE 1: {len(per_seed)}-SEED SUMMARY (mean ± SD) ================", flush=True)
    hdr = f"{'Method':24s} | {'NLL':17s} | {'Δ vs 1D':12s} | {'Brier':7s} | {'Acc%':6s} | {'ECE20':7s} | {'rPIT-ECE':8s} | {'PIT-C80':7s} | {'Leg-C80':7s} | {'Leg-C90':7s} | {'SnapNLL':7s} | {'Wall':6s}"
    print(hdr)
    print("-" * len(hdr))
    for sl, m in agg_methods.items():
        c = m["cloud"]
        sn = f"{m['snapshot']['nll']['mean']:.5f}" if m["snapshot"] else "   —   "
        wt = f"{m['wall_mean']:5.0f}s" if math.isfinite(m["wall_mean"]) else "   —  "
        print(
            f"{m['display_label']:24s} | "
            f"{c['nll']['mean']:.5f} ± {c['nll']['sd']:.5f} | "
            f"{c['delta_nll_vs_ideal1d']['mean']:+.5f} ({m['wins_vs_ideal1d']}/{m['n_seeds']}) | "
            f"{c['brier']['mean']:.5f} | "
            f"{c['test_acc']['mean']*100:5.2f}% | "
            f"{c['ece_20']['mean']:.5f} | "
            f"{c['rpit_ece']['mean']:.5f}  | "
            f"{c['pit_cov80']['mean']:.4f}  | "
            f"{c['leg_cov80']['mean']:.4f}  | "
            f"{c['leg_cov90']['mean']:.4f}  | "
            f"{sn} | {wt}"
        )
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    parser.add_argument("--stage", type=str, default="stage1", choices=["stage1", "certify", "aggregate"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--ns", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--T", type=int, default=20_000)
    parser.add_argument("--no-nrpt", action="store_true")
    parser.add_argument("--nrpt-T", type=int, default=30_000)
    parser.add_argument("--nrpt-R", type=int, default=96)
    parser.add_argument(
        "--cert-targets",
        nargs="+",
        type=str,
        default=["stride_N8_T20k", "stride_N1_T20k", "stride_nrpt_N1_T30k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k"],
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    ms_chamber_dir = RESULTS_MS_ROOT / f"{args.chamber}_bpv1p0"
    ms_chamber_dir.mkdir(parents=True, exist_ok=True)
    include_nrpt = (not args.no_nrpt) and (args.chamber == "senate")

    if args.stage == "stage1":
        # Step 1: Launch all missing pscl::ideal R baselines in parallel on CPU
        launch_parallel_pscl_ideal(args.chamber, args.seeds, ms_chamber_dir, bpv=1.0)
        # Step 2: Run GPU solvers seed-by-seed (reusing Seed 0 cached artifacts)
        for s in args.seeds:
            print(f"\n==================== {args.chamber.upper()} STAGE 1: SEED {s} ====================", flush=True)
            run_stage1_for_seed(
                args.chamber,
                s,
                ms_chamber_dir,
                include_nrpt=include_nrpt,
                nrpt_T=args.nrpt_T,
                nrpt_R=args.nrpt_R,
                T_main=args.T,
                n_list=args.ns,
            )
            # Re-aggregate after every completed seed so partial progress is immediately usable
            aggregate_stage1(args.chamber, args.seeds, ms_chamber_dir)
    elif args.stage == "aggregate":
        aggregate_stage1(args.chamber, args.seeds, ms_chamber_dir)
    elif args.stage == "certify":
        run_stage2_certify(
            args.chamber,
            args.seeds,
            ms_chamber_dir,
            target_slugs=args.cert_targets,
        )

    print(f"\nCompleted {args.chamber} ({args.stage}) in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
