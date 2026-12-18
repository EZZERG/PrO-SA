#!/usr/bin/env python3
"""Compare frozen Q_{z_T} (raw last iterate) vs Q_{z_bar} (Polyak-Ruppert tail average)
for 5 seeds of Theophylline log-score with Adaptive-Ladder DEO-NRPT-GHMC (`EFP-NRPT-GHMC`).

Runs strictly log-score (`mode="pointwise"`, d=120, lam=sqrt(120)):
  1. Tier 1 (`bateman`) & Tier 2 (`mm_ode`), canonical gain (c=2.0, beta=1.0, b=500),
     T=20,000, R=4, N in {1, 2, 4, 8, 16, 32}, 5 seeds (10..14).
  2. Tier 1 (`bateman`), slower-decay Polyak-Juditsky gain (c=0.5, beta=0.75, b=500),
     T=20,000, R=4, N in {1, 2, 4, 8, 16, 32}, 5 seeds (10..14) as a gain-decay sensitivity check.

Evaluates FULL 3D Gauss-Legendre (`GL_240x80x80`) Q_z metrics for BOTH raw z_t and
Polyak-Ruppert z_bar at all checkpoints (1250, 2500, 5000, 10000, 20000).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import jax
import numpy as np
import pandas as pd

from pro_efp.exp_theoph import (
    DEFAULT_CHECKPOINTS,
    EVAL_SEEDS,
    RESULTS_DIR,
    THEOPH_N_GRID,
    make_theoph_model_and_ref,
)
from pro_efp.metrics import (
    bregman_div_from_log_np,
    theoph_evaluate_tilt_metrics_batched,
)
from pro_efp.theoph_pt_efp import (
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)


METRIC_KEYS = (
    "V",
    "G_bar",
    "G",
    "S",
    "kl_fwd",
    "kl_rev",
    "J_gap",
    "W1_ka",
    "W1_ke",
    "W1_V",
    "subpop_wt_err",
    "cov_90",
)


def run_cell(
    tier: str,
    N: int,
    *,
    schedule_tag: str,
    gain_c: float,
    gain_beta: float,
    gain_b: float,
    T: int = 20_000,
    n_rungs: int = 4,
    n_inner: int = 1,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
    adapt_sigma: bool = True,
    z_floor: float = 1e-4,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    run_seeds: Sequence[int] = EVAL_SEEDS[:5],
    model_cache: Dict[str, Tuple[Any, Any, Any, Any, Dict[str, Any]]] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if model_cache is not None and tier in model_cache:
        model, _, ref, pre, pc = model_cache[tier]
    else:
        model, ds, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        pc = build_theoph_diag_precond(model)
        if model_cache is not None:
            model_cache[tier] = (model, ds, ref, pre, pc)

    d_blend = pc["d_blend"]
    tier_id = 0 if model.tier == "bateman" else 1
    cell_seed = 7000 + 1000 * tier_id + int(N)
    keys_b = make_theoph_seed_keys_pt(cell_seed, run_seeds)
    S_seeds = len(run_seeds)
    ckpts_valid = tuple(int(c) for c in checkpoints if int(c) <= T)

    cfg = TheophPTEFPConfig(
        n_cold=N,
        n_rungs=n_rungs,
        n_iters=T,
        l_lf=l_lf,
        n_inner=n_inner,
        gamma_mom=gamma_mom,
        step_jitter=step_jitter,
        adapt_ladder=True,
        n_ladder_rounds=5,
        adapt_sigma=adapt_sigma,
        z_floor=z_floor,
        gain_c=gain_c,
        gain_beta=gain_beta,
        gain_b=gain_b,
    )
    single_fn = make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=ckpts_valid)
    batched_fn = jax.jit(jax.vmap(single_fn, in_axes=0))

    t0 = time.perf_counter()
    out = batched_fn(keys_b)
    jax.block_until_ready(out["log_z_bar_final"])
    wall_total_s = time.perf_counter() - t0

    log_z_pr = np.asarray(out["log_z_pr_ckpts"], dtype=np.float64)    # (S, C, n)
    log_z_raw = np.asarray(out["log_z_raw_ckpts"], dtype=np.float64)  # (S, C, n)
    log_z_bar_fin = np.asarray(out["log_z_bar_final"], dtype=np.float64)
    # Sanity check: final checkpoint PR matches log_z_bar_final identically
    assert np.allclose(log_z_pr[:, -1, :], log_z_bar_fin, rtol=1e-12, atol=1e-12)

    failed_arr = np.asarray(out["failed"], dtype=bool)
    first_fail_arr = np.asarray(out["time_to_first_failure"], dtype=np.int64)
    acc_cold = np.asarray(out["acc_cold_tail"], dtype=np.float64)
    min_sw = np.asarray(out["min_swap_tail"], dtype=np.float64)
    mean_sw = np.asarray(out["mean_swap_tail"], dtype=np.float64)
    rts = np.asarray(out["round_trips_tail"], dtype=np.int64)
    n_floored = np.asarray(out["n_z_bar_floored"], dtype=np.int64)

    # Batch-evaluate FULL GL quadrature metrics for BOTH Polyak (pr) and last-iterate (raw) at ALL checkpoints
    pairs: List[Tuple[str, int, int]] = []
    lzs: List[np.ndarray] = []
    for c_idx, ckpt in enumerate(ckpts_valid):
        for s_idx in range(S_seeds):
            failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
            if not failed_now:
                pairs.append(("polyak", ckpt, s_idx))
                lzs.append(log_z_pr[s_idx, c_idx])
                pairs.append(("z_T", ckpt, s_idx))
                lzs.append(log_z_raw[s_idx, c_idx])

    t0_eval = time.perf_counter()
    batch_metrics = (
        theoph_evaluate_tilt_metrics_batched(np.stack(lzs, axis=0), ref, pre) if lzs else []
    )
    wall_eval_s = time.perf_counter() - t0_eval
    metrics_map = {p: m for p, m in zip(pairs, batch_metrics)}

    rows: List[Dict[str, Any]] = []
    for c_idx, ckpt in enumerate(ckpts_valid):
        for s_idx, r_seed in enumerate(run_seeds):
            failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
            drift_dl = (
                bregman_div_from_log_np(log_z_raw[s_idx, c_idx], log_z_pr[s_idx, c_idx])
                if not failed_now
                else float("nan")
            )
            max_abs_logz_diff = (
                float(np.max(np.abs(log_z_raw[s_idx, c_idx] - log_z_pr[s_idx, c_idx])))
                if not failed_now
                else float("nan")
            )
            for estimator in ("polyak", "z_T"):
                if not failed_now:
                    m = metrics_map[(estimator, ckpt, s_idx)]
                else:
                    m = {k: float("nan") for k in METRIC_KEYS}
                row = {
                    "tier": tier,
                    "schedule": schedule_tag,
                    "gain_c": float(gain_c),
                    "gain_beta": float(gain_beta),
                    "gain_b": float(gain_b),
                    "N": int(N),
                    "T": int(T),
                    "n_rungs": int(n_rungs),
                    "seed": int(r_seed),
                    "checkpoint": int(ckpt),
                    "estimator": estimator,
                    "failed": failed_now,
                    "drift_DL_zT_to_zbar": float(drift_dl),
                    "max_abs_logz_diff": float(max_abs_logz_diff),
                    "acc_cold_tail": float(acc_cold[s_idx]),
                    "min_swap_tail": float(min_sw[s_idx]),
                    "mean_swap_tail": float(mean_sw[s_idx]),
                    "round_trips_tail": int(rts[s_idx]),
                    "n_z_bar_floored": int(n_floored[s_idx]),
                    "wall_total_5seeds_s": float(wall_total_s),
                    "wall_eval_s": float(wall_eval_s),
                }
                for k in METRIC_KEYS:
                    row[k] = float(m[k])
                rows.append(row)

    # Compute paired summary at final checkpoint T
    summary: Dict[str, Any] = {
        "tier": tier,
        "schedule": schedule_tag,
        "gain": [gain_c, gain_beta, gain_b],
        "N": int(N),
        "T": int(T),
        "seeds": [int(s) for s in run_seeds],
        "fails": int(np.sum(failed_arr)),
        "acc_cold_mean": float(np.mean(acc_cold)),
        "min_swap_mean": float(np.mean(min_sw)),
        "mean_swap_mean": float(np.mean(mean_sw)),
        "rt_tail_mean": float(np.mean(rts)),
        "n_floored_total": int(np.sum(n_floored)),
        "wall_run_s": float(wall_total_s),
        "wall_eval_s": float(wall_eval_s),
        "final_paired": {},
    }

    pr_fin = [r for r in rows if r["checkpoint"] == T and r["estimator"] == "polyak" and not r["failed"]]
    zt_fin = [r for r in rows if r["checkpoint"] == T and r["estimator"] == "z_T" and not r["failed"]]
    assert len(pr_fin) == len(zt_fin)
    summary["drift_DL_mean"] = float(np.mean([r["drift_DL_zT_to_zbar"] for r in pr_fin])) if pr_fin else float("nan")

    for k in ("V", "G_bar", "S", "kl_fwd", "kl_rev", "J_gap", "W1_ka", "W1_ke", "W1_V", "subpop_wt_err", "cov_90"):
        a_pr = np.array([r[k] for r in pr_fin], dtype=np.float64)
        a_zt = np.array([r[k] for r in zt_fin], dtype=np.float64)
        if k == "cov_90":
            err_pr = np.abs(a_pr - 0.90)
            err_zt = np.abs(a_zt - 0.90)
            pr_wins = int(np.sum(err_pr < err_zt))
            ties = int(np.sum(err_pr == err_zt))
            summary["final_paired"][k] = {
                "polyak_mean": float(np.mean(a_pr)),
                "polyak_sd": float(np.std(a_pr, ddof=1)) if len(a_pr) > 1 else 0.0,
                "z_T_mean": float(np.mean(a_zt)),
                "z_T_sd": float(np.std(a_zt, ddof=1)) if len(a_zt) > 1 else 0.0,
                "polyak_closer_to_0.90": pr_wins,
                "ties": ties,
            }
        else:
            ratios = a_zt / np.maximum(a_pr, 1e-30)
            summary["final_paired"][k] = {
                "polyak_mean": float(np.mean(a_pr)),
                "polyak_sd": float(np.std(a_pr, ddof=1)) if len(a_pr) > 1 else 0.0,
                "z_T_mean": float(np.mean(a_zt)),
                "z_T_sd": float(np.std(a_zt, ddof=1)) if len(a_zt) > 1 else 0.0,
                "mean_ratio_zT_over_polyak": float(np.mean(a_zt) / np.maximum(np.mean(a_pr), 1e-30)),
                "geomean_ratio_zT_over_polyak": float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-30))))),
                "polyak_wins_of_5": int(np.sum(a_pr < a_zt)),
                "per_seed_polyak": [float(x) for x in a_pr],
                "per_seed_z_T": [float(x) for x in a_zt],
            }

    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EVAL_SEEDS[:5]))
    parser.add_argument("--ns", nargs="+", type=int, default=list(THEOPH_N_GRID))
    parser.add_argument("--T", type=int, default=20_000)
    parser.add_argument("--n-rungs", type=int, default=4)
    parser.add_argument("--skip-beta075", action="store_true")
    args = parser.parse_args()

    run_seeds = tuple(int(s) for s in args.seeds)
    n_grid = tuple(int(n) for n in args.ns)
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "theoph_nrpt_zT_vs_polyak_5seeds.csv"
    json_path = RESULTS_DIR / "theoph_nrpt_zT_vs_polyak_5seeds.json"

    specs: List[Tuple[str, str, float, float, float]] = [
        ("bateman", "beta1.0_canonical", 2.0, 1.0, 500.0),
        ("mm_ode", "beta1.0_canonical", 2.0, 1.0, 500.0),
    ]
    if not args.skip_beta075:
        specs.append(("bateman", "beta0.75_polyak", 0.5, 0.75, 500.0))

    model_cache: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []

    print(
        f"Running 5-seed Theophylline log-score NRPT (Q_{{z_T}} vs Q_{{z_bar}}) "
        f"with seeds={run_seeds}, T={args.T}, R={args.n_rungs}",
        flush=True,
    )
    for tier, sched, gc, gbeta, gb in specs:
        print(f"\n=== Tier={tier} | Schedule={sched} (c={gc}, beta={gbeta}, b={gb}) ===", flush=True)
        for N in n_grid:
            rows, summ = run_cell(
                tier=tier,
                N=N,
                schedule_tag=sched,
                gain_c=gc,
                gain_beta=gbeta,
                gain_b=gb,
                T=args.T,
                n_rungs=args.n_rungs,
                run_seeds=run_seeds,
                model_cache=model_cache,
            )
            all_rows.extend(rows)
            all_summaries.append(summ)
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)

            fp = summ["final_paired"]
            print(
                f"  N={N:2d} | "
                f"V: PR={fp['V']['polyak_mean']:.3e} vs zT={fp['V']['z_T_mean']:.3e} "
                f"(x{fp['V']['mean_ratio_zT_over_polyak']:.2f}, PR {fp['V']['polyak_wins_of_5']}/5) | "
                f"G_bar: PR={fp['G_bar']['polyak_mean']:.3e} vs zT={fp['G_bar']['z_T_mean']:.3e} "
                f"(x{fp['G_bar']['mean_ratio_zT_over_polyak']:.2f}, PR {fp['G_bar']['polyak_wins_of_5']}/5) | "
                f"KL_fwd: PR={fp['kl_fwd']['polyak_mean']:.3e} vs zT={fp['kl_fwd']['z_T_mean']:.3e} "
                f"(x{fp['kl_fwd']['mean_ratio_zT_over_polyak']:.2f}) | "
                f"W1_ka: PR={fp['W1_ka']['polyak_mean']:.4f} vs zT={fp['W1_ka']['z_T_mean']:.4f} "
                f"(PR {fp['W1_ka']['polyak_wins_of_5']}/5) | "
                f"wall={summ['wall_run_s']:.1f}s+{summ['wall_eval_s']:.1f}s",
                flush=True,
            )

    with open(json_path, "w") as f:
        json.dump(
            {
                "config": {
                    "seeds": list(run_seeds),
                    "T": int(args.T),
                    "n_rungs": int(args.n_rungs),
                    "mode": "pointwise_log_score",
                    "checkpoints": list(DEFAULT_CHECKPOINTS),
                },
                "cells": all_summaries,
                "total_wall_s": float(time.perf_counter() - t_start),
            },
            f,
            indent=2,
        )

    print(
        f"\nSaved {len(all_rows)} rows to {csv_path} and summary to {json_path} "
        f"(total {time.perf_counter() - t_start:.1f}s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
