#!/usr/bin/env python3
"""Run Adaptive-Ladder DEO-NRPT-GHMC (`EFP-NRPT-GHMC`) and matched untempered
`EFP-inf-GHMC` (`R = 1`) on the Theophylline PK & ODE log-score benchmark
(`bateman` & `mm_ode`, `pointwise`, d=120, lam=sqrt(120)) across N in {1,2,4,8,16,32}
over all 10 evaluation seeds (10..19), plus 12-fold Bateman LOSO evaluation.

Evaluates against the exact converged 3D Gauss-Legendre (`GL_240x80x80`) reference
used by `exp_theoph_results.csv` and `theoph_loso_results.csv`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import logsumexp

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
from pro_efp.models import TheophModel
from pro_efp.theoph_pt_efp import (
    TheophEFPGHMCConfig,
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    make_theoph_efp_inf_ghmc_single_fn,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)
from theoph_analysis.loso_individualisation import (
    LOSO_N_GRID,
    make_loso_fold_dataset,
    score_held_out_from_grid_weights,
    summarize_loso,
)


def run_cell_nrpt_or_inf(
    tier: str,
    method: str,
    N: int,
    *,
    T: int,
    checkpoints: Sequence[int],
    n_rungs: int = 4,
    n_inner: int = 1,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
    adapt_sigma: bool = True,
    gain_c: float = 0.5,
    gain_beta: float = 0.75,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    variant: str = "main",
    run_seeds: Sequence[int] = EVAL_SEEDS,
    precond_cache: Dict[str, Dict[str, Any]] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one (tier, method, N) cell across all evaluation seeds in parallel via `jax.vmap`."""
    model, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
    if precond_cache is not None and tier in precond_cache:
        pc = precond_cache[tier]
    else:
        pc = build_theoph_diag_precond(model)
        if precond_cache is not None:
            precond_cache[tier] = pc
    d_blend = pc["d_blend"]

    tier_id = 0 if model.tier == "bateman" else 1
    cell_seed = 7000 + 1000 * tier_id + int(N)
    keys_b = make_theoph_seed_keys_pt(cell_seed, run_seeds)
    S_seeds = len(run_seeds)
    ckpts_valid = tuple(int(c) for c in checkpoints if int(c) <= T)

    if method in ("EFP-NRPT-GHMC", "EFP-NRPT-GHMC-matched"):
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
        kernel_label = f"deo_nrpt_inf_ghmc_R{n_rungs}"
    elif method == "EFP-inf-GHMC":
        cfg = TheophEFPGHMCConfig(
            n_particles=N,
            n_iters=T,
            l_lf=l_lf,
            n_inner=n_inner,
            gamma_mom=gamma_mom,
            step_jitter=step_jitter,
            adapt_sigma=adapt_sigma,
            z_floor=z_floor,
            gain_c=gain_c,
            gain_beta=gain_beta,
            gain_b=gain_b,
        )
        single_fn = make_theoph_efp_inf_ghmc_single_fn(model, d_blend, cfg, checkpoints=ckpts_valid)
        kernel_label = "inf_ghmc_R1"
    else:
        raise ValueError(f"Unknown method: {method}")

    batched_fn = jax.jit(jax.vmap(single_fn, in_axes=0))

    t0 = time.perf_counter()
    out = batched_fn(keys_b)
    jax.block_until_ready(out["log_z_bar_final"])
    wall_total_s = time.perf_counter() - t0
    wall_per_seed_s = wall_total_s / float(S_seeds)

    log_z_pr = np.asarray(out["log_z_pr_ckpts"], dtype=np.float64)    # (S, C, n)
    log_z_raw = np.asarray(out["log_z_raw_ckpts"], dtype=np.float64)  # (S, C, n)
    log_z_bar_fin = np.asarray(out["log_z_bar_final"], dtype=np.float64)  # (S, n)
    th_ckpts = np.asarray(out["theta_cold_ckpts"], dtype=np.float64)  # (S, C, N, 3)
    max_streak = np.asarray(out["max_streak_ckpts"], dtype=np.int64)  # (S, C)
    gt100 = np.asarray(out["gt100_ckpts"], dtype=np.int64)            # (S, C)
    failed_arr = np.asarray(out["failed"], dtype=bool)
    diverged_arr = np.asarray(out["diverged"], dtype=bool)
    first_fail_arr = np.asarray(out["time_to_first_failure"], dtype=np.int64)
    init_ev = int(out["init_evals"][0])
    grad_ev_per_ip = float(out["grad_evals_per_iter_part"][0])
    tot_ev_per_ip = float(out["total_evals_per_iter_part"][0])

    acc_cold = np.asarray(out["acc_cold_tail"], dtype=np.float64)
    psi_ac1 = np.asarray(out["psi_ac1_cold_tail"], dtype=np.float64)
    n_floored = np.asarray(out["n_z_bar_floored"], dtype=np.int64)
    z_bar_min = np.asarray(out["z_bar_min"], dtype=np.float64)
    is_nrpt = method != "EFP-inf-GHMC"
    min_sw = np.asarray(out["min_swap_tail"], dtype=np.float64) if is_nrpt else np.full(S_seeds, np.nan)
    mean_sw = np.asarray(out["mean_swap_tail"], dtype=np.float64) if is_nrpt else np.full(S_seeds, np.nan)
    lam_bar = np.asarray(out["lambda_barrier_tail"], dtype=np.float64) if is_nrpt else np.full(S_seeds, np.nan)
    rts = np.asarray(out["round_trips_tail"], dtype=np.int64) if is_nrpt else np.zeros(S_seeds, dtype=np.int64)
    eps_froz = np.asarray(out["eps_frozen"], dtype=np.float64)
    om_froz = np.asarray(out["omega_frozen"], dtype=np.float64)
    taus_froz = np.asarray(out["taus_frozen"], dtype=np.float64) if is_nrpt else None

    # Evaluate converged GL metrics for PR-averaged z_bar at all checkpoints, PLUS raw final z_T
    t0_eval = time.perf_counter()
    valid_pairs = []
    valid_lzs = []
    for c_idx, ckpt in enumerate(ckpts_valid):
        for s_idx in range(S_seeds):
            failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
            if not failed_now:
                valid_pairs.append(("pr", ckpt, s_idx))
                valid_lzs.append(log_z_pr[s_idx, c_idx])
    # Also evaluate raw final z_T (for direct comparison of PR-averaged vs raw iterate)
    for s_idx in range(S_seeds):
        if not bool(failed_arr[s_idx]):
            valid_pairs.append(("raw", T, s_idx))
            valid_lzs.append(log_z_raw[s_idx, -1])

    batch_metrics = (
        theoph_evaluate_tilt_metrics_batched(np.stack(valid_lzs, axis=0), ref, pre)
        if valid_lzs
        else []
    )
    wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_lzs), 1)
    metrics_map = {pair: m for pair, m in zip(valid_pairs, batch_metrics)}

    rows: List[Dict[str, Any]] = []
    thresh_A = math.log(3.0)
    target_label = f"theoph_{model.tier}"

    for c_idx, ckpt in enumerate(ckpts_valid):
        for s_idx, r_seed in enumerate(run_seeds):
            failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
            div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
            ttff = int(first_fail_arr[s_idx]) if failed_now else 0
            bank_frac_A = (
                float(np.mean(th_ckpts[s_idx, c_idx, :, 0] > thresh_A))
                if not failed_now
                else float("nan")
            )
            if not failed_now:
                m = dict(metrics_map[("pr", ckpt, s_idx)])
                m["bank_frac_A"] = bank_frac_A
            else:
                m = {
                    k: float("nan")
                    for k in (
                        "V", "G_bar", "G", "S", "kl_fwd", "kl_rev", "J_gap",
                        "W1_ka", "W1_ke", "W1_V", "subpop_wt_err", "tilt_mass_A",
                        "bank_frac_A", "cov_90",
                    )
                }

            raw_m = metrics_map.get(("raw", T, s_idx)) if ckpt == T else None
            drift_dl = (
                bregman_div_from_log_np(log_z_raw[s_idx, c_idx], log_z_pr[s_idx, c_idx])
                if not failed_now
                else float("nan")
            )
            evals_now = int(round(init_ev + ckpt * N * tot_ev_per_ip))
            grad_evals_now = int(round(ckpt * N * grad_ev_per_ip))
            wall_s_now = wall_per_seed_s * (float(ckpt) / float(T))

            eps_cold_s = float(eps_froz[s_idx, -1]) if is_nrpt else float(eps_froz[s_idx])
            om_cold_s = om_froz[s_idx, -1].tolist() if is_nrpt else om_froz[s_idx].tolist()
            tunables_dict = {
                "tier": model.tier,
                "mode": model.mode,
                "n_rungs": n_rungs if is_nrpt else 1,
                "n_inner": n_inner,
                "l_lf": l_lf,
                "gamma_mom": gamma_mom,
                "step_jitter": step_jitter,
                "adapt_sigma": adapt_sigma,
                "gain_c": gain_c,
                "gain_beta": gain_beta,
                "gain_b": gain_b,
                "z_floor": z_floor,
                "eps_cold": eps_cold_s,
                "omega_cold": om_cold_s,
                "taus_frozen": taus_froz[s_idx].tolist() if taus_froz is not None else [1.0],
                "ref_grid": "GL_240x80x80_ka3",
            }
            rows.append(
                {
                    "experiment": "exp_theoph_nrpt",
                    "target": target_label,
                    "tier": model.tier,
                    "mode": model.mode,
                    "method": method,
                    "kernel": kernel_label,
                    "variant": variant,
                    "N": int(N),
                    "k": 3,
                    "d": int(model.n),
                    "seed": int(r_seed),
                    "checkpoint": int(ckpt),
                    "iters": int(ckpt),
                    "evals": evals_now,
                    "grad_evals": grad_evals_now,
                    "evals_per_iter_part": tot_ev_per_ip,
                    "grad_evals_per_iter_part": grad_ev_per_ip,
                    "wall_clock_s": wall_s_now,
                    "wall_s_eval": wall_eval_per,
                    **m,
                    "V_raw_final": float(raw_m["V"]) if raw_m is not None else float("nan"),
                    "G_bar_raw_final": float(raw_m["G_bar"]) if raw_m is not None else float("nan"),
                    "drift_DL": float(drift_dl),
                    "acc_cold_tail": float(acc_cold[s_idx]),
                    "min_swap_tail": float(min_sw[s_idx]),
                    "mean_swap_tail": float(mean_sw[s_idx]),
                    "lambda_barrier_tail": float(lam_bar[s_idx]),
                    "round_trips_tail": int(rts[s_idx]),
                    "psi_ac1_cold_tail": float(psi_ac1[s_idx]),
                    "z_bar_min": float(z_bar_min[s_idx]),
                    "n_z_bar_floored": int(n_floored[s_idx]),
                    "max_rej_streak": int(max_streak[s_idx, c_idx]),
                    "stall_frac_gt100": float(gt100[s_idx, c_idx]) / float(max(ckpt * N, 1)),
                    "failed": failed_now,
                    "diverged": div_now,
                    "time_to_first_failure": ttff,
                    "tunables": json.dumps(tunables_dict),
                }
            )

    f_rows = [r for r in rows if r["checkpoint"] == T]
    ok_rows = [r for r in f_rows if not r["failed"]]
    cell_summary = {
        "tier": tier,
        "method": method,
        "variant": variant,
        "N": int(N),
        "T": int(T),
        "fails": int(sum(1 for r in f_rows if r["failed"])),
        "V_mean": float(np.mean([r["V"] for r in ok_rows])) if ok_rows else float("nan"),
        "V_sd": float(np.std([r["V"] for r in ok_rows], ddof=1)) if len(ok_rows) > 1 else 0.0,
        "V_raw_mean": float(np.mean([r["V_raw_final"] for r in ok_rows])) if ok_rows else float("nan"),
        "G_bar_mean": float(np.mean([r["G_bar"] for r in ok_rows])) if ok_rows else float("nan"),
        "S_mean": float(np.mean([r["S"] for r in ok_rows])) if ok_rows else float("nan"),
        "W1_ka_mean": float(np.mean([r["W1_ka"] for r in ok_rows])) if ok_rows else float("nan"),
        "subpop_wt_err_mean": float(np.mean([r["subpop_wt_err"] for r in ok_rows])) if ok_rows else float("nan"),
        "cov_90_mean": float(np.mean([r["cov_90"] for r in ok_rows])) if ok_rows else float("nan"),
        "acc_cold_mean": float(np.mean(acc_cold)),
        "sw_min_mean": float(np.nanmean(min_sw)) if is_nrpt else float("nan"),
        "sw_mean_mean": float(np.nanmean(mean_sw)) if is_nrpt else float("nan"),
        "rt_tail_mean": float(np.mean(rts)) if is_nrpt else 0.0,
        "psi_ac1_mean": float(np.mean(psi_ac1)),
        "n_floored_total": int(np.sum(n_floored)),
        "wall_per_seed_s": float(wall_per_seed_s),
        "wall_total_10seeds_s": float(wall_total_s),
    }
    return rows, cell_summary


def run_loso_nrpt_methods(
    n_grid: Sequence[int] = LOSO_N_GRID,
    run_seed: int = 10,
    n_rungs: int = 4,
    gain_c: float = 0.5,
    gain_beta: float = 0.75,
    gain_b: float = 500.0,
    gain_c_matched: float = 0.5,
    gain_beta_matched: float = 0.75,
    gain_b_matched: float = 200.0,
    T_main: int = 20_000,
    T_matched: int = 6_000,
) -> pd.DataFrame:
    """Run 12-fold Bateman LOSO for EFP-NRPT-GHMC, EFP-NRPT-GHMC-matched, and EFP-inf-GHMC."""
    _, ds, _, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    S = int(ds["S"])
    M = int(ds["M"])
    n_train = (S - 1) * M  # 110
    lam_train = math.sqrt(float(n_train))

    log_w_grid = pre["log_w"]
    log_phi_pt = pre["log_Phi_pt"]
    phi_pt = pre["Phi"]
    cdf_pt = pre["Psi_grid"]

    rows: List[Dict[str, Any]] = []
    for s in range(S):
        t0_f = time.perf_counter()
        ds_fold = make_loso_fold_dataset(ds, held_out_s=s)
        model_fold = TheophModel(ds_fold, tier="bateman", mode="pointwise")
        d_blend = build_theoph_diag_precond(model_fold)["d_blend"]

        cols_s = np.arange(s * M, (s + 1) * M, dtype=np.int64)
        cols_train = np.delete(np.arange(S * M, dtype=np.int64), cols_s)
        phi_train_grid = phi_pt[:, cols_train]
        lp_test_grid = log_phi_pt[:, cols_s]
        cdf_test_grid = cdf_pt[:, cols_s]

        for N in n_grid:
            cell_seed = 7000 + int(N)
            key_s = make_theoph_seed_keys_pt(cell_seed, [run_seed])[0]

            specs = [
                (
                    "EFP-NRPT-GHMC",
                    TheophPTEFPConfig(
                        n_cold=N, n_rungs=n_rungs, n_iters=T_main, n_inner=1,
                        gain_c=gain_c, gain_beta=gain_beta, gain_b=gain_b,
                    ),
                    T_main,
                ),
                (
                    "EFP-NRPT-GHMC-matched",
                    TheophPTEFPConfig(
                        n_cold=N, n_rungs=n_rungs, n_iters=T_matched, n_inner=1,
                        gain_c=gain_c_matched, gain_beta=gain_beta_matched, gain_b=gain_b_matched,
                    ),
                    T_matched,
                ),
                (
                    "EFP-inf-GHMC",
                    TheophEFPGHMCConfig(
                        n_particles=N, n_iters=T_main, n_inner=1,
                        gain_c=gain_c, gain_beta=gain_beta, gain_b=gain_b,
                    ),
                    T_main,
                ),
            ]
            for method_name, cfg, t_end in specs:
                if isinstance(cfg, TheophPTEFPConfig):
                    fn = jax.jit(make_theoph_pt_efp_single_fn(model_fold, d_blend, cfg, checkpoints=(t_end,)))
                else:
                    fn = jax.jit(make_theoph_efp_inf_ghmc_single_fn(model_fold, d_blend, cfg, checkpoints=(t_end,)))
                out = fn(key_s)
                log_z_bar = np.asarray(out["log_z_bar_final"], dtype=np.float64)
                eta_T = (lam_train / float(n_train)) * np.exp(-log_z_bar)
                log_q_unnorm = log_w_grid + (phi_train_grid @ eta_T)
                log_q_z = log_q_unnorm - float(logsumexp(log_q_unnorm))
                q_z = np.exp(log_q_z)
                sc = score_held_out_from_grid_weights(q_z, log_q_z, lp_test_grid, cdf_test_grid)
                rows.append({"fold": s, "method": method_name, "N": int(N), "type": "tilt", **sc})

        print(f"  [LOSO NRPT] Fold {s + 1:2d}/12 complete in {time.perf_counter() - t0_f:.1f}s", flush=True)

    df_new = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "theoph_nrpt_loso_results.csv"
    df_new.to_csv(out_csv, index=False)

    # Merge with existing Q*(quad) rows to compute exact paired differences vs Q*(GL)
    base_loso_path = RESULTS_DIR / "theoph_loso_results.csv"
    if base_loso_path.exists():
        df_base = pd.read_csv(base_loso_path)
        df_merged = pd.concat([df_base[df_base["method"] == "Q* (quad)"], df_new], ignore_index=True)
        loso_summ = [r for r in summarize_loso(df_merged) if r["method"] != "Q* (quad)"]
        with open(RESULTS_DIR / "theoph_nrpt_loso_summary.json", "w") as f:
            json.dump(loso_summ, f, indent=2)
    return df_new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-rungs", type=int, default=4)
    parser.add_argument("--n-inner", type=int, default=1)
    parser.add_argument("--T-main", type=int, default=20_000)
    parser.add_argument("--T-matched", type=int, default=6_000)
    parser.add_argument("--gain-c", type=float, default=2.0)
    parser.add_argument("--gain-beta", type=float, default=1.0)
    parser.add_argument("--gain-b", type=float, default=500.0)
    parser.add_argument("--gain-c-matched", type=float, default=2.0)
    parser.add_argument("--gain-beta-matched", type=float, default=1.0)
    parser.add_argument("--gain-b-matched", type=float, default=100.0)
    parser.add_argument("--skip-loso", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "exp_theoph_nrpt_results.csv"
    summary_path = RESULTS_DIR / "theoph_nrpt_summary.json"

    if csv_path.exists() and not args.force:
        df_existing = pd.read_csv(csv_path)
        all_rows = df_existing.to_dict("records")
        done_cells = set(
            zip(df_existing["tier"], df_existing["method"], df_existing["N"], df_existing["variant"])
        )
        print(f"Loaded {len(all_rows)} existing rows ({len(done_cells)} completed cells).", flush=True)
    else:
        all_rows = []
        done_cells = set()

    cell_summaries: List[Dict[str, Any]] = []
    precond_cache: Dict[str, Dict[str, Any]] = {}

    method_specs = [
        ("EFP-NRPT-GHMC", "main", args.T_main, DEFAULT_CHECKPOINTS, args.gain_c, args.gain_beta, args.gain_b),
        (
            "EFP-NRPT-GHMC-matched",
            "matched_evals",
            args.T_matched,
            (1250, 2500, 5000, args.T_matched),
            args.gain_c_matched,
            args.gain_beta_matched,
            args.gain_b_matched,
        ),
        ("EFP-inf-GHMC", "main", args.T_main, DEFAULT_CHECKPOINTS, args.gain_c, args.gain_beta, args.gain_b),
    ]

    for tier in ("bateman", "mm_ode"):
        for method, variant, T_run, ckpts, gc, gb_exp, gb_off in method_specs:
            for N in THEOPH_N_GRID:
                cell_key = (tier, method, int(N), variant)
                if cell_key in done_cells:
                    print(f"  [skip cached] {tier:7s} {method:22s} N={N:2d}", flush=True)
                    continue
                rows, cs = run_cell_nrpt_or_inf(
                    tier=tier,
                    method=method,
                    N=N,
                    T=T_run,
                    checkpoints=ckpts,
                    n_rungs=args.n_rungs,
                    n_inner=args.n_inner,
                    gain_c=gc,
                    gain_beta=gb_exp,
                    gain_b=gb_off,
                    variant=variant,
                    run_seeds=EVAL_SEEDS,
                    precond_cache=precond_cache,
                )
                all_rows.extend(rows)
                cell_summaries.append(cs)
                done_cells.add(cell_key)
                pd.DataFrame(all_rows).to_csv(csv_path, index=False)

                sw_str = f"sw=[{cs['sw_min_mean']:.2f},{cs['sw_mean_mean']:.2f}] RTs={cs['rt_tail_mean']:.0f}" if method != "EFP-inf-GHMC" else "R=1"
                print(
                    f"  [{tier:7s}] {method:22s} N={N:2d} (T={T_run//1000}k): "
                    f"V={cs['V_mean']:.3e} (raw={cs['V_raw_mean']:.3e}) G_bar={cs['G_bar_mean']:.3e} "
                    f"W1_ka={cs['W1_ka_mean']:.4f} wt_err={cs['subpop_wt_err_mean']:.4f} "
                    f"cov90={cs['cov_90_mean']:.3f} fails={cs['fails']}/10 "
                    f"acc={cs['acc_cold_mean']:.3f} {sw_str} wall={cs['wall_total_10seeds_s']:.1f}s",
                    flush=True,
                )

    with open(summary_path, "w") as f:
        json.dump(
            {
                "config": vars(args),
                "precond": {k: {pk: np.asarray(pv).tolist() for pk, pv in v.items()} for k, v in precond_cache.items()},
                "cells": cell_summaries,
            },
            f,
            indent=2,
        )
    print(f"Saved {len(all_rows)} rows to {csv_path} and summary to {summary_path}.", flush=True)

    if not args.skip_loso:
        print("\n=== Running 12-Fold Bateman LOSO Evaluation ===", flush=True)
        run_loso_nrpt_methods(
            n_rungs=args.n_rungs,
            gain_c=args.gain_c,
            gain_beta=args.gain_beta,
            gain_b=args.gain_b,
            gain_c_matched=args.gain_c_matched,
            gain_beta_matched=args.gain_beta_matched,
            gain_b_matched=args.gain_b_matched,
            T_main=args.T_main,
            T_matched=args.T_matched,
        )
    print(f"All NRPT comparison runs complete in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
