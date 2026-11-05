"""Follow-up driver script implementing all tasks in `markdowns/theoph_followup.md`:
  Step 1: Stage 0 Pre-Check update with Two-Stage Gaussian reference (`fig_theoph_stage0_precheck.{pdf,png}`)
  Step 2: N=1 across all 6 methods + EFP-ULA rerun at h = 2^-7 across N in {1, 2, 4, 8, 16, 32} + MEADS warmup timing
  Step 3: §1 Fitted distributions from runs at seed=10, N in {1, 2, 8, 32} (`fig_theoph_bands_runs.{pdf,png}`, `fig_theoph_marginals_runs.{pdf,png}`)
  Step 4: §4 Leave-One-Subject-Out (LOSO, Bateman 12 folds, d=110) (`results/theoph_loso_results.csv`, `fig_theoph_loso.{pdf,png}`)
  Step 5: §3 Large-N sweep N in {64, 128, 256, 512, 1024}, 3 seeds (10, 11, 12), both tiers (`results/theoph_large_N_results.csv`, `fig_theoph_large_N.{pdf,png}`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

import pro_efp.config  # noqa: F401
from pro_efp.exp_theoph import (
    DEFAULT_CHECKPOINTS,
    EVAL_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    THEOPH_METHODS,
    THEOPH_N_GRID,
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
    run_theoph_cell,
    run_theoph_stage0_precheck,
    tune_theoph_ula_step,
)
from pro_efp.metrics import (
    theoph_evaluate_cloud_metrics_batched,
    theoph_evaluate_tilt_metrics_batched,
)
from pro_efp.reference import compute_theoph_reference_convergence
from scripts.run_theoph import generate_theoph_figures, write_theoph_summary
from theoph_analysis.loso_individualisation import run_loso_all_methods, summarize_loso


def _weighted_quantiles_2d(
    values_mt: np.ndarray,
    weights_m: np.ndarray,
    quantiles: Sequence[float] = (0.05, 0.50, 0.95),
) -> np.ndarray:
    """Compute weighted quantiles along axis 0 for each column of `values_mt`."""
    out = np.zeros((len(quantiles), values_mt.shape[1]), dtype=np.float64)
    w_norm = weights_m / np.sum(weights_m)
    for t_i in range(values_mt.shape[1]):
        col = values_mt[:, t_i]
        order = np.argsort(col)
        col_s = col[order]
        w_s = w_norm[order]
        cdf_s = np.cumsum(w_s)
        cdf_s = cdf_s / cdf_s[-1]
        out[:, t_i] = np.interp(quantiles, cdf_s, col_s)
    return out


FOLLOWUP_N_BANDS = (1, 2, 8, 32)
LARGE_N_GRID = (64, 128, 256, 512, 1024)
LARGE_N_METHODS = ("EFP", "WGF", "2026-HMC-MEADS")
LARGE_N_SEEDS = (10, 11, 12)
EFP_ULA_FIXED_H = 2.0 ** (-7)  # 0.0078125
WGF_FIXED_H = 2.0 ** (-7)      # 0.0078125
REF_GRID_TAG = "GL_240x80x80_ka3"


# ---------------------------------------------------------------------------
# Step 0: Reference convergence study (GH40, GH80, GL grids)
# ---------------------------------------------------------------------------
def step0_reference_convergence() -> Dict[str, Any]:
    print("\n=== [Step 0] Computing Reference Convergence Study (GH40, GH80, GL grids) ===")
    conv_path = RESULTS_DIR / "theoph_reference_convergence.json"
    t0 = time.perf_counter()
    res = compute_theoph_reference_convergence()
    with open(conv_path, "w") as f:
        json.dump(res, f, indent=2)
    for tier, t_info in res.items():
        acc = t_info["acceptance_GL_240x80x80_vs_GL_320x96x96"]
        print(
            f"  {tier:7s} (GL_240x80x80 vs GL_320x96x96): max_abs_log_z={acc['max_abs_diff_log_z']:.2e}, "
            f"abs_kl={acc['abs_diff_KL']:.2e}, abs_wA={acc['abs_diff_w_A']:.2e} (all_passed={acc['all_passed']}), "
            f"D_L(GH40, GL_prod)={t_info['D_L_GH40_to_GL_prod']:.3e}"
        )
    print(f"  -> Saved reference convergence study to {conv_path} ({time.perf_counter() - t0:.1f}s).")
    return res


# ---------------------------------------------------------------------------
# Step 1: Stage 0 Pre-Check with Two-Stage Gaussian & GL Reference
# ---------------------------------------------------------------------------
def step1_stage0() -> Dict[str, Any]:
    print("\n=== [Step 1] Running Stage 0 Pre-Check (GL Reference + Two-Stage Gaussian + theta_1 CDF) ===")
    t0 = time.perf_counter()
    stage0 = run_theoph_stage0_precheck()
    for k, v in stage0.items():
        print(
            f"  {k:18s}: w*(A)={v['w_star_A']:.4f}, w_TS(A)={v['w_ts_A']:.4f}, w_temp(A)={v['w_temp_A']:.4f} | "
            f"struct_peak_1_4h: Q*={v['struct_90_width_peak_1_4h_star']:.2f}, "
            f"TS={v['struct_90_width_peak_1_4h_ts']:.2f}, Temp={v['struct_90_width_peak_1_4h_temp']:.2f} mg/L | "
            f"cov90: Q*={v['cov_90_star']:.4f}, TS={v['cov_90_ts']:.4f}, Temp={v['cov_90_temp']:.4f}"
        )
    print(f"  -> Completed Stage 0 in {time.perf_counter() - t0:.1f}s.")
    return stage0


# ---------------------------------------------------------------------------
# Step 2: Add N=1 + Rerun EFP-ULA at h = 2^-7 + MEADS warmup timing
# ---------------------------------------------------------------------------
def measure_meads_warmup_timing(df_all: pd.DataFrame) -> Dict[str, Any]:
    """Measure MEADS warm-up time (first T=1000 steps with K_ens=max(N,128) chains)
    separately from the post-warmup 19,000-iteration wall clock.
    """
    out_path = RESULTS_DIR / "theoph_meads_timing.json"
    if out_path.exists():
        with open(out_path, "r") as f:
            return json.load(f)

    print("  Measuring MEADS 1,000-step warm-up time (K_ens=128) vs. post-warmup sampling time...")
    timing_res: Dict[str, Any] = {}
    for tier in ("bateman", "mm_ode"):
        model, _, _, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        tier_id = 0 if tier == "bateman" else 1
        tier_dict: Dict[str, Any] = {}

        for N in (2, 8, 32):
            cell_seed = 7000 + 1000 * tier_id + N
            th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(
                cell_seed, EVAL_SEEDS, N, model
            )

            # 1. EFP-MEADS warmup (T=1000)
            fn_efp_w = get_batched_recursion_runner_theoph(
                model, N, 1000, kernel_type="ghmc_meads_mix", gain_type="efp"
            )
            out_w = fn_efp_w(
                th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0),
                jnp.float64(0.2), jnp.float64(0.01), jnp.float64(0.1),
            )
            jax.block_until_ready(out_w["log_z_final"])
            t0 = time.perf_counter()
            out_w = fn_efp_w(
                th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0),
                jnp.float64(0.2), jnp.float64(0.01), jnp.float64(0.1),
            )
            jax.block_until_ready(out_w["log_z_final"])
            efp_meads_warm_s = (time.perf_counter() - t0) / float(len(EVAL_SEEDS))

            # 2. 2026-HMC-MEADS warmup (T=1000)
            fn_hmc_w = get_batched_mc2026_runner_theoph(model, N, 1000)
            out_hw = fn_hmc_w(th_b, kl_b)
            jax.block_until_ready(out_hw["theta_final"])
            t0 = time.perf_counter()
            out_hw = fn_hmc_w(th_b, kl_b)
            jax.block_until_ready(out_hw["theta_final"])
            hmc_meads_warm_s = (time.perf_counter() - t0) / float(len(EVAL_SEEDS))

            sub_20k = df_all[
                (df_all["tier"] == tier)
                & (df_all["mode"] == "pointwise")
                & (df_all["variant"] == "main")
                & (df_all["N"] == N)
                & (df_all["checkpoint"] == 20000)
            ]
            efp_total_s = float(sub_20k[sub_20k["method"] == "EFP-MEADS"]["wall_clock_s"].mean())
            hmc_total_s = float(sub_20k[sub_20k["method"] == "2026-HMC-MEADS"]["wall_clock_s"].mean())
            efp_ghmc_s = float(sub_20k[sub_20k["method"] == "EFP"]["wall_clock_s"].mean())

            tier_dict[f"N{N}"] = {
                "N": N,
                "EFP_MEADS_warmup_1000_s": float(efp_meads_warm_s),
                "EFP_MEADS_total_20000_s": float(efp_total_s),
                "EFP_MEADS_post_warmup_19000_s": float(max(efp_total_s - efp_meads_warm_s, 0.0)),
                "HMC_MEADS_warmup_1000_s": float(hmc_meads_warm_s),
                "HMC_MEADS_total_20000_s": float(hmc_total_s),
                "HMC_MEADS_post_warmup_19000_s": float(max(hmc_total_s - hmc_meads_warm_s, 0.0)),
                "EFP_GHMC_total_20000_s": float(efp_ghmc_s),
            }
            print(
                f"    {tier:7s} N={N:2d}: EFP-MEADS warm={efp_meads_warm_s:.3f}s / total={efp_total_s:.3f}s | "
                f"2026-HMC-MEADS warm={hmc_meads_warm_s:.3f}s / total={hmc_total_s:.3f}s"
            )
        timing_res[tier] = tier_dict

    with open(out_path, "w") as f:
        json.dump(timing_res, f, indent=2)
    return timing_res


def _cell_has_complete_snapshots(
    tier: str, mode: str, method: str, variant: str, N: int
) -> bool:
    for ckpt in DEFAULT_CHECKPOINTS:
        snap_p = SNAPSHOTS_DIR / f"theoph_{tier}_{mode}_{method}_{variant}_N{N}_t{ckpt}.npz"
        if not snap_p.exists():
            return False
        with np.load(snap_p) as zf:
            seeds = [int(s) for s in zf["run_seeds"]]
            if seeds != list(EVAL_SEEDS):
                return False
            if ckpt == 20000 and method in ("WGF", "2026-HMC-MEADS") and "tail_1000xN" not in zf:
                return False
    return True


def _reevaluate_cell_from_snapshots(
    cell_rows: List[Dict[str, Any]],
    tier: str,
    mode: str,
    method: str,
    variant: str,
    N: int,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
    model: Any,
) -> List[Dict[str, Any]]:
    """Re-evaluate all checkpoints of a stored 10-seed cell against the GL reference."""
    is_dual = method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA")
    thresh_A = math.log(3.0)
    by_ckpt_seed = {(int(r["checkpoint"]), int(r["seed"])): dict(r) for r in cell_rows}
    updated_rows: List[Dict[str, Any]] = []

    if is_dual:
        # Batch all valid tilts across all checkpoints into a single GPU pass over the GL slabs
        t0_eval = time.perf_counter()
        all_lz_valid: List[np.ndarray] = []
        valid_meta: List[Tuple[int, int, float]] = []
        snap_cache: Dict[int, List[int]] = {}
        for ckpt in DEFAULT_CHECKPOINTS:
            snap_p = SNAPSHOTS_DIR / f"theoph_{tier}_{mode}_{method}_{variant}_N{N}_t{ckpt}.npz"
            with np.load(snap_p) as zf:
                seeds = [int(s) for s in zf["run_seeds"]]
                log_z_ckpt = np.asarray(zf["log_z"], dtype=np.float64)
                th_bank = np.asarray(zf["theta_bank"], dtype=np.float64)
            snap_cache[ckpt] = seeds
            for s_i, r_seed in enumerate(seeds):
                if not bool(by_ckpt_seed[(ckpt, r_seed)]["failed"]):
                    all_lz_valid.append(log_z_ckpt[s_i])
                    valid_meta.append((ckpt, r_seed, float(np.mean(th_bank[s_i, :, 0] > thresh_A))))

        if all_lz_valid:
            lz_batch = np.stack(all_lz_valid, axis=0)
            metrics_list = theoph_evaluate_tilt_metrics_batched(lz_batch, ref, pre)
        else:
            metrics_list = []
        wall_eval_per = (time.perf_counter() - t0_eval) / max(len(metrics_list), 1)
        m_iter = iter(zip(valid_meta, metrics_list))
        m_map: Dict[Tuple[int, int], Dict[str, float]] = {}
        for (ckpt, r_seed, b_frac), m_dict in m_iter:
            m_dict["bank_frac_A"] = b_frac
            m_map[(ckpt, r_seed)] = m_dict

        for ckpt in DEFAULT_CHECKPOINTS:
            for r_seed in snap_cache[ckpt]:
                row = by_ckpt_seed[(ckpt, r_seed)]
                if not bool(row["failed"]):
                    row.update(m_map[(ckpt, r_seed)])
                row["wall_s_eval"] = wall_eval_per
                try:
                    t_dict = json.loads(row["tunables"])
                except Exception:
                    t_dict = {}
                t_dict["ref_grid"] = REF_GRID_TAG
                row["tunables"] = json.dumps(t_dict)
                updated_rows.append(row)
        return updated_rows

    for ckpt in DEFAULT_CHECKPOINTS:
        snap_p = SNAPSHOTS_DIR / f"theoph_{tier}_{mode}_{method}_{variant}_N{N}_t{ckpt}.npz"
        with np.load(snap_p) as zf:
            seeds = [int(s) for s in zf["run_seeds"]]
            log_z_ckpt = np.asarray(zf["log_z"], dtype=np.float64)
            cloud_thin = np.asarray(zf["cloud_thinned"], dtype=np.float64)

        valid_indices = [
            s_i for s_i, r_seed in enumerate(seeds)
            if not bool(by_ckpt_seed[(ckpt, r_seed)]["failed"])
        ]
        t0_eval = time.perf_counter()
        if valid_indices:
            valid_metrics = theoph_evaluate_cloud_metrics_batched(
                cloud_thin[valid_indices],
                log_z_ckpt[valid_indices],
                ref,
                pre,
                model,
            )
        else:
            valid_metrics = []
        wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_metrics), 1)
        v_iter = iter(valid_metrics)

        for s_i, r_seed in enumerate(seeds):
            row = by_ckpt_seed[(ckpt, r_seed)]
            if not bool(row["failed"]):
                m = next(v_iter)
                row.update(m)
            row["wall_s_eval"] = wall_eval_per
            try:
                t_dict = json.loads(row["tunables"])
            except Exception:
                t_dict = {}
            t_dict["ref_grid"] = REF_GRID_TAG
            row["tunables"] = json.dumps(t_dict)
            updated_rows.append(row)

    return updated_rows


def step2_n1_and_efp_ula(stage0: Dict[str, Any]) -> pd.DataFrame:
    print("\n=== [Step 2] WGF at h=2^-7, Re-evaluating all stored snapshots on GL reference & Unified W1 ===")
    h_tuning_path = RESULTS_DIR / "exp_theoph_tuning_h.json"
    if h_tuning_path.exists():
        with open(h_tuning_path, "r") as f:
            h_tuning = json.load(f)
    else:
        h_tuning = {}

    csv_path = RESULTS_DIR / "exp_theoph_results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame()

    # 1. Relabel old WGF variant="main" rows (and snapshots) to variant="tuned_V"
    if not df.empty:
        is_wgf_main = (df["method"] == "WGF") & (df["variant"] == "main")
        if is_wgf_main.any():
            n_wgf_rel = int(is_wgf_main.sum())
            print(f"  Relabeling {n_wgf_rel} previous WGF rows (V-tuned h) from variant='main' to variant='tuned_V'...")
            df.loc[is_wgf_main, "variant"] = "tuned_V"
            df.to_csv(csv_path, index=False)

    for tier in ("bateman", "mm_ode"):
        for N in THEOPH_N_GRID:
            for ckpt in DEFAULT_CHECKPOINTS:
                old_snap = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_WGF_main_N{N}_t{ckpt}.npz"
                new_snap = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_WGF_tuned_V_N{N}_t{ckpt}.npz"
                if old_snap.exists() and not new_snap.exists():
                    old_snap.rename(new_snap)

    # 2. Build list of all target (tier, mode, method, variant, N, ula_h) cells to maintain in CSV
    for tier in ("bateman", "mm_ode"):
        model, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise")

        cells_to_process: List[Tuple[str, str, int, float]] = []
        for N in THEOPH_N_GRID:
            wgf_tuned_h = float(h_tuning[f"{tier}_pointwise_N{N}"]["selected_h"])
            for method in THEOPH_METHODS:
                if method == "WGF":
                    cells_to_process.append(("WGF", "h_2m7", int(N), WGF_FIXED_H))
                    cells_to_process.append(("WGF", "tuned_V", int(N), wgf_tuned_h))
                elif method == "EFP-ULA":
                    cells_to_process.append(("EFP-ULA", "main", int(N), EFP_ULA_FIXED_H))
                    if int(N) in (2, 4, 8, 16):
                        cells_to_process.append(("EFP-ULA", "wgf_h", int(N), wgf_tuned_h))
                else:
                    cells_to_process.append((method, "main", int(N), wgf_tuned_h))

        for method, variant, N, h_use in cells_to_process:
            mask_cell = (
                (df["tier"] == tier)
                & (df["mode"] == "pointwise")
                & (df["method"] == method)
                & (df["variant"] == variant)
                & (df["N"] == N)
            ) if not df.empty else pd.Series([], dtype=bool)
            cell_df = df[mask_cell] if not df.empty else pd.DataFrame()

            # Check if already evaluated on GL_240x80x80_ka3
            already_gl = False
            if len(cell_df) == len(EVAL_SEEDS) * len(DEFAULT_CHECKPOINTS):
                try:
                    t0_dict = json.loads(str(cell_df.iloc[0]["tunables"]))
                    already_gl = (t0_dict.get("ref_grid") == REF_GRID_TAG)
                except Exception:
                    already_gl = False

            has_snaps = _cell_has_complete_snapshots(tier, "pointwise", method, variant, N)
            if already_gl and has_snaps:
                continue

            t_c = time.perf_counter()
            if has_snaps and len(cell_df) == len(EVAL_SEEDS) * len(DEFAULT_CHECKPOINTS):
                updated_rows = _reevaluate_cell_from_snapshots(
                    cell_df.to_dict("records"), tier, "pointwise", method, variant, N, ref, pre, model
                )
                df = pd.concat([df[~mask_cell], pd.DataFrame(updated_rows)], ignore_index=True)
                df.to_csv(csv_path, index=False)
                f_rows = [r for r in updated_rows if r["checkpoint"] == 20000 and not r["failed"]]
                mean_V = float(np.mean([r["V"] for r in f_rows])) if f_rows else float("nan")
                mean_G = float(np.mean([r["G_bar"] for r in f_rows])) if f_rows else float("nan")
                mean_W1 = float(np.mean([r["W1_ka"] for r in f_rows])) if f_rows else float("nan")
                print(
                    f"  [re-eval GL] {tier:7s} N={N:2d} {method:15s} ({variant:7s}, h={h_use:.5g}): "
                    f"V={mean_V:.3e}, G_bar={mean_G:.3e}, W1_ka={mean_W1:.4f} ({time.perf_counter() - t_c:.2f}s)"
                )
            else:
                rows = run_theoph_cell(
                    tier=tier,
                    method=method,
                    N=N,
                    mode="pointwise",
                    variant=variant,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_a=2.0,
                    gain_b=20.0,
                    ula_h=h_use,
                    p_J=0.2,
                    save_snapshots=True,
                )
                for r in rows:
                    t_dict = json.loads(r["tunables"])
                    t_dict["ref_grid"] = REF_GRID_TAG
                    r["tunables"] = json.dumps(t_dict)
                if not df.empty:
                    df = pd.concat([df[~mask_cell], pd.DataFrame(rows)], ignore_index=True)
                else:
                    df = pd.DataFrame(rows)
                df.to_csv(csv_path, index=False)

                f_rows = [r for r in rows if r["checkpoint"] == 20000]
                ok_rows = [r for r in f_rows if not r["failed"]]
                n_fail = sum(1 for r in f_rows if r["failed"])
                mean_V = float(np.mean([r["V"] for r in ok_rows])) if ok_rows else float("nan")
                mean_G = float(np.mean([r["G_bar"] for r in ok_rows])) if ok_rows else float("nan")
                mean_W1 = float(np.mean([r["W1_ka"] for r in ok_rows])) if ok_rows else float("nan")
                mean_wall = float(np.mean([r["wall_clock_s"] for r in f_rows]))
                print(
                    f"  [run+GL]     {tier:7s} N={N:2d} {method:15s} ({variant:7s}, h={h_use:.5g}): "
                    f"V={mean_V:.3e}, G_bar={mean_G:.3e}, W1_ka={mean_W1:.4f}, "
                    f"fails={n_fail}/10, wall={mean_wall:.2f}s/seed (total {time.perf_counter() - t_c:.1f}s)"
                )

    df.to_csv(csv_path, index=False)
    measure_meads_warmup_timing(df)
    stage0 = step1_stage0()
    generate_theoph_figures(df, stage0)
    write_theoph_summary(df, stage0, h_tuning)
    return df


# ---------------------------------------------------------------------------
# Step 3: §1 Fitted distributions from runs (seed=10, N in {1, 2, 8, 32})
# ---------------------------------------------------------------------------
@jax.jit
def _gpu_predictive_quantiles(
    c_curves_j: jnp.ndarray,
    weights_j: jnp.ndarray,
    sigma_obs: float,
    q_levels: jnp.ndarray,
) -> jnp.ndarray:
    """Vectorized 45-step GPU bisection for Gaussian-mixture predictive quantiles."""
    G = c_curves_j.shape[1]

    def bisect_for_q(q_target):
        lo = jnp.full((G,), -5.0, dtype=jnp.float64)
        hi = jnp.full((G,), 35.0, dtype=jnp.float64)

        def body(lh, _):
            l_c, h_c = lh
            mid = 0.5 * (l_c + h_c)
            cdf_mid = jnp.sum(
                weights_j[:, None] * jax.scipy.special.ndtr((mid[None, :] - c_curves_j) / sigma_obs),
                axis=0,
            )
            go_right = cdf_mid < q_target
            return (jnp.where(go_right, mid, l_c), jnp.where(go_right, h_c, mid)), None

        (lo_f, hi_f), _ = jax.lax.scan(body, (lo, hi), None, length=45)
        return 0.5 * (lo_f + hi_f)

    return jax.vmap(bisect_for_q)(q_levels)


def _compute_predictive_quantiles_from_particles(
    c_curves: np.ndarray,
    weights: np.ndarray,
    sigma_obs: float,
    quantiles: Tuple[float, ...] = (0.05, 0.50, 0.95),
) -> np.ndarray:
    """Compute exact Gaussian-mixture predictive quantiles on GPU."""
    c_j = jnp.asarray(c_curves, dtype=jnp.float64)
    w_j = jnp.asarray(weights / np.sum(weights), dtype=jnp.float64)
    q_j = jnp.asarray(quantiles, dtype=jnp.float64)
    return np.asarray(_gpu_predictive_quantiles(c_j, w_j, float(sigma_obs), q_j), dtype=np.float64)


def _make_mm_ode_grid_curve_fn(t_grid: np.ndarray, ref_dose: float, gamma_mm: float):
    """Build a JIT-compiled function mapping a batch of theta (B, 3) -> C(t_grid; theta, ref_dose) (B, G)."""
    k_rk4 = 50
    dt = 25.0 / float(k_rk4)
    scaled_t = t_grid / dt
    idx_np = np.clip(np.floor(scaled_t).astype(np.int64), 0, k_rk4 - 1)
    u_np = scaled_t - idx_np.astype(np.float64)
    u2_np = u_np * u_np
    u3_np = u2_np * u_np
    idx_j = jnp.asarray(idx_np, dtype=jnp.int64)
    h00_j = jnp.asarray(2.0 * u3_np - 3.0 * u2_np + 1.0, dtype=jnp.float64)
    h10_j = jnp.asarray((u3_np - 2.0 * u2_np + u_np) * dt, dtype=jnp.float64)
    h01_j = jnp.asarray(-2.0 * u3_np + 3.0 * u2_np, dtype=jnp.float64)
    h11_j = jnp.asarray((u3_np - u2_np) * dt, dtype=jnp.float64)
    t_stages = jnp.stack(
        [
            jnp.arange(k_rk4, dtype=jnp.float64) * dt,
            (jnp.arange(k_rk4, dtype=jnp.float64) + 0.5) * dt,
            (jnp.arange(k_rk4, dtype=jnp.float64) + 1.0) * dt,
        ],
        axis=-1,
    )

    @jax.jit
    def eval_batch(th_batch: jnp.ndarray) -> jnp.ndarray:
        def eval_one(th):
            ka = jnp.exp(th[0])
            ke = jnp.exp(th[1])
            V = jnp.exp(th[2])
            inflow = (ref_dose * ka) / V
            exp_s = jnp.exp(-ka * t_stages)

            def rhs_e(exp_val, c_val):
                c_pos = jnp.maximum(c_val, 0.0)
                return inflow * exp_val - (ke * c_pos) / (1.0 + gamma_mm * c_pos)

            def step(c_curr, exp_row):
                e0, eh, e1 = exp_row[0], exp_row[1], exp_row[2]
                k1 = rhs_e(e0, c_curr)
                k2 = rhs_e(eh, c_curr + 0.5 * dt * k1)
                k3 = rhs_e(eh, c_curr + 0.5 * dt * k2)
                k4 = rhs_e(e1, c_curr + dt * k3)
                c_next = c_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return c_next, (c_curr, k1)

            c_fin, (c_h, d_h) = jax.lax.scan(step, jnp.float64(0.0), exp_s)
            d_fin = rhs_e(exp_s[-1, 2], c_fin)
            c_g = jnp.concatenate([c_h, c_fin[None]], axis=0)
            d_g = jnp.concatenate([d_h, d_fin[None]], axis=0)
            return (
                h00_j * c_g[idx_j]
                + h10_j * d_g[idx_j]
                + h01_j * c_g[idx_j + 1]
                + h11_j * d_g[idx_j + 1]
            )

        return jax.vmap(eval_one)(th_batch)

    return eval_batch


def _weighted_kde_1d(x_grid: np.ndarray, samples: np.ndarray, weights: np.ndarray, bw: float) -> np.ndarray:
    """Evaluate a 1D weighted Gaussian KDE with bandwidth `bw` on `x_grid`."""
    diff = (x_grid[:, None] - samples[None, :]) / bw
    kern = np.exp(-0.5 * diff * diff) / (math.sqrt(2.0 * math.pi) * bw)
    return kern @ weights


def step3_fitted_runs_bands_and_marginals() -> pd.DataFrame:
    print("\n=== [Step 3] Exporting fitted run distributions (seed=10) & generating bands/marginals figures ===")
    export_npz_path = RESULTS_DIR / "theoph_fitted_runs_seed10.npz"
    summary_csv_path = RESULTS_DIR / "theoph_runs_bands_summary.csv"

    ref_dose = 4.58
    t_grid = np.linspace(0.05, 25.0, 200)
    win_1_4 = (t_grid >= 1.0) & (t_grid <= 4.0)
    thresh_A = math.log(3.0)

    export_dict: Dict[str, np.ndarray] = {"t_grid": t_grid, "ref_dose": np.array(ref_dose)}
    summary_rows: List[Dict[str, Any]] = []
    bands_cache: Dict[Tuple[str, str, int], Dict[str, np.ndarray]] = {}
    marginals_cache: Dict[Tuple[str, str, int], Dict[str, np.ndarray]] = {}
    tier_refs: Dict[str, Dict[str, Any]] = {}

    # Evaluation grids for the 3 marginals: theta_1 (log ka), theta_2 (log ke), theta_3 (log V)
    th_grids = [
        np.linspace(-1.0, 2.2, 300),   # theta_1 = log k_a
        np.linspace(-3.6, -1.5, 300),  # theta_2 = log k_e
        np.linspace(-1.4, 0.1, 300),   # theta_3 = log V
    ]
    bws = [0.12, 0.08, 0.05]

    for tier in ("bateman", "mm_ode"):
        model, ds, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        sigma_obs = float(ds["sigma_obs"])
        theta_grid = pre["theta_grid"]      # (M_gl, 3)
        log_w_grid = pre["log_w"]           # (M_gl,)
        phi_grid = pre["Phi"]               # (M_gl, 120)
        lam_val = float(pre["lam"])
        d_feat = int(phi_grid.shape[1])
        q_star = ref["wq_star"]             # (M_gl,)
        grid_shape = tuple(int(x) for x in pre.get("grid_shape", np.array([240, 80, 80])))

        def _gl_exact_marginals_1d(q_flat: np.ndarray) -> List[np.ndarray]:
            q_3d = q_flat.reshape(grid_shape)
            p_1d = [
                np.sum(q_3d, axis=(1, 2)),
                np.sum(q_3d, axis=(0, 2)),
                np.sum(q_3d, axis=(0, 1)),
            ]
            return [
                np.interp(
                    th_grids[j],
                    pre["nodes_1d"][j],
                    p_1d[j] / pre["gl_dx_1d"][j],
                    left=0.0,
                    right=0.0,
                )
                for j in range(3)
            ]

        # Precompute q_z for all 8 dual runs first so we only evaluate c_quad on active nodes (q > 1e-10)
        dual_snaps: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
        active_mask = q_star > 1e-10
        for N in FOLLOWUP_N_BANDS:
            for method in ("EFP", "EFP-MEADS"):
                snap_p = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_{method}_main_N{N}_t20000.npz"
                with np.load(snap_p) as zf:
                    seeds = list(zf["run_seeds"])
                    s_idx = seeds.index(10)
                    log_z_T = np.asarray(zf["log_z"][s_idx], dtype=np.float64)
                    z_T = np.asarray(zf["z"][s_idx], dtype=np.float64)
                    theta_bank = np.asarray(zf["theta_bank"][s_idx], dtype=np.float64)
                eta_T = (lam_val / float(d_feat)) * np.exp(-log_z_T)
                log_q_unnorm = log_w_grid + (phi_grid @ eta_T)
                log_q_z = log_q_unnorm - float(logsumexp(log_q_unnorm))
                q_z = np.exp(log_q_z)
                active_mask = active_mask | (q_z > 1e-10)
                dual_snaps[(method, N)] = {
                    "log_z_T": log_z_T,
                    "z_T": z_T,
                    "theta_bank": theta_bank,
                    "q_z": q_z,
                }

        theta_active = theta_grid[active_mask]
        if tier == "bateman":
            ka = np.exp(theta_active[:, 0:1])
            ke = np.exp(theta_active[:, 1:2])
            V_vol = np.exp(theta_active[:, 2:3])
            t_row = t_grid[None, :]
            c_quad_active = (ref_dose * ka / (V_vol * (ka - ke))) * (np.exp(-ke * t_row) - np.exp(-ka * t_row))
            mm_curve_fn = None
        else:
            mm_curve_fn = _make_mm_ode_grid_curve_fn(t_grid, ref_dose, float(ds["gamma_mm"]))
            c_chunks = []
            for start in range(0, theta_active.shape[0], 16000):
                th_b = jnp.asarray(theta_active[start : start + 16000], dtype=jnp.float64)
                c_chunks.append(np.asarray(mm_curve_fn(th_b), dtype=np.float64))
            c_quad_active = np.concatenate(c_chunks, axis=0)

        q_star_active = q_star[active_mask]
        q_star_active = q_star_active / np.sum(q_star_active)
        struct_q_star = _weighted_quantiles_2d(c_quad_active, q_star_active, quantiles=(0.05, 0.50, 0.95))
        pred_q_star = _compute_predictive_quantiles_from_particles(c_quad_active, q_star_active, sigma_obs)
        w_star_A = float(np.sum(q_star[theta_grid[:, 0] > thresh_A]))
        width_star_mean = float(np.mean(struct_q_star[2, win_1_4] - struct_q_star[0, win_1_4]))
        width_star_peak = float(np.max(struct_q_star[2, win_1_4] - struct_q_star[0, win_1_4]))

        # Exact Q* marginals directly from the GL 1-D marginal density (smooth, zero KDE grid artifact)
        kde_star = _gl_exact_marginals_1d(q_star)

        # Rescaled subject curves
        subj_doses = np.asarray(ds["subject_dose"], dtype=np.float64)
        subj_times = np.asarray(ds["subject_time"], dtype=np.float64)
        subj_concs_rescaled = np.asarray(ds["subject_conc"], dtype=np.float64) * (
            ref_dose / subj_doses[:, None]
        )

        tier_refs[tier] = {
            "struct_q_star": struct_q_star,
            "pred_q_star": pred_q_star,
            "w_star_A": w_star_A,
            "width_star_mean": width_star_mean,
            "width_star_peak": width_star_peak,
            "kde_star": kde_star,
            "subj_times": subj_times,
            "subj_concs_rescaled": subj_concs_rescaled,
            "sigma_obs": sigma_obs,
        }

        summary_rows.append(
            {
                "tier": tier,
                "method": "Q* (exact)",
                "N": 0,
                "representation": "GL_240x80x80",
                "w_A": w_star_A,
                "w_A_err": 0.0,
                "struct_90_width_mean_1_4h": width_star_mean,
                "struct_90_width_peak_1_4h": width_star_peak,
            }
        )

        for N in FOLLOWUP_N_BANDS:
            # 1. Dual methods: EFP and EFP-MEADS
            for method in ("EFP", "EFP-MEADS"):
                d_snap = dual_snaps[(method, N)]
                log_z_T = d_snap["log_z_T"]
                z_T = d_snap["z_T"]
                theta_bank = d_snap["theta_bank"]
                q_z = d_snap["q_z"]

                prefix = f"{tier}_{method}_N{N}_seed10"
                export_dict[f"{prefix}_z_T"] = z_T
                export_dict[f"{prefix}_log_z_T"] = log_z_T
                export_dict[f"{prefix}_theta_bank"] = theta_bank

                q_z_active = q_z[active_mask]
                q_z_active = q_z_active / np.sum(q_z_active)
                struct_q = _weighted_quantiles_2d(c_quad_active, q_z_active, quantiles=(0.05, 0.50, 0.95))
                pred_q = _compute_predictive_quantiles_from_particles(c_quad_active, q_z_active, sigma_obs)
                w_A = float(np.sum(q_z[theta_grid[:, 0] > thresh_A]))
                w_mean = float(np.mean(struct_q[2, win_1_4] - struct_q[0, win_1_4]))
                w_peak = float(np.max(struct_q[2, win_1_4] - struct_q[0, win_1_4]))

                # Also compute the N-atom bank empirical structural quantiles to show why the bank is NOT the output
                if tier == "bateman":
                    ka_b = np.exp(theta_bank[:, 0:1])
                    ke_b = np.exp(theta_bank[:, 1:2])
                    V_b = np.exp(theta_bank[:, 2:3])
                    c_bank = (ref_dose * ka_b / (V_b * (ka_b - ke_b))) * (
                        np.exp(-ke_b * t_grid[None, :]) - np.exp(-ka_b * t_grid[None, :])
                    )
                else:
                    th_b_jnp = jnp.asarray(theta_bank, dtype=jnp.float64)
                    c_bank = np.asarray(mm_curve_fn(th_b_jnp), dtype=np.float64)
                w_bank = np.full(N, 1.0 / float(N), dtype=np.float64)
                struct_bank = _weighted_quantiles_2d(c_bank, w_bank, quantiles=(0.05, 0.50, 0.95))
                w_A_bank = float(np.mean(theta_bank[:, 0] > thresh_A))
                w_mean_bank = float(np.mean(struct_bank[2, win_1_4] - struct_bank[0, win_1_4]))
                w_peak_bank = float(np.max(struct_bank[2, win_1_4] - struct_bank[0, win_1_4]))

                bands_cache[(tier, method, N)] = {
                    "struct_q": struct_q,
                    "pred_q": pred_q,
                    "struct_bank": struct_bank,
                    "w_A": w_A,
                    "w_mean": w_mean,
                    "w_peak": w_peak,
                }
                marginals_cache[(tier, method, N)] = {
                    "kde": _gl_exact_marginals_1d(q_z)
                }
                summary_rows.append(
                    {
                        "tier": tier,
                        "method": method,
                        "N": N,
                        "representation": "tilt Q_{z_T}",
                        "w_A": w_A,
                        "w_A_err": abs(w_A - w_star_A),
                        "struct_90_width_mean_1_4h": w_mean,
                        "struct_90_width_peak_1_4h": w_peak,
                    }
                )
                if method == "EFP":
                    summary_rows.append(
                        {
                            "tier": tier,
                            "method": "EFP (N-atom bank only)",
                            "N": N,
                            "representation": "N-atom bank",
                            "w_A": w_A_bank,
                            "w_A_err": abs(w_A_bank - w_star_A),
                            "struct_90_width_mean_1_4h": w_mean_bank,
                            "struct_90_width_peak_1_4h": w_peak_bank,
                        }
                    )

            # 2. Cloud methods: WGF (h_2m7) and 2026-HMC-MEADS (main)
            for method in ("WGF", "2026-HMC-MEADS"):
                var_cloud = "h_2m7" if method == "WGF" else "main"
                snap_p = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_{method}_{var_cloud}_N{N}_t20000.npz"
                with np.load(snap_p) as zf:
                    seeds = list(zf["run_seeds"])
                    s_idx = seeds.index(10)
                    if "tail_1000xN" in zf:
                        tail_pts = np.asarray(zf["tail_1000xN"][s_idx], dtype=np.float64).reshape(-1, 3)
                    else:
                        tail_pts = np.asarray(zf["cloud_thinned"][s_idx], dtype=np.float64).reshape(-1, 3)

                prefix = f"{tier}_{method}_N{N}_seed10"
                export_dict[f"{prefix}_tail_1000xN"] = tail_pts

                M_pts = tail_pts.shape[0]
                w_unif = np.full(M_pts, 1.0 / float(M_pts), dtype=np.float64)

                if tier == "bateman":
                    ka_p = np.exp(tail_pts[:, 0:1])
                    ke_p = np.exp(tail_pts[:, 1:2])
                    V_p = np.exp(tail_pts[:, 2:3])
                    c_pts = (ref_dose * ka_p / (V_p * (ka_p - ke_p))) * (
                        np.exp(-ke_p * t_grid[None, :]) - np.exp(-ka_p * t_grid[None, :])
                    )
                else:
                    c_chunks = []
                    for start in range(0, M_pts, 8000):
                        th_b = jnp.asarray(tail_pts[start : start + 8000], dtype=jnp.float64)
                        c_chunks.append(np.asarray(mm_curve_fn(th_b), dtype=np.float64))
                    c_pts = np.concatenate(c_chunks, axis=0)

                struct_q = _weighted_quantiles_2d(c_pts, w_unif, quantiles=(0.05, 0.50, 0.95))
                pred_q = _compute_predictive_quantiles_from_particles(c_pts, w_unif, sigma_obs)
                w_A = float(np.mean(tail_pts[:, 0] > thresh_A))
                w_mean = float(np.mean(struct_q[2, win_1_4] - struct_q[0, win_1_4]))
                w_peak = float(np.max(struct_q[2, win_1_4] - struct_q[0, win_1_4]))

                bands_cache[(tier, method, N)] = {
                    "struct_q": struct_q,
                    "pred_q": pred_q,
                    "w_A": w_A,
                    "w_mean": w_mean,
                    "w_peak": w_peak,
                }
                marginals_cache[(tier, method, N)] = {
                    "kde": [
                        _weighted_kde_1d(th_grids[j], tail_pts[:, j], w_unif, bws[j]) for j in range(3)
                    ]
                }
                summary_rows.append(
                    {
                        "tier": tier,
                        "method": method,
                        "N": N,
                        "representation": f"pooled tail ({M_pts} pts)",
                        "w_A": w_A,
                        "w_A_err": abs(w_A - w_star_A),
                        "struct_90_width_mean_1_4h": w_mean,
                        "struct_90_width_peak_1_4h": w_peak,
                    }
                )

    np.savez_compressed(export_npz_path, **export_dict)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(summary_csv_path, index=False)
    print(f"  -> Saved exported run distributions to {export_npz_path} and summary to {summary_csv_path}")

    # -----------------------------------------------------------------------
    # Plot `figures/theoph/fig_theoph_bands_runs.{pdf,png}`
    # 4 rows (Row 0: EFP tilt + dashed N-atom bank, Row 1: EFP-MEADS tilt,
    #         Row 2: 2026-HMC-MEADS pooled tail, Row 3: WGF pooled tail)
    # x 8 columns (Cols 0..3: Bateman N in {1,2,8,32}; Cols 4..7: MM-ODE N in {1,2,8,32})
    # Exact Q* 5-95% structural band edges overlaid as black dotted reference on every panel.
    # -----------------------------------------------------------------------
    fig_b = plt.figure(figsize=(23.0, 12.2))
    gs_b = fig_b.add_gridspec(4, 8, hspace=0.42, wspace=0.22)

    row_specs = [
        ("EFP", "EFP Tilt $Q_{z_T}$", "#1f77b4"),
        ("EFP-MEADS", "EFP-MEADS Tilt $Q_{z_T}$", "#8c564b"),
        ("2026-HMC-MEADS", "2026-HMC-MEADS Tail", "#d62728"),
        ("WGF", "WGF Tail ($h=2^{-7}$)", "#ff7f0e"),
    ]

    for t_idx, (tier, tier_label) in enumerate([("bateman", "Bateman"), ("mm_ode", "MM-ODE")]):
        tref = tier_refs[tier]
        subj_t = tref["subj_times"]
        subj_c = tref["subj_concs_rescaled"]

        for n_idx, N in enumerate(FOLLOWUP_N_BANDS):
            col = t_idx * 4 + n_idx
            for r_i, (m_key, m_label, color) in enumerate(row_specs):
                ax = fig_b.add_subplot(gs_b[r_i, col])
                for s in range(subj_t.shape[0]):
                    ax.plot(
                        subj_t[s],
                        subj_c[s],
                        color="0.60",
                        lw=0.75,
                        alpha=0.50,
                        marker="o",
                        ms=1.8,
                        label="12 subjects (rescaled)" if s == 0 else None,
                    )

                bc = bands_cache[(tier, m_key, N)]
                sq = bc["struct_q"]
                pq = bc["pred_q"]
                w_A = bc["w_A"]
                w_m90 = bc["w_mean"]
                struct_bank = bc.get("struct_bank", None)

                ax.fill_between(
                    t_grid,
                    pq[0],
                    pq[2],
                    color=color,
                    alpha=0.16,
                    label="5–95% predictive",
                )
                ax.fill_between(
                    t_grid,
                    sq[0],
                    sq[2],
                    color=color,
                    alpha=0.38,
                    label="5–95% structural",
                )
                ax.plot(t_grid, sq[1], color=color, lw=1.9, label="Median $C(t; \\theta, \\bar{D})$")

                # Overlay exact Q* 5-95% structural band edges as thin black dotted reference
                ax.plot(t_grid, tref["struct_q_star"][0], color="k", ls=":", lw=0.95, alpha=0.75)
                ax.plot(
                    t_grid,
                    tref["struct_q_star"][2],
                    color="k",
                    ls=":",
                    lw=0.95,
                    alpha=0.75,
                    label="Exact $Q^*$ 5–95% struct.",
                )

                # On the EFP row, also draw the N-atom bank 5-95% structural quantiles as thin dashed lines
                if m_key == "EFP" and struct_bank is not None:
                    ax.plot(
                        t_grid,
                        struct_bank[0],
                        color="#08306b",
                        ls="--",
                        lw=1.1,
                        alpha=0.85,
                    )
                    ax.plot(
                        t_grid,
                        struct_bank[2],
                        color="#08306b",
                        ls="--",
                        lw=1.1,
                        alpha=0.85,
                        label="$N$-atom bank 5–95%",
                    )

                ax.set_xlim(0.0, 25.0)
                ax.set_ylim(-0.5, 13.5)
                ax.set_title(
                    f"{tier_label} $N={N}$: {m_key}\n$w(A)={w_A:.3f}$, mean [1,4]h w90={w_m90:.2f}",
                    fontsize=8.2,
                )
                if r_i == 3:
                    ax.set_xlabel("Time $t$ (hours)", fontsize=8.5)
                if col == 0:
                    ax.set_ylabel(f"{m_label}\nConc. (mg/L)", fontsize=8.5)
                ax.grid(True, ls=":", alpha=0.4)
                if col == 0 and r_i in (0, 2):
                    ax.legend(loc="upper right", fontsize=6.2, framealpha=0.9)

    b_ref = tier_refs["bateman"]
    m_ref = tier_refs["mm_ode"]
    fig_b.suptitle(
        "Fitted Predictive & Structural Bands From Run Outputs at $T=20,000$ (`seed = 10`, $N \\in \\{1, 2, 8, 32\\}$) vs. Exact $Q^*$ "
        f"(Bateman $Q^*$: $w^*(A)={b_ref['w_star_A']:.3f}$, w90={b_ref['width_star_mean']:.2f}; "
        f"MM-ODE $Q^*$: $w^*(A)={m_ref['w_star_A']:.3f}$, w90={m_ref['width_star_mean']:.2f})",
        fontsize=11.5,
        y=0.94,
    )
    fig_b.savefig(FIGURES_DIR / "fig_theoph_bands_runs.pdf", bbox_inches="tight")
    fig_b.savefig(FIGURES_DIR / "fig_theoph_bands_runs.png", bbox_inches="tight")
    plt.close(fig_b)

    # -----------------------------------------------------------------------
    # Plot `figures/theoph/fig_theoph_marginals_runs.{pdf,png}`
    # 6 rows (Rows 0..2: Bateman theta_1, theta_2, theta_3; Rows 3..5: MM-ODE theta_1, theta_2, theta_3)
    # x 4 columns (N in {1, 2, 8, 32})
    # -----------------------------------------------------------------------
    fig_m = plt.figure(figsize=(18.5, 15.5))
    gs_m = fig_m.add_gridspec(6, 4, hspace=0.42, wspace=0.24)
    param_labels = [
        "$\\theta_1 = \\log k_a$ (hr$^{-1}$)",
        "$\\theta_2 = \\log k_e$ or $\\log V_{\\max}$",
        "$\\theta_3 = \\log V$ (L/kg)",
    ]
    m_styles = [
        ("EFP", "#1f77b4", "-", 1.9, "EFP ($Q_{z_T}$)"),
        ("EFP-MEADS", "#8c564b", "--", 1.7, "EFP-MEADS ($Q_{z_T}$)"),
        ("2026-HMC-MEADS", "#d62728", "-.", 1.7, "2026-HMC-MEADS (tail)"),
        ("WGF", "#ff7f0e", ":", 1.8, "WGF (tail, $h=2^{-7}$)"),
    ]

    for t_idx, (tier, tier_label) in enumerate([("bateman", "Bateman"), ("mm_ode", "MM-ODE")]):
        tref = tier_refs[tier]
        for p_idx in range(3):
            row = t_idx * 3 + p_idx
            xg = th_grids[p_idx]
            kde_ref = tref["kde_star"][p_idx]
            for c_i, N in enumerate(FOLLOWUP_N_BANDS):
                ax = fig_m.add_subplot(gs_m[row, c_i])
                ax.fill_between(xg, 0.0, kde_ref, color="0.75", alpha=0.45, label="Exact $Q^*$ (GL)")
                ax.plot(xg, kde_ref, color="k", lw=1.4, ls="-")
                for m_key, col_c, ls_c, lw_c, lbl in m_styles:
                    kde_m = marginals_cache[(tier, m_key, N)]["kde"][p_idx]
                    ax.plot(xg, kde_m, color=col_c, ls=ls_c, lw=lw_c, label=lbl)
                if p_idx == 0:
                    ax.axvline(thresh_A, color="0.35", ls=":", lw=1.0, label="$k_a = 3.0$ split")
                ax.set_title(f"{tier_label} ($N={N}$): {param_labels[p_idx]}", fontsize=9.0)
                if row in (2, 5):
                    ax.set_xlabel(param_labels[p_idx], fontsize=8.5)
                if c_i == 0:
                    ax.set_ylabel("Marginal density", fontsize=8.5)
                ax.grid(True, ls=":", alpha=0.4)
                if row == 0 and c_i == 0:
                    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.9)

    fig_m.suptitle(
        "Marginal Parameter Densities of Fitted Run Outputs at $T=20,000$ (`seed = 10`, $N \\in \\{1, 2, 8, 32\\}$) vs. Exact $Q^*$ (GL)",
        fontsize=12.2,
        y=0.935,
    )
    fig_m.savefig(FIGURES_DIR / "fig_theoph_marginals_runs.pdf", bbox_inches="tight")
    fig_m.savefig(FIGURES_DIR / "fig_theoph_marginals_runs.png", bbox_inches="tight")
    plt.close(fig_m)
    return df_sum


# ---------------------------------------------------------------------------
# Step 4: §4 Leave-One-Subject-Out (LOSO, Bateman 12 folds)
# ---------------------------------------------------------------------------
def step4_loso() -> pd.DataFrame:
    print("\n=== [Step 4] Running 12-Fold Leave-One-Subject-Out (LOSO) on Bateman (d=110, GL ref, WGF h=2^-7) ===")
    loso_csv = RESULTS_DIR / "theoph_loso_results.csv"
    loso_sum_path = RESULTS_DIR / "theoph_loso_summary.json"
    need_rerun = True
    if loso_csv.exists() and loso_sum_path.exists():
        try:
            with open(loso_sum_path, "r") as f:
                s_old = json.load(f)
            if isinstance(s_old, list) and len(s_old) > 0 and "diff_vs_Qstar_mean" in s_old[0]:
                df_loso = pd.read_csv(loso_csv)
                if len(df_loso) >= 336:
                    print(f"  Loaded existing GL-evaluated LOSO results ({len(df_loso)} rows) from {loso_csv}")
                    need_rerun = False
        except Exception:
            need_rerun = True

    if need_rerun:
        df_loso = run_loso_all_methods()

    summary_rows = summarize_loso(df_loso)
    with open(loso_sum_path, "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Plot `figures/theoph/fig_theoph_loso.{pdf,png}`:
    # 2 rows (Row 0: Held-out mean pointwise lppd ± 1 SE across 12 folds vs N;
    #         Row 1: Held-out 90% coverage cov_90 ± 1 SE across 12 folds vs N)
    # x 6 columns (1 column per method, with horizontal reference lines for Q*, Two-Stage Gaussian, and Tempered)
    df_sum = pd.DataFrame(summary_rows)
    quad_ref = {r["method"]: r for r in summary_rows if r["N"] == 0 or r["method"] == "Tempered (quad)"}

    fig_l = plt.figure(figsize=(19.5, 6.8))
    gs_l = fig_l.add_gridspec(2, 6, hspace=0.42, wspace=0.26)
    method_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-"},
        "EFP-MEADS": {"color": "#8c564b", "marker": "X", "ls": "-"},
        "EFP-local": {"color": "#9467bd", "marker": "v", "ls": "--"},
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-."},
        "2026-HMC-MEADS": {"color": "#d62728", "marker": "d", "ls": ":"},
    }

    for c_i, method in enumerate(THEOPH_METHODS):
        st = method_styles[method]
        sub_m = df_sum[df_sum["method"] == method].sort_values("N")
        ns = sub_m["N"].values

        # Row 0: lppd
        ax0 = fig_l.add_subplot(gs_l[0, c_i])
        ax0.plot(ns, sub_m["lppd_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label="Mean $\\pm 1$ SE")
        ax0.fill_between(
            ns,
            sub_m["lppd_mean"] - sub_m["lppd_se"],
            sub_m["lppd_mean"] + sub_m["lppd_se"],
            color=st["color"],
            alpha=0.22,
        )
        if "Q* (quad)" in quad_ref:
            ax0.axhline(quad_ref["Q* (quad)"]["lppd_mean"], color="k", ls="--", lw=1.1, label="Exact $Q^*_{-s}$")
        if "Two-Stage Gaussian" in quad_ref:
            ax0.axhline(quad_ref["Two-Stage Gaussian"]["lppd_mean"], color="#2ca02c", ls="-.", lw=1.1, label="Two-Stage Gauss.")
        if "Tempered (quad)" in quad_ref:
            ax0.axhline(quad_ref["Tempered (quad)"]["lppd_mean"], color="gray", ls=":", lw=1.1, label="$N=1$ Tempered")
        ax0.set_xscale("log", base=2)
        ax0.set_xticks([1, 2, 8, 32])
        ax0.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax0.set_ylim(-2.95, -1.60)
        ax0.set_title(f"LOSO `lppd`: {method}")
        ax0.set_xlabel("Particle bank size $N$")
        if c_i == 0:
            ax0.set_ylabel("Held-out `lppd`\n(mean $\\pm$ SE, 12 folds)")
        ax0.grid(True, which="both", ls=":", alpha=0.4)
        if c_i == 0:
            ax0.legend(loc="lower right", fontsize=6.4, framealpha=0.9)

        # Row 1: cov_90
        ax1 = fig_l.add_subplot(gs_l[1, c_i])
        ax1.plot(ns, sub_m["cov_90_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label="Mean $\\pm 1$ SE")
        ax1.fill_between(
            ns,
            np.clip(sub_m["cov_90_mean"] - sub_m["cov_90_se"], 0.0, 1.0),
            np.clip(sub_m["cov_90_mean"] + sub_m["cov_90_se"], 0.0, 1.0),
            color=st["color"],
            alpha=0.22,
        )
        if "Q* (quad)" in quad_ref:
            ax1.axhline(quad_ref["Q* (quad)"]["cov_90_mean"], color="k", ls="--", lw=1.1, label="Exact $Q^*_{-s}$")
        if "Two-Stage Gaussian" in quad_ref:
            ax1.axhline(quad_ref["Two-Stage Gaussian"]["cov_90_mean"], color="#2ca02c", ls="-.", lw=1.1, label="Two-Stage Gauss.")
        if "Tempered (quad)" in quad_ref:
            ax1.axhline(quad_ref["Tempered (quad)"]["cov_90_mean"], color="gray", ls=":", lw=1.1, label="$N=1$ Tempered")
        ax1.set_xscale("log", base=2)
        ax1.set_xticks([1, 2, 8, 32])
        ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax1.set_ylim(0.35, 1.02)
        ax1.set_title(f"LOSO `cov_90`: {method}")
        ax1.set_xlabel("Particle bank size $N$")
        if c_i == 0:
            ax1.set_ylabel("Held-out 90% Coverage\n(mean $\\pm$ SE, 12 folds)")
        ax1.grid(True, which="both", ls=":", alpha=0.4)

    fig_l.suptitle(
        "12-Fold Leave-One-Subject-Out (LOSO) Held-Out Predictive Performance on `theoph_bateman` ($d=110$, `seed = 10`)",
        fontsize=12.0,
        y=0.98,
    )
    fig_l.savefig(FIGURES_DIR / "fig_theoph_loso.pdf", bbox_inches="tight")
    fig_l.savefig(FIGURES_DIR / "fig_theoph_loso.png", bbox_inches="tight")
    plt.close(fig_l)
    return df_loso


# ---------------------------------------------------------------------------
# Step 5: §3 Large-N Sweep (N in {64, 128, 256, 512, 1024}, seeds 10..12)
# ---------------------------------------------------------------------------
def step5_large_N_sweep(df_main: pd.DataFrame) -> Dict[str, Any]:
    print("\n=== [Step 5] Running Large-N Sweep N in {64, 128, 256, 512, 1024} (seeds 10, 11, 12, GL ref) ===")
    large_csv = RESULTS_DIR / "theoph_large_N_results.csv"
    if large_csv.exists():
        df_large = pd.read_csv(large_csv)
    else:
        df_large = pd.DataFrame()

    # For WGF at N >= 64, use the N=32 tuned step size (2^-7 = 0.0078125 on both tiers)
    wgf_large_h = 2.0 ** (-7)

    for tier in ("bateman", "mm_ode"):
        model, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        for N in LARGE_N_GRID:
            for method in LARGE_N_METHODS:
                mask_cell = (
                    (df_large["tier"] == tier)
                    & (df_large["method"] == method)
                    & (df_large["N"] == int(N))
                ) if not df_large.empty else pd.Series([], dtype=bool)
                cell_df = df_large[mask_cell] if not df_large.empty else pd.DataFrame()

                already_gl = False
                already_joint_da = (method != "2026-HMC-MEADS")
                if len(cell_df) == len(LARGE_N_SEEDS) * 2:
                    try:
                        t0_dict = json.loads(str(cell_df.iloc[0]["tunables"]))
                        already_gl = (t0_dict.get("ref_grid") == REF_GRID_TAG)
                        if method == "2026-HMC-MEADS":
                            has_acc = "hmc_accept_rate" in cell_df.columns and cell_df["hmc_accept_rate"].notna().all()
                            already_joint_da = bool(t0_dict.get("joint_da", False)) or has_acc
                    except Exception:
                        already_gl = False
                        already_joint_da = False

                snap_10k = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_{method}_large_N_N{N}_t10000.npz"
                snap_20k = SNAPSHOTS_DIR / f"theoph_{tier}_pointwise_{method}_large_N_N{N}_t20000.npz"
                has_snaps = snap_10k.exists() and snap_20k.exists() and already_joint_da

                if already_gl and has_snaps:
                    print(f"  [skip cached GL large-N] {tier:7s} N={N:4d} {method:15s}")
                    continue

                t0 = time.perf_counter()
                if has_snaps and len(cell_df) == len(LARGE_N_SEEDS) * 2:
                    is_dual = (method == "EFP")
                    thresh_A = math.log(3.0)
                    by_ckpt_seed = {(int(r["checkpoint"]), int(r["seed"])): dict(r) for r in cell_df.to_dict("records")}
                    rows: List[Dict[str, Any]] = []
                    for ckpt, snap_p in [(10000, snap_10k), (20000, snap_20k)]:
                        with np.load(snap_p) as zf:
                            seeds = [int(s) for s in zf["run_seeds"]]
                            log_z_ckpt = np.asarray(zf["log_z"], dtype=np.float64)
                            th_bank = np.asarray(zf["theta_bank"], dtype=np.float64)
                            cloud_thin = np.asarray(zf["cloud_thinned"], dtype=np.float64) if not is_dual else None
                        valid_indices = [
                            s_i for s_i, r_seed in enumerate(seeds)
                            if not bool(by_ckpt_seed[(ckpt, r_seed)]["failed"])
                        ]
                        if valid_indices:
                            if is_dual:
                                valid_metrics = theoph_evaluate_tilt_metrics_batched(
                                    log_z_ckpt[valid_indices], ref, pre
                                )
                            else:
                                valid_metrics = theoph_evaluate_cloud_metrics_batched(
                                    cloud_thin[valid_indices], log_z_ckpt[valid_indices], ref, pre, model
                                )
                        else:
                            valid_metrics = []
                        v_iter = iter(valid_metrics)
                        for s_i, r_seed in enumerate(seeds):
                            row = by_ckpt_seed[(ckpt, r_seed)]
                            if not bool(row["failed"]):
                                m = next(v_iter)
                                if is_dual:
                                    m["bank_frac_A"] = float(np.mean(th_bank[s_i, :, 0] > thresh_A))
                                row.update(m)
                            t_dict = json.loads(row["tunables"])
                            t_dict["ref_grid"] = REF_GRID_TAG
                            row["tunables"] = json.dumps(t_dict)
                            rows.append(row)
                else:
                    rows = run_theoph_cell(
                        tier=tier,
                        method=method,
                        N=N,
                        mode="pointwise",
                        variant="large_N",
                        run_seeds=LARGE_N_SEEDS,
                        T=20000,
                        checkpoints=(10000, 20000),
                        gain_a=2.0,
                        gain_b=20.0,
                        ula_h=wgf_large_h,
                        p_J=0.2,
                        save_snapshots=True,
                    )
                    for r in rows:
                        t_dict = json.loads(r["tunables"])
                        t_dict["ref_grid"] = REF_GRID_TAG
                        r["tunables"] = json.dumps(t_dict)
                    jax.clear_caches()

                if not df_large.empty:
                    df_large = pd.concat([df_large[~mask_cell], pd.DataFrame(rows)], ignore_index=True)
                else:
                    df_large = pd.DataFrame(rows)
                df_large.to_csv(large_csv, index=False)

                f_rows = [r for r in rows if r["checkpoint"] == 20000 and not r["failed"]]
                m_V = float(np.mean([r["V"] for r in f_rows])) if f_rows else float("nan")
                m_W1 = float(np.mean([r["W1_ka"] for r in f_rows])) if f_rows else float("nan")
                m_sub = float(np.mean([r["subpop_wt_err"] for r in f_rows])) if f_rows else float("nan")
                m_wall = float(np.mean([r["wall_clock_s"] for r in rows if r["checkpoint"] == 20000]))
                m_acc = float(np.mean([r.get("hmc_accept_rate", float("nan")) for r in f_rows])) if f_rows else float("nan")
                m_eps = float(np.mean([r.get("eps", float("nan")) for r in f_rows])) if f_rows else float("nan")
                print(
                    f"  [large-N] {tier:7s} N={N:4d} {method:15s}: "
                    f"V={m_V:.3e}, W1_ka={m_W1:.4f}, subpop_err={m_sub:.4f}, "
                    f"eps={m_eps:.4f}, acc={m_acc:.3f}, "
                    f"wall={m_wall:.2f}s/seed (total {time.perf_counter() - t0:.1f}s)"
                )

    df_large.to_csv(large_csv, index=False)

    # Ensure hmc_accept_rate is populated in df_main for 2026-HMC-MEADS on LARGE_N_SEEDS at N in {1..32}
    if "hmc_accept_rate" not in df_main.columns:
        df_main["hmc_accept_rate"] = float("nan")
    main_updated = False
    for tier in ("bateman", "mm_ode"):
        model, _, _, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        tier_id = 0 if model.tier == "bateman" else 1
        for N in THEOPH_N_GRID:
            m_mask = (
                (df_main["tier"] == tier)
                & (df_main["mode"] == "pointwise")
                & (df_main["method"] == "2026-HMC-MEADS")
                & (df_main["variant"] == "main")
                & (df_main["N"] == int(N))
                & (df_main["seed"].isin(LARGE_N_SEEDS))
            )
            if m_mask.any() and df_main.loc[m_mask, "hmc_accept_rate"].isna().any():
                cell_seed = 7000 + 1000 * tier_id + int(N)
                th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_theoph(
                    cell_seed, LARGE_N_SEEDS, int(N), model
                )
                runner = get_batched_mc2026_runner_theoph(model, int(N), 20000)
                res_acc = runner(th_b, kl_b)
                hmc_accs = np.asarray(res_acc["hmc_accs_hist"])
                for s_i, r_seed in enumerate(LARGE_N_SEEDS):
                    for ckpt in DEFAULT_CHECKPOINTS:
                        r_mask = m_mask & (df_main["seed"] == int(r_seed)) & (df_main["checkpoint"] == int(ckpt))
                        if r_mask.any():
                            df_main.loc[r_mask, "hmc_accept_rate"] = float(hmc_accs[s_i, ckpt - 1]) / float(ckpt)
                main_updated = True
                jax.clear_caches()
    if main_updated:
        df_main.to_csv(RESULTS_DIR / "exp_theoph_results.csv", index=False)

    # Combine N in {1, 2, 4, 8, 16, 32} (seeds 10, 11, 12) from df_main with df_large (N in {64..1024})
    active_small_mask = (
        (df_main["mode"] == "pointwise")
        & (df_main["checkpoint"] == 20000)
        & (df_main["seed"].isin(LARGE_N_SEEDS))
        & (
            ((df_main["method"].isin(["EFP", "2026-HMC-MEADS"])) & (df_main["variant"] == "main"))
            | ((df_main["method"] == "WGF") & (df_main["variant"] == "h_2m7"))
        )
    )
    sub_small = df_main[active_small_mask]
    sub_big = df_large[
        (df_large["checkpoint"] == 20000)
        & (df_large["method"].isin(LARGE_N_METHODS))
        & (df_large["seed"].isin(LARGE_N_SEEDS))
    ]
    df_comb = pd.concat([sub_small, sub_big], ignore_index=True).copy()
    df_comb["eps_val"] = [
        json.loads(str(t)).get("eps") if pd.notna(t) else float("nan")
        for t in df_comb["tunables"]
    ]

    # Load old GH40 reference error D_L(z*_GH40, z*_GL) if available
    conv_path = RESULTS_DIR / "theoph_reference_convergence.json"
    old_ref_err_by_tier: Dict[str, float] = {"bateman": 3.25e-5, "mm_ode": 3.31e-5}
    if conv_path.exists():
        with open(conv_path, "r") as f:
            conv_data = json.load(f)
        for tier in ("bateman", "mm_ode"):
            if tier in conv_data and "D_L_GH40_to_GL_prod" in conv_data[tier]:
                old_ref_err_by_tier[tier] = float(conv_data[tier]["D_L_GH40_to_GL_prod"])

    # Compute log-log slopes on N in {64..1024} (and N in {8..1024}), crossover N matching EFP(N=2), and N*V for EFP
    analysis_summary: Dict[str, Any] = {}
    for tier in ("bateman", "mm_ode"):
        t_df = df_comb[(df_comb["tier"] == tier) & (~df_comb["failed"])]
        efp_n2 = t_df[(t_df["method"] == "EFP") & (t_df["N"] == 2)]
        efp_n2_means = {
            "V": float(efp_n2["V"].mean()),
            "W1_ka": float(efp_n2["W1_ka"].mean()),
            "subpop_wt_err": float(efp_n2["subpop_wt_err"].mean()),
        }
        tier_info: Dict[str, Any] = {
            "efp_N2_reference": efp_n2_means,
            "old_gh40_reference_error_V": old_ref_err_by_tier[tier],
            "methods": {},
        }

        for method in LARGE_N_METHODS:
            m_df = t_df[t_df["method"] == method]
            grp = m_df.groupby("N").agg(
                V_mean=("V", "mean"),
                V_sd=("V", "std"),
                W1_ka_mean=("W1_ka", "mean"),
                W1_ka_sd=("W1_ka", "std"),
                subpop_mean=("subpop_wt_err", "mean"),
                subpop_sd=("subpop_wt_err", "std"),
                evals_mean=("evals", "mean"),
                wall_mean=("wall_clock_s", "mean"),
                eps_mean=("eps_val", "mean"),
                hmc_accept_rate_mean=("hmc_accept_rate", "mean"),
                stall_frac_gt100_mean=("stall_frac_gt100", "mean"),
                max_rej_streak_mean=("max_rej_streak", "mean"),
            ).reset_index()

            # Fit log-log slope on N >= 64 and on N >= 8
            slopes_64: Dict[str, float] = {}
            slopes_8: Dict[str, float] = {}
            crossover_N: Dict[str, Any] = {}
            for col_name, metric_key in [
                ("V_mean", "V"),
                ("W1_ka_mean", "W1_ka"),
                ("subpop_mean", "subpop_wt_err"),
            ]:
                g64 = grp[grp["N"] >= 64]
                if len(g64) >= 2:
                    s64, _ = np.polyfit(np.log(g64["N"].values), np.log(np.maximum(g64[col_name].values, 1e-15)), 1)
                    slopes_64[metric_key] = float(s64)
                g8 = grp[grp["N"] >= 8]
                if len(g8) >= 2:
                    s8, _ = np.polyfit(np.log(g8["N"].values), np.log(np.maximum(g8[col_name].values, 1e-15)), 1)
                    slopes_8[metric_key] = float(s8)

                # First N where cloud metric <= EFP's N=2 value
                target_val = efp_n2_means[metric_key]
                matching = grp[grp[col_name] <= target_val]
                crossover_N[metric_key] = int(matching["N"].min()) if not matching.empty else ">1024"

            grp["N_times_V"] = grp["N"] * grp["V_mean"]
            tier_info["methods"][method] = {
                "slopes_N64_1024": slopes_64,
                "slopes_N8_1024": slopes_8,
                "crossover_N_vs_EFP_N2": crossover_N,
                "by_N": grp.to_dict("records"),
            }
        analysis_summary[tier] = tier_info

    with open(RESULTS_DIR / "theoph_large_N_summary.json", "w") as f:
        json.dump(analysis_summary, f, indent=2)

    # -----------------------------------------------------------------------
    # Plot `figures/theoph/fig_theoph_large_N.{pdf,png}`
    # 7 rows x 6 columns:
    #   Cols 0..2: Bateman (Col 0: EFP, Col 1: WGF, Col 2: 2026-HMC-MEADS)
    #   Cols 3..5: MM-ODE  (Col 3: EFP, Col 4: WGF, Col 5: 2026-HMC-MEADS)
    #   Row 0: V(z_T) vs N (log-log, mean ± 1 SD, with EFP N=2 dashed line & old reference error line)
    #   Row 1: W_1(theta_1) vs N (log-log, mean ± 1 SD, with EFP N=2 dashed line & fitted slope)
    #   Row 2: subpop_wt_err vs N (log-log, mean ± 1 SD, with EFP N=2 dashed line & fitted slope)
    #   Row 3: N * V(z_T) vs N (log-log, testing O(1/N) variance scaling)
    #   Row 4: V(z_T) vs cumulative gradient evaluations (log-log)
    #   Row 5: W_1(theta_1) vs cumulative gradient evaluations (log-log)
    #   Row 6: subpop_wt_err vs cumulative gradient evaluations (log-log)
    # -----------------------------------------------------------------------
    fig_ln = plt.figure(figsize=(21.0, 22.0))
    gs_ln = fig_ln.add_gridspec(7, 6, hspace=0.48, wspace=0.28)
    m_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-."},
        "2026-HMC-MEADS": {"color": "#d62728", "marker": "d", "ls": ":"},
    }

    for t_idx, (tier, tier_label) in enumerate([("bateman", "Bateman"), ("mm_ode", "MM-ODE")]):
        t_info = analysis_summary[tier]
        efp_ref_df = pd.DataFrame(t_info["methods"]["EFP"]["by_N"])
        efp_n2_ref = t_info["efp_N2_reference"]
        old_ref_v = t_info["old_gh40_reference_error_V"]

        for m_idx, method in enumerate(LARGE_N_METHODS):
            col = t_idx * 3 + m_idx
            st = m_styles[method]
            m_info = t_info["methods"][method]
            m_df = pd.DataFrame(m_info["by_N"])
            ns = m_df["N"].values
            evals = m_df["evals_mean"].values

            # Row 0: V vs N
            ax0 = fig_ln.add_subplot(gs_ln[0, col])
            if method != "EFP":
                ax0.plot(efp_ref_df["N"], efp_ref_df["V_mean"], color="0.55", ls=":", lw=1.1, label="EFP ref.")
            ax0.plot(ns, m_df["V_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax0.fill_between(
                ns,
                np.maximum(m_df["V_mean"] - m_df["V_sd"].fillna(0.0), 1e-7),
                m_df["V_mean"] + m_df["V_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax0.axhline(efp_n2_ref["V"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75, label="EFP ($N=2$)")
            ax0.axhline(old_ref_v, color="0.35", ls="-.", lw=1.0, alpha=0.80, label="old reference error")
            sl_v = m_info["slopes_N8_1024"].get("V", float("nan"))
            cn_v = m_info["crossover_N_vs_EFP_N2"].get("V", ">1024")
            ax0.set_xscale("log", base=2)
            ax0.set_yscale("log")
            ax0.set_ylim(5e-8, 1.5)
            ax0.set_title(f"{tier_label} {method}\n$V(z_T)$ (slope={sl_v:.2f}, $N^*={cn_v}$)", fontsize=8.6)
            ax0.set_xlabel("Particle bank size $N$", fontsize=8.0)
            if col == 0:
                ax0.set_ylabel("Dual Objective $V(z_T)$", fontsize=8.5)
            ax0.grid(True, which="both", ls=":", alpha=0.4)
            if col in (0, 1):
                ax0.legend(loc="upper right", fontsize=6.0, framealpha=0.9)

            # Row 1: W1_ka vs N
            ax1 = fig_ln.add_subplot(gs_ln[1, col])
            if method != "EFP":
                ax1.plot(efp_ref_df["N"], efp_ref_df["W1_ka_mean"], color="0.55", ls=":", lw=1.1)
            ax1.plot(ns, m_df["W1_ka_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax1.fill_between(
                ns,
                np.maximum(m_df["W1_ka_mean"] - m_df["W1_ka_sd"].fillna(0.0), 1e-5),
                m_df["W1_ka_mean"] + m_df["W1_ka_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax1.axhline(efp_n2_ref["W1_ka"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75)
            sl_w1 = m_info["slopes_N8_1024"].get("W1_ka", float("nan"))
            cn_w1 = m_info["crossover_N_vs_EFP_N2"].get("W1_ka", ">1024")
            ax1.set_xscale("log", base=2)
            ax1.set_yscale("log")
            ax1.set_ylim(2e-4, 6e-1)
            ax1.set_title(f"{tier_label} {method}\n$W_1(\\theta_1)$ (slope={sl_w1:.2f}, $N^*={cn_w1}$)", fontsize=8.4)
            ax1.set_xlabel("Particle bank size $N$", fontsize=8.0)
            if col == 0:
                ax1.set_ylabel("$W_1(\\theta_1)$ ($\\log k_a$)", fontsize=8.5)
            ax1.grid(True, which="both", ls=":", alpha=0.4)

            # Row 2: subpop_wt_err vs N
            ax2 = fig_ln.add_subplot(gs_ln[2, col])
            if method != "EFP":
                ax2.plot(efp_ref_df["N"], efp_ref_df["subpop_mean"], color="0.55", ls=":", lw=1.1)
            ax2.plot(ns, m_df["subpop_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax2.fill_between(
                ns,
                np.maximum(m_df["subpop_mean"] - m_df["subpop_sd"].fillna(0.0), 1e-5),
                m_df["subpop_mean"] + m_df["subpop_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax2.axhline(efp_n2_ref["subpop_wt_err"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75)
            sl_sp = m_info["slopes_N8_1024"].get("subpop_wt_err", float("nan"))
            cn_sp = m_info["crossover_N_vs_EFP_N2"].get("subpop_wt_err", ">1024")
            ax2.set_xscale("log", base=2)
            ax2.set_yscale("log")
            ax2.set_ylim(8e-5, 5e-1)
            ax2.set_title(f"{tier_label} {method}\n$|w(A)-w^*(A)|$ (slope={sl_sp:.2f}, $N^*={cn_sp}$)", fontsize=8.4)
            ax2.set_xlabel("Particle bank size $N$", fontsize=8.0)
            if col == 0:
                ax2.set_ylabel("$|w(A) - w^*(A)|$", fontsize=8.5)
            ax2.grid(True, which="both", ls=":", alpha=0.4)

            # Row 3: N * V(z_T) vs N
            ax3 = fig_ln.add_subplot(gs_ln[3, col])
            if method != "EFP":
                ax3.plot(efp_ref_df["N"], efp_ref_df["N_times_V"], color="0.55", ls=":", lw=1.1)
            nv_mean = ns * m_df["V_mean"].values
            nv_sd = ns * m_df["V_sd"].fillna(0.0).values
            ax3.plot(ns, nv_mean, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax3.fill_between(
                ns,
                np.maximum(nv_mean - nv_sd, 1e-6),
                nv_mean + nv_sd,
                color=st["color"],
                alpha=0.22,
            )
            ax3.set_xscale("log", base=2)
            ax3.set_yscale("log")
            ax3.set_ylim(1e-5, 2.0)
            ax3.set_title(f"{tier_label} {method}\n$N \\cdot V(z_T)$ vs $N$", fontsize=8.4)
            ax3.set_xlabel("Particle bank size $N$", fontsize=8.0)
            if col == 0:
                ax3.set_ylabel("$N \\cdot V(z_T)$", fontsize=8.5)
            ax3.grid(True, which="both", ls=":", alpha=0.4)

            # Row 4: V(z_T) vs Cumulative Gradient Evaluations
            ax4 = fig_ln.add_subplot(gs_ln[4, col])
            if method != "EFP":
                ax4.plot(efp_ref_df["evals_mean"], efp_ref_df["V_mean"], color="0.55", ls=":", lw=1.1)
            ax4.plot(evals, m_df["V_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax4.fill_between(
                evals,
                np.maximum(m_df["V_mean"] - m_df["V_sd"].fillna(0.0), 1e-8),
                m_df["V_mean"] + m_df["V_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax4.axhline(efp_n2_ref["V"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75)
            ax4.axhline(old_ref_v, color="0.35", ls="-.", lw=1.0, alpha=0.80, label="old reference error")
            ax4.set_xscale("log")
            ax4.set_yscale("log")
            ax4.set_xlim(1.5e4, 2.5e8)
            ax4.set_ylim(5e-8, 1.5)
            ax4.set_title(f"{tier_label} {method}\n$V(z_T)$ vs Grad. Evals", fontsize=8.4)
            ax4.set_xlabel("Cumulative gradient evaluations", fontsize=8.0)
            if col == 0:
                ax4.set_ylabel("$V(z_T)$ vs Evals", fontsize=8.5)
            ax4.grid(True, which="both", ls=":", alpha=0.4)

            # Row 5: W_1(theta_1) vs Cumulative Gradient Evaluations
            ax5 = fig_ln.add_subplot(gs_ln[5, col])
            if method != "EFP":
                ax5.plot(efp_ref_df["evals_mean"], efp_ref_df["W1_ka_mean"], color="0.55", ls=":", lw=1.1)
            ax5.plot(evals, m_df["W1_ka_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax5.fill_between(
                evals,
                np.maximum(m_df["W1_ka_mean"] - m_df["W1_ka_sd"].fillna(0.0), 1e-5),
                m_df["W1_ka_mean"] + m_df["W1_ka_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax5.axhline(efp_n2_ref["W1_ka"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75)
            ax5.set_xscale("log")
            ax5.set_yscale("log")
            ax5.set_xlim(1.5e4, 2.5e8)
            ax5.set_ylim(2e-4, 6e-1)
            ax5.set_title(f"{tier_label} {method}\n$W_1(\\theta_1)$ vs Grad. Evals", fontsize=8.4)
            ax5.set_xlabel("Cumulative gradient evaluations", fontsize=8.0)
            if col == 0:
                ax5.set_ylabel("$W_1(\\theta_1)$ vs Evals", fontsize=8.5)
            ax5.grid(True, which="both", ls=":", alpha=0.4)

            # Row 6: subpop_wt_err vs Cumulative Gradient Evaluations
            ax6 = fig_ln.add_subplot(gs_ln[6, col])
            if method != "EFP":
                ax6.plot(efp_ref_df["evals_mean"], efp_ref_df["subpop_mean"], color="0.55", ls=":", lw=1.1)
            ax6.plot(evals, m_df["subpop_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, ms=4.0)
            ax6.fill_between(
                evals,
                np.maximum(m_df["subpop_mean"] - m_df["subpop_sd"].fillna(0.0), 1e-5),
                m_df["subpop_mean"] + m_df["subpop_sd"].fillna(0.0),
                color=st["color"],
                alpha=0.22,
            )
            ax6.axhline(efp_n2_ref["subpop_wt_err"], color="#1f77b4", ls="--", lw=0.95, alpha=0.75)
            ax6.set_xscale("log")
            ax6.set_yscale("log")
            ax6.set_xlim(1.5e4, 2.5e8)
            ax6.set_ylim(8e-5, 5e-1)
            ax6.set_title(f"{tier_label} {method}\n$|w(A)-w^*(A)|$ vs Grad. Evals", fontsize=8.4)
            ax6.set_xlabel("Cumulative gradient evaluations", fontsize=8.0)
            if col == 0:
                ax6.set_ylabel("$|w(A) - w^*(A)|$ vs Evals", fontsize=8.5)
            ax6.grid(True, which="both", ls=":", alpha=0.4)

    fig_ln.suptitle(
        "Large-$N$ Scaling ($N \\in \\{1, 2, \\dots, 1024\\}$, $T=20,000$, Seeds 10–12, GL Reference): Metrics vs. $N$ and vs. Cumulative Gradient Evaluations",
        fontsize=12.5,
        y=0.92,
    )
    fig_ln.savefig(FIGURES_DIR / "fig_theoph_large_N.pdf", bbox_inches="tight")
    fig_ln.savefig(FIGURES_DIR / "fig_theoph_large_N.png", bbox_inches="tight")
    plt.close(fig_ln)
    return analysis_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=-1, help="Run a specific step (0..5), or -1 for all.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    stage0 = None
    df_main = None

    if args.step in (-1, 0):
        step0_reference_convergence()
    if args.step in (-1, 1):
        stage0 = step1_stage0()
    if args.step in (-1, 2):
        if stage0 is None:
            s0_path = RESULTS_DIR / "theoph_stage0_precheck.json"
            if s0_path.exists():
                with open(s0_path) as f:
                    stage0 = json.load(f)
            else:
                stage0 = step1_stage0()
        df_main = step2_n1_and_efp_ula(stage0)
    if args.step in (-1, 3):
        step3_fitted_runs_bands_and_marginals()
    if args.step in (-1, 4):
        step4_loso()
    if args.step in (-1, 5):
        if df_main is None:
            df_main = pd.read_csv(RESULTS_DIR / "exp_theoph_results.csv")
        step5_large_N_sweep(df_main)

    print(f"\nAll requested follow-up steps completed in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
