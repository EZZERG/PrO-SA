#!/usr/bin/env python3
"""Phase 1: Run all genuinely missing Theophylline experiments (lambda = sqrt(120)).

Tasks (all saved directly into `results/paper_plots/theoph/` & `results/paper_plots/runtime/`):
  1. Plot 1 Fixed-Budget T(N)=B/N (B=64,000, 10 seeds) on Bateman Log, CRPS, MMD
     + Fixed-T=20k at N=64 on Log (appended to `fixed_T_log_crps_mmd.csv`)
  2. Plot 2 Duality-Gap Tightness: 10-seed dense t in [10, 20k] exact quad metrics
     for STRIDE (EFP-NRPT-GHMC) at N in {1, 32} + endpoint N in {1, 4, 16, 64}
  3. Plot 3 Posterior & Predictive Bundle: save EFP-NRPT-GHMC N=1 Bateman log_z (seed=10)
     alongside Q*, PP-MCMC (N=1), Two-Stage Gaussian
  4. Plot 5 Theophylline Matched-Kernel Runtime: warmup-excluded timings over
     N in {1, 4, 16, 64} on Bateman & MM-ODE for STRIDE (ULA), MFLD, STRIDE (NRPT-GHMC), PP-MCMC
  5. Plot 6a 12-fold LOSO exact PIT values & multi-alpha in [0.1, 0.95] calibration curve
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr

from paper_plots.style import DATA_ROOT, update_manifest
from pro_efp.data import DATA_DIR, get_theoph_dataset
from pro_efp.exp_theoph import (
    EVAL_SEEDS,
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.metrics import theoph_evaluate_cloud_metrics_batched, theoph_evaluate_tilt_metrics_batched
from pro_efp.models import TheophModel
from pro_efp.theoph_pt_efp import (
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)
from pro_efp.theoph_scores import (
    make_score_efp_batched_runner,
    make_score_mc2026_batched_runner,
    make_score_wgf_batched_runner,
    make_theoph_score,
    prepare_score_seed_batch_inputs,
)
from pro_efp.theoph_scores_ref import (
    build_or_load_theoph_score_reference,
    evaluate_score_clouds_batched,
    evaluate_score_tilts_batched,
)
from theoph_analysis.loso_individualisation import (
    make_loso_fold_dataset,
    predict_bateman_grid_single_subject,
)

OUT_DIR = DATA_ROOT / "theoph"
RT_DIR = DATA_ROOT / "runtime"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_10 = tuple(EVAL_SEEDS)  # 10..19
LOG_ULA_H = 2.0 ** (-7)


def _run_nrpt_log_batch(
    model: TheophModel,
    d_blend: np.ndarray,
    N: int,
    T: int,
    checkpoints: Sequence[int],
    run_seeds: Sequence[int],
    *,
    gain_c: float = 2.0,
    gain_beta: float = 1.0,
    gain_b: float | None = None,
    lam_ramp_frac: float = 0.10,
    adapt_frac: float = 0.40,
    n_rungs: int = 4,
    warmup_timing: bool = False,
) -> Dict[str, Any]:
    if gain_b is None:
        # Scale b proportionally for short T so cumulative dual time S_T ≈ 7.4 stays matched
        gain_b = float(min(500.0, max(20.0, 0.025 * T)))
    tier_id = 0 if model.tier == "bateman" else 1
    cell_seed = 7000 + 1000 * tier_id + int(N)
    keys_b = make_theoph_seed_keys_pt(cell_seed, run_seeds)
    ckpts = tuple(int(c) for c in checkpoints if int(c) <= T)
    if not ckpts or ckpts[-1] != T:
        ckpts = ckpts + (int(T),)
    cfg = TheophPTEFPConfig(
        n_cold=int(N),
        n_rungs=int(n_rungs),
        n_iters=int(T),
        l_lf=5,
        n_inner=1,
        gamma_mom=0.0,
        step_jitter=0.15,
        adapt_ladder=True,
        n_ladder_rounds=5,
        adapt_sigma=True,
        lam_ramp_frac=float(lam_ramp_frac),
        adapt_frac=float(adapt_frac),
        z_floor=1e-4,
        gain_c=float(gain_c),
        gain_beta=float(gain_beta),
        gain_b=float(gain_b),
    )
    single_fn = make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=ckpts)
    batched_fn = jax.jit(jax.vmap(single_fn, in_axes=0))
    if warmup_timing:
        out_w = batched_fn(keys_b)
        jax.block_until_ready(out_w["log_z_bar_final"])
    t0 = time.perf_counter()
    out = batched_fn(keys_b)
    jax.block_until_ready(out["log_z_bar_final"])
    wall_s = (time.perf_counter() - t0) / float(len(run_seeds))
    return {
        "log_z_pr": np.asarray(out["log_z_pr_ckpts"], dtype=np.float64),
        "log_z_raw": np.asarray(out["log_z_raw_ckpts"], dtype=np.float64),
        "log_z_bar_final": np.asarray(out["log_z_bar_final"], dtype=np.float64),
        "theta_cold_ckpts": np.asarray(out["theta_cold_ckpts"], dtype=np.float64),
        "failed": np.asarray(out["failed"], dtype=bool),
        "wall_per_seed_s": float(wall_s),
        "checkpoints": ckpts,
        "gain_b": float(gain_b),
    }


def _run_log_baseline_batch(
    model: TheophModel,
    method: str,
    N: int,
    T: int,
    run_seeds: Sequence[int],
    *,
    ula_h: float = LOG_ULA_H,
    warmup_timing: bool = False,
) -> Dict[str, Any]:
    tier_id = 0 if model.tier == "bateman" else 1
    cell_seed = 7000 + 1000 * tier_id + int(N)
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(cell_seed, run_seeds, N, model)
    if method in ("WGF", "EFP-ULA"):
        gain_type = "wgf" if method == "WGF" else "efp"
        fn = get_batched_recursion_runner_theoph(model, N, T, kernel_type="ula", gain_type=gain_type)
        call_args = (
            th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
            jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0),
            jnp.float64(0.0), jnp.float64(ula_h), jnp.float64(0.1),
        )
        if warmup_timing:
            ow = fn(*call_args)
            jax.block_until_ready(ow["log_z_final"])
        t0 = time.perf_counter()
        out = fn(*call_args)
        jax.block_until_ready(out["log_z_final"])
        wall_s = (time.perf_counter() - t0) / float(len(run_seeds))
        return {
            "theta_hist": np.asarray(out["theta_hist"], dtype=np.float64),
            "log_z_hist": np.asarray(out["log_z_hist"], dtype=np.float64),
            "log_mu_hist": np.asarray(out["log_mu_hist"], dtype=np.float64),
            "failed": np.asarray(out["failed"], dtype=bool),
            "wall_per_seed_s": float(wall_s),
        }
    elif method == "2026-HMC-MEADS":
        fn = get_batched_mc2026_runner_theoph(model, N, T)
        if warmup_timing:
            ow = fn(th_b, kl_b)
            jax.block_until_ready(ow["theta_final"])
        t0 = time.perf_counter()
        out = fn(th_b, kl_b)
        jax.block_until_ready(out["theta_final"])
        wall_s = (time.perf_counter() - t0) / float(len(run_seeds))
        return {
            "theta_hist": np.asarray(out["theta_hist"], dtype=np.float64),
            "log_mu_hist": np.asarray(out["log_mu_hist"], dtype=np.float64),
            "failed": np.asarray(out["failed"], dtype=bool),
            "wall_per_seed_s": float(wall_s),
        }
    raise ValueError(method)


def task1_fixed_budget_and_N64() -> None:
    print("\n================ TASK 1: Fixed-Budget B=64,000 + Fixed-T N=64 ================", flush=True)
    B = 64_000
    rows_fb: List[Dict[str, Any]] = []

    # --- 1A. Bateman Log Score (B=64,000) ---
    model_bat, ds, ref_bat, pre_bat = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    pc_bat = build_theoph_diag_precond(model_bat)

    for N in (1, 4, 16, 64):
        T = B // N
        print(f"  [FB Log] STRIDE N={N}, T={T}...", flush=True)
        res = _run_nrpt_log_batch(model_bat, pc_bat["d_blend"], N, T, (T,), SEEDS_10)
        ms = theoph_evaluate_tilt_metrics_batched(res["log_z_bar_final"], ref_bat, pre_bat)
        for s_idx, seed in enumerate(SEEDS_10):
            m = ms[s_idx]
            rows_fb.append(dict(
                tier="bateman", score="log", budget_B=B, method="STRIDE", raw_method="EFP-NRPT-GHMC",
                N=N, T=T, gain_b=res["gain_b"], seed=seed,
                V_exact=float(m["V"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                S=float(m["S"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                J_gap=float(m["J_gap"]), wall_clock_s=res["wall_per_seed_s"],
            ))
        print(f"    STRIDE N={N} T={T} (b={res['gain_b']:.0f}): med V={np.median([m['V'] for m in ms]):.3e}", flush=True)

        if N >= 4:
            for raw_m, disp_m in [("WGF", "MFLD"), ("2026-HMC-MEADS", "PP-MCMC")]:
                print(f"  [FB Log] {disp_m} N={N}, T={T}...", flush=True)
                rb = _run_log_baseline_batch(model_bat, raw_m, N, T, SEEDS_10)
                half = T // 2
                n_pool = T - half
                pooled = rb["theta_hist"][:, half:T, :, :].reshape(len(SEEDS_10), n_pool * N, 3)
                if pooled.shape[1] > 65536:
                    thin_idx = np.linspace(0, pooled.shape[1] - 1, 65536, dtype=np.int64)
                    pooled = pooled[:, thin_idx, :]
                log_z_c = logsumexp(rb["log_mu_hist"][:, half:T, :], axis=1) - math.log(float(n_pool))
                ms_b = theoph_evaluate_cloud_metrics_batched(pooled, log_z_c, ref_bat, pre_bat, model_bat)
                for s_idx, seed in enumerate(SEEDS_10):
                    m = ms_b[s_idx]
                    rows_fb.append(dict(
                        tier="bateman", score="log", budget_B=B, method=disp_m, raw_method=raw_m,
                        N=N, T=T, gain_b=np.nan, seed=seed,
                        V_exact=float(m["V"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                        S=float(m["S"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                        J_gap=float(m["J_gap"]), wall_clock_s=rb["wall_per_seed_s"],
                    ))
                print(f"    {disp_m} N={N} T={T}: med V={np.median([m['V'] for m in ms_b]):.3e}", flush=True)

    # --- 1B. Bateman CRPS & MMD (B=64,000) ---
    tuning_h = json.loads((ROOT / "results/exp_theoph_scores_tuning_h.json").read_text())
    pre_cache: Dict[str, Any] = {"bateman": pre_bat}
    for score_name in ("crps", "mmd"):
        score = make_theoph_score(
            model=model_bat, score_name=score_name,
            ell=1.4, n_rff=64, kappa=1.0, rff_seed=20261130,
            crps_n_lo=50, crps_n_hi=50, crps_a_lo=-4.0, crps_b_hi=30.0,
            lam=float(model_bat.lam),
        )
        ref_s, pre_s = build_or_load_theoph_score_reference(
            score=score, grid="gl", grid_shape=(240, 80, 80), data_dir=DATA_DIR, pre=pre_cache["bateman"]
        )
        for N in (1, 4, 8, 32):
            T = B // N
            cseed = (10000 if score_name == "mmd" else 20000) + int(N)
            h_sel = float(tuning_h[f"{score_name}_bateman_N{N}"]["selected_h"])
            th_b, c_b, z_b, kl_b, init_ev = prepare_score_seed_batch_inputs(cseed, SEEDS_10, N, score)

            # STRIDE (EFP-MEADS, gain_a=2.0, gain_b=20.0)
            w_it = min(1000, max(100, T // 4))
            print(f"  [FB {score_name.upper()}] STRIDE N={N}, T={T}...", flush=True)
            efp_fn = make_score_efp_batched_runner(
                score=score, N=N, T=T, checkpoints=(T,), kernel_type="ghmc_meads_mix", warmup_iters=w_it,
            )
            t0 = time.perf_counter()
            out_e = efp_fn(
                th_b, c_b, z_b, kl_b, jnp.int64(init_ev),
                jnp.float64(2.0), jnp.float64(20.0), jnp.float64(0.2),
                jnp.float64(h_sel), jnp.float64(0.1),
            )
            jax.block_until_ready(out_e["z_final"])
            w_e = (time.perf_counter() - t0) / float(len(SEEDS_10))
            z_fin = np.asarray(out_e["z_ckpts"])[:, 0]  # (S, *z_shape)
            ms_e = evaluate_score_tilts_batched(z_fin, score, ref_s, pre_s)
            for s_idx, seed in enumerate(SEEDS_10):
                m = ms_e[s_idx]
                rows_fb.append(dict(
                    tier="bateman", score=score_name, budget_B=B, method="STRIDE", raw_method="EFP-MEADS",
                    N=N, T=T, gain_b=20.0, seed=seed,
                    V_exact=float(m["V_exact"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                    S=float(m["S_exact"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                    J_gap=float(m["J_gap"]), wall_clock_s=w_e,
                ))
            print(f"    STRIDE N={N} T={T}: med V_exact={np.median([m['V_exact'] for m in ms_e]):.3e}", flush=True)

            if N >= 4:
                # MFLD (exact pairwise WGF)
                thin = 10 if T >= 4000 else 1
                print(f"  [FB {score_name.upper()}] MFLD N={N}, T={T} (h={h_sel})...", flush=True)
                wgf_fn = make_score_wgf_batched_runner(score=score, N=N, T=T, thin=thin)
                t0 = time.perf_counter()
                out_w = wgf_fn(th_b, kl_b, jnp.int64(init_ev), jnp.float64(h_sel))
                jax.block_until_ready(out_w["theta_final"])
                w_w = (time.perf_counter() - t0) / float(len(SEEDS_10))
                th_w = np.asarray(out_w["theta_hist"])
                th_tail = th_w[:, th_w.shape[1] // 2 :, :, :].reshape(len(SEEDS_10), -1, 3)
                ms_w = evaluate_score_clouds_batched(th_tail, score, ref_s, max_eval_pts=4096)
                for s_idx, seed in enumerate(SEEDS_10):
                    rows_fb.append(dict(
                        tier="bateman", score=score_name, budget_B=B, method="MFLD", raw_method="WGF",
                        N=N, T=T, gain_b=np.nan, seed=seed,
                        V_exact=float(ms_w[s_idx]["V_exact"]), G=np.nan, G_bar=np.nan,
                        S=np.nan, kl_fwd=np.nan, kl_rev=np.nan, J_gap=np.nan, wall_clock_s=w_w,
                    ))
                print(f"    MFLD N={N} T={T}: med V_exact={np.median([m['V_exact'] for m in ms_w]):.3e}", flush=True)

                # PP-MCMC (exact pairwise 2026-HMC-MEADS)
                print(f"  [FB {score_name.upper()}] PP-MCMC N={N}, T={T}...", flush=True)
                mc_fn = make_score_mc2026_batched_runner(score=score, N=N, T=T, warmup_iters=w_it)
                t0 = time.perf_counter()
                out_m = mc_fn(th_b, kl_b)
                jax.block_until_ready(out_m["theta_final"])
                w_m = (time.perf_counter() - t0) / float(len(SEEDS_10))
                th_m = np.asarray(out_m["theta_hist"])
                th_tail = th_m[:, th_m.shape[1] // 2 :, :, :].reshape(len(SEEDS_10), -1, 3)
                ms_m = evaluate_score_clouds_batched(th_tail, score, ref_s, max_eval_pts=4096)
                for s_idx, seed in enumerate(SEEDS_10):
                    rows_fb.append(dict(
                        tier="bateman", score=score_name, budget_B=B, method="PP-MCMC", raw_method="2026-HMC-MEADS",
                        N=N, T=T, gain_b=np.nan, seed=seed,
                        V_exact=float(ms_m[s_idx]["V_exact"]), G=np.nan, G_bar=np.nan,
                        S=np.nan, kl_fwd=np.nan, kl_rev=np.nan, J_gap=np.nan, wall_clock_s=w_m,
                    ))
                print(f"    PP-MCMC N={N} T={T}: med V_exact={np.median([m['V_exact'] for m in ms_m]):.3e}", flush=True)
            jax.clear_caches()
            gc.collect()

    df_fb = pd.DataFrame(rows_fb)
    df_fb.to_csv(OUT_DIR / "fixed_budget_log_crps_mmd.csv", index=False)
    print(f"[SAVED] fixed_budget_log_crps_mmd.csv ({len(df_fb)} rows)", flush=True)

    # --- 1C. Append missing Fixed-T=20k N=64 Log (10 seeds, Bateman & MM-ODE) ---
    extra_ft = []
    for tier in ("bateman", "mm_ode"):
        model_t, _, ref_t, pre_t = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        pc_t = build_theoph_diag_precond(model_t)
        print(f"  [Fixed-T=20k N=64 {tier}] STRIDE, STRIDE-ULA, MFLD, PP-MCMC...", flush=True)
        # STRIDE (NRPT-GHMC)
        r_nr = _run_nrpt_log_batch(model_t, pc_t["d_blend"], 64, 20_000, (20_000,), SEEDS_10, gain_b=500.0)
        ms_nr = theoph_evaluate_tilt_metrics_batched(r_nr["log_z_bar_final"], ref_t, pre_t)
        for s_idx, seed in enumerate(SEEDS_10):
            m = ms_nr[s_idx]
            extra_ft.append(dict(
                tier=tier, score="log", method="STRIDE", raw_method="EFP-NRPT-GHMC",
                N=64, T=20000, seed=seed,
                V_exact=float(m["V"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                S=float(m["S"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                J_gap=float(m["J_gap"]), wall_clock_s=r_nr["wall_per_seed_s"],
                source="paper_plots/run_theoph_missing.py",
            ))
        # STRIDE-ULA
        r_u = _run_log_baseline_batch(model_t, "EFP-ULA", 64, 20_000, SEEDS_10)
        lz_u = r_u["log_z_hist"][:, -1, :]
        ms_u = theoph_evaluate_tilt_metrics_batched(lz_u, ref_t, pre_t)
        for s_idx, seed in enumerate(SEEDS_10):
            m = ms_u[s_idx]
            extra_ft.append(dict(
                tier=tier, score="log", method="STRIDE-ULA", raw_method="EFP-ULA",
                N=64, T=20000, seed=seed,
                V_exact=float(m["V"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                S=float(m["S"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                J_gap=float(m["J_gap"]), wall_clock_s=r_u["wall_per_seed_s"],
                source="paper_plots/run_theoph_missing.py",
            ))
        # MFLD & PP-MCMC (10 seeds at N=64, T=20k)
        for raw_m, disp_m in [("WGF", "MFLD"), ("2026-HMC-MEADS", "PP-MCMC")]:
            rb = _run_log_baseline_batch(model_t, raw_m, 64, 20_000, SEEDS_10)
            half = 10_000
            n_pool = 10_000
            pooled = rb["theta_hist"][:, half:20_000, :, :].reshape(len(SEEDS_10), n_pool * 64, 3)
            thin_idx = np.linspace(0, pooled.shape[1] - 1, 65536, dtype=np.int64)
            pooled = pooled[:, thin_idx, :]
            log_z_c = logsumexp(rb["log_mu_hist"][:, half:20_000, :], axis=1) - math.log(float(n_pool))
            ms_b = theoph_evaluate_cloud_metrics_batched(pooled, log_z_c, ref_t, pre_t, model_t)
            for s_idx, seed in enumerate(SEEDS_10):
                m = ms_b[s_idx]
                extra_ft.append(dict(
                    tier=tier, score="log", method=disp_m, raw_method=raw_m,
                    N=64, T=20000, seed=seed,
                    V_exact=float(m["V"]), G=float(m["G"]), G_bar=float(m["G_bar"]),
                    S=float(m["S"]), kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                    J_gap=float(m["J_gap"]), wall_clock_s=rb["wall_per_seed_s"],
                    source="paper_plots/run_theoph_missing.py",
                ))
    df_ft = pd.read_csv(OUT_DIR / "fixed_T_log_crps_mmd.csv")
    df_ft = df_ft[~((df_ft["score"] == "log") & (df_ft["N"] == 64))]
    df_ft = pd.concat([df_ft, pd.DataFrame(extra_ft)], ignore_index=True)
    df_ft.to_csv(OUT_DIR / "fixed_T_log_crps_mmd.csv", index=False)
    print(f"[UPDATED] fixed_T_log_crps_mmd.csv ({len(df_ft)} rows, now includes 10-seed N=64 Log)", flush=True)


def task2_duality_gap_tightness() -> None:
    print("\n================ TASK 2: 10-Seed Dense Duality-Gap Tightness (Plot 2) ================", flush=True)
    model_bat, _, ref_bat, pre_bat = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    pc_bat = build_theoph_diag_precond(model_bat)

    dense_ckpts = (
        10, 20, 35, 50, 75, 100, 150, 200, 300, 500, 750, 1000,
        1500, 2000, 3000, 5000, 7500, 10000, 15000, 20000,
    )
    rows_g: List[Dict[str, Any]] = []
    # Run dense trace for N in {1, 32} and endpoint for N in {4, 16, 64} (using standard EFP-NRPT-GHMC config)
    for N, ckpts in [(1, dense_ckpts), (32, dense_ckpts), (4, (20_000,)), (16, (20_000,)), (64, (20_000,))]:
        print(f"  [Plot 2] Bateman STRIDE (NRPT-GHMC) N={N}, {len(ckpts)} ckpts, 10 seeds...", flush=True)
        res = _run_nrpt_log_batch(
            model_bat, pc_bat["d_blend"], N, 20_000, ckpts, SEEDS_10,
            gain_c=2.0, gain_beta=1.0, gain_b=500.0,
        )
        # Evaluate BOTH Polyak-Ruppert (log_z_pr) and raw (log_z_raw) on the GL quadrature grid
        for it_name, lz_arr in [("polyak", res["log_z_pr"]), ("raw", res["log_z_raw"])]:
            S_cnt, C_cnt, n_obs = lz_arr.shape
            flat_lz = lz_arr.reshape(S_cnt * C_cnt, n_obs)
            ms = theoph_evaluate_tilt_metrics_batched(flat_lz, ref_bat, pre_bat)
            for s_idx, seed in enumerate(SEEDS_10):
                for c_idx, ck in enumerate(res["checkpoints"]):
                    m = ms[s_idx * C_cnt + c_idx]
                    G_val = float(m["G"])
                    S_val = float(m["S"])
                    rows_g.append(dict(
                        tier="bateman", score="log", method="STRIDE", N=N, seed=seed,
                        iterate=it_name, checkpoint=int(ck),
                        G=G_val, G_bar=float(m["G_bar"]),
                        kl_fwd=float(m["kl_fwd"]), kl_rev=float(m["kl_rev"]),
                        J_gap=float(m["J_gap"]), S=S_val, V=float(m["V"]),
                        ratio_G_over_S=G_val / max(S_val, 1e-30),
                        ratio_G_over_kl_fwd=G_val / max(float(m["kl_fwd"]), 1e-30),
                        ratio_G_over_kl_rev=G_val / max(float(m["kl_rev"]), 1e-30),
                        ratio_G_over_J_gap=G_val / max(float(m["J_gap"]), 1e-30),
                    ))
    df_g = pd.DataFrame(rows_g)
    df_g.to_csv(OUT_DIR / "duality_gap_tightness.csv", index=False)

    # Export summary JSON of exact ratios (for quoting directly in paper text!)
    summary: Dict[str, Any] = {"tier": "bateman", "score": "log", "lambda": float(model_bat.lam), "n_seeds": 10, "by_N_final_T20k": {}, "trace_polyak": {}}
    fin = df_g[(df_g["iterate"] == "polyak") & (df_g["checkpoint"] == 20_000)]
    for N, sub in fin.groupby("N"):
        summary["by_N_final_T20k"][f"N={int(N)}"] = {
            "G_mean": float(sub["G"].mean()), "G_median": float(sub["G"].median()),
            "S_mean": float(sub["S"].mean()), "S_median": float(sub["S"].median()),
            "kl_fwd_mean": float(sub["kl_fwd"].mean()), "kl_rev_mean": float(sub["kl_rev"].mean()),
            "J_gap_mean": float(sub["J_gap"].mean()),
            "G_over_S_mean": float(sub["ratio_G_over_S"].mean()),
            "G_over_S_median": float(sub["ratio_G_over_S"].median()),
            "G_over_S_min": float(sub["ratio_G_over_S"].min()),
            "G_over_S_max": float(sub["ratio_G_over_S"].max()),
        }
    for N in (1, 32):
        sub_n = df_g[(df_g["iterate"] == "polyak") & (df_g["N"] == N)]
        summary["trace_polyak"][f"N={N}"] = [
            {
                "t": int(ck),
                "G_mean": float(g["G"].mean()),
                "S_mean": float(g["S"].mean()),
                "kl_fwd_mean": float(g["kl_fwd"].mean()),
                "kl_rev_mean": float(g["kl_rev"].mean()),
                "J_gap_mean": float(g["J_gap"].mean()),
                "ratio_G_over_S_median": float(g["ratio_G_over_S"].median()),
            }
            for ck, g in sub_n.groupby("checkpoint")
        ]
    # Also include CRPS & MMD endpoint ratios from fixed_T_log_crps_mmd.csv for STRIDE
    df_ft = pd.read_csv(OUT_DIR / "fixed_T_log_crps_mmd.csv")
    summary["scores_endpoint_T20k_bateman"] = {}
    for sc in ("crps", "mmd"):
        sub_sc = df_ft[(df_ft["tier"] == "bateman") & (df_ft["score"] == sc) & (df_ft["method"] == "STRIDE")]
        summary["scores_endpoint_T20k_bateman"][sc] = {
            f"N={int(N)}": {
                "G_mean": float(g["G"].mean()),
                "S_exact_mean": float(g["S"].mean()),
                "G_over_S_median": float((g["G"] / g["S"]).median()),
            }
            for N, g in sub_sc.groupby("N")
        }
    (OUT_DIR / "duality_gap_tightness_ratios.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "results/exp_theoph_gap_tightness.json").write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] duality_gap_tightness.csv ({len(df_g)} rows) & duality_gap_tightness_ratios.json", flush=True)


def task3_posterior_predictive_bundle() -> None:
    print("\n================ TASK 3: Posterior & Predictive Bundle (Plot 3) ================", flush=True)
    model_bat, ds, ref_bat, pre_bat = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    pc_bat = build_theoph_diag_precond(model_bat)

    # Save exact EFP-NRPT-GHMC N=1 Bateman seed=10 log_z
    res_n1 = _run_nrpt_log_batch(model_bat, pc_bat["d_blend"], 1, 20_000, (20_000,), (10,), gain_b=500.0)
    log_z_nrpt_n1 = res_n1["log_z_bar_final"][0]  # (120,)

    # Compute exact quadrature posterior weights on GL_240x80x80 for:
    #   1. Exact Q*
    #   2. STRIDE (NRPT-GHMC, N=1) tilt Q_{z_bar}
    #   3. Exact Tempered Bayes (PP-MCMC N=1 exact target)
    #   4. Two-Stage Gaussian fit to the 12 subject NLS estimates
    Phi = np.asarray(pre_bat["Phi"], dtype=np.float64)        # (M, 120)
    log_w = np.asarray(pre_bat["log_w"], dtype=np.float64)    # (M,)
    theta_grid = np.asarray(pre_bat["theta_grid"], dtype=np.float64)  # (M, 3)
    log_pi = np.asarray(pre_bat["log_prior"], dtype=np.float64)  # (M,)
    lam = float(ref_bat["lam"])
    n_obs = int(model_bat.n)

    def _norm_weights(log_unnorm: np.ndarray) -> np.ndarray:
        lw = log_w + log_unnorm
        lw = lw - logsumexp(lw)
        return np.exp(lw)

    w_qstar = np.exp(log_w + np.asarray(ref_bat["log_q_star"], dtype=np.float64))
    w_qstar /= w_qstar.sum()

    eta_nrpt = (lam / float(n_obs)) * np.exp(-log_z_nrpt_n1)
    log_q_nrpt = log_pi + Phi @ eta_nrpt
    w_stride_n1 = _norm_weights(log_q_nrpt)

    # Exact Tempered Bayes q_temp(theta) \propto pi(theta) prod_i phi_i(theta)^{lam/n}
    log_Phi = np.log(np.maximum(Phi, 1e-300))
    log_q_temp = log_pi + (lam / float(n_obs)) * np.sum(log_Phi, axis=1)
    w_temp_bayes = _norm_weights(log_q_temp)

    # Two-Stage Gaussian fitted to 12 individual NLS fits
    th_nls = np.asarray(ds["theta_nls_bateman"], dtype=np.float64)  # (12, 3)
    mu_ts = np.mean(th_nls, axis=0)
    cov_ts = np.cov(th_nls.T, ddof=1)
    diff_ts = theta_grid - mu_ts[None, :]
    inv_cov_ts = np.linalg.inv(cov_ts)
    log_q_ts = -0.5 * np.sum((diff_ts @ inv_cov_ts) * diff_ts, axis=1)
    w_two_stage = _norm_weights(log_q_ts)

    # Also load PP-MCMC (N=1) and MFLD (N=1) MCMC tail draws from existing seed10 npz
    old_npz = np.load(ROOT / "results/theoph_fitted_runs_seed10.npz")
    pp_n1_draws = np.asarray(old_npz["bateman_2026-HMC-MEADS_N1_seed10_tail_1000xN"], dtype=np.float64)

    # Draw 4,000 exact i.i.d. importance/multinomial samples from each grid posterior for spaghetti & fast plotting,
    # AND compute exact 1D marginal densities q(log k_a) on the 240-pt log k_a quadrature nodes,
    # AND compute exact 2D posterior predictive density grids p_Q(y | tau) + 1D slices!
    rng = np.random.default_rng(2026)
    n_spag = 2500
    draws_qstar = theta_grid[rng.choice(len(w_qstar), size=n_spag, p=w_qstar)]
    draws_stride_n1 = theta_grid[rng.choice(len(w_stride_n1), size=n_spag, p=w_stride_n1)]
    draws_temp_bayes = theta_grid[rng.choice(len(w_temp_bayes), size=n_spag, p=w_temp_bayes)]
    draws_two_stage = theta_grid[rng.choice(len(w_two_stage), size=n_spag, p=w_two_stage)]

    # Exact marginal densities on the 240-point log k_a grid
    shape_3d = tuple(int(x) for x in ref_bat["grid_shape"])
    ka_nodes = np.asarray(ref_bat["nodes_1d_0"], dtype=np.float64)
    ka_w1d = np.asarray(ref_bat["w_1d_0"], dtype=np.float64)

    def _marg_ka(w_flat: np.ndarray) -> np.ndarray:
        # w_flat integrates f via sum(w_flat * f), so density p(ka_i) = (sum_{j,k} w_{i,j,k}) / ka_w1d[i]
        return np.sum(w_flat.reshape(shape_3d), axis=(1, 2)) / ka_w1d

    marg_ka_qstar = _marg_ka(w_qstar)
    marg_ka_stride_n1 = _marg_ka(w_stride_n1)
    marg_ka_temp = _marg_ka(w_temp_bayes)
    marg_ka_ts = _marg_ka(w_two_stage)

    # Compute exact posterior predictive density p_Q(y | tau) on a fine (tau, y) grid at median dose
    med_dose = float(np.median(np.asarray(ds["subject_dose"], dtype=np.float64)))
    sigma_obs = float(ds["sigma_obs"])
    tau_grid = np.linspace(0.05, 25.0, 120)
    y_grid = np.linspace(-1.0, 14.5, 160)
    slice_taus = np.array([0.6, 2.5], dtype=np.float64)  # Early absorption (0.6h) and Peak (2.5h)

    def _pred_density_2d(th_samples: np.ndarray, taus: np.ndarray, ys: np.ndarray) -> np.ndarray:
        # Evaluate mean C(tau; theta) -> (R, T), then Gaussian mixture over y -> (T, Y)
        C = predict_bateman_grid_single_subject(th_samples, taus, med_dose)  # (R, T)
        # Compute in chunks over T
        out = np.zeros((len(taus), len(ys)), dtype=np.float64)
        inv_s = 1.0 / sigma_obs
        norm_c = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_obs)
        for ti in range(len(taus)):
            z = (ys[None, :] - C[:, ti : ti + 1]) * inv_s
            out[ti] = norm_c * np.mean(np.exp(-0.5 * z * z), axis=0)
        return out

    # Use 6000 draws for smooth noise-free 2D predictive density heatmaps & 1D slices
    d_qstar_6k = theta_grid[rng.choice(len(w_qstar), size=6000, p=w_qstar)]
    d_str_6k = theta_grid[rng.choice(len(w_stride_n1), size=6000, p=w_stride_n1)]
    d_tmp_6k = theta_grid[rng.choice(len(w_temp_bayes), size=6000, p=w_temp_bayes)]
    d_ts_6k = theta_grid[rng.choice(len(w_two_stage), size=6000, p=w_two_stage)]

    dens2d_qstar = _pred_density_2d(d_qstar_6k, tau_grid, y_grid)
    dens2d_stride_n1 = _pred_density_2d(d_str_6k, tau_grid, y_grid)
    dens2d_pp_n1 = _pred_density_2d(pp_n1_draws, tau_grid, y_grid)
    dens2d_temp = _pred_density_2d(d_tmp_6k, tau_grid, y_grid)

    slice_qstar = _pred_density_2d(d_qstar_6k, slice_taus, y_grid)
    slice_stride_n1 = _pred_density_2d(d_str_6k, slice_taus, y_grid)
    slice_pp_n1 = _pred_density_2d(pp_n1_draws, slice_taus, y_grid)
    slice_ts = _pred_density_2d(d_ts_6k, slice_taus, y_grid)

    np.savez_compressed(
        OUT_DIR / "posterior_predictive_seed10.npz",
        log_z_stride_nrpt_n1=log_z_nrpt_n1,
        med_dose=np.float64(med_dose),
        sigma_obs=np.float64(sigma_obs),
        subject_time=np.asarray(ds["subject_time"], dtype=np.float64),
        subject_conc=np.asarray(ds["subject_conc"], dtype=np.float64),
        subject_dose=np.asarray(ds["subject_dose"], dtype=np.float64),
        theta_nls_bateman=th_nls,
        ka_nodes=ka_nodes,
        marg_ka_qstar=marg_ka_qstar,
        marg_ka_stride_n1=marg_ka_stride_n1,
        marg_ka_temp_bayes=marg_ka_temp,
        marg_ka_two_stage=marg_ka_ts,
        w_A_qstar=np.float64(np.sum(w_qstar[theta_grid[:, 0] > math.log(3.0)])),
        w_A_stride_n1=np.float64(np.sum(w_stride_n1[theta_grid[:, 0] > math.log(3.0)])),
        w_A_temp_bayes=np.float64(np.sum(w_temp_bayes[theta_grid[:, 0] > math.log(3.0)])),
        w_A_pp_n1=np.float64(np.mean(pp_n1_draws[:, 0] > math.log(3.0))),
        draws_qstar=draws_qstar,
        draws_stride_n1=draws_stride_n1,
        draws_pp_n1=pp_n1_draws,
        draws_temp_bayes=draws_temp_bayes,
        draws_two_stage=draws_two_stage,
        tau_grid=tau_grid,
        y_grid=y_grid,
        slice_taus=slice_taus,
        dens2d_qstar=dens2d_qstar,
        dens2d_stride_n1=dens2d_stride_n1,
        dens2d_pp_n1=dens2d_pp_n1,
        dens2d_temp_bayes=dens2d_temp,
        slice_qstar=slice_qstar,
        slice_stride_n1=slice_stride_n1,
        slice_pp_n1=slice_pp_n1,
        slice_two_stage=slice_ts,
    )
    print(
        f"[SAVED] posterior_predictive_seed10.npz | w_A(Q*)={np.sum(w_qstar[theta_grid[:,0]>math.log(3)]):.3f}, "
        f"STRIDE(N=1)={np.sum(w_stride_n1[theta_grid[:,0]>math.log(3)]):.3f}, PP-MCMC(N=1)={np.mean(pp_n1_draws[:,0]>math.log(3)):.4f}",
        flush=True,
    )


def task4_matched_kernel_timings() -> None:
    print("\n================ TASK 4: Warmup-Excluded Theophylline Runtime (Plot 5) ================", flush=True)
    # Time Bateman at full T=20,000 (fast: <1s/seed) and MM-ODE at T=2,000 (linearly scaled x10 to T=20k; lax.scan is strictly linear in T)
    n_repeats = 3
    records: List[Dict[str, Any]] = []

    for tier in ("bateman", "mm_ode"):
        T_TIME = 20_000 if tier == "bateman" else 2_000
        scale_to_20k = 20_000.0 / float(T_TIME)
        model_t, _, ref_t, pre_t = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        pc_t = build_theoph_diag_precond(model_t)
        df_ft = pd.read_csv(OUT_DIR / "fixed_T_log_crps_mmd.csv")
        sub_ft = df_ft[(df_ft["tier"] == tier) & (df_ft["score"] == "log")]

        for N in (1, 4, 16, 64):
            for disp_m, raw_m in [
                ("STRIDE (ULA)", "EFP-ULA"),
                ("MFLD", "WGF"),
                ("STRIDE (NRPT-GHMC)", "EFP-NRPT-GHMC"),
                ("PP-MCMC", "2026-HMC-MEADS"),
            ]:
                times = []
                if raw_m == "EFP-NRPT-GHMC":
                    tier_id = 0 if model_t.tier == "bateman" else 1
                    keys_b = make_theoph_seed_keys_pt(7000 + 1000 * tier_id + N, SEEDS_10)
                    cfg = TheophPTEFPConfig(
                        n_cold=N, n_rungs=4, n_iters=T_TIME, l_lf=5, n_inner=1,
                        gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
                        adapt_sigma=True, z_floor=1e-4, gain_c=2.0, gain_beta=1.0, gain_b=500.0,
                    )
                    fn = jax.jit(jax.vmap(make_theoph_pt_efp_single_fn(model_t, pc_t["d_blend"], cfg, checkpoints=(T_TIME,)), in_axes=0))
                    out0 = fn(keys_b); jax.block_until_ready(out0["log_z_bar_final"])
                    for _ in range(n_repeats):
                        t0 = time.perf_counter()
                        out = fn(keys_b); jax.block_until_ready(out["log_z_bar_final"])
                        times.append(scale_to_20k * (time.perf_counter() - t0) / float(len(SEEDS_10)))
                else:
                    tier_id = 0 if model_t.tier == "bateman" else 1
                    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(7000 + 1000 * tier_id + N, SEEDS_10, N, model_t)
                    if raw_m in ("WGF", "EFP-ULA"):
                        fn = get_batched_recursion_runner_theoph(model_t, N, T_TIME, kernel_type="ula", gain_type=("wgf" if raw_m == "WGF" else "efp"))
                        cargs = (th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev), jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0), jnp.float64(0.0), jnp.float64(LOG_ULA_H), jnp.float64(0.1))
                        out0 = fn(*cargs); jax.block_until_ready(out0["log_z_final"])
                        for _ in range(n_repeats):
                            t0 = time.perf_counter()
                            out = fn(*cargs); jax.block_until_ready(out["log_z_final"])
                            times.append(scale_to_20k * (time.perf_counter() - t0) / float(len(SEEDS_10)))
                    else:
                        fn = get_batched_mc2026_runner_theoph(model_t, N, T_TIME)
                        out0 = fn(th_b, kl_b); jax.block_until_ready(out0["theta_final"])
                        for _ in range(n_repeats):
                            t0 = time.perf_counter()
                            out = fn(th_b, kl_b); jax.block_until_ready(out["theta_final"])
                            times.append(scale_to_20k * (time.perf_counter() - t0) / float(len(SEEDS_10)))

                ft_key = "STRIDE" if disp_m == "STRIDE (NRPT-GHMC)" else ("STRIDE-ULA" if disp_m == "STRIDE (ULA)" else disp_m)
                sub_m = sub_ft[(sub_ft["method"] == ft_key) & (sub_ft["N"] == N)]
                v_med = float(sub_m["V_exact"].median()) if len(sub_m) > 0 else float("nan")
                v_mean = float(sub_m["V_exact"].mean()) if len(sub_m) > 0 else float("nan")
                rec = dict(
                    tier=tier, method=disp_m, raw_method=raw_m, N=N, T=20_000, T_measured=T_TIME,
                    wall_s_mean=float(np.mean(times)), wall_s_std=float(np.std(times)),
                    ms_per_iter=float(1000.0 * np.mean(times) / 20_000.0),
                    V_median=v_med, V_mean=v_mean,
                )
                records.append(rec)
                print(f"  [Timing {tier:6s} N={N:2d}] {disp_m:20s}: {rec['wall_s_mean']:.4f} ± {rec['wall_s_std']:.4f} s  (V_med={v_med:.2e})", flush=True)
            jax.clear_caches()
            gc.collect()

    out_payload = {
        "hardware": "NVIDIA GeForce RTX 4090 Laptop GPU (16 GB VRAM), IEEE float64 JAX (warmup-excluded)",
        "T": 20_000, "n_seeds_batched": len(SEEDS_10), "n_repeats": n_repeats,
        "records": records,
    }
    (RT_DIR / "theoph_timings.json").write_text(json.dumps(out_payload, indent=2))
    print(f"[SAVED] {RT_DIR / 'theoph_timings.json'}", flush=True)


def task5_loso_calibration_curve() -> None:
    print("\n================ TASK 5: 12-Fold LOSO Per-Subject NLL & Calibration Curve (Plot 6a) ================", flush=True)
    ds_full = get_theoph_dataset()
    _, _, ref_full, pre_full = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    loso_zstar = np.load(DATA_DIR / "ref_theoph_bateman_loso_zstar.npz")["fold_log_z_star"]  # (12, 110)

    theta_grid = np.asarray(pre_full["theta_grid"], dtype=np.float64)  # (M, 3)
    log_w = np.asarray(pre_full["log_w"], dtype=np.float64)            # (M,)
    log_pi = np.asarray(pre_full["log_prior"], dtype=np.float64)       # (M,)
    Phi_full = np.asarray(pre_full["Phi"], dtype=np.float64)           # (M, 120)
    sigma_obs = float(ds_full["sigma_obs"])
    th_nls_all = np.asarray(ds_full["theta_nls_bateman"], dtype=np.float64)  # (12, 3)
    ka_nls = np.exp(th_nls_all[:, 0])

    loso_seeds = (10, 11, 12, 13, 14)  # 5 seeds per fold for low-variance multi-seed LOSO
    methods_pit: Dict[str, List[np.ndarray]] = {
        "Exact Q*": [],
        "STRIDE (N=1)": [],
        "STRIDE (N=16)": [],
        "PP-MCMC (N=1)": [],
        "Two-Stage Gaussian": [],
    }
    per_subj_rows: List[Dict[str, Any]] = []

    for fold in range(12):
        ds_tr = make_loso_fold_dataset(ds_full, fold)
        model_f = TheophModel(ds_tr, tier="bateman", mode="pointwise")
        pc_f = build_theoph_diag_precond(model_f)
        lam_f = float(model_f.lam)  # sqrt(110)
        n_tr = int(model_f.n)       # 110

        obs_subj = np.asarray(ds_full["subject_idx"], dtype=np.int64)
        tr_mask = obs_subj != fold
        Phi_tr = Phi_full[:, tr_mask]  # (M, 110)

        t_s = np.asarray(ds_full["subject_time"][fold], dtype=np.float64)
        y_s = np.asarray(ds_full["subject_conc"][fold], dtype=np.float64)
        dose_s = float(ds_full["subject_dose"][fold])

        # Compute held-out log_phi and CDF on the quadrature grid in chunks
        M = theta_grid.shape[0]
        c_test = predict_bateman_grid_single_subject(theta_grid, t_s, dose_s)  # (M, 10)
        res_t = y_s[None, :] - c_test
        log_phi_te = -0.5 * math.log(2.0 * math.pi * sigma_obs**2) - 0.5 * (res_t / sigma_obs) ** 2
        cdf_te = ndtr(res_t / sigma_obs)

        def _score_weights(w: np.ndarray) -> tuple[float, np.ndarray]:
            log_w_q = np.log(np.maximum(w, 1e-300))
            log_pred = logsumexp(log_w_q[:, None] + log_phi_te, axis=0)  # (10,)
            F_y = cdf_te.T @ w  # (10,)
            return float(-np.mean(log_pred)), F_y

        def _tilt_w(log_z: np.ndarray) -> np.ndarray:
            eta = (lam_f / float(n_tr)) * np.exp(-log_z)
            lw = log_w + log_pi + Phi_tr @ eta
            lw -= logsumexp(lw)
            return np.exp(lw)

        # 1. Exact Q*
        w_qs = _tilt_w(loso_zstar[fold])
        nll_qs, pit_qs = _score_weights(w_qs)

        # 2. Exact Tempered Bayes (= PP-MCMC N=1 stationary target)
        log_Phi_tr = np.log(np.maximum(Phi_tr, 1e-300))
        lw_tb = log_w + log_pi + (lam_f / float(n_tr)) * np.sum(log_Phi_tr, axis=1)
        lw_tb -= logsumexp(lw_tb)
        w_tb = np.exp(lw_tb)
        nll_tb, pit_tb = _score_weights(w_tb)

        # 3. Two-Stage Gaussian (fitted on the 11 training subjects' NLS fits)
        th_tr_nls = np.asarray(ds_tr["theta_nls_bateman"], dtype=np.float64)
        mu_ts = np.mean(th_tr_nls, axis=0)
        cov_ts = np.cov(th_tr_nls.T, ddof=1)
        d_ts = theta_grid - mu_ts[None, :]
        lw_ts = log_w - 0.5 * np.sum((d_ts @ np.linalg.inv(cov_ts)) * d_ts, axis=1)
        lw_ts -= logsumexp(lw_ts)
        w_ts = np.exp(lw_ts)
        nll_ts, pit_ts = _score_weights(w_ts)

        # 4. STRIDE (NRPT-GHMC) N=1 and N=16 (5 seeds per fold)
        r_s1 = _run_nrpt_log_batch(model_f, pc_f["d_blend"], 1, 20_000, (20_000,), loso_seeds, gain_b=500.0)
        r_s16 = _run_nrpt_log_batch(model_f, pc_f["d_blend"], 16, 20_000, (20_000,), loso_seeds, gain_b=500.0)

        nlls_s1, pits_s1 = [], []
        for s_idx in range(len(loso_seeds)):
            n1, p1 = _score_weights(_tilt_w(r_s1["log_z_bar_final"][s_idx]))
            nlls_s1.append(n1); pits_s1.append(p1)
        nlls_s16, pits_s16 = [], []
        for s_idx in range(len(loso_seeds)):
            n16, p16 = _score_weights(_tilt_w(r_s16["log_z_bar_final"][s_idx]))
            nlls_s16.append(n16); pits_s16.append(p16)

        methods_pit["Exact Q*"].append(pit_qs)
        methods_pit["STRIDE (N=1)"].append(np.concatenate(pits_s1))
        methods_pit["STRIDE (N=16)"].append(np.concatenate(pits_s16))
        methods_pit["PP-MCMC (N=1)"].append(pit_tb)
        methods_pit["Two-Stage Gaussian"].append(pit_ts)

        for m_label, nll_m, nll_sd, pit_arr in [
            ("Exact Q*", nll_qs, 0.0, pit_qs),
            ("STRIDE (N=1)", float(np.mean(nlls_s1)), float(np.std(nlls_s1, ddof=1)), np.concatenate(pits_s1)),
            ("STRIDE (N=16)", float(np.mean(nlls_s16)), float(np.std(nlls_s16, ddof=1)), np.concatenate(pits_s16)),
            ("PP-MCMC (N=1)", nll_tb, 0.0, pit_tb),
            ("Two-Stage Gaussian", nll_ts, 0.0, pit_ts),
        ]:
            per_subj_rows.append(dict(
                fold=fold, subject_id=fold + 1, ka_nls=float(ka_nls[fold]),
                method=m_label, nll_mean=nll_m, nll_sd=nll_sd,
                cov_90=float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95))),
            ))
        print(
            f"  [LOSO fold={fold:2d} ka={ka_nls[fold]:.2f}] Q*={nll_qs:.3f} STRIDE(N=1)={np.mean(nlls_s1):.3f} "
            f"STRIDE(N=16)={np.mean(nlls_s16):.3f} PP-MCMC(N=1)={nll_tb:.3f}",
            flush=True,
        )

    df_subj = pd.DataFrame(per_subj_rows)
    df_subj.to_csv(OUT_DIR / "loso_per_subject.csv", index=False)

    alphas = np.linspace(0.10, 0.95, 18)
    cal_rows = []
    pit_save = {"alphas": alphas}
    for m_label, pit_list in methods_pit.items():
        all_pits = np.concatenate(pit_list)
        pit_save[m_label.replace(" ", "_").replace("*", "star")] = all_pits
        for a in alphas:
            lo = 0.5 * (1.0 - a)
            hi = 0.5 * (1.0 + a)
            cov = float(np.mean((all_pits >= lo) & (all_pits <= hi)))
            cal_rows.append(dict(method=m_label, alpha=float(a), empirical_coverage=cov))
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT_DIR / "loso_calibration_curve.csv", index=False)
    np.savez_compressed(OUT_DIR / "loso_pit_values.npz", **pit_save)
    print(f"[SAVED] loso_per_subject.csv, loso_calibration_curve.csv & loso_pit_values.npz", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="1,2,3,4,5")
    args = parser.parse_args()
    sel = {int(x.strip()) for x in args.tasks.split(",") if x.strip()}
    t_all = time.perf_counter()
    if 1 in sel:
        task1_fixed_budget_and_N64()
        jax.clear_caches(); gc.collect()
    if 2 in sel:
        task2_duality_gap_tightness()
        jax.clear_caches(); gc.collect()
    if 3 in sel:
        task3_posterior_predictive_bundle()
        jax.clear_caches(); gc.collect()
    if 4 in sel:
        task4_matched_kernel_timings()
        jax.clear_caches(); gc.collect()
    if 5 in sel:
        task5_loso_calibration_curve()
        jax.clear_caches(); gc.collect()
    update_manifest("datasets", "theoph_phase1_complete", {
        "fixed_budget": "results/paper_plots/theoph/fixed_budget_log_crps_mmd.csv",
        "duality_gap_tightness": "results/paper_plots/theoph/duality_gap_tightness.csv",
        "duality_gap_ratios": "results/paper_plots/theoph/duality_gap_tightness_ratios.json",
        "posterior_predictive": "results/paper_plots/theoph/posterior_predictive_seed10.npz",
        "loso_per_subject": "results/paper_plots/theoph/loso_per_subject.csv",
        "loso_calibration": "results/paper_plots/theoph/loso_calibration_curve.csv",
        "timings": "results/paper_plots/runtime/theoph_timings.json",
        "total_wall_s": float(time.perf_counter() - t_all),
    })
    print(f"\n[ALL THEOPH PHASE 1 COMPLETE in {(time.perf_counter() - t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
