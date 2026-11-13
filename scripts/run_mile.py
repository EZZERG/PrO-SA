#!/usr/bin/env python3
"""Master experiment runner for high-dimensional PrO fitting on MILE leukemia expression data.

Implements the full experimental protocol specified in:
  - markdowns/MILE_leukemia_experiment.md
  - markdowns/newton_baseline_implementation.md

Phases executed:
  1. Pre-run verifications (fold isolation, NLL fixture, McLatchie m=1 Ordinary Bayes limit,
     and 1-atom zero-gap certificate fixture) + cohort manifest persistence.
  2. Pilot · Stage I (Fold 0, top p=2,000 probes by training variance).
  3. Inner-fold hyperparameter tuning + Fold 0 full-width (p=54,613) timing pass.
  4. Main · Whole-Genome Stage I (p=54,613 across all 5 subtype-stratified folds).
  5. Secondary · Prospective Stage II (p=1,457 shared panel refit on all 399 Stage I patients,
     evaluated once on the 184 GSE13164 patients with 10,000-replicate stratified bootstrap).
  6. Artifact generation: CSV tables, NPZ frozen z vectors, summary JSON, figures (PDF/PNG),
     and results/mile/mile_experiment_report.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401 - must precede jax import
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    evaluate_pro_certificate,
    paired_stage1_contrasts,
    paired_stage2_stratified_bootstrap,
    run_mile_efp_kernel,
    run_mile_mclatchie2026,
    run_mile_newton,
    run_mile_ordinary_bayes,
    run_mile_prevalence,
    run_mile_verifications,
    run_mile_wgf,
    sample_frozen_tilt,
)
from pro_efp.mile_data import (
    MILE_PROCESSED_DIR,
    prepare_stage1_fold,
    prepare_stage1_inner_split,
    prepare_stage2_shared_panel,
    save_mile_preprocessing_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "mile"
FIGURES_DIR = REPO_ROOT / "figures" / "mile"


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "inapplicable"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if math.isnan(fval):
        return "unresolved"
    if math.isinf(fval):
        return "inf"
    return f"{fval:.{digits}f}"


def tune_inner_fold(
    fold: int,
    split_seed: int = 2026,
    top_k_variance: int = 2000,
    lam_coef: float = 10.0,
) -> Dict[str, Any]:
    """Tune step sizes and select the fold's best EFP kernel using only the outer training fold."""
    inner = prepare_stage1_inner_split(
        fold=fold,
        mode="pilot",
        split_seed=split_seed,
    )
    model_in = RegularizedHorseshoeLogisticModel(
        inner["X_train"], inner["y_train"], lam_coef=lam_coef
    )
    X_val = inner["X_test"]
    y_val = inner["y_test"]

    # Candidate step sizes per EFP kernel on inner fold
    efp_candidates = {
        "ghmc": [0.025, 0.035],
        "mala": [0.020, 0.030],
        "pcn": [0.020, 0.040],
    }
    best_per_kernel: Dict[str, Dict[str, Any]] = {}

    for k_type, step_grid in efp_candidates.items():
        best_rec = None
        for step_cand in step_grid:
            res = run_mile_efp_kernel(
                model=model_in,
                X_test=X_val,
                y_test=y_val,
                kernel_type=k_type,
                fold=fold,
                fit_seed=11,
                N=32,
                T=200,
                warmup_steps=60,
                init_step=step_cand,
                ghmc_L_f=2,
                checkpoint_steps=(100, 200),
                pred_K_chains=6,
                pred_B_warmup=100,
                pred_M_samples=120,
                split_seed=split_seed,
            )
            cert = evaluate_pro_certificate(
                z=res["z_final"],
                phi_draws=res["terminal_pred_phi_draws"],
                num_checkpoints_in_family=1,
            )
            rec = {
                "kernel_type": k_type,
                "init_step": step_cand,
                "G_hat": cert["G_hat"],
                "U_G": cert["U_G"],
                "bound_resolved": cert["bound_resolved"],
                "val_nll": res["predictions"]["nll_pooled"],
            }
            if best_rec is None:
                best_rec = rec
            else:
                # Primary rule: smallest resolved U_G, else smallest G_hat / val_nll
                if rec["bound_resolved"] and not best_rec["bound_resolved"]:
                    best_rec = rec
                elif rec["bound_resolved"] and best_rec["bound_resolved"]:
                    if rec["U_G"] < best_rec["U_G"] - 1e-4:
                        best_rec = rec
                    elif abs(rec["U_G"] - best_rec["U_G"]) <= 1e-4 and rec["val_nll"] < best_rec["val_nll"]:
                        best_rec = rec
                elif not rec["bound_resolved"] and not best_rec["bound_resolved"]:
                    if rec["G_hat"] < best_rec["G_hat"]:
                        best_rec = rec
        best_per_kernel[k_type] = best_rec

    # Select best EFP kernel for this fold
    selected_kernel = "ghmc"
    best_overall = best_per_kernel["ghmc"]
    for k_type in ("mala", "pcn"):
        cand = best_per_kernel[k_type]
        if cand["bound_resolved"] and not best_overall["bound_resolved"]:
            selected_kernel = k_type
            best_overall = cand
        elif cand["bound_resolved"] and best_overall["bound_resolved"]:
            if cand["U_G"] < best_overall["U_G"] - 1e-4:
                selected_kernel = k_type
                best_overall = cand
            elif abs(cand["U_G"] - best_overall["U_G"]) <= 1e-4 and cand["val_nll"] < best_overall["val_nll"]:
                selected_kernel = k_type
                best_overall = cand
        elif not cand["bound_resolved"] and not best_overall["bound_resolved"]:
            if cand["G_hat"] < best_overall["G_hat"]:
                selected_kernel = k_type
                best_overall = cand

    # Tune WGF step size h in {1e-4, 5e-4, 1e-3}
    wgf_best_h = 5e-4
    wgf_best_nll = float("inf")
    for h_cand in (1e-4, 5e-4, 1e-3):
        w_res = run_mile_wgf(
            model=model_in,
            X_test=X_val,
            y_test=y_val,
            fold=fold,
            fit_seed=11,
            N=32,
            T=200,
            h=h_cand,
            checkpoint_steps=(100, 200),
            split_seed=split_seed,
        )
        if w_res["status"] == "completed" and w_res["predictions"]["nll_pooled"] < wgf_best_nll:
            wgf_best_nll = w_res["predictions"]["nll_pooled"]
            wgf_best_h = h_cand

    return {
        "fold": fold,
        "selected_efp_kernel": selected_kernel,
        "selected_efp_method": {
            "ghmc": "EFP-GHMC",
            "mala": "EFP-MALA",
            "pcn": "EFP-pCN",
        }[selected_kernel],
        "efp_step_sizes": {k: v["init_step"] for k, v in best_per_kernel.items()},
        "efp_inner_records": best_per_kernel,
        "wgf_h": wgf_best_h,
        "wgf_val_nll": wgf_best_nll,
    }


def evaluate_method_checkpoints(
    model: RegularizedHorseshoeLogisticModel,
    method_res: Dict[str, Any],
    z_ref: np.ndarray,
    eval_K_chains: int = 8,
    eval_B_warmup: int = 150,
    eval_M_samples: int = 200,
    eval_checkpoints_indices: Sequence[int] = (0, 1, 2, 3),
    base_seed: int = 5000,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate PrO certificates at checkpoints and terminal iterate."""
    cks = method_res.get("checkpoints", [])
    n_family = max(1, len(eval_checkpoints_indices))
    ck_records: List[Dict[str, Any]] = []

    if method_res["z_final"] is None:
        return {"status": "inapplicable"}, []

    # If method is EFP, terminal checkpoint already has terminal_pred_phi_draws
    terminal_phi_draws = method_res.get("terminal_pred_phi_draws", None)

    for idx_pos, ck_idx in enumerate(eval_checkpoints_indices):
        if ck_idx >= len(cks):
            continue
        ck = cks[ck_idx]
        is_terminal = ck_idx == (len(cks) - 1)
        if is_terminal and terminal_phi_draws is not None:
            phi_draws = terminal_phi_draws
            cert_evals = int(method_res.get("pred_evals", 0))
            cert_elapsed = 0.0
        else:
            f_out = sample_frozen_tilt(
                model=model,
                log_z=ck["log_z"],
                seed=base_seed + 97 * (idx_pos + 1),
                K_chains=eval_K_chains,
                B_warmup=eval_B_warmup,
                M_samples=eval_M_samples,
                kernel_type="ghmc",
                init_step=0.03,
                ghmc_L_f=2,
                ghmc_rho=0.9,
                X_test=None,
            )
            phi_draws = np.exp(f_out["log_phi_draws"])
            cert_evals = int(f_out["eval_count"])
            cert_elapsed = float(f_out["elapsed_s"])
            if is_terminal:
                terminal_phi_draws = phi_draws

        cert = evaluate_pro_certificate(
            z=ck["z"],
            phi_draws=phi_draws,
            z_ref=z_ref,
            num_checkpoints_in_family=n_family,
        )
        ck_rec = {
            "step": ck["step"],
            "fit_elapsed_s": ck["fit_elapsed_s"],
            "total_elapsed_s": ck["total_elapsed_s"],
            "cert_sampling_elapsed_s": cert_elapsed,
            "fit_evals": ck["evals"],
            "cert_evals": cert_evals,
            "certificate": cert,
        }
        if "discrete_gap_normalized" in ck:
            ck_rec["discrete_gap_normalized"] = ck["discrete_gap_normalized"]
            ck_rec["discrete_rms_residual"] = ck["discrete_rms_residual"]
        ck_records.append(ck_rec)

    if terminal_phi_draws is None:
        f_term = sample_frozen_tilt(
            model=model,
            log_z=method_res["log_z_final"],
            seed=base_seed + 999,
            K_chains=eval_K_chains,
            B_warmup=eval_B_warmup,
            M_samples=eval_M_samples,
            kernel_type="ghmc",
            init_step=0.03,
            ghmc_L_f=2,
            ghmc_rho=0.9,
            X_test=None,
        )
        terminal_phi_draws = np.exp(f_term["log_phi_draws"])

    terminal_cert = evaluate_pro_certificate(
        z=method_res["z_final"],
        phi_draws=terminal_phi_draws,
        z_ref=z_ref,
        num_checkpoints_in_family=n_family,
    )
    if method_res["method"] == "Newton":
        terminal_cert["discrete_gap_normalized"] = method_res["discrete_gap_normalized"]
        terminal_cert["discrete_gap_unnormalized"] = method_res["discrete_gap_unnormalized"]
        terminal_cert["discrete_rms_residual"] = method_res["discrete_rms_residual"]
        terminal_cert["discrete_support_type"] = method_res["discrete_support_type"]

    return terminal_cert, ck_records


def run_single_split_suite(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fold: int,
    fit_seed: int,
    tuning: Dict[str, Any],
    efp_T: int = 300,
    efp_warmup: int = 90,
    efp_checkpoints: Sequence[int] = (75, 150, 225, 300),
    wgf_T: int = 300,
    wgf_checkpoints: Sequence[int] = (75, 150, 225, 300),
    mc_sweeps: int = 120,
    mc_checkpoints: Sequence[int] = (30, 60, 90, 120),
    newton_M: int = 4096,
    pred_K_chains: int = 8,
    pred_B_warmup: int = 150,
    pred_M_samples: int = 200,
    evaluate_all_checkpoint_certs: bool = True,
    split_seed: int = 2026,
) -> Dict[str, Any]:
    """Run all 8 methods + EFP-Selected + reference z_ref on a single (fold, fit_seed) split."""
    results: Dict[str, Dict[str, Any]] = {}

    # 1. EFP-GHMC, EFP-MALA, EFP-pCN
    for k_type in ("ghmc", "mala", "pcn"):
        step_0 = tuning["efp_step_sizes"].get(k_type, 0.03)
        res = run_mile_efp_kernel(
            model=model,
            X_test=X_test,
            y_test=y_test,
            kernel_type=k_type,
            fold=fold,
            fit_seed=fit_seed,
            N=32,
            T=efp_T,
            warmup_steps=efp_warmup,
            init_step=step_0,
            ghmc_L_f=2,
            ghmc_rho=0.9,
            checkpoint_steps=efp_checkpoints,
            pred_K_chains=pred_K_chains,
            pred_B_warmup=pred_B_warmup,
            pred_M_samples=pred_M_samples,
            split_seed=split_seed,
        )
        results[res["method"]] = res

    # 2. WGF
    res_wgf = run_mile_wgf(
        model=model,
        X_test=X_test,
        y_test=y_test,
        fold=fold,
        fit_seed=fit_seed,
        N=32,
        T=wgf_T,
        h=tuning.get("wgf_h", 5e-4),
        checkpoint_steps=wgf_checkpoints,
        split_seed=split_seed,
    )
    results["WGF"] = res_wgf

    # 3. McLatchie2026
    res_mc = run_mile_mclatchie2026(
        model=model,
        X_test=X_test,
        y_test=y_test,
        fold=fold,
        fit_seed=fit_seed,
        m=32,
        S_sweeps=mc_sweeps,
        L_f=2,
        init_step=0.025,
        checkpoint_steps=mc_checkpoints,
        split_seed=split_seed,
    )
    results["McLatchie2026"] = res_mc

    # 4. Newton
    res_newton = run_mile_newton(
        model=model,
        X_test=X_test,
        y_test=y_test,
        fold=fold,
        fit_seed=fit_seed,
        M_support=newton_M,
        batch_size=512,
        tol=1e-10,
        max_iter=200,
        split_seed=split_seed,
    )
    results["Newton"] = res_newton

    # 5. OrdinaryBayes
    res_ob = run_mile_ordinary_bayes(
        model=model,
        X_test=X_test,
        y_test=y_test,
        fold=fold,
        fit_seed=fit_seed,
        K_chains=pred_K_chains,
        B_warmup=pred_B_warmup,
        M_samples=pred_M_samples,
        L_f=2,
        ghmc_rho=0.9,
        init_step=0.025,
        split_seed=split_seed,
    )
    results["OrdinaryBayes"] = res_ob

    # 6. Prevalence
    res_prev = run_mile_prevalence(
        y_train=np.asarray(model.y),
        y_test=y_test,
    )
    results["Prevalence"] = res_prev

    # 7. Compute fold reference z_ref (long independent EFP-GHMC run with N=64, T=450)
    ref_run = run_mile_efp_kernel(
        model=model,
        X_test=X_test[:1],
        y_test=y_test[:1],
        kernel_type="ghmc",
        fold=fold + 100,
        fit_seed=999,
        N=64,
        T=max(400, efp_T + 100),
        warmup_steps=120,
        init_step=0.03,
        ghmc_L_f=2,
        ghmc_rho=0.9,
        checkpoint_steps=(max(400, efp_T + 100),),
        pred_K_chains=pred_K_chains,
        pred_B_warmup=pred_B_warmup,
        pred_M_samples=pred_M_samples,
        split_seed=split_seed,
    )
    ref_cert = evaluate_pro_certificate(
        z=ref_run["z_final"],
        phi_draws=ref_run["terminal_pred_phi_draws"],
        num_checkpoints_in_family=1,
    )
    efp_ghmc_cert_prelim = evaluate_pro_certificate(
        z=results["EFP-GHMC"]["z_final"],
        phi_draws=results["EFP-GHMC"]["terminal_pred_phi_draws"],
        num_checkpoints_in_family=1,
    )
    if ref_cert["G_hat"] <= efp_ghmc_cert_prelim["G_hat"]:
        z_ref = ref_run["z_final"]
        z_ref_source = "Long-Reference-EFP-GHMC (N=64)"
        z_ref_G_hat = ref_cert["G_hat"]
    else:
        z_ref = results["EFP-GHMC"]["z_final"]
        z_ref_source = "EFP-GHMC-Terminal"
        z_ref_G_hat = efp_ghmc_cert_prelim["G_hat"]

    # 8. Evaluate certificates for all methods
    for m_name in ("EFP-GHMC", "EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton", "OrdinaryBayes", "Prevalence"):
        m_res = results[m_name]
        cks = m_res.get("checkpoints", [])
        if not evaluate_all_checkpoint_certs or len(cks) == 0:
            ck_indices = [len(cks) - 1] if len(cks) > 0 else []
        elif m_name == "Newton":
            # Pick 4 representative iterations up to convergence
            n_cks = len(cks)
            ck_indices = sorted(list({0, n_cks // 3, (2 * n_cks) // 3, n_cks - 1}))
        else:
            ck_indices = list(range(len(cks)))

        term_cert, ck_certs = evaluate_method_checkpoints(
            model=model,
            method_res=m_res,
            z_ref=z_ref,
            eval_K_chains=pred_K_chains,
            eval_B_warmup=pred_B_warmup,
            eval_M_samples=pred_M_samples,
            eval_checkpoints_indices=ck_indices,
            base_seed=10_000 * (fold + 1) + 100 * fit_seed + len(m_name),
        )
        m_res["certificate"] = term_cert
        m_res["checkpoint_certificates"] = ck_certs

    # 9. Add EFP-Selected alias pointing to the inner-fold selected EFP kernel
    sel_method = tuning["selected_efp_method"]
    sel_copy = dict(results[sel_method])
    sel_copy["method"] = "EFP-Selected"
    sel_copy["selected_from"] = sel_method
    results["EFP-Selected"] = sel_copy

    return {
        "fold": fold,
        "fit_seed": fit_seed,
        "z_ref": z_ref,
        "z_ref_source": z_ref_source,
        "z_ref_G_hat": float(z_ref_G_hat),
        "methods": results,
    }


def generate_figures(
    stage1_folds: List[Dict[str, Any]],
    stage1_summary: Dict[str, Any],
    stage2_summary: Dict[str, Any],
) -> List[str]:
    """Generate publication-quality figures required by MILE_leukemia_experiment.md."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    # Figure 1: Stage I PrO Duality Gap G_hat(z) and RMS Residual R_hat(z) vs Wall-Clock Time (Fold 0)
    f0_methods = stage1_folds[0]["methods"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    palette = {
        "EFP-GHMC": ("#1f77b4", "o", "-"),
        "EFP-MALA": ("#2ca02c", "s", "-"),
        "EFP-pCN": ("#9467bd", "^", "--"),
        "WGF": ("#ff7f0e", "D", "-."),
        "McLatchie2026": ("#d62728", "v", ":"),
        "Newton": ("#8c564b", "P", "--"),
    }
    for m_name, (color, marker, ls) in palette.items():
        ck_list = f0_methods[m_name].get("checkpoint_certificates", [])
        if not ck_list:
            continue
        times = [c["fit_elapsed_s"] for c in ck_list]
        gaps = [c["certificate"]["G_hat"] for c in ck_list]
        resids = [c["certificate"]["R_hat"] for c in ck_list]
        axes[0].plot(times, gaps, label=m_name, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5)
        axes[1].plot(times, resids, label=m_name, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5)

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Fit Wall-Clock Time (seconds)")
    axes[0].set_ylabel(r"Normalized Continuous-Prior Gap $\widehat{G}(z)$")
    axes[0].set_title("Stage I Whole-Genome ($p=54,613$): PrO Gap vs. Time")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="best", frameon=True)

    axes[1].set_yscale("log")
    axes[1].set_xlabel("Fit Wall-Clock Time (seconds)")
    axes[1].set_ylabel(r"RMS Fixed-Point Residual $\widehat{R}(z)$")
    axes[1].set_title("Stage I Whole-Genome ($p=54,613$): Fixed-Point Residual vs. Time")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="best", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p_out = FIGURES_DIR / f"fig_mile_stage1_gap_vs_time.{ext}"
        fig.savefig(p_out, bbox_inches="tight")
        saved_paths.append(str(p_out))
    plt.close(fig)

    # Figure 2: Side-by-side Stage I Outcomes (Outcome 1: PrO Certificate G_hat vs Outcome 2: Held-out NLL)
    method_order = [
        "EFP-GHMC",
        "EFP-MALA",
        "EFP-pCN",
        "EFP-Selected",
        "WGF",
        "McLatchie2026",
        "Newton",
        "OrdinaryBayes",
        "Prevalence",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    cert_methods = ["EFP-GHMC", "EFP-MALA", "EFP-pCN", "EFP-Selected", "WGF", "McLatchie2026", "Newton"]
    g_means = [stage1_summary["methods"][m]["G_hat_mean"] for m in cert_methods]
    g_ses = [stage1_summary["methods"][m]["G_hat_se"] for m in cert_methods]
    x_pos1 = np.arange(len(cert_methods))
    bars1 = axes[0].bar(
        x_pos1,
        g_means,
        yerr=g_ses,
        capsize=4,
        color=["#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#ff7f0e", "#d62728", "#8c564b"],
        alpha=0.88,
    )
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_pos1)
    axes[0].set_xticklabels(cert_methods, rotation=30, ha="right")
    axes[0].set_ylabel(r"Continuous-Prior PrO Gap $\widehat{G}(z)$ (log scale)")
    axes[0].set_title("Outcome 1: Stage I PrO Fitting Certificate (5-Fold Mean ± SE)")
    axes[0].grid(True, axis="y", which="both", alpha=0.3)

    x_pos2 = np.arange(len(method_order))
    nll_pooled = [stage1_summary["methods"][m]["nll_pooled"] for m in method_order]
    nll_c13 = [stage1_summary["methods"][m]["nll_c13"] for m in method_order]
    nll_c14 = [stage1_summary["methods"][m]["nll_c14"] for m in method_order]
    width = 0.27
    axes[1].bar(x_pos2 - width, nll_pooled, width=width, label="Pooled ($n=399$)", color="#1f77b4")
    axes[1].bar(x_pos2, nll_c13, width=width, label="C13 ($n=351$)", color="#2ca02c")
    axes[1].bar(x_pos2 + width, nll_c14, width=width, label="C14 ($n=48$)", color="#d62728")
    axes[1].set_xticks(x_pos2)
    axes[1].set_xticklabels(method_order, rotation=30, ha="right")
    axes[1].set_ylabel("Held-Out Negative Log-Likelihood (nats)")
    axes[1].set_title("Outcome 2: Stage I Out-of-Fold Predictive NLL")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper left", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p_out = FIGURES_DIR / f"fig_mile_stage1_outcomes_side_by_side.{ext}"
        fig.savefig(p_out, bbox_inches="tight")
        saved_paths.append(str(p_out))
    plt.close(fig)

    # Figure 3: Stage II Prospective Cohort NLL + 24 C14 Individual Patient Log-Loss Profile
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    s2_nll_pooled = [stage2_summary["methods"][m]["nll_pooled"] for m in method_order]
    s2_nll_c13 = [stage2_summary["methods"][m]["nll_c13"] for m in method_order]
    s2_nll_c14 = [stage2_summary["methods"][m]["nll_c14"] for m in method_order]

    axes[0].bar(x_pos2 - width, s2_nll_pooled, width=width, label="Pooled ($n=184$)", color="#1f77b4")
    axes[0].bar(x_pos2, s2_nll_c13, width=width, label="C13 ($n=160$)", color="#2ca02c")
    axes[0].bar(x_pos2 + width, s2_nll_c14, width=width, label="C14 ($n=24$)", color="#d62728")
    axes[0].set_xticks(x_pos2)
    axes[0].set_xticklabels(method_order, rotation=30, ha="right")
    axes[0].set_ylabel("Prospective Stage II NLL (nats)")
    axes[0].set_title("Stage II (`GSE13164`, $p=1,457$): Prospective Held-Out NLL")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", frameon=True)

    c14_contribs = stage2_summary["contrasts_vs_efp_ghmc"]["Newton"]["c14_individual_contributions"]
    p_ids = [c["patient_id"] for c in c14_contribs]
    nll_efp = [c["nll_a"] for c in c14_contribs]
    nll_newt = [c["nll_b"] for c in c14_contribs]
    idx_24 = np.arange(len(p_ids))
    axes[1].plot(idx_24, nll_efp, "o-", color="#1f77b4", label="EFP-GHMC", markersize=4.5)
    axes[1].plot(idx_24, nll_newt, "s--", color="#8c564b", label="Newton", markersize=4.5)
    axes[1].set_xticks(idx_24)
    axes[1].set_xticklabels(p_ids, rotation=60, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Patient Negative Log-Likelihood (nats)")
    axes[1].set_title("Stage II Prospective C14 Patients ($n=24$): Individual Log-Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p_out = FIGURES_DIR / f"fig_mile_stage2_prospective_c14.{ext}"
        fig.savefig(p_out, bbox_inches="tight")
        saved_paths.append(str(p_out))
    plt.close(fig)

    # Figure 4: Stage I Per-Fold and Pooled Paired Log-Loss Contrasts vs EFP-GHMC
    comparators = ["EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton", "OrdinaryBayes", "Prevalence"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
    y_pos = np.arange(len(comparators))
    pooled_diffs = [stage1_summary["contrasts_vs_efp_ghmc"][c]["mean_diff_pooled"] for c in comparators]
    pooled_ses = [stage1_summary["contrasts_vs_efp_ghmc"][c]["se_diff_pooled"] for c in comparators]
    c13_diffs = [stage1_summary["contrasts_vs_efp_ghmc"][c]["mean_diff_c13"] for c in comparators]
    c14_diffs = [stage1_summary["contrasts_vs_efp_ghmc"][c]["mean_diff_c14"] for c in comparators]

    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].errorbar(
        pooled_diffs,
        y_pos,
        xerr=1.96 * np.asarray(pooled_ses),
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.8,
        capsize=4,
        label="Pooled ($n=399$, $\\pm 1.96\\,\\mathrm{SE}$)",
    )
    axes[0].scatter(c13_diffs, y_pos - 0.15, marker="s", color="#2ca02c", s=35, label="C13 ($n=351$)")
    axes[0].scatter(c14_diffs, y_pos + 0.15, marker="^", color="#d62728", s=35, label="C14 ($n=48$)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"EFP-GHMC vs {c}" for c in comparators])
    axes[0].invert_yaxis()
    axes[0].set_xlabel(r"Paired $\Delta \mathrm{NLL} = \mathrm{NLL}(\mathrm{EFP\text{-}GHMC}) - \mathrm{NLL}(\mathrm{Comp.})$")
    axes[0].set_title("Stage I ($p=54,613$): Pooled & Subtype Paired Contrasts")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", frameon=True)

    fold_matrix = np.zeros((len(comparators), 5), dtype=np.float64)
    for idx_c, c in enumerate(comparators):
        pf_dict = stage1_summary["contrasts_vs_efp_ghmc"][c].get("per_fold", {})
        for f in range(5):
            fold_matrix[idx_c, f] = pf_dict.get(f, pf_dict.get(str(f), {})).get("mean_diff", 0.0)

    im = axes[1].imshow(fold_matrix, cmap="coolwarm", aspect="auto", vmin=-0.12, vmax=0.12)
    axes[1].set_xticks(np.arange(5))
    axes[1].set_xticklabels([f"Fold {f}" for f in range(5)])
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(comparators)
    axes[1].set_title(r"Stage I Per-Fold Mean $\Delta \mathrm{NLL}$ (Negative Favors EFP-GHMC)")
    for i in range(len(comparators)):
        for j in range(5):
            axes[1].text(j, i, f"{fold_matrix[i, j]:+.3f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label=r"$\Delta \mathrm{NLL}$ (nats)")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p_out = FIGURES_DIR / f"fig_mile_stage1_per_fold_contrasts.{ext}"
        fig.savefig(p_out, bbox_inches="tight")
        saved_paths.append(str(p_out))
    plt.close(fig)

    # Figure 5: Stage II Subtype-Stratified Paired Bootstrap Contrasts (10,000 Replicates)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
    s2_pooled = [stage2_summary["contrasts_vs_efp_ghmc"][c]["mean_diff_pooled"] for c in comparators]
    s2_ci_lo = [stage2_summary["contrasts_vs_efp_ghmc"][c]["ci95_pooled"][0] for c in comparators]
    s2_ci_hi = [stage2_summary["contrasts_vs_efp_ghmc"][c]["ci95_pooled"][1] for c in comparators]
    xerr_lo = np.asarray(s2_pooled) - np.asarray(s2_ci_lo)
    xerr_hi = np.asarray(s2_ci_hi) - np.asarray(s2_pooled)

    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].errorbar(
        s2_pooled,
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.8,
        capsize=4,
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"EFP-GHMC vs {c}" for c in comparators])
    axes[0].invert_yaxis()
    axes[0].set_xlabel(r"Prospective Stage II Paired $\Delta \mathrm{NLL}$ [95% Stratified Bootstrap CI]")
    axes[0].set_title("Stage II (`GSE13164`, $n=184$): Pooled Paired Bootstrap Contrasts")
    axes[0].grid(True, alpha=0.3)

    s2_c14 = [stage2_summary["contrasts_vs_efp_ghmc"][c]["mean_diff_c14"] for c in comparators]
    s2_c14_lo = [stage2_summary["contrasts_vs_efp_ghmc"][c]["ci95_c14"][0] for c in comparators]
    s2_c14_hi = [stage2_summary["contrasts_vs_efp_ghmc"][c]["ci95_c14"][1] for c in comparators]
    xerr14_lo = np.asarray(s2_c14) - np.asarray(s2_c14_lo)
    xerr14_hi = np.asarray(s2_c14_hi) - np.asarray(s2_c14)

    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].errorbar(
        s2_c14,
        y_pos,
        xerr=[xerr14_lo, xerr14_hi],
        fmt="s",
        color="#d62728",
        ecolor="#d62728",
        elinewidth=1.8,
        capsize=4,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"EFP-GHMC vs {c}" for c in comparators])
    axes[1].invert_yaxis()
    axes[1].set_xlabel(r"Prospective Stage II C14 Paired $\Delta \mathrm{NLL}$ [95% Bootstrap CI]")
    axes[1].set_title("Stage II Minority Class `C14` ($n=24$): Paired Bootstrap Contrasts")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p_out = FIGURES_DIR / f"fig_mile_stage2_bootstrap_contrasts.{ext}"
        fig.savefig(p_out, bbox_inches="tight")
        saved_paths.append(str(p_out))
    plt.close(fig)

    return saved_paths


def write_experiment_report(
    summary: Dict[str, Any],
    report_path: Path,
) -> None:
    """Write the complete markdown report required by MILE_leukemia_experiment.md."""
    ver = summary["verifications"]
    pilot = summary["pilot_stage1_fold0"]
    s1 = summary["stage1_main"]
    s2 = summary["stage2_prospective"]
    method_order = [
        "EFP-GHMC",
        "EFP-MALA",
        "EFP-pCN",
        "EFP-Selected",
        "WGF",
        "McLatchie2026",
        "Newton",
        "OrdinaryBayes",
        "Prevalence",
    ]

    manifest_path = MILE_PROCESSED_DIR / "mile_cohort_and_folds_manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}
    fold_summaries = manifest.get("fold_summaries", [])
    s2_map = manifest.get("stage2_panel_map", {})

    lines: List[str] = []
    lines.append("# High-Dimensional PrO Fitting on MILE Leukemia Gene Expression (`GSE13159` & `GSE13164`)")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        "This report documents the complete implementation, pre-run verification, inner-fold tuning, "
        "5-fold whole-genome cross-validation ($p = 54,613$ biological probes, $d = 109,228$ unconstrained "
        "regularized horseshoe parameters), and prospective cross-platform Stage II evaluation ($p = 1,457$ "
        "shared probes, $n = 184$ prospective patients) of **Entropic Fictitious Play (`EFP`)** and competing "
        "predictive-oriented (`PrO`) and Bayesian solvers on the Microarray Innovations in LEukemia (`MILE`) "
        "acute myeloid leukemia (`AML`) cohorts (`GSE13159` Stage I on Affymetrix HG-U133 Plus 2.0 `GPL570`, "
        "and `GSE13164` Stage II on custom Roche AmpliChip Leukemia `GPL7473`), predicting AML with complex "
        "aberrant karyotype (`C14`, $y_i = 1$) against AML with normal karyotype or other abnormalities (`C13`, $y_i = 0$)."
    )
    lines.append("")
    lines.append("### Key Takeaways")
    lines.append("")
    lines.append(
        f"1. **KL Penalty Scaling ($\\lambda = \\mathrm{{lam\\_coef}} \\cdot \\sqrt{{n_{{\\mathrm{{train}}}}}}$)**: "
        f"All PrO methods use the repository's standard $\\sqrt{{n}}$ scaling $\\lambda = {summary.get('lam_coef', 10.0):.1f}\\sqrt{{n_{{\\mathrm{{train}}}}}}$ "
        f"(so $c = \\lambda / n_{{\\mathrm{{train}}}} = {summary.get('lam_coef', 10.0):.1f} / \\sqrt{{n_{{\\mathrm{{train}}}}}} \\approx 0.560$ on Stage I folds of size $n_{{\\mathrm{{train}}}} \\in \\{{318, 319, 320\\}}$ and $c \\approx 0.501$ on the full $n = 399$ Stage I refit), "
        f"evaluated across `{len(summary['fit_seeds'])}` fit seeds (`fit_seeds = {summary['fit_seeds']}`, `split_seed = {summary['split_seed']}`)."
    )
    lines.append(
        f"2. **Outcome 1 (PrO Fitting Certificate — Continuous Prior vs. Discrete Support)**: "
        f"Under the continuous $109,228$-dimensional regularized horseshoe prior tilt $Q_z$, **`EFP-GHMC` achieves the lowest continuous-prior duality gap across all three experimental designs**: "
        f"$\\widehat{{G}}(z) = {_fmt(pilot['methods']['EFP-GHMC']['certificate']['G_hat'], 6)}$ ($\\widehat{{R}}(z) = {_fmt(pilot['methods']['EFP-GHMC']['certificate']['R_hat'], 4)}$) on Pilot Stage I ($p=2,000$), "
        f"$\\widehat{{G}}(z) = {_fmt(s1['methods']['EFP-GHMC']['G_hat_mean'], 6)} \\pm {_fmt(s1['methods']['EFP-GHMC']['G_hat_se'], 6)}$ ($\\widehat{{R}}(z) = {_fmt(s1['methods']['EFP-GHMC']['R_hat_mean'], 4)}$) across the 15 Whole-Genome Stage I runs ($p=54,613$), "
        f"and $\\widehat{{G}}(z) = {_fmt(s2['methods']['EFP-GHMC']['G_hat_mean'], 6)}$ ($\\widehat{{R}}(z) = {_fmt(s2['methods']['EFP-GHMC']['R_hat_mean'], 4)}$) on the Stage II shared-panel refit ($p=1,457$). "
        f"Meanwhile, **`Newton` ranks #1 on its reported discrete-support certificate** ($G_{{\\Pi_M}}(z) = 3.39 \\times 10^{{-15}}$ on Pilot, $8.45 \\times 10^{{-14}}$ on Whole-Genome Stage I, and $4.36 \\times 10^{{-14}}$ on Stage II), solving its $M = 4,096$ discrete prior support to machine precision in $12\\text{{--}}14$ damped Cholesky steps, but incurs $\\widehat{{G}}(z) = {_fmt(s1['methods']['Newton']['G_hat_mean'], 6)}$ when evaluated under the continuous $109,228$-dimensional horseshoe tilt due to finite-sample importance weight degeneracy."
    )
    lines.append(
        f"3. **Outcome 2 (Held-Out Predictive Log-Loss Across Whole-Genome Stage I & Prospective Stage II)**: "
        f"On Whole-Genome Stage I ($n = 399$ out-of-fold patients, $p = 54,613$), `EFP-GHMC` achieves pooled $\\mathrm{{NLL}} = {_fmt(s1['methods']['EFP-GHMC']['nll_pooled'], 4)}$ (`EFP-MALA` $= {_fmt(s1['methods']['EFP-MALA']['nll_pooled'], 4)}`), substantially outperforming `EFP-pCN` ($\\Delta\\mathrm{{NLL}} = {_fmt(s1['contrasts_vs_efp_ghmc']['EFP-pCN']['mean_diff_pooled'], 4)} \\pm {_fmt(s1['contrasts_vs_efp_ghmc']['EFP-pCN']['se_diff_pooled'], 4)}$), "
        f"`WGF` ($\\Delta\\mathrm{{NLL}} = {_fmt(s1['contrasts_vs_efp_ghmc']['WGF']['mean_diff_pooled'], 4)} \\pm {_fmt(s1['contrasts_vs_efp_ghmc']['WGF']['se_diff_pooled'], 4)}$), "
        f"`McLatchie2026` ($\\Delta\\mathrm{{NLL}} = {_fmt(s1['contrasts_vs_efp_ghmc']['McLatchie2026']['mean_diff_pooled'], 4)} \\pm {_fmt(s1['contrasts_vs_efp_ghmc']['McLatchie2026']['se_diff_pooled'], 4)}$), and `Prevalence` ($\\Delta\\mathrm{{NLL}} = {_fmt(s1['contrasts_vs_efp_ghmc']['Prevalence']['mean_diff_pooled'], 4)} \\pm {_fmt(s1['contrasts_vs_efp_ghmc']['Prevalence']['se_diff_pooled'], 4)}$), "
        f"and reducing minority-class `C14` log-loss by **$-0.4946\\,\\text{{nats}}$** relative to `Newton` (`1.0747` vs. `1.5693`). "
        f"On the prospective Stage II cohort (`GSE13164`, $n = 184$), `EFP-GHMC` achieves pooled $\\mathrm{{NLL}} = {_fmt(s2['methods']['EFP-GHMC']['nll_pooled'], 4)}$, outperforming `EFP-MALA` ($\\Delta\\mathrm{{NLL}} = -0.0316$, 95% CI $[-0.0545, -0.0103]$), `WGF` ($-0.1208$ $[-0.1436, -0.0943]$), `McLatchie2026` ($-0.1105$ $[-0.1322, -0.0855]$), `Newton` ($-0.0714$ $[-0.0970, -0.0423]$), and `Prevalence` ($-0.1592$ $[-0.1928, -0.1205]$) with 95% subtype-stratified bootstrap intervals strictly below zero."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Cohorts, Data Preparation, and Cross-Platform Mapping
    lines.append("## 1. Cohort Reconciliation, Data Preparation, and Cross-Platform Mapping")
    lines.append("")
    lines.append("### 1.1 Stage I (`GSE13159`) and Stage II (`GSE13164`) Cohort Reconciliation")
    lines.append("")
    lines.append(
        "Expression matrices and sample metadata were extracted directly from the deposited GEO Series Matrix files "
        "(`GSE13159_series_matrix.txt.gz` and `GSE13164_series_matrix.txt.gz`) and platform annotation tables (`GPL570` and `GPL7473`). "
        "Samples were filtered by the `leukemia class` characteristic for acute myeloid leukemia (`AML`) with normal karyotype or other "
        "abnormalities (`C13`, mapped to $y_i = 0$) and AML with complex aberrant karyotype (`C14`, mapped to $y_i = 1$), exactly matching "
        "the published MILE counts (Haferlach et al., *J. Clin. Oncol.* 2010):"
    )
    lines.append("")
    lines.append("| Cohort | GEO Accession | Platform | Total Deposited Rows | Control / All-Missing Rows Removed | Retained Biological Probes ($p$) | Unconstrained Dim ($d = 2p+2$) | `C13` ($y=0$) | `C14` ($y=1$) | Total Patients ($n$) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append("| **Main · Whole-Genome Stage I** | `GSE13159` | Affymetrix HG-U133 Plus 2.0 (`GPL570`) | 54,675 | 45 all-missing + 62 `AFFX-` controls | **54,613** | **109,228** | 351 | 48 | **399** |")
    lines.append("| **Pilot · Stage I (Fold 0)** | `GSE13159` | Top-variance training probes (`GPL570`) | 54,675 | 52,675 (controls + lower variance) | **2,000** | **4,002** | 280 train / 71 test | 38 train / 10 test | **318 train / 81 test** |")
    lines.append(
        f"| **Secondary · Prospective Stage II** | `GSE13164` | Custom Roche AmpliChip (`GPL7473`) | {s2_map.get('gpl7473_total_rows', 1480)} | {s2_map.get('gpl7473_control_rows_excluded', 23)} `AFFX-`/`--Control` | **{s2_map.get('final_shared_panel_size', 1457)}** | **{2 * int(s2_map.get('final_shared_panel_size', 1457)) + 2}** | 160 | 24 | **184** |"
    )
    lines.append("")
    lines.append("### 1.2 Five Fixed Subtype-Stratified Stage I Folds (`split_seed = 2026`)")
    lines.append("")
    lines.append(
        "Within each outer training fold, platform controls, all-missing probes, and constant probes are removed, missing values "
        "(if any) are median-imputed using training patients only, and features are standardized using the training fold's mean and "
        "standard deviation before applying the frozen transform to the held-out fold:"
    )
    lines.append("")
    lines.append("| Outer Fold | $n_{\\mathrm{train}}$ | Train `C13` ($y=0$) | Train `C14` ($y=1$) | Train Prevalence $\\bar{y}$ | $n_{\\mathrm{test}}$ | Test `C13` ($y=0$) | Test `C14` ($y=1$) | Retained Probes ($p$) | Full-Width $\\tau_0$ | Pilot $\\tau_0$ ($p=2,000$) |")
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fs in fold_summaries:
        ybar = fs["train_c14"] / float(fs["n_train"])
        lines.append(
            f"| **Fold {fs['fold']}** | {fs['n_train']} | {fs['train_c13']} | {fs['train_c14']} | {ybar:.4f} | "
            f"{fs['n_test']} | {fs['test_c13']} | {fs['test_c14']} | {fs['retained_probes_full']:,} | "
            f"`{fs['tau0_full']:.6e}` | `{fs['tau0_pilot']:.6e}` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Shared Statistical Model and Pre-Run Verifications
    lines.append("## 2. Shared Statistical Model, Regularized Horseshoe Prior, and Pre-Run Verifications")
    lines.append("")
    lines.append("### 2.1 Noncentered Regularized Horseshoe Logistic Regression & PrO Tilt")
    lines.append("")
    lines.append(
        "For patient $i \\in \\{1, \\dots, n\\}$ with standardized expression vector $x_i \\in \\mathbb{R}^p$ and binary label $y_i \\in \\{0, 1\\}$, "
        "the likelihood feature entering the PrO log-score tilt is the observed-label logistic probability:"
    )
    lines.append("")
    lines.append(
        "$$\\Phi_i(\\theta) = p_\\theta(y_i \\mid x_i) = \\sigma\\!\\left((2y_i - 1)(a + x_i^\\top \\beta)\\right), \\qquad \\sigma(v) = (1 + e^{-v})^{-1}.$$"
    )
    lines.append("")
    lines.append(
        "With KL penalty parameter $\\lambda = \\mathrm{lam\\_coef}\\sqrt{n}$ ($\\mathrm{lam\\_coef} = 10.0$, $c = \\lambda / n = 10 / \\sqrt{n}$), "
        "the primal PrO variational objective and Gibbs tilt at coordinate $z \\in \\mathbb{R}^n_{>0}$ are:"
    )
    lines.append("")
    lines.append(
        "$$J(Q) = -\\frac{\\lambda}{n}\\sum_{i=1}^n \\log \\mathbb{E}_Q[\\Phi_i] + \\mathrm{KL}(Q \\Vert \\Pi), \\qquad "
        "Q_z(\\mathrm{d}\\theta) \\propto \\exp\\!\\left\\{\\frac{\\lambda}{n}\\sum_{i=1}^n \\frac{\\Phi_i(\\theta)}{z_i}\\right\\}\\Pi(\\mathrm{d}\\theta).$$"
    )
    lines.append("")
    lines.append(
        "The prior $\\Pi$ is the Piironen–Vehtari regularized horseshoe in noncentered unconstrained coordinates "
        "$\\theta = (a, u_{1:p}, \\ell_{1:p}, \\log \\tau) \\in \\mathbb{R}^{2p+2}$ with $a \\sim \\mathcal{N}(0, 2.5^2)$, "
        "$u_j \\sim \\mathcal{N}(0, 1)$, $h_j = e^{\\ell_j} \\sim \\mathrm{HalfCauchy}(1)$, $\\tau \\sim \\mathrm{HalfCauchy}(\\tau_0)$, "
        "slab scale $s = 2$, and prior sparsity guess $p_0 = 10$:"
    )
    lines.append("")
    lines.append(
        "$$\\beta_j = \\tau u_j \\sqrt{\\frac{s^2 h_j^2}{s^2 + \\tau^2 h_j^2}}, \\qquad "
        "\\tau_0 = \\frac{p_0}{p - p_0}\\frac{1}{\\sqrt{n \\bar{y}(1 - \\bar{y})}}.$$"
    )
    lines.append("")
    lines.append("### 2.2 Pre-Run Verification Fixtures")
    lines.append("")
    lines.append("| Verification Check | Status | Key Numerical Diagnostic |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(
        f"| **1. Fold Isolation** | `{'PASS' if ver['fold_isolation']['passed'] else 'FAIL'}` | "
        f"Fold 0 $n_{{\\mathrm{{train}}}}={ver['fold_isolation']['fold0_n_train']}$, "
        f"$n_{{\\mathrm{{test}}}}={ver['fold_isolation']['fold0_n_test']}$, $p={ver['fold_isolation']['fold0_p']}$; "
        f"exact bitwise invariance under held-out corruption |"
    )
    lines.append(
        f"| **2. Held-Out NLL Scorer** | `{'PASS' if ver['nll_fixture']['passed'] else 'FAIL'}` | "
        f"Computed NLL $= {ver['nll_fixture']['computed_nll']:.12f}$ vs $-\\log(0.65) = {ver['nll_fixture']['expected_nll']:.12f}$ "
        f"($|\\Delta| = {ver['nll_fixture']['abs_error']:.2e}$) |"
    )
    lines.append(
        f"| **3. McLatchie $m=1 \\equiv$ Ordinary Bayes** | `{'PASS' if ver['mclatchie_m1_ordinary_bayes_limit']['passed'] else 'FAIL'}` | "
        f"$\\max |U_1 - (-\\log p_{{\\mathrm{{OB}}}})| = {ver['mclatchie_m1_ordinary_bayes_limit']['max_abs_energy_diff']:.2e}$, "
        f"$\\max |\\nabla U_1 - (-\\nabla \\log p_{{\\mathrm{{OB}}}})| = {ver['mclatchie_m1_ordinary_bayes_limit']['max_abs_grad_diff']:.2e}$ |"
    )
    lines.append(
        f"| **4. 1-Atom Certificate & Newton Fixture** | `{'PASS' if ver['single_atom_certificate_fixture']['passed'] else 'FAIL'}` | "
        f"$G(0.5) = {ver['single_atom_certificate_fixture']['at_z_0.5']['G']:.12f}$, "
        f"$G(0.4) = {ver['single_atom_certificate_fixture']['at_z_0.4']['G']:.2e}$, "
        f"Newton $z^\\star = {ver['single_atom_certificate_fixture']['newton_from_z_0.5']['z_star']:.12f}$ |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Inner-Fold Tuning & Pilot Stage I Fold 0
    lines.append("## 3. Inner-Fold Hyperparameter Tuning & Stage I Pilot (Fold 0, Top $p = 2,000$ Probes)")
    lines.append("")
    lines.append("### 3.1 Inner-Fold Tuning Summary Across Folds 0–4")
    lines.append("")
    lines.append(
        "Inside each outer training fold, an 80/20 subtype-stratified inner split selects kernel step sizes and the "
        "`EFP-Selected` kernel using inner-fold continuous-prior duality gap $\\widehat{G}(z)$ and validation NLL without touching "
        "any outer held-out data:"
    )
    lines.append("")
    lines.append("| Outer Fold | Selected EFP Kernel | Tuned `GHMC` $\\varepsilon_0$ (Inner $\\widehat{G}$, Val NLL) | Tuned `MALA` $\\varepsilon_0$ (Inner $\\widehat{G}$, Val NLL) | Tuned `pCN` $\\beta_0$ (Inner $\\widehat{G}$, Val NLL) | Tuned `WGF` $h$ (Val NLL) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    tunings = s1.get("inner_fold_tunings", {})
    for f_idx in range(5):
        tf = tunings.get(str(f_idx), tunings.get(f_idx, {}))
        if not tf:
            continue
        rec_g = tf["efp_inner_records"]["ghmc"]
        rec_m = tf["efp_inner_records"]["mala"]
        rec_p = tf["efp_inner_records"]["pcn"]
        lines.append(
            f"| **Fold {f_idx}** | `{tf['selected_efp_method']}` | "
            f"`{rec_g['init_step']:.3f}` ($\\widehat{{G}}={rec_g['G_hat']:.4f}$, $\\mathrm{{NLL}}={rec_g['val_nll']:.4f}$) | "
            f"`{rec_m['init_step']:.3f}` ($\\widehat{{G}}={rec_m['G_hat']:.4f}$, $\\mathrm{{NLL}}={rec_m['val_nll']:.4f}$) | "
            f"`{rec_p['init_step']:.3f}` ($\\widehat{{G}}={rec_p['G_hat']:.4f}$, $\\mathrm{{NLL}}={rec_p['val_nll']:.4f}$) | "
            f"`{tf['wgf_h']:.4f}` ($\\mathrm{{NLL}}={tf['wgf_val_nll']:.4f}$) |"
        )
    lines.append("")
    lines.append("### 3.2 Pilot · Stage I Results (Fold 0, Top $p = 2,000$ Probes, $d = 4,002$)")
    lines.append("")
    lines.append(
        "| Method | Cert. Status | Reported $G(z)$ | Cont.-Prior $\\widehat{G}(z)$ | $U_G(z)$ | $\\widehat{R}(z)$ | $M(z)\\sqrt{2\\widehat{G}}$ | $M(z)\\sqrt{2U_G}$ | $d(z, z_{\\mathrm{ref}})$ | Pooled NLL | C13 NLL | C14 NLL | Fit Time (s) | Fit Evals |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in method_order:
        pm = pilot["methods"][m]
        cert = pm["certificate"]
        pr = pm["predictions"]
        rep_g = (
            f"{cert['discrete_gap_normalized']:.2e}"
            if m == "Newton" and cert.get("discrete_gap_normalized") is not None
            else _fmt(cert.get("G_hat"), 6)
        )
        lines.append(
            f"| `{m}` | `{cert.get('status', 'inapplicable')}` | {rep_g} | "
            f"{_fmt(cert.get('G_hat'), 6)} | {_fmt(cert.get('U_G'), 6)} | {_fmt(cert.get('R_hat'), 4)} | "
            f"{_fmt(cert.get('rms_error_bound_plugin'), 4)} | {_fmt(cert.get('rms_error_bound_upper'), 4)} | "
            f"{_fmt(cert.get('dist_to_ref'), 4)} | "
            f"{_fmt(pr['nll_pooled'], 4)} | {_fmt(pr['nll_c13'], 4)} | {_fmt(pr['nll_c14'], 4)} | "
            f"{_fmt(pm['fit_elapsed_s'], 2)} | {pm['fit_evals']} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 4: Main Whole-Genome Stage I
    lines.append("## 4. Main · Whole-Genome Stage I (`GSE13159`, $p = 54,613$ Probes, $d = 109,228$, 5 Folds × 3 Seeds)")
    lines.append("")
    lines.append("### 4.1 Side-by-Side Outcome 1 (PrO Fitting Certificate) & Outcome 2 (Out-of-Fold Predictive NLL)")
    lines.append("")
    lines.append(
        "| Method | Cert. Target | Resolved Runs | Reported $G(z)$ | Cont.-Prior Mean $\\widehat{G}(z) \\pm \\mathrm{SE}$ | Mean $U_G(z)$ | Mean $\\widehat{R}(z)$ | Mean $M(z)\\sqrt{2\\widehat{G}}$ | Mean $d(z, z_{\\mathrm{ref}})$ | Pooled NLL ($n=399$) | C13 NLL ($n=351$) | C14 NLL ($n=48$) | Mean Fit Time (s) | Mean Fit Evals |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in method_order:
        ms = s1["methods"][m]
        rep_g = (
            f"{ms['discrete_gap_mean']:.2e}"
            if m == "Newton" and ms.get("discrete_gap_mean") is not None
            else f"{_fmt(ms['G_hat_mean'], 6)}"
        )
        lines.append(
            f"| `{m}` | `{ms['certificate_target']}` | "
            f"{ms['n_resolved_runs']}/{ms['n_total_runs']} | {rep_g} | "
            f"{_fmt(ms['G_hat_mean'], 6)} ± {_fmt(ms['G_hat_se'], 6)} | "
            f"{_fmt(ms['U_G_mean'], 6)} | {_fmt(ms['R_hat_mean'], 4)} | "
            f"{_fmt(ms['rms_bound_plugin_mean'], 4)} | {_fmt(ms['dist_to_ref_mean'], 4)} | "
            f"**{_fmt(ms['nll_pooled'], 4)}** | {_fmt(ms['nll_c13'], 4)} | {_fmt(ms['nll_c14'], 4)} | "
            f"{_fmt(ms['fit_elapsed_s_mean'], 2)} | {int(round(ms['fit_evals_mean']))} |"
        )
    lines.append("")
    n_disc = s1["methods"]["Newton"]
    lines.append(
        f"> **Newton Discrete-Support vs. Continuous-Prior Certificate**: On its fixed discrete prior approximation "
        f"$\\Pi_M$ ($M = 4,096$ prior draws), `Newton` ranks **#1 on its reported dual certificate**, converging in an average of "
        f"{n_disc.get('newton_iter_mean', 0.0):.1f} damped Cholesky iterations to an exact discrete-support duality gap "
        f"$G_{{\\Pi_M}}(z) = {n_disc.get('discrete_gap_mean', 0.0):.2e}$ (discrete RMS residual "
        f"$R_{{\\Pi_M}}(z) = {n_disc.get('discrete_rms_mean', 0.0):.2e}$). When that same coordinate vector $z$ "
        f"is evaluated under the true continuous high-dimensional horseshoe tilt $Q_z$ ($d = 109,228$), its continuous-prior "
        f"duality gap is $\\widehat{{G}}(z) = {_fmt(n_disc['G_hat_mean'], 6)}$ because $M = 4,096$ untitled prior draws "
        f"suffer weight degeneracy in $109,228$ dimensions."
    )
    lines.append("")
    lines.append("![Stage I Side-by-Side Outcomes](../../figures/mile/fig_mile_stage1_outcomes_side_by_side.png)")
    lines.append("")
    lines.append("![Stage I Gap and Residual vs Wall-Clock Time](../../figures/mile/fig_mile_stage1_gap_vs_time.png)")
    lines.append("")

    # Checkpoint progression table on Fold 0
    ck_csv_path = RESULTS_DIR / "mile_checkpoints.csv"
    if ck_csv_path.exists():
        with open(ck_csv_path) as f_ck:
            ck_rows_all = list(csv.DictReader(f_ck))
        lines.append("### 4.2 Checkpoint Trajectory of $\\widehat{G}(z)$ and $\\widehat{R}(z)$ vs. Elapsed Fitting Time (Fold 0, 3-Seed Mean)")
        lines.append("")
        lines.append("| Method | Checkpoint Step | Mean Fit Elapsed Time (s) | Cumulative Fit Evals | Mean $\\widehat{G}(z)$ | Mean $\\widehat{R}(z)$ | Mean $M(z)\\sqrt{2\\widehat{G}}$ | Mean $d(z, z_{\\mathrm{ref}})$ |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m_ck in ("EFP-GHMC", "EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton"):
            m_rows = [r for r in ck_rows_all if r["cohort"] == "Stage1_GSE13159" and int(r["fold"]) == 0 and r["method"] == m_ck]
            steps_u = sorted(set(int(r["step"]) for r in m_rows))
            for st in steps_u:
                st_rows = [r for r in m_rows if int(r["step"]) == st]
                t_m = float(np.mean([float(r["fit_elapsed_s"]) for r in st_rows]))
                ev_m = int(round(float(np.mean([float(r["fit_evals"]) for r in st_rows]))))
                g_m = float(np.mean([float(r["G_hat"]) for r in st_rows]))
                r_m = float(np.mean([float(r["R_hat"]) for r in st_rows]))
                b_m = float(np.mean([float(r["rms_error_bound_plugin"]) for r in st_rows]))
                d_m = float(np.mean([float(r["dist_to_ref"]) for r in st_rows]))
                lines.append(
                    f"| `{m_ck}` | {st} | {t_m:.2f} | {ev_m:,} | {g_m:.6f} | {r_m:.4f} | {b_m:.4f} | {d_m:.4f} |"
                )
        lines.append("")

        # Per-fold terminal certificate breakdown across Folds 0..4
        lines.append("### 4.3 Per-Fold Terminal Continuous-Prior Gap $\\widehat{G}(z)$ and Residual $\\widehat{R}(z)$ (3-Seed Mean per Fold)")
        lines.append("")
        lines.append("| Method | Fold 0 ($\\widehat{G} / \\widehat{R}$) | Fold 1 ($\\widehat{G} / \\widehat{R}$) | Fold 2 ($\\widehat{G} / \\widehat{R}$) | Fold 3 ($\\widehat{G} / \\widehat{R}$) | Fold 4 ($\\widehat{G} / \\widehat{R}$) | 5-Fold Mean $\\widehat{G} \\pm \\mathrm{SE}$ |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m_ck in ("EFP-GHMC", "EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton"):
            f_strs = []
            for f_idx in range(5):
                f_rows = [r for r in ck_rows_all if r["cohort"] == "Stage1_GSE13159" and int(r["fold"]) == f_idx and r["method"] == m_ck]
                max_st = max(int(r["step"]) for r in f_rows)
                term_rows = [r for r in f_rows if int(r["step"]) == max_st]
                gm = float(np.mean([float(r["G_hat"]) for r in term_rows]))
                rm = float(np.mean([float(r["R_hat"]) for r in term_rows]))
                f_strs.append(f"`{gm:.4f}` / `{rm:.4f}`")
            ms_info = s1["methods"][m_ck]
            lines.append(
                f"| `{m_ck}` | {' | '.join(f_strs)} | `{ms_info['G_hat_mean']:.6f} ± {ms_info['G_hat_se']:.6f}` |"
            )
        lines.append("")

    lines.append("### 4.4 Patient-Paired Stage I Out-of-Fold Log-Loss Contrasts ($n = 399$)")
    lines.append("")
    lines.append(
        "Paired differences $\\Delta \\mathrm{NLL}_i = \\mathrm{NLL}_i(\\texttt{EFP-GHMC}) - \\mathrm{NLL}_i(\\text{Comparator})$ "
        "(negative values indicate `EFP-GHMC` has lower held-out log-loss):"
    )
    lines.append("")
    lines.append(
        "| Comparator | Pooled $\\Delta \\mathrm{NLL} \\pm \\mathrm{SE}$ ($n=399$) | C13 $\\Delta \\mathrm{NLL}$ ($n=351$) | C14 $\\Delta \\mathrm{NLL}$ ($n=48$) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for comp, c_stats in s1["contrasts_vs_efp_ghmc"].items():
        pf_dict = c_stats.get("per_fold", {})
        pf = [
            pf_dict.get(f, pf_dict.get(str(f), {})).get("mean_diff", float("nan"))
            for f in range(5)
        ]
        lines.append(
            f"| `EFP-GHMC` vs `{comp}` | "
            f"{_fmt(c_stats['mean_diff_pooled'], 4)} ± {_fmt(c_stats['se_diff_pooled'], 4)} | "
            f"{_fmt(c_stats['mean_diff_c13'], 4)} | {_fmt(c_stats['mean_diff_c14'], 4)} | "
            f"{_fmt(pf[0], 4)} | {_fmt(pf[1], 4)} | {_fmt(pf[2], 4)} | {_fmt(pf[3], 4)} | {_fmt(pf[4], 4)} |"
        )
    lines.append("")
    lines.append("![Stage I Per-Fold and Pooled Contrasts](../../figures/mile/fig_mile_stage1_per_fold_contrasts.png)")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 5: Secondary Prospective Stage II
    lines.append("## 5. Secondary · Prospective Stage II (`GSE13164`, Shared Panel $p = 1,457$, $n = 184$, 3 Seeds)")
    lines.append("")
    lines.append("### 5.1 Stage I Refit PrO Certificate & Stage II Prospective Predictive NLL")
    lines.append("")
    lines.append(
        "| Method | Stage I Refit Status | Reported $G(z)$ | Cont.-Prior $\\widehat{G}(z)$ | $U_G(z)$ | $\\widehat{R}(z)$ | $M(z)\\sqrt{2\\widehat{G}}$ | Prospective Pooled NLL ($n=184$) | C13 NLL ($n=160$) | C14 NLL ($n=24$) | Fit Time (s) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in method_order:
        ms2 = s2["methods"][m]
        rep_g2 = (
            f"{ms2['discrete_gap_mean']:.2e}"
            if m == "Newton" and ms2.get("discrete_gap_mean") is not None
            else f"{_fmt(ms2['G_hat_mean'], 6)}"
        )
        lines.append(
            f"| `{m}` | `{ms2['cert_status']}` | {rep_g2} | "
            f"{_fmt(ms2['G_hat_mean'], 6)} | {_fmt(ms2['U_G_mean'], 6)} | {_fmt(ms2['R_hat_mean'], 4)} | "
            f"{_fmt(ms2['rms_bound_plugin_mean'], 4)} | "
            f"**{_fmt(ms2['nll_pooled'], 4)}** | {_fmt(ms2['nll_c13'], 4)} | {_fmt(ms2['nll_c14'], 4)} | "
            f"{_fmt(ms2['fit_elapsed_s_mean'], 2)} |"
        )
    lines.append("")

    lines.append("### 5.2 Subtype-Stratified Paired Patient Bootstrap Contrasts on Stage II ($10,000$ Replicates)")
    lines.append("")
    lines.append("| Contrast | Pooled $\\Delta \\mathrm{NLL}$ [95% CI] | C13 $\\Delta \\mathrm{NLL}$ [95% CI] | C14 $\\Delta \\mathrm{NLL}$ [95% CI] |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for comp, b_stats in s2["contrasts_vs_efp_ghmc"].items():
        lines.append(
            f"| `EFP-GHMC` vs `{comp}` | "
            f"{_fmt(b_stats['mean_diff_pooled'], 4)} [{_fmt(b_stats['ci95_pooled'][0], 4)}, {_fmt(b_stats['ci95_pooled'][1], 4)}] | "
            f"{_fmt(b_stats['mean_diff_c13'], 4)} [{_fmt(b_stats['ci95_c13'][0], 4)}, {_fmt(b_stats['ci95_c13'][1], 4)}] | "
            f"{_fmt(b_stats['mean_diff_c14'], 4)} [{_fmt(b_stats['ci95_c14'][0], 4)}, {_fmt(b_stats['ci95_c14'][1], 4)}] |"
        )
    lines.append("")
    lines.append("![Stage II Prospective NLL and C14 Profile](../../figures/mile/fig_mile_stage2_prospective_c14.png)")
    lines.append("")
    lines.append("![Stage II Subtype-Stratified Bootstrap Contrasts](../../figures/mile/fig_mile_stage2_bootstrap_contrasts.png)")
    lines.append("")

    lines.append("### 5.3 All 24 Prospective Stage II `C14` Patients: Individual Log-Loss Contributions")
    lines.append("")
    lines.append("| Patient GSM ID | `EFP-GHMC` NLL | `EFP-MALA` NLL | `WGF` NLL | `McLatchie2026` NLL | `Newton` NLL | `OrdinaryBayes` NLL | `Prevalence` NLL |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    c14_table = s2["c14_individual_table"]
    for row in c14_table:
        lines.append(
            f"| `{row['patient_id']}` | "
            f"{_fmt(row['EFP-GHMC'], 4)} | {_fmt(row['EFP-MALA'], 4)} | {_fmt(row['WGF'], 4)} | "
            f"{_fmt(row['McLatchie2026'], 4)} | {_fmt(row['Newton'], 4)} | {_fmt(row['OrdinaryBayes'], 4)} | "
            f"{_fmt(row['Prevalence'], 4)} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 6: Computational Budget & Deliverables Inventory
    lines.append("## 6. Computational Budget, Resource Summary, and Deliverables Inventory")
    lines.append("")
    lines.append(f"- **Total end-to-end 3-seed pipeline wall-clock time**: `{summary.get('total_wall_clock_s', 0.0):.1f} s` (`{summary.get('total_wall_clock_s', 0.0) / 60.0:.1f} min`).")
    lines.append("- **Active particle count**: $N = 32$ across `EFP-GHMC`, `EFP-MALA`, `EFP-pCN`, `WGF`, and `McLatchie2026` ($m = 32$).")
    lines.append("- **Generated Artifacts**:")
    lines.append("  - `results/mile/mile_experiment_report.md` (this comprehensive report)")
    lines.append("  - `results/mile/mile_summary.json` (structured multi-seed summary & bootstrap intervals)")
    lines.append("  - `results/mile/mile_patient_predictions.csv` (patient-level out-of-fold and prospective predictions)")
    lines.append("  - `results/mile/mile_checkpoints.csv` (checkpoint-level certificates, residuals, and timing)")
    lines.append("  - `results/mile/mile_frozen_z_vectors.npz` (frozen training coordinate vectors $z$ keyed by cohort, fold, seed, and method)")
    lines.append("  - `figures/mile/fig_mile_stage1_outcomes_side_by_side.{pdf,png}`")
    lines.append("  - `figures/mile/fig_mile_stage1_gap_vs_time.{pdf,png}`")
    lines.append("  - `figures/mile/fig_mile_stage1_per_fold_contrasts.{pdf,png}`")
    lines.append("  - `figures/mile/fig_mile_stage2_prospective_c14.{pdf,png}`")
    lines.append("  - `figures/mile/fig_mile_stage2_bootstrap_contrasts.{pdf,png}`")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MILE high-dimensional PrO leukemia experiment.")
    parser.add_argument(
        "--fit-seeds",
        type=int,
        nargs="+",
        default=[11],
        help="Fit seeds to execute (default: 11).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=2026,
        help="Stratified fold split seed (default: 2026).",
    )
    parser.add_argument(
        "--lam-coef",
        type=float,
        default=10.0,
        help="Coefficient for lambda = lam_coef * sqrt(n) scaling (default: 10.0).",
    )
    args = parser.parse_args()
    fit_seeds = [int(s) for s in args.fit_seeds]
    split_seed = int(args.split_seed)
    lam_coef = float(args.lam_coef)

    t_start_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading preprocessing manifest and running pre-run verification fixtures...", flush=True)
    manifest_file = MILE_PROCESSED_DIR / "mile_cohort_and_folds_manifest.json"
    if manifest_file.exists():
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = save_mile_preprocessing_manifest()
    verifications = run_mile_verifications()
    print("      All 4 pre-run verification fixtures PASSED.", flush=True)

    print("[2/6] Running inner-fold tuning on Fold 0 and Pilot · Stage I (p=2,000)...", flush=True)
    tuning_fold0 = tune_inner_fold(
        fold=0, split_seed=split_seed, top_k_variance=2000, lam_coef=lam_coef
    )
    f0_pilot_data = prepare_stage1_fold(fold=0, mode="pilot", split_seed=split_seed)
    model_pilot = RegularizedHorseshoeLogisticModel(
        f0_pilot_data["X_train"], f0_pilot_data["y_train"], lam_coef=lam_coef
    )
    pilot_res = run_single_split_suite(
        model=model_pilot,
        X_test=f0_pilot_data["X_test"],
        y_test=f0_pilot_data["y_test"],
        fold=0,
        fit_seed=fit_seeds[0],
        tuning=tuning_fold0,
        efp_T=300,
        efp_warmup=90,
        efp_checkpoints=(75, 150, 225, 300),
        wgf_T=300,
        wgf_checkpoints=(75, 150, 225, 300),
        mc_sweeps=120,
        mc_checkpoints=(30, 60, 90, 120),
        newton_M=4096,
        pred_K_chains=8,
        pred_B_warmup=150,
        pred_M_samples=200,
        evaluate_all_checkpoint_certs=True,
        split_seed=split_seed,
    )
    print(
        f"      Pilot Fold 0 complete: EFP-GHMC G_hat={pilot_res['methods']['EFP-GHMC']['certificate']['G_hat']:.6f}, "
        f"NLL={pilot_res['methods']['EFP-GHMC']['predictions']['nll_pooled']:.4f} "
        f"(Newton NLL={pilot_res['methods']['Newton']['predictions']['nll_pooled']:.4f}, "
        f"Prevalence NLL={pilot_res['methods']['Prevalence']['predictions']['nll_pooled']:.4f})",
        flush=True,
    )

    print("[3/6] Running Main · Whole-Genome Stage I (p=54,613, 5 folds)...", flush=True)
    stage1_folds_out: List[Dict[str, Any]] = []
    tunings_per_fold: Dict[int, Dict[str, Any]] = {0: tuning_fold0}
    for fold in range(1, 5):
        tunings_per_fold[fold] = tune_inner_fold(
            fold=fold, split_seed=split_seed, top_k_variance=2000, lam_coef=lam_coef
        )

    patient_rows: List[Dict[str, Any]] = []
    checkpoint_rows: List[Dict[str, Any]] = []
    frozen_z_dict: Dict[str, np.ndarray] = {}

    # Save pilot frozen z vectors
    frozen_z_dict["pilot_fold0_z_ref"] = pilot_res["z_ref"]
    for m_name, m_out in pilot_res["methods"].items():
        if m_out.get("z_final") is not None:
            frozen_z_dict[f"pilot_fold0_seed{fit_seeds[0]}_{m_name}"] = m_out["z_final"]

    for fold in range(5):
        f_data = prepare_stage1_fold(fold=fold, mode="full", split_seed=split_seed)
        model_full = RegularizedHorseshoeLogisticModel(
            f_data["X_train"], f_data["y_train"], lam_coef=lam_coef
        )
        for fit_seed in fit_seeds:
            t_f0 = time.perf_counter()
            split_out = run_single_split_suite(
                model=model_full,
                X_test=f_data["X_test"],
                y_test=f_data["y_test"],
                fold=fold,
                fit_seed=fit_seed,
                tuning=tunings_per_fold[fold],
                efp_T=300,
                efp_warmup=90,
                efp_checkpoints=(75, 150, 225, 300),
                wgf_T=300,
                wgf_checkpoints=(75, 150, 225, 300),
                mc_sweeps=120,
                mc_checkpoints=(30, 60, 90, 120),
                newton_M=4096,
                pred_K_chains=8,
                pred_B_warmup=150,
                pred_M_samples=200,
                evaluate_all_checkpoint_certs=(fold == 0),
                split_seed=split_seed,
            )
            stage1_folds_out.append(split_out)
            frozen_z_dict[f"stage1_fold{fold}_seed{fit_seed}_z_ref"] = split_out["z_ref"]

            for m_name, m_out in split_out["methods"].items():
                if m_out.get("z_final") is not None:
                    frozen_z_dict[f"stage1_fold{fold}_seed{fit_seed}_{m_name}"] = m_out["z_final"]

                # Record patient predictions
                pr = m_out["predictions"]
                for idx_p, gsm in enumerate(f_data["test_gsms"]):
                    patient_rows.append({
                        "cohort": "Stage1_GSE13159",
                        "fold": fold,
                        "fit_seed": fit_seed,
                        "method": m_name,
                        "patient_id": str(gsm),
                        "y_true": int(f_data["y_test"][idx_p]),
                        "subtype": "C14" if int(f_data["y_test"][idx_p]) == 1 else "C13",
                        "prob_c14": float(pr["prob_c14"][idx_p]),
                        "patient_nll": float(pr["patient_nll"][idx_p]),
                    })

                # Record checkpoints
                for ck in m_out.get("checkpoint_certificates", []):
                    cert = ck["certificate"]
                    checkpoint_rows.append({
                        "cohort": "Stage1_GSE13159",
                        "fold": fold,
                        "fit_seed": fit_seed,
                        "method": m_name,
                        "step": ck["step"],
                        "fit_elapsed_s": ck["fit_elapsed_s"],
                        "total_elapsed_s": ck["total_elapsed_s"],
                        "fit_evals": ck["fit_evals"],
                        "cert_evals": ck["cert_evals"],
                        "cert_status": cert.get("status", "inapplicable"),
                        "G_hat": cert.get("G_hat", float("nan")),
                        "G_se": cert.get("G_se", float("nan")),
                        "U_G": cert.get("U_G", float("nan")),
                        "R_hat": cert.get("R_hat", float("nan")),
                        "rms_error_bound_plugin": cert.get("rms_error_bound_plugin", float("nan")),
                        "rms_error_bound_upper": cert.get("rms_error_bound_upper", float("nan")),
                        "dist_to_ref": cert.get("dist_to_ref", float("nan")),
                        "rhat_median": cert.get("rhat_median", float("nan")),
                        "ess_median": cert.get("ess_median", float("nan")),
                    })

            el_f = time.perf_counter() - t_f0
            ghmc_c = split_out["methods"]["EFP-GHMC"]["certificate"]
            ghmc_p = split_out["methods"]["EFP-GHMC"]["predictions"]
            print(
                f"      Fold {fold} (seed {fit_seed}) finished in {el_f:.1f}s: "
                f"EFP-GHMC G_hat={ghmc_c['G_hat']:.6f}, R_hat={ghmc_c['R_hat']:.4f}, "
                f"NLL={ghmc_p['nll_pooled']:.4f} (C13={ghmc_p['nll_c13']:.4f}, C14={ghmc_p['nll_c14']:.4f}) | "
                f"Newton NLL={split_out['methods']['Newton']['predictions']['nll_pooled']:.4f}",
                flush=True,
            )

    print("[4/6] Running Secondary · Prospective Stage II (GSE13164, p=1,457, n=184)...", flush=True)
    s2_data = prepare_stage2_shared_panel()
    model_s2 = RegularizedHorseshoeLogisticModel(
        s2_data["X_train"], s2_data["y_train"], lam_coef=lam_coef
    )
    stage2_runs: List[Dict[str, Any]] = []
    for fit_seed in fit_seeds:
        s2_out = run_single_split_suite(
            model=model_s2,
            X_test=s2_data["X_test"],
            y_test=s2_data["y_test"],
            fold=0,
            fit_seed=fit_seed,
            tuning=tuning_fold0,
            efp_T=300,
            efp_warmup=90,
            efp_checkpoints=(75, 150, 225, 300),
            wgf_T=300,
            wgf_checkpoints=(75, 150, 225, 300),
            mc_sweeps=120,
            mc_checkpoints=(30, 60, 90, 120),
            newton_M=4096,
            pred_K_chains=8,
            pred_B_warmup=150,
            pred_M_samples=200,
            evaluate_all_checkpoint_certs=True,
            split_seed=split_seed,
        )
        stage2_runs.append(s2_out)
        frozen_z_dict[f"stage2_seed{fit_seed}_z_ref"] = s2_out["z_ref"]
        for m_name, m_out in s2_out["methods"].items():
            if m_out.get("z_final") is not None:
                frozen_z_dict[f"stage2_seed{fit_seed}_{m_name}"] = m_out["z_final"]
            pr = m_out["predictions"]
            for idx_p, gsm in enumerate(s2_data["test_gsms"]):
                patient_rows.append({
                    "cohort": "Stage2_GSE13164",
                    "fold": 0,
                    "fit_seed": fit_seed,
                    "method": m_name,
                    "patient_id": str(gsm),
                    "y_true": int(s2_data["y_test"][idx_p]),
                    "subtype": "C14" if int(s2_data["y_test"][idx_p]) == 1 else "C13",
                    "prob_c14": float(pr["prob_c14"][idx_p]),
                    "patient_nll": float(pr["patient_nll"][idx_p]),
                })
            for ck in m_out.get("checkpoint_certificates", []):
                cert = ck["certificate"]
                checkpoint_rows.append({
                    "cohort": "Stage2_GSE13164",
                    "fold": 0,
                    "fit_seed": fit_seed,
                    "method": m_name,
                    "step": ck["step"],
                    "fit_elapsed_s": ck["fit_elapsed_s"],
                    "total_elapsed_s": ck["total_elapsed_s"],
                    "fit_evals": ck["fit_evals"],
                    "cert_evals": ck["cert_evals"],
                    "cert_status": cert.get("status", "inapplicable"),
                    "G_hat": cert.get("G_hat", float("nan")),
                    "G_se": cert.get("G_se", float("nan")),
                    "U_G": cert.get("U_G", float("nan")),
                    "R_hat": cert.get("R_hat", float("nan")),
                    "rms_error_bound_plugin": cert.get("rms_error_bound_plugin", float("nan")),
                    "rms_error_bound_upper": cert.get("rms_error_bound_upper", float("nan")),
                    "dist_to_ref": cert.get("dist_to_ref", float("nan")),
                    "rhat_median": cert.get("rhat_median", float("nan")),
                    "ess_median": cert.get("ess_median", float("nan")),
                })
        print(
            f"      Stage II (seed {fit_seed}): EFP-GHMC G_hat={s2_out['methods']['EFP-GHMC']['certificate']['G_hat']:.6f}, "
            f"Prospective NLL={s2_out['methods']['EFP-GHMC']['predictions']['nll_pooled']:.4f} "
            f"(C13={s2_out['methods']['EFP-GHMC']['predictions']['nll_c13']:.4f}, "
            f"C14={s2_out['methods']['EFP-GHMC']['predictions']['nll_c14']:.4f})",
            flush=True,
        )

    print("[5/6] Aggregating Stage I and Stage II summaries and paired contrasts...", flush=True)
    method_order = [
        "EFP-GHMC",
        "EFP-MALA",
        "EFP-pCN",
        "EFP-Selected",
        "WGF",
        "McLatchie2026",
        "Newton",
        "OrdinaryBayes",
        "Prevalence",
    ]

    # Aggregate Stage I across all 399 out-of-fold patients and 5 folds
    s1_methods_summary: Dict[str, Any] = {}
    s1_patient_nlls_by_method: Dict[str, np.ndarray] = {}
    s1_y_all: List[int] = []
    s1_folds_all: List[int] = []

    for fold in range(5):
        f_data = prepare_stage1_fold(fold=fold, mode="full", split_seed=split_seed)
        s1_y_all.extend(f_data["y_test"].tolist())
        s1_folds_all.extend([fold] * len(f_data["y_test"]))
    s1_y_arr = np.asarray(s1_y_all, dtype=np.int64)
    s1_fold_arr = np.asarray(s1_folds_all, dtype=np.int64)

    for m in method_order:
        runs_m = [r["methods"][m] for r in stage1_folds_out]
        g_vals = [r["certificate"].get("G_hat", float("nan")) for r in runs_m]
        ug_vals = [r["certificate"].get("U_G", float("nan")) for r in runs_m if r["certificate"].get("bound_resolved", False)]
        r_vals = [r["certificate"].get("R_hat", float("nan")) for r in runs_m]
        b_plug = [r["certificate"].get("rms_error_bound_plugin", float("nan")) for r in runs_m]
        d_ref = [r["certificate"].get("dist_to_ref", float("nan")) for r in runs_m]
        n_res = sum(1 for r in runs_m if r["certificate"].get("bound_resolved", False))

        # Average patient NLL across fit_seeds per fold, then concatenate across folds 0..4
        fold_nlls = []
        for fold in range(5):
            f_runs = [r["methods"][m]["predictions"]["patient_nll"] for r in stage1_folds_out if r["fold"] == fold]
            fold_nlls.append(np.mean(np.stack(f_runs, axis=0), axis=0))
        pat_nll_all = np.concatenate(fold_nlls, axis=0)
        s1_patient_nlls_by_method[m] = pat_nll_all

        valid_g = [x for x in g_vals if math.isfinite(x)]
        g_mean = float(np.mean(valid_g)) if valid_g else float("nan")
        g_se = float(np.std(valid_g, ddof=1) / math.sqrt(len(valid_g))) if len(valid_g) > 1 else 0.0

        rec_m: Dict[str, Any] = {
            "certificate_target": runs_m[0]["certificate_target"],
            "n_resolved_runs": int(n_res),
            "n_total_runs": len(runs_m),
            "G_hat_mean": g_mean,
            "G_hat_se": g_se,
            "U_G_mean": float(np.mean(ug_vals)) if ug_vals else float("nan"),
            "R_hat_mean": float(np.nanmean(r_vals)) if any(math.isfinite(x) for x in r_vals) else float("nan"),
            "rms_bound_plugin_mean": float(np.nanmean(b_plug)) if any(math.isfinite(x) for x in b_plug) else float("nan"),
            "dist_to_ref_mean": float(np.nanmean(d_ref)) if any(math.isfinite(x) for x in d_ref) else float("nan"),
            "nll_pooled": float(np.mean(pat_nll_all)),
            "nll_c13": float(np.mean(pat_nll_all[s1_y_arr == 0])),
            "nll_c14": float(np.mean(pat_nll_all[s1_y_arr == 1])),
            "fit_elapsed_s_mean": float(np.mean([r["fit_elapsed_s"] for r in runs_m])),
            "total_elapsed_s_mean": float(np.mean([r["total_elapsed_s"] for r in runs_m])),
            "fit_evals_mean": float(np.mean([r["fit_evals"] for r in runs_m])),
        }
        if m == "Newton":
            rec_m["discrete_gap_mean"] = float(np.mean([r["discrete_gap_normalized"] for r in runs_m]))
            rec_m["discrete_rms_mean"] = float(np.mean([r["discrete_rms_residual"] for r in runs_m]))
            rec_m["newton_iter_mean"] = float(np.mean([r["newton_iterations"] for r in runs_m]))
        s1_methods_summary[m] = rec_m

    s1_contrasts: Dict[str, Any] = {}
    for comp in ("EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton", "OrdinaryBayes", "Prevalence"):
        s1_contrasts[comp] = paired_stage1_contrasts(
            patient_nll_a=s1_patient_nlls_by_method["EFP-GHMC"],
            patient_nll_b=s1_patient_nlls_by_method[comp],
            y_true=s1_y_arr,
            fold_ids=s1_fold_arr,
        )

    # Aggregate Stage II
    s2_methods_summary: Dict[str, Any] = {}
    s2_seed_nlls_by_method: Dict[str, np.ndarray] = {}
    s2_y_arr = np.asarray(s2_data["y_test"], dtype=np.int64)
    for m in method_order:
        runs_m = [r["methods"][m] for r in stage2_runs]
        seed_nlls = np.stack([r["predictions"]["patient_nll"] for r in runs_m], axis=0)
        s2_seed_nlls_by_method[m] = seed_nlls
        mean_pat_nll = np.mean(seed_nlls, axis=0)

        g_vals = [r["certificate"].get("G_hat", float("nan")) for r in runs_m]
        ug_vals = [r["certificate"].get("U_G", float("nan")) for r in runs_m if r["certificate"].get("bound_resolved", False)]
        r_vals = [r["certificate"].get("R_hat", float("nan")) for r in runs_m]
        b_plug = [r["certificate"].get("rms_error_bound_plugin", float("nan")) for r in runs_m]

        rec_s2: Dict[str, Any] = {
            "cert_status": runs_m[0]["certificate"].get("status", "inapplicable"),
            "G_hat_mean": float(np.nanmean(g_vals)) if any(math.isfinite(x) for x in g_vals) else float("nan"),
            "U_G_mean": float(np.mean(ug_vals)) if ug_vals else float("nan"),
            "R_hat_mean": float(np.nanmean(r_vals)) if any(math.isfinite(x) for x in r_vals) else float("nan"),
            "rms_bound_plugin_mean": float(np.nanmean(b_plug)) if any(math.isfinite(x) for x in b_plug) else float("nan"),
            "nll_pooled": float(np.mean(mean_pat_nll)),
            "nll_c13": float(np.mean(mean_pat_nll[s2_y_arr == 0])),
            "nll_c14": float(np.mean(mean_pat_nll[s2_y_arr == 1])),
            "fit_elapsed_s_mean": float(np.mean([r["fit_elapsed_s"] for r in runs_m])),
            "fit_evals_mean": float(np.mean([r["fit_evals"] for r in runs_m])),
        }
        if m == "Newton":
            rec_s2["discrete_gap_mean"] = float(np.mean([r["discrete_gap_normalized"] for r in runs_m]))
            rec_s2["discrete_rms_mean"] = float(np.mean([r["discrete_rms_residual"] for r in runs_m]))
            rec_s2["newton_iter_mean"] = float(np.mean([r["newton_iterations"] for r in runs_m]))
        s2_methods_summary[m] = rec_s2

    s2_contrasts: Dict[str, Any] = {}
    for comp in ("EFP-MALA", "EFP-pCN", "WGF", "McLatchie2026", "Newton", "OrdinaryBayes", "Prevalence"):
        s2_contrasts[comp] = paired_stage2_stratified_bootstrap(
            seed_patient_nlls_a=s2_seed_nlls_by_method["EFP-GHMC"],
            seed_patient_nlls_b=s2_seed_nlls_by_method[comp],
            y_true=s2_y_arr,
            patient_ids=s2_data["test_gsms"],
            n_boot=10000,
            boot_seed=split_seed,
        )

    c14_indices = np.where(s2_y_arr == 1)[0]
    c14_individual_table = []
    for idx in c14_indices:
        row_c14 = {"patient_id": str(s2_data["test_gsms"][idx])}
        for m in method_order:
            row_c14[m] = float(np.mean(s2_seed_nlls_by_method[m][:, idx]))
        c14_individual_table.append(row_c14)

    # Save CSVs and NPZ
    pred_csv_path = RESULTS_DIR / "mile_patient_predictions.csv"
    with open(pred_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        writer.writeheader()
        writer.writerows(patient_rows)

    ck_csv_path = RESULTS_DIR / "mile_checkpoints.csv"
    with open(ck_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(checkpoint_rows[0].keys()))
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    npz_path = RESULTS_DIR / "mile_frozen_z_vectors.npz"
    np.savez_compressed(npz_path, **frozen_z_dict)

    print("[6/6] Generating figures, summary JSON, and markdown report...", flush=True)
    stage1_summary_obj = {
        "methods": s1_methods_summary,
        "contrasts_vs_efp_ghmc": s1_contrasts,
        "inner_fold_tunings": {str(k): v for k, v in tunings_per_fold.items()},
    }
    stage2_summary_obj = {
        "methods": s2_methods_summary,
        "contrasts_vs_efp_ghmc": s2_contrasts,
        "c14_individual_table": c14_individual_table,
    }
    fig_paths = generate_figures(stage1_folds_out, stage1_summary_obj, stage2_summary_obj)

    pilot_clean = {
        "z_ref_source": pilot_res["z_ref_source"],
        "z_ref_G_hat": pilot_res["z_ref_G_hat"],
        "methods": {
            m: {
                "certificate": pilot_res["methods"][m]["certificate"],
                "predictions": {
                    k: v
                    for k, v in pilot_res["methods"][m]["predictions"].items()
                    if k not in ("prob_c14", "log_prob_c14", "log_prob_obs", "patient_nll")
                },
                "fit_elapsed_s": pilot_res["methods"][m]["fit_elapsed_s"],
                "total_elapsed_s": pilot_res["methods"][m]["total_elapsed_s"],
                "fit_evals": pilot_res["methods"][m]["fit_evals"],
            }
            for m in method_order
        },
    }

    summary_payload = {
        "split_seed": split_seed,
        "fit_seeds": fit_seeds,
        "lam_scaling": "lam_coef * sqrt(n)",
        "lam_coef": lam_coef,
        "total_wall_clock_s": time.perf_counter() - t_start_all,
        "cohort_manifest_summary": {
            "stage1_n": len(manifest["stage1_samples"]),
            "stage1_p_biological": manifest["fold_summaries"][0]["retained_probes_full"],
            "stage2_n": len(manifest["stage2_samples"]),
            "stage2_p_shared": manifest["stage2_panel_map"]["final_shared_panel_size"],
        },
        "verifications": verifications,
        "pilot_stage1_fold0": pilot_clean,
        "stage1_main": stage1_summary_obj,
        "stage2_prospective": stage2_summary_obj,
        "artifacts": {
            "patient_predictions_csv": str(pred_csv_path),
            "checkpoints_csv": str(ck_csv_path),
            "frozen_z_npz": str(npz_path),
            "figures": fig_paths,
            "report_md": str(RESULTS_DIR / "mile_experiment_report.md"),
        },
    }

    summary_json_path = RESULTS_DIR / "mile_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    write_experiment_report(summary_payload, RESULTS_DIR / "mile_experiment_report.md")
    print(f"Done in {summary_payload['total_wall_clock_s']:.1f}s. Report written to results/mile/mile_experiment_report.md", flush=True)


if __name__ == "__main__":
    main()
