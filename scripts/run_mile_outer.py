#!/usr/bin/env python3
"""Runner for the MILE EFP outer-iteration convergence experiment (markdowns/MILE_EFP_outer_iterations.md).

Executes:
  - Order 1 (Fold 0, seeds 11, 29, 47, T=20,000, checkpoints every 1,000):
      GHMC+MEADS with N=32 and K in {1, 4, 16}.
  - Order 2 (Fold 0, seeds 11, 29, 47, T=20,000, checkpoints every 1,000):
      Blocked-ESS and PT-GHMC+MEADS at N=32, K=4 (compared with GHMC+MEADS at N=32, K=4).
  - Order 3 (Fold 0, seeds 11, 29, 47, T=20,000, checkpoints every 1,000):
      GHMC+MEADS, Blocked-ESS, and PT-GHMC+MEADS at N=128, K=4.
  - Decision Rule & Multi-Fold Confirmation (Folds 1-4, seeds 11, 29, 47, T=20,000, checkpoints every 1,000):
      Ranks Fold 0 configurations by median outer iterations to U_G <= 1e-3 and U_G <= 5e-5
      (counting misses as +inf and flagging unresolved certificates; reporting ties), confirms
      the leading configuration alongside GHMC+MEADS (N=32, K=4) across Folds 1-4, and scores
      held-out posterior predictive NLL across all 399 Stage I patients.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401 - must precede jax import
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    paired_stage1_contrasts,
)
from pro_efp.mile_data import prepare_stage1_fold
from pro_efp.mile_outer import (
    OUTER_CHECKPOINT_STEPS,
    build_frozen_cert_and_pred_samplers,
    evaluate_seed_run_checkpoints_and_predictions,
    make_fold_primitives,
    run_efp_blocked_ess_multi_seed,
    run_efp_ghmc_meads_multi_seed,
    run_efp_pt_ghmc_meads_multi_seed,
    summarize_and_rank_configurations,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "mile"
FIGURES_DIR = REPO_ROOT / "figures" / "mile"
REPORTS_DIR = REPO_ROOT / "reports"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "+Inf" if val > 0 else "-Inf"
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def load_archived_mile_reference() -> Dict[str, Any]:
    """Load archived Fold 0 z_ref (Newton) and EFP-GHMC baseline metadata if available."""
    ref_info: Dict[str, Any] = {"z_ref_by_fold": {}, "archived_efp_ghmc_fold0": None}
    npz_path = RESULTS_DIR / "mile_frozen_z_vectors.npz"
    if npz_path.exists():
        data = np.load(npz_path)
        for f in range(5):
            k = f"stage1_fold{f}_Newton_seed11"
            if k in data:
                ref_info["z_ref_by_fold"][f] = np.asarray(data[k], dtype=np.float64)

    summary_path = RESULTS_DIR / "mile_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            sdata = json.load(f)
        try:
            ref_info["archived_efp_ghmc_fold0"] = sdata["stage1_main"]["methods"]["EFP-GHMC"]
            ref_info["archived_stage1_pooled"] = sdata["stage1_main"]["methods"]
        except KeyError:
            pass
    return ref_info


def save_incremental_artifacts(
    fold0_runs: Dict[str, Dict[int, Dict[str, Any]]],
    fold0_ranking: Dict[str, Any],
    multifold_runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]],
    multifold_summary: Dict[str, Any],
    archived_ref: Dict[str, Any],
    elapsed_total_s: float,
) -> None:
    """Persist JSON summary, checkpoint CSV, patient predictions CSV, and NPZ z vectors."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Checkpoint CSV across all executed runs
    ckpt_csv_path = RESULTS_DIR / "mile_outer_checkpoints.csv"
    ckpt_fields = [
        "phase",
        "fold",
        "config_name",
        "kernel",
        "N",
        "K",
        "T",
        "fit_seed",
        "step",
        "G_hat",
        "R_hat",
        "U_G",
        "U_G_simultaneous_ci",
        "rms_error_bound_plugin",
        "rms_error_bound_upper",
        "bound_resolved",
        "status",
        "rhat_median",
        "rhat_max",
        "ess_median",
        "min_lower_endpoint",
        "dist_to_ref",
        "fit_elapsed_s",
        "cert_elapsed_s",
        "fit_evals",
        "cert_evals",
        "mean_accept",
    ]
    with open(ckpt_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ckpt_fields)
        writer.writeheader()

        # Fold 0 all configs
        for cfg_name, seed_dict in fold0_runs.items():
            for s, srun in sorted(seed_dict.items()):
                for ck in srun.get("checkpoint_certificates", []):
                    c = ck["certificate"]
                    writer.writerow(
                        {
                            "phase": "fold0_orders_1_2_3",
                            "fold": 0,
                            "config_name": cfg_name,
                            "kernel": srun["kernel"],
                            "N": srun["N"],
                            "K": srun["K"],
                            "T": srun["T"],
                            "fit_seed": s,
                            "step": ck["step"],
                            "G_hat": c["G_hat"],
                            "R_hat": c["R_hat"],
                            "U_G": c["U_G"],
                            "U_G_simultaneous_ci": c.get("U_G_simultaneous_ci", float("nan")),
                            "rms_error_bound_plugin": c.get("rms_error_bound_plugin", float("nan")),
                            "rms_error_bound_upper": c.get("rms_error_bound_upper", float("nan")),
                            "bound_resolved": c["bound_resolved"],
                            "status": c.get("status", ""),
                            "rhat_median": c.get("rhat_median", float("nan")),
                            "rhat_max": c.get("rhat_max", float("nan")),
                            "ess_median": c.get("ess_median", float("nan")),
                            "min_lower_endpoint": c["min_lower_endpoint"],
                            "dist_to_ref": c.get("dist_to_ref", float("nan")),
                            "fit_elapsed_s": ck["fit_elapsed_s"],
                            "cert_elapsed_s": ck["cert_elapsed_s"],
                            "fit_evals": ck["fit_evals"],
                            "cert_evals": ck["cert_evals"],
                            "mean_accept": ck["mean_accept"],
                        }
                    )

        # Multi-fold confirmation (Folds 1-4)
        for cfg_name, fold_dict in multifold_runs.items():
            for fold_idx, seed_dict in sorted(fold_dict.items()):
                if fold_idx == 0:
                    continue
                for s, srun in sorted(seed_dict.items()):
                    for ck in srun.get("checkpoint_certificates", []):
                        c = ck["certificate"]
                        writer.writerow(
                            {
                                "phase": "multifold_confirmation",
                                "fold": fold_idx,
                                "config_name": cfg_name,
                                "kernel": srun["kernel"],
                                "N": srun["N"],
                                "K": srun["K"],
                                "T": srun["T"],
                                "fit_seed": s,
                                "step": ck["step"],
                                "G_hat": c["G_hat"],
                                "R_hat": c["R_hat"],
                                "U_G": c["U_G"],
                                "U_G_simultaneous_ci": c.get("U_G_simultaneous_ci", float("nan")),
                                "rms_error_bound_plugin": c.get("rms_error_bound_plugin", float("nan")),
                                "rms_error_bound_upper": c.get("rms_error_bound_upper", float("nan")),
                                "bound_resolved": c["bound_resolved"],
                                "status": c.get("status", ""),
                                "rhat_median": c.get("rhat_median", float("nan")),
                                "rhat_max": c.get("rhat_max", float("nan")),
                                "ess_median": c.get("ess_median", float("nan")),
                                "min_lower_endpoint": c["min_lower_endpoint"],
                                "dist_to_ref": c.get("dist_to_ref", float("nan")),
                                "fit_elapsed_s": ck["fit_elapsed_s"],
                                "cert_elapsed_s": ck["cert_elapsed_s"],
                                "fit_evals": ck["fit_evals"],
                                "cert_evals": ck["cert_evals"],
                                "mean_accept": ck["mean_accept"],
                            }
                        )

    # 2. Save frozen z vectors NPZ
    z_Arrays: Dict[str, np.ndarray] = {}
    for cfg_name, seed_dict in fold0_runs.items():
        safe_cfg = (
            cfg_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(",", "")
            .replace("=", "")
            .replace("+", "plus")
        )
        for s, srun in sorted(seed_dict.items()):
            z_stack = np.stack([ck["z"] for ck in srun["checkpoints"]], axis=0)
            z_Arrays[f"fold0_{safe_cfg}_seed{s}_all_checkpoints"] = z_stack
            z_Arrays[f"fold0_{safe_cfg}_seed{s}_final"] = srun["z_final"]

    for cfg_name, fold_dict in multifold_runs.items():
        safe_cfg = (
            cfg_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(",", "")
            .replace("=", "")
            .replace("+", "plus")
        )
        for fold_idx, seed_dict in sorted(fold_dict.items()):
            if fold_idx == 0:
                continue
            for s, srun in sorted(seed_dict.items()):
                z_stack = np.stack([ck["z"] for ck in srun["checkpoints"]], axis=0)
                z_Arrays[f"fold{fold_idx}_{safe_cfg}_seed{s}_all_checkpoints"] = z_stack
                z_Arrays[f"fold{fold_idx}_{safe_cfg}_seed{s}_final"] = srun["z_final"]

    np.savez_compressed(RESULTS_DIR / "mile_outer_frozen_z_vectors.npz", **z_Arrays)

    # 3. Summary JSON
    summary_payload = {
        "experiment": "MILE_EFP_outer_iterations",
        "parameters": {
            "p_probes": 54613,
            "d_unconstrained": 109228,
            "lambda_rule": "10 * sqrt(n)",
            "z0": 0.5,
            "alpha_t_rule": "2 / (t + 20)",
            "T_outer_iterations": 20000,
            "checkpoint_every": 1000,
            "num_checkpoints": 20,
            "fit_seeds": [11, 29, 47],
        },
        "elapsed_total_s": elapsed_total_s,
        "archived_efp_ghmc_fold0_reference": archived_ref.get("archived_efp_ghmc_fold0"),
        "fold0_ranking": fold0_ranking,
        "multifold_confirmation": multifold_summary,
    }
    with open(RESULTS_DIR / "mile_outer_summary.json", "w", encoding="utf-8") as f:
        json.dump(_json_clean(summary_payload), f, indent=2)


def run_single_config_on_fold(
    cfg_spec: Dict[str, Any],
    model: RegularizedHorseshoeLogisticModel,
    prims: Dict[str, Any],
    samplers: Dict[str, Any],
    y_test: np.ndarray,
    fold_idx: int,
    z_ref: Optional[np.ndarray],
    fit_seeds: Sequence[int] = (11, 29, 47),
    T: int = 20000,
    checkpoint_every: int = 1000,
) -> Dict[int, Dict[str, Any]]:
    """Run one kernel configuration across fit_seeds and evaluate all 20 checkpoints + test NLL."""
    kernel = cfg_spec["kernel"]
    N = int(cfg_spec["N"])
    K = int(cfg_spec["K"])
    cfg_name = f"{kernel} (N={N}, K={K})"
    safe_cfg = (
        cfg_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
        .replace("=", "")
        .replace("+", "plus")
    )
    cache_dir = RESULTS_DIR / "outer_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"fold{fold_idx}_{safe_cfg}_T{T}_ckpt{checkpoint_every}.pkl"
    if cache_file.exists():
        print(f"\n>>> [Fold {fold_idx}] Loading cached {cfg_name} from {cache_file.name}...", flush=True)
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    print(
        f"\n>>> [Fold {fold_idx}] Running {cfg_name} for T={T} outer steps (seeds={list(fit_seeds)})...",
        flush=True,
    )
    t0 = time.perf_counter()
    if kernel == "GHMC+MEADS":
        seed_runs = run_efp_ghmc_meads_multi_seed(
            model=model,
            fold=fold_idx,
            fit_seeds=fit_seeds,
            N=N,
            K_sweeps=K,
            T=T,
            checkpoint_every=checkpoint_every,
            prims=prims,
        )
    elif kernel == "Blocked-ESS":
        seed_runs = run_efp_blocked_ess_multi_seed(
            model=model,
            fold=fold_idx,
            fit_seeds=fit_seeds,
            N=N,
            K_sweeps=K,
            T=T,
            checkpoint_every=checkpoint_every,
            prims=prims,
        )
    elif kernel == "PT-GHMC+MEADS":
        seed_runs = run_efp_pt_ghmc_meads_multi_seed(
            model=model,
            fold=fold_idx,
            fit_seeds=fit_seeds,
            N=N,
            K_sweeps=K,
            T=T,
            checkpoint_every=checkpoint_every,
            prims=prims,
        )
    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    fit_dt = time.perf_counter() - t0
    print(
        f"    [Fold {fold_idx}] {cfg_name} EFP fitting finished in {fit_dt:.1f}s. Evaluating 20 checkpoints/seed...",
        flush=True,
    )

    num_cks = T // checkpoint_every
    for s in sorted(seed_runs.keys()):
        t_ev0 = time.perf_counter()
        evaluate_seed_run_checkpoints_and_predictions(
            seed_run=seed_runs[s],
            samplers=samplers,
            y_test=y_test,
            z_ref=z_ref,
            num_checkpoints_in_family=num_cks,
        )
        ev_dt = time.perf_counter() - t_ev0
        cks_cert = seed_runs[s]["checkpoint_certificates"]
        ghats = [c["certificate"]["G_hat"] for c in cks_cert]
        ugs = [c["certificate"]["U_G"] for c in cks_cert]
        n_res = sum(1 for c in cks_cert if c["certificate"]["bound_resolved"])
        nll_p = seed_runs[s]["predictions"]["nll_pooled"]
        print(
            f"    [Fold {fold_idx} | Seed {s}] cert_eval={ev_dt:.1f}s | "
            f"G_hat(1k->20k): {ghats[0]:.6f} -> {ghats[-1]:.6f} (min={min(ghats):.6f}) | "
            f"min_U_G={np.nanmin(ugs) if any( np.isfinite(ugs) ) else float('nan'):.6f} "
            f"(resolved={n_res}/{num_cks}) | test_NLL={nll_p:.4f}",
            flush=True,
        )
        seed_runs[s].pop("theta_final", None)
        if "pred_key" in seed_runs[s]:
            seed_runs[s]["pred_key"] = np.asarray(seed_runs[s]["pred_key"])

    with open(cache_file, "wb") as f:
        pickle.dump(seed_runs, f)

    gc.collect()
    return seed_runs


def generate_all_figures(
    fold0_runs: Dict[str, Dict[int, Dict[str, Any]]],
    fold0_ranking: Dict[str, Any],
    multifold_runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]],
    multifold_summary: Dict[str, Any],
) -> List[str]:
    """Generate publication-quality PDF/PNG figures for Orders 1, 2, 3, and Multi-Fold Confirmation."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
        }
    )
    seeds = [11, 29, 47]

    # 1. Order 1 Figure: GHMC+MEADS (N=32, K in {1, 4, 16}) G_hat and U_G by iteration per seed
    order1_cfgs = [
        ("GHMC+MEADS (N=32, K=1)", "#1f77b4", "-"),
        ("GHMC+MEADS (N=32, K=4)", "#ff7f0e", "--"),
        ("GHMC+MEADS (N=32, K=16)", "#2ca02c", "-."),
    ]
    if all(c[0] in fold0_runs for c in order1_cfgs):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=True)
        for idx, s in enumerate(seeds):
            ax = axes[idx]
            for cfg_name, color, ls in order1_cfgs:
                cks = fold0_runs[cfg_name][s]["checkpoint_certificates"]
                steps = [ck["step"] / 1000.0 for ck in cks]
                ghats = [ck["certificate"]["G_hat"] for ck in cks]
                ugs = [ck["certificate"].get("U_G_simultaneous_ci", float("nan")) for ck in cks]
                ax.plot(steps, ghats, label=f"{cfg_name} ($\\widehat{{G}}$)", color=color, linestyle=ls, linewidth=1.8, marker="o", markersize=3.5)
                ax.plot(steps, ugs, color=color, linestyle=":", linewidth=1.1, alpha=0.75)
            ax.axhline(1e-3, color="crimson", linestyle="--", linewidth=1.0, alpha=0.8, label="Threshold $10^{-3}$")
            ax.axhline(5e-5, color="darkred", linestyle=":", linewidth=1.0, alpha=0.8, label="Threshold $5\\times 10^{-5}$")
            ax.set_yscale("log")
            ax.set_xlabel("Outer iteration $t$ ($\\times 10^3$)")
            if idx == 0:
                ax.set_ylabel("Normalized PrO gap $\\widehat{G}(z_t)$ (solid) & $U_G(z_t)$ (dotted)")
            ax.set_title(f"Fold 0 · Fit Seed {s}")
            ax.grid(True, which="both", alpha=0.25)
            if idx == 0:
                ax.legend(loc="upper right", framealpha=0.9)
        fig.suptitle("Order 1 (Improve Mixing): GHMC+MEADS with $N=32, K \\in \\{1, 4, 16\\}$ ($T=20,000$)", y=1.02, fontweight="bold")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = FIGURES_DIR / f"fig_mile_outer_order1_mixing.{ext}"
            fig.savefig(p, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    # 2. Order 2 Figure: Kernels at N=32, K=4 (GHMC+MEADS vs Blocked-ESS vs PT-GHMC+MEADS)
    order2_cfgs = [
        ("GHMC+MEADS (N=32, K=4)", "#ff7f0e", "-"),
        ("Blocked-ESS (N=32, K=4)", "#d62728", "--"),
        ("PT-GHMC+MEADS (N=32, K=4)", "#9467bd", "-."),
    ]
    if all(c[0] in fold0_runs for c in order2_cfgs):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=True)
        for idx, s in enumerate(seeds):
            ax = axes[idx]
            for cfg_name, color, ls in order2_cfgs:
                cks = fold0_runs[cfg_name][s]["checkpoint_certificates"]
                steps = [ck["step"] / 1000.0 for ck in cks]
                ghats = [ck["certificate"]["G_hat"] for ck in cks]
                ugs = [ck["certificate"].get("U_G_simultaneous_ci", float("nan")) for ck in cks]
                ax.plot(steps, ghats, label=f"{cfg_name}", color=color, linestyle=ls, linewidth=1.8, marker="s", markersize=3.5)
                ax.plot(steps, ugs, color=color, linestyle=":", linewidth=1.1, alpha=0.75)
            ax.axhline(1e-3, color="crimson", linestyle="--", linewidth=1.0, alpha=0.8, label="Threshold $10^{-3}$")
            ax.axhline(5e-5, color="darkred", linestyle=":", linewidth=1.0, alpha=0.8, label="Threshold $5\\times 10^{-5}$")
            ax.set_yscale("log")
            ax.set_xlabel("Outer iteration $t$ ($\\times 10^3$)")
            if idx == 0:
                ax.set_ylabel("Normalized PrO gap $\\widehat{G}(z_t)$ (solid) & $U_G(z_t)$ (dotted)")
            ax.set_title(f"Fold 0 · Fit Seed {s}")
            ax.grid(True, which="both", alpha=0.25)
            if idx == 0:
                ax.legend(loc="upper right", framealpha=0.9)
        fig.suptitle("Order 2 (Test New Kernels): GHMC+MEADS vs Blocked-ESS vs PT-GHMC+MEADS at $N=32, K=4$", y=1.02, fontweight="bold")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = FIGURES_DIR / f"fig_mile_outer_order2_kernels.{ext}"
            fig.savefig(p, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    # 3. Order 3 Figure: Particle Count N=128, K=4 vs N=32, K=4 across all 3 kernels
    order3_cfgs = [
        ("GHMC+MEADS (N=32, K=4)", "#ff7f0e", "--"),
        ("GHMC+MEADS (N=128, K=4)", "#ff7f0e", "-"),
        ("Blocked-ESS (N=32, K=4)", "#d62728", "--"),
        ("Blocked-ESS (N=128, K=4)", "#d62728", "-"),
        ("PT-GHMC+MEADS (N=32, K=4)", "#9467bd", "--"),
        ("PT-GHMC+MEADS (N=128, K=4)", "#9467bd", "-"),
    ]
    if all(c[0] in fold0_runs for c in order3_cfgs):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), sharey=True)
        for idx, s in enumerate(seeds):
            ax = axes[idx]
            for cfg_name, color, ls in order3_cfgs:
                cks = fold0_runs[cfg_name][s]["checkpoint_certificates"]
                steps = [ck["step"] / 1000.0 for ck in cks]
                ghats = [ck["certificate"]["G_hat"] for ck in cks]
                lw = 2.0 if "N=128" in cfg_name else 1.2
                mk = "o" if "N=128" in cfg_name else None
                ax.plot(steps, ghats, label=cfg_name, color=color, linestyle=ls, linewidth=lw, marker=mk, markersize=3.0)
            ax.axhline(1e-3, color="crimson", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.axhline(5e-5, color="darkred", linestyle=":", linewidth=1.0, alpha=0.8)
            ax.set_yscale("log")
            ax.set_xlabel("Outer iteration $t$ ($\\times 10^3$)")
            if idx == 0:
                ax.set_ylabel("Normalized PrO gap $\\widehat{G}(z_t)$")
            ax.set_title(f"Fold 0 · Fit Seed {s}")
            ax.grid(True, which="both", alpha=0.25)
            if idx == 0:
                ax.legend(loc="upper right", framealpha=0.9, fontsize=7.8)
        fig.suptitle("Order 3 (Particle Count $N=128$ vs $N=32$ at $K=4$): $\\widehat{G}(z_t)$ Trajectories by Seed", y=1.02, fontweight="bold")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = FIGURES_DIR / f"fig_mile_outer_order3_particles.{ext}"
            fig.savefig(p, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    # 4. Multi-fold Confirmation & Held-Out NLL Figure
    if multifold_runs:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
        ax0, ax1 = axes

        colors_mf = ["#ff7f0e", "#d62728", "#1f77b4", "#2ca02c"]
        for c_idx, (cfg_name, fold_dict) in enumerate(multifold_runs.items()):
            color = colors_mf[c_idx % len(colors_mf)]
            all_fold_curves = []
            steps_ref = None
            for f_idx, seed_dict in sorted(fold_dict.items()):
                for s, srun in sorted(seed_dict.items()):
                    cks = srun["checkpoint_certificates"]
                    steps_ref = [ck["step"] / 1000.0 for ck in cks]
                    all_fold_curves.append([ck["certificate"]["G_hat"] for ck in cks])
            arr = np.asarray(all_fold_curves, dtype=np.float64)
            med_curve = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)
            ax0.plot(steps_ref, med_curve, label=f"{cfg_name} (median across folds/seeds)", color=color, linewidth=2.0, marker="o", markersize=3.5)
            ax0.fill_between(steps_ref, q25, q75, color=color, alpha=0.2)

        ax0.axhline(1e-3, color="crimson", linestyle="--", linewidth=1.0, label="Threshold $10^{-3}$")
        ax0.set_yscale("log")
        ax0.set_xlabel("Outer iteration $t$ ($\\times 10^3$)")
        ax0.set_ylabel("Normalized PrO gap $\\widehat{G}(z_t)$")
        ax0.set_title("5-Fold Confirmation: $\\widehat{G}(z_t)$ Median & IQR (15 Runs/Config)")
        ax0.grid(True, which="both", alpha=0.25)
        ax0.legend(loc="upper right", framealpha=0.9)

        # Panel B: 5-Fold Pooled Held-Out NLL comparison
        pooled_res = multifold_summary.get("pooled_stage1_methods", {})
        if pooled_res:
            names = list(pooled_res.keys())
            nlls = [pooled_res[k]["nll_pooled"] for k in names]
            c13s = [pooled_res[k]["nll_c13"] for k in names]
            c14s = [pooled_res[k]["nll_c14"] for k in names]
            x = np.arange(len(names))
            w = 0.26
            ax1.bar(x - w, nlls, width=w, label="Pooled ($n=399$)", color="#1f77b4")
            ax1.bar(x, c13s, width=w, label="C13 ($n=350$)", color="#2ca02c")
            ax1.bar(x + w, c14s, width=w, label="C14 ($n=49$)", color="#d62728")
            ax1.set_xticks(x)
            ax1.set_xticklabels(names, rotation=20, ha="right")
            ax1.set_ylabel("Held-out Negative Log-Likelihood (NLL)")
            ax1.set_title("5-Fold Stage I Held-Out Predictive NLL ($n=399$)")
            ax1.grid(True, axis="y", alpha=0.25)
            ax1.legend(loc="upper right", framealpha=0.9)

        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = FIGURES_DIR / f"fig_mile_outer_multifold_confirmation.{ext}"
            fig.savefig(p, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MILE EFP outer-iteration convergence study.")
    parser.add_argument("--T", type=int, default=20000, help="Total outer iterations per run.")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Outer steps between saved z checkpoints.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47], help="Fit seeds.")
    args = parser.parse_args()

    t_start_all = time.perf_counter()
    T = int(args.T)
    ckpt_every = int(args.checkpoint_every)
    fit_seeds = tuple(int(s) for s in args.seeds)

    archived_ref = load_archived_mile_reference()

    # Prepare Fold 0
    print("=== Preparing Stage I Fold 0 (full whole-genome p=54,613 probes) ===", flush=True)
    fold0_data = prepare_stage1_fold(fold=0, mode="full")
    model0 = RegularizedHorseshoeLogisticModel(fold0_data["X_train"], fold0_data["y_train"])
    prims0 = make_fold_primitives(model0, fold0_data["X_test"])
    samplers0 = build_frozen_cert_and_pred_samplers(model0, prims0)
    z_ref0 = archived_ref["z_ref_by_fold"].get(0, None)

    # All 8 configurations across Orders 1, 2, 3 on Fold 0
    fold0_specs = [
        # Order 1: Improve mixing (GHMC+MEADS, N=32, K in {1, 4, 16})
        {"order": 1, "kernel": "GHMC+MEADS", "N": 32, "K": 1},
        {"order": 1, "kernel": "GHMC+MEADS", "N": 32, "K": 4},
        {"order": 1, "kernel": "GHMC+MEADS", "N": 32, "K": 16},
        # Order 2: Test new kernels at N=32, K=4
        {"order": 2, "kernel": "Blocked-ESS", "N": 32, "K": 4},
        {"order": 2, "kernel": "PT-GHMC+MEADS", "N": 32, "K": 4},
        # Order 3: Test particle count at N=128, K=4
        {"order": 3, "kernel": "GHMC+MEADS", "N": 128, "K": 4},
        {"order": 3, "kernel": "Blocked-ESS", "N": 128, "K": 4},
        {"order": 3, "kernel": "PT-GHMC+MEADS", "N": 128, "K": 4},
    ]

    fold0_runs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    fold0_ranking: Dict[str, Any] = {}
    multifold_runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {}
    multifold_summary: Dict[str, Any] = {}

    for spec in fold0_specs:
        cfg_name = f"{spec['kernel']} (N={spec['N']}, K={spec['K']})"
        seed_runs = run_single_config_on_fold(
            cfg_spec=spec,
            model=model0,
            prims=prims0,
            samplers=samplers0,
            y_test=fold0_data["y_test"],
            fold_idx=0,
            z_ref=z_ref0,
            fit_seeds=fit_seeds,
            T=T,
            checkpoint_every=ckpt_every,
        )
        fold0_runs[cfg_name] = seed_runs
        fold0_ranking = summarize_and_rank_configurations(fold0_runs)
        save_incremental_artifacts(
            fold0_runs=fold0_runs,
            fold0_ranking=fold0_ranking,
            multifold_runs=multifold_runs,
            multifold_summary=multifold_summary,
            archived_ref=archived_ref,
            elapsed_total_s=time.perf_counter() - t_start_all,
        )

    print("\n=== Fold 0 Decision-Rule Ranking Across All 8 Configurations ===", flush=True)
    for r_idx, cname in enumerate(fold0_ranking["ranked_config_names"], start=1):
        cinfo = fold0_ranking["configs"][cname]
        print(
            f"  Rank {r_idx}: {cname} | "
            f"med_iter(U_G<=1e-3)={cinfo['median_iter_U_G_le_1e3']} | "
            f"med_iter(U_G<=5e-5)={cinfo['median_iter_U_G_le_5e5']} | "
            f"med_iter(G_hat<=1e-3)={cinfo['median_iter_G_hat_le_1e3']} | "
            f"min_G_hat={cinfo['min_G_hat_mean']:.6f} | "
            f"term_G_hat={cinfo['terminal_G_hat_mean']:.6f} | "
            f"unresolved_flag={cinfo['unresolved_certificate_flag']} | "
            f"Fold0_NLL={cinfo['nll_pooled_mean']:.4f}",
            flush=True,
        )

    # Select leading configurations for Folds 1-4 confirmation alongside GHMC+MEADS (N=32, K=4)
    baseline_cfg_name = "GHMC+MEADS (N=32, K=4)"
    baseline_spec = {"kernel": "GHMC+MEADS", "N": 32, "K": 4}

    # Find leading N=32 alternative kernel and overall top-ranked configuration
    top_ranked_name = fold0_ranking["ranked_config_names"][0]
    confirm_specs: List[Dict[str, Any]] = [baseline_spec]
    for spec in fold0_specs:
        cname = f"{spec['kernel']} (N={spec['N']}, K={spec['K']})"
        if cname == top_ranked_name and cname != baseline_cfg_name:
            confirm_specs.append(spec)
            break

    # Also confirm both N=32, K=4 alternative kernels (PT-GHMC+MEADS and Blocked-ESS) across all folds
    for alt_name in ("PT-GHMC+MEADS (N=32, K=4)", "Blocked-ESS (N=32, K=4)"):
        for spec in fold0_specs:
            cname = f"{spec['kernel']} (N={spec['N']}, K={spec['K']})"
            if cname == alt_name and all(
                f"{s['kernel']} (N={s['N']}, K={s['K']})" != cname for s in confirm_specs
            ):
                confirm_specs.append(spec)

    print(
        "\n=== Confirming Leading Configurations Alongside GHMC+MEADS on Remaining Folds (Folds 1-4) ===",
        flush=True,
    )
    for spec in confirm_specs:
        cname = f"{spec['kernel']} (N={spec['N']}, K={spec['K']})"
        multifold_runs[cname] = {0: fold0_runs[cname]}

    del model0, prims0, samplers0
    gc.collect()
    jax.clear_caches()

    fold_datasets = {0: fold0_data}
    for fold_idx in range(1, 5):
        f_data = prepare_stage1_fold(fold=fold_idx, mode="full")
        fold_datasets[fold_idx] = f_data
        m_fold = RegularizedHorseshoeLogisticModel(f_data["X_train"], f_data["y_train"])
        p_fold = make_fold_primitives(m_fold, f_data["X_test"])
        s_fold = build_frozen_cert_and_pred_samplers(m_fold, p_fold)
        z_ref_fold = archived_ref["z_ref_by_fold"].get(fold_idx, None)

        for spec in confirm_specs:
            cname = f"{spec['kernel']} (N={spec['N']}, K={spec['K']})"
            s_runs = run_single_config_on_fold(
                cfg_spec=spec,
                model=m_fold,
                prims=p_fold,
                samplers=s_fold,
                y_test=f_data["y_test"],
                fold_idx=fold_idx,
                z_ref=z_ref_fold,
                fit_seeds=fit_seeds,
                T=T,
                checkpoint_every=ckpt_every,
            )
            multifold_runs[cname][fold_idx] = s_runs
            save_incremental_artifacts(
                fold0_runs=fold0_runs,
                fold0_ranking=fold0_ranking,
                multifold_runs=multifold_runs,
                multifold_summary=multifold_summary,
                archived_ref=archived_ref,
                elapsed_total_s=time.perf_counter() - t_start_all,
            )

        del m_fold, p_fold, s_fold
        gc.collect()
        jax.clear_caches()

    # Score pooled 5-fold (n=399) held-out posterior predictive NLL and patient-level CSV
    pat_csv_path = RESULTS_DIR / "mile_outer_patient_predictions.csv"
    pat_fields = [
        "config_name",
        "fold",
        "sample_id",
        "y_true",
        "subtype",
        "p_c14_mean",
        "patient_nll_seed_avg",
        "nll_seed11",
        "nll_seed29",
        "nll_seed47",
    ]
    pooled_methods_summary: Dict[str, Any] = {}
    method_patient_records: Dict[str, List[Dict[str, Any]]] = {}

    with open(pat_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pat_fields)
        writer.writeheader()

        for cname, fold_dict in multifold_runs.items():
            recs_c: List[Dict[str, Any]] = []
            per_fold_ranking: Dict[str, Any] = {}
            all_min_g = []
            all_term_g = []
            all_ug_1e3 = []

            for f_idx in range(5):
                f_data = fold_datasets[f_idx]
                s_dict = fold_dict[f_idx]
                f_rank = summarize_and_rank_configurations({cname: s_dict})["configs"][cname]
                per_fold_ranking[str(f_idx)] = f_rank
                all_min_g.append(f_rank["min_G_hat_mean"])
                all_term_g.append(f_rank["terminal_G_hat_mean"])
                all_ug_1e3.extend(list(f_rank["first_step_U_G_le_1e3_by_seed"].values()))

                y_te = np.asarray(f_data["y_test"], dtype=np.int64)
                sid_te = f_data["test_gsms"]

                p_stack = np.stack([s_dict[s]["predictions"]["prob_c14"] for s in fit_seeds], axis=0)
                nll_stack = np.stack([s_dict[s]["predictions"]["patient_nll"] for s in fit_seeds], axis=0)
                p_mean = np.mean(p_stack, axis=0)
                # Score seed-averaged posterior predictive probability and seed-averaged NLL
                nll_mean = np.mean(nll_stack, axis=0)

                for i in range(len(y_te)):
                    row = {
                        "config_name": cname,
                        "fold": f_idx,
                        "sample_id": str(sid_te[i]),
                        "y_true": int(y_te[i]),
                        "subtype": "C14" if int(y_te[i]) == 1 else "C13",
                        "p_c14_mean": float(p_mean[i]),
                        "patient_nll_seed_avg": float(nll_mean[i]),
                        "nll_seed11": float(nll_stack[0, i]),
                        "nll_seed29": float(nll_stack[1, i]) if len(fit_seeds) > 1 else float(nll_stack[0, i]),
                        "nll_seed47": float(nll_stack[2, i]) if len(fit_seeds) > 2 else float(nll_stack[0, i]),
                    }
                    writer.writerow(row)
                    recs_c.append(row)

            method_patient_records[cname] = recs_c
            nlls_all = np.asarray([r["patient_nll_seed_avg"] for r in recs_c], dtype=np.float64)
            probs_all = np.clip(np.asarray([r["p_c14_mean"] for r in recs_c], dtype=np.float64), 1e-15, 1.0 - 1e-15)
            ys_all = np.asarray([r["y_true"] for r in recs_c], dtype=np.int64)
            nlls_prob_avg = -ys_all * np.log(probs_all) - (1 - ys_all) * np.log(1.0 - probs_all)
            pooled_methods_summary[cname] = {
                "n_patients": int(len(nlls_all)),
                "nll_pooled": float(np.mean(nlls_all)),
                "nll_c13": float(np.mean(nlls_all[ys_all == 0])),
                "nll_c14": float(np.mean(nlls_all[ys_all == 1])),
                "nll_pooled_from_seed_avg_prob": float(np.mean(nlls_prob_avg)),
                "nll_c13_from_seed_avg_prob": float(np.mean(nlls_prob_avg[ys_all == 0])),
                "nll_c14_from_seed_avg_prob": float(np.mean(nlls_prob_avg[ys_all == 1])),
                "mean_min_G_hat_across_5_folds": float(np.mean(all_min_g)),
                "mean_terminal_G_hat_across_5_folds": float(np.mean(all_term_g)),
                "median_iter_U_G_le_1e3_across_15_runs": float(np.median(all_ug_1e3)),
                "per_fold": per_fold_ranking,
            }

    # Include archived Stage I baselines in pooled_methods_summary for direct comparison
    if "archived_stage1_pooled" in archived_ref:
        for bname in ("EFP-GHMC", "Newton", "OrdinaryBayes", "Prevalence"):
            if bname in archived_ref["archived_stage1_pooled"]:
                binfo = archived_ref["archived_stage1_pooled"][bname]
                pooled_methods_summary[f"Archived {bname}"] = {
                    "n_patients": 399,
                    "nll_pooled": float(binfo["nll_pooled"]),
                    "nll_c13": float(binfo["nll_c13"]),
                    "nll_c14": float(binfo["nll_c14"]),
                }

    multifold_summary = {
        "confirmed_configs": [f"{s['kernel']} (N={s['N']}, K={s['K']})" for s in confirm_specs],
        "pooled_stage1_methods": pooled_methods_summary,
    }

    save_incremental_artifacts(
        fold0_runs=fold0_runs,
        fold0_ranking=fold0_ranking,
        multifold_runs=multifold_runs,
        multifold_summary=multifold_summary,
        archived_ref=archived_ref,
        elapsed_total_s=time.perf_counter() - t_start_all,
    )

    figs = generate_all_figures(
        fold0_runs=fold0_runs,
        fold0_ranking=fold0_ranking,
        multifold_runs=multifold_runs,
        multifold_summary=multifold_summary,
    )
    print(f"\n=== Generated {len(figs)} figure files in {FIGURES_DIR} ===", flush=True)
    print(f"=== Total elapsed wall time: {time.perf_counter() - t_start_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
