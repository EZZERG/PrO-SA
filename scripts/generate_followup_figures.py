#!/usr/bin/env python3
"""Generate diagnostic figures for the PrO-EFP follow-up analysis and repair suite
(markdowns/EFP-run-analysis.md §1–§4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nn" / "two_stream"
FIGURES_DIR = REPO_ROOT / "figures" / "nn" / "two_stream"


def _load(name: str) -> Dict[str, Any]:
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_all_followup_figures(seed: int = 11) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = _load(f"followup_part1_reconciliations_seed{seed}.json")
    p2 = _load(f"followup_step1_tracker_replay_seed{seed}.json")
    p3 = _load(f"followup_step2_causal_forks_seed{seed}.json")
    p4 = _load(f"followup_step3_coupled_and_frozen_kernel_seed{seed}.json")
    j3_orig = _load(f"job3_coupled_runs_seed{seed}.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
    })

    # -------------------------------------------------------------------------
    # Fig 1: Warm NLL vs Accuracy Attribution & 16-Batch Gradient Alignment
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    attr_c = p1["nll_and_error_attribution"]["curve_1928"]
    attr_h = p1["nll_and_error_attribution"]["heldout_2048"]

    labels = ["Top 1% Worst\nExamples", "Top 5% Worst\nExamples", "Top 10% Worst\nExamples", "Misclassified\nShare (6.6%)", "Correct\nShare (93.4%)"]
    c_p24_vals = [
        attr_c["pass24_top1pct_share_of_dnll"] * 100.0,
        attr_c["pass24_top5pct_share_of_dnll"] * 100.0,
        attr_c["pass24_top10pct_share_of_dnll"] * 100.0,
        (attr_c["pass24_dnll_from_misclassified_examples"] / attr_c["pass24_mean_dnll"]) * 100.0,
        (attr_c["pass24_dnll_from_correct_examples"] / attr_c["pass24_mean_dnll"]) * 100.0,
    ]
    h_p24_vals = [
        attr_h["pass24_top1pct_share_of_dnll"] * 100.0,
        attr_h["pass24_top5pct_share_of_dnll"] * 100.0,
        attr_h["pass24_top10pct_share_of_dnll"] * 100.0,
        (attr_h["pass24_dnll_from_misclassified_examples"] / attr_h["pass24_mean_dnll"]) * 100.0,
        (attr_h["pass24_dnll_from_correct_examples"] / attr_h["pass24_mean_dnll"]) * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, c_p24_vals, width=w, label="curve_1928 (ΔNLL=+0.0583, ΔAcc=+0.36%)", color="#2b5c8f")
    axes[0].bar(x + w / 2, h_p24_vals, width=w, label="heldout_2048 (ΔNLL=+0.0799, ΔAcc=+0.39%)", color="#d95f02")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Share of Total Pass-24 NLL Increase (%)")
    axes[0].set_title("§1 Warm NLL Rise Attribution (Pass 0 → Pass 24)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right")

    gv = p1["tracker_16batch_gradient_variability"]
    gv_keys = [
        "cold_psi0_toward_cold_p1_bank",
        "cold_psi0_toward_warm_bank",
        "warm_bank0_toward_warm_bank",
        "warm_psi0_toward_cold_p1_bank",
        "warm_psi0_toward_warm_bank",
    ]
    gv_labels = [
        "Cold ψ₀ → Cold P1\n(fc2=0, K=16)",
        "Cold ψ₀ → Warm\n(fc2=0, K=16)",
        "Warm θ₀ → Warm\n(stationary)",
        "Warm ψ₀ → Cold P1\n(moved)",
        "Warm ψ₀ → Warm\n(post-distill)",
    ]
    cos_vals = [gv[k]["mean_cosine_to_16batch_mean"] for k in gv_keys]
    rel_vars = [gv[k]["relative_variance_tr_cov_over_norm_sq"] for k in gv_keys]
    x2 = np.arange(len(gv_keys))
    ax2_r = axes[1].twinx()
    b1 = axes[1].bar(x2 - w / 2, cos_vals, width=w, color="#1b9e77", label="Mean cos(g_k, g_16)")
    b2 = ax2_r.bar(x2 + w / 2, rel_vars, width=w, color="#7570b3", alpha=0.8, label="Rel. Var Tr(Σ)/||g||²")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(gv_labels, fontsize=8.5)
    axes[1].set_ylabel("Cosine Alignment to 16-Batch Mean", color="#1b9e77")
    ax2_r.set_ylabel("Relative Variance Tr(Σ)/||g_16||²", color="#7570b3")
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].set_title("§2 16-Batch Tracker Gradient Signal-to-Noise at Fixed States")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followup_fig1_warm_nll_error_attribution.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: Frozen-Particle Tracker Replay & Repair Matrix (§4.1 & §4.2)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    cold_rows = p2["cold_replay_toward_cold_p1_bank"]
    sel_tags = [
        "selected_old_s1_lr0.1",
        "rescaled_s1_lr0.5",
        "rescaled_s1_lr1.0",
        "batch_avg_s1_K4_lr1.0",
        "batch_avg_s1_K8_lr1.0",
        "seq_s2_K1_lr0.5",
        "seq_s4_K1_lr0.55",
        "repaired_seq_s6_K1_lr0.45",
        "seq_s8_K1_lr0.40",
    ]
    tag_map = {r["tag"]: r for r in cold_rows}
    c_labels = [
        "s=1, lr=0.1\n(Old)",
        "s=1, lr=0.5\n(Rescale)",
        "s=1, lr=1.0\n(Rescale)",
        "s=1, K=4\nlr=1.0",
        "s=1, K=8\nlr=1.0",
        "s=2, K=1\nlr=0.50",
        "s=4, K=1\nlr=0.55",
        "s=6, K=1\nlr=0.45*",
        "s=8, K=1\nlr=0.40",
    ]
    c_P = [tag_map[t]["splits"]["heldout_2048"]["P"] for t in sel_tags]
    c_E = [tag_map[t]["splits"]["heldout_2048"]["E"] for t in sel_tags]
    c_low = [tag_map[t]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"] for t in sel_tags]

    xc = np.arange(len(sel_tags))
    w3 = 0.27
    axes[0].bar(xc - w3, c_P, width=w3, label="Progress P ∈ [0.5, 1.5]", color="#2b5c8f")
    axes[0].bar(xc, c_E, width=w3, label="Rel. Residual E < 1.0", color="#d95f02")
    axes[0].bar(xc + w3, c_low, width=w3, label="Min Low-Decile Ratio ∈ [0.8, 1.25]", color="#1b9e77")
    axes[0].axhline(0.5, color="#2b5c8f", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[0].axhline(0.9, color="#1b9e77", linestyle=":", linewidth=1.0, alpha=0.8)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(c_labels, fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("Cold 12-Round Replay on heldout_2048 (cold_ψ₀ → cold_p1)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8)

    # Panel B: Warm 12-Round Replay Hierarchy on moved endpoint (warm -> cold_p1_bank)
    w_single = p2["warm_replay_single_cnn_toward_cold_p1_bank"]
    w_anch = p2["warm_replay_anchored_mixture_repaired"]
    w_oracle = p2["warm_replay_oracle_logit_linear_bound"]

    w_items = [
        ("Single CNN\ns=1, lr=0.001\n(Old)", w_single[0]["splits"]["heldout_2048"]["P"], w_single[0]["splits"]["heldout_2048"]["E"], w_single[0]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
        ("Single CNN\ns=1, lr=0.05", w_single[1]["splits"]["heldout_2048"]["P"], w_single[1]["splits"]["heldout_2048"]["E"], w_single[1]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
        ("Single CNN\ns=4, lr=0.02", w_single[2]["splits"]["heldout_2048"]["P"], w_single[2]["splits"]["heldout_2048"]["E"], w_single[2]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
        ("Logit-Linear\nOracle Bound\n(Infinite Data)", w_oracle["heldout_2048"]["P"], w_oracle["heldout_2048"]["E"], 0.90),
        ("Anchored Mix\ns=6, lr=0.55", w_anch[0]["splits"]["heldout_2048"]["P"], w_anch[0]["splits"]["heldout_2048"]["E"], w_anch[0]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
        ("Anchored Mix\ns=10, lr=0.85\n(PASS)", w_anch[2]["splits"]["heldout_2048"]["P"], w_anch[2]["splits"]["heldout_2048"]["E"], w_anch[2]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
        ("Anchored Mix\ns=12, lr=0.80*\n(PASS)", w_anch[3]["splits"]["heldout_2048"]["P"], w_anch[3]["splits"]["heldout_2048"]["E"], w_anch[3]["heldout_2048_ratio_gate"]["min_frac_in_band_low_decile"]),
    ]
    xw = np.arange(len(w_items))
    axes[1].bar(xw - w3, [it[1] for it in w_items], width=w3, label="Progress P ∈ [0.5, 1.5]", color="#2b5c8f")
    axes[1].bar(xw, [min(it[2], 1.6) for it in w_items], width=w3, label="Rel. Residual E < 1.0 (capped 1.6)", color="#d95f02")
    axes[1].bar(xw + w3, [it[3] for it in w_items], width=w3, label="Min Low-Decile Ratio ∈ [0.8, 1.25]", color="#1b9e77")
    axes[1].axhline(0.5, color="#2b5c8f", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[1].axhline(1.0, color="#d95f02", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[1].set_xticks(xw)
    axes[1].set_xticklabels([it[0] for it in w_items], fontsize=8)
    axes[1].set_ylim(0, 1.65)
    axes[1].set_title("Warm 12-Round Replay on heldout_2048 (warm → cold_p1)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followup_fig2_tracker_replay_repair_matrix.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: Multiplicative Decomposition log(m/q) = log(m/z^a) + log(z^a/q)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    c_old_p = p1["cold_audit_decomposition"]["pass_decomposition"]
    w_old_p = p1["warm_audit_decomposition"]["pass_decomposition"]
    c_rep_p = p4["repaired_cold_coupled"]["pass_records"]
    w_rep_p = p4["repaired_warm_coupled"]["pass_records"]

    passes_x = [r["pass_idx"] for r in c_old_p]
    axes[0].plot(passes_x, [r["mean_log_m_over_q_all"] for r in c_old_p], "o--", color="#d95f02", alpha=0.65, label="Old Cold log(m/q)")
    axes[0].plot(passes_x, [r["mean_log_za_over_q_all"] for r in c_old_p], "s:", color="#d95f02", alpha=0.65, label="Old Cold log(z^a/q) [Tracker Error]")
    axes[0].plot(passes_x, [r["audit_mean_log_m_over_q_all"] for r in c_rep_p], "o-", color="#1b9e77", linewidth=2, label="Repaired Cold log(m/q)")
    axes[0].plot(passes_x, [r["audit_mean_log_za_over_q_all"] for r in c_rep_p], "s-", color="#2b5c8f", linewidth=2, label="Repaired Cold log(z^a/q) [Tracker Error]")
    axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].set_xlabel("Pass (54 rounds / 108 moves per pass)")
    axes[0].set_ylabel("Mean Log Ratio on audit_256")
    axes[0].set_title("Cold Multiplicative Decomposition: Old vs Repaired Tracker")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(passes_x, [r["mean_log_m_over_q_all"] for r in w_old_p], "o--", color="#d95f02", alpha=0.65, label="Old Warm log(m/q)")
    axes[1].plot(passes_x, [r["mean_log_za_over_q_all"] for r in w_old_p], "s:", color="#d95f02", alpha=0.65, label="Old Warm log(z^a/q) [Tracker Error]")
    axes[1].plot(passes_x, [r["audit_mean_log_m_over_q_all"] for r in w_rep_p], "o-", color="#1b9e77", linewidth=2, label="Repaired Warm log(m/q)")
    axes[1].plot(passes_x, [r["audit_mean_log_za_over_q_all"] for r in w_rep_p], "s-", color="#2b5c8f", linewidth=2, label="Repaired Warm log(z^a/q) [Tracker Error]")
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].set_xlabel("Pass (54 rounds / 108 moves per pass)")
    axes[1].set_ylabel("Mean Log Ratio on audit_256")
    axes[1].set_title("Warm Multiplicative Decomposition: Old vs Repaired Tracker")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followup_fig3_multiplicative_decomposition.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 4: 4-Pass Paired Causal Forks on Particles (§4.3)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    wf = p3["warm_paired_causal_forks"]
    cf = p3["cold_paired_causal_forks"]

    w_styles = [
        ("W1_failed_distilled_coupled_s1_lr0.001", "W1: Failed Distilled Coupled (s=1, lr=0.001)", "#d95f02", "o--"),
        ("W2_failed_distilled_frozen", "W2: Failed Distilled Frozen", "#e7298a", "s:"),
        ("W3_exact_frozen_warm_ensemble", "W3: Exact Frozen 8-Member Ensemble m_warm", "#7570b3", "^-."),
        ("W4_repaired_anchored_tracker_s12_lr0.80", "W4: Repaired Anchored Tracker (s=12, lr=0.80)", "#1b9e77", "o-"),
        ("W5_exact_online_arithmetic_history_shadow", "W5: Exact Online History Shadow z_t^a", "#2b5c8f", "d-"),
    ]
    for k_arm, lbl, col, fmt in w_styles:
        recs = wf[k_arm]["pass_records"]
        axes[0].plot([r["pass"] for r in recs], [r["curve_1928_mixture_nll"] for r in recs], fmt, color=col, linewidth=1.8, label=lbl)
    axes[0].set_xlabel("Pass (matched weights, particle batches, and noise keys)")
    axes[0].set_ylabel("Mixture Raw NLL on curve_1928")
    axes[0].set_title("Warm 4-Pass Paired Causal Fork on Particles")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    c_styles = [
        ("C1_original_understepped_tracker_s1_lr0.1", "C1: Under-Stepped Tracker (s=1, lr=0.1)", "#d95f02", "o--"),
        ("C2_repaired_single_cnn_tracker_s6_lr0.45", "C2: Repaired Single-CNN Tracker (s=6, lr=0.45)", "#1b9e77", "o-"),
        ("C3_exact_online_arithmetic_history_shadow", "C3: Exact Online History Shadow z_t^a", "#2b5c8f", "d-"),
    ]
    for k_arm, lbl, col, fmt in c_styles:
        recs = cf[k_arm]["pass_records"]
        axes[1].plot([r["pass"] for r in recs], [r["curve_1928_mixture_nll"] for r in recs], fmt, color=col, linewidth=2.0, label=lbl)
    axes[1].set_xlabel("Pass (matched weights, particle batches, and noise keys)")
    axes[1].set_ylabel("Mixture Raw NLL on curve_1928")
    axes[1].set_title("Cold 4-Pass Paired Causal Fork on Particles")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followup_fig4_paired_causal_forks.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 5: Repaired 24-Pass Coupled Run & 8-Pass Frozen-Kernel Refinement
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    c_orig_recs = j3_orig["cold_coupled"]["summary"]["pass_records"]
    w_orig_recs = j3_orig["warm_coupled"]["summary"]["pass_records"]
    c_rep_all = p4["repaired_cold_coupled"]["pass_records"]
    w_rep_all = p4["repaired_warm_coupled"]["pass_records"]

    axes[0].plot([r["pass"] for r in c_orig_recs], [r["curve_1928"]["mixture_nll"] for r in c_orig_recs], "o--", color="#d95f02", alpha=0.65, label="Old Cold Mixture NLL (s=1, lr=0.1)")
    axes[0].plot([r["pass"] for r in w_orig_recs], [r["curve_1928"]["mixture_nll"] for r in w_orig_recs], "s--", color="#e7298a", alpha=0.65, label="Old Warm Mixture NLL (distilled s=1)")
    axes[0].plot([r["pass"] for r in c_rep_all], [r["curve_1928_mixture_nll"] for r in c_rep_all], "o-", color="#2b5c8f", linewidth=2.0, label="Repaired Cold Mixture NLL (s=6, lr=0.45)")
    axes[0].plot([r["pass"] for r in w_rep_all], [r["curve_1928_mixture_nll"] for r in w_rep_all], "s-", color="#1b9e77", linewidth=2.0, label="Repaired Warm Mixture NLL (anchored s=12)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Pass (24 passes = 2,592 moves/particle)")
    axes[0].set_ylabel("Mixture Raw NLL on curve_1928 (log scale)")
    axes[0].set_title("24-Pass Coupled Trajectories: Original vs Repaired Trackers")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(loc="best", fontsize=8)

    fk = p4["extended_frozen_kernel"]
    for branch_key, lbl, col, fmt in [
        ("cold_eta", "Cold @ Frozen Repaired q (η=1.5e-4)", "#2b5c8f", "o-"),
        ("cold_half_eta", "Cold @ Frozen Repaired q (η/2=7.5e-5)", "#2b5c8f", "o--"),
        ("warm_eta", "Warm @ Frozen Repaired q (η=1.5e-4)", "#1b9e77", "s-"),
        ("warm_half_eta", "Warm @ Frozen Repaired q (η/2=7.5e-5)", "#1b9e77", "s--"),
    ]:
        recs = fk[branch_key]["pass_records"]
        axes[1].plot([r["physical_time_tau"] for r in recs], [r["curve_1928_mixture_nll"] for r in recs], fmt, color=col, linewidth=1.8, label=lbl)
    axes[1].axvline(0.0648, color="gray", linestyle=":", linewidth=1.0, label="Matched Physical Time τ=0.0648")
    axes[1].set_xlabel("Physical SGHMC Integration Time τ = moves × η")
    axes[1].set_ylabel("Mixture Raw NLL on curve_1928")
    axes[1].set_title("8-Pass Frozen-Denominator Step Refinement vs Physical Time τ")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followup_fig5_repaired_coupled_and_frozen_kernel.png")
    plt.close(fig)
    print(f"Saved 5 follow-up diagnostic figures to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_followup_figures()
