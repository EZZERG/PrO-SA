#!/usr/bin/env python3
"""Generate publication-grade diagnostic figures for the Pure PrO-EFP & OOD Calibration Suite
(Run P1, Run P2, and Run P3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nn" / "pure_pro_ood"
FIGURES_DIR = REPO_ROOT / "figures" / "nn" / "pure_pro_ood"


def _load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_p1_figure(p1: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 1: Run P1 In-Distribution Pure PrO-EFP vs Deep Ensembles (3-Seed Mean +/- Std)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Clean FashionMNIST Warm Start (Test NLL & Test Brier)
    s_a = p1["p1_a_warm_start_clean_fmnist"]["summary_3seed"]
    s_d = p1["p1_d_brier_pro_efp_clean_fmnist"]["summary_3seed"]
    methods_a = [
        ("D0 (Hold DE)", s_a["D0"]["test_10000"]),
        ("D1 (Cont DE)", s_a["D1"]["test_10000"]),
        ("D2 (Polyak DE)", s_a["D2"]["test_10000"]),
        ("Pure Log-PrO\n(Stein)", s_a["Pure_Log_PrO_EFP_Stein"]["test_10000"]),
        ("Pure Log-PrO\n(SGHMC)", s_a["Pure_Log_PrO_EFP_SGHMC"]["test_10000"]),
        ("Joint Pure\nPrO-SGHMC", s_a["Joint_Pure_PrO_SGHMC"]["test_10000"]),
        ("Pure Brier\nPrO-EFP", s_d["Brier_PrO_EFP_Warm"]["test_10000"]),
    ]
    labels_a = [m[0] for m in methods_a]
    nll_means = [m[1]["nll"]["mean"] for m in methods_a]
    nll_stds = [m[1]["nll"]["std"] for m in methods_a]
    brier_means = [m[1]["brier"]["mean"] for m in methods_a]
    brier_stds = [m[1]["brier"]["std"] for m in methods_a]

    x_a = np.arange(len(labels_a))
    w = 0.36
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    ax0.bar(x_a - w / 2, nll_means, yerr=nll_stds, width=w, capsize=3, color="#2b5c8f", label="Test NLL (left)")
    ax0_r.bar(x_a + w / 2, brier_means, yerr=brier_stds, width=w, capsize=3, color="#d95f02", alpha=0.85, label="Test Brier (right)")
    ax0.set_xticks(x_a)
    ax0.set_xticklabels(labels_a, fontsize=8, rotation=20, ha="right")
    ax0.set_ylim(0.19, 0.245)
    ax0_r.set_ylim(0.095, 0.125)
    ax0.set_ylabel("10k Test Mixture NLL (nats)", color="#2b5c8f")
    ax0_r.set_ylabel("10k Test Brier Score", color="#d95f02")
    ax0.set_title("(A) P1-A & P1-D: Warm-Start Clean FMNIST (10k Test)")
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: Clean FashionMNIST Cold Start (Unramped vs 6-Pass Ramp)
    s_b = p1["p1_b_cold_start_clean_fmnist"]["summary_3seed"]
    methods_b = [
        ("Cold DE\n(24ep)", s_b["Cold_DE_24ep"]),
        ("Pure Log-PrO\nStein (Unramp)", s_b["Pure_Log_PrO_EFP_Stein_Unramped"]),
        ("Pure Log-PrO\nStein (Ramp6)", s_b["Pure_Log_PrO_EFP_Stein_Ramp6"]),
        ("Pure Log-PrO\nSGHMC (Unramp)", s_b["Pure_Log_PrO_EFP_SGHMC_Unramped"]),
        ("Pure Log-PrO\nSGHMC (Ramp6)", s_b["Pure_Log_PrO_EFP_SGHMC_Ramp6"]),
        ("Pure Brier\nPrO (Cold)", s_d["Brier_PrO_EFP_Cold"]),
    ]
    labels_b = [m[0] for m in methods_b]
    val_nll_b = [m[1]["pooled_3976"]["nll"]["mean"] for m in methods_b]
    val_std_b = [m[1]["pooled_3976"]["nll"]["std"] for m in methods_b]
    test_nll_b = [m[1]["test_10000"]["nll"]["mean"] for m in methods_b]
    test_std_b = [m[1]["test_10000"]["nll"]["std"] for m in methods_b]

    x_b = np.arange(len(labels_b))
    ax1 = axes[1]
    ax1.bar(x_b - w / 2, val_nll_b, yerr=val_std_b, width=w, capsize=3, color="#1b9e77", label="Val NLL (pooled_3976)")
    ax1.bar(x_b + w / 2, test_nll_b, yerr=test_std_b, width=w, capsize=3, color="#7570b3", label="Test NLL (10,000)")
    ax1.set_xticks(x_b)
    ax1.set_xticklabels(labels_b, fontsize=8, rotation=20, ha="right")
    ax1.set_ylim(0.18, 0.32)
    ax1.set_ylabel("Mixture NLL (nats)")
    ax1.set_title("(B) P1-B & P1-D: Cold-Start Clean FMNIST (24 Passes)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Panel C: 4-Domain Heterogeneous FashionMNIST (Warm 12p Val NLL & Jensen Gap)
    s_c_warm = p1["p1_c_heterogeneous_4domain_fmnist"]["summary_3seed"]["warm_12pass"]
    methods_c = [
        ("Continued DE\n(Method A)", s_c_warm["Method_A_Continued_DE"]["pooled_3976"]),
        ("Pure Log-PrO\nStein (Method B)", s_c_warm["Method_B_Pure_PrO_EFP_Stein"]["pooled_3976"]),
        ("Pure Log-PrO\nSGHMC (Method B)", s_c_warm["Method_B_Pure_PrO_EFP_SGHMC"]["pooled_3976"]),
        ("Joint Pure PrO\nSGHMC (Method C)", s_c_warm["Method_C_Joint_Pure_PrO_SGHMC"]["pooled_3976"]),
    ]
    labels_c = [m[0] for m in methods_c]
    c_nll = [m[1]["nll"]["mean"] for m in methods_c]
    c_nll_std = [m[1]["nll"]["std"] for m in methods_c]
    c_jg = [m[1]["jensen_gap"]["mean"] for m in methods_c]
    c_jg_std = [m[1]["jensen_gap"]["std"] for m in methods_c]

    x_c = np.arange(len(labels_c))
    ax2 = axes[2]
    ax2_r = ax2.twinx()
    ax2.bar(x_c - w / 2, c_nll, yerr=c_nll_std, width=w, capsize=3, color="#2b5c8f", label="Pooled Val NLL")
    ax2_r.bar(x_c + w / 2, c_jg, yerr=c_jg_std, width=w, capsize=3, color="#e7298a", alpha=0.85, label="Jensen Gap")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(labels_c, fontsize=8.5, rotation=15, ha="right")
    ax2.set_ylim(0.24, 0.29)
    ax2_r.set_ylim(0.0, 0.25)
    ax2.set_ylabel("4-Domain Pooled Val NLL (nats)", color="#2b5c8f")
    ax2_r.set_ylabel("Empirical Jensen Gap (nats)", color="#e7298a")
    ax2.set_title("(C) P1-C: 4-Domain Heterogeneous FMNIST (Warm 12p)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fig_p1_pure_pro_vs_de_id.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_p2_fmnist_c_figure(p2: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 2: Run P2 Covariate-Shifted OOD on FashionMNIST-C (5 Corruptions x Severities {1,3,5})."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    s2 = p2["summary_3seed"]

    selected_preds = [
        ("D0_Warm_DE", "D0 (Warm DE)", "#555555", "--"),
        ("D2_WeightAvg_DE", "D2 (Polyak DE)", "#2b5c8f", "--"),
        ("Cold_DE_24ep", "Cold DE (24ep)", "#888888", ":"),
        ("Pure_Log_PrO_EFP_Warm_Stein", "Pure Log-PrO (Warm Stein)", "#1b9e77", "-"),
        ("Brier_PrO_EFP_Warm", "Pure Brier-PrO (Warm)", "#d95f02", "-"),
        ("Pure_Log_PrO_EFP_Cold_SGHMC", "Pure Log-PrO (Cold SGHMC)", "#7570b3", "-"),
        ("Brier_PrO_EFP_Cold", "Pure Brier-PrO (Cold)", "#e7298a", "-"),
    ]

    severities = [1, 3, 5]
    for key, label, color, ls in selected_preds:
        by_sev = s2[key]["covariate_shift_fmnist_c"]["by_severity"]
        accs = [by_sev[f"severity_{s}"]["mean_acc"]["mean"] * 100.0 for s in severities]
        eces = [by_sev[f"severity_{s}"]["mean_ece"]["mean"] for s in severities]
        briers = [by_sev[f"severity_{s}"]["mean_brier"]["mean"] for s in severities]

        axes[0].plot(severities, accs, marker="o", linestyle=ls, color=color, linewidth=2.0, label=label)
        axes[1].plot(severities, eces, marker="s", linestyle=ls, color=color, linewidth=2.0, label=label)
        axes[2].plot(severities, briers, marker="^", linestyle=ls, color=color, linewidth=2.0, label=label)

    axes[0].set_xticks(severities)
    axes[0].set_xlabel("Corruption Severity s")
    axes[0].set_ylabel("Mean OOD Top-1 Accuracy (%) ↑")
    axes[0].set_title("(A) FashionMNIST-C OOD Accuracy vs. Severity")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower left")

    axes[1].set_xticks(severities)
    axes[1].set_xlabel("Corruption Severity s")
    axes[1].set_ylabel("Mean OOD ECE (15 bins) ↓")
    axes[1].set_title("(B) FashionMNIST-C OOD Calibration Error (ECE) ↓")
    axes[1].grid(alpha=0.3)

    axes[2].set_xticks(severities)
    axes[2].set_xlabel("Corruption Severity s")
    axes[2].set_ylabel("Mean OOD Brier Score ↓")
    axes[2].set_title("(C) FashionMNIST-C OOD Brier Score ↓")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fig_p2_fmnist_c_ood_calibration.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_p2_semantic_ood_figure(p2: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 3: Run P2 Semantic Unseen-Class OOD (MNIST Near-OOD & KMNIST Far-OOD)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    s2 = p2["summary_3seed"]

    methods = [
        ("D0_Warm_DE", "D0 (Hold DE)"),
        ("D2_WeightAvg_DE", "D2 (Polyak DE)"),
        ("Pure_Log_PrO_EFP_Warm_SGHMC", "Pure Log-PrO\n(Warm SGHMC)"),
        ("Brier_PrO_EFP_Warm", "Pure Brier-PrO\n(Warm)"),
        ("Cold_DE_24ep", "Cold DE\n(24ep)"),
        ("Pure_Log_PrO_EFP_Cold_SGHMC", "Pure Log-PrO\n(Cold SGHMC)"),
        ("Brier_PrO_EFP_Cold", "Pure Brier-PrO\n(Cold)"),
        ("Joint_Pure_PrO_SGHMC_Cold", "Joint Pure PrO\n(Cold)"),
    ]
    labels = [m[1] for m in methods]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: OOD Mean Confidence (lower is better; uniform abstention = 0.10)
    mnist_conf = [s2[m[0]]["semantic_ood"]["mnist_near_ood"]["ood_mean_confidence"]["mean"] for m in methods]
    mnist_conf_std = [s2[m[0]]["semantic_ood"]["mnist_near_ood"]["ood_mean_confidence"]["std"] for m in methods]
    kmnist_conf = [s2[m[0]]["semantic_ood"]["kmnist_far_ood"]["ood_mean_confidence"]["mean"] for m in methods]
    kmnist_conf_std = [s2[m[0]]["semantic_ood"]["kmnist_far_ood"]["ood_mean_confidence"]["std"] for m in methods]

    axes[0].bar(x - w / 2, mnist_conf, yerr=mnist_conf_std, width=w, capsize=3, color="#2b5c8f", label="MNIST (Near-OOD)")
    axes[0].bar(x + w / 2, kmnist_conf, yerr=kmnist_conf_std, width=w, capsize=3, color="#d95f02", label="KMNIST (Far-OOD)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    axes[0].set_ylim(0.45, 0.76)
    axes[0].set_ylabel("Mean OOD Confidence max_c p̄(c|x) ↓")
    axes[0].set_title("(A) Unseen-Class OOD Overconfidence (Lower is Better)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: OOD Detection AUROC (Predictive Entropy H[p_bar])
    mnist_auroc_h = [s2[m[0]]["semantic_ood"]["mnist_near_ood"]["auroc_entropy"]["mean"] for m in methods]
    mnist_auroc_mi = [s2[m[0]]["semantic_ood"]["mnist_near_ood"]["auroc_mi"]["mean"] for m in methods]
    kmnist_auroc_h = [s2[m[0]]["semantic_ood"]["kmnist_far_ood"]["auroc_entropy"]["mean"] for m in methods]

    axes[1].bar(x - w / 2, mnist_auroc_h, width=w, color="#1b9e77", label="MNIST AUROC (Entropy H[p̄])")
    axes[1].bar(x + w / 2, kmnist_auroc_h, width=w, color="#7570b3", label="KMNIST AUROC (Entropy H[p̄])")
    axes[1].plot(x, mnist_auroc_mi, "ko--", linewidth=1.4, markersize=5, label="MNIST AUROC (MI)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    axes[1].set_ylim(0.80, 0.99)
    axes[1].set_ylabel("OOD Detection AUROC ↑")
    axes[1].set_title("(B) OOD Detection AUROC (Higher is Better)")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="y", alpha=0.3)

    # Panel C: OOD False Positive Rate at 95% TPR (FPR@95, Entropy H[p_bar])
    mnist_fpr = [s2[m[0]]["semantic_ood"]["mnist_near_ood"]["fpr95_entropy"]["mean"] * 100.0 for m in methods]
    kmnist_fpr = [s2[m[0]]["semantic_ood"]["kmnist_far_ood"]["fpr95_entropy"]["mean"] * 100.0 for m in methods]

    axes[2].bar(x - w / 2, mnist_fpr, width=w, color="#e7298a", label="MNIST FPR@95 (H[p̄])")
    axes[2].bar(x + w / 2, kmnist_fpr, width=w, color="#66a61e", label="KMNIST FPR@95 (H[p̄])")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    axes[2].set_ylim(0.0, 68.0)
    axes[2].set_ylabel("FPR@95 (%) ↓")
    axes[2].set_title("(C) OOD Detection FPR@95 (Lower is Better)")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fig_p2_semantic_ood_mnist_kmnist.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_p3_cifar10_figure(p3: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 4: Run P3 CIFAR-10 ResNet-20-FRN In-Distribution & OOD Confirmation."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    s3 = p3["summary_3seed"]

    methods = [
        ("D0_Warm_DE", "D0 (Warm DE)"),
        ("D1_Continued_DE", "D1 (Cont DE)"),
        ("D2_WeightAvg_DE", "D2 (Polyak DE)"),
        ("Pure_Log_PrO_EFP_Stein", "Pure Log-PrO\n(Stein)"),
        ("Pure_Log_PrO_EFP_SGHMC", "Pure Log-PrO\n(SGHMC)"),
        ("Brier_PrO_EFP", "Pure Brier\nPrO-EFP"),
    ]
    labels = [m[1] for m in methods]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: CIFAR-10 10k Test NLL & Brier
    test_nlls = [s3[m[0]]["test_10000"]["nll"]["mean"] for m in methods]
    test_nll_stds = [s3[m[0]]["test_10000"]["nll"]["std"] for m in methods]
    test_briers = [s3[m[0]]["test_10000"]["brier"]["mean"] for m in methods]
    test_brier_stds = [s3[m[0]]["test_10000"]["brier"]["std"] for m in methods]

    ax0 = axes[0]
    ax0_r = ax0.twinx()
    ax0.bar(x - w / 2, test_nlls, yerr=test_nll_stds, width=w, capsize=3, color="#2b5c8f", label="Test NLL")
    ax0_r.bar(x + w / 2, test_briers, yerr=test_brier_stds, width=w, capsize=3, color="#d95f02", alpha=0.85, label="Test Brier")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.5, rotation=18, ha="right")
    ax0.set_ylabel("CIFAR-10 10k Test NLL (nats)", color="#2b5c8f")
    ax0_r.set_ylabel("CIFAR-10 10k Test Brier Score", color="#d95f02")
    ax0.set_title("(A) P3: CIFAR-10 ResNet-20-FRN ID Test (10,000)")
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: CIFAR-10-C (15 Corruptions x 5 Severities) Mean OOD NLL & Brier by Severity
    severities = [1, 2, 3, 4, 5]
    line_specs = [
        ("D0_Warm_DE", "D0 (Warm DE)", "#555555", "--"),
        ("D2_WeightAvg_DE", "D2 (Polyak DE)", "#2b5c8f", "--"),
        ("Pure_Log_PrO_EFP_Stein", "Pure Log-PrO (Stein)", "#1b9e77", "-"),
        ("Pure_Log_PrO_EFP_SGHMC", "Pure Log-PrO (SGHMC)", "#7570b3", "-"),
        ("Brier_PrO_EFP", "Pure Brier-PrO", "#e7298a", "-"),
    ]
    for key, lbl, col, ls in line_specs:
        by_s = s3[key]["cifar10c_by_severity"]
        briers_s = [by_s[f"severity_{sv}"]["mean_brier"]["mean"] for sv in severities]
        axes[1].plot(severities, briers_s, marker="o", linestyle=ls, color=col, linewidth=2.0, label=lbl)
    axes[1].set_xticks(severities)
    axes[1].set_xlabel("CIFAR-10-C Corruption Severity s")
    axes[1].set_ylabel("Mean OOD Brier Score (15 Corruptions) ↓")
    axes[1].set_title("(B) P3: CIFAR-10-C Covariate-Shift OOD Brier ↓")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel C: CIFAR-10 Semantic OOD (SVHN & CIFAR-100 Entropy AUROC & MI AUROC)
    svhn_h = [s3[m[0]]["semantic_ood"]["svhn"]["auroc_entropy"]["mean"] for m in methods]
    svhn_mi = [s3[m[0]]["semantic_ood"]["svhn"]["auroc_mi"]["mean"] for m in methods]
    c100_h = [s3[m[0]]["semantic_ood"]["cifar100"]["auroc_entropy"]["mean"] for m in methods]
    c100_mi = [s3[m[0]]["semantic_ood"]["cifar100"]["auroc_mi"]["mean"] for m in methods]

    axes[2].bar(x - w / 2, svhn_h, width=w, color="#1b9e77", label="SVHN AUROC (H[p̄])")
    axes[2].bar(x + w / 2, c100_h, width=w, color="#7570b3", label="CIFAR-100 AUROC (H[p̄])")
    axes[2].plot(x - w / 2, svhn_mi, "ko--", markersize=4, linewidth=1.2, label="SVHN AUROC (MI)")
    axes[2].plot(x + w / 2, c100_mi, "r^:", markersize=4, linewidth=1.2, label="CIFAR-100 AUROC (MI)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5, rotation=18, ha="right")
    axes[2].set_ylim(0.80, 0.98)
    axes[2].set_ylabel("Semantic OOD Detection AUROC ↑")
    axes[2].set_title("(C) P3: SVHN & CIFAR-100 Semantic OOD AUROC ↑")
    axes[2].legend(fontsize=7.5, loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fig_p3_cifar10_id_and_ood.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if (RESULTS_DIR / "run_p1_pure_pro_fmnist.json").exists():
        p1 = _load_json("run_p1_pure_pro_fmnist.json")
        f1 = generate_p1_figure(p1, FIGURES_DIR)
        print(f"Generated {f1}")
    if (RESULTS_DIR / "run_p2_ood_suite_fmnist.json").exists():
        p2 = _load_json("run_p2_ood_suite_fmnist.json")
        f2 = generate_p2_fmnist_c_figure(p2, FIGURES_DIR)
        f3 = generate_p2_semantic_ood_figure(p2, FIGURES_DIR)
        print(f"Generated {f2} and {f3}")
    if (RESULTS_DIR / "run_p3_cifar10_confirmation.json").exists():
        p3 = _load_json("run_p3_cifar10_confirmation.json")
        f4 = generate_p3_cifar10_figure(p3, FIGURES_DIR)
        print(f"Generated {f4}")


if __name__ == "__main__":
    main()
