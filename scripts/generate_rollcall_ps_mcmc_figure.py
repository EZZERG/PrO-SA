#!/usr/bin/env python3
"""Generate publication-ready 4-panel Senate PS-MCMC (Joint & Block) vs Block-EFP (beta=1.0 vs 0.75)
comparison figure across strictly matched N in {1, 8, 64}."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall/senate_bpv1p0")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def _load(sub: str, slug: str) -> dict:
    return json.loads((RESULTS_ROOT / sub / f"{slug}_full_summary.json").read_text(encoding="utf-8"))


def main() -> None:
    s_base = {r["method"]: r for r in json.loads((RESULTS_ROOT / "summary.json").read_text())["table_rows"]}
    s_val = json.loads((RESULTS_ROOT / "block_qz_validation/validation_summary.json").read_text())
    s_n1 = json.loads((RESULTS_ROOT / "n1_ablation/n1_summary.json").read_text())["methods"]

    # Load all 15 runs
    efp_1_20 = _load("block_efp_push", "block_efp_N1_T20k_blk2_L8")
    efp_8_20 = _load("block_efp_push", "block_efp_N8_T20k_blk2_L8")
    efp_64_20 = _load("block_efp_push", "block_efp_N64_T20k_blk2_L8")

    efp_1_20_b = _load("block_efp_push", "block_efp_N1_T20k_blk2_L8_beta0p75")
    efp_8_20_b = _load("block_efp_push", "block_efp_N8_T20k_blk2_L8_beta0p75")
    efp_64_20_b = _load("block_efp_push", "block_efp_N64_T20k_blk2_L8_beta0p75")

    efp_1_100 = _load("block_efp_push", "block_efp_N1_T100k_blk2_L8")
    efp_8_100 = _load("block_efp_push", "block_efp_N8_T100k_blk2_L8")
    efp_1_100_b = _load("block_efp_push", "block_efp_N1_T100k_blk2_L8_beta0p75")

    psj_1 = _load("ps_mcmc_comparison", "ps_mcmc_joint_N1_T20k_L8")
    psj_8 = _load("ps_mcmc_comparison", "ps_mcmc_joint_N8_T20k_L8")
    psj_64 = _load("ps_mcmc_comparison", "ps_mcmc_joint_N64_T20k_L8")

    psb_1 = _load("ps_mcmc_comparison", "ps_mcmc_block_N1_T20k_blk2_L8")
    psb_8 = _load("ps_mcmc_comparison", "ps_mcmc_block_N8_T20k_blk2_L8")
    psb_64 = _load("ps_mcmc_comparison", "ps_mcmc_block_N64_T20k_blk2_L8")

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8), dpi=220)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # Categorical positions for N in {1, 8, 64}
    xpos = np.array([0.0, 1.0, 2.0])
    xlabels = ["N = 1", "N = 8", "N = 64"]

    # Color palette (colorblind-friendly, high contrast)
    C_EFP1 = "#1b5e20"      # dark green: Block-EFP beta=1.0 (20k)
    C_EFPB = "#00897b"      # teal: Block-EFP beta=0.75 (20k)
    C_EFP100 = "#ef6c00"    # orange: Block-EFP beta=1.0 (100k)
    C_PSJ = "#c62828"       # crimson: PS-MCMC-Joint (vanilla paper baseline)
    C_PSB = "#6a1b9a"       # purple: PS-MCMC-Block (hybrid ablation)
    C_MFLD = "#546e7a"      # slate gray: MFLD

    # =========================================================================
    # Panel A: Direct Particle-Cloud Test NLL across N in {1, 8, 64}
    # =========================================================================
    axA.axhline(s_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({s_base['IDEAL-1D']['nll']:.4f})")
    axA.axhline(s_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({s_base['IDEAL-2D']['nll']:.4f})")

    y_psj_cl = [psj_1["cloud_last_third"]["nll"], psj_8["cloud_last_third"]["nll"], psj_64["cloud_last_third"]["nll"]]
    y_psb_cl = [psb_1["cloud_last_third"]["nll"], psb_8["cloud_last_third"]["nll"], psb_64["cloud_last_third"]["nll"]]
    y_mfld_cl = [s_n1["mfld_N1_T20k"]["cloud_second_half"]["nll"], s_base["MFLD (N=8)"]["nll"], s_base["MFLD (N=64)"]["nll"]]
    y_efp1_cl = [efp_1_20["cloud_last_third"]["nll"], efp_8_20["cloud_last_third"]["nll"], efp_64_20["cloud_last_third"]["nll"]]
    y_efpb_cl = [efp_1_20_b["cloud_last_third"]["nll"], efp_8_20_b["cloud_last_third"]["nll"], efp_64_20_b["cloud_last_third"]["nll"]]

    axA.plot(xpos - 0.04, y_psj_cl, color=C_PSJ, marker="s", ls="-", lw=2.0, ms=7.0, label="PS-MCMC-Joint (vanilla, 20k)")
    axA.plot(xpos + 0.04, y_psb_cl, color=C_PSB, marker="D", ls="--", lw=1.7, ms=6.2, label="PS-MCMC-Block (hybrid, 20k)")
    axA.plot(xpos, y_mfld_cl, color=C_MFLD, marker="^", ls=":", lw=1.6, ms=6.5, label="MFLD (20k)")
    axA.plot(xpos - 0.03, y_efp1_cl, color=C_EFP1, marker="o", ls="-", lw=2.3, ms=7.2, label=r"Block-EFP ($\beta=1.0$, 20k)")
    axA.plot(xpos + 0.03, y_efpb_cl, color=C_EFPB, marker="v", ls="-.", lw=1.7, ms=6.5, label=r"Block-EFP ($\beta=0.75$, 20k)")

    axA.annotate(
        "PS-MCMC & MFLD collapse\nto standard Bayes at N=1\n(0.2547–0.2549)",
        xy=(0.0, 0.25474), xytext=(0.45, 0.2520),
        fontsize=8.0, fontweight="bold", color=C_PSJ, ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor=C_PSJ, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_PSJ, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    axA.annotate(
        "Block-EFP (N=1, 39.5s)\nsurfs multimodal $Q^*$ via $z_t$\n(NLL = 0.2397, -13.7$\\sigma$ vs 1D)",
        xy=(-0.03, 0.23966), xytext=(0.78, 0.2422),
        fontsize=8.0, fontweight="bold", color=C_EFP1, ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor=C_EFP1, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_EFP1, lw=1.2, connectionstyle="arc3,rad=0.10"),
    )
    axA.set_xticks(xpos)
    axA.set_xticklabels(xlabels, fontsize=9.6, fontweight="bold")
    axA.set_xlim(-0.28, 2.28)
    axA.set_ylim(0.2370, 0.2588)
    axA.set_ylabel("Held-out test NLL (nats, lower is better)", fontsize=9.8)
    axA.set_title("A. Direct Particle-Cloud NLL: Matched N ∈ {1, 8, 64}", fontsize=10.5, pad=8)
    axA.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)
    axA.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel B: Certified Block-NRPT Frozen-Q_{z_bar} Test NLL vs N
    # =========================================================================
    def _nr(d: dict) -> dict:
        return d["frozen_Qz"]["z_bar"]["block_nrpt"]

    axB.axhline(s_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({s_base['IDEAL-1D']['nll']:.4f})")
    axB.axhline(s_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({s_base['IDEAL-2D']['nll']:.4f})")

    y_psj_qz = [_nr(psj_1)["nll"], _nr(psj_8)["nll"], _nr(psj_64)["nll"]]
    y_psb_qz = [_nr(psb_8)["nll"], _nr(psb_64)["nll"]]
    y_efp1_qz = [_nr(efp_1_20)["nll"], _nr(efp_8_20)["nll"], _nr(efp_64_20)["nll"]]
    y_efpb_qz = [_nr(efp_1_20_b)["nll"], _nr(efp_8_20_b)["nll"], _nr(efp_64_20_b)["nll"]]
    y_efp100_qz = [_nr(efp_1_100)["nll"], _nr(efp_8_100)["nll"]]

    axB.plot(xpos, y_psj_qz, color=C_PSJ, marker="s", ls="-", lw=2.1, ms=7.2, label="PS-MCMC-Joint (vanilla, 20k)")
    axB.plot(xpos[1:], y_psb_qz, color=C_PSB, marker="D", ls="--", lw=1.9, ms=6.6, label="PS-MCMC-Block (hybrid, 20k)")
    axB.plot([2.0], [s_val["mfld_N64"]["block_nrpt"]["nll"]], color=C_MFLD, marker="^", ls="none", ms=8.0, label="MFLD (N=64, 20k)")
    axB.plot(xpos, y_efp1_qz, color=C_EFP1, marker="o", ls="-", lw=2.4, ms=7.5, label=r"Block-EFP ($\beta=1.0$, 20k)")
    axB.plot(xpos, y_efpb_qz, color=C_EFPB, marker="v", ls="-.", lw=1.8, ms=6.8, label=r"Block-EFP ($\beta=0.75$, 20k)")
    axB.plot(xpos[:2], y_efp100_qz, color=C_EFP100, marker="*", ls=":", lw=1.8, ms=10.5, label=r"Block-EFP ($\beta=1.0$, 100k)")

    # Crisp value labels on key points
    axB.text(2.0, y_psj_qz[2] + 0.011, f"{y_psj_qz[2]:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_PSJ)
    axB.text(2.06, s_val["mfld_N64"]["block_nrpt"]["nll"] - 0.005, f"MFLD\n{s_val['mfld_N64']['block_nrpt']['nll']:.4f}", ha="left", va="top", fontsize=7.3, color=C_MFLD)
    axB.text(0.06, y_efp100_qz[0] - 0.004, f"N=1, 100k:\n{y_efp100_qz[0]:.4f}", ha="left", va="top", fontsize=7.6, fontweight="bold", color=C_EFP100)
    axB.annotate(
        "Beats IDEAL-2D!\nNLL = 0.2413\n(gap = 2.47e-3)",
        xy=(2.0, y_efp1_qz[2]), xytext=(1.32, 0.345),
        fontsize=8.0, fontweight="bold", color=C_EFP1, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor=C_EFP1, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EFP1, lw=1.2, connectionstyle="arc3,rad=0.16"),
    )

    axB.set_xticks(xpos)
    axB.set_xticklabels(xlabels, fontsize=9.6, fontweight="bold")
    axB.set_xlim(-0.28, 2.38)
    axB.set_ylim(0.22, 0.65)
    axB.set_ylabel(r"Certified Block-NRPT $Q_{\bar{z}}$ test NLL (nats)", fontsize=9.8)
    axB.set_title(r"B. Certified Frozen-$Q_{\bar{z}}$ NLL (Block-NRPT, 12k–16k Cold Draws)", fontsize=10.4, pad=8)
    axB.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.95, columnspacing=1.0)
    axB.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel C: Log-Scale Certified Fixed-Point Gap vs N in {1, 8, 64}
    # =========================================================================
    g_psj = [_nr(psj_1)["gap_plugin"], _nr(psj_8)["gap_plugin"], _nr(psj_64)["gap_plugin"]]
    g_psb = [_nr(psb_8)["gap_plugin"], _nr(psb_64)["gap_plugin"]]
    g_efp1 = [_nr(efp_1_20)["gap_plugin"], _nr(efp_8_20)["gap_plugin"], _nr(efp_64_20)["gap_plugin"]]
    g_efpb = [_nr(efp_1_20_b)["gap_plugin"], _nr(efp_8_20_b)["gap_plugin"], _nr(efp_64_20_b)["gap_plugin"]]
    g_efp100 = [_nr(efp_1_100)["gap_plugin"], _nr(efp_8_100)["gap_plugin"]]
    g_efp100_b = _nr(efp_1_100_b)["gap_plugin"]
    g_mfld64 = s_val["mfld_N64"]["block_nrpt"]["gap_plugin"]

    axC.plot(xpos, g_psj, color=C_PSJ, marker="s", ls="-", lw=2.1, ms=7.2, label="PS-MCMC-Joint (vanilla, 20k)")
    axC.plot(xpos[1:], g_psb, color=C_PSB, marker="D", ls="--", lw=1.9, ms=6.6, label="PS-MCMC-Block (hybrid, 20k)")
    axC.plot([2.0], [g_mfld64], color=C_MFLD, marker="^", ls="none", ms=8.0, label="MFLD (N=64, 20k)")
    axC.plot(xpos, g_efp1, color=C_EFP1, marker="o", ls="-", lw=2.4, ms=7.5, label=r"Block-EFP ($\beta=1.0$, 20k)")
    axC.plot(xpos, g_efpb, color=C_EFPB, marker="v", ls="-.", lw=1.8, ms=6.8, label=r"Block-EFP ($\beta=0.75$, 20k)")
    axC.plot(xpos[:2], g_efp100, color=C_EFP100, marker="*", ls=":", lw=1.8, ms=10.5, label=r"Block-EFP ($\beta=1.0$, 100k)")
    axC.plot([0.0], [g_efp100_b], color="#795548", marker="*", mfc="white", mew=1.5, ls="none", ms=10.0, label=r"Block-EFP ($\beta=0.75$, 100k)")

    # Annotations for decisive ratios
    axC.annotate(
        "82.8× lower gap than\nPS-MCMC-Joint (N=64)\n& 3.5× below PS-Block!",
        xy=(2.0, g_efp1[2]), xytext=(1.12, 3.6e-3),
        fontsize=8.0, fontweight="bold", color=C_EFP1, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor=C_EFP1, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EFP1, lw=1.2, connectionstyle="arc3,rad=0.12"),
    )
    axC.annotate(
        r"$\beta=0.75$ (20k) wins at N=8" + "\n(2.45e-2, beats 100k $\\beta=1.0$)",
        xy=(1.0, g_efpb[1]), xytext=(0.44, 1.05e-2),
        fontsize=7.6, fontweight="bold", color=C_EFPB, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#e0f2f1", edgecolor=C_EFPB, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_EFPB, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    axC.text(2.04, g_psj[2] * 1.05, f"{g_psj[2]:.2e}", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_PSJ)
    axC.text(2.04, g_psb[1] * 1.05, f"{g_psb[1]:.2e}", ha="left", va="bottom", fontsize=7.6, color=C_PSB)
    axC.text(2.04, g_efp1[2] * 0.90, f"{g_efp1[2]:.2e}", ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_EFP1)

    axC.set_yscale("log")
    axC.set_xticks(xpos)
    axC.set_xticklabels(xlabels, fontsize=9.6, fontweight="bold")
    axC.set_xlim(-0.28, 2.40)
    axC.set_ylim(1.5e-3, 5.5e-1)
    axC.set_ylabel(r"Certified fixed-point gap $\widehat{G}(\bar{z})/\lambda$ (log scale)", fontsize=9.8)
    axC.set_title(r"C. Certified Fixed-Point Gap Collapse Across N (Block-NRPT)", fontsize=10.4, pad=8)
    axC.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.95)
    axC.grid(True, axis="y", which="both", ls=":", alpha=0.45)

    # =========================================================================
    # Panel D: Wall-Clock Compute vs Certified Gap Pareto Frontier + Inset (eps vs N)
    # =========================================================================
    pareto_pts = [
        ("Block-EFP\nN=1, 20k", efp_1_20["efp_meta"]["wall_seconds"], g_efp1[0], C_EFP1, "o", (8, 8)),
        ("Block-EFP\nN=1, 100k", efp_1_100["efp_meta"]["wall_seconds"], g_efp100[0], C_EFP100, "*", (-62, -16)),
        ("Block-EFP\nN=8, 20k (β=0.75)", efp_8_20_b["efp_meta"]["wall_seconds"], g_efpb[1], C_EFPB, "v", (9, -4)),
        ("Block-EFP\nN=8, 20k", efp_8_20["efp_meta"]["wall_seconds"], g_efp1[1], C_EFP1, "o", (9, 5)),
        ("Block-EFP\nN=8, 100k", efp_8_100["efp_meta"]["wall_seconds"], g_efp100[1], C_EFP100, "*", (9, 0)),
        ("Block-EFP\nN=64, 20k\n(β=0.75)", efp_64_20_b["efp_meta"]["wall_seconds"], g_efpb[2], C_EFPB, "v", (-68, -8)),
        ("Block-EFP\nN=64, 20k\n(β=1.0)", efp_64_20["efp_meta"]["wall_seconds"], g_efp1[2], C_EFP1, "o", (-72, 2)),
    ]
    other_pts = [
        ("PS-Joint N=1", psj_1["ps_meta"]["wall_seconds"], g_psj[0], C_PSJ, "s", (7, -2)),
        ("PS-Joint N=8", psj_8["ps_meta"]["wall_seconds"], g_psj[1], C_PSJ, "s", (-64, 5)),
        ("PS-Joint N=64", psj_64["ps_meta"]["wall_seconds"], g_psj[2], C_PSJ, "s", (-34, 10)),
        ("MFLD N=64", s_base["MFLD (N=64)"]["wall_seconds"], g_mfld64, C_MFLD, "^", (8, 5)),
        ("PS-Block N=8", psb_8["ps_meta"]["wall_seconds"], g_psb[0], C_PSB, "D", (8, 2)),
        ("PS-Block N=64", psb_64["ps_meta"]["wall_seconds"], g_psb[1], C_PSB, "D", (-48, 10)),
    ]

    # Plot Pareto envelope connecting the strictly dominating Block-EFP frontier
    frontier_x = [
        efp_1_20["efp_meta"]["wall_seconds"],
        efp_1_100["efp_meta"]["wall_seconds"],
        efp_8_20_b["efp_meta"]["wall_seconds"],
        efp_64_20["efp_meta"]["wall_seconds"],
    ]
    frontier_y = [g_efp1[0], g_efp100[0], g_efpb[1], g_efp1[2]]
    axD.plot(frontier_x, frontier_y, color=C_EFP1, ls="--", lw=1.6, alpha=0.65, label="Block-EFP Pareto frontier")

    for lbl, wx, gy, col, mk, (dx, dy) in pareto_pts:
        ms = 11.0 if mk == "*" else 8.0
        axD.scatter([wx], [gy], color=col, marker=mk, s=ms**2, edgecolor="black", lw=0.7, zorder=4)
        axD.annotate(
            lbl, xy=(wx, gy), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if "N=64, 20k\n(β=1.0)" in lbl or "β=0.75" in lbl else "normal",
            color=col, ha="left", va="center",
        )
    for lbl, wx, gy, col, mk, (dx, dy) in other_pts:
        axD.scatter([wx], [gy], color=col, marker=mk, s=64, edgecolor="black", lw=0.7, zorder=4)
        axD.annotate(
            lbl, xy=(wx, gy), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold" if "PS-Joint" in lbl else "normal",
            color=col, ha="left", va="center",
        )

    axD.set_xscale("log")
    axD.set_yscale("log")
    axD.set_xlim(22.0, 5200.0)
    axD.set_ylim(1.4e-3, 6.2e-1)
    axD.set_xlabel("Solver wall-clock time on RTX 4090 (seconds, log scale)", fontsize=9.8)
    axD.set_ylabel(r"Certified fixed-point gap $\widehat{G}(\bar{z})/\lambda$ (log scale)", fontsize=9.8)
    axD.set_title("D. Compute–Accuracy Pareto Frontier & HMC Step-Size Scaling", fontsize=10.4, pad=8)
    axD.grid(True, which="both", ls=":", alpha=0.45)

    # Clean inset in lower-left empty area: Adapted HMC step size eps vs N
    ax_in = axD.inset_axes([0.07, 0.08, 0.34, 0.32])
    eps_psj = [psj_1["ps_meta"]["step_size_frozen"], psj_8["ps_meta"]["step_size_frozen"], psj_64["ps_meta"]["step_size_frozen"]]
    eps_psb = [psb_8["ps_meta"]["step_size_frozen"], psb_64["ps_meta"]["step_size_frozen"]]
    eps_efp = [efp_1_20["efp_meta"]["step_size_frozen"], efp_8_20["efp_meta"]["step_size_frozen"], efp_64_20["efp_meta"]["step_size_frozen"]]

    ax_in.plot(xpos, eps_psj, color=C_PSJ, marker="s", lw=1.8, ms=4.8, label="PS-Joint")
    ax_in.plot(xpos[1:], eps_psb, color=C_PSB, marker="D", ls="--", lw=1.5, ms=4.3, label="PS-Block")
    ax_in.plot(xpos, eps_efp, color=C_EFP1, marker="o", lw=1.8, ms=4.8, label="Block-EFP")
    ax_in.annotate(r"$\propto N^{-1/4}$", xy=(1.55, 0.023), xytext=(0.95, 0.005),
                   fontsize=7.2, fontweight="bold", color=C_PSJ,
                   arrowprops=dict(arrowstyle="->", color=C_PSJ, lw=0.9))
    ax_in.set_xticks(xpos)
    ax_in.set_xticklabels(["1", "8", "64"], fontsize=7.2)
    ax_in.set_xlabel("Particles N", fontsize=7.2, labelpad=1)
    ax_in.set_ylabel(r"Adapted $\varepsilon$", fontsize=7.2, labelpad=1)
    ax_in.set_title(r"HMC Step Size $\varepsilon$ vs N", fontsize=7.6, pad=3)
    ax_in.set_ylim(0.0, 0.13)
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=0.92, handlelength=1.4)
    ax_in.grid(True, axis="y", ls=":", alpha=0.45)

    fig.suptitle(
        "106th U.S. Senate (bpv = 1.0, λ = n): Product-Space MCMC (Joint & Block) vs Block-EFP Across N ∈ {1, 8, 64}",
        fontsize=12.0, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968))
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    out_png = FIG_ROOT / "paper_senate_ps_mcmc_vs_efp.png"
    out_pdf = FIG_ROOT / "paper_senate_ps_mcmc_vs_efp.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
