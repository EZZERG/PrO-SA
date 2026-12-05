#!/usr/bin/env python3
"""Generate publication-ready 4-panel figure comparing Senate NRPT-GHMC (`PT-EFP-GHMC`),
plain `EFP-GHMC`, `Block-EFP`, `PS-MCMC-Joint`, and `PS-MCMC-Block` at N=1 and N=64,
showing BOTH direct particle-cloud and certified frozen-Q_{z_bar} NLL & calibration (ECE)."""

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

    # N = 1 runs
    psj_1 = _load("ps_mcmc_comparison", "ps_mcmc_joint_N1_T20k_L8")
    efp_ghmc_1 = _load("pt_efp_ghmc", "efp_ghmc_N1_T100k_ni1_L5_c2_b1_prior")
    blk_1_20 = _load("block_efp_push", "block_efp_N1_T20k_blk2_L8")
    blk_1_100 = _load("block_efp_push", "block_efp_N1_T100k_blk2_L8")
    blk_1_100_vm = _load("block_efp_push", "block_efp_N1_T100k_blk2_L8_c0p15_beta0p75")
    blk_1_200 = _load("block_efp_push", "block_efp_N1_T200k_blk2_L8_c1p5_beta1p0")
    pt_1_30 = _load("pt_efp_ghmc", "pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior")
    pt_1_60 = _load("pt_efp_ghmc", "pt_efp_ghmc_N1_R96_T60k_ni2_L5_c1p5_b1_prior")

    # N = 64 runs
    psj_64 = _load("ps_mcmc_comparison", "ps_mcmc_joint_N64_T20k_L8")
    psb_64 = _load("ps_mcmc_comparison", "ps_mcmc_block_N64_T20k_blk2_L8")
    efp_ghmc_64 = _load("pt_efp_ghmc", "efp_ghmc_N64_T20k_ni1_L5_c2_b1_prior")
    pt_64 = _load("pt_efp_ghmc", "pt_efp_ghmc_N64_R96_T2k_ni2_L5_c0p7_b0p75_prior")
    blk_64 = _load("block_efp_push", "block_efp_N64_T20k_blk2_L8")

    def _nr(d: dict) -> dict:
        return d["frozen_Qz"]["z_bar"]["block_nrpt"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.8), dpi=220)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: N = 1 Gap Stabilization — Direct Cloud vs Certified Frozen-Q_z NLL
    # =========================================================================
    n1_items = [
        ("PS-MCMC\n(N=1, Bayes)", psj_1["cloud_last_third"]["nll"], _nr(psj_1)["nll"], "#c62828"),
        ("Plain EFP\nGHMC 100k", efp_ghmc_1["cloud_last_third"]["nll"], _nr(efp_ghmc_1)["nll"], "#e65100"),
        ("Block-EFP\n20k (2,1)", blk_1_20["cloud_last_third"]["nll"], _nr(blk_1_20)["nll"], "#90a4ae"),
        ("Block-EFP\n100k (2,1)", blk_1_100["cloud_last_third"]["nll"], _nr(blk_1_100)["nll"], "#42a5f5"),
        ("Block-EFP\n200k (1.5,1)", blk_1_200["cloud_last_third"]["nll"], _nr(blk_1_200)["nll"], "#1565c0"),
        ("PT-EFP\nGHMC 30k", pt_1_30["cloud_last_third"]["nll"], _nr(pt_1_30)["nll"], "#00897b"),
        ("PT-EFP\nGHMC 60k", pt_1_60["cloud_last_third"]["nll"], _nr(pt_1_60)["nll"], "#1b5e20"),
    ]
    xs_a = np.arange(len(n1_items))
    w = 0.36
    axA.bar(xs_a - w / 2, [x[1] for x in n1_items], width=w, color="#cfd8dc", edgecolor="#37474f", lw=0.8, label="Direct particle cloud (last 1/3)")
    bars_a = axA.bar(xs_a + w / 2, [x[2] for x in n1_items], width=w, color=[x[3] for x in n1_items], edgecolor="black", lw=0.85, label=r"Certified Block-NRPT frozen $Q_{\bar{z}}$")
    axA.axhline(s_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({s_base['IDEAL-1D']['nll']:.4f})")
    axA.axhline(s_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({s_base['IDEAL-2D']['nll']:.4f})")

    for i, bar in enumerate(bars_a):
        v = bar.get_height()
        axA.text(
            bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.4f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if i == len(bars_a) - 1 else "normal",
            color="#1b5e20" if i == len(bars_a) - 1 else "#212121",
        )
    axA.annotate(
        "Beats IDEAL-1D on BOTH!\nCloud: 0.2398 (-13.4σ)\nFrozen $Q_{\\bar{z}}$: 0.2510\n(N=1, zero Block-Gibbs!)",
        xy=(xs_a[-1] + w / 2, n1_items[-1][2] + 0.022), xytext=(4.35, 0.435),
        fontsize=7.8, fontweight="bold", color="#1b5e20", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#1b5e20", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2, connectionstyle="arc3,rad=0.16"),
    )
    axA.set_xticks(xs_a)
    axA.set_xticklabels([x[0] for x in n1_items], fontsize=7.8)
    axA.set_ylim(0.21, 0.59)
    axA.set_ylabel("Held-out test NLL (nats, lower is better)", fontsize=9.6)
    axA.set_title(r"A. Single-Particle ($N=1$) Stabilization: Cloud vs Certified $Q_{\bar{z}}$ NLL", fontsize=10.3, pad=8)
    axA.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)
    axA.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel B: N = 64 Comparison — Direct Cloud vs Certified Frozen-Q_z NLL
    # =========================================================================
    n64_items = [
        ("PS-MCMC\nJoint (van.)", psj_64["cloud_last_third"]["nll"], _nr(psj_64)["nll"], "#c62828"),
        ("MFLD\n(N=64, 20k)", s_base["MFLD (N=64)"]["nll"], s_val["mfld_N64"]["block_nrpt"]["nll"], "#546e7a"),
        ("Plain EFP\nGHMC 20k", efp_ghmc_64["cloud_last_third"]["nll"], _nr(efp_ghmc_64)["nll"], "#e65100"),
        ("PT-EFP\nGHMC 2.4k", pt_64["cloud_last_third"]["nll"], _nr(pt_64)["nll"], "#00897b"),
        ("PS-MCMC\nBlock (hyb.)", psb_64["cloud_last_third"]["nll"], _nr(psb_64)["nll"], "#6a1b9a"),
        ("Block-EFP\n20k (β=1)", blk_64["cloud_last_third"]["nll"], _nr(blk_64)["nll"], "#1b5e20"),
    ]
    xs_b = np.arange(len(n64_items))
    axB.bar(xs_b - w / 2, [x[1] for x in n64_items], width=w, color="#cfd8dc", edgecolor="#37474f", lw=0.8, label="Direct particle cloud (last 1/3)")
    bars_b = axB.bar(xs_b + w / 2, [x[2] for x in n64_items], width=w, color=[x[3] for x in n64_items], edgecolor="black", lw=0.85, label=r"Certified Block-NRPT frozen $Q_{\bar{z}}$")
    axB.axhline(s_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({s_base['IDEAL-1D']['nll']:.4f})")
    axB.axhline(s_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({s_base['IDEAL-2D']['nll']:.4f})")

    for i, bar in enumerate(bars_b):
        v = bar.get_height()
        axB.text(
            bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.4f}",
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if i in (3, 5) else "normal",
            color="#00695c" if i == 3 else ("#1b5e20" if i == 5 else "#212121"),
        )
    axB.annotate(
        "NRPT-GHMC cuts N=64 gap\n6.0× vs Plain EFP-GHMC &\n11.5× vs PS-MCMC-Joint!",
        xy=(xs_b[3] + w / 2, n64_items[3][2] + 0.022), xytext=(3.85, 0.375),
        fontsize=7.7, fontweight="bold", color="#00695c", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e0f2f1", edgecolor="#00897b", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#00897b", lw=1.2, connectionstyle="arc3,rad=0.14"),
    )
    axB.set_xticks(xs_b)
    axB.set_xticklabels([x[0] for x in n64_items], fontsize=8.0)
    axB.set_ylim(0.21, 0.55)
    axB.set_ylabel("Held-out test NLL (nats, lower is better)", fontsize=9.6)
    axB.set_title(r"B. Ensemble ($N=64$) Comparison: Cloud vs Certified $Q_{\bar{z}}$ NLL", fontsize=10.3, pad=8)
    axB.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)
    axB.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel C: Log-Scale Certified Fixed-Point Gap (N=1 vs N=64)
    # =========================================================================
    gap_rows = [
        ("N=1  | PS-MCMC (vanilla = Bayes)", _nr(psj_1)["gap_plugin"], "#c62828", ""),
        ("N=1  | Plain EFP-GHMC (R=1, 100k)", _nr(efp_ghmc_1)["gap_plugin"], "#e65100", ""),
        ("N=1  | Block-EFP (20k, c=2, β=1)", _nr(blk_1_20)["gap_plugin"], "#90a4ae", ""),
        ("N=1  | Block-EFP (100k, c=0.15, β=0.75)", _nr(blk_1_100_vm)["gap_plugin"], "#64b5f6", ""),
        ("N=1  | Block-EFP (100k, c=2, β=1)", _nr(blk_1_100)["gap_plugin"], "#42a5f5", ""),
        ("N=1  | Block-EFP (200k, c=1.5, β=1)", _nr(blk_1_200)["gap_plugin"], "#1565c0", ""),
        ("N=1  | PT-EFP-GHMC (R=96, 30k)", _nr(pt_1_30)["gap_plugin"], "#00897b", ""),
        ("N=1  | PT-EFP-GHMC (R=96, 60k)", _nr(pt_1_60)["gap_plugin"], "#1b5e20", "  (19.6× below R=1, split 9.1e-3)"),
        ("N=64 | PS-MCMC-Joint (vanilla, 20k)", _nr(psj_64)["gap_plugin"], "#c62828", ""),
        ("N=64 | Plain EFP-GHMC (R=1, 20k)", _nr(efp_ghmc_64)["gap_plugin"], "#e65100", ""),
        ("N=64 | PT-EFP-GHMC (R=96, 2.4k)", _nr(pt_64)["gap_plugin"], "#00897b", "  (11.5× below PS-Joint)"),
        ("N=64 | PS-MCMC-Block (hybrid, 20k)", _nr(psb_64)["gap_plugin"], "#6a1b9a", ""),
        ("N=64 | Block-EFP (20k, β=1.0)", _nr(blk_64)["gap_plugin"], "#1b5e20", "  (global best: 2.47e-3)"),
    ]
    ys_c = np.arange(len(gap_rows))
    vals_c = [r[1] for r in gap_rows]
    cols_c = [r[2] for r in gap_rows]
    axC.barh(ys_c, vals_c, color=cols_c, edgecolor="black", lw=0.7, height=0.68, alpha=0.90)
    axC.axhline(7.5, color="#455a64", ls="--", lw=1.1, alpha=0.75)
    axC.set_xscale("log")
    axC.set_xlim(1.3e-3, 2.2)
    for i, (lbl, v, col, note) in enumerate(gap_rows):
        bold = i in (7, 10, 12)
        axC.text(
            v * 1.14, i, f"{v:.2e}{note}", va="center", ha="left", fontsize=7.4,
            fontweight="bold" if bold else "normal",
            color=col if bold else "#212121",
        )
    axC.set_yticks(ys_c)
    axC.set_yticklabels([r[0] for r in gap_rows], fontsize=7.7)
    axC.invert_yaxis()
    axC.set_xlabel(r"Certified Block-NRPT fixed-point gap $\widehat{G}(\bar{z})/\lambda$ (log scale)", fontsize=9.4)
    axC.set_title("C. Certified Fixed-Point Gap Collapse Across N=1 & N=64", fontsize=10.2, pad=8)
    axC.grid(True, axis="x", which="both", ls=":", alpha=0.45)

    # =========================================================================
    # Panel D: Calibration (ECE) Comparison — Direct Cloud vs Certified Frozen-Q_z
    # =========================================================================
    ece_items = [
        ("PS-Joint\n(N=1)", psj_1["cloud_last_third"]["ece"], _nr(psj_1)["ece"], "#c62828"),
        ("Plain EFP\n(N=1)", efp_ghmc_1["cloud_last_third"]["ece"], _nr(efp_ghmc_1)["ece"], "#e65100"),
        ("Block-EFP\n(N=1, 200k)", blk_1_200["cloud_last_third"]["ece"], _nr(blk_1_200)["ece"], "#1565c0"),
        ("PT-EFP\n(N=1, 60k)", pt_1_60["cloud_last_third"]["ece"], _nr(pt_1_60)["ece"], "#1b5e20"),
        ("PS-Joint\n(N=64)", psj_64["cloud_last_third"]["ece"], _nr(psj_64)["ece"], "#c62828"),
        ("Plain EFP\n(N=64)", efp_ghmc_64["cloud_last_third"]["ece"], _nr(efp_ghmc_64)["ece"], "#e65100"),
        ("PT-EFP\n(N=64)", pt_64["cloud_last_third"]["ece"], _nr(pt_64)["ece"], "#00897b"),
        ("PS-Block\n(N=64)", psb_64["cloud_last_third"]["ece"], _nr(psb_64)["ece"], "#6a1b9a"),
        ("Block-EFP\n(N=64)", blk_64["cloud_last_third"]["ece"], _nr(blk_64)["ece"], "#1b5e20"),
    ]
    xs_d = np.arange(len(ece_items))
    axD.bar(xs_d - w / 2, [x[1] for x in ece_items], width=w, color="#cfd8dc", edgecolor="#37474f", lw=0.8, label="Direct particle cloud ECE")
    bars_d = axD.bar(xs_d + w / 2, [x[2] for x in ece_items], width=w, color=[x[3] for x in ece_items], edgecolor="black", lw=0.85, label=r"Certified Block-NRPT frozen $Q_{\bar{z}}$ ECE")
    axD.axvline(3.5, color="#455a64", ls="--", lw=1.0, alpha=0.7)
    axD.axhline(s_base["IDEAL-1D"]["ece"], color="#1565c0", ls="--", lw=1.3, label=f"IDEAL-1D ECE ({s_base['IDEAL-1D']['ece']:.4f})")
    axD.axhline(s_base["IDEAL-2D"]["ece"], color="#2e7d32", ls=":", lw=1.5, label=f"IDEAL-2D ECE ({s_base['IDEAL-2D']['ece']:.4f})")

    for i, bar in enumerate(bars_d):
        v = bar.get_height()
        y_txt = max(v + 0.0018, 0.0155) if v < 0.0145 else (v + 0.0018)
        axD.text(
            bar.get_x() + bar.get_width() / 2, y_txt, f"{v:.4f}" if v < 0.02 else f"{v:.3f}",
            ha="center", va="bottom", fontsize=7.0,
            fontweight="bold" if i in (3, 8) else "normal",
            color="#1b5e20" if i in (3, 8) else "#212121",
        )
    axD.annotate(
        "Best frozen-$Q_{\\bar{z}}$ ECE!\n0.0093 (beats IDEAL-1D & 2D)",
        xy=(xs_d[3] + w / 2, 0.021), xytext=(2.85, 0.044),
        fontsize=7.6, fontweight="bold", color="#1b5e20", ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#e8f5e9", edgecolor="#1b5e20", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )
    axD.set_xticks(xs_d)
    axD.set_xticklabels([x[0] for x in ece_items], fontsize=7.5)
    axD.set_ylim(0.0, 0.112)
    axD.set_ylabel("Expected Calibration Error (ECE, lower is better)", fontsize=9.5)
    axD.set_title(r"D. Calibration (ECE): Direct Cloud vs Certified Frozen-$Q_{\bar{z}}$ (N=1 & N=64)", fontsize=10.1, pad=8)
    axD.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94)
    axD.grid(True, axis="y", ls=":", alpha=0.45)

    fig.suptitle(
        "106th U.S. Senate (bpv = 1.0, λ = n): Universal NRPT-GHMC (PT-EFP) & N = 1 Gap Stabilization vs Block-EFP & PS-MCMC",
        fontsize=11.8, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968))
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    out_png = FIG_ROOT / "paper_senate_pt_efp_ghmc_n1_n64.png"
    out_pdf = FIG_ROOT / "paper_senate_pt_efp_ghmc_n1_n64.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
