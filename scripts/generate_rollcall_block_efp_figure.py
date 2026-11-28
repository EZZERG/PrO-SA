#!/usr/bin/env python3
"""Generate publication-ready breakthrough figure for Exact Block-Gibbs, Block-EFP, and Frozen-Q_z."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def main() -> None:
    s_root = RESULTS_ROOT / "senate_bpv1p0"
    h_root = RESULTS_ROOT / "house_bpv1p0"

    s_base = {r["method"]: r for r in json.loads((s_root / "summary.json").read_text())["table_rows"]}
    h_base = {r["method"]: r for r in json.loads((h_root / "summary.json").read_text())["table_rows"]}

    s_val = json.loads((s_root / "block_qz_validation/validation_summary.json").read_text())
    s_b8 = json.loads((s_root / "block_efp_push/block_efp_N8_T20k_blk2_L8_full_summary.json").read_text())
    s_b64 = json.loads((s_root / "block_efp_push/block_efp_N64_T20k_blk2_L8_full_summary.json").read_text())
    s_p2 = json.loads((s_root / "phase2_efp_shootout/phase2_summary.json").read_text())["runs"]

    h_p3 = json.loads((h_root / "phase3_house_efp/phase2_summary.json").read_text())["runs"]
    h_b20 = json.loads((h_root / "block_efp_push/block_efp_N8_T20k_blk4_L4_full_summary.json").read_text())
    h_b200 = json.loads((h_root / "block_efp_push/block_efp_N8_T200k_blk4_L4_full_summary.json").read_text())
    h_ctrl = json.loads((h_root / "block_efp_push/house_prior_bg_comparison/house_prior_bg_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=220)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: 106th Senate — Direct Cloud vs True Block-NRPT Frozen-Q_z NLL
    # =========================================================================
    sen_items = [
        ("MFLD\n(N=64, 20k)", s_base["MFLD (N=64)"]["nll"], s_val["mfld_N64"]["block_nrpt"]["nll"], s_val["mfld_N64"]["block_nrpt"]["gap_plugin"]),
        ("Old HMC\n(N=8, 100k)", s_p2["hmc_adapted_N8_T100k_r1"]["cloud_last_third"]["nll"], s_val["hmc_adapted_N8_T100k_r1"]["block_nrpt"]["nll"], s_val["hmc_adapted_N8_T100k_r1"]["block_nrpt"]["gap_plugin"]),
        ("Block-EFP\nN=8 $z_T$", s_b8["cloud_last_third"]["nll"], s_b8["frozen_Qz"]["z_final"]["block_nrpt"]["nll"], s_b8["frozen_Qz"]["z_final"]["block_nrpt"]["gap_plugin"]),
        ("Block-EFP\nN=8 $\\bar{z}$", s_b8["cloud_last_third"]["nll"], s_b8["frozen_Qz"]["z_bar"]["block_nrpt"]["nll"], s_b8["frozen_Qz"]["z_bar"]["block_nrpt"]["gap_plugin"]),
        ("Block-EFP\nN=8 $z_{\\mathrm{cont}}$", s_b8["cloud_last_third"]["nll"], s_b8["frozen_Qz"]["z_cont_final"]["block_nrpt"]["nll"], s_b8["frozen_Qz"]["z_cont_final"]["block_nrpt"]["gap_plugin"]),
        ("Block-EFP\nN=64 $z_{\\mathrm{cont}}$", s_b64["cloud_last_third"]["nll"], s_b64["frozen_Qz"]["z_cont_final"]["block_nrpt"]["nll"], s_b64["frozen_Qz"]["z_cont_final"]["block_nrpt"]["gap_plugin"]),
        ("Block-EFP\nN=64 $\\bar{z}$", s_b64["cloud_last_third"]["nll"], s_b64["frozen_Qz"]["z_bar"]["block_nrpt"]["nll"], s_b64["frozen_Qz"]["z_bar"]["block_nrpt"]["gap_plugin"]),
    ]
    xs_a = np.arange(len(sen_items))
    w = 0.36
    cl_a = [it[1] for it in sen_items]
    qz_a = [it[2] for it in sen_items]
    cols_qz_a = ["#7b1fa2", "#ef6c00", "#90a4ae", "#42a5f5", "#1e88e5", "#66bb6a", "#1b5e20"]

    axA.bar(xs_a - w / 2, cl_a, width=w, color="#cfd8dc", edgecolor="#37474f", lw=0.8, label="Direct particle cloud (last 1/3)")
    bars_a = axA.bar(xs_a + w / 2, qz_a, width=w, color=cols_qz_a, edgecolor="black", lw=0.85, label="Exact Block-NRPT frozen $Q_z$")
    axA.axhline(s_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({s_base['IDEAL-1D']['nll']:.4f})")
    axA.axhline(s_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({s_base['IDEAL-2D']['nll']:.4f})")

    for i, bar in enumerate(bars_a):
        v = bar.get_height()
        axA.text(
            bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if i == len(bars_a) - 1 else "normal",
            color="#1b5e20" if i == len(bars_a) - 1 else "#212121",
        )
    axA.annotate(
        "Solves frozen-$Q_z$!\nBeats IDEAL-2D\n(gap=2.47e-3, 107 RTs)",
        xy=(xs_a[-1] + w / 2, qz_a[-1] + 0.018), xytext=(4.35, 0.345),
        fontsize=7.8, fontweight="bold", color="#1b5e20", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2, connectionstyle="arc3,rad=0.18"),
    )
    axA.set_xticks(xs_a)
    axA.set_xticklabels([it[0] for it in sen_items], fontsize=7.8)
    axA.set_ylim(0.21, 0.46)
    axA.set_ylabel("Held-out test NLL (nats, lower is better)", fontsize=9.6)
    axA.set_title("A. 106th Senate (bpv=1.0): Certified Block-NRPT Frozen-$Q_z$ vs Cloud", fontsize=10.3, pad=8)
    axA.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.94)
    axA.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel B: 106th House — Apples-to-Apples Prior-Init Block-Gibbs Frozen-Q_z
    # =========================================================================
    h_items = [
        ("Old GHMC\n(N=64, 20k)", h_p3["ghmc_meads_N64_T20k_r2"]["cloud_last_third"]["nll"], h_ctrl["old_ghmc_meads_N64_T20k_priorK32"]["nll"], h_ctrl["old_ghmc_meads_N64_T20k_priorK32"]["gap_plugin"]),
        ("Old HMC\n(N=8, 20k)", h_p3["hmc_adapted_N8_T20k_r1"]["cloud_last_third"]["nll"], h_ctrl["old_hmc_adapted_N8_T20k_priorK32"]["nll"], h_ctrl["old_hmc_adapted_N8_T20k_priorK32"]["gap_plugin"]),
        ("Old MFLD\n(N=64, 20k)", h_base["MFLD (N=64)"]["nll"], h_ctrl["old_mfld_N64_T20k_priorK32"]["nll"], h_ctrl["old_mfld_N64_T20k_priorK32"]["gap_plugin"]),
        ("Block-EFP\nN=8, 20k $\\bar{z}$", h_b20["cloud_last_third"]["nll"], h_ctrl["block_efp_N8_T20k_z_bar_priorK32"]["nll"], h_ctrl["block_efp_N8_T20k_z_bar_priorK32"]["gap_plugin"]),
        ("Block-EFP\n200k $z_T$", h_b200["cloud_last_third"]["nll"], h_b200["frozen_Qz"]["z_final"]["block_gibbs_priorK32"]["nll"], h_b200["frozen_Qz"]["z_final"]["block_gibbs_priorK32"]["gap_plugin"]),
        ("Block-EFP\n200k $\\bar{z}$ K=32", h_b200["cloud_last_third"]["nll"], h_b200["frozen_Qz"]["z_bar"]["block_gibbs_priorK32"]["nll"], h_b200["frozen_Qz"]["z_bar"]["block_gibbs_priorK32"]["gap_plugin"]),
        ("Block-EFP\n200k $\\bar{z}$ K=64", h_b200["cloud_last_third"]["nll"], h_ctrl["block_efp_N8_T200k_z_bar_priorK64"]["nll"], h_ctrl["block_efp_N8_T200k_z_bar_priorK64"]["gap_plugin"]),
    ]
    xs_b = np.arange(len(h_items))
    cl_b = [it[1] for it in h_items]
    qz_b = [it[2] for it in h_items]
    cols_qz_b = ["#d32f2f", "#ef6c00", "#7b1fa2", "#42a5f5", "#66bb6a", "#2e7d32", "#1b5e20"]

    axB.bar(xs_b - w / 2, cl_b, width=w, color="#cfd8dc", edgecolor="#37474f", lw=0.8, label="Direct particle cloud (last 1/3)")
    bars_b = axB.bar(xs_b + w / 2, qz_b, width=w, color=cols_qz_b, edgecolor="black", lw=0.85, label="Prior-init Block-Gibbs frozen $Q_z$ ($z_{\\mathrm{floor}}=10^{-3}$)")
    axB.axhline(h_base["IDEAL-1D"]["nll"], color="#1565c0", ls="--", lw=1.4, label=f"IDEAL-1D Bayes ({h_base['IDEAL-1D']['nll']:.4f})")
    axB.axhline(h_base["IDEAL-2D"]["nll"], color="#2e7d32", ls=":", lw=1.6, label=f"IDEAL-2D Bayes ({h_base['IDEAL-2D']['nll']:.4f})")
    axB.axhline(h_base["DW-NOMINATE*"]["nll"], color="#616161", ls="-.", lw=1.2, label=f"DW-NOMINATE* ({h_base['DW-NOMINATE*']['nll']:.4f})")

    for i, bar in enumerate(bars_b):
        v = bar.get_height()
        axB.text(
            bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.4f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if i >= 5 else "normal",
            color="#1b5e20" if i >= 5 else "#212121",
        )
    axB.annotate(
        "Beats IDEAL-2D!\nCloud: 0.2456 (-54σ)\nFrozen $Q_{\\bar{z}}$: 0.2592",
        xy=(xs_b[5] + w / 2, qz_b[5] + 0.011), xytext=(4.85, 0.322),
        fontsize=7.8, fontweight="bold", color="#1b5e20", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2, connectionstyle="arc3,rad=0.18"),
    )
    axB.set_xticks(xs_b)
    axB.set_xticklabels([it[0] for it in h_items], fontsize=7.8)
    axB.set_ylim(0.22, 0.39)
    axB.set_ylabel("Held-out test NLL (nats, lower is better)", fontsize=9.6)
    axB.set_title("B. 106th House (bpv=1.0): Apples-to-Apples Prior-BG Frozen-$Q_z$ vs Cloud", fontsize=10.3, pad=8)
    axB.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)
    axB.grid(True, axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel C: Log-Scale Fixed-Point Gap Collapse (Senate & House)
    # =========================================================================
    gap_rows = [
        ("Senate | MFLD (N=64, 20k) [Block-NRPT]", s_val["mfld_N64"]["block_nrpt"]["gap_plugin"], "#7b1fa2"),
        ("Senate | Old HMC (N=8, 100k) [Block-NRPT]", s_val["hmc_adapted_N8_T100k_r1"]["block_nrpt"]["gap_plugin"], "#ef6c00"),
        ("Senate | Block-EFP N=8 20k $\\bar{z}$ [Block-NRPT]", s_b8["frozen_Qz"]["z_bar"]["block_nrpt"]["gap_plugin"], "#42a5f5"),
        ("Senate | Block-EFP N=8 20k $z_{\\mathrm{cont}}$ [Block-NRPT]", s_b8["frozen_Qz"]["z_cont_final"]["block_nrpt"]["gap_plugin"], "#1e88e5"),
        ("Senate | Block-EFP N=64 20k $\\bar{z}$ [Block-NRPT]", s_b64["frozen_Qz"]["z_bar"]["block_nrpt"]["gap_plugin"], "#1b5e20"),
        ("House  | Old GHMC (N=64, 20k) [Prior-BG K=32]", h_ctrl["old_ghmc_meads_N64_T20k_priorK32"]["gap_plugin"], "#d32f2f"),
        ("House  | Old HMC (N=8, 20k) [Prior-BG K=32]", h_ctrl["old_hmc_adapted_N8_T20k_priorK32"]["gap_plugin"], "#ef6c00"),
        ("House  | Old MFLD (N=64, 20k) [Prior-BG K=32]", h_ctrl["old_mfld_N64_T20k_priorK32"]["gap_plugin"], "#7b1fa2"),
        ("House  | Block-EFP N=8 20k $\\bar{z}$ [Prior-BG K=32]", h_ctrl["block_efp_N8_T20k_z_bar_priorK32"]["gap_plugin"], "#42a5f5"),
        ("House  | Block-EFP N=8 200k $\\bar{z}$ [Prior-BG K=64]", h_ctrl["block_efp_N8_T200k_z_bar_priorK64"]["gap_plugin"], "#1b5e20"),
    ]
    ys_c = np.arange(len(gap_rows))
    vals_c = [r[1] for r in gap_rows]
    cols_c = [r[2] for r in gap_rows]
    axC.barh(ys_c, vals_c, color=cols_c, edgecolor="black", lw=0.75, height=0.66, alpha=0.90)
    axC.axhline(4.5, color="#455a64", ls="--", lw=1.1, alpha=0.7)
    axC.set_xscale("log")
    axC.set_xlim(1.2e-3, 1.8)
    for i, v in enumerate(vals_c):
        extra = ""
        if i == 4:
            extra = "  (70.6× below MFLD N=64)"
        elif i == 9:
            extra = "  (31.4× below GHMC / 7.8× MFLD)"
        axC.text(
            v * 1.15, i, f"{v:.2e}{extra}", va="center", ha="left", fontsize=7.6,
            fontweight="bold" if i in (4, 9) else "normal",
            color="#1b5e20" if i in (4, 9) else "#212121",
        )
    axC.set_yticks(ys_c)
    axC.set_yticklabels([r[0] for r in gap_rows], fontsize=7.9)
    axC.invert_yaxis()
    axC.set_xlabel(r"Fixed-point divergence gap $\widehat{G}(z)/\lambda$ (log scale, lower is better)", fontsize=9.4)
    axC.set_title("C. Fixed-Point Gap Collapse Across Senate (Block-NRPT) & House (Prior-BG)", fontsize=10.1, pad=8)
    axC.grid(True, axis="x", which="both", ls=":", alpha=0.45)

    # =========================================================================
    # Panel D: Frozen-Q_z Reliability Curves (Overconfidence Eliminated!)
    # =========================================================================
    rel_curves = [
        ("Senate IDEAL-2D Bayes", s_base["IDEAL-2D"], "#00838f", "s", ":", 1.6),
        ("Senate Old MFLD N=64 [Block-NRPT]", s_val["mfld_N64"]["block_nrpt"], "#9c27b0", "^", "--", 1.7),
        ("Senate Block-EFP N=64 $\\bar{z}$ [Block-NRPT]", s_b64["frozen_Qz"]["z_bar"]["block_nrpt"], "#1b5e20", "o", "-", 2.3),
        ("House Old GHMC N=64 [Prior-BG]", h_ctrl["old_ghmc_meads_N64_T20k_priorK32"], "#d32f2f", "x", "--", 1.7),
        ("House Block-EFP 200k $\\bar{z}$ [Prior-BG K=64]", h_ctrl["block_efp_N8_T200k_z_bar_priorK64"], "#1565c0", "D", "-", 2.2),
    ]
    for nm, item, col, mk, ls, lw in rel_curves:
        bins = item["bins"]
        xs_r = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
        ys_r = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
        axD.plot(
            xs_r, ys_r, color=col, marker=mk, ls=ls, lw=lw, ms=4.3, alpha=0.92,
            label=f"{nm} (NLL={item['nll']:.4f}, ECE={item['ece']:.4f})",
        )
    axD.plot([-9.5, 9.5], [-9.5, 9.5], color="black", lw=1.0, alpha=0.55, label="Perfect calibration")
    axD.set_xlim(-9.2, 9.2)
    axD.set_ylim(-7.0, 7.6)
    axD.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=9.6)
    axD.set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=9.6)
    axD.set_title("D. Frozen-$Q_z$ Calibration: S-Curve Overconfidence Eliminated", fontsize=10.2, pad=22)

    prob_ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]
    logit_ticks = [math.log(p / (1.0 - p)) for p in prob_ticks]
    prob_labels = ["0.1%", "1%", "5%", "20%", "50%", "80%", "95%", "99%", "99.9%"]
    ax_top = axD.twiny()
    ax_top.set_xlim(axD.get_xlim())
    vis = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if -9.2 <= lt <= 9.2]
    ax_top.set_xticks([v[0] for v in vis])
    ax_top.set_xticklabels([v[1] for v in vis], fontsize=7.6)

    axD.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94)
    axD.grid(True, ls=":", alpha=0.45)

    fig.tight_layout()
    out_png = FIG_ROOT / "paper_block_efp_qz_breakthrough.png"
    out_pdf = FIG_ROOT / "paper_block_efp_qz_breakthrough.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
