#!/usr/bin/env python3
"""Generate publication figures for the multimodal MCMC & PrO-EFP overnight study."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def plot_phase1_senate_qz_shootout(out_png: Path, out_pdf: Path) -> None:
    """Figure 1: Phase 1 Frozen-Q_z MCMC Shootout on 106th Senate (bpv=1.0, lambda=n)."""
    sen_root = RESULTS_ROOT / "senate_bpv1p0"
    p1a_dir = sen_root / "phase1_qz_shootout" / "alg1_N8"
    p1b = json.loads((sen_root / "phase1b_stabilized_qz" / "phase1b_summary.json").read_text(encoding="utf-8"))
    s_base = json.loads((sen_root / "summary.json").read_text(encoding="utf-8"))

    # Gather all samplers evaluated on old alg1_N8
    alg1_old_cold = s_base["fresh_chains"]["alg1_N8"]
    alg1_old_row = [r for r in s_base["table_rows"] if r["method"] == "Algorithm 1"][0]
    p1a = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in p1a_dir.glob("*.json") if p.name != "summary.json"}
    p1b_a1 = p1b["targets"]["alg1_N8"]
    p1b_m64 = p1b["targets"]["mfld_N64"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)

    # ---------------- Panel A: Mixing Plane (max_rhat_inv vs med_ess_inv) ----------------
    # Shade certified mixing zone: max_rhat_inv <= 1.10 and med_ess_inv >= 200
    ax1.axvspan(0.98, 1.10, ymin=0.0, ymax=1.0, color="#e8f5e9", alpha=0.50, zorder=0)
    rect = mpatches.Rectangle((0.98, 200), 0.12, 2400, facecolor="#c8e6c9", edgecolor="#2e7d32",
                              linestyle="--", linewidth=1.2, alpha=0.65, zorder=1)
    ax1.add_patch(rect)
    ax1.annotate(
        "Certified Mixing Zone\n($\\hat{R}\\leq 1.10$, ESS$\\geq 200$)",
        xy=(1.08, 1650), xytext=(1.22, 1650),
        fontsize=8.0, color="#1b5e20", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.1),
        zorder=7,
    )

    # (label, max_rhat, med_ess, color, marker, (dx, dy), ha)
    pts = [
        ("NRPT-v2 ($\\tau_0=0.30$)\n[alg1_N8, 32 RTs]", p1b_a1["nrpt_v2_warm"]["max_rhat_inv"], p1b_a1["nrpt_v2_warm"]["med_ess_inv"], "#1b5e20", "*", (22, -4), "left"),
        ("NRPT-v2 ($\\tau_0=0.30$)\n[mfld_N64, 17 RTs]", p1b_m64["nrpt_v2_warm"]["max_rhat_inv"], p1b_m64["nrpt_v2_warm"]["med_ess_inv"], "#2e7d32", "P", (20, -4), "left"),
        ("NRPT-v2 ($\\tau_0=0$)", p1a["nrpt_v2"]["max_rhat_inv"], p1a["nrpt_v2"]["med_ess_inv"], "#00838f", "D", (-14, -22), "center"),
        ("MCLMC (adapted)", p1b_a1["mclmc"]["max_rhat_inv"], p1b_a1["mclmc"]["med_ess_inv"], "#6a1b9a", "s", (-10, 18), "right"),
        ("NUTS ($K=16$)", p1b_a1["nuts_K16"]["max_rhat_inv"], p1b_a1["nuts_K16"]["med_ess_inv"], "#1565c0", "o", (12, 14), "left"),
        ("inf-MALA + DE", p1a["inf_mala_de"]["max_rhat_inv"], p1a["inf_mala_de"]["med_ess_inv"], "#ef6c00", "^", (10, -14), "left"),
        ("GHMC+MEADS (pol88)", p1b_a1["ghmc_meads_pol88"]["max_rhat_inv"], p1b_a1["ghmc_meads_pol88"]["med_ess_inv"], "#c62828", "v", (10, 8), "left"),
        ("pCN (grad-free)", p1a["pcn"]["max_rhat_inv"], p1a["pcn"]["med_ess_inv"], "#6d4c41", "X", (10, -10), "left"),
        ("GHMC+MEADS + DE", p1b_a1["ghmc_meads_pol88_de"]["max_rhat_inv"], p1b_a1["ghmc_meads_pol88_de"]["med_ess_inv"], "#ad1457", "d", (-10, 12), "right"),
        ("Old Cold HMC ($K=8$)", alg1_old_cold["max_rhat_param"], alg1_old_cold["med_ess_param"], "#424242", "h", (-12, -26), "center"),
    ]

    for lbl, rx, ey, col, mk, (dx, dy), ha in pts:
        ms = 12.5 if mk == "*" else 8.0
        ax1.scatter([rx], [ey], color=col, marker=mk, s=ms**2, edgecolor="white", linewidth=0.7, zorder=5)
        ax1.annotate(
            lbl, xy=(rx, ey), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.9, color=col, fontweight="bold" if "NRPT-v2 ($\\tau_0=0.30$)" in lbl else "normal",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
            zorder=6,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.98, 7.2)
    ax1.set_ylim(10, 2400)
    ax1.set_xticks([1.0, 1.1, 1.5, 2.0, 3.0, 5.0])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel(r"Worst reflection-invariant $\max \hat{R}_{\mathrm{inv}}$ (log scale, lower is better)", fontsize=9.8)
    ax1.set_ylabel(r"Median bulk ESS (log scale, higher is better)", fontsize=9.8)
    ax1.set_title("A. Frozen-$Q_z$ Mixing Plane (106th Senate, bpv=1.0, $\\lambda=n$)", fontsize=10.6, pad=8)
    ax1.grid(True, which="both", ls=":", alpha=0.4)

    # ---------------- Panel B: Apparent vs Certified Gap & Frozen NLL ----------------
    methods = [
        ("Cold HMC\n(old)", alg1_old_cold["gap_plugin"], alg1_old_row["nll"],
         s_base["fresh_chains"]["mfld_N64"]["gap_plugin"], s_base["mfld_diag"]["64"]["nll_fresh_Qz"]),
        ("GHMC+\nMEADS", p1b_a1["ghmc_meads_pol88"]["gap_plugin"], p1b_a1["ghmc_meads_pol88"]["nll"],
         p1b_m64["ghmc_meads_pol88"]["gap_plugin"], p1b_m64["ghmc_meads_pol88"]["nll"]),
        ("NUTS\n($K=16$)", p1b_a1["nuts_K16"]["gap_plugin"], p1b_a1["nuts_K16"]["nll"],
         p1b_m64["nuts_K16"]["gap_plugin"], p1b_m64["nuts_K16"]["nll"]),
        ("MCLMC\n(adapt)", p1b_a1["mclmc"]["gap_plugin"], p1b_a1["mclmc"]["nll"],
         p1b_m64["mclmc"]["gap_plugin"], p1b_m64["mclmc"]["nll"]),
        ("NRPT-v2\n($\\tau_0=0.30$)\n[CERTIFIED]", p1b_a1["nrpt_v2_warm"]["gap_plugin"], p1b_a1["nrpt_v2_warm"]["nll"],
         p1b_m64["nrpt_v2_warm"]["gap_plugin"], p1b_m64["nrpt_v2_warm"]["nll"]),
        ("SMC\n($\\tau_0=0.30$)\n[collapse]", p1b_a1["smc_warm"]["gap_plugin"], p1b_a1["smc_warm"]["nll"],
         p1b_m64["smc_warm"]["gap_plugin"], p1b_m64["smc_warm"]["nll"]),
    ]

    x = np.arange(len(methods))
    w = 0.35
    g_a1 = [m[1] for m in methods]
    g_m64 = [m[3] for m in methods]
    n_a1 = [m[2] for m in methods]
    n_m64 = [m[4] for m in methods]

    bars1 = ax2.bar(x - w / 2, g_a1, width=w, color="#d62728", alpha=0.82, edgecolor="black", lw=0.6, label="Old Alg 1 (N=8) — Est. gap")
    bars2 = ax2.bar(x + w / 2, g_m64, width=w, color="#7b1fa2", alpha=0.82, edgecolor="black", lw=0.6, label="MFLD (N=64) — Est. gap")

    # Highlight certified NRPT-v2 column
    ax2.axvspan(4 - 0.48, 4 + 0.48, color="#e8f5e9", alpha=0.75, zorder=0)

    for b, nll_v in zip(bars1, n_a1):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{nll_v:.3f}",
                 ha="center", va="bottom", fontsize=7.0, color="#8e0000", rotation=90)
    for b, nll_v in zip(bars2, n_m64):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{nll_v:.3f}",
                 ha="center", va="bottom", fontsize=7.0, color="#4a0072", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods], fontsize=8.3)
    ax2.set_ylim(0.0, 0.255)
    ax2.set_ylabel(r"Estimated fixed-point gap $\widehat{G}(z)/\lambda$", fontsize=9.8)
    ax2.set_title("B. Apparent vs Certified Gap (vertical labels = frozen-$Q_z$ NLL)", fontsize=10.4, pad=8)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)
    ax2.text(1.5, 0.170, "Single-temp chains\nstay near init & under-report\ngap by 3–5×",
             ha="center", va="center", fontsize=8.0, color="#555555",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7", edgecolor="#fbc02d", lw=0.9))

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_phase2_senate_efp_shootout(out_png: Path, out_pdf: Path) -> None:
    """Figure 2: Phase 2 PrO-EFP Kernel Shootout & Linear Gap-vs-NLL Scaling Law (106th Senate)."""
    sen_root = RESULTS_ROOT / "senate_bpv1p0"
    p2 = json.loads((sen_root / "phase2_efp_shootout" / "phase2_summary.json").read_text(encoding="utf-8"))["runs"]
    p1b = json.loads((sen_root / "phase1b_stabilized_qz" / "phase1b_summary.json").read_text(encoding="utf-8"))["targets"]
    s_base = json.loads((sen_root / "summary.json").read_text(encoding="utf-8"))

    ideal1d_nll = [r["nll"] for r in s_base["table_rows"] if r["method"] == "IDEAL-1D"][0]
    ideal2d_nll = [r["nll"] for r in s_base["table_rows"] if r["method"] == "IDEAL-2D"][0]
    mfld64_wall = s_base["mfld_diag"]["64"]["wall_seconds"]
    alg1_old_wall = s_base["alg1_diag"]["wall_seconds"]
    mfld64_nrpt = p1b["mfld_N64"]["nrpt_v2_warm"]
    alg1_old_nrpt = p1b["alg1_N8"]["nrpt_v2_warm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=200)

    kern_colors = {
        "hmc_adapted": "#1565c0",
        "ghmc_meads": "#d62728",
        "pmala": "#2e7d32",
        "inf_mala": "#ef6c00",
        "pcn": "#6d4c41",
    }

    # ---------------- Panel A: Certified NRPT Gap vs Solver Wall Time ----------------
    ax1.axhline(alg1_old_nrpt["gap_plugin"], color="#9e9e9e", ls=":", lw=1.3, zorder=1)
    ax1.text(72, alg1_old_nrpt["gap_plugin"] * 1.04, f"Old Alg 1 (N=8, narrow M): {alg1_old_nrpt['gap_plugin']:.3f}",
             fontsize=7.6, color="#616161", ha="left", va="bottom")

    ax1.axhline(mfld64_nrpt["gap_plugin"], color="#7b1fa2", ls="--", lw=1.4, zorder=1)
    ax1.text(72, mfld64_nrpt["gap_plugin"] * 0.96, f"MFLD (N=64, {mfld64_wall:.0f}s): {mfld64_nrpt['gap_plugin']:.3f}",
             fontsize=7.7, color="#6a1b9a", ha="left", va="top", fontweight="bold")

    # Plot MFLD64 and Old Alg 1 as reference points too
    ax1.scatter([mfld64_wall], [mfld64_nrpt["gap_plugin"]], color="#7b1fa2", marker="P", s=105, edgecolor="white", lw=0.8, zorder=5)
    ax1.scatter([alg1_old_wall], [alg1_old_nrpt["gap_plugin"]], color="#757575", marker="X", s=95, edgecolor="white", lw=0.8, zorder=5)

    # Certified Phase 2 runs with manual clean label offsets
    offsets_a = {
        "hmc_adapted_N8_T100k_r1":  (-12, -16, "right", "HMC-adapt\nN=8, 100k"),
        "ghmc_meads_N8_T100k_r2":   (-10, -18, "right", "GHMC+MEADS\nN=8, 100k (r=2)"),
        "pmala_N64_T20k_r2":        (-12, -14, "right", "pMALA\nN=64, 20k"),
        "hmc_adapted_N64_T20k_r1":  (12, -6, "left", "HMC-adapt\nN=64, 20k"),
        "ghmc_meads_N8_T20k_r2":    (10, 12, "left", "GHMC+MEADS\nN=8, 20k"),
        "ghmc_meads_N64_T100k_r2":  (6, 20, "center", "GHMC+MEADS\nN=64, 100k"),
        "ghmc_meads_N64_T20k_r2":   (-12, -18, "right", "GHMC+MEADS\nN=64, 20k"),
        "inf_mala_N64_T20k_r2":     (-10, 10, "right", "inf-MALA\nN=64, 20k"),
        "pcn_N64_T20k_r4":          (12, 4, "left", "pCN (0 grads)\nN=64, 20k"),
    }

    # Draw 20k -> 100k progression arrows for GHMC+MEADS (N=8 and N=64)
    for (s20, s100) in [("ghmc_meads_N8_T20k_r2", "ghmc_meads_N8_T100k_r2"),
                        ("ghmc_meads_N64_T20k_r2", "ghmc_meads_N64_T100k_r2")]:
        x0, y0 = p2[s20]["efp_meta"]["wall_seconds"], p2[s20]["cert_nrpt"]["gap_plugin"]
        x1, y1 = p2[s100]["efp_meta"]["wall_seconds"], p2[s100]["cert_nrpt"]["gap_plugin"]
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4, ls="--", alpha=0.7), zorder=3)

    for slug, ent in p2.items():
        if "cert_nrpt" not in ent:
            continue
        em = ent["efp_meta"]
        cn = ent["cert_nrpt"]
        col = kern_colors[em["kernel"]]
        mk = "o" if em["N"] == 8 else "s"
        sz = 110 if em["T"] >= 100_000 else 72
        fc = col if em["T"] >= 100_000 else "white"
        ec = "white" if em["T"] >= 100_000 else col
        lw = 0.9 if em["T"] >= 100_000 else 2.0
        ax1.scatter([em["wall_seconds"]], [cn["gap_plugin"]], facecolors=fc, edgecolors=ec,
                    marker=mk, s=sz, linewidths=lw, zorder=6)
        dx, dy, ha, lbl = offsets_a[slug]
        ax1.annotate(
            lbl, xy=(em["wall_seconds"], cn["gap_plugin"]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color=col, fontweight="bold" if cn["gap_plugin"] < mfld64_nrpt["gap_plugin"] else "normal",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.6),
            zorder=7,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(68, 2600)
    ax1.set_ylim(0.013, 0.18)
    ax1.set_xlabel("PrO-EFP solver wall-clock time (seconds, log scale)", fontsize=9.8)
    ax1.set_ylabel(r"Certified NRPT-v2 gap $\widehat{G}(\bar{z})/\lambda$ (log scale, lower is better)", fontsize=9.8)
    ax1.set_title("A. Phase 2 EFP Kernel Shootout (circle=N=8, square=N=64, filled=100k)", fontsize=10.2, pad=8)
    ax1.grid(True, which="both", ls=":", alpha=0.4)

    # ---------------- Panel B: Linear Scaling Law (Certified Gap vs Frozen Q_z NLL) ----------------
    all_pts = [
        ("Old Alg 1 (N=8)", alg1_old_nrpt["gap_plugin"], alg1_old_nrpt["nll"], "#757575", "X", (-12, 12), "right"),
        ("MFLD (N=64)", mfld64_nrpt["gap_plugin"], mfld64_nrpt["nll"], "#7b1fa2", "P", (14, -4), "left"),
    ]
    offsets_b = {
        "hmc_adapted_N8_T100k_r1":  (-8, 18, "right", "HMC-adapt\nN=8 (100k)"),
        "ghmc_meads_N8_T100k_r2":   (12, -26, "left", "GHMC+MEADS N=8 (100k)"),
        "pmala_N64_T20k_r2":        (16, -2, "left", "pMALA N=64 (20k)"),
        "hmc_adapted_N64_T20k_r1":  (-12, 14, "right", "HMC-adapt N=64 (20k)"),
        "ghmc_meads_N8_T20k_r2":    (14, -6, "left", "GHMC+MEADS N=8 (20k)"),
        "ghmc_meads_N64_T100k_r2":  (-12, 18, "right", "GHMC+MEADS N=64 (100k)"),
        "ghmc_meads_N64_T20k_r2":   (-12, 12, "right", "GHMC+MEADS N=64 (20k)"),
        "inf_mala_N64_T20k_r2":     (-12, 12, "right", "inf-MALA N=64 (20k)"),
        "pcn_N64_T20k_r4":          (-12, -14, "right", "pCN N=64 (20k)"),
    }
    for slug, ent in p2.items():
        if "cert_nrpt" not in ent:
            continue
        em = ent["efp_meta"]
        cn = ent["cert_nrpt"]
        col = kern_colors[em["kernel"]]
        mk = "o" if em["N"] == 8 else "s"
        dx, dy, ha, lbl = offsets_b[slug]
        all_pts.append((lbl, cn["gap_plugin"], cn["nll"], col, mk, (dx, dy), ha))

    xs_fit = np.array([p[1] for p in all_pts], dtype=np.float64)
    ys_fit = np.array([p[2] for p in all_pts], dtype=np.float64)
    slope, intercept = np.polyfit(xs_fit, ys_fit, 1)
    r2 = float(np.corrcoef(xs_fit, ys_fit)[0, 1] ** 2)
    x_line = np.linspace(0.0, 0.135, 100)
    ax2.plot(x_line, intercept + slope * x_line, color="#263238", ls="--", lw=1.6, alpha=0.85,
             label=f"Linear fit: NLL = {intercept:.4f} + {slope:.2f}·gap ($R^2={r2:.3f}$)", zorder=2)

    # Reference horizontal lines
    ax2.axhspan(0.2384, 0.2403, color="#e8f5e9", alpha=0.8, zorder=0)
    ax2.axhline(0.2395, color="#2e7d32", ls="-", lw=1.3, label="Direct particle-cloud NLL (0.2384–0.2403)", zorder=1)
    ax2.axhline(ideal2d_nll, color="#1976d2", ls="-.", lw=1.2, label=f"IDEAL-2D Bayes ({ideal2d_nll:.4f})", zorder=1)
    ax2.axhline(ideal1d_nll, color="#0288d1", ls=":", lw=1.3, label=f"IDEAL-1D Bayes ({ideal1d_nll:.4f})", zorder=1)

    for lbl, gx, ny, col, mk, (dx, dy), ha in all_pts:
        ax2.scatter([gx], [ny], color=col, marker=mk, s=78, edgecolor="white", lw=0.7, zorder=5)
        ax2.annotate(
            lbl, xy=(gx, ny), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.55),
            zorder=6,
        )

    ax2.set_xlim(-0.002, 0.138)
    ax2.set_ylim(0.232, 0.390)
    ax2.set_xlabel(r"Certified NRPT-v2 fixed-point gap $\widehat{G}(\bar{z})/\lambda$", fontsize=9.8)
    ax2.set_ylabel(r"Certified frozen-$Q_{\bar{z}}$ test NLL (nats)", fontsize=9.8)
    ax2.set_title("B. Scaling Law: Frozen-$Q_{\\bar{z}}$ NLL Extrapolates to Cloud NLL as Gap $\\to 0$", fontsize=10.0, pad=8)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.93)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_phase3_house_deliverable(out_png: Path, out_pdf: Path) -> None:
    """Figure 3: Updated 106th House (bpv=1.0, lambda=n) reliability curves & solver comparison."""
    h_root = RESULTS_ROOT / "house_bpv1p0"
    s_base = json.loads((h_root / "summary.json").read_text(encoding="utf-8"))
    nrpt_a = json.loads((h_root / "phase3_house_nrpt_cert" / "house_nrpt_summary.json").read_text(encoding="utf-8"))["targets"]
    p3_path = h_root / "phase3_house_efp" / "phase2_summary.json"
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))["runs"] if p3_path.exists() else {}

    rows = {r["method"]: r for r in s_base["table_rows"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=200)

    # Panel A: Logit-logit reliability curves on 106th House (bpv=1.0)
    plot_specs = [
        ("IDEAL-1D (Bayes)", rows["IDEAL-1D"], "#1f77b4", "o", "-", 1.9),
        ("IDEAL-2D (Bayes)", rows["IDEAL-2D"], "#2ca02c", "s", "--", 1.8),
        ("DW-NOMINATE*", rows["DW-NOMINATE*"], "#616161", "^", ":", 1.6),
        ("MFLD (N=64, cloud)", rows["MFLD (N=64)"], "#7b1fa2", "P", "--", 1.9),
    ]
    if "hmc_adapted_N8_T20k_r1" in p3:
        plot_specs.append(("EFP HMC-adapt (N=8, 20k, cloud)", p3["hmc_adapted_N8_T20k_r1"]["cloud_last_third"], "#d62728", "D", "-", 2.1))
    if "ghmc_meads_N64_T20k_r2" in p3:
        plot_specs.append(("EFP GHMC+MEADS (N=64, 20k, cloud)", p3["ghmc_meads_N64_T20k_r2"]["cloud_last_third"], "#ef6c00", "v", "-.", 1.9))

    # Frozen Q_z curves: old broken cold-HMC, old NRPT-v2, and best new EFP NRPT-v2
    plot_specs.append(("Old Alg 1 (broken cold-HMC Q_z)", rows["Algorithm 1"], "#e377c2", "x", ":", 1.5))
    if "mfld_N64" in nrpt_a:
        plot_specs.append(("MFLD (N=64, NRPT-v2 Q_z)", nrpt_a["mfld_N64"], "#8e24aa", "d", ":", 1.5))
    if "hmc_adapted_N8_T20k_r1" in p3 and "cert_nrpt" in p3["hmc_adapted_N8_T20k_r1"]:
        plot_specs.append(("EFP HMC-adapt (NRPT-v2 Q_z)", p3["hmc_adapted_N8_T20k_r1"]["cert_nrpt"], "#b71c1c", "*", "-.", 1.9))

    for nm, item, col, mk, ls, lw in plot_specs:
        bins = item["bins"]
        xs = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
        ys = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=4.5, alpha=0.90,
                 label=f"{nm} ({item['nll']:.4f} / {item['ece']:.4f})")

    ax1.plot([-11, 11], [-11, 11], color="black", lw=1.1, alpha=0.55, label="Perfect calibration")
    ax1.set_xlim(-10.5, 10.5)
    ax1.set_ylim(-6.8, 7.2)
    ax1.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=9.8)
    ax1.set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=9.8)
    ax1.set_title("A. 106th House (bpv=1.0): Reliability (legend: NLL / ECE)", fontsize=10.2, pad=8)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.93)

    # Panel B: House Solver Bar Comparison (Direct Particle Cloud NLL vs Literature Baselines)
    bar_items = [
        ("IDEAL\n1D", rows["IDEAL-1D"]["nll"], rows["IDEAL-1D"]["ece"], "#1f77b4"),
        ("IDEAL\n2D", rows["IDEAL-2D"]["nll"], rows["IDEAL-2D"]["ece"], "#2ca02c"),
        ("DW-\nNOM*", rows["DW-NOMINATE*"]["nll"], rows["DW-NOMINATE*"]["ece"], "#757575"),
        ("MFLD\nN=8", rows["MFLD (N=8)"]["nll"], rows["MFLD (N=8)"]["ece"], "#ab47bc"),
        ("MFLD\nN=64", rows["MFLD (N=64)"]["nll"], rows["MFLD (N=64)"]["ece"], "#7b1fa2"),
        ("Old\nAlg1", s_base["alg1_diag"]["bank_tail_diag"]["nll"], s_base["alg1_diag"]["bank_tail_diag"]["ece"], "#90a4ae"),
    ]
    pretty_map = [
        ("ghmc_meads_N8_T20k_r2", "GHMC\n8/20k", "#ef5350"),
        ("pmala_N64_T20k_r2", "pMALA\n64/20k", "#00897b"),
        ("ghmc_meads_N8_T100k_r2", "GHMC\n8/100k", "#e53935"),
        ("ghmc_meads_N64_T20k_r2", "GHMC\n64/20k", "#c62828"),
        ("hmc_adapted_N8_T20k_r1", "HMC-ad\n8/20k", "#1565c0"),
    ]
    for slug, lbl, col in pretty_map:
        if slug in p3:
            cl = p3[slug]["cloud_last_third"]
            bar_items.append((lbl, cl["nll"], cl["ece"], col))

    bx = np.arange(len(bar_items))
    nlls = [b[1] for b in bar_items]
    eces = [b[2] for b in bar_items]
    cols = [b[3] for b in bar_items]
    bars = ax2.bar(bx, nlls, width=0.72, color=cols, alpha=0.86, edgecolor="black", lw=0.6)
    ax2.axhline(rows["IDEAL-2D"]["nll"], color="#2ca02c", ls="--", lw=1.2, alpha=0.8, label=f"IDEAL-2D ({rows['IDEAL-2D']['nll']:.4f})")
    ax2.axhline(rows["DW-NOMINATE*"]["nll"], color="#616161", ls=":", lw=1.3, alpha=0.85, label=f"DW-NOMINATE* ({rows['DW-NOMINATE*']['nll']:.4f})")
    for b, nv, ev in zip(bars, nlls, eces):
        ax2.text(b.get_x() + b.get_width() / 2, nv + 0.0010, f"{nv:.4f}\n({ev:.3f})",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold" if nv < 0.2505 else "normal")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bar_items], fontsize=7.4)
    ax2.set_ylim(0.240, 0.298)
    ax2.set_ylabel("Held-out Test NLL (nats, lower is better)", fontsize=9.8)
    ax2.set_title("B. 106th House (bpv=1.0): Particle-Cloud NLL & (ECE) vs Baselines", fontsize=10.0, pad=8)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--senate-only", action="store_true")
    args = parser.parse_args()

    plot_phase1_senate_qz_shootout(
        FIG_ROOT / "phase1_senate_qz_shootout.png",
        FIG_ROOT / "phase1_senate_qz_shootout.pdf",
    )
    plot_phase2_senate_efp_shootout(
        FIG_ROOT / "phase2_senate_efp_shootout.png",
        FIG_ROOT / "phase2_senate_efp_shootout.pdf",
    )
    if not args.senate_only:
        plot_phase3_house_deliverable(
            FIG_ROOT / "phase3_house_updated_reliability.png",
            FIG_ROOT / "phase3_house_updated_reliability.pdf",
        )
    print("Generated overnight figures in", FIG_ROOT)


if __name__ == "__main__":
    main()
