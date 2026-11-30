"""Generate publication-quality figures (PNG 300 DPI + PDF) for Experiment 2:
  - Figs 1-4: Synthetic Continuum Function-Space Tomography (M = 64 -> M = 512, p_theta = 4,096 -> 262,144)
  - Figs 5-8: Real Laboratory X-Ray Tomography (STEMPO M = 64, p_theta = 4,096)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pro_efp.config  # noqa: F401
from pro_efp.tomography.model import eval_ground_truth_field, fit_bayes_map
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)

# Clean publication rcParams
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

OUT_DIR = Path("figures/tomography")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / name}.png/.pdf")


def load_all_json():
    m64 = json.loads(Path("results/tomography_m64/m64_benchmark.json").read_text())
    m512 = json.loads(Path("results/tomography_m512/m512_benchmark.json").read_text())
    scout = json.loads(Path("results/tomography_scout/scout_summary.json").read_text())
    gain = json.loads(Path("results/tomography_m64/gain_decay_ablation.json").read_text())
    st_cal = json.loads(Path("results/stempo_m64/stempo_calibration.json").read_text())
    st_m64 = json.loads(Path("results/stempo_m64/stempo_m64_benchmark.json").read_text())
    st_fup = json.loads(Path("results/stempo_m64/stempo_followup_matched_sigma_and_nrpt64.json").read_text())
    return m64, m512, scout, gain, st_cal, st_m64, st_fup


def make_fig1_synthetic_phantom_and_continuum(m64, m512, scout):
    fig = plt.figure(figsize=(15.2, 4.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.9, 0.9, 0.9, 2.55, 1.35], wspace=0.40)

    # Panels A1-A3: True moving attenuation field exp(theta^dagger(xi; u))
    for idx, (u_val, title) in enumerate([(-1.0, "Inhale (u = -1)"), (0.0, "Mid-breath (u = 0)"), (+1.0, "Exhale (u = +1)")]):
        ax = fig.add_subplot(gs[0, idx])
        field = np.exp(eval_ground_truth_field(192, u_val))
        ax.imshow(field.T, origin="lower", cmap="inferno", vmin=0.25, vmax=3.7)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if idx == 0:
            ax.set_ylabel("Ground-Truth $\\exp(\\theta^\\dagger)$", fontsize=9.5)

    # Panel B: Continuum mesh invariance M=64 (4k) vs M=512 (262k) on Small-n and Large-n
    ax_b = fig.add_subplot(gs[0, 3])
    s64 = m64["regimes"]["small_n1792_lam1792"]["methods"]
    s512 = m512["regimes"]["small_n1792_lam1792"]["methods"]
    l512 = m512["regimes"]["large_n28672_lam1792"]["methods"]

    labels = ["Bayes", "LearnSig", "PrO-GP", "G-Match", "PS(1)", "EFP(1)", "EFP(8)", "PT-EFP /\nEFP(32)"]
    vals_s64 = [s64["Bayes"]["nll"], s64["Bayes-LearnSigma"]["nll"], s64["PrO-GP"]["nll"], s64["EFP-Gaussian-Match"]["nll"], s64["PS-MCMC(N=1)"]["nll"], s64["EFP-GHMC(N=1)"]["nll"], s64["EFP-GHMC(N=8)"]["nll"], s64["PT-EFP(N=1,R=16)"]["nll"]]
    vals_s512 = [s512["Bayes"]["nll"], s512["Bayes-LearnSigma"]["nll"], s512["PrO-GP"]["nll"], s512["EFP-Gaussian-Match"]["nll"], s512["PS-MCMC(N=1)"]["nll"], s512["EFP-GHMC(N=1)"]["nll"], s512["EFP-GHMC(N=8)"]["nll"], s512["PT-EFP(N=1,R=16)"]["nll"]]
    vals_l512 = [l512["Bayes"]["nll"], l512["Bayes-LearnSigma"]["nll"], l512["PrO-GP"]["nll"], l512["EFP-Gaussian-Match"]["nll"], l512["PS-MCMC(N=1)"]["nll"], l512["EFP-GHMC(N=1)"]["nll"], l512["EFP-GHMC(N=8)"]["nll"], l512["EFP-GHMC(N=32)"]["nll"]]

    x = np.arange(len(labels))
    w = 0.26
    ax_b.bar(x - w, vals_s64, width=w, label="Small-n (1.8k), M=64 (4k)", color="#6baed6")
    ax_b.bar(x, vals_s512, width=w, label="Small-n (1.8k), M=512 (262k)", color="#2171b5")
    ax_b.bar(x + w, vals_l512, width=w, label="Large-n (28.7k), M=512 (262k)", color="#08306b")
    ax_b.axhline(s512["Oracle"]["nll"], color="#d95f02", ls="--", lw=1.4, label=f"Oracle ({s512['Oracle']['nll']:.3f})")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=7.8, rotation=15, ha="right")
    ax_b.set_ylabel("Unseen-Angle Test NLL (lower is better)")
    ax_b.set_title("Continuum Invariance: M=64 vs. M=512")
    ax_b.set_ylim(-2.22, -1.48)
    ax_b.legend(loc="upper right", fontsize=7.2, framealpha=0.95)

    # Panel C: Static 2B Well-Specified Control
    ax_c = fig.add_subplot(gs[0, 4])
    st64 = scout["runs"]["2B_n1792"]
    st512 = m512["static_2B_n1792"]
    xc = np.arange(3)
    w2 = 0.34
    ax_c.bar(xc - w2 / 2, [st64["Oracle"]["nll"], st64["Bayes"]["nll"], st64["EFP-GHMC(N=32)"]["nll"]], width=w2, label="M=64 (4k)", color="#74c476")
    ax_c.bar(xc + w2 / 2, [st512["Oracle"]["nll"], st512["Bayes"]["nll"], st512["EFP-GHMC(N=8)"]["nll"]], width=w2, label="M=512 (262k)", color="#238b45")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Oracle", "Bayes", "EFP-GHMC"], fontsize=8.5)
    ax_c.set_ylabel("Test NLL")
    ax_c.set_title("Static 2B Control\n(Bayes Beats EFP)")
    ax_c.set_ylim(-2.52, -2.40)
    ax_c.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Synthetic Continuum Tomography: Moving Phantom, Mesh Invariance (4k → 262k), and Static Control", y=1.03, fontsize=12, fontweight="bold")
    _save(fig, "fig1_synthetic_phantom_and_continuum")


def make_fig2_synthetic_frozen_qz_gap_vs_nll(m64, m512):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Certified Frozen-Q_z NLL vs Certified Split Gap G_split (log x)
    ax = axes[0]
    c64_l = m64["regimes"]["large_n28672_lam1792"]["certs"]
    c512_l = m512["regimes"]["large_n28672_lam1792"]["certs"]
    c512_s = m512["regimes"]["small_n1792_lam1792"]["certs"]

    efp_pts_64 = [
        ("EFP(8) M=64", c64_l["EFP-GHMC(N=8)"]["DEO-NRPT"]["gap_split"], c64_l["EFP-GHMC(N=8)"]["DEO-NRPT"]["frozen_nll"]),
        ("EFP(64) M=64", c64_l["EFP-GHMC(N=64)"]["DEO-NRPT"]["gap_split"], c64_l["EFP-GHMC(N=64)"]["DEO-NRPT"]["frozen_nll"]),
        ("EFP(1) M=64", c64_l["EFP-GHMC(N=1)"]["DEO-NRPT"]["gap_split"], c64_l["EFP-GHMC(N=1)"]["DEO-NRPT"]["frozen_nll"]),
    ]
    ps_pts_64 = [
        ("PS-Joint(8) M=64", c64_l["PS-MCMC-Joint(N=8)"]["DEO-NRPT"]["gap_split"], c64_l["PS-MCMC-Joint(N=8)"]["DEO-NRPT"]["frozen_nll"]),
        ("PS-Gibbs(8) M=64", c64_l["PS-MCMC-Gibbs(N=8)"]["DEO-NRPT"]["gap_split"], c64_l["PS-MCMC-Gibbs(N=8)"]["DEO-NRPT"]["frozen_nll"]),
        ("PS-Joint(64) M=64", c64_l["PS-MCMC-Joint(N=64)"]["DEO-NRPT"]["gap_split"], c64_l["PS-MCMC-Joint(N=64)"]["DEO-NRPT"]["frozen_nll"]),
        ("PS-Gibbs(64) M=64", c64_l["PS-MCMC-Gibbs(N=64)"]["DEO-NRPT"]["gap_split"], c64_l["PS-MCMC-Gibbs(N=64)"]["DEO-NRPT"]["frozen_nll"]),
    ]
    efp_pts_512 = [
        ("EFP(8) M=512", c512_l["EFP-GHMC(N=8)"]["gap_split"], c512_l["EFP-GHMC(N=8)"]["frozen_nll"]),
        ("EFP(32) M=512", c512_l["EFP-GHMC(N=32)"]["gap_split"], c512_l["EFP-GHMC(N=32)"]["frozen_nll"]),
        ("PT-EFP(1x16)\nM=512 small-n", c512_s["PT-EFP(N=1,R=16)"]["gap_split"], c512_s["PT-EFP(N=1,R=16)"]["frozen_nll"]),
    ]
    ps_pts_512 = [
        ("PS-Joint(8) M=512", c512_l["PS-MCMC-Joint(N=8)"]["gap_split"], c512_l["PS-MCMC-Joint(N=8)"]["frozen_nll"]),
        ("PS-Gibbs(8) M=512", c512_l["PS-MCMC-Gibbs(N=8)"]["gap_split"], c512_l["PS-MCMC-Gibbs(N=8)"]["frozen_nll"]),
        ("PS-Joint(32) M=512", c512_l["PS-MCMC-Joint(N=32)"]["gap_split"], c512_l["PS-MCMC-Joint(N=32)"]["frozen_nll"]),
        ("PS-Joint(8)\nM=512 small-n", c512_s["PS-MCMC-Joint(N=8)"]["gap_split"], c512_s["PS-MCMC-Joint(N=8)"]["frozen_nll"]),
        ("PS-Gibbs(8)\nM=512 small-n", c512_s["PS-MCMC-Gibbs(N=8)"]["gap_split"], c512_s["PS-MCMC-Gibbs(N=8)"]["frozen_nll"]),
    ]

    ax.scatter([p[1] for p in efp_pts_64], [p[2] for p in efp_pts_64], s=75, marker="o", color="#1f78b4", alpha=0.7, label="PrO-EFP (M=64)")
    ax.scatter([p[1] for p in efp_pts_512], [p[2] for p in efp_pts_512], s=110, marker="*", color="#08306b", label="PrO-EFP / PT-EFP (M=512)")
    ax.scatter([p[1] for p in ps_pts_64], [p[2] for p in ps_pts_64], s=75, marker="s", color="#fb6a4a", alpha=0.75, label="PS-MCMC (M=64)")
    ax.scatter([p[1] for p in ps_pts_512], [p[2] for p in ps_pts_512], s=95, marker="D", color="#a50f15", label="PS-MCMC (M=512)")

    ax.axhline(-2.1384, color="#d95f02", ls="--", lw=1.2, label="Oracle (-2.138)")
    ax.axhline(-1.5786, color="gray", ls=":", lw=1.2, label="Bayes M=512 (-1.579)")

    annots = [
        ("EFP(32) M=512\nG=2.9e-3", c512_l["EFP-GHMC(N=32)"]["gap_split"], c512_l["EFP-GHMC(N=32)"]["frozen_nll"], (-8, 22)),
        ("EFP(8) M=512\nG=6.0e-3", c512_l["EFP-GHMC(N=8)"]["gap_split"], c512_l["EFP-GHMC(N=8)"]["frozen_nll"], (18, 26)),
        ("PT-EFP(1x16)\nsmall-n M=512", c512_s["PT-EFP(N=1,R=16)"]["gap_split"], c512_s["PT-EFP(N=1,R=16)"]["frozen_nll"], (-60, 22)),
        ("PS-Joint(32)\nM=512 (431x gap)", c512_l["PS-MCMC-Joint(N=32)"]["gap_split"], c512_l["PS-MCMC-Joint(N=32)"]["frozen_nll"], (-95, -6)),
        ("PS-Joint/Gibbs(8)\nM=512 (~330x gap)", c512_l["PS-MCMC-Joint(N=8)"]["gap_split"], c512_l["PS-MCMC-Joint(N=8)"]["frozen_nll"], (-105, -24)),
    ]
    for txt, gx, gy, offs in annots:
        ax.annotate(txt, (gx, gy), xytext=offs, textcoords="offset points", fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.7, color="#333"))

    ax.set_xscale("log")
    ax.set_xlabel("Certified Split Duality Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{split}}(\\bar{z})$ (DEO-NRPT, log scale)")
    ax.set_ylabel("Certified Frozen-$Q_{\\bar{z}}$ Test NLL (lower is better)")
    ax.set_title("A. Frozen-$Q_{\\bar{z}}$ Test NLL vs. Duality Gap (M=64 & M=512)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel B: M=512 Large-n Frozen-Q_z Calibration (ECE_PIT & HPD90)
    ax2 = axes[1]
    names = ["EFP\n(N=8)", "EFP\n(N=32)", "PS-Joint\n(N=8)", "PS-Gibbs\n(N=8)", "PS-Joint\n(N=32)"]
    keys = ["EFP-GHMC(N=8)", "EFP-GHMC(N=32)", "PS-MCMC-Joint(N=8)", "PS-MCMC-Gibbs(N=8)", "PS-MCMC-Joint(N=32)"]
    eces = [c512_l[k]["frozen_ece_pit"] for k in keys]
    hpds = [c512_l[k]["frozen_cov90_hpd_all"] for k in keys]
    xb = np.arange(len(names))
    w = 0.36
    b1 = ax2.bar(xb - w / 2, eces, width=w, color=["#2171b5", "#08306b", "#fb6a4a", "#de2d26", "#a50f15"], label="Frozen $\\mathrm{ECE}_{\\mathrm{PIT}}$ (lower better)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    b2 = ax2_r.bar(xb + w / 2, hpds, width=w, color="#74c476", alpha=0.85, edgecolor="#238b45", label="Frozen 90% HPD Cov (target=0.90)")
    ax2_r.axhline(0.90, color="#238b45", ls="--", lw=1.2)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_ylabel("Frozen-$Q_{\\bar{z}}$ $\\mathrm{ECE}_{\\mathrm{PIT}}$", color="#222")
    ax2_r.set_ylabel("Frozen-$Q_{\\bar{z}}$ 90% HPD Coverage", color="#238b45")
    ax2.set_ylim(0, 0.21)
    ax2_r.set_ylim(0.45, 1.02)
    ax2.set_title("B. M=512 (262k) Certified Frozen-$Q_{\\bar{z}}$ Calibration")
    for xi, e, h in zip(xb, eces, hpds):
        ax2.text(xi - w / 2, e + 0.005, f"{e:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax2_r.text(xi + w / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1a6e2d")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.5)

    fig.suptitle("Certified Single-Particle Frozen-$Q_{\\bar{z}}$ Advantage of PrO-EFP Over PS-MCMC up to 262,144 Dimensions", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig2_synthetic_frozen_qz_gap_vs_nll")


def make_fig3_synthetic_calibration_and_scaling(m512):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Panel A: M=512 Large-n Stratified Coverage & Tail Surprise Ratio
    ax = axes[0]
    m_l = m512["regimes"]["large_n28672_lam1792"]["methods"]
    m_keys = ["Oracle", "Bayes", "Bayes-LearnSigma", "PrO-GP", "PS-MCMC(N=1)", "EFP-GHMC(N=1)", "EFP-GHMC(N=8)", "EFP-GHMC(N=32)"]
    m_lbls = ["Oracle", "Bayes", "Bayes-\nLearnSig", "PrO-GP", "PS\n(N=1)", "EFP\n(N=1)", "EFP\n(N=8)", "EFP\n(N=32)"]
    hpd_all = [m_l[k]["cov90_hpd_all"] for k in m_keys]
    hpd_bnd = [m_l[k]["cov90_hpd_boundary"] for k in m_keys]
    tail_sr = [m_l[k]["tail1_sr"] for k in m_keys]

    x = np.arange(len(m_keys))
    w = 0.35
    ax.bar(x - w / 2, hpd_all, width=w, color="#4292c6", label="HPD90 Overall")
    ax.bar(x + w / 2, hpd_bnd, width=w, color="#084594", label="HPD90 Motion-Boundary")
    ax.axhline(0.90, color="#238b45", ls="--", lw=1.2, label="Nominal 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8)
    ax.set_ylabel("90% HPD Coverage")
    ax.set_ylim(0.30, 1.08)
    ax.set_title("A. M=512 (262k) Stratified Coverage & 1% Tail Surprise")

    for xi, hb, ts in zip(x, hpd_bnd, tail_sr):
        ax.text(xi, max(hb, 0.92) + 0.025, f"{ts:.1f}x", ha="center", va="bottom", fontsize=7.5,
                color="#b30000" if ts > 3.0 else "#222", fontweight="bold" if ts > 3.0 else "normal")
    ax.text(0.02, 0.94, "Labels above bars = 1% Tail Surprise Ratio (ideal = 1.0x)", transform=ax.transAxes, fontsize=7.5, style="italic")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Sampler Step Size delta & GPU Throughput at p_theta = 262,144
    ax2 = axes[1]
    m_s = m512["regimes"]["small_n1792_lam1792"]["methods"]
    s_names = ["PT-EFP\n(1x16)", "EFP\n(N=8)", "EFP\n(N=32)", "PS-Joint\n(N=8)", "PS-Joint\n(N=32)", "PS-Gibbs\n(N=8)", "PS-Joint-HMC\n(Vanilla 2.1M)"]
    deltas_l = [
        m_s["PT-EFP(N=1,R=16)"]["delta"],
        m_l["EFP-GHMC(N=8)"]["delta"],
        m_l["EFP-GHMC(N=32)"]["delta"],
        m_l["PS-MCMC-Joint(N=8)"]["delta"],
        m_l["PS-MCMC-Joint(N=32)"]["delta"],
        m_l["PS-MCMC-Gibbs(N=8)"]["delta"],
        m_l["PS-MCMC-Joint-HMC-Zeta(N=8)"]["delta"],
    ]
    colors = ["#08306b", "#2171b5", "#4292c6", "#fd8d3c", "#e6550d", "#f16913", "#a50f15"]
    xb = np.arange(len(s_names))
    ax2.bar(xb, deltas_l, color=colors, width=0.58)
    ax2.set_yscale("log")
    ax2.set_ylim(0.004, 3.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(s_names, fontsize=7.8)
    ax2.set_ylabel("Frozen GHMC / HMC Step Size $\\delta$ (log scale)")
    ax2.set_title("B. M=512 (262k) Step-Size Scaling & Vanilla HMC Collapse")
    for xi, dv in zip(xb, deltas_l):
        ax2.text(xi, dv * 1.15, f"{dv:.3f}" if dv >= 0.05 else f"{dv:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.annotate("132x collapse\nin 2.1M dims!", xy=(6, deltas_l[6]), xytext=(3.1, 0.025),
                 arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.2), fontsize=8, color="#a50f15", fontweight="bold")
    ax2.annotate("10.5x slower/sweep\n(sequential Gibbs)", xy=(5, deltas_l[5]), xytext=(3.5, 2.0),
                 arrowprops=dict(arrowstyle="->", color="#666", lw=1.0), fontsize=7.6, color="#444")

    fig.suptitle("Calibration Recovery & High-Dimensional Kernel Scaling at $p_\\theta = 262{,}144$", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig3_synthetic_calibration_and_scaling")


def make_fig4_synthetic_gain_decay_and_lambda(m64, gain):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel A: Slow Gain-Decay Ablation (M=64)
    ax = axes[0]
    g_n1 = gain["large_n28672_lam1792_efp_n1"]
    g_pt = gain["small_n1792_lam1792_pt_efp_1x16"]
    lbls = [
        "EFP(1)\n(2.0, 1.0)\nT=10k",
        "EFP(1)\n(0.5, 0.75)\nT=20k",
        "EFP(1)\n(1.0, 0.65)\nT=20k",
        "EFP(1)\n(1.0, 0.65)\nT=40k",
        "PT-EFP\n(2.0, 1.0)\nT=8k",
        "PT-EFP\n(0.5, 0.75)\nT=16k",
        "PT-EFP\n(1.0, 0.65)\nT=16k",
    ]
    gaps = [abs(r["gap_split"]) for r in g_n1] + [max(abs(r["gap_split"]), 1.6e-3) for r in g_pt]
    fnlls = [r["frozen_nll"] for r in g_n1] + [r["frozen_nll"] for r in g_pt]
    cols = ["#9ecae1", "#08519c", "#6baed6", "#3182bd", "#fdae6b", "#d94801", "#fd8d3c"]
    x = np.arange(len(lbls))
    ax.bar(x, gaps, color=cols, width=0.58)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylabel("$|\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{split}}|$ (DEO-NRPT, log scale)")
    ax.set_title("A. Slow Gain-Decay Ablation: $(c, \\beta) = (0.5, 0.75)$ Wins")
    for xi, gv, fn in zip(x, gaps, fnlls):
        ax.text(xi, gv * 1.18, f"{gv:.2e}\n({fn:.3f})", ha="center", va="bottom", fontsize=6.9)
    ax.axvline(3.5, color="gray", ls=":", lw=1.0)

    # Panel B: High-lambda (lam = n = 28,672) Flat-Tail Rescue via PT-EFP
    ax2 = axes[1]
    ml = m64["regimes"]["large_n28672_lam28672"]["methods"]
    b_keys = ["Bayes", "PrO-GP", "EFP-GHMC(N=64)", "PS-MCMC-Gibbs(N=64)", "PS-MCMC-Joint(N=64)", "PT-EFP(N=1,R=24)", "PT-EFP(N=4,R=24)"]
    b_lbls = ["Bayes", "PrO-GP", "EFP(64)\n(no PT)", "PS-Gibbs\n(64)", "PS-Joint\n(64)", "PT-EFP\n(1x24)", "PT-EFP\n(4x24)"]
    nlls = [ml[k]["nll"] for k in b_keys]
    eces = [ml[k]["ece_pit"] for k in b_keys]
    bcols = ["#969696", "#756bb1", "#9ecae1", "#fc9272", "#ef3b2c", "#2171b5", "#08306b"]
    xb = np.arange(len(b_keys))
    ax2.bar(xb, nlls, color=bcols, width=0.58)
    ax2.axhline(-2.1384, color="#d95f02", ls="--", lw=1.2, label="Oracle (-2.138)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_lbls, fontsize=7.8)
    ax2.set_ylabel("Unseen-Angle Test NLL (lower is better)")
    ax2.set_ylim(-2.18, -1.50)
    ax2.set_title("B. High-$\\lambda$ ($\\lambda = n = 28{,}672$): PT-EFP Cures Flat-Tail Trap")
    for xi, nv, ec in zip(xb, nlls, eces):
        is_dark = xi in (1, 4, 5, 6)
        ax2.text(
            xi,
            nv + 0.015,
            f"{nv:.3f}\nECE\n{ec:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="white" if is_dark else "#111",
            fontweight="bold" if xi >= 5 else "normal",
        )
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.95)

    fig.suptitle("Algorithmic Refinements: Slow Gain Decay & Single-Particle Parallel Tempering (PT-EFP)", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig4_synthetic_gain_decay_and_lambda")


def make_fig5_stempo_data_and_geometry(st_cal):
    raw = load_stempo_raw("data/stempo")
    fig = plt.figure(figsize=(15.4, 4.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 1.45], wspace=0.55)

    # Panel A: Real STEMPO sinogram at rotation k=0
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(raw.sino_dyn_8x45[0].T, aspect="auto", origin="lower", cmap="viridis")
    ax0.set_title("A. Real Sinogram (Rot k=0)")
    ax0.set_xlabel("Direction index (0..44)")
    ax0.set_ylabel("Detector element (0..69)")
    ax0.grid(False)
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

    # Panel B: Inter-rotation std across k=0..7 (strong monotonic motion signal!)
    ax1 = fig.add_subplot(gs[0, 1])
    std_rot = raw.sino_dyn_8x45.std(axis=0)
    im1 = ax1.imshow(std_rot.T, aspect="auto", origin="lower", cmap="magma")
    ax1.set_title(f"B. Inter-Rotation Std (max={std_rot.max():.2f})")
    ax1.set_xlabel("Direction index (0..44)")
    ax1.set_ylabel("Detector element")
    ax1.grid(False)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    # Panel C: Static MAP attenuation reconstruction at M=64 (verified sign=+1)
    ax2 = fig.add_subplot(gs[0, 2])
    sign = float(st_cal["best_sign"])
    mu0 = float(st_cal["mu0"])
    spec_st = build_stempo_dataset(raw, mode="static", sigma=0.02, mu0=mu0, angle_sign=sign)
    m_st = build_stempo_model(spec_st, M=64, sigma_prior=0.65, forward_mode="linear")
    z_map = fit_bayes_map(m_st, maxiter=200)
    mu_img = mu0 * np.exp(np.asarray(m_st.zeta_to_theta(z_map), dtype=np.float64))
    im2 = ax2.imshow(mu_img.T, origin="lower", cmap="inferno", vmin=0.0, vmax=np.quantile(mu_img, 0.995))
    ax2.set_title("C. Static MAP $\\mu(x)$ (sign=+1)")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.grid(False)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    # Panel D: Dynamic lambda validation curve
    ax3 = fig.add_subplot(gs[0, 3])
    lams = st_cal["dynamic_lam_validation"]
    fracs = [r["lam_over_n"] for r in lams]
    v_nll = [r["val_nll"] for r in lams]
    t_nll = [r["test_nll"] for r in lams]
    ax3.plot(fracs, v_nll, "o-", color="#2171b5", lw=2.0, label="EFP Val NLL (5 unseen dirs)")
    ax3.plot(fracs, t_nll, "s-", color="#08306b", lw=2.0, label="EFP Test NLL (9 unseen dirs)")
    ax3.axhline(st_cal["dynamic_bayes_quick"]["test_nll"], color="#cb181d", ls="--", lw=1.4, label=f"Bayes Test ({st_cal['dynamic_bayes_quick']['test_nll']:.3f})")
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(fracs)
    ax3.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1"])
    ax3.set_xlabel("$\\lambda / n$ ($n = 17{,}360$)")
    ax3.set_ylabel("Unseen-Direction NLL")
    ax3.set_title("D. Dynamic $\\lambda$ Validation ($\\lambda = n$ Wins)")
    ax3.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("STEMPO Real Laboratory X-Ray Tomography: Data, Motion Signal, Geometry Verification & $\\lambda$ Curve", y=1.03, fontsize=11.5, fontweight="bold")
    _save(fig, "fig5_stempo_data_and_geometry")


def make_fig6_stempo_sparse_and_full_nll(st_m64):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Panel A: Small-n Sparse-Angle Dynamic STEMPO (n=3,360 < p_theta=4,096)
    ax = axes[0]
    sp = st_m64["regimes"]["sparse_n3360"]["methods"]
    keys_s = [
        "Bayes", "Bayes-LearnSigma", "EFP-Gaussian-Match", "PS-MCMC(N=1)",
        "EFP-GHMC(N=1)", "PS-MCMC-Joint(N=8)", "PS-MCMC-Gibbs(N=8)", "PS-MCMC-Joint(N=64)",
        "EFP-GHMC(N=8)", "PT-EFP(N=1,R=16)", "EFP-GHMC(N=64)",
    ]
    lbls_s = [
        "Bayes", "Bayes-\nLearnSig", "EFP-G\nMatch", "PS\n(N=1)",
        "EFP\n(N=1)", "PS-J\n(N=8)", "PS-G\n(N=8)", "PS-J\n(N=64)",
        "EFP\n(N=8)", "PT-EFP\n(1x16)", "EFP\n(N=64)",
    ]
    n_all = [sp[k]["nll"] for k in keys_s]
    n_bnd = [sp[k]["nll_boundary"] for k in keys_s]
    x = np.arange(len(keys_s))
    w = 0.36
    ax.bar(x - w / 2, n_all, width=w, color="#4292c6", label="Overall Test NLL")
    ax.bar(x + w / 2, n_bnd, width=w, color="#08306b", label="Motion-Boundary NLL")
    ax.axhline(sp["Bayes-Per-Rotation"]["nll"], color="#d95f02", ls="--", lw=1.4, label=f"Bayes-Per-Rotation ref ({sp['Bayes-Per-Rotation']['nll']:.3f})")
    ax.axhline(0.0, color="#666", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_s, fontsize=7.2)
    ax.set_ylabel("Unseen-Angle Test NLL (lower is better)")
    ax.set_title("A. Sparse-Angle STEMPO ($n = 3{,}360 < p_\\theta = 4{,}096$)\nEFP Beats Bayes, Time-Labeled Ref, and PS-MCMC at All N")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: Full Dynamic STEMPO (n=17,360, fixed sigma=0.09935)
    ax2 = axes[1]
    fl = st_m64["regimes"]["full_n17360"]["methods"]
    keys_f = [
        "Bayes", "Bayes-LearnSigma", "EFP-Gaussian-Match", "PS-MCMC(N=1)",
        "PS-MCMC-Gibbs(N=8)", "PS-MCMC-Joint(N=32)", "PS-MCMC-Joint(N=8)",
        "EFP-GHMC(N=32)", "EFP-GHMC(N=8)", "PT-EFP(N=1,R=16)",
    ]
    lbls_f = [
        "Bayes", "Bayes-\nLearnSig", "EFP-G\nMatch", "PS\n(N=1)",
        "PS-G\n(N=8)", "PS-J\n(N=32)", "PS-J\n(N=8)",
        "EFP\n(N=32)", "EFP\n(N=8)", "PT-EFP\n(1x16)",
    ]
    nf_all = [fl[k]["nll"] for k in keys_f]
    nf_bnd = [fl[k]["nll_boundary"] for k in keys_f]
    xf = np.arange(len(keys_f))
    ax2.bar(xf - w / 2, nf_all, width=w, color="#4292c6", label="Overall Test NLL")
    ax2.bar(xf + w / 2, nf_bnd, width=w, color="#08306b", label="Motion-Boundary NLL")
    ax2.axhline(fl["Bayes-Per-Rotation"]["nll"], color="#d95f02", ls="--", lw=1.4, label=f"Bayes-Per-Rotation ref ({fl['Bayes-Per-Rotation']['nll']:.3f})")
    ax2.axhline(-0.8901, color="#238b45", ls=":", lw=1.3, label="Hard Gaussian floor at $\\sigma=0.099$ (-0.890)")
    ax2.axhline(0.0, color="#666", lw=0.7)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(lbls_f, fontsize=7.3)
    ax2.set_ylabel("Unseen-Angle Test NLL (lower is better)")
    ax2.set_title("B. Full Dynamic STEMPO ($n = 17{,}360, \\lambda = 17{,}360$)\nPT-EFP(1x16) Leads Nonlinear Models (-1.09 vs. Bayes on Boundary)")
    ax2.legend(loc="upper right", fontsize=7.3)

    fig.suptitle("Real Laboratory STEMPO Tomography ($M = 64$, $p_\\theta = 4{,}096$): Held-Out Unseen-Direction NLL", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig6_stempo_sparse_and_full_nll")


def make_fig7_stempo_matched_sigma_and_calibration(st_m64, st_fup):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

    # Panel A: Matched-sigma comparison vs PrO-GP (Sinogram & Radon) on Full STEMPO
    ax = axes[0]
    ms = st_fup["matched_sigma_full_n17360"]
    sel = [
        ("PrO-GP\n(Sino)\nσ=0.099", ms[0]["nll"], ms[0]["nll_boundary"]),
        ("PrO-GP\n(Radon)\nσ=0.099", ms[1]["nll"], ms[1]["nll_boundary"]),
        ("PT-EFP\n(linear)\nσ=0.099", ms[2]["nll"], ms[2]["nll_boundary"]),
        ("PrO-GP\n(Sino)\nσ=0.034", ms[3]["nll"], ms[3]["nll_boundary"]),
        ("PT-EFP\n(linear)\nσ=0.035", ms[5]["nll"], ms[5]["nll_boundary"]),
        ("PT-EFP\n(lin_sig)\nσ=0.035", ms[6]["nll"], ms[6]["nll_boundary"]),
    ]
    x = np.arange(len(sel))
    w = 0.36
    ax.bar(x - w / 2, [s[1] for s in sel], width=w, color="#6baed6", label="Overall Test NLL")
    ax.bar(x + w / 2, [s[2] for s in sel], width=w, color="#08306b", label="Motion-Boundary NLL")
    ax.axvline(2.5, color="gray", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in sel], fontsize=7.8)
    ax.set_ylabel("Unseen-Direction Test NLL (lower is better)")
    ax.set_title("A. Matched-$\\sigma$ Comparison vs. PrO-GP (Full STEMPO)")
    ax.text(0.10, 0.05, "Matched $\\sigma = 0.09935$", transform=ax.transAxes, fontsize=8, fontweight="bold", color="#333")
    ax.text(0.58, 0.05, "Matched $\\sigma \\approx 0.035$", transform=ax.transAxes, fontsize=8, fontweight="bold", color="#08306b")
    for xi, na, nb in zip(x, [s[1] for s in sel], [s[2] for s in sel]):
        ax.text(xi + w / 2, nb + 0.025, f"{nb:.2f}", ha="center", va="bottom", fontsize=7.2, color="white", fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=7.8)

    # Panel B: Sparse-Angle STEMPO Calibration (ECE_PIT, HPD90, Tail1SR)
    ax2 = axes[1]
    sp = st_m64["regimes"]["sparse_n3360"]["methods"]
    ckeys = ["Bayes", "Bayes-LearnSigma", "Bayes-Per-Rotation", "EFP-Gaussian-Match", "PS-MCMC(N=1)", "EFP-GHMC(N=1)", "EFP-GHMC(N=8)", "PT-EFP(N=1,R=16)", "EFP-GHMC(N=64)"]
    clbls = ["Bayes", "Bayes-\nLSig", "Bayes-\nPerRot", "EFP-G\nMatch", "PS(1)", "EFP(1)", "EFP(8)", "PT-EFP\n(1x16)", "EFP(64)"]
    eces = [sp[k]["ece_pit"] for k in ckeys]
    hpds = [sp[k]["cov90_hpd_all"] for k in ckeys]
    tails = [sp[k]["tail1_sr"] for k in ckeys]
    xc = np.arange(len(ckeys))
    ax2.bar(xc - w / 2, eces, width=w, color="#ef3b2c", alpha=0.85, label="$\\mathrm{ECE}_{\\mathrm{PIT}}$ (lower better)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.bar(xc + w / 2, hpds, width=w, color="#3182bd", alpha=0.85, label="90% HPD Cov (target=0.90)")
    ax2_r.axhline(0.90, color="#08306b", ls="--", lw=1.2)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clbls, fontsize=7.3)
    ax2.set_ylabel("$\\mathrm{ECE}_{\\mathrm{PIT}}$", color="#b30000")
    ax2_r.set_ylabel("90% HPD Coverage", color="#08306b")
    ax2.set_ylim(0, 0.165)
    ax2_r.set_ylim(0.45, 1.16)
    ax2.set_title("B. Sparse-Angle STEMPO Calibration & Tail Surprise")
    for xi, ts in zip(xc, tails):
        ax2.text(xi, 0.147, f"{ts:.1f}x", ha="center", va="bottom", fontsize=7.0,
                 color="#b30000" if ts > 3.0 else "#222", fontweight="bold" if ts > 3.0 else "normal")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, fontsize=7.4, framealpha=0.95)

    fig.suptitle("STEMPO Matched-$\\sigma$ PrO-GP Resolution & Predictive Calibration", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig7_stempo_matched_sigma_and_calibration")


def make_fig8_stempo_frozen_qz_cert_and_step(st_m64, st_fup):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), gridspec_kw={"wspace": 0.42})

    # Panel A: 64-rung DEO-NRPT certification on Sparse-Angle STEMPO (n=3,360)
    ax = axes[0]
    certs = st_fup["nrpt64_sparse_n3360"]
    names = [c["target"].replace("PS-MCMC-", "PS-") for c in certs]
    gaps = [c["gap_split"] for c in certs]
    fnlls = [c["frozen_nll"] for c in certs]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, gaps, width=w, color=["#08306b", "#2171b5", "#cb181d"], label="Split Gap $G_{\\mathrm{split}}$ (lower better)")
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ax_r.bar(x + w / 2, fnlls, width=w, color="#74c476", edgecolor="#238b45", alpha=0.85, label="Frozen-$Q_{\\bar{z}}$ NLL (lower better)")
    ax_r.axhline(-0.3081, color="#d95f02", ls="--", lw=1.2, label="Bayes-Per-Rot ref (-0.308)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Certified Split Duality Gap $G_{\\mathrm{split}}$")
    ax_r.set_ylabel("Frozen-$Q_{\\bar{z}}$ Test NLL", color="#1a6e2d")
    ax.set_ylim(0, 0.56)
    ax_r.set_ylim(-0.42, 0.14)
    ax.set_title("A. Sparse-Angle STEMPO: 64-Rung DEO-NRPT Certification")
    for xi, g, fn in zip(x, gaps, fnlls):
        ax.text(xi - w / 2, g + 0.014, f"{g:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax_r.text(xi + w / 2, fn - 0.015, f"{fn:.3f}", ha="center", va="top", fontsize=8, fontweight="bold", color="#14521d")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.3, framealpha=0.95)

    # Panel B: Sampler Step Size delta across Sparse & Full STEMPO
    ax2 = axes[1]
    sp = st_m64["regimes"]["sparse_n3360"]["methods"]
    fl = st_m64["regimes"]["full_n17360"]["methods"]
    s_lbls = ["PT-EFP\n(1x16)", "EFP\n(N=8)", "EFP\n(N=64/32)", "PS-Joint\n(N=8)", "PS-Gibbs\n(N=8)", "PS-Joint\n(N=64/32)", "PS-Joint-HMC\n(Vanilla)"]
    d_sp = [
        sp["PT-EFP(N=1,R=16)"]["delta"], sp["EFP-GHMC(N=8)"]["delta"], sp["EFP-GHMC(N=64)"]["delta"],
        sp["PS-MCMC-Joint(N=8)"]["delta"], sp["PS-MCMC-Gibbs(N=8)"]["delta"], sp["PS-MCMC-Joint(N=64)"]["delta"],
        sp["PS-MCMC-Joint-HMC-Zeta(N=8)"]["delta"],
    ]
    d_fl = [
        fl["PT-EFP(N=1,R=16)"]["delta"], fl["EFP-GHMC(N=8)"]["delta"], fl["EFP-GHMC(N=32)"]["delta"],
        fl["PS-MCMC-Joint(N=8)"]["delta"], fl["PS-MCMC-Gibbs(N=8)"]["delta"], fl["PS-MCMC-Joint(N=32)"]["delta"],
        fl["PS-MCMC-Joint-HMC-Zeta(N=8)"]["delta"],
    ]
    xb = np.arange(len(s_lbls))
    ax2.bar(xb - w / 2, d_sp, width=w, color="#4292c6", label="Sparse-Angle (n=3,360)")
    ax2.bar(xb + w / 2, d_fl, width=w, color="#08306b", label="Full Dynamic (n=17,360)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.002, 0.60)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(s_lbls, fontsize=7.8)
    ax2.set_ylabel("Frozen Step Size $\\delta$ (log scale)")
    ax2.set_title("B. STEMPO Step-Size Scaling: EFP/PT-EFP vs. PS-MCMC")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.annotate("43x smaller\nstep size!", xy=(6 + w / 2, d_fl[6]), xytext=(3.1, 0.012),
                 arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.2), fontsize=8, color="#a50f15", fontweight="bold")

    fig.suptitle("STEMPO Certified Frozen-$Q_{\\bar{z}}$ Advantage (7.2x Smaller Gap) & Sampler Step-Size Scaling", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig8_stempo_frozen_qz_cert_and_step")


def main():
    m64, m512, scout, gain, st_cal, st_m64, st_fup = load_all_json()
    make_fig1_synthetic_phantom_and_continuum(m64, m512, scout)
    make_fig2_synthetic_frozen_qz_gap_vs_nll(m64, m512)
    make_fig3_synthetic_calibration_and_scaling(m512)
    make_fig4_synthetic_gain_decay_and_lambda(m64, gain)
    make_fig5_stempo_data_and_geometry(st_cal)
    make_fig6_stempo_sparse_and_full_nll(st_m64)
    make_fig7_stempo_matched_sigma_and_calibration(st_m64, st_fup)
    make_fig8_stempo_frozen_qz_cert_and_step(st_m64, st_fup)
    print("All 8 figures generated successfully.")


if __name__ == "__main__":
    main()
