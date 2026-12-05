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
    st_old = json.loads(Path("results/stempo_m64/stempo_m64_benchmark.json").read_text())
    st_exp = json.loads(Path("results/stempo_m64/stempo_convergence_exploration.json").read_text())
    st_conv = json.loads(Path("results/stempo_m64/stempo_m64_converged.json").read_text())
    return m64, m512, scout, gain, st_cal, st_old, st_exp, st_conv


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


def make_fig5_stempo_data_and_geometry(st_cal, st_exp, st_conv):
    raw = load_stempo_raw("data/stempo")
    fig = plt.figure(figsize=(15.8, 4.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.1, 1.1, 1.65], wspace=0.52)

    # Panel A: Real STEMPO sinogram at rotation k=0
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(raw.sino_dyn_8x45[0].T, aspect="auto", origin="lower", cmap="viridis")
    ax0.set_title("A. Real Sinogram (Rot k=0)")
    ax0.set_xlabel("Direction index (0..44)")
    ax0.set_ylabel("Detector element (0..69)")
    ax0.grid(False)
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

    # Panel B: Inter-rotation std across k=0..7 (strong monotonic motion signal)
    ax1 = fig.add_subplot(gs[0, 1])
    std_rot = raw.sino_dyn_8x45.std(axis=0)
    im1 = ax1.imshow(std_rot.T, aspect="auto", origin="lower", cmap="magma")
    ax1.set_title(f"B. Inter-Rot Std (max={std_rot.max():.2f})")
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

    # Panel D: Lambda convergence phase diagram (Sparse & Full: RTs and PT-EFP rescue!)
    ax3 = fig.add_subplot(gs[0, 3])
    sp_sw = st_exp["part1_sparse_lambda"]
    fl_sw = st_exp["part3_full_lambda"]
    lams_sp = [r["lam"] for r in sp_sw]
    rts_sp = [max(r["rts"], 0.8) for r in sp_sw]
    lams_fl = [r["lam"] for r in fl_sw]
    rts_fl = [max(r["rts"], 0.8) for r in fl_sw]
    ax3.plot(lams_sp, rts_sp, "o-", color="#2171b5", lw=2.0, label="Sparse (n=3,360): DEO-NRPT RTs")
    ax3.plot(lams_fl, rts_fl, "s-", color="#08306b", lw=2.0, label="Full (n=17,360): DEO-NRPT RTs")
    ax3.axhline(10.0, color="#cb181d", ls="--", lw=1.2, label="Min convergence gate (RTs = 10)")
    ax3.axvspan(45, 600, color="#deebf7", alpha=0.55, label="Certifiable window ($\\sqrt{n}$ to $4\\sqrt{n}$)")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_ylim(0.5, 900)
    ax3.set_xlabel("$\\lambda$ (log scale)")
    ax3.set_ylabel("DEO-NRPT Round Trips (log)")
    ax3.set_title("D. Certifiability vs. $\\lambda$ (Ballistic NRPT)")
    ax3.annotate(
        "RTs=0\n(stiff)",
        xy=(3360, 0.8),
        xytext=(1350, 4.2),
        arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.1),
        fontsize=7.4,
        color="#a50f15",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#a50f15", alpha=0.92),
    )
    ax3.legend(loc="lower left", fontsize=6.9, framealpha=0.95)

    fig.suptitle("STEMPO Real Laboratory X-Ray Tomography: Data, Motion Signal, Geometry Verification & $\\lambda$ Certifiability", y=1.03, fontsize=11.5, fontweight="bold")
    _save(fig, "fig5_stempo_data_and_geometry")


def make_fig6_stempo_sparse_and_full_nll(st_conv):
    """Honest Cloud vs. Certified Frozen-Qz Held-Out Test NLL on Converged Sparse & Full STEMPO."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), gridspec_kw={"hspace": 0.38, "wspace": 0.24})

    specs = [
        (axes[0, 0], "sparse_sqrt_n", "sparse_meta", "A. Sparse STEMPO ($n = 3{,}360$, $\\lambda = \\sqrt{n} = 58.0$)", "PT-EFP(4x16)"),
        (axes[0, 1], "sparse_4sqrt_n", "sparse_meta", "B. Sparse STEMPO ($n = 3{,}360$, $\\lambda = 4\\sqrt{n} = 231.9$)", "PT-EFP(4x16)"),
        (axes[1, 0], "full_sqrt_n", "full_meta", "C. Full STEMPO ($n = 17{,}360$, $\\lambda = \\sqrt{n} = 131.8$)", "PT-EFP(4x16)"),
        (axes[1, 1], "full_4sqrt_n", "full_meta", "D. Full STEMPO ($n = 17{,}360$, $\\lambda = 4\\sqrt{n} = 527.0$)", "PT-EFP(4x24)"),
    ]

    for ax, rkey, mkey, title, pt_key in specs:
        reg = st_conv["regimes"][rkey]
        sh = st_conv[mkey]["shared_methods"]
        ms = reg["methods"]
        cs = reg["certs"]
        is_low = "4sqrt" not in rkey

        if is_low:
            items = [
                ("Bayes", sh["Bayes"]["nll"], None),
                ("Temp-\nBayes", ms["Tempered-Bayes"]["nll"], None),
                ("EFP-G\nMatch", ms["EFP-Gaussian-Match"]["nll"], None),
                ("PS\n(N=1)", ms["PS-MCMC(N=1)"]["nll"], None),
                ("EFP\n(N=1)", ms["EFP-GHMC(N=1)"]["nll"], cs["EFP-GHMC(N=1)"]["frozen_nll"]),
                ("EFP\n(N=8)", ms["EFP-GHMC(N=8)"]["nll"], cs["EFP-GHMC(N=8)"]["frozen_nll"]),
                ("PT-EFP", ms[pt_key]["nll"], cs[pt_key]["frozen_nll"]),
                ("PS-J\n(N=8)", ms["PS-MCMC-Joint(N=8)"]["nll"], cs["PS-MCMC-Joint(N=8)"]["frozen_nll"]),
                ("PS-G\n(N=8)", ms["PS-MCMC-Gibbs(N=8)"]["nll"], cs["PS-MCMC-Gibbs(N=8)"]["frozen_nll"]),
                ("PS-J\n(N=32)", ms["PS-MCMC-Joint(N=32)"]["nll"], cs["PS-MCMC-Joint(N=32)"]["frozen_nll"]),
            ]
        else:
            items = [
                ("Bayes", sh["Bayes"]["nll"], None),
                ("Temp-\nBayes", ms["Tempered-Bayes"]["nll"], None),
                ("Bayes-\nLSig", sh["Bayes-LearnSigma"]["nll"], None),
                ("EFP-G\nMatch", ms["EFP-Gaussian-Match"]["nll"], None),
                ("EFP\n(N=8)", ms["EFP-GHMC(N=8)"]["nll"], cs["EFP-GHMC(N=8)"]["frozen_nll"]),
                ("PT-EFP", ms[pt_key]["nll"], cs[pt_key]["frozen_nll"]),
                ("PS-J\n(N=8)", ms["PS-MCMC-Joint(N=8)"]["nll"], cs["PS-MCMC-Joint(N=8)"]["frozen_nll"]),
                ("PS-G\n(N=8)", ms["PS-MCMC-Gibbs(N=8)"]["nll"], cs["PS-MCMC-Gibbs(N=8)"]["frozen_nll"]),
                ("PS-J\n(N=32)", ms["PS-MCMC-Joint(N=32)"]["nll"], cs["PS-MCMC-Joint(N=32)"]["frozen_nll"]),
            ]

        x = np.arange(len(items))
        w = 0.37
        for i, (lbl, c_nll, f_nll) in enumerate(items):
            is_ps = lbl.startswith("PS")
            is_efp = lbl.startswith("EFP\n") or lbl.startswith("PT-EFP")
            c_col = "#969696" if not (is_ps or is_efp) else ("#ef3b2c" if is_ps else "#2171b5")
            f_col = "#a50f15" if is_ps else "#08306b"
            if f_nll is None:
                ax.bar(i, c_nll, width=w * 1.35, color=c_col, alpha=0.85)
            else:
                ax.bar(i - w / 2, c_nll, width=w, color=c_col, alpha=0.55, edgecolor=c_col, lw=0.8)
                ax.bar(i + w / 2, f_nll, width=w, color=f_col, alpha=0.95)
        ax.axhline(0.0, color="#444", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([it[0] for it in items], fontsize=7.6)
        ax.set_ylabel("Unseen-Angle Test NLL (lower is better)")
        ax.set_title(title)

    # Shared custom legend on top
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#969696", alpha=0.85, label="Baselines (Bayes / Temp-Bayes / LearnSigma / Gaussian-Match)"),
        Patch(facecolor="#2171b5", alpha=0.55, edgecolor="#2171b5", label="PrO-EFP Raw Cloud NLL"),
        Patch(facecolor="#08306b", label="PrO-EFP Certified Frozen-$Q_{\\bar{z}}$ NLL"),
        Patch(facecolor="#ef3b2c", alpha=0.55, edgecolor="#ef3b2c", label="PS-MCMC Raw Cloud NLL (tied at $N \\geq 8$)"),
        Patch(facecolor="#a50f15", label="PS-MCMC Certified Frozen-$Q_{\\bar{z}}$ NLL (collapses under $O(\\lambda/N)$ bias!)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=8.3, framealpha=0.95)
    fig.suptitle("Converged STEMPO ($M = 64$): Raw Cloud NLL Ties at $N \\geq 8$, While Certified Frozen-$Q_{\\bar{z}}$ Separates PrO-EFP from PS-MCMC", y=1.035, fontsize=11.5, fontweight="bold")
    _save(fig, "fig6_stempo_sparse_and_full_nll")


def make_fig7_stempo_frozen_qz_gaps_and_calibration(st_conv):
    """Crown-Jewel STEMPO Figure: Certified Duality Gaps (with RTs) & Frozen-Qz Calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0), gridspec_kw={"wspace": 0.28})

    # Panel A: Certified Duality Gap |G_split| across all 4 regimes (log scale)
    ax = axes[0]
    regimes = [
        ("sparse_sqrt_n", "Sparse\n$\\lambda=\\sqrt{n}$\n(58)", "PT-EFP(4x16)"),
        ("sparse_4sqrt_n", "Sparse\n$\\lambda=4\\sqrt{n}$\n(232)", "PT-EFP(4x16)"),
        ("full_sqrt_n", "Full\n$\\lambda=\\sqrt{n}$\n(132)", "PT-EFP(4x16)"),
        ("full_4sqrt_n", "Full\n$\\lambda=4\\sqrt{n}$\n(527)", "PT-EFP(4x24)"),
    ]
    series = [
        ("PT-EFP", "#08306b"),
        ("EFP-GHMC(N=8)", "#2171b5"),
        ("PS-MCMC-Joint(N=32)", "#fb6a4a"),
        ("PS-MCMC-Joint(N=8)", "#cb181d"),
        ("PS-MCMC-Gibbs(N=8)", "#67000d"),
    ]
    x = np.arange(len(regimes))
    w = 0.16
    for s_idx, (sname, scol) in enumerate(series):
        vals = []
        rts_lbls = []
        for rkey, _, pt_k in regimes:
            k_use = pt_k if sname == "PT-EFP" else sname
            c = st_conv["regimes"][rkey]["certs"][k_use]
            # Plot max(|G_split|, 5e-4) if noise-level negative so it displays cleanly on log axis
            v = abs(c["gap_split"]) if c["gap_split"] > 0 else max(abs(c["gap_split"]), 9e-4)
            vals.append(v)
            rts_lbls.append((c["gap_split"], c["total_round_trips"]))
        offs = (s_idx - 2.0) * w
        bars = ax.bar(x + offs, vals, width=w * 0.92, color=scol, label=sname.replace("PS-MCMC-", "PS-"))
        for xi, v, (gs, rt) in zip(x + offs, vals, rts_lbls):
            if sname in ("PT-EFP", "PS-MCMC-Joint(N=8)", "PS-MCMC-Joint(N=32)"):
                txt = "~0" if gs <= 0 else (f"{gs:.1e}".replace("e-0", "e-").replace("e+0", "e") if gs < 0.02 else f"{gs:.2f}")
                ax.text(xi, v * 1.15, txt, ha="center", va="bottom", fontsize=6.4, rotation=90, color=scol, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(1.5e-4, 4.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=8.5)
    ax.set_ylabel("Certified Split Duality Gap $|\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{split}}|$ (log)")
    ax.set_title("A. Certified Fixed-Point Duality Gap (All RTs = 74–756!)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.95)
    fig.text(
        0.29,
        -0.06,
        "*PT-EFP on Full 4√n has G_split = -9.0e-4 (noise-level zero; plug-in = 9.9e-3 ± 6.6e-3, plotted at 9e-4).",
        ha="center",
        fontsize=7.5,
        style="italic",
        color="#333",
    )

    # Panel B: Certified Frozen-Qz Calibration on Full Dynamic STEMPO (lam = 4*sqrt(n) = 527)
    ax2 = axes[1]
    reg_f4 = st_conv["regimes"]["full_4sqrt_n"]
    sh_f = st_conv["full_meta"]["shared_methods"]
    cal_items = [
        ("Bayes", sh_f["Bayes"]["ece_pit"], sh_f["Bayes"]["cov90_hpd_all"], sh_f["Bayes"]["cov90_hpd_boundary"]),
        ("Temp-\nBayes", reg_f4["methods"]["Tempered-Bayes"]["ece_pit"], reg_f4["methods"]["Tempered-Bayes"]["cov90_hpd_all"], reg_f4["methods"]["Tempered-Bayes"]["cov90_hpd_boundary"]),
        ("PS-J(8)\nFrozen", reg_f4["certs"]["PS-MCMC-Joint(N=8)"]["frozen_ece_pit"], reg_f4["certs"]["PS-MCMC-Joint(N=8)"]["frozen_cov90_hpd_all"], reg_f4["certs"]["PS-MCMC-Joint(N=8)"]["frozen_cov90_hpd_boundary"]),
        ("PS-G(8)\nFrozen", reg_f4["certs"]["PS-MCMC-Gibbs(N=8)"]["frozen_ece_pit"], reg_f4["certs"]["PS-MCMC-Gibbs(N=8)"]["frozen_cov90_hpd_all"], reg_f4["certs"]["PS-MCMC-Gibbs(N=8)"]["frozen_cov90_hpd_boundary"]),
        ("PS-J(32)\nFrozen", reg_f4["certs"]["PS-MCMC-Joint(N=32)"]["frozen_ece_pit"], reg_f4["certs"]["PS-MCMC-Joint(N=32)"]["frozen_cov90_hpd_all"], reg_f4["certs"]["PS-MCMC-Joint(N=32)"]["frozen_cov90_hpd_boundary"]),
        ("EFP(8)\nFrozen", reg_f4["certs"]["EFP-GHMC(N=8)"]["frozen_ece_pit"], reg_f4["certs"]["EFP-GHMC(N=8)"]["frozen_cov90_hpd_all"], reg_f4["certs"]["EFP-GHMC(N=8)"]["frozen_cov90_hpd_boundary"]),
        ("PT-EFP\nFrozen", reg_f4["certs"]["PT-EFP(4x24)"]["frozen_ece_pit"], reg_f4["certs"]["PT-EFP(4x24)"]["frozen_cov90_hpd_all"], reg_f4["certs"]["PT-EFP(4x24)"]["frozen_cov90_hpd_boundary"]),
    ]
    xc = np.arange(len(cal_items))
    w2 = 0.27
    ax2.bar(xc - w2, [c[1] for c in cal_items], width=w2, color="#ef3b2c", alpha=0.88, label="$\\mathrm{ECE}_{\\mathrm{PIT}}$ (lower better)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.bar(xc, [c[2] for c in cal_items], width=w2, color="#4292c6", alpha=0.88, label="90% HPD All (target=0.90)")
    ax2_r.bar(xc + w2, [c[3] for c in cal_items], width=w2, color="#08306b", alpha=0.92, label="90% HPD Boundary")
    ax2_r.axhline(0.90, color="#08306b", ls="--", lw=1.1)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cal_items], fontsize=7.8)
    ax2.set_ylabel("$\\mathrm{ECE}_{\\mathrm{PIT}}$", color="#b30000")
    ax2_r.set_ylabel("90% HPD Coverage", color="#08306b")
    ax2.set_ylim(0, 0.24)
    ax2_r.set_ylim(0.45, 1.12)
    ax2.set_title("B. Full STEMPO ($\\lambda = 4\\sqrt{n}$): Frozen-$Q_{\\bar{z}}$ Calibration")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.3, framealpha=0.95)

    fig.suptitle("STEMPO Certified Frozen-$Q_{\\bar{z}}$ Advantage (117x–390x Smaller Gap at N=8, 8x–19x at N=32) & Calibration", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig7_stempo_frozen_qz_gaps_and_calibration")


def make_fig8_stempo_convergence_audit_and_scaling(st_old, st_conv):
    """Before-vs-After Convergence Audit & Sampler Step-Size Scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.8), gridspec_kw={"wspace": 0.34})

    # Panel A: Before vs After Convergence Diagnostics (max_Rhat_16 and RTs)
    ax = axes[0]
    audit_labels = [
        "Initial\nSparse\n(λ=n)\nEFP(64)",
        "Initial\nSparse\n(λ=n)\nPS-J(64)",
        "Initial\nFull\n(λ=n)\nEFP(32)",
        "Fixed\nSparse\n(√n)\nEFP(8)",
        "Fixed\nSparse\n(4√n)\nPT-EFP",
        "Fixed\nFull\n(√n)\nEFP(8)",
        "Fixed\nFull\n(4√n)\nPT-EFP",
    ]
    old_sp_c = st_old["regimes"]["sparse_n3360"]["certs"]
    old_fl_c = st_old["regimes"]["full_n17360"]["certs"]
    r16_vals = [
        old_sp_c["EFP-GHMC(N=64)"]["max_rhat_16"],
        old_sp_c["PS-MCMC-Joint(N=64)"]["max_rhat_16"],
        old_fl_c["EFP-GHMC(N=32)"]["max_rhat_16"],
        st_conv["regimes"]["sparse_sqrt_n"]["certs"]["EFP-GHMC(N=8)"]["max_rhat_16"],
        st_conv["regimes"]["sparse_4sqrt_n"]["certs"]["PT-EFP(4x16)"]["max_rhat_16"],
        st_conv["regimes"]["full_sqrt_n"]["certs"]["EFP-GHMC(N=8)"]["max_rhat_16"],
        st_conv["regimes"]["full_4sqrt_n"]["certs"]["PT-EFP(4x24)"]["max_rhat_16"],
    ]
    rts_vals = [
        old_sp_c["EFP-GHMC(N=64)"]["total_round_trips"],
        old_sp_c["PS-MCMC-Joint(N=64)"]["total_round_trips"],
        old_fl_c["EFP-GHMC(N=32)"]["total_round_trips"],
        st_conv["regimes"]["sparse_sqrt_n"]["certs"]["EFP-GHMC(N=8)"]["total_round_trips"],
        st_conv["regimes"]["sparse_4sqrt_n"]["certs"]["PT-EFP(4x16)"]["total_round_trips"],
        st_conv["regimes"]["full_sqrt_n"]["certs"]["EFP-GHMC(N=8)"]["total_round_trips"],
        st_conv["regimes"]["full_4sqrt_n"]["certs"]["PT-EFP(4x24)"]["total_round_trips"],
    ]
    xa = np.arange(len(audit_labels))
    cols_a = ["#cb181d", "#cb181d", "#cb181d", "#2171b5", "#08306b", "#2171b5", "#08306b"]
    ax.bar(xa, r16_vals, width=0.58, color=cols_a, alpha=0.90)
    ax.axhline(1.10, color="#238b45", ls="--", lw=1.3, label="Strict convergence gate ($\\max\\hat{R}_{16} = 1.10$)")
    ax.axvline(2.5, color="#555", ls=":", lw=1.2)
    ax.set_xticks(xa)
    ax.set_xticklabels(audit_labels, fontsize=7.3)
    ax.set_ylabel("Certifier $\\max\\hat{R}_{16}$ (lower is better)")
    ax.set_ylim(0.95, 4.55)
    ax.set_title("A. Before vs. After Convergence Fix (Annotated with DEO-NRPT RTs)")
    for xi, r16, rt in zip(xa, r16_vals, rts_vals):
        ax.text(xi, r16 + 0.08, f"R16={r16:.2f}\nRTs={rt}", ha="center", va="bottom", fontsize=6.9,
                color="#a50f15" if rt == 0 else "#08306b", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel B: Sampler Step Size delta across Sparse & Full STEMPO at lambda = sqrt(n)
    ax2 = axes[1]
    sp = st_conv["regimes"]["sparse_sqrt_n"]["methods"]
    fl = st_conv["regimes"]["full_sqrt_n"]["methods"]
    s_lbls = ["EFP\n(N=1)", "EFP\n(N=8)", "EFP\n(N=32)", "PT-EFP\n(4x16)", "PS-Gibbs\n(N=8)", "PS-Joint\n(N=8)", "PS-Joint\n(N=32)", "PS-Joint-HMC\n(Vanilla)"]
    d_sp = [
        sp["EFP-GHMC(N=1)"]["delta"], sp["EFP-GHMC(N=8)"]["delta"], sp["EFP-GHMC(N=32)"]["delta"],
        sp["PT-EFP(4x16)"]["delta"], sp["PS-MCMC-Gibbs(N=8)"]["delta"],
        sp["PS-MCMC-Joint(N=8)"]["delta"], sp["PS-MCMC-Joint(N=32)"]["delta"],
        sp["PS-Joint-HMC-Zeta(N=8)"]["delta"],
    ]
    d_fl = [
        fl["EFP-GHMC(N=1)"]["delta"], fl["EFP-GHMC(N=8)"]["delta"], fl["EFP-GHMC(N=32)"]["delta"],
        fl["PT-EFP(4x16)"]["delta"], fl["PS-MCMC-Gibbs(N=8)"]["delta"],
        fl["PS-MCMC-Joint(N=8)"]["delta"], fl["PS-MCMC-Joint(N=32)"]["delta"],
        fl["PS-Joint-HMC-Zeta(N=8)"]["delta"],
    ]
    xb = np.arange(len(s_lbls))
    w = 0.36
    ax2.bar(xb - w / 2, d_sp, width=w, color="#4292c6", label="Sparse-Angle ($\\lambda = \\sqrt{n} = 58$)")
    ax2.bar(xb + w / 2, d_fl, width=w, color="#08306b", label="Full Dynamic ($\\lambda = \\sqrt{n} = 132$)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 1.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(s_lbls, fontsize=7.4)
    ax2.set_ylabel("Frozen Step Size $\\delta$ (log scale)")
    ax2.set_title("B. Converged Step-Size Scaling ($N$-Invariant EFP vs. PS-MCMC)")
    ax2.legend(loc="lower left", fontsize=7.8)
    ax2.annotate(
        "14.1x smaller\nstep size!",
        xy=(7 + w / 2, d_fl[7]),
        xytext=(5.75, 0.19),
        arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.2),
        fontsize=7.8,
        color="#a50f15",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a50f15", alpha=0.94),
    )

    fig.suptitle("STEMPO Convergence Remediation Audit (RTs: 0 $\\to$ 99–725) & High-Dimensional Step-Size Scaling", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig8_stempo_convergence_audit_and_scaling")


def make_fig9_synthetic_n1_study(m512, n1_s13, n1_s4):
    """Extensive Single-Particle (N=1) Fixed-Point Remediation at p_theta = 262,144 (M=512)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0), gridspec_kw={"wspace": 0.28})

    def _find(rows, prefix):
        for r in rows:
            if r["label"].startswith(prefix):
                return r
        raise KeyError(prefix)

    lg512 = n1_s13["m512_large_n"] + n1_s4["m512_large_n"]
    sm512 = n1_s13["m512_small_n"] + n1_s4["m512_small_n"]
    m5_lg_c = m512["regimes"]["large_n28672_lam1792"]["certs"]
    m5_sm_c = m512["regimes"]["small_n1792_lam1792"]["certs"]

    # Panel A: M=512 Large-n (262k dims): Before vs After N=1 Remediation vs N=8/32 & PS-MCMC
    ax = axes[0]
    items_lg = [
        ("PS-J(32)\n(8.4M)", m5_lg_c["PS-MCMC-Joint(N=32)"]["gap_split"], m5_lg_c["PS-MCMC-Joint(N=32)"]["frozen_nll"], "#cb181d"),
        ("Old EFP(1)\nT=10k\n(2.0,1.0)", m5_lg_c["EFP-GHMC(N=1)"]["gap_split"], m5_lg_c["EFP-GHMC(N=1)"]["frozen_nll"], "#fb6a4a"),
        ("EFP(1)\nT=100k\n(0.5,0.75)", _find(lg512, "EFP(N=1) T=100k slow (0.5")["gap_split"], _find(lg512, "EFP(N=1) T=100k slow (0.5")["frozen_nll"], "#6baed6"),
        ("PT-EFP\n(1x16) 20k\n(2.0,1.0)", _find(lg512, "PT-EFP(1x16) T=20k reg")["gap_split"], _find(lg512, "PT-EFP(1x16) T=20k reg")["frozen_nll"], "#4292c6"),
        ("EFP(1)\nT=100k\n(0.15,0.75)", _find(lg512, "EFP(N=1) T=100k slow (0.15")["gap_split"], _find(lg512, "EFP(N=1) T=100k slow (0.15")["frozen_nll"], "#2171b5"),
        ("EFP(1)\nT=100k\n(2.0,1.0)", _find(lg512, "EFP(N=1) T=100k reg")["gap_split"], _find(lg512, "EFP(N=1) T=100k reg")["frozen_nll"], "#08306b"),
        ("EFP(8)\nref", m5_lg_c["EFP-GHMC(N=8)"]["gap_split"], m5_lg_c["EFP-GHMC(N=8)"]["frozen_nll"], "#238b45"),
        ("EFP(32)\nref", m5_lg_c["EFP-GHMC(N=32)"]["gap_split"], m5_lg_c["EFP-GHMC(N=32)"]["frozen_nll"], "#005a32"),
    ]
    x = np.arange(len(items_lg))
    ax.bar(x, [it[1] for it in items_lg], width=0.60, color=[it[3] for it in items_lg], alpha=0.92)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 6.0)
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items_lg], fontsize=7.3)
    ax.set_ylabel("Certified Split Duality Gap $G_{\\mathrm{split}}$ (log)")
    ax.set_title("A. $M = 512$ Large-$n$ ($262\\text{k}$ dims): $N=1$ Slashed $298\\times$")
    ax.axvline(5.5, color="#555", ls=":", lw=1.1)
    for xi, (_, gv, fn, col) in enumerate(items_lg):
        g_txt = f"{gv:.2f}" if gv >= 0.1 else f"{gv:.1e}".replace("e-0", "e-")
        ax.text(xi, gv * 1.18, f"{g_txt}\n({fn:.3f})", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col)

    # Panel B: M=512 Small-n (262k dims): Single-Particle PT-EFP(1x32) vs Old PT-EFP(1x16) & PS-MCMC(N=8)
    ax2 = axes[1]
    items_sm = [
        ("PS-Gibbs(8)\nfrozen", m5_sm_c["PS-MCMC-Gibbs(N=8)"]["gap_split"], m5_sm_c["PS-MCMC-Gibbs(N=8)"]["frozen_nll"], "#67000d"),
        ("PS-Joint(8)\nfrozen", m5_sm_c["PS-MCMC-Joint(N=8)"]["gap_split"], m5_sm_c["PS-MCMC-Joint(N=8)"]["frozen_nll"], "#cb181d"),
        ("PT-EFP(1x16)\n20k slow\n(0.5,0.75)", _find(sm512, "PT-EFP(1x16) T=20k slow")["gap_split"], _find(sm512, "PT-EFP(1x16) T=20k slow")["frozen_nll"], "#6baed6"),
        ("Old PT-EFP\n(1x16) 8k\n(2.0,1.0)", m5_sm_c["PT-EFP(N=1,R=16)"]["gap_split"], m5_sm_c["PT-EFP(N=1,R=16)"]["frozen_nll"], "#4292c6"),
        ("PT-EFP(1x32)\n25k slow\n(0.15,0.75)", _find(sm512, "PT-EFP(1x32) T=25k slow")["gap_split"], _find(sm512, "PT-EFP(1x32) T=25k slow")["frozen_nll"], "#2171b5"),
        ("PT-EFP(1x32)\n25k reg\n(2.0,1.0)", _find(sm512, "PT-EFP(1x32) T=25k reg")["gap_split"], _find(sm512, "PT-EFP(1x32) T=25k reg")["frozen_nll"], "#08306b"),
    ]
    x2 = np.arange(len(items_sm))
    ax2.bar(x2, [it[1] for it in items_sm], width=0.56, color=[it[3] for it in items_sm], alpha=0.92)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-3, 1.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[0] for it in items_sm], fontsize=7.5)
    ax2.set_ylabel("Certified Split Duality Gap $G_{\\mathrm{split}}$ (log)")
    ax2.set_title("B. $M = 512$ Small-$n$ ($p_\\theta/n = 146$): $N=1$ PT-EFP(1x32) Slashed $21\\times$")
    for xi, (_, gv, fn, col) in enumerate(items_sm):
        g_txt = f"{gv:.2f}" if gv >= 0.1 else f"{gv:.1e}".replace("e-0", "e-")
        ax2.text(xi, gv * 1.18, f"{g_txt}\n({fn:.3f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    fig.text(
        0.5,
        -0.05,
        "Labels above bars show certified DEO-NRPT split duality gap G_split and (Frozen-Qz Test NLL).",
        ha="center",
        fontsize=8.0,
        style="italic",
        color="#333",
    )
    fig.suptitle("Single-Particle ($N = 1$) PrO-EFP Fixed-Point Convergence at $p_\\theta = 262{,}144$ ($M = 512$)", y=1.02, fontsize=11.5, fontweight="bold")
    _save(fig, "fig9_synthetic_n1_study")


def make_fig10_stempo_matched_pro_gp(st_matched):
    """Exact Model-Matched PrO-EFP vs. PrO-GP on STEMPO: Native Predictive NLL, Calibration & O(1/K_p) Convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.3), gridspec_kw={"width_ratios": [1.55, 1.15, 0.95], "wspace": 0.44})
    blks = st_matched["blocks"]
    fair = st_matched.get("pro_gp_fairness_check", {})

    # Panel A: Native Predictive Cloud NLL across exact model-matched regimes (lower is better)
    ax = axes[0]
    rows = [
        ("Sp. Radon\nλ=n/16", "sparse_A_lam_n16", "GP-Bayes(Radon)", "PrO-GP(Radon,K=64,r=4)", "PrO-EFP-PT(Radon,4x16)", True),
        ("Sp. Radon\nλ=n", "sparse_A_lam_n", "GP-Bayes(Radon)", "PrO-GP(Radon,K=64,r=64)", "PrO-EFP-PT(Radon,4x32)", False),
        ("Sp. Sino\nλ=n/16", "sparse_B_lam_n16", "GP-Bayes(Sino)", "PrO-GP(Sino,K=64,r=4)", "PrO-EFP-PT(Sino,4x16)", True),
        ("Sp. Sino\nλ=n", "sparse_B_lam_n", "GP-Bayes(Sino)", "PrO-GP(Sino,K=64,r=64)", "PrO-EFP-PT(Sino,4x32)", False),
        ("Full Radon\nλ=n/32", "full_A_lam_n32", "GP-Bayes(Radon)", "PrO-GP(Radon,K=64,r=2)", "PrO-EFP-PT(Radon,4x24)", True),
        ("Full Radon\nλ=n", "full_A_lam_n", "GP-Bayes(Radon)", "PrO-GP(Radon,K=32,r=32)", "PrO-EFP-PT(Radon,4x32)", False),
        ("Full Sino\nλ=n/32", "full_B_lam_n32", "GP-Bayes(Sino)", "PrO-GP(Sino,K=64,r=2)", "PrO-EFP-PT(Sino,4x24)", True),
        ("Full Sino\nλ=n", "full_B_lam_n", "GP-Bayes(Sino)", "PrO-GP(Sino,K=32,r=32)", "PrO-EFP-PT(Sino,4x32)", False),
        ("Full Sino\nCV-σ λ=n/32", "full_B_cvsig_lam_n32", "GP-Bayes(Sino)", "PrO-GP(Sino,K=32,r=1)", "PrO-EFP-PT(Sino,4x24)", True),
        ("Full Sino\nCV-σ λ=n", "full_B_cvsig_lam_n", "GP-Bayes(Sino)", "PrO-GP(Sino,K=32,r=32)", "PrO-EFP-PT(Sino,4x32)", False),
    ]
    x = np.arange(len(rows))
    w = 0.27
    nll_gp = []
    nll_efp = []
    nll_efp_frz = []
    nll_gp_k64 = []
    for _, bk, _, gp_k, efp_k, is_cert in rows:
        b = blks[bk]
        nll_gp.append(b["methods"][gp_k]["nll"])
        nll_efp.append(b["methods"][efp_k]["nll"])
        nll_efp_frz.append(b["certs"][efp_k]["frozen_nll"] if is_cert else np.nan)
        if bk == "full_B_lam_n" and "full_B_lam_n_K64_200x200" in fair:
            nll_gp_k64.append(fair["full_B_lam_n_K64_200x200"]["nll"])
        elif bk == "full_B_cvsig_lam_n" and "full_B_cvsig_lam_n_K64_200x200" in fair:
            nll_gp_k64.append(fair["full_B_cvsig_lam_n_K64_200x200"]["nll"])
        else:
            nll_gp_k64.append(np.nan)

    ax.bar(x - 0.16, nll_gp, width=0.30, color="#238b45", alpha=0.88, label="PrO-GP (Conjugate Replica-Gibbs Cloud)")
    ax.bar(x + 0.16, nll_efp, width=0.30, color="#08519c", alpha=0.90, label="PrO-EFP-PT (Non-Conjugate Cloud)")
    # Certified frozen-Qz overlay on certifiable sub-linear lambda rows
    cert_mask = np.isfinite(nll_efp_frz)
    ax.scatter(
        x[cert_mask] + 0.16,
        np.array(nll_efp_frz)[cert_mask],
        marker="D",
        s=34,
        color="#fdae6b",
        edgecolor="#08306b",
        lw=0.9,
        zorder=5,
        label="PrO-EFP Certified Frozen-$Q_{\\bar{z}}$ (sub-linear $\\lambda$)",
    )
    k64_mask = np.isfinite(nll_gp_k64)
    if np.any(k64_mask):
        ax.scatter(
            x[k64_mask] - 0.16,
            np.array(nll_gp_k64)[k64_mask],
            marker="s",
            s=30,
            color="#a1d99b",
            edgecolor="#00441b",
            lw=0.9,
            zorder=5,
            label="PrO-GP ($K_p=64$, 400 sweeps check)",
        )
    ax.axhline(0.0, color="#444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=6.7, rotation=28, ha="right")
    ax.set_ylabel("Unseen-Direction Test NLL (nats, lower is better)")
    ax.set_ylim(-1.38, 0.05)
    ax.set_title("A. Model- & $\\lambda$-Matched Predictive NLL")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)
    # Annotate key lam=n deltas
    for idx_a, txt_a in [(7, "−0.029\n(z=−14.5)"), (9, "−0.078\n(z=−7.6)")]:
        ax.text(
            x[idx_a] + 0.16,
            nll_efp[idx_a] - 0.03,
            txt_a,
            ha="center",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color="#08306b",
        )

    # Panel B: Canonical lam = n Calibration (ECE_PIT & 90% HPD Coverage)
    ax2 = axes[1]
    cal_rows = [
        ("Sp. Radon\nλ=n", "sparse_A_lam_n", "PrO-GP(Radon,K=64,r=64)", "PrO-EFP-PT(Radon,4x32)"),
        ("Sp. Sino\nλ=n", "sparse_B_lam_n", "PrO-GP(Sino,K=64,r=64)", "PrO-EFP-PT(Sino,4x32)"),
        ("Full Radon\nλ=n", "full_A_lam_n", "PrO-GP(Radon,K=32,r=32)", "PrO-EFP-PT(Radon,4x32)"),
        ("Full Sino\nλ=n", "full_B_lam_n", "PrO-GP(Sino,K=32,r=32)", "PrO-EFP-PT(Sino,4x32)"),
        ("Full Sino\nCV-σ λ=n", "full_B_cvsig_lam_n", "PrO-GP(Sino,K=32,r=32)", "PrO-EFP-PT(Sino,4x32)"),
    ]
    xc = np.arange(len(cal_rows))
    ece_gp = [blks[r[1]]["methods"][r[2]]["ece_pit"] for r in cal_rows]
    ece_efp = [blks[r[1]]["methods"][r[3]]["ece_pit"] for r in cal_rows]
    hpd_gp = [blks[r[1]]["methods"][r[2]]["cov90_hpd_all"] for r in cal_rows]
    hpd_efp = [blks[r[1]]["methods"][r[3]]["cov90_hpd_all"] for r in cal_rows]
    hbnd_gp = [blks[r[1]]["methods"][r[2]]["cov90_hpd_boundary"] for r in cal_rows]
    hbnd_efp = [blks[r[1]]["methods"][r[3]]["cov90_hpd_boundary"] for r in cal_rows]

    ax2.bar(xc - 0.16, ece_gp, width=0.28, color="#74c476", alpha=0.88, label="PrO-GP $\\mathrm{ECE}_{\\mathrm{PIT}}$")
    ax2.bar(xc + 0.16, ece_efp, width=0.28, color="#6baed6", alpha=0.88, label="PrO-EFP $\\mathrm{ECE}_{\\mathrm{PIT}}$")
    ax2.set_ylabel("$\\mathrm{ECE}_{\\mathrm{PIT}}$ (bars, lower better)", color="#222")
    ax2.set_ylim(0.0, 0.13)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([r[0] for r in cal_rows], fontsize=7.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(xc - 0.16, hpd_gp, "o-", color="#006d2c", lw=1.6, ms=5.5, label="PrO-GP HPD90 (all)")
    ax2_r.plot(xc + 0.16, hpd_efp, "D-", color="#08306b", lw=1.6, ms=5.5, label="PrO-EFP HPD90 (all)")
    ax2_r.plot(xc - 0.16, hbnd_gp, "o:", color="#006d2c", lw=1.1, ms=4.2, alpha=0.7, label="PrO-GP HPD90 (bnd)")
    ax2_r.plot(xc + 0.16, hbnd_efp, "D:", color="#08306b", lw=1.1, ms=4.2, alpha=0.7, label="PrO-EFP HPD90 (bnd)")
    ax2_r.axhline(0.90, color="#555", ls="--", lw=1.0)
    ax2_r.set_ylabel("90% HPD Coverage (lines, target=0.90)", color="#08306b")
    ax2_r.set_ylim(0.68, 1.03)
    ax2.set_title("B. Canonical $\\lambda = n$ Calibration (ECE & HPD90)")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=2, fontsize=6.4, framealpha=0.95)

    # Panel C: Exact O(1/K_p) convergence of PrO-GP's z_bar toward PrO-EFP (z*)
    ax3 = axes[2]
    kps_sp = np.array([16, 32, 64], dtype=float)
    dl_rad_sp = [
        blks["sparse_A_lam_n16"]["z_bar_compare"][f"PrO-EFP-PT(Radon,4x16)_vs_PrO-GP(Radon,K={k},r={k//16})"]["D_L_efp_to_other"]
        for k in (16, 32, 64)
    ]
    dl_sino_sp = [
        blks["sparse_B_lam_n16"]["z_bar_compare"][f"PrO-EFP-PT(Sino,4x16)_vs_PrO-GP(Sino,K={k},r={k//16})"]["D_L_efp_to_other"]
        for k in (16, 32, 64)
    ]
    kps_fl = np.array([32, 64], dtype=float)
    dl_rad_fl = [
        blks["full_A_lam_n32"]["z_bar_compare"][f"PrO-EFP-PT(Radon,4x24)_vs_PrO-GP(Radon,K={k},r={k//32})"]["D_L_efp_to_other"]
        for k in (32, 64)
    ]
    dl_sino_fl = [
        blks["full_B_lam_n32"]["z_bar_compare"][f"PrO-EFP-PT(Sino,4x24)_vs_PrO-GP(Sino,K={k},r={k//32})"]["D_L_efp_to_other"]
        for k in (32, 64)
    ]

    ax3.loglog(kps_sp, dl_rad_sp, "o-", color="#08519c", lw=2.0, ms=6, label="Sparse Radon ($\\lambda=n/16$)")
    ax3.loglog(kps_sp, dl_sino_sp, "s-", color="#238b45", lw=2.0, ms=6, label="Sparse Sino ($\\lambda=n/16$)")
    ax3.loglog(kps_fl, dl_rad_fl, "o--", color="#6baed6", lw=1.8, ms=6, label="Full Radon ($\\lambda=n/32$)")
    ax3.loglog(kps_fl, dl_sino_fl, "s--", color="#74c476", lw=1.8, ms=6, label="Full Sino ($\\lambda=n/32$)")
    # Reference O(1/K_p) slope
    ref_k = np.array([16.0, 64.0])
    ax3.loglog(ref_k, 1.1e-2 / ref_k, ":", color="#444", lw=1.3, label="$O(1/K_p)$ slope")
    # EFP(N=8) vs PT-EFP internal agreement floor
    ax3.axhline(
        blks["sparse_A_lam_n16"]["z_bar_compare"]["PrO-EFP-PT(Radon,4x16)_vs_PrO-EFP(Radon,N=8)"]["D_L_efp_to_other"],
        color="#d94801",
        ls="-.",
        lw=1.2,
        label="EFP($N=8$) vs PT-EFP ($4{\\times}10^{-5}$)",
    )
    ax3.set_xticks([16, 32, 64])
    ax3.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax3.set_xlim(14, 72)
    ax3.set_xlabel("PrO-GP Replica Count $K_p$")
    ax3.set_ylabel("Bregman $D_L(\\bar{z}_{\\mathrm{EFP}}, \\bar{z}_{\\mathrm{PrO-GP}(K_p)})$")
    ax3.set_ylim(2.5e-5, 3e-3)
    ax3.set_title("C. $O(1/K_p)$ Convergence of PrO-GP to $z^*$")
    ax3.legend(loc="lower left", fontsize=6.6, framealpha=0.95)

    fig.suptitle(
        "Exact Model- & $\\lambda$-Matched STEMPO ($M = 64$): Non-Conjugate PrO-EFP Matches or Beats Conjugate PrO-GP on NLL & Calibration",
        y=1.02,
        fontsize=11.5,
        fontweight="bold",
    )
    _save(fig, "fig10_stempo_matched_pro_gp")


def main():
    m64, m512, scout, gain, st_cal, st_old, st_exp, st_conv = load_all_json()
    n1_s13 = json.loads(Path("results/tomography_n1/n1_study_summary.json").read_text())
    n1_s4 = json.loads(Path("results/tomography_n1/n1_stage4_followup.json").read_text())
    st_matched = json.loads(Path("results/stempo_m64/stempo_matched_pro_gp.json").read_text())
    make_fig1_synthetic_phantom_and_continuum(m64, m512, scout)
    make_fig2_synthetic_frozen_qz_gap_vs_nll(m64, m512)
    make_fig3_synthetic_calibration_and_scaling(m512)
    make_fig4_synthetic_gain_decay_and_lambda(m64, gain)
    make_fig5_stempo_data_and_geometry(st_cal, st_exp, st_conv)
    make_fig6_stempo_sparse_and_full_nll(st_conv)
    make_fig7_stempo_frozen_qz_gaps_and_calibration(st_conv)
    make_fig8_stempo_convergence_audit_and_scaling(st_old, st_conv)
    make_fig9_synthetic_n1_study(m512, n1_s13, n1_s4)
    make_fig10_stempo_matched_pro_gp(st_matched)
    print("All 10 figures generated successfully.")


if __name__ == "__main__":
    main()
