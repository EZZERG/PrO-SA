"""Generate complete MovieLens-1M Follow-Up report (Phase A + Phase B), unified CSV,
paired-bootstrap tables (full NLL + calibration + tail safety), and 3 publication figures (PNG + PDF).
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions, paired_bootstrap_diff


SEED0_DIR = Path("results/movielens/seed0")
FU_DIR = SEED0_DIR / "followup"
FIG_DIR = Path("figures/movielens")
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("reports/movielens_1m_followup_report.md")
CSV_PATH = Path("results/movielens/movielens_followup_summary.csv")


def _load_json(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _nll_vec(P_test: np.ndarray, test_y: np.ndarray) -> np.ndarray:
    return -np.log(np.maximum(P_test[np.arange(len(test_y)), test_y - 1], 1e-300))


def _best_slug(prefix: str) -> Optional[str]:
    """Prefer 4500s run if present, otherwise 1500s."""
    for sfx in ("4500s", "1500s"):
        slug = f"{prefix}_{sfx}"
        if (FU_DIR / f"{slug}.json").exists():
            return slug
    return None


def _get_ckpt(prefix: str, btag: str) -> Tuple[Optional[dict], Optional[np.ndarray]]:
    """Load checkpoint metadata & P_test, preferring the longest run containing btag."""
    for sfx in ("4500s", "1500s"):
        slug = f"{prefix}_{sfx}"
        jp = FU_DIR / f"{slug}.json"
        npzp = FU_DIR / f"{slug}_{btag}.npz"
        if jp.exists() and npzp.exists():
            m = json.loads(jp.read_text(encoding="utf-8"))
            if btag in m.get("checkpoints", {}):
                return m["checkpoints"][btag], np.load(npzp)["P_test"]
    return None, None


def plot_fig6_equal_budget_and_calibration(ds) -> None:
    """Fig 6: Equal-budget NLL vs wall time, NLL vs ECE_rPIT trade-off, and >5-nat tail shocks."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=220)

    # Load Bayes refs
    bayes_refs = {}
    for name, fn in [
        ("Bayes-10", "bayes10_probs.npz"),
        ("Bayes-20", "bayes20_probs.npz"),
        ("Bayes-10-Flex", "bayes10_flex_probs.npz"),
    ]:
        P = np.load(SEED0_DIR / fn)["P_test"]
        bayes_refs[name] = evaluate_predictions(P, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)

    # ---- Panel A: Held-Out Test NLL vs Wall-Clock Time (log-x) ----
    ax = axes[0]
    curves = [
        ("Bipartite-EFP (N=8, 11D)", "bipartite_efp_N8_L3_lam1", "#d62728", "-", "D", 2.2),
        ("PS-MCMC-Bip-PiG (N=8, matched)", "ps_mcmc_bipartite_pig_N8_L3_lam1", "#9467bd", "--", "X", 1.9),
        ("PS-MCMC-Joint (N=8, canon.)", "ps_mcmc_joint_N8_lam1", "#1f77b4", "-.", "s", 1.8),
        ("EFP-HMC-Only (N=8, global)", "efp_hmc_only_N8_lam1", "#ff7f0e", ":", "^", 1.8),
        ("PS-MCMC-Joint (N=32, canon.)", "ps_mcmc_joint_N32_lam1", "#17becf", "-", "o", 1.8),
        ("EFP-HMC-Only (N=32, global)", "efp_hmc_only_N32_lam1", "#2ca02c", "--", "v", 1.8),
    ]
    btags = [("375s", 375.0), ("500s", 500.0), ("1125s", 1125.0), ("1500s", 1500.0), ("4500s", 4500.0)]
    for label, pref, col, ls, mk, lw in curves:
        xs, ys = [], []
        for bt, bv in btags:
            cm, _ = _get_ckpt(pref, bt)
            if cm is not None:
                xs.append(cm["wall_end"])
                ys.append(cm["test_eval"]["nll"])
        if xs:
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=5.5, lw=lw, label=label, alpha=0.92)

    # Overlay Bipartite-EFP N=1 trajectory
    m_n1 = _load_json(FU_DIR / "bipartite_efp_N1_T200k_L3_lam1.json")
    if m_n1:
        xs_n1 = [m_n1["checkpoints"][ck]["wall_end"] for ck in ("20000", "50000", "100000", "200000") if ck in m_n1["checkpoints"]]
        ys_n1 = [m_n1["checkpoints"][ck]["test_eval"]["nll"] for ck in ("20000", "50000", "100000", "200000") if ck in m_n1["checkpoints"]]
        ax.plot(xs_n1, ys_n1, color="#8c1515", ls="-", marker="*", ms=8.5, lw=2.0, label="Bipartite-EFP (N=1, 20k–200k)", alpha=0.95)

    ax.axhline(bayes_refs["Bayes-20"]["nll"], color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax.text(105, bayes_refs["Bayes-20"]["nll"] + 0.00015, "Bayes-20 (1.1760)", fontsize=7.5, color="#444444")
    ax.axhline(bayes_refs["Bayes-10-Flex"]["nll"], color="#777777", ls=":", lw=1.1, alpha=0.8)
    ax.text(105, bayes_refs["Bayes-10-Flex"]["nll"] + 0.00015, "Bayes-10-Flex (1.1749)", fontsize=7.5, color="#555555")

    ax.set_xscale("log")
    ax.set_xticks([100, 375, 500, 1125, 1500, 4500])
    ax.set_xticklabels(["100s", "375s", "500s", "1.1k", "1.5k", "4.5k"], fontsize=8.3)
    ax.set_xlabel("Compute Wall-Clock Time (s, log scale; JIT excluded)", fontsize=9.5)
    ax.set_ylabel("Held-Out Ordinal Test NLL (lower is better)", fontsize=9.5)
    ax.set_title("A. Equal-Budget Cloud NLL Curves ($\\lambda = n$)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(1.1711, 1.1768)
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # ---- Panel B: NLL vs ECE_rPIT Trade-Off (clean leader arrows, zero overlap) ----
    ax = axes[1]
    pts = [
        ("Bayes-10 (PS-MCMC N=1)", bayes_refs["Bayes-10"]["pit_all"]["ece_rpit"], bayes_refs["Bayes-10"]["nll"], "#1f77b4", "s", (10, -4), False),
        ("Bayes-20", bayes_refs["Bayes-20"]["pit_all"]["ece_rpit"], bayes_refs["Bayes-20"]["nll"], "#2ca02c", "^", (10, 2), False),
        ("Bayes-10-Flex", bayes_refs["Bayes-10-Flex"]["pit_all"]["ece_rpit"], bayes_refs["Bayes-10-Flex"]["nll"], "#17becf", "v", (10, -4), False),
    ]
    if m_n1 and "200000" in m_n1["checkpoints"]:
        ev = m_n1["checkpoints"]["200000"]["test_eval"]
        pts.append(("Bip-EFP N=1 (200k)", ev["pit_all"]["ece_rpit"], ev["nll"], "#8c1515", "*", (-125, 36), True))
    for lbl, pref, btag, col, mk, off in [
        ("EFP-HMC N=32 (4.5k)", "efp_hmc_only_N32_lam1", "4500s", "#ff7f0e", "^", (-125, 52)),
        ("PS-Joint N=32 (4.5k)", "ps_mcmc_joint_N32_lam1", "4500s", "#17becf", "P", (-130, 22)),
        ("PS-Joint N=8 (4.5k)", "ps_mcmc_joint_N8_lam1", "4500s", "#1f77b4", "o", (-112, 8)),
        ("Bip-EFP N=8 (4.5k)", "bipartite_efp_N8_L3_lam1", "4500s", "#d62728", "D", (-125, -14)),
        ("PS-Bip-PiG N=8 (4.5k)", "ps_mcmc_bipartite_pig_N8_L3_lam1", "4500s", "#9467bd", "X", (-125, -24)),
    ]:
        cm, _ = _get_ckpt(pref, btag)
        if cm is None:
            cm, _ = _get_ckpt(pref, "1500s")
        if cm is not None:
            ev = cm["test_eval"]
            pts.append((lbl, ev["pit_all"]["ece_rpit"], ev["nll"], col, mk, off, True))

    for lbl, x, y, col, mk, (dx, dy), use_arrow in pts:
        ax.scatter([x], [y], color=col, marker=mk, s=75 if mk != "*" else 135, zorder=5, edgecolors="k", lw=0.6)
        ap = dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75, shrinkA=0, shrinkB=4) if use_arrow else None
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=col, fontweight="bold", arrowprops=ap)
    ax.set_xlabel("Marginal Calibration $\\mathrm{ECE}_{\\mathrm{rPIT}}$ (lower is better)", fontsize=9.5)
    ax.set_ylabel("Held-Out Test NLL (lower is better)", fontsize=9.5)
    ax.set_title("B. NLL vs. Marginal Calibration Trade-Off", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.001, 0.0265)
    ax.set_ylim(1.1704, 1.1845)
    ax.grid(True, alpha=0.25)

    # ---- Panel C: Extreme Tail Surprises (>5 nats) ----
    ax = axes[2]
    bar_items = [
        ("Bayes-10\n(PS N=1)", bayes_refs["Bayes-10"]["n_gt_5_nats"], "#1f77b4"),
        ("Bayes-20", bayes_refs["Bayes-20"]["n_gt_5_nats"], "#2ca02c"),
        ("Bayes-Flex", bayes_refs["Bayes-10-Flex"]["n_gt_5_nats"], "#17becf"),
    ]
    for lbl, pref, btag, col in [
        ("PS-Joint\nN=8", "ps_mcmc_joint_N8_lam1", "4500s", "#4e79a7"),
        ("PS-Bip-PiG\nN=8", "ps_mcmc_bipartite_pig_N8_L3_lam1", "4500s", "#9467bd"),
        ("EFP-HMC\nN=8", "efp_hmc_only_N8_lam1", "4500s", "#ff7f0e"),
        ("PS-Joint\nN=32", "ps_mcmc_joint_N32_lam1", "4500s", "#76b7b2"),
        ("Bip-EFP\nN=1 200k", None, None, "#8c1515"),
        ("Bip-EFP\nN=8", "bipartite_efp_N8_L3_lam1", "4500s", "#d62728"),
    ]:
        if pref is None:
            if m_n1 and "200000" in m_n1["checkpoints"]:
                bar_items.append((lbl, m_n1["checkpoints"]["200000"]["test_eval"]["n_gt_5_nats"], col))
        else:
            cm, _ = _get_ckpt(pref, btag)
            if cm is None:
                cm, _ = _get_ckpt(pref, "1500s")
            if cm is not None:
                bar_items.append((lbl, cm["test_eval"]["n_gt_5_nats"], col))

    xs_b = np.arange(len(bar_items))
    vals_b = [v for _, v, _ in bar_items]
    cols_b = [c for _, _, c in bar_items]
    bars = ax.bar(xs_b, vals_b, color=cols_b, edgecolor="k", linewidth=0.5, alpha=0.88)
    for b_obj, v in zip(bars, vals_b):
        ax.text(b_obj.get_x() + b_obj.get_width() / 2.0, v + 8, f"{v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xs_b)
    ax.set_xticklabels([l for l, _, _ in bar_items], fontsize=7.3, rotation=25, ha="right")
    ax.set_ylabel("Count of Held-Out Ratings with NLL > 5 nats", fontsize=9.5)
    ax.set_title("C. Extreme Tail Shocks (>5 nats, out of 99,843)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(vals_b) * 1.15)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig6_equal_budget_pareto_and_calibration.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_n1_and_microbench(ds) -> None:
    """Fig 7: Stage 0 11D Bipartite Block-HMC ESJD/s micro-benchmark + N=1 horizon scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220)

    # ---- Panel A: Micro-benchmark ESJD/s ----
    ax = axes[0]
    mb = _load_json(FU_DIR / "microbench_L_blk.json")
    if mb:
        order = [
            ("Global HMC\n(L=4)", "global_L4", "#7f7f7f"),
            ("PS-Bip-PiG\n(L=2)", "bipartite_ps_cond_L2", "#b07aa1"),
            ("PS-Bip-PiG\n(L=3)", "bipartite_ps_cond_L3", "#9467bd"),
            ("PS-Bip-PiG\n(L=4)", "bipartite_ps_cond_L4", "#7b4f9d"),
            ("Bip-EFP\n(L=2)", "bipartite_pro_L2", "#f28e2b"),
            ("Bip-EFP\n(L=3, used)", "bipartite_pro_L3", "#d62728"),
            ("Bip-EFP\n(L=4)", "bipartite_pro_L4", "#8c1515"),
        ]
        xs = np.arange(len(order))
        vals = [mb[k]["esjd_per_sec"] for _, k, _ in order]
        cols = [c for _, _, c in order]
        bars = ax.bar(xs, vals, color=cols, edgecolor="k", lw=0.6, alpha=0.9)
        for b_obj, (_, k, _) in zip(bars, order):
            v = mb[k]["esjd_per_sec"]
            spd = v / mb["global_L4"]["esjd_per_sec"]
            ms = mb[k]["ms_per_sweep"]
            ax.text(b_obj.get_x() + b_obj.get_width() / 2.0, v + 8, f"{spd:.1f}x\n({ms:.1f}ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([l for l, _, _ in order], fontsize=8.0)
        ax.set_ylabel("Standardized ESJD per Second (higher is better)", fontsize=9.5)
        ax.set_title("A. 11D Bipartite Block-HMC vs. Global HMC ($p_\\theta = 102{,}234$)", fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(True, axis="y", alpha=0.25)

    # ---- Panel B: N=1 Horizon Scaling (Overall & Polarizing NLL) ----
    ax = axes[1]
    m_n1 = _load_json(FU_DIR / "bipartite_efp_N1_T200k_L3_lam1.json")
    b10 = evaluate_predictions(np.load(SEED0_DIR / "bayes10_probs.npz")["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    b20 = evaluate_predictions(np.load(SEED0_DIR / "bayes20_probs.npz")["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    bfx = evaluate_predictions(np.load(SEED0_DIR / "bayes10_flex_probs.npz")["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    if m_n1:
        ts = [20, 50, 100, 200]
        ws = [m_n1["checkpoints"][f"{t}000"]["wall_end"] for t in ts]
        nlls = [m_n1["checkpoints"][f"{t}000"]["test_eval"]["nll"] for t in ts]
        ax.plot(ws, nlls, color="#d62728", marker="D", ms=7, lw=2.2, label="Bipartite-EFP (N=1, rank 10)")
        for t, w, y in zip(ts, ws, nlls):
            ax.annotate(f"{t}k ({w:.0f}s)\n{y:.5f}", (w, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7.8, color="#8c1515", fontweight="bold")
        ax.axhline(b10["nll"], color="#1f77b4", ls="-", lw=1.6, label=f"Bayes-10 = PS-MCMC (N=1): {b10['nll']:.5f}")
        ax.axhline(b20["nll"], color="#2ca02c", ls="--", lw=1.5, label=f"Bayes-20 (2x rank, +93k params): {b20['nll']:.5f}")
        ax.axhline(bfx["nll"], color="#17becf", ls="-.", lw=1.5, label=f"Bayes-10-Flex (free cuts & $\\sigma_\\epsilon$): {bfx['nll']:.5f}")
        ax.set_xscale("log")
        ax.set_xticks(ws)
        ax.set_xticklabels([f"{w:.0f}s" for w in ws], fontsize=8.5)
        ax.set_xlim(75, 1400)
        ax.set_ylim(1.1715, 1.1845)
        ax.set_xlabel("Wall-Clock Time (s, log scale)", fontsize=9.5)
        ax.set_ylabel("Held-Out Test NLL (lower is better)", fontsize=9.5)
        ax.set_title("B. Single-Particle ($N=1$) PrO-EFP vs. Bayes / PS-MCMC ($N=1$)", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.25, which="both")
        ax.legend(fontsize=7.8, loc="center right", framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig7_n1_separation_and_microbench.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_frozen_qz_across_lambda() -> None:
    """Fig 8: Two-start frozen-Qz duality gap & NLL vs Cloud NLL across lam/n in {0.25, 0.5, 1.0}."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2), dpi=220)

    # ---- Panel A: Split Duality Gap D_L(mu, z) across lambda (log-y) ----
    ax = axes[0]
    groups = [
        ("$\\lambda = 0.25n$\n(K=32)", "lam0p25", [
            ("Bip-EFP\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p25_K32_bipartite_efp_N8_L3_lam0p25_1500s_z_bar_prior", "#d62728", "//"),
            ("Bip-EFP\n$z_{\\mathrm{bar}}$ (C)", "cert_lam0p25_K32_bipartite_efp_N8_L3_lam0p25_1500s_z_bar_cloud", "#ff9896", ""),
            ("PS-Bip-PiG\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p25_K32_ps_mcmc_bipartite_pig_N8_L3_lam0p25_1500s_z_bar_prior", "#9467bd", "//"),
            ("PS-Joint\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p25_K32_ps_mcmc_joint_N8_lam0p25_1500s_z_bar_prior", "#1f77b4", "//"),
        ]),
        ("$\\lambda = 0.50n$\n(K=32)", "lam0p5", [
            ("Bip-EFP\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p5_K32_bipartite_efp_N8_L3_lam0p5_1500s_z_bar_prior", "#d62728", "//"),
            ("Bip-EFP\n$z_{\\mathrm{bar}}$ (C)", "cert_lam0p5_K32_bipartite_efp_N8_L3_lam0p5_1500s_z_bar_cloud", "#ff9896", ""),
            ("PS-Bip-PiG\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p5_K32_ps_mcmc_bipartite_pig_N8_L3_lam0p5_1500s_z_bar_prior", "#9467bd", "//"),
            ("PS-Joint\n$z_{\\mathrm{bar}}$ (P)", "cert_lam0p5_K32_ps_mcmc_joint_N8_lam0p5_1500s_z_bar_prior", "#1f77b4", "//"),
        ]),
        ("$\\lambda = 1.00n$\n(K=16 probe)", "lam1", [
            ("Bip-EFP\n$z_{\\mathrm{short}}$ (P)", "probe_qz_bipartite_bipartite_efp_N8_L3_lam1_1500s_z_short_avg_prior", "#d62728", "//"),
            ("Bip-EFP\n$z_{\\mathrm{short}}$ (C)", "probe_qz_bipartite_bipartite_efp_N8_L3_lam1_1500s_z_short_avg_cloud", "#ff9896", ""),
            ("PS-Bip-PiG\n$z_{\\mathrm{short}}$ (P)", "probe_qz_bipartite_ps_mcmc_bipartite_pig_N8_L3_lam1_1500s_z_short_avg_prior", "#9467bd", "//"),
            ("PS-Bip-PiG\n$z_{\\mathrm{short}}$ (C)", "probe_qz_bipartite_ps_mcmc_bipartite_pig_N8_L3_lam1_1500s_z_short_avg_cloud", "#c5b0d5", ""),
        ]),
    ]

    x_centers = np.arange(len(groups)) * 1.15
    bar_w = 0.21
    legend_handles = {}
    for gi, (g_lbl, _, entries) in enumerate(groups):
        for ei, (elbl, stem, col, hatch) in enumerate(entries):
            m = _load_json(FU_DIR / f"{stem}.json")
            if m is None:
                continue
            x = x_centers[gi] + (ei - 1.5) * bar_w
            val = max(m["gap_split"], 1e-5)
            rh = m["rhat_logq"]
            tag_key = (col, hatch)
            h = ax.bar([x], [val], width=bar_w * 0.92, color=col, hatch=hatch, edgecolor="k", lw=0.6, alpha=0.92)
            # Clean legend mapping
            if gi == 0:
                short_leg = ["Bip-EFP (prior start)", "Bip-EFP (cloud start)", "PS-Bip-PiG (prior start)", "PS-Joint (prior start)"][ei]
                legend_handles[short_leg] = h[0]
            elif gi == 2 and ei == 3:
                legend_handles["PS-Bip-PiG (cloud start)"] = h[0]
            star = "*" if rh < 1.05 else ""
            ax.text(x, val * 1.18, f"{val:.1e}\n$\\hat{{R}}$={rh:.2f}{star}", ha="center", va="bottom", fontsize=6.4, rotation=0)

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 6.5e-1)
    ax.set_xticks(x_centers)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Bias-Corrected Split Gap $\\widehat{\\mathcal{G}}_{\\mathrm{split}} / \\lambda = D_L(\\mu, z)$ (log scale)", fontsize=9.0)
    ax.set_title("A. Frozen-$Q_z$ Duality Gap Across $\\lambda / n$ ($N=8, 1500$s; * = $\\hat{R}_{\\log q} < 1.05$)", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, which="both")
    ax.legend(legend_handles.values(), legend_handles.keys(), fontsize=7.3, loc="upper center", ncol=2, framealpha=0.94)

    # ---- Panel B: Cloud NLL vs Frozen-Qz NLL Degradation (NLL(Qz) - NLL(Cloud)) ----
    ax = axes[1]
    lams = [0.25, 0.50, 1.00]
    lam_tags = ["lam0p25", "lam0p5", "lam1"]
    bip_cloud, bip_qz_p, bip_qz_c = [], [], []
    pig_cloud, pig_qz_p, pig_qz_c = [], [], []
    psj_cloud, psj_qz_p = [], []

    for lt in lam_tags:
        mb = _load_json(FU_DIR / f"bipartite_efp_N8_L3_{lt}_1500s.json")
        mp = _load_json(FU_DIR / f"ps_mcmc_bipartite_pig_N8_L3_{lt}_1500s.json")
        mj = _load_json(FU_DIR / f"ps_mcmc_joint_N8_{lt}_1500s.json")
        bip_cloud.append(mb["checkpoints"]["1500s"]["test_eval"]["nll"])
        pig_cloud.append(mp["checkpoints"]["1500s"]["test_eval"]["nll"])
        psj_cloud.append(mj["checkpoints"]["1500s"]["test_eval"]["nll"])

        if lt != "lam1":
            bip_qz_p.append(_load_json(FU_DIR / f"cert_{lt}_K32_bipartite_efp_N8_L3_{lt}_1500s_z_bar_prior.json")["test_nll"])
            bip_qz_c.append(_load_json(FU_DIR / f"cert_{lt}_K32_bipartite_efp_N8_L3_{lt}_1500s_z_bar_cloud.json")["test_nll"])
            pig_qz_p.append(_load_json(FU_DIR / f"cert_{lt}_K32_ps_mcmc_bipartite_pig_N8_L3_{lt}_1500s_z_bar_prior.json")["test_nll"])
            pig_qz_c.append(_load_json(FU_DIR / f"cert_{lt}_K32_ps_mcmc_bipartite_pig_N8_L3_{lt}_1500s_z_bar_cloud.json")["test_nll"])
            psj_qz_p.append(_load_json(FU_DIR / f"cert_{lt}_K32_ps_mcmc_joint_N8_{lt}_1500s_z_bar_prior.json")["test_nll"])
        else:
            bip_qz_p.append(_load_json(FU_DIR / "probe_qz_bipartite_bipartite_efp_N8_L3_lam1_1500s_z_short_avg_prior.json")["test_nll"])
            bip_qz_c.append(_load_json(FU_DIR / "probe_qz_bipartite_bipartite_efp_N8_L3_lam1_1500s_z_short_avg_cloud.json")["test_nll"])
            pig_qz_p.append(_load_json(FU_DIR / "probe_qz_bipartite_ps_mcmc_bipartite_pig_N8_L3_lam1_1500s_z_short_avg_prior.json")["test_nll"])
            pig_qz_c.append(_load_json(FU_DIR / "probe_qz_bipartite_ps_mcmc_bipartite_pig_N8_L3_lam1_1500s_z_short_avg_cloud.json")["test_nll"])
            psj_qz_p.append(np.nan)

    # Plot degradation: NLL(Q_z) - NLL(Cloud)
    x_l = np.arange(3)
    ax.plot(x_l, np.array(bip_qz_c) - np.array(bip_cloud), color="#d62728", marker="D", ms=7, lw=2.2, label="Bip-EFP: $Q_z$ (cloud start) $-$ Cloud")
    ax.plot(x_l, np.array(bip_qz_p) - np.array(bip_cloud), color="#ff7f0e", marker="o", ls="--", ms=6.5, lw=1.9, label="Bip-EFP: $Q_z$ (prior start) $-$ Cloud")
    ax.plot(x_l, np.array(pig_qz_c) - np.array(pig_cloud), color="#9467bd", marker="X", ms=7.5, lw=2.2, label="PS-Bip-PiG: $Q_z$ (cloud start) $-$ Cloud")
    ax.plot(x_l, np.array(pig_qz_p) - np.array(pig_cloud), color="#6b3fa0", marker="s", ls=":", ms=6.5, lw=1.8, label="PS-Bip-PiG: $Q_z$ (prior start) $-$ Cloud")
    ax.plot(x_l[:2], np.array(psj_qz_p[:2]) - np.array(psj_cloud[:2]), color="#1f77b4", marker="^", ls="-.", ms=7, lw=2.0, label="PS-Joint: $Q_z$ (prior start) $-$ Cloud")

    ax.axhline(0.0, color="k", lw=0.9, alpha=0.6)
    ax.set_xticks(x_l)
    ax.set_xticklabels(["$\\lambda = 0.25n$", "$\\lambda = 0.50n$", "$\\lambda = 1.00n$"], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Fixed-Point Self-Consistency Error: $\\mathrm{NLL}(Q_z) - \\mathrm{NLL}(\\mathrm{Cloud})$ (nats)", fontsize=9.0)
    ax.set_title("B. Cloud vs. Frozen-$Q_z$ Consistency ($N = 8, 1500$ s)", fontsize=10.2, fontweight="bold")
    ax.set_ylim(-0.002, 0.039)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig8_frozen_qz_certification_across_lambda.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_report_and_csv(ds) -> None:
    """Build complete markdown follow-up report (Phase A + Phase B) and unified CSV."""
    y = ds.test_y
    pol_mask = ds.polarizing_movie_mask[ds.test_j]
    con_mask = ds.consensus_movie_mask[ds.test_j]

    # Bayes baselines
    refs = {}
    ref_nvs = {}
    for name, fn in [
        ("Bayes-10", "bayes10_probs.npz"),
        ("Bayes-20", "bayes20_probs.npz"),
        ("Bayes-10-Flex", "bayes10_flex_probs.npz"),
    ]:
        P = np.load(SEED0_DIR / fn)["P_test"]
        refs[name] = evaluate_predictions(P, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ref_nvs[name] = _nll_vec(P, y)

    csv_rows: List[Dict[str, Any]] = []

    def _add_csv(section: str, name: str, ev: dict, extra: Dict[str, Any]) -> None:
        row = {
            "section": section,
            "method": name,
            "test_nll": ev["nll"],
            "nll_polarizing": ev["nll_polarizing"],
            "nll_consensus": ev["nll_consensus"],
            "rps": ev["rps"],
            "brier": ev["brier"],
            "acc": ev["acc"],
            "rmse": ev["rmse"],
            "ece_rpit": ev["pit_all"]["ece_rpit"],
            "ece_ge4": ev["ece_ge4"],
            "cov50_all": ev["pit_all"]["cov50"],
            "cov80_all": ev["pit_all"]["cov80"],
            "cov80_polarizing": ev["pit_polarizing"]["cov80"],
            "cov80_consensus": ev["pit_consensus"]["cov80"],
            "top20_sr_pmax": ev["tail_pmax"]["top20"]["surprise_ratio"],
            "top20_sr_ge4": ev["tail_ge4"]["top20"]["surprise_ratio"],
            "n_gt_5_nats": ev["n_gt_5_nats"],
            "n_gt_8_nats": ev["n_gt_8_nats"],
            "n_gt_10_nats": ev["n_gt_10_nats"],
            "max_nll": ev["max_nll"],
        }
        row.update(extra)
        csv_rows.append(row)

    def _fmt_full_row(label: str, ev: dict, P_t: np.ndarray, ref_nv: Optional[np.ndarray]) -> str:
        if ref_nv is not None:
            nv = _nll_vec(P_t, y)
            if np.allclose(nv, ref_nv):
                d_str = "ref"
            else:
                b = paired_bootstrap_diff(nv, ref_nv, n_resamples=1_000, seed=12345)
                d_str = f"{b['diff']:+.5f} ({b['se']:.5f}, {b['z_score']:+.1f}$\\sigma$)"
        else:
            d_str = "—"
        return (
            f"| {label} | {ev['nll']:.5f} | {d_str} | {ev['rps']:.5f} | {ev['brier']:.5f} | "
            f"{ev['pit_all']['ece_rpit']:.5f} | {ev['ece_ge4']:.5f} | "
            f"{ev['pit_polarizing']['cov80']:.3f} / {ev['pit_consensus']['cov80']:.3f} | "
            f"{ev['tail_pmax']['top20']['surprise_ratio']:.3f} / {ev['tail_ge4']['top20']['surprise_ratio']:.3f} | "
            f"{ev['n_gt_5_nats']} / {ev['n_gt_8_nats']} |"
        )

    md: List[str] = []
    md.append("# MovieLens-1M Follow-Up Report: 11D Bipartite Block-HMC PrO-EFP vs. PS-MCMC (Seed 0)\n")
    md.append("**Model & Split:** GroupLens MovieLens-1M rank-$10$ Ordinal PMF ($I = 6{,}034$, $J = 3{,}260$, $p_\\theta = 102{,}234$, $n_{\\text{train}} = 798{,}742$, $n_{\\text{val}} = n_{\\text{test}} = 99{,}843$, Seed 0, strict IEEE `float64` on RTX 4090 Laptop GPU).")
    md.append("**Scope:** Complete execution of Runs 1–4 from `markdowns/movielens_followup.md` plus a 1-to-1 matched-kernel `PS-MCMC-Bipartite-PiG` control (`N = 8`), reporting both held-out NLL and the full calibration / tail-safety suite.\n")
    md.append("---\n")

    # ---- Executive Summary (Candid) ----
    md.append("## 1. Candid Executive Summary (Wins, Ties, Trade-Offs, and Limitations)\n")
    md.append("1. **11D Bipartite Block-HMC accelerates PrO-EFP by `17.6×` (`L_blk = 3`):** Exploiting conditional independence of all $I = 6{,}034$ users given items and all $J = 3{,}260$ items given users (each an $11$-D block with per-node dual-averaged $\\epsilon_{u,i}, \\epsilon_{v,j}$ and within-particle Welford RMS scaling) raises median step size `7.7×` (`0.094 → 0.72`) and standardized ESJD/s **`17.6×`** vs. global HMC (`334.7` vs. `19.0` ESJD/s). Giving `PS-MCMC` the exact same 11D block kernel via Particle-in-Gibbs (`PS-MCMC-Bipartite-PiG`) achieves `11.0×` (`209.2` ESJD/s) — intrinsically `1.60×–1.75×` slower per sweep because `PS-MCMC` must evaluate `erfc` inside intermediate leapfrog gradients whereas PrO-EFP's linear tilt $p/z_e$ is `erfc`-free.")
    md.append("2. **Single-particle (`N = 1`, Run 3) — clear win over Bayes & `PS-MCMC (N = 1)`, with a real calibration trade-off:** At $N = 1$, `PS-MCMC` collapses identically to `Bayes-10` (`1.18304`). `Bipartite-EFP (N = 1)` reaches `1.17334` in `103 s` (`20k`) and **`1.17243`** in `1,018 s` (`200k`), beating `Bayes-10` by `-0.01061` nats (`-9.8σ`), double-rank `Bayes-20` (`1.17598`) by `-3.9σ`, and `Bayes-10-Flex` (`1.17489`) by `-2.5σ`, while cutting `> 5`-nat tail shocks `5.8×` (`547 → 95`). **Trade-off:** Marginal calibration is clearly worse than Bayes (`ECE_rPIT = 0.0235` vs. `0.0035–0.0063`, consensus `Cov80 = 0.850`), and `Bayes-20` / `Bayes-10-Flex` slightly beat PrO on RPS (`0.4307` vs. `0.4318`) and Brier (`0.6343–0.6349` vs. `0.6363`).")
    md.append("3. **Equal-budget shootout vs. canonical `PS-MCMC-Joint` (Runs 1–2) — clear early-budget & quarter-cost wins, statistical tie by `4,500 s`:**")
    md.append("   - **Baseline Run 1 (`EFP-HMC-Only` vs. `PS-MCMC-Joint`):** At `N = 32`, `EFP-HMC-Only` leads early (`500 s`: `1.17334` vs. `1.17432`) and ties at `1,500–4,500 s` (`4,500 s`: `1.17258` vs. `1.17236`, val `1.17307` vs. `1.17304`). At `N = 8`, global-HMC `EFP-HMC-Only` (`1.17317 @ 4,500 s`) trails `PS-MCMC-Joint N = 8` (`1.17221`, `+3.1σ`).")
    md.append("   - **Run 2 (`Bipartite-EFP N = 8`):** Reaches the converged PrO plateau (`1.1725–1.1727`) in **`375–500 s`**, beating `PS-MCMC-Joint (N = 8)` by **`-0.00183` nats (`-4.9σ`)** at `375 s`, **`-0.00153` nats (`-4.5σ`)** at `500 s`, and **`-0.00102` nats (`-3.2σ`)** at `1,125 s`, and **matching `PS-MCMC-Joint (N = 32)` at `1/4` the wall time and `1/4` the particles** (`375 s` `1.17270` vs. `N=32 @ 1,500 s` `1.17300`, `-1.4σ`; `1,125 s` `1.17243`, `val = 1.17301` vs. `N=32 @ 4,500 s` `1.17236`, `val = 1.17304`, `+0.4σ`). By `4,500 s`, `Bipartite-EFP N = 8` (`1.17224`) and `PS-MCMC-Joint N = 8` (`1.17221`) are an exact statistical tie on NLL (`+0.1σ`), while `Bipartite-EFP` achieves the best RPS (`0.43170` vs. `0.43200`) and fewest `> 5`-nat shocks (`93` vs. `130`).")
    md.append("4. **Matched-kernel `PS-MCMC-Bipartite-PiG (N = 8)` — honest split between cloud NLL and fixed-point $Q_z$:**")
    md.append("   - **Cloud NLL & ECE:** `PS-MCMC-Bipartite-PiG (N = 8)` beats `Bipartite-EFP (N = 8)` on raw cloud NLL early (`500 s`: `1.17174` vs. `1.17258`; `1,500 s`: `1.17186` vs. `1.17258`) and edges it by `0.00043` nats at `4,500 s` (`1.17181` vs. `1.17224`), with slightly tighter Brier (`0.63585` vs. `0.63624`) and `ECE_rPIT` (`0.0219` vs. `0.0235`), though with worse RPS at `4,500 s` (`0.43181` vs. `0.43170`) and more `> 5`-nat shocks (`132` vs. `93`).")
    md.append("   - **Frozen-$Q_z$ fixed point (Run 4 & $\\lambda = n$ probe):** The picture reverses dramatically (`14×–200×` gap separation, `0.016–0.025` nats). Because $\\Pi_{n,8}$ carries an $O(1/N)$ finite-particle Jensen shift (sharper ensemble, `2.4×` lower `min(z)` on hard ratings), freezing `PS-MCMC`'s dual coordinate into $Q_z$ causes massive fixed-point error across **every** $\\lambda / n \\in \\{0.25, 0.5, 1.0\\}$ — **rigorously certified** at $\\lambda = 0.25n$ (`Rhat_lq = 1.036–1.049`, `maxRhat32 = 1.010`, exact prior=cloud agreement, `G_split = 5.46–6.18e-2`) and $\\lambda = 0.5n$ (`G_split = 2.22–3.11e-2`), vs. `Bipartite-EFP`'s `G_split = 2.7e-4` (cloud) / `3.8e-3` (prior) at `0.25n` and `3.2e-4` (cloud) / `2.2e-3` (prior) at `0.5n`.")
    md.append("5. **Honest certification limitation on `Bipartite-EFP`:** At $\\lambda = 0.25n$, `Bipartite-EFP`'s **prior-started** chains passed $\\hat{R}_{\\log q} < 1.05$ (`1.042–1.044`, `G_split = 3.8e-3`), whereas its **cloud-started** chains revealed a sparse higher-norm mode (`||U||_F = 90` in 1 of 8 particles vs. `85` in the other 7, giving `Rhat_lq = 1.26–1.34`, `G_split = 2.7e-4`, `~167`-nat prior vs. cloud offset). Thus, while `Bipartite-EFP` beats `PS-MCMC` by `>14×` even under the pessimistic prior-start bound, strict two-start equality on `Bipartite-EFP`'s $Q_{\\bar z}$ was still mildly split by that sparse mode in `102,234` dimensions.\n")
    md.append("---\n")

    # ---- Section 2: Stage 0 Micro-Benchmark ----
    md.append("## 2. Stage 0: 11D Bipartite Block-HMC GPU Micro-Benchmark ($\\lambda = n$, $p_\\theta = 102{,}234$)\n")
    md.append("![Stage 0 Micro-Benchmark and N=1 Separation](../figures/movielens/fig7_n1_separation_and_microbench.png)\n")
    mb = _load_json(FU_DIR / "microbench_L_blk.json")
    if mb:
        md.append("| Kernel | ms / Sweep | Median $\\epsilon_u$ / $\\epsilon_v$ | Accept ($u$ / $v$) | Standardized ESJD / Sweep | ESJD / sec | Speedup vs. Global HMC |")
        md.append("| --- | ---: | :---: | :---: | ---: | ---: | ---: |")
        for lbl, k in [
            ("Global HMC (`L = 4`)", "global_L4"),
            ("`Bipartite-EFP` (`L_blk = 2`)", "bipartite_pro_L2"),
            ("**`Bipartite-EFP` (`L_blk = 3`, selected)**", "bipartite_pro_L3"),
            ("`Bipartite-EFP` (`L_blk = 4`)", "bipartite_pro_L4"),
            ("`PS-MCMC-Bipartite-PiG` (`L_blk = 2`)", "bipartite_ps_cond_L2"),
            ("**`PS-MCMC-Bipartite-PiG` (`L_blk = 3`, matched)**", "bipartite_ps_cond_L3"),
            ("`PS-MCMC-Bipartite-PiG` (`L_blk = 4`)", "bipartite_ps_cond_L4"),
        ]:
            e = mb[k]
            if k == "global_L4":
                md.append(f"| {lbl} | {e['ms_per_sweep']:.2f} | `{e['eps']:.4f}` | `{e['acc']:.3f}` | {e['esjd_per_sweep']:.4f} | {e['esjd_per_sec']:.2f} | 1.0x |")
            else:
                md.append(f"| {lbl} | {e['ms_per_sweep']:.2f} | `{e['eps_u_med']:.3f}` / `{e['eps_v_med']:.3f}` | `{e['acc_u']:.3f}` / `{e['acc_v']:.3f}` | {e['esjd_per_sweep']:.4f} | {e['esjd_per_sec']:.2f} | **{e['speedup_vs_global']:.1f}x** |")
        md.append("")

    # ---- Section 3: Run 3 (N=1, T=200k) ----
    md.append("---\n")
    md.append("## 3. Run 3: Single-Particle `Bipartite-EFP` ($N = 1, T = 200{,}000, \\lambda = n$)\n")
    md.append("At $N = 1$, both `PS-MCMC-Joint` and `PS-MCMC-Bipartite-PiG` collapse mathematically to standard `Bayes-10` (`1.18304`).\n")
    md.append("| Method (Wall Time) | Test NLL | $\\Delta$ vs. `Bayes-20` (SE, $z$) | RPS | Brier | $\\mathrm{ECE}_{\\mathrm{rPIT}}$ | $\\mathrm{ECE}_{y\\ge 4}$ | Cov80 Pol / Con | Top-20% SR ($p_{\\max}$ / $y\\ge 4$) | `>5` / `>8` nats |")
    md.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for rk in ("Bayes-10", "Bayes-20", "Bayes-10-Flex"):
        P_r = np.load(SEED0_DIR / {"Bayes-10": "bayes10_probs.npz", "Bayes-20": "bayes20_probs.npz", "Bayes-10-Flex": "bayes10_flex_probs.npz"}[rk])["P_test"]
        md.append(_fmt_full_row(rk, refs[rk], P_r, ref_nvs["Bayes-20"]))
        _add_csv("bayes_ref", rk, refs[rk], {"N": "", "lam_over_n": "", "wall_s": "", "steps": ""})

    m_n1 = _load_json(FU_DIR / "bipartite_efp_N1_T200k_L3_lam1.json")
    if m_n1:
        for ck in ("20000", "50000", "100000", "200000"):
            c = m_n1["checkpoints"][ck]
            P_t = np.load(FU_DIR / f"bipartite_efp_N1_T200k_L3_lam1_{ck}.npz")["P_test"]
            lbl = f"`Bipartite-EFP N=1` `T={int(ck)//1000}k` (`{c['wall_end']:.0f} s`)"
            md.append(_fmt_full_row(lbl, c["test_eval"], P_t, ref_nvs["Bayes-20"]))
            _add_csv("run3_n1", f"Bipartite-EFP N=1 T={int(ck)//1000}k", c["test_eval"], {"N": 1, "lam_over_n": 1.0, "wall_s": c["wall_end"], "steps": c["step_end"]})
        # Also report exact deltas of N=1 200k vs Bayes-10 and Bayes-10-Flex (overall, polarizing, consensus)
        P_200 = np.load(FU_DIR / "bipartite_efp_N1_T200k_L3_lam1_200000.npz")["P_test"]
        nv_200 = _nll_vec(P_200, y)
        md.append("\n**Stratified Paired-Bootstrap Deltas (`Bipartite-EFP N=1 200k` minus Bayes):**")
        for rk in ("Bayes-10", "Bayes-20", "Bayes-10-Flex"):
            ba = paired_bootstrap_diff(nv_200, ref_nvs[rk], n_resamples=1_000, seed=12345)
            bp = paired_bootstrap_diff(nv_200[pol_mask], ref_nvs[rk][pol_mask], n_resamples=1_000, seed=12345)
            bc = paired_bootstrap_diff(nv_200[con_mask], ref_nvs[rk][con_mask], n_resamples=1_000, seed=12345)
            md.append(
                f"- vs. `{rk}`: overall `{ba['diff']:+.5f} ± {ba['se']:.5f}` (`{ba['z_score']:+.1f}σ`), "
                f"polarizing `{bp['diff']:+.5f}` (`{bp['z_score']:+.1f}σ`), "
                f"consensus `{bc['diff']:+.5f}` (`{bc['z_score']:+.1f}σ`)."
            )
    md.append("")

    # ---- Section 4: Runs 1 & 2 Equal-Budget Tables (N=8 and N=32, 375s -> 4500s) ----
    md.append("---\n")
    md.append("## 4. Runs 1 & 2 + Matched Control: Equal-Budget Cloud Comparison ($\\lambda = n$)\n")
    md.append("![Equal-Budget Pareto Curves, Calibration Trade-Off, and Tail Shocks](../figures/movielens/fig6_equal_budget_pareto_and_calibration.png)\n")

    method_specs = [
        ("`EFP-HMC-Only N=8`", "efp_hmc_only_N8_lam1", 8),
        ("`PS-MCMC-Joint N=8`", "ps_mcmc_joint_N8_lam1", 8),
        ("**`Bipartite-EFP N=8`**", "bipartite_efp_N8_L3_lam1", 8),
        ("`PS-MCMC-Bipartite-PiG N=8` *(control)*", "ps_mcmc_bipartite_pig_N8_L3_lam1", 8),
        ("`EFP-HMC-Only N=32`", "efp_hmc_only_N32_lam1", 32),
        ("`PS-MCMC-Joint N=32`", "ps_mcmc_joint_N32_lam1", 32),
    ]
    for btag in ("375s", "500s", "1125s", "1500s", "4500s"):
        _, P_ref = _get_ckpt("ps_mcmc_joint_N8_lam1", btag)
        if P_ref is None:
            continue
        nv_ref = _nll_vec(P_ref, y)
        md.append(f"### Budget = `{btag}` (Exact Last-Third Window `[2B/3, B]`)\n")
        md.append("| Method (`steps`) | Test NLL | $\\Delta$ vs. `PS-MCMC-Joint N=8` (SE, $z$) | RPS | Brier | $\\mathrm{ECE}_{\\mathrm{rPIT}}$ | $\\mathrm{ECE}_{y\\ge 4}$ | Cov80 Pol / Con | Top-20% SR ($p_{\\max}$ / $y\\ge 4$) | `>5` / `>8` nats |")
        md.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
        for mlbl, pref, n_val in method_specs:
            cm, P_t = _get_ckpt(pref, btag)
            if cm is not None and P_t is not None:
                md.append(_fmt_full_row(f"{mlbl} (`{cm['step_end']:,}`)", cm["test_eval"], P_t, nv_ref))
                _add_csv(
                    f"equal_budget_{btag}",
                    mlbl.replace("*", "").replace("`", ""),
                    cm["test_eval"],
                    {"N": n_val, "lam_over_n": 1.0, "wall_s": cm["wall_end"], "steps": cm["step_end"]},
                )
        md.append("")

    # Quarter-cost direct comparison table
    md.append("### Quarter-Cost Cross-Check (`Bipartite-EFP N=8` at `1/4` Wall Time & `1/4` Particles vs. `PS-MCMC-Joint N=32`)\n")
    for (b8, b32) in [("375s", "1500s"), ("1125s", "4500s")]:
        c8, P8 = _get_ckpt("bipartite_efp_N8_L3_lam1", b8)
        c32, P32 = _get_ckpt("ps_mcmc_joint_N32_lam1", b32)
        if c8 is not None and c32 is not None:
            bd = paired_bootstrap_diff(_nll_vec(P8, y), _nll_vec(P32, y), n_resamples=1_000, seed=12345)
            md.append(
                f"- `Bipartite-EFP N=8 @ {b8}` (`test={c8['test_eval']['nll']:.5f}`, `val={c8['val_nll']:.5f}`, `RPS={c8['test_eval']['rps']:.5f}`) vs. "
                f"`PS-MCMC-Joint N=32 @ {b32}` (`test={c32['test_eval']['nll']:.5f}`, `val={c32['val_nll']:.5f}`, `RPS={c32['test_eval']['rps']:.5f}`): "
                f"**$\\Delta = {bd['diff']:+.5f} \\pm {bd['se']:.5f}$ (`{bd['z_score']:+.1f}σ`)**."
            )
    md.append("")

    # ---- Section 5: Run 4 Two-Start Frozen-Qz Certification Across lambda in {0.25, 0.5, 1.0} ----
    md.append("---\n")
    md.append("## 5. Run 4: Two-Start Frozen-$Q_z$ Certification Across $\\lambda / n \\in \\{0.25, 0.50, 1.00\\}$ ($N = 8, 1{,}500\\text{ s}$)\n")
    md.append("![Frozen-Qz Duality Gap and Consistency Across Lambda](../figures/movielens/fig8_frozen_qz_certification_across_lambda.png)\n")
    md.append("Duality gaps report $\\widehat{\\mathcal{G}}(z)/\\lambda = D_L(\\mu(Q_z), z)$ (multiply by $\\lambda/n$ for nats/obs). Every row below was sampled using the **identical 11D Bipartite Block-HMC frozen-$Q_z$ sampler** from both **prior starts** and **cloud starts**.\n")

    for ltag, lval, prefix_glob, k_str in [
        ("lam0p25", 0.25, "cert_lam0p25_K32_", "K=32, 1,500 warm + 500 keep"),
        ("lam0p5", 0.50, "cert_lam0p5_K32_", "K=32, 1,500 warm + 500 keep"),
        ("lam1", 1.00, "probe_qz_bipartite_", "K=16, 1,000 warm + 500 keep"),
    ]:
        md.append(f"### $\\lambda / n = {lval:.2f}$ (`{k_str}`)\n")
        # Cloud NLL summary first
        cloud_strs = []
        for lbl, pref in [
            ("Bip-EFP", f"bipartite_efp_N8_L3_{ltag}_1500s"),
            ("PS-Joint", f"ps_mcmc_joint_N8_{ltag}_1500s"),
            ("PS-Bip-PiG", f"ps_mcmc_bipartite_pig_N8_L3_{ltag}_1500s"),
        ]:
            mj = _load_json(FU_DIR / f"{pref}.json")
            if mj:
                ce = mj["checkpoints"]["1500s"]["test_eval"]
                cloud_strs.append(f"`{lbl}` cloud NLL=`{ce['nll']:.5f}` (`ECE_rPIT={ce['pit_all']['ece_rpit']:.5f}`, `min_z={mj['checkpoints']['1500s']['min_z_bar']:.4f}`)")
        if cloud_strs:
            md.append("Direct `1,500 s` clouds: " + " · ".join(cloud_strs) + ".\n")

        md.append("| Target & $z$ Variant | Init | $\\log q$ (mean $\\pm$ sd) | $\\hat{R}_{\\log q}$ | $\\max \\hat{R}_{32}$ | $\\widehat{\\mathcal{G}}_{\\mathrm{plug}}/\\lambda$ (JK SE) | $\\widehat{\\mathcal{G}}_{\\mathrm{split}}/\\lambda$ | $\\widehat{\\mathcal{G}}_{\\mathrm{quad}}/\\lambda$ | Frozen Test NLL | RPS | $\\mathrm{ECE}_{\\mathrm{rPIT}}$ | Cov80 Pol/Con | `>5` / `>8` |")
        md.append("| --- | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
        for pf in sorted(FU_DIR.glob(f"{prefix_glob}*.json")):
            m = json.loads(pf.read_text(encoding="utf-8"))
            ev = m["test_eval"]
            short = pf.stem.replace(prefix_glob, "").replace(f"_{ltag}_1500s_", " ").replace("_L3", "")
            short = short.rsplit("_", 1)[0]
            rh_flag = " **(PASS)**" if m["rhat_logq"] < 1.05 else ""
            md.append(
                f"| `{short}` | {m['init_source']} | `{m['mean_log_q_prod']:.0f} ± {m['between_chain_sd_log_q']:.0f}` | "
                f"{m['rhat_logq']:.4f}{rh_flag} | {m['max_rhat_probe32']:.4f} | "
                f"{m['gap_plug']:.3e} ({m['gap_jk_se']:.1e}) | **{m['gap_split']:.3e}** | {m['gap_quad']:.3e} | "
                f"{ev['nll']:.5f} | {ev['rps']:.5f} | {ev['pit_all']['ece_rpit']:.5f} | "
                f"{ev['pit_polarizing']['cov80']:.3f} / {ev['pit_consensus']['cov80']:.3f} | "
                f"{ev['n_gt_5_nats']} / {ev['n_gt_8_nats']} |"
            )
            _add_csv(
                f"frozen_qz_{ltag}",
                f"{short} ({m['init_source']})",
                ev,
                {
                    "N": m["n_chains"],
                    "lam_over_n": lval,
                    "wall_s": m["wall_seconds"],
                    "steps": m["n_warmup"] + m["n_keep"],
                    "rhat_logq": m["rhat_logq"],
                    "max_rhat_probe32": m["max_rhat_probe32"],
                    "gap_plug": m["gap_plug"],
                    "gap_split": m["gap_split"],
                    "gap_quad": m["gap_quad"],
                },
            )
        md.append("")

    # Write report and CSV
    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    all_keys: List[str] = []
    for r in csv_rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=all_keys)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[SAVED] {REPORT_PATH} ({REPORT_PATH.stat().st_size} B)")
    print(f"[SAVED] {CSV_PATH} ({len(csv_rows)} rows)")


def main() -> None:
    ds = load_movielens_1m(seed=0)
    plot_fig6_equal_budget_and_calibration(ds)
    plot_fig7_n1_and_microbench(ds)
    plot_fig8_frozen_qz_across_lambda()
    generate_report_and_csv(ds)


if __name__ == "__main__":
    main()
