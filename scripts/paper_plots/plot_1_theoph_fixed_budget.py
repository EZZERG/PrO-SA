#!/usr/bin/env python3
"""Plot 1 — Theophylline (Sec. 5.1, lambda=sqrt(120)): Fixed-Budget T(N)=B/N Error vs. N
(+ updated Fixed-T=20k Fig. 1 and 2x3 stacked variant).

Reads exclusively from:
  - `results/paper_plots/theoph/fixed_budget_log_crps_mmd.csv`
  - `results/paper_plots/theoph/fixed_T_log_crps_mmd.csv`
  - `results/paper_plots/theoph/scores_stage0.json`

Policy: STRIDE plotted from N=1 (confirmation of N-invariance); MFLD & PP-MCMC plotted for N>=4.
Multi-seed mean with +-1 SE shaded uncertainty band (10 seeds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.style import (
    DATA_ROOT,
    FULL_WIDTH_W,
    METHOD_NAME,
    PALETTE,
    STYLES,
    apply_icml_style,
    labels_dict,
    save_figure,
    style_axes,
    update_manifest,
)


def _plot_score_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    score: str,
    title: str,
    L: dict[str, str],
    mmd_rff_err: float,
    *,
    show_legend: bool = False,
    show_xlabel: bool = True,
) -> None:
    sub = df[(df["tier"] == "bateman") & (df["score"] == score)].copy()
    ns_all = sorted(sub["N"].unique().tolist())

    method_specs = [
        ("STRIDE", L["stride"], STYLES["stride"], 1),
        ("MFLD", L["mfld"], STYLES["mfld"], 4),
        ("PP-MCMC", L["pp_mcmc"], STYLES["pp_mcmc"], 4),
    ]
    for m_key, m_lab, st, min_n in method_specs:
        sm = sub[(sub["method"] == m_key) & (sub["N"] >= min_n)]
        if len(sm) == 0:
            continue
        g = sm.groupby("N")["V_exact"]
        xs = np.array(sorted(g.groups.keys()), dtype=np.float64)
        means = np.array([float(g.get_group(x).mean()) for x in xs])
        ses = np.array([float(g.get_group(x).std(ddof=1) / np.sqrt(len(g.get_group(x)))) for x in xs])
        lo = np.maximum(means - ses, means * 0.25)
        hi = means + ses
        ax.plot(
            xs, means, label=m_lab, color=st["color"], ls=st["ls"],
            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
        ax.fill_between(xs, lo, hi, color=st["color"], alpha=0.16, lw=0, zorder=st["zorder"] - 1)

    if score == "mmd":
        ax.axhline(mmd_rff_err, color=PALETTE["exact"], ls=":", lw=0.95, zorder=2)
        ax.text(
            xs[-1] * 0.96, mmd_rff_err * 0.68, L["rff_error"],
            ha="right", va="top", fontsize=5.6, color=PALETTE["exact"],
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns_all)
    ax.set_xticklabels([str(int(n)) for n in ns_all])
    ax.minorticks_off()
    ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel(r"Particles $N$")
    style_axes(ax, ygrid=True)
    if show_legend:
        ax.legend(loc="upper right", fontsize=5.8, handlelength=1.8, borderpad=0.3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    df_fb = pd.read_csv(DATA_ROOT / "theoph/fixed_budget_log_crps_mmd.csv")
    df_ft = pd.read_csv(DATA_ROOT / "theoph/fixed_T_log_crps_mmd.csv")
    s0 = json.loads((DATA_ROOT / "theoph/scores_stage0.json").read_text())
    mmd_rff_err = float(s0["mmd_bateman"]["V_surr_to_exact"])

    # Filter fixed-T log to reduced grid N in {1, 4, 16, 64} (or full {1,2,4,8,16,32,64}?)
    # Keep full {1, 2, 4, 8, 16, 32, 64} for fixed-T Fig. 1 (with baselines N>=4) for continuity,
    # and clean {1, 4, 16, 64} on Log / {1, 4, 8, 32} on CRPS & MMD for fixed-budget Plot 1!
    df_ft_clean = df_ft[
        ((df_ft["score"] == "log") & (df_ft["N"].isin([1, 4, 16, 64])))
        | ((df_ft["score"].isin(["crps", "mmd"])) & (df_ft["N"].isin([1, 4, 8, 32])))
    ].copy()

    panels = [
        ("log", r"Log score"),
        ("crps", r"CRPS"),
        ("mmd", r"MMD ($R=64$)"),
    ]

    # ---- Figure 1A: Fixed-Budget T(N) = 64,000 / N (1 x 3) ----
    fig1, axes1 = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 1.95), sharey=True,
        gridspec_kw=dict(wspace=0.12, left=0.085, right=0.985, top=0.86, bottom=0.22),
    )
    for idx, (sc, ttl) in enumerate(panels):
        _plot_score_panel(
            axes1[idx], df_fb, sc, ttl, L, mmd_rff_err,
            show_legend=(idx == 0), show_xlabel=True,
        )
    axes1[0].set_ylabel(r"Exact error $D_L(z, z^\star)$")
    axes1[0].set_ylim(5e-7, 1.5e-1)
    p_fb = save_figure(fig1, "exp_theoph_fixed_budget")

    # ---- Figure 1B: Updated Fixed-T = 20,000 (1 x 3) ----
    fig2, axes2 = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 1.95), sharey=True,
        gridspec_kw=dict(wspace=0.12, left=0.085, right=0.985, top=0.86, bottom=0.22),
    )
    for idx, (sc, ttl) in enumerate(panels):
        _plot_score_panel(
            axes2[idx], df_ft_clean, sc, ttl, L, mmd_rff_err,
            show_legend=(idx == 0), show_xlabel=True,
        )
    axes2[0].set_ylabel(r"Exact error $D_L(z, z^\star)$")
    axes2[0].set_ylim(3e-7, 1.5e-1)
    p_ft = save_figure(fig2, "exp_theoph_error_vs_N")

    # ---- Figure 1C: Stacked 2 x 3 variant (Fixed T top, Fixed Budget TN bottom) ----
    fig3, axes3 = plt.subplots(
        2, 3, figsize=(FULL_WIDTH_W, 3.25), sharey=True,
        gridspec_kw=dict(wspace=0.12, hspace=0.26, left=0.095, right=0.985, top=0.92, bottom=0.12),
    )
    for idx, (sc, ttl) in enumerate(panels):
        _plot_score_panel(
            axes3[0, idx], df_ft_clean, sc, ttl, L, mmd_rff_err,
            show_legend=(idx == 0), show_xlabel=False,
        )
        _plot_score_panel(
            axes3[1, idx], df_fb, sc, "", L, mmd_rff_err,
            show_legend=False, show_xlabel=True,
        )
    axes3[0, 0].set_ylabel(r"Fixed $T=2\times 10^4$" + "\n" + r"$D_L(z, z^\star)$")
    axes3[1, 0].set_ylabel(r"Fixed $TN=6.4\times 10^4$" + "\n" + r"$D_L(z, z^\star)$")
    axes3[0, 0].set_ylim(3e-7, 1.5e-1)
    p_st = save_figure(fig3, "exp_theoph_fixed_T_and_budget")

    update_manifest("figures", "plot_1", {
        "fixed_budget": str(p_fb[0].relative_to(ROOT)),
        "fixed_T_updated": str(p_ft[0].relative_to(ROOT)),
        "stacked_2x3": str(p_st[0].relative_to(ROOT)),
        "data_fixed_budget": "results/paper_plots/theoph/fixed_budget_log_crps_mmd.csv",
        "data_fixed_T": "results/paper_plots/theoph/fixed_T_log_crps_mmd.csv",
        "uncertainty": "10-seed mean +- 1 SE",
    })


if __name__ == "__main__":
    main()
