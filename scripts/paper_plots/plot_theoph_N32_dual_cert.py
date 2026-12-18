#!/usr/bin/env python3
"""Theophylline (Bateman, lambda=sqrt(120)): STRIDE (N=32) Exact vs. Estimated Dual Certificate.

Reads exclusively from `results/paper_plots/theoph/duality_gap_estimators.csv`.
Two clean panels (NO online variants):
  (a) 10-seed mean (±1 SE) for STRIDE (N=32)
  (b) Single trajectory (seed 10) for STRIDE (N=32)

Curves in each panel:
  - Exact duality gap G(z_bar_t) (3D Gauss-Legendre quadrature)
  - Estimated dual certificate G_hat_cert(z_bar_t) (independent parallel NRPT draws from Q_{z_bar_t})
  - Objective suboptimality J(Q_{z_bar_t}) - J(Q*)
  - Forward KL(Q_{z_bar_t} || Q*)
  - Reverse KL(Q* || Q_{z_bar_t})

Saves: `figures/paper_plots/theoph/exp_theoph_N32_dual_certificate.{pdf,png}`
"""

from __future__ import annotations

import argparse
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
    apply_icml_style,
    labels_dict,
    save_figure,
    style_axes,
    update_manifest,
)

# Colorblind-safe, 5-way fully distinct palette
COL_EXACT = "#111111"
COL_CERT  = "#009E73"   # emerald green open circles
COL_JGAP  = PALETTE["stride"]  # strong blue
COL_KLF   = "#D55E00"   # vermilion
COL_KLR   = "#882255"   # deep wine/purple (distinct from emerald!)


def _plot_n32_panel(ax: plt.Axes, df_sub: pd.DataFrame, *, is_single: bool, title: str) -> None:
    def _stats(col: str):
        g = df_sub.dropna(subset=[col]).groupby("checkpoint")[col]
        xs = np.array(sorted(g.groups.keys()), dtype=np.float64)
        means = np.array([float(g.get_group(t).mean()) for t in xs])
        if is_single:
            ses = np.zeros_like(means)
        else:
            ses = np.array([float(g.get_group(t).std(ddof=1) / np.sqrt(len(g.get_group(t)))) for t in xs])
        return xs, means, ses

    xs_g, m_g, se_g = _stats("G_exact")
    xs_j, m_j, se_j = _stats("J_gap")
    xs_f, m_f, se_f = _stats("kl_fwd")
    xs_r, m_r, se_r = _stats("kl_rev")
    xs_c, m_c, se_c = _stats("G_cert_plug")

    # Subtle dominance envelope between max(J_gap, KL_fwd, KL_rev) and G_exact
    s_env = np.maximum(m_j, np.maximum(m_f, m_r))
    ax.fill_between(xs_g, s_env, m_g, color=COL_EXACT, alpha=0.06, lw=0, zorder=1)

    curve_specs = [
        (xs_g, m_g, se_g, r"Exact $\mathcal{G}(\bar z_t)$", COL_EXACT, "-", 1.55, 6),
        (xs_j, m_j, se_j, r"$J(Q_{\bar z_t}) - J(Q^\star)$", COL_JGAP, "--", 1.25, 5),
        (xs_f, m_f, se_f, r"$\mathrm{KL}(Q_{\bar z_t} \Vert Q^\star)$", COL_KLF, "-.", 1.15, 4),
        (xs_r, m_r, se_r, r"$\mathrm{KL}(Q^\star \Vert Q_{\bar z_t})$", COL_KLR, ":", 1.25, 4),
    ]
    for xs, m, se, lab, col, ls, lw, zo in curve_specs:
        ax.plot(xs, m, label=lab, color=col, ls=ls, lw=lw, zorder=zo)
        if not is_single:
            lo = np.maximum(m - se, m * 0.30)
            ax.fill_between(xs, lo, m + se, color=col, alpha=0.13, lw=0, zorder=zo - 1)

    # Estimated dual certificate (independent NRPT on Q_{z_bar})
    if is_single:
        ax.plot(
            xs_c, m_c, "o", color=COL_CERT, mfc="white", mec=COL_CERT,
            ms=4.3, mew=1.15, zorder=9,
            label=r"Estimated dual certificate $\widehat{\mathcal{G}}_{\mathrm{cert}}(\bar z_t)$",
        )
    else:
        ax.errorbar(
            xs_c, m_c, yerr=se_c, fmt="o", color=COL_CERT, mfc="white", mec=COL_CERT,
            ms=4.2, mew=1.10, elinewidth=0.9, capsize=1.8, zorder=9,
            label=r"Estimated dual certificate $\widehat{\mathcal{G}}_{\mathrm{cert}}(\bar z_t)$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9, 25000)
    ax.set_ylim(1.2e-5, 3.5e1)
    ax.set_xlabel(r"Iteration $t$")
    ax.set_title(title)
    style_axes(ax, ygrid=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    df = pd.read_csv(DATA_ROOT / "theoph/duality_gap_estimators.csv")
    df_32 = df[df["N"] == 32].copy()
    df_32_s = df_32[df_32["seed"] == args.seed].copy()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(FULL_WIDTH_W, 2.45), sharey=True,
        gridspec_kw=dict(wspace=0.14, left=0.085, right=0.985, top=0.79, bottom=0.18),
    )

    _plot_n32_panel(ax_a, df_32, is_single=False, title=rf"(a) {L['stride']} ($N=32$, 10-seed mean $\pm 1\,\mathrm{{SE}}$)")
    ax_a.set_ylabel("Divergence / gap (nats)")

    _plot_n32_panel(ax_b, df_32_s, is_single=True, title=rf"(b) {L['stride']} ($N=32$, single seed {args.seed})")
    ax_b.tick_params(labelleft=False)

    h, lab = ax_a.get_legend_handles_labels()
    fig.legend(
        h, lab,
        loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=3, fontsize=5.5, frameon=False, columnspacing=1.2, handlelength=1.8,
    )

    p = save_figure(fig, "exp_theoph_N32_dual_certificate")
    update_manifest("figures", "theoph_N32_dual_certificate", {
        "pdf": str(p[0].relative_to(ROOT)),
        "png": str(p[1].relative_to(ROOT)),
        "data": "results/paper_plots/theoph/duality_gap_estimators.csv",
    })


if __name__ == "__main__":
    main()
