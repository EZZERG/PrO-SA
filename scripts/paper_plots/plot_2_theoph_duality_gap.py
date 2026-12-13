#!/usr/bin/env python3
"""Plot 2 — Theophylline (Sec. 5.1, lambda=sqrt(120)): Duality-Gap Bound Tightness.

Reads exclusively from `results/paper_plots/theoph/duality_gap_tightness.csv`.
Verifies Proposition 2:
  0 <= S(z) = max{KL(Q_z||Q*), KL(Q*||Q_z), J(Q_z) - J(Q*)} <= G(z) = lam * D_L(m_{Q_z}, z)
across 10 seeds of STRIDE (NRPT-GHMC) at N=1 and N=32, plus tightness ratio G(z)/S(z).

Saves: `figures/exp_theoph_duality_gap_tightness.{pdf,png}`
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


def _plot_terms(ax: plt.Axes, df_n: pd.DataFrame, title: str, *, show_legend: bool = False) -> None:
    term_specs = [
        ("G", r"Duality gap $\mathcal{G}(z_t)$", PALETTE["exact"], "-", "o", 1.4, 6),
        ("J_gap", r"$J(Q_{z_t}) - J(Q^\star)$", PALETTE["stride"], "--", "s", 1.2, 5),
        ("kl_fwd", r"$\mathrm{KL}(Q_{z_t} \Vert Q^\star)$", PALETTE["mfld"], "-.", "^", 1.15, 4),
        ("kl_rev", r"$\mathrm{KL}(Q^\star \Vert Q_{z_t})$", PALETTE["pp_mcmc"], ":", "v", 1.2, 3),
    ]
    ts = np.array(sorted(df_n["checkpoint"].unique()), dtype=np.float64)
    for col, lab, c, ls, mk, lw, zo in term_specs:
        g = df_n.groupby("checkpoint")[col]
        means = np.array([float(g.get_group(t).mean()) for t in ts])
        ses = np.array([float(g.get_group(t).std(ddof=1) / np.sqrt(len(g.get_group(t)))) for t in ts])
        lo = np.maximum(means - ses, means * 0.25)
        ax.plot(ts, means, label=lab, color=c, ls=ls, marker=mk, lw=lw, ms=2.6, markevery=2, zorder=zo)
        ax.fill_between(ts, lo, means + ses, color=c, alpha=0.14, lw=0, zorder=zo - 1)

    # O(t^{-1}) reference slope anchored at t=3000 (post-ramp)
    t_ref = np.array([2500.0, 20000.0])
    g_anchor = float(df_n[df_n["checkpoint"] == 5000]["G"].mean())
    y_ref = g_anchor * (5000.0 / t_ref) * 2.4
    ax.plot(t_ref, y_ref, color="#888888", ls="--", lw=0.8, zorder=1)
    ax.text(8500.0, y_ref[0] * 0.42, r"$\propto t^{-1}$", fontsize=5.8, color="#666666")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9, 24000)
    ax.set_title(title)
    ax.set_xlabel(r"Iteration $t$")
    style_axes(ax, ygrid=True)
    if show_legend:
        ax.legend(loc="lower left", fontsize=5.5, handlelength=1.8, borderpad=0.25, labelspacing=0.22)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    df = pd.read_csv(DATA_ROOT / "theoph/duality_gap_tightness.csv")
    df_p = df[df["iterate"] == "polyak"].copy()

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 2.05),
        gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.95], wspace=0.26, left=0.08, right=0.985, top=0.86, bottom=0.20),
    )

    _plot_terms(axes[0], df_p[df_p["N"] == 1], f"(a) {L['stride']} ($N=1$)", show_legend=True)
    axes[0].set_ylabel(r"Divergence / gap (nats)")
    axes[0].set_ylim(2e-6, 4e1)

    _plot_terms(axes[1], df_p[df_p["N"] == 32], f"(b) {L['stride']} ($N=32$)", show_legend=False)
    axes[1].set_ylim(2e-6, 4e1)
    axes[1].tick_params(labelleft=False)

    # Panel C: Tightness ratio G(z_t) / S(z_t) vs t (for N=1, N=32) + endpoint annotations across N
    ax_r = axes[2]
    ax_r.axhline(1.0, color=PALETTE["exact"], ls=":", lw=0.8, zorder=1)
    for N_val, col, ls, mk in [(1, PALETTE["stride"], "-", "o"), (32, PALETTE["stride_dark"], "--", "s")]:
        sub = df_p[df_p["N"] == N_val]
        ts = np.array(sorted(sub["checkpoint"].unique()), dtype=np.float64)
        g = sub.groupby("checkpoint")["ratio_G_over_S"]
        meds = np.array([float(g.get_group(t).median()) for t in ts])
        q25 = np.array([float(g.get_group(t).quantile(0.25)) for t in ts])
        q75 = np.array([float(g.get_group(t).quantile(0.75)) for t in ts])
        ax_r.plot(ts, meds, label=f"$N={N_val}$", color=col, ls=ls, marker=mk, lw=1.2, ms=2.6, markevery=2, zorder=5)
        ax_r.fill_between(ts, q25, q75, color=col, alpha=0.16, lw=0, zorder=4)

    # Endpoint ratios across N in {1, 4, 16, 64} as small text box
    fin = df_p[df_p["checkpoint"] == 20_000]
    ep_lines = [r"Final $T=2\times 10^4$ med:"]
    for N_val in (1, 4, 16, 64):
        s_n = fin[fin["N"] == N_val]["ratio_G_over_S"]
        if len(s_n) > 0:
            ep_lines.append(f"$N={N_val}$: {s_n.median():.2f}$\\times$")
    ax_r.text(
        0.04, 0.96, "\n".join(ep_lines), transform=ax_r.transAxes,
        ha="left", va="top", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax_r.set_xscale("log")
    ax_r.set_xlim(9, 24000)
    ax_r.set_ylim(0.9, 3.6)
    ax_r.set_xlabel(r"Iteration $t$")
    ax_r.set_ylabel(r"Tightness ratio $\mathcal{G}(z_t)/\mathcal{S}(z_t)$")
    ax_r.set_title(r"(c) Bound tightness")
    style_axes(ax_r, ygrid=True)
    ax_r.legend(loc="lower left", fontsize=5.6, handlelength=1.6, borderpad=0.25)

    p = save_figure(fig, "exp_theoph_duality_gap_tightness")
    update_manifest("figures", "plot_2", {
        "pdf": str(p[0].relative_to(ROOT)),
        "png": str(p[1].relative_to(ROOT)),
        "data": "results/paper_plots/theoph/duality_gap_tightness.csv",
        "ratios_json": "results/paper_plots/theoph/duality_gap_tightness_ratios.json",
    })


if __name__ == "__main__":
    main()
