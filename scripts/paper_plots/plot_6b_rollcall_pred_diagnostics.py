#!/usr/bin/env python3
"""Plot 6b — 106th U.S. Senate (Sec. 5.2): Reliability Diagram & Maverick Ideal-Point Ridges.

Reads exclusively from `results/paper_plots/rollcall/senate_seed0_pred_diagnostics.npz`.
Saves: `figures/exp_rollcall_senate_pred_diagnostics.{pdf,png}`
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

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


def align_draws_to_dim1(x_draws: np.ndarray, dim1: np.ndarray) -> np.ndarray:
    """Resolve global 1D IRT sign symmetry x -> -x per posterior draw using DW-NOMINATE dim1."""
    x = np.squeeze(np.asarray(x_draws, dtype=np.float64)).copy()
    valid = np.isfinite(dim1)
    d = dim1[valid] - np.mean(dim1[valid])
    dots = (x[:, valid] - np.mean(x[:, valid], axis=1, keepdims=True)) @ d
    flips = dots < 0.0
    x[flips] *= -1.0
    return x


def quantile_reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 20):
    """20 equal-count quantile bins of predicted probability p."""
    order = np.argsort(p)
    splits = np.array_split(order, n_bins)
    p_mean = np.array([float(np.mean(p[idx])) for idx in splits])
    y_mean = np.array([float(np.mean(y[idx])) for idx in splits])
    ece = float(np.sum([len(idx) * abs(pm - ym) for idx, pm, ym in zip(splits, p_mean, y_mean)]) / len(y))
    return p_mean, y_mean, ece


def find_senator(names: np.ndarray, keyword: str, party_filter: int | None = None, parties: np.ndarray | None = None) -> int:
    for i, nm in enumerate(names):
        if keyword.lower() in str(nm).lower():
            if party_filter is None or (parties is not None and int(parties[i]) == party_filter):
                return i
    raise ValueError(f"Senator {keyword!r} not found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    d = np.load(DATA_ROOT / "rollcall/senate_seed0_pred_diagnostics.npz", allow_pickle=True)
    y = d["y_test"].astype(np.float64)
    names = d["leg_names"]
    party = d["leg_party"].astype(int)
    dim1 = d["leg_dim1"].astype(np.float64)

    p_b1 = d["pi_ideal1d"]
    p_b2 = d["pi_ideal2d"]
    p_nrpt = d["pi_stride_nrpt_n1"]
    p_str16 = d["pi_stride_n16"]
    p_str64 = d["pi_stride_n64"]

    x_b1 = align_draws_to_dim1(d["x_draws_ideal1d"], dim1)
    x_str = align_draws_to_dim1(d["x_draws_stride_n16_qz"], dim1)

    fig = plt.figure(figsize=(FULL_WIDTH_W, 2.55))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.05, 1.15], wspace=0.28,
        left=0.07, right=0.985, top=0.90, bottom=0.14,
    )

    # ---- Panel A: Reliability Diagram + Sharpness Histogram ----
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0, 0], height_ratios=[3.2, 1.0], hspace=0.06,
    )
    ax_rel = fig.add_subplot(gs_a[0, 0])
    ax_hist = fig.add_subplot(gs_a[1, 0], sharex=ax_rel)

    ax_rel.plot([0, 1], [0, 1], color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)

    series = [
        (f"{L['stride']} ($N=16$)", p_str16, STYLES["stride"]),
        (f"{L['stride_nrpt']} ($N=1$)", p_nrpt, STYLES["stride_nrpt"]),
        ("Bayes ($k=1$)", p_b1, dict(color=PALETTE["bayes_1"], ls="--", marker="x", lw=1.0, ms=3.0, zorder=3)),
        ("Bayes ($k=2$)", p_b2, dict(color=PALETTE["bayes_2"], ls="-.", marker="d", lw=1.0, ms=2.6, zorder=3)),
    ]
    for lab, probs, st in series:
        pm, ym, ece = quantile_reliability(y, probs, n_bins=20)
        ax_rel.plot(
            pm, ym, label=f"{lab} (ECE {ece:.3f})",
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], ms=st["ms"], markevery=2, zorder=st["zorder"],
        )

    # Inset zooming into extreme low-p corner [0, 0.12] to highlight Bayes overconfidence
    ax_in = ax_rel.inset_axes([0.54, 0.08, 0.42, 0.39])
    ax_in.plot([0, 0.12], [0, 0.12], color=PALETTE["exact"], ls=":", lw=0.7, alpha=0.6)
    for _, probs, st in series:
        pm, ym, _ = quantile_reliability(y, probs, n_bins=20)
        m = pm <= 0.12
        ax_in.plot(pm[m], ym[m], color=st["color"], ls=st["ls"], lw=1.0, marker=st["marker"], ms=2.3)
    ax_in.set_xlim(-0.005, 0.115)
    ax_in.set_ylim(-0.005, 0.115)
    ax_in.set_xticks([0.0, 0.05, 0.10])
    ax_in.set_yticks([0.0, 0.05, 0.10])
    ax_in.tick_params(labelsize=5.0, pad=1.5)
    ax_in.set_title("Extreme tail zoom", fontsize=5.5, pad=1.5)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(True, color=PALETTE["grid"], lw=0.4)

    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.set_ylabel("Empirical Yea rate")
    ax_rel.set_title(r"(a) Reliability (20 quantile bins) & sharpness")
    ax_rel.tick_params(labelbottom=False)
    style_axes(ax_rel, ygrid=True, xgrid=True)
    ax_rel.legend(loc="upper left", fontsize=5.6, handlelength=1.8, borderpad=0.3, labelspacing=0.25)

    bins_h = np.linspace(0.0, 1.0, 41)
    ax_hist.hist(p_b1, bins=bins_h, histtype="step", color=PALETTE["bayes_1"], lw=0.95, ls="--", label="Bayes ($k=1$)")
    ax_hist.hist(p_str16, bins=bins_h, histtype="stepfilled", color=PALETTE["stride"], alpha=0.28, edgecolor=PALETTE["stride"], lw=0.8, label=L["stride"])
    ax_hist.set_yscale("log")
    ax_hist.set_ylim(30, 8000)
    ax_hist.set_yticks([100, 1000])
    ax_hist.set_xlabel(r"Predicted $P(\mathrm{Yea})$")
    ax_hist.set_ylabel("Count")
    style_axes(ax_hist, ygrid=True)

    # ---- Panel B: Maverick Ideal-Point Density Ridges (Q_{z_bar} vs Bayes k=1) ----
    ax_rid = fig.add_subplot(gs[0, 1])

    senator_specs = [
        ("Boxer (D-CA, anchor)", "BOXER", 100),
        ("Inhofe (R-OK, anchor)", "INHOFE", 200),
        ("Feingold (D-WI)", "FEINGOLD", 100),
        ("Specter (R-PA)", "SPECTER", 200),
        ("Snowe (R-ME)", "SNOWE", 200),
        ("Jeffords (R-VT)", "JEFFORDS", 200),
        ("McCain (R-AZ)", "McCAIN", 200),
        ("R. Smith (R-NH)", "SMITH, Robert", 200),
    ]
    x_grid = np.linspace(-4.5, 4.5, 450)
    row_h = 1.0
    yticks = []
    ylabels = []

    for r_idx, (disp, kw, pcode) in enumerate(senator_specs):
        s_i = find_senator(names, kw, party_filter=pcode, parties=party)
        y0 = (len(senator_specs) - 1 - r_idx) * row_h

        s_str = x_str[:, s_i]
        s_b1 = x_b1[:, s_i]

        kde_str = gaussian_kde(s_str, bw_method="scott")(x_grid)
        kde_b1 = gaussian_kde(s_b1, bw_method="scott")(x_grid)
        # Normalize each row to peak height ~0.78 so shapes & multimodality are crisp
        kde_str = 0.72 * kde_str / max(np.max(kde_str), 1e-12)
        kde_b1 = 0.72 * kde_b1 / max(np.max(kde_b1), 1e-12)

        ax_rid.axhline(y0, color="#dddddd", lw=0.5, zorder=1)
        # Bayes (k=1) thin dark outline + light grey fill
        ax_rid.fill_between(x_grid, y0, y0 + kde_b1, color=PALETTE["bayes_1"], alpha=0.22, zorder=2)
        ax_rid.plot(
            x_grid, y0 + kde_b1, color=PALETTE["bayes_1"], lw=0.85, ls="--", zorder=3,
            label="Bayes ($k=1$)" if r_idx == 0 else None,
        )
        # STRIDE Q_{z_bar} blue fill + solid curve
        ax_rid.fill_between(x_grid, y0, y0 + kde_str, color=PALETTE["stride"], alpha=0.35, zorder=4)
        ax_rid.plot(
            x_grid, y0 + kde_str, color=PALETTE["stride"], lw=1.15, ls="-", zorder=5,
            label=f"{L['stride']} ({L['tilt']})" if r_idx == 0 else None,
        )

        # Separator between party-line anchors (top 2) and cross-cutting mavericks (bottom 6)
        if r_idx == 1:
            ax_rid.axhline(y0 - 0.16, color="#999999", ls=":", lw=0.7, zorder=1)

        yticks.append(y0 + 0.18)
        ylabels.append(disp)

    ax_rid.axvline(0.0, color="#aaaaaa", ls=":", lw=0.6, zorder=1)
    ax_rid.set_xlim(-4.3, 4.3)
    ax_rid.set_ylim(-0.15, len(senator_specs) * row_h + 0.15)
    ax_rid.set_yticks(yticks)
    ax_rid.set_yticklabels(ylabels, fontsize=5.8)
    ax_rid.set_xlabel(r"Latent ideal point $x_i$ (sign-aligned)")
    ax_rid.set_title(r"(b) Posterior $x_i$ ridges: anchors (top) vs. mavericks")
    style_axes(ax_rid, ygrid=False, xgrid=True)
    ax_rid.legend(loc="upper center", bbox_to_anchor=(0.48, 1.01), fontsize=5.6, ncol=2, handlelength=1.6, columnspacing=0.9, borderpad=0.25)

    pdf_p, png_p = save_figure(fig, "exp_rollcall_senate_pred_diagnostics")
    update_manifest("figures", "plot_6b", {
        "pdf": str(pdf_p.relative_to(ROOT)),
        "png": str(png_p.relative_to(ROOT)),
        "data": "results/paper_plots/rollcall/senate_seed0_pred_diagnostics.npz",
    })


if __name__ == "__main__":
    main()
