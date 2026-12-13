#!/usr/bin/env python3
"""Plot 3 — Theophylline (Sec. 5.1, Log score, lambda=sqrt(120)): Posterior & Predictive Densities
(No plain contiguous 90% CI ribbon).

Generates BOTH candidate variants from `results/paper_plots/theoph/posterior_predictive_seed10.npz`:
  - Variant A (`figures/exp_theoph_posterior_predictive_spaghetti.{pdf,png}`):
      Panel A: Spaghetti trajectory draws C(tau; theta) + observed subject points (rapid vs typical)
      Panel B: 1D posterior predictive density slices at early absorption (0.6h) & peak (2.5h) + rug
      Panel C: Marginal posterior density q(log k_a) with rapid-absorber threshold log(3.0)
  - Variant B (`figures/exp_theoph_posterior_predictive_density.{pdf,png}`):
      Panel A & B: Side-by-side 2D predictive density heatmaps p_Q(y | tau) for STRIDE (N=1) vs PP-MCMC (N=1)
      Panel C: Marginal posterior density q(log k_a)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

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
from theoph_analysis.loso_individualisation import predict_bateman_grid_single_subject


def _draw_ka_marginal(ax: plt.Axes, d: np.lib.npyio.NpzFile, L: dict[str, str], title: str) -> None:
    ka_nodes = d["ka_nodes"]
    m_qs = d["marg_ka_qstar"]
    m_st = d["marg_ka_stride_n1"]
    m_tb = d["marg_ka_temp_bayes"]
    m_ts = d["marg_ka_two_stage"]

    thresh = math.log(3.0)
    ax.axvline(thresh, color="#888888", ls=":", lw=0.8, zorder=1)
    ax.fill_between(ka_nodes, 0, m_st, where=(ka_nodes >= thresh), color=PALETTE["stride"], alpha=0.22, zorder=2)

    ax.plot(ka_nodes, m_qs, color=PALETTE["exact"], ls="-", lw=1.2, label=L["exact"], zorder=5)
    ax.plot(ka_nodes, m_st, color=PALETTE["stride"], ls="--", lw=1.25, label=f"{L['stride']} ($N=1$)", zorder=6)
    ax.plot(ka_nodes, m_tb, color=PALETTE["bayes_1"], ls="-.", lw=1.15, label="Tempered Bayes", zorder=4)
    ax.plot(ka_nodes, m_ts, color=PALETTE["two_stage"], ls=":", lw=1.05, label="Two-stage Gauss.", zorder=3)

    w_qs = float(d["w_A_qstar"])
    w_st = float(d["w_A_stride_n1"])
    w_tb = float(d["w_A_temp_bayes"])
    ymax_c = max(float(np.max(m_qs)), float(np.max(m_tb)), float(np.max(m_ts)))
    ax.text(
        0.97, 0.96,
        f"Rapid ($k_a>3$):\n$w^\\star={w_qs:.3f}$\n{L['stride']}: ${w_st:.3f}$\nTemp. B.: ${w_tb:.3f}$",
        transform=ax.transAxes,
        fontsize=4.9, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xlim(-1.55, 2.75)
    ax.set_ylim(0.0, ymax_c * 1.25)
    ax.set_xlabel(r"$\log k_a$ ($\log \mathrm{h}^{-1}$)")
    ax.set_ylabel(r"Marginal density $q(\log k_a)$")
    ax.set_title(title)
    style_axes(ax, ygrid=True)
    ax.legend(loc="upper left", fontsize=4.6, handlelength=1.35, borderpad=0.20, labelspacing=0.16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    d = np.load(DATA_ROOT / "theoph/posterior_predictive_seed10.npz")
    med_dose = float(d["med_dose"])
    subj_t = d["subject_time"]      # (12, 10)
    subj_y = d["subject_conc"]      # (12, 10)
    subj_dose = d["subject_dose"]   # (12,)
    th_nls = d["theta_nls_bateman"] # (12, 3)
    rapid_mask = np.exp(th_nls[:, 0]) > 3.0  # rapid absorbers k_a > 3 h^-1

    # Dose-normalised observed concentrations at median dose for clean visual overlay
    y_norm = subj_y * (med_dose / subj_dose[:, None])

    # =========================================================================
    # Variant A: Spaghetti Trajectories + 1D Predictive Slices + log k_a Marginal
    # =========================================================================
    fig_a = plt.figure(figsize=(FULL_WIDTH_W, 2.25))
    gs_a = gridspec.GridSpec(
        1, 3, width_ratios=[1.25, 1.05, 1.05], wspace=0.28,
        left=0.07, right=0.985, top=0.87, bottom=0.19,
    )

    # Panel A: Spaghetti trajectory draws
    ax0 = fig_a.add_subplot(gs_a[0, 0])
    tau_fine = np.linspace(0.0, 25.0, 200)
    rng = np.random.default_rng(7)
    n_curves = 130
    dr_str = d["draws_stride_n1"][rng.choice(len(d["draws_stride_n1"]), n_curves, replace=False)]
    dr_pp = d["draws_pp_n1"][rng.choice(len(d["draws_pp_n1"]), n_curves, replace=False)]
    C_str = predict_bateman_grid_single_subject(dr_str, tau_fine, med_dose)
    C_pp = predict_bateman_grid_single_subject(dr_pp, tau_fine, med_dose)

    for k in range(n_curves):
        ax0.plot(tau_fine, C_pp[k], color=PALETTE["bayes_1"], alpha=0.12, lw=0.55, zorder=2)
    for k in range(n_curves):
        ax0.plot(tau_fine, C_str[k], color=PALETTE["stride"], alpha=0.12, lw=0.55, zorder=3)

    # Legend proxies for spaghetti
    ax0.plot([], [], color=PALETTE["stride"], lw=1.3, label=f"{L['stride']} ($N=1$)")
    ax0.plot([], [], color=PALETTE["bayes_1"], lw=1.3, label="Tempered Bayes")

    # Overlay observed points: typical vs rapid absorbers
    ax0.scatter(
        subj_t[~rapid_mask].ravel(), y_norm[~rapid_mask].ravel(),
        s=7, color="#555555", alpha=0.55, linewidths=0, zorder=4, label="Typical subj.",
    )
    ax0.scatter(
        subj_t[rapid_mask].ravel(), y_norm[rapid_mask].ravel(),
        s=12, color="#d62728", marker="D", edgecolors="white", linewidths=0.3, zorder=5,
        label=r"Rapid ($k_a > 3$)",
    )
    # Mark slice times
    for stau in d["slice_taus"]:
        ax0.axvline(float(stau), color="#999999", ls=":", lw=0.6, zorder=1)

    ax0.set_xlim(0.0, 25.0)
    ax0.set_ylim(0.0, 12.8)
    ax0.set_xlabel(r"Time $\tau$ (h)")
    ax0.set_ylabel(r"Dose-norm. conc. $C(\tau)$ (mg/L)")
    ax0.set_title(r"(a) Trajectory draws $C(\tau;\theta)$")
    style_axes(ax0, ygrid=True)
    ax0.legend(loc="upper right", fontsize=5.1, handlelength=1.4, borderpad=0.25, labelspacing=0.2)

    # Panel B: 1D Predictive Density Slices (stacked 2x1 inside middle column)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_a[0, 1], hspace=0.34)
    y_grid = d["y_grid"]
    slice_taus = d["slice_taus"]
    slice_windows = [(0.2, 0.9), (1.8, 3.6)]
    slice_titles = [r"(b1) Early ($\tau = 0.6\,\mathrm{h}$)", r"(b2) Peak ($\tau = 2.5\,\mathrm{h}$)"]
    for si in range(2):
        axb = fig_a.add_subplot(gs_b[si, 0])
        axb.plot(y_grid, d["slice_qstar"][si], color=PALETTE["exact"], ls="-", lw=1.1, label=L["exact"], zorder=5)
        axb.plot(y_grid, d["slice_stride_n1"][si], color=PALETTE["stride"], ls="--", lw=1.2, label=f"{L['stride']} ($N=1$)", zorder=6)
        axb.plot(y_grid, d["slice_pp_n1"][si], color=PALETTE["bayes_1"], ls="-.", lw=1.1, label="Tempered Bayes", zorder=4)
        axb.plot(y_grid, d["slice_two_stage"][si], color=PALETTE["two_stage"], ls=":", lw=1.0, label="Two-stage", zorder=3)

        # Rug ticks of observed concentrations near this slice time
        lo_t, hi_t = slice_windows[si]
        in_win_typ = (subj_t[~rapid_mask] >= lo_t) & (subj_t[~rapid_mask] <= hi_t)
        in_win_rap = (subj_t[rapid_mask] >= lo_t) & (subj_t[rapid_mask] <= hi_t)
        ymax = max(float(np.max(d["slice_pp_n1"][si])), float(np.max(d["slice_qstar"][si]))) * 1.14
        for yv in y_norm[~rapid_mask][in_win_typ]:
            axb.plot([yv, yv], [0.0, ymax * 0.09], color="#555555", lw=0.7, alpha=0.8, zorder=7)
        for yv in y_norm[rapid_mask][in_win_rap]:
            axb.plot([yv, yv], [0.0, ymax * 0.14], color="#d62728", lw=1.1, zorder=8)

        axb.set_xlim(0.0, 12.5)
        axb.set_ylim(0.0, ymax)
        axb.set_title(slice_titles[si], fontsize=6.3, pad=2.5)
        axb.set_ylabel(r"$p_Q(y\mid\tau)$", fontsize=5.8)
        if si == 0:
            axb.tick_params(labelbottom=False)
        else:
            axb.set_xlabel(r"Concentration $y$ (mg/L)")
        style_axes(axb, ygrid=True)

    # Panel C: Marginal density q(log k_a)
    axc = fig_a.add_subplot(gs_a[0, 2])
    _draw_ka_marginal(axc, d, L, r"(c) Marginal $q(\log k_a)$")

    p_spag = save_figure(fig_a, "exp_theoph_posterior_predictive_spaghetti")

    # =========================================================================
    # Variant B: Side-by-Side 2D Predictive Density Heatmaps + log k_a Marginal
    # =========================================================================
    fig_b = plt.figure(figsize=(FULL_WIDTH_W, 2.20))
    gs_bv = gridspec.GridSpec(
        1, 3, width_ratios=[1.1, 1.1, 1.05], wspace=0.25,
        left=0.07, right=0.985, top=0.86, bottom=0.20,
    )
    tau_g = d["tau_grid"]
    y_g = d["y_grid"]
    vmax = max(float(np.percentile(d["dens2d_stride_n1"], 99.5)), float(np.percentile(d["dens2d_pp_n1"], 99.5)))

    hm_specs = [
        (0, d["dens2d_stride_n1"], f"(a) {L['stride']} ($N=1$) predictive density", "Blues"),
        (1, d["dens2d_temp_bayes"], "(b) Tempered Bayes predictive density", "Greys"),
    ]
    for ci, grid2d, ttl, cmap in hm_specs:
        axh = fig_b.add_subplot(gs_bv[0, ci])
        axh.imshow(
            grid2d.T, origin="lower", aspect="auto",
            extent=[tau_g[0], tau_g[-1], y_g[0], y_g[-1]],
            cmap=cmap, vmin=0.0, vmax=vmax, interpolation="bilinear", zorder=1,
        )
        # Subtle contour lines so multimodal ridges & valleys pop out
        levels = np.linspace(vmax * 0.08, vmax * 0.85, 5)
        axh.contour(
            tau_g, y_g, grid2d.T, levels=levels,
            colors=["#222222"], linewidths=0.45, alpha=0.45, zorder=2,
        )
        axh.scatter(
            subj_t[~rapid_mask].ravel(), y_norm[~rapid_mask].ravel(),
            s=6, color="#333333", alpha=0.55, linewidths=0, zorder=3,
        )
        axh.scatter(
            subj_t[rapid_mask].ravel(), y_norm[rapid_mask].ravel(),
            s=11, color="#d62728", marker="D", edgecolors="white", linewidths=0.3, zorder=4,
            label=r"Rapid ($k_a>3$)" if ci == 0 else None,
        )
        axh.set_xlim(0.0, 25.0)
        axh.set_ylim(0.0, 12.8)
        axh.set_xlabel(r"Time $\tau$ (h)")
        if ci == 0:
            axh.set_ylabel(r"Concentration $y$ (mg/L)")
            axh.legend(loc="upper right", fontsize=5.3, handletextpad=0.3, borderpad=0.25)
        else:
            axh.tick_params(labelleft=False)
        axh.set_title(ttl)
        style_axes(axh, ygrid=False)

    axc2 = fig_b.add_subplot(gs_bv[0, 2])
    _draw_ka_marginal(axc2, d, L, r"(c) Marginal $q(\log k_a)$")

    p_dens = save_figure(fig_b, "exp_theoph_posterior_predictive_density")

    update_manifest("figures", "plot_3", {
        "spaghetti": str(p_spag[0].relative_to(ROOT)),
        "density_heatmap": str(p_dens[0].relative_to(ROOT)),
        "data": "results/paper_plots/theoph/posterior_predictive_seed10.npz",
    })


if __name__ == "__main__":
    main()
