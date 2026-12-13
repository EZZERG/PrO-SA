#!/usr/bin/env python3
"""Zero-extra-GPU interpretable fit visualizations across all 3 benchmarks.

Reads exclusively from existing curated files in `results/paper_plots/` (and saved final_bank),
exporting 3 high-insight figures into `figures/paper_plots/{rollcall,movielens,theoph}/`:
  1. `exp_rollcall_senate_fit_anatomy.{pdf,png}` — 2D DW-NOMINATE map sized by STRIDE SD(x_i),
     SD(x_i) vs |dim2| mechanism proof, and held-out P(Yea) defection-rescue scatter.
  2. `exp_movielens_fit_anatomy.{pdf,png}` — Movie-level NLL gain vs rating SD (annotating iconic films),
     bimodal PMF prevalence & NLL on bimodal pairs, and 4 concrete genuinely bimodal 5-star PMFs.
  3. `exp_theoph_all12_subjects_fit.{pdf,png}` — 3x4 grid of all 12 Theophylline patients showing
     exact 80% Highest Predictive Density Regions (disconnected bimodal bands!) vs Tempered Bayes.
"""

from __future__ import annotations

import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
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


def _align_draws(x_draws: np.ndarray, dim1: np.ndarray) -> np.ndarray:
    xd = np.asarray(x_draws, dtype=np.float64)
    if xd.ndim == 3:
        xd = np.squeeze(xd, axis=-1)
    aligned = xd.copy()
    for k in range(aligned.shape[0]):
        if np.corrcoef(aligned[k], dim1)[0, 1] < 0.0:
            aligned[k] = -aligned[k]
    return aligned


# =============================================================================
# 1. Roll-Call Senate Fit Anatomy
# =============================================================================

def make_senate_fit_anatomy(L: dict[str, str]) -> None:
    d = np.load(DATA_ROOT / "rollcall/senate_seed0_pred_diagnostics.npz", allow_pickle=True)
    dim1 = d["leg_dim1"].astype(np.float64)
    dim2 = d["leg_dim2"].astype(np.float64)
    party = d["leg_party"].astype(int)
    names = d["leg_names"]
    y_te = d["y_test"].astype(int)
    p_str = d["pi_stride_n16"].astype(np.float64)
    p_b1 = d["pi_ideal1d"].astype(np.float64)

    x_str = _align_draws(d["x_draws_stride_n16_qz"], dim1)
    x_b1 = _align_draws(d["x_draws_ideal1d"], dim1)
    sd_str = np.std(x_str, axis=0)
    sd_b1 = np.std(x_b1, axis=0)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 2.30),
        gridspec_kw=dict(width_ratios=[1.15, 0.95, 1.0], wspace=0.32, left=0.065, right=0.985, top=0.86, bottom=0.19),
    )

    # ---- Panel A: 2D DW-NOMINATE map sized by STRIDE posterior SD(x_i) ----
    is_dem = party == 100
    is_rep = party == 200
    sizes = 8.0 + 36.0 * (sd_str / np.max(sd_str)) ** 1.4
    ax_a.axhline(0.0, color="#cccccc", ls=":", lw=0.7, zorder=1)
    ax_a.axvline(0.0, color="#cccccc", ls=":", lw=0.7, zorder=1)
    ax_a.scatter(dim1[is_dem], dim2[is_dem], s=sizes[is_dem], c="#257de0", alpha=0.72, edgecolors="#1b4f8c", lw=0.45, zorder=3, label="Democrat")
    ax_a.scatter(dim1[is_rep], dim2[is_rep], s=sizes[is_rep], c="#d9534f", alpha=0.72, edgecolors="#8c1b1b", lw=0.45, zorder=3, label="Republican")

    # Label key off-axis mavericks & anchors (placed cleanly in whitespace with soft halo)
    label_specs = [
        ("FEINGOLD", "Feingold", (-42, -2)),
        ("VOINOVICH", "Voinovich", (14, -7)),
        ("JEFFORDS", "Jeffords", (-40, -6)),
        ("SPECTER", "Specter", (-28, -12)),
        ("SNOWE", "Snowe", (-28, 7)),
        ("SMITH, Robert", "R. Smith", (9, -3)),
        ("BOXER", "Boxer", (-34, -10)),
        ("INHOFE", "Inhofe", (-26, 16)),
    ]
    for kw, short, (dx, dy) in label_specs:
        matches = [i for i, nm in enumerate(names) if kw.lower() in str(nm).lower()]
        if matches:
            idx = matches[0]
            ax_a.annotate(
                short, (dim1[idx], dim2[idx]), textcoords="offset points", xytext=(dx, dy),
                fontsize=4.7, color="#1a1a1a", zorder=6,
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.6),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=0, shrinkB=2.5),
            )

    ax_a.set_xlim(-0.89, 0.95)
    ax_a.set_ylim(-1.08, 0.98)
    ax_a.set_xlabel("DW-NOMINATE dim 1 (left–right)")
    ax_a.set_ylabel("DW-NOMINATE dim 2 (cross-cutting)")
    ax_a.set_title(rf"(a) Size = {L['stride']} posterior $\mathrm{{SD}}(x_i)$")
    style_axes(ax_a, ygrid=True, xgrid=True)
    ax_a.legend(loc="upper left", fontsize=4.8, markerscale=0.75, handletextpad=0.25, borderpad=0.2)

    # ---- Panel B: Posterior SD(x_i) vs |dim2| (Mechanism proof) ----
    r_str = float(np.corrcoef(sd_str, np.abs(dim2))[0, 1])
    r_b1 = float(np.corrcoef(sd_b1, np.abs(dim2))[0, 1])
    ax_b.scatter(np.abs(dim2), sd_b1, s=9, color=PALETTE["bayes_1"], alpha=0.55, marker="x", lw=0.7, zorder=2, label=rf"Bayes ($k=1$, $r={r_b1:+.2f}$)")
    ax_b.scatter(np.abs(dim2), sd_str, s=11, color=PALETTE["stride"], alpha=0.68, edgecolors="white", lw=0.25, zorder=3, label=rf"{L['stride']} ($r={r_str:+.2f}$)")
    # Linear trend line for STRIDE
    xs_fit = np.linspace(0.0, 0.98, 50)
    m_sl, b_ic = np.polyfit(np.abs(dim2), sd_str, 1)
    ax_b.plot(xs_fit, m_sl * xs_fit + b_ic, color=PALETTE["stride_dark"], ls="--", lw=1.0, zorder=4)

    ax_b.set_xlim(-0.03, 1.02)
    ax_b.set_ylim(0.0, 4.15)
    ax_b.set_xlabel(r"Missing 2nd dimension $|\mathrm{dim2}_i|$")
    ax_b.set_ylabel(r"Posterior spread $\mathrm{SD}(x_i)$")
    ax_b.set_title("(b) 1D spread tracks missing dim 2")
    style_axes(ax_b, ygrid=True, xgrid=True)
    ax_b.legend(loc="upper left", fontsize=4.8, handletextpad=0.25, borderpad=0.22)

    # ---- Panel C: Held-out predicted P(Yea): STRIDE vs Bayes (k=1) highlighting rescued shocks ----
    nll_b1 = -np.log(np.clip(np.where(y_te == 1, p_b1, 1.0 - p_b1), 1e-12, 1.0))
    nll_str = -np.log(np.clip(np.where(y_te == 1, p_str, 1.0 - p_str), 1e-12, 1.0))
    gain = nll_b1 - nll_str
    shock = gain > 1.0  # votes where STRIDE saves > 1.0 nat over Bayes k=1!

    ax_c.plot([0, 1], [0, 1], color=PALETTE["exact"], ls=":", lw=0.75, alpha=0.6, zorder=1)
    rng = np.random.default_rng(0)
    bg_idx = rng.choice(np.where(~shock)[0], size=min(2500, int((~shock).sum())), replace=False)
    ax_c.scatter(p_b1[bg_idx], p_str[bg_idx], s=3, color="#aaaaaa", alpha=0.28, linewidths=0, zorder=2, label="Typical votes")
    ax_c.scatter(p_b1[shock], p_str[shock], s=11, color="#d62728", alpha=0.80, edgecolors="white", lw=0.2, zorder=4, label=rf"Saved $>1$ nat ($n={int(shock.sum())}$)")

    ax_c.set_xlim(-0.02, 1.02)
    ax_c.set_ylim(-0.02, 1.02)
    ax_c.set_xlabel(r"Bayes ($k=1$) predicted $P(\mathrm{Yea})$")
    ax_c.set_ylabel(rf"{L['stride']} predicted $P(\mathrm{{Yea}})$")
    ax_c.set_title("(c) Hedging Bayes overconfident shocks")
    style_axes(ax_c, ygrid=True, xgrid=True)
    ax_c.legend(loc="upper left", fontsize=4.7, handletextpad=0.2, borderpad=0.2)

    p = save_figure(fig, "exp_rollcall_senate_fit_anatomy")
    update_manifest("figures", "fit_anatomy_senate", {"pdf": str(p[0].relative_to(ROOT)), "png": str(p[1].relative_to(ROOT))})


# =============================================================================
# 2. MovieLens-1M Fit Anatomy (Movie-level map + Bimodality rescue + 4 bimodal PMFs)
# =============================================================================

def _bimodal_mask(P: np.ndarray, min_dip: float = 0.02) -> np.ndarray:
    bm = np.zeros(len(P), dtype=bool)
    for c in (1, 2, 3):
        bm |= (np.max(P[:, :c], axis=1) > P[:, c] + min_dip) & (np.max(P[:, c + 1 :], axis=1) > P[:, c] + min_dip)
    return bm


def make_movielens_fit_anatomy(L: dict[str, str]) -> None:
    d = np.load(DATA_ROOT / "movielens/lam1_seed0_selective_uncert.npz", allow_pickle=True)
    test_j = d["test_j"].astype(int)
    test_y = d["test_y"].astype(int)
    movie_sd = d["movie_sd"].astype(np.float64)
    movie_cnt = d["movie_cnt"].astype(int)
    titles = d["movie_titles"]

    p_b2 = d["P_bayes_d2"].astype(np.float64)
    p_b2f = d["P_bayes_d2_flex"].astype(np.float64)
    p_b10 = d["P_bayes_d10_flex"].astype(np.float64)
    p_str = d["P_stride_N16"].astype(np.float64)
    p_str1 = d["P_stride_N1"].astype(np.float64) if "P_stride_N1" in d.files else None

    idx = np.arange(len(test_y))
    nll_b2 = -np.log(np.clip(p_b2[idx, test_y - 1], 1e-12, 1.0))
    nll_b2f = -np.log(np.clip(p_b2f[idx, test_y - 1], 1e-12, 1.0))
    nll_b10 = -np.log(np.clip(p_b10[idx, test_y - 1], 1e-12, 1.0))
    nll_str = -np.log(np.clip(p_str[idx, test_y - 1], 1e-12, 1.0))

    bm_str = _bimodal_mask(p_str, 0.02)
    bm_b2f = _bimodal_mask(p_b2f, 0.02)
    bm_b10 = _bimodal_mask(p_b10, 0.02)

    print(
        f"[MovieLens Bimodal subset n={bm_str.sum()}] Realized NLL: "
        f"STRIDE={nll_str[bm_str].mean():.4f} | Bayes D10={nll_b10[bm_str].mean():.4f} | "
        f"Bayes D2 Flex={nll_b2f[bm_str].mean():.4f} | Bayes D2={nll_b2[bm_str].mean():.4f}",
        flush=True,
    )

    fig = plt.figure(figsize=(FULL_WIDTH_W, 4.25))
    gs = gridspec.GridSpec(
        2, 1, height_ratios=[1.15, 0.92], hspace=0.62,
        left=0.075, right=0.985, top=0.935, bottom=0.095,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.25, 1.0], wspace=0.30)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1, 0], wspace=0.14)

    # ---- Panel A: Movie-level NLL gain vs Empirical Rating SD, colored by bimodal fraction ----
    ax_a = fig.add_subplot(gs_top[0, 0])
    pop_js = np.where(movie_cnt >= 350)[0]
    m_sd_p, m_gain_p, m_bm_p, m_titles_p = [], [], [], []
    for j in pop_js:
        mj = test_j == j
        if np.sum(mj) < 40:
            continue
        m_sd_p.append(movie_sd[j])
        m_gain_p.append(float(np.mean(nll_b2f[mj] - nll_str[mj])))
        m_bm_p.append(float(np.mean(bm_str[mj])) * 100.0)
        m_titles_p.append(str(titles[j]))
    m_sd_p = np.asarray(m_sd_p); m_gain_p = np.asarray(m_gain_p); m_bm_p = np.asarray(m_bm_p)

    ax_a.axhline(0.0, color="#aaaaaa", ls=":", lw=0.7, zorder=1)
    sc = ax_a.scatter(m_sd_p, m_gain_p, c=np.clip(m_bm_p, 0, 20), cmap="plasma", s=13, alpha=0.80, edgecolors="white", lw=0.25, zorder=3)
    cb = fig.colorbar(sc, ax=ax_a, pad=0.02, aspect=18)
    cb.set_label("% bimodal PMFs", fontsize=5.3)
    cb.ax.tick_params(labelsize=5.0)

    # Annotate iconic movies across consensus -> polarizing spectrum (clean whitespace offsets)
    film_annots = [
        ("Godfather, The (1972)", "The Godfather", (-22, 32)),
        ("Fight Club", "Fight Club", (-48, 18)),
        ("Eyes Wide Shut", "Eyes Wide Shut", (-58, 24)),
        ("Blair Witch", "Blair Witch", (-24, 26)),
        ("South Park", "South Park", (-52, 4)),
        ("Rocky Horror", "Rocky Horror", (-54, -14)),
        ("Dumb & Dumber", "Dumb & Dumber", (-46, -24)),
    ]
    for kw, short, (dx, dy) in film_annots:
        hits = [k for k, t in enumerate(m_titles_p) if kw.lower() in t.lower()]
        if hits:
            k = hits[0]
            ax_a.annotate(
                short, (m_sd_p[k], m_gain_p[k]), textcoords="offset points", xytext=(dx, dy),
                fontsize=4.6, color="#1a1a1a", zorder=6,
                bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=0.6),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=0, shrinkB=2.5),
            )

    ax_a.set_ylim(-0.125, 0.325)
    ax_a.set_xlabel("Movie empirical rating SD (consensus $\\rightarrow$ polarizing)")
    ax_a.set_ylabel(r"NLL gain vs. Bayes ($D=2$, learnt $\sigma_0$)")
    ax_a.set_title(rf"(a) Per-movie fit gain ({len(m_sd_p)} popular films, $\geq 350$ ratings)")
    style_axes(ax_a, ygrid=True, xgrid=True)

    # ---- Panel B: Realized NLL specifically on the 4,244 bimodal test pairs! ----
    ax_b = fig.add_subplot(gs_top[0, 1])
    b_labels = [
        f"{L['stride']}\n($D=2, N=16$)",
        r"Bayes" + "\n" + r"($D=10$, learnt $\sigma_0$)",
        r"Bayes" + "\n" + r"($D=2$, learnt $\sigma_0$)",
        r"Bayes" + "\n" + r"($D=2$, fixed $\sigma_0$)",
    ]
    b_nlls = [
        float(nll_str[bm_str].mean()),
        float(nll_b10[bm_str].mean()),
        float(nll_b2f[bm_str].mean()),
        float(nll_b2[bm_str].mean()),
    ]
    b_bm_pct = [float(bm_str.mean() * 100), float(bm_b10.mean() * 100), float(bm_b2f.mean() * 100), float(_bimodal_mask(p_b2, 0.02).mean() * 100)]
    b_cols = [PALETTE["stride"], PALETTE["bayes_2"], PALETTE["bayes_flex"], PALETTE["bayes_1"]]
    x_b = np.arange(len(b_labels))
    bars = ax_b.bar(x_b, b_nlls, color=b_cols, width=0.58, edgecolor="white", lw=0.6, zorder=3)
    for bi, (bar, v, pct) in enumerate(zip(bars, b_nlls, b_bm_pct)):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}\n({pct:.2f}% bm)", ha="center", va="bottom", fontsize=4.8, color="#222222")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(b_labels, fontsize=5.1)
    ax_b.set_ylim(1.0, max(b_nlls) + 0.26)
    ax_b.set_ylabel("Held-out NLL on bimodal pairs")
    ax_b.set_title(rf"(b) NLL on {L['stride']}'s {int(bm_str.sum()):,} bimodal pairs (4.3%)")
    style_axes(ax_b, ygrid=True)

    # ---- Bottom Row (c1-c4): 1 Consensus sharp unimodal vs 3 Polarizing genuinely bimodal PMFs ----
    # Selected deterministically from seed0 held-out test set to illustrate both regimes:
    #   c1: Consensus classic (The Godfather, SD=0.77, true=5*) -> STRIDE matches Bayes sharply
    #   c2-c4: Polarizing cult hits (Dumb & Dumber, Blair Witch, Rocky Horror) -> STRIDE splits 1*/5*, Bayes peaks at 3*
    chosen_specs = [
        (1145,  "Consensus: The Godfather"),
        (27243, "Polarizing: Dumb & Dumber"),
        (63923, "Polarizing: Blair Witch"),
        (88597, "Polarizing: Rocky Horror"),
    ]

    stars = np.arange(1, 6)
    w = 0.25
    bot_handles, bot_labels = None, None
    for pi, (obs_idx, label_title) in enumerate(chosen_specs):
        ax = fig.add_subplot(gs_bot[0, pi])
        mj = int(test_j[obs_idx])
        yt = int(test_y[obs_idx])

        ax.axvspan(yt - 0.45, yt + 0.45, color="#fff3cd", alpha=0.85, zorder=0)
        ax.bar(stars - w, p_b2f[obs_idx], width=w, color=PALETTE["bayes_flex"], label=r"Bayes ($D=2$, learnt $\sigma_0$)", zorder=3)
        ax.bar(stars,     p_str[obs_idx], width=w, color=PALETTE["stride"],     label=f"{L['stride']} ($D=2, N=16$)", zorder=4)
        ax.bar(stars + w, p_b10[obs_idx], width=w, color=PALETTE["bayes_2"],    label=r"Bayes ($D=10$, learnt $\sigma_0$)", zorder=3)

        ax.set_xticks(stars)
        ax.set_xticklabels([f"{s}★" if s == yt else f"{s}" for s in stars], fontsize=5.6)
        ax.set_ylim(0.0, 0.70)
        ax.set_xlabel("Star rating", fontsize=5.8)
        if pi == 0:
            ax.set_ylabel(r"Predictive PMF $P_Q(r \mid i, j)$", fontsize=5.8)
            bot_handles, bot_labels = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"(c{pi+1}) {label_title}\n(SD={movie_sd[mj]:.2f}, true={yt}★)", fontsize=5.4, pad=2.5)
        style_axes(ax, ygrid=True)

    # Place shared bottom-row legend cleanly in the inter-row whitespace
    fig.legend(
        bot_handles, bot_labels,
        loc="center", bbox_to_anchor=(0.53, 0.445),
        ncol=3, fontsize=5.4, frameon=False, handlelength=1.3, columnspacing=1.5,
    )

    p = save_figure(fig, "exp_movielens_fit_anatomy")
    update_manifest("figures", "fit_anatomy_movielens", {"pdf": str(p[0].relative_to(ROOT)), "png": str(p[1].relative_to(ROOT))})


# =============================================================================
# 3. Theophylline All-12-Subjects Fitted 80% HDR (Disconnected Bimodal Regions!)
# =============================================================================

def make_theoph_all12_fit(L: dict[str, str]) -> None:
    d = np.load(DATA_ROOT / "theoph/posterior_predictive_seed10.npz")
    df_loso = pd.read_csv(DATA_ROOT / "theoph/loso_per_subject.csv")

    subj_t = d["subject_time"]      # (12, 10)
    subj_y = d["subject_conc"]      # (12, 10)
    subj_dose = d["subject_dose"]   # (12,)
    sigma_obs = float(d["sigma_obs"])
    th_nls = d["theta_nls_bateman"] # (12, 3)
    ka_nls = np.exp(th_nls[:, 0])
    dr_str = d["draws_stride_n1"]   # (2500, 3)
    dr_tb = d["draws_temp_bayes"]   # (2500, 3)

    piv = df_loso.pivot(index="subject_id", columns="method", values="nll_mean")
    order = np.argsort(ka_nls)  # slow -> rapid absorbers

    # Dense early-time grid captures rapid absorption peak smoothly without stair-stepping
    tau_g = np.unique(np.concatenate([np.linspace(0.05, 2.5, 80), np.linspace(2.5, 25.0, 70)]))
    y_g = np.linspace(-0.5, 14.0, 200)
    dy = float(y_g[1] - y_g[0])
    inv_s = 1.0 / sigma_obs
    norm_c = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_obs)

    def _hdr80_mask_2d(draws: np.ndarray, dose: float) -> np.ndarray:
        """Return boolean mask (len(tau_g), len(y_g)) inside exact 80% HDR at each time tau."""
        C = predict_bateman_grid_single_subject(draws, tau_g, dose)  # (R, T)
        mask = np.zeros((len(tau_g), len(y_g)), dtype=np.float64)
        for ti in range(len(tau_g)):
            z = (y_g[None, :] - C[:, ti : ti + 1]) * inv_s
            p = norm_c * np.mean(np.exp(-0.5 * z * z), axis=0)
            m = p * dy
            m /= max(float(np.sum(m)), 1e-30)
            ord_p = np.argsort(-p)
            cs = np.cumsum(m[ord_p])
            k80 = int(np.searchsorted(cs, 0.80))
            in_hdr = np.zeros_like(p)
            in_hdr[ord_p[: k80 + 1]] = 1.0
            mask[ti] = in_hdr
        return mask

    fig, axes = plt.subplots(
        3, 4, figsize=(FULL_WIDTH_W, 4.30), sharex=True, sharey=True,
        gridspec_kw=dict(wspace=0.12, hspace=0.30, left=0.065, right=0.985, top=0.865, bottom=0.09),
    )

    for plot_i, s_idx in enumerate(order):
        ax = axes[plot_i // 4, plot_i % 4]
        sid = int(s_idx) + 1
        dose = float(subj_dose[s_idx])
        ka = float(ka_nls[s_idx])
        is_rapid = ka > 3.0

        m_str = _hdr80_mask_2d(dr_str, dose)
        m_tb = _hdr80_mask_2d(dr_tb, dose)

        # Plot exact 80% HDR contours (handles disconnected bimodal bands cleanly!)
        ax.contourf(tau_g, y_g, m_str.T, levels=[0.5, 1.5], colors=[PALETTE["stride"]], alpha=0.26, zorder=1)
        ax.contour(tau_g, y_g, m_str.T, levels=[0.5], colors=[PALETTE["stride"]], linewidths=0.75, zorder=2)
        ax.contourf(tau_g, y_g, m_tb.T, levels=[0.5, 1.5], colors=[PALETTE["bayes_1"]], alpha=0.22, zorder=2)
        ax.contour(tau_g, y_g, m_tb.T, levels=[0.5], colors=[PALETTE["bayes_1"]], linewidths=0.70, linestyles="--", zorder=3)

        pt_col = "#d62728" if is_rapid else "#191919"
        pt_mk = "D" if is_rapid else "o"
        ax.scatter(subj_t[s_idx], subj_y[s_idx], s=11 if is_rapid else 9, color=pt_col, marker=pt_mk, edgecolors="white", lw=0.25, zorder=5)

        nll_s = float(piv.loc[sid, "STRIDE (N=1)"])
        nll_t = float(piv.loc[sid, "PP-MCMC (N=1)"])
        ttl_col = "#b03a2e" if is_rapid else "#111111"
        ax.set_title(rf"S{sid} ($\hat k_a={ka:.1f}$) | {nll_s:.2f} vs {nll_t:.2f}", fontsize=5.3, color=ttl_col, pad=2.0)
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(0.0, 12.8)
        style_axes(ax, ygrid=True)
        if plot_i // 4 == 2:
            ax.set_xlabel(r"Time $\tau$ (h)", fontsize=6.0)
        if plot_i % 4 == 0:
            ax.set_ylabel(r"Conc. $y$ (mg/L)", fontsize=6.0)

    # Top shared legend
    h1 = plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["stride"], alpha=0.30, edgecolor=PALETTE["stride"], lw=0.8, label=rf"{L['stride']} ($N=1$) 80% HDR")
    h2 = plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["bayes_1"], alpha=0.25, edgecolor=PALETTE["bayes_1"], ls="--", lw=0.8, label="Tempered Bayes 80% HDR")
    h3 = plt.Line2D([], [], marker="o", ls="none", color="#191919", ms=3.5, label="Typical subj. obs.")
    h4 = plt.Line2D([], [], marker="D", ls="none", color="#d62728", ms=3.5, label=r"Rapid absorber ($k_a>3$)")
    fig.legend(handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.52, 0.988), ncol=4, fontsize=5.6, frameon=False)
    fig.suptitle(r"All 12 Theophylline Patients: Exact 80% Highest Predictive Density Regions (title: LOSO NLL STRIDE vs. Temp. Bayes)", y=0.930, fontsize=6.4)

    p = save_figure(fig, "exp_theoph_all12_subjects_fit")
    update_manifest("figures", "fit_anatomy_theoph_all12", {"pdf": str(p[0].relative_to(ROOT)), "png": str(p[1].relative_to(ROOT))})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()
    apply_icml_style()
    L = labels_dict(args.method_name)

    make_senate_fit_anatomy(L)
    make_movielens_fit_anatomy(L)
    make_theoph_all12_fit(L)


if __name__ == "__main__":
    main()
