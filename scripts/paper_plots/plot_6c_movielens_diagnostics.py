#!/usr/bin/env python3
"""Plot 6c — MovieLens-1M (Sec. 5.3, lambda=n): Selective Uncertainty, Calibration & Example PMFs.

Reads exclusively from `results/paper_plots/movielens/lam1_seed0_selective_uncert.npz`
(and optionally overlays `STRIDE (N=1)` once available in the NPZ).

Saves:
  - `figures/exp_movielens_selective_uncertainty.{pdf,png}` (by movie rating SD)
  - `figures/exp_movielens_selective_uncertainty_by_user.{pdf,png}` (sibling by user rating count)
  - `figures/exp_movielens_calibration.{pdf,png}` (5-star reliability + multi-alpha coverage)
  - `figures/exp_movielens_example_pmfs.{pdf,png}` (4 concrete held-out (user, movie) 5-star PMFs)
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


def per_obs_nll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    idx = np.arange(len(y))
    p_true = np.clip(P[idx, y - 1], 1e-12, 1.0)
    return -np.log(p_true)


def per_obs_entropy(P: np.ndarray) -> np.ndarray:
    Pc = np.clip(P, 1e-12, 1.0)
    return -np.sum(Pc * np.log(Pc), axis=-1)


def exact_rpit_coverage(P: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Exact non-randomized (Rao-Blackwellized) central alpha coverage for discrete 1..5 ratings."""
    cdf = np.cumsum(P, axis=-1)
    idx = np.arange(len(y))
    f_hi = cdf[idx, y - 1]
    f_lo = np.where(y > 1, cdf[idx, np.maximum(y - 2, 0)], 0.0)
    width = np.maximum(f_hi - f_lo, 1e-15)
    covs = []
    for a in alphas:
        lo_i = 0.5 * (1.0 - a)
        hi_i = 0.5 * (1.0 + a)
        overlap = np.maximum(0.0, np.minimum(f_hi, hi_i) - np.maximum(f_lo, lo_i))
        covs.append(float(np.mean(overlap / width)))
    return np.asarray(covs, dtype=np.float64)


def exact_hps_coverage_and_size(P: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Rao-Blackwellized Highest-Probability-Set (HPS / discrete HDR) coverage & mean set size.

    Sorts the 5 star categories in descending order of P_Q(r | i,j), so bimodal PMFs (e.g. 1-star & 5-star)
    place both modes in the top set without bridging the low-probability middle valley.
    """
    idx = np.arange(len(y))
    py = P[idx, y - 1][:, None]
    m_above = np.sum(np.where(P > py + 1e-15, P, 0.0), axis=-1)
    m_eq = np.sum(np.where(np.abs(P - py) <= 1e-15, P, 0.0), axis=-1)
    Ps = np.sort(P, axis=-1)[:, ::-1]
    cs = np.cumsum(Ps, axis=-1)
    prev = np.concatenate([np.zeros((len(y), 1)), cs[:, :-1]], axis=-1)
    covs, sizes = [], []
    for a in alphas:
        covs.append(float(np.mean(np.clip((a - m_above) / np.maximum(m_eq, 1e-15), 0.0, 1.0))))
        frac = np.clip((a - prev) / np.maximum(Ps, 1e-15), 0.0, 1.0)
        sizes.append(float(np.mean(np.sum(frac, axis=-1))))
    return np.asarray(covs, dtype=np.float64), np.asarray(sizes, dtype=np.float64)


def exact_onesided_pit_cdf(P: np.ndarray, y: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Exact Rao-Blackwellized one-sided PIT CDF P(U <= q) across q in [0, 1]."""
    cdf = np.cumsum(P, axis=-1)
    idx = np.arange(len(y))
    f_hi = cdf[idx, y - 1]
    f_lo = np.where(y > 1, cdf[idx, np.maximum(y - 2, 0)], 0.0)
    width = np.maximum(f_hi - f_lo, 1e-15)
    return np.asarray([float(np.mean(np.clip((q - f_lo) / width, 0.0, 1.0))) for q in qs], dtype=np.float64)


def make_selective_uncertainty_fig(
    bin_vals: np.ndarray,
    bin_xlabel: str,
    bin_labels_hint: tuple[str, str],
    nll_map: dict[str, np.ndarray],
    ent_map: dict[str, np.ndarray],
    L: dict[str, str],
    stem: str,
    n_bins: int = 7,
) -> tuple[Path, Path]:
    edges = np.quantile(bin_vals, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    b_idx = np.clip(np.digitize(bin_vals, edges) - 1, 0, n_bins - 1)
    x_centers = np.array([float(np.mean(bin_vals[b_idx == b])) for b in range(n_bins)])
    x_pos = np.arange(n_bins)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(FULL_WIDTH_W * 0.54, 2.55), sharex=True,
        gridspec_kw=dict(height_ratios=[1.0, 1.15], hspace=0.10, left=0.14, right=0.97, top=0.92, bottom=0.16),
    )

    ref_nll = nll_map["bayes_d2_flex"]
    # Top panel: Mean NLL improvement over Bayes (D=2, learnt sigma_0) [positive = lower NLL = better]
    top_specs = [
        ("stride_16", f"{L['stride']} ($D=2, N=16$)", STYLES["stride"]),
        ("bayes_d10_flex", r"Bayes ($D=10$, learnt $\sigma_0$)", dict(color=PALETTE["bayes_2"], ls="--", marker="d", lw=1.15, ms=3.2, zorder=4)),
    ]
    if "stride_1" in nll_map:
        top_specs.insert(1, ("stride_1", f"{L['stride']} ($D=2, N=1$)", STYLES["stride_nrpt"]))

    ax_top.axhline(0.0, color=PALETTE["bayes_flex"], ls=":", lw=0.85, zorder=1)
    for k, lab, st in top_specs:
        diff = ref_nll - nll_map[k]  # positive = improvement over Bayes D=2 learnt sigma_0
        means = np.array([float(np.mean(diff[b_idx == b])) for b in range(n_bins)])
        ses = np.array([float(np.std(diff[b_idx == b], ddof=1) / np.sqrt(np.sum(b_idx == b))) for b in range(n_bins)])
        ax_top.plot(x_pos, means, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        ax_top.fill_between(x_pos, means - 2 * ses, means + 2 * ses, color=st["color"], alpha=0.15, lw=0)

    ax_top.set_ylabel(r"NLL gain vs. Bayes" + "\n" + r"($D=2$, learnt $\sigma_0$)")
    ax_top.set_title(r"Selective uncertainty on MovieLens-1M ($\lambda = n$)")
    ax_top.set_ylim(-0.005, 0.068)
    style_axes(ax_top, ygrid=True)
    ax_top.legend(loc="lower right", fontsize=5.5, handlelength=1.7, borderpad=0.25, labelspacing=0.2)

    # Bottom panel: Mean predictive entropy per bin
    bot_specs = [
        ("bayes_d2", r"Bayes ($D=2$, fixed $\sigma_0$)", dict(color=PALETTE["bayes_1"], ls=":", marker="x", lw=1.05, ms=3.2, zorder=2)),
        ("bayes_d2_flex", r"Bayes ($D=2$, learnt $\sigma_0$)", dict(color=PALETTE["bayes_flex"], ls="-.", marker="s", lw=1.1, ms=2.8, zorder=3)),
        ("stride_16", f"{L['stride']} ($D=2, N=16$)", STYLES["stride"]),
        ("bayes_d10_flex", r"Bayes ($D=10$, learnt $\sigma_0$)", dict(color=PALETTE["bayes_2"], ls="--", marker="d", lw=1.15, ms=3.2, zorder=4)),
    ]
    if "stride_1" in ent_map:
        bot_specs.insert(3, ("stride_1", f"{L['stride']} ($D=2, N=1$)", STYLES["stride_nrpt"]))

    for k, lab, st in bot_specs:
        ent = ent_map[k]
        means = np.array([float(np.mean(ent[b_idx == b])) for b in range(n_bins)])
        ses = np.array([float(np.std(ent[b_idx == b], ddof=1) / np.sqrt(np.sum(b_idx == b))) for b in range(n_bins)])
        ax_bot.plot(x_pos, means, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        ax_bot.fill_between(x_pos, means - 2 * ses, means + 2 * ses, color=st["color"], alpha=0.14, lw=0)

    ax_bot.set_xticks(x_pos)
    if np.max(x_centers) > 10:
        ax_bot.set_xticklabels([f"{c:.0f}" for c in x_centers])
    else:
        ax_bot.set_xticklabels([f"{c:.2f}" for c in x_centers])
    ax_bot.set_xlabel(f"{bin_xlabel}  ({bin_labels_hint[0]} $\\rightarrow$ {bin_labels_hint[1]})")
    ax_bot.set_ylabel(r"Predictive entropy $H$ (nats)")
    ax_bot.set_ylim(0.82, 1.44)
    style_axes(ax_bot, ygrid=True)
    ax_bot.legend(loc="upper left", fontsize=5.2, ncol=2, handlelength=1.5, columnspacing=0.7, borderpad=0.25, labelspacing=0.2)

    return save_figure(fig, stem)


def make_calibration_fig(
    y: np.ndarray,
    P_map: dict[str, np.ndarray],
    L: dict[str, str],
) -> tuple[Path, Path]:
    fig, (ax_rel, ax_hps, ax_pit) = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 2.05),
        gridspec_kw=dict(wspace=0.30, left=0.065, right=0.985, top=0.86, bottom=0.19),
    )

    specs = [
        ("bayes_d2", r"Bayes ($D=2$)", dict(color=PALETTE["bayes_1"], ls=":", marker="x", lw=1.0, ms=2.8, zorder=2)),
        ("bayes_d2_flex", r"Bayes ($D=2$, learnt $\sigma_0$)", dict(color=PALETTE["bayes_flex"], ls="-.", marker="s", lw=1.05, ms=2.5, zorder=3)),
        ("stride_16", f"{L['stride']} ($D=2, N=16$)", STYLES["stride"]),
        ("bayes_d10_flex", r"Bayes ($D=10$, learnt $\sigma_0$)", dict(color=PALETTE["bayes_2"], ls="--", marker="d", lw=1.1, ms=2.7, zorder=4)),
    ]
    if "stride_1" in P_map:
        specs.insert(3, ("stride_1", f"{L['stride']} ($D=2, N=1$)", STYLES["stride_nrpt"]))

    # Panel A: Categorical 5-star reliability (12 quantile bins pooled over all (i,j,c) probabilities)
    ax_rel.plot([0, 0.72], [0, 0.72], color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)
    y_oh = np.eye(5, dtype=np.float64)[y - 1].reshape(-1)
    for k, lab, st in specs:
        p_flat = P_map[k].astype(np.float64).reshape(-1)
        order = np.argsort(p_flat)
        splits = np.array_split(order, 12)
        pm = np.array([float(np.mean(p_flat[idx])) for idx in splits])
        ym = np.array([float(np.mean(y_oh[idx])) for idx in splits])
        ax_rel.plot(pm, ym, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])

    ax_rel.set_xlim(0.0, 0.72)
    ax_rel.set_ylim(0.0, 0.72)
    ax_rel.set_xlabel(r"Predicted star prob. $P_Q(r \mid i, j)$")
    ax_rel.set_ylabel("Empirical frequency")
    ax_rel.set_title("(a) 5-star categorical reliability")
    style_axes(ax_rel, ygrid=True, xgrid=True)
    ax_rel.legend(loc="upper left", fontsize=4.9, handlelength=1.5, borderpad=0.22, labelspacing=0.18)

    # Panel B: Highest-Probability-Set (HPS / discrete HDR) coverage across alpha in [0.1, 0.95]
    # (plus faint dotted central-PIT comparison for STRIDE to show HPS removes valley-bridging)
    alphas = np.linspace(0.10, 0.95, 18)
    ax_hps.plot([0.08, 0.98], [0.08, 0.98], color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)
    ax_hps.axvline(0.80, color="#aaaaaa", ls="--", lw=0.55, zorder=1)
    idx80 = int(np.argmin(np.abs(alphas - 0.80)))
    for k, lab, st in specs:
        P_k = P_map[k].astype(np.float64)
        cov_hps, sz_hps = exact_hps_coverage_and_size(P_k, y, alphas)
        short_lab = f"{lab.split('(')[0].strip()} (sz={sz_hps[idx80]:.2f})"
        if k == "bayes_d2_flex":
            short_lab = rf"Bayes D2 Flex (sz={sz_hps[idx80]:.2f})"
        elif k == "bayes_d10_flex":
            short_lab = rf"Bayes D10 Flex (sz={sz_hps[idx80]:.2f})"
        elif k == "bayes_d2":
            short_lab = rf"Bayes D2 (sz={sz_hps[idx80]:.2f})"
        elif k == "stride_16":
            short_lab = rf"{L['stride']} N16 (sz={sz_hps[idx80]:.2f})"
        elif k == "stride_1":
            short_lab = rf"{L['stride']} N1 (sz={sz_hps[idx80]:.2f})"
        ax_hps.plot(alphas, cov_hps, label=short_lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], markevery=2, zorder=st["zorder"])

    ax_hps.set_xlim(0.08, 0.98)
    ax_hps.set_ylim(0.08, 0.98)
    ax_hps.set_xlabel(r"Nominal mass $\alpha$ (HPS)")
    ax_hps.set_ylabel("Empirical HPS coverage")
    ax_hps.set_title("(b) Highest-Prob.-Set (discrete HDR)")
    style_axes(ax_hps, ygrid=True, xgrid=True)
    ax_hps.legend(loc="lower right", fontsize=4.6, handlelength=1.4, borderpad=0.22, labelspacing=0.16, title="Mean 80% set size", title_fontsize=4.6)

    # Panel C: Full one-sided PIT CDF F_hat(q) - q deviation across q in [0, 1]
    qs = np.linspace(0.02, 0.98, 25)
    ax_pit.axhline(0.0, color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)
    for k, lab, st in specs:
        P_k = P_map[k].astype(np.float64)
        pit_cdf = exact_onesided_pit_cdf(P_k, y, qs)
        ax_pit.plot(qs, pit_cdf - qs, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], markevery=3, zorder=st["zorder"])

    ax_pit.set_xlim(0.0, 1.0)
    ax_pit.set_ylim(-0.075, 0.075)
    ax_pit.set_xlabel(r"Quantile $q$ (one-sided PIT)")
    ax_pit.set_ylabel(r"PIT CDF error $\hat{F}_U(q) - q$")
    ax_pit.set_title("(c) One-sided PIT uniformity")
    style_axes(ax_pit, ygrid=True, xgrid=True)

    return save_figure(fig, "exp_movielens_calibration")


def make_example_pmfs_fig(
    d: np.lib.npyio.NpzFile,
    P_map: dict[str, np.ndarray],
    L: dict[str, str],
) -> tuple[Path, Path]:
    """Select 4 illustrative held-out (user, movie) pairs and plot 5-star PMFs side by side."""
    test_j = d["test_j"].astype(int)
    test_y = d["test_y"].astype(int)
    movie_sd = d["movie_sd"].astype(np.float64)
    movie_cnt = d["movie_cnt"].astype(int)
    titles = d["movie_titles"]

    p_b2 = P_map["bayes_d2"].astype(np.float64)
    p_b2f = P_map["bayes_d2_flex"].astype(np.float64)
    p_str = P_map["stride_16"].astype(np.float64)
    p_b10 = P_map["bayes_d10_flex"].astype(np.float64)

    nll_b2f = per_obs_nll(p_b2f, test_y)
    nll_str = per_obs_nll(p_str, test_y)
    nll_b10 = per_obs_nll(p_b10, test_y)
    ent_str = per_obs_entropy(p_str)
    ent_b2f = per_obs_entropy(p_b2f)
    sd_obs = movie_sd[test_j]
    cnt_obs = movie_cnt[test_j]

    # Pick 4 clean, well-known movies (cnt >= 300) illustrating 4 distinct regimes:
    # 1. Consensus hit: low SD (<0.80), well-known film with sharp 4-5 star PMF (not 99% degenerate)
    m1 = (cnt_obs >= 800) & (sd_obs <= 0.78) & (test_y == 5) & (p_str[:, 4] >= 0.52) & (p_str[:, 4] <= 0.78)
    if not np.any(m1):
        m1 = (cnt_obs >= 500) & (sd_obs <= 0.80) & (test_y == 5) & (p_str[:, 4] >= 0.50) & (p_str[:, 4] <= 0.82)
    idx1 = int(np.where(m1)[0][np.argmin(sd_obs[m1])]) if np.any(m1) else 0

    # 2. Polarizing cult film: high SD (>1.25), STRIDE widens/hedges where Bayes D=2 is overconfident, beats D=2 Flex
    m2 = (cnt_obs >= 350) & (sd_obs >= 1.25) & ((nll_b2f - nll_str) > 0.45) & (ent_str > ent_b2f + 0.12) & (test_y <= 2)
    if not np.any(m2):
        m2 = (cnt_obs >= 200) & (sd_obs >= 1.20) & ((nll_b2f - nll_str) > 0.25)
    idx2 = int(np.where(m2)[0][np.argmax((nll_b2f - nll_str)[m2])])

    # 3. Surprise / genre-crossing taste conflict: moderate/high SD, realized extreme rating rescued by STRIDE & D=10
    m3 = (cnt_obs >= 300) & (sd_obs >= 1.05) & (test_j != test_j[idx2]) & ((nll_b2f - nll_str) > 0.35) & ((nll_b2f - nll_b10) > 0.20) & (test_y >= 4)
    if not np.any(m3):
        m3 = (cnt_obs >= 200) & (sd_obs >= 1.00) & (test_j != test_j[idx2]) & ((nll_b2f - nll_str) > 0.20)
    idx3 = int(np.where(m3)[0][np.argmax((nll_b2f - nll_str)[m3])])

    # 4. Mid-range divisive movie with broad / skewed PMF where STRIDE captures asymmetric uncertainty
    m4 = (cnt_obs >= 300) & (sd_obs >= 1.15) & (test_j != test_j[idx2]) & (test_j != test_j[idx3]) & (test_y == 3) & ((nll_b2f - nll_str) > 0.15)
    if not np.any(m4):
        m4 = (cnt_obs >= 200) & (sd_obs >= 1.10) & (test_j != test_j[idx2]) & (test_j != test_j[idx3]) & ((nll_b2f - nll_str) > 0.10)
    idx4 = int(np.where(m4)[0][np.argmax((ent_str - ent_b2f)[m4])])

    picks = [
        (idx1, "Consensus hit"),
        (idx2, "Polarizing cult"),
        (idx3, "Taste conflict"),
        (idx4, "Divisive mid-rating"),
    ]

    fig, axes = plt.subplots(
        1, 4, figsize=(FULL_WIDTH_W, 1.95), sharey=True,
        gridspec_kw=dict(wspace=0.14, left=0.065, right=0.99, top=0.77, bottom=0.20),
    )
    stars = np.arange(1, 6)
    w = 0.20
    model_bars = [
        ("Bayes ($D=2$)", p_b2, PALETTE["bayes_1"]),
        (r"Bayes ($D=2$, learnt $\sigma_0$)", p_b2f, PALETTE["bayes_flex"]),
        (f"{L['stride']} ($D=2, N=16$)", p_str, PALETTE["stride"]),
        (r"Bayes ($D=10$, learnt $\sigma_0$)", p_b10, PALETTE["bayes_2"]),
    ]

    for ax, (e_idx, tag) in zip(axes, picks):
        j = test_j[e_idx]
        y_true = test_y[e_idx]
        title = str(titles[j])
        # Strip trailing year in parens if long so title reads cleanly
        if len(title) > 22 and "(" in title:
            title = title.rsplit("(", 1)[0].strip()
        if len(title) > 22:
            title = title[:20].rstrip() + "…"
        # Highlight realized star column
        ax.axvspan(y_true - 0.46, y_true + 0.46, color="#fff3cd", alpha=0.75, zorder=0)
        for m_i, (mlab, P, col) in enumerate(model_bars):
            offset = (m_i - 1.5) * w
            ax.bar(
                stars + offset, P[e_idx], width=w * 0.92, color=col, alpha=0.88,
                edgecolor="white", linewidth=0.3, zorder=3,
                label=mlab if ax is axes[0] else None,
            )
        ax.set_xticks(stars)
        ax.set_xticklabels([f"{s}★" if s == y_true else str(s) for s in stars])
        ax.set_xlabel("Star rating")
        ax.set_title(f"{tag}\n{title} (SD={movie_sd[j]:.2f})", fontsize=5.8, pad=3.5)
        style_axes(ax, ygrid=True)

    axes[0].set_ylabel(r"Predictive PMF $P_Q(r \mid i, j)$")
    axes[0].set_ylim(0, 1.04)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labs, loc="upper center", bbox_to_anchor=(0.52, 0.99),
        ncol=4, fontsize=5.8, frameon=False, handlelength=1.2, columnspacing=1.1,
    )

    return save_figure(fig, "exp_movielens_example_pmfs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    d = np.load(DATA_ROOT / "movielens/lam1_seed0_selective_uncert.npz", allow_pickle=True)
    y = d["test_y"].astype(int)
    test_i = d["test_i"].astype(int)
    test_j = d["test_j"].astype(int)
    movie_sd = d["movie_sd"].astype(np.float64)
    user_cnt = d["user_cnt"].astype(np.float64)

    P_map = {
        "bayes_d2": d["P_bayes_d2"],
        "bayes_d2_flex": d["P_bayes_d2_flex"],
        "bayes_d10_flex": d["P_bayes_d10_flex"],
        "stride_16": d["P_stride_N16"],
    }
    if "P_stride_N1" in d.files:
        P_map["stride_1"] = d["P_stride_N1"]

    nll_map = {k: per_obs_nll(P.astype(np.float64), y) for k, P in P_map.items()}
    ent_map = {k: per_obs_entropy(P.astype(np.float64)) for k, P in P_map.items()}

    p1 = make_selective_uncertainty_fig(
        movie_sd[test_j], "Movie rating SD quantile bin", ("consensus", "polarizing"),
        nll_map, ent_map, L, "exp_movielens_selective_uncertainty",
    )
    p1u = make_selective_uncertainty_fig(
        user_cnt[test_i], "User training-rating count bin", ("sparse", "active"),
        nll_map, ent_map, L, "exp_movielens_selective_uncertainty_by_user",
    )
    p2 = make_calibration_fig(y, P_map, L)
    p3 = make_example_pmfs_fig(d, P_map, L)

    update_manifest("figures", "plot_6c", {
        "selective_uncertainty": str(p1[0].relative_to(ROOT)),
        "selective_uncertainty_by_user": str(p1u[0].relative_to(ROOT)),
        "calibration": str(p2[0].relative_to(ROOT)),
        "example_pmfs": str(p3[0].relative_to(ROOT)),
        "data": "results/paper_plots/movielens/lam1_seed0_selective_uncert.npz",
    })


if __name__ == "__main__":
    main()
