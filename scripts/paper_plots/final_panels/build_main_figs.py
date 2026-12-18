#!/usr/bin/env python3
"""Build Main-Text P0 final panels (Figs 1, 2, 3) from existing on-disk data (ZERO new fits).

Outputs in `figures/paper_plots/final/` (embedded in-subplot legends; no separate legend files):
  - Fig 1 (3-across, 2.2 x 1.75 in):
      fig1a_theoph_fit.{pdf,png,csv}
      fig1b_theoph_fixed_budget.{pdf,png,csv}
      fig1c_theoph_collapse.{pdf,png,csv}
  - Fig 2 (2-across, 3.3 x 1.9 in):
      fig2a_theoph_gap.{pdf,png,csv}          (STRIDE N=32, 10-seed mean ± 1 SD + est. dual certificate!)
      fig2a_theoph_gap_seed10.{pdf,png,csv}   (single-seed companion, seed 10 + est. dual certificate)
      fig2a_theoph_gap_N1.{pdf,png,csv}       (STRIDE N=1, 10-seed mean ± 1 SD + est. dual certificate)
      fig2b_senate_nll_vs_gap.{pdf,png,csv}   (OLS NLL = a + b*gap across all certified Senate runs)
      (fig2c skipped: 0 certified MovieLens runs at lambda = n)
  - Fig 3 (3-across, 2.2 x 1.75 in):
      fig3a_senate_nll_time.{pdf,png,csv}
      fig3b_house_nll_time.{pdf,png,csv}
      fig3c_movielens_nll_time.{pdf,png,csv}
      fig3d_senate_gap_time.{pdf,png,csv}     (optional gap panel, 5 seeds)
      fig3e_house_gap_time.{pdf,png,csv}      (optional gap panel, seed 0, hollow dagger)
      (fig3f skipped: no gap estimate saved for MovieLens at lambda = n)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.final_panels.common import (
    DATA_ROOT,
    PAL,
    SIZE_2,
    SIZE_3,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)


# =============================================================================
# FIG 1: Theophylline — fit at N=1, fixed budget, and N*t collapse (3-across)
# =============================================================================

def build_fig1() -> None:
    print("\n=== Building Fig 1 (Theophylline: 1a, 1b, 1c) ===", flush=True)

    # ---- 1a: Marginal of log k_a (Exact Q*, STRIDE N=1, Bayes [tempered]) ----
    d = np.load(DATA_ROOT / "theoph/posterior_predictive_seed10.npz")
    ka_grid = np.asarray(d["ka_nodes"], dtype=np.float64)
    p_exact = np.asarray(d["marg_ka_qstar"], dtype=np.float64)
    p_stride = np.asarray(d["marg_ka_stride_n1"], dtype=np.float64)
    p_bayes = np.asarray(d["marg_ka_temp_bayes"], dtype=np.float64)
    ka_subj = np.asarray(d["theta_nls_bateman"][:, 0], dtype=np.float64)

    log3 = math.log(3.0)
    m_hi = ka_grid >= log3
    mass_exact = float(np.trapezoid(p_exact[m_hi], ka_grid[m_hi]))
    mass_stride = float(np.trapezoid(p_stride[m_hi], ka_grid[m_hi]))
    mass_bayes = float(np.trapezoid(p_bayes[m_hi], ka_grid[m_hi]))

    fig, ax = make_panel_fig(SIZE_3)
    ax.axvline(log3, color="#999999", ls=":", lw=0.7, zorder=1)
    ax.fill_between(ka_grid[m_hi], 0.0, p_exact[m_hi], color=PAL["stride"], alpha=0.14, lw=0, zorder=1)
    ax.plot(ka_grid, p_exact, color=PAL["exact"], ls="-", lw=1.35, zorder=4, label=r"Exact $Q^\star$")
    ax.plot(ka_grid, p_stride, color=PAL["stride"], ls="--", lw=1.25, zorder=5, label=r"STRIDE ($N=1$)")
    # Mark rapid-mode peak of STRIDE N=1 with unified star accent
    pk_hi = np.where(m_hi)[0][np.argmax(p_stride[m_hi])]
    ax.scatter([ka_grid[pk_hi]], [p_stride[pk_hi]], color=PAL["stride"], marker="*", s=26, zorder=6)
    ax.plot(ka_grid, p_bayes, color=PAL["bayes_1"], ls="-.", lw=1.10, zorder=3, label="Bayes")
    # Rug markings for the 12 original subjects' individual NLS log k_a fits
    ymax_1a = max(float(np.max(p_bayes)), float(np.max(p_exact))) * 1.12
    rug_h = 0.065 * ymax_1a
    ax.vlines(ka_subj, 0.0, rug_h, color="#d62728", lw=1.05, alpha=0.90, zorder=7)
    ax.plot([], [], color="#d62728", ls="None", marker="|", ms=5.0, mew=1.1, label="Subjects (NLS)")

    ax.text(
        0.97, 0.96,
        rf"$P(k_a > 3)$:" + "\n"
        + rf"Exact $Q^\star$: {mass_exact:.3f}" + "\n"
        + rf"STRIDE ($N=1$): {mass_stride:.3f}" + "\n"
        + rf"Bayes: {mass_bayes:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=4.7,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.legend(loc="upper left", fontsize=4.4, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.25, borderpad=0.20, labelspacing=0.16)
    ax.set_xlim(-1.45, 3.0)
    ax.set_ylim(0.0, ymax_1a)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel("Marginal density")
    clean_ax(ax, ygrid=True)

    df_1a = pd.DataFrame({
        "log_ka": ka_grid,
        "exact_q_star": p_exact,
        "stride_n1": p_stride,
        "bayes_tempered": p_bayes,
    })
    save_panel(fig, "fig1a_theoph_fit", df_1a)

    # ---- 1a companion: Empirical KDE (12 subjects, Scott's rule) + stacked 12-subject dots ----
    from scipy.stats import gaussian_kde

    kde_subj = gaussian_kde(ka_subj, bw_method="scott")
    p_kde = kde_subj(ka_grid)
    mass_kde = float(np.trapezoid(p_kde[m_hi], ka_grid[m_hi]))

    # Compute clean stacked y-positions for the 12 subjects so near-duplicates don't hide each other
    ka_sorted = np.sort(ka_subj)
    dot_y = np.full(len(ka_sorted), 0.032 * ymax_1a)
    for i in range(1, len(ka_sorted)):
        if ka_sorted[i] - ka_sorted[i - 1] < 0.09:
            dot_y[i] = dot_y[i - 1] + 0.042 * ymax_1a

    fig, ax = make_panel_fig(SIZE_3)
    ax.axvline(log3, color="#999999", ls=":", lw=0.7, zorder=1)
    ax.fill_between(ka_grid, 0.0, p_kde, color="#d62728", alpha=0.12, lw=0, zorder=2)
    ax.plot(ka_grid, p_kde, color="#d62728", ls=":", lw=1.25, zorder=5, label="Empirical KDE")
    ax.scatter(ka_sorted, dot_y, s=8.0, color="#d62728", edgecolors="white", lw=0.25, zorder=7)
    ax.plot(ka_grid, p_exact, color=PAL["exact"], ls="-", lw=1.35, zorder=4, label=r"Exact $Q^\star$")
    ax.plot(ka_grid, p_stride, color=PAL["stride"], ls="--", lw=1.25, zorder=6, label=r"STRIDE ($N=1$)")
    ax.scatter([ka_grid[pk_hi]], [p_stride[pk_hi]], color=PAL["stride"], marker="*", s=26, zorder=8)
    ax.plot(ka_grid, p_bayes, color=PAL["bayes_1"], ls="-.", lw=1.10, zorder=3, label="Bayes")

    ax.text(
        0.97, 0.96,
        rf"$P(k_a > 3)$:" + "\n"
        + rf"Subjects: {int(np.sum(ka_subj >= log3))}/12 ({np.mean(ka_subj >= log3):.3f})" + "\n"
        + rf"Exact $Q^\star$: {mass_exact:.3f}" + "\n"
        + rf"STRIDE ($N=1$): {mass_stride:.3f}" + "\n"
        + rf"Bayes: {mass_bayes:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=4.3,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.legend(loc="upper left", fontsize=4.2, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.20, borderpad=0.18, labelspacing=0.15)
    ax.set_xlim(-1.45, 3.0)
    ax.set_ylim(0.0, ymax_1a)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel("Marginal density")
    clean_ax(ax, ygrid=True)

    df_1a_kde = pd.DataFrame({
        "log_ka": ka_grid,
        "exact_q_star": p_exact,
        "stride_n1": p_stride,
        "bayes_tempered": p_bayes,
        "empirical_kde_scott": p_kde,
    })
    save_panel(fig, "fig1a_theoph_fit_kde", df_1a_kde)

    # ---- 1b: Fixed-budget N*T = 6.4e4, log score, 10 seeds ----
    df_fb = pd.read_csv(DATA_ROOT / "theoph/fixed_budget_log_crps_mmd.csv")
    sub_fb = df_fb[(df_fb["tier"] == "bateman") & (df_fb["score"] == "log")].copy()

    fig, ax = make_panel_fig(SIZE_3)
    rows_1b = []
    # STRIDE from N=1..64; baselines strictly from N>=4
    series_1b = [
        ("STRIDE", PAL["stride"], "-", "o", 1, 5),
        ("PP-MCMC", PAL["pp_block"], "-.", "^", 4, 4),
        ("MFLD", PAL["mfld"], ":", "s", 4, 4),
    ]
    for m_name, col, ls, mk, n_min, zo in series_1b:
        sm = sub_fb[(sub_fb["method"] == m_name) & (sub_fb["N"] >= n_min)]
        ns = sorted(sm["N"].unique())
        meds, q25s, q75s, means, sds = [], [], [], [], []
        for nv in ns:
            vals = sm[sm["N"] == nv]["V_exact"].to_numpy(dtype=np.float64)
            meds.append(float(np.median(vals)))
            q25s.append(float(np.quantile(vals, 0.25)))
            q75s.append(float(np.quantile(vals, 0.75)))
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)))
            rows_1b.append(dict(method=m_name, N=int(nv), V_median=meds[-1], V_q25=q25s[-1], V_q75=q75s[-1], V_mean=means[-1], V_sd=sds[-1]))
        ns_a = np.asarray(ns, dtype=np.float64)
        ax.plot(ns_a, meds, color=col, ls=ls, marker=mk, lw=1.15, ms=3.2, zorder=zo, label=m_name)
        ax.fill_between(ns_a, q25s, q75s, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        if m_name == "STRIDE" and 1 in ns:
            ax.scatter([1.0], [meds[0]], color=col, marker="*", s=38, zorder=zo + 2)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel(r"Particles $N$ ($N \cdot T = 6.4\times 10^4$)")
    ax.set_ylabel(r"Exact error $D_L(z, z^\star)$")
    clean_ax(ax, ygrid=True)
    ax.legend(loc="center left", fontsize=5.0, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.4, borderpad=0.24, labelspacing=0.20)
    save_panel(fig, "fig1b_theoph_fixed_budget", pd.DataFrame(rows_1b))

    # ---- 1c: N*t collapse (Bateman log score, 10 seeds, post-transient t in [8k, 20k]) ----
    df_dc = pd.read_csv(ROOT / "results/theoph_full_dense_checkpoints.csv")
    df_dc = df_dc[df_dc["tier"] == "bateman"].copy()

    fig, ax = make_panel_fig(SIZE_3)
    rows_1c = []
    t_min_collapse = 8000

    # STRIDE curves across N in {1, 4, 8, 32} (all from the same dense 23-checkpoint sweep)
    stride_n_styles = [
        (1,  PAL["stride"],      "--", 1.25, 7),
        (4,  PAL["stride_lt"],   "-",  1.20, 6),
        (8,  PAL["stride"],      "-",  1.25, 6),
        (32, PAL["stride_dark"], "-",  1.30, 6),
    ]
    stride_ends: Dict[int, Tuple[float, float, float, float]] = {}
    for nv, col, ls, lw, zo in stride_n_styles:
        sub = df_dc[(df_dc["method"] == "EFP-NRPT-GHMC") & (df_dc["N"] == nv)]
        cks = sorted(sub["checkpoint"].unique())
        nts, meds, q25s, q75s = [], [], [], []
        for ck in cks:
            vals = sub[sub["checkpoint"] == ck]["V"].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            nt = float(nv * ck)
            med, q25, q75 = float(np.median(vals)), float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
            if ck >= t_min_collapse:
                rows_1c.append(dict(method="STRIDE", N=int(nv), checkpoint=int(ck), Nt=nt, V_median=med, V_q25=q25, V_q75=q75))
                nts.append(nt); meds.append(med); q25s.append(q25); q75s.append(q75)
        ax.plot(nts, meds, color=col, ls=ls, lw=lw, zorder=zo)
        ax.fill_between(nts, q25s, q75s, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        if nv == 1 and nts:
            ax.scatter([nts[-1]], [meds[-1]], color=col, marker="*", s=34, zorder=zo + 2)
        if nts:
            stride_ends[nv] = (nts[0], meds[0], nts[-1], meds[-1])

    # Baselines at N in {4, 8, 32} (same dense 23-checkpoint sweep, t in [8k, 20k])
    base_ends: Dict[Tuple[str, int], Tuple[float, float, float, float]] = {}
    for b_disp, b_raw, col, ls, lw, zo in [
        ("PP-MCMC", "2026-HMC-MEADS", PAL["pp_block"], "-.", 1.10, 4),
        ("MFLD",    "WGF",            PAL["mfld"],     ":",  1.15, 5),
    ]:
        for nv in [4, 8, 32]:
            sub = df_dc[(df_dc["method"] == b_raw) & (df_dc["N"] == nv)]
            cks = sorted(sub["checkpoint"].unique())
            nts, meds, q25s, q75s = [], [], [], []
            for ck in cks:
                vals = sub[sub["checkpoint"] == ck]["V"].dropna().to_numpy(dtype=np.float64)
                if len(vals) == 0:
                    continue
                nt = float(nv * ck)
                med, q25, q75 = float(np.median(vals)), float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
                if ck >= t_min_collapse:
                    rows_1c.append(dict(method=b_disp, N=int(nv), checkpoint=int(ck), Nt=nt, V_median=med, V_q25=q25, V_q75=q75))
                    nts.append(nt); meds.append(med); q25s.append(q25); q75s.append(q75)
            if nts:
                ax.plot(nts, meds, color=col, ls=ls, lw=lw, alpha=0.92, zorder=zo)
                ax.fill_between(nts, q25s, q75s, color=col, alpha=0.10, lw=0, zorder=zo - 1)
                base_ends[(b_disp, nv)] = (nts[0], meds[0], nts[-1], meds[-1])

    # Direct inline N labels on every curve
    # STRIDE curves (below each segment along the 1/(N*t) diagonal)
    ax.text(1.25e4, 2.3e-5, r"$N{=}1$",  fontsize=4.7, color=PAL["stride_dark"], ha="center", va="top")
    ax.text(5.4e4,  6.8e-6, r"$N{=}4$",  fontsize=4.7, color=PAL["stride_dark"], ha="left",   va="top")
    ax.text(1.40e5, 2.9e-6, r"$N{=}8$",  fontsize=4.7, color=PAL["stride_dark"], ha="center", va="top")
    ax.text(4.3e5,  8.5e-7, r"$N{=}32$", fontsize=4.7, color=PAL["stride_dark"], ha="center", va="top")

    # Baseline shelves (clearly labelled by N right next to each horizontal floor)
    ax.text(9.0e4,  2.95e-2, r"$N{=}4$",  fontsize=4.7, color="#333333", ha="left", va="center")
    ax.text(1.75e5, 1.02e-2, r"$N{=}8$",  fontsize=4.7, color="#333333", ha="left", va="center")
    ax.text(2.35e5, 8.0e-5,  r"$N{=}32$", fontsize=4.7, color="#333333", ha="right", va="center")

    # Plain slope -1 guide running parallel right above the STRIDE collapse
    nt_ref = np.array([7.0e3, 7.0e5])
    y_ref = 2.0 / nt_ref
    ax.plot(nt_ref, y_ref, color="#777777", ls="--", lw=0.75, zorder=2)
    ax.text(4.8e4, 7.2e-5, r"$\propto (N t)^{-1}$", fontsize=5.0, color="#555555", rotation=-26)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6.0e3, 9.0e5)
    ax.set_ylim(3.2e-7, 1.0e-1)
    ax.set_xlabel(r"Total particle updates $N \cdot t$")
    ax.set_ylabel(r"Exact error $D_L(z, z^\star)$")
    clean_ax(ax, ygrid=True)
    h_1c = [
        mlines.Line2D([], [], color=PAL["stride"], ls="--", lw=1.20, marker="*", ms=4.4, label=r"STRIDE ($N=1$)"),
        mlines.Line2D([], [], color=PAL["stride_dark"], ls="-", lw=1.25, label="STRIDE"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="-.", lw=1.10, label="PP-MCMC"),
        mlines.Line2D([], [], color=PAL["mfld"], ls=":", lw=1.15, label="MFLD"),
    ]
    ax.legend(handles=h_1c, loc="lower left", fontsize=4.2, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.14)
    save_panel(fig, "fig1c_theoph_collapse", pd.DataFrame(rows_1c))


# =============================================================================
# FIG 2: The duality gap as a certificate (2-across, 3.3 x 1.9 in)
# =============================================================================

def _make_fig2a_variant(df_est: pd.DataFrame, N_val: int, stem: str, *, single_seed: int | None = None) -> None:
    is_single = single_seed is not None
    sub = df_est[(df_est["N"] == N_val) & (df_est["seed"] == single_seed)] if is_single else df_est[df_est["N"] == N_val]

    def _agg(col: str):
        g = sub.dropna(subset=[col]).groupby("checkpoint")[col]
        xs = np.array(sorted(g.groups.keys()), dtype=np.float64)
        means = np.array([float(g.get_group(t).mean()) for t in xs])
        sds = np.zeros_like(means) if is_single else np.array([float(g.get_group(t).std(ddof=1)) for t in xs])
        return xs, means, sds

    xs_g, m_g, sd_g = _agg("G_exact")
    xs_j, m_j, sd_j = _agg("J_gap")
    xs_f, m_f, sd_f = _agg("kl_fwd")
    xs_r, m_r, sd_r = _agg("kl_rev")
    xs_c, m_c, sd_c = _agg("G_cert_plug")

    fig, ax = make_panel_fig(SIZE_2)
    s_env = np.maximum(m_j, np.maximum(m_f, m_r))
    ax.fill_between(xs_g, s_env, m_g, color=PAL["exact"], alpha=0.06, lw=0, zorder=1)

    for xs, m, sd, lab, col, ls, lw, zo in [
        (xs_g, m_g, sd_g, r"Exact $\mathcal{G}(\bar z_t)$", PAL["exact"], "-", 1.45, 6),
        (xs_j, m_j, sd_j, r"$J(Q_{\bar z_t}) - J(Q^\star)$", PAL["stride"], "--", 1.20, 5),
        (xs_f, m_f, sd_f, r"$\mathrm{KL}(Q_{\bar z_t} \Vert Q^\star)$", PAL["kl_fwd"], "-.", 1.10, 4),
        (xs_r, m_r, sd_r, r"$\mathrm{KL}(Q^\star \Vert Q_{\bar z_t})$", PAL["kl_rev"], ":", 1.20, 4),
    ]:
        ax.plot(xs, m, label=lab, color=col, ls=ls, lw=lw, zorder=zo)
        if not is_single:
            lo = np.maximum(m - sd, m * 0.25)
            ax.fill_between(xs, lo, m + sd, color=col, alpha=0.11, lw=0, zorder=zo - 1)

    # Estimated dual certificate (keep user's favorite emerald open circles!)
    if is_single:
        ax.plot(xs_c, m_c, "o", color=PAL["cert"], mfc="white", mec=PAL["cert"], ms=4.0, mew=1.1, zorder=9, label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$")
    else:
        lo_c = np.minimum(sd_c, m_c * 0.70)
        ax.errorbar(
            xs_c, m_c, yerr=[lo_c, sd_c], fmt="o", color=PAL["cert"], mfc="white", mec=PAL["cert"],
            ms=3.9, mew=1.05, elinewidth=0.8, capsize=1.6, zorder=9, label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9, 25000)
    ax.set_ylim(1.2e-5, 4.0e1)
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel("Divergence / gap (nats)")
    clean_ax(ax, ygrid=True)
    ax.legend(loc="lower left", fontsize=5.0, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.45, borderpad=0.24, labelspacing=0.18)

    # Export clean CSV
    cert_map = {int(x): (float(m), float(s)) for x, m, s in zip(xs_c, m_c, sd_c)}
    df_out = pd.DataFrame({
        "checkpoint": xs_g.astype(int),
        "G_exact_mean": m_g, "G_exact_sd": sd_g,
        "G_cert_plug_mean": [cert_map.get(int(x), (np.nan, np.nan))[0] for x in xs_g],
        "G_cert_plug_sd": [cert_map.get(int(x), (np.nan, np.nan))[1] for x in xs_g],
        "J_gap_mean": m_j, "J_gap_sd": sd_j,
        "kl_fwd_mean": m_f, "kl_fwd_sd": sd_f,
        "kl_rev_mean": m_r, "kl_rev_sd": sd_r,
    })
    save_panel(fig, stem, df_out)


def _collect_all_senate_certs() -> pd.DataFrame:
    """Gather all certified Senate runs (seed0 gold-standard + seeds 1..4 Block-NRPT-light + extra N/T runs)."""
    rows: List[Dict[str, Any]] = []
    seen = set()

    # 1. 5-seed N=16 + STRIDE N=1 certs (seeds 0..4)
    p5 = DATA_ROOT / "rollcall/senate_5seed_qz_certs.json"
    if p5.exists():
        ms = json.loads(p5.read_text())["seeds"]
        for sk, sd in ms.items():
            s = int(sk)
            for k, r in sd.items():
                if k.startswith("stride_block"):
                    m_fam, kern = "STRIDE", "Block"
                elif k.startswith("pp_block"):
                    m_fam, kern = "PP-MCMC (Block)", "Block"
                elif k.startswith("pp_joint"):
                    m_fam, kern = "PP-MCMC (Joint)", "Joint"
                elif k.startswith("mfld"):
                    m_fam, kern = "MFLD", "ULA"
                else:
                    continue
                N_val = int(k.split("_N")[1].split("_")[0])
                if m_fam != "STRIDE" and N_val < 8:
                    continue
                seen.add((s, k))
                rhat = float(r.get("rhat_logq", 1.0))
                rows.append(dict(
                    seed=s, key=k, method=m_fam, kernel=kern, N=N_val, T=20000,
                    qz_nll=float(r["qz_nll"]),
                    ens_nll=float(r.get("ens_nll", r.get("ens_nll_seed0", np.nan))),
                    gap_plugin=float(r["gap_plugin"]),
                    gap_split=float(r.get("gap_split", np.nan)),
                    rhat_logq=rhat,
                    failed_mix=bool(rhat > 1.05),
                    wall_s=float(r.get("wall_s", r.get("wall_s_seed0", np.nan))),
                ))

    # 2. Additional seed0 gold-standard certs (N=8, N=64, STRIDE-NRPT N=1)
    p0 = DATA_ROOT / "rollcall/senate_seed0_qz_certs.json"
    if p0.exists():
        s0 = json.loads(p0.read_text())
        for k, r in s0.items():
            if (0, k) in seen:
                continue
            if k.startswith("stride_nrpt"):
                m_fam, kern = "STRIDE (Tempered)", "NRPT"
                N_val = 1
                T_val = 60000 if "T60k" in k else (30000 if "T30k" in k else 120000)
            elif k.startswith("stride_block"):
                m_fam, kern = "STRIDE", "Block"
                N_val = int(k.split("_N")[1].split("_")[0])
                T_val = 20000
            elif k.startswith("pp_block"):
                m_fam, kern = "PP-MCMC (Block)", "Block"
                N_val = int(k.split("_N")[1].split("_")[0])
                T_val = 20000
            elif k.startswith("pp_joint"):
                m_fam, kern = "PP-MCMC (Joint)", "Joint"
                N_val = int(k.split("_N")[1].split("_")[0])
                T_val = 20000
            elif k.startswith("mfld"):
                m_fam, kern = "MFLD", "ULA"
                N_val = int(k.split("_N")[1].split("_")[0])
                T_val = 20000
            else:
                continue
            if not m_fam.startswith("STRIDE") and N_val < 8:
                continue
            seen.add((0, k))
            rhat = float(r.get("rhat_logq", 1.0))
            rows.append(dict(
                seed=0, key=k, method=m_fam, kernel=kern, N=N_val, T=T_val,
                qz_nll=float(r["qz_nll"]),
                ens_nll=float(r.get("ens_nll_seed0", np.nan)),
                gap_plugin=float(r["gap_plugin"]),
                gap_split=float(r.get("gap_split", np.nan)),
                rhat_logq=rhat,
                failed_mix=bool(rhat > 1.05),
                wall_s=float(r.get("wall_s_seed0", np.nan)),
            ))

    # 3. Extra seed0 T-scaling STRIDE runs from block_efp_push & pt_efp_ghmc
    base = ROOT / "results/rollcall/senate_bpv1p0"
    extra_specs = [
        ("block_efp_push/block_efp_N1_T100k_blk2_L8_z_bar_block_nrpt.json", "STRIDE", "Block", 1, 100000),
        ("block_efp_push/block_efp_N1_T200k_blk2_L8_c1p5_beta1p0_z_bar_block_nrpt.json", "STRIDE", "Block", 1, 200000),
        ("block_efp_push/block_efp_N8_T100k_blk2_L8_z_bar_block_nrpt.json", "STRIDE", "Block", 8, 100000),
        ("pt_efp_ghmc/pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior_z_bar_block_nrpt.json", "STRIDE (Tempered)", "NRPT", 1, 30000),
        ("pt_efp_ghmc/pt_efp_ghmc_N1_R96_T120k_ni2_L5_c1p8_b1_prior_z_bar_block_nrpt.json", "STRIDE (Tempered)", "NRPT", 1, 120000),
    ]
    for rel, m_fam, kern, nv, tv in extra_specs:
        jp = base / rel
        if not jp.exists():
            continue
        k = jp.stem
        if (0, k) in seen:
            continue
        j = json.loads(jp.read_text())
        mp = jp.with_name(jp.name.replace("_z_bar_block_nrpt.json", "_meta.json"))
        wall = float(json.loads(mp.read_text()).get("wall_seconds", np.nan)) if mp.exists() else float("nan")
        rhat = float(j.get("rhat_logq", 1.0))
        rows.append(dict(
            seed=0, key=k, method=m_fam, kernel=kern, N=nv, T=tv,
            qz_nll=float(j["nll"]),
            ens_nll=float("nan"),
            gap_plugin=float(j["gap_plugin"]),
            gap_split=float(j.get("gap_split_prod", np.nan)),
            rhat_logq=rhat,
            failed_mix=bool(rhat > 1.05),
            wall_s=wall,
        ))
    return pd.DataFrame(rows)


def build_fig2() -> None:
    print("\n=== Building Fig 2 (Duality gap as certificate: 2a, 2b) ===", flush=True)
    df_est = pd.read_csv(DATA_ROOT / "theoph/duality_gap_estimators.csv")

    # 2a: Primary = STRIDE (N=32) with estimated dual certificate (10-seed mean ± 1 SD)
    _make_fig2a_variant(df_est, 32, "fig2a_theoph_gap", single_seed=None)
    # Companion single-seed (seed 10) & N=1 variants (also with estimated dual certificate)
    _make_fig2a_variant(df_est, 32, "fig2a_theoph_gap_seed10", single_seed=10)
    _make_fig2a_variant(df_est, 1, "fig2a_theoph_gap_N1", single_seed=None)

    # 2b: Senate held-out NLL of tilt Q_{z_bar} vs certified gap (plug-in), OLS linear fit
    df_s = _collect_all_senate_certs()
    x_gap = df_s["gap_plugin"].to_numpy(dtype=np.float64)
    y_nll = df_s["qz_nll"].to_numpy(dtype=np.float64)
    b_sl, a_ic = np.polyfit(x_gap, y_nll, 1)
    y_hat = a_ic + b_sl * x_gap
    r2 = 1.0 - float(np.sum((y_nll - y_hat) ** 2) / np.sum((y_nll - np.mean(y_nll)) ** 2))
    ens_mean = float(df_s["ens_nll"].dropna().mean())
    print(f"  [fig2b OLS] n={len(df_s)} runs | NLL = {a_ic:.4f} + {b_sl:.2f}*gap | R^2 = {r2:.4f} | ens_mean={ens_mean:.4f}", flush=True)

    fig, ax = make_panel_fig(SIZE_2)
    ax.axhline(ens_mean, color="#777777", ls=":", lw=0.85, zorder=1)
    ax.text(4.2e-1, ens_mean + 0.006, "Particle ensemble", fontsize=5.1, color="#666666", ha="right", va="bottom")

    # OLS linear fit plotted on log x-axis
    g_grid = np.geomspace(float(np.min(x_gap)) * 0.8, float(np.max(x_gap)) * 1.15, 200)
    ax.plot(g_grid, a_ic + b_sl * g_grid, color="#222222", ls="--", lw=1.0, zorder=2)

    m_styles = {
        "STRIDE":            (PAL["stride"], "o"),
        "STRIDE (Tempered)": (PAL["stride_dark"], "D"),
        "PP-MCMC (Block)":   (PAL["pp_block"], "^"),
        "PP-MCMC (Joint)":   (PAL["pp_joint"], "v"),
        "MFLD":              (PAL["mfld"], "s"),
    }
    for _, row in df_s.iterrows():
        col, mk = m_styles[row["method"]]
        if row["method"] == "STRIDE" and int(row["N"]) == 1:
            mk = "*"
            ms = 34
        else:
            ms = 20
        fc = "white" if row["failed_mix"] else col
        ax.scatter(
            [row["gap_plugin"]], [row["qz_nll"]],
            facecolor=fc, edgecolor=col, marker=mk, s=ms, lw=0.8, alpha=0.88, zorder=5,
        )

    # Label clean, non-overlapping representative seed-0 points
    annot_specs = [
        ("STRIDE", 64, (4.5, 4.0)),
        ("STRIDE", 16, (-14.0, 5.0)),
        ("STRIDE", 1,  (5.5, -7.0)),
        ("PP-MCMC (Block)", 64, (4.0, 5.5)),
        ("PP-MCMC (Block)", 16, (5.0, -7.0)),
        ("PP-MCMC (Joint)", 64, (-14.0, 4.0)),
        ("MFLD", 16, (-14.0, 4.5)),
        ("MFLD", 64, (5.0, -2.0)),
    ]
    s0_df = df_s[(df_s["seed"] == 0) & (df_s["T"] == 20000)]
    for mf, nv, (dx, dy) in annot_specs:
        hit = s0_df[(s0_df["method"] == mf) & (s0_df["N"] == nv)]
        if len(hit) == 0:
            continue
        r = hit.iloc[0]
        ax.annotate(
            f"{nv}", (r["gap_plugin"], r["qz_nll"]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=4.8, color="#222222",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.3),
        )

    ax.text(
        0.04, 0.95,
        rf"$\mathrm{{NLL}} = {a_ic:.4f} + {b_sl:.2f}\,\overline{{\mathcal{{G}}}}$" + "\n"
        + rf"$R^2 = {r2:.3f}$ ($n = {len(df_s)}$)",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xscale("log")
    ax.set_xlim(1.7e-3, 4.5e-1)
    ax.set_ylim(0.222, 0.565)
    ax.set_xlabel(r"Certified duality gap $\overline{\mathcal{G}}(\bar z)$ (plug-in, nats)")
    ax.set_ylabel(r"Held-out NLL of tilt $Q_{\bar z}$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    h_2b = [
        mlines.Line2D([], [], color=PAL["stride"], ls="none", marker="*", ms=5.0, label=r"STRIDE ($N=1$)"),
        mlines.Line2D([], [], color=PAL["stride"], ls="none", marker="o", ms=3.5, label="STRIDE (Block)"),
        mlines.Line2D([], [], color=PAL["stride_dark"], ls="none", marker="D", ms=3.3, label="STRIDE (NRPT)"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="none", marker="^", ms=3.5, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls="none", marker="v", ms=3.5, label="PP-MCMC (Joint)"),
        mlines.Line2D([], [], color=PAL["mfld"], ls="none", marker="s", ms=3.3, label="MFLD"),
    ]
    ax.legend(handles=h_2b, loc="upper left", bbox_to_anchor=(0.015, 0.72), fontsize=4.6, ncol=2, columnspacing=0.6, handletextpad=0.25, frameon=True, framealpha=0.92, edgecolor="#cccccc", borderpad=0.22, labelspacing=0.18)
    save_panel(fig, "fig2b_senate_nll_vs_gap", df_s)


# =============================================================================
# FIG 3: Dimension scaling — Senate (1,182), House (2,187), MovieLens (27,882)
# =============================================================================

def _plot_fig3_nll_panel(
    stem: str,
    traces_by_curve: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, float | None, Dict[str, Any]]],
    bayes_refs: List[Tuple[str, float, float, str, str]],
    ylim: Tuple[float, float],
    xlim_lo: float,
    *,
    show_legend: bool = False,
    x_mode: str = "time",
    err_col: str = "nll_sd",
) -> None:
    fig, ax = make_panel_fig(SIZE_3)
    rows = []
    x_col = "wall_s" if x_mode == "time" else "iteration"
    for blab, bm, berr, bcol, bls in bayes_refs:
        ax.axhline(bm, color=bcol, ls=bls, lw=0.85, zorder=1, label=blab)
        if berr > 0:
            ax.axhspan(bm - berr, bm + berr, color=bcol, alpha=0.09, lw=0, zorder=0)

    max_x = 10.0
    for cname, xs, ym, yerr, ramp_x, st in traces_by_curve:
        max_x = max(max_x, float(np.max(xs)))
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=cname)
        if np.any(yerr > 0):
            ax.fill_between(xs, ym - yerr, ym + yerr, color=st["color"], alpha=0.16, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end", False):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            # Small perpendicular tick marking end of lambda-ramp on STRIDE curve
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, ei in zip(xs, ym, yerr):
            rows.append({
                "method": cname,
                x_col: float(xi * 1000.0) if x_mode == "iter" else float(xi),
                "nll_mean": float(yi),
                err_col: float(ei),
            })

    if x_mode == "time":
        ax.set_xscale("log")
        ax.set_xlim(xlim_lo, max_x * 1.18)
        ax.set_xlabel("GPU wall-clock (s)")
        clean_ax(ax, ygrid=True, xgrid=True)
    elif x_mode == "iter_log":
        ax.set_xscale("log")
        ax.set_xlim(xlim_lo, max_x * 1.18)
        ax.set_xlabel(r"Iteration $t$ (log scale)")
        clean_ax(ax, ygrid=True, xgrid=True)
    else:
        ax.set_xlim(0.0, max_x * 1.04)
        ax.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
        clean_ax(ax, ygrid=True, xgrid=False)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Held-out NLL (nats)")
    if show_legend:
        ax.legend(loc="upper right", fontsize=4.3, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.35, borderpad=0.20, labelspacing=0.16)
    save_panel(fig, stem, pd.DataFrame(rows))


def _agg_rc_curve(
    seeds_dict: Dict[str, Any],
    slug: str,
    ramp_step: int | None = None,
    *,
    x_mode: str = "time",
    use_se: bool = False,
):
    xs_l, ys_l = [], []
    steps_ref = None
    for sk in sorted(seeds_dict.keys(), key=int):
        sols = seeds_dict[sk].get("solvers", {})
        if slug not in sols:
            continue
        pts = sols[slug]["trace"]
        st = np.array([p["step"] for p in pts], dtype=np.int64)
        m = st >= 100
        if steps_ref is None:
            steps_ref = st[m]
        if x_mode == "time":
            xv = np.array([p["wall_s"] for p in pts], dtype=np.float64)[m]
        elif x_mode == "iter_log":
            xv = st[m].astype(np.float64)
        else:
            xv = st[m].astype(np.float64) / 1000.0
        xs_l.append(xv)
        ys_l.append(np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m])
    X, Y = np.vstack(xs_l), np.vstack(ys_l)
    xm = np.mean(X, axis=0)
    ym = np.mean(Y, axis=0)
    if Y.shape[0] >= 2:
        ysd = np.std(Y, axis=0, ddof=1)
        yerr = ysd / math.sqrt(float(Y.shape[0])) if use_se else ysd
    else:
        yerr = np.zeros_like(ym)
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if ramp_step is not None else None
    return xm, ym, yerr, ramp_x


def build_fig3() -> None:
    print("\n=== Building Fig 3 (Dimension scaling: 3a, 3b, 3c wall-clock & iteration + 3d, 3e) ===", flush=True)
    st_s16 = dict(color=PAL["stride"], ls="-", lw=1.35, zorder=6)
    st_s1  = dict(color=PAL["stride"], ls="--", lw=1.15, zorder=7, star_end=True)
    st_pp  = dict(color=PAL["pp_block"], ls="-.", lw=1.15, zorder=4)
    st_mf  = dict(color=PAL["mfld"], ls=":", lw=1.20, zorder=5)

    # Load all three datasets once
    s_ms = json.loads((DATA_ROOT / "rollcall/senate_5seed_online_traces.json").read_text())["seeds"]
    b1_s = np.array([float(s_ms[str(i)]["refs"]["ideal_1d_nll"]) for i in range(5)])
    b2_s = np.array([float(s_ms[str(i)]["refs"]["ideal_2d_nll"]) for i in range(5)])

    h_s0 = json.loads((DATA_ROOT / "rollcall/house_seed0_online_traces.json").read_text())
    h_dict = {"0": {"refs": h_s0["refs"], "solvers": h_s0["solvers"]}}
    refs_3b = [
        (r"Bayes ($k=1$)", float(h_s0["refs"]["ideal_1d_nll"]), 0.0, PAL["bayes_1"], "--"),
        (r"Bayes ($k=2$)", float(h_s0["refs"]["ideal_2d_nll"]), 0.0, PAL["bayes_2"], ":"),
    ]

    ml16 = json.loads((DATA_ROOT / "movielens/lam1_5seed_traces_N16.json").read_text())["seeds"]
    ml1 = json.loads((DATA_ROOT / "movielens/lam1_5seed_traces_N1.json").read_text())["seeds"]
    df_ml = pd.read_csv(DATA_ROOT / "movielens/lam1_5seed_per_seed.csv")
    b2f = df_ml[df_ml["raw_slug"] == "baseline_bayes_D2_flex"]["tail_nll"].to_numpy()
    b10 = df_ml[df_ml["raw_slug"] == "baseline_bayes_D10_flex"]["tail_nll"].to_numpy()

    for x_mode, suffix, xlo_rc, xlo_ml, use_se in [
        ("time",     "time",      1.0,  1.5,  False),
        ("iter",     "iter",      0.0,  0.0,  True),
        ("iter_log", "iter_logx", 90.0, 90.0, True),
    ]:
        err_col = "nll_se" if use_se else "nll_sd"
        div_s = math.sqrt(len(b1_s)) if use_se else 1.0
        div_m = math.sqrt(len(b2f)) if use_se else 1.0
        refs_3a = [
            (r"Bayes ($k=1$)", float(b1_s.mean()), float(b1_s.std(ddof=1) / div_s), PAL["bayes_1"], "--"),
            (r"Bayes ($k=2$)", float(b2_s.mean()), float(b2_s.std(ddof=1) / div_s), PAL["bayes_2"], ":"),
        ]
        refs_3c = [
            (r"Bayes ($D=2$, learnt $\sigma_0$)", float(b2f.mean()), float(b2f.std(ddof=1) / div_m), PAL["bayes_flex"], "-."),
            (r"Bayes ($D=10$, learnt $\sigma_0$)", float(b10.mean()), float(b10.std(ddof=1) / div_m), PAL["bayes_2"], ":"),
        ]

        curves_3a = [
            ("STRIDE ($N=16$)", *_agg_rc_curve(s_ms, "stride_block_N16_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se), st_s16),
            ("STRIDE ($N=1$)",  *_agg_rc_curve(s_ms, "stride_block_N1_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se),  st_s1),
            ("PP-MCMC ($N=16$)", *_agg_rc_curve(s_ms, "pp_block_N16_T20k", x_mode=x_mode, use_se=use_se),                    st_pp),
            ("MFLD ($N=16$)",    *_agg_rc_curve(s_ms, "mfld_N16_T20k", x_mode=x_mode, use_se=use_se),                        st_mf),
        ]
        _plot_fig3_nll_panel(
            f"fig3a_senate_nll_{suffix}", curves_3a, refs_3a,
            ylim=(0.232, 0.268), xlim_lo=xlo_rc, show_legend=True, x_mode=x_mode, err_col=err_col,
        )

        curves_3b = [
            ("STRIDE ($N=16$)", *_agg_rc_curve(h_dict, "stride_block_N16_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se), st_s16),
            ("STRIDE ($N=1$)",  *_agg_rc_curve(h_dict, "stride_block_N1_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se),  st_s1),
            ("PP-MCMC ($N=16$)", *_agg_rc_curve(h_dict, "pp_block_N16_T20k", x_mode=x_mode, use_se=use_se),                    st_pp),
            ("MFLD ($N=16$)",    *_agg_rc_curve(h_dict, "mfld_N16_T20k", x_mode=x_mode, use_se=use_se),                        st_mf),
        ]
        _plot_fig3_nll_panel(
            f"fig3b_house_nll_{suffix}", curves_3b, refs_3b,
            ylim=(0.244, 0.296), xlim_lo=xlo_rc, show_legend=False, x_mode=x_mode, err_col=err_col,
        )

        curves_3c = [
            ("STRIDE ($N=16$)", *_agg_rc_curve(ml16, "stride", ramp_step=2000, x_mode=x_mode, use_se=use_se), st_s16),
            ("STRIDE ($N=1$)",  *_agg_rc_curve(ml1, "stride", ramp_step=2000, x_mode=x_mode, use_se=use_se),  st_s1),
            ("PP-MCMC ($N=16$)", *_agg_rc_curve(ml16, "pp_bip", x_mode=x_mode, use_se=use_se),                st_pp),
            ("MFLD ($N=16$)",    *_agg_rc_curve(ml16, "mfld", x_mode=x_mode, use_se=use_se),                  st_mf),
        ]
        _plot_fig3_nll_panel(
            f"fig3c_movielens_nll_{suffix}", curves_3c, refs_3c,
            ylim=(1.155, 1.242), xlim_lo=xlo_ml, show_legend=True, x_mode=x_mode, err_col=err_col,
        )

    # ---- 3d: Optional Senate gap vs wall-clock (5 seeds, mean ± 1 SD) ----
    c5 = json.loads((DATA_ROOT / "rollcall/senate_5seed_qz_certs.json").read_text())["seeds"]
    fig, ax = make_panel_fig(SIZE_3)
    rows_3d = []
    specs_gap = [
        ("stride_block_N16_T20k", "STRIDE ($N=16$)", PAL["stride"], "o", 26),
        ("stride_block_N1_T20k",  "STRIDE ($N=1$)",  PAL["stride"], "*", 44),
        ("pp_block_N16_T20k",     "PP-MCMC ($N=16$)", PAL["pp_block"], "^", 26),
        ("mfld_N16_T20k",         "MFLD ($N=16$)",    PAL["mfld"], "s", 24),
    ]
    for k, lab, col, mk, sz in specs_gap:
        ws = np.array([float(c5[str(i)][k].get("wall_s", c5[str(i)][k].get("wall_s_seed0"))) for i in range(5)])
        gp = np.array([float(c5[str(i)][k]["gap_plugin"]) for i in range(5)])
        gs = np.array([float(c5[str(i)][k].get("gap_split", np.nan)) for i in range(5)])
        rh = np.array([float(c5[str(i)][k].get("rhat_logq", 1.0)) for i in range(5)])
        wm, gm, gsd = float(ws.mean()), float(gp.mean()), float(gp.std(ddof=1))
        lo = min(gsd, gm * 0.72)
        ax.errorbar([wm], [gm], yerr=[[lo], [gsd]], fmt="none", ecolor=col, elinewidth=0.85, capsize=2.0, zorder=4)
        ax.scatter([wm], [gm], color=col, marker=mk, s=sz, zorder=6, label=lab)
        rows_3d.append(dict(method=lab, wall_s_mean=wm, gap_plugin_mean=gm, gap_plugin_sd=gsd, gap_split_mean=float(np.nanmean(gs)), max_rhat=float(np.nanmax(rh))))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 1400)
    ax.set_ylim(1e-2, 4e-1)
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel(r"Estimated gap $\overline{\mathcal{G}}(\bar z)$")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(loc="lower left", fontsize=4.4, frameon=True, framealpha=0.92, edgecolor="#cccccc", handletextpad=0.25, borderpad=0.20, labelspacing=0.16)
    save_panel(fig, "fig3d_senate_gap_time", pd.DataFrame(rows_3d))

    # ---- 3e: Optional House gap vs wall-clock (seed 0, ALL hollow because Prior-BG is dagger!) ----
    ch = json.loads((DATA_ROOT / "rollcall/house_seed0_qz_certs.json").read_text())
    fig, ax = make_panel_fig(SIZE_3)
    rows_3e = []
    for k, lab, col, mk, sz in specs_gap:
        if k not in ch:
            continue
        r = ch[k]
        wm, gm = float(r.get("wall_s_seed0", np.nan)), float(r["gap_plugin"])
        ax.scatter([wm], [gm], facecolor="white", edgecolor=col, marker=mk, s=sz + 4, lw=1.0, zorder=6)
        rows_3e.append(dict(method=lab, wall_s=wm, gap_plugin=gm, gap_split=float(r.get("gap_split", np.nan)), dagger_prior_bg=True))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 2500)
    ax.set_ylim(2e-2, 4e-1)
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel(r"Estimated gap $\overline{\mathcal{G}}(\bar z)$ ($\dagger$)")
    clean_ax(ax, ygrid=True, xgrid=True)
    save_panel(fig, "fig3e_house_gap_time", pd.DataFrame(rows_3e))


def main() -> None:
    apply_final_style()
    build_fig1()
    build_fig2()
    build_fig3()


if __name__ == "__main__":
    main()
