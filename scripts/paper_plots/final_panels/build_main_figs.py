#!/usr/bin/env python3
"""Build Main-Text P0 final panels (Figs 1, 2, 3) from Jobs 1–3 clean runs (ZERO new fits).

Data sources:
  - Job 1 (Theophylline, 10 seeds): `artifacts/job1_theoph/`
  - Job 2 (Roll-Call Senate & House, 10 seeds): `artifacts/job2_senate/`
  - Job 3 (MovieLens-1M, lambda = sqrt(n*p), 10 seeds, incl. PrO-SA (MB)): `artifacts/job3_movielens/`

Outputs in `figures/paper_plots/final/` (embedded in-subplot legends; all labels use PrO-SA):
  - Fig 1 (3-across, 2.2 x 1.75 in):
      fig1a_theoph_fit.{pdf,png,csv}
      fig1a_theoph_fit_kde.{pdf,png,csv}
      fig1b_theoph_fixed_budget.{pdf,png,csv}
      fig1c_theoph_collapse.{pdf,png,csv}
  - Fig 2 (2-across, 3.3 x 1.9 in):
      fig2a_theoph_gap.{pdf,png,csv}          (PrO-SA N=32, 10-seed mean ± 1 SD + est. dual cert.)
      fig2a_theoph_gap_seed10.{pdf,png,csv}   (single-seed companion, seed 10 + est. dual cert.)
      fig2a_theoph_gap_N1.{pdf,png,csv}       (PrO-SA N=1, 10-seed mean ± 1 SD + est. dual cert.)
      fig2b_senate_nll_vs_gap.{pdf,png,csv}   (OLS NLL = a + b*gap across 55 certified Senate runs)
      fig2c_movielens_nll_vs_gap.{pdf,png,csv}(OLS NLL = a + b*gap across 55 certified ML runs, incl. MB)
  - Fig 3 (3-across, 2.2 x 1.75 in):
      fig3a_senate_nll_{time,iter,iter_logx}.{pdf,png,csv}
      fig3b_house_nll_{time,iter,iter_logx}.{pdf,png,csv}
      fig3c_movielens_nll_{time,iter,iter_logx}.{pdf,png,csv}
      fig3d_senate_gap_time.{pdf,png,csv}     (10 seeds, Block-NRPT certified gap vs GPU wall-clock)
      fig3e_house_gap_time.{pdf,png,csv}      (seed 0, hollow dagger Prior-BG)
      fig3f_movielens_gap_time.{pdf,png,csv}  (10 seeds + seed-0 MB/NRPT, SMCv3 gap vs GPU wall-clock)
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
    JOB1_DIR,
    JOB2_DIR,
    JOB3_DIR,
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

    # ---- 1a: Marginal of log k_a (Exact Q*, PrO-SA N=1, Bayes [tempered]) ----
    d = np.load(JOB1_DIR / "posterior_predictive_seed10.npz")
    ka_grid = np.asarray(d["ka_nodes"], dtype=np.float64)
    p_exact = np.asarray(d["marg_ka_qstar"], dtype=np.float64)
    p_prosa = np.asarray(d["marg_ka_stride_n1"], dtype=np.float64)
    p_bayes = np.asarray(d["marg_ka_temp_bayes"], dtype=np.float64)
    ka_subj = np.asarray(d["theta_nls_bateman"][:, 0], dtype=np.float64)

    log3 = math.log(3.0)
    m_hi = ka_grid >= log3
    mass_exact = float(np.trapezoid(p_exact[m_hi], ka_grid[m_hi]))
    mass_prosa = float(np.trapezoid(p_prosa[m_hi], ka_grid[m_hi]))
    mass_bayes = float(np.trapezoid(p_bayes[m_hi], ka_grid[m_hi]))

    fig, ax = make_panel_fig(SIZE_3)
    ax.axvline(log3, color="#999999", ls=":", lw=0.7, zorder=1)
    ax.fill_between(ka_grid[m_hi], 0.0, p_exact[m_hi], color=PAL["prosa"], alpha=0.14, lw=0, zorder=1)
    ax.plot(ka_grid, p_exact, color=PAL["exact"], ls="-", lw=1.35, zorder=4, label=r"Exact $Q^\star$")
    ax.plot(ka_grid, p_prosa, color=PAL["prosa"], ls="--", lw=1.25, zorder=5, label=r"PrO-SA ($N=1$)")
    pk_hi = np.where(m_hi)[0][np.argmax(p_prosa[m_hi])]
    ax.scatter([ka_grid[pk_hi]], [p_prosa[pk_hi]], color=PAL["prosa"], marker="*", s=26, zorder=6)
    ax.plot(ka_grid, p_bayes, color=PAL["bayes_1"], ls="-.", lw=1.10, zorder=3, label="Bayes")
    ymax_1a = max(float(np.max(p_bayes)), float(np.max(p_exact))) * 1.12
    rug_h = 0.065 * ymax_1a
    ax.vlines(ka_subj, 0.0, rug_h, color="#d62728", lw=1.05, alpha=0.90, zorder=7)
    ax.plot([], [], color="#d62728", ls="None", marker="|", ms=5.0, mew=1.1, label="Subjects (NLS)")

    ax.text(
        0.97, 0.96,
        rf"$P(k_a > 3)$:" + "\n"
        + rf"Exact $Q^\star$: {mass_exact:.3f}" + "\n"
        + rf"PrO-SA ($N=1$): {mass_prosa:.3f}" + "\n"
        + rf"Bayes: {mass_bayes:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=4.6,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.legend(
        loc="upper left", fontsize=4.4, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.25, borderpad=0.20, labelspacing=0.16,
    )
    ax.set_xlim(-1.45, 3.0)
    ax.set_ylim(0.0, ymax_1a)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel("Marginal density")
    clean_ax(ax, ygrid=True)

    df_1a = pd.DataFrame({
        "log_ka": ka_grid,
        "exact_q_star": p_exact,
        "prosa_n1": p_prosa,
        "bayes_tempered": p_bayes,
    })
    save_panel(fig, "fig1a_theoph_fit", df_1a)

    # ---- 1a companion: Empirical KDE (12 subjects, Scott's rule) + stacked 12-subject dots ----
    from scipy.stats import gaussian_kde

    kde_subj = gaussian_kde(ka_subj, bw_method="scott")
    p_kde = kde_subj(ka_grid)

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
    ax.plot(ka_grid, p_prosa, color=PAL["prosa"], ls="--", lw=1.25, zorder=6, label=r"PrO-SA ($N=1$)")
    ax.scatter([ka_grid[pk_hi]], [p_prosa[pk_hi]], color=PAL["prosa"], marker="*", s=26, zorder=8)
    ax.plot(ka_grid, p_bayes, color=PAL["bayes_1"], ls="-.", lw=1.10, zorder=3, label="Bayes")

    ax.text(
        0.97, 0.96,
        rf"$P(k_a > 3)$:" + "\n"
        + rf"Subjects: {int(np.sum(ka_subj >= log3))}/12 ({np.mean(ka_subj >= log3):.3f})" + "\n"
        + rf"Exact $Q^\star$: {mass_exact:.3f}" + "\n"
        + rf"PrO-SA ($N=1$): {mass_prosa:.3f}" + "\n"
        + rf"Bayes: {mass_bayes:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=4.2,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.legend(
        loc="upper left", fontsize=4.2, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.20, borderpad=0.18, labelspacing=0.15,
    )
    ax.set_xlim(-1.45, 3.0)
    ax.set_ylim(0.0, ymax_1a)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel("Marginal density")
    clean_ax(ax, ygrid=True)

    df_1a_kde = pd.DataFrame({
        "log_ka": ka_grid,
        "exact_q_star": p_exact,
        "prosa_n1": p_prosa,
        "bayes_tempered": p_bayes,
        "empirical_kde_scott": p_kde,
    })
    save_panel(fig, "fig1a_theoph_fit_kde", df_1a_kde)

    # ---- 1b: Fixed-budget N*T = 6.4e4, log score, 10 seeds ----
    df_fb = pd.read_csv(JOB1_DIR / "fixed_budget_log_crps_mmd.csv")
    sub_fb = df_fb[(df_fb["tier"] == "bateman") & (df_fb["score"] == "log")].copy()

    fig, ax = make_panel_fig(SIZE_3)
    rows_1b = []
    # PrO-SA from N=1..64; baselines strictly from N>=4
    series_1b = [
        ("STRIDE",  "PrO-SA",  PAL["prosa"],    "-",  "o", 1, 5),
        ("PP-MCMC", "PP-MCMC", PAL["pp_block"], "-.", "^", 4, 4),
        ("MFLD",    "MFLD",    PAL["mfld"],     ":",  "s", 4, 4),
    ]
    for m_raw, m_disp, col, ls, mk, n_min, zo in series_1b:
        sm = sub_fb[(sub_fb["method"] == m_raw) & (sub_fb["N"] >= n_min)]
        ns = sorted(sm["N"].unique())
        meds, q25s, q75s, means, sds = [], [], [], [], []
        for nv in ns:
            vals = sm[sm["N"] == nv]["V_exact"].to_numpy(dtype=np.float64)
            meds.append(float(np.median(vals)))
            q25s.append(float(np.quantile(vals, 0.25)))
            q75s.append(float(np.quantile(vals, 0.75)))
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)))
            rows_1b.append(dict(
                method=m_disp, N=int(nv), V_median=meds[-1],
                V_q25=q25s[-1], V_q75=q75s[-1], V_mean=means[-1], V_sd=sds[-1],
            ))
        ns_a = np.asarray(ns, dtype=np.float64)
        ax.plot(ns_a, meds, color=col, ls=ls, marker=mk, lw=1.15, ms=3.2, zorder=zo, label=m_disp)
        ax.fill_between(ns_a, q25s, q75s, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        if m_disp == "PrO-SA" and 1 in ns:
            ax.scatter([1.0], [meds[0]], color=col, marker="*", s=38, zorder=zo + 2)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel(r"Particles $N$ ($N \cdot T = 6.4\times 10^4$)")
    ax.set_ylabel(r"Exact error $D_L(z, z^\star)$")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="center left", fontsize=5.0, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.4, borderpad=0.24, labelspacing=0.20,
    )
    save_panel(fig, "fig1b_theoph_fixed_budget", pd.DataFrame(rows_1b))

    # ---- 1b (mean ± 1 SD version, paper Fig. 3a with SD bands) ----
    fig, ax = make_panel_fig(SIZE_3)
    for m_raw, m_disp, col, ls, mk, n_min, zo in series_1b:
        sm = sub_fb[(sub_fb["method"] == m_raw) & (sub_fb["N"] >= n_min)]
        ns = sorted(sm["N"].unique())
        means, lo_sd, hi_sd = [], [], []
        for nv in ns:
            vals = sm[sm["N"] == nv]["V_exact"].to_numpy(dtype=np.float64)
            m_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1))
            means.append(m_v)
            lo_sd.append(max(m_v - sd_v, 1e-7))
            hi_sd.append(m_v + sd_v)
        ns_a = np.asarray(ns, dtype=np.float64)
        ax.plot(ns_a, means, color=col, ls=ls, marker=mk, lw=1.15, ms=3.2, zorder=zo, label=m_disp)
        ax.fill_between(ns_a, lo_sd, hi_sd, color=col, alpha=0.20, lw=0, zorder=zo - 1)
        if m_disp == "PrO-SA" and 1 in ns:
            ax.scatter([1.0], [means[0]], color=col, marker="*", s=38, zorder=zo + 2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel(r"Particles $N$ ($N \cdot T = 6.4\times 10^4$)")
    ax.set_ylabel(r"Exact error $D_L(z, z^\star)$")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="center left", fontsize=5.0, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.4, borderpad=0.24, labelspacing=0.20,
    )
    save_panel(fig, "fig1b_theoph_fixed_budget_sd", pd.DataFrame(rows_1b))

    # ---- 1c: N*t collapse (Bateman log score, 10 seeds, post-transient t in [8k, 20k]) ----
    df_dc = pd.read_csv(JOB1_DIR / "theoph_full_dense_checkpoints.csv")
    df_dc = df_dc[df_dc["tier"] == "bateman"].copy()

    fig, ax = make_panel_fig(SIZE_3)
    rows_1c = []
    t_min_collapse = 8000

    prosa_n_styles = [
        (1,  PAL["prosa"],      "--", 1.25, 7),
        (4,  PAL["prosa_lt"],   "-",  1.20, 6),
        (8,  PAL["prosa"],      "-",  1.25, 6),
        (32, PAL["prosa_dark"], "-",  1.30, 6),
    ]
    for nv, col, ls, lw, zo in prosa_n_styles:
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
                rows_1c.append(dict(method="PrO-SA", N=int(nv), checkpoint=int(ck), Nt=nt, V_median=med, V_q25=q25, V_q75=q75))
                nts.append(nt); meds.append(med); q25s.append(q25); q75s.append(q75)
        ax.plot(nts, meds, color=col, ls=ls, lw=lw, zorder=zo)
        ax.fill_between(nts, q25s, q75s, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        if nv == 1 and nts:
            ax.scatter([nts[-1]], [meds[-1]], color=col, marker="*", s=34, zorder=zo + 2)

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

    # Direct inline N labels
    ax.text(1.25e4, 2.0e-5, r"$N{=}1$",  fontsize=4.7, color=PAL["prosa_dark"], ha="center", va="top")
    ax.text(5.4e4,  5.8e-6, r"$N{=}4$",  fontsize=4.7, color=PAL["prosa_dark"], ha="left",   va="top")
    ax.text(1.40e5, 2.6e-6, r"$N{=}8$",  fontsize=4.7, color=PAL["prosa_dark"], ha="center", va="top")
    ax.text(4.3e5,  7.5e-7, r"$N{=}32$", fontsize=4.7, color=PAL["prosa_dark"], ha="center", va="top")

    ax.text(9.0e4,  2.95e-2, r"$N{=}4$",  fontsize=4.7, color="#333333", ha="left", va="center")
    ax.text(1.75e5, 1.02e-2, r"$N{=}8$",  fontsize=4.7, color="#333333", ha="left", va="center")
    ax.text(2.35e5, 6.8e-5,  r"$N{=}32$", fontsize=4.7, color="#333333", ha="right", va="center")

    nt_ref = np.array([7.0e3, 7.0e5])
    y_ref = 1.6 / nt_ref
    ax.plot(nt_ref, y_ref, color="#777777", ls="--", lw=0.75, zorder=2)
    ax.text(4.8e4, 6.2e-5, r"$\propto (N t)^{-1}$", fontsize=5.0, color="#555555", rotation=-26)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6.0e3, 9.0e5)
    ax.set_ylim(3.2e-7, 1.0e-1)
    ax.set_xlabel(r"Total particle updates $N \cdot t$")
    ax.set_ylabel(r"Exact error $D_L(z, z^\star)$")
    clean_ax(ax, ygrid=True)
    h_1c = [
        mlines.Line2D([], [], color=PAL["prosa"], ls="--", lw=1.20, marker="*", ms=4.4, label=r"PrO-SA ($N=1$)"),
        mlines.Line2D([], [], color=PAL["prosa_dark"], ls="-", lw=1.25, label="PrO-SA"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="-.", lw=1.10, label="PP-MCMC"),
        mlines.Line2D([], [], color=PAL["mfld"], ls=":", lw=1.15, label="MFLD"),
    ]
    ax.legend(
        handles=h_1c, loc="lower left", fontsize=4.2, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.14,
    )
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
        (xs_j, m_j, sd_j, r"$J(Q_{\bar z_t}) - J(Q^\star)$", PAL["prosa"], "--", 1.20, 5),
        (xs_f, m_f, sd_f, r"$\mathrm{KL}(Q_{\bar z_t} \Vert Q^\star)$", PAL["kl_fwd"], "-.", 1.10, 4),
        (xs_r, m_r, sd_r, r"$\mathrm{KL}(Q^\star \Vert Q_{\bar z_t})$", PAL["kl_rev"], ":", 1.20, 4),
    ]:
        ax.plot(xs, m, label=lab, color=col, ls=ls, lw=lw, zorder=zo)
        if not is_single:
            lo = np.maximum(m - sd, m * 0.25)
            ax.fill_between(xs, lo, m + sd, color=col, alpha=0.11, lw=0, zorder=zo - 1)

    if is_single:
        ax.plot(
            xs_c, m_c, "o", color=PAL["cert"], mfc="white", mec=PAL["cert"],
            ms=4.0, mew=1.1, zorder=9, label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$",
        )
    else:
        lo_c = np.minimum(sd_c, m_c * 0.70)
        ax.errorbar(
            xs_c, m_c, yerr=[lo_c, sd_c], fmt="o", color=PAL["cert"], mfc="white", mec=PAL["cert"],
            ms=3.9, mew=1.05, elinewidth=0.8, capsize=1.6, zorder=9,
            label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9, 25000)
    ax.set_ylim(7.0e-6 if N_val >= 16 else 1.2e-5, 4.0e1)
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel("Divergence / gap (nats)")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="lower left", fontsize=5.0, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.45, borderpad=0.24, labelspacing=0.18,
    )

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
    """Gather all certified Senate z_bar runs from Job 2 (10 seeds + seed-0 controls)."""
    sc = json.loads((JOB2_DIR / "senate_qz_certs.json").read_text())["seeds"]
    df_ps = pd.read_csv(JOB2_DIR / "senate_per_seed.csv")
    traces_s = json.loads((JOB2_DIR / "senate_online_traces.json").read_text())["seeds"]

    # Lookup (seed, slug) -> (gpu_wall_s, nll)
    wall_map: Dict[Tuple[int, str], float] = {}
    ens_map: Dict[Tuple[int, str], float] = {}
    for _, r in df_ps.iterrows():
        key = (int(r["seed"]), str(r["slug"]))
        if pd.notna(r["gpu_wall_s"]):
            wall_map[key] = float(r["gpu_wall_s"])
        if pd.notna(r["nll"]):
            ens_map[key] = float(r["nll"])

    # Interpolate seed-0 NRPT intermediate checkpoint GPU wall-clock times (T=30k, T=60k)
    nrpt_tr0 = traces_s["0"]["solvers"]["stride_nrpt_N1_T120k"]["trace"]
    nrpt_steps_arr = np.array([float(p["step"]) for p in nrpt_tr0], dtype=np.float64)
    nrpt_walls_arr = np.array([float(p["wall_s"]) for p in nrpt_tr0], dtype=np.float64)

    def _opt_float(val: Any, fallback: float = float("nan")) -> float:
        return float(fallback) if val is None else float(val)

    rows: List[Dict[str, Any]] = []
    for sk in sorted(sc.keys(), key=int):
        s = int(sk)
        for ck, r in sorted(sc[sk].items()):
            if ck.endswith("_zfinal"):
                continue
            src = str(r.get("source_slug", ck.replace("_zbar", "")))
            if ck.startswith("stride_nrpt"):
                m_fam, kern, nv = "PrO-SA (NRPT)", "NRPT", 1
                tv = 30000 if "T30k" in ck else (60000 if "T60k" in ck else 120000)
                s_it = 1
                if tv < 120000 and s == 0:
                    wall = float(np.interp(float(tv), nrpt_steps_arr, nrpt_walls_arr))
                else:
                    wall = wall_map.get((s, "stride_nrpt_N1_T120k"), float("nan"))
                ens_nll = _opt_float(r.get("ens_nll"), ens_map.get((s, "stride_nrpt_N1_T120k"), float("nan")))
            elif ck.startswith("stride_block"):
                m_fam, kern = "PrO-SA", "Block"
                nv = int(ck.split("_N")[1].split("_")[0])
                tv = 200000 if "T200k" in ck else (100000 if "T100k" in ck else 20000)
                s_it = 2 if "_s2_" in ck else 1
                wall = wall_map.get((s, src), _opt_float(r.get("wall_s")))
                ens_nll = _opt_float(r.get("ens_nll"), ens_map.get((s, src), float("nan")))
            elif ck.startswith("pp_block"):
                m_fam, kern = "PP-MCMC (Block)", "Block"
                nv = int(ck.split("_N")[1].split("_")[0])
                tv = 20000
                s_it = 1
                wall = wall_map.get((s, src), _opt_float(r.get("wall_s")))
                ens_nll = _opt_float(r.get("ens_nll"), ens_map.get((s, src), float("nan")))
            elif ck.startswith("pp_joint"):
                m_fam, kern = "PP-MCMC (Joint)", "Joint"
                nv = int(ck.split("_N")[1].split("_")[0])
                tv = 20000
                s_it = 1
                wall = wall_map.get((s, src), _opt_float(r.get("wall_s")))
                ens_nll = _opt_float(r.get("ens_nll"), ens_map.get((s, src), float("nan")))
            else:
                continue
            if not m_fam.startswith("PrO-SA") and nv < 8:
                continue
            rhat = _opt_float(r.get("rhat_logq"), 1.0)
            clean_key = ck.replace("stride", "prosa")
            rows.append(dict(
                seed=s, key=clean_key, method=m_fam, kernel=kern, N=nv, T=tv, s_it=s_it,
                qz_nll=_opt_float(r["qz_nll"]),
                ens_nll=ens_nll,
                gap_plugin=_opt_float(r["gap_plugin"]),
                gap_split=_opt_float(r.get("gap_split")),
                rhat_logq=rhat,
                failed_mix=bool(rhat > 1.05),
                wall_s=float(wall),
            ))
    return pd.DataFrame(rows)


def build_fig2() -> None:
    print("\n=== Building Fig 2 (Duality gap as certificate: 2a, 2b, 2c) ===", flush=True)
    df_est = pd.read_csv(JOB1_DIR / "duality_gap_estimators.csv")

    _make_fig2a_variant(df_est, 32, "fig2a_theoph_gap", single_seed=None)
    _make_fig2a_variant(df_est, 32, "fig2a_theoph_gap_seed10", single_seed=10)
    _make_fig2a_variant(df_est, 1, "fig2a_theoph_gap_N1", single_seed=None)

    # ---- 2b: Senate held-out NLL of tilt Q_{z_bar} vs certified gap (plug-in), OLS linear fit ----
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
    ax.text(2.7e-1, ens_mean + 0.005, "Particle ensemble", fontsize=5.0, color="#666666", ha="right", va="bottom")

    g_grid = np.geomspace(float(np.min(x_gap)) * 0.80, float(np.max(x_gap)) * 1.15, 200)
    ax.plot(g_grid, a_ic + b_sl * g_grid, color="#222222", ls="--", lw=1.0, zorder=2)

    m_styles = {
        "PrO-SA":          (PAL["prosa"], "o"),
        "PrO-SA (NRPT)":   (PAL["prosa_dark"], "D"),
        "PP-MCMC (Block)": (PAL["pp_block"], "^"),
        "PP-MCMC (Joint)": (PAL["pp_joint"], "v"),
    }
    for _, row in df_s.iterrows():
        col, mk = m_styles[row["method"]]
        if row["method"] == "PrO-SA" and int(row["N"]) == 1:
            mk = "*"
            ms = 34
        else:
            ms = 20
        fc = "white" if row["failed_mix"] else col
        ax.scatter(
            [row["gap_plugin"]], [row["qz_nll"]],
            facecolor=fc, edgecolor=col, marker=mk, s=ms, lw=0.8, alpha=0.88, zorder=5,
        )

    # Label clean representative seed-0 points
    annot_specs = [
        ("PrO-SA (NRPT)",   1, 120000, "1 (NRPT)", (-4.0, 12.0)),
        ("PP-MCMC (Block)", 64, 20000, "64",       (-12.0, 5.0)),
        ("PrO-SA",          16, 20000, "16",       (-13.0, 4.5)),
        ("PrO-SA",          1,  20000, "1 (20k)",  (5.0, -5.0)),
        ("PP-MCMC (Block)", 16, 20000, "16",       (5.0, -6.5)),
        ("PP-MCMC (Joint)", 16, 20000, "16",       (-13.0, 4.5)),
    ]
    s0_df = df_s[df_s["seed"] == 0]
    for mf, nv, tv, txt, (dx, dy) in annot_specs:
        hit = s0_df[(s0_df["method"] == mf) & (s0_df["N"] == nv) & (s0_df["T"] == tv)]
        if len(hit) == 0:
            continue
        r = hit.iloc[0]
        ax.annotate(
            txt, (r["gap_plugin"], r["qz_nll"]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=4.6, color="#222222",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.25),
        )

    ax.text(
        0.04, 0.95,
        rf"$\mathrm{{NLL}} = {a_ic:.4f} + {b_sl:.2f}\,\overline{{\mathcal{{G}}}}$" + "\n"
        + rf"$R^2 = {r2:.3f}$ ($n = {len(df_s)}$)",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xscale("log")
    ax.set_xlim(3.8e-3, 3.0e-1)
    ax.set_ylim(0.222, 0.480)
    ax.set_xlabel(r"Certified duality gap $\overline{\mathcal{G}}(\bar z)$ (plug-in, nats)")
    ax.set_ylabel(r"Held-out NLL of tilt $Q_{\bar z}$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    h_2b = [
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="*", ms=5.0, label=r"PrO-SA ($N=1$)"),
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="o", ms=3.5, label="PrO-SA (Block)"),
        mlines.Line2D([], [], color=PAL["prosa_dark"], ls="none", marker="D", ms=3.3, label="PrO-SA (NRPT)"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="none", marker="^", ms=3.5, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls="none", marker="v", ms=3.5, label="PP-MCMC (Joint)"),
    ]
    ax.legend(
        handles=h_2b, loc="upper left", bbox_to_anchor=(0.015, 0.72), fontsize=4.6, ncol=2,
        columnspacing=0.6, handletextpad=0.25, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", borderpad=0.22, labelspacing=0.18,
    )
    save_panel(fig, "fig2b_senate_nll_vs_gap", df_s)

    # ---- 2c: MovieLens held-out NLL of tilt Q_{z_bar} vs SMCv3 certified gap (incl. PrO-SA (MB)) ----
    df_mc = pd.read_csv(JOB3_DIR / "movielens_certs.csv")
    df_mc = df_mc[df_mc["z_field"] == "z_bar"].copy()

    def _ml_cert_family(ck: str) -> str:
        if ck.startswith("mb_stride"):
            return "PrO-SA (MB)"
        if ck.startswith("stride_nrpt"):
            return "PrO-SA (NRPT)"
        if ck.startswith("stride_N1_"):
            return "PrO-SA (N=1)"
        if ck.startswith("stride_N16_"):
            return "PrO-SA (N=16)"
        if ck.startswith("pp_bip"):
            return "PP-MCMC (Block)"
        if ck.startswith("pp_joint"):
            return "PP-MCMC (Joint)"
        return ck

    df_mc["family"] = df_mc["cert_key"].map(_ml_cert_family)
    df_mc["method_clean"] = df_mc["method"].astype(str).str.replace("MB-STRIDE", "PrO-SA (MB)", regex=False).str.replace("STRIDE-NRPT", "PrO-SA (NRPT)", regex=False).str.replace("STRIDE", "PrO-SA", regex=False)
    df_mc["cert_key_clean"] = df_mc["cert_key"].astype(str).str.replace("mb_stride", "prosa_mb", regex=False).str.replace("stride", "prosa", regex=False)

    xg_all = df_mc["gap_jk"].to_numpy(dtype=np.float64)
    yg_all = df_mc["test_nll"].to_numpy(dtype=np.float64)
    b_ml, a_ml = np.polyfit(xg_all, yg_all, 1)
    r2_ml = 1.0 - float(np.sum((yg_all - (a_ml + b_ml * xg_all)) ** 2) / np.sum((yg_all - np.mean(yg_all)) ** 2))
    # Full-batch only R^2 for log
    fb_mask = df_mc["family"] != "PrO-SA (MB)"
    xg_fb, yg_fb = xg_all[fb_mask], yg_all[fb_mask]
    b_fb, a_fb = np.polyfit(xg_fb, yg_fb, 1)
    r2_fb = 1.0 - float(np.sum((yg_fb - (a_fb + b_fb * xg_fb)) ** 2) / np.sum((yg_fb - np.mean(yg_fb)) ** 2))
    ens_ml = float(df_mc[df_mc["family"].isin(["PrO-SA (N=16)", "PrO-SA (N=1)"])]["ens_test_nll"].mean())
    print(
        f"  [fig2c OLS] all n={len(df_mc)}: NLL={a_ml:.4f}+{b_ml:.2f}*gap (R^2={r2_ml:.4f}) | "
        f"full-batch n={int(fb_mask.sum())}: NLL={a_fb:.4f}+{b_fb:.2f}*gap (R^2={r2_fb:.4f})",
        flush=True,
    )

    fig, ax = make_panel_fig(SIZE_2)
    ax.axhline(ens_ml, color="#777777", ls=":", lw=0.85, zorder=1)
    ax.text(4.2e-1, ens_ml + 0.005, "Particle ensemble", fontsize=4.9, color="#666666", ha="right", va="bottom")

    g_grid_ml = np.geomspace(float(np.min(xg_all)) * 0.75, float(np.max(xg_all)) * 1.15, 200)
    ax.plot(g_grid_ml, a_ml + b_ml * g_grid_ml, color="#222222", ls="--", lw=1.0, zorder=2)

    ml_styles = {
        "PrO-SA (N=1)":    (PAL["prosa"],      "*", 34),
        "PrO-SA (N=16)":   (PAL["prosa"],      "o", 20),
        "PrO-SA (NRPT)":   (PAL["prosa_dark"], "D", 22),
        "PrO-SA (MB)":     (PAL["prosa_mb"],   "s", 22),
        "PP-MCMC (Block)": (PAL["pp_block"],   "^", 20),
        "PP-MCMC (Joint)": (PAL["pp_joint"],   "v", 20),
    }
    for _, row in df_mc.iterrows():
        col, mk, ms = ml_styles[row["family"]]
        ax.scatter(
            [row["gap_jk"]], [row["test_nll"]],
            facecolor=col, edgecolor="white" if mk != "*" else col,
            marker=mk, s=ms, lw=0.45, alpha=0.88, zorder=5,
        )

    ax.text(
        0.04, 0.95,
        rf"$\mathrm{{NLL}} = {a_ml:.4f} + {b_ml:.2f}\,\overline{{\mathcal{{G}}}}$" + "\n"
        + rf"$R^2 = {r2_ml:.3f}$ ($n = {len(df_mc)}$)",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.4,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xscale("log")
    ax.set_xlim(9.0e-4, 4.8e-1)
    ax.set_ylim(1.162, 1.435)
    ax.set_xlabel(r"Certified duality gap $\overline{\mathcal{G}}(\bar z)$ (SMCv3, nats)")
    ax.set_ylabel(r"Held-out NLL of tilt $Q_{\bar z}$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    h_2c = [
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="*", ms=5.0, label=r"PrO-SA ($N=1$)"),
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="o", ms=3.5, label=r"PrO-SA ($N=16$)"),
        mlines.Line2D([], [], color=PAL["prosa_dark"], ls="none", marker="D", ms=3.3, label="PrO-SA (NRPT)"),
        mlines.Line2D([], [], color=PAL["prosa_mb"], ls="none", marker="s", ms=3.3, label="PrO-SA (MB)"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="none", marker="^", ms=3.5, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls="none", marker="v", ms=3.5, label="PP-MCMC (Joint)"),
    ]
    ax.legend(
        handles=h_2c, loc="upper left", bbox_to_anchor=(0.015, 0.72), fontsize=4.5, ncol=2,
        columnspacing=0.6, handletextpad=0.25, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", borderpad=0.22, labelspacing=0.18,
    )
    df_mc_out = df_mc[[
        "seed", "cert_key_clean", "family", "method_clean", "N", "T", "s_it",
        "ens_test_nll", "test_nll", "gap_jk", "gap_plug", "rhat_logq", "wall_seconds",
    ]].rename(columns={"cert_key_clean": "cert_key", "method_clean": "method"})
    save_panel(fig, "fig2c_movielens_nll_vs_gap", df_mc_out)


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
    endpoint_overlays: List[Tuple[str, float, float, float, Dict[str, Any]]] | None = None,
    legend_loc: str = "upper right",
    legend_fontsize: float = 4.2,
    legend_bbox: Tuple[float, float] | None = None,
    legend_ncol: int = 1,
) -> None:
    fig, ax = make_panel_fig(SIZE_3)
    rows = []
    x_col = "wall_s" if x_mode == "time" else "iteration"
    for blab, bm, berr, bcol, bls in bayes_refs:
        ax.axhline(bm, color=bcol, ls=bls, lw=0.85, zorder=2, label=blab)
        if berr > 0:
            ax.axhspan(bm - berr, bm + berr, color=bcol, alpha=0.10, lw=0, zorder=1)
        rows.append({"method": f"ref:{blab}", x_col: np.nan, "nll_mean": float(bm), err_col: float(berr)})

    max_x = 10.0
    for cname, xs, ym, yerr, ramp_x, st in traces_by_curve:
        max_x = max(max_x, float(np.max(xs)))
        mk = st.get("marker", None)
        ms = st.get("ms", 2.4)
        mev = st.get("markevery", None)
        ax.plot(
            xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=mk, ms=ms, markevery=mev, zorder=st["zorder"], label=cname,
        )
        if np.any(yerr > 0):
            ax.fill_between(xs, ym - yerr, ym + yerr, color=st["color"], alpha=0.16, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end", False):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim[0] <= ym[ri] <= ylim[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, ei in zip(xs, ym, yerr):
            rows.append({
                "method": cname,
                x_col: float(xi * 1000.0) if x_mode == "iter" else float(xi),
                "nll_mean": float(yi),
                err_col: float(ei),
            })

    # Optional exact full-tail checkpoint/endpoint markers (e.g., MovieLens where trace tracker thinned tail_ring)
    if endpoint_overlays:
        for cname, ex, ey, eerr, est in endpoint_overlays:
            max_x = max(max_x, float(ex))
            mk = est.get("marker", "o")
            ms = est.get("s", 22)
            col = est["color"]
            ec = est.get("edgecolor", "white")
            fc = est.get("facecolor", col)
            zo = est.get("zorder", 9)
            if "connect_from_y" in est:
                y0 = float(est["connect_from_y"])
                ax.plot([ex, ex], [y0, ey], color=col, ls=":", lw=0.65, alpha=0.75, zorder=zo - 1)
            ax.scatter([ex], [ey], facecolor=fc, edgecolor=ec, marker=mk, s=ms, lw=0.6, zorder=zo)
            rows.append({
                "method": f"exact_full_tail:{cname}",
                x_col: float(ex * 1000.0) if x_mode == "iter" else float(ex),
                "nll_mean": float(ey),
                err_col: float(eerr),
            })

    if x_mode == "time":
        ax.set_xscale("log")
        ax.set_xlim(xlim_lo, max_x * 1.25)
        ax.set_xlabel("GPU wall-clock (s)")
        clean_ax(ax, ygrid=True, xgrid=True)
    elif x_mode == "iter_log":
        ax.set_xscale("log")
        ax.set_xlim(xlim_lo, max_x * 1.22)
        ax.set_xlabel(r"Iteration $t$ (log scale)")
        clean_ax(ax, ygrid=True, xgrid=True)
    else:
        ax.set_xlim(0.0, max_x * 1.05)
        ax.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
        clean_ax(ax, ygrid=True, xgrid=False)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Held-out NLL (nats)")
    if show_legend:
        leg_kw: Dict[str, Any] = dict(
            loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize, frameon=True, framealpha=0.94,
            edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.14, columnspacing=0.55,
        )
        if legend_bbox is not None:
            leg_kw["bbox_to_anchor"] = legend_bbox
        ax.legend(**leg_kw)
    save_panel(fig, stem, pd.DataFrame(rows))


def _agg_trace_curve(
    seeds_dict: Dict[str, Any],
    slug: str,
    ramp_step: int | None = None,
    *,
    x_mode: str = "time",
    use_se: bool = False,
    min_step: int = 100,
    max_step: int | None = None,
    is_mb: bool = False,
):
    xs_l, ys_l = [], []
    steps_ref = None
    for sk in sorted(seeds_dict.keys(), key=int):
        sols = seeds_dict[sk].get("solvers", {})
        if slug not in sols:
            continue
        pts = sols[slug]["trace"]
        if is_mb:
            st = np.array([p["epoch"] for p in pts], dtype=np.int64)
            m = st >= 1
            if steps_ref is None:
                steps_ref = st[m]
            xv = np.array([p["wall_seconds"] for p in pts], dtype=np.float64)[m]
            yv = np.array([p["test_nll"] for p in pts], dtype=np.float64)[m]
        else:
            st = np.array([p["step"] for p in pts], dtype=np.int64)
            m = st >= min_step
            if max_step is not None:
                m = m & (st <= max_step)
            if steps_ref is None:
                steps_ref = st[m]
            if x_mode == "time":
                xv = np.array([p["wall_s"] for p in pts], dtype=np.float64)[m]
            elif x_mode == "iter_log":
                xv = st[m].astype(np.float64)
            else:
                xv = st[m].astype(np.float64) / 1000.0
            yv = np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m]
        xs_l.append(xv)
        ys_l.append(yv)
    X, Y = np.vstack(xs_l), np.vstack(ys_l)
    xm = np.mean(X, axis=0)
    ym = np.mean(Y, axis=0)
    if Y.shape[0] >= 2:
        ysd = np.std(Y, axis=0, ddof=1)
        yerr = ysd / math.sqrt(float(Y.shape[0])) if use_se else ysd
    else:
        yerr = np.zeros_like(ym)
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if (ramp_step is not None and steps_ref is not None) else None
    return xm, ym, yerr, ramp_x


def build_fig3() -> None:
    print("\n=== Building Fig 3 (Dimension scaling: 3a, 3b, 3c + gap panels 3d, 3e, 3f) ===", flush=True)
    st_s16 = dict(color=PAL["prosa"], ls="-", lw=1.35, zorder=6)
    st_s1  = dict(color=PAL["prosa"], ls="--", lw=1.15, zorder=7, star_end=True)
    st_s1_no_star = dict(color=PAL["prosa"], ls="--", lw=1.15, zorder=7, star_end=False)
    st_nrpt = dict(color=PAL["prosa_dark"], ls="-", lw=1.05, zorder=5)
    st_mb64 = dict(color=PAL["prosa_mb"], ls="-", lw=1.25, marker="d", ms=2.2, markevery=3, zorder=8)
    st_mb16 = dict(color=PAL["prosa_mb_lt"], ls="--", lw=1.00, zorder=5)
    st_pp  = dict(color=PAL["pp_block"], ls="-.", lw=1.15, zorder=4)
    st_mf  = dict(color=PAL["mfld"], ls=":", lw=1.20, zorder=5)

    # ---- Load Senate (10 seeds) ----
    s_ms = json.loads((JOB2_DIR / "senate_online_traces.json").read_text())["seeds"]
    s_keys = sorted(s_ms.keys(), key=int)
    b1_s = np.array([float(s_ms[k]["refs"]["ideal_1d_nll"]) for k in s_keys])
    b2_s = np.array([float(s_ms[k]["refs"]["ideal_2d_nll"]) for k in s_keys])

    # ---- Load House (10 seeds) ----
    h_ms = json.loads((JOB2_DIR / "house_online_traces.json").read_text())["seeds"]
    h_keys = sorted(h_ms.keys(), key=int)
    b1_h = np.array([float(h_ms[k]["refs"]["ideal_1d_nll"]) for k in h_keys])
    b2_h = np.array([float(h_ms[k]["refs"]["ideal_2d_nll"]) for k in h_keys])

    # ---- Load MovieLens (10 seeds, lambda = sqrt(n*p)) ----
    ml_tr = json.loads((JOB3_DIR / "movielens_online_traces.json").read_text())["seeds"]
    df_ml = pd.read_csv(JOB3_DIR / "movielens_per_seed.csv")

    def _ml_stat(slug: str, col: str = "tail_nll") -> Tuple[float, float, float]:
        vals = df_ml[df_ml["raw_slug"] == slug][col].dropna().to_numpy(dtype=np.float64)
        m = float(vals.mean())
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        se = sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return m, sd, se

    b2f_m, b2f_sd, b2f_se = _ml_stat("baseline_bayes_D2_flex")
    b10_m, b10_sd, b10_se = _ml_stat("baseline_bayes_D10_flex")
    mb64_m, mb64_sd, mb64_se = _ml_stat("mb_stride_N64_s1_E360")
    mb64_w, _, _ = _ml_stat("mb_stride_N64_s1_E360", "gpu_wall_seconds")
    mb64_c_m, mb64_c_sd, mb64_c_se = _ml_stat("mb_stride_N64_s1_E180_ckpt")
    mb64_c_w, _, _ = _ml_stat("mb_stride_N64_s1_E180_ckpt", "gpu_wall_seconds")
    mb16_m, mb16_sd, mb16_se = _ml_stat("mb_stride_N16_s1_E360")
    mb16_w, _, _ = _ml_stat("mb_stride_N16_s1_E360", "gpu_wall_seconds")
    s16_m, s16_sd, s16_se = _ml_stat("stride_N16_s1_T20k")
    s16_w, _, _ = _ml_stat("stride_N16_s1_T20k", "gpu_wall_seconds")
    s1_20_m, s1_20_sd, s1_20_se = _ml_stat("stride_N1_s1_T100k_ckpt_T20k")
    s1_20_w, _, _ = _ml_stat("stride_N1_s1_T100k_ckpt_T20k", "gpu_wall_seconds")
    s1_100_m, s1_100_sd, s1_100_se = _ml_stat("stride_N1_s1_T100k")
    s1_100_w, _, _ = _ml_stat("stride_N1_s1_T100k", "gpu_wall_seconds")
    pp_m, pp_sd, pp_se = _ml_stat("pp_bip_N16_T20k")
    pp_w, _, _ = _ml_stat("pp_bip_N16_T20k", "gpu_wall_seconds")
    mf_m, mf_sd, mf_se = _ml_stat("mfld_N16_T20k")
    mf_w, _, _ = _ml_stat("mfld_N16_T20k", "gpu_wall_seconds")

    for x_mode, suffix, xlo_rc, xlo_ml, use_se in [
        ("time",     "time",         0.25, 0.25, False),
        ("iter",     "iter",         0.0,  0.0,  True),
        ("iter",     "iter_sd",      0.0,  0.0,  False),
        ("iter_log", "iter_logx",    90.0, 90.0, True),
        ("iter_log", "iter_logx_sd", 90.0, 90.0, False),
    ]:
        err_col = "nll_se" if use_se else "nll_sd"
        div_s = math.sqrt(len(b1_s)) if use_se else 1.0
        div_h = math.sqrt(len(b1_h)) if use_se else 1.0

        refs_3a = [
            (r"Bayes ($k=1$)", float(b1_s.mean()), float(b1_s.std(ddof=1) / div_s), PAL["bayes_1"], "--"),
            (r"Bayes ($k=2$)", float(b2_s.mean()), float(b2_s.std(ddof=1) / div_s), PAL["bayes_2"], ":"),
        ]
        refs_3b = [
            (r"Bayes ($k=1$)", float(b1_h.mean()), float(b1_h.std(ddof=1) / div_h), PAL["bayes_1"], "--"),
            (r"Bayes ($k=2$)", float(b2_h.mean()), float(b2_h.std(ddof=1) / div_h), PAL["bayes_2"], ":"),
        ]

        # ---- 3a: Senate (10 seeds; Fig. 3b in paper) ----
        curves_3a = [
            ("PrO-SA ($N=16$)",  *_agg_trace_curve(s_ms, "stride_block_N16_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se), st_s16),
            ("PrO-SA ($N=1$)",   *_agg_trace_curve(s_ms, "stride_block_N1_T20k",  ramp_step=4000, x_mode=x_mode, use_se=use_se), st_s1),
            ("PP-MCMC ($N=16$)", *_agg_trace_curve(s_ms, "pp_block_N16_T20k",     x_mode=x_mode, use_se=use_se),                 st_pp),
            ("MFLD ($N=16$)",    *_agg_trace_curve(s_ms, "mfld_N16_T20k",         x_mode=x_mode, use_se=use_se),                 st_mf),
        ]
        if x_mode == "time":
            curves_3a.insert(
                2,
                ("PrO-SA (NRPT, $N=1$)", *_agg_trace_curve(s_ms, "stride_nrpt_N1_T120k", ramp_step=3000, x_mode=x_mode, use_se=use_se), st_nrpt),
            )
        ylim_3a = (0.228, 0.270) if (not use_se and x_mode != "time") else (0.232, 0.266)
        _plot_fig3_nll_panel(
            f"fig3a_senate_nll_{suffix}", curves_3a, refs_3a,
            ylim=ylim_3a, xlim_lo=xlo_rc, show_legend=True, x_mode=x_mode, err_col=err_col,
        )

        # ---- 3b: House (10 seeds) ----
        curves_3b = [
            ("PrO-SA ($N=16$)",  *_agg_trace_curve(h_ms, "stride_block_N16_T20k", ramp_step=4000, x_mode=x_mode, use_se=use_se), st_s16),
            ("PP-MCMC ($N=16$)", *_agg_trace_curve(h_ms, "pp_block_N16_T20k",     x_mode=x_mode, use_se=use_se),                 st_pp),
            ("MFLD ($N=16$)",    *_agg_trace_curve(h_ms, "mfld_N16_T20k",         x_mode=x_mode, use_se=use_se),                 st_mf),
        ]
        _plot_fig3_nll_panel(
            f"fig3b_house_nll_{suffix}", curves_3b, refs_3b,
            ylim=(0.242, 0.294), xlim_lo=xlo_rc, show_legend=True, x_mode=x_mode, err_col=err_col,
        )

        # ---- 3c: MovieLens (10 seeds, lambda = sqrt(n*p), clean un-thinned traces) ----
        if x_mode == "time":
            refs_3c = [
                (r"Bayes ($D=2$, learnt $\sigma_0$)",  b2f_m, b2f_sd, PAL["bayes_flex"], "-."),
                (r"Bayes ($D=10$, learnt $\sigma_0$)", b10_m, b10_sd, PAL["bayes_2"],    ":"),
            ]
            c_s16 = _agg_trace_curve(ml_tr, "stride_N16_s1_T20k", ramp_step=2000, x_mode="time", use_se=False)
            c_s1  = _agg_trace_curve(ml_tr, "stride_N1_s1_T100k", ramp_step=2000, x_mode="time", use_se=False)
            c_mb64 = _agg_trace_curve(ml_tr, "mb_stride_N64_s1_E360", x_mode="time", use_se=False, is_mb=True)
            c_mb16 = _agg_trace_curve(ml_tr, "mb_stride_N16_s1_E360", x_mode="time", use_se=False, is_mb=True)
            c_pp  = _agg_trace_curve(ml_tr, "pp_bip_N16_T20k", x_mode="time", use_se=False)
            c_mf  = _agg_trace_curve(ml_tr, "mfld_N16_T20k",   x_mode="time", use_se=False)

            curves_3c = [
                ("PrO-SA ($N=16$)",      *c_s16,  st_s16),
                ("PrO-SA ($N=1$)",       *c_s1,   st_s1),
                ("PrO-SA (MB, $N=64$)",  *c_mb64, st_mb64),
                ("PrO-SA (MB, $N=16$)",  *c_mb16, st_mb16),
                ("PP-MCMC ($N=16$)",     *c_pp,   st_pp),
                ("MFLD ($N=16$)",        *c_mf,   st_mf),
            ]
            # Clean endpoint markers right ON the converged curves (zero thinning gap)
            overlays_3c = [
                ("PrO-SA ($N=16$)",            s16_w,    s16_m,    s16_sd,    dict(color=PAL["prosa"],    marker="o", s=18, zorder=10)),
                ("PrO-SA ($N=1$, $T=20$k)",    s1_20_w,  s1_20_m,  s1_20_sd,  dict(color=PAL["prosa"],    facecolor="white", edgecolor=PAL["prosa"], marker="*", s=38, zorder=10)),
                ("PrO-SA (MB, $N=64$, E360)",  mb64_w,   mb64_m,   mb64_sd,   dict(color=PAL["prosa_mb"], marker="d", s=20, zorder=11)),
                ("PrO-SA (MB, $N=16$, E360)",  mb16_w,   mb16_m,   mb16_sd,   dict(color=PAL["prosa_mb_lt"], edgecolor=PAL["prosa_mb"], marker="d", s=15, zorder=10)),
                ("PP-MCMC ($N=16$)",           pp_w,     pp_m,     pp_sd,     dict(color=PAL["pp_block"], marker="^", s=18, zorder=10)),
                ("MFLD ($N=16$)",              mf_w,     mf_m,     mf_sd,     dict(color=PAL["mfld"],     marker="s", s=16, zorder=10)),
            ]
            _plot_fig3_nll_panel(
                f"fig3c_movielens_nll_{suffix}", curves_3c, refs_3c,
                ylim=(1.170, 1.242), xlim_lo=xlo_ml, show_legend=True, x_mode=x_mode, err_col="nll_sd",
                endpoint_overlays=overlays_3c, legend_loc="upper right", legend_fontsize=3.25, legend_ncol=1,
            )
        else:
            # Iteration axis (0..20k): clean un-thinned traces; zoomed y-range matches paper Fig. 3(c)
            b10_err = b10_se if use_se else b10_sd
            mb64_err = mb64_se if use_se else mb64_sd
            refs_3c = [
                (r"Bayes ($D=10$, learnt $\sigma_0$)", b10_m,  b10_err,  PAL["bayes_2"],  ":"),
                (r"PrO-SA (MB, $N=64$, final)",        mb64_m, mb64_err, PAL["prosa_mb"], "--"),
            ]
            c_s16 = _agg_trace_curve(ml_tr, "stride_N16_s1_T20k", ramp_step=2000, x_mode=x_mode, use_se=use_se, max_step=20000)
            c_s1  = _agg_trace_curve(ml_tr, "stride_N1_s1_T100k", ramp_step=2000, x_mode=x_mode, use_se=use_se, max_step=20000)
            c_pp  = _agg_trace_curve(ml_tr, "pp_bip_N16_T20k",    x_mode=x_mode, use_se=use_se, max_step=20000)
            c_mf  = _agg_trace_curve(ml_tr, "mfld_N16_T20k",      x_mode=x_mode, use_se=use_se, max_step=20000)

            curves_3c = [
                ("PrO-SA ($N=16$)",  *c_s16, st_s16),
                ("PrO-SA ($N=1$)",   *c_s1,  st_s1),
                ("PP-MCMC ($N=16$)", *c_pp,  st_pp),
                ("MFLD ($N=16$)",    *c_mf,  st_mf),
            ]
            _plot_fig3_nll_panel(
                f"fig3c_movielens_nll_{suffix}", curves_3c, refs_3c,
                ylim=(1.170, 1.196), xlim_lo=xlo_ml, show_legend=True, x_mode=x_mode, err_col=err_col,
                endpoint_overlays=None, legend_loc="upper right", legend_fontsize=3.85,
            )

    # ---- 3d: Senate gap vs GPU wall-clock (10 seeds, mean ± 1 SD) ----
    df_sc = _collect_all_senate_certs()
    fig, ax = make_panel_fig(SIZE_3)
    rows_3d = []
    specs_3d = [
        ("PrO-SA (NRPT)",   1,  120000, r"PrO-SA (NRPT, $N=1$)",   PAL["prosa_dark"], "D", 24),
        ("PrO-SA",          16, 20000,  r"PrO-SA (Block, $N=16$)", PAL["prosa"],      "o", 24),
        ("PrO-SA",          1,  200000, r"PrO-SA (Block, $N=1$)",  PAL["prosa"],      "*", 42),
        ("PP-MCMC (Block)", 16, 20000,  r"PP-MCMC (Block, $N=16$)",PAL["pp_block"],   "^", 24),
        ("PP-MCMC (Joint)", 16, 20000,  r"PP-MCMC (Joint, $N=16$)",PAL["pp_joint"],   "v", 24),
    ]
    for mf, nv, tv, lab, col, mk, sz in specs_3d:
        sub = df_sc[(df_sc["method"] == mf) & (df_sc["N"] == nv) & (df_sc["T"] == tv)]
        if len(sub) == 0:
            continue
        wm = float(sub["wall_s"].mean())
        gm = float(sub["gap_plugin"].mean())
        gsd = float(sub["gap_plugin"].std(ddof=1)) if len(sub) > 1 else 0.0
        lo = min(gsd, gm * 0.72)
        if gsd > 0:
            ax.errorbar([wm], [gm], yerr=[[lo], [gsd]], fmt="none", ecolor=col, elinewidth=0.85, capsize=2.0, zorder=4)
        ax.scatter([wm], [gm], color=col, marker=mk, s=sz, zorder=6, label=lab)
        rows_3d.append(dict(
            method=lab, n_seeds=int(len(sub)), wall_s_mean=wm,
            gap_plugin_mean=gm, gap_plugin_sd=gsd,
            gap_split_mean=float(sub["gap_split"].mean()),
            max_rhat=float(sub["rhat_logq"].max()),
        ))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(30, 900)
    ax.set_ylim(7e-3, 2.5e-1)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([50, 100, 200, 500])
    ax.set_xticklabels(["50", "100", "200", "500"])
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel(r"Estimated gap $\overline{\mathcal{G}}(\bar z)$")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="lower left", fontsize=4.0, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handletextpad=0.25, borderpad=0.18, labelspacing=0.15,
    )
    save_panel(fig, "fig3d_senate_gap_time", pd.DataFrame(rows_3d))

    # ---- 3e: House gap vs GPU wall-clock (seed 0, ALL hollow because Prior-BG is dagger!) ----
    ch = json.loads((JOB2_DIR / "house_qz_certs.json").read_text())["seeds"]["0"]
    df_h_ps = pd.read_csv(JOB2_DIR / "house_per_seed.csv")
    h_wall_s0 = {str(r["slug"]): float(r["gpu_wall_s"]) for _, r in df_h_ps[df_h_ps["seed"] == 0].iterrows() if pd.notna(r["gpu_wall_s"])}

    fig, ax = make_panel_fig(SIZE_3)
    rows_3e = []
    for ck, src, lab, col, mk, sz in [
        ("stride_block_N16_T20k_zbar", "stride_block_N16_T20k", r"PrO-SA ($N=16$)",  PAL["prosa"],    "o", 28),
        ("pp_block_N16_T20k_zbar",     "pp_block_N16_T20k",     r"PP-MCMC ($N=16$)", PAL["pp_block"], "^", 28),
    ]:
        if ck not in ch:
            continue
        r = ch[ck]
        wm = h_wall_s0.get(src, float("nan"))
        gm = float(r["gap_plugin"])
        ax.scatter([wm], [gm], facecolor="white", edgecolor=col, marker=mk, s=sz, lw=1.05, zorder=6, label=lab)
        rows_3e.append(dict(
            method=lab, wall_s=wm, gap_plugin=gm,
            gap_split=float(r.get("gap_split", np.nan)),
            rhat_logq=float(r.get("rhat_logq", np.nan)),
            dagger_prior_bg=True,
        ))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(250, 2200)
    ax.set_ylim(1.5e-2, 1.5e-1)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([300, 500, 1000, 2000])
    ax.set_xticklabels(["300", "500", "1000", "2000"])
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel(r"Estimated gap $\overline{\mathcal{G}}(\bar z)$ ($\dagger$)")
    ax.text(
        0.04, 0.06, r"Hollow: Prior-BG ($\dagger$)",
        transform=ax.transAxes, fontsize=4.6, color="#555555",
    )
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper left", fontsize=4.4, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handletextpad=0.25, borderpad=0.20, labelspacing=0.16,
    )
    save_panel(fig, "fig3e_house_gap_time", pd.DataFrame(rows_3e))

    # ---- 3f: MovieLens gap vs GPU wall-clock (10 seeds + seed-0 MB/NRPT, SMCv3) ----
    df_mc = pd.read_csv(JOB3_DIR / "movielens_certs.csv")
    df_mc = df_mc[df_mc["z_field"] == "z_bar"].copy()
    ml_wall_map = {
        (int(r["seed"]), str(r["raw_slug"])): float(r["gpu_wall_seconds"])
        for _, r in df_ml.iterrows() if pd.notna(r["gpu_wall_seconds"])
    }
    df_mc["fit_gpu_wall_s"] = [ml_wall_map.get((int(r["seed"]), str(r["source_slug"])), np.nan) for _, r in df_mc.iterrows()]

    fig, ax = make_panel_fig(SIZE_3)
    rows_3f = []
    specs_3f = [
        ("stride_N16_s1_T20k_zbar",    r"PrO-SA ($N=16$)",        PAL["prosa"],       "o", 24),
        ("stride_N1_s1_T100k_zbar",    r"PrO-SA ($N=1$)",         PAL["prosa"],       "*", 42),
        ("stride_nrpt_N1_T20k_zbar",   r"PrO-SA (NRPT, $N=1$)",   PAL["prosa_dark"],  "D", 22),
        ("mb_stride_N64_s1_E360_zbar", r"PrO-SA (MB, $N=64$)",    PAL["prosa_mb"],    "s", 22),
        ("mb_stride_N16_s1_E360_zbar", r"PrO-SA (MB, $N=16$)",    PAL["prosa_mb_lt"], "s", 20),
        ("pp_bip_N16_T20k_zbar",       r"PP-MCMC (Block, $N=16$)",PAL["pp_block"],    "^", 24),
        ("pp_joint_N16_T20k_zbar",     r"PP-MCMC (Joint, $N=16$)",PAL["pp_joint"],    "v", 24),
    ]
    for ck, lab, col, mk, sz in specs_3f:
        sub = df_mc[df_mc["cert_key"] == ck]
        if len(sub) == 0:
            continue
        wm = float(sub["fit_gpu_wall_s"].mean())
        gm = float(sub["gap_jk"].mean())
        gsd = float(sub["gap_jk"].std(ddof=1)) if len(sub) > 1 else 0.0
        lo = min(gsd, gm * 0.72)
        if gsd > 0:
            ax.errorbar([wm], [gm], yerr=[[lo], [gsd]], fmt="none", ecolor=col, elinewidth=0.85, capsize=2.0, zorder=4)
        ec = PAL["prosa_mb"] if col == PAL["prosa_mb_lt"] else col
        ax.scatter([wm], [gm], facecolor=col, edgecolor=ec, marker=mk, s=sz, lw=0.7, zorder=6, label=lab)
        rows_3f.append(dict(
            method=lab, n_seeds=int(len(sub)), wall_s_mean=wm,
            gap_jk_mean=gm, gap_jk_sd=gsd,
            gap_plug_mean=float(sub["gap_plug"].mean()),
        ))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(40, 4500)
    ax.set_ylim(1.5e-3, 5.5e-1)
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel(r"Estimated gap $\overline{\mathcal{G}}(\bar z)$")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper right", fontsize=3.7, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handletextpad=0.22, borderpad=0.16, labelspacing=0.13,
    )
    save_panel(fig, "fig3f_movielens_gap_time", pd.DataFrame(rows_3f))


def main() -> None:
    apply_final_style()
    build_fig1()
    build_fig2()
    build_fig3()


if __name__ == "__main__":
    main()
