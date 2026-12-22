#!/usr/bin/env python3
"""Build Theophylline Appendix split panels from Job 1 clean run (one file per panel, ZERO new fits).

Data source: `artifacts/job1_theoph/` (10 seeds, Bateman & MM-ODE, Log / CRPS / MMD, 12-fold LOSO).
All labels use PrO-SA (zero STRIDE strings).

Outputs in `figures/paper_plots/final/`:
  - Fixed-T & Fixed-Budget across Log, CRPS, MMD (3-across, 2.2 x 1.75 in):
      th_ft_log, th_ft_crps, th_ft_mmd, th_fb_log, th_fb_crps, th_fb_mmd
  - Posterior Predictive Spaghetti (full, 3-across, 2.2 x 1.75 in):
      th_pp_draws, th_pp_spaghetti, th_pp_marginal
  - LOSO Predictive Diagnostics (3-across, 2.2 x 1.75 in):
      th_loso_nll, th_loso_hdr, th_loso_pit
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.final_panels.common import (
    JOB1_DIR,
    PAL,
    SIZE_3,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)
from theoph_analysis.loso_individualisation import predict_bateman_grid_single_subject


def build_scores_panels() -> None:
    print("\n=== Building Theophylline Fixed-T & Fixed-Budget panels (Log, CRPS, MMD) ===", flush=True)
    df_ft = pd.read_csv(JOB1_DIR / "fixed_T_log_crps_mmd.csv")
    df_fb = pd.read_csv(JOB1_DIR / "fixed_budget_log_crps_mmd.csv")

    for tag, df_src, x_lab in [
        ("th_ft", df_ft, r"Particles $N$ (fixed $T=2\times 10^4$)"),
        ("th_fb", df_fb, r"Particles $N$ ($N\cdot T = 6.4\times 10^4$)"),
    ]:
        for sc, y_lab in [
            ("log",  r"Exact error $D_L(z, z^\star)$"),
            ("crps", r"CRPS error $\mathcal{E}_{\mathrm{CRPS}}$"),
            ("mmd",  r"MMD error $\mathcal{E}_{\mathrm{MMD}}$"),
        ]:
            sub = df_src[(df_src["tier"] == "bateman") & (df_src["score"] == sc)]
            fig, ax = make_panel_fig(SIZE_3)
            rows = []
            all_ns = set()
            for m_raw, m_disp, n_min, col, ls, mk, zo in [
                ("STRIDE",  "PrO-SA",  1, PAL["prosa"],    "-",  "o", 6),
                ("PP-MCMC", "PP-MCMC", 4, PAL["pp_block"], "-.", "^", 5),
                ("MFLD",    "MFLD",    4, PAL["mfld"],     ":",  "s", 4),
            ]:
                sm = sub[(sub["method"] == m_raw) & (sub["N"] >= n_min)]
                ns = sorted(sm["N"].unique())
                if not ns:
                    continue
                all_ns.update(int(x) for x in ns)
                meds, q25s, q75s = [], [], []
                for nv in ns:
                    vals = sm[sm["N"] == nv]["V_exact"].dropna().to_numpy(dtype=np.float64)
                    med, q25, q75 = float(np.median(vals)), float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
                    meds.append(med); q25s.append(q25); q75s.append(q75)
                    rows.append(dict(regime=tag, score=sc, method=m_disp, N=int(nv), V_median=med, V_q25=q25, V_q75=q75))
                ax.plot(ns, meds, color=col, ls=ls, marker=mk, lw=1.15, ms=3.2, zorder=zo, label=m_disp)
                ax.fill_between(ns, q25s, q75s, color=col, alpha=0.14, lw=0, zorder=zo - 1)
                if m_disp == "PrO-SA" and 1 in ns:
                    ax.scatter([1.0], [meds[0]], color=col, marker="*", s=38, zorder=zo + 2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            xticks = [1, 4, 16, 64] if 64 in all_ns else [1, 4, 8, 32]
            ax.set_xticks(xticks)
            ax.set_xticklabels([str(x) for x in xticks])
            ax.set_xlabel(x_lab)
            ax.set_ylabel(y_lab)
            clean_ax(ax, ygrid=True)
            if sc == "log":
                leg_loc = "center left" if tag == "th_fb" else "lower left"
                ax.legend(
                    loc=leg_loc, fontsize=4.8, frameon=True, framealpha=0.92,
                    edgecolor="#cccccc", handlelength=1.4, borderpad=0.22, labelspacing=0.18,
                )
            save_panel(fig, f"{tag}_{sc}", pd.DataFrame(rows))


def build_pp_spaghetti_panels() -> None:
    print("\n=== Building Theophylline Posterior Predictive Spaghetti (full, 3 panels) ===", flush=True)
    d = np.load(JOB1_DIR / "posterior_predictive_seed10.npz")
    ka_grid = np.asarray(d["ka_nodes"], dtype=np.float64)
    p_exact = np.asarray(d["marg_ka_qstar"], dtype=np.float64)
    p_pr    = np.asarray(d["marg_ka_stride_n1"], dtype=np.float64)
    p_tb    = np.asarray(d["marg_ka_temp_bayes"], dtype=np.float64)
    p_2s    = np.asarray(d["marg_ka_two_stage"], dtype=np.float64)
    dr_pr   = np.asarray(d["draws_stride_n1"], dtype=np.float64)
    dr_tb   = np.asarray(d["draws_temp_bayes"], dtype=np.float64)
    th_nls  = np.asarray(d["theta_nls_bateman"], dtype=np.float64)
    subj_t  = np.asarray(d["subject_time"], dtype=np.float64)
    subj_y  = np.asarray(d["subject_conc"], dtype=np.float64)
    med_dose = float(d["med_dose"])

    # ---- Panel 1: Parameter scatter (log k_a vs log k_e) ----
    fig, ax = make_panel_fig(SIZE_3)
    ax.scatter(dr_tb[:400, 0], dr_tb[:400, 1], s=4.5, color=PAL["bayes_1"], alpha=0.35, linewidths=0, zorder=2)
    ax.scatter(dr_pr[:400, 0], dr_pr[:400, 1], s=5.0, color=PAL["prosa"], alpha=0.40, linewidths=0, zorder=3)
    ax.scatter(th_nls[:, 0], th_nls[:, 1], s=14, color="#d62728", marker="D", edgecolors="white", lw=0.3, zorder=5)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel(r"$\log k_e$")
    clean_ax(ax, ygrid=True, xgrid=True)
    df_dr = pd.DataFrame({
        "prosa_log_ka": dr_pr[:400, 0], "prosa_log_ke": dr_pr[:400, 1],
        "bayes_log_ka": dr_tb[:400, 0], "bayes_log_ke": dr_tb[:400, 1],
    })
    save_panel(fig, "th_pp_draws", df_dr)

    # ---- Panel 2: Posterior predictive spaghetti trajectories ----
    tau = np.linspace(0.05, 25.0, 120)
    C_pr = predict_bateman_grid_single_subject(dr_pr[:80], tau, med_dose)
    C_tb = predict_bateman_grid_single_subject(dr_tb[:80], tau, med_dose)
    fig, ax = make_panel_fig(SIZE_3)
    for k in range(40):
        ax.plot(tau, C_tb[k], color=PAL["bayes_1"], alpha=0.14, lw=0.55, zorder=2)
        ax.plot(tau, C_pr[k], color=PAL["prosa"], alpha=0.16, lw=0.55, zorder=3)
    is_rapid = np.exp(th_nls[:, 0]) > 3.0
    for s in range(12):
        ax.scatter(
            subj_t[s], subj_y[s], s=4.5 if not is_rapid[s] else 7.0,
            color="#d62728" if is_rapid[s] else "#222222",
            marker="D" if is_rapid[s] else "o", alpha=0.75, linewidths=0, zorder=5,
        )
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 12.5)
    ax.set_xlabel(r"Time $\tau$ (h)")
    ax.set_ylabel("Concentration (mg/L)")
    clean_ax(ax, ygrid=True)
    df_sp = pd.DataFrame({
        "tau": tau,
        "prosa_q10": np.quantile(C_pr, 0.10, axis=0),
        "prosa_q50": np.quantile(C_pr, 0.50, axis=0),
        "prosa_q90": np.quantile(C_pr, 0.90, axis=0),
        "bayes_q10": np.quantile(C_tb, 0.10, axis=0),
        "bayes_q50": np.quantile(C_tb, 0.50, axis=0),
        "bayes_q90": np.quantile(C_tb, 0.90, axis=0),
    })
    save_panel(fig, "th_pp_spaghetti", df_sp)

    # ---- Panel 3: Full marginal of log k_a (including Two-Stage Gaussian) ----
    log3 = math.log(3.0)
    fig, ax = make_panel_fig(SIZE_3)
    ax.axvline(log3, color="#999999", ls=":", lw=0.7, zorder=1)
    ax.plot(ka_grid, p_exact, color=PAL["exact"], ls="-", lw=1.35, zorder=4, label=r"Exact $Q^\star$")
    ax.plot(ka_grid, p_pr, color=PAL["prosa"], ls="--", lw=1.20, zorder=5, label=r"PrO-SA ($N=1$)")
    ax.plot(ka_grid, p_tb, color=PAL["bayes_1"], ls="-.", lw=1.05, zorder=3, label="Bayes")
    ax.plot(ka_grid, p_2s, color=PAL["accent"], ls=":", lw=1.15, zorder=3, label="Two-stage Gauss.")
    ymax_m = max(float(p_tb.max()), float(p_exact.max())) * 1.12
    ax.vlines(th_nls[:, 0], 0.0, 0.065 * ymax_m, color="#d62728", lw=1.05, alpha=0.90, zorder=7)
    ax.plot([], [], color="#d62728", ls="None", marker="|", ms=5.0, mew=1.1, label="Subjects (NLS)")
    ax.set_xlim(-1.45, 3.0)
    ax.set_ylim(0.0, ymax_m)
    ax.set_xlabel(r"$\log k_a$")
    ax.set_ylabel("Marginal density")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="upper right", fontsize=4.3, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.30, borderpad=0.20, labelspacing=0.15,
    )
    df_m = pd.DataFrame({
        "log_ka": ka_grid, "exact_q_star": p_exact, "prosa_n1": p_pr,
        "bayes_tempered": p_tb, "two_stage_gaussian": p_2s,
    })
    save_panel(fig, "th_pp_marginal", df_m)


def build_loso_panels() -> None:
    print("\n=== Building Theophylline LOSO Predictive Diagnostics (3 panels) ===", flush=True)
    df_subj = pd.read_csv(JOB1_DIR / "loso_per_subject.csv")
    df_hdr = pd.read_csv(JOB1_DIR / "loso_hdr_calibration.csv")
    pit_npz = np.load(JOB1_DIR / "loso_pit_values.npz")

    # ---- Panel 1: Per-subject LOSO NLL (PrO-SA N=1 vs Two-Stage vs Tempered Bayes) ----
    piv = df_subj.pivot(index="subject_id", columns="method", values="nll_mean")
    piv_clean = piv.rename(columns=lambda c: str(c).replace("STRIDE", "PrO-SA"))
    sids = sorted(piv_clean.index.tolist())
    fig, ax = make_panel_fig(SIZE_3)
    x = np.arange(len(sids))
    w = 0.27
    ax.bar(x - w, [piv_clean.loc[s, "PrO-SA (N=1)"] for s in sids], width=w, color=PAL["prosa"], zorder=3, label=r"PrO-SA ($N=1$)")
    ax.bar(x,     [piv_clean.loc[s, "Two-Stage Gaussian"] for s in sids], width=w, color=PAL["accent"], zorder=3, label="Two-stage Gauss.")
    ax.bar(x + w, [piv_clean.loc[s, "Tempered Bayes"] for s in sids], width=w, color=PAL["bayes_1"], zorder=3, label="Bayes")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{s}" for s in sids], fontsize=4.8, rotation=45)
    ax.set_xlabel("Held-out subject")
    ax.set_ylabel("LOSO NLL (nats)")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=4.1, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.1, borderpad=0.18, labelspacing=0.14,
    )
    save_panel(fig, "th_loso_nll", piv_clean.reset_index())

    # ---- Panel 2: Exact continuous HDR calibration curve ----
    df_hdr_clean = df_hdr.copy()
    df_hdr_clean["method"] = df_hdr_clean["method"].astype(str).str.replace("STRIDE", "PrO-SA", regex=False)
    fig, ax = make_panel_fig(SIZE_3)
    ax.plot([0.1, 0.95], [0.1, 0.95], color="#999999", ls=":", lw=0.75, zorder=1)
    for m_col, m_lab, col, ls, mk, zo in [
        ("Exact Q*",           r"Exact $Q^\star$",  PAL["exact"],   "-",  None, 5),
        ("PrO-SA (N=1)",       r"PrO-SA ($N=1$)",   PAL["prosa"],   "--", "o",  6),
        ("Two-Stage Gaussian", "Two-stage Gauss.",  PAL["accent"],  ":",  "s",  4),
        ("Tempered Bayes",     "Bayes",             PAL["bayes_1"], "-.", "^",  3),
    ]:
        sm = df_hdr_clean[df_hdr_clean["method"] == m_col].sort_values("alpha")
        if len(sm) == 0:
            continue
        ax.plot(sm["alpha"], sm["hdr_coverage"], color=col, ls=ls, marker=mk, lw=1.15, ms=2.5, markevery=2, zorder=zo, label=m_lab)
    ax.set_xlim(0.08, 0.97)
    ax.set_ylim(0.05, 1.00)
    ax.set_xlabel(r"Nominal coverage $1-\alpha$")
    ax.set_ylabel("Empirical HDR coverage")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="lower right", fontsize=4.3, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.35, borderpad=0.18, labelspacing=0.15,
    )
    save_panel(fig, "th_loso_hdr", df_hdr_clean)

    # ---- Panel 3: One-sided PIT uniformity ----
    u_grid = np.linspace(0.0, 1.0, 41)
    fig, ax = make_panel_fig(SIZE_3)
    ax.plot([0, 1], [0, 1], color="#999999", ls=":", lw=0.75, zorder=1)
    rows_p = []
    pit_map = [
        ("Exact_Qstar",        "Exact Q*",           PAL["exact"],   "-",  4),
        ("STRIDE_(N=1)",       "PrO-SA (N=1)",       PAL["prosa"],   "--", 6),
        ("Two-Stage_Gaussian", "Two-Stage Gaussian", PAL["accent"],  ":",  4),
        ("Tempered_Bayes",     "Tempered Bayes",     PAL["bayes_1"], "-.", 3),
    ]
    for key, m_lab, col, ls, zo in pit_map:
        if key not in pit_npz.files:
            continue
        vals = np.asarray(pit_npz[key], dtype=np.float64)
        emp = np.array([float(np.mean(vals <= u)) for u in u_grid])
        ax.plot(u_grid, emp, color=col, ls=ls, lw=1.15, zorder=zo)
        for u, e in zip(u_grid, emp):
            rows_p.append(dict(method=m_lab, u=float(u), emp_pit_cdf=float(e)))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"Nominal quantile $u$")
    ax.set_ylabel(r"Empirical PIT CDF $\hat F(u)$")
    clean_ax(ax, ygrid=True, xgrid=True)
    save_panel(fig, "th_loso_pit", pd.DataFrame(rows_p))


def main() -> None:
    apply_final_style()
    build_scores_panels()
    build_pp_spaghetti_panels()
    build_loso_panels()


if __name__ == "__main__":
    main()
