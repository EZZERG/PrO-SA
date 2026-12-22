#!/usr/bin/env python3
"""Build Roll-Call Appendix & Fit panels (RC1, RC3, RC4, RC5, RC6, RC7, RC8) from Job 2 clean run.

Data source: `artifacts/job2_senate/` (10 seeds, Senate & House, lambda = n, bpv = 1.0).
All labels use PrO-SA (zero STRIDE strings).

Outputs in `figures/paper_plots/final/`:
  - RC1: rc1a_house_positions, rc1b_house_gain, rc1c_senate_positions, rc1d_senate_gain
  - RC3: rc3a_senate_gap_vs_N, rc3b_senate_gap_vs_T
  - RC4: rc4_house_ensemble_vs_tilt
  - RC5: rc5a_house_corr, rc5b_house_mavericks, rc5c_senate_corr, rc5d_senate_mavericks
  - RC6: rc6a_house_bill_gain, rc6b_senate_bill_gain
  - RC7: rc7_senate_gap_vs_wallclock
  - RC8: rc8_senate_vote_raster, rc8b_house_vote_raster
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.final_panels.common import (
    FINAL_DIR,
    JOB2_DIR,
    PAL,
    SIZE_2,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)
from paper_plots.final_panels.build_main_figs import _collect_all_senate_certs
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.data import load_rollcall_dataset


def _short_name(bioname: str) -> str:
    s = str(bioname).split(",")[0].strip()
    if s.startswith("Mc") and len(s) > 2 and s[2:].isupper():
        return "Mc" + s[2:].title()
    return s.title() if s.isupper() else s


def _log_p_true(pi: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.where(y == 1, pi, 1.0 - pi)
    return np.log(np.clip(p, 1e-12, 1.0))


def _load_chamber_bundle(chamber: str):
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    d = np.load(JOB2_DIR / f"{chamber}_seed0_pred_diagnostics.npz", allow_pickle=True)
    names = np.asarray(d["leg_names"])
    party = np.asarray(d["leg_party"], dtype=np.int64)
    dim1 = np.asarray(d["leg_dim1"], dtype=np.float64)
    dim2 = np.asarray(d["leg_dim2"], dtype=np.float64)
    y_test = np.asarray(d["y_test"], dtype=np.int64)

    x_b1 = np.asarray(d["x_draws_ideal1d"], dtype=np.float64)
    if x_b1.ndim == 3:
        x_b1 = np.squeeze(x_b1, axis=-1)
    for k in range(x_b1.shape[0]):
        if np.corrcoef(x_b1[k], dim1)[0, 1] < 0.0:
            x_b1[k] = -x_b1[k]
    x_b1_mean = np.mean(x_b1, axis=0)

    if chamber == "senate":
        # Use 64 evenly thinned tail draws from the verified single-particle PrO-SA (NRPT, N=1, T=120k) run
        x_raw = np.asarray(d["x_draws_stride_nrpt_N1_T120k_tail"], dtype=np.float64).copy()
        idx64 = np.linspace(0, x_raw.shape[0] - 1, 64, dtype=int)
        x_draws = x_raw[idx64]
        pi_prosa = np.asarray(d["pi_stride_nrpt_N1_T120k"], dtype=np.float64)
    else:
        # House Job 2 stores the N=16 final bank
        zh = np.load(JOB2_DIR / "house/seed0/stride_block_N16_T20k_arrays.npz")
        x_draws = np.asarray(zh["final_bank"][:, : ds.I], dtype=np.float64).copy()
        pi_prosa = np.asarray(d["pi_stride_block_N16_T20k"], dtype=np.float64)

    for k in range(x_draws.shape[0]):
        if np.corrcoef(x_draws[k], dim1)[0, 1] < 0.0:
            x_draws[k] = -x_draws[k]

    pi_b1 = np.asarray(d["pi_ideal1d"], dtype=np.float64)
    lpt_prosa = _log_p_true(pi_prosa, y_test)
    lpt_b1 = _log_p_true(pi_b1, y_test)
    return ds, names, party, dim1, dim2, x_b1_mean, x_draws, lpt_prosa, lpt_b1


# =============================================================================
# RC1: Anatomy — 2 panels per chamber (House first, then Senate)
# =============================================================================

def build_rc1() -> None:
    print("\n=== Building RC1 (House & Senate Anatomy: positions + per-legislator gain) ===", flush=True)
    for chamber, p_pos, p_gain in [
        ("house",  "rc1a_house_positions",  "rc1b_house_gain"),
        ("senate", "rc1c_senate_positions", "rc1d_senate_gain"),
    ]:
        ds, names, party, dim1, dim2, x_b1_mean, x_draws, lpt_s, lpt_b1 = _load_chamber_bundle(chamber)

        nll_gain_i = np.zeros(ds.I, dtype=np.float64)
        cnt_i = np.zeros(ds.I, dtype=np.int64)
        for i in range(ds.I):
            m = ds.test_i == i
            cnt_i[i] = int(np.sum(m))
            if cnt_i[i] > 0:
                nll_gain_i[i] = float(np.mean((-lpt_b1[m]) - (-lpt_s[m])))
        sd_x = np.std(x_draws, axis=0)

        elig = np.where(cnt_i >= 10)[0]
        top_g = elig[np.argsort(-nll_gain_i[elig])][:9]
        dems = [i for i in elig if party[i] == 100 and i not in top_g]
        reps = [i for i in elig if party[i] == 200 and i not in top_g]
        anc_d = min(dems, key=lambda i: abs(sd_x[i] - np.median(sd_x[dems])))
        anc_r = min(reps, key=lambda i: abs(sd_x[i] - np.median(sd_x[reps])))
        anc_m = max([i for i in elig if i not in set(top_g) | {anc_d, anc_r}], key=lambda i: sd_x[i])
        sel = sorted(list(top_g) + [anc_m, anc_d, anc_r], key=lambda i: x_b1_mean[i])

        # ---- Panel A: Positions across PrO-SA draws + Bayes k=1 mean ----
        fig, ax = make_panel_fig(SIZE_2)
        rows_pos = []
        y_pos = np.arange(len(sel))
        rng = np.random.default_rng(0)
        n_dr = x_draws.shape[0]
        dot_s = 6.5 if n_dr >= 32 else 11.0
        dot_a = 0.42 if n_dr >= 32 else 0.62
        for yi, idx in enumerate(sel):
            col = PAL["prosa"] if party[idx] == 100 else (PAL["mfld"] if party[idx] == 200 else PAL["bayes_2"])
            jit = rng.uniform(-0.20, 0.20, size=n_dr)
            ax.scatter(x_draws[:, idx], np.full(n_dr, yi) + jit, s=dot_s, color=col, alpha=dot_a, linewidths=0, zorder=3)
            ax.scatter([x_b1_mean[idx]], [yi], facecolor="white", edgecolor="#111111", marker="D", s=16, lw=0.9, zorder=6)
            for k in range(n_dr):
                rows_pos.append(dict(
                    legislator=str(names[idx]), party=int(party[idx]), draw=k,
                    x_prosa=float(x_draws[k, idx]), x_bayes1d=float(x_b1_mean[idx]),
                ))

        ax.axvline(0.0, color="#cccccc", ls=":", lw=0.65, zorder=1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_short_name(names[i]) for i in sel], fontsize=5.4)
        ax.set_ylim(-0.75, len(sel) - 0.25)
        ax.set_xlabel(r"Sign-aligned 1D position $x_i$")
        ax.set_ylabel("Legislator")
        clean_ax(ax, ygrid=False, xgrid=True)
        save_panel(fig, p_pos, pd.DataFrame(rows_pos))

        # ---- Panel B: Per-legislator NLL gain vs Bayes k=1 ideal point ----
        fig, ax = make_panel_fig(SIZE_2)
        ax.axhline(0.0, color="#aaaaaa", ls=":", lw=0.7, zorder=1)
        for pcode, col in [(100, PAL["prosa"]), (200, PAL["mfld"]), (328, PAL["bayes_2"])]:
            m = (party == pcode) & (cnt_i >= 5)
            if np.any(m):
                ax.scatter(x_b1_mean[m], nll_gain_i[m], s=11, color=col, alpha=0.70, edgecolors="white", lw=0.2, zorder=3)

        top5 = elig[np.argsort(-nll_gain_i[elig])][:5]
        offsets_5 = [(5, 2), (-36, 3), (5, -6), (-36, -6), (5, 4)]
        for oi, idx in enumerate(top5):
            dx, dy = offsets_5[oi % len(offsets_5)]
            ax.annotate(
                _short_name(names[idx]),
                (x_b1_mean[idx], nll_gain_i[idx]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=4.9, color="#1a1a1a", zorder=6,
                bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=0.4),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.4),
            )

        ax.set_xlabel(r"Bayes ($k=1$) ideal point $\hat x_i$")
        ax.set_ylabel(r"NLL gain vs. Bayes ($k=1$)")
        clean_ax(ax, ygrid=True, xgrid=True)
        h_rc1 = [
            mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="o", ms=3.5, alpha=0.8, label="Democrat"),
            mlines.Line2D([], [], color=PAL["mfld"], ls="none", marker="o", ms=3.5, alpha=0.8, label="Republican"),
            mlines.Line2D([], [], color="#111111", ls="none", marker="D", mfc="white", mec="#111111", ms=3.5, label=r"Bayes ($k=1$) mean"),
        ]
        ax.legend(
            handles=h_rc1, loc="upper left", fontsize=4.7, frameon=True, framealpha=0.92,
            edgecolor="#cccccc", handletextpad=0.25, borderpad=0.20, labelspacing=0.16,
        )

        df_g = pd.DataFrame({
            "legislator": [str(nm) for nm in names], "party": party,
            "x_bayes1d": x_b1_mean, "prosa_sd": sd_x,
            "nll_gain_vs_bayes1d": nll_gain_i, "n_test_votes": cnt_i,
        })
        save_panel(fig, p_gain, df_g)


# =============================================================================
# RC3: Senate Gap Scaling — (a) vs N at T=20k, (b) vs T at N=1 (PrO-SA only)
# =============================================================================

def build_rc3() -> None:
    print("\n=== Building RC3 (Senate Gap Scaling vs N and vs T) ===", flush=True)
    df_all = _collect_all_senate_certs()

    # ---- RC3a: Gap vs N at T=20k (PrO-SA Block) ----
    sub_n = df_all[(df_all["method"] == "PrO-SA") & (df_all["T"] == 20000)].copy()
    ns = sorted(sub_n["N"].unique())
    g_means = np.array([float(sub_n[sub_n["N"] == n]["gap_plugin"].mean()) for n in ns])
    sl_n, _ = np.polyfit(np.log(ns), np.log(g_means), 1)

    fig, ax = make_panel_fig(SIZE_2)
    for _, r in sub_n.iterrows():
        fc = "white" if r["failed_mix"] else PAL["prosa"]
        mk = "*" if int(r["N"]) == 1 else "o"
        ax.scatter(
            [r["N"]], [r["gap_plugin"]],
            facecolor=fc, edgecolor=PAL["prosa"], marker=mk,
            s=38 if mk == "*" else 16, alpha=0.60, lw=0.75, zorder=4,
        )
    ax.plot(ns, g_means, color=PAL["prosa"], ls="-", lw=1.35, marker="o", ms=3.4, zorder=6, label=rf"PrO-SA (Block, slope ${sl_n:.2f}$)")
    n_ref = np.array([1.0, 20.0])
    ax.plot(n_ref, g_means[0] * (1.0 / n_ref), color="#888888", ls="--", lw=0.80, zorder=2, label=r"Slope $-1$ ($\propto N^{-1}$)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(int(n)) for n in ns])
    ax.set_xlim(0.75, max(ns) * 1.45)
    ax.set_xlabel(r"Number of particles $N$ ($T=20\mathrm{k}$)")
    ax.set_ylabel(r"Certified gap $\overline{\mathcal{G}}(\bar z)$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="lower left", fontsize=4.9, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.45, borderpad=0.22, labelspacing=0.18,
    )
    save_panel(fig, "rc3a_senate_gap_vs_N", sub_n[["seed", "N", "T", "gap_plugin", "gap_split", "rhat_logq", "failed_mix"]])

    # ---- RC3b: Gap vs T at N=1 (Block kernel & NRPT kernel) ----
    sub_tb = df_all[(df_all["method"] == "PrO-SA") & (df_all["N"] == 1)].copy()
    sub_tn = df_all[(df_all["method"] == "PrO-SA (NRPT)") & (df_all["N"] == 1)].copy()

    ts_b = sorted(sub_tb["T"].unique())
    gm_b = np.array([float(sub_tb[sub_tb["T"] == t]["gap_plugin"].mean()) for t in ts_b])
    sl_b, _ = np.polyfit(np.log(ts_b), np.log(gm_b), 1)

    ts_n = sorted(sub_tn["T"].unique())
    gm_n = np.array([float(sub_tn[sub_tn["T"] == t]["gap_plugin"].mean()) for t in ts_n])
    sl_t, _ = np.polyfit(np.log(ts_n), np.log(gm_n), 1)

    fig, ax = make_panel_fig(SIZE_2)
    for _, r in sub_tb.iterrows():
        fc = "white" if r["failed_mix"] else PAL["prosa"]
        ax.scatter([r["T"] / 1000.0], [r["gap_plugin"]], facecolor=fc, edgecolor=PAL["prosa"], marker="*", s=34, alpha=0.55, lw=0.7, zorder=4)
    ax.plot(np.array(ts_b) / 1000.0, gm_b, color=PAL["prosa"], ls="--", lw=1.3, marker="*", ms=5.0, zorder=6, label=rf"PrO-SA (Block, slope ${sl_b:.2f}$)")

    for _, r in sub_tn.iterrows():
        fc = "white" if r["failed_mix"] else PAL["prosa_dark"]
        ax.scatter([r["T"] / 1000.0], [r["gap_plugin"]], facecolor=fc, edgecolor=PAL["prosa_dark"], marker="D", s=20, alpha=0.65, lw=0.8, zorder=5)
    ax.plot(np.array(ts_n) / 1000.0, gm_n, color=PAL["prosa_dark"], ls="-", lw=1.3, zorder=6, label=rf"PrO-SA (NRPT, slope ${sl_t:.2f}$)")

    t_ref = np.array([20.0, 200.0])
    ax.plot(t_ref, gm_b[0] * (20.0 / t_ref), color="#888888", ls=":", lw=0.85, zorder=2, label=r"Slope $-1$ ($\propto T^{-1}$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([20, 30, 60, 100, 120, 200])
    ax.set_xticklabels(["20", "30", "60", "100", "120", "200"])
    ax.set_xlabel(r"Iterations $T$ ($\times 10^3$, $N=1$)")
    ax.set_ylabel(r"Certified gap $\overline{\mathcal{G}}(\bar z)$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="lower left", fontsize=4.8, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.45, borderpad=0.22, labelspacing=0.18,
    )
    save_panel(
        fig,
        "rc3b_senate_gap_vs_T",
        pd.concat([sub_tb, sub_tn], ignore_index=True)[["seed", "method", "N", "T", "gap_plugin", "gap_split", "rhat_logq", "failed_mix"]],
    )


# =============================================================================
# RC4: House Ensemble vs Tilt Q_{z_bar} dumbbell (Seed 0, Job 2)
# =============================================================================

def build_rc4() -> None:
    print("\n=== Building RC4 (House Ensemble vs Tilt Q_z_bar Dumbbell) ===", flush=True)
    ch = json.loads((JOB2_DIR / "house_qz_certs.json").read_text())["seeds"]["0"]
    df_h = pd.read_csv(JOB2_DIR / "house_per_seed.csv")
    s0 = df_h[df_h["seed"] == 0].set_index("slug")
    b1_nll = float(s0.loc["ideal_1d", "nll"])
    b2_nll = float(s0.loc["ideal_2d", "nll"])

    specs = [
        ("stride_block_N16_T20k", "stride_block_N16_T20k_zbar", r"PrO-SA (Block, $N=16$)",  PAL["prosa"],    "s"),
        ("pp_block_N16_T20k",     "pp_block_N16_T20k_zbar",     r"PP-MCMC (Block, $N=16$)", PAL["pp_block"], "s"),
        ("pp_joint_N16_T20k",     None,                         r"PP-MCMC (Joint, $N=16$)", PAL["pp_joint"], "s"),
        ("mfld_N16_T20k",         None,                         r"MFLD ($N=16$)",           PAL["mfld"],     "s"),
    ]
    rows_rc4 = []
    fig, ax = make_panel_fig(SIZE_2)
    ax.axvline(b1_nll, color=PAL["bayes_1"], ls="--", lw=0.80, zorder=1)
    ax.axvline(b2_nll, color=PAL["bayes_2"], ls=":", lw=0.90, zorder=1)

    y_pos = np.arange(len(specs))[::-1]
    max_x = max(b1_nll, 0.31)
    for yp, (slug, ck, lab, col, mk_qz) in zip(y_pos, specs):
        x_ens = float(s0.loc[slug, "nll"])
        x_qz = float(ch[ck]["qz_nll"]) if (ck is not None and ck in ch) else float("nan")
        gap = float(ch[ck]["gap_plugin"]) if (ck is not None and ck in ch) else float("nan")
        ax.scatter([x_ens], [yp], facecolor="white", edgecolor=col, s=22, lw=1.0, marker="o", zorder=4)
        if np.isfinite(x_qz):
            max_x = max(max_x, x_qz)
            ax.plot([x_ens, x_qz], [yp, yp], color=col, lw=1.3, alpha=0.80, zorder=2)
            ax.scatter([x_qz], [yp], facecolor="white", edgecolor=col, s=24, lw=1.1, marker=mk_qz, zorder=5)
            ax.text(x_qz + 0.004, yp, rf"$\overline{{\mathcal{{G}}}}\!=\!{gap:.3f}^\dagger$", va="center", ha="left", fontsize=5.0, color="#222222")
        rows_rc4.append(dict(
            key=slug.replace("stride", "prosa"), label=lab,
            ens_nll=x_ens, qz_nll=x_qz, gap_plugin=gap,
            dagger_prior_bg=bool(np.isfinite(x_qz)),
        ))

    ax.set_xlim(0.240, max_x + 0.040)
    ax.set_ylim(-0.65, len(specs) - 0.35)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[2] for s in specs], fontsize=5.5)
    ax.set_xlabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=False, xgrid=True)
    h_rc4 = [
        mlines.Line2D([], [], color="#333333", ls="none", marker="o", mfc="white", mec="#333333", ms=3.8, label="Particle ensemble"),
        mlines.Line2D([], [], color="#333333", ls="none", marker="s", mfc="white", mec="#333333", ms=3.8, label=r"Tilt $Q_{\bar z}$ ($\dagger$)"),
        mlines.Line2D([], [], color=PAL["bayes_1"], ls="--", lw=0.85, label="Bayes ($k=1$)"),
        mlines.Line2D([], [], color=PAL["bayes_2"], ls=":", lw=0.95, label="Bayes ($k=2$)"),
    ]
    ax.legend(
        handles=h_rc4, loc="lower right", fontsize=4.5, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handletextpad=0.25, borderpad=0.20, labelspacing=0.15,
    )
    save_panel(fig, "rc4_house_ensemble_vs_tilt", pd.DataFrame(rows_rc4))


# =============================================================================
# RC5: Joint Modes — (a)/(c) clustered draw correlation matrix, (b)/(d) maverick scatter
# =============================================================================

def build_rc5() -> None:
    print("\n=== Building RC5 (Joint Modes: draw correlation & maverick scatter) ===", flush=True)
    for chamber, p_cor, p_mav, kw1, lab1, kw2, lab2 in [
        ("house",  "rc5a_house_corr",  "rc5b_house_mavericks",  "KUCINICH", "Kucinich", "DEFAZIO",  "DeFazio"),
        ("senate", "rc5c_senate_corr", "rc5d_senate_mavericks", "MCCAIN",   "McCain",   "FEINGOLD", "Feingold"),
    ]:
        ds, names, party, dim1, dim2, x_b1_mean, x_draws, _, _ = _load_chamber_bundle(chamber)
        n_dr = x_draws.shape[0]

        x_resid = x_draws - np.mean(x_draws, axis=0, keepdims=True)
        C = np.clip(np.corrcoef(x_resid), -1.0, 1.0)
        dist = np.clip(1.0 - C, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
        C_ord = C[np.ix_(order, order)]

        fig, ax = make_panel_fig(SIZE_2)
        im = ax.imshow(C_ord, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="equal", interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Corr.", fontsize=5.8)
        cb.ax.tick_params(labelsize=5.4)
        idx_lbl = "Clustered draw index" if chamber == "senate" else "Clustered particle index"
        ax.set_xlabel(idx_lbl)
        ax.set_ylabel(idx_lbl)
        ticks = [0, 16, 32, 48, 63] if n_dr >= 64 else [0, 4, 8, 12, n_dr - 1]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        save_panel(fig, p_cor, pd.DataFrame(C_ord))

        i1 = [i for i, nm in enumerate(names) if kw1.lower() in str(nm).lower()][0]
        i2 = [i for i, nm in enumerate(names) if kw2.lower() in str(nm).lower()][0]
        r_mav = float(np.corrcoef(x_draws[:, i1], x_draws[:, i2])[0, 1])

        fig, ax = make_panel_fig(SIZE_2)
        ax.axvline(x_b1_mean[i1], color="#999999", ls=":", lw=0.7, zorder=1)
        ax.axhline(x_b1_mean[i2], color="#999999", ls=":", lw=0.7, zorder=1)
        ax.scatter(x_draws[:, i1], x_draws[:, i2], s=18, color=PAL["prosa"], alpha=0.72, edgecolors="white", lw=0.3, zorder=4)
        ax.scatter([x_b1_mean[i1]], [x_b1_mean[i2]], facecolor="white", edgecolor="#111111", marker="D", s=26, lw=1.0, zorder=6)
        tx, ty, tha, tva = (0.50, 0.95, "center", "top") if chamber == "senate" else (0.04, 0.95, "left", "top")
        tag_n = rf"{n_dr} draws" if chamber == "senate" else rf"$N={n_dr}$"
        ax.text(
            tx, ty, rf"$r = {r_mav:+.2f}$ ({tag_n})",
            transform=ax.transAxes, ha=tha, va=tva, fontsize=5.6,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.set_xlabel(rf"{lab1} position $x$")
        ax.set_ylabel(rf"{lab2} position $x$")
        clean_ax(ax, ygrid=True, xgrid=True)
        df_mav = pd.DataFrame({
            "draw": np.arange(n_dr),
            f"x_{lab1.lower()}": x_draws[:, i1],
            f"x_{lab2.lower()}": x_draws[:, i2],
            f"bayes1d_{lab1.lower()}": float(x_b1_mean[i1]),
            f"bayes1d_{lab2.lower()}": float(x_b1_mean[i2]),
        })
        save_panel(fig, p_mav, df_mav)


# =============================================================================
# RC6: Bill Side — Gain per roll call vs party unity (top 5 labelled by Roll #)
# =============================================================================

def build_rc6() -> None:
    print("\n=== Building RC6 (Bill Side: per-roll-call gain vs party unity) ===", flush=True)
    for chamber, stem in [("house", "rc6a_house_bill_gain"), ("senate", "rc6b_senate_bill_gain")]:
        ds, names, party, dim1, dim2, x_b1_mean, x_draws, lpt_s, lpt_b1 = _load_chamber_bundle(chamber)
        is_dem = party == 100
        is_rep = party == 200
        y_full = np.asarray(ds.y_full, dtype=np.float64)

        rows = []
        for j in range(ds.J):
            mj = ds.test_j == j
            n_te = int(np.sum(mj))
            if n_te < 5:
                continue
            gain_j = float(np.mean((-lpt_b1[mj]) - (-lpt_s[mj])))
            yj = y_full[:, j]
            obs_d = yj[is_dem]
            obs_d = obs_d[np.isfinite(obs_d) & (obs_d >= 0)]
            obs_r = yj[is_rep]
            obs_r = obs_r[np.isfinite(obs_r) & (obs_r >= 0)]
            u_d = max(float(np.mean(obs_d)), 1.0 - float(np.mean(obs_d))) if len(obs_d) else np.nan
            u_r = max(float(np.mean(obs_r)), 1.0 - float(np.mean(obs_r))) if len(obs_r) else np.nan
            unity = float(np.nanmean([u_d, u_r]))
            rows.append(dict(rollnumber=int(ds.rollnumbers[j]), party_unity=unity, nll_gain=gain_j, n_test=n_te))

        df_b = pd.DataFrame(rows)
        fig, ax = make_panel_fig(SIZE_2)
        ax.axhline(0.0, color="#aaaaaa", ls=":", lw=0.7, zorder=1)
        ax.scatter(df_b["party_unity"], df_b["nll_gain"], s=10, color=PAL["prosa"], alpha=0.55, edgecolors="white", lw=0.2, zorder=3)

        top5 = df_b.sort_values("nll_gain", ascending=False).head(5)
        offs = [(5, 2), (-30, 3), (5, -6), (-30, -6), (5, 4)]
        for oi, (_, r) in enumerate(top5.iterrows()):
            dx, dy = offs[oi % len(offs)]
            ax.annotate(
                f"Roll #{int(r['rollnumber'])}",
                (r["party_unity"], r["nll_gain"]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=4.8, color="#1a1a1a", zorder=6,
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.4),
            )
        ax.set_xlabel("Within-party vote unity")
        ax.set_ylabel(r"Per-bill NLL gain vs. Bayes ($k=1$)")
        clean_ax(ax, ygrid=True, xgrid=True)
        save_panel(fig, stem, df_b)


# =============================================================================
# RC7: Gap vs Wall-Clock across ALL certified Senate runs (Job 2)
# =============================================================================

def build_rc7() -> None:
    print("\n=== Building RC7 (Senate Gap vs Wall-Clock, all certified runs) ===", flush=True)
    df_all = _collect_all_senate_certs()
    df_ok = df_all[np.isfinite(df_all["wall_s"]) & (df_all["wall_s"] > 0)].copy()

    grp = df_ok.groupby(["method", "kernel", "N", "T", "s_it"], as_index=False).agg(
        wall_mean=("wall_s", "mean"),
        gap_mean=("gap_plugin", "mean"),
        gap_sd=("gap_plugin", "std"),
        n_seeds=("seed", "count"),
        any_failed=("failed_mix", "any"),
    )

    m_styles = {
        "PrO-SA":          (PAL["prosa"],      "o"),
        "PrO-SA (NRPT)":   (PAL["prosa_dark"], "D"),
        "PP-MCMC (Block)": (PAL["pp_block"],   "^"),
        "PP-MCMC (Joint)": (PAL["pp_joint"],   "v"),
    }
    fig, ax = make_panel_fig(SIZE_2)
    for _, r in grp.iterrows():
        col, mk = m_styles[r["method"]]
        if r["method"] == "PrO-SA" and int(r["N"]) == 1:
            mk = "*"
            sz = 42
        else:
            sz = 24
        fc = "white" if r["any_failed"] else col
        if r["n_seeds"] >= 2 and np.isfinite(r["gap_sd"]):
            lo = min(float(r["gap_sd"]), float(r["gap_mean"]) * 0.70)
            ax.errorbar(
                [r["wall_mean"]], [r["gap_mean"]], yerr=[[lo], [r["gap_sd"]]],
                fmt="none", ecolor=col, elinewidth=0.75, capsize=1.6, zorder=3,
            )
        ax.scatter([r["wall_mean"]], [r["gap_mean"]], facecolor=fc, edgecolor=col, marker=mk, s=sz, lw=0.85, zorder=5)
        lbl = f"{int(r['N'])}" if int(r["T"]) == 20000 else f"{int(r['N'])} ({int(r['T'])//1000}k)"
        if int(r["s_it"]) == 2:
            lbl += " s2"
        dx, dy = (4.5, 2.0)
        if r["method"] == "PrO-SA" and int(r["N"]) == 1 and int(r["T"]) == 200000:
            dx, dy = (-32.0, 5.0)
        elif r["method"] == "PrO-SA" and int(r["N"]) == 1 and int(r["T"]) == 100000:
            dx, dy = (-36.0, -7.5)
        elif r["method"] == "PrO-SA" and int(r["N"]) == 16:
            dx, dy = (5.0, -6.0)
        elif r["method"] == "PrO-SA (NRPT)" and int(r["T"]) == 120000:
            dx, dy = (5.0, -3.0)
        elif r["method"] == "PrO-SA (NRPT)" and int(r["T"]) == 60000:
            dx, dy = (5.0, -5.0)
        elif r["method"] == "PrO-SA (NRPT)" and int(r["T"]) == 30000:
            dx, dy = (-28.0, 5.0)
        elif r["method"] == "PP-MCMC (Block)" and int(r["N"]) == 64:
            dx, dy = (-14.0, 4.5)
        ax.annotate(lbl, (r["wall_mean"], r["gap_mean"]), textcoords="offset points", xytext=(dx, dy), fontsize=4.5, color="#222222")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(14, 3200)
    ax.set_ylim(5.0e-3, 3.0e-1)
    ax.set_xlabel("GPU wall-clock time (s)")
    ax.set_ylabel(r"Certified gap $\overline{\mathcal{G}}(\bar z)$ (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    h_rc7 = [
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="*", ms=5.0, label=r"PrO-SA ($N=1$)"),
        mlines.Line2D([], [], color=PAL["prosa"], ls="none", marker="o", ms=3.5, label="PrO-SA (Block)"),
        mlines.Line2D([], [], color=PAL["prosa_dark"], ls="none", marker="D", ms=3.3, label="PrO-SA (NRPT)"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="none", marker="^", ms=3.5, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls="none", marker="v", ms=3.5, label="PP-MCMC (Joint)"),
    ]
    ax.legend(
        handles=h_rc7, loc="upper right", fontsize=4.5, ncol=2, columnspacing=0.6,
        handletextpad=0.25, frameon=True, framealpha=0.92, edgecolor="#cccccc",
        borderpad=0.20, labelspacing=0.15,
    )
    save_panel(fig, "rc7_senate_gap_vs_wallclock", grp)


# =============================================================================
# RC8: Senate & House Vote Rasters (companion to rc1c / rc1a)
# =============================================================================

def _build_single_vote_raster(chamber: str, rc1_pos_stem: str, rc1_gain_stem: str, out_stem: str) -> None:
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    prefix = "H106" if chamber == "house" else "S106"
    mem = pd.read_csv(ROOT / f"data/rollcall/{prefix}_members.csv").drop_duplicates("icpsr").set_index("icpsr")
    names = np.array([str(mem.loc[int(ic), "bioname"]) for ic in ds.icpsr_ids])
    party = np.array([int(mem.loc[int(ic), "party_code"]) for ic in ds.icpsr_ids])
    dim1 = np.array([float(mem.loc[int(ic), "nominate_dim1"]) for ic in ds.icpsr_ids])
    key_to_idx = {(str(nm), int(pc)): idx for idx, (nm, pc) in enumerate(zip(names, party))}

    sdir = JOB2_DIR / f"{chamber}/seed0"
    if not (sdir / "pscl_ideal_1d").exists():
        sdir = ROOT / f"results/rollcall_multiseed/{chamber}_bpv1p0/seed0"
    ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=0)
    x_draws = np.asarray(ideal1d["x_draws"], dtype=np.float64)
    b_draws = np.asarray(ideal1d["beta_disc"], dtype=np.float64)
    a_draws = np.asarray(ideal1d["alpha_diff"], dtype=np.float64)
    if x_draws.ndim == 3:
        x_draws = np.squeeze(x_draws, axis=-1)
    if b_draws.ndim == 3:
        b_draws = np.squeeze(b_draws, axis=-1)

    for k in range(x_draws.shape[0]):
        if np.corrcoef(x_draws[k], dim1)[0, 1] < 0.0:
            x_draws[k] = -x_draws[k]
            b_draws[k] = -b_draws[k]

    x_bar = np.mean(x_draws, axis=0)
    beta_bar = np.mean(b_draws, axis=0)
    alpha_bar = np.mean(a_draws, axis=0)

    abs_b = np.abs(beta_bar)
    thr_b = float(np.quantile(abs_b, 0.05))
    keep_mask = abs_b >= thr_b
    kept_idx = np.where(keep_mask)[0]
    c_kept = alpha_bar[kept_idx] / beta_bar[kept_idx]
    sort_ord = np.argsort(c_kept)
    rc_order = kept_idx[sort_ord]
    c_sorted = c_kept[sort_ord]
    b_sorted = beta_bar[rc_order]
    n_cols = len(rc_order)

    y_kept = ds.y_full[:, rc_order]
    obs_mask = y_kept >= 0
    is_right = ((y_kept == 1) & (b_sorted[None, :] > 0.0)) | ((y_kept == 0) & (b_sorted[None, :] < 0.0))
    pred_right = x_bar[:, None] > c_sorted[None, :]
    consistent_all = is_right == pred_right
    incons_cnt = np.sum(obs_mask & (~consistent_all), axis=1)
    obs_cnt = np.sum(obs_mask, axis=1)
    incons_share_all = np.where(obs_cnt > 0, incons_cnt / np.maximum(obs_cnt, 1), np.nan)

    df_gain = pd.read_csv(FINAL_DIR / f"{rc1_gain_stem}.csv")
    gain_map = {(str(r["legislator"]), int(r["party"])): float(r["nll_gain_vs_bayes1d"]) for _, r in df_gain.iterrows()}
    ntest_map = {(str(r["legislator"]), int(r["party"])): int(r["n_test_votes"]) for _, r in df_gain.iterrows()}
    gains_vec = np.array([gain_map[(str(nm), int(pc))] for nm, pc in zip(names, party)], dtype=np.float64)
    ntest_vec = np.array([ntest_map[(str(nm), int(pc))] for nm, pc in zip(names, party)], dtype=np.int64)
    m_all = np.isfinite(incons_share_all) & np.isfinite(gains_vec) & (ntest_vec > 0)
    rho_all, p_all = spearmanr(incons_share_all[m_all], gains_vec[m_all])
    print(f"  [{out_stem}] Spearman rho with {rc1_gain_stem} gain = {rho_all:+.4f} (p={p_all:.2e})", flush=True)

    df_pos = pd.read_csv(FINAL_DIR / f"{rc1_pos_stem}.csv")
    sel_keys = list(dict.fromkeys(zip(df_pos["legislator"].astype(str), df_pos["party"].astype(int))))
    sel_idx = [key_to_idx[k] for k in sel_keys]

    fig, ax = make_panel_fig(SIZE_2)
    y_pos = np.arange(len(sel_idx))
    tick_lw = 0.34 if chamber == "senate" else 0.17
    half_h = 0.34

    rows_csv: List[Dict[str, Any]] = []
    for yi, idx in enumerate(sel_idx):
        y_row = y_kept[idx]
        obs_r = y_row >= 0
        right_r = is_right[idx]
        cons_r = consistent_all[idx]
        held_r = ds.test_mask[idx, rc_order]

        for is_cons, alp, zo in [(True, 0.35, 3), (False, 1.0, 5)]:
            for side_flag, col in [(False, PAL["prosa"]), (True, PAL["mfld"])]:
                cols_m = np.where(obs_r & (cons_r == is_cons) & (right_r == side_flag))[0]
                if len(cols_m):
                    ax.vlines(
                        cols_m.astype(np.float64),
                        yi - half_h,
                        yi + half_h,
                        colors=col,
                        linewidth=tick_lw,
                        alpha=alp,
                        zorder=zo,
                    )

        xi = float(x_bar[idx])
        k_pos = int(np.searchsorted(c_sorted, xi))
        if k_pos <= 0:
            x_cross = 0.0
        elif k_pos >= n_cols:
            x_cross = float(n_cols - 1)
        else:
            c_lo, c_hi = float(c_sorted[k_pos - 1]), float(c_sorted[k_pos])
            frac = (xi - c_lo) / max(c_hi - c_lo, 1e-12)
            x_cross = (k_pos - 1) + float(np.clip(frac, 0.0, 1.0))

        ax.scatter(
            [x_cross], [yi],
            facecolor="white", edgecolor="#111111", marker="D", s=15, lw=0.85, zorder=8,
        )
        sh = float(incons_share_all[idx])
        ax.text(
            n_cols + 0.018 * n_cols, yi, f"{100.0 * sh:.1f}%",
            va="center", ha="left", fontsize=5.0, color="#222222",
        )

        for col_rank in range(n_cols):
            if obs_r[col_rank]:
                side_str = "right" if bool(right_r[col_rank]) else "left"
                cons_val: Any = int(bool(cons_r[col_rank]))
            else:
                side_str = "missing"
                cons_val = ""
            rows_csv.append({
                "senator": str(names[idx]),
                "roll_call_id": int(ds.rollnumbers[rc_order[col_rank]]),
                "c_j": float(c_sorted[col_rank]),
                "col_rank": int(col_rank),
                "side": side_str,
                "consistent": cons_val,
                "held_out": int(bool(held_r[col_rank])),
            })

    ax.set_xlim(-0.015 * n_cols, n_cols * 1.135)
    ax.set_ylim(-0.75, len(sel_idx) - 0.25)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_name(names[i]) for i in sel_idx], fontsize=5.4)
    xticks_rc = [0, n_cols // 4, n_cols // 2, (3 * n_cols) // 4, n_cols - 1]
    ax.set_xticks(xticks_rc)
    ax.set_xticklabels([str(x + 1) for x in xticks_rc])
    ax.set_xlabel(r"Roll calls, ordered by Bayes ($k=1$) cutpoint")
    ax.set_ylabel("Legislator")
    clean_ax(ax, ygrid=False, xgrid=False)
    save_panel(fig, out_stem, pd.DataFrame(rows_csv))


def build_rc8() -> None:
    print("\n=== Building RC8 (Senate & House Vote Rasters) ===", flush=True)
    _build_single_vote_raster("senate", "rc1c_senate_positions", "rc1d_senate_gain", "rc8_senate_vote_raster")
    _build_single_vote_raster("house",  "rc1a_house_positions",  "rc1b_house_gain",  "rc8b_house_vote_raster")


def main() -> None:
    apply_final_style()
    build_rc1()
    build_rc3()
    build_rc4()
    build_rc5()
    build_rc6()
    build_rc7()
    build_rc8()


if __name__ == "__main__":
    main()
