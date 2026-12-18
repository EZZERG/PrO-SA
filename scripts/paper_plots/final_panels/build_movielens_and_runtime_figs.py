#!/usr/bin/env python3
"""Build MovieLens Appendix (ML1–ML7) and Runtime (RT1) final panels (ZERO new fits).

Skipped per spec gate:
  - ML8 (Taste map): failed the 20-film Procrustes check (every STRIDE ensemble is wide: 0.42–2.19 vs Bayes 0.04–0.13).

Outputs in `figures/paper_plots/final/` (embedded in-subplot legends; no separate legend files):
  - ML1: ml1a_stride_n1_vs_n16, ml1b_stride_n1_vs_bayes
  - ML2: ml2_shift_alignment_rank10
  - ML3: ml3a_reliability, ml3b_hdr, ml3c_pit
  - ML4: ml4_gain_by_user
  - ML5: ml5a_pmf_q1, ml5b_pmf_q2, ml5c_pmf_q3, ml5d_pmf_q4
  - ML6: ml6_endpoint_nll_vs_N
  - ML7: ml7a_movie_gain_vs_count, ml7b_genre_gain
  - ML9: ml9_rating_strip (3.3 x 2.6 in, 64 STRIDE draws = 16 particles x 4 tail iterations)
  - ML10: ml10_blair_witch_dist (3.3 x 1.9 in, contentious movie empirical vs predictive distribution)
  - Runtime: rt1a_theoph_bateman, rt1b_theoph_mmode, rt1c_rollcall_senate, rt1d_movielens
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.lines as mlines
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erfc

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


def _load_su():
    d = np.load(DATA_ROOT / "movielens/lam1_seed0_selective_uncert.npz", allow_pickle=True)
    return d


# =============================================================================
# ML1: STRIDE N=1 vs N=16 and STRIDE N=1 vs Bayes D=2 (per held-out rating)
# =============================================================================

def build_ml1() -> None:
    print("\n=== Building ML1 (STRIDE N=1 vs N=16 and vs Bayes D=2 hexbins) ===", flush=True)
    d = _load_su()
    y0 = d["test_y"].astype(int) - 1
    idx = np.arange(len(y0))
    lp_s1 = np.log(np.clip(d["P_stride_N1"][idx, y0].astype(np.float64), 1e-12, 1.0))
    lp_s16 = np.log(np.clip(d["P_stride_N16"][idx, y0].astype(np.float64), 1e-12, 1.0))
    lp_b2 = np.log(np.clip(d["P_bayes_d2_flex"][idx, y0].astype(np.float64), 1e-12, 1.0))

    for stem, x_arr, y_arr, xlab, ylab in [
        ("ml1a_stride_n1_vs_n16", lp_s16, lp_s1, r"$\log p(r)$ STRIDE ($N=16$)", r"$\log p(r)$ STRIDE ($N=1$)"),
        ("ml1b_stride_n1_vs_bayes", lp_b2, lp_s1, r"$\log p(r)$ Bayes ($D=2$, learnt $\sigma_0$)", r"$\log p(r)$ STRIDE ($N=1$)"),
    ]:
        r_val = float(np.corrcoef(x_arr, y_arr)[0, 1])
        mae = float(np.mean(np.abs(x_arr - y_arr)))
        print(f"  [{stem}] r = {r_val:.4f} | MAE = {mae:.4f} nats (n={len(y0):,})", flush=True)

        fig, ax = make_panel_fig(SIZE_2)
        lo, hi = -6.0, 0.05
        m = (x_arr >= lo) & (y_arr >= lo)
        hb = ax.hexbin(x_arr[m], y_arr[m], gridsize=55, cmap="Blues", norm=LogNorm(), mincnt=1, linewidths=0.05, extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color="#222222", ls="--", lw=0.85, zorder=5)
        cb = fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label("Count", fontsize=5.6)
        cb.ax.tick_params(labelsize=5.2)
        ax.text(
            0.04, 0.95,
            rf"$r = {r_val:.4f}$" + "\n" + rf"$\mathrm{{MAE}} = {mae:.3f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        clean_ax(ax, ygrid=True, xgrid=True)

        # Save summary stats + decile diagnostics in CSV (avoid 100k-row huge CSV)
        qs = np.linspace(0.01, 0.99, 99)
        df_c = pd.DataFrame({
            "quantile": qs,
            "x_q": np.quantile(x_arr, qs),
            "y_q": np.quantile(y_arr, qs),
            "pearson_r": r_val,
            "mae": mae,
            "n_ratings": len(y0),
        })
        save_panel(fig, stem, df_c)


# =============================================================================
# ML2: Shift alignment with rank 10 in predicted mean rating
# =============================================================================

def build_ml2() -> None:
    print("\n=== Building ML2 (Shift alignment with Bayes D=10 in mean rating) ===", flush=True)
    d = _load_su()
    stars = np.arange(1, 6, dtype=np.float64)[None, :]
    mu_s16 = np.sum(d["P_stride_N16"].astype(np.float64) * stars, axis=1)
    mu_b2 = np.sum(d["P_bayes_d2_flex"].astype(np.float64) * stars, axis=1)
    mu_b10 = np.sum(d["P_bayes_d10_flex"].astype(np.float64) * stars, axis=1)

    dx = mu_b10 - mu_b2
    dy = mu_s16 - mu_b2
    r_val = float(np.corrcoef(dx, dy)[0, 1])
    sl, ic = np.polyfit(dx, dy, 1)
    print(f"  [ml2] r = {r_val:+.4f} | slope = {sl:.3f} | intercept = {ic:+.4f}", flush=True)

    fig, ax = make_panel_fig(SIZE_2)
    lim = 1.65
    m = (np.abs(dx) <= lim) & (np.abs(dy) <= lim)
    hb = ax.hexbin(dx[m], dy[m], gridsize=55, cmap="Blues", norm=LogNorm(), mincnt=1, linewidths=0.05, extent=(-lim, lim, -lim, lim))
    ax.axhline(0.0, color="#aaaaaa", ls=":", lw=0.65, zorder=2)
    ax.axvline(0.0, color="#aaaaaa", ls=":", lw=0.65, zorder=2)
    xg = np.array([-lim, lim])
    ax.plot(xg, ic + sl * xg, color=PAL["mfld"], ls="--", lw=0.95, zorder=5)
    cb = fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("Count", fontsize=5.6)
    cb.ax.tick_params(labelsize=5.2)
    ax.text(
        0.04, 0.95,
        rf"$r = {r_val:+.3f}$" + "\n" + rf"slope $= {sl:.2f}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"Bayes ($D=10$) $-$ Bayes ($D=2$) mean rating")
    ax.set_ylabel(r"STRIDE ($N=16$) $-$ Bayes ($D=2$) mean rating")
    clean_ax(ax, ygrid=True, xgrid=True)

    # Save binned trend in CSV
    edges = np.linspace(-1.5, 1.5, 31)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        mb = (dx >= a) & (dx < b)
        if np.sum(mb) > 0:
            rows.append(dict(dx_mid=0.5 * (a + b), dy_mean=float(np.mean(dy[mb])), dy_sd=float(np.std(dy[mb])), count=int(np.sum(mb)), pearson_r=r_val, slope=sl))
    save_panel(fig, "ml2_shift_alignment_rank10", pd.DataFrame(rows))


# =============================================================================
# ML3: Calibration Trio (one file per panel + fixed "D2 Flex" labels!)
# =============================================================================

def _discrete_hdr_metrics(P: np.ndarray, y0: np.ndarray, alphas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-P, axis=1)
    p_sorted = np.take_along_axis(P, order, axis=1)
    cs = np.cumsum(p_sorted, axis=1)
    true_rank = np.argmax(order == y0[:, None], axis=1)
    covs, sizes = [], []
    for a in alphas:
        k = np.sum(cs < a, axis=1) + 1
        k = np.clip(k, 1, P.shape[1])
        covs.append(float(np.mean(true_rank < k)))
        sizes.append(float(np.mean(k)))
    return np.asarray(covs), np.asarray(sizes)


def build_ml3() -> None:
    print("\n=== Building ML3 (MovieLens Calibration Trio: 3a reliability, 3b HDR, 3c PIT) ===", flush=True)
    d = _load_su()
    y0 = d["test_y"].astype(int) - 1
    models = [
        ("STRIDE ($N=16$)",              d["P_stride_N16"].astype(np.float64),     PAL["stride"],     "-",  "o", 6),
        ("STRIDE ($N=1$)",               d["P_stride_N1"].astype(np.float64),      PAL["stride"],     "--", "*", 7),
        (r"Bayes ($D=2$, learnt $\sigma_0$)", d["P_bayes_d2_flex"].astype(np.float64), PAL["bayes_flex"], "-.", "^", 4),
        (r"Bayes ($D=10$, learnt $\sigma_0$)", d["P_bayes_d10_flex"].astype(np.float64), PAL["bayes_2"], ":",  "D", 4),
        (r"Bayes ($D=2$, fixed $\sigma_0$)", d["P_bayes_d2"].astype(np.float64),   PAL["bayes_1"],    ":",  "x", 3),
    ]

    # ---- ML3a: 5-star reliability diagram (all 5 rating classes flattened) ----
    bins = np.linspace(0.0, 1.0, 16)
    fig, ax = make_panel_fig(SIZE_3)
    ax.plot([0, 1], [0, 1], color="#999999", ls=":", lw=0.75, zorder=1)
    rows_a = []
    Y_oh = np.eye(5, dtype=np.float64)[y0]
    for lab, P, col, ls, mk, zo in models:
        pf = P.ravel()
        yf = Y_oh.ravel()
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mb = (pf >= lo) & (pf < hi if hi < 1.0 else pf <= hi)
            if np.sum(mb) >= 100:
                xm, ym = float(np.mean(pf[mb])), float(np.mean(yf[mb]))
                xs.append(xm); ys.append(ym)
                rows_a.append(dict(method=lab, pred_p=xm, emp_freq=ym, count=int(np.sum(mb))))
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=1.1, ms=2.6 if mk != "*" else 4.0, zorder=zo, label=lab)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical frequency")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(loc="lower right", fontsize=4.2, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.25, borderpad=0.20, labelspacing=0.15)
    save_panel(fig, "ml3a_reliability", pd.DataFrame(rows_a))

    # ---- ML3b: Discrete Highest-Probability-Set (HDR) coverage ----
    alphas = np.linspace(0.30, 0.95, 14)
    fig, ax = make_panel_fig(SIZE_3)
    ax.plot([0.28, 0.97], [0.28, 0.97], color="#999999", ls=":", lw=0.75, zorder=1)
    rows_b = []
    for lab, P, col, ls, mk, zo in models:
        covs, szs = _discrete_hdr_metrics(P, y0, alphas)
        ax.plot(alphas, covs, color=col, ls=ls, marker=mk, lw=1.1, ms=2.5 if mk != "*" else 3.8, markevery=2, zorder=zo)
        for a, c, s in zip(alphas, covs, szs):
            rows_b.append(dict(method=lab, nominal=float(a), hdr_coverage=float(c), mean_set_size=float(s)))
    ax.set_xlim(0.28, 0.97)
    ax.set_ylim(0.25, 0.98)
    ax.set_xlabel(r"Nominal coverage $1-\alpha$")
    ax.set_ylabel("Empirical HDR coverage")
    clean_ax(ax, ygrid=True, xgrid=True)
    save_panel(fig, "ml3b_hdr", pd.DataFrame(rows_b))

    # ---- ML3c: Exact (non-randomized) PIT uniformity ----
    u_grid = np.linspace(0.05, 0.95, 19)
    fig, ax = make_panel_fig(SIZE_3)
    ax.plot([0, 1], [0, 1], color="#999999", ls=":", lw=0.75, zorder=1)
    rows_c = []
    for lab, P, col, ls, mk, zo in models:
        cdf = np.cumsum(P, axis=1)
        f_hi = cdf[np.arange(len(y0)), y0]
        f_lo = f_hi - P[np.arange(len(y0)), y0]
        p_t = np.maximum(f_hi - f_lo, 1e-12)
        emp = np.mean(np.clip((u_grid[None, :] - f_lo[:, None]) / p_t[:, None], 0.0, 1.0), axis=0)
        ax.plot(u_grid, emp, color=col, ls=ls, marker=mk, lw=1.1, ms=2.5 if mk != "*" else 3.8, markevery=3, zorder=zo)
        for u, e in zip(u_grid, emp):
            rows_c.append(dict(method=lab, u=float(u), emp_pit_cdf=float(e)))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"Nominal quantile $u$")
    ax.set_ylabel(r"Empirical PIT CDF $\hat F(u)$")
    clean_ax(ax, ygrid=True, xgrid=True)
    save_panel(fig, "ml3c_pit", pd.DataFrame(rows_c))


# =============================================================================
# ML4: Gain by user activity
# =============================================================================

def build_ml4() -> None:
    print("\n=== Building ML4 (Gain by user rating activity) ===", flush=True)
    d = _load_su()
    ti = d["test_i"].astype(int)
    y0 = d["test_y"].astype(int) - 1
    ucnt = d["user_cnt"].astype(int)[ti]
    idx = np.arange(len(y0))
    nll_s16 = -np.log(np.clip(d["P_stride_N16"][idx, y0], 1e-12, 1.0))
    nll_s1  = -np.log(np.clip(d["P_stride_N1"][idx, y0], 1e-12, 1.0))
    nll_b2f = -np.log(np.clip(d["P_bayes_d2_flex"][idx, y0], 1e-12, 1.0))
    nll_b10 = -np.log(np.clip(d["P_bayes_d10_flex"][idx, y0], 1e-12, 1.0))

    qs = np.quantile(ucnt, [0.0, 0.25, 0.50, 0.75, 1.0])
    labels_q = [f"Q{k+1}\n({int(qs[k])}–{int(qs[k+1])})" for k in range(4)]
    fig, ax = make_panel_fig(SIZE_2)
    ax.axhline(0.0, color="#999999", ls=":", lw=0.7, zorder=1)

    rows = []
    xs = np.arange(4)
    for mlab, nll_m, col, ls, mk in [
        ("STRIDE ($N=16$)", nll_s16, PAL["stride"], "-", "o"),
        ("STRIDE ($N=1$)",  nll_s1,  PAL["stride"], "--", "*"),
        (r"Bayes ($D=10$, learnt $\sigma_0$)", nll_b10, PAL["bayes_2"], ":", "D"),
    ]:
        ys, es = [], []
        for k in range(4):
            mb = (ucnt >= qs[k]) & (ucnt <= qs[k + 1] if k == 3 else ucnt < qs[k + 1])
            diff = nll_b2f[mb] - nll_m[mb]
            ym = float(np.mean(diff))
            yse = float(np.std(diff, ddof=1) / np.sqrt(np.sum(mb)))
            ys.append(ym); es.append(yse)
            rows.append(dict(method=mlab, quartile=k + 1, count_lo=int(qs[k]), count_hi=int(qs[k + 1]), nll_gain_mean=ym, nll_gain_se=yse, n_ratings=int(np.sum(mb))))
        ax.errorbar(xs, ys, yerr=es, color=col, ls=ls, marker=mk, lw=1.2, ms=5.0 if mk == "*" else 3.5, capsize=2.0, elinewidth=0.8, zorder=5, label=mlab)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels_q, fontsize=5.5)
    ax.set_xlabel("User training-rating quartile")
    ax.set_ylabel(r"NLL gain vs. Bayes ($D=2$, learnt $\sigma_0$)")
    clean_ax(ax, ygrid=True)
    ax.legend(loc="lower right", fontsize=4.8, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.4, borderpad=0.22, labelspacing=0.16)
    save_panel(fig, "ml4_gain_by_user", pd.DataFrame(rows))


# =============================================================================
# ML5: Example PMFs chosen by largest NLL gain within each rating-SD quartile
# =============================================================================

def build_ml5() -> None:
    print("\n=== Building ML5 (4 Example PMFs: max gain in each rating-SD quartile) ===", flush=True)
    d = _load_su()
    tj = d["test_j"].astype(int)
    y_true = d["test_y"].astype(int)
    y0 = y_true - 1
    msd = d["movie_sd"].astype(np.float64)
    mcnt = d["movie_cnt"].astype(int)
    titles = d["movie_titles"]
    P_s16 = d["P_stride_N16"].astype(np.float64)
    P_s1  = d["P_stride_N1"].astype(np.float64)
    P_b2f = d["P_bayes_d2_flex"].astype(np.float64)
    P_b10 = d["P_bayes_d10_flex"].astype(np.float64)

    idx = np.arange(len(y0))
    gain = (-np.log(np.clip(P_b2f[idx, y0], 1e-12, 1.0))) - (-np.log(np.clip(P_s16[idx, y0], 1e-12, 1.0)))

    # Restrict to popular films (>=350 ratings) for recognizable titles, then pick max-gain pair in each SD quartile
    pop_mask = mcnt[tj] >= 350
    sd_vals = msd[tj[pop_mask]]
    q_edges = np.quantile(sd_vals, [0.0, 0.25, 0.50, 0.75, 1.0])
    stars = np.arange(1, 6)
    w = 0.22

    for qk in range(4):
        lo, hi = q_edges[qk], q_edges[qk + 1]
        mq = pop_mask & (msd[tj] >= lo) & (msd[tj] <= hi if qk == 3 else msd[tj] < hi)
        cand = np.where(mq)[0]
        # Largest NLL gain in this quartile
        obs_i = int(cand[np.argmax(gain[cand])])
        mj = int(tj[obs_i])
        yt = int(y_true[obs_i])
        short_t = str(titles[mj]).split("(")[0].strip()
        print(f"  [ml5 Q{qk+1}] {short_t} (SD={msd[mj]:.2f}, true={yt}*, gain={gain[obs_i]:+.2f} nats)", flush=True)

        fig, ax = make_panel_fig(SIZE_3)
        ax.axvspan(yt - 0.45, yt + 0.45, color="#fff3cd", alpha=0.85, zorder=0)
        ax.bar(stars - 1.5 * w, P_b2f[obs_i], width=w, color=PAL["bayes_flex"], zorder=3, label=r"Bayes ($D=2$, learnt $\sigma_0$)")
        ax.bar(stars - 0.5 * w, P_s16[obs_i], width=w, color=PAL["stride"], zorder=4, label=r"STRIDE ($N=16$)")
        ax.bar(stars + 0.5 * w, P_s1[obs_i],  width=w, color=PAL["stride_lt"], edgecolor=PAL["stride"], lw=0.45, hatch="//", zorder=4, label=r"STRIDE ($N=1$)")
        ax.bar(stars + 1.5 * w, P_b10[obs_i], width=w, color=PAL["bayes_2"], zorder=3, label=r"Bayes ($D=10$, learnt $\sigma_0$)")

        ax.set_xticks(stars)
        ax.set_xticklabels([rf"${s}^\star$" if s == yt else f"{s}" for s in stars])
        ax.set_ylim(0.0, max(0.75, float(max(P_b2f[obs_i].max(), P_s16[obs_i].max(), P_b10[obs_i].max())) * 1.25))
        ax.set_xlabel("Star rating")
        ax.set_ylabel("Predictive probability")
        clean_ax(ax, ygrid=True)
        if qk == 0:
            ax.legend(loc="upper left", fontsize=4.2, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.1, borderpad=0.18, labelspacing=0.14)

        df_p = pd.DataFrame({
            "star": stars,
            "bayes_d2_learnt": P_b2f[obs_i],
            "stride_n16": P_s16[obs_i],
            "stride_n1": P_s1[obs_i],
            "bayes_d10_learnt": P_b10[obs_i],
            "movie_title": short_t,
            "movie_sd": float(msd[mj]),
            "true_rating": yt,
            "nll_gain": float(gain[obs_i]),
            "sd_quartile": qk + 1,
        })
        save_panel(fig, f"ml5{chr(ord('a') + qk)}_pmf_q{qk+1}", df_p)


# =============================================================================
# ML6: Endpoint NLL vs N (5 seeds, mean ± 1 SD)
# =============================================================================

def build_ml6() -> None:
    print("\n=== Building ML6 (MovieLens 5-seed endpoint NLL vs N, mean ± 1 SD) ===", flush=True)
    df = pd.read_csv(DATA_ROOT / "movielens/lam1_5seed_per_seed.csv")
    agg = df.groupby(["raw_slug", "method", "N"], as_index=False).agg(
        nll_mean=("tail_nll", "mean"),
        nll_sd=("tail_nll", "std"),
        dl_mean=("dl_vs_stride16", "mean"),
    )

    fig, ax = make_panel_fig(SIZE_2)
    for rslug, col, ls in [("baseline_bayes_D2_flex", PAL["bayes_flex"], "-."), ("baseline_bayes_D10_flex", PAL["bayes_2"], ":")]:
        rr = agg[agg["raw_slug"] == rslug]
        ym, ysd = float(rr["nll_mean"].iloc[0]), float(rr["nll_sd"].iloc[0])
        ax.axhline(ym, color=col, ls=ls, lw=0.90, zorder=1)
        ax.axhspan(ym - ysd, ym + ysd, color=col, alpha=0.08, lw=0, zorder=0)

    x_map = {1: 0.0, 4: 1.0, 16: 2.0}
    offs = {"STRIDE": -0.09, "PP-MCMC (Block)": -0.03, "MFLD": 0.03, "PP-MCMC (Joint)": 0.09}
    series = [
        ("STRIDE",          [1, 4, 16], PAL["stride"],   "-",  "o", 6),
        ("PP-MCMC (Block)", [4, 16],    PAL["pp_block"], "-.", "^", 5),
        ("MFLD",            [4, 16],    PAL["mfld"],     "--", "s", 4),
        ("PP-MCMC (Joint)", [4, 16],    PAL["pp_joint"], ":",  "v", 4),
    ]
    rows = []
    for mkey, ns, col, ls, mk, zo in series:
        xs, ys, sds = [], [], []
        for nv in ns:
            sub = agg[(agg["method"] == mkey) & (agg["N"] == nv)]
            if len(sub) == 0:
                continue
            xs.append(x_map[nv] + (0.0 if nv == 1 else offs[mkey]))
            ys.append(float(sub["nll_mean"].iloc[0]))
            sds.append(float(sub["nll_sd"].iloc[0]))
            rows.append(dict(method=mkey, N=int(nv), nll_mean=ys[-1], nll_sd=sds[-1], dl_mean=float(sub["dl_mean"].iloc[0])))
        ax.errorbar(xs, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=1.15, ms=3.5, capsize=2.0, elinewidth=0.8, zorder=zo)
        if mkey == "STRIDE" and 1 in ns:
            ax.scatter([xs[0]], [ys[0]], color=col, marker="*", s=44, zorder=zo + 2)

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["1", "4", "16"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(1.152, 1.236)
    ax.set_xlabel(r"Number of particles $N$ ($\lambda = n$)")
    ax.set_ylabel(r"Held-out NLL (mean $\pm$ 1 SD)")
    clean_ax(ax, ygrid=True)
    h_ml6 = [
        mlines.Line2D([], [], color=PAL["stride"], ls="-", marker="o", ms=3.3, label="STRIDE"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="-.", marker="^", ms=3.3, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls=":", marker="v", ms=3.3, label="PP-MCMC (Joint)"),
        mlines.Line2D([], [], color=PAL["mfld"], ls="--", marker="s", ms=3.1, label="MFLD"),
        mlines.Line2D([], [], color=PAL["bayes_flex"], ls="-.", lw=0.90, label=r"Bayes ($D=2$, learnt $\sigma_0$)"),
        mlines.Line2D([], [], color=PAL["bayes_2"], ls=":", lw=0.95, label=r"Bayes ($D=10$, learnt $\sigma_0$)"),
    ]
    ax.legend(handles=h_ml6, loc="upper right", ncol=2, fontsize=4.4, columnspacing=0.6, handlelength=1.35, frameon=True, framealpha=0.92, edgecolor="#cccccc", borderpad=0.22, labelspacing=0.16)
    save_panel(fig, "ml6_endpoint_nll_vs_N", pd.DataFrame(rows))


# =============================================================================
# ML7: Per-Movie Gain vs Count & Per-Genre Gain Bars
# =============================================================================

def build_ml7() -> None:
    print("\n=== Building ML7 (Per-movie gain vs #ratings & per-genre gain bars) ===", flush=True)
    d = _load_su()
    tj = d["test_j"].astype(int)
    y0 = d["test_y"].astype(int) - 1
    mcnt = d["movie_cnt"].astype(int)
    titles = d["movie_titles"]
    genres = d["movie_genres"]
    idx = np.arange(len(y0))
    gain = (-np.log(np.clip(d["P_bayes_d2_flex"][idx, y0], 1e-12, 1.0))) - (-np.log(np.clip(d["P_stride_N16"][idx, y0], 1e-12, 1.0)))

    # ---- ML7a: Per-movie gain vs number of training ratings ----
    rows_m = []
    for j in range(len(mcnt)):
        mj = tj == j
        nt = int(np.sum(mj))
        if nt < 20 or mcnt[j] < 50:
            continue
        rows_m.append(dict(
            movie_idx=j, title=str(titles[j]), n_train_ratings=int(mcnt[j]),
            n_test_ratings=nt, nll_gain=float(np.mean(gain[mj])),
        ))
    df_m = pd.DataFrame(rows_m)

    fig, ax = make_panel_fig(SIZE_2)
    ax.axhline(0.0, color="#aaaaaa", ls=":", lw=0.7, zorder=1)
    ax.scatter(df_m["n_train_ratings"], df_m["nll_gain"], s=8, color=PAL["stride"], alpha=0.45, edgecolors="white", lw=0.15, zorder=3)

    # Name top 5 popular outlier films (>=350 ratings)
    top5 = df_m[df_m["n_train_ratings"] >= 350].sort_values("nll_gain", ascending=False).head(5)
    offs = [(-44, 4), (5, 3), (-44, -8), (5, -7), (-46, 3)]
    for oi, (_, r) in enumerate(top5.iterrows()):
        st = r["title"].split("(")[0].strip()
        if len(st) > 18:
            st = st[:17] + "…"
        dx, dy = offs[oi % len(offs)]
        ax.annotate(
            st, (r["n_train_ratings"], r["nll_gain"]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=4.7, color="#1a1a1a", zorder=6,
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.4),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Movie training ratings (log scale)")
    ax.set_ylabel(r"NLL gain vs. Bayes ($D=2$, learnt $\sigma_0$)")
    clean_ax(ax, ygrid=True, xgrid=True)
    save_panel(fig, "ml7a_movie_gain_vs_count", df_m)

    # ---- ML7b: Per-genre gain bars across all 18 MovieLens genres ----
    g_gains: Dict[str, List[np.ndarray]] = {}
    for j in range(len(genres)):
        mj = tj == j
        if not np.any(mj):
            continue
        vals = gain[mj]
        for gname in str(genres[j]).split("|"):
            gname = gname.strip()
            if gname:
                g_gains.setdefault(gname, []).append(vals)

    rows_g = []
    for gname, chunks in g_gains.items():
        all_v = np.concatenate(chunks)
        rows_g.append(dict(
            genre=gname,
            nll_gain_mean=float(np.mean(all_v)),
            nll_gain_se=float(np.std(all_v, ddof=1) / np.sqrt(len(all_v))),
            n_ratings=int(len(all_v)),
        ))
    df_g = pd.DataFrame(rows_g).sort_values("nll_gain_mean", ascending=True).reset_index(drop=True)

    fig, ax = make_panel_fig(SIZE_2)
    y_pos = np.arange(len(df_g))
    ax.barh(y_pos, df_g["nll_gain_mean"], xerr=df_g["nll_gain_se"], height=0.72, color=PAL["stride"], alpha=0.85, ecolor="#222222", error_kw=dict(elinewidth=0.6, capsize=1.2), zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_g["genre"], fontsize=4.8)
    ax.set_xlabel(r"Mean NLL gain vs. Bayes ($D=2$, learnt $\sigma_0$)")
    clean_ax(ax, ygrid=False, xgrid=True)
    save_panel(fig, "ml7b_genre_gain", df_g)


# =============================================================================
# Runtime: 4 split panels (Theoph Bateman, MM-ODE, Senate, MovieLens)
# =============================================================================

def build_runtime() -> None:
    print("\n=== Building Runtime Split Panels (rt1a–rt1d) ===", flush=True)
    rt = json.loads((DATA_ROOT / "runtime/matched_kernel_timings.json").read_text())

    # ---- rt1a & rt1b: Theophylline Bateman & MM-ODE (ms/iter vs N, baselines N>=4 only) ----
    df_th = pd.DataFrame(rt["theophylline"])
    for tier, stem in [("bateman", "rt1a_theoph_bateman"), ("mm_ode", "rt1b_theoph_mmode")]:
        sub = df_th[df_th["tier"] == tier].copy()
        fig, ax = make_panel_fig(SIZE_2)
        rows = []
        for m_raw, m_lab, n_min, col, ls, mk in [
            ("STRIDE (ULA)",       "STRIDE (ULA)",  1, PAL["stride_lt"], "--", "o"),
            ("MFLD",               "MFLD",          4, PAL["mfld"],      ":",  "s"),
            ("STRIDE (NRPT-GHMC)", "STRIDE (NRPT)", 1, PAL["stride"],    "-",  "o"),
            ("PP-MCMC",            "PP-MCMC",       4, PAL["pp_block"],  "-.", "^"),
        ]:
            sm = sub[(sub["method"] == m_raw) & (sub["N"] >= n_min)].sort_values("N")
            if len(sm) == 0:
                continue
            ns = sm["N"].to_numpy(dtype=np.float64)
            ms = sm["ms_per_iter"].to_numpy(dtype=np.float64)
            ax.plot(ns, ms, color=col, ls=ls, marker=mk, lw=1.2, ms=3.4, zorder=5, label=m_lab)
            if m_lab.startswith("STRIDE") and 1 in ns:
                ax.scatter([1.0], [ms[0]], color=col, marker="*", s=40, zorder=7)
            for n_i, m_i in zip(ns, ms):
                rows.append(dict(tier=tier, method=m_lab, N=int(n_i), ms_per_iter=float(m_i)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(["1", "4", "16", "64"])
        ax.set_xlabel(r"Number of particles $N$")
        ax.set_ylabel("GPU time per iteration (ms)")
        clean_ax(ax, ygrid=True, xgrid=True)
        if tier == "bateman":
            ax.legend(loc="upper left", fontsize=4.8, frameon=True, framealpha=0.92, edgecolor="#cccccc", handlelength=1.4, borderpad=0.22, labelspacing=0.16)
        save_panel(fig, stem, pd.DataFrame(rows))

    # ---- rt1c: Roll-Call Senate matched-kernel runtime bars (renaming Bip -> Block, baselines N>=8) ----
    df_rc = pd.DataFrame(rt["rollcall"]["senate"])
    keep_rc = [
        ("stride_N1_T20k",   "STRIDE (Block, $N=1$)",   PAL["stride_lt"]),
        ("stride_N16_T20k",  "STRIDE (Block, $N=16$)",  PAL["stride"]),
        ("pp_block_N16_T20k","PP-MCMC (Block, $N=16$)", PAL["pp_block"]),
        ("pp_joint_N16_T20k","PP-MCMC (Joint, $N=16$)", PAL["pp_joint"]),
        ("mfld_N16_T20k",    "MFLD ($N=16$)",           PAL["mfld"]),
    ]
    rows_rc = []
    fig, ax = make_panel_fig(SIZE_2)
    y_pos = np.arange(len(keep_rc))[::-1]
    for yp, (sl, lab, col) in zip(y_pos, keep_rc):
        r = df_rc[df_rc["slug"] == sl]
        if len(r) == 0:
            continue
        w_s = float(r["gpu_wall_seed0_s"].iloc[0])
        ax.barh([yp], [w_s], height=0.62, color=col, edgecolor="white", lw=0.4, zorder=3)
        ax.text(w_s + 12, yp, f"{w_s:.0f}s", va="center", ha="left", fontsize=5.2)
        rows_rc.append(dict(slug=sl, label=lab, gpu_wall_s=w_s))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[1] for x in keep_rc], fontsize=5.4)
    ax.set_xlim(0, 820)
    ax.set_xlabel("GPU wall-clock for $T=20\\mathrm{k}$ (s)")
    clean_ax(ax, ygrid=False, xgrid=True)
    save_panel(fig, "rt1c_rollcall_senate", pd.DataFrame(rows_rc))

    # ---- rt1d: MovieLens matched-kernel runtime bars (renamed "STRIDE (Bip.)" -> "STRIDE (Block)") ----
    df_ml = pd.DataFrame(rt["movielens"])
    keep_ml = [
        ("efp_N1_T20k",     "STRIDE (Block, $N=1$)",   PAL["stride_lt"]),
        ("efp_N16_T20k",    "STRIDE (Block, $N=16$)",  PAL["stride"]),
        ("ps_bip_N16_T20k", "PP-MCMC (Block, $N=16$)", PAL["pp_block"]),
        ("ps_joint_N16_T20k","PP-MCMC (Joint, $N=16$)", PAL["pp_joint"]),
        ("mfld_N16_T20k",   "MFLD ($N=16$)",           PAL["mfld"]),
    ]
    rows_ml = []
    fig, ax = make_panel_fig(SIZE_2)
    y_pos = np.arange(len(keep_ml))[::-1]
    for yp, (sl, lab, col) in zip(y_pos, keep_ml):
        r = df_ml[df_ml["raw_slug"] == sl]
        if len(r) == 0:
            continue
        w_s = float(r["gpu_wall_seed0_s"].iloc[0])
        ax.barh([yp], [w_s], height=0.62, color=col, edgecolor="white", lw=0.4, zorder=3)
        ax.text(w_s + 18, yp, f"{w_s:.0f}s", va="center", ha="left", fontsize=5.2)
        rows_ml.append(dict(slug=sl, label=lab, gpu_wall_s=w_s))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[1] for x in keep_ml], fontsize=5.4)
    ax.set_xlim(0, 1180)
    ax.set_xlabel("GPU wall-clock for $T=20\\mathrm{k}$ (s)")
    clean_ax(ax, ygrid=False, xgrid=True)
    save_panel(fig, "rt1d_movielens", pd.DataFrame(rows_ml))


# =============================================================================
# ML9: MovieLens Rating Strip (3.3 x 2.6 in, 64 STRIDE draws vs Bayes D=2)
# =============================================================================

def _format_movie_title(raw_title: str) -> str:
    """Turn 'Shawshank Redemption, The (1994)' into 'The Shawshank Redemption (1994)'."""
    m = re.match(r"^(.*),\s+(The|A|An)\s+(\(\d{4}\))$", raw_title.strip())
    if m:
        return f"{m.group(2)} {m.group(1)} {m.group(3)}"
    return raw_title.strip()


def _ordinal_means_from_draws(
    draws_npz: Path,
    u_idx: np.ndarray,
    m_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute per-draw predicted mean rating (D, E) and 5-class probs (D, E, 5) on edges (u_idx, m_idx)."""
    z = np.load(draws_npz)
    a = np.asarray(z["a"], dtype=np.float64)      # (D, I)
    b = np.asarray(z["b"], dtype=np.float64)      # (D, J)
    U = np.asarray(z["U"], dtype=np.float64)      # (D, I, 2)
    V = np.asarray(z["V"], dtype=np.float64)      # (D, J, 2)
    mu0 = float(z["mu0"])
    sigma0 = float(z["sigma0"])
    tau1, tau2, tau3, tau4 = float(z["tau1"]), float(z["tau2"]), float(z["tau3"]), float(z["tau4"])

    inv_s0 = 1.0 / sigma0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    stars = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    n_draws = a.shape[0]
    n_edges = len(u_idx)
    means = np.empty((n_draws, n_edges), dtype=np.float64)
    probs_sum = np.zeros((n_edges, 5), dtype=np.float64)

    for s in range(n_draws):
        m = mu0 + a[s, u_idx] + b[s, m_idx] + np.sum(U[s, u_idx] * V[s, m_idx], axis=-1)
        u1 = (tau1 - m) * inv_s0
        u2 = (tau2 - m) * inv_s0
        u3 = (tau3 - m) * inv_s0
        u4 = (tau4 - m) * inv_s0

        p1 = 0.5 * erfc(-u1 * inv_sqrt2)
        p5 = 0.5 * erfc(u4 * inv_sqrt2)

        def _mid(ul: np.ndarray, uh: np.ndarray) -> np.ndarray:
            pos = 0.5 * (erfc(ul * inv_sqrt2) - erfc(uh * inv_sqrt2))
            neg = 0.5 * (erfc(-uh * inv_sqrt2) - erfc(-ul * inv_sqrt2))
            return np.maximum(np.where(ul > 0.0, pos, neg), 0.0)

        p2 = _mid(u1, u2)
        p3 = _mid(u2, u3)
        p4 = _mid(u3, u4)
        P = np.stack([p1, p2, p3, p4, p5], axis=-1)
        P /= np.maximum(np.sum(P, axis=-1, keepdims=True), 1e-300)
        means[s] = P @ stars
        probs_sum += P

    meta: Dict[str, Any] = {}
    if "iter_id" in z:
        meta["iter_id"] = np.asarray(z["iter_id"], dtype=np.int64)
        meta["particle_id"] = np.asarray(z["particle_id"], dtype=np.int64)
    return means, probs_sum / float(n_draws), meta


def build_ml9() -> None:
    print("\n=== Building ML9 (MovieLens Rating Strip: 64 STRIDE draws vs Bayes D=2) ===", flush=True)
    stride_draws_p = DATA_ROOT / "movielens/ml9_stride_N16_64draws.npz"
    bayes_draws_p = DATA_ROOT / "movielens/ml9_bayes_d2_flex_64draws.npz"
    if not stride_draws_p.exists() or not bayes_draws_p.exists():
        print(f"  [SKIP ML9] Missing draw files: {stride_draws_p.exists()}, {bayes_draws_p.exists()}", flush=True)
        return

    d = _load_su()
    ti = d["test_i"].astype(np.int64)
    tj = d["test_j"].astype(np.int64)
    r_all = d["test_y"].astype(np.int64)
    r0_all = r_all - 1
    mcnt = d["movie_cnt"].astype(np.int64)
    titles = d["movie_titles"]
    P_str = d["P_stride_N16"].astype(np.float64)
    P_b2 = d["P_bayes_d2_flex"].astype(np.float64)
    P_b10 = d["P_bayes_d10_flex"].astype(np.float64)

    stars = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    idx_all = np.arange(len(r_all))
    p_r_str = np.clip(P_str[idx_all, r0_all], 1e-12, 1.0)
    p_r_b2 = np.clip(P_b2[idx_all, r0_all], 1e-12, 1.0)
    gain_all = (-np.log(p_r_b2)) - (-np.log(p_r_str))
    bayes_mode = np.argmax(P_b2, axis=1) + 1
    bayes_mean = P_b2 @ stars
    bayes10_mean = P_b10 @ stars
    err_lvl = np.minimum(np.abs(r_all - bayes_mode), 3)

    # Eligible held-out ratings: films with >= 500 training ratings
    elig_idx = np.where(mcnt[tj] >= 500)[0]
    print(f"  [ML9] Eligible held-out ratings (movie_cnt >= 500): {len(elig_idx)} / {len(r_all)}", flush=True)

    # Check: SD of predicted mean across 64 draws for EVERY eligible held-out rating
    mu_str_elig, _, meta_str = _ordinal_means_from_draws(stride_draws_p, ti[elig_idx], tj[elig_idx])
    mu_b2_elig, _, _ = _ordinal_means_from_draws(bayes_draws_p, ti[elig_idx], tj[elig_idx])
    sd_str_elig = np.std(mu_str_elig, axis=0, ddof=1)
    sd_b2_elig = np.std(mu_b2_elig, axis=0, ddof=1)
    lvl_elig = err_lvl[elig_idx]

    lvl_names = {0: "Bayes right", 1: "1 off", 2: "2 off", 3: "3+ off"}
    mean_sd_str_by_lvl: List[float] = []
    mean_sd_b2_by_lvl: List[float] = []
    print("  [ML9 check] Average SD of predicted mean across 64 draws (all eligible held-out ratings):", flush=True)
    for lvl in (0, 1, 2, 3):
        m_l = lvl_elig == lvl
        ms = float(np.mean(sd_str_elig[m_l]))
        mb = float(np.mean(sd_b2_elig[m_l]))
        med_s = float(np.median(sd_str_elig[m_l]))
        med_b = float(np.median(sd_b2_elig[m_l]))
        mean_sd_str_by_lvl.append(ms)
        mean_sd_b2_by_lvl.append(mb)
        print(
            f"    level {lvl} ({lvl_names[lvl]:11s}, n={int(np.sum(m_l)):5d}): "
            f"STRIDE SD mean={ms:.4f} (med={med_s:.4f}) | Bayes D=2 SD mean={mb:.4f} (med={med_b:.4f})",
            flush=True,
        )
    rises_str = all(mean_sd_str_by_lvl[k + 1] > mean_sd_str_by_lvl[k] for k in range(3))
    rises_b2 = all(mean_sd_b2_by_lvl[k + 1] > mean_sd_b2_by_lvl[k] for k in range(3))
    print(
        f"  [ML9 check] Average SD rises monotonically with error level? "
        f"STRIDE={rises_str} ({[round(x, 4) for x in mean_sd_str_by_lvl]}), "
        f"Bayes D=2={rises_b2} ({[round(x, 4) for x in mean_sd_b2_by_lvl]})",
        flush=True,
    )

    # Row selection by exact rule: 25th, 50th, 75th percentiles of NLL gain per level, no film twice
    elig_pos_map = {int(e): pos for pos, e in enumerate(elig_idx)}
    used_movies = set()
    chosen: List[Dict[str, Any]] = []
    print("  [ML9] Chosen 12 rows (by rule):", flush=True)
    for lvl in (0, 1, 2, 3):
        cand = elig_idx[lvl_elig == lvl]
        order = cand[np.argsort(gain_all[cand])]  # ascending gain
        for pct in (25, 50, 75):
            pos = int(round((pct / 100.0) * (len(order) - 1)))
            while pos < len(order) and int(tj[order[pos]]) in used_movies:
                pos += 1
            e = int(order[pos])
            mv = int(tj[e])
            used_movies.add(mv)
            epos = elig_pos_map[e]
            raw_t = str(titles[mv])
            disp_t = _format_movie_title(raw_t)
            rec = {
                "row_idx": len(chosen),
                "edge": e,
                "elig_pos": epos,
                "level": lvl,
                "level_label": lvl_names[lvl],
                "percentile": pct,
                "user": int(ti[e]),
                "movie": mv,
                "title": raw_t,
                "disp_title": disp_t,
                "r": int(r_all[e]),
                "bayes_mode": int(bayes_mode[e]),
                "bayes_mean": float(bayes_mean[e]),
                "bayes_d10_mean": float(bayes10_mean[e]),
                "prob_bayes_r": float(p_r_b2[e]),
                "prob_stride_r": float(p_r_str[e]),
                "nll_gain": float(gain_all[e]),
                "stride_sd": float(sd_str_elig[epos]),
                "bayes_sd": float(sd_b2_elig[epos]),
                "draw_means": mu_str_elig[:, epos].copy(),
            }
            chosen.append(rec)
            print(
                f"    row {rec['row_idx']:2d} | L{lvl} ({lvl_names[lvl]:11s}) p{pct:2d} | "
                f"u={rec['user']:4d} m={mv:4d} ({int(mcnt[mv]):4d} tr) | {disp_t} | r={rec['r']}* "
                f"(B mode={rec['bayes_mode']}, mean={rec['bayes_mean']:.2f}) | "
                f"pB={rec['prob_bayes_r']:.3f} pS={rec['prob_stride_r']:.3f} gain={rec['nll_gain']:+.3f} | "
                f"SD_str={rec['stride_sd']:.3f} SD_b2={rec['bayes_sd']:.3f}",
                flush=True,
            )

    # Plot: 3.3 x 2.6 in, grouped top-to-bottom by error level (0 -> 1 -> 2 -> 3+)
    fig, ax = make_panel_fig((3.30, 2.60))
    group_gap = 0.72
    y_coords: List[float] = []
    group_tops: List[Tuple[int, float]] = []
    rule_ys: List[float] = []
    cur_y = 0.0
    for lvl in (0, 1, 2, 3):
        group_tops.append((lvl, cur_y - 0.50))
        if lvl > 0:
            rule_ys.append(cur_y - 0.50 - 0.22)
        for _ in range(3):
            y_coords.append(cur_y)
            cur_y += 1.0
        cur_y += group_gap

    rng = np.random.default_rng(0)
    iter_ids = meta_str.get("iter_id", np.zeros(64, dtype=np.int64))
    part_ids = meta_str.get("particle_id", np.arange(64, dtype=np.int64))
    rows_csv: List[Dict[str, Any]] = []

    for ry in rule_ys:
        ax.axhline(ry, color="#cccccc", lw=0.55, zorder=1)
    for lvl, gy in group_tops:
        sd_s_l = mean_sd_str_by_lvl[lvl]
        sd_b_l = mean_sd_b2_by_lvl[lvl]
        if lvl == 0:
            glab = f"{lvl_names[lvl]}  (all: SD {sd_s_l:.2f} vs {sd_b_l:.2f})"
        else:
            glab = f"{lvl_names[lvl]}  ({sd_s_l:.2f} vs {sd_b_l:.2f})"
        ax.text(
            0.94, gy, glab,
            ha="left", va="center", fontsize=4.35, fontweight="bold", color="#444444",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.35),
            zorder=4,
        )

    for rec, yc in zip(chosen, y_coords):
        dm = rec["draw_means"]
        jit = rng.uniform(-0.20, 0.20, size=len(dm))
        ax.scatter(dm, np.full(len(dm), yc) + jit, s=5.5, color=PAL["stride"], alpha=0.42, linewidths=0, zorder=3)
        ax.plot([rec["bayes_d10_mean"]], [yc], color=PAL["bayes_2"], marker="|", ms=6.2, mew=1.2, ls="none", zorder=7)
        ax.scatter([rec["bayes_mean"]], [yc], facecolor="white", edgecolor="#111111", marker="D", s=14, lw=0.85, zorder=6)
        ax.scatter([float(rec["r"])], [yc], facecolor="#d62728", edgecolor="white", marker="*", s=34, lw=0.25, zorder=8)

        # Right margin: probability of realised rating under Bayes and under STRIDE
        ax.text(
            1.025, yc, f"{rec['prob_bayes_r']:.2f}",
            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.6, color="#444444", clip_on=False,
        )
        ax.text(
            1.195, yc, f"{rec['prob_stride_r']:.2f}",
            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.6, color=PAL["stride_dark"], fontweight="bold", clip_on=False,
        )

        for s_i in range(len(dm)):
            rows_csv.append({
                "row_idx": rec["row_idx"],
                "level": rec["level"],
                "level_label": rec["level_label"],
                "percentile": rec["percentile"],
                "user": rec["user"],
                "movie": rec["movie"],
                "title": rec["title"],
                "r": rec["r"],
                "bayes_mode": rec["bayes_mode"],
                "bayes_mean": rec["bayes_mean"],
                "bayes_d10_mean": rec["bayes_d10_mean"],
                "prob_bayes_r": rec["prob_bayes_r"],
                "prob_stride_r": rec["prob_stride_r"],
                "nll_gain": rec["nll_gain"],
                "draw": int(s_i),
                "iter_id": int(iter_ids[s_i]),
                "particle_id": int(part_ids[s_i]),
                "draw_mean": float(dm[s_i]),
            })

    # Right-margin column headers
    hdr_y = group_tops[0][1]
    ax.text(
        1.025, hdr_y, "Bayes",
        transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.4, fontweight="bold", color="#444444", clip_on=False,
    )
    ax.text(
        1.195, hdr_y, "STRIDE",
        transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.4, fontweight="bold", color=PAL["stride_dark"], clip_on=False,
    )

    ax.set_xlim(0.82, 5.18)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["1", "2", "3", "4", "5"])
    ax.set_ylim(y_coords[-1] + 0.65, group_tops[0][1] - 0.35)
    ax.set_yticks(y_coords)
    ax.set_yticklabels(
        [rf"{rec['disp_title']}, ${rec['r']}^\star$" for rec in chosen],
        fontsize=4.5,
    )
    ax.set_xlabel("Predicted mean / realised star rating")
    clean_ax(ax, ygrid=False, xgrid=True)

    # Compact embedded legend inside the 100%-empty left pocket of the "1 off" group
    h_ml9 = [
        mlines.Line2D([], [], color=PAL["stride"], ls="none", marker="o", ms=3.1, alpha=0.75, label="STRIDE draws"),
        mlines.Line2D([], [], color="#111111", ls="none", marker="D", mfc="white", mec="#111111", ms=3.1, label=r"Bayes ($D=2$)"),
        mlines.Line2D([], [], color=PAL["bayes_2"], ls="none", marker="|", ms=4.8, mew=1.1, label=r"Bayes ($D=10$)"),
        mlines.Line2D([], [], color="#d62728", ls="none", marker="*", mfc="#d62728", mec="white", mew=0.2, ms=4.8, label=r"Realised $r$"),
    ]
    ax.legend(
        handles=h_ml9, loc="upper left", bbox_to_anchor=(0.01, 0.70),
        fontsize=3.9, frameon=True, framealpha=0.92, edgecolor="#cccccc",
        handletextpad=0.22, borderpad=0.16, labelspacing=0.12,
    )

    save_panel(fig, "ml9_rating_strip", pd.DataFrame(rows_csv))


# =============================================================================
# ML10: Contentious Movie Empirical vs. Predictive Distribution (Blair Witch)
# =============================================================================

def build_ml10() -> None:
    print("\n=== Building ML10 (Contentious Movie Distribution: The Blair Witch Project, 1999) ===", flush=True)
    d = _load_su()
    titles = d["movie_titles"]
    j = [k for k, t in enumerate(titles) if "Blair Witch" in str(t)][0]
    tj = d["test_j"].astype(np.int64)
    r0 = d["test_y"].astype(np.int64) - 1
    m = tj == j
    n_te = int(np.sum(m))
    n_tr = int(d["movie_cnt"][j])
    m_sd = float(d["movie_sd"][j])

    emp = np.bincount(r0[m], minlength=5).astype(np.float64) / float(n_te)
    emp_se = np.sqrt(emp * (1.0 - emp) / float(n_te))

    def _model_summary(key: str):
        P = d[key].astype(np.float64)[m]
        pm = P.mean(axis=0)
        tv = 0.5 * float(np.sum(np.abs(emp - pm)))
        nll = float(-np.mean(np.log(np.clip(P[np.arange(n_te), r0[m]], 1e-12, 1.0))))
        return pm, tv, nll

    p_s16, tv_s16, nll_s16 = _model_summary("P_stride_N16")
    p_s1,  tv_s1,  nll_s1  = _model_summary("P_stride_N1")
    p_b2,  tv_b2,  nll_b2  = _model_summary("P_bayes_d2_flex")
    p_b10, tv_b10, nll_b10 = _model_summary("P_bayes_d10_flex")

    print(
        f"  [ML10] {titles[j]} | n_train={n_tr}, n_test={n_te}, SD={m_sd:.3f}\n"
        f"    Empirical    : {np.round(emp, 3)}\n"
        f"    STRIDE (N=16): {np.round(p_s16, 3)} | TV={tv_s16:.3f} | NLL={nll_s16:.3f}\n"
        f"    STRIDE (N=1) : {np.round(p_s1, 3)}  | TV={tv_s1:.3f}  | NLL={nll_s1:.3f}\n"
        f"    Bayes (D=2)  : {np.round(p_b2, 3)}  | TV={tv_b2:.3f}  | NLL={nll_b2:.3f}\n"
        f"    Bayes (D=10) : {np.round(p_b10, 3)} | TV={tv_b10:.3f} | NLL={nll_b10:.3f}",
        flush=True,
    )

    xs = np.arange(1, 6, dtype=np.float64)
    fig, ax = make_panel_fig(SIZE_2)

    # Empirical held-out rating histogram with binomial ±1 SE whiskers
    ax.bar(
        xs, emp, width=0.58,
        facecolor="#e4e6ea", edgecolor="#555555", linewidth=0.75,
        zorder=2, label=rf"Observed ($n={n_te}$)",
    )
    ax.errorbar(
        xs, emp, yerr=emp_se, fmt="none", ecolor="#555555",
        elinewidth=0.75, capsize=2.0, capthick=0.75, zorder=3,
    )

    # Predictive distributions marginalised over the same held-out users
    ax.plot(
        xs, p_b2, color=PAL["bayes_flex"], ls="-.", lw=1.20, marker="s", ms=3.4,
        zorder=4, label=rf"Bayes ($D=2$, NLL {nll_b2:.2f})",
    )
    ax.plot(
        xs, p_b10, color=PAL["bayes_2"], ls=":", lw=1.20, marker="D", ms=3.2,
        zorder=5, label=rf"Bayes ($D=10$, NLL {nll_b10:.2f})",
    )
    ax.plot(
        xs, p_s16, color=PAL["stride"], ls="-", lw=1.40, marker="o", ms=3.8,
        zorder=6, label=rf"STRIDE ($N=16$, NLL {nll_s16:.2f})",
    )
    ax.plot(
        xs, p_s1, color=PAL["stride"], ls="--", lw=1.10, marker="*", ms=5.2,
        zorder=7, label=rf"STRIDE ($N=1$, NLL {nll_s1:.2f})",
    )

    ax.text(
        0.025, 0.96,
        f"The Blair Witch Project (1999)\nSD = {m_sd:.2f} | TV: STRIDE {tv_s16:.3f} vs. Bayes {tv_b2:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=4.5, color="#222222",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#dddddd", alpha=0.92),
    )

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["1", "2", "3", "4", "5"])
    ax.set_xlim(0.45, 5.55)
    ax.set_ylim(0.0, 0.485)
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Rating probability")
    clean_ax(ax, ygrid=True)
    ax.legend(
        loc="upper right", fontsize=4.2, frameon=True, framealpha=0.92,
        edgecolor="#cccccc", handlelength=1.45, borderpad=0.20, labelspacing=0.14,
    )

    df_out = pd.DataFrame({
        "star": [1, 2, 3, 4, 5],
        "empirical_prob": emp,
        "empirical_se": emp_se,
        "stride_N16_prob": p_s16,
        "stride_N1_prob": p_s1,
        "bayes_D2_flex_prob": p_b2,
        "bayes_D10_flex_prob": p_b10,
    })
    save_panel(fig, "ml10_blair_witch_dist", df_out)


def main() -> None:
    apply_final_style()
    build_ml1()
    build_ml2()
    build_ml3()
    build_ml4()
    build_ml5()
    build_ml6()
    build_ml7()
    build_ml9()
    build_ml10()
    build_runtime()


if __name__ == "__main__":
    main()
