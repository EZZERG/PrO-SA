#!/usr/bin/env python3
"""Generate MovieLens-1M figures for Job 4 (lambda = n) in an isolated folder.

Reads ONLY from `artifacts/job4_movielens_lam_n/` and writes ONLY to
`artifacts/refreshed_figures_job4_lam_n/` so the Job 3 (lambda = sqrt(n*p) ≈ 0.187n)
figures in `figures/paper_plots/final/` and `artifacts/refreshed_figures/` are NEVER modified.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.lines as mlines
import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "scripts"))

import paper_plots.final_panels.common as common  # noqa: E402

JOB4_DIR = ROOT / "artifacts" / "job4_movielens_lam_n"
OUT_DIR = ROOT / "artifacts" / "refreshed_figures_job4_lam_n"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Redirect common's output & MovieLens input strictly to Job 4 isolated folder BEFORE importing builders
common.JOB3_DIR = JOB4_DIR
common.FINAL_DIR = OUT_DIR

from paper_plots.final_panels.common import (  # noqa: E402
    PAL,
    SIZE_2,
    SIZE_3,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)
import paper_plots.final_panels.build_movielens_and_runtime_figs as bmr  # noqa: E402

bmr.JOB3_DIR = JOB4_DIR


def _agg_trace(
    seeds_dict: Dict[str, Any],
    slug: str,
    ramp_step: int | None = None,
    *,
    x_mode: str = "iter",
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
    ysd = np.std(Y, axis=0, ddof=1)
    yse = ysd / math.sqrt(float(Y.shape[0]))
    yerr = yse if use_se else ysd
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if (ramp_step is not None and steps_ref is not None) else None
    return xm, ym, yerr, ysd, yse, ramp_x


def build_fig3c_job4() -> None:
    print("\n=== Building Job 4 (lambda=n) Fig 3c panels (iter SD/SE, logx SD/SE, wall-clock SD) ===", flush=True)
    ml_tr = json.loads((JOB4_DIR / "movielens_online_traces.json").read_text())["seeds"]
    df_ml = pd.read_csv(JOB4_DIR / "movielens_per_seed.csv")

    def _stat(slug: str, col: str = "tail_nll") -> Tuple[float, float, float]:
        v = df_ml[df_ml["raw_slug"] == slug][col].dropna().to_numpy(dtype=np.float64)
        m = float(v.mean())
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        return m, sd, (sd / math.sqrt(len(v)) if len(v) > 1 else 0.0)

    b2f_m, b2f_sd, b2f_se = _stat("baseline_bayes_D2_flex")
    b10_m, b10_sd, b10_se = _stat("baseline_bayes_D10_flex")
    mb64_m, mb64_sd, mb64_se = _stat("mb_stride_N64_s1_E360")
    mb64_w, _, _ = _stat("mb_stride_N64_s1_E360", "gpu_wall_seconds")
    mb16_m, mb16_sd, mb16_se = _stat("mb_stride_N16_s1_E360")
    mb16_w, _, _ = _stat("mb_stride_N16_s1_E360", "gpu_wall_seconds")
    s16_m, s16_sd, _ = _stat("stride_N16_s1_T20k")
    s16_w, _, _ = _stat("stride_N16_s1_T20k", "gpu_wall_seconds")
    s1_20_m, s1_20_sd, _ = _stat("stride_N1_s1_T100k_ckpt_T20k")
    s1_20_w, _, _ = _stat("stride_N1_s1_T100k_ckpt_T20k", "gpu_wall_seconds")
    pp_m, pp_sd, _ = _stat("pp_bip_N16_T20k")
    pp_w, _, _ = _stat("pp_bip_N16_T20k", "gpu_wall_seconds")
    mf_m, mf_sd, _ = _stat("mfld_N16_T20k")
    mf_w, _, _ = _stat("mfld_N16_T20k", "gpu_wall_seconds")

    # ---- Iteration panels: iter_sd, iter_se, iter, iter_logx_sd, iter_logx ----
    for stem, x_mode, use_se in [
        ("fig3c_movielens_nll_iter_sd",      "iter",     False),
        ("fig3c_movielens_nll_iter_se",      "iter",     True),
        ("fig3c_movielens_nll_iter",         "iter",     True),
        ("fig3c_movielens_nll_iter_logx_sd", "iter_log", False),
        ("fig3c_movielens_nll_iter_logx",    "iter_log", True),
    ]:
        fig, ax = make_panel_fig(SIZE_3)
        b10_e = b10_se if use_se else b10_sd
        mb64_e = mb64_se if use_se else mb64_sd

        ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.95, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
        ax.axhspan(b10_m - b10_e, b10_m + b10_e, color=PAL["bayes_2"], alpha=0.14, lw=0, zorder=1)
        ax.axhline(mb64_m, color=PAL["prosa_mb"], ls="--", lw=0.95, zorder=3, label=r"PrO-SA (MB, $N=64$, final)")
        ax.axhspan(mb64_m - mb64_e, mb64_m + mb64_e, color=PAL["prosa_mb"], alpha=0.14, lw=0, zorder=2)

        rows = [
            {"method": "ref:Bayes (D=10, learnt sigma0)", "iteration": np.nan, "nll_mean": b10_m,  "nll_sd": b10_sd,  "nll_se": b10_se},
            {"method": "ref:PrO-SA (MB, N=64, final)",    "iteration": np.nan, "nll_mean": mb64_m, "nll_sd": mb64_sd, "nll_se": mb64_se},
        ]

        specs = [
            (r"PrO-SA ($N=16$)",  "stride_N16_s1_T20k", 2000, dict(color=PAL["prosa"],    ls="-",  lw=1.25, zorder=6, star_end=False)),
            (r"PrO-SA ($N=1$)",   "stride_N1_s1_T100k", 2000, dict(color=PAL["prosa"],    ls="--", lw=1.10, zorder=7, star_end=True)),
            (r"PP-MCMC ($N=16$)", "pp_bip_N16_T20k",    None, dict(color=PAL["pp_block"], ls="-.", lw=1.10, zorder=4, star_end=False)),
            (r"MFLD ($N=16$)",    "mfld_N16_T20k",      None, dict(color=PAL["mfld"],     ls=":",  lw=1.15, zorder=5, star_end=False)),
        ]
        ylim = (1.155, 1.196)
        band_alpha = 0.21 if not use_se else 0.24
        for cname, sl, rstep, st in specs:
            xs, ym, yerr, ysd, yse, ramp_x = _agg_trace(ml_tr, sl, ramp_step=rstep, x_mode=x_mode, use_se=use_se, max_step=20000)
            ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=cname)
            ax.fill_between(xs, ym - yerr, ym + yerr, color=st["color"], alpha=band_alpha, lw=0, zorder=st["zorder"] - 1)
            if st.get("star_end"):
                ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
            if ramp_x is not None:
                ri = int(np.argmin(np.abs(xs - ramp_x)))
                if ylim[0] <= ym[ri] <= ylim[1]:
                    ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
            for xi, yi, sdi, sei in zip(xs, ym, ysd, yse):
                rows.append({
                    "method": cname,
                    "iteration": float(xi * 1000.0) if x_mode == "iter" else float(xi),
                    "nll_mean": float(yi), "nll_sd": float(sdi), "nll_se": float(sei),
                })

        if x_mode == "iter_log":
            ax.set_xscale("log")
            ax.set_xlim(90.0, 24500.0)
            ax.set_xlabel(r"Iteration $t$ (log scale)")
            clean_ax(ax, ygrid=True, xgrid=True)
        else:
            ax.set_xlim(0.0, 21.0)
            ax.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
            clean_ax(ax, ygrid=True, xgrid=False)
        ax.set_ylim(*ylim)
        ax.set_yticks([1.155, 1.160, 1.165, 1.170, 1.175, 1.180, 1.185, 1.190, 1.195])
        ax.set_ylabel("Held-out NLL (nats)")
        ax.legend(
            loc="upper right", fontsize=3.75, frameon=True, framealpha=0.94,
            edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.13,
        )
        save_panel(fig, stem, pd.DataFrame(rows))

    # ---- Wall-clock panel (RTX 4090, 10 seeds, ±1 SD) ----
    fig, ax = make_panel_fig(SIZE_3)
    ax.axhline(b2f_m, color=PAL["bayes_flex"], ls="-.", lw=0.85, zorder=2, label=r"Bayes ($D=2$, learnt $\sigma_0$)")
    ax.axhspan(b2f_m - b2f_sd, b2f_m + b2f_sd, color=PAL["bayes_flex"], alpha=0.10, lw=0, zorder=1)
    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.90, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_sd, b10_m + b10_sd, color=PAL["bayes_2"], alpha=0.12, lw=0, zorder=1)

    rows_t = [
        {"method": "ref:Bayes (D=2, learnt sigma0)",  "wall_s": np.nan, "nll_mean": b2f_m, "nll_sd": b2f_sd},
        {"method": "ref:Bayes (D=10, learnt sigma0)", "wall_s": np.nan, "nll_mean": b10_m, "nll_sd": b10_sd},
    ]
    time_specs = [
        ("PrO-SA ($N=16$)",      "stride_N16_s1_T20k",    2000, False, dict(color=PAL["prosa"],       ls="-",  lw=1.30, zorder=6, star_end=False)),
        ("PrO-SA ($N=1$)",       "stride_N1_s1_T100k",    2000, False, dict(color=PAL["prosa"],       ls="--", lw=1.15, zorder=7, star_end=True)),
        ("PrO-SA (MB, $N=64$)",  "mb_stride_N64_s1_E360", None, True,  dict(color=PAL["prosa_mb"],    ls="-",  lw=1.25, marker="d", ms=2.2, markevery=3, zorder=8)),
        ("PrO-SA (MB, $N=16$)",  "mb_stride_N16_s1_E360", None, True,  dict(color=PAL["prosa_mb_lt"], ls="--", lw=1.00, zorder=5)),
        ("PP-MCMC ($N=16$)",     "pp_bip_N16_T20k",       None, False, dict(color=PAL["pp_block"],    ls="-.", lw=1.15, zorder=4)),
        ("MFLD ($N=16$)",        "mfld_N16_T20k",         None, False, dict(color=PAL["mfld"],        ls=":",  lw=1.20, zorder=5)),
    ]
    ylim_t = (1.154, 1.242)
    max_x = 100.0
    for cname, sl, rstep, is_mb, st in time_specs:
        xs, ym, yerr, ysd, yse, ramp_x = _agg_trace(ml_tr, sl, ramp_step=rstep, x_mode="time", use_se=False, is_mb=is_mb)
        max_x = max(max_x, float(np.max(xs)))
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st.get("marker"), ms=st.get("ms", 2.4), markevery=st.get("markevery"),
                zorder=st["zorder"], label=cname)
        ax.fill_between(xs, ym - yerr, ym + yerr, color=st["color"], alpha=0.26, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end"):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim_t[0] <= ym[ri] <= ylim_t[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, sdi in zip(xs, ym, ysd):
            rows_t.append({"method": cname, "wall_s": float(xi), "nll_mean": float(yi), "nll_sd": float(sdi)})

    # Endpoint markers on curves (incl. hollow star for N=1 at T=20k)
    for ex, ey, fc, ec, mk, sz, zo in [
        (s16_w,   s16_m,   PAL["prosa"],       "white",         "o", 18, 10),
        (s1_20_w, s1_20_m, "white",            PAL["prosa"],    "*", 38, 10),
        (mb64_w,  mb64_m,  PAL["prosa_mb"],    "white",         "d", 20, 11),
        (mb16_w,  mb16_m,  PAL["prosa_mb_lt"], PAL["prosa_mb"], "d", 15, 10),
        (pp_w,    pp_m,    PAL["pp_block"],    "white",         "^", 18, 10),
        (mf_w,    mf_m,    PAL["mfld"],        "white",         "s", 16, 10),
    ]:
        ax.scatter([ex], [ey], facecolor=fc, edgecolor=ec, marker=mk, s=sz, lw=0.6, zorder=zo)

    ax.set_xscale("log")
    ax.set_xlim(0.4, max_x * 1.25)
    ax.set_ylim(*ylim_t)
    ax.set_xlabel("GPU wall-clock (s, RTX 4090)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper right", fontsize=3.20, frameon=True, framealpha=0.94,
        edgecolor="#cccccc", handlelength=1.20, borderpad=0.16, labelspacing=0.12,
    )
    save_panel(fig, "fig3c_movielens_nll_time", pd.DataFrame(rows_t))

    # ---- Zoomed wall-clock ±1 SD panel (same tight y-zoom as iter_sd so ±1 SD bands are prominent) ----
    fig, ax = make_panel_fig(SIZE_3)
    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.95, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_sd, b10_m + b10_sd, color=PAL["bayes_2"], alpha=0.14, lw=0, zorder=1)
    rows_ts = [{"method": "ref:Bayes (D=10, learnt sigma0)", "wall_s": np.nan, "nll_mean": b10_m, "nll_sd": b10_sd, "nll_se": b10_se}]
    zoom_specs = [
        ("PrO-SA ($N=16$)",     "stride_N16_s1_T20k",    2000, False, dict(color=PAL["prosa"],    ls="-",  lw=1.15, zorder=6, star_end=False)),
        ("PrO-SA ($N=1$)",      "stride_N1_s1_T100k",    2000, False, dict(color=PAL["prosa"],    ls="--", lw=1.05, zorder=7, star_end=True)),
        ("PrO-SA (MB, $N=64$)", "mb_stride_N64_s1_E360", None, True,  dict(color=PAL["prosa_mb"], ls="-",  lw=1.15, marker="d", ms=2.2, markevery=2, zorder=8)),
        ("PP-MCMC ($N=16$)",    "pp_bip_N16_T20k",       None, False, dict(color=PAL["pp_block"], ls="-.", lw=1.05, zorder=4)),
        ("MFLD ($N=16$)",       "mfld_N16_T20k",         None, False, dict(color=PAL["mfld"],     ls=":",  lw=1.10, zorder=5)),
    ]
    ylim_ts = (1.155, 1.196)
    for cname, sl, rstep, is_mb, st in zoom_specs:
        xs, ym, yerr, ysd, yse, ramp_x = _agg_trace(ml_tr, sl, ramp_step=rstep, x_mode="time", use_se=False, is_mb=is_mb)
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st.get("marker"), ms=st.get("ms", 2.2), markevery=st.get("markevery"),
                zorder=st["zorder"], label=cname)
        ax.fill_between(xs, ym - ysd, ym + ysd, color=st["color"], alpha=0.25, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end"):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim_ts[0] <= ym[ri] <= ylim_ts[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, sdi, sei in zip(xs, ym, ysd, yse):
            rows_ts.append({"method": cname, "wall_s": float(xi), "nll_mean": float(yi), "nll_sd": float(sdi), "nll_se": float(sei)})

    for ex, ey, fc, ec, mk, sz, zo in [
        (s16_w,   s16_m,   PAL["prosa"],    "white",      "o", 17, 10),
        (s1_20_w, s1_20_m, "white",         PAL["prosa"], "*", 36, 10),
        (mb64_w,  mb64_m,  PAL["prosa_mb"], "white",      "d", 19, 11),
        (pp_w,    pp_m,    PAL["pp_block"], "white",      "^", 17, 10),
        (mf_w,    mf_m,    PAL["mfld"],     "white",      "s", 15, 10),
    ]:
        ax.scatter([ex], [ey], facecolor=fc, edgecolor=ec, marker=mk, s=sz, lw=0.6, zorder=zo)

    ax.set_xscale("log")
    ax.set_xlim(0.8, max_x * 1.25)
    ax.set_ylim(*ylim_ts)
    ax.set_yticks([1.155, 1.160, 1.165, 1.170, 1.175, 1.180, 1.185, 1.190, 1.195])
    ax.set_xlabel("GPU wall-clock (s, RTX 4090)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper right", fontsize=3.75, frameon=True, framealpha=0.94,
        edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.13,
    )
    save_panel(fig, "fig3c_movielens_nll_time_sd", pd.DataFrame(rows_ts))


def build_ml6_job4() -> None:
    print("\n=== Building Job 4 (lambda=n) ML6 (endpoint NLL vs N, mean ± 1 SD) ===", flush=True)
    df = pd.read_csv(JOB4_DIR / "movielens_per_seed.csv")
    agg = df.groupby("raw_slug", as_index=False).agg(
        nll_mean=("tail_nll", "mean"),
        nll_sd=("tail_nll", "std"),
        n_seeds=("seed", "count"),
    ).set_index("raw_slug")
    agg["nll_sd"] = agg["nll_sd"].fillna(0.0)

    fig, ax = make_panel_fig(SIZE_2)
    for rslug, col, ls in [("baseline_bayes_D2_flex", PAL["bayes_flex"], "-."), ("baseline_bayes_D10_flex", PAL["bayes_2"], ":")]:
        ym, ysd = float(agg.loc[rslug, "nll_mean"]), float(agg.loc[rslug, "nll_sd"])
        ax.axhline(ym, color=col, ls=ls, lw=0.90, zorder=1)
        ax.axhspan(ym - ysd, ym + ysd, color=col, alpha=0.09, lw=0, zorder=0)

    x_map = {1: 0.0, 16: 1.0, 64: 2.0}
    series = [
        ("PrO-SA",          [(1, "stride_N1_s1_T100k", 0.0), (16, "stride_N16_s1_T20k", -0.10)], PAL["prosa"],    "-",  "o", 6),
        ("PrO-SA (MB)",     [(16, "mb_stride_N16_s1_E360", -0.04), (64, "mb_stride_N64_s1_E360", -0.04)], PAL["prosa_mb"], "-.", "d", 6),
        ("PP-MCMC (Block)", [(16, "pp_bip_N16_T20k", 0.03)],                                     PAL["pp_block"], "-.", "^", 5),
        ("PP-MCMC (Joint)", [(16, "pp_joint_N16_T20k", 0.09)],                                   PAL["pp_joint"], ":",  "v", 4),
        ("MFLD",            [(16, "mfld_N16_T20k", 0.15), (64, "mfld_N64_T20k", 0.04)],          PAL["mfld"],     "--", "s", 4),
    ]
    rows = []
    for mkey, pts, col, ls, mk, zo in series:
        xs, ys, sds = [], [], []
        for nv, slug, dx in pts:
            if slug not in agg.index:
                continue
            ym = float(agg.loc[slug, "nll_mean"])
            ysd = float(agg.loc[slug, "nll_sd"])
            ns = int(agg.loc[slug, "n_seeds"])
            xs.append(x_map[nv] + dx)
            ys.append(ym)
            sds.append(ysd)
            rows.append(dict(method=mkey, N=int(nv), n_seeds=ns, nll_mean=ym, nll_sd=ysd))
        ax.errorbar(xs, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=1.15, ms=3.5, capsize=2.0, elinewidth=0.8, zorder=zo)
        if mkey == "PrO-SA" and len(xs) > 0:
            ax.scatter([xs[0]], [ys[0]], color=col, marker="*", s=46, zorder=zo + 2)

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["1", "16", "64"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(1.152, 1.218)
    ax.set_xlabel(r"Number of particles $N$ ($\lambda = n$)")
    ax.set_ylabel(r"Held-out NLL (mean $\pm$ 1 SD)")
    clean_ax(ax, ygrid=True)
    h_ml6 = [
        mlines.Line2D([], [], color=PAL["prosa"], ls="-", marker="o", ms=3.3, label="PrO-SA"),
        mlines.Line2D([], [], color=PAL["prosa_mb"], ls="-.", marker="d", ms=3.3, label="PrO-SA (MB)"),
        mlines.Line2D([], [], color=PAL["pp_block"], ls="-.", marker="^", ms=3.3, label="PP-MCMC (Block)"),
        mlines.Line2D([], [], color=PAL["pp_joint"], ls=":", marker="v", ms=3.3, label="PP-MCMC (Joint)"),
        mlines.Line2D([], [], color=PAL["mfld"], ls="--", marker="s", ms=3.1, label="MFLD"),
        mlines.Line2D([], [], color=PAL["bayes_flex"], ls="-.", lw=0.90, label=r"Bayes ($D=2$, learnt $\sigma_0$)"),
        mlines.Line2D([], [], color=PAL["bayes_2"], ls=":", lw=0.95, label=r"Bayes ($D=10$, learnt $\sigma_0$)"),
    ]
    ax.legend(
        handles=h_ml6, loc="center right", bbox_to_anchor=(0.985, 0.56), ncol=2, fontsize=4.0,
        columnspacing=0.55, handlelength=1.25, frameon=True, framealpha=0.94, edgecolor="#cccccc",
        borderpad=0.20, labelspacing=0.14,
    )
    save_panel(fig, "ml6_endpoint_nll_vs_N", pd.DataFrame(rows))


def build_rt1d_job4() -> None:
    print("\n=== Building Job 4 (lambda=n) RT1d (RTX 4090 GPU wall-clock bars) ===", flush=True)
    rt4 = json.loads((JOB4_DIR / "runtime/movielens_timings.json").read_text())
    df_ml = pd.DataFrame(rt4["records"])
    keep_ml = [
        ("mb_stride_N16_s1_E360",        r"PrO-SA (MB, $N=16$, E360)",    PAL["prosa_mb_lt"]),
        ("mb_stride_N64_s1_E360",        r"PrO-SA (MB, $N=64$, E360)",    PAL["prosa_mb"]),
        ("stride_N1_s1_T100k_ckpt_T20k", r"PrO-SA ($N=1$, 20k)",          PAL["prosa_lt"]),
        ("stride_N1_s1_T100k",           r"PrO-SA ($N=1$, 100k)",         PAL["prosa_dark"]),
        ("mfld_N16_T20k",                r"MFLD ($N=16$, 20k)",           PAL["mfld"]),
        ("pp_joint_N16_T20k",            r"PP-MCMC (Joint, $N=16$, 20k)", PAL["pp_joint"]),
        ("pp_bip_N16_T20k",              r"PP-MCMC (Block, $N=16$, 20k)", PAL["pp_block"]),
        ("stride_N16_s1_T20k",           r"PrO-SA ($N=16$, 20k)",         PAL["prosa"]),
    ]
    rows_ml = []
    fig, ax = make_panel_fig(SIZE_2)
    y_pos = np.arange(len(keep_ml))[::-1]
    max_w = 0.0
    for yp, (sl, lab, col) in zip(y_pos, keep_ml):
        r = df_ml[df_ml["raw_slug"] == sl]
        if len(r) == 0:
            continue
        w_s = float(r["gpu_wall_mean_s"].iloc[0])
        max_w = max(max_w, w_s)
        ax.barh([yp], [w_s], height=0.66, color=col, edgecolor="white", lw=0.4, zorder=3)
        ax.text(w_s + 16, yp, f"{w_s:.0f}s", va="center", ha="left", fontsize=4.8)
        rows_ml.append(dict(slug=sl.replace("mb_stride", "prosa_mb").replace("stride", "prosa"), label=lab, gpu_wall_mean_s=w_s))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[1] for x in keep_ml], fontsize=4.7)
    ax.set_xlim(0, max_w * 1.18)
    ax.set_xlabel("Mean GPU wall-clock (s, RTX 4090, 10 seeds)")
    clean_ax(ax, ygrid=False, xgrid=True)
    save_panel(fig, "rt1d_movielens", pd.DataFrame(rows_ml))


def main() -> None:
    apply_final_style()
    build_fig3c_job4()
    bmr.build_ml1()
    bmr.build_ml2()
    bmr.build_ml3()
    bmr.build_ml4()
    bmr.build_ml5()
    build_ml6_job4()
    bmr.build_ml7()
    bmr.build_ml9()
    bmr.build_ml10()
    build_rt1d_job4()
    print(f"\nALL JOB 4 (lambda=n) PLOTS WRITTEN TO: {OUT_DIR}")


if __name__ == "__main__":
    main()
