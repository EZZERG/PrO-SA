#!/usr/bin/env python3
"""Generate MovieLens-1M held-out NLL vs. iteration panels: both ±1 SE (`_se`) and ±1 SD (`_sd`).

Data source: `artifacts/job3_movielens/` (10 seeds, lambda = sqrt(n*p), un-thinned pred_stride=5 traces).
Includes:
  - Full-batch online traces (t in [0, 20k]) for PrO-SA (N=16), PrO-SA (N=1), PP-MCMC (N=16), MFLD (N=16)
  - Horizontal reference bands for Bayes (D=10, learnt sigma_0) and PrO-SA (MB, N=64)
  - Saves `fig3c_movielens_nll_iter_se` (±1 SE) and `fig3c_movielens_nll_iter_sd` (±1 SD highlighted)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.final_panels.common import (
    JOB3_DIR,
    PAL,
    SIZE_3,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)


def _agg_curve(seeds_dict, slug: str, ramp_step: int | None = None, max_step: int = 20000):
    xs_l, ys_l = [], []
    steps_ref = None
    for sk in sorted(seeds_dict.keys(), key=int):
        sols = seeds_dict[sk].get("solvers", {})
        if slug not in sols:
            continue
        pts = sols[slug]["trace"]
        st = np.array([p["step"] for p in pts], dtype=np.int64)
        m = (st >= 100) & (st <= max_step)
        if steps_ref is None:
            steps_ref = st[m]
        xs_l.append(st[m].astype(np.float64) / 1000.0)
        ys_l.append(np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m])
    X, Y = np.vstack(xs_l), np.vstack(ys_l)
    xm = np.mean(X, axis=0)
    ym = np.mean(Y, axis=0)
    ysd = np.std(Y, axis=0, ddof=1)
    yse = ysd / math.sqrt(float(Y.shape[0]))
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if ramp_step is not None else None
    return xm, ym, ysd, yse, ramp_x


def _render_variant(
    stem: str,
    use_sd: bool,
    curves,
    b10_m: float, b10_sd: float, b10_se: float,
    mb64_m: float, mb64_sd: float, mb64_se: float,
) -> None:
    fig, ax = make_panel_fig(SIZE_3)

    b10_e = b10_sd if use_sd else b10_se
    mb64_e = mb64_sd if use_sd else mb64_se

    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.95, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_e, b10_m + b10_e, color=PAL["bayes_2"], alpha=0.14 if use_sd else 0.16, lw=0, zorder=1)

    ax.axhline(mb64_m, color=PAL["prosa_mb"], ls="--", lw=0.95, zorder=3, label=r"PrO-SA (MB, $N=64$, final)")
    ax.axhspan(mb64_m - mb64_e, mb64_m + mb64_e, color=PAL["prosa_mb"], alpha=0.14 if use_sd else 0.16, lw=0, zorder=2)

    rows = [
        {"method": "ref:Bayes (D=10, learnt sigma0)", "iteration": np.nan, "nll_mean": b10_m,  "nll_sd": b10_sd,  "nll_se": b10_se},
        {"method": "ref:PrO-SA (MB, N=64, final)",    "iteration": np.nan, "nll_mean": mb64_m, "nll_sd": mb64_sd, "nll_se": mb64_se},
    ]

    ylim = (1.170, 1.196)
    band_alpha = 0.22 if use_sd else 0.24
    for cname, xs, ym, ysd, yse, ramp_x, st in curves:
        ye = ysd if use_sd else yse
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=cname)
        ax.fill_between(
            xs, ym - ye, ym + ye,
            color=st["color"], alpha=band_alpha, lw=0, zorder=st["zorder"] - 1,
        )
        if st.get("star_end", False):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim[0] <= ym[ri] <= ylim[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, sdi, sei in zip(xs, ym, ysd, yse):
            rows.append({
                "method": cname,
                "iteration": float(xi * 1000.0),
                "nll_mean": float(yi),
                "nll_sd": float(sdi),
                "nll_se": float(sei),
            })

    ax.set_xlim(0.0, 21.0)
    ax.set_ylim(*ylim)
    ax.set_yticks([1.170, 1.175, 1.180, 1.185, 1.190, 1.195])
    ax.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=False)
    ax.legend(
        loc="upper right",
        fontsize=3.85,
        frameon=True,
        framealpha=0.94,
        edgecolor="#cccccc",
        handlelength=1.25,
        borderpad=0.18,
        labelspacing=0.14,
    )

    save_panel(fig, stem, pd.DataFrame(rows))


def _agg_time_curve(seeds_dict, slug: str, ramp_step: int | None = None, *, is_mb: bool = False):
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
            m = st >= 100
            if steps_ref is None:
                steps_ref = st[m]
            xv = np.array([p["wall_s"] for p in pts], dtype=np.float64)[m]
            yv = np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m]
        xs_l.append(xv)
        ys_l.append(yv)
    X, Y = np.vstack(xs_l), np.vstack(ys_l)
    xm = np.mean(X, axis=0)
    ym = np.mean(Y, axis=0)
    ysd = np.std(Y, axis=0, ddof=1)
    yse = ysd / math.sqrt(float(Y.shape[0]))
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if (ramp_step is not None and steps_ref is not None) else None
    return xm, ym, ysd, yse, ramp_x


def _render_time_sd(ml_tr, df_ml) -> None:
    """Render zoomed MovieLens wall-clock panel with prominent ±1 SD bands + wide version with boosted SD bands."""
    def _stat(slug: str, col: str = "tail_nll"):
        v = df_ml[df_ml["raw_slug"] == slug][col].dropna().to_numpy(dtype=np.float64)
        return float(v.mean()), float(v.std(ddof=1))

    b2f_m, b2f_sd = _stat("baseline_bayes_D2_flex")
    b10_m, b10_sd = _stat("baseline_bayes_D10_flex")
    s16_m, s16_sd = _stat("stride_N16_s1_T20k")
    s16_w, _      = _stat("stride_N16_s1_T20k", "gpu_wall_seconds")
    s1_20_m, _    = _stat("stride_N1_s1_T100k_ckpt_T20k")
    s1_20_w, _    = _stat("stride_N1_s1_T100k_ckpt_T20k", "gpu_wall_seconds")
    mb64_m, _     = _stat("mb_stride_N64_s1_E360")
    mb64_w, _     = _stat("mb_stride_N64_s1_E360", "gpu_wall_seconds")
    mb16_m, _     = _stat("mb_stride_N16_s1_E360")
    mb16_w, _     = _stat("mb_stride_N16_s1_E360", "gpu_wall_seconds")
    pp_m, _       = _stat("pp_bip_N16_T20k")
    pp_w, _       = _stat("pp_bip_N16_T20k", "gpu_wall_seconds")
    mf_m, _       = _stat("mfld_N16_T20k")
    mf_w, _       = _stat("mfld_N16_T20k", "gpu_wall_seconds")

    c_s16  = _agg_time_curve(ml_tr, "stride_N16_s1_T20k", ramp_step=2000)
    c_s1   = _agg_time_curve(ml_tr, "stride_N1_s1_T100k", ramp_step=2000)
    c_mb64 = _agg_time_curve(ml_tr, "mb_stride_N64_s1_E360", is_mb=True)
    c_mb16 = _agg_time_curve(ml_tr, "mb_stride_N16_s1_E360", is_mb=True)
    c_pp   = _agg_time_curve(ml_tr, "pp_bip_N16_T20k")
    c_mf   = _agg_time_curve(ml_tr, "mfld_N16_T20k")

    # 1. Zoomed wall-clock ±1 SD panel (same clean y-zoom as fig3c_movielens_nll_iter_sd so ±1 SD is clearly visible)
    fig, ax = make_panel_fig(SIZE_3)
    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.95, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_sd, b10_m + b10_sd, color=PAL["bayes_2"], alpha=0.14, lw=0, zorder=1)
    rows = [{"method": "ref:Bayes (D=10, learnt sigma0)", "wall_s": np.nan, "nll_mean": b10_m, "nll_sd": b10_sd, "nll_se": b10_sd / math.sqrt(10.0)}]

    zoom_curves = [
        (r"PrO-SA ($N=16$)",     *c_s16,  dict(color=PAL["prosa"],    ls="-",  lw=1.15, zorder=6, star_end=False)),
        (r"PrO-SA ($N=1$)",      *c_s1,   dict(color=PAL["prosa"],    ls="--", lw=1.05, zorder=7, star_end=True)),
        (r"PrO-SA (MB, $N=64$)", *c_mb64, dict(color=PAL["prosa_mb"], ls="-",  lw=1.15, marker="d", ms=2.2, markevery=2, zorder=8)),
        (r"PP-MCMC ($N=16$)",    *c_pp,   dict(color=PAL["pp_block"], ls="-.", lw=1.05, zorder=4)),
        (r"MFLD ($N=16$)",       *c_mf,   dict(color=PAL["mfld"],     ls=":",  lw=1.10, zorder=5)),
    ]
    ylim_z = (1.170, 1.196)
    for cname, xs, ym, ysd, yse, ramp_x, st in zoom_curves:
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st.get("marker"), ms=st.get("ms", 2.2), markevery=st.get("markevery"),
                zorder=st["zorder"], label=cname)
        ax.fill_between(xs, ym - ysd, ym + ysd, color=st["color"], alpha=0.25, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end"):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim_z[0] <= ym[ri] <= ylim_z[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, sdi, sei in zip(xs, ym, ysd, yse):
            rows.append({"method": cname, "wall_s": float(xi), "nll_mean": float(yi), "nll_sd": float(sdi), "nll_se": float(sei)})

    for ex, ey, fc, ec, mk, sz, zo in [
        (s16_w,   s16_m,   PAL["prosa"],    "white",      "o", 17, 10),
        (s1_20_w, s1_20_m, "white",         PAL["prosa"], "*", 36, 10),
        (mb64_w,  mb64_m,  PAL["prosa_mb"], "white",      "d", 19, 11),
        (pp_w,    pp_m,    PAL["pp_block"], "white",      "^", 17, 10),
        (mf_w,    mf_m,    PAL["mfld"],     "white",      "s", 15, 10),
    ]:
        ax.scatter([ex], [ey], facecolor=fc, edgecolor=ec, marker=mk, s=sz, lw=0.6, zorder=zo)

    ax.set_xscale("log")
    ax.set_xlim(0.8, 1050.0)
    ax.set_ylim(*ylim_z)
    ax.set_yticks([1.170, 1.175, 1.180, 1.185, 1.190, 1.195])
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper right", fontsize=3.75, frameon=True, framealpha=0.94,
        edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.13,
    )
    save_panel(fig, "fig3c_movielens_nll_time_sd", pd.DataFrame(rows))

    # 2. Also refresh wide fig3c_movielens_nll_time with clearer ±1 SD shading (alpha=0.26)
    fig, ax = make_panel_fig(SIZE_3)
    ax.axhline(b2f_m, color=PAL["bayes_flex"], ls="-.", lw=0.85, zorder=2, label=r"Bayes ($D=2$, learnt $\sigma_0$)")
    ax.axhspan(b2f_m - b2f_sd, b2f_m + b2f_sd, color=PAL["bayes_flex"], alpha=0.14, lw=0, zorder=1)
    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.90, zorder=2, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_sd, b10_m + b10_sd, color=PAL["bayes_2"], alpha=0.16, lw=0, zorder=1)
    rows_w = [
        {"method": "ref:Bayes (D=2, learnt sigma0)",  "wall_s": np.nan, "nll_mean": b2f_m, "nll_sd": b2f_sd},
        {"method": "ref:Bayes (D=10, learnt sigma0)", "wall_s": np.nan, "nll_mean": b10_m, "nll_sd": b10_sd},
    ]
    wide_curves = [
        (r"PrO-SA ($N=16$)",     *c_s16,  dict(color=PAL["prosa"],       ls="-",  lw=1.20, zorder=6, star_end=False)),
        (r"PrO-SA ($N=1$)",      *c_s1,   dict(color=PAL["prosa"],       ls="--", lw=1.10, zorder=7, star_end=True)),
        (r"PrO-SA (MB, $N=64$)", *c_mb64, dict(color=PAL["prosa_mb"],    ls="-",  lw=1.15, marker="d", ms=2.2, markevery=3, zorder=8)),
        (r"PrO-SA (MB, $N=16$)", *c_mb16, dict(color=PAL["prosa_mb_lt"], ls="--", lw=1.00, zorder=5)),
        (r"PP-MCMC ($N=16$)",    *c_pp,   dict(color=PAL["pp_block"],    ls="-.", lw=1.10, zorder=4)),
        (r"MFLD ($N=16$)",       *c_mf,   dict(color=PAL["mfld"],        ls=":",  lw=1.15, zorder=5)),
    ]
    ylim_w = (1.170, 1.242)
    for cname, xs, ym, ysd, yse, ramp_x, st in wide_curves:
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st.get("marker"), ms=st.get("ms", 2.2), markevery=st.get("markevery"),
                zorder=st["zorder"], label=cname)
        ax.fill_between(xs, ym - ysd, ym + ysd, color=st["color"], alpha=0.26, lw=0, zorder=st["zorder"] - 1)
        if st.get("star_end"):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=38, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if ylim_w[0] <= ym[ri] <= ylim_w[1]:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, sdi in zip(xs, ym, ysd):
            rows_w.append({"method": cname, "wall_s": float(xi), "nll_mean": float(yi), "nll_sd": float(sdi)})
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
    ax.set_xlim(0.25, 1050.0)
    ax.set_ylim(*ylim_w)
    ax.set_xlabel("GPU wall-clock (s)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=True)
    ax.legend(
        loc="upper right", fontsize=3.25, frameon=True, framealpha=0.94,
        edgecolor="#cccccc", handlelength=1.25, borderpad=0.18, labelspacing=0.14,
    )
    save_panel(fig, "fig3c_movielens_nll_time", pd.DataFrame(rows_w))


def main() -> None:
    apply_final_style()

    ml_tr = json.loads((JOB3_DIR / "movielens_online_traces.json").read_text())["seeds"]
    df_ml = pd.read_csv(JOB3_DIR / "movielens_per_seed.csv")

    def _stat(slug: str):
        v = df_ml[df_ml["raw_slug"] == slug]["tail_nll"].dropna().to_numpy(dtype=np.float64)
        sd = float(v.std(ddof=1))
        return float(v.mean()), sd, sd / math.sqrt(len(v))

    b10_m, b10_sd, b10_se = _stat("baseline_bayes_D10_flex")
    mb64_m, mb64_sd, mb64_se = _stat("mb_stride_N64_s1_E360")

    c_s16 = _agg_curve(ml_tr, "stride_N16_s1_T20k", ramp_step=2000)
    c_s1  = _agg_curve(ml_tr, "stride_N1_s1_T100k", ramp_step=2000)
    c_pp  = _agg_curve(ml_tr, "pp_bip_N16_T20k")
    c_mf  = _agg_curve(ml_tr, "mfld_N16_T20k")

    curves = [
        (r"PrO-SA ($N=16$)",  *c_s16, dict(color=PAL["prosa"],    ls="-",  lw=1.25, zorder=6, star_end=False)),
        (r"PrO-SA ($N=1$)",   *c_s1,  dict(color=PAL["prosa"],    ls="--", lw=1.10, zorder=7, star_end=True)),
        (r"PP-MCMC ($N=16$)", *c_pp,  dict(color=PAL["pp_block"], ls="-.", lw=1.10, zorder=4, star_end=False)),
        (r"MFLD ($N=16$)",    *c_mf,  dict(color=PAL["mfld"],     ls=":",  lw=1.15, zorder=5, star_end=False)),
    ]

    _render_variant("fig3c_movielens_nll_iter_se", False, curves, b10_m, b10_sd, b10_se, mb64_m, mb64_sd, mb64_se)
    _render_variant("fig3c_movielens_nll_iter_sd", True,  curves, b10_m, b10_sd, b10_se, mb64_m, mb64_sd, mb64_se)
    _render_time_sd(ml_tr, df_ml)


if __name__ == "__main__":
    main()
