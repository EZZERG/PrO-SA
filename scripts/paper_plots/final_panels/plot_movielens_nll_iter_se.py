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

    ax.axhline(mb64_m, color=PAL["prosa_mb"], ls="--", lw=0.95, zorder=3, label=r"PrO-SA (MB, $N=64$)")
    ax.axhspan(mb64_m - mb64_e, mb64_m + mb64_e, color=PAL["prosa_mb"], alpha=0.14 if use_sd else 0.16, lw=0, zorder=2)

    rows = [
        {"method": "ref:Bayes (D=10, learnt sigma0)", "iteration": np.nan, "nll_mean": b10_m,  "nll_sd": b10_sd,  "nll_se": b10_se},
        {"method": "ref:PrO-SA (MB, N=64)",           "iteration": np.nan, "nll_mean": mb64_m, "nll_sd": mb64_sd, "nll_se": mb64_se},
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


if __name__ == "__main__":
    main()
