#!/usr/bin/env python3
"""Generate MovieLens-1M held-out NLL vs. iteration with clearly visible shaded ±1 SE bands (5 seeds, lambda=n)."""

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
    DATA_ROOT,
    PAL,
    SIZE_3,
    apply_final_style,
    clean_ax,
    make_panel_fig,
    save_panel,
)


def _agg_curve(seeds_dict, slug: str, ramp_step: int | None = None):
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
        xs_l.append(st[m].astype(np.float64) / 1000.0)
        ys_l.append(np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m])
    X, Y = np.vstack(xs_l), np.vstack(ys_l)
    xm = np.mean(X, axis=0)
    ym = np.mean(Y, axis=0)
    yse = np.std(Y, axis=0, ddof=1) / math.sqrt(float(Y.shape[0]))
    ramp_x = float(xm[np.argmin(np.abs(steps_ref - ramp_step))]) if ramp_step is not None else None
    return xm, ym, yse, ramp_x


def main() -> None:
    apply_final_style()

    ml16 = json.loads((DATA_ROOT / "movielens/lam1_5seed_traces_N16.json").read_text())["seeds"]
    ml1 = json.loads((DATA_ROOT / "movielens/lam1_5seed_traces_N1.json").read_text())["seeds"]
    df_ml = pd.read_csv(DATA_ROOT / "movielens/lam1_5seed_per_seed.csv")
    b10 = df_ml[df_ml["raw_slug"] == "baseline_bayes_D10_flex"]["tail_nll"].to_numpy()
    b10_m = float(b10.mean())
    b10_se = float(b10.std(ddof=1) / math.sqrt(len(b10)))

    curves = [
        ("STRIDE ($N=16$)", *_agg_curve(ml16, "stride", ramp_step=2000), dict(color=PAL["stride"], ls="-", lw=1.20, zorder=6)),
        ("STRIDE ($N=1$)",  *_agg_curve(ml1,  "stride", ramp_step=2000), dict(color=PAL["stride"], ls="--", lw=1.05, zorder=7, star_end=True)),
        ("PP-MCMC ($N=16$)", *_agg_curve(ml16, "pp_bip"),                dict(color=PAL["pp_block"], ls="-.", lw=1.10, zorder=4)),
        ("MFLD ($N=16$)",    *_agg_curve(ml16, "mfld"),                  dict(color=PAL["mfld"], ls=":", lw=1.15, zorder=5)),
    ]

    fig, ax = make_panel_fig(SIZE_3)

    # Bayes D=10 reference with shaded ±1 SE
    ax.axhline(b10_m, color=PAL["bayes_2"], ls=":", lw=0.85, zorder=1, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhspan(b10_m - b10_se, b10_m + b10_se, color=PAL["bayes_2"], alpha=0.14, lw=0, zorder=0)

    rows = []
    for cname, xs, ym, yse, ramp_x, st in curves:
        ax.plot(xs, ym, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=cname)
        ax.fill_between(
            xs, ym - yse, ym + yse,
            color=st["color"], alpha=0.22, lw=0, zorder=st["zorder"] - 1,
        )
        if st.get("star_end", False):
            ax.scatter([xs[-1]], [ym[-1]], color=st["color"], marker="*", s=36, zorder=st["zorder"] + 2)
        if ramp_x is not None:
            ri = int(np.argmin(np.abs(xs - ramp_x)))
            if 1.158 <= ym[ri] <= 1.190:
                ax.plot([xs[ri]], [ym[ri]], marker="|", color=st["color"], ms=5.5, mew=1.2, zorder=st["zorder"] + 3)
        for xi, yi, ei in zip(xs, ym, yse):
            rows.append({
                "method": cname,
                "iteration": float(xi * 1000.0),
                "nll_mean": float(yi),
                "nll_se": float(ei),
            })

    ax.set_xlim(0.0, 20.8)
    ax.set_ylim(1.158, 1.190)
    ax.set_yticks([1.160, 1.165, 1.170, 1.175, 1.180, 1.185, 1.190])
    ax.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
    ax.set_ylabel("Held-out NLL (nats)")
    clean_ax(ax, ygrid=True, xgrid=False)
    ax.legend(
        loc="upper right",
        fontsize=4.3,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        handlelength=1.35,
        borderpad=0.22,
        labelspacing=0.18,
    )

    save_panel(fig, "fig3c_movielens_nll_iter_se", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
