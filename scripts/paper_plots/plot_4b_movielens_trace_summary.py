#!/usr/bin/env python3
"""Plot 4b — MovieLens-1M (Sec. 5.3, lambda=n): Online Trace + 5-Seed Summary (Option B2).

Reads exclusively from `results/paper_plots/movielens/`:
  - `lam1_5seed_per_seed.csv`
  - `lam1_5seed_traces_N16.json` & `lam1_5seed_traces_N1.json` (when >=2 seeds exist -> shaded ±1 SE!)
    falling back to `lam1_seed0_trace_N{1,4,16}.json`

Generates:
  - `figures/paper_plots/movielens/exp_movielens_trace_summary.{pdf,png}`
  - `figures/paper_plots/movielens/exp_movielens_trace_time.{pdf,png}`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

ML_DIR = DATA_ROOT / "movielens"


def _agg_ml_trace(
    seeds_dict: Dict[str, Any], slug: str, mode: str, *, allowed_seeds: List[str] | None = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    seed_xs, seed_ys = [], []
    keys = sorted(seeds_dict.keys(), key=lambda z: int(z))
    if allowed_seeds is not None:
        keys = [k for k in keys if k in allowed_seeds]
    common_steps = None
    for sk in keys:
        sols = seeds_dict[sk].get("solvers", {})
        if slug not in sols:
            continue
        pts = sols[slug]["trace"]
        steps = np.array([p["step"] for p in pts], dtype=np.int64)
        m = steps >= 100
        if mode == "iter":
            xs = np.array([p["step"] / 1000.0 for p in pts], dtype=np.float64)[m]
        elif mode == "iter_log":
            xs = np.array([float(p["step"]) for p in pts], dtype=np.float64)[m]
        else:
            xs = np.array([p["wall_s"] for p in pts], dtype=np.float64)[m]
        ys = np.array([p["tail_nll"] for p in pts], dtype=np.float64)[m]
        st_m = steps[m]
        if common_steps is None:
            common_steps = st_m
            seed_xs.append(xs)
            seed_ys.append(ys)
        elif len(st_m) == len(common_steps) and np.array_equal(st_m, common_steps):
            seed_xs.append(xs)
            seed_ys.append(ys)
    if not seed_ys:
        return None
    X, Y = np.vstack(seed_xs), np.vstack(seed_ys)
    n_s = Y.shape[0]
    y_se = np.std(Y, axis=0, ddof=1) / np.sqrt(n_s) if n_s >= 2 else np.zeros(Y.shape[1])
    return np.mean(X, axis=0), np.mean(Y, axis=0), y_se, n_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    df = pd.read_csv(ML_DIR / "lam1_5seed_per_seed.csv")

    # Prefer multi-seed trace files when >=2 complete N=16 seeds exist
    ms_n16_p = ML_DIR / "lam1_5seed_traces_N16.json"
    ms_n1_p = ML_DIR / "lam1_5seed_traces_N1.json"
    ms_n4_p = ML_DIR / "lam1_5seed_traces_N4.json"

    s16_seeds: Dict[str, Any] = {}
    s1_seeds: Dict[str, Any] = {}
    s4_seeds: Dict[str, Any] = {}

    if ms_n16_p.exists():
        s16_seeds = json.loads(ms_n16_p.read_text(encoding="utf-8")).get("seeds", {})
    elif (ML_DIR / "lam1_seed0_trace_N16.json").exists():
        s16_seeds = {"0": {"seed": 0, "solvers": json.loads((ML_DIR / "lam1_seed0_trace_N16.json").read_text())["solvers"]}}

    if ms_n1_p.exists():
        s1_seeds = json.loads(ms_n1_p.read_text(encoding="utf-8")).get("seeds", {})
    elif (ML_DIR / "lam1_seed0_trace_N1.json").exists():
        s1_seeds = {"0": {"seed": 0, "solvers": json.loads((ML_DIR / "lam1_seed0_trace_N1.json").read_text())["solvers"]}}

    if ms_n4_p.exists():
        s4_seeds = json.loads(ms_n4_p.read_text(encoding="utf-8")).get("seeds", {})
    elif (ML_DIR / "lam1_seed0_trace_N4.json").exists():
        s4_seeds = {"0": {"seed": 0, "solvers": json.loads((ML_DIR / "lam1_seed0_trace_N4.json").read_text())["solvers"]}}

    req16 = ("stride", "pp_bip", "pp_joint", "mfld")
    complete_16 = sorted([sk for sk, d in s16_seeds.items() if all(sl in d.get("solvers", {}) for sl in req16)], key=int)
    n_trace_seeds = max(1, len(complete_16))
    active_seed_ints = [int(k) for k in (complete_16 if n_trace_seeds >= 2 else ["0"])]

    # Bayes reference lines matched to the active seeds in Panel A
    df_act = df[df["seed"].isin(active_seed_ints)]
    def _ref_stats(slug: str) -> Tuple[float, float]:
        sub = df_act[df_act["raw_slug"] == slug]["tail_nll"].to_numpy(dtype=np.float64)
        if len(sub) == 0:
            return float("nan"), 0.0
        se = float(np.std(sub, ddof=1) / np.sqrt(len(sub))) if len(sub) >= 2 else 0.0
        return float(np.mean(sub)), se

    ref_b2f, ref_b2f_se = _ref_stats("baseline_bayes_D2_flex")
    ref_b10f, ref_b10f_se = _ref_stats("baseline_bayes_D10_flex")

    # Panel B: 5-seed summary table
    agg = df.groupby(["raw_slug", "method", "N"], as_index=False).agg(
        nll_mean=("tail_nll", "mean"),
        nll_sd=("tail_nll", "std"),
        nll_cnt=("tail_nll", "count"),
        cov80_mean=("cov80_all", "mean"),
        cov80_sd=("cov80_all", "std"),
        dl_mean=("dl_vs_stride16", "mean"),
        dl_sd=("dl_vs_stride16", "std"),
        wall_mean=("wall_seconds", "mean"),
    )
    agg["nll_se"] = agg["nll_sd"] / np.sqrt(np.maximum(agg["nll_cnt"], 1))

    # Build Panel A curve specs: always include N=16 (4 solvers) + STRIDE (N=1);
    # include N=4 traces if in single-seed view OR if N=4 also has >= n_trace_seeds complete seeds
    complete_4 = sorted([sk for sk, d in s4_seeds.items() if all(sl in d.get("solvers", {}) for sl in ("stride", "pp_bip", "mfld"))], key=int)
    show_n4_traces = (n_trace_seeds == 1) or (len(complete_4) >= n_trace_seeds)

    curve_specs: List[Tuple[str, Dict[str, Any], str, List[str] | None, Dict[str, Any]]] = [
        (f"{L['stride']} ($N=16$)", s16_seeds, "stride", complete_16 if n_trace_seeds >= 2 else ["0"], dict(color=PALETTE["stride"], ls="-", lw=1.50, zorder=7)),
        (f"{L['pp_block']} ($N=16$)", s16_seeds, "pp_bip", complete_16 if n_trace_seeds >= 2 else ["0"], dict(color=PALETTE["pp_mcmc"], ls="-", lw=1.20, zorder=5)),
        (f"{L['pp_joint']} ($N=16$)", s16_seeds, "pp_joint", complete_16 if n_trace_seeds >= 2 else ["0"], dict(color=PALETTE["pp_joint"], ls="-.", lw=1.05, zorder=4)),
        (f"{L['mfld']} ($N=16$)", s16_seeds, "mfld", complete_16 if n_trace_seeds >= 2 else ["0"], dict(color=PALETTE["mfld"], ls="-", lw=1.15, zorder=5)),
    ]
    if show_n4_traces:
        c4_keys = complete_4 if n_trace_seeds >= 2 else ["0"]
        curve_specs.extend([
            (f"{L['stride']} ($N=4$)", s4_seeds, "stride", c4_keys, dict(color=PALETTE["stride"], ls="--", lw=1.15, alpha=0.88, zorder=6)),
            (f"{L['pp_block']} ($N=4$)", s4_seeds, "pp_bip", c4_keys, dict(color=PALETTE["pp_mcmc"], ls="--", lw=0.95, alpha=0.78, zorder=3)),
            (f"{L['mfld']} ($N=4$)", s4_seeds, "mfld", c4_keys, dict(color=PALETTE["mfld"], ls="--", lw=0.95, alpha=0.78, zorder=3)),
        ])
    c1_keys = [k for k in (complete_16 if n_trace_seeds >= 2 else ["0"]) if k in s1_seeds]
    if c1_keys:
        curve_specs.append(
            (f"{L['stride']} ($N=1$)", s1_seeds, "stride", c1_keys, dict(color=PALETTE["stride_dark"], ls=":", lw=1.30, zorder=6))
        )

    for mode in ("iter", "iter_log", "time"):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FULL_WIDTH_W, 2.45),
            gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.30, left=0.075, right=0.985, top=0.88, bottom=0.17),
        )

        # ---- Panel A: Online held-out NLL trace ----
        ax_a.axhline(ref_b2f, color=PALETTE["bayes_flex"], ls="-.", lw=0.85, zorder=1, label=r"Bayes ($D=2$, learnt $\sigma_0$)")
        if ref_b2f_se > 0:
            ax_a.axhspan(ref_b2f - ref_b2f_se, ref_b2f + ref_b2f_se, color=PALETTE["bayes_flex"], alpha=0.08, lw=0, zorder=0)
        ax_a.axhline(ref_b10f, color=PALETTE["bayes_2"], ls=":", lw=1.0, zorder=1, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
        if ref_b10f_se > 0:
            ax_a.axhspan(ref_b10f - ref_b10f_se, ref_b10f + ref_b10f_se, color=PALETTE["bayes_2"], alpha=0.08, lw=0, zorder=0)

        max_x = 0.0
        for lab, sd_map, sl, akeys, st in curve_specs:
            res_t = _agg_ml_trace(sd_map, sl, mode, allowed_seeds=akeys)
            if res_t is None:
                continue
            xs, ys, yse, ns = res_t
            max_x = max(max_x, float(np.max(xs)))
            ax_a.plot(xs, ys, label=lab, **st)
            if ns >= 2:
                ax_a.fill_between(xs, ys - yse, ys + yse, color=st["color"], alpha=0.16, lw=0, zorder=st["zorder"] - 1)

        ax_a.set_ylim(1.155, 1.245)
        seed_tag = rf"$\lambda = n$, {n_trace_seeds} seeds, $\pm 1\,\mathrm{{SE}}$" if n_trace_seeds >= 2 else r"$\lambda = n$, seed 0"
        if mode == "iter":
            ax_a.set_xlim(0.0, 20.5)
            ax_a.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
            ax_a.set_title(rf"(a) Online NLL vs. iteration ({seed_tag})")
        elif mode == "iter_log":
            ax_a.set_xscale("log")
            ax_a.set_xlim(90.0, max(2.2e4, max_x * 1.10))
            ax_a.set_xlabel(r"Iteration $t$ (log scale)")
            ax_a.set_title(rf"(a) Online NLL vs. iteration ({seed_tag})")
        else:
            ax_a.set_xscale("log")
            ax_a.set_xlim(left=1.5, right=max(10.0, max_x * 1.15))
            ax_a.set_xlabel("GPU wall-clock time (s, log scale)")
            ax_a.set_title(rf"(a) Online NLL vs. wall-clock ({seed_tag})")
        ax_a.set_ylabel("Held-out NLL (nats)")
        style_axes(ax_a, ygrid=True, xgrid=(mode != "iter"))
        ax_a.legend(loc="upper right", fontsize=4.8, ncol=2 if show_n4_traces else 1, columnspacing=0.8, handlelength=1.45, borderpad=0.22, labelspacing=0.18)

        # ---- Panel B: 5-seed endpoint NLL vs N ----
        ref_specs_b = [
            ("baseline_bayes_D2_flex", r"Bayes ($D=2$, learnt $\sigma_0$)", PALETTE["bayes_flex"], "-."),
            ("baseline_bayes_D10_flex", r"Bayes ($D=10$, learnt $\sigma_0$)", PALETTE["bayes_2"], ":"),
        ]
        for rslug, rlab, rcol, rls in ref_specs_b:
            rrow = agg[agg["raw_slug"] == rslug]
            if len(rrow):
                ym = float(rrow["nll_mean"].iloc[0])
                yse_b = float(rrow["nll_se"].iloc[0])
                ax_b.axhline(ym, color=rcol, ls=rls, lw=0.95, zorder=1, label=rlab)
                ax_b.axhspan(ym - yse_b, ym + yse_b, color=rcol, alpha=0.10, lw=0, zorder=0)

        method_series = [
            ("STRIDE", f"{L['stride']}", [1, 4, 16], STYLES["stride"]),
            ("PP-MCMC (Block)", f"{L['pp_block']}", [4, 16], STYLES["pp_mcmc"]),
            ("PP-MCMC (Joint)", f"{L['pp_joint']}", [4, 16], STYLES["pp_joint"]),
            ("MFLD", f"{L['mfld']}", [4, 16], STYLES["mfld"]),
        ]
        x_pos_map = {1: 0.0, 4: 1.0, 16: 2.0}
        offsets = {"STRIDE": -0.09, "PP-MCMC (Block)": -0.03, "MFLD": 0.03, "PP-MCMC (Joint)": 0.09}

        for mkey, mlab, ns, st in method_series:
            xs, ys, es = [], [], []
            for n_val in ns:
                sub = agg[(agg["method"] == mkey) & (agg["N"] == n_val)]
                if len(sub) == 0:
                    continue
                xs.append(x_pos_map[n_val] + (0.0 if n_val == 1 else offsets[mkey]))
                ys.append(float(sub["nll_mean"].iloc[0]))
                es.append(float(sub["nll_se"].iloc[0]))
            if xs:
                ax_b.errorbar(
                    xs, ys, yerr=es,
                    color=st["color"], ls=st["ls"], marker=st["marker"],
                    lw=st["lw"], ms=st["ms"] + 0.5, capsize=2.0, elinewidth=0.85, zorder=st["zorder"],
                )
                ax_b.plot(
                    [], [], label=mlab,
                    color=st["color"], ls=st["ls"], marker=st["marker"],
                    lw=st["lw"], ms=st["ms"] + 0.2,
                )

        sub_s1 = agg[(agg["method"] == "STRIDE") & (agg["N"] == 1)]
        sub_s4 = agg[(agg["method"] == "STRIDE") & (agg["N"] == 4)]
        sub_p4 = agg[(agg["method"] == "PP-MCMC (Block)") & (agg["N"] == 4)]
        if len(sub_s4) and len(sub_p4):
            y_s4 = float(sub_s4["nll_mean"].iloc[0])
            y_p4 = float(sub_p4["nll_mean"].iloc[0])
            ax_b.annotate(
                r"$5/5$ seeds",
                xy=(x_pos_map[4] - 0.09, y_s4 - 0.0005),
                xytext=(x_pos_map[4] + 0.16, y_s4 - 0.0072),
                fontsize=5.1, color=PALETTE["stride"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["stride"], lw=0.65),
            )
            ax_b.text(
                x_pos_map[4] + 0.15, y_p4 + 0.0045,
                rf"$D_L\!\approx\!{float(sub_p4['dl_mean'].iloc[0]):.3f}$",
                fontsize=4.9, color=PALETTE["pp_mcmc"], ha="left",
            )
        if len(sub_s1):
            y_s1 = float(sub_s1["nll_mean"].iloc[0])
            dl_s1 = float(sub_s1["dl_mean"].iloc[0])
            ax_b.text(
                x_pos_map[1] + 0.08, y_s1 + 0.0032,
                rf"$D_L\!=\!{dl_s1:.3f}$",
                fontsize=4.9, color=PALETTE["stride"], ha="left",
            )

        ax_b.set_xticks([0.0, 1.0, 2.0])
        ax_b.set_xticklabels(["1\n(STRIDE only)", "4", "16"])
        ax_b.set_xlim(-0.35, 2.42)
        ax_b.set_ylim(1.152, 1.238)
        ax_b.set_xlabel(r"Number of particles $N$")
        ax_b.set_ylabel(r"5-seed held-out NLL (mean $\pm$ SE)")
        ax_b.set_title(r"(b) 5-seed endpoint NLL across $N$ ($\lambda = n$)")
        style_axes(ax_b, ygrid=True)
        ax_b.legend(loc="upper right", ncol=2, columnspacing=0.75, fontsize=4.7, handlelength=1.45, borderpad=0.30, labelspacing=0.25)

        if mode == "iter":
            stem = "exp_movielens_trace_summary"
        elif mode == "iter_log":
            stem = "exp_movielens_trace_summary_logx"
        else:
            stem = "exp_movielens_trace_time"
        pdf_p, png_p = save_figure(fig, stem)
        update_manifest("figures", stem, {
            "pdf": str(pdf_p.relative_to(ROOT)),
            "png": str(png_p.relative_to(ROOT)),
            "mode": mode,
            "n_trace_seeds": n_trace_seeds,
        })


if __name__ == "__main__":
    main()
