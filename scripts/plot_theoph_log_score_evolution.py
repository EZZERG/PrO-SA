#!/usr/bin/env python3
"""Publication plots of Theophylline (log-score) 10-seed dense-checkpoint evolution
vs. outer iterates t (23 checkpoints from t=100 to t=20,000, linear x-axis, no vertical lines):

  1. fig_theoph_stride_DL_evolution.{png,pdf}
       1x2 (Tier 1 Bateman, Tier 2 MM-ODE): Dual Bregman Error D_L(z_t, z*) (log y-axis)
  2. fig_theoph_stride_NLL_evolution.{png,pdf}
       1x2 (Full 0->20k, Early Zoom 0->4k): 12-Fold Bateman LOSO Held-Out NLL (-lppd)

Both plots compare the exact same 5 curves (10 seeds, median & 25-75% IQR):
  - STRIDE-NRPT (EFP-NRPT-GHMC): N in {1, 4, 32}
  - PP-MCMC (2026-HMC-MEADS):    N = 4
  - MFLD (WGF, h = 2^-7):        N = 4

Reads strictly from cached dense checkpoint CSVs:
  - results/theoph_full_dense_checkpoints.csv
  - results/theoph_loso_dense_checkpoints.csv
  - results/theoph_loso_results.csv (exact Q* LOSO reference)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pro_efp.plot_labels import apply_pub_style, style_for

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures" / "theoph"


def _fmt_sci(v: float) -> str:
    exp = int(math.floor(math.log10(v)))
    mant = v / (10.0 ** exp)
    return f"{mant:.1f}e{exp}"


def _curve_specs():
    st_pp = style_for("pp_mcmc")
    st_mfld = style_for("mfld")
    return [
        (
            "EFP-NRPT-GHMC", 1, "STRIDE-NRPT ($N=1$)",
            dict(color="#56B4E9", marker="o", ls=":", lw=2.1, ms=5.2,
                 markeredgecolor="white", markeredgewidth=0.55, zorder=5),
        ),
        (
            "EFP-NRPT-GHMC", 4, "STRIDE-NRPT ($N=4$)",
            dict(color="#005AB5", marker="s", ls="-", lw=2.35, ms=5.2,
                 markeredgecolor="white", markeredgewidth=0.55, zorder=6),
        ),
        (
            "EFP-NRPT-GHMC", 32, "STRIDE-NRPT ($N=32$)",
            dict(color="#009E73", marker="P", ls="-", lw=2.45, ms=5.7,
                 markeredgecolor="white", markeredgewidth=0.55, zorder=7),
        ),
        (
            "2026-HMC-MEADS", 4, "PP-MCMC ($N=4$)",
            dict(color=st_pp.color, marker="^", ls="--", lw=2.05, ms=5.4,
                 markeredgecolor="white", markeredgewidth=0.55, zorder=4),
        ),
        (
            "WGF", 4, "MFLD ($N=4, h=2^{-7}$)",
            dict(color=st_mfld.color, marker="D", ls="-.", lw=1.95, ms=5.0,
                 markeredgecolor="white", markeredgewidth=0.55, zorder=3),
        ),
    ]


def _quantiles_series(
    df: pd.DataFrame, col: str, ckpts: list[int], *, scale_x: float = 1000.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, med, q25, q75 = [], [], [], []
    for t in ckpts:
        vals = df.loc[df["checkpoint"] == t, col].dropna().to_numpy(dtype=float)
        if vals.size > 0:
            xs.append(float(t) / scale_x)
            lo, md, hi = np.percentile(vals, [25.0, 50.0, 75.0])
            q25.append(lo)
            med.append(md)
            q75.append(hi)
    return np.array(xs), np.array(med), np.array(q25), np.array(q75)


def make_fig_dl_evolution() -> Path:
    """1x2 figure: Dual Bregman Error D_L(z_t, z*) vs. iterates (linear x, log y, no vertical lines)."""
    apply_pub_style(font_size=9.8)
    df_full = pd.read_csv(RESULTS_DIR / "theoph_full_dense_checkpoints.csv")
    ckpts = sorted(df_full["checkpoint"].unique().tolist())

    # Sparse marker indices so early dense points (100..1000) stay smooth and uncluttered
    marker_ckpts = {100, 1000, 2500, 5000, 10000, 14000, 20000}
    mark_idx = [i for i, c in enumerate(ckpts) if c in marker_ckpts]

    specs = _curve_specs()
    tiers = [
        ("bateman", "(a) Tier 1: Bateman (Analytical PK)"),
        ("mm_ode", "(b) Tier 2: Michaelis–Menten RK4 ODE"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.75), dpi=220, sharey=True)
    fig.subplots_adjust(top=0.755, bottom=0.14, left=0.078, right=0.985, wspace=0.09)

    for idx, (tier, title) in enumerate(tiers):
        ax = axes[idx]
        end_vals = {}

        for method, N, lbl, kw in specs:
            sub = df_full[
                (df_full["tier"] == tier)
                & (df_full["method"] == method)
                & (df_full["N"] == N)
                & (~df_full["failed"].fillna(False).astype(bool))
            ]
            xs, med, q25, q75 = _quantiles_series(sub, "V", ckpts)
            ax.plot(xs, med, markevery=mark_idx, label=lbl if idx == 0 else None, **kw)
            ax.fill_between(xs, q25, q75, color=kw["color"], alpha=0.13, lw=0, zorder=kw["zorder"] - 2)
            end_vals[(method, N)] = (med[-1], kw["color"])

        ax.set_yscale("log")
        ax.set_xlim(-0.3, 26.8)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
        ax.set_ylim(5.5e-7, 1.8e-1)

        ax.grid(True, which="major", alpha=0.26)
        ax.grid(True, which="minor", axis="y", alpha=0.11)
        ax.set_title(title, pad=8, fontsize=10.3)
        ax.set_xlabel("Outer Iteration $t$")
        if idx == 0:
            ax.set_ylabel(r"Dual Bregman Error $D_L(z_t, z^*)$ $\downarrow$")

        pp_v, pp_c = end_vals[("2026-HMC-MEADS", 4)]
        mf_v, mf_c = end_vals[("WGF", 4)]
        s1_v, s1_c = end_vals[("EFP-NRPT-GHMC", 1)]
        s4_v, s4_c = end_vals[("EFP-NRPT-GHMC", 4)]
        s32_v, s32_c = end_vals[("EFP-NRPT-GHMC", 32)]

        ordered_labels = [
            (pp_v, pp_v * 2.15, f"PP-MCMC (4): {_fmt_sci(pp_v)}", pp_c),
            (mf_v, mf_v * 0.48, f"MFLD (4): {_fmt_sci(mf_v)}", mf_c),
            (s1_v, s1_v, f"STRIDE (1): {_fmt_sci(s1_v)}", s1_c),
            (s4_v, s4_v, f"STRIDE (4): {_fmt_sci(s4_v)}", s4_c),
            (s32_v, s32_v, f"STRIDE (32): {_fmt_sci(s32_v)}", s32_c),
        ]
        for y_pt, y_txt, txt, col in ordered_labels:
            ax.annotate(
                txt,
                xy=(20.15, y_pt),
                xytext=(21.2, y_txt),
                fontsize=7.3,
                fontweight="bold",
                color=col,
                va="center",
                ha="left",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.85, relpos=(0.0, 0.5), shrinkA=2, shrinkB=1),
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.53, 0.905),
        ncol=5, frameon=True, fontsize=8.6, handlelength=2.2, columnspacing=1.2,
    )
    fig.suptitle(
        "Theophylline (Log Score, $d=120$, $\\lambda=\\sqrt{120}$): Dual Bregman Error $D_L(z_t, z^*)$ vs. Iterates (10 Seeds, 23 Checkpoints)",
        fontsize=10.9, fontweight="bold", y=0.978,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_theoph_stride_DL_evolution.png"
    out_pdf = FIGURES_DIR / "fig_theoph_stride_DL_evolution.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")
    return out_png


def make_fig_nll_evolution() -> Path:
    """1x2 figure: 12-Fold Bateman LOSO Held-Out NLL (-lppd) vs. iterates (linear x, no vertical lines)."""
    apply_pub_style(font_size=9.8)
    df_loso = pd.read_csv(RESULTS_DIR / "theoph_loso_dense_checkpoints.csv")
    df_ref = pd.read_csv(RESULTS_DIR / "theoph_loso_results.csv")
    qstar_nll = float(-df_ref[df_ref["method"] == "Q* (quad)"]["lppd"].mean())

    # Mean held-out NLL across the 12 LOSO folds per (method, N, seed, checkpoint)
    per_seed = (
        df_loso[~df_loso["failed"].fillna(False).astype(bool)]
        .groupby(["method", "N", "seed", "checkpoint"], as_index=False)["nll"]
        .mean()
    )
    ckpts_all = sorted(per_seed["checkpoint"].unique().tolist())
    ckpts_zoom = [c for c in ckpts_all if c <= 4000]

    mark_full = [i for i, c in enumerate(ckpts_all) if c in {100, 1000, 2500, 5000, 10000, 14000, 20000}]
    mark_zoom = [i for i, c in enumerate(ckpts_zoom) if c in {100, 300, 500, 1000, 1500, 2000, 3000, 4000}]

    specs = _curve_specs()

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.75), dpi=220, sharey=True)
    fig.subplots_adjust(top=0.755, bottom=0.14, left=0.078, right=0.985, wspace=0.09)

    panel_cfg = [
        (0, ckpts_all, mark_full, (-0.3, 26.8), [0, 5, 10, 15, 20], ["0", "5k", "10k", "15k", "20k"],
         "(a) 12-Fold LOSO Held-Out NLL (Full Horizon)"),
        (1, ckpts_zoom, mark_zoom, (-0.05, 4.25), [0, 1, 2, 3, 4], ["0", "1k", "2k", "3k", "4k"],
         "(b) Early Convergence Zoom ($t \\leq 4\\mathrm{k}$)"),
    ]

    for idx, ckpts, m_idx, xlim, xticks, xticklabels, title in panel_cfg:
        ax = axes[idx]
        end_vals = {}

        ax.axhline(
            qstar_nll, color="#1A1A1A", ls=":", lw=1.25, alpha=0.85,
            label=f"Exact $Q^*$ ({qstar_nll:.3f})" if idx == 0 else None, zorder=2,
        )

        for method, N, lbl, kw in specs:
            sub = per_seed[(per_seed["method"] == method) & (per_seed["N"] == N)]
            xs, med, q25, q75 = _quantiles_series(sub, "nll", ckpts)
            ax.plot(xs, med, markevery=m_idx, label=lbl if idx == 0 else None, **kw)
            ax.fill_between(xs, q25, q75, color=kw["color"], alpha=0.13, lw=0, zorder=kw["zorder"] - 2)
            end_vals[(method, N)] = (med[-1], kw["color"])

        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        ax.set_ylim(1.855, 2.165)

        ax.grid(True, alpha=0.26)
        ax.set_title(title, pad=8, fontsize=10.3)
        ax.set_xlabel("Outer Iteration $t$")
        if idx == 0:
            ax.set_ylabel(r"12-Fold Held-Out NLL ($-\mathrm{lppd}$) $\downarrow$")

            pp_v, pp_c = end_vals[("2026-HMC-MEADS", 4)]
            mf_v, mf_c = end_vals[("WGF", 4)]
            s1_v, s1_c = end_vals[("EFP-NRPT-GHMC", 1)]
            s4_v, s4_c = end_vals[("EFP-NRPT-GHMC", 4)]
            s32_v, s32_c = end_vals[("EFP-NRPT-GHMC", 32)]

            ordered_labels = [
                (pp_v, 1.995, f"PP-MCMC (4): {pp_v:.3f}", pp_c),
                (mf_v, 1.958, f"MFLD (4): {mf_v:.3f}", mf_c),
                (s1_v, 1.912, f"STRIDE (1): {s1_v:.3f}", s1_c),
                (s32_v, 1.886, f"STRIDE (32): {s32_v:.3f}", s32_c),
                (s4_v, 1.863, f"STRIDE (4): {s4_v:.3f}", s4_c),
            ]
            for y_pt, y_txt, txt, col in ordered_labels:
                ax.annotate(
                    txt,
                    xy=(20.15, y_pt),
                    xytext=(21.15, y_txt),
                    fontsize=7.3,
                    fontweight="bold",
                    color=col,
                    va="center",
                    ha="left",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.85, relpos=(0.0, 0.5), shrinkA=2, shrinkB=1),
                )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.905),
        ncol=6, frameon=True, fontsize=8.3, handlelength=2.1, columnspacing=1.05,
    )
    fig.suptitle(
        "Theophylline Bateman (Log Score): 12-Fold LOSO Held-Out NLL vs. Iterates (10 Seeds, Median & IQR, 23 Checkpoints)",
        fontsize=10.9, fontweight="bold", y=0.978,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_theoph_stride_NLL_evolution.png"
    out_pdf = FIGURES_DIR / "fig_theoph_stride_NLL_evolution.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")
    return out_png


def make_fig_dl_evolution_logx() -> Path:
    """1x2 figure: Dual Bregman Error D_L(z_t, z*) vs. iterates (log-log scale)."""
    apply_pub_style(font_size=9.8)
    df_full = pd.read_csv(RESULTS_DIR / "theoph_full_dense_checkpoints.csv")
    ckpts = sorted(df_full["checkpoint"].unique().tolist())

    marker_ckpts = {100, 300, 1000, 2500, 5000, 10000, 20000}
    mark_idx = [i for i, c in enumerate(ckpts) if c in marker_ckpts]

    specs = _curve_specs()
    tiers = [
        ("bateman", "(a) Tier 1: Bateman (Analytical PK)"),
        ("mm_ode", "(b) Tier 2: Michaelis–Menten RK4 ODE"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.55), dpi=220, sharey=True)
    fig.subplots_adjust(top=0.84, bottom=0.145, left=0.078, right=0.985, wspace=0.09)

    for idx, (tier, title) in enumerate(tiers):
        ax = axes[idx]
        end_vals = {}

        for method, N, lbl, kw in specs:
            sub = df_full[
                (df_full["tier"] == tier)
                & (df_full["method"] == method)
                & (df_full["N"] == N)
                & (~df_full["failed"].fillna(False).astype(bool))
            ]
            xs, med, q25, q75 = _quantiles_series(sub, "V", ckpts, scale_x=1.0)
            ax.plot(xs, med, markevery=mark_idx, label=lbl if idx == 0 else None, **kw)
            ax.fill_between(xs, q25, q75, color=kw["color"], alpha=0.13, lw=0, zorder=kw["zorder"] - 2)
            end_vals[(method, N)] = (med[-1], kw["color"])

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(85.0, 1.05e5)
        ax.set_xticks([100, 1000, 10000])
        ax.set_xticklabels([r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_ylim(5.5e-7, 1.8e-1)

        ax.grid(True, which="major", alpha=0.26)
        ax.grid(True, which="minor", axis="both", alpha=0.10)
        ax.set_title(title, pad=8, fontsize=10.3)
        ax.set_xlabel("Outer Iteration $t$ (log scale)")
        if idx == 0:
            ax.set_ylabel(r"Dual Bregman Error $D_L(z_t, z^*)$ $\downarrow$")
            ax.legend(
                loc="lower left",
                frameon=True,
                framealpha=0.94,
                fontsize=8.2,
                handlelength=2.1,
                borderpad=0.35,
                labelspacing=0.28,
            )

        pp_v, pp_c = end_vals[("2026-HMC-MEADS", 4)]
        mf_v, mf_c = end_vals[("WGF", 4)]
        s1_v, s1_c = end_vals[("EFP-NRPT-GHMC", 1)]
        s4_v, s4_c = end_vals[("EFP-NRPT-GHMC", 4)]
        s32_v, s32_c = end_vals[("EFP-NRPT-GHMC", 32)]

        ordered_labels = [
            (pp_v, pp_v * 2.15, f"PP-MCMC (4): {_fmt_sci(pp_v)}", pp_c),
            (mf_v, mf_v * 0.48, f"MFLD (4): {_fmt_sci(mf_v)}", mf_c),
            (s1_v, s1_v, f"STRIDE (1): {_fmt_sci(s1_v)}", s1_c),
            (s4_v, s4_v, f"STRIDE (4): {_fmt_sci(s4_v)}", s4_c),
            (s32_v, s32_v, f"STRIDE (32): {_fmt_sci(s32_v)}", s32_c),
        ]
        for y_pt, y_txt, txt, col in ordered_labels:
            ax.annotate(
                txt,
                xy=(20_800.0, y_pt),
                xytext=(24_800.0, y_txt),
                fontsize=7.3,
                fontweight="bold",
                color=col,
                va="center",
                ha="left",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.85, relpos=(0.0, 0.5), shrinkA=2, shrinkB=1),
            )

    fig.suptitle(
        "Theophylline (Log Score, $d=120$, $\\lambda=\\sqrt{120}$): Dual Bregman Error $D_L(z_t, z^*)$ vs. Iterates (Log Scale, 10 Seeds)",
        fontsize=10.8, fontweight="bold", y=0.965,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_theoph_stride_DL_evolution_logx.png"
    out_pdf = FIGURES_DIR / "fig_theoph_stride_DL_evolution_logx.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")
    return out_png


def make_fig_nll_evolution_logx() -> Path:
    """Single-panel figure: 12-Fold Bateman LOSO Held-Out NLL (-lppd) vs. iterates (log x-axis)."""
    apply_pub_style(font_size=9.8)
    df_loso = pd.read_csv(RESULTS_DIR / "theoph_loso_dense_checkpoints.csv")
    df_ref = pd.read_csv(RESULTS_DIR / "theoph_loso_results.csv")
    qstar_nll = float(-df_ref[df_ref["method"] == "Q* (quad)"]["lppd"].mean())

    per_seed = (
        df_loso[~df_loso["failed"].fillna(False).astype(bool)]
        .groupby(["method", "N", "seed", "checkpoint"], as_index=False)["nll"]
        .mean()
    )
    ckpts_all = sorted(per_seed["checkpoint"].unique().tolist())
    mark_idx = [i for i, c in enumerate(ckpts_all) if c in {100, 300, 1000, 2500, 5000, 10000, 20000}]
    specs = _curve_specs()

    fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.45), dpi=220)
    fig.subplots_adjust(top=0.88, bottom=0.145, left=0.115, right=0.975)

    end_vals = {}
    ax.axhline(
        qstar_nll, color="#1A1A1A", ls=":", lw=1.25, alpha=0.85,
        label=f"Exact $Q^*$ ({qstar_nll:.3f})", zorder=2,
    )
    for method, N, lbl, kw in specs:
        sub = per_seed[(per_seed["method"] == method) & (per_seed["N"] == N)]
        xs, med, q25, q75 = _quantiles_series(sub, "nll", ckpts_all, scale_x=1.0)
        ax.plot(xs, med, markevery=mark_idx, label=lbl, **kw)
        ax.fill_between(xs, q25, q75, color=kw["color"], alpha=0.13, lw=0, zorder=kw["zorder"] - 2)
        end_vals[(method, N)] = (med[-1], kw["color"])

    ax.set_xscale("log")
    ax.set_xlim(85.0, 9.5e4)
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels([r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_ylim(1.855, 2.165)

    ax.grid(True, which="major", alpha=0.26)
    ax.grid(True, which="minor", axis="x", alpha=0.10)
    ax.set_xlabel("Outer Iteration $t$ (log scale)")
    ax.set_ylabel(r"12-Fold Held-Out NLL ($-\mathrm{lppd}$) $\downarrow$")
    ax.set_title(
        "Theophylline Bateman (Log Score): 12-Fold LOSO Held-Out NLL vs. Iterates (Log Scale)",
        pad=10, fontsize=10.3, fontweight="bold",
    )

    pp_v, pp_c = end_vals[("2026-HMC-MEADS", 4)]
    mf_v, mf_c = end_vals[("WGF", 4)]
    s1_v, s1_c = end_vals[("EFP-NRPT-GHMC", 1)]
    s4_v, s4_c = end_vals[("EFP-NRPT-GHMC", 4)]
    s32_v, s32_c = end_vals[("EFP-NRPT-GHMC", 32)]

    ordered_labels = [
        (pp_v, 1.995, f"PP-MCMC (4): {pp_v:.3f}", pp_c),
        (mf_v, 1.958, f"MFLD (4): {mf_v:.3f}", mf_c),
        (s1_v, 1.912, f"STRIDE (1): {s1_v:.3f}", s1_c),
        (s32_v, 1.886, f"STRIDE (32): {s32_v:.3f}", s32_c),
        (s4_v, 1.863, f"STRIDE (4): {s4_v:.3f}", s4_c),
    ]
    for y_pt, y_txt, txt, col in ordered_labels:
        ax.annotate(
            txt,
            xy=(20_800.0, y_pt),
            xytext=(24_800.0, y_txt),
            fontsize=7.5,
            fontweight="bold",
            color=col,
            va="center",
            ha="left",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, relpos=(0.0, 0.5), shrinkA=2, shrinkB=1),
        )

    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=7.9,
        handlelength=1.9,
        columnspacing=0.9,
        borderpad=0.30,
        labelspacing=0.25,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_theoph_stride_NLL_evolution_logx.png"
    out_pdf = FIGURES_DIR / "fig_theoph_stride_NLL_evolution_logx.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")
    return out_png


def main() -> None:
    make_fig_dl_evolution()
    make_fig_nll_evolution()
    make_fig_dl_evolution_logx()
    make_fig_nll_evolution_logx()


if __name__ == "__main__":
    main()
