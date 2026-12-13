#!/usr/bin/env python3
"""Plot 6a — Theophylline (Sec. 5.1): Per-Subject LOSO NLL, Continuous HDR Coverage & One-Sided PIT.

Reads exclusively from `results/paper_plots/theoph/`:
  - `loso_per_subject.csv`
  - `loso_hdr_calibration.csv`
  - `loso_pit_values.npz` (and/or `loso_hdr_scores.npz`)

Saves: `figures/exp_theoph_pred_diagnostics.{pdf,png}`
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)

    df_s = pd.read_csv(DATA_ROOT / "theoph/loso_per_subject.csv")
    df_hdr = pd.read_csv(DATA_ROOT / "theoph/loso_hdr_calibration.csv")
    pit_npz = np.load(DATA_ROOT / "theoph/loso_pit_values.npz")
    hdr_npz = np.load(DATA_ROOT / "theoph/loso_hdr_scores.npz")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 2.30),
        gridspec_kw=dict(width_ratios=[1.20, 1.0, 1.0], wspace=0.33, left=0.115, right=0.985, top=0.87, bottom=0.18),
    )

    # ---- Panel A: Horizontal lollipop chart sorted by subject NLS k_a ----
    subj_meta = (
        df_s[["subject_id", "ka_nls"]]
        .drop_duplicates()
        .sort_values("ka_nls", ascending=True)
        .reset_index(drop=True)
    )
    y_pos = np.arange(len(subj_meta))
    sids = subj_meta["subject_id"].to_numpy()
    kas = subj_meta["ka_nls"].to_numpy()

    piv = df_s.pivot(index="subject_id", columns="method", values="nll_mean").loc[sids]

    for idx, ka in enumerate(kas):
        if ka > 3.0:
            ax_a.axhspan(idx - 0.42, idx + 0.42, color="#fdecea", alpha=0.85, zorder=0)

    for idx, sid in enumerate(sids):
        x_st = float(piv.loc[sid, "STRIDE (N=1)"])
        x_tb = float(piv.loc[sid, "PP-MCMC (N=1)"])
        ax_a.plot([x_st, x_tb], [idx, idx], color="#bbbbbb", lw=0.85, zorder=2)

    ax_a.scatter(piv["PP-MCMC (N=1)"], y_pos, color=PALETTE["bayes_1"], marker="^", s=16, zorder=4, label="Tempered Bayes")
    ax_a.scatter(piv["Exact Q*"], y_pos, color=PALETTE["exact"], marker="o", s=20, facecolors="none", linewidths=0.85, zorder=5, label=L["exact"])
    ax_a.scatter(piv["STRIDE (N=1)"], y_pos, color=PALETTE["stride"], marker="o", s=13, zorder=6, label=f"{L['stride']} ($N=1$)")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([f"S{int(s)} ($\\hat k_a={k:.1f}$)" for s, k in zip(sids, kas)], fontsize=5.1)
    ax_a.set_xlabel("Held-out LOSO NLL (nats/obs)")
    ax_a.set_title(r"(a) Per-subject LOSO NLL")
    style_axes(ax_a, ygrid=False, xgrid=True)
    ax_a.legend(loc="lower right", fontsize=4.8, handletextpad=0.25, borderpad=0.22, labelspacing=0.18)

    # ---- Panel B: Exact Continuous HDR Coverage across alpha in [0.1, 0.95] ----
    ax_b.plot([0.08, 0.98], [0.08, 0.98], color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)
    ax_b.axvline(0.90, color="#aaaaaa", ls="--", lw=0.55, zorder=1)

    hdr_specs = [
        ("Exact Q*", L["exact"] + " / " + L["stride"], dict(color=PALETTE["stride"], ls="-", marker="o", lw=1.30, ms=2.6, zorder=5)),
        ("Two-Stage Gaussian", "Two-stage Gauss.", dict(color=PALETTE["two_stage"], ls="-.", marker="d", lw=1.05, ms=2.5, zorder=4)),
        ("Tempered Bayes", "Tempered Bayes", dict(color=PALETTE["bayes_1"], ls="--", marker="^", lw=1.10, ms=2.6, zorder=3)),
    ]
    for key, lab, st in hdr_specs:
        sub = df_hdr[df_hdr["method"] == key].sort_values("alpha")
        idx80 = int(np.argmin(np.abs(sub["alpha"].to_numpy() - 0.80)))
        w80 = float(sub["hdr_width_mean"].iloc[idx80])
        ax_b.plot(
            sub["alpha"], sub["hdr_coverage"], label=f"{lab} ({w80:.1f} mg/L)",
            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
            ms=st["ms"], markevery=2, zorder=st["zorder"],
        )

    ax_b.set_xlim(0.08, 0.98)
    ax_b.set_ylim(0.05, 1.00)
    ax_b.set_xlabel(r"Nominal mass $\alpha$ (HDR)")
    ax_b.set_ylabel("Empirical HDR coverage")
    ax_b.set_title("(b) Continuous HDR coverage")
    style_axes(ax_b, ygrid=True, xgrid=True)
    ax_b.legend(loc="lower right", fontsize=4.5, handlelength=1.4, borderpad=0.22, labelspacing=0.16, title="Mean 80% HDR width", title_fontsize=4.5)

    # ---- Panel C: Full One-Sided PIT CDF Error F_hat(q) - q ----
    qs = np.linspace(0.05, 0.95, 19)
    ax_c.axhline(0.0, color=PALETTE["exact"], ls=":", lw=0.8, alpha=0.65, zorder=1)
    pit_specs = [
        ("Exact_Qstar", L["exact"], dict(color=PALETTE["exact"], ls="-", marker=None, lw=1.15, ms=0, zorder=5)),
        ("STRIDE_(N=1)", f"{L['stride']} ($N=1$)", dict(color=PALETTE["stride"], ls="--", marker="o", lw=1.15, ms=2.5, zorder=6)),
        ("Two-Stage_Gaussian", "Two-stage Gauss.", dict(color=PALETTE["two_stage"], ls="-.", marker="d", lw=1.0, ms=2.4, zorder=4)),
        ("PP-MCMC_(N=1)", "Tempered Bayes", dict(color=PALETTE["bayes_1"], ls="--", marker="^", lw=1.05, ms=2.5, zorder=3)),
    ]
    for k, lab, st in pit_specs:
        if k == "Two-Stage_Gaussian" and "U_Two-Stage_Gaussian" in hdr_npz:
            u = np.asarray(hdr_npz["U_Two-Stage_Gaussian"], dtype=np.float64)
        elif k in pit_npz:
            u = np.asarray(pit_npz[k], dtype=np.float64)
        else:
            continue
        emp = np.array([float(np.mean(u <= q)) for q in qs])
        ax_c.plot(
            qs, emp - qs, label=lab,
            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
            ms=st["ms"], markevery=3, zorder=st["zorder"],
        )

    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(-0.24, 0.24)
    ax_c.set_xlabel(r"Quantile $q$ (one-sided PIT)")
    ax_c.set_ylabel(r"PIT CDF error $\hat{F}_U(q) - q$")
    ax_c.set_title("(c) One-sided PIT uniformity")
    style_axes(ax_c, ygrid=True, xgrid=True)
    ax_c.legend(loc="upper right", fontsize=4.6, handlelength=1.4, borderpad=0.2, labelspacing=0.16)

    p = save_figure(fig, "exp_theoph_pred_diagnostics")
    update_manifest("figures", "plot_6a", {
        "pdf": str(p[0].relative_to(ROOT)),
        "png": str(p[1].relative_to(ROOT)),
        "data_per_subject": "results/paper_plots/theoph/loso_per_subject.csv",
        "data_hdr": "results/paper_plots/theoph/loso_hdr_calibration.csv",
        "data_pit": "results/paper_plots/theoph/loso_pit_values.npz",
    })


if __name__ == "__main__":
    main()
