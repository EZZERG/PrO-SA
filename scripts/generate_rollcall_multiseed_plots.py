#!/usr/bin/env python3
"""Generate publication-grade 5-seed Rollcall Stage 1 (NLL, Scaling over N in {1, 8, 16},
Calibration & Coverage) plots using centralized STRIDE / PP-MCMC / MFLD / Bayes styling
from `pro_efp.plot_labels`.

Produces (under `reports/figures/rollcall_multiseed/`):
  1. `fig_{chamber}_5seed_nll_and_coverage.{png,pdf}`:
       - Panel A: 5-seed Held-Out Test NLL scaling across N in {1, 8, 16} (+ Bayes & DW-NOM refs)
       - Panel B: 5-seed Calibration Error (20-bin ECE & exact rPIT-ECE) at key operating points
       - Panel C: 5-seed Coverage (Exact PIT Cov80 & Poisson-Binomial Legislator Cov80 / Cov90)
  2. `fig_{chamber}_5seed_reliability_and_deltas.{png,pdf}`:
       - Panel A: 5-seed Mean 20-Bin Logit-Logit Reliability Curve (N=16 & STRIDE-NRPT vs Bayes)
       - Panel B: Per-Seed Paired ΔNLL vs IDEAL-1D across all N in {1, 8, 16} (5/5 consistency)
       - Panel C: Predictive Accuracy (NLL) vs Extreme Tail Safety (>5 nats) scaling N = 1 -> 8 -> 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.plot_labels import apply_pub_style, style_for


RESULTS_MS_ROOT = ROOT_DIR / "results/rollcall_multiseed"
FIG_DIR = ROOT_DIR / "reports/figures/rollcall_multiseed"


def _rollcall_style(slug: str) -> Tuple[str, str, str, str, str]:
    """Return (label, short_label, color, marker, linestyle) via `pro_efp.plot_labels`."""
    if slug == "ideal_1d":
        st = style_for("bayes")
        return ("IDEAL-1D (Bayes)", "IDEAL-1D", st.color, st.marker, st.linestyle)
    if slug == "ideal_2d":
        st = style_for("bayes_d10_flex")
        return ("IDEAL-2D (Bayes 2D)", "IDEAL-2D", st.color, st.marker, st.linestyle)
    if slug == "dw_nominate":
        st = style_for("temp_bayes")
        return ("DW-NOMINATE*", "DW-NOM*", st.color, st.marker, ":")
    if slug.startswith("stride_nrpt"):
        st = style_for("stride_nrpt")
        return ("STRIDE-NRPT (N=1)", "STRIDE-NRPT (N=1)", st.color, st.marker, st.linestyle)
    if slug.startswith("stride_N"):
        n_tag = slug.split("_")[1]
        st = style_for("stride")
        return (f"STRIDE ({n_tag})", f"STRIDE ({n_tag})", st.color, st.marker, st.linestyle)
    if slug.startswith("pp_block_N"):
        n_tag = slug.split("_")[2]
        st = style_for("pp_bip")
        return (f"PP-MCMC-Block ({n_tag})", f"PP-Block ({n_tag})", st.color, st.marker, st.linestyle)
    if slug.startswith("pp_joint_N"):
        n_tag = slug.split("_")[2]
        st = style_for("pp_joint")
        return (f"PP-MCMC-Joint ({n_tag})", f"PP-Joint ({n_tag})", st.color, st.marker, st.linestyle)
    if slug.startswith("mfld_N"):
        n_tag = slug.split("_")[1]
        st = style_for("mfld")
        return (f"MFLD ({n_tag})", f"MFLD ({n_tag})", st.color, st.marker, st.linestyle)
    st = style_for(slug)
    return (st.label, st.short_label, st.color, st.marker, st.linestyle)


def _available_ns(methods: Dict[str, Any]) -> List[int]:
    ns = sorted({int(m["N"]) for sl, m in methods.items() if sl.startswith("stride_N") and m["N"] is not None})
    return ns if ns else [1, 8]


def make_fig1_nll_and_coverage(agg: Dict[str, Any], chamber: str) -> Path:
    apply_pub_style(font_size=9.5)
    methods = agg["methods"]
    n_seeds = agg["n_seeds"]
    ns = _available_ns(methods)
    n_max = max(ns)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.5), dpi=220)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.24, left=0.055, right=0.985)

    st_b1 = style_for("bayes")
    st_b2 = style_for("bayes_d10_flex")
    st_dw = style_for("temp_bayes")

    # ---------------- Panel A: Held-Out Test NLL vs Particle Count N ----------------
    ax = axes[0]
    id1_m = methods["ideal_1d"]["cloud"]["nll"]["mean"]
    id2_m = methods["ideal_2d"]["cloud"]["nll"]["mean"]
    dw_m = methods["dw_nominate"]["cloud"]["nll"]["mean"]

    ax.axhline(id1_m, color=st_b1.color, ls=":", lw=1.6, zorder=2, label=f"IDEAL-1D ({id1_m:.4f})")
    ax.axhline(id2_m, color=st_b2.color, ls="--", lw=1.6, zorder=2, label=f"IDEAL-2D ({id2_m:.4f})")
    if chamber == "house":
        ax.axhline(dw_m, color=st_dw.color, ls="-.", lw=1.5, zorder=2, label=f"DW-NOMINATE* ({dw_m:.4f})")

    fam_specs = [
        ("stride", "stride", "STRIDE", 0.0),
        ("pp_block", "pp_bip", "PP-MCMC-Block", -0.045),
        ("pp_joint", "pp_joint", "PP-MCMC-Joint", 0.045),
        ("mfld", "mfld", "MFLD", 0.09),
    ]
    x_pos_map = {n: float(i) for i, n in enumerate(ns)}
    all_vals = [id1_m, id2_m]
    if chamber == "house":
        all_vals.append(dw_m)

    for prefix, skey, lbl, x_jit in fam_specs:
        st = style_for(skey)
        xs_f, ys_f, sds_f = [], [], []
        for n in ns:
            sl = f"{prefix}_N{n}_T20k"
            if sl not in methods:
                continue
            m = methods[sl]
            mu = m["cloud"]["nll"]["mean"]
            sd = m["cloud"]["nll"]["sd"]
            xs_f.append(x_pos_map[n] + x_jit)
            ys_f.append(mu)
            sds_f.append(sd)
            all_vals.extend([mu - sd, mu + sd])
        lw = 2.4 if prefix == "stride" else 1.8
        ms = 7.4 if prefix == "stride" else 6.4
        zo = 6 if prefix == "stride" else 4
        ax.errorbar(
            xs_f, ys_f, yerr=sds_f, color=st.color, marker=st.marker, ls=st.linestyle,
            lw=lw, ms=ms, capsize=3.2, alpha=0.95, zorder=zo, label=lbl,
        )

    if "stride_nrpt_N1_T30k" in methods:
        m = methods["stride_nrpt_N1_T30k"]
        st = style_for("stride_nrpt")
        mu, sd = m["cloud"]["nll"]["mean"], m["cloud"]["nll"]["sd"]
        ax.errorbar(
            [x_pos_map[1] - 0.10], [mu], yerr=[sd], fmt=st.marker, color=st.color,
            ms=8.2, capsize=3.2, lw=1.4, zorder=7, label="STRIDE-NRPT (N=1)",
        )
        all_vals.extend([mu - sd, mu + sd])

    pad = 0.0028 if chamber == "senate" else 0.0040
    ax.set_xlim(-0.35, len(ns) - 0.65)
    ax.set_ylim(min(all_vals) - pad, max(all_vals) + pad * 1.4)
    ax.set_xticks([x_pos_map[n] for n in ns])
    ax.set_xticklabels([f"N = {n}" for n in ns], fontsize=9.0)
    ax.set_xlabel("Particle Count N (T = 20k)")
    ax.set_ylabel("Held-Out Test NLL (nats, ↓ better)")
    ax.set_title(f"A. Held-Out Test NLL Scaling ({n_seeds} Splits)")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, ncol=1)

    # ---------------- Panel B: Calibration Error (20-bin ECE & Exact rPIT-ECE) ----------------
    ax = axes[1]
    cal_slugs = [
        s for s in (
            "stride_N1_T20k", "stride_nrpt_N1_T30k",
            "stride_N8_T20k",
            f"stride_N{n_max}_T20k",
            f"pp_block_N{n_max}_T20k", f"pp_joint_N{n_max}_T20k", f"mfld_N{n_max}_T20k",
        )
        if s in methods
    ]
    # Deduplicate if n_max == 8
    cal_slugs = list(dict.fromkeys(cal_slugs))
    b_xs = np.arange(len(cal_slugs), dtype=np.float64)

    id1_rpit = methods["ideal_1d"]["cloud"]["rpit_ece"]["mean"]
    id1_ece = methods["ideal_1d"]["cloud"]["ece_20"]["mean"]
    id2_ece = methods["ideal_2d"]["cloud"]["ece_20"]["mean"]

    w = 0.36
    max_ece = max(id1_ece, id2_ece)
    for x_i, sl in zip(b_xs, cal_slugs):
        m = methods[sl]
        _, _, col, _, _ = _rollcall_style(sl)
        e20 = m["cloud"]["ece_20"]["mean"]
        e20_sd = m["cloud"]["ece_20"]["sd"]
        rp = m["cloud"]["rpit_ece"]["mean"]
        rp_sd = m["cloud"]["rpit_ece"]["sd"]
        max_ece = max(max_ece, e20 + e20_sd)
        ax.bar(x_i - w / 2, e20, width=w, color=col, alpha=0.88, edgecolor="#222222", lw=0.6, zorder=3)
        ax.errorbar(x_i - w / 2, e20, yerr=e20_sd, color="#111111", capsize=2.0, lw=0.9, fmt="none", zorder=5)
        ax.bar(x_i + w / 2, rp, width=w, color=col, alpha=0.35, edgecolor=col, hatch="//", lw=0.8, zorder=3)
        ax.errorbar(x_i + w / 2, rp, yerr=rp_sd, color="#111111", capsize=2.0, lw=0.9, fmt="none", zorder=5)

    l1 = ax.axhline(id1_ece, color=st_b1.color, ls=":", lw=1.3)
    l2 = ax.axhline(id2_ece, color=st_b2.color, ls="--", lw=1.3)
    l3 = ax.axhline(id1_rpit, color=st_b1.color, ls="-.", lw=1.1, alpha=0.75)
    p_sol = Patch(facecolor="#777777", alpha=0.85, edgecolor="#222222", label="Solid: 20-Bin ECE")
    p_hat = Patch(facecolor="#D0D0D0", edgecolor="#555555", hatch="///", label="Hatched: Exact rPIT-ECE")

    ax.set_ylim(0.0, max_ece * 1.42)
    ax.set_xticks(b_xs)
    ax.set_xticklabels([_rollcall_style(s)[1] for s in cal_slugs], fontsize=7.7, rotation=28, ha="right")
    ax.set_ylabel("Calibration Error (↓ better)")
    ax.set_title(f"B. Calibration: 20-Bin ECE & rPIT-ECE (N=1 & N={n_max})")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(
        handles=[l1, l2, l3, p_sol, p_hat],
        labels=[
            f"IDEAL-1D ECE20 ({id1_ece:.4f})",
            f"IDEAL-2D ECE20 ({id2_ece:.4f})",
            f"IDEAL-1D rPIT ({id1_rpit:.4f})",
            "Solid: 20-Bin ECE",
            "Hatched: Exact rPIT-ECE",
        ],
        loc="upper right",
        fontsize=6.8,
        ncol=2,
    )

    # ---------------- Panel C: Predictive Interval Coverage (PIT-Cov80, Leg-Cov80, Leg-Cov90) ----------------
    ax = axes[2]
    cov_slugs = ["ideal_1d", "ideal_2d"] + cal_slugs
    c_xs = np.arange(len(cov_slugs), dtype=np.float64)

    ax.axhline(0.80, color="#222222", ls="--", lw=1.1, alpha=0.75)
    ax.axhline(0.90, color="#222222", ls="--", lw=1.1, alpha=0.75)

    for idx_i, sl in enumerate(cov_slugs):
        _, _, col, _, _ = _rollcall_style(sl)
        c = methods[sl]["cloud"]
        ax.errorbar(c_xs[idx_i] - 0.20, c["pit_cov80"]["mean"], yerr=c["pit_cov80"]["sd"], fmt="o", color=col,
                    ms=5.2, capsize=2.2, lw=1.0, zorder=5)
        ax.errorbar(c_xs[idx_i], c["leg_cov80"]["mean"], yerr=c["leg_cov80"]["sd"], fmt="s", color=col,
                    mfc="white", mec=col, mew=1.4, ms=5.4, capsize=2.2, lw=1.0, zorder=5)
        ax.errorbar(c_xs[idx_i] + 0.20, c["leg_cov90"]["mean"], yerr=c["leg_cov90"]["sd"], fmt="^", color=col,
                    ms=5.6, capsize=2.2, lw=1.0, zorder=5)

    ax.set_xticks(c_xs)
    ax.set_xticklabels([_rollcall_style(s)[1] for s in cov_slugs], fontsize=7.5, rotation=28, ha="right")
    ax.set_ylim(0.67, 0.96)
    ax.set_ylabel("Empirical Coverage (closer to 0.80 / 0.90)")
    ax.set_title("C. Exact PIT & Legislator-Total Coverage")
    ax.grid(axis="y", ls=":", alpha=0.35)
    h1 = ax.scatter([], [], marker="o", color="#333333", s=30, label="Vote Exact PIT Cov80")
    h2 = ax.scatter([], [], marker="s", facecolors="white", edgecolors="#333333", linewidths=1.3, s=32, label="Legislator PB Cov80")
    h3 = ax.scatter([], [], marker="^", color="#333333", s=34, label="Legislator PB Cov90")
    h4 = plt.Line2D([0], [0], color="#222222", ls="--", lw=1.1, label="Nominal 80% / 90%")
    ax.legend(handles=[h1, h2, h3, h4], loc="lower right", fontsize=7.1)

    fig.suptitle(
        f"{ch_title} Roll-Call Votes (λ = n, bpv = 1.0): {n_seeds}-Seed Stage 1 NLL Scaling (N ∈ {{1, 8, 16}}), Calibration & Coverage",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"fig_{chamber}_5seed_nll_and_coverage.png"
    out_pdf = FIG_DIR / f"fig_{chamber}_5seed_nll_and_coverage.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def make_fig2_reliability_and_deltas(agg: Dict[str, Any], chamber: str) -> Path:
    apply_pub_style(font_size=9.5)
    methods = agg["methods"]
    n_seeds = agg["n_seeds"]
    ns = _available_ns(methods)
    n_max = max(ns)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.9), dpi=220)
    fig.subplots_adjust(wspace=0.31, top=0.84, bottom=0.14, left=0.055, right=0.985)

    # ---------------- Panel A: 5-Seed Mean 20-Bin Logit-Logit Reliability Curve ----------------
    ax = axes[0]
    rel_slugs = [
        s for s in (
            "ideal_1d", "ideal_2d",
            f"stride_N{n_max}_T20k", "stride_nrpt_N1_T30k",
            f"pp_block_N{n_max}_T20k", f"pp_joint_N{n_max}_T20k", f"mfld_N{n_max}_T20k",
        )
        if s in methods
    ]
    all_x, all_y = [], []
    for sl in rel_slugs:
        m = methods[sl]
        lbl, _, col, mk, ls = _rollcall_style(sl)
        bins = m["cloud"]["bins_mean"]
        xs = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
        ys = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
        all_x.append(xs)
        all_y.append(ys)
        ece = m["cloud"]["ece_20"]["mean"]
        lw = 2.2 if "stride" in sl else 1.6
        zo = 6 if "stride" in sl else 4
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.2, lw=lw, alpha=0.92, zorder=zo,
                label=f"{lbl} ({ece:.4f})")

    lo = max(-8.0, min(float(np.min(np.concatenate(all_x))), float(np.min(np.concatenate(all_y)))) - 0.3)
    hi = min(8.0, max(float(np.max(np.concatenate(all_x))), float(np.max(np.concatenate(all_y)))) + 0.3)
    ax.plot([lo, hi], [lo, hi], color="#111111", ls="-", lw=1.1, alpha=0.55, zorder=1, label="Perfect calibration")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Mean Predicted Log-Odds $\mathrm{logit}(\bar{\pi}_b)$")
    ax.set_ylabel(r"Empirical Yea Log-Odds $\mathrm{logit}(\bar{y}_b)$")
    ax.set_title(f"A. 5-Seed 20-Bin Reliability Curve (N={n_max})")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.0)

    # ---------------- Panel B: Paired ΔNLL vs IDEAL-1D across All N in {1, 8, 16} ----------------
    ax = axes[1]
    delta_slugs = [
        s for s in (
            "ideal_2d",
            "stride_N1_T20k", "stride_nrpt_N1_T30k", "pp_block_N1_T20k", "pp_joint_N1_T20k", "mfld_N1_T20k",
            "stride_N8_T20k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k",
            "stride_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
        )
        if s in methods
    ]
    ys = np.arange(len(delta_slugs), dtype=np.float64)
    ax.axvline(0.0, color="#222222", ls=":", lw=1.2, zorder=1)
    for y_i, sl in zip(ys, delta_slugs):
        m = methods[sl]
        _, _, col, _, _ = _rollcall_style(sl)
        d_mu = m["cloud"]["delta_nll_vs_ideal1d"]["mean"]
        d_sd = m["cloud"]["delta_nll_vs_ideal1d"]["sd"]
        ax.barh(y_i, d_mu, height=0.66, color=col, alpha=0.82, edgecolor="#222222", lw=0.6, zorder=3)
        ax.errorbar(d_mu, y_i, xerr=d_sd, color="#111111", capsize=2.4, lw=0.95, fmt="none", zorder=5)
        per_d = np.array(m["per_seed_delta_nll"], dtype=np.float64)
        ax.scatter(per_d, y_i + np.linspace(-0.16, 0.16, len(per_d)), color="#FFFFFF", edgecolor="#111111", s=16, lw=0.65, zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([_rollcall_style(s)[1] for s in delta_slugs], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔNLL vs IDEAL-1D (negative = better)")
    ax.set_title(f"B. Paired ΔNLL vs IDEAL-1D (All N, {n_seeds} Splits)")
    ax.grid(axis="x", ls=":", alpha=0.35)

    # ---------------- Panel C: Tail Shocks (>5 nats) vs Held-Out NLL (Scaling Trajectories) ----------------
    ax = axes[2]
    # Bayes baselines
    for sl in ("ideal_1d", "ideal_2d"):
        m = methods[sl]
        lbl, _, col, mk, _ = _rollcall_style(sl)
        ax.errorbar(
            m["cloud"]["nll"]["mean"], m["cloud"]["n_gt_5_nats"]["mean"],
            xerr=m["cloud"]["nll"]["sd"], yerr=m["cloud"]["n_gt_5_nats"]["sd"],
            fmt=mk, color=col, ms=7.2, capsize=2.4, lw=1.1, alpha=0.92, zorder=4,
        )

    # Particle families: connect N=1 -> N=8 -> N=16 trajectories; hollow=N1, half/medium=N8, filled large=N16
    fam_specs = [
        ("stride", "stride", "STRIDE"),
        ("pp_block", "pp_bip", "PP-MCMC-Block"),
        ("pp_joint", "pp_joint", "PP-MCMC-Joint"),
        ("mfld", "mfld", "MFLD"),
    ]
    for prefix, skey, lbl in fam_specs:
        st = style_for(skey)
        tx, ty = [], []
        for n in ns:
            sl = f"{prefix}_N{n}_T20k"
            if sl not in methods:
                continue
            m = methods[sl]
            xv = m["cloud"]["nll"]["mean"]
            yv = m["cloud"]["n_gt_5_nats"]["mean"]
            tx.append(xv)
            ty.append(yv)
            if n == 1:
                mfc, ms, mew = "white", 6.2, 1.5
            elif n == 8:
                mfc, ms, mew = st.color, 5.6, 0.8
            else:
                mfc, ms, mew = st.color, 8.2, 1.2
            ax.errorbar(
                xv, yv,
                xerr=m["cloud"]["nll"]["sd"], yerr=m["cloud"]["n_gt_5_nats"]["sd"],
                fmt=st.marker, color=st.color, mfc=mfc, mec="#111111" if n == n_max else st.color,
                mew=mew, ms=ms, capsize=2.2, lw=1.0, alpha=0.92,
                zorder=6 if prefix == "stride" else 4,
            )
        ax.plot(tx, ty, color=st.color, ls=st.linestyle, lw=1.2, alpha=0.55, zorder=3)

    if "stride_nrpt_N1_T30k" in methods:
        m = methods["stride_nrpt_N1_T30k"]
        st = style_for("stride_nrpt")
        ax.errorbar(
            m["cloud"]["nll"]["mean"], m["cloud"]["n_gt_5_nats"]["mean"],
            xerr=m["cloud"]["nll"]["sd"], yerr=m["cloud"]["n_gt_5_nats"]["sd"],
            fmt=st.marker, color=st.color, ms=8.0, mec="#111111", mew=0.9,
            capsize=2.2, lw=1.1, alpha=0.95, zorder=7,
        )

    # Clean compact legend (method identity + N marker encoding)
    leg_h = []
    for sl in ("ideal_1d", "ideal_2d"):
        lbl, _, col, mk, _ = _rollcall_style(sl)
        leg_h.append(plt.Line2D([0], [0], marker=mk, color=col, ls="none", ms=6.4, label=lbl))
    for prefix, skey, lbl in fam_specs:
        st = style_for(skey)
        leg_h.append(plt.Line2D([0], [0], marker=st.marker, color=st.color, ls=st.linestyle, lw=1.3, ms=6.4, label=lbl))
    if "stride_nrpt_N1_T30k" in methods:
        st = style_for("stride_nrpt")
        leg_h.append(plt.Line2D([0], [0], marker=st.marker, color=st.color, ls="none", ms=6.8, label="STRIDE-NRPT (N=1)"))
    leg_h.append(plt.Line2D([0], [0], marker="o", color="#444444", mfc="white", mew=1.4, ls="none", ms=5.8, label="Hollow = N=1"))
    leg_h.append(plt.Line2D([0], [0], marker="o", color="#444444", mfc="#444444", ls="none", ms=5.4, label="Small = N=8"))
    leg_h.append(plt.Line2D([0], [0], marker="o", color="#444444", mfc="#444444", mec="#111111", mew=1.2, ls="none", ms=7.8, label=f"Large = N={n_max}"))

    ax.set_xlabel("Held-Out Test NLL (nats, ↓ better)")
    ax.set_ylabel("Mean Extreme Tail Shocks (>5 nats, ↓ safer)")
    ax.set_title("C. Accuracy vs Tail Safety (N = 1 → 8 → 16)")
    ax.grid(True, ls=":", alpha=0.35)
    leg_loc = "upper right" if chamber == "house" else "upper left"
    ax.legend(handles=leg_h, loc=leg_loc, fontsize=6.6, ncol=1)

    fig.suptitle(
        f"{ch_title} Roll-Call Votes: {n_seeds}-Seed Reliability, Paired Gains over Bayes, and Tail Safety",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"fig_{chamber}_5seed_reliability_and_deltas.png"
    out_pdf = FIG_DIR / f"fig_{chamber}_5seed_reliability_and_deltas.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    args = parser.parse_args()

    agg_p = RESULTS_MS_ROOT / f"{args.chamber}_bpv1p0/stage1_5seed_aggregate.json"
    if not agg_p.exists():
        raise FileNotFoundError(f"Missing aggregate JSON: {agg_p}")
    agg = json.loads(agg_p.read_text(encoding="utf-8"))

    p1 = make_fig1_nll_and_coverage(agg, args.chamber)
    p2 = make_fig2_reliability_and_deltas(agg, args.chamber)
    print(f"Saved figures:\n  {p1}\n  {p2}", flush=True)


if __name__ == "__main__":
    main()
