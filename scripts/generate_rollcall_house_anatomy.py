#!/usr/bin/env python3
"""Generate 4-panel visual deep-dives into WHAT PrO-EFP predicts vs IDEAL-1D/2D (Senate & House)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_ndtr

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.data import load_rollcall_dataset


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def _load_members(csv_path: Path):
    members = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ic = int(row["icpsr"])
            raw_nm = row.get("bioname", "?")
            last = raw_nm.split(",")[0].title()
            for fix_old, fix_new in [("Mccain", "McCain"), ("Defazio", "DeFazio"), ("Chenoweth-Hage", "Chenoweth")]:
                if last == fix_old:
                    last = fix_new
            members[ic] = (last, raw_nm, int(row.get("party_code", 0)), row.get("state_abbrev", "?"))
    return members


def generate_house_anatomy() -> None:
    ds = load_rollcall_dataset(chamber="house", seed=0)
    h_root = RESULTS_ROOT / "house_bpv1p0"
    i1 = run_or_load_pscl_ideal(ds, h_root / "pscl_ideal_1d", d=1, bpv=1.0)
    i2 = run_or_load_pscl_ideal(ds, h_root / "pscl_ideal_2d", d=2, bpv=1.0)
    pro8 = np.load(h_root / "phase3_house_efp/hmc_adapted_N8_T20k_r1.npz")
    pro64 = np.load(h_root / "phase3_house_efp/ghmc_meads_N64_T20k_r2.npz")
    qz = np.load(h_root / "phase3_house_efp/hmc_adapted_N8_T20k_r1_cert_nrpt.npz")
    members = _load_members(Path("/home/dev/pro_efp/data/rollcall/H106_members.csv"))

    x1 = np.mean(i1["x_draws"], axis=0).ravel()
    parties = np.array([members.get(int(ic), ("?", "?", 0, "?"))[2] for ic in ds.icpsr_ids])
    if x1[parties == 200].mean() < 0:
        x1 = -x1

    y = ds.test_y
    p1 = i1["pi_hat_test"]
    p2 = i2["pi_hat_test"]
    pp8 = pro8["bank_pi_hat_test"]
    pp64 = pro64["bank_pi_hat_test"]
    nll1 = -i1["log_p_true_test"]
    nll2 = -i2["log_p_true_test"]
    nll8 = -pro8["bank_log_p_true_test"]
    nll64 = -pro64["bank_log_p_true_test"]
    nllq = -qz["log_p_true_test"]
    diff = nll1 - nll8

    # Align 64 particles to x1
    fb = pro64["final_bank"]
    xp = fb[:, : ds.I].copy()
    bp = fb[:, ds.I : ds.I + ds.J].copy()
    ap = fb[:, ds.I + ds.J :].copy()
    for k in range(xp.shape[0]):
        if np.corrcoef(xp[k], x1)[0, 1] < 0:
            xp[k] = -xp[k]
            bp[k] = -bp[k]

    s_te = np.where(y == 1, 1.0, -1.0)
    m_part0 = xp[0, ds.test_i] * bp[0, ds.test_j] - ap[0, ds.test_j]
    nll_single = -log_ndtr(s_te * m_part0)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.2), dpi=200)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: Vote-by-vote P(Yea): PrO-N8 vs IDEAL-1D (subsample background for crispness)
    # =========================================================================
    r1 = (p1 >= 0.5) == (y == 1)
    rp = (pp8 >= 0.5) == (y == 1)
    flip_win = (~r1) & rp
    flip_loss = r1 & (~rp)
    rng = np.random.default_rng(7)
    base_idx = np.where((~flip_win) & (~flip_loss))[0]
    sub_idx = rng.choice(base_idx, size=min(18_000, len(base_idx)), replace=False)
    yea_s = sub_idx[y[sub_idx] == 1]
    nay_s = sub_idx[y[sub_idx] == 0]

    axA.scatter(p1[yea_s], pp8[yea_s], s=4.5, alpha=0.18, color="#1976d2", edgecolors="none", label="True Yea (agree, subsampled)", zorder=2)
    axA.scatter(p1[nay_s], pp8[nay_s], s=4.5, alpha=0.18, color="#d32f2f", edgecolors="none", label="True Nay (agree, subsampled)", zorder=2)
    # Also draw the exact N=8 streak dots clearly so the artifact is 100% visible
    str_mask = (p1 < 0.05) & (pp8 > 0.10) & (pp8 < 0.16)
    axA.scatter(p1[str_mask], pp8[str_mask], s=9, alpha=0.55, color="#c62828", edgecolors="none", zorder=3)

    axA.scatter(p1[flip_win], pp8[flip_win], s=14, alpha=0.72, color="#2e7d32", marker="*", edgecolor="black", lw=0.2,
                label=f"PrO flips 1D wrong → right (n={int(flip_win.sum())})", zorder=5)
    axA.scatter(p1[flip_loss], pp8[flip_loss], s=10, alpha=0.55, color="#ff9800", marker="x", lw=0.8,
                label=f"PrO flips 1D right → wrong (n={int(flip_loss.sum())})", zorder=4)
    axA.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--", alpha=0.6, zorder=3)
    axA.axvline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)
    axA.axhline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)

    corr_s8 = float(np.corrcoef(pp8 - p1, p2 - p1)[0, 1])
    box_txt = (
        f"Total gain: +0.0371 nats (88.79% vs 87.55% acc)\n"
        f"• +56.6% sharper consensus (both right)\n"
        f"• +26.9% hedging surprises (both wrong)\n"
        f"• +16.5% net flips (+897 vs +743 for IDEAL-2D)\n"
        f"• Corr(PrO−1D, 2D−1D) = +{corr_s8:.2f} (N=64: +0.59)"
    )
    axA.text(0.025, 0.975, box_txt, transform=axA.transAxes, fontsize=7.5, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7", edgecolor="#fbc02d", lw=0.9), zorder=6)
    axA.annotate(
        "Same N=8 artifact:\n1/8 = 12.5% floor (255 votes;\nKucinich, DeFazio, Schaffer)\n→ shrinks 3.1× at N=64!",
        xy=(0.025, 0.125), xytext=(0.06, 0.36),
        fontsize=7.2, color="#b71c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffebee", edgecolor="#c62828", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.0),
        zorder=7,
    )

    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)
    axA.set_xlabel(r"IDEAL-1D predicted $P(\mathrm{Yea})$", fontsize=9.8)
    axA.set_ylabel(r"PrO-EFP (N=8) cloud predicted $P(\mathrm{Yea})$", fontsize=9.8)
    axA.set_title("A. Vote-by-Vote Predictions (72,637 Held-Out House Votes)", fontsize=10.5, pad=8)
    axA.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.93)
    axA.grid(True, ls=":", alpha=0.35)

    # =========================================================================
    # Panel B: Per-Representative Gain across all 439 House Members
    # =========================================================================
    leg_g = np.zeros(ds.I)
    leg_n = np.zeros(ds.I)
    for k in range(ds.n_test):
        leg_g[ds.test_i[k]] += diff[k]
        leg_n[ds.test_i[k]] += 1
    leg_m = leg_g / np.maximum(leg_n, 1)

    p_cols = np.where(parties == 100, "#1565c0", np.where(parties == 200, "#c62828", "#2e7d32"))
    axB.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.7, zorder=2)
    axB.scatter(x1, leg_m, c=p_cols, s=26, alpha=0.72, edgecolor="white", lw=0.4, zorder=4)

    n_dem_w = int(((leg_m > 0) & (parties == 100)).sum())
    n_dem = int((parties == 100).sum())
    n_rep_w = int(((leg_m > 0) & (parties == 200)).sum())
    n_rep = int((parties == 200).sum())
    n_ind = int((parties != 100) & (parties != 200)).sum() if False else int(((parties != 100) & (parties != 200)).sum())
    n_ind_w = int(((leg_m > 0) & (parties != 100) & (parties != 200)).sum())
    axB.scatter([], [], c="#1565c0", s=34, label=f"Democrats (wins: {n_dem_w}/{n_dem})")
    axB.scatter([], [], c="#c62828", s=34, label=f"Republicans (wins: {n_rep_w}/{n_rep})")
    if n_ind > 0:
        axB.scatter([], [], c="#2e7d32", s=34, label=f"Independents (wins: {n_ind_w}/{n_ind})")

    order = np.argsort(leg_m)[::-1]
    label_offsets = {
        "Paul": (-12, 2, "right"),
        "Schaffer": (12, 16, "left"),
        "Goode": (-12, 4, "right"),
        "Coburn": (12, 2, "left"),
        "Sanford": (-14, -14, "right"),
        "Sensenbrenner": (12, -16, "left"),
        "Kucinich": (-10, 6, "right"),
        "Johnson": (-12, -8, "right"),
        "Stump": (-12, 10, "right"),
    }
    labeled = set()
    for i in list(order[:7]) + list(order[-2:]):
        last, _, pc, st = members.get(int(ds.icpsr_ids[i]), ("?", "?", 0, "?"))
        if last in labeled:
            continue
        labeled.add(last)
        pty = "D" if pc == 100 else ("R" if pc == 200 else "I")
        dx, dy, ha = label_offsets.get(last, (8, 6, "left"))
        col_t = "#1565c0" if pc == 100 else ("#b71c1c" if pc == 200 else "#1b5e20")
        axB.annotate(
            f"{last} ({pty}-{st})\n{leg_m[i]:+.3f}",
            xy=(x1[i], leg_m[i]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold" if leg_m[i] > 0.16 else "normal",
            color=col_t, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, alpha=0.65),
            zorder=6,
        )

    axB.set_xlim(-3.2, 3.6)
    axB.set_ylim(-0.08, 0.385)
    axB.set_xlabel(r"IDEAL-1D posterior mean ideal point $x_i$ (Dem $\leftarrow$ 0 $\rightarrow$ Rep)", fontsize=9.8)
    axB.set_ylabel(r"Mean NLL gain: $\mathrm{NLL}_{\mathrm{1D}} - \mathrm{NLL}_{\mathrm{PrO}}$ (nats)", fontsize=9.8)
    axB.set_title(f"B. Per-Member Gain: PrO Beats IDEAL-1D on {int((leg_m>0).sum())}/{ds.I} (95.2%) House Members", fontsize=10.1, pad=8)
    axB.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)
    axB.grid(True, ls=":", alpha=0.4)

    # =========================================================================
    # Panel C: Inside the 64-Particle House PrO Cloud (12 Iconic Representatives)
    # =========================================================================
    wanted = [
        ("Pelosi", "CA"), ("Sanders", "VT"), ("Kucinich", "OH"), ("DeFazio", "OR"),
        ("Hall", "TX"), ("Goode", "VA"), ("Morella", "MD"), ("Ramstad", "MN"),
        ("Paul", "TX"), ("Sanford", "SC"), ("Coburn", "OK"), ("Johnson", "TX"),
    ]
    sel_idx = []
    for wl, wst in wanted:
        matches = [
            i for i in range(ds.I)
            if members.get(int(ds.icpsr_ids[i]), ("", "", 0, ""))[0] == wl
            and members.get(int(ds.icpsr_ids[i]), ("", "", 0, ""))[3] == wst
        ]
        if matches:
            # Disambiguate Johnson (TX): Sam Johnson (R-TX, x1 > 2) vs Eddie Bernice Johnson (D-TX)
            if wl == "Johnson":
                matches = [m for m in matches if parties[m] == 200] or matches
            if wl == "Hall":
                matches = [m for m in matches if parties[m] == 100] or matches
            sel_idx.append(matches[0])

    rng_c = np.random.default_rng(99)
    y_pos = np.arange(len(sel_idx))
    ylabels = []
    for row_i, mem_i in enumerate(sel_idx):
        last, _, pc, st = members[int(ds.icpsr_ids[mem_i])]
        pty = "D" if pc == 100 else ("R" if pc == 200 else "I")
        col = "#1565c0" if pc == 100 else ("#c62828" if pc == 200 else "#2e7d32")
        vals = xp[:, mem_i]
        jitter = rng_c.uniform(-0.22, 0.22, size=len(vals))
        axC.scatter(vals, np.full_like(vals, row_i) + jitter, s=15, alpha=0.48, color=col, edgecolors="none", zorder=3)
        q25, q75 = np.quantile(vals, [0.25, 0.75])
        axC.plot([q25, q75], [row_i, row_i], color="black", lw=2.3, alpha=0.8, zorder=4)
        axC.scatter([vals.mean()], [row_i], color="black", marker="|", s=110, lw=2.2, zorder=5)
        axC.scatter([x1[mem_i]], [row_i], color="#ffb300", marker="^", s=58, edgecolor="black", lw=0.6, zorder=6)
        ylabels.append(f"{last} ({pty}-{st}) [σ={vals.std():.2f}]")

    axC.scatter([], [], color="#555555", s=20, alpha=0.6, label="64 individual PrO particles")
    axC.plot([], [], color="black", lw=2.3, label="PrO IQR & mean")
    axC.scatter([], [], color="#ffb300", marker="^", s=55, edgecolor="black", lw=0.6, label="IDEAL-1D posterior mean")
    axC.axvline(0.0, color="gray", ls=":", lw=0.9, alpha=0.6)
    axC.set_yticks(y_pos)
    axC.set_yticklabels(ylabels, fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlabel(r"Latent ideal point $x_i$ (64-particle cloud vs IDEAL-1D mean)", fontsize=9.5)
    axC.set_title("C. Inside the 64-Particle House Cloud: Mavericks Span Wide/Bimodal Modes", fontsize=10.2, pad=8)
    axC.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.93)
    axC.grid(True, axis="x", ls=":", alpha=0.4)

    # =========================================================================
    # Panel D: Tail Surprise Survival Curve P(NLL > t) — N=64 vs N=8 vs IDEAL vs Frozen Q_z
    # =========================================================================
    grid = np.linspace(0.5, 25.0, 400)
    curves = [
        ("PrO-EFP N=64 Cloud (max=15.8, >5: 72)", nll64, "#2e7d32", "-", 2.3),
        ("PrO-EFP N=8 Cloud (max=20.1, >5: 96)", nll8, "#ef6c00", "--", 1.8),
        ("IDEAL-1D Bayes (max=20.0, >5: 64)", nll1, "#1565c0", "-.", 1.7),
        ("IDEAL-2D Bayes (max=20.4, >5: 79)", nll2, "#00838f", ":", 1.8),
        ("PrO Frozen Q_z (NRPT-v2, max=33.6!)", nllq, "#c62828", "-", 2.1),
        ("Single PrO Particle (1 expert)", nll_single, "#6d4c41", ":", 1.6),
    ]
    for lbl, arr, col, ls, lw in curves:
        surv = np.array([np.mean(arr > t) for t in grid], dtype=np.float64)
        mask = surv > 0
        axD.semilogy(grid[mask], surv[mask], color=col, ls=ls, lw=lw, label=lbl, alpha=0.92)

    axD.axhline(10.0 / len(y), color="gray", ls=":", lw=0.8, alpha=0.6)
    axD.text(24.6, 11.5 / len(y), "10 votes / 72,637", ha="right", va="bottom", fontsize=7.3, color="#555555")

    axD.annotate(
        "House Frozen-Q_z stiffness:\n222 votes > 10 nats\n(1,018 votes > 5 nats)",
        xy=(14.5, float(np.mean(nllq > 14.5))), xytext=(13.0, 0.011),
        fontsize=7.5, color="#b71c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#c62828", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1),
    )
    axD.annotate(
        "N=64 cloud has the\nCLEANEST extreme tail\n(max=15.8 vs 20.1–20.4)",
        xy=(11.0, float(np.mean(nll64 > 11.0))), xytext=(2.2, 4.5e-5),
        fontsize=7.5, color="#1b5e20", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.1),
    )

    axD.set_xlim(0.5, 25.0)
    axD.set_ylim(1.2e-5, 0.45)
    axD.set_xlabel("Per-vote held-out negative log-likelihood threshold $t$ (nats)", fontsize=9.8)
    axD.set_ylabel(r"Fraction of test votes with $-\log p(y) > t$ (log scale)", fontsize=9.8)
    axD.set_title("D. Hidden-Issues Check: Extreme-Surprise Tail Risk on 106th House", fontsize=10.1, pad=8)
    axD.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.93)
    axD.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    out_png = FIG_ROOT / "house_prediction_anatomy.png"
    out_pdf = FIG_ROOT / "house_prediction_anatomy.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    generate_house_anatomy()
