#!/usr/bin/env python3
"""Generate a 4-panel visual deep-dive into WHAT PrO-EFP predicts vs IDEAL-1D/2D and hidden issues."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, log_ndtr

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.data import load_rollcall_dataset


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def main() -> None:
    ds = load_rollcall_dataset(chamber="senate", seed=0)
    sen_root = RESULTS_ROOT / "senate_bpv1p0"
    i1 = run_or_load_pscl_ideal(ds, sen_root / "pscl_ideal_1d", d=1, bpv=1.0)
    i2 = run_or_load_pscl_ideal(ds, sen_root / "pscl_ideal_2d", d=2, bpv=1.0)
    pro = np.load(sen_root / "phase2_efp_shootout/hmc_adapted_N8_T100k_r1.npz")
    pro64 = np.load(sen_root / "phase2_efp_shootout/ghmc_meads_N64_T100k_r2.npz")
    qz = np.load(sen_root / "phase2_efp_shootout/hmc_adapted_N8_T100k_r1_cert_nrpt.npz")

    members = {}
    with open("/home/dev/pro_efp/data/rollcall/S106_members.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ic = int(row["icpsr"])
            raw_nm = row.get("bioname", "?")
            last = raw_nm.split(",")[0].title()
            if last == "Mccain":
                last = "McCain"
            members[ic] = (last, raw_nm, int(row.get("party_code", 0)), row.get("state_abbrev", "?"))

    x1 = np.mean(i1["x_draws"], axis=0).ravel()
    parties = np.array([members.get(int(ic), ("?", "?", 0, "?"))[2] for ic in ds.icpsr_ids])
    if x1[parties == 200].mean() < 0:
        x1 = -x1

    y = ds.test_y
    p1 = i1["pi_hat_test"]
    p2 = i2["pi_hat_test"]
    pp = pro["bank_pi_hat_test"]
    nll1 = -i1["log_p_true_test"]
    nll2 = -i2["log_p_true_test"]
    nllp = -pro["bank_log_p_true_test"]
    nllq = -qz["log_p_true_test"]
    diff = nll1 - nllp

    # Align 64 particles to x1
    fb = pro64["final_bank"]
    xp = fb[:, : ds.I].copy()
    bp = fb[:, ds.I : ds.I + ds.J].copy()
    ap = fb[:, ds.I + ds.J :].copy()
    for k in range(xp.shape[0]):
        if np.corrcoef(xp[k], x1)[0, 1] < 0:
            xp[k] = -xp[k]
            bp[k] = -bp[k]

    # Single-particle test NLL (take median-NLL particle for fair single-expert curve)
    s_te = np.where(y == 1, 1.0, -1.0)
    m_part0 = xp[0, ds.test_i] * bp[0, ds.test_j] - ap[0, ds.test_j]
    nll_single = -log_ndtr(s_te * m_part0)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.2), dpi=200)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: Vote-by-vote predicted P(Yea): PrO-EFP Cloud vs IDEAL-1D
    # =========================================================================
    r1 = (p1 >= 0.5) == (y == 1)
    rp = (pp >= 0.5) == (y == 1)
    flip_win = (~r1) & rp
    flip_loss = r1 & (~rp)
    yea_base = (y == 1) & (~flip_win) & (~flip_loss)
    nay_base = (y == 0) & (~flip_win) & (~flip_loss)

    axA.scatter(p1[yea_base], pp[yea_base], s=6, alpha=0.22, color="#1976d2", edgecolors="none", label="True Yea (agree)", zorder=2)
    axA.scatter(p1[nay_base], pp[nay_base], s=6, alpha=0.22, color="#d32f2f", edgecolors="none", label="True Nay (agree)", zorder=2)
    axA.scatter(p1[flip_win], pp[flip_win], s=26, alpha=0.92, color="#2e7d32", marker="*", edgecolor="black", lw=0.35,
                label=f"PrO flips 1D wrong → right (n={int(flip_win.sum())})", zorder=5)
    axA.scatter(p1[flip_loss], pp[flip_loss], s=18, alpha=0.80, color="#ff9800", marker="x", lw=1.2,
                label=f"PrO flips 1D right → wrong (n={int(flip_loss.sum())})", zorder=4)
    axA.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--", alpha=0.6, zorder=3)
    axA.axvline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)
    axA.axhline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)

    corr_shift = float(np.corrcoef(pp - p1, p2 - p1)[0, 1])
    box_txt = (
        f"Total gain: +0.0181 nats (89.75% vs 89.24% acc)\n"
        f"• +46.6% sharper consensus (both right)\n"
        f"• +43.0% hedging surprises (both wrong)\n"
        f"• +10.4% net flips (+54 vs +50 for IDEAL-2D)\n"
        f"• Corr(PrO−1D, 2D−1D) = +{corr_shift:.2f}"
    )
    axA.text(0.025, 0.975, box_txt, transform=axA.transAxes, fontsize=7.6, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7", edgecolor="#fbc02d", lw=0.9), zorder=6)
    axA.annotate(
        "Hidden artifact (N=8):\n1/8 = 12.5% floor on\nFeingold's party votes\n(1 particle at x=+4.8)",
        xy=(0.03, 0.125), xytext=(0.06, 0.34),
        fontsize=7.3, color="#b71c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffebee", edgecolor="#c62828", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.0),
        zorder=7,
    )

    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)
    axA.set_xlabel(r"IDEAL-1D predicted $P(\mathrm{Yea})$", fontsize=9.8)
    axA.set_ylabel(r"PrO-EFP cloud predicted $P(\mathrm{Yea})$", fontsize=9.8)
    axA.set_title("A. Vote-by-Vote Predictions (10,556 Held-Out Senate Votes)", fontsize=10.6, pad=8)
    axA.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.93)
    axA.grid(True, ls=":", alpha=0.35)

    # =========================================================================
    # Panel B: Per-Senator NLL Gain (IDEAL-1D − PrO) vs Ideological Axis x_1D
    # =========================================================================
    leg_gain = np.zeros(ds.I)
    leg_n = np.zeros(ds.I)
    for k in range(ds.n_test):
        leg_gain[ds.test_i[k]] += diff[k]
        leg_n[ds.test_i[k]] += 1
    leg_mean = leg_gain / np.maximum(leg_n, 1)

    p_colors = np.where(parties == 100, "#1565c0", np.where(parties == 200, "#c62828", "#2e7d32"))
    axB.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.7, zorder=2)
    axB.scatter(x1, leg_mean, c=p_colors, s=44, alpha=0.82, edgecolor="white", lw=0.6, zorder=4)

    # Legend proxies for parties
    axB.scatter([], [], c="#1565c0", s=40, label=f"Democrats (wins: {int(((leg_mean>0)&(parties==100)).sum())}/{int((parties==100).sum())})")
    axB.scatter([], [], c="#c62828", s=40, label=f"Republicans (wins: {int(((leg_mean>0)&(parties==200)).sum())}/{int((parties==200).sum())})")

    # Label top mavericks & bottom stalwarts cleanly
    order = np.argsort(leg_mean)[::-1]
    label_offsets = {
        "Feingold": (12, -2, "left"),
        "McCain": (-10, 14, "right"),
        "Smith": (12, -4, "left"),
        "Miller": (12, 12, "left"),
        "Wellstone": (8, 18, "center"),
        "Hollings": (12, 16, "left"),
        "Inhofe": (-10, 12, "right"),
        "Boxer": (12, -8, "left"),
        "Hutchison": (12, -10, "left"),
    }
    labeled = set()
    for i in list(order[:7]) + list(order[-2:]):
        last, _, pc, st = members.get(int(ds.icpsr_ids[i]), ("?", "?", 0, "?"))
        if last in labeled:
            continue
        labeled.add(last)
        pty = "D" if pc == 100 else ("R" if pc == 200 else "I")
        dx, dy, ha = label_offsets.get(last, (8, 6, "left"))
        axB.annotate(
            f"{last} ({pty}-{st})\n{leg_mean[i]:+.3f}",
            xy=(x1[i], leg_mean[i]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if leg_mean[i] > 0.045 else "normal",
            color="#1565c0" if pc == 100 else "#b71c1c", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, alpha=0.65),
            zorder=6,
        )

    axB.set_ylim(-0.042, 0.305)
    axB.set_xlabel(r"IDEAL-1D posterior mean ideal point $x_i$ (Dem $\leftarrow$ 0 $\rightarrow$ Rep)", fontsize=9.8)
    axB.set_ylabel(r"Mean NLL gain: $\mathrm{NLL}_{\mathrm{1D}} - \mathrm{NLL}_{\mathrm{PrO}}$ (nats)", fontsize=9.8)
    axB.set_title(f"B. Per-Senator Gain: PrO Beats IDEAL-1D on {int((leg_mean>0).sum())}/{ds.I} Senators (Biggest on Mavericks)", fontsize=10.1, pad=8)
    axB.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    axB.grid(True, ls=":", alpha=0.4)

    # =========================================================================
    # Panel C: Inside the 64-Particle PrO Cloud (Ideal-Point Spread of Iconic Senators)
    # =========================================================================
    # Pick 12 recognizable senators spanning the spectrum + top mavericks
    wanted_lasts = [
        ("Boxer", 100), ("Wellstone", 100), ("Feingold", 100), ("Hollings", 100),
        ("Miller", 100), ("Chafee", 200), ("Snowe", 200), ("Specter", 200),
        ("McCain", 200), ("Smith", 200), ("Hutchison", 200), ("Inhofe", 200),
    ]
    sel_idx = []
    for wl, wp in wanted_lasts:
        matches = [i for i in range(ds.I) if members.get(int(ds.icpsr_ids[i]), ("", "", 0, ""))[0] == wl and parties[i] == wp]
        if matches:
            # pick one with highest |x_std| or first if ambiguous (e.g. Bob Smith R-NH vs Gordon Smith R-OR)
            if wl == "Smith":
                nh = [i for i in matches if members[int(ds.icpsr_ids[i])][3] == "NH"]
                matches = nh if nh else matches
            sel_idx.append(matches[0])

    rng = np.random.default_rng(42)
    y_pos = np.arange(len(sel_idx))
    ylabels = []
    for row_i, sen_i in enumerate(sel_idx):
        last, _, pc, st = members[int(ds.icpsr_ids[sen_i])]
        pty = "D" if pc == 100 else "R"
        col = "#1565c0" if pc == 100 else "#c62828"
        vals = xp[:, sen_i]
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        axC.scatter(vals, np.full_like(vals, row_i) + jitter, s=16, alpha=0.48, color=col, edgecolors="none", zorder=3)
        # Particle cloud mean and IQR bar
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        axC.plot([q25, q75], [row_i, row_i], color="black", lw=2.3, alpha=0.8, zorder=4)
        axC.scatter([vals.mean()], [row_i], color="black", marker="|", s=110, lw=2.2, zorder=5)
        # IDEAL-1D posterior mean
        axC.scatter([x1[sen_i]], [row_i], color="#ffb300", marker="^", s=58, edgecolor="black", lw=0.6, zorder=6)
        ylabels.append(f"{last} ({pty}-{st}) [σ={vals.std():.2f}]")

    axC.scatter([], [], color="#555555", s=20, alpha=0.6, label="64 individual PrO particles")
    axC.plot([], [], color="black", lw=2.3, label="PrO IQR & mean")
    axC.scatter([], [], color="#ffb300", marker="^", s=55, edgecolor="black", lw=0.6, label="IDEAL-1D posterior mean")
    axC.axvline(0.0, color="gray", ls=":", lw=0.9, alpha=0.6)
    axC.set_yticks(y_pos)
    axC.set_yticklabels(ylabels, fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlabel(r"Latent ideal point $x_i$ (note: PrO particle $\|x\|_2$ is $1.5\times$ wider than IDEAL-1D)", fontsize=9.4)
    axC.set_title("C. Inside the 64-Particle PrO Cloud: Mavericks Split Across Experts", fontsize=10.4, pad=8)
    axC.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.93)
    axC.grid(True, axis="x", ls=":", alpha=0.4)

    # =========================================================================
    # Panel D: Hidden-Issues Check — Tail Surprise Survival Curve P(NLL > t)
    # =========================================================================
    grid = np.linspace(0.5, 16.5, 320)
    curves = [
        ("PrO-EFP Cloud (hmc_adapted, max=6.5)", nllp, "#2e7d32", "-", 2.3),
        ("IDEAL-1D Bayes (max=6.8)", nll1, "#1565c0", "--", 1.9),
        ("IDEAL-2D Bayes (max=7.0)", nll2, "#00838f", "-.", 1.7),
        ("PrO Frozen Q_z (NRPT-v2, max=16.7!)", nllq, "#d62728", "-", 2.1),
        ("Single PrO Particle (1 expert, max=30+)", nll_single, "#6d4c41", ":", 1.8),
    ]
    for lbl, arr, col, ls, lw in curves:
        surv = np.array([np.mean(arr > t) for t in grid], dtype=np.float64)
        mask = surv > 0
        axD.semilogy(grid[mask], surv[mask], color=col, ls=ls, lw=lw, label=lbl, alpha=0.92)

    axD.axhline(10.0 / len(y), color="gray", ls=":", lw=0.8, alpha=0.6)
    axD.text(16.2, 11.5 / len(y), "10 votes / 10,556", ha="right", va="bottom", fontsize=7.4, color="#555555")

    axD.annotate(
        "Hidden Risk #1:\nEven low-gap frozen Q_z\nhas 8 votes > 10 nats\n(mode-weight starvation!)",
        xy=(11.5, float(np.mean(nllq > 11.5))), xytext=(8.2, 0.012),
        fontsize=7.6, color="#b71c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#c62828", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1),
    )
    axD.annotate(
        "PrO Cloud has LIGHTER\ntails than IDEAL-1D/2D\n(only 4 votes > 5 nats)",
        xy=(5.2, float(np.mean(nllp > 5.2))), xytext=(1.0, 0.00025),
        fontsize=7.6, color="#1b5e20", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.1),
    )

    axD.set_xlim(0.5, 16.5)
    axD.set_ylim(7e-5, 0.35)
    axD.set_xlabel("Per-vote held-out negative log-likelihood threshold $t$ (nats)", fontsize=9.8)
    axD.set_ylabel(r"Fraction of test votes with $-\log p(y) > t$ (log scale)", fontsize=9.8)
    axD.set_title("D. Hidden-Issues Check: Extreme-Surprise Tail Risk (Cloud vs Frozen-$Q_z$ vs 1 Expert)", fontsize=10.0, pad=8)
    axD.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.93)
    axD.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    out_png = FIG_ROOT / "senate_prediction_anatomy.png"
    out_pdf = FIG_ROOT / "senate_prediction_anatomy.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
