#!/usr/bin/env python3
"""Generate publication-clean, strictly matched-N=64 paper figures for 106th Congress PrO-EFP."""

from __future__ import annotations

import csv
import json
import math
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
            for a, b in [
                ("Mccain", "McCain"),
                ("Defazio", "DeFazio"),
                ("Chenoweth-Hage", "Chenoweth"),
            ]:
                if last == a:
                    last = b
            members[ic] = (last, raw_nm, int(row.get("party_code", 0)), row.get("state_abbrev", "?"))
    return members


def _plot_paper_anatomy(
    chamber: str,
    efp_sub: str,
    efp_slug: str,
    efp_label: str,
    members_csv: str,
    wanted_panel_c: list,
    label_offsets_b: dict,
    out_stem: str,
) -> None:
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    root = RESULTS_ROOT / f"{chamber}_bpv1p0"
    i1 = run_or_load_pscl_ideal(ds, root / "pscl_ideal_1d", d=1, bpv=1.0)
    i2 = run_or_load_pscl_ideal(ds, root / "pscl_ideal_2d", d=2, bpv=1.0)
    pro = np.load(root / efp_sub / f"{efp_slug}.npz")
    members = _load_members(Path("/home/dev/pro_efp/data/rollcall") / members_csv)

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
    diff = nll1 - nllp

    fb = pro["final_bank"]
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

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 11.0), dpi=220)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # ---------------- Panel A: Vote-by-vote P(Yea) (N=64, T=20k) ----------------
    r1 = (p1 >= 0.5) == (y == 1)
    rp = (pp >= 0.5) == (y == 1)
    r2 = (p2 >= 0.5) == (y == 1)
    flip_win = (~r1) & rp
    flip_loss = r1 & (~rp)
    base_idx = np.where((~flip_win) & (~flip_loss))[0]
    rng = np.random.default_rng(11)
    if len(base_idx) > 18_000:
        sub_idx = rng.choice(base_idx, size=18_000, replace=False)
        lbl_suf = ", subsampled"
    else:
        sub_idx = base_idx
        lbl_suf = ""
    yea_s = sub_idx[y[sub_idx] == 1]
    nay_s = sub_idx[y[sub_idx] == 0]

    s_bg = 5.5 if chamber == "senate" else 4.2
    axA.scatter(p1[yea_s], pp[yea_s], s=s_bg, alpha=0.20, color="#1976d2", edgecolors="none", label=f"True Yea (agree{lbl_suf})", zorder=2)
    axA.scatter(p1[nay_s], pp[nay_s], s=s_bg, alpha=0.20, color="#d32f2f", edgecolors="none", label=f"True Nay (agree{lbl_suf})", zorder=2)
    axA.scatter(
        p1[flip_win], pp[flip_win], s=26 if chamber == "senate" else 13, alpha=0.84,
        color="#2e7d32", marker="*", edgecolor="black", lw=0.25,
        label=f"PrO flips 1D wrong → right (n={int(flip_win.sum())})", zorder=5,
    )
    axA.scatter(
        p1[flip_loss], pp[flip_loss], s=18 if chamber == "senate" else 9, alpha=0.65,
        color="#ff9800", marker="x", lw=0.95,
        label=f"PrO flips 1D right → wrong (n={int(flip_loss.sum())})", zorder=4,
    )
    axA.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--", alpha=0.6, zorder=3)
    axA.axvline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)
    axA.axhline(0.5, color="gray", lw=0.8, ls=":", alpha=0.6)

    net_pro = int(flip_win.sum()) - int(flip_loss.sum())
    net_2d = int(((~r1) & r2).sum()) - int((r1 & (~r2)).sum())
    pct_br = 100.0 * float(diff[r1 & rp].sum() / len(y)) / diff.mean()
    pct_bw = 100.0 * float(diff[(~r1) & (~rp)].sum() / len(y)) / diff.mean()
    pct_fl = 100.0 - pct_br - pct_bw
    corr_2d = float(np.corrcoef(pp - p1, p2 - p1)[0, 1])

    box_txt = (
        f"PrO ({efp_label}) vs IDEAL-1D: {diff.mean():+.4f} nats\n"
        f"Accuracy: {100*rp.mean():.2f}% vs {100*r1.mean():.2f}% (IDEAL-2D: {100*r2.mean():.2f}%)\n"
        f"• {pct_br:+.1f}% sharper consensus · {pct_bw:+.1f}% surprise hedging\n"
        f"• {pct_fl:+.1f}% net flips (+{net_pro} vs +{net_2d} for IDEAL-2D)\n"
        f"• Corr(PrO−1D, 2D−1D) = +{corr_2d:.2f}"
    )
    axA.text(
        0.025, 0.975, box_txt, transform=axA.transAxes, fontsize=7.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor="#90a4ae", lw=0.9), zorder=6,
    )
    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)
    axA.set_xlabel(r"IDEAL-1D predicted $P(\mathrm{Yea})$", fontsize=9.8)
    axA.set_ylabel(r"PrO-EFP ($N=64$) cloud predicted $P(\mathrm{Yea})$", fontsize=9.8)
    ch_title = "Senate" if chamber == "senate" else "House"
    axA.set_title(f"A. Vote-by-Vote Predictions ({ds.n_test:,} Held-Out 106th {ch_title} Votes)", fontsize=10.4, pad=8)
    axA.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.94)
    axA.grid(True, ls=":", alpha=0.35)

    # ---------------- Panel B: Per-Legislator Gain (N=64, T=20k) ----------------
    leg_g = np.zeros(ds.I)
    leg_n = np.zeros(ds.I)
    for k in range(ds.n_test):
        leg_g[ds.test_i[k]] += diff[k]
        leg_n[ds.test_i[k]] += 1
    leg_m = leg_g / np.maximum(leg_n, 1)

    p_cols = np.where(parties == 100, "#1565c0", np.where(parties == 200, "#c62828", "#2e7d32"))
    axB.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.7, zorder=2)
    axB.scatter(x1, leg_m, c=p_cols, s=42 if chamber == "senate" else 24, alpha=0.78, edgecolor="white", lw=0.45, zorder=4)

    n_dw, n_d = int(((leg_m > 0) & (parties == 100)).sum()), int((parties == 100).sum())
    n_rw, n_r = int(((leg_m > 0) & (parties == 200)).sum()), int((parties == 200).sum())
    n_iw, n_i = int(((leg_m > 0) & (parties != 100) & (parties != 200)).sum()), int(((parties != 100) & (parties != 200)).sum())
    axB.scatter([], [], c="#1565c0", s=34, label=f"Democrats (wins: {n_dw}/{n_d})")
    axB.scatter([], [], c="#c62828", s=34, label=f"Republicans (wins: {n_rw}/{n_r})")
    if n_i > 0:
        axB.scatter([], [], c="#2e7d32", s=34, label=f"Independents (wins: {n_iw}/{n_i})")

    order = np.argsort(leg_m)[::-1]
    labeled = set()
    to_label = list(order[:7]) + list(order[-2:])

    for i in to_label:
        last, _, pc, st = members[int(ds.icpsr_ids[i])]
        if last in labeled:
            continue
        labeled.add(last)
        pty = "D" if pc == 100 else ("R" if pc == 200 else "I")
        dx, dy, ha = label_offsets_b.get(last, (8, 6, "left"))
        col_t = "#1565c0" if pc == 100 else ("#b71c1c" if pc == 200 else "#1b5e20")
        axB.annotate(
            f"{last} ({pty}-{st})\n{leg_m[i]:+.3f}",
            xy=(x1[i], leg_m[i]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if leg_m[i] > (0.06 if chamber == "senate" else 0.16) else "normal",
            color=col_t, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, alpha=0.65),
            zorder=6,
        )

    if chamber == "senate":
        axB.set_xlim(-3.7, 4.2)
        axB.set_ylim(-0.038, 0.185)
    else:
        axB.set_xlim(-3.2, 3.6)
        axB.set_ylim(-0.055, 0.285)
    axB.set_xlabel(r"IDEAL-1D posterior mean ideal point $x_i$ (Dem $\leftarrow$ 0 $\rightarrow$ Rep)", fontsize=9.8)
    axB.set_ylabel(r"Mean NLL gain: $\mathrm{NLL}_{\mathrm{1D}} - \mathrm{NLL}_{\mathrm{PrO}}$ (nats)", fontsize=9.8)
    pct_win = 100.0 * (leg_m > 0).mean()
    unit_nm = "Senators" if chamber == "senate" else "Representatives"
    axB.set_title(f"B. Per-Legislator Gain: PrO Wins on {int((leg_m>0).sum())}/{ds.I} ({pct_win:.1f}%) {unit_nm}", fontsize=10.2, pad=8)
    axB.legend(loc="upper right" if chamber == "senate" else "upper left", fontsize=7.8, frameon=True, framealpha=0.94)
    axB.grid(True, ls=":", alpha=0.4)

    # ---------------- Panel C: Inside the 64-Particle PrO Cloud ----------------
    sel_idx = []
    for wl, wfilt in wanted_panel_c:
        matches = [
            i for i in range(ds.I)
            if members[int(ds.icpsr_ids[i])][0] == wl
            and (members[int(ds.icpsr_ids[i])][3] == wfilt if isinstance(wfilt, str) else parties[i] == wfilt)
        ]
        if matches:
            if chamber == "senate" and wl == "Smith":
                nh = [m for m in matches if members[int(ds.icpsr_ids[m])][3] == "NH"]
                matches = nh or matches
            if chamber == "house" and wl == "Johnson":
                matches = [m for m in matches if parties[m] == 200] or matches
            if chamber == "house" and wl == "Hall":
                matches = [m for m in matches if parties[m] == 100] or matches
            sel_idx.append(matches[0])

    rng_c = np.random.default_rng(77)
    y_pos = np.arange(len(sel_idx))
    ylabels = []
    for row_i, idx_i in enumerate(sel_idx):
        last, _, pc, st = members[int(ds.icpsr_ids[idx_i])]
        pty = "D" if pc == 100 else ("R" if pc == 200 else "I")
        col = "#1565c0" if pc == 100 else ("#c62828" if pc == 200 else "#2e7d32")
        vals = xp[:, idx_i]
        jitter = rng_c.uniform(-0.22, 0.22, size=len(vals))
        axC.scatter(vals, np.full_like(vals, row_i) + jitter, s=16, alpha=0.48, color=col, edgecolors="none", zorder=3)
        q25, q75 = np.quantile(vals, [0.25, 0.75])
        axC.plot([q25, q75], [row_i, row_i], color="black", lw=2.2, alpha=0.82, zorder=4)
        axC.scatter([vals.mean()], [row_i], color="black", marker="|", s=110, lw=2.2, zorder=5)
        axC.scatter([x1[idx_i]], [row_i], color="#ffb300", marker="^", s=58, edgecolor="black", lw=0.6, zorder=6)
        ylabels.append(f"{last} ({pty}-{st}) [σ={vals.std():.2f}]")

    axC.scatter([], [], color="#555555", s=20, alpha=0.6, label="64 individual PrO particles")
    axC.plot([], [], color="black", lw=2.2, label="PrO IQR & mean")
    axC.scatter([], [], color="#ffb300", marker="^", s=55, edgecolor="black", lw=0.6, label="IDEAL-1D posterior mean")
    axC.axvline(0.0, color="gray", ls=":", lw=0.9, alpha=0.6)
    axC.set_yticks(y_pos)
    axC.set_yticklabels(ylabels, fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlabel(r"Latent ideal point $x_i$ ($N=64$ PrO particles vs IDEAL-1D posterior mean)", fontsize=9.6)
    axC.set_title("C. Inside the 64-Particle PrO Cloud: Cross-Cutting Mavericks Split Across Modes", fontsize=10.1, pad=8)
    axC.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.94)
    axC.grid(True, axis="x", ls=":", alpha=0.4)

    # ---------------- Panel D: Tail Surprise Survival Curve P(NLL > t) ----------------
    xmax = 10.0 if chamber == "senate" else 22.0
    grid = np.linspace(0.5, xmax, 360)
    curves = [
        (f"PrO-EFP N=64 Cloud (max={nllp.max():.1f}, >5: {int((nllp>5).sum())})", nllp, "#2e7d32", "-", 2.4),
        (f"IDEAL-1D Bayes (max={nll1.max():.1f}, >5: {int((nll1>5).sum())})", nll1, "#1565c0", "--", 1.9),
        (f"IDEAL-2D Bayes (max={nll2.max():.1f}, >5: {int((nll2>5).sum())})", nll2, "#00838f", "-.", 1.8),
        ("Single PrO Particle (1 expert)", nll_single, "#795548", ":", 1.8),
    ]
    for lbl, arr, col, ls, lw in curves:
        surv = np.array([np.mean(arr > t) for t in grid], dtype=np.float64)
        mask = surv > 0
        axD.semilogy(grid[mask], surv[mask], color=col, ls=ls, lw=lw, label=lbl, alpha=0.92)

    axD.axhline(10.0 / len(y), color="gray", ls=":", lw=0.8, alpha=0.6)
    axD.text(xmax - 0.25, 11.8 / len(y), f"10 votes / {len(y):,}", ha="right", va="bottom", fontsize=7.5, color="#555555")
    axD.set_xlim(0.5, xmax)
    axD.set_ylim(7e-5 if chamber == "senate" else 1.2e-5, 0.38)
    axD.set_xlabel("Per-vote held-out negative log-likelihood threshold $t$ (nats)", fontsize=9.8)
    axD.set_ylabel(r"Fraction of test votes with $-\log p(y) > t$ (log scale)", fontsize=9.8)
    axD.set_title("D. Extreme-Surprise Tail Safety: Mixture Cloud vs Bayes & Single Expert", fontsize=10.2, pad=8)
    axD.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.94)
    axD.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    out_png = FIG_ROOT / f"{out_stem}.png"
    out_pdf = FIG_ROOT / f"{out_stem}.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_paper_matched_N_comparison() -> None:
    """Clean 2-panel paper figure: (A) House N=64 reliability curves, (B) Matched-N (1,8,64) gain over IDEAL-1D."""
    h_root = RESULTS_ROOT / "house_bpv1p0"
    s_root = RESULTS_ROOT / "senate_bpv1p0"
    h_base = json.loads((h_root / "summary.json").read_text(encoding="utf-8"))
    s_base = json.loads((s_root / "summary.json").read_text(encoding="utf-8"))
    h_p3 = json.loads((h_root / "phase3_house_efp/phase2_summary.json").read_text(encoding="utf-8"))["runs"]
    s_p2 = json.loads((s_root / "phase2_efp_shootout/phase2_summary.json").read_text(encoding="utf-8"))["runs"]
    h_n1 = json.loads((h_root / "n1_ablation/n1_summary.json").read_text(encoding="utf-8"))["methods"]
    s_n1 = json.loads((s_root / "n1_ablation/n1_summary.json").read_text(encoding="utf-8"))["methods"]

    h_rows = {r["method"]: r for r in h_base["table_rows"]}
    s_rows = {r["method"]: r for r in s_base["table_rows"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220)

    # ---------------- Panel A: Clean House Reliability (Matched N=64 Clouds vs Baselines) ----------------
    rel_specs = [
        ("IDEAL-1D (Bayes 1D)", h_rows["IDEAL-1D"], "#1f77b4", "o", "-", 2.0),
        ("IDEAL-2D (Bayes 2D)", h_rows["IDEAL-2D"], "#2ca02c", "s", "--", 1.9),
        ("DW-NOMINATE* (2D ref)", h_rows["DW-NOMINATE*"], "#616161", "^", ":", 1.7),
        ("MFLD (N=64, 20k cloud)", h_rows["MFLD (N=64)"], "#7b1fa2", "P", "--", 2.0),
        ("PrO-EFP GHMC+MEADS (N=64, 20k)", h_p3["ghmc_meads_N64_T20k_r2"]["cloud_last_third"], "#d62728", "D", "-", 2.3),
        ("PrO-EFP pMALA (N=64, 20k)", h_p3["pmala_N64_T20k_r2"]["cloud_last_third"], "#ef6c00", "v", "-.", 1.8),
    ]
    for nm, item, col, mk, ls, lw in rel_specs:
        bins = item["bins"]
        xs = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
        ys = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
        ax1.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=4.8, alpha=0.92,
            label=f"{nm} (NLL={item['nll']:.4f}, ECE={item['ece']:.4f})",
        )

    ax1.plot([-10.5, 10.5], [-10.5, 10.5], color="black", lw=1.1, alpha=0.55, label="Perfect calibration")
    ax1.set_xlim(-10.2, 10.2)
    ax1.set_ylim(-6.8, 7.2)
    ax1.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=9.8)
    ax1.set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=9.8)
    ax1.set_title("A. 106th House (bpv=1.0): Matched N=64 Reliability Curves", fontsize=10.4, pad=22)

    prob_ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]
    logit_ticks = [math.log(p / (1.0 - p)) for p in prob_ticks]
    prob_labels = ["0.1%", "1%", "5%", "20%", "50%", "80%", "95%", "99%", "99.9%"]
    ax_top = ax1.twiny()
    ax_top.set_xlim(ax1.get_xlim())
    vis = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if -10.2 <= lt <= 10.2]
    ax_top.set_xticks([v[0] for v in vis])
    ax_top.set_xticklabels([v[1] for v in vis], fontsize=7.8)

    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.94)

    # ---------------- Panel B: Strictly Matched-N (N=1, 8, 64) NLL Gain vs IDEAL-1D ----------------
    # Plot NLL improvement over IDEAL-1D: delta = NLL_IDEAL1D - NLL_method (positive = better than IDEAL-1D!)
    s_i1 = s_rows["IDEAL-1D"]["nll"]
    s_i2_gain = s_i1 - s_rows["IDEAL-2D"]["nll"]
    h_i1 = h_rows["IDEAL-1D"]["nll"]
    h_i2_gain = h_i1 - h_rows["IDEAL-2D"]["nll"]
    h_dw_gain = h_i1 - h_rows["DW-NOMINATE*"]["nll"]

    # Senate matched N: 1, 8, 64
    s_mfld_g = [
        s_i1 - s_n1["mfld_N1_T20k"]["cloud_second_half"]["nll"],
        s_i1 - s_rows["MFLD (N=8)"]["nll"],
        s_i1 - s_rows["MFLD (N=64)"]["nll"],
    ]
    s_efp_g = [
        s_i1 - s_n1["efp_hmc_adapted_N1_T100k"]["cloud_last_third"]["nll"],  # T=100k annotated
        s_i1 - s_p2["hmc_adapted_N8_T20k_r1"]["cloud_last_third"]["nll"],
        s_i1 - s_p2["hmc_adapted_N64_T20k_r1"]["cloud_last_third"]["nll"],
    ]

    # House matched N: 1, 8, 64 (all strictly T=20k!)
    h_mfld_g = [
        h_i1 - h_n1["mfld_N1_T20k"]["cloud_second_half"]["nll"],
        h_i1 - h_rows["MFLD (N=8)"]["nll"],
        h_i1 - h_rows["MFLD (N=64)"]["nll"],
    ]
    h_efp_g = [
        h_i1 - h_n1["efp_hmc_adapted_N1_T20k"]["cloud_last_third"]["nll"],
        h_i1 - h_p3["hmc_adapted_N8_T20k_r1"]["cloud_last_third"]["nll"],
        h_i1 - h_p3["ghmc_meads_N64_T20k_r2"]["cloud_last_third"]["nll"],
    ]

    xs = np.array([0, 1, 2], dtype=np.float64)
    w = 0.18
    ax2.axhline(0.0, color="#1f77b4", lw=1.2, ls="-", alpha=0.75, label="IDEAL-1D Bayes (0.0 ref)")
    ax2.axhline(s_i2_gain, color="#2e7d32", lw=1.2, ls=":", alpha=0.85, label=f"Senate IDEAL-2D (+{s_i2_gain:.4f})")
    ax2.axhline(h_i2_gain, color="#1b5e20", lw=1.3, ls="--", alpha=0.85, label=f"House IDEAL-2D (+{h_i2_gain:.4f})")
    ax2.axhline(h_dw_gain, color="#616161", lw=1.2, ls="-.", alpha=0.75, label=f"House DW-NOMINATE* (+{h_dw_gain:.4f})")

    b1 = ax2.bar(xs - 1.5 * w, s_mfld_g, width=w, color="#ba68c8", edgecolor="black", lw=0.6, label="Senate MFLD")
    b2 = ax2.bar(xs - 0.5 * w, s_efp_g, width=w, color="#ef5350", edgecolor="black", lw=0.6, label="Senate PrO-EFP")
    b3 = ax2.bar(xs + 0.5 * w, h_mfld_g, width=w, color="#6a1b9a", edgecolor="black", lw=0.6, label="House MFLD")
    b4 = ax2.bar(xs + 1.5 * w, h_efp_g, width=w, color="#b71c1c", edgecolor="black", lw=0.6, label="House PrO-EFP")

    for bars, note_first in [(b1, ""), (b2, "*"), (b3, ""), (b4, "")]:
        for idx_b, bar in enumerate(bars):
            hv = bar.get_height()
            suf = note_first if idx_b == 0 else ""
            va = "bottom" if hv >= 0 else "top"
            off = 0.0009 if hv >= 0 else -0.0010
            ax2.text(
                bar.get_x() + bar.get_width() / 2, hv + off,
                f"{hv:+.3f}{suf}", ha="center", va=va, fontsize=6.5, fontweight="bold" if hv > 0.036 else "normal",
            )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["N = 1\n(single particle)", "N = 8\n(matched)", "N = 64\n(matched)"], fontsize=9.0)
    ax2.set_ylim(-0.042, 0.045)
    ax2.set_ylabel(r"NLL gain over IDEAL-1D: $\mathrm{NLL}_{\mathrm{1D}} - \mathrm{NLL}$ (nats, higher is better)", fontsize=9.4)
    ax2.set_title("B. Strictly Matched-$N$ Particle-Cloud Gain ($T=20$k; *Senate $N=1$ EFP at 100k)", fontsize=9.8, pad=8)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.94)

    fig.tight_layout()
    out_png = FIG_ROOT / "paper_matched_N_comparison.png"
    out_pdf = FIG_ROOT / "paper_matched_N_comparison.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def main() -> None:
    _plot_paper_anatomy(
        chamber="senate",
        efp_sub="phase2_efp_shootout",
        efp_slug="hmc_adapted_N64_T20k_r1",
        efp_label="HMC-adapt, N=64, 20k",
        members_csv="S106_members.csv",
        wanted_panel_c=[
            ("Boxer", 100), ("Wellstone", 100), ("Feingold", 100), ("Hollings", 100),
            ("Miller", 100), ("Chafee", 200), ("Snowe", 200), ("Specter", 200),
            ("McCain", 200), ("Smith", 200), ("Hutchison", 200), ("Inhofe", 200),
        ],
        label_offsets_b={
            "Feingold": (12, -2, "left"),
            "McCain": (-10, 14, "right"),
            "Smith": (12, -4, "left"),
            "Wellstone": (8, 16, "center"),
            "Miller": (12, 12, "left"),
            "Hollings": (12, 14, "left"),
            "Inhofe": (-10, 12, "right"),
            "Boxer": (12, -8, "left"),
            "Hutchison": (12, -10, "left"),
        },
        out_stem="paper_senate_prediction_anatomy",
    )
    _plot_paper_anatomy(
        chamber="house",
        efp_sub="phase3_house_efp",
        efp_slug="ghmc_meads_N64_T20k_r2",
        efp_label="GHMC+MEADS, N=64, 20k",
        members_csv="H106_members.csv",
        wanted_panel_c=[
            ("Pelosi", "CA"), ("Sanders", "VT"), ("Kucinich", "OH"), ("DeFazio", "OR"),
            ("Hall", "TX"), ("Goode", "VA"), ("Morella", "MD"), ("Ramstad", "MN"),
            ("Paul", "TX"), ("Sanford", "SC"), ("Coburn", "OK"), ("Johnson", "TX"),
        ],
        label_offsets_b={
            "Schaffer": (12, 12, "left"),
            "Goode": (-12, 6, "right"),
            "Coburn": (12, -2, "left"),
            "Sensenbrenner": (12, -16, "left"),
            "Kucinich": (-10, 8, "right"),
            "Chenoweth": (-12, -14, "right"),
            "Ramstad": (-12, 12, "right"),
            "Paul": (-12, -14, "right"),
            "Meeks": (10, -8, "left"),
            "Stump": (-12, -8, "right"),
        },
        out_stem="paper_house_prediction_anatomy",
    )
    plot_paper_matched_N_comparison()


if __name__ == "__main__":
    main()
