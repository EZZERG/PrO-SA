"""Generate publication-grade MovieLens-1M STRIDE / PP-MCMC / MFLD visualizations
using the centralized styling in `pro_efp.plot_labels`.

Produces (all from saved Seed 0..4 arrays, zero GPU recompute):
  1. `fig_stride_1_fit_anatomy.png` — Concrete visual anatomy of what STRIDE fits:
       Top row: Held-out 5-star rating distributions vs. empirical human ratings on 4 iconic films
       Bottom-left: User x Movie predictive entropy image (Bayes-D2 vs. STRIDE)
       Bottom-right: Gauge-invariant posterior score dispersion SD(m_ij) vs. movie variance
  2. `fig_stride_2_performance_and_calibration.png` — 5-seed lambda=n NLL bars,
       stratified Cov80 across movie-variance deciles, and per-movie delta-NLL win anatomy
  3. `fig_stride_3_cross_regime_summary.png` — Unified cross-regime summary
       (5-seed N=1 vs N=16 at lam=sqrt(np), N-scaling of D_L, and 5-seed N=4 vs N=16 at lam=n)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.plot_labels import apply_pub_style, display_name, style_for

RES = ROOT / "results/movielens_v2"
FIG = ROOT / "reports/figures/movielens_v2"
FIG.mkdir(parents=True, exist_ok=True)


def _cov80_mask(P: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    ev = evaluate_predictions(
        P[mask], y[mask], np.zeros(int(mask.sum()), dtype=np.int32),
        np.zeros(1, dtype=bool), np.zeros(1, dtype=bool),
    )
    return float(ev["pit_all"]["cov80"])


def _entropy(P: np.ndarray) -> np.ndarray:
    P_c = np.clip(P, 1e-12, 1.0)
    return -np.sum(P_c * np.log(P_c), axis=-1)


def make_fig1_fit_anatomy(ds) -> Path:
    """Concrete visual image of what STRIDE fits on MovieLens-1M (Seed 0, lambda=n)."""
    apply_pub_style(font_size=9.5)
    s0 = RES / "seed0"

    p_b2 = np.load(s0 / "baseline_bayes_D2_same_probs.npz")["P_test"]
    p_e4 = np.load(s0 / "lam1_matched_N4/efp_N4_T20k_outputs.npz")["P_test"]
    p_p4 = np.load(s0 / "lam1_matched_N4/ps_bip_N4_T20k_probs.npz")["P_test"]
    p_m4 = np.load(s0 / "lam1_matched_N4/mfld_N4_T20k_probs.npz")["P_test"]

    b_draws = np.load(s0 / "baseline_bayes_D2_same_draws.npz")
    e_bank = np.load(s0 / "lam1_matched_N16/efp_N16_T20k_final_bank.npz")
    p_bank = np.load(s0 / "lam1_matched_N16/ps_bip_N16_T20k_final_bank.npz")

    st_str = style_for("stride")
    st_ppb = style_for("pp_bip")
    st_mf = style_for("mfld")
    st_b2 = style_for("bayes_d2")

    fig = plt.figure(figsize=(16.0, 9.0), dpi=220)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.12], hspace=0.40, top=0.855, bottom=0.08, left=0.055, right=0.98)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.20)

    # ---------------- Top Row: 4 Iconic Movies (5-Star Rating Distributions) ----------------
    featured = [
        (2210, "The Blair Witch Project (1999)", "Polarizing (var=1.72)"),
        (2165, "The Rocky Horror Picture Show (1975)", "Polarizing (var=1.58)"),
        (2431, "Fight Club (1999)", "Divisive Cult (var=1.15)"),
        (689, "The Godfather (1972)", "Consensus Classic (var=0.59)"),
    ]
    stars = np.arange(1, 6)
    legend_handles, legend_labels = None, None

    for col, (j_idx, title, subtitle) in enumerate(featured):
        ax = fig.add_subplot(gs_top[0, col])
        mask = ds.test_j == j_idx
        y_m = ds.test_y[mask]
        emp_hist = np.array([(y_m == c).mean() for c in stars])

        pb_m = p_b2[mask].mean(axis=0)
        pp_m = p_p4[mask].mean(axis=0)
        pm_m = p_m4[mask].mean(axis=0)
        pe_m = p_e4[mask].mean(axis=0)

        nll_b = float(-np.mean(np.log(np.maximum(p_b2[mask, y_m - 1], 1e-12))))
        nll_p = float(-np.mean(np.log(np.maximum(p_p4[mask, y_m - 1], 1e-12))))
        nll_m = float(-np.mean(np.log(np.maximum(p_m4[mask, y_m - 1], 1e-12))))
        nll_e = float(-np.mean(np.log(np.maximum(p_e4[mask, y_m - 1], 1e-12))))

        ax.bar(stars, emp_hist, width=0.58, color="#D9DEE5", edgecolor="#555F6D", linewidth=0.8,
               label="Held-Out Human Ratings", zorder=1)
        ax.plot(stars, pb_m, color=st_b2.color, ls=":", marker=st_b2.marker, ms=5, lw=1.7,
                label=f"{st_b2.label}", zorder=3)
        ax.plot(stars, pp_m, color=st_ppb.color, ls="--", marker=st_ppb.marker, ms=4.8, lw=1.7,
                label=f"{st_ppb.short_label} (N=4)", zorder=4)
        ax.plot(stars, pm_m, color=st_mf.color, ls="-.", marker=st_mf.marker, ms=4.5, lw=1.6,
                label=f"{st_mf.label} (N=4)", zorder=4)
        ax.plot(stars, pe_m, color=st_str.color, ls="-", marker=st_str.marker, ms=5.5, lw=2.3,
                label=f"{st_str.label} (N=4)", zorder=5)

        if col == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        ax.set_xticks(stars)
        ax.set_xticklabels(["1★", "2★", "3★", "4★", "5★"])
        ax.set_ylim(0, max(emp_hist.max(), pb_m.max(), pe_m.max()) * 1.28)
        if col == 0:
            ax.set_ylabel("Mean Predictive Probability")
        ax.set_title(f"{title}\n{subtitle} · n={int(mask.sum())}", fontsize=8.9)
        ax.text(
            0.03, 0.96,
            f"STRIDE: {nll_e:.2f}\nPP-Bip: {nll_p:.2f} | MFLD: {nll_m:.2f}\nBayes-D2: {nll_b:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
        )
        ax.grid(axis="y", alpha=0.25)

    # Shared clean top legend above the 4 movie panels
    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.515, 0.935),
        ncol=5, frameon=True, fontsize=8.6, handlelength=2.4, columnspacing=1.5,
    )

    # ---------------- Bottom Row: Left = Heatmaps + Dedicated Cbar, Right = Dispersion ----------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.0], wspace=0.28)
    gs_hm = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_bot[0], width_ratios=[1.0, 1.0, 0.055], wspace=0.14)

    pop_m = np.where(ds.movie_emp_count >= 750)[0]
    order_m = pop_m[np.argsort(ds.movie_emp_var[pop_m])]
    pick_m = order_m[np.linspace(0, len(order_m) - 1, 18, dtype=int)]
    pop_u = np.argsort(-ds.user_train_count)[:18]

    def _pred_entropy_grid(draws_npz, users_idx, movies_idx) -> np.ndarray:
        a, b, U, V = draws_npz["a"], draws_npz["b"], draws_npz["U"], draws_npz["V"]
        p0 = json.loads((s0 / "phase0_locked.json").read_text())["prior"]
        taus = np.array([-np.inf, p0["tau1"], 2.5, 3.5, p0["tau4"], np.inf])
        sig = float(p0["sigma0"])
        from scipy.special import ndtr
        m = (
            ds.mu0
            + a[:, users_idx, None]
            + b[:, None, movies_idx]
            + np.einsum("kud,kmd->kum", U[:, users_idx, :], V[:, movies_idx, :])
        )
        cdfs = ndtr((taus[None, None, None, :] - m[..., None]) / sig)
        probs = np.mean(np.diff(cdfs, axis=-1), axis=0)
        return _entropy(probs)

    H_bayes = _pred_entropy_grid(b_draws, pop_u, pick_m)
    H_stride = _pred_entropy_grid(e_bank, pop_u, pick_m)
    vmin, vmax = 0.50, 1.55

    short_titles = [ds.movie_titles[j].split("(")[0].strip()[:12] for j in pick_m]
    ax_hb = fig.add_subplot(gs_hm[0, 0])
    im1 = ax_hb.imshow(H_bayes, aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax_hb.set_title("Bayes-D2 Predictive Entropy\n(Overconfident)", fontsize=9.2)
    ax_hb.set_ylabel("18 Active Users")
    ax_hb.set_xlabel("Movies (Consensus → Polarizing)", fontsize=8.4)
    ax_hb.set_xticks([0, 8, 17])
    ax_hb.set_xticklabels([short_titles[0], short_titles[8], short_titles[17]], fontsize=7.4)
    for lbl, align in zip(ax_hb.get_xticklabels(), ["left", "center", "right"]):
        lbl.set_ha(align)
    ax_hb.set_yticks([])

    ax_hs = fig.add_subplot(gs_hm[0, 1])
    im2 = ax_hs.imshow(H_stride, aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax_hs.set_title("STRIDE (N=16, λ=n) Entropy\n(Adaptive Uncertainty)", fontsize=9.2)
    ax_hs.set_xlabel("Movies (Consensus → Polarizing)", fontsize=8.4)
    ax_hs.set_xticks([0, 8, 17])
    ax_hs.set_xticklabels([short_titles[0], short_titles[8], short_titles[17]], fontsize=7.4)
    for lbl, align in zip(ax_hs.get_xticklabels(), ["left", "center", "right"]):
        lbl.set_ha(align)
    ax_hs.set_yticks([])

    cax = fig.add_subplot(gs_hm[0, 2])
    cbar = fig.colorbar(im2, cax=cax)
    cbar.set_label("Predictive Entropy H(P) [nats]", fontsize=8.6)

    # ---------------- Bottom-Right: Gauge-Invariant Score Dispersion SD(m_ij) ----------------
    ax_sd = fig.add_subplot(gs_bot[0, 1])

    def _edge_sd(draws_npz) -> np.ndarray:
        a, b, U, V = draws_npz["a"], draws_npz["b"], draws_npz["U"], draws_npz["V"]
        m = ds.mu0 + a[:, ds.test_i] + b[:, ds.test_j] + np.sum(U[:, ds.test_i, :] * V[:, ds.test_j, :], axis=-1)
        return m.std(axis=0)

    sd_b = _edge_sd(b_draws)
    sd_e = _edge_sd(e_bank)
    sd_p = _edge_sd(p_bank)

    # Bin test edges by movie empirical variance into 10 deciles
    mvar = ds.movie_emp_var[ds.test_j]
    qs = np.quantile(mvar, np.linspace(0, 1, 11))
    xs, yb, ye, yp, ye_lo, ye_hi, yb_lo, yb_hi = [], [], [], [], [], [], [], []
    for k in range(10):
        mk = (mvar >= qs[k]) & (mvar <= qs[k + 1] if k == 9 else mvar < qs[k + 1])
        xs.append(float(np.median(mvar[mk])))
        yb.append(float(np.median(sd_b[mk])))
        yb_lo.append(float(np.quantile(sd_b[mk], 0.25)))
        yb_hi.append(float(np.quantile(sd_b[mk], 0.75)))
        ye.append(float(np.median(sd_e[mk])))
        ye_lo.append(float(np.quantile(sd_e[mk], 0.25)))
        ye_hi.append(float(np.quantile(sd_e[mk], 0.75)))
        yp.append(float(np.median(sd_p[mk])))

    ax_sd.fill_between(xs, ye_lo, ye_hi, color=st_str.color, alpha=0.16)
    ax_sd.plot(xs, ye, color=st_str.color, marker=st_str.marker, lw=2.3, ms=5.5,
               label=f"{st_str.label} (N=16, λ=n) — median + IQR")
    ax_sd.plot(xs, yp, color=st_ppb.color, marker=st_ppb.marker, ls="--", lw=1.7, ms=4.8,
               label=f"{st_ppb.label} (N=16, λ=n)")
    ax_sd.fill_between(xs, yb_lo, yb_hi, color=st_b2.color, alpha=0.18)
    ax_sd.plot(xs, yb, color=st_b2.color, marker=st_b2.marker, ls=":", lw=2.0, ms=5.2,
               label=f"{st_b2.label} (collapsed: 7.6× narrower)")

    ax_sd.set_xlabel("Movie Empirical Rating Variance (Consensus → Polarizing Deciles)")
    ax_sd.set_ylabel(r"Gauge-Invariant Latent Dispersion $\mathrm{SD}_\theta(m_{ij}(\theta))$ [stars]")
    ax_sd.set_title("Posterior Latent-Score Uncertainty Across Movie Polarizingness", fontsize=9.8)
    ax_sd.grid(True, alpha=0.25)
    ax_sd.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("What STRIDE Fits on MovieLens-1M (Seed 0, λ = n): Predictive Rating Distributions & Adaptive Posterior Uncertainty",
                 fontsize=11.5, fontweight="bold", y=0.985)
    out = FIG / "fig_stride_1_fit_anatomy.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def make_fig2_perf_and_calibration(ds) -> Path:
    """Performance, stratified Cov80 calibration, and per-movie delta-NLL anatomy (lambda=n)."""
    apply_pub_style(font_size=9.5)
    s0 = RES / "seed0"
    summary = json.loads((RES / "movielens_v2_complete_summary.json").read_text())

    st_str = style_for("stride")
    st_ppb = style_for("pp_bip")
    st_ppj = style_for("pp_joint")
    st_mf = style_for("mfld")
    st_b2 = style_for("bayes_d2")
    st_bf = style_for("bayes_d2_flex")
    st_b10 = style_for("bayes_d10_flex")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=220)

    # Panel (a): 5-Seed lambda=n Test NLL (N=4 & N=16)
    ax = axes[0]
    l4 = summary["multiseed_5seed_lam1p0n_N4_T20k"]
    l16 = summary["multiseed_5seed_lam1p0n_N16_T20k"]
    m_keys = [("efp", st_str), ("ps_bip", st_ppb), ("mfld", st_mf), ("ps_joint", st_ppj)]
    x = np.arange(len(m_keys))
    w = 0.36
    m4 = [l4[f"{k}_N4_T20k"]["test_nll"]["mean"] for k, _ in m_keys]
    s4 = [l4[f"{k}_N4_T20k"]["test_nll"]["sd"] for k, _ in m_keys]
    m16 = [l16[f"{k}_N16_T20k"]["test_nll"]["mean"] for k, _ in m_keys]
    s16 = [l16[f"{k}_N16_T20k"]["test_nll"]["sd"] for k, _ in m_keys]
    cols = [st.color for _, st in m_keys]

    ax.bar(x - w/2, m4, width=w, yerr=s4, capsize=3, color=cols, alpha=0.95, edgecolor="black", lw=0.6, label="N = 4 (5 seeds)")
    ax.bar(x + w/2, m16, width=w, yerr=s16, capsize=3, color=cols, alpha=0.42, hatch="//", edgecolor="black", lw=0.6, label="N = 16 (5 seeds)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_flex"]["test_nll"]["mean"], color=st_bf.color, ls=":", lw=1.4, label="Bayes-D2-Flex (1.211)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D10_flex"]["test_nll"]["mean"], color=st_b10.color, ls="--", lw=1.3, label="Bayes-D10-Flex (1.178)")
    ax.set_xticks(x)
    ax.set_xticklabels([st.short_label for _, st in m_keys])
    ax.set_ylim(1.150, 1.233)
    ax.set_ylabel("Held-Out Test NLL ↓")
    ax.set_title("(a) 5-Seed Test NLL at λ = n (T = 20k)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    for xi, v4, v16 in zip(x, m4, m16):
        ax.text(xi - w/2, v4 + 0.0028, f"{v4:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if xi == 0 else "normal")
        ax.text(xi + w/2, v16 + 0.0028, f"{v16:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if xi == 0 else "normal")

    # Panel (b): Stratified 80% Central Coverage across Movie-Variance Deciles (Seed 0, lambda=n)
    ax = axes[1]
    p_b2 = np.load(s0 / "baseline_bayes_D2_same_probs.npz")["P_test"]
    p_bf = np.load(s0 / "baseline_bayes_D2_flex_probs.npz")["P_test"]
    p_e4 = np.load(s0 / "lam1_matched_N4/efp_N4_T20k_outputs.npz")["P_test"]
    p_p4 = np.load(s0 / "lam1_matched_N4/ps_bip_N4_T20k_probs.npz")["P_test"]
    p_m4 = np.load(s0 / "lam1_matched_N4/mfld_N4_T20k_probs.npz")["P_test"]
    p_e16 = np.load(s0 / "lam1_matched_N16/efp_N16_T20k_outputs.npz")["P_test"]

    mvar = ds.movie_emp_var[ds.test_j]
    qs = np.quantile(mvar, np.linspace(0, 1, 11))
    decs = np.arange(1, 11)

    for P_arr, st, lbl in [
        (p_e16, st_str, "STRIDE (N=16)"),
        (p_p4, st_ppb, "PP-Bip (N=4)"),
        (p_m4, st_mf, "MFLD (N=4)"),
        (p_bf, st_bf, "Bayes-D2-Flex"),
        (p_b2, st_b2, "Bayes-D2"),
    ]:
        covs = []
        for k in range(10):
            mk = (mvar >= qs[k]) & (mvar <= qs[k + 1] if k == 9 else mvar < qs[k + 1])
            covs.append(_cov80_mask(P_arr, ds.test_y, mk))
        ax.plot(decs, covs, color=st.color, ls=st.linestyle, marker=st.marker, lw=st.linewidth, ms=4.8, label=lbl)

    ax.axhline(0.80, color="black", ls="--", lw=1.0, alpha=0.7, label="Nominal 80%")
    ax.set_xticks(decs)
    ax.set_xlabel("Movie Rating-Variance Decile (1=Consensus → 10=Polarizing)")
    ax.set_ylabel("Empirical 80% Coverage (Cov80)")
    ax.set_ylim(0.61, 0.87)
    ax.set_title("(b) Stratified Coverage Across Movie Polarizingness")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left", ncol=2)

    # Panel (c): Per-Movie Delta-NLL (STRIDE minus Baseline) vs. Movie Variance (Seed 0, lambda=n, N=4)
    ax = axes[2]
    idx = np.arange(ds.n_test)
    y0 = ds.test_y - 1
    nll_b2 = -np.log(np.maximum(p_b2[idx, y0], 1e-12))
    nll_e4 = -np.log(np.maximum(p_e4[idx, y0], 1e-12))
    nll_p4 = -np.log(np.maximum(p_p4[idx, y0], 1e-12))
    nll_m4 = -np.log(np.maximum(p_m4[idx, y0], 1e-12))

    mv_list, d_b2_list, d_p4_list, d_m4_list = [], [], [], []
    for j in range(ds.J):
        mk = ds.test_j == j
        if mk.sum() >= 10:
            mv_list.append(ds.movie_emp_var[j])
            d_b2_list.append(nll_e4[mk].mean() - nll_b2[mk].mean())
            d_p4_list.append(nll_e4[mk].mean() - nll_p4[mk].mean())
            d_m4_list.append(nll_e4[mk].mean() - nll_m4[mk].mean())
    mv_arr = np.asarray(mv_list)
    d_b2 = np.asarray(d_b2_list)
    d_p4 = np.asarray(d_p4_list)
    d_m4 = np.asarray(d_m4_list)

    qmv = np.quantile(mv_arr, np.linspace(0, 1, 9))
    xm = []
    for arr, st, lbl in [
        (d_b2, st_b2, f"vs Bayes-D2 (wins {100*(d_b2<0).mean():.1f}% movies)"),
        (d_p4, st_ppb, f"vs PP-Bip N=4 (wins {100*(d_p4<0).mean():.1f}% movies)"),
        (d_m4, st_mf, f"vs MFLD N=4 (wins {100*(d_m4<0).mean():.1f}% movies)"),
    ]:
        xs_c, med_c, lo_c, hi_c = [], [], [], []
        for k in range(8):
            mk = (mv_arr >= qmv[k]) & (mv_arr <= qmv[k + 1] if k == 7 else mv_arr < qmv[k + 1])
            xs_c.append(float(np.median(mv_arr[mk])))
            med_c.append(float(np.median(arr[mk])))
            lo_c.append(float(np.quantile(arr[mk], 0.25)))
            hi_c.append(float(np.quantile(arr[mk], 0.75)))
        ax.fill_between(xs_c, lo_c, hi_c, color=st.color, alpha=0.14)
        ax.plot(xs_c, med_c, color=st.color, ls=st.linestyle, marker=st.marker, lw=2.0, ms=4.8, label=lbl)

    ax.axhline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Movie Empirical Rating Variance (Binned Octiles)")
    ax.set_ylabel("Per-Movie ΔNLL = STRIDE − Baseline  (< 0: STRIDE wins)")
    ax.set_title("(c) Per-Movie Gains vs. Polarizingness (λ = n, N = 4)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    fig.tight_layout()
    out = FIG / "fig_stride_2_performance_and_calibration.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def make_fig3_cross_regime_summary() -> Path:
    """Restyled 3-panel cross-regime summary using canonical STRIDE / PP-MCMC styling."""
    apply_pub_style(font_size=9.5)
    summary = json.loads((RES / "movielens_v2_complete_summary.json").read_text())

    st_str = style_for("stride")
    st_ppb = style_for("pp_bip")
    st_ppj = style_for("pp_joint")
    st_mf = style_for("mfld")
    st_b2 = style_for("bayes_d2")
    st_bf = style_for("bayes_d2_flex")
    st_b10 = style_for("bayes_d10_flex")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)
    w = 0.36

    # Panel A: 5-seed N=1 vs N=16 at lam=sqrt(np)
    ax = axes[0]
    specs = [("efp", st_str), ("ps_bip", st_ppb), ("ps_joint", st_ppj), ("mfld", st_mf)]
    x = np.arange(len(specs))
    cols = [st.color for _, st in specs]
    n1_m = [summary["multiseed_5seed_N1_T20k"][f"{k}_N1_T20k"]["test_nll"]["mean"] for k, _ in specs]
    n1_s = [summary["multiseed_5seed_N1_T20k"][f"{k}_N1_T20k"]["test_nll"]["sd"] for k, _ in specs]
    n16_m = [summary["multiseed_5seed_N16_T20k"][f"{k}_N16_T20k"]["test_nll"]["mean"] for k, _ in specs]
    n16_s = [summary["multiseed_5seed_N16_T20k"][f"{k}_N16_T20k"]["test_nll"]["sd"] for k, _ in specs]

    ax.bar(x - w/2, n1_m, width=w, yerr=n1_s, capsize=3, color=cols, alpha=0.95, edgecolor="black", lw=0.6, label="N = 1 (5 seeds)")
    ax.bar(x + w/2, n16_m, width=w, yerr=n16_s, capsize=3, color=cols, alpha=0.42, hatch="//", edgecolor="black", lw=0.6, label="N = 16 (5 seeds)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_same"]["test_nll"]["mean"], color=st_b2.color, ls="--", lw=1.2, label="Bayes-D2 (1.322)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_flex"]["test_nll"]["mean"], color=st_bf.color, ls=":", lw=1.3, label="Bayes-D2-Flex (1.211)")
    ax.set_xticks(x)
    ax.set_xticklabels([st.short_label for _, st in specs])
    ax.set_ylim(1.15, 1.375)
    ax.set_ylabel("Held-Out Test NLL ↓")
    ax.set_title("(a) 5-Seed Matched T=20k (λ = √(np))")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    for xi, v1, v16 in zip(x, n1_m, n16_m):
        ax.text(xi - w/2, v1 + 0.0045, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + w/2, v16 + 0.0045, f"{v16:.3f}", ha="center", va="bottom", fontsize=7.2)

    # Panel B: Seed 0 N-scaling of D_L (lam=sqrt(np))
    ax = axes[1]
    Ns = [1, 4, 8, 16]
    dl_efp = [
        summary["multiseed_5seed_N1_T20k"]["efp_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["efp_N4_T20k"]["dl_vs_efp_n16"],
        1.04e-5,
        6.074e-6,
    ]
    dl_psb = [
        summary["multiseed_5seed_N1_T20k"]["ps_bip_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["ps_bip_N4_T20k"]["dl_vs_efp_n16"],
        8.44e-4,
        summary["multiseed_5seed_N16_T20k"]["ps_bip_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    dl_psj = [
        summary["multiseed_5seed_N1_T20k"]["ps_joint_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["ps_joint_N4_T20k"]["dl_vs_efp_n16"],
        1.27e-3,
        summary["multiseed_5seed_N16_T20k"]["ps_joint_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    dl_mf = [
        summary["multiseed_5seed_N1_T20k"]["mfld_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["mfld_N4_T20k"]["dl_vs_efp_n16"],
        8.42e-4,
        summary["multiseed_5seed_N16_T20k"]["mfld_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    for vals, st, lbl in [
        (dl_efp, st_str, f"{st_str.label} (zero 1/N bias)"),
        (dl_psb, st_ppb, st_ppb.label),
        (dl_psj, st_ppj, st_ppj.label),
        (dl_mf, st_mf, f"{st_mf.label} (h=0.10)"),
    ]:
        ax.loglog(Ns, vals, color=st.color, ls=st.linestyle, marker=st.marker, lw=st.linewidth, ms=5.5, label=lbl)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Particle count N (log scale)")
    ax.set_ylabel(r"Dual Bregman Error $D_L(\bar z \Vert z_{\mathrm{ref}})$ ↓")
    ax.set_title("(b) Fixed-Point Error Scaling (Seed 0, λ = √(np))")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel C: 5-seed N=4 vs N=16 at lam=n
    ax = axes[2]
    l4 = summary["multiseed_5seed_lam1p0n_N4_T20k"]
    l16 = summary["multiseed_5seed_lam1p0n_N16_T20k"]
    c_specs = [("efp", st_str), ("ps_bip", st_ppb), ("mfld", st_mf), ("ps_joint", st_ppj)]
    xc = np.arange(len(c_specs))
    c_cols = [st.color for _, st in c_specs]
    l4_m = [l4[f"{k}_N4_T20k"]["test_nll"]["mean"] for k, _ in c_specs]
    l4_s = [l4[f"{k}_N4_T20k"]["test_nll"]["sd"] for k, _ in c_specs]
    l16_m = [l16[f"{k}_N16_T20k"]["test_nll"]["mean"] for k, _ in c_specs]
    l16_s = [l16[f"{k}_N16_T20k"]["test_nll"]["sd"] for k, _ in c_specs]

    ax.bar(xc - w/2, l4_m, width=w, yerr=l4_s, capsize=3, color=c_cols, alpha=0.95, edgecolor="black", lw=0.6, label="N = 4 (5 seeds)")
    ax.bar(xc + w/2, l16_m, width=w, yerr=l16_s, capsize=3, color=c_cols, alpha=0.42, hatch="//", edgecolor="black", lw=0.6, label="N = 16 (5 seeds)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_flex"]["test_nll"]["mean"], color=st_bf.color, ls=":", lw=1.3, label="Bayes-D2-Flex (1.211)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D10_flex"]["test_nll"]["mean"], color=st_b10.color, ls="--", lw=1.2, label="Bayes-D10-Flex (1.178)")
    ax.set_xticks(xc)
    ax.set_xticklabels([st.short_label for _, st in c_specs])
    ax.set_ylim(1.150, 1.233)
    ax.set_ylabel("Held-Out Test NLL ↓")
    ax.set_title("(c) 5-Seed Matched T=20k (λ = n)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    for xi, v4, v16 in zip(xc, l4_m, l16_m):
        ax.text(xi - w/2, v4 + 0.0028, f"{v4:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if xi == 0 else "normal")
        ax.text(xi + w/2, v16 + 0.0028, f"{v16:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if xi == 0 else "normal")

    fig.tight_layout()
    out = FIG / "fig_stride_3_cross_regime_summary.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def make_fig4_convergence_traces() -> Path | None:
    """2x2 Convergence & Wall-Clock Traces (Seed 0, lambda=n, matched N=4, T=20k)."""
    trace_path = RES / "seed0/lam1_matched_N4/trace_N4_T20k.json"
    if not trace_path.exists():
        print(f"Skipping Fig 4 (trace file not found yet: {trace_path})")
        return None

    apply_pub_style(font_size=9.5)
    data = json.loads(trace_path.read_text())
    solvers = data["solvers"]

    # Seed 0 Bayes reference NLLs
    b_d2f = json.loads((RES / "seed0/baseline_bayes_D2_flex.json").read_text())["test_eval"]["nll"]
    b_d10f = json.loads((RES / "seed0/baseline_bayes_D10_flex.json").read_text())["test_eval"]["nll"]

    specs = [
        ("stride", style_for("stride"), "STRIDE (N=4)"),
        ("pp_bip", style_for("pp_bip"), "PP-MCMC-Bip (N=4)"),
        ("pp_joint", style_for("pp_joint"), "PP-MCMC-Joint (N=4)"),
        ("mfld", style_for("mfld"), "MFLD (N=4, h=0.10)"),
    ]
    st_bf = style_for("bayes_d2_flex")
    st_b10 = style_for("bayes_d10_flex")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=220)
    fig.subplots_adjust(top=0.865, bottom=0.08, left=0.075, right=0.975, hspace=0.33, wspace=0.22)

    ax_it, ax_wc = axes[0, 0], axes[0, 1]
    ax_dl, ax_cov = axes[1, 0], axes[1, 1]

    # Collect final MFLD NLL to mark STRIDE wall-clock crossover
    mfld_rows = solvers["mfld"]["trace"]
    mfld_final_nll = mfld_rows[-1]["tail_nll"]
    mfld_final_wall = mfld_rows[-1]["wall_s"]
    stride_rows = solvers["stride"]["trace"]
    cross_wall = None
    for i in range(1, len(stride_rows)):
        y0, y1 = stride_rows[i - 1]["tail_nll"], stride_rows[i]["tail_nll"]
        if y0 > mfld_final_nll >= y1:
            t0, t1 = stride_rows[i - 1]["wall_s"], stride_rows[i]["wall_s"]
            frac = (y0 - mfld_final_nll) / max(y0 - y1, 1e-12)
            cross_wall = t0 + frac * (t1 - t0)
            break

    for slug, st, lbl in specs:
        rows = solvers[slug]["trace"]
        # Drop step=0 (raw prior init NLL~1.61) for panels a/b/d readability; keep step>=100
        pts = [r for r in rows if r["step"] >= 200]
        steps = np.array([r["step"] for r in pts], dtype=float) / 1000.0
        walls = np.array([r["wall_s"] for r in pts], dtype=float)
        nlls = np.array([r["tail_nll"] for r in pts], dtype=float)
        dls = np.array([r["tail_dl"] for r in pts], dtype=float)
        covs = np.array([r["tail_cov80"] for r in pts], dtype=float)

        lw = 2.4 if slug == "stride" else 1.8
        zord = 5 if slug == "stride" else 3
        me = max(1, len(pts) // 10)

        ax_it.plot(steps, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me, ms=4.5, lw=lw, label=lbl, zorder=zord)
        ax_wc.plot(walls, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me, ms=4.5, lw=lw, zorder=zord)
        ax_dl.semilogy(steps, dls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me, ms=4.5, lw=lw, zorder=zord)
        ax_cov.plot(steps, covs, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me, ms=4.5, lw=lw, zorder=zord)

    # Panel (a): Test NLL vs Iteration
    ax_it.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.3, label=f"Bayes-D2-Flex ({b_d2f:.3f})")
    ax_it.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.2, label=f"Bayes-D10-Flex ({b_d10f:.3f})")
    ax_it.axvline(2.0, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_it.axvline(8.0, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_it.text(2.2, 1.246, "λ ramp\nends", fontsize=7.2, color="#666666", va="top")
    ax_it.text(8.2, 1.246, "adapt\nfrozen", fontsize=7.2, color="#666666", va="top")
    ax_it.set_xlim(0, 20.5)
    ax_it.set_ylim(1.155, 1.252)
    ax_it.set_xlabel("Sweep Iteration $t$ (×1,000)")
    ax_it.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_it.set_title("(a) Test NLL vs. Iteration $t$")
    ax_it.grid(True, alpha=0.25)

    # Panel (b): Test NLL vs Wall-Clock Seconds
    ax_wc.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.3)
    ax_wc.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.2)
    if cross_wall is not None:
        ax_wc.scatter([cross_wall], [mfld_final_nll], color=style_for("stride").color, s=55, zorder=7, edgecolor="white", lw=1.0)
        ax_wc.annotate(
            f"STRIDE beats final MFLD\nat {cross_wall:.0f}s (vs MFLD {mfld_final_wall:.0f}s)",
            xy=(cross_wall, mfld_final_nll),
            xytext=(52, 1.224),
            fontsize=7.8,
            arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0, connectionstyle="arc3,rad=0.14"),
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    ax_wc.set_ylim(1.155, 1.252)
    ax_wc.set_xlabel("Pure GPU Wall-Clock Time [seconds]")
    ax_wc.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_wc.set_title("(b) Test NLL vs. Wall-Clock Time")
    ax_wc.grid(True, alpha=0.25)

    # Panel (c): Dual Bregman Error D_L vs Iteration
    ax_dl.axvline(2.0, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_dl.axvline(8.0, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_dl.set_xlim(0, 20.5)
    ax_dl.set_xlabel("Sweep Iteration $t$ (×1,000)")
    ax_dl.set_ylabel(r"Dual Error $D_L(\bar z_t \Vert z_{\mathrm{STRIDE},16})$ ↓ (log)")
    ax_dl.set_title("(c) Dual Fixed-Point Convergence vs. Iteration")
    ax_dl.grid(True, which="both", alpha=0.25)

    # Panel (d): Cov80 vs Iteration
    ax_cov.axhline(0.80, color="black", ls="--", lw=1.1, alpha=0.75, label="Nominal 80%")
    ax_cov.axvline(2.0, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_cov.axvline(8.0, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_cov.set_xlim(0, 20.5)
    ax_cov.set_ylim(0.755, 0.855)
    ax_cov.set_xlabel("Sweep Iteration $t$ (×1,000)")
    ax_cov.set_ylabel("Running-Tail 80% Coverage (Cov80)")
    ax_cov.set_title("(d) Calibration Trajectory (Cov80) vs. Iteration")
    ax_cov.grid(True, alpha=0.25)
    ax_cov.legend(loc="lower right", fontsize=7.8)

    handles, labels = ax_it.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.942),
        ncol=6, frameon=True, fontsize=8.3, handlelength=2.2, columnspacing=1.2,
    )
    fig.suptitle(
        "MovieLens-1M Convergence & Wall-Clock Traces (Seed 0, λ = n, Matched N = 4, T = 20,000 Sweeps)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    out = FIG / "fig_stride_4_convergence_traces.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def make_fig5_fitting_speed() -> Path | None:
    """Dedicated 2x2 Wall-Clock Fitting Speed Plot (Seed 0, lambda=n, N=4, T=20k):
       Top row: Log wall-clock seconds (0.4s -> 300s) for Test NLL and Cov80
       Bottom row: Linear wall-clock seconds (0s -> 275s) for Test NLL and Cov80
    """
    trace_path = RES / "seed0/lam1_matched_N4/trace_N4_T20k.json"
    if not trace_path.exists():
        print(f"Skipping Fig 5 (trace file not found: {trace_path})")
        return None

    apply_pub_style(font_size=9.5)
    data = json.loads(trace_path.read_text())
    solvers = data["solvers"]

    b_d2f = json.loads((RES / "seed0/baseline_bayes_D2_flex.json").read_text())["test_eval"]["nll"]
    b_d10f = json.loads((RES / "seed0/baseline_bayes_D10_flex.json").read_text())["test_eval"]["nll"]

    specs = [
        ("stride", style_for("stride"), "STRIDE (N=4)"),
        ("pp_bip", style_for("pp_bip"), "PP-MCMC-Bip (N=4)"),
        ("pp_joint", style_for("pp_joint"), "PP-MCMC-Joint (N=4)"),
        ("mfld", style_for("mfld"), "MFLD (N=4, h=0.10)"),
    ]
    st_bf = style_for("bayes_d2_flex")
    st_b10 = style_for("bayes_d10_flex")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=220)
    fig.subplots_adjust(top=0.865, bottom=0.08, left=0.075, right=0.975, hspace=0.34, wspace=0.22)
    ax_nll_log, ax_cov_log = axes[0, 0], axes[0, 1]
    ax_nll_lin, ax_cov_lin = axes[1, 0], axes[1, 1]

    # Compute exact STRIDE crossover wall-clock times (vs final MFLD and vs Bayes-D10-Flex)
    mfld_rows = solvers["mfld"]["trace"]
    mfld_final_nll = mfld_rows[-1]["tail_nll"]
    mfld_final_wall = mfld_rows[-1]["wall_s"]
    stride_rows = solvers["stride"]["trace"]

    def _find_cross(rows, thresh):
        for i in range(1, len(rows)):
            y0, y1 = rows[i - 1]["tail_nll"], rows[i]["tail_nll"]
            if y0 > thresh >= y1:
                t0, t1 = rows[i - 1]["wall_s"], rows[i]["wall_s"]
                return t0 + ((y0 - thresh) / max(y0 - y1, 1e-12)) * (t1 - t0)
        return None

    cross_mfld = _find_cross(stride_rows, mfld_final_nll)
    cross_d10 = _find_cross(stride_rows, b_d10f)

    for slug, st, lbl in specs:
        rows = solvers[slug]["trace"]
        pts = [r for r in rows if r["step"] >= 100]  # all 58 non-zero checkpoints (0.4s..269s)
        walls = np.array([r["wall_s"] for r in pts], dtype=float)
        nlls = np.array([r["tail_nll"] for r in pts], dtype=float)
        covs = np.array([r["tail_cov80"] for r in pts], dtype=float)

        lw = 2.4 if slug == "stride" else 1.85
        zord = 5 if slug == "stride" else 3
        me_log = [0, 2, 4, 7, 11, 16, 24, 35, 47, len(pts) - 1]
        me_lin = max(1, len(pts) // 9)

        ax_nll_log.semilogx(walls, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_log, ms=4.8, lw=lw, label=lbl, zorder=zord)
        ax_cov_log.semilogx(walls, covs, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_log, ms=4.8, lw=lw, zorder=zord)

        ax_nll_lin.plot(walls, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_lin, ms=4.6, lw=lw, zorder=zord)
        ax_cov_lin.plot(walls, covs, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_lin, ms=4.6, lw=lw, zorder=zord)

        # Mark final 20k endpoint clearly on linear panels
        ax_nll_lin.scatter([walls[-1]], [nlls[-1]], color=st.color, s=36, zorder=zord + 1, edgecolor="white", lw=0.7)
        ax_cov_lin.scatter([walls[-1]], [covs[-1]], color=st.color, s=36, zorder=zord + 1, edgecolor="white", lw=0.7)

    # Panel (a): Test NLL vs Log Wall-Clock Seconds
    ax_nll_log.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.35, label=f"Bayes-D2-Flex ({b_d2f:.3f})")
    ax_nll_log.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.25, label=f"Bayes-D10-Flex ({b_d10f:.3f})")
    if cross_mfld is not None:
        ax_nll_log.scatter([cross_mfld], [mfld_final_nll], color=style_for("stride").color, s=62, zorder=7, edgecolor="white", lw=1.0)
        ax_nll_log.annotate(
            f"Beats final MFLD\n({cross_mfld:.0f}s vs {mfld_final_wall:.0f}s)",
            xy=(cross_mfld, mfld_final_nll),
            xytext=(24, 1.242),
            fontsize=7.7,
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.95, connectionstyle="arc3,rad=0.14"),
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    if cross_d10 is not None:
        ax_nll_log.scatter([cross_d10], [b_d10f], color=style_for("stride").color, s=50, zorder=7, edgecolor="white", lw=0.9)
        ax_nll_log.annotate(
            f"Beats Bayes-D10-Flex\nat {cross_d10:.0f}s",
            xy=(cross_d10, b_d10f),
            xytext=(0.50, 1.160),
            fontsize=7.5,
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9, connectionstyle="arc3,rad=-0.10"),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    ax_nll_log.set_xlim(0.35, 330)
    ax_nll_log.set_ylim(1.155, 1.290)
    ax_nll_log.set_xlabel("Pure GPU Wall-Clock Time [seconds, log scale]")
    ax_nll_log.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_nll_log.set_title("(a) Test NLL vs. Wall-Clock Time (Log Scale: Early Transient → Converged)")
    ax_nll_log.grid(True, which="both", alpha=0.24)

    # Panel (b): Cov80 vs Log Wall-Clock Seconds
    ax_cov_log.axhline(0.80, color="black", ls="--", lw=1.1, alpha=0.75, label="Nominal 80%")
    ax_cov_log.set_xlim(0.35, 330)
    ax_cov_log.set_ylim(0.710, 0.845)
    ax_cov_log.set_xlabel("Pure GPU Wall-Clock Time [seconds, log scale]")
    ax_cov_log.set_ylabel("Running-Tail 80% Coverage (Cov80)")
    ax_cov_log.set_title("(b) Calibration (Cov80) vs. Wall-Clock Time (Log Scale)")
    ax_cov_log.grid(True, which="both", alpha=0.24)
    ax_cov_log.legend(loc="lower right", fontsize=8.0)

    # Panel (c): Test NLL vs Linear Wall-Clock Seconds (zoomed on working region)
    ax_nll_lin.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.35)
    ax_nll_lin.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.25)
    ax_nll_lin.set_xlim(-5, 298)
    ax_nll_lin.set_ylim(1.156, 1.224)
    ax_nll_lin.set_xlabel("Pure GPU Wall-Clock Time [seconds, linear scale]")
    ax_nll_lin.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_nll_lin.set_title("(c) Test NLL vs. Wall-Clock Time (Linear Scale, Zoomed)")
    ax_nll_lin.grid(True, alpha=0.25)
    # Crisp non-overlapping endpoint labels
    ax_nll_lin.text(271, 1.1636, "1.164", color=style_for("stride").color, fontsize=7.8, fontweight="bold", va="center")
    ax_nll_lin.text(272, 1.1856, "1.186", color=style_for("pp_bip").color, fontsize=7.6, va="center")
    ax_nll_lin.text(250, 1.1916, "1.190", color=style_for("pp_joint").color, fontsize=7.6, va="bottom")
    ax_nll_lin.annotate(
        f"MFLD ends ({mfld_final_wall:.0f}s, {mfld_final_nll:.3f})",
        xy=(mfld_final_wall, mfld_final_nll),
        xytext=(92, 1.2025),
        fontsize=7.5,
        color=style_for("mfld").color,
        arrowprops=dict(arrowstyle="->", color=style_for("mfld").color, lw=0.9, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E0C0D0", alpha=0.94),
    )

    # Panel (d): Cov80 vs Linear Wall-Clock Seconds
    ax_cov_lin.axhline(0.80, color="black", ls="--", lw=1.1, alpha=0.75, label="Nominal 80%")
    ax_cov_lin.set_xlim(-5, 298)
    ax_cov_lin.set_ylim(0.778, 0.840)
    ax_cov_lin.set_xlabel("Pure GPU Wall-Clock Time [seconds, linear scale]")
    ax_cov_lin.set_ylabel("Running-Tail 80% Coverage (Cov80)")
    ax_cov_lin.set_title("(d) Calibration (Cov80) vs. Wall-Clock Time (Linear Scale)")
    ax_cov_lin.grid(True, alpha=0.25)
    ax_cov_lin.legend(loc="lower right", fontsize=8.0)
    ax_cov_lin.text(271, 0.8234, "0.823", color=style_for("stride").color, fontsize=7.8, fontweight="bold", va="center")
    ax_cov_lin.text(272, 0.8062, "0.805", color=style_for("pp_bip").color, fontsize=7.6, va="bottom")
    ax_cov_lin.annotate(
        "0.803",
        xy=(246.0, 0.8032),
        xytext=(240, 0.7935),
        fontsize=7.6,
        color=style_for("pp_joint").color,
        arrowprops=dict(arrowstyle="->", color=style_for("pp_joint").color, lw=0.8),
    )
    ax_cov_lin.annotate(
        "MFLD (0.803)",
        xy=(mfld_final_wall, mfld_rows[-1]["tail_cov80"]),
        xytext=(92, 0.8125),
        fontsize=7.5,
        color=style_for("mfld").color,
        arrowprops=dict(arrowstyle="->", color=style_for("mfld").color, lw=0.85, connectionstyle="arc3,rad=0.14"),
    )

    handles, labels = ax_nll_log.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.942),
        ncol=6, frameon=True, fontsize=8.3, handlelength=2.2, columnspacing=1.2,
    )
    fig.suptitle(
        "MovieLens-1M Fitting Speed (Seed 0, λ = n, Matched N = 4, T = 20,000 Sweeps, 59 Checkpoints)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    out = FIG / "fig_stride_5_fitting_speed.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def make_fig6_fitting_speed_iters() -> Path | None:
    """Dedicated 2x2 Iteration-Axis Fitting Speed Plot (Seed 0, lambda=n, N=4, T=20k):
       Top row: Log sweep iteration t (100 -> 20,000) for Test NLL and Cov80
       Bottom row: Linear sweep iteration t (0 -> 20,000) for Test NLL and Cov80
    """
    trace_path = RES / "seed0/lam1_matched_N4/trace_N4_T20k.json"
    if not trace_path.exists():
        print(f"Skipping Fig 6 (trace file not found: {trace_path})")
        return None

    apply_pub_style(font_size=9.5)
    data = json.loads(trace_path.read_text())
    solvers = data["solvers"]

    b_d2f = json.loads((RES / "seed0/baseline_bayes_D2_flex.json").read_text())["test_eval"]["nll"]
    b_d10f = json.loads((RES / "seed0/baseline_bayes_D10_flex.json").read_text())["test_eval"]["nll"]

    specs = [
        ("stride", style_for("stride"), "STRIDE (N=4)"),
        ("pp_bip", style_for("pp_bip"), "PP-MCMC-Bip (N=4)"),
        ("pp_joint", style_for("pp_joint"), "PP-MCMC-Joint (N=4)"),
        ("mfld", style_for("mfld"), "MFLD (N=4, h=0.10)"),
    ]
    st_bf = style_for("bayes_d2_flex")
    st_b10 = style_for("bayes_d10_flex")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=220)
    fig.subplots_adjust(top=0.865, bottom=0.08, left=0.075, right=0.975, hspace=0.34, wspace=0.22)
    ax_nll_log, ax_cov_log = axes[0, 0], axes[0, 1]
    ax_nll_lin, ax_cov_lin = axes[1, 0], axes[1, 1]

    mfld_final_nll = solvers["mfld"]["trace"][-1]["tail_nll"]
    stride_rows = solvers["stride"]["trace"]

    def _find_cross_step(rows, thresh):
        for i in range(1, len(rows)):
            y0, y1 = rows[i - 1]["tail_nll"], rows[i]["tail_nll"]
            if y0 > thresh >= y1:
                s0, s1 = rows[i - 1]["step"], rows[i]["step"]
                return s0 + ((y0 - thresh) / max(y0 - y1, 1e-12)) * (s1 - s0)
        return None

    cross_mfld_step = _find_cross_step(stride_rows, mfld_final_nll)
    cross_d10_step = _find_cross_step(stride_rows, b_d10f)

    for slug, st, lbl in specs:
        rows = solvers[slug]["trace"]
        pts = [r for r in rows if r["step"] >= 100]  # all 58 non-zero checkpoints (100..20,000)
        steps = np.array([r["step"] for r in pts], dtype=float)
        steps_k = steps / 1000.0
        nlls = np.array([r["tail_nll"] for r in pts], dtype=float)
        covs = np.array([r["tail_cov80"] for r in pts], dtype=float)

        lw = 2.4 if slug == "stride" else 1.85
        zord = 5 if slug == "stride" else 3
        me_log = [0, 2, 4, 7, 11, 16, 24, 35, 47, len(pts) - 1]
        me_lin = max(1, len(pts) // 9)

        ax_nll_log.semilogx(steps, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_log, ms=4.8, lw=lw, label=lbl, zorder=zord)
        ax_cov_log.semilogx(steps, covs, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_log, ms=4.8, lw=lw, zorder=zord)

        ax_nll_lin.plot(steps_k, nlls, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_lin, ms=4.6, lw=lw, zorder=zord)
        ax_cov_lin.plot(steps_k, covs, color=st.color, ls=st.linestyle, marker=st.marker, markevery=me_lin, ms=4.6, lw=lw, zorder=zord)

        ax_nll_lin.scatter([steps_k[-1]], [nlls[-1]], color=st.color, s=36, zorder=zord + 1, edgecolor="white", lw=0.7)
        ax_cov_lin.scatter([steps_k[-1]], [covs[-1]], color=st.color, s=36, zorder=zord + 1, edgecolor="white", lw=0.7)

    # Panel (a): Test NLL vs Log Iteration
    ax_nll_log.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.35, label=f"Bayes-D2-Flex ({b_d2f:.3f})")
    ax_nll_log.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.25, label=f"Bayes-D10-Flex ({b_d10f:.3f})")
    ax_nll_log.axvline(2000, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_nll_log.axvline(8000, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_nll_log.text(2150, 1.284, "λ ramp\nends", fontsize=7.2, color="#666666", va="top")
    ax_nll_log.text(8500, 1.284, "adapt\nfrozen", fontsize=7.2, color="#666666", va="top")
    if cross_mfld_step is not None:
        ax_nll_log.scatter([cross_mfld_step], [mfld_final_nll], color=style_for("stride").color, s=62, zorder=7, edgecolor="white", lw=1.0)
        ax_nll_log.annotate(
            f"Beats final MFLD\n(t≈{cross_mfld_step:.0f} vs 20k)",
            xy=(cross_mfld_step, mfld_final_nll),
            xytext=(2350, 1.236),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.95, connectionstyle="arc3,rad=0.14"),
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    if cross_d10_step is not None:
        ax_nll_log.scatter([cross_d10_step], [b_d10f], color=style_for("stride").color, s=50, zorder=7, edgecolor="white", lw=0.9)
        ax_nll_log.annotate(
            f"Beats Bayes-D10-Flex\nat t≈{cross_d10_step:.0f}",
            xy=(cross_d10_step, b_d10f),
            xytext=(115, 1.160),
            fontsize=7.5,
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9, connectionstyle="arc3,rad=-0.10"),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    ax_nll_log.set_xlim(85, 24000)
    ax_nll_log.set_ylim(1.155, 1.290)
    ax_nll_log.set_xlabel("Sweep Iteration $t$ [log scale]")
    ax_nll_log.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_nll_log.set_title("(a) Test NLL vs. Iteration $t$ (Log Scale: Early Transient → Converged)")
    ax_nll_log.grid(True, which="both", alpha=0.24)

    # Panel (b): Cov80 vs Log Iteration
    ax_cov_log.axhline(0.80, color="black", ls="--", lw=1.1, alpha=0.75, label="Nominal 80%")
    ax_cov_log.axvline(2000, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_cov_log.axvline(8000, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_cov_log.set_xlim(85, 24000)
    ax_cov_log.set_ylim(0.710, 0.845)
    ax_cov_log.set_xlabel("Sweep Iteration $t$ [log scale]")
    ax_cov_log.set_ylabel("Running-Tail 80% Coverage (Cov80)")
    ax_cov_log.set_title("(b) Calibration (Cov80) vs. Iteration $t$ (Log Scale)")
    ax_cov_log.grid(True, which="both", alpha=0.24)
    ax_cov_log.legend(loc="lower right", fontsize=8.0)

    # Panel (c): Test NLL vs Linear Iteration
    ax_nll_lin.axhline(b_d2f, color=st_bf.color, ls=":", lw=1.35)
    ax_nll_lin.axhline(b_d10f, color=st_b10.color, ls="--", lw=1.25)
    ax_nll_lin.axvline(2.0, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_nll_lin.axvline(8.0, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_nll_lin.text(2.2, 1.221, "λ ramp\nends", fontsize=7.1, color="#666666", va="top")
    ax_nll_lin.text(8.2, 1.221, "adapt\nfrozen", fontsize=7.1, color="#666666", va="top")
    ax_nll_lin.set_xlim(-0.3, 22.8)
    ax_nll_lin.set_ylim(1.156, 1.224)
    ax_nll_lin.set_xlabel("Sweep Iteration $t$ (×1,000, linear scale)")
    ax_nll_lin.set_ylabel("Running-Tail Held-Out Test NLL ↓")
    ax_nll_lin.set_title("(c) Test NLL vs. Iteration $t$ (Linear Scale, Zoomed)")
    ax_nll_lin.grid(True, alpha=0.25)
    ax_nll_lin.text(20.35, 1.1636, "1.164", color=style_for("stride").color, fontsize=7.8, fontweight="bold", va="center")
    ax_nll_lin.text(20.35, 1.1904, "1.190", color=style_for("pp_joint").color, fontsize=7.6, va="center")
    ax_nll_lin.text(20.35, 1.1862, "1.186", color=style_for("pp_bip").color, fontsize=7.6, va="bottom")
    ax_nll_lin.text(20.35, 1.1846, "1.185", color=style_for("mfld").color, fontsize=7.6, va="top")

    # Panel (d): Cov80 vs Linear Iteration
    ax_cov_lin.axhline(0.80, color="black", ls="--", lw=1.1, alpha=0.75, label="Nominal 80%")
    ax_cov_lin.axvline(2.0, color="#999999", ls=":", lw=0.9, alpha=0.8)
    ax_cov_lin.axvline(8.0, color="#999999", ls="--", lw=0.9, alpha=0.7)
    ax_cov_lin.set_xlim(-0.3, 22.8)
    ax_cov_lin.set_ylim(0.778, 0.840)
    ax_cov_lin.set_xlabel("Sweep Iteration $t$ (×1,000, linear scale)")
    ax_cov_lin.set_ylabel("Running-Tail 80% Coverage (Cov80)")
    ax_cov_lin.set_title("(d) Calibration (Cov80) vs. Iteration $t$ (Linear Scale)")
    ax_cov_lin.grid(True, alpha=0.25)
    ax_cov_lin.legend(loc="lower right", fontsize=8.0)
    ax_cov_lin.text(20.35, 0.8234, "0.823", color=style_for("stride").color, fontsize=7.8, fontweight="bold", va="center")
    ax_cov_lin.text(20.35, 0.8068, "0.805", color=style_for("pp_bip").color, fontsize=7.6, va="bottom")
    ax_cov_lin.text(20.35, 0.8033, "0.803", color=style_for("mfld").color, fontsize=7.5, va="center")
    ax_cov_lin.annotate(
        "0.803",
        xy=(20.0, 0.8032),
        xytext=(19.2, 0.7935),
        fontsize=7.5,
        color=style_for("pp_joint").color,
        arrowprops=dict(arrowstyle="->", color=style_for("pp_joint").color, lw=0.8),
    )

    handles, labels = ax_nll_log.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.942),
        ncol=6, frameon=True, fontsize=8.3, handlelength=2.2, columnspacing=1.2,
    )
    fig.suptitle(
        "MovieLens-1M Fitting Speed by Iteration (Seed 0, λ = n, Matched N = 4, T = 20,000 Sweeps, 59 Checkpoints)",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    out = FIG / "fig_stride_6_fitting_speed_iters.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def main() -> None:
    ds = load_movielens_1m(seed=0)
    make_fig1_fit_anatomy(ds)
    make_fig2_perf_and_calibration(ds)
    make_fig3_cross_regime_summary()
    make_fig4_convergence_traces()
    make_fig5_fitting_speed()
    make_fig6_fitting_speed_iters()


if __name__ == "__main__":
    main()
