"""Generate complete MovieLens-1M evaluation tables, paired-bootstrap matrix,
collaborative-filtering anatomy, publication figures (PNG + PDF), and markdown report (§4.2).
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import (
    collaborative_filtering_anatomy,
    compute_all_pairs_bootstrap,
    evaluate_predictions,
)
from pro_efp.movielens.model import DEFAULT_SIGMA0, ordinal_all_class_probs


RES_ROOT = Path("results/movielens")
FIG_DIR = Path("figures/movielens")
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("reports/movielens_1m_pro_efp_report.md")
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text()) if path.exists() else None


def _collect_seed0_methods(ds) -> Tuple[Dict[str, dict], Dict[str, np.ndarray]]:
    """Load all completed Seed-0 methods and their saved P_test arrays (n_test x 5)."""
    s0 = RES_ROOT / "seed0"
    cert = s0 / "cert"
    lam_sel = _load_json(s0 / "phase0_lambda_selection.json")
    lam_val = float(lam_sel["selected_lam_val_over_n"]) if lam_sel else 1.0
    alpha_tb = lam_val if lam_val < 0.999 else 0.5

    specs: List[Tuple[str, Path, Path, str]] = [
        ("MAP", s0 / "phase0_map.json", s0 / "map_and_metric.npz", "P_test"),
        ("Bayes-10", s0 / "bayes10.json", s0 / "bayes10_probs.npz", "P_test"),
        ("Bayes-20", s0 / "bayes20.json", s0 / "bayes20_probs.npz", "P_test"),
        ("Bayes-10-Flex", s0 / "bayes10_flex.json", s0 / "bayes10_flex_probs.npz", "P_test"),
        (
            f"Tempered-Bayes-10 (a={alpha_tb:g})",
            s0 / f"tempered_bayes10_a{alpha_tb:g}.json",
            s0 / f"tempered_bayes10_a{alpha_tb:g}_probs.npz",
            "P_test",
        ),
    ]

    lam_list = [1.0] if abs(lam_val - 1.0) < 1e-6 else [lam_val, 1.0]
    for lam in lam_list:
        ltag = f"lam{lam:g}"
        specs.extend([
            (f"Block-EFP N=32 cloud (lam/n={lam:g})", s0 / f"block_efp_N32_T20k_{ltag}.json", s0 / f"block_efp_N32_T20k_{ltag}.npz", "P_test"),
            (f"Block-EFP N=32 Q_zbar NRPT (lam/n={lam:g})", cert / f"block_nrpt_block_efp_N32_T20k_{ltag}_z_bar.json", cert / f"block_nrpt_block_efp_N32_T20k_{ltag}_z_bar.npz", "P_test"),
            (f"Block-EFP N=32 Q_zbar PriorBG (lam/n={lam:g})", cert / f"prior_bg_block_efp_N32_T20k_{ltag}_z_bar.json", cert / f"prior_bg_block_efp_N32_T20k_{ltag}_z_bar.npz", "P_test"),
            (f"MFLD N=32 cloud (lam/n={lam:g})", s0 / f"mfld_N32_T20k_{ltag}.json", s0 / f"mfld_N32_T20k_{ltag}.npz", "P_test"),
            (f"MFLD N=32 Q_zbar NRPT (lam/n={lam:g})", cert / f"block_nrpt_mfld_N32_T20k_{ltag}_z_bar.json", cert / f"block_nrpt_mfld_N32_T20k_{ltag}_z_bar.npz", "P_test"),
            (f"PS-MCMC-Block N=32 (lam/n={lam:g})", s0 / f"ps_mcmc_block_N32_T8k_{ltag}.json", s0 / f"ps_mcmc_block_N32_T8k_{ltag}.npz", "P_test"),
            (f"PS-MCMC-Block N=32 Q_zbar NRPT (lam/n={lam:g})", cert / f"block_nrpt_ps_mcmc_block_N32_T8k_{ltag}_z_bar.json", cert / f"block_nrpt_ps_mcmc_block_N32_T8k_{ltag}_z_bar.npz", "P_test"),
        ])

    # Scaling, horizon, two-start, ablations, extra MFLD/PS-MCMC at lam=1
    extra_tags = [
        ("Block-EFP N=1 cloud (lam/n=1)", s0 / "block_efp_N1_T20k_lam1.json", s0 / "block_efp_N1_T20k_lam1.npz"),
        ("Block-EFP N=8 cloud (lam/n=1)", s0 / "block_efp_N8_T20k_lam1.json", s0 / "block_efp_N8_T20k_lam1.npz"),
        ("Block-EFP N=64 cloud (lam/n=1)", s0 / "block_efp_N64_T20k_lam1.json", s0 / "block_efp_N64_T20k_lam1.npz"),
        ("Block-EFP N=32 T=50k cloud (lam/n=1)", s0 / "block_efp_N32_T50k_lam1.json", s0 / "block_efp_N32_T50k_lam1.npz"),
        ("Block-EFP N=32 Bayes-init cloud (lam/n=1)", s0 / "block_efp_N32_T20k_lam1_bayesinit.json", s0 / "block_efp_N32_T20k_lam1_bayesinit.npz"),
        ("EFP-HMC-Only N=32 cloud (lam/n=1)", s0 / "efp_hmc_only_N32_T20k_lam1.json", s0 / "efp_hmc_only_N32_T20k_lam1.npz"),
        ("MFLD N=8 cloud (lam/n=1)", s0 / "mfld_N8_T20k_lam1.json", s0 / "mfld_N8_T20k_lam1.npz"),
        ("MFLD N=64 cloud (lam/n=1)", s0 / "mfld_N64_T20k_lam1.json", s0 / "mfld_N64_T20k_lam1.npz"),
        ("PS-MCMC-Joint N=8 (lam/n=1)", s0 / "ps_mcmc_joint_N8_T10k_lam1.json", s0 / "ps_mcmc_joint_N8_T10k_lam1.npz"),
        ("PS-MCMC-Joint N=32 (lam/n=1)", s0 / "ps_mcmc_joint_N32_T10k_lam1.json", s0 / "ps_mcmc_joint_N32_T10k_lam1.npz"),
        ("PS-MCMC-Block N=8 (lam/n=1)", s0 / "ps_mcmc_block_N8_T8k_lam1.json", s0 / "ps_mcmc_block_N8_T8k_lam1.npz"),
        ("Block-EFP N=32 Q_zbar PriorBG K=128 (lam/n=1)", cert / "prior_bg_K128_block_efp_N32_T20k_lam1_z_bar.json", cert / "prior_bg_K128_block_efp_N32_T20k_lam1_z_bar.npz"),
        ("Block-EFP N=32 Q_zbar BankBG K=32 (lam/n=1)", cert / "bank_bg_block_efp_N32_T20k_lam1_z_bar.json", cert / "bank_bg_block_efp_N32_T20k_lam1_z_bar.npz"),
        ("Block-EFP N=32 Q_zT PriorBG (lam/n=1)", cert / "prior_bg_block_efp_N32_T20k_lam1_z_final.json", cert / "prior_bg_block_efp_N32_T20k_lam1_z_final.npz"),
        ("Block-EFP N=1 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_block_efp_N1_T20k_lam1_z_bar.json", cert / "prior_bg_block_efp_N1_T20k_lam1_z_bar.npz"),
        ("Block-EFP N=8 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_block_efp_N8_T20k_lam1_z_bar.json", cert / "prior_bg_block_efp_N8_T20k_lam1_z_bar.npz"),
        ("Block-EFP N=64 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_block_efp_N64_T20k_lam1_z_bar.json", cert / "prior_bg_block_efp_N64_T20k_lam1_z_bar.npz"),
        ("Block-EFP N=32 Bayes-init Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_block_efp_N32_T20k_lam1_bayesinit_z_bar.json", cert / "prior_bg_block_efp_N32_T20k_lam1_bayesinit_z_bar.npz"),
        ("EFP-HMC-Only N=32 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_efp_hmc_only_N32_T20k_lam1_z_bar.json", cert / "prior_bg_efp_hmc_only_N32_T20k_lam1_z_bar.npz"),
        ("MFLD N=32 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_mfld_N32_T20k_lam1_z_bar.json", cert / "prior_bg_mfld_N32_T20k_lam1_z_bar.npz"),
        ("MFLD N=64 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_mfld_N64_T20k_lam1_z_bar.json", cert / "prior_bg_mfld_N64_T20k_lam1_z_bar.npz"),
        ("PS-MCMC-Block N=32 Q_zbar PriorBG (lam/n=1)", cert / "prior_bg_ps_mcmc_block_N32_T8k_lam1_z_bar.json", cert / "prior_bg_ps_mcmc_block_N32_T8k_lam1_z_bar.npz"),
        ("NegCtrl Bayes-init K=8 Q_zbar (lam/n=1)", cert / "negctrl_bayesinit_K8_block_efp_N32_T20k_lam1_z_bar.json", cert / "negctrl_bayesinit_K8_block_efp_N32_T20k_lam1_z_bar.npz"),
    ]
    for name, jp, npzp in extra_tags:
        specs.append((name, jp, npzp, "P_test"))

    metas: Dict[str, dict] = {}
    probs: Dict[str, np.ndarray] = {}
    for name, jp, npzp, pkey in specs:
        if jp.exists() and npzp.exists():
            meta = json.loads(jp.read_text())
            if meta.get("diverged", False):
                continue
            P = np.load(npzp)[pkey]
            ev = evaluate_predictions(P, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
            meta["_eval"] = ev
            metas[name] = meta
            probs[name] = P
    return metas, probs


def plot_fig1_reliability_and_calibration(metas: Dict[str, dict]) -> None:
    """Figure 1: 20-bin logit reliability for P(y>=4) + Polarizing/Consensus rPIT coverage & tail surprise."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    # Panel A: 20-bin Logit Reliability Curve for P(y >= 4)
    ax = axes[0]
    plot_order = [
        ("MAP", "#7f7f7f", ":", "o"),
        ("Bayes-10", "#1f77b4", "-", "s"),
        ("Bayes-20", "#2ca02c", "--", "^"),
        ("Bayes-10-Flex", "#17becf", "-.", "v"),
        ("MFLD N=32 cloud (lam/n=1)", "#ff7f0e", "-.", "P"),
        ("PS-MCMC-Block N=32 (lam/n=1)", "#9467bd", "--", "X"),
        ("Block-EFP N=32 cloud (lam/n=1)", "#d62728", "-", "D"),
        ("Block-EFP N=32 Q_zbar BankBG K=32 (lam/n=1)", "#8c1515", "--", "*"),
    ]
    all_v = []
    for name, col, ls, mk in plot_order:
        if name not in metas:
            continue
        ev = metas[name]["_eval"]
        bins = ev["bins_ge4"]
        xs = np.array([b["logit_p_bar"] for b in bins])
        ys = np.array([b["logit_y_bar"] for b in bins])
        all_v.extend(xs.tolist() + ys.tolist())
        short = name.replace(" (lam/n=1)", "").replace("cloud", "Cloud")
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.0, lw=1.7, label=f"{short} (ECE={ev['ece_ge4']:.4f})", alpha=0.9)
    if all_v:
        lo, hi = max(-5.0, min(all_v) - 0.3), min(5.5, max(all_v) + 0.3)
        ax.plot([lo, hi], [lo, hi], "k-", lw=1.0, alpha=0.5, label="Perfect")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Mean predicted $\mathrm{logit}\,P(y \geq 4)$", fontsize=10)
    ax.set_ylabel(r"Empirical $\mathrm{logit}\,P(y \geq 4)$", fontsize=10)
    ax.set_title("A. 20-Bin Logit Reliability ($y \\geq 4$)", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.9)

    # Panel B: Polarizing vs Consensus 80% rPIT Coverage
    ax = axes[1]
    bar_names = [n for n, _, _, _ in plot_order if n in metas]
    short_lbls = [n.replace(" (lam/n=1)", "").replace("Block-EFP N=32 ", "B-EFP ").replace("PS-MCMC-Block N=32", "PS-Blk").replace("MFLD N=32 cloud", "MFLD") for n in bar_names]
    cov80_pol = [metas[n]["_eval"]["pit_polarizing"]["cov80"] for n in bar_names]
    cov80_con = [metas[n]["_eval"]["pit_consensus"]["cov80"] for n in bar_names]
    x = np.arange(len(bar_names))
    w = 0.36
    ax.bar(x - w / 2, cov80_pol, w, color="#d62728", alpha=0.85, label="Polarizing Movies (Top-Q Var)")
    ax.bar(x + w / 2, cov80_con, w, color="#1f77b4", alpha=0.85, label="Consensus Movies (Bot-Q Var)")
    ax.axhline(0.80, color="k", ls="--", lw=1.2, label="Nominal 80% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.68, 0.86)
    ax.set_ylabel("Central 80% rPIT Coverage", fontsize=10)
    ax.set_title("B. Polarizing vs. Consensus 80% PIT Coverage", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Top-20% Confident-Tail Surprise Ratio (Obs / Exp Errors)
    ax = axes[2]
    sr_pmax = [metas[n]["_eval"]["tail_pmax"]["top20"]["surprise_ratio"] for n in bar_names]
    sr_ge4 = [metas[n]["_eval"]["tail_ge4"]["top20"]["surprise_ratio"] for n in bar_names]
    ax.bar(x - w / 2, sr_pmax, w, color="#ff7f0e", alpha=0.85, label=r"Top-20% by $\hat{p}_{\max}$")
    ax.bar(x + w / 2, sr_ge4, w, color="#9467bd", alpha=0.85, label=r"Top-20% by $\hat{P}(y \geq 4)$")
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="Ideal (Obs = Exp)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Observed / Expected Error Ratio", fontsize=10)
    ax.set_title("C. Confident-Tail Surprise Ratio (Top 20%)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_reliability_and_calibration.png", dpi=220)
    fig.savefig(FIG_DIR / "fig1_reliability_and_calibration.pdf")
    plt.close(fig)


def plot_fig2_gap_vs_nll_scaling(metas: Dict[str, dict]) -> None:
    """Figure 2: Senate-style scatter of Frozen-Q_{z_bar} Test NLL vs split duality gap G_split(z_bar)."""
    pts = [
        ("Block-EFP N=1 Q_zbar PriorBG (lam/n=1)", "Block-EFP N=1 (K=32)", "#e377c2", "o"),
        ("Block-EFP N=8 Q_zbar PriorBG (lam/n=1)", "Block-EFP N=8 (K=32)", "#ff7f0e", "s"),
        ("Block-EFP N=32 Q_zbar PriorBG (lam/n=1)", "Block-EFP N=32 (K=32)", "#d62728", "D"),
        ("Block-EFP N=32 Q_zbar PriorBG K=128 (lam/n=1)", "Block-EFP N=32 (Prior K=128)", "#8c1515", "*"),
        ("Block-EFP N=32 Q_zbar BankBG K=32 (lam/n=1)", "Block-EFP N=32 (Bank K=32)", "#006400", "D"),
        ("Block-EFP N=32 Q_zT PriorBG (lam/n=1)", "Block-EFP N=32 z_T (K=32)", "#bcbd22", "P"),
        ("Block-EFP N=32 Bayes-init Q_zbar PriorBG (lam/n=1)", "Block-EFP Bayes-init (K=32)", "#17becf", "^"),
        ("EFP-HMC-Only N=32 Q_zbar PriorBG (lam/n=1)", "EFP-HMC-Only N=32 (K=32)", "#7f7f7f", "v"),
        ("MFLD N=32 Q_zbar PriorBG (lam/n=1)", "MFLD N=32 (K=32)", "#1f77b4", "X"),
        ("MFLD N=64 Q_zbar PriorBG (lam/n=1)", "MFLD N=64 (K=32)", "#2ca02c", "h"),
        ("PS-MCMC-Block N=32 Q_zbar PriorBG (lam/n=1)", "PS-MCMC-Block N=32 (K=32)", "#9467bd", "<"),
    ]
    xs, ys, labels, cols, mks, ses = [], [], [], [], [], []
    for key, lbl, col, mk in pts:
        if key not in metas:
            continue
        m = metas[key]
        g = float(m.get("gap_plug" if "BankBG" in key else "gap_split", m.get("gap_plug", float("nan"))))
        nll = float(m["_eval"]["nll"])
        se = float(m.get("gap_jk_se", 0.0))
        if math.isfinite(g) and math.isfinite(nll):
            xs.append(g)
            ys.append(nll)
            labels.append(lbl)
            cols.append(col)
            mks.append(mk)
            ses.append(se)

    if not xs:
        return

    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=220)
    # Non-overlapping label offsets for the clustered K=32 points
    custom_offsets = {
        "Block-EFP N=1 (K=32)": (-12, -16, "right"),
        "Block-EFP N=8 (K=32)": (10, 8, "left"),
        "Block-EFP N=32 (K=32)": (-10, -14, "right"),
        "Block-EFP N=32 (Prior K=128)": (10, -10, "left"),
        "Block-EFP N=32 (Bank K=32)": (10, 4, "left"),
        "MFLD N=32 (K=32)": (-10, 8, "right"),
        "MFLD N=64 (K=32)": (-10, 6, "right"),
        "PS-MCMC-Block N=32 (K=32)": (10, -2, "left"),
    }
    for x, y, lbl, col, mk, se in zip(xs, ys, labels, cols, mks, ses):
        ax.errorbar(x, y, xerr=se if se > 0 else None, fmt=mk, color=col, ms=8.5, capsize=3, label=lbl, zorder=5)
        if lbl in custom_offsets:
            dx, dy, ha = custom_offsets[lbl]
            ax.annotate(
                lbl, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.8,
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.6),
            )

    if len(xs) >= 3:
        x_arr, y_arr = np.array(xs), np.array(ys)
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        x_line = np.linspace(0.0, max(x_arr) * 1.08, 100)
        r2 = float(np.corrcoef(x_arr, y_arr)[0, 1] ** 2)
        ax.plot(x_line, intercept + slope * x_line, "k--", lw=1.2, alpha=0.65,
                label=f"Linear fit: {intercept:.4f} + {slope:.2f}·G ($R^2={r2:.3f}$)")

    for ref_name, rcol, rls in [
        ("Bayes-10", "#1f77b4", ":"),
        ("Bayes-20", "#2ca02c", "-."),
        ("Block-EFP N=32 cloud (lam/n=1)", "#d62728", ":"),
    ]:
        if ref_name in metas:
            rnll = metas[ref_name]["_eval"]["nll"]
            short = ref_name.replace(" (lam/n=1)", "")
            ax.axhline(rnll, color=rcol, ls=rls, lw=1.2, alpha=0.8, label=f"{short}: {rnll:.5f}")

    ax.set_xlabel(r"Certified Bias-Corrected Duality Gap $\widehat{\overline{\mathcal{G}}}_{\mathrm{split}}(\bar{z})$", fontsize=10.5)
    ax.set_ylabel(r"Frozen-$Q_{\bar{z}}$ Held-Out Test Ordinal NLL (nats)", fontsize=10.5)
    ax.set_title(r"MovieLens-1M: Frozen-$Q_{\bar{z}}$ Test NLL vs. Certified Duality Gap ($\lambda = n$)", fontsize=11.5, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=7.8, loc="best", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_gap_vs_nll_scaling.png", dpi=220)
    fig.savefig(FIG_DIR / "fig2_gap_vs_nll_scaling.pdf")
    plt.close(fig)


def plot_fig3_and_fig4_anatomy(ds, metas: Dict[str, dict], probs: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Figure 3 (Per-Movie & Per-User Anatomy) and Figure 4 (Particle-Splitting Case Studies)."""
    pro_key = "Block-EFP N=32 cloud (lam/n=1)"
    if pro_key not in probs or "Bayes-10" not in probs:
        return {}

    nll_pro = metas[pro_key]["_eval"]["nll_vec"]
    nll_b10 = metas["Bayes-10"]["_eval"]["nll_vec"]
    anat_b10 = collaborative_filtering_anatomy(ds, nll_pro, nll_b10, ref_name="Bayes-10")
    anat_b20 = None
    if "Bayes-20" in metas:
        anat_b20 = collaborative_filtering_anatomy(ds, nll_pro, metas["Bayes-20"]["_eval"]["nll_vec"], ref_name="Bayes-20")

    # Figure 3: Per-Movie NLL Gain vs Rating Variance + Per-User NLL Gain Histogram
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)
    delta = nll_b10 - nll_pro
    m_cnt = np.bincount(ds.test_j, minlength=ds.J)
    m_gain = np.bincount(ds.test_j, weights=delta, minlength=ds.J) / np.maximum(m_cnt, 1)
    m_rel = m_cnt >= 20

    ax = axes[0]
    sc = ax.scatter(
        ds.movie_emp_var[m_rel],
        m_gain[m_rel],
        c=np.log10(m_cnt[m_rel]),
        cmap="viridis",
        s=18,
        alpha=0.7,
        edgecolors="none",
    )
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    # Annotate top 5 polarizing movie winners with clean non-overlapping positions
    ann_specs = [
        (0, (6, 4), "left"),
        (1, (-8, 4), "right"),
        (2, (8, 8), "left"),
        (3, (6, -12), "left"),
        (5, (-6, -14), "right"),
    ]
    for rank_i, (dx, dy), ha in ann_specs:
        if rank_i < len(anat_b10["top_movies_by_mean_gain"]):
            rec = anat_b10["top_movies_by_mean_gain"][rank_i]
            j = rec["j"]
            short_t = rec["title"][:28]
            ax.annotate(
                short_t,
                (ds.movie_emp_var[j], m_gain[j]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=7.5,
                color="#8c1515",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#8c1515", lw=0.6, alpha=0.7),
            )
    ax.set_xlabel("Movie Empirical Rating Variance (Training Split)", fontsize=10)
    ax.set_ylabel("Mean Test NLL Gain (Bayes-10 − Block-EFP, nats)", fontsize=10)
    ax.set_title(
        f"A. Movie NLL Gain vs. Polarization ($r={anat_b10['corr_movie_gain_with_var']:+.3f}$, "
        f"{100*anat_b10['movies_improved_ge10_frac']:.1f}% movies improved)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, ls=":", alpha=0.4)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$\log_{10}(\mathrm{test\ count})$", fontsize=8.5)

    # Panel B: Per-User NLL Gain distribution
    ax = axes[1]
    u_cnt = np.bincount(ds.test_i, minlength=ds.I)
    u_gain = np.bincount(ds.test_i, weights=delta, minlength=ds.I) / np.maximum(u_cnt, 1)
    u_sub = u_cnt >= 5
    ax.hist(np.clip(u_gain[u_sub], -0.15, 0.20), bins=60, color="#d62728", alpha=0.75, edgecolor="white", lw=0.4)
    ax.axvline(0.0, color="k", ls="--", lw=1.2, label="Zero gain")
    ax.axvline(float(np.median(u_gain[u_sub])), color="#1f77b4", ls="-", lw=1.5, label=f"Median={np.median(u_gain[u_sub]):+.4f}")
    ax.set_xlabel("Per-User Mean Test NLL Gain (Bayes-10 − Block-EFP, nats)", fontsize=10)
    ax.set_ylabel("Number of Users ($\\geq 5$ test ratings)", fontsize=10)
    ax.set_title(
        f"B. Per-User Improvement ({anat_b10['users_improved_ge5']}/{anat_b10['users_with_ge5']} = "
        f"{100*anat_b10['users_improved_ge5_frac']:.1f}% users improved)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cf_anatomy_users_movies.png", dpi=220)
    fig.savefig(FIG_DIR / "fig3_cf_anatomy_users_movies.pdf")
    plt.close(fig)

    # Figure 4: Named Polarizing vs Consensus Movie Particle-Splitting Case Studies!
    bank_path = RES_ROOT / "seed0" / "block_efp_N32_T20k_lam1_bank.npz"
    b10_draws_path = RES_ROOT / "seed0" / "bayes10_draws.npz"
    case_studies = []
    if bank_path.exists() and b10_draws_path.exists():
        bk = np.load(bank_path)
        b10d = np.load(b10_draws_path)
        # Pick 2 high-count polarizing winners + 2 high-count consensus classics
        pol_cands = [r for r in anat_b10["top_movies_by_total_gain"] if r["polarizing"] and r["test_count"] >= 40][:2]
        if len(pol_cands) < 2:
            pol_cands = anat_b10["top_movies_by_mean_gain"][:2]
        con_idx = np.flatnonzero(ds.consensus_movie_mask & (m_cnt >= 50))
        con_top = con_idx[np.argsort(-ds.movie_emp_count[con_idx])[:2]]
        selected_js = [r["j"] for r in pol_cands] + [int(j) for j in con_top]

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=220)
        stars = np.arange(1, 6)
        for ax, j in zip(axes.ravel(), selected_js):
            te_mask = ds.test_j == j
            u_te = ds.test_i[te_mask]
            y_te = ds.test_y[te_mask]
            # Empirical test rating histogram
            emp_p = np.bincount(y_te - 1, minlength=5) / float(len(y_te))
            b10_p = np.mean(probs["Bayes-10"][te_mask], axis=0)
            pro_p = np.mean(probs[pro_key][te_mask], axis=0)

            # Per-particle latent score dispersion across N=32 Block-EFP particles vs Bayes-10 draws
            # m_pro: (32, n_te_j), m_b10: (64, n_te_j)
            m_pro = ds.mu0 + bk["a"][:, u_te] + bk["b"][:, j : j + 1] + np.einsum("nid,nd->ni", bk["U"][:, u_te, :], bk["V"][:, j, :])
            m_b10 = ds.mu0 + b10d["a"][:, u_te] + b10d["b"][:, j : j + 1] + np.einsum("nid,nd->ni", b10d["U"][:, u_te, :], b10d["V"][:, j, :])
            sd_pro = float(np.mean(np.std(m_pro, axis=0)))
            sd_b10 = float(np.mean(np.std(m_b10, axis=0)))

            w = 0.25
            ax.bar(stars - w, emp_p, w, color="#7f7f7f", alpha=0.8, label="Empirical Test Ratings")
            ax.bar(stars, b10_p, w, color="#1f77b4", alpha=0.85, label=f"Bayes-10 (SD_m={sd_b10:.2f})")
            ax.bar(stars + w, pro_p, w, color="#d62728", alpha=0.85, label=f"Block-EFP N=32 (SD_m={sd_pro:.2f})")
            kind = "Polarizing" if ds.polarizing_movie_mask[j] else "Consensus"
            ax.set_title(
                f"[{kind}] {ds.movie_titles[j][:40]}\n"
                f"emp var={ds.movie_emp_var[j]:.2f}, n_te={len(y_te)}, NLL gain={m_gain[j]:+.4f} nats",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_xticks(stars)
            ax.set_xlabel("Star Rating")
            ax.set_ylabel("Mean Predictive Probability")
            ax.grid(True, axis="y", ls=":", alpha=0.4)
            ax.legend(fontsize=7.8)
            case_studies.append({
                "j": int(j),
                "title": ds.movie_titles[j],
                "kind": kind,
                "emp_var": float(ds.movie_emp_var[j]),
                "n_test": int(len(y_te)),
                "nll_gain_vs_b10": float(m_gain[j]),
                "mean_particle_score_sd_pro": sd_pro,
                "mean_posterior_score_sd_b10": sd_b10,
                "sd_ratio_pro_over_b10": float(sd_pro / max(sd_b10, 1e-12)),
            })

        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig4_particle_splitting_case_studies.png", dpi=220)
        fig.savefig(FIG_DIR / "fig4_particle_splitting_case_studies.pdf")
        plt.close(fig)

    return {"vs_bayes10": anat_b10, "vs_bayes20": anat_b20, "case_studies": case_studies}


def _collect_multiseed_summary() -> Dict[str, Any]:
    """Aggregate 3-seed (seeds 0, 1, 2) primary metrics mean ± SE."""
    s0 = RES_ROOT / "seed0"
    lam_sel = _load_json(s0 / "phase0_lambda_selection.json")
    lam_val = float(lam_sel["selected_lam_val_over_n"]) if lam_sel else 1.0
    alpha_tb = lam_val if lam_val < 0.999 else 0.5
    lam_list = [1.0] if abs(lam_val - 1.0) < 1e-6 else [lam_val, 1.0]

    method_paths = [
        ("MAP", "phase0_map.json", "map.json", "map_test_eval", "test_eval"),
        ("Bayes-10", "bayes10.json", "bayes10.json", "test_eval", "test_eval"),
        ("Bayes-20", "bayes20.json", "bayes20.json", "test_eval", "test_eval"),
        ("Bayes-10-Flex", "bayes10_flex.json", "bayes10_flex.json", "test_eval", "test_eval"),
        (f"Tempered-Bayes-10 (a={alpha_tb:g})", f"tempered_bayes10_a{alpha_tb:g}.json", f"tempered_bayes10_a{alpha_tb:g}.json", "test_eval", "test_eval"),
    ]
    for lam in lam_list:
        lt = f"lam{lam:g}"
        method_paths.extend([
            (f"Block-EFP N=32 cloud (lam/n={lam:g})", f"block_efp_N32_T20k_{lt}.json", f"block_efp_N32_T20k_{lt}.json", "test_eval", "test_eval"),
            (f"Block-EFP N=32 Q_zbar NRPT (lam/n={lam:g})", f"cert/block_nrpt_block_efp_N32_T20k_{lt}_z_bar.json", f"cert/block_nrpt_block_efp_N32_T20k_{lt}_z_bar.json", "test_eval", "test_eval"),
            (f"Block-EFP N=32 Q_zbar PriorBG (lam/n={lam:g})", f"cert/prior_bg_block_efp_N32_T20k_{lt}_z_bar.json", f"cert/prior_bg_block_efp_N32_T20k_{lt}_z_bar.json", "test_eval", "test_eval"),
            (f"MFLD N=32 cloud (lam/n={lam:g})", f"mfld_N32_T20k_{lt}.json", f"mfld_N32_T20k_{lt}.json", "test_eval", "test_eval"),
            (f"PS-MCMC-Block N=32 (lam/n={lam:g})", f"ps_mcmc_block_N32_T8k_{lt}.json", f"ps_mcmc_block_N32_T8k_{lt}.json", "test_eval", "test_eval"),
        ])

    summary = {}
    for mname, p0, p12, k0, k12 in method_paths:
        rows = []
        for s in (0, 1, 2):
            fp = RES_ROOT / f"seed{s}" / (p0 if s == 0 else p12)
            d = _load_json(fp)
            if d is None or d.get("diverged", False):
                continue
            ev = d.get(k0 if s == 0 else k12)
            if ev is None:
                continue
            rows.append({
                "seed": s,
                "nll": ev["nll"],
                "rps": ev["rps"],
                "brier": ev["brier"],
                "ece_rpit": ev["pit_all"]["ece_rpit"],
                "cov80_pol": ev["pit_polarizing"]["cov80"],
                "cov80_con": ev["pit_consensus"]["cov80"],
                "sr_ge4_top20": ev["tail_ge4"]["top20"]["surprise_ratio"],
                "gap_split": d.get("gap_split", float("nan")),
                "rhat_logq": d.get("rhat_logq", float("nan")),
            })
        if rows:
            summary[mname] = {
                "n_seeds": len(rows),
                "per_seed": rows,
                "nll_mean": float(np.mean([r["nll"] for r in rows])),
                "nll_se": float(np.std([r["nll"] for r in rows], ddof=1) / math.sqrt(len(rows))) if len(rows) > 1 else 0.0,
                "rps_mean": float(np.mean([r["rps"] for r in rows])),
                "brier_mean": float(np.mean([r["brier"] for r in rows])),
                "ece_rpit_mean": float(np.mean([r["ece_rpit"] for r in rows])),
                "cov80_pol_mean": float(np.mean([r["cov80_pol"] for r in rows])),
                "sr_ge4_top20_mean": float(np.mean([r["sr_ge4_top20"] for r in rows])),
            }
    return summary


def plot_fig5_frozen_qz_trace(trace_data: Optional[dict]) -> None:
    """Figure 5: 6,000-sweep Prior-init vs EFP-bank-init frozen-Q_{z_bar} stationarity trace."""
    if not trace_data or "traces" not in trace_data:
        return
    tr = trace_data["traces"]
    if "prior_init" not in tr or "efp_bank_init" not in tr:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=220)
    styles = [
        ("prior_init", "Prior $\\Pi$-Init ($K=8$)", "#1f77b4", "o", "-"),
        ("efp_bank_init", "Block-EFP Bank-Init ($K=8$)", "#d62728", "D", "--"),
    ]
    for key, lbl, col, mk, ls in styles:
        rows = tr[key]
        sw = [r["sweep"] for r in rows]
        axes[0].plot(sw, [r["log_q_mean"] for r in rows], color=col, marker=mk, ls=ls, lw=1.8, label=lbl)
        axes[1].plot(sw, [r["window_gap_dl"] for r in rows], color=col, marker=mk, ls=ls, lw=1.8, label=lbl)
        axes[2].plot(sw, [r["window_test_nll"] for r in rows], color=col, marker=mk, ls=ls, lw=1.8, label=lbl)

    axes[0].set_title("A. Frozen-$Q_{\\bar{z}}$ Mean $\\log q_{\\bar{z}}(\\theta)$", fontweight="bold")
    axes[0].set_xlabel("Sweeps"); axes[0].set_ylabel("$\\log q_{\\bar{z}}(\\theta)$"); axes[0].grid(True, ls=":", alpha=0.4); axes[0].legend()
    axes[1].set_title("B. Window Duality Gap $D_L(\\hat{\\mu}, \\bar{z})$", fontweight="bold")
    axes[1].set_xlabel("Sweeps"); axes[1].set_ylabel("$D_L(\\hat{\\mu}, \\bar{z})$"); axes[1].grid(True, ls=":", alpha=0.4); axes[1].legend()
    axes[2].set_title("C. Window Held-Out Test NLL", fontweight="bold")
    axes[2].set_xlabel("Sweeps"); axes[2].set_ylabel("Test NLL (nats)"); axes[2].grid(True, ls=":", alpha=0.4); axes[2].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_frozen_qz_trace.png", dpi=220)
    fig.savefig(FIG_DIR / "fig5_frozen_qz_trace.pdf")
    plt.close(fig)


def main() -> None:
    ds = load_movielens_1m(seed=0)
    metas, probs = _collect_seed0_methods(ds)
    print(f"Loaded {len(metas)} completed Seed-0 methods for deliverable generation.", flush=True)

    # Compute exact all-pairs paired bootstrap (1,000 resamples)
    nll_vecs = {k: m["_eval"]["nll_vec"] for k, m in metas.items()}
    boot_all = compute_all_pairs_bootstrap(nll_vecs, n_resamples=1_000, seed=0)
    (RES_ROOT / "seed0" / "all_pairs_bootstrap.json").write_text(json.dumps(boot_all, indent=2))

    # Generate figures & anatomy
    plot_fig1_reliability_and_calibration(metas)
    plot_fig2_gap_vs_nll_scaling(metas)
    anatomy = plot_fig3_and_fig4_anatomy(ds, metas, probs)
    (RES_ROOT / "seed0" / "cf_anatomy.json").write_text(json.dumps(anatomy, indent=2))
    trace_data = _load_json(RES_ROOT / "seed0" / "cert" / "frozen_qz_trace_diagnostic.json")
    plot_fig5_frozen_qz_trace(trace_data)

    ms_summary = _collect_multiseed_summary()
    (RES_ROOT / "multiseed_summary.json").write_text(json.dumps(ms_summary, indent=2))

    # Build comprehensive markdown report
    p0 = _load_json(RES_ROOT / "seed0" / "phase0_map.json") or {}
    ls = _load_json(RES_ROOT / "seed0" / "phase0_lambda_selection.json") or {}

    lines = [
        "# Experiment 1 Report: MovieLens-1M Ordinal Probabilistic Matrix Factorization ($p_\\theta = 102{,}234$)",
        "",
        f"**Dataset:** GroupLens MovieLens-1M after deterministic support filtering ($I = {ds.I:,}$ users, $J = {ds.J:,}$ movies, $n_{{\\text{{all}}}} = {ds.n_all:,}$ ratings; 80/10/10 rating-stratified split: $n_{{\\text{{train}}}} = {ds.n_train:,}$, $n_{{\\text{{val}}}} = {ds.n_val:,}$, $n_{{\\text{{test}}}} = {ds.n_test:,}$; $p_\\theta(D=10) = {ds.p_theta(10):,}$, $p_\\theta(D=20) = {ds.p_theta(20):,}$, $\\mu_0 = {ds.mu0:.5f}$, marginal rating NLL = `{ds.marginal_nll_test:.5f}`).",
        "**Precision:** Strict IEEE `float64` parameters, cached scores, dual coordinates, log-densities, and Metropolis acceptance tests (`jax_enable_x64=True`, `jax_default_matmul_precision=\"highest\"`, TF32 disabled); NVIDIA RTX 4090 Laptop GPU.",
        "",
        "---",
        "",
        "## 1. Phase-0 Hyperparameter Gate & Weight $\\lambda$ Selection",
        "",
        "### 1.1 Rank-10 MAP L-BFGS Grid (Seed 0)",
        "",
        "| $\\sigma_b$ | $\\sigma_{\\mathrm{lat}}$ | $\\gamma_{D=10}$ | Train NLL | Val NLL | Margin vs. Exact Marginal (`1.45534`) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in p0.get("grid_rows", []):
        lines.append(
            f"| {row['sigma_b']:.1f} | {row['sigma_lat']:.1f} | {row['gamma']:.4f} | "
            f"{row['train_nll']:.5f} | {row['val_nll']:.5f} | {row['margin_vs_marginal']:+.5f} |"
        )

    hp = p0.get("selected_hyperparams", {})
    lines += [
        "",
        f"**Frozen Prior Hyperparameters:** $\\sigma_b = {hp.get('sigma_b')}$, $\\sigma_{{\\mathrm{{lat}}}} = {hp.get('sigma_lat')}$ ($\\gamma_{{D=10}} = {hp.get('gamma_D10', 0):.5f}$, $\\sigma_0 = {hp.get('sigma0', 0.80)}$).",
        "",
        "### 1.2 Weight $\\lambda / n$ Selection (`Block-EFP`, $N=8, T=8{,}000$, Seed 0)",
        "",
        "| $\\lambda / n$ | Val NLL | Test NLL | Snap Test NLL | Val RPS | Test $\\mathrm{ECE}_{\\mathrm{rPIT}}$ | $\\epsilon_{\\mathrm{frozen}}$ | $\\min \\bar{z}$ (Floored) | Wall (s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in ls.get("candidates", []):
        lines.append(
            f"| {r['lam_over_n']:g} | {r['val_nll']:.5f} | {r['test_nll']:.5f} | {r['snap_nll']:.5f} | "
            f"{r['val_rps']:.5f} | {r['test_ece_rpit']:.5f} | {r['eps_frozen']:.4f} | "
            f"`{r['min_z_bar']:.2e}` ({r['n_floored_zbar']}) | {r['wall_seconds']:.1f} |"
        )

    lines += [
        "",
        f"**Frozen $\\lambda_{{\\mathrm{{val}}}} / n = {ls.get('selected_lam_val_over_n')}$**; primary results reported at both $\\lambda = \\lambda_{{\\mathrm{{val}}}}$ and $\\lambda = n$.",
        "",
        "---",
        "",
        "## 2. Seed-0 Main Held-Out Prediction, Calibration & Tail-Safety Table",
        "",
        "![Reliability, Polarizing PIT Coverage, and Confident-Tail Surprises](../figures/movielens/fig1_reliability_and_calibration.png)",
        "",
        "| Method | Test NLL | $\\Delta$ vs Bayes-10 (SE, $z$) | $\\Delta$ vs Bayes-20 (SE, $z$) | RPS | Brier | $\\mathrm{ECE}_{\\mathrm{rPIT}}$ (NF) | Cov80 Pol / Con | Top-20% SR ($p_{\\max}$ / $y\\ge 4$) | Wall (s) |",
        "| --- | ---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | ---: |",
    ]
    for name, m in metas.items():
        ev = m["_eval"]
        b10_d = boot_all.get(name, {}).get("Bayes-10")
        b20_d = boot_all.get(name, {}).get("Bayes-20")
        s10 = "ref" if name == "Bayes-10" else (f"{b10_d['diff']:+.5f} ({b10_d['se']:.5f}, {b10_d['z_score']:+.1f}$\\sigma$)" if b10_d else "—")
        s20 = "ref" if name == "Bayes-20" else (f"{b20_d['diff']:+.5f} ({b20_d['se']:.5f}, {b20_d['z_score']:+.1f}$\\sigma$)" if b20_d else "—")
        wt = f"{m.get('wall_seconds', float('nan')):.1f}" if math.isfinite(m.get("wall_seconds", float("nan"))) else "—"
        lines.append(
            f"| {name} | {ev['nll']:.5f} | {s10} | {s20} | {ev['rps']:.5f} | {ev['brier']:.5f} | "
            f"{ev['pit_all']['ece_rpit']:.5f} ({ev['pit_all']['noise_floor']:.5f}) | "
            f"{ev['pit_polarizing']['cov80']:.3f} / {ev['pit_consensus']['cov80']:.3f} | "
            f"{ev['tail_pmax']['top20']['surprise_ratio']:.3f} / {ev['tail_ge4']['top20']['surprise_ratio']:.3f} | {wt} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Multi-Basin Frozen-$Q_{\\bar{z}}$ Certification & Duality-Gap Scaling",
        "",
        "![Frozen-Qz Test NLL vs Certified Duality Gap](../figures/movielens/fig2_gap_vs_nll_scaling.png)",
        "",
        "| Certified Target | Certifier | Certified? | $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{plug}}$ (JK SE) | $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{split}}$ | $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{quad}}$ | $\\hat{R}_{\\log q}$ | $\\max\\hat{R}_{32}$ | RTs / Swap | Frozen Test NLL (A / B) | Wall (s) |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |",
    ]
    for name, m in metas.items():
        if "gap_plug" not in m:
            continue
        cert_flag = "YES" if m.get("certified", False) else ("—" if "total_round_trips" not in m else "NO")
        cert_name = "Block-NRPT" if "NRPT" in name else ("NegCtrl" if "NegCtrl" in name else ("Bank-BG" if "BankBG" in name else "Prior-BG"))
        rt_str = f"{m['total_round_trips']} / [{m['min_swap_rate']:.2f},{m['mean_swap_rate']:.2f}]" if "total_round_trips" in m else f"K={m.get('n_chains','?')}"
        lines.append(
            f"| {name} | {cert_name} | {cert_flag} | "
            f"{m['gap_plug']:.3e} ({m['gap_jk_se']:.2e}) | {m['gap_split']:.3e} | {m['gap_quad']:.3e} | "
            f"{m['rhat_logq']:.4f} | {m['max_rhat_probe32']:.4f} | {rt_str} | "
            f"{m['_eval']['nll']:.5f} ({m['panel_A_test_nll']:.5f} / {m['panel_B_test_nll']:.5f}) | {m['wall_seconds']:.1f} |"
        )

    if trace_data and "two_start_z_bar" in trace_data:
        ts = trace_data["two_start_z_bar"]
        lines += [
            "",
            "### 3.1 Two-Start Convergence & 6,000-Sweep Frozen-$Q_{\\bar{z}}$ Stationarity Trace",
            "",
            f"- **Two-start agreement (`Block-EFP N=32` from Prior $\\Pi$ vs `Bayes-10` draws):** $\\mathrm{{corr}}(\\bar{{z}}_{{\\text{{prior}}}}, \\bar{{z}}_{{\\text{{bayes}}}}) = {ts['corr']:.6f}$, $\\mathrm{{RMSE}} = {ts['rmse']:.3e}$, $D_L(\\bar{{z}}_{{\\text{{bayes}}}}, \\bar{{z}}_{{\\text{{prior}}}}) = {ts['d_l_bayes_vs_prior']:.3e}$.",
            "",
            "![Frozen-Qz 6000-Sweep Trace](../figures/movielens/fig5_frozen_qz_trace.png)",
            "",
            "| Start | Sweep | $\\psi$ | $\\log \\pi$ | $\\log q_{\\bar{z}}$ (SD) | $\\|U\\|_F$ | Window $D_L$ | Window Test NLL | RMSE |",
            "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
        for sname in ("prior_init", "efp_bank_init"):
            for r in trace_data["traces"].get(sname, []):
                if r["sweep"] in (500, 1500, 3000, 4500, 6000):
                    lines.append(
                        f"| `{sname}` | {r['sweep']} | {r['psi_mean']:.1f} | {r['lpri_mean']:.1f} | "
                        f"{r['log_q_mean']:.1f} (±{r['log_q_std']:.1f}) | {r['u_norm']:.2f} | "
                        f"{r['window_gap_dl']:.3e} | {r['window_test_nll']:.5f} | {r['window_test_rmse']:.4f} |"
                    )

    if ms_summary:
        lines += [
            "",
            "---",
            "",
            "## 4. Three-Seed Replication Summary (Split Seeds $s_{\\mathrm{data}} \\in \\{0, 1, 2\\}$)",
            "",
            "| Method | Seeds | Test NLL (Mean ± SE) | RPS | Brier | $\\mathrm{ECE}_{\\mathrm{rPIT}}$ | Pol Cov80 | Top-20% $y\\ge 4$ SR |",
            "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mname, s in ms_summary.items():
            lines.append(
                f"| {mname} | {s['n_seeds']} | {s['nll_mean']:.5f} ± {s['nll_se']:.5f} | "
                f"{s['rps_mean']:.5f} | {s['brier_mean']:.5f} | {s['ece_rpit_mean']:.5f} | "
                f"{s['cov80_pol_mean']:.4f} | {s['sr_ge4_top20_mean']:.3f} |"
            )

    if anatomy and "vs_bayes10" in anatomy:
        a10 = anatomy["vs_bayes10"]
        a20 = anatomy.get("vs_bayes20")
        lines += [
            "",
            "---",
            "",
            "## 5. Collaborative-Filtering Anatomy & Particle-Splitting Case Studies",
            "",
            "![Per-Movie and Per-User NLL Gain Anatomy](../figures/movielens/fig3_cf_anatomy_users_movies.png)",
            "",
            "![Named Polarizing vs Consensus Case Studies](../figures/movielens/fig4_particle_splitting_case_studies.png)",
            "",
            f"- **Vs. `Bayes-10`:** `Block-EFP (N=32)` improves held-out NLL on **{a10['users_improved']:,}/{a10['users_with_test']:,} ({100*a10['users_improved_frac']:.1f}%) users** ({a10['users_improved_ge5']:,}/{a10['users_with_ge5']:,} = **{100*a10['users_improved_ge5_frac']:.1f}%** with $\\ge 5$ test ratings) and **{a10['movies_improved']:,}/{a10['movies_with_test']:,} ({100*a10['movies_improved_frac']:.1f}%) movies** ({a10['movies_improved_ge10']:,}/{a10['movies_with_ge10']:,} = **{100*a10['movies_improved_ge10_frac']:.1f}%** with $\\ge 10$ test ratings). Correlation between movie NLL gain and empirical rating variance: $r = {a10['corr_movie_gain_with_var']:+.4f}$.",
        ]
        if a20:
            lines.append(
                f"- **Vs. `Bayes-20`:** improves held-out NLL on **{a20['users_improved']:,}/{a20['users_with_test']:,} ({100*a20['users_improved_frac']:.1f}%) users** and **{a20['movies_improved']:,}/{a20['movies_with_test']:,} ({100*a20['movies_improved_frac']:.1f}%) movies**."
            )
        lines += [
            "",
            "### Top Named Movie Winners (`Block-EFP N=32` vs `Bayes-10`, $\\ge 25$ Test Ratings)",
            "",
            "| Movie Title | Genres | Test $n$ | Emp Mean | Emp Var | Polarizing? | Mean NLL Gain | Total NLL Gain |",
            "| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
        for rec in a10["top_movies_by_mean_gain"][:12]:
            lines.append(
                f"| {rec['title']} | {rec['genres']} | {rec['test_count']} | {rec['emp_mean']:.2f} | "
                f"{rec['emp_var']:.2f} | {'Yes' if rec['polarizing'] else 'No'} | "
                f"{rec['mean_nll_gain']:+.5f} | {rec['total_nll_gain']:+.2f} |"
            )

    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {REPORT_PATH} and figures to {FIG_DIR}/", flush=True)


if __name__ == "__main__":
    main()
