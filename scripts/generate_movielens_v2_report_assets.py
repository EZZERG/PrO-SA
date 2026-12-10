"""Generate paired-bootstrap statistics, collaborative-filtering anatomy, and publication figures
for the MovieLens-1M PrO-EFP v2 benchmark (seed 0). Runs strictly on CPU (pure NumPy/Matplotlib).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import (
    collaborative_filtering_anatomy,
    compute_all_pairs_bootstrap,
    evaluate_predictions,
    paired_bootstrap_diff,
)


def bregman_d_l(u: np.ndarray, z: np.ndarray, z_floor: float = 1e-4) -> float:
    ua = np.maximum(np.asarray(u, dtype=np.float64), z_floor)
    zb = np.maximum(np.asarray(z, dtype=np.float64), z_floor)
    dl = np.log(ua) - np.log(zb)
    return float(np.mean(np.expm1(dl) - dl))


def rpit_cdf_curve(P_hat: np.ndarray, y_true: np.ndarray, eval_seed: int = 20261128) -> Tuple[np.ndarray, np.ndarray]:
    P = np.maximum(np.asarray(P_hat, dtype=np.float64), 1e-300)
    P = P / np.sum(P, axis=1, keepdims=True)
    y0 = np.asarray(y_true, dtype=np.int32) - 1
    n = len(y0)
    ar = np.arange(n)
    p_true = P[ar, y0]
    F_hat = np.cumsum(P, axis=1)
    F_prev = np.where(y0 > 0, F_hat[ar, np.maximum(y0 - 1, 0)], 0.0)
    rng = np.random.default_rng(eval_seed)
    u = np.clip(F_prev + rng.uniform(0.0, 1.0, size=n) * p_true, 0.0, 1.0)
    grid = np.linspace(0.0, 1.0, 21)
    emp = np.mean(u[:, None] <= grid[None, :], axis=0)
    return grid, emp


def main() -> None:
    sdir = Path("/home/dev/pro_efp/results/movielens_v2/seed0")
    fig_dir = Path("/home/dev/pro_efp/reports/figures/movielens_v2")
    fig_dir.mkdir(parents=True, exist_ok=True)

    ds = load_movielens_1m(seed=0)
    meta = json.loads((sdir / "phase0_locked.json").read_text())

    # Load all test probability arrays and summary JSONs
    methods: List[Tuple[str, str, Path, Path]] = [
        ("Bayes-D2", "Bayes-D2 (same model)", sdir / "baseline_bayes_D2_same.json", sdir / "baseline_bayes_D2_same_probs.npz"),
        ("Tempered-Bayes-D2", "Tempered-Bayes (val eta=0.25)", sdir / "baseline_tempered_bayes_D2.json", sdir / "baseline_tempered_bayes_D2_probs.npz"),
        ("Bayes-D2-Flex", "Bayes-D2-Flex (sigma0=0.887)", sdir / "baseline_bayes_D2_flex.json", sdir / "baseline_bayes_D2_flex_probs.npz"),
        ("Bayes-D10-Flex", "Bayes-D10-Flex (rank 10, 102k)", sdir / "baseline_bayes_D10_flex.json", sdir / "baseline_bayes_D10_flex_probs.npz"),
        ("PS-Joint-N8", "PS-MCMC-Joint (N=8)", sdir / "baseline_ps_mcmc_joint_N8.json", sdir / "baseline_ps_mcmc_joint_N8_probs.npz"),
        ("PS-Joint-N16", "PS-MCMC-Joint (N=16)", sdir / "baseline_ps_mcmc_joint_N16.json", sdir / "baseline_ps_mcmc_joint_N16_probs.npz"),
        ("PS-Bip-N8", "PS-MCMC-Bipartite (N=8)", sdir / "baseline_ps_mcmc_bipartite_N8.json", sdir / "baseline_ps_mcmc_bipartite_N8_probs.npz"),
        ("PS-Bip-N16", "PS-MCMC-Bipartite (N=16)", sdir / "baseline_ps_mcmc_bipartite_N16.json", sdir / "baseline_ps_mcmc_bipartite_N16_probs.npz"),
        ("MFLD-N1", "MFLD (N=1, h=0.10)", sdir / "baseline_mfld_N1.json", sdir / "baseline_mfld_N1_probs.npz"),
        ("MFLD-N8", "MFLD (N=8, h=0.10)", sdir / "baseline_mfld_N8.json", sdir / "baseline_mfld_N8_probs.npz"),
        ("MFLD-N16", "MFLD (N=16, h=0.10)", sdir / "baseline_mfld_N16.json", sdir / "baseline_mfld_N16_probs.npz"),
        ("MFLD-N32", "MFLD (N=32, h=0.10)", sdir / "baseline_mfld_N32.json", sdir / "baseline_mfld_N32_probs.npz"),
        ("MFLD-N64", "MFLD (N=64, h=0.10)", sdir / "baseline_mfld_N64.json", sdir / "baseline_mfld_N64_probs.npz"),
        ("MFLD-N64-h005", "MFLD (N=64, h=0.05)", sdir / "baseline_mfld_N64_h005.json", sdir / "baseline_mfld_N64_h005_probs.npz"),
        ("EFP-N1", "PrO-EFP (N=1, untemp)", sdir / "efp_untemp_N1.json", sdir / "efp_untemp_N1_outputs.npz"),
        ("EFP-N4", "PrO-EFP (N=4, untemp)", sdir / "efp_untemp_N4.json", sdir / "efp_untemp_N4_outputs.npz"),
        ("EFP-N8", "PrO-EFP (N=8, untemp)", sdir / "efp_untemp_N8.json", sdir / "efp_untemp_N8_outputs.npz"),
        ("EFP-N16", "PrO-EFP (N=16, Prior)", sdir / "efp_untemp_N16.json", sdir / "efp_untemp_N16_outputs.npz"),
        ("EFP-N16-Bayes", "PrO-EFP (N=16, Bayes)", sdir / "efp_untemp_N16_bayes.json", sdir / "efp_untemp_N16_bayes_outputs.npz"),
        ("PT-EFP-N1", "Bipartite-PT-EFP (N_cold=1)", sdir / "pt_efp_N1_prior.json", sdir / "pt_efp_N1_prior_outputs.npz"),
        ("Cert-EFP-N16", "Certified Frozen Q (EFP N=16)", sdir / "cert_efp_untemp_N16.json", sdir / "cert_efp_untemp_N16_probs.npz"),
        ("Cert-PT-N1", "Certified Frozen Q (PT-EFP N=1)", sdir / "cert_pt_efp_N1_prior.json", sdir / "cert_pt_efp_N1_prior_probs.npz"),
        ("Cert-MFLD-N64", "Certified Frozen Q (MFLD N=64)", sdir / "cert_baseline_mfld_N64.json", sdir / "cert_baseline_mfld_N64_probs.npz"),
        ("Cert-PS-Bip-N16", "Certified Frozen Q (PS-Bip N=16)", sdir / "cert_baseline_ps_mcmc_bipartite_N16.json", sdir / "cert_baseline_ps_mcmc_bipartite_N16_probs.npz"),
    ]

    evals: Dict[str, Dict[str, Any]] = {}
    probs: Dict[str, np.ndarray] = {}
    jsons: Dict[str, Dict[str, Any]] = {}
    nll_vecs: Dict[str, np.ndarray] = {}
    rps_vecs: Dict[str, np.ndarray] = {}

    for key, label, jp, npzp in methods:
        if not jp.exists() or not npzp.exists():
            print(f"  [SKIP missing] {key}: {jp.name}", flush=True)
            continue
        jsons[key] = json.loads(jp.read_text())
        P_test = np.load(npzp)["P_test"]
        probs[key] = P_test
        ev = evaluate_predictions(P_test, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        evals[key] = ev
        nll_vecs[key] = ev["nll_vec"]
        rps_vecs[key] = ev["rps_vec"]

    print(f"Loaded {len(evals)} methods. Computing 1,000-resample paired bootstrap...", flush=True)
    boot_nll = compute_all_pairs_bootstrap(nll_vecs, n_resamples=1_000, seed=42)
    boot_rps = compute_all_pairs_bootstrap(rps_vecs, n_resamples=1_000, seed=43)

    # Key paired comparisons summary
    key_pairs = [
        ("EFP-N16", "Bayes-D2"),
        ("EFP-N16", "Tempered-Bayes-D2"),
        ("EFP-N16", "Bayes-D2-Flex"),
        ("EFP-N16", "Bayes-D10-Flex"),
        ("PT-EFP-N1", "Bayes-D2"),
        ("PT-EFP-N1", "Bayes-D2-Flex"),
        ("PT-EFP-N1", "EFP-N16"),
        ("EFP-N1", "EFP-N16"),
        ("Cert-EFP-N16", "Bayes-D2"),
        ("Cert-EFP-N16", "Bayes-D2-Flex"),
        ("Cert-EFP-N16", "Cert-PT-N1"),
        ("Cert-EFP-N16", "Cert-MFLD-N64"),
        ("Cert-PT-N1", "Cert-MFLD-N64"),
        ("Cert-MFLD-N64", "Cert-PS-Bip-N16"),
        ("Cert-EFP-N16", "Cert-PS-Bip-N16"),
        ("Cert-PT-N1", "Cert-PS-Bip-N16"),
        ("EFP-N1", "MFLD-N1"),
        ("EFP-N16", "MFLD-N64"),
    ]
    pair_summary = {}
    print("\n=== Key Paired-Bootstrap Comparisons (A - B; negative = A better) ===")
    for a, b in key_pairs:
        if a in boot_nll and b in boot_nll[a]:
            dn = boot_nll[a][b]
            dr = boot_rps[a][b]
            pair_summary[f"{a}_vs_{b}"] = {"nll": dn, "rps": dr}
            print(
                f"  {a:15s} vs {b:18s} | dNLL={dn['diff']:+.5f} (SE={dn['se']:.5f}, z={dn['z_score']:+6.1f}) | "
                f"dRPS={dr['diff']:+.5f} (z={dr['z_score']:+6.1f})"
            )

    # Collaborative-filtering anatomy for EFP-N16 and Cert-EFP-N16 vs Bayes-D2 and Bayes-D2-Flex
    anatomy = {}
    for pro_k in ("EFP-N16", "PT-EFP-N1", "Cert-EFP-N16"):
        if pro_k not in nll_vecs:
            continue
        anatomy[pro_k] = {}
        for ref_k in ("Bayes-D2", "Tempered-Bayes-D2", "Bayes-D2-Flex", "Bayes-D10-Flex"):
            if ref_k not in nll_vecs:
                continue
            an = collaborative_filtering_anatomy(ds, nll_vecs[pro_k], nll_vecs[ref_k], ref_name=ref_k)
            anatomy[pro_k][ref_k] = an
            print(
                f"  [Anatomy] {pro_k} vs {ref_k}: users_improved={100*an['users_improved_ge5_frac']:.1f}% (>=5 ratings), "
                f"movies_improved={100*an['movies_improved_ge10_frac']:.1f}% (>=10 ratings), "
                f"corr(gain,var)={an['corr_movie_gain_with_var']:+.3f}"
            )

    # Pairwise Bregman D_L vs EFP-N16-prior
    z_ref = np.load(sdir / "efp_untemp_N16_outputs.npz")["z_bar"]
    z_files = {
        "EFP-N16": sdir / "efp_untemp_N16_outputs.npz",
        "EFP-N16-Bayes": sdir / "efp_untemp_N16_bayes_outputs.npz",
        "EFP-N8": sdir / "efp_untemp_N8_outputs.npz",
        "EFP-N4": sdir / "efp_untemp_N4_outputs.npz",
        "EFP-N1": sdir / "efp_untemp_N1_outputs.npz",
        "PT-EFP-N1": sdir / "pt_efp_N1_prior_outputs.npz",
        "PS-Bip-N16": sdir / "baseline_ps_mcmc_bipartite_N16_probs.npz",
        "PS-Bip-N8": sdir / "baseline_ps_mcmc_bipartite_N8_probs.npz",
        "PS-Jnt-N16": sdir / "baseline_ps_mcmc_joint_N16_probs.npz",
        "PS-Jnt-N8": sdir / "baseline_ps_mcmc_joint_N8_probs.npz",
        "MFLD-N1": sdir / "baseline_mfld_N1_probs.npz",
        "MFLD-N8": sdir / "baseline_mfld_N8_probs.npz",
        "MFLD-N16": sdir / "baseline_mfld_N16_probs.npz",
        "MFLD-N32": sdir / "baseline_mfld_N32_probs.npz",
        "MFLD-N64": sdir / "baseline_mfld_N64_probs.npz",
        "MFLD-N64-h005": sdir / "baseline_mfld_N64_h005_probs.npz",
    }
    dl_vs_ref = {k: bregman_d_l(np.load(p)["z_bar"], z_ref, 1e-4) for k, p in z_files.items() if p.exists()}

    # Save full analysis JSON
    out_json = {
        "phase0": meta,
        "paired_bootstrap": pair_summary,
        "dl_vs_efp_n16": dl_vs_ref,
        "anatomy": {
            pk: {
                rk: {k2: v2 for k2, v2 in an.items() if not k2.startswith("top_") and not k2.startswith("worst_")}
                for rk, an in d.items()
            }
            for pk, d in anatomy.items()
        },
        "top_case_studies": {
            "EFP-N16_vs_Bayes-D2": {
                "won": anatomy["EFP-N16"]["Bayes-D2"]["top_movies_by_mean_gain"][:6],
                "lost": anatomy["EFP-N16"]["Bayes-D2"]["worst_movies_by_mean_gain"][:4],
            },
            "EFP-N16_vs_Bayes-D2-Flex": {
                "won": anatomy["EFP-N16"]["Bayes-D2-Flex"]["top_movies_by_mean_gain"][:6],
                "lost": anatomy["EFP-N16"]["Bayes-D2-Flex"]["worst_movies_by_mean_gain"][:4],
            },
        },
    }
    (sdir / "analysis_summary.json").write_text(json.dumps(out_json, indent=2))
    print(f"\n[SAVED] {sdir / 'analysis_summary.json'}", flush=True)

    # =========================================================================
    # PUBLICATION FIGURES (4 crisp multi-panel figures)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    # --- Figure 1: NLL vs Calibration (ECE_rPIT) + rPIT Reliability & Polarizing/Consensus Coverage ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel A: Held-out Test NLL vs ECE_rPIT scatter (pareto front with clean leader lines!)
    ax = axes[0]
    plot_pts = [
        ("Bayes-D2", "Bayes-D2 (same)", "#c0392b", "X", 95, (0.020, 1.320)),
        ("Tempered-Bayes-D2", "Tempered-Bayes ($\\eta=0.25$)", "#e67e22", "s", 75, (0.013, 1.300)),
        ("MFLD-N1", "MFLD ($N=1$, collapses!)", "#8c564b", "v", 75, (0.014, 1.281)),
        ("Bayes-D2-Flex", "Bayes-D2-Flex ($\\sigma_0=0.887$)", "#8e44ad", "D", 70, (0.001, 1.236)),
        ("Cert-PS-Bip-N16", "Certified $Q$ (PS-Bip $N=16$)", "#d35400", "P", 95, (0.018, 1.262)),
        ("Cert-MFLD-N64", "Certified $Q$ (MFLD $N=64$)", "#9b59b6", "h", 95, (0.018, 1.246)),
        ("Bayes-D10-Flex", "Bayes-D10-Flex (rank 10)", "#2c3e50", "^", 80, (0.018, 1.230)),
        ("Cert-EFP-N16", "Certified $Q$ (EFP $N=16$)", "#27ae60", "*", 150, (0.018, 1.214)),
        ("PT-EFP-N1", "Bipartite-PT-EFP ($N_{\\mathrm{cold}}=1$)", "#2980b9", "o", 80, (0.018, 1.198)),
        ("EFP-N16", "PrO-EFP ($N=16$)", "#1f618d", "*", 155, (0.018, 1.184)),
        ("MFLD-N64", "MFLD ($N=64$, stream)", "#7d3c98", "h", 75, (0.018, 1.172)),
    ]
    for k, lbl, col, mk, sz, xy_txt in plot_pts:
        if k not in evals:
            continue
        x = evals[k]["pit_all"]["ece_rpit"]
        y = evals[k]["nll"]
        ax.scatter(x, y, c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.6)
        ax.annotate(
            lbl, (x, y), xytext=xy_txt, textcoords="data", fontsize=8.0, color=col,
            fontweight="bold" if ("EFP" in k or "Cert" in k) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65, shrinkA=2, shrinkB=4),
            va="center",
        )
    ax.set_xlabel("Randomized PIT Calibration Error ($\\mathrm{ECE}_{\\mathrm{rPIT}}$, lower is better)")
    ax.set_ylabel("Held-Out Ordinal Test NLL (nats, lower is better)")
    ax.set_title("(a) Accuracy vs. Calibration Pareto Front")
    ax.grid(alpha=0.25, linestyle="--")
    ax.set_xlim(-0.001, 0.043)
    ax.set_ylim(1.168, 1.332)

    # Panel B: rPIT Empirical CDF Deviation F_emp(u) - u
    ax = axes[1]
    curve_specs = [
        ("Bayes-D2", "Bayes-D2 (same model)", "#c0392b", "-", 2.0),
        ("Tempered-Bayes-D2", "Tempered-Bayes ($\\eta=0.25$)", "#e67e22", "--", 1.8),
        ("Bayes-D2-Flex", "Bayes-D2-Flex ($\\sigma_0=0.887$)", "#8e44ad", "-.", 1.8),
        ("PT-EFP-N1", "Bipartite-PT-EFP ($N_{\\mathrm{cold}}=1$)", "#2980b9", "-", 2.0),
        ("EFP-N16", "PrO-EFP ($N=16$)", "#1f618d", "--", 2.0),
        ("Cert-EFP-N16", "Certified Frozen $Q_{\\bar z}$ (EFP $N=16$)", "#27ae60", "-", 2.2),
    ]
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    for k, lbl, col, ls, lw in curve_specs:
        if k not in probs:
            continue
        g, emp = rpit_cdf_curve(probs[k], ds.test_y)
        ax.plot(g, emp - g, color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlabel("Nominal PIT Quantile $u$")
    ax.set_ylabel("Calibration Residual $\\hat F_{\\mathrm{rPIT}}(u) - u$")
    ax.set_title("(b) rPIT Calibration Residual Curves")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Central 80% PIT Coverage stratified by All / Polarizing / Consensus
    ax = axes[2]
    cov_methods = [
        ("Bayes-D2", "Bayes\nD2"),
        ("Tempered-Bayes-D2", "Temp\nBayes"),
        ("Bayes-D2-Flex", "Bayes-D2\nFlex"),
        ("Bayes-D10-Flex", "Bayes-D10\nFlex"),
        ("PS-Bip-N16", "PS-Bip\n(N=16)"),
        ("PT-EFP-N1", "PT-EFP\n(N=1)"),
        ("EFP-N16", "PrO-EFP\n(N=16)"),
        ("Cert-EFP-N16", "Cert Q\n(N=16)"),
    ]
    cov_methods = [(k, lbl) for k, lbl in cov_methods if k in evals]
    xs = np.arange(len(cov_methods))
    w = 0.25
    c_all = [evals[k]["pit_all"]["cov80"] for k, _ in cov_methods]
    c_pol = [evals[k]["pit_polarizing"]["cov80"] for k, _ in cov_methods]
    c_con = [evals[k]["pit_consensus"]["cov80"] for k, _ in cov_methods]
    ax.axhline(0.80, color="black", lw=1.2, ls="--", label="Nominal 80%")
    ax.bar(xs - w, c_all, width=w, color="#34495e", label="All test")
    ax.bar(xs, c_pol, width=w, color="#e74c3c", label="Polarizing (top 25% var)")
    ax.bar(xs + w, c_con, width=w, color="#2ecc71", label="Consensus (bot 25% var)")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in cov_methods], fontsize=7.8)
    ax.set_ylim(0.60, 0.86)
    ax.set_ylabel("Empirical 80% PIT Coverage")
    ax.set_title("(c) 80% Coverage: Polarizing vs. Consensus")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_nll_calibration_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Particle Scaling (PrO-EFP O(1/N) Zero-Bias vs PS-MCMC O(1/N^2) Bias) & Certified Fixed-Point Gap ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: D_L(z || z_ref) vs Particle Count N
    ax = axes[0]
    ns_efp = [1, 4, 8, 16]
    dl_efp = [dl_vs_ref["EFP-N1"], dl_vs_ref["EFP-N4"], dl_vs_ref["EFP-N8"], dl_vs_ref["EFP-N16-Bayes"]]
    ax.loglog(ns_efp, dl_efp, "o-", color="#1f618d", lw=2.3, ms=7.5, label="PrO-EFP ($T=20\\mathrm{k}, \\beta=1$, $N=16$ Two-Start)")
    ax.scatter([1], [dl_vs_ref["PT-EFP-N1"]], color="#2980b9", marker="*", s=185, zorder=5, label="Bipartite-PT-EFP ($N_{\\mathrm{cold}}=1$, $R=128$)")
    ns_ps = [8, 16]
    ax.loglog(ns_ps, [dl_vs_ref["PS-Bip-N8"], dl_vs_ref["PS-Bip-N16"]], "s--", color="#16a085", lw=2.0, ms=7, label="PS-MCMC-Bipartite-PiG (matched, 600s)")
    ax.loglog(ns_ps, [dl_vs_ref["PS-Jnt-N8"], dl_vs_ref["PS-Jnt-N16"]], "^:", color="#c0392b", lw=2.0, ms=7.5, label="PS-MCMC-Joint (global HMC, 600s)")
    if all(k in dl_vs_ref for k in ("MFLD-N8", "MFLD-N16", "MFLD-N32", "MFLD-N64")):
        ns_mf = [8, 16, 32, 64]
        dl_mf = [dl_vs_ref[f"MFLD-N{n}"] for n in ns_mf]
        ax.loglog(ns_mf, dl_mf, "h-.", color="#8e44ad", lw=2.1, ms=7.5, label="MFLD ($h=0.10$, whitened Fisher, 600s)")
        ax.axhline(dl_vs_ref["MFLD-N64"], color="#8e44ad", ls=":", alpha=0.45, lw=1.1)
        ax.annotate("$O(h)$ MFLD floor\n($6.5\\times 10^{-5}$ at $N=64$)", (64, dl_vs_ref["MFLD-N64"]), xytext=(-108, -28), textcoords="offset points", fontsize=8.0, color="#6c3483", fontweight="bold")
    # Reference slope O(1/N^2) line through PS-Bip-N8
    n_line = np.array([6.0, 26.0])
    ax.loglog(n_line, dl_vs_ref["PS-Bip-N8"] * (8.0 / n_line) ** 2, "-", color="#16a085", alpha=0.25, lw=1.2)
    ax.annotate("$\\propto N^{-2}$ finite-$N$ bias", (11.5, dl_vs_ref["PS-Bip-N8"] * 0.45), fontsize=8.2, color="#117864")
    ax.annotate("Two-Start\n$7.6\\times 10^{-6}$", (16, dl_vs_ref["EFP-N16-Bayes"]), xytext=(-44, -27), textcoords="offset points", fontsize=8.2, color="#1f618d", fontweight="bold")
    ax.annotate("PT-EFP $N=1$\n$2.3\\times 10^{-5}$", (1, dl_vs_ref["PT-EFP-N1"]), xytext=(9, -15), textcoords="offset points", fontsize=8.2, color="#2980b9", fontweight="bold")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.85, 82)
    ax.set_ylim(4.0e-6, 4.5e-3)
    ax.set_xlabel("Particle Count $N$")
    ax.set_ylabel("Bregman Divergence $D_L(\\bar z \\,\\|\\, \\bar z_{\\mathrm{EFP},16})$")
    ax.set_title("(a) Fixed-Point Accuracy vs. Particle Count $N$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.6)
    ax.grid(True, which="both", alpha=0.25, linestyle="--")

    # Panel B: Certified Frozen-Q_{z_bar} Duality Gap & Frozen vs Streaming Test NLL
    ax = axes[1]
    cert_keys = [
        ("Cert-EFP-N16", "PrO-EFP\n($N=16$)", "EFP-N16", "#27ae60"),
        ("Cert-PT-N1", "PT-EFP\n($N_{\\mathrm{cold}}=1$)", "PT-EFP-N1", "#2980b9"),
        ("Cert-MFLD-N64", "MFLD\n($N=64$)", "MFLD-N64", "#8e44ad"),
        ("Cert-PS-Bip-N16", "PS-MCMC-Bip\n($N=16$)", "PS-Bip-N16", "#c0392b"),
    ]
    cert_keys = [t for t in cert_keys if t[0] in jsons]
    xc = np.arange(len(cert_keys))
    g_plug = [jsons[ck]["gap_plug"] for ck, _, _, _ in cert_keys]
    g_split = [max(jsons[ck]["gap_split"], 1e-6) for ck, _, _, _ in cert_keys]
    g_se = [jsons[ck]["gap_jk_se"] for ck, _, _, _ in cert_keys]
    cols = [c for _, _, _, c in cert_keys]
    ax.bar(xc - 0.17, g_plug, width=0.32, color=cols, alpha=0.45, edgecolor=cols, lw=1.2, label="$G_{\\mathrm{plug}}$ (includes MC var)")
    ax.bar(xc + 0.17, g_split, width=0.32, color=cols, yerr=g_se, capsize=4, label="$G_{\\mathrm{split}}$ (unbiased fixed-point gap $\\pm$ SE)")
    for i, (ck, _, sk, _) in enumerate(cert_keys):
        fnll = jsons[ck]["test_nll"]
        snll = evals[sk]["nll"]
        ax.text(i, max(g_plug[i], g_split[i] + g_se[i]) * 1.18, f"Frozen NLL:\n{fnll:.4f}\n(Stream {snll:.4f})", ha="center", va="bottom", fontsize=8.2)
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _, _ in cert_keys])
    ax.set_ylabel("Certified Frozen-$Q_{\\bar z}$ Duality Gap $D_L(\\mu(Q_{\\bar z}) \\|\\, \\bar z)$")
    ax.set_title("(b) Independent 4-Ladder NRPT Fixed-Point Certification")
    ax.set_ylim(5e-4, 0.15)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax.grid(axis="y", which="both", alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_particle_scaling_and_certification.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Tail Safety (Extreme NLL Shocks) & Confident-Tail Logit Reliability ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Extreme NLL shocks (>5 nats and >8 nats) on 99,844 test ratings
    ax = axes[0]
    shock_keys = [
        ("Bayes-D2", "Bayes-D2\n(same)"),
        ("Tempered-Bayes-D2", "Temp-Bayes\n($\\eta=0.25$)"),
        ("Bayes-D2-Flex", "Bayes-D2\nFlex"),
        ("Bayes-D10-Flex", "Bayes-D10\nFlex"),
        ("PS-Bip-N16", "PS-Bip\n(N=16)"),
        ("PT-EFP-N1", "PT-EFP\n(N=1)"),
        ("EFP-N16", "PrO-EFP\n(N=16)"),
        ("Cert-EFP-N16", "Cert Q\n(N=16)"),
    ]
    shock_keys = [(k, l) for k, l in shock_keys if k in evals]
    xs = np.arange(len(shock_keys))
    gt5 = [evals[k]["n_gt_5_nats"] for k, _ in shock_keys]
    gt8 = [max(evals[k]["n_gt_8_nats"], 0.1) for k, _ in shock_keys]  # plot 0 cleanly
    gt8_raw = [evals[k]["n_gt_8_nats"] for k, _ in shock_keys]
    ax.bar(xs - 0.18, gt5, width=0.35, color="#e67e22", label="Test ratings with NLL $> 5$ nats")
    ax.bar(xs + 0.18, gt8, width=0.35, color="#c0392b", label="Test ratings with NLL $> 8$ nats")
    for i, (v5, v8) in enumerate(zip(gt5, gt8_raw)):
        ax.text(i - 0.18, v5 * 1.12, f"{v5}", ha="center", va="bottom", fontsize=7.8, color="#b95800", fontweight="bold")
        ax.text(i + 0.18, max(v8, 0.25) * 1.15, f"{v8}", ha="center", va="bottom", fontsize=7.8, color="#922b21", fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.15, 6000)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in shock_keys], fontsize=7.8)
    ax.set_ylabel("Count out of 99,844 Test Ratings (log scale)")
    ax.set_title("(a) Catastrophic Tail-Shock Elimination")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(axis="y", which="both", alpha=0.25, linestyle="--")

    # Panel B: 20-bin Logit-Axis Reliability for P(y >= 4)
    ax = axes[1]
    ax.plot([-4.2, 4.2], [-4.2, 4.2], "k:", lw=1.2, label="Perfect calibration")
    for k, lbl, col, mk in [
        ("Bayes-D2", "Bayes-D2 (same model)", "#c0392b", "x"),
        ("Bayes-D2-Flex", "Bayes-D2-Flex ($\\sigma_0=0.887$)", "#8e44ad", "d"),
        ("EFP-N16", "PrO-EFP ($N=16$)", "#1f618d", "o"),
        ("Cert-EFP-N16", "Certified Frozen $Q_{\\bar z}$ ($N=16$)", "#27ae60", "*"),
    ]:
        if k not in evals:
            continue
        bins = evals[k]["bins_ge4"]
        lp = [b["logit_p_bar"] for b in bins]
        ly = [b["logit_y_bar"] for b in bins]
        ax.plot(lp, ly, color=col, marker=mk, ms=4.5, lw=1.6, label=lbl)
    ax.set_xlim(-3.5, 4.0)
    ax.set_ylim(-3.5, 4.0)
    ax.set_xlabel("Predicted Log-Odds $\\mathrm{logit}\\,\\hat P(y \\geq 4)$")
    ax.set_ylabel("Empirical Log-Odds $\\mathrm{logit}\\,\\bar{\\mathbf{1}}(y \\geq 4)$")
    ax.set_title("(b) 20-Bin Logit Reliability Curve for $P(y \\geq 4)$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_tail_safety_and_reliability.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Bias-Reference NRPT Tempering Ladder & Mixing Diagnostics ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # Panel A: Adapted tempering schedules tau_r vs r/(R-1)
    ax = axes[0]
    for ck, lbl, col, ls in [
        ("PT-EFP-N1", "PT-EFP ($N_{\\mathrm{cold}}=1$, MAP Bias-Ref, $R=128$, sw$=0.49$)", "#2980b9", "--"),
        ("Cert-EFP-N16", "Cert-NRPT (EFP $N=16$, Cold Bias-Ref, $R=152$, sw$=0.61$)", "#27ae60", "-"),
        ("Cert-PS-Bip-N16", "Cert-NRPT (PS-Bip $N=16$, Cold Bias-Ref, $R=152$)", "#c0392b", "-."),
    ]:
        if ck not in jsons:
            continue
        taus = np.array(jsons[ck].get("taus", jsons[ck].get("taus_frozen", [])))
        if len(taus) > 0:
            ax.plot(np.linspace(0.0, 1.0, len(taus)), taus, color=col, ls=ls, lw=2.0, label=lbl)
    u = np.linspace(0.0, 1.0, 100)
    ax.plot(u, u, "k:", alpha=0.4, lw=1.0, label="Linear $\\tau = u$")
    ax.plot(u, u ** 2.5, color="#7f8c8d", ls=":", lw=1.2, label="Naive power grid $u^{2.5}$")
    ax.set_xlabel("Normalized Rung Index $r / (R - 1)$")
    ax.set_ylabel("Inverse Temperature $\\tau_r$")
    ax.set_title("(a) Syed-Adapted Bias-Reference NRPT Schedules")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: Thermodynamic Barrier Comparison (Pure Blind vs MAP Bias-Ref vs Cold Bias-Ref)
    ax = axes[1]
    probe_json = sdir / "stage3_biasref_probe.json"
    dpsi_vals = [27300.0, 15944.0, 12507.5]
    lam_vals = [93.0, 69.3, 60.7]
    labels_b = ["Blind Prior\n$\\mathcal{N}(0,I)$", "MAP Bias-Ref\n(PT-EFP $N=1$)", "Cold Bias-Ref\n(4-Lad Certifier)"]
    xb = np.arange(3)
    ax2 = ax.twinx()
    b1 = ax.bar(xb - 0.18, [v / 1000.0 for v in dpsi_vals], width=0.34, color="#3498db", alpha=0.85, label="$\\Delta V_{\\mathrm{eff}}$ (k nats)")
    b2 = ax2.bar(xb + 0.18, lam_vals, width=0.34, color="#e67e22", alpha=0.85, label="Comm. Barrier $\\Lambda$")
    for i, (dv, lm) in enumerate(zip(dpsi_vals, lam_vals)):
        ax.text(i - 0.18, dv / 1000.0 + 0.6, f"{dv/1000:.1f}k", ha="center", fontsize=8.5, color="#1f618d", fontweight="bold")
        ax2.text(i + 0.18, lm + 2.0, f"$\\Lambda={lm:.1f}$", ha="center", fontsize=8.5, color="#b95800", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("Energy Gap $\\Delta V_{\\mathrm{eff}}$ (thousands of nats)", color="#1f618d")
    ax2.set_ylabel("Syed Communication Barrier $\\Lambda$", color="#b95800")
    ax.set_ylim(0, 32)
    ax2.set_ylim(0, 110)
    ax.set_title("(b) Bias-Reference NRPT Barrier Reduction (Blind $U,V$)")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_nrpt_ladder_and_barrier.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] 4 publication figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
