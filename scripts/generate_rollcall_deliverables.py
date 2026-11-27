#!/usr/bin/env python3
"""Generate final publication figures and unified results tables for the 106th Congress PrO experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.eval import compute_test_metrics, paired_bootstrap_nll_diff


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")
FIG_ROOT = Path("/home/dev/pro_efp/figures/rollcall")


def _load_with_alg1_bank(chamber: str, bpv: float, slug: str) -> Dict[str, Any]:
    run_dir = RESULTS_ROOT / slug
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    bpv_tag = "bpv0p04" if abs(bpv - 0.04) < 1e-12 else f"bpv{str(bpv).replace('.', 'p')}"
    base_dir = RESULTS_ROOT / f"{chamber.lower()}_{bpv_tag}"
    i1 = run_or_load_pscl_ideal(ds, base_dir / "pscl_ideal_1d", d=1, bpv=bpv)
    ref_nll = -i1["log_p_true_test"]

    a1_npz = np.load(run_dir / "alg1_N8.npz")
    bank_entry = None
    if "bank_pi_hat_test" in a1_npz:
        bm = compute_test_metrics(
            ds.test_y,
            a1_npz["bank_pi_hat_test"],
            a1_npz["bank_log_pi_yea_test"],
            a1_npz["bank_log_pi_nay_test"],
            a1_npz["bank_log_p_true_test"],
            n_bins=20,
        )
        boot = paired_bootstrap_nll_diff(bm["nll_vec"], ref_nll, n_resamples=1_000, seed=0)
        bm["method"] = "Algorithm 1 (bank)"
        bm["N"] = 8
        bm["nll_diff_vs_ideal1d"] = boot["diff"]
        bm["nll_diff_se"] = boot["se"]
        bm["nll_diff_z"] = boot["z_score"]
        bm["bootstrap"] = boot
        bm["wall_seconds"] = s["alg1_diag"]["wall_seconds"]
        bm["gap_plugin"] = s["fresh_chains"]["alg1_N8"]["gap_plugin"]
        bm["plugin_bias_direct"] = s["fresh_chains"]["alg1_N8"]["plugin_bias_direct"]
        bm.pop("nll_vec", None)
        bank_entry = bm

    return {"summary": s, "alg1_bank": bank_entry}


def plot_house_reliability_comparison(
    house_bpv004: Dict[str, Any],
    house_bpv1: Dict[str, Any],
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Two-panel logit-logit reliability figure for 106th House: bpv=0.04 (var 25) and bpv=1.0 (var 1)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=200, sharey=True)

    panels = [
        (axes[0], house_bpv004, "106th House — Item Prior Variance 25 (bpv = 0.04, pscl default)"),
        (axes[1], house_bpv1, "106th House — Item Prior Variance 1 (bpv = 1.0, spec knob)"),
    ]

    styles = {
        "IDEAL-1D": {"color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.0, "ms": 4.8, "zorder": 3},
        "IDEAL-2D": {"color": "#2ca02c", "marker": "s", "ls": "--", "lw": 1.8, "ms": 4.5, "zorder": 3},
        "DW-NOMINATE*": {"color": "#7f7f7f", "marker": "^", "ls": ":", "lw": 1.6, "ms": 4.6, "zorder": 2},
        "Algorithm 1 (bank)": {"color": "#d62728", "marker": "D", "ls": "-", "lw": 2.3, "ms": 5.0, "zorder": 6},
        "Algorithm 1 (fresh Q_z)": {"color": "#e377c2", "marker": "x", "ls": ":", "lw": 1.5, "ms": 5.2, "zorder": 4},
        "MFLD (N=8)": {"color": "#ff7f0e", "marker": "v", "ls": "-.", "lw": 1.7, "ms": 4.6, "zorder": 4},
        "MFLD (N=64)": {"color": "#9467bd", "marker": "P", "ls": "--", "lw": 2.0, "ms": 5.2, "zorder": 5},
    }

    prob_ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]
    logit_ticks = [math.log(p / (1.0 - p)) for p in prob_ticks]
    prob_labels = ["0.1%", "1%", "5%", "20%", "50%", "80%", "95%", "99%", "99.9%"]

    for ax, pack, title in panels:
        rows = pack["summary"]["table_rows"]
        plot_items = []
        for r in rows:
            nm = "Algorithm 1 (fresh Q_z)" if r["method"] == "Algorithm 1" else r["method"]
            plot_items.append((nm, r))
            if r["method"] == "Algorithm 1" and pack["alg1_bank"] is not None:
                plot_items.append(("Algorithm 1 (bank)", pack["alg1_bank"]))

        for nm, item in plot_items:
            bins = item["bins"]
            xs = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
            ys = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
            st = styles[nm]
            lbl = f"{nm} (NLL={item['nll']:.4f}, ECE={item['ece']:.4f})"
            ax.plot(
                xs, ys,
                color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                marker=st["marker"], markersize=st["ms"], label=lbl,
                zorder=st["zorder"], alpha=0.92,
            )

        ax.plot([-11, 11], [-11, 11], color="black", lw=1.1, ls="-", alpha=0.55, label="Perfect calibration", zorder=1)
        ax.set_xlim(-10.5, 10.5)
        ax.set_ylim(-6.5, 6.8)
        ax.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=10.5)
        ax.set_title(title, fontsize=10.8, pad=24)
        ax.grid(True, linestyle=":", alpha=0.45)

        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        vis_x = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if -10.5 <= lt <= 10.5]
        ax_top.set_xticks([v[0] for v in vis_x])
        ax_top.set_xticklabels([v[1] for v in vis_x], fontsize=8.0)

        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    axes[0].set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=10.5)
    ax_right = axes[1].twinx()
    ax_right.set_ylim(axes[1].get_ylim())
    vis_y = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if -6.5 <= lt <= 6.8]
    ax_right.set_yticks([v[0] for v in vis_y])
    ax_right.set_yticklabels([v[1] for v in vis_y], fontsize=8.5)
    ax_right.set_ylabel("Empirical Yea frequency", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_senate_lambda_and_nrpt(out_png: Path, out_pdf: Path) -> None:
    """Two-panel Senate summary: (A) lambda phase transition (NLL & gap vs lambda/n), (B) NRPT-HMC certification at bpv=1.0, lambda=n."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Load Senate runs
    s_sqrtn = json.loads((RESULTS_ROOT / "senate_bpv0p04_lam_sqrtn/summary.json").read_text())
    s_sqrtnd = json.loads((RESULTS_ROOT / "senate_bpv0p04_lam_sqrtnd/summary.json").read_text())
    s_04n = json.loads((RESULTS_ROOT / "senate_bpv1p0_lam_0p4/summary.json").read_text())
    s_1n = json.loads((RESULTS_ROOT / "senate_bpv1p0/summary.json").read_text())
    nrpt = json.loads((RESULTS_ROOT / "senate_bpv1p0/nrpt_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=200)

    # Panel A: Gap vs lambda/n across Senate ablation (log-log)
    # Use NRPT split/plugin gap at lambda=n (bpv=1.0) and fresh HMC gaps for unimodal lambda <= 0.4n
    lams = np.array([
        s_sqrtn["lam_scale"],
        s_sqrtnd["lam_scale"],
        s_04n["lam_scale"],
        1.0,
    ])
    a1_gaps = np.array([
        s_sqrtn["fresh_chains"]["alg1_N8"]["gap_plugin"],
        s_sqrtnd["fresh_chains"]["alg1_N8"]["gap_plugin"],
        s_04n["fresh_chains"]["alg1_N8"]["gap_plugin"],
        nrpt["alg1_N8"]["gap_plugin"],
    ])
    m8_gaps = np.array([
        s_sqrtn["fresh_chains"]["mfld_N8"]["gap_plugin"],
        s_sqrtnd["fresh_chains"]["mfld_N8"]["gap_plugin"],
        s_04n["fresh_chains"]["mfld_N8"]["gap_plugin"],
        nrpt["mfld_N8"]["gap_plugin"],
    ])
    m64_gaps = np.array([
        s_sqrtn["fresh_chains"]["mfld_N64"]["gap_plugin"],
        s_sqrtnd["fresh_chains"]["mfld_N64"]["gap_plugin"],
        s_04n["fresh_chains"]["mfld_N64"]["gap_plugin"],
        nrpt["mfld_N64"]["gap_plugin"],
    ])

    ax1.loglog(lams, a1_gaps, "D-", color="#d62728", lw=2.2, ms=6.5, label="Algorithm 1 (N=8)")
    ax1.loglog(lams, m8_gaps, "v-.", color="#ff7f0e", lw=2.0, ms=6.5, label="MFLD (N=8)")
    ax1.loglog(lams, m64_gaps, "P--", color="#9467bd", lw=2.0, ms=6.5, label="MFLD (N=64)")
    ax1.axvline(0.62, color="gray", ls=":", lw=1.3, alpha=0.85)
    ax1.set_xlim(3.3e-3, 2.4)
    ax1.set_ylim(2.8e-4, 9.5e-2)
    ax1.text(0.54, 7.0e-4, "Unimodal\nregime", ha="right", va="bottom", fontsize=8.5, color="#444444")
    ax1.text(0.70, 7.0e-4, "Multimodal\n(NRPT @ $\\lambda=n$)", ha="left", va="bottom", fontsize=8.3, color="#444444")

    labels_x = [r"$\sqrt{n}$", r"$\sqrt{nd}$", r"$0.4n$", r"$n$"]
    ax1.set_xticks(lams)
    ax1.set_xticklabels(labels_x, fontsize=9.5)
    ax1.tick_params(axis="x", which="minor", bottom=False)
    ax1.set_xlabel(r"Data weight $\lambda$ (shown at $\lambda/n$ on log scale)", fontsize=10.5)
    ax1.set_ylabel(r"Estimated fixed-point gap $\widehat{G}(z)/\lambda$", fontsize=10.5)
    ax1.set_title("A. 106th Senate: Solver Gap Across $\\lambda$ Regimes", fontsize=11)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9.0, frameon=True)

    # Panel B: Multimodal Senate (bpv=1.0, lam=n) reliability curves (Bank/Cloud + NRPT Q_z)
    rows_1n = {r["method"]: r for r in s_1n["table_rows"]}
    sen_pack = _load_with_alg1_bank("senate", 1.0, "senate_bpv1p0")

    b_items = [
        ("IDEAL-1D", rows_1n["IDEAL-1D"], "#1f77b4", "o", "-", 2.0),
        ("IDEAL-2D", rows_1n["IDEAL-2D"], "#2ca02c", "s", "--", 1.8),
        ("Algorithm 1 (bank)", sen_pack["alg1_bank"], "#d62728", "D", "-", 2.3),
        ("Algorithm 1 (NRPT Q_z)", nrpt["alg1_N8"], "#e377c2", "x", ":", 1.7),
        ("MFLD (N=8, cloud)", rows_1n["MFLD (N=8)"], "#ff7f0e", "v", "-.", 1.7),
        ("MFLD (N=64, cloud)", rows_1n["MFLD (N=64)"], "#9467bd", "P", "--", 2.0),
    ]
    for nm, it, col, mk, ls, lw in b_items:
        xs = np.array([b["logit_pi_bar"] for b in it["bins"]], dtype=np.float64)
        ys = np.array([b["logit_y_bar"] for b in it["bins"]], dtype=np.float64)
        ax2.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=4.6, alpha=0.92,
                 label=f"{nm} (NLL={it['nll']:.4f}, ECE={it['ece']:.4f})")
    ax2.plot([-10, 10], [-10, 10], color="black", lw=1.1, alpha=0.55, label="Perfect calibration")
    ax2.set_xlim(-9.5, 9.5)
    ax2.set_ylim(-7.5, 7.5)
    ax2.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=10.5)
    ax2.set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=10.5)
    ax2.set_title("B. 106th Senate (bpv=1.0, $\\lambda=n$): Reliability Curves", fontsize=11)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def _export_full_table(pack: Dict[str, Any], out_dir: Path) -> None:
    """Export unified results table (MD + CSV) including both Algorithm 1 (bank) and Algorithm 1 (fresh Q_z)."""
    import csv
    rows_out: List[Dict[str, Any]] = []
    for r in pack["summary"]["table_rows"]:
        if r["method"] == "Algorithm 1":
            if pack["alg1_bank"] is not None:
                b = dict(pack["alg1_bank"])
                b["method"] = "Algorithm 1 (bank, last 1/3)"
                rows_out.append(b)
            f = dict(r)
            f["method"] = "Algorithm 1 (fresh Q_z)"
            rows_out.append(f)
        else:
            rows_out.append(dict(r))

    header = [
        "Method", "N", "NLL", "Diff vs IDEAL-1D (SE)",
        "Brier", "ECE", "Est. gap G(z)/λ (L.4 bias)", "Wall time (s)",
    ]
    md_lines = [
        "| " + " | ".join(header) + " |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    csv_rows = []
    for r in rows_out:
        n_str = "—" if r.get("N") is None else str(r["N"])
        nll_str = f"{r['nll']:.5f}"
        if r["method"] == "IDEAL-1D":
            diff_str = "0.00000 (ref)"
        else:
            diff_str = f"{r['nll_diff_vs_ideal1d']:+.5f} ({r['nll_diff_se']:.5f})"
        brier_str = f"{r['brier']:.5f}"
        ece_str = f"{r['ece']:.5f}"
        if r.get("gap_plugin") is None:
            gap_str = "—"
        else:
            gap_str = f"{r['gap_plugin']:.2e} ({r['plugin_bias_direct']:.2e})"
        w = r.get("wall_seconds")
        wall_str = "—" if (w is None or (isinstance(w, float) and math.isnan(w))) else f"{w:.1f}"
        md_lines.append(
            f"| {r['method']} | {n_str} | {nll_str} | {diff_str} | {brier_str} | {ece_str} | {gap_str} | {wall_str} |"
        )
        csv_rows.append({
            "method": r["method"],
            "N": "" if r.get("N") is None else r["N"],
            "nll": f"{r['nll']:.6f}",
            "nll_diff_vs_ideal1d": f"{r['nll_diff_vs_ideal1d']:.6f}",
            "nll_diff_se": f"{r['nll_diff_se']:.6f}",
            "brier": f"{r['brier']:.6f}",
            "ece": f"{r['ece']:.6f}",
            "test_acc": f"{r['test_acc']:.6f}",
            "gap_plugin": "" if r.get("gap_plugin") is None else f"{r['gap_plugin']:.6e}",
            "plugin_bias_direct": "" if r.get("plugin_bias_direct") is None else f"{r['plugin_bias_direct']:.6e}",
            "wall_seconds": "" if (w is None or (isinstance(w, float) and math.isnan(w))) else f"{w:.2f}",
        })

    (out_dir / "results_table_full.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with open(out_dir / "results_table_full.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def main() -> None:
    h004 = _load_with_alg1_bank("house", 0.04, "house_bpv0p04")
    h1 = _load_with_alg1_bank("house", 1.0, "house_bpv1p0")
    _export_full_table(h004, RESULTS_ROOT / "house_bpv0p04")
    _export_full_table(h1, RESULTS_ROOT / "house_bpv1p0")

    plot_house_reliability_comparison(
        h004,
        h1,
        out_png=FIG_ROOT / "house_reliability_curves_comparison.png",
        out_pdf=FIG_ROOT / "house_reliability_curves_comparison.pdf",
    )
    plot_senate_lambda_and_nrpt(
        out_png=FIG_ROOT / "senate_lambda_and_nrpt_summary.png",
        out_pdf=FIG_ROOT / "senate_lambda_and_nrpt_summary.pdf",
    )
    print("Generated final figures in", FIG_ROOT)


if __name__ == "__main__":
    main()
