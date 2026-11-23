#!/usr/bin/env python3
"""Generate all Field-Level PrO vs Bayes Prototype v2 deliverables under `results/field_level_v2_proto/`:

  1. `metrics_master.csv`
  2. `quintile_metrics.csv`
  3. 5 Publication Figures (PDF + PNG at 300 DPI):
       - `fig1_nll_vs_c.{pdf,png}`
       - `fig2_paired_diffs.{pdf,png}`
       - `fig3_quintile_calibration.{pdf,png}`
       - `fig4_transfer_coherence.{pdf,png}`
       - `fig5_global_marginals.{pdf,png}`
  4. `prototype_v2_report.md` (concise factual summary, §10)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import gaussian_kde

from pro_efp.field_level.model import GLOBAL_PARAM_NAMES, GLOBAL_PARAM_NAMES_B2, TRUTH_PHYS
from pro_efp.field_level_v2.fourier_basis import LAMBDA_CUTOFF_DEFAULT
from pro_efp.field_level_v2.model_v2 import format_priors_and_bijectors_markdown

RESULTS_DIR_DEFAULT = REPO_ROOT / "results" / "field_level_v2_proto"
CELLS_ORDER = ("A-D0", "A-D1", "B-D0", "B-D1", "B-D2")

plt.rcParams.update(
    {
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

COLORS = {
    "B1": "#333333",
    "B2": "#238b45",
    "P-bank": "#0b4f8a",
    "P-fresh": "#d95f02",
    "random_prior": "#984ea3",
    "P2-bank": "#1b9e77",
    "P2-fresh": "#e7298a",
}


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _f(v: Any) -> float:
    if v is None or v == "" or v == "NaN":
        return float("nan")
    if v == "Inf":
        return float("inf")
    if v == "-Inf":
        return float("-inf")
    return float(v)


def _fmt(v: Any, digits: int = 5) -> str:
    x = _f(v)
    return "—" if not math.isfinite(x) else f"{x:.{digits}f}"


def _fmt_signed(v: Any, digits: int = 5) -> str:
    x = _f(v)
    return "—" if not math.isfinite(x) else f"{x:+.{digits}f}"


def _fmt_sci(v: Any) -> str:
    x = _f(v)
    return "—" if not math.isfinite(x) else f"{x:.2e}"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _save_fig(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _extract_master_row(
    tier: str,
    m: Dict[str, Any],
    S_override: Optional[int] = None,
    nll_test_override: Optional[float] = None,
    nll_val_override: Optional[float] = None,
    paired_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta = m.get("meta", {})
    dg = m.get("mcmc_diagnostics", {})
    paired = paired_override if paired_override is not None else (m.get("paired_vs_bayes") or {})
    gm = m.get("global_marginals", {})
    fdet = m.get("field_det", {})
    fL = m.get("field_L", {})

    row: Dict[str, Any] = {
        "seed": int(meta.get("seed", 0)),
        "tier": tier,
        "M": int(meta.get("M", 0)),
        "config": str(meta.get("config", "")),
        "scenario": str(meta.get("scenario", "")),
        "cell": str(meta.get("cell", "")),
        "pair": int(meta.get("pair", 1)),
        "method": str(meta.get("method", "")),
        "c": _f(meta.get("c_val")),
        "start": str(meta.get("start", "")),
        "eval_source": str(meta.get("eval_source", "")),
        "S": int(S_override if S_override is not None else m.get("n_draws", 512)),
        "nll_test": _f(nll_test_override if nll_test_override is not None else m.get("nll_test")),
        "nll_val": _f(nll_val_override if nll_val_override is not None else m.get("nll_val")),
        "oracle_nll_test": _f(m.get("oracle_nll_test")),
        "paired_diff_vs_bayes": _f(paired.get("mean_diff")),
        "paired_boot_se": _f(paired.get("boot_se")),
        "paired_ci95_lo": _f(paired.get("ci95_lo")),
        "paired_ci95_hi": _f(paired.get("ci95_hi")),
        "crps": float("nan") if S_override is not None else _f(m.get("crps")),
        "pit_ks": float("nan") if S_override is not None else _f(m.get("pit_ks")),
        "hdr68_cov": float("nan") if S_override is not None else _f(m.get("hdr68_cov")),
        "hdr68_width": float("nan") if S_override is not None else _f(m.get("hdr68_width")),
        "hdr95_cov": float("nan") if S_override is not None else _f(m.get("hdr95_cov")),
        "hdr95_width": float("nan") if S_override is not None else _f(m.get("hdr95_width")),
        "T_det_mean": float("nan") if S_override is not None else _f(fdet.get("T_mean")),
        "R_det_mean": float("nan") if S_override is not None else _f(fdet.get("R_mean")),
        "T_L_mean": float("nan") if S_override is not None else _f(fL.get("T_mean")),
        "R_L_mean": float("nan") if S_override is not None else _f(fL.get("R_mean")),
        "achieved_eevpd": _f(m.get("achieved_eevpd")),
        "min_ess": _f(dg.get("min_ess")),
        "max_rhat": _f(dg.get("max_rhat")),
        "stop_reason": str(m.get("stop_reason", "")),
        "hit_eval_cap": bool(m.get("hit_eval_cap", False)),
        "eps_frozen": _f(m.get("eps_frozen", m.get("eps_prod"))),
        "mean_accept": _f(m.get("mean_tail_accept", m.get("mean_accept"))),
        "G_ema": _f(m.get("final_G_ema")),
        "D_fp": _f(m.get("D_fp")),
        "pbank_minus_pfresh_nll": _f(m.get("pbank_minus_pfresh_nll_test")),
        "boundary_proximity_flag": bool(m.get("boundary_proximity_flag", False)),
        "boundary_proximity_params": ",".join(m.get("boundary_proximity_params", [])),
        "total_grad_evals": int(m.get("total_grad_evals", 0)),
        "wall_seconds": _f(m.get("wall_seconds")),
        "peak_gpu_mb": _f(m.get("peak_gpu_mb")),
    }
    for pname in GLOBAL_PARAM_NAMES_B2:
        gs = gm.get(pname, {})
        row[f"{pname}_mean"] = _f(gs.get("mean"))
        row[f"{pname}_sd"] = _f(gs.get("sd"))
        row[f"{pname}_q025"] = _f(gs.get("q025"))
        row[f"{pname}_q975"] = _f(gs.get("q975"))
    return row


def collect_v2_runs(
    results_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    master_rows: List[Dict[str, Any]] = []
    quintile_rows: List[Dict[str, Any]] = []
    index: Dict[str, Any] = {}

    for seed_dir in sorted(results_dir.glob("seed*")):
        if not seed_dir.is_dir():
            continue
        for tier_dir in sorted(seed_dir.glob("tier*")):
            if not tier_dir.is_dir():
                continue
            tier = tier_dir.name  # tier1_32 or tier2_64
            for cell_dir in sorted(tier_dir.iterdir()):
                if not cell_dir.is_dir() or cell_dir.name not in CELLS_ORDER:
                    continue
                for fit_dir in sorted(cell_dir.iterdir()):
                    if not fit_dir.is_dir():
                        continue
                    for fname in ("fit_metrics.json", "pbank_metrics.json", "pfresh_metrics.json"):
                        fpath = fit_dir / fname
                        if not fpath.exists():
                            continue
                        m = load_json(fpath)
                        meta = m.get("meta", {})
                        key = (
                            f"seed{meta.get('seed', 0)}/{tier}/{meta.get('cell')}/"
                            f"{meta.get('method')}/{meta.get('c_val')}/{meta.get('start')}/{meta.get('eval_source')}"
                        )
                        index[key] = (m, fit_dir)
                        master_rows.append(_extract_master_row(tier, m))

                        # Optional S = 4,096 draw-count check row (§7.7)
                        ext = m.get("extra_draw_check_4096")
                        if ext is not None:
                            master_rows.append(
                                _extract_master_row(
                                    tier,
                                    m,
                                    S_override=int(ext.get("n_draws", 4096)),
                                    nll_test_override=_f(ext.get("nll_test")),
                                    nll_val_override=_f(ext.get("nll_val")),
                                    paired_override=ext.get("paired_vs_bayes"),
                                )
                            )

                        # Quintile rows (§7.4)
                        pq_list = m.get("paired_vs_bayes_quintiles") or []
                        pq_by_q = {int(x["quintile"]): x for x in pq_list}
                        for qr in m.get("quintiles_true", []):
                            qnum = int(qr["quintile"])
                            pq = pq_by_q.get(qnum, {})
                            quintile_rows.append(
                                {
                                    "seed": int(meta.get("seed", 0)),
                                    "tier": tier,
                                    "M": int(meta.get("M", 0)),
                                    "config": str(meta.get("config", "")),
                                    "scenario": str(meta.get("scenario", "")),
                                    "cell": str(meta.get("cell", "")),
                                    "pair": int(meta.get("pair", 1)),
                                    "method": str(meta.get("method", "")),
                                    "c": _f(meta.get("c_val")),
                                    "start": str(meta.get("start", "")),
                                    "eval_source": str(meta.get("eval_source", "")),
                                    "quintile": qnum,
                                    "n_voxels": int(qr.get("n_voxels", 0)),
                                    "delta_lo": _f(qr.get("delta_lo")),
                                    "delta_hi": _f(qr.get("delta_hi")),
                                    "nll": _f(qr.get("nll")),
                                    "paired_diff_vs_bayes": _f(pq.get("mean_diff")),
                                    "paired_boot_se": _f(pq.get("boot_se")),
                                    "crps": _f(qr.get("crps")),
                                    "pit_ks": _f(qr.get("pit_ks")),
                                    "hdr68_cov": _f(qr.get("hdr68_cov")),
                                    "hdr68_width": _f(qr.get("hdr68_width")),
                                    "hdr95_cov": _f(qr.get("hdr95_cov")),
                                    "hdr95_width": _f(qr.get("hdr95_width")),
                                }
                            )
    return master_rows, quintile_rows, index


def _tiers_present(index: Dict[str, Any], seed: int = 0) -> List[Tuple[str, str]]:
    out = []
    for t, lbl in (("tier1_32", r"$32^3$"), ("tier2_64", r"$64^3$")):
        if any(k.startswith(f"seed{seed}/{t}/") for k in index):
            out.append((t, lbl))
    return out


# ---------------------------------------------------------------------------
# Publication Figures (fig1 - fig5, §10)
# ---------------------------------------------------------------------------


def make_fig1_nll_vs_c(results_dir: Path, index: Dict[str, Any], seed: int = 0) -> None:
    tiers = _tiers_present(index, seed)
    if not tiers:
        return
    fig, axes = plt.subplots(len(tiers), 5, figsize=(15.5, 3.4 * len(tiers)), squeeze=False, constrained_layout=True)

    for r_idx, (tier, tlbl) in enumerate(tiers):
        c_vals = [0.1, 0.5, 1.0, 2.0, 32.0] if "32" in tier else [0.1, 1.0, 32.0]
        for c_idx, cell in enumerate(CELLS_ORDER):
            ax = axes[r_idx, c_idx]
            b1 = index.get(f"seed{seed}/{tier}/{cell}/B1/None/kaiser_warm/B1", (None, None))[0]
            b2 = index.get(f"seed{seed}/{tier}/{cell}/B2/None/kaiser_warm/B2", (None, None))[0]
            if b1:
                ax.axhline(_f(b1["nll_test"]), color=COLORS["B1"], ls="--", lw=1.6, label="B1")
            if b2:
                ax.axhline(_f(b2["nll_test"]), color=COLORS["B2"], ls=":", lw=1.6, label="B2")

            xs_b, ys_b, xs_f, ys_f = [], [], [], []
            for cv in c_vals:
                pb = index.get(f"seed{seed}/{tier}/{cell}/P1/{cv}/b1_warm/P-bank", (None, None))[0]
                pf = index.get(f"seed{seed}/{tier}/{cell}/P1/{cv}/b1_warm/P-fresh", (None, None))[0]
                if pb:
                    xs_b.append(cv)
                    ys_b.append(_f(pb["nll_test"]))
                if pf:
                    xs_f.append(cv)
                    ys_f.append(_f(pf["nll_test"]))
            if xs_b:
                ax.semilogx(xs_b, ys_b, "o-", color=COLORS["P-bank"], lw=1.8, ms=5.5, label="P1 (P-bank)")
            if xs_f:
                ax.semilogx(xs_f, ys_f, "s--", color=COLORS["P-fresh"], lw=1.5, ms=5.0, label="P1 (P-fresh)")

            # Overlay P2 at c=1.0 if present
            p2b = index.get(f"seed{seed}/{tier}/{cell}/P2/1.0/b2_warm/P-bank", (None, None))[0]
            p2f = index.get(f"seed{seed}/{tier}/{cell}/P2/1.0/b2_warm/P-fresh", (None, None))[0]
            if p2b:
                ax.scatter([1.0], [_f(p2b["nll_test"])], marker="D", s=45, color=COLORS["P2-bank"], zorder=5, label="P2 (P-bank)")
            if p2f:
                ax.scatter([1.0], [_f(p2f["nll_test"])], marker="^", s=45, color=COLORS["P2-fresh"], zorder=5, label="P2 (P-fresh)")

            ax.set_xticks(c_vals)
            ax.set_xticklabels([f"{c:g}" for c in c_vals])
            if r_idx == 0:
                ax.set_title(cell)
            if c_idx == 0:
                ax.set_ylabel(rf"{tlbl}: Test NLL ($\downarrow$ better)")
            if r_idx == len(tiers) - 1:
                ax.set_xlabel(r"$c = \lambda / n_{\mathrm{train}}$")
            if r_idx == 0 and c_idx == 0:
                ax.legend(frameon=True, fontsize=6.8, ncol=1)

    fig.suptitle(r"Held-Out Test NLL vs. Regularization Scale $c$ (Seed 0)", fontsize=11.5)
    _save_fig(fig, results_dir / "fig1_nll_vs_c")


def make_fig2_paired_diffs(results_dir: Path, index: Dict[str, Any], seed: int = 0) -> None:
    tiers = _tiers_present(index, seed)
    if not tiers:
        return
    fig, axes = plt.subplots(len(tiers), 5, figsize=(15.5, 3.4 * len(tiers)), squeeze=False, constrained_layout=True)

    for r_idx, (tier, tlbl) in enumerate(tiers):
        c_vals = [0.1, 0.5, 1.0, 2.0, 32.0] if "32" in tier else [0.1, 1.0, 32.0]
        x_pos = np.arange(len(c_vals), dtype=np.float64)
        for c_idx, cell in enumerate(CELLS_ORDER):
            ax = axes[r_idx, c_idx]
            ax.axhline(0.0, color="#222222", ls="--", lw=1.1)

            xb, yb, eb, xf, yf, ef = [], [], [], [], [], []
            for i, cv in enumerate(c_vals):
                pb = index.get(f"seed{seed}/{tier}/{cell}/P1/{cv}/b1_warm/P-bank", (None, None))[0]
                pf = index.get(f"seed{seed}/{tier}/{cell}/P1/{cv}/b1_warm/P-fresh", (None, None))[0]
                if pb and pb.get("paired_vs_bayes"):
                    xb.append(i - 0.12)
                    yb.append(_f(pb["paired_vs_bayes"]["mean_diff"]))
                    eb.append(2.0 * _f(pb["paired_vs_bayes"]["boot_se"]))
                if pf and pf.get("paired_vs_bayes"):
                    xf.append(i + 0.12)
                    yf.append(_f(pf["paired_vs_bayes"]["mean_diff"]))
                    ef.append(2.0 * _f(pf["paired_vs_bayes"]["boot_se"]))
            if xb:
                ax.errorbar(xb, yb, yerr=eb, fmt="o-", color=COLORS["P-bank"], lw=1.6, ms=5, capsize=3, label=r"P1$-$B1 (P-bank)")
            if xf:
                ax.errorbar(xf, yf, yerr=ef, fmt="s--", color=COLORS["P-fresh"], lw=1.4, ms=4.5, capsize=3, label=r"P1$-$B1 (P-fresh)")

            # P2 - B2 at c=1.0
            if 1.0 in c_vals:
                i1 = c_vals.index(1.0)
                p2b = index.get(f"seed{seed}/{tier}/{cell}/P2/1.0/b2_warm/P-bank", (None, None))[0]
                p2f = index.get(f"seed{seed}/{tier}/{cell}/P2/1.0/b2_warm/P-fresh", (None, None))[0]
                if p2b and p2b.get("paired_vs_bayes"):
                    ax.errorbar(
                        [i1 - 0.25], [_f(p2b["paired_vs_bayes"]["mean_diff"])],
                        yerr=[2.0 * _f(p2b["paired_vs_bayes"]["boot_se"])],
                        fmt="D", color=COLORS["P2-bank"], ms=5.5, capsize=3, label=r"P2$-$B2 (P-bank)"
                    )
                if p2f and p2f.get("paired_vs_bayes"):
                    ax.errorbar(
                        [i1 + 0.25], [_f(p2f["paired_vs_bayes"]["mean_diff"])],
                        yerr=[2.0 * _f(p2f["paired_vs_bayes"]["boot_se"])],
                        fmt="^", color=COLORS["P2-fresh"], ms=5.5, capsize=3, label=r"P2$-$B2 (P-fresh)"
                    )

            ax.set_xticks(x_pos)
            ax.set_xticklabels([f"{c:g}" for c in c_vals])
            if r_idx == 0:
                ax.set_title(cell)
            if c_idx == 0:
                ax.set_ylabel(rf"{tlbl}: $\Delta\mathrm{{NLL}}$ (PrO $-$ Bayes, $\pm 2\mathrm{{SE}}$)")
            if r_idx == len(tiers) - 1:
                ax.set_xlabel(r"$c = \lambda / n_{\mathrm{train}}$")
            if r_idx == 0 and c_idx == 0:
                ax.legend(frameon=True, fontsize=6.6)

    fig.suptitle(r"Paired Voxelwise Test NLL Differences ($\mathrm{PrO} - \mathrm{Bayes}$, $<0$ favors PrO, $\pm 2\times$ Bootstrap SE)", fontsize=11.0)
    _save_fig(fig, results_dir / "fig2_paired_diffs")


def make_fig3_quintile_calibration(results_dir: Path, index: Dict[str, Any], seed: int = 0) -> None:
    tiers = _tiers_present(index, seed)
    if not tiers:
        return
    # Prefer Tier 2 (64^3) if complete across all 5 cells, else Tier 1 (32^3)
    tier, tlbl = tiers[-1]
    if not all(f"seed{seed}/{tier}/{c}/B1/None/kaiser_warm/B1" in index for c in CELLS_ORDER):
        tier, tlbl = tiers[0]

    fig, axes = plt.subplots(4, 5, figsize=(16.0, 11.2), constrained_layout=True)
    qx = np.arange(1, 6)

    for col, cell in enumerate(CELLS_ORDER):
        b1 = index.get(f"seed{seed}/{tier}/{cell}/B1/None/kaiser_warm/B1", (None, None))[0]
        b2 = index.get(f"seed{seed}/{tier}/{cell}/B2/None/kaiser_warm/B2", (None, None))[0]
        pb = index.get(f"seed{seed}/{tier}/{cell}/P1/1.0/b1_warm/P-bank", (None, None))[0]
        pf = index.get(f"seed{seed}/{tier}/{cell}/P1/1.0/b1_warm/P-fresh", (None, None))[0]
        if not (b1 and pb and pf):
            continue

        # Row 0: Paired NLL diff (P1 - B1) by true-density quintile with +/- 2 SE
        ax = axes[0, col]
        ax.axhline(0.0, color="#222222", ls="--", lw=1.0)
        pq_b = pb.get("paired_vs_bayes_quintiles", [])
        pq_f = pf.get("paired_vs_bayes_quintiles", [])
        if pq_b:
            ax.errorbar(
                qx - 0.08, [_f(r["mean_diff"]) for r in pq_b],
                yerr=[2.0 * _f(r["boot_se"]) for r in pq_b],
                fmt="o-", color=COLORS["P-bank"], lw=1.6, ms=4.5, capsize=2.5, label="P1-bank − B1"
            )
        if pq_f:
            ax.errorbar(
                qx + 0.08, [_f(r["mean_diff"]) for r in pq_f],
                yerr=[2.0 * _f(r["boot_se"]) for r in pq_f],
                fmt="s--", color=COLORS["P-fresh"], lw=1.4, ms=4.5, capsize=2.5, label="P1-fresh − B1"
            )
        ax.set_title(cell)
        ax.set_xticks(qx)
        ax.set_xticklabels([f"Q{i}" for i in qx])
        if col == 0:
            ax.set_ylabel(r"$\Delta\mathrm{NLL}$ (P1 $-$ B1)")
            ax.legend(frameon=True, fontsize=7.0)

        # Row 1: 95% and 68% HDR coverage by quintile
        ax = axes[1, col]
        ax.axhline(0.95, color="#888888", ls=":", lw=1.0)
        ax.axhline(0.68, color="#888888", ls=":", lw=1.0)
        for lbl, md, col_c, mk in (
            ("B1", b1, COLORS["B1"], "^"),
            ("P-bank", pb, COLORS["P-bank"], "o"),
            ("P-fresh", pf, COLORS["P-fresh"], "s"),
        ):
            qs = md["quintiles_true"]
            ax.plot(qx, [_f(r["hdr95_cov"]) for r in qs], f"{mk}-", color=col_c, lw=1.5, ms=4, label=f"{lbl} 95%")
            ax.plot(qx, [_f(r["hdr68_cov"]) for r in qs], f"{mk}--", color=col_c, lw=1.0, ms=3.5, alpha=0.75)
        ax.set_ylim(0.35, 1.03)
        ax.set_xticks(qx)
        ax.set_xticklabels([f"Q{i}" for i in qx])
        if col == 0:
            ax.set_ylabel("HDR Coverage (95% / 68%)")
            ax.legend(frameon=True, fontsize=6.8, loc="lower left")

        # Row 2: 95% and 68% HDR width by quintile
        ax = axes[2, col]
        for lbl, md, col_c, mk in (
            ("B1", b1, COLORS["B1"], "^"),
            ("P-bank", pb, COLORS["P-bank"], "o"),
            ("P-fresh", pf, COLORS["P-fresh"], "s"),
        ):
            qs = md["quintiles_true"]
            ax.plot(qx, [_f(r["hdr95_width"]) for r in qs], f"{mk}-", color=col_c, lw=1.5, ms=4, label=f"{lbl} W95")
            ax.plot(qx, [_f(r["hdr68_width"]) for r in qs], f"{mk}--", color=col_c, lw=1.0, ms=3.5, alpha=0.75)
        ax.set_xticks(qx)
        ax.set_xticklabels([f"Q{i}" for i in qx])
        ax.set_xlabel(r"True Density Quintile Q1 (void) $\to$ Q5 (peak)")
        if col == 0:
            ax.set_ylabel("HDR Width (95% / 68%)")
            ax.legend(frameon=True, fontsize=6.8, loc="upper left")

        # Row 3: PIT histograms
        ax = axes[3, col]
        edges = np.asarray(b1["pit_hist_edges"], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        w = edges[1] - edges[0]
        ax.axhline(1.0, color="#666666", ls="--", lw=1.0)
        for lbl, md, col_c in (
            ("B1", b1, COLORS["B1"]),
            ("P-bank", pb, COLORS["P-bank"]),
            ("P-fresh", pf, COLORS["P-fresh"]),
        ):
            cnts = np.asarray(md["pit_hist_counts"], dtype=np.float64)
            dens = cnts / (np.sum(cnts) * w)
            ax.step(centers, dens, where="mid", color=col_c, lw=1.5, label=f"{lbl} (KS={_f(md['pit_ks']):.3f})")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(r"PIT $u_i$")
        if col == 0:
            ax.set_ylabel("PIT Density")
        ax.legend(frameon=True, fontsize=6.6)

    fig.suptitle(rf"Density-Quintile Paired NLL, HDR Coverage/Width, and PIT Calibration ({tlbl}, $c=1.0$, Seed 0)", fontsize=11.5)
    _save_fig(fig, results_dir / "fig3_quintile_calibration")


def make_fig4_transfer_coherence(results_dir: Path, index: Dict[str, Any], seed: int = 0) -> None:
    tiers = _tiers_present(index, seed)
    if not tiers:
        return
    c_plot = [0.1, 1.0, 32.0]
    c_colors = {0.1: "#6baed6", 1.0: "#0b4f8a", 32.0: "#08306b"}

    n_rows = 2 * len(tiers)
    fig, axes = plt.subplots(n_rows, 5, figsize=(16.0, 3.0 * n_rows), squeeze=False, constrained_layout=True)

    for t_idx, (tier, tlbl) in enumerate(tiers):
        for col, cell in enumerate(CELLS_ORDER):
            b1 = index.get(f"seed{seed}/{tier}/{cell}/B1/None/kaiser_warm/B1", (None, None))[0]
            if not b1:
                continue
            ks = np.array([_f(v) for v in b1["k_bin_centers"]], dtype=np.float64)
            counts = np.array([_f(v) for v in b1["k_bin_counts"]], dtype=np.float64)
            valid = counts > 0

            for sub_r, (metric_key, ylabel) in enumerate(
                (("T_med", rf"{tlbl}: Transfer $T(k)$"), ("R_med", rf"{tlbl}: Coherence $R(k)$"))
            ):
                r_idx = 2 * t_idx + sub_r
                ax = axes[r_idx, col]
                if sub_r == 0:
                    ax.axhline(1.0, color="#666666", ls="--", lw=0.9)
                if cell.startswith("B-"):
                    ax.axvline(
                        LAMBDA_CUTOFF_DEFAULT,
                        color="#aa0000",
                        ls=":",
                        lw=1.1,
                        label=r"$\Lambda=0.18$" if (r_idx == 0 and col == 2) else None,
                    )
                y_b1 = np.array([_f(v) for v in b1["field_det"][metric_key]], dtype=np.float64)
                m_b1 = valid & np.isfinite(y_b1)
                ax.plot(ks[m_b1], y_b1[m_b1], color=COLORS["B1"], lw=1.8, ls="--", label="B1")
                for cv in c_plot:
                    pb = index.get(f"seed{seed}/{tier}/{cell}/P1/{cv}/b1_warm/P-bank", (None, None))[0]
                    if pb:
                        y_p = np.array([_f(v) for v in pb["field_det"][metric_key]], dtype=np.float64)
                        m_p = valid & np.isfinite(y_p)
                        ax.plot(
                            ks[m_p],
                            y_p[m_p],
                            color=c_colors[cv],
                            lw=1.6,
                            label=f"P1 (c={cv:g})",
                        )
                if r_idx == 0:
                    ax.set_title(cell)
                if sub_r == 1:
                    ax.set_ylim(-0.05, 1.05)
                if r_idx == n_rows - 1:
                    ax.set_xlabel(r"$k$ ($h\,\mathrm{Mpc}^{-1}$)")
                if col == 0:
                    ax.set_ylabel(ylabel)
                if r_idx == 0 and col in (0, 2):
                    ax.legend(frameon=True, fontsize=6.8)

    fig.suptitle(r"Fourier Transfer $T(k)$ and Coherence $R(k)$ Across Configurations, Tiers & $c$ (Seed 0)", fontsize=11.5)
    _save_fig(fig, results_dir / "fig4_transfer_coherence")


def make_fig5_global_marginals(results_dir: Path, index: Dict[str, Any], seed: int = 0) -> None:
    tiers = _tiers_present(index, seed)
    if not tiers:
        return
    tier, tlbl = tiers[0]  # Tier 1 has all 5 random_prior runs AND P2
    param_labels = [r"$\Omega_m$", r"$\sigma_8$", r"$b_1$", r"$b_2$", r"$b_{s^2}$", r"$b_{\nabla^2}$", r"$\sigma_\epsilon$ (P2/B2)"]
    truths = [TRUTH_PHYS[n] for n in GLOBAL_PARAM_NAMES] + [1.0]

    fig, axes = plt.subplots(5, 7, figsize=(16.5, 10.5), constrained_layout=True)

    for r_idx, cell in enumerate(CELLS_ORDER):
        b1_e = index.get(f"seed{seed}/{tier}/{cell}/B1/None/kaiser_warm/B1")
        b2_e = index.get(f"seed{seed}/{tier}/{cell}/B2/None/kaiser_warm/B2")
        pb_e = index.get(f"seed{seed}/{tier}/{cell}/P1/1.0/b1_warm/P-bank")
        pf_e = index.get(f"seed{seed}/{tier}/{cell}/P1/1.0/b1_warm/P-fresh")
        pr_e = index.get(f"seed{seed}/{tier}/{cell}/P1/1.0/random_prior/P-bank")
        p2_e = index.get(f"seed{seed}/{tier}/{cell}/P2/1.0/b2_warm/P-bank")
        if not (b1_e and pb_e and pf_e):
            continue

        arr_b1 = np.load(b1_e[1] / "global_draws.npz")["draws"]
        arr_b2 = np.load(b2_e[1] / "global_draws.npz")["draws"] if b2_e else None
        arr_pb = np.load(pb_e[1] / "pbank_global_draws.npz")["draws"]
        arr_pf = np.load(pf_e[1] / "pfresh_global_draws.npz")["draws"]
        arr_pr = np.load(pr_e[1] / "pbank_global_draws.npz")["draws"] if pr_e else None
        arr_p2 = np.load(p2_e[1] / "pbank_global_draws.npz")["draws"] if p2_e else None

        for c_idx in range(7):
            ax = axes[r_idx, c_idx]
            ax.axvline(truths[c_idx], color="#000000", ls="--", lw=1.0, label="Truth" if (r_idx == 0 and c_idx == 0) else None)
            series = []
            if c_idx == 6:
                if arr_b2 is not None:
                    series.append(("B2", arr_b2[:, 6], COLORS["B2"]))
                if arr_p2 is not None:
                    series.append(("P2-bank", arr_p2[:, 6], COLORS["P2-bank"]))
            else:
                series.append(("B1", arr_b1[:, c_idx], COLORS["B1"]))
                series.append(("P1-bank", arr_pb[:, c_idx], COLORS["P-bank"]))
                series.append(("P1-fresh", arr_pf[:, c_idx], COLORS["P-fresh"]))
                if arr_pr is not None:
                    series.append(("P1-rand", arr_pr[:, c_idx], COLORS["random_prior"]))

            if series:
                all_v = np.concatenate([v for _, v, _ in series])
                lo, hi = float(np.min(all_v)), float(np.max(all_v))
                span = max(hi - lo, 1.0e-3)
                xs = np.linspace(lo - 0.15 * span, hi + 0.15 * span, 180)
                for lbl, vals, col_c in series:
                    if float(np.std(vals)) > 1.0e-9:
                        kde = gaussian_kde(vals)
                        ax.plot(xs, kde(xs), color=col_c, lw=1.4, label=lbl if (r_idx == 0 and c_idx in (0, 6)) else None)
                        ax.fill_between(xs, 0.0, kde(xs), color=col_c, alpha=0.12)

            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(param_labels[c_idx])
            if c_idx == 0:
                ax.set_ylabel(cell)

    axes[0, 0].legend(frameon=True, fontsize=6.6)
    axes[0, 6].legend(frameon=True, fontsize=6.6)
    fig.suptitle(rf"Global Parameter 1D Marginals: Bayes vs P-bank, P-fresh, and random_prior ({tlbl}, $c=1.0$, Seed 0)", fontsize=11.5)
    _save_fig(fig, results_dir / "fig5_global_marginals")


# ---------------------------------------------------------------------------
# Concise Factual Report (§10)
# ---------------------------------------------------------------------------


def write_prototype_v2_report(
    results_dir: Path,
    master_rows: List[Dict[str, Any]],
    index: Dict[str, Any],
    seed: int = 0,
) -> None:
    pf_path = results_dir / "preflight_summary.json"
    pf = load_json(pf_path) if pf_path.exists() else {}

    lines = [
        "# Field-Level PrO vs Bayes: Prototype v2 Factual Report",
        "",
        "## 1. Exact Priors and Bijector Jacobians",
        "",
        format_priors_and_bijectors_markdown(),
        "",
        "## 2. Pre-Flight Measurements (§9)",
        "",
        "| Grid $M^3$ | Config | $n_{\\text{train}}$ | $k_{\\text{modes}}$ | $k$ (Pair 1) | $k$ (Pair 2) | $\\rho = k/n_{\\text{train}}$ (P1) | $\\mathrm{Var}(\\delta_{\\text{det}}(\\theta^\\star))$ | $\\mathrm{Var}(\\delta^A - \\delta^B)$ (`D2`) |",
        "| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pf.get("rows", []):
        lines.append(
            f"| ${r['M']}^3$ | `{r['config']}` | {r['n_train']:,} | {r['k_modes']:,} "
            f"| {r['k_pair1']:,} | {r['k_pair2']:,} | {r['rho_pair1']:.4f} "
            f"| {r['var_delta_det_truth']:.5f} | {_fmt(r.get('var_d2_high_k_residual'), 5)} |"
        )

    # Section 3: Bayes MCLMC (MN2) Summary
    bayes_rows = [
        r for r in master_rows
        if r["seed"] == seed and r["method"] in ("B1", "B2") and r["S"] == 512
    ]
    lines.extend(["", "## 3. Bayes (`B1`, `B2`) MCLMC (MN2) Fits ($S = 512$)", ""])
    lines.append("| Tier | Cell | Method | $\\mathrm{NLL}_{\\text{test}}$ | $\\mathrm{NLL}_{\\text{val}}$ | CRPS | PIT KS | HDR95 Cov | HDR95 W | $\\langle\\Delta E^2\\rangle/k$ | $\\min\\mathrm{ESS}$ | $\\max\\hat{R}$ | Stop Reason | Grads | Wall (s) | Bnd? |")
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |")
    for r in bayes_rows:
        lines.append(
            f"| {r['tier']} | {r['cell']} | `{r['method']}` | {_fmt(r['nll_test'])} | {_fmt(r['nll_val'])} "
            f"| {_fmt(r['crps'])} | {_fmt(r['pit_ks'], 4)} | {_fmt(r['hdr95_cov'], 3)} | {_fmt(r['hdr95_width'], 3)} "
            f"| {_fmt_sci(r['achieved_eevpd'])} | {_fmt(r['min_ess'], 1)} | {_fmt(r['max_rhat'], 3)} "
            f"| `{r['stop_reason']}` | {r['total_grad_evals']:,} | {_fmt(r['wall_seconds'], 1)} | {'YES' if r['boundary_proximity_flag'] else 'no'} |"
        )

    # Section 4: PrO vs Bayes Matched-Pair Results (P1 vs B1 and P2 vs B2)
    pro_rows = [
        r for r in master_rows
        if r["seed"] == seed and r["method"] in ("P1", "P2") and r["S"] == 512
    ]
    lines.extend(["", "## 4. Matched-Pair PrO vs Bayes Results ($S = 512$, Paired $\\mathrm{PrO} - \\mathrm{Bayes}$)", ""])
    lines.append("| Tier | Cell | Method | $c$ | Start | Source | $\\mathrm{NLL}_{\\text{test}}$ | $\\Delta\\mathrm{NLL}$ | Boot SE | CRPS | HDR95 Cov | $R(k)$ | $\\epsilon_{\\text{frz}}$ | Acc | $G_{\\text{ema}}$ | $D_{\\text{fp}}$ | Wall (s) | Bnd? |")
    lines.append("| :--- | :---: | :---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in pro_rows:
        lines.append(
            f"| {r['tier']} | {r['cell']} | `{r['method']}` | {r['c']:g} | `{r['start']}` | `{r['eval_source']}` "
            f"| {_fmt(r['nll_test'])} | {_fmt_signed(r['paired_diff_vs_bayes'])} | {_fmt(r['paired_boot_se'])} "
            f"| {_fmt(r['crps'])} | {_fmt(r['hdr95_cov'], 3)} | {_fmt(r['R_det_mean'], 4)} "
            f"| {_fmt(r['eps_frozen'], 4)} | {_fmt(r['mean_accept'], 3)} | {_fmt_sci(r['G_ema'])} "
            f"| {_fmt_sci(r['D_fp'])} | {_fmt(r['wall_seconds'], 1)} | {'YES' if r['boundary_proximity_flag'] else 'no'} |"
        )

    # Section 5: Draw-count check (S = 512 vs S = 4,096, §7.7)
    ext_rows = [r for r in master_rows if r["seed"] == seed and r["S"] == 4096]
    if ext_rows:
        lines.extend(["", "## 5. Draw-Count Sensitivity Check ($S = 512$ vs $S = 4,096$, Tier 1, $c = 1.0$)", ""])
        lines.append("| Cell | Method | Source | $\\mathrm{NLL}_{\\text{test}}$ ($S=512$) | $\\mathrm{NLL}_{\\text{test}}$ ($S=4096$) | $\\Delta\\mathrm{NLL}$ ($S=512$) | $\\Delta\\mathrm{NLL}$ ($S=4096$) | Boot SE ($4096$) |")
        lines.append("| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        lookup_512 = {
            (r["tier"], r["cell"], r["method"], r["c"] if math.isfinite(r["c"]) else None, r["start"], r["eval_source"]): r
            for r in master_rows if r["seed"] == seed and r["S"] == 512
        }
        for r in ext_rows:
            k512 = (r["tier"], r["cell"], r["method"], r["c"] if math.isfinite(r["c"]) else None, r["start"], r["eval_source"])
            r5 = lookup_512.get(k512, {})
            lines.append(
                f"| {r['cell']} | `{r['method']}` | `{r['eval_source']}` "
                f"| {_fmt(r5.get('nll_test'))} | {_fmt(r['nll_test'])} "
                f"| {_fmt_signed(r5.get('paired_diff_vs_bayes'))} | {_fmt_signed(r['paired_diff_vs_bayes'])} "
                f"| {_fmt(r['paired_boot_se'])} |"
            )

    # Section 6: Initialization Sensitivity (b1_warm vs random_prior, §8)
    rand_rows = [r for r in pro_rows if r["start"] == "random_prior" and r["eval_source"] == "P-bank"]
    if rand_rows:
        lines.extend(["", "## 6. Initialization Sensitivity (`b1_warm` vs `random_prior`, $c = 1.0$, `P-bank`)", ""])
        lines.append("| Tier | Cell | $\\mathrm{NLL}$ (`b1_warm`) | $\\mathrm{NLL}$ (`random_prior`) | $\\Delta\\mathrm{NLL}$ | $R(k)$ (`warm` / `rand`) | $\\Omega_m$ (`warm` / `rand`) | $\\sigma_8$ (`warm` / `rand`) |")
        lines.append("| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |")
        warm_map = {
            (r["tier"], r["cell"]): r
            for r in pro_rows if r["start"] == "b1_warm" and r["method"] == "P1" and abs(r["c"] - 1.0) < 1e-9 and r["eval_source"] == "P-bank"
        }
        for rr in rand_rows:
            wr = warm_map.get((rr["tier"], rr["cell"]))
            if not wr:
                continue
            lines.append(
                f"| {rr['tier']} | {rr['cell']} | {_fmt(wr['nll_test'])} | {_fmt(rr['nll_test'])} "
                f"| {_fmt_signed(rr['nll_test'] - wr['nll_test'])} "
                f"| {_fmt(wr['R_det_mean'], 3)} / {_fmt(rr['R_det_mean'], 3)} "
                f"| {_fmt(wr['Omega_m_mean'], 3)} / {_fmt(rr['Omega_m_mean'], 3)} "
                f"| {_fmt(wr['sigma8_mean'], 3)} / {_fmt(rr['sigma8_mean'], 3)} |"
            )

    # Runtime breakdown
    tot_bayes_s = sum(_f(r["wall_seconds"]) for r in bayes_rows if math.isfinite(_f(r["wall_seconds"])))
    tot_pbank_s = sum(_f(r["wall_seconds"]) for r in pro_rows if r["eval_source"] == "P-bank" and math.isfinite(_f(r["wall_seconds"])))
    tot_pfresh_s = sum(_f(r["wall_seconds"]) for r in pro_rows if r["eval_source"] == "P-fresh" and math.isfinite(_f(r["wall_seconds"])))
    lines.extend(
        [
            "",
            "## 7. Runtime Breakdown (Seed 0)",
            "",
            f"- **Bayes (`B1`, `B2` MCLMC MN2):** {tot_bayes_s / 60.0:.1f} min ({len(bayes_rows)} fits)",
            f"- **PrO EFP (`P-bank`):** {tot_pbank_s / 60.0:.1f} min ({sum(1 for r in pro_rows if r['eval_source'] == 'P-bank')} fits)",
            f"- **PrO Independent Chains (`P-fresh`):** {tot_pfresh_s / 60.0:.1f} min ({sum(1 for r in pro_rows if r['eval_source'] == 'P-fresh')} fits)",
            f"- **Total Wall Time:** {(tot_bayes_s + tot_pbank_s + tot_pfresh_s) / 3600.0:.2f} hours",
            "",
            "## 8. Reproducibility CLI Commands",
            "",
            "```bash",
            ".venv/bin/pytest tests/test_field_level_v2.py -v",
            ".venv/bin/python scripts/run_field_level_v2.py --tier tier1 --seed 0 --t32 100000",
            ".venv/bin/python scripts/run_field_level_v2.py --tier tier2 --seed 0 --t64 60000",
            ".venv/bin/python scripts/generate_field_level_v2_deliverables.py --results-dir results/field_level_v2_proto",
            "```",
            "",
        ]
    )
    (results_dir / "prototype_v2_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Field-Level PrO vs Bayes v2 deliverables.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rdir = args.results_dir

    master_rows, quintile_rows, index = collect_v2_runs(rdir)
    _write_csv(rdir / "metrics_master.csv", master_rows)
    _write_csv(rdir / "quintile_metrics.csv", quintile_rows)

    make_fig1_nll_vs_c(rdir, index, seed=args.seed)
    make_fig2_paired_diffs(rdir, index, seed=args.seed)
    make_fig3_quintile_calibration(rdir, index, seed=args.seed)
    make_fig4_transfer_coherence(rdir, index, seed=args.seed)
    make_fig5_global_marginals(rdir, index, seed=args.seed)

    write_prototype_v2_report(rdir, master_rows, index, seed=args.seed)
    print(f"Prototype v2 deliverables generated under {rdir}", flush=True)


if __name__ == "__main__":
    main()
