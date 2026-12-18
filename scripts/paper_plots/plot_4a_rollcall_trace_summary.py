#!/usr/bin/env python3
"""Plot 4a — Roll-Call (106th U.S. Congress, lambda=n): Online Trace + Dumbbell Summary.

Reads exclusively from `results/paper_plots/rollcall/`:
  - `{chamber}_5seed_online_traces.json` (if present with >=2 seeds -> shaded ±1 SE mean traces!)
    falling back to `{chamber}_seed0_online_traces.json`
  - `{chamber}_5seed_qz_certs.json` (if present with >=2 seeds -> multi-seed mean ±1 SE error bars!)
    falling back to `{chamber}_seed0_qz_certs.json`
  - `{chamber}_5seed_summary.csv`

Generates (for each chamber requested: senate, house):
  - `figures/paper_plots/rollcall/exp_rollcall_{chamber}_trace_summary.{pdf,png}`
  - `figures/paper_plots/rollcall/exp_rollcall_{chamber}_trace_time.{pdf,png}`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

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
    apply_icml_style,
    labels_dict,
    save_figure,
    style_axes,
    update_manifest,
)

RC_DIR = DATA_ROOT / "rollcall"


def _format_sci_short(val: float) -> str:
    if not np.isfinite(val):
        return "—"
    if val >= 0.01:
        return f"{val:.2f}"
    exp = int(np.floor(np.log10(max(val, 1e-30))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


def _aggregate_trace_across_seeds(
    seeds_dict: Dict[str, Any], slug: str, mode: str, *, clip_20k: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Return (x_mean, y_mean, y_se, n_seeds) across all seeds containing `slug`."""
    seed_xs: List[np.ndarray] = []
    seed_ys: List[np.ndarray] = []
    common_steps: np.ndarray | None = None

    for sk in sorted(seeds_dict.keys(), key=lambda z: int(z)):
        sols = seeds_dict[sk].get("solvers", {})
        if slug not in sols:
            continue
        pts = sols[slug]["trace"]
        steps = np.array([p["step"] for p in pts], dtype=np.int64)
        if mode == "iter":
            xs = np.array([p["step"] / 1000.0 for p in pts], dtype=np.float64)
        elif mode == "iter_log":
            xs = np.array([float(p["step"]) for p in pts], dtype=np.float64)
        else:
            xs = np.array([p["wall_s"] for p in pts], dtype=np.float64)
        ys = np.array([p["tail_nll"] for p in pts], dtype=np.float64)
        m = steps >= 100
        if clip_20k and mode in ("iter", "iter_log"):
            m = m & (steps <= 20_050)
        if not np.any(m):
            continue
        st_m, x_m, y_m = steps[m], xs[m], ys[m]
        if common_steps is None:
            common_steps = st_m
            seed_xs.append(x_m)
            seed_ys.append(y_m)
        elif len(st_m) == len(common_steps) and np.array_equal(st_m, common_steps):
            seed_xs.append(x_m)
            seed_ys.append(y_m)

    if not seed_ys:
        return None
    X = np.vstack(seed_xs)
    Y = np.vstack(seed_ys)
    n_s = Y.shape[0]
    x_mean = np.mean(X, axis=0)
    y_mean = np.mean(Y, axis=0)
    y_se = np.std(Y, axis=0, ddof=1) / np.sqrt(n_s) if n_s >= 2 else np.zeros_like(y_mean)
    return x_mean, y_mean, y_se, n_s


def _aggregate_certs(chamber: str, certs_s0: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """Merge multi-seed certs if present, returning per-slug aggregated stats + max multi-seed count."""
    ms_path = RC_DIR / f"{chamber}_5seed_qz_certs.json"
    out: Dict[str, Dict[str, Any]] = {}
    for k, rec in certs_s0.items():
        out[k] = {
            "ens_mean": float(rec.get("ens_nll_seed0", np.nan)),
            "ens_se": 0.0,
            "qz_mean": float(rec["qz_nll"]),
            "qz_se": 0.0,
            "gap_mean": float(rec.get("gap_plugin", np.nan)),
            "gap_se": 0.0,
            "n_seeds": 1,
        }
    max_n = 1
    if ms_path.exists():
        ms = json.loads(ms_path.read_text(encoding="utf-8")).get("seeds", {})
        by_key: Dict[str, List[Dict[str, Any]]] = {}
        for sk in sorted(ms.keys(), key=lambda z: int(z)):
            for k, rec in ms[sk].items():
                by_key.setdefault(k, []).append(rec)
        for k, recs in by_key.items():
            if len(recs) < 2:
                continue
            n_s = len(recs)
            max_n = max(max_n, n_s)
            ens_vals = np.array([float(r.get("ens_nll", r.get("ens_nll_seed0", np.nan))) for r in recs], dtype=np.float64)
            qz_vals = np.array([float(r["qz_nll"]) for r in recs], dtype=np.float64)
            gap_vals = np.array([float(r.get("gap_plugin", np.nan)) for r in recs], dtype=np.float64)
            ens_ok = ens_vals[np.isfinite(ens_vals)]
            gap_ok = gap_vals[np.isfinite(gap_vals)]
            out[k] = {
                "ens_mean": float(np.mean(ens_ok)) if len(ens_ok) else float("nan"),
                "ens_se": float(np.std(ens_ok, ddof=1) / np.sqrt(len(ens_ok))) if len(ens_ok) >= 2 else 0.0,
                "qz_mean": float(np.mean(qz_vals)),
                "qz_se": float(np.std(qz_vals, ddof=1) / np.sqrt(n_s)),
                "gap_mean": float(np.mean(gap_ok)) if len(gap_ok) else float("nan"),
                "gap_se": float(np.std(gap_ok, ddof=1) / np.sqrt(len(gap_ok))) if len(gap_ok) >= 2 else 0.0,
                "n_seeds": n_s,
            }
    return out, max_n


def plot_chamber(chamber: str, method_name: str) -> None:
    L = labels_dict(method_name)
    tr_s0_path = RC_DIR / f"{chamber}_seed0_online_traces.json"
    tr_ms_path = RC_DIR / f"{chamber}_5seed_online_traces.json"
    ct_s0_path = RC_DIR / f"{chamber}_seed0_qz_certs.json"

    tr_s0 = json.loads(tr_s0_path.read_text(encoding="utf-8"))
    certs_s0 = json.loads(ct_s0_path.read_text(encoding="utf-8"))

    # Build seeds_dict for trace aggregation
    if tr_ms_path.exists():
        ms_data = json.loads(tr_ms_path.read_text(encoding="utf-8"))
        seeds_dict = ms_data.get("seeds", {})
    else:
        seeds_dict = {
            "0": {
                "seed": 0,
                "refs": tr_s0["refs"],
                "solvers": tr_s0["solvers"],
            }
        }

    # Count how many seeds have complete N=16 traces
    n16_req = ("stride_block_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k")
    complete_n16_seeds = [
        sk for sk, sd in seeds_dict.items()
        if all(sl in sd.get("solvers", {}) for sl in n16_req)
    ]
    n_trace_seeds = max(1, len(complete_n16_seeds))

    # Multi-seed Bayes reference lines matching the active seeds
    ref_seeds = complete_n16_seeds if len(complete_n16_seeds) >= 2 else ["0"]
    b1_vals = np.array([float(seeds_dict[sk]["refs"]["ideal_1d_nll"]) for sk in ref_seeds if sk in seeds_dict], dtype=np.float64)
    b2_vals = np.array([float(seeds_dict[sk]["refs"]["ideal_2d_nll"]) for sk in ref_seeds if sk in seeds_dict], dtype=np.float64)
    b1_mean, b1_se = float(np.mean(b1_vals)), (float(np.std(b1_vals, ddof=1) / np.sqrt(len(b1_vals))) if len(b1_vals) >= 2 else 0.0)
    b2_mean, b2_se = float(np.mean(b2_vals)), (float(np.std(b2_vals, ddof=1) / np.sqrt(len(b2_vals))) if len(b2_vals) >= 2 else 0.0)

    certs_agg, n_cert_seeds = _aggregate_certs(chamber, certs_s0)

    if chamber == "senate":
        curve_specs = [
            ("stride_block_N16_T20k", f"{L['stride']} ($N=16$)", dict(color=PALETTE["stride"], ls="-", lw=1.45, zorder=6)),
            ("stride_block_N1_T20k", f"{L['stride']} ($N=1$)", dict(color=PALETTE["stride"], ls="--", lw=1.15, alpha=0.88, zorder=5)),
            ("pp_block_N16_T20k", f"{L['pp_block']} ($N=16$)", dict(color=PALETTE["pp_mcmc"], ls="-", lw=1.20, zorder=4)),
            ("pp_joint_N16_T20k", f"{L['pp_joint']} ($N=16$)", dict(color=PALETTE["pp_joint"], ls="-.", lw=1.05, zorder=3)),
            ("mfld_N16_T20k", f"{L['mfld']} ($N=16$)", dict(color=PALETTE["mfld"], ls="-", lw=1.15, zorder=4)),
        ]
        # Keep STRIDE-NRPT (seed0) in single-seed view; omit from pure multi-seed SE panel to avoid mixing 1-seed & 5-seed
        if n_trace_seeds == 1:
            curve_specs.insert(2, ("stride_nrpt_N1_T30k", f"{L['stride_nrpt']} ($N=1$)", dict(color=PALETTE["stride_dark"], ls=":", lw=1.25, zorder=5)))

        if n_cert_seeds >= 2:
            # Show clean 5-seed certified rows at N=16 + STRIDE N=1
            db_specs = [
                ("stride_block_N16_T20k", f"{L['stride']} ($N=16$)", PALETTE["stride"]),
                ("stride_block_N1_T20k", f"{L['stride']} ($N=1$)", PALETTE["stride_light"]),
                ("pp_block_N16_T20k", f"{L['pp_block']} ($N=16$)", PALETTE["pp_mcmc"]),
                ("pp_joint_N16_T20k", f"{L['pp_joint']} ($N=16$)", PALETTE["pp_joint"]),
                ("mfld_N16_T20k", f"{L['mfld']} ($N=16$)", PALETTE["mfld"]),
            ]
        else:
            db_specs = [
                ("stride_block_N64_T20k", f"{L['stride']} ($N=64$)", PALETTE["stride"]),
                ("stride_block_N16_T20k", f"{L['stride']} ($N=16$)", PALETTE["stride"]),
                ("stride_nrpt_N1_T60k", f"{L['stride']}-NRPT ($N=1$)", PALETTE["stride_dark"]),
                ("stride_block_N8_T20k", f"{L['stride']} ($N=8$)", PALETTE["stride"]),
                ("stride_block_N1_T20k", f"{L['stride']} ($N=1$)", PALETTE["stride_light"]),
                ("pp_block_N64_T20k", f"{L['pp_block']} ($N=64$)", PALETTE["pp_mcmc"]),
                ("pp_block_N16_T20k", f"{L['pp_block']} ($N=16$)", PALETTE["pp_mcmc"]),
                ("pp_joint_N16_T20k", f"{L['pp_joint']} ($N=16$)", PALETTE["pp_joint"]),
                ("pp_joint_N64_T20k", f"{L['pp_joint']} ($N=64$)", PALETTE["pp_joint"]),
                ("mfld_N16_T20k", f"{L['mfld']} ($N=16$)", PALETTE["mfld"]),
                ("mfld_N64_T20k", f"{L['mfld']} ($N=64$)", PALETTE["mfld"]),
            ]
        y_lim_a = (0.234, 0.266)
        x_lim_b = (0.228, 0.585) if n_cert_seeds >= 2 else (0.228, 0.560)
        ch_title = "Senate"
    else:
        curve_specs = [
            ("stride_block_N16_T20k", f"{L['stride']} ($N=16$)", dict(color=PALETTE["stride"], ls="-", lw=1.45, zorder=6)),
            ("stride_block_N1_T20k", f"{L['stride']} ($N=1$)", dict(color=PALETTE["stride"], ls="--", lw=1.20, alpha=0.88, zorder=5)),
            ("pp_block_N16_T20k", f"{L['pp_block']} ($N=16$)", dict(color=PALETTE["pp_mcmc"], ls="-", lw=1.20, zorder=4)),
            ("pp_joint_N16_T20k", f"{L['pp_joint']} ($N=16$)", dict(color=PALETTE["pp_joint"], ls="-.", lw=1.10, zorder=3)),
            ("mfld_N16_T20k", f"{L['mfld']} ($N=16$)", dict(color=PALETTE["mfld"], ls="-", lw=1.15, zorder=4)),
        ]
        db_specs = [
            ("stride_block_N16_T20k", f"{L['stride']} ($N=16$)", PALETTE["stride"]),
            ("stride_block_N1_T20k", f"{L['stride']} ($N=1$)", PALETTE["stride_light"]),
            ("pp_block_N16_T20k", f"{L['pp_block']} ($N=16$)", PALETTE["pp_mcmc"]),
            ("pp_joint_N16_T20k", f"{L['pp_joint']} ($N=16$)", PALETTE["pp_joint"]),
            ("mfld_N16_T20k", f"{L['mfld']} ($N=16$)", PALETTE["mfld"]),
        ]
        y_lim_a = (0.244, 0.296)
        x_lim_b = None
        ch_title = "House"

    db_rows = [(k, lab, col, certs_agg[k]) for k, lab, col in db_specs if k in certs_agg]
    use_seeds_dict = {sk: seeds_dict[sk] for sk in (complete_n16_seeds if n_trace_seeds >= 2 else ["0"]) if sk in seeds_dict}

    for mode in ("iter", "iter_log", "time"):
        fig_h = 2.55 if (chamber == "senate" and n_cert_seeds == 1) else 2.30
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FULL_WIDTH_W, fig_h),
            gridspec_kw=dict(width_ratios=[1.05, 1.12], wspace=0.46, left=0.075, right=0.985, top=0.88, bottom=0.17),
        )

        # ---- Panel A: Online held-out NLL trace (with ±1 SE shading when >=2 seeds) ----
        ax_a.axhline(b1_mean, color=PALETTE["bayes_1"], ls="--", lw=0.85, zorder=1, label="Bayes ($k=1$)")
        if b1_se > 0:
            ax_a.axhspan(b1_mean - b1_se, b1_mean + b1_se, color=PALETTE["bayes_1"], alpha=0.08, lw=0, zorder=0)
        ax_a.axhline(b2_mean, color=PALETTE["bayes_2"], ls=":", lw=0.95, zorder=1, label="Bayes ($k=2$)")
        if b2_se > 0:
            ax_a.axhspan(b2_mean - b2_se, b2_mean + b2_se, color=PALETTE["bayes_2"], alpha=0.08, lw=0, zorder=0)

        max_x = 0.0
        for slug, lab, st in curve_specs:
            agg_t = _aggregate_trace_across_seeds(use_seeds_dict, slug, mode, clip_20k=(chamber == "senate"))
            if agg_t is None:
                continue
            xs, ys, yse, ns = agg_t
            max_x = max(max_x, float(np.max(xs)))
            ax_a.plot(xs, ys, label=lab, **st)
            if ns >= 2:
                ax_a.fill_between(xs, ys - yse, ys + yse, color=st["color"], alpha=0.16, lw=0, zorder=st["zorder"] - 1)

        ax_a.set_ylim(*y_lim_a)
        seed_tag = rf"{n_trace_seeds} seeds, $\pm 1\,\mathrm{{SE}}$" if n_trace_seeds >= 2 else r"$\lambda = n$"
        if mode == "iter":
            ax_a.set_xlim(0.0, 20.5)
            ax_a.set_xlabel(r"Iteration $t$ ($\times 10^3$)")
            ax_a.set_title(rf"(a) {ch_title} online NLL vs. iteration ({seed_tag})")
        elif mode == "iter_log":
            ax_a.set_xscale("log")
            ax_a.set_xlim(90.0, max(2.2e4, max_x * 1.10))
            ax_a.set_xlabel(r"Iteration $t$ (log scale)")
            ax_a.set_title(rf"(a) {ch_title} online NLL vs. iteration ({seed_tag})")
        else:
            ax_a.set_xscale("log")
            ax_a.set_xlim(left=1.0, right=max(10.0, max_x * 1.15))
            ax_a.set_xlabel("GPU wall-clock time (s, log scale)")
            ax_a.set_title(rf"(a) {ch_title} online NLL vs. wall-clock ({seed_tag})")
        ax_a.set_ylabel("Held-out NLL (nats)")
        style_axes(ax_a, ygrid=True, xgrid=(mode != "iter"))
        ax_a.legend(loc="upper right", fontsize=5.0, ncol=1, handlelength=1.6, borderpad=0.25, labelspacing=0.20)

        # ---- Panel B: Dumbbell (particle ensemble vs tilt Q_{z_bar}) ----
        y_pos = np.arange(len(db_rows))[::-1]
        all_x_vals: List[float] = [b1_mean, b2_mean]

        ax_b.axvline(b1_mean, color=PALETTE["bayes_1"], ls="--", lw=0.80, zorder=1)
        ax_b.axvline(b2_mean, color=PALETTE["bayes_2"], ls=":", lw=0.90, zorder=1)

        for yp, (k, lab, col, rec) in zip(y_pos, db_rows):
            x_ens, e_ens = rec["ens_mean"], rec["ens_se"]
            x_qz, e_qz = rec["qz_mean"], rec["qz_se"]
            all_x_vals.extend([v for v in (x_ens, x_qz) if np.isfinite(v)])

            if np.isfinite(x_ens):
                ax_b.plot([x_ens, x_qz], [yp, yp], color=col, lw=1.35, alpha=0.80, zorder=2)
                if e_ens > 0:
                    ax_b.errorbar([x_ens], [yp], xerr=[e_ens], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=3)
                ax_b.scatter([x_ens], [yp], facecolor="white", edgecolor=col, s=22, lw=1.05, marker="o", zorder=4)
            if e_qz > 0:
                ax_b.errorbar([x_qz], [yp], xerr=[e_qz], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=4)
            ax_b.scatter([x_qz], [yp], facecolor=col, edgecolor=col, s=22, lw=0.8, marker="s", zorder=5)

        if x_lim_b is None:
            xmin = min(all_x_vals) - 0.008
            xmax_raw = max(all_x_vals)
            span = max(xmax_raw - xmin, 0.04)
            xmax = xmax_raw + 0.42 * span
        else:
            xmin, xmax = x_lim_b

        span_x = xmax - xmin
        for yp, (k, lab, col, rec) in zip(y_pos, db_rows):
            x_ens, e_ens = rec["ens_mean"], rec["ens_se"]
            x_qz, e_qz = rec["qz_mean"], rec["qz_se"]
            gap, gap_se = rec["gap_mean"], rec["gap_se"]
            right_edge = max(
                (x_ens + e_ens) if np.isfinite(x_ens) else -np.inf,
                x_qz + e_qz,
            )
            x_txt = right_edge + 0.022 * span_x
            if rec["n_seeds"] >= 2 and np.isfinite(gap_se) and gap_se > 0:
                txt = rf"$\overline{{\mathcal{{G}}}}\!=\!{gap:.3f}\!\pm\!{gap_se:.3f}$"
            else:
                txt = rf"$\overline{{\mathcal{{G}}}}\!=\!{_format_sci_short(gap)}$"
            ax_b.text(
                x_txt, yp, txt, va="center", ha="left", fontsize=4.9, color="#222222",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.5),
            )

        ax_b.set_xlim(xmin, xmax)
        ax_b.set_ylim(-0.7, len(db_rows) - 0.3)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([r[1] for r in db_rows], fontsize=5.6)
        ax_b.set_xlabel("Held-out NLL (nats)")
        cert_name = "Block-NRPT" if chamber == "senate" else "Prior-BG"
        c_tag = f"{cert_name}, {n_cert_seeds} seeds" if n_cert_seeds >= 2 else cert_name
        ax_b.set_title(rf"(b) Particle ensemble ($\circ$) vs. tilt $Q_{{\bar{{z}}}}$ ($\blacksquare$, {c_tag})")
        style_axes(ax_b, ygrid=False, xgrid=True)

        h_ens = ax_b.scatter([], [], facecolor="white", edgecolor="#333333", s=18, lw=1.0, marker="o", label="Particle ensemble")
        h_qz = ax_b.scatter([], [], facecolor="#333333", edgecolor="#333333", s=18, lw=0.8, marker="s", label=r"Tilt $Q_{\bar{z}}$")
        ax_b.legend(handles=[h_ens, h_qz], loc="upper right", fontsize=5.0, handletextpad=0.35, borderpad=0.25)

        if mode == "iter":
            stem = f"exp_rollcall_{chamber}_trace_summary"
        elif mode == "iter_log":
            stem = f"exp_rollcall_{chamber}_trace_summary_logx"
        else:
            stem = f"exp_rollcall_{chamber}_trace_time"
        pdf_p, png_p = save_figure(fig, stem)
        update_manifest("figures", stem, {
            "pdf": str(pdf_p.relative_to(ROOT)),
            "png": str(png_p.relative_to(ROOT)),
            "chamber": chamber,
            "mode": mode,
            "n_trace_seeds": n_trace_seeds,
            "n_cert_seeds": n_cert_seeds,
        })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", choices=["senate", "house", "both"], default="both")
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()
    apply_icml_style()
    chs = ["senate", "house"] if args.chamber == "both" else [args.chamber]
    for ch in chs:
        plot_chamber(ch, args.method_name)


if __name__ == "__main__":
    main()
