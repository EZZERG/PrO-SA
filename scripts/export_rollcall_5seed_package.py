#!/usr/bin/env python3
"""Export all 5-seed Roll-Call Stage 1 results (106th Senate & 106th House, N in {1, 8, 16})
to clean CSV/JSON summaries, generate the cross-chamber publication summary figure using
`pro_efp.plot_labels`, write `reports/rollcall_5seed_stage1_report.md`, and package
everything into an integrity-verified ZIP archive (`reports/rollcall_5seed_stage1_package.zip`).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import zipfile
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from pro_efp.plot_labels import apply_pub_style, palette_dict, style_for


RESULTS_MS_ROOT = ROOT_DIR / "results/rollcall_multiseed"
FIG_DIR = ROOT_DIR / "reports/figures/rollcall_multiseed"
REPORTS_DIR = ROOT_DIR / "reports"


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _style(slug: str) -> Tuple[str, str, str, str, str]:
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
        return ("STRIDE-NRPT (N=1)", "STRIDE-NRPT", st.color, st.marker, st.linestyle)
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


def _paired_stats(agg: Dict[str, Any], a: str, b: str) -> Dict[str, Any]:
    va = np.array(agg["methods"][a]["per_seed_nll"], dtype=np.float64)
    vb = np.array(agg["methods"][b]["per_seed_nll"], dtype=np.float64)
    diff = va - vb
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    se_d = sd_d / math.sqrt(float(len(diff))) if len(diff) > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 0.0 else float("nan")
    return {
        "method_a": a,
        "label_a": agg["methods"][a]["display_label"],
        "method_b": b,
        "label_b": agg["methods"][b]["display_label"],
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "t_stat": t_stat,
        "wins_a": int(np.sum(diff < 0.0)),
        "n_seeds": int(len(diff)),
        "per_seed_diff": [float(x) for x in diff],
    }


def build_exports() -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    chambers = ("senate", "house")
    aggs = {ch: _load_json(RESULTS_MS_ROOT / f"{ch}_bpv1p0/stage1_5seed_aggregate.json") for ch in chambers}

    # Load STRIDE-NRPT Senate diagnostics
    nrpt_diags = []
    for s in range(5):
        m = _load_json(RESULTS_MS_ROOT / f"senate_bpv1p0/seed{s}/stride_nrpt_N1_T30k_meta.json")
        nrpt_diags.append(
            {
                "seed": s,
                "acc_cold_tail": float(m["acc_cold_tail"]),
                "min_swap_tail": float(m["min_swap_tail"]),
                "mean_swap_tail": float(m["mean_swap_tail"]),
                "lambda_barrier_tail": float(m["lambda_barrier_tail"]),
                "round_trips_tail": int(m["round_trips_tail"]),
                "z_bar_min": float(m["z_bar_min"]),
                "n_z_bar_floored": int(m["n_z_bar_floored"]),
                "drift_DL": float(m["drift_DL"]),
                "wall_seconds": float(m["wall_seconds"]),
            }
        )

    # Canonical method display order for tables/CSVs (N=1, N=8, N=16)
    order_senate = [
        "ideal_1d", "ideal_2d", "dw_nominate",
        "stride_N1_T20k", "stride_nrpt_N1_T30k", "pp_block_N1_T20k", "pp_joint_N1_T20k", "mfld_N1_T20k",
        "stride_N8_T20k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k",
        "stride_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
    ]
    order_house = [
        "ideal_1d", "ideal_2d", "dw_nominate",
        "stride_N1_T20k", "pp_block_N1_T20k", "pp_joint_N1_T20k", "mfld_N1_T20k",
        "stride_N8_T20k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k",
        "stride_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
    ]
    order_map = {"senate": order_senate, "house": order_house}

    summary_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    paired_by_ch: Dict[str, List[Dict[str, Any]]] = {}

    for ch in chambers:
        agg = aggs[ch]
        for sl in order_map[ch]:
            if sl not in agg["methods"]:
                continue
            m = agg["methods"][sl]
            c = m["cloud"]
            sn = m.get("snapshot") or {}
            dl = m.get("dl_vs_stride_ref") or {}
            summary_rows.append(
                {
                    "chamber": ch,
                    "slug": sl,
                    "method": m["display_label"],
                    "N": "" if m["N"] is None else int(m["N"]),
                    "T": "" if m["T"] is None else int(m["T"]),
                    "n_seeds": int(m["n_seeds"]),
                    "nll_mean": c["nll"]["mean"],
                    "nll_sd": c["nll"]["sd"],
                    "delta_nll_vs_ideal1d_mean": c["delta_nll_vs_ideal1d"]["mean"],
                    "delta_nll_vs_ideal1d_sd": c["delta_nll_vs_ideal1d"]["sd"],
                    "wins_vs_ideal1d": int(m["wins_vs_ideal1d"]),
                    "nll_contested_mean": c["nll_contested"]["mean"],
                    "nll_consensus_mean": c["nll_consensus"]["mean"],
                    "brier_mean": c["brier"]["mean"],
                    "brier_sd": c["brier"]["sd"],
                    "acc_mean": c["test_acc"]["mean"],
                    "acc_sd": c["test_acc"]["sd"],
                    "ece20_mean": c["ece_20"]["mean"],
                    "ece20_sd": c["ece_20"]["sd"],
                    "rpit_ece_mean": c["rpit_ece"]["mean"],
                    "rpit_ece_sd": c["rpit_ece"]["sd"],
                    "pit_cov80_mean": c["pit_cov80"]["mean"],
                    "pit_cov80_sd": c["pit_cov80"]["sd"],
                    "pit_cov80_contested_mean": c["pit_cov80_contested"]["mean"],
                    "pit_cov90_mean": c["pit_cov90"]["mean"],
                    "leg_cov80_mean": c["leg_cov80"]["mean"],
                    "leg_cov80_sd": c["leg_cov80"]["sd"],
                    "leg_cov90_mean": c["leg_cov90"]["mean"],
                    "leg_cov90_sd": c["leg_cov90"]["sd"],
                    "rc_cov80_mean": c["rc_cov80"]["mean"],
                    "rc_cov90_mean": c["rc_cov90"]["mean"],
                    "sr90_mean": c["sr90"]["mean"],
                    "max_nll_mean": c["max_nll"]["mean"],
                    "n_gt_5_nats_mean": c["n_gt_5_nats"]["mean"],
                    "n_gt_5_nats_sd": c["n_gt_5_nats"]["sd"],
                    "n_gt_10_nats_mean": c["n_gt_10_nats"]["mean"],
                    "snap_nll_mean": sn["nll"]["mean"] if "nll" in sn else "",
                    "snap_nll_sd": sn["nll"]["sd"] if "nll" in sn else "",
                    "dl_vs_stride_n16_mean": dl["mean"] if "mean" in dl else "",
                    "dl_vs_stride_n16_sd": dl["sd"] if "sd" in dl else "",
                    "wall_s_mean": m["wall_mean"] if math.isfinite(m["wall_mean"]) else "",
                }
            )

        # Per-seed rows
        for s in range(5):
            sd_j = _load_json(RESULTS_MS_ROOT / f"{ch}_bpv1p0/seed{s}/stage1_summary.json")
            for sl in order_map[ch]:
                if sl not in sd_j["methods"]:
                    continue
                r = sd_j["methods"][sl]
                c = r["cloud"]
                sn = r.get("snapshot") or {}
                per_seed_rows.append(
                    {
                        "chamber": ch,
                        "seed": s,
                        "slug": sl,
                        "method": r["display_label"],
                        "N": "" if r["N"] is None else int(r["N"]),
                        "T": "" if r["T"] is None else int(r["T"]),
                        "n_train": int(sd_j["n_train"]),
                        "n_test": int(sd_j["n_test"]),
                        "nll": c["nll"],
                        "delta_nll_vs_ideal1d": c["delta_nll_vs_ideal1d"],
                        "delta_nll_se_boot": c["delta_nll_se"],
                        "nll_contested": c["nll_contested"],
                        "nll_consensus": c["nll_consensus"],
                        "brier": c["brier"],
                        "test_acc": c["test_acc"],
                        "ece_20": c["ece_20"],
                        "rpit_ece": c["rpit_ece"],
                        "pit_cov80": c["pit_cov80"],
                        "pit_cov80_contested": c["pit_cov80_contested"],
                        "pit_cov90": c["pit_cov90"],
                        "leg_cov80": c["leg_cov80"],
                        "leg_cov90": c["leg_cov90"],
                        "rc_cov80": c["rc_cov80"],
                        "rc_cov90": c["rc_cov90"],
                        "sr90": c["sr90"],
                        "max_nll": c["max_nll"],
                        "n_gt_5_nats": c["n_gt_5_nats"],
                        "n_gt_10_nats": c["n_gt_10_nats"],
                        "snap_nll": sn.get("nll", ""),
                        "z_bar_min": r.get("z_bar_min", ""),
                        "n_z_bar_below_1e3": r.get("n_z_bar_below_1e3", ""),
                        "dl_vs_stride_n16": r.get("dl_vs_stride_ref", ""),
                        "wall_seconds": r["wall_seconds"] if (r["wall_seconds"] is not None and math.isfinite(r["wall_seconds"])) else "",
                    }
                )

        # Paired tests across N=16, N=8, and N=1
        pairs = [
            ("stride_N16_T20k", "ideal_1d"),
            ("stride_N16_T20k", "ideal_2d"),
            ("stride_N16_T20k", "dw_nominate"),
            ("stride_N16_T20k", "pp_block_N16_T20k"),
            ("stride_N16_T20k", "pp_joint_N16_T20k"),
            ("stride_N16_T20k", "mfld_N16_T20k"),
            ("stride_N16_T20k", "stride_N8_T20k"),
            ("stride_N16_T20k", "stride_N1_T20k"),
            ("stride_N8_T20k", "pp_block_N16_T20k"),
            ("stride_N8_T20k", "pp_block_N8_T20k"),
            ("stride_N8_T20k", "pp_joint_N8_T20k"),
            ("stride_N8_T20k", "mfld_N8_T20k"),
            ("stride_N1_T20k", "ideal_1d"),
            ("stride_N1_T20k", "ideal_2d"),
            ("stride_N1_T20k", "pp_block_N1_T20k"),
            ("stride_N1_T20k", "pp_block_N8_T20k"),
            ("stride_N1_T20k", "pp_block_N16_T20k"),
            ("stride_N1_T20k", "pp_joint_N16_T20k"),
            ("stride_N1_T20k", "mfld_N16_T20k"),
        ]
        if ch == "senate":
            pairs += [
                ("stride_nrpt_N1_T30k", "ideal_1d"),
                ("stride_nrpt_N1_T30k", "ideal_2d"),
                ("stride_nrpt_N1_T30k", "pp_block_N1_T20k"),
                ("stride_nrpt_N1_T30k", "mfld_N16_T20k"),
                ("stride_nrpt_N1_T30k", "stride_N1_T20k"),
            ]
        else:
            pairs += [("stride_N1_T20k", "dw_nominate")]

        ch_pairs = []
        for a, b in pairs:
            if a in agg["methods"] and b in agg["methods"]:
                ps = _paired_stats(agg, a, b)
                ps_row = {"chamber": ch, **ps}
                ch_pairs.append(ps_row)
                paired_rows.append(ps_row)
        paired_by_ch[ch] = ch_pairs

    # Write CSVs
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})

    _write_csv(RESULTS_MS_ROOT / "rollcall_5seed_stage1_summary.csv", summary_rows)
    _write_csv(RESULTS_MS_ROOT / "rollcall_5seed_stage1_per_seed.csv", per_seed_rows)
    _write_csv(RESULTS_MS_ROOT / "rollcall_5seed_stage1_paired_tests.csv", paired_rows)

    master = {
        "benchmark": "106th_congress_rollcall_5seed_stage1",
        "date": "2026-12-11",
        "regime": {"bpv": 1.0, "lam_over_n": 1.0, "split": "80/20", "seeds": [0, 1, 2, 3, 4], "ns": [1, 8, 16]},
        "dimensions": {
            "senate": {"I": 102, "J": 542, "d_1d": 1186, "n_train": 42222, "n_test": 10556, "lam": 42222},
            "house": {"I": 439, "J": 874, "d_1d": 2187, "n_train": 290550, "n_test": 72637, "lam": 290550},
        },
        "style_palette": palette_dict(),
        "senate": aggs["senate"],
        "house": aggs["house"],
        "senate_stride_nrpt_diagnostics": nrpt_diags,
        "paired_tests": paired_by_ch,
    }
    (RESULTS_MS_ROOT / "rollcall_5seed_stage1_master_summary.json").write_text(
        json.dumps(master, indent=2), encoding="utf-8"
    )
    return master, summary_rows, per_seed_rows, paired_rows


def make_cross_chamber_figure(master: Dict[str, Any]) -> Tuple[Path, Path]:
    """2x2 cross-chamber executive figure comparing Senate vs House across N in {1, 8, 16}."""
    apply_pub_style(font_size=9.5)
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.8), dpi=220)
    fig.subplots_adjust(hspace=0.38, wspace=0.22, top=0.905, bottom=0.105, left=0.065, right=0.98)

    st_b1 = style_for("bayes")
    st_b2 = style_for("bayes_d10_flex")
    st_dw = style_for("temp_bayes")

    ns = [1, 8, 16]
    x_pos = {1: 0.0, 8: 1.0, 16: 2.0}
    fam_specs = [
        ("stride", "stride", "STRIDE", 0.0),
        ("pp_block", "pp_bip", "PP-MCMC-Block", -0.04),
        ("pp_joint", "pp_joint", "PP-MCMC-Joint", 0.04),
        ("mfld", "mfld", "MFLD", 0.08),
    ]

    # Top Row: Panel A (Senate NLL vs N) & Panel B (House NLL vs N)
    for col_idx, (ch, ch_title, panel_tag) in enumerate([
        ("senate", "106th Senate (n_train = 42,222, λ = n)", "A"),
        ("house", "106th House (n_train = 290,550, λ = n)", "B"),
    ]):
        ax = axes[0, col_idx]
        methods = master[ch]["methods"]
        id1_m = methods["ideal_1d"]["cloud"]["nll"]["mean"]
        id2_m = methods["ideal_2d"]["cloud"]["nll"]["mean"]
        dw_m = methods["dw_nominate"]["cloud"]["nll"]["mean"]

        ax.axhline(id1_m, color=st_b1.color, ls=":", lw=1.6, zorder=2, label=f"IDEAL-1D ({id1_m:.4f})")
        ax.axhline(id2_m, color=st_b2.color, ls="--", lw=1.6, zorder=2, label=f"IDEAL-2D ({id2_m:.4f})")
        if ch == "house":
            ax.axhline(dw_m, color=st_dw.color, ls="-.", lw=1.5, zorder=2, label=f"DW-NOMINATE* ({dw_m:.4f})")

        all_vals = [id1_m, id2_m]
        if ch == "house":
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
                xs_f.append(x_pos[n] + x_jit)
                ys_f.append(mu)
                sds_f.append(sd)
                all_vals.extend([mu - sd, mu + sd])
            lw = 2.5 if prefix == "stride" else 1.8
            ms = 7.6 if prefix == "stride" else 6.4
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
                [x_pos[1] - 0.10], [mu], yerr=[sd], fmt=st.marker, color=st.color,
                ms=8.4, capsize=3.2, lw=1.4, zorder=7, label="STRIDE-NRPT (N=1)",
            )
            all_vals.extend([mu - sd, mu + sd])

        if ch == "house":
            # Highlight STRIDE N=1 beating every N=16 baseline
            s1_mu = methods["stride_N1_T20k"]["cloud"]["nll"]["mean"]
            ax.axhline(s1_mu, color=style_for("stride").color, ls=":", lw=1.0, alpha=0.55, zorder=2)
            ax.annotate(
                "STRIDE N=1 (0.2487, 104s)\nbeats all N=16 baselines (5/5)",
                xy=(2.0, methods["pp_block_N16_T20k"]["cloud"]["nll"]["mean"]),
                xytext=(0.75, 0.270),
                fontsize=7.5, fontweight="bold", color="#005AB5",
                arrowprops=dict(arrowstyle="->", color="#005AB5", lw=1.0),
            )

        pad = 0.0028 if ch == "senate" else 0.0040
        ax.set_xlim(-0.32, 2.35)
        ax.set_ylim(min(all_vals) - pad, max(all_vals) + pad * 1.35)
        ax.set_xticks([0.0, 1.0, 2.0])
        ax.set_xticklabels(["N = 1", "N = 8", "N = 16"], fontsize=9.2)
        ax.set_xlabel("Particle Count N (T = 20k)")
        ax.set_ylabel("Held-Out Test NLL (nats, ↓ better)")
        ax.set_title(f"{panel_tag}. {ch_title} — 5-Seed NLL Scaling")
        ax.grid(True, ls=":", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.4)

    # Bottom-Left: Panel C — Dual Bregman Distance D_L(z_bar || z_bar_{STRIDE N=16}) across Senate & House
    ax = axes[1, 0]
    dl_specs = [
        ("stride_N8_T20k", "STRIDE\n(N=8)"),
        ("stride_nrpt_N1_T30k", "STRIDE-NRPT\n(N=1)"),
        ("stride_N1_T20k", "STRIDE\n(N=1)"),
        ("pp_block_N16_T20k", "PP-Block\n(N=16)"),
        ("pp_joint_N16_T20k", "PP-Joint\n(N=16)"),
        ("mfld_N16_T20k", "MFLD\n(N=16)"),
        ("pp_block_N8_T20k", "PP-Block\n(N=8)"),
        ("mfld_N8_T20k", "MFLD\n(N=8)"),
        ("pp_block_N1_T20k", "PP-Block\n(N=1)"),
    ]
    dx = np.arange(len(dl_specs), dtype=np.float64)
    bw = 0.36
    for i, (sl, lbl) in enumerate(dl_specs):
        _, _, col, _, _ = _style(sl)
        if sl in master["senate"]["methods"] and "dl_vs_stride_ref" in master["senate"]["methods"][sl]:
            s_dl = master["senate"]["methods"][sl]["dl_vs_stride_ref"]
            ax.bar(i - bw / 2, s_dl["mean"], width=bw, color=col, alpha=0.88, edgecolor="#222222", lw=0.7, zorder=3)
            ax.errorbar(i - bw / 2, s_dl["mean"], yerr=s_dl["sd"], color="#111111", capsize=2.2, lw=0.95, fmt="none", zorder=5)
        if sl in master["house"]["methods"] and "dl_vs_stride_ref" in master["house"]["methods"][sl]:
            h_dl = master["house"]["methods"][sl]["dl_vs_stride_ref"]
            ax.bar(i + bw / 2, h_dl["mean"], width=bw, color=col, alpha=0.40, edgecolor=col, hatch="///", lw=0.9, zorder=3)
            ax.errorbar(i + bw / 2, h_dl["mean"], yerr=h_dl["sd"], color="#111111", capsize=2.2, lw=0.95, fmt="none", zorder=5)

    ax.set_yscale("log")
    ax.set_ylim(4e-6, 4e-2)
    ax.set_xticks(dx)
    ax.set_xticklabels([x[1] for x in dl_specs], fontsize=7.6)
    ax.set_ylabel(r"Dual Error $D_L(\bar{z} \Vert \bar{z}_{\mathrm{STRIDE}, N=16})$ (log scale, ↓)")
    ax.set_title("C. Dual Proximity to STRIDE (N=16): N=1 STRIDE Beats All N=16 Baselines on House")
    ax.grid(axis="y", which="both", ls=":", alpha=0.35)
    ax.legend(
        handles=[
            Patch(facecolor="#555555", alpha=0.85, edgecolor="#222222", label="Solid: 106th Senate (5 splits)"),
            Patch(facecolor="#CCCCCC", edgecolor="#444444", hatch="///", label="Hatched: 106th House (5 splits)"),
        ],
        loc="upper left",
        fontsize=7.8,
    )

    # Bottom-Right: Panel D — Legislator-Level 90% Coverage Repair vs NLL Gain over IDEAL-1D (N=16 & N=1)
    ax = axes[1, 1]
    ax.axhline(0.90, color="#222222", ls="--", lw=1.1, alpha=0.75)
    plot_slugs = [
        "ideal_1d", "ideal_2d",
        "stride_N1_T20k", "stride_nrpt_N1_T30k", "stride_N16_T20k",
        "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
    ]
    for ch, fill_flag in [("senate", True), ("house", False)]:
        methods = master[ch]["methods"]
        for sl in plot_slugs:
            if sl not in methods:
                continue
            m = methods[sl]
            _, _, col, mk, _ = _style(sl)
            x_v = m["cloud"]["delta_nll_vs_ideal1d"]["mean"]
            x_sd = m["cloud"]["delta_nll_vs_ideal1d"]["sd"]
            y_v = m["cloud"]["leg_cov90"]["mean"]
            y_sd = m["cloud"]["leg_cov90"]["sd"]
            ms = 8.0 if "stride" in sl else 6.6
            ax.errorbar(
                x_v, y_v, xerr=x_sd, yerr=y_sd, fmt=mk, color=col, ms=ms,
                mfc=col if fill_flag else "white", mec=col, mew=1.6 if not fill_flag else 0.8,
                capsize=2.5, lw=1.1, alpha=0.92, zorder=6 if "stride" in sl else 4,
            )

    s16 = master["senate"]["methods"]["stride_N16_T20k"]["cloud"]
    h16 = master["house"]["methods"]["stride_N16_T20k"]["cloud"]
    ax.annotate(
        f"Senate (filled)\nSTRIDE N=16: ΔNLL = {s16['delta_nll_vs_ideal1d']['mean']:+.4f}\nLeg-Cov90 = {s16['leg_cov90']['mean']:.3f} (vs 0.851 Bayes)",
        xy=(s16["delta_nll_vs_ideal1d"]["mean"], s16["leg_cov90"]["mean"]),
        xytext=(-0.0155, 0.916),
        fontsize=7.3, fontweight="bold", color="#005AB5",
        arrowprops=dict(arrowstyle="->", color="#005AB5", lw=1.0),
    )
    ax.annotate(
        f"House (hollow)\nSTRIDE N=16: ΔNLL = {h16['delta_nll_vs_ideal1d']['mean']:+.4f}\nLeg-Cov90 = {h16['leg_cov90']['mean']:.3f} (vs 0.813 Bayes)",
        xy=(h16["delta_nll_vs_ideal1d"]["mean"], h16["leg_cov90"]["mean"]),
        xytext=(-0.0430, 0.783),
        fontsize=7.3, fontweight="bold", color="#005AB5",
        arrowprops=dict(arrowstyle="->", color="#005AB5", lw=1.0),
    )

    leg_handles = [
        plt.Line2D([0], [0], color="#222222", ls="--", lw=1.1, label="Nominal 90%"),
        plt.Line2D([0], [0], marker="o", color="#333333", ls="none", ms=5.8, label="Filled=Senate · Hollow=House"),
    ]
    for sl in ["ideal_1d", "ideal_2d", "stride_N16_T20k", "stride_nrpt_N1_T30k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k"]:
        lbl, _, col, mk, _ = _style(sl)
        clean_lbl = lbl.replace(" (N16)", "").replace(" (N=16)", "").replace(" (N1)", "").replace(" (N=1)", "")
        leg_handles.append(plt.Line2D([0], [0], marker=mk, color=col, ls="none", ms=6.2, label=clean_lbl))
    ax.legend(handles=leg_handles, loc="upper left", fontsize=6.7, ncol=2)

    ax.set_xlim(-0.0445, 0.004)
    ax.set_ylim(0.77, 0.955)
    ax.set_xlabel("Paired ΔNLL vs IDEAL-1D (negative = better)")
    ax.set_ylabel("Legislator 90% Interval Coverage (PB-Cov90)")
    ax.set_title("D. Accuracy Gain & Legislator Coverage Repair (N=16 & N=1)")
    ax.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "106th U.S. Congress Roll-Call Votes (Senate & House, λ = n, bpv = 1.0): 5-Seed Stage 1 Summary (N ∈ {1, 8, 16})",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / "fig_rollcall_5seed_cross_chamber_summary.png"
    out_pdf = FIG_DIR / "fig_rollcall_5seed_cross_chamber_summary.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def write_detailed_report(master: Dict[str, Any], n_summary: int, n_per_seed: int, n_paired: int) -> Path:
    sen = master["senate"]["methods"]
    hou = master["house"]["methods"]
    p_sen = {f"{r['method_a']}_vs_{r['method_b']}": r for r in master["paired_tests"]["senate"]}
    p_hou = {f"{r['method_a']}_vs_{r['method_b']}": r for r in master["paired_tests"]["house"]}
    nrpt_d = master["senate_stride_nrpt_diagnostics"]

    def _fmt_table(methods: Dict[str, Any], order: List[str]) -> str:
        lines = [
            "| Method | $N$ | Test NLL (`mean ± SD`) ↓ | Paired $\\Delta$NLL vs `IDEAL-1D` (wins) | Brier ↓ | Acc ↑ | 20-Bin ECE ↓ | Exact `rPIT-ECE` ↓ | Vote `PIT-Cov80` (Cont.) | Leg `PB-Cov80` | Leg `PB-Cov90` | Tail `>5` / `>10` nats ↓ | Snap NLL | $D_L(\\bar{z}\\Vert \\bar{z}_{\\mathrm{STRIDE},16})$ | Wall/seed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sl in order:
            if sl not in methods:
                continue
            m = methods[sl]
            c = m["cloud"]
            sn = m.get("snapshot") or {}
            dl = m.get("dl_vs_stride_ref") or {}
            n_s = "—" if m["N"] is None else str(int(m["N"]))
            bold = "**" if sl.startswith("stride") else ""
            lbl = f"{bold}{m['display_label']}{bold}"
            nll_s = f"{bold}`{c['nll']['mean']:.5f} ± {c['nll']['sd']:.5f}`{bold}"
            if sl == "ideal_1d":
                d_s = "`0.00000` (ref)"
            else:
                d_s = f"{bold}`{c['delta_nll_vs_ideal1d']['mean']:+.5f} ± {c['delta_nll_vs_ideal1d']['sd']:.5f}`{bold} (`{m['wins_vs_ideal1d']}/5`)"
            sn_s = f"`{sn['nll']['mean']:.5f}`" if "nll" in sn else "—"
            if sl == "stride_N16_T20k":
                dl_s = "ref (`0`)"
            elif "mean" in dl:
                dl_s = f"`{dl['mean']:.2e}`"
            else:
                dl_s = "—"
            wt_s = f"`{m['wall_mean']:.0f} s`" if math.isfinite(m["wall_mean"]) else "—"
            lines.append(
                f"| {lbl} | {n_s} | {nll_s} | {d_s} | `{c['brier']['mean']:.5f}` | `{c['test_acc']['mean']*100:.2f}%` | "
                f"`{c['ece_20']['mean']:.5f}` | `{c['rpit_ece']['mean']:.5f}` | "
                f"`{c['pit_cov80']['mean']:.4f}` (`{c['pit_cov80_contested']['mean']:.4f}`) | "
                f"`{c['leg_cov80']['mean']:.3f}` | `{c['leg_cov90']['mean']:.3f}` | "
                f"`{c['n_gt_5_nats']['mean']:.1f} / {c['n_gt_10_nats']['mean']:.1f}` | {sn_s} | {dl_s} | {wt_s} |"
            )
        return "\n".join(lines)

    def _fmt_per_seed(methods: Dict[str, Any], order: List[str]) -> str:
        lines = [
            "| Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | `Mean ± SD` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for sl in order:
            if sl not in methods:
                continue
            m = methods[sl]
            b = "**" if sl.startswith("stride") else ""
            ps = " | ".join(f"`{v:.5f}`" for v in m["per_seed_nll"])
            lines.append(
                f"| {b}{m['display_label']}{b} | {ps} | {b}`{m['cloud']['nll']['mean']:.5f} ± {m['cloud']['nll']['sd']:.5f}`{b} |"
            )
        return "\n".join(lines)

    def _fmt_paired(rows: List[Dict[str, Any]]) -> str:
        lines = [
            "| Comparison (`A - B`, negative = `A` better) | Mean $\\Delta$NLL | SD across splits | Paired $t$-stat ($df=4$) | Splits Won (`A < B`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            t_s = f"`{r['t_stat']:+.2f}`" if math.isfinite(r["t_stat"]) else "—"
            lines.append(
                f"| `{r['label_a']}` vs. `{r['label_b']}` | `{r['mean_diff']:+.5f}` | `{r['sd_diff']:.5f}` | {t_s} | **`{r['wins_a']}/{r['n_seeds']}`** |"
            )
        return "\n".join(lines)

    order_sen = [
        "ideal_1d", "ideal_2d", "dw_nominate",
        "stride_N1_T20k", "stride_nrpt_N1_T30k", "pp_block_N1_T20k", "pp_joint_N1_T20k", "mfld_N1_T20k",
        "stride_N8_T20k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k",
        "stride_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
    ]
    order_hou = [
        "ideal_1d", "ideal_2d", "dw_nominate",
        "stride_N1_T20k", "pp_block_N1_T20k", "pp_joint_N1_T20k", "mfld_N1_T20k",
        "stride_N8_T20k", "pp_block_N8_T20k", "pp_joint_N8_T20k", "mfld_N8_T20k",
        "stride_N16_T20k", "pp_block_N16_T20k", "pp_joint_N16_T20k", "mfld_N16_T20k",
    ]

    nrpt_lines = [
        "| Split Seed | `acc_cold` | `min_swap` | `mean_swap` | Barrier $\\Lambda(0\\to 1)$ | Tail RTs (`0→1`) | $\\min \\bar{z}$ (`# floored`) | `drift_DL` | Wall (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in nrpt_d:
        nrpt_lines.append(
            f"| Seed {r['seed']} | `{r['acc_cold_tail']:.4f}` | `{r['min_swap_tail']:.3f}` | `{r['mean_swap_tail']:.3f}` | "
            f"`{r['lambda_barrier_tail']:.2f}` | `{r['round_trips_tail']}` | `{r['z_bar_min']:.4f}` (`{r['n_z_bar_floored']}`) | "
            f"`{r['drift_DL']:.2e}` | `{r['wall_seconds']:.1f}` |"
        )
    nrpt_table = "\n".join(nrpt_lines)

    md = f"""# 106th U.S. Congress Roll-Call Votes (Senate & House): 5-Seed Stage 1 Benchmark Report ($N \\in \\{{1, 8, 16\\}}$)

**Date:** 2026-12-11  
**Regime:** Full-data Predictive-Oriented (PrO) log-score objective at $\\lambda = n$, item prior precision `bpv = 1.0` ($\\theta = (x, \\beta, \\alpha) \\sim \\mathcal{{N}}(0, I_d)$), evaluated across **5 independent 80/20 held-out vote splits (`seeds 0, 1, 2, 3, 4`)** and matched particle counts **$N \\in \\{{1, 8, 16\\}}$** ($T = 20{{,}}000$).  
**Hardware & Precision:** Single NVIDIA GeForce RTX 4090 Laptop GPU (16 GB VRAM) + 32-core CPU (parallel CRAN `pscl::ideal`), strict IEEE `float64` (`JAX`, `--xla_gpu_deterministic_ops=true`).  
**Display Naming & Styling:** Standardized per [`src/pro_efp/plot_labels.py`](../src/pro_efp/plot_labels.py): `STRIDE` (`Block-EFP`), `STRIDE-NRPT` (`PT-EFP-GHMC`), `PP-MCMC-Block` (`PS-MCMC-Block`), `PP-MCMC-Joint` (`PS-MCMC-Joint`), `MFLD`, `IDEAL-1D` / `IDEAL-2D` (Bayes), and `DW-NOMINATE*` (full-data 2D Voteview reference).

---

## 1. Executive Summary

This Stage 1 report delivers the complete **5-split held-out predictive NLL, particle-count scaling across $N \\in \\{{1, 8, 16\\}}$, proper scoring rules, calibration, exact binary PIT coverage, legislator/bill Poisson–Binomial coverage, extreme-tail safety, and dual-coordinate agreement** across both chambers of the 106th U.S. Congress — while caching all per-seed exported Polyak–Ruppert dual vectors $\\bar{{z}}$ for Stage 2 frozen-$Q_{{\\bar{{z}}}}$ certification.

![Cross-Chamber 5-Seed Executive Summary (Senate & House)](figures/rollcall_multiseed/fig_rollcall_5seed_cross_chamber_summary.png)

### Headline Cross-Chamber Findings (`seeds 0..4`, $N \\in \\{{1, 8, 16\\}}$)

1. **Unanimous `5/5`-Split Wins Over Both 1D and 2D Bayes on Both Chambers:**
   - **106th Senate ($I=102, J=542, n_{{\\text{{train}}}}=42{{,}}222, n_{{\\text{{test}}}}=10{{,}}556$):**
     `STRIDE (N=16)` achieves **`{sen['stride_N16_T20k']['cloud']['nll']['mean']:.5f} ± {sen['stride_N16_T20k']['cloud']['nll']['sd']:.5f}`** (virtually identical to `STRIDE (N=8)` at `{sen['stride_N8_T20k']['cloud']['nll']['mean']:.5f}` and `STRIDE (N=1)` at `{sen['stride_N1_T20k']['cloud']['nll']['mean']:.5f}`), beating `IDEAL-1D` (`{sen['ideal_1d']['cloud']['nll']['mean']:.5f}`) by **`{p_sen['stride_N16_T20k_vs_ideal_1d']['mean_diff']:+.5f} ± {p_sen['stride_N16_T20k_vs_ideal_1d']['sd_diff']:.5f}`** (`5/5` splits, $t = {p_sen['stride_N16_T20k_vs_ideal_1d']['t_stat']:.1f}$) and 2D `IDEAL-2D` (`{sen['ideal_2d']['cloud']['nll']['mean']:.5f}`) by **`{p_sen['stride_N16_T20k_vs_ideal_2d']['mean_diff']:+.5f}`** (`5/5` splits, $t = {p_sen['stride_N16_T20k_vs_ideal_2d']['t_stat']:.1f}$), while cutting `>5`-nat tail shocks `>2×` (`4.4` vs. `9.4` for `IDEAL-1D` and `11.8` for `IDEAL-2D`; `0.0` shocks `>10` nats).
   - **106th House ($I=439, J=874, n_{{\\text{{train}}}}=290{{,}}550, n_{{\\text{{test}}}}=72{{,}}637$):**
     `STRIDE (N=16)` achieves the **lowest NLL of all 15 methods** (**`{hou['stride_N16_T20k']['cloud']['nll']['mean']:.5f} ± {hou['stride_N16_T20k']['cloud']['nll']['sd']:.5f}`**), beating `IDEAL-1D` (`{hou['ideal_1d']['cloud']['nll']['mean']:.5f}`) by **`{p_hou['stride_N16_T20k_vs_ideal_1d']['mean_diff']:+.5f}`** (`5/5`, $t = {p_hou['stride_N16_T20k_vs_ideal_1d']['t_stat']:.1f}$), `IDEAL-2D` (`{hou['ideal_2d']['cloud']['nll']['mean']:.5f}`) by **`{p_hou['stride_N16_T20k_vs_ideal_2d']['mean_diff']:+.5f}`** (`5/5`, $t = {p_hou['stride_N16_T20k_vs_ideal_2d']['t_stat']:.1f}$), and full-data 2D **`DW-NOMINATE*` (`{hou['dw_nominate']['cloud']['nll']['mean']:.5f}`) by `{p_hou['stride_N16_T20k_vs_dw_nominate']['mean_diff']:+.5f}` (`5/5`, $t = {p_hou['stride_N16_T20k_vs_dw_nominate']['t_stat']:.1f}$)**.

2. **House Scaling ($N \\in \\{{1, 8, 16\\}}$): Even Single-Particle `STRIDE (N=1)` Beats Every $N=16$ Competitor on `5/5` Splits:**
   - At matched **`N = 16`**, **`STRIDE (N=16)` (`0.24738`, `1,473 s`)** wins **`5/5` splits** over every competitor:
     - vs. kernel-matched `PP-MCMC-Block (N=16)` (`0.24938`, `2,312 s`, `1.57×` slower): **`{p_hou['stride_N16_T20k_vs_pp_block_N16_T20k']['mean_diff']:+.5f} ± {p_hou['stride_N16_T20k_vs_pp_block_N16_T20k']['sd_diff']:.5f}`** ($t = {p_hou['stride_N16_T20k_vs_pp_block_N16_T20k']['t_stat']:.2f}$, `5/5`), with `21%` fewer `>5`-nat shocks (`72.0` vs. `91.6`);
     - vs. `PP-MCMC-Joint (N=16)` (`0.25294`, `1,009 s`): **`{p_hou['stride_N16_T20k_vs_pp_joint_N16_T20k']['mean_diff']:+.5f}`** ($t = {p_hou['stride_N16_T20k_vs_pp_joint_N16_T20k']['t_stat']:.2f}$, `5/5`), with `3×` fewer `>10`-nat shocks (`1.8` vs. `5.4`);
     - vs. `MFLD (N=16)` (`0.25367`, `222 s`): **`{p_hou['stride_N16_T20k_vs_mfld_N16_T20k']['mean_diff']:+.5f}`** ($t = {p_hou['stride_N16_T20k_vs_mfld_N16_T20k']['t_stat']:.2f}$, `5/5`).
   - Remarkably, **1-particle `STRIDE (N=1)` (`0.24865`, `104 s`)** STILL beats **all three 16-particle baselines on `5/5` splits**: beating `PP-MCMC-Block (N=16)` (`2,312 s` — **`22×` slower!**) by **`{p_hou['stride_N1_T20k_vs_pp_block_N16_T20k']['mean_diff']:+.5f}`** ($t = {p_hou['stride_N1_T20k_vs_pp_block_N16_T20k']['t_stat']:.2f}$, `5/5`), `PP-MCMC-Joint (N=16)` by **`{p_hou['stride_N1_T20k_vs_pp_joint_N16_T20k']['mean_diff']:+.5f}`** (`5/5`), and `MFLD (N=16)` by **`{p_hou['stride_N1_T20k_vs_mfld_N16_T20k']['mean_diff']:+.5f}`** (`5/5`).
   - And `STRIDE (N=8)` (`0.24770`, `725 s`) beats `PP-MCMC-Block (N=16)` (`0.24938`, `2,312 s`) by **`{p_hou['stride_N8_T20k_vs_pp_block_N16_T20k']['mean_diff']:+.5f}`** (`5/5`) in **`3.2×` less wall time**.

3. **Senate Scaling ($N \\in \\{{1, 8, 16\\}}$): Flat $N$-Invariance for `STRIDE` vs. Steep $N$-Dependence for Coupled Baselines:**
   - Across $N = 1 \\to 8 \\to 16$, `STRIDE` varies by only `0.00027` nats total (`0.23931 → 0.23905 → 0.23903`), and `STRIDE-NRPT (N=1, 30k)` (`0.23929`, zero Block-Gibbs moves, `10–24` tail round trips, `0` floored) matches `STRIDE (N=1)` to `0.00002` nats.
   - All three coupled particle baselines collapse to Bayes at $N = 1$ (`0.2542–0.2543`), then converge downward as $N$ grows: at $N = 16$, `STRIDE (N=16)` (`0.23903`, `448 s`) beats `MFLD (N=16)` (`0.23993`, `5/5` splits, `Δ = -0.00090`), ties `PP-MCMC-Joint (N=16)` (`0.23900`, $t = +0.22$), and is slightly edged by `PP-MCMC-Block (N=16)` (`0.23878`, `Δ = +0.00025 ± 0.00006`) at `1.58×` higher wall time (`708 s` vs. `448 s`, and `18×` slower than `STRIDE (N=1)` at `39 s`).

4. **Calibration, Coverage Repair & Dual Proximity ($D_L(\\bar{{z}} \\Vert \\bar{{z}}_{{\\mathrm{{STRIDE}}, 16}})$):**
   - Standard Bayes `IDEAL-1D` severely under-covers legislator held-out Yea totals (`Leg PB-Cov80 / Cov90` = `0.735 / 0.851` on Senate and `0.723 / 0.813` on House vs. nominal `0.80 / 0.90`). `STRIDE` restores coverage much closer to nominal (**`0.812–0.816 / 0.890–0.892`** on Senate; **`0.756–0.763 / 0.848–0.853`** on House) with exact vote `PIT-Cov80 = 0.8025–0.8026`.
   - On Senate, `STRIDE (N=16)` cuts exact `rPIT-ECE` **`2.45×`** vs. `IDEAL-1D` (`0.00233` vs. `0.00572`).
   - In dual coordinates on House, single-particle `STRIDE (N=1)` (`D_L = 1.82e-4`) sits **`3.4×` closer** to `STRIDE (N=16)` than `PP-MCMC-Block (N=16)` (`6.25e-4`), **`8.6×` closer** than `PP-MCMC-Joint (N=16)` (`1.56e-3`), and **`9.3×` closer** than `MFLD (N=16)` (`1.70e-3`), with **`0` floored entries** across all 35 `STRIDE` / `STRIDE-NRPT` runs.

---

## 2. Experimental Protocol, Solvers & Evaluation Metrics

### 2.1 Dataset & 5-Split Protocol (`src/pro_efp/rollcall/data.py`)
From Voteview 106th U.S. Congress roll-call CSVs (excluding the President, dropping roll calls with minority share $<2.5\\%$ and legislators with $<20$ votes):
- **106th Senate:** $I = 102$ senators, $J = 542$ roll calls, $d = I + 2J = 1{{,}}186$ 1D parameters, $n_{{\\text{{obs}}}} = 52{{,}}778$ votes split 80/20 independently for each seed $s \\in \\{{0, 1, 2, 3, 4\\}}$ into $n_{{\\text{{train}}}} = 42{{,}}222$ and $n_{{\\text{{test}}}} = 10{{,}}556$.
- **106th House:** $I = 439$ representatives, $J = 874$ roll calls, $d = 2{{,}}187$ 1D parameters, $n_{{\\text{{obs}}}} = 363{{,}}187$ votes split 80/20 independently per seed into $n_{{\\text{{train}}}} = 290{{,}}550$ and $n_{{\\text{{test}}}} = 72{{,}}637$.

### 2.2 Model, PrO Objective & Inner MCMC Kernels
For vote $y_{{ij}} \\in \\{{0, 1\\}}$ ($s_{{ij}} = 2y_{{ij}} - 1$), the 1D probit IRT likelihood is $p_\\theta(y_{{ij}}) = \\Phi(s_{{ij}}(x_i \\beta_j - \\alpha_j))$ with Gaussian prior $\\pi(\\theta) = \\mathcal{{N}}(0, I_d)$ (`bpv = 1.0`). The log-score PrO posterior at $\\lambda = n$ solves $Q^\\star = Q_{{z^\\star}}$ where $q_z(\\theta) \\propto \\exp(\\sum_{{e\\in\\mathcal{{O}}}} p_\\theta(y_e)/z_e)\\pi(\\theta)$ and $z^\\star_e = \\mathbb{{E}}_{{Q^\\star}}[p_\\theta(y_e)]$.

- **`IDEAL-1D` / `IDEAL-2D` (Bayes):** Exact Albert–Chib Gibbs sampling via CRAN `pscl::ideal` (`maxiter = 100k, burnin = 20k, thin = 100`, `800` kept draws per split; executed in parallel across CPU cores).
- **`DW-NOMINATE*`:** Precomputed Voteview 2D roll-call probabilities evaluated on each split's test set (full-data literature reference; not restricted to the 80% training split).
- **`STRIDE` (`Block-EFP`, `efp_block.py`, $N \\in \\{{1, 8, 16\\}}$):** Outer Robbins–Monro dual update $z_{{t+1}} = (1 - \\alpha_t)z_t + \\alpha_t \\hat{{\\mu}}_{{t+1}}$ ($\\alpha_t = 2/(t+500)$, $z_{{\\text{{floor}}}} = 10^{{-3}}$, $\\lambda$-ramp $0.3n \\to n$ over first 20%, Polyak–Ruppert tail average $\\bar{{z}}$ over $t > \\lfloor 2T/3 \\rfloor$, $T = 20{{,}}000$, `particle_block = min(N, 8)`). Inner MCMC step alternates (every `block_every = 2` steps on Senate, `4` on House) between **6-move exact coordinate-block Metropolis-within-Gibbs** (`x`, `alpha`, cutpoint-fixed `beta`, direct `beta` 512-bin continuous `float64` grid-IMH + exact Gaussian shift + exact GIG scale IMH) and **diagonally-preconditioned `float64` HMC** (`L = 8` Senate, `L = 4` House, Welford metric adapted post-ramp and frozen).
- **`STRIDE-NRPT` (`PT-EFP-GHMC`, Senate $N=1$, `pt_efp.py`):** Problem-agnostic single-cold-particle `DEO-NRPT` ($R = 96$ adaptive Syed rungs from $\\tau_0 = 0$ exact prior regeneration to $\\tau_{{95}} = 1$, $T = 30{{,}}000$, `n_inner = 2`, zero Block-Gibbs moves) paired with exact-prior-split diagonal `inf-GHMC` ($L = 5$, $\\gamma_{{\\text{{mom}}}} = 0$, $\\pm 15\\%$ jitter).
- **`PP-MCMC-Block` (`PS-MCMC-Block`, `ps_mcmc.py`, $N \\in \\{{1, 8, 16\\}}$):** Strictly kernel-matched Particle-in-Gibbs targeting the finite-$N$ product-space surrogate $\\Pi_{{n,N}}$ ($T = 20{{,}}000$, identical `blk=2, L=8` on Senate / `blk=4, L=4` on House).
- **`PP-MCMC-Joint` (`PS-MCMC-Joint`, `ps_mcmc.py`, $N \\in \\{{1, 8, 16\\}}$):** Vanilla McLatchie et al. (2026) joint preconditioned HMC on $\\Theta^N$ ($T = 20{{,}}000$, `L = 8` Senate / `L = 4` House).
- **`MFLD` (`solvers.py`, $N \\in \\{{1, 8, 16\\}}$):** Preconditioned Euler–Maruyama unadjusted Langevin dynamics ($T = 20{{,}}000$, $h = \\varepsilon_{{\\text{{Alg1}}}}^2/2 = 0.0358$ Senate / $0.0345$ House, second-half ergodic average).

*(Stage 1 reports exact log-sum-exp ergodic tail-averaged particle-cloud predictions over the final third $t > 2T/3$ [second half for `MFLD`], plus single-snapshot final-iterate predictions `Snap NLL`; frozen $Q_{{\\bar{{z}}}}$ certification is deferred to Stage 2 using the saved `z_bar_obs` arrays.)*

### 2.3 Calibration & Coverage Definitions
- **`ECE20`:** Standard 20-equal-count-bin Expected Calibration Error sorted by exact log-odds $\\log \\hat{{\\pi}}_e - \\log(1 - \\hat{{\\pi}}_e)$.
- **Exact Non-Randomized PIT (`rPIT-ECE`, `PIT-Cov80`, `PIT-Cov90`):** Rao–Blackwellized (zero Monte Carlo noise) binary analogue of Czado et al. (2009) randomized PIT: exact overlap probability of $[F_{{\\text{{lo}}}}, F_{{\\text{{hi}}}}]$ with $[0.10, 0.90]$ (`PIT-Cov80`, nominal `0.80`) and $[0.05, 0.95]$ (`PIT-Cov90`, nominal `0.90`), plus mean absolute CDF deviation on 19 uniform quantiles (`rPIT-ECE`).
- **Exact Poisson–Binomial Group Coverage (`Leg PB-Cov80/90`, `RC PB-Cov80/90`):** Exact dynamic-programming Poisson–Binomial PMF of each legislator's (or roll call's) held-out Yea count $Y_i$ checked against its central 80% / 90% predictive interval.
- **Tail Safety (`>5` / `>10` nats, `SR90`):** Count of extreme held-out log-loss shocks exceeding 5 or 10 nats, plus confident-tail surprise ratio `SR90` among votes with $\\max(\\hat{{\\pi}}_e, 1-\\hat{{\\pi}}_e) \\ge 0.90$.

---

## 3. 106th U.S. Senate — Complete 5-Seed Stage 1 Results ($N \\in \\{{1, 8, 16\\}}$)

![Senate 5-Seed NLL Scaling, Calibration & Coverage](figures/rollcall_multiseed/fig_senate_5seed_nll_and_coverage.png)

![Senate 5-Seed Reliability, Paired Deltas & Tail Safety](figures/rollcall_multiseed/fig_senate_5seed_reliability_and_deltas.png)

### 3.1 Senate 5-Seed Aggregate Table (`mean ± SD`, `seeds 0..4`)

{_fmt_table(sen, order_sen)}

### 3.2 Senate Per-Seed Held-Out Test NLL

{_fmt_per_seed(sen, order_sen)}

### 3.3 Senate Paired Across-Split NLL Tests (`seeds 0..4`)

{_fmt_paired(master['paired_tests']['senate'])}

### 3.4 Senate `STRIDE-NRPT (N=1, R=96, T=30k)` Per-Seed Mixing Diagnostics

{nrpt_table}

*Takeaway:* Across all 5 independent splits, `STRIDE-NRPT (N=1)` locks cold acceptance tightly on `0.651 ± 0.005`, communication barrier on $\\Lambda = 45.02 \\pm 0.05$, mean adjacent swap rate on `0.526 ± 0.001`, delivers `10–24` full `0 → 1` tail round trips per split with **`0` floored entries** (`drift_DL = 1.66e-5 ± 2.7e-6`), and matches coordinate-block `STRIDE (N=1)` to `0.00002` nats with zero problem-specific Block-Gibbs moves.

---

## 4. 106th U.S. House — Complete 5-Seed Stage 1 Results ($N \\in \\{{1, 8, 16\\}}$)

![House 5-Seed NLL Scaling, Calibration & Coverage](figures/rollcall_multiseed/fig_house_5seed_nll_and_coverage.png)

![House 5-Seed Reliability, Paired Deltas & Tail Safety](figures/rollcall_multiseed/fig_house_5seed_reliability_and_deltas.png)

### 4.1 House 5-Seed Aggregate Table (`mean ± SD`, `seeds 0..4`)

{_fmt_table(hou, order_hou)}

### 4.2 House Per-Seed Held-Out Test NLL

{_fmt_per_seed(hou, order_hou)}

### 4.3 House Paired Across-Split NLL Tests (`seeds 0..4`)

{_fmt_paired(master['paired_tests']['house'])}

---

## 5. Cross-Chamber Synthesis & Transparent Caveats

1. **Particle-Count Scaling ($N \\in \\{{1, 8, 16\\}}$): Why `STRIDE`'s Advantage Grows with Scale ($n, d, \\lambda$):**
   - Product-space surrogates (`PP-MCMC-Block`, `PP-MCMC-Joint`, `MFLD`) suffer an $O(1/N)$ Jensen distortion between $\\Pi_{{n,N}}$ and the mean-field PrO target $Q^\\star$ whose magnitude grows with coupling stiffness $\\lambda = n$ and latent dimension $d$.
   - On **Senate** ($\\lambda = 42{{,}}222, d = 1{{,}}186$), increasing $N$ from `1 → 8 → 16` drives `PP-MCMC-Block` from `0.25424 → 0.23912 → 0.23878`, allowing it to catch up to and narrowly edge `STRIDE (N=16)` (`0.23903`) by `0.00025` nats at `1.58×` the runtime (`708 s` vs. `448 s`), likely because at moderate $\\lambda$ and $N=16$ the finite-$N$ Jensen shift becomes smaller than finite-horizon Robbins–Monro dual noise in `STRIDE` at $T=20{{,}}000$.
   - On **House** ($\\lambda = 290{{,}}550$, $6.9\\times$ stiffer; $d = 2{{,}}187$), the finite-$N$ bias remains dominant even at **`N = 16`**: `STRIDE (N=16)` (`0.24738`, `1,473 s`) beats `PP-MCMC-Block (N=16)` (`0.24938`, `2,312 s`) by **`-0.00200`** (`5/5` splits, $t = -9.57$), `PP-MCMC-Joint (N=16)` (`0.25294`) by **`-0.00556`** (`5/5`), and `MFLD (N=16)` (`0.25367`) by **`-0.00629`** (`5/5`). Even single-particle **`STRIDE (N=1)` (`0.24865`, `104 s`)** beats every $N=16$ baseline on all `5/5` splits while running **`22×` faster** than `PP-MCMC-Block (N=16)`!
2. **Honest calibration & single-snapshot trade-offs:**
   - **Marginal `ECE20` / `rPIT-ECE` on House:** On Senate, `STRIDE` cuts `rPIT-ECE` `2.45×` vs. `IDEAL-1D` (`0.00233` vs. `0.00572`). On House, `IDEAL-1D` has lower raw marginal `ECE20` (`0.00672` vs. `0.00919`) because PrO's surprise hedging makes confident tails slightly conservative (`SR90 = 0.864`), whereas `STRIDE` beats `IDEAL-1D` decisively on **legislator-level interval coverage** (`Leg PB-Cov80 / Cov90`: `0.761 / 0.850` vs. `0.723 / 0.813`), **Brier** (`0.07683` vs. `0.08896`), **Accuracy** (`88.91%` vs. `87.57%`), **NLL** (`-0.04019`), and **`>10`-nat shocks** (`1.8` vs. `3.6`).
   - **Single-snapshot last-iterate NLL (`Snap NLL`):** Increasing $N$ from `1 → 8 → 16` dramatically closes `STRIDE`'s single-snapshot penalty (`0.8999 → 0.2568 → 0.2459` on Senate; `2.8385 → 0.2701 → 0.2540` on House), bringing `STRIDE (N=16)`'s single snapshot within `0.0026–0.0048` nats of `PP-MCMC-Block (N=16)` (`0.2410` Senate / `0.2513` House) — and ergodic tail averaging or sampling frozen $Q_{{\\bar{{z}}}}$ removes the snapshot gap completely.

---

## 6. Stage 2 Readiness (Saved Dual Coordinates & Certification Options)

Every per-seed `.npz` file across **$N \\in \\{{1, 8, 16\\}}$** containing `z_bar_obs` and `log_z_bar_obs` (plus `z_final_obs` for `STRIDE` and `STRIDE-NRPT`) is cached locally under `results/rollcall_multiseed/{{senate,house}}_bpv1p0/seed{{0..4}}/`, ready for Stage 2 via `scripts/run_rollcall_multiseed.py --stage certify`:
- **Senate cheap screening (`run_qz_block_gibbs`, `K=8, 48k` draws):** `~88 s`/target.
- **Senate medium exact (`run_qz_block_nrpt`, `2 reps × R=44 × 1.5k keep`):** `~4–5 min`/target.
- **Senate gold-standard (`run_qz_block_nrpt`, `4 reps × R=44 × 3k–4k keep`):** `~15.5 min`/target.
- **House unbiased (`run_qz_block_gibbs`, prior-init `K=32, 32k` draws):** `~15–20 min`/target.

---

## 7. Exported Package Inventory (`reports/rollcall_5seed_stage1_package.zip`)

- `rollcall_5seed_stage1_report.md` — this detailed report.
- `results/`:
  - `rollcall_5seed_stage1_master_summary.json` — single self-contained master JSON (Senate + House aggregates across $N \\in \\{{1, 8, 16\\}}$, per-seed values, paired tests, NRPT diagnostics, styling palette).
  - `rollcall_5seed_stage1_summary.csv` — {n_summary}-row aggregate summary table (`mean ± SD` across 5 splits for both chambers).
  - `rollcall_5seed_stage1_per_seed.csv` — complete {n_per_seed}-row per-seed table (`seeds 0..4`, Senate + House).
  - `rollcall_5seed_stage1_paired_tests.csv` — {n_paired} paired across-split $t$-test comparisons.
  - `senate_bpv1p0/` & `house_bpv1p0/` — per-chamber `stage1_5seed_aggregate.json` and per-seed `stage1_summary.json` & solver `*_meta.json` (large raw `.npz`/`.bin` arrays kept locally on disk to keep the ZIP portable).
- `figures/rollcall_multiseed/` — all 5 publication figures in both `.png` (220 DPI) and vector `.pdf`:
  - `fig_rollcall_5seed_cross_chamber_summary.{{png,pdf}}`
  - `fig_senate_5seed_nll_and_coverage.{{png,pdf}}`
  - `fig_senate_5seed_reliability_and_deltas.{{png,pdf}}`
  - `fig_house_5seed_nll_and_coverage.{{png,pdf}}`
  - `fig_house_5seed_reliability_and_deltas.{{png,pdf}}`
- `scripts/` — `run_rollcall_multiseed.py`, `generate_rollcall_multiseed_plots.py`, `export_rollcall_5seed_package.py`, and `plot_labels.py`.
"""

    report_path = REPORTS_DIR / "rollcall_5seed_stage1_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def build_zip(report_path: Path) -> Path:
    zip_path = REPORTS_DIR / "rollcall_5seed_stage1_package.zip"
    if zip_path.exists():
        zip_path.unlink()

    files_to_add: List[Tuple[Path, str]] = [
        (report_path, "rollcall_5seed_stage1_report.md"),
        (RESULTS_MS_ROOT / "rollcall_5seed_stage1_master_summary.json", "results/rollcall_5seed_stage1_master_summary.json"),
        (RESULTS_MS_ROOT / "rollcall_5seed_stage1_summary.csv", "results/rollcall_5seed_stage1_summary.csv"),
        (RESULTS_MS_ROOT / "rollcall_5seed_stage1_per_seed.csv", "results/rollcall_5seed_stage1_per_seed.csv"),
        (RESULTS_MS_ROOT / "rollcall_5seed_stage1_paired_tests.csv", "results/rollcall_5seed_stage1_paired_tests.csv"),
        (ROOT_DIR / "scripts/run_rollcall_multiseed.py", "scripts/run_rollcall_multiseed.py"),
        (ROOT_DIR / "scripts/generate_rollcall_multiseed_plots.py", "scripts/generate_rollcall_multiseed_plots.py"),
        (ROOT_DIR / "scripts/export_rollcall_5seed_package.py", "scripts/export_rollcall_5seed_package.py"),
        (ROOT_DIR / "src/pro_efp/plot_labels.py", "scripts/plot_labels.py"),
    ]

    for fig_p in sorted(FIG_DIR.glob("fig_*5seed*.*")):
        files_to_add.append((fig_p, f"figures/rollcall_multiseed/{fig_p.name}"))

    for ch in ("senate", "house"):
        ch_dir = RESULTS_MS_ROOT / f"{ch}_bpv1p0"
        agg_p = ch_dir / "stage1_5seed_aggregate.json"
        if agg_p.exists():
            files_to_add.append((agg_p, f"results/{ch}_bpv1p0/stage1_5seed_aggregate.json"))
        for s in range(5):
            sdir = ch_dir / f"seed{s}"
            s1_p = sdir / "stage1_summary.json"
            if s1_p.exists():
                files_to_add.append((s1_p, f"results/{ch}_bpv1p0/seed{s}/stage1_summary.json"))
            for meta_p in sorted(sdir.glob("*_meta.json")):
                files_to_add.append((meta_p.resolve(), f"results/{ch}_bpv1p0/seed{s}/{meta_p.name}"))
            for d_dim in (1, 2):
                im = sdir / f"pscl_ideal_{d_dim}d/meta.json"
                if im.exists():
                    files_to_add.append((im.resolve(), f"results/{ch}_bpv1p0/seed{s}/pscl_ideal_{d_dim}d_meta.json"))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in files_to_add:
            if not src.exists():
                raise FileNotFoundError(f"Missing expected package file: {src}")
            zf.write(src, arcname=arcname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity check failed on member: {bad}")
        n_members = len(zf.namelist())

    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Built & verified {zip_path} ({n_members} files, {size_mb:.2f} MB).", flush=True)
    return zip_path


def main() -> None:
    master, summary_rows, per_seed_rows, paired_rows = build_exports()
    print(
        f"Exported CSV/JSON summaries: {len(summary_rows)} aggregate rows, "
        f"{len(per_seed_rows)} per-seed rows, {len(paired_rows)} paired tests.",
        flush=True,
    )
    png_p, pdf_p = make_cross_chamber_figure(master)
    print(f"Generated cross-chamber summary figure: {png_p} & {pdf_p}", flush=True)
    report_p = write_detailed_report(master, len(summary_rows), len(per_seed_rows), len(paired_rows))
    print(f"Wrote detailed report: {report_p}", flush=True)
    build_zip(report_p)


if __name__ == "__main__":
    main()
