#!/usr/bin/env python3
"""Plot 5 — Runtime & Matched-Kernel Cost + Accuracy-Time Pareto Across All 3 Benchmarks.

Reads exclusively from `results/paper_plots/`:
  - `runtime/theoph_timings.json`
  - `rollcall/{senate,house}_5seed_summary.csv` & `rollcall/{senate,house}_seed0_online_traces.json`
  - `movielens/lam1_5seed_per_seed.csv` & `movielens/lam1_seed0_trace_{N1,N4,N16}.json`

Exports:
  - `results/paper_plots/runtime/matched_kernel_timings.json`
  - `results/exp_timings_summary.json`
  - `figures/exp_runtime_matched_kernel.{pdf,png}` (2x3: Top row = Matched-kernel runtime vs N;
    Bottom row = Accuracy vs wall-clock Pareto frontier across Theophylline, Roll-Call, MovieLens)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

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
    STYLES,
    apply_icml_style,
    labels_dict,
    save_figure,
    style_axes,
    update_manifest,
)

RT_DIR = DATA_ROOT / "runtime"
RT_DIR.mkdir(parents=True, exist_ok=True)


def assemble_timings() -> Dict[str, Any]:
    theoph = json.loads((RT_DIR / "theoph_timings.json").read_text(encoding="utf-8"))
    rc_sen = pd.read_csv(DATA_ROOT / "rollcall/senate_5seed_summary.csv")
    rc_hou = pd.read_csv(DATA_ROOT / "rollcall/house_5seed_summary.csv")
    ml_df = pd.read_csv(DATA_ROOT / "movielens/lam1_5seed_per_seed.csv")

    # Prefer warmup-excluded GPU trace timings when available, falling back to 5-seed mean wall_seconds
    def _load_json(p: Path) -> Dict[str, Any] | None:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    rc_tr = {
        "senate": _load_json(DATA_ROOT / "rollcall/senate_seed0_online_traces.json"),
        "house": _load_json(DATA_ROOT / "rollcall/house_seed0_online_traces.json"),
    }
    ml_tr = {
        1: _load_json(DATA_ROOT / "movielens/lam1_seed0_trace_N1.json"),
        4: _load_json(DATA_ROOT / "movielens/lam1_seed0_trace_N4.json"),
        16: _load_json(DATA_ROOT / "movielens/lam1_seed0_trace_N16.json"),
    }

    summary = {
        "hardware": "NVIDIA GeForce RTX 4090 Laptop GPU (16 GB VRAM), IEEE float64 JAX",
        "theophylline": theoph["records"],
        "rollcall": {"senate": [], "house": []},
        "movielens": [],
    }

    for ch, df_ch in [("senate", rc_sen), ("house", rc_hou)]:
        tr_ch = rc_tr[ch]["solvers"] if rc_tr[ch] is not None else {}
        for _, row in df_ch.iterrows():
            slug = str(row["slug"])
            if pd.isna(row["N"]):
                continue
            tr_key = slug.replace("stride_N", "stride_block_N")
            gpu_w = tr_ch[tr_key]["gpu_wall_seconds"] if tr_key in tr_ch else float(row["wall_s_mean"])
            summary["rollcall"][ch].append({
                "slug": slug,
                "method": str(row["method"]),
                "N": int(row["N"]),
                "T": int(row["T"]),
                "wall_5seed_mean_s": float(row["wall_s_mean"]),
                "gpu_wall_seed0_s": float(gpu_w),
                "nll_5seed_mean": float(row["nll_mean"]),
                "nll_5seed_sd": float(row["nll_sd"]),
            })

    ml_agg = ml_df.groupby(["raw_slug", "method", "N", "T"], as_index=False).agg(
        wall_5seed_mean_s=("wall_seconds", "mean"),
        nll_5seed_mean=("tail_nll", "mean"),
        nll_5seed_sd=("tail_nll", "std"),
    )
    tr_map_slug = {"efp": "stride", "ps_bip": "pp_bip", "ps_joint": "pp_joint", "mfld": "mfld"}
    for _, row in ml_agg.iterrows():
        n_val = int(row["N"])
        if n_val <= 0:
            continue
        pref = str(row["raw_slug"]).split("_N")[0]
        tk = tr_map_slug.get(pref)
        gpu_w = float(row["wall_5seed_mean_s"])
        if n_val in ml_tr and ml_tr[n_val] is not None and tk in ml_tr[n_val]["solvers"]:
            gpu_w = float(ml_tr[n_val]["solvers"][tk]["wall_seconds"])
        summary["movielens"].append({
            "raw_slug": str(row["raw_slug"]),
            "method": str(row["method"]),
            "N": n_val,
            "T": int(row["T"]),
            "wall_5seed_mean_s": float(row["wall_5seed_mean_s"]),
            "gpu_wall_seed0_s": gpu_w,
            "nll_5seed_mean": float(row["nll_5seed_mean"]),
            "nll_5seed_sd": float(row["nll_5seed_sd"]),
        })

    txt = json.dumps(summary, indent=2)
    (RT_DIR / "matched_kernel_timings.json").write_text(txt, encoding="utf-8")
    (ROOT / "results/exp_timings_summary.json").write_text(txt, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-name", default=METHOD_NAME)
    args = parser.parse_args()

    apply_icml_style()
    L = labels_dict(args.method_name)
    summary = assemble_timings()

    fig, axes = plt.subplots(
        2, 3, figsize=(FULL_WIDTH_W, 3.65),
        gridspec_kw=dict(wspace=0.33, hspace=0.42, left=0.075, right=0.985, top=0.92, bottom=0.11),
    )

    # =========================================================================
    # TOP ROW: Matched-Kernel Wall-Clock Runtime vs N
    # =========================================================================

    # (a) Theophylline Bateman (T=20k, warmup-excluded)
    ax = axes[0, 0]
    df_th = pd.DataFrame(summary["theophylline"])
    df_bat = df_th[df_th["tier"] == "bateman"]
    th_specs = [
        ("STRIDE (ULA)", f"{L['stride_ula']}", STYLES["stride_ula"]),
        ("MFLD", f"{L['mfld']}", STYLES["mfld"]),
        ("STRIDE (NRPT-GHMC)", f"{L['stride']} (NRPT)", STYLES["stride"]),
        ("PP-MCMC", f"{L['pp_mcmc']}", STYLES["pp_mcmc"]),
    ]
    for m_key, lab, st in th_specs:
        sub = df_bat[df_bat["method"] == m_key].sort_values("N")
        if m_key in ("MFLD", "PP-MCMC"):
            sub = sub[sub["N"] >= 4]
        ax.plot(sub["N"], sub["wall_s_mean"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64]); ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel(r"Particles $N$"); ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("(a) Theophylline ($T=20$k)")
    style_axes(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper left", fontsize=4.8, handlelength=1.4, borderpad=0.2, labelspacing=0.16)

    # (b) Roll-Call House (T=20k, 5-seed mean wall time)
    ax = axes[0, 1]
    df_rc = pd.DataFrame(summary["rollcall"]["house"])
    rc_groups = [
        ("STRIDE (", f"{L['stride']} (Block)", STYLES["stride"], False),
        ("PP-MCMC-Block", f"{L['pp_block']}", STYLES["pp_mcmc"], True),
        ("PP-MCMC-Joint", f"{L['pp_joint']}", STYLES["pp_joint"], True),
        ("MFLD", f"{L['mfld']}", STYLES["mfld"], True),
    ]
    for pref, lab, st, drop_n1 in rc_groups:
        sub = df_rc[df_rc["method"].str.startswith(pref)].sort_values("N")
        if drop_n1:
            sub = sub[sub["N"] >= 8]
        ax.plot(sub["N"], sub["wall_5seed_mean_s"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
    # Annotate speedup of STRIDE (Block) vs PP-MCMC (Block) at N=16 cleanly
    s16_w = df_rc[df_rc["slug"] == "stride_N16_T20k"]["wall_5seed_mean_s"].iloc[0]
    p16_w = df_rc[df_rc["slug"] == "pp_block_N16_T20k"]["wall_5seed_mean_s"].iloc[0]
    ax.annotate(
        rf"${p16_w / s16_w:.2f}\times$ faster",
        xy=(16, s16_w), xytext=(2.8, s16_w * 0.62),
        fontsize=4.9, color=PALETTE["stride"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["stride"], lw=0.65),
    )
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1, 8, 16]); ax.set_xticklabels(["1", "8", "16"])
    ax.set_ylim(75, 4200)
    ax.set_xlabel(r"Particles $N$"); ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("(b) Roll-Call House ($T=20$k)")
    style_axes(ax, ygrid=True)
    ax.legend(loc="upper left", fontsize=4.6, handlelength=1.35, borderpad=0.2, labelspacing=0.15)

    # (c) MovieLens-1M (lambda=n, T=20k)
    ax = axes[0, 2]
    df_ml = pd.DataFrame(summary["movielens"])
    ml_groups = [
        ("STRIDE", f"{L['stride']} (Bip.)", STYLES["stride"], False),
        ("PP-MCMC (Block)", f"{L['pp_block']}", STYLES["pp_mcmc"], True),
        ("PP-MCMC (Joint)", f"{L['pp_joint']}", STYLES["pp_joint"], True),
        ("MFLD", f"{L['mfld']}", STYLES["mfld"], True),
    ]
    for mkey, lab, st, drop_n1 in ml_groups:
        sub = df_ml[df_ml["method"] == mkey].sort_values("N")
        if drop_n1:
            sub = sub[sub["N"] >= 4]
        ax.plot(sub["N"], sub["wall_5seed_mean_s"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1", "4", "16"])
    ax.set_ylim(60, 2200)
    ax.set_xlabel(r"Particles $N$"); ax.set_ylabel("Wall-clock time (s)")
    ax.set_title(r"(c) MovieLens-1M ($\lambda=n$, $T=20$k)")
    style_axes(ax, ygrid=True)
    ax.legend(loc="upper left", fontsize=4.6, handlelength=1.35, borderpad=0.2, labelspacing=0.15)

    # =========================================================================
    # BOTTOM ROW: Accuracy vs Wall-Clock Time Pareto Frontiers (lower-left = better)
    # =========================================================================

    # (d) Theophylline Bateman Pareto: V(Q) vs wall-clock time
    ax = axes[1, 0]
    for m_key, lab, st in th_specs:
        sub = df_bat[df_bat["method"] == m_key].sort_values("N")
        if m_key in ("MFLD", "PP-MCMC"):
            sub = sub[sub["N"] >= 4]
        ax.plot(sub["wall_s_mean"], sub["V_median"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        for _, r in sub.iterrows():
            if int(r["N"]) in (1, 64) and m_key in ("STRIDE (NRPT-GHMC)", "PP-MCMC", "MFLD"):
                ax.annotate(f"N={int(r['N'])}", (r["wall_s_mean"], r["V_median"]), textcoords="offset points", xytext=(3, 2), fontsize=4.6, color=st["color"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(right=4.8)
    ax.set_xlabel("Wall-clock time (s)"); ax.set_ylabel(r"Median $V(Q_{\bar{z}}) = D_L(\bar{z}\|z^*)$")
    ax.set_title("(d) Theophylline accuracy vs. time")
    style_axes(ax, ygrid=True, xgrid=True)

    # (e) Roll-Call House Pareto: 5-seed NLL vs wall-clock time
    ax = axes[1, 1]
    rc_h_full = pd.read_csv(DATA_ROOT / "rollcall/house_5seed_summary.csv")
    b1_nll = float(rc_h_full[rc_h_full["slug"] == "ideal_1d"]["nll_mean"].iloc[0])
    b2_nll = float(rc_h_full[rc_h_full["slug"] == "ideal_2d"]["nll_mean"].iloc[0])
    ax.axhline(b2_nll, color=PALETTE["bayes_2"], ls=":", lw=0.85, zorder=1, label="Bayes ($k=2$)")
    for pref, lab, st, drop_n1 in rc_groups:
        sub = df_rc[df_rc["method"].str.startswith(pref)].sort_values("N")
        if drop_n1:
            sub = sub[sub["N"] >= 8]
        ax.plot(sub["wall_5seed_mean_s"], sub["nll_5seed_mean"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        for _, r in sub.iterrows():
            if int(r["N"]) in (1, 16):
                dy = -7 if pref == "STRIDE (" else 3
                ax.annotate(f"N={int(r['N'])}", (r["wall_5seed_mean_s"], r["nll_5seed_mean"]), textcoords="offset points", xytext=(3, dy), fontsize=4.6, color=st["color"])
    ax.set_xscale("log")
    ax.set_xlim(right=4600)
    ax.set_ylim(0.245, 0.265)
    ax.set_xlabel("Wall-clock time (s)"); ax.set_ylabel("5-seed held-out NLL")
    ax.set_title("(e) Roll-Call House Pareto")
    style_axes(ax, ygrid=True, xgrid=True)

    # (f) MovieLens-1M Pareto: 5-seed NLL vs wall-clock time
    ax = axes[1, 2]
    ml_all = pd.read_csv(DATA_ROOT / "movielens/lam1_5seed_per_seed.csv")
    b10_nll = float(ml_all[ml_all["raw_slug"] == "baseline_bayes_D10_flex"]["tail_nll"].mean())
    b2f_nll = float(ml_all[ml_all["raw_slug"] == "baseline_bayes_D2_flex"]["tail_nll"].mean())
    ax.axhline(b10_nll, color=PALETTE["bayes_2"], ls=":", lw=0.85, zorder=1, label=r"Bayes ($D=10$, learnt $\sigma_0$)")
    ax.axhline(b2f_nll, color=PALETTE["bayes_flex"], ls="-.", lw=0.80, zorder=1, label=r"Bayes ($D=2$, learnt $\sigma_0$)")
    for mkey, lab, st, drop_n1 in ml_groups:
        sub = df_ml[df_ml["method"] == mkey].sort_values("N")
        if drop_n1:
            sub = sub[sub["N"] >= 4]
        ax.plot(sub["wall_5seed_mean_s"], sub["nll_5seed_mean"], label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        for _, r in sub.iterrows():
            if int(r["N"]) in (1, 4, 16) and (mkey == "STRIDE" or int(r["N"]) == 16):
                dy = -7 if mkey == "STRIDE" else (4 if mkey == "PP-MCMC (Joint)" else 1)
                ax.annotate(f"N={int(r['N'])}", (r["wall_5seed_mean_s"], r["nll_5seed_mean"]), textcoords="offset points", xytext=(3, dy), fontsize=4.6, color=st["color"])
    ax.set_xscale("log")
    ax.set_xlim(right=2400)
    ax.set_ylim(1.155, 1.216)
    ax.set_xlabel("Wall-clock time (s)"); ax.set_ylabel("5-seed held-out NLL")
    ax.set_title("(f) MovieLens-1M Pareto")
    style_axes(ax, ygrid=True, xgrid=True)

    pdf_p, png_p = save_figure(fig, "exp_runtime_matched_kernel")
    update_manifest("figures", "exp_runtime_matched_kernel", {
        "pdf": str(pdf_p.relative_to(ROOT)),
        "png": str(png_p.relative_to(ROOT)),
        "timings_json": "results/paper_plots/runtime/matched_kernel_timings.json",
    })


if __name__ == "__main__":
    main()
