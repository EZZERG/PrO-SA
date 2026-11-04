"""Driver script for the Theophylline PK & ODE experiments (Tier 1 `theoph_bateman`
and Tier 2 `theoph_mm_ode`):
  1. Stage 0 Pre-Check & 3D Gauss-Hermite quadrature reference verification
  2. ULA step size h tuning on tuning seeds {0, 1, 2} over T = 20,000
  3. Main experiment grid across N in {2, 4, 8, 16, 32} and all 6 methods over 10 evaluation seeds
  4. Summary tables (`results/exp_theoph_summary.md`), CSV (`results/exp_theoph_results.csv`),
     and figures (`figures/fig_theoph_main.{pdf,png}`, `figures/fig_theoph_by_N.{pdf,png}`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pro_efp.config  # noqa: F401
from pro_efp.exp_theoph import (
    DEFAULT_CHECKPOINTS,
    EVAL_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    THEOPH_METHODS,
    THEOPH_N_GRID,
    make_theoph_model_and_ref,
    run_theoph_cell,
    run_theoph_stage0_precheck,
    tune_theoph_ula_step,
)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Stage 0 Pre-Check & 3D Quadrature Reference Verification
    # -----------------------------------------------------------------------
    print("[1/4] Running Stage 0 Pre-Check and verifying 3D quadrature references...")
    stage0 = run_theoph_stage0_precheck()
    for k, v in stage0.items():
        print(
            f"  {k:18s}: rel_res={v['rel_residual']:.2e}, w*(A)={v['w_star_A']:.4f} "
            f"(temp={v['w_temp_A']:.4f}), cov90*={v['cov_90_star']:.4f} (temp={v['cov_90_temp']:.4f})"
        )

    # -----------------------------------------------------------------------
    # 2. Tune ULA step size h on tuning seeds {0, 1, 2} over full T = 20,000
    # -----------------------------------------------------------------------
    h_tuning_path = RESULTS_DIR / "exp_theoph_tuning_h.json"
    if h_tuning_path.exists():
        with open(h_tuning_path) as f:
            h_tuning = json.load(f)
    else:
        h_tuning = {}

    print("[2/4] Tuning ULA step size h over T=20,000 horizon...")
    updated_h = False
    for tier in ("bateman", "mm_ode"):
        for N in THEOPH_N_GRID:
            key_h = f"{tier}_pointwise_N{N}"
            if key_h not in h_tuning:
                t_h0 = time.perf_counter()
                res_h = tune_theoph_ula_step(tier=tier, mode="pointwise", N=N, T=20000)
                h_tuning[key_h] = res_h
                updated_h = True
                print(
                    f"  {key_h:22s}: selected h = {res_h['selected_h']:.6g} "
                    f"(2^{int(round(math.log2(res_h['selected_h'])))}), "
                    f"largest_stable = {res_h['largest_stable_h']:.6g} ({time.perf_counter() - t_h0:.1f}s)"
                )
            else:
                res_h = h_tuning[key_h]
                print(
                    f"  {key_h:22s}: cached h = {res_h['selected_h']:.6g} "
                    f"(2^{int(round(math.log2(res_h['selected_h'])))})"
                )
            if updated_h:
                with open(h_tuning_path, "w") as f:
                    json.dump(h_tuning, f, indent=2)

    # -----------------------------------------------------------------------
    # 3. Run full experiment grid across Tier 1 & Tier 2, N in {2, 4, 8, 16, 32}, 6 methods
    # -----------------------------------------------------------------------
    print("[3/4] Running Theophylline main experiment grid (T = 20,000, 10 eval seeds)...")
    csv_path = RESULTS_DIR / "exp_theoph_results.csv"
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        all_rows = df_existing.to_dict("records")
        done_cells = set(
            zip(
                df_existing["tier"],
                df_existing["mode"],
                df_existing["method"],
                df_existing["N"],
                df_existing["variant"],
            )
        )
        print(f"  Loaded {len(all_rows)} existing rows ({len(done_cells)} completed cells).")
    else:
        all_rows = []
        done_cells = set()

    for tier in ("bateman", "mm_ode"):
        for N in THEOPH_N_GRID:
            h_val = float(h_tuning[f"{tier}_pointwise_N{N}"]["selected_h"])
            for method in THEOPH_METHODS:
                cell_key = (tier, "pointwise", method, int(N), "main")
                if cell_key in done_cells:
                    print(f"  [skip cached] {tier:7s} N={N:2d} {method:15s}")
                    continue
                t_c = time.perf_counter()
                rows = run_theoph_cell(
                    tier=tier,
                    method=method,
                    N=N,
                    mode="pointwise",
                    variant="main",
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_a=2.0,
                    gain_b=20.0,
                    ula_h=h_val,
                    p_J=0.2,
                    save_snapshots=True,
                )
                all_rows.extend(rows)
                done_cells.add(cell_key)
                pd.DataFrame(all_rows).to_csv(csv_path, index=False)

                f_rows = [r for r in rows if r["checkpoint"] == 20000]
                ok_rows = [r for r in f_rows if not r["failed"]]
                n_fail = sum(1 for r in f_rows if r["failed"])
                mean_V = float(np.mean([r["V"] for r in ok_rows])) if ok_rows else float("nan")
                mean_G = float(np.mean([r["G_bar"] for r in ok_rows])) if ok_rows else float("nan")
                mean_S = float(np.mean([r["S"] for r in ok_rows])) if ok_rows else float("nan")
                mean_cov = float(np.mean([r["cov_90"] for r in ok_rows])) if ok_rows else float("nan")
                mean_wall = float(np.mean([r["wall_clock_s"] for r in f_rows]))
                print(
                    f"  [main] {tier:7s} N={N:2d} {method:15s}: "
                    f"V={mean_V:.3e}, G_bar={mean_G:.3e}, S={mean_S:.3e}, "
                    f"cov90={mean_cov:.3f}, fails={n_fail}/10, wall={mean_wall:.2f}s/seed "
                    f"(total {time.perf_counter() - t_c:.1f}s)"
                )

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(csv_path, index=False)
    print(f"  -> Saved {len(df_all)} total rows to {csv_path}")

    # -----------------------------------------------------------------------
    # 4. Generate Figures and Summary Markdown
    # -----------------------------------------------------------------------
    print("[4/4] Generating Theophylline figures and summary tables...")
    generate_theoph_figures(df_all, stage0)
    write_theoph_summary(df_all, stage0, h_tuning)
    print(f"Theophylline experiment complete in {time.perf_counter() - t_start:.1f}s.")


def generate_theoph_figures(df: pd.DataFrame, stage0: Dict[str, Any]) -> None:
    """Generate small-multiple figures in `figures/theoph/` where every method's confidence
    interval is displayed in its own dedicated subfigure.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
        }
    )
    method_order = list(THEOPH_METHODS)
    method_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-", "label": "EFP (GHMC + jump)"},
        "EFP-MEADS": {"color": "#8c564b", "marker": "X", "ls": "-", "label": "EFP-MEADS"},
        "EFP-local": {"color": "#9467bd", "marker": "v", "ls": "--", "label": "EFP-local ($p_J=0$)"},
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "EFP-ULA"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-.", "label": "WGF"},
        "2026-HMC-MEADS": {"color": "#d62728", "marker": "d", "ls": ":", "label": "2026-HMC-MEADS"},
    }

    df_m = df[
        (df["mode"] == "pointwise")
        & (
            ((df["method"] != "WGF") & (df["variant"] == "main"))
            | ((df["method"] == "WGF") & (df["variant"] == "h_2m7"))
        )
    ]

    # -----------------------------------------------------------------------
    # Figure 1 (`fig_theoph_main.{pdf,png}`): 4x6 small-multiples grid (1 column per method)
    # Row 0: Tier 1 (Bateman) V(z_t) vs t (N=8, median + 25-75% CI)
    # Row 1: Tier 2 (MM-ODE)  V(z_t) vs t (N=8, median + 25-75% CI)
    # Row 2: Tier 1 (Bateman) Certificate G_bar(z_T) vs N (median + 25-75% CI)
    # Row 3: Tier 2 (MM-ODE)  Certificate G_bar(z_T) vs N (median + 25-75% CI)
    # -----------------------------------------------------------------------
    fig_main = plt.figure(figsize=(19.5, 12.2))
    gs_main = fig_main.add_gridspec(4, 6, hspace=0.42, wspace=0.26)

    for t_idx, (tier, tier_short) in enumerate([("bateman", "Bateman"), ("mm_ode", "MM-ODE")]):
        sub_t = df_m[df_m["tier"] == tier]
        sub_n8 = sub_t[sub_t["N"] == 8]
        sub_20k = sub_t[sub_t["checkpoint"] == 20000]

        # Precompute EFP median reference curves (drawn as thin gray dotted baseline in other columns)
        efp_n8 = sub_n8[(sub_n8["method"] == "EFP") & (~sub_n8["failed"])].groupby("checkpoint")["V"].median()
        efp_20k_g = sub_20k[(sub_20k["method"] == "EFP") & (~sub_20k["failed"])].groupby("N")["G_bar"].median()

        row_v = t_idx          # Rows 0 and 1: V(z_t) vs t (N=8)
        row_g = t_idx + 2      # Rows 2 and 3: G_bar(z_T) vs N (T=20k)

        for c_i, method in enumerate(method_order):
            st = method_styles[method]

            # --- Panel (row_v, c_i): V(z_t) vs t at N=8 ---
            ax_v = fig_main.add_subplot(gs_main[row_v, c_i])
            ms = sub_n8[(sub_n8["method"] == method) & (~sub_n8["failed"])]
            if method != "EFP" and not efp_n8.empty:
                ax_v.plot(
                    efp_n8.index.values,
                    efp_n8.values,
                    color="0.55",
                    ls=":",
                    lw=1.1,
                    label="EFP median ref.",
                )
            if not ms.empty:
                grp = ms.groupby("checkpoint")["V"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp.columns = ["med", "q25", "q75"]
                ckpts = grp.index.values
                ax_v.plot(
                    ckpts,
                    grp["med"],
                    color=st["color"],
                    marker=st["marker"],
                    ls=st["ls"],
                    lw=1.8,
                    ms=4.5,
                    label="Median (25–75% IQR)",
                )
                ax_v.fill_between(ckpts, grp["q25"], grp["q75"], color=st["color"], alpha=0.22)
            ax_v.set_xscale("log")
            ax_v.set_yscale("log")
            ax_v.set_ylim(2.0e-6, 3.0e-2)
            ax_v.set_xticks([1250, 2500, 5000, 10000, 20000])
            ax_v.get_xaxis().set_major_formatter(
                matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"])
            )
            ax_v.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax_v.set_title(f"{tier_short} ($N=8$): {method}")
            ax_v.set_xlabel("Outer iterations $t$")
            if c_i == 0:
                ax_v.set_ylabel(f"{tier_short}\n$V(z_t) = D_L(z_t, z^*)$")
            ax_v.grid(True, which="both", ls=":", alpha=0.4)
            if row_v == 0 and c_i in (0, 1):
                ax_v.legend(loc="upper right", fontsize=6.8, framealpha=0.9)

            # --- Panel (row_g, c_i): Certificate G_bar(z_T) vs N ---
            ax_g = fig_main.add_subplot(gs_main[row_g, c_i])
            ms_g = sub_20k[(sub_20k["method"] == method) & (~sub_20k["failed"])]
            if method != "EFP" and not efp_20k_g.empty:
                ax_g.plot(
                    efp_20k_g.index.values,
                    efp_20k_g.values,
                    color="0.55",
                    ls=":",
                    lw=1.1,
                    label="EFP median ref.",
                )
            if not ms_g.empty:
                grp_g = ms_g.groupby("N")["G_bar"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp_g.columns = ["med", "q25", "q75"]
                ns = grp_g.index.values
                ax_g.plot(
                    ns,
                    grp_g["med"],
                    color=st["color"],
                    marker=st["marker"],
                    ls=st["ls"],
                    lw=1.8,
                    ms=4.5,
                    label="Median (25–75% IQR)",
                )
                ax_g.fill_between(ns, grp_g["q25"], grp_g["q75"], color=st["color"], alpha=0.22)
            ax_g.set_xscale("log", base=2)
            ax_g.set_yscale("log")
            ax_g.set_ylim(2.0e-6, 2.0e4)
            ax_g.set_xticks(list(THEOPH_N_GRID))
            ax_g.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax_g.set_title(f"{tier_short} $\\overline{{\\mathcal{{G}}}}(z_T)$: {method}")
            ax_g.set_xlabel("Particle bank size $N$")
            if c_i == 0:
                ax_g.set_ylabel(f"{tier_short}\n$\\overline{{\\mathcal{{G}}}}(z_T) = D_L(\\mu(z_T), z_T)$")
            ax_g.grid(True, which="both", ls=":", alpha=0.4)

    fig_main.savefig(FIGURES_DIR / "fig_theoph_main.pdf", bbox_inches="tight")
    fig_main.savefig(FIGURES_DIR / "fig_theoph_main.png", bbox_inches="tight")
    plt.close(fig_main)

    # -----------------------------------------------------------------------
    # Figure 2 (`fig_theoph_coverage_and_time.{pdf,png}`): 4x6 small-multiples grid
    # Row 0: Tier 1 (Bateman) 90% Predictive Coverage cov_90 vs N (mean ± 1 SD)
    # Row 1: Tier 2 (MM-ODE)  90% Predictive Coverage cov_90 vs N (mean ± 1 SD)
    # Row 2: Tier 1 (Bateman) V(z_t) vs Wall-Clock Time (s) at N=8 (median + 25-75% CI)
    # Row 3: Tier 2 (MM-ODE)  V(z_t) vs Wall-Clock Time (s) at N=8 (median + 25-75% CI)
    # -----------------------------------------------------------------------
    fig_ct = plt.figure(figsize=(19.5, 12.2))
    gs_ct = fig_ct.add_gridspec(4, 6, hspace=0.42, wspace=0.26)

    for t_idx, (tier, tier_short) in enumerate([("bateman", "Bateman"), ("mm_ode", "MM-ODE")]):
        sub_t = df_m[df_m["tier"] == tier]
        sub_n8 = sub_t[sub_t["N"] == 8]
        sub_20k = sub_t[sub_t["checkpoint"] == 20000]
        cov_star = float(stage0[f"{tier}_pointwise"]["cov_90_star"])
        cov_temp = float(stage0[f"{tier}_pointwise"]["cov_90_temp"])

        row_cov = t_idx
        row_tm = t_idx + 2

        for c_i, method in enumerate(method_order):
            st = method_styles[method]

            # --- Panel (row_cov, c_i): cov_90 vs N (mean ± 1 SD) ---
            ax_c = fig_ct.add_subplot(gs_ct[row_cov, c_i])
            ms_c = sub_20k[(sub_20k["method"] == method) & (~sub_20k["failed"])]
            if not ms_c.empty:
                grp_c = ms_c.groupby("N")["cov_90"].agg(["mean", "std"])
                ns = grp_c.index.values
                mean_c = grp_c["mean"].values
                std_c = np.nan_to_num(grp_c["std"].values, nan=0.0)
                ax_c.plot(
                    ns,
                    mean_c,
                    color=st["color"],
                    marker=st["marker"],
                    ls=st["ls"],
                    lw=1.8,
                    ms=4.5,
                    label="Mean $\\pm 1$ SD",
                )
                ax_c.fill_between(
                    ns,
                    np.clip(mean_c - std_c, 0.0, 1.0),
                    np.clip(mean_c + std_c, 0.0, 1.0),
                    color=st["color"],
                    alpha=0.22,
                )
            ax_c.axhline(cov_star, color="k", ls="--", lw=1.2, label=f"Target $Q^*$ ({cov_star:.3f})")
            ax_c.axhline(cov_temp, color="gray", ls=":", lw=1.2, label=f"$N=1$ Temp. ({cov_temp:.3f})")
            ax_c.set_xscale("log", base=2)
            ax_c.set_xticks(list(THEOPH_N_GRID))
            ax_c.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax_c.set_ylim(0.35, 1.02)
            ax_c.set_title(f"{tier_short} `cov_90`: {method}")
            ax_c.set_xlabel("Particle bank size $N$")
            if c_i == 0:
                ax_c.set_ylabel(f"{tier_short}\n90% Pred. Coverage")
            ax_c.grid(True, which="both", ls=":", alpha=0.4)
            if row_cov == 0 and c_i == 0:
                ax_c.legend(loc="lower right", fontsize=6.6, framealpha=0.9)

            # --- Panel (row_tm, c_i): V(z_t) vs Wall-Clock Time at N=8 ---
            ax_w = fig_ct.add_subplot(gs_ct[row_tm, c_i])
            ms_w = sub_n8[(sub_n8["method"] == method) & (~sub_n8["failed"])]
            if not ms_w.empty:
                grp_v = ms_w.groupby("checkpoint")["V"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp_v.columns = ["med", "q25", "q75"]
                grp_w = ms_w.groupby("checkpoint")["wall_clock_s"].median()
                ax_w.plot(
                    grp_w.values,
                    grp_v["med"].values,
                    color=st["color"],
                    marker=st["marker"],
                    ls=st["ls"],
                    lw=1.8,
                    ms=4.5,
                    label="Median (25–75% IQR)",
                )
                ax_w.fill_between(
                    grp_w.values,
                    grp_v["q25"].values,
                    grp_v["q75"].values,
                    color=st["color"],
                    alpha=0.22,
                )
            ax_w.set_xscale("log")
            ax_w.set_yscale("log")
            ax_w.set_xlim((8.0e-3, 1.5) if tier == "bateman" else (0.5, 140.0))
            ax_w.set_ylim(2.0e-6, 3.0e-2)
            ax_w.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax_w.set_title(f"{tier_short} Time ($N=8$): {method}")
            ax_w.set_xlabel("Wall-clock time (s)")
            if c_i == 0:
                ax_w.set_ylabel(f"{tier_short}\n$V(z_t) = D_L(z_t, z^*)$")
            ax_w.grid(True, which="both", ls=":", alpha=0.4)

    fig_ct.savefig(FIGURES_DIR / "fig_theoph_coverage_and_time.pdf", bbox_inches="tight")
    fig_ct.savefig(FIGURES_DIR / "fig_theoph_coverage_and_time.png", bbox_inches="tight")
    plt.close(fig_ct)

    # -----------------------------------------------------------------------
    # Figure 3 (`fig_theoph_by_N_bateman.{pdf,png}`, `fig_theoph_by_N_mm_ode.{pdf,png}`,
    # and `fig_theoph_by_N.{pdf,png}`):
    # 6x6 grid per tier (6 rows for N in {1, 2, 4, 8, 16, 32} x 6 columns for the 6 methods)
    # Every (N, method) trajectory + confidence interval is in its own dedicated subfigure!
    # -----------------------------------------------------------------------
    n_rows_grid = len(THEOPH_N_GRID)
    for tier, tier_short in [("bateman", "Tier 1 (Bateman)"), ("mm_ode", "Tier 2 (MM-ODE)")]:
        fig_n = plt.figure(figsize=(19.5, 2.85 * n_rows_grid))
        gs_n = fig_n.add_gridspec(n_rows_grid, 6, hspace=0.42, wspace=0.25)
        sub_tier = df_m[df_m["tier"] == tier]

        for r_i, N in enumerate(THEOPH_N_GRID):
            sub_n = sub_tier[sub_tier["N"] == N]
            efp_ref = sub_n[(sub_n["method"] == "EFP") & (~sub_n["failed"])].groupby("checkpoint")["V"].median()

            for c_i, method in enumerate(method_order):
                st = method_styles[method]
                ax = fig_n.add_subplot(gs_n[r_i, c_i])
                ms = sub_n[(sub_n["method"] == method) & (~sub_n["failed"])]
                if method != "EFP" and not efp_ref.empty:
                    ax.plot(
                        efp_ref.index.values,
                        efp_ref.values,
                        color="0.55",
                        ls=":",
                        lw=1.1,
                        label="EFP median ref.",
                    )
                if not ms.empty:
                    grp = ms.groupby("checkpoint")["V"].agg(
                        ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                    )
                    grp.columns = ["med", "q25", "q75"]
                    ckpts = grp.index.values
                    ax.plot(
                        ckpts,
                        grp["med"],
                        color=st["color"],
                        marker=st["marker"],
                        ls=st["ls"],
                        lw=1.7,
                        ms=4.2,
                        label="Median (25–75% IQR)",
                    )
                    ax.fill_between(ckpts, grp["q25"], grp["q75"], color=st["color"], alpha=0.22)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_ylim(2.0e-6, 1.5)
                ax.set_xticks([1250, 2500, 5000, 10000, 20000])
                ax.get_xaxis().set_major_formatter(
                    matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"])
                )
                ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_title(f"{method} ($N={N}$)")
                if r_i == n_rows_grid - 1:
                    ax.set_xlabel("Outer iterations $t$")
                if c_i == 0:
                    ax.set_ylabel(f"$N = {N}$\n$V(z_t) = D_L(z_t, z^*)$")
                ax.grid(True, which="both", ls=":", alpha=0.4)
                if r_i == 0 and c_i in (0, 1):
                    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.9)

        fig_n.suptitle(
            f"{tier_short}: Dual Lyapunov Objective $V(z_t)$ Across Particle Bank Sizes $N \\in \\{{1,2,4,8,16,32\\}}$ (Median & 25–75% IQR Across 10 Seeds)",
            fontsize=12.0,
            y=0.925,
        )
        fig_n.savefig(FIGURES_DIR / f"fig_theoph_by_N_{tier}.pdf", bbox_inches="tight")
        fig_n.savefig(FIGURES_DIR / f"fig_theoph_by_N_{tier}.png", bbox_inches="tight")
        if tier == "bateman":
            fig_n.savefig(FIGURES_DIR / "fig_theoph_by_N.pdf", bbox_inches="tight")
            fig_n.savefig(FIGURES_DIR / "fig_theoph_by_N.png", bbox_inches="tight")
        plt.close(fig_n)


def write_theoph_summary(
    df: pd.DataFrame,
    stage0: Dict[str, Any],
    h_tuning: Dict[str, Any],
) -> None:
    """Write comprehensive Markdown report `results/exp_theoph_summary.md`."""
    lines = [
        "# Population Pharmacokinetic Inference (`Theoph`) — Experimental Summary (`mean ± sd` across 10 seeds)\n",
        "## 1. Stage 0 Pre-Check & 3D Gauss–Legendre Quadrature Reference ($240 \\times 80 \\times 80 = 1,536,000$)\n",
        "| Tier | Mode | $d$ | $\\lambda$ | $\\|z^* - \\mu(z^*)\\|_\\infty / \\|z^*\\|_\\infty$ | $J(Q^*)$ | $\\mathrm{KL}(Q^* \\parallel \\Pi)$ | $\\lambda \\rho^*$ | $w^*(A)$ ($Q^*$, $k_a > 3$) | $w_{\\mathrm{temp}}(A)$ ($N=1$) | $w_{\\mathrm{TS}}(A)$ (Two-Stage) | Peak $[1,4]\\text{ hr}$ Structural 90% Width ($Q^*$ / Two-Stage / $N=1$) | `cov_90` ($Q^*$ / Two-Stage / $N=1$) |",
        "|---|---|---:|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for k in ("bateman_pointwise", "mm_ode_pointwise"):
        if k not in stage0:
            continue
        v = stage0[k]
        lines.append(
            f"| `{v['tier']}` | `{v['mode']}` | {v['d']} | `{v['lam']:.4f}` | `{v['rel_residual']:.2e}` | "
            f"`{v['J_star']:.4f}` | `{v['kl_star_pi']:.4f}` | `{v['lam_rho_star']:.4f}` | "
            f"`{v['w_star_A']:.4f}` | `{v['w_temp_A']:.4f}` | `{v.get('w_ts_A', float('nan')):.4f}` | "
            f"`{v['struct_90_width_peak_1_4h_star']:.2f}` / `{v.get('struct_90_width_peak_1_4h_ts', float('nan')):.2f}` / `{v['struct_90_width_peak_1_4h_temp']:.2f}` mg/L | "
            f"**`{v['cov_90_star']:.4f}`** / `{v.get('cov_90_ts', float('nan')):.4f}` / `{v['cov_90_temp']:.4f}` |"
        )

    df_active = df[
        (df["mode"] == "pointwise")
        & (
            ((df["method"] != "WGF") & (df["variant"] == "main"))
            | ((df["method"] == "WGF") & (df["variant"] == "h_2m7"))
        )
        & (df["checkpoint"] == 20000)
    ]

    for sec_idx, (tier, tier_title) in enumerate([
        ("bateman", "Tier 1: Analytical 1-Compartment Bateman Model (`theoph_bateman`, $d=120$)"),
        ("mm_ode", "Tier 2: Nonlinear Michaelis–Menten RK4 ODE Model (`theoph_mm_ode`, $d=120$)"),
    ], start=2):
        lines.append(f"\n## {sec_idx}. {tier_title} — Final Checkpoint ($T = 20,000$, `mean ± sd` across 10 seeds)\n")
        lines.append(
            "> **Note on Metric Evaluation:** All reference quantities are evaluated on the converged $240 \\times 80 \\times 80$ Gauss–Legendre (GL) grid on $[\\mu_{0j}-5\\sigma_{0j}, \\mu_{0j}+5\\sigma_{0j}]$. Both EFP tilts $Q_{z_T}$ and empirical particle clouds (`WGF` with $h=2^{-7}$, `2026-HMC-MEADS`) evaluate $W_1(\\theta_j) = \\int |F_{\\mathrm{est}}(x) - F^*(x)|\\,\\mathrm{d}x$ on the same 2,000-point grid against the GL marginal CDF $F^*$, and evaluate fast-absorber mass on $A = \\{k_a > 3.0\\text{ hr}^{-1}\\}$ ($\\theta_1 > \\log 3$).\n"
        )
        lines.append(
            "| $N$ | Method | Fails | $V(z_T)$ | $\\overline{\\mathcal{G}}(z_T)$ | $\\mathcal{S}(z_T)$ | $W_1(\\theta_1)$ ($k_a$) | $W_1(\\theta_2)$ ($k_e$) | $W_1(\\theta_3)$ ($V$) | `subpop_wt_err` | `cov_90` | `evals_per_iter_part` | `wall_clock_s` (s) |"
        )
        lines.append("|---:|---|---:|---|---|---|---|---|---|---|---|---:|---:|")
        sub_t = df_active[df_active["tier"] == tier]
        for N in THEOPH_N_GRID:
            sub_n = sub_t[sub_t["N"] == N]
            for method in THEOPH_METHODS:
                sub = sub_n[sub_n["method"] == method]
                if sub.empty:
                    continue
                n_fail = int(sub["failed"].sum())
                ok = sub[~sub["failed"]]
                is_cloud = method in ("WGF", "2026-HMC-MEADS")
                if not ok.empty:
                    s_cell = "—" if is_cloud else f"`{ok['S'].mean():.3e} ± {ok['S'].std(ddof=1):.2e}`"
                    lines.append(
                        f"| {N} | `{method}` | {n_fail}/10 | "
                        f"`{ok['V'].mean():.3e} ± {ok['V'].std(ddof=1):.2e}` | "
                        f"`{ok['G_bar'].mean():.3e} ± {ok['G_bar'].std(ddof=1):.2e}` | "
                        f"{s_cell} | "
                        f"`{ok['W1_ka'].mean():.4f} ± {ok['W1_ka'].std(ddof=1):.4f}` | "
                        f"`{ok['W1_ke'].mean():.4f} ± {ok['W1_ke'].std(ddof=1):.4f}` | "
                        f"`{ok['W1_V'].mean():.4f} ± {ok['W1_V'].std(ddof=1):.4f}` | "
                        f"`{ok['subpop_wt_err'].mean():.4f} ± {ok['subpop_wt_err'].std(ddof=1):.4f}` | "
                        f"`{ok['cov_90'].mean():.4f} ± {ok['cov_90'].std(ddof=1):.4f}` | "
                        f"`{ok['evals_per_iter_part'].mean():.2f}` | "
                        f"`{ok['wall_clock_s'].mean():.2f}` |"
                    )
                else:
                    lines.append(
                        f"| {N} | `{method}` | {n_fail}/10 | FAILED | — | — | — | — | — | — | — | "
                        f"`{sub['evals_per_iter_part'].mean():.2f}` | `{sub['wall_clock_s'].mean():.2f}` |"
                    )

    lines.append("\n## 4. ULA Tuned Step Sizes $h$ (`results/exp_theoph_tuning_h.json`)\n")
    lines.append("| Tier | $N$ | Selected $h$ | $\\log_2 h$ | Largest Stable $h$ |")
    lines.append("|---|---:|---|---:|---|")
    for tier in ("bateman", "mm_ode"):
        for N in THEOPH_N_GRID:
            kh = f"{tier}_pointwise_N{N}"
            if kh in h_tuning:
                rh = h_tuning[kh]
                sh = float(rh["selected_h"])
                lines.append(
                    f"| `{tier}` | {N} | `{sh:.6g}` | `{int(round(math.log2(sh)))}` | `{float(rh['largest_stable_h']):.6g}` |"
                )

    with open(RESULTS_DIR / "exp_theoph_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
