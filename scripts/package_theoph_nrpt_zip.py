#!/usr/bin/env python3
"""Build unified final-checkpoint comparison CSV and self-contained ZIP package
for the Updated Universal PrO-EFP Fit Recipe and Theophylline NRPT-GHMC study.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
FIG_DIR = REPO / "figures" / "theoph"
REPORTS_DIR = REPO / "reports"
UNIFIED_CSV = RESULTS_DIR / "theoph_nrpt_unified_summary.csv"
OUT_ZIP = REPORTS_DIR / "pro_efp_theoph_nrpt_package.zip"


def build_unified_csv() -> None:
    df_base = pd.read_csv(RESULTS_DIR / "exp_theoph_results.csv")
    df_nrpt = pd.read_csv(RESULTS_DIR / "exp_theoph_nrpt_results.csv")

    df_b = df_base[
        (df_base["mode"] == "pointwise")
        & (
            ((df_base["method"] != "WGF") & (df_base["variant"] == "main"))
            | ((df_base["method"] == "WGF") & (df_base["variant"] == "h_2m7"))
        )
        & (df_base["checkpoint"] == 20000)
    ].copy()
    if "grad_evals" not in df_b.columns:
        df_b["grad_evals"] = df_b["evals"]

    df_n = df_nrpt[
        ((df_nrpt["method"] != "EFP-NRPT-GHMC-matched") & (df_nrpt["checkpoint"] == 20000))
        | ((df_nrpt["method"] == "EFP-NRPT-GHMC-matched") & (df_nrpt["checkpoint"] == 6000))
    ].copy()

    df_fin = pd.concat([df_b, df_n], ignore_index=True)

    rows = []
    for (tier, method, variant, N), grp in df_fin.groupby(["tier", "method", "variant", "N"], sort=True):
        ok = grp[~grp["failed"]]
        n_seeds = len(grp)
        n_fail = int(grp["failed"].sum())

        def _ms(col: str):
            if col not in ok.columns or ok[col].dropna().empty:
                return np.nan, np.nan
            v = ok[col].dropna().values
            return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

        v_m, v_sd = _ms("V")
        g_m, g_sd = _ms("G_bar")
        s_m, s_sd = _ms("S")
        w1ka_m, w1ka_sd = _ms("W1_ka")
        w1ke_m, w1ke_sd = _ms("W1_ke")
        w1v_m, w1v_sd = _ms("W1_V")
        wt_m, wt_sd = _ms("subpop_wt_err")
        cov_m, cov_sd = _ms("cov_90")
        vraw_m, _ = _ms("V_raw_final")
        acc_m, _ = _ms("acc_cold_tail")
        swmin_m, _ = _ms("min_swap_tail")
        swmean_m, _ = _ms("mean_swap_tail")
        lam_m, _ = _ms("lambda_barrier_tail")
        rt_m, _ = _ms("round_trips_tail")
        ac1_m, _ = _ms("psi_ac1_cold_tail")
        n_fl = int(grp["n_z_bar_floored"].sum()) if "n_z_bar_floored" in grp.columns and grp["n_z_bar_floored"].notna().any() else ""

        rows.append(
            {
                "tier": tier,
                "method": method,
                "variant": variant,
                "N": int(N),
                "T": int(grp["checkpoint"].iloc[0]),
                "n_seeds": n_seeds,
                "n_failed": n_fail,
                "grad_evals_per_N": float(grp["grad_evals"].mean()) / float(N),
                "wall_clock_s_per_seed": float(grp["wall_clock_s"].mean()),
                "V_mean": v_m,
                "V_sd": v_sd,
                "V_raw_final_mean": vraw_m,
                "G_bar_mean": g_m,
                "G_bar_sd": g_sd,
                "S_mean": s_m,
                "S_sd": s_sd,
                "W1_ka_mean": w1ka_m,
                "W1_ka_sd": w1ka_sd,
                "W1_ke_mean": w1ke_m,
                "W1_V_mean": w1v_m,
                "subpop_wt_err_mean": wt_m,
                "subpop_wt_err_sd": wt_sd,
                "cov_90_mean": cov_m,
                "cov_90_sd": cov_sd,
                "acc_cold_tail_mean": acc_m,
                "min_swap_tail_mean": swmin_m,
                "mean_swap_tail_mean": swmean_m,
                "lambda_barrier_mean": lam_m,
                "round_trips_tail_per_ladder": rt_m / float(N) if np.isfinite(rt_m) else np.nan,
                "psi_ac1_cold_tail_mean": ac1_m,
                "n_z_bar_floored_total": n_fl,
            }
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(UNIFIED_CSV, index=False)
    print(f"Wrote {len(df_out)} summary rows to {UNIFIED_CSV}")


def build_zip() -> None:
    prefix = "pro_efp_theoph_nrpt_package"

    # Reports with portable relative figure paths inside the zip archive
    portable_reports = [
        ("pro_efp_updated_fit_recipe.md", "../figures/theoph/", "figures/"),
        ("theoph_nrpt_ghmc_comparison.md", "../figures/theoph/", "figures/"),
    ]
    extra_reports = [
        "pro_efp_algorithm_specification.md",
        "rollcall_tuning_and_weight_schedule.md",
    ]

    fig_stems = [
        "fig_theoph_nrpt_vs_ghmc",
        "fig_theoph_nrpt_compute_frontier",
        "fig_theoph_nrpt_diagnostics_and_loso",
    ]

    result_files = [
        (UNIFIED_CSV, "results/theoph_nrpt_unified_summary.csv"),
        (RESULTS_DIR / "exp_theoph_nrpt_results.csv", "results/exp_theoph_nrpt_results.csv"),
        (RESULTS_DIR / "theoph_nrpt_summary.json", "results/theoph_nrpt_summary.json"),
        (RESULTS_DIR / "theoph_nrpt_loso_results.csv", "results/theoph_nrpt_loso_results.csv"),
        (RESULTS_DIR / "theoph_nrpt_loso_summary.json", "results/theoph_nrpt_loso_summary.json"),
        # Baseline reference files for complete reproducibility of comparisons
        (RESULTS_DIR / "exp_theoph_results.csv", "results/exp_theoph_results.csv"),
        (RESULTS_DIR / "theoph_loso_results.csv", "results/theoph_loso_results.csv"),
        (RESULTS_DIR / "theoph_loso_summary.json", "results/theoph_loso_summary.json"),
        (RESULTS_DIR / "theoph_stage0_precheck.json", "results/theoph_stage0_precheck.json"),
    ]

    code_files = [
        (REPO / "src/pro_efp/theoph_pt_efp.py", "code/src/pro_efp/theoph_pt_efp.py"),
        (REPO / "scripts/run_theoph_nrpt_comparison.py", "code/scripts/run_theoph_nrpt_comparison.py"),
        (REPO / "scripts/generate_theoph_nrpt_figures_and_report.py", "code/scripts/generate_theoph_nrpt_figures_and_report.py"),
        (REPO / "tests/test_theoph_pt_efp.py", "code/tests/test_theoph_pt_efp.py"),
    ]

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname, old_pref, new_pref in portable_reports:
            src = REPORTS_DIR / fname
            assert src.exists(), f"Missing report: {src}"
            txt = src.read_text(encoding="utf-8").replace(old_pref, new_pref)
            zf.writestr(f"{prefix}/{fname}", txt)

        for fname in extra_reports:
            src = REPORTS_DIR / fname
            if src.exists():
                zf.write(src, f"{prefix}/{fname}")

        for stem in fig_stems:
            for ext in ("png", "pdf"):
                src = FIG_DIR / f"{stem}.{ext}"
                assert src.exists(), f"Missing figure: {src}"
                zf.write(src, f"{prefix}/figures/{src.name}")

        for src, rel in result_files + code_files:
            assert src.exists(), f"Missing file: {src}"
            zf.write(src, f"{prefix}/{rel}")

    # Integrity verification
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in zip: {bad}"
        infos = zf.infolist()
        total_mb = OUT_ZIP.stat().st_size / 1e6
        print(f"Created & verified {OUT_ZIP} ({total_mb:.2f} MB, {len(infos)} files):")
        for info in infos:
            print(f"  {info.filename:76s} {info.file_size:9d} B")


if __name__ == "__main__":
    build_unified_csv()
    build_zip()
