#!/usr/bin/env python3
"""Generate all Follow-Up v2 publication deliverables under `results/followup_v2/`:
  1. `results_summary.csv` & `results_summary.md`
  2. `fig1_cleaned_data_and_skies.{pdf,png}` (300 DPI)
  3. `fig2_convergence_and_calibration.{pdf,png}` (300 DPI)
  4. `fig3_pit_and_synthetic_controls.{pdf,png}` (300 DPI)
  5. `diagnostics_report.md`

Strictly enforces §8.2 terminology, unit (`fraction of total flux`), and citation hygiene.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pro_efp.config  # noqa: F401
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from pro_efp.sgra.data import (
    DEFAULT_CONTIGUOUS_TEST_SCANS,
    make_followup_v2_data_config,
    preprocess_sgra_097_lo_hops,
)
from pro_efp.sgra.kernels import KERNEL_COST_PER_PARTICLE_STEP
from pro_efp.sgra.metrics_v2 import (
    align_sky_images_to_center,
    compute_aligned_sky_diagnostics,
    compute_hdr90_amplitudes,
)
from pro_efp.sgra.model import SgrAResolveModel
from pro_efp.sgra.var_model import eval_m3_sigma_and_kappa_from_z

RESULTS_DIR = REPO_ROOT / "results" / "followup_v2"
SEEDS_CORE = (0, 1, 2)

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "M1": "#444444",
    "M1-temp": "#888888",
    "M2-pCN": "#0b4f8a",
    "M2-SGHMC": "#6a3d9a",
    "M2-pHMC": "#008080",
    "M2-MFLD": "#d95f02",
    "M2-Restart": "#cb181d",
    "M3": "#238b45",
    "M3-fixed": "#74c476",
}


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(val: Any) -> float:
    if val is None or val == "" or val == "NaN":
        return float("nan")
    if val == "Inf":
        return float("inf")
    if val == "-Inf":
        return float("-inf")
    return float(val)


def _mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.array([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def _fmt_ms(mean: float, sd: float, digits: int = 4, n_seeds: int = 3) -> str:
    if not math.isfinite(mean):
        return "—"
    if n_seeds <= 1 or not math.isfinite(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _fmt_sci(mean: float, sd: float, n_seeds: int = 3) -> str:
    if not math.isfinite(mean):
        return "—"
    if abs(mean) >= 0.01 and abs(mean) < 100.0:
        return _fmt_ms(mean, sd, digits=4, n_seeds=n_seeds)
    if n_seeds <= 1 or not math.isfinite(sd):
        return f"{mean:.2e}"
    return f"{mean:.2e} ± {sd:.2e}"


# ---------------------------------------------------------------------------
# Aggregate All Metrics into Structured Rows
# ---------------------------------------------------------------------------


METRIC_KEYS = [
    "test_nll",
    "test_nll_amp",
    "test_nll_cp",
    "test_amp_crps",
    "hdr90_cov_amp",
    "hdr90_width_amp",
    "hdr90_multimodal_amp",
    "hdr90_cov_cp",
    "hdr90_width_cp_deg",
    "hdr90_multimodal_cp",
    "hdr90_cov_comb",
    "hdr90_multimodal_comb",
    "cov90_central_amp",
    "cov90_central_cp",
    "cov90_central_comb",
    "pred_chi2_amp",
    "pred_chi2_cp",
    "pred_chi2_comb",
]

SUMMARY_CSV_COLS = [
    "experiment",
    "method_id",
    "display_name",
    "n_seeds",
    "eval_source",
    *[f"{k}_mean" for k in METRIC_KEYS],
    *[f"{k}_sd" for k in METRIC_KEYS],
    "excess_test_nll_mean",
    "excess_test_nll_amp_mean",
    "excess_test_nll_cp_mean",
    "gap_debiased_mean",
    "gap_debiased_sd",
    "gap_u_quad_mean",
    "gap_u_quad_sd",
    "primal_obj_mean",
    "dual_obj_mean",
    "bank_test_nll_mean",
    "diverged_seeds",
]


def _aggregate_seed_dicts(
    experiment: str,
    method_id: str,
    display_name: str,
    eval_source: str,
    seed_preds: List[Dict[str, Any]],
    nrpt_eps: Optional[List[Dict[str, Any]]] = None,
    oracle: Optional[Dict[str, float]] = None,
    bank_nlls: Optional[List[float]] = None,
    diverged_seeds: int = 0,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "experiment": experiment,
        "method_id": method_id,
        "display_name": display_name,
        "n_seeds": len(seed_preds),
        "eval_source": eval_source,
        "diverged_seeds": int(diverged_seeds),
    }
    for k in METRIC_KEYS:
        m, s = _mean_sd([_safe_float(d.get(k)) for d in seed_preds])
        row[f"{k}_mean"] = m
        row[f"{k}_sd"] = s

    if oracle is not None and math.isfinite(row["test_nll_mean"]):
        row["excess_test_nll_mean"] = row["test_nll_mean"] - float(oracle["oracle_test_nll"])
        row["excess_test_nll_amp_mean"] = row["test_nll_amp_mean"] - float(oracle["oracle_test_nll_amp"])
        row["excess_test_nll_cp_mean"] = row["test_nll_cp_mean"] - float(oracle["oracle_test_nll_cp"])
    else:
        row["excess_test_nll_mean"] = float("nan")
        row["excess_test_nll_amp_mean"] = float("nan")
        row["excess_test_nll_cp_mean"] = float("nan")

    if nrpt_eps:
        gd_m, gd_s = _mean_sd([_safe_float(x.get("gap_debiased")) for x in nrpt_eps])
        gq_m, gq_s = _mean_sd([_safe_float(x.get("gap_u_quad")) for x in nrpt_eps])
        po_m, _ = _mean_sd([_safe_float(x.get("primal_obj")) for x in nrpt_eps])
        do_m, _ = _mean_sd([_safe_float(x.get("dual_obj")) for x in nrpt_eps])
        row["gap_debiased_mean"] = gd_m
        row["gap_debiased_sd"] = gd_s
        row["gap_u_quad_mean"] = gq_m
        row["gap_u_quad_sd"] = gq_s
        row["primal_obj_mean"] = po_m
        row["dual_obj_mean"] = do_m
    else:
        for col in ("gap_debiased_mean", "gap_debiased_sd", "gap_u_quad_mean", "gap_u_quad_sd", "primal_obj_mean", "dual_obj_mean"):
            row[col] = float("nan")

    if bank_nlls:
        row["bank_test_nll_mean"], _ = _mean_sd(bank_nlls)
    else:
        row["bank_test_nll_mean"] = float("nan")
    return row


def collect_all_summary_rows() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}

    # 1. Core Split-Interleaved (B_std)
    core_dir = RESULTS_DIR / "core_interleaved"
    core_manifest = load_json(core_dir / "core_manifest.json")
    mfld_winner = str(core_manifest["mfld_winner"])
    nrpt_dir = core_dir / "nrpt_audits"
    extra["mfld_winner"] = mfld_winner

    for mid, dname in (
        ("M1", "Original-Bayes"),
        ("M1-temp", "Matched-Bayes"),
        ("M3", "Bayes-VarFitted"),
        ("M3-fixed", "Bayes-VarFixed"),
    ):
        preds = [load_json(core_dir / mid / f"seed_{s}" / "summary.json") for s in SEEDS_CORE if (core_dir / mid / f"seed_{s}" / "summary.json").exists()]
        rows.append(_aggregate_seed_dicts("Split-Interleaved (B_std)", mid, dname, "NRPT-8", preds))

    pt4_vs_nrpt_checks: List[Dict[str, Any]] = []
    for mid, dname in (
        ("M2-pCN", "EFP-pCN-r4"),
        ("M2-SGHMC", "EFP-SGHMC-c256"),
        ("M2-pHMC", "EFP-pHMC-r1"),
        (mfld_winner, f"MFLD ({mfld_winner})"),
    ):
        if not (core_dir / mid).exists():
            continue
        nrpt_eps, nrpt_preds, pt4_preds, bank_nlls = [], [], [], []
        div_cnt = 0
        for s in SEEDS_CORE:
            m_path = core_dir / mid / f"seed_{s}" / "run_meta.json"
            if m_path.exists() and load_json(m_path).get("diverged", False):
                div_cnt += 1
            ep_path = nrpt_dir / f"{mid}_s{s}_t100000_full.json"
            pt4_path = core_dir / mid / f"seed_{s}" / "pt4_eval" / "pt4_t100000.json"
            if ep_path.exists():
                ep = load_json(ep_path)
                nrpt_eps.append(ep)
                if "nrpt_predictive_metrics" in ep:
                    nrpt_preds.append(ep["nrpt_predictive_metrics"])
            if pt4_path.exists():
                p4 = load_json(pt4_path)
                if not p4.get("skipped", False):
                    pt4_preds.append(p4)
                    bn = _safe_float(p4.get("bank_metrics", {}).get("test_nll"))
                    if math.isfinite(bn):
                        bank_nlls.append(bn)
                    if ep_path.exists() and "nrpt_predictive_metrics" in load_json(ep_path):
                        ep_d = load_json(ep_path)["nrpt_predictive_metrics"]
                        pt4_vs_nrpt_checks.append(
                            {
                                "method_id": mid,
                                "seed": s,
                                "nrpt32_test_nll": ep_d["test_nll"],
                                "pt4_test_nll": p4["test_nll"],
                                "bank_test_nll": bn,
                                "abs_diff_pt4_nrpt32": abs(p4["test_nll"] - ep_d["test_nll"]),
                            }
                        )
        use_preds = nrpt_preds if nrpt_preds else pt4_preds
        src = "NRPT-32" if nrpt_preds else "PT-4"
        rows.append(
            _aggregate_seed_dicts(
                "Split-Interleaved (B_std)",
                mid if mid != mfld_winner else "M2-MFLD",
                dname,
                src,
                use_preds,
                nrpt_eps=nrpt_eps,
                bank_nlls=bank_nlls,
                diverged_seeds=div_cnt,
            )
        )
    extra["pt4_vs_nrpt_checks"] = pt4_vs_nrpt_checks

    # M2-Restart (Seed 0)
    r_meta_path = core_dir / "M2-Restart" / "seed_0" / "run_meta.json"
    if r_meta_path.exists():
        rm = load_json(r_meta_path)
        r_pt4 = core_dir / "M2-Restart" / "seed_0" / "pt4_eval" / "pt4_t100000.json"
        r_preds = [load_json(r_pt4)] if (r_pt4.exists() and not load_json(r_pt4).get("skipped")) else []
        r_nrpt_files = sorted(nrpt_dir.glob("M2-Restart_s0_t*.json"))
        r_eps = [load_json(r_nrpt_files[-1])] if r_nrpt_files else []
        rows.append(
            _aggregate_seed_dicts(
                "Split-Interleaved (B_std)",
                "M2-Restart",
                "Restarted-EFP",
                "PT-4" if r_preds else "Diverged",
                r_preds,
                nrpt_eps=r_eps,
                diverged_seeds=1 if rm.get("diverged", False) else 0,
            )
        )

    # 2. Split-Contiguous (B_std)
    cont_dir = RESULTS_DIR / "split_contiguous"
    if cont_dir.exists():
        for mid, dname in (
            ("M1", "Original-Bayes"),
            ("M1-temp", "Matched-Bayes"),
            ("M3", "Bayes-VarFitted"),
            ("M3-fixed", "Bayes-VarFixed"),
        ):
            preds = [load_json(cont_dir / mid / f"seed_{s}" / "summary.json") for s in SEEDS_CORE if (cont_dir / mid / f"seed_{s}" / "summary.json").exists()]
            if preds:
                rows.append(_aggregate_seed_dicts("Split-Contiguous (B_std)", mid, dname, "NRPT-8", preds))
        pcn_preds, pcn_bn = [], []
        for s in SEEDS_CORE:
            pp = cont_dir / "M2-pCN" / f"seed_{s}" / "pt4_eval" / "pt4_t100000.json"
            if pp.exists() and not load_json(pp).get("skipped"):
                d = load_json(pp)
                pcn_preds.append(d)
                pcn_bn.append(_safe_float(d.get("bank_metrics", {}).get("test_nll")))
        if pcn_preds:
            rows.append(_aggregate_seed_dicts("Split-Contiguous (B_std)", "M2-pCN", "EFP-pCN-r4", "PT-4", pcn_preds, bank_nlls=pcn_bn))

    # 3. Synthetic Controls (S0, S1a, S1b)
    syn_root = RESULTS_DIR / "synthetics"
    if (syn_root / "synthetics_setup.json").exists():
        syn_setup = load_json(syn_root / "synthetics_setup.json")
        extra["synthetics_setup"] = syn_setup
        for ctrl_id in ("S0", "S1a", "S1b"):
            cdir = syn_root / ctrl_id
            oracle = syn_setup[ctrl_id]
            for mid, dname in (("M1", "Original-Bayes"), ("M1-temp", "Matched-Bayes"), ("M3", "Bayes-VarFitted")):
                preds = [load_json(cdir / mid / f"seed_{s}" / "summary.json") for s in SEEDS_CORE if (cdir / mid / f"seed_{s}" / "summary.json").exists()]
                if preds:
                    rows.append(_aggregate_seed_dicts(f"Synthetic-{ctrl_id}", mid, dname, "NRPT-8", preds, oracle=oracle))
            pcn_preds, pcn_bn = [], []
            for s in SEEDS_CORE:
                pp = cdir / "M2-pCN" / f"seed_{s}" / "pt4_eval" / "pt4_t100000.json"
                if pp.exists() and not load_json(pp).get("skipped"):
                    d = load_json(pp)
                    pcn_preds.append(d)
                    pcn_bn.append(_safe_float(d.get("bank_metrics", {}).get("test_nll")))
            if pcn_preds:
                rows.append(_aggregate_seed_dicts(f"Synthetic-{ctrl_id}", "M2-pCN", "EFP-pCN-r4", "PT-4", pcn_preds, oracle=oracle, bank_nlls=pcn_bn))

    # 4. Sensitivity Sweeps (Seed 0)
    sw_root = RESULTS_DIR / "sweeps"
    if sw_root.exists():
        for l_tag, lbl in (("lam_sqrt_n", "Sweep-Lambda (sqrt(n)=19.54)"), ("lam_0p5_n", "Sweep-Lambda (0.5*n=191.0)")):
            pp = sw_root / "lambda" / l_tag / "M2-pCN" / "seed_0" / "pt4_eval" / "pt4_t100000.json"
            if pp.exists() and not load_json(pp).get("skipped"):
                d = load_json(pp)
                rows.append(
                    _aggregate_seed_dicts(lbl, "M2-pCN", "EFP-pCN-r4", "PT-4", [d], bank_nlls=[_safe_float(d.get("bank_metrics", {}).get("test_nll"))])
                )
        for bname in ("B_high", "B_lm_gain"):
            bdir = sw_root / "syserr" / bname
            exp_lbl = f"Sweep-SysErr ({bname})"
            for mid, dname in (("M1", "Original-Bayes"), ("M3", "Bayes-VarFitted")):
                sp = bdir / mid / "seed_0" / "summary.json"
                if sp.exists():
                    rows.append(_aggregate_seed_dicts(exp_lbl, mid, dname, "NRPT-8", [load_json(sp)]))
            pp = bdir / "M2-pCN" / "seed_0" / "pt4_eval" / "pt4_t100000.json"
            if pp.exists() and not load_json(pp).get("skipped"):
                d = load_json(pp)
                rows.append(
                    _aggregate_seed_dicts(exp_lbl, "M2-pCN", "EFP-pCN-r4", "PT-4", [d], bank_nlls=[_safe_float(d.get("bank_metrics", {}).get("test_nll"))])
                )

    return rows, extra


def write_summary_csv_and_md(rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> None:
    csv_path = RESULTS_DIR / "results_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in SUMMARY_CSV_COLS})

    md_lines = [
        "# Follow-Up v2 Complete Results Summary: PrO Posteriors on Cleaned EHT Sgr A*",
        "",
        "All amplitudes and CRPS/HDR widths are reported in dimensionless **fraction of total flux** ($F_{\\text{tot}} \\equiv 1$). Closure-phase HDR widths are in **degrees**.",
        "",
    ]
    # Group by experiment
    experiments_order: List[str] = []
    for r in rows:
        if r["experiment"] not in experiments_order:
            experiments_order.append(r["experiment"])

    for exp in experiments_order:
        sub = [r for r in rows if r["experiment"] == exp]
        md_lines.append(f"## {exp}")
        md_lines.append("")
        has_gap = any(math.isfinite(r["gap_debiased_mean"]) for r in sub)
        has_oracle = any(math.isfinite(r["excess_test_nll_mean"]) for r in sub)

        if has_oracle:
            ctrl = exp.split("-", 1)[1]
            ora = extra["synthetics_setup"][ctrl]
            md_lines.append(
                f"*Exact Oracle Test NLL:* Combined = `{ora['oracle_test_nll']:.4f}`, "
                f"Amplitudes = `{ora['oracle_test_nll_amp']:.4f}`, Closure Phases = `{ora['oracle_test_nll_cp']:.4f}` nats/datum."
            )
            md_lines.append("")

        hdr = (
            "| Method | Seeds | NLL Comb | NLL Amp | NLL CP | Amp CRPS | "
            "HDR90 Cov (C/A/CP) | HDR90 Width (A / CP°) | HDR Multimod (A/CP) | "
            "Central90 (A/C) | χ²_pred (A/C)"
        )
        sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---:"
        if has_oracle:
            hdr += " | ΔNLL vs Oracle (C/A/CP)"
            sep += " | :---:"
        if has_gap:
            hdr += " | G_deb | G_U-quad"
            sep += " | :---: | :---:"
        hdr += " |"
        sep += " |"
        md_lines.extend([hdr, sep])

        for r in sub:
            ns = int(r["n_seeds"])
            nll_c = _fmt_ms(r["test_nll_mean"], r["test_nll_sd"], 4, ns)
            nll_a = _fmt_ms(r["test_nll_amp_mean"], r["test_nll_amp_sd"], 4, ns)
            nll_p = _fmt_ms(r["test_nll_cp_mean"], r["test_nll_cp_sd"], 4, ns)
            crps = _fmt_ms(r["test_amp_crps_mean"], r["test_amp_crps_sd"], 5, ns)
            hdr_cov = f"{r['hdr90_cov_comb_mean']:.3f} / {r['hdr90_cov_amp_mean']:.3f} / {r['hdr90_cov_cp_mean']:.3f}" if math.isfinite(r["hdr90_cov_comb_mean"]) else "—"
            hdr_w = f"{r['hdr90_width_amp_mean']:.4f} / {r['hdr90_width_cp_deg_mean']:.1f}°" if math.isfinite(r["hdr90_width_amp_mean"]) else "—"
            hdr_m = f"{r['hdr90_multimodal_amp_mean']:.3f} / {r['hdr90_multimodal_cp_mean']:.3f}" if math.isfinite(r["hdr90_multimodal_amp_mean"]) else "—"
            cent = f"{r['cov90_central_amp_mean']:.3f} / {r['cov90_central_comb_mean']:.3f}" if math.isfinite(r["cov90_central_amp_mean"]) else "—"
            chi2 = f"{r['pred_chi2_amp_mean']:.2f} / {r['pred_chi2_comb_mean']:.2f}" if math.isfinite(r["pred_chi2_amp_mean"]) else "—"
            line = f"| `{r['method_id']}` ({r['display_name']}) | {ns} | {nll_c} | {nll_a} | {nll_p} | {crps} | {hdr_cov} | {hdr_w} | {hdr_m} | {cent} | {chi2}"
            if has_oracle:
                dn = f"{r['excess_test_nll_mean']:+.4f} / {r['excess_test_nll_amp_mean']:+.4f} / {r['excess_test_nll_cp_mean']:+.4f}" if math.isfinite(r["excess_test_nll_mean"]) else "—"
                line += f" | {dn}"
            if has_gap:
                gd = _fmt_sci(r["gap_debiased_mean"], r["gap_debiased_sd"], ns)
                gq = _fmt_sci(r["gap_u_quad_mean"], r["gap_u_quad_sd"], ns)
                line += f" | {gd} | {gq}"
            line += " |"
            md_lines.append(line)
        md_lines.append("")

    (RESULTS_DIR / "results_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 1: Cleaned Data, Predictive Fits & Translation-Aligned Skies
# ---------------------------------------------------------------------------


def make_fig1_cleaned_data_and_skies() -> None:
    core_dir = RESULTS_DIR / "core_interleaved"
    ds = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    model = SgrAResolveModel(ds, lam=0.25 * float(ds.n_train), unit_flux=True)

    # Load Seed 0 posterior draws for M1, M2-pCN (NRPT-32), M3
    m1_d = np.load(core_dir / "M1" / "seed_0" / "draws.npz")
    m3_d = np.load(core_dir / "M3" / "seed_0" / "draws.npz")
    pcn_nrpt = np.load(core_dir / "nrpt_audits" / "M2-pCN_s0_t100000_full.npz")

    th_m1 = m1_d["theta_draws"]
    th_m2 = pcn_nrpt["thinned_theta_draws"]
    th_m3 = m3_d["theta_draws"]
    zp_m3 = m3_d["zphi_draws"]

    # Compute test predictive observables for M1, M2-pCN, M3
    def _pred_amp_cp(thetas: np.ndarray, zphis: Optional[np.ndarray] = None):
        sub = thetas[:512]
        ma, mc = model.observables_batch(jnp.asarray(sub, dtype=jnp.float64), split="test")
        ma_np = np.asarray(ma, dtype=np.float64)
        mc_np = np.asarray(mc, dtype=np.float64)
        if zphis is not None:
            sg, kp = eval_m3_sigma_and_kappa_from_z(model, jnp.asarray(zphis[:512]), split="test")
            sg_np, kp_np = np.asarray(sg), np.asarray(kp)
        else:
            sg_np = np.broadcast_to(ds.test_amp_sigma[None, :], ma_np.shape)
            kp_np = np.broadcast_to(ds.test_cp_kappa[None, :], mc_np.shape)
        rng = np.random.default_rng(123)
        y_sim = (ma_np[None, :, :] + rng.standard_normal((4, *ma_np.shape)) * sg_np[None, :, :]).reshape(-1, ma_np.shape[1])
        q05, q50, q95 = np.quantile(y_sim, [0.05, 0.50, 0.95], axis=0)
        c_m = np.mean(np.cos(mc_np), axis=0)
        s_m = np.mean(np.sin(mc_np), axis=0)
        psi_bar = np.arctan2(s_m, c_m)
        return q05, q50, q95, psi_bar

    m1_q05, m1_q50, m1_q95, m1_cp = _pred_amp_cp(th_m1)
    m2_q05, m2_q50, m2_q95, m2_cp = _pred_amp_cp(th_m2)
    m3_q05, m3_q50, m3_q95, m3_cp = _pred_amp_cp(th_m3, zp_m3)

    fig = plt.figure(figsize=(16.0, 9.8))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.15, 1.0, 1.0], hspace=0.40, wspace=0.42)

    # Panel A: Cleaned (u, v) coverage (train vs held-out test)
    ax_uv = fig.add_subplot(gs[0, 0])
    uv_tr = ds.uv_uniq_train[ds.train_amp_uv_idx] / 1e9
    uv_te = ds.uv_uniq_test[ds.test_amp_uv_idx] / 1e9
    ax_uv.scatter(uv_tr[:, 0], uv_tr[:, 1], s=8, alpha=0.65, color="#377eb8", label="Train amps (305)")
    ax_uv.scatter(-uv_tr[:, 0], -uv_tr[:, 1], s=8, alpha=0.35, color="#377eb8")
    ax_uv.scatter(uv_te[:, 0], uv_te[:, 1], s=14, alpha=0.90, color="#e41a1c", marker="x", label="Test amps (58)")
    ax_uv.scatter(-uv_te[:, 0], -uv_te[:, 1], s=14, alpha=0.50, color="#e41a1c", marker="x")
    ax_uv.set_aspect("equal")
    ax_uv.set_xlim(-9.5, 9.5)
    ax_uv.set_ylim(-9.5, 9.5)
    ax_uv.set_xlabel(r"$u\;(\mathrm{G}\lambda)$")
    ax_uv.set_ylabel(r"$v\;(\mathrm{G}\lambda)$")
    ax_uv.set_title("(a) Cleaned $(u,v)$ Coverage")
    ax_uv.legend(loc="lower right", frameon=True)
    ax_uv.grid(True, alpha=0.25)

    # Panel B: Radial visibility amplitude fit + 90% predictive bands (M1, M2-pCN, M3)
    ax_amp = fig.add_subplot(gs[0, 1:3])
    u_te = ds.test_amp_uvdist_gl
    order = np.argsort(u_te)
    u_s = u_te[order]
    ax_amp.fill_between(u_s, m1_q05[order], m1_q95[order], color=COLORS["M1"], alpha=0.22, label="M1 (Original-Bayes) 90% pred.")
    ax_amp.fill_between(u_s, m3_q05[order], m3_q95[order], color=COLORS["M3"], alpha=0.22, label="M3 (Bayes-VarFitted) 90% pred.")
    ax_amp.fill_between(u_s, m2_q05[order], m2_q95[order], color=COLORS["M2-pCN"], alpha=0.28, label="M2-pCN (PrO) 90% pred.")
    ax_amp.plot(u_s, m2_q50[order], color=COLORS["M2-pCN"], lw=1.4)
    ax_amp.errorbar(
        u_te, ds.test_amp_obs, yerr=ds.test_amp_sigma, fmt="o", ms=3.5, color="#111111",
        ecolor="#555555", elinewidth=0.9, capsize=1.5, label="Held-out data (B_std)", zorder=5,
    )
    ax_amp.set_xlabel(r"Baseline length $|u|\;(\mathrm{G}\lambda)$")
    ax_amp.set_ylabel("Visibility amplitude (fraction of total flux)")
    ax_amp.set_title("(b) Held-Out Radial Visibility Amplitudes & 90% Predictive Bands")
    ax_amp.set_ylim(-0.02, 0.32)
    ax_amp.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)
    ax_amp.grid(True, alpha=0.25)

    # Panel C: Held-out closure-phase scan series
    ax_cp = fig.add_subplot(gs[0, 3])
    idx_cp = np.arange(len(ds.test_cp_psi))
    ax_cp.errorbar(
        idx_cp, np.rad2deg(ds.test_cp_psi), yerr=np.rad2deg(ds.test_cp_sigma),
        fmt="o", ms=3.5, color="#111111", elinewidth=0.9, capsize=1.5, label="Held-out CP",
    )
    ax_cp.scatter(idx_cp, np.rad2deg(m1_cp), s=18, marker="s", color=COLORS["M1"], alpha=0.8, label="M1 mean")
    ax_cp.scatter(idx_cp, np.rad2deg(m2_cp), s=20, marker="^", color=COLORS["M2-pCN"], alpha=0.85, label="M2-pCN mean")
    ax_cp.scatter(idx_cp, np.rad2deg(m3_cp), s=18, marker="D", color=COLORS["M3"], alpha=0.8, label="M3 mean")
    ax_cp.set_xlabel("Held-out closure triangle index")
    ax_cp.set_ylabel("Closure phase (deg)")
    ax_cp.set_ylim(-195, 195)
    ax_cp.set_title("(c) Held-Out Closure Phases")
    ax_cp.legend(loc="best", frameon=True, fontsize=7.2)
    ax_cp.grid(True, alpha=0.25)

    # Rows 2 & 3: Translation-aligned posterior mean + 3 representative draws for M1, M2-pCN, M3
    sky_rows = [
        ("M1 (Original-Bayes)", th_m1, m1_d["mean_img_aligned"], 1),
        ("M2-pCN (PrO)", th_m2, pcn_nrpt["mean_img_aligned"], 2),
    ]
    # Actually let's put 3 columns = M1, M2-pCN, M3 aligned means on row 1, and representative draws on row 2!
    # Re-layout cleanly using gs[1, :] and gs[2, :]:
    # Row 1 (4 panels): Aligned Mean for M1, M2-pCN, M3 + Radial Profile comparison
    # Row 2 (4 panels): 2 representative draws from M2-pCN (compact vs. extended) + 1 from M1 + 1 from M3
    imgs_m1_raw = np.asarray(model.sky_images_batch(jnp.asarray(th_m1[:256])))
    imgs_m2_raw = np.asarray(model.sky_images_batch(jnp.asarray(th_m2[:256])))
    imgs_m3_raw = np.asarray(model.sky_images_batch(jnp.asarray(th_m3[:256])))
    imgs_m1_al, _ = align_sky_images_to_center(model, imgs_m1_raw)
    imgs_m2_al, _ = align_sky_images_to_center(model, imgs_m2_raw)
    imgs_m3_al, _ = align_sky_images_to_center(model, imgs_m3_raw)

    extent = [60.0, -60.0, -60.0, 60.0]  # East left (+alpha), North up (+beta)
    vmax_mean = float(
        max(
            np.max(m1_d["mean_img_aligned"]),
            np.max(pcn_nrpt["mean_img_aligned"]),
            np.max(m3_d["mean_img_aligned"]),
        )
    )

    mean_panels = [
        ("(d) M1 Aligned Mean", m1_d["mean_img_aligned"]),
        ("(e) M2-pCN (PrO) Aligned Mean", pcn_nrpt["mean_img_aligned"]),
        ("(f) M3 (VarFitted) Aligned Mean", m3_d["mean_img_aligned"]),
    ]
    for col_i, (title, img) in enumerate(mean_panels):
        ax = fig.add_subplot(gs[1, col_i])
        im = ax.imshow(img.T, origin="lower", extent=extent, cmap="afmhot", vmin=0.0, vmax=vmax_mean)
        ax.set_title(title)
        ax.set_xlabel(r"$\Delta\alpha\;(\mu\mathrm{as})$")
        if col_i == 0:
            ax.set_ylabel(r"$\Delta\beta\;(\mu\mathrm{as})$")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("frac. flux / px", fontsize=7.5)

    # Panel (g): Per-draw ring diameter distributions (M1, M2-pCN, M3) vs EHT 51.8 +/- 2.3 uas
    ax_dr = fig.add_subplot(gs[1, 3])
    ax_dr.axvspan(51.8 - 2.3, 51.8 + 2.3, color="#cccccc", alpha=0.5, label="EHT 51.8±2.3 μas")
    ax_dr.axvline(51.8, color="#333333", ls="--", lw=1.0)
    for lbl, arr, col in [
        ("M1", m1_d["d_ring_per_draw"], COLORS["M1"]),
        ("M2-pCN", pcn_nrpt["d_ring_per_draw"], COLORS["M2-pCN"]),
        ("M3", m3_d["d_ring_per_draw"], COLORS["M3"]),
    ]:
        ax_dr.hist(arr, bins=22, range=(15, 85), density=True, histtype="step", lw=1.7, color=col, label=lbl)
    ax_dr.set_xlabel(r"Per-draw ring diameter $d_{\mathrm{ring}}\;(\mu\mathrm{as})$")
    ax_dr.set_ylabel("Posterior density")
    ax_dr.yaxis.set_label_position("right")
    ax_dr.yaxis.tick_right()
    ax_dr.set_title(r"(g) Per-Draw $d_{\mathrm{ring}}$ Distribution")
    ax_dr.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax_dr.grid(True, alpha=0.25)

    # Row 2: Representative posterior sky draws (aligned, unit flux)
    # Pick compact (15th pct d_ring) and extended (85th pct d_ring) draws from M2-pCN + median draws from M1, M3
    d_m2 = pcn_nrpt["d_ring_per_draw"][: len(imgs_m2_al)]
    idx_compact = int(np.argsort(d_m2)[int(0.15 * len(d_m2))])
    idx_extended = int(np.argsort(d_m2)[int(0.85 * len(d_m2))])
    d_m1 = m1_d["d_ring_per_draw"][: len(imgs_m1_al)]
    idx_m1_med = int(np.argsort(d_m1)[len(d_m1) // 2])
    d_m3 = m3_d["d_ring_per_draw"][: len(imgs_m3_al)]
    idx_m3_med = int(np.argsort(d_m3)[len(d_m3) // 2])

    draw_panels = [
        (f"(h) M1 Posterior Sky Draw ($d={d_m1[idx_m1_med]:.1f}\\,\\mu$as)", imgs_m1_al[idx_m1_med]),
        (f"(i) M2-pCN Compact Draw ($d={d_m2[idx_compact]:.1f}\\,\\mu$as)", imgs_m2_al[idx_compact]),
        (f"(j) M2-pCN Extended Draw ($d={d_m2[idx_extended]:.1f}\\,\\mu$as)", imgs_m2_al[idx_extended]),
        (f"(k) M3 Posterior Sky Draw ($d={d_m3[idx_m3_med]:.1f}\\,\\mu$as)", imgs_m3_al[idx_m3_med]),
    ]
    vmax_draw = float(max(np.max(p[1]) for p in draw_panels))
    for col_i, (title, img) in enumerate(draw_panels):
        ax = fig.add_subplot(gs[2, col_i])
        im = ax.imshow(img.T, origin="lower", extent=extent, cmap="afmhot", vmin=0.0, vmax=vmax_draw)
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel(r"$\Delta\alpha\;(\mu\mathrm{as})$")
        if col_i == 0:
            ax.set_ylabel(r"$\Delta\beta\;(\mu\mathrm{as})$")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("frac. flux / px", fontsize=7.5)

    fig.suptitle(
        "Cleaned EHT 2017 Sgr A* Data (B_std, Unit Flux) and Translation-Aligned Posterior Sky Reconstructions",
        fontsize=12.0,
        y=0.985,
    )
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS_DIR / f"fig1_cleaned_data_and_skies.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Convergence vs. Forward-Equiv Evals & Wall-Clock Time + Calibration
# ---------------------------------------------------------------------------


def make_fig2_convergence_and_calibration(rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> None:
    core_dir = RESULTS_DIR / "core_interleaved"
    nrpt_dir = core_dir / "nrpt_audits"
    nrpt_man = load_json(nrpt_dir / "nrpt_manifest.json")
    mfld_winner = str(extra["mfld_winner"])
    c_vg = float(load_json(RESULTS_DIR / "compute_benchmark.json")["c_vg"])

    t0_gap = float(nrpt_man["shared_t0"]["gap_debiased"])
    t0_uq = float(nrpt_man["shared_t0"]["gap_u_quad"])

    methods_plot = [
        ("M2-pCN", "EFP-pCN-r4", COLORS["M2-pCN"], "s", "-"),
        ("M2-SGHMC", "EFP-SGHMC-c256", COLORS["M2-SGHMC"], "P", "-"),
        ("M2-pHMC", "EFP-pHMC-r1", COLORS["M2-pHMC"], "D", "-"),
        (mfld_winner, f"MFLD ({mfld_winner})", COLORS["M2-MFLD"], "^", "-"),
        ("M2-Restart", "Restarted-EFP", COLORS["M2-Restart"], "*", "--"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ax_fe_g, ax_wc_g = axes[0, 0], axes[0, 1]
    ax_fe_r, ax_cal = axes[1, 0], axes[1, 1]

    for mid, lbl, col, mk, ls in methods_plot:
        meta_path = core_dir / mid / "seed_0" / "run_meta.json"
        tr_path = core_dir / mid / "seed_0" / "online_trace.npz"
        if not (meta_path.exists() and tr_path.exists()):
            continue
        meta = load_json(meta_path)
        kname = str(meta["kernel_name"])
        fwd_u, vg_u = KERNEL_COST_PER_PARTICLE_STEP[kname]
        nom_per_step = 64.0 * (fwd_u + 2.0 * vg_u)
        ckpt_walls = meta.get("ckpt_wall_sec", {})

        # Certified points: t=0, coarse traj 20k..80k, endpoint 100k (or restart points)
        pts_t, pts_fe, pts_wc, pts_gd, pts_guq = [0], [1e4], [1.0], [t0_gap], [t0_uq]
        if mid == "M2-Restart":
            for t_str, sc in sorted(nrpt_man["restart"].items(), key=lambda kv: int(kv[0])):
                if sc.get("failed"):
                    continue
                t_v = int(t_str)
                gd = _safe_float(sc.get("gap_debiased"))
                gq = _safe_float(sc.get("gap_u_quad"))
                if math.isfinite(gd) and gd > 0:
                    pts_t.append(t_v)
                    pts_fe.append(max(t_v * nom_per_step, 1e4))
                    w_v = float(ckpt_walls.get(str(t_v), meta["total_wall_sec"] * (t_v / max(meta["last_finite_step_t"], 1))))
                    pts_wc.append(max(w_v, 1.0))
                    pts_gd.append(gd)
                    pts_guq.append(max(gq, 1e-6))
        else:
            traj_d = nrpt_man["trajectories"].get(mid, {})
            for t_str, sc in sorted(traj_d.items(), key=lambda kv: int(kv[0])):
                t_v = int(t_str)
                gd = _safe_float(sc.get("gap_debiased"))
                gq = _safe_float(sc.get("gap_u_quad"))
                if math.isfinite(gd) and gd > 0:
                    pts_t.append(t_v)
                    pts_fe.append(t_v * nom_per_step)
                    pts_wc.append(max(float(ckpt_walls.get(str(t_v), 1.0)), 1.0))
                    pts_gd.append(gd)
                    pts_guq.append(max(gq, 1e-6))
            ep_d = nrpt_man["endpoints"].get(mid, {}).get("0")
            if ep_d:
                gd = _safe_float(ep_d.get("gap_debiased"))
                gq = _safe_float(ep_d.get("gap_u_quad"))
                if math.isfinite(gd) and gd > 0:
                    pts_t.append(100_000)
                    pts_fe.append(100_000 * nom_per_step)
                    pts_wc.append(max(float(ckpt_walls.get("100000", meta["total_wall_sec"])), 1.0))
                    pts_gd.append(gd)
                    pts_guq.append(max(gq, 1e-6))

        ax_fe_g.plot(pts_fe, pts_gd, color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, label=f"{lbl} ($\\bar{{G}}_{{\\mathrm{{deb}}}}$)")
        ax_fe_g.plot(pts_fe, pts_guq, color=col, ls=":", lw=1.1, alpha=0.65)
        ax_wc_g.plot(pts_wc, pts_gd, color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, label=lbl)
        ax_wc_g.plot(pts_wc, pts_guq, color=col, ls=":", lw=1.1, alpha=0.65)

        # Continuous uncertified persistent-bank residual R_bank(z_t) every 1,000 steps
        tr = np.load(tr_path)
        st_arr = tr["step_t"][1::2]
        rb_arr = tr["online_feat_res"][1::2]
        fin = np.isfinite(rb_arr) & (rb_arr > 0)
        if np.any(fin):
            ax_fe_r.plot(st_arr[fin] * nom_per_step, rb_arr[fin], color=col, ls=ls, lw=1.3, alpha=0.88, label=lbl)

    ax_fe_g.set_xscale("log")
    ax_fe_g.set_yscale("log")
    ax_fe_g.set_xlabel("Nominal forward-equivalent evaluations (1 fwd = 1, 1 value_and_grad = 2)")
    ax_fe_g.set_ylabel(r"Certified gap $\bar{G}_{\mathrm{deb}}(z_t)$ (solid) & $\bar{G}_{\mathrm{U\text{-}quad}}$ (dotted)")
    ax_fe_g.set_title("(a) Certified Duality Gap vs. Forward-Equivalent Compute (Seed 0)")
    ax_fe_g.legend(loc="best", frameon=True, fontsize=7.6)
    ax_fe_g.grid(True, which="both", alpha=0.25)

    ax_wc_g.set_xscale("log")
    ax_wc_g.set_yscale("log")
    ax_wc_g.set_xlabel(f"Cumulative fit wall-clock time (s)  [empirical $c_{{vg}}={c_vg:.2f}$]")
    ax_wc_g.set_ylabel(r"Certified gap $\bar{G}_{\mathrm{deb}}(z_t)$ (solid) & $\bar{G}_{\mathrm{U\text{-}quad}}$ (dotted)")
    ax_wc_g.set_title("(b) Certified Duality Gap vs. Wall-Clock Time (Seed 0)")
    ax_wc_g.legend(loc="best", frameon=True, fontsize=7.6)
    ax_wc_g.grid(True, which="both", alpha=0.25)

    ax_fe_r.set_xscale("log")
    ax_fe_r.set_yscale("log")
    ax_fe_r.set_xlabel("Nominal forward-equivalent evaluations")
    ax_fe_r.set_ylabel(r"Uncertified persistent-bank residual $R_{\mathrm{bank}}(z_t)$")
    ax_fe_r.set_title(r"(c) Continuous Online Diagnostic: Uncertified $R_{\mathrm{bank}}(z_t)$ (Every 1k Steps)")
    ax_fe_r.legend(loc="best", frameon=True, fontsize=7.6)
    ax_fe_r.grid(True, which="both", alpha=0.25)

    # Panel D: Held-Out NLL vs. 90% HDR Coverage Calibration Scatter (Split-Interleaved B_std)
    core_rows = [r for r in rows if r["experiment"] == "Split-Interleaved (B_std)" and math.isfinite(r["test_nll_mean"])]
    ax_cal.axvline(0.90, color="#333333", ls="--", lw=1.2, label="Nominal 90% HDR target")
    annot_offsets = {
        "M1": (8, 4),
        "M1-temp": (8, 4),
        "M2-Restart": (8, 4),
        "M3": (-18, 12),
        "M3-fixed": (-52, -16),
        "M2-MFLD": (-58, 16),
        "M2-SGHMC": (-52, 30),
        "M2-pCN": (-14, 24),
    }
    for r in core_rows:
        mid = r["method_id"]
        col = COLORS.get(mid, "#555555")
        ax_cal.errorbar(
            r["hdr90_cov_comb_mean"],
            r["test_nll_mean"],
            xerr=r["hdr90_cov_comb_sd"] if r["n_seeds"] > 1 else 0.0,
            yerr=r["test_nll_sd"] if r["n_seeds"] > 1 else 0.0,
            fmt="o",
            ms=6.5,
            color=col,
            capsize=3,
            label=f"{mid} ({r['display_name']})",
        )
        dx, dy = annot_offsets.get(mid, (6, 4))
        use_arrow = mid in ("M3-fixed", "M2-MFLD", "M2-SGHMC", "M2-pCN", "M3")
        ax_cal.annotate(
            mid,
            (r["hdr90_cov_comb_mean"], r["test_nll_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if mid in ("M2-pCN", "M2-SGHMC", "M3") else "normal",
            color=col,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7, "alpha": 0.75} if use_arrow else None,
        )
    ax_cal.set_xlim(0.54, 0.995)
    ax_cal.set_ylim(-2.05, 1.18)
    ax_cal.set_xlabel("Held-out 90% HDR coverage (combined amplitudes + closure phases)")
    ax_cal.set_ylabel("Held-out NLL (nats/datum, lower is better)")
    ax_cal.set_title("(d) Predictive Accuracy vs. 90% HDR Calibration (3-Seed Mean ± SD)")
    ax_cal.grid(True, alpha=0.25)
    ax_cal.legend(loc="lower left", frameon=True, fontsize=7.1)

    fig.suptitle(
        "PrO Optimization Convergence (Fair Compute Accounting) and Held-Out Calibration",
        fontsize=12.0,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS_DIR / f"fig2_convergence_and_calibration.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Amplitude PIT Histograms & Synthetic Control Excess NLL
# ---------------------------------------------------------------------------


def make_fig3_pit_and_synthetics(rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> None:
    core_dir = RESULTS_DIR / "core_interleaved"
    pit_m1 = np.load(core_dir / "M1" / "seed_0" / "draws.npz")["pit_amp"]
    pit_m2 = np.load(core_dir / "nrpt_audits" / "M2-pCN_s0_t100000_full.npz")["pit_amp_nrpt"]
    pit_m3 = np.load(core_dir / "M3" / "seed_0" / "draws.npz")["pit_amp"]

    fig = plt.figure(figsize=(14.0, 7.6))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    # Row 0: Comparative Held-Out Amplitude PIT Histograms (M1, M2-pCN, M3)
    bins = np.linspace(0.0, 1.0, 11)
    for col_i, (title, pit_arr, col) in enumerate(
        [
            ("(a) M1 (Original-Bayes) Amplitude PIT", pit_m1, COLORS["M1"]),
            ("(b) M2-pCN (PrO) Amplitude PIT", pit_m2, COLORS["M2-pCN"]),
            ("(c) M3 (Bayes-VarFitted) Amplitude PIT", pit_m3, COLORS["M3"]),
        ]
    ):
        ax = fig.add_subplot(gs[0, col_i])
        ax.hist(pit_arr, bins=bins, density=True, color=col, alpha=0.72, edgecolor="white", lw=0.8)
        ax.axhline(1.0, color="#111111", ls="--", lw=1.2, label="Uniform(0, 1)")
        ks_approx = float(np.max(np.abs(np.sort(pit_arr) - (np.arange(1, len(pit_arr) + 1) - 0.5) / len(pit_arr))))
        ax.set_title(f"{title} (KS={ks_approx:.2f})")
        ax.set_xlabel("Mixture PIT value $u_i$")
        if col_i == 0:
            ax.set_ylabel("Density")
        ax.set_xlim(0.0, 1.0)
        ax.legend(loc="upper center", frameon=True, fontsize=7.6)
        ax.grid(True, alpha=0.25)

    # Row 1: Excess Test NLL (Test NLL - Oracle NLL) on S0, S1a, S1b
    ctrl_specs = [
        ("S0", "(d) S0: Well-Specified Static Sky"),
        ("S1a", "(e) S1a: IID Per-Visibility 4-Component Mixture"),
        ("S1b", "(f) S1b: Scan-Coherent 4-Component Mixture"),
    ]
    meth_order = ["M1", "M1-temp", "M2-pCN", "M3"]
    meth_labels = ["M1\n(Bayes)", "M1-temp\n(Matched)", "M2-pCN\n(PrO)", "M3\n(VarFit)"]

    for col_i, (ctrl_id, title) in enumerate(ctrl_specs):
        ax = fig.add_subplot(gs[1, col_i])
        sub = {r["method_id"]: r for r in rows if r["experiment"] == f"Synthetic-{ctrl_id}"}
        xs = np.arange(len(meth_order))
        w = 0.26
        for off, key, sd_key, lbl, hatch in [
            (-w, "excess_test_nll_mean", "test_nll_sd", "Combined", ""),
            (0.0, "excess_test_nll_amp_mean", "test_nll_amp_sd", "Amplitudes", "//"),
            (w, "excess_test_nll_cp_mean", "test_nll_cp_sd", "Closure Phases", ".."),
        ]:
            vals = [sub[m][key] if m in sub else float("nan") for m in meth_order]
            errs = [sub[m][sd_key] if (m in sub and sub[m]["n_seeds"] > 1) else 0.0 for m in meth_order]
            cols = [COLORS[m] for m in meth_order]
            bars = ax.bar(
                xs + off,
                vals,
                width=w * 0.92,
                yerr=errs,
                color=cols,
                alpha=0.85 if hatch == "" else (0.55 if hatch == "//" else 0.35),
                edgecolor="#222222",
                linewidth=0.7,
                hatch=hatch,
                capsize=2.5,
                label=lbl,
            )
            if hatch == "":
                for bx, bv, be in zip(xs + off, vals, errs):
                    if math.isfinite(bv):
                        ax.text(
                            bx,
                            bv + be + (0.025 * max(vals)),
                            f"{bv:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=7.3,
                            fontweight="bold",
                            color="#222222",
                        )
        ax.axhline(0.0, color="#111111", lw=1.0, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels(meth_labels)
        ax.set_title(title)
        if col_i == 0:
            ax.set_ylabel("Excess Held-Out NLL over Exact Oracle (nats/datum)")
            ax.legend(loc="best", frameon=True, fontsize=7.6)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Calibration (Held-Out Amplitude PIT) and Controlled Synthetic Recovery Relative to Exact Oracle NLL",
        fontsize=12.0,
        y=0.985,
    )
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS_DIR / f"fig3_pit_and_synthetic_controls.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostics Report (`diagnostics_report.md`)
# ---------------------------------------------------------------------------


def write_diagnostics_report(rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> None:
    audit = load_json(RESULTS_DIR / "phase0_audit.json")
    bench = load_json(RESULTS_DIR / "compute_benchmark.json")
    core_dir = RESULTS_DIR / "core_interleaved"
    core_man = load_json(core_dir / "core_manifest.json")
    nrpt_man = load_json(core_dir / "nrpt_audits" / "nrpt_manifest.json")
    mfld_tune = load_json(core_dir / "mfld_tuning" / "mfld_selection.json")
    ws = core_man["warmstart"]

    # Collect M1, M2-pCN, M3 aligned sky diagnostics and M3 posterior phi summaries across 3 seeds
    m1_s = [load_json(core_dir / "M1" / f"seed_{s}" / "summary.json") for s in SEEDS_CORE]
    m3_s = [load_json(core_dir / "M3" / f"seed_{s}" / "summary.json") for s in SEEDS_CORE]
    m2_ep = [load_json(core_dir / "nrpt_audits" / f"M2-pCN_s{s}_t100000_full.json") for s in SEEDS_CORE]

    # Wall-clock breakdown
    ws_wall = ws["elapsed_sec"]
    traj_wall = 0.0
    for mid in ("M2-pCN", "M2-SGHMC", "M2-pHMC", core_man["mfld_winner"], "M2-Restart"):
        for s in SEEDS_CORE:
            mp = core_dir / mid / f"seed_{s}" / "run_meta.json"
            if mp.exists():
                traj_wall += float(load_json(mp)["total_wall_sec"])
    pt4_wall = 0.0
    for p4p in RESULTS_DIR.rglob("pt4_t*.json"):
        d = load_json(p4p)
        if not d.get("skipped"):
            pt4_wall += float(d.get("pt4_elapsed_sec", 0.0))
    nrpt_wall = sum(
        float(load_json(jp).get("elapsed_sec", 0.0))
        for jp in (core_dir / "nrpt_audits").glob("*.json")
        if jp.name not in ("nrpt_manifest.json", "nrpt_budget_pilot.json")
    )

    hw = audit["hardware"]
    az_r = audit["az_lm_audit"]["raw_az_lm_ratio"]
    az_s = audit["az_lm_audit"]["scan_avg_az_lm_ratio"]
    ds_leg = audit["datasets"]["legacy"]
    ds_bs = audit["datasets"]["B_std_interleaved"]
    ds_ct = audit["datasets"]["B_std_contiguous"]
    leg_c2 = audit.get("legacy_chi2_stats", {})

    lines = [
        "# Follow-Up v2 Engineering & Scientific Diagnostics Report",
        "",
        "## 1. Environment, Git Snapshot & Hardware Specs",
        f"- **Baseline Git Commit (`pre-eht-cleanups`):** `{audit['git_commit']}`",
        f"- **GPU:** `{hw['gpu']}`",
        f"- **CPU / OS:** `{hw['cpu_count']}` logical cores, `{hw['platform']}`",
        f"- **Python / JAX:** Python `{hw['python']}`, JAX `{hw['jax_version']}`, devices=`{hw['jax_devices']}`, `jax_enable_x64={hw['jax_x64_enabled']}` (`dtype={hw['default_dtype']}`)",
        "",
        "## 2. Phase 0 Data Audit & Cleaning Summary",
        f"- **Raw CSV:** `{audit['az_lm_audit']['csv_path']}` (`{audit['az_lm_audit']['total_raw_rows']}` 10 s rows; `{audit['az_lm_audit']['intrasite_rows_filtered']}` intra-site `< 10^8 λ` rows (`AA-AP`, `JC-SM`) filtered out by both legacy and cleaned loaders).",
        f"- **`AZ`–`LM` / 60 μas Circular Gaussian Ratio (Raw 10 s CSV, $n={az_r['count']}$):** mean = `{az_r['mean']:.6f}`, std = `{az_r['std']:.6f}`, min = `{az_r['min']:.6f}`, max = `{az_r['max']:.6f}` (amp range `{az_r['amp_min']:.4f}` to `{az_r['amp_max']:.4f}`).",
        f"- **`AZ`–`LM` / 60 μas Circular Gaussian Ratio (Scan-Averaged, $n={az_s['count']}$):** mean = `{az_s['mean']:.6f}`, std = `{az_s['std']:.6f}`, min = `{az_s['min']:.6f}`, max = `{az_s['max']:.6f}`.",
        "- **Implementation Detail (Closure-Phase Error Propagation):** Scan-level thermal closure-phase variance $\\sigma_{\\psi,\\text{th},j}^2 = 1/\\mathrm{SNR}_{B,j}^2$ from 10 s bispectra is preserved and combined additively with propagated scan-coherent systematic, refractive, and (for `M3`) variability leg variances: $\\sigma_{\\psi,j}^2(\\phi) = \\sigma_{\\psi,\\text{th},j}^2 + \\sum_{k=1}^3 [(f A_{j,k})^2 + \\sigma_{\\text{ref}}^2 + \\sigma_{\\text{var}}^2(|u_{j,k}|;\\phi)] / A_{j,k}^2$, $\\kappa_j(\\phi) = \\min(1/\\sigma_{\\psi,j}^2(\\phi), 400.0)$. Under `B_lm_gain`, $f_{\\text{LM}} = 0.10$ applies to remaining `LM` amplitude baselines only since station-level gains cancel in closure phases.",
        "",
        "| Split / Config | Unit Flux | Train Amps | Train CPs | $n_{\\text{train}}$ | Test Amps | Test CPs | $n_{\\text{test}}$ | Default $\\lambda$ | Test Scan Indices / UTC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        f"| Legacy (uncleaned) | No ($F_0={ds_leg['F0']:.4f}$) | {ds_leg['n_amp_train']} | {ds_leg['n_cp_train']} | {ds_leg['n_train']} | {ds_leg['n_amp_test']} | {ds_leg['n_cp_test']} | {ds_leg['n_test']} | {ds_leg['default_lambda']:.2f} | `{ds_leg['test_scans']}` |",
        f"| `Split-Interleaved` (`B_std`) | Yes ($F_0=1.0$) | {ds_bs['n_amp_train']} | {ds_bs['n_cp_train']} | {ds_bs['n_train']} | {ds_bs['n_amp_test']} | {ds_bs['n_cp_test']} | {ds_bs['n_test']} | {ds_bs['default_lambda']:.2f} | `{ds_bs['test_scans']}` |",
        f"| `Split-Contiguous` (`B_std`) | Yes ($F_0=1.0$) | {ds_ct['n_amp_train']} | {ds_ct['n_cp_train']} | {ds_ct['n_train']} | {ds_ct['n_amp_test']} | {ds_ct['n_cp_test']} | {ds_ct['n_test']} | {ds_ct['default_lambda']:.2f} | `{ds_ct['test_scans']}` (UTC `{ds_ct.get('test_utc_min', 0):.3f}`–`{ds_ct.get('test_utc_max', 0):.3f}`, all 6 seven-station scans retained in train) |",
        "",
        "## 3. Static MAP & `M1` Reduced $\\chi^2$ Before vs. After Cleaning",
        f"- **Legacy MAP ($\\beta = 0.25$):** $\\chi^2_{{\\text{{red}}}} = {leg_c2.get('map_red_chi2', float('nan')):.4f}$ (amp `{leg_c2.get('map_red_chi2_amp', float('nan')):.4f}`, CP `{leg_c2.get('map_red_chi2_cp', float('nan')):.4f}`).",
        f"- **Legacy `Original-Bayes` posterior draws:** mean $\\chi^2_{{\\text{{red}}}} = {leg_c2.get('original_bayes_draw_red_chi2', float('nan')):.4f}$ (amp `{leg_c2.get('original_bayes_draw_red_chi2_amp', float('nan')):.4f}`, CP `{leg_c2.get('original_bayes_draw_red_chi2_cp', float('nan')):.4f}`).",
        f"- **Cleaned `B_std` Static MAP ($\\beta = 1.0$):** $\\chi^2_{{\\text{{red}}}} = {ws['static_map_red_chi2']:.4f}$ (amp `{ws['static_map_red_chi2_amp']:.4f}`, CP `{ws['static_map_red_chi2_cp']:.4f}`).",
        f"- **Cleaned `B_std` `M1` (`Original-Bayes`, 3-seed mean):** mean draw $\\chi^2_{{\\text{{red}}}} = {np.mean([x['train_draw_red_chi2_mean'] for x in m1_s]):.4f}$ (amp `{np.mean([x['train_draw_red_chi2_amp'] for x in m1_s]):.4f}`, CP `{np.mean([x['train_draw_red_chi2_cp'] for x in m1_s]):.4f}`).",
        "",
        "## 4. Fresh Warm-Start, Preconditioner, Step Sizes & Hardware Benchmark",
        f"- **Interior 50/50 Mixture Initialization ($z_0$):** $\\min_i s_{{\\text{{MB}},i}} = {ws['min_s_mb']:.4f}$, $\\min_i s_{{0,i}} = {ws['min_s0']:.4f}$, $\\min_i (s_{{0,i}} - \\ell_{{i,\\max}}) = {ws['min_s0_minus_ell_max']:.4f}$ (`{ws['n_floored_s0']}` floored coordinates).",
        f"- **Shared Initial Duality Gap (Full NRPT-32):** $\\bar{{G}}_{{\\text{{deb}}}}(z_0) = {nrpt_man['shared_t0']['gap_debiased']:.4f} \\pm {nrpt_man['shared_t0']['gap_se']:.4f}$, $\\bar{{G}}_{{\\text{{U-quad}}}}(z_0) = {nrpt_man['shared_t0']['gap_u_quad']:.4f}$.",
        f"- **Fresh Calibrated Step Sizes ($M_{{\\text{{block}}}}$):** $\\varepsilon_{{\\text{{pHMC}}}} = {ws['eps_phmc']:.5f}$ (acc `{ws['cal_accept_phmc']:.3f}`), $\\varepsilon_{{\\text{{pMALA}}}} = {ws['eps_pmala']:.5f}$ (acc `{ws['cal_accept_pmala']:.3f}`), $\\beta_{{\\text{{pCN}}}} = {ws['beta_pcn']:.5f}$ (acc `{ws['cal_accept_pcn']:.3f}`).",
        f"- **MFLD Tuning Grid (Seed 0, $T=20\\text{{k}}$, PT-4 only):** Selected **`{mfld_tune['selected_method_id']}`** (`tune_score_20k = {mfld_tune.get('best_tune_score_20k', float('nan')):.4f}`). Grid outcomes: "
        + ", ".join(
            f"`{k}`: " + ("diverged" if v["meta"]["diverged"] else f"gap_pt4_plug={v.get('gap_pt4_plugin_20k', float('nan')):.4f}, trNLL={v.get('train_nll_pt4_20k', float('nan')):.4f}")
            for k, v in mfld_tune["grid"].items()
        ),
        f"- **Hardware Forward vs. `value_and_grad` Benchmark ($N=64$, 1,000 batched calls):** forward = `{bench['fwd_sec']:.3f} s` (`{bench['fwd_ms_per_call']:.3f} ms/call`), `value_and_grad` = `{bench['vg_sec']:.3f} s` (`{bench['vg_ms_per_call']:.3f} ms/call`), empirical ratio **$c_{{\\text{{vg}}}} = {bench['c_vg']:.3f}$**.",
        "",
        "## 5. `M3` (`Bayes-VarFitted`) Variability Noise Floor Posterior Summary (`Split-Interleaved`, `B_std`)",
        "| Parameter | Seed 0 (mean ± sd) | Seed 1 (mean ± sd) | Seed 2 (mean ± sd) | 3-Seed Mean | Mean ESS | Max $\\hat{R}$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pname in ("a4", "b", "u0", "c"):
        p_by_s = [x["phi_summary"][pname] for x in m3_s]
        m_all = float(np.mean([p["mean"] for p in p_by_s]))
        ess_m = float(np.mean([p["ess"] for p in p_by_s]))
        rh_max = float(np.max([p["rhat"] for p in p_by_s]))
        lines.append(
            f"| `{pname}` | `{p_by_s[0]['mean']:.4f} ± {p_by_s[0]['sd']:.4f}` | "
            f"`{p_by_s[1]['mean']:.4f} ± {p_by_s[1]['sd']:.4f}` | "
            f"`{p_by_s[2]['mean']:.4f} ± {p_by_s[2]['sd']:.4f}` | `{m_all:.4f}` | `{ess_m:.0f}` | `{rh_max:.4f}` |"
        )

    # Section 6: NRPT Pilot & 4-ladder vs 32-ladder Predictive Agreement
    pil = nrpt_man["pilot"]
    lines.extend(
        [
            "",
            "## 6. NRPT Reduced-Budget Pilot & 4-Ladder vs. 32-Ladder Predictive Agreement",
            f"- **Pilot Target:** Seed 0 `M2-pCN` $z_{{100\\text{{k}}}}$ (`Split-Interleaved`, `B_std`). Selected reduced trajectory budget: **`{pil['chosen_reduced_budget']}`**.",
            "",
            "| Budget | Ladders ($C$) | Warmup + Retained | $\\bar{G}_{\\text{deb}} \\pm \\text{SE}$ | $\\bar{G}_{\\text{U-quad}}$ | Wall Time (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Full | {pil['full']['n_chains']} | {pil['full']['n_warmup']} + {pil['full']['n_retained']} | `{pil['full']['gap_debiased']:.5f} ± {pil['full']['gap_se']:.5f}` | `{pil['full']['gap_u_quad']:.5f}` | `{pil['full']['elapsed_sec']:.1f}` |",
            f"| Half | {pil['half']['n_chains']} | {pil['half']['n_warmup']} + {pil['half']['n_retained']} | `{pil['half']['gap_debiased']:.5f} ± {pil['half']['gap_se']:.5f}` | `{pil['half']['gap_u_quad']:.5f}` | `{pil['half']['elapsed_sec']:.1f}` |",
            f"| Quarter | {pil['quarter']['n_chains']} | {pil['quarter']['n_warmup']} + {pil['quarter']['n_retained']} | `{pil['quarter']['gap_debiased']:.5f} ± {pil['quarter']['gap_se']:.5f}` | `{pil['quarter']['gap_u_quad']:.5f}` | `{pil['quarter']['elapsed_sec']:.1f}` |",
            "",
            "### 4-Ladder PT vs. 32-Ladder NRPT vs. Persistent Particle Bank ($N=64$) Test NLL Check",
            "| Method | Seed | NRPT-32 Test NLL | 4-Ladder PT Test NLL | |Diff| (PT4 vs NRPT32) | Bank ($N=64$) Test NLL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for chk in extra["pt4_vs_nrpt_checks"]:
        lines.append(
            f"| `{chk['method_id']}` | {chk['seed']} | `{chk['nrpt32_test_nll']:.4f}` | `{chk['pt4_test_nll']:.4f}` | `{chk['abs_diff_pt4_nrpt32']:.4f}` | `{chk['bank_test_nll']:.4f}` |"
        )

    # Section 7: Raw vs. Translation-Aligned Sky Ring Diameter Diagnostics
    lines.extend(
        [
            "",
            "## 7. Translation-Aligned Sky Diagnostics ($d_{\\text{ring}}$, EHT Benchmark: $51.8 \\pm 2.3\\,\\mu\\text{as}$)",
            "| Method (`Split-Interleaved`, `B_std`) | Per-Draw $d_{\\text{ring}}$ (mean ± sd, $\\mu$as) | Raw Mean Image $\\mathbb{E}_{\\text{raw}}[I]$ $d_{\\text{ring}}$ ($\\mu$as) | Aligned Mean Image $\\mathbb{E}_{\\text{aligned}}[I]$ $d_{\\text{ring}}$ ($\\mu$as) | Median Centroid Shift ($\\mu$as) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for lbl, objs in [
        ("`M1` (`Original-Bayes`)", m1_s),
        ("`M2-pCN` (`EFP-pCN-r4`, NRPT-32)", [x["nrpt_sky_diagnostics"] for x in m2_ep]),
        ("`M3` (`Bayes-VarFitted`)", m3_s),
    ]:
        dm = float(np.mean([o["d_ring_draws_mean"] for o in objs]))
        dsd = float(np.mean([o["d_ring_draws_sd"] for o in objs]))
        draw_raw = float(np.mean([o["d_ring_mean_raw"] for o in objs]))
        draw_al = float(np.mean([o["d_ring_mean_aligned"] for o in objs]))
        cshift = float(np.mean([o["centroid_shift_median_uas"] for o in objs]))
        lines.append(f"| {lbl} | `{dm:.1f} ± {dsd:.1f}` | `{draw_raw:.1f}` | `{draw_al:.1f}` | `{cshift:.2f}` |")

    # Section 8: Wall-Clock Breakdown & Exact Reproducibility Commands
    lines.extend(
        [
            "",
            "## 8. Wall-Clock Breakdown & Exact Reproduction Commands",
            f"- **Primary Warm-Start (`Split-Interleaved B_std`):** `{ws_wall:.1f} s` (`{ws_wall/60.0:.2f} min`)",
            f"- **Core $T=100\\text{{k}}$ EFP/MFLD/Restart Trajectories:** `{traj_wall:.1f} s` (`{traj_wall/60.0:.2f} min`)",
            f"- **All Lightweight 4-Ladder PT Predictive Audits:** `{pt4_wall:.1f} s` (`{pt4_wall/60.0:.2f} min`)",
            f"- **All Phase 5 NRPT Duality-Gap Audits (t=0, Pilot, 3-Seed Endpoints, Coarse Trajectories, Restart):** `{nrpt_wall:.1f} s` (`{nrpt_wall/60.0:.2f} min`)",
            "",
            "### CLI Reproduction Commands",
            "```bash",
            "# Unit tests (legacy + Follow-Up v2)",
            "uv run pytest tests/test_sgra_resolve.py tests/test_sgra_followup_v2.py -v",
            "",
            "# Run complete Follow-Up v2 pipeline stage-by-stage (or --stage all)",
            "uv run python scripts/run_sgra_followup_v2.py --stage audit",
            "uv run python scripts/run_sgra_followup_v2.py --stage smoke",
            "uv run python scripts/run_sgra_followup_v2.py --stage core",
            "uv run python scripts/run_sgra_followup_v2.py --stage nrpt",
            "uv run python scripts/run_sgra_followup_v2.py --stage contiguous",
            "uv run python scripts/run_sgra_followup_v2.py --stage synthetics",
            "uv run python scripts/run_sgra_followup_v2.py --stage sweeps",
            "",
            "# Generate summary tables, figures, and this diagnostics report",
            "uv run python scripts/generate_followup_v2_deliverables.py",
            "```",
            "",
            "## 9. References",
            "- **PrO Posteriors:** McLatchie, Y., Chérief-Abdellatif, B.-E., Frazier, D. T., and Knoblauch, J. (2025), *Predictively Oriented Posteriors*, `arXiv:2510.01915`.",
            "- **EHT Sgr A* Data, Imaging & Variability:** Event Horizon Telescope Collaboration (2022), *First Sagittarius A* Event Horizon Telescope Results*, Papers II, III, and IV, *ApJL*, **930**, L13, L14, L15.",
            "- **J-UBIK:** Eberle, V., Guardiani, M., Westerkamp, M., Frank, P., Rüstig, J., Stadler, J., and Enßlin, T. A. (2026), *J-UBIK*, `arXiv:2409.10381`; *JOSS*, **11**(120), 7768.",
            "- **NIFTy.re:** Edenhofer, G., Frank, P., Roth, J., Leike, R., Guerdi, M., Scheel-Platz, L. I., Guardiani, M., Eberle, V., Westerkamp, M., and Enßlin, T. A. (2024), *NIFTy.re*, *JOSS*, **9**(98), 6593.",
            "- **Dynamic RESOLVE on Sgr A*:** Knollmüller, J., Arras, P., and Enßlin, T. A. (2023), *Dynamic RESOLVE on Sgr A**, `arXiv:2310.16889`.",
            "",
        ]
    )
    (RESULTS_DIR / "diagnostics_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("=== Generating Follow-Up v2 Deliverables under results/followup_v2/ ===", flush=True)
    rows, extra = collect_all_summary_rows()
    write_summary_csv_and_md(rows, extra)
    print(f"  Wrote results_summary.csv & results_summary.md ({len(rows)} rows)", flush=True)
    make_fig1_cleaned_data_and_skies()
    print("  Wrote fig1_cleaned_data_and_skies.{pdf,png}", flush=True)
    make_fig2_convergence_and_calibration(rows, extra)
    print("  Wrote fig2_convergence_and_calibration.{pdf,png}", flush=True)
    make_fig3_pit_and_synthetics(rows, extra)
    print("  Wrote fig3_pit_and_synthetic_controls.{pdf,png}", flush=True)
    write_diagnostics_report(rows, extra)
    print("  Wrote diagnostics_report.md", flush=True)


if __name__ == "__main__":
    main()
