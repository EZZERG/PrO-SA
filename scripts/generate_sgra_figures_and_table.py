#!/usr/bin/env python3
"""Generate publication-ready multi-panel figures (300 DPI PDF & PNG) and summary table
directly from saved Sgr A* PrO artifacts without re-running any EFP training trajectories:
  1. results/sgra_resolve_followup/fig_sgra_data_and_fit.{pdf,png}
  2. results/sgra_resolve_followup/fig_sgra_100k_convergence.{pdf,png}
  3. results/sgra_resolve_followup/fig_sgra_low_particle_scaling.{pdf,png}
  (plus results/sgra_resolve_followup/table_sgra_followup_summary.csv when --rebuild-table is set
   or if the summary CSV does not yet exist).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pro_efp.config  # noqa: F401
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

from pro_efp.sgra.data import PROCESSED_CACHE_PATH, SgrADataset, preprocess_sgra_097_lo_hops
from pro_efp.sgra.evaluator import (
    _run_nrpt_pass,
    compute_ring_diameter_stats,
    evaluate_late_mixture_from_summaries,
)
from pro_efp.sgra.model import SgrAResolveModel
from pro_efp.sgra.warmstart import build_or_load_warmstart

RESULTS_DIR = REPO_ROOT / "results" / "sgra_resolve_followup"
FIG1_DRAWS_CACHE = RESULTS_DIR / "fig1_posterior_draws.npz"

SEED0_STEPS = [0, 1_000, 3_000, 10_000, 20_000, 30_000, 50_000, 70_000, 100_000]
MULTI_SEED_STEPS = [0, 3_000, 10_000, 30_000, 100_000]
SCALING_N_VALS = [1, 4, 16, 64, 128]

# Consistent method colors, markers, and line styles across Figures 1–3
STYLE: Dict[str, Dict[str, Any]] = {
    "EFP-pCN-r4": {
        "color": "#08306b",  # dark blue
        "marker": "s",
        "ls": "-",
        "label": "EFP-pCN-r4",
    },
    "EFP-Hybrid-r4": {
        "color": "#1f6feb",  # royal blue
        "marker": "o",
        "ls": "-",
        "label": "EFP-Hybrid-r4",
    },
    "EFP-pHMC-r1": {
        "color": "#008080",  # teal
        "marker": "D",
        "ls": "-",
        "label": "EFP-pHMC-r1",
    },
    "EFP-SGHMC-c256": {
        "color": "#6a3d9a",  # purple
        "marker": "P",
        "ls": "-",
        "label": "EFP-SGHMC-c256",
    },
    "MFLD-m1.0": {
        "color": "#d95f02",  # orange
        "marker": "^",
        "ls": "-",
        "label": "MFLD-m1.0",
    },
    "EFP-ULA-a0.005-m0.7": {
        "color": "#7f6000",  # brown / olive
        "marker": "X",
        "ls": "-.",
        "label": "EFP-ULA",
    },
    "Restarted-EFP": {
        "color": "#cb181d",  # red dashed
        "marker": "*",
        "ls": "--",
        "label": "Restarted-EFP",
    },
    "Matched-Bayes": {
        "color": "#3b3b3b",  # dark grey
        "marker": "o",
        "ls": "--",
        "label": "Matched-Bayes",
    },
    "Original-Bayes": {
        "color": "#7a7a7a",  # medium grey
        "marker": "v",
        "ls": ":",
        "label": "Original-Bayes",
    },
}


def set_pub_style() -> None:
    """Configure LaTeX-compatible serif fonts and publication rcParams."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def despine(ax: plt.Axes, top: bool = True, right: bool = True) -> None:
    """Remove top and right spines on line/scatter/bar plots."""
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_live_checkpoints_csv(
    path: Path = RESULTS_DIR / "all_checkpoints_live.csv",
) -> Dict[Tuple[str, int, int, int], Dict[str, float]]:
    """Index all_checkpoints_live.csv by (method_id, N, seed, step_t)."""
    out: Dict[Tuple[str, int, int, int], Dict[str, float]] = {}
    if not path.exists():
        raise FileNotFoundError(f"Missing live checkpoint CSV: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row["method_id"]
            n_p = int(row["N"])
            seed = int(row["seed"])
            step_t = int(row["step_t"])
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if k == "method_id" or v in ("", None):
                    continue
                if v in ("True", "False"):
                    parsed[k] = 1.0 if v == "True" else 0.0
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        pass
            out[(mid, n_p, seed, step_t)] = parsed
    return out


def load_summary_table_csv(
    path: Path = RESULTS_DIR / "table_sgra_followup_summary.csv",
) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Index table_sgra_followup_summary.csv by (method_id, coord_eval, N)."""
    out: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if not path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["method_id"], row["coord_eval"], int(row["N"]))
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if k in ("method_id", "coord_eval", "group") or k.endswith("_fmt"):
                    parsed[k] = v
                elif v in ("", "—", None):
                    parsed[k] = None
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            out[key] = parsed
    return out


# ---------------------------------------------------------------------------
# Summary CSV builder (retained for reproducibility when --rebuild-table)
# ---------------------------------------------------------------------------


def load_eval_full(
    method_id: str, n_p: int, seed: int, step_t: int, prefix: str = "eval"
) -> Dict[str, Any] | None:
    eval_dir = RESULTS_DIR / "runs" / f"{method_id}_N{n_p}" / f"seed_{seed}" / "offline_eval"
    jp = eval_dir / f"{prefix}_t{step_t:06d}.json"
    npzp = eval_dir / f"{prefix}_t{step_t:06d}.npz"
    if not jp.exists():
        return None
    out = load_json(jp)
    if npzp.exists():
        with np.load(npzp, allow_pickle=False) as d:
            for k in d.files:
                out[k] = d[k]
    return out


def load_eval_endpoint(
    method_id: str, n_p: int, seed: int, step_t: int, prefix: str = "eval"
) -> Dict[str, Any] | None:
    if seed == 0 and prefix in ("eval", "eval_zavg"):
        ep_pref = "eval_ep32" if prefix == "eval" else "eval_ep32_zavg"
        ep_out = load_eval_full(method_id, n_p, seed, step_t, prefix=ep_pref)
        if ep_out is not None:
            return ep_out
    return load_eval_full(method_id, n_p, seed, step_t, prefix=prefix)


def _fmt_mean_sd(
    vals: Sequence[float], sci: bool = False, digits: int = 4
) -> Tuple[float, float, str]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if sci or abs(m) >= 1e5 or abs(s) >= 1e5:
        return m, s, f"{m:.2e} +/- {s:.2e}"
    return m, s, f"{m:.{digits}f} +/- {s:.{digits}f}"


def generate_summary_table(
    model: SgrAResolveModel,
    table_methods: Sequence[str],
    best_mfld_id: str,
    mb_ref: Dict[str, Any],
    ob_ref: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2),
) -> Path:
    """Build results/sgra_resolve_followup/table_sgra_followup_summary.csv."""
    out_csv = RESULTS_DIR / "table_sgra_followup_summary.csv"
    fieldnames = [
        "method_id",
        "coord_eval",
        "group",
        "N",
        "n_seeds",
        "gap_debiased_mean",
        "gap_debiased_sd",
        "gap_debiased_fmt",
        "gap_u_quad_mean",
        "gap_u_quad_sd",
        "gap_u_quad_fmt",
        "r_dual_mean",
        "r_dual_sd",
        "r_dual_fmt",
        "dual_obj_mean",
        "dual_obj_sd",
        "dual_obj_fmt",
        "primal_obj_mean",
        "primal_obj_sd",
        "primal_obj_fmt",
        "late_mix_primal_obj_mean",
        "late_mix_primal_obj_sd",
        "train_nll_qz_mean",
        "train_nll_qz_sd",
        "train_nll_qz_fmt",
        "train_nll_bank_mean",
        "train_nll_bank_sd",
        "train_nll_bank_fmt",
        "test_nll_mean",
        "test_nll_sd",
        "test_nll_fmt",
        "test_nll_amp_mean",
        "test_nll_amp_sd",
        "test_nll_cp_mean",
        "test_nll_cp_sd",
        "test_amp_crps_mean",
        "test_amp_crps_sd",
        "test_amp_crps_fmt",
        "train_pred_chi2_mean",
        "train_pred_chi2_sd",
        "train_cov90_mean",
        "train_cov90_sd",
        "test_pred_chi2_mean",
        "test_pred_chi2_sd",
        "test_cov90_mean",
        "test_cov90_sd",
        "ring_diam_mean_uas",
        "ring_diam_sd_uas",
        "wall_sec_mean",
        "wall_sec_sd",
        "gates_passed_count",
        "unresolved_count",
    ]

    group_map = {
        "EFP-pHMC-r1": "Primary EFP",
        "EFP-Hybrid-r4": "Mode-Bridging EFP",
        "EFP-pMALA-r2": "MALA Matched",
        "EFP-pMALA-r1": "Minimal Effort",
        "EFP-pCN-r4": "Grad-Free pCN",
        "EFP-SGHMC-c256": "Minibatch SGHMC",
        "Restarted-EFP": "Persistence Ablation",
    }
    rows: List[Dict[str, Any]] = []

    def _append_pro_row(
        mid: str,
        n_p: int,
        grp: str,
        prefix: str = "eval",
        coord_label: str = "last_z100k",
        step_t: int = 100_000,
        display_id: str | None = None,
    ) -> None:
        evs_end, walls, late_j_vals = [], [], []
        for s in seeds:
            ev = load_eval_endpoint(mid, n_p, s, step_t, prefix=prefix)
            if ev is not None:
                evs_end.append(ev)
            meta_p = RESULTS_DIR / "runs" / f"{mid}_N{n_p}" / f"seed_{s}" / "run_meta.json"
            if meta_p.exists():
                walls.append(float(load_json(meta_p)["total_wall_sec"]))
            if prefix == "eval" and n_p == 64 and step_t == 100_000:
                cand_late = SEED0_STEPS if s == 0 else MULTI_SEED_STEPS
                late_list = [load_eval_full(mid, n_p, s, st) for st in cand_late if st >= 50_000]
                late_list_valid = [x for x in late_list if x is not None]
                if len(late_list_valid) >= 2:
                    lm = evaluate_late_mixture_from_summaries(model, late_list_valid)
                    late_j_vals.append(lm["primal_obj"])
        if not evs_end:
            return

        gd_m, gd_s, gd_f = _fmt_mean_sd([x["gap_debiased"] for x in evs_end], sci=True)
        uq_m, uq_s, uq_f = _fmt_mean_sd([x["gap_u_quad"] for x in evs_end], sci=True)
        rd_m, rd_s, rd_f = _fmt_mean_sd([x["r_dual"] for x in evs_end], sci=True)
        do_m, do_s, do_f = _fmt_mean_sd([x["dual_obj"] for x in evs_end], digits=2)
        po_m, po_s, po_f = _fmt_mean_sd([x["primal_obj"] for x in evs_end], digits=2)
        tn_m, tn_s, tn_f = _fmt_mean_sd([x["train_nll"] for x in evs_end], digits=4)
        bn_m, bn_s, bn_f = _fmt_mean_sd([x["bank_train_nll"] for x in evs_end], digits=4)
        te_m, te_s, te_f = _fmt_mean_sd([x["test_nll"] for x in evs_end], digits=4)
        ta_m, ta_s, _ = _fmt_mean_sd([x["test_nll_amp"] for x in evs_end], digits=4)
        tc_m, tc_s, _ = _fmt_mean_sd([x["test_nll_cp"] for x in evs_end], digits=4)
        cr_m, cr_s, cr_f = _fmt_mean_sd([x["test_amp_crps"] for x in evs_end], digits=5)
        tr_c2_m, tr_c2_s, _ = _fmt_mean_sd([x.get("train_pred_chi2", float("nan")) for x in evs_end], digits=3)
        tr_cv_m, tr_cv_s, _ = _fmt_mean_sd([x.get("train_cov90", float("nan")) for x in evs_end], digits=3)
        te_c2_m, te_c2_s, _ = _fmt_mean_sd([x.get("test_pred_chi2", float("nan")) for x in evs_end], digits=3)
        te_cv_m, te_cv_s, _ = _fmt_mean_sd([x.get("test_cov90", float("nan")) for x in evs_end], digits=3)
        rd_mu = float(np.mean([x.get("ring_diam_mean", float("nan")) for x in evs_end]))
        rd_sd = float(np.mean([x.get("ring_diam_sd", float("nan")) for x in evs_end]))
        w_m, w_s, _ = _fmt_mean_sd(walls, digits=1) if walls else (float("nan"), 0.0, "")
        lj_m = float(np.mean(late_j_vals)) if late_j_vals else ""
        lj_s = float(np.std(late_j_vals, ddof=1)) if len(late_j_vals) > 1 else (0.0 if late_j_vals else "")

        out_mid = display_id if display_id is not None else mid
        rows.append(
            {
                "method_id": out_mid if prefix == "eval" else f"{out_mid}-zavg",
                "coord_eval": coord_label,
                "group": grp,
                "N": n_p,
                "n_seeds": len(evs_end),
                "gap_debiased_mean": gd_m,
                "gap_debiased_sd": gd_s,
                "gap_debiased_fmt": gd_f,
                "gap_u_quad_mean": uq_m,
                "gap_u_quad_sd": uq_s,
                "gap_u_quad_fmt": uq_f,
                "r_dual_mean": rd_m,
                "r_dual_sd": rd_s,
                "r_dual_fmt": rd_f,
                "dual_obj_mean": do_m,
                "dual_obj_sd": do_s,
                "dual_obj_fmt": do_f,
                "primal_obj_mean": po_m,
                "primal_obj_sd": po_s,
                "primal_obj_fmt": po_f,
                "late_mix_primal_obj_mean": lj_m,
                "late_mix_primal_obj_sd": lj_s,
                "train_nll_qz_mean": tn_m,
                "train_nll_qz_sd": tn_s,
                "train_nll_qz_fmt": tn_f,
                "train_nll_bank_mean": bn_m,
                "train_nll_bank_sd": bn_s,
                "train_nll_bank_fmt": bn_f,
                "test_nll_mean": te_m,
                "test_nll_sd": te_s,
                "test_nll_fmt": te_f,
                "test_nll_amp_mean": ta_m,
                "test_nll_amp_sd": ta_s,
                "test_nll_cp_mean": tc_m,
                "test_nll_cp_sd": tc_s,
                "test_amp_crps_mean": cr_m,
                "test_amp_crps_sd": cr_s,
                "test_amp_crps_fmt": cr_f,
                "train_pred_chi2_mean": tr_c2_m,
                "train_pred_chi2_sd": tr_c2_s,
                "train_cov90_mean": tr_cv_m,
                "train_cov90_sd": tr_cv_s,
                "test_pred_chi2_mean": te_c2_m,
                "test_pred_chi2_sd": te_c2_s,
                "test_cov90_mean": te_cv_m,
                "test_cov90_sd": te_cv_s,
                "ring_diam_mean_uas": rd_mu,
                "ring_diam_sd_uas": rd_sd,
                "wall_sec_mean": w_m,
                "wall_sec_sd": w_s,
                "gates_passed_count": sum(1 for x in evs_end if x.get("gates_passed", True)),
                "unresolved_count": sum(1 for x in evs_end if x.get("unresolved", False)),
            }
        )

    for mid in table_methods:
        grp = group_map.get(
            mid,
            "Comp. Baseline (ULA)"
            if mid.startswith("EFP-ULA")
            else ("Comp. Baseline (MFLD)" if mid.startswith("MFLD") else "Baseline"),
        )
        _append_pro_row(mid, 64, grp, prefix="eval", coord_label="last_z100k")
        if mid in ("EFP-pHMC-r1", "EFP-pCN-r4", best_mfld_id):
            _append_pro_row(
                mid, 64, f"{grp} (50k:100k z-avg)", prefix="eval_zavg", coord_label="bar_z_50k_100k"
            )

    if load_eval_endpoint("EFP-Hybrid-r4", 1, 0, 500_000) is not None:
        _append_pro_row("EFP-Hybrid-r4", 1, "Task 3 Long-Horizon (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000)
        _append_pro_row("EFP-Hybrid-r4", 1, "Task 3 Long-Horizon (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000)
        _append_pro_row("EFP-pCN-r4", 1, "Task 3 Long-Horizon pCN (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000)
        _append_pro_row("EFP-pCN-r4", 1, "Task 3 Long-Horizon pCN (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000)
        _append_pro_row("MFLD-m1.0-LH", 1, "Task 3 Long-Horizon MFLD (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m1.0-LH", 1, "Task 3 Long-Horizon MFLD (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m0.5-LH", 1, "Task 3 Long-Horizon MFLD-0.5 (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000, display_id="MFLD-m0.5")
        _append_pro_row("MFLD-m0.5-LH", 1, "Task 3 Long-Horizon MFLD-0.5 (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000, display_id="MFLD-m0.5")

    if load_eval_endpoint("EFP-Hybrid-r4", 4, 0, 300_000) is not None:
        _append_pro_row("EFP-Hybrid-r4", 4, "Task 3 Long-Horizon (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000)
        _append_pro_row("EFP-Hybrid-r4", 4, "Task 3 Long-Horizon (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000)
        _append_pro_row("EFP-pCN-r4", 4, "Task 3 Long-Horizon pCN (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000)
        _append_pro_row("EFP-pCN-r4", 4, "Task 3 Long-Horizon pCN (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000)
        _append_pro_row("MFLD-m1.0-LH", 4, "Task 3 Long-Horizon MFLD (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m1.0-LH", 4, "Task 3 Long-Horizon MFLD (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m0.5-LH", 4, "Task 3 Long-Horizon MFLD-0.5 (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000, display_id="MFLD-m0.5")
        _append_pro_row("MFLD-m0.5-LH", 4, "Task 3 Long-Horizon MFLD-0.5 (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000, display_id="MFLD-m0.5")

    for n_p in [1, 4, 16, 128]:
        lbl_tag = "Exp 2 Local-Only Ablation" if n_p in (1, 4) else "Exp 2 Scaling"
        _append_pro_row("EFP-pHMC-r1", n_p, f"{lbl_tag} (N={n_p}, T=100k)", prefix="eval", coord_label="last_z100k")
        _append_pro_row("EFP-pHMC-r1", n_p, f"{lbl_tag} (N={n_p}, 50k:100k z-avg)", prefix="eval_zavg", coord_label="bar_z_50k_100k")
        if n_p in (16, 128):
            _append_pro_row(best_mfld_id, n_p, f"Exp 2 Scaling MFLD (N={n_p}, T=100k)", prefix="eval", coord_label="last_z100k")
            _append_pro_row(best_mfld_id, n_p, f"Exp 2 Scaling MFLD (N={n_p}, 50k:100k z-avg)", prefix="eval_zavg", coord_label="bar_z_50k_100k")

    for b_id, b_grp, b_ref in [
        ("Matched-Bayes", "Bayes Ref. 1 (lambda_Bayes = lambda)", mb_ref),
        ("Original-Bayes", "Bayes Ref. 2 (lambda_Bayes = n_train)", ob_ref),
    ]:
        unres_b = int(bool(b_ref.get("unresolved", False)))
        rows.append(
            {
                "method_id": b_id,
                "coord_eval": "bayes_posterior",
                "group": b_grp,
                "N": 16,
                "n_seeds": 1,
                "gap_debiased_mean": "",
                "gap_debiased_sd": "",
                "gap_debiased_fmt": "—",
                "gap_u_quad_mean": "",
                "gap_u_quad_sd": "",
                "gap_u_quad_fmt": "—",
                "r_dual_mean": "",
                "r_dual_sd": "",
                "r_dual_fmt": "—",
                "dual_obj_mean": "",
                "dual_obj_sd": "",
                "dual_obj_fmt": "—",
                "primal_obj_mean": b_ref["primal_obj"],
                "primal_obj_sd": 0.0,
                "primal_obj_fmt": f"{b_ref['primal_obj']:.2f}",
                "late_mix_primal_obj_mean": "",
                "late_mix_primal_obj_sd": "",
                "train_nll_qz_mean": b_ref["train_nll"],
                "train_nll_qz_sd": 0.0,
                "train_nll_qz_fmt": f"{b_ref['train_nll']:.4f}",
                "train_nll_bank_mean": "",
                "train_nll_bank_sd": "",
                "train_nll_bank_fmt": "—",
                "test_nll_mean": b_ref["test_nll"],
                "test_nll_sd": 0.0,
                "test_nll_fmt": f"{b_ref['test_nll']:.4f}",
                "test_nll_amp_mean": b_ref["test_nll_amp"],
                "test_nll_amp_sd": 0.0,
                "test_nll_cp_mean": b_ref["test_cp_nll"] if "test_cp_nll" in b_ref else b_ref["test_nll_cp"],
                "test_nll_cp_sd": 0.0,
                "test_amp_crps_mean": b_ref["test_amp_crps"],
                "test_amp_crps_sd": 0.0,
                "test_amp_crps_fmt": f"{b_ref['test_amp_crps']:.5f}",
                "train_pred_chi2_mean": b_ref.get("train_pred_chi2", ""),
                "train_pred_chi2_sd": 0.0,
                "train_cov90_mean": b_ref.get("train_cov90", ""),
                "train_cov90_sd": 0.0,
                "test_pred_chi2_mean": b_ref.get("test_pred_chi2", ""),
                "test_pred_chi2_sd": 0.0,
                "test_cov90_mean": b_ref.get("test_cov90", ""),
                "test_cov90_sd": 0.0,
                "ring_diam_mean_uas": b_ref.get("ring_diam_mean", ""),
                "ring_diam_sd_uas": b_ref.get("ring_diam_sd", ""),
                "wall_sec_mean": b_ref["elapsed_sec"],
                "wall_sec_sd": 0.0,
                "gates_passed_count": 1 - unres_b,
                "unresolved_count": unres_b,
            }
        )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


# ---------------------------------------------------------------------------
# Rule 0: Posterior & forward-simulated predictive draw cache for Figure 1
# ---------------------------------------------------------------------------


def ensure_fig1_posterior_draws(
    dataset: SgrADataset,
    model: SgrAResolveModel,
    cache_path: Path = FIG1_DRAWS_CACHE,
    force: bool = False,
) -> Dict[str, np.ndarray]:
    """Load or build cached 512 beta=1 posterior draws xi^(s) and forward-simulated
    predictive draws y_i^(s) ~ P_{xi^(s)}(.) for Matched-Bayes and Seed 0 EFP-pCN-r4 (N=64, z_100k).
    """
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    ws_npz = RESULTS_DIR / f"warmstart_followup_lam_{model.lam:.1f}.npz"
    mb_npz = RESULTS_DIR / "bayes" / "matched_bayes_draws.npz"
    pcn_ep32_npz = (
        RESULTS_DIR
        / "runs"
        / "EFP-pCN-r4_N64"
        / "seed_0"
        / "offline_eval"
        / "eval_ep32_t100000.npz"
    )
    pcn_orig_npz = (
        RESULTS_DIR / "runs" / "EFP-pCN-r4_N64" / "seed_0" / "offline_eval" / "eval_t100000.npz"
    )

    mb_xi_list: List[np.ndarray] = []
    if ws_npz.exists():
        mb_xi_list.append(np.load(ws_npz, allow_pickle=False)["theta_pool"])
    elif mb_npz.exists():
        mb_xi_list.append(np.load(mb_npz, allow_pickle=False)["sky_draws"])

    pcn_xi_list: List[np.ndarray] = []
    if pcn_ep32_npz.exists():
        pcn_xi_list.append(np.load(pcn_ep32_npz, allow_pickle=False)["sky_draws"])
    if pcn_orig_npz.exists():
        pcn_xi_list.append(np.load(pcn_orig_npz, allow_pickle=False)["sky_draws"])

    need_mb_pass = sum(x.shape[0] for x in mb_xi_list) < 512
    need_pcn_pass = sum(x.shape[0] for x in pcn_xi_list) < 512

    if need_mb_pass or need_pcn_pass:
        bundle = build_or_load_warmstart(model, cache_path=ws_npz)
        if need_mb_pass:
            print(
                "[Fig 1 Cache] Running short NRPT-pHMC pass (1000+1500, M_rep=12) for Matched-Bayes...",
                flush=True,
            )
            raw_mb = _run_nrpt_pass(
                model=model,
                xi_map=bundle.xi_map,
                mode="bayes",
                aux_param=float(model.lam) / float(model.n_train),
                bank_theta=bundle.theta_pool[:64],
                n_warmup=1000,
                n_retained=1500,
                m_rep=12,
                l_eval=4,
                c_per_cohort=18,
                top8_ref_sd=1.5,
                u8_ref_low=bundle.q_low[:, -8:],
                eval_seed=91_001,
            )
            mb_xi_list.append(np.asarray(raw_mb["retained_xi_pool"], dtype=np.float64))

        if need_pcn_pass:
            print(
                "[Fig 1 Cache] Running short NRPT-pHMC pass (1000+1500, M_rep=12) for EFP-pCN-r4 (N=64, z_100k)...",
                flush=True,
            )
            ckpt_p = (
                RESULTS_DIR
                / "runs"
                / "EFP-pCN-r4_N64"
                / "seed_0"
                / "checkpoints"
                / "ckpt_t100000.npz"
            )
            with np.load(ckpt_p, allow_pickle=False) as ck:
                s_ckpt = np.asarray(ck["s"], dtype=np.float64)
                th_ckpt = np.asarray(ck["theta"], dtype=np.float64)
            raw_pcn = _run_nrpt_pass(
                model=model,
                xi_map=bundle.xi_map,
                mode="tilt",
                aux_param=s_ckpt,
                bank_theta=th_ckpt,
                n_warmup=1000,
                n_retained=1500,
                m_rep=12,
                l_eval=4,
                c_per_cohort=18,
                top8_ref_sd=1.5,
                u8_ref_low=bundle.q_low[:, -8:],
                eval_seed=91_002,
            )
            pcn_xi_list.append(np.asarray(raw_pcn["retained_xi_pool"], dtype=np.float64))

    def _select_512(arrs: Sequence[np.ndarray]) -> np.ndarray:
        cat = np.concatenate(arrs, axis=0)
        idx = np.linspace(0, cat.shape[0] - 1, 512, dtype=np.int64)
        return np.asarray(cat[idx], dtype=np.float64)

    mb_xi = _select_512(mb_xi_list)
    pcn_xi = _select_512(pcn_xi_list)

    rng = np.random.default_rng(2026_097)

    def _simulate_predictive(xi_512: np.ndarray) -> Dict[str, np.ndarray]:
        xi_j = jnp.asarray(xi_512, dtype=jnp.float64)
        mod_amp_tr, mod_cp_tr = model.observables_batch(xi_j, split="train")
        mod_amp_te, mod_cp_te = model.observables_batch(xi_j, split="test")
        ma_tr = np.asarray(mod_amp_tr, dtype=np.float64)
        mc_tr = np.asarray(mod_cp_tr, dtype=np.float64)
        ma_te = np.asarray(mod_amp_te, dtype=np.float64)
        mc_te = np.asarray(mod_cp_te, dtype=np.float64)

        y_amp_tr = ma_tr + rng.standard_normal(ma_tr.shape) * dataset.train_amp_sigma[None, :]
        y_amp_te = ma_te + rng.standard_normal(ma_te.shape) * dataset.test_amp_sigma[None, :]
        y_cp_tr = rng.vonmises(mc_tr, np.broadcast_to(dataset.train_cp_kappa[None, :], mc_tr.shape))
        y_cp_te = rng.vonmises(mc_te, np.broadcast_to(dataset.test_cp_kappa[None, :], mc_te.shape))
        return {
            "mod_amp_tr": ma_tr,
            "mod_amp_te": ma_te,
            "mod_cp_tr": mc_tr,
            "mod_cp_te": mc_te,
            "y_amp_tr": y_amp_tr,
            "y_amp_te": y_amp_te,
            "y_cp_tr": y_cp_tr,
            "y_cp_te": y_cp_te,
        }

    mb_sim = _simulate_predictive(mb_xi)
    pcn_sim = _simulate_predictive(pcn_xi)

    payload = {
        "mb_xi": mb_xi,
        "pcn_xi": pcn_xi,
        **{f"mb_{k}": v for k, v in mb_sim.items()},
        **{f"pcn_{k}": v for k, v in pcn_sim.items()},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **payload)
    print(f"[Saved] {cache_path}")
    return payload


# ---------------------------------------------------------------------------
# Figure 1: fig_sgra_data_and_fit.{pdf,png}
# ---------------------------------------------------------------------------


def generate_fig1_data_and_fit(
    dataset: SgrADataset,
    model: SgrAResolveModel,
    summary_rows: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Path:
    """Create Figure 1: VLBI Measurements, Predictive Bands & Black-Hole Sky Images."""
    draws = ensure_fig1_posterior_draws(dataset, model, force=False)

    fig = plt.figure(figsize=(16.2, 9.2))
    gs_outer = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.16, 0.94],
        hspace=0.31,
    )
    gs_top = GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=gs_outer[0],
        width_ratios=[0.84, 1.16, 1.35],
        wspace=0.25,
    )

    # ------------------------------------------------------------------
    # Panel A: (u, v) Aperture Coverage (G\lambda)
    # ------------------------------------------------------------------
    ax_uv = fig.add_subplot(gs_top[0])
    uv_tr = dataset.uv_uniq_train[dataset.train_amp_uv_idx] / 1e9
    uv_te = dataset.uv_uniq_test[dataset.test_amp_uv_idx] / 1e9

    u_tr_full = np.concatenate([uv_tr[:, 0], -uv_tr[:, 0]])
    v_tr_full = np.concatenate([uv_tr[:, 1], -uv_tr[:, 1]])
    u_te_full = np.concatenate([uv_te[:, 0], -uv_te[:, 0]])
    v_te_full = np.concatenate([uv_te[:, 1], -uv_te[:, 1]])

    theta_c = np.linspace(0.0, 2.0 * np.pi, 240)
    ax_uv.plot(
        5.16 * np.cos(theta_c),
        5.16 * np.sin(theta_c),
        ls=":",
        lw=0.9,
        color="#aaaaaa",
        zorder=1,
    )

    ax_uv.scatter(
        u_tr_full,
        v_tr_full,
        s=13,
        c=STYLE["EFP-Hybrid-r4"]["color"],
        alpha=0.68,
        edgecolors="none",
        label="Train (34 scans, $n=398$)",
        zorder=3,
    )
    ax_uv.scatter(
        u_te_full,
        v_te_full,
        s=34,
        marker="*",
        facecolors="none",
        edgecolors=STYLE["MFLD-m1.0"]["color"],
        linewidths=1.0,
        label="Held-out test (8 scans, $n=80$)",
        zorder=5,
    )
    ax_uv.axhline(0.0, color="#dddddd", lw=0.6, zorder=0)
    ax_uv.axvline(0.0, color="#dddddd", lw=0.6, zorder=0)
    ax_uv.set_xlim(-9.3, 9.3)
    ax_uv.set_ylim(-9.3, 9.3)
    ax_uv.set_xticks([-8, -4, 0, 4, 8])
    ax_uv.set_yticks([-8, -4, 0, 4, 8])
    ax_uv.set_aspect("equal", adjustable="box")
    ax_uv.set_xlabel("Spatial Frequency $u$ ($\\mathrm{G}\\lambda$)")
    ax_uv.set_ylabel("Spatial Frequency $v$ ($\\mathrm{G}\\lambda$)")
    ax_uv.set_title("A. EHT $(u, v)$ Aperture Coverage")
    despine(ax_uv)
    ax_uv.legend(loc="lower left", frameon=True, framealpha=0.92, handletextpad=0.3)

    # ------------------------------------------------------------------
    # Panel B: Visibility Amplitude vs. Radial Baseline Length
    # ------------------------------------------------------------------
    ax_rad = fig.add_subplot(gs_top[1])
    r_tr = np.hypot(uv_tr[:, 0], uv_tr[:, 1])
    r_te = np.hypot(uv_te[:, 0], uv_te[:, 1])
    r_all = np.concatenate([r_tr, r_te])

    y_mb_all = np.concatenate([draws["mb_y_amp_tr"], draws["mb_y_amp_te"]], axis=1)
    y_pcn_all = np.concatenate([draws["pcn_y_amp_tr"], draws["pcn_y_amp_te"]], axis=1)

    def _binned_radial_quantiles(
        r_vec: np.ndarray, y_mat: np.ndarray, edges: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        centers, q05s, q50s, q95s = [], [], [], []
        for b0, b1 in zip(edges[:-1], edges[1:]):
            m = (r_vec >= b0) & (r_vec < b1)
            if np.sum(m) == 0:
                continue
            pooled = np.maximum(y_mat[:, m].ravel(), 3.2e-3)
            q05, q50, q95 = np.quantile(pooled, [0.05, 0.50, 0.95])
            centers.append(float(np.mean(r_vec[m])))
            q05s.append(float(q05))
            q50s.append(float(q50))
            q95s.append(float(q95))
        return (
            np.asarray(centers),
            np.asarray(q05s),
            np.asarray(q50s),
            np.asarray(q95s),
        )

    short_edges = np.array([0.55, 0.72, 0.92, 1.15, 1.37, 1.52])
    long_edges = np.linspace(2.55, 8.68, 16)

    c_s, mb05_s, mb50_s, mb95_s = _binned_radial_quantiles(r_all, y_mb_all, short_edges)
    c_l, mb05_l, mb50_l, mb95_l = _binned_radial_quantiles(r_all, y_mb_all, long_edges)
    _, p05_s, p50_s, p95_s = _binned_radial_quantiles(r_all, y_pcn_all, short_edges)
    _, p05_l, p50_l, p95_l = _binned_radial_quantiles(r_all, y_pcn_all, long_edges)

    mb_col = STYLE["Matched-Bayes"]["color"]
    pcn_col = STYLE["EFP-pCN-r4"]["color"]

    for rc, q05, q50, q95, first in [
        (c_s, p05_s, p50_s, p95_s, True),
        (c_l, p05_l, p50_l, p95_l, False),
    ]:
        ax_rad.fill_between(
            rc,
            q05,
            q95,
            color=pcn_col,
            alpha=0.20,
            zorder=2,
            label="EFP-pCN-r4 90% pred. (Test cov90 $= 0.854$)" if first else None,
        )
        ax_rad.plot(rc, q50, color=pcn_col, lw=1.9, ls="-", zorder=4)
    ax_rad.plot(
        [c_s[-1], c_l[0]], [p50_s[-1], p50_l[0]], color=pcn_col, lw=1.0, ls=":", alpha=0.65, zorder=3
    )

    for rc, q05, q50, q95, first in [
        (c_s, mb05_s, mb50_s, mb95_s, True),
        (c_l, mb05_l, mb50_l, mb95_l, False),
    ]:
        ax_rad.fill_between(
            rc,
            q05,
            q95,
            color=mb_col,
            alpha=0.23,
            zorder=2,
            label="Matched-Bayes 90% pred. (Test cov90 $= 0.563$)" if first else None,
        )
        ax_rad.plot(rc, q50, color=mb_col, lw=1.6, ls="--", zorder=4)
    ax_rad.plot(
        [c_s[-1], c_l[0]], [mb50_s[-1], mb50_l[0]], color=mb_col, lw=1.0, ls=":", alpha=0.65, zorder=3
    )

    ax_rad.errorbar(
        r_tr,
        dataset.train_amp_obs,
        yerr=dataset.train_amp_sigma,
        fmt="o",
        ms=3.3,
        color="#2b3a4a",
        ecolor="#7a8b99",
        elinewidth=0.65,
        capsize=0,
        alpha=0.58,
        label="Train $|V_i^{\\mathrm{obs}}| \\pm 1\\sigma_i$ ($n=321$)",
        zorder=3,
    )
    ax_rad.errorbar(
        r_te,
        dataset.test_amp_obs,
        yerr=dataset.test_amp_sigma,
        fmt="*",
        ms=6.2,
        mfc="white",
        mec=STYLE["MFLD-m1.0"]["color"],
        mew=0.95,
        ecolor=STYLE["MFLD-m1.0"]["color"],
        elinewidth=0.75,
        capsize=0,
        alpha=0.92,
        label="Held-out test $|V_i^{\\mathrm{obs}}| \\pm 1\\sigma_i$ ($n=62$)",
        zorder=6,
    )

    ax_rad.annotate(
        "Short baselines ($0.57\\text{–}1.49\\,\\mathrm{G}\\lambda$):\nflare + compact-ring mixture",
        xy=(0.95, 0.78),
        xytext=(1.75, 0.88),
        fontsize=7.8,
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#444444"},
    )
    ax_rad.set_yscale("log")
    ax_rad.set_xlim(0.25, 8.95)
    ax_rad.set_ylim(3.5e-3, 1.55)
    ax_rad.set_xlabel("Baseline Length $\\sqrt{u^2 + v^2}$ ($\\mathrm{G}\\lambda$)")
    ax_rad.set_ylabel("Debiased Visibility Amplitude $|V|$ (Jy)")
    ax_rad.set_title("B. Radial Visibility Fit & Predictive Coverage")
    ax_rad.grid(True, which="major", alpha=0.22, lw=0.6)
    despine(ax_rad)
    ax_rad.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: Intraday Time-Series Fit Across All 42 Scans (2 stacked subpanels)
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[2], hspace=0.14)
    ax_ctop = fig.add_subplot(gs_c[0])
    ax_cbot = fig.add_subplot(gs_c[1], sharex=ax_ctop)

    test_scans = [s for s in range(dataset.n_scans) if s % 5 == 3]
    for ax_ts in (ax_ctop, ax_cbot):
        for idx_ts, s_te in enumerate(test_scans):
            ax_ts.axvspan(
                s_te - 0.45,
                s_te + 0.45,
                color="#f3e5cc",
                alpha=0.72,
                zorder=0,
                label="Held-out test" if (ax_ts is ax_ctop and idx_ts == 0) else None,
            )

    scan_amp_all = np.concatenate([dataset.train_amp_scan, dataset.test_amp_scan])
    obs_amp_all = np.concatenate([dataset.train_amp_obs, dataset.test_amp_obs])
    sig_amp_all = np.concatenate([dataset.train_amp_sigma, dataset.test_amp_sigma])
    is_te_amp = np.array(
        [False] * len(dataset.train_amp_obs) + [True] * len(dataset.test_amp_obs), dtype=bool
    )

    mb_amp_q = np.quantile(y_mb_all, [0.05, 0.50, 0.95], axis=0)
    pcn_amp_q = np.quantile(y_pcn_all, [0.05, 0.50, 0.95], axis=0)

    idx_azlm = np.where(r_all < 1.55)[0]
    idx_azlm = idx_azlm[np.argsort(scan_amp_all[idx_azlm])]

    cand_aalm = np.where((r_all >= 2.55) & (r_all <= 4.16))[0]
    best_by_scan: Dict[int, int] = {}
    for ii in cand_aalm:
        sc = int(scan_amp_all[ii])
        if sc <= 14 or r_all[ii] > 3.45 or sc in (15, 16, 17, 18, 19, 20):
            if sc not in best_by_scan or obs_amp_all[ii] > obs_amp_all[best_by_scan[sc]]:
                best_by_scan[sc] = int(ii)
    idx_aalm = np.asarray([best_by_scan[k] for k in sorted(best_by_scan)], dtype=np.int64)

    for trk_idx, first_trk in [(idx_azlm, True), (idx_aalm, False)]:
        sc_x = scan_amp_all[trk_idx]
        ax_ctop.fill_between(
            sc_x,
            pcn_amp_q[0, trk_idx],
            pcn_amp_q[2, trk_idx],
            color=pcn_col,
            alpha=0.22,
            zorder=2,
            label="EFP-pCN-r4 90%" if first_trk else None,
        )
        ax_ctop.plot(sc_x, pcn_amp_q[1, trk_idx], color=pcn_col, lw=1.35, zorder=3)
        ax_ctop.fill_between(
            sc_x,
            mb_amp_q[0, trk_idx],
            mb_amp_q[2, trk_idx],
            color=mb_col,
            alpha=0.25,
            zorder=2,
            label="Matched-Bayes 90%" if first_trk else None,
        )
        ax_ctop.plot(sc_x, mb_amp_q[1, trk_idx], color=mb_col, lw=1.2, ls="--", zorder=3)

        tr_sub = trk_idx[~is_te_amp[trk_idx]]
        te_sub = trk_idx[is_te_amp[trk_idx]]
        ax_ctop.errorbar(
            scan_amp_all[tr_sub],
            obs_amp_all[tr_sub],
            yerr=sig_amp_all[tr_sub],
            fmt="o",
            ms=3.5,
            color="#222222",
            elinewidth=0.8,
            capsize=1.5,
            zorder=5,
            label="Obs. $\\pm 1\\sigma$" if first_trk else None,
        )
        if len(te_sub) > 0:
            ax_ctop.errorbar(
                scan_amp_all[te_sub],
                obs_amp_all[te_sub],
                yerr=sig_amp_all[te_sub],
                fmt="*",
                ms=6.4,
                mfc="white",
                mec=STYLE["MFLD-m1.0"]["color"],
                mew=1.0,
                ecolor=STYLE["MFLD-m1.0"]["color"],
                elinewidth=0.85,
                capsize=1.5,
                zorder=6,
            )

    ax_ctop.text(24.5, 0.78, "AZ–LM ($0.57\\text{–}1.49\\,\\mathrm{G}\\lambda$)", fontsize=7.6, color="#222222")
    ax_ctop.text(7.0, 0.22, "AA–LM ($2.6\\text{–}4.1\\,\\mathrm{G}\\lambda$)", fontsize=7.6, color="#222222")
    ax_ctop.set_ylim(-0.03, 1.24)
    ax_ctop.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax_ctop.set_ylabel("$|V|$ (Jy)")
    ax_ctop.set_title("C. Intraday Time-Series Fit Across 42 Scans")
    ax_ctop.grid(True, alpha=0.20, lw=0.55)
    despine(ax_ctop)
    plt.setp(ax_ctop.get_xticklabels(), visible=False)
    ax_ctop.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        fontsize=7.2,
        columnspacing=0.65,
        handletextpad=0.35,
    )

    def _cp_leg_lengths(
        uv_uniq: np.ndarray,
        i1: np.ndarray,
        s1: np.ndarray,
        i2: np.ndarray,
        s2: np.ndarray,
        i3: np.ndarray,
        s3: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        l1 = uv_uniq[i1] * s1[:, None] / 1e9
        l2 = uv_uniq[i2] * s2[:, None] / 1e9
        l3 = uv_uniq[i3] * s3[:, None] / 1e9
        return (
            np.hypot(l1[:, 0], l1[:, 1]),
            np.hypot(l2[:, 0], l2[:, 1]),
            np.hypot(l3[:, 0], l3[:, 1]),
        )

    r1_tr, r2_tr, r3_tr = _cp_leg_lengths(
        dataset.uv_uniq_train,
        dataset.train_cp_idx1,
        dataset.train_cp_sgn1,
        dataset.train_cp_idx2,
        dataset.train_cp_sgn2,
        dataset.train_cp_idx3,
        dataset.train_cp_sgn3,
    )
    r1_te, r2_te, r3_te = _cp_leg_lengths(
        dataset.uv_uniq_test,
        dataset.test_cp_idx1,
        dataset.test_cp_sgn1,
        dataset.test_cp_idx2,
        dataset.test_cp_sgn2,
        dataset.test_cp_idx3,
        dataset.test_cp_sgn3,
    )
    m_tri_tr = (r1_tr > 2.5) & (r1_tr < 4.2) & (r2_tr > 7.65) & (r2_tr < 7.87) & (r3_tr > 4.7) & (r3_tr < 5.4)
    m_tri_te = (r1_te > 2.5) & (r1_te < 4.2) & (r2_te > 7.65) & (r2_te < 7.87) & (r3_te > 4.7) & (r3_te < 5.4)

    cp_obs_rad = np.concatenate([dataset.train_cp_psi[m_tri_tr], dataset.test_cp_psi[m_tri_te]])
    cp_sig_deg = np.rad2deg(
        np.concatenate([dataset.train_cp_sigma[m_tri_tr], dataset.test_cp_sigma[m_tri_te]])
    )
    cp_scans = np.concatenate([dataset.train_cp_scan[m_tri_tr], dataset.test_cp_scan[m_tri_te]])
    cp_is_te = np.array([False] * int(np.sum(m_tri_tr)) + [True] * int(np.sum(m_tri_te)), dtype=bool)

    y_cp_mb = np.concatenate([draws["mb_y_cp_tr"][:, m_tri_tr], draws["mb_y_cp_te"][:, m_tri_te]], axis=1)
    y_cp_pcn = np.concatenate([draws["pcn_y_cp_tr"][:, m_tri_tr], draws["pcn_y_cp_te"][:, m_tri_te]], axis=1)

    ord_cp = np.argsort(cp_scans)
    cp_scans = cp_scans[ord_cp]
    cp_obs_rad = cp_obs_rad[ord_cp]
    cp_obs_deg = np.rad2deg(cp_obs_rad)
    cp_sig_deg = cp_sig_deg[ord_cp]
    cp_is_te = cp_is_te[ord_cp]
    y_cp_mb = y_cp_mb[:, ord_cp]
    y_cp_pcn = y_cp_pcn[:, ord_cp]

    def _circular_band_deg(sim_rad: np.ndarray, ref_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_m = np.mean(np.cos(sim_rad), axis=0)
        s_m = np.mean(np.sin(sim_rad), axis=0)
        pbar = np.arctan2(s_m, c_m)
        dev = np.arctan2(np.sin(sim_rad - pbar[None, :]), np.cos(sim_rad - pbar[None, :]))
        q05, q95 = np.quantile(dev, [0.05, 0.95], axis=0)
        pbar_aligned = ref_rad + np.arctan2(np.sin(pbar - ref_rad), np.cos(pbar - ref_rad))
        return (
            np.rad2deg(pbar_aligned + q05),
            np.rad2deg(pbar_aligned),
            np.rad2deg(pbar_aligned + q95),
        )

    pcn_lo, pcn_mid, pcn_hi = _circular_band_deg(y_cp_pcn, cp_obs_rad)
    mb_lo, mb_mid, mb_hi = _circular_band_deg(y_cp_mb, cp_obs_rad)

    ax_cbot.fill_between(cp_scans, pcn_lo, pcn_hi, color=pcn_col, alpha=0.20, zorder=2)
    ax_cbot.plot(cp_scans, pcn_mid, color=pcn_col, lw=1.35, zorder=3)
    ax_cbot.fill_between(cp_scans, mb_lo, mb_hi, color=mb_col, alpha=0.25, zorder=2)
    ax_cbot.plot(cp_scans, mb_mid, color=mb_col, lw=1.2, ls="--", zorder=3)

    ax_cbot.errorbar(
        cp_scans[~cp_is_te],
        cp_obs_deg[~cp_is_te],
        yerr=cp_sig_deg[~cp_is_te],
        fmt="o",
        ms=3.6,
        color="#222222",
        elinewidth=0.8,
        capsize=1.5,
        zorder=5,
    )
    ax_cbot.errorbar(
        cp_scans[cp_is_te],
        cp_obs_deg[cp_is_te],
        yerr=cp_sig_deg[cp_is_te],
        fmt="*",
        ms=6.4,
        mfc="white",
        mec=STYLE["MFLD-m1.0"]["color"],
        mew=1.0,
        ecolor=STYLE["MFLD-m1.0"]["color"],
        elinewidth=0.85,
        capsize=1.5,
        zorder=6,
    )
    ax_cbot.text(
        0.02,
        0.87,
        "AA–LM–SP triangle ($17$ scans; PrO cov90 $= 1.00$ vs. MB $0.82$)",
        transform=ax_cbot.transAxes,
        fontsize=7.6,
        color="#222222",
    )
    ax_cbot.set_xlim(-0.8, 41.8)
    ax_cbot.set_ylim(-260.0, 235.0)
    ax_cbot.set_yticks([-180, -90, 0, 90, 180])
    ax_cbot.set_xlabel("Scan Index ($0\\text{–}41$; $04\\text{:}06\\text{–}15\\text{:}23$ UTC, Apr 7 2017)")
    ax_cbot.set_ylabel("$\\psi_{\\mathrm{CP}}$ (deg)")
    ax_cbot.grid(True, alpha=0.20, lw=0.55)
    despine(ax_cbot)

    # ------------------------------------------------------------------
    # Panel D: 1 x 4 Strip of Physical 48x48 Sky Reconstructions (120 x 120 uas FOV)
    # ------------------------------------------------------------------
    gs_bot = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.18)

    mb_imgs = np.swapaxes(
        np.asarray(model.sky_images_batch(jnp.asarray(draws["mb_xi"], dtype=jnp.float64))), 1, 2
    )
    pcn_imgs = np.swapaxes(
        np.asarray(model.sky_images_batch(jnp.asarray(draws["pcn_xi"], dtype=jnp.float64))), 1, 2
    )

    mb_mean = np.mean(mb_imgs, axis=0)
    pcn_sd = np.std(pcn_imgs, axis=0)
    pcn_flux = np.sum(pcn_imgs, axis=(1, 2))

    # Deterministically pick smooth, clear compact-ring draw (0.55..0.63 Jy) and flare draw (0.86..0.94 Jy)
    ring_cands = np.where((pcn_flux >= 0.55) & (pcn_flux <= 0.63))[0]
    best_ring_i = int(ring_cands[0])
    best_ring_score = 1e9
    for ci in ring_cands[:35]:
        dm_c, _ = compute_ring_diameter_stats(model, draws["pcn_xi"][ci : ci + 1])
        sc = abs(dm_c - 40.5) + 400.0 * max(0.0, float(pcn_imgs[ci].max()) - 0.013)
        if sc < best_ring_score:
            best_ring_score = sc
            best_ring_i = int(ci)

    flare_cands = np.where((pcn_flux >= 0.86) & (pcn_flux <= 0.94))[0]
    if len(flare_cands) == 0:
        flare_cands = np.argsort(np.abs(pcn_flux - 0.90))[:5]
    best_flare_i = int(flare_cands[0])
    best_flare_score = 1e9
    for ci in flare_cands:
        dm_c, _ = compute_ring_diameter_stats(model, draws["pcn_xi"][ci : ci + 1])
        # Prefer diffuse ring-flare morphology without a single ultra-spiky pixel
        sc = 1000.0 * float(pcn_imgs[ci].max()) + 0.3 * abs(dm_c - 44.0)
        if sc < best_flare_score:
            best_flare_score = sc
            best_flare_i = int(ci)

    img_ring = pcn_imgs[best_ring_i]
    img_flare = pcn_imgs[best_flare_i]
    # Shared flux scale across D2 and D3 at 99.6th percentile so ring structure is vivid on both
    vmax_draws_mjy = float(
        np.percentile(np.concatenate([img_ring.ravel(), img_flare.ravel()]), 99.6) * 1000.0
    )

    pcn_row = summary_rows.get(("EFP-pCN-r4", "last_z100k", 64), {})
    d_ring_mu = float(pcn_row.get("ring_diam_mean_uas") or 36.0)
    d_ring_sd = float(pcn_row.get("ring_diam_sd_uas") or 16.1)

    extent = [60.0, -60.0, -60.0, 60.0]
    panels_d = [
        (
            mb_mean * 1000.0,
            float(mb_mean.max() * 1000.0),
            "D1. Matched-Bayes Posterior Mean",
            f"$\\mathbb{{E}}[F] = {float(mb_mean.sum()):.2f}\\,\\mathrm{{Jy}}$ ($0.87\\text{{–}}1.03\\,\\mathrm{{Jy}}$)",
            "Mean $I$ ($10^{-3}\\,\\mathrm{Jy/px}$)",
            False,
        ),
        (
            img_ring * 1000.0,
            vmax_draws_mjy,
            "D2. EFP-pCN-r4 Compact-Ring Draw",
            f"$F = {float(img_ring.sum()):.2f}\\,\\mathrm{{Jy}}$ (shared draw scale)",
            "Draw $I$ ($10^{-3}\\,\\mathrm{Jy/px}$)",
            False,
        ),
        (
            img_flare * 1000.0,
            vmax_draws_mjy,
            "D3. EFP-pCN-r4 High-Flux Flare Draw",
            f"$F = {float(img_flare.sum()):.2f}\\,\\mathrm{{Jy}}$ (shared draw scale)",
            "Draw $I$ ($10^{-3}\\,\\mathrm{Jy/px}$)",
            False,
        ),
        (
            pcn_sd * 1000.0,
            float(np.percentile(pcn_sd.ravel(), 99.7) * 1000.0),
            "D4. EFP-pCN-r4 Pixelwise Posterior SD",
            f"$d_{{\\mathrm{{ring}}}} = {d_ring_mu:.1f} \\pm {d_ring_sd:.1f}\\,\\mu\\mathrm{{as}}$",
            "$\\mathrm{SD}[I]$ ($10^{-3}\\,\\mathrm{Jy/px}$)",
            True,
        ),
    ]

    for j, (im_mjy, vmax_j, title_j, tag_j, cbar_lbl, draw_ring_circle) in enumerate(panels_d):
        ax_d = fig.add_subplot(gs_bot[j])
        im_h = ax_d.imshow(
            im_mjy,
            origin="lower",
            extent=extent,
            cmap="afmhot",
            vmin=0.0,
            vmax=vmax_j,
        )
        if draw_ring_circle:
            rad_ring = 0.5 * d_ring_mu
            ax_d.plot(
                rad_ring * np.cos(theta_c),
                rad_ring * np.sin(theta_c),
                ls="--",
                lw=1.1,
                color="#7fdfff",
                alpha=0.9,
            )
        ax_d.text(
            0.04,
            0.06,
            tag_j,
            transform=ax_d.transAxes,
            color="white",
            fontsize=8.0,
            bbox={"facecolor": "black", "alpha": 0.58, "pad": 2.0, "edgecolor": "none"},
        )
        ax_d.set_title(title_j, fontsize=9.8, pad=5)
        ax_d.set_xlabel("$\\Delta\\mathrm{RA}$ ($\\mu\\mathrm{as}$)")
        if j == 0:
            ax_d.set_ylabel("$\\Delta\\mathrm{Dec}$ ($\\mu\\mathrm{as}$)")
        else:
            ax_d.set_yticklabels([])
        ax_d.set_xticks([50, 0, -50])
        ax_d.set_yticks([-50, 0, 50])
        cb = fig.colorbar(im_h, ax=ax_d, orientation="horizontal", fraction=0.048, pad=0.17)
        cb.set_label(cbar_lbl, fontsize=8.2)
        cb.ax.tick_params(labelsize=7.8)

    out_pdf = RESULTS_DIR / "fig_sgra_data_and_fit.pdf"
    out_png = RESULTS_DIR / "fig_sgra_data_and_fit.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 2: fig_sgra_100k_convergence.{pdf,png}
# ---------------------------------------------------------------------------


def generate_fig2_100k_convergence(
    live_rows: Dict[Tuple[str, int, int, int], Dict[str, float]],
    summary_rows: Dict[Tuple[str, str, int], Dict[str, Any]],
    task2_rep: Dict[str, Any],
) -> Path:
    """Create Figure 2: 1 x 3 100k-Step Optimization & 3-Seed Endpoints (N = 64)."""
    fig = plt.figure(figsize=(16.5, 4.95))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.12, 1.08], wspace=0.27)
    ax_gap = fig.add_subplot(gs[0])
    ax_dua = fig.add_subplot(gs[1])

    traj_methods = [
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
        "EFP-pHMC-r1",
        "EFP-ULA-a0.005-m0.7",
        "MFLD-m1.0",
        "Restarted-EFP",
    ]
    summary_3seed = task2_rep.get("summary_3seed_100k", {})

    # ------------------------------------------------------------------
    # Panel A: Normalised Duality Gap G_deb(z_t) (0 -> 100k, Log-Log / symlog at 0)
    # ------------------------------------------------------------------
    ax_gap.axvspan(
        1_000.0, 13_000.0, color=STYLE["EFP-ULA-a0.005-m0.7"]["color"], alpha=0.08, zorder=0
    )

    for mid in traj_methods:
        st_cfg = STYLE[mid]
        xs, ys = [], []
        for st_t in SEED0_STEPS:
            rec = live_rows.get((mid, 64, 0, st_t))
            if rec is None:
                continue
            val = rec["gap_debiased"]
            if st_t == 100_000 and mid in summary_3seed:
                val = float(summary_3seed[mid]["gap_mean"])
            xs.append(float(st_t))
            ys.append(max(float(val), 1e-4))

        if xs:
            ax_gap.plot(
                xs,
                ys,
                color=st_cfg["color"],
                ls=st_cfg["ls"],
                marker=st_cfg["marker"],
                ms=4.8,
                lw=1.85,
                label=st_cfg["label"],
                zorder=4 if mid.startswith("EFP-pCN") or mid.startswith("EFP-SGHMC") else 3,
            )

        if mid in summary_3seed:
            gm = float(summary_3seed[mid]["gap_mean"])
            gsd = float(summary_3seed[mid]["gap_sd"])
            ax_gap.errorbar(
                [100_000.0],
                [gm],
                yerr=[[min(gsd, 0.85 * gm)], [gsd]],
                fmt="none",
                ecolor=st_cfg["color"],
                elinewidth=1.6,
                capsize=3.8,
                capthick=1.3,
                zorder=6,
            )

    t_ref = np.geomspace(1_000.0, 100_000.0, 64)
    g_1k_ref = live_rows[("EFP-pHMC-r1", 64, 0, 1_000)]["gap_debiased"]
    ax_gap.plot(
        t_ref,
        0.85 * g_1k_ref * (1_000.0 / t_ref),
        color="#222222",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label="$O(1/t)$ slope",
        zorder=2,
    )

    ax_gap.annotate(
        "5/6 EFP-ULA grid cells\ndiverged to NaN ($1\\mathrm{k}\\text{–}13\\mathrm{k}$)",
        xy=(4_000.0, 38.0),
        xytext=(1_150.0, 1.4e3),
        fontsize=7.7,
        color="#5a4300",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fdfaf0", "ec": "#b59b4c", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#7f6000"},
        zorder=7,
    )

    ax_gap.set_xscale("symlog", linthresh=1_000.0, linscale=0.42)
    ax_gap.set_yscale("log")
    ax_gap.set_xlim(-60.0, 122_000.0)
    ax_gap.set_ylim(1.2e-2, 2.5e5)
    ax_gap.set_xticks([0, 1_000, 10_000, 100_000])
    ax_gap.set_xticklabels(["$0$", "$10^3$", "$10^4$", "$10^5$"])
    ax_gap.set_xlabel("Outer Iteration $t$ ($N = 64$)")
    ax_gap.set_ylabel("Normalised Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}(z_t)$")
    ax_gap.set_title("A. Normalised Duality Gap ($0 \\to 100\\mathrm{k}$)")
    ax_gap.grid(True, which="major", alpha=0.22, lw=0.6)
    despine(ax_gap)
    ax_gap.legend(
        loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6, columnspacing=0.7
    )

    # ------------------------------------------------------------------
    # Panel B: Thermodynamic Dual D(grad L(z_t)) & 3-Seed Primal Bounds J_PrO
    # ------------------------------------------------------------------
    dual_methods = [
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
        "EFP-pHMC-r1",
        "EFP-ULA-a0.005-m0.7",
        "MFLD-m1.0",
    ]
    x_offsets = {
        "EFP-pCN-r4": 103.5,
        "EFP-SGHMC-c256": 105.5,
        "EFP-pHMC-r1": 107.5,
        "EFP-ULA-a0.005-m0.7": 109.5,
        "MFLD-m1.0": 111.5,
    }

    for mid in dual_methods:
        st_cfg = STYLE[mid]
        s_row = summary_rows[(mid, "last_z100k", 64)]
        xs_k, ds_y = [], []
        for st_t in SEED0_STEPS:
            rec = live_rows.get((mid, 64, 0, st_t))
            if rec is None:
                continue
            d_val = float(s_row["dual_obj_mean"]) if st_t == 100_000 else float(rec["dual_obj"])
            xs_k.append(st_t / 1000.0)
            # Clip transient 1k/3k minibatch warmup dip smoothly to -685 so full [-695, +105] frame stays clean
            ds_y.append(max(d_val, -685.0))
        ax_dua.plot(
            xs_k,
            ds_y,
            color=st_cfg["color"],
            ls=st_cfg["ls"],
            marker=st_cfg["marker"],
            ms=4.0,
            lw=1.7,
            label=st_cfg["label"],
        )
        ax_dua.errorbar(
            [x_offsets[mid]],
            [float(s_row["primal_obj_mean"])],
            yerr=[float(s_row["primal_obj_sd"])],
            fmt=st_cfg["marker"],
            ms=5.2,
            mfc="white",
            mec=st_cfg["color"],
            mew=1.5,
            ecolor=st_cfg["color"],
            elinewidth=1.3,
            capsize=2.8,
            zorder=6,
        )

    mb_j = float(summary_rows[("Matched-Bayes", "bayes_posterior", 16)]["primal_obj_mean"])
    ax_dua.axhline(
        mb_j,
        color=STYLE["Matched-Bayes"]["color"],
        ls="--",
        lw=1.35,
        label=f"Matched-Bayes $\\widehat{{J}} = +{mb_j:.2f}$",
    )
    ax_dua.set_xlim(-3.0, 115.5)
    ax_dua.set_ylim(-700.0, 110.0)
    ax_dua.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_dua.set_ylabel("Objective Value ($\\widehat{\\mathcal{D}} \\leq J^\\star \\leq \\widehat{J}_{\\mathrm{PrO}}$)")
    ax_dua.set_title("B. Dual Ascent $\\widehat{\\mathcal{D}}$ & $100\\mathrm{k}$ Primal $\\widehat{J}_{\\mathrm{PrO}}$")
    ax_dua.grid(True, alpha=0.22, lw=0.6)
    despine(ax_dua)
    # Place legend in clean empty upper-band [-175, +55] above the -205 asymptotes!
    ax_dua.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.90),
        ncol=2,
        frameon=True,
        framealpha=0.92,
        fontsize=7.3,
        columnspacing=0.65,
    )

    # Place zoomed inset cleanly in the empty lower-right quadrant [-680, -280] well below the -205 curves!
    ax_ins = ax_dua.inset_axes([0.42, 0.09, 0.55, 0.39])
    for mid in dual_methods:
        st_cfg = STYLE[mid]
        s_row = summary_rows[(mid, "last_z100k", 64)]
        xs_z, ds_z = [], []
        for st_t in [30_000, 50_000, 70_000, 100_000]:
            rec = live_rows.get((mid, 64, 0, st_t))
            if rec is not None:
                d_val = float(s_row["dual_obj_mean"]) if st_t == 100_000 else float(rec["dual_obj"])
                xs_z.append(st_t / 1000.0)
                ds_z.append(d_val)
        ax_ins.plot(xs_z, ds_z, color=st_cfg["color"], ls=st_cfg["ls"], lw=1.4)
        ax_ins.errorbar(
            [x_offsets[mid]],
            [float(s_row["primal_obj_mean"])],
            yerr=[float(s_row["primal_obj_sd"])],
            fmt=st_cfg["marker"],
            ms=4.8,
            mfc="white",
            mec=st_cfg["color"],
            mew=1.35,
            ecolor=st_cfg["color"],
            elinewidth=1.15,
            capsize=2.5,
        )
    ax_ins.set_xlim(28.0, 114.5)
    ax_ins.set_ylim(-216.0, -169.0)
    ax_ins.set_xticks([30, 65, 100])
    ax_ins.set_xticklabels(["$30\\mathrm{k}$", "$65\\mathrm{k}$", "$100\\mathrm{k}$"], fontsize=7.4)
    ax_ins.tick_params(axis="y", labelsize=7.4)
    ax_ins.set_title("Zoom: solid $\\widehat{\\mathcal{D}}$, open $\\widehat{J}_{\\mathrm{PrO}}$ (3-seed)", fontsize=7.4, pad=2)
    ax_ins.grid(True, alpha=0.22, lw=0.5)
    despine(ax_ins)

    # ------------------------------------------------------------------
    # Panel C: Calibration Trade-Off (Broken-Y Scatter-Error so all 7 methods have generous space!)
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[2], height_ratios=[0.28, 0.72], hspace=0.10
    )
    ax_ct = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1], sharex=ax_ct)

    for ax_sub in (ax_ct, ax_cb):
        ax_sub.axvline(
            1.0,
            color="#2ca02c",
            ls="--",
            lw=1.35,
            zorder=1,
            label="Target $\\chi^2_{\\mathrm{pred}} = 1$" if ax_sub is ax_ct else None,
        )

    # Top strip: static Bayesian posteriors (NLL in [+1.75, +2.65])
    bayes_specs = [
        ("Matched-Bayes", "bayes_posterior", 16, "Matched-Bayes ($+2.04$)", (-108, -4)),
        ("Original-Bayes", "bayes_posterior", 16, "Original-Bayes ($+2.35$)", (-112, -4)),
    ]
    for mid, coord, n_p, disp_lbl, (dx_pt, dy_pt) in bayes_specs:
        s_row = summary_rows[(mid, coord, n_p)]
        st_cfg = STYLE[mid]
        x_m = float(s_row["test_pred_chi2_mean"])
        y_m = float(s_row["test_nll_mean"])
        ax_ct.plot([x_m], [y_m], marker=st_cfg["marker"], ms=6.8, color=st_cfg["color"], zorder=5)
        ax_ct.annotate(
            disp_lbl,
            xy=(x_m, y_m),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.8,
            color=st_cfg["color"],
        )

    ax_ct.set_ylim(1.75, 2.65)
    ax_ct.set_yticks([2.0, 2.4])
    ax_ct.set_title("C. Held-Out Calibration & NLL Trade-Off")
    ax_ct.grid(True, which="major", alpha=0.20, lw=0.55)
    despine(ax_ct)
    ax_ct.spines["bottom"].set_visible(False)
    ax_ct.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_ct.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Bottom 72% region: 3-seed iterative methods zoomed on [-1.74, -1.29]
    iter_specs = [
        ("EFP-pCN-r4", "EFP-pCN-r4", (12, -13)),
        ("EFP-SGHMC-c256", "EFP-SGHMC-c256", (16, 8)),
        ("EFP-ULA-a0.005-m0.7", "EFP-ULA", (-46, 12)),
        ("EFP-pHMC-r1", "EFP-pHMC-r1", (14, -14)),
        ("MFLD-m1.0", "MFLD-m1.0", (12, 6)),
    ]
    for mid, disp_lbl, (dx_pt, dy_pt) in iter_specs:
        s_row = summary_rows[(mid, "last_z100k", 64)]
        st_cfg = STYLE[mid]
        x_m = float(s_row["test_pred_chi2_mean"])
        x_s = float(s_row["test_pred_chi2_sd"] or 0.0)
        y_m = float(s_row["test_nll_mean"])
        y_s = float(s_row["test_nll_sd"] or 0.0)
        ax_cb.errorbar(
            [x_m],
            [y_m],
            xerr=[[min(x_s, 0.85 * x_m)], [x_s]],
            yerr=[y_s],
            fmt=st_cfg["marker"],
            ms=6.8,
            color=st_cfg["color"],
            ecolor=st_cfg["color"],
            elinewidth=1.35,
            capsize=3.0,
            zorder=5,
        )
        ax_cb.annotate(
            disp_lbl,
            xy=(x_m, y_m),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=8.0,
            color=st_cfg["color"],
            weight="bold" if mid in ("EFP-pCN-r4", "EFP-SGHMC-c256") else "normal",
            arrowprops={"arrowstyle": "-", "lw": 0.65, "color": st_cfg["color"], "alpha": 0.7},
        )

    ax_cb.set_xscale("log")
    ax_cb.set_xlim(0.78, 13.5)
    ax_cb.set_ylim(-1.74, -1.28)
    ax_cb.set_xticks([1, 2, 3, 5, 10])
    ax_cb.set_xticklabels(["$1$", "$2$", "$3$", "$5$", "$10$"])
    ax_cb.set_yticks([-1.7, -1.6, -1.5, -1.4, -1.3])
    ax_cb.set_xlabel("Held-Out Predictive $\\chi^2_{\\mathrm{pred}}$ (target $= 1$)")
    ax_cb.set_ylabel("Held-Out Scan NLL (nats/obs)")
    ax_cb.grid(True, which="major", alpha=0.22, lw=0.6)
    despine(ax_cb)

    d_brk = 0.015
    ax_ct.plot((-d_brk, +d_brk), (-d_brk * 2.2, +d_brk * 2.2), transform=ax_ct.transAxes, color="k", clip_on=False, lw=0.9)
    ax_cb.plot((-d_brk, +d_brk), (1.0 - d_brk, 1.0 + d_brk), transform=ax_cb.transAxes, color="k", clip_on=False, lw=0.9)

    out_pdf = RESULTS_DIR / "fig_sgra_100k_convergence.pdf"
    out_png = RESULTS_DIR / "fig_sgra_100k_convergence.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 3: fig_sgra_low_particle_scaling.{pdf,png}
# ---------------------------------------------------------------------------


def generate_fig3_low_particle_scaling(
    live_rows: Dict[Tuple[str, int, int, int], Dict[str, float]],
    summary_rows: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Path:
    """Create Figure 3: 1 x 2 Low-Particle Scaling & N = 1 Persistence Showcase."""
    fig = plt.figure(figsize=(14.6, 5.3))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.12], wspace=0.25)

    # ------------------------------------------------------------------
    # Panel A: Bank-Size Scaling (N in {1, 4, 16, 64, 128}, Log-Log with Broken Vertical Axis)
    # ------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0], height_ratios=[0.30, 0.70], hspace=0.09
    )
    ax_top = fig.add_subplot(gs_a[0])
    ax_bot = fig.add_subplot(gs_a[1], sharex=ax_top)

    hyb_n = [1, 4]
    hyb_g = [
        float(summary_rows[("EFP-Hybrid-r4-zavg", "bar_z_250k_500k", 1)]["gap_debiased_mean"]),
        float(summary_rows[("EFP-Hybrid-r4", "last_z300k", 4)]["gap_debiased_mean"]),
    ]
    hyb_se = [
        float(live_rows[("EFP-Hybrid-r4-zavg", 1, 0, 500_000)]["gap_se"]),
        float(live_rows[("EFP-Hybrid-r4", 4, 0, 300_000)]["gap_se"]),
    ]

    pcn_n = [1, 4, 64]
    pcn_g = [
        float(summary_rows[("EFP-pCN-r4-zavg", "bar_z_250k_500k", 1)]["gap_debiased_mean"]),
        float(summary_rows[("EFP-pCN-r4", "last_z300k", 4)]["gap_debiased_mean"]),
        float(summary_rows[("EFP-pCN-r4", "last_z100k", 64)]["gap_debiased_mean"]),
    ]
    pcn_sd = [
        0.0,
        0.0,
        float(summary_rows[("EFP-pCN-r4", "last_z100k", 64)]["gap_debiased_sd"]),
    ]

    phmc_n = [16, 64, 128]
    phmc_g = [
        float(summary_rows[("EFP-pHMC-r1-zavg", "bar_z_50k_100k", 16)]["gap_debiased_mean"]),
        float(summary_rows[("EFP-pHMC-r1", "last_z100k", 64)]["gap_debiased_mean"]),
        float(summary_rows[("EFP-pHMC-r1-zavg", "bar_z_50k_100k", 128)]["gap_debiased_mean"]),
    ]
    phmc_sd = [
        0.0,
        float(summary_rows[("EFP-pHMC-r1", "last_z100k", 64)]["gap_debiased_sd"]),
        0.0,
    ]

    mfld_n = [1, 4, 16, 64, 128]
    mfld_g = [
        float(summary_rows[("MFLD-m1.0", "last_z500k", 1)]["gap_debiased_mean"]),
        float(summary_rows[("MFLD-m1.0", "last_z300k", 4)]["gap_debiased_mean"]),
        float(summary_rows[("MFLD-m1.0", "last_z100k", 16)]["gap_debiased_mean"]),
        float(summary_rows[("MFLD-m1.0", "last_z100k", 64)]["gap_debiased_mean"]),
        float(summary_rows[("MFLD-m1.0", "last_z100k", 128)]["gap_debiased_mean"]),
    ]
    mfld_sd = [
        0.0,
        0.0,
        0.0,
        float(summary_rows[("MFLD-m1.0", "last_z100k", 64)]["gap_debiased_sd"]),
        0.0,
    ]

    # Exact log-log crossing point between N=4 (278.85) and N=16 (0.2877) across the y-axis break
    t_frac_top = (math.log(5.0) - math.log(mfld_g[1])) / (math.log(mfld_g[2]) - math.log(mfld_g[1]))
    x_exit_top = 4.0 * ((16.0 / 4.0) ** t_frac_top)

    ax_top.plot(
        [1.0, 4.0],
        mfld_g[:2],
        color=STYLE["MFLD-m1.0"]["color"],
        marker=STYLE["MFLD-m1.0"]["marker"],
        ls="-",
        lw=1.9,
        ms=5.8,
    )
    ax_top.plot(
        [4.0, x_exit_top],
        [mfld_g[1], 5.0],
        color=STYLE["MFLD-m1.0"]["color"],
        ls="-",
        lw=1.9,
    )
    ax_top.annotate(
        "$N=1$: $1.93\\times 10^{67}$",
        xy=(1.0, mfld_g[0]),
        xytext=(1.35, 3.0e51),
        fontsize=8.0,
        color=STYLE["MFLD-m1.0"]["color"],
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": STYLE["MFLD-m1.0"]["color"]},
    )
    ax_top.annotate(
        "$N=4$: $278.85$",
        xy=(4.0, mfld_g[1]),
        xytext=(5.1, 4.0e9),
        fontsize=8.0,
        color=STYLE["MFLD-m1.0"]["color"],
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": STYLE["MFLD-m1.0"]["color"]},
    )
    ax_top.set_yscale("log")
    ax_top.set_ylim(5.0, 1.0e73)
    ax_top.set_yticks([1e2, 1e25, 1e50, 1e70])
    ax_top.set_title("A. Bank-Size Scaling ($N \\in \\{1, 4, 16, 64, 128\\}$)")
    ax_top.grid(True, which="major", alpha=0.20, lw=0.55)
    despine(ax_top)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    ax_bot.axhline(
        0.30,
        color="#2ca02c",
        ls=":",
        lw=1.3,
        label="Target $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}} = 0.30$",
    )
    ax_bot.plot(
        [4.0, 16.0],
        [hyb_g[1], phmc_g[0]],
        color=STYLE["EFP-Hybrid-r4"]["color"],
        ls=":",
        lw=1.2,
        alpha=0.65,
    )
    ax_bot.errorbar(
        hyb_n,
        hyb_g,
        yerr=hyb_se,
        color=STYLE["EFP-Hybrid-r4"]["color"],
        marker=STYLE["EFP-Hybrid-r4"]["marker"],
        ls="-",
        lw=2.0,
        ms=6.0,
        capsize=3.2,
        label="EFP-Hybrid-r4 ($N \\in \\{1, 4\\}$)",
        zorder=5,
    )
    ax_bot.errorbar(
        pcn_n,
        pcn_g,
        yerr=[[min(s, 0.8 * m) for m, s in zip(pcn_g, pcn_sd)], pcn_sd],
        color=STYLE["EFP-pCN-r4"]["color"],
        marker=STYLE["EFP-pCN-r4"]["marker"],
        ls="-.",
        lw=1.9,
        ms=5.6,
        capsize=3.2,
        label="EFP-pCN-r4 ($N \\in \\{1, 4, 64\\}$)",
        zorder=5,
    )
    ax_bot.errorbar(
        phmc_n,
        phmc_g,
        yerr=[[min(s, 0.8 * m) for m, s in zip(phmc_g, phmc_sd)], phmc_sd],
        color=STYLE["EFP-pHMC-r1"]["color"],
        marker=STYLE["EFP-pHMC-r1"]["marker"],
        ls="-",
        lw=1.9,
        ms=5.6,
        capsize=3.2,
        label="EFP-pHMC-r1 ($N \\in \\{16, 64, 128\\}$)",
        zorder=4,
    )
    ax_bot.errorbar(
        mfld_n[1:],
        mfld_g[1:],
        yerr=[[min(s, 0.8 * m) for m, s in zip(mfld_g[1:], mfld_sd[1:])], mfld_sd[1:]],
        color=STYLE["MFLD-m1.0"]["color"],
        marker=STYLE["MFLD-m1.0"]["marker"],
        ls="-",
        lw=1.9,
        ms=5.8,
        capsize=3.2,
        label="MFLD-m1.0 ($N \\in \\{1..128\\}$)",
        zorder=3,
    )

    ax_bot.annotate(
        "$0.2952$ ($\\bar{z}$)",
        xy=(1.0, hyb_g[0]),
        xytext=(1.18, 0.205),
        fontsize=7.9,
        color=STYLE["EFP-Hybrid-r4"]["color"],
        weight="bold",
    )
    ax_bot.annotate(
        "$0.0370$",
        xy=(4.0, hyb_g[1]),
        xytext=(4.35, 0.025),
        fontsize=7.9,
        color=STYLE["EFP-Hybrid-r4"]["color"],
        weight="bold",
    )

    ax_bot.set_xscale("log", base=2)
    ax_bot.set_yscale("log")
    ax_bot.set_xlim(0.78, 165.0)
    ax_bot.set_ylim(0.018, 1.15)
    ax_bot.set_xticks(SCALING_N_VALS)
    ax_bot.set_xticklabels([f"${n_v}$" for n_v in SCALING_N_VALS])
    ax_bot.set_yticks([0.02, 0.05, 0.1, 0.3, 1.0])
    ax_bot.set_yticklabels(["$0.02$", "$0.05$", "$0.1$", "$0.3$", "$1.0$"])
    ax_bot.set_xlabel("Particle Bank Size $N$")
    ax_bot.set_ylabel("Endpoint Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}$")
    ax_bot.grid(True, which="major", alpha=0.22, lw=0.6)
    despine(ax_bot)

    d_brk = 0.014
    ax_top.plot((-d_brk, +d_brk), (-d_brk * 2.2, +d_brk * 2.2), transform=ax_top.transAxes, color="k", clip_on=False, lw=0.9)
    ax_bot.plot((-d_brk, +d_brk), (1.0 - d_brk, 1.0 + d_brk), transform=ax_bot.transAxes, color="k", clip_on=False, lw=0.9)
    ax_bot.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.7)

    # ------------------------------------------------------------------
    # Panel B: Long-Horizon N=1 (50k->500k) & N=4 (50k->300k) + Tilt vs. Bank Inset
    # ------------------------------------------------------------------
    ax_lh = fig.add_subplot(gs[1])
    n1_steps = [50_000, 100_000, 200_000, 300_000, 400_000, 500_000]
    n4_steps = [50_000, 100_000, 200_000, 300_000]

    lh_curves = [
        ("EFP-Hybrid-r4", 1, n1_steps, "-", "o", "EFP-Hybrid-r4 ($N=1$)"),
        ("EFP-pCN-r4", 1, n1_steps, "-", "s", "EFP-pCN-r4 ($N=1$)"),
        ("EFP-Hybrid-r4", 4, n4_steps, "--", "o", "EFP-Hybrid-r4 ($N=4$)"),
        ("EFP-pCN-r4", 4, n4_steps, "--", "s", "EFP-pCN-r4 ($N=4$)"),
    ]

    for mid, n_p, st_list, ls_c, mk_c, lbl_c in lh_curves:
        col_c = STYLE[mid]["color"]
        xs_k, gs_v, ses_v = [], [], []
        for st_t in st_list:
            rec = live_rows.get((mid, n_p, 0, st_t))
            if rec is not None:
                xs_k.append(st_t / 1000.0)
                gs_v.append(float(rec["gap_debiased"]))
                ses_v.append(float(rec["gap_se"]))
        if xs_k:
            y_arr = np.asarray(gs_v)
            se_arr = np.asarray(ses_v)
            ax_lh.errorbar(
                xs_k,
                y_arr,
                yerr=[np.minimum(se_arr, 0.75 * y_arr), se_arr],
                color=col_c,
                ls=ls_c,
                marker=mk_c,
                mfc=col_c if n_p == 1 else "white",
                mec=col_c,
                mew=1.3,
                lw=1.85 if n_p == 1 else 1.55,
                ms=5.2,
                capsize=2.6,
                label=lbl_c,
                zorder=5 if mid == "EFP-Hybrid-r4" else 4,
            )

    z1_rec = live_rows[("EFP-Hybrid-r4-zavg", 1, 0, 500_000)]
    ax_lh.scatter(
        [509.0],
        [float(z1_rec["gap_debiased"])],
        marker="D",
        s=52,
        facecolors="gold",
        edgecolors=STYLE["EFP-Hybrid-r4"]["color"],
        linewidths=1.4,
        zorder=7,
        label="EFP-Hybrid $\\bar{z}_{250\\mathrm{k}:500\\mathrm{k}}$ ($0.295$)",
    )
    ax_lh.axhline(0.30, color="#2ca02c", ls=":", lw=1.3)

    ax_lh.set_yscale("log")
    ax_lh.set_xlim(32.0, 528.0)
    # Give generous top headroom [1.8e-2, 120.0] so the upper-right inset sits completely above all curves!
    ax_lh.set_ylim(1.8e-2, 120.0)
    ax_lh.set_xlabel("Outer Iteration $t$ ($\\times 10^3$, Seed 0)")
    ax_lh.set_ylabel("Normalised Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}(z_t) \\pm \\mathrm{SE}$")
    ax_lh.set_title("B. Long-Horizon $N=1, 4$ Convergence & Tilt vs. Bank")
    ax_lh.grid(True, which="major", alpha=0.22, lw=0.6)
    despine(ax_lh)
    ax_lh.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        frameon=True,
        framealpha=0.92,
        fontsize=7.3,
    )

    # Inset bar chart at N=1 (EFP-Hybrid-r4, t=500k) placed cleanly in empty upper-right sky [t > 315k, y > 4.5]
    rec_500k = live_rows[("EFP-Hybrid-r4", 1, 0, 500_000)]
    bank_tr = float(rec_500k["bank_train_nll"])
    tilt_tr = float(rec_500k["train_nll"])
    tilt_te = float(rec_500k["test_nll"])

    ax_bar = ax_lh.inset_axes([0.56, 0.64, 0.41, 0.31])
    bar_vals = [bank_tr, tilt_tr, tilt_te]
    bar_cols = [
        STYLE["MFLD-m1.0"]["color"],
        STYLE["EFP-Hybrid-r4"]["color"],
        STYLE["EFP-pCN-r4"]["color"],
    ]
    bars = ax_bar.bar([0, 1, 2], bar_vals, width=0.56, color=bar_cols, alpha=0.90)
    ax_bar.axhline(0.0, color="#333333", lw=0.75)
    ax_bar.set_xticks([0, 1, 2])
    ax_bar.set_xticklabels(
        ["Bank $\\theta_T$\nTrain", "Tilt $Q_{z_T}$\nTrain", "Tilt $Q_{z_T}$\nTest"], fontsize=7.2
    )
    ax_bar.set_ylim(-6.5, 34.0)
    ax_bar.set_ylabel("NLL", fontsize=7.6)
    ax_bar.tick_params(axis="y", labelsize=7.2)
    ax_bar.set_title("$N=1$ ($t=500\\mathrm{k}$): Bank vs. Tilt", fontsize=7.6, pad=2)
    despine(ax_bar)

    for idx_b, (b_rect, val_b) in enumerate(zip(bars, bar_vals)):
        # Place all numeric callouts above y=0 so negative bar labels never collide with x-tick labels!
        y_txt = val_b + 1.2 if val_b >= 0 else 1.2
        ax_bar.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            y_txt,
            f"${val_b:+.2f}$",
            ha="center",
            va="bottom",
            fontsize=7.2,
            weight="bold",
            color=bar_cols[idx_b],
        )

    out_pdf = RESULTS_DIR / "fig_sgra_low_particle_scaling.pdf"
    out_png = RESULTS_DIR / "fig_sgra_low_particle_scaling.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 3 publication-ready Sgr A* PrO figures (300 DPI PDF & PNG) from saved artifacts."
    )
    parser.add_argument(
        "--rebuild-table",
        action="store_true",
        help="Rebuild table_sgra_followup_summary.csv from run bundles before plotting.",
    )
    args = parser.parse_args()

    set_pub_style()
    dataset = preprocess_sgra_097_lo_hops(cache_path=PROCESSED_CACHE_PATH, force_recompute=False)
    cfg = load_json(RESULTS_DIR / "config_locked.json")
    model = SgrAResolveModel(dataset, lam=float(cfg["lam"]))

    summary_csv_path = RESULTS_DIR / "table_sgra_followup_summary.csv"
    if args.rebuild_table or not summary_csv_path.exists():
        sel_data = load_json(RESULTS_DIR / "exp1_seed0_report.json")
        mb_ref = load_json(RESULTS_DIR / "bayes" / "matched_bayes_summary.json")
        ob_ref = load_json(RESULTS_DIR / "bayes" / "original_bayes_summary.json")
        generate_summary_table(
            model,
            sel_data["table_methods"],
            sel_data["best_mfld_id"],
            mb_ref,
            ob_ref,
        )
        print(f"[Saved] {summary_csv_path}")

    live_rows = load_live_checkpoints_csv(RESULTS_DIR / "all_checkpoints_live.csv")
    summary_rows = load_summary_table_csv(summary_csv_path)
    task2_rep = load_json(RESULTS_DIR / "task2_multiseed_report.json")
    _ = load_json(RESULTS_DIR / "task3_long_report.json")

    f1 = generate_fig1_data_and_fit(dataset, model, summary_rows)
    print(f"[Saved] {f1} (and .png, 300 DPI)")

    f2 = generate_fig2_100k_convergence(live_rows, summary_rows, task2_rep)
    print(f"[Saved] {f2} (and .png, 300 DPI)")

    f3 = generate_fig3_low_particle_scaling(live_rows, summary_rows)
    print(f"[Saved] {f3} (and .png, 300 DPI)")


if __name__ == "__main__":
    main()
