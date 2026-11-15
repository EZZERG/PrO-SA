#!/usr/bin/env python3
"""Generate publication summary table and trajectory/scaling/sky figures for Sgr A* PrO Follow-Up:
  1. results/sgra_resolve_followup/table_sgra_followup_summary.csv
  2. results/sgra_resolve_followup/fig_sgra_100k_gap_and_residual.pdf (and .png)
  3. results/sgra_resolve_followup/fig_sgra_particle_scaling.pdf (and .png)
  4. results/sgra_resolve_followup/fig_sgra_sky_posteriors.pdf (and .png)
"""

from __future__ import annotations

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
from matplotlib.gridspec import GridSpec
import numpy as np

from pro_efp.sgra.data import preprocess_sgra_097_lo_hops
from pro_efp.sgra.evaluator import evaluate_late_mixture_from_summaries
from pro_efp.sgra.model import SgrAResolveModel

RESULTS_DIR = REPO_ROOT / "results" / "sgra_resolve_followup"
SEED0_STEPS = [
    0,
    1_000,
    3_000,
    10_000,
    20_000,
    30_000,
    50_000,
    70_000,
    100_000,
]
MULTI_SEED_STEPS = [0, 3_000, 10_000, 30_000, 100_000]
SCALING_N_VALS = [1, 4, 16, 64, 128]


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
    """Prefer upgraded 32x5000 (SD=1.5) endpoint bundle (`eval_ep32*`) on Seed 0 when available."""
    if seed == 0 and prefix in ("eval", "eval_zavg"):
        ep_pref = "eval_ep32" if prefix == "eval" else "eval_ep32_zavg"
        ep_out = load_eval_full(method_id, n_p, seed, step_t, prefix=ep_pref)
        if ep_out is not None:
            return ep_out
    return load_eval_full(method_id, n_p, seed, step_t, prefix=prefix)


def _resolve_mfld_for_n(
    best_mfld_id: str,
    n_p: int,
    seeds: Sequence[int] = (0, 1, 2),
    step_t: int = 100_000,
    lh_suffix: bool = False,
) -> str:
    """Use best_mfld_id at N, falling back to MFLD-m0.5 at small N in {1, 4} if best_mfld_id is worse/diverged."""
    prim_id = f"{best_mfld_id}-LH" if lh_suffix else best_mfld_id
    half_id = "MFLD-m0.5-LH" if lh_suffix else "MFLD-m0.5"
    evs_primary = [load_eval_endpoint(prim_id, n_p, s, step_t) for s in seeds]
    evs_primary = [x for x in evs_primary if x is not None and math.isfinite(float(x["gap_debiased"]))]
    if n_p in (1, 4) and best_mfld_id != "MFLD-m0.5":
        evs_half = [load_eval_endpoint(half_id, n_p, s, step_t) for s in seeds]
        evs_half = [x for x in evs_half if x is not None and math.isfinite(float(x["gap_debiased"]))]
        if not evs_primary and evs_half:
            return half_id
        if evs_primary and evs_half:
            g_prim = float(np.mean([x["gap_debiased"] for x in evs_primary]))
            g_half = float(np.mean([x["gap_debiased"] for x in evs_half]))
            if g_half < g_prim:
                return half_id
    return prim_id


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
        evs_end = []
        walls = []
        late_j_vals = []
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

    # 1. Experiment 1: N = 64 Primary Table Rows (+ 50k:100k zavg for EFP-pHMC, EFP-pCN, and MFLD)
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

    # 2. Task 3 Long-Horizon Showcase (N = 1 at T = 500k; N = 4 at T = 300k) + Exp 2 Scaling Rows
    has_lh_n1 = load_eval_endpoint("EFP-Hybrid-r4", 1, 0, 500_000) is not None
    if has_lh_n1:
        _append_pro_row("EFP-Hybrid-r4", 1, "Task 3 Long-Horizon (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000)
        _append_pro_row("EFP-Hybrid-r4", 1, "Task 3 Long-Horizon (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000)
        _append_pro_row("EFP-pCN-r4", 1, "Task 3 Long-Horizon pCN (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000)
        _append_pro_row("EFP-pCN-r4", 1, "Task 3 Long-Horizon pCN (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000)
        _append_pro_row("MFLD-m1.0-LH", 1, "Task 3 Long-Horizon MFLD (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m1.0-LH", 1, "Task 3 Long-Horizon MFLD (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m0.5-LH", 1, "Task 3 Long-Horizon MFLD-0.5 (N=1, T=500k)", prefix="eval", coord_label="last_z500k", step_t=500_000, display_id="MFLD-m0.5")
        _append_pro_row("MFLD-m0.5-LH", 1, "Task 3 Long-Horizon MFLD-0.5 (N=1, 250k:500k z-avg)", prefix="eval_zavg", coord_label="bar_z_250k_500k", step_t=500_000, display_id="MFLD-m0.5")

    has_lh_n4 = load_eval_endpoint("EFP-Hybrid-r4", 4, 0, 300_000) is not None
    if has_lh_n4:
        _append_pro_row("EFP-Hybrid-r4", 4, "Task 3 Long-Horizon (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000)
        _append_pro_row("EFP-Hybrid-r4", 4, "Task 3 Long-Horizon (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000)
        _append_pro_row("EFP-pCN-r4", 4, "Task 3 Long-Horizon pCN (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000)
        _append_pro_row("EFP-pCN-r4", 4, "Task 3 Long-Horizon pCN (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000)
        _append_pro_row("MFLD-m1.0-LH", 4, "Task 3 Long-Horizon MFLD (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m1.0-LH", 4, "Task 3 Long-Horizon MFLD (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000, display_id="MFLD-m1.0")
        _append_pro_row("MFLD-m0.5-LH", 4, "Task 3 Long-Horizon MFLD-0.5 (N=4, T=300k)", prefix="eval", coord_label="last_z300k", step_t=300_000, display_id="MFLD-m0.5")
        _append_pro_row("MFLD-m0.5-LH", 4, "Task 3 Long-Horizon MFLD-0.5 (N=4, 150k:300k z-avg)", prefix="eval_zavg", coord_label="bar_z_150k_300k", step_t=300_000, display_id="MFLD-m0.5")

    for n_p in [1, 4, 16, 128]:
        lbl_tag = "Exp 2 Local-Only Ablation" if (n_p in (1, 4) and (has_lh_n1 or has_lh_n4)) else "Exp 2 Scaling"
        _append_pro_row("EFP-pHMC-r1", n_p, f"{lbl_tag} (N={n_p}, T=100k)", prefix="eval", coord_label="last_z100k")
        _append_pro_row("EFP-pHMC-r1", n_p, f"{lbl_tag} (N={n_p}, 50k:100k z-avg)", prefix="eval_zavg", coord_label="bar_z_50k_100k")
        if n_p in (16, 128) or not (has_lh_n1 or has_lh_n4):
            mfld_n = _resolve_mfld_for_n(best_mfld_id, n_p, seeds=seeds)
            _append_pro_row(mfld_n, n_p, f"Exp 2 Scaling MFLD (N={n_p}, T=100k)", prefix="eval", coord_label="last_z100k")
            _append_pro_row(mfld_n, n_p, f"Exp 2 Scaling MFLD (N={n_p}, 50k:100k z-avg)", prefix="eval_zavg", coord_label="bar_z_50k_100k")

    # 3. Static Bayesian References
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
                "test_nll_cp_mean": b_ref["test_nll_cp"],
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


def generate_fig1_gap_and_residual(
    best_ula_id: str,
    best_mfld_id: str,
    mb_ref: Dict[str, Any],
    ob_ref: Dict[str, Any],
) -> Path:
    """Build results/sgra_resolve_followup/fig_sgra_100k_gap_and_residual.{pdf,png}."""
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.1,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
        }
    )

    fig = plt.figure(figsize=(17.2, 9.2))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.05, 1.05, 1.05],
        height_ratios=[1.0, 1.0],
        wspace=0.25,
        hspace=0.29,
    )

    ax_gap = fig.add_subplot(gs[0, 0])
    ax_uqd = fig.add_subplot(gs[0, 1])
    ax_trn = fig.add_subplot(gs[0, 2])
    ax_res = fig.add_subplot(gs[1, 0])
    ax_dua = fig.add_subplot(gs[1, 1])
    ax_ten = fig.add_subplot(gs[1, 2])

    style_specs = [
        ("EFP-pHMC-r1", "EFP-pHMC ($r_{\\mathrm{in}}=1, L=2$)", "#1f77b4", "-", "o", 2.1),
        ("EFP-pMALA-r2", "EFP-pMALA ($r_{\\mathrm{in}}=2$)", "#2ca02c", "-", "s", 1.8),
        ("EFP-pMALA-r1", "EFP-pMALA ($r_{\\mathrm{in}}=1$)", "#17becf", "--", "^", 1.6),
        ("EFP-pCN-r4", "EFP-pCN ($r_{\\mathrm{in}}=4$)", "#8c564b", "-.", "v", 1.6),
        ("EFP-SGHMC-c256", "EFP-SGHMC ($c=256$)", "#ff7f0e", "--", "P", 1.7),
        (best_ula_id, f"EFP-ULA ({best_ula_id.replace('EFP-ULA-', '')})", "#d62728", ":", "X", 1.8),
        ("Restarted-EFP", "Restarted-EFP ($\\theta_t \\leftarrow \\theta_0$)", "#e377c2", "--", "*", 1.7),
        (best_mfld_id, f"MFLD ({best_mfld_id}, $N=64$)", "#bcbd22", "-.", "<", 1.8),
    ]

    all_dual_vals: List[float] = []

    for mid, label, color, ls, marker, lw in style_specs:
        xs, g_vals, uq_vals, r_vals, d_vals, tr_vals, te_vals = [], [], [], [], [], [], []
        for st in SEED0_STEPS:
            ev = load_eval_full(mid, 64, 0, st)
            if ev is not None:
                xs.append(st)
                g_vals.append(max(float(ev["gap_debiased"]), 1e-6))
                uq_vals.append(max(float(ev["gap_u_quad"]), 1e-6))
                r_vals.append(max(float(ev["r_dual"]), 1e-9))
                d_vals.append(float(ev["dual_obj"]))
                all_dual_vals.append(float(ev["dual_obj"]))
                is_mfld = mid.startswith("MFLD")
                tr_vals.append(float(ev["bank_train_nll" if is_mfld else "train_nll"]))
                te_vals.append(float(ev["bank_test_nll" if is_mfld else "test_nll"]))

        if not xs:
            continue

        xs_k = [t / 1000.0 for t in xs]
        ax_gap.plot(xs, g_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.2, lw=lw)
        ax_uqd.plot(xs, uq_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.2, lw=lw)
        ax_res.plot(xs, r_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.2, lw=lw)
        ax_dua.plot(xs_k, d_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw)
        ax_trn.plot(xs_k, tr_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw)
        ax_ten.plot(xs_k, te_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw)

        # Multi-seed +/- 1 SD error bars when Seeds 0, 1, 2 are available
        for st_ms in MULTI_SEED_STEPS:
            evs_ms = [
                (load_eval_endpoint(mid, 64, s_i, st_ms) if st_ms == 100_000 else load_eval_full(mid, 64, s_i, st_ms))
                for s_i in (0, 1, 2)
            ]
            evs_ms = [e for e in evs_ms if e is not None]
            if len(evs_ms) >= 2 and mid in (
                "EFP-pHMC-r1",
                "EFP-pCN-r4",
                "EFP-SGHMC-c256",
                "EFP-pMALA-r2",
                best_ula_id,
                best_mfld_id,
            ):
                g_m = float(np.mean([max(float(e["gap_debiased"]), 1e-6) for e in evs_ms]))
                g_s = float(np.std([max(float(e["gap_debiased"]), 1e-6) for e in evs_ms], ddof=1))
                ax_gap.errorbar([st_ms], [g_m], yerr=[[min(g_s, 0.85 * g_m)], [g_s]], fmt="none", ecolor=color, alpha=0.45, capsize=2.4)

                uq_m_v = float(np.mean([max(float(e["gap_u_quad"]), 1e-6) for e in evs_ms]))
                uq_s_v = float(np.std([max(float(e["gap_u_quad"]), 1e-6) for e in evs_ms], ddof=1))
                ax_uqd.errorbar([st_ms], [uq_m_v], yerr=[[min(uq_s_v, 0.85 * uq_m_v)], [uq_s_v]], fmt="none", ecolor=color, alpha=0.45, capsize=2.4)

                is_mfld = mid.startswith("MFLD")
                tr_m = float(np.mean([e["bank_train_nll" if is_mfld else "train_nll"] for e in evs_ms]))
                tr_s = float(np.std([e["bank_train_nll" if is_mfld else "train_nll"] for e in evs_ms], ddof=1))
                ax_trn.errorbar([st_ms / 1000.0], [tr_m], yerr=[tr_s], fmt="none", ecolor=color, alpha=0.48, capsize=2.4)

                te_m_v = float(np.mean([e["bank_test_nll" if is_mfld else "test_nll"] for e in evs_ms]))
                te_s_v = float(np.std([e["bank_test_nll" if is_mfld else "test_nll"] for e in evs_ms], ddof=1))
                ax_ten.errorbar([st_ms / 1000.0], [te_m_v], yerr=[te_s_v], fmt="none", ecolor=color, alpha=0.48, capsize=2.4)

    # Also plot 50k:100k coordinate average markers at t = 100k for EFP-pHMC and MFLD
    for mid, z_lbl, z_col in [
        ("EFP-pHMC-r1", "EFP-pHMC ($\\bar{z}_{50\\mathrm{k}:100\\mathrm{k}}$)", "#0b4f8a"),
        (best_mfld_id, "MFLD ($\\bar{z}_{50\\mathrm{k}:100\\mathrm{k}}$)", "#7a7a00"),
    ]:
        zevs = [load_eval_endpoint(mid, 64, s, 100_000, prefix="eval_zavg") for s in (0, 1, 2)]
        zevs = [x for x in zevs if x is not None]
        if zevs:
            ax_gap.scatter(
                [100_000],
                [max(float(np.mean([z["gap_debiased"] for z in zevs])), 1e-6)],
                marker="D",
                s=46,
                facecolors="none",
                edgecolors=z_col,
                linewidths=1.8,
                zorder=8,
                label=z_lbl,
            )
            ax_uqd.scatter(
                [100_000],
                [max(float(np.mean([z["gap_u_quad"] for z in zevs])), 1e-6)],
                marker="D",
                s=46,
                facecolors="none",
                edgecolors=z_col,
                linewidths=1.8,
                zorder=8,
            )

    # Draw O(1/t) reference lines on [1k, 100k]
    ref_t = np.geomspace(1_000.0, 100_000.0, 64)
    phmc_1k = load_eval_full("EFP-pHMC-r1", 64, 0, 1_000)
    if phmc_1k is not None:
        ax_gap.plot(
            ref_t,
            max(float(phmc_1k["gap_debiased"]), 1e-6) * 0.85 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )
        ax_uqd.plot(
            ref_t,
            max(float(phmc_1k["gap_u_quad"]), 1e-6) * 0.85 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )
        ax_res.plot(
            ref_t,
            max(float(phmc_1k["r_dual"]), 1e-8) * 0.85 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )

    for ax_log in (ax_gap, ax_uqd, ax_res):
        ax_log.set_xscale("symlog", linthresh=1000.0, linscale=0.42)
        ax_log.set_yscale("log")
        ax_log.set_xlim(-60.0, 118_000.0)
        ax_log.set_xticks([0, 1_000, 10_000, 100_000])
        ax_log.set_xticklabels(["$0$", "$10^3$", "$10^4$", "$10^5$"])
        ax_log.grid(True, which="both", alpha=0.25)

    ax_gap.set_ylim(9.0e-3, 4.5e5)
    ax_gap.set_ylabel("Debiased Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}(z_t)$")
    ax_gap.set_title("A. Debiased Normalized Gap ($0 \\to 100\\mathrm{k}$)")
    ax_gap.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    ax_uqd.set_ylabel("Asymptotic Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{U\\text{-}quad}}(z_t)$")
    ax_uqd.set_title("B. Unbiased U-Statistic Gap ($0 \\to 100\\mathrm{k}$)")

    ax_res.set_xlabel("Outer Iteration $t$ ($0 \\to 100\\mathrm{k}$)")
    ax_res.set_ylabel("Squared Dual Residual $\\widehat{\\mathcal{R}}_{\\mathrm{dual}}(z_t)$")
    ax_res.set_title("D. Unbiased Squared Dual Residual ($0 \\to 100\\mathrm{k}$)")

    # Panel E: Thermodynamic Dual Objective D_hat (zoomed on [-720, -195] dual ascent)
    ax_dua.set_ylim(-710.0, -195.0)
    ax_dua.text(
        0.03,
        0.06,
        f"Matched-Bayes $\\widehat{{J}} = +{mb_ref['primal_obj']:.1f}$ (off-scale above)\n"
        "Restarted-EFP diverges to $-8.2\\times 10^6$ (below)",
        transform=ax_dua.transAxes,
        fontsize=6.4,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    ax_dua.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_dua.set_ylabel("Thermodynamic Dual $\\widehat{\\mathcal{D}}(\\nabla L(z_t))$")
    ax_dua.set_title("E. Thermodynamic Dual Ascent ($0 \\to 100\\mathrm{k}$)")
    ax_dua.grid(True, which="both", alpha=0.25)
    ax_dua.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.4)

    # Panel C: Training Predictive NLL
    ax_trn.axhline(
        float(mb_ref["train_nll"]),
        color="#111111",
        ls="--",
        lw=1.35,
        label=f"Matched-Bayes: {mb_ref['train_nll']:.3f}",
    )
    ax_trn.axhline(
        float(ob_ref["train_nll"]),
        color="#555555",
        ls=":",
        lw=1.35,
        label=f"Original-Bayes: {ob_ref['train_nll']:.3f}",
    )
    ax_trn.set_ylabel("Training Predictive NLL")
    ax_trn.set_title("C. Training Predictive NLL ($0 \\to 100\\mathrm{k}$)")
    ax_trn.grid(True, alpha=0.25)
    ax_trn.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=6.2)

    # Panel F: Held-Out Scan Predictive NLL
    ax_ten.axhline(
        float(mb_ref["test_nll"]),
        color="#111111",
        ls="--",
        lw=1.35,
        label=f"Matched-Bayes: {mb_ref['test_nll']:.3f}",
    )
    ax_ten.axhline(
        float(ob_ref["test_nll"]),
        color="#555555",
        ls=":",
        lw=1.35,
        label=f"Original-Bayes: {ob_ref['test_nll']:.3f}",
    )
    ax_ten.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_ten.set_ylabel("Held-Out Scan Predictive NLL")
    ax_ten.set_title("F. Held-Out VLBI Scan NLL ($0 \\to 100\\mathrm{k}$)")
    ax_ten.grid(True, alpha=0.25)
    ax_ten.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=6.2)

    out_pdf = RESULTS_DIR / "fig_sgra_100k_gap_and_residual.pdf"
    out_png = RESULTS_DIR / "fig_sgra_100k_gap_and_residual.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def generate_fig_particle_scaling(
    best_mfld_id: str,
    mb_ref: Dict[str, Any],
    ob_ref: Dict[str, Any],
) -> Path | None:
    """Build results/sgra_resolve_followup/fig_sgra_particle_scaling.{pdf,png}:
      - Panel A: N = 1 Long-Horizon Convergence Trajectory (50k -> 500k) for EFP-Hybrid-r4 & EFP-pCN-r4 vs. MFLD collapse
      - Panel B: Optimality Gap G_deb vs. Bank Size N in {1, 4, 16, 64, 128} (demonstrating G_deb < 0.3 down to N = 1)
      - Panel C: PrO Primal Objective J_hat vs. Bank Size N in {1, 4, 16, 64, 128}
      - Panel D: In-Sample Fit (Tilted Posterior Q_{z_T} vs. Finite Particle Bank theta_T) across N
    """
    has_lh_n1 = load_eval_endpoint("EFP-Hybrid-r4", 1, 0, 500_000) is not None
    has_lh_n4 = load_eval_endpoint("EFP-Hybrid-r4", 4, 0, 300_000) is not None

    n_present: List[int] = []
    efp_g_m, efp_g_s = [], []
    efp_gz_m, efp_gz_s = [], []
    mfld_g_m, mfld_g_s = [], []
    mfld_gz_m, mfld_gz_s = [], []

    efp_j_m, efp_j_s = [], []
    efp_jz_m, efp_jz_s = [], []
    mfld_j_m, mfld_j_s = [], []
    mfld_jz_m, mfld_jz_s = [], []

    efp_qz_tr_m, efp_qz_tr_s = [], []
    efp_bk_tr_m, efp_bk_tr_s = [], []
    mfld_bk_tr_m, mfld_bk_tr_s = [], []

    pcn_n_vals: List[int] = []
    pcn_g_m, pcn_gz_m, pcn_j_m, pcn_qz_m = [], [], [], []
    n_seeds_max = 0

    def _ms(arr_ev: Sequence[Dict[str, Any]], key: str, floor: float | None = None):
        vals = [max(float(e[key]), floor) if floor is not None else float(e[key]) for e in arr_ev]
        return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    for n_v in SCALING_N_VALS:
        if n_v == 1 and has_lh_n1:
            efp_mid, st_n, lh_flag = "EFP-Hybrid-r4", 500_000, True
        elif n_v == 4 and has_lh_n4:
            efp_mid, st_n, lh_flag = "EFP-Hybrid-r4", 300_000, True
        else:
            efp_mid, st_n, lh_flag = "EFP-pHMC-r1", 100_000, False

        mfld_id_n = _resolve_mfld_for_n(best_mfld_id, n_v, step_t=st_n, lh_suffix=lh_flag)
        p_evs = [load_eval_endpoint(efp_mid, n_v, s, st_n) for s in (0, 1, 2)]
        p_evs = [x for x in p_evs if x is not None]
        m_evs = [load_eval_endpoint(mfld_id_n, n_v, s, st_n) for s in (0, 1, 2)]
        m_evs = [x for x in m_evs if x is not None]
        if not p_evs or not m_evs:
            continue

        n_present.append(n_v)
        n_seeds_max = max(n_seeds_max, len(p_evs))

        p_zavg = [load_eval_endpoint(efp_mid, n_v, s, st_n, prefix="eval_zavg") for s in (0, 1, 2)]
        p_zavg = [x for x in p_zavg if x is not None]
        m_zavg = [load_eval_endpoint(mfld_id_n, n_v, s, st_n, prefix="eval_zavg") for s in (0, 1, 2)]
        m_zavg = [x for x in m_zavg if x is not None]

        gm, gs = _ms(p_evs, "gap_debiased", 1e-6)
        efp_g_m.append(gm)
        efp_g_s.append(gs)

        gm_m, gs_m = _ms(m_evs, "gap_debiased", 1e-6)
        mfld_g_m.append(gm_m)
        mfld_g_s.append(gs_m)

        jm, js = _ms(p_evs, "primal_obj")
        efp_j_m.append(jm)
        efp_j_s.append(js)

        jm_m, js_m = _ms(m_evs, "primal_obj")
        mfld_j_m.append(jm_m)
        mfld_j_s.append(js_m)

        if p_zavg:
            gzm, gzs = _ms(p_zavg, "gap_debiased", 1e-6)
            jzm, jzs = _ms(p_zavg, "primal_obj")
        else:
            gzm, gzs, jzm, jzs = gm, gs, jm, js
        efp_gz_m.append(gzm)
        efp_gz_s.append(gzs)
        efp_jz_m.append(jzm)
        efp_jz_s.append(jzs)

        if m_zavg:
            mgzm, mgzs = _ms(m_zavg, "gap_debiased", 1e-6)
            mjzm, mjzs = _ms(m_zavg, "primal_obj")
        else:
            mgzm, mgzs, mjzm, mjzs = gm_m, gs_m, jm_m, js_m
        mfld_gz_m.append(mgzm)
        mfld_gz_s.append(mgzs)
        mfld_jz_m.append(mjzm)
        mfld_jz_s.append(mjzs)

        qtm, qts = _ms(p_evs, "train_nll")
        btm, bts = _ms(p_evs, "bank_train_nll")
        mtm, mts = _ms(m_evs, "bank_train_nll")
        efp_qz_tr_m.append(qtm)
        efp_qz_tr_s.append(qts)
        efp_bk_tr_m.append(btm)
        efp_bk_tr_s.append(bts)
        mfld_bk_tr_m.append(mtm)
        mfld_bk_tr_s.append(mts)

        # Also collect gradient-free EFP-pCN-r4 at N in {1, 4, 64} when present
        st_pcn = 500_000 if n_v == 1 else (300_000 if n_v == 4 else 100_000)
        pcn_evs = [load_eval_endpoint("EFP-pCN-r4", n_v, s, st_pcn) for s in (0, 1, 2)]
        pcn_evs = [x for x in pcn_evs if x is not None]
        if pcn_evs:
            pcn_zavg = [load_eval_endpoint("EFP-pCN-r4", n_v, s, st_pcn, prefix="eval_zavg") for s in (0, 1, 2)]
            pcn_zavg = [x for x in pcn_zavg if x is not None]
            pcn_n_vals.append(n_v)
            pcn_g_m.append(_ms(pcn_evs, "gap_debiased", 1e-6)[0])
            pcn_gz_m.append(_ms(pcn_zavg if pcn_zavg else pcn_evs, "gap_debiased", 1e-6)[0])
            pcn_j_m.append(_ms(pcn_evs, "primal_obj")[0])
            pcn_qz_m.append(_ms(pcn_evs, "train_nll")[0])

    if len(n_present) < 2:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 8.8))
    ax_lh, ax_g = axes[0, 0], axes[0, 1]
    ax_j, ax_nll = axes[1, 0], axes[1, 1]
    n_arr = np.asarray(n_present, dtype=np.float64)

    # Panel A: Long-Horizon N = 1 Trajectory (50k -> 500k)
    n1_steps = [50_000, 100_000, 200_000, 300_000, 400_000, 500_000]
    g_lh_cap = 5.0e5
    for lh_mid, lh_lbl, lh_col, lh_ls, lh_mk in [
        ("EFP-Hybrid-r4", "EFP-Hybrid-r4 ($N=1$, mode-bridging)", "#1f77b4", "-", "o"),
        ("EFP-pCN-r4", "EFP-pCN-r4 ($N=1$, grad-free)", "#8c564b", "-.", "v"),
        ("MFLD-m1.0-LH", "MFLD-m1.0 ($N=1$, empirical $\\hat{z}_t$)", "#d62728", "--", "^"),
    ]:
        xs_lh, ys_lh = [], []
        for st_t in n1_steps:
            ev_t = load_eval_endpoint(lh_mid, 1, 0, st_t)
            if ev_t is not None:
                xs_lh.append(st_t / 1000.0)
                ys_lh.append(min(max(float(ev_t["gap_debiased"]), 1e-6), g_lh_cap))
        if xs_lh:
            ax_lh.plot(xs_lh, ys_lh, label=lh_lbl, color=lh_col, ls=lh_ls, marker=lh_mk, lw=2.0, markersize=5.0)
        zev_lh = load_eval_endpoint(lh_mid, 1, 0, 500_000, prefix="eval_zavg")
        if zev_lh is not None:
            ax_lh.scatter(
                [500.0],
                [min(max(float(zev_lh["gap_debiased"]), 1e-6), g_lh_cap)],
                marker="D",
                s=52,
                facecolors="none",
                edgecolors=lh_col,
                linewidths=1.9,
                zorder=9,
                label=f"{lh_mid.replace('-LH', '')} ($\\bar{{z}}_{{250\\mathrm{{k}}:500\\mathrm{{k}}}}$)",
            )
    ax_lh.axhline(0.30, color="#2ca02c", ls=":", lw=1.4, label="Target threshold $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}} = 0.30$")
    mfld_500k = load_eval_endpoint("MFLD-m1.0-LH", 1, 0, 500_000)
    if mfld_500k is not None and float(mfld_500k["gap_debiased"]) > g_lh_cap:
        ax_lh.annotate(
            f"$N=1$ MFLD collapsed off-scale:\n$\\widehat{{\\overline{{\\mathcal{{G}}}}_{{\\mathrm{{deb}}}}}}(500\\mathrm{{k}}) = {float(mfld_500k['gap_debiased']):.1e}$",
            xy=(250.0, g_lh_cap),
            xytext=(115.0, 2.5e4),
            fontsize=7.2,
            bbox={"boxstyle": "round,pad=0.22", "fc": "#fff6f6", "ec": "#d62728", "lw": 0.7, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#d62728"},
        )
    ax_lh.set_yscale("log")
    ax_lh.set_ylim(1.5e-2, 1.2e6)
    ax_lh.set_xlim(30.0, 535.0)
    ax_lh.set_xlabel("Outer Iteration $t$ ($\\times 10^3$, $N=1$ Single Particle)")
    ax_lh.set_ylabel("Debiased Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}(z_t)$")
    ax_lh.set_title("A. $N = 1$ Single-Particle Convergence ($50\\mathrm{k} \\to 500\\mathrm{k}$)")
    ax_lh.grid(True, which="both", alpha=0.25)
    ax_lh.legend(loc="center right", frameon=True, fontsize=6.8)

    # Panel B: Debiased Gap vs Bank Size N (log-log)
    g_cap = 5.0e5
    efp_g_plot = np.minimum(efp_g_m, g_cap)
    efp_gz_plot = np.minimum(efp_gz_m, g_cap)
    mfld_g_plot = np.minimum(mfld_g_m, g_cap)
    mfld_gz_plot = np.minimum(mfld_gz_m, g_cap)

    ax_g.errorbar(
        n_arr,
        efp_g_plot,
        yerr=[np.minimum(efp_g_s, 0.85 * efp_g_plot), np.minimum(efp_g_s, g_cap)],
        fmt="o-",
        color="#1f77b4",
        lw=2.0,
        capsize=4,
        label="EFP-Hybrid / pHMC ($z_T$)",
    )
    ax_g.errorbar(
        n_arr,
        efp_gz_plot,
        yerr=[np.minimum(efp_gz_s, 0.85 * efp_gz_plot), np.minimum(efp_gz_s, g_cap)],
        fmt="D--",
        color="#17becf",
        lw=1.6,
        capsize=3.5,
        label="EFP-Hybrid / pHMC ($\\bar{z}_{T/2:T}$)",
    )
    if pcn_n_vals:
        ax_g.plot(
            np.asarray(pcn_n_vals, dtype=np.float64),
            np.minimum(pcn_g_m, g_cap),
            "v-.",
            color="#8c564b",
            lw=1.8,
            markersize=5.2,
            label="EFP-pCN-r4 ($z_T$, grad-free)",
        )
    ax_g.errorbar(
        n_arr,
        mfld_g_plot,
        yerr=[np.minimum(mfld_g_s, 0.85 * mfld_g_plot), np.minimum(mfld_g_s, g_cap)],
        fmt="^-",
        color="#d62728",
        lw=2.0,
        capsize=4,
        label="MFLD ($\\hat{z}_T$)",
    )
    ax_g.errorbar(
        n_arr,
        mfld_gz_plot,
        yerr=[np.minimum(mfld_gz_s, 0.85 * mfld_gz_plot), np.minimum(mfld_gz_s, g_cap)],
        fmt="v:",
        color="#ff7f0e",
        lw=1.7,
        capsize=3.5,
        label="MFLD ($\\bar{z}_{T/2:T}$)",
    )
    ax_g.axhline(0.30, color="#2ca02c", ls=":", lw=1.35, label="Target $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}} = 0.30$")
    if 1 in n_present:
        idx1 = n_present.index(1)
        if mfld_g_m[idx1] > g_cap:
            ax_g.annotate(
                f"$N=1$ MFLD off-scale:\n${mfld_g_m[idx1]:.1e}$ ($\\hat{{z}}$) / ${mfld_gz_m[idx1]:.1e}$ ($\\bar{{z}}$)",
                xy=(1.0, g_cap),
                xytext=(1.55, 8.5e4),
                fontsize=6.9,
                bbox={"boxstyle": "round,pad=0.22", "fc": "#fff6f6", "ec": "#d62728", "lw": 0.7, "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#d62728"},
            )
    ax_g.set_xscale("log", base=2)
    ax_g.set_yscale("log")
    ax_g.set_ylim(1.5e-2, 1.2e6)
    ax_g.set_xticks(n_present)
    ax_g.set_xticklabels([f"${n_v}$" for n_v in n_present])
    ax_g.set_xlabel("Particle Bank Size $N$ ($T=500\\mathrm{k}$ at $N=1$, $300\\mathrm{k}$ at $N=4$, $100\\mathrm{k}$ at $N\\geq 16$)")
    ax_g.set_ylabel("Debiased Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}$")
    ax_g.set_title(f"B. Optimality Gap vs. $N$ (Converged Down to $N=1$)")
    ax_g.grid(True, which="both", alpha=0.25)
    ax_g.legend(loc="upper right", frameon=True, fontsize=6.8)

    # Panel C: PrO Primal Objective J_hat vs N
    j_cap = 345.0
    efp_j_plot = np.minimum(efp_j_m, j_cap)
    efp_jz_plot = np.minimum(efp_jz_m, j_cap)
    mfld_j_plot = np.minimum(mfld_j_m, j_cap)
    mfld_jz_plot = np.minimum(mfld_jz_m, j_cap)

    ax_j.errorbar(
        n_arr,
        efp_j_plot,
        yerr=np.where(np.asarray(efp_j_m) <= j_cap, efp_j_s, 0.0),
        fmt="o-",
        color="#1f77b4",
        lw=2.0,
        capsize=4,
        label="EFP-Hybrid / pHMC ($z_T$)",
    )
    ax_j.errorbar(
        n_arr,
        efp_jz_plot,
        yerr=np.where(np.asarray(efp_jz_m) <= j_cap, efp_jz_s, 0.0),
        fmt="D--",
        color="#17becf",
        lw=1.6,
        capsize=3.5,
        label="EFP-Hybrid / pHMC ($\\bar{z}_{T/2:T}$)",
    )
    if pcn_n_vals:
        ax_j.plot(
            np.asarray(pcn_n_vals, dtype=np.float64),
            np.minimum(pcn_j_m, j_cap),
            "v-.",
            color="#8c564b",
            lw=1.8,
            markersize=5.2,
            label="EFP-pCN-r4 ($z_T$)",
        )
    ax_j.errorbar(
        n_arr,
        mfld_j_plot,
        yerr=np.where(np.asarray(mfld_j_m) <= j_cap, mfld_j_s, 0.0),
        fmt="^-",
        color="#d62728",
        lw=2.0,
        capsize=4,
        label="MFLD ($\\hat{z}_T$)",
    )
    ax_j.errorbar(
        n_arr,
        mfld_jz_plot,
        yerr=np.where(np.asarray(mfld_jz_m) <= j_cap, mfld_jz_s, 0.0),
        fmt="v:",
        color="#ff7f0e",
        lw=1.7,
        capsize=3.5,
        label="MFLD ($\\bar{z}_{T/2:T}$)",
    )
    ax_j.axhline(
        float(mb_ref["primal_obj"]),
        color="#111111",
        ls="--",
        lw=1.35,
        label=f"Matched-Bayes ($\\widehat{{J}} = {mb_ref['primal_obj']:.1f}$)",
    )
    ax_j.axhline(
        float(ob_ref["primal_obj"]),
        color="#555555",
        ls=":",
        lw=1.3,
        label=f"Original-Bayes ($\\widehat{{J}} = {ob_ref['primal_obj']:.1f}$)",
    )
    if 1 in n_present:
        idx1 = n_present.index(1)
        if mfld_j_m[idx1] > j_cap:
            ax_j.annotate(
                f"$N=1$ MFLD off-scale: $\\widehat{{J}}={mfld_j_m[idx1]:.1e}$\n"
                f"EFP-Hybrid $N=1$: $\\widehat{{J}}={efp_j_m[idx1]:.1f}$!",
                xy=(1.0, j_cap),
                xytext=(1.45, 165.0),
                fontsize=6.9,
                bbox={"boxstyle": "round,pad=0.22", "fc": "#f8f9fa", "ec": "#555555", "lw": 0.7, "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#d62728"},
            )
    ax_j.set_ylim(-235.0, 380.0)
    ax_j.set_xscale("log", base=2)
    ax_j.set_xticks(n_present)
    ax_j.set_xticklabels([f"${n_v}$" for n_v in n_present])
    ax_j.set_xlabel("Particle Bank Size $N$")
    ax_j.set_ylabel("PrO Primal Objective $\\widehat{J}_{\\mathrm{PrO}}$")
    ax_j.set_title("C. Primal Objective vs. $N$ (All EFP $N \\geq 1$ Beat Static Bayes)")
    ax_j.grid(True, which="both", alpha=0.25)
    ax_j.legend(loc="upper right", frameon=True, fontsize=6.7)

    # Panel D: In-Sample Fit (Q_z vs Bank) across N
    ax_nll.errorbar(
        n_arr,
        efp_qz_tr_m,
        yerr=efp_qz_tr_s,
        fmt="o-",
        color="#1f77b4",
        lw=2.0,
        capsize=4,
        label="EFP-Hybrid / pHMC ($Q_{z_T}$ via temporal history)",
    )
    if pcn_n_vals:
        ax_nll.plot(
            np.asarray(pcn_n_vals, dtype=np.float64),
            pcn_qz_m,
            "v-.",
            color="#8c564b",
            lw=1.8,
            markersize=5.2,
            label="EFP-pCN-r4 ($Q_{z_T}$ via temporal history)",
        )
    ax_nll.errorbar(
        n_arr,
        efp_bk_tr_m,
        yerr=efp_bk_tr_s,
        fmt="s--",
        color="#2ca02c",
        lw=1.6,
        capsize=3.5,
        label="EFP Instantaneous Bank $\\theta_T$",
    )
    ax_nll.errorbar(
        n_arr,
        mfld_bk_tr_m,
        yerr=mfld_bk_tr_s,
        fmt="^-",
        color="#d62728",
        lw=2.0,
        capsize=4,
        label="MFLD Instantaneous Bank $\\theta_T$",
    )
    ax_nll.axhline(
        float(mb_ref["train_nll"]),
        color="#111111",
        ls="--",
        lw=1.25,
        label=f"Matched-Bayes: {mb_ref['train_nll']:.3f}",
    )
    ax_nll.set_xscale("log", base=2)
    ax_nll.set_xticks(n_present)
    ax_nll.set_xticklabels([f"${n_v}$" for n_v in n_present])
    ax_nll.set_xlabel("Particle Bank Size $N$")
    ax_nll.set_ylabel("Training Predictive NLL")
    ax_nll.set_title("D. Predictive Fit: $Q_{z_T}$ (History) vs. Instantaneous Bank $\\theta_T$")
    ax_nll.grid(True, which="both", alpha=0.25)
    ax_nll.legend(loc="best", frameon=True, fontsize=6.9)

    fig.tight_layout()
    out_pdf = RESULTS_DIR / "fig_sgra_particle_scaling.pdf"
    out_png = RESULTS_DIR / "fig_sgra_particle_scaling.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def generate_fig2_sky_posteriors(
    model: SgrAResolveModel,
    mb_ref: Dict[str, Any],
    ob_ref: Dict[str, Any],
) -> Path:
    """Build results/sgra_resolve_followup/fig_sgra_sky_posteriors.{pdf,png}."""
    bayes_dir = RESULTS_DIR / "bayes"
    ob_xi = np.load(bayes_dir / "original_bayes_draws.npz", allow_pickle=False)["sky_draws"]
    mb_xi = np.load(bayes_dir / "matched_bayes_draws.npz", allow_pickle=False)["sky_draws"]
    efp_ev = load_eval_endpoint("EFP-pHMC-r1", 64, 0, 100_000)
    if efp_ev is None or "sky_draws" not in efp_ev:
        raise RuntimeError("Missing EFP-pHMC-r1 t=100k sky_draws for Figure 2.")
    efp_xi = np.asarray(efp_ev["sky_draws"], dtype=np.float64)

    pix_area_uas2 = 2.5 * 2.5

    def _to_sky_imgs(xi_arr: np.ndarray) -> np.ndarray:
        imgs_jy = np.asarray(model.sky_images_batch(jnp.asarray(xi_arr, dtype=jnp.float64)))
        return np.swapaxes(imgs_jy, 1, 2) * (1000.0 / pix_area_uas2)

    ob_imgs = _to_sky_imgs(ob_xi)
    mb_imgs = _to_sky_imgs(mb_xi)
    efp_imgs = _to_sky_imgs(efp_xi)

    def _diverse_indices(imgs: np.ndarray, k_sel: int = 4) -> List[int]:
        flat = imgs.reshape(imgs.shape[0], -1)
        center = np.mean(flat, axis=0)
        d0 = np.sum(np.square(flat - center[None, :]), axis=1)
        chosen = [int(np.argmax(d0))]
        for _ in range(k_sel - 1):
            min_d = np.min(
                np.stack(
                    [np.sum(np.square(flat - flat[c][None, :]), axis=1) for c in chosen], axis=0
                ),
                axis=0,
            )
            chosen.append(int(np.argmax(min_d)))
        return chosen

    def _diag_tag(d: Dict[str, Any]) -> str:
        if "ring_diam_mean" in d and "train_pred_chi2" in d:
            return (
                f"$\\chi^2_{{\\mathrm{{pred}}}}={float(d['train_pred_chi2']):.2f},\\; "
                f"d={float(d['ring_diam_mean']):.1f}\\,\\mu\\mathrm{{as}}$"
            )
        return ""

    beta_ratio = float(model.lam) / float(model.n_train)
    rows_data = [
        (
            f"Original-Bayes\n($\\lambda_{{\\mathrm{{Bayes}}}} = n_{{\\mathrm{{train}}}}$)\n{_diag_tag(ob_ref)}",
            ob_imgs,
        ),
        (
            f"Matched-Bayes\n($\\lambda_{{\\mathrm{{Bayes}}}} = {beta_ratio:.2g} n_{{\\mathrm{{train}}}}$)\n{_diag_tag(mb_ref)}",
            mb_imgs,
        ),
        (
            f"PrO EFP-pHMC\n($Q_{{z_{{100\\mathrm{{k}}}}}},\\; \\lambda = {beta_ratio:.2g} n_{{\\mathrm{{train}}}}$)\n{_diag_tag(efp_ev)}",
            efp_imgs,
        ),
    ]

    vmax_mean = float(
        np.percentile(np.concatenate([np.mean(im, axis=0).ravel() for _, im in rows_data]), 99.7)
    )
    vmax_draw = float(
        np.percentile(np.concatenate([im[:16].ravel() for _, im in rows_data]), 99.6)
    )
    vmax_sd = float(
        np.percentile(np.concatenate([np.std(im, axis=0).ravel() for _, im in rows_data]), 99.7)
    )

    fig, axes = plt.subplots(3, 6, figsize=(14.8, 7.6), sharex=True, sharey=True)
    extent = [60.0, -60.0, -60.0, 60.0]

    col_titles = [
        "Posterior Mean $\\mathbb{E}_Q[I]$",
        "Posterior SD $\\mathrm{SD}_Q[I]$",
        "Posterior Draw #1",
        "Posterior Draw #2",
        "Posterior Draw #3",
        "Posterior Draw #4",
    ]

    for r_i, (r_label, imgs) in enumerate(rows_data):
        mean_im = np.mean(imgs, axis=0)
        sd_im = np.std(imgs, axis=0)
        sel = _diverse_indices(imgs, k_sel=4)

        axes[r_i, 0].imshow(
            mean_im, origin="lower", extent=extent, cmap="afmhot", vmin=0.0, vmax=vmax_mean
        )
        axes[r_i, 1].imshow(
            sd_im, origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=vmax_sd
        )
        for c_k, d_idx in enumerate(sel):
            axes[r_i, 2 + c_k].imshow(
                imgs[d_idx], origin="lower", extent=extent, cmap="afmhot", vmin=0.0, vmax=vmax_draw
            )
            tot_flux = float(np.sum(imgs[d_idx]) * pix_area_uas2 / 1000.0)
            axes[r_i, 2 + c_k].text(
                0.05,
                0.06,
                f"$F={tot_flux:.2f}\\,\\mathrm{{Jy}}$",
                transform=axes[r_i, 2 + c_k].transAxes,
                color="white",
                fontsize=7.2,
                bbox={"facecolor": "black", "alpha": 0.45, "pad": 1.5, "edgecolor": "none"},
            )

        axes[r_i, 0].set_ylabel(
            f"{r_label}\n$\\Delta\\mathrm{{Dec}}$ ($\\mu\\mathrm{{as}}$)", fontsize=8.0
        )
        if r_i == 0:
            for c_j, c_title in enumerate(col_titles):
                axes[0, c_j].set_title(c_title, fontsize=9.2)

    for c_j in range(6):
        axes[2, c_j].set_xlabel("$\\Delta\\mathrm{RA}$ ($\\mu\\mathrm{as}$)", fontsize=8.8)

    fig.suptitle(
        "EHT 2017 Sgr A* (`097` LO HOPS, $k = 48 \\times 48 = 2{,}304$): Static Bayes Concentration vs. PrO Hotspot Mixture Diversity",
        fontsize=11.0,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])

    out_pdf = RESULTS_DIR / "fig_sgra_sky_posteriors.pdf"
    out_png = RESULTS_DIR / "fig_sgra_sky_posteriors.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def main() -> None:
    dataset = preprocess_sgra_097_lo_hops()
    cfg = load_json(RESULTS_DIR / "config_locked.json")
    model = SgrAResolveModel(dataset, lam=float(cfg["lam"]))

    sel_candidates = [
        RESULTS_DIR / "exp1_report.json",
        RESULTS_DIR / "exp1_seed0_report.json",
        RESULTS_DIR / "exp1_selection.json",
    ]
    sel_data = None
    for p in sel_candidates:
        if p.exists():
            sel_data = load_json(p)
            break
    if sel_data is None:
        raise RuntimeError("Run `scripts/run_sgra_experiment.py --stage exp1_seed0` (or `exp1`) first.")

    table_methods = sel_data["table_methods"]
    best_ula_id = sel_data["best_ula_id"]
    best_mfld_id = sel_data["best_mfld_id"]

    mb_ref = load_json(RESULTS_DIR / "bayes" / "matched_bayes_summary.json")
    ob_ref = load_json(RESULTS_DIR / "bayes" / "original_bayes_summary.json")

    csv_path = generate_summary_table(model, table_methods, best_mfld_id, mb_ref, ob_ref)
    print(f"[Saved] {csv_path}")

    fig1_path = generate_fig1_gap_and_residual(best_ula_id, best_mfld_id, mb_ref, ob_ref)
    print(f"[Saved] {fig1_path}")

    fig_n_path = generate_fig_particle_scaling(best_mfld_id, mb_ref, ob_ref)
    if fig_n_path is not None:
        print(f"[Saved] {fig_n_path}")

    fig2_path = generate_fig2_sky_posteriors(model, mb_ref, ob_ref)
    print(f"[Saved] {fig2_path}")


if __name__ == "__main__":
    main()
