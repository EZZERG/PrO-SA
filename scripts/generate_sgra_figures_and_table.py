#!/usr/bin/env python3
"""Generate publication summary table and trajectory/sky figures (§10) for Sgr A* 100k PrO:
  1. results/sgra_resolve_100k/table_sgra_fit_and_nll.csv
  2. results/sgra_resolve_100k/fig_sgra_100k_gap_and_residual.pdf (and .png)
     -- All 6 `0 -> 100k` trajectories: G_debiased, G_U_quad, R_dual, D_hat, Training NLL, Held-Out Scan NLL
  3. results/sgra_resolve_100k/fig_sgra_particle_scaling.pdf (and .png)
     -- Particle-count scaling N in {16, 64, 128} for EFP-pHMC vs MFLD
  4. results/sgra_resolve_100k/fig_sgra_sky_posteriors.pdf (and .png)
     -- Posterior sky reconstructions & diverse posterior draws (Original-Bayes, Matched-Bayes, EFP-pHMC)
"""

from __future__ import annotations

import csv
import json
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

RESULTS_DIR = REPO_ROOT / "results" / "sgra_resolve_100k"
SEED0_STEPS = [
    0,
    1_000,
    10_000,
    20_000,
    30_000,
    40_000,
    50_000,
    60_000,
    70_000,
    80_000,
    90_000,
    100_000,
]
MULTI_SEED_STEPS = [0, 1_000, 10_000, 30_000, 60_000, 100_000]


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_eval_full(method_id: str, n_p: int, seed: int, step_t: int) -> Dict[str, Any] | None:
    eval_dir = RESULTS_DIR / "runs" / f"{method_id}_N{n_p}" / f"seed_{seed}" / "offline_eval"
    jp = eval_dir / f"eval_t{step_t:06d}.json"
    npzp = eval_dir / f"eval_t{step_t:06d}.npz"
    if not jp.exists():
        return None
    out = load_json(jp)
    if npzp.exists():
        with np.load(npzp, allow_pickle=False) as d:
            for k in d.files:
                out[k] = d[k]
    return out


def _fmt_mean_sd(
    vals: Sequence[float], sci: bool = False, digits: int = 4
) -> Tuple[float, float, str]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if sci:
        return m, s, f"{m:.2e} +/- {s:.2e}"
    return m, s, f"{m:.{digits}f} +/- {s:.{digits}f}"


def generate_summary_table(
    model: SgrAResolveModel,
    table_methods: Sequence[str],
    mb_ref: Dict[str, Any],
    ob_ref: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Path:
    """Build results/sgra_resolve_100k/table_sgra_fit_and_nll.csv (§10.1)."""
    out_csv = RESULTS_DIR / "table_sgra_fit_and_nll.csv"

    fieldnames = [
        "method_id",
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
        "wall_sec_mean",
        "wall_sec_sd",
        "gates_passed_count",
        "unresolved_count",
    ]

    group_map = {
        "EFP-pHMC-r1": "Primary EFP",
        "EFP-pMALA-r2": "MALA Matched",
        "EFP-pMALA-r1": "Minimal Effort",
        "EFP-GHMC-MEADS": "Adaptive HMC",
        "EFP-pCN-r4": "Grad-Free pCN",
        "EFP-SGHMC-c256": "Minibatch SGHMC",
        "Restarted-EFP": "Persistence Ablation",
    }

    rows: List[Dict[str, Any]] = []

    for mid in table_methods:
        grp = group_map.get(
            mid,
            "Comp. Baseline (ULA)"
            if mid.startswith("EFP-ULA")
            else ("Comp. Baseline (MFLD)" if mid.startswith("MFLD") else "Baseline"),
        )
        evs_100k = []
        walls = []
        late_j_vals = []
        for s in seeds:
            ev = load_eval_full(mid, 64, s, 100_000)
            if ev is not None:
                evs_100k.append(ev)
            meta_p = RESULTS_DIR / "runs" / f"{mid}_N64" / f"seed_{s}" / "run_meta.json"
            if meta_p.exists():
                walls.append(float(load_json(meta_p)["total_wall_sec"]))

            cand_late = SEED0_STEPS if s == 0 else MULTI_SEED_STEPS
            late_list = [
                load_eval_full(mid, 64, s, st) for st in cand_late if st >= 50_000
            ]
            late_list_valid = [x for x in late_list if x is not None]
            if len(late_list_valid) >= 2:
                lm = evaluate_late_mixture_from_summaries(model, late_list_valid)
                late_j_vals.append(lm["primal_obj"])

        if not evs_100k:
            continue

        gd_m, gd_s, gd_f = _fmt_mean_sd([x["gap_debiased"] for x in evs_100k], sci=True)
        uq_m, uq_s, uq_f = _fmt_mean_sd([x["gap_u_quad"] for x in evs_100k], sci=True)
        rd_m, rd_s, rd_f = _fmt_mean_sd([x["r_dual"] for x in evs_100k], sci=True)
        do_m, do_s, do_f = _fmt_mean_sd([x["dual_obj"] for x in evs_100k], digits=2)
        po_m, po_s, po_f = _fmt_mean_sd([x["primal_obj"] for x in evs_100k], digits=2)
        tn_m, tn_s, tn_f = _fmt_mean_sd([x["train_nll"] for x in evs_100k], digits=4)
        bn_m, bn_s, bn_f = _fmt_mean_sd([x["bank_train_nll"] for x in evs_100k], digits=4)
        te_m, te_s, te_f = _fmt_mean_sd([x["test_nll"] for x in evs_100k], digits=4)
        ta_m, ta_s, _ = _fmt_mean_sd([x["test_nll_amp"] for x in evs_100k], digits=4)
        tc_m, tc_s, _ = _fmt_mean_sd([x["test_nll_cp"] for x in evs_100k], digits=4)
        cr_m, cr_s, cr_f = _fmt_mean_sd([x["test_amp_crps"] for x in evs_100k], digits=5)
        w_m, w_s, _ = _fmt_mean_sd(walls, digits=1) if walls else (float("nan"), 0.0, "")
        lj_m = float(np.mean(late_j_vals)) if late_j_vals else float("nan")
        lj_s = float(np.std(late_j_vals, ddof=1)) if len(late_j_vals) > 1 else 0.0

        rows.append(
            {
                "method_id": mid,
                "group": grp,
                "N": 64,
                "n_seeds": len(evs_100k),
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
                "wall_sec_mean": w_m,
                "wall_sec_sd": w_s,
                "gates_passed_count": sum(1 for x in evs_100k if x.get("gates_passed", True)),
                "unresolved_count": sum(1 for x in evs_100k if x.get("unresolved", False)),
            }
        )

    for b_id, b_grp, b_ref in [
        ("Matched-Bayes", "Bayes Ref. 1 (lambda_Bayes = lambda)", mb_ref),
        ("Original-Bayes", "Bayes Ref. 2 (lambda_Bayes = n_train)", ob_ref),
    ]:
        unres_b = int(bool(b_ref.get("unresolved", False)))
        rows.append(
            {
                "method_id": b_id,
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
    """Build results/sgra_resolve_100k/fig_sgra_100k_gap_and_residual.pdf (§10.2),
    showing all 6 `0 -> 100k` trajectories:
      A. G_debiased(z_t) (+ plug-in Jensen stall inset)
      B. G_U_quad(z_t)
      C. Training Predictive NLL (0 -> 100k)
      D. R_dual(z_t) = (1/n)||F(z_t)||^2
      E. Thermodynamic Dual D_hat(nabla L(z_t))
      F. Held-Out Scan Predictive NLL (0 -> 100k)
    """
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.2,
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
        ("EFP-pHMC-r1", "EFP-pHMC ($r_{\\mathrm{in}}=1, L=2$)", "#1f77b4", "-", "o", 2.0),
        ("EFP-pMALA-r2", "EFP-pMALA ($r_{\\mathrm{in}}=2$)", "#2ca02c", "-", "s", 1.7),
        ("EFP-pMALA-r1", "EFP-pMALA ($r_{\\mathrm{in}}=1$)", "#17becf", "--", "^", 1.5),
        ("EFP-GHMC-MEADS", "EFP-GHMC-MEADS", "#9467bd", "-", "D", 1.7),
        ("EFP-pCN-r4", "EFP-pCN ($r_{\\mathrm{in}}=4$)", "#8c564b", "-.", "v", 1.5),
        ("EFP-SGHMC-c256", "EFP-SGHMC ($c=256$)", "#ff7f0e", "--", "P", 1.6),
        (best_ula_id, "EFP-ULA (const $\\alpha$)", "#d62728", ":", "X", 1.7),
        ("Restarted-EFP", "Restarted-EFP ($\\theta_t \\leftarrow \\theta_0$)", "#e377c2", "--", "*", 1.6),
        (best_mfld_id, "MFLD ($N=64$)", "#bcbd22", "-.", "<", 1.6),
    ]

    for mid, label, color, ls, marker, lw in style_specs:
        xs, g_vals, uq_vals, r_vals, d_vals, tr_vals, te_vals = [], [], [], [], [], [], []
        for st in SEED0_STEPS:
            ev = load_eval_full(mid, 64, 0, st)
            if ev is not None:
                xs.append(st)
                g_vals.append(max(float(ev["gap_debiased"]), 1e-7))
                uq_vals.append(max(float(ev["gap_u_quad"]), 1e-7))
                r_vals.append(max(float(ev["r_dual"]), 1e-9))
                d_vals.append(float(ev["dual_obj"]))
                is_mfld = mid.startswith("MFLD")
                tr_vals.append(float(ev["bank_train_nll" if is_mfld else "train_nll"]))
                te_vals.append(float(ev["bank_test_nll" if is_mfld else "test_nll"]))

        if not xs:
            continue

        xs_k = [t / 1000.0 for t in xs]
        ax_gap.plot(
            xs, g_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw
        )
        ax_uqd.plot(
            xs, uq_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw
        )
        ax_res.plot(
            xs, r_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.0, lw=lw
        )
        ax_dua.plot(
            xs_k, d_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=3.8, lw=lw
        )
        ax_trn.plot(
            xs_k, tr_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=3.8, lw=lw
        )
        ax_ten.plot(
            xs_k, te_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=3.8, lw=lw
        )

        # Overlay multi-seed +/- 1 SD error bars when Seeds 1..4 are available
        for st_ms in MULTI_SEED_STEPS:
            evs_ms = [
                load_eval_full(mid, 64, s_i, st_ms)
                for s_i in (0, 1, 2, 3, 4)
            ]
            evs_ms = [e for e in evs_ms if e is not None]
            if len(evs_ms) >= 3 and mid in ("EFP-pHMC-r1", "Restarted-EFP", best_ula_id, best_mfld_id):
                is_mfld = mid.startswith("MFLD")
                tr_m = float(np.mean([e["bank_train_nll" if is_mfld else "train_nll"] for e in evs_ms]))
                tr_s = float(np.std([e["bank_train_nll" if is_mfld else "train_nll"] for e in evs_ms], ddof=1))
                ax_trn.errorbar(
                    [st_ms / 1000.0], [tr_m], yerr=[tr_s], fmt="none", ecolor=color, alpha=0.45, capsize=2.2
                )

    # Configure symlog(0 -> 100k) + log-y on Panels A, B, D and draw O(1/t) reference lines on [1k, 100k]
    ref_t = np.geomspace(1_000.0, 100_000.0, 64)
    phmc_1k = load_eval_full("EFP-pHMC-r1", 64, 0, 1_000)
    if phmc_1k is not None:
        ax_gap.plot(
            ref_t,
            max(float(phmc_1k["gap_debiased"]), 1e-6) * 0.65 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )
        ax_uqd.plot(
            ref_t,
            max(float(phmc_1k["gap_u_quad"]), 1e-6) * 0.65 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )
        ax_res.plot(
            ref_t,
            max(float(phmc_1k["r_dual"]), 1e-8) * 0.65 * (1_000.0 / ref_t),
            "k--",
            lw=1.25,
            alpha=0.75,
            label="$O(t^{-1})$ ref.",
        )

    for ax_log in (ax_gap, ax_uqd, ax_res):
        ax_log.set_xscale("symlog", linthresh=1000.0, linscale=0.42)
        ax_log.set_yscale("log")
        ax_log.set_xlim(-60.0, 115_000.0)
        ax_log.set_xticks([0, 1_000, 10_000, 100_000])
        ax_log.set_xticklabels(["$0$", "$10^3$", "$10^4$", "$10^5$"])
        ax_log.grid(True, which="both", alpha=0.25)

    ax_gap.set_ylabel("Debiased Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}(z_t)$")
    ax_gap.set_title("A. Debiased Normalized Gap ($0 \\to 100\\mathrm{k}$)")
    ax_gap.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.9, fontsize=6.4)

    # Inset in Panel A: Plug-in Jensen stall vs Debiased & U-quad on EFP-pHMC
    ax_ins = ax_gap.inset_axes([0.55, 0.56, 0.42, 0.40])
    ins_t, g_plug_v, g_deb_v, g_uq_v = [], [], [], []
    for st in [t for t in SEED0_STEPS if t >= 1_000]:
        ev = load_eval_full("EFP-pHMC-r1", 64, 0, st)
        if ev is not None:
            ins_t.append(st)
            g_plug_v.append(max(float(ev["gap_plugin"]), 1e-7))
            g_deb_v.append(max(float(ev["gap_debiased"]), 1e-7))
            g_uq_v.append(max(float(ev["gap_u_quad"]), 1e-7))
    if ins_t:
        ax_ins.loglog(ins_t, g_plug_v, color="#7f7f7f", ls="--", lw=1.2, label="Plug-in")
        ax_ins.loglog(ins_t, g_deb_v, color="#1f77b4", ls="-", lw=1.3, label="Debiased")
        ax_ins.loglog(ins_t, g_uq_v, color="#2ca02c", ls=":", lw=1.4, label="U-quad")
        ax_ins.tick_params(axis="both", labelsize=6.0)
        ax_ins.set_title("Plug-in Stall vs Debiased", fontsize=6.6, pad=2)
        ax_ins.legend(loc="lower left", fontsize=5.5, frameon=True, framealpha=0.85)

    ax_uqd.set_ylabel("Asymptotic Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{U\\text{-}quad}}(z_t)$")
    ax_uqd.set_title("B. Unbiased U-Statistic Gap ($0 \\to 100\\mathrm{k}$)")

    ax_res.set_xlabel("Outer Iteration $t$ ($0 \\to 100\\mathrm{k}$)")
    ax_res.set_ylabel("Squared Dual Residual $\\widehat{\\mathcal{R}}_{\\mathrm{dual}}(z_t)$")
    ax_res.set_title("D. Unbiased Squared Dual Residual ($0 \\to 100\\mathrm{k}$)")

    # Panel E: Thermodynamic Dual Objective D_hat
    ax_dua.axhline(
        float(mb_ref["primal_obj"]),
        color="#111111",
        ls="--",
        lw=1.3,
        label=f"Matched-Bayes $\\widehat{{J}}$: {mb_ref['primal_obj']:.2f}",
    )
    ax_dua.set_yscale("symlog", linthresh=200.0)
    ax_dua.set_ylim(top=400.0)
    ax_dua.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_dua.set_ylabel("Thermodynamic Dual $\\widehat{\\mathcal{D}}(\\nabla L(z_t))$")
    ax_dua.set_title("E. Thermodynamic Dual Ascent ($0 \\to 100\\mathrm{k}$)")
    ax_dua.grid(True, which="both", alpha=0.25)
    ax_dua.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.6)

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
    """Build results/sgra_resolve_100k/fig_sgra_particle_scaling.pdf comparing N in {16, 64, 128}."""
    n_vals = [16, 64, 128]
    phmc_qz_m, phmc_qz_s = [], []
    phmc_bk_m, phmc_bk_s = [], []
    mfld_bk_m, mfld_bk_s = [], []
    phmc_te_m, phmc_te_s = [], []
    mfld_te_m, mfld_te_s = [], []
    phmc_gap_m, mfld_gap_m = [], []
    n_seeds_found = 0

    for n_v in n_vals:
        p_evs = [load_eval_full("EFP-pHMC-r1", n_v, s, 100_000) for s in (0, 1, 2)]
        p_evs = [x for x in p_evs if x is not None]
        m_evs = [load_eval_full(best_mfld_id, n_v, s, 100_000) for s in (0, 1, 2)]
        m_evs = [x for x in m_evs if x is not None]
        if not p_evs or not m_evs:
            return None
        n_seeds_found = max(n_seeds_found, len(p_evs))

        phmc_qz_m.append(float(np.mean([x["train_nll"] for x in p_evs])))
        phmc_qz_s.append(float(np.std([x["train_nll"] for x in p_evs], ddof=1)) if len(p_evs) > 1 else 0.0)
        phmc_bk_m.append(float(np.mean([x["bank_train_nll"] for x in p_evs])))
        phmc_bk_s.append(float(np.std([x["bank_train_nll"] for x in p_evs], ddof=1)) if len(p_evs) > 1 else 0.0)
        mfld_bk_m.append(float(np.mean([x["bank_train_nll"] for x in m_evs])))
        mfld_bk_s.append(float(np.std([x["bank_train_nll"] for x in m_evs], ddof=1)) if len(m_evs) > 1 else 0.0)

        phmc_te_m.append(float(np.mean([x["test_nll"] for x in p_evs])))
        phmc_te_s.append(float(np.std([x["test_nll"] for x in p_evs], ddof=1)) if len(p_evs) > 1 else 0.0)
        mfld_te_m.append(float(np.mean([x["bank_test_nll"] for x in m_evs])))
        mfld_te_s.append(float(np.std([x["bank_test_nll"] for x in m_evs], ddof=1)) if len(m_evs) > 1 else 0.0)

        phmc_gap_m.append(max(float(np.mean([x["gap_debiased"] for x in p_evs])), 1e-7))
        mfld_gap_m.append(max(float(np.mean([x["gap_debiased"] for x in m_evs])), 1e-7))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x_pos = np.arange(len(n_vals), dtype=np.float64)
    w = 0.18

    ax_l.errorbar(x_pos - w, phmc_qz_m, yerr=phmc_qz_s, fmt="o-", color="#1f77b4", lw=1.9, capsize=4, label="EFP-pHMC ($Q_{z_{100\\mathrm{k}}}$)")
    ax_l.errorbar(x_pos, phmc_bk_m, yerr=phmc_bk_s, fmt="s--", color="#17becf", lw=1.6, capsize=4, label="EFP-pHMC (Bank $\\theta_{100\\mathrm{k}}$)")
    ax_l.errorbar(x_pos + w, mfld_bk_m, yerr=mfld_bk_s, fmt="^-", color="#ff7f0e", lw=1.9, capsize=4, label="MFLD (Bank $\\theta_{100\\mathrm{k}}$)")
    ax_l.axhline(float(mb_ref["train_nll"]), color="#111111", ls="--", lw=1.2, label="Matched-Bayes")
    ax_l.set_xticks(x_pos)
    ax_l.set_xticklabels([f"$N = {n_v}$" for n_v in n_vals])
    ax_l.set_ylabel("Training Predictive NLL at $t = 100\\mathrm{k}$")
    ax_l.set_title(f"A. In-Sample Fit vs. Bank Size $N$ ({n_seeds_found}-Seed)")
    ax_l.grid(True, alpha=0.25)
    ax_l.legend(loc="best", frameon=True, fontsize=7.8)

    ax_r.errorbar(x_pos - 0.5 * w, phmc_te_m, yerr=phmc_te_s, fmt="o-", color="#1f77b4", lw=1.9, capsize=4, label="EFP-pHMC Held-Out NLL")
    ax_r.errorbar(x_pos + 0.5 * w, mfld_te_m, yerr=mfld_te_s, fmt="^-", color="#ff7f0e", lw=1.9, capsize=4, label="MFLD Held-Out NLL")
    ax_r.axhline(float(mb_ref["test_nll"]), color="#111111", ls="--", lw=1.2, label="Matched-Bayes")
    ax_r.axhline(float(ob_ref["test_nll"]), color="#555555", ls=":", lw=1.2, label="Original-Bayes")
    ax_r2 = ax_r.twinx()
    ax_r2.plot(x_pos - 0.5 * w, phmc_gap_m, "d:", color="#1f77b4", alpha=0.65, label="EFP $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}$")
    ax_r2.plot(x_pos + 0.5 * w, mfld_gap_m, "d:", color="#ff7f0e", alpha=0.65, label="MFLD $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}$")
    ax_r2.set_yscale("log")
    ax_r2.set_ylabel("Debiased Gap $\\widehat{\\overline{\\mathcal{G}}}_{\\mathrm{deb}}$ (dotted)", fontsize=8.5)
    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels([f"$N = {n_v}$" for n_v in n_vals])
    ax_r.set_ylabel("Held-Out Scan NLL at $t = 100\\mathrm{k}$")
    ax_r.set_title(f"B. Held-Out NLL & Gap vs. Bank Size $N$ ({n_seeds_found}-Seed)")
    ax_r.grid(True, alpha=0.25)
    ax_r.legend(loc="best", frameon=True, fontsize=7.6)

    fig.tight_layout()
    out_pdf = RESULTS_DIR / "fig_sgra_particle_scaling.pdf"
    out_png = RESULTS_DIR / "fig_sgra_particle_scaling.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def generate_fig2_sky_posteriors(model: SgrAResolveModel) -> Path:
    """Build results/sgra_resolve_100k/fig_sgra_sky_posteriors.pdf (§10.3)."""
    bayes_dir = RESULTS_DIR / "bayes"
    ob_xi = np.load(bayes_dir / "original_bayes_draws.npz", allow_pickle=False)["sky_draws"]
    mb_xi = np.load(bayes_dir / "matched_bayes_draws.npz", allow_pickle=False)["sky_draws"]
    efp_ev = load_eval_full("EFP-pHMC-r1", 64, 0, 100_000)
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

    beta_ratio = float(model.lam) / float(model.n_train)
    rows_data = [
        ("Original-Bayes\n($\\lambda_{\\mathrm{Bayes}} = n_{\\mathrm{train}}$)", ob_imgs),
        (
            f"Matched-Bayes\n($\\lambda_{{\\mathrm{{Bayes}}}} = \\lambda = {beta_ratio:.2g} n_{{\\mathrm{{train}}}}$)",
            mb_imgs,
        ),
        (
            f"PrO EFP-pHMC\n($Q_{{z_{{100\\mathrm{{k}}}}}},\\; \\lambda = {beta_ratio:.2g} n_{{\\mathrm{{train}}}}$)",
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

    fig, axes = plt.subplots(3, 6, figsize=(14.5, 7.4), sharex=True, sharey=True)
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
            f"{r_label}\n$\\Delta\\mathrm{{Dec}}$ ($\\mu\\mathrm{{as}}$)", fontsize=8.6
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
        RESULTS_DIR / "seeds1_4_report.json",
        RESULTS_DIR / "seed0_report.json",
        RESULTS_DIR / "seed0_selection.json",
    ]
    sel_data = None
    for p in sel_candidates:
        if p.exists():
            sel_data = load_json(p)
            break
    if sel_data is None:
        raise RuntimeError("Run `scripts/run_sgra_experiment.py --stage seed0` first.")

    table_methods = sel_data["table_methods"]
    best_ula_id = sel_data["best_ula_id"]
    best_mfld_id = sel_data["best_mfld_id"]

    mb_ref = load_json(RESULTS_DIR / "bayes" / "matched_bayes_summary.json")
    ob_ref = load_json(RESULTS_DIR / "bayes" / "original_bayes_summary.json")

    csv_path = generate_summary_table(model, table_methods, mb_ref, ob_ref)
    print(f"[Saved] {csv_path}")

    fig1_path = generate_fig1_gap_and_residual(best_ula_id, best_mfld_id, mb_ref, ob_ref)
    print(f"[Saved] {fig1_path}")

    fig_n_path = generate_fig_particle_scaling(best_mfld_id, mb_ref, ob_ref)
    if fig_n_path is not None:
        print(f"[Saved] {fig_n_path}")

    fig2_path = generate_fig2_sky_posteriors(model)
    print(f"[Saved] {fig2_path}")


if __name__ == "__main__":
    main()
