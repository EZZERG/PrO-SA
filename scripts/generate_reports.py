"""Programmatic report generator for Experiments 1, 2, and 3 (FOLLOWUP_2.md & FOLLOWUP_3.md §3).

Reads `results/exp{1,2,3}_results.csv`, `results/exp{1,3}_h_sweep.csv`, and tuning/Part-A JSONs
(`results/exp1_tuning_b.json`, `results/exp{1,2,3}_tuning_h.json`, `results/exp3_part_a.json`) and generates:
  - `exp1_report.md` and `results/exp1_summary.md`
  - `exp2_report.md` and `results/exp2_summary.md`
  - `exp3_report.md` and `results/exp3_summary.md`

Guarantees zero divergence between CSV files and markdown tables, includes complete mathematical
specifications, transition kernel equations, tuning summaries, Part A force tables, h-sweep tables,
reports failures per checkpoint, reports both all-seed and surviving-seed `mean ± sd` whenever any
seed failed, and reports `stall_frac_gt100`, `max_rej_streak`, `jump_accept_rate`, and
`jump_basin_cross_frac` for every EFP row across all 3 experiments.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from pro_efp.exp1 import make_exp1_model_and_ref
from pro_efp.exp2 import make_exp2_model_and_ref
from pro_efp.exp3 import make_exp3_model_and_ref


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"


def fmt_metric(
    df_sub: pd.DataFrame,
    col: str,
    sci: bool = True,
    digits: int = 3,
    signed: bool = False,
) -> str:
    """Format `mean ± sd` across seeds. If any seed in `df_sub` failed, report both
    surviving-seed `mean ± sd` and all-seed `mean ± sd` (where failed seeds are NaN/penalized).
    """
    if df_sub.empty or col not in df_sub.columns:
        return "—"
    n_total = len(df_sub)
    n_fail = int(df_sub["failed"].sum()) if "failed" in df_sub.columns else 0
    ok_sub = df_sub[~df_sub["failed"]] if "failed" in df_sub.columns else df_sub
    vals_ok = np.asarray(ok_sub[col], dtype=np.float64)
    vals_ok = vals_ok[np.isfinite(vals_ok)]
    if vals_ok.size == 0:
        if n_fail == 0:
            return "—"
        return f"FAILED ({n_fail}/{n_total})"

    m_ok = float(np.mean(vals_ok))
    s_ok = float(np.std(vals_ok, ddof=1)) if vals_ok.size > 1 else 0.0
    sign_flag = "+" if signed else ""
    if sci:
        ok_str = f"`{m_ok:{sign_flag}.{digits}e} ± {s_ok:.2e}`"
    else:
        ok_str = f"`{m_ok:{sign_flag}.{digits}f} ± {s_ok:.{digits}f}`"

    if n_fail > 0:
        vals_all = np.asarray(df_sub[col], dtype=np.float64)
        if np.all(np.isfinite(vals_all)):
            m_all = float(np.mean(vals_all))
            s_all = float(np.std(vals_all, ddof=1)) if vals_all.size > 1 else 0.0
            if sci:
                all_str = f"`{m_all:{sign_flag}.{digits}e} ± {s_all:.2e}`"
            else:
                all_str = f"`{m_all:{sign_flag}.{digits}f} ± {s_all:.{digits}f}`"
        else:
            all_str = "`NaN ± NaN`"
        return f"surv ({n_total - n_fail}/{n_total}): {ok_str} / all: {all_str}"
    return ok_str


def fmt_tunables_meads(df_sub: pd.DataFrame) -> Dict[str, str]:
    """Extract mean ± sd of MEADS adapted parameters (eps, damping, rho, diag_P) from tunables JSON."""
    if df_sub.empty:
        return {"eps": "—", "damping": "—", "rho": "—", "diag_P": "—"}
    eps_list, damp_list, rho_list, p_list = [], [], [], []
    for t_str in df_sub["tunables"]:
        try:
            d = json.loads(t_str)
        except Exception:
            continue
        if d.get("eps") is not None:
            eps_list.append(float(d["eps"]))
        elif d.get("adapted_step_mean") is not None:
            eps_list.append(float(d["adapted_step_mean"]))
        if d.get("damping") is not None:
            damp_list.append(float(d["damping"]))
        if d.get("rho") is not None:
            rho_list.append(float(d["rho"]))
        if d.get("diag_P") is not None:
            p_list.append([float(x) for x in d["diag_P"]])

    def _ms(arr, digits=4):
        if not arr:
            return "—"
        a = np.asarray(arr, dtype=np.float64)
        return f"`{np.mean(a):.{digits}f} ± {np.std(a, ddof=1) if a.size > 1 else 0.0:.{digits}f}`"

    if p_list:
        p_arr = np.asarray(p_list, dtype=np.float64)  # (S, d)
        p_means = np.mean(p_arr, axis=0)
        if p_arr.shape[1] <= 2:
            p_str = "`[" + ", ".join(f"{x:.3f}" for x in p_means) + "]`"
        else:
            p_str = f"`mean={np.mean(p_means):.3f}, range=[{np.min(p_means):.3f}, {np.max(p_means):.3f}]`"
    else:
        p_str = "—"

    return {
        "eps": _ms(eps_list, 4),
        "damping": _ms(damp_list, 4),
        "rho": _ms(rho_list, 4),
        "diag_P": p_str,
    }


def generate_exp1_report() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1_results.csv")
    df_hs = pd.read_csv(RESULTS_DIR / "exp1_h_sweep.csv")
    with open(RESULTS_DIR / "exp1_tuning_b.json") as f:
        b_tuning = json.load(f)
    with open(RESULTS_DIR / "exp1_tuning_h.json") as f:
        h_tuning = json.load(f)

    lines: List[str] = [
        "# Experiment 1 — Exact 1-D Fixed-Point Benchmark, Small-$N$ Regime, Multimodal Recovery, and GHMC + MEADS Extension",
        "",
        "> **Programmatic Provenance**: Generated directly from [`results/exp1_results.csv`](file:///home/dev/pro_efp/results/exp1_results.csv) and [`results/exp1_h_sweep.csv`](file:///home/dev/pro_efp/results/exp1_h_sweep.csv) by [`scripts/generate_reports.py`](file:///home/dev/pro_efp/scripts/generate_reports.py). Every table reports failures per checkpoint; where any seed failed, both surviving-seed and all-seed `mean ± sd` are shown.",
        "",
        "## 0. Summary of Experimental Scope (`PLAN_v2.md`, `FOLLOWUP_2.md`, `FOLLOWUP_3.md`)",
        "",
        "1. **Benchmark Setup (`PLAN_v2.md` §4, `MATH_BLUEPRINT.md` §§1, 2, 7.1, 8.1)**:",
        "   - Sample size $n = 64$, coupling $\\lambda = \\sqrt{n} = 8$, prior $\\Pi = \\mathcal{N}(0, 9)$ ($\\sigma_0^2 = 9$).",
        "   - `smooth` regime: $32$ draws from $\\mathcal{N}(-1.2, 1.0^2)$ and $32$ draws from $\\mathcal{N}(+1.2, 1.0^2)$, with model scale $s_0 = 1.0$.",
        "   - `separated` regime: $46$ draws from $\\mathcal{N}(-1.5, 0.35^2)$ and $18$ draws from $\\mathcal{N}(+1.5, 0.35^2)$ ($46:18 \\approx 0.72:0.28$), with model scale $s_0 = 0.35$.",
        "   - Unsmoothed coordinate ($\\varepsilon = 0$): $z_t \\in \\operatorname{int}(\\Delta) = (0, \\infty)^n$ tracked in log-coordinates $\\ell_t = \\log z_t$, with exact fixed-point equation $z^\\star = \\mu(z^\\star)$.",
        "   - Exact 4-term certificate identity $G(z) := \\lambda D_L(\\mu(z), z) = \\mathrm{KL}(Q_z \\| Q^\\star) + \\mathrm{KL}(Q^\\star \\| Q_z) + \\lambda D_L(z^\\star, \\mu(z)) + \\lambda D_L(\\mu(z), z^\\star)$ and posterior error envelope $S(z) := \\max\\{\\mathrm{KL}(Q_z \\| Q^\\star), \\mathrm{KL}(Q^\\star \\| Q_z), J(Q_z) - J(Q^\\star)\\} \\le G(z)$.",
        "2. **Kernels & `FOLLOWUP_3.md` Extensions**:",
        "   - **`EFP` (`mala_jump`)**: Preconditioned MALA ($P = 1$, warm-up dual averaging during the first $1,000$ iterations to target acceptance $0.574$) mixed at $p_J = 0.2$ with the 4-component defensive independence jump proposal $q_{\\mathrm{jump}}(\\theta) = 0.45\\,\\mathcal{N}(-1.5, 0.5^2) + 0.45\\,\\mathcal{N}(+1.5, 0.5^2) + 0.05\\,\\mathcal{N}(0, 1.5^2) + 0.05\\,\\mathcal{N}(0, 3^2)$.",
        "   - **`EFP-GHMC` (`ghmc_jump`)**: Plain GHMC ($L_f = 5$, $\\rho = 0.9$, momentum flip on rejection, dual-averaged step size $\\varepsilon$ to target acceptance $0.80$) + prior jump ($p_J = 0.2$), providing a direct same-kernel control for `EFP-MEADS`.",
        "   - **`EFP-MEADS` (`ghmc_meads_jump`)**: Preconditioned GHMC ($L_f = 5$, momentum flip on rejection) + prior jump ($p_J = 0.2$) with step size $\\varepsilon$, damping/persistence $\\rho = \\exp(-\\gamma\\varepsilon)$, and diagonal preconditioner $P = \\operatorname{diag}(\\sigma^2)$ adapted via standard MEADS (Hoffman & Sountsov 2022 / BlackJAX `meads_adaptation`) across 128 warmup chains during $t < 1,000$ and frozen at $t = 1,000$.",
        "   - **`McLatchie2026-HMC-MEADS` (`hmc_meads`)**: Joint HMC on $\\Theta^N$ ($L_f = 5$) at $N = 4$ with $(P, \\varepsilon, \\rho)$ tuned by the same 128-chain MEADS warmup schedule.",
        "   - **Additional Regimes**: Closed-form predictive rows (`StandardBayes_lam_n` at $\\lambda = n = 64$ and `TemperedPosterior_lam_sqrtn` at $\\lambda = \\sqrt{n} = 8$), long-horizon runs to $T = 200,000$ on `smooth` $N \\in \\{1, 4\\}$ and `separated` $N \\in \\{1, 4, 8, 64\\}$, equal-evaluation `McLatchie2026` blocked Gibbs runs to $T = 100,000$ at $N \\in \\{8, 64\\}$, crossover cells $N \\in \\{16, 32\\}$ ($\\alpha \\in \\{2, 4\\}$) on `separated`, $p_J \\in \\{0.05, 0.5\\}$ sensitivity at $N = 4$, and dataset-seed `1–2` robustness runs.",
        "",
        "---",
        "",
        "## 1. Reference Fixed-Point Solutions ($\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 8$)",
        "",
        "| Target | Dataset Seed | Residual $\\|z^\\star - \\mu(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(A)$ | $\\mathrm{NLL}(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for target in ("smooth", "separated"):
        for dseed in (0, 1, 2):
            _, _, ref, _ = make_exp1_model_and_ref(target=target, dataset_seed=dseed)
            lines.append(
                f"| `{target}` | {dseed} | `{float(ref['rel_residual']):.2e}` | `{float(ref['w_star_A']):.6f}` | "
                f"`{float(ref['nll_star']):.6f}` | `{float(ref['lam_rho_star']):.4f}` | "
                f"`{float(ref['rel_diff_z_double']):.2e}` | `{float(ref['abs_diff_wA_double']):.2e}` | "
                f"`{float(ref['rel_diff_z_wide']):.2e}` | `{float(ref['abs_diff_wA_wide']):.2e}` |"
            )

    # Closed-form / exact baselines table + Hyperparameter Tuning summary
    lines.extend(
        [
            "",
            "## 2. Exact & Closed-Form Predictive Baselines ($Q^\\star$, $Q_{N=2}$, Standard Bayes $\\lambda=n=64$, Tempered Posterior $\\lambda=\\sqrt{n}=8$) & Hyperparameter Tuning",
            "",
            "### 2.1 Closed-Form Predictive Baselines (`dataset_seed = 0`)",
            "",
            "| Target | Dataset Seed | Baseline | $V(z)$ | $W_1(Q, Q^\\star)$ | $\\mathrm{KS}(Q, Q^\\star)$ | Held-out NLL | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Mode Mass $Q(A)$ | $|Q(A) - w^\\star(A)|$ |",
            "|---|---:|---|---|---|---|---|---|---|---|",
        ]
    )
    for target in ("smooth", "separated"):
        _, _, ref0, _ = make_exp1_model_and_ref(target=target, dataset_seed=0)
        lines.append(
            f"| `{target}` | 0 | `Q_star` ($\\varepsilon=0, \\lambda=8$) | `0.000e+00` | `0.000e+00` | `0.000e+00` | "
            f"`{float(ref0['nll_star']):.6f}` | `+0.000000` | `{float(ref0['w_star_A']):.6f}` | `0.000000` |"
        )
        sub_cf = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["checkpoint"] == 20000) & (df["variant"].isin(["exact_m2", "closed_form"]))]
        for _, r in sub_cf.iterrows():
            nll_diff_val = float(r["nll"]) - float(ref0["nll_star"])
            w_mass = float(r["tilt_mass_A"]) if np.isfinite(r["tilt_mass_A"]) else float(r["bank_frac_A"])
            lines.append(
                f"| `{target}` | 0 | `{r['method']}` | `{float(r['V']):.3e}` | `{float(r['w1']):.3e}` | `{float(r['ks']):.3e}` | "
                f"`{float(r['nll']):.6f}` | `{nll_diff_val:+.6f}` | `{w_mass:.6f}` | `{float(r['mode_weight_err']):.6f}` |"
            )

    lines.extend(
        [
            "",
            "### 2.2 Gain Offset $b$ and ULA Step-Size $h$ Tuning (`results/exp1_tuning_b.json`, `results/exp1_tuning_h.json`)",
            f"- **Selected EFP Gain Offset**: $b = {float(b_tuning['selected_b']):.1f}$ (with $a = 2.0$, giving $\\alpha_t = \\min(1, 2/(t + 20))$, frozen across all experiments).",
            "- **Tuned ULA Step Sizes $h$ (`WGF` and `EFP-ULA`, `dataset_seed = 0`)**:",
            "",
            "| Cell Key | Selected $h$ | $\\log_2 h$ | Tuning Objective (Median Final $V(z_T)$ on Seeds `0–2`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for k_h, v_h in sorted(h_tuning.items()):
        if "dseed0" in k_h:
            sh = float(v_h["selected_h"])
            l2h = int(round(math.log2(sh)))
            b_obj = float(v_h.get("median_V_by_h", {}).get(str(v_h["selected_h"]), v_h.get("best_median_V", float("nan"))))
            lines.append(f"| `{k_h}` | `{sh:.6g}` | `{l2h}` | `{b_obj:.3e}` |")

    # Main 20,000-iteration tables for smooth and separated
    main_methods_order = [
        "EFP",
        "EFP-GHMC",
        "EFP-MEADS",
        "EFP-ULA",
        "WGF",
        "McLatchie2026",
        "McLatchie2026-HMC-MEADS",
    ]
    for target in ("smooth", "separated"):
        lines.extend(
            [
                "",
                f"## 3. Main Results — `{target}` Target at $t = 20,000$ (`dataset_seed = 0`, `mean ± sd` across 10 evaluation seeds)",
                "",
                "| $N$ | Method | Kernel | Fails | $V(z_T)$ | $W_1(Q, Q^\\star)$ | $\\mathrm{KS}(Q, Q^\\star)$ | Held-out NLL | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | $G(z_T)$ | $S(z_T)$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. | Evals |",
                "|---:|---|---|---:|---|---|---|---|---|---|---|---|---:|---|---|---|---:|",
            ]
        )
        sub_t = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["checkpoint"] == 20000)]
        N_list = [1, 4, 8, 64] if target == "smooth" else [1, 4, 8, 16, 32, 64]
        for N in N_list:
            for method in main_methods_order:
                m_df = sub_t[(sub_t["N"] == N) & (sub_t["method"] == method)]
                if m_df.empty:
                    continue
                k_lbl = str(m_df["kernel"].iloc[0])
                n_fail = int(m_df["failed"].sum())
                fails_str = f"{n_fail}/{len(m_df)}"
                evals_m = int(round(float(m_df["evals"].mean())))
                max_strk = int(m_df["max_rej_streak"].max())
                lines.append(
                    f"| {N} | `{method}` | `{k_lbl}` | {fails_str} | "
                    f"{fmt_metric(m_df, 'V')} | {fmt_metric(m_df, 'w1')} | {fmt_metric(m_df, 'ks')} | "
                    f"{fmt_metric(m_df, 'nll', sci=False, digits=4)} | {fmt_metric(m_df, 'mode_weight_err', sci=False, digits=4)} | "
                    f"{fmt_metric(m_df, 'G_bar')} | {fmt_metric(m_df, 'G')} | {fmt_metric(m_df, 'S')} | "
                    f"`{max_strk}` | {fmt_metric(m_df, 'stall_frac_gt100', sci=False, digits=4)} | "
                    f"{fmt_metric(m_df, 'jump_accept_rate', sci=False, digits=4)} | {fmt_metric(m_df, 'jump_basin_cross_frac', sci=False, digits=4)} | "
                    f"`{evals_m:,}` |"
                )

    # Section 4: Long-Horizon Extension (T = 200,000, checkpoints +{50k, 100k, 200k})
    lines.extend(
        [
            "",
            "## 4. Long-Horizon Extension ($T = 200,000$, Checkpoints $\\{20\\mathrm{k}, 50\\mathrm{k}, 100\\mathrm{k}, 200\\mathrm{k}\\}$, `dataset_seed = 0`)",
            "",
            "- Includes `smooth` $N \\in \\{1, 4\\}$ and `separated` $N \\in \\{1, 4, 8, 64\\}$.",
            "",
            "| Target | $N$ | Method | Kernel | Fails@200k | $V(z_{20\\mathrm{k}})$ | $V(z_{50\\mathrm{k}})$ | $V(z_{100\\mathrm{k}})$ | $V(z_{200\\mathrm{k}})$ | $W_1$ @ $200\\mathrm{k}$ | $|\\hat{w}(A)-w^\\star(A)|$ @ $200\\mathrm{k}$ | $\\bar{G}(z_{200\\mathrm{k}})$ | Stall Frac @ $200\\mathrm{k}$ | Jump Acc. @ $200\\mathrm{k}$ | Basin-Cross @ $200\\mathrm{k}$ |",
            "|---|---:|---|---|---:|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for target in ("smooth", "separated"):
        N_lh = (1, 4) if target == "smooth" else (1, 4, 8, 64)
        for N in N_lh:
            for method in main_methods_order:
                sub_m = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["N"] == N) & (df["method"] == method)]
                c200 = sub_m[sub_m["checkpoint"] == 200000]
                if c200.empty:
                    continue
                k_lbl = str(c200["kernel"].iloc[0])
                fails_200 = f"{int(c200['failed'].sum())}/{len(c200)}"
                v20 = fmt_metric(sub_m[sub_m["checkpoint"] == 20000], "V")
                v50 = fmt_metric(sub_m[sub_m["checkpoint"] == 50000], "V")
                v100 = fmt_metric(sub_m[sub_m["checkpoint"] == 100000], "V")
                v200 = fmt_metric(c200, "V")
                w1_200 = fmt_metric(c200, "w1")
                we_200 = fmt_metric(c200, "mode_weight_err", sci=False, digits=4)
                gb_200 = fmt_metric(c200, "G_bar")
                sf_200 = fmt_metric(c200, "stall_frac_gt100", sci=False, digits=4)
                ja_200 = fmt_metric(c200, "jump_accept_rate", sci=False, digits=4)
                jc_200 = fmt_metric(c200, "jump_basin_cross_frac", sci=False, digits=4)
                lines.append(
                    f"| `{target}` | {N} | `{method}` | `{k_lbl}` | {fails_200} | {v20} | {v50} | {v100} | {v200} | "
                    f"{w1_200} | {we_200} | {gb_200} | {sf_200} | {ja_200} | {jc_200} |"
                )

    # Section 5: Equal-Evaluations Comparison (McLatchie2026 blocked Gibbs at 100,000 iters vs EFP / EFP-MEADS at 20,000 iters)
    lines.extend(
        [
            "",
            "## 5. Equal-Evaluations Regime ($N \\in \\{8, 64\\}$, Both Targets: `McLatchie2026` Blocked Gibbs at $t \\in \\{20\\mathrm{k}, 50\\mathrm{k}, 100\\mathrm{k}\\}$ vs. `EFP` / `EFP-GHMC` / `EFP-MEADS` at $t = 20\\mathrm{k}$)",
            "",
            "| Target | $N$ | Method | Checkpoint $t$ | Full-Data Evals | Fails | $V(z_t)$ | $W_1(Q, Q^\\star)$ | Held-out NLL | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_t)$ |",
            "|---|---:|---|---:|---:|---:|---|---|---|---|---|",
        ]
    )
    for target in ("smooth", "separated"):
        for N in (8, 64):
            for method, ckpts_eq in [
                ("EFP", [20000]),
                ("EFP-GHMC", [20000]),
                ("EFP-MEADS", [20000]),
                ("McLatchie2026", [20000, 50000, 100000]),
            ]:
                for ck in ckpts_eq:
                    sub_eq = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["N"] == N) & (df["method"] == method) & (df["checkpoint"] == ck)]
                    if sub_eq.empty:
                        continue
                    ev = int(round(float(sub_eq["evals"].mean())))
                    fl = f"{int(sub_eq['failed'].sum())}/{len(sub_eq)}"
                    lines.append(
                        f"| `{target}` | {N} | `{method}` | {ck} | `{ev:,}` | {fl} | "
                        f"{fmt_metric(sub_eq, 'V')} | {fmt_metric(sub_eq, 'w1')} | "
                        f"{fmt_metric(sub_eq, 'nll', sci=False, digits=4)} | "
                        f"{fmt_metric(sub_eq, 'mode_weight_err', sci=False, digits=4)} | "
                        f"{fmt_metric(sub_eq, 'G_bar')} |"
                    )

    # Section 6: Crossover Regime on `separated` (N in {8, 16, 32, 64})
    lines.extend(
        [
            "",
            "## 6. Crossover Regime on `separated` ($N \\in \\{8, 16, 32, 64\\}$, $\\alpha = N/8 \\in \\{1, 2, 4, 8\\}$ at $t = 20,000$)",
            "",
            "| $N$ ($\\alpha$) | Method | Kernel | Fails | $V(z_T)$ | $W_1(Q, Q^\\star)$ | $|\\hat{w}(A) - w^\\star(A)|$ | `tilt_mass_A` / `bank_frac_A` | $\\bar{G}(z_T)$ | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---|---|---:|---|---|---|---|---|---|---|",
        ]
    )
    for N in (8, 16, 32, 64):
        for method in ("EFP", "EFP-MEADS", "McLatchie2026"):
            sub_c = df[(df["target"] == "separated") & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["N"] == N) & (df["method"] == method) & (df["checkpoint"] == 20000)]
            if sub_c.empty:
                continue
            k_lbl = str(sub_c["kernel"].iloc[0])
            fl = f"{int(sub_c['failed'].sum())}/{len(sub_c)}"
            w_col = "tilt_mass_A" if method.startswith("EFP") else "bank_frac_A"
            lines.append(
                f"| {N} ({N//8}) | `{method}` | `{k_lbl}` | {fl} | "
                f"{fmt_metric(sub_c, 'V')} | {fmt_metric(sub_c, 'w1')} | "
                f"{fmt_metric(sub_c, 'mode_weight_err', sci=False, digits=4)} | "
                f"{fmt_metric(sub_c, w_col, sci=False, digits=4)} | "
                f"{fmt_metric(sub_c, 'G_bar')} | "
                f"{fmt_metric(sub_c, 'jump_accept_rate', sci=False, digits=4)} | "
                f"{fmt_metric(sub_c, 'jump_basin_cross_frac', sci=False, digits=4)} |"
            )

    # Section 7: p_J Sensitivity & Adverse Start & Ablations
    lines.extend(
        [
            "",
            "## 7. $p_J$ Sensitivity ($p_J \\in \\{0.0, 0.05, 0.2, 0.5\\}$ at $N = 4$ on `separated`), Adverse Start, and Ablations ($t = 20,000$)",
            "",
            "| Target | Variant | $N$ | Method | Kernel | Fails | $V(z_T)$ | $W_1$ | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---|---|---:|---|---|---:|---|---|---|---|---:|---|---|---|",
        ]
    )
    sub_abl = df[
        (df["dataset_seed"] == 0)
        & (df["checkpoint"] == 20000)
        & (~df["variant"].isin(["exact_m2", "closed_form"]))
        & (~df["variant"].str.startswith("hsweep"))
        & (
            (df["variant"] != "main")
            | ((df["target"] == "separated") & (df["N"] == 4) & (df["method"].isin(["EFP", "EFP-MEADS"])))
        )
    ]
    for _, grp in sub_abl.groupby(["target", "variant", "N", "method"], sort=False):
        r0 = grp.iloc[0]
        fl = f"{int(grp['failed'].sum())}/{len(grp)}"
        ms = int(grp["max_rej_streak"].max())
        lines.append(
            f"| `{r0['target']}` | `{r0['variant']}` | {int(r0['N'])} | `{r0['method']}` | `{r0['kernel']}` | {fl} | "
            f"{fmt_metric(grp, 'V')} | {fmt_metric(grp, 'w1')} | "
            f"{fmt_metric(grp, 'mode_weight_err', sci=False, digits=4)} | {fmt_metric(grp, 'G_bar')} | "
            f"`{ms}` | {fmt_metric(grp, 'stall_frac_gt100', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_accept_rate', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_basin_cross_frac', sci=False, digits=4)} |"
        )

    # Section 8: Adapted MEADS Parameters Table
    lines.extend(
        [
            "",
            "## 8. Adapted MEADS Parameters (`eps`, `damping`, `rho`, `diag_P` from `tunables` at $t = 20,000$, `dataset_seed = 0`)",
            "",
            "| Target | Variant | $N$ | Method | Kernel | $\\varepsilon$ (`mean ± sd`) | Damping (`mean ± sd`) | $\\rho$ (`mean ± sd`) | $\\mathrm{diag}(P)$ |",
            "|---|---|---:|---|---|---|---|---|---|",
        ]
    )
    sub_meads = df[
        (df["dataset_seed"] == 0)
        & (df["checkpoint"] == 20000)
        & (df["method"].isin(["EFP-MEADS", "EFP-GHMC", "McLatchie2026-HMC-MEADS"]))
    ]
    for (target, variant, N, method), grp in sub_meads.groupby(["target", "variant", "N", "method"], sort=False):
        t_info = fmt_tunables_meads(grp)
        k_lbl = str(grp["kernel"].iloc[0])
        lines.append(
            f"| `{target}` | `{variant}` | {int(N)} | `{method}` | `{k_lbl}` | "
            f"{t_info['eps']} | {t_info['damping']} | {t_info['rho']} | {t_info['diag_P']} |"
        )

    # Section 9: EFP Stall & Jump Diagnostics Across All Checkpoints for Every EFP Row
    lines.extend(
        [
            "",
            "## 9. Complete Checkpoint-by-Checkpoint Diagnostics for All EFP Rows (`dataset_seed = 0`)",
            "",
            "| Target | Variant | $N$ | Method | Kernel | Checkpoint $t$ | Fails | $V(z_t)$ | `tilt_mass_A` | `bank_frac_A` | $\\bar{G}(z_t)$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---|---|---:|---|---|---:|---:|---|---|---|---|---:|---|---|---|",
        ]
    )
    efp_all = df[
        (df["dataset_seed"] == 0)
        & (df["method"].str.startswith("EFP"))
        & (~df["variant"].str.startswith("hsweep"))
    ]
    for (target, variant, N, method), grp in efp_all.groupby(["target", "variant", "N", "method"], sort=False):
        k_lbl = str(grp["kernel"].iloc[0])
        for ckpt, c_df in grp.groupby("checkpoint"):
            fl = f"{int(c_df['failed'].sum())}/{len(c_df)}"
            ms = int(c_df["max_rej_streak"].max())
            lines.append(
                f"| `{target}` | `{variant}` | {int(N)} | `{method}` | `{k_lbl}` | {int(ckpt)} | {fl} | "
                f"{fmt_metric(c_df, 'V')} | {fmt_metric(c_df, 'tilt_mass_A', sci=False, digits=4)} | "
                f"{fmt_metric(c_df, 'bank_frac_A', sci=False, digits=4)} | {fmt_metric(c_df, 'G_bar')} | "
                f"`{ms}` | {fmt_metric(c_df, 'stall_frac_gt100', sci=False, digits=4)} | "
                f"{fmt_metric(c_df, 'jump_accept_rate', sci=False, digits=4)} | "
                f"{fmt_metric(c_df, 'jump_basin_cross_frac', sci=False, digits=4)} |"
            )

    # Section 10: Multi-Dataset Robustness (dataset_seed in {0, 1, 2})
    lines.extend(
        [
            "",
            "## 10. Multi-Dataset Robustness (`separated`, `dataset_seed` $\\in \\{0, 1, 2\\}$, $t = 20,000$)",
            "",
            "| Dataset Seed | Variant | $N$ | Method | Kernel | Fails | $V(z_T)$ | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---|---:|---|---|---:|---|---|---|---|---|---|",
        ]
    )
    sub_rob = df[
        (df["target"] == "separated")
        & (df["checkpoint"] == 20000)
        & (df["N"].isin([1, 4, 64]))
        & (~df["variant"].str.startswith("hsweep"))
        & (~df["variant"].isin(["exact_m2", "closed_form"]))
    ]
    for (dseed, variant, N, method), grp in sub_rob.groupby(["dataset_seed", "variant", "N", "method"], sort=False):
        k_lbl = str(grp["kernel"].iloc[0])
        fl = f"{int(grp['failed'].sum())}/{len(grp)}"
        lines.append(
            f"| {int(dseed)} | `{variant}` | {int(N)} | `{method}` | `{k_lbl}` | {fl} | "
            f"{fmt_metric(grp, 'V')} | {fmt_metric(grp, 'mode_weight_err', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'G_bar')} | {fmt_metric(grp, 'stall_frac_gt100', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_accept_rate', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_basin_cross_frac', sci=False, digits=4)} |"
        )

    # Section 11: Step-Size h-Sweep on `smooth` N = 4 (results/exp1_h_sweep.csv)
    lines.extend(
        [
            "",
            "## 11. ULA Step-Size Sensitivity Sweep (`smooth`, $N = 4$, $h \\in \\{2^{-2}, \\dots, 2^{-12}\\}$, `results/exp1_h_sweep.csv`)",
            "",
            "| $\\log_2 h$ | $h$ | `WGF` Fails | `WGF` $V(z_T)$ | `WGF` $W_1$ | `EFP-ULA` Fails | `EFP-ULA` $V(z_T)$ | `EFP-ULA` $W_1$ |",
            "|---:|---:|---:|---|---|---:|---|---|",
        ]
    )
    sub_hs20 = df_hs[df_hs["checkpoint"] == 20000]
    for l2h in sorted(sub_hs20["log2_h"].unique(), reverse=True):
        h_val = 2.0 ** float(l2h)
        w_sub = sub_hs20[(sub_hs20["log2_h"] == l2h) & (sub_hs20["method"] == "WGF")]
        e_sub = sub_hs20[(sub_hs20["log2_h"] == l2h) & (sub_hs20["method"] == "EFP-ULA")]
        wf = f"{int(w_sub['failed'].sum())}/{len(w_sub)}"
        ef = f"{int(e_sub['failed'].sum())}/{len(e_sub)}"
        lines.append(
            f"| `{int(l2h)}` | `{h_val:.6g}` | {wf} | {fmt_metric(w_sub, 'V')} | {fmt_metric(w_sub, 'w1')} | "
            f"{ef} | {fmt_metric(e_sub, 'V')} | {fmt_metric(e_sub, 'w1')} |"
        )

    lines.extend(
        [
            "",
            "## 12. Figures & Artifacts Index",
            "- [`figures/fig1_exp1.pdf`](file:///home/dev/pro_efp/figures/fig1_exp1.pdf) / [`figures/fig1_exp1.png`](file:///home/dev/pro_efp/figures/fig1_exp1.png): Main Figure 1 trajectories across `smooth` and `separated` targets.",
            "- [`figures/fig1_post_pred_exp1.pdf`](file:///home/dev/pro_efp/figures/fig1_post_pred_exp1.pdf) / [`figures/fig1_post_pred_exp1.png`](file:///home/dev/pro_efp/figures/fig1_post_pred_exp1.png): Single-seed (`run_seed = 10`, `dataset_seed = 0`, final fit $t = 20,000$) posterior densities $Q(\\mathrm{d}\\theta)$, predictive densities $p(y_{\\mathrm{new}})$, and true data-generating density $p_0(y)$ across `smooth` and `separated` targets for $N \\in \\{1, 4, 8, 64\\}$.",
            "- [`figures/fig1_focused_smooth.pdf`](file:///home/dev/pro_efp/figures/fig1_focused_smooth.pdf) / [`figures/fig1_focused_smooth.png`](file:///home/dev/pro_efp/figures/fig1_focused_smooth.png): Focused comparison (`EFP (MALA+jump, p_J=0.2)`, `McLatchie2026 (Blocked Gibbs)`, `WGF (ULA)`, `Q*`, and `True p_0(y)`) on `smooth` across $N \\in \\{1, 4, 8, 64\\}$.",
            "- [`figures/fig1_focused_separated.pdf`](file:///home/dev/pro_efp/figures/fig1_focused_separated.pdf) / [`figures/fig1_focused_separated.png`](file:///home/dev/pro_efp/figures/fig1_focused_separated.png): Focused comparison (`EFP (MALA+jump, p_J=0.2)`, `McLatchie2026 (Blocked Gibbs)`, `WGF (ULA)`, `Q*`, and `True p_0(y)`) on `separated` across $N \\in \\{1, 4, 8, 64\\}$.",
            "- [`figures/fig1_by_method_smooth.pdf`](file:///home/dev/pro_efp/figures/fig1_by_method_smooth.pdf) / [`figures/fig1_by_method_smooth.png`](file:///home/dev/pro_efp/figures/fig1_by_method_smooth.png): Per-method separate panels on `smooth` across $N \\in \\{1, 4, 8, 64\\}$ (each selected method plotted alone against $Q^\\star$ and True $p_0$ in both posterior and predictive subplots).",
            "- [`figures/fig1_by_method_separated.pdf`](file:///home/dev/pro_efp/figures/fig1_by_method_separated.pdf) / [`figures/fig1_by_method_separated.png`](file:///home/dev/pro_efp/figures/fig1_by_method_separated.png): Per-method separate panels on `separated` across $N \\in \\{1, 4, 8, 64\\}$ (each selected method plotted alone against $Q^\\star$ and True $p_0$ in both posterior and predictive subplots).",
            "- [`figures/fig1_long_horizon.pdf`](file:///home/dev/pro_efp/figures/fig1_long_horizon.pdf) / [`figures/fig1_long_horizon.png`](file:///home/dev/pro_efp/figures/fig1_long_horizon.png): Long-horizon $T = 200,000$ trajectories.",
            "- [`figures/fig1_G_vs_S.pdf`](file:///home/dev/pro_efp/figures/fig1_G_vs_S.pdf) / [`figures/fig1_G_vs_S.png`](file:///home/dev/pro_efp/figures/fig1_G_vs_S.png): Certificate $G(z_t)$ vs posterior error envelope $S(z_t)$.",
            "- [`figures/fig1_h_sweep.pdf`](file:///home/dev/pro_efp/figures/fig1_h_sweep.pdf) / [`figures/fig1_h_sweep.png`](file:///home/dev/pro_efp/figures/fig1_h_sweep.png): ULA step-size sensitivity sweep on `smooth` at $N = 4$.",
        ]
    )

    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "exp1_summary.md").write_text(text)
    (ROOT_DIR / "exp1_report.md").write_text(text)
    print("Generated exp1_report.md and results/exp1_summary.md")


def generate_exp2_report() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp2_results.csv")
    with open(RESULTS_DIR / "exp2_tuning_h.json") as f:
        h_tuning2 = json.load(f)

    lines: List[str] = [
        "# Experiment 2 — Dimension and Cost Scaling in Coupled Regression ($d \\in \\{2, 64\\}$, GHMC + MEADS Extension)",
        "",
        "> **Programmatic Provenance**: Generated directly from [`results/exp2_results.csv`](file:///home/dev/pro_efp/results/exp2_results.csv) by [`scripts/generate_reports.py`](file:///home/dev/pro_efp/scripts/generate_reports.py). Every table reports failures per checkpoint; where any seed failed, both surviving-seed and all-seed `mean ± sd` are shown.",
        "",
        "## 0. Summary of Experimental Scope (`PLAN_v2.md` §5, `FOLLOWUP_2.md`, `FOLLOWUP_3.md`)",
        "",
        "1. **Coupled Regression Benchmark (`PLAN_v2.md` §5, `MATH_BLUEPRINT.md` §§1, 2.5, 5.1, 7.2, 8.2)**:",
        "   - Sample size $n = 64$ ($48:16$ two-cluster AR(1) design with $\\rho_{\\mathrm{AR}} = 0.5$), held-out test set $n_{\\mathrm{test}} = 1,000$, coupling $\\lambda = \\sqrt{n} = 8.0$, prior $\\Pi = \\mathcal{N}(0, 4 I_d)$ ($\\sigma_0^2 = 4$), unsmoothed simplex coordinate $\\varepsilon = 0$.",
        "   - **Conjugate Gaussian Regression ($d \\in \\{2, 64\\}$, $\\sigma = 0.75$)**: Exact 2-D adaptive Gauss–Legendre quadrature reference at $d = 2$; frozen-tilt GHMC evaluation with $K_{\\mathrm{ev}} = 8 \\times M_{\\mathrm{ev}} = 8,192 = 65,536 = 2^{16}$ post-burn-in draws per checkpoint at $d = 64$, reporting both the plug-in duality-gap certificate $\\hat{\\bar G}(z) = D_L(\\hat\\mu, z)$ and the split-sample unbiased product estimator $\\hat{\\bar G}_{\\mathrm{prod}}(z) = \\frac{1}{2}(\\hat\\mu_A - z)^\\top H(z)(\\hat\\mu_B - z)$.",
        "   - **Non-Conjugate Logistic Regression ($d = 64$)**: Bernoulli log-likelihood where latent count-augmented conjugate Gibbs is unavailable, comparing `EFP` (`ghmc`), `EFP-MEADS` (`ghmc_meads`), `EFP-ULA`, `WGF`, `McLatchie2026` (`hmc` on $\\Theta^N$), `McLatchie2026-HMC-MEADS` (`hmc_meads`), and `McLatchie2026-MwG` (`mwg_counts` at $N = 8$).",
        "2. **`FOLLOWUP_3.md` Extensions**:",
        "   - **`EFP-MEADS`**: Preconditioned GHMC ($L_f = 5$, momentum flip on rejection, $p_J = 0.2$ on Gaussian and $p_J = 0.0$ on unimodal Logistic) with $(P, \\varepsilon, \\rho)$ adapted across 128 warmup chains via standard MEADS during $t < 1,000$ and frozen at $t = 1,000$.",
        "   - **`McLatchie2026-HMC-MEADS`**: Joint HMC on $\\Theta^N$ ($L_f = 5$) tuned by the same 128-chain MEADS warmup schedule on all HMC cells ($N = 4$ Gaussian $d \\in \\{2, 64\\}$ and $N \\in \\{4, 8\\}$ Logistic $d = 64$).",
        "   - **Closed-Form Gaussian Posterior Predictive Baselines**: Exact analytical posterior predictive NLL and $V(z)$ for Standard Bayes ($\\lambda = n = 64$) and Tempered Posterior ($\\lambda = \\sqrt{n} = 8$) across $d \\in \\{2, 64\\}$ and dataset seeds `0, 1, 2`.",
        "",
        "---",
        "",
        "## 1. $d=2$ Exact Quadrature References (`data/ref_exp2_d2_seed{0,1,2}.npz`, $\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 8$)",
        "",
        "| Dataset Seed | $\\|F(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(A)$ | $\\mathrm{NLL}(Q^\\star)$ | $J(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |",
        "|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for dseed in (0, 1, 2):
        _, _, ref = make_exp2_model_and_ref("gaussian", d=2, dataset_seed=dseed)
        assert ref is not None
        lines.append(
            f"| {dseed} | `{float(ref['rel_residual']):.3e}` | `{float(ref['w_star_A']):.6f}` | "
            f"`{float(ref['nll_star']):.6f}` | `{float(ref['J_star']):.6f}` | "
            f"`{float(ref['lam_rho_star']):.4f}` | `{float(ref['rel_diff_z_double']):.3e}` | `{float(ref['abs_diff_wA_double']):.3e}` | "
            f"`{float(ref['rel_diff_z_wide']):.3e}` | `{float(ref['abs_diff_wA_wide']):.3e}` |"
        )

    # Section 2: Closed-form Gaussian posterior predictive baselines & ULA step-size tuning
    lines.extend(
        [
            "",
            "## 2. Closed-Form Gaussian Posterior Predictive Baselines & ULA Step-Size Tuning",
            "",
            "### 2.1 Closed-Form Gaussian Posterior Predictive Rows (Standard Bayes $\\lambda = n = 64$ vs. Tempered Posterior $\\lambda = \\sqrt{n} = 8$)",
            "",
            "| $d$ | Dataset Seed | Closed-Form Baseline | Held-out Test NLL | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ ($d=2$) | $V(z)$ ($d=2$) | $W_1$ ($d=2$) | Mode Mass $Q(A)$ |",
            "|---:|---:|---|---|---|---|---|---|",
        ]
    )
    sub_cf = df[df["variant"] == "closed_form"]
    for _, r in sub_cf.iterrows():
        d_v = int(r["d"])
        v_s = f"`{float(r['V']):.3e}`" if d_v == 2 and np.isfinite(r["V"]) else "—"
        w1_s = f"`{float(r['w1']):.4f}`" if d_v == 2 and np.isfinite(r["w1"]) else "—"
        dnll_s = f"`{float(r['nll_diff']):+.4f}`" if d_v == 2 and np.isfinite(r["nll_diff"]) else "—"
        lines.append(
            f"| {d_v} | {int(r['dataset_seed'])} | `{r['method']}` | `{float(r['nll']):.4f}` | {dnll_s} | {v_s} | {w1_s} | `{float(r['tilt_mass_A']):.4f}` |"
        )

    lines.extend(
        [
            "",
            "### 2.2 ULA Step-Size Tuning (`results/exp2_tuning_h.json`, `dataset_seed = 0`)",
            "",
            "| Cell Key | Selected $h$ | $\\log_2 h$ |",
            "|---|---:|---:|",
        ]
    )
    for k_h, v_h in sorted(h_tuning2.items()):
        if "dseed0" in k_h:
            sh = float(v_h["selected_h"])
            l2h = int(round(math.log2(sh)))
            lines.append(f"| `{k_h}` | `{sh:.6g}` | `{l2h}` |")

    # Section 3: Table 2A — Conjugate Gaussian Regression at d = 2
    lines.extend(
        [
            "",
            "## 3. Table 2A — Conjugate Gaussian Regression at $d = 2$ ($t = 20,000$, `dataset_seed = 0`, `mean ± sd` across 10 seeds)",
            "",
            "| $N$ ($\\alpha$) | Method | Kernel | Fails | $V(z_T)$ | $W_1$ max | $|\\hat{w}(A) - w^\\star(A)|$ | Held-out NLL | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | $\\bar{G}(z_T)$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. | Evals | Wall (s) |",
            "|---:|---|---|---:|---|---|---|---|---|---|---:|---|---|---|---:|---:|",
        ]
    )
    df_d2 = df[
        (df["dataset_seed"] == 0)
        & (df["variant"] == "main")
        & (df["model_type"] == "gaussian")
        & (df["d"] == 2)
        & (df["checkpoint"] == 20000)
    ]
    methods_order_2 = [
        "EFP",
        "EFP-MEADS",
        "EFP-ULA",
        "WGF",
        "McLatchie2026",
        "McLatchie2026-HMC-MEADS",
        "McLatchie2026-MwG",
    ]
    for N in (4, 8, 64):
        for method in methods_order_2:
            sub = df_d2[(df_d2["N"] == N) & (df_d2["method"] == method)]
            if sub.empty:
                continue
            k_lbl = str(sub["kernel"].iloc[0])
            fl = f"{int(sub['failed'].sum())}/{len(sub)}"
            ms = int(sub["max_rej_streak"].max())
            ev = int(round(float(sub["full_data_evals"].mean())))
            wall = float(sub["wall_clock_s"].mean())
            lines.append(
                f"| {N} ({N/8:g}) | `{method}` | `{k_lbl}` | {fl} | "
                f"{fmt_metric(sub, 'V')} | {fmt_metric(sub, 'w1', sci=False, digits=4)} | "
                f"{fmt_metric(sub, 'mode_weight_err', sci=False, digits=4)} | "
                f"{fmt_metric(sub, 'nll', sci=False, digits=4)} | {fmt_metric(sub, 'nll_diff', sci=False, digits=4, signed=True)} | "
                f"{fmt_metric(sub, 'G_bar')} | `{ms}` | {fmt_metric(sub, 'stall_frac_gt100', sci=False, digits=4)} | "
                f"{fmt_metric(sub, 'jump_accept_rate', sci=False, digits=4)} | {fmt_metric(sub, 'jump_basin_cross_frac', sci=False, digits=4)} | "
                f"`{ev:,}` | `{wall:.2f}` |"
            )

    # Section 4: Table 2B — Conjugate Gaussian and Non-Conjugate Logistic Regression at d = 64
    lines.extend(
        [
            "",
            "## 4. Table 2B — Conjugate Gaussian and Non-Conjugate Logistic Regression at $d = 64$ ($t = 20,000$, `dataset_seed = 0`, $M = 2^{16}$ eval draws)",
            "",
            "| Model | $N$ ($\\alpha$) | Method | Kernel | Fails | Test NLL (`mean ± sd`) | Paired $\\Delta\\mathrm{NLL}$ vs. `EFP` | Plug-in Gap $\\hat{\\bar G}(z)$ | Product Gap $\\hat{\\bar G}_{\\mathrm{prod}}(z)$ | Mode $\\hat{w}(A)$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. | Method Evals | Wall (s) |",
            "|---|---:|---|---|---:|---|---|---|---|---|---:|---|---|---|---:|---:|",
        ]
    )
    df_d64 = df[
        (df["dataset_seed"] == 0)
        & (df["variant"] == "main")
        & (df["d"] == 64)
        & (df["checkpoint"] == 20000)
    ]
    for mtype, N_list in [("gaussian", (4, 8, 64)), ("logistic", (4, 8))]:
        for N in N_list:
            efp_sub = df_d64[
                (df_d64["model_type"] == mtype)
                & (df_d64["N"] == N)
                & (df_d64["method"] == "EFP")
                & (~df_d64["failed"])
            ].set_index("seed")
            for method in methods_order_2:
                sub = df_d64[
                    (df_d64["model_type"] == mtype)
                    & (df_d64["N"] == N)
                    & (df_d64["method"] == method)
                ]
                if sub.empty:
                    continue
                k_lbl = str(sub["kernel"].iloc[0])
                fl = f"{int(sub['failed'].sum())}/{len(sub)}"
                ok = sub[~sub["failed"]]
                if not ok.empty and not efp_sub.empty:
                    sub_idx = ok.set_index("seed")
                    common = sub_idx.index.intersection(efp_sub.index)
                    diffs = sub_idx.loc[common, "nll"] - efp_sub.loc[common, "nll"]
                    p_diff_str = f"`{float(diffs.mean()):+.4f} ± {float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0:.4f}`"
                else:
                    p_diff_str = "—"
                w_col = "tilt_mass_A" if method.startswith("EFP") else "bank_frac_A"
                ms = int(sub["max_rej_streak"].max())
                ev = int(round(float(sub["full_data_evals"].mean())))
                wall = float(sub["wall_clock_s"].mean())
                lines.append(
                    f"| `{mtype}` | {N} ({N/8:g}) | `{method}` | `{k_lbl}` | {fl} | "
                    f"{fmt_metric(sub, 'nll', sci=False, digits=4)} | {p_diff_str} | "
                    f"{fmt_metric(sub, 'gap_plugin')} | {fmt_metric(sub, 'gap_prod', signed=True)} | "
                    f"{fmt_metric(sub, w_col, sci=False, digits=4)} | `{ms}` | "
                    f"{fmt_metric(sub, 'stall_frac_gt100', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'jump_accept_rate', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'jump_basin_cross_frac', sci=False, digits=4)} | "
                    f"`{ev:,}` | `{wall:.2f}` |"
                )

    # Section 5: Adapted MEADS Parameters in Experiment 2
    lines.extend(
        [
            "",
            "## 5. Adapted MEADS Parameters in Experiment 2 (`eps`, `damping`, `rho`, `diag_P` at $t = 20,000$, `dataset_seed = 0`)",
            "",
            "| Model | $d$ | $N$ | Method | Kernel | $\\varepsilon$ (`mean ± sd`) | Damping (`mean ± sd`) | $\\rho$ (`mean ± sd`) | $\\mathrm{diag}(P)$ |",
            "|---|---:|---:|---|---|---|---|---|---|",
        ]
    )
    sub_meads2 = df[
        (df["dataset_seed"] == 0)
        & (df["checkpoint"] == 20000)
        & (df["method"].isin(["EFP-MEADS", "McLatchie2026-HMC-MEADS"]))
    ]
    for (mtype, d_v, N_v, method), grp in sub_meads2.groupby(["model_type", "d", "N", "method"], sort=False):
        t_info = fmt_tunables_meads(grp)
        k_lbl = str(grp["kernel"].iloc[0])
        lines.append(
            f"| `{mtype}` | {int(d_v)} | {int(N_v)} | `{method}` | `{k_lbl}` | "
            f"{t_info['eps']} | {t_info['damping']} | {t_info['rho']} | {t_info['diag_P']} |"
        )

    # Section 6: Complete Checkpoint Diagnostics for All EFP Rows in Experiment 2
    lines.extend(
        [
            "",
            "## 6. Checkpoint-by-Checkpoint Diagnostics for All EFP Rows (`dataset_seed = 0`)",
            "",
            "| Model | $d$ | $N$ | Method | Kernel | Checkpoint $t$ | Fails | Test NLL | $V(z_t)$ ($d=2$) | Gap $\\bar{G} / \\hat{\\bar G}$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---|---:|---:|---|---|---:|---:|---|---|---|---:|---|---|---|",
        ]
    )
    efp2_all = df[(df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["method"].str.startswith("EFP"))]
    for (mtype, d_v, N_v, method), grp in efp2_all.groupby(["model_type", "d", "N", "method"], sort=False):
        k_lbl = str(grp["kernel"].iloc[0])
        for ckpt, c_df in grp.groupby("checkpoint"):
            fl = f"{int(c_df['failed'].sum())}/{len(c_df)}"
            ms = int(c_df["max_rej_streak"].max())
            v_s = fmt_metric(c_df, "V") if int(d_v) == 2 else "—"
            lines.append(
                f"| `{mtype}` | {int(d_v)} | {int(N_v)} | `{method}` | `{k_lbl}` | {int(ckpt)} | {fl} | "
                f"{fmt_metric(c_df, 'nll', sci=False, digits=4)} | {v_s} | {fmt_metric(c_df, 'gap_plugin')} | "
                f"`{ms}` | {fmt_metric(c_df, 'stall_frac_gt100', sci=False, digits=4)} | "
                f"{fmt_metric(c_df, 'jump_accept_rate', sci=False, digits=4)} | "
                f"{fmt_metric(c_df, 'jump_basin_cross_frac', sci=False, digits=4)} |"
            )

    # Section 7: Robustness Across Dataset Seeds 1 and 2
    lines.extend(
        [
            "",
            "## 7. Robustness Across Dataset Seeds 1 and 2 ($t = 20,000$, Gaussian Regression)",
            "",
            "| Dataset Seed | $d$ | $N$ | Method | Kernel | Fails | $V(z_T)$ ($d=2$) | Test NLL | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---:|---:|---|---|---:|---|---|---|---|---|",
        ]
    )
    sub_rob2 = df[(df["dataset_seed"].isin([1, 2])) & (df["variant"] == "main") & (df["checkpoint"] == 20000)]
    for (dseed, d_v, N_v, method), grp in sub_rob2.groupby(["dataset_seed", "d", "N", "method"], sort=False):
        k_lbl = str(grp["kernel"].iloc[0])
        fl = f"{int(grp['failed'].sum())}/{len(grp)}"
        v_s = fmt_metric(grp, "V") if int(d_v) == 2 else "—"
        lines.append(
            f"| {int(dseed)} | {int(d_v)} | {int(N_v)} | `{method}` | `{k_lbl}` | {fl} | "
            f"{v_s} | {fmt_metric(grp, 'nll', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'stall_frac_gt100', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_accept_rate', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_basin_cross_frac', sci=False, digits=4)} |"
        )

    # Section 8: Table 2' (Appendix) — d = 2 Exact Tilt Certificate Panel
    lines.extend(
        [
            "",
            "## 8. Table 2' (Appendix) — $d = 2$ Exact Tilt Certificate Panel ($t = 20,000$, `dataset_seed = 0`)",
            "",
            "| $N$ | Method | Kernel | $V(z_T)$ | $\\bar{G}(z_T)$ | $G(z_T)$ | $S(z_T)$ | $\\mathrm{KL}(Q_{z_T} \\| Q^\\star)$ | $\\mathrm{KL}(Q^\\star \\| Q_{z_T})$ |",
            "|---:|---|---|---|---|---|---|---|---|",
        ]
    )
    for N in (4, 8, 64):
        for method in methods_order_2:
            sub = df_d2[(df_d2["N"] == N) & (df_d2["method"] == method)]
            if sub.empty:
                continue
            k_lbl = str(sub["kernel"].iloc[0])
            lines.append(
                f"| {N} | `{method}` | `{k_lbl}` | {fmt_metric(sub, 'V')} | {fmt_metric(sub, 'G_bar')} | "
                f"{fmt_metric(sub, 'G')} | {fmt_metric(sub, 'S')} | "
                f"{fmt_metric(sub, 'kl_q_qstar')} | {fmt_metric(sub, 'kl_qstar_q')} |"
            )

    lines.extend(
        [
            "",
            "## 9. Figures & Artifacts Index",
            "- [`figures/fig2_exp2.pdf`](file:///home/dev/pro_efp/figures/fig2_exp2.pdf) / [`figures/fig2_exp2.png`](file:///home/dev/pro_efp/figures/fig2_exp2.png): Figure 2 panels across Gaussian $d \\in \\{2, 64\\}$ and Logistic $d = 64$, with $d = 2$ $V(z_t)$ insets and $d = 64$ certificate decay.",
            "- [`figures/fig2_post_pred_exp2_d2.pdf`](file:///home/dev/pro_efp/figures/fig2_post_pred_exp2_d2.pdf) / [`figures/fig2_post_pred_exp2_d2.png`](file:///home/dev/pro_efp/figures/fig2_post_pred_exp2_d2.png): Single-seed (`run_seed = 10`, `dataset_seed = 0`, final fit $t = 20,000$) 2-D posterior densities $Q(u_1, u_2)$, 1-D marginals $Q(u_1), Q(u_2)$, conditional predictive densities $p_Q(y \\mid x = 1.5 v_d)$, and true data-generating density $p_0$ across $N \\in \\{4, 8, 64\\}$.",
            "- [`figures/fig2_focused_d2_N4.pdf`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N4.pdf) / [`figures/fig2_focused_d2_N4.png`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N4.png): Focused $N = 4$ comparison (`EFP-MEADS (GHMC-MEADS+jump, p_J=0.2)`, `McLatchie2026 (Conjugate Blocked Gibbs)`, `WGF (ULA)`, `Q*`, and `True p_0`), with separate 2-D posterior panels per method.",
            "- [`figures/fig2_focused_d2_N8.pdf`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N8.pdf) / [`figures/fig2_focused_d2_N8.png`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N8.png): Focused $N = 8$ comparison with separate 2-D posterior panels per method.",
            "- [`figures/fig2_focused_d2_N64.pdf`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N64.pdf) / [`figures/fig2_focused_d2_N64.png`](file:///home/dev/pro_efp/figures/fig2_focused_d2_N64.png): Focused $N = 64$ comparison with separate 2-D posterior panels per method.",
            "- [`figures/fig2_by_method_d2_N4.pdf`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N4.pdf) / [`figures/fig2_by_method_d2_N4.png`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N4.png): Per-method separate panels at $N = 4$ (each selected method plotted alone against $Q^\\star$ and True $p_0$ across all 2-D and 1-D posterior and predictive subplots).",
            "- [`figures/fig2_by_method_d2_N8.pdf`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N8.pdf) / [`figures/fig2_by_method_d2_N8.png`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N8.png): Per-method separate panels at $N = 8$.",
            "- [`figures/fig2_by_method_d2_N64.pdf`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N64.pdf) / [`figures/fig2_by_method_d2_N64.png`](file:///home/dev/pro_efp/figures/fig2_by_method_d2_N64.png): Per-method separate panels at $N = 64$.",
        ]
    )

    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "exp2_summary.md").write_text(text)
    (ROOT_DIR / "exp2_report.md").write_text(text)
    print("Generated exp2_report.md and results/exp2_summary.md")


def generate_exp3_report() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp3_results.csv")
    df_hs = pd.read_csv(RESULTS_DIR / "exp3_h_sweep.csv")
    with open(RESULTS_DIR / "exp3_part_a.json") as f:
        part_a = json.load(f)
    with open(RESULTS_DIR / "exp3_tuning_h.json") as f:
        h_tuning3 = json.load(f)

    lines: List[str] = [
        "# Experiment 3 — Sharp Variance / Funnel-Pinch Benchmark (Learnable Variance $d=2$, GHMC + MEADS Extension)",
        "",
        "> **Programmatic Provenance**: Generated directly from [`results/exp3_results.csv`](file:///home/dev/pro_efp/results/exp3_results.csv) and [`results/exp3_h_sweep.csv`](file:///home/dev/pro_efp/results/exp3_h_sweep.csv) by [`scripts/generate_reports.py`](file:///home/dev/pro_efp/scripts/generate_reports.py). Every table reports failures per checkpoint; where any seed failed, both surviving-seed and all-seed `mean ± sd` are shown.",
        "",
        "## 0. Summary of Experimental Scope (`PLAN_v2.md` §6, `FOLLOWUP_2.md`, `FOLLOWUP_3.md`)",
        "",
        "1. **Location–Scale Funnel-Pinch Benchmark (`PLAN_v2.md` §6, `MATH_BLUEPRINT.md` §§1, 2.5, 6, 7.3, 8.3)**:",
        "   - Sample size $n = 16$ ($12$ diffuse draw cluster around $-1.5$ with spread $0.30$ and $4$ tight needle cluster around $+1.2$ with spread $0.01$), coupling $\\lambda = \\sqrt{n} = 4.0$, unsmoothed coordinate $\\varepsilon = 0$.",
        "   - Parameter $\\theta = (\\nu, s) \\in \\mathbb{R}^2$ where $v = e^s$ is the observation variance, with prior $\\nu \\sim \\mathcal{N}(0, 4)$ and $v \\sim \\mathrm{InvGamma}(a_v = 2.0, b_v \\in \\{0.04, 0.004\\})$.",
        "2. **`FOLLOWUP_3.md` Extensions**:",
        "   - **`EFP-MEADS` (`ghmc_meads_jump`)**: Preconditioned GHMC ($L_f = 5$, momentum flip on rejection) + prior jump ($p_J = 0.2$) with $(P = \\operatorname{diag}(\\sigma_\\nu^2, \\sigma_s^2), \\varepsilon, \\rho)$ adapted across 128 warmup chains via standard MEADS during $t < 1,000$ and frozen at $t = 1,000$.",
        "   - **`EFP-GHMC-P` (`ghmc_p_jump`)**: Preconditioned GHMC ($L_f = 5$, $\\rho = 0.9$, momentum flip on rejection) + prior jump ($p_J = 0.2$) using MEADS's diagonal preconditioner $P = \\operatorname{diag}(\\sigma_\\nu^2, \\sigma_s^2)$ only while adapting $\\varepsilon$ via dual averaging (target acceptance $0.80$), isolating the effect of diagonal preconditioning $P$ from the MEADS $(\\varepsilon, \\rho)$ schedule.",
        "   - **Equal-Evaluations Regime ($N = 64$, $T = 100,000$)**: `McLatchie2026` blocked Gibbs run to $T = 100,000$ (`6,400,000` full-data evaluations) to match the evaluation budget of 5-step GHMC `EFP` / `EFP-MEADS` / `EFP-GHMC-P` at $T = 20,000$.",
        "   - **Long-Horizon $N = 64$ EFP Regime ($T = 400,000$)**: All six EFP variants (`EFP`, `EFP-MEADS`, `EFP-GHMC-P`, `EFP-local`, `EFP-PoisGibbs`, `EFP-ULA`) are run for $T = 400,000$ outer iterations at $N = 64$ across both $b_v \\in \\{0.04, 0.004\\}$ (`dataset_seed = 0`, checkpoints $\\{1250, 2500, 5000, 10000, 20000, 50000, 100000, 200000, 400000\\}$) to verify $O(1/t)$ contraction below the finite-$N$ `McLatchie2026` bias floor.",
        "   - **$p_J$ Sensitivity ($p_J \\in \\{0.05, 0.5\\}$) & Near-Needle Stress Test ($b_v = 0.004, N = 4$)**: Evaluates both `EFP` and `EFP-MEADS` across $p_J \\in \\{0.0, 0.05, 0.2, 0.5\\}$ and from the near-needle initialization.",
        "",
        "---",
        "",
        "## 1. 2-D Reference Fixed-Point Solutions (`data/ref_exp3_bv{0.04,0.004}_seed{0,1,2}.npz`, $\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 4$)",
        "",
        "| $b_v$ | Dataset Seed | $\\|F(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(\\nu < 0)$ | Needle Mass $Q^\\star(\\nu > 0)$ | Floor Mass | $\\mathrm{NLL}(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |",
        "|---:|---:|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b_v in (0.04, 0.004):
        for dseed in (0, 1, 2):
            _, _, ref, _ = make_exp3_model_and_ref(b_v=b_v, dataset_seed=dseed)
            lines.append(
                f"| {b_v} | {dseed} | `{float(ref['rel_residual']):.2e}` | `{float(ref['w_star_A']):.6f}` | "
                f"`{float(ref['needle_mass_star']):.6f}` | `{float(ref['floor_mass_star']):.2e}` | "
                f"`{float(ref['nll_star']):.6f}` | `{float(ref['lam_rho_star']):.4f}` | "
                f"`{float(ref['rel_diff_z_double']):.2e}` | `{float(ref['abs_diff_wA_double']):.2e}` | "
                f"`{float(ref['rel_diff_z_wide']):.2e}` | `{float(ref['abs_diff_wA_wide']):.2e}` |"
            )

    # Part A deterministic force scaling summary & ULA step-size tuning
    lines.extend(
        [
            "",
            "## 1B. Part A — Deterministic Force Scaling Analysis (`results/exp3_part_a.json`) & ULA Step-Size Tuning (`results/exp3_tuning_h.json`)",
            "",
            "| $\\sigma = \\sqrt{v}$ | WGF Mult $\\Phi_i / \\hat\\mu_i$ | EFP Mult ($\\alpha=0.1$) | EFP Mult ($\\alpha=0.01$) | Discovery Mult $\\Phi_i / z_i^-$ | Prior $s$-Force ($b_v=0.04$) | Prior $s$-Force ($b_v=0.004$) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    pa004 = part_a["0.004"]
    pa04 = part_a["0.04"]
    sig_arr = np.asarray(pa004["sigmas"], dtype=np.float64)
    for idx_s in np.linspace(0, len(sig_arr) - 1, 6, dtype=int):
        lines.append(
            f"| `{sig_arr[idx_s]:.2e}` | `{float(pa004['mult_wgf'][idx_s]):.3e}` | "
            f"`{float(pa004['mult_efp_alpha0.1'][idx_s]):.3e}` | `{float(pa004['mult_efp_alpha0.01'][idx_s]):.3e}` | "
            f"`{float(pa004['mult_discovery'][idx_s]):.3e}` | `{float(pa04['force_prior'][idx_s]):+.3e}` | "
            f"`{float(pa004['force_prior'][idx_s]):+.3e}` |"
        )

    lines.extend(
        [
            "",
            "- **Tuned ULA Step Sizes $h$ (`results/exp3_tuning_h.json`, `dataset_seed = 0`)**:",
            "",
            "| Cell Key | Selected $h$ | $\\log_2 h$ |",
            "|---|---:|---:|",
        ]
    )
    for k_h, v_h in sorted(h_tuning3.items()):
        if "dseed0" in k_h:
            sh = float(v_h["selected_h"])
            l2h = int(round(math.log2(sh)))
            lines.append(f"| `{k_h}` | `{sh:.6g}` | `{l2h}` |")

    # Section 2: Table 3 (Main Text) at t = 20,000
    lines.extend(
        [
            "",
            "## 2. Table 3 (Main Text): Final Stage ($t = 20,000$, `dataset_seed = 0`, Prior Start, `mean ± sd` across 10 seeds)",
            "",
            "| $b_v$ | $N$ | Method | Kernel | Evals | Wall (s) | Fails | $V(z_T)$ | $W_1(\\nu)$ | $W_1(s)$ | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass $Q(\\nu>0)$ | Floor Mass | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---:|---|---|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---|",
        ]
    )
    methods_order_3 = [
        "EFP",
        "EFP-MEADS",
        "EFP-GHMC-P",
        "EFP-local",
        "EFP-PoisGibbs",
        "EFP-ULA",
        "WGF",
        "McLatchie2026",
    ]
    df_m20 = df[(df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["checkpoint"] == 20000)]
    for b_v in (0.04, 0.004):
        for N in (4, 64):
            sub_cell = df_m20[(np.isclose(df_m20["b_v"], b_v)) & (df_m20["N"] == N)]
            for method in methods_order_3:
                sub = sub_cell[sub_cell["method"] == method]
                if sub.empty:
                    continue
                k_lbl = str(sub["kernel"].iloc[0])
                n_fail = int(sub["failed"].sum())
                evals = int(round(float(sub["evals"].mean())))
                wall = float(sub["wall_s_run"].mean())
                strk = int(sub["max_rej_streak"].max())
                lines.append(
                    f"| {b_v} | {N} | `{method}` | `{k_lbl}` | `{evals:,}` | `{wall:.3f}` | {n_fail}/{len(sub)} | "
                    f"{fmt_metric(sub, 'V')} | {fmt_metric(sub, 'w1_nu', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'w1_s', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'nll_diff', sci=False, digits=4, signed=True)} | "
                    f"{fmt_metric(sub, 'needle_mass', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'var_floor_mass')} | `{strk}` | "
                    f"{fmt_metric(sub, 'stall_frac_gt100', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'jump_accept_rate', sci=False, digits=4)} | "
                    f"{fmt_metric(sub, 'jump_basin_cross_frac', sci=False, digits=4)} |"
                )

    # Section 3: Long-Horizon (400k EFP Variants) & Equal-Evaluation (100k McLatchie2026) at N = 64
    lines.extend(
        [
            "",
            "## 3. Long-Horizon ($T = 400,000$ EFP Variants) & Equal-Evaluations ($T = 100,000$ `McLatchie2026`) at $N = 64$ (`dataset_seed = 0`)",
            "",
            "### 3.1 Final-Stage Summary at $N = 64$ ($t = 400,000$ for EFP Variants vs. $t = 100,000$ for `McLatchie2026`)",
            "",
            "| $b_v$ | $N$ | Method | Kernel | Final $t$ | Evals | Wall (s) | Fails | $V(z_T)$ | $W_1(\\nu)$ | $W_1(s)$ | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass $Q(\\nu>0)$ | Floor Mass | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---:|---|---|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---|",
        ]
    )
    for b_v in (0.04, 0.004):
        for method, final_ck in [
            ("EFP", 400000),
            ("EFP-MEADS", 400000),
            ("EFP-GHMC-P", 400000),
            ("EFP-local", 400000),
            ("EFP-PoisGibbs", 400000),
            ("EFP-ULA", 400000),
            ("McLatchie2026", 100000),
        ]:
            sub_f = df[
                (df["dataset_seed"] == 0)
                & (df["variant"] == "main")
                & (np.isclose(df["b_v"], b_v))
                & (df["N"] == 64)
                & (df["method"] == method)
                & (df["checkpoint"] == final_ck)
            ]
            if sub_f.empty:
                continue
            k_lbl = str(sub_f["kernel"].iloc[0])
            n_fail = int(sub_f["failed"].sum())
            evals = int(round(float(sub_f["evals"].mean())))
            wall = float(sub_f["wall_s_run"].mean())
            strk = int(sub_f["max_rej_streak"].max())
            lines.append(
                f"| {b_v} | 64 | `{method}` | `{k_lbl}` | {final_ck} | `{evals:,}` | `{wall:.3f}` | {n_fail}/{len(sub_f)} | "
                f"{fmt_metric(sub_f, 'V')} | {fmt_metric(sub_f, 'w1_nu', sci=False, digits=4)} | "
                f"{fmt_metric(sub_f, 'w1_s', sci=False, digits=4)} | "
                f"{fmt_metric(sub_f, 'nll_diff', sci=False, digits=4, signed=True)} | "
                f"{fmt_metric(sub_f, 'needle_mass', sci=False, digits=4)} | "
                f"{fmt_metric(sub_f, 'var_floor_mass')} | `{strk}` | "
                f"{fmt_metric(sub_f, 'stall_frac_gt100', sci=False, digits=4)} | "
                f"{fmt_metric(sub_f, 'jump_accept_rate', sci=False, digits=4)} | "
                f"{fmt_metric(sub_f, 'jump_basin_cross_frac', sci=False, digits=4)} |"
            )

    lines.extend(
        [
            "",
            "### 3.2 Checkpoint Trajectory at $N = 64$ ($t \\in \\{20000, 50000, 100000, 200000, 400000\\}$)",
            "",
            "| $b_v$ | $N$ | Method | Kernel | Checkpoint $t$ | Evals | Fails | $V(z_t)$ | $W_1(\\nu)$ | $W_1(s)$ | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass $Q(\\nu>0)$ | Stall Frac ($>100$) | Max Rej Streak |",
            "|---:|---:|---|---|---:|---:|---:|---|---|---|---|---|---|---:|",
        ]
    )
    for b_v in (0.04, 0.004):
        for method, ckpts_eq in [
            ("EFP", [20000, 50000, 100000, 200000, 400000]),
            ("EFP-MEADS", [20000, 50000, 100000, 200000, 400000]),
            ("EFP-GHMC-P", [20000, 50000, 100000, 200000, 400000]),
            ("EFP-local", [20000, 50000, 100000, 200000, 400000]),
            ("EFP-PoisGibbs", [20000, 50000, 100000, 200000, 400000]),
            ("EFP-ULA", [20000, 50000, 100000, 200000, 400000]),
            ("McLatchie2026", [20000, 50000, 100000]),
        ]:
            for ck in ckpts_eq:
                sub_eq = df[
                    (df["dataset_seed"] == 0)
                    & (df["variant"] == "main")
                    & (np.isclose(df["b_v"], b_v))
                    & (df["N"] == 64)
                    & (df["method"] == method)
                    & (df["checkpoint"] == ck)
                ]
                if sub_eq.empty:
                    continue
                k_lbl = str(sub_eq["kernel"].iloc[0])
                ev = int(round(float(sub_eq["evals"].mean())))
                fl = f"{int(sub_eq['failed'].sum())}/{len(sub_eq)}"
                ms = int(sub_eq["max_rej_streak"].max())
                lines.append(
                    f"| {b_v} | 64 | `{method}` | `{k_lbl}` | {ck} | `{ev:,}` | {fl} | "
                    f"{fmt_metric(sub_eq, 'V')} | {fmt_metric(sub_eq, 'w1_nu', sci=False, digits=4)} | "
                    f"{fmt_metric(sub_eq, 'w1_s', sci=False, digits=4)} | "
                    f"{fmt_metric(sub_eq, 'nll_diff', sci=False, digits=4, signed=True)} | "
                    f"{fmt_metric(sub_eq, 'needle_mass', sci=False, digits=4)} | "
                    f"{fmt_metric(sub_eq, 'stall_frac_gt100', sci=False, digits=4)} | `{ms}` |"
                )

    # Section 4: Near-Needle Initialization & p_J Sensitivity (b_v = 0.004, N = 4)
    lines.extend(
        [
            "",
            "## 4. Near-Needle Initialization & $p_J$ Sensitivity ($b_v = 0.004, N = 4$, `dataset_seed = 0`, $t = 20,000$)",
            "",
            "| Variant | Method | Kernel | Fails | $V(z_T)$ | $W_1(\\nu)$ | $W_1(s)$ | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass | Min Visited $v$ | Max Rej Streak | Stall Frac ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---|---|---|---:|---|---|---|---|---|---|---:|---|---|---|",
        ]
    )
    sub_nn_pj = df[
        (df["dataset_seed"] == 0)
        & (np.isclose(df["b_v"], 0.004))
        & (df["N"] == 4)
        & (df["checkpoint"] == 20000)
        & (
            df["variant"].isin(["near_needle", "pJ_0.05", "pJ_0.5"])
            | ((df["variant"] == "main") & (df["method"].isin(["EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local"])))
        )
    ]
    for (variant, method), grp in sub_nn_pj.groupby(["variant", "method"], sort=False):
        k_lbl = str(grp["kernel"].iloc[0])
        fl = f"{int(grp['failed'].sum())}/{len(grp)}"
        min_v = float(grp["min_acc_v"].min()) if np.any(np.isfinite(grp["min_acc_v"])) else float("nan")
        ms = int(grp["max_rej_streak"].max())
        lines.append(
            f"| `{variant}` | `{method}` | `{k_lbl}` | {fl} | "
            f"{fmt_metric(grp, 'V')} | {fmt_metric(grp, 'w1_nu', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'w1_s', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'nll_diff', sci=False, digits=4, signed=True)} | "
            f"{fmt_metric(grp, 'needle_mass', sci=False, digits=4)} | "
            f"`{min_v:.2e}` | `{ms}` | {fmt_metric(grp, 'stall_frac_gt100', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_accept_rate', sci=False, digits=4)} | "
            f"{fmt_metric(grp, 'jump_basin_cross_frac', sci=False, digits=4)} |"
        )

    # Section 5: Adapted MEADS / GHMC-P Parameters in Experiment 3
    lines.extend(
        [
            "",
            "## 5. Adapted MEADS & GHMC-P Parameters (`eps`, `damping`, `rho`, `diag_P` at $t = 20,000$, `dataset_seed = 0`)",
            "",
            "| $b_v$ | Variant | $N$ | Method | Kernel | $\\varepsilon$ (`mean ± sd`) | Damping (`mean ± sd`) | $\\rho$ (`mean ± sd`) | $\\mathrm{diag}(P) = [\\sigma_\\nu^2, \\sigma_s^2]$ |",
            "|---:|---|---:|---|---|---|---|---|---|",
        ]
    )
    sub_meads3 = df[
        (df["dataset_seed"] == 0)
        & (df["checkpoint"] == 20000)
        & (df["method"].isin(["EFP-MEADS", "EFP-GHMC-P", "EFP"]))
        & (~df["variant"].str.startswith("hsweep"))
    ]
    for b_v in (0.04, 0.004):
        for variant in ("main", "near_needle", "pJ_0.05", "pJ_0.5"):
            for N in (4, 64):
                for method in ("EFP", "EFP-MEADS", "EFP-GHMC-P"):
                    grp = sub_meads3[
                        (np.isclose(sub_meads3["b_v"], b_v))
                        & (sub_meads3["variant"] == variant)
                        & (sub_meads3["N"] == N)
                        & (sub_meads3["method"] == method)
                    ]
                    if grp.empty:
                        continue
                    t_info = fmt_tunables_meads(grp)
                    k_lbl = str(grp["kernel"].iloc[0])
                    lines.append(
                        f"| {b_v} | `{variant}` | {int(N)} | `{method}` | `{k_lbl}` | "
                        f"{t_info['eps']} | {t_info['damping']} | {t_info['rho']} | {t_info['diag_P']} |"
                    )

    # Section 6: Complete Checkpoint Diagnostics for All EFP Rows in Experiment 3
    lines.extend(
        [
            "",
            "## 6. Checkpoint-by-Checkpoint Jump & Stall Diagnostics for All EFP Rows (`dataset_seed = 0`)",
            "",
            "| $b_v$ | Variant | $N$ | Method | Kernel | Checkpoint $t$ | Fails | $V(z_t)$ | `tilt_mass_A` | `bank_frac_A` | $\\bar{G}(z_t)$ | Stall Frac ($>100$) | Max Rej Streak | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---|---:|---|---|---:|---:|---|---|---|---|---|---:|---|---|",
        ]
    )
    efp3_all = df[
        (df["dataset_seed"] == 0)
        & (df["method"].str.startswith("EFP"))
        & (~df["variant"].str.startswith("hsweep"))
    ]
    for b_v in (0.04, 0.004):
        for variant in ("main", "near_needle", "pJ_0.05", "pJ_0.5"):
            for N in (4, 64):
                for method in ("EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local", "EFP-PoisGibbs", "EFP-ULA"):
                    grp = efp3_all[
                        (np.isclose(efp3_all["b_v"], b_v))
                        & (efp3_all["variant"] == variant)
                        & (efp3_all["N"] == N)
                        & (efp3_all["method"] == method)
                    ]
                    if grp.empty:
                        continue
                    k_lbl = str(grp["kernel"].iloc[0])
                    for ckpt, c_df in grp.groupby("checkpoint"):
                        fl = f"{int(c_df['failed'].sum())}/{len(c_df)}"
                        ms = int(c_df["max_rej_streak"].max())
                        lines.append(
                            f"| {b_v} | `{variant}` | {int(N)} | `{method}` | `{k_lbl}` | {int(ckpt)} | {fl} | "
                            f"{fmt_metric(c_df, 'V')} | {fmt_metric(c_df, 'tilt_mass_A', sci=False, digits=4)} | "
                            f"{fmt_metric(c_df, 'bank_frac_A', sci=False, digits=4)} | {fmt_metric(c_df, 'G_bar')} | "
                            f"{fmt_metric(c_df, 'stall_frac_gt100', sci=False, digits=4)} | `{ms}` | "
                            f"{fmt_metric(c_df, 'jump_accept_rate', sci=False, digits=4)} | "
                            f"{fmt_metric(c_df, 'jump_basin_cross_frac', sci=False, digits=4)} |"
                        )

    # Section 7: Multi-Dataset Robustness Across Dataset Seeds 0, 1, 2
    lines.extend(
        [
            "",
            "## 7. Multi-Dataset Robustness (`dataset_seed` $\\in \\{0, 1, 2\\}$, All Four `(b_v, N)` Main Cells, $t = 20,000$)",
            "",
            "| Dataset Seed | $b_v$ | $N$ | Method | Kernel | Fails | $V(z_T)$ | $W_1$ max | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass | Stall Frac ($>100$) | Max Rej Streak | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---:|---:|---:|---|---|---:|---|---|---|---|---|---:|---|---|",
        ]
    )
    df_rob3 = df[
        (df["variant"] == "main")
        & (df["checkpoint"] == 20000)
        & (df["method"].isin(["EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"]))
    ]
    for dseed in (0, 1, 2):
        for b_v in (0.04, 0.004):
            for N in (4, 64):
                for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
                    grp = df_rob3[
                        (df_rob3["dataset_seed"] == dseed)
                        & (np.isclose(df_rob3["b_v"], b_v))
                        & (df_rob3["N"] == N)
                        & (df_rob3["method"] == method)
                    ]
                    if grp.empty:
                        continue
                    k_lbl = str(grp["kernel"].iloc[0])
                    fl = f"{int(grp['failed'].sum())}/{len(grp)}"
                    ms = int(grp["max_rej_streak"].max())
                    lines.append(
                        f"| {int(dseed)} | {b_v} | {int(N)} | `{method}` | `{k_lbl}` | {fl} | "
                        f"{fmt_metric(grp, 'V')} | {fmt_metric(grp, 'w1', sci=False, digits=4)} | "
                        f"{fmt_metric(grp, 'nll_diff', sci=False, digits=4, signed=True)} | "
                        f"{fmt_metric(grp, 'needle_mass', sci=False, digits=4)} | "
                        f"{fmt_metric(grp, 'stall_frac_gt100', sci=False, digits=4)} | `{ms}` | "
                        f"{fmt_metric(grp, 'jump_accept_rate', sci=False, digits=4)} | "
                        f"{fmt_metric(grp, 'jump_basin_cross_frac', sci=False, digits=4)} |"
                    )

    # Section 8: Table 3' (Appendix): All Checkpoints for All Main Methods
    lines.extend(
        [
            "",
            "## 8. Table 3' (Appendix): All Checkpoints $t \\in \\{1250, 2500, 5000, 10000, 20000, 50000, 100000, 200000, 400000\\}$ (`dataset_seed = 0`, Main Cells)",
            "",
            "| $b_v$ | $N$ | Method | Kernel | Checkpoint $t$ | Evals | Fails | $V(z_t)$ | $W_1$ max | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ | Needle Mass | Floor Mass | Stall Frac ($>100$) |",
            "|---:|---:|---|---|---:|---:|---:|---|---|---|---|---|---|",
        ]
    )
    df_main_all3 = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]
    for b_v in (0.04, 0.004):
        for N in (4, 64):
            for method in methods_order_3:
                for ckpt in [1250, 2500, 5000, 10000, 20000, 50000, 100000, 200000, 400000]:
                    sub = df_main_all3[
                        (np.isclose(df_main_all3["b_v"], b_v))
                        & (df_main_all3["N"] == N)
                        & (df_main_all3["method"] == method)
                        & (df_main_all3["checkpoint"] == ckpt)
                    ]
                    if sub.empty:
                        continue
                    k_lbl = str(sub["kernel"].iloc[0])
                    ev = int(round(float(sub["evals"].mean())))
                    fl = f"{int(sub['failed'].sum())}/{len(sub)}"
                    lines.append(
                        f"| {b_v} | {N} | `{method}` | `{k_lbl}` | {ckpt} | `{ev:,}` | {fl} | "
                        f"{fmt_metric(sub, 'V')} | {fmt_metric(sub, 'w1', sci=False, digits=4)} | "
                        f"{fmt_metric(sub, 'nll_diff', sci=False, digits=4, signed=True)} | "
                        f"{fmt_metric(sub, 'needle_mass', sci=False, digits=4)} | "
                        f"{fmt_metric(sub, 'var_floor_mass')} | "
                        f"{fmt_metric(sub, 'stall_frac_gt100', sci=False, digits=4)} |"
                    )

    # Section 9: ULA Step-Size Sensitivity Sweep (b_v = 0.004, N = 64, results/exp3_h_sweep.csv)
    lines.extend(
        [
            "",
            "## 9. ULA Step-Size Sensitivity Sweep ($b_v = 0.004, N = 64$, `results/exp3_h_sweep.csv`)",
            "",
            "| $\\log_2 h$ | $h$ | `WGF` Fails | `WGF` $V(z_T)$ | `WGF` Needle Mass | `EFP-ULA` Fails | `EFP-ULA` $V(z_T)$ | `EFP-ULA` Needle Mass |",
            "|---:|---:|---:|---|---|---:|---|---|",
        ]
    )
    sub_hs3 = df_hs[df_hs["checkpoint"] == 20000]
    for l2h in sorted(sub_hs3["log2_h"].unique(), reverse=True):
        h_val = 2.0 ** float(l2h)
        w_sub = sub_hs3[(sub_hs3["log2_h"] == l2h) & (sub_hs3["method"] == "WGF")]
        e_sub = sub_hs3[(sub_hs3["log2_h"] == l2h) & (sub_hs3["method"] == "EFP-ULA")]
        wf = f"{int(w_sub['failed'].sum())}/{len(w_sub)}"
        ef = f"{int(e_sub['failed'].sum())}/{len(e_sub)}"
        lines.append(
            f"| `{int(l2h)}` | `{h_val:.6g}` | {wf} | {fmt_metric(w_sub, 'V')} | {fmt_metric(w_sub, 'needle_mass', sci=False, digits=4)} | "
            f"{ef} | {fmt_metric(e_sub, 'V')} | {fmt_metric(e_sub, 'needle_mass', sci=False, digits=4)} |"
        )

    lines.extend(
        [
            "",
            "## 10. Figures & Artifacts Index",
            "- [`figures/fig3_exp3.pdf`](file:///home/dev/pro_efp/figures/fig3_exp3.pdf) / [`figures/fig3_exp3.png`](file:///home/dev/pro_efp/figures/fig3_exp3.png): Figure 3 Part A force curves and Part B accuracy, needle mass, and stagnation panels.",
            "- [`figures/fig3_post_pred_exp3.pdf`](file:///home/dev/pro_efp/figures/fig3_post_pred_exp3.pdf) / [`figures/fig3_post_pred_exp3.png`](file:///home/dev/pro_efp/figures/fig3_post_pred_exp3.png): Single-seed (`run_seed = 10`, `dataset_seed = 0`, final fit $t = 20,000$) 1-D posterior marginal densities ($\\nu$ and $s = \\log v$), 2-D posterior contours with particle banks, predictive densities $p_Q(y)$, and true data-generating density $p_0(y)$ across $b_v \\in \\{0.04, 0.004\\}$ and $N \\in \\{4, 64\\}$.",
            "- [`figures/fig3_focused_bv0.04_N4.pdf`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.04_N4.pdf) / [`figures/fig3_focused_bv0.04_N4.png`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.04_N4.png): Focused $(b_v=0.04, N=4)$ comparison (`EFP-MEADS (GHMC-MEADS+jump, p_J=0.2)`, `McLatchie2026 (Blocked Gibbs)`, `WGF (ULA)`, `Q*`, and `True p_0`), with separate 2-D posterior panels per method.",
            "- [`figures/fig3_focused_bv0.04_N64.pdf`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.04_N64.pdf) / [`figures/fig3_focused_bv0.04_N64.png`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.04_N64.png): Focused $(b_v=0.04, N=64)$ comparison with separate 2-D posterior panels per method.",
            "- [`figures/fig3_focused_bv0.004_N4.pdf`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.004_N4.pdf) / [`figures/fig3_focused_bv0.004_N4.png`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.004_N4.png): Focused $(b_v=0.004, N=4)$ comparison with separate 2-D posterior panels per method.",
            "- [`figures/fig3_focused_bv0.004_N64.pdf`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.004_N64.pdf) / [`figures/fig3_focused_bv0.004_N64.png`](file:///home/dev/pro_efp/figures/fig3_focused_bv0.004_N64.png): Focused $(b_v=0.004, N=64)$ comparison with separate 2-D posterior panels per method.",
            "- [`figures/fig3_by_method_bv0.04_N4.pdf`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.04_N4.pdf) / [`figures/fig3_by_method_bv0.04_N4.png`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.04_N4.png): Per-method separate panels at $(b_v=0.04, N=4)$ (each selected method plotted alone against $Q^\\star$ and True $p_0$ across all 2-D and 1-D posterior and predictive subplots).",
            "- [`figures/fig3_by_method_bv0.04_N64.pdf`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.04_N64.pdf) / [`figures/fig3_by_method_bv0.04_N64.png`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.04_N64.png): Per-method separate panels at $(b_v=0.04, N=64)$.",
            "- [`figures/fig3_by_method_bv0.004_N4.pdf`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.004_N4.pdf) / [`figures/fig3_by_method_bv0.004_N4.png`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.004_N4.png): Per-method separate panels at $(b_v=0.004, N=4)$.",
            "- [`figures/fig3_by_method_bv0.004_N64.pdf`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.004_N64.pdf) / [`figures/fig3_by_method_bv0.004_N64.png`](file:///home/dev/pro_efp/figures/fig3_by_method_bv0.004_N64.png): Per-method separate panels at $(b_v=0.004, N=64)$.",
            "- [`figures/fig3_h_sweep.pdf`](file:///home/dev/pro_efp/figures/fig3_h_sweep.pdf) / [`figures/fig3_h_sweep.png`](file:///home/dev/pro_efp/figures/fig3_h_sweep.png): ULA step-size sensitivity sweep at $b_v = 0.004, N = 64$.",
        ]
    )

    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "exp3_summary.md").write_text(text)
    (ROOT_DIR / "exp3_report.md").write_text(text)
    print("Generated exp3_report.md and results/exp3_summary.md")


def main() -> None:
    generate_exp1_report()
    generate_exp2_report()
    generate_exp3_report()


if __name__ == "__main__":
    main()
