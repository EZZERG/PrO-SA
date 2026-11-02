"""Driver script for Experiment 1: tuning, main grid, ablations, robustness seeds, h-sweep, and figures
(PLAN_v2.md §4, HANDOVER.md §3, §5).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pro_efp.exp1 import (
    EVAL_SEEDS,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    TUNING_SEEDS,
    ULA_H_GRID,
    evaluate_exp1_closed_form_rows,
    evaluate_exp1_qn2_row,
    get_batched_mc2026_runner,
    make_exp1_model_and_ref,
    prepare_seed_batch_inputs,
    run_exp1_cell,
    select_exp1_gain_b,
    tune_exp1_ula_step,
)
from pro_efp.methods import DEFAULT_CHECKPOINTS, make_evaluation_sampler_fn
from pro_efp.metrics import estimate_gap_from_chains


FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"


def run_hmc_timing_projection() -> Dict[str, float]:
    """Run 1,000-iteration timing run for McLatchie 2026 HMC at N=4 and project 20,000-iteration cost
    (PLAN_v2.md §1a).
    """
    model, _, _, _ = make_exp1_model_and_ref("separated", dataset_seed=0)
    th_b, _, _, kl_b, _ = prepare_seed_batch_inputs(
        104, EVAL_SEEDS, 4, model, init_mode="prior", z0_mode="bank"
    )
    runner_1k = get_batched_mc2026_runner(
        model, N=4, T=1000, sampler_type="hmc", alpha=1, with_single_jump=False
    )
    # Warm-up compile
    out = runner_1k(th_b, kl_b)
    jax.block_until_ready(out["theta_final"])
    # Timed 1,000-iteration run across all 10 seeds
    t0 = time.perf_counter()
    out = runner_1k(th_b, kl_b)
    jax.block_until_ready(out["theta_final"])
    elapsed_1k = time.perf_counter() - t0
    projected_20k_sec = 20.0 * elapsed_1k
    projected_20k_min = projected_20k_sec / 60.0
    return {
        "elapsed_1k_sec_10seeds": elapsed_1k,
        "projected_20k_sec_10seeds": projected_20k_sec,
        "projected_20k_min_10seeds": projected_20k_min,
        "under_10min_cap": projected_20k_min < 10.0,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()

    # -----------------------------------------------------------------------
    # 1. Select EFP gain offset b in {20, 100} on Exp. 1 tuning seeds
    # -----------------------------------------------------------------------
    print("[1/6] Selecting EFP gain offset b in {20, 100} on Exp. 1 tuning seeds...")
    b_Path = RESULTS_DIR / "exp1_tuning_b.json"
    if b_Path.exists():
        with open(b_Path, "r") as f:
            b_tuning = json.load(f)
    else:
        b_tuning = select_exp1_gain_b(b_candidates=(20.0, 100.0), T=20000, tuning_seeds=TUNING_SEEDS)
        with open(b_Path, "w") as f:
            json.dump(b_tuning, f, indent=2)
    selected_b = float(b_tuning["selected_b"])
    print(
        f"  -> Selected b = {selected_b:.0f} "
        f"(b=20 geom_mean_V={b_tuning['candidates']['20.0']['geom_mean_V']:.3e}, "
        f"b=100 geom_mean_V={b_tuning['candidates']['100.0']['geom_mean_V']:.3e})"
    )

    # -----------------------------------------------------------------------
    # 2. Tune ULA step h in {2^-2, ..., 2^-12} over full 20,000-iteration horizon
    # -----------------------------------------------------------------------
    print("[2/6] Tuning ULA step h on 3 tuning seeds over full 20,000-iteration horizon...")
    h_Path = RESULTS_DIR / "exp1_tuning_h.json"
    if h_Path.exists():
        with open(h_Path, "r") as f:
            h_tuning = json.load(f)
    else:
        h_tuning = {}
        # Seed 0: smooth and separated for N in {1, 4, 8, 64}, prior start + separated N=4 adverse start
        for target in ("smooth", "separated"):
            for N in (1, 4, 8, 64):
                key_str = f"{target}_dseed0_N{N}_prior"
                res_h = tune_exp1_ula_step(target=target, N=N, dataset_seed=0, T=20000, init_mode="prior")
                h_tuning[key_str] = res_h
                print(
                    f"  {key_str}: selected_h={res_h['selected_h']:.6g} "
                    f"(2^{math.log2(res_h['selected_h']):.0f}), "
                    f"largest_stable_h={res_h['largest_stable_h']:.6g}"
                )
        res_adv0 = tune_exp1_ula_step(target="separated", N=4, dataset_seed=0, T=20000, init_mode="adverse")
        h_tuning["separated_dseed0_N4_adverse"] = res_adv0
        print(
            f"  separated_dseed0_N4_adverse: selected_h={res_adv0['selected_h']:.6g} "
            f"(2^{math.log2(res_adv0['selected_h']):.0f})"
        )

        # Dataset seeds 1 and 2: separated target, N in {1, 4} (prior and adverse at N=4)
        for dseed in (1, 2):
            for N in (1, 4):
                key_str = f"separated_dseed{dseed}_N{N}_prior"
                res_h = tune_exp1_ula_step(
                    target="separated", N=N, dataset_seed=dseed, T=20000, init_mode="prior"
                )
                h_tuning[key_str] = res_h
                print(
                    f"  {key_str}: selected_h={res_h['selected_h']:.6g} "
                    f"(2^{math.log2(res_h['selected_h']):.0f})"
                )
            key_adv = f"separated_dseed{dseed}_N4_adverse"
            res_adv = tune_exp1_ula_step(
                target="separated", N=4, dataset_seed=dseed, T=20000, init_mode="adverse"
            )
            h_tuning[key_adv] = res_adv
            print(
                f"  {key_adv}: selected_h={res_adv['selected_h']:.6g} "
                f"(2^{math.log2(res_adv['selected_h']):.0f})"
            )

        with open(h_Path, "w") as f:
            json.dump(h_tuning, f, indent=2)

    # -----------------------------------------------------------------------
    # 3. HMC 1,000-iteration timing projection check
    # -----------------------------------------------------------------------
    print("[3/6] Running 1,000-iteration HMC fallback timing check (N=4)...")
    hmc_timing = run_hmc_timing_projection()
    with open(RESULTS_DIR / "exp1_hmc_timing.json", "w") as f:
        json.dump(hmc_timing, f, indent=2)
    print(
        f"  -> 1,000 iters (10 seeds): {hmc_timing['elapsed_1k_sec_10seeds']:.3f}s; "
        f"projected 20,000 iters: {hmc_timing['projected_20k_sec_10seeds']:.2f}s "
        f"({hmc_timing['projected_20k_min_10seeds']:.3f} min < 10 min cap)"
    )

    # -----------------------------------------------------------------------
    # 4. Run all Experiment 1 cells
    # -----------------------------------------------------------------------
    print("[4/6] Running Experiment 1 main grid, adverse start, ablations, and dataset seeds 1 & 2...")
    all_rows = []

    LONG_CHECKPOINTS = tuple(list(DEFAULT_CHECKPOINTS) + [50000, 100000, 200000])
    EQEVAL_CHECKPOINTS = tuple(list(DEFAULT_CHECKPOINTS) + [50000, 100000])

    for target in ("smooth", "separated"):
        for N in (1, 4, 8, 64):
            h_val = float(h_tuning[f"{target}_dseed0_N{N}_prior"]["selected_h"])
            methods_here = ["EFP", "EFP-GHMC", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"]
            if N == 4:
                methods_here.append("McLatchie2026-HMC-MEADS")
            for method in methods_here:
                if N in (1, 4):
                    T_cell = 200000
                    ckpts_cell = LONG_CHECKPOINTS
                elif target == "separated" and N in (8, 64) and method in ("EFP", "EFP-MEADS", "McLatchie2026"):
                    T_cell = 200000
                    ckpts_cell = LONG_CHECKPOINTS
                elif target == "smooth" and N in (8, 64) and method == "McLatchie2026":
                    T_cell = 100000
                    ckpts_cell = EQEVAL_CHECKPOINTS
                else:
                    T_cell = 20000
                    ckpts_cell = DEFAULT_CHECKPOINTS

                t_c0 = time.perf_counter()
                rows = run_exp1_cell(
                    target=target,
                    method=method,
                    N=N,
                    variant="main",
                    dataset_seed=0,
                    run_seeds=EVAL_SEEDS,
                    T=T_cell,
                    checkpoints=ckpts_cell,
                    gain_b=selected_b,
                    ula_h=h_val,
                    p_J=0.2,
                    init_mode="prior",
                )
                all_rows.extend(rows)
                final_rows = [r for r in rows if r["checkpoint"] == 20000]
                mean_V = np.mean([r["V"] for r in final_rows])
                mean_werr = np.mean([r["mode_weight_err"] for r in final_rows])
                n_fail = sum(1 for r in final_rows if r["failed"])
                extra_msg = ""
                if T_cell == 200000:
                    rows_200k = [r for r in rows if r["checkpoint"] == 200000]
                    extra_msg = f", V@200k={np.mean([r['V'] for r in rows_200k]):.3e}"
                elif T_cell == 100000:
                    rows_100k = [r for r in rows if r["checkpoint"] == 100000]
                    extra_msg = f", V@100k={np.mean([r['V'] for r in rows_100k]):.3e}"
                print(
                    f"  [main] {target:9s} N={N:2d} {method:23s}: "
                    f"V@20k={mean_V:.3e}{extra_msg}, w_err={mean_werr:.4f}, fails={n_fail}/10 "
                    f"({time.perf_counter() - t_c0:.2f}s)"
                )
        # Exact m=2 marginal row and closed-form predictive rows
        all_rows.extend(evaluate_exp1_qn2_row(target=target, dataset_seed=0))
        all_rows.extend(evaluate_exp1_closed_form_rows(target=target, dataset_seed=0))

    # 4a-bis. Crossover regime on separated target: N in {16, 32} (EFP, EFP-MEADS, McLatchie2026)
    for N_cross in (16, 32):
        for method in ("EFP", "EFP-MEADS", "McLatchie2026"):
            t_c0 = time.perf_counter()
            rows = run_exp1_cell(
                target="separated",
                method=method,
                N=N_cross,
                variant="main",
                dataset_seed=0,
                run_seeds=EVAL_SEEDS,
                T=20000,
                checkpoints=DEFAULT_CHECKPOINTS,
                gain_b=selected_b,
                ula_h=0.01,
                p_J=0.2,
                init_mode="prior",
            )
            all_rows.extend(rows)
            final_rows = [r for r in rows if r["checkpoint"] == 20000]
            print(
                f"  [crossover] separated N={N_cross:2d} {method:15s}: "
                f"V={np.mean([r['V'] for r in final_rows]):.3e}, "
                f"w_err={np.mean([r['mode_weight_err'] for r in final_rows]):.4f} "
                f"({time.perf_counter() - t_c0:.2f}s)"
            )

    # 4b. Adverse all-left start at N = 4 on separated target (dataset_seed = 0)
    h_adv0 = float(h_tuning["separated_dseed0_N4_adverse"]["selected_h"])
    for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
        rows = run_exp1_cell(
            target="separated",
            method=method,
            N=4,
            variant="adverse",
            dataset_seed=0,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            ula_h=h_adv0,
            p_J=0.2,
            init_mode="adverse",
        )
        all_rows.extend(rows)
        final_rows = [r for r in rows if r["checkpoint"] == 20000]
        print(
            f"  [adverse] separated N=4 {method:13s}: "
            f"V={np.mean([r['V'] for r in final_rows]):.3e}, "
            f"w_err={np.mean([r['mode_weight_err'] for r in final_rows]):.4f}"
        )

    # 4c. Separated target ablations (dataset_seed = 0):
    # - p_J sensitivity (p_J in {0.05, 0.5}) at N = 4 on separated target (EFP and EFP-MEADS)
    for p_J_val, var_name in [(0.05, "pJ_0.05"), (0.5, "pJ_0.5")]:
        for method in ("EFP", "EFP-MEADS"):
            rows = run_exp1_cell(
                target="separated",
                method=method,
                N=4,
                variant=var_name,
                dataset_seed=0,
                run_seeds=EVAL_SEEDS,
                T=20000,
                checkpoints=DEFAULT_CHECKPOINTS,
                gain_b=selected_b,
                ula_h=0.01,
                p_J=p_J_val,
                init_mode="prior",
            )
            all_rows.extend(rows)
            final_rows = [r for r in rows if r["checkpoint"] == 20000]
            print(
                f"  [{var_name}] separated N= 4 {method:13s}: "
                f"V={np.mean([r['V'] for r in final_rows]):.3e}, "
                f"w_err={np.mean([r['mode_weight_err'] for r in final_rows]):.4f}"
            )

    # - Local-only EFP (p_J = 0) at N = 1 (prior), N = 4 (prior), N = 4 (adverse), N = 64 (prior)
    for N_loc, init_m, var_name in [
        (1, "prior", "local_only"),
        (4, "prior", "local_only"),
        (4, "adverse", "adverse_local_only"),
        (64, "prior", "local_only"),
    ]:
        rows = run_exp1_cell(
            target="separated",
            method="EFP",
            N=N_loc,
            variant=var_name,
            dataset_seed=0,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            ula_h=0.01,
            p_J=0.0,
            init_mode=init_m,
        )
        all_rows.extend(rows)
        final_rows = [r for r in rows if r["checkpoint"] == 20000]
        print(
            f"  [{var_name}] separated N={N_loc:2d} EFP: "
            f"V={np.mean([r['V'] for r in final_rows]):.3e}, "
            f"w_err={np.mean([r['mode_weight_err'] for r in final_rows]):.4f}, "
            f"G={np.mean([r['G'] for r in final_rows]):.3e}"
        )

    # - 2026-HMC with single-particle jump move at N = 4 (prior and adverse)
    for init_m, var_name in [("prior", "hmc_jump"), ("adverse", "adverse_hmc_jump")]:
        rows = run_exp1_cell(
            target="separated",
            method="McLatchie2026",
            N=4,
            variant=var_name,
            dataset_seed=0,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            init_mode=init_m,
        )
        all_rows.extend(rows)
        final_rows = [r for r in rows if r["checkpoint"] == 20000]
        print(
            f"  [{var_name}] separated N=4 McLatchie2026: "
            f"V={np.mean([r['V'] for r in final_rows]):.3e}, "
            f"w_err={np.mean([r['mode_weight_err'] for r in final_rows]):.4f}"
        )

    # - WGF leave-one-out at N = 4 (smooth and separated, prior start)
    for target in ("smooth", "separated"):
        h_val = float(h_tuning[f"{target}_dseed0_N4_prior"]["selected_h"])
        rows = run_exp1_cell(
            target=target,
            method="WGF",
            N=4,
            variant="loo",
            dataset_seed=0,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            ula_h=h_val,
            init_mode="prior",
        )
        all_rows.extend(rows)

    # 4d. Dataset seeds 1 and 2 for separated-target cells at N in {1, 4, 64}
    for dseed in (1, 2):
        print(f"  Running robustness dataset seed {dseed} (separated, N in {{1, 4, 64}})...")
        for N in (1, 4):
            h_val = float(h_tuning[f"separated_dseed{dseed}_N{N}_prior"]["selected_h"])
            for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
                rows = run_exp1_cell(
                    target="separated",
                    method=method,
                    N=N,
                    variant="main",
                    dataset_seed=dseed,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_b=selected_b,
                    ula_h=h_val,
                    p_J=0.2,
                    init_mode="prior",
                )
                all_rows.extend(rows)
            # Local-only EFP at N in {1, 4}
            rows_loc = run_exp1_cell(
                target="separated",
                method="EFP",
                N=N,
                variant="local_only",
                dataset_seed=dseed,
                run_seeds=EVAL_SEEDS,
                T=20000,
                checkpoints=DEFAULT_CHECKPOINTS,
                gain_b=selected_b,
                p_J=0.0,
                init_mode="prior",
            )
            all_rows.extend(rows_loc)

        # N = 64 on dataset seeds 1 and 2 (EFP, EFP-MEADS, McLatchie2026)
        for method in ("EFP", "EFP-MEADS", "McLatchie2026"):
            all_rows.extend(
                run_exp1_cell(
                    target="separated",
                    method=method,
                    N=64,
                    variant="main",
                    dataset_seed=dseed,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_b=selected_b,
                    ula_h=0.01,
                    p_J=0.2,
                    init_mode="prior",
                )
            )

        # Adverse start at N = 4 for EFP, EFP-MEADS, EFP-ULA, WGF, McLatchie2026 + local-only EFP + 2026-HMC with jump
        h_adv = float(h_tuning[f"separated_dseed{dseed}_N4_adverse"]["selected_h"])
        for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
            all_rows.extend(
                run_exp1_cell(
                    target="separated",
                    method=method,
                    N=4,
                    variant="adverse",
                    dataset_seed=dseed,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_b=selected_b,
                    ula_h=h_adv,
                    p_J=0.2,
                    init_mode="adverse",
                )
            )
        all_rows.extend(
            run_exp1_cell(
                target="separated",
                method="EFP",
                N=4,
                variant="adverse_local_only",
                dataset_seed=dseed,
                run_seeds=EVAL_SEEDS,
                T=20000,
                checkpoints=DEFAULT_CHECKPOINTS,
                gain_b=selected_b,
                p_J=0.0,
                init_mode="adverse",
            )
        )
        for init_m, var_name in [("prior", "hmc_jump"), ("adverse", "adverse_hmc_jump")]:
            all_rows.extend(
                run_exp1_cell(
                    target="separated",
                    method="McLatchie2026",
                    N=4,
                    variant=var_name,
                    dataset_seed=dseed,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
                    gain_b=selected_b,
                    init_mode=init_m,
                )
            )
        all_rows.extend(evaluate_exp1_qn2_row(target="separated", dataset_seed=dseed))
        all_rows.extend(evaluate_exp1_closed_form_rows(target="separated", dataset_seed=dseed))

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(RESULTS_DIR / "exp1_results.csv", index=False)
    print(f"  -> Saved {len(df_all)} rows to results/exp1_results.csv")

    # -----------------------------------------------------------------------
    # 5. Optional h-sweep on smooth target at N = 4 (WGF and EFP-ULA, 10 seeds, full horizon)
    # -----------------------------------------------------------------------
    print("[5/6] Running h-sweep on smooth target at N = 4 (WGF and EFP-ULA, h in {2^-2..2^-12})...")
    hsweep_rows = []
    for h_val in ULA_H_GRID:
        k_exp = int(round(-math.log2(h_val)))
        for method in ("WGF", "EFP-ULA"):
            rows_h = run_exp1_cell(
                target="smooth",
                method=method,
                N=4,
                variant=f"hsweep_2m{k_exp}",
                dataset_seed=0,
                run_seeds=EVAL_SEEDS,
                T=20000,
                checkpoints=DEFAULT_CHECKPOINTS,
                gain_b=selected_b,
                ula_h=h_val,
                init_mode="prior",
                save_snapshots=False,
            )
            for r in rows_h:
                r["h"] = h_val
                r["log2_h"] = -k_exp
            hsweep_rows.extend(rows_h)
    df_hsweep = pd.DataFrame(hsweep_rows)
    df_hsweep.to_csv(RESULTS_DIR / "exp1_h_sweep.csv", index=False)
    print(f"  -> Saved {len(df_hsweep)} rows to results/exp1_h_sweep.csv")

    # -----------------------------------------------------------------------
    # 6. Generate Figure 1, G-vs-S panel, h-sweep figure, and summary markdown
    # -----------------------------------------------------------------------
    print("[6/6] Generating Experiment 1 figures and results/exp1_summary.md...")
    generate_exp1_figures(df_all, df_hsweep)
    write_exp1_summary(df_all, b_tuning, h_tuning, hmc_timing)
    print(f"Done in {time.perf_counter() - t_start_all:.1f}s.")


def _fmt_msd(vals: pd.Series | np.ndarray, sci: bool = True, digits: int = 3) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "—"
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if sci:
        return f"`{m:.{digits}e} ± {s:.2e}`"
    return f"`{m:.{digits}f} ± {s:.{digits}f}`"


def write_exp1_summary(
    df: pd.DataFrame,
    b_tuning: Dict[str, Any],
    h_tuning: Dict[str, Any],
    hmc_timing: Dict[str, Any],
) -> None:
    """Write comprehensive results/exp1_summary.md with mean ± sd across the 10 evaluation seeds."""
    lines = ["# Experiment 1 — Summary Tables (`mean ± sd` across 10 evaluation seeds)\n"]

    # Reference table across seeds 0, 1, 2
    lines.append("## 1. Reference Fixed-Point Solutions ($\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 8$)\n")
    lines.append("| Target | Dataset Seed | Residual $\\|z^\\star - \\mu(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(A)$ | $\\mathrm{NLL}(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |")
    lines.append("|---|---:|---|---|---|---|---|---|---|---|")
    for target in ("smooth", "separated"):
        for dseed in (0, 1, 2):
            _, _, ref, _ = make_exp1_model_and_ref(target=target, dataset_seed=dseed)
            lines.append(
                f"| `{target}` | {dseed} | `{float(ref['rel_residual']):.2e}` | `{float(ref['w_star_A']):.6f}` | "
                f"`{float(ref['nll_star']):.6f}` | `{float(ref['lam_rho_star']):.4f}` | "
                f"`{float(ref['rel_diff_z_double']):.2e}` | `{float(ref['abs_diff_wA_double']):.2e}` | "
                f"`{float(ref['rel_diff_z_wide']):.2e}` | `{float(ref['abs_diff_wA_wide']):.2e}` |"
            )

    # Main 20,000-iteration tables
    for target in ("smooth", "separated"):
        lines.append(f"\n## 2. Main Results — `{target}` Target at $t = 20,000$ (`dataset_seed = 0`, `mean ± sd` over 10 seeds)\n")
        lines.append("| $N$ | Method | $V(z_T)$ | $W_1(Q, Q^\\star)$ | $\\mathrm{KS}(Q, Q^\\star)$ | Held-out NLL | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | $G(z_T)$ | $S(z_T)$ | Jump Acc. Rate | Jump Basin-Cross Frac. | Evals | Fails |")
        lines.append("|---:|---|---|---|---|---|---|---|---|---|---|---|---:|---:|")
        sub_t = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["checkpoint"] == 20000)]
        for N in (1, 4, 8, 64):
            for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
                m_df = sub_t[(sub_t["N"] == N) & (sub_t["method"] == method)]
                if m_df.empty:
                    continue
                ok = m_df[~m_df["failed"]]
                evals_m = int(round(float(m_df["evals"].mean())))
                fails_str = f"{int(m_df['failed'].sum())}/{len(m_df)}"
                lines.append(
                    f"| {N} | `{method}` | {_fmt_msd(ok['V'])} | {_fmt_msd(ok['w1'])} | {_fmt_msd(ok['ks'])} | "
                    f"{_fmt_msd(ok['nll'], sci=False, digits=4)} | {_fmt_msd(ok['mode_weight_err'], sci=False, digits=4)} | "
                    f"{_fmt_msd(ok['G_bar'])} | {_fmt_msd(ok['G'])} | {_fmt_msd(ok['S'])} | "
                    f"{_fmt_msd(ok['jump_accept_rate'], sci=False, digits=4)} | {_fmt_msd(ok['jump_basin_cross_frac'], sci=False, digits=4)} | "
                    f"`{evals_m}` | {fails_str} |"
                )

    # Addition 1: Long-Horizon Table (t in {20000, 50000, 100000, 200000} for N in {1, 4})
    lines.append("\n## 3. Long-Horizon Extension ($T = 200,000$, $N \\in \\{1, 4\\}$, `dataset_seed = 0`, `mean ± sd` over 10 seeds)\n")
    lines.append("| Target | $N$ | Method | $V(z_{20\\mathrm{k}})$ | $V(z_{50\\mathrm{k}})$ | $V(z_{100\\mathrm{k}})$ | $V(z_{200\\mathrm{k}})$ | $W_1$ @ $200\\mathrm{k}$ | $|\\hat{w}(A)-w^\\star(A)|$ @ $200\\mathrm{k}$ | $\\bar{G}(z_{200\\mathrm{k}})$ | Jump Acc. @ $200\\mathrm{k}$ | Basin-Cross @ $200\\mathrm{k}$ |")
    lines.append("|---|---:|---|---|---|---|---|---|---|---|---|---|")
    for target in ("smooth", "separated"):
        for N in (1, 4):
            for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
                sub_m = df[(df["target"] == target) & (df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["N"] == N) & (df["method"] == method) & (~df["failed"])]
                v20 = _fmt_msd(sub_m[sub_m["checkpoint"] == 20000]["V"])
                v50 = _fmt_msd(sub_m[sub_m["checkpoint"] == 50000]["V"])
                v100 = _fmt_msd(sub_m[sub_m["checkpoint"] == 100000]["V"])
                c200 = sub_m[sub_m["checkpoint"] == 200000]
                v200 = _fmt_msd(c200["V"])
                w1_200 = _fmt_msd(c200["w1"])
                we_200 = _fmt_msd(c200["mode_weight_err"], sci=False, digits=4)
                gb_200 = _fmt_msd(c200["G_bar"])
                ja_200 = _fmt_msd(c200["jump_accept_rate"], sci=False, digits=4)
                jc_200 = _fmt_msd(c200["jump_basin_cross_frac"], sci=False, digits=4)
                lines.append(f"| `{target}` | {N} | `{method}` | {v20} | {v50} | {v100} | {v200} | {w1_200} | {we_200} | {gb_200} | {ja_200} | {jc_200} |")

    # Addition 2: Jump Diagnostics at Every Checkpoint for Every EFP Row
    lines.append("\n## 4. EFP Jump Diagnostics at Every Checkpoint (`dataset_seed = 0`, `mean ± sd` over 10 seeds)\n")
    lines.append("| Target | Variant | $N$ | Checkpoint $t$ | `tilt_mass_A` $Q_{z_t}(A)$ | `bank_frac_A` $\\hat{w}_t(A)$ | Gap $\\bar{G}(z_t)$ | Jump Acc. Rate | Jump Basin-Cross Frac. ($A \\leftrightarrow A^c$) |")
    lines.append("|---|---|---:|---:|---|---|---|---|---|")
    efp_all = df[(df["dataset_seed"] == 0) & (df["method"] == "EFP") & (df["variant"].isin(["main", "adverse"])) & (~df["failed"])]
    for (target, variant, N), grp in efp_all.groupby(["target", "variant", "N"]):
        for ckpt, c_df in grp.groupby("checkpoint"):
            lines.append(
                f"| `{target}` | `{variant}` | {N} | {int(ckpt)} | "
                f"{_fmt_msd(c_df['tilt_mass_A'], sci=False, digits=4)} | "
                f"{_fmt_msd(c_df['bank_frac_A'], sci=False, digits=4)} | "
                f"{_fmt_msd(c_df['G_bar'])} | "
                f"{_fmt_msd(c_df['jump_accept_rate'], sci=False, digits=4)} | "
                f"{_fmt_msd(c_df['jump_basin_cross_frac'], sci=False, digits=4)} |"
            )

    # Addition 3: Local-only N = 64 row in Exp. 1 separated at every checkpoint
    lines.append("\n## 5. Local-Only ($p_J = 0$) $N = 64$ Trajectory on `separated` Across All Checkpoints (`dataset_seed = 0`, `mean ± sd` over 10 seeds)\n")
    lines.append("| Variant | $N$ | Checkpoint $t$ | `bank_frac_A` $\\hat{w}_t(A)$ | `tilt_mass_A` $Q_{z_t}(A)$ | $|Q_{z_t}(A) - w^\\star(A)|$ | $V(z_t)$ | $\\bar{G}(z_t)$ | $G(z_t)$ | $S(z_t)$ |")
    lines.append("|---|---:|---:|---|---|---|---|---|---|---|")
    loc64 = df[(df["target"] == "separated") & (df["dataset_seed"] == 0) & (df["method"] == "EFP") & (df["variant"] == "local_only") & (df["N"] == 64)]
    for ckpt, c_df in loc64.groupby("checkpoint"):
        lines.append(
            f"| `local_only` | 64 | {int(ckpt)} | "
            f"{_fmt_msd(c_df['bank_frac_A'], sci=False, digits=4)} | "
            f"{_fmt_msd(c_df['tilt_mass_A'], sci=False, digits=4)} | "
            f"{_fmt_msd(c_df['mode_weight_err'], sci=False, digits=4)} | "
            f"{_fmt_msd(c_df['V'])} | {_fmt_msd(c_df['G_bar'])} | {_fmt_msd(c_df['G'])} | {_fmt_msd(c_df['S'])} |"
        )

    # Adverse & Ablations at t = 20,000
    lines.append("\n## 6. Adverse Start ($N = 4$) and Separated Ablations at $t = 20,000$ (`dataset_seed = 0`, `mean ± sd` over 10 seeds)\n")
    lines.append("| Target | Variant | $N$ | Method | $V(z_T)$ | $W_1$ | Held-out NLL | `tilt_mass_A` | `bank_frac_A` | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | $G(z_T)$ | $S(z_T)$ | Jump Acc. | Basin-Cross |")
    lines.append("|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|")
    sub_abl = df[(df["dataset_seed"] == 0) & (df["checkpoint"] == 20000) & (df["variant"] != "main") & (~df["variant"].str.startswith("hsweep"))]
    for _, grp in sub_abl.groupby(["target", "variant", "N", "method"], sort=False):
        r0 = grp.iloc[0]
        ok = grp[~grp["failed"]]
        lines.append(
            f"| `{r0['target']}` | `{r0['variant']}` | {int(r0['N'])} | `{r0['method']}` | "
            f"{_fmt_msd(ok['V'])} | {_fmt_msd(ok['w1'])} | {_fmt_msd(ok['nll'], sci=False, digits=4)} | "
            f"{_fmt_msd(ok['tilt_mass_A'], sci=False, digits=4)} | {_fmt_msd(ok['bank_frac_A'], sci=False, digits=4)} | "
            f"{_fmt_msd(ok['mode_weight_err'], sci=False, digits=4)} | "
            f"{_fmt_msd(ok['G_bar'])} | {_fmt_msd(ok['G'])} | {_fmt_msd(ok['S'])} | "
            f"{_fmt_msd(ok['jump_accept_rate'], sci=False, digits=4)} | {_fmt_msd(ok['jump_basin_cross_frac'], sci=False, digits=4)} |"
        )

    # Robustness across dataset seeds 0, 1, 2
    lines.append("\n## 7. Multi-Dataset Robustness (`separated`, `dataset_seed` $\\in \\{0, 1, 2\\}$, $t = 20,000$, `mean ± sd` over 10 seeds)\n")
    lines.append("| Dataset Seed | Variant | $N$ | Method | $V(z_T)$ | $|\\hat{w}(A) - w^\\star(A)|$ | $\\bar{G}(z_T)$ | Jump Acc. Rate | Jump Basin-Cross Frac. |")
    lines.append("|---:|---|---:|---|---|---|---|---|---|")
    sub_rob = df[(df["target"] == "separated") & (df["checkpoint"] == 20000) & (df["N"].isin([1, 2, 4])) & (~df["variant"].str.startswith("hsweep"))]
    for (dseed, variant, N, method), grp in sub_rob.groupby(["dataset_seed", "variant", "N", "method"]):
        ok = grp[~grp["failed"]]
        lines.append(
            f"| {int(dseed)} | `{variant}` | {int(N)} | `{method}` | "
            f"{_fmt_msd(ok['V'])} | {_fmt_msd(ok['mode_weight_err'], sci=False, digits=4)} | "
            f"{_fmt_msd(ok['G_bar'])} | "
            f"{_fmt_msd(ok['jump_accept_rate'], sci=False, digits=4)} | {_fmt_msd(ok['jump_basin_cross_frac'], sci=False, digits=4)} |"
        )

    with open(RESULTS_DIR / "exp1_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def generate_exp1_figures(df: pd.DataFrame, df_hsweep: pd.DataFrame) -> None:
    """Create Figure 1 (PLAN_v2.md §4), G-vs-S panel, and h-sweep figure."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )
    method_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-", "label": "EFP (MALA + jump)"},
        "EFP-MEADS": {"color": "#9467bd", "marker": "P", "ls": "-", "label": "EFP-MEADS (GHMC + jump)"},
        "EFP-GHMC": {"color": "#17becf", "marker": "v", "ls": "--", "label": "EFP-GHMC (DA + jump)"},
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "EFP-ULA"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-.", "label": "WGF"},
        "McLatchie2026": {"color": "#d62728", "marker": "d", "ls": ":", "label": "McLatchie 2026"},
        "McLatchie2026-HMC-MEADS": {"color": "#8c564b", "marker": "X", "ls": ":", "label": "McLatchie 2026 (HMC-MEADS)"},
    }

    # --- Figure 1: 2x4 grid of V vs iterations + mode weight error + G vs S ---
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.15], hspace=0.35, wspace=0.32)

    df_main = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]
    Ns = [1, 4, 8, 64]

    for row_idx, target in enumerate(["smooth", "separated"]):
        for col_idx, N in enumerate(Ns):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            max_ckpt_panel = 200000 if N == 1 else 20000
            sub = df_main[(df_main["target"] == target) & (df_main["N"] == N) & (df_main["checkpoint"] <= max_ckpt_panel)]
            for method, st in method_styles.items():
                m_sub = sub[(sub["method"] == method) & (~sub["failed"])]
                if m_sub.empty:
                    continue
                grp = m_sub.groupby("checkpoint")["V"].agg(["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
                grp.columns = ["med", "q25", "q75"]
                ckpts = grp.index.values
                ax.plot(ckpts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.6, ms=4.5, label=st["label"])
                ax.fill_between(ckpts, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)

            # Reference 1/t slope guide
            t_ref = np.array([1250.0, float(max_ckpt_panel)])
            ax.plot(t_ref, (1.5 / float(N)) * (1250.0 / t_ref) * 1e-3, color="gray", ls=":", lw=1.0, alpha=0.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if N == 1:
                ax.set_xticks([1250, 5000, 20000, 50000, 200000])
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "5k", "20k", "50k", "200k"]))
            else:
                ax.set_xticks([1250, 2500, 5000, 10000, 20000])
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"]))
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{target.capitalize()}, $N = {N}$" + (" (to 200k)" if N == 1 else ""))
            if row_idx == 1:
                ax.set_xlabel("Outer iterations $t$")
            if col_idx == 0:
                ax.set_ylabel("$V(z_t) = D_L(z_t, z^\\star)$")
            ax.grid(True, which="both", ls=":", alpha=0.4)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="lower left", framealpha=0.9)

    # Top-right panel (gs[0, 4]): Mode-weight error vs N at final stage (t = 20,000) on separated target
    ax_w = fig.add_subplot(gs[0, 4])
    sub_sep_final = df_main[(df_main["target"] == "separated") & (df_main["checkpoint"] == 20000)]
    for method, st in method_styles.items():
        m_sub = sub_sep_final[(sub_sep_final["method"] == method) & (~sub_sep_final["failed"])]
        if m_sub.empty:
            continue
        grp = m_sub.groupby("N")["mode_weight_err"].agg(["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
        grp.columns = ["med", "q25", "q75"]
        ax_w.plot(grp.index.values, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.6, label=st["label"])
        ax_w.fill_between(grp.index.values, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)
    ax_w.axhline(0.02, color="gray", ls="--", lw=1.0, label="$\\pm 0.02$ band")
    ax_w.set_xscale("log", base=2)
    ax_w.set_yscale("log")
    ax_w.set_xticks(Ns)
    ax_w.set_xticklabels([str(n) for n in Ns])
    ax_w.set_title("Separated: Mode-weight error")
    ax_w.set_xlabel("Bank size $N$")
    ax_w.set_ylabel("$|\\hat{w}(A) - w^\\star(A)|$")
    ax_w.grid(True, which="both", ls=":", alpha=0.4)

    # Bottom-right panel (gs[1, 4]): Certificate G(z_t) vs exact S(z_t) across all EFP runs
    ax_gs = fig.add_subplot(gs[1, 4])
    efp_rows = df[(df["dataset_seed"] == 0) & (df["method"] == "EFP") & (~df["failed"])]
    for var, col, mk, lbl in [
        ("main", "#1f77b4", "o", "EFP (MALA+jump)"),
        ("local_only", "#9467bd", "x", "EFP (local-only)"),
        ("adverse", "#2ca02c", "^", "EFP (adverse, jump)"),
        ("adverse_local_only", "#e377c2", "v", "EFP (adverse, local)"),
    ]:
        v_sub = efp_rows[efp_rows["variant"] == var]
        if not v_sub.empty:
            ax_gs.scatter(v_sub["S"], v_sub["G"], c=col, marker=mk, s=16, alpha=0.65, label=lbl)
    s_min = max(float(efp_rows["S"].min()) * 0.5, 1e-7)
    s_max = float(efp_rows["G"].max()) * 2.0
    diag = np.logspace(math.log10(s_min), math.log10(s_max), 100)
    ax_gs.plot(diag, diag, "k--", lw=1.2, label="$G = S$")
    ax_gs.set_xscale("log")
    ax_gs.set_yscale("log")
    ax_gs.set_title("Certificate: $G(z_t)$ vs $S(z_t)$")
    ax_gs.set_xlabel("Exact $S(z_t)$")
    ax_gs.set_ylabel("Duality gap $G(z_t) = \\lambda D_L(\\mu(z_t), z_t)$")
    ax_gs.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    ax_gs.grid(True, which="both", ls=":", alpha=0.4)

    fig.savefig(FIGURES_DIR / "fig1_exp1.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig1_exp1.png", bbox_inches="tight")
    plt.close(fig)

    # --- Standalone Long-Horizon Figure (N in {1, 4} to T = 200,000) ---
    fig_lh, axes_lh = plt.subplots(2, 2, figsize=(11, 7.5))
    for r_i, target in enumerate(["smooth", "separated"]):
        for c_i, N in enumerate([1, 4]):
            ax = axes_lh[r_i, c_i]
            sub = df_main[(df_main["target"] == target) & (df_main["N"] == N)]
            for method, st in method_styles.items():
                m_sub = sub[(sub["method"] == method) & (~sub["failed"])]
                if m_sub.empty:
                    continue
                grp = m_sub.groupby("checkpoint")["V"].agg(["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
                grp.columns = ["med", "q25", "q75"]
                ckpts = grp.index.values
                ax.plot(ckpts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.7, ms=4.5, label=st["label"])
                ax.fill_between(ckpts, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)
            t_ref = np.array([1250.0, 200000.0])
            ax.plot(t_ref, (1.5 / float(N)) * (1250.0 / t_ref) * 1e-3, color="gray", ls=":", lw=1.0, alpha=0.6, label="$O(1/t)$ guide")
            ax.axvline(20000.0, color="k", ls="--", lw=0.8, alpha=0.4)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1250, 2500, 5000, 10000, 20000, 50000, 100000, 200000])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k", "50k", "100k", "200k"]))
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{target.capitalize()}, $N = {N}$ ($T = 200,000$)")
            if r_i == 1:
                ax.set_xlabel("Outer iterations $t$")
            if c_i == 0:
                ax.set_ylabel("$V(z_t) = D_L(z_t, z^\\star)$")
            ax.grid(True, which="both", ls=":", alpha=0.4)
            if r_i == 0 and c_i == 0:
                ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig_lh.tight_layout()
    fig_lh.savefig(FIGURES_DIR / "fig1_long_horizon.pdf", bbox_inches="tight")
    fig_lh.savefig(FIGURES_DIR / "fig1_long_horizon.png", bbox_inches="tight")
    plt.close(fig_lh)

    # --- Standalone G-vs-S Certificate Panel ---
    fig_gs, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for var, col, mk, lbl in [
        ("main", "#1f77b4", "o", "Main (MALA + jump)"),
        ("local_only", "#9467bd", "x", "Local-only ($p_J=0$, prior start)"),
        ("adverse", "#2ca02c", "^", "Adverse start (MALA + jump)"),
        ("adverse_local_only", "#d62728", "v", "Adverse start (local-only, pinned/slow)"),
    ]:
        v_sub = efp_rows[efp_rows["variant"] == var]
        if not v_sub.empty:
            ax1.scatter(v_sub["S"], v_sub["G"], c=col, marker=mk, s=22, alpha=0.7, label=lbl)
            ratios = v_sub["G"] / np.maximum(v_sub["S"], 1e-30)
            ax2.scatter(v_sub["checkpoint"], ratios, c=col, marker=mk, s=22, alpha=0.7, label=lbl)

    ax1.plot(diag, diag, "k--", lw=1.2, label="$G = S$ boundary")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Exact posterior error $S(z_t)$")
    ax1.set_ylabel("Duality gap $G(z_t)$")
    ax1.set_title("Exact Dominance $G(z_t) \\geq S(z_t)$")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, which="both", ls=":", alpha=0.4)

    ax2.axhline(1.0, color="k", ls="--", lw=1.2, label="$G / S = 1$")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([1250, 2500, 5000, 10000, 20000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"]))
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("Checkpoint iteration $t$")
    ax2.set_ylabel("Ratio $G(z_t) / S(z_t)$")
    ax2.set_title("Certificate Tightness Ratio $G(z_t) / S(z_t) \\geq 1$")
    ax2.grid(True, which="both", ls=":", alpha=0.4)

    fig_gs.tight_layout()
    fig_gs.savefig(FIGURES_DIR / "fig1_g_vs_s.pdf", bbox_inches="tight")
    fig_gs.savefig(FIGURES_DIR / "fig1_g_vs_s.png", bbox_inches="tight")
    plt.close(fig_gs)

    # --- Standalone h-sweep figure (smooth, N=4) ---
    if not df_hsweep.empty:
        fig_h, (ax_hv, ax_hf) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        sub_h_final = df_hsweep[df_hsweep["checkpoint"] == 20000]
        for method, st in [("EFP-ULA", method_styles["EFP-ULA"]), ("WGF", method_styles["WGF"])]:
            m_all = sub_h_final[sub_h_final["method"] == method]
            m_ok = m_all[~m_all["failed"]]
            if not m_ok.empty:
                grp = m_ok.groupby("h")["V"].agg(["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
                grp.columns = ["med", "q25", "q75"]
                ax_hv.plot(grp.index.values, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label=method)
                ax_hv.fill_between(grp.index.values, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)
            fail_rate = m_all.groupby("h")["failed"].mean()
            ax_hf.plot(fail_rate.index.values, fail_rate.values, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label=method)

        ax_hv.set_xscale("log", base=2)
        ax_hv.set_yscale("log")
        ax_hv.set_xlabel("ULA step size $h$")
        ax_hv.set_ylabel("Final $V(z_T)$ at $T = 20,000$")
        ax_hv.set_title("Smooth Target ($N = 4$): $V(z_T)$ vs Step Size $h$")
        ax_hv.legend()
        ax_hv.grid(True, which="both", ls=":", alpha=0.4)

        ax_hf.set_xscale("log", base=2)
        ax_hf.set_ylim(-0.05, 1.05)
        ax_hf.set_xlabel("ULA step size $h$")
        ax_hf.set_ylabel("Fraction of diverged seeds")
        ax_hf.set_title("Smooth Target ($N = 4$): Divergence Rate vs $h$")
        ax_hf.legend()
        ax_hf.grid(True, which="both", ls=":", alpha=0.4)

        fig_h.tight_layout()
        fig_h.savefig(FIGURES_DIR / "fig1_h_sweep.pdf", bbox_inches="tight")
        fig_h.savefig(FIGURES_DIR / "fig1_h_sweep.png", bbox_inches="tight")
        plt.close(fig_h)


if __name__ == "__main__":
    main()
