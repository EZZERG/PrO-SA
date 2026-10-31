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

    # 4a. Main grid (dataset_seed = 0): {smooth, separated} x N in {1, 4, 8, 64} x 4 methods
    for target in ("smooth", "separated"):
        for N in (1, 4, 8, 64):
            h_val = float(h_tuning[f"{target}_dseed0_N{N}_prior"]["selected_h"])
            for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
                t_c0 = time.perf_counter()
                rows = run_exp1_cell(
                    target=target,
                    method=method,
                    N=N,
                    variant="main",
                    dataset_seed=0,
                    run_seeds=EVAL_SEEDS,
                    T=20000,
                    checkpoints=DEFAULT_CHECKPOINTS,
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
                print(
                    f"  [main] {target:9s} N={N:2d} {method:13s}: "
                    f"V={mean_V:.3e}, w_err={mean_werr:.4f}, fails={n_fail}/10 "
                    f"({time.perf_counter() - t_c0:.2f}s)"
                )
        # Exact m=2 marginal row
        all_rows.extend(evaluate_exp1_qn2_row(target=target, dataset_seed=0))

    # 4b. Adverse all-left start at N = 4 on separated target (dataset_seed = 0)
    h_adv0 = float(h_tuning["separated_dseed0_N4_adverse"]["selected_h"])
    for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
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

    # 4d. Dataset seeds 1 and 2 for every separated-target cell at N in {1, 4}
    for dseed in (1, 2):
        print(f"  Running robustness dataset seed {dseed} (separated, N in {{1, 4}})...")
        for N in (1, 4):
            h_val = float(h_tuning[f"separated_dseed{dseed}_N{N}_prior"]["selected_h"])
            for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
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

        # Adverse start at N = 4 for all four methods + local-only EFP + 2026-HMC with jump
        h_adv = float(h_tuning[f"separated_dseed{dseed}_N4_adverse"]["selected_h"])
        for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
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
    # 6. Generate Figure 1, G-vs-S panel, and h-sweep figure
    # -----------------------------------------------------------------------
    print("[6/6] Generating Experiment 1 figures...")
    generate_exp1_figures(df_all, df_hsweep)
    print(f"Done in {time.perf_counter() - t_start_all:.1f}s.")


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
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "EFP-ULA"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-.", "label": "WGF"},
        "McLatchie2026": {"color": "#d62728", "marker": "d", "ls": ":", "label": "McLatchie 2026"},
    }

    # --- Figure 1: 2x4 grid of V vs iterations + mode weight error + G vs S ---
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.15], hspace=0.35, wspace=0.32)

    df_main = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]
    Ns = [1, 4, 8, 64]

    for row_idx, target in enumerate(["smooth", "separated"]):
        for col_idx, N in enumerate(Ns):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            sub = df_main[(df_main["target"] == target) & (df_main["N"] == N)]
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
            t_ref = np.array([1250.0, 20000.0])
            ax.plot(t_ref, (1.5 / float(N)) * (1250.0 / t_ref) * 1e-3, color="gray", ls=":", lw=1.0, alpha=0.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1250, 2500, 5000, 10000, 20000])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"]))
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{target.capitalize()}, $N = {N}$")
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
