"""Driver script for Experiment 3: Part A force curves, ULA step tuning,
Part B main grid, Poisson-Gibbs rows, near-needle initialization, robustness seeds 1 & 2,
h-sweep at b_v=0.004 N=64, summary tables, and Figure 3 (PLAN_v2.md §6, HANDOVER.md §5).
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
from pro_efp.exp3 import (
    DEFAULT_CHECKPOINTS,
    EVAL_SEEDS,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    ULA_H_GRID,
    bv_tag,
    compute_exp3_part_a_forces,
    make_exp3_model_and_ref,
    run_exp3_cell,
    tune_exp3_ula_step,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT_DIR / "figures"


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen gain offset b from Exp. 1
    b_tuning_path = RESULTS_DIR / "exp1_tuning_b.json"
    if b_tuning_path.exists():
        with open(b_tuning_path) as f:
            selected_b = float(json.load(f)["selected_b"])
    else:
        selected_b = 20.0
    print(f"[1/6] Using frozen EFP gain offset b = {selected_b}")

    # -----------------------------------------------------------------------
    # 1. Verify all 6 references are loaded
    # -----------------------------------------------------------------------
    print("[2/6] Loading and verifying Experiment 3 2-D references...")
    for b_v in (0.04, 0.004):
        for dseed in (0, 1, 2):
            _, _, ref, _ = make_exp3_model_and_ref(b_v=b_v, dataset_seed=dseed)
            print(
                f"  b_v={b_v:5.3f} seed={dseed}: rel_res={float(ref['rel_residual']):.2e}, "
                f"w*(A)={float(ref['w_star_A']):.6f}, needle_mass*={float(ref['needle_mass_star']):.6f}, "
                f"NLL*={float(ref['nll_star']):.6f}"
            )

    # -----------------------------------------------------------------------
    # 2. Part A deterministic force diagnostic
    # -----------------------------------------------------------------------
    print("[3/6] Computing Part A deterministic force curves...")
    part_a = compute_exp3_part_a_forces(b_v_values=(0.04, 0.004), N=4, dataset_seed=0)
    with open(RESULTS_DIR / "exp3_part_a.json", "w") as f:
        json.dump(part_a, f, indent=2)

    # -----------------------------------------------------------------------
    # 3. Tune ULA step size h on tuning seeds over full T = 20,000 horizon
    # -----------------------------------------------------------------------
    h_tuning_path = RESULTS_DIR / "exp3_tuning_h.json"
    if h_tuning_path.exists():
        with open(h_tuning_path) as f:
            h_tuning = json.load(f)
    else:
        h_tuning = {}

    tuning_specs = []
    for dseed in (0, 1, 2):
        for b_v in (0.04, 0.004):
            for N in (4, 64):
                tuning_specs.append((b_v, N, dseed, "prior"))
    tuning_specs.append((0.004, 4, 0, "near_needle"))

    print("[4/6] Tuning ULA step size h over full T=20,000 horizon...")
    updated_h = False
    for b_v, N, dseed, init_m in tuning_specs:
        key_h = f"bv_{bv_tag(b_v)}_dseed{dseed}_N{N}_{init_m}"
        if key_h not in h_tuning:
            t_h0 = time.perf_counter()
            res_h = tune_exp3_ula_step(b_v=b_v, N=N, dataset_seed=dseed, T=20000, init_mode=init_m)
            h_tuning[key_h] = res_h
            updated_h = True
            print(
                f"  {key_h}: selected h = {res_h['selected_h']:.6g} "
                f"(2^{int(round(math.log2(res_h['selected_h'])))}), "
                f"largest_stable = {res_h['largest_stable_h']:.6g} ({time.perf_counter() - t_h0:.1f}s)"
            )
        else:
            res_h = h_tuning[key_h]
            print(
                f"  {key_h}: cached h = {res_h['selected_h']:.6g} "
                f"(2^{int(round(math.log2(res_h['selected_h'])))})"
            )
    if updated_h:
        with open(h_tuning_path, "w") as f:
            json.dump(h_tuning, f, indent=2)

    # -----------------------------------------------------------------------
    # 4. Run Part B cells (main grid, Poisson-Gibbs, near-needle, p_J sensitivity, seeds 1 & 2)
    # -----------------------------------------------------------------------
    print("[5/6] Running Experiment 3 Part B cells...")
    all_rows = []
    EQEVAL_CHECKPOINTS = tuple(list(DEFAULT_CHECKPOINTS) + [50000, 100000])
    LONG_EFP_CHECKPOINTS = tuple(list(DEFAULT_CHECKPOINTS) + [50000, 100000, 200000, 400000])
    EFP_VARIANTS = ("EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local", "EFP-PoisGibbs", "EFP-ULA")

    # 4a. Main grid (dataset_seed = 0, prior start) + EFP-MEADS, EFP-GHMC-P, EFP-PoisGibbs, 400k EFP variants at N=64, and 100k McLatchie2026 at N=64
    for b_v in (0.04, 0.004):
        bv_str = bv_tag(b_v)
        for N in (4, 64):
            h_val = float(h_tuning[f"bv_{bv_str}_dseed0_N{N}_prior"]["selected_h"])
            methods_here = ["EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local", "EFP-ULA", "WGF", "McLatchie2026"]
            if N == 64 or (N == 4 and abs(b_v - 0.004) < 1e-6):
                methods_here.append("EFP-PoisGibbs")
            for method in methods_here:
                t_c = time.perf_counter()
                if N == 64 and method in EFP_VARIANTS:
                    T_cell = 400000
                    ckpts_cell = LONG_EFP_CHECKPOINTS
                elif N == 64 and method == "McLatchie2026":
                    T_cell = 100000
                    ckpts_cell = EQEVAL_CHECKPOINTS
                else:
                    T_cell = 20000
                    ckpts_cell = DEFAULT_CHECKPOINTS
                rows = run_exp3_cell(
                    b_v=b_v,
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
                f_rows = [r for r in rows if r["checkpoint"] == 20000]
                ok_rows = [r for r in f_rows if not r["failed"]]
                n_fail = sum(1 for r in f_rows if r["failed"])
                mean_V = float(np.mean([r["V"] for r in ok_rows])) if ok_rows else float("nan")
                mean_nll = float(np.mean([r["nll_diff"] for r in ok_rows])) if ok_rows else float("nan")
                max_strk = int(np.max([r["max_rej_streak"] for r in f_rows]))
                extra_msg = ""
                if T_cell == 400000:
                    f400 = [r for r in rows if r["checkpoint"] == 400000 and not r["failed"]]
                    v400 = float(np.mean([r["V"] for r in f400])) if f400 else float("nan")
                    extra_msg = f", V@400k={v400:.3e}"
                elif T_cell == 100000:
                    f100 = [r for r in rows if r["checkpoint"] == 100000 and not r["failed"]]
                    v100 = float(np.mean([r["V"] for r in f100])) if f100 else float("nan")
                    extra_msg = f", V@100k={v100:.3e}"
                print(
                    f"  [main] b_v={b_v:5.3f} N={N:2d} {method:14s}: "
                    f"V={mean_V:.3e}{extra_msg}, dNLL={mean_nll:+.4f}, fails={n_fail}/10, "
                    f"max_streak={max_strk} ({time.perf_counter() - t_c:.2f}s)"
                )

    # 4b. Near-needle initialization at N = 4, b_v = 0.004 (dataset_seed = 0)
    h_nn = float(h_tuning["bv_0.004_dseed0_N4_near_needle"]["selected_h"])
    for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
        t_c = time.perf_counter()
        rows = run_exp3_cell(
            b_v=0.004,
            method=method,
            N=4,
            variant="near_needle",
            dataset_seed=0,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            ula_h=h_nn,
            p_J=0.2,
            init_mode="near_needle",
        )
        all_rows.extend(rows)
        f_rows = [r for r in rows if r["checkpoint"] == 20000]
        ok_rows = [r for r in f_rows if not r["failed"]]
        n_fail = sum(1 for r in f_rows if r["failed"])
        mean_V = float(np.mean([r["V"] for r in ok_rows])) if ok_rows else float("nan")
        print(
            f"  [near_needle] b_v=0.004 N= 4 {method:14s}: "
            f"V={mean_V:.3e}, fails={n_fail}/10 ({time.perf_counter() - t_c:.2f}s)"
        )

    # 4b-bis. p_J sensitivity (p_J in {0.05, 0.5}) at b_v = 0.004, N = 4 (dataset_seed = 0)
    for p_J_val, var_name in [(0.05, "pJ_0.05"), (0.5, "pJ_0.5")]:
        for method in ("EFP", "EFP-MEADS"):
            t_c = time.perf_counter()
            rows = run_exp3_cell(
                b_v=0.004,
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
            f_rows = [r for r in rows if r["checkpoint"] == 20000 and not r["failed"]]
            mean_V = float(np.mean([r["V"] for r in f_rows])) if f_rows else float("nan")
            print(
                f"  [{var_name}] b_v=0.004 N= 4 {method:14s}: "
                f"V={mean_V:.3e} ({time.perf_counter() - t_c:.2f}s)"
            )

    # 4c. Dataset seeds 1 and 2 for all 20 main cells (including EFP-MEADS)
    for dseed in (1, 2):
        print(f"  Running robustness dataset seed {dseed} (all 20 main cells)...")
        for b_v in (0.04, 0.004):
            bv_str = bv_tag(b_v)
            for N in (4, 64):
                h_val = float(h_tuning[f"bv_{bv_str}_dseed{dseed}_N{N}_prior"]["selected_h"])
                for method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"):
                    rows = run_exp3_cell(
                        b_v=b_v,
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

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(RESULTS_DIR / "exp3_results.csv", index=False)
    print(f"  -> Saved {len(df_all)} rows to results/exp3_results.csv")

    # -----------------------------------------------------------------------
    # 5. Optional h-sweep at b_v = 0.004, N = 64 (WGF and EFP-ULA, every grid step)
    # -----------------------------------------------------------------------
    print("  Running h-sweep at b_v=0.004, N=64 (WGF and EFP-ULA, h in {2^-2..2^-12})...")
    hsweep_rows = []
    for h_val in ULA_H_GRID:
        k_exp = int(round(-math.log2(h_val)))
        for method in ("WGF", "EFP-ULA"):
            rows_h = run_exp3_cell(
                b_v=0.004,
                method=method,
                N=64,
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
    df_hsweep.to_csv(RESULTS_DIR / "exp3_h_sweep.csv", index=False)
    print(f"  -> Saved {len(df_hsweep)} rows to results/exp3_h_sweep.csv")

    # -----------------------------------------------------------------------
    # 6. Generate Figure 3, h-sweep figure, and summary markdown
    # -----------------------------------------------------------------------
    print("[6/6] Generating Experiment 3 figures and summary tables...")
    generate_exp3_figures(part_a, df_all, df_hsweep)
    write_exp3_summary(df_all, df_hsweep)
    print(f"Experiment 3 complete in {time.perf_counter() - t_start:.1f}s.")


def generate_exp3_figures(part_a: Dict[str, Any], df: pd.DataFrame, df_hsweep: pd.DataFrame) -> None:
    """Create Figure 3 (PLAN_v2.md §6: Part A force curves; Part B accuracy, failure, and stagnation panels)."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8,
            "figure.dpi": 150,
        }
    )
    method_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-", "label": "EFP (GHMC + jump)"},
        "EFP-MEADS": {"color": "#8c564b", "marker": "X", "ls": "-", "label": "EFP-MEADS (GHMC + jump)"},
        "EFP-GHMC-P": {"color": "#17becf", "marker": "v", "ls": "--", "label": "EFP-GHMC-P (P only + jump)"},
        "EFP-PoisGibbs": {"color": "#9467bd", "marker": "P", "ls": "-", "label": "EFP (Poisson-Gibbs)"},
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "EFP-ULA"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-.", "label": "WGF"},
        "McLatchie2026": {"color": "#d62728", "marker": "d", "ls": ":", "label": "McLatchie 2026 (Gibbs)"},
    }

    fig = plt.figure(figsize=(16, 8.8))
    gs = fig.add_gridspec(2, 4, hspace=0.36, wspace=0.32)

    # --- Top-left (gs[0, 0]): Part A Multiplier Phi_i(theta) / z_i vs sigma ---
    ax_m = fig.add_subplot(gs[0, 0])
    pa = part_a["0.004"]
    sigmas = np.array(pa["sigmas"])
    ax_m.plot(sigmas, pa["mult_wgf"], color="#ff7f0e", ls="-.", lw=1.8, label="WGF $\\Phi_i / \\hat\\mu_i \\leq N$")
    ax_m.plot(sigmas, pa["mult_efp_alpha0.1"], color="#2ca02c", ls="--", lw=1.8, label="EFP $\\alpha=0.1$ ($\\leq N/\\alpha = 40$)")
    ax_m.plot(sigmas, pa["mult_efp_alpha0.01"], color="#1f77b4", ls="-", lw=1.8, label="EFP $\\alpha=0.01$ ($\\leq N/\\alpha = 400$)")
    ax_m.plot(sigmas, pa["mult_discovery"], color="#d62728", ls=":", lw=1.8, label="Discovery $\\Phi_i / z_i^-$ (unbounded)")
    ax_m.set_xscale("log")
    ax_m.set_yscale("log")
    ax_m.invert_xaxis()
    ax_m.set_xlabel("Residual scale $\\sigma = \\sqrt{v}$ ($\\sigma \\downarrow 0$)")
    ax_m.set_ylabel("Likelihood multiplier $\\Phi_i(\\theta) / z_i$")
    ax_m.set_title("(A1) Part A: Likelihood Multiplier ($N=4$)")
    ax_m.legend(loc="upper left", fontsize=7.5)
    ax_m.grid(True, which="both", ls=":", alpha=0.4)

    # --- Bottom-left (gs[1, 0]): Part A Prior vs Likelihood Force Magnitude in s ---
    ax_f = fig.add_subplot(gs[1, 0])
    pa_04 = part_a["0.04"]
    ax_f.plot(sigmas, np.abs(pa_04["force_prior"]), "k-", lw=1.8, label="Prior $|{-a_v + b_v/\\sigma^2}|$ ($b_v=0.04$)")
    ax_f.plot(sigmas, np.abs(pa["force_prior"]), "k--", lw=1.8, label="Prior $|{-a_v + b_v/\\sigma^2}|$ ($b_v=0.004$)")
    ax_f.plot(sigmas, np.abs(pa["force_lik_wgf"]), color="#ff7f0e", ls="-.", lw=1.6, label="Lik. force $|F_{\\mathrm{lik}}|$ (WGF)")
    ax_f.plot(sigmas, np.abs(pa["force_lik_efp_alpha0.01"]), color="#1f77b4", ls="-", lw=1.6, label="Lik. force $|F_{\\mathrm{lik}}|$ ($\\alpha=0.01$)")
    ax_f.plot(sigmas, np.abs(pa["force_lik_discovery"]), color="#d62728", ls=":", lw=1.6, label="Lik. force $|F_{\\mathrm{lik}}|$ ($z^-$)")
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.invert_xaxis()
    ax_f.set_xlabel("Residual scale $\\sigma = \\sqrt{v}$ ($\\sigma \\downarrow 0$)")
    ax_f.set_ylabel("Force magnitude $|\\partial_s \\log \\tilde q_z|$")
    ax_f.set_title("(A2) Part A: Prior vs. Likelihood $s$-Force")
    ax_f.legend(loc="upper left", fontsize=7.2)
    ax_f.grid(True, which="both", ls=":", alpha=0.4)

    # --- Middle 2x2 panels (gs[0:2, 1:3]): Part B V(z_t) vs t over (b_v in {0.04, 0.004}) x (N in {4, 64}) ---
    df_main = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]
    for r_i, b_v in enumerate((0.04, 0.004)):
        for c_i, N in enumerate((4, 64)):
            ax = fig.add_subplot(gs[r_i, c_i + 1])
            sub = df_main[(np.isclose(df_main["b_v"], b_v)) & (df_main["N"] == N)]
            for method, st in method_styles.items():
                m_sub = sub[(sub["method"] == method) & (~sub["failed"])]
                if m_sub.empty:
                    continue
                grp = m_sub.groupby("checkpoint")["V"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp.columns = ["med", "q25", "q75"]
                ckpts = grp.index.values
                ax.plot(ckpts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.6, ms=4.5, label=st["label"])
                ax.fill_between(ckpts, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1250, 2500, 5000, 10000, 20000])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"]))
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"Part B: $b_v = {b_v}$, $N = {N}$")
            if r_i == 1:
                ax.set_xlabel("Outer iterations $t$")
            if c_i == 0:
                ax.set_ylabel("$V(z_t) = D_L(z_t, z^\\star)$")
            ax.grid(True, which="both", ls=":", alpha=0.4)
            if r_i == 0 and c_i == 1:
                ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    # --- Top-right (gs[0, 3]): Needle mass recovery at t = 20,000 across (b_v, N) ---
    ax_nm = fig.add_subplot(gs[0, 3])
    sub_final = df_main[df_main["checkpoint"] == 20000]
    cell_labels = ["0.04\nN=4", "0.04\nN=64", "0.004\nN=4", "0.004\nN=64"]
    cell_pairs = [(0.04, 4), (0.04, 64), (0.004, 4), (0.004, 64)]
    x_pos = np.arange(len(cell_pairs))
    width = 0.11
    for m_i, (method, st) in enumerate(method_styles.items()):
        means, sds, xs = [], [], []
        for idx_c, (bv_c, n_c) in enumerate(cell_pairs):
            ms = sub_final[(np.isclose(sub_final["b_v"], bv_c)) & (sub_final["N"] == n_c) & (sub_final["method"] == method) & (~sub_final["failed"])]
            if not ms.empty:
                means.append(float(ms["needle_mass"].mean()))
                sds.append(float(ms["needle_mass"].std()))
                xs.append(x_pos[idx_c] + (m_i - 3.0) * width)
        if xs:
            ax_nm.bar(xs, means, width=width, yerr=sds, color=st["color"], alpha=0.8, label=st["label"], capsize=2)
    ax_nm.axhline(0.24, color="k", ls="--", lw=1.1, label="True $Q^\\star(\\nu > 0) \\approx 0.24$")
    ax_nm.set_xticks(x_pos)
    ax_nm.set_xticklabels(cell_labels)
    ax_nm.set_ylabel("Needle mode mass $Q(\\nu > 0)$")
    ax_nm.set_title("Part B: Needle Mass at $T = 20,000$")
    ax_nm.grid(True, axis="y", ls=":", alpha=0.4)

    # --- Bottom-right (gs[1, 3]): Stagnation / Max Rejection Streak & Min Variance at b_v=0.004 ---
    ax_st = fig.add_subplot(gs[1, 3])
    sub_004 = df[(df["dataset_seed"] == 0) & (np.isclose(df["b_v"], 0.004)) & (df["checkpoint"] == 20000) & (df["variant"].isin(["main", "near_needle"]))]
    for method, st in method_styles.items():
        ms = sub_004[sub_004["method"] == method]
        if not ms.empty:
            ax_st.scatter(
                ms["min_acc_v"],
                ms["max_rej_streak"] + 1,
                c=st["color"],
                marker=st["marker"],
                s=30,
                alpha=0.75,
                label=st["label"],
            )
    ax_st.set_xscale("log")
    ax_st.set_yscale("log")
    ax_st.set_xlabel("Minimum visited variance $\\min_{t,j} v_t^{(j)}$")
    ax_st.set_ylabel("Max rejection streak + 1")
    ax_st.set_title("Stagnation vs. Minimum Variance ($b_v=0.004$)")
    ax_st.grid(True, which="both", ls=":", alpha=0.4)

    fig.savefig(FIGURES_DIR / "fig3_exp3.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig3_exp3.png", bbox_inches="tight")
    plt.close(fig)

    # --- Standalone h-sweep figure (b_v = 0.004, N = 64) ---
    if not df_hsweep.empty:
        fig_h, (ax_hv, ax_hf) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        sub_h_final = df_hsweep[df_hsweep["checkpoint"] == 20000]
        for method, st in [("EFP-ULA", method_styles["EFP-ULA"]), ("WGF", method_styles["WGF"])]:
            m_all = sub_h_final[sub_h_final["method"] == method]
            m_ok = m_all[~m_all["failed"]]
            if not m_ok.empty:
                grp = m_ok.groupby("h")["V"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp.columns = ["med", "q25", "q75"]
                ax_hv.plot(grp.index.values, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label=method)
                ax_hv.fill_between(grp.index.values, grp["q25"], grp["q75"], color=st["color"], alpha=0.15)
            fail_rate = m_all.groupby("h")["failed"].mean()
            ax_hf.plot(fail_rate.index.values, fail_rate.values, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.8, label=method)

        ax_hv.set_xscale("log", base=2)
        ax_hv.set_yscale("log")
        ax_hv.set_xlabel("ULA step size $h$")
        ax_hv.set_ylabel("Final $V(z_T)$ at $T = 20,000$")
        ax_hv.set_title("Exp. 3 ($b_v = 0.004, N = 64$): $V(z_T)$ vs Step Size $h$")
        ax_hv.legend()
        ax_hv.grid(True, which="both", ls=":", alpha=0.4)

        ax_hf.set_xscale("log", base=2)
        ax_hf.set_ylim(-0.05, 1.05)
        ax_hf.set_xlabel("ULA step size $h$")
        ax_hf.set_ylabel("Fraction of diverged seeds")
        ax_hf.set_title("Exp. 3 ($b_v = 0.004, N = 64$): Divergence Rate vs $h$")
        ax_hf.legend()
        ax_hf.grid(True, which="both", ls=":", alpha=0.4)

        fig_h.tight_layout()
        fig_h.savefig(FIGURES_DIR / "fig3_h_sweep.pdf", bbox_inches="tight")
        fig_h.savefig(FIGURES_DIR / "fig3_h_sweep.png", bbox_inches="tight")
        plt.close(fig_h)


def write_exp3_summary(df: pd.DataFrame, df_hsweep: pd.DataFrame) -> None:
    """Write results/exp3_summary.md with Reference Table, Table 3, near-needle start, jump & stall diagnostics, robustness seeds, and Table 3' (mean ± sd across 10 evaluation seeds)."""
    lines = ["# Experiment 3 — Summary Tables and Diagnostics (`mean ± sd` across 10 evaluation seeds)\n"]

    lines.append("## 1. 2-D Reference Fixed-Point Solutions (`data/ref_exp3_bv{0.04,0.004}_seed{0,1,2}.npz`, $\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 4$)\n")
    lines.append("| $b_v$ | Dataset Seed | $\\|F(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(\\nu < 0)$ | Needle Mass $Q^\\star(\\nu > 0)$ | Floor Mass | $\\mathrm{NLL}(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |")
    lines.append("|---:|---:|---|---|---|---|---|---|---|---|---|---|")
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

    lines.append("\n## 2. Table 3 (Main Text): Final Stage ($t = 20,000$, Dataset Seed 0, Prior Start, `mean ± sd` across 10 seeds)\n")
    lines.append("| $b_v$ | $N$ | Method | Evals | Wall (s) | Fails | $V(z)$ (`mean ± sd`) | $W_1(\\nu)$ (`mean ± sd`) | $W_1(s)$ (`mean ± sd`) | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ (`mean ± sd`) | Needle Mass $Q(\\nu>0)$ (`mean ± sd`) | Floor Mass | Max Rej Streak | Stall Frac. ($>100$) (`mean ± sd`) | Jump Acc. Rate | Jump Basin-Cross Frac. |")
    lines.append("|---:|---:|---|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---|")

    df_m20 = df[(df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["checkpoint"] == 20000)]
    for b_v in (0.04, 0.004):
        for N in (4, 64):
            sub_cell = df_m20[(np.isclose(df_m20["b_v"], b_v)) & (df_m20["N"] == N)]
            for method in ["EFP", "EFP-local", "EFP-PoisGibbs", "EFP-ULA", "WGF", "McLatchie2026"]:
                sub = sub_cell[sub_cell["method"] == method]
                if sub.empty:
                    continue
                n_fail = int(sub["failed"].sum())
                ok = sub[~sub["failed"]]
                if not ok.empty:
                    evals = int(ok["evals"].mean())
                    wall = float(ok["wall_s_run"].mean())
                    v_str = f"`{ok['V'].mean():.3e} ± {ok['V'].std(ddof=1):.2e}`"
                    w1_nu = f"`{ok['w1_nu'].mean():.4f} ± {ok['w1_nu'].std(ddof=1):.4f}`"
                    w1_s = f"`{ok['w1_s'].mean():.4f} ± {ok['w1_s'].std(ddof=1):.4f}`"
                    nll_str = f"`{ok['nll_diff'].mean():+.4f} ± {ok['nll_diff'].std(ddof=1):.4f}`"
                    nm_str = f"`{ok['needle_mass'].mean():.4f} ± {ok['needle_mass'].std(ddof=1):.4f}`"
                    fm_str = f"`{ok['var_floor_mass'].mean():.2e}`"
                    strk = int(sub["max_rej_streak"].max())
                    sf_str = f"`{ok['stall_frac_gt100'].mean():.4f} ± {ok['stall_frac_gt100'].std(ddof=1):.4f}`"
                    if method == "EFP":
                        ja_str = f"`{ok['jump_accept_rate'].mean():.4f} ± {ok['jump_accept_rate'].std(ddof=1):.4f}`"
                        jc_str = f"`{ok['jump_basin_cross_frac'].mean():.4f} ± {ok['jump_basin_cross_frac'].std(ddof=1):.4f}`"
                    else:
                        ja_str = "—"
                        jc_str = "—"
                else:
                    evals = int(sub["evals"].mean())
                    wall = float(sub["wall_s_run"].mean())
                    v_str = w1_nu = w1_s = nll_str = nm_str = fm_str = sf_str = ja_str = jc_str = "FAILED"
                    strk = int(sub["max_rej_streak"].max())
                lines.append(
                    f"| {b_v} | {N} | {method} | `{evals}` | `{wall:.3f}` | {n_fail}/10 | "
                    f"{v_str} | {w1_nu} | {w1_s} | {nll_str} | {nm_str} | {fm_str} | `{strk}` | {sf_str} | {ja_str} | {jc_str} |"
                )

    lines.append("\n## 3. Near-Needle Initialization ($b_v = 0.004, N = 4$, Dataset Seed 0, $t = 20,000$, `mean ± sd` across 10 seeds)\n")
    lines.append("| Method | Fails | $V(z)$ (`mean ± sd`) | $W_1(\\nu)$ (`mean ± sd`) | $W_1(s)$ (`mean ± sd`) | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ (`mean ± sd`) | Needle Mass (`mean ± sd`) | Min Visited $v$ | Max Rej Streak | Stall Frac. ($>100$) (`mean ± sd`) | Jump Acc. Rate | Jump Basin-Cross Frac. |")
    lines.append("|---|---:|---|---|---|---|---|---|---:|---|---|---|")
    df_nn = df[(df["dataset_seed"] == 0) & (df["variant"] == "near_needle") & (df["checkpoint"] == 20000)]
    for method in ["EFP", "EFP-ULA", "WGF", "McLatchie2026"]:
        sub = df_nn[df_nn["method"] == method]
        if sub.empty:
            continue
        n_fail = int(sub["failed"].sum())
        ok = sub[~sub["failed"]]
        if not ok.empty:
            if method == "EFP":
                ja_str = f"`{ok['jump_accept_rate'].mean():.4f} ± {ok['jump_accept_rate'].std(ddof=1):.4f}`"
                jc_str = f"`{ok['jump_basin_cross_frac'].mean():.4f} ± {ok['jump_basin_cross_frac'].std(ddof=1):.4f}`"
            else:
                ja_str = "—"
                jc_str = "—"
            lines.append(
                f"| {method} | {n_fail}/10 | `{ok['V'].mean():.3e} ± {ok['V'].std(ddof=1):.2e}` | "
                f"`{ok['w1_nu'].mean():.4f} ± {ok['w1_nu'].std(ddof=1):.4f}` | `{ok['w1_s'].mean():.4f} ± {ok['w1_s'].std(ddof=1):.4f}` | "
                f"`{ok['nll_diff'].mean():+.4f} ± {ok['nll_diff'].std(ddof=1):.4f}` | `{ok['needle_mass'].mean():.4f} ± {ok['needle_mass'].std(ddof=1):.4f}` | "
                f"`{ok['min_acc_v'].min():.2e}` | `{int(sub['max_rej_streak'].max())}` | "
                f"`{ok['stall_frac_gt100'].mean():.4f} ± {ok['stall_frac_gt100'].std(ddof=1):.4f}` | {ja_str} | {jc_str} |"
            )
        else:
            lines.append(f"| {method} | {n_fail}/10 | FAILED | — | — | — | — | `{sub['min_acc_v'].min():.2e}` | `{int(sub['max_rej_streak'].max())}` | — | — | — |")

    lines.append("\n## 4. EFP Jump & Stall Diagnostics Across All Checkpoints (`dataset_seed = 0`, `mean ± sd` across 10 seeds)\n")
    lines.append("| $b_v$ | Variant | $N$ | Checkpoint $t$ | `tilt_mass_A` $Q_{z_t}(\\nu<0)$ | `bank_frac_A` $\\hat{w}_t(\\nu<0)$ | Gap $\\bar{G}(z_t)$ | Stall Frac. ($>100$) | Max Rej Streak | Jump Acc. Rate | Jump Basin-Cross Frac. ($\\nu<0 \\leftrightarrow \\nu>0$) |")
    lines.append("|---:|---|---:|---:|---|---|---|---|---:|---|---|")
    efp_all = df[(df["dataset_seed"] == 0) & (df["method"].isin(["EFP", "EFP-local"])) & (~df["failed"])]
    for (b_v, method, variant, N), grp in efp_all.groupby(["b_v", "method", "variant", "N"]):
        for ckpt, c_df in grp.groupby("checkpoint"):
            ja_str = f"`{c_df['jump_accept_rate'].mean():.4f} ± {c_df['jump_accept_rate'].std(ddof=1):.4f}`" if method == "EFP" else "—"
            jc_str = f"`{c_df['jump_basin_cross_frac'].mean():.4f} ± {c_df['jump_basin_cross_frac'].std(ddof=1):.4f}`" if method == "EFP" else "—"
            lines.append(
                f"| {b_v} | `{method}` (`{variant}`) | {int(N)} | {int(ckpt)} | "
                f"`{c_df['tilt_mass_A'].mean():.4f} ± {c_df['tilt_mass_A'].std(ddof=1):.4f}` | "
                f"`{c_df['bank_frac_A'].mean():.4f} ± {c_df['bank_frac_A'].std(ddof=1):.4f}` | "
                f"`{c_df['G_bar'].mean():.3e} ± {c_df['G_bar'].std(ddof=1):.2e}` | "
                f"`{c_df['stall_frac_gt100'].mean():.4f} ± {c_df['stall_frac_gt100'].std(ddof=1):.4f}` | "
                f"`{int(c_df['max_rej_streak'].max())}` | "
                f"{ja_str} | "
                f"{jc_str} |"
            )

    lines.append("\n## 5. Robustness Across Dataset Seeds 0, 1, 2 (All 16 Main Cells, $t = 20,000$, `mean ± sd` across 10 seeds)\n")
    lines.append("| Dataset Seed | $b_v$ | $N$ | Method | Fails | $V(z)$ (`mean ± sd`) | $W_1$ max (`mean ± sd`) | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ (`mean ± sd`) | Needle Mass (`mean ± sd`) | Stall Frac. ($>100$) | Jump Acc. Rate | Jump Basin-Cross Frac. |")
    lines.append("|---:|---:|---:|---|---:|---|---|---|---|---|---|---|")
    df_rob = df[(df["variant"] == "main") & (df["checkpoint"] == 20000) & (df["method"].isin(["EFP", "EFP-ULA", "WGF", "McLatchie2026"]))]
    for (dseed, b_v, N, method), grp in df_rob.groupby(["dataset_seed", "b_v", "N", "method"]):
        n_fail = int(grp["failed"].sum())
        ok = grp[~grp["failed"]]
        if not ok.empty:
            if method == "EFP":
                ja_str = f"`{ok['jump_accept_rate'].mean():.4f} ± {ok['jump_accept_rate'].std(ddof=1):.4f}`"
                jc_str = f"`{ok['jump_basin_cross_frac'].mean():.4f} ± {ok['jump_basin_cross_frac'].std(ddof=1):.4f}`"
            else:
                ja_str = "—"
                jc_str = "—"
            lines.append(
                f"| {dseed} | {b_v} | {N} | {method} | {n_fail}/10 | "
                f"`{ok['V'].mean():.3e} ± {ok['V'].std(ddof=1):.2e}` | `{ok['w1'].mean():.4f} ± {ok['w1'].std(ddof=1):.4f}` | "
                f"`{ok['nll_diff'].mean():+.4f} ± {ok['nll_diff'].std(ddof=1):.4f}` | `{ok['needle_mass'].mean():.4f} ± {ok['needle_mass'].std(ddof=1):.4f}` | "
                f"`{ok['stall_frac_gt100'].mean():.4f} ± {ok['stall_frac_gt100'].std(ddof=1):.4f}` | {ja_str} | {jc_str} |"
            )
        else:
            lines.append(f"| {dseed} | {b_v} | {N} | {method} | {n_fail}/10 | FAILED | — | — | — | — | — | — |")

    lines.append("\n## 6. Table 3' (Appendix): All Checkpoints $t \\in \\{1250, 2500, 5000, 10000, 20000\\}$ (Dataset Seed 0, Main, `mean ± sd` across 10 seeds)\n")
    lines.append("| $b_v$ | $N$ | Method | Checkpoint $t$ | Evals | Fails | $V(z)$ (`mean ± sd`) | $W_1$ max (`mean ± sd`) | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ (`mean ± sd`) | Needle Mass (`mean ± sd`) | Floor Mass | Stall Frac. ($>100$) |")
    lines.append("|---:|---:|---|---:|---:|---:|---|---|---|---|---|---|")
    df_main_all = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]
    for b_v in (0.04, 0.004):
        for N in (4, 64):
            for method in ["EFP", "EFP-local", "EFP-PoisGibbs", "EFP-ULA", "WGF", "McLatchie2026"]:
                for ckpt in [1250, 2500, 5000, 10000, 20000]:
                    sub = df_main_all[(np.isclose(df_main_all["b_v"], b_v)) & (df_main_all["N"] == N) & (df_main_all["method"] == method) & (df_main_all["checkpoint"] == ckpt)]
                    if sub.empty:
                        continue
                    n_fail = int(sub["failed"].sum())
                    ok = sub[~sub["failed"]]
                    ev = int(sub["evals"].mean())
                    if not ok.empty:
                        lines.append(
                            f"| {b_v} | {N} | {method} | {ckpt} | `{ev}` | {n_fail}/10 | "
                            f"`{ok['V'].mean():.3e} ± {ok['V'].std(ddof=1):.2e}` | `{ok['w1'].mean():.4f} ± {ok['w1'].std(ddof=1):.4f}` | "
                            f"`{ok['nll_diff'].mean():+.4f} ± {ok['nll_diff'].std(ddof=1):.4f}` | "
                            f"`{ok['needle_mass'].mean():.4f} ± {ok['needle_mass'].std(ddof=1):.4f}` | `{ok['var_floor_mass'].mean():.2e}` | "
                            f"`{ok['stall_frac_gt100'].mean():.4f} ± {ok['stall_frac_gt100'].std(ddof=1):.4f}` |"
                        )
                    else:
                        lines.append(f"| {b_v} | {N} | {method} | {ckpt} | `{ev}` | {n_fail}/10 | FAILED | — | — | — | — | — |")

    with open(RESULTS_DIR / "exp3_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
