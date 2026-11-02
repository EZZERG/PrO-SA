"""Driver script for Experiment 2: d=2 reference verification, ULA step-size tuning,
conjugate Gaussian regression (d in {2, 64}, N in {4, 8, 64}), non-conjugate logistic regression
(d = 64, N in {4, 8} + MwG-with-counts at N=8), robustness dataset seeds 1 & 2,
summary tables, and Figure 2 (PLAN_v2.md §5, HANDOVER.md §5).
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

import jax
import jax.numpy as jnp
import pro_efp.config  # noqa: F401
from pro_efp.exp2 import (
    DEFAULT_CHECKPOINTS,
    EVAL_SEEDS,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    evaluate_exp2_closed_form_rows,
    get_batched_mc2026_runner_exp2,
    get_batched_recursion_runner_exp2,
    make_exp2_model_and_ref,
    prepare_seed_batch_inputs_exp2,
    run_exp2_cell,
    tune_exp2_ula_step,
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
    print(f"[1/5] Using frozen EFP gain offset b = {selected_b}")

    # -----------------------------------------------------------------------
    # 1. Verify d=2 references for dataset seeds 0, 1, 2
    # -----------------------------------------------------------------------
    print("[2/5] Loading and verifying Experiment 2 (d = 2) 2-D references...")
    for dseed in (0, 1, 2):
        _, _, ref = make_exp2_model_and_ref("gaussian", d=2, dataset_seed=dseed)
        assert ref is not None
        print(
            f"  d=2 seed={dseed}: rel_res={float(ref['rel_residual']):.2e}, "
            f"w*(A)={float(ref['w_star_A']):.6f}, NLL*={float(ref['nll_star']):.6f}, "
            f"J*={float(ref['J_star']):.6f}"
        )

    # -----------------------------------------------------------------------
    # 2. Tune ULA step size h on tuning seeds over full T = 20,000 horizon
    # -----------------------------------------------------------------------
    h_tuning_path = RESULTS_DIR / "exp2_tuning_h.json"
    if h_tuning_path.exists():
        with open(h_tuning_path) as f:
            h_tuning = json.load(f)
    else:
        h_tuning = {}

    tuning_specs = []
    # Main Gaussian cells (dataset_seed = 0)
    for d in (2, 64):
        for N in (4, 8, 64):
            tuning_specs.append(("gaussian", d, N, 0))
    # Main Logistic cells (dataset_seed = 0)
    for N in (4, 8):
        tuning_specs.append(("logistic", 64, N, 0))
    # Robustness Gaussian cells (dataset_seeds 1 and 2)
    for dseed in (1, 2):
        for d in (2, 64):
            for N in (4, 8):
                tuning_specs.append(("gaussian", d, N, dseed))

    print("[3/5] Tuning ULA step size h over full T=20,000 horizon...")
    updated_h = False
    for mtype, d, N, dseed in tuning_specs:
        key_h = f"{mtype}_d{d}_dseed{dseed}_N{N}"
        if key_h not in h_tuning:
            t_h0 = time.perf_counter()
            res_h = tune_exp2_ula_step(model_type=mtype, d=d, N=N, dataset_seed=dseed, T=20000)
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
    # 3. Run all Experiment 2 cells (with incremental checkpointing)
    # -----------------------------------------------------------------------
    print("[4/5] Running Experiment 2 cells...")
    csv_path = RESULTS_DIR / "exp2_results.csv"
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        if "kernel" not in df_existing.columns or "max_rej_streak" not in df_existing.columns:
            print("  Backfilling kernel, max_rej_streak, and stall_frac_gt100 on cached Exp 2 rows...")
            streak_lookup = {}
            grouped = df_existing.groupby(["model_type", "d", "N", "method", "variant", "dataset_seed"])
            for (mtype, d_v, N_v, meth, var_v, dseed_v), grp in grouped:
                d_v, N_v, dseed_v = int(d_v), int(N_v), int(dseed_v)
                chunk_sz = 2 if (d_v == 64 and N_v >= 64) else len(EVAL_SEEDS)
                if meth == "EFP":
                    model, _, _ = make_exp2_model_and_ref(mtype, d=d_v, dataset_seed=dseed_v)
                    m_id = 0 if mtype == "gaussian" else 1
                    c_seed = 2000 + 200 * m_id + 100 * (1 if d_v == 64 else 0) + 10 * dseed_v + N_v
                    p_J_v = 0.2 if mtype == "gaussian" else 0.0
                    bfn = get_batched_recursion_runner_exp2(model, N_v, 20000, kernel_type="ghmc_mix", gain_type="efp")
                    for c_start in range(0, len(EVAL_SEEDS), chunk_sz):
                        sub_seeds = EVAL_SEEDS[c_start : c_start + chunk_sz]
                        th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_exp2(
                            c_seed, sub_seeds, N_v, model, init_mode="prior", z0_mode="prior_mc", M0=1024
                        )
                        out = bfn(
                            th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                            jnp.float64(2.0), jnp.float64(selected_b), jnp.float64(1.0),
                            jnp.float64(p_J_v), jnp.float64(0.01), jnp.float64(0.1)
                        )
                        ms_h = np.asarray(out["max_streak_hist"])
                        gt_h = np.asarray(out["gt100_steps_hist"])
                        del out
                        for s_i, r_s in enumerate(sub_seeds):
                            for ck in DEFAULT_CHECKPOINTS:
                                streak_lookup[(mtype, d_v, N_v, meth, var_v, dseed_v, int(r_s), int(ck))] = (
                                    int(ms_h[s_i, ck - 1]),
                                    float(gt_h[s_i, ck - 1]) / float(ck * N_v),
                                )
                elif meth in ("McLatchie2026", "McLatchie2026-MwG") and (mtype == "logistic" or N_v == 4):
                    model, _, _ = make_exp2_model_and_ref(mtype, d=d_v, dataset_seed=dseed_v)
                    m_id = 0 if mtype == "gaussian" else 1
                    c_seed = 2000 + 200 * m_id + 100 * (1 if d_v == 64 else 0) + 10 * dseed_v + N_v
                    st = "mwg" if meth == "McLatchie2026-MwG" else "hmc"
                    al = int(round(N_v * model.lam / float(model.n)))
                    bmc = get_batched_mc2026_runner_exp2(model, N_v, 20000, sampler_type=st, alpha=al)
                    for c_start in range(0, len(EVAL_SEEDS), chunk_sz):
                        sub_seeds = EVAL_SEEDS[c_start : c_start + chunk_sz]
                        th_b, _, _, kl_b, _ = prepare_seed_batch_inputs_exp2(
                            c_seed, sub_seeds, N_v, model, init_mode="prior", z0_mode="bank", M0=1024
                        )
                        out = bmc(th_b, kl_b)
                        ms_h = np.asarray(out["max_streak_hist"])
                        gt_h = np.asarray(out["gt100_steps_hist"])
                        del out
                        for s_i, r_s in enumerate(sub_seeds):
                            for ck in DEFAULT_CHECKPOINTS:
                                streak_lookup[(mtype, d_v, N_v, meth, var_v, dseed_v, int(r_s), int(ck))] = (
                                    int(ms_h[s_i, ck - 1]),
                                    float(gt_h[s_i, ck - 1]) / float(ck * N_v),
                                )
            new_records = []
            for rec in df_existing.to_dict("records"):
                mtype = str(rec["model_type"])
                meth = str(rec["method"])
                N_v = int(rec["N"])
                if meth == "EFP":
                    rec["kernel"] = "ghmc_jump" if mtype == "gaussian" else "ghmc"
                elif meth in ("EFP-ULA", "WGF"):
                    rec["kernel"] = "ula"
                elif meth == "McLatchie2026":
                    rec["kernel"] = "hmc" if (mtype == "logistic" or N_v == 4) else "blocked_gibbs"
                elif meth == "McLatchie2026-MwG":
                    rec["kernel"] = "mwg_counts"
                else:
                    rec["kernel"] = str(rec.get("sampler", ""))
                k_lk = (mtype, int(rec["d"]), N_v, meth, str(rec["variant"]), int(rec["dataset_seed"]), int(rec["seed"]), int(rec["checkpoint"]))
                if k_lk in streak_lookup:
                    rec["max_rej_streak"], rec["stall_frac_gt100"] = streak_lookup[k_lk]
                else:
                    rec["max_rej_streak"] = 0
                    rec["stall_frac_gt100"] = 0.0
                new_records.append(rec)
            df_existing = pd.DataFrame(new_records)
            df_existing.to_csv(csv_path, index=False)

        all_rows = df_existing.to_dict("records")
        done_keys = set(
            zip(
                df_existing["model_type"],
                df_existing["d"],
                df_existing["N"],
                df_existing["method"],
                df_existing["variant"],
                df_existing["dataset_seed"],
            )
        )
        print(f"  Resuming with {len(done_keys)} completed cells ({len(all_rows)} rows) from {csv_path}")
    else:
        all_rows = []
        done_keys = set()

    def _run_or_skip(mtype: str, d_val: int, method_val: str, N_val: int, var_val: str, dseed_val: int, h_v: float, save_snap: bool = True):
        cell_k = (mtype, int(d_val), int(N_val), method_val, var_val, int(dseed_val))
        if cell_k in done_keys:
            print(f"  [cached] {mtype:8s} d={d_val:2d} N={N_val:2d} {method_val:23s} (seed={dseed_val})")
            return
        t_c = time.perf_counter()
        rows = run_exp2_cell(
            model_type=mtype,
            d=d_val,
            method=method_val,
            N=N_val,
            variant=var_val,
            dataset_seed=dseed_val,
            run_seeds=EVAL_SEEDS,
            T=20000,
            checkpoints=DEFAULT_CHECKPOINTS,
            gain_b=selected_b,
            ula_h=h_v,
            save_snapshots=save_snap,
        )
        all_rows.extend(rows)
        done_keys.add(cell_k)
        pd.DataFrame(all_rows).to_csv(csv_path, index=False)
        f_rows = [r for r in rows if r["checkpoint"] == 20000 and not r["failed"]]
        n_fail = sum(1 for r in rows if r["checkpoint"] == 20000 and r["failed"])
        mean_nll = float(np.mean([r["nll"] for r in f_rows])) if f_rows else float("nan")
        if d_val == 2:
            mean_V = float(np.mean([r["V"] for r in f_rows])) if f_rows else float("nan")
            mean_dnll = float(np.mean([r["nll_diff"] for r in f_rows])) if f_rows else float("nan")
            print(
                f"  [{var_val} {mtype} s={dseed_val}] d={d_val:2d} N={N_val:2d} {method_val:23s}: "
                f"V={mean_V:.3e}, NLL={mean_nll:.4f} (dNLL={mean_dnll:+.4f}), "
                f"fails={n_fail}/10 ({time.perf_counter() - t_c:.2f}s)"
            )
        else:
            mean_gap = float(np.mean([r["gap_plugin"] for r in f_rows])) if f_rows else float("nan")
            print(
                f"  [{var_val} {mtype} s={dseed_val}] d={d_val:2d} N={N_val:2d} {method_val:23s}: "
                f"NLL={mean_nll:.4f}, gap={mean_gap:.4e}, "
                f"fails={n_fail}/10 ({time.perf_counter() - t_c:.2f}s)"
            )

    # 3a. Main Conjugate Gaussian Regression (dataset_seed = 0, d in {2, 64}, N in {4, 8, 64})
    for d in (2, 64):
        for N in (4, 8, 64):
            h_val = float(h_tuning[f"gaussian_d{d}_dseed0_N{N}"]["selected_h"])
            methods_here = ["EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026"]
            if N == 4:
                methods_here.append("McLatchie2026-HMC-MEADS")
            for method in methods_here:
                _run_or_skip("gaussian", d, method, N, "main", 0, h_val, save_snap=True)
        # Closed-form predictive rows at d in {2, 64}
        for cf_row in evaluate_exp2_closed_form_rows(d=d, dataset_seed=0):
            cf_k = ("gaussian", int(d), 0, cf_row["method"], "closed_form", 0)
            if cf_k not in done_keys:
                all_rows.append(cf_row)
                done_keys.add(cf_k)

    # 3b. Non-Conjugate Logistic Regression (dataset_seed = 0, d = 64, N in {4, 8} + MwG at N=8 + MEADS)
    for N in (4, 8):
        h_val = float(h_tuning[f"logistic_d64_dseed0_N{N}"]["selected_h"])
        methods_here = ["EFP", "EFP-MEADS", "EFP-ULA", "WGF", "McLatchie2026", "McLatchie2026-HMC-MEADS"]
        if N == 8:
            methods_here.append("McLatchie2026-MwG")
        for method in methods_here:
            _run_or_skip("logistic", 64, method, N, "main", 0, h_val, save_snap=True)

    # 3c. Robustness Cells (dataset_seed in {1, 2}, Gaussian d in {2, 64}, N in {4, 8})
    for dseed in (1, 2):
        print(f"  Running robustness dataset seed {dseed} (Gaussian d in {{2, 64}}, N in {{4, 8}})...")
        for d in (2, 64):
            for N in (4, 8):
                h_val = float(h_tuning[f"gaussian_d{d}_dseed{dseed}_N{N}"]["selected_h"])
                methods_rob = ["EFP", "EFP-ULA", "WGF", "McLatchie2026"]
                if d == 2:
                    methods_rob.insert(1, "EFP-MEADS")
                for method in methods_rob:
                    _run_or_skip("gaussian", d, method, N, "main", dseed, h_val, save_snap=True)
            for cf_row in evaluate_exp2_closed_form_rows(d=d, dataset_seed=dseed):
                cf_k = ("gaussian", int(d), 0, cf_row["method"], "closed_form", int(dseed))
                if cf_k not in done_keys:
                    all_rows.append(cf_row)
                    done_keys.add(cf_k)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(csv_path, index=False)
    print(f"  -> Saved {len(df_all)} rows to results/exp2_results.csv")

    # -----------------------------------------------------------------------
    # 4. Generate Figure 2 and summary markdown
    # -----------------------------------------------------------------------
    print("[5/5] Generating Experiment 2 Figure 2 and summary tables...")
    generate_exp2_figure(df_all)
    write_exp2_summary(df_all, h_tuning)
    print(f"Experiment 2 complete in {time.perf_counter() - t_start:.1f}s.")


def generate_exp2_figure(df: pd.DataFrame) -> None:
    """Create Figure 2 (PLAN_v2.md §5):
    NLL vs iterations over (d, N) cells for the four methods; the logistic cell as a separate
    column; d = 2 inset with V(z_t).
    """
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.8,
            "figure.dpi": 150,
        }
    )
    method_styles = {
        "EFP": {"color": "#1f77b4", "marker": "o", "ls": "-", "label": "EFP (GHMC)"},
        "EFP-MEADS": {"color": "#17becf", "marker": "v", "ls": "-", "label": "EFP-MEADS (GHMC)"},
        "EFP-ULA": {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "EFP-ULA"},
        "WGF": {"color": "#ff7f0e", "marker": "^", "ls": "-.", "label": "WGF"},
        "McLatchie2026": {"color": "#d62728", "marker": "d", "ls": ":", "label": "McLatchie 2026"},
        "McLatchie2026-HMC-MEADS": {"color": "#8c564b", "marker": "X", "ls": ":", "label": "McLatchie 2026 (HMC-MEADS)"},
        "McLatchie2026-MwG": {"color": "#9467bd", "marker": "P", "ls": "-", "label": "McLatchie 2026 (MwG)"},
    }

    df_main = df[(df["dataset_seed"] == 0) & (df["variant"] == "main")]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.2), sharex=True)
    fig.subplots_adjust(hspace=0.32, wspace=0.28)

    N_rows = (4, 8, 64)
    for r_i, N in enumerate(N_rows):
        # --- Column 0: Gaussian d = 2 (NLL - NLL* vs t, with inset V(z_t)) ---
        ax0 = axes[r_i, 0]
        sub_d2 = df_main[(df_main["model_type"] == "gaussian") & (df_main["d"] == 2) & (df_main["N"] == N)]
        nll_ref_d2 = float(sub_d2["nll_ref"].dropna().iloc[0]) if not sub_d2.empty else 0.0
        ax0.axhline(nll_ref_d2, color="k", ls=":", lw=1.2, alpha=0.7, label="$Q^\\star$ reference" if r_i == 0 else None)

        for method, st in method_styles.items():
            m_sub = sub_d2[(sub_d2["method"] == method) & (~sub_d2["failed"])]
            if m_sub.empty:
                continue
            grp = m_sub.groupby("checkpoint")["nll"].agg(
                ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
            )
            grp.columns = ["med", "q25", "q75"]
            ts = grp.index.values
            ax0.plot(ts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.7, ms=4.5, label=st["label"])
            ax0.fill_between(ts, grp["q25"], grp["q75"], color=st["color"], alpha=0.14)

        ax0.set_xscale("log")
        ax0.set_title(f"Gaussian $d=2, N={N}$ ($\\alpha={N/8:g}$)")
        ax0.set_ylabel("Held-out test NLL")
        ax0.grid(True, which="both", ls=":", alpha=0.4)

        # Inset for V(z_t) at d = 2
        ins = ax0.inset_axes([0.52, 0.48, 0.44, 0.45])
        for method, st in method_styles.items():
            m_sub = sub_d2[(sub_d2["method"] == method) & (~sub_d2["failed"])]
            if m_sub.empty:
                continue
            grp_v = m_sub.groupby("checkpoint")["V"].median()
            ins.plot(grp_v.index.values, grp_v.values, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.2, ms=3.0)
        ins.set_xscale("log")
        ins.set_yscale("log")
        ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ins.set_xticks([2000, 20000])
        ins.set_xticklabels(["$2\\!\\times\\!10^3$", "$2\\!\\times\\!10^4$"])
        ins.set_title("$V(z_t)$", fontsize=7.5, pad=2)
        ins.tick_params(labelsize=6.5)
        ins.grid(True, which="both", ls=":", alpha=0.3)

        # --- Column 1: Gaussian d = 64 (Held-out test NLL vs t) ---
        ax1 = axes[r_i, 1]
        sub_d64 = df_main[(df_main["model_type"] == "gaussian") & (df_main["d"] == 64) & (df_main["N"] == N)]
        for method, st in method_styles.items():
            m_sub = sub_d64[(sub_d64["method"] == method) & (~sub_d64["failed"])]
            if m_sub.empty:
                continue
            grp = m_sub.groupby("checkpoint")["nll"].agg(
                ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
            )
            grp.columns = ["med", "q25", "q75"]
            ts = grp.index.values
            ax1.plot(ts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.7, ms=4.5, label=st["label"])
            ax1.fill_between(ts, grp["q25"], grp["q75"], color=st["color"], alpha=0.14)

        ax1.set_xscale("log")
        ax1.set_title(f"Gaussian $d=64, N={N}$ ($\\alpha={N/8:g}$)")
        ax1.set_ylabel("Held-out test NLL")
        ax1.grid(True, which="both", ls=":", alpha=0.4)

        # --- Column 2: Logistic d = 64 for N=4 (row 0), N=8 (row 1), and Final-Stage Gap Summary (row 2) ---
        ax2 = axes[r_i, 2]
        if N in (4, 8):
            sub_log = df_main[(df_main["model_type"] == "logistic") & (df_main["d"] == 64) & (df_main["N"] == N)]
            for method, st in method_styles.items():
                m_sub = sub_log[(sub_log["method"] == method) & (~sub_log["failed"])]
                if m_sub.empty:
                    continue
                grp = m_sub.groupby("checkpoint")["nll"].agg(
                    ["median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)]
                )
                grp.columns = ["med", "q25", "q75"]
                ts = grp.index.values
                ax2.plot(ts, grp["med"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.7, ms=4.5, label=st["label"])
                ax2.fill_between(ts, grp["q25"], grp["q75"], color=st["color"], alpha=0.14)
            ax2.set_xscale("log")
            ax2.set_title(f"Logistic $d=64, N={N}$ ($\\alpha={N/8:g}$, non-conjugate)")
            ax2.set_ylabel("Held-out test NLL")
            ax2.grid(True, which="both", ls=":", alpha=0.4)
            if r_i == 1:
                ax2.legend(loc="upper right", fontsize=7.5)
        else:
            # Row 2, Col 2: Estimated plug-in gap hat_G_bar(z) vs checkpoints at d=64 (Gaussian & Logistic EFP/EFP-ULA)
            for (mtype, N_g, ls_g, lbl_prefix) in [
                ("gaussian", 4, "-", "Gauss $N=4$"),
                ("gaussian", 64, "--", "Gauss $N=64$"),
                ("logistic", 8, ":", "Logist $N=8$"),
            ]:
                sub_g = df_main[
                    (df_main["model_type"] == mtype)
                    & (df_main["d"] == 64)
                    & (df_main["N"] == N_g)
                    & (df_main["method"] == "EFP")
                    & (~df_main["failed"])
                ]
                if not sub_g.empty:
                    grp_g = sub_g.groupby("checkpoint")["gap_plugin"].median()
                    ax2.plot(
                        grp_g.index.values,
                        grp_g.values,
                        marker="o",
                        ls=ls_g,
                        lw=1.7,
                        ms=4.5,
                        label=f"EFP $\\hat{{\\bar G}}(z_t)$ ({lbl_prefix})",
                    )
            ax2.set_xscale("log")
            ax2.set_yscale("log")
            ax2.set_title("$d=64$ Certificate $\\hat{\\bar G}(z_t)$ Decay (EFP)")
            ax2.set_ylabel("Estimated plug-in gap $\\hat{\\bar G}(z_t)$")
            ax2.legend(loc="upper right", fontsize=7.5)
            ax2.grid(True, which="both", ls=":", alpha=0.4)

    for c_i in range(3):
        axes[2, c_i].set_xlabel("Outer iterations $t$")
    axes[0, 1].legend(loc="upper right", fontsize=7.5)

    fig.suptitle(
        "Experiment 2: Coupled Gaussian ($d \\in \\{2, 64\\}$) and Non-Conjugate Logistic ($d=64$) Regression",
        fontsize=12,
        y=0.99,
    )
    fig.savefig(FIGURES_DIR / "fig2_exp2.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig2_exp2.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def write_exp2_summary(df: pd.DataFrame, h_tuning: Dict[str, Any]) -> None:
    """Write comprehensive Experiment 2 markdown tables to results/exp2_summary.md (mean ± sd across 10 evaluation seeds)."""
    lines = [
        "# Experiment 2 Summary: Dimension and Cost in Coupled Regression (`mean ± sd` across 10 evaluation seeds)",
        "",
        "## 1. $d=2$ Exact Quadrature References (`data/ref_exp2_d2_seed{0,1,2}.npz`, $\\varepsilon = 0$, $\\lambda = \\sqrt{n} = 8$)",
        "",
        "| Dataset Seed | $\\|F(z^\\star)\\|_\\infty / \\|z^\\star\\|_\\infty$ | $w^\\star(A)$ | $\\mathrm{NLL}(Q^\\star)$ | $J(Q^\\star)$ | $\\lambda \\rho^\\star$ | Grid-Doubling $\\Delta z^\\star_{\\mathrm{rel}}$ | Grid-Doubling $\\Delta w^\\star(A)$ | Domain-Widening $\\Delta z^\\star_{\\mathrm{rel}}$ | Domain-Widening $\\Delta w^\\star(A)$ |",
        "|---|---|---|---|---|---|---|---|---|---|",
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

    lines.extend(
        [
            "",
            "## 2. Table 2A — Conjugate Gaussian Regression at $d = 2$ (Final Stage $t = 20{,}000$, Dataset Seed 0, `mean ± sd` across 10 seeds)",
            "",
            "| $N$ ($\\alpha$) | Method | Sampler | $V(z)$ (`mean ± sd`) | $W_1$ max ($u_1, u_2$) (`mean ± sd`) | Mode Weight $\\hat w(A)$ (`|\\hat w - w^\\star|`) | $\\mathrm{NLL} - \\mathrm{NLL}(Q^\\star)$ (`mean ± sd`) | $\\bar G(z)$ (`mean ± sd`) | Jump Acc. Rate | Jump Basin-Cross Frac. | Full-Data Evals | Wall (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    df_d2 = df[
        (df["dataset_seed"] == 0)
        & (df["variant"] == "main")
        & (df["model_type"] == "gaussian")
        & (df["d"] == 2)
        & (df["checkpoint"] == 20000)
    ]
    for N in (4, 8, 64):
        for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
            sub = df_d2[(df_d2["N"] == N) & (df_d2["method"] == method) & (~df_d2["failed"])]
            if sub.empty:
                continue
            sampler = str(sub["sampler"].iloc[0])
            v_m, v_sd = float(sub["V"].mean()), float(sub["V"].std(ddof=1))
            w1_m, w1_sd = float(sub["w1"].mean()), float(sub["w1"].std(ddof=1))
            w1_u1 = float(sub["w1_u1"].mean())
            w1_u2 = float(sub["w1_u2"].mean())
            wA_col = "tilt_mass_A" if method in ("EFP", "EFP-ULA") else "bank_frac_A"
            wA_m, wA_sd = float(sub[wA_col].mean()), float(sub[wA_col].std(ddof=1))
            wA_err, wA_err_sd = float(sub["mode_weight_err"].mean()), float(sub["mode_weight_err"].std(ddof=1))
            dnll_m = float(sub["nll_diff"].mean())
            dnll_sd = float(sub["nll_diff"].std(ddof=1))
            gbar_m, gbar_sd = float(sub["G_bar"].mean()), float(sub["G_bar"].std(ddof=1))
            if method == "EFP":
                ja_str = f"`{float(sub['jump_accept_rate'].mean()):.4f} ± {float(sub['jump_accept_rate'].std(ddof=1)):.4f}`"
                jc_str = f"`{float(sub['jump_basin_cross_frac'].mean()):.4f} ± {float(sub['jump_basin_cross_frac'].std(ddof=1)):.4f}`"
            else:
                ja_str = "—"
                jc_str = "—"
            evals_m = int(round(sub["full_data_evals"].mean()))
            wall_m = float(sub["wall_clock_s"].mean())
            lines.append(
                f"| {N} ({N/8:g}) | {method} | `{sampler}` | `{v_m:.3e} ± {v_sd:.2e}` | "
                f"`{w1_m:.4f} ± {w1_sd:.4f}` (`{w1_u1:.4f}`, `{w1_u2:.4f}`) | `{wA_m:.4f} ± {wA_sd:.4f}` (`{wA_err:.4f} ± {wA_err_sd:.4f}`) | "
                f"`{dnll_m:+.4f} ± {dnll_sd:.4f}` | `{gbar_m:.3e} ± {gbar_sd:.2e}` | {ja_str} | {jc_str} | `{evals_m:,}` | `{wall_m:.2f}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Table 2B — Conjugate Gaussian and Non-Conjugate Logistic Regression at $d = 64$ ($t = 20{,}000$, Dataset Seed 0, `mean ± sd` across 10 seeds, $M = 2^{16}$ eval draws)",
            "",
            "| Model | $N$ ($\\alpha$) | Method | Sampler | Test NLL (`mean ± sd`) | Paired $\\Delta\\mathrm{NLL}$ vs. EFP (`mean ± sd`) | Plug-in Gap $\\hat{\\bar G}(z)$ (`mean ± sd`) [mean chain s.e.] | Product Gap $\\hat{\\bar G}_{\\mathrm{prod}}(z)$ (`mean ± sd`) | Mode $\\hat w(A)$ (`mean ± sd`) | Jump Acc. Rate | Jump Basin-Cross Frac. | Method Evals | Wall (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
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
            ].set_index("seed")
            methods_here = ["EFP", "EFP-ULA", "WGF", "McLatchie2026"]
            if mtype == "logistic" and N == 8:
                methods_here.append("McLatchie2026-MwG")
            for method in methods_here:
                sub = df_d64[
                    (df_d64["model_type"] == mtype)
                    & (df_d64["N"] == N)
                    & (df_d64["method"] == method)
                    & (~df_d64["failed"])
                ]
                if sub.empty:
                    continue
                sampler = str(sub["sampler"].iloc[0])
                nll_m = float(sub["nll"].mean())
                nll_sd = float(sub["nll"].std(ddof=1))
                # Paired difference by seed relative to EFP
                sub_idx = sub.set_index("seed")
                common_seeds = sub_idx.index.intersection(efp_sub.index)
                diffs = sub_idx.loc[common_seeds, "nll"] - efp_sub.loc[common_seeds, "nll"]
                p_diff_m = float(diffs.mean())
                p_diff_sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0

                gp_m = float(sub["gap_plugin"].mean())
                gp_sd = float(sub["gap_plugin"].std(ddof=1))
                gp_chain_se = float(sub["gap_se"].mean())
                gprod_m = float(sub["gap_prod"].mean())
                gprod_sd = float(sub["gap_prod"].std(ddof=1))
                wA_col = "tilt_mass_A" if method in ("EFP", "EFP-ULA") else "bank_frac_A"
                wA_m = float(sub[wA_col].mean())
                wA_sd = float(sub[wA_col].std(ddof=1))
                if method == "EFP" and mtype == "gaussian":
                    ja_str = f"`{float(sub['jump_accept_rate'].mean()):.4f} ± {float(sub['jump_accept_rate'].std(ddof=1)):.4f}`"
                    jc_str = f"`{float(sub['jump_basin_cross_frac'].mean()):.4f} ± {float(sub['jump_basin_cross_frac'].std(ddof=1)):.4f}`"
                else:
                    ja_str = "—"
                    jc_str = "—"
                evals_m = int(round(sub["full_data_evals"].mean()))
                wall_m = float(sub["wall_clock_s"].mean())
                lines.append(
                    f"| {mtype} | {N} ({N/8:g}) | {method} | `{sampler}` | "
                    f"`{nll_m:.4f} ± {nll_sd:.4f}` | `{p_diff_m:+.4f} ± {p_diff_sd:.4f}` | "
                    f"`{gp_m:.4e} ± {gp_sd:.2e}` [`{gp_chain_se:.2e}`] | `{gprod_m:+.4e} ± {gprod_sd:.2e}` | `{wA_m:.4f} ± {wA_sd:.4f}` | "
                    f"{ja_str} | {jc_str} | `{evals_m:,}` | `{wall_m:.2f}` |"
                )

    lines.extend(
        [
            "",
            "## 4. EFP Jump Diagnostics Across All Checkpoints (`dataset_seed = 0`, Gaussian $d \\in \\{2, 64\\}$, `mean ± sd` across 10 seeds)",
            "",
            "| $d$ | $N$ | Checkpoint $t$ | `tilt_mass_A` $Q_{z_t}(A)$ | `bank_frac_A` $\\hat{w}_t(A)$ | Gap $\\bar{G}(z_t)$ / $\\hat{\\bar G}(z_t)$ | Jump Acc. Rate | Jump Basin-Cross Frac. ($A \\leftrightarrow A^c$) |",
            "|---:|---:|---:|---|---|---|---|---|",
        ]
    )
    efp_gauss = df[(df["dataset_seed"] == 0) & (df["variant"] == "main") & (df["model_type"] == "gaussian") & (df["method"] == "EFP") & (~df["failed"])]
    for (d_v, N_v), grp in efp_gauss.groupby(["d", "N"]):
        for ckpt, c_df in grp.groupby("checkpoint"):
            tm_m, tm_sd = float(c_df["tilt_mass_A"].mean()), float(c_df["tilt_mass_A"].std(ddof=1))
            bf_m, bf_sd = float(c_df["bank_frac_A"].mean()), float(c_df["bank_frac_A"].std(ddof=1))
            gp_m, gp_sd = float(c_df["gap_plugin"].mean()), float(c_df["gap_plugin"].std(ddof=1))
            ja_m, ja_sd = float(c_df["jump_accept_rate"].mean()), float(c_df["jump_accept_rate"].std(ddof=1))
            jc_m, jc_sd = float(c_df["jump_basin_cross_frac"].mean()), float(c_df["jump_basin_cross_frac"].std(ddof=1))
            lines.append(
                f"| {int(d_v)} | {int(N_v)} | {int(ckpt)} | `{tm_m:.4f} ± {tm_sd:.4f}` | `{bf_m:.4f} ± {bf_sd:.4f}` | "
                f"`{gp_m:.3e} ± {gp_sd:.2e}` | `{ja_m:.4f} ± {ja_sd:.4f}` | `{jc_m:.4f} ± {jc_sd:.4f}` |"
            )

    lines.extend(
        [
            "",
            "## 5. Robustness Across Dataset Seeds 1 and 2 ($t = 20{,}000$, Gaussian Regression, `mean ± sd` across 10 seeds)",
            "",
            "| Dataset Seed | $d$ | $N$ | Method | $V(z)$ ($d=2$, `mean ± sd`) | Test NLL (`mean ± sd`) | Paired $\\Delta\\mathrm{NLL}$ vs. EFP (`mean ± sd`) | Jump Acc. Rate | Jump Basin-Cross Frac. |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for dseed in (1, 2):
        for d in (2, 64):
            for N in (4, 8):
                sub_cell = df[
                    (df["dataset_seed"] == dseed)
                    & (df["model_type"] == "gaussian")
                    & (df["d"] == d)
                    & (df["N"] == N)
                    & (df["checkpoint"] == 20000)
                ]
                efp_c = sub_cell[sub_cell["method"] == "EFP"].set_index("seed")
                for method in ("EFP", "EFP-ULA", "WGF", "McLatchie2026"):
                    sub = sub_cell[(sub_cell["method"] == method) & (~sub_cell["failed"])]
                    if sub.empty:
                        continue
                    v_str = f"`{float(sub['V'].mean()):.3e} ± {float(sub['V'].std(ddof=1)):.2e}`" if d == 2 else "—"
                    nll_m, nll_sd = float(sub["nll"].mean()), float(sub["nll"].std(ddof=1))
                    sub_i = sub.set_index("seed")
                    common = sub_i.index.intersection(efp_c.index)
                    d_nll = sub_i.loc[common, "nll"] - efp_c.loc[common, "nll"]
                    if method == "EFP":
                        ja_str = f"`{float(sub['jump_accept_rate'].mean()):.4f} ± {float(sub['jump_accept_rate'].std(ddof=1)):.4f}`"
                        jc_str = f"`{float(sub['jump_basin_cross_frac'].mean()):.4f} ± {float(sub['jump_basin_cross_frac'].std(ddof=1)):.4f}`"
                    else:
                        ja_str = "—"
                        jc_str = "—"
                    lines.append(
                        f"| {dseed} | {d} | {N} | {method} | {v_str} | `{nll_m:.4f} ± {nll_sd:.4f}` | "
                        f"`{float(d_nll.mean()):+.4f} ± {float(d_nll.std(ddof=1)):.4f}` | {ja_str} | {jc_str} |"
                    )

    lines.extend(
        [
            "",
            "## 6. Table 2' (Appendix) — $d = 2$ Tilt Certificate Panel ($S$, $\\mathrm{KL}$ Terms, $J$-Gap, $G$, KS at $t = 20{,}000$, `mean ± sd` across 10 seeds)",
            "",
            "| $N$ | Method | $V(z_T)$ (`mean ± sd`) | $\\mathrm{KS}$ max ($u_1, u_2$) | $\\mathrm{KL}(Q_z \\| Q^\\star)$ | $\\mathrm{KL}(Q^\\star \\| Q_z)$ | $J(Q_z) - J(Q^\\star)$ | $S(z_T)$ (`mean ± sd`) | $G(z_T)$ (`mean ± sd`) | Ratio $G / S$ |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for N in (4, 8, 64):
        for method in ("EFP", "EFP-ULA"):
            sub = df_d2[(df_d2["N"] == N) & (df_d2["method"] == method) & (~df_d2["failed"])]
            if sub.empty:
                continue
            v_m, v_sd = float(sub["V"].mean()), float(sub["V"].std(ddof=1))
            ks_m, ks_sd = float(sub["ks"].mean()), float(sub["ks"].std(ddof=1))
            ks_u1 = float(sub["ks_u1"].mean())
            ks_u2 = float(sub["ks_u2"].mean())
            klf = float(sub["kl_fwd"].mean())
            klr = float(sub["kl_rev"].mean())
            jg = float(sub["J_gap"].mean())
            s_m, s_sd = float(sub["S"].mean()), float(sub["S"].std(ddof=1))
            g_m, g_sd = float(sub["G"].mean()), float(sub["G"].std(ddof=1))
            ratio = g_m / max(s_m, 1e-30)
            lines.append(
                f"| {N} | {method} | `{v_m:.3e} ± {v_sd:.2e}` | `{ks_m:.4f} ± {ks_sd:.4f}` (`{ks_u1:.4f}`, `{ks_u2:.4f}`) | "
                f"`{klf:.3e}` | `{klr:.3e}` | `{jg:.3e}` | `{s_m:.3e} ± {s_sd:.2e}` | `{g_m:.3e} ± {g_sd:.2e}` | `{ratio:.2f}` |"
            )

    (RESULTS_DIR / "exp2_summary.md").write_text("\n".join(lines) + "\n")
    print("  -> Wrote results/exp2_summary.md")


if __name__ == "__main__":
    main()
