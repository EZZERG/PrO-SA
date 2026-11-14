"""Generate the 4 diagnostic & comparison figures and numeric CSV tables required by
markdowns/MILE_EFP_diagnostic_handoff.md from the saved Stage 1-4 JSON and NPZ outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results/mile")


def main():
    with open(RESULTS_DIR / "diagnostic_section2_rebound.json") as f:
        s2 = json.load(f)
    with open(RESULTS_DIR / "diagnostic_section3_mechanisms_and_repairs.json") as f:
        s3 = json.load(f)
    with open(RESULTS_DIR / "diagnostic_section4_c1_and_reconciliation.json") as f:
        s4 = json.load(f)
    with open(RESULTS_DIR / "mile_matched_lr_20k.json") as f:
        m20 = json.load(f)

    seeds = ["11", "29", "47"]
    colors_seed = {"11": "#1f77b4", "29": "#d62728", "47": "#2ca02c"}

    # -------------------------------------------------------------------------
    # 1. Export Numeric CSV Tables
    # -------------------------------------------------------------------------
    # Table 1: 100k trajectory multi-ensemble checkpoints
    t1_path = RESULTS_DIR / "table_100k_checkpoints_multi_ensemble.csv"
    with open(t1_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step",
            "seed",
            "G_A_1x",
            "G_B_1x",
            "G_AB_2x",
            "G_ABCD_4x",
            "G_bridged_BESS",
            "R_AB_2x",
            "R_ABCD_4x",
            "R2_cross_AB",
            "R2_cross_6pairs",
            "U_G_sim_m100_A",
            "U_G_sim_m100_AB_2x",
            "U_G_sim_m100_ABCD_4x",
        ])
        for rec in s2["trajectory_38_checkpoints"]:
            st = rec["step"]
            for s in seeds:
                sr = rec["seeds"][s]
                writer.writerow([
                    st,
                    s,
                    f"{sr['G_A']:.8f}",
                    f"{sr['G_B']:.8f}",
                    f"{sr['G_AB_2x']:.8f}",
                    f"{sr['G_ABCD_4x']:.8f}" if "G_ABCD_4x" in sr else "",
                    f"{sr['G_bridged_BESS']:.8f}" if "G_bridged_BESS" in sr else "",
                    f"{sr['R_AB_2x']:.8f}",
                    f"{sr['R_ABCD_4x']:.8f}" if "R_ABCD_4x" in sr else "",
                    f"{sr['R2_cross_AB']:.8f}",
                    f"{sr['R2_cross_6pairs_mean']:.8f}" if "R2_cross_6pairs_mean" in sr else "",
                    f"{sr['U_G_sim_m100_A']:.8f}",
                    f"{sr['U_G_sim_m100_AB_2x']:.8f}",
                    f"{sr['U_G_sim_m100_ABCD_4x']:.8f}" if "U_G_sim_m100_ABCD_4x" in sr else "",
                ])

    # Table 2: Top patients driving 75k -> 100k rebound
    t2_path = RESULTS_DIR / "table_75k_to_100k_patient_rebound_ranking.csv"
    with open(t2_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "rank",
            "patient_index",
            "patient_id",
            "subtype",
            "z_75k",
            "mu_hat_75k_4x",
            "z_100k",
            "mu_hat_100k_4x",
            "mu_hat_100k_mc_se",
            "h_75k_over_n",
            "h_100k_over_n",
            "signed_delta_h_over_n",
            "share_of_total_delta_G",
            "split_rhat_100k",
            "ess_100k",
        ])
        for s in seeds:
            for p in s2["patient_rebound_rankings_75k_to_100k"][s]["top_15_patients"]:
                writer.writerow([
                    s,
                    p["rank"],
                    p["patient_index"],
                    p["patient_id"],
                    p["subtype"],
                    f"{p['z_75k']:.6f}",
                    f"{p['mu_hat_75k_4x']:.6f}",
                    f"{p['z_100k']:.6f}",
                    f"{p['mu_hat_100k_4x']:.6f}",
                    f"{p['mu_hat_100k_mc_se']:.6f}",
                    f"{p['h_75k_over_n']:.8f}",
                    f"{p['h_100k_over_n']:.8f}",
                    f"{p['signed_delta_h_over_n']:.8f}",
                    f"{p['share_of_total_delta_G']:.6f}",
                    f"{p['split_rhat_100k']:.4f}",
                    f"{p['ess_100k']:.1f}",
                ])

    # Table 3: Locked window (10k..20k) repairs on Fold 0 and Fold 1
    t3_path = RESULTS_DIR / "table_locked_window_repairs_fold0_and_fold1.csv"
    with open(t3_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "fold",
            "branch",
            "seed",
            "max_upward_A_2x",
            "max_upward_A_1x",
            "late_median_G_15k_20k",
            "terminal_G_20k",
            "terminal_R_20k",
            "terminal_R2_cross_20k",
            "terminal_U_G_sim_20k",
            "first_step_U_G_le_1e3",
            "first_step_G_le_1e3",
        ])
        for fl_label, d_win in [
            ("Fold0", s3["locked_window_10k_to_20k_fold0"]),
            ("Fold1", s3["locked_window_10k_to_20k_fold1_confirmation"]),
        ]:
            for b_name, b_rec in d_win.items():
                for s in seeds:
                    sr = b_rec["seeds"][s]
                    writer.writerow([
                        fl_label,
                        b_name,
                        s,
                        f"{sr['max_upward_movement_A_2x']:.8f}",
                        f"{sr['max_upward_movement_A_1x']:.8f}",
                        f"{sr['late_median_G_15k_20k']:.8f}",
                        f"{sr['terminal_G_20k']:.8f}",
                        f"{sr['terminal_R_20k']:.8f}",
                        f"{sr['terminal_R2_cross_20k']:.8f}",
                        f"{sr['terminal_U_G_sim_20k']:.8f}",
                        sr["first_step_U_G_le_1e3"] or "inf",
                        sr["first_step_G_le_1e3"] or "inf",
                    ])

    # Table 4: c=1 5-fold predictive and objective comparison
    t4_path = RESULTS_DIR / "table_c1_5fold_predictive_and_objective.csv"
    with open(t4_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "fold",
            "seed",
            "G_2x_term",
            "G_2x_trail",
            "TrNLL_Qz_c1_term",
            "TrNLL_Qz_c1_trail",
            "TrNLL_OrdinaryBayes",
            "TeNLL_Qz_c1_term",
            "TeNLL_Qz_c1_trail",
            "TeNLL_OrdinaryBayes",
            "TeNLL_C14_Qz_c1_term",
            "TeNLL_C14_Qz_c1_trail",
            "TeNLL_C14_OrdinaryBayes",
            "lam_n_H_c1_term",
            "KL_OB_given_Qz_c1_term",
            "J_OB_minus_J_Qz_c1_plugin_exact",
            "J_OB_minus_J_Qz_c1_bootstrap_mean",
        ])
        for fl in range(5):
            f_rec = s4["per_fold"][str(fl)]
            for s in seeds:
                sr = f_rec["seeds"][s]
                tm = sr["terminal_z_20k"]
                tr = sr["repaired_trailing_zbar_10k_20k"]
                ob = sr["ordinary_bayes_metrics"]
                obj = tm["objective_vs_ordinary_bayes"]
                ti = obj["thermodynamic_integration"]
                writer.writerow([
                    fl,
                    s,
                    f"{tm['G_2x']:.8f}",
                    f"{tr['G_2x_on_own_Qzbar']:.8f}",
                    f"{tm['Qz_metrics']['train_nll_pooled']:.6f}",
                    f"{tr['Qzbar_metrics']['train_nll_pooled']:.6f}",
                    f"{ob['train_nll_pooled']:.6f}",
                    f"{tm['Qz_metrics']['test_nll_pooled']:.6f}",
                    f"{tr['Qzbar_metrics']['test_nll_pooled']:.6f}",
                    f"{ob['test_nll_pooled']:.6f}",
                    f"{tm['Qz_metrics']['test_nll_c14']:.6f}",
                    f"{tr['Qzbar_metrics']['test_nll_c14']:.6f}",
                    f"{ob['test_nll_c14']:.6f}",
                    f"{obj['lam_n_H_P_z']:.6f}",
                    f"{ti['KL_P_given_Qz_lobatto']:.6f}",
                    f"{ti['J_P_minus_J_Qz_plugin_exact']:.6f}",
                    f"{ti['J_P_minus_J_Qz_bootstrap_mean']:.6f}",
                ])

    # -------------------------------------------------------------------------
    # Figure 1: Raw G by Seed with Frozen-Evaluator Intervals, U_G, and R^2_x
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    traj = s2["trajectory_38_checkpoints"]
    steps_38 = [r["step"] / 1000.0 for r in traj]
    anchors_4x = [r["step"] / 1000.0 for r in traj if "G_ABCD_4x" in r["seeds"]["11"]]

    for idx_s, s in enumerate(seeds):
        ax_top = axes[0, idx_s]
        ax_bot = axes[1, idx_s]

        g_A = [r["seeds"][s]["G_A"] for r in traj]
        g_AB = [r["seeds"][s]["G_AB_2x"] for r in traj]
        ug_AB = [r["seeds"][s]["U_G_sim_m100_AB_2x"] for r in traj]
        r2x_AB = [r["seeds"][s]["R2_cross_AB"] for r in traj]

        g_4x = [r["seeds"][s]["G_ABCD_4x"] for r in traj if "G_ABCD_4x" in r["seeds"][s]]
        g_bess = [
            r["seeds"][s]["G_bridged_BESS"]
            for r in traj
            if "G_bridged_BESS" in r["seeds"][s]
        ]
        r2x_6p = [
            r["seeds"][s]["R2_cross_6pairs_mean"]
            for r in traj
            if "R2_cross_6pairs_mean" in r["seeds"][s]
        ]
        r2x_6p_se = [
            r["seeds"][s]["R2_cross_6pairs_se"]
            for r in traj
            if "R2_cross_6pairs_se" in r["seeds"][s]
        ]

        ax_top.plot(
            steps_38,
            g_A,
            "--",
            color="#888888",
            alpha=0.75,
            lw=1.2,
            label="Single ensemble $G_A$ ($1\\times$)",
        )
        ax_top.plot(
            steps_38,
            g_AB,
            "-",
            color=colors_seed[s],
            lw=1.8,
            label="Pooled $G_{AB}$ ($2\\times$)",
        )
        ax_top.plot(
            anchors_4x,
            g_4x,
            "o-",
            color="#000000",
            lw=2.0,
            ms=5.5,
            label="Pooled $G_{ABCD}$ ($4\\times$)",
        )
        ax_top.plot(
            anchors_4x,
            g_bess,
            "s",
            color="#ff7f0e",
            ms=5.5,
            label="Bridged Blocked-ESS eval",
        )
        ax_top.plot(
            steps_38,
            ug_AB,
            ":",
            color="#9467bd",
            lw=1.4,
            label="Simultaneous $95\\%$ $U_G$ ($2\\times$)",
        )

        # Plot 95% CI bars at 75k and 100k from 4x bootstrap
        dg_info = s2["delta_G_75k_to_100k_by_seed"][s]["4x_ABCD"]
        for x_k, ci_key in [(75.0, "G_75k_chain_ci95"), (100.0, "G_100k_chain_ci95")]:
            ci = dg_info[ci_key]
            ax_top.vlines(x_k, ci[0], ci[1], color="#000000", lw=2.8, zorder=6)

        # Mark trailing-half z_bar_{50k:100k} evaluated on its own Q_{z_bar}
        g_zbar = s2["trailing_half_z_50k_to_100k_on_own_Q_zbar"][s][
            "G_AB_2x_on_own_Q_zbar"
        ]
        ax_top.scatter(
            [100.0],
            [g_zbar],
            marker="*",
            s=130,
            color="#17becf",
            edgecolor="black",
            zorder=7,
            label=f"Trailing $\\bar{{z}}_{{50\\mathrm{{k}}:100\\mathrm{{k}}}}$ on $Q_{{\\bar{{z}}}}$ ({g_zbar:.4f})",
        )

        ax_top.axhline(1e-3, color="green", ls="--", lw=0.9, alpha=0.7)
        ax_top.set_yscale("log")
        ax_top.set_ylim(2e-4, 8e-2)
        ax_top.set_title(
            f"Seed {s}: $\\Delta G_{{4\\times}}(75\\mathrm{{k}}\\to 100\\mathrm{{k}}) = {dg_info['delta_G']:+.5f}$",
            fontsize=11,
            fontweight="bold",
        )
        if idx_s == 0:
            ax_top.set_ylabel("Normalized Gap $G(z)$ (log scale)")
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(fontsize=7.5, loc="upper right")

        ax_bot.axhline(0.0, color="black", ls="--", lw=0.9)
        ax_bot.plot(
            steps_38,
            [x * 1e3 for x in r2x_AB],
            "-",
            color=colors_seed[s],
            alpha=0.65,
            lw=1.3,
            label="$R^2_\\times(A,B) \\times 10^3$",
        )
        ax_bot.errorbar(
            anchors_4x,
            [x * 1e3 for x in r2x_6p],
            yerr=[1.96 * se * 1e3 for se in r2x_6p_se],
            fmt="o-",
            color="black",
            lw=1.8,
            ms=5,
            capsize=3,
            label="$R^2_\\times$ 6-pair mean $\\pm 1.96\\,\\mathrm{SE}$ ($\\times 10^3$)",
        )
        ax_bot.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
        if idx_s == 0:
            ax_bot.set_ylabel("Unbiased Cross-Residual $R^2_\\times \\times 10^3$")
        ax_bot.grid(True, alpha=0.3)
        ax_bot.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "MILE Stage I (Fold 0, 100k Trajectory): Multi-Ensemble Frozen Gap $G(z)$, Simultaneous $U_G$, and Unbiased Cross-Residual $R^2_\\times$",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS_DIR / "fig1_raw_G_by_seed_and_UG.png", dpi=220)
    fig.savefig(RESULTS_DIR / "fig1_raw_G_by_seed_and_UG.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Top Patient Rebound Contributions & Hold-z-Fixed Sweep Lag Check
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Top 10 patients driving Seed 11 & Seed 29 rebound
    ax0 = axes[0]
    for s_idx, s in enumerate(["11", "29"]):
        top_p = s2["patient_rebound_rankings_75k_to_100k"][s]["top_15_patients"][:8]
        labels = [f"{p['patient_id'][-6:]}\n({p['subtype']})" for p in top_p]
        vals = [p["signed_delta_h_over_n"] * 1e3 for p in top_p]
        x_pos = np.arange(len(top_p)) + (s_idx - 0.5) * 0.38
        ax0.bar(
            x_pos,
            vals,
            width=0.36,
            color=colors_seed[s],
            alpha=0.85,
            label=f"Seed {s} (C14 share={100*s2['patient_rebound_rankings_75k_to_100k'][s]['c14_share_of_rebound']:.1f}%)",
        )
    ax0.set_xticks(np.arange(8))
    ax0.set_xticklabels(
        [
            f"Rank {i+1}\n({s2['patient_rebound_rankings_75k_to_100k']['11']['top_15_patients'][i]['subtype']})"
            for i in range(8)
        ],
        fontsize=8,
    )
    ax0.set_ylabel("Signed Contribution $[h(r_{i,100\\mathrm{k}}) - h(r_{i,75\\mathrm{k}})]/n \\times 10^3$")
    ax0.set_title("A. Top Patient Contributions to $75\\mathrm{k}\\to 100\\mathrm{k}$ Rebound", fontsize=9.8, fontweight="bold")
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.legend(fontsize=8.5)

    # Panel B: Hold-z-fixed sweep decay check (K=4, 16, 64 sweeps vs frozen reference)
    ax1 = axes[1]
    k_vals = [0, 4, 16, 64]
    for s in seeds:
        chk = s3["hold_z_fixed_sweep_lag_checks_fold0"][s]["step_20000"]
        r_ref = [
            chk["live_initial_R_vs_frozen_ref"],
            chk["sweeps"]["K_4"]["pooled_banks_R_vs_frozen_ref"],
            chk["sweeps"]["K_16"]["pooled_banks_R_vs_frozen_ref"],
            chk["sweeps"]["K_64"]["pooled_banks_R_vs_frozen_ref"],
        ]
        per_bank_r = [
            chk["live_initial_R_vs_frozen_ref"],
            chk["sweeps"]["K_4"]["per_bank_mean_rms_diff_vs_frozen_ref"],
            chk["sweeps"]["K_16"]["per_bank_mean_rms_diff_vs_frozen_ref"],
            chk["sweeps"]["K_64"]["per_bank_mean_rms_diff_vs_frozen_ref"],
        ]
        ax1.plot(
            k_vals,
            per_bank_r,
            "o--",
            color=colors_seed[s],
            alpha=0.65,
            label=f"Seed {s} single $N=32$ bank RMS vs $\\hat{{\\mu}}_{{\\mathrm{{frozen}}}}$",
        )
        ax1.plot(
            k_vals,
            r_ref,
            "s-",
            color=colors_seed[s],
            lw=2.0,
            label=f"Seed {s} 8-bank pooled ($N=256$) RMS vs $\\hat{{\\mu}}_{{\\mathrm{{frozen}}}}$",
        )
    ax1.set_xlabel("Additional Inner Sweeps $K$ at Fixed $z_{20\\mathrm{k}}$")
    ax1.set_ylabel("RMS Deviation from Frozen Reference $\\|\\bar{m} - \\hat{\\mu}_{\\mathrm{frozen}}\\|_2 / \\sqrt{n}$")
    ax1.set_title("B. Hold-$z$-Fixed Check: $N=32$ Dispersion vs Sweeps $K$", fontsize=9.8, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.2)

    # Panel C: Local gain eigenvalue test alpha_t * L_t vs 1.0
    ax2 = axes[2]
    categories = [
        "$t=10\\mathrm{k}$\n($c=0.561$)",
        "$t=20\\mathrm{k}$\n($c=0.561$)",
        "$t=10\\mathrm{k}$\n($c=1.0$)",
        "$t=20\\mathrm{k}$\n($c=1.0$)",
    ]
    bound_vals = [
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_10000"]["c_historical_0.5608"]["alpha_times_draw_free_L_bound"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_20000"]["c_historical_0.5608"]["alpha_times_draw_free_L_bound"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_10000"]["c_matched_1.0"]["alpha_times_draw_free_L_bound"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_20000"]["c_matched_1.0"]["alpha_times_draw_free_L_bound"] for s in seeds]),
    ]
    sample_vals = [
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_10000"]["c_historical_0.5608"]["alpha_times_sample_L_hat"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_20000"]["c_historical_0.5608"]["alpha_times_sample_L_hat"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_10000"]["c_matched_1.0"]["alpha_times_sample_L_hat"] for s in seeds]),
        np.mean([s3["local_gain_eigenvalue_tests_fold0"][s]["step_20000"]["c_matched_1.0"]["alpha_times_sample_L_hat"] for s in seeds]),
    ]
    x_c = np.arange(len(categories))
    ax2.bar(x_c - 0.18, bound_vals, width=0.34, color="#ff7f0e", label="Draw-free upper bound $\\alpha_t L_{\\mathrm{bound}}$")
    ax2.bar(x_c + 0.18, sample_vals, width=0.34, color="#1f77b4", label="Sample covariance $\\alpha_t \\hat{L}_t$")
    ax2.axhline(1.0, color="red", ls="--", lw=1.2, label="Overshoot threshold $\\alpha_t L_t = 1$")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 2.5)
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(categories, fontsize=8.5)
    ax2.set_ylabel("Linearized Mode Factor $\\alpha_t L_t$ (log scale)")
    ax2.set_title("C. Log-Score Gain Test: Overshoot Ruled Out ($\\alpha_t L_t \\ll 1$)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_live_vs_frozen_residuals_and_top_patients.png", dpi=220)
    fig.savefig(RESULTS_DIR / "fig2_live_vs_frozen_residuals_and_top_patients.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Matched Before/After Repair over Locked Window (10k..20k)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    w_steps = [st / 1000.0 for st in range(10000, 20001, 1000)]
    f0_win = s3["locked_window_10k_to_20k_fold0"]
    f1_win = s3["locked_window_10k_to_20k_fold1_confirmation"]

    plot_branches_f0 = [
        ("1_Baseline_Blocked-ESS_N32_K4_raw", "Baseline Blocked-ESS ($N=32, K=4$) raw", "#d62728", "o--"),
        ("2_Repair_SweepLag_Blocked-ESS_N32_K16_fork10k", "Forked Sweep-Lag ($N=32, K=16$)", "#ff7f0e", "s--"),
        ("3_Repair_ParticleNoise_Blocked-ESS_N128_K4_fork10k", "Forked Particle-Count ($N=128, K=4$)", "#9467bd", "^-"),
        ("4_Repair_ParticleNoise_Blocked-ESS_N128_K4_full", "Full Trajectory Blocked-ESS ($N=128, K=4$)", "#1f77b4", "o-"),
        ("5_Kernel_GHMC-MEADS_N32_K4_full", "GHMC+MEADS ($N=32, K=4$)", "#8c564b", "d-."),
        ("7_Repair_TrailingAvg_Blocked-ESS_N32_K4_own_Qzbar", "Trailing $\\bar{z}_{10\\mathrm{k}:t}$ ($N=32, K=4$) on $Q_{\\bar{z}}$", "#17becf", "v-"),
        ("8_Combined_Blocked-ESS_N128_K4_plus_TrailingAvg_own_Qzbar", "Combined $N=128, K=4$ + Trailing $\\bar{z}$ on $Q_{\\bar{z}}$", "#2ca02c", "*-"),
    ]

    ax_f0 = axes[0]
    for b_key, b_label, col, style in plot_branches_f0:
        b_rec = f0_win[b_key]
        mean_traj = np.mean(
            [b_rec["seeds"][s]["G_2x_trajectory"] for s in seeds], axis=0
        )
        ax_f0.plot(w_steps, mean_traj, style, color=col, lw=1.8, ms=5, label=b_label)
    ax_f0.axhline(1e-3, color="green", ls="--", lw=0.9)
    ax_f0.set_yscale("log")
    ax_f0.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_f0.set_ylabel("3-Seed Mean Pooled Gap $G_{2\\times}(z_t)$")
    ax_f0.set_title("A. Fold 0 Locked Window ($10\\mathrm{k}\\dots 20\\mathrm{k}$): Before vs After Repairs", fontweight="bold")
    ax_f0.grid(True, alpha=0.3)
    ax_f0.legend(fontsize=7.3)

    plot_branches_f1 = [
        ("1_Baseline_Blocked-ESS_N32_K4_raw", "Baseline Blocked-ESS ($N=32, K=4$) raw", "#d62728", "o--"),
        ("2_Repair_ParticleNoise_Blocked-ESS_N128_K4_full", "Repaired Blocked-ESS ($N=128, K=4$)", "#1f77b4", "o-"),
        ("3_Kernel_GHMC-MEADS_N32_K4_full", "GHMC+MEADS ($N=32, K=4$)", "#8c564b", "d-."),
        ("4_Repair_TrailingAvg_Blocked-ESS_N32_K4_own_Qzbar", "Trailing $\\bar{z}_{10\\mathrm{k}:t}$ ($N=32, K=4$) on $Q_{\\bar{z}}$", "#17becf", "v-"),
        ("5_Combined_Blocked-ESS_N128_K4_plus_TrailingAvg_own_Qzbar", "Combined $N=128, K=4$ + Trailing $\\bar{z}$ on $Q_{\\bar{z}}$", "#2ca02c", "*-"),
    ]
    ax_f1 = axes[1]
    for b_key, b_label, col, style in plot_branches_f1:
        b_rec = f1_win[b_key]
        mean_traj = np.mean(
            [b_rec["seeds"][s]["G_2x_trajectory"] for s in seeds], axis=0
        )
        ax_f1.plot(w_steps, mean_traj, style, color=col, lw=1.8, ms=5, label=b_label)
    ax_f1.axhline(1e-3, color="green", ls="--", lw=0.9)
    ax_f1.set_yscale("log")
    ax_f1.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_f1.set_ylabel("3-Seed Mean Pooled Gap $G_{2\\times}(z_t)$")
    ax_f1.set_title("B. Fold 1 Confirmation ($10\\mathrm{k}\\dots 20\\mathrm{k}$)", fontweight="bold")
    ax_f1.grid(True, alpha=0.3)
    ax_f1.legend(fontsize=7.8)

    # Panel C: Stability & progress metrics bar chart on Fold 0
    ax_bar = axes[2]
    short_names = [
        "Baseline\nN=32,K=4",
        "Fork K=16\nN=32",
        "Fork N=128\nK=4",
        "Full N=128\nK=4",
        "GHMC\nN=32,K=4",
        "Trailing z\nN=32,K=4",
        "Combined\nN=128+Trail",
    ]
    keys_bar = [x[0] for x in plot_branches_f0]
    A_vals = [f0_win[k]["mean_max_upward_A_2x"] * 1e3 for k in keys_bar]
    med_vals = [f0_win[k]["mean_late_median_G"] * 1e3 for k in keys_bar]
    term_vals = [f0_win[k]["mean_terminal_G_20k"] * 1e3 for k in keys_bar]

    xb = np.arange(len(keys_bar))
    ax_bar.bar(xb - 0.25, A_vals, width=0.24, color="#d62728", label="Max upward rebound $A \\times 10^3$")
    ax_bar.bar(xb, med_vals, width=0.24, color="#1f77b4", label="Late median $G_{15\\mathrm{k}:20\\mathrm{k}} \\times 10^3$")
    ax_bar.bar(xb + 0.25, term_vals, width=0.24, color="#2ca02c", label="Terminal $G_{20\\mathrm{k}} \\times 10^3$")
    ax_bar.axhline(0.5, color="black", ls=":", lw=1.0, label="Practical margin $\\delta = 0.5 \\times 10^{-3}$")
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(short_names, fontsize=7.5)
    ax_bar.set_ylabel("Gap Metric ($\\times 10^{-3}$)")
    ax_bar.set_title("C. Fold 0 Stability ($A$) and Progress ($G_{\\mathrm{med}}, G_{20\\mathrm{k}}$)", fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_matched_before_after_repair_locked_window.png", dpi=220)
    fig.savefig(RESULTS_DIR / "fig3_matched_before_after_repair_locked_window.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: c=1 Predictive & Regularized Objective Comparison (Folds 0-4)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    sum5_c1 = s4["summary_5fold"]["predictive_nll"]
    sum5_20 = m20["summary_5fold"]["predictive_nll"]

    # Panel A: 5-Fold Held-Out Test NLL (Pooled, C13, C14)
    ax_p0 = axes[0]
    groups = ["Pooled\n(399 patients)", "Mainstream C13\n(380 patients)", "Minority C14\n(19 patients)"]
    ob_te = [
        sum5_c1["OrdinaryBayes_test_nll_pooled"],
        sum5_c1["OrdinaryBayes_test_nll_c13"],
        sum5_c1["OrdinaryBayes_test_nll_c14"],
    ]
    c1_term_te = [
        sum5_c1["PrO_c1_terminal_test_nll_pooled"],
        sum5_c1["PrO_c1_terminal_test_nll_c13"],
        sum5_c1["PrO_c1_terminal_test_nll_c14"],
    ]
    c1_trail_te = [
        sum5_c1["PrO_c1_trailing_test_nll_pooled"],
        sum5_c1["PrO_c1_trailing_test_nll_c13"],
        sum5_c1["PrO_c1_trailing_test_nll_c14"],
    ]
    c056_te = [
        sum5_20["efp_Qz_test_nll_pooled"],
        sum5_20["efp_Qz_test_nll_c13"],
        sum5_20["efp_Qz_test_nll_c14"],
    ]

    xg = np.arange(3)
    ax_p0.bar(xg - 0.27, ob_te, width=0.18, color="#7f7f7f", label="Ordinary Bayes ($c=1$)")
    ax_p0.bar(xg - 0.09, c1_term_te, width=0.18, color="#1f77b4", label="PrO EFP $Q_z$ ($c=1$, terminal)")
    ax_p0.bar(xg + 0.09, c1_trail_te, width=0.18, color="#17becf", label="PrO EFP $Q_{\\bar{z}}$ ($c=1$, trailing)")
    ax_p0.bar(xg + 0.27, c056_te, width=0.18, color="#2ca02c", label="PrO EFP $Q_z$ ($c=10/\\sqrt{n}$)")
    ax_p0.set_xticks(xg)
    ax_p0.set_xticklabels(groups, fontsize=9)
    ax_p0.set_ylabel("5-Fold Held-Out Test NLL (lower is better)")
    ax_p0.set_title("A. 5-Fold Held-Out Test NLL: Bayes vs PrO ($c=1, 10/\\sqrt{n}$)", fontsize=9.8, fontweight="bold")
    ax_p0.grid(True, axis="y", alpha=0.3)
    ax_p0.legend(fontsize=7.8)

    # Panel B: Inner validation split trajectory on Fold 0 (254 inner-train / 64 inner-val)
    ax_p1 = axes[1]
    in_traj = s4["fold0_inner_validation_split_analysis"]["trajectory_1k_to_20k"]
    in_steps = [r["step"] / 1000.0 for r in in_traj]
    ax_p1.plot(
        in_steps,
        [r["inner_train_nll_mean"] for r in in_traj],
        "o-",
        color="#1f77b4",
        lw=1.8,
        label="Inner-Train NLL ($n=254$, $c=1$)",
    )
    ax_p1.plot(
        in_steps,
        [r["inner_val_nll_mean"] for r in in_traj],
        "s-",
        color="#d62728",
        lw=1.8,
        label="Inner-Validation NLL ($n=64$, $c=1$)",
    )
    ax_p1.set_xlabel("Outer Iteration $t$ ($\\times 10^3$)")
    ax_p1.set_ylabel("Predictive NLL (nats)")
    ax_p1.set_title("B. Fold 0 Inner Validation Split ($254$ Train / $64$ Val)", fontsize=9.8, fontweight="bold")
    ax_p1.grid(True, alpha=0.3)
    ax_p1.legend(fontsize=8.5)

    # Panel C: Reconciled Proposition 2 Objective J(Pi_n) - J(Q_z) across Folds 0-4
    ax_p2 = axes[2]
    folds_x = np.arange(5)
    j_c1_plug = [
        np.mean([
            s4["per_fold"][str(fl)]["seeds"][s]["terminal_z_20k"]["objective_vs_ordinary_bayes"]["thermodynamic_integration"]["J_P_minus_J_Qz_plugin_exact"]
            for s in seeds
        ])
        for fl in range(5)
    ]
    kl_c1 = [
        np.mean([
            s4["per_fold"][str(fl)]["seeds"][s]["terminal_z_20k"]["objective_vs_ordinary_bayes"]["thermodynamic_integration"]["KL_P_given_Qz_lobatto"]
            for s in seeds
        ])
        for fl in range(5)
    ]
    lamH_c1 = [
        np.mean([
            s4["per_fold"][str(fl)]["seeds"][s]["terminal_z_20k"]["objective_vs_ordinary_bayes"]["lam_n_H_P_z"]
            for s in seeds
        ])
        for fl in range(5)
    ]
    ax_p2.bar(folds_x - 0.25, kl_c1, width=0.24, color="#9467bd", label="$\\mathrm{KL}(\\Pi_n \\Vert Q_z^{(c=1)})$")
    ax_p2.bar(folds_x, lamH_c1, width=0.24, color="#ff7f0e", label="$\\lambda_n [D(m_{\\Pi_n}, z) - D(\\mu(z), z)]$")
    ax_p2.bar(folds_x + 0.25, j_c1_plug, width=0.24, color="#2ca02c", label="Exact Plug-in $J(\\Pi_n) - J(Q_z^{(c=1)})$")
    ax_p2.set_xticks(folds_x)
    ax_p2.set_xticklabels([f"Fold {fl}" for fl in range(5)])
    ax_p2.set_ylabel("Objective Difference (nats)")
    ax_p2.set_title("C. Reconciled Objective at $c=1$ ($\\lambda_n = n_{\\mathrm{train}}$)", fontsize=9.8, fontweight="bold")
    ax_p2.grid(True, axis="y", alpha=0.3)
    ax_p2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_c1_predictive_and_objective_comparison.png", dpi=220)
    fig.savefig(RESULTS_DIR / "fig4_c1_predictive_and_objective_comparison.pdf")
    plt.close(fig)

    print("Successfully generated all 4 diagnostic figures (.png & .pdf) and 4 CSV tables in results/mile/.")


if __name__ == "__main__":
    main()
