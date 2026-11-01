"""Run the Calibration Appendix suite (PLAN_v2.md §7, MATH_BLUEPRINT.md §9)
and generate results/calibration_results.csv, results/calibration_summary.md,
and figures/fig_calibration.{pdf,png}.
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

import pro_efp.config  # noqa: F401

from pro_efp.calibration_models import (
    gaussian_control_jensen_var,
    gaussian_control_stability_bound,
    gaussian_control_wgf_stationary_var,
    nig_exact_closed_forms,
    run_gaussian_control_deterministic,
    run_nig_efp_hold_refresh,
    run_persistence_vs_restarts_1d,
    sample_nig_tilt_rejection,
    simulate_gaussian_control_stochastic,
    solve_restarted_fixed_point_1d,
)
from pro_efp.core import bank_log_mu_hat, recursion_update_log_z
from pro_efp.metrics import bregman_div_from_log_np
from pro_efp.exp1 import EVAL_SEEDS, DEFAULT_CHECKPOINTS, make_exp1_model_and_ref
from pro_efp.kernels import ula_step_from_cached_grad


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"


def _one_ula_bank_step(theta_bank: jnp.ndarray, log_z: jnp.ndarray, xi: jnp.ndarray, h: float, model):
    _, grad_lp = jax.vmap(model.log_prior_and_grad)(theta_bank)
    lp, grad_lphi = jax.vmap(model.log_phi_and_grad)(theta_bank)
    th_next = ula_step_from_cached_grad(theta_bank, grad_lp, lp, grad_lphi, log_z, h, xi, model)
    lp_next = jax.vmap(model.log_phi)(th_next)
    return th_next, lp_next


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    csv_rows = []
    summary_data = {}

    # =========================================================================
    # 1. Shared-noise identity (PLAN_v2.md §7.1, MATH_BLUEPRINT.md T3)
    # =========================================================================
    print("[1/5] Running shared-noise identity check (EFP-ULA alpha=1 vs WGF)...")
    shared_noise_records = []
    for target in ("smooth", "separated"):
        model, _, _, _ = make_exp1_model_and_ref(target=target, dataset_seed=0)
        for N in (1, 4, 8, 64):
            key = jax.random.PRNGKey(1000 + N)
            k_init, k_loop = jax.random.split(key)
            th_0 = model.sample_prior(k_init, N)
            lp_0 = jax.vmap(model.log_phi)(th_0)
            lz_0 = bank_log_mu_hat(lp_0)
            h_val = 2.0 ** (-10)

            def step_both(carry, t):
                th_e, lp_e, lz_e, th_w, lp_w = carry
                sk = jax.random.fold_in(k_loop, t)
                xi = jax.random.normal(sk, shape=th_e.shape, dtype=jnp.float64)
                # EFP-ULA at alpha_t == 1
                th_e_next, lp_e_next = _one_ula_bank_step(th_e, lz_e, xi, h_val, model)
                lz_e_next = recursion_update_log_z(lz_e, bank_log_mu_hat(lp_e_next), jnp.float64(1.0))
                # WGF (empirical tilt z = hat_mu(theta_t))
                lz_w_curr = bank_log_mu_hat(lp_w)
                th_w_next, lp_w_next = _one_ula_bank_step(th_w, lz_w_curr, xi, h_val, model)
                return (th_e_next, lp_e_next, lz_e_next, th_w_next, lp_w_next), None

            (th_e_f, _, _, th_w_f, _), _ = jax.lax.scan(
                step_both, (th_0, lp_0, lz_0, th_0, lp_0), jnp.arange(1000, dtype=jnp.int64)
            )
            rel_diff = float(jnp.linalg.norm(th_e_f - th_w_f) / jnp.maximum(jnp.linalg.norm(th_w_f), 1e-30))
            shared_noise_records.append({"target": target, "N": N, "steps": 1000, "rel_diff": rel_diff})
            csv_rows.append(
                {
                    "section": "1_shared_noise",
                    "setting": f"{target}_N{N}",
                    "metric": "rel_particle_diff_1000steps",
                    "value": rel_diff,
                    "reference": 0.0,
                }
            )
    summary_data["shared_noise"] = shared_noise_records

    # =========================================================================
    # 2. Frozen-target checks (PLAN_v2.md §7.2)
    # =========================================================================
    print("[2/5] Running frozen-target checks (GHMC reversibility, ULA bias at h, h/2, h/4)...")
    model_sm, _, ref_sm, _ = make_exp1_model_and_ref(target="smooth", dataset_seed=0)
    log_z_star_sm = jnp.asarray(ref_sm["log_z_star"], dtype=jnp.float64)
    z_star_sm = np.asarray(ref_sm["z_star"])

    # 2a. ULA feature means at frozen Exp. 1 tilt for h, h/2, h/4 against quadrature
    ula_frozen_records = []
    for h_f in (0.04, 0.02, 0.01):
        # Simulate N = 256 particles for T = 10,000 steps at frozen log_z_star_sm
        key_u = jax.random.PRNGKey(2000 + int(h_f * 1000))
        k_init, k_loop = jax.random.split(key_u)
        th_init = model_sm.sample_prior(k_init, 256)
        lp_init = jax.vmap(model_sm.log_phi)(th_init)

        def step_frozen_ula(carry, t):
            th_c, lp_c = carry
            sk = jax.random.fold_in(k_loop, t)
            xi = jax.random.normal(sk, shape=th_c.shape, dtype=jnp.float64)
            th_n, lp_n = _one_ula_bank_step(th_c, log_z_star_sm, xi, h_f, model_sm)
            return (th_n, lp_n), jnp.mean(jnp.exp(lp_n), axis=0)

        _, mu_hist = jax.lax.scan(step_frozen_ula, (th_init, lp_init), jnp.arange(10000, dtype=jnp.int64))
        mu_hat = np.mean(np.asarray(mu_hist[2000:]), axis=0)
        rel_bias = float(np.max(np.abs(mu_hat - z_star_sm)) / np.max(np.abs(z_star_sm)))
        ula_frozen_records.append({"h": h_f, "rel_feature_bias": rel_bias})
        csv_rows.append(
            {
                "section": "2_frozen_ula",
                "setting": f"smooth_h={h_f}",
                "metric": "rel_feature_bias",
                "value": rel_bias,
                "reference": 0.0,
            }
        )
    summary_data["ula_frozen"] = ula_frozen_records

    # =========================================================================
    # 3. Closed-form theory check: Appendix H.3 NIG model (PLAN_v2.md §7.3, §9.2)
    # =========================================================================
    print("[3/5] Running Appendix H.3 NIG calibration (lambda in {1, 4}, 2500 replicates)...")
    nig_records = []
    nig_z_trajectories = {}
    for lam_val in (1.0, 4.0):
        cf = nig_exact_closed_forms(lam=lam_val, a0=7.0, kappa0=14.0, beta0=1.0, gain_a=2.0)
        T_nig = 4000
        n_rep = 2500
        rep_keys = jax.random.split(jax.random.PRNGKey(3000 + int(lam_val)), n_rep)
        batched_nig = jax.jit(
            jax.vmap(lambda k: run_nig_efp_hold_refresh(k, T=T_nig, lam=lam_val))
        )
        z_T_all, z_hist_all = batched_nig(rep_keys)
        z_T_np = np.asarray(z_T_all)
        z_hist_np = np.asarray(z_hist_all)
        nig_z_trajectories[lam_val] = (z_hist_np, cf)

        # Sample from Q_{z_T} for each replicate to estimate E_{Q_{z_T}}[sigma^{-2}]
        eval_keys = jax.random.split(jax.random.PRNGKey(4000 + int(lam_val)), n_rep)

        def draw_200_inv_sigma2(k, z_val):
            ks = jax.random.split(k, 200)
            _, s2, _ = jax.vmap(lambda sk: sample_nig_tilt_rejection(sk, z_val, lam=lam_val))(ks)
            return jnp.mean(1.0 / s2)

        inv_s2_means = np.asarray(jax.jit(jax.vmap(draw_200_inv_sigma2))(eval_keys, z_T_all))
        emp_inv_s2 = float(np.mean(inv_s2_means))
        emp_inv_s2_se = float(np.std(inv_s2_means, ddof=1) / math.sqrt(n_rep))

        scaled_err = math.sqrt(float(T_nig)) * (z_T_np - cf["z_star"])
        emp_Sigma_a = float(np.var(scaled_err, ddof=1))

        rec = {
            "lam": lam_val,
            "z_star": cf["z_star"],
            "z_T_mean": float(np.mean(z_T_np)),
            "e_inv_sigma2_exact": cf["e_inv_sigma2_exact"],
            "e_inv_sigma2_quad": cf["e_inv_sigma2_quad"],
            "e_inv_sigma2_emp": emp_inv_s2,
            "e_inv_sigma2_se": emp_inv_s2_se,
            "e_inv_sigma2_bayes_wgf_2026": cf["e_inv_sigma2_bayes"],
            "Sigma_a_exact": cf["Sigma_a"],
            "Sigma_a_emp": emp_Sigma_a,
        }
        nig_records.append(rec)
        csv_rows.extend(
            [
                {
                    "section": "3_nig_h3",
                    "setting": f"lam={lam_val}",
                    "metric": "E_inv_sigma2",
                    "value": emp_inv_s2,
                    "reference": cf["e_inv_sigma2_exact"],
                },
                {
                    "section": "3_nig_h3",
                    "setting": f"lam={lam_val}",
                    "metric": "CLT_Sigma_a",
                    "value": emp_Sigma_a,
                    "reference": cf["Sigma_a"],
                },
            ]
        )
    summary_data["nig_h3"] = nig_records

    # =========================================================================
    # 4. Gaussian control (PLAN_v2.md §7.4, MATH_BLUEPRINT.md §9.1)
    # =========================================================================
    print("[4/5] Running Gaussian control calibration (stability, overshoot, finite-bank variance)...")
    c_val = 9.0
    alpha_cg = 0.1
    h_max_wgf = gaussian_control_stability_bound(c_val, 1.0)
    h_max_efp = gaussian_control_stability_bound(c_val, alpha_cg)

    # Displaced-start overshoot trajectory (c=9, h=0.05, alpha=0.1, b=0, theta_0=z_0=1)
    th_over, z_over = run_gaussian_control_deterministic(c_val, 0.05, alpha_cg, 0.0, 1.0, 1.0, 150)
    # WGF stable vs unstable deterministic trajectories
    _, z_wgf_stable = run_gaussian_control_deterministic(c_val, 0.9 * h_max_wgf, 1.0, 0.0, 1.0, 1.0, 60)
    _, z_wgf_unstable = run_gaussian_control_deterministic(c_val, 1.05 * h_max_wgf, 1.0, 0.0, 1.0, 1.0, 60)

    # Finite-bank stationary variance for N in {1, 4, 16}, h in {0.01, 0.05}
    gc_var_records = []
    for N_gc in (1, 4, 16):
        jensen_v = gaussian_control_jensen_var(N_gc, c_val)
        for h_gc in (0.01, 0.05):
            exact_v = gaussian_control_wgf_stationary_var(N_gc, c_val, h_gc)
            gc_keys = jax.random.split(
                jax.random.PRNGKey(5000 + 100 * N_gc + int(h_gc * 100)), 64
            )
            sim_batch = jax.jit(
                jax.vmap(
                    lambda k: simulate_gaussian_control_stochastic(
                        k, N=N_gc, c=c_val, h=h_gc, alpha=1.0, b=0.0, T=20000
                    )["theta_hist"][5000:, :]
                )
            )(gc_keys)
            th_post = np.asarray(sim_batch)
            emp_v = float(np.mean(np.var(th_post, axis=(1, 2), ddof=1)))
            gc_var_records.append(
                {
                    "N": N_gc,
                    "h": h_gc,
                    "var_stat_exact": exact_v,
                    "var_stat_emp": emp_v,
                    "jensen_limit_h0": jensen_v,
                }
            )
            csv_rows.append(
                {
                    "section": "4_gaussian_control",
                    "setting": f"N={N_gc}_h={h_gc}",
                    "metric": "stationary_variance",
                    "value": emp_v,
                    "reference": exact_v,
                }
            )
    summary_data["gaussian_control"] = {
        "h_max_wgf": h_max_wgf,
        "h_max_efp_alpha0.1": h_max_efp,
        "overshoot_test_vector": [float(x) for x in th_over[:4]],
        "variance_records": gc_var_records,
    }

    # =========================================================================
    # 5. Persistence vs restarts (PLAN_v2.md §7.5, MATH_BLUEPRINT.md §9.3)
    # =========================================================================
    print("[5/5] Running persistence vs restarts on Exp. 1 reference (hold/refresh)...")
    pvr_records = []
    pvr_curves = {}  # (target, N, mode_label) -> (ckpts, median_V, q25_V, q75_V, root_V)

    for target in ("smooth", "separated"):
        model, _, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=0)
        grid = ref["grid"]
        log_w = pre["log_w"]
        log_z_star = ref["log_z_star"]
        lam_max = float(ref["lam_rho_star"])  # max eigenvalue of Lambda* is 1 + lam * rho*
        eig_max_Lambda = 1.0 + lam_max
        alpha_const = min(0.05, 1.0 / eig_max_Lambda)

        # Solve exact restarted roots z_r^* for r in {1, 4}
        restarted_roots = {}
        for r_val in (1, 4):
            sol_r = solve_restarted_fixed_point_1d(pre, model.lam, r=r_val)
            V_root = bregman_div_from_log_np(sol_r["log_z_r_star"], log_z_star)
            restarted_roots[r_val] = {"V_root": V_root, "rel_residual": sol_r["rel_residual"]}

        grid_j = jnp.asarray(grid, dtype=jnp.float64)
        log_w_j = jnp.asarray(log_w, dtype=jnp.float64)

        for N in (1, 4):
            configs = [
                ("persistent_r1", "persistent", 1, None, 0.0),
                ("restarted_r1", "restarted", 1, None, restarted_roots[1]["V_root"]),
                ("restarted_r4", "restarted", 4, None, restarted_roots[4]["V_root"]),
                ("constant_gain_r1", "constant_gain", 1, alpha_const, 0.0),
            ]
            for label, mode_str, r_val, a_const, root_V in configs:
                seed_keys = jnp.stack(
                    [jax.random.PRNGKey(6000 + 100 * N + s) for s in EVAL_SEEDS], axis=0
                )
                batched_pvr = jax.jit(
                    jax.vmap(
                        lambda k: run_persistence_vs_restarts_1d(
                            k,
                            model=model,
                            grid=grid_j,
                            log_w=log_w_j,
                            N=N,
                            T=20000,
                            mode=mode_str,
                            r=r_val,
                            alpha_const=a_const,
                            gain_a=2.0,
                            gain_b=20.0,
                        )
                    )
                )
                out_pvr = batched_pvr(seed_keys)
                lz_hist = np.asarray(out_pvr["log_z_hist"])  # (10, 20000, n)

                ckpt_Vs = {}
                for ckpt in DEFAULT_CHECKPOINTS:
                    Vs = [bregman_div_from_log_np(lz_hist[s, ckpt - 1], log_z_star) for s in range(len(EVAL_SEEDS))]
                    ckpt_Vs[ckpt] = Vs
                    csv_rows.append(
                        {
                            "section": "5_persistence_vs_restarts",
                            "setting": f"{target}_N{N}_{label}_t{ckpt}",
                            "metric": "V_mean",
                            "value": float(np.mean(Vs)),
                            "reference": root_V,
                        }
                    )

                final_Vs = ckpt_Vs[20000]
                pvr_records.append(
                    {
                        "target": target,
                        "N": N,
                        "scheme": label,
                        "r": r_val,
                        "V_final_mean": float(np.mean(final_Vs)),
                        "V_final_sd": float(np.std(final_Vs, ddof=1)),
                        "V_asymptotic_root": root_V,
                    }
                )
                meds = [float(np.median(ckpt_Vs[c])) for c in DEFAULT_CHECKPOINTS]
                q25s = [float(np.percentile(ckpt_Vs[c], 25)) for c in DEFAULT_CHECKPOINTS]
                q75s = [float(np.percentile(ckpt_Vs[c], 75)) for c in DEFAULT_CHECKPOINTS]
                pvr_curves[(target, N, label)] = (DEFAULT_CHECKPOINTS, meds, q25s, q75s, root_V)

    summary_data["persistence_vs_restarts"] = pvr_records

    # Save CSV and JSON
    df_cal = pd.DataFrame(csv_rows)
    df_cal.to_csv(RESULTS_DIR / "calibration_results.csv", index=False)
    with open(RESULTS_DIR / "calibration_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    # Generate Figure and Markdown Summary
    generate_calibration_figure(
        th_over,
        z_over,
        z_wgf_stable,
        z_wgf_unstable,
        gc_var_records,
        nig_z_trajectories,
        pvr_curves,
    )
    write_calibration_markdown(summary_data)
    print(f"Calibration appendix complete in {time.perf_counter() - t0:.2f}s.")


def generate_calibration_figure(
    th_over: np.ndarray,
    z_over: np.ndarray,
    z_wgf_stable: np.ndarray,
    z_wgf_unstable: np.ndarray,
    gc_var_records: list,
    nig_z_trajectories: dict,
    pvr_curves: dict,
) -> None:
    """Create 4-panel Calibration Appendix figure (figures/fig_calibration.{pdf,png})."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    # Panel A (top-left): Gaussian control overshoot & WGF stability boundary
    ax = axes[0, 0]
    t_grid = np.arange(len(th_over))
    ax.plot(t_grid[:80], th_over[:80], "b-", lw=1.8, label="EFP-ULA bank mean $\\bar{\\theta}_t$ ($h=0.05, \\alpha=0.1$)")
    ax.plot(t_grid[:80], z_over[:80], "g--", lw=1.8, label="EFP-ULA coordinate $z_t$ ($h=0.05, \\alpha=0.1$)")
    ax.plot(np.arange(len(z_wgf_stable)), z_wgf_stable, color="#ff7f0e", ls="-.", lw=1.5, label="WGF stable ($h = 0.18 < 2/(1+c)$)")
    ax.plot(np.arange(25), z_wgf_unstable[:25], color="#d62728", ls=":", lw=1.5, label="WGF unstable ($h = 0.21 > 2/(1+c)$)")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_ylim(-1.8, 1.8)
    ax.set_xlabel("Iteration $t$")
    ax.set_ylabel("State value")
    ax.set_title("(A) Gaussian Control ($c=9$): Overshoot & WGF Stability")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    # Panel B (top-right): Gaussian control finite-bank stationary variance vs closed form
    ax = axes[0, 1]
    Ns_fine = np.linspace(1.0, 16.0, 200)
    c_val = 9.0
    jensen_curve = [gaussian_control_jensen_var(n_v, c_val) for n_v in Ns_fine]
    h01_curve = [gaussian_control_wgf_stationary_var(n_v, c_val, 0.01) for n_v in Ns_fine]
    h05_curve = [gaussian_control_wgf_stationary_var(n_v, c_val, 0.05) for n_v in Ns_fine]
    ax.plot(Ns_fine, jensen_curve, "k--", lw=1.5, label="Exact $q_N$ ($h \\to 0$): $1 - c/[N(1+c)]$")
    ax.plot(Ns_fine, h01_curve, "b-", lw=1.5, label="Closed-form WGF ($h = 0.01$)")
    ax.plot(Ns_fine, h05_curve, "r-.", lw=1.5, label="Closed-form WGF ($h = 0.05$)")
    for rec in gc_var_records:
        col = "b" if rec["h"] == 0.01 else "r"
        mk = "o" if rec["h"] == 0.01 else "s"
        lbl = f"Empirical WGF ($h={rec['h']}$)" if rec["N"] == 1 else None
        ax.scatter([rec["N"]], [rec["var_stat_emp"]], c=col, marker=mk, s=45, zorder=5, label=lbl)
    ax.axhline(1.0, color="gray", ls=":", lw=1.2, label="True $Q^\\star$ variance ($= 1$)")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlabel("Bank size $N$")
    ax.set_ylabel("Stationary one-particle variance $\\mathrm{Var}(\\theta^{(j)})$")
    ax.set_title("(B) Finite-Bank Variance & Jensen Bias ($c=9$)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    # Panel C (bottom-left): Appendix H.3 NIG CLT distribution of sqrt(T)(z_T - z*) at lambda = 4
    ax = axes[1, 0]
    z_hist_4, cf_4 = nig_z_trajectories[4.0]
    T_nig = z_hist_4.shape[1]
    scaled_err_4 = np.sqrt(float(T_nig)) * (z_hist_4[:, -1] - cf_4["z_star"])
    ax.hist(scaled_err_4, bins=40, density=True, color="#1f77b4", alpha=0.35, edgecolor="#1f77b4", label="Empirical $\\sqrt{T}(z_T - z^\\star)$ (2,500 reps)")
    x_grid = np.linspace(scaled_err_4.min() * 1.1, scaled_err_4.max() * 1.1, 300)
    sd_th = math.sqrt(cf_4["Sigma_a"])
    pdf_th = (1.0 / (math.sqrt(2.0 * math.pi) * sd_th)) * np.exp(-0.5 * (x_grid / sd_th) ** 2)
    ax.plot(x_grid, pdf_th, "r-", lw=2.0, label=f"Prop. H.2 $\\mathcal{{N}}(0, \\Sigma_a)$ ($\\Sigma_a = {cf_4['Sigma_a']:.4f}$)")
    ax.set_xlabel("$\\sqrt{T}(z_T - z^\\star)$ at $T = 4,000$")
    ax.set_ylabel("Density")
    ax.set_title("(C) Appendix H.3 ($\\lambda = 4, N = 1$): CLT Asymptotic Law")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    # Panel D (bottom-right): Persistence vs restarts on Exp. 1 separated target (N = 1)
    ax = axes[1, 1]
    styles_pvr = {
        "persistent_r1": ("#1f77b4", "o", "-", "Persistent ($r = 1$, $\\alpha_t = 2/(t+20)$)"),
        "constant_gain_r1": ("#2ca02c", "^", "--", "Persistent ($r = 1$, constant $\\alpha$)"),
        "restarted_r1": ("#d62728", "s", "-.", "Prior-restarted ($r = 1$)"),
        "restarted_r4": ("#9467bd", "d", ":", "Prior-restarted ($r = 4$)"),
    }
    for scheme, (col, mk, ls, lbl) in styles_pvr.items():
        ckpts, meds, q25s, q75s, root_V = pvr_curves[("separated", 1, scheme)]
        ax.plot(ckpts, meds, color=col, marker=mk, ls=ls, lw=1.8, label=lbl)
        ax.fill_between(ckpts, q25s, q75s, color=col, alpha=0.15)
        if root_V > 0:
            ax.axhline(root_V, color=col, ls=":", lw=1.0, alpha=0.75)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1250, 2500, 5000, 10000, 20000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FixedFormatter(["1.25k", "2.5k", "5k", "10k", "20k"]))
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Outer iterations $t$")
    ax.set_ylabel("$V(z_t) = D_L(z_t, z^\\star)$")
    ax.set_title("(D) Persistence vs. Prior Restarts (Separated, $N = 1$)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_calibration.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig_calibration.png", bbox_inches="tight")
    plt.close(fig)


def write_calibration_markdown(summary_data: dict) -> None:
    """Write results/calibration_summary.md."""
    lines = ["# Calibration Appendix — Summary Tables and Closed-Form Checks\n"]

    # 1. Shared-noise identity
    lines.append("## 1. Shared-Noise Identity (`EFP-ULA` at $\\alpha_t \\equiv 1$ vs Full-Empirical `WGF`)\n")
    lines.append("| Target | Bank Size $N$ | Steps | Max Relative Particle Difference $\\|\\boldsymbol\\theta^{\\mathrm{EFP-ULA}}_T - \\boldsymbol\\theta^{\\mathrm{WGF}}_T\\|_2 / \\|\\boldsymbol\\theta^{\\mathrm{WGF}}_T\\|_2$ |")
    lines.append("|---|---:|---:|---|")
    for r in summary_data["shared_noise"]:
        lines.append(f"| {r['target']} | {r['N']} | {r['steps']} | `{r['rel_diff']:.3e}` |")

    # 2. Frozen-target ULA bias
    lines.append("\n## 2. Frozen-Target ULA Feature Bias ($z = z^\\star$, `smooth` Target)\n")
    lines.append("| Step Size $h$ | Relative Feature Mean Bias $\\|\\hat\\mu_{\\mathrm{ULA}}(h) - z^\\star\\|_\\infty / \\|z^\\star\\|_\\infty$ |")
    lines.append("|---:|---|")
    for r in summary_data["ula_frozen"]:
        lines.append(f"| {r['h']:.4f} | `{r['rel_feature_bias']:.4e}` |")

    # 3. Appendix H.3 NIG calibration
    lines.append("\n## 3. Closed-Form Theory Check: Appendix H.3 (NIG Prior, $N = 1$, Hold/Refresh, 2,500 Replicates)\n")
    lines.append(
        "- **Hold/Refresh Rejection Sampler Parameters**: $a_0 = 7.0, \\kappa_0 = 14.0, \\beta_0 = 1.0, \\nu_0 = 0.0$, "
        "and Gamma proposal rate $\\rho = 5.0$ ($r \\sim \\mathrm{Gamma}(2a_0, \\rho)$, $x \\sim \\mathcal{N}(0, \\kappa_0^{-1})$, "
        "envelope $\\log u < -\\beta_0 r^2 + \\rho r + \\eta c_0 r e^{-x^2/2} - (\\rho + c_0\\eta)^2/(4\\beta_0)$ with $\\eta = \\lambda/z$ and $c_0 = (2\\pi)^{-1/2}$).\n"
    )
    lines.append("| $\\lambda$ | $z^\\star$ (Quad) | $\\bar z_T$ (Emp) | $E_{Q^\\star}[\\sigma^{-2}]$ Closed Form $(a_0+\\lambda/2)/\\beta_0$ | $E_{Q^\\star}[\\sigma^{-2}]$ (Quad) | $E_{Q_{z_T}}[\\sigma^{-2}]$ (Emp $\\pm$ s.e.) | Bayes / $N=1$ WGF & 2026 $(a_0+1/2)/\\beta_0$ | CLT $\\Sigma_a$ (Exact) | CLT $\\Sigma_a$ (Emp) |")
    lines.append("|---:|---|---|---|---|---|---|---|---|")
    for r in summary_data["nig_h3"]:
        lines.append(
            f"| {r['lam']:.1f} | {r['z_star']:.6f} | {r['z_T_mean']:.6f} | "
            f"**{r['e_inv_sigma2_exact']:.4f}** | {r['e_inv_sigma2_quad']:.4f} | "
            f"{r['e_inv_sigma2_emp']:.4f} $\\pm$ {r['e_inv_sigma2_se']:.4f} | "
            f"{r['e_inv_sigma2_bayes_wgf_2026']:.4f} | {r['Sigma_a_exact']:.5f} | {r['Sigma_a_emp']:.5f} |"
        )

    # 4. Gaussian control
    gc = summary_data["gaussian_control"]
    lines.append("\n## 4. Gaussian Control ($J(Q) = \\frac{c}{2}\\|E_Q\\theta - b\\|^2 + \\mathrm{KL}(Q\\|\\mathcal N(0,I))$, $c = 9, b = 0$)\n")
    lines.append(f"- **WGF Stability Boundary** ($\\alpha = 1$): $h_{{\\max}} = 2/(1+c) = {gc['h_max_wgf']:.4f}$")
    lines.append(f"- **Constant-Gain EFP-ULA Stability Boundary** ($\\alpha = 0.1$): $h_{{\\max}} = 2(2-\\alpha)/(2-\\alpha+\\alpha c) = {gc['h_max_efp_alpha0.1']:.6f}$")
    lines.append(f"- **Displaced-Start Overshoot Test Vector** ($c=9, h=0.05, \\alpha=0.1, \\bar\\theta_0=z_0=1$): `{gc['overshoot_test_vector']}` (exact: `[1.0, 0.5, 0.0475, -0.3417625]`)\n")
    lines.append("| Bank Size $N$ | Step Size $h$ | Exact Stationary Variance $\\mathrm{Var}_{\\mathrm{stat}}(\\theta^{(j)})$ | Empirical Variance | $h \\to 0$ Limit ($q_N$ Variance $1 - c/[N(1+c)]$) |")
    lines.append("|---:|---:|---|---|---|")
    for r in gc["variance_records"]:
        lines.append(
            f"| {r['N']} | {r['h']:.2f} | {r['var_stat_exact']:.6f} | {r['var_stat_emp']:.6f} | {r['jensen_limit_h0']:.6f} |"
        )

    # 5. Persistence vs Restarts
    lines.append("\n## 5. Persistence vs. Prior Restarts (`hold/refresh` Kernel $K_z = \\frac{1}{2}I + \\frac{1}{2}Q_z$, $T = 20,000$)\n")
    lines.append("| Target | $N$ | Scheme | Inner Steps $r$ | Final $V(z_T)$ (mean $\\pm$ sd) | Asymptotic Restarted Root $D_L(z_r^\\star, z^\\star)$ |")
    lines.append("|---|---:|---|---:|---|---|")
    for r in summary_data["persistence_vs_restarts"]:
        lines.append(
            f"| {r['target']} | {r['N']} | `{r['scheme']}` | {r['r']} | "
            f"`{r['V_final_mean']:.3e}` $\\pm$ `{r['V_final_sd']:.2e}` | `{r['V_asymptotic_root']:.3e}` |"
        )

    with open(RESULTS_DIR / "calibration_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
