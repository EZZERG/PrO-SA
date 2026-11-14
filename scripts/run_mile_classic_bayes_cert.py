"""Fit classic Bayes posterior Pi_n(d theta) proportional to prod_{i=1}^n Phi_i(theta) Pi(d theta)
on MILE Stage I (Folds 0-4, seeds [11, 29, 47]), compute the induced training predictive vector
    z_Bayes = E_{theta ~ Pi_n}[Phi(theta)],
and evaluate its PrO fixed-point certificate G_hat(z_Bayes), U_G(z_Bayes), and R_hat(z_Bayes)
under the tilted distribution Q_{z_Bayes} using the exact same frozen-target evaluator as EFP.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.kernels import current_step_size, update_dual_averaging
from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    _bank_ordinary_bayes_log_post_and_grad_raw,
    _decode_intercept_and_beta_raw,
    _init_mile_da,
    compute_split_rhat_and_ess,
    make_mile_seed_keys,
    score_predictions_from_log_c14_draws,
)
from pro_efp.mile_data import prepare_stage1_fold
from pro_efp.mile_outer import (
    build_frozen_cert_and_pred_samplers,
    compute_extended_certificate,
    make_fold_primitives,
)

RESULTS_DIR = Path("results/mile")


def build_classic_bayes_sampler(
    model: RegularizedHorseshoeLogisticModel,
    X_test: np.ndarray,
    K_chains: int = 8,
    B_warmup: int = 150,
    M_samples: int = 200,
    L_f: int = 3,
    ghmc_rho: float = 0.9,
):
    """Exact OrdinaryBayes sampler from src/pro_efp/mile.py, augmented to also return
    training log_phi_draws so we can compute z_Bayes = E_{theta ~ Pi_n}[Phi(theta)].
    """
    p = model.p
    X = model.X
    signs = model.signs
    X_te = jnp.asarray(X_test, dtype=jnp.float64)
    P_diag = model.P_diag
    P_inv_sqrt = model.P_inv_sqrt
    log_tau0 = model.log_tau0
    total_steps = B_warmup + M_samples

    @jax.jit
    def _scan_ob(th_init, mom_init, lp_init, glp_init, lphi_init, da_init, loop_key):
        step_keys = jax.random.split(loop_key, total_steps)

        def step_fn(carry, sk, adapt_active: bool):
            th_c, mom_c, lp_c, glp_c, lphi_c, da_c, cum_evals = carry
            steps = jnp.clip(current_step_size(da_c, adapt_active), 1e-4, 0.10)
            eps = steps[:, None]

            k_noise, k_u = jax.random.split(sk)
            xi = jax.random.normal(k_noise, shape=th_c.shape, dtype=jnp.float64)
            mom_plus = ghmc_rho * mom_c + math.sqrt(max(1.0 - ghmc_rho * ghmc_rho, 0.0)) * (
                P_inv_sqrt[None, :] * xi
            )

            def lf_body(lf_carry, _):
                th_l, mom_l, glp_l, _, _ = lf_carry
                mom_half = mom_l + 0.5 * eps * glp_l
                th_next = th_l + eps * (P_diag[None, :] * mom_half)
                lp_next, glp_next, lphi_next = _bank_ordinary_bayes_log_post_and_grad_raw(
                    th_next, X, signs, log_tau0, p
                )
                mom_next = mom_half + 0.5 * eps * glp_next
                return (th_next, mom_next, glp_next, lp_next, lphi_next), None

            (th_prop, mom_prop, glp_prop, lp_prop, lphi_prop), _ = jax.lax.scan(
                lf_body, (th_c, mom_plus, glp_c, lp_c, lphi_c), None, length=L_f
            )

            kin_curr = 0.5 * jnp.sum((mom_plus * mom_plus) * P_diag[None, :], axis=1)
            kin_prop = 0.5 * jnp.sum((mom_prop * mom_prop) * P_diag[None, :], axis=1)
            log_alpha = (lp_prop - kin_prop) - (lp_c - kin_curr)
            acc = jnp.where(
                jnp.isnan(log_alpha),
                0.0,
                jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
            )
            u = jax.random.uniform(k_u, shape=(K_chains,), dtype=jnp.float64)
            accepted = u < acc

            th_n = jnp.where(accepted[:, None], th_prop, th_c)
            mom_n = jnp.where(accepted[:, None], mom_prop, -mom_plus)
            lp_n = jnp.where(accepted, lp_prop, lp_c)
            glp_n = jnp.where(accepted[:, None], glp_prop, glp_c)
            lphi_n = jnp.where(accepted[:, None], lphi_prop, lphi_c)
            da_n = update_dual_averaging(
                da_c, acc, 0.65, active=adapt_active, gamma=0.15, t0=20.0
            )

            evals_n = cum_evals + jnp.int64(K_chains * L_f)
            return (th_n, mom_n, lp_n, glp_n, lphi_n, da_n, evals_n), acc

        init_carry = (
            th_init,
            mom_init,
            lp_init,
            glp_init,
            lphi_init,
            da_init,
            jnp.int64(K_chains),
        )

        def warmup_body(t_idx, carry):
            new_carry, _ = step_fn(carry, step_keys[t_idx], True)
            return new_carry

        post_warmup_carry = jax.lax.fori_loop(0, B_warmup, warmup_body, init_carry)

        def sample_body(carry, sk):
            new_carry, acc = step_fn(carry, sk, False)
            th_n = new_carry[0]
            lp_n = new_carry[2]
            lphi_n = new_carry[4]
            a_n, beta_n, _, _ = _decode_intercept_and_beta_raw(th_n, p)
            v_te = a_n[:, None] + jnp.matmul(beta_n, X_te.T)
            log_p_c14_te = -jax.nn.softplus(-v_te)
            return new_carry, (lphi_n, log_p_c14_te, a_n, th_n[:, -1], lp_n, acc)

        final_carry, hist = jax.lax.scan(
            sample_body, post_warmup_carry, step_keys[B_warmup:]
        )
        return final_carry[-1], current_step_size(final_carry[5], False), hist

    return _scan_ob


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    split_seed = 2026
    fit_seeds = [11, 29, 47]
    folds = [0, 1, 2, 3, 4]

    configs = [
        {
            "name": "OrdinaryBayes (Standard: K=8, B=150, M=200, L_f=3)",
            "K_chains": 8,
            "B_warmup": 150,
            "M_samples": 200,
            "L_f": 3,
            "init_step": 0.025,
        },
        {
            "name": "OrdinaryBayes (Long: K=32, B=500, M=500, L_f=3)",
            "K_chains": 32,
            "B_warmup": 500,
            "M_samples": 500,
            "L_f": 3,
            "init_step": 0.025,
        },
    ]

    all_out: Dict[str, Any] = {"configs": {}}
    for cfg in configs:
        all_out["configs"][cfg["name"]] = {"per_fold": {}, "summary_fold0": {}, "summary_5fold": {}}

    for fold in folds:
        print(f"\n================ FOLD {fold} ================", flush=True)
        f_data = prepare_stage1_fold(fold=fold, mode="full")
        model = RegularizedHorseshoeLogisticModel(f_data["X_train"], f_data["y_train"])
        prims = make_fold_primitives(model, f_data["X_test"])
        samplers = build_frozen_cert_and_pred_samplers(model, prims)
        sample_cert_and_test = samplers["sample_cert_and_test"]

        for cfg in configs:
            cfg_name = cfg["name"]
            K_chains = cfg["K_chains"]
            B_warmup = cfg["B_warmup"]
            M_samples = cfg["M_samples"]
            L_f = cfg["L_f"]
            init_step = cfg["init_step"]

            ob_runner = build_classic_bayes_sampler(
                model=model,
                X_test=f_data["X_test"],
                K_chains=K_chains,
                B_warmup=B_warmup,
                M_samples=M_samples,
                L_f=L_f,
            )

            fold_seed_records: Dict[str, Any] = {}
            for s in fit_seeds:
                t0 = time.perf_counter()
                k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
                k_mom, k_loop = jax.random.split(k_fit)

                w_0 = jax.random.normal(k_bank, shape=(K_chains, model.d), dtype=jnp.float64)
                th_0 = model.white_to_active_theta(w_0)
                mom_0 = (
                    jax.random.normal(k_mom, shape=(K_chains, model.d), dtype=jnp.float64)
                    * model.P_inv_sqrt[None, :]
                )
                lp0, glp0, lphi0 = model.bank_ordinary_bayes_log_post_and_grad(th_0)
                da_0 = _init_mile_da(jnp.full((K_chains,), init_step, dtype=jnp.float64))

                total_evals, adapted_steps, (lphi_h, te_lp_h, a_h, ltau_h, lp_h, acc_h) = (
                    ob_runner(th_0, mom_0, lp0, glp0, lphi0, da_0, k_loop)
                )
                jax.block_until_ready(lphi_h)
                fit_el = time.perf_counter() - t0

                # Shape (K_chains, M_samples, n_train)
                lphi_post = np.asarray(jnp.swapaxes(lphi_h, 0, 1), dtype=np.float64)
                te_post = np.asarray(jnp.swapaxes(te_lp_h, 0, 1), dtype=np.float64)
                a_post = np.asarray(jnp.swapaxes(a_h, 0, 1), dtype=np.float64)
                ltau_post = np.asarray(jnp.swapaxes(ltau_h, 0, 1), dtype=np.float64)
                lp_post = np.asarray(jnp.swapaxes(lp_h, 0, 1), dtype=np.float64)
                acc_post = float(np.mean(np.asarray(acc_h, dtype=np.float64)))

                # Estimate z_Bayes = E_{theta ~ Pi_n}[Phi(theta)]
                lphi_flat = lphi_post.reshape(-1, model.n)
                log_z_bayes = logsumexp(lphi_flat, axis=0) - math.log(float(lphi_flat.shape[0]))
                z_bayes = np.exp(log_z_bayes)

                # Classic Bayes posterior predictive NLL on test fold
                bayes_pred = score_predictions_from_log_c14_draws(te_post, f_data["y_test"])

                # Evaluate Q_{z_Bayes} using the independent frozen-target sampler
                t_c0 = time.perf_counter()
                ev_key = jax.random.PRNGKey(80000 + fold * 10000 + s * 100 + K_chains)
                phi_q_draws, te_q_draws = sample_cert_and_test(
                    jnp.asarray(log_z_bayes, dtype=jnp.float64), ev_key
                )
                jax.block_until_ready(phi_q_draws)
                cert_el = time.perf_counter() - t_c0

                phi_q_np = np.asarray(phi_q_draws, dtype=np.float64)
                te_q_np = np.asarray(te_q_draws, dtype=np.float64)

                # Evaluate certificate with both single-checkpoint (m=1) and 20-checkpoint family (m=20)
                cert_m20 = compute_extended_certificate(
                    z=z_bayes, phi_draws=phi_q_np, num_checkpoints_in_family=20
                )
                cert_m1 = compute_extended_certificate(
                    z=z_bayes, phi_draws=phi_q_np, num_checkpoints_in_family=1
                )
                tilt_pred = score_predictions_from_log_c14_draws(te_q_np, f_data["y_test"])

                rhat_a, ess_a = compute_split_rhat_and_ess(a_post)
                rhat_tau, ess_tau = compute_split_rhat_and_ess(ltau_post)
                rhat_lp, ess_lp = compute_split_rhat_and_ess(lp_post)

                print(
                    f"  [{cfg_name}] Fold {fold} Seed {s}: "
                    f"G_hat(z_Bayes)={cert_m20['G_hat']:.6f}, "
                    f"U_G_sim(m=20)={cert_m20['U_G_simultaneous_ci']:.6f}, "
                    f"R_hat={cert_m20['R_hat']:.6f}, "
                    f"z_min={float(z_bayes.min()):.4f}, "
                    f"Bayes_NLL={bayes_pred['nll_pooled']:.4f} (C14={bayes_pred['nll_c14']:.4f}), "
                    f"Q_z_NLL={tilt_pred['nll_pooled']:.4f} (C14={tilt_pred['nll_c14']:.4f})",
                    flush=True,
                )

                fold_seed_records[str(s)] = {
                    "fit_elapsed_s": float(fit_el),
                    "cert_elapsed_s": float(cert_el),
                    "mean_accept": acc_post,
                    "adapted_step_mean": float(np.mean(np.asarray(adapted_steps))),
                    "z_min": float(np.min(z_bayes)),
                    "z_median": float(np.median(z_bayes)),
                    "z_max": float(np.max(z_bayes)),
                    "bayes_diagnostics": {
                        "rhat_intercept": rhat_a,
                        "ess_intercept": ess_a,
                        "rhat_log_tau": rhat_tau,
                        "ess_log_tau": ess_tau,
                        "rhat_log_post": rhat_lp,
                        "ess_log_post": ess_lp,
                    },
                    "certificate_m20": cert_m20,
                    "certificate_m1": cert_m1,
                    "classic_bayes_predictions": {
                        "nll_pooled": float(bayes_pred["nll_pooled"]),
                        "nll_c13": float(bayes_pred["nll_c13"]),
                        "nll_c14": float(bayes_pred["nll_c14"]),
                        "patient_nll": bayes_pred["patient_nll"].tolist(),
                        "prob_c14": bayes_pred["prob_c14"].tolist(),
                    },
                    "induced_tilt_Q_z_predictions": {
                        "nll_pooled": float(tilt_pred["nll_pooled"]),
                        "nll_c13": float(tilt_pred["nll_c13"]),
                        "nll_c14": float(tilt_pred["nll_c14"]),
                        "patient_nll": tilt_pred["patient_nll"].tolist(),
                        "prob_c14": tilt_pred["prob_c14"].tolist(),
                    },
                }

            all_out["configs"][cfg_name]["per_fold"][str(fold)] = fold_seed_records

        gc.collect()
        jax.clear_caches()

    # Compute Fold 0 and 5-Fold summaries
    for cfg in configs:
        cfg_name = cfg["name"]
        pf = all_out["configs"][cfg_name]["per_fold"]

        # Fold 0 summary across 3 seeds
        f0_seeds = pf["0"]
        gh_f0 = [f0_seeds[str(s)]["certificate_m20"]["G_hat"] for s in fit_seeds]
        ugs_f0 = [f0_seeds[str(s)]["certificate_m20"]["U_G_simultaneous_ci"] for s in fit_seeds]
        rh_f0 = [f0_seeds[str(s)]["certificate_m20"]["R_hat"] for s in fit_seeds]
        bnll_f0 = [f0_seeds[str(s)]["classic_bayes_predictions"]["nll_pooled"] for s in fit_seeds]
        bc14_f0 = [f0_seeds[str(s)]["classic_bayes_predictions"]["nll_c14"] for s in fit_seeds]
        qnll_f0 = [f0_seeds[str(s)]["induced_tilt_Q_z_predictions"]["nll_pooled"] for s in fit_seeds]
        qc14_f0 = [f0_seeds[str(s)]["induced_tilt_Q_z_predictions"]["nll_c14"] for s in fit_seeds]

        all_out["configs"][cfg_name]["summary_fold0"] = {
            "G_hat_mean": float(np.mean(gh_f0)),
            "G_hat_se": float(np.std(gh_f0, ddof=1) / math.sqrt(3.0)),
            "U_G_sim_m20_mean": float(np.nanmean(ugs_f0)),
            "U_G_sim_m20_se": float(np.nanstd(ugs_f0, ddof=1) / math.sqrt(3.0)),
            "R_hat_mean": float(np.mean(rh_f0)),
            "R_hat_se": float(np.std(rh_f0, ddof=1) / math.sqrt(3.0)),
            "classic_bayes_nll_pooled_mean": float(np.mean(bnll_f0)),
            "classic_bayes_nll_pooled_se": float(np.std(bnll_f0, ddof=1) / math.sqrt(3.0)),
            "classic_bayes_nll_c14_mean": float(np.mean(bc14_f0)),
            "induced_tilt_Q_z_nll_pooled_mean": float(np.mean(qnll_f0)),
            "induced_tilt_Q_z_nll_pooled_se": float(np.std(qnll_f0, ddof=1) / math.sqrt(3.0)),
            "induced_tilt_Q_z_nll_c14_mean": float(np.mean(qc14_f0)),
        }

        # 5-fold summary across all 15 runs (and pooled 399 patients)
        gh_all = []
        ugs_all = []
        rh_all = []
        b_pat_nlls = []
        q_pat_nlls = []
        y_all = []

        for fold in folds:
            f_data = prepare_stage1_fold(fold=fold, mode="full")
            y_all.append(f_data["y_test"])
            f_rec = pf[str(fold)]
            for s in fit_seeds:
                gh_all.append(f_rec[str(s)]["certificate_m20"]["G_hat"])
                ugs_all.append(f_rec[str(s)]["certificate_m20"]["U_G_simultaneous_ci"])
                rh_all.append(f_rec[str(s)]["certificate_m20"]["R_hat"])
            b_pat_fold = np.mean(
                [np.asarray(f_rec[str(s)]["classic_bayes_predictions"]["patient_nll"]) for s in fit_seeds],
                axis=0,
            )
            q_pat_fold = np.mean(
                [np.asarray(f_rec[str(s)]["induced_tilt_Q_z_predictions"]["patient_nll"]) for s in fit_seeds],
                axis=0,
            )
            b_pat_nlls.append(b_pat_fold)
            q_pat_nlls.append(q_pat_fold)

        y_cat = np.concatenate(y_all)
        b_cat = np.concatenate(b_pat_nlls)
        q_cat = np.concatenate(q_pat_nlls)
        c13_m = y_cat == 0
        c14_m = y_cat == 1

        all_out["configs"][cfg_name]["summary_5fold"] = {
            "G_hat_mean": float(np.mean(gh_all)),
            "G_hat_se": float(np.std(gh_all, ddof=1) / math.sqrt(len(gh_all))),
            "U_G_sim_m20_mean": float(np.nanmean(ugs_all)),
            "R_hat_mean": float(np.mean(rh_all)),
            "R_hat_se": float(np.std(rh_all, ddof=1) / math.sqrt(len(rh_all))),
            "classic_bayes_nll_pooled": float(np.mean(b_cat)),
            "classic_bayes_nll_se": float(np.std(b_cat, ddof=1) / math.sqrt(len(b_cat))),
            "classic_bayes_nll_c13": float(np.mean(b_cat[c13_m])),
            "classic_bayes_nll_c14": float(np.mean(b_cat[c14_m])),
            "induced_tilt_Q_z_nll_pooled": float(np.mean(q_cat)),
            "induced_tilt_Q_z_nll_se": float(np.std(q_cat, ddof=1) / math.sqrt(len(q_cat))),
            "induced_tilt_Q_z_nll_c13": float(np.mean(q_cat[c13_m])),
            "induced_tilt_Q_z_nll_c14": float(np.mean(q_cat[c14_m])),
        }

    out_path = RESULTS_DIR / "mile_classic_bayes_certificate.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
