"""Run McLatchie2026 (Joint HMC-DA and Joint HMC-MEADS on Theta^N, N=32)
for T=20,000 sweeps on MILE Stage I Fold 0 across seeds [11, 29, 47],
evaluating checkpoints every 1,000 steps to compare directly against EFP.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.core import bank_log_mu_hat
from pro_efp.kernels import current_step_size, update_dual_averaging
from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    _init_mile_da,
    make_mile_seed_keys,
    score_predictions_from_log_c14_draws,
)
from pro_efp.mile_data import prepare_stage1_fold
from pro_efp.mile_outer import (
    build_frozen_cert_and_pred_samplers,
    evaluate_seed_run_checkpoints_and_predictions,
    make_fold_primitives,
    summarize_and_rank_configurations,
)

RESULTS_DIR = Path("results/mile")


def build_mclatchie_runners(
    model: RegularizedHorseshoeLogisticModel,
    prims: Dict[str, Any],
    X_test: np.ndarray,
    m: int = 32,
    L_f: int = 2,
    warmup_steps: int = 1000,
    checkpoint_every: int = 1000,
):
    X_f32 = jnp.asarray(model.X, dtype=jnp.float32)
    X_te_f32 = jnp.asarray(X_test, dtype=jnp.float32)
    signs = model.signs
    P_diag = model.P_diag
    P_inv_sqrt = model.P_inv_sqrt
    log_tau0 = model.log_tau0
    log_s2_f32 = np.float32(model.log_s2)
    intercept_var = model.intercept_var
    log_prior_const = model._log_prior_const
    c = model.c
    p = model.p
    n = model.n
    n_te = X_test.shape[0]
    meads_stats_fast = prims["meads_stats_fast"]

    def fast64_U_and_grad(th):
        a = th[:, 0]
        u = th[:, 1 : 1 + p]
        ell = th[:, 1 + p : 1 + 2 * p]
        ltau = th[:, 1 + 2 * p]
        x_tau = ltau - log_tau0

        ell_f32 = ell.astype(jnp.float32)
        ltau_f32 = ltau.astype(jnp.float32)
        two_lt_lj = np.float32(2.0) * (ltau_f32[:, None] + ell_f32)
        log_th2 = log_s2_f32 + two_lt_lj - jnp.logaddexp(log_s2_f32, two_lt_lj)
        tilde_h_f32 = jnp.exp(np.float32(0.5) * log_th2)
        w_shrink_f32 = jax.nn.sigmoid(log_s2_f32 - two_lt_lj)
        beta_f32 = u.astype(jnp.float32) * tilde_h_f32

        lp_a = -0.5 * (a * a) / intercept_var
        lp_u = -0.5 * jnp.sum(u * u, axis=1)
        lp_ell = jnp.sum(
            ell_f32 - jax.nn.softplus(np.float32(2.0) * ell_f32),
            axis=1,
            dtype=jnp.float64,
        )
        lp_tau = x_tau - jax.nn.softplus(2.0 * x_tau)
        lp = log_prior_const + lp_a + lp_u + lp_ell + lp_tau

        v = a[:, None] + jnp.matmul(
            beta_f32, X_f32.T, precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
        sv = signs[None, :] * v
        lphi = -jax.nn.softplus(-sv)
        omphi = jax.nn.sigmoid(-sv)
        lmu = bank_log_mu_hat(lphi)
        U_N = -jnp.sum(lp) - (float(m) * c) * jnp.sum(lmu)

        ratios = jnp.exp(lphi - lmu[None, :])
        g_v = (c * ratios) * signs[None, :] * omphi
        g_a = -a / intercept_var + jnp.sum(g_v, axis=1)
        g_beta_f32 = jnp.matmul(
            g_v.astype(jnp.float32), X_f32, precision=jax.lax.Precision.HIGHEST
        )
        g_u = -u + (g_beta_f32 * tilde_h_f32).astype(jnp.float64)
        bw_f32 = g_beta_f32 * beta_f32 * w_shrink_f32
        g_ell = (-jnp.tanh(ell_f32) + bw_f32).astype(jnp.float64)
        g_tau = -jnp.tanh(x_tau) + jnp.sum(bw_f32, axis=1, dtype=jnp.float64)
        gU = -jnp.concatenate([g_a[:, None], g_u, g_ell, g_tau[:, None]], axis=1)
        return U_N, gU, lphi, lmu, a, beta_f32

    @jax.jit
    def run_da_chunk(th_c, U_c, gU_c, lphi_c, lmu_c, a_c, beta_c, da_c, k_c, t_offset):
        def body(i, carry):
            th, U, gU, lphi, lmu, a_b, beta_b, da, key, mu_sum, te_sum, acc_sum, n_acc = carry
            t_glob = t_offset + i
            adapt_active = t_glob < warmup_steps
            eps = current_step_size(da, adapt_active)
            key, k_mom, k_acc = jax.random.split(key, 3)
            xi = jax.random.normal(k_mom, shape=th.shape, dtype=jnp.float64)
            p_init = xi * P_inv_sqrt[None, :]
            th_l, mom_l, gU_l, U_l, lp_l, lmu_l, a_l, beta_l = (
                th,
                p_init,
                gU,
                U,
                lphi,
                lmu,
                a_b,
                beta_b,
            )
            for _ in range(L_f):
                mom_half = mom_l - 0.5 * eps * gU_l
                th_l = th_l + eps * (mom_half * P_diag[None, :])
                U_l, gU_l, lp_l, lmu_l, a_l, beta_l = fast64_U_and_grad(th_l)
                mom_l = mom_half - 0.5 * eps * gU_l
            kin_c = 0.5 * jnp.sum((p_init * p_init) * P_diag[None, :])
            kin_p = 0.5 * jnp.sum((mom_l * mom_l) * P_diag[None, :])
            log_a = (U + kin_c) - (U_l + kin_p)
            acc = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < acc
            th_n = jnp.where(accepted, th_l, th)
            U_n = jnp.where(accepted, U_l, U)
            gU_n = jnp.where(accepted, gU_l, gU)
            lphi_n = jnp.where(accepted, lp_l, lphi)
            lmu_n = jnp.where(accepted, lmu_l, lmu)
            a_n = jnp.where(accepted, a_l, a_b)
            beta_n = jnp.where(accepted, beta_l, beta_b)
            da_n = update_dual_averaging(
                da, acc, 0.8, active=adapt_active, gamma=0.15, t0=20.0
            )
            v_te = a_n[:, None] + jnp.matmul(
                beta_n, X_te_f32.T, precision=jax.lax.Precision.HIGHEST
            ).astype(jnp.float64)
            p_te = jnp.mean(jax.nn.sigmoid(v_te), axis=0)
            return (
                th_n,
                U_n,
                gU_n,
                lphi_n,
                lmu_n,
                a_n,
                beta_n,
                da_n,
                key,
                mu_sum + jnp.exp(lmu_n),
                te_sum + p_te,
                acc_sum + acc,
                n_acc + accepted.astype(jnp.int32),
            )

        init = (
            th_c,
            U_c,
            gU_c,
            lphi_c,
            lmu_c,
            a_c,
            beta_c,
            da_c,
            k_c,
            jnp.zeros((n,), dtype=jnp.float64),
            jnp.zeros((n_te,), dtype=jnp.float64),
            jnp.float64(0.0),
            jnp.int32(0),
        )
        return jax.lax.fori_loop(0, checkpoint_every, body, init)

    @jax.jit
    def run_meads_chunk(th_c, mom_c, U_c, gU_c, lphi_c, lmu_c, a_c, beta_c, k_c, t_offset):
        def body(i, carry):
            th, mom, U, gU, lphi, lmu, a_b, beta_b, key, mu_sum, te_sum, acc_sum, n_acc, eps_sum = carry
            t_glob = t_offset + i + 1
            ps_f32, eps_f32, rho_f32 = meads_stats_fast(
                th.astype(jnp.float32), (-gU).astype(jnp.float32), t_glob
            )
            sig_b = ps_f32.astype(jnp.float64)[None, :]
            eps = eps_f32.astype(jnp.float64)
            rho = rho_f32.astype(jnp.float64)
            key, k_mom, k_acc = jax.random.split(key, 3)
            xi = jax.random.normal(k_mom, shape=th.shape, dtype=jnp.float64)
            u_ref = rho * mom + jnp.sqrt(jnp.maximum(1.0 - rho * rho, 0.0)) * xi
            th_l, mom_l, gU_l, U_l, lp_l, lmu_l, a_l, beta_l = (
                th,
                u_ref,
                gU,
                U,
                lphi,
                lmu,
                a_b,
                beta_b,
            )
            for _ in range(L_f):
                mom_half = mom_l - 0.5 * eps * (sig_b * gU_l)
                th_l = th_l + eps * (sig_b * mom_half)
                U_l, gU_l, lp_l, lmu_l, a_l, beta_l = fast64_U_and_grad(th_l)
                mom_l = mom_half - 0.5 * eps * (sig_b * gU_l)
            kin_c = 0.5 * jnp.sum(u_ref * u_ref)
            kin_p = 0.5 * jnp.sum(mom_l * mom_l)
            log_a = (U + kin_c) - (U_l + kin_p)
            acc = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < acc
            th_n = jnp.where(accepted, th_l, th)
            mom_n = jnp.where(accepted, mom_l, -u_ref)
            U_n = jnp.where(accepted, U_l, U)
            gU_n = jnp.where(accepted, gU_l, gU)
            lphi_n = jnp.where(accepted, lp_l, lphi)
            lmu_n = jnp.where(accepted, lmu_l, lmu)
            a_n = jnp.where(accepted, a_l, a_b)
            beta_n = jnp.where(accepted, beta_l, beta_b)
            v_te = a_n[:, None] + jnp.matmul(
                beta_n, X_te_f32.T, precision=jax.lax.Precision.HIGHEST
            ).astype(jnp.float64)
            p_te = jnp.mean(jax.nn.sigmoid(v_te), axis=0)
            return (
                th_n,
                mom_n,
                U_n,
                gU_n,
                lphi_n,
                lmu_n,
                a_n,
                beta_n,
                key,
                mu_sum + jnp.exp(lmu_n),
                te_sum + p_te,
                acc_sum + acc,
                n_acc + accepted.astype(jnp.int32),
                eps_sum + eps,
            )

        init = (
            th_c,
            mom_c,
            U_c,
            gU_c,
            lphi_c,
            lmu_c,
            a_c,
            beta_c,
            k_c,
            jnp.zeros((n,), dtype=jnp.float64),
            jnp.zeros((n_te,), dtype=jnp.float64),
            jnp.float64(0.0),
            jnp.int32(0),
            jnp.float64(0.0),
        )
        return jax.lax.fori_loop(0, checkpoint_every, body, init)

    return fast64_U_and_grad, run_da_chunk, run_meads_chunk


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    f0 = prepare_stage1_fold(fold=0, mode="full")
    model = RegularizedHorseshoeLogisticModel(f0["X_train"], f0["y_train"])
    prims = make_fold_primitives(model, f0["X_test"])
    samplers = build_frozen_cert_and_pred_samplers(model, prims)

    m = 32
    L_f = 2
    T = 20000
    checkpoint_every = 1000
    n_chunks = T // checkpoint_every
    fit_seeds = [11, 29, 47]
    split_seed = 2026

    fast64_U_and_grad, run_da_chunk, run_meads_chunk = build_mclatchie_runners(
        model, prims, f0["X_test"], m=m, L_f=L_f, warmup_steps=1000, checkpoint_every=checkpoint_every
    )

    all_results: Dict[str, Any] = {}

    for method_label, mode in [
        ("McLatchie2026-HMC-DA (N=32, L_f=2)", "da"),
        ("McLatchie2026-HMC-MEADS (N=32, L_f=2)", "meads"),
    ]:
        print(f"\n=== Running {method_label} on Fold 0 across seeds {fit_seeds} ===", flush=True)
        seed_runs: Dict[int, Dict[str, Any]] = {}
        for s in fit_seeds:
            k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, 0, s)
            k_mom, k_loop = jax.random.split(k_fit)
            w_0 = jax.random.normal(k_bank, shape=(m, model.d), dtype=jnp.float64)
            th = model.white_to_theta(w_0)
            mom = jax.random.normal(k_mom, shape=(m, model.d), dtype=jnp.float64)
            U, gU, lphi, lmu, a_b, beta_b = fast64_U_and_grad(th)
            da = _init_mile_da(0.025)

            chunk_mu_means: List[np.ndarray] = []
            chunk_te_means: List[np.ndarray] = []
            cks: List[Dict[str, Any]] = []
            cum_el = 0.0

            for c_idx in range(n_chunks):
                t_c0 = time.perf_counter()
                t_offset = jnp.int32(c_idx * checkpoint_every)
                if mode == "da":
                    th, U, gU, lphi, lmu, a_b, beta_b, da, k_loop, mu_s, te_s, acc_s, n_acc = (
                        run_da_chunk(th, U, gU, lphi, lmu, a_b, beta_b, da, k_loop, t_offset)
                    )
                    jax.block_until_ready(mu_s)
                    eps_val = float(current_step_size(da, (c_idx + 1) * checkpoint_every < 1000))
                else:
                    th, mom, U, gU, lphi, lmu, a_b, beta_b, k_loop, mu_s, te_s, acc_s, n_acc, eps_s = (
                        run_meads_chunk(th, mom, U, gU, lphi, lmu, a_b, beta_b, k_loop, t_offset)
                    )
                    jax.block_until_ready(mu_s)
                    eps_val = float(eps_s) / float(checkpoint_every)

                cum_el += time.perf_counter() - t_c0
                mu_mean_c = np.asarray(mu_s, dtype=np.float64) / float(checkpoint_every)
                te_mean_c = np.asarray(te_s, dtype=np.float64) / float(checkpoint_every)
                chunk_mu_means.append(mu_mean_c)
                chunk_te_means.append(te_mean_c)

                # Trailing-half pooling over chunks [start_c .. c_idx]
                start_c = (c_idx + 1) // 2
                z_ck = np.mean(chunk_mu_means[start_c : c_idx + 1], axis=0)
                z_ck = np.clip(z_ck, 1e-300, 1.0)
                lz_ck = np.log(z_ck)
                step_now = (c_idx + 1) * checkpoint_every
                cks.append(
                    {
                        "step": int(step_now),
                        "fit_elapsed_s": float(cum_el),
                        "evals": int(m + step_now * m * L_f),
                        "log_z": lz_ck,
                        "z": z_ck,
                        "mean_accept": float(acc_s) / float(checkpoint_every),
                        "accepted_sweeps_in_chunk": int(n_acc),
                        "step_size_eps": eps_val,
                    }
                )

            # Native particle-cloud prediction over trailing half (steps 10,001..20,000)
            p_te_cloud = np.clip(np.mean(chunk_te_means[n_chunks // 2 :], axis=0), 1e-15, 1.0 - 1e-15)
            cloud_scores = score_predictions_from_log_c14_draws(
                np.log(p_te_cloud)[None, :], f0["y_test"]
            )

            run_dict = {
                "config_name": method_label,
                "kernel": method_label,
                "fold": 0,
                "fit_seed": int(s),
                "N": int(m),
                "K": int(L_f),
                "T": int(T),
                "status": "completed",
                "z_final": cks[-1]["z"],
                "log_z_final": cks[-1]["log_z"],
                "fit_elapsed_s": float(cks[-1]["fit_elapsed_s"]),
                "fit_evals": int(cks[-1]["evals"]),
                "mean_accept": float(np.mean([c["mean_accept"] for c in cks])),
                "terminal_chunk_accept": float(cks[-1]["mean_accept"]),
                "terminal_chunk_accepted_sweeps": int(cks[-1]["accepted_sweeps_in_chunk"]),
                "cloud_predictions": {
                    "nll_pooled": float(cloud_scores["nll_pooled"]),
                    "nll_c13": float(cloud_scores["nll_c13"]),
                    "nll_c14": float(cloud_scores["nll_c14"]),
                },
                "pred_key": k_pred,
                "checkpoints": cks,
            }
            eval_out = evaluate_seed_run_checkpoints_and_predictions(
                seed_run=run_dict,
                samplers=samplers,
                y_test=f0["y_test"],
                num_checkpoints_in_family=len(cks),
            )
            seed_runs[s] = eval_out
            print(
                f"  Seed {s}: fit={run_dict['fit_elapsed_s']:.1f}s, "
                f"mean_acc={run_dict['mean_accept']:.4f}, "
                f"term_chunk_acc={run_dict['terminal_chunk_accept']:.4f} ({run_dict['terminal_chunk_accepted_sweeps']}/1000), "
                f"min_G_hat={min(c['certificate']['G_hat'] for c in eval_out['checkpoint_certificates']):.6f}, "
                f"term_G_hat={eval_out['checkpoint_certificates'][-1]['certificate']['G_hat']:.6f}, "
                f"cloud_NLL={run_dict['cloud_predictions']['nll_pooled']:.4f}, "
                f"tilt_NLL={eval_out['predictions']['nll_pooled']:.4f}",
                flush=True,
            )
        all_results[method_label] = seed_runs

    ranking = summarize_and_rank_configurations(all_results)

    # Serialize summary JSON
    serializable = {"ranking": ranking, "methods": {}}
    for m_label, s_dict in all_results.items():
        serializable["methods"][m_label] = {}
        for s, r in s_dict.items():
            serializable["methods"][m_label][str(s)] = {
                "fit_elapsed_s": r["fit_elapsed_s"],
                "mean_accept": r["mean_accept"],
                "terminal_chunk_accept": r["terminal_chunk_accept"],
                "terminal_chunk_accepted_sweeps": r["terminal_chunk_accepted_sweeps"],
                "cloud_predictions": r["cloud_predictions"],
                "tilt_predictions": {
                    "nll_pooled": r["predictions"]["nll_pooled"],
                    "nll_c13": r["predictions"]["nll_c13"],
                    "nll_c14": r["predictions"]["nll_c14"],
                },
                "checkpoints": [
                    {
                        "step": c["step"],
                        "mean_accept": r["checkpoints"][i]["mean_accept"],
                        "accepted_sweeps_in_chunk": r["checkpoints"][i]["accepted_sweeps_in_chunk"],
                        "step_size_eps": r["checkpoints"][i]["step_size_eps"],
                        "G_hat": c["certificate"]["G_hat"],
                        "U_G_simultaneous_ci": c["certificate"]["U_G_simultaneous_ci"],
                        "R_hat": c["certificate"]["R_hat"],
                        "rhat_median": c["certificate"]["rhat_median"],
                        "status": c["certificate"]["status"],
                    }
                    for i, c in enumerate(r["checkpoint_certificates"])
                ],
            }

    out_path = RESULTS_DIR / "mile_outer_mclatchie_hmc.json"
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
