"""13-minute razor-sharp frozen-Q_{z_bar} stationarity & burn-in trace diagnostic (Seed 0):
  1. Checks exact two-start convergence: corr(z_bar_prior, z_bar_bayesinit) and D_L.
  2. Runs K=8 chains for 6,000 sweeps on frozen Q_{z_bar} from:
       (A) Prior Pi initialization
       (B) Block-EFP N=32 final bank initialization
     logging (log_q, psi, lpri, ||U||, window test NLL, window D_L) every 500 sweeps!
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import json
from pathlib import Path
import time

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.kernels import bipartite_grid_and_gauge_sweep_pro, hmc_step_pro_tilt
from pro_efp.movielens.model import (
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    log_prior,
    ordinal_all_class_probs,
    ordinal_prob_from_scores,
    sample_prior,
)


OUT_DIR = Path("results/movielens/seed0")


def _d_l(u: np.ndarray, z: np.ndarray) -> float:
    r = np.maximum(u, 1e-300) / np.maximum(z, 1e-4)
    return float(np.mean(r - 1.0 - np.log(r)))


def main() -> None:
    t0 = time.perf_counter()
    ds = load_movielens_1m(seed=0)
    tr, va, te = build_train_val_test_edges(ds)
    hp = json.loads((OUT_DIR / "phase0_map.json").read_text())["selected_hyperparams"]
    prior = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])

    mm = np.load(OUT_DIR / "map_and_metric.npz")
    sigma_metric = OrdinalParams(
        a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
        b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
        U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
        V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
    )

    # 1. Exact two-start agreement between Prior-init and Bayes-10-init Block-EFP N=32
    z_pri = np.load(OUT_DIR / "block_efp_N32_T20k_lam1.npz")["z_bar"]
    z_bay = np.load(OUT_DIR / "block_efp_N32_T20k_lam1_bayesinit.npz")["z_bar"]
    corr_2s = float(np.corrcoef(z_pri, z_bay)[0, 1])
    rmse_2s = float(np.sqrt(np.mean((z_pri - z_bay) ** 2)))
    dl_2s = _d_l(z_bay, z_pri)
    print(
        f"=== Two-Start Fixed-Point Convergence (Prior-init vs Bayes-10-init) ===\n"
        f"  corr(z_bar_prior, z_bar_bayesinit) = {corr_2s:.6f}\n"
        f"  RMSE(z_bar_prior, z_bar_bayesinit) = {rmse_2s:.6e}\n"
        f"  D_L(z_bar_bayesinit, z_bar_prior)  = {dl_2s:.4e}",
        flush=True,
    )

    # 2. Frozen-Q_{z_bar} 6,000-sweep trace (K=8) from Prior Pi vs Block-EFP N=32 final bank
    K = 8
    inv_z = jnp.asarray(1.0 / np.maximum(z_pri, 1e-4), dtype=jnp.float64)
    eps_fixed = jnp.float64(float(json.loads((OUT_DIR / "block_efp_N32_T20k_lam1.json").read_text())["eps_frozen"]))

    @jax.jit
    def run_500_sweeps(th_k: OrdinalParams, key: jax.Array, step_offset: jnp.ndarray):
        def sweep_body(carry, local_i):
            th_c, sum_p_c, sum_P_te_c, n_acc_c = carry
            step_i = step_offset + local_i
            do_grid = ((step_i + 1) % 4) == 0
            k_h, k_g = jr.split(jr.fold_in(key, local_i))
            ks_h = jr.split(k_h, K)
            ks_g = jr.split(k_g, K)

            def one_chain(_, inp):
                th1, kh1, kg1 = inp
                th_h, psi_h, lpri_h, m_h, p_h, _, ap = hmc_step_pro_tilt(
                    th1, inv_z, sigma_metric, eps_fixed, tr, prior, kh1, n_leapfrog=4
                )
                def do_g(args):
                    th_g, _, p_g, _ = bipartite_grid_and_gauge_sweep_pro(
                        args[0], args[1], args[2], inv_z, tr, prior, kg1, n_grid=96, grid_chunk=48, n_haar_cols=2
                    )
                    return th_g, jnp.sum(p_g * inv_z), log_prior(th_g, prior), p_g

                th_f, psi_f, lpri_f, p_f = jax.lax.cond(
                    do_grid, do_g, lambda x: (x[0], psi_h, lpri_h, x[2]), (th_h, m_h, p_h)
                )
                return None, (th_f, psi_f, lpri_f, p_f, ap)

            _, (th_n, psi_n, lpri_n, p_n, ap_n) = jax.lax.scan(one_chain, None, (th_c, ks_h, ks_g))

            # Record window stats on last 100 sweeps of each 500-sweep window (every 5 sweeps -> 20*8 = 160 draws)
            rec = (local_i >= 400) & ((local_i % 5) == 0)

            def add_rec(args):
                sp, spt, cnt, th_in, p_in = args
                def eval_te(acc, th1):
                    return acc + ordinal_all_class_probs(latent_scores(th1, te), sigma0=prior.sigma0), None
                P_te_k, _ = jax.lax.scan(eval_te, jnp.zeros((te.n, 5), dtype=jnp.float64), th_in)
                return sp + jnp.mean(p_in, axis=0), spt + (P_te_k / float(K)), cnt + jnp.int64(1)

            sp_n, spt_n, cnt_n = jax.lax.cond(
                rec, add_rec, lambda x: (x[0], x[1], x[2]), (sum_p_c, sum_P_te_c, n_acc_c, th_n, p_n)
            )
            return (th_n, sp_n, spt_n, cnt_n), (psi_n, lpri_n, jnp.mean(ap_n))

        (th_f, sp_f, spt_f, cnt_f), (psis, lpris, aps) = jax.lax.scan(
            sweep_body,
            (th_k, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.zeros((te.n, 5), dtype=jnp.float64), jnp.int64(0)),
            jnp.arange(500),
        )
        return th_f, sp_f / cnt_f, spt_f / cnt_f, psis[-1], lpris[-1], jnp.mean(aps)

    bk = np.load(OUT_DIR / "block_efp_N32_T20k_lam1_bank.npz")
    th_bank0 = OrdinalParams(
        a=jnp.asarray(bk["a"][:K], dtype=jnp.float64),
        b=jnp.asarray(bk["b"][:K], dtype=jnp.float64),
        U=jnp.asarray(bk["U"][:K], dtype=jnp.float64),
        V=jnp.asarray(bk["V"][:K], dtype=jnp.float64),
    )
    th_prior0 = sample_prior(jr.key(888_001), ds.I, ds.J, prior, batch=K)

    traces = {}
    for start_name, th0 in [("prior_init", th_prior0), ("efp_bank_init", th_bank0)]:
        print(f"\n=== Frozen-Q_zbar 6,000-sweep trace ({start_name}, K={K}, eps={float(eps_fixed):.4f}) ===", flush=True)
        th = th0
        rows = []
        root_k = jr.key(900_000 if start_name == "prior_init" else 950_000)
        for w_i in range(12):  # 12 * 500 = 6,000 sweeps
            th, mu_w, P_te_w, psi_end, lpri_end, ap_w = run_500_sweeps(th, jr.fold_in(root_k, w_i), jnp.int32(w_i * 500))
            jax.block_until_ready(ap_w)
            mu_np = np.asarray(mu_w, dtype=np.float64)
            P_np = np.asarray(P_te_w, dtype=np.float64)
            psi_np = np.asarray(psi_end, dtype=np.float64)
            lpri_np = np.asarray(lpri_end, dtype=np.float64)
            lq_np = psi_np + lpri_np
            nll_w = float(-np.mean(np.log(np.maximum(P_np[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
            exp_r = P_np @ np.arange(1.0, 6.0)
            rmse_w = float(np.sqrt(np.mean((exp_r - ds.test_y) ** 2)))
            gap_w = _d_l(mu_np, z_pri)
            u_norm = float(np.mean(np.linalg.norm(np.asarray(th.U), axis=(1, 2))))
            sw = (w_i + 1) * 500
            row = {
                "sweep": sw,
                "psi_mean": float(np.mean(psi_np)),
                "psi_std": float(np.std(psi_np)),
                "lpri_mean": float(np.mean(lpri_np)),
                "log_q_mean": float(np.mean(lq_np)),
                "log_q_std": float(np.std(lq_np)),
                "u_norm": u_norm,
                "hmc_acc": float(ap_w),
                "window_gap_dl": gap_w,
                "window_test_nll": nll_w,
                "window_test_rmse": rmse_w,
            }
            rows.append(row)
            print(
                f"  [{start_name}] sweep={sw:4d} | psi={row['psi_mean']:9.1f} lpri={row['lpri_mean']:9.1f} "
                f"log_q={row['log_q_mean']:9.1f}(±{row['log_q_std']:5.1f}) | ||U||={u_norm:6.2f} | "
                f"D_L={gap_w:.3e} | testNLL={nll_w:.5f} RMSE={rmse_w:.4f} | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        traces[start_name] = rows

    out = {
        "two_start_z_bar": {
            "corr": corr_2s,
            "rmse": rmse_2s,
            "d_l_bayes_vs_prior": dl_2s,
        },
        "traces": traces,
        "wall_seconds": time.perf_counter() - t0,
    }
    (OUT_DIR / "cert" / "frozen_qz_trace_diagnostic.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== Frozen-Q_zbar Diagnostic COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
