#!/usr/bin/env python3
"""Compare exact G(z_bar_t) against:
  1. Independent NRPT estimated dual certificate G_hat_cert(z_bar_t) (plug-in & 2-panel split)
  2. Zero-extra-cost online particle-mean estimators along STRIDE's trajectory:
       - Instantaneous particle mean:  lam * D_L(m_hat_t, z_bar_t)
       - Trailing-window particle mean: lam * D_L(m_bar_{[2t/3,t)}, z_bar_t)  (plug-in & 2-half split)
       - Lagged/decoupled online mean:  lam * D_L(m_bar_{[2t/3,t)}, z_bar_{[t/2,2t/3)})
  3. Non-mixing stress test (STRIDE-ULA N=1): shows online particle mean suffers severe
     optimism bias when the chain is mode-trapped, whereas the independent dual certificate
     accurately detects the true duality gap.

Saves:
  - `results/paper_plots/theoph/duality_gap_estimators.csv`
  - `results/paper_plots/theoph/duality_gap_estimators_stress.csv`
  - `figures/paper_plots/theoph/exp_theoph_duality_gap_estimators.{pdf,png}`
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr

from paper_plots.style import (
    DATA_ROOT,
    FULL_WIDTH_W,
    METHOD_NAME,
    PALETTE,
    apply_icml_style,
    labels_dict,
    save_figure,
    style_axes,
    update_manifest,
)
from pro_efp.exp_theoph import (
    EVAL_SEEDS,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.metrics import bregman_div_from_log_np, theoph_evaluate_tilt_metrics_batched
from pro_efp.models import TheophModel
from pro_efp.theoph_pt_efp import (
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    eval_phi_tilde_only_zeta_theoph,
    inf_ghmc_step_theoph,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)

OUT_DIR = DATA_ROOT / "theoph"
SEEDS_10 = tuple(EVAL_SEEDS)  # 10..19
DENSE_CKPTS = (
    10, 20, 35, 50, 75, 100, 150, 200, 300, 500, 750, 1000,
    1500, 2000, 3000, 5000, 7500, 10000, 15000, 20000,
)
CERT_CKPTS = {20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000}


def make_nrpt_dual_certifier(
    model: TheophModel,
    d_blend: np.ndarray,
    n_ladders: int = 256,
    n_rungs: int = 4,
    n_warmup: int = 150,
    n_keep: int = 1_000,
):
    """Independent parallel DEO-NRPT-GHMC dual certificate estimator sampling directly from Q_z."""
    K = int(n_ladders)
    R = int(n_rungs)
    n_obs = int(model.n)
    lam = float(model.lam)
    taus = jnp.asarray([0.0, 0.22, 0.58, 1.0], dtype=jnp.float64)
    d_j = jnp.maximum(jnp.asarray(d_blend, dtype=jnp.float64), 0.0)
    om_init = 1.0 / jnp.sqrt(1.0 + taus[:, None] * d_j[None, :])
    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (K, R))
    lad_rows = jnp.arange(K, dtype=jnp.int32)[:, None]

    def _cert_one(log_z_target: jnp.ndarray, root_key: jax.Array):
        z_tilde = jnp.exp(log_z_target - model._log_norm_phi)
        z_safe = jnp.maximum(z_tilde, 1e-4)
        inv_z = (lam / float(n_obs)) / z_safe

        k_init, k_p, k_w, k_pr = jr.split(root_key, 4)
        zeta0 = jr.normal(k_init, shape=(K, R, 3), dtype=jnp.float64)
        p0 = jr.normal(k_p, shape=(K, R, 3), dtype=jnp.float64)
        le0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

        def _deo_step(zeta, p, le, step_i, k_step, adapt: bool):
            k_r0, k_mv, k_sw = jr.split(k_step, 3)
            z_r0 = jr.normal(k_r0, shape=(K, 3), dtype=jnp.float64)
            zeta = zeta.at[:, 0, :].set(z_r0)
            eps_r = jnp.exp(le)

            phi_r0 = jax.vmap(lambda z1: eval_phi_tilde_only_zeta_theoph(z1, model))(z_r0)
            psi_r0 = jnp.sum(inv_z[None, :] * phi_r0, axis=-1)

            def _move_lad(z_act, p_act, kl):
                ks = jr.split(kl, R - 1)
                return jax.vmap(
                    lambda z1, p1, tr_, er_, om_, k1: inf_ghmc_step_theoph(
                        z1, p1, inv_z, tr_, er_, om_, k1, model, l_lf=5, gamma_mom=0.0, step_jitter=0.15
                    ),
                    in_axes=(0, 0, 0, 0, 0, 0),
                )(z_act, p_act, taus[1:], eps_r[1:], om_init[1:], ks)

            z_act_n, p_act_n, psi_act_n, phi_act_n, acc_act_n = jax.vmap(_move_lad)(
                zeta[:, 1:, :], p[:, 1:, :], jr.split(k_mv, K)
            )
            zeta_m = jnp.concatenate([zeta[:, :1, :], z_act_n], axis=1)
            p_m = jnp.concatenate([p[:, :1, :], p_act_n], axis=1)
            psi_m = jnp.concatenate([psi_r0[:, None], psi_act_n], axis=1)
            phi_m = jnp.concatenate([phi_r0[:, None, :], phi_act_n], axis=1)
            acc_r = jnp.concatenate([jnp.ones((1,), dtype=jnp.float64), jnp.mean(acc_act_n, axis=0)])

            parity = (step_i % 2).astype(jnp.int32)
            active = ((pair_idx % 2) == parity)[None, :]
            dtau = (taus[1:] - taus[:-1])[None, :]
            dpsi = psi_m[:, :-1] - psi_m[:, 1:]
            log_a = dtau * dpsi
            sw_p = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            u = jr.uniform(k_sw, shape=(K, R - 1), dtype=jnp.float64)
            do_sw = active & (u < sw_p)
            idx = base_idx
            idx = jnp.where(jnp.pad(do_sw, ((0, 0), (0, 1))), base_idx + 1, idx)
            idx = jnp.where(jnp.pad(do_sw, ((0, 0), (1, 0))), base_idx - 1, idx)
            zeta_n = zeta_m[lad_rows, idx]
            p_n = p_m[lad_rows, idx]
            phi_cold = phi_m[lad_rows, idx][:, R - 1, :]

            if adapt:
                eta = 0.08 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 25.0)
                le_n = jnp.clip(le + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
            else:
                le_n = le
            return zeta_n, p_n, le_n, phi_cold

        def _warm_body(c, i):
            z, p, le = c
            zn, pn, len_, _ = _deo_step(z, p, le, i, jr.fold_in(k_w, i), True)
            return (zn, pn, len_), None

        (zw, pw, lew), _ = jax.lax.scan(_warm_body, (zeta0, p0, le0), jnp.arange(n_warmup, dtype=jnp.int64))

        def _prod_body(c, i):
            z, p, s_phi = c
            zn, pn, _, phi_c = _deo_step(z, p, lew, i + n_warmup, jr.fold_in(k_pr, i), False)
            return (zn, pn, s_phi + phi_c), None

        (_, _, sum_phi), _ = jax.lax.scan(
            _prod_body, (zw, pw, jnp.zeros((K, n_obs), dtype=jnp.float64)), jnp.arange(n_keep, dtype=jnp.int64)
        )
        half = K // 2
        mu_A = jnp.mean(sum_phi[:half], axis=0) / float(n_keep)
        mu_B = jnp.mean(sum_phi[half:], axis=0) / float(n_keep)
        return jnp.stack([
            jnp.log(jnp.maximum(mu_A, 1e-300)) + model._log_norm_phi,
            jnp.log(jnp.maximum(mu_B, 1e-300)) + model._log_norm_phi,
        ], axis=0)

    return jax.jit(_cert_one)


def _two_panel_gap(lmu_A: np.ndarray, lmu_B: np.ndarray, lz: np.ndarray, lam: float) -> Tuple[float, float]:
    lmu_all = logsumexp(np.stack([lmu_A, lmu_B], axis=0), axis=0) - math.log(2.0)
    gp = lam * bregman_div_from_log_np(lmu_all, lz)
    gA = lam * bregman_div_from_log_np(lmu_A, lz)
    gB = lam * bregman_div_from_log_np(lmu_B, lz)
    g_split = 2.0 * gp - 0.5 * (gA + gB)
    return float(gp), float(g_split)


def run_experiments(cert_chains: int = 256, cert_steps: int = 1_000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t_all = time.perf_counter()
    model, _, ref, pre = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    lam = float(model.lam)
    d_blend = build_theoph_diag_precond(model)["d_blend"]
    cert_fn = make_nrpt_dual_certifier(
        model, d_blend, n_ladders=cert_chains, n_rungs=4, n_warmup=150, n_keep=cert_steps
    )

    rows: List[Dict[str, Any]] = []
    stress_rows: List[Dict[str, Any]] = []

    for N in (1, 32):
        print(f"\n=== Bateman STRIDE (N={N}, 10 seeds, T=20k) + Online & NRPT Dual Certificates ===", flush=True)
        t0 = time.perf_counter()
        cell_seed = 7000 + N
        keys_b = make_theoph_seed_keys_pt(cell_seed, SEEDS_10)
        cfg = TheophPTEFPConfig(
            n_cold=N, n_rungs=4, n_iters=20_000, l_lf=5, n_inner=1,
            gamma_mom=0.0, step_jitter=0.15, adapt_ladder=True, n_ladder_rounds=5,
            lam_ramp_frac=0.10, adapt_frac=0.40, gain_c=2.0, gain_beta=1.0, gain_b=500.0,
        )
        single_fn = make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=DENSE_CKPTS, return_online_mu=True)
        out = jax.jit(jax.vmap(single_fn))(keys_b)
        jax.block_until_ready(out["log_z_pr_ckpts"])
        print(f"  [STRIDE N={N}] 10-seed trajectory done in {time.perf_counter()-t0:.1f}s", flush=True)

        lz_pr = np.asarray(out["log_z_pr_ckpts"], dtype=np.float64)       # (10, C, n)
        lz_raw = np.asarray(out["log_z_raw_ckpts"], dtype=np.float64)     # (10, C, n)
        lz_lag = np.asarray(out["log_z_lag_ckpts"], dtype=np.float64)     # (10, C, n)
        lmu_inst = np.asarray(out["log_mu_inst_ckpts"], dtype=np.float64) # (10, C, n)
        lmu_pr = np.asarray(out["log_mu_pr_ckpts"], dtype=np.float64)     # (10, C, n)
        lmu_A = np.asarray(out["log_mu_pr_A_ckpts"], dtype=np.float64)    # (10, C, n)
        lmu_B = np.asarray(out["log_mu_pr_B_ckpts"], dtype=np.float64)    # (10, C, n)
        del out

        S_cnt, C_cnt, n_obs = lz_pr.shape
        t_q = time.perf_counter()
        ms_pr = theoph_evaluate_tilt_metrics_batched(lz_pr.reshape(S_cnt * C_cnt, n_obs), ref, pre)
        ms_lag = theoph_evaluate_tilt_metrics_batched(lz_lag.reshape(S_cnt * C_cnt, n_obs), ref, pre)
        print(f"  [STRIDE N={N}] Exact 3D quadrature done in {time.perf_counter()-t_q:.1f}s", flush=True)

        # Independent NRPT dual certificate at CERT_CKPTS across all 10 seeds
        t_c = time.perf_counter()
        cert_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
        cert_root = jr.PRNGKey(550_000 + N * 100)
        ck_list = [ci for ci, c in enumerate(DENSE_CKPTS) if c in CERT_CKPTS]
        keys_c = jr.split(cert_root, S_cnt * len(ck_list))
        ki = 0
        for si in range(S_cnt):
            for ci in ck_list:
                pan = np.asarray(cert_fn(jnp.asarray(lz_pr[si, ci], dtype=jnp.float64), keys_c[ki]), dtype=np.float64)
                cert_map[(si, ci)] = _two_panel_gap(pan[0], pan[1], lz_pr[si, ci], lam)
                ki += 1
        print(f"  [STRIDE N={N}] NRPT dual cert ({ki} tilts, K={cert_chains}x{cert_steps}) done in {time.perf_counter()-t_c:.1f}s", flush=True)

        for si, seed in enumerate(SEEDS_10):
            for ci, ck in enumerate(DENSE_CKPTS):
                m = ms_pr[si * C_cnt + ci]
                m_l = ms_lag[si * C_cnt + ci]
                g_inst = lam * bregman_div_from_log_np(lmu_inst[si, ci], lz_pr[si, ci])
                g_inst_raw = lam * bregman_div_from_log_np(lmu_inst[si, ci], lz_raw[si, ci])
                g_trail, g_trail_split = _two_panel_gap(lmu_A[si, ci], lmu_B[si, ci], lz_pr[si, ci], lam)
                # Verify plug-in matches full lmu_pr
                g_trail_exact = lam * bregman_div_from_log_np(lmu_pr[si, ci], lz_pr[si, ci])
                g_lag_est = lam * bregman_div_from_log_np(lmu_pr[si, ci], lz_lag[si, ci])
                g_cert_plug, g_cert_split = cert_map.get((si, ci), (float("nan"), float("nan")))

                rows.append(dict(
                    N=int(N), seed=int(seed), checkpoint=int(ck),
                    G_exact=float(m["G"]),
                    J_gap=float(m["J_gap"]),
                    kl_fwd=float(m["kl_fwd"]),
                    kl_rev=float(m["kl_rev"]),
                    S_exact=float(m["S"]),
                    G_cert_plug=float(g_cert_plug),
                    G_cert_split=float(g_cert_split),
                    G_online_inst=float(g_inst),
                    G_online_inst_raw=float(g_inst_raw),
                    G_online_trail=float(g_trail_exact),
                    G_online_trail_split=float(g_trail_split),
                    G_exact_lag=float(m_l["G"]),
                    G_online_lag=float(g_lag_est),
                ))

            # Record T=20k summary row for stress comparison
            ci_end = C_cnt - 1
            m_end = ms_pr[si * C_cnt + ci_end]
            cp, cs = cert_map[(si, ci_end)]
            stress_rows.append(dict(
                method=f"STRIDE (N={N})",
                seed=int(seed),
                G_exact=float(m_end["G"]),
                G_cert_plug=float(cp),
                G_cert_split=float(cs),
                G_online_trail=float(lam * bregman_div_from_log_np(lmu_pr[si, ci_end], lz_pr[si, ci_end])),
                G_online_inst=float(lam * bregman_div_from_log_np(lmu_inst[si, ci_end], lz_pr[si, ci_end])),
            ))

    # --- Stress test: Non-mixing STRIDE-ULA (N=1) across the same 10 seeds ---
    print("\n=== Stress Test: Non-Mixing STRIDE-ULA (N=1, 10 seeds, T=20k) ===", flush=True)
    t_u = time.perf_counter()
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(7001, list(SEEDS_10), 1, model)
    fn_u = get_batched_recursion_runner_theoph(model, 1, 20_000, kernel_type="ula", gain_type="efp")
    out_u = fn_u(
        th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
        jnp.float64(2.0), jnp.float64(500.0), jnp.float64(1.0),
        jnp.float64(0.0), jnp.float64(2.0 ** (-7)), jnp.float64(0.1),
    )
    lz_u_hist = np.asarray(out_u["log_z_hist"], dtype=np.float64)     # (10, T, n)
    lmu_u_hist = np.asarray(out_u["log_mu_hist"], dtype=np.float64)   # (10, T, n)
    del out_u

    t0_tail = (2 * 20_000) // 3
    n_tail = 20_000 - t0_tail
    lz_u_pr = logsumexp(lz_u_hist[:, t0_tail:, :], axis=1) - math.log(float(n_tail))
    lmu_u_pr = logsumexp(lmu_u_hist[:, t0_tail:, :], axis=1) - math.log(float(n_tail))
    lmu_u_inst = lmu_u_hist[:, -1, :]

    ms_u = theoph_evaluate_tilt_metrics_batched(lz_u_pr, ref, pre)
    keys_u = jr.split(jr.PRNGKey(660_001), len(SEEDS_10))
    for si, seed in enumerate(SEEDS_10):
        pan = np.asarray(cert_fn(jnp.asarray(lz_u_pr[si], dtype=jnp.float64), keys_u[si]), dtype=np.float64)
        cp, cs = _two_panel_gap(pan[0], pan[1], lz_u_pr[si], lam)
        g_tr = lam * bregman_div_from_log_np(lmu_u_pr[si], lz_u_pr[si])
        g_in = lam * bregman_div_from_log_np(lmu_u_inst[si], lz_u_pr[si])
        stress_rows.append(dict(
            method="STRIDE-ULA (N=1, trapped)",
            seed=int(seed),
            G_exact=float(ms_u[si]["G"]),
            G_cert_plug=float(cp),
            G_cert_split=float(cs),
            G_online_trail=float(g_tr),
            G_online_inst=float(g_in),
        ))
    print(f"  [STRIDE-ULA N=1] Done in {time.perf_counter()-t_u:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df_s = pd.DataFrame(stress_rows)
    df.to_csv(OUT_DIR / "duality_gap_estimators.csv", index=False)
    df_s.to_csv(OUT_DIR / "duality_gap_estimators_stress.csv", index=False)
    print(f"\n[SAVED] duality_gap_estimators.csv ({len(df)} rows) & stress ({len(df_s)} rows) in {time.perf_counter()-t_all:.1f}s", flush=True)
    return df, df_s


def make_plot(
    df: pd.DataFrame,
    df_s: pd.DataFrame,
    *,
    single_seed: int | None = None,
    method_name: str = METHOD_NAME,
) -> None:
    apply_icml_style()
    L = labels_dict(method_name)
    is_single = single_seed is not None
    df_use = df[df["seed"] == single_seed].copy() if is_single else df
    df_s_use = df_s[df_s["seed"] == single_seed].copy() if is_single else df_s
    seed_tag = f"seed {single_seed}" if is_single else "10 seeds"

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_WIDTH_W, 2.60),
        gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.98], wspace=0.28, left=0.075, right=0.985, top=0.77, bottom=0.18),
    )

    def _plot_panel(ax: plt.Axes, N_val: int, title: str) -> None:
        sub = df_use[df_use["N"] == N_val]

        def _ms(col: str):
            g = sub.dropna(subset=[col]).groupby("checkpoint")[col]
            xs = np.array(sorted(g.groups.keys()), dtype=np.float64)
            means = np.array([float(g.get_group(t).mean()) for t in xs])
            if is_single:
                ses = np.zeros_like(means)
            else:
                ses = np.array([float(g.get_group(t).std(ddof=1) / np.sqrt(len(g.get_group(t)))) for t in xs])
            return xs, means, ses

        # Exact curves
        for col, lab, c, ls, lw, zo in [
            ("G_exact", r"Exact $\mathcal{G}(\bar z_t)$", PALETTE["exact"], "-", 1.45, 7),
            ("J_gap", r"$J(Q_{\bar z_t}) - J(Q^\star)$", PALETTE["stride"], "--", 1.05, 4),
            ("kl_fwd", r"$\mathrm{KL}(Q_{\bar z_t} \Vert Q^\star)$", PALETTE["mfld"], "-.", 1.0, 3),
            ("kl_rev", r"$\mathrm{KL}(Q^\star \Vert Q_{\bar z_t})$", PALETTE["pp_mcmc"], ":", 1.05, 3),
        ]:
            xs, m, se = _ms(col)
            ax.plot(xs, m, label=lab, color=c, ls=ls, lw=lw, zorder=zo)
            if not is_single:
                lo = np.maximum(m - se, m * 0.30)
                ax.fill_between(xs, lo, m + se, color=c, alpha=0.10, lw=0, zorder=zo - 1)

        # Estimated dual certificate (independent NRPT on Q_{z_bar})
        xs_c, mc, sec = _ms("G_cert_plug")
        if is_single:
            ax.plot(
                xs_c, mc, "o", color="#009E73", mfc="white", mec="#009E73",
                ms=3.8, mew=1.0, zorder=9,
                label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$",
            )
        else:
            ax.errorbar(
                xs_c, mc, yerr=sec, fmt="o", color="#009E73", mfc="white", mec="#009E73",
                ms=3.6, mew=0.95, elinewidth=0.8, capsize=1.5, zorder=9,
                label=r"Est. dual cert. $\widehat{\mathcal{G}}_{\mathrm{cert}}$",
            )

        # Online trailing-window particle mean
        xs_tr, mtr, setr = _ms("G_online_trail")
        ax.plot(xs_tr, mtr, color="#CC79A7", ls="-", lw=1.20, marker="s", ms=2.2, markevery=2, zorder=8,
                label=r"Online trailing $\lambda D_L(\bar m_t, \bar z_t)$")
        if not is_single:
            ax.fill_between(xs_tr, np.maximum(mtr - setr, mtr * 0.3), mtr + setr, color="#CC79A7", alpha=0.13, lw=0, zorder=7)

        # Online instantaneous particle mean
        xs_in, min_, _ = _ms("G_online_inst")
        ax.plot(xs_in, min_, color="#8c564b", ls=":", lw=1.05, alpha=0.85, zorder=5,
                label=r"Online inst. $\lambda D_L(\hat m_t, \bar z_t)$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(9, 25000)
        ax.set_ylim(2e-5, 4e1)
        ax.set_xlabel(r"Iteration $t$")
        ax.set_title(title)
        style_axes(ax, ygrid=True)

    _plot_panel(axes[0], 1, f"(a) {L['stride']} ($N=1$, {seed_tag})")
    axes[0].set_ylabel("Divergence / gap (nats)")
    _plot_panel(axes[1], 32, f"(b) {L['stride']} ($N=32$, {seed_tag})")
    axes[1].tick_params(labelleft=False)

    # Panel C: Stress test bar chart at t=20k (Exact vs Dual Cert vs Online Trailing)
    ax_c = axes[2]
    m_order = [
        ("STRIDE (N=1)", f"{L['stride']}\n($N=1$)"),
        ("STRIDE (N=32)", f"{L['stride']}\n($N=32$)"),
        ("STRIDE-ULA (N=1, trapped)", f"{L['stride']}-ULA\n($N=1$, trapped)"),
    ]
    x = np.arange(len(m_order))
    w = 0.25
    bar_specs = [
        ("G_exact", "Exact $\\mathcal{G}$", PALETTE["exact"], -w),
        ("G_cert_plug", "Est. dual cert.", "#009E73", 0.0),
        ("G_online_trail", "Online trailing", "#CC79A7", w),
    ]
    for col, blab, bcol, dx in bar_specs:
        means, ses = [], []
        for mkey, _ in m_order:
            vals = df_s_use[df_s_use["method"] == mkey][col].to_numpy(dtype=np.float64)
            means.append(float(np.mean(vals)))
            ses.append(0.0 if is_single else float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        ax_c.bar(x + dx, means, width=w * 0.92, color=bcol, edgecolor="white", lw=0.4, label=blab, zorder=3)
        if not is_single:
            ax_c.errorbar(x + dx, means, yerr=ses, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.6, zorder=4)

    ax_c.set_yscale("log")
    ax_c.set_ylim(2e-5, 2e1)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([t for _, t in m_order], fontsize=5.2)
    ax_c.set_ylabel("Gap at $t=20$k (nats)")
    ax_c.set_title(f"(c) Mode-trap test ($t=20$k, {seed_tag})")
    style_axes(ax_c, ygrid=True)
    ax_c.legend(loc="upper left", fontsize=4.8, handlelength=1.1, borderpad=0.22, labelspacing=0.18)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=4, fontsize=5.1, frameon=False, columnspacing=1.0, handlelength=1.6)

    stem = f"exp_theoph_duality_gap_estimators_seed{single_seed}" if is_single else "exp_theoph_duality_gap_estimators"
    p = save_figure(fig, stem)
    update_manifest("figures", stem, {
        "pdf": str(p[0].relative_to(ROOT)),
        "png": str(p[1].relative_to(ROOT)),
        "data": "results/paper_plots/theoph/duality_gap_estimators.csv",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cert-chains", type=int, default=256)
    parser.add_argument("--cert-steps", type=int, default=1_000)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        df = pd.read_csv(OUT_DIR / "duality_gap_estimators.csv")
        df_s = pd.read_csv(OUT_DIR / "duality_gap_estimators_stress.csv")
    else:
        df, df_s = run_experiments(cert_chains=args.cert_chains, cert_steps=args.cert_steps)

    # Print crisp 10-seed numeric summary
    print("\n=== 10-SEED SUMMARY: STRIDE N=1 & N=32 (mean across seeds 10..19) ===")
    for N in (1, 32):
        sub = df[(df["N"] == N) & (df["checkpoint"].isin([100, 500, 1000, 2000, 5000, 10000, 20000]))]
        grp = sub.groupby("checkpoint")[["G_exact", "G_cert_plug", "G_cert_split", "G_online_trail", "G_online_trail_split", "G_online_inst", "G_exact_lag", "G_online_lag", "J_gap", "kl_fwd", "kl_rev"]].mean()
        print(f"\n--- N={N} ---")
        print(grp.to_string(float_format=lambda v: f"{v:.3e}"))

    print("\n=== STRESS TEST AT t=20k (10-seed mean) ===")
    print(df_s.groupby("method")[["G_exact", "G_cert_plug", "G_cert_split", "G_online_trail", "G_online_inst"]].mean().to_string(float_format=lambda v: f"{v:.4e}"))

    make_plot(df, df_s, single_seed=None)
    make_plot(df, df_s, single_seed=10)


if __name__ == "__main__":
    main()
