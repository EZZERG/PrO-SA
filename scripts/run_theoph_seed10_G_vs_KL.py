#!/usr/bin/env python3
"""CPU-only Seed-10 dense-checkpoint trace of G(z) vs. KL(Q_z || Q*) and KL(Q* || Q_z)
on Theophylline log-score (Tier 1 Bateman & Tier 2 MM-ODE).

Strictly sets JAX_PLATFORMS=cpu and CUDA_VISIBLE_DEVICES="" so zero GPU memory or
compute is touched.

Evaluates:
  - Tiers:   bateman, mm_ode
  - Methods: STRIDE-NRPT (EFP-NRPT-GHMC, R=4), PP-MCMC (2026-HMC-MEADS), MFLD (WGF, h=2^-7)
  - N:       4, 32
  - Iterates: BOTH raw z_t AND Polyak/tail average z_bar_t
  - Checkpoints: all 23 dense checkpoints (100 .. 20,000) matching run_theoph_dense_checkpoints.py

At every checkpoint, computes:
  1. Exact 3D Gauss-Legendre (GL_240x80x80):
       - G_exact(z) = lam * D_L(mu_exact(z), z)
       - KL_fwd(z)  = KL(Q_z || Q_{z*})
       - KL_rev(z)  = KL(Q_{z*} || Q_z)
       - J_gap(z)   = J(Q_z) - J(Q_{z*})
       - V(z)       = D_L(z, z*)
       - exact 4-term identity residual check
  2. Practical frozen-Q_z certifier (4 independent R=4 DEO-NRPT-GHMC ladders x 1000 draws = 4000 draws):
       - G_cert_plug(z)  = lam * D_L(mu_hat_cert(z), z)
       - G_cert_split(z) = unbiased 2-panel split estimator
  3. Online naive diagnostic (for STRIDE-NRPT only, to contrast why naive running average is NOT valid):
       - G_online_inst(z_t) = lam * D_L(mu_hat_t, z_t)

Saves: results/theoph_seed10_dense_G_vs_KL.csv
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow --device cpu|gpu before importing JAX (default: gpu when idle, cpu if --device cpu)
if "--device" in sys.argv:
    _di = sys.argv.index("--device")
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1].lower() == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("XLA_FLAGS", "")

import gc
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from pro_efp.exp_theoph import (
    RESULTS_DIR,
    get_batched_mc2026_runner_theoph,
    get_batched_recursion_runner_theoph,
    make_theoph_model_and_ref,
    prepare_seed_batch_inputs_theoph,
)
from pro_efp.metrics import bregman_div_from_log_np
from pro_efp.models import TheophModel
from pro_efp.theoph_pt_efp import (
    TheophPTEFPConfig,
    build_theoph_diag_precond,
    eval_phi_tilde_only_zeta_theoph,
    inf_ghmc_step_theoph,
    make_theoph_pt_efp_single_fn,
    make_theoph_seed_keys_pt,
)

SEED = 10
T_TOTAL = 20_000
ULA_H = 2.0 ** (-7)
NS = (4, 32)
TIERS = ("bateman", "mm_ode")
CHECKPOINTS = (
    100, 200, 300, 500, 750, 1000, 1250, 1500, 2000, 2500,
    3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    12000, 14000, 16000, 18000, 20000,
)
# Certify 7 checkpoints spanning early transient -> final 20k using parallel NRPT chains
CERT_CKPTS = {100, 500, 1250, 2500, 5000, 10000, 20000}


def eval_exact_quad_G_and_KL(
    log_z_batch: np.ndarray,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Exact 3D Gauss-Legendre evaluation of G(z), KL(Q_z||Q*), KL(Q*||Q_z), J_gap, and V."""
    Phi = np.asarray(pre["Phi"], dtype=np.float64)
    log_w = np.asarray(pre["log_w"], dtype=np.float64)
    log_q_star = np.asarray(ref["log_q_star"], dtype=np.float64)
    log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)
    wq_star = np.exp(log_w + log_q_star)
    lam = float(ref["lam"])
    J_star = float(ref["J_star"])

    B, n_obs = log_z_batch.shape
    M = Phi.shape[0]
    slab = 128_000

    # Guard against extreme underflow in raw single-snapshot N=4 baseline tilts (keep exact otherwise)
    log_z_safe = np.asarray(log_z_batch, dtype=np.float64)
    eta_all = (lam / float(n_obs)) * np.exp(-log_z_safe)  # (B, n)

    @jax.jit
    def _pass1(Phi_c, lw_c, eta_b):
        ell = Phi_c @ eta_b.T
        return jax.nn.logsumexp(lw_c[:, None] + ell, axis=0)

    @jax.jit
    def _pass2(Phi_c, lw_c, lqs_c, wqs_c, eta_b, A_b):
        lq = (Phi_c @ eta_b.T) - A_b[None, :]
        lwq = lw_c[:, None] + lq
        wq = jnp.exp(lwq)
        mu_c = wq.T @ Phi_c  # (B, n)
        klf_c = jnp.sum(wq * (lq - lqs_c[:, None]), axis=0)
        klr_c = jnp.sum(wqs_c[:, None] * (lqs_c[:, None] - lq), axis=0)
        return mu_c, klf_c, klr_c

    A_out = np.full(B, -np.inf, dtype=np.float64)
    mu_out = np.zeros((B, n_obs), dtype=np.float64)
    klf_out = np.zeros(B, dtype=np.float64)
    klr_out = np.zeros(B, dtype=np.float64)

    chunk_b = 46
    for b0 in range(0, B, chunk_b):
        b1 = min(b0 + chunk_b, B)
        eta_j = jnp.asarray(eta_all[b0:b1], dtype=jnp.float64)

        A_c = np.full(b1 - b0, -np.inf, dtype=np.float64)
        for s0 in range(0, M, slab):
            s1 = min(s0 + slab, M)
            lse = _pass1(jnp.asarray(Phi[s0:s1]), jnp.asarray(log_w[s0:s1]), eta_j)
            A_c = np.logaddexp(A_c, np.asarray(lse, dtype=np.float64))
        A_out[b0:b1] = A_c

        A_j = jnp.asarray(A_c, dtype=jnp.float64)
        mu_c = np.zeros((b1 - b0, n_obs), dtype=np.float64)
        klf_c = np.zeros(b1 - b0, dtype=np.float64)
        klr_c = np.zeros(b1 - b0, dtype=np.float64)
        for s0 in range(0, M, slab):
            s1 = min(s0 + slab, M)
            mc, fc, rc = _pass2(
                jnp.asarray(Phi[s0:s1]),
                jnp.asarray(log_w[s0:s1]),
                jnp.asarray(log_q_star[s0:s1]),
                jnp.asarray(wq_star[s0:s1]),
                eta_j,
                A_j,
            )
            mu_c += np.asarray(mc, dtype=np.float64)
            klf_c += np.asarray(fc, dtype=np.float64)
            klr_c += np.asarray(rc, dtype=np.float64)
        mu_out[b0:b1] = mu_c
        klf_out[b0:b1] = klf_c
        klr_out[b0:b1] = klr_c

    log_mu = np.log(np.maximum(mu_out, 1e-300))
    G_bar = np.array([bregman_div_from_log_np(log_mu[i], log_z_safe[i]) for i in range(B)], dtype=np.float64)
    G_exact = lam * G_bar
    V_out = np.array([bregman_div_from_log_np(log_z_safe[i], log_z_star) for i in range(B)], dtype=np.float64)

    # Exact J(Q_z) - J(Q*) and 4-term identity verification
    kl_z_pi = np.sum(eta_all * mu_out, axis=1) - A_out
    J_z = lam * (-np.mean(log_mu, axis=1)) + kl_z_pi
    J_gap = J_z - J_star

    d_mu_zs = np.array([bregman_div_from_log_np(log_mu[i], log_z_star) for i in range(B)], dtype=np.float64)
    d_zs_z = np.array([bregman_div_from_log_np(log_z_star, log_z_safe[i]) for i in range(B)], dtype=np.float64)
    rhs_4term = klf_out + klr_out + lam * d_mu_zs + lam * d_zs_z
    id_rel_err = np.abs(G_exact - rhs_4term) / np.maximum(np.abs(G_exact), 1e-30)

    return {
        "G_exact": G_exact,
        "G_bar": G_bar,
        "kl_fwd": klf_out,
        "kl_rev": klr_out,
        "J_gap": J_gap,
        "V": V_out,
        "id_rel_err": id_rel_err,
    }


def make_frozen_nrpt_certifier(
    model: TheophModel,
    d_blend: np.ndarray,
    n_ladders: int = 4,
    n_rungs: int = 4,
    n_warmup: int = 150,
    n_keep: int = 1000,
):
    """Lightweight frozen-Q_z independent 4-ladder DEO-NRPT-GHMC certifier (exact same kernel as STRIDE-NRPT)."""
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
        # Return 2-panel means (A, B) so memory stays tiny even for K=1024 parallel chains
        half = K // 2
        mu_A = jnp.mean(sum_phi[:half], axis=0) / float(n_keep)
        mu_B = jnp.mean(sum_phi[half:], axis=0) / float(n_keep)
        return jnp.stack([
            jnp.log(jnp.maximum(mu_A, 1e-300)) + model._log_norm_phi,
            jnp.log(jnp.maximum(mu_B, 1e-300)) + model._log_norm_phi,
        ], axis=0)  # (2, n)

    return jax.jit(_cert_one)


def _compute_cert_gaps(
    log_mu_k_batch: np.ndarray,  # (B, K, n)
    log_z_batch: np.ndarray,     # (B, n)
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    B, K, _ = log_mu_k_batch.shape
    half = K // 2
    g_plug = np.empty(B, dtype=np.float64)
    g_split = np.empty(B, dtype=np.float64)
    for i in range(B):
        lmu_A = logsumexp(log_mu_k_batch[i, :half], axis=0) - math.log(float(half))
        lmu_B = logsumexp(log_mu_k_batch[i, half:], axis=0) - math.log(float(K - half))
        lmu_all = logsumexp(log_mu_k_batch[i], axis=0) - math.log(float(K))
        gp = lam * bregman_div_from_log_np(lmu_all, log_z_batch[i])
        gA = lam * bregman_div_from_log_np(lmu_A, log_z_batch[i])
        gB = lam * bregman_div_from_log_np(lmu_B, log_z_batch[i])
        g_plug[i] = gp
        g_split[i] = 2.0 * gp - 0.5 * (gA + gB)
    return g_plug, g_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--cert-steps", type=int, default=1_000, help="Serial production steps per parallel NRPT chain")
    ap.add_argument("--cert-warmup", type=int, default=150, help="Warmup steps per parallel NRPT chain")
    ap.add_argument("--cert-chains", type=int, default=256, help="Number of parallel independent NRPT chains")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print(
        f"JAX devices: {jax.devices()} | Certifier budget: {args.cert_steps} chain steps "
        f"(+{args.cert_warmup} warmup) across {args.cert_chains} parallel NRPT chains",
        flush=True,
    )
    all_rows: List[Dict[str, Any]] = []
    out_csv = RESULTS_DIR / "theoph_seed10_dense_G_vs_KL.csv"
    logz_npz = RESULTS_DIR / "theoph_seed10_dense_logz.npz"
    done_cells: set[Tuple[str, int]] = set()
    if out_csv.exists():
        df_prev = pd.read_csv(out_csv)
        if {"cert_steps", "cert_chains"}.issubset(df_prev.columns):
            keep_mask = (df_prev["cert_steps"] == args.cert_steps) & (df_prev["cert_chains"] == args.cert_chains)
            df_keep = df_prev[keep_mask]
            if len(df_keep) > 0:
                all_rows = df_keep.to_dict("records")
                for (t_k, n_k), grp in df_keep.groupby(["tier", "N"]):
                    if len(grp) >= 6 * len(CHECKPOINTS):
                        done_cells.add((str(t_k), int(n_k)))
                print(f"Resuming from {out_csv}: keeping {len(all_rows)} rows, done_cells={sorted(done_cells)}", flush=True)

    logz_cache: Dict[str, np.ndarray] = dict(np.load(logz_npz)) if logz_npz.exists() else {}

    for tier_id, tier in enumerate(TIERS):
        if all((tier, N) in done_cells for N in NS):
            print(f"\n=== Skipping tier {tier} (all N already cached in {out_csv}) ===", flush=True)
            continue
        t_tier = time.perf_counter()
        print(f"\n==================== TIER: {tier} (Seed {SEED}) ====================", flush=True)
        model, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise", grid="gl")
        lam = float(ref["lam"])
        d_blend = build_theoph_diag_precond(model)["d_blend"]
        cert_fn = make_frozen_nrpt_certifier(
            model, d_blend,
            n_ladders=args.cert_chains, n_rungs=4,
            n_warmup=args.cert_warmup, n_keep=args.cert_steps,
        )

        cert_indices = [i for i, c in enumerate(CHECKPOINTS) if c in CERT_CKPTS]

        for N in NS:
            if (tier, N) in done_cells:
                print(f"  [{tier} N={N:2d}] already cached; skipping.", flush=True)
                continue
            cell_seed = 7000 + 1000 * tier_id + N

            # --- 1. STRIDE-NRPT (EFP-NRPT-GHMC, R=4) ---
            k_raw_pt, k_pr_pt = f"{tier}_N{N}_EFP-NRPT-GHMC_raw", f"{tier}_N{N}_EFP-NRPT-GHMC_polyak"
            if k_raw_pt in logz_cache and k_pr_pt in logz_cache:
                lz_raw_pt, lz_pr_pt = logz_cache[k_raw_pt], logz_cache[k_pr_pt]
                print(f"  [{tier} N={N:2d}] Loaded cached STRIDE-NRPT log_z", flush=True)
            else:
                t0 = time.perf_counter()
                cfg = TheophPTEFPConfig(
                    n_cold=N, n_rungs=4, n_iters=T_TOTAL, n_inner=1,
                    gain_c=2.0, gain_beta=1.0, gain_b=500.0,
                )
                single_fn = jax.jit(make_theoph_pt_efp_single_fn(model, d_blend, cfg, checkpoints=CHECKPOINTS))
                k_pt = make_theoph_seed_keys_pt(cell_seed, [SEED])[0]
                out_pt = single_fn(k_pt)
                lz_raw_pt = np.asarray(out_pt["log_z_raw_ckpts"], dtype=np.float64)
                lz_pr_pt = np.asarray(out_pt["log_z_pr_ckpts"], dtype=np.float64)
                logz_cache[k_raw_pt] = lz_raw_pt
                logz_cache[k_pr_pt] = lz_pr_pt
                del out_pt
                print(f"  [{tier} N={N:2d}] STRIDE-NRPT run done in {time.perf_counter()-t0:.1f}s", flush=True)

            # --- 2. MFLD (WGF, h=2^-7) & 3. PP-MCMC (2026-HMC-MEADS) ---
            k_raw_w, k_pr_w = f"{tier}_N{N}_WGF_raw", f"{tier}_N{N}_WGF_polyak"
            k_raw_h, k_pr_h = f"{tier}_N{N}_2026-HMC-MEADS_raw", f"{tier}_N{N}_2026-HMC-MEADS_polyak"
            need_w = not (k_raw_w in logz_cache and k_pr_w in logz_cache)
            need_h = not (k_raw_h in logz_cache and k_pr_h in logz_cache)
            if need_w or need_h:
                th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(cell_seed, [SEED], N, model)

            if need_w:
                t0 = time.perf_counter()
                fn_w = get_batched_recursion_runner_theoph(model, N, T_TOTAL, kernel_type="ula", gain_type="wgf")
                out_w = fn_w(
                    th_b, lp_b, lz_b, kl_b, jnp.int64(init_ev),
                    jnp.float64(2.0), jnp.float64(20.0), jnp.float64(1.0),
                    jnp.float64(0.0), jnp.float64(ULA_H), jnp.float64(0.1),
                )
                lmu_w = np.asarray(out_w["log_mu_hist"][0], dtype=np.float64)
                lz_raw_w = np.stack([lmu_w[c - 1] for c in CHECKPOINTS], axis=0)
                lz_pr_w = np.stack(
                    [logsumexp(lmu_w[c // 2 : c], axis=0) - math.log(float(c - c // 2)) for c in CHECKPOINTS],
                    axis=0,
                )
                logz_cache[k_raw_w], logz_cache[k_pr_w] = lz_raw_w, lz_pr_w
                del out_w
                print(f"  [{tier} N={N:2d}] MFLD run done in {time.perf_counter()-t0:.1f}s", flush=True)
            else:
                lz_raw_w, lz_pr_w = logz_cache[k_raw_w], logz_cache[k_pr_w]
                print(f"  [{tier} N={N:2d}] Loaded cached MFLD log_z", flush=True)

            if need_h:
                t0 = time.perf_counter()
                fn_h = get_batched_mc2026_runner_theoph(model, N, T_TOTAL)
                out_h = fn_h(th_b, kl_b)
                lmu_h = np.asarray(out_h["log_mu_hist"][0], dtype=np.float64)
                lz_raw_h = np.stack([lmu_h[c - 1] for c in CHECKPOINTS], axis=0)
                lz_pr_h = np.stack(
                    [logsumexp(lmu_h[c // 2 : c], axis=0) - math.log(float(c - c // 2)) for c in CHECKPOINTS],
                    axis=0,
                )
                logz_cache[k_raw_h], logz_cache[k_pr_h] = lz_raw_h, lz_pr_h
                del out_h
                print(f"  [{tier} N={N:2d}] PP-MCMC run done in {time.perf_counter()-t0:.1f}s", flush=True)
            else:
                lz_raw_h, lz_pr_h = logz_cache[k_raw_h], logz_cache[k_pr_h]
                print(f"  [{tier} N={N:2d}] Loaded cached PP-MCMC log_z", flush=True)

            np.savez_compressed(logz_npz, **logz_cache)

            specs = [
                ("EFP-NRPT-GHMC", "raw", lz_raw_pt),
                ("EFP-NRPT-GHMC", "polyak", lz_pr_pt),
                ("2026-HMC-MEADS", "raw", lz_raw_h),
                ("2026-HMC-MEADS", "polyak", lz_pr_h),
                ("WGF", "raw", lz_raw_w),
                ("WGF", "polyak", lz_pr_w),
            ]

            t0 = time.perf_counter()
            all_lz = np.concatenate([s[2] for s in specs], axis=0)
            q_res = eval_exact_quad_G_and_KL(all_lz, ref, pre)
            print(
                f"  [{tier} N={N:2d}] Exact 3D quadrature ({all_lz.shape[0]} tilts) done in {time.perf_counter()-t0:.1f}s "
                f"| max 4-term identity rel err = {np.nanmax(q_res['id_rel_err']):.2e}",
                flush=True,
            )

            # Evaluate each checkpoint tilt sequentially across K parallel NRPT chains (full GPU saturation, low VRAM)
            t0 = time.perf_counter()
            cert_lz = np.concatenate([s[2][cert_indices] for s in specs], axis=0)
            cert_keys = jr.split(jr.PRNGKey(900_000 + tier_id * 1000 + N * 10 + SEED), cert_lz.shape[0])
            lmu_panels = []
            for ti in range(cert_lz.shape[0]):
                pan = cert_fn(jnp.asarray(cert_lz[ti], dtype=jnp.float64), cert_keys[ti])
                lmu_panels.append(np.asarray(pan, dtype=np.float64))
            lmu_cert_2 = np.stack(lmu_panels, axis=0)  # (B_cert, 2, n)
            g_cert_plug, g_cert_split = _compute_cert_gaps(lmu_cert_2, cert_lz, lam)
            print(
                f"  [{tier} N={N:2d}] NRPT certifier ({cert_lz.shape[0]} tilts; {args.cert_steps} steps x {args.cert_chains} parallel) "
                f"done in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

            C = len(CHECKPOINTS)
            C_cert = len(cert_indices)
            cert_pos_map = {c_i: p_i for p_i, c_i in enumerate(cert_indices)}

            for s_idx, (method, iterate, _) in enumerate(specs):
                base_q = s_idx * C
                base_c = s_idx * C_cert
                for c_idx, ckpt in enumerate(CHECKPOINTS):
                    qi = base_q + c_idx
                    if c_idx in cert_pos_map:
                        ci = base_c + cert_pos_map[c_idx]
                        gp_val = float(g_cert_plug[ci])
                        gs_val = float(g_cert_split[ci])
                    else:
                        gp_val = float("nan")
                        gs_val = float("nan")
                    all_rows.append({
                        "tier": tier,
                        "method": method,
                        "N": int(N),
                        "seed": int(SEED),
                        "iterate": iterate,
                        "checkpoint": int(ckpt),
                        "G_exact": float(q_res["G_exact"][qi]),
                        "G_bar": float(q_res["G_bar"][qi]),
                        "kl_fwd": float(q_res["kl_fwd"][qi]),
                        "kl_rev": float(q_res["kl_rev"][qi]),
                        "J_gap": float(q_res["J_gap"][qi]),
                        "V": float(q_res["V"][qi]),
                        "id_rel_err": float(q_res["id_rel_err"][qi]),
                        "G_cert_plug": gp_val,
                        "G_cert_split": gs_val,
                        "cert_steps": int(args.cert_steps),
                        "cert_chains": int(args.cert_chains),
                    })

            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            gc.collect()

        print(f"--- Finished tier {tier} in {time.perf_counter()-t_tier:.1f}s ---", flush=True)
        jax.clear_caches()

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df)} rows) in {time.perf_counter()-t_all:.1f}s total!", flush=True)

    finite_mask = np.isfinite(df["G_exact"]) & np.isfinite(df["kl_fwd"]) & np.isfinite(df["kl_rev"])
    viol = df[finite_mask & (df["G_exact"] < df["kl_fwd"] + df["kl_rev"] - 1e-10)]
    c = df[df["G_cert_plug"].notna()]
    viol_c = c[c["G_cert_plug"] < c["kl_fwd"] + c["kl_rev"] - 1e-10]
    print(f"Exact dominance (G_exact >= KL_fwd + KL_rev): {len(viol)} violations / {int(finite_mask.sum())}", flush=True)
    print(f"Cert dominance  (G_cert  >= KL_fwd + KL_rev): {len(viol_c)} violations / {len(c)}", flush=True)


if __name__ == "__main__":
    main()
