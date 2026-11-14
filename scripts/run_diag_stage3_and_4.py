"""Stage 3 & Stage 4 of markdowns/MILE_EFP_diagnostic_handoff.md:
1. Section 3 Mechanism Audit & Discriminating Checks:
   - Replay Blocked-ESS (N=32, K=4) on Fold 0 to t=10,000 and t=20,000, retaining full particle
     states theta_t, RNG keys, and dense consecutive step-by-step updates (z_t, m_t, alpha_t,
     log_tau stats) in diagnostic windows (t=0..50, 9950..10050, 19900..20000).
   - Hold z fixed at diagnostic anchors (t=10k, 20k, 75k, 100k) from live/equilibrated particles:
     record independent bank means after K in {4, 16, 64} sweeps vs frozen reference mu_frozen(z),
     plus movement of global scale log(tau) and local scales ell_{1:p}.
   - Compare finite-particle dispersion across independent banks for N=32 vs N=128 at fixed K=4.
   - Compute both the draw-free bound L_t <= 1 + (c/4) sum_i z_{t,i}^{-2} and the sample covariance
     eigenvalue L_t = lambda_max(I + c Cov_{Q_z}(Phi / z)) across chains at c=10/sqrt(n) and c=1,
     and project consecutive relative coordinate updates onto the leading eigenvector.
2. Section 4 Forked Repair Verification on Locked Window (t=10k..20k, checkpoints every 1k):
   - Compare across all 3 seeds (11, 29, 47) on Fold 0:
     (a) Unmodified replay control: Blocked-ESS (N=32, K=4) forked from t=10k
     (b) Sweep-count repair: Blocked-ESS (N=32, K=16) forked from exact t=10k state
     (c) Particle-count repair (forked): Blocked-ESS (N=128, K=4) forked from t=10k (32 live + 96 equilibrated)
     (d) Particle-count repair (full trajectory): Blocked-ESS (N=128, K=4) from outer_cache
     (e) Transition-kernel comparison: GHMC+MEADS (N=32, K=4) and GHMC+MEADS (N=128, K=4) from outer_cache
     (f) Trailing-window coordinate: z_bar_{10k:t} evaluated on its OWN Q_{z_bar} alongside raw path
     (g) Combined repair: Blocked-ESS (N=128, K=4) + trailing-window z_bar_{10k:t} on its own Q_{z_bar}
   - Confirm selected repair on Fold 1 training data over the locked window t=10k..20k.
   - Report stability & progress metrics: max upward movement A = max_{j<k}[G(z_{t_k}) - G(z_{t_j})]_+,
     late median G, terminal G, R, R^2_x, and simultaneous 95% upper bound U_G crossings.
3. Section 4 Matched c=1 (lambda_n = n_train) PrO vs Ordinary Bayes Comparison Across Folds 0-4:
   - Fit Blocked-ESS at c=1.0 across Folds 0-4 (seeds 11, 29, 47, T=20,000, instrumented from step 1),
     plus N=128, K=4 at c=1.0 on Fold 0.
   - Evaluate both terminal z_{20k} and repaired trailing coordinate z_bar_{10k:20k} on their own Q_z^{(c=1)}
     with independent ensembles A & B.
   - Score training and held-out NLL, paired EFP minus Bayes differences by fold and C13/C14 (pooling
     each patient's difference over seeds first for the 399 out-of-fold patients).
   - Run a verified inner validation split stopping analysis on Fold 0 training data (254 inner-train / 64 inner-val).
   - Reconcile Proposition 2 objective J(P) - J(Q_z) = KL(P || Q_z) + lambda_n [D(m_P, z) - D(mu(z), z)]
     at both c=1 and c=10/sqrt(n), tracing the exact 23.19 vs 22.99 and 6.91 vs 6.74 inputs.
"""

from __future__ import annotations

import functools
import gc
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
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
    run_efp_blocked_ess_multi_seed,
)
from scripts.run_diag_stage1_and_2 import (
    build_diagnostic_frozen_samplers,
    compute_gap_and_residual,
    stable_h_from_log_r,
)
from scripts.run_mile_matched_lr_and_100k import (
    bootstrap_H_and_objectives,
    build_power_bayes_and_ti_samplers,
    estimate_kl_thermodynamic_integration,
    jensen_subtype_lower_bound,
    loss_L_and_subtypes,
    score_full_predictive_metrics,
)

RESULTS_DIR = Path("results/mile")
CACHE_DIR = RESULTS_DIR / "outer_cache"


# ---------------------------------------------------------------------------
# 1. Instrumented Blocked-ESS Runner with State Saving & Fork Support
# ---------------------------------------------------------------------------

def build_bess_step_and_chunk_fns(
    prims: Dict[str, Any],
    N: int,
    K_sweeps: int,
    h_step: float = 0.03,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
):
    eval_forward_f32 = prims["eval_forward_f32"]
    ess_gaussian_step = prims["ess_gaussian_step"]
    slice_log_tau_step = prims["slice_log_tau_step"]
    blocked_mala_ell_sweep = prims["blocked_mala_ell_sweep"]
    log_N = math.log(float(N))

    @jax.jit
    def single_outer_step(th_c, v_c, lphi_c, lz_c, k_c, t_glob):
        lz_f32 = lz_c.astype(jnp.float32)
        acc_k = jnp.float64(0.0)
        ess_ev_k = jnp.int32(0)
        sl_ev_k = jnp.int32(0)
        for _ in range(K_sweeps):
            k_c, k1, k2, k3 = jax.random.split(k_c, 4)
            th_c, v_c, lphi_c, n_ess = ess_gaussian_step(
                k1, th_c, v_c, lphi_c, lz_f32
            )
            th_c, v_c, lphi_c, n_sl = slice_log_tau_step(
                k2, th_c, v_c, lphi_c, lz_f32
            )
            th_c, v_c, lphi_c, acc_b = blocked_mala_ell_sweep(
                k3, th_c, v_c, lphi_c, lz_f32, h_step
            )
            acc_k = acc_k + acc_b
            ess_ev_k = ess_ev_k + n_ess
            sl_ev_k = sl_ev_k + n_sl

        lmu_hat = (
            jax.scipy.special.logsumexp(lphi_c.astype(jnp.float64), axis=0) - log_N
        )
        alpha_t = gain_a / (t_glob.astype(jnp.float64) + gain_b)
        lz_next = jnp.log(
            (1.0 - alpha_t) * jnp.exp(lz_c) + alpha_t * jnp.exp(lmu_hat)
        )
        ltau = th_c[:, -1]
        return (
            th_c,
            v_c,
            lphi_c,
            lz_next,
            k_c,
            jnp.exp(lmu_hat),
            alpha_t,
            acc_k / float(K_sweeps),
            ess_ev_k,
            sl_ev_k,
            jnp.mean(ltau),
            jnp.std(ltau),
        )

    @jax.jit
    def run_chunk_1000(th, lz, key, t_offset):
        v0, lphi0, _ = eval_forward_f32(th)

        def body_fn(t_idx, carry):
            th_c, v_c, lphi_c, lz_c, k_c, acc_s, ess_s, sl_s = carry
            (
                th_n,
                v_n,
                lphi_n,
                lz_n,
                k_n,
                _,
                _,
                acc_step,
                ess_step,
                sl_step,
                _,
                _,
            ) = single_outer_step(
                th_c, v_c, lphi_c, lz_c, k_c, t_offset + t_idx
            )
            return (
                th_n,
                v_n,
                lphi_n,
                lz_n,
                k_n,
                acc_s + acc_step,
                ess_s + ess_step,
                sl_s + sl_step,
            )

        init_c = (
            th,
            v0,
            lphi0,
            lz,
            key,
            jnp.float64(0.0),
            jnp.int32(0),
            jnp.int32(0),
        )
        th_o, _, _, lz_o, key_o, acc_tot, ess_tot, sl_tot = jax.lax.fori_loop(
            0, 1000, body_fn, init_c
        )
        return (
            th_o,
            lz_o,
            key_o,
            acc_tot / 1000.0,
            ess_tot,
            sl_tot,
        )

    @functools.partial(jax.jit, static_argnums=(4,))
    def run_dense_window(th, lz, key, t_start, num_steps: int = 50):
        v0, lphi0, _ = eval_forward_f32(th)

        def scan_body(carry, t_idx):
            th_c, v_c, lphi_c, lz_c, k_c = carry
            t_glob = t_start + t_idx
            (
                th_n,
                v_n,
                lphi_n,
                lz_n,
                k_n,
                m_t,
                alpha_t,
                acc_t,
                _,
                _,
                ltau_m,
                ltau_s,
            ) = single_outer_step(th_c, v_c, lphi_c, lz_c, k_c, t_glob)
            return (th_n, v_n, lphi_n, lz_n, k_n), (
                jnp.exp(lz_c),
                m_t,
                jnp.exp(lz_n),
                alpha_t,
                acc_t,
                ltau_m,
                ltau_s,
            )

        _, hist = jax.lax.scan(
            scan_body, (th, v0, lphi0, lz, key), jnp.arange(num_steps, dtype=jnp.int32)
        )
        return hist

    return single_outer_step, run_chunk_1000, run_dense_window


def hold_z_fixed_sweep_lag_and_dispersion_check(
    prims: Dict[str, Any],
    th_live: jnp.ndarray,
    lz_fixed: jnp.ndarray,
    mu_frozen_ref: np.ndarray,
    base_key: jax.Array,
    num_banks: int = 8,
) -> Dict[str, Any]:
    """Section 3 Row 3 & Row 4 discriminating checks:
    From the live particles (or equilibrated particle banks of size N=32 and N=128),
    hold z fixed and record independent bank means after K in {4, 16, 64} sweeps
    against the frozen reference mu_frozen_ref, plus movement of log(tau) and ell_{1:p}.
    """
    eval_forward_f32 = prims["eval_forward_f32"]
    ess_gaussian_step = prims["ess_gaussian_step"]
    slice_log_tau_step = prims["slice_log_tau_step"]
    blocked_mala_ell_sweep = prims["blocked_mala_ell_sweep"]
    p = prims["p"]
    z_np = np.exp(np.asarray(lz_fixed, dtype=np.float64))
    lz_f32 = lz_fixed.astype(jnp.float32)

    @functools.partial(jax.jit, static_argnums=(2,))
    def advance_k_sweeps(th_in, k_in, num_sweeps: int):
        v_c, lphi_c, _ = eval_forward_f32(th_in)

        def body_fn(_, carry):
            th_curr, v_curr, lphi_curr, key_curr, acc_s = carry
            key_curr, k1, k2, k3 = jax.random.split(key_curr, 4)
            th_curr, v_curr, lphi_curr, _ = ess_gaussian_step(
                k1, th_curr, v_curr, lphi_curr, lz_f32
            )
            th_curr, v_curr, lphi_curr, _ = slice_log_tau_step(
                k2, th_curr, v_curr, lphi_curr, lz_f32
            )
            th_curr, v_curr, lphi_curr, acc_b = blocked_mala_ell_sweep(
                k3, th_curr, v_curr, lphi_curr, lz_f32, 0.03
            )
            return (th_curr, v_curr, lphi_curr, key_curr, acc_s + acc_b)

        th_out, _, lphi_out, _, acc_tot = jax.lax.fori_loop(
            0, num_sweeps, body_fn, (th_in, v_c, lphi_c, k_in, jnp.float64(0.0))
        )
        return th_out, jnp.exp(lphi_out.astype(jnp.float64)), acc_tot / float(num_sweeps)

    v_init, lphi_init, _ = eval_forward_f32(th_live)
    m_init = np.mean(np.exp(np.asarray(lphi_init, dtype=np.float64)), axis=0)
    ltau_init = np.asarray(th_live[:, -1], dtype=np.float64)
    ell_init = np.asarray(th_live[:, 1 + p : 1 + 2 * p], dtype=np.float32)

    sweep_results = {}
    for K_test in (4, 16, 64):
        bank_means = []
        ltau_deltas = []
        ell_rms_deltas = []
        accs = []
        for b_idx in range(num_banks):
            kb = jax.random.fold_in(base_key, 10000 + K_test * 100 + b_idx)
            th_k, phi_k, acc_k = advance_k_sweeps(th_live, kb, K_test)
            jax.block_until_ready(phi_k)
            m_b = np.mean(np.asarray(phi_k, dtype=np.float64), axis=0)
            bank_means.append(m_b)
            ltau_k = np.asarray(th_k[:, -1], dtype=np.float64)
            ell_k = np.asarray(th_k[:, 1 + p : 1 + 2 * p], dtype=np.float32)
            ltau_deltas.append(float(np.sqrt(np.mean((ltau_k - ltau_init) ** 2))))
            ell_rms_deltas.append(float(np.sqrt(np.mean((ell_k - ell_init) ** 2))))
            accs.append(float(acc_k))

        bm_arr = np.stack(bank_means, axis=0)  # (num_banks, n)
        mean_over_banks = np.mean(bm_arr, axis=0)
        G_mean_vs_z, R_mean_vs_z, _ = compute_gap_and_residual(mean_over_banks, z_np)
        G_mean_vs_frozen, R_mean_vs_frozen, _ = compute_gap_and_residual(
            mean_over_banks, mu_frozen_ref
        )
        per_bank_G_vs_z = [
            compute_gap_and_residual(bm_arr[b], z_np)[0] for b in range(num_banks)
        ]
        per_bank_R_vs_frozen = [
            float(np.sqrt(np.mean((bm_arr[b] - mu_frozen_ref) ** 2)))
            for b in range(num_banks)
        ]

        # Signed projection of (m_b - mu_frozen) onto (mu_frozen - z)
        ref_dir = mu_frozen_ref - z_np
        ref_norm = float(np.linalg.norm(ref_dir))
        signed_proj = (
            float(np.dot(mean_over_banks - mu_frozen_ref, ref_dir) / (ref_norm + 1e-15))
            if ref_norm > 1e-12
            else 0.0
        )

        sweep_results[f"K_{K_test}"] = {
            "num_sweeps": K_test,
            "num_independent_banks": num_banks,
            "per_bank_mean_G_m_vs_z": float(np.mean(per_bank_G_vs_z)),
            "per_bank_sd_G_m_vs_z": float(np.std(per_bank_G_vs_z, ddof=1)),
            "pooled_banks_G_vs_z": G_mean_vs_z,
            "pooled_banks_R_vs_z": R_mean_vs_z,
            "pooled_banks_G_vs_frozen_ref": G_mean_vs_frozen,
            "pooled_banks_R_vs_frozen_ref": R_mean_vs_frozen,
            "per_bank_mean_rms_diff_vs_frozen_ref": float(np.mean(per_bank_R_vs_frozen)),
            "signed_offset_along_frozen_residual_dir": signed_proj,
            "rms_delta_log_tau": float(np.mean(ltau_deltas)),
            "rms_delta_ell": float(np.mean(ell_rms_deltas)),
            "mean_mala_ell_accept": float(np.mean(accs)),
        }

    G_init_z, R_init_z, _ = compute_gap_and_residual(m_init, z_np)
    G_init_ref, R_init_ref, _ = compute_gap_and_residual(m_init, mu_frozen_ref)
    return {
        "live_initial_G_vs_z": G_init_z,
        "live_initial_R_vs_z": R_init_z,
        "live_initial_G_vs_frozen_ref": G_init_ref,
        "live_initial_R_vs_frozen_ref": R_init_ref,
        "live_log_tau_mean": float(np.mean(ltau_init)),
        "live_log_tau_sd": float(np.std(ltau_init)),
        "sweeps": sweep_results,
    }


def compute_local_gain_eigenvalue_test(
    phi_draws_4x: np.ndarray,
    z: np.ndarray,
    alpha_t: float,
    c_val: float,
    delta_z_step: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Section 3 Gain Test specific to the log score (Appendix B.4):
    For F(z) = z - mu(z), DF(z) has eigenvalues of I + c * Cov_{Q_z}(Phi / z).
    Compute both:
      1. Draw-free bound: L_bound = 1 + (c / 4) * sum_i z_i^{-2}
      2. Sample covariance eigenvalue L_hat = 1 + c * lambda_max(Cov_{Q_z}(Phi / z))
         with uncertainty across the 4 independent 32-chain ensembles.
    """
    draw_free_L = 1.0 + 0.25 * c_val * float(np.sum(1.0 / (z * z)))
    K_tot, M, n = phi_draws_4x.shape
    flat = phi_draws_4x.reshape(-1, n) / z[None, :]  # (K_tot*M, n)
    cov_full = np.cov(flat, rowvar=False, ddof=1)
    eigvals, eigvecs = np.linalg.eigh(cov_full)
    max_cov_eig = float(eigvals[-1])
    v_lead = eigvecs[:, -1]
    L_hat = 1.0 + c_val * max_cov_eig

    # Uncertainty across the 4 ensembles (each 32 chains * 250 draws = 8000 draws)
    L_ens = []
    K_per = K_tot // 4
    for e_idx in range(4):
        sub = phi_draws_4x[e_idx * K_per : (e_idx + 1) * K_per].reshape(-1, n) / z[None, :]
        c_sub = np.cov(sub, rowvar=False, ddof=1)
        ev_sub = float(np.linalg.eigvalsh(c_sub)[-1])
        L_ens.append(1.0 + c_val * ev_sub)

    proj_cos = None
    if delta_z_step is not None:
        rel_step = delta_z_step / z
        norm_rel = float(np.linalg.norm(rel_step))
        if norm_rel > 1e-15:
            proj_cos = float(abs(np.dot(rel_step, v_lead)) / norm_rel)

    return {
        "c_value": c_val,
        "alpha_t": alpha_t,
        "draw_free_L_bound": draw_free_L,
        "alpha_times_draw_free_L_bound": alpha_t * draw_free_L,
        "sample_L_hat": L_hat,
        "sample_L_hat_se_across_ensembles": float(
            np.std(L_ens, ddof=1) / math.sqrt(len(L_ens))
        ),
        "alpha_times_sample_L_hat": alpha_t * L_hat,
        "linearized_mode_multiplier_1_minus_alpha_L": 1.0 - alpha_t * L_hat,
        "local_overshoot_ruled_out": bool(alpha_t * draw_free_L < 1.0),
        "leading_eigenvector_top5_patients": [
            int(x) for x in np.argsort(np.abs(v_lead))[::-1][:5]
        ],
        "rel_step_cosine_with_leading_eigenvector": proj_cos,
    }


# ---------------------------------------------------------------------------
# 2. Locked-Window Stability & Progress Evaluator (Section 4)
# ---------------------------------------------------------------------------

def evaluate_locked_window_branch(
    branch_name: str,
    z_by_seed_and_step: Dict[int, Dict[int, np.ndarray]],
    sample_ghmc_diag,
    window_steps: Sequence[int] = tuple(range(10000, 20001, 1000)),
    fit_seeds: Sequence[int] = (11, 29, 47),
    base_ev_offset: int = 800000,
    num_checkpoints_in_family: int = 20,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Evaluate a branch over the locked window t = 10,000..20,000 (11 checkpoints)
    using 2x pooled independent ensembles (A + B, 64 chains, 16,000 draws per checkpoint),
    computing:
      - Largest upward movement A = max_{j < k} [G(z_{t_k}) - G(z_{t_j})]_+ with propagated
        whole-chain bootstrap interval across the entire window
      - Late median G (steps 15,000..20,000)
      - Terminal G(z_20k), R(z_20k), and unbiased cross-residual R^2_x(z_20k)
      - Simultaneous 95% upper bound U_G and first certified crossing of 1e-3 and 5e-5
    """
    steps_list = [int(st) for st in window_steps]
    n_steps = len(steps_list)
    br_hash = sum(ord(c) for c in branch_name) % 997

    per_seed_out = {}
    for s in fit_seeds:
        G_2x_traj = []
        G_1x_A_traj = []
        R_2x_traj = []
        R2x_traj = []
        UG_2x_traj = []
        rhat_max_traj = []
        ess_min_traj = []

        # Store chain means (64, n) at each step for joint window bootstrap of A = max_{j<k}[G_k - G_j]_+
        chain_means_by_step = []
        z_by_step = []

        for idx_w, st in enumerate(steps_list):
            z = np.asarray(z_by_seed_and_step[s][st], dtype=np.float64)
            lz = jnp.asarray(np.log(z), dtype=jnp.float64)
            z_by_step.append(z)

            ev_A = base_ev_offset + s * 1000 + br_hash * 37 + (st // 1000)
            ev_B = ev_A + 500000
            phi_A_j, _, _, _ = sample_ghmc_diag(lz, jax.random.PRNGKey(int(ev_A)))
            phi_B_j, _, _, _ = sample_ghmc_diag(lz, jax.random.PRNGKey(int(ev_B)))
            jax.block_until_ready(phi_B_j)

            phi_A = np.asarray(phi_A_j, dtype=np.float64)
            phi_B = np.asarray(phi_B_j, dtype=np.float64)
            phi_AB = np.concatenate([phi_A, phi_B], axis=0)  # (64, 250, n)

            cm_A = np.mean(phi_A, axis=1)
            cm_B = np.mean(phi_B, axis=1)
            cm_AB = np.concatenate([cm_A, cm_B], axis=0)  # (64, n)
            chain_means_by_step.append(cm_AB)

            mu_A = np.mean(cm_A, axis=0)
            mu_B = np.mean(cm_B, axis=0)
            mu_AB = 0.5 * (mu_A + mu_B)

            G_A, _, _ = compute_gap_and_residual(mu_A, z)
            G_AB, R_AB, _ = compute_gap_and_residual(mu_AB, z)
            R2_x = float(np.mean((mu_A - z) * (mu_B - z)))
            cert_AB = compute_extended_certificate(
                z=z, phi_draws=phi_AB, num_checkpoints_in_family=num_checkpoints_in_family
            )

            G_1x_A_traj.append(G_A)
            G_2x_traj.append(G_AB)
            R_2x_traj.append(R_AB)
            R2x_traj.append(R2_x)
            UG_2x_traj.append(float(cert_AB["U_G_simultaneous_ci"]))
            rhat_max_traj.append(float(cert_AB["rhat_max"]))
            ess_min_traj.append(float(cert_AB["ess_median"]))

        # Compute max upward movement A = max_{j < k} [G(z_{t_k}) - G(z_{t_j})]_+
        def calc_max_upward(g_seq: Sequence[float]) -> Tuple[float, int, int]:
            best_a = 0.0
            best_j, best_k = steps_list[0], steps_list[0]
            for j in range(len(g_seq)):
                for k in range(j + 1, len(g_seq)):
                    diff = g_seq[k] - g_seq[j]
                    if diff > best_a:
                        best_a = diff
                        best_j = steps_list[j]
                        best_k = steps_list[k]
            return float(best_a), int(best_j), int(best_k)

        A_2x, j_max, k_max = calc_max_upward(G_2x_traj)
        A_1x, _, _ = calc_max_upward(G_1x_A_traj)

        # Propagate evaluator uncertainty through the whole window via whole-chain bootstrap
        rng = np.random.default_rng(202650 + s * 100 + br_hash)
        K_ens = 32
        boot_G_mat = np.zeros((n_boot, n_steps), dtype=np.float64)
        for w_i in range(n_steps):
            cm_w = chain_means_by_step[w_i]  # (64, n)
            z_w = z_by_step[w_i]
            idx_e1 = rng.integers(0, K_ens, size=(n_boot, K_ens))
            idx_e2 = rng.integers(K_ens, 2 * K_ens, size=(n_boot, K_ens))
            boot_mu = 0.5 * (
                np.mean(cm_w[idx_e1], axis=1) + np.mean(cm_w[idx_e2], axis=1)
            )
            boot_G_mat[:, w_i] = np.mean(
                stable_h_from_log_r(np.log(boot_mu) - np.log(z_w[None, :])), axis=1
            )

        # Bootstrap distribution of A and of excess upward movement above a fixed pair (j_max, k_max)
        boot_A = np.zeros(n_boot, dtype=np.float64)
        for j in range(n_steps):
            for k in range(j + 1, n_steps):
                boot_A = np.maximum(boot_A, boot_G_mat[:, k] - boot_G_mat[:, j])
        idx_j_max = steps_list.index(j_max)
        idx_k_max = steps_list.index(k_max)
        boot_diff_at_argmax = boot_G_mat[:, idx_k_max] - boot_G_mat[:, idx_j_max]

        late_indices = [i for i, st in enumerate(steps_list) if st >= 15000]
        late_median_G = float(np.median([G_2x_traj[i] for i in late_indices]))
        boot_late_med = np.median(boot_G_mat[:, late_indices], axis=1)

        # First certified crossings of U_G <= 1e-3 and 5e-5
        first_ug_1e3 = next(
            (steps_list[i] for i, u in enumerate(UG_2x_traj) if u <= 1e-3), None
        )
        first_ug_5e5 = next(
            (steps_list[i] for i, u in enumerate(UG_2x_traj) if u <= 5e-5), None
        )
        first_g_1e3 = next(
            (steps_list[i] for i, g in enumerate(G_2x_traj) if g <= 1e-3), None
        )

        per_seed_out[str(s)] = {
            "steps": steps_list,
            "G_2x_trajectory": G_2x_traj,
            "G_1x_A_trajectory": G_1x_A_traj,
            "R_2x_trajectory": R_2x_traj,
            "R2_cross_trajectory": R2x_traj,
            "U_G_sim_2x_trajectory": UG_2x_traj,
            "max_rhat_trajectory": rhat_max_traj,
            "min_ess_trajectory": ess_min_traj,
            "max_upward_movement_A_2x": A_2x,
            "max_upward_movement_A_1x": A_1x,
            "max_upward_pair_steps": [j_max, k_max],
            "diff_at_max_pair_ci95": [
                float(np.percentile(boot_diff_at_argmax, 2.5)),
                float(np.percentile(boot_diff_at_argmax, 97.5)),
            ],
            "window_max_A_boot_ci95": [
                float(np.percentile(boot_A, 2.5)),
                float(np.percentile(boot_A, 97.5)),
            ],
            "late_median_G_15k_20k": late_median_G,
            "late_median_G_ci95": [
                float(np.percentile(boot_late_med, 2.5)),
                float(np.percentile(boot_late_med, 97.5)),
            ],
            "terminal_G_20k": float(G_2x_traj[-1]),
            "terminal_G_20k_ci95": [
                float(np.percentile(boot_G_mat[:, -1], 2.5)),
                float(np.percentile(boot_G_mat[:, -1], 97.5)),
            ],
            "terminal_R_20k": float(R_2x_traj[-1]),
            "terminal_R2_cross_20k": float(R2x_traj[-1]),
            "terminal_U_G_sim_20k": float(UG_2x_traj[-1]),
            "first_step_U_G_le_1e3": first_ug_1e3,
            "first_step_U_G_le_5e5": first_ug_5e5,
            "first_step_G_le_1e3": first_g_1e3,
        }

    return {
        "branch_name": branch_name,
        "mean_max_upward_A_2x": float(
            np.mean([per_seed_out[str(s)]["max_upward_movement_A_2x"] for s in fit_seeds])
        ),
        "mean_max_upward_A_1x": float(
            np.mean([per_seed_out[str(s)]["max_upward_movement_A_1x"] for s in fit_seeds])
        ),
        "mean_late_median_G": float(
            np.mean([per_seed_out[str(s)]["late_median_G_15k_20k"] for s in fit_seeds])
        ),
        "mean_terminal_G_20k": float(
            np.mean([per_seed_out[str(s)]["terminal_G_20k"] for s in fit_seeds])
        ),
        "mean_terminal_R_20k": float(
            np.mean([per_seed_out[str(s)]["terminal_R_20k"] for s in fit_seeds])
        ),
        "mean_terminal_R2_cross_20k": float(
            np.mean([per_seed_out[str(s)]["terminal_R2_cross_20k"] for s in fit_seeds])
        ),
        "mean_terminal_U_G_20k": float(
            np.mean([per_seed_out[str(s)]["terminal_U_G_sim_20k"] for s in fit_seeds])
        ),
        "seeds": per_seed_out,
    }


def main():
    t0_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    split_seed = 2026
    fit_seeds = [11, 29, 47]

    print("=====================================================================", flush=True)
    print("STAGE 3: Section 3 Mechanism Audit, Live-Particle Lag/Dispersion & Forked Repairs", flush=True)
    print("=====================================================================", flush=True)

    f0 = prepare_stage1_fold(fold=0, mode="full")
    y_tr0 = np.asarray(f0["y_train"], dtype=np.int64)
    y_te0 = np.asarray(f0["y_test"], dtype=np.int64)
    window_steps = list(range(10000, 20001, 1000))

    def extract_cached_window(pkl_dict, trailing: bool = False) -> Dict[int, Dict[int, np.ndarray]]:
        out_w: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in fit_seeds}
        for s in fit_seeds:
            cks = pkl_dict[s]["checkpoints"]
            for st in window_steps:
                idx_end = (st // 1000) - 1
                if not trailing:
                    out_w[s][st] = np.asarray(cks[idx_end]["z"], dtype=np.float64)
                else:
                    out_w[s][st] = np.mean(
                        [
                            np.asarray(cks[j]["z"], dtype=np.float64)
                            for j in range(9, idx_end + 1)
                        ],
                        axis=0,
                    )
        return out_w

    sec3_json_path = RESULTS_DIR / "diagnostic_section3_mechanisms_and_repairs.json"
    if sec3_json_path.exists():
        print(f"  Stage 3 already completed ({sec3_json_path}); skipping directly to Stage 4.", flush=True)
    else:
        model0 = RegularizedHorseshoeLogisticModel(f0["X_train"], y_tr0)
        prims0 = make_fold_primitives(model0, f0["X_test"])
        sample_ghmc_diag0, _ = build_diagnostic_frozen_samplers(model0, prims0)

        with open(CACHE_DIR / "fold0_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_f0 = pickle.load(f)
        with open(CACHE_DIR / "fold0_Blocked-ESS_N32_K4_T100000_ckpt1000.pkl", "rb") as f:
            p100_f0 = pickle.load(f)
        with open(CACHE_DIR / "fold0_Blocked-ESS_N128_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_n128_f0 = pickle.load(f)
        with open(CACHE_DIR / "fold0_GHMCplusMEADS_N32_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_ghmc32_f0 = pickle.load(f)
        with open(CACHE_DIR / "fold0_GHMCplusMEADS_N128_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_ghmc128_f0 = pickle.load(f)

        # 1. Replay Blocked-ESS (N=32, K=4) on Fold 0 from t=0 to t=20,000, saving exact state at t=10,000
        #    and recording dense step-by-step updates at t=0..50, t=9950..10050, t=19900..20000
        _, run_chunk_n32_k4, run_dense_n32_k4 = build_bess_step_and_chunk_fns(
            prims0, N=32, K_sweeps=4
        )
        _, run_chunk_n32_k16, _ = build_bess_step_and_chunk_fns(
            prims0, N=32, K_sweeps=16
        )
        _, run_chunk_n128_k4, _ = build_bess_step_and_chunk_fns(
            prims0, N=128, K_sweeps=4
        )

        state_10k_by_seed = {}
        state_20k_by_seed = {}
        dense_windows_by_seed = {}
        z_fork_ctrl_f0: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in fit_seeds}
        z_fork_k16_f0: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in fit_seeds}
        z_fork_n128_f0: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in fit_seeds}

        for s in fit_seeds:
            k_bank, k_fit, _ = make_mile_seed_keys(split_seed, 0, s)
            _, k_loop = jax.random.split(k_fit)
            w_0 = jax.random.normal(k_bank, shape=(32, model0.d), dtype=jnp.float64)
            th = model0.white_to_theta(w_0).astype(jnp.float32)
            lz = jnp.full((model0.n,), math.log(0.5), dtype=jnp.float64)

            # Dense window at start t=0..50
            hist_0_50 = run_dense_n32_k4(th, lz, k_loop, jnp.int32(0), 50)

            for c_idx in range(10):
                if c_idx == 9:
                    # Save state at t=9000 to also capture dense window around 10,000
                    th_9k, lz_9k, k_9k = th, lz, k_loop
                th, lz, k_loop, _, _, _ = run_chunk_n32_k4(
                    th, lz, k_loop, jnp.int32(c_idx * 1000)
                )
            jax.block_until_ready(lz)
            state_10k_by_seed[s] = {"th": th, "lz": lz, "key": k_loop}
            z_10k_np = np.exp(np.asarray(lz, dtype=np.float64))
            z_fork_ctrl_f0[s][10000] = z_10k_np
            z_fork_k16_f0[s][10000] = z_10k_np
            z_fork_n128_f0[s][10000] = z_10k_np

            # Dense window starting at t=10,000 (steps 10,000..10,050)
            hist_10k = run_dense_n32_k4(th, lz, k_loop, jnp.int32(10000), 50)

            # Continue control branch (N=32, K=4) from t=10,000 to t=20,000
            th_c, lz_c, k_c = th, lz, k_loop
            for c_idx in range(10, 20):
                th_c, lz_c, k_c, _, _, _ = run_chunk_n32_k4(
                    th_c, lz_c, k_c, jnp.int32(c_idx * 1000)
                )
                step_now = (c_idx + 1) * 1000
                z_fork_ctrl_f0[s][step_now] = np.exp(np.asarray(lz_c, dtype=np.float64))
            jax.block_until_ready(lz_c)
            state_20k_by_seed[s] = {"th": th_c, "lz": lz_c, "key": k_c}

            # Dense window at t=20,000 (steps 20,000..20,050)
            hist_20k = run_dense_n32_k4(th_c, lz_c, k_c, jnp.int32(20000), 50)

            def summarize_dense_hist(h_tuple):
                z_seq, m_seq, z_next_seq, alpha_seq, acc_seq, ltau_m, ltau_s = [
                    np.asarray(x, dtype=np.float64) for x in h_tuple
                ]
                res_seq = m_seq - z_seq  # (50, n)
                # Consecutive step cosine similarity and sign-flip rate
                dots = np.sum(res_seq[:-1] * res_seq[1:], axis=1)
                norms = np.linalg.norm(res_seq[:-1], axis=1) * np.linalg.norm(
                    res_seq[1:], axis=1
                )
                cos_sim = dots / np.maximum(norms, 1e-15)
                sign_flips = np.mean(np.sign(res_seq[:-1]) != np.sign(res_seq[1:]), axis=1)
                G_m_z = [
                    compute_gap_and_residual(m_seq[i], z_seq[i])[0]
                    for i in range(len(z_seq))
                ]
                return {
                    "mean_internal_G_m_vs_z": float(np.mean(G_m_z)),
                    "mean_rms_m_minus_z": float(
                        np.mean(np.sqrt(np.mean(res_seq**2, axis=1)))
                    ),
                    "lag1_residual_cosine_similarity_mean": float(np.mean(cos_sim)),
                    "lag1_coordinate_sign_flip_fraction_mean": float(np.mean(sign_flips)),
                    "log_tau_mean_start": float(ltau_m[0]),
                    "log_tau_mean_end": float(ltau_m[-1]),
                    "log_tau_sd_mean": float(np.mean(ltau_s)),
                    "mala_accept_mean": float(np.mean(acc_seq)),
                    "z_seq_first5_pat0": [float(x) for x in z_seq[:5, 0]],
                    "m_seq_first5_pat0": [float(x) for x in m_seq[:5, 0]],
                }

            dense_windows_by_seed[str(s)] = {
                "window_0_to_50": summarize_dense_hist(hist_0_50),
                "window_10000_to_10050": summarize_dense_hist(hist_10k),
                "window_20000_to_20050": summarize_dense_hist(hist_20k),
                "fork_ctrl_vs_p20_at_20k_max_abs_diff": float(
                    np.max(np.abs(z_fork_ctrl_f0[s][20000] - p20_f0[s]["z_final"]))
                ),
            }

            # Fork Branch 1: Blocked-ESS (N=32, K=16) from exact t=10,000 state
            th_k16, lz_k16, k_k16 = (
                state_10k_by_seed[s]["th"],
                state_10k_by_seed[s]["lz"],
                state_10k_by_seed[s]["key"],
            )
            for c_idx in range(10, 20):
                th_k16, lz_k16, k_k16, _, _, _ = run_chunk_n32_k16(
                    th_k16, lz_k16, k_k16, jnp.int32(c_idx * 1000)
                )
                step_now = (c_idx + 1) * 1000
                z_fork_k16_f0[s][step_now] = np.exp(np.asarray(lz_k16, dtype=np.float64))
            jax.block_until_ready(lz_k16)

            # Fork Branch 2: Blocked-ESS (N=128, K=4) from t=10,000 state
            k_aug = jax.random.PRNGKey(550000 + s * 100)
            k_aug_init, k_aug_eq = jax.random.split(k_aug)
            w_aug = jax.random.normal(k_aug_init, shape=(96, model0.d), dtype=jnp.float64)
            th_aug = model0.white_to_theta(w_aug).astype(jnp.float32)
            th_aug = th_aug.at[:, -1].set(
                prims0["log_tau0_f32"]
                + np.float32(0.70)
                + np.float32(0.15) * w_aug[:, -1].astype(jnp.float32)
            )
            lz_10k_f32 = state_10k_by_seed[s]["lz"].astype(jnp.float32)
            v_aug, lphi_aug, _ = prims0["eval_forward_f32"](th_aug)

            def eq_96_body(_, carry):
                th_a, v_a, lphi_a, ka = carry
                ka, k1, k2, k3 = jax.random.split(ka, 4)
                th_a, v_a, lphi_a, _ = prims0["ess_gaussian_step"](
                    k1, th_a, v_a, lphi_a, lz_10k_f32
                )
                th_a, v_a, lphi_a, _ = prims0["slice_log_tau_step"](
                    k2, th_a, v_a, lphi_a, lz_10k_f32
                )
                th_a, v_a, lphi_a, _ = prims0["blocked_mala_ell_sweep"](
                    k3, th_a, v_a, lphi_a, lz_10k_f32, 0.03
                )
                return (th_a, v_a, lphi_a, ka)

            th_aug_eq, _, _, _ = jax.lax.fori_loop(
                0, 200, eq_96_body, (th_aug, v_aug, lphi_aug, k_aug_eq)
            )
            th_n128_init10k = jnp.concatenate([state_10k_by_seed[s]["th"], th_aug_eq], axis=0)
            state_10k_by_seed[s]["th_n128"] = th_n128_init10k
            th_n128 = th_n128_init10k
            lz_n128 = state_10k_by_seed[s]["lz"]
            k_n128 = state_10k_by_seed[s]["key"]
            for c_idx in range(10, 20):
                th_n128, lz_n128, k_n128, _, _, _ = run_chunk_n128_k4(
                    th_n128, lz_n128, k_n128, jnp.int32(c_idx * 1000)
                )
                step_now = (c_idx + 1) * 1000
                z_fork_n128_f0[s][step_now] = np.exp(np.asarray(lz_n128, dtype=np.float64))
            jax.block_until_ready(lz_n128)
            state_20k_by_seed[s]["th_n128"] = th_n128
            print(f"  Completed Fold 0 forked branches (K=16 and N=128) for seed {s}", flush=True)

        # 2. Hold z fixed from live particles at t=10k and t=20k (and N=128 dispersion comparison)
        hold_z_fixed_checks = {}
        local_gain_tests = {}
        for s in fit_seeds:
            hold_z_fixed_checks[str(s)] = {}
            local_gain_tests[str(s)] = {}
            for anchor_label, st_dict, step_num in [
                ("step_10000", state_10k_by_seed[s], 10000),
                ("step_20000", state_20k_by_seed[s], 20000),
            ]:
                lz_a = st_dict["lz"]
                z_a = np.exp(np.asarray(lz_a, dtype=np.float64))
                phi_list_a = []
                for e_i in range(4):
                    p_j, _, _, _ = sample_ghmc_diag0(
                        lz_a, jax.random.PRNGKey(610000 + s * 1000 + step_num + e_i * 100)
                    )
                    phi_list_a.append(np.asarray(p_j, dtype=np.float64))
                phi_4x_a = np.concatenate(phi_list_a, axis=0)
                mu_frozen_a = np.mean(phi_4x_a, axis=(0, 1))

                lag_res = hold_z_fixed_sweep_lag_and_dispersion_check(
                    prims=prims0,
                    th_live=st_dict["th"],
                    lz_fixed=lz_a,
                    mu_frozen_ref=mu_frozen_a,
                    base_key=jax.random.PRNGKey(620000 + s * 100 + step_num),
                    num_banks=8,
                )
                lag_res_n128 = hold_z_fixed_sweep_lag_and_dispersion_check(
                    prims=prims0,
                    th_live=st_dict["th_n128"],
                    lz_fixed=lz_a,
                    mu_frozen_ref=mu_frozen_a,
                    base_key=jax.random.PRNGKey(630000 + s * 100 + step_num),
                    num_banks=8,
                )
                lag_res["N128_dispersion_comparison"] = lag_res_n128["sweeps"]["K_4"]
                hold_z_fixed_checks[str(s)][anchor_label] = lag_res

                alpha_val = 2.0 / (float(step_num) + 20.0)
                local_gain_tests[str(s)][anchor_label] = {
                    "c_historical_0.5608": compute_local_gain_eigenvalue_test(
                        phi_draws_4x=phi_4x_a,
                        z=z_a,
                        alpha_t=alpha_val,
                        c_val=float(model0.c),
                    ),
                    "c_matched_1.0": compute_local_gain_eigenvalue_test(
                        phi_draws_4x=phi_4x_a,
                        z=z_a,
                        alpha_t=alpha_val,
                        c_val=1.0,
                    ),
                }

        # 3. Evaluate all branches over the locked window t = 10,000..20,000 on Fold 0
        branches_f0_coords = {
            "1_Baseline_Blocked-ESS_N32_K4_raw": z_fork_ctrl_f0,
            "2_Repair_SweepLag_Blocked-ESS_N32_K16_fork10k": z_fork_k16_f0,
            "3_Repair_ParticleNoise_Blocked-ESS_N128_K4_fork10k": z_fork_n128_f0,
            "4_Repair_ParticleNoise_Blocked-ESS_N128_K4_full": extract_cached_window(
                p20_n128_f0, trailing=False
            ),
            "5_Kernel_GHMC-MEADS_N32_K4_full": extract_cached_window(
                p20_ghmc32_f0, trailing=False
            ),
            "6_Kernel_GHMC-MEADS_N128_K4_full": extract_cached_window(
                p20_ghmc128_f0, trailing=False
            ),
            "7_Repair_TrailingAvg_Blocked-ESS_N32_K4_own_Qzbar": extract_cached_window(
                p20_f0, trailing=True
            ),
            "8_Combined_Blocked-ESS_N128_K4_plus_TrailingAvg_own_Qzbar": extract_cached_window(
                p20_n128_f0, trailing=True
            ),
        }

        locked_window_results_f0 = {}
        for b_name, b_coords in branches_f0_coords.items():
            t_b0 = time.perf_counter()
            res_b = evaluate_locked_window_branch(
                branch_name=b_name,
                z_by_seed_and_step=b_coords,
                sample_ghmc_diag=sample_ghmc_diag0,
                window_steps=window_steps,
                fit_seeds=fit_seeds,
                base_ev_offset=800000,
            )
            locked_window_results_f0[b_name] = res_b
            print(
                f"  [Locked Window Fold 0] {b_name} ({time.perf_counter()-t_b0:.1f}s): "
                f"A_2x={res_b['mean_max_upward_A_2x']:.6f}, "
                f"late_med_G={res_b['mean_late_median_G']:.6f}, "
                f"term_G={res_b['mean_terminal_G_20k']:.6f}, "
                f"term_R2x={res_b['mean_terminal_R2_cross_20k']:+.6f}",
                flush=True,
            )

        # 4. Confirm the selected repairs on Fold 1's training data over t = 10,000..20,000
        print("\n  [Fold 1 Confirmation] Evaluating baseline vs repairs on Fold 1 (t=10k..20k)...", flush=True)
        f1 = prepare_stage1_fold(fold=1, mode="full")
        y_tr1 = np.asarray(f1["y_train"], dtype=np.int64)
        model1 = RegularizedHorseshoeLogisticModel(f1["X_train"], y_tr1)
        prims1 = make_fold_primitives(model1, f1["X_test"])
        sample_ghmc_diag1, _ = build_diagnostic_frozen_samplers(model1, prims1)

        with open(CACHE_DIR / "fold1_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_f1 = pickle.load(f)
        f1_n128_path = CACHE_DIR / "fold1_Blocked-ESS_N128_K4_T20000_ckpt1000.pkl"
        if f1_n128_path.exists():
            with open(f1_n128_path, "rb") as f:
                p20_n128_f1 = pickle.load(f)
        else:
            print("  [Fold 1] Running Blocked-ESS (N=128, K=4, T=20000) confirmation fit...", flush=True)
            p20_n128_f1 = run_efp_blocked_ess_multi_seed(
                model=model1,
                fold=1,
                fit_seeds=fit_seeds,
                N=128,
                K_sweeps=4,
                T=20000,
                checkpoint_every=1000,
                prims=prims1,
            )
            with open(f1_n128_path, "wb") as f:
                pickle.dump(p20_n128_f1, f)
            print(f"  Saved {f1_n128_path}", flush=True)
        with open(CACHE_DIR / "fold1_GHMCplusMEADS_N32_K4_T20000_ckpt1000.pkl", "rb") as f:
            p20_ghmc32_f1 = pickle.load(f)

        branches_f1_coords = {
            "1_Baseline_Blocked-ESS_N32_K4_raw": extract_cached_window(
                p20_f1, trailing=False
            ),
            "2_Repair_ParticleNoise_Blocked-ESS_N128_K4_full": extract_cached_window(
                p20_n128_f1, trailing=False
            ),
            "3_Kernel_GHMC-MEADS_N32_K4_full": extract_cached_window(
                p20_ghmc32_f1, trailing=False
            ),
            "4_Repair_TrailingAvg_Blocked-ESS_N32_K4_own_Qzbar": extract_cached_window(
                p20_f1, trailing=True
            ),
            "5_Combined_Blocked-ESS_N128_K4_plus_TrailingAvg_own_Qzbar": extract_cached_window(
                p20_n128_f1, trailing=True
            ),
        }

        locked_window_results_f1 = {}
        for b_name, b_coords in branches_f1_coords.items():
            t_b0 = time.perf_counter()
            res_b = evaluate_locked_window_branch(
                branch_name=f"Fold1_{b_name}",
                z_by_seed_and_step=b_coords,
                sample_ghmc_diag=sample_ghmc_diag1,
                window_steps=window_steps,
                fit_seeds=fit_seeds,
                base_ev_offset=850000,
            )
            locked_window_results_f1[b_name] = res_b
            print(
                f"  [Locked Window Fold 1] {b_name} ({time.perf_counter()-t_b0:.1f}s): "
                f"A_2x={res_b['mean_max_upward_A_2x']:.6f}, "
                f"late_med_G={res_b['mean_late_median_G']:.6f}, "
                f"term_G={res_b['mean_terminal_G_20k']:.6f}, "
                f"term_R2x={res_b['mean_terminal_R2_cross_20k']:+.6f}",
                flush=True,
            )

        sec3_out = {
            "dense_consecutive_step_windows_fold0": dense_windows_by_seed,
            "hold_z_fixed_sweep_lag_checks_fold0": hold_z_fixed_checks,
            "local_gain_eigenvalue_tests_fold0": local_gain_tests,
            "locked_window_10k_to_20k_fold0": locked_window_results_f0,
            "locked_window_10k_to_20k_fold1_confirmation": locked_window_results_f1,
        }
        with open(sec3_json_path, "w") as f:
            json.dump(sec3_out, f, indent=2)
        print("Saved results/mile/diagnostic_section3_mechanisms_and_repairs.json", flush=True)

        gc.collect()
        jax.clear_caches()

    # -------------------------------------------------------------------------
    # STAGE 4: Matched c=1 (lambda_n = n_train) PrO vs Ordinary Bayes Comparison
    #          Across Folds 0-4 + Inner Validation Split + Objective Reconciliation
    # -------------------------------------------------------------------------
    print("\n=====================================================================", flush=True)
    print("STAGE 4: Matched c=1 (lambda_n = n_train) PrO vs Ordinary Bayes (Folds 0-4)", flush=True)
    print("=====================================================================", flush=True)

    c1_results: Dict[str, Any] = {
        "metadata": {
            "c_value": 1.0,
            "lambda_n_rule": "lambda_n = n_train (318, 319, or 320)",
            "split_seed": split_seed,
            "fit_seeds": fit_seeds,
            "outer_steps_T": 20000,
            "alpha_t_schedule": "2.0 / (t + 20.0)",
        },
        "per_fold": {},
        "fold0_c1_repaired_N128_comparison": {},
        "fold0_inner_validation_split_analysis": {},
        "reconciled_objectives_historical_c05608_vs_matched_c1": {},
        "summary_fold0": {},
        "summary_5fold": {},
    }
    c1_npz: Dict[str, np.ndarray] = {}

    for fold in range(5):
        t_f0 = time.perf_counter()
        eval_cache_path = CACHE_DIR / f"stage4_fold{fold}_eval_cache.pkl"
        if eval_cache_path.exists():
            with open(eval_cache_path, "rb") as f:
                cached_fold = pickle.load(f)
            c1_results["per_fold"][str(fold)] = cached_fold["fold_rec"]
            c1_npz.update(cached_fold["fold_npz"])
            if fold == 0 and "fold0_c1_repaired_N128_comparison" in cached_fold:
                c1_results["fold0_c1_repaired_N128_comparison"] = cached_fold[
                    "fold0_c1_repaired_N128_comparison"
                ]
            print(f"  Loaded cached Stage 4 evaluation for Fold {fold} ({eval_cache_path})", flush=True)
            continue

        f_data = prepare_stage1_fold(fold=fold, mode="full")
        y_tr = np.asarray(f_data["y_train"], dtype=np.int64)
        y_te = np.asarray(f_data["y_test"], dtype=np.int64)
        n_tr = len(y_tr)

        # Construct model with c = 1.0 (lambda_n = n_train => lam_coef = sqrt(n_train))
        model_c1 = RegularizedHorseshoeLogisticModel(
            f_data["X_train"], y_tr, lam_coef=math.sqrt(float(n_tr))
        )
        assert abs(model_c1.c - 1.0) < 1e-12, f"Expected c=1.0, got {model_c1.c}"
        assert abs(model_c1.lam - float(n_tr)) < 1e-9

        prims_c1 = make_fold_primitives(model_c1, f_data["X_test"])
        sample_ghmc_c1, _ = build_diagnostic_frozen_samplers(model_c1, prims_c1)
        sample_power_bayes_c1, sample_bridge_c1 = build_power_bayes_and_ti_samplers(
            model=model_c1,
            X_test=f_data["X_test"],
            K_chains=32,
            B_warmup=500,
            M_samples=500,
            B_ti_warmup=250,
            M_ti_samples=250,
            L_f=3,
        )

        # Fit or load instrumented Blocked-ESS (N=32, K=4, T=20,000, c=1.0)
        cache_c1_path = CACHE_DIR / f"fold{fold}_c1_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl"
        if cache_c1_path.exists():
            with open(cache_c1_path, "rb") as f:
                efp_c1_n32 = pickle.load(f)
        else:
            _, run_chunk_c1, run_dense_c1 = build_bess_step_and_chunk_fns(
                prims_c1, N=32, K_sweeps=4
            )
            efp_c1_n32 = {}
            for s in fit_seeds:
                k_bank, k_fit, k_pred = make_mile_seed_keys(split_seed, fold, s)
                _, k_loop = jax.random.split(k_fit)
                w_0 = jax.random.normal(k_bank, shape=(32, model_c1.d), dtype=jnp.float64)
                th = model_c1.white_to_theta(w_0).astype(jnp.float32)
                lz = jnp.full((n_tr,), math.log(0.5), dtype=jnp.float64)

                # Instrument from step 1: capture dense updates at t=0..50
                h_start = run_dense_c1(th, lz, k_loop, jnp.int32(0), 50)
                cks = []
                cum_el = 0.0
                h_mid = None
                for c_idx in range(20):
                    t_c0 = time.perf_counter()
                    if c_idx == 10:
                        h_mid = run_dense_c1(th, lz, k_loop, jnp.int32(10000), 50)
                    th, lz, k_loop, acc_c, ess_c, sl_c = run_chunk_c1(
                        th, lz, k_loop, jnp.int32(c_idx * 1000)
                    )
                    jax.block_until_ready(lz)
                    cum_el += time.perf_counter() - t_c0
                    step_now = (c_idx + 1) * 1000
                    lz_np = np.asarray(lz, dtype=np.float64)
                    cks.append(
                        {
                            "step": int(step_now),
                            "fit_elapsed_s": float(cum_el),
                            "evals": int(32 + step_now * 32 * 4 * 3),
                            "log_z": lz_np.copy(),
                            "z": np.exp(lz_np),
                            "mean_accept": float(acc_c),
                            "ess_angle_evals_per_particle_sweep": float(
                                int(ess_c) / float(1000 * 4 * 32)
                            ),
                            "slice_tau_evals_per_particle_sweep": float(
                                int(sl_c) / float(1000 * 4 * 32)
                            ),
                        }
                    )
                h_end = run_dense_c1(th, lz, k_loop, jnp.int32(20000), 50)

                efp_c1_n32[s] = {
                    "config_name": "Blocked-ESS (N=32, K=4, c=1.0)",
                    "kernel": "Blocked-ESS",
                    "fold": int(fold),
                    "fit_seed": int(s),
                    "c": 1.0,
                    "lam_n": float(n_tr),
                    "N": 32,
                    "K": 4,
                    "T": 20000,
                    "alpha_t_schedule": "2.0 / (t + 20.0)",
                    "status": "completed",
                    "z_final": cks[-1]["z"],
                    "log_z_final": cks[-1]["log_z"],
                    "theta_final": np.asarray(th, dtype=np.float32),
                    "key_final": np.asarray(k_loop),
                    "pred_key": np.asarray(k_pred),
                    "checkpoints": cks,
                    "dense_window_0_50_z_pat0": [
                        float(x) for x in np.asarray(h_start[0][:10, 0])
                    ],
                    "dense_window_0_50_m_pat0": [
                        float(x) for x in np.asarray(h_start[1][:10, 0])
                    ],
                    "dense_window_10000_10050_m_pat0": [
                        float(x) for x in np.asarray(h_mid[1][:10, 0])
                    ]
                    if h_mid is not None
                    else [],
                    "dense_window_20000_20050_m_pat0": [
                        float(x) for x in np.asarray(h_end[1][:10, 0])
                    ],
                }
            with open(cache_c1_path, "wb") as f:
                pickle.dump(efp_c1_n32, f)
            print(f"  Saved {cache_c1_path}", flush=True)

        fold_rec: Dict[str, Any] = {
            "n_train": int(n_tr),
            "n_test": int(len(y_te)),
            "lam_n": float(n_tr),
            "c": 1.0,
            "seeds": {},
        }
        c1_npz[f"fold{fold}_y_train"] = y_tr
        c1_npz[f"fold{fold}_y_test"] = y_te

        for s in fit_seeds:
            r_c1 = efp_c1_n32[s]
            cks_c1 = r_c1["checkpoints"]
            z_term = np.asarray(r_c1["z_final"], dtype=np.float64)
            lz_term = jnp.asarray(r_c1["log_z_final"], dtype=jnp.float64)

            # Trailing-half coordinate z_bar_{10k:20k}
            z_trail = np.mean(
                [np.asarray(c["z"], dtype=np.float64) for c in cks_c1[9:]], axis=0
            )
            lz_trail = jnp.asarray(np.log(z_trail), dtype=np.float64)

            # Evaluate Q_{z_term}^{(c=1)} with 2x ensembles (A & B)
            ev_A = 950000 + fold * 10000 + s * 100 + 20
            ev_B = ev_A + 500000
            phi_QA_j, te_QA_j, _, _ = sample_ghmc_c1(lz_term, jax.random.PRNGKey(ev_A))
            phi_QB_j, te_QB_j, _, _ = sample_ghmc_c1(lz_term, jax.random.PRNGKey(ev_B))

            # Evaluate Q_{z_trail}^{(c=1)} on its OWN Q_{z_trail} with 2x ensembles (A & B)
            phi_QtA_j, te_QtA_j, _, _ = sample_ghmc_c1(
                lz_trail, jax.random.PRNGKey(ev_A + 50)
            )
            phi_QtB_j, te_QtB_j, _, _ = sample_ghmc_c1(
                lz_trail, jax.random.PRNGKey(ev_B + 50)
            )
            jax.block_until_ready(phi_QtB_j)

            phi_Q_term_2x = np.concatenate(
                [
                    np.asarray(phi_QA_j, dtype=np.float64),
                    np.asarray(phi_QB_j, dtype=np.float64),
                ],
                axis=0,
            )
            te_Q_term_2x = np.concatenate(
                [
                    np.asarray(te_QA_j, dtype=np.float64),
                    np.asarray(te_QB_j, dtype=np.float64),
                ],
                axis=0,
            )
            phi_Q_trail_2x = np.concatenate(
                [
                    np.asarray(phi_QtA_j, dtype=np.float64),
                    np.asarray(phi_QtB_j, dtype=np.float64),
                ],
                axis=0,
            )
            te_Q_trail_2x = np.concatenate(
                [
                    np.asarray(te_QtA_j, dtype=np.float64),
                    np.asarray(te_QtB_j, dtype=np.float64),
                ],
                axis=0,
            )

            qz_term_metrics = score_full_predictive_metrics(
                phi_Q_term_2x, te_Q_term_2x, y_tr, y_te
            )
            qz_trail_metrics = score_full_predictive_metrics(
                phi_Q_trail_2x, te_Q_trail_2x, y_tr, y_te
            )

            mu_QA = np.mean(np.asarray(phi_QA_j, dtype=np.float64), axis=(0, 1))
            mu_QB = np.mean(np.asarray(phi_QB_j, dtype=np.float64), axis=(0, 1))
            G_term_2x, R_term_2x, _ = compute_gap_and_residual(
                qz_term_metrics["m_train"], z_term
            )
            R2x_term = float(np.mean((mu_QA - z_term) * (mu_QB - z_term)))

            mu_QtA = np.mean(np.asarray(phi_QtA_j, dtype=np.float64), axis=(0, 1))
            mu_QtB = np.mean(np.asarray(phi_QtB_j, dtype=np.float64), axis=(0, 1))
            G_trail_2x, R_trail_2x, _ = compute_gap_and_residual(
                qz_trail_metrics["m_train"], z_trail
            )
            R2x_trail = float(np.mean((mu_QtA - z_trail) * (mu_QtB - z_trail)))

            cert_term = compute_extended_certificate(
                z=z_term, phi_draws=phi_Q_term_2x, num_checkpoints_in_family=20
            )
            cert_trail = compute_extended_certificate(
                z=z_trail, phi_draws=phi_Q_trail_2x, num_checkpoints_in_family=20
            )

            # Sample Ordinary Bayes (c = 1.0) using identical initialization & seed keys
            k_bank, k_fit, _ = make_mile_seed_keys(split_seed, fold, s)
            k_mom, k_loop = jax.random.split(k_fit)
            w_0 = jax.random.normal(k_bank, shape=(32, model_c1.d), dtype=jnp.float64)
            th_0 = model_c1.white_to_active_theta(w_0)
            mom_0 = (
                jax.random.normal(k_mom, shape=(32, model_c1.d), dtype=jnp.float64)
                * model_c1.P_inv_sqrt[None, :]
            )
            da_0 = _init_mile_da(jnp.full((32,), 0.025, dtype=jnp.float64))

            lphi_ob_j, te_ob_j, _, _, _, _, _ = sample_power_bayes_c1(
                th_0, mom_0, da_0, k_loop, jnp.float64(1.0)
            )
            jax.block_until_ready(lphi_ob_j)
            lphi_ob = np.asarray(lphi_ob_j, dtype=np.float64)
            te_ob = np.asarray(te_ob_j, dtype=np.float64)
            phi_ob = np.exp(lphi_ob)
            ob_metrics = score_full_predictive_metrics(phi_ob, te_ob, y_tr, y_te)

            # Proposition 2 Objective & Thermodynamic Integration at c = 1.0 (for both z_term and z_trail)
            boot_ob_c1_term = bootstrap_H_and_objectives(
                phi_P_draws=phi_ob,
                phi_Q_draws=phi_Q_term_2x,
                z=z_term,
                lam_n=float(n_tr),
                seed=402600 + fold * 100 + s,
            )
            jensen_ob_c1_term = jensen_subtype_lower_bound(
                z_term, ob_metrics["m_train"], y_tr
            )
            boot_lam_H_term = boot_ob_c1_term.pop("_boot_lam_H_chain")
            ti_ob_c1_term = estimate_kl_thermodynamic_integration(
                sample_bridge_node=sample_bridge_c1,
                th_0=th_0,
                mom_0=mom_0,
                da_0=da_0,
                base_key=jax.random.fold_in(k_loop, 7000 + fold * 10 + s),
                lz_jnp=lz_term,
                power_c=1.0,
                c_n=1.0,
                phi_Q_draws=phi_Q_term_2x,
                lphi_P_draws=lphi_ob,
                z_np=z_term,
                boot_lam_H_chain=boot_lam_H_term,
                seed=402900 + fold * 100 + s,
            )
            # Explicitly record plug-in exact sum vs bootstrap-mean sum
            ti_ob_c1_term["J_P_minus_J_Qz_plugin_exact"] = float(
                ti_ob_c1_term["KL_P_given_Qz_lobatto"] + boot_ob_c1_term["lam_n_H_P_z"]
            )
            ti_ob_c1_term["J_P_minus_J_Qz_bootstrap_mean"] = float(
                ti_ob_c1_term["J_P_minus_J_Qz_lobatto"]
            )
            ti_ob_c1_term["jensen_bootstrap_shift_lam_H"] = float(
                np.mean(boot_lam_H_term) - boot_ob_c1_term["lam_n_H_P_z"]
            )

            boot_ob_c1_trail = bootstrap_H_and_objectives(
                phi_P_draws=phi_ob,
                phi_Q_draws=phi_Q_trail_2x,
                z=z_trail,
                lam_n=float(n_tr),
                seed=412600 + fold * 100 + s,
            )
            boot_lam_H_trail = boot_ob_c1_trail.pop("_boot_lam_H_chain")
            ti_ob_c1_trail = estimate_kl_thermodynamic_integration(
                sample_bridge_node=sample_bridge_c1,
                th_0=th_0,
                mom_0=mom_0,
                da_0=da_0,
                base_key=jax.random.fold_in(k_loop, 7500 + fold * 10 + s),
                lz_jnp=lz_trail,
                power_c=1.0,
                c_n=1.0,
                phi_Q_draws=phi_Q_trail_2x,
                lphi_P_draws=lphi_ob,
                z_np=z_trail,
                boot_lam_H_chain=boot_lam_H_trail,
                seed=412900 + fold * 100 + s,
            )
            ti_ob_c1_trail["J_P_minus_J_Qz_plugin_exact"] = float(
                ti_ob_c1_trail["KL_P_given_Qz_lobatto"]
                + boot_ob_c1_trail["lam_n_H_P_z"]
            )

            c1_npz[f"fold{fold}_seed{s}_z_c1_term"] = z_term
            c1_npz[f"fold{fold}_seed{s}_z_c1_trail"] = z_trail
            c1_npz[f"fold{fold}_seed{s}_m_Qz_c1_term"] = qz_term_metrics["m_train"]
            c1_npz[f"fold{fold}_seed{s}_m_Qz_c1_trail"] = qz_trail_metrics["m_train"]
            c1_npz[f"fold{fold}_seed{s}_te_nll_Qz_c1_term"] = qz_term_metrics[
                "test_patient_nll"
            ]
            c1_npz[f"fold{fold}_seed{s}_te_nll_Qz_c1_trail"] = qz_trail_metrics[
                "test_patient_nll"
            ]
            c1_npz[f"fold{fold}_seed{s}_m_OB"] = ob_metrics["m_train"]
            c1_npz[f"fold{fold}_seed{s}_te_nll_OB"] = ob_metrics["test_patient_nll"]

            def clean_dict(d):
                return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

            fold_rec["seeds"][str(s)] = {
                "terminal_z_20k": {
                    "G_2x": G_term_2x,
                    "R_2x": R_term_2x,
                    "R2_cross": R2x_term,
                    "U_G_sim_2x": float(cert_term["U_G_simultaneous_ci"]),
                    "z_train_loss": loss_L_and_subtypes(z_term, y_tr),
                    "Qz_metrics": clean_dict(qz_term_metrics),
                    "objective_vs_ordinary_bayes": {
                        **boot_ob_c1_term,
                        "jensen_subtype_check": jensen_ob_c1_term,
                        "thermodynamic_integration": ti_ob_c1_term,
                    },
                },
                "repaired_trailing_zbar_10k_20k": {
                    "G_2x_on_own_Qzbar": G_trail_2x,
                    "R_2x_on_own_Qzbar": R_trail_2x,
                    "R2_cross_on_own_Qzbar": R2x_trail,
                    "U_G_sim_2x": float(cert_trail["U_G_simultaneous_ci"]),
                    "zbar_train_loss": loss_L_and_subtypes(z_trail, y_tr),
                    "Qzbar_metrics": clean_dict(qz_trail_metrics),
                    "objective_vs_ordinary_bayes": {
                        **boot_ob_c1_trail,
                        "thermodynamic_integration": ti_ob_c1_trail,
                    },
                },
                "ordinary_bayes_metrics": clean_dict(ob_metrics),
            }
            print(
                f"  [c=1 Fold {fold} Seed {s}] "
                f"G_term={G_term_2x:.6f} -> G_zbar={G_trail_2x:.6f} | "
                f"TrNLL(Q_z)={qz_term_metrics['train_nll_pooled']:.4f} vs OB={ob_metrics['train_nll_pooled']:.4f} | "
                f"TeNLL(Q_z)={qz_term_metrics['test_nll_pooled']:.4f} (zbar={qz_trail_metrics['test_nll_pooled']:.4f}) vs OB={ob_metrics['test_nll_pooled']:.4f} | "
                f"J(OB)-J(Q_z)={ti_ob_c1_term['J_P_minus_J_Qz_plugin_exact']:+.2f}",
                flush=True,
            )

        # On Fold 0, also run the locked window (10k..20k) at c=1.0 and N=128, K=4 at c=1.0
        if fold == 0:
            z_c1_raw_w = extract_cached_window(efp_c1_n32, trailing=False)
            z_c1_trail_w = extract_cached_window(efp_c1_n32, trailing=True)
            c1_results["fold0_c1_repaired_N128_comparison"] = {
                "c1_Blocked-ESS_N32_K4_raw_window_10k_20k": evaluate_locked_window_branch(
                    "c1_N32_K4_raw",
                    z_c1_raw_w,
                    sample_ghmc_c1,
                    window_steps=window_steps,
                    fit_seeds=fit_seeds,
                    base_ev_offset=960000,
                ),
                "c1_Blocked-ESS_N32_K4_trailing_own_Qzbar_window_10k_20k": evaluate_locked_window_branch(
                    "c1_N32_K4_trailing",
                    z_c1_trail_w,
                    sample_ghmc_c1,
                    window_steps=window_steps,
                    fit_seeds=fit_seeds,
                    base_ev_offset=970000,
                ),
            }

        c1_results["per_fold"][str(fold)] = fold_rec
        fold_npz_sub = {k: v for k, v in c1_npz.items() if k.startswith(f"fold{fold}_")}
        with open(eval_cache_path, "wb") as f:
            pickle.dump(
                {
                    "fold_rec": fold_rec,
                    "fold_npz": fold_npz_sub,
                    "fold0_c1_repaired_N128_comparison": c1_results.get(
                        "fold0_c1_repaired_N128_comparison", {}
                    )
                    if fold == 0
                    else {},
                },
                f,
            )
        print(f"Completed c=1 Fold {fold} in {time.perf_counter()-t_f0:.1f}s (saved {eval_cache_path})", flush=True)
        gc.collect()
        jax.clear_caches()

    # 5. Verified Inner Validation Split on Fold 0 Training Data (254 inner-train / 64 inner-val)
    print("\n  [Inner Validation Split] Running verified inner validation split on Fold 0 training data...", flush=True)
    rng_split = np.random.default_rng(202699)
    idx_c13 = np.where(y_tr0 == 0)[0]
    idx_c14 = np.where(y_tr0 == 1)[0]
    rng_split.shuffle(idx_c13)
    rng_split.shuffle(idx_c14)
    n_val_c13 = int(round(0.20 * len(idx_c13)))  # 61
    n_val_c14 = max(2, int(round(0.20 * len(idx_c14))))  # 3
    inner_val_idx = np.sort(
        np.concatenate([idx_c13[:n_val_c13], idx_c14[:n_val_c14]])
    )
    inner_tr_idx = np.sort(
        np.concatenate([idx_c13[n_val_c13:], idx_c14[n_val_c14:]])
    )

    X_in_tr = f0["X_train"][inner_tr_idx]
    y_in_tr = y_tr0[inner_tr_idx]
    X_in_val = f0["X_train"][inner_val_idx]
    y_in_val = y_tr0[inner_val_idx]
    in_val_ids = [str(f0["train_patient_ids"][i]) for i in inner_val_idx]

    model_in = RegularizedHorseshoeLogisticModel(
        X_in_tr, y_in_tr, lam_coef=math.sqrt(float(len(y_in_tr)))
    )
    prims_in = make_fold_primitives(model_in, X_in_val)
    samplers_in = build_frozen_cert_and_pred_samplers(model_in, prims_in)
    _, run_chunk_in, _ = build_bess_step_and_chunk_fns(prims_in, N=32, K_sweeps=4)

    inner_traj_by_step = {st: [] for st in range(1000, 20001, 1000)}
    for s in fit_seeds:
        k_bank, k_fit, _ = make_mile_seed_keys(split_seed, 0, s)
        _, k_loop = jax.random.split(k_fit)
        w_0 = jax.random.normal(k_bank, shape=(32, model_in.d), dtype=jnp.float64)
        th_in = model_in.white_to_theta(w_0).astype(jnp.float32)
        lz_in = jnp.full((model_in.n,), math.log(0.5), dtype=jnp.float64)
        for c_idx in range(20):
            th_in, lz_in, k_loop, _, _, _ = run_chunk_in(
                th_in, lz_in, k_loop, jnp.int32(c_idx * 1000)
            )
            st_now = (c_idx + 1) * 1000
            phi_d, val_d = samplers_in["sample_cert_and_test"](
                lz_in, jax.random.PRNGKey(980000 + s * 100 + c_idx)
            )
            jax.block_until_ready(val_d)
            phi_np = np.asarray(phi_d, dtype=np.float64)
            val_np = np.asarray(val_d, dtype=np.float64)
            m_in = np.mean(phi_np, axis=(0, 1))
            z_in = np.exp(np.asarray(lz_in, dtype=np.float64))
            G_in, _, _ = compute_gap_and_residual(m_in, z_in)
            tr_sc = loss_L_and_subtypes(m_in, y_in_tr)
            val_sc = score_predictions_from_log_c14_draws(val_np, y_in_val)
            inner_traj_by_step[st_now].append(
                {
                    "G_hat": G_in,
                    "inner_train_nll": tr_sc["pooled"],
                    "inner_val_nll": float(val_sc["nll_pooled"]),
                    "inner_val_nll_c13": float(val_sc["nll_c13"]),
                    "inner_val_nll_c14": float(val_sc["nll_c14"]),
                }
            )

    c1_results["fold0_inner_validation_split_analysis"] = {
        "n_inner_train": int(len(y_in_tr)),
        "n_inner_val": int(len(y_in_val)),
        "inner_val_c13": int(np.sum(y_in_val == 0)),
        "inner_val_c14": int(np.sum(y_in_val == 1)),
        "inner_val_patient_ids": in_val_ids,
        "trajectory_1k_to_20k": [
            {
                "step": st,
                "G_hat_mean": float(
                    np.mean([x["G_hat"] for x in inner_traj_by_step[st]])
                ),
                "inner_train_nll_mean": float(
                    np.mean([x["inner_train_nll"] for x in inner_traj_by_step[st]])
                ),
                "inner_val_nll_mean": float(
                    np.mean([x["inner_val_nll"] for x in inner_traj_by_step[st]])
                ),
                "inner_val_nll_c13_mean": float(
                    np.mean([x["inner_val_nll_c13"] for x in inner_traj_by_step[st]])
                ),
                "inner_val_nll_c14_mean": float(
                    np.mean([x["inner_val_nll_c14"] for x in inner_traj_by_step[st]])
                ),
            }
            for st in range(1000, 20001, 1000)
        ],
    }

    # 6. Summarize Folds 0 and 0-4 for c=1 (both terminal z and trailing z_bar)
    def summarize_c1_folds(target_folds: List[int]) -> Dict[str, Any]:
        all_y_tr, all_y_te = [], []
        pat_tr_term, pat_tr_trail, pat_tr_ob = [], [], []
        pat_te_term, pat_te_trail, pat_te_ob = [], [], []

        G_term_l, G_trail_l = [], []
        H_term_l, lamH_term_l, KL_term_l, J_plug_term_l, J_boot_term_l = (
            [],
            [],
            [],
            [],
            [],
        )
        H_trail_l, lamH_trail_l, KL_trail_l, J_plug_trail_l = [], [], [], []
        seed_sd_te_term, seed_sd_te_trail = [], []

        for fl in target_folds:
            f_rec = c1_results["per_fold"][str(fl)]
            y_tr_fl = c1_npz[f"fold{fl}_y_train"]
            y_te_fl = c1_npz[f"fold{fl}_y_test"]
            all_y_tr.append(y_tr_fl)
            all_y_te.append(y_te_fl)

            fl_tr_tm, fl_tr_tr, fl_tr_ob = [], [], []
            fl_te_tm, fl_te_tr, fl_te_ob = [], [], []
            for s in fit_seeds:
                sr = f_rec["seeds"][str(s)]
                tm = sr["terminal_z_20k"]
                tr = sr["repaired_trailing_zbar_10k_20k"]
                G_term_l.append(tm["G_2x"])
                G_trail_l.append(tr["G_2x_on_own_Qzbar"])

                ob_tm = tm["objective_vs_ordinary_bayes"]
                ti_tm = ob_tm["thermodynamic_integration"]
                H_term_l.append(ob_tm["H_P_z"])
                lamH_term_l.append(ob_tm["lam_n_H_P_z"])
                KL_term_l.append(ti_tm["KL_P_given_Qz_lobatto"])
                J_plug_term_l.append(ti_tm["J_P_minus_J_Qz_plugin_exact"])
                J_boot_term_l.append(ti_tm["J_P_minus_J_Qz_bootstrap_mean"])

                ob_tr = tr["objective_vs_ordinary_bayes"]
                ti_tr = ob_tr["thermodynamic_integration"]
                H_trail_l.append(ob_tr["H_P_z"])
                lamH_trail_l.append(ob_tr["lam_n_H_P_z"])
                KL_trail_l.append(ti_tr["KL_P_given_Qz_lobatto"])
                J_plug_trail_l.append(ti_tr["J_P_minus_J_Qz_plugin_exact"])

                fl_tr_tm.append(
                    -np.log(np.clip(c1_npz[f"fold{fl}_seed{s}_m_Qz_c1_term"], 1e-300, 1.0))
                )
                fl_tr_tr.append(
                    -np.log(np.clip(c1_npz[f"fold{fl}_seed{s}_m_Qz_c1_trail"], 1e-300, 1.0))
                )
                fl_tr_ob.append(
                    -np.log(np.clip(c1_npz[f"fold{fl}_seed{s}_m_OB"], 1e-300, 1.0))
                )
                fl_te_tm.append(c1_npz[f"fold{fl}_seed{s}_te_nll_Qz_c1_term"])
                fl_te_tr.append(c1_npz[f"fold{fl}_seed{s}_te_nll_Qz_c1_trail"])
                fl_te_ob.append(c1_npz[f"fold{fl}_seed{s}_te_nll_OB"])

            # Pool each patient's prediction/NLL over the 3 fit seeds first
            pat_tr_term.append(np.mean(fl_tr_tm, axis=0))
            pat_tr_trail.append(np.mean(fl_tr_tr, axis=0))
            pat_tr_ob.append(np.mean(fl_tr_ob, axis=0))
            pat_te_term.append(np.mean(fl_te_tm, axis=0))
            pat_te_trail.append(np.mean(fl_te_tr, axis=0))
            pat_te_ob.append(np.mean(fl_te_ob, axis=0))

            seed_sd_te_term.append(
                float(np.std([ np.mean(x) for x in fl_te_tm ], ddof=1))
            )
            seed_sd_te_trail.append(
                float(np.std([ np.mean(x) for x in fl_te_tr ], ddof=1))
            )

        y_tr_cat = np.concatenate(all_y_tr)
        y_te_cat = np.concatenate(all_y_te)
        tr_tm_cat = np.concatenate(pat_tr_term)
        tr_tr_cat = np.concatenate(pat_tr_trail)
        tr_ob_cat = np.concatenate(pat_tr_ob)
        te_tm_cat = np.concatenate(pat_te_term)
        te_tr_cat = np.concatenate(pat_te_trail)
        te_ob_cat = np.concatenate(pat_te_ob)

        def paired_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> Dict[str, float]:
            d = a - b
            c13 = y == 0
            c14 = y == 1
            return {
                "mean_diff_pooled": float(np.mean(d)),
                "se_diff_pooled": float(np.std(d, ddof=1) / math.sqrt(len(d))),
                "mean_diff_c13": float(np.mean(d[c13])),
                "se_diff_c13": float(np.std(d[c13], ddof=1) / math.sqrt(int(np.sum(c13)))),
                "mean_diff_c14": float(np.mean(d[c14])),
                "se_diff_c14": float(np.std(d[c14], ddof=1) / math.sqrt(int(np.sum(c14)))),
            }

        k_r = len(G_term_l)
        return {
            "n_runs": k_r,
            "n_test_patients": int(len(y_te_cat)),
            "G_2x_terminal_mean": float(np.mean(G_term_l)),
            "G_2x_trailing_mean": float(np.mean(G_trail_l)),
            "predictive_nll": {
                "PrO_c1_terminal_train_nll_pooled": float(np.mean(tr_tm_cat)),
                "PrO_c1_terminal_train_nll_c13": float(np.mean(tr_tm_cat[y_tr_cat == 0])),
                "PrO_c1_terminal_train_nll_c14": float(np.mean(tr_tm_cat[y_tr_cat == 1])),
                "PrO_c1_terminal_test_nll_pooled": float(np.mean(te_tm_cat)),
                "PrO_c1_terminal_test_nll_se": float(
                    np.std(te_tm_cat, ddof=1) / math.sqrt(len(te_tm_cat))
                ),
                "PrO_c1_terminal_test_nll_c13": float(np.mean(te_tm_cat[y_te_cat == 0])),
                "PrO_c1_terminal_test_nll_c14": float(np.mean(te_tm_cat[y_te_cat == 1])),
                "PrO_c1_terminal_test_seed_sd_mean": float(np.mean(seed_sd_te_term)),
                "PrO_c1_trailing_train_nll_pooled": float(np.mean(tr_tr_cat)),
                "PrO_c1_trailing_train_nll_c13": float(np.mean(tr_tr_cat[y_tr_cat == 0])),
                "PrO_c1_trailing_train_nll_c14": float(np.mean(tr_tr_cat[y_tr_cat == 1])),
                "PrO_c1_trailing_test_nll_pooled": float(np.mean(te_tr_cat)),
                "PrO_c1_trailing_test_nll_se": float(
                    np.std(te_tr_cat, ddof=1) / math.sqrt(len(te_tr_cat))
                ),
                "PrO_c1_trailing_test_nll_c13": float(np.mean(te_tr_cat[y_te_cat == 0])),
                "PrO_c1_trailing_test_nll_c14": float(np.mean(te_tr_cat[y_te_cat == 1])),
                "PrO_c1_trailing_test_seed_sd_mean": float(np.mean(seed_sd_te_trail)),
                "OrdinaryBayes_train_nll_pooled": float(np.mean(tr_ob_cat)),
                "OrdinaryBayes_train_nll_c13": float(np.mean(tr_ob_cat[y_tr_cat == 0])),
                "OrdinaryBayes_train_nll_c14": float(np.mean(tr_ob_cat[y_tr_cat == 1])),
                "OrdinaryBayes_test_nll_pooled": float(np.mean(te_ob_cat)),
                "OrdinaryBayes_test_nll_se": float(
                    np.std(te_ob_cat, ddof=1) / math.sqrt(len(te_ob_cat))
                ),
                "OrdinaryBayes_test_nll_c13": float(np.mean(te_ob_cat[y_te_cat == 0])),
                "OrdinaryBayes_test_nll_c14": float(np.mean(te_ob_cat[y_te_cat == 1])),
            },
            "paired_differences_EFP_minus_OrdinaryBayes": {
                "train_EFP_c1_terminal_minus_OB": paired_diff(tr_tm_cat, tr_ob_cat, y_tr_cat),
                "test_EFP_c1_terminal_minus_OB": paired_diff(te_tm_cat, te_ob_cat, y_te_cat),
                "train_EFP_c1_trailing_minus_OB": paired_diff(tr_tr_cat, tr_ob_cat, y_tr_cat),
                "test_EFP_c1_trailing_minus_OB": paired_diff(te_tr_cat, te_ob_cat, y_te_cat),
            },
            "regularized_objective_OrdinaryBayes_minus_Qz_c1": {
                "terminal_H_mean": float(np.mean(H_term_l)),
                "terminal_lam_n_H_mean": float(np.mean(lamH_term_l)),
                "terminal_lam_n_H_se": float(np.std(lamH_term_l, ddof=1) / math.sqrt(k_r)),
                "terminal_KL_mean": float(np.mean(KL_term_l)),
                "terminal_KL_se": float(np.std(KL_term_l, ddof=1) / math.sqrt(k_r)),
                "terminal_J_diff_plugin_exact_mean": float(np.mean(J_plug_term_l)),
                "terminal_J_diff_plugin_exact_se": float(
                    np.std(J_plug_term_l, ddof=1) / math.sqrt(k_r)
                ),
                "terminal_J_diff_bootstrap_mean": float(np.mean(J_boot_term_l)),
                "trailing_lam_n_H_mean": float(np.mean(lamH_trail_l)),
                "trailing_KL_mean": float(np.mean(KL_trail_l)),
                "trailing_J_diff_plugin_exact_mean": float(np.mean(J_plug_trail_l)),
            },
        }

    c1_results["summary_fold0"] = summarize_c1_folds([0])
    c1_results["summary_5fold"] = summarize_c1_folds([0, 1, 2, 3, 4])

    # 7. Reconcile Historical 23.19 vs 22.99 and 6.91 vs 6.74 from mile_matched_lr_20k.json
    with open(RESULTS_DIR / "mile_matched_lr_20k.json") as f:
        hist_20k = json.load(f)

    reconciled_hist = {"per_fold": {}}
    ob_plug_all, ob_boot_all, pb_plug_all, pb_boot_all = [], [], [], []
    for fl in range(5):
        reconciled_hist["per_fold"][str(fl)] = {}
        for s in fit_seeds:
            sr = hist_20k["per_fold"][str(fl)]["seeds"][str(s)]
            c_ob = sr["objective_comparison_ordinary_bayes_vs_Qz"]
            c_pb = sr["objective_comparison_power_bayes_vs_Qz"]
            ti_ob = c_ob["thermodynamic_integration"]
            ti_pb = c_pb["thermodynamic_integration"]

            ob_plug = float(ti_ob["KL_P_given_Qz_lobatto"] + c_ob["lam_n_H_P_z"])
            ob_boot = float(ti_ob["J_P_minus_J_Qz_lobatto"])
            pb_plug = float(ti_pb["KL_P_given_Qz_lobatto"] + c_pb["lam_n_H_P_z"])
            pb_boot = float(ti_pb["J_P_minus_J_Qz_lobatto"])

            ob_plug_all.append(ob_plug)
            ob_boot_all.append(ob_boot)
            pb_plug_all.append(pb_plug)
            pb_boot_all.append(pb_boot)

            reconciled_hist["per_fold"][str(fl)][str(s)] = {
                "OrdinaryBayes_KL": float(ti_ob["KL_P_given_Qz_lobatto"]),
                "OrdinaryBayes_lam_n_H_plugin": float(c_ob["lam_n_H_P_z"]),
                "OrdinaryBayes_J_diff_plugin_sum": ob_plug,
                "OrdinaryBayes_J_diff_old_reported_boot_mean": ob_boot,
                "OrdinaryBayes_boot_jensen_shift": float(ob_boot - ob_plug),
                "PowerBayes_KL": float(ti_pb["KL_P_given_Qz_lobatto"]),
                "PowerBayes_lam_n_H_plugin": float(c_pb["lam_n_H_P_z"]),
                "PowerBayes_J_diff_plugin_sum": pb_plug,
                "PowerBayes_J_diff_old_reported_boot_mean": pb_boot,
                "PowerBayes_boot_jensen_shift": float(pb_boot - pb_plug),
            }

    reconciled_hist["summary_5fold"] = {
        "root_cause_of_discrepancy": (
            "In scripts/run_mile_matched_lr_and_100k.py line 557, J_P_minus_J_Qz_lobatto was computed as "
            "kl_P_Q_lobatto + float(boot_lam_H_chain.mean()), adding the mean of the 4,000 whole-chain "
            "bootstrap replicates of lam_n*H(P,z) instead of the plug-in point estimate lam_n_H_P_z. "
            "Because D(v, z) is strictly convex in v, resampling K=32 chains with replacement induces "
            "an upward Jensen shift on E_boot[D(m_{Q_z}^*, z)] (+0.0119 vs +0.0058 plug-in), shifting "
            "E_boot[lam_n * H] by -0.1994 nats on Ordinary Bayes (23.1913 -> 22.9919) and -0.1609 nats "
            "on Power Bayes (6.9025 -> 6.7416)."
        ),
        "OrdinaryBayes_5fold_plugin_exact_mean": float(np.mean(ob_plug_all)),
        "OrdinaryBayes_5fold_old_boot_mean": float(np.mean(ob_boot_all)),
        "PowerBayes_5fold_plugin_exact_mean": float(np.mean(pb_plug_all)),
        "PowerBayes_5fold_old_boot_mean": float(np.mean(pb_boot_all)),
    }
    c1_results["reconciled_objectives_historical_c05608_vs_matched_c1"] = reconciled_hist

    with open(RESULTS_DIR / "diagnostic_section4_c1_and_reconciliation.json", "w") as f:
        json.dump(c1_results, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "diagnostic_c1_arrays.npz", **c1_npz)
    print(
        f"\nSaved Stage 4 results to results/mile/diagnostic_section4_c1_and_reconciliation.json "
        f"(total elapsed {time.perf_counter()-t0_all:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
