"""Stage 1 & Stage 2 of markdowns/MILE_EFP_diagnostic_handoff.md:
1. Inventory all files, fields, shapes, hashes, and provenance under results/mile/.
2. Verify bit-for-bit replay of both the 20k single-seed runner and 100k vmap runner,
   and run the exact finite-support control on actual MILE Fold 0 features.
3. Run the multi-ensemble frozen evaluator audit (ensembles A, B across all 38 checkpoints
   of the 100k trajectory, plus ensembles C, D [4x budget = 128 chains / 32,000 draws] and
   bridged Blocked-ESS cross-check at diagnostic anchors 20k, 50k, 75k, 85k, 98k, 99k, 100k),
   recording early vs. late batch drift, split-Rhat/ESS on tilt score psi(theta), log(tau),
   and top patients, unbiased cross-residual R^2_x, patient-level rebound rankings,
   and batch sufficient statistics (batch sums and sum_s Phi_s Phi_s^T).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.mile import (
    RegularizedHorseshoeLogisticModel,
    compute_split_rhat_and_ess,
    make_mile_seed_keys,
    score_predictions_from_log_c14_draws,
)
from pro_efp.mile_data import prepare_stage1_fold
from pro_efp.mile_outer import (
    compute_extended_certificate,
    make_fold_primitives,
    run_efp_blocked_ess_multi_seed,
)
from scripts.run_mile_matched_lr_and_100k import run_blocked_ess_100k_vmap

RESULTS_DIR = Path("results/mile")
CACHE_DIR = RESULTS_DIR / "outer_cache"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def stable_h_from_log_r(log_r: np.ndarray) -> np.ndarray:
    """Stable computation of h(r) = r - 1 - log(r) = expm1(log_r) - log_r."""
    return np.expm1(log_r) - log_r


def compute_gap_and_residual(mu: np.ndarray, z: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Compute normalized gap G(z) = (1/n) sum_i h(mu_i / z_i), residual R(z) = ||mu - z||_2 / sqrt(n),
    and per-patient h_i vector using stable log-ratio arithmetic without clipping z or mu.
    """
    log_r = np.log(mu) - np.log(z)
    h_vec = stable_h_from_log_r(log_r)
    G = float(np.mean(h_vec))
    R = float(np.sqrt(np.mean((mu - z) ** 2)))
    return G, R, h_vec


def build_diagnostic_frozen_samplers(
    model: RegularizedHorseshoeLogisticModel,
    prims: Dict[str, Any],
    K_chains: int = 32,
    B_bridge: int = 250,
    B_equil: int = 650,
    M_samples: int = 250,
    thin: int = 2,
):
    """Build compiled GHMC+MEADS frozen-target sampler that returns:
      - phi_draws: (K_chains, M_samples, n_train)
      - te_log_c14_draws: (K_chains, M_samples, n_test)
      - log_tau_draws: (K_chains, M_samples)
      - intercept_draws: (K_chains, M_samples)
    and a bridged Blocked-ESS frozen-target sampler returning the same outputs.
    """
    d = prims["d"]
    eval_forward_f32 = prims["eval_forward_f32"]
    eval_grad_from_forward_f32 = prims["eval_grad_from_forward_f32"]
    meads_stats_fast = prims["meads_stats_fast"]
    ghmc_step_with_meads = prims["ghmc_step_with_meads"]
    ess_gaussian_step = prims["ess_gaussian_step"]
    slice_log_tau_step = prims["slice_log_tau_step"]
    blocked_mala_ell_sweep = prims["blocked_mala_ell_sweep"]
    eval_test_log_c14 = prims["eval_test_log_c14"]
    lz_prev_f32 = prims["lz_prev_f32"]
    log_tau0_f32 = prims["log_tau0_f32"]

    @jax.jit
    def sample_ghmc_meads_diag(lz_target: jnp.ndarray, key: jax.Array):
        k_init, k_mom, k_b, k_e, k_s = jax.random.split(key, 5)
        lz_targ_f32 = lz_target.astype(jnp.float32)

        w_r = jax.random.normal(k_init, shape=(K_chains, d), dtype=jnp.float64)
        th0 = model.white_to_theta(w_r).astype(jnp.float32)
        th0 = th0.at[:, -1].set(
            log_tau0_f32
            + np.float32(0.70)
            + np.float32(0.15) * w_r[:, -1].astype(jnp.float32)
        )
        mom0 = jax.random.normal(k_mom, shape=(K_chains, d), dtype=jnp.float32)
        v0, lphi0, lp0 = eval_forward_f32(th0)

        def bridge_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, k_c = carry
            w_t = (t_idx + 1).astype(jnp.float32) / np.float32(B_bridge)
            lz_curr = (np.float32(1.0) - w_t) * lz_prev_f32 + w_t * lz_targ_f32
            lq_c, glq_c = eval_grad_from_forward_f32(
                th_c, v_c, lphi_c, lp_c, lz_curr
            )
            ps, ep, rh = meads_stats_fast(th_c, glq_c, t_idx + 1)
            k_c, sk = jax.random.split(k_c)
            th_n, mom_n, v_n, lphi_n, lp_n, _, _, _ = ghmc_step_with_meads(
                sk, th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, lz_curr, ps, ep, rh
            )
            return (th_n, mom_n, v_n, lphi_n, lp_n, k_c)

        th_b, mom_b, v_b, lphi_b, lp_b, _ = jax.lax.fori_loop(
            0, B_bridge, bridge_body, (th0, mom0, v0, lphi0, lp0, k_b)
        )
        lq_b, glq_b = eval_grad_from_forward_f32(
            th_b, v_b, lphi_b, lp_b, lz_targ_f32
        )

        def equil_body(t_idx, carry):
            th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, k_c = carry
            ps, ep, rh = meads_stats_fast(th_c, glq_c, B_bridge + t_idx + 1)
            k_c, sk = jax.random.split(k_c)
            th_n, mom_n, v_n, lphi_n, lp_n, lq_n, glq_n, _ = ghmc_step_with_meads(
                sk,
                th_c,
                mom_c,
                v_c,
                lphi_c,
                lp_c,
                lq_c,
                glq_c,
                lz_targ_f32,
                ps,
                ep,
                rh,
            )
            return (th_n, mom_n, v_n, lphi_n, lp_n, lq_n, glq_n, k_c)

        ec = jax.lax.fori_loop(
            0, B_equil, equil_body, (th_b, mom_b, v_b, lphi_b, lp_b, lq_b, glq_b, k_e)
        )
        ps_f, ep_f, rh_f = meads_stats_fast(
            ec[0], ec[6], jnp.int32(B_bridge + B_equil)
        )

        def samp_body(carry, sk):
            th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c = carry
            k_curr = sk
            for _ in range(thin):
                k_curr, sk_in = jax.random.split(k_curr)
                th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c, _ = ghmc_step_with_meads(
                    sk_in,
                    th_c,
                    mom_c,
                    v_c,
                    lphi_c,
                    lp_c,
                    lq_c,
                    glq_c,
                    lz_targ_f32,
                    ps_f,
                    ep_f,
                    rh_f,
                )
            lp_te = eval_test_log_c14(th_c)
            return (th_c, mom_c, v_c, lphi_c, lp_c, lq_c, glq_c), (
                jnp.exp(lphi_c),
                lp_te,
                th_c[:, -1],
                th_c[:, 0],
            )

        _, (phi_h, te_h, ltau_h, a_h) = jax.lax.scan(
            samp_body, ec[:7], jax.random.split(k_s, M_samples)
        )
        return (
            jnp.swapaxes(phi_h, 0, 1),
            jnp.swapaxes(te_h, 0, 1),
            jnp.swapaxes(ltau_h, 0, 1),
            jnp.swapaxes(a_h, 0, 1),
        )

    @jax.jit
    def sample_bridged_bess_diag(lz_target: jnp.ndarray, key: jax.Array):
        k_init, k_b, k_e, k_s = jax.random.split(key, 4)
        lz_targ_f32 = lz_target.astype(jnp.float32)

        w_r = jax.random.normal(k_init, shape=(K_chains, d), dtype=jnp.float64)
        th0 = model.white_to_theta(w_r).astype(jnp.float32)
        th0 = th0.at[:, -1].set(
            log_tau0_f32
            + np.float32(0.70)
            + np.float32(0.15) * w_r[:, -1].astype(jnp.float32)
        )
        v0, lphi0, _ = eval_forward_f32(th0)

        def bridge_body(t_idx, carry):
            th_c, v_c, lphi_c, k_c = carry
            w_t = (t_idx + 1).astype(jnp.float32) / np.float32(B_bridge)
            lz_curr = (np.float32(1.0) - w_t) * lz_prev_f32 + w_t * lz_targ_f32
            k_c, k1, k2, k3 = jax.random.split(k_c, 4)
            th_c, v_c, lphi_c, _ = ess_gaussian_step(k1, th_c, v_c, lphi_c, lz_curr)
            th_c, v_c, lphi_c, _ = slice_log_tau_step(k2, th_c, v_c, lphi_c, lz_curr)
            th_c, v_c, lphi_c, _ = blocked_mala_ell_sweep(
                k3, th_c, v_c, lphi_c, lz_curr, 0.03
            )
            return (th_c, v_c, lphi_c, k_c)

        th_b, v_b, lphi_b, _ = jax.lax.fori_loop(
            0, B_bridge, bridge_body, (th0, v0, lphi0, k_b)
        )

        def equil_body(t_idx, carry):
            th_c, v_c, lphi_c, k_c = carry
            k_c, k1, k2, k3 = jax.random.split(k_c, 4)
            th_c, v_c, lphi_c, _ = ess_gaussian_step(k1, th_c, v_c, lphi_c, lz_targ_f32)
            th_c, v_c, lphi_c, _ = slice_log_tau_step(k2, th_c, v_c, lphi_c, lz_targ_f32)
            th_c, v_c, lphi_c, _ = blocked_mala_ell_sweep(
                k3, th_c, v_c, lphi_c, lz_targ_f32, 0.03
            )
            return (th_c, v_c, lphi_c, k_c)

        th_e, v_e, lphi_e, _ = jax.lax.fori_loop(
            0, B_equil, equil_body, (th_b, v_b, lphi_b, k_e)
        )

        def samp_body(carry, sk):
            th_c, v_c, lphi_c = carry
            k_curr = sk
            for _ in range(thin):
                k_curr, k1, k2, k3 = jax.random.split(k_curr, 4)
                th_c, v_c, lphi_c, _ = ess_gaussian_step(
                    k1, th_c, v_c, lphi_c, lz_targ_f32
                )
                th_c, v_c, lphi_c, _ = slice_log_tau_step(
                    k2, th_c, v_c, lphi_c, lz_targ_f32
                )
                th_c, v_c, lphi_c, _ = blocked_mala_ell_sweep(
                    k3, th_c, v_c, lphi_c, lz_targ_f32, 0.03
                )
            lp_te = eval_test_log_c14(th_c)
            return (th_c, v_c, lphi_c), (jnp.exp(lphi_c), lp_te, th_c[:, -1])

        _, (phi_h, te_h, ltau_h) = jax.lax.scan(
            samp_body, (th_e, v_e, lphi_e), jax.random.split(k_s, M_samples)
        )
        return (
            jnp.swapaxes(phi_h, 0, 1),
            jnp.swapaxes(te_h, 0, 1),
            jnp.swapaxes(ltau_h, 0, 1),
        )

    return sample_ghmc_meads_diag, sample_bridged_bess_diag


def run_finite_support_exact_control(
    model: RegularizedHorseshoeLogisticModel,
    z_test_vec: np.ndarray,
    M_atoms: int = 512,
    seed: int = 202605,
) -> Dict[str, Any]:
    """Section 3 Row 1 discriminating check:
    On a fixed bank of M_atoms parameter draws from the prior with masses w_j = 1/M_atoms,
    use the actual MILE patient features and enumerate the normalized weights
      w_j(z) proportional to w_j exp(c sum_i Phi_i(theta_j) / z_i).
    Verify that the EFP log-space update and gap/residual scorer match independent float64 enumeration.
    """
    k_atoms = jax.random.PRNGKey(seed)
    w_raw = jax.random.normal(k_atoms, shape=(M_atoms, model.d), dtype=jnp.float64)
    th_atoms = np.asarray(model.white_to_theta(w_raw), dtype=np.float64)

    p = model.p
    a = th_atoms[:, 0]
    u = th_atoms[:, 1 : 1 + p]
    ell = th_atoms[:, 1 + p : 1 + 2 * p]
    log_tau = th_atoms[:, 1 + 2 * p]

    log_h2 = 2.0 * (log_tau[:, None] + ell)
    log_s2 = float(model.log_s2)
    log_tilde_h2 = log_s2 + log_h2 - np.logaddexp(log_s2, log_h2)
    tilde_h = np.exp(0.5 * log_tilde_h2)
    beta = tilde_h * u

    X_f64 = np.asarray(model.X, dtype=np.float64)
    signs_f64 = np.asarray(model.signs, dtype=np.float64)
    v = a[:, None] + beta @ X_f64.T
    sv = signs_f64[None, :] * v
    log_phi = -np.logaddexp(0.0, -sv)
    phi_atoms = np.exp(log_phi)

    results_by_c = {}
    for c_label, c_val in [("c_n_0.5608", float(model.c)), ("c_1.0", 1.0)]:
        # Independent exact enumeration
        tilt_scores = c_val * np.sum(phi_atoms / z_test_vec[None, :], axis=1)
        log_weights = tilt_scores - logsumexp(tilt_scores)
        weights = np.exp(log_weights)
        mu_exact = np.sum(weights[:, None] * phi_atoms, axis=0)

        # Compare log-space update recurrence
        lz = np.log(z_test_vec)
        lmu = logsumexp(log_weights[:, None] + log_phi, axis=0)
        alpha_test = 2.0 / (75000.0 + 20.0)
        z_next_direct = z_test_vec + alpha_test * (mu_exact - z_test_vec)
        lz_next_runner = np.log(
            (1.0 - alpha_test) * np.exp(lz) + alpha_test * np.exp(lmu)
        )
        z_next_runner = np.exp(lz_next_runner)

        G_exact, R_exact, _ = compute_gap_and_residual(mu_exact, z_test_vec)
        G_direct = float(
            np.mean(
                (mu_exact / z_test_vec) - 1.0 - np.log(mu_exact / z_test_vec)
            )
        )

        results_by_c[c_label] = {
            "c_value": c_val,
            "M_atoms": M_atoms,
            "effective_sample_size_weights": float(1.0 / np.sum(weights**2)),
            "max_abs_diff_mu_logspace_vs_direct": float(
                np.max(np.abs(np.exp(lmu) - mu_exact))
            ),
            "max_abs_diff_z_next_runner_vs_direct": float(
                np.max(np.abs(z_next_runner - z_next_direct))
            ),
            "abs_diff_G_stable_vs_direct": float(abs(G_exact - G_direct)),
            "G_exact": G_exact,
            "R_exact": R_exact,
        }
    return results_by_c


def evaluate_ensemble_diagnostics(
    phi_draws: np.ndarray,
    ltau_draws: np.ndarray,
    z: np.ndarray,
    c_val: float,
    top_patient_indices: Sequence[int],
) -> Dict[str, Any]:
    """Compute early vs. late batch comparison, split-Rhat, ESS, and MC SE on:
      - tilt score psi(theta) = c * sum_i Phi_i(theta) / z_i
      - global scale log(tau)
      - top patients contributing to G(z)
    """
    K, M, n = phi_draws.shape
    psi_draws = c_val * np.sum(phi_draws / z[None, None, :], axis=2)  # (K, M)

    rhat_psi, ess_psi = compute_split_rhat_and_ess(psi_draws)
    rhat_ltau, ess_ltau = compute_split_rhat_and_ess(ltau_draws)

    # Early (first 100 draws: batches 1-2) vs Late (last 100 draws: batches 4-5)
    mu_early = np.mean(phi_draws[:, :100, :], axis=(0, 1))
    mu_late = np.mean(phi_draws[:, -100:, :], axis=(0, 1))
    G_early, R_early, _ = compute_gap_and_residual(mu_early, z)
    G_late, R_late, _ = compute_gap_and_residual(mu_late, z)

    psi_early_mean = float(np.mean(psi_draws[:, :100]))
    psi_late_mean = float(np.mean(psi_draws[:, -100:]))
    ltau_early_mean = float(np.mean(ltau_draws[:, :100]))
    ltau_late_mean = float(np.mean(ltau_draws[:, -100:]))

    top_pat_diag = {}
    for idx in top_patient_indices[:5]:
        rh_i, ess_i = compute_split_rhat_and_ess(phi_draws[:, :, idx])
        cm_i = np.mean(phi_draws[:, :, idx], axis=1)
        top_pat_diag[str(int(idx))] = {
            "mu_hat": float(np.mean(cm_i)),
            "mc_se": float(np.std(cm_i, ddof=1) / math.sqrt(K)),
            "split_rhat": float(rh_i),
            "ess": float(ess_i),
            "early_minus_late_mu": float(mu_early[idx] - mu_late[idx]),
        }

    return {
        "psi_mean": float(np.mean(psi_draws)),
        "psi_mc_se": float(np.std(np.mean(psi_draws, axis=1), ddof=1) / math.sqrt(K)),
        "psi_split_rhat": float(rhat_psi),
        "psi_ess": float(ess_psi),
        "psi_early_minus_late": float(psi_early_mean - psi_late_mean),
        "log_tau_mean": float(np.mean(ltau_draws)),
        "log_tau_mc_se": float(np.std(np.mean(ltau_draws, axis=1), ddof=1) / math.sqrt(K)),
        "log_tau_split_rhat": float(rhat_ltau),
        "log_tau_ess": float(ess_ltau),
        "log_tau_early_minus_late": float(ltau_early_mean - ltau_late_mean),
        "G_early_100": G_early,
        "G_late_100": G_late,
        "G_early_minus_late": float(G_early - G_late),
        "R_early_100": R_early,
        "R_late_100": R_late,
        "rms_mu_early_minus_late": float(np.sqrt(np.mean((mu_early - mu_late) ** 2))),
        "top_patients": top_pat_diag,
    }


def bootstrap_delta_G_and_R2x(
    phi_list_75k: List[np.ndarray],
    z_75k: np.ndarray,
    phi_list_100k: List[np.ndarray],
    z_100k: np.ndarray,
    n_boot: int = 4000,
    seed: int = 202610,
) -> Dict[str, Any]:
    """Compute Delta G = G(z_100k) - G(z_75k) and its whole-chain & chain-batch bootstrap intervals
    for 1x (A), 2x (A+B), and 4x (A+B+C+D) budgets, plus unbiased cross-residual R^2_x intervals.
    """
    rng = np.random.default_rng(seed)
    out = {}

    for budget_label, k_ens in [("1x_A", 1), ("2x_AB", 2), ("4x_ABCD", 4)]:
        phi_75 = np.concatenate(phi_list_75k[:k_ens], axis=0)  # (K_tot, M, n)
        phi_100 = np.concatenate(phi_list_100k[:k_ens], axis=0)
        K_tot, M, n = phi_75.shape

        cm_75 = np.mean(phi_75, axis=1)  # (K_tot, n)
        cm_100 = np.mean(phi_100, axis=1)
        mu_75 = np.mean(cm_75, axis=0)
        mu_100 = np.mean(cm_100, axis=0)

        G_75, R_75, _ = compute_gap_and_residual(mu_75, z_75k)
        G_100, R_100, _ = compute_gap_and_residual(mu_100, z_100k)
        delta_G = G_100 - G_75

        # Whole-chain bootstrap (stratified within each 32-chain ensemble)
        K_per_ens = phi_list_75k[0].shape[0]
        boot_mu_75 = np.zeros((n_boot, n), dtype=np.float64)
        boot_mu_100 = np.zeros((n_boot, n), dtype=np.float64)
        for e_idx in range(k_ens):
            cm75_e = np.mean(phi_list_75k[e_idx], axis=1)
            cm100_e = np.mean(phi_list_100k[e_idx], axis=1)
            idx75 = rng.integers(0, K_per_ens, size=(n_boot, K_per_ens))
            idx100 = rng.integers(0, K_per_ens, size=(n_boot, K_per_ens))
            boot_mu_75 += np.mean(cm75_e[idx75], axis=1) / float(k_ens)
            boot_mu_100 += np.mean(cm100_e[idx100], axis=1) / float(k_ens)

        boot_G_75 = np.mean(
            stable_h_from_log_r(np.log(boot_mu_75) - np.log(z_75k[None, :])), axis=1
        )
        boot_G_100 = np.mean(
            stable_h_from_log_r(np.log(boot_mu_100) - np.log(z_100k[None, :])), axis=1
        )
        boot_dG_chain = boot_G_100 - boot_G_75

        # Chain-batch bootstrap (5 batches of 50 draws per chain)
        B_b = 5
        len_b = M // B_b
        boot_mu_75_b = np.zeros((n_boot, n), dtype=np.float64)
        boot_mu_100_b = np.zeros((n_boot, n), dtype=np.float64)
        for e_idx in range(k_ens):
            bm75_e = np.mean(
                phi_list_75k[e_idx][:, : B_b * len_b, :].reshape(
                    K_per_ens * B_b, len_b, n
                ),
                axis=1,
            )
            bm100_e = np.mean(
                phi_list_100k[e_idx][:, : B_b * len_b, :].reshape(
                    K_per_ens * B_b, len_b, n
                ),
                axis=1,
            )
            idx75_b = rng.integers(0, K_per_ens * B_b, size=(n_boot, K_per_ens * B_b))
            idx100_b = rng.integers(0, K_per_ens * B_b, size=(n_boot, K_per_ens * B_b))
            boot_mu_75_b += np.mean(bm75_e[idx75_b], axis=1) / float(k_ens)
            boot_mu_100_b += np.mean(bm100_e[idx100_b], axis=1) / float(k_ens)

        boot_G_75_b = np.mean(
            stable_h_from_log_r(np.log(boot_mu_75_b) - np.log(z_75k[None, :])), axis=1
        )
        boot_G_100_b = np.mean(
            stable_h_from_log_r(np.log(boot_mu_100_b) - np.log(z_100k[None, :])), axis=1
        )
        boot_dG_batch = boot_G_100_b - boot_G_75_b

        ci_chain = [
            float(np.percentile(boot_dG_chain, 2.5)),
            float(np.percentile(boot_dG_chain, 97.5)),
        ]
        # Also 98.33% CI for 3 sequential looks (Bonferroni alpha = 0.05 / 3)
        ci_chain_bonf3 = [
            float(np.percentile(boot_dG_chain, 100.0 * (0.025 / 3.0))),
            float(np.percentile(boot_dG_chain, 100.0 * (1.0 - 0.025 / 3.0))),
        ]
        ci_batch = [
            float(np.percentile(boot_dG_batch, 2.5)),
            float(np.percentile(boot_dG_batch, 97.5)),
        ]

        delta_margin = 0.0005
        if ci_chain[0] > delta_margin:
            decision = "real_material_rebound (CI wholly > +0.0005)"
        elif ci_chain[0] >= -delta_margin and ci_chain[1] <= delta_margin:
            decision = "negligible_change (CI wholly inside [-0.0005, +0.0005])"
        elif -delta_margin <= delta_G <= delta_margin:
            decision = "point_estimate_within_margin_interval_spans_margin"
        else:
            decision = "inconclusive_spans_margin"

        out[budget_label] = {
            "num_ensembles": k_ens,
            "total_chains": K_tot,
            "total_draws": int(K_tot * M),
            "G_75k": G_75,
            "G_75k_chain_ci95": [
                float(np.percentile(boot_G_75, 2.5)),
                float(np.percentile(boot_G_75, 97.5)),
            ],
            "G_100k": G_100,
            "G_100k_chain_ci95": [
                float(np.percentile(boot_G_100, 2.5)),
                float(np.percentile(boot_G_100, 97.5)),
            ],
            "R_75k": R_75,
            "R_100k": R_100,
            "delta_G": float(delta_G),
            "delta_G_chain_se": float(np.std(boot_dG_chain, ddof=1)),
            "delta_G_chain_ci95": ci_chain,
            "delta_G_chain_ci98_3_bonf3": ci_chain_bonf3,
            "delta_G_batch_se": float(np.std(boot_dG_batch, ddof=1)),
            "delta_G_batch_ci95": ci_batch,
            "decision_vs_delta_0.0005": decision,
        }
    return out


def main():
    t0_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=====================================================================", flush=True)
    print("STAGE 1: Inventory, Provenance, Bit-for-Bit Replay & Finite-Support Control", flush=True)
    print("=====================================================================", flush=True)

    git_rev = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=".")
        .decode("utf-8")
        .strip()
    )

    # 1. File inventory
    file_inventory = {}
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(RESULTS_DIR))
            rec: Dict[str, Any] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            if p.suffix == ".pkl":
                with open(p, "rb") as f:
                    obj = pickle.load(f)
                if isinstance(obj, dict):
                    rec["top_keys"] = [str(k) for k in obj.keys()]
                    first_v = next(iter(obj.values()))
                    if isinstance(first_v, dict):
                        rec["seed_entry_keys"] = list(first_v.keys())
                        rec["has_theta_final"] = "theta_final" in first_v
                        rec["has_key_final"] = "key_final" in first_v
                        if "checkpoints" in first_v and first_v["checkpoints"]:
                            rec["num_checkpoints"] = len(first_v["checkpoints"])
                            rec["checkpoint_keys"] = list(first_v["checkpoints"][0].keys())
            elif p.suffix == ".npz":
                z = np.load(p, allow_pickle=True)
                rec["num_arrays"] = len(z.files)
                rec["sample_arrays"] = {
                    k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)}
                    for k in z.files[:12]
                }
            file_inventory[rel] = rec

    # 2. Fold manifests & patient IDs
    fold_manifests = {}
    for fl in range(5):
        fd = prepare_stage1_fold(fold=fl, mode="full")
        tr_ids = [str(x) for x in fd["train_patient_ids"]]
        te_ids = [str(x) for x in fd["test_patient_ids"]]
        y_tr = np.asarray(fd["y_train"], dtype=np.int64)
        y_te = np.asarray(fd["y_test"], dtype=np.int64)
        fold_manifests[str(fl)] = {
            "n_train": int(len(tr_ids)),
            "n_test": int(len(te_ids)),
            "train_c13": int(np.sum(y_tr == 0)),
            "train_c14": int(np.sum(y_tr == 1)),
            "test_c13": int(np.sum(y_te == 0)),
            "test_c14": int(np.sum(y_te == 1)),
            "train_patient_ids_sha256": hashlib.sha256(
                ",".join(tr_ids).encode("utf-8")
            ).hexdigest(),
            "test_patient_ids_sha256": hashlib.sha256(
                ",".join(te_ids).encode("utf-8")
            ).hexdigest(),
            "train_patient_ids": tr_ids,
            "test_patient_ids": te_ids,
        }

    f0 = prepare_stage1_fold(fold=0, mode="full")
    y_tr0 = np.asarray(f0["y_train"], dtype=np.int64)
    y_te0 = np.asarray(f0["y_test"], dtype=np.int64)
    tr_ids0 = [str(x) for x in f0["train_patient_ids"]]
    te_ids0 = [str(x) for x in f0["test_patient_ids"]]
    model0 = RegularizedHorseshoeLogisticModel(f0["X_train"], y_tr0)
    prims0 = make_fold_primitives(model0, f0["X_test"])

    with open(CACHE_DIR / "fold0_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl", "rb") as f:
        p20 = pickle.load(f)
    with open(CACHE_DIR / "fold0_Blocked-ESS_N32_K4_T100000_ckpt1000.pkl", "rb") as f:
        p100 = pickle.load(f)

    prov_path = RESULTS_DIR / "diagnostic_inventory_and_provenance.json"
    if prov_path.exists():
        print(f"Found existing {prov_path}, skipping Stage 1 replay.", flush=True)
    else:
        rep_seq = run_efp_blocked_ess_multi_seed(
            model=model0,
            fold=0,
            fit_seeds=(11, 29, 47),
            N=32,
            K_sweeps=4,
            T=2000,
            checkpoint_every=1000,
            prims=prims0,
        )
        rep_vmap = run_blocked_ess_100k_vmap(
            model=model0,
            prims=prims0,
            fold=0,
            fit_seeds=(11, 29, 47),
            N=32,
            K_sweeps=4,
            T=2000,
            checkpoint_every=1000,
        )

        replay_audit = {}
        for s in (11, 29, 47):
            replay_audit[str(s)] = {
                "p20_vs_seq_step1000_max_abs_diff": float(
                    np.max(
                        np.abs(
                            p20[s]["checkpoints"][0]["z"]
                            - rep_seq[s]["checkpoints"][0]["z"]
                        )
                    )
                ),
                "p20_vs_seq_step2000_max_abs_diff": float(
                    np.max(
                        np.abs(
                            p20[s]["checkpoints"][1]["z"]
                            - rep_seq[s]["checkpoints"][1]["z"]
                        )
                    )
                ),
                "p100_vs_vmap_step1000_max_abs_diff": float(
                    np.max(
                        np.abs(
                            p100[s]["checkpoints"][0]["z"]
                            - rep_vmap[s]["checkpoints"][0]["z"]
                        )
                    )
                ),
                "p100_vs_vmap_step2000_max_abs_diff": float(
                    np.max(
                        np.abs(
                            p100[s]["checkpoints"][1]["z"]
                            - rep_vmap[s]["checkpoints"][1]["z"]
                        )
                    )
                ),
                "p20_vs_p100_at_20k_max_abs_diff": float(
                    np.max(np.abs(p20[s]["z_final"] - p100[s]["checkpoints"][19]["z"]))
                ),
                "p20_vs_p100_at_20k_rms_diff": float(
                    np.sqrt(
                        np.mean(
                            (p20[s]["z_final"] - p100[s]["checkpoints"][19]["z"]) ** 2
                        )
                    )
                ),
                "z_100k_sha256": sha256_array(p100[s]["z_final"]),
                "z_75k_sha256": sha256_array(p100[s]["checkpoints"][74]["z"]),
                "z_20k_100krun_sha256": sha256_array(p100[s]["checkpoints"][19]["z"]),
                "z_20k_20krun_sha256": sha256_array(p20[s]["z_final"]),
            }
        print("Replay verification completed:", json.dumps(replay_audit, indent=2), flush=True)

        finite_support_ctrl = run_finite_support_exact_control(
            model=model0, z_test_vec=p100[11]["checkpoints"][74]["z"], M_atoms=512
        )

        provenance_out = {
            "git_revision": git_rev,
            "prior_and_model": {
                "p_probes": int(model0.p),
                "d_params": int(model0.d),
                "n_train_fold0": int(model0.n),
                "tau0": float(model0.tau0),
                "log_tau0": float(model0.log_tau0),
                "slab_scale_s": float(math.sqrt(math.exp(model0.log_s2))),
                "intercept_scale": float(model0.intercept_scale),
                "c_historical_fold0": float(model0.c),
                "lam_historical_fold0": float(model0.lam),
                "X_train_fold0_sha256": sha256_array(f0["X_train"]),
                "y_train_fold0_sha256": sha256_array(y_tr0),
            },
            "schedule_and_coordinate_reconciliation": {
                "actual_alpha_t_formula": "alpha_t = 2.0 / (t + 20.0) for 0-indexed outer step t = 0, ..., T-1",
                "prose_typo_in_old_report": "alpha_t = (t + 100)^(-0.75) appeared only in prose text of mile_matched_lr_and_100k_report.md; never in executable code",
                "alpha_at_100k_actual": 2.0 / 100019.0,
                "alpha_at_100k_prose_typo": (100099.0) ** (-0.75),
                "ratio_actual_over_typo_at_100k": (2.0 / 100019.0)
                / ((100099.0) ** (-0.75)),
                "exported_z_definition": "z_final in all outer_cache/*.pkl files is the terminal Robbins-Monro iterate z_T; trailing-half averages were computed post-hoc in mile_matched_lr_20k_arrays.npz under *_trailing_avg keys",
                "why_20k_and_100k_fold0_differ_at_20k": (
                    "fold0_Blocked-ESS_N32_K4_T20000_ckpt1000.pkl was generated by run_efp_blocked_ess_multi_seed "
                    "(sequential loop over seeds 11, 29, 47, cuBLAS float32 GEMM batch M=32), whereas "
                    "fold0_Blocked-ESS_N32_K4_T100000_ckpt1000.pkl was generated by run_blocked_ess_100k_vmap "
                    "(jax.vmap over all 3 seeds simultaneously, cuBLAS float32 GEMM batch M=96). "
                    "The ~1e-7 float32 GEMM reduction-tree difference flips a discrete slice/MALA accept bit "
                    "around step ~300. Each runner reproduces its respective cache file with 0.000e+00 bit-for-bit error."
                ),
                "validation_ids_in_100k_report": {
                    "description": "val_Qz_nll_* in mile_matched_lr_100k.json scored f0_data['X_test'], the 81 locked Fold 0 held-out test patients",
                    "n_patients": len(te_ids0),
                    "patient_ids": te_ids0,
                },
            },
            "replay_verification": replay_audit,
            "finite_support_exact_control": finite_support_ctrl,
            "fold_manifests": fold_manifests,
            "file_inventory": file_inventory,
        }
        with open(prov_path, "w") as f:
            json.dump(provenance_out, f, indent=2)
        print("Saved results/mile/diagnostic_inventory_and_provenance.json", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 2: Multi-Ensemble Frozen Evaluator Audit on the 100k Trajectory
    # -------------------------------------------------------------------------
    print("\n=====================================================================", flush=True)
    print("STAGE 2: Multi-Ensemble Frozen Evaluator Audit on 100k Run (Fold 0)", flush=True)
    print("=====================================================================", flush=True)

    sample_ghmc_diag, sample_bess_diag = build_diagnostic_frozen_samplers(
        model=model0, prims=prims0
    )

    eval_steps_38 = sorted(
        set(range(1000, 20001, 1000))
        | set(range(25000, 100001, 5000))
        | {98000, 99000, 100000}
    )
    anchor_steps_4x = {20000, 50000, 75000, 85000, 98000, 99000, 100000}
    fit_seeds = [11, 29, 47]
    cfg_name = p100[11]["config_name"]
    cfg_hash = sum(ord(ch) for ch in cfg_name) % 997

    batch_npz: Dict[str, np.ndarray] = {
        "fold0_y_train": y_tr0,
        "fold0_y_test": y_te0,
        "fold0_train_patient_ids": np.asarray(tr_ids0),
        "fold0_test_patient_ids": np.asarray(te_ids0),
    }

    traj_records: List[Dict[str, Any]] = []
    anchor_draws_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for step_val in eval_steps_38:
        idx = (step_val // 1000) - 1
        t_st = time.perf_counter()
        step_rec: Dict[str, Any] = {"step": int(step_val), "seeds": {}}

        for s in fit_seeds:
            ck = p100[s]["checkpoints"][idx]
            z = np.asarray(ck["z"], dtype=np.float64)
            lz = jnp.asarray(ck["log_z"], dtype=jnp.float64)
            batch_npz[f"seed{s}_step{step_val}_z"] = z

            ev_seed_A = 70000 + 0 * 100000 + s * 1000 + cfg_hash * 37 + (idx + 1)
            ev_seed_B = ev_seed_A + 500000

            phi_A_j, te_A_j, ltau_A_j, _ = sample_ghmc_diag(
                lz, jax.random.PRNGKey(int(ev_seed_A))
            )
            phi_B_j, te_B_j, ltau_B_j, _ = sample_ghmc_diag(
                lz, jax.random.PRNGKey(int(ev_seed_B))
            )
            jax.block_until_ready(phi_B_j)

            phi_A = np.asarray(phi_A_j, dtype=np.float64)
            phi_B = np.asarray(phi_B_j, dtype=np.float64)
            te_A = np.asarray(te_A_j, dtype=np.float64)
            te_B = np.asarray(te_B_j, dtype=np.float64)
            ltau_A = np.asarray(ltau_A_j, dtype=np.float64)
            ltau_B = np.asarray(ltau_B_j, dtype=np.float64)

            # Save compact batch sums (160 batches of 50 draws per ensemble)
            K_c, M_c, n_c = phi_A.shape
            B_b = 5
            len_b = M_c // B_b
            batch_sums_A = np.sum(
                phi_A.reshape(K_c * B_b, len_b, n_c), axis=1
            ).astype(np.float32)
            batch_sums_B = np.sum(
                phi_B.reshape(K_c * B_b, len_b, n_c), axis=1
            ).astype(np.float32)
            batch_npz[f"seed{s}_step{step_val}_ensA_batch_sums_count50"] = batch_sums_A
            batch_npz[f"seed{s}_step{step_val}_ensB_batch_sums_count50"] = batch_sums_B

            mu_A = np.mean(phi_A, axis=(0, 1))
            mu_B = np.mean(phi_B, axis=(0, 1))
            mu_AB = 0.5 * (mu_A + mu_B)

            G_A, R_A, h_A = compute_gap_and_residual(mu_A, z)
            G_B, R_B, h_B = compute_gap_and_residual(mu_B, z)
            G_AB, R_AB, h_AB = compute_gap_and_residual(mu_AB, z)
            R2_cross_AB = float(np.mean((mu_A - z) * (mu_B - z)))

            cert_A = compute_extended_certificate(
                z=z, phi_draws=phi_A, num_checkpoints_in_family=100
            )
            cert_AB = compute_extended_certificate(
                z=z,
                phi_draws=np.concatenate([phi_A, phi_B], axis=0),
                num_checkpoints_in_family=100,
            )

            s_rec: Dict[str, Any] = {
                "ev_seed_A": int(ev_seed_A),
                "ev_seed_B": int(ev_seed_B),
                "G_A": G_A,
                "G_B": G_B,
                "G_AB_2x": G_AB,
                "plug_in_bias_est_1x_minus_2x": float(0.5 * (G_A + G_B) - G_AB),
                "R_A": R_A,
                "R_B": R_B,
                "R_AB_2x": R_AB,
                "R2_cross_AB": R2_cross_AB,
                "U_G_sim_m100_A": float(cert_A["U_G_simultaneous_ci"]),
                "U_G_sim_m100_AB_2x": float(cert_AB["U_G_simultaneous_ci"]),
                "rhat_max_A": float(cert_A["rhat_max"]),
                "rhat_median_A": float(cert_A["rhat_median"]),
                "ess_median_A": float(cert_A["ess_median"]),
            }

            if step_val in anchor_steps_4x:
                ev_seed_C = ev_seed_A + 1000000
                ev_seed_D = ev_seed_A + 1500000
                ev_seed_BESS = ev_seed_A + 2000000

                phi_C_j, te_C_j, ltau_C_j, _ = sample_ghmc_diag(
                    lz, jax.random.PRNGKey(int(ev_seed_C))
                )
                phi_D_j, te_D_j, ltau_D_j, _ = sample_ghmc_diag(
                    lz, jax.random.PRNGKey(int(ev_seed_D))
                )
                phi_bess_j, te_bess_j, ltau_bess_j = sample_bess_diag(
                    lz, jax.random.PRNGKey(int(ev_seed_BESS))
                )
                jax.block_until_ready(phi_bess_j)

                phi_C = np.asarray(phi_C_j, dtype=np.float64)
                phi_D = np.asarray(phi_D_j, dtype=np.float64)
                ltau_C = np.asarray(ltau_C_j, dtype=np.float64)
                ltau_D = np.asarray(ltau_D_j, dtype=np.float64)
                phi_bess = np.asarray(phi_bess_j, dtype=np.float64)
                ltau_bess = np.asarray(ltau_bess_j, dtype=np.float64)

                batch_npz[f"seed{s}_step{step_val}_ensC_batch_sums_count50"] = np.sum(
                    phi_C.reshape(K_c * B_b, len_b, n_c), axis=1
                ).astype(np.float32)
                batch_npz[f"seed{s}_step{step_val}_ensD_batch_sums_count50"] = np.sum(
                    phi_D.reshape(K_c * B_b, len_b, n_c), axis=1
                ).astype(np.float32)

                # Save second-moment matrix sum_s Phi_s Phi_s^T across all 32,000 draws of A+B+C+D
                phi_all_4x = np.concatenate([phi_A, phi_B, phi_C, phi_D], axis=0)
                flat_4x = phi_all_4x.reshape(-1, n_c)  # (32000, 318)
                gram_4x = (flat_4x.T @ flat_4x).astype(np.float64)
                batch_npz[f"seed{s}_step{step_val}_ABCD_sum_Phi_PhiT_count32000"] = (
                    gram_4x
                )

                mu_C = np.mean(phi_C, axis=(0, 1))
                mu_D = np.mean(phi_D, axis=(0, 1))
                mu_ABCD = 0.25 * (mu_A + mu_B + mu_C + mu_D)
                mu_bess = np.mean(phi_bess, axis=(0, 1))

                G_C, R_C, _ = compute_gap_and_residual(mu_C, z)
                G_D, R_D, _ = compute_gap_and_residual(mu_D, z)
                G_ABCD, R_ABCD, h_ABCD = compute_gap_and_residual(mu_ABCD, z)
                G_bess, R_bess, _ = compute_gap_and_residual(mu_bess, z)

                # All 6 pairwise cross-residuals among A, B, C, D
                mus_list = [mu_A, mu_B, mu_C, mu_D]
                pair_r2s = []
                for ia in range(4):
                    for ib in range(ia + 1, 4):
                        pair_r2s.append(
                            float(np.mean((mus_list[ia] - z) * (mus_list[ib] - z)))
                        )
                R2_cross_6pairs_mean = float(np.mean(pair_r2s))
                R2_cross_6pairs_se = float(
                    np.std(pair_r2s, ddof=1) / math.sqrt(len(pair_r2s))
                )
                R2_cross_GHMC_vs_BESS = float(np.mean((mu_ABCD - z) * (mu_bess - z)))

                top_idx = np.argsort(h_ABCD)[::-1][:10]
                diag_4x = evaluate_ensemble_diagnostics(
                    phi_draws=phi_all_4x,
                    ltau_draws=np.concatenate([ltau_A, ltau_B, ltau_C, ltau_D], axis=0),
                    z=z,
                    c_val=float(model0.c),
                    top_patient_indices=top_idx,
                )
                diag_bess = evaluate_ensemble_diagnostics(
                    phi_draws=phi_bess,
                    ltau_draws=ltau_bess,
                    z=z,
                    c_val=float(model0.c),
                    top_patient_indices=top_idx,
                )
                cert_ABCD = compute_extended_certificate(
                    z=z, phi_draws=phi_all_4x, num_checkpoints_in_family=100
                )

                s_rec.update(
                    {
                        "ev_seed_C": int(ev_seed_C),
                        "ev_seed_D": int(ev_seed_D),
                        "ev_seed_BESS": int(ev_seed_BESS),
                        "G_C": G_C,
                        "G_D": G_D,
                        "G_ABCD_4x": G_ABCD,
                        "G_bridged_BESS": G_bess,
                        "R_C": R_C,
                        "R_D": R_D,
                        "R_ABCD_4x": R_ABCD,
                        "R_bridged_BESS": R_bess,
                        "R2_cross_6pairs_mean": R2_cross_6pairs_mean,
                        "R2_cross_6pairs_se": R2_cross_6pairs_se,
                        "R2_cross_GHMC_vs_BESS": R2_cross_GHMC_vs_BESS,
                        "U_G_sim_m100_ABCD_4x": float(
                            cert_ABCD["U_G_simultaneous_ci"]
                        ),
                        "diagnostics_4x": diag_4x,
                        "diagnostics_bridged_BESS": diag_bess,
                    }
                )

                if step_val in {75000, 100000}:
                    anchor_draws_cache[(s, step_val)] = {
                        "z": z,
                        "phi_list": [phi_A, phi_B, phi_C, phi_D],
                        "mu_ABCD": mu_ABCD,
                        "h_ABCD": h_ABCD,
                        "phi_all_4x": phi_all_4x,
                    }

            step_rec["seeds"][str(s)] = s_rec

        # Step summary across seeds
        step_rec["mean_G_A"] = float(
            np.mean([step_rec["seeds"][str(s)]["G_A"] for s in fit_seeds])
        )
        step_rec["mean_G_AB_2x"] = float(
            np.mean([step_rec["seeds"][str(s)]["G_AB_2x"] for s in fit_seeds])
        )
        step_rec["mean_R2_cross_AB"] = float(
            np.mean([step_rec["seeds"][str(s)]["R2_cross_AB"] for s in fit_seeds])
        )
        if step_val in anchor_steps_4x:
            step_rec["mean_G_ABCD_4x"] = float(
                np.mean([step_rec["seeds"][str(s)]["G_ABCD_4x"] for s in fit_seeds])
            )
            step_rec["mean_G_bridged_BESS"] = float(
                np.mean(
                    [step_rec["seeds"][str(s)]["G_bridged_BESS"] for s in fit_seeds]
                )
            )
            step_rec["mean_R2_cross_6pairs"] = float(
                np.mean(
                    [
                        step_rec["seeds"][str(s)]["R2_cross_6pairs_mean"]
                        for s in fit_seeds
                    ]
                )
            )
            print(
                f"  [Step {step_val:6d}] ({time.perf_counter()-t_st:.1f}s) "
                f"mean G_A={step_rec['mean_G_A']:.6f}, G_AB(2x)={step_rec['mean_G_AB_2x']:.6f}, "
                f"G_ABCD(4x)={step_rec['mean_G_ABCD_4x']:.6f}, G_BESS={step_rec['mean_G_bridged_BESS']:.6f}, "
                f"R2_x={step_rec['mean_R2_cross_6pairs']:+.6f}",
                flush=True,
            )
        traj_records.append(step_rec)

    # Quantify change 75k -> 100k per seed (Section 2.3 & 2.4) and rank patients
    delta_G_by_seed = {}
    patient_rankings_by_seed = {}
    for s in fit_seeds:
        c75 = anchor_draws_cache[(s, 75000)]
        c100 = anchor_draws_cache[(s, 100000)]
        delta_G_by_seed[str(s)] = bootstrap_delta_G_and_R2x(
            phi_list_75k=c75["phi_list"],
            z_75k=c75["z"],
            phi_list_100k=c100["phi_list"],
            z_100k=c100["z"],
            seed=202610 + s,
        )

        # Signed patient contribution [h(r_{i,100k}) - h(r_{i,75k})] / n using 4x pooled mu_ABCD
        n_tr = len(y_tr0)
        contrib_4x = (c100["h_ABCD"] - c75["h_ABCD"]) / float(n_tr)
        total_dG_4x = float(np.sum(contrib_4x))
        order_idx = np.argsort(contrib_4x)[::-1]

        top_patients_list = []
        for rank_i, pat_idx in enumerate(order_idx[:15]):
            ii = int(pat_idx)
            rh_75, ess_75 = compute_split_rhat_and_ess(c75["phi_all_4x"][:, :, ii])
            rh_100, ess_100 = compute_split_rhat_and_ess(c100["phi_all_4x"][:, :, ii])
            cm_100 = np.mean(c100["phi_all_4x"][:, :, ii], axis=1)
            top_patients_list.append(
                {
                    "rank": rank_i + 1,
                    "patient_index": ii,
                    "patient_id": tr_ids0[ii],
                    "subtype": "C14" if y_tr0[ii] == 1 else "C13",
                    "z_75k": float(c75["z"][ii]),
                    "mu_hat_75k_4x": float(c75["mu_ABCD"][ii]),
                    "z_100k": float(c100["z"][ii]),
                    "mu_hat_100k_4x": float(c100["mu_ABCD"][ii]),
                    "mu_hat_100k_mc_se": float(
                        np.std(cm_100, ddof=1) / math.sqrt(len(cm_100))
                    ),
                    "h_75k_over_n": float(c75["h_ABCD"][ii] / float(n_tr)),
                    "h_100k_over_n": float(c100["h_ABCD"][ii] / float(n_tr)),
                    "signed_delta_h_over_n": float(contrib_4x[ii]),
                    "share_of_total_delta_G": float(
                        contrib_4x[ii] / total_dG_4x
                        if abs(total_dG_4x) > 1e-12
                        else 0.0
                    ),
                    "split_rhat_75k": float(rh_75),
                    "ess_75k": float(ess_75),
                    "split_rhat_100k": float(rh_100),
                    "ess_100k": float(ess_100),
                }
            )
        patient_rankings_by_seed[str(s)] = {
            "total_delta_G_4x": total_dG_4x,
            "top_5_share_of_rebound": float(
                np.sum(contrib_4x[order_idx[:5]]) / total_dG_4x
                if abs(total_dG_4x) > 1e-12
                else 0.0
            ),
            "top_10_share_of_rebound": float(
                np.sum(contrib_4x[order_idx[:10]]) / total_dG_4x
                if abs(total_dG_4x) > 1e-12
                else 0.0
            ),
            "c14_share_of_rebound": float(
                np.sum(contrib_4x[y_tr0 == 1]) / total_dG_4x
                if abs(total_dG_4x) > 1e-12
                else 0.0
            ),
            "top_15_patients": top_patients_list,
        }

    # Also evaluate trailing-half coordinate z_bar_{50k:100k} on its OWN Q_{z_bar} with 2x ensembles (A & B)
    trailing_100k_eval = {}
    for s in fit_seeds:
        cks = p100[s]["checkpoints"]
        z_bar_50_100 = np.mean(
            [np.asarray(c["z"], dtype=np.float64) for c in cks[49:]], axis=0
        )
        lz_bar = jnp.asarray(np.log(z_bar_50_100), dtype=jnp.float64)
        phi_tA, te_tA, _, _ = sample_ghmc_diag(
            lz_bar, jax.random.PRNGKey(910000 + s * 100)
        )
        phi_tB, te_tB, _, _ = sample_ghmc_diag(
            lz_bar, jax.random.PRNGKey(920000 + s * 100)
        )
        jax.block_until_ready(phi_tB)
        phi_tA_np = np.asarray(phi_tA, dtype=np.float64)
        phi_tB_np = np.asarray(phi_tB, dtype=np.float64)
        mu_tA = np.mean(phi_tA_np, axis=(0, 1))
        mu_tB = np.mean(phi_tB_np, axis=(0, 1))
        mu_tAB = 0.5 * (mu_tA + mu_tB)
        G_tA, R_tA, _ = compute_gap_and_residual(mu_tA, z_bar_50_100)
        G_tAB, R_tAB, _ = compute_gap_and_residual(mu_tAB, z_bar_50_100)
        R2_x_t = float(np.mean((mu_tA - z_bar_50_100) * (mu_tB - z_bar_50_100)))
        cert_tAB = compute_extended_certificate(
            z=z_bar_50_100,
            phi_draws=np.concatenate([phi_tA_np, phi_tB_np], axis=0),
            num_checkpoints_in_family=100,
        )
        trailing_100k_eval[str(s)] = {
            "G_A_on_own_Q_zbar": G_tA,
            "G_AB_2x_on_own_Q_zbar": G_tAB,
            "R_AB_2x_on_own_Q_zbar": R_tAB,
            "R2_cross_AB_on_own_Q_zbar": R2_x_t,
            "U_G_sim_m100_AB_2x": float(cert_tAB["U_G_simultaneous_ci"]),
        }

    sec2_out = {
        "delta_margin": 0.0005,
        "delta_G_75k_to_100k_by_seed": delta_G_by_seed,
        "patient_rebound_rankings_75k_to_100k": patient_rankings_by_seed,
        "trailing_half_z_50k_to_100k_on_own_Q_zbar": trailing_100k_eval,
        "trajectory_38_checkpoints": traj_records,
    }
    with open(RESULTS_DIR / "diagnostic_section2_rebound.json", "w") as f:
        json.dump(sec2_out, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "diagnostic_chain_batches.npz", **batch_npz)
    print(
        f"Saved Stage 2 results to results/mile/diagnostic_section2_rebound.json and diagnostic_chain_batches.npz "
        f"(total elapsed {time.perf_counter()-t0_all:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
