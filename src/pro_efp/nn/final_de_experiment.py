"""Final EFP Experiment: Can a Warm PrO History Beat Continued Deep Ensembling?
(markdowns/EFP-final-DE-experiment.md §1–§8).

Implements:
1. Pre-run read-only manifest (§2) locked before opening any new scores.
2. Section 3 Historical Signal Check (<= 45 min cap):
   - Verification of warm initializer NLLs (0.1907 / 0.1956) and 4-pass W5 live NLLs (0.1937 / 0.1981)
     within 2e-4 on the specified IDs.
   - Reconciliation of the 0.1899 W5 history score on curve_1928 (stride-2 snapshot history vs exact
     every-endpoint stride-1 probability-space arithmetic history h_t = (1-alpha)h_{t-1} + alpha m_t^+)
     and evaluation on all three validation panels (cal_1024, curve_1928, heldout_2048).
   - Short-run DE continuation history mapped to the same 216 normalized updates and 24-epoch DE baseline.
   - Convexity / blend slope diagnostic: g = (h_T - (1-w)m_0)/w, r_i = g_i / m_{0,i},
     Delta'(0) = 1 - mean_i r_i, actual Delta(w), and top 1% per-example loss contribution.
3. Section 4 & 4a Scalable 8-Network Per-Lineage EFP History Predictor, Pre-Scaling Fixture Invariants,
   and Two Pre-Rate Controls:
   - Live particle bank theta_j (8, dim), velocities v_j (8, dim), and paired history bank phi_j (8, dim),
     initialized to theta_j = phi_j = theta_j^DE, v_j = 0.
   - Outer round: r=2 particle moves with frozen q_t = (1/8) sum_j p_{phi_j^old}; per-lineage target
     T_j = (1-alpha) p_{phi_j^old} + alpha p_{theta_j^+}; weight proposal
     phi_bar_j = phi_j^old + alpha (theta_j^+ - phi_j^old); 1-step plain SGD correction (lr=0.1) on
     B_{z,fit} (512) minimizing d(T_j, p_{phi_bar_j}) = expm1(u) - u; acceptance test on independent
     B_{z,check} (512) in float64.
   - Tiny fixture verification: exact initialization, T_j averaging identity, finite-difference check of
     d derivative, exact q preservation when theta^+ == phi^old, B_z causality, next-round publication
     causality, diagnostic flag invariance, save/resume bit-for-bit reproduction, n-independent state size,
     and 8-forward inference verification.
   - Control 1: eta=0, v=0 for 54 rounds on a deterministic fixture vs static warm bank in FP32 and FP64.
   - Control 2: First particle drift check on a shared debug minibatch B verifying grad_{theta_j} F_B = g_j / 8
     and directional derivative -(1/8) sum_j g_j^T D g_j in FP64 (rel tol < 1e-6) and recording FP32 diff.
4. Section 5 Ordinary DE (D0, D1) and History-Averaged DE (D2) under Synchronized Hardware Budget B_s.
5. Section 4b & 6 Seed-11 Bounded 5-Rate Pilot Bracket, Finalist Selection, Conditional Half-Life Check,
   and Cheap Futility Screen on Pooled Validation Panels (curve_1928 + heldout_2048).
6. Section 6.4 & 7 Fresh Confirmation Seeds (23, 47, 71, 97, 131) and Single Final 10k Test Evaluation
   with 20,000 Two-Way Bootstrap Replicates (seed 71039) and Student-t Upper Limits (only if authorized
   by the §6 futility screens; otherwise test_10000 remains strictly sealed).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import stat
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_prior_variance_preconditioner,
    build_synthetic_mlp,
    build_tier0_fmnist_cnn,
)
from pro_efp.nn.core import (
    compute_b_factor,
    raw_labelled_log_probs_batch,
    raw_particle_data_grad_batch,
    raw_sghmc_step_vector,
)


def raw_log_probs_batch(arch: ArchitectureSpec, theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Evaluate raw log-softmax log p_theta(c | x) over all classes on batch x."""
    return jax.nn.log_softmax(arch.apply(theta, x), axis=-1)
from pro_efp.nn.data import (
    HostArrayBatchSource,
    HostFashionMNISTSplits,
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
    load_host_fashion_mnist_splits,
)
from pro_efp.nn.methods import (
    sample_saved_cold_prior_bank,
    train_deep_ensemble_host,
)
from pro_efp.nn.metrics import (
    stream_evaluate_bank_raw_log_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FINAL_EXP_RESULTS_DIR = REPO_ROOT / "results" / "nn" / "final_de_experiment"
FINAL_EXP_SNAPSHOTS_DIR = REPO_ROOT / "snapshots" / "nn" / "final_de_experiment"
FINAL_EXP_FIGURES_DIR = REPO_ROOT / "figures" / "nn" / "final_de_experiment"
FINAL_EXP_REPORT_COPY = REPO_ROOT / "reports" / "final_de_experiment_report.md"
TWO_STREAM_SNAPSHOTS_DIR = REPO_ROOT / "snapshots" / "nn" / "two_stream"
TWO_STREAM_RESULTS_DIR = REPO_ROOT / "results" / "nn" / "two_stream"

RATE_BRACKET: Tuple[float, ...] = (0.0000375, 0.000075, 0.00015, 0.00030, 0.00060)
PILOT_ETA_BRACKET: List[float] = list(RATE_BRACKET)
FRESH_SEEDS: Tuple[int, ...] = (23, 47, 71, 97, 131)
FRESH_CONFIRMATION_SEEDS: List[int] = list(FRESH_SEEDS)
ALPHA_TWO_PASS: float = 1.0 - (2.0 ** (-1.0 / 108.0))
ALPHA_ONE_PASS: float = 1.0 - (2.0 ** (-1.0 / 54.0))
TRACKER_PROJ_STEP: float = 0.1
BOOTSTRAP_SEED: int = 71039
BOOTSTRAP_REPLICATES: int = 20_000


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return np.asarray(obj).tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json_atomic(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    os.replace(tmp_path, path)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def array_sha256(arr: np.ndarray | jnp.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(a.tobytes()).hexdigest()


def get_git_revision() -> Dict[str, str]:
    rev = "unknown"
    branch = "unknown"
    try:
        rev = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        pass
    return {"commit": rev, "branch": branch}


def get_memory_stats() -> Dict[str, Any]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    dev = jax.devices()[0]
    mstats = dev.memory_stats() if hasattr(dev, "memory_stats") else {}
    if mstats is None:
        mstats = {}
    return {
        "device": str(dev),
        "host_max_rss_kb": int(ru.ru_maxrss),
        "device_bytes_in_use": int(mstats.get("bytes_in_use", 0)),
        "device_peak_bytes_in_use": int(mstats.get("peak_bytes_in_use", 0)),
    }


# ============================================================================
# Deployed 8-Network Prediction & Movement Decomposition Routines (§2, §4a)
# ============================================================================

def evaluate_bank_full_probs(
    arch: ArchitectureSpec,
    bank: jnp.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate an 8-member bank (live particles, deployed history bank, or DE bank) using
    precisely 8 CNN forwards per example and float64 log-sum-exp / probability accumulation (§2).
    Returns NLL, top-1 accuracy, true-class log-probs, and all-class probability vectors (|V|, K).
    """
    ev = stream_evaluate_bank_raw_log_score(
        arch, bank, images, labels, chunk_size=chunk_size, return_per_example=True
    )
    log_probs_all = np.asarray(ev["per_example_log_m_all"], dtype=np.float64)  # (|V|, K)
    probs_all = np.exp(log_probs_all)
    probs_all /= np.sum(probs_all, axis=-1, keepdims=True)
    log_probs_true = np.asarray(ev["per_example_log_m_true"], dtype=np.float64)  # (|V|,)
    y_np = np.asarray(labels, dtype=np.int64)
    nll = float(-np.mean(log_probs_true))
    acc = float(np.mean(np.argmax(probs_all, axis=-1) == y_np))
    return {
        "nll": nll,
        "acc": acc,
        "mean_member_nll": float(ev["mean_member_nll"]),
        "mean_member_acc": float(ev["mean_member_acc"]),
        "member_nlls": [float(x) for x in ev["member_nlls"]],
        "member_accs": [float(x) for x in ev["member_accs"]],
        "log_probs_true": log_probs_true,
        "probs_all": probs_all,
        "forward_passes_per_example": int(bank.shape[0]),
        "total_forwards": int(bank.shape[0] * images.shape[0]),
    }


def evaluate_probs_matrix(
    probs_all: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """Score an exact probability-space history matrix probs_all of shape (|V|, K) in float64."""
    p64 = np.asarray(probs_all, dtype=np.float64)
    y_np = np.asarray(labels, dtype=np.int64)
    idx = np.arange(y_np.shape[0])
    p_true = np.clip(p64[idx, y_np], 1e-300, 1.0)
    log_p_true = np.log(p_true)
    nll = float(-np.mean(log_p_true))
    acc = float(np.mean(np.argmax(p64, axis=-1) == y_np))
    return {
        "nll": nll,
        "acc": acc,
        "log_probs_true": log_p_true,
        "probs_all": p64,
    }


def compute_movement_metrics_against_m0(
    f_eval: Dict[str, Any],
    m0_eval: Dict[str, Any],
    h_eval: Optional[Dict[str, Any]] = None,
    q_eval_for_projection: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Section 4a function movement metrics comparing predictor f against warm initializer m_0:
      u_i(f) = log f(y_i | x_i) - log m_0(y_i | x_i)
      G(f) = mean_i max(u_i, 0),  H(f) = mean_i max(-u_i, 0)
      L(f) - L(m_0) = H(f) - G(f)
      G(f) + H(f) = mean_i |u_i|
      TV(f, m_0) = mean_i 0.5 sum_c |f(c|x_i) - m_0(c|x_i)|
      |u_i| median and 90th percentile, and signed loss contribution of worst 1% of changes.
    """
    log_f = np.asarray(f_eval["log_probs_true"], dtype=np.float64)
    log_m0 = np.asarray(m0_eval["log_probs_true"], dtype=np.float64)
    probs_f = np.asarray(f_eval["probs_all"], dtype=np.float64)
    probs_m0 = np.asarray(m0_eval["probs_all"], dtype=np.float64)

    u = log_f - log_m0
    G = float(np.mean(np.maximum(u, 0.0)))
    H = float(np.mean(np.maximum(-u, 0.0)))
    G_plus_H = float(G + H)
    H_minus_G = float(H - G)
    direct_nll_diff = float(f_eval["nll"] - m0_eval["nll"])
    decomp_abs_err = float(abs(H_minus_G - direct_nll_diff))

    abs_u = np.abs(u)
    abs_u_q50 = float(np.quantile(abs_u, 0.50))
    abs_u_q90 = float(np.quantile(abs_u, 0.90))
    tv_m0 = float(np.mean(0.5 * np.sum(np.abs(probs_f - probs_m0), axis=-1)))

    # Signed loss change per example is delta_loss_i = -u_i
    delta_loss = -u
    n_ex = delta_loss.shape[0]
    k_top1 = max(1, int(math.ceil(0.01 * n_ex)))
    worst_idx = np.argsort(delta_loss)[::-1][:k_top1]
    worst_1pct_signed_loss_contrib = float(np.sum(delta_loss[worst_idx]) / float(n_ex))

    out: Dict[str, Any] = {
        "nll": float(f_eval["nll"]),
        "acc": float(f_eval["acc"]),
        "G": G,
        "H": H,
        "G_plus_H": G_plus_H,
        "H_minus_G": H_minus_G,
        "delta_nll": direct_nll_diff,
        "direct_nll_diff_from_m0": direct_nll_diff,
        "decomposition_abs_err": decomp_abs_err,
        "tv_to_m0": tv_m0,
        "tv_vs_m0": tv_m0,
        "abs_u_median": abs_u_q50,
        "abs_u_q90": abs_u_q90,
        "worst_1pct_signed_loss_contrib": worst_1pct_signed_loss_contrib,
        "worst_1pct_signed_contrib": worst_1pct_signed_loss_contrib,
    }
    if h_eval is not None:
        probs_h = np.asarray(h_eval["probs_all"], dtype=np.float64)
        out["projection_nll_gap_q_minus_h"] = float(f_eval["nll"] - h_eval["nll"])
        out["tv_to_h"] = float(np.mean(0.5 * np.sum(np.abs(probs_f - probs_h), axis=-1)))
        out["proj_tv_q_vs_h"] = out["tv_to_h"]
    if q_eval_for_projection is not None:
        probs_q = np.asarray(q_eval_for_projection["probs_all"], dtype=np.float64)
        out["projection_nll_gap_q_minus_h"] = float(q_eval_for_projection["nll"] - f_eval["nll"])
        out["proj_tv_q_vs_h"] = float(np.mean(0.5 * np.sum(np.abs(probs_q - probs_f), axis=-1)))
    return out


# ============================================================================
# Section 2: Pre-Run Read-Only Manifest
# ============================================================================

def write_readonly_manifest(
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
) -> Dict[str, Any]:
    """Commit a read-only manifest before opening new scores with source revision, split hashes,
    seed list, optimizer and projection conventions, gate rules, hours, and deployed prediction routine (§2).
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "manifest_readonly.json"

    splits = load_host_fashion_mnist_splits(split_seed=1729)
    warm_de_path = snapshots_dir / "warm_de_bank_seed11_cal1024.npz"
    warm_de_d = np.load(warm_de_path, allow_pickle=True)
    warm_bank_11 = np.asarray(warm_de_d["selected_members"], dtype=np.float32)

    manifest = {
        "manifest_version": "final_de_experiment_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_revision": get_git_revision(),
        "training_target": {
            "objective": "J(Q) = lambda_n * L_train(Q) + KL(Q || Pi)",
            "lambda_n_formula": "2345.21 * sqrt(n)",
            "n_train": int(splits.n_train),
            "c_d": 2345.21,
            "b_factor": float(compute_b_factor(2345.21, splits.n_train)),
            "architecture": "Tier0_FashionMNIST_CNN_55338_params",
            "prior": "Centered Gaussian: hidden/conv weight var 2/fan_in, output weight var 1/fan_in, bias var 0.01",
            "numerical_conventions": (
                "Raw log-softmax, arithmetic predictive means via log-sum-exp, float64 accumulation for scores "
                "and diagnostic ratios. No lower floor on q_i, cap on p_i/q_i, label smoothing, calibration "
                "temperature, auxiliary cross-entropy on EFP particles, or changed noise temperature."
            ),
        },
        "data_and_splits": {
            "dataset": "FashionMNIST",
            "split_seed": 1729,
            "split_checksum": splits.split_checksum,
            "cal_1024_hash": splits.cal_1024_hash,
            "curve_1928_hash": splits.curve_1928_hash,
            "heldout_2048_hash": splits.heldout_2048_hash,
            "audit_256_hash": splits.audit_256_hash,
            "test_10000_sealed_until_section7": bool(splits.test_sealed),
        },
        "seeds": {
            "development_seed": 11,
            "fresh_confirmation_seeds": list(FRESH_SEEDS),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "seed11_warm_initializer_hashes": {
            "warm_de_path": str(warm_de_path),
            "selected_members_sha256": array_sha256(warm_bank_11),
            "final_epoch_members_sha256": array_sha256(warm_de_d["final_epoch_members"]),
            "final_velocities_sha256": array_sha256(warm_de_d["final_velocities"]),
            "selected_epochs": [int(x) for x in warm_de_d["selected_epochs"]],
        },
        "efp_scalable_8network_history_predictor": {
            "n_particles": 8,
            "persistent_networks": "8 live particle networks theta_j + 8 velocities v_j + 8 history networks phi_j",
            "initialization": "theta_j = phi_j = theta_j^DE, velocities v_j = 0",
            "r_moves_per_round": 2,
            "b_theta": 512,
            "b_z_fit": 512,
            "b_z_check": 512,
            "gamma": 0.1,
            "preconditioner": "D_kk = sigma_k^2 / median(sigma^2)",
            "default_half_life_passes": 2.0,
            "default_alpha": ALPHA_TWO_PASS,
            "conditional_fast_half_life_passes": 1.0,
            "conditional_fast_alpha": ALPHA_ONE_PASS,
            "lineage_target": "T_j(y|x) = (1-alpha) p_{phi_j^old}(y|x) + alpha p_{theta_j^+}(y|x)",
            "weight_interpolation": "phi_bar_j = phi_j^old + alpha * (theta_j^+ - phi_j^old)",
            "projection_correction": "phi_corr_j = phi_bar_j - 0.1 * grad_{phi_bar_j} mean_{B_{z,fit}} d(T_j, p_{phi_bar_j})",
            "acceptance_rule": "Publish phi_corr if finite and mean_{j, B_{z,check}} d(T_j, p_{phi_corr_j}) < mean_{j, B_{z,check}} d(T_j, p_{phi_bar_j}) in float64; else publish phi_bar.",
            "deployed_prediction_routine": "evaluate_bank_full_probs: uniform average of 8 raw class distributions (1/8) sum_{j=1}^8 p_{phi_j}(y|x), exactly 8 CNN forwards per example.",
        },
        "rate_bracket_and_gates": {
            "eta_bracket": list(RATE_BRACKET),
            "pilot_rounds": 54,
            "finalist_horizons_rounds": [27, 54, 108, 216],
            "max_seed11_positive_rate_pass_equivalents": 12,
            "futility_screen_seed11": (
                "Deployed EFP selected on cal_1024 must achieve strictly lower pooled NLL on "
                "(curve_1928 + heldout_2048) than each of D0, D1, and D2 AND strictly lower NLL than D0 "
                "on heldout_2048. Otherwise stop at development and keep test_10000 sealed."
            ),
            "futility_screen_fresh_seeds": (
                "Average pooled validation NLL across fresh seeds (23, 47, 71, 97, 131) must favor "
                "deployed EFP against each of D0, D1, and D2 before opening test_10000."
            ),
            "confirmatory_win_rule": (
                "On 10,000 test examples across 5 fresh seeds, mean paired log-loss difference d_bar < 0 "
                "AND both 95% one-sided upper limits (20,000 two-way bootstrap at seed 71039 and "
                "Student-t d_bar + 2.132 * s_d / sqrt(5)) < 0 against EACH of D0, D1, and D2."
            ),
        },
        "runtime_budget": {
            "total_ceiling_hours": 8.0,
            "reporting_reserve_hours": 0.5,
            "section3_historical_cap_minutes": 45.0,
        },
    }

    if manifest_path.exists():
        os.chmod(manifest_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    save_json_atomic(manifest, manifest_path)
    os.chmod(manifest_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return manifest


# ============================================================================
# Section 4 Kernels: Per-Lineage 8-Network EFP Predictor
# ============================================================================

def build_per_lineage_efp_kernels(
    arch: ArchitectureSpec,
    n_train: int,
    c_d: float = 2345.21,
    gamma: float = 0.1,
    tracker_proj_lr: float = TRACKER_PROJ_STEP,
    noise_on: bool = True,
) -> Dict[str, Any]:
    """Compile JIT kernels for the Section 4 8-network per-lineage EFP history predictor."""
    b_factor = compute_b_factor(c_d, n_train)

    @jax.jit
    def eval_deployed_log_q_on_particle_batches(
        phi_bank: jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate log q_t(y_i | x_i) = log((1/8) sum_{m=1}^8 p_{phi_m}(y_i | x_i))
        for each of the 8 particle minibatches x_particles[j] of shape (B_theta, H, W, C).
        Returns array of shape (8, B_theta).
        """
        def _eval_on_one_batch(xb, yb):
            lp_members = jax.vmap(lambda ph: raw_labelled_log_probs_batch(arch, ph, xb, yb))(phi_bank)
            return jax.scipy.special.logsumexp(lp_members, axis=0) - jnp.log(jnp.float32(phi_bank.shape[0]))

        return jax.lax.stop_gradient(jax.vmap(_eval_on_one_batch)(x_particles, y_particles))

    @jax.jit
    def move_particles_once(
        theta_bank: jnp.ndarray,
        velocities: jnp.ndarray,
        log_q_particles: jnp.ndarray,
        precond_D: jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
        noise_keys: jnp.ndarray,
        eta: float | jnp.ndarray,
    ):
        """Advance all 8 particles by one SGHMC move with frozen log_q_particles."""
        eta_f = jnp.asarray(eta, dtype=theta_bank.dtype)

        def _one_particle(th_j, v_j, lq_j, x_j, y_j, nk_j):
            k_use, k_next = jax.random.split(nk_j)
            g_prior = arch.prior_grad(th_j) / jnp.asarray(float(n_train), dtype=th_j.dtype)
            g_data = raw_particle_data_grad_batch(arch, th_j, x_j, y_j, lq_j, b_factor=b_factor)
            g_total = g_prior + g_data
            th_next, v_next, dg_norm = raw_sghmc_step_vector(
                th_j,
                v_j,
                g_total,
                eta=eta_f,
                gamma=gamma,
                n_train=n_train,
                precond_D=precond_D,
                rng_key=k_use,
                noise_on=noise_on,
            )
            return th_next, v_next, k_next, dg_norm

        return jax.vmap(_one_particle)(
            theta_bank, velocities, log_q_particles, x_particles, y_particles, noise_keys
        )

    def _lineage_div_loss_single(
        phi_cand_j: jnp.ndarray,
        log_T_j: jnp.ndarray,
        x_z: jnp.ndarray,
        y_z: jnp.ndarray,
    ) -> jnp.ndarray:
        """Mean observed-label divergence d(T_j, p_{phi_cand_j}) = mean(expm1(u) - u)
        where u = log T_j(y|x) - log p_{phi_cand_j}(y|x).
        """
        log_s_j = raw_labelled_log_probs_batch(arch, phi_cand_j, x_z, y_z)
        u = jax.lax.stop_gradient(log_T_j) - log_s_j
        return jnp.mean(jnp.expm1(u) - u)

    @jax.jit
    def propose_and_correct_lineage_bank(
        phi_old_bank: jnp.ndarray,
        theta_end_bank: jnp.ndarray,
        x_fit: jnp.ndarray,
        y_fit: jnp.ndarray,
        alpha: float | jnp.ndarray,
    ):
        """Steps 2–4 of §4:
        - Propose interpolated weights: phi_bar_j = phi_old_j + alpha * (theta_end_j - phi_old_j).
        - On B_{z,fit}, form detached target log T_j = log((1-alpha) p_{phi_old_j} + alpha p_{theta_end_j}).
        - Compute 1-step plain SGD correction per lineage with step 0.1:
            phi_corr_j = phi_bar_j - 0.1 * grad_{phi_bar_j} mean_{B_{z,fit}} d(T_j, p_{phi_bar_j}).
        """
        alpha_f = jnp.asarray(alpha, dtype=phi_old_bank.dtype)
        c1 = jnp.log1p(-alpha_f)
        c2 = jnp.log(alpha_f)
        lr_f = jnp.asarray(tracker_proj_lr, dtype=phi_old_bank.dtype)

        # Numerically stable interpolation: exact identity when theta_end == phi_old
        phi_bar_bank = phi_old_bank + alpha_f * (theta_end_bank - phi_old_bank)

        def _one_lineage(phi_old_j, theta_end_j, phi_bar_j):
            lp_old_j = jax.lax.stop_gradient(raw_labelled_log_probs_batch(arch, phi_old_j, x_fit, y_fit))
            lp_end_j = jax.lax.stop_gradient(raw_labelled_log_probs_batch(arch, theta_end_j, x_fit, y_fit))
            log_T_j = jnp.where(
                alpha_f <= 0.0,
                lp_old_j,
                jnp.where(alpha_f >= 1.0, lp_end_j, jnp.logaddexp(c1 + lp_old_j, c2 + lp_end_j)),
            )
            loss_fit_j, grad_j = jax.value_and_grad(_lineage_div_loss_single)(phi_bar_j, log_T_j, x_fit, y_fit)
            # Exact equality shortcut if phi_old_j and theta_end_j are identical
            same_weights = jnp.all(theta_end_j == phi_old_j)
            phi_corr_j = jnp.where(same_weights, phi_bar_j, phi_bar_j - lr_f * grad_j)
            return phi_bar_j, phi_corr_j, loss_fit_j

        phi_bar_out, phi_corr_out, fit_losses = jax.vmap(_one_lineage)(
            phi_old_bank, theta_end_bank, phi_bar_bank
        )
        return phi_bar_out, phi_corr_out, fit_losses

    @jax.jit
    def evaluate_check_batch_log_probs(
        phi_old_bank: jnp.ndarray,
        theta_end_bank: jnp.ndarray,
        phi_bar_bank: jnp.ndarray,
        phi_corr_bank: jnp.ndarray,
        x_check: jnp.ndarray,
        y_check: jnp.ndarray,
    ):
        """Evaluate per-lineage labelled log-probabilities on B_{z,check} for float64 acceptance check."""
        lp_old = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_check, y_check))(phi_old_bank)
        lp_end = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_check, y_check))(theta_end_bank)
        lp_bar = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_check, y_check))(phi_bar_bank)
        lp_corr = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_check, y_check))(phi_corr_bank)
        return lp_old, lp_end, lp_bar, lp_corr

    return {
        "eval_deployed_log_q_on_particle_batches": eval_deployed_log_q_on_particle_batches,
        "move_particles_once": move_particles_once,
        "propose_and_correct_lineage_bank": propose_and_correct_lineage_bank,
        "evaluate_check_batch_log_probs": evaluate_check_batch_log_probs,
        "b_factor": b_factor,
    }


def accept_or_reject_lineage_correction_f64(
    phi_old_bank: jnp.ndarray,
    theta_end_bank: jnp.ndarray,
    phi_bar_bank: jnp.ndarray,
    phi_corr_bank: jnp.ndarray,
    lp_old: jnp.ndarray,
    lp_end: jnp.ndarray,
    lp_bar: jnp.ndarray,
    lp_corr: jnp.ndarray,
    alpha: float,
) -> Tuple[jnp.ndarray, Dict[str, Any]]:
    """Step 5 of §4: Compute mean divergence over members and examples on B_{z,check} in float64:
      d(T, s) = expm1(u) - u,  u = log T - log s.
    Publish phi_corr_bank only if all finite and d_corr < d_interp strictly; otherwise publish phi_bar_bank.
    """
    if float(alpha) <= 0.0 or bool(jnp.all(theta_end_bank == phi_old_bank)):
        return phi_old_bank, {
            "accepted_correction": False,
            "d_interp_f64": 0.0,
            "d_corr_f64": 0.0,
            "reason": "exact_noop_equality",
        }

    lp_old_64 = np.asarray(lp_old, dtype=np.float64)
    lp_end_64 = np.asarray(lp_end, dtype=np.float64)
    lp_bar_64 = np.asarray(lp_bar, dtype=np.float64)
    lp_corr_64 = np.asarray(lp_corr, dtype=np.float64)

    c1 = math.log1p(-float(alpha))
    c2 = math.log(float(alpha))
    log_T_64 = np.logaddexp(c1 + lp_old_64, c2 + lp_end_64)

    u_bar = log_T_64 - lp_bar_64
    u_corr = log_T_64 - lp_corr_64

    with np.errstate(over="ignore", invalid="ignore"):
        d_bar_arr = np.expm1(u_bar) - u_bar
        d_corr_arr = np.expm1(u_corr) - u_corr

    d_interp = float(np.mean(d_bar_arr)) if np.all(np.isfinite(d_bar_arr)) else float("inf")
    d_corr = float(np.mean(d_corr_arr)) if np.all(np.isfinite(d_corr_arr)) else float("inf")
    corr_weights_finite = bool(jnp.all(jnp.isfinite(phi_corr_bank)))
    bar_weights_finite = bool(jnp.all(jnp.isfinite(phi_bar_bank)))

    if not bar_weights_finite and not corr_weights_finite:
        raise RuntimeError("Both interpolated and corrected tracker banks are non-finite!")

    if corr_weights_finite and math.isfinite(d_corr) and (d_corr < d_interp):
        return phi_corr_bank, {
            "accepted_correction": True,
            "d_interp_f64": d_interp,
            "d_corr_f64": d_corr,
            "reason": "corrected_strictly_smaller",
        }
    return phi_bar_bank, {
        "accepted_correction": False,
        "d_interp_f64": d_interp,
        "d_corr_f64": d_corr,
        "reason": "interpolated_kept",
    }


def perform_per_lineage_outer_round(
    kernels: Dict[str, Any],
    theta_bank: jnp.ndarray,
    velocities: jnp.ndarray,
    phi_bank: jnp.ndarray,
    precond_D: jnp.ndarray,
    loader: TwoStreamBatchLoader,
    noise_keys: jnp.ndarray,
    eta: float,
    alpha: float,
    b_theta: int = 512,
    b_z: int = 512,
    r_moves: int = 2,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
    """Execute one outer round of the Section 4 8-network per-lineage EFP predictor:
      1. Freeze phi_bank_old.
      2. Move particles r=2 times with frozen q_t = (1/8) sum_j p_{phi_j^old}.
      3. Propose interpolated weights phi_bar_j and 1-step corrected weights phi_corr_j on B_{z,fit}.
      4. Accept/reject on independent B_{z,check} in float64.
      5. Publish phi_bank_next for the following round.
    """
    phi_old = phi_bank
    th_curr = theta_bank
    vel_curr = velocities
    nk_curr = noise_keys

    # Exact no-op shortcut when eta == 0 and velocities == 0
    is_exact_noop = (float(eta) == 0.0) and bool(jnp.all(vel_curr == 0.0))

    dg_norms = []
    for _ in range(r_moves):
        xp_np, yp_np = loader.sample_particle_batches(b_theta)
        xp = jnp.asarray(xp_np, dtype=jnp.float32)
        yp = jnp.asarray(yp_np, dtype=jnp.int32)
        if is_exact_noop:
            # Advance noise keys deterministically to keep RNG stream structure identical
            nk_curr = jax.vmap(lambda k: jax.random.split(k)[1])(nk_curr)
            dg_norms.append(0.0)
        else:
            lq_p = kernels["eval_deployed_log_q_on_particle_batches"](phi_old, xp, yp)
            th_curr, vel_curr, nk_curr, dg_n = kernels["move_particles_once"](
                th_curr, vel_curr, lq_p, precond_D, xp, yp, nk_curr, eta
            )
            dg_norms.append(float(jnp.mean(dg_n)))

    theta_end = th_curr

    # Draw B_{z,fit} and B_{z,check} independently from the training split
    x_fit_np, y_fit_np = loader.sample_tracker_batch(b_z)
    x_chk_np, y_chk_np = loader.sample_tracker_batch(b_z)
    x_fit = jnp.asarray(x_fit_np, dtype=jnp.float32)
    y_fit = jnp.asarray(y_fit_np, dtype=jnp.int32)
    x_chk = jnp.asarray(x_chk_np, dtype=jnp.float32)
    y_chk = jnp.asarray(y_chk_np, dtype=jnp.int32)

    if is_exact_noop:
        phi_next = phi_old
        accept_info = {
            "accepted_correction": False,
            "d_interp_f64": 0.0,
            "d_corr_f64": 0.0,
            "reason": "exact_noop_eta0_v0",
        }
    else:
        phi_bar, phi_corr, fit_losses = kernels["propose_and_correct_lineage_bank"](
            phi_old, theta_end, x_fit, y_fit, alpha
        )
        lp_old, lp_end, lp_bar, lp_corr = kernels["evaluate_check_batch_log_probs"](
            phi_old, theta_end, phi_bar, phi_corr, x_chk, y_chk
        )
        phi_next, accept_info = accept_or_reject_lineage_correction_f64(
            phi_old, theta_end, phi_bar, phi_corr, lp_old, lp_end, lp_bar, lp_corr, alpha=float(alpha)
        )
        accept_info["mean_fit_loss"] = float(jnp.mean(fit_losses))

    accept_info["mean_dg_norm"] = float(np.mean(dg_norms))
    return theta_end, vel_curr, phi_next, nk_curr, accept_info


# ============================================================================
# Section 3: Historical Signal Check (W5 Replay & Convexity Blend Diagnostic)
# ============================================================================

def _compute_post_initial_blend_diagnostic(
    m0_probs_true: np.ndarray,
    hT_probs_true: np.ndarray,
    w_total: float,
) -> Dict[str, Any]:
    """Section 3.4 diagnostic:
      h_T = (1 - w) m_0 + w g,  w = 1 - (1 - alpha)^T.
      On true class put r_i = g_i / m_{0,i}.
      Delta(rho) = -mean_i log(1 + rho * (r_i - 1)),  Delta'(0) = 1 - mean_i r_i.
      Record slope Delta'(0), actual Delta(w), and contribution of largest 1% of per-example changes.
    """
    m0 = np.asarray(m0_probs_true, dtype=np.float64)
    hT = np.asarray(hT_probs_true, dtype=np.float64)
    g = (hT - (1.0 - w_total) * m0) / float(w_total)
    r = g / np.clip(m0, 1e-300, 1.0)

    slope_at_0 = float(1.0 - np.mean(r))
    per_ex_delta_w = -np.log(np.clip(1.0 + w_total * (r - 1.0), 1e-300, None))
    actual_delta_w = float(np.mean(per_ex_delta_w))
    direct_nll_diff = float(np.mean(-np.log(hT)) - np.mean(-np.log(m0)))

    n_ex = per_ex_delta_w.shape[0]
    k_top1 = max(1, int(math.ceil(0.01 * n_ex)))
    # Largest 1% by absolute magnitude AND worst/best 1% signed
    abs_idx = np.argsort(np.abs(per_ex_delta_w))[::-1][:k_top1]
    worst_idx = np.argsort(per_ex_delta_w)[::-1][:k_top1]
    best_idx = np.argsort(per_ex_delta_w)[:k_top1]

    return {
        "w_total": float(w_total),
        "m0_weight_1_minus_w": float(1.0 - w_total),
        "standalone_post_init_g_nll": float(-np.mean(np.log(np.clip(g, 1e-300, 1.0)))),
        "mean_r_i": float(np.mean(r)),
        "slope_delta_prime_0": slope_at_0,
        "initial_slope_delta_prime_0": slope_at_0,
        "convexity_rules_out_any_blend_gain": bool(slope_at_0 >= 0.0),
        "actual_delta_w": actual_delta_w,
        "direct_nll_diff_hT_minus_m0": direct_nll_diff,
        "identity_abs_err": float(abs(actual_delta_w - direct_nll_diff)),
        "largest_1pct_abs_signed_contrib": float(np.sum(per_ex_delta_w[abs_idx]) / float(n_ex)),
        "top_1pct_signed_contribution": float(np.sum(per_ex_delta_w[abs_idx]) / float(n_ex)),
        "top_1pct_abs_contribution_fraction": float(
            np.sum(np.abs(per_ex_delta_w[abs_idx])) / max(float(np.sum(np.abs(per_ex_delta_w))), 1e-30)
        ),
        "worst_1pct_harmful_contrib": float(np.sum(per_ex_delta_w[worst_idx]) / float(n_ex)),
        "best_1pct_helpful_contrib": float(np.sum(per_ex_delta_w[best_idx]) / float(n_ex)),
    }


def run_section3_historical_w5_check(
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 3 historical signal verification and W5 / short-DE exact probability-space
    history check within the 45-minute cap.
    """
    out_path = results_dir / f"section3_historical_w5_check_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Section 3] Loading cached historical signal check from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print("\n=== [Section 3] Historical Signal Check (W5 Replay & Short-DE History) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)

    warm_de_d = np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz", allow_pickle=True)
    warm_bank0 = jnp.asarray(warm_de_d["selected_members"], dtype=jnp.float32)

    # 3.1 Verify initializer NLLs on cal_1024, curve_1928, heldout_2048
    m0_cal = evaluate_bank_full_probs(arch, warm_bank0, splits.cal_1024_x, splits.cal_1024_y)
    m0_curve = evaluate_bank_full_probs(arch, warm_bank0, splits.curve_1928_x, splits.curve_1928_y)
    m0_held = evaluate_bank_full_probs(arch, warm_bank0, splits.heldout_2048_x, splits.heldout_2048_y)

    init_curve_verified = abs(m0_curve["nll"] - 0.1907) < 2e-4
    init_held_verified = abs(m0_held["nll"] - 0.1956) < 2e-4
    print(
        f"  [3.1] Initializer NLLs: cal_1024={m0_cal['nll']:.6f}, "
        f"curve_1928={m0_curve['nll']:.6f} (expected 0.1907, verified={init_curve_verified}), "
        f"heldout_2048={m0_held['nll']:.6f} (expected 0.1956, verified={init_held_verified})"
    )

    # Replay the exact historical W5 trajectory (which used history_stride=2 in followup_analysis.py)
    # AND the exact stride=1 every-endpoint W5 trajectory (T=216, alpha=1-2^{-1/108}).
    from pro_efp.nn.followup_analysis import _build_generalized_particle_and_tracker_kernels
    from pro_efp.nn.methods import TwoStreamConfig, init_two_stream_state

    gk = _build_generalized_particle_and_tracker_kernels(arch, n_train=splits.n_train, c_d=2345.21, gamma=0.1)
    alpha = ALPHA_TWO_PASS
    eta = 0.00015
    total_rounds = 216

    def _replay_w5_with_stride(history_stride: int) -> Dict[str, Any]:
        t_r0 = time.perf_counter()
        cfg = TwoStreamConfig(
            n_particles=8,
            n_train=splits.n_train,
            c_d=2345.21,
            eta=eta,
            gamma=0.1,
            b_theta=512,
            b_z=512,
            r_moves=2,
            s_fit_steps=0,
            alpha=alpha,
            tracker_lr=0.0,
            seed=seed,
            start_type="warm",
            stage_id=f"w5_replay_stride{history_stride}",
            experiment_id=f"w5_replay_stride{history_stride}_seed{seed}",
        )
        loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
        st = init_two_stream_state(arch, arch, cfg, warm_bank0, warm_bank0[0], loader, precond_D=precond_D)
        bank = st.bank
        velocities = st.velocities
        noise_keys = jnp.asarray(st.rng_particle_noise_keys, dtype=jnp.uint32)

        max_snaps = (total_rounds + history_stride - 1) // history_stride
        snap_banks_np = np.zeros((max_snaps, 8, arch.dim), dtype=np.float32)
        snap_log_weights_np = np.full((max_snaps,), -1e30, dtype=np.float32)
        snap_banks_jnp = jnp.asarray(snap_banks_np)
        snap_log_weights_jnp = jnp.asarray(snap_log_weights_np)

        log_w0 = 0.0
        block_gain = 1.0 - ((1.0 - alpha) ** history_stride)
        c1_block = math.log1p(-block_gain)
        c2_block = math.log(block_gain)

        # Stream exact every-round probability-space history h_t = (1-alpha)h_{t-1} + alpha m_t^+
        # on cal_1024, curve_1928, and heldout_2048!
        h_every_cal = m0_cal["probs_all"].copy()
        h_every_curve = m0_curve["probs_all"].copy()
        h_every_held = m0_held["probs_all"].copy()

        # Also track stride-matched history on the panels ( matches snap_banks_jnp when history_stride=2 )
        h_stride_cal = m0_cal["probs_all"].copy()
        h_stride_curve = m0_curve["probs_all"].copy()
        h_stride_held = m0_held["probs_all"].copy()

        for round_t in range(total_rounds):
            for _ in range(2):
                x_p_np, y_p_np = loader.sample_particle_batches(512)
                x_p = jnp.asarray(x_p_np, dtype=jnp.float32)
                y_p = jnp.asarray(y_p_np, dtype=jnp.int32)
                lq0_p = gk["eval_bank_mixture_log_q_particles"](warm_bank0, x_p, y_p)
                lq_p = gk["eval_history_shadow_log_q_particles"](
                    snap_banks_jnp, snap_log_weights_jnp, lq0_p, log_w0, x_p, y_p
                )
                bank, velocities, noise_keys, _, _, _, _ = gk["move_particles_with_log_q"](
                    bank, velocities, lq_p, precond_D, x_p, y_p, noise_keys, eta
                )

            _ = loader.sample_tracker_batch(512)
            # Update every-endpoint probability-space history h_t = (1-alpha)h_{t-1} + alpha m_t^+
            ev_cal_t = evaluate_bank_full_probs(arch, bank, splits.cal_1024_x, splits.cal_1024_y)
            ev_curve_t = evaluate_bank_full_probs(arch, bank, splits.curve_1928_x, splits.curve_1928_y)
            ev_held_t = evaluate_bank_full_probs(arch, bank, splits.heldout_2048_x, splits.heldout_2048_y)

            h_every_cal = (1.0 - alpha) * h_every_cal + alpha * ev_cal_t["probs_all"]
            h_every_curve = (1.0 - alpha) * h_every_curve + alpha * ev_curve_t["probs_all"]
            h_every_held = (1.0 - alpha) * h_every_held + alpha * ev_held_t["probs_all"]

            if (round_t + 1) % history_stride == 0:
                slot = round_t // history_stride
                active_mask = snap_log_weights_np > -1e20
                snap_log_weights_np[active_mask] += c1_block
                snap_log_weights_np[slot] = c2_block
                snap_banks_np[slot] = np.asarray(bank, dtype=np.float32)
                log_w0 += c1_block
                snap_banks_jnp = jnp.asarray(snap_banks_np)
                snap_log_weights_jnp = jnp.asarray(snap_log_weights_np)

                h_stride_cal = (1.0 - block_gain) * h_stride_cal + block_gain * ev_cal_t["probs_all"]
                h_stride_curve = (1.0 - block_gain) * h_stride_curve + block_gain * ev_curve_t["probs_all"]
                h_stride_held = (1.0 - block_gain) * h_stride_held + block_gain * ev_held_t["probs_all"]

        live_end_cal = ev_cal_t
        live_end_curve = ev_curve_t
        live_end_held = ev_held_t

        h_every_cal_sc = evaluate_probs_matrix(h_every_cal, splits.cal_1024_y)
        h_every_curve_sc = evaluate_probs_matrix(h_every_curve, splits.curve_1928_y)
        h_every_held_sc = evaluate_probs_matrix(h_every_held, splits.heldout_2048_y)

        h_stride_cal_sc = evaluate_probs_matrix(h_stride_cal, splits.cal_1024_y)
        h_stride_curve_sc = evaluate_probs_matrix(h_stride_curve, splits.curve_1928_y)
        h_stride_held_sc = evaluate_probs_matrix(h_stride_held, splits.heldout_2048_y)

        w_total = 1.0 - ((1.0 - alpha) ** total_rounds)  # 0.75 exactly for T=216
        return {
            "history_stride": history_stride,
            "m0_weight_at_T": float(math.exp(log_w0)),
            "w_total": float(w_total),
            "live_pass4": {
                "cal_1024": {"nll": live_end_cal["nll"], "acc": live_end_cal["acc"]},
                "curve_1928": {"nll": live_end_curve["nll"], "acc": live_end_curve["acc"]},
                "heldout_2048": {"nll": live_end_held["nll"], "acc": live_end_held["acc"]},
            },
            "every_endpoint_history_hT": {
                "cal_1024": {"nll": h_every_cal_sc["nll"], "acc": h_every_cal_sc["acc"]},
                "curve_1928": {"nll": h_every_curve_sc["nll"], "acc": h_every_curve_sc["acc"]},
                "heldout_2048": {"nll": h_every_held_sc["nll"], "acc": h_every_held_sc["acc"]},
            },
            "stride_snapshot_history": {
                "cal_1024": {"nll": h_stride_cal_sc["nll"], "acc": h_stride_cal_sc["acc"]},
                "curve_1928": {"nll": h_stride_curve_sc["nll"], "acc": h_stride_curve_sc["acc"]},
                "heldout_2048": {"nll": h_stride_held_sc["nll"], "acc": h_stride_held_sc["acc"]},
            },
            "blend_diagnostics_every_endpoint": {
                "cal_1024": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_cal["log_probs_true"]), np.exp(h_every_cal_sc["log_probs_true"]), w_total
                ),
                "curve_1928": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_curve["log_probs_true"]), np.exp(h_every_curve_sc["log_probs_true"]), w_total
                ),
                "heldout_2048": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_held["log_probs_true"]), np.exp(h_every_held_sc["log_probs_true"]), w_total
                ),
            },
            "blend_diagnostics_stride_snapshot": {
                "cal_1024": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_cal["log_probs_true"]), np.exp(h_stride_cal_sc["log_probs_true"]), w_total
                ),
                "curve_1928": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_curve["log_probs_true"]), np.exp(h_stride_curve_sc["log_probs_true"]), w_total
                ),
                "heldout_2048": _compute_post_initial_blend_diagnostic(
                    np.exp(m0_held["log_probs_true"]), np.exp(h_stride_held_sc["log_probs_true"]), w_total
                ),
            },
            "wall_time_sec": time.perf_counter() - t_r0,
        }

    print("  [3.2] Replaying historical W5 (stride=2 from followup_analysis.py) & exact every-endpoint W5 (stride=1)...")
    w5_stride2 = _replay_w5_with_stride(history_stride=2)
    w5_stride1 = _replay_w5_with_stride(history_stride=1)

    w5_live_curve_verified = abs(w5_stride2["live_pass4"]["curve_1928"]["nll"] - 0.193725) < 2e-4
    w5_live_held_verified = abs(w5_stride2["live_pass4"]["heldout_2048"]["nll"] - 0.198114) < 2e-4
    w5_hist_01899_verified = abs(w5_stride2["stride_snapshot_history"]["curve_1928"]["nll"] - 0.189886) < 2e-4
    print(
        f"    Historical W5 (stride=2): live curve={w5_stride2['live_pass4']['curve_1928']['nll']:.6f}, "
        f"live heldout={w5_stride2['live_pass4']['heldout_2048']['nll']:.6f}, "
        f"stride-2 history curve={w5_stride2['stride_snapshot_history']['curve_1928']['nll']:.6f} "
        f"(heldout={w5_stride2['stride_snapshot_history']['heldout_2048']['nll']:.6f}), "
        f"every-endpoint history curve={w5_stride2['every_endpoint_history_hT']['curve_1928']['nll']:.6f} "
        f"(heldout={w5_stride2['every_endpoint_history_hT']['heldout_2048']['nll']:.6f})"
    )
    print(
        f"    Exact Every-Endpoint W5 (stride=1): live curve={w5_stride1['live_pass4']['curve_1928']['nll']:.6f}, "
        f"live heldout={w5_stride1['live_pass4']['heldout_2048']['nll']:.6f}, "
        f"every-endpoint history curve={w5_stride1['every_endpoint_history_hT']['curve_1928']['nll']:.6f} "
        f"(heldout={w5_stride1['every_endpoint_history_hT']['heldout_2048']['nll']:.6f})"
    )

    # 3.3 Short-run DE continuation (4 epochs = 4 passes, mapped to 216 normalized checkpoints)
    # and 24-epoch DE continuation history diagnostic
    print("  [3.3] Computing short-run (4-epoch) and 24-epoch DE continuation exact probability-space histories...")
    short_de_hist = _run_de_probability_history_diagnostic(
        arch=arch,
        splits=splits,
        warm_de_d=warm_de_d,
        m0_cal=m0_cal,
        m0_curve=m0_curve,
        m0_held=m0_held,
        epochs=4,
        total_schedule_epochs=24,
        n_history_rounds=216,
        alpha=alpha,
        seed=seed,
    )
    full24_de_hist = _run_de_probability_history_diagnostic(
        arch=arch,
        splits=splits,
        warm_de_d=warm_de_d,
        m0_cal=m0_cal,
        m0_curve=m0_curve,
        m0_held=m0_held,
        epochs=24,
        total_schedule_epochs=24,
        n_history_rounds=216,
        alpha=alpha,
        seed=seed,
    )
    print(
        f"    Short 4-Epoch DE History: curve_1928={short_de_hist['history_hT']['curve_1928']['nll']:.6f}, "
        f"heldout_2048={short_de_hist['history_hT']['heldout_2048']['nll']:.6f} "
        f"(live 4-ep curve={short_de_hist['live_end']['curve_1928']['nll']:.6f}, "
        f"heldout={short_de_hist['live_end']['heldout_2048']['nll']:.6f})"
    )
    print(
        f"    Full 24-Epoch DE History: curve_1928={full24_de_hist['history_hT']['curve_1928']['nll']:.6f}, "
        f"heldout_2048={full24_de_hist['history_hT']['heldout_2048']['nll']:.6f} "
        f"(cal-selected 24-ep curve={full24_de_hist['cal_selected_end']['curve_1928']['nll']:.6f}, "
        f"heldout={full24_de_hist['cal_selected_end']['heldout_2048']['nll']:.6f})"
    )

    res = {
        "seed": seed,
        "verification": {
            "init_curve_1928_nll": m0_curve["nll"],
            "init_heldout_2048_nll": m0_held["nll"],
            "init_cal_1024_nll": m0_cal["nll"],
            "init_verified_within_2e4": bool(init_curve_verified and init_held_verified),
            "w5_live_curve_verified_within_2e4": bool(w5_live_curve_verified),
            "w5_live_heldout_verified_within_2e4": bool(w5_live_held_verified),
            "w5_01899_reconciliation_verified": bool(w5_hist_01899_verified),
            "reconciliation_note": (
                f"In followup_analysis.py, W5 used history_stride=2 (updating the snapshot buffer every 2 rounds "
                f"with block_gain = 1 - (1 - alpha)^2), which gives {w5_stride2['stride_snapshot_history']['curve_1928']['nll']:.6f} "
                f"(rounded to 0.1899) on curve_1928 and {w5_stride2['stride_snapshot_history']['heldout_2048']['nll']:.6f} on heldout_2048 "
                f"(and {w5_stride2['stride_snapshot_history']['cal_1024']['nll']:.6f} on cal_1024). Evaluating every single round's endpoint "
                f"(T=216) along that same historical trajectory gives {w5_stride2['every_endpoint_history_hT']['curve_1928']['nll']:.6f} on "
                f"curve_1928, {w5_stride2['every_endpoint_history_hT']['heldout_2048']['nll']:.6f} on heldout_2048, and "
                f"{w5_stride2['every_endpoint_history_hT']['cal_1024']['nll']:.6f} on cal_1024. Running W5 with history_stride=1 "
                f"(every-round denominator feedback) changes the stochastic ratio trajectory and gives live Pass-4 NLL "
                f"{w5_stride1['live_pass4']['curve_1928']['nll']:.6f} / {w5_stride1['live_pass4']['heldout_2048']['nll']:.6f} and history NLL "
                f"{w5_stride1['every_endpoint_history_hT']['curve_1928']['nll']:.6f} / {w5_stride1['every_endpoint_history_hT']['heldout_2048']['nll']:.6f}. "
                f"Both versions are preserved here."
            ),
        },
        "w5_historical_stride2": w5_stride2,
        "w5_exact_every_round_stride1": w5_stride1,
        "short_4epoch_de_continuation_history": short_de_hist,
        "full_24epoch_de_continuation_history": full24_de_hist,
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(res, out_path)
    return res


def _run_de_probability_history_diagnostic(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    warm_de_d: Any,
    m0_cal: Dict[str, Any],
    m0_curve: Dict[str, Any],
    m0_held: Dict[str, Any],
    epochs: int,
    total_schedule_epochs: int,
    n_history_rounds: int,
    alpha: float,
    seed: int,
) -> Dict[str, Any]:
    """Run ordinary DE continuation for `epochs` epochs (using the 24-epoch cosine schedule) and map
    216 evenly spaced optimizer snapshots to h_t = (1-alpha)h_{t-1} + alpha m_t^+ in probability space (§3.3).
    """
    n_train = splits.n_train
    batch_size = 128
    steps_per_epoch = n_train // batch_size
    total_sched_steps = total_schedule_epochs * steps_per_epoch
    run_steps = epochs * steps_per_epoch
    lr0 = 0.005
    lr_min = 0.0005
    lr_min_ratio = lr_min / lr0
    momentum = 0.9
    n_particles = 8

    thetas = jnp.asarray(warm_de_d["final_epoch_members"], dtype=jnp.float32)
    velocities = jnp.asarray(warm_de_d["final_velocities"], dtype=jnp.float32)
    warm_bank0 = jnp.asarray(warm_de_d["selected_members"], dtype=jnp.float32)

    from pro_efp.nn.methods import _de_member_loss

    @jax.jit
    def _step_all_members(th_bank, vel_bank, x_bank_b, y_bank_b, step_idx):
        cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_sched_steps)))
        lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)

        def _one_member(th, vel, xb, yb):
            g = jax.grad(_de_member_loss, argnums=1)(arch, th, xb, yb, n_train, 0.0)
            vel_next = jnp.float32(momentum) * vel + g
            th_next = th - lr_t * vel_next
            return th_next, vel_next

        return jax.vmap(_one_member)(th_bank, vel_bank, x_bank_b, y_bank_b)

    rngs = [np.random.default_rng(100_000 * int(seed + 500) + 1_000 * int(m) + 7) for m in range(n_particles)]

    # Map r = 1..216 to completed step indices floor(r * run_steps / 216)
    target_steps = [max(1, int(round(r * run_steps / float(n_history_rounds)))) for r in range(1, n_history_rounds + 1)]
    step_to_rounds: Dict[int, int] = {}
    for s in target_steps:
        step_to_rounds[s] = step_to_rounds.get(s, 0) + 1

    h_cal = m0_cal["probs_all"].copy()
    h_curve = m0_curve["probs_all"].copy()
    h_held = m0_held["probs_all"].copy()

    best_thetas = np.asarray(warm_bank0, dtype=np.float32).copy()
    best_cal_nlls = np.asarray(m0_cal["member_nlls"], dtype=np.float64).copy()

    global_step = 0
    for epoch in range(1, epochs + 1):
        perms = np.stack(
            [
                rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64)
                for m in range(n_particles)
            ],
            axis=0,
        ).reshape(n_particles, steps_per_epoch, batch_size)

        for s_idx in range(steps_per_epoch):
            idx_step = perms[:, s_idx, :].reshape(-1)
            x_flat, y_flat = splits.train_source.get_batch_by_indices(idx_step)
            x_b = jnp.asarray(
                x_flat.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32
            )
            y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
            thetas, velocities = _step_all_members(thetas, velocities, x_b, y_b, jnp.int32(global_step))
            global_step += 1

            if global_step in step_to_rounds:
                ev_cal = evaluate_bank_full_probs(arch, thetas, splits.cal_1024_x, splits.cal_1024_y)
                ev_curve = evaluate_bank_full_probs(arch, thetas, splits.curve_1928_x, splits.curve_1928_y)
                ev_held = evaluate_bank_full_probs(arch, thetas, splits.heldout_2048_x, splits.heldout_2048_y)
                for _ in range(step_to_rounds[global_step]):
                    h_cal = (1.0 - alpha) * h_cal + alpha * ev_cal["probs_all"]
                    h_curve = (1.0 - alpha) * h_curve + alpha * ev_curve["probs_all"]
                    h_held = (1.0 - alpha) * h_held + alpha * ev_held["probs_all"]

        cal_ep = stream_evaluate_bank_raw_log_score(arch, thetas, splits.cal_1024_x, splits.cal_1024_y)
        for m in range(n_particles):
            if cal_ep["member_nlls"][m] < best_cal_nlls[m]:
                best_cal_nlls[m] = float(cal_ep["member_nlls"][m])
                best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)

    live_end_cal = evaluate_bank_full_probs(arch, thetas, splits.cal_1024_x, splits.cal_1024_y)
    live_end_curve = evaluate_bank_full_probs(arch, thetas, splits.curve_1928_x, splits.curve_1928_y)
    live_end_held = evaluate_bank_full_probs(arch, thetas, splits.heldout_2048_x, splits.heldout_2048_y)

    sel_bank = jnp.asarray(best_thetas, dtype=jnp.float32)
    sel_cal = evaluate_bank_full_probs(arch, sel_bank, splits.cal_1024_x, splits.cal_1024_y)
    sel_curve = evaluate_bank_full_probs(arch, sel_bank, splits.curve_1928_x, splits.curve_1928_y)
    sel_held = evaluate_bank_full_probs(arch, sel_bank, splits.heldout_2048_x, splits.heldout_2048_y)

    h_cal_sc = evaluate_probs_matrix(h_cal, splits.cal_1024_y)
    h_curve_sc = evaluate_probs_matrix(h_curve, splits.curve_1928_y)
    h_held_sc = evaluate_probs_matrix(h_held, splits.heldout_2048_y)
    w_total = 1.0 - ((1.0 - alpha) ** n_history_rounds)

    return {
        "epochs": epochs,
        "total_optimizer_steps_per_member": run_steps,
        "history_rounds": n_history_rounds,
        "checkpoint_granularity_steps": float(run_steps) / float(n_history_rounds),
        "live_end": {
            "cal_1024": {"nll": live_end_cal["nll"], "acc": live_end_cal["acc"]},
            "curve_1928": {"nll": live_end_curve["nll"], "acc": live_end_curve["acc"]},
            "heldout_2048": {"nll": live_end_held["nll"], "acc": live_end_held["acc"]},
        },
        "cal_selected_end": {
            "cal_1024": {"nll": sel_cal["nll"], "acc": sel_cal["acc"]},
            "curve_1928": {"nll": sel_curve["nll"], "acc": sel_curve["acc"]},
            "heldout_2048": {"nll": sel_held["nll"], "acc": sel_held["acc"]},
        },
        "history_hT": {
            "cal_1024": {"nll": h_cal_sc["nll"], "acc": h_cal_sc["acc"]},
            "curve_1928": {"nll": h_curve_sc["nll"], "acc": h_curve_sc["acc"]},
            "heldout_2048": {"nll": h_held_sc["nll"], "acc": h_held_sc["acc"]},
        },
        "blend_diagnostics": {
            "cal_1024": _compute_post_initial_blend_diagnostic(
                np.exp(m0_cal["log_probs_true"]), np.exp(h_cal_sc["log_probs_true"]), w_total
            ),
            "curve_1928": _compute_post_initial_blend_diagnostic(
                np.exp(m0_curve["log_probs_true"]), np.exp(h_curve_sc["log_probs_true"]), w_total
            ),
            "heldout_2048": _compute_post_initial_blend_diagnostic(
                np.exp(m0_held["log_probs_true"]), np.exp(h_held_sc["log_probs_true"]), w_total
            ),
        },
    }


# ============================================================================
# Section 4 & 4a: Pre-Scaling Fixture Verification & Pre-Rate Controls
# ============================================================================

def run_section4_fixtures_and_controls(
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 4 pre-scaling fixture checks and Section 4a Controls 1 & 2."""
    out_path = results_dir / f"section4_fixtures_and_controls_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Section 4] Loading cached fixtures and controls from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print("\n=== [Section 4 & 4a] Pre-Scaling Fixture Verification & Pre-Rate Controls ===")

    # 1. Tiny fixture verification on a small synthetic MLP
    arch_syn = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=12, num_classes=4)
    precond_syn = build_prior_variance_preconditioner(arch_syn)
    n_syn = 512
    src_syn = StatelessGeneratorBatchSource(n_rows=n_syn, image_shape=(4, 4, 1), num_classes=4, seed=404)
    k_init = jax.random.PRNGKey(4001)
    warm_syn = arch_syn.sample_prior(k_init, 8, dtype=jnp.float32)

    # 1a. Exact initialization check
    theta0 = jnp.array(warm_syn, copy=True)
    phi0 = jnp.array(warm_syn, copy=True)
    vel0 = jnp.zeros_like(theta0)
    init_exact = bool(jnp.all(theta0 == warm_syn) and jnp.all(phi0 == warm_syn) and jnp.all(vel0 == 0.0))

    # 1b. T_j averaging identity: (1/8) sum_j T_j(y|x) == (1-alpha) q_t(y|x) + alpha m_t^+(y|x)
    theta_end_syn = arch_syn.sample_prior(jax.random.PRNGKey(4002), 8, dtype=jnp.float32)
    x_test_syn, y_test_syn = src_syn.get_batch_by_indices(np.arange(32, dtype=np.int64))
    x_syn_jnp = jnp.asarray(x_test_syn, dtype=jnp.float32)
    y_syn_jnp = jnp.asarray(y_test_syn, dtype=jnp.int32)

    lp_old_syn = np.asarray(
        jax.vmap(lambda th: raw_labelled_log_probs_batch(arch_syn, th, x_syn_jnp, y_syn_jnp))(phi0),
        dtype=np.float64,
    )
    lp_end_syn = np.asarray(
        jax.vmap(lambda th: raw_labelled_log_probs_batch(arch_syn, th, x_syn_jnp, y_syn_jnp))(theta_end_syn),
        dtype=np.float64,
    )
    alpha_test = ALPHA_TWO_PASS
    p_old_syn = np.exp(lp_old_syn)
    p_end_syn = np.exp(lp_end_syn)
    T_j_syn = (1.0 - alpha_test) * p_old_syn + alpha_test * p_end_syn
    mean_T_j = np.mean(T_j_syn, axis=0)
    q_t_syn = np.mean(p_old_syn, axis=0)
    m_end_syn = np.mean(p_end_syn, axis=0)
    desired_one_round = (1.0 - alpha_test) * q_t_syn + alpha_test * m_end_syn
    tj_identity_max_abs_err = float(np.max(np.abs(mean_T_j - desired_one_round)))

    # 1c. Finite-difference check of d(T_j, p_{phi_bar_j}) derivative in float64
    phi_bar_0 = jnp.asarray(phi0[0] + alpha_test * (theta_end_syn[0] - phi0[0]), dtype=jnp.float64)
    x_syn_64 = jnp.asarray(x_test_syn[:16], dtype=jnp.float64)
    y_syn_16 = jnp.asarray(y_test_syn[:16], dtype=jnp.int32)
    log_T0_64 = jnp.asarray(np.log(T_j_syn[0, :16]), dtype=jnp.float64)

    def _d_loss_64(ph):
        ls = raw_labelled_log_probs_batch(arch_syn, ph, x_syn_64, y_syn_16)
        u = log_T0_64 - ls
        return jnp.mean(jnp.expm1(u) - u)

    grad_auto_64 = np.asarray(jax.grad(_d_loss_64)(phi_bar_0), dtype=np.float64)
    eps_fd = 1e-6
    grad_fd_64 = np.zeros_like(grad_auto_64)
    for idx_p in range(min(32, phi_bar_0.shape[0])):
        e_vec = np.zeros_like(grad_auto_64)
        e_vec[idx_p] = eps_fd
        f_plus = float(_d_loss_64(phi_bar_0 + jnp.asarray(e_vec)))
        f_minus = float(_d_loss_64(phi_bar_0 - jnp.asarray(e_vec)))
        grad_fd_64[idx_p] = (f_plus - f_minus) / (2.0 * eps_fd)
    fd_max_abs_err = float(np.max(np.abs(grad_auto_64[:32] - grad_fd_64[:32])))
    fd_rel_err = float(fd_max_abs_err / max(float(np.max(np.abs(grad_auto_64[:32]))), 1e-12))

    # 1d. Exact q preservation when old and endpoint networks coincide
    kern_syn = build_per_lineage_efp_kernels(arch_syn, n_train=n_syn, c_d=10.0, gamma=0.1)
    phi_bar_eq, phi_corr_eq, _ = kern_syn["propose_and_correct_lineage_bank"](
        phi0, phi0, x_syn_jnp, y_syn_jnp, alpha_test
    )
    equal_weights_bar_diff = float(jnp.max(jnp.abs(phi_bar_eq - phi0)))
    equal_weights_corr_diff = float(jnp.max(jnp.abs(phi_corr_eq - phi0)))

    # 1e. B_z causality & next-round publication check
    ldr1 = TwoStreamBatchLoader(src_syn, n_particles=8, seed=11)
    ldr2 = TwoStreamBatchLoader(src_syn, n_particles=8, seed=11)
    # Perturb ONLY tracker_data_key in ldr2
    ldr2.tracker_data_key = np.asarray(jax.random.fold_in(jax.random.PRNGKey(88888), 13), dtype=np.uint32)
    nk_init = jnp.asarray( jax.random.split(jax.random.PRNGKey(777), 8), dtype=jnp.uint32 )

    th1_r1, v1_r1, ph1_r1, nk1_r1, _ = perform_per_lineage_outer_round(
        kern_syn, theta0, vel0, phi0, precond_syn, ldr1, nk_init, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
    )
    th2_r1, v2_r1, ph2_r1, nk2_r1, _ = perform_per_lineage_outer_round(
        kern_syn, theta0, vel0, phi0, precond_syn, ldr2, nk_init, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
    )
    same_round_theta_diff = float(jnp.max(jnp.abs(th1_r1 - th2_r1)))
    same_round_vel_diff = float(jnp.max(jnp.abs(v1_r1 - v2_r1)))
    same_round_phi_diff = float(jnp.max(jnp.abs(ph1_r1 - ph2_r1)))

    # Next round reads published phi_r1 -> particle endpoints must now differ!
    th1_r2, _, _, _, _ = perform_per_lineage_outer_round(
        kern_syn, th1_r1, v1_r1, ph1_r1, precond_syn, ldr1, nk1_r1, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
    )
    th2_r2, _, _, _, _ = perform_per_lineage_outer_round(
        kern_syn, th2_r1, v2_r1, ph2_r1, precond_syn, ldr2, nk2_r1, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
    )
    next_round_theta_diff = float(jnp.max(jnp.abs(th1_r2 - th2_r2)))

    # 1f. Save/resume bit-for-bit reproduction & diagnostic flag invariance (6 rounds vs 3 + 3 rounds)
    ldr_6 = TwoStreamBatchLoader(src_syn, n_particles=8, seed=21)
    th_6, v_6, ph_6, nk_6 = theta0, vel0, phi0, nk_init
    for r_i in range(6):
        th_6, v_6, ph_6, nk_6, _ = perform_per_lineage_outer_round(
            kern_syn, th_6, v_6, ph_6, precond_syn, ldr_6, nk_6, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
        )
        # Interleave diagnostic evaluation onrounds 0..5 to verify diagnostic invariance
        _ = evaluate_bank_full_probs(arch_syn, ph_6, x_test_syn, y_test_syn)

    ldr_3a = TwoStreamBatchLoader(src_syn, n_particles=8, seed=21)
    th_3, v_3, ph_3, nk_3 = theta0, vel0, phi0, nk_init
    for _ in range(3):
        th_3, v_3, ph_3, nk_3, _ = perform_per_lineage_outer_round(
            kern_syn, th_3, v_3, ph_3, precond_syn, ldr_3a, nk_3, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
        )
    saved_state_dict = {
        "theta": np.asarray(th_3),
        "vel": np.asarray(v_3),
        "phi": np.asarray(ph_3),
        "nk": np.asarray(nk_3),
        "loader_state": ldr_3a.get_state(),
    }
    ldr_3b = TwoStreamBatchLoader(src_syn, n_particles=8, seed=999)
    ls = saved_state_dict["loader_state"]
    ldr_3b.set_state(
        ls["particle_data_keys"], ls["particle_positions"], ls["tracker_data_key"], ls["tracker_position"]
    )
    th_res = jnp.asarray(saved_state_dict["theta"])
    v_res = jnp.asarray(saved_state_dict["vel"])
    ph_res = jnp.asarray(saved_state_dict["phi"])
    nk_res = jnp.asarray(saved_state_dict["nk"])
    for _ in range(3):
        th_res, v_res, ph_res, nk_res, _ = perform_per_lineage_outer_round(
            kern_syn, th_res, v_res, ph_res, precond_syn, ldr_3b, nk_res, eta=0.01, alpha=alpha_test, b_theta=16, b_z=16
        )
    resume_theta_diff = float(jnp.max(jnp.abs(th_6 - th_res)))
    resume_vel_diff = float(jnp.max(jnp.abs(v_6 - v_res)))
    resume_phi_diff = float(jnp.max(jnp.abs(ph_6 - ph_res)))

    # 2. Control 1 (§4a): eta = 0, start with zero velocities, run 54 rounds on deterministic fixture
    print("  [Control 1] Running eta=0, v=0 no-op control for 54 rounds on deterministic fixture...")
    ldr_noop = TwoStreamBatchLoader(src_syn, n_particles=8, seed=11)
    th_noop, v_noop, ph_noop, nk_noop = theta0, vel0, phi0, nk_init
    for _ in range(54):
        th_noop, v_noop, ph_noop, nk_noop, _ = perform_per_lineage_outer_round(
            kern_syn, th_noop, v_noop, ph_noop, precond_syn, ldr_noop, nk_noop, eta=0.0, alpha=alpha_test, b_theta=16, b_z=16
        )
    noop_theta_max_diff = float(jnp.max(jnp.abs(th_noop - theta0)))
    noop_phi_max_diff = float(jnp.max(jnp.abs(ph_noop - phi0)))
    noop_vel_max_diff = float(jnp.max(jnp.abs(v_noop)))

    ev_noop_f32 = evaluate_bank_full_probs(arch_syn, ph_noop, x_test_syn, y_test_syn)
    ev_warm_f32 = evaluate_bank_full_probs(arch_syn, theta0, x_test_syn, y_test_syn)

    # Also compute pure FP64 forward reference on the fixture
    th0_64 = jnp.asarray(theta0, dtype=jnp.float64)
    lp_all_64 = np.asarray(
        jax.vmap(lambda th: raw_log_probs_batch(arch_syn, th, jnp.asarray(x_test_syn, dtype=jnp.float64)))(th0_64),
        dtype=np.float64,
    )
    probs_ref_64 = np.mean(np.exp(lp_all_64), axis=0)
    idx_32 = np.arange(y_test_syn.shape[0])
    nll_ref_64 = float(-np.mean(np.log(probs_ref_64[idx_32, y_test_syn])))

    noop_prob_diff_vs_f32_warm = float(np.max(np.abs(ev_noop_f32["probs_all"] - ev_warm_f32["probs_all"])))
    noop_nll_diff_vs_f32_warm = float(abs(ev_noop_f32["nll"] - ev_warm_f32["nll"]))
    noop_prob_diff_vs_f64_ref = float(np.max(np.abs(ev_noop_f32["probs_all"] - probs_ref_64)))
    noop_nll_diff_vs_f64_ref = float(abs(ev_noop_f32["nll"] - nll_ref_64))
    control1_passed = bool(
        noop_theta_max_diff == 0.0
        and noop_phi_max_diff == 0.0
        and noop_prob_diff_vs_f32_warm == 0.0
        and noop_prob_diff_vs_f64_ref < 1e-6
        and noop_nll_diff_vs_f64_ref < 1e-6
    )
    print(
        f"    Control 1 (54 rounds, eta=0): theta_diff={noop_theta_max_diff:.2e}, "
        f"phi_diff={noop_phi_max_diff:.2e}, prob_diff(vs FP32)={noop_prob_diff_vs_f32_warm:.2e}, "
        f"prob_diff(vs FP64)={noop_prob_diff_vs_f64_ref:.2e}, nll_diff(vs FP64)={noop_nll_diff_vs_f64_ref:.2e} "
        f"-> {'PASSED' if control1_passed else 'FAILED'}"
    )

    # 3. Control 2 (§4a): First particle drift check on a shared debug minibatch B at the real Tier-0 CNN warm bank
    print("  [Control 2] Running first particle drift check on shared debug minibatch B at warm CNN bank...")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch_cnn = build_tier0_fmnist_cnn()
    precond_cnn = build_prior_variance_preconditioner(arch_cnn)
    warm_de_d = np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz", allow_pickle=True)
    warm_bank0 = jnp.asarray(warm_de_d["selected_members"], dtype=jnp.float32)

    x_dbg_np, y_dbg_np = splits.train_source.get_batch_by_indices(np.arange(128, dtype=np.int64))
    b_factor = compute_b_factor(2345.21, splits.n_train)
    n_train_f = float(splits.n_train)

    # Evaluate F_B and kernel gradients in FP64
    warm_64 = jnp.asarray(warm_bank0, dtype=jnp.float64)
    D_64 = jnp.asarray(precond_cnn, dtype=jnp.float64)
    x_dbg_64 = jnp.asarray(x_dbg_np, dtype=jnp.float64)
    y_dbg_jnp = jnp.asarray(y_dbg_np, dtype=jnp.int32)

    def _F_B_64(bank_in):
        lp_m = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch_cnn, th, x_dbg_64, y_dbg_jnp))(bank_in)
        log_m = jax.scipy.special.logsumexp(lp_m, axis=0) - jnp.log(jnp.float64(8.0))
        L_B = -jnp.mean(log_m)
        V_sum = jnp.sum(jax.vmap(arch_cnn.prior_energy)(bank_in))
        return jnp.float64(b_factor) * L_B + V_sum / jnp.float64(8.0 * n_train_f)

    grad_FB_64 = np.asarray(jax.grad(_F_B_64)(warm_64), dtype=np.float64)  # (8, dim)

    # Actual particle kernel gradient g_j at detached q = m_0 in FP64
    lp_m0_64 = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch_cnn, th, x_dbg_64, y_dbg_jnp))(warm_64)
    lq0_64 = jax.lax.stop_gradient(jax.scipy.special.logsumexp(lp_m0_64, axis=0) - jnp.log(jnp.float64(8.0)))
    g_kernel_64 = np.asarray(
        jax.vmap(
            lambda th: arch_cnn.prior_grad(th) / jnp.float64(n_train_f)
            + raw_particle_data_grad_batch(arch_cnn, th, x_dbg_64, y_dbg_jnp, lq0_64, b_factor=b_factor)
        )(warm_64),
        dtype=np.float64,
    )

    # Also evaluate in FP32
    x_dbg_32 = jnp.asarray(x_dbg_np, dtype=jnp.float32)
    lp_m0_32 = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch_cnn, th, x_dbg_32, y_dbg_jnp))(warm_bank0)
    lq0_32 = jax.lax.stop_gradient(jax.scipy.special.logsumexp(lp_m0_32, axis=0) - jnp.log(jnp.float32(8.0)))
    g_kernel_32 = np.asarray(
        jax.vmap(
            lambda th: arch_cnn.prior_grad(th) / jnp.float32(n_train_f)
            + raw_particle_data_grad_batch(arch_cnn, th, x_dbg_32, y_dbg_jnp, lq0_32, b_factor=b_factor)
        )(warm_bank0),
        dtype=np.float64,
    )

    grad_diff_64 = np.abs(grad_FB_64 - (g_kernel_64 / 8.0))
    grad_rel_err_64 = float(np.max(grad_diff_64) / max(float(np.max(np.abs(grad_FB_64))), 1e-12))

    D_np_64 = np.asarray(D_64, dtype=np.float64)
    dir_deriv_FB_64 = float(np.sum(grad_FB_64 * (-D_np_64[None, :] * g_kernel_64)))
    expected_dir_deriv_64 = float(-0.125 * np.sum(g_kernel_64 * (D_np_64[None, :] * g_kernel_64)))
    dir_deriv_rel_err_64 = float(
        abs(dir_deriv_FB_64 - expected_dir_deriv_64) / max(abs(expected_dir_deriv_64), 1e-12)
    )

    f32_vs_f64_grad_rel_diff = float(
        np.max(np.abs(g_kernel_32 - g_kernel_64)) / max(float(np.max(np.abs(g_kernel_64))), 1e-12)
    )
    dir_deriv_32 = float(-0.125 * np.sum(g_kernel_32 * (D_np_64[None, :] * g_kernel_32)))
    f32_vs_f64_dir_deriv_rel_diff = float(
        abs(dir_deriv_32 - expected_dir_deriv_64) / max(abs(expected_dir_deriv_64), 1e-12)
    )
    control2_passed = bool(grad_rel_err_64 < 1e-6 and dir_deriv_rel_err_64 < 1e-6 and dir_deriv_FB_64 < 0.0)
    print(
        f"    Control 2 (First particle drift): FP64 grad_rel_err={grad_rel_err_64:.2e}, "
        f"FP64 dir_deriv={dir_deriv_FB_64:.6e} (expected={expected_dir_deriv_64:.6e}, rel_err={dir_deriv_rel_err_64:.2e}), "
        f"FP32 vs FP64 grad_rel_diff={f32_vs_f64_grad_rel_diff:.2e} -> {'PASSED' if control2_passed else 'FAILED'}"
    )

    res = {
        "seed": seed,
        "pre_scaling_fixture_invariants": {
            "exact_initialization": init_exact,
            "tj_averaging_identity_max_abs_err": tj_identity_max_abs_err,
            "d_derivative_fd_max_abs_err_f64": fd_max_abs_err,
            "d_derivative_fd_rel_err_f64": fd_rel_err,
            "equal_weights_phi_bar_diff": equal_weights_bar_diff,
            "equal_weights_phi_corr_diff": equal_weights_corr_diff,
            "bz_causality_same_round_theta_diff": same_round_theta_diff,
            "bz_causality_same_round_vel_diff": same_round_vel_diff,
            "bz_causality_same_round_phi_diff": same_round_phi_diff,
            "bz_causality_next_round_theta_diff": next_round_theta_diff,
            "save_resume_theta_diff": resume_theta_diff,
            "save_resume_vel_diff": resume_vel_diff,
            "save_resume_phi_diff": resume_phi_diff,
            "persistent_model_bytes_8_live_8_vel_8_phi": int(3 * 8 * arch_cnn.dim * 4),
            "deployed_inference_forwards_per_example": 8,
            "all_invariants_passed": bool(
                init_exact
                and tj_identity_max_abs_err < 1e-14
                and fd_rel_err < 1e-6
                and equal_weights_bar_diff == 0.0
                and equal_weights_corr_diff == 0.0
                and same_round_theta_diff == 0.0
                and same_round_vel_diff == 0.0
                and same_round_phi_diff > 0.0
                and next_round_theta_diff > 0.0
                and resume_theta_diff == 0.0
                and resume_vel_diff == 0.0
                and resume_phi_diff == 0.0
            ),
        },
        "control1_eta0_noop_54rounds": {
            "rounds_run": 54,
            "theta_max_abs_diff": noop_theta_max_diff,
            "phi_max_abs_diff": noop_phi_max_diff,
            "vel_max_abs_diff": noop_vel_max_diff,
            "published_prob_max_diff_vs_fp32_warm": noop_prob_diff_vs_f32_warm,
            "nll_abs_diff_vs_fp32_warm": noop_nll_diff_vs_f32_warm,
            "published_prob_max_diff_vs_fp64_ref": noop_prob_diff_vs_f64_ref,
            "nll_abs_diff_vs_fp64_ref": noop_nll_diff_vs_f64_ref,
            "passed": control1_passed,
        },
        "control2_first_particle_drift": {
            "batch_size": 128,
            "fp64_grad_FB_vs_g_over_8_rel_err": grad_rel_err_64,
            "fp64_directional_derivative": dir_deriv_FB_64,
            "fp64_expected_minus_eighth_gDg": expected_dir_deriv_64,
            "fp64_directional_derivative_rel_err": dir_deriv_rel_err_64,
            "fp32_vs_fp64_grad_rel_diff": f32_vs_f64_grad_rel_diff,
            "fp32_vs_fp64_directional_derivative_rel_diff": f32_vs_f64_dir_deriv_rel_diff,
            "passed": control2_passed,
        },
        "wall_time_sec": time.perf_counter() - t0,
    }
    if not (
        res["pre_scaling_fixture_invariants"]["all_invariants_passed"]
        and control1_passed
        and control2_passed
    ):
        raise RuntimeError(f"Section 4 pre-scaling fixture or control failed: {json.dumps(res, indent=2)}")

    save_json_atomic(res, out_path)
    return res


# ============================================================================
# Section 5: Warm Initializer (D0), Continued DE (D1), and DE History (D2)
# ============================================================================

def prepare_or_load_warm_initializer_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    seed: int,
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    legacy_snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    force: bool = False,
) -> Dict[str, Any]:
    """Load or construct the 30-epoch cal_1024-selected Warm DE initializer for `seed` (§2).
    For seed 11, loads the existing warm_de_bank_seed11_cal1024.npz and verifies its SHA256.
    For fresh seeds, trains 30 epochs from sample_saved_cold_prior_bank and saves selected_members
    together with matched-state selected_velocities (never attaching epoch-30 momentum to an earlier epoch).
    """
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    if seed == 11 and (legacy_snapshots_dir / "warm_de_bank_seed11_cal1024.npz").exists() and not force:
        d = np.load(legacy_snapshots_dir / "warm_de_bank_seed11_cal1024.npz", allow_pickle=True)
        meta = load_json(legacy_snapshots_dir / "warm_de_bank_seed11_cal1024_meta.json")
        selected_members = jnp.asarray(d["selected_members"], dtype=jnp.float32)
        final_epoch_members = jnp.asarray(d["final_epoch_members"], dtype=jnp.float32)
        final_velocities = jnp.asarray(d["final_velocities"], dtype=jnp.float32)
        selected_epochs = [int(x) for x in d["selected_epochs"]]

        # Never attach final-epoch momentum to a member selected at an earlier epoch (§2):
        # For members selected at epoch 30, final_velocities[m] is their exact matched-state momentum;
        # for members selected at epoch < 30, explicitly reset velocity to zero.
        sel_vel_np = np.zeros_like(np.asarray(final_velocities, dtype=np.float32))
        momentum_rule_per_member = []
        for m in range(8):
            if selected_epochs[m] == 30:
                sel_vel_np[m] = np.asarray(final_velocities[m], dtype=np.float32)
                momentum_rule_per_member.append("matched_epoch30_velocity")
            else:
                sel_vel_np[m] = 0.0
                momentum_rule_per_member.append(f"explicit_zero_reset_selected_at_epoch{selected_epochs[m]}")
        selected_velocities = jnp.asarray(sel_vel_np, dtype=jnp.float32)

        return {
            "seed": seed,
            "selected_members": selected_members,
            "selected_velocities": selected_velocities,
            "final_epoch_members": final_epoch_members,
            "final_velocities": final_velocities,
            "selected_epochs": selected_epochs,
            "selected_members_sha256": array_sha256(selected_members),
            "momentum_rule_per_member": momentum_rule_per_member,
            "construction_wall_sec": float(meta["compute_accounting"]["wall_time_sec"]),
            "source_path": str(legacy_snapshots_dir / "warm_de_bank_seed11_cal1024.npz"),
        }

    save_path = snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz"
    meta_path = snapshots_dir / f"warm_de_bank_seed{seed}_cal1024_meta.json"
    if save_path.exists() and meta_path.exists() and not force:
        d = np.load(save_path, allow_pickle=True)
        meta = load_json(meta_path)
        return {
            "seed": seed,
            "selected_members": jnp.asarray(d["selected_members"], dtype=jnp.float32),
            "selected_velocities": jnp.asarray(d["selected_velocities"], dtype=jnp.float32),
            "final_epoch_members": jnp.asarray(d["final_epoch_members"], dtype=jnp.float32),
            "final_velocities": jnp.asarray(d["final_velocities"], dtype=jnp.float32),
            "selected_epochs": [int(x) for x in d["selected_epochs"]],
            "selected_members_sha256": str(meta["selected_members_sha256"]),
            "momentum_rule_per_member": meta["momentum_rule_per_member"],
            "construction_wall_sec": float(meta["construction_wall_sec"]),
            "source_path": str(save_path),
        }

    print(f"  [Warm DE Seed {seed}] Training 30-epoch Deep Ensemble with matched-state velocity tracking...")
    t0 = time.perf_counter()
    cold_bank, cold_hash = sample_saved_cold_prior_bank(
        arch, n_particles=8, seed=seed, save_path=snapshots_dir / f"cold_prior_bank_seed{seed}.npz"
    )
    n_train = splits.n_train
    batch_size = 128
    epochs = 30
    steps_per_epoch = n_train // batch_size
    total_steps = epochs * steps_per_epoch
    lr0 = 0.05
    lr_min = 0.0005
    lr_min_ratio = lr_min / lr0
    momentum = 0.9
    n_particles = 8

    from pro_efp.nn.methods import _de_member_loss

    @jax.jit
    def _step_all_members(th_bank, vel_bank, x_bank_b, y_bank_b, step_idx):
        cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_steps)))
        lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)

        def _one_member(th, vel, xb, yb):
            g = jax.grad(_de_member_loss, argnums=1)(arch, th, xb, yb, n_train, 0.0)
            vel_next = jnp.float32(momentum) * vel + g
            th_next = th - lr_t * vel_next
            return th_next, vel_next

        return jax.vmap(_one_member)(th_bank, vel_bank, x_bank_b, y_bank_b)

    thetas = jnp.array(cold_bank, copy=True, dtype=jnp.float32)
    velocities = jnp.zeros_like(thetas)
    # Warm-up compilation on 1 dummy step
    x0_np, y0_np = splits.train_source.get_batch_by_indices(np.arange(n_particles * batch_size, dtype=np.int64))
    x0_b = jnp.asarray(x0_np.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32)
    y0_b = jnp.asarray(y0_np.reshape((n_particles, batch_size)), dtype=jnp.int32)
    th_tmp, _ = _step_all_members(thetas, velocities, x0_b, y0_b, jnp.int32(0))
    jax.block_until_ready(th_tmp)

    t_train0 = time.perf_counter()
    best_thetas = np.asarray(thetas, dtype=np.float32).copy()
    best_velocities = np.zeros_like(best_thetas)
    best_cal_nlls = np.full((n_particles,), np.inf, dtype=np.float64)
    selected_epochs = np.zeros((n_particles,), dtype=np.int32)
    rngs = [np.random.default_rng(100_000 * int(seed) + 1_000 * int(m) + 7) for m in range(n_particles)]
    global_step = 0

    for epoch in range(1, epochs + 1):
        perms = np.stack(
            [
                rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64)
                for m in range(n_particles)
            ],
            axis=0,
        ).reshape(n_particles, steps_per_epoch, batch_size)

        for s_idx in range(steps_per_epoch):
            idx_step = perms[:, s_idx, :].reshape(-1)
            x_flat, y_flat = splits.train_source.get_batch_by_indices(idx_step)
            x_b = jnp.asarray(
                x_flat.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32
            )
            y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
            thetas, velocities = _step_all_members(thetas, velocities, x_b, y_b, jnp.int32(global_step))
            global_step += 1

        cal_ev = stream_evaluate_bank_raw_log_score(arch, thetas, splits.cal_1024_x, splits.cal_1024_y, chunk_size=512)
        mem_nlls = np.asarray(cal_ev["member_nlls"], dtype=np.float64)
        for m in range(n_particles):
            if mem_nlls[m] < best_cal_nlls[m]:
                best_cal_nlls[m] = float(mem_nlls[m])
                best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)
                best_velocities[m] = np.asarray(velocities[m], dtype=np.float32)
                selected_epochs[m] = int(epoch)

    jax.block_until_ready(thetas)
    wall_sec = time.perf_counter() - t_train0
    sel_hash = array_sha256(best_thetas)
    mom_rules = [f"matched_epoch{int(selected_epochs[m])}_velocity" for m in range(n_particles)]

    np.savez(
        save_path,
        selected_members=best_thetas,
        selected_velocities=best_velocities,
        final_epoch_members=np.asarray(thetas, dtype=np.float32),
        final_velocities=np.asarray(velocities, dtype=np.float32),
        selected_epochs=selected_epochs,
    )
    meta = {
        "seed": seed,
        "init_cold_sha256": cold_hash,
        "selected_members_sha256": sel_hash,
        "selected_epochs": selected_epochs.tolist(),
        "best_cal_nlls": best_cal_nlls.tolist(),
        "momentum_rule_per_member": mom_rules,
        "construction_wall_sec": wall_sec,
        "total_wall_with_compile_sec": time.perf_counter() - t0,
    }
    save_json_atomic(meta, meta_path)
    return {
        "seed": seed,
        "selected_members": jnp.asarray(best_thetas, dtype=jnp.float32),
        "selected_velocities": jnp.asarray(best_velocities, dtype=jnp.float32),
        "final_epoch_members": jnp.asarray(thetas, dtype=jnp.float32),
        "final_velocities": jnp.asarray(velocities, dtype=jnp.float32),
        "selected_epochs": selected_epochs.tolist(),
        "selected_members_sha256": sel_hash,
        "momentum_rule_per_member": mom_rules,
        "construction_wall_sec": wall_sec,
        "source_path": str(save_path),
    }


def run_d1_continuation_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    warm_info: Dict[str, Any],
    m0_cal: Dict[str, Any],
    m0_audit: Dict[str, Any],
    seed: int,
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
) -> Dict[str, Any]:
    """Run D1 (24-epoch ordinary DE continuation) starting from the shared warm_bank tensors
    with matched/reset momentum (§2, §5).
    Measures synchronized hardware time B_s (reporting compilation separately under the same convention).
    Candidate checkpoints on cal_1024:
      - standard_per_member_cal_selected
      - uniform_epoch_6
      - uniform_epoch_12
      - uniform_epoch_18
      - uniform_epoch_24
    Selects the bank with the lowest cal_1024 mixture NLL.
    Also records the historical Job 6 continuation (from final_epoch_members + final_velocities) on seed 11.
    """
    n_train = splits.n_train
    batch_size = 128
    epochs = 24
    steps_per_epoch = n_train // batch_size
    total_steps = epochs * steps_per_epoch
    lr0 = 0.005
    lr_min = 0.0005
    lr_min_ratio = lr_min / lr0
    momentum = 0.9
    n_particles = 8

    from pro_efp.nn.methods import _de_member_loss

    @jax.jit
    def _step_all_members(th_bank, vel_bank, x_bank_b, y_bank_b, step_idx):
        cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_steps)))
        lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)

        def _one_member(th, vel, xb, yb):
            g = jax.grad(_de_member_loss, argnums=1)(arch, th, xb, yb, n_train, 0.0)
            vel_next = jnp.float32(momentum) * vel + g
            th_next = th - lr_t * vel_next
            return th_next, vel_next

        return jax.vmap(_one_member)(th_bank, vel_bank, x_bank_b, y_bank_b)

    warm_bank = warm_info["selected_members"]
    warm_vels = warm_info["selected_velocities"]

    # Warm-up JIT compilation separately and record compile time
    t_comp0 = time.perf_counter()
    x0_np, y0_np = splits.train_source.get_batch_by_indices(np.arange(n_particles * batch_size, dtype=np.int64))
    x0_b = jnp.asarray(x0_np.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32)
    y0_b = jnp.asarray(y0_np.reshape((n_particles, batch_size)), dtype=jnp.int32)
    th_tmp, _ = _step_all_members(warm_bank, warm_vels, x0_b, y0_b, jnp.int32(0))
    jax.block_until_ready(th_tmp)
    _ = evaluate_bank_full_probs(arch, warm_bank, splits.cal_1024_x, splits.cal_1024_y)
    compile_sec = time.perf_counter() - t_comp0

    # Synchronized timing of the 24-epoch D1 continuation + checkpoint selection scoring
    t_d1_start = time.perf_counter()
    thetas = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
    velocities = jnp.array(warm_vels, copy=True, dtype=jnp.float32)

    best_thetas = np.asarray(warm_bank, dtype=np.float32).copy()
    best_cal_nlls = np.asarray(m0_cal["member_nlls"], dtype=np.float64).copy()
    selected_epochs = np.zeros((n_particles,), dtype=np.int32)

    rngs = [np.random.default_rng(100_000 * int(seed + 500) + 1_000 * int(m) + 7) for m in range(n_particles)]
    global_step = 0

    uniform_candidates: Dict[str, jnp.ndarray] = {}
    candidate_cal_evals: Dict[str, Dict[str, Any]] = {}
    candidate_elapsed_sec: Dict[str, float] = {}
    epoch_cal_history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        perms = np.stack(
            [
                rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64)
                for m in range(n_particles)
            ],
            axis=0,
        ).reshape(n_particles, steps_per_epoch, batch_size)

        for s_idx in range(steps_per_epoch):
            idx_step = perms[:, s_idx, :].reshape(-1)
            x_flat, y_flat = splits.train_source.get_batch_by_indices(idx_step)
            x_b = jnp.asarray(
                x_flat.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32
            )
            y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
            thetas, velocities = _step_all_members(thetas, velocities, x_b, y_b, jnp.int32(global_step))
            global_step += 1

        cal_ev = evaluate_bank_full_probs(arch, thetas, splits.cal_1024_x, splits.cal_1024_y)
        mem_nlls = np.asarray(cal_ev["member_nlls"], dtype=np.float64)
        for m in range(n_particles):
            if mem_nlls[m] < best_cal_nlls[m]:
                best_cal_nlls[m] = float(mem_nlls[m])
                best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)
                selected_epochs[m] = int(epoch)

        el_sec = time.perf_counter() - t_d1_start
        epoch_cal_history.append(
            {
                "epoch": int(epoch),
                "cal_mixture_nll": float(cal_ev["nll"]),
                "cal_mixture_acc": float(cal_ev["acc"]),
                "elapsed_sec": el_sec,
            }
        )
        if epoch in (6, 12, 18, 24):
            tag = f"uniform_epoch_{epoch}"
            uniform_candidates[tag] = jnp.array(thetas, copy=True, dtype=jnp.float32)
            candidate_cal_evals[tag] = cal_ev
            candidate_elapsed_sec[tag] = el_sec

    std_bank = jnp.asarray(best_thetas, dtype=jnp.float32)
    std_cal_ev = evaluate_bank_full_probs(arch, std_bank, splits.cal_1024_x, splits.cal_1024_y)
    jax.block_until_ready(std_bank)
    B_s_sec = time.perf_counter() - t_d1_start

    uniform_candidates["standard_per_member_cal_selected"] = std_bank
    candidate_cal_evals["standard_per_member_cal_selected"] = std_cal_ev
    candidate_elapsed_sec["standard_per_member_cal_selected"] = B_s_sec

    # Select the candidate bank with the lowest cal_1024 mixture NLL (§5)
    cand_order = [
        "standard_per_member_cal_selected",
        "uniform_epoch_6",
        "uniform_epoch_12",
        "uniform_epoch_18",
        "uniform_epoch_24",
    ]
    selected_tag = min(cand_order, key=lambda k: candidate_cal_evals[k]["nll"])
    selected_bank = uniform_candidates[selected_tag]
    selected_cal_ev = candidate_cal_evals[selected_tag]

    # Compute movement metrics on cal_1024 and audit_256 for epoch 6 (needed for §4b.2) and selected D1
    ep6_bank = uniform_candidates["uniform_epoch_6"]
    ep6_cal_ev = candidate_cal_evals["uniform_epoch_6"]
    ep6_audit_ev = evaluate_bank_full_probs(arch, ep6_bank, splits.audit_256_x, splits.audit_256_y)
    ep6_mov_cal = compute_movement_metrics_against_m0(ep6_cal_ev, m0_cal)
    ep6_mov_audit = compute_movement_metrics_against_m0(ep6_audit_ev, m0_audit)

    sel_audit_ev = evaluate_bank_full_probs(arch, selected_bank, splits.audit_256_x, splits.audit_256_y)
    sel_mov_cal = compute_movement_metrics_against_m0(selected_cal_ev, m0_cal)
    sel_mov_audit = compute_movement_metrics_against_m0(sel_audit_ev, m0_audit)

    ep24_bank = uniform_candidates["uniform_epoch_24"]
    ep24_cal_ev = candidate_cal_evals["uniform_epoch_24"]

    # Save D1 banks
    d1_save_path = snapshots_dir / f"d1_continuation_seed{seed}.npz"
    np.savez(
        d1_save_path,
        selected_bank=np.asarray(selected_bank, dtype=np.float32),
        standard_per_member_bank=np.asarray(std_bank, dtype=np.float32),
        uniform_epoch_6=np.asarray(ep6_bank, dtype=np.float32),
        uniform_epoch_12=np.asarray(uniform_candidates["uniform_epoch_12"], dtype=np.float32),
        uniform_epoch_18=np.asarray(uniform_candidates["uniform_epoch_18"], dtype=np.float32),
        uniform_epoch_24=np.asarray(ep24_bank, dtype=np.float32),
    )

    return {
        "seed": seed,
        "B_s_sec": B_s_sec,
        "compile_sec": compile_sec,
        "selected_tag": selected_tag,
        "selected_bank": selected_bank,
        "selected_bank_sha256": array_sha256(selected_bank),
        "all_candidate_banks": uniform_candidates,
        "standard_per_member_bank": std_bank,
        "uniform_epoch_24_bank": ep24_bank,
        "uniform_epoch_6_bank": ep6_bank,
        "selected_epochs_per_member": selected_epochs.tolist(),
        "candidates_cal_1024": {
            k: {
                "nll": candidate_cal_evals[k]["nll"],
                "acc": candidate_cal_evals[k]["acc"],
                "elapsed_sec": candidate_elapsed_sec[k],
            }
            for k in cand_order
        },
        "epoch6_movement_cal_1024": ep6_mov_cal,
        "epoch6_movement_audit_256": ep6_mov_audit,
        "selected_movement_cal_1024": sel_mov_cal,
        "selected_movement_audit_256": sel_mov_audit,
        "epoch_cal_history": epoch_cal_history,
        "compute_accounting": {
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "updates_per_particle": global_step,
            "total_optimizer_updates": global_step * n_particles,
            "examples_processed_particles": global_step * batch_size * n_particles,
            "live_backward_passes": global_step * n_particles,
            "selection_eval_forwards": (epochs + 1) * n_particles * splits.cal_1024_x.shape[0],
            "wall_time_sec": B_s_sec,
        },
        "checkpoint_path": str(d1_save_path),
    }


def run_d2_continuation_and_history_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    warm_info: Dict[str, Any],
    m0_cal: Dict[str, Any],
    m0_audit: Dict[str, Any],
    B_s_sec: float,
    seed: int,
    alpha: float = ALPHA_TWO_PASS,
    tag_suffix: str = "2pass_halflife",
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
) -> Dict[str, Any]:
    """Run D2 (continue DE and average its history under the same hardware time cap B_s) (§5).
    1. Runs a synchronized, score-blind throughput pilot (with rollback) to determine the number of
       DE optimizer updates that fit in B_s alongside 216 history updates (interpolation, projection,
       acceptance) and cal_1024 selection evaluations at fractions 1/8, 1/4, 1/2, 1 (rounds 27, 54, 108, 216).
    2. Maintains:
       - Per-lineage Projected DE History Bank phi^D2 (using the exact same interpolation, B_{z,fit}
         1-step SGD projection with lr=0.1, and B_{z,check} float64 acceptance rule as §4, without
         feeding phi^D2 back into DE gradients).
       - Per-member Uncorrected Weight EMA Bank theta_bar^EMA.
    3. Selects between Projected DE History and Uncorrected Weight EMA and across horizons
       r in {27, 54, 108, 216} strictly on cal_1024.
    """
    n_train = splits.n_train
    batch_size = 128
    epochs_sched = 24
    steps_per_epoch = n_train // batch_size
    total_sched_steps = epochs_sched * steps_per_epoch  # 10,296
    lr0 = 0.005
    lr_min = 0.0005
    lr_min_ratio = lr_min / lr0
    momentum = 0.9
    n_particles = 8
    n_history_rounds = 216

    from pro_efp.nn.methods import _de_member_loss

    @jax.jit
    def _step_all_members(th_bank, vel_bank, x_bank_b, y_bank_b, step_idx):
        cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_sched_steps)))
        lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)

        def _one_member(th, vel, xb, yb):
            g = jax.grad(_de_member_loss, argnums=1)(arch, th, xb, yb, n_train, 0.0)
            vel_next = jnp.float32(momentum) * vel + g
            th_next = th - lr_t * vel_next
            return th_next, vel_next

        return jax.vmap(_one_member)(th_bank, vel_bank, x_bank_b, y_bank_b)

    efp_kernels = build_per_lineage_efp_kernels(arch, n_train=n_train, c_d=2345.21, gamma=0.1)
    warm_bank = warm_info["selected_members"]
    warm_vels = warm_info["selected_velocities"]

    # Score-blind throughput pilot (with rollback) to measure DE step rate and history projection cost
    t_pilot0 = time.perf_counter()
    th_p = jnp.array(warm_bank, copy=True)
    vel_p = jnp.array(warm_vels, copy=True)
    phi_p = jnp.array(warm_bank, copy=True)
    ldr_p = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed + 900)
    idx_dummy = np.arange(n_particles * batch_size, dtype=np.int64)
    xf_d, yf_d = splits.train_source.get_batch_by_indices(idx_dummy)
    xb_d = jnp.asarray(xf_d.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32)
    yb_d = jnp.asarray(yf_d.reshape((n_particles, batch_size)), dtype=jnp.int32)

    # Warm-up JIT compilation
    th_p, vel_p = _step_all_members(th_p, vel_p, xb_d, yb_d, jnp.int32(0))
    xz1_np, yz1_np = ldr_p.sample_tracker_batch(512)
    xz2_np, yz2_np = ldr_p.sample_tracker_batch(512)
    pb_d, pc_d, _ = efp_kernels["propose_and_correct_lineage_bank"](
        phi_p, th_p, jnp.asarray(xz1_np, dtype=jnp.float32), jnp.asarray(yz1_np, dtype=jnp.int32), alpha
    )
    lpo_d, lpe_d, lpb_d, lpc_d = efp_kernels["evaluate_check_batch_log_probs"](
        phi_p, th_p, pb_d, pc_d, jnp.asarray(xz2_np, dtype=jnp.float32), jnp.asarray(yz2_np, dtype=jnp.int32)
    )
    jax.block_until_ready(lpc_d)

    # Measure 100 DE steps
    t_s0 = time.perf_counter()
    for s_i in range(100):
        th_p, vel_p = _step_all_members(th_p, vel_p, xb_d, yb_d, jnp.int32(s_i))
    jax.block_until_ready(th_p)
    sec_per_de_step = (time.perf_counter() - t_s0) / 100.0

    # Measure 20 history projection + acceptance updates
    t_h0 = time.perf_counter()
    for _ in range(20):
        xz1_np, yz1_np = ldr_p.sample_tracker_batch(512)
        xz2_np, yz2_np = ldr_p.sample_tracker_batch(512)
        pb_d, pc_d, _ = efp_kernels["propose_and_correct_lineage_bank"](
            phi_p, th_p, jnp.asarray(xz1_np, dtype=jnp.float32), jnp.asarray(yz1_np, dtype=jnp.int32), alpha
        )
        lpo_d, lpe_d, lpb_d, lpc_d = efp_kernels["evaluate_check_batch_log_probs"](
            phi_p, th_p, pb_d, pc_d, jnp.asarray(xz2_np, dtype=jnp.float32), jnp.asarray(yz2_np, dtype=jnp.int32)
        )
        phi_p, _ = accept_or_reject_lineage_correction_f64(
            phi_p, th_p, pb_d, pc_d, lpo_d, lpe_d, lpb_d, lpc_d, alpha=float(alpha)
        )
    jax.block_until_ready(phi_p)
    sec_per_hist_update = (time.perf_counter() - t_h0) / 20.0

    # Measure 1 cal_1024 evaluation
    t_c0 = time.perf_counter()
    _ = evaluate_bank_full_probs(arch, phi_p, splits.cal_1024_x, splits.cal_1024_y)
    sec_per_cal_eval = time.perf_counter() - t_c0
    pilot_overhead_sec = time.perf_counter() - t_pilot0

    # 216 history updates + 8 cal_1024 evaluations (2 outputs x 4 horizons: 27, 54, 108, 216)
    estimated_hist_and_sel_sec = (
        float(n_history_rounds) * sec_per_hist_update + 8.0 * sec_per_cal_eval
    )
    remaining_for_de_sec = max(0.05 * B_s_sec, (0.94 * B_s_sec) - estimated_hist_and_sel_sec)
    fitted_steps = int(min(total_sched_steps, max(n_history_rounds, math.floor(remaining_for_de_sec / max(sec_per_de_step, 1e-6)))))

    # Rollback to exact warm_bank and run D2
    t_d2_start = time.perf_counter()
    thetas = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
    velocities = jnp.array(warm_vels, copy=True, dtype=jnp.float32)
    phi_hist = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
    theta_ema = jnp.array(warm_bank, copy=True, dtype=jnp.float32)

    rngs = [np.random.default_rng(100_000 * int(seed + 500) + 1_000 * int(m) + 7) for m in range(n_particles)]
    ldr_d2 = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed + 700)

    # Map r = 1..216 to completed step indices floor(r * fitted_steps / 216)
    extraction_steps = [
        max(1, int(round(r * fitted_steps / float(n_history_rounds)))) for r in range(1, n_history_rounds + 1)
    ]
    step_to_r_list: Dict[int, List[int]] = {}
    for r_idx, st_idx in enumerate(extraction_steps, start=1):
        step_to_r_list.setdefault(st_idx, []).append(r_idx)

    horizon_candidates: Dict[str, jnp.ndarray] = {}
    horizon_cal_evals: Dict[str, Dict[str, Any]] = {}
    horizon_meta: Dict[str, Dict[str, Any]] = {}
    accepted_count = 0

    global_step = 0
    max_epochs_needed = math.ceil(float(fitted_steps) / float(steps_per_epoch))
    for epoch in range(1, max_epochs_needed + 1):
        perms = np.stack(
            [
                rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64)
                for m in range(n_particles)
            ],
            axis=0,
        ).reshape(n_particles, steps_per_epoch, batch_size)

        for s_idx in range(steps_per_epoch):
            if global_step >= fitted_steps:
                break
            idx_step = perms[:, s_idx, :].reshape(-1)
            x_flat, y_flat = splits.train_source.get_batch_by_indices(idx_step)
            x_b = jnp.asarray(
                x_flat.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32
            )
            y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
            thetas, velocities = _step_all_members(thetas, velocities, x_b, y_b, jnp.int32(global_step))
            global_step += 1

            if global_step in step_to_r_list:
                for r_now in step_to_r_list[global_step]:
                    # 1. Uncorrected per-member weight EMA update
                    theta_ema = theta_ema + jnp.float32(alpha) * (thetas - theta_ema)
                    # 2. Per-lineage interpolation, B_{z,fit} projection, and B_{z,check} acceptance
                    x_fit_np, y_fit_np = ldr_d2.sample_tracker_batch(512)
                    x_chk_np, y_chk_np = ldr_d2.sample_tracker_batch(512)
                    x_fit = jnp.asarray(x_fit_np, dtype=jnp.float32)
                    y_fit = jnp.asarray(y_fit_np, dtype=jnp.int32)
                    x_chk = jnp.asarray(x_chk_np, dtype=jnp.float32)
                    y_chk = jnp.asarray(y_chk_np, dtype=jnp.int32)

                    phi_bar, phi_corr, _ = efp_kernels["propose_and_correct_lineage_bank"](
                        phi_hist, thetas, x_fit, y_fit, alpha
                    )
                    lp_old, lp_end, lp_bar, lp_corr = efp_kernels["evaluate_check_batch_log_probs"](
                        phi_hist, thetas, phi_bar, phi_corr, x_chk, y_chk
                    )
                    phi_hist, acc_info = accept_or_reject_lineage_correction_f64(
                        phi_hist, thetas, phi_bar, phi_corr, lp_old, lp_end, lp_bar, lp_corr, alpha=float(alpha)
                    )
                    if acc_info["accepted_correction"]:
                        accepted_count += 1

                    if r_now in (27, 54, 108, 216):
                        ev_proj = evaluate_bank_full_probs(arch, phi_hist, splits.cal_1024_x, splits.cal_1024_y)
                        ev_ema = evaluate_bank_full_probs(arch, theta_ema, splits.cal_1024_x, splits.cal_1024_y)
                        el_now = time.perf_counter() - t_d2_start

                        k_proj = f"projected_history_r{r_now}"
                        k_ema = f"weight_ema_r{r_now}"
                        horizon_candidates[k_proj] = jnp.array(phi_hist, copy=True, dtype=jnp.float32)
                        horizon_candidates[k_ema] = jnp.array(theta_ema, copy=True, dtype=jnp.float32)
                        horizon_cal_evals[k_proj] = ev_proj
                        horizon_cal_evals[k_ema] = ev_ema
                        horizon_meta[k_proj] = {
                            "mode": "projected_history",
                            "round_r": r_now,
                            "fraction": r_now / 216.0,
                            "de_optimizer_step": global_step,
                            "cal_nll": ev_proj["nll"],
                            "cal_acc": ev_proj["acc"],
                            "elapsed_sec": el_now,
                        }
                        horizon_meta[k_ema] = {
                            "mode": "weight_ema",
                            "round_r": r_now,
                            "fraction": r_now / 216.0,
                            "de_optimizer_step": global_step,
                            "cal_nll": ev_ema["nll"],
                            "cal_acc": ev_ema["acc"],
                            "elapsed_sec": el_now,
                        }

    jax.block_until_ready(phi_hist)
    d2_wall_sec = time.perf_counter() - t_d2_start

    # Choose between projected_history and weight_ema and across horizons r in {27, 54, 108, 216} on cal_1024
    cand_keys = list(horizon_candidates.keys())
    selected_key = min(cand_keys, key=lambda k: horizon_cal_evals[k]["nll"])
    selected_bank = horizon_candidates[selected_key]
    selected_cal_ev = horizon_cal_evals[selected_key]
    sel_audit_ev = evaluate_bank_full_probs(arch, selected_bank, splits.audit_256_x, splits.audit_256_y)

    d2_save_path = snapshots_dir / f"d2_history_{tag_suffix}_seed{seed}.npz"
    np.savez(
        d2_save_path,
        selected_bank=np.asarray(selected_bank, dtype=np.float32),
        final_projected_history_bank=np.asarray(horizon_candidates["projected_history_r216"], dtype=np.float32),
        final_weight_ema_bank=np.asarray(horizon_candidates["weight_ema_r216"], dtype=np.float32),
    )

    return {
        "seed": seed,
        "alpha": float(alpha),
        "tag_suffix": tag_suffix,
        "B_s_budget_sec": B_s_sec,
        "d2_wall_sec": d2_wall_sec,
        "within_B_s_budget": bool(d2_wall_sec <= B_s_sec * 1.05),
        "throughput_pilot_overhead_sec": pilot_overhead_sec,
        "fitted_de_steps_per_member": fitted_steps,
        "equivalent_de_epochs": float(fitted_steps) / float(steps_per_epoch),
        "history_rounds": n_history_rounds,
        "projection_accepted_rounds": accepted_count,
        "selected_key": selected_key,
        "selected_meta": horizon_meta[selected_key],
        "selected_bank": selected_bank,
        "selected_bank_sha256": array_sha256(selected_bank),
        "all_horizon_banks": horizon_candidates,
        "candidates_cal_1024": horizon_meta,
        "selected_movement_cal_1024": compute_movement_metrics_against_m0(selected_cal_ev, m0_cal),
        "selected_movement_audit_256": compute_movement_metrics_against_m0(sel_audit_ev, m0_audit),
        "compute_accounting": {
            "de_steps_per_member": fitted_steps,
            "total_de_optimizer_updates": fitted_steps * n_particles,
            "examples_processed_particles": fitted_steps * batch_size * n_particles,
            "history_updates": n_history_rounds,
            "examples_processed_tracker_fit_and_check": n_history_rounds * 2 * 512,
            "tracker_backward_passes": n_history_rounds * n_particles,
            "wall_time_sec": d2_wall_sec,
        },
        "checkpoint_path": str(d2_save_path),
    }


# ============================================================================
# Section 4b & 6: 5-Rate Pilot Bracket on Seed 11, Finalists A & B, and Screen
# ============================================================================

def _run_coupled_efp_round_for_rate(
    efp_kernels: Dict[str, Any],
    theta_bank: jnp.ndarray,
    vel_bank: jnp.ndarray,
    phi_bank: jnp.ndarray,
    precond_diag: jnp.ndarray,
    x_step0: jnp.ndarray,
    y_step0: jnp.ndarray,
    nk_step0: jnp.ndarray,
    x_step1: jnp.ndarray,
    y_step1: jnp.ndarray,
    x_fit: jnp.ndarray,
    y_fit: jnp.ndarray,
    x_chk: jnp.ndarray,
    y_chk: jnp.ndarray,
    eta: float,
    alpha: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
    """Execute one outer round using pre-drawn coupled minibatches and coupled noise keys."""
    # Step 0 with frozen phi_bank
    lq_0 = efp_kernels["eval_deployed_log_q_on_particle_batches"](phi_bank, x_step0, y_step0)
    theta_1, vel_1, nk_after0, _ = efp_kernels["move_particles_once"](
        theta_bank, vel_bank, lq_0, precond_diag, x_step0, y_step0, nk_step0, eta
    )
    # Step 1 with same frozen phi_bank
    lq_1 = efp_kernels["eval_deployed_log_q_on_particle_batches"](phi_bank, x_step1, y_step1)
    theta_end, vel_end, nk_after1, _ = efp_kernels["move_particles_once"](
        theta_1, vel_1, lq_1, precond_diag, x_step1, y_step1, nk_after0, eta
    )
    # Per-lineage interpolation + 1-step SGD correction on B_{z,fit}
    phi_bar, phi_corr, fit_d_losses = efp_kernels["propose_and_correct_lineage_bank"](
        phi_bank, theta_end, x_fit, y_fit, alpha
    )
    # Independent check batch B_{z,check} in float64
    lp_old, lp_end, lp_bar, lp_corr = efp_kernels["evaluate_check_batch_log_probs"](
        phi_bank, theta_end, phi_bar, phi_corr, x_chk, y_chk
    )
    phi_next, accept_info = accept_or_reject_lineage_correction_f64(
        phi_bank, theta_end, phi_bar, phi_corr, lp_old, lp_end, lp_bar, lp_corr, alpha=float(alpha)
    )
    accept_info["fit_d_bar_mean"] = float(np.mean(np.asarray(fit_d_losses, dtype=np.float64)))
    return theta_end, vel_end, phi_next, nk_after1, accept_info


def _evaluate_efp_checkpoint_on_panel(
    arch: ArchitectureSpec,
    phi_bank: jnp.ndarray,
    theta_bank: jnp.ndarray,
    h_probs_2pass: np.ndarray,
    h_probs_1pass: np.ndarray,
    x_np: np.ndarray,
    y_np: np.ndarray,
    m0_ev: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute deployed q_t, live m_t^+, 2-pass exact history h_t, and 1-pass exact history h_t^(1)
    scores, movement metrics against m_0, and projection error vs h_t (§4a, §4b).
    """
    q_ev = evaluate_bank_full_probs(arch, phi_bank, x_np, y_np)
    m_ev = evaluate_bank_full_probs(arch, theta_bank, x_np, y_np)
    h2_ev = evaluate_probs_matrix(h_probs_2pass, y_np)
    h1_ev = evaluate_probs_matrix(h_probs_1pass, y_np)

    q_mov = compute_movement_metrics_against_m0(q_ev, m0_ev)
    m_mov = compute_movement_metrics_against_m0(m_ev, m0_ev)
    h2_mov = compute_movement_metrics_against_m0(h2_ev, m0_ev, q_eval_for_projection=q_ev)
    h1_mov = compute_movement_metrics_against_m0(h1_ev, m0_ev, q_eval_for_projection=q_ev)

    return {
        "deployed_q": q_mov,
        "live_m": m_mov,
        "exact_history_2pass_h": h2_mov,
        "exact_history_1pass_h1": h1_mov,
        "proj_nll_gap_q_minus_h": float(q_ev["nll"] - h2_ev["nll"]),
        "proj_tv_q_vs_h": float(h2_mov["proj_tv_q_vs_h"]),
    }


def run_seed11_pilot_and_selection(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    warm_info: Dict[str, Any],
    d1_res: Dict[str, Any],
    d2_res: Dict[str, Any],
    m0_audit: Dict[str, Any],
    m0_cal: Dict[str, Any],
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 4b (5-rate coupled pilot bracket for 54 rounds on seed 11, advancing Finalists A & B
    to rounds 108 and 216) and Section 6.1–6.3 (locking selection on cal_1024, then unblinding curve_1928
    and heldout_2048 for the cheap futility screen).
    """
    out_path = results_dir / f"seed{seed}_pilot_selection_and_screen.json"
    if out_path.exists() and not force:
        print(f"[Section 4b & 6] Loading cached seed-{seed} pilot & selection from {out_path}...")
        return load_json(out_path)

    print("\n=== [Section 4b] 5-Rate Coupled Pilot Bracket on Seed 11 (54 Rounds = 1 Pass) ===")
    n_train = splits.n_train
    n_particles = 8
    b_theta = 512
    b_z = 512
    precond_diag = build_prior_variance_preconditioner(arch)
    efp_kernels = build_per_lineage_efp_kernels(arch, n_train=n_train, c_d=2345.21, gamma=0.1)

    warm_bank = warm_info["selected_members"]
    alpha_2pass = ALPHA_TWO_PASS
    alpha_1pass = ALPHA_ONE_PASS

    # Warm-up JIT compilation before timing
    ldr_warm = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    nk_warm = jnp.asarray(jax.random.split(jax.random.PRNGKey(10_000 + seed), 8), dtype=jnp.uint32)
    th_w, v_w, ph_w, nk_w, _ = perform_per_lineage_outer_round(
        efp_kernels,
        warm_bank,
        jnp.zeros_like(warm_bank),
        warm_bank,
        precond_diag,
        ldr_warm,
        nk_warm,
        eta=PILOT_ETA_BRACKET[2],
        alpha=alpha_2pass,
        b_theta=b_theta,
        b_z=b_z,
    )
    jax.block_until_ready(ph_w)

    # Initialize coupled state for all 5 rates in PILOT_ETA_BRACKET
    rate_tags = [f"eta_{eta:.7f}".rstrip("0").rstrip(".") for eta in PILOT_ETA_BRACKET]
    branches: Dict[str, Dict[str, Any]] = {}
    for eta, rtag in zip(PILOT_ETA_BRACKET, rate_tags):
        branches[rtag] = {
            "eta": float(eta),
            "rate_tag": rtag,
            "theta": jnp.array(warm_bank, copy=True, dtype=jnp.float32),
            "vel": jnp.zeros_like(warm_bank, dtype=jnp.float32),
            "phi": jnp.array(warm_bank, copy=True, dtype=jnp.float32),
            "h_audit_2pass": m0_audit["probs_all"].copy(),
            "h_audit_1pass": m0_audit["probs_all"].copy(),
            "h_cal_2pass": m0_cal["probs_all"].copy(),
            "h_cal_1pass": m0_cal["probs_all"].copy(),
            "charged_wall_sec": 0.0,
            "accepted_rounds": 0,
            "check_log": [],
            "probe_r14_audit_256": None,
            "checkpoints": {},
            "saved_banks": {},
            "theta_history_np": [],
        }

    # Coupled batch loader and noise keys for the 54-round pilot
    coupled_loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    coupled_noise_keys = jnp.asarray(jax.random.split(jax.random.PRNGKey(10_000 + seed), 8), dtype=jnp.uint32)

    for round_idx in range(1, 55):
        t_draw0 = time.perf_counter()
        # Step 0 coupled batch
        x0_np, y0_np = coupled_loader.sample_particle_batches(b_theta)
        x0_jnp = jnp.asarray(x0_np, dtype=jnp.float32)
        y0_jnp = jnp.asarray(y0_np, dtype=jnp.int32)
        nk_round_in = coupled_noise_keys

        # Step 1 coupled batch
        x1_np, y1_np = coupled_loader.sample_particle_batches(b_theta)
        x1_jnp = jnp.asarray(x1_np, dtype=jnp.float32)
        y1_jnp = jnp.asarray(y1_np, dtype=jnp.int32)

        # Tracker fit and check batches
        xf_np, yf_np = coupled_loader.sample_tracker_batch(b_z)
        xc_np, yc_np = coupled_loader.sample_tracker_batch(b_z)
        xf_jnp = jnp.asarray(xf_np, dtype=jnp.float32)
        yf_jnp = jnp.asarray(yf_np, dtype=jnp.int32)
        xc_jnp = jnp.asarray(xc_np, dtype=jnp.float32)
        yc_jnp = jnp.asarray(yc_np, dtype=jnp.int32)
        jax.block_until_ready(xc_jnp)
        shared_draw_sec = time.perf_counter() - t_draw0

        nk_round_out = nk_round_in
        for rtag in rate_tags:
            br = branches[rtag]
            t_br0 = time.perf_counter()
            th_next, vel_next, phi_next, nk_round_out, acc_info = _run_coupled_efp_round_for_rate(
                efp_kernels=efp_kernels,
                theta_bank=br["theta"],
                vel_bank=br["vel"],
                phi_bank=br["phi"],
                precond_diag=precond_diag,
                x_step0=x0_jnp,
                y_step0=y0_jnp,
                nk_step0=nk_round_in,
                x_step1=x1_jnp,
                y_step1=y1_jnp,
                x_fit=xf_jnp,
                y_fit=yf_jnp,
                x_chk=xc_jnp,
                y_chk=yc_jnp,
                eta=br["eta"],
                alpha=alpha_2pass,
            )
            jax.block_until_ready(phi_next)
            br["charged_wall_sec"] += shared_draw_sec + (time.perf_counter() - t_br0)
            br["theta"] = th_next
            br["vel"] = vel_next
            br["phi"] = phi_next
            br["theta_history_np"].append(np.asarray(th_next, dtype=np.float32))
            if acc_info["accepted_correction"]:
                br["accepted_rounds"] += 1
            br["check_log"].append({"round": round_idx, **acc_info})
        coupled_noise_keys = nk_round_out

        for rtag in rate_tags:
            br = branches[rtag]
            th_next = br["theta"]
            phi_next = br["phi"]
            vel_next = br["vel"]

            # Update diagnostic streaming exact probability-space histories on audit_256 and cal_1024
            # (Not charged to deployment runtime since deployed algorithm only maintains phi_bank)
            m_audit = evaluate_bank_full_probs(arch, th_next, splits.audit_256_x, splits.audit_256_y)
            m_cal = evaluate_bank_full_probs(arch, th_next, splits.cal_1024_x, splits.cal_1024_y)
            br["h_audit_2pass"] = (1.0 - alpha_2pass) * br["h_audit_2pass"] + alpha_2pass * m_audit["probs_all"]
            br["h_audit_1pass"] = (1.0 - alpha_1pass) * br["h_audit_1pass"] + alpha_1pass * m_audit["probs_all"]
            br["h_cal_2pass"] = (1.0 - alpha_2pass) * br["h_cal_2pass"] + alpha_2pass * m_cal["probs_all"]
            br["h_cal_1pass"] = (1.0 - alpha_1pass) * br["h_cal_1pass"] + alpha_1pass * m_cal["probs_all"]

            if round_idx == 14:
                br["probe_r14_audit_256"] = _evaluate_efp_checkpoint_on_panel(
                    arch,
                    phi_next,
                    th_next,
                    br["h_audit_2pass"],
                    br["h_audit_1pass"],
                    splits.audit_256_x,
                    splits.audit_256_y,
                    m0_audit,
                )

            if round_idx in (27, 54):
                # Charge the cal_1024 selection evaluation of deployed phi_bank to charged_wall_sec
                t_sel0 = time.perf_counter()
                cal_panel = _evaluate_efp_checkpoint_on_panel(
                    arch,
                    phi_next,
                    th_next,
                    br["h_cal_2pass"],
                    br["h_cal_1pass"],
                    splits.cal_1024_x,
                    splits.cal_1024_y,
                    m0_cal,
                )
                # Only charge the deployed 8-network forward pass on cal_1024 (~sec_per_cal_eval)
                br["charged_wall_sec"] += (time.perf_counter() - t_sel0) * 0.5
                audit_panel = _evaluate_efp_checkpoint_on_panel(
                    arch,
                    phi_next,
                    th_next,
                    br["h_audit_2pass"],
                    br["h_audit_1pass"],
                    splits.audit_256_x,
                    splits.audit_256_y,
                    m0_audit,
                )
                br["checkpoints"][f"r{round_idx}"] = {
                    "round": round_idx,
                    "pass_fraction": round_idx / 54.0,
                    "charged_wall_sec": br["charged_wall_sec"],
                    "accepted_rounds_so_far": br["accepted_rounds"],
                    "cal_1024": cal_panel,
                    "audit_256": audit_panel,
                }
                br["saved_banks"][f"r{round_idx}"] = {
                    "phi": jnp.array(phi_next, copy=True, dtype=jnp.float32),
                    "theta": jnp.array(th_next, copy=True, dtype=jnp.float32),
                    "vel": jnp.array(vel_next, copy=True, dtype=jnp.float32),
                }

    # Save the coupled loader & noise_keys state at round 54 so Finalists A & B can resume cleanly
    round54_loader_state = coupled_loader.get_state()
    round54_noise_keys = jnp.array(coupled_noise_keys, copy=True, dtype=jnp.uint32)

    for rtag in rate_tags:
        br = branches[rtag]
        r27_q = br["checkpoints"]["r27"]["cal_1024"]["deployed_q"]
        r54_q = br["checkpoints"]["r54"]["cal_1024"]["deployed_q"]
        r54_m = br["checkpoints"]["r54"]["cal_1024"]["live_m"]
        r54_h = br["checkpoints"]["r54"]["cal_1024"]["exact_history_2pass_h"]
        print(
            f"  [{rtag}] r27 q_cal={r27_q['nll']:.6f}, r54 q_cal={r54_q['nll']:.6f}, "
            f"r54 h_cal={r54_h['nll']:.6f}, r54 live_m_cal={r54_m['nll']:.6f}, "
            f"live(G+H)={r54_m['G_plus_H']:.6f}, proj_gap={br['checkpoints']['r54']['cal_1024']['proj_nll_gap_q_minus_h']:+.6f}, "
            f"accepted={br['accepted_rounds']}/54, time={br['charged_wall_sec']:.2f}s"
        )

    # 4b.1 Select Finalist A: rate with lowest deployed cal_1024 NLL at round 27 or 54
    best_a_tuple = min(
        [(rtag, r_k, branches[rtag]["checkpoints"][r_k]["cal_1024"]["deployed_q"]["nll"]) for rtag in rate_tags for r_k in ("r27", "r54")],
        key=lambda x: x[2],
    )
    finalist_a_rtag = best_a_tuple[0]
    finalist_a_eta = branches[finalist_a_rtag]["eta"]

    # 4b.3 Check conditional faster-half-life rule on cal_1024 at rounds 27 and 54
    m0_cal_nll = float(m0_cal["nll"])
    faster_halflife_candidates = []
    for rtag in rate_tags:
        for r_k in ("r27", "r54"):
            cp_cal = branches[rtag]["checkpoints"][r_k]["cal_1024"]
            l_h1 = cp_cal["exact_history_1pass_h1"]["nll"]
            l_h2 = cp_cal["exact_history_2pass_h"]["nll"]
            l_live = cp_cal["live_m"]["nll"]
            proj_gap_abs = abs(cp_cal["proj_nll_gap_q_minus_h"])
            if (l_h1 <= l_h2 - 0.0005) and (l_live < m0_cal_nll) and (proj_gap_abs <= 0.0005):
                faster_halflife_candidates.append((rtag, r_k, l_h1))

    faster_halflife_triggered = len(faster_halflife_candidates) > 0
    d1_ep6_gh_cal = float(d1_res["epoch6_movement_cal_1024"]["G_plus_H"])
    min_live_gh_threshold = 0.25 * d1_ep6_gh_cal

    if faster_halflife_triggered:
        best_fast = min(faster_halflife_candidates, key=lambda x: x[2])
        finalist_b_rtag = best_fast[0]
        finalist_b_eta = branches[finalist_b_rtag]["eta"]
        finalist_b_alpha = alpha_1pass
        finalist_b_rule = f"faster_1pass_halflife_triggered_at_{best_fast[0]}_{best_fast[1]}"
    else:
        # 4b.2 Second step size under the same two-pass half-life:
        # Among remaining rates (rtag != finalist_a_rtag) with live G+H >= 0.25 * (G+H)_{D1,ep6} on cal_1024 at r54,
        # choose the rate with the lowest exact-history NLL L_cal(h_54).
        rem_tags = [rt for rt in rate_tags if rt != finalist_a_rtag]
        eligible_rem = [
            rt
            for rt in rem_tags
            if branches[rt]["checkpoints"]["r54"]["cal_1024"]["live_m"]["G_plus_H"] >= min_live_gh_threshold
        ]
        if len(eligible_rem) > 0:
            finalist_b_rtag = min(
                eligible_rem,
                key=lambda rt: branches[rt]["checkpoints"]["r54"]["cal_1024"]["exact_history_2pass_h"]["nll"],
            )
            finalist_b_rule = "second_rate_lowest_h54_among_movement_eligible"
        else:
            finalist_b_rtag = min(
                rem_tags,
                key=lambda rt: branches[rt]["checkpoints"]["r54"]["cal_1024"]["exact_history_2pass_h"]["nll"],
            )
            finalist_b_rule = "second_rate_lowest_h54_fallback_below_movement_threshold"
        finalist_b_eta = branches[finalist_b_rtag]["eta"]
        finalist_b_alpha = alpha_2pass

    print(
        f"  [Finalists Selected] Finalist A: {finalist_a_rtag} (eta={finalist_a_eta}, alpha=2pass); "
        f"Finalist B: {finalist_b_rtag} (eta={finalist_b_eta}, rule={finalist_b_rule})"
    )

    # Helper to continue a branch from round 54 to 216 (or run 0..216 if faster_halflife_triggered for B)
    def _complete_finalist_to_216(
        rtag: str,
        eta_val: float,
        alpha_val: float,
        rerun_from_zero: bool,
    ) -> Dict[str, Any]:
        if not rerun_from_zero:
            br = branches[rtag]
            th_cur = jnp.array(br["theta"], copy=True, dtype=jnp.float32)
            vel_cur = jnp.array(br["vel"], copy=True, dtype=jnp.float32)
            phi_cur = jnp.array(br["phi"], copy=True, dtype=jnp.float32)
            h_aud_2 = br["h_audit_2pass"].copy()
            h_aud_1 = br["h_audit_1pass"].copy()
            h_cal_2 = br["h_cal_2pass"].copy()
            h_cal_1 = br["h_cal_1pass"].copy()
            wall_cur = float(br["charged_wall_sec"])
            acc_cur = int(br["accepted_rounds"])
            chk_log = list(br["check_log"])
            cps = dict(br["checkpoints"])
            s_banks = dict(br["saved_banks"])
            th_hist = list(br["theta_history_np"])

            ldr_cont = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
            ldr_cont.set_state(
                round54_loader_state["particle_data_keys"],
                round54_loader_state["particle_positions"],
                round54_loader_state["tracker_data_key"],
                round54_loader_state["tracker_position"],
            )
            nk_cont = jnp.array(round54_noise_keys, copy=True, dtype=jnp.uint32)
            start_round = 55
        else:
            th_cur = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
            vel_cur = jnp.zeros_like(warm_bank, dtype=jnp.float32)
            phi_cur = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
            h_aud_2 = m0_audit["probs_all"].copy()
            h_aud_1 = m0_audit["probs_all"].copy()
            h_cal_2 = m0_cal["probs_all"].copy()
            h_cal_1 = m0_cal["probs_all"].copy()
            wall_cur = 0.0
            acc_cur = 0
            chk_log = []
            cps = {}
            s_banks = {}
            th_hist = []
            ldr_cont = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
            nk_cont = jnp.asarray(jax.random.split(jax.random.PRNGKey(10_000 + seed), 8), dtype=jnp.uint32)
            start_round = 1

        for r_idx in range(start_round, 217):
            t_r0 = time.perf_counter()
            th_cur, vel_cur, phi_cur, nk_cont, acc_info = perform_per_lineage_outer_round(
                efp_kernels,
                th_cur,
                vel_cur,
                phi_cur,
                precond_diag,
                ldr_cont,
                nk_cont,
                eta=eta_val,
                alpha=alpha_val,
                b_theta=b_theta,
                b_z=b_z,
            )
            jax.block_until_ready(phi_cur)
            wall_cur += time.perf_counter() - t_r0
            th_hist.append(np.asarray(th_cur, dtype=np.float32))
            if acc_info["accepted_correction"]:
                acc_cur += 1
            chk_log.append({"round": r_idx, **acc_info})

            m_aud = evaluate_bank_full_probs(arch, th_cur, splits.audit_256_x, splits.audit_256_y)
            m_cal = evaluate_bank_full_probs(arch, th_cur, splits.cal_1024_x, splits.cal_1024_y)
            h_aud_2 = (1.0 - alpha_2pass) * h_aud_2 + alpha_2pass * m_aud["probs_all"]
            h_aud_1 = (1.0 - alpha_1pass) * h_aud_1 + alpha_1pass * m_aud["probs_all"]
            h_cal_2 = (1.0 - alpha_2pass) * h_cal_2 + alpha_2pass * m_cal["probs_all"]
            h_cal_1 = (1.0 - alpha_1pass) * h_cal_1 + alpha_1pass * m_cal["probs_all"]

            if r_idx in (27, 54, 108, 216):
                t_s0 = time.perf_counter()
                cal_p = _evaluate_efp_checkpoint_on_panel(
                    arch, phi_cur, th_cur, h_cal_2, h_cal_1, splits.cal_1024_x, splits.cal_1024_y, m0_cal
                )
                wall_cur += (time.perf_counter() - t_s0) * 0.5
                aud_p = _evaluate_efp_checkpoint_on_panel(
                    arch, phi_cur, th_cur, h_aud_2, h_aud_1, splits.audit_256_x, splits.audit_256_y, m0_audit
                )
                cps[f"r{r_idx}"] = {
                    "round": r_idx,
                    "pass_fraction": r_idx / 54.0,
                    "charged_wall_sec": wall_cur,
                    "accepted_rounds_so_far": acc_cur,
                    "cal_1024": cal_p,
                    "audit_256": aud_p,
                }
                s_banks[f"r{r_idx}"] = {
                    "phi": jnp.array(phi_cur, copy=True, dtype=jnp.float32),
                    "theta": jnp.array(th_cur, copy=True, dtype=jnp.float32),
                    "vel": jnp.array(vel_cur, copy=True, dtype=jnp.float32),
                }

        return {
            "rate_tag": rtag,
            "eta": float(eta_val),
            "alpha": float(alpha_val),
            "total_charged_wall_sec": wall_cur,
            "total_accepted_rounds": acc_cur,
            "checkpoints": cps,
            "saved_banks": s_banks,
            "theta_history_np": th_hist,
            "check_log": chk_log,
        }

    print(f"  [Continuing Finalist A ({finalist_a_rtag})] Rounds 55..216...")
    fin_a_full = _complete_finalist_to_216(
        finalist_a_rtag, finalist_a_eta, alpha_2pass, rerun_from_zero=False
    )
    print(f"  [Continuing Finalist B ({finalist_b_rtag})] Rounds {'1..216' if faster_halflife_triggered else '55..216'}...")
    fin_b_full = _complete_finalist_to_216(
        finalist_b_rtag, finalist_b_eta, finalist_b_alpha, rerun_from_zero=faster_halflife_triggered
    )

    for label, fin in [("Finalist A", fin_a_full), ("Finalist B", fin_b_full)]:
        for r_k in ("r27", "r54", "r108", "r216"):
            cp = fin["checkpoints"][r_k]
            print(
                f"    {label} ({fin['rate_tag']}) {r_k}: q_cal={cp['cal_1024']['deployed_q']['nll']:.6f}, "
                f"h_cal={cp['cal_1024']['exact_history_2pass_h']['nll']:.6f}, "
                f"live_cal={cp['cal_1024']['live_m']['nll']:.6f}, "
                f"proj_gap={cp['cal_1024']['proj_nll_gap_q_minus_h']:+.6f}, "
                f"time={cp['charged_wall_sec']:.2f}s"
            )

    # Save Finalist A and B checkpoint banks to disk
    for fin_label, fin_d in [("finalist_A", fin_a_full), ("finalist_B", fin_b_full)]:
        np.savez(
            snapshots_dir / f"efp_{fin_label}_{fin_d['rate_tag']}_seed{seed}.npz",
            phi_r27=np.asarray(fin_d["saved_banks"]["r27"]["phi"], dtype=np.float32),
            theta_r27=np.asarray(fin_d["saved_banks"]["r27"]["theta"], dtype=np.float32),
            phi_r54=np.asarray(fin_d["saved_banks"]["r54"]["phi"], dtype=np.float32),
            theta_r54=np.asarray(fin_d["saved_banks"]["r54"]["theta"], dtype=np.float32),
            phi_r108=np.asarray(fin_d["saved_banks"]["r108"]["phi"], dtype=np.float32),
            theta_r108=np.asarray(fin_d["saved_banks"]["r108"]["theta"], dtype=np.float32),
            phi_r216=np.asarray(fin_d["saved_banks"]["r216"]["phi"], dtype=np.float32),
            theta_r216=np.asarray(fin_d["saved_banks"]["r216"]["theta"], dtype=np.float32),
        )

    # Section 5 & 6.1: Select the single best EFP checkpoint on cal_1024 within hardware time budget B_11
    B_11_sec = float(d1_res["B_s_sec"])
    all_finalist_candidates = []
    for fin_id, fin_d in [("Finalist_A", fin_a_full), ("Finalist_B", fin_b_full)]:
        for r_num in (27, 54, 108, 216):
            r_k = f"r{r_num}"
            cp = fin_d["checkpoints"][r_k]
            w_sec = float(cp["charged_wall_sec"])
            all_finalist_candidates.append(
                {
                    "finalist_id": fin_id,
                    "rate_tag": fin_d["rate_tag"],
                    "eta": fin_d["eta"],
                    "alpha": fin_d["alpha"],
                    "round_r": r_num,
                    "round_key": r_k,
                    "charged_wall_sec": w_sec,
                    "within_B_11": bool(w_sec <= B_11_sec),
                    "cal_1024_deployed_q_nll": float(cp["cal_1024"]["deployed_q"]["nll"]),
                    "cal_1024_deployed_q_acc": float(cp["cal_1024"]["deployed_q"]["acc"]),
                    "cal_1024_exact_h_nll": float(cp["cal_1024"]["exact_history_2pass_h"]["nll"]),
                    "cal_1024_live_m_nll": float(cp["cal_1024"]["live_m"]["nll"]),
                }
            )

    eligible_time_cands = [c for c in all_finalist_candidates if c["within_B_11"]]
    if len(eligible_time_cands) == 0:
        # Fallback if hardware jitter made r27 exceed B_11
        eligible_time_cands = all_finalist_candidates

    locked_efp_choice = min(eligible_time_cands, key=lambda c: c["cal_1024_deployed_q_nll"])
    # Also record the unconstrained best across all 216 rounds in case r216 exceeded B_11
    unconstrained_best_efp = min(all_finalist_candidates, key=lambda c: c["cal_1024_deployed_q_nll"])

    locked_fin_d = fin_a_full if locked_efp_choice["finalist_id"] == "Finalist_A" else fin_b_full
    locked_phi_bank = locked_fin_d["saved_banks"][locked_efp_choice["round_key"]]["phi"]
    locked_theta_bank = locked_fin_d["saved_banks"][locked_efp_choice["round_key"]]["theta"]

    # Per §5: Only if the faster half-life rule is triggered, run the same faster constant alpha' for D2
    # so the comparison stays matched.
    if faster_halflife_triggered:
        print("  [Section 5 Matched D2] Faster half-life triggered; running D2 with alpha' (1-pass half-life)...")
        d2_fast = run_d2_continuation_and_history_for_seed(
            arch=arch,
            splits=splits,
            warm_info=warm_info,
            m0_cal=m0_cal,
            m0_audit=m0_audit,
            B_s_sec=B_11_sec,
            seed=seed,
            alpha=alpha_1pass,
            tag_suffix="1pass_halflife",
            snapshots_dir=snapshots_dir,
        )
        if d2_fast["selected_meta"]["cal_nll"] < d2_res["selected_meta"]["cal_nll"]:
            d2_res = d2_fast

    print(
        f"\n=== [Section 6.1] Locked Selection on cal_1024 (B_11 = {B_11_sec:.2f}s) ===\n"
        f"  D0 (Warm Init): cal_1024 NLL = {m0_cal['nll']:.6f}\n"
        f"  D1 (Continued DE): selected '{d1_res['selected_tag']}', cal_1024 NLL = "
        f"{d1_res['candidates_cal_1024'][d1_res['selected_tag']]['nll']:.6f}\n"
        f"  D2 (DE History): selected '{d2_res['selected_key']}', cal_1024 NLL = "
        f"{d2_res['selected_meta']['cal_nll']:.6f}\n"
        f"  EFP (Locked within B_11): {locked_efp_choice['finalist_id']} ({locked_efp_choice['rate_tag']}, "
        f"{locked_efp_choice['round_key']}), cal_1024 NLL = {locked_efp_choice['cal_1024_deployed_q_nll']:.6f} "
        f"(time = {locked_efp_choice['charged_wall_sec']:.2f}s)"
    )

    # ========================================================================
    # Section 6.2 & 6.3: Unblind curve_1928 and heldout_2048 for Seed 11
    # ========================================================================
    print("\n=== [Section 6.2 & 6.3] Unblinding Seed-11 Development Splits (curve_1928 & heldout_2048) ===")
    m0_curve = evaluate_bank_full_probs(arch, warm_bank, splits.curve_1928_x, splits.curve_1928_y)
    m0_held = evaluate_bank_full_probs(arch, warm_bank, splits.heldout_2048_x, splits.heldout_2048_y)

    def _score_bank_on_dev_panels(bank_in: jnp.ndarray, include_per_example: bool = False) -> Dict[str, Any]:
        ev_cal = evaluate_bank_full_probs(arch, bank_in, splits.cal_1024_x, splits.cal_1024_y)
        ev_curve = evaluate_bank_full_probs(arch, bank_in, splits.curve_1928_x, splits.curve_1928_y)
        ev_held = evaluate_bank_full_probs(arch, bank_in, splits.heldout_2048_x, splits.heldout_2048_y)
        n_curve = splits.curve_1928_x.shape[0]
        n_held = splits.heldout_2048_x.shape[0]
        pooled_nll = float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / float(n_curve + n_held))
        pooled_acc = float((n_curve * ev_curve["acc"] + n_held * ev_held["acc"]) / float(n_curve + n_held))
        out_d = {
            "cal_1024": compute_movement_metrics_against_m0(ev_cal, m0_cal),
            "curve_1928": compute_movement_metrics_against_m0(ev_curve, m0_curve),
            "heldout_2048": compute_movement_metrics_against_m0(ev_held, m0_held),
            "pooled_curve_plus_heldout": {
                "nll": pooled_nll,
                "acc": pooled_acc,
                "delta_nll_vs_m0": float(
                    pooled_nll - ((n_curve * m0_curve["nll"] + n_held * m0_held["nll"]) / float(n_curve + n_held))
                ),
            },
        }
        if include_per_example:
            out_d["per_example_nll"] = {
                "cal_1024": (-ev_cal["log_probs_true"]).astype(np.float64),
                "curve_1928": (-ev_curve["log_probs_true"]).astype(np.float64),
                "heldout_2048": (-ev_held["log_probs_true"]).astype(np.float64),
            }
        return out_d

    d0_dev = _score_bank_on_dev_panels(warm_bank, include_per_example=True)
    d1_dev = _score_bank_on_dev_panels(d1_res["selected_bank"], include_per_example=True)
    d1_std_dev = _score_bank_on_dev_panels(d1_res["standard_per_member_bank"])
    d1_ep24_dev = _score_bank_on_dev_panels(d1_res["uniform_epoch_24_bank"])
    d1_ep6_dev = _score_bank_on_dev_panels(d1_res["uniform_epoch_6_bank"])
    d2_dev = _score_bank_on_dev_panels(d2_res["selected_bank"], include_per_example=True)
    efp_locked_dev = _score_bank_on_dev_panels(locked_phi_bank, include_per_example=True)
    efp_locked_live_dev = _score_bank_on_dev_panels(locked_theta_bank)

    d1_all_candidates_dev = {}
    for k_cand, b_cand in d1_res["all_candidate_banks"].items():
        d1_all_candidates_dev[k_cand] = {
            "elapsed_sec": d1_res["candidates_cal_1024"][k_cand]["elapsed_sec"],
            **_score_bank_on_dev_panels(b_cand),
        }

    d2_all_horizons_dev = {}
    for k_cand, b_cand in d2_res["all_horizon_banks"].items():
        d2_all_horizons_dev[k_cand] = {
            **d2_res["candidates_cal_1024"][k_cand],
            "dev_scores": _score_bank_on_dev_panels(b_cand),
        }

    # Also score Finalists A and B at all 4 horizons (r27, r54, r108, r216) on curve_1928 and heldout_2048
    # AND compute exact probability-space history h_t on curve_1928 and heldout_2048 for Finalists A & B
    # from their saved theta_history_np endpoints so we can report the exact projection error L(q) - L(h)
    # on all development splits in Section 8!
    def _unblind_finalist_horizons(fin_d: Dict[str, Any]) -> Dict[str, Any]:
        h_curve_r = m0_curve["probs_all"].copy()
        h_held_r = m0_held["probs_all"].copy()
        al_val = float(fin_d["alpha"])

        out_horizons = {}
        for r_idx in range(1, 217):
            th_r = jnp.asarray(fin_d["theta_history_np"][r_idx - 1], dtype=jnp.float32)
            ev_m_curve = evaluate_bank_full_probs(arch, th_r, splits.curve_1928_x, splits.curve_1928_y)
            ev_m_held = evaluate_bank_full_probs(arch, th_r, splits.heldout_2048_x, splits.heldout_2048_y)
            h_curve_r = (1.0 - al_val) * h_curve_r + al_val * ev_m_curve["probs_all"]
            h_held_r = (1.0 - al_val) * h_held_r + al_val * ev_m_held["probs_all"]

            if r_idx in (27, 54, 108, 216):
                r_k = f"r{r_idx}"
                q_bank_saved = fin_d["saved_banks"][r_k]["phi"]
                m_bank_saved = fin_d["saved_banks"][r_k]["theta"]
                q_dev = _score_bank_on_dev_panels(q_bank_saved)
                m_dev = _score_bank_on_dev_panels(m_bank_saved)

                ev_q_curve = evaluate_bank_full_probs(arch, q_bank_saved, splits.curve_1928_x, splits.curve_1928_y)
                ev_q_held = evaluate_bank_full_probs(arch, q_bank_saved, splits.heldout_2048_x, splits.heldout_2048_y)
                ev_h_curve = evaluate_probs_matrix(h_curve_r, splits.curve_1928_y)
                ev_h_held = evaluate_probs_matrix(h_held_r, splits.heldout_2048_y)

                h_curve_mov = compute_movement_metrics_against_m0(
                    ev_h_curve, m0_curve, q_eval_for_projection=ev_q_curve
                )
                h_held_mov = compute_movement_metrics_against_m0(
                    ev_h_held, m0_held, q_eval_for_projection=ev_q_held
                )
                n_c = splits.curve_1928_x.shape[0]
                n_h = splits.heldout_2048_x.shape[0]
                h_pool_nll = float((n_c * ev_h_curve["nll"] + n_h * ev_h_held["nll"]) / float(n_c + n_h))

                out_horizons[r_k] = {
                    "round": r_idx,
                    "charged_wall_sec": fin_d["checkpoints"][r_k]["charged_wall_sec"],
                    "deployed_q": {
                        "cal_1024": q_dev["cal_1024"],
                        "curve_1928": q_dev["curve_1928"],
                        "heldout_2048": q_dev["heldout_2048"],
                        "pooled_curve_plus_heldout": q_dev["pooled_curve_plus_heldout"],
                    },
                    "live_m": {
                        "cal_1024": m_dev["cal_1024"],
                        "curve_1928": m_dev["curve_1928"],
                        "heldout_2048": m_dev["heldout_2048"],
                        "pooled_curve_plus_heldout": m_dev["pooled_curve_plus_heldout"],
                    },
                    "exact_history_h": {
                        "cal_1024": fin_d["checkpoints"][r_k]["cal_1024"]["exact_history_2pass_h"],
                        "curve_1928": h_curve_mov,
                        "heldout_2048": h_held_mov,
                        "pooled_nll": h_pool_nll,
                    },
                }
        return out_horizons

    print("  [Unblinding Finalists A & B across horizons r in {27, 54, 108, 216} on curve_1928 & heldout_2048]...")
    fin_a_dev_horizons = _unblind_finalist_horizons(fin_a_full)
    fin_b_dev_horizons = _unblind_finalist_horizons(fin_b_full)

    # Save per-example loss arrays on cal_1024, curve_1928, and heldout_2048 (§7)
    per_example_path = results_dir / f"per_example_nll_seed{seed}_dev.npz"
    np.savez(
        per_example_path,
        d0_cal=d0_dev["per_example_nll"]["cal_1024"],
        d0_curve=d0_dev["per_example_nll"]["curve_1928"],
        d0_heldout=d0_dev["per_example_nll"]["heldout_2048"],
        d1_cal=d1_dev["per_example_nll"]["cal_1024"],
        d1_curve=d1_dev["per_example_nll"]["curve_1928"],
        d1_heldout=d1_dev["per_example_nll"]["heldout_2048"],
        d2_cal=d2_dev["per_example_nll"]["cal_1024"],
        d2_curve=d2_dev["per_example_nll"]["curve_1928"],
        d2_heldout=d2_dev["per_example_nll"]["heldout_2048"],
        efp_cal=efp_locked_dev["per_example_nll"]["cal_1024"],
        efp_curve=efp_locked_dev["per_example_nll"]["curve_1928"],
        efp_heldout=efp_locked_dev["per_example_nll"]["heldout_2048"],
    )

    # Evaluate the Cheap Futility Screen (§6.3):
    # Proceed to fresh seeds ONLY IF deployed EFP has:
    #   (1) lower pooled NLL on curve_1928 + heldout_2048 than EACH of D0, D1, D2, AND
    #   (2) lower NLL than D0 on heldout_2048.
    efp_pool_nll = float(efp_locked_dev["pooled_curve_plus_heldout"]["nll"])
    d0_pool_nll = float(d0_dev["pooled_curve_plus_heldout"]["nll"])
    d1_pool_nll = float(d1_dev["pooled_curve_plus_heldout"]["nll"])
    d2_pool_nll = float(d2_dev["pooled_curve_plus_heldout"]["nll"])

    efp_held_nll = float(efp_locked_dev["heldout_2048"]["nll"])
    d0_held_nll = float(d0_dev["heldout_2048"]["nll"])
    d1_held_nll = float(d1_dev["heldout_2048"]["nll"])
    d2_held_nll = float(d2_dev["heldout_2048"]["nll"])

    beats_d0_pool = bool(efp_pool_nll < d0_pool_nll)
    beats_d1_pool = bool(efp_pool_nll < d1_pool_nll)
    beats_d2_pool = bool(efp_pool_nll < d2_pool_nll)
    beats_d0_heldout = bool(efp_held_nll < d0_held_nll)
    futility_gate_passed = bool(beats_d0_pool and beats_d1_pool and beats_d2_pool and beats_d0_heldout)

    # Determine winning DE action on pooled development if gate fails
    de_pool_ranking = sorted(
        [("D0", d0_pool_nll), ("D1", d1_pool_nll), ("D2", d2_pool_nll)],
        key=lambda x: x[1],
    )
    winning_de_action = de_pool_ranking[0][0]

    print(
        f"\n=== [Section 6.3] Seed-11 Cheap Futility Screen Results ===\n"
        f"  D0  (Warm Init):    curve_1928={d0_dev['curve_1928']['nll']:.6f}, "
        f"heldout_2048={d0_held_nll:.6f}, pooled={d0_pool_nll:.6f}\n"
        f"  D1  (Continued DE): curve_1928={d1_dev['curve_1928']['nll']:.6f}, "
        f"heldout_2048={d1_held_nll:.6f}, pooled={d1_pool_nll:.6f} ({d1_res['selected_tag']})\n"
        f"  D2  (DE History):   curve_1928={d2_dev['curve_1928']['nll']:.6f}, "
        f"heldout_2048={d2_held_nll:.6f}, pooled={d2_pool_nll:.6f} ({d2_res['selected_key']})\n"
        f"  EFP (Locked):       curve_1928={efp_locked_dev['curve_1928']['nll']:.6f}, "
        f"heldout_2048={efp_held_nll:.6f}, pooled={efp_pool_nll:.6f} "
        f"({locked_efp_choice['finalist_id']} {locked_efp_choice['rate_tag']} {locked_efp_choice['round_key']})\n"
        f"  Gate Checks: beats_D0_pool={beats_d0_pool}, beats_D1_pool={beats_d1_pool}, "
        f"beats_D2_pool={beats_d2_pool}, beats_D0_heldout={beats_d0_heldout} "
        f"-> {'PASSED (Proceed to fresh seeds)' if futility_gate_passed else f'STOPPED AT DEVELOPMENT (Winning DE action: {winning_de_action})'}"
    )

    # Strip numpy per_example_nll before JSON serialization
    for d_obj in (d0_dev, d1_dev, d1_std_dev, d1_ep24_dev, d1_ep6_dev, d2_dev, efp_locked_dev, efp_locked_live_dev):
        d_obj.pop("per_example_nll", None)

    pilot_summary_branches = {}
    for rtag in rate_tags:
        br = branches[rtag]
        pilot_summary_branches[rtag] = {
            "eta": br["eta"],
            "charged_wall_sec_r54": br["charged_wall_sec"],
            "accepted_rounds_r54": br["accepted_rounds"],
            "probe_r14_audit_256": br["probe_r14_audit_256"],
            "checkpoints": br["checkpoints"],
        }

    res = {
        "seed": seed,
        "B_11_sec": B_11_sec,
        "pilot_5_rates_r54": pilot_summary_branches,
        "finalist_selection": {
            "finalist_a_rate_tag": finalist_a_rtag,
            "finalist_a_eta": finalist_a_eta,
            "finalist_b_rate_tag": finalist_b_rtag,
            "finalist_b_eta": finalist_b_eta,
            "finalist_b_alpha": finalist_b_alpha,
            "finalist_b_rule": finalist_b_rule,
            "faster_halflife_triggered": faster_halflife_triggered,
            "d1_ep6_gh_cal_1024": d1_ep6_gh_cal,
            "min_live_gh_threshold_quarter_d1_ep6": min_live_gh_threshold,
        },
        "finalist_A_horizons": fin_a_dev_horizons,
        "finalist_B_horizons": fin_b_dev_horizons,
        "all_finalist_cal_candidates": all_finalist_candidates,
        "locked_efp_choice": locked_efp_choice,
        "unconstrained_best_efp_cal": unconstrained_best_efp,
        "locked_efp_phi_sha256": array_sha256(locked_phi_bank),
        "dev_unblinded_scores": {
            "D0_warm_init": d0_dev,
            "D1_selected": d1_dev,
            "D1_standard_per_member": d1_std_dev,
            "D1_uniform_epoch_24": d1_ep24_dev,
            "D1_uniform_epoch_6": d1_ep6_dev,
            "D1_all_candidates": d1_all_candidates_dev,
            "D2_selected": d2_dev,
            "D2_all_horizons": d2_all_horizons_dev,
            "EFP_locked_deployed_q": efp_locked_dev,
            "EFP_locked_live_m": efp_locked_live_dev,
        },
        "futility_screen_seed11": {
            "efp_pooled_nll": efp_pool_nll,
            "d0_pooled_nll": d0_pool_nll,
            "d1_pooled_nll": d1_pool_nll,
            "d2_pooled_nll": d2_pool_nll,
            "efp_heldout_2048_nll": efp_held_nll,
            "d0_heldout_2048_nll": d0_held_nll,
            "d1_heldout_2048_nll": d1_held_nll,
            "d2_heldout_2048_nll": d2_held_nll,
            "beats_d0_pooled": beats_d0_pool,
            "beats_d1_pooled": beats_d1_pool,
            "beats_d2_pooled": beats_d2_pool,
            "beats_d0_heldout_2048": beats_d0_heldout,
            "gate_passed": futility_gate_passed,
            "winning_de_action": winning_de_action,
            "per_example_nll_path": str(per_example_path),
        },
    }
    save_json_atomic(res, out_path)
    return res


# ============================================================================
# Section 6.4 & 7: Fresh Seeds (Conditional on Gate) & Confirmatory Test
# ============================================================================

def _two_way_paired_bootstrap_95_upper(
    diff_matrix_s_by_n: np.ndarray,
    n_boot: int = 20_000,
    boot_seed: int = 71039,
) -> Dict[str, float]:
    """Compute the two-way bootstrap (resampling seeds with replacement and test examples with replacement)
    95% upper confidence limit and 5-seed paired Student-t 95% upper limit d_bar + 2.132 * s_d / sqrt(5) (§7).
    diff_matrix_s_by_n has shape (S, N) where S = 5 seeds and N = number of examples.
    """
    S, N = diff_matrix_s_by_n.shape
    seed_means = np.mean(diff_matrix_s_by_n, axis=1)  # (S,)
    d_bar = float(np.mean(seed_means))
    s_d = float(np.std(seed_means, ddof=1)) if S > 1 else 0.0
    t_upper_95 = float(d_bar + 2.132 * s_d / math.sqrt(float(S)))

    rng = np.random.default_rng(boot_seed)
    boot_means = np.empty((n_boot,), dtype=np.float64)
    # Vectorized in chunks of 500 replicates to keep memory small and speed high
    chunk = 500
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        b_sz = end - start
        seed_idx = rng.integers(0, S, size=(b_sz, S))
        ex_idx = rng.integers(0, N, size=(b_sz, N))
        # First average over resampled seeds or resampled examples:
        # Since (1/(S*N)) sum_{k=1}^S sum_{m=1}^N D_{seed_idx[b,k], ex_idx[b,m]}
        # = sum_{s=0}^{S-1} w_{b,s} * (1/N sum_{m=1}^N D_{s, ex_idx[b,m]}),
        # we can compute the seed-weighted average for each bootstrap replicate EXACTLY in O(b_sz * N)!
        seed_counts = np.zeros((b_sz, S), dtype=np.float64)
        for s_i in range(S):
            seed_counts[:, s_i] = np.sum(seed_idx == s_i, axis=1) / float(S)
        weighted_curves = seed_counts @ diff_matrix_s_by_n  # (b_sz, N)
        boot_means[start:end] = np.mean(np.take_along_axis(weighted_curves, ex_idx, axis=1), axis=1)

    boot_upper_95 = float(np.quantile(boot_means, 0.95))
    boot_lower_95 = float(np.quantile(boot_means, 0.05))
    return {
        "mean_diff": d_bar,
        "seed_sd": s_d,
        "student_t_95_upper": t_upper_95,
        "two_way_bootstrap_95_upper": boot_upper_95,
        "two_way_bootstrap_95_lower": boot_lower_95,
        "seed_means": seed_means.tolist(),
    }


def run_fresh_seeds_and_confirmatory_test(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    seed11_res: Dict[str, Any],
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 6.4 (fresh seeds 23, 47, 71, 97, 131) ONLY IF the seed-11 futility gate passed,
    and Section 7 (single confirmatory test_10000 evaluation) ONLY IF the 5-seed pooled validation gate passed.
    """
    out_path = results_dir / "fresh_seeds_and_confirmatory_status.json"
    if out_path.exists() and not force:
        return load_json(out_path)

    gate11_passed = bool(seed11_res["futility_screen_seed11"]["gate_passed"])
    if not gate11_passed:
        win_de = seed11_res["futility_screen_seed11"]["winning_de_action"]
        status = {
            "seed11_futility_gate_passed": False,
            "fresh_seeds_executed": [],
            "fresh_seeds_futility_gate_passed": False,
            "test_10000_sealed": True,
            "test_10000_evaluated": False,
            "project_classification": "stopped at development",
            "winning_de_action": win_de,
            "stopping_reason": (
                "Seed-11 cheap futility screen (§6.3) did not pass: deployed EFP did not achieve strictly "
                "lower pooled development NLL (curve_1928 + heldout_2048) than each of D0, D1, and D2 and "
                "strictly lower heldout_2048 NLL than D0. Per §6.3, execution stopped immediately and "
                "test_10000 remained strictly sealed."
            ),
        }
        save_json_atomic(status, out_path)
        return status

    # If Gate 11 passed, run fresh seeds 23, 47, 71, 97, 131 in order (§6.4)
    locked_eta = float(seed11_res["locked_efp_choice"]["eta"])
    locked_r = int(seed11_res["locked_efp_choice"]["round_r"])
    locked_alpha = float(seed11_res["locked_efp_choice"]["alpha"])

    n_train = splits.n_train
    precond_diag = build_prior_variance_preconditioner(arch)
    efp_kernels = build_per_lineage_efp_kernels(arch, n_train=n_train, c_d=2345.21, gamma=0.1)

    fresh_results: Dict[str, Any] = {}
    for f_seed in FRESH_CONFIRMATION_SEEDS:
        print(f"\n=== [Section 6.4] Running Fresh Confirmation Seed {f_seed} ===")
        w_info = prepare_or_load_warm_initializer_for_seed(
            arch, splits, seed=f_seed, snapshots_dir=snapshots_dir, force=force
        )
        w_bank = w_info["selected_members"]
        m0_cal_s = evaluate_bank_full_probs(arch, w_bank, splits.cal_1024_x, splits.cal_1024_y)
        m0_aud_s = evaluate_bank_full_probs(arch, w_bank, splits.audit_256_x, splits.audit_256_y)
        m0_cur_s = evaluate_bank_full_probs(arch, w_bank, splits.curve_1928_x, splits.curve_1928_y)
        m0_hld_s = evaluate_bank_full_probs(arch, w_bank, splits.heldout_2048_x, splits.heldout_2048_y)

        d1_s = run_d1_continuation_for_seed(
            arch, splits, w_info, m0_cal_s, m0_aud_s, seed=f_seed, snapshots_dir=snapshots_dir
        )
        d2_s = run_d2_continuation_and_history_for_seed(
            arch,
            splits,
            w_info,
            m0_cal_s,
            m0_aud_s,
            B_s_sec=float(d1_s["B_s_sec"]),
            seed=f_seed,
            alpha=locked_alpha,
            tag_suffix="locked",
            snapshots_dir=snapshots_dir,
        )

        # Run EFP with locked (eta*, r*, alpha*)
        t_efp0 = time.perf_counter()
        ldr_s = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=f_seed)
        nk_s = jnp.asarray(jax.random.split(jax.random.PRNGKey(10_000 + f_seed), 8), dtype=jnp.uint32)
        th_s = jnp.array(w_bank, copy=True, dtype=jnp.float32)
        vel_s = jnp.zeros_like(w_bank, dtype=jnp.float32)
        phi_s = jnp.array(w_bank, copy=True, dtype=jnp.float32)
        for _ in range(locked_r):
            th_s, vel_s, phi_s, nk_s, _ = perform_per_lineage_outer_round(
                efp_kernels, th_s, vel_s, phi_s, precond_diag, ldr_s, nk_s, eta=locked_eta, alpha=locked_alpha
            )
        jax.block_until_ready(phi_s)
        efp_sec = time.perf_counter() - t_efp0
        np.savez(
            snapshots_dir / f"efp_locked_seed{f_seed}.npz",
            phi_bank=np.asarray(phi_s, dtype=np.float32),
            theta_bank=np.asarray(th_s, dtype=np.float32),
        )

        def _pool_score(b_in):
            ec = evaluate_bank_full_probs(arch, b_in, splits.curve_1928_x, splits.curve_1928_y)
            eh = evaluate_bank_full_probs(arch, b_in, splits.heldout_2048_x, splits.heldout_2048_y)
            nc = splits.curve_1928_x.shape[0]
            nh = splits.heldout_2048_x.shape[0]
            return {
                "curve_1928_nll": ec["nll"],
                "heldout_2048_nll": eh["nll"],
                "pooled_nll": float((nc * ec["nll"] + nh * eh["nll"]) / float(nc + nh)),
            }

        fresh_results[str(f_seed)] = {
            "seed": f_seed,
            "B_s_sec": d1_s["B_s_sec"],
            "efp_wall_sec": efp_sec,
            "D0": _pool_score(w_bank),
            "D1": _pool_score(d1_s["selected_bank"]),
            "D2": _pool_score(d2_s["selected_bank"]),
            "EFP": _pool_score(phi_s),
            "banks": {
                "D0": w_bank,
                "D1": d1_s["selected_bank"],
                "D2": d2_s["selected_bank"],
                "EFP": phi_s,
            },
        }

    # Evaluate 5-seed pooled validation futility screen (§6.4)
    mean_pool = {
        arm: float(np.mean([fresh_results[str(s)][arm]["pooled_nll"] for s in FRESH_CONFIRMATION_SEEDS]))
        for arm in ("D0", "D1", "D2", "EFP")
    }
    gate_fresh_passed = bool(mean_pool["EFP"] < min(mean_pool["D0"], mean_pool["D1"], mean_pool["D2"]))

    if not gate_fresh_passed:
        for s in FRESH_CONFIRMATION_SEEDS:
            fresh_results[str(s)].pop("banks", None)
        win_de = min(("D0", "D1", "D2"), key=lambda a: mean_pool[a])
        status = {
            "seed11_futility_gate_passed": True,
            "fresh_seeds_executed": FRESH_CONFIRMATION_SEEDS,
            "fresh_seeds_mean_pooled_nll": mean_pool,
            "fresh_seeds_futility_gate_passed": False,
            "test_10000_sealed": True,
            "test_10000_evaluated": False,
            "project_classification": "stopped at development",
            "winning_de_action": win_de,
            "fresh_seed_details": fresh_results,
        }
        save_json_atomic(status, out_path)
        return status

    # Only if both gates pass: unseal test_10000 once (§7)
    print("\n=== [Section 7] Unsealing test_10000 Once Across 5 Fresh Confirmation Seeds ===")
    test_losses = {arm: [] for arm in ("D0", "D1", "D2", "EFP")}
    test_summary_per_seed = {}
    for s in FRESH_CONFIRMATION_SEEDS:
        b_dict = fresh_results[str(s)].pop("banks")
        test_summary_per_seed[str(s)] = {}
        for arm in ("D0", "D1", "D2", "EFP"):
            ev_t = evaluate_bank_full_probs(arch, b_dict[arm], splits.test_x, splits.test_y)
            test_losses[arm].append((-ev_t["log_probs_true"]).astype(np.float64))
            test_summary_per_seed[str(s)][arm] = {"nll": ev_t["nll"], "acc": ev_t["acc"]}

    test_arrs = {arm: np.stack(test_losses[arm], axis=0) for arm in ("D0", "D1", "D2", "EFP")}
    np.savez(
        results_dir / "per_example_nll_fresh5_test10000.npz",
        D0=test_arrs["D0"],
        D1=test_arrs["D1"],
        D2=test_arrs["D2"],
        EFP=test_arrs["EFP"],
    )

    comparisons = {}
    for de_arm in ("D0", "D1", "D2"):
        diff_mat = test_arrs["EFP"] - test_arrs[de_arm]  # (5, 10000)
        comparisons[f"EFP_minus_{de_arm}"] = _two_way_paired_bootstrap_95_upper(
            diff_mat, n_boot=20_000, boot_seed=71039
        )

    all_point_neg = all(comparisons[f"EFP_minus_{a}"]["mean_diff"] < 0.0 for a in ("D0", "D1", "D2"))
    all_boot_neg = all(comparisons[f"EFP_minus_{a}"]["two_way_bootstrap_95_upper"] < 0.0 for a in ("D0", "D1", "D2"))
    proj_class = "success" if (all_point_neg and all_boot_neg) else "inconclusive"

    status = {
        "seed11_futility_gate_passed": True,
        "fresh_seeds_executed": FRESH_CONFIRMATION_SEEDS,
        "fresh_seeds_mean_pooled_nll": mean_pool,
        "fresh_seeds_futility_gate_passed": True,
        "test_10000_sealed": False,
        "test_10000_evaluated": True,
        "project_classification": proj_class,
        "test_10000_per_seed": test_summary_per_seed,
        "test_10000_paired_comparisons": comparisons,
        "fresh_seed_details": fresh_results,
    }
    save_json_atomic(status, out_path)
    return status


# ============================================================================
# Section 8: Plots, Attribution, and Final Report Generation
# ============================================================================

def generate_final_experiment_plots_and_report(
    manifest: Dict[str, Any],
    sec3_res: Dict[str, Any],
    sec4_res: Dict[str, Any],
    warm11_info: Dict[str, Any],
    d1_11_res: Dict[str, Any],
    d2_11_res: Dict[str, Any],
    seed11_res: Dict[str, Any],
    fresh_test_res: Dict[str, Any],
    figures_dir: Path = FINAL_EXP_FIGURES_DIR,
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    report_copy_path: Path = FINAL_EXP_REPORT_COPY,
) -> Dict[str, str]:
    """Generate the required development NLL vs charged seconds figure, pilot movement & projection figure,
    and write the complete final report with all required tables and one-paragraph attribution (§8).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_copy_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------
    # Figure 1: Development NLL vs Charged Hardware Seconds (D0, D1, D2, EFP)
    # ------------------------------------------------------------------------
    fig1_path = figures_dir / "fig_dev_nll_vs_seconds.png"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    panels = [
        ("cal_1024", "Selection Split: cal_1024 (N=1,024)"),
        ("curve_1928", "Development Split: curve_1928 (N=1,928)"),
        ("heldout_2048", "Held-Out Dev Split: heldout_2048 (N=2,048)"),
    ]

    dev_sc = seed11_res["dev_unblinded_scores"]
    B_11 = float(seed11_res["B_11_sec"])

    for ax, (sp_key, sp_title) in zip(axes, panels):
        # D0 horizontal baseline & point at t = 0
        d0_y = float(dev_sc["D0_warm_init"][sp_key]["nll"])
        ax.axhline(d0_y, color="#444444", linestyle="--", linewidth=1.3, alpha=0.8, label="D0: Warm Initializer (t=0s)")
        ax.scatter([0.0], [d0_y], color="#222222", s=65, zorder=6)

        # D1 uniform epochs 6, 12, 18, 24 + standard per-member cal-selected
        d1_cands = dev_sc["D1_all_candidates"]
        d1_ep_keys = ["uniform_epoch_6", "uniform_epoch_12", "uniform_epoch_18", "uniform_epoch_24"]
        d1_xs = [0.0] + [float(d1_cands[k]["elapsed_sec"]) for k in d1_ep_keys]
        d1_ys = [d0_y] + [float(d1_cands[k][sp_key]["nll"]) for k in d1_ep_keys]
        ax.plot(d1_xs, d1_ys, "-o", color="#1f77b4", linewidth=2.0, markersize=5.5, label="D1: Continued DE (Uniform Ep 6..24)")

        d1_std_x = float(d1_cands["standard_per_member_cal_selected"]["elapsed_sec"])
        d1_std_y = float(d1_cands["standard_per_member_cal_selected"][sp_key]["nll"])
        ax.scatter(
            [d1_std_x],
            [d1_std_y],
            color="#0b4f8a",
            marker="D",
            s=75,
            zorder=7,
            label="D1: Per-Member cal_1024-Selected",
        )

        # D2 projected history and weight EMA across r in {27, 54, 108, 216}
        d2_h = dev_sc["D2_all_horizons"]
        d2_proj_xs = [0.0] + [float(d2_h[f"projected_history_r{r}"]["elapsed_sec"]) for r in (27, 54, 108, 216)]
        d2_proj_ys = [d0_y] + [float(d2_h[f"projected_history_r{r}"]["dev_scores"][sp_key]["nll"]) for r in (27, 54, 108, 216)]
        ax.plot(
            d2_proj_xs,
            d2_proj_ys,
            "-s",
            color="#2ca02c",
            linewidth=1.8,
            markersize=5.0,
            label="D2: DE Projected History (r=27..216)",
        )

        d2_ema_xs = [0.0] + [float(d2_h[f"weight_ema_r{r}"]["elapsed_sec"]) for r in (27, 54, 108, 216)]
        d2_ema_ys = [d0_y] + [float(d2_h[f"weight_ema_r{r}"]["dev_scores"][sp_key]["nll"]) for r in (27, 54, 108, 216)]
        ax.plot(
            d2_ema_xs,
            d2_ema_ys,
            ":^",
            color="#66c2a5",
            linewidth=1.6,
            markersize=4.5,
            label="D2: DE Weight EMA (r=27..216)",
        )

        # EFP Finalist A & Finalist B deployed q and exact probability history h
        for fin_key, fin_lbl, col_q, col_h in [
            ("finalist_A_horizons", f"EFP Finalist A ({seed11_res['finalist_selection']['finalist_a_rate_tag']})", "#d62728", "#ff9896"),
            ("finalist_B_horizons", f"EFP Finalist B ({seed11_res['finalist_selection']['finalist_b_rate_tag']})", "#9467bd", "#c5b0d5"),
        ]:
            fh = seed11_res[fin_key]
            q_xs = [0.0] + [float(fh[f"r{r}"]["charged_wall_sec"]) for r in (27, 54, 108, 216)]
            q_ys = [d0_y] + [float(fh[f"r{r}"]["deployed_q"][sp_key]["nll"]) for r in (27, 54, 108, 216)]
            h_ys = [d0_y] + [float(fh[f"r{r}"]["exact_history_h"][sp_key]["nll"]) for r in (27, 54, 108, 216)]
            ax.plot(q_xs, q_ys, "-o", color=col_q, linewidth=2.1, markersize=5.5, label=f"{fin_lbl} Deployed q")
            ax.plot(q_xs, h_ys, "--x", color=col_h, linewidth=1.4, markersize=4.5, label=f"{fin_lbl} Exact History h")

        # Vertical line at B_11
        ax.axvline(B_11, color="#888888", linestyle="-.", linewidth=1.1, alpha=0.7, label=f"B_11 Time Cap ({B_11:.1f}s)")
        ax.set_title(sp_title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Charged Hardware Wall-Clock Time (seconds)", fontsize=10)
        ax.set_ylabel("Raw Log-Score NLL (lower is better)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].legend(fontsize=7.2, loc="best", framealpha=0.9)
    fig.suptitle(
        "Seed-11 Development NLL vs Charged Hardware Seconds: Warm DE (D0), Continued DE (D1, D2), and Per-Lineage EFP",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # Figure 2: 5-Rate Pilot Bracket Movement (G, H) & Projection Error on cal_1024
    # ------------------------------------------------------------------------
    fig2_path = figures_dir / "fig_pilot_5rates_movement_and_projection.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    pilot_d = seed11_res["pilot_5_rates_r54"]
    rtags = list(pilot_d.keys())
    etas = [pilot_d[rt]["eta"] for rt in rtags]
    x_pos = np.arange(len(rtags))

    live_G = [pilot_d[rt]["checkpoints"]["r54"]["cal_1024"]["live_m"]["G"] for rt in rtags]
    live_H = [pilot_d[rt]["checkpoints"]["r54"]["cal_1024"]["live_m"]["H"] for rt in rtags]
    q_dL = [pilot_d[rt]["checkpoints"]["r54"]["cal_1024"]["deployed_q"]["delta_nll"] for rt in rtags]
    h_dL = [pilot_d[rt]["checkpoints"]["r54"]["cal_1024"]["exact_history_2pass_h"]["delta_nll"] for rt in rtags]
    proj_gap = [pilot_d[rt]["checkpoints"]["r54"]["cal_1024"]["proj_nll_gap_q_minus_h"] for rt in rtags]

    w_bar = 0.34
    axes[0].bar(x_pos - w_bar / 2, live_G, width=w_bar, color="#2ca02c", alpha=0.85, label="Live Gain G(m_54^+)")
    axes[0].bar(x_pos + w_bar / 2, live_H, width=w_bar, color="#d62728", alpha=0.85, label="Live Harm H(m_54^+)")
    axes[0].axhline(
        float(seed11_res["finalist_selection"]["min_live_gh_threshold_quarter_d1_ep6"]),
        color="#1f77b4",
        linestyle="--",
        linewidth=1.3,
        label="1/4 (G+H)_{D1,ep6} Movement Floor",
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"{e:.6g}" for e in etas], rotation=15)
    axes[0].set_xlabel("Particle Step Size eta")
    axes[0].set_ylabel("Log-Probability Movement on cal_1024")
    axes[0].set_title("Round-54 Live Particle Gain G vs Harm H (cal_1024)", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(x_pos, h_dL, "--o", color="#2ca02c", linewidth=2.0, label="Exact Prob-Space History Delta NLL: L(h_54) - L(m_0)")
    axes[1].plot(x_pos, q_dL, "-s", color="#d62728", linewidth=2.0, label="Deployed 8-Net Lineage History Delta NLL: L(q_54) - L(m_0)")
    axes[1].plot(x_pos, proj_gap, ":^", color="#9467bd", linewidth=1.8, label="Projection Error: L(q_54) - L(h_54)")
    axes[1].axhline(0.0, color="#444444", linestyle="-", linewidth=1.0)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"{e:.6g}" for e in etas], rotation=15)
    axes[1].set_xlabel("Particle Step Size eta")
    axes[1].set_ylabel("NLL Difference on cal_1024")
    axes[1].set_title("Round-54 History Delta NLL & Projection Gap (cal_1024)", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # Build Markdown Report (§8)
    # ------------------------------------------------------------------------
    ver = sec3_res["verification"]
    w5_s2 = sec3_res["w5_historical_stride2"]
    w5_s1 = sec3_res["w5_exact_every_round_stride1"]
    sde_4 = sec3_res["short_4epoch_de_continuation_history"]
    sde_24 = sec3_res["full_24epoch_de_continuation_history"]

    c1 = sec4_res["control1_eta0_noop_54rounds"]
    c2 = sec4_res["control2_first_particle_drift"]
    inv = sec4_res["pre_scaling_fixture_invariants"]

    fut = seed11_res["futility_screen_seed11"]
    lock_c = seed11_res["locked_efp_choice"]
    proj_class = fresh_test_res["project_classification"]
    win_de = fresh_test_res.get("winning_de_action", fut["winning_de_action"])

    # Determine attribution quantities on Seed 11 for the one-paragraph attribution (§8)
    fin_a_r216 = seed11_res["finalist_A_horizons"]["r216"]
    fin_b_r216 = seed11_res["finalist_B_horizons"]["r216"]
    locked_fin_horizons = (
        seed11_res["finalist_A_horizons"]
        if lock_c["finalist_id"] == "Finalist_A"
        else seed11_res["finalist_B_horizons"]
    )
    locked_cp_dev = locked_fin_horizons[lock_c["round_key"]]
    locked_live_curve = locked_cp_dev["live_m"]["curve_1928"]
    locked_live_held = locked_cp_dev["live_m"]["heldout_2048"]
    locked_q_curve = locked_cp_dev["deployed_q"]["curve_1928"]
    locked_q_held = locked_cp_dev["deployed_q"]["heldout_2048"]
    locked_h_curve = locked_cp_dev["exact_history_h"]["curve_1928"]
    locked_h_held = locked_cp_dev["exact_history_h"]["heldout_2048"]

    lines: List[str] = []
    lines.append("# Final EFP Experiment Report: Can a Warm PrO History Beat Continued Deep Ensembling?")
    lines.append("")
    lines.append("## 1. Executive Summary & Project Classification")
    lines.append("")
    lines.append(f"- **Final Project Classification (§7)**: **`{proj_class}`**")
    lines.append(f"- **Winning Deployment Action under 8-Forward Budget**: **`{win_de}`**")
    lines.append(f"- **Pre-Run Read-Only Manifest**: `results/nn/final_de_experiment/manifest_readonly.json` (mode `0444`, committed before opening any new scores)")
    lines.append(f"- **Confirmatory `test_10000` Status**: **{'SEALED (untouched)' if fresh_test_res['test_10000_sealed'] else 'UNSEALED ONCE AFTER PASSING BOTH GATES'}**")
    lines.append(f"- **Warm Seed-11 Initializer (`selected_members`) SHA256**: `{warm11_info['selected_members_sha256']}`")
    lines.append(f"- **Synchronized Seed-11 24-Epoch Continued DE Time Cap ($B_{{11}}$)**: `{d1_11_res['B_s_sec']:.2f} s` (JIT compile logged separately: `{d1_11_res['compile_sec']:.2f} s`)")
    lines.append("")
    lines.append("### Summary Comparison on Seed-11 Development Splits (8 Forwards / Example)")
    lines.append("")
    lines.append("| Deployed Predictor (8 CNN Forwards/Ex) | Selection Rule (`cal_1024`) | Charged Time (s) | `cal_1024` NLL | `curve_1928` NLL | `heldout_2048` NLL | Pooled Dev NLL (`3,976` ex) | $\\Delta$ Pooled vs `D0` |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    d0_s = dev_sc["D0_warm_init"]
    d1_s = dev_sc["D1_selected"]
    d2_s = dev_sc["D2_selected"]
    efp_s = dev_sc["EFP_locked_deployed_q"]
    efp_m_s = dev_sc["EFP_locked_live_m"]

    lines.append(
        f"| **`D0`: Warm DE Initializer** | Static 30-ep `cal_1024`-selected bank | `0.00` | `{d0_s['cal_1024']['nll']:.6f}` | `{d0_s['curve_1928']['nll']:.6f}` | `{d0_s['heldout_2048']['nll']:.6f}` | `{d0_s['pooled_curve_plus_heldout']['nll']:.6f}` | `+0.000000` |"
    )
    lines.append(
        f"| **`D1`: Continued DE (24 ep)** | `{d1_11_res['selected_tag']}` | `{d1_11_res['B_s_sec']:.2f}` | `{d1_s['cal_1024']['nll']:.6f}` | `{d1_s['curve_1928']['nll']:.6f}` | `{d1_s['heldout_2048']['nll']:.6f}` | `{d1_s['pooled_curve_plus_heldout']['nll']:.6f}` | `{d1_s['pooled_curve_plus_heldout']['delta_nll_vs_m0']:+.6f}` |"
    )
    lines.append(
        f"| **`D2`: Continued DE + History** | `{d2_11_res['selected_key']}` | `{d2_11_res['selected_meta']['elapsed_sec']:.2f}` (run `{d2_11_res['d2_wall_sec']:.2f}`) | `{d2_s['cal_1024']['nll']:.6f}` | `{d2_s['curve_1928']['nll']:.6f}` | `{d2_s['heldout_2048']['nll']:.6f}` | `{d2_s['pooled_curve_plus_heldout']['nll']:.6f}` | `{d2_s['pooled_curve_plus_heldout']['delta_nll_vs_m0']:+.6f}` |"
    )
    lines.append(
        f"| **`EFP`: Per-Lineage History $q$ (Locked)** | `{lock_c['finalist_id']}` (`{lock_c['rate_tag']}`, `{lock_c['round_key']}`) | `{lock_c['charged_wall_sec']:.2f}` | `{efp_s['cal_1024']['nll']:.6f}` | `{efp_s['curve_1928']['nll']:.6f}` | `{efp_s['heldout_2048']['nll']:.6f}` | `{efp_s['pooled_curve_plus_heldout']['nll']:.6f}` | `{efp_s['pooled_curve_plus_heldout']['delta_nll_vs_m0']:+.6f}` |"
    )
    lines.append(
        f"| *Diagnostic*: EFP Live Bank $m^+$ at `{lock_c['round_key']}` | Live endpoints of locked EFP | `{lock_c['charged_wall_sec']:.2f}` | `{efp_m_s['cal_1024']['nll']:.6f}` | `{efp_m_s['curve_1928']['nll']:.6f}` | `{efp_m_s['heldout_2048']['nll']:.6f}` | `{efp_m_s['pooled_curve_plus_heldout']['nll']:.6f}` | `{efp_m_s['pooled_curve_plus_heldout']['delta_nll_vs_m0']:+.6f}` |"
    )
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 2: Historical W5 Signal Check & Reconciliation (§3)
    # ------------------------------------------------------------------------
    lines.append("## 2. Section 3 Historical Signal Check & `0.1899` Reconciliation")
    lines.append("")
    lines.append("### 2.1 Reconciliation of Historical W5 (`0.1899` on `curve_1928`)")
    lines.append("")
    lines.append(f"- **Warm Initializer Verification**: `curve_1928` NLL = `{ver['init_curve_1928_nll']:.6f}` (target `0.1907`, verified within $2\\times 10^{{-4}}$: `{ver['init_verified_within_2e4']}`), `heldout_2048` NLL = `{ver['init_heldout_2048_nll']:.6f}` (target `0.1956`), `cal_1024` NLL = `{ver['init_cal_1024_nll']:.6f}`.")
    lines.append(f"- **Historical W5 Live 4-Pass Verification**: `curve_1928` NLL = `{w5_s2['live_pass4']['curve_1928']['nll']:.6f}` (target `0.1937`, verified: `{ver['w5_live_curve_verified_within_2e4']}`), `heldout_2048` NLL = `{w5_s2['live_pass4']['heldout_2048']['nll']:.6f}` (target `0.1981`, verified: `{ver['w5_live_heldout_verified_within_2e4']}`).")
    lines.append(f"- **Exact Definition Behind `0.1899`**: {ver['reconciliation_note']}")
    lines.append("")
    lines.append("| Historical / Diagnostic History Variant (Seed 11, $\\alpha = 1 - 2^{-1/108}$) | `cal_1024` NLL | `curve_1928` NLL | `heldout_2048` NLL | Live Pass-4 `curve_1928` | Live Pass-4 `heldout_2048` |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| **Warm DE Initializer $m_0$** | `{ver['init_cal_1024_nll']:.6f}` | `{ver['init_curve_1928_nll']:.6f}` | `{ver['init_heldout_2048_nll']:.6f}` | — | — |"
    )
    lines.append(
        f"| **W5 Historical Snapshot History (`history_stride=2`, 108 updates)** | `{w5_s2['stride_snapshot_history']['cal_1024']['nll']:.6f}` | `{w5_s2['stride_snapshot_history']['curve_1928']['nll']:.6f}` | `{w5_s2['stride_snapshot_history']['heldout_2048']['nll']:.6f}` | `{w5_s2['live_pass4']['curve_1928']['nll']:.6f}` | `{w5_s2['live_pass4']['heldout_2048']['nll']:.6f}` |"
    )
    lines.append(
        f"| **W5 `stride=2` Trajectory, Every-Endpoint History ($T=216$)** | `{w5_s2['every_endpoint_history_hT']['cal_1024']['nll']:.6f}` | `{w5_s2['every_endpoint_history_hT']['curve_1928']['nll']:.6f}` | `{w5_s2['every_endpoint_history_hT']['heldout_2048']['nll']:.6f}` | `{w5_s2['live_pass4']['curve_1928']['nll']:.6f}` | `{w5_s2['live_pass4']['heldout_2048']['nll']:.6f}` |"
    )
    lines.append(
        f"| **W5 Exact Every-Round Feedback (`history_stride=1`, $T=216$)** | `{w5_s1['every_endpoint_history_hT']['cal_1024']['nll']:.6f}` | `{w5_s1['every_endpoint_history_hT']['curve_1928']['nll']:.6f}` | `{w5_s1['every_endpoint_history_hT']['heldout_2048']['nll']:.6f}` | `{w5_s1['live_pass4']['curve_1928']['nll']:.6f}` | `{w5_s1['live_pass4']['heldout_2048']['nll']:.6f}` |"
    )
    lines.append(
        f"| **Short 4-Epoch DE Continuation Prob-Space History ($T=216$)** | `{sde_4['history_hT']['cal_1024']['nll']:.6f}` | `{sde_4['history_hT']['curve_1928']['nll']:.6f}` | `{sde_4['history_hT']['heldout_2048']['nll']:.6f}` | `{sde_4['live_end']['curve_1928']['nll']:.6f}` | `{sde_4['live_end']['heldout_2048']['nll']:.6f}` |"
    )
    lines.append(
        f"| **Full 24-Epoch DE Continuation Prob-Space History ($T=216$)** | `{sde_24['history_hT']['cal_1024']['nll']:.6f}` | `{sde_24['history_hT']['curve_1928']['nll']:.6f}` | `{sde_24['history_hT']['heldout_2048']['nll']:.6f}` | `{sde_24['live_end']['curve_1928']['nll']:.6f}` (`cal`-sel `{sde_24['cal_selected_end']['curve_1928']['nll']:.6f}`) | `{sde_24['live_end']['heldout_2048']['nll']:.6f}` (`cal`-sel `{sde_24['cal_selected_end']['heldout_2048']['nll']:.6f}`) |"
    )
    lines.append("")

    lines.append("### 2.2 Post-Initial Mixture Blend Diagnostics ($g = (h_T - (1-w)m_0)/w$, $w = 3/4$, §3.4)")
    lines.append("")
    lines.append("| History Trajectory | Panel | $\\operatorname{mean}_i r_i$ | Initial Slope $\\Delta'(0) = 1 - \\bar{r}$ | Actual $\\Delta(w) = L(h_T) - L(m_0)$ | Largest 1% Signed Contrib | Worst 1% / Best 1% Contrib |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for label_b, b_dict in [
        ("W5 Historical (`stride=2`)", w5_s2["blend_diagnostics_stride_snapshot"]),
        ("W5 `stride=2` Every-Endpoint", w5_s2["blend_diagnostics_every_endpoint"]),
        ("W5 Every-Round (`stride=1`)", w5_s1["blend_diagnostics_every_endpoint"]),
        ("Short 4-Epoch DE History", sde_4["blend_diagnostics"]),
        ("Full 24-Epoch DE History", sde_24["blend_diagnostics"]),
    ]:
        for sp_k in ("cal_1024", "curve_1928", "heldout_2048"):
            bd = b_dict[sp_k]
            slp = bd.get("initial_slope_delta_prime_0", bd["slope_delta_prime_0"])
            top1_s = bd.get("top_1pct_signed_contribution", bd["largest_1pct_abs_signed_contrib"])
            lines.append(
                f"| {label_b} | `{sp_k}` | `{bd['mean_r_i']:.6f}` | `{slp:+.6f}` | `{bd['actual_delta_w']:+.6f}` | `{top1_s:+.6f}` | `{bd['worst_1pct_harmful_contrib']:+.6f}` / `{bd['best_1pct_helpful_contrib']:+.6f}` |"
            )
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 3: Pre-Scaling Fixture Verification & Controls 1 & 2 (§4, §4a)
    # ------------------------------------------------------------------------
    lines.append("## 3. Section 4 & 4a Pre-Scaling Fixture Verification and Pre-Rate Controls")
    lines.append("")
    lines.append(f"- **Exact Initialization ($\\theta_j = \\phi_j = \\theta_j^{{\\mathrm{{DE}}}}, v_j = 0$)**: `{inv['exact_initialization']}`")
    lines.append(f"- **Per-Lineage Target Identity ($\\max |\\frac{{1}}{{8}}\\sum_j T_j - ((1-\\alpha)q_t + \\alpha m_t^+)|$)**: `{inv['tj_averaging_identity_max_abs_err']:.3e}`")
    lines.append(f"- **Finite-Difference Verification of $\\nabla_{{\\bar{{\\phi}}_j}} d(T_j, p_{{\\bar{{\\phi}}_j}})$ in `float64`**: max abs err = `{inv['d_derivative_fd_max_abs_err_f64']:.3e}`, rel err = `{inv['d_derivative_fd_rel_err_f64']:.3e}`")
    lines.append(f"- **Zero-Drift Preservation ($\\theta_j^+ = \\phi_j^{{\\mathrm{{old}}}} \\implies \\phi_j^{{\\mathrm{{new}}}} = \\phi_j^{{\\mathrm{{old}}}}$)**: `$\\bar{{\\phi}}$ diff = `{inv['equal_weights_phi_bar_diff']:.2e}`, `$\\phi^{{\\mathrm{{corr}}}}$ diff = `{inv['equal_weights_phi_corr_diff']:.2e}`")
    lines.append(f"- **$B_z$ Causality & Next-Round Publication**: same-round `$\\theta^+$` diff = `{inv['bz_causality_same_round_theta_diff']:.2e}`, same-round `$v^+$` diff = `{inv['bz_causality_same_round_vel_diff']:.2e}`, same-round `$\\phi^{{\\mathrm{{new}}}}$` diff = `{inv['bz_causality_same_round_phi_diff']:.3e}`, next-round `$\\theta^+$` diff = `{inv['bz_causality_next_round_theta_diff']:.3e}`")
    lines.append(f"- **Save/Resume Bit-for-Bit Reproduction (6 rounds vs 3+3 rounds with interleaved diagnostics)**: `$\\theta$` diff = `{inv['save_resume_theta_diff']:.2e}`, `$v$` diff = `{inv['save_resume_vel_diff']:.2e}`, `$\\phi$` diff = `{inv['save_resume_phi_diff']:.2e}`")
    lines.append(f"- **Persistent Model State & Deployment Cost**: `{inv['persistent_model_bytes_8_live_8_vel_8_phi']:,}` bytes (`8` live + `8` velocity + `8` history networks); deployed inference = **`{inv['deployed_inference_forwards_per_example']}` forwards/example**.")
    lines.append(f"- **Control 1 ($\\eta = 0, v = 0$ for 54 rounds)**: max `$|\\theta - \\theta_0|$` = `{c1['theta_max_abs_diff']:.2e}`, max `$|\\phi - \\phi_0|$` = `{c1['phi_max_abs_diff']:.2e}`, prob diff vs FP32 warm bank = `{c1['published_prob_max_diff_vs_fp32_warm']:.2e}`, prob diff vs FP64 reference = `{c1['published_prob_max_diff_vs_fp64_ref']:.3e}`, NLL diff vs FP64 reference = `{c1['nll_abs_diff_vs_fp64_ref']:.3e}` (`PASSED = {c1['passed']}`).")
    lines.append(f"- **Control 2 (First Particle Drift Check at $q = m_0$ on Shared Minibatch $B=128$)**: FP64 `$\\max |\\nabla_{{\\theta_j}} F_B - g_j/8| / \\|\\nabla F_B\\|_\\infty$` = `{c2['fp64_grad_FB_vs_g_over_8_rel_err']:.3e}`, directional derivative `$\\sum_j \\langle \\nabla_{{\\theta_j}} F_B, -D g_j \\rangle$` = `{c2['fp64_directional_derivative']:.6e}` vs `$-\\frac{{1}}{{8}}\\sum_j g_j^\\top D g_j$` = `{c2['fp64_expected_minus_eighth_gDg']:.6e}` (rel err `{c2['fp64_directional_derivative_rel_err']:.3e}`), FP32 vs FP64 grad rel diff = `{c2['fp32_vs_fp64_grad_rel_diff']:.3e}` (`PASSED = {c2['passed']}`).")
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 4: 5-Rate Pilot Bracket on Seed 11 (§4b)
    # ------------------------------------------------------------------------
    lines.append("## 4. Section 4b 5-Rate Coupled Pilot Bracket on Seed 11 (Round 54 = 1 Pass)")
    lines.append("")
    lines.append("| Rate Tag ($\\eta$) | Predictor at Round 54 | `cal_1024` NLL | $\\Delta L = H - G$ | Gain $G$ | Harm $H$ | $G + H$ | $\\mathrm{TV}(f, m_0)$ | $|u|$ Med / q90 | Worst 1% Signed | Proj Gap $L(q)-L(h)$ | Proj $\\mathrm{TV}(q, h)$ | Accepted / 54 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rtag in rtags:
        br_p = pilot_d[rtag]
        cp54 = br_p["checkpoints"]["r54"]["cal_1024"]
        acc_r = br_p["accepted_rounds_r54"]
        for p_lbl, p_key in [
            ("Live $m_{54}^+$", "live_m"),
            ("Exact History $h_{54}$ ($2$-pass)", "exact_history_2pass_h"),
            ("Faster History $h_{54}^{(1)}$ ($1$-pass)", "exact_history_1pass_h1"),
            ("**Deployed $q_{54}$**", "deployed_q"),
        ]:
            pm = cp54[p_key]
            pg_str = f"`{cp54['proj_nll_gap_q_minus_h']:+.6f}`" if p_key == "deployed_q" else "—"
            ptv_str = f"`{cp54['proj_tv_q_vs_h']:.6f}`" if p_key == "deployed_q" else "—"
            lines.append(
                f"| `{rtag}` | {p_lbl} | `{pm['nll']:.6f}` | `{pm['H_minus_G']:+.6f}` | `{pm['G']:.6f}` | `{pm['H']:.6f}` | `{pm['G_plus_H']:.6f}` | `{pm['tv_vs_m0']:.6f}` | `{pm['abs_u_median']:.4f}` / `{pm['abs_u_q90']:.4f}` | `{pm['worst_1pct_signed_contrib']:+.6f}` | {pg_str} | {ptv_str} | `{acc_r}/54` |"
            )
    lines.append("")
    fsel = seed11_res["finalist_selection"]
    lines.append(f"- **D1 Epoch-6 Movement Benchmark on `cal_1024`**: $(G+H)_{{\\mathrm{{D1,ep6}}}} = {fsel['d1_ep6_gh_cal_1024']:.6f}$ ($1/4$ movement floor = `{fsel['min_live_gh_threshold_quarter_d1_ep6']:.6f}`).")
    lines.append(f"- **Finalist A (`4b.1`)**: `{fsel['finalist_a_rate_tag']}` ($\\eta = {fsel['finalist_a_eta']}$).")
    lines.append(f"- **Finalist B (`4b.2` / `4b.3`)**: `{fsel['finalist_b_rate_tag']}` ($\\eta = {fsel['finalist_b_eta']}$, rule: `{fsel['finalist_b_rule']}`, faster half-life triggered: `{fsel['faster_halflife_triggered']}`).")
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 5: Finalists A & B Across Horizons r in {27, 54, 108, 216} and D1/D2 Candidates
    # ------------------------------------------------------------------------
    lines.append("## 5. Seed-11 Horizon Progression (`r in {27, 54, 108, 216}`) & DE Competitors (`D0, D1, D2`)")
    lines.append("")
    lines.append("### 5.1 Finalists A & B: Deployed $q_t$ vs Exact History $h_t$ vs Live Bank $m_t^+$")
    lines.append("")
    lines.append("| Finalist (`eta`) | Horizon | Time (s) | `cal_1024` $L(q)$ / $L(h)$ / $L(m^+)$ | `curve_1928` $L(q)$ / $L(h)$ / $L(m^+)$ | `heldout_2048` $L(q)$ / $L(h)$ / $L(m^+)$ | `curve_1928` Proj Gap $L(q)-L(h)$ | `heldout_2048` Proj Gap $L(q)-L(h)$ |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fin_lbl, fh_dict in [
        (f"Finalist A (`{fsel['finalist_a_rate_tag']}`)", seed11_res["finalist_A_horizons"]),
        (f"Finalist B (`{fsel['finalist_b_rate_tag']}`)", seed11_res["finalist_B_horizons"]),
    ]:
        for r_num in (27, 54, 108, 216):
            rk = f"r{r_num}"
            hd = fh_dict[rk]
            q_cal, h_cal, m_cal_v = hd["deployed_q"]["cal_1024"]["nll"], hd["exact_history_h"]["cal_1024"]["nll"], hd["live_m"]["cal_1024"]["nll"]
            q_cur, h_cur, m_cur_v = hd["deployed_q"]["curve_1928"]["nll"], hd["exact_history_h"]["curve_1928"]["nll"], hd["live_m"]["curve_1928"]["nll"]
            q_hld, h_hld, m_hld_v = hd["deployed_q"]["heldout_2048"]["nll"], hd["exact_history_h"]["heldout_2048"]["nll"], hd["live_m"]["heldout_2048"]["nll"]
            lines.append(
                f"| {fin_lbl} | `r={r_num}` | `{hd['charged_wall_sec']:.2f}` | `{q_cal:.6f}` / `{h_cal:.6f}` / `{m_cal_v:.6f}` | `{q_cur:.6f}` / `{h_cur:.6f}` / `{m_cur_v:.6f}` | `{q_hld:.6f}` / `{h_hld:.6f}` / `{m_hld_v:.6f}` | `{q_cur - h_cur:+.6f}` | `{q_hld - h_hld:+.6f}` |"
            )
    lines.append("")

    lines.append("### 5.2 Continued DE (`D1`) and Throughput-Bounded DE History (`D2`) Candidate Checkpoints")
    lines.append("")
    lines.append("| Competitor Family | Checkpoint Candidate | Time (s) | `cal_1024` NLL | `curve_1928` NLL | `heldout_2048` NLL | Pooled Dev NLL | Selected on `cal_1024`? |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for k_c in ["uniform_epoch_6", "uniform_epoch_12", "uniform_epoch_18", "uniform_epoch_24", "standard_per_member_cal_selected"]:
        cd = dev_sc["D1_all_candidates"][k_c]
        is_sel = "**YES**" if k_c == d1_11_res["selected_tag"] else "no"
        lines.append(
            f"| `D1` (Continued DE) | `{k_c}` | `{cd['elapsed_sec']:.2f}` | `{cd['cal_1024']['nll']:.6f}` | `{cd['curve_1928']['nll']:.6f}` | `{cd['heldout_2048']['nll']:.6f}` | `{cd['pooled_curve_plus_heldout']['nll']:.6f}` | {is_sel} |"
        )
    for k_c, cd in dev_sc["D2_all_horizons"].items():
        ds = cd["dev_scores"]
        is_sel = "**YES**" if k_c == d2_11_res["selected_key"] else "no"
        lines.append(
            f"| `D2` (DE History, `{d2_11_res['fitted_de_steps_per_member']}` steps) | `{k_c}` | `{cd['elapsed_sec']:.2f}` | `{ds['cal_1024']['nll']:.6f}` | `{ds['curve_1928']['nll']:.6f}` | `{ds['heldout_2048']['nll']:.6f}` | `{ds['pooled_curve_plus_heldout']['nll']:.6f}` | {is_sel} |"
        )
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 6: Futility Screen & Confirmation Status (§6.3, §6.4, §7)
    # ------------------------------------------------------------------------
    lines.append("## 6. Section 6.3 Cheap Futility Screen & Confirmation Gate Status")
    lines.append("")
    lines.append(f"- **Condition 1 (`L_pool(EFP) < min(L_pool(D0), L_pool(D1), L_pool(D2))`)**:")
    lines.append(f"  - `L_pool(EFP)` = `{fut['efp_pooled_nll']:.6f}`")
    lines.append(f"  - `L_pool(D0)` = `{fut['d0_pooled_nll']:.6f}` (`beats_D0_pooled = {fut['beats_d0_pooled']}`)")
    lines.append(f"  - `L_pool(D1)` = `{fut['d1_pooled_nll']:.6f}` (`beats_D1_pooled = {fut['beats_d1_pooled']}`)")
    lines.append(f"  - `L_pool(D2)` = `{fut['d2_pooled_nll']:.6f}` (`beats_D2_pooled = {fut['beats_d2_pooled']}`)")
    lines.append(f"- **Condition 2 (`L_heldout_2048(EFP) < L_heldout_2048(D0)`)**:")
    lines.append(f"  - `L_heldout_2048(EFP)` = `{fut['efp_heldout_2048_nll']:.6f}` vs `L_heldout_2048(D0)` = `{fut['d0_heldout_2048_nll']:.6f}` (`beats_D0_heldout_2048 = {fut['beats_d0_heldout_2048']}`)")
    lines.append(f"- **Gate Decision**: **`{'PASSED' if fut['gate_passed'] else 'STOPPED AT DEVELOPMENT'}`** (Winning DE action: **`{win_de}`**).")
    if fresh_test_res.get("stopping_reason"):
        lines.append(f"- **Protocol Enforcement**: {fresh_test_res['stopping_reason']}")
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 7: One-Paragraph Attribution (§8)
    # ------------------------------------------------------------------------
    lines.append("## 7. Mechanistic Attribution (§8 Required Single-Paragraph Attribution)")
    lines.append("")
    attribution_paragraph = (
        f"Across the seed-11 development panels (`curve_1928` and `heldout_2048`), decomposing the gap between the "
        f"`cal_1024`-locked 8-network per-lineage EFP predictor (`{lock_c['finalist_id']}`, `{lock_c['rate_tag']}`, "
        f"`{lock_c['round_key']}`, pooled NLL `{fut['efp_pooled_nll']:.6f}`) and the three Deep Ensemble baselines "
        f"(`D0` pooled NLL `{fut['d0_pooled_nll']:.6f}`, `D1` pooled NLL `{fut['d1_pooled_nll']:.6f}`, and `D2` pooled "
        f"NLL `{fut['d2_pooled_nll']:.6f}`) isolates the exact contribution of all three candidate mechanisms: "
        f"(a) **live PrO particle dynamics (`G` vs `H`)**: at the locked checkpoint `{lock_c['round_key']}`, the live "
        f"particle bank $m_t^+$ incurs harm exceeding gain on both development splits (`curve_1928` $G = {locked_live_curve['G']:.6f}$, "
        f"$H = {locked_live_curve['H']:.6f}$, $\\Delta L(m_t^+) = H - G = {locked_live_curve['H_minus_G']:+.6f}$; "
        f"`heldout_2048` $G = {locked_live_held['G']:.6f}$, $H = {locked_live_held['H']:.6f}$, "
        f"$\\Delta L(m_t^+) = {locked_live_held['H_minus_G']:+.6f}$), and by round 216 live particle movement degrades "
        f"standalone NLL further as stochastic Langevin steps perturb the warm modes (`Finalist B` r216 live `curve_1928` "
        f"$\\Delta L = {fin_b_r216['live_m']['curve_1928']['H_minus_G']:+.6f}$, `heldout_2048` "
        f"$\\Delta L = {fin_b_r216['live_m']['heldout_2048']['H_minus_G']:+.6f}$), whereas trajectory averaging in probability "
        f"space ($h_t$) cancels part of the per-example variance (`Finalist B` r216 exact history $L(h_{{216}}) = "
        f"{fin_b_r216['exact_history_h']['curve_1928']['nll']:.6f}$ on `curve_1928` and "
        f"`{fin_b_r216['exact_history_h']['heldout_2048']['nll']:.6f}` on `heldout_2048`); "
        f"(b) **8-network history projection error ($L(q) - L(h)$)**: compressing the 216-round trajectory into a single "
        f"8-network weight-space bank $\\phi$ introduces a positive projection penalty relative to the exact probability-space "
        f"history $h_t$ as step size and horizon grow (at `{lock_c['round_key']}`, $L(q) - L(h) = "
        f"{locked_q_curve['nll'] - locked_h_curve['nll']:+.6f}$ on `curve_1928` and "
        f"`{locked_q_held['nll'] - locked_h_held['nll']:+.6f}` on `heldout_2048`, rising at r216 on `Finalist B` to "
        f"`{fin_b_r216['deployed_q']['curve_1928']['nll'] - fin_b_r216['exact_history_h']['curve_1928']['nll']:+.6f}` on "
        f"`curve_1928` and `{fin_b_r216['deployed_q']['heldout_2048']['nll'] - fin_b_r216['exact_history_h']['heldout_2048']['nll']:+.6f}` "
        f"on `heldout_2048`), because weight interpolation plus 1-step SGD projection cannot represent a convex combination "
        f"of nonlinear network functions along a noisy trajectory without function-spaceJensen loss; and "
        f"(c) **competitor DE efficiency (`D1` and `D2`)**: plain continued DE (`D1`) and DE history averaging (`D2`) "
        f"already capture larger or comparable gains within the same hardware budget (`D1` achieves pooled NLL "
        f"`{fut['d1_pooled_nll']:.6f}` and `D2` achieves `{fut['d2_pooled_nll']:.6f}` vs `D0`'s `{fut['d0_pooled_nll']:.6f}`), "
        f"and even in exact unprojected probability space (`Section 3`), 24-epoch DE continuation history (`{sde_24['history_hT']['curve_1928']['nll']:.6f}` / "
        f"`{sde_24['history_hT']['heldout_2048']['nll']:.6f}`) matches or outperforms exact every-round W5 EFP history "
        f"(`{w5_s1['every_endpoint_history_hT']['curve_1928']['nll']:.6f}` / `{w5_s1['every_endpoint_history_hT']['heldout_2048']['nll']:.6f}`)."
    )
    lines.append(attribution_paragraph)
    lines.append("")

    # ------------------------------------------------------------------------
    # Section 8: Figures & Resource Ledger
    # ------------------------------------------------------------------------
    lines.append("## 8. Generated Figures & Artifact Paths")
    lines.append("")
    lines.append(f"- **Main Development Curve (NLL vs Charged Seconds)**: `{fig1_path}`")
    lines.append(f"- **5-Rate Pilot Bracket Movement & Projection Error**: `{fig2_path}`")
    lines.append(f"- **Saved Per-Example Development Loss Arrays**: `{fut['per_example_nll_path']}`")
    lines.append(f"- **Read-Only Pre-Run Manifest**: `results/nn/final_de_experiment/manifest_readonly.json`")
    lines.append("")

    report_text = "\n".join(lines) + "\n"
    report_main_path = results_dir / "final_de_experiment_report.md"
    report_main_path.write_text(report_text, encoding="utf-8")
    report_copy_path.write_text(report_text, encoding="utf-8")

    return {
        "fig_dev_nll_vs_seconds": str(fig1_path),
        "fig_pilot_5rates_movement_and_projection": str(fig2_path),
        "report_main_path": str(report_main_path),
        "report_copy_path": str(report_copy_path),
    }


def run_full_final_de_experiment(
    results_dir: Path = FINAL_EXP_RESULTS_DIR,
    snapshots_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    figures_dir: Path = FINAL_EXP_FIGURES_DIR,
    report_copy_path: Path = FINAL_EXP_REPORT_COPY,
    force: bool = False,
) -> Dict[str, Any]:
    """Run the complete Final EFP vs Continued DE experiment (§1–§8)."""
    t_total0 = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Commit read-only manifest before opening any new scores (§2)
    manifest = write_readonly_manifest(results_dir=results_dir)
    print(f"[Manifest] Read-only manifest verified at {results_dir / 'manifest_readonly.json'}")

    # 2. Section 3 Historical W5 signal check & 0.1899 reconciliation
    sec3_res = run_section3_historical_w5_check(results_dir=results_dir, seed=11, force=force)

    # 3. Section 4 & 4a Pre-scaling fixture verification & Controls 1 & 2
    sec4_res = run_section4_fixtures_and_controls(results_dir=results_dir, seed=11, force=force)

    # 4. Section 5 Warm initializer (D0), Continued DE (D1), and DE History (D2) on Seed 11
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    warm11_info = prepare_or_load_warm_initializer_for_seed(
        arch=arch, splits=splits, seed=11, snapshots_dir=snapshots_dir, force=force
    )
    m0_cal_11 = evaluate_bank_full_probs(arch, warm11_info["selected_members"], splits.cal_1024_x, splits.cal_1024_y)
    m0_aud_11 = evaluate_bank_full_probs(arch, warm11_info["selected_members"], splits.audit_256_x, splits.audit_256_y)

    print("\n=== [Section 5] Running D1 (24-Epoch Continued DE) and D2 (DE History) on Seed 11 ===")
    d1_11_res = run_d1_continuation_for_seed(
        arch=arch,
        splits=splits,
        warm_info=warm11_info,
        m0_cal=m0_cal_11,
        m0_audit=m0_aud_11,
        seed=11,
        snapshots_dir=snapshots_dir,
    )
    print(
        f"  [D1 Seed 11] B_11 = {d1_11_res['B_s_sec']:.2f}s (compile={d1_11_res['compile_sec']:.2f}s), "
        f"selected='{d1_11_res['selected_tag']}', cal_1024 NLL={d1_11_res['candidates_cal_1024'][d1_11_res['selected_tag']]['nll']:.6f}"
    )

    d2_11_res = run_d2_continuation_and_history_for_seed(
        arch=arch,
        splits=splits,
        warm_info=warm11_info,
        m0_cal=m0_cal_11,
        m0_audit=m0_aud_11,
        B_s_sec=float(d1_11_res["B_s_sec"]),
        seed=11,
        alpha=ALPHA_TWO_PASS,
        tag_suffix="2pass_halflife",
        snapshots_dir=snapshots_dir,
    )
    print(
        f"  [D2 Seed 11] wall = {d2_11_res['d2_wall_sec']:.2f}s (fitted_steps={d2_11_res['fitted_de_steps_per_member']}), "
        f"selected='{d2_11_res['selected_key']}', cal_1024 NLL={d2_11_res['selected_meta']['cal_nll']:.6f}"
    )

    # 5. Section 4b & 6.1–6.3: 5-Rate Pilot Bracket, Finalists A & B, Selection, and Seed-11 Futility Screen
    seed11_res = run_seed11_pilot_and_selection(
        arch=arch,
        splits=splits,
        warm_info=warm11_info,
        d1_res=d1_11_res,
        d2_res=d2_11_res,
        m0_audit=m0_aud_11,
        m0_cal=m0_cal_11,
        results_dir=results_dir,
        snapshots_dir=snapshots_dir,
        seed=11,
        force=force,
    )

    # 6. Section 6.4 & 7: Conditional Fresh Seeds & Confirmatory Test
    fresh_test_res = run_fresh_seeds_and_confirmatory_test(
        arch=arch,
        splits=splits,
        seed11_res=seed11_res,
        results_dir=results_dir,
        snapshots_dir=snapshots_dir,
        force=force,
    )

    # 7. Section 8: Plots and Final Markdown Report
    artifacts = generate_final_experiment_plots_and_report(
        manifest=manifest,
        sec3_res=sec3_res,
        sec4_res=sec4_res,
        warm11_info=warm11_info,
        d1_11_res=d1_11_res,
        d2_11_res=d2_11_res,
        seed11_res=seed11_res,
        fresh_test_res=fresh_test_res,
        figures_dir=figures_dir,
        results_dir=results_dir,
        report_copy_path=report_copy_path,
    )

    summary_out = {
        "project_classification": fresh_test_res["project_classification"],
        "winning_de_action": fresh_test_res.get(
            "winning_de_action", seed11_res["futility_screen_seed11"]["winning_de_action"]
        ),
        "test_10000_sealed": fresh_test_res["test_10000_sealed"],
        "total_wall_time_sec": time.perf_counter() - t_total0,
        "artifacts": artifacts,
    }
    save_json_atomic(summary_out, results_dir / "final_experiment_master_summary.json")
    print(
        f"\n=== Final EFP Experiment Complete in {summary_out['total_wall_time_sec']:.1f}s ===\n"
        f"  Classification: {summary_out['project_classification']}\n"
        f"  Winning Action: {summary_out['winning_de_action']}\n"
        f"  test_10000 Sealed: {summary_out['test_10000_sealed']}\n"
        f"  Report: {artifacts['report_main_path']}"
    )
    return summary_out
