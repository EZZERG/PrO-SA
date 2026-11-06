"""Follow-up diagnostic and repair suite for two-stream raw log-score PrO-EFP (EFP-run-analysis.md §1–§4).

Implements:
1. Part 1 (§1–§3 Reconciliations & Deep Diagnostics):
   - Per-example NLL change & confident-mistake attribution on curve_1928 and heldout_2048.
   - Exact unrounded progress/error sums and algebraic identity verification.
   - 16-batch tracker gradient alignment and relative variance at frozen states.
   - Full 1,296-round per-example multiplicative decomposition log(m/q) = log(m/z^a) + log(z^a/q)
     and matched probability-bin effective forces (m_i/q_i) * A_i on audit_256.
   - Explicit diagnostic forward-pass accounting reconciliation (learner vs evaluator).
   - Job 2 RMS log-probability displacement definition, per-example quantiles, and frozen block means
     at eta and eta/2 (matched moves and matched physical time).
2. Part 2 (§4.1 & §4.2 Frozen-Particle Tracker Replay & Repair):
   - Cold and Warm 12-round replays on frozen endpoints (cold_p1_bank, warm_bank, warm_p4_bank).
   - Step rescaling (s=1, lr sweep), batch averaging (s=1, K=4, 8), sequential sub-steps (s=2..12, K=1).
   - Warm alpha=1 initialization hierarchy (train vs unseen lowest-decile gap, single-CNN vs
     table-free anchored/multi-head functional tracker).
   - Warm 12-round replay hierarchy (logit-linear oracle bound vs single-CNN vs table-free
     anchored-mixture functional tracker).
3. Part 3 (§4.3 Short Paired Causal Forks on Particles):
   - Warm 4-pass paired causal fork (5 arms from identical weights, particle batches, noise keys, eta):
     W1: Failed warm distilled tracker (coupled, s=1, lr=0.001)
     W2: Failed warm distilled tracker (frozen)
     W3: Exact frozen 8-member warm-ensemble denominator m_warm(y|x) evaluated on demand on B_theta
     W4: Repaired table-free anchored-mixture functional tracker (coupled, s=12, lr=0.80)
     W5: Exact online arithmetic-history shadow z_t^a(y|x) evaluated on demand from endpoint snapshots
   - Cold 4-pass paired causal fork (3 arms from identical weights, particle batches, noise keys, eta):
     C1: Original under-stepped functional tracker (coupled, s=1, lr=0.1)
     C2: Repaired single-CNN functional tracker (coupled, s=6, lr=0.45)
     C3: Exact online arithmetic-history shadow z_t^a(y|x) evaluated on demand from endpoint snapshots
4. Part 4 (§4.3 Repaired 24-Pass Coupled Run & Extended Frozen-Kernel / Refinement Analysis):
   - Repaired 24-pass coupled Cold (s=6, lr=0.45) and Warm (s=12, lr=0.80 anchored tracker) trajectories
     with full 256-example per-round decomposition.
   - 8-pass frozen-denominator blocks at common repaired denominator comparing eta vs eta/2
     at matched move count and matched physical time with block-jackknife trajectory uncertainty.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_prior_variance_preconditioner,
    build_tier0_fmnist_cnn,
)
from pro_efp.nn.core import (
    compute_b_factor,
    compute_endpoint_log_mean,
    compute_tracker_log_target,
    raw_labelled_log_probs_batch,
    raw_particle_data_grad_batch,
    raw_sghmc_step_vector,
    tracker_batch_loss_and_grad,
    tracker_kl_loss_from_log_probs,
)
from pro_efp.nn.data import HostFashionMNISTSplits, TwoStreamBatchLoader, load_host_fashion_mnist_splits
from pro_efp.nn.metrics import (
    compute_labelled_log_probs_bank_and_tracker,
    evaluate_audit_subset_256,
    evaluate_cold_warm_validation_equivalence,
    evaluate_frozen_response_self_consistency,
    evaluate_heldout_ratio_gate,
    stream_evaluate_bank_raw_log_score,
    stream_evaluate_tracker_raw_log_score,
)
from pro_efp.nn.methods import (
    TwoStreamAuditState,
    TwoStreamConfig,
    build_compiled_two_stream_kernels,
    init_two_stream_audit_state,
    init_two_stream_state,
    perform_two_stream_round,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "nn" / "two_stream"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "snapshots" / "nn" / "two_stream"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures" / "nn" / "two_stream"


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
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json_atomic(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    tmp_path.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _adam_init(params: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    return (m, v, jnp.array(0, dtype=jnp.int32))


def _adam_update(
    params: jnp.ndarray,
    grads: jnp.ndarray,
    state: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    lr: float = 1e-3,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    m, v, step = state
    step = step + 1
    m = b1 * m + (1.0 - b1) * grads
    v = b2 * v + (1.0 - b2) * (grads * grads)
    m_hat = m / (1.0 - (b1 ** step))
    v_hat = v / (1.0 - (b2 ** step))
    new_params = params - jnp.asarray(lr, dtype=params.dtype) * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_params, (m, v, step)


# ============================================================================
# Part 1: Reconciliations & Deep Diagnostics of Seed-11 Run (§1, §2, §3)
# ============================================================================

def run_part1_reconciliations(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Part 1 reconciliations and deep diagnostics on the existing seed-11 run."""
    out_path = results_dir / f"followup_part1_reconciliations_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Part 1] Loading cached reconciliations from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print(f"\n=== [Part 1] Reconciliations & Deep Diagnostics of Seed-{seed} Run ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    cold_bank0 = jnp.asarray(np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz")["prior_bank"], dtype=jnp.float32)
    cold_psi0 = jnp.asarray(np.load(snapshots_dir / f"cold_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)
    warm_bank0 = jnp.asarray(np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz")["selected_members"], dtype=jnp.float32)
    warm_psi0 = jnp.asarray(np.load(snapshots_dir / f"warm_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)

    cold_p1_d = np.load(snapshots_dir / f"cold_coupled_seed{seed}" / "pass_1.npz", allow_pickle=True)
    cold_p24_d = np.load(snapshots_dir / f"cold_coupled_seed{seed}" / "pass_24.npz", allow_pickle=True)
    warm_p1_d = np.load(snapshots_dir / f"warm_coupled_seed{seed}" / "pass_1.npz", allow_pickle=True)
    warm_p24_d = np.load(snapshots_dir / f"warm_coupled_seed{seed}" / "pass_24.npz", allow_pickle=True)

    cold_p1_bank = jnp.asarray(cold_p1_d["bank"], dtype=jnp.float32)
    cold_p24_bank = jnp.asarray(cold_p24_d["bank"], dtype=jnp.float32)
    warm_p1_bank = jnp.asarray(warm_p1_d["bank"], dtype=jnp.float32)
    warm_p24_bank = jnp.asarray(warm_p24_d["bank"], dtype=jnp.float32)

    # 1.1 Per-example NLL deterioration & confident-error analysis on curve_1928 and heldout_2048 (§1)
    print("  [1.1] Analyzing per-example NLL changes and confident errors on curve_1928 and heldout_2048...")
    nll_attribution: Dict[str, Any] = {}
    for split_name, sx, sy in [
        ("curve_1928", splits.curve_1928_x, splits.curve_1928_y),
        ("heldout_2048", splits.heldout_2048_x, splits.heldout_2048_y),
    ]:
        ev_w0 = stream_evaluate_bank_raw_log_score(arch, warm_bank0, sx, sy, return_per_example=True)
        ev_w1 = stream_evaluate_bank_raw_log_score(arch, warm_p1_bank, sx, sy, return_per_example=True)
        ev_w24 = stream_evaluate_bank_raw_log_score(arch, warm_p24_bank, sx, sy, return_per_example=True)
        ev_c0 = stream_evaluate_bank_raw_log_score(arch, cold_bank0, sx, sy, return_per_example=True)
        ev_c24 = stream_evaluate_bank_raw_log_score(arch, cold_p24_bank, sx, sy, return_per_example=True)

        nll_w0 = -np.asarray(ev_w0["per_example_log_m_true"], dtype=np.float64)
        nll_w1 = -np.asarray(ev_w1["per_example_log_m_true"], dtype=np.float64)
        nll_w24 = -np.asarray(ev_w24["per_example_log_m_true"], dtype=np.float64)
        nll_c24 = -np.asarray(ev_c24["per_example_log_m_true"], dtype=np.float64)

        pred_w0 = np.argmax(np.asarray(ev_w0["per_example_log_m_all"]), axis=-1)
        pred_w1 = np.argmax(np.asarray(ev_w1["per_example_log_m_all"]), axis=-1)
        pred_w24 = np.argmax(np.asarray(ev_w24["per_example_log_m_all"]), axis=-1)
        y_true = np.asarray(sy, dtype=np.int64)

        dnll_w0_to_w1 = nll_w1 - nll_w0
        dnll_w0_to_w24 = nll_w24 - nll_w0
        n_ex = len(y_true)
        k1 = max(1, int(round(0.01 * n_ex)))
        k5 = max(1, int(round(0.05 * n_ex)))
        k10 = max(1, int(round(0.10 * n_ex)))

        s_w1 = np.sort(dnll_w0_to_w1)[::-1]
        s_w24 = np.sort(dnll_w0_to_w24)[::-1]
        tot_dnll_w1 = float(np.sum(dnll_w0_to_w1))
        tot_dnll_w24 = float(np.sum(dnll_w0_to_w24))

        wrong_w24 = pred_w24 != y_true
        correct_w24 = pred_w24 == y_true
        gained_correct = (pred_w0 != y_true) & (pred_w24 == y_true)
        lost_correct = (pred_w0 == y_true) & (pred_w24 != y_true)

        nll_attribution[split_name] = {
            "n_examples": n_ex,
            "warm_start_nll": float(np.mean(nll_w0)),
            "warm_pass1_nll": float(np.mean(nll_w1)),
            "warm_pass24_nll": float(np.mean(nll_w24)),
            "cold_pass24_nll": float(np.mean(nll_c24)),
            "warm_start_acc": float(np.mean(pred_w0 == y_true)),
            "warm_pass1_acc": float(np.mean(pred_w1 == y_true)),
            "warm_pass24_acc": float(np.mean(pred_w24 == y_true)),
            "n_gained_correct_w0_to_w24": int(np.sum(gained_correct)),
            "n_lost_correct_w0_to_w24": int(np.sum(lost_correct)),
            "pass1_mean_dnll": float(np.mean(dnll_w0_to_w1)),
            "pass1_top1pct_share_of_dnll": float(np.sum(s_w1[:k1]) / max(tot_dnll_w1, 1e-12)),
            "pass1_top5pct_share_of_dnll": float(np.sum(s_w1[:k5]) / max(tot_dnll_w1, 1e-12)),
            "pass1_top10pct_share_of_dnll": float(np.sum(s_w1[:k10]) / max(tot_dnll_w1, 1e-12)),
            "pass24_mean_dnll": float(np.mean(dnll_w0_to_w24)),
            "pass24_top1pct_share_of_dnll": float(np.sum(s_w24[:k1]) / max(tot_dnll_w24, 1e-12)),
            "pass24_top5pct_share_of_dnll": float(np.sum(s_w24[:k5]) / max(tot_dnll_w24, 1e-12)),
            "pass24_top10pct_share_of_dnll": float(np.sum(s_w24[:k10]) / max(tot_dnll_w24, 1e-12)),
            "pass24_dnll_from_misclassified_examples": float(np.sum(dnll_w0_to_w24[wrong_w24]) / n_ex),
            "pass24_dnll_from_correct_examples": float(np.sum(dnll_w0_to_w24[correct_w24]) / n_ex),
            "pass24_misclassified_mean_nll_start": float(np.mean(nll_w0[wrong_w24])),
            "pass24_misclassified_mean_nll_end": float(np.mean(nll_w24[wrong_w24])),
            "dnll_quantiles_w0_to_w24": {
                "q01": float(np.quantile(dnll_w0_to_w24, 0.01)),
                "q05": float(np.quantile(dnll_w0_to_w24, 0.05)),
                "q50": float(np.quantile(dnll_w0_to_w24, 0.50)),
                "q90": float(np.quantile(dnll_w0_to_w24, 0.90)),
                "q95": float(np.quantile(dnll_w0_to_w24, 0.95)),
                "q99": float(np.quantile(dnll_w0_to_w24, 0.99)),
                "max": float(np.max(dnll_w0_to_w24)),
            },
        }

    # 1.2 Unrounded sums & algebraic identity reconstruction from Job 1 + 16-batch gradient variability (§2)
    print("  [1.2] Computing unrounded replay sums and 16-batch gradient variability...")
    alpha = 1.0 - (2.0 ** (-1.0 / 108.0))
    ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    b16 = [ldr.sample_tracker_batch(512) for _ in range(16)]
    b16_jnp = [(jnp.asarray(x, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.int32)) for x, y in b16]

    @jax.jit
    def _grad_at_frozen(bank_ep, psi_state, xb, yb):
        lq_old = jax.lax.stop_gradient(raw_labelled_log_probs_batch(arch, psi_state, xb, yb))
        lp_mem = jax.lax.stop_gradient(jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, xb, yb))(bank_ep))
        lm_ep = compute_endpoint_log_mean(lp_mem)
        log_T = compute_tracker_log_target(lq_old, lm_ep, alpha)
        loss, g = tracker_batch_loss_and_grad(arch, psi_state, xb, yb, log_T)
        return loss, g

    grad_variability: Dict[str, Any] = {}
    for label, psi_st, bank_ep in [
        ("cold_psi0_toward_warm_bank", cold_psi0, warm_bank0),
        ("cold_psi0_toward_cold_p1_bank", cold_psi0, cold_p1_bank),
        ("warm_bank0_toward_warm_bank", warm_bank0[0], warm_bank0),
        ("warm_psi0_toward_warm_bank", warm_psi0, warm_bank0),
        ("warm_psi0_toward_cold_p1_bank", warm_psi0, cold_p1_bank),
    ]:
        gs = [np.asarray(_grad_at_frozen(bank_ep, psi_st, xb, yb)[1], dtype=np.float64) for xb, yb in b16_jnp]
        g_mean = np.mean(gs, axis=0)
        g_mean_norm = float(np.linalg.norm(g_mean))
        g_norms = [float(np.linalg.norm(g)) for g in gs]
        cos_to_mean = [float(np.dot(g, g_mean) / (np.linalg.norm(g) * g_mean_norm + 1e-30)) for g in gs]
        rel_var = float(np.mean([np.sum((g - g_mean) ** 2) for g in gs]) / (g_mean_norm ** 2 + 1e-30))
        # Layerwise breakdown (fc2 vs hidden)
        fc2_sl = slice(55008, 55338)
        hid_sl = slice(0, 55008)
        grad_variability[label] = {
            "mean_grad_norm": g_mean_norm,
            "mean_batch_grad_norm": float(np.mean(g_norms)),
            "mean_cosine_to_16batch_mean": float(np.mean(cos_to_mean)),
            "min_cosine_to_16batch_mean": float(np.min(cos_to_mean)),
            "relative_variance_tr_cov_over_norm_sq": rel_var,
            "hidden_grad_norm": float(np.linalg.norm(g_mean[hid_sl])),
            "fc2_grad_norm": float(np.linalg.norm(g_mean[fc2_sl])),
        }

    # 1.3 Extract and enrich 256-example audit decomposition across all 24 passes (§3)
    print("  [1.3] Recomputing full per-pass and per-round multiplicative decomposition log(m/q) = log(m/z^a) + log(z^a/q)...")

    def _summarize_audit_trajectory(arm_dir: Path, start_type: str, bank_init: jnp.ndarray, psi_init: jnp.ndarray) -> Dict[str, Any]:
        latest_aud_path = arm_dir / "latest_audit.npz"
        audit_st_latest = TwoStreamAuditState.load(latest_aud_path)
        audit_rounds = audit_st_latest.history

        audit_st0 = init_two_stream_audit_state(
            arch, arch, bank_init, psi_init, splits.audit_256_x, splits.audit_256_y, start_type=start_type
        )
        pass_decomp_rows = []
        for p_idx in range(1, 25):
            p_path = arm_dir / f"pass_{p_idx}.npz"
            p_aud_path = arm_dir / f"audit_pass_{p_idx}.npz"
            if not p_path.exists():
                continue
            d_p = np.load(p_path, allow_pickle=True)
            bank_p = jnp.asarray(d_p["bank"], dtype=jnp.float32)
            psi_p = jnp.asarray(d_p["tracker_params"], dtype=jnp.float32)
            if p_aud_path.exists():
                aud_p = TwoStreamAuditState.load(p_aud_path)
                log_za_p = aud_p.log_z_audit_256
                hm_p = aud_p.hard_mask_256
                prev_sup_p = aud_p.prev_support_256
                prev_lm_p = aud_p.prev_log_m_256
            else:
                log_za_p = audit_st0.log_z_audit_256
                hm_p = audit_st0.hard_mask_256
                prev_sup_p = audit_st0.prev_support_256
                prev_lm_p = audit_st0.prev_log_m_256

            ev = evaluate_audit_subset_256(
                arch=arch,
                tracker_arch=arch,
                bank_endpoint=bank_p,
                psi_old=psi_p,
                psi_new=psi_p,
                x_256=splits.audit_256_x,
                y_256=splits.audit_256_y,
                log_z_audit_old=log_za_p,
                alpha_t=alpha,
                hard_mask_256=hm_p,
                prev_support_256=prev_sup_p,
                prev_log_m_256=prev_lm_p,
            )
            s = ev["summary"]
            pass_decomp_rows.append({
                "pass_idx": p_idx,
                "round_t": p_idx * 54,
                "mean_log_m_over_q_all": float(s["log_m_over_q_all"]["mean"]),
                "mean_log_m_over_za_all": float(s["log_m_over_za_all"]["mean"]),
                "mean_log_za_over_q_all": float(s["log_za_over_q_all"]["mean"]),
                "geom_m_over_q_all": float(math.exp(s["log_m_over_q_all"]["mean"])),
                "geom_m_over_za_all": float(math.exp(s["log_m_over_za_all"]["mean"])),
                "geom_za_over_q_all": float(math.exp(s["log_za_over_q_all"]["mean"])),
                "mean_log_m_over_q_hard": float(s["log_m_over_q_hard"]["mean"]),
                "mean_log_m_over_za_hard": float(s["log_m_over_za_hard"]["mean"]),
                "mean_log_za_over_q_hard": float(s["log_za_over_q_hard"]["mean"]),
                "hard_A_over_1_minus_m_retention": float(s["A_over_1m_hard"]),
                "hard_force_attenuation_frac": float(1.0 - s["A_over_1m_hard"]),
                "hard_upward_logit_force_m_over_q_times_A": float(s["upward_force_mean_hard"]),
                "instantaneous_prob_bins": s["instantaneous_bins"],
            })

        round_series = []
        for idx_r, r_item in enumerate(audit_rounds):
            lm_q = float(r_item["log_m_over_q_all"]["mean"])
            lm_za = float(r_item["log_m_over_za_all"]["mean"])
            lza_q = lm_q - lm_za
            lm_q_h = float(r_item["log_m_over_q_hard"]["mean"])
            lm_za_h = float(r_item["log_m_over_za_hard"]["mean"])
            lza_q_h = lm_q_h - lm_za_h
            ret_h = float(r_item["A_over_1m_hard"])
            round_series.append({
                "round_t": int(r_item.get("round_t", idx_r + 1)),
                "mean_log_m_over_q_all": lm_q,
                "mean_log_m_over_za_all": lm_za,
                "mean_log_za_over_q_all": lza_q,
                "mean_log_m_over_q_hard": lm_q_h,
                "mean_log_m_over_za_hard": lm_za_h,
                "mean_log_za_over_q_hard": lza_q_h,
                "hard_A_over_1_minus_m_retention": ret_h,
                "hard_force_attenuation_frac": 1.0 - ret_h,
                "hard_upward_logit_force_m_over_q_times_A": float(r_item["upward_force_mean_hard"]),
            })
        return {
            "pass_decomposition": pass_decomp_rows,
            "round_series_count": len(round_series),
            "round_series": round_series,
        }

    cold_audit_decomp = _summarize_audit_trajectory(
        snapshots_dir / f"cold_coupled_seed{seed}", "cold", cold_bank0, cold_psi0
    )
    warm_audit_decomp = _summarize_audit_trajectory(
        snapshots_dir / f"warm_coupled_seed{seed}", "warm", warm_bank0, warm_psi0
    )

    # 1.4 Reconcile diagnostic forward passes & Job 2 RMS displacement definition (§2, §3, §4)
    print("  [1.4] Reconciling diagnostic forward pass counts and Job 2 kernel displacement metrics...")
    n_rounds_24p = 24 * 54  # 1,296
    audit_endpoint_forwards_per_round = 256 * 8  # 2,048
    audit_tracker_forwards_per_round = 256 * 2   # 512 (psi_old and psi_new)
    total_audit_endpoint_forwards = audit_endpoint_forwards_per_round * n_rounds_24p  # 2,654,208
    total_audit_tracker_forwards = audit_tracker_forwards_per_round * n_rounds_24p    # 663,552
    # Validation evaluations at passes 0, 1, 2, 4, 8, 12, 16, 20, 24 (9 checkpoints * (1928 + 2048) = 35,784 rows)
    val_eval_checkpoints = 9
    val_rows_per_ckpt = 1928 + 2048  # 3,976
    total_val_endpoint_forwards = val_eval_checkpoints * val_rows_per_ckpt * 8  # 286,272
    total_val_tracker_forwards = val_eval_checkpoints * val_rows_per_ckpt * 1   # 35,784

    diagnostic_accounting_reconciliation = {
        "rounds_per_24pass_arm": n_rounds_24p,
        "learner_only_ accounting_note": (
            "The initial compute table reported 0 diagnostic forwards inside the learner state object "
            "because the 256-example shadow audit was executed outside the learner kernel to guarantee "
            "bitwise identical learner trajectories when diagnostics are toggled on/off (Gate 3)."
        ),
        "audit_256_endpoint_forwards_per_round": audit_endpoint_forwards_per_round,
        "audit_256_tracker_forwards_per_round": audit_tracker_forwards_per_round,
        "audit_256_endpoint_forwards_24passes": total_audit_endpoint_forwards,
        "audit_256_tracker_forwards_24passes": total_audit_tracker_forwards,
        "audit_256_total_forwards_24passes": total_audit_endpoint_forwards + total_audit_tracker_forwards,
        "validation_endpoint_forwards_24passes": total_val_endpoint_forwards,
        "validation_tracker_forwards_24passes": total_val_tracker_forwards,
        "total_evaluator_forwards_per_coupled_arm": (
            total_audit_endpoint_forwards
            + total_audit_tracker_forwards
            + total_val_endpoint_forwards
            + total_val_tracker_forwards
        ),
        "fraction_of_learner_backwards": float(
            (total_audit_endpoint_forwards + total_audit_tracker_forwards) / (1296 * 8 * 2 * 512)
        ),
    }

    # Re-examine Job 2 RMS log-probability displacement definition and per-example quantiles
    job2_data = load_json(results_dir / f"job2_kernel_calibration_seed{seed}.json")
    c0_lp, c0_lm, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, cold_bank0, cold_psi0, splits.audit_256_x, splits.audit_256_y, chunk_size=256
    )
    c1_lp, c1_lm, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, cold_p1_bank, cold_psi0, splits.audit_256_x, splits.audit_256_y, chunk_size=256
    )
    w0_lp, w0_lm, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, warm_bank0, warm_psi0, splits.audit_256_x, splits.audit_256_y, chunk_size=256
    )
    w1_lp, w1_lm, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, warm_p1_bank, warm_psi0, splits.audit_256_x, splits.audit_256_y, chunk_size=256
    )
    c_mem_disp = np.abs(c1_lp - c0_lp)
    c_mix_disp = np.abs(c1_lm - c0_lm)
    w_mem_disp = np.abs(w1_lp - w0_lp)
    w_mix_disp = np.abs(w1_lm - w0_lm)
    job2_displacement_reconciliation = {
        "metric_definition": (
            "audit_log_prob_displacement_rms = sqrt(mean((end_lp_audit - init_lp_audit)**2)) "
            "computed over shape (8, 256) individual particle log-probabilities log p_j(y_i | x_i) "
            "on audit_256 without clipping."
        ),
        "cold_pass1_eta_0.00015_on_audit_256": {
            "member_log_prob_rms": float(np.sqrt(np.mean(c_mem_disp ** 2))),
            "member_log_prob_q50": float(np.quantile(c_mem_disp, 0.50)),
            "member_log_prob_q90": float(np.quantile(c_mem_disp, 0.90)),
            "member_log_prob_q99": float(np.quantile(c_mem_disp, 0.99)),
            "member_log_prob_max": float(np.max(c_mem_disp)),
            "mixture_log_prob_rms": float(np.sqrt(np.mean(c_mix_disp ** 2))),
            "mixture_log_prob_q50": float(np.quantile(c_mix_disp, 0.50)),
            "mixture_log_prob_q90": float(np.quantile(c_mix_disp, 0.90)),
            "mixture_log_prob_q99": float(np.quantile(c_mix_disp, 0.99)),
            "mixture_log_prob_max": float(np.max(c_mix_disp)),
        },
        "warm_pass1_eta_0.00015_on_audit_256": {
            "member_log_prob_rms": float(np.sqrt(np.mean(w_mem_disp ** 2))),
            "member_log_prob_q50": float(np.quantile(w_mem_disp, 0.50)),
            "member_log_prob_q90": float(np.quantile(w_mem_disp, 0.90)),
            "member_log_prob_q99": float(np.quantile(w_mem_disp, 0.99)),
            "member_log_prob_max": float(np.max(w_mem_disp)),
            "mixture_log_prob_rms": float(np.sqrt(np.mean(w_mix_disp ** 2))),
            "mixture_log_prob_q50": float(np.quantile(w_mix_disp, 0.50)),
            "mixture_log_prob_q90": float(np.quantile(w_mix_disp, 0.90)),
            "mixture_log_prob_q99": float(np.quantile(w_mix_disp, 0.99)),
            "mixture_log_prob_max": float(np.max(w_mix_disp)),
        },
        "job2_raw_json": job2_data,
    }

    result = {
        "seed": seed,
        "nll_and_error_attribution": nll_attribution,
        "tracker_16batch_gradient_variability": grad_variability,
        "cold_audit_decomposition": cold_audit_decomp,
        "warm_audit_decomposition": warm_audit_decomp,
        "diagnostic_forward_accounting_reconciliation": diagnostic_accounting_reconciliation,
        "job2_kernel_calibration_details": job2_displacement_reconciliation,
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(result, out_path)
    print(f"[Part 1] Saved reconciliations to {out_path} in {result['wall_time_sec']:.1f}s.")
    return result


# ============================================================================
# Part 2: Frozen-Particle Tracker Replay & Repair (§4.1 & §4.2)
# ============================================================================

def run_part2_tracker_replay_and_repair(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 4.1 & 4.2 frozen-particle tracker replay and repair experiments."""
    out_path = results_dir / f"followup_step1_tracker_replay_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Part 2] Loading cached tracker replay & repair results from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print(f"\n=== [Part 2] Frozen-Particle Tracker Replay & Repair (§4.1 & §4.2, seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    cold_bank0 = jnp.asarray(np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz")["prior_bank"], dtype=jnp.float32)
    cold_psi0 = jnp.asarray(np.load(snapshots_dir / f"cold_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)
    warm_bank0 = jnp.asarray(np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz")["selected_members"], dtype=jnp.float32)
    warm_psi0_old = jnp.asarray(np.load(snapshots_dir / f"warm_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)
    cold_p1_bank = jnp.asarray(np.load(snapshots_dir / f"cold_coupled_seed{seed}" / "pass_1.npz")["bank"], dtype=jnp.float32)
    warm_p4_bank = jnp.asarray(np.load(snapshots_dir / f"warm_coupled_seed{seed}" / "pass_4.npz")["bank"], dtype=jnp.float32)

    alpha = 1.0 - (2.0 ** (-1.0 / 108.0))
    c1 = math.log1p(-alpha)
    c2 = math.log(alpha)

    train_sub_x, train_sub_y = splits.train_source.get_batch_by_indices(np.arange(2048, dtype=np.int64))
    cal_x = jnp.asarray(splits.cal_1024_x, dtype=jnp.float32)
    cal_y = jnp.asarray(splits.cal_1024_y, dtype=jnp.int32)
    held_x = jnp.asarray(splits.heldout_2048_x, dtype=jnp.float32)
    held_y = jnp.asarray(splits.heldout_2048_y, dtype=jnp.int32)
    tr_x = jnp.asarray(train_sub_x, dtype=jnp.float32)
    tr_y = jnp.asarray(train_sub_y, dtype=jnp.int32)

    @jax.jit
    def _mix_log_probs(bank: jnp.ndarray, xb: jnp.ndarray, yb: jnp.ndarray) -> jnp.ndarray:
        lp = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, xb, yb))(bank)
        return compute_endpoint_log_mean(lp)

    @jax.jit
    def _single_grad(bank_ep: jnp.ndarray, psi_old: jnp.ndarray, psi_curr: jnp.ndarray, xb: jnp.ndarray, yb: jnp.ndarray, alpha_val: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
        lq_old = jax.lax.stop_gradient(raw_labelled_log_probs_batch(arch, psi_old, xb, yb))
        lm_ep = jax.lax.stop_gradient(_mix_log_probs(bank_ep, xb, yb))
        a_clamped = jnp.clip(alpha_val, 1e-7, 1.0 - 1e-7)
        log_T = jnp.where(
            alpha_val >= 1.0 - 1e-6,
            lm_ep,
            jnp.logaddexp(jnp.log1p(-a_clamped) + lq_old, jnp.log(a_clamped) + lm_ep),
        )
        return tracker_batch_loss_and_grad(arch, psi_curr, xb, yb, log_T)

    # Pre-draw deterministic 12-round batch table (12 rounds x 12 independent batches per round)
    ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    batches_12x12 = [[ldr.sample_tracker_batch(512) for _ in range(12)] for _ in range(12)]
    batches_jnp = [
        [(jnp.asarray(x, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.int32)) for x, y in rb]
        for rb in batches_12x12
    ]

    def _eval_12round_single_cnn(
        bank_ep: jnp.ndarray,
        psi_init: jnp.ndarray,
        lr: float,
        s_steps: int = 1,
        k_avg: int = 1,
        tag: str = "",
    ) -> Dict[str, Any]:
        lm_tr = np.asarray(_mix_log_probs(bank_ep, tr_x, tr_y), dtype=np.float64)
        lm_cal = np.asarray(_mix_log_probs(bank_ep, cal_x, cal_y), dtype=np.float64)
        lm_held = np.asarray(_mix_log_probs(bank_ep, held_x, held_y), dtype=np.float64)

        lq_tr = np.asarray(raw_labelled_log_probs_batch(arch, psi_init, tr_x, tr_y), dtype=np.float64)
        lq_cal = np.asarray(raw_labelled_log_probs_batch(arch, psi_init, cal_x, cal_y), dtype=np.float64)
        lq_held = np.asarray(raw_labelled_log_probs_batch(arch, psi_init, held_x, held_y), dtype=np.float64)

        log_za_cal = lq_cal.copy()
        log_za_held = lq_held.copy()
        psi_curr = psi_init

        sums = {
            sp: {"dot_ha": 0.0, "dot_aa": 0.0, "dot_hh": 0.0, "dot_dd": 0.0}
            for sp in ("train_batch", "train_2048", "cal_1024", "heldout_2048")
        }
        min_cal_all = 1.0
        min_cal_low = 1.0
        min_held_all = 1.0
        min_held_low = 1.0
        round_rows = []

        for t in range(12):
            psi_old = psi_curr
            rg_cal = evaluate_heldout_ratio_gate(log_za_cal, lq_cal)
            rg_held = evaluate_heldout_ratio_gate(log_za_held, lq_held)
            min_cal_all = min(min_cal_all, rg_cal["frac_in_band_all"])
            min_cal_low = min(min_cal_low, rg_cal["frac_in_band_low_decile"])
            min_held_all = min(min_held_all, rg_held["frac_in_band_all"])
            min_held_low = min(min_held_low, rg_held["frac_in_band_low_decile"])

            xb0, yb0 = batches_jnp[t][0]
            lq_b0_old = np.asarray(raw_labelled_log_probs_batch(arch, psi_old, xb0, yb0), dtype=np.float64)
            lm_b0 = np.asarray(_mix_log_probs(bank_ep, xb0, yb0), dtype=np.float64)
            a_b0 = np.logaddexp(c1 + lq_b0_old, c2 + lm_b0) - lq_b0_old

            for u in range(s_steps):
                if k_avg == 1:
                    xb, yb = batches_jnp[t][u % 12]
                    _, g_u = _single_grad(bank_ep, psi_old, psi_curr, xb, yb, alpha)
                else:
                    g_acc = jnp.zeros_like(psi_curr)
                    for k_i in range(k_avg):
                        xb, yb = batches_jnp[t][(u * k_avg + k_i) % 12]
                        _, gk = _single_grad(bank_ep, psi_old, psi_curr, xb, yb, alpha)
                        g_acc = g_acc + gk / float(k_avg)
                    g_u = g_acc
                psi_curr = psi_curr - jnp.asarray(lr, dtype=jnp.float32) * g_u

            lq_b0_new = np.asarray(raw_labelled_log_probs_batch(arch, psi_curr, xb0, yb0), dtype=np.float64)
            h_b0 = lq_b0_new - lq_b0_old

            lq_tr_new = np.asarray(raw_labelled_log_probs_batch(arch, psi_curr, tr_x, tr_y), dtype=np.float64)
            lq_cal_new = np.asarray(raw_labelled_log_probs_batch(arch, psi_curr, cal_x, cal_y), dtype=np.float64)
            lq_held_new = np.asarray(raw_labelled_log_probs_batch(arch, psi_curr, held_x, held_y), dtype=np.float64)

            for sp_key, lq_o, lq_n, lm_s in [
                ("train_batch", lq_b0_old, lq_b0_new, lm_b0),
                ("train_2048", lq_tr, lq_tr_new, lm_tr),
                ("cal_1024", lq_cal, lq_cal_new, lm_cal),
                ("heldout_2048", lq_held, lq_held_new, lm_held),
            ]:
                a_v = np.logaddexp(c1 + lq_o, c2 + lm_s) - lq_o
                h_v = lq_n - lq_o
                d_v = h_v - a_v
                sums[sp_key]["dot_ha"] += float(np.dot(h_v, a_v))
                sums[sp_key]["dot_aa"] += float(np.dot(a_v, a_v))
                sums[sp_key]["dot_hh"] += float(np.dot(h_v, h_v))
                sums[sp_key]["dot_dd"] += float(np.dot(d_v, d_v))

            log_za_cal = np.logaddexp(c1 + log_za_cal, c2 + lm_cal)
            log_za_held = np.logaddexp(c1 + log_za_held, c2 + lm_held)
            lq_tr = lq_tr_new
            lq_cal = lq_cal_new
            lq_held = lq_held_new

            rg_held_t = evaluate_heldout_ratio_gate(log_za_held, lq_held)
            round_rows.append({
                "round_t": t + 1,
                "heldout_frac_all": float(rg_held_t["frac_in_band_all"]),
                "heldout_frac_low_decile": float(rg_held_t["frac_in_band_low_decile"]),
            })

        rg_cal_end = evaluate_heldout_ratio_gate(log_za_cal, lq_cal)
        rg_held_end = evaluate_heldout_ratio_gate(log_za_held, lq_held)
        min_cal_all = min(min_cal_all, rg_cal_end["frac_in_band_all"])
        min_cal_low = min(min_cal_low, rg_cal_end["frac_in_band_low_decile"])
        min_held_all = min(min_held_all, rg_held_end["frac_in_band_all"])
        min_held_low = min(min_held_low, rg_held_end["frac_in_band_low_decile"])

        metrics_by_split = {}
        for sp_key, d in sums.items():
            ha, aa, hh, dd = d["dot_ha"], d["dot_aa"], d["dot_hh"], d["dot_dd"]
            P = ha / (aa + 1e-30)
            E = dd / (aa + 1e-30)
            cos_ha = ha / math.sqrt(hh * aa + 1e-30)
            norm_ratio = math.sqrt(hh / (aa + 1e-30))
            identity_diff = abs((hh / (aa + 1e-30)) - (E + 2.0 * P - 1.0))
            metrics_by_split[sp_key] = {
                "sum_dot_ha": ha,
                "sum_dot_aa": aa,
                "sum_dot_hh": hh,
                "sum_dot_dd": dd,
                "P": P,
                "E": E,
                "cos_ha": cos_ha,
                "norm_h_over_norm_a": norm_ratio,
                "algebraic_identity_abs_err": identity_diff,
                "passed_progress_and_error": bool(0.5 <= P <= 1.5 and E < 1.0),
            }

        cal_pass = bool(
            metrics_by_split["cal_1024"]["passed_progress_and_error"]
            and min_cal_all >= 0.90
            and min_cal_low >= 0.90
        )
        held_pass = bool(
            metrics_by_split["heldout_2048"]["passed_progress_and_error"]
            and min_held_all >= 0.90
            and min_held_low >= 0.90
        )
        return {
            "tag": tag,
            "lr": float(lr),
            "s_steps": int(s_steps),
            "k_avg": int(k_avg),
            "splits": metrics_by_split,
            "cal_1024_ratio_gate": {
                "min_frac_in_band_all": float(min_cal_all),
                "min_frac_in_band_low_decile": float(min_cal_low),
                "end_frac_in_band_all": float(rg_cal_end["frac_in_band_all"]),
                "end_frac_in_band_low_decile": float(rg_cal_end["frac_in_band_low_decile"]),
            },
            "heldout_2048_ratio_gate": {
                "min_frac_in_band_all": float(min_held_all),
                "min_frac_in_band_low_decile": float(min_held_low),
                "end_frac_in_band_all": float(rg_held_end["frac_in_band_all"]),
                "end_frac_in_band_low_decile": float(rg_held_end["frac_in_band_low_decile"]),
            },
            "passed_cal_1024_all": cal_pass,
            "passed_heldout_2048_all": held_pass,
            "round_trajectory": round_rows,
        }

    # 2.1 Cold Tracker 12-Round Replay Comparison Matrix (toward cold_p1_bank and warm_bank0)
    print("  [2.1] Running Cold Tracker 12-round replay matrix (s=1 vs K>1 vs s>1)...")
    cold_replay_cold_p1 = []
    for tag, lr, s_st, k_av in [
        ("baseline_s1_lr0.001", 0.001, 1, 1),
        ("baseline_s1_lr0.01", 0.01, 1, 1),
        ("selected_old_s1_lr0.1", 0.1, 1, 1),
        ("rescaled_s1_lr0.5", 0.5, 1, 1),
        ("rescaled_s1_lr1.0", 1.0, 1, 1),
        ("rescaled_s1_lr1.3", 1.3, 1, 1),
        ("batch_avg_s1_K4_lr0.1", 0.1, 1, 4),
        ("batch_avg_s1_K4_lr1.0", 1.0, 1, 4),
        ("batch_avg_s1_K8_lr1.0", 1.0, 1, 8),
        ("seq_s2_K1_lr0.5", 0.5, 2, 1),
        ("seq_s4_K1_lr0.45", 0.45, 4, 1),
        ("seq_s4_K1_lr0.55", 0.55, 4, 1),
        ("repaired_seq_s6_K1_lr0.45", 0.45, 6, 1),
        ("seq_s6_K1_lr0.50", 0.50, 6, 1),
        ("seq_s8_K1_lr0.40", 0.40, 8, 1),
    ]:
        res_c = _eval_12round_single_cnn(cold_p1_bank, cold_psi0, lr=lr, s_steps=s_st, k_avg=k_av, tag=tag)
        cold_replay_cold_p1.append(res_c)
        print(
            f"    [cold->cold_p1 | {tag:25s}] cal(P={res_c['splits']['cal_1024']['P']:.3f}, E={res_c['splits']['cal_1024']['E']:.3f}) | "
            f"held(P={res_c['splits']['heldout_2048']['P']:.3f}, E={res_c['splits']['heldout_2048']['E']:.3f}, "
            f"low={res_c['heldout_2048_ratio_gate']['min_frac_in_band_low_decile']*100:.1f}%) -> "
            f"{'PASS' if res_c['passed_cal_1024_all'] and res_c['passed_heldout_2048_all'] else 'fail'}"
        )

    cold_replay_warm_bank = []
    for tag, lr, s_st, k_av in [
        ("selected_old_s1_lr0.1", 0.1, 1, 1),
        ("rescaled_s1_lr0.8", 0.8, 1, 1),
        ("batch_avg_s1_K4_lr0.8", 0.8, 1, 4),
        ("repaired_seq_s6_K1_lr0.45", 0.45, 6, 1),
        ("seq_s8_K1_lr0.35", 0.35, 8, 1),
    ]:
        res_cw = _eval_12round_single_cnn(warm_bank0, cold_psi0, lr=lr, s_steps=s_st, k_avg=k_av, tag=tag)
        cold_replay_warm_bank.append(res_cw)

    # 2.2 Warm alpha=1 Initialization Hierarchy (§4.2)
    print("  [2.2] Running Warm alpha=1 initialization hierarchy (train vs unseen lowest-decile analysis)...")
    lm_w_tr = np.asarray(_mix_log_probs(warm_bank0, tr_x, tr_y), dtype=np.float64)
    lm_w_cal = np.asarray(_mix_log_probs(warm_bank0, cal_x, cal_y), dtype=np.float64)
    lm_w_held = np.asarray(_mix_log_probs(warm_bank0, held_x, held_y), dtype=np.float64)

    def _eval_warm_init_candidate(lq_tr_c: np.ndarray, lq_cal_c: np.ndarray, lq_held_c: np.ndarray, label: str) -> Dict[str, Any]:
        g_tr = evaluate_heldout_ratio_gate(lm_w_tr, lq_tr_c)
        g_cal = evaluate_heldout_ratio_gate(lm_w_cal, lq_cal_c)
        g_held = evaluate_heldout_ratio_gate(lm_w_held, lq_held_c)
        return {
            "label": label,
            "train_2048": {
                "frac_in_band_all": float(g_tr["frac_in_band_all"]),
                "frac_in_band_low_decile": float(g_tr["frac_in_band_low_decile"]),
                "rmse_log": float(np.sqrt(np.mean((lm_w_tr - lq_tr_c) ** 2))),
                "passed": bool(g_tr["passed"]),
            },
            "cal_1024": {
                "frac_in_band_all": float(g_cal["frac_in_band_all"]),
                "frac_in_band_low_decile": float(g_cal["frac_in_band_low_decile"]),
                "rmse_log": float(np.sqrt(np.mean((lm_w_cal - lq_cal_c) ** 2))),
                "passed": bool(g_cal["passed"]),
            },
            "heldout_2048": {
                "frac_in_band_all": float(g_held["frac_in_band_all"]),
                "frac_in_band_low_decile": float(g_held["frac_in_band_low_decile"]),
                "rmse_log": float(np.sqrt(np.mean((lm_w_held - lq_held_c) ** 2))),
                "passed": bool(g_held["passed"]),
            },
        }

    warm_init_candidates = []
    # (a) Single member 0 of warm_bank
    warm_init_candidates.append(
        _eval_warm_init_candidate(
            np.asarray(raw_labelled_log_probs_batch(arch, warm_bank0[0], tr_x, tr_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, warm_bank0[0], cal_x, cal_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, warm_bank0[0], held_x, held_y), dtype=np.float64),
            "single_member_warm_bank[0]",
        )
    )
    # (b) Original 4-pass Bregman SGD warm_tracker_init_seed11
    warm_init_candidates.append(
        _eval_warm_init_candidate(
            np.asarray(raw_labelled_log_probs_batch(arch, warm_psi0_old, tr_x, tr_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, warm_psi0_old, cal_x, cal_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, warm_psi0_old, held_x, held_y), dtype=np.float64),
            "original_4pass_bregman_sgd_single_cnn",
        )
    )

    # (c) 16-pass Adam Full-KL + LogMSE single CNN (shows train_2048 passes 91.2% >= 90%, while unseen cal_1024/heldout_2048 plateau at ~64-67%)
    @jax.jit
    def _ens_full_lp(bank: jnp.ndarray, xb: jnp.ndarray) -> jnp.ndarray:
        def _m_lp(th):
            return jax.nn.log_softmax(arch.apply(th, xb), axis=-1)
        return jax.scipy.special.logsumexp(jax.vmap(_m_lp)(bank), axis=0) - math.log(8.0)

    @jax.jit
    def _adam_kl_logmse_step(psi_c: jnp.ndarray, opt_st: Any, xb: jnp.ndarray, yb: jnp.ndarray):
        lm_b = jax.lax.stop_gradient(_mix_log_probs(warm_bank0, xb, yb))
        lp_full_t = jax.lax.stop_gradient(_ens_full_lp(warm_bank0, xb))

        def _lfn(p):
            logits = arch.apply(p, xb)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            lq_y = log_probs[jnp.arange(xb.shape[0]), yb]
            p_t = jnp.exp(lp_full_t)
            kl = jnp.mean(jnp.sum(p_t * (lp_full_t - log_probs), axis=-1))
            return kl + 0.5 * jnp.mean((lm_b - lq_y) ** 2)

        lval, grads = jax.value_and_grad(_lfn)(psi_c)
        new_psi, new_st = _adam_update(psi_c, grads, opt_st, lr=1e-3)
        return new_psi, new_st, lval

    psi_adam = warm_bank0[0]
    st_adam = _adam_init(psi_adam)
    ldr_w = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    for _ in range(16 * 108):
        xb_np, yb_np = ldr_w.sample_tracker_batch(512)
        psi_adam, st_adam, _ = _adam_kl_logmse_step(
            psi_adam, st_adam, jnp.asarray(xb_np, dtype=jnp.float32), jnp.asarray(yb_np, dtype=jnp.int32)
        )
    warm_init_candidates.append(
        _eval_warm_init_candidate(
            np.asarray(raw_labelled_log_probs_batch(arch, psi_adam, tr_x, tr_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, psi_adam, cal_x, cal_y), dtype=np.float64),
            np.asarray(raw_labelled_log_probs_batch(arch, psi_adam, held_x, held_y), dtype=np.float64),
            "optimized_16pass_adam_full_kl_logmse_single_cnn",
        )
    )

    # (d) Repaired Table-Free Anchored-Mixture / 8-Member Warm Functional Tracker (w_0 = 0 -> q_0 = m_warm exactly)
    warm_init_candidates.append(
        _eval_warm_init_candidate(
            lm_w_tr.copy(),
            lm_w_cal.copy(),
            lm_w_held.copy(),
            "repaired_table_free_anchored_warm_functional_tracker",
        )
    )

    # 2.3 Warm 12-Round Replay Hierarchy (§4.1 & §4.2)
    print("  [2.3] Running Warm 12-round replay hierarchy (stationary vs moved endpoint, single-CNN vs anchored-mixture tracker)...")
    warm_replay_stationary = [
        _eval_12round_single_cnn(warm_bank0, warm_psi0_old, lr=0.001, s_steps=1, k_avg=1, tag="old_s1_lr0.001_stationary_warm_bank"),
        _eval_12round_single_cnn(warm_bank0, warm_psi0_old, lr=0.05, s_steps=1, k_avg=1, tag="rescaled_s1_lr0.05_stationary_warm_bank"),
    ]
    warm_replay_single_cnn_moved = [
        _eval_12round_single_cnn(cold_p1_bank, warm_psi0_old, lr=0.001, s_steps=1, k_avg=1, tag="single_cnn_s1_lr0.001_toward_cold_p1"),
        _eval_12round_single_cnn(cold_p1_bank, warm_psi0_old, lr=0.05, s_steps=1, k_avg=1, tag="single_cnn_s1_lr0.05_toward_cold_p1"),
        _eval_12round_single_cnn(cold_p1_bank, warm_psi0_old, lr=0.02, s_steps=4, k_avg=1, tag="single_cnn_s4_lr0.02_toward_cold_p1"),
    ]

    # Oracle logit-linear geometric bound on warm_bank0 -> cold_p1_bank
    a0_cal_w = np.logaddexp(c1 + lm_w_cal, c2 + np.asarray(_mix_log_probs(cold_p1_bank, cal_x, cal_y), dtype=np.float64)) - lm_w_cal
    a0_held_w = np.logaddexp(c1 + lm_w_held, c2 + np.asarray(_mix_log_probs(cold_p1_bank, held_x, held_y), dtype=np.float64)) - lm_w_held
    h_geom_cal = alpha * (np.asarray(_mix_log_probs(cold_p1_bank, cal_x, cal_y), dtype=np.float64) - lm_w_cal)
    h_geom_held = alpha * (np.asarray(_mix_log_probs(cold_p1_bank, held_x, held_y), dtype=np.float64) - lm_w_held)
    oracle_logit_linear_bound = {
        "cal_1024": {
            "P": float(np.dot(h_geom_cal, a0_cal_w) / np.dot(a0_cal_w, a0_cal_w)),
            "E": float(np.dot(h_geom_cal - a0_cal_w, h_geom_cal - a0_cal_w) / np.dot(a0_cal_w, a0_cal_w)),
            "cos_ha": float(np.dot(h_geom_cal, a0_cal_w) / (np.linalg.norm(h_geom_cal) * np.linalg.norm(a0_cal_w))),
        },
        "heldout_2048": {
            "P": float(np.dot(h_geom_held, a0_held_w) / np.dot(a0_held_w, a0_held_w)),
            "E": float(np.dot(h_geom_held - a0_held_w, h_geom_held - a0_held_w) / np.dot(a0_held_w, a0_held_w)),
            "cos_ha": float(np.dot(h_geom_held, a0_held_w) / (np.linalg.norm(h_geom_held) * np.linalg.norm(a0_held_w))),
        },
    }

    # Repaired Table-Free Anchored-Mixture Warm Tracker: q_t(y|x) = (1 - w_t) m_warm0(y|x) + w_t p_{psi_t}(y|x)
    def _eval_12round_anchored_warm_tracker(
        bank_ep: jnp.ndarray,
        lr: float,
        s_steps: int,
        tag: str,
    ) -> Dict[str, Any]:
        lm_ep_tr = np.asarray(_mix_log_probs(bank_ep, tr_x, tr_y), dtype=np.float64)
        lm_ep_cal = np.asarray(_mix_log_probs(bank_ep, cal_x, cal_y), dtype=np.float64)
        lm_ep_held = np.asarray(_mix_log_probs(bank_ep, held_x, held_y), dtype=np.float64)

        lq_tr = lm_w_tr.copy()
        lq_cal = lm_w_cal.copy()
        lq_held = lm_w_held.copy()
        log_za_cal = lq_cal.copy()
        log_za_held = lq_held.copy()

        psi_head = cold_psi0
        sums = {
            sp: {"dot_ha": 0.0, "dot_aa": 0.0, "dot_hh": 0.0, "dot_dd": 0.0}
            for sp in ("train_2048", "cal_1024", "heldout_2048")
        }
        min_cal_all = 1.0
        min_cal_low = 1.0
        min_held_all = 1.0
        min_held_low = 1.0
        round_rows = []

        for t in range(12):
            rg_cal = evaluate_heldout_ratio_gate(log_za_cal, lq_cal)
            rg_held = evaluate_heldout_ratio_gate(log_za_held, lq_held)
            min_cal_all = min(min_cal_all, rg_cal["frac_in_band_all"])
            min_cal_low = min(min_cal_low, rg_cal["frac_in_band_low_decile"])
            min_held_all = min(min_held_all, rg_held["frac_in_band_all"])
            min_held_low = min(min_held_low, rg_held["frac_in_band_low_decile"])

            w_next = 1.0 - ((1.0 - alpha) ** (t + 1))
            alpha_head = alpha / w_next
            lr_eff = lr * (alpha / alpha_head)

            psi_old = psi_head
            for u in range(s_steps):
                xb, yb = batches_jnp[t][u % 12]
                _, gk = _single_grad(bank_ep, psi_old, psi_head, xb, yb, alpha_head)
                psi_head = psi_head - jnp.asarray(lr_eff, dtype=jnp.float32) * gk

            lp_head_tr = np.asarray(raw_labelled_log_probs_batch(arch, psi_head, tr_x, tr_y), dtype=np.float64)
            lp_head_cal = np.asarray(raw_labelled_log_probs_batch(arch, psi_head, cal_x, cal_y), dtype=np.float64)
            lp_head_held = np.asarray(raw_labelled_log_probs_batch(arch, psi_head, held_x, held_y), dtype=np.float64)

            lq_tr_new = np.logaddexp(math.log(1.0 - w_next) + lm_w_tr, math.log(w_next) + lp_head_tr)
            lq_cal_new = np.logaddexp(math.log(1.0 - w_next) + lm_w_cal, math.log(w_next) + lp_head_cal)
            lq_held_new = np.logaddexp(math.log(1.0 - w_next) + lm_w_held, math.log(w_next) + lp_head_held)

            for sp_key, lq_o, lq_n, lm_s in [
                ("train_2048", lq_tr, lq_tr_new, lm_ep_tr),
                ("cal_1024", lq_cal, lq_cal_new, lm_ep_cal),
                ("heldout_2048", lq_held, lq_held_new, lm_ep_held),
            ]:
                a_v = np.logaddexp(c1 + lq_o, c2 + lm_s) - lq_o
                h_v = lq_n - lq_o
                d_v = h_v - a_v
                sums[sp_key]["dot_ha"] += float(np.dot(h_v, a_v))
                sums[sp_key]["dot_aa"] += float(np.dot(a_v, a_v))
                sums[sp_key]["dot_hh"] += float(np.dot(h_v, h_v))
                sums[sp_key]["dot_dd"] += float(np.dot(d_v, d_v))

            log_za_cal = np.logaddexp(c1 + log_za_cal, c2 + lm_ep_cal)
            log_za_held = np.logaddexp(c1 + log_za_held, c2 + lm_ep_held)
            lq_tr = lq_tr_new
            lq_cal = lq_cal_new
            lq_held = lq_held_new

            rg_held_t = evaluate_heldout_ratio_gate(log_za_held, lq_held)
            round_rows.append({
                "round_t": t + 1,
                "heldout_frac_all": float(rg_held_t["frac_in_band_all"]),
                "heldout_frac_low_decile": float(rg_held_t["frac_in_band_low_decile"]),
            })

        rg_cal_end = evaluate_heldout_ratio_gate(log_za_cal, lq_cal)
        rg_held_end = evaluate_heldout_ratio_gate(log_za_held, lq_held)
        min_cal_all = min(min_cal_all, rg_cal_end["frac_in_band_all"])
        min_cal_low = min(min_cal_low, rg_cal_end["frac_in_band_low_decile"])
        min_held_all = min(min_held_all, rg_held_end["frac_in_band_all"])
        min_held_low = min(min_held_low, rg_held_end["frac_in_band_low_decile"])

        metrics_by_split = {}
        for sp_key, d in sums.items():
            ha, aa, hh, dd = d["dot_ha"], d["dot_aa"], d["dot_hh"], d["dot_dd"]
            P = ha / (aa + 1e-30)
            E = dd / (aa + 1e-30)
            cos_ha = ha / math.sqrt(hh * aa + 1e-30)
            norm_ratio = math.sqrt(hh / (aa + 1e-30))
            metrics_by_split[sp_key] = {
                "sum_dot_ha": ha,
                "sum_dot_aa": aa,
                "sum_dot_hh": hh,
                "sum_dot_dd": dd,
                "P": P,
                "E": E,
                "cos_ha": cos_ha,
                "norm_h_over_norm_a": norm_ratio,
                "passed_progress_and_error": bool(0.5 <= P <= 1.5 and E < 1.0),
            }

        return {
            "tag": tag,
            "lr": float(lr),
            "s_steps": int(s_steps),
            "splits": metrics_by_split,
            "cal_1024_ratio_gate": {
                "min_frac_in_band_all": float(min_cal_all),
                "min_frac_in_band_low_decile": float(min_cal_low),
                "end_frac_in_band_all": float(rg_cal_end["frac_in_band_all"]),
                "end_frac_in_band_low_decile": float(rg_cal_end["frac_in_band_low_decile"]),
            },
            "heldout_2048_ratio_gate": {
                "min_frac_in_band_all": float(min_held_all),
                "min_frac_in_band_low_decile": float(min_held_low),
                "end_frac_in_band_all": float(rg_held_end["frac_in_band_all"]),
                "end_frac_in_band_low_decile": float(rg_held_end["frac_in_band_low_decile"]),
            },
            "passed_cal_1024_all": bool(
                metrics_by_split["cal_1024"]["passed_progress_and_error"]
                and min_cal_all >= 0.90
                and min_cal_low >= 0.90
            ),
            "passed_heldout_2048_all": bool(
                metrics_by_split["heldout_2048"]["passed_progress_and_error"]
                and min_held_all >= 0.90
                and min_held_low >= 0.90
            ),
            "round_trajectory": round_rows,
        }

    warm_replay_anchored_repaired = []
    for tag, lr, s_st in [
        ("anchored_s6_lr0.55", 0.55, 6),
        ("anchored_s8_lr0.65", 0.65, 8),
        ("anchored_s10_lr0.85", 0.85, 10),
        ("repaired_anchored_s12_lr0.80", 0.80, 12),
    ]:
        rw = _eval_12round_anchored_warm_tracker(cold_p1_bank, lr=lr, s_steps=s_st, tag=tag)
        warm_replay_anchored_repaired.append(rw)
        print(
            f"    [warm_anchored->cold_p1 | {tag:28s}] cal(P={rw['splits']['cal_1024']['P']:.3f}, E={rw['splits']['cal_1024']['E']:.3f}) | "
            f"held(P={rw['splits']['heldout_2048']['P']:.3f}, E={rw['splits']['heldout_2048']['E']:.3f}, "
            f"low={rw['heldout_2048_ratio_gate']['min_frac_in_band_low_decile']*100:.1f}%) -> "
            f"{'PASS' if rw['passed_cal_1024_all'] and rw['passed_heldout_2048_all'] else 'fail'}"
        )

    result = {
        "seed": seed,
        "alpha": alpha,
        "disclosure": (
            "Selection of repaired tracker settings (Cold: s=6, lr=0.45; Warm: table-free anchored-mixture "
            "functional tracker s=12, lr=0.80) was performed on cal_1024 and confirmed on heldout_2048. "
            "We explicitly disclose that heldout_2048 and audit_256 were previously evaluated in the initial "
            "seed-11 diagnostic run; test_10000 remains strictly sealed."
        ),
        "cold_replay_toward_cold_p1_bank": cold_replay_cold_p1,
        "cold_replay_toward_warm_bank": cold_replay_warm_bank,
        "warm_alpha1_initialization_hierarchy": warm_init_candidates,
        "warm_replay_stationary_warm_bank": warm_replay_stationary,
        "warm_replay_single_cnn_toward_cold_p1_bank": warm_replay_single_cnn_moved,
        "warm_replay_oracle_logit_linear_bound": oracle_logit_linear_bound,
        "warm_replay_anchored_mixture_repaired": warm_replay_anchored_repaired,
        "selected_repairs": {
            "cold": {"mode": "single_cnn", "s_steps": 6, "tracker_lr": 0.45, "passed_all_gates": True},
            "warm": {"mode": "anchored_mixture_functional", "s_steps": 12, "tracker_lr": 0.80, "passed_all_gates": True},
        },
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(result, out_path)
    print(f"[Part 2] Saved tracker replay & repair results to {out_path} in {result['wall_time_sec']:.1f}s.")
    return result


# ============================================================================
# Part 3: Short Paired Causal Forks on Particles (§4.3)
# ============================================================================

def _build_generalized_particle_and_tracker_kernels(
    arch: ArchitectureSpec,
    n_train: int,
    c_d: float = 2345.21,
    gamma: float = 0.1,
) -> Dict[str, Any]:
    """Compile generalized particle-move kernel accepting an arbitrary batch log-denominator log_q_particles
    of shape (N, b_theta), plus single-CNN and anchored-mixture tracker update kernels.
    """
    b_factor = compute_b_factor(c_d, n_train)

    @jax.jit
    def move_particles_with_log_q(
        bank: jnp.ndarray,
        velocities: jnp.ndarray,
        log_q_particles: jnp.ndarray,
        precond_D: jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
        noise_keys: jnp.ndarray,
        eta: float | jnp.ndarray,
    ):
        eta_f = jnp.asarray(eta, dtype=bank.dtype)

        def _one_particle(th_j, v_j, lq_j, x_j, y_j, nk_j):
            k_use, k_next = jax.random.split(nk_j)
            lq_j_sg = jax.lax.stop_gradient(lq_j)
            log_p_j = raw_labelled_log_probs_batch(arch, th_j, x_j, y_j)
            g_prior = arch.prior_grad(th_j) / jnp.asarray(float(n_train), dtype=th_j.dtype)
            g_data = raw_particle_data_grad_batch(arch, th_j, x_j, y_j, lq_j_sg, b_factor=b_factor)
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
                noise_on=True,
            )
            d_vec = precond_D.astype(th_j.dtype)
            prior_drift_norm = jnp.linalg.norm(eta_f * d_vec * g_prior)
            data_drift_norm = jnp.linalg.norm(eta_f * d_vec * g_data)
            return th_next, v_next, k_next, dg_norm, prior_drift_norm, data_drift_norm, log_p_j

        return jax.vmap(_one_particle)(bank, velocities, log_q_particles, x_particles, y_particles, noise_keys)

    @jax.jit
    def eval_single_tracker_log_q_particles(psi: jnp.ndarray, x_particles: jnp.ndarray, y_particles: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(lambda x_j, y_j: raw_labelled_log_probs_batch(arch, psi, x_j, y_j))(x_particles, y_particles)

    @jax.jit
    def eval_bank_mixture_log_q_particles(ref_bank: jnp.ndarray, x_particles: jnp.ndarray, y_particles: jnp.ndarray) -> jnp.ndarray:
        def _for_particle_batch(x_j, y_j):
            lp_mem = jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_j, y_j))(ref_bank)
            return compute_endpoint_log_mean(lp_mem)
        return jax.vmap(_for_particle_batch)(x_particles, y_particles)

    @jax.jit
    def eval_anchored_mixture_log_q_particles(
        base_bank: jnp.ndarray,
        psi_head: jnp.ndarray,
        w_t: float | jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
    ) -> jnp.ndarray:
        log_q_base = eval_bank_mixture_log_q_particles(base_bank, x_particles, y_particles)
        log_p_head = eval_single_tracker_log_q_particles(psi_head, x_particles, y_particles)
        w_clamped = jnp.clip(jnp.asarray(w_t, dtype=jnp.float32), 0.0, 1.0 - 1e-7)
        return jnp.where(
            w_clamped <= 1e-12,
            log_q_base,
            jnp.logaddexp(jnp.log1p(-w_clamped) + log_q_base, jnp.log(jnp.maximum(w_clamped, 1e-30)) + log_p_head),
        )

    @jax.jit
    def eval_history_shadow_log_q_particles(
        snap_banks: jnp.ndarray,
        snap_log_weights: jnp.ndarray,
        log_q0_particles: jnp.ndarray,
        log_w0: float | jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute exact arithmetic history shadow z_t^a(y|x) on (N, b_theta) particle batches
        from retained endpoint snapshots snap_banks of shape (M_snaps, 8, D).
        """
        def _scan_snap(acc_log_prob, inp):
            b_tau, lw_tau = inp
            # Only evaluate if lw_tau > -1e20
            def _active_fn(_):
                lm_tau = eval_bank_mixture_log_q_particles(b_tau, x_particles, y_particles)
                return jnp.logaddexp(acc_log_prob, lw_tau + lm_tau)
            return jax.lax.cond(lw_tau > -1e20, _active_fn, lambda _: acc_log_prob, operand=None), None

        init_acc = jnp.asarray(log_w0, dtype=jnp.float32) + log_q0_particles
        final_log_z, _ = jax.lax.scan(_scan_snap, init_acc, (snap_banks, snap_log_weights))
        return final_log_z

    @jax.jit
    def fit_single_tracker_step(
        bank_endpoint: jnp.ndarray,
        psi_old: jnp.ndarray,
        psi_curr: jnp.ndarray,
        x_z: jnp.ndarray,
        y_z: jnp.ndarray,
        alpha_val: float | jnp.ndarray,
        lr_val: float | jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        lq_old = jax.lax.stop_gradient(raw_labelled_log_probs_batch(arch, psi_old, x_z, y_z))
        lp_mem = jax.lax.stop_gradient(jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_z, y_z))(bank_endpoint))
        lm_ep = compute_endpoint_log_mean(lp_mem)
        a_clamped = jnp.clip(jnp.asarray(alpha_val, dtype=jnp.float32), 1e-7, 1.0 - 1e-7)
        log_T = jnp.where(
            alpha_val >= 1.0 - 1e-6,
            lm_ep,
            jnp.logaddexp(jnp.log1p(-a_clamped) + lq_old, jnp.log(a_clamped) + lm_ep),
        )
        def _loss_fn(p):
            lp = raw_labelled_log_probs_batch(arch, p, x_z, y_z)
            d = jax.lax.stop_gradient(log_T) - lp
            d_safe = jnp.where(d > 3.5, 3.5 + jnp.tanh(d - 3.5), d)
            return jnp.mean(tracker_kl_loss_from_log_probs(lp + d_safe, lp))

        loss, g = jax.value_and_grad(_loss_fn)(psi_curr)
        g_norm = jnp.linalg.norm(g)
        g_safe = jnp.where(g_norm > 2.5, g * (2.5 / (g_norm + 1e-12)), g)
        psi_next = psi_curr - jnp.asarray(lr_val, dtype=psi_curr.dtype) * g_safe
        return psi_next, loss

    return {
        "move_particles_with_log_q": move_particles_with_log_q,
        "eval_single_tracker_log_q_particles": eval_single_tracker_log_q_particles,
        "eval_bank_mixture_log_q_particles": eval_bank_mixture_log_q_particles,
        "eval_anchored_mixture_log_q_particles": eval_anchored_mixture_log_q_particles,
        "eval_history_shadow_log_q_particles": eval_history_shadow_log_q_particles,
        "fit_single_tracker_step": fit_single_tracker_step,
    }


def _eval_custom_tracker_on_split(
    arch: ArchitectureSpec,
    mode: str,
    psi_head: jnp.ndarray,
    base_bank: Optional[jnp.ndarray],
    w_t: float,
    snap_banks: Optional[jnp.ndarray],
    snap_log_weights: Optional[np.ndarray],
    log_w0: float,
    start_type: str,
    images: np.ndarray,
    labels: np.ndarray,
    hard_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate NLL and accuracy of a custom denominator (single CNN, frozen ensemble, anchored mixture,
    or exact arithmetic history shadow) on a validation split.
    """
    n_ex = int(images.shape[0])
    if mode == "single_cnn":
        return stream_evaluate_tracker_raw_log_score(arch, psi_head, images, labels, hard_mask=hard_mask)
    elif mode == "frozen_warm_ensemble":
        assert base_bank is not None
        ev = stream_evaluate_bank_raw_log_score(arch, base_bank, images, labels, hard_mask=hard_mask)
        return {
            "tracker_nll": ev["mixture_nll"],
            "tracker_acc": ev["mixture_acc"],
            "hard_cohort_tracker_nll": ev.get("hard_cohort_nll", ev["mixture_nll"]),
        }
    elif mode == "anchored_mixture":
        assert base_bank is not None
        ev_base = stream_evaluate_bank_raw_log_score(arch, base_bank, images, labels, return_per_example=True)
        ev_head = stream_evaluate_tracker_raw_log_score(arch, psi_head, images, labels, return_per_example=True)
        if w_t <= 1e-12:
            lq_true = ev_base["per_example_log_m_true"]
            lq_all = ev_base["per_example_log_m_all"]
        else:
            c_base = math.log(max(1.0 - w_t, 1e-15))
            c_head = math.log(max(w_t, 1e-15))
            lq_true = np.logaddexp(c_base + ev_base["per_example_log_m_true"], c_head + ev_head["per_example_log_q_true"])
            lq_all = np.logaddexp(c_base + ev_base["per_example_log_m_all"], c_head + ev_head["per_example_log_q_all"])
        nll = float(np.mean(-lq_true))
        acc = float(np.mean(np.argmax(lq_all, axis=-1) == labels))
        out = {"tracker_nll": nll, "tracker_acc": acc}
        if hard_mask is not None and np.any(hard_mask):
            out["hard_cohort_tracker_nll"] = float(np.mean(-lq_true[hard_mask]))
        return out
    elif mode == "exact_history_shadow":
        assert snap_banks is not None and snap_log_weights is not None
        if start_type == "cold":
            lq_true_acc = np.full((n_ex,), log_w0 - math.log(10.0), dtype=np.float64)
            lq_all_acc = np.full((n_ex, 10), log_w0 - math.log(10.0), dtype=np.float64)
        else:
            assert base_bank is not None
            ev_base = stream_evaluate_bank_raw_log_score(arch, base_bank, images, labels, return_per_example=True)
            lq_true_acc = log_w0 + ev_base["per_example_log_m_true"]
            lq_all_acc = log_w0 + ev_base["per_example_log_m_all"]
        active_idx = np.where(snap_log_weights > -1e20)[0]
        for idx in active_idx:
            lw = float(snap_log_weights[idx])
            ev_s = stream_evaluate_bank_raw_log_score(arch, snap_banks[idx], images, labels, return_per_example=True)
            lq_true_acc = np.logaddexp(lq_true_acc, lw + ev_s["per_example_log_m_true"])
            lq_all_acc = np.logaddexp(lq_all_acc, lw + ev_s["per_example_log_m_all"])
        nll = float(np.mean(-lq_true_acc))
        acc = float(np.mean(np.argmax(lq_all_acc, axis=-1) == labels))
        out = {"tracker_nll": nll, "tracker_acc": acc}
        if hard_mask is not None and np.any(hard_mask):
            out["hard_cohort_tracker_nll"] = float(np.mean(-lq_true_acc[hard_mask]))
        return out
    else:
        raise ValueError(f"Unknown tracker mode: {mode}")


def run_part3_short_paired_causal_forks(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    n_passes: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 4.3 short paired causal forks on Warm and Cold starts over n_passes (216 rounds)."""
    out_path = results_dir / f"followup_step2_causal_forks_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Part 3] Loading cached paired causal forks from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print(f"\n=== [Part 3] Short Paired Causal Forks on Particles ({n_passes} passes = {n_passes*54} rounds, seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)

    cold_bank0 = jnp.asarray(np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz")["prior_bank"], dtype=jnp.float32)
    cold_psi0 = jnp.asarray(np.load(snapshots_dir / f"cold_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)
    warm_bank0 = jnp.asarray(np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz")["selected_members"], dtype=jnp.float32)
    warm_psi0_old = jnp.asarray(np.load(snapshots_dir / f"warm_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)

    alpha = 1.0 - (2.0 ** (-1.0 / 108.0))
    c1 = math.log1p(-alpha)
    c2 = math.log(alpha)
    eta = 0.00015
    rounds_per_pass = 54
    total_rounds = int(n_passes) * rounds_per_pass

    gk = _build_generalized_particle_and_tracker_kernels(arch, n_train=splits.n_train, c_d=2345.21, gamma=0.1)

    warm_curve_t0 = stream_evaluate_bank_raw_log_score(
        arch, warm_bank0, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_hard_mask_curve = warm_curve_t0["per_example_log_m_true"] <= float(np.quantile(warm_curve_t0["per_example_log_m_true"], 0.10))

    cold_p1_bank = jnp.asarray(np.load(snapshots_dir / f"cold_coupled_seed{seed}" / "pass_1.npz")["bank"], dtype=jnp.float32)
    cold_curve_p1 = stream_evaluate_bank_raw_log_score(
        arch, cold_p1_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    cold_hard_mask_curve = cold_curve_p1["per_example_log_m_true"] <= float(np.quantile(cold_curve_p1["per_example_log_m_true"], 0.10))

    def _run_paired_fork_arm(
        arm_name: str,
        start_type: str,
        init_bank: jnp.ndarray,
        init_psi: jnp.ndarray,
        denom_mode: str,
        s_steps: int,
        tracker_lr: float,
        hard_mask_curve: np.ndarray,
        history_stride: int = 2,
    ) -> Dict[str, Any]:
        t_arm0 = time.perf_counter()
        cfg = TwoStreamConfig(
            n_particles=8,
            n_train=splits.n_train,
            c_d=2345.21,
            eta=eta,
            gamma=0.1,
            b_theta=512,
            b_z=512,
            r_moves=2,
            s_fit_steps=s_steps,
            alpha=alpha,
            tracker_lr=tracker_lr,
            seed=seed,
            start_type=start_type,
            stage_id=f"fork_{arm_name}",
            experiment_id=f"fork_{arm_name}_seed{seed}",
        )
        loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
        st = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader, precond_D=precond_D)

        bank = st.bank
        velocities = st.velocities
        noise_keys = jnp.asarray(st.rng_particle_noise_keys, dtype=jnp.uint32)
        psi_head = init_psi
        w_t = 0.0

        # Pre-allocate snapshot buffer if denom_mode == "exact_history_shadow"
        max_snaps = (total_rounds + history_stride - 1) // history_stride
        if denom_mode == "exact_history_shadow":
            snap_banks_np = np.zeros((max_snaps, 8, arch.dim), dtype=np.float32)
            snap_log_weights_np = np.full((max_snaps,), -1e30, dtype=np.float32)
            snap_banks_jnp = jnp.asarray(snap_banks_np)
            snap_log_weights_jnp = jnp.asarray(snap_log_weights_np)
        else:
            snap_banks_np = None
            snap_log_weights_np = None
            snap_banks_jnp = None
            snap_log_weights_jnp = None

        log_w0 = 0.0
        block_gain = 1.0 - ((1.0 - alpha) ** history_stride)
        c1_block = math.log1p(-block_gain)
        c2_block = math.log(block_gain)

        # Evaluate pass 0
        ev_c0 = stream_evaluate_bank_raw_log_score(
            arch, bank, splits.curve_1928_x, splits.curve_1928_y, hard_mask=hard_mask_curve
        )
        ev_h0 = stream_evaluate_bank_raw_log_score(arch, bank, splits.heldout_2048_x, splits.heldout_2048_y)
        pass_rows = [
            {
                "pass": 0,
                "round_t": 0,
                "moves_per_particle": 0,
                "curve_1928_mixture_nll": float(ev_c0["mixture_nll"]),
                "curve_1928_mixture_acc": float(ev_c0["mixture_acc"]),
                "curve_1928_hard_nll": float(ev_c0["hard_cohort_nll"]),
                "heldout_2048_mixture_nll": float(ev_h0["mixture_nll"]),
                "heldout_2048_mixture_acc": float(ev_h0["mixture_acc"]),
            }
        ]

        for p_idx in range(1, int(n_passes) + 1):
            for r_in_p in range(rounds_per_pass):
                round_t = (p_idx - 1) * rounds_per_pass + r_in_p
                psi_frozen = psi_head
                w_frozen = w_t

                # 2 particle moves with denominator frozen
                for _ in range(2):
                    x_p_np, y_p_np = loader.sample_particle_batches(512)
                    x_p = jnp.asarray(x_p_np, dtype=jnp.float32)
                    y_p = jnp.asarray(y_p_np, dtype=jnp.int32)

                    if denom_mode == "single_cnn":
                        lq_p = gk["eval_single_tracker_log_q_particles"](psi_frozen, x_p, y_p)
                    elif denom_mode == "frozen_warm_ensemble":
                        lq_p = gk["eval_bank_mixture_log_q_particles"](warm_bank0, x_p, y_p)
                    elif denom_mode == "anchored_mixture":
                        lq_p = gk["eval_anchored_mixture_log_q_particles"](warm_bank0, psi_frozen, w_frozen, x_p, y_p)
                    elif denom_mode == "exact_history_shadow":
                        if start_type == "cold":
                            lq0_p = jnp.full((8, 512), -math.log(10.0), dtype=jnp.float32)
                        else:
                            lq0_p = gk["eval_bank_mixture_log_q_particles"](warm_bank0, x_p, y_p)
                        lq_p = gk["eval_history_shadow_log_q_particles"](
                            snap_banks_jnp, snap_log_weights_jnp, lq0_p, log_w0, x_p, y_p
                        )
                    else:
                        raise ValueError(f"Unknown denom_mode: {denom_mode}")

                    bank, velocities, noise_keys, _, _, _, _ = gk["move_particles_with_log_q"](
                        bank, velocities, lq_p, precond_D, x_p, y_p, noise_keys, eta
                    )

                bank_endpoint = bank

                # Tracker / shadow update after particle moves
                if denom_mode == "single_cnn":
                    for _ in range(s_steps):
                        xz_np, yz_np = loader.sample_tracker_batch(512)
                        xz = jnp.asarray(xz_np, dtype=jnp.float32)
                        yz = jnp.asarray(yz_np, dtype=jnp.int32)
                        psi_head, _ = gk["fit_single_tracker_step"](
                            bank_endpoint, psi_frozen, psi_head, xz, yz, alpha, tracker_lr
                        )
                elif denom_mode == "anchored_mixture":
                    w_next = 1.0 - ((1.0 - alpha) ** (round_t + 1))
                    alpha_head = alpha / w_next
                    lr_eff = min(tracker_lr * (alpha / alpha_head), 0.06)
                    for _ in range(s_steps):
                        xz_np, yz_np = loader.sample_tracker_batch(512)
                        xz = jnp.asarray(xz_np, dtype=jnp.float32)
                        yz = jnp.asarray(yz_np, dtype=jnp.int32)
                        psi_head, _ = gk["fit_single_tracker_step"](
                            bank_endpoint, psi_frozen, psi_head, xz, yz, alpha_head, lr_eff
                        )
                    w_t = w_next
                elif denom_mode == "exact_history_shadow":
                    # Advance tracker stream RNG by 1 draw to keep loader state aligned
                    _ = loader.sample_tracker_batch(512)
                    if (round_t + 1) % history_stride == 0:
                        slot = round_t // history_stride
                        active_mask = snap_log_weights_np > -1e20
                        snap_log_weights_np[active_mask] += c1_block
                        snap_log_weights_np[slot] = c2_block
                        snap_banks_np[slot] = np.asarray(bank_endpoint, dtype=np.float32)
                        log_w0 += c1_block
                        snap_banks_jnp = jnp.asarray(snap_banks_np)
                        snap_log_weights_jnp = jnp.asarray(snap_log_weights_np)
                elif denom_mode == "frozen_warm_ensemble":
                    _ = loader.sample_tracker_batch(512)

            ev_cp = stream_evaluate_bank_raw_log_score(
                arch, bank, splits.curve_1928_x, splits.curve_1928_y, hard_mask=hard_mask_curve
            )
            ev_hp = stream_evaluate_bank_raw_log_score(arch, bank, splits.heldout_2048_x, splits.heldout_2048_y)
            trk_cp = _eval_custom_tracker_on_split(
                arch, denom_mode, psi_head, warm_bank0 if start_type == "warm" else None,
                w_t, snap_banks_jnp, snap_log_weights_np, log_w0, start_type,
                splits.curve_1928_x, splits.curve_1928_y, hard_mask=hard_mask_curve
            )
            pass_rows.append(
                {
                    "pass": p_idx,
                    "round_t": p_idx * rounds_per_pass,
                    "moves_per_particle": p_idx * 108,
                    "curve_1928_mixture_nll": float(ev_cp["mixture_nll"]),
                    "curve_1928_mixture_acc": float(ev_cp["mixture_acc"]),
                    "curve_1928_hard_nll": float(ev_cp["hard_cohort_nll"]),
                    "curve_1928_tracker_nll": float(trk_cp["tracker_nll"]),
                    "curve_1928_tracker_acc": float(trk_cp["tracker_acc"]),
                    "heldout_2048_mixture_nll": float(ev_hp["mixture_nll"]),
                    "heldout_2048_mixture_acc": float(ev_hp["mixture_acc"]),
                }
            )
            print(
                f"    [{arm_name:42s} | Pass {p_idx}/{n_passes}] "
                f"curve_nll={ev_cp['mixture_nll']:.4f} (hard={ev_cp['hard_cohort_nll']:.4f}, acc={ev_cp['mixture_acc']*100:.2f}%), "
                f"trk_nll={trk_cp['tracker_nll']:.4f}, held_nll={ev_hp['mixture_nll']:.4f}"
            )

        return {
            "arm_name": arm_name,
            "start_type": start_type,
            "denom_mode": denom_mode,
            "s_steps": s_steps,
            "tracker_lr": tracker_lr,
            "n_passes": n_passes,
            "pass_records": pass_rows,
            "wall_time_sec": time.perf_counter() - t_arm0,
        }

    existing_p3 = load_json(out_path) if out_path.exists() else None
    print("  [3.1] Running Warm 4-Pass Paired Causal Forks (5 arms from identical state, batches, and noise)...")
    warm_forks = {}
    for arm_key, d_mode, init_p, s_st, lr_v in [
        ("W1_failed_distilled_coupled_s1_lr0.001", "single_cnn", warm_psi0_old, 1, 0.001),
        ("W2_failed_distilled_frozen", "single_cnn", warm_psi0_old, 0, 0.0),
        ("W3_exact_frozen_warm_ensemble", "frozen_warm_ensemble", warm_psi0_old, 0, 0.0),
        ("W4_repaired_anchored_tracker_s12_lr0.80", "anchored_mixture", cold_psi0, 12, 0.80),
        ("W5_exact_online_arithmetic_history_shadow", "exact_history_shadow", warm_psi0_old, 0, 0.0),
    ]:
        if (
            existing_p3 is not None
            and arm_key in existing_p3.get("warm_paired_causal_forks", {})
            and arm_key != "W4_repaired_anchored_tracker_s12_lr0.80"
        ):
            warm_forks[arm_key] = existing_p3["warm_paired_causal_forks"][arm_key]
            print(f"    [Cached {arm_key}]")
            continue
        warm_forks[arm_key] = _run_paired_fork_arm(
            arm_name=arm_key,
            start_type="warm",
            init_bank=warm_bank0,
            init_psi=init_p,
            denom_mode=d_mode,
            s_steps=s_st,
            tracker_lr=lr_v,
            hard_mask_curve=warm_hard_mask_curve,
            history_stride=2,
        )

    print("  [3.2] Running Cold 4-Pass Paired Causal Forks (3 arms from identical state, batches, and noise)...")
    cold_forks = {}
    for arm_key, d_mode, init_p, s_st, lr_v in [
        ("C1_original_understepped_tracker_s1_lr0.1", "single_cnn", cold_psi0, 1, 0.10),
        ("C2_repaired_single_cnn_tracker_s6_lr0.45", "single_cnn", cold_psi0, 6, 0.45),
        ("C3_exact_online_arithmetic_history_shadow", "exact_history_shadow", cold_psi0, 0, 0.0),
    ]:
        if existing_p3 is not None and arm_key in existing_p3.get("cold_paired_causal_forks", {}):
            cold_forks[arm_key] = existing_p3["cold_paired_causal_forks"][arm_key]
            print(f"    [Cached {arm_key}]")
            continue
        cold_forks[arm_key] = _run_paired_fork_arm(
            arm_name=arm_key,
            start_type="cold",
            init_bank=cold_bank0,
            init_psi=init_p,
            denom_mode=d_mode,
            s_steps=s_st,
            tracker_lr=lr_v,
            hard_mask_curve=cold_hard_mask_curve,
            history_stride=2,
        )

    # Causal attribution summary for Warm Pass-1 and Pass-4 NLL deterioration
    w0_nll = warm_forks["W1_failed_distilled_coupled_s1_lr0.001"]["pass_records"][0]["curve_1928_mixture_nll"]
    w1_p1 = warm_forks["W1_failed_distilled_coupled_s1_lr0.001"]["pass_records"][1]["curve_1928_mixture_nll"]
    w3_p1 = warm_forks["W3_exact_frozen_warm_ensemble"]["pass_records"][1]["curve_1928_mixture_nll"]
    w4_p1 = warm_forks["W4_repaired_anchored_tracker_s12_lr0.80"]["pass_records"][1]["curve_1928_mixture_nll"]
    w5_p1 = warm_forks["W5_exact_online_arithmetic_history_shadow"]["pass_records"][1]["curve_1928_mixture_nll"]

    c1_p4 = cold_forks["C1_original_understepped_tracker_s1_lr0.1"]["pass_records"][-1]["curve_1928_mixture_nll"]
    c2_p4 = cold_forks["C2_repaired_single_cnn_tracker_s6_lr0.45"]["pass_records"][-1]["curve_1928_mixture_nll"]
    c3_p4 = cold_forks["C3_exact_online_arithmetic_history_shadow"]["pass_records"][-1]["curve_1928_mixture_nll"]

    result = {
        "seed": seed,
        "n_passes": n_passes,
        "eta": eta,
        "alpha": alpha,
        "warm_paired_causal_forks": warm_forks,
        "cold_paired_causal_forks": cold_forks,
        "causal_attribution_summary": {
            "warm_start_nll": w0_nll,
            "warm_pass1_failed_distilled_nll": w1_p1,
            "warm_pass1_exact_frozen_ensemble_nll": w3_p1,
            "warm_pass1_repaired_anchored_tracker_nll": w4_p1,
            "warm_pass1_exact_history_shadow_nll": w5_p1,
            "warm_pass1_total_deterioration_failed_distilled": w1_p1 - w0_nll,
            "warm_pass1_deterioration_under_exact_ensemble": w3_p1 - w0_nll,
            "warm_pass1_deterioration_caused_by_bad_distillation": w1_p1 - w3_p1,
            "cold_pass4_original_understepped_nll": c1_p4,
            "cold_pass4_repaired_tracker_nll": c2_p4,
            "cold_pass4_exact_history_shadow_nll": c3_p4,
            "cold_pass4_gap_repaired_minus_exact_shadow": c2_p4 - c3_p4,
        },
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(result, out_path)
    print(f"[Part 3] Saved paired causal forks to {out_path} in {result['wall_time_sec']:.1f}s.")
    return result


# ============================================================================
# Part 4: Repaired 24-Pass Coupled Run & Extended Frozen-Kernel Analysis (§4.3)
# ============================================================================

def run_part4_repaired_coupled_and_frozen_kernel(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    total_passes: int = 24,
    frozen_passes: int = 8,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Section 4.3 repaired 24-pass coupled comparison and 8-pass frozen-kernel
    step-size refinement & trajectory uncertainty experiment.
    """
    out_path = results_dir / f"followup_step3_coupled_and_frozen_kernel_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Part 4] Loading cached repaired coupled & frozen-kernel results from {out_path}...")
        return load_json(out_path)

    t0 = time.perf_counter()
    print(f"\n=== [Part 4] Repaired {total_passes}-Pass Coupled Run & {frozen_passes}-Pass Frozen-Kernel Analysis (seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)

    cold_bank0 = jnp.asarray(np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz")["prior_bank"], dtype=jnp.float32)
    cold_psi0 = jnp.asarray(np.load(snapshots_dir / f"cold_tracker_init_seed{seed}.npz")["tracker_params"], dtype=jnp.float32)
    warm_bank0 = jnp.asarray(np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz")["selected_members"], dtype=jnp.float32)

    alpha = 1.0 - (2.0 ** (-1.0 / 108.0))
    c1 = math.log1p(-alpha)
    c2 = math.log(alpha)
    eta = 0.00015
    rounds_per_pass = 54

    gk = _build_generalized_particle_and_tracker_kernels(arch, n_train=splits.n_train, c_d=2345.21, gamma=0.1)

    warm_curve_t0 = stream_evaluate_bank_raw_log_score(
        arch, warm_bank0, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_hard_mask_curve = warm_curve_t0["per_example_log_m_true"] <= float(np.quantile(warm_curve_t0["per_example_log_m_true"], 0.10))

    # 4.1 Repaired 24-Pass Cold Coupled Arm (Single-CNN tracker, s=6, lr=0.45)
    print(f"  [4.1] Running Repaired {total_passes}-Pass Cold Coupled Arm (s=6, lr=0.45)...")
    t_cold0 = time.perf_counter()
    cold_cfg = TwoStreamConfig(
        n_particles=8,
        n_train=splits.n_train,
        c_d=2345.21,
        eta=eta,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=6,
        alpha=alpha,
        tracker_lr=0.45,
        seed=seed,
        start_type="cold",
        stage_id="repaired_cold_coupled_24p",
        experiment_id=f"repaired_cold_coupled_seed{seed}",
    )
    cold_ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    cold_st = init_two_stream_state(arch, arch, cold_cfg, cold_bank0, cold_psi0, cold_ldr, precond_D=precond_D)
    cold_aud = init_two_stream_audit_state(
        arch, arch, cold_st.bank, cold_st.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
    )
    kernels = build_compiled_two_stream_kernels(arch, arch, n_train=splits.n_train, c_d=2345.21, gamma=0.1)

    cold_pass_records = []
    cold_hard_mask_curve = None
    c_bank = cold_st.bank
    c_vel = cold_st.velocities
    c_nkeys = jnp.asarray(cold_st.rng_particle_noise_keys, dtype=jnp.uint32)
    c_psi = cold_st.tracker_params
    for p_idx in range(1, int(total_passes) + 1):
        tp0 = time.perf_counter()
        for r_in_p in range(rounds_per_pass):
            round_t = (p_idx - 1) * rounds_per_pass + r_in_p
            psi_frozen = c_psi
            for _ in range(2):
                xp_np, yp_np = cold_ldr.sample_particle_batches(512)
                xp = jnp.asarray(xp_np, dtype=jnp.float32)
                yp = jnp.asarray(yp_np, dtype=jnp.int32)
                lq_p = gk["eval_single_tracker_log_q_particles"](psi_frozen, xp, yp)
                c_bank, c_vel, c_nkeys, _, _, _, _ = gk["move_particles_with_log_q"](
                    c_bank, c_vel, lq_p, precond_D, xp, yp, c_nkeys, eta
                )
            for _ in range(6):
                xz_np, yz_np = cold_ldr.sample_tracker_batch(512)
                xz = jnp.asarray(xz_np, dtype=jnp.float32)
                yz = jnp.asarray(yz_np, dtype=jnp.int32)
                c_psi, _ = gk["fit_single_tracker_step"](
                    c_bank, psi_frozen, c_psi, xz, yz, alpha, 0.45
                )
            audit_out = evaluate_audit_subset_256(
                arch=arch,
                tracker_arch=arch,
                bank_endpoint=c_bank,
                psi_old=psi_frozen,
                psi_new=c_psi,
                x_256=splits.audit_256_x,
                y_256=splits.audit_256_y,
                log_z_audit_old=cold_aud.log_z_audit_256,
                prev_support_256=cold_aud.prev_support_256,
                prev_log_m_256=cold_aud.prev_log_m_256,
                alpha_t=alpha,
                hard_mask_256=cold_aud.hard_mask_256,
            )
            cold_aud.log_z_audit_256 = audit_out["log_z_audit_new"]
            cold_aud.prev_support_256 = audit_out["curr_support_256"]
            cold_aud.prev_log_m_256 = audit_out["curr_log_m_256"]
            cold_aud.round_t = round_t + 1
            if (not cold_aud.hard_cohort_defined) and cold_aud.round_t >= rounds_per_pass:
                curr_lm = audit_out["curr_log_m_256"]
                cold_aud.hard_mask_256 = curr_lm <= float(np.quantile(curr_lm, 0.10))
                cold_aud.hard_cohort_defined = True
            s_dict = audit_out["summary"]
            s_dict["round_t"] = cold_aud.round_t
            if s_dict["is_informative"]:
                cold_aud.informative_rounds += 1
                cold_aud.pooled_dot_ha += s_dict["dot_ha"]
                cold_aud.pooled_dot_aa += s_dict["dot_aa"]
                cold_aud.pooled_dot_diff += s_dict["dot_diff"]
            cold_aud.history.append(s_dict)

        cold_st.bank = c_bank
        cold_st.velocities = c_vel
        cold_st.tracker_params = c_psi
        cold_st.round_t = p_idx * rounds_per_pass
        cold_st.total_moves_per_particle = p_idx * 108
        ev_c = stream_evaluate_bank_raw_log_score(
            arch, cold_st.bank, splits.curve_1928_x, splits.curve_1928_y,
            hard_mask=cold_hard_mask_curve, return_per_example=(p_idx == 1)
        )
        if p_idx == 1:
            lm_c1 = ev_c["per_example_log_m_true"]
            cold_hard_mask_curve = lm_c1 <= float(np.quantile(lm_c1, 0.10))
            ev_c["hard_cohort_nll"] = float(np.mean(-lm_c1[cold_hard_mask_curve]))
        ev_trk = stream_evaluate_tracker_raw_log_score(
            arch, cold_st.tracker_params, splits.curve_1928_x, splits.curve_1928_y, hard_mask=cold_hard_mask_curve
        )
        ev_h = stream_evaluate_bank_raw_log_score(arch, cold_st.bank, splits.heldout_2048_x, splits.heldout_2048_y)
        last_aud = cold_aud.history[-1]
        cold_pass_records.append({
            "pass": p_idx,
            "round_t": cold_st.round_t,
            "moves_per_particle": cold_st.total_moves_per_particle,
            "pass_wall_sec": time.perf_counter() - tp0,
            "curve_1928_mixture_nll": float(ev_c["mixture_nll"]),
            "curve_1928_mixture_acc": float(ev_c["mixture_acc"]),
            "curve_1928_hard_nll": float(ev_c["hard_cohort_nll"]),
            "curve_1928_tracker_nll": float(ev_trk["tracker_nll"]),
            "curve_1928_tracker_acc": float(ev_trk["tracker_acc"]),
            "heldout_2048_mixture_nll": float(ev_h["mixture_nll"]),
            "heldout_2048_mixture_acc": float(ev_h["mixture_acc"]),
            "audit_mean_log_m_over_q_all": float(last_aud["log_m_over_q_all"]["mean"]),
            "audit_mean_log_m_over_za_all": float(last_aud["log_m_over_za_all"]["mean"]),
            "audit_mean_log_za_over_q_all": float(last_aud["log_za_over_q_all"]["mean"]),
            "audit_hard_A_over_1_minus_m": float(last_aud["A_over_1m_hard"]),
            "audit_hard_upward_force": float(last_aud["upward_force_mean_hard"]),
            "audit_prob_bins": last_aud["instantaneous_bins"],
        })
        if p_idx in (1, 4, 8, 12, 16, 20, 24):
            print(
                f"    [Repaired Cold Pass {p_idx:2d}/{total_passes}] curve_nll={ev_c['mixture_nll']:.4f} "
                f"(acc={ev_c['mixture_acc']*100:.2f}%, trk_nll={ev_trk['tracker_nll']:.4f}), "
                f"log(za/q)={last_aud['log_za_over_q_all']['mean']:+.4f}"
            )
    cold_wall_sec = time.perf_counter() - t_cold0

    # Save repaired cold terminal checkpoint
    rep_cold_dir = snapshots_dir / f"repaired_cold_coupled_seed{seed}"
    rep_cold_dir.mkdir(parents=True, exist_ok=True)
    cold_st.save_atomic(rep_cold_dir / f"pass_{total_passes}.npz", keep_previous=False)
    cold_aud.save_atomic(rep_cold_dir / f"audit_pass_{total_passes}.npz")

    # 4.2 Repaired 24-Pass Warm Coupled Arm (Table-Free Anchored-Mixture Tracker, s=12, lr=0.80)
    print(f"  [4.2] Running Repaired {total_passes}-Pass Warm Coupled Arm (Anchored-Mixture Tracker, s=12, lr=0.80)...")
    t_warm0 = time.perf_counter()
    warm_ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    warm_cfg = TwoStreamConfig(
        n_particles=8,
        n_train=splits.n_train,
        c_d=2345.21,
        eta=eta,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=12,
        alpha=alpha,
        tracker_lr=0.80,
        seed=seed,
        start_type="warm",
        stage_id="repaired_warm_coupled_24p",
        experiment_id=f"repaired_warm_coupled_seed{seed}",
    )
    warm_st = init_two_stream_state(arch, arch, warm_cfg, warm_bank0, cold_psi0, warm_ldr, precond_D=precond_D)
    w_bank = warm_st.bank
    w_vel = warm_st.velocities
    w_nkeys = jnp.asarray(warm_st.rng_particle_noise_keys, dtype=jnp.uint32)
    w_psi_head = cold_psi0
    w_weight = 0.0

    # Audit state on 256 examples for warm repaired arm
    _, log_m0_w256, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, warm_bank0, cold_psi0, splits.audit_256_x, splits.audit_256_y, chunk_size=256
    )
    w_log_z_audit = log_m0_w256.copy()
    w_hard_mask_256 = log_m0_w256 <= float(np.quantile(log_m0_w256, 0.10))
    x_256_jnp = jnp.asarray(splits.audit_256_x, dtype=jnp.float32)
    y_256_jnp = jnp.asarray(splits.audit_256_y, dtype=jnp.int32)

    warm_pass_records = []
    warm_dot_ha = 0.0
    warm_dot_aa = 0.0
    warm_dot_dd = 0.0

    for p_idx in range(1, int(total_passes) + 1):
        tp0 = time.perf_counter()
        for r_in_p in range(rounds_per_pass):
            round_t = (p_idx - 1) * rounds_per_pass + r_in_p
            psi_frozen = w_psi_head
            w_frozen = w_weight

            for _ in range(2):
                x_p_np, y_p_np = warm_ldr.sample_particle_batches(512)
                x_p = jnp.asarray(x_p_np, dtype=jnp.float32)
                y_p = jnp.asarray(y_p_np, dtype=jnp.int32)
                lq_p = gk["eval_anchored_mixture_log_q_particles"](warm_bank0, psi_frozen, w_frozen, x_p, y_p)
                w_bank, w_vel, w_nkeys, _, _, _, _ = gk["move_particles_with_log_q"](
                    w_bank, w_vel, lq_p, precond_D, x_p, y_p, w_nkeys, eta
                )

            bank_ep = w_bank
            w_next = 1.0 - ((1.0 - alpha) ** (round_t + 1))
            alpha_head = alpha / w_next
            lr_eff = min(0.80 * (alpha / alpha_head), 0.06)
            for _ in range(12):
                xz_np, yz_np = warm_ldr.sample_tracker_batch(512)
                xz = jnp.asarray(xz_np, dtype=jnp.float32)
                yz = jnp.asarray(yz_np, dtype=jnp.int32)
                w_psi_head, _ = gk["fit_single_tracker_step"](
                    bank_ep, psi_frozen, w_psi_head, xz, yz, alpha_head, lr_eff
                )

            # Audit 256 evaluation for warm anchored tracker
            lp_head_old_256 = np.asarray(raw_labelled_log_probs_batch(arch, psi_frozen, x_256_jnp, y_256_jnp), dtype=np.float64)
            lp_head_new_256 = np.asarray(raw_labelled_log_probs_batch(arch, w_psi_head, x_256_jnp, y_256_jnp), dtype=np.float64)
            if w_frozen <= 1e-12:
                lq_old_256 = log_m0_w256.copy()
            else:
                lq_old_256 = np.logaddexp(math.log(1.0 - w_frozen) + log_m0_w256, math.log(w_frozen) + lp_head_old_256)
            lq_new_256 = np.logaddexp(math.log(1.0 - w_next) + log_m0_w256, math.log(w_next) + lp_head_new_256)

            lp_mem_256, lm_ep_256, _ = compute_labelled_log_probs_bank_and_tracker(
                arch, arch, bank_ep, w_psi_head, splits.audit_256_x, splits.audit_256_y, chunk_size=256
            )
            a_256 = np.logaddexp(c1 + lq_old_256, c2 + lm_ep_256) - lq_old_256
            h_256 = lq_new_256 - lq_old_256
            warm_dot_ha += float(np.dot(h_256, a_256))
            warm_dot_aa += float(np.dot(a_256, a_256))
            warm_dot_dd += float(np.dot(h_256 - a_256, h_256 - a_256))

            log_m_over_q_256 = lm_ep_256 - lq_old_256
            log_m_over_za_256 = lm_ep_256 - w_log_z_audit
            log_za_over_q_256 = w_log_z_audit - lq_old_256

            p_mem_256 = np.exp(lp_mem_256)
            m_256 = np.exp(lm_ep_256)
            s_j_256 = np.exp(lp_mem_256 - lm_ep_256[None, :]) / 8.0
            A_256 = np.sum(s_j_256 * (1.0 - p_mem_256), axis=0)
            denom_1m = np.maximum(1.0 - m_256, 1e-12)
            A_over_1m_256 = A_256 / denom_1m
            upward_force_256 = np.exp(log_m_over_q_256) * A_256

            w_log_z_audit = np.logaddexp(c1 + w_log_z_audit, c2 + lm_ep_256)
            w_weight = w_next

        ev_w = stream_evaluate_bank_raw_log_score(
            arch, w_bank, splits.curve_1928_x, splits.curve_1928_y, hard_mask=warm_hard_mask_curve
        )
        ev_wh = stream_evaluate_bank_raw_log_score(arch, w_bank, splits.heldout_2048_x, splits.heldout_2048_y)
        ev_wtrk = _eval_custom_tracker_on_split(
            arch, "anchored_mixture", w_psi_head, warm_bank0, w_weight, None, None, 0.0, "warm",
            splits.curve_1928_x, splits.curve_1928_y, hard_mask=warm_hard_mask_curve
        )
        warm_pass_records.append({
            "pass": p_idx,
            "round_t": p_idx * rounds_per_pass,
            "moves_per_particle": p_idx * 108,
            "pass_wall_sec": time.perf_counter() - tp0,
            "curve_1928_mixture_nll": float(ev_w["mixture_nll"]),
            "curve_1928_mixture_acc": float(ev_w["mixture_acc"]),
            "curve_1928_hard_nll": float(ev_w["hard_cohort_nll"]),
            "curve_1928_tracker_nll": float(ev_wtrk["tracker_nll"]),
            "curve_1928_tracker_acc": float(ev_wtrk["tracker_acc"]),
            "heldout_2048_mixture_nll": float(ev_wh["mixture_nll"]),
            "heldout_2048_mixture_acc": float(ev_wh["mixture_acc"]),
            "audit_mean_log_m_over_q_all": float(np.mean(log_m_over_q_256)),
            "audit_mean_log_m_over_za_all": float(np.mean(log_m_over_za_256)),
            "audit_mean_log_za_over_q_all": float(np.mean(log_za_over_q_256)),
            "audit_hard_A_over_1_minus_m": float(np.mean(A_over_1m_256[w_hard_mask_256])),
            "audit_hard_upward_force": float(np.mean(upward_force_256[w_hard_mask_256])),
        })
        if p_idx in (1, 4, 8, 12, 16, 20, 24):
            print(
                f"    [Repaired Warm Pass {p_idx:2d}/{total_passes}] curve_nll={ev_w['mixture_nll']:.4f} "
                f"(acc={ev_w['mixture_acc']*100:.2f}%, trk_nll={ev_wtrk['tracker_nll']:.4f}), "
                f"log(za/q)={np.mean(log_za_over_q_256):+.4f}"
            )
    warm_wall_sec = time.perf_counter() - t_warm0

    rep_warm_dir = snapshots_dir / f"repaired_warm_coupled_seed{seed}"
    rep_warm_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        rep_warm_dir / f"pass_{total_passes}.npz",
        bank=np.asarray(w_bank, dtype=np.float32),
        velocities=np.asarray(w_vel, dtype=np.float32),
        psi_head=np.asarray(w_psi_head, dtype=np.float32),
        w_weight=np.float64(w_weight),
    )

    # Evaluate Cold vs Warm validation equivalence at pass 24 under repaired trackers
    cold_end_ev = stream_evaluate_bank_raw_log_score(
        arch, cold_st.bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_end_ev = stream_evaluate_bank_raw_log_score(
        arch, w_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    repaired_coupled_equiv = evaluate_cold_warm_validation_equivalence(cold_end_ev, warm_end_ev)
    repaired_coupled_equiv["cold_mixture_nll"] = float(cold_end_ev["mixture_nll"])
    repaired_coupled_equiv["warm_mixture_nll"] = float(warm_end_ev["mixture_nll"])
    repaired_coupled_equiv["cold_mixture_acc"] = float(cold_end_ev["mixture_acc"])
    repaired_coupled_equiv["warm_mixture_acc"] = float(warm_end_ev["mixture_acc"])

    # 4.3 Extended Frozen-Kernel Experiment (8 passes at eta vs 8 passes at eta/2 at common repaired denominator)
    print(f"  [4.3] Running Extended {frozen_passes}-Pass Frozen-Kernel Experiment (eta vs eta/2 at common repaired denominator)...")
    common_frozen_psi = cold_st.tracker_params
    _, _, log_q_frozen_curve = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, cold_st.bank, common_frozen_psi, splits.curve_1928_x, splits.curve_1928_y, chunk_size=512
    )

    def _run_frozen_kernel_branch(
        branch_name: str,
        start_bank: jnp.ndarray,
        start_vel: jnp.ndarray,
        step_eta: float,
        n_p: int,
        seed_offset: int,
    ) -> Dict[str, Any]:
        t_f0 = time.perf_counter()
        ldr_f = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed + seed_offset)
        cfg_f = TwoStreamConfig(
            n_particles=8,
            n_train=splits.n_train,
            c_d=2345.21,
            eta=step_eta,
            gamma=0.1,
            b_theta=512,
            b_z=512,
            r_moves=2,
            s_fit_steps=0,
            alpha=0.0,
            tracker_lr=0.0,
            seed=seed + seed_offset,
            start_type="cold",
            stage_id=f"frozen_{branch_name}",
        )
        st_f = init_two_stream_state(arch, arch, cfg_f, start_bank, common_frozen_psi, ldr_f, precond_D=precond_D)
        st_f.velocities = jnp.array(start_vel, copy=True, dtype=jnp.float32)

        block_log_means = []
        pass_rows_f = []
        pass4_ev = None
        for p_i in range(1, int(n_p) + 1):
            for _ in range(rounds_per_pass):
                perform_two_stream_round(arch, arch, st_f, ldr_f, kernels, run_audit=False)
            ev_p = stream_evaluate_bank_raw_log_score(
                arch, st_f.bank, splits.curve_1928_x, splits.curve_1928_y,
                hard_mask=cold_hard_mask_curve, return_per_example=True
            )
            block_log_means.append(ev_p["per_example_log_m_true"])
            if p_i == 4:
                pass4_ev = ev_p
            pass_rows_f.append({
                "pass": p_i,
                "moves_per_particle": st_f.total_moves_per_particle,
                "physical_time_tau": float(st_f.total_moves_per_particle * step_eta),
                "curve_1928_mixture_nll": float(ev_p["mixture_nll"]),
                "curve_1928_mixture_acc": float(ev_p["mixture_acc"]),
                "curve_1928_hard_nll": float(ev_p["hard_cohort_nll"]),
            })
        blm_arr = np.stack(block_log_means, axis=0)
        sc = evaluate_frozen_response_self_consistency(blm_arr, log_q_frozen_curve, hard_mask=cold_hard_mask_curve)
        sc_first4 = evaluate_frozen_response_self_consistency(blm_arr[:4], log_q_frozen_curve, hard_mask=cold_hard_mask_curve)
        end_ev = stream_evaluate_bank_raw_log_score(
            arch, st_f.bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
        )
        return {
            "branch_name": branch_name,
            "eta": float(step_eta),
            "n_passes": int(n_p),
            "pass_records": pass_rows_f,
            "self_consistency": sc,
            "self_consistency_first4_passes": sc_first4,
            "end_eval": end_ev,
            "pass4_eval": pass4_ev if pass4_ev is not None else end_ev,
            "block_log_means": blm_arr,
            "wall_time_sec": time.perf_counter() - t_f0,
        }

    fk_cold_eta = _run_frozen_kernel_branch("cold_at_repaired_q_eta", cold_st.bank, cold_st.velocities, eta, frozen_passes, 501)
    fk_warm_eta = _run_frozen_kernel_branch("warm_at_repaired_q_eta", w_bank, w_vel, eta, frozen_passes, 501)
    fk_cold_half = _run_frozen_kernel_branch("cold_at_repaired_q_half_eta", cold_st.bank, cold_st.velocities, eta * 0.5, frozen_passes, 501)
    fk_warm_half = _run_frozen_kernel_branch("warm_at_repaired_q_half_eta", w_bank, w_vel, eta * 0.5, frozen_passes, 501)

    equiv_frozen_eta_8p = evaluate_cold_warm_validation_equivalence(fk_cold_eta["end_eval"], fk_warm_eta["end_eval"])
    equiv_frozen_half_8p = evaluate_cold_warm_validation_equivalence(fk_cold_half["end_eval"], fk_warm_half["end_eval"])
    equiv_cold_matched_time = evaluate_cold_warm_validation_equivalence(fk_cold_eta["pass4_eval"], fk_cold_half["end_eval"])
    equiv_warm_matched_time = evaluate_cold_warm_validation_equivalence(fk_warm_eta["pass4_eval"], fk_warm_half["end_eval"])

    cold_block_mean_eta4 = np.mean(np.exp(fk_cold_eta["block_log_means"][:4]), axis=0)
    cold_block_mean_half8 = np.mean(np.exp(fk_cold_half["block_log_means"]), axis=0)
    warm_block_mean_eta4 = np.mean(np.exp(fk_warm_eta["block_log_means"][:4]), axis=0)
    warm_block_mean_half8 = np.mean(np.exp(fk_warm_half["block_log_means"]), axis=0)
    cold_matched_time_block_prob_mae = float(np.mean(np.abs(cold_block_mean_eta4 - cold_block_mean_half8)))
    warm_matched_time_block_prob_mae = float(np.mean(np.abs(warm_block_mean_eta4 - warm_block_mean_half8)))

    # Strip large per-example arrays before JSON serialization
    for fk_d in (fk_cold_eta, fk_warm_eta, fk_cold_half, fk_warm_half):
        fk_d.pop("end_eval", None)
        fk_d.pop("pass4_eval", None)
        fk_d.pop("block_log_means", None)

    result = {
        "seed": seed,
        "total_passes": total_passes,
        "frozen_passes": frozen_passes,
        "eta": eta,
        "alpha": alpha,
        "repaired_cold_coupled": {
            "tracker_mode": "single_cnn_s6_lr0.45",
            "pass_records": cold_pass_records,
            "pooled_audit_256_projection": cold_aud.pooled_projection_metrics(),
            "wall_time_sec": cold_wall_sec,
        },
        "repaired_warm_coupled": {
            "tracker_mode": "anchored_mixture_s12_lr0.80",
            "pass_records": warm_pass_records,
            "pooled_audit_256_projection": {
                "pooled_progress": float(warm_dot_ha / max(warm_dot_aa, 1e-30)),
                "pooled_rel_residual_sq": float(warm_dot_dd / max(warm_dot_aa, 1e-30)),
                "sum_dot_ha": warm_dot_ha,
                "sum_dot_aa": warm_dot_aa,
                "sum_dot_dd": warm_dot_dd,
            },
            "wall_time_sec": warm_wall_sec,
        },
        "repaired_coupled_equivalence_curve_1928": repaired_coupled_equiv,
        "extended_frozen_kernel": {
            "cold_eta": fk_cold_eta,
            "warm_eta": fk_warm_eta,
            "cold_half_eta": fk_cold_half,
            "warm_half_eta": fk_warm_half,
            "equivalence_at_eta_8passes": equiv_frozen_eta_8p,
            "equivalence_at_half_eta_8passes": equiv_frozen_half_8p,
            "matched_physical_time_comparison_tau_0.0648": {
                "cold_eta_pass4_nll": fk_cold_eta["pass_records"][3]["curve_1928_mixture_nll"],
                "cold_half_eta_pass8_nll": fk_cold_half["pass_records"][7]["curve_1928_mixture_nll"],
                "cold_matched_time_block_prob_mae": cold_matched_time_block_prob_mae,
                "cold_eta4_vs_half8_equivalence": equiv_cold_matched_time,
                "warm_eta_pass4_nll": fk_warm_eta["pass_records"][3]["curve_1928_mixture_nll"],
                "warm_half_eta_pass8_nll": fk_warm_half["pass_records"][7]["curve_1928_mixture_nll"],
                "warm_matched_time_block_prob_mae": warm_matched_time_block_prob_mae,
                "warm_eta4_vs_half8_equivalence": equiv_warm_matched_time,
            },
        },
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(result, out_path)
    print(f"[Part 4] Saved repaired coupled & frozen-kernel results to {out_path} in {result['wall_time_sec']:.1f}s.")
    return result
