"""Cold-Start PrO-EFP Experiment: Train EFP directly from random prior draws (no Deep Ensemble warm start).

Compares at matched gradient passes from the exact same initial random draws theta_0 ~ Pi:
  1. Cold-Start Deep Ensemble (independent SGD + momentum 0.9 on unweighted CE + V(theta)/n).
  2. Cold-Start PrO-EFP (persistent particles evolving from Pi under responsibility-weighted EFP
     drift w_i^(j) = phi_i(theta^(j)) / z_i, block-tracked z_t, and SGHMC noise).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_tier0_fmnist_cnn,
    build_tier1_resnet20_frn,
)
from pro_efp.nn.core import (
    adaptive_data_grad_batch,
    block_tracking_update_logz,
    evaluate_bank_features_chunked,
    prepare_batch_images,
    sghmc_step_vector,
)
from pro_efp.nn.data import NNDataset, load_cifar10, load_fashion_mnist
from pro_efp.nn.methods import (
    build_compiled_efp_mover,
    compute_initial_logz0,
    init_efp_state,
    perform_outer_efp_iteration,
    train_deep_ensemble,
)
from pro_efp.nn.metrics import (
    compute_final_certificate,
     compute_probe_disagreement_and_movement,
    evaluate_predictor_on_split,
    predict_bank_probs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nn"


def compute_specialization_metrics(
    arch: ArchitectureSpec,
    bank: jnp.ndarray,
    images: jnp.ndarray,
    labels: jnp.ndarray,
    eps: float,
) -> Dict[str, float]:
    """Measure generalist vs. specialist behavior across the N particles on a split:
      - mixture_nll_eps, mixture_nll_raw, mixture_acc
      - mean_member_nll_eps, mean_member_nll_raw, mean_member_acc
      - ensemble_nll_gain_raw = mean_member_nll_raw - mixture_nll_raw
      - ensemble_acc_gain = mixture_acc - mean_member_acc
      - pairwise_jsd: mean pairwise JSD between members
      - mean_effective_particles: exp(H(r_i)) where r_{ij} = phi_i(theta^(j)) / sum_l phi_i(theta^(l))
      - max_member_coverage_prob: mean_i max_j phi_i(theta^(j))
      - oracle_top1_coverage: fraction of examples where at least one member predicts the true label
    """
    pred = predict_bank_probs(arch, bank, images, eps=eps, return_member_probs=True)
    p_bar_eps = pred["p_bar_eps"]          # (M, K)
    p_bar_raw = pred["p_bar_raw"]          # (M, K)
    mem_eps = pred["member_probs_eps"]     # (N, M, K)
    mem_raw = pred["member_probs_raw"]     # (N, M, K)
    y_np = np.asarray(labels, dtype=np.int32)
    n_particles, m_examples, _ = mem_eps.shape
    idx = np.arange(m_examples)

    # Mixture metrics
    mix_nll_eps = float(-np.mean(np.log(np.clip(p_bar_eps[idx, y_np], 1e-300, 1.0))))
    mix_nll_raw = float(-np.mean(np.log(np.clip(p_bar_raw[idx, y_np], 1e-300, 1.0))))
    mix_acc = float(np.mean(np.argmax(p_bar_raw, axis=-1) == y_np))

    # Individual member metrics
    mem_nlls_eps = []
    mem_nlls_raw = []
    mem_accs = []
    mem_correct_matrix = np.zeros((n_particles, m_examples), dtype=bool)
    phi_true = np.zeros((n_particles, m_examples), dtype=np.float64)

    for j in range(n_particles):
        p_j_eps = mem_eps[j]
        p_j_raw = mem_raw[j]
        phi_true[j] = p_j_eps[idx, y_np]
        mem_nlls_eps.append(float(-np.mean(np.log(np.clip(p_j_eps[idx, y_np], 1e-300, 1.0)))))
        mem_nlls_raw.append(float(-np.mean(np.log(np.clip(p_j_raw[idx, y_np], 1e-300, 1.0)))))
        pred_j = np.argmax(p_j_raw, axis=-1)
        mem_accs.append(float(np.mean(pred_j == y_np)))
        mem_correct_matrix[j] = (pred_j == y_np)

    mean_mem_nll_eps = float(np.mean(mem_nlls_eps))
    mean_mem_nll_raw = float(np.mean(mem_nlls_raw))
    mean_mem_acc = float(np.mean(mem_accs))

    # Responsibilities r_{ij} = phi_i(theta^(j)) / sum_l phi_i(theta^(l))
    sum_phi = np.sum(phi_true, axis=0, keepdims=True)  # (1, M)
    resp = phi_true / np.clip(sum_phi, 1e-300, None)   # (N, M)
    resp_entropy = -np.sum(resp * np.log(np.clip(resp, 1e-300, 1.0)), axis=0)  # (M,)
    eff_particles = float(np.mean(np.exp(resp_entropy)))

    # Hard/ambiguous subset (bottom 15% of mixture true-class probability)
    hard_cutoff = np.quantile(p_bar_eps[idx, y_np], 0.15)
    hard_mask = p_bar_eps[idx, y_np] <= hard_cutoff
    eff_particles_hard = float(np.mean(np.exp(resp_entropy[hard_mask])))
    max_resp_hard = float(np.mean(np.max(resp[:, hard_mask], axis=0)))

    # Pairwise JSD across all examples
    jsd_pairs = []
    for j in range(n_particles):
        for l in range(j + 1, n_particles):
            p_j = np.clip(mem_raw[j], 1e-300, 1.0)
            p_l = np.clip(mem_raw[l], 1e-300, 1.0)
            m_jl = 0.5 * (p_j + p_l)
            kl_j = np.sum(p_j * (np.log(p_j) - np.log(m_jl)), axis=-1)
            kl_l = np.sum(p_l * (np.log(p_l) - np.log(m_jl)), axis=-1)
            jsd_pairs.append(float(np.mean(0.5 * (kl_j + kl_l))))
    pairwise_jsd = float(np.mean(jsd_pairs)) if jsd_pairs else 0.0

    return {
        "mixture_nll_eps": mix_nll_eps,
        "mixture_nll_raw": mix_nll_raw,
        "mixture_acc": mix_acc,
        "mean_member_nll_eps": mean_mem_nll_eps,
        "mean_member_nll_raw": mean_mem_nll_raw,
        "mean_member_acc": mean_mem_acc,
        "min_member_acc": float(np.min(mem_accs)),
        "max_member_acc": float(np.max(mem_accs)),
        "ensemble_nll_gain_eps": float(mean_mem_nll_eps - mix_nll_eps),
        "ensemble_nll_gain_raw": float(mean_mem_nll_raw - mix_nll_raw),
        "ensemble_acc_gain": float(mix_acc - mean_mem_acc),
        "pairwise_jsd": pairwise_jsd,
        "mean_effective_particles": eff_particles,
        "hard15_effective_particles": eff_particles_hard,
        "hard15_max_responsibility": max_resp_hard,
        "max_member_coverage_prob": float(np.mean(np.max(phi_true, axis=0))),
        "oracle_top1_coverage": float(np.mean(np.any(mem_correct_matrix, axis=0))),
    }


def run_cold_start_pro_efp(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    n_particles: int = 8,
    main_passes: int = 30,
    final_passes: int = 10,
    final_discard: int = 5,
    eta_init: float = 0.003,
    eta_final: float = 0.0003,
    gamma: float = 0.1,
    eps: float = 0.02,
    tau: float = 0.1,
    beta0: float = 0.2,
    b_theta: int = 512,
    b_z: int = 4096,
    r_moves: int = 2,
    clip_thresh: float = 50.0,
    noise_on: bool = True,
    seed: int = 11,
) -> Dict[str, Any]:
    """Run PrO-EFP starting directly from theta_0 ~ Pi (cold start) using build_compiled_efp_mover
    and perform_outer_efp_iteration.
    """
    t0 = time.perf_counter()
    n_train = dataset.n_train
    b_th = min(b_theta, n_train)
    b_trk = min(b_z, n_train)
    moves_per_pass = math.ceil(float(n_train) / float(b_th))
    outer_steps_per_pass = max(1, math.ceil(float(moves_per_pass) / float(r_moves)))

    # 1. Sample initial bank from prior Pi (using exact same seed key as train_deep_ensemble)
    root_key = jax.random.PRNGKey(10_000 * int(seed) + 1)
    init_key, _ = jax.random.split(root_key)
    bank = arch.sample_prior(init_key, n_particles)
    precond_D = jnp.ones((arch.dim,), dtype=jnp.float32)

    # 2. Initial logz_0 from prior bank (~ log(1/K))
    logz0 = compute_initial_logz0(arch, dataset, bank, eps=eps, seed=seed)

    st = init_efp_state(
        arch,
        dataset,
        bank,
        logz0,
        beta0=beta0,
        eta=eta_init,
        gamma=gamma,
        precond_D=precond_D,
        clip_thresh=clip_thresh,
        eps=eps,
        seed=seed,
        tau=tau,
        b_theta=b_th,
        b_z=b_trk,
        r_moves=r_moves,
        use_control_variates=False,
    )
    mover = build_compiled_efp_mover(
        arch, dataset, eps=eps, tau=tau, use_control_variates=False, noise_on=noise_on
    )

    total_main_outer = main_passes * outer_steps_per_pass
    outer_t = 0
    pass_logs: List[Dict[str, Any]] = []
    _, prev_probe = compute_probe_disagreement_and_movement(arch, dataset, st.bank, None, eps=eps)

    # 3. Main EFP phase (evolving both bank and logz from scratch)
    for p_idx in range(1, main_passes + 1):
        for _ in range(outer_steps_per_pass):
            prog = float(outer_t) / float(max(1, total_main_outer))
            st.eta = eta_final + 0.5 * (eta_init - eta_final) * (1.0 + math.cos(math.pi * prog))
            perform_outer_efp_iteration(
                arch, dataset, st, mover, do_tracking=True, use_control_variates=False
            )
            outer_t += 1

        if p_idx in (1, 5, 10, 15, 20, 25, main_passes):
            val_sp = compute_specialization_metrics(
                arch, st.bank, dataset.val_images, dataset.val_labels, eps=eps
            )
            pr_st, prev_probe = compute_probe_disagreement_and_movement(
                arch, dataset, st.bank, prev_probe, eps=eps
            )
            pass_logs.append(
                {
                    "pass": p_idx,
                    "eta_t": st.eta,
                    "val_mixture_nll_eps": val_sp["mixture_nll_eps"],
                    "val_mixture_acc": val_sp["mixture_acc"],
                    "val_mean_member_acc": val_sp["mean_member_acc"],
                    "val_ensemble_acc_gain": val_sp["ensemble_acc_gain"],
                    "probe_pairwise_jsd": pr_st["pairwise_jsd"],
                    "probe_d_pred": pr_st["d_pred"],
                }
            )
            print(
                f"    [Cold-EFP Pass {p_idx:2d}/{main_passes}] val_acc={val_sp['mixture_acc']*100:.2f}% "
                f"(member={val_sp['mean_member_acc']*100:.2f}%, gain=+{val_sp['ensemble_acc_gain']*100:.2f}%), "
                f"val_nll={val_sp['mixture_nll_eps']:.4f}, JSD={pr_st['pairwise_jsd']:.4f}"
            )

    # 4. Freeze logz_T and run final_passes (discard first 5, retain last 5)
    logz_T = jnp.array(st.logz, copy=True)
    st.eta = eta_final
    retained = []
    for f_idx in range(1, final_passes + 1):
        for _ in range(outer_steps_per_pass):
            perform_outer_efp_iteration(
                arch, dataset, st, mover, do_tracking=False, use_control_variates=False
            )
        if f_idx > final_discard:
            retained.append(jnp.array(st.bank, copy=True))

    retained_checkpoints = jnp.stack(retained, axis=0)
    wall_sec = time.perf_counter() - t0
    return {
        "final_bank": st.bank,
        "retained_checkpoints": retained_checkpoints,
        "logz_T": logz_T,
        "pass_logs": pass_logs,
        "wall_time_sec": wall_sec,
        "total_passes": main_passes + final_passes,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Cold-Start PrO-EFP vs Cold-Start Deep Ensemble.")
    parser.add_argument(
        "--mode",
        type=str,
        default="two_stream",
        choices=["two_stream", "legacy"],
        help="Execution mode: 'two_stream' (shared two-stream raw log-score trainer) or 'legacy'.",
    )
    parser.add_argument("--job", type=str, default="all", help="For two_stream mode: 'all' or comma-separated job IDs (0..7).")
    parser.add_argument("--coupled-passes", type=int, default=24)
    parser.add_argument("--wall-limit-sec", type=float, default=28_800.0)
    parser.add_argument("--reporting-reserve-sec", type=float, default=600.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--tier", type=str, default="tier0", choices=["tier0", "tier1"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--main-passes", type=int, default=30)
    parser.add_argument("--final-passes", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.1)
    args = parser.parse_args()

    if args.mode == "two_stream":
        from pro_efp.nn.two_stream_runner import run_overnight_queue

        job_list = [0, 1, 2, 3, 4, 5, 6, 7] if args.job.strip().lower() == "all" else [int(x) for x in args.job.split(",") if x.strip()]
        run_overnight_queue(
            seed=args.seed,
            coupled_passes=args.coupled_passes,
            wall_limit_sec=args.wall_limit_sec,
            reporting_reserve_sec=args.reporting_reserve_sec,
            jobs=job_list,
            force=args.force,
        )
        return

    if args.tier == "tier0":
        dataset = load_fashion_mnist()
        arch = build_tier0_fmnist_cnn()
        eps = 0.02
        de_lr0 = 0.05
        eta_init = 0.03 * args.tau
        eta_final = 0.003 * args.tau
    else:
        dataset = load_cifar10()
        arch = build_tier1_resnet20_frn()
        eps = 0.05
        de_lr0 = 0.10
        eta_init = 0.05 * args.tau
        eta_final = 0.005 * args.tau

    total_epochs = args.main_passes + args.final_passes
    print(
        f"\n=== Cold-Start Comparison on {args.tier} (seed={args.seed}, N={args.particles}, "
        f"total_passes={total_epochs}, eps={eps}, tau={args.tau}) ==="
    )

    # 1. Cold-Start Deep Ensemble at matched total passes (40 epochs from Pi)
    print(f"  [1/2] Running Cold-Start Deep Ensemble ({total_epochs} epochs from Pi)...")
    de_res = train_deep_ensemble(
        arch, dataset, n_particles=args.particles, epochs=total_epochs, seed=args.seed, lr0=de_lr0
    )
    de_test_spec = compute_specialization_metrics(
        arch, de_res.members, dataset.test_images, dataset.test_labels, eps=eps
    )
    de_test_std = evaluate_predictor_on_split(
        arch, de_res.members, dataset.test_images, dataset.test_labels, eps=eps
    )

    # 2. Cold-Start PrO-EFP from the exact same initial random draws (30 main + 10 final passes)
    print(
        f"  [2/2] Running Cold-Start PrO-EFP ({args.main_passes} main + {args.final_passes} final passes from Pi)..."
    )
    efp_res = run_cold_start_pro_efp(
        arch,
        dataset,
        n_particles=args.particles,
        main_passes=args.main_passes,
        final_passes=args.final_passes,
        eta_init=eta_init,
        eta_final=eta_final,
        eps=eps,
        tau=args.tau,
        seed=args.seed,
    )
    efp_test_spec = compute_specialization_metrics(
        arch, efp_res["final_bank"], dataset.test_images, dataset.test_labels, eps=eps
    )
    efp_test_std = evaluate_predictor_on_split(
        arch, efp_res["final_bank"], dataset.test_images, dataset.test_labels, eps=eps
    )
    efp_5n_std = evaluate_predictor_on_split(
        arch, efp_res["retained_checkpoints"], dataset.test_images, dataset.test_labels, eps=eps
    )
    cert = compute_final_certificate(
        arch,
        dataset,
        efp_res["retained_checkpoints"],
        efp_res["logz_T"],
        eps=eps,
        aug_seed_root=950_000 + args.seed,
    )

    print("\n--- Cold-Start Results on Test Set ---")
    for label, sp, st in [
        ("Cold_DE_40ep", de_test_spec, de_test_std),
        ("Cold_EFP_final_N", efp_test_spec, efp_test_std),
    ]:
        print(
            f"  {label:18s} | Mix NLL(eps): {sp['mixture_nll_eps']:.4f} | Mix NLL(raw): {sp['mixture_nll_raw']:.4f} | "
            f"Mix Acc: {sp['mixture_acc']*100:.2f}% | Mem Acc: {sp['mean_member_acc']*100:.2f}% "
            f"(Gain: +{sp['ensemble_acc_gain']*100:.2f}%) | JSD: {sp['pairwise_jsd']:.4f} | "
            f"Hard15 MaxResp: {sp['hard15_max_responsibility']:.3f} | ECE(raw): {st['raw_model']['ece']:.4f}"
        )

    out_path = RESULTS_DIR / f"{args.tier}_seed{args.seed}_cold_start_tau{args.tau:.2g}.json"
    out_data = {
        "tier": args.tier,
        "seed": args.seed,
        "n_particles": args.particles,
        "total_passes": total_epochs,
        "eps": eps,
        "tau": args.tau,
        "cold_de_test_specialization": de_test_spec,
        "cold_de_test_metrics": de_test_std,
        "cold_efp_test_specialization": efp_test_spec,
        "cold_efp_test_metrics": efp_test_std,
        "cold_efp_5n_test_metrics": efp_5n_std,
        "cold_efp_certificate": cert,
        "cold_efp_pass_logs": efp_res["pass_logs"],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved cold-start comparison to {out_path}")


if __name__ == "__main__":
    main()
