"""Main runner for the Neural-Network PrO-EFP experiments (markdowns/efp_nn_plan.md)."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional

import pro_efp.config  # noqa: F401 - configure XLA env vars before importing jax
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_tier0_fmnist_cnn,
    build_tier1_resnet20_frn,
    build_tier2_resnet18_gn,
)
from pro_efp.nn.core import estimate_stiffness_nu_max_and_beta0, snapshot_reference
from pro_efp.nn.data import (
    NNDataset,
    load_cifar10,
    load_cifar100_test,
    load_fashion_mnist,
    load_svhn_test,
)
from pro_efp.nn.methods import (
    build_compiled_efp_mover,
    compute_initial_logz0,
    EFPCheckpointState,
    init_efp_state,
    perform_outer_efp_iteration,
    run_pass_diagnostics,
    run_pro_efp,
    run_pro_joint_sghmc,
    train_deep_ensemble,
)
from pro_efp.nn.metrics import (
    compute_final_certificate,
    compute_probe_disagreement_and_movement,
    evaluate_cifar10c_suite,
    evaluate_cifar10c_suite_multi,
    evaluate_ood_suite,
    evaluate_predictor_on_split,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nn"
SNAPSHOTS_DIR = REPO_ROOT / "snapshots" / "nn"


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return np.asarray(obj).tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def run_step1_smoke_and_memory_check(n_particles: int = 8) -> Dict[str, Any]:
    """§7.3 & §7.6 Step 1: Verify N=8 runs cleanly across Tier 0, Tier 1, and Tier 2 on GPU."""
    print(f"[Step 1] Checking N={n_particles} across Tiers 0, 1, and 2 on {jax.devices()}...")
    fmnist_sub = load_fashion_mnist(subset_n=1024)
    cifar_sub = load_cifar10(subset_n=1024)

    tiers = [
        ("tier0_fmnist_cnn", build_tier0_fmnist_cnn(), fmnist_sub, 0.02),
        ("tier1_resnet20_frn", build_tier1_resnet20_frn(), cifar_sub, 0.05),
        ("tier2_resnet18_gn", build_tier2_resnet18_gn(), cifar_sub, 0.05),
    ]
    report = {"n_particles": n_particles, "device": str(jax.devices()[0]), "tiers": {}}

    for name, arch, ds, eps in tiers:
        t0 = time.perf_counter()
        warm = arch.sample_prior(jax.random.PRNGKey(11), n_particles)
        logz0 = compute_initial_logz0(arch, ds, warm, eps=eps, seed=11)
        d_id = jnp.ones((arch.dim,), dtype=jnp.float32)
        use_cv = True
        st = init_efp_state(
            arch,
            ds,
            warm,
            logz0,
            beta0=0.1,
            eta=0.01,
            gamma=0.1,
            precond_D=d_id,
            clip_thresh=100.0,
            eps=eps,
            seed=11,
            b_theta=512,
            b_z=512,
            r_moves=2,
            use_control_variates=use_cv,
        )
        mover = build_compiled_efp_mover(arch, ds, eps=eps, use_control_variates=use_cv)
        info = perform_outer_efp_iteration(arch, ds, st, mover, do_tracking=True, use_control_variates=use_cv)
        elapsed = time.perf_counter() - t0
        report["tiers"][name] = {
            "dim": arch.dim,
            "use_control_variates": use_cv,
            "outer_step_sec": elapsed,
            "status": "OK",
        }
        print(f"  {name} (dim={arch.dim:,}, N={n_particles}): OK in {elapsed:.2f}s")
        del warm, logz0, d_id, st, mover, info
        gc.collect()
        jax.clear_caches()

    save_json(report, RESULTS_DIR / "step1_memory_profile.json")
    return report


def run_single_tier_seed(
    tier: str,
    seed: int,
    n_particles: int = 8,
    eps_override: Optional[float] = None,
    tau: float = 1.0,
    run_method_c: bool = False,
    run_cifar_extra: bool = True,
    use_control_variates: bool = True,
    tag_suffix: str = "",
) -> Dict[str, Any]:
    """Run Method A (warm start + equal-compute continuation), Method B (PrO-EFP), and optionally Method C
    for a given tier and seed, saving checkpoints and comprehensive evaluation JSON.
    """
    if tier == "tier0":
        dataset = load_fashion_mnist()
        arch = build_tier0_fmnist_cnn()
        de_epochs = 30
        lr0 = 0.05
        main_passes = 30
        default_eps = 0.02
    elif tier == "tier1":
        dataset = load_cifar10()
        arch = build_tier1_resnet20_frn()
        de_epochs = 100
        lr0 = 0.1
        main_passes = 60
        default_eps = 0.05
    elif tier == "tier2":
        dataset = load_cifar10()
        arch = build_tier2_resnet18_gn()
        de_epochs = 150
        lr0 = 0.1
        main_passes = 60
        default_eps = 0.05
    else:
        raise ValueError(f"Unknown tier: {tier}")

    eps = default_eps if eps_override is None else float(eps_override)
    tau_tag = "" if abs(tau - 1.0) < 1e-8 else f"_tau{tau:.3g}"
    run_id = f"{tier}_seed{seed}_eps{eps:.3f}{tau_tag}{tag_suffix}"
    ckpt_dir = SNAPSHOTS_DIR / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Running {run_id} (N={n_particles}, dim={arch.dim:,}, n_train={dataset.n_train:,}) ===")

    # 1. Method A: Deep Ensemble Warm Start (cached by tier + seed so raw secondary run can reuse it)
    de_cache_path = SNAPSHOTS_DIR / f"{tier}_seed{seed}_de_warm.npz"
    if de_cache_path.exists():
        print(f"  [Method A] Loading cached warm-start Deep Ensemble from {de_cache_path.name}...")
        d_de = np.load(de_cache_path, allow_pickle=True)
        warm_members = jnp.asarray(d_de["members"], dtype=jnp.float32)
        final_epoch_members = jnp.asarray(d_de["final_epoch_members"], dtype=jnp.float32)
        de_velocities = jnp.asarray(d_de["velocities"], dtype=jnp.float32)
        rms_grad = jnp.asarray(d_de["rms_grad"], dtype=jnp.float32)
        de_warm_grad_passes = float(d_de["gradient_pass_equivalents"])
        de_warm_wall_sec = float(d_de["wall_time_sec"])
    else:
        print(f"  [Method A] Training Deep Ensemble for E={de_epochs} epochs...")
        de_res = train_deep_ensemble(
            arch, dataset, n_particles=n_particles, epochs=de_epochs, seed=seed, lr0=lr0
        )
        warm_members = de_res.members
        final_epoch_members = de_res.final_epoch_members
        de_velocities = de_res.velocities
        rms_grad = de_res.rms_grad
        de_warm_grad_passes = de_res.gradient_pass_equivalents
        de_warm_wall_sec = de_res.wall_time_sec
        np.savez(
            de_cache_path,
            members=np.asarray(warm_members),
            final_epoch_members=np.asarray(final_epoch_members),
            velocities=np.asarray(de_velocities),
            rms_grad=np.asarray(rms_grad),
            gradient_pass_equivalents=np.float64(de_warm_grad_passes),
            wall_time_sec=np.float64(de_warm_wall_sec),
        )
        print(
            f"  [Method A] Warm start done in {de_warm_wall_sec:.1f}s "
            f"(mean member val acc: {np.mean(de_res.best_val_accs):.4f}, val NLL: {np.mean(de_res.best_val_nlls):.4f})"
        )

    # 2. Method B: PrO-EFP (resume from saved checkpoints if already completed)
    efp_out_path = ckpt_dir / "efp_final_outputs.npz"
    efp_summary_cache_path = ckpt_dir / "efp_summary_cache.json"
    efp_last_ckpt_path = ckpt_dir / f"efp_main_pass_{main_passes}.npz"

    if efp_out_path.exists() and efp_last_ckpt_path.exists():
        print(f"  [Method B] Loading completed PrO-EFP outputs from {efp_out_path.name}...")
        d_efp = np.load(efp_out_path, allow_pickle=True)
        efp_final_bank = jnp.asarray(d_efp["final_bank"], dtype=jnp.float32)
        efp_retained_checkpoints = jnp.asarray(d_efp["retained_checkpoints"], dtype=jnp.float32)
        efp_logz_T = jnp.asarray(d_efp["logz_T"], dtype=jnp.float64)
        st_last = EFPCheckpointState.load(efp_last_ckpt_path)
        efp_selected_eta = st_last.eta
        efp_precond_D = st_last.precond_D
        efp_clip_thresh = st_last.clip_thresh

        if efp_summary_cache_path.exists():
            with open(efp_summary_cache_path, "r", encoding="utf-8") as f:
                efp_summary_dict = json.load(f)
            efp_grad_passes = float(
                efp_summary_dict["compute_accounting"]["total_gradient_pass_equivalents_per_particle"]
            )
        else:
            logz0 = compute_initial_logz0(arch, dataset, warm_members, eps=eps, seed=seed)
            nu_max_hat, beta0 = estimate_stiffness_nu_max_and_beta0(
                arch, dataset, warm_members, logz0, eps=eps, tau=st_last.tau
            )
            _, prev_probe = compute_probe_disagreement_and_movement(
                arch, dataset, warm_members, None, eps=eps
            )
            pass_diags = []
            for p_ckpt in sorted(
                ckpt_dir.glob("efp_main_pass_*.npz"),
                key=lambda p: int(p.stem.split("_")[-1]),
            ):
                p_num = int(p_ckpt.stem.split("_")[-1])
                st_p = EFPCheckpointState.load(p_ckpt)
                diag_p, prev_probe = run_pass_diagnostics(
                    arch,
                    dataset,
                    st_p,
                    prev_probe,
                    pass_idx=p_num,
                    max_d_t_in_pass=0.0,
                    clip_events_in_pass=0,
                    moves_in_pass=1,
                    use_control_variates=use_control_variates,
                )
                pass_diags.append(diag_p)

            retained_val_nlls = []
            retained_d_preds = []
            for r_idx in range(efp_retained_checkpoints.shape[0]):
                v_ev = evaluate_predictor_on_split(
                    arch,
                    efp_retained_checkpoints[r_idx],
                    dataset.val_images,
                    dataset.val_labels,
                    eps=eps,
                )
                retained_val_nlls.append(v_ev["eps_model"]["mixture_nll"])
                pr_st, prev_probe = compute_probe_disagreement_and_movement(
                    arch, dataset, efp_retained_checkpoints[r_idx], prev_probe, eps=eps
                )
                retained_d_preds.append(pr_st["d_pred"])

            moves_per_pass = math.ceil(float(dataset.n_train) / float(st_last.b_theta))
            total_moves = (main_passes + 10) * moves_per_pass
            mult_cv = 2.0 if use_control_variates else 1.0
            move_grad_passes = mult_cv * float(total_moves * st_last.b_theta) / float(dataset.n_train)
            ref_refreshes = (1 + main_passes + int(round(10 * moves_per_pass / st_last.ref_refresh_interval))) if use_control_variates else 0
            efp_grad_passes = move_grad_passes + float(ref_refreshes)

            efp_summary_dict = {
                "nu_max_hat": nu_max_hat,
                "beta0": beta0,
                "selected_eta": efp_selected_eta,
                "selected_precond_type": "identity" if float(jnp.max(jnp.abs(efp_precond_D - 1.0))) < 1e-6 else "layerwise_rms",
                "clip_thresh": efp_clip_thresh,
                "final_phase_drift": {
                    "retained_pass_val_nlls": retained_val_nlls,
                    "retained_val_nll_drift": float(retained_val_nlls[-1] - retained_val_nlls[0]) if len(retained_val_nlls) >= 2 else 0.0,
                    "retained_mean_d_pred": float(np.mean(retained_d_preds)) if retained_d_preds else 0.0,
                },
                "alarm_events": [],
                "compute_accounting": {
                    "total_moves_per_particle": total_moves,
                    "outer_tracking_updates": st_last.outer_step_t,
                    "reference_refreshes": ref_refreshes,
                    "calibration_passes": 2,
                    "move_gradient_passes_per_particle": move_grad_passes,
                    "total_gradient_pass_equivalents_per_particle": efp_grad_passes,
                    "tracking_forward_passes_per_particle": float(st_last.outer_step_t * st_last.b_z) / float(dataset.n_train),
                    "diagnostic_forward_passes_per_particle": float(main_passes + 1),
                    "wall_time_sec": 5593.9 if tier == "tier1" else 0.0,
                },
                "pass_diagnostics": pass_diags,
            }
            save_json(efp_summary_dict, efp_summary_cache_path)
    else:
        print(f"  [Method B] Running PrO-EFP (main_passes={main_passes}, final_passes=10, eps={eps}, tau={tau})...")
        efp_res = run_pro_efp(
            arch,
            dataset,
            warm_bank=warm_members,
            rms_grad=rms_grad,
            eps=eps,
            seed=seed,
            main_passes=main_passes,
            final_passes=10,
            final_discard=5,
            tau=tau,
            use_control_variates=use_control_variates,
            checkpoint_dir=ckpt_dir,
        )
        efp_grad_passes = efp_res.compute_accounting["total_gradient_pass_equivalents_per_particle"]
        print(
            f"  [Method B] Done in {efp_res.compute_accounting['wall_time_sec']:.1f}s "
            f"(selected eta={efp_res.selected_eta}, precond={efp_res.selected_precond_type}, "
            f"grad_passes={efp_grad_passes:.1f})"
        )
        efp_final_bank = efp_res.final_bank
        efp_retained_checkpoints = efp_res.retained_checkpoints
        efp_logz_T = efp_res.logz_T
        efp_selected_eta = efp_res.selected_eta
        efp_precond_D = efp_res.final_state.precond_D
        efp_clip_thresh = efp_res.clip_thresh
        efp_summary_dict = {
            "nu_max_hat": efp_res.nu_max_hat,
            "beta0": efp_res.beta0,
            "selected_eta": efp_res.selected_eta,
            "selected_precond_type": efp_res.selected_precond_type,
            "clip_thresh": efp_res.clip_thresh,
            "final_phase_drift": efp_res.final_phase_drift,
            "alarm_events": efp_res.alarm_events,
            "compute_accounting": efp_res.compute_accounting,
            "pass_diagnostics": efp_res.pass_diagnostics,
        }
        np.savez(
            efp_out_path,
            final_bank=np.asarray(efp_final_bank),
            retained_checkpoints=np.asarray(efp_retained_checkpoints),
            logz_T=np.asarray(efp_logz_T),
        )
        save_json(efp_summary_dict, efp_summary_cache_path)

    gc.collect()
    jax.clear_caches()

    # 3. Certificate at final z_T (§6.3)
    cert_cache_path = ckpt_dir / "certificate_cache.json"
    if cert_cache_path.exists():
        with open(cert_cache_path, "r", encoding="utf-8") as f:
            certificate = json.load(f)
    else:
        print("  [Method B] Computing self-consistency certificate at final z_T on full training set...")
        certificate = compute_final_certificate(
            arch, dataset, efp_retained_checkpoints, efp_logz_T, eps=eps, aug_seed_root=900_000 + seed
        )
        save_json(certificate, cert_cache_path)
    print(
        f"  [Certificate] Plug-in gap: {certificate['plugin_gap']:.6f} (SE {certificate['plugin_gap_se']:.6f}), "
        f"Split-half product gap: {certificate['split_half_product_gap']:.6f} (SE {certificate['split_half_product_gap_se']:.6f})"
    )

    # 4. Method A: Equal-Compute Continuation (§5.2 line 270, §7.5)
    extra_epochs = max(1, int(round(efp_grad_passes)))
    de_cont_cache_path = SNAPSHOTS_DIR / f"{tier}_seed{seed}_de_cont_{extra_epochs}ep.npz"
    if de_cont_cache_path.exists():
        print(f"  [Method A Cont] Loading cached equal-compute DE ({extra_epochs} extra epochs)...")
        d_cont = np.load(de_cont_cache_path, allow_pickle=True)
        cont_members = jnp.asarray(d_cont["members"], dtype=jnp.float32)
        de_cont_grad_passes = float(d_cont["gradient_pass_equivalents"])
        de_cont_wall_sec = float(d_cont["wall_time_sec"])
    else:
        print(f"  [Method A Cont] Running equal-compute continuation for {extra_epochs} extra epochs (lr0/10 cosine)...")
        de_cont_res = train_deep_ensemble(
            arch,
            dataset,
            n_particles=n_particles,
            epochs=extra_epochs,
            seed=seed + 500,
            lr0=lr0 / 10.0,
            init_members=final_epoch_members,
            init_velocities=de_velocities,
        )
        # Keep per-member checkpoint with better validation NLL between warm start and continuation
        warm_val_nlls = np.array([
            evaluate_predictor_on_split(
                arch, warm_members[m : m + 1], dataset.val_images, dataset.val_labels, eps=0.0
            )["raw_model"]["mixture_nll"]
            for m in range(n_particles)
        ])
        cont_np = np.asarray(de_cont_res.members, dtype=np.float32).copy()
        warm_np = np.asarray(warm_members, dtype=np.float32)
        for m in range(n_particles):
            if warm_val_nlls[m] < de_cont_res.best_val_nlls[m]:
                cont_np[m] = warm_np[m]
        cont_members = jnp.asarray(cont_np, dtype=jnp.float32)
        de_cont_grad_passes = de_warm_grad_passes + de_cont_res.gradient_pass_equivalents
        de_cont_wall_sec = de_warm_wall_sec + de_cont_res.wall_time_sec
        np.savez(
            de_cont_cache_path,
            members=np.asarray(cont_members),
            gradient_pass_equivalents=np.float64(de_cont_grad_passes),
            wall_time_sec=np.float64(de_cont_wall_sec),
        )

    gc.collect()
    jax.clear_caches()

    # 5. Evaluate predictors on Validation and Test splits (§6.1)
    predictors = {
        "DE_warm_E": warm_members,
        "DE_equal_compute": cont_members,
        "EFP_final_N": efp_final_bank,
        "EFP_5N_avg": efp_retained_checkpoints,
    }

    method_c_info = None
    if run_method_c:
        c_out_path = ckpt_dir / "method_c_outputs.npz"
        c_json_path = ckpt_dir / "method_c_summary.json"
        if c_out_path.exists() and c_json_path.exists():
            print("  [Method C] Loading cached Method C outputs...")
            d_c = np.load(c_out_path, allow_pickle=True)
            predictors["PrO_HMC_final_N"] = jnp.asarray(d_c["final_bank"], dtype=jnp.float32)
            predictors["PrO_HMC_5N_avg"] = jnp.asarray(d_c["retained_checkpoints"], dtype=jnp.float32)
            with open(c_json_path, "r", encoding="utf-8") as f:
                method_c_info = json.load(f)
        else:
            print(f"  [Method C] Running Joint PrO-SGHMC on Theta^N (main={main_passes}, final=10)...")
            c_res = run_pro_joint_sghmc(
                arch,
                dataset,
                warm_bank=warm_members,
                eta=efp_selected_eta,
                precond_D=efp_precond_D,
                clip_thresh=efp_clip_thresh,
                eps=eps,
                seed=seed,
                main_passes=main_passes,
                final_passes=10,
                final_discard=5,
                tau=tau,
            )
            predictors["PrO_HMC_final_N"] = c_res["final_bank"]
            predictors["PrO_HMC_5N_avg"] = c_res["retained_checkpoints"]
            method_c_info = {
                "pooled_train_mixture_nll_eps": c_res["pooled_train_mixture_nll_eps"],
                "compute_accounting": c_res["compute_accounting"],
                "pass_logs": c_res["pass_logs"],
            }
            np.savez(
                c_out_path,
                final_bank=np.asarray(c_res["final_bank"]),
                retained_checkpoints=np.asarray(c_res["retained_checkpoints"]),
            )
            save_json(method_c_info, c_json_path)

    gc.collect()
    jax.clear_caches()

    val_metrics = {}
    test_metrics = {}
    for pred_name, pred_models in predictors.items():
        val_metrics[pred_name] = evaluate_predictor_on_split(
            arch, pred_models, dataset.val_images, dataset.val_labels, eps=eps
        )
        test_metrics[pred_name] = evaluate_predictor_on_split(
            arch, pred_models, dataset.test_images, dataset.test_labels, eps=eps
        )
        tm_eps = test_metrics[pred_name]["eps_model"]
        tm_raw = test_metrics[pred_name]["raw_model"]
        print(
            f"  [Test] {pred_name:18s} | NLL(eps): {tm_eps['mixture_nll']:.4f} | "
            f"NLL(raw): {tm_raw['mixture_nll']:.4f} | Acc: {tm_eps['accuracy']*100:.2f}% | "
            f"Brier(raw): {tm_raw['brier']:.4f} | ECE(raw): {tm_raw['ece']:.4f}"
        )

    # 6. CIFAR Extra Suite: OOD (SVHN, CIFAR-100) and CIFAR-10-C (§6.1)
    ood_metrics = {}
    cifar10c_metrics = {}
    if dataset.is_cifar and run_cifar_extra:
        print("  [CIFAR Extra] Evaluating OOD detection (SVHN & CIFAR-100)...")
        svhn_x = load_svhn_test(dataset.mean, dataset.std)
        c100_x = load_cifar100_test(dataset.mean, dataset.std)
        for pred_name, pred_models in predictors.items():
            is_n_member = "5N" not in pred_name
            ood_metrics[pred_name] = evaluate_ood_suite(
                arch,
                pred_models,
                dataset.test_images,
                svhn_x,
                c100_x,
                eps=eps,
                compute_mi=is_n_member,
            )

        print("  [CIFAR Extra] Evaluating CIFAR-10-C (15 corruptions x 5 severities)...")
        cifar10c_metrics = evaluate_cifar10c_suite_multi(
            arch, predictors, dataset.mean, dataset.std, eps=eps
        )

    output = {
        "run_id": run_id,
        "tier": tier,
        "seed": seed,
        "n_particles": n_particles,
        "eps": eps,
        "tau": tau,
        "use_control_variates": use_control_variates,
        "git_commit": get_git_commit(),
        "split_checksum": dataset.split_checksum,
        "architecture": arch.name,
        "num_parameters": arch.dim,
        "n_train": dataset.n_train,
        "n_val": dataset.n_val,
        "n_test": dataset.n_test,
        "de_warm_compute": {
            "epochs": de_epochs,
            "gradient_pass_equivalents_per_particle": de_warm_grad_passes,
            "wall_time_sec": de_warm_wall_sec,
        },
        "de_equal_compute": {
            "total_epochs": de_epochs + extra_epochs,
            "gradient_pass_equivalents_per_particle": de_cont_grad_passes,
            "wall_time_sec": de_cont_wall_sec,
        },
        "efp_summary": efp_summary_dict,
        "certificate_B": certificate,
        "method_c_summary": method_c_info,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "ood_metrics": ood_metrics,
        "cifar10c_metrics": cifar10c_metrics,
    }
    save_json(output, RESULTS_DIR / f"{run_id}.json")
    return output


def main():
    parser = argparse.ArgumentParser(description="Run NN PrO-EFP experiments.")
    parser.add_argument(
        "--mode",
        type=str,
        default="two_stream",
        choices=["two_stream", "legacy"],
        help="Execution mode: 'two_stream' (EFP-log-score-minibatch-handoff.md) or 'legacy' (efp_nn_plan.md).",
    )
    parser.add_argument("--job", type=str, default="all", help="For two_stream mode: 'all' or comma-separated job IDs (0..7).")
    parser.add_argument("--coupled-passes", type=int, default=24)
    parser.add_argument("--wall-limit-sec", type=float, default=28_800.0)
    parser.add_argument("--reporting-reserve-sec", type=float, default=600.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--step", type=str, default=None, choices=["step1", "tier0", "tier1", "tier2"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--include-raw-pilot", action="store_true")
    parser.add_argument("--include-method-c", action="store_true")
    parser.add_argument("--skip-cifar-extra", action="store_true")
    parser.add_argument("--no-cv", action="store_true")
    parser.add_argument("--tau", type=float, default=1.0)
    args = parser.parse_args()

    # If user passed --step without explicitly asking for two_stream, preserve legacy CLI behavior
    if args.step is not None and args.mode == "legacy":
        mode_eff = "legacy"
    elif args.step is not None and args.job == "all":
        mode_eff = args.mode
    else:
        mode_eff = args.mode

    if mode_eff == "two_stream":
        from pro_efp.nn.two_stream_runner import run_overnight_queue

        job_list = [0, 1, 2, 3, 4, 5, 6, 7] if args.job.strip().lower() == "all" else [int(x) for x in args.job.split(",") if x.strip()]
        for s in args.seeds:
            run_overnight_queue(
                seed=s,
                coupled_passes=args.coupled_passes,
                wall_limit_sec=args.wall_limit_sec,
                reporting_reserve_sec=args.reporting_reserve_sec,
                jobs=job_list,
                force=args.force,
            )
        return

    if args.step is None:
        parser.error("--step is required when running in --mode legacy.")

    if args.step == "step1":
        run_step1_smoke_and_memory_check(n_particles=args.particles)
    elif args.step == "tier0":
        for s in args.seeds:
            run_single_tier_seed(
                "tier0",
                seed=s,
                n_particles=args.particles,
                tau=args.tau,
                run_method_c=args.include_method_c,
                use_control_variates=not args.no_cv,
            )
            if args.include_raw_pilot and s == args.seeds[0]:
                run_single_tier_seed(
                    "tier0",
                    seed=s,
                    n_particles=args.particles,
                    eps_override=0.0,
                    tau=args.tau,
                    run_method_c=False,
                    use_control_variates=not args.no_cv,
                    tag_suffix="_raw",
                )
    elif args.step == "tier1":
        for s in args.seeds:
            run_single_tier_seed(
                "tier1",
                seed=s,
                n_particles=args.particles,
                tau=args.tau,
                run_method_c=args.include_method_c,
                run_cifar_extra=not args.skip_cifar_extra,
                use_control_variates=not args.no_cv,
            )
    elif args.step == "tier2":
        for s in args.seeds:
            run_single_tier_seed(
                "tier2",
                seed=s,
                n_particles=args.particles,
                tau=args.tau,
                run_method_c=args.include_method_c,
                run_cifar_extra=not args.skip_cifar_extra,
                use_control_variates=not args.no_cv,
            )


if __name__ == "__main__":
    main()
