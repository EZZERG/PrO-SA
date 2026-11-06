"""Resumable, wall-time-bounded experiment orchestrator for the Two-Stream Raw Log-Score PrO-EFP
commissioning and overnight FashionMNIST queue (markdowns/EFP-log-score-minibatch-handoff.md §6–9).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pro_efp.config  # noqa: F401 - configure XLA env vars before importing jax
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_prior_variance_preconditioner,
    build_synthetic_mlp,
    build_tier0_fmnist_cnn,
    sample_cold_tracker_params,
)
from pro_efp.nn.core import (
    compute_b_factor,
    compute_tracker_log_target,
    discrete_prior_stationary_variance,
    raw_labelled_log_probs_from_logits,
    raw_logit_data_descent_force,
    raw_particle_data_grad_batch,
    raw_particle_weights_from_log_probs,
    raw_sghmc_step_vector,
    tracker_kl_loss_from_log_probs,
)
from pro_efp.nn.data import (
    FreshStreamBatchSource,
    HostFashionMNISTSplits,
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
    load_host_fashion_mnist_splits,
)
from pro_efp.nn.methods import (
    TwoStreamAuditState,
    TwoStreamCheckpointState,
    TwoStreamConfig,
    build_compiled_two_stream_kernels,
    calibrate_inner_kernel_at_fixed_q,
    calibrate_tracker_fit_rate,
    init_two_stream_audit_state,
    init_two_stream_state,
    initialize_warm_tracker,
    perform_two_stream_round,
    run_two_stream_passes,
    sample_saved_cold_prior_bank,
    train_deep_ensemble_host,
)
from pro_efp.nn.metrics import (
    compute_labelled_log_probs_bank_and_tracker,
    evaluate_cold_warm_validation_equivalence,
    evaluate_frozen_response_self_consistency,
    stream_evaluate_bank_raw_log_score,
    stream_evaluate_tracker_raw_log_score,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "nn" / "two_stream"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "snapshots" / "nn" / "two_stream"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures" / "nn" / "two_stream"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return np.asarray(obj).tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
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


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def get_host_and_device_memory() -> Dict[str, Any]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    max_rss_kb = int(ru.ru_maxrss)
    vm_hwm_kb = max_rss_kb
    vm_rss_kb = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    vm_hwm_kb = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    vm_rss_kb = int(line.split()[1])
    except Exception:
        pass

    dev = jax.devices()[0]
    mstats = dev.memory_stats() if hasattr(dev, "memory_stats") else {}
    if mstats is None:
        mstats = {}
    return {
        "device": str(dev),
        "host_max_rss_kb": max_rss_kb,
        "host_vm_hwm_kb": vm_hwm_kb,
        "host_vm_rss_kb": vm_rss_kb,
        "device_bytes_in_use": int(mstats.get("bytes_in_use", 0)),
        "device_peak_bytes_in_use": int(mstats.get("peak_bytes_in_use", 0)),
        "device_bytes_limit": int(mstats.get("bytes_limit", 0)),
        "device_num_allocs": int(mstats.get("num_allocs", 0)),
    }


def run_data_size_independence_worker(mode: str, n_rows: int, out_json: Path) -> Dict[str, Any]:
    """Fresh-process worker for Section 7 Gate 2 (Data-size independence)."""
    t0 = time.perf_counter()
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)
    bank0, _ = sample_saved_cold_prior_bank(arch, n_particles=8, seed=11)
    psi0 = sample_cold_tracker_params(arch, jax.random.PRNGKey(999), dtype=jnp.float32)

    if mode == "stateless_generator":
        src: Any = StatelessGeneratorBatchSource(
            n_rows=int(n_rows), image_shape=(28, 28, 1), num_classes=10, seed=1729
        )
        eff_n_train = int(n_rows)
        audit_x, audit_y = src.get_batch_by_indices(np.arange(256, dtype=np.int64))
    elif mode == "id_free_stream":
        src = FreshStreamBatchSource(
            n_rows_nominal=int(n_rows), image_shape=(28, 28, 1), num_classes=10, seed=31415
        )
        eff_n_train = int(n_rows)
        audit_x, audit_y = src.sample_fresh_batch(np.asarray(jax.random.PRNGKey(4242), dtype=np.uint32), 256)
    else:
        raise ValueError(f"Unknown worker mode: {mode}")

    cfg = TwoStreamConfig(
        n_particles=8,
        n_train=eff_n_train,
        c_d=2345.21,
        eta=0.0003,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=1,
        tracker_lr=0.1,
        seed=11,
        start_type="cold",
        stage_id=f"gate2_{mode}_{eff_n_train}",
        experiment_id=f"gate2_{mode}_{eff_n_train}",
    )
    loader = TwoStreamBatchLoader(src, n_particles=8, seed=11)
    st = init_two_stream_state(arch, arch, cfg, bank0, psi0, loader, precond_D=precond_D)
    kernels = build_compiled_two_stream_kernels(
        arch=arch, tracker_arch=arch, n_train=eff_n_train, c_d=cfg.c_d, gamma=cfg.gamma
    )
    audit_st = init_two_stream_audit_state(
        arch, arch, st.bank, st.tracker_params, audit_x, audit_y, start_type="cold"
    )

    for _ in range(6):
        perform_two_stream_round(
            arch, arch, st, loader, kernels, audit_state=audit_st, x_256=audit_x, y_256=audit_y
        )
    jax.block_until_ready(st.bank)
    jax.block_until_ready(st.tracker_params)

    ckpt_path = out_json.with_suffix(".ckpt.npz")
    st.save_atomic(ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)

    closure_large_arrays = []
    for k_name, fn in kernels.items():
        if not callable(fn):
            continue
        raw_fn = getattr(fn, "__wrapped__", fn)
        if hasattr(raw_fn, "__closure__") and raw_fn.__closure__:
            for cell in raw_fn.__closure__:
                c_val = cell.cell_contents
                if isinstance(c_val, (np.ndarray, jnp.ndarray)) and c_val.size >= eff_n_train:
                    closure_large_arrays.append({"kernel": k_name, "shape": list(c_val.shape)})

    mem = get_host_and_device_memory()
    inv = st.inventory_arrays()
    if ckpt_path.exists():
        ckpt_path.unlink()
    prev_p = ckpt_path.parent / f"{ckpt_path.stem}_prev{ckpt_path.suffix}"
    if prev_p.exists():
        prev_p.unlink()

    res = {
        "mode": mode,
        "n_rows": eff_n_train,
        "rounds_executed": int(st.round_t),
        "moves_per_particle": int(st.total_moves_per_particle),
        "checkpoint_bytes": ckpt_bytes,
        "array_inventory": inv["arrays"],
        "total_persistent_array_bytes": int(inv["total_nbytes"]),
        "closure_large_arrays": closure_large_arrays,
        "loader_holds_full_array": bool(hasattr(src, "images")),
        "memory": mem,
        "wall_time_sec": time.perf_counter() - t0,
    }
    save_json_atomic(res, out_json)
    return res


def run_section6_detailed_measurements() -> Dict[str, Any]:
    """Run Section 6.1–6.4 fixtures and record exact measured vs expected values for the Section 9 report."""
    # 6.1 Particle and tracker derivatives
    logits_120 = jnp.array([[120.0, 0.0, 0.0]], dtype=jnp.float32)
    y_120 = jnp.array([1], dtype=jnp.int32)
    log_p_f32 = raw_labelled_log_probs_from_logits(logits_120, y_120)
    log_q_f32 = jnp.array([-120.0], dtype=jnp.float32)
    w_120_f32 = float(raw_particle_weights_from_log_probs(log_p_f32, log_q_f32)[0])
    f_120_f32 = float(raw_logit_data_descent_force(logits_120, y_120, log_q_f32)[0, 1])

    logits_120_64 = jnp.array([[120.0, 0.0, 0.0]], dtype=jnp.float64)
    log_q_64 = jnp.array([-120.0], dtype=jnp.float64)
    w_120_f64 = float(
        raw_particle_weights_from_log_probs(
            raw_labelled_log_probs_from_logits(logits_120_64, y_120), log_q_64
        )[0]
    )
    f_120_f64 = float(raw_logit_data_descent_force(logits_120_64, y_120, log_q_64)[0, 1])

    w_small = float(
        raw_particle_weights_from_log_probs(
            jnp.array([math.log(1e-4)], dtype=jnp.float32),
            jnp.array([math.log(0.4)], dtype=jnp.float32),
        )[0]
    )

    arch_syn = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=12, num_classes=4)
    th_syn = arch_syn.sample_prior(jax.random.PRNGKey(101), 1, dtype=jnp.float32)[0]
    x_syn = jax.random.normal(jax.random.PRNGKey(102), (8, 4, 4, 1), dtype=jnp.float32)
    y_syn = jnp.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=jnp.int32)
    lq_syn = jnp.full((8,), -1.2, dtype=jnp.float32)
    g_b1 = np.asarray(raw_particle_data_grad_batch(arch_syn, th_syn, x_syn, y_syn, lq_syn, b_factor=1.0))
    g_b10 = np.asarray(raw_particle_data_grad_batch(arch_syn, th_syn, x_syn, y_syn, lq_syn, b_factor=10.0))
    b_scale_rel_err = float(np.max(np.abs(g_b10 - 10.0 * g_b1)) / max(np.max(np.abs(g_b10)), 1e-12))

    # Float32 vs Float64 gradient comparison on ordinary inputs
    th_64 = jnp.asarray(th_syn, dtype=jnp.float64)
    x_64 = jnp.asarray(x_syn, dtype=jnp.float64)
    lq_64 = jnp.asarray(lq_syn, dtype=jnp.float64)
    g_b1_64 = np.asarray(raw_particle_data_grad_batch(arch_syn, th_64, x_64, y_syn, lq_64, b_factor=1.0))
    f32_vs_f64_abs_err = float(np.max(np.abs(g_b1.astype(np.float64) - g_b1_64)))
    f32_vs_f64_rel_err = float(f32_vs_f64_abs_err / max(float(np.max(np.abs(g_b1_64))), 1e-12))

    # Tracker update at q_t=0.2, m_hat=0.8, alpha_t=0.25 -> T=0.35
    lq_t = jnp.array([math.log(0.2)], dtype=jnp.float64)
    lm_t = jnp.array([math.log(0.8)], dtype=jnp.float64)
    lT_t = compute_tracker_log_target(lq_t, lm_t, 0.25)
    T_val = float(jnp.exp(lT_t)[0])
    loss_val = float(tracker_kl_loss_from_log_probs(lT_t, lq_t)[0])
    d_loss_dlq = float(jax.grad(lambda v: jnp.sum(tracker_kl_loss_from_log_probs(lT_t, v)))(lq_t)[0])

    # 6.2 Two-batch causality
    src_caus = StatelessGeneratorBatchSource(n_rows=512, image_shape=(4, 4, 1), num_classes=4, seed=91)
    cfg_c = TwoStreamConfig(
        n_particles=4, n_train=512, c_d=10.0, eta=0.01, gamma=0.1, b_theta=16, b_z=16, r_moves=2, s_fit_steps=1
    )
    bank_c = arch_syn.sample_prior(jax.random.PRNGKey(201), 4, dtype=jnp.float32)
    psi_c = sample_cold_tracker_params(arch_syn, jax.random.PRNGKey(202), dtype=jnp.float32)
    prec_c = build_prior_variance_preconditioner(arch_syn)
    ldr_c1 = TwoStreamBatchLoader(src_caus, n_particles=4, seed=11)
    ldr_c2 = TwoStreamBatchLoader(src_caus, n_particles=4, seed=11)
    ldr_c2.tracker_data_key = np.asarray(jax.random.fold_in(jax.random.PRNGKey(99999), 77), dtype=np.uint32)
    st_c1 = init_two_stream_state(arch_syn, arch_syn, cfg_c, bank_c, psi_c, ldr_c1, precond_D=prec_c)
    st_c2 = init_two_stream_state(arch_syn, arch_syn, cfg_c, bank_c, psi_c, ldr_c2, precond_D=prec_c)
    kern_c = build_compiled_two_stream_kernels(arch_syn, arch_syn, n_train=512, c_d=10.0, gamma=0.1)
    perform_two_stream_round(arch_syn, arch_syn, st_c1, ldr_c1, kern_c, run_audit=False)
    perform_two_stream_round(arch_syn, arch_syn, st_c2, ldr_c2, kern_c, run_audit=False)
    caus_bank_diff = float(jnp.max(jnp.abs(st_c1.bank - st_c2.bank)))
    caus_vel_diff = float(jnp.max(jnp.abs(st_c1.velocities - st_c2.velocities)))
    caus_tracker_diff = float(jnp.max(jnp.abs(st_c1.tracker_params - st_c2.tracker_params)))

    # 6.3 Prior-only sampler stationary variance & refinement
    sigma2 = 1.6
    gamma_p = 0.25
    D_p = 1.2
    n_p = 100
    refinement_rows = []
    for eta_p in (0.40, 0.20, 0.05):
        k_val = eta_p * D_p / (float(n_p) * sigma2)
        exact_var = discrete_prior_stationary_variance(
            sigma_sq=sigma2, eta=eta_p, gamma=gamma_p, precond_D=D_p, n_train=n_p
        )
        n_chains = 4096
        th_c = jax.random.normal(jax.random.PRNGKey(301), (n_chains,), dtype=jnp.float32) * math.sqrt(sigma2)
        vel_c = jnp.zeros((n_chains,), dtype=jnp.float32)

        @jax.jit
        def _run_prior_chains(th_in, vel_in, key_in):
            def _body(i, carry):
                th_k, vel_k, kk = carry
                kk, k_use = jax.random.split(kk)
                g_prior = th_k / jnp.float32(sigma2 * float(n_p))
                th_n, vel_n, _ = raw_sghmc_step_vector(
                    th_k,
                    vel_k,
                    g_prior,
                    eta=eta_p,
                    gamma=gamma_p,
                    n_train=n_p,
                    precond_D=jnp.full_like(th_k, D_p),
                    rng_key=k_use,
                    noise_on=True,
                )
                return (th_n, vel_n, kk)

            return jax.lax.fori_loop(0, 1500, _body, (th_in, vel_in, key_in))

        th_out, _, _ = _run_prior_chains(th_c, vel_c, jax.random.PRNGKey(302))
        th_np = np.asarray(th_out, dtype=np.float64)
        mc_var = float(np.var(th_np, ddof=1))
        mc_se = float(mc_var * math.sqrt(2.0 / float(n_chains - 1)))
        refinement_rows.append(
            {
                "eta": eta_p,
                "k": k_val,
                "exact_discrete_var": exact_var,
                "mc_var": mc_var,
                "mc_se": mc_se,
                "z_score_vs_exact": abs(mc_var - exact_var) / max(mc_se, 1e-12),
                "excess_over_sigma2": exact_var - sigma2,
            }
        )

    # 6.4 Known EFP fixed point
    alpha_fp = 0.012
    q_oracle = np.array([0.501, 0.499], dtype=np.float64)
    for _ in range(3):
        w_A = 1.0 / (1.0 + math.exp(-40.0 * (1.0 / q_oracle[0] - 1.0 / q_oracle[1])))
        m_resp = np.array([0.1 + 0.8 * w_A, 0.9 - 0.8 * w_A], dtype=np.float64)
        q_oracle = (1.0 - alpha_fp) * q_oracle + alpha_fp * m_resp

    q_fit = np.array([0.501, 0.499], dtype=np.float64)
    for _ in range(3):
        w_A = 1.0 / (1.0 + math.exp(-40.0 * (1.0 / q_fit[0] - 1.0 / q_fit[1])))
        m_resp = np.array([0.1 + 0.8 * w_A, 0.9 - 0.8 * w_A], dtype=np.float64)
        T_grp = (1.0 - alpha_fp) * q_fit + alpha_fp * m_resp
        v_grp = np.log(q_fit) - 1.0 * (1.0 - T_grp / q_fit)
        q_fit = np.exp(v_grp)

    return {
        "sec6_1_derivatives": {
            "log_p_minus_120_weight_f32": w_120_f32,
            "log_p_minus_120_weight_f64": w_120_f64,
            "log_p_minus_120_force_f32": f_120_f32,
            "log_p_minus_120_force_f64": f_120_f64,
            "expected_120_weight_and_force": 1.0,
            "weight_p1e4_q04_measured": w_small,
            "weight_p1e4_q04_expected": 0.00025,
            "b_10x_scaling_rel_error": b_scale_rel_err,
            "f32_vs_f64_ordinary_grad_abs_err": f32_vs_f64_abs_err,
            "f32_vs_f64_ordinary_grad_rel_err": f32_vs_f64_rel_err,
            "tracker_target_T_measured": T_val,
            "tracker_target_T_expected": 0.35,
            "tracker_loss_measured": loss_val,
            "tracker_loss_expected": 0.1903842121,
            "tracker_dloss_dlogq_measured": d_loss_dlq,
            "tracker_dloss_dlogq_expected": -0.75,
        },
        "sec6_2_causality": {
            "same_round_bank_max_diff": caus_bank_diff,
            "same_round_velocity_max_diff": caus_vel_diff,
            "published_tracker_max_diff": caus_tracker_diff,
            "passed": bool(caus_bank_diff == 0.0 and caus_vel_diff == 0.0 and caus_tracker_diff > 1e-6),
        },
        "sec6_3_prior_sampler": {
            "sigma2": sigma2,
            "gamma": gamma_p,
            "D": D_p,
            "n_train": n_p,
            "refinement_series": refinement_rows,
            "passed": all(r["z_score_vs_exact"] < 3.5 for r in refinement_rows),
        },
        "sec6_4_fixed_point": {
            "alpha": alpha_fp,
            "common_multiplier": 1.0 - alpha_fp,
            "contrast_multiplier": 1.0 - 65.0 * alpha_fp,
            "oracle_round3_q1": float(q_oracle[0]),
            "oracle_round3_q2": float(q_oracle[1]),
            "expected_round3_q1": 0.500011,
            "fitted_tracker_round3_q1": float(q_fit[0]),
            "fitted_vs_oracle_abs_diff": float(abs(q_fit[0] - q_oracle[0])),
            "passed": bool(abs(q_oracle[0] - 0.500011) < 1e-6),
        },
    }


def run_job0_commissioning(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 0: Preflight, Section 6 mathematical checks, and Section 7 Gates 1, 2, and 3."""
    out_path = results_dir / "job0_commissioning.json"
    if out_path.exists() and not force:
        print(f"[Job 0] Loading completed commissioning report from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print("\n=== [Job 0] Preflight, Section 6 Fixtures, and Offline Commissioning (Gates 1–3) ===")

    fmnist_dir = REPO_ROOT / "data" / "nn_datasets" / "fmnist"
    asset_hashes = {
        "pro_efp_nn_code.zip": sha256_file(REPO_ROOT / "pro_efp_nn_code.zip"),
        "train-images-idx3-ubyte.gz": sha256_file(fmnist_dir / "train-images-idx3-ubyte.gz"),
        "train-labels-idx1-ubyte.gz": sha256_file(fmnist_dir / "train-labels-idx1-ubyte.gz"),
        "t10k-images-idx3-ubyte.gz": sha256_file(fmnist_dir / "t10k-images-idx3-ubyte.gz"),
        "t10k-labels-idx1-ubyte.gz": sha256_file(fmnist_dir / "t10k-labels-idx1-ubyte.gz"),
    }
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    split_hashes = {
        "split_checksum": splits.split_checksum,
        "cal_1024_hash": splits.cal_1024_hash,
        "curve_1928_hash": splits.curve_1928_hash,
        "heldout_2048_hash": splits.heldout_2048_hash,
        "audit_256_hash": splits.audit_256_hash,
        "test_sealed": splits.test_sealed,
    }

    print("  [Gate 1] Running pytest suite (tests/test_nn_checks.py)...")
    pytest_t0 = time.perf_counter()
    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(REPO_ROOT / "tests" / "test_nn_checks.py"), "-v"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    pytest_sec = time.perf_counter() - pytest_t0
    pytest_passed = pytest_proc.returncode == 0
    if not pytest_passed:
        raise RuntimeError(f"Pytest suite failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}")

    sec6_measurements = run_section6_detailed_measurements()

    print("  [Gate 2] Running data-size independence checks in fresh subprocesses (55k, 1M, ID-free)...")
    gate2_dir = results_dir / "gate2_workers"
    gate2_dir.mkdir(parents=True, exist_ok=True)
    worker_runs = {}
    for w_tag, w_mode, w_nrows in [
        ("n_55000", "stateless_generator", 55_000),
        ("n_1000000", "stateless_generator", 1_000_000),
        ("id_free_stream", "id_free_stream", 55_000),
    ]:
        w_out = gate2_dir / f"worker_{w_tag}.json"
        cmd = [
            sys.executable,
            "-m",
            "pro_efp.nn.two_stream_runner",
            "--worker-data-size",
            "--worker-mode",
            w_mode,
            "--worker-nrows",
            str(w_nrows),
            "--worker-out",
            str(w_out),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        worker_runs[w_tag] = load_json(w_out)

    r55 = worker_runs["n_55000"]
    r1m = worker_runs["n_1000000"]
    # Compare persistent array shapes excluding config_json string length
    shapes_identical = all(
        r55["array_inventory"][k]["shape"] == r1m["array_inventory"][k]["shape"]
        for k in r55["array_inventory"]
        if k != "config_json"
    )
    ckpt_byte_diff = abs(int(r55["checkpoint_bytes"]) - int(r1m["checkpoint_bytes"]))
    no_closure_leaks = (len(r55["closure_large_arrays"]) == 0) and (len(r1m["closure_large_arrays"]) == 0)
    gate2_passed = bool(shapes_identical and ckpt_byte_diff < 64 and no_closure_leaks)
    print(
        f"    Gate 2: ckpt_bytes(55k)={r55['checkpoint_bytes']:,}, ckpt_bytes(1M)={r1m['checkpoint_bytes']:,}, "
        f"diff={ckpt_byte_diff}B, host_rss(55k)={r55['memory']['host_max_rss_kb']//1024}MB, "
        f"host_rss(1M)={r1m['memory']['host_max_rss_kb']//1024}MB -> {'PASSED' if gate2_passed else 'FAILED'}"
    )

    print("  [Gate 3] Running FashionMNIST Tier 0 CNN restart, diagnostics on/off, and 20-round timing...")
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)
    bank0, _ = sample_saved_cold_prior_bank(arch, n_particles=8, seed=11)
    psi0 = sample_cold_tracker_params(arch, jax.random.PRNGKey(9001), dtype=jnp.float32)

    cfg_g3 = TwoStreamConfig(
        n_particles=8,
        n_train=splits.n_train,
        c_d=2345.21,
        eta=0.0003,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=1,
        tracker_lr=0.1,
        seed=11,
        start_type="cold",
        stage_id="gate3_restart",
        experiment_id="gate3_restart",
        split_checksum=splits.split_checksum,
    )
    kernels_g3 = build_compiled_two_stream_kernels(
        arch=arch, tracker_arch=arch, n_train=splits.n_train, c_d=cfg_g3.c_d, gamma=cfg_g3.gamma
    )

    # Uninterrupted 12 rounds (first round includes JIT compilation)
    ldr_12 = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=11)
    st_12 = init_two_stream_state(arch, arch, cfg_g3, bank0, psi0, ldr_12, precond_D=precond_D)
    aud_12 = init_two_stream_audit_state(
        arch, arch, st_12.bank, st_12.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
    )
    t_comp0 = time.perf_counter()
    perform_two_stream_round(
        arch,
        arch,
        st_12,
        ldr_12,
        kernels_g3,
        audit_state=aud_12,
        x_256=splits.audit_256_x,
        y_256=splits.audit_256_y,
    )
    jax.block_until_ready(st_12.bank)
    jax.block_until_ready(st_12.tracker_params)
    first_round_compile_sec = time.perf_counter() - t_comp0

    for _ in range(11):
        perform_two_stream_round(
            arch,
            arch,
            st_12,
            ldr_12,
            kernels_g3,
            audit_state=aud_12,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
        )
    jax.block_until_ready(st_12.bank)

    # 5 rounds + checkpoint save/load + 7 rounds
    ldr_5_7 = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=11)
    st_5_7 = init_two_stream_state(arch, arch, cfg_g3, bank0, psi0, ldr_5_7, precond_D=precond_D)
    aud_5_7 = init_two_stream_audit_state(
        arch, arch, st_5_7.bank, st_5_7.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
    )
    for _ in range(5):
        perform_two_stream_round(
            arch,
            arch,
            st_5_7,
            ldr_5_7,
            kernels_g3,
            audit_state=aud_5_7,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
        )
    g3_ckpt = snapshots_dir / "gate3_temp" / "round5.npz"
    g3_aud = snapshots_dir / "gate3_temp" / "round5_audit.npz"
    st_5_7.save_atomic(g3_ckpt)
    aud_5_7.save_atomic(g3_aud)

    st_resumed = TwoStreamCheckpointState.load(
        g3_ckpt, expected_config_hash=cfg_g3.config_hash(), expected_split_checksum=splits.split_checksum
    )
    aud_resumed = TwoStreamAuditState.load(g3_aud)
    ldr_resumed = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=999)
    ldr_resumed.set_state(
        particle_data_keys=st_resumed.rng_particle_data_keys,
        particle_positions=st_resumed.particle_loader_positions,
        tracker_data_key=st_resumed.rng_tracker_data_key,
        tracker_position=st_resumed.tracker_loader_position,
    )
    for _ in range(7):
        perform_two_stream_round(
            arch,
            arch,
            st_resumed,
            ldr_resumed,
            kernels_g3,
            audit_state=aud_resumed,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
        )
    jax.block_until_ready(st_resumed.bank)

    restart_bank_diff = float(jnp.max(jnp.abs(st_12.bank - st_resumed.bank)))
    restart_vel_diff = float(jnp.max(jnp.abs(st_12.velocities - st_resumed.velocities)))
    restart_tracker_diff = float(jnp.max(jnp.abs(st_12.tracker_params - st_resumed.tracker_params)))
    restart_audit_diff = float(np.max(np.abs(aud_12.log_z_audit_256 - aud_resumed.log_z_audit_256)))

    # Diagnostics ON vs OFF learner state equality (6 rounds)
    ldr_on = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=11)
    st_on = init_two_stream_state(arch, arch, cfg_g3, bank0, psi0, ldr_on, precond_D=precond_D)
    aud_on = init_two_stream_audit_state(
        arch, arch, st_on.bank, st_on.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
    )
    ldr_off = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=11)
    st_off = init_two_stream_state(arch, arch, cfg_g3, bank0, psi0, ldr_off, precond_D=precond_D)
    for _ in range(6):
        perform_two_stream_round(
            arch,
            arch,
            st_on,
            ldr_on,
            kernels_g3,
            audit_state=aud_on,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
            run_audit=True,
        )
        perform_two_stream_round(arch, arch, st_off, ldr_off, kernels_g3, run_audit=False)
    jax.block_until_ready(st_on.bank)
    jax.block_until_ready(st_off.bank)
    diag_on_off_bank_diff = float(jnp.max(jnp.abs(st_on.bank - st_off.bank)))
    diag_on_off_vel_diff = float(jnp.max(jnp.abs(st_on.velocities - st_off.velocities)))
    diag_on_off_tracker_diff = float(jnp.max(jnp.abs(st_on.tracker_params - st_off.tracker_params)))

    # Time 20 warmed-up outer rounds with requested diagnostics and actual shapes
    ldr_time = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=11)
    st_time = init_two_stream_state(arch, arch, cfg_g3, bank0, psi0, ldr_time, precond_D=precond_D)
    aud_time = init_two_stream_audit_state(
        arch, arch, st_time.bank, st_time.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
    )
    jax.block_until_ready(st_time.bank)
    t_w0 = time.perf_counter()
    for _ in range(20):
        perform_two_stream_round(
            arch,
            arch,
            st_time,
            ldr_time,
            kernels_g3,
            audit_state=aud_time,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
            run_audit=True,
        )
    jax.block_until_ready(st_time.bank)
    jax.block_until_ready(st_time.tracker_params)
    twenty_rounds_sec = time.perf_counter() - t_w0
    sec_per_round = twenty_rounds_sec / 20.0
    rounds_per_pass = cfg_g3.rounds_per_pass
    sec_per_pass = sec_per_round * float(rounds_per_pass)
    forecast_80_passes_sec = 80.0 * sec_per_pass

    gate3_passed = bool(
        restart_bank_diff == 0.0
        and restart_vel_diff == 0.0
        and restart_tracker_diff == 0.0
        and restart_audit_diff == 0.0
        and diag_on_off_bank_diff == 0.0
        and diag_on_off_vel_diff == 0.0
        and diag_on_off_tracker_diff == 0.0
    )
    print(
        f"    Gate 3: restart_diff={restart_bank_diff:.2e}, diag_on_off_diff={diag_on_off_bank_diff:.2e}, "
        f"compile={first_round_compile_sec:.2f}s, 20_rounds={twenty_rounds_sec:.3f}s "
        f"({sec_per_pass:.2f}s/pass, 80-pass forecast={forecast_80_passes_sec/60.0:.1f} min) -> "
        f"{'PASSED' if gate3_passed else 'FAILED'}"
    )

    result = {
        "job": 0,
        "git_revision": get_git_revision(),
        "asset_hashes": asset_hashes,
        "split_hashes": split_hashes,
        "gate1_offline_end_to_end": {
            "status": "passed" if pytest_passed else "failed",
            "pytest_wall_sec": pytest_sec,
            "skipped_legacy_tests": [],
            "section6_measurements": sec6_measurements,
        },
        "gate2_data_size_independence": {
            "status": "passed" if gate2_passed else "failed",
            "shapes_identical_55k_vs_1M": shapes_identical,
            "checkpoint_byte_diff_55k_vs_1M": ckpt_byte_diff,
            "no_closure_leaks": no_closure_leaks,
            "workers": worker_runs,
        },
        "gate3_restart_and_timing": {
            "status": "passed" if gate3_passed else "failed",
            "restart_12_vs_5_plus_7": {
                "bank_max_diff": restart_bank_diff,
                "velocity_max_diff": restart_vel_diff,
                "tracker_max_diff": restart_tracker_diff,
                "audit_z_a_max_diff": restart_audit_diff,
            },
            "diagnostics_on_vs_off": {
                "bank_max_diff": diag_on_off_bank_diff,
                "velocity_max_diff": diag_on_off_vel_diff,
                "tracker_max_diff": diag_on_off_tracker_diff,
            },
            "timing": {
                "first_round_compile_sec": first_round_compile_sec,
                "twenty_warmed_rounds_sec": twenty_rounds_sec,
                "sec_per_round": sec_per_round,
                "rounds_per_pass": rounds_per_pass,
                "sec_per_pass_forecast": sec_per_pass,
                "forecast_80_passes_sec": forecast_80_passes_sec,
                "fits_within_8h_budget": bool(forecast_80_passes_sec < 3600.0),
            },
        },
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def _load_initial_banks_and_trackers(
    snapshots_dir: Path, seed: int
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    cold_bank_d = np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz", allow_pickle=True)
    cold_trk_d = np.load(snapshots_dir / f"cold_tracker_init_seed{seed}.npz", allow_pickle=True)
    warm_bank_d = np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz", allow_pickle=True)
    warm_trk_d = np.load(snapshots_dir / f"warm_tracker_init_seed{seed}.npz", allow_pickle=True)
    return (
        jnp.asarray(cold_bank_d["prior_bank"], dtype=jnp.float32),
        jnp.asarray(cold_trk_d["tracker_params"], dtype=jnp.float32),
        jnp.asarray(warm_bank_d["selected_members"], dtype=jnp.float32),
        jnp.asarray(warm_trk_d["tracker_params"], dtype=jnp.float32),
    )


def run_job1_prepare_starts_and_tracker_gates(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 1: Prepare paired initial states (Cold & Warm) and run Section 7 Gates 4 & 5."""
    out_path = results_dir / f"job1_prepare_starts_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 1] Loading completed initial states & tracker gates from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 1] Prepare Paired Initial States & Tracker Gates (seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    cold_bank_path = snapshots_dir / f"cold_prior_bank_seed{seed}.npz"
    cold_bank, cold_bank_hash = sample_saved_cold_prior_bank(
        arch, n_particles=8, seed=seed, save_path=cold_bank_path
    )
    cold_tracker_key = jax.random.PRNGKey(90_000 * int(seed) + 17)
    cold_psi0 = sample_cold_tracker_params(arch, cold_tracker_key, dtype=jnp.float32)
    cold_psi0_np = np.asarray(cold_psi0, dtype=np.float32)
    cold_psi0_hash = hashlib.sha256(np.ascontiguousarray(cold_psi0_np).tobytes()).hexdigest()
    cold_tracker_path = snapshots_dir / f"cold_tracker_init_seed{seed}.npz"
    cold_tracker_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cold_tracker_path,
        tracker_params=cold_psi0_np,
        seed=np.int64(seed),
        sha256=np.array(cold_psi0_hash),
    )

    cold_t0_cal = stream_evaluate_bank_raw_log_score(arch, cold_bank, splits.cal_1024_x, splits.cal_1024_y)
    cold_t0_curve = stream_evaluate_bank_raw_log_score(arch, cold_bank, splits.curve_1928_x, splits.curve_1928_y)
    cold_t0_trk_curve = stream_evaluate_tracker_raw_log_score(
        arch, cold_psi0, splits.curve_1928_x, splits.curve_1928_y
    )

    legacy_de_path = REPO_ROOT / "snapshots" / "nn" / f"tier0_seed{seed}_de_warm.npz"
    legacy_de_audit: Dict[str, Any] = {"exists": legacy_de_path.exists()}
    if legacy_de_path.exists():
        d_leg = np.load(legacy_de_path, allow_pickle=True)
        leg_mem = np.asarray(d_leg["members"], dtype=np.float32)
        legacy_de_audit = {
            "exists": True,
            "path": str(legacy_de_path),
            "sha256": sha256_file(legacy_de_path),
            "shape": list(leg_mem.shape),
            "all_finite": bool(np.all(np.isfinite(leg_mem))),
            "wall_time_sec": float(d_leg["wall_time_sec"]),
            "disclosure": (
                "Legacy cache was selected using the full 5,000 validation split in the prior run. "
                "To keep curve_1928 and heldout_2048 strictly untouched by checkpoint selection (§5), "
                "we train a clean 30-epoch Deep Ensemble from the saved cold prior tensors selecting "
                "checkpoints exclusively on cal_1024."
            ),
        }

    warm_de_path = snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz"
    warm_de_meta_path = snapshots_dir / f"warm_de_bank_seed{seed}_cal1024_meta.json"
    if warm_de_path.exists() and warm_de_meta_path.exists() and not force:
        print(f"  [Warm DE] Loading cal_1024-selected Deep Ensemble from {warm_de_path.name}...")
        d_w = np.load(warm_de_path, allow_pickle=True)
        warm_bank = jnp.asarray(d_w["selected_members"], dtype=jnp.float32)
        warm_de_meta = load_json(warm_de_meta_path)
    else:
        print("  [Warm DE] Training 30-epoch external Deep Ensemble from saved cold prior tensors (cal_1024 selection)...")
        de_res = train_deep_ensemble_host(
            arch=arch,
            train_source=splits.train_source,
            cal_x=splits.cal_1024_x,
            cal_y=splits.cal_1024_y,
            n_particles=8,
            epochs=30,
            seed=seed,
            lr0=0.05,
            lr_min=0.0005,
            batch_size=128,
            momentum=0.9,
            init_members=cold_bank,
            cal_split_name="cal_1024",
            cal_split_hash=splits.cal_1024_hash,
        )
        warm_bank = de_res["selected_members"]
        np.savez(
            warm_de_path,
            selected_members=np.asarray(de_res["selected_members"], dtype=np.float32),
            final_epoch_members=np.asarray(de_res["final_epoch_members"], dtype=np.float32),
            final_velocities=np.asarray(de_res["final_velocities"], dtype=np.float32),
            selected_epochs=np.asarray(de_res["selected_epochs"], dtype=np.int32),
        )
        warm_de_meta = {
            k: v
            for k, v in de_res.items()
            if k not in ("selected_members", "final_epoch_members", "final_velocities")
        }
        save_json_atomic(warm_de_meta, warm_de_meta_path)
        print(
            f"    Warm DE done in {warm_de_meta['compute_accounting']['wall_time_sec']:.1f}s "
            f"(selected epochs={warm_de_meta['selected_epochs']}, "
            f"mean member cal NLL={np.mean(warm_de_meta['best_cal_nlls']):.4f})"
        )

    warm_t0_cal = stream_evaluate_bank_raw_log_score(arch, warm_bank, splits.cal_1024_x, splits.cal_1024_y)
    warm_t0_curve = stream_evaluate_bank_raw_log_score(arch, warm_bank, splits.curve_1928_x, splits.curve_1928_y)
    warm_t0_held = stream_evaluate_bank_raw_log_score(arch, warm_bank, splits.heldout_2048_x, splits.heldout_2048_y)

    print("  [Warm Tracker Init] Fitting warm tracker from member 0 to frozen warm ensemble mean (alpha=1)...")
    warm_trk_init_res = initialize_warm_tracker(
        arch=arch,
        tracker_arch=arch,
        warm_bank=warm_bank,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        tracker_lr=0.005,
        b_z=512,
        max_passes=4,
        seed=seed,
    )
    warm_psi0 = warm_trk_init_res["best_tracker_params"]
    warm_psi0_np = np.asarray(warm_psi0, dtype=np.float32)
    warm_psi0_hash = hashlib.sha256(np.ascontiguousarray(warm_psi0_np).tobytes()).hexdigest()
    warm_tracker_path = snapshots_dir / f"warm_tracker_init_seed{seed}.npz"
    np.savez(
        warm_tracker_path,
        tracker_params=warm_psi0_np,
        seed=np.int64(seed),
        sha256=np.array(warm_psi0_hash),
    )
    warm_t0_trk_curve = stream_evaluate_tracker_raw_log_score(
        arch, warm_psi0, splits.curve_1928_x, splits.curve_1928_y
    )
    warm_init_gate = warm_trk_init_res["heldout_2048_gate"]
    print(
        f"    Warm Tracker Init: passes_run={warm_trk_init_res['passes_run']}, "
        f"cal_kl_loss={warm_trk_init_res['init_cal_kl_loss']:.5f} -> {warm_trk_init_res['best_cal_kl_loss']:.5f}, "
        f"heldout_2048 in-band all={warm_init_gate['frac_in_band_all']*100:.1f}%, "
        f"low_decile={warm_init_gate['frac_in_band_low_decile']*100:.1f}% "
        f"({'PASSED' if warm_init_gate['passed'] else 'FAILED'})"
    )

    print("  [Gate 4 & 5] Running 12-round tracker fit-rate calibration for Cold and Warm starts...")
    cold_unmoved_cal = calibrate_tracker_fit_rate(
        arch=arch,
        tracker_arch=arch,
        endpoint_banks=cold_bank,
        psi_init=cold_psi0,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        seed=seed,
        start_label="cold_unmoved_prior",
    )
    cold_informative_cal = calibrate_tracker_fit_rate(
        arch=arch,
        tracker_arch=arch,
        endpoint_banks=warm_bank,
        psi_init=cold_psi0,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        seed=seed,
        start_label="cold",
    )
    warm_from_fitted_cal = calibrate_tracker_fit_rate(
        arch=arch,
        tracker_arch=arch,
        endpoint_banks=warm_bank,
        psi_init=warm_psi0,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        seed=seed + 10,
        start_label="warm_at_already_fitted_psi",
    )
    warm_informative_cal = calibrate_tracker_fit_rate(
        arch=arch,
        tracker_arch=arch,
        endpoint_banks=warm_bank,
        psi_init=warm_bank[0],
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        seed=seed,
        start_label="warm",
    )

    print(
        f"    Cold Tracker Cal (informative endpoint): selected={cold_informative_cal['selected_tag']}, "
        f"cal_prog={cold_informative_cal['selected_cal_1024']['pooled_progress']:.3f}, "
        f"cal_rel_sq={cold_informative_cal['selected_cal_1024']['pooled_rel_residual_sq']:.3f}, "
        f"heldout_ratio_all={cold_informative_cal['selected_heldout_2048_acceptance']['min_frac_in_band_all']*100:.1f}%"
    )
    print(
        f"    Warm Tracker Cal (informative endpoint): selected={warm_informative_cal['selected_tag']}, "
        f"cal_prog={warm_informative_cal['selected_cal_1024']['pooled_progress']:.3f}, "
        f"cal_rel_sq={warm_informative_cal['selected_cal_1024']['pooled_rel_residual_sq']:.3f}, "
        f"heldout_ratio_all={warm_informative_cal['selected_heldout_2048_acceptance']['min_frac_in_band_all']*100:.1f}%"
    )

    warm_trk_summary = {k: v for k, v in warm_trk_init_res.items() if k != "best_tracker_params"}
    warm_trk_summary["warm_tracker_sha256"] = warm_psi0_hash
    warm_trk_summary["warm_tracker_path"] = str(warm_tracker_path)

    result = {
        "job": 1,
        "seed": seed,
        "cold_initial_state": {
            "cold_prior_bank_path": str(cold_bank_path),
            "cold_prior_bank_sha256": cold_bank_hash,
            "cold_tracker_init_path": str(cold_tracker_path),
            "cold_tracker_init_sha256": cold_psi0_hash,
            "time_zero_cal_1024_bank": cold_t0_cal,
            "time_zero_curve_1928_bank": cold_t0_curve,
            "time_zero_curve_1928_tracker": cold_t0_trk_curve,
        },
        "warm_initial_state": {
            "legacy_cache_audit": legacy_de_audit,
            "warm_de_bank_path": str(warm_de_path),
            "warm_de_meta": warm_de_meta,
            "warm_tracker_init": warm_trk_summary,
            "time_zero_cal_1024_bank": warm_t0_cal,
            "time_zero_curve_1928_bank": warm_t0_curve,
            "time_zero_heldout_2048_bank": warm_t0_held,
            "time_zero_curve_1928_tracker": warm_t0_trk_curve,
        },
        "gate4_and_5_tracker_calibration": {
            "cold_unmoved_prior_check": {
                "status": "unresolved"
                if not cold_unmoved_cal["selected_cal_1024"]["passed_projection_gate"]
                else "passed",
                "note": "Unmoved random prior bank has no label structure; repeated on informative endpoint per §7 Gate 5.",
                "details": cold_unmoved_cal,
            },
            "cold_informative_endpoint": cold_informative_cal,
            "warm_at_already_fitted_psi_check": {
                "status": "unresolved"
                if not warm_from_fitted_cal["selected_cal_1024"]["passed_projection_gate"]
                else "passed",
                "note": "At already-fitted warm_psi0 against static warm_bank, only unrepresentable 8-member vs 1-member residual remains.",
                "details": warm_from_fitted_cal,
            },
            "warm_informative_endpoint": warm_informative_cal,
            "warm_initialization_ratio_gate": {
                "status": "passed" if warm_init_gate["passed"] else "failed",
                "heldout_2048_gate": warm_init_gate,
            },
        },
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def run_job2_kernel_calibration(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    eta_candidate: float = 0.0003,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 2: Calibrate inner kernel at fixed q in both starting regions (4 move passes per start)."""
    out_path = results_dir / f"job2_kernel_calibration_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 2] Loading completed inner-kernel calibration from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 2] Calibrate Inner Kernel at Fixed q in Both Starting Regions (seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    cold_bank, cold_psi0, warm_bank, warm_psi0 = _load_initial_banks_and_trackers(snapshots_dir, seed)

    print("  [Job 2 Cold] Running 4-pass fixed-q inner kernel calibration from cold start...")
    cold_kcal = calibrate_inner_kernel_at_fixed_q(
        arch=arch,
        tracker_arch=arch,
        init_bank=cold_bank,
        frozen_psi=cold_psi0,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        audit_x=splits.audit_256_x,
        audit_y=splits.audit_256_y,
        eta_candidate=eta_candidate,
        gamma=0.1,
        c_d=2345.21,
        b_theta=512,
        r_moves=2,
        seed=seed,
        start_type="cold",
    )
    cold_kcal.pop("verify_end_bank", None)

    print("  [Job 2 Warm] Running 4-pass fixed-q inner kernel calibration from warm start...")
    warm_kcal = calibrate_inner_kernel_at_fixed_q(
        arch=arch,
        tracker_arch=arch,
        init_bank=warm_bank,
        frozen_psi=warm_psi0,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        audit_x=splits.audit_256_x,
        audit_y=splits.audit_256_y,
        eta_candidate=eta_candidate,
        gamma=0.1,
        c_d=2345.21,
        b_theta=512,
        r_moves=2,
        seed=seed,
        start_type="warm",
    )
    warm_kcal.pop("verify_end_bank", None)

    if cold_kcal["selected_eta"] == warm_kcal["selected_eta"]:
        common_eta = float(cold_kcal["selected_eta"])
        common_reason = f"both_starts_agreed_on_{common_eta:g}"
    else:
        common_eta = float(min(cold_kcal["selected_eta"], warm_kcal["selected_eta"]))
        common_reason = (
            f"cold_selected_{cold_kcal['selected_eta']:g}_warm_selected_{warm_kcal['selected_eta']:g}_"
            f"chose_conservative_{common_eta:g}"
        )

    both_verified = bool(cold_kcal["non_static_certified"] and warm_kcal["non_static_certified"])
    print(
        f"    Job 2 Summary: cold_selected={cold_kcal['selected_eta']:g} "
        f"(logit_rms={cold_kcal['eta_arm']['audit_log_prob_displacement_rms']:.4f}), "
        f"warm_selected={warm_kcal['selected_eta']:g} "
        f"(logit_rms={warm_kcal['eta_arm']['audit_log_prob_displacement_rms']:.4f}) "
        f"-> common_eta={common_eta:g} ({'VERIFIED' if both_verified else 'UNRESOLVED'})"
    )

    result = {
        "job": 2,
        "seed": seed,
        "eta_candidate": float(eta_candidate),
        "common_selected_eta": common_eta,
        "common_selection_reason": common_reason,
        "both_starts_verified_non_static": both_verified,
        "reset_to_saved_initial_states_after_calibration": True,
        "cold_kernel_calibration": cold_kcal,
        "warm_kernel_calibration": warm_kcal,
        "passes_charged_per_start": 4,
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def _state_compute_accounting(st: TwoStreamCheckpointState, wall_sec: float) -> Dict[str, Any]:
    return {
        "round_t": int(st.round_t),
        "total_moves_per_particle": int(st.total_moves_per_particle),
        "particle_optimizer_updates": int(st.total_moves_per_particle * st.bank.shape[0]),
        "tracker_optimizer_updates": int(st.tracker_updates),
        "examples_processed_particles": int(st.examples_processed_particles),
        "examples_processed_tracker": int(st.examples_processed_tracker),
        "live_backward_passes": int(st.live_backward_passes),
        "tracker_backward_passes": int(st.tracker_backward_passes),
        "extra_tracker_forwards": int(st.extra_tracker_forwards),
        "diagnostic_forwards": int(st.diagnostic_forwards),
        "wall_time_sec": float(wall_sec),
    }


def run_job3_coupled_runs(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    total_passes: int = 24,
    block_passes: int = 4,
    wall_deadline_epoch: Optional[float] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 3: Coupled raw-PrO cold and warm runs (default 24 move passes per start, grouped in 4-pass blocks)."""
    out_path = results_dir / f"job3_coupled_runs_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 3] Loading completed coupled runs from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 3] Coupled Raw-PrO Cold and Warm Runs ({total_passes} passes/start, seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    precond_D = build_prior_variance_preconditioner(arch)
    cold_bank, cold_psi0, warm_bank, warm_psi0 = _load_initial_banks_and_trackers(snapshots_dir, seed)

    job1 = load_json(results_dir / f"job1_prepare_starts_seed{seed}.json")
    job2 = load_json(results_dir / f"job2_kernel_calibration_seed{seed}.json")

    common_eta = float(job2["common_selected_eta"])
    cold_trk_cal = job1["gate4_and_5_tracker_calibration"]["cold_informative_endpoint"]
    common_tracker_lr = float(cold_trk_cal["selected_tracker_lr"])
    common_s_steps = int(cold_trk_cal["selected_s_fit_steps"])
    alpha_prod = 1.0 - (2.0 ** (-1.0 / 108.0))

    cold_ckpt_dir = snapshots_dir / f"cold_coupled_seed{seed}"
    warm_ckpt_dir = snapshots_dir / f"warm_coupled_seed{seed}"

    cold_cfg = TwoStreamConfig(
        n_particles=8,
        n_train=splits.n_train,
        c_d=2345.21,
        eta=common_eta,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=common_s_steps,
        alpha=alpha_prod,
        tracker_lr=common_tracker_lr,
        seed=seed,
        start_type="cold",
        stage_id="coupled_24p",
        experiment_id=f"fmnist_seed{seed}_cold_coupled",
        parent_checkpoint_id=str(snapshots_dir / f"cold_prior_bank_seed{seed}.npz"),
        split_checksum=splits.split_checksum,
    )
    warm_cfg = TwoStreamConfig(
        n_particles=8,
        n_train=splits.n_train,
        c_d=2345.21,
        eta=common_eta,
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        s_fit_steps=common_s_steps,
        alpha=alpha_prod,
        tracker_lr=common_tracker_lr,
        seed=seed,
        start_type="warm",
        stage_id="coupled_24p",
        experiment_id=f"fmnist_seed{seed}_warm_coupled",
        parent_checkpoint_id=str(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz"),
        split_checksum=splits.split_checksum,
    )

    cold_ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    warm_ldr = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)

    if (cold_ckpt_dir / "latest_state.npz").exists() and (cold_ckpt_dir / "latest_audit.npz").exists() and not force:
        cold_st = TwoStreamCheckpointState.load(cold_ckpt_dir / "latest_state.npz")
        cold_aud = TwoStreamAuditState.load(cold_ckpt_dir / "latest_audit.npz")
    else:
        cold_st = init_two_stream_state(arch, arch, cold_cfg, cold_bank, cold_psi0, cold_ldr, precond_D=precond_D)
        cold_aud = init_two_stream_audit_state(
            arch, arch, cold_st.bank, cold_st.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="cold"
        )

    if (warm_ckpt_dir / "latest_state.npz").exists() and (warm_ckpt_dir / "latest_audit.npz").exists() and not force:
        warm_st = TwoStreamCheckpointState.load(warm_ckpt_dir / "latest_state.npz")
        warm_aud = TwoStreamAuditState.load(warm_ckpt_dir / "latest_audit.npz")
    else:
        warm_st = init_two_stream_state(arch, arch, warm_cfg, warm_bank, warm_psi0, warm_ldr, precond_D=precond_D)
        warm_aud = init_two_stream_audit_state(
            arch, arch, warm_st.bank, warm_st.tracker_params, splits.audit_256_x, splits.audit_256_y, start_type="warm"
        )

    # Initial warm hard mask on curve_1928 (lowest decile under initial warm ensemble)
    warm_curve_t0 = stream_evaluate_bank_raw_log_score(
        arch, warm_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_lm_c0 = warm_curve_t0["per_example_log_m_true"]
    warm_curve_hard_mask = warm_lm_c0 <= float(np.quantile(warm_lm_c0, 0.10))
    cold_curve_hard_mask = None

    n_blocks = max(1, int(total_passes) // int(block_passes))
    cold_res: Dict[str, Any] = {}
    warm_res: Dict[str, Any] = {}
    cold_wall = 0.0
    warm_wall = 0.0

    for b_idx in range(1, n_blocks + 1):
        target_p = b_idx * int(block_passes)
        print(f"  [Job 3 Block {b_idx}/{n_blocks}] Running Cold Coupled up to pass {target_p}/{total_passes}...")
        tc0 = time.perf_counter()
        cold_res = run_two_stream_passes(
            arch=arch,
            tracker_arch=arch,
            state=cold_st,
            loader=cold_ldr,
            audit_state=cold_aud,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
            curve_x=splits.curve_1928_x,
            curve_y=splits.curve_1928_y,
            heldout_x=splits.heldout_2048_x,
            heldout_y=splits.heldout_2048_y,
            curve_hard_mask=cold_curve_hard_mask,
            target_passes=target_p,
            block_size_passes=block_passes,
            checkpoint_dir=cold_ckpt_dir,
            deadline_epoch_sec=wall_deadline_epoch,
            reserve_sec=100.0,
        )
        cold_wall += time.perf_counter() - tc0
        cold_curve_hard_mask = cold_res.get("curve_hard_mask", cold_curve_hard_mask)
        c_last = cold_res["pass_records"][-1]
        print(
            f"    Cold Pass {c_last['pass']:2d}: val_mix_nll={c_last['curve_1928']['mixture_nll']:.4f}, "
            f"val_acc={c_last['curve_1928']['mixture_acc']*100:.2f}%, "
            f"trk_nll={c_last['tracker_curve_1928']['tracker_nll']:.4f}"
        )

        print(f"  [Job 3 Block {b_idx}/{n_blocks}] Running Warm Coupled up to pass {target_p}/{total_passes}...")
        tw0 = time.perf_counter()
        warm_res = run_two_stream_passes(
            arch=arch,
            tracker_arch=arch,
            state=warm_st,
            loader=warm_ldr,
            audit_state=warm_aud,
            x_256=splits.audit_256_x,
            y_256=splits.audit_256_y,
            curve_x=splits.curve_1928_x,
            curve_y=splits.curve_1928_y,
            heldout_x=splits.heldout_2048_x,
            heldout_y=splits.heldout_2048_y,
            curve_hard_mask=warm_curve_hard_mask,
            target_passes=target_p,
            block_size_passes=block_passes,
            checkpoint_dir=warm_ckpt_dir,
            deadline_epoch_sec=wall_deadline_epoch,
            reserve_sec=100.0,
        )
        warm_wall += time.perf_counter() - tw0
        w_last = warm_res["pass_records"][-1]
        print(
            f"    Warm Pass {w_last['pass']:2d}: val_mix_nll={w_last['curve_1928']['mixture_nll']:.4f}, "
            f"val_acc={w_last['curve_1928']['mixture_acc']*100:.2f}%, "
            f"trk_nll={w_last['tracker_curve_1928']['tracker_nll']:.4f}"
        )
        if cold_res.get("stopped_by_deadline") or warm_res.get("stopped_by_deadline"):
            break

    cold_res.pop("curve_hard_mask", None)
    warm_res.pop("curve_hard_mask", None)
    cold_res["compute_accounting"] = _state_compute_accounting(cold_st, cold_wall)
    warm_res["compute_accounting"] = _state_compute_accounting(warm_st, warm_wall)

    cold_end_curve_ev = stream_evaluate_bank_raw_log_score(
        arch, cold_st.bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_end_curve_ev = stream_evaluate_bank_raw_log_score(
        arch, warm_st.bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    coupled_equiv_curve = evaluate_cold_warm_validation_equivalence(cold_end_curve_ev, warm_end_curve_ev)
    coupled_equiv_curve["cold_mixture_nll"] = float(cold_end_curve_ev["mixture_nll"])
    coupled_equiv_curve["warm_mixture_nll"] = float(warm_end_curve_ev["mixture_nll"])

    cold_end_held_ev = stream_evaluate_bank_raw_log_score(
        arch, cold_st.bank, splits.heldout_2048_x, splits.heldout_2048_y
    )
    warm_end_held_ev = stream_evaluate_bank_raw_log_score(
        arch, warm_st.bank, splits.heldout_2048_x, splits.heldout_2048_y
    )

    result = {
        "job": 3,
        "seed": seed,
        "planned_passes_per_start": int(total_passes),
        "actual_cold_passes": int(cold_res["completed_passes"]),
        "actual_warm_passes": int(warm_res["completed_passes"]),
        "production_settings": {
            "eta": common_eta,
            "alpha": alpha_prod,
            "s_fit_steps": common_s_steps,
            "tracker_lr": common_tracker_lr,
            "b_factor": cold_cfg.b_factor,
            "c_d": cold_cfg.c_d,
            "gamma": cold_cfg.gamma,
            "b_theta": cold_cfg.b_theta,
            "b_z": cold_cfg.b_z,
            "r_moves": cold_cfg.r_moves,
        },
        "cold_coupled": {
            "checkpoint_dir": str(cold_ckpt_dir),
            "terminal_checkpoint": str(cold_ckpt_dir / f"pass_{cold_res['completed_passes']}.npz"),
            "heldout_2048_terminal_bank": cold_end_held_ev,
            "summary": cold_res,
            "audit_round_history": cold_aud.history,
        },
        "warm_coupled": {
            "checkpoint_dir": str(warm_ckpt_dir),
            "terminal_checkpoint": str(warm_ckpt_dir / f"pass_{warm_res['completed_passes']}.npz"),
            "heldout_2048_terminal_bank": warm_end_held_ev,
            "summary": warm_res,
            "audit_round_history": warm_aud.history,
        },
        "coupled_endpoint_equivalence_curve_1928": coupled_equiv_curve,
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def _run_frozen_branch_and_collect_blocks(
    arch: ArchitectureSpec,
    parent_ckpt_path: Path,
    frozen_tracker_params: jnp.ndarray,
    branch_id: str,
    branch_dir: Path,
    splits: HostFashionMNISTSplits,
    n_passes: int = 4,
    eta_override: Optional[float] = None,
    seed_offset: int = 0,
    wall_deadline_epoch: Optional[float] = None,
) -> Tuple[Dict[str, Any], jnp.ndarray]:
    """Fork from a saved checkpoint, freeze q (alpha=0, s=0), use fresh noise, and run n_passes,
    collecting per-pass particle banks to compute frozen-response self-consistency E_{R_q}[p_i/q_i - 1].
    """
    st_fork = TwoStreamCheckpointState.load(parent_ckpt_path)
    st_fork.parent_checkpoint_id = str(parent_ckpt_path)
    st_fork.experiment_id = branch_id
    st_fork.stage_id = branch_id
    st_fork.tracker_params = jnp.array(frozen_tracker_params, copy=True, dtype=jnp.float32)
    st_fork.alpha = 0.0
    st_fork.s_fit_steps = 0
    if eta_override is not None:
        st_fork.eta = float(eta_override)
    st_fork.round_t = 0
    st_fork.total_moves_per_particle = 0
    st_fork.tracker_updates = 0
    st_fork.examples_processed_particles = 0
    st_fork.examples_processed_tracker = 0
    st_fork.live_backward_passes = 0
    st_fork.tracker_backward_passes = 0
    st_fork.extra_tracker_forwards = 0
    st_fork.diagnostic_forwards = 0

    n_particles = int(st_fork.bank.shape[0])
    for j in range(n_particles):
        st_fork.rng_particle_data_keys[j] = np.asarray(
            jax.random.fold_in(jnp.asarray(st_fork.rng_particle_data_keys[j], dtype=jnp.uint32), 5000 + seed_offset + j),
            dtype=np.uint32,
        )
        st_fork.rng_particle_noise_keys[j] = np.asarray(
            jax.random.fold_in(jnp.asarray(st_fork.rng_particle_noise_keys[j], dtype=jnp.uint32), 6000 + seed_offset + j),
            dtype=np.uint32,
        )

    ldr_fork = TwoStreamBatchLoader(splits.train_source, n_particles=n_particles, seed=11 + seed_offset)
    aud_fork = init_two_stream_audit_state(
        arch,
        arch,
        st_fork.bank,
        st_fork.tracker_params,
        splits.audit_256_x,
        splits.audit_256_y,
        start_type="warm",
    )
    t_b0 = time.perf_counter()
    run_res = run_two_stream_passes(
        arch=arch,
        tracker_arch=arch,
        state=st_fork,
        loader=ldr_fork,
        audit_state=aud_fork,
        x_256=splits.audit_256_x,
        y_256=splits.audit_256_y,
        curve_x=splits.curve_1928_x,
        curve_y=splits.curve_1928_y,
        heldout_x=splits.heldout_2048_x,
        heldout_y=splits.heldout_2048_y,
        target_passes=n_passes,
        block_size_passes=n_passes,
        checkpoint_dir=branch_dir,
        deadline_epoch_sec=wall_deadline_epoch,
        reserve_sec=100.0,
        record_frozen_blocks=True,
    )
    b_wall = time.perf_counter() - t_b0

    block_log_means_curve = run_res.pop("frozen_block_log_means_curve")
    run_res.pop("frozen_block_banks", None)
    run_res.pop("curve_hard_mask", None)
    run_res["compute_accounting"] = _state_compute_accounting(st_fork, b_wall)

    _, _, lq_c = compute_labelled_log_probs_bank_and_tracker(
        arch, arch, st_fork.bank, st_fork.tracker_params, splits.curve_1928_x, splits.curve_1928_y
    )
    sc_curve = evaluate_frozen_response_self_consistency(block_log_means_curve, lq_c)

    early_late = {}
    if block_log_means_curve.shape[0] >= 2:
        mid = max(1, block_log_means_curve.shape[0] // 2)
        early_sc = evaluate_frozen_response_self_consistency(block_log_means_curve[:mid], lq_c)
        late_sc = evaluate_frozen_response_self_consistency(block_log_means_curve[mid:], lq_c)
        early_late = {
            "early_blocks_mean_r_minus_1_all": early_sc["cohorts"]["overall"]["mean_residual"],
            "late_blocks_mean_r_minus_1_all": late_sc["cohorts"]["overall"]["mean_residual"],
            "early_blocks_nll": float(
                np.mean([p["curve_1928"]["mixture_nll"] for p in run_res["pass_records"][:mid]])
            ),
            "late_blocks_nll": float(
                np.mean([p["curve_1928"]["mixture_nll"] for p in run_res["pass_records"][mid:]])
            ),
        }

    end_held_ev = stream_evaluate_bank_raw_log_score(
        arch, st_fork.bank, splits.heldout_2048_x, splits.heldout_2048_y
    )
    branch_summary = {
        "branch_id": branch_id,
        "parent_checkpoint": str(parent_ckpt_path),
        "checkpoint_dir": str(branch_dir),
        "terminal_checkpoint": str(branch_dir / f"pass_{run_res['completed_passes']}.npz"),
        "completed_passes": int(run_res["completed_passes"]),
        "heldout_2048_terminal_bank": end_held_ev,
        "run_summary": run_res,
        "self_consistency_curve_1928": sc_curve,
        "early_vs_late_blocks": early_late,
    }
    return branch_summary, st_fork.bank


def run_job4_frozen_controls(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    frozen_passes: int = 4,
    wall_deadline_epoch: Optional[float] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 4: Frozen controls from coupled endpoints (§8 Job 4)."""
    out_path = results_dir / f"job4_frozen_controls_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 4] Loading completed frozen controls from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 4] Frozen Controls from Coupled Endpoints ({frozen_passes} passes/branch, seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    job3 = load_json(results_dir / f"job3_coupled_runs_seed{seed}.json")
    cold_term_ckpt = Path(job3["cold_coupled"]["terminal_checkpoint"])
    warm_term_ckpt = Path(job3["warm_coupled"]["terminal_checkpoint"])

    st_cold_term = TwoStreamCheckpointState.load(cold_term_ckpt)
    st_warm_term = TwoStreamCheckpointState.load(warm_term_ckpt)

    print("  [Job 4.1] Running Cold Frozen at Own Terminal Tracker (cold_frozen_own_4p)...")
    cold_own_summary, cold_own_bank = _run_frozen_branch_and_collect_blocks(
        arch=arch,
        parent_ckpt_path=cold_term_ckpt,
        frozen_tracker_params=st_cold_term.tracker_params,
        branch_id=f"fmnist_seed{seed}_cold_frozen_own_4p",
        branch_dir=snapshots_dir / f"cold_frozen_own_seed{seed}",
        splits=splits,
        n_passes=frozen_passes,
        seed_offset=100,
        wall_deadline_epoch=wall_deadline_epoch,
    )
    print(
        f"    Cold Own Frozen: E[p/q-1]={cold_own_summary['self_consistency_curve_1928']['cohorts']['overall']['mean_residual']:+.4f} "
        f"(SE={cold_own_summary['self_consistency_curve_1928']['cohorts']['overall']['block_se']:.4f}), "
        f"final_val_nll={cold_own_summary['run_summary']['pass_records'][-1]['curve_1928']['mixture_nll']:.4f}"
    )

    print("  [Job 4.2] Running Warm Frozen at Own Terminal Tracker (warm_frozen_own_4p)...")
    warm_own_summary, warm_own_bank = _run_frozen_branch_and_collect_blocks(
        arch=arch,
        parent_ckpt_path=warm_term_ckpt,
        frozen_tracker_params=st_warm_term.tracker_params,
        branch_id=f"fmnist_seed{seed}_warm_frozen_own_4p",
        branch_dir=snapshots_dir / f"warm_frozen_own_seed{seed}",
        splits=splits,
        n_passes=frozen_passes,
        seed_offset=200,
        wall_deadline_epoch=wall_deadline_epoch,
    )
    print(
        f"    Warm Own Frozen: E[p/q-1]={warm_own_summary['self_consistency_curve_1928']['cohorts']['overall']['mean_residual']:+.4f} "
        f"(SE={warm_own_summary['self_consistency_curve_1928']['cohorts']['overall']['block_se']:.4f}), "
        f"final_val_nll={warm_own_summary['run_summary']['pass_records'][-1]['curve_1928']['mixture_nll']:.4f}"
    )

    print("  [Job 4.3] Running Warm Frozen at Saved Cold Terminal Tracker (warm_frozen_at_cold_q_4p)...")
    warm_at_cold_q_summary, warm_at_cold_q_bank = _run_frozen_branch_and_collect_blocks(
        arch=arch,
        parent_ckpt_path=warm_term_ckpt,
        frozen_tracker_params=st_cold_term.tracker_params,
        branch_id=f"fmnist_seed{seed}_warm_frozen_at_cold_q_4p",
        branch_dir=snapshots_dir / f"warm_frozen_at_cold_q_seed{seed}",
        splits=splits,
        n_passes=frozen_passes,
        seed_offset=300,
        wall_deadline_epoch=wall_deadline_epoch,
    )
    print(
        f"    Warm at Cold q Frozen: E[p/q-1]={warm_at_cold_q_summary['self_consistency_curve_1928']['cohorts']['overall']['mean_residual']:+.4f} "
        f"(SE={warm_at_cold_q_summary['self_consistency_curve_1928']['cohorts']['overall']['block_se']:.4f}), "
        f"final_val_nll={warm_at_cold_q_summary['run_summary']['pass_records'][-1]['curve_1928']['mixture_nll']:.4f}"
    )

    cold_own_ev = stream_evaluate_bank_raw_log_score(
        arch, cold_own_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_own_ev = stream_evaluate_bank_raw_log_score(
        arch, warm_own_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )
    warm_at_cold_ev = stream_evaluate_bank_raw_log_score(
        arch, warm_at_cold_q_bank, splits.curve_1928_x, splits.curve_1928_y, return_per_example=True
    )

    common_q_equiv_curve = evaluate_cold_warm_validation_equivalence(cold_own_ev, warm_at_cold_ev)
    common_q_equiv_curve["cold_mixture_nll"] = float(cold_own_ev["mixture_nll"])
    common_q_equiv_curve["warm_mixture_nll"] = float(warm_at_cold_ev["mixture_nll"])

    own_q_equiv_curve = evaluate_cold_warm_validation_equivalence(cold_own_ev, warm_own_ev)
    own_q_equiv_curve["cold_mixture_nll"] = float(cold_own_ev["mixture_nll"])
    own_q_equiv_curve["warm_mixture_nll"] = float(warm_own_ev["mixture_nll"])

    result = {
        "job": 4,
        "seed": seed,
        "frozen_passes_per_branch": int(frozen_passes),
        "cold_own_and_cold_common_reuse_disclosure": (
            "Per §8 Job 4: The cold-own and cold-common branches share the exact same saved cold terminal "
            "tracker and starting checkpoint; cold_frozen_own_4p supplies both roles and its 4-pass compute "
            "cost is counted strictly once."
        ),
        "passes_charged_cold": int(cold_own_summary["completed_passes"]),
        "passes_charged_warm": int(
            warm_own_summary["completed_passes"] + warm_at_cold_q_summary["completed_passes"]
        ),
        "cold_frozen_own_4p": cold_own_summary,
        "warm_frozen_own_4p": warm_own_summary,
        "warm_frozen_at_cold_q_4p": warm_at_cold_q_summary,
        "common_cold_q_equivalence_curve_1928": common_q_equiv_curve,
        "own_terminal_q_equivalence_curve_1928": own_q_equiv_curve,
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def run_job5_mechanism_fork(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    fork_passes: int = 4,
    wall_deadline_epoch: Optional[float] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 5: At most one mechanism-specific four-pass fork per eligible start (§8 Job 5)."""
    out_path = results_dir / f"job5_mechanism_fork_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 5] Loading completed mechanism-specific fork from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 5] Mechanism-Specific Four-Pass Fork ({fork_passes} passes/start, seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    job3 = load_json(results_dir / f"job3_coupled_runs_seed{seed}.json")
    job4 = load_json(results_dir / f"job4_frozen_controls_seed{seed}.json")

    cold_term_ckpt = Path(job3["cold_coupled"]["terminal_checkpoint"])
    warm_term_ckpt = Path(job3["warm_coupled"]["terminal_checkpoint"])
    st_cold_term = TwoStreamCheckpointState.load(cold_term_ckpt)
    st_warm_term = TwoStreamCheckpointState.load(warm_term_ckpt)

    common_equiv = job4["common_cold_q_equivalence_curve_1928"]
    cold_warm_discrepancy = not bool(common_equiv["equivalent_both"])

    cold_hist = job3["cold_coupled"]["audit_round_history"]
    warm_hist = job3["warm_coupled"]["audit_round_history"]
    late_cold_lag = float(np.mean([r["log_m_over_za_all"]["mean"] for r in cold_hist[-108:]])) if cold_hist else 0.0
    late_cold_sat_hard = float(np.mean([r["A_over_1m_hard"] for r in cold_hist[-108:]])) if cold_hist else 1.0
    late_warm_sat_hard = float(np.mean([r["A_over_1m_hard"] for r in warm_hist[-108:]])) if warm_hist else 1.0

    eta_prod = float(job3["production_settings"]["eta"])
    eta_half = eta_prod * 0.5

    if cold_warm_discrepancy or late_cold_sat_hard < 0.75 or late_warm_sat_hard < 0.75:
        trigger_name = "saturation_or_cold_warm_discrepancy_at_common_frozen_target"
        changed_setting = f"particle_kernel_step_eta_halved_from_{eta_prod:g}_to_{eta_half:g}_at_fixed_terminal_q"
        comparison_cohort = "curve_1928_overall_and_hard_decile_paired_against_job4_frozen_own_4p"
    else:
        trigger_name = "unresolved_finite_block_self_consistency_refinement"
        changed_setting = f"independent_frozen_block_at_calibrated_smaller_step_eta_{eta_half:g}"
        comparison_cohort = "curve_1928_overall_and_hard_decile_paired_against_job4_frozen_own_4p"

    fork_manifest = {
        "seed": seed,
        "predeclared_at_epoch": time.time(),
        "trigger_fired": trigger_name,
        "evidence": {
            "common_cold_q_nll_diff": common_equiv["mean_signed_nll_diff"],
            "common_cold_q_mean_tv": common_equiv["mean_predictive_tv"],
            "common_cold_q_passed_equivalence": common_equiv["equivalent_both"],
            "late_cold_mean_log_m_over_za": late_cold_lag,
            "late_cold_hard_A_over_1_minus_m": late_cold_sat_hard,
            "late_warm_hard_A_over_1_minus_m": late_warm_sat_hard,
        },
        "one_changed_setting": changed_setting,
        "comparison_cohort": comparison_cohort,
        "cold_fork": {
            "parent_checkpoint": str(cold_term_ckpt),
            "paired_control_branch": f"fmnist_seed{seed}_cold_frozen_own_4p",
            "eta_fork": eta_half,
            "eta_control": eta_prod,
            "passes": int(fork_passes),
        },
        "warm_fork": {
            "parent_checkpoint": str(warm_term_ckpt),
            "paired_control_branch": f"fmnist_seed{seed}_warm_frozen_own_4p",
            "eta_fork": eta_half,
            "eta_control": eta_prod,
            "passes": int(fork_passes),
        },
    }
    manifest_path = results_dir / f"fork_manifest_seed{seed}.json"
    save_json_atomic(fork_manifest, manifest_path)
    print(f"  [Job 5 Manifest] Predeclared fork trigger='{trigger_name}' -> saved to {manifest_path.name}")

    print(f"  [Job 5.1] Running Cold 4-Pass Fork at eta/2={eta_half:g} from coupled endpoint...")
    cold_fork_summary, _ = _run_frozen_branch_and_collect_blocks(
        arch=arch,
        parent_ckpt_path=cold_term_ckpt,
        frozen_tracker_params=st_cold_term.tracker_params,
        branch_id=f"fmnist_seed{seed}_cold_fork_eta_half_4p",
        branch_dir=snapshots_dir / f"cold_fork_eta_half_seed{seed}",
        splits=splits,
        n_passes=fork_passes,
        eta_override=eta_half,
        seed_offset=400,
        wall_deadline_epoch=wall_deadline_epoch,
    )

    print(f"  [Job 5.2] Running Warm 4-Pass Fork at eta/2={eta_half:g} from coupled endpoint...")
    warm_fork_summary, _ = _run_frozen_branch_and_collect_blocks(
        arch=arch,
        parent_ckpt_path=warm_term_ckpt,
        frozen_tracker_params=st_warm_term.tracker_params,
        branch_id=f"fmnist_seed{seed}_warm_fork_eta_half_4p",
        branch_dir=snapshots_dir / f"warm_fork_eta_half_seed{seed}",
        splits=splits,
        n_passes=fork_passes,
        eta_override=eta_half,
        seed_offset=500,
        wall_deadline_epoch=wall_deadline_epoch,
    )

    cold_ctrl_nll = float(
        job4["cold_frozen_own_4p"]["run_summary"]["pass_records"][-1]["curve_1928"]["mixture_nll"]
    )
    cold_fork_nll = float(
        cold_fork_summary["run_summary"]["pass_records"][-1]["curve_1928"]["mixture_nll"]
    )
    warm_ctrl_nll = float(
        job4["warm_frozen_own_4p"]["run_summary"]["pass_records"][-1]["curve_1928"]["mixture_nll"]
    )
    warm_fork_nll = float(
        warm_fork_summary["run_summary"]["pass_records"][-1]["curve_1928"]["mixture_nll"]
    )

    total_cold_passes_jobs2_to_5 = (
        4
        + int(job3["actual_cold_passes"])
        + int(job4["passes_charged_cold"])
        + int(cold_fork_summary["completed_passes"])
    )
    total_warm_passes_jobs2_to_5 = (
        4
        + int(job3["actual_warm_passes"])
        + int(job4["passes_charged_warm"])
        + int(warm_fork_summary["completed_passes"])
    )
    print(
        f"    Job 5 Done: Cold NLL (ctrl={cold_ctrl_nll:.4f} vs fork={cold_fork_nll:.4f}), "
        f"Warm NLL (ctrl={warm_ctrl_nll:.4f} vs fork={warm_fork_nll:.4f}). "
        f"Total passes Jobs 2–5: Cold={total_cold_passes_jobs2_to_5}/40, Warm={total_warm_passes_jobs2_to_5}/40."
    )

    result = {
        "job": 5,
        "seed": seed,
        "manifest_path": str(manifest_path),
        "fork_manifest": fork_manifest,
        "cold_fork_4p": cold_fork_summary,
        "warm_fork_4p": warm_fork_summary,
        "comparison_against_paired_control": {
            "cold_control_final_val_nll": cold_ctrl_nll,
            "cold_fork_final_val_nll": cold_fork_nll,
            "cold_fork_minus_control_nll": cold_fork_nll - cold_ctrl_nll,
            "warm_control_final_val_nll": warm_ctrl_nll,
            "warm_fork_final_val_nll": warm_fork_nll,
            "warm_fork_minus_control_nll": warm_fork_nll - warm_ctrl_nll,
        },
        "total_passes_jobs_2_to_5": {
            "cold_passes": total_cold_passes_jobs2_to_5,
            "warm_passes": total_warm_passes_jobs2_to_5,
            "budget_cap_per_start": 40,
            "within_budget_cap": bool(total_cold_passes_jobs2_to_5 <= 40 and total_warm_passes_jobs2_to_5 <= 40),
        },
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def run_job6_baselines_and_confirmation(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    seed: int = 11,
    force: bool = False,
) -> Dict[str, Any]:
    """Job 6: Baselines (Compute-Matched Cold DE & Warm DE Continuation), Streamed Train-Set
    Evaluations at Initial/Final Checkpoints, and Confirmation Seeds Decision (§8 Job 6).
    """
    out_path = results_dir / f"job6_baselines_seed{seed}.json"
    if out_path.exists() and not force:
        print(f"[Job 6] Loading completed baselines & train-set evaluations from {out_path}...")
        return load_json(out_path)

    t0_job = time.perf_counter()
    print(f"\n=== [Job 6] Compute-Matched DE Baselines & Streamed Train-Set Evaluations (seed={seed}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    cold_bank, cold_psi0, warm_bank, warm_psi0 = _load_initial_banks_and_trackers(snapshots_dir, seed)

    job3 = load_json(results_dir / f"job3_coupled_runs_seed{seed}.json")
    job4 = load_json(results_dir / f"job4_frozen_controls_seed{seed}.json")
    coupled_passes = int(job3["actual_cold_passes"])

    print(f"  [Job 6.1] Running Compute-Matched Cold Deep Ensemble ({coupled_passes} epochs from saved cold prior tensors)...")
    cold_de_res = train_deep_ensemble_host(
        arch=arch,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        n_particles=8,
        epochs=coupled_passes,
        seed=seed + 200,
        lr0=0.05,
        lr_min=0.0005,
        batch_size=128,
        momentum=0.9,
        init_members=cold_bank,
        cal_split_name="cal_1024",
        cal_split_hash=splits.cal_1024_hash,
    )
    cold_de_path = snapshots_dir / f"cold_de_comparator_{coupled_passes}ep_seed{seed}.npz"
    np.savez(
        cold_de_path,
        selected_members=np.asarray(cold_de_res["selected_members"], dtype=np.float32),
        final_epoch_members=np.asarray(cold_de_res["final_epoch_members"], dtype=np.float32),
    )
    cold_de_curve = stream_evaluate_bank_raw_log_score(
        arch, cold_de_res["selected_members"], splits.curve_1928_x, splits.curve_1928_y
    )
    cold_de_held = stream_evaluate_bank_raw_log_score(
        arch, cold_de_res["selected_members"], splits.heldout_2048_x, splits.heldout_2048_y
    )

    print(f"  [Job 6.2] Running Compute-Matched Warm Deep Ensemble Continuation (+{coupled_passes} epochs from saved warm DE)...")
    d_warm_de = np.load(snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz", allow_pickle=True)
    warm_final_ep_members = jnp.asarray(d_warm_de["final_epoch_members"], dtype=jnp.float32)
    warm_final_velocities = jnp.asarray(d_warm_de["final_velocities"], dtype=jnp.float32)

    warm_cont_res = train_deep_ensemble_host(
        arch=arch,
        train_source=splits.train_source,
        cal_x=splits.cal_1024_x,
        cal_y=splits.cal_1024_y,
        n_particles=8,
        epochs=coupled_passes,
        seed=seed + 500,
        lr0=0.005,
        lr_min=0.0005,
        batch_size=128,
        momentum=0.9,
        init_members=warm_final_ep_members,
        init_velocities=warm_final_velocities,
        cal_split_name="cal_1024",
        cal_split_hash=splits.cal_1024_hash,
    )
    warm_init_cal = stream_evaluate_bank_raw_log_score(arch, warm_bank, splits.cal_1024_x, splits.cal_1024_y)
    cont_np = np.asarray(warm_cont_res["selected_members"], dtype=np.float32).copy()
    warm_np = np.asarray(warm_bank, dtype=np.float32)
    for m in range(8):
        if warm_init_cal["member_nlls"][m] < warm_cont_res["best_cal_nlls"][m]:
            cont_np[m] = warm_np[m]
    warm_cont_bank = jnp.asarray(cont_np, dtype=jnp.float32)
    warm_cont_path = snapshots_dir / f"warm_de_continuation_{coupled_passes}ep_seed{seed}.npz"
    np.savez(warm_cont_path, selected_members=cont_np)
    warm_cont_curve = stream_evaluate_bank_raw_log_score(
        arch, warm_cont_bank, splits.curve_1928_x, splits.curve_1928_y
    )
    warm_cont_held = stream_evaluate_bank_raw_log_score(
        arch, warm_cont_bank, splits.heldout_2048_x, splits.heldout_2048_y
    )

    print("  [Job 6.3] Running streamed raw log-score evaluations on full 55,000 train split (test remains sealed)...")
    train_x = splits.train_source.images
    train_y = splits.train_source.labels

    st_cold_coupled_end = TwoStreamCheckpointState.load(Path(job3["cold_coupled"]["terminal_checkpoint"]))
    st_warm_coupled_end = TwoStreamCheckpointState.load(Path(job3["warm_coupled"]["terminal_checkpoint"]))
    st_cold_frozen_end = TwoStreamCheckpointState.load(Path(job4["cold_frozen_own_4p"]["terminal_checkpoint"]))
    st_warm_frozen_end = TwoStreamCheckpointState.load(Path(job4["warm_frozen_own_4p"]["terminal_checkpoint"]))

    streamed_train_evals = {
        "cold_init_bank": stream_evaluate_bank_raw_log_score(arch, cold_bank, train_x, train_y, chunk_size=1024),
        "cold_init_tracker": stream_evaluate_tracker_raw_log_score(arch, cold_psi0, train_x, train_y, chunk_size=1024),
        "warm_init_de_bank": stream_evaluate_bank_raw_log_score(arch, warm_bank, train_x, train_y, chunk_size=1024),
        "warm_init_tracker": stream_evaluate_tracker_raw_log_score(arch, warm_psi0, train_x, train_y, chunk_size=1024),
        "cold_coupled_24p_bank": stream_evaluate_bank_raw_log_score(
            arch, st_cold_coupled_end.bank, train_x, train_y, chunk_size=1024
        ),
        "cold_coupled_24p_tracker": stream_evaluate_tracker_raw_log_score(
            arch, st_cold_coupled_end.tracker_params, train_x, train_y, chunk_size=1024
        ),
        "warm_coupled_24p_bank": stream_evaluate_bank_raw_log_score(
            arch, st_warm_coupled_end.bank, train_x, train_y, chunk_size=1024
        ),
        "warm_coupled_24p_tracker": stream_evaluate_tracker_raw_log_score(
            arch, st_warm_coupled_end.tracker_params, train_x, train_y, chunk_size=1024
        ),
        "cold_frozen_own_4p_bank": stream_evaluate_bank_raw_log_score(
            arch, st_cold_frozen_end.bank, train_x, train_y, chunk_size=1024
        ),
        "warm_frozen_own_4p_bank": stream_evaluate_bank_raw_log_score(
            arch, st_warm_frozen_end.bank, train_x, train_y, chunk_size=1024
        ),
        "cold_de_24ep_bank": stream_evaluate_bank_raw_log_score(
            arch, cold_de_res["selected_members"], train_x, train_y, chunk_size=1024
        ),
        "warm_de_cont_24ep_bank": stream_evaluate_bank_raw_log_score(
            arch, warm_cont_bank, train_x, train_y, chunk_size=1024
        ),
    }

    common_equiv = job4["common_cold_q_equivalence_curve_1928"]
    own_equiv = job4["own_terminal_q_equivalence_curve_1928"]
    primary_comparison_passed = bool(common_equiv["equivalent_both"] and own_equiv["equivalent_both"])
    confirmation_seeds_status = {
        "seeds": [23, 47],
        "status": "not_run_pending_primary_equivalence" if not primary_comparison_passed else "eligible",
        "reason": (
            "Per §8 Job 6 & §9 item 4: Seed 11 screens the method; only after a valid primary comparison "
            "(cold/warm equivalence within [-0.01, 0.01] NLL diff and < 0.02 TV, plus passing tracker/kernel gates) "
            "should independent confirmation seeds 23 and 47 be run, otherwise leave them explicitly pending."
        ),
    }

    result = {
        "job": 6,
        "seed": seed,
        "test_set_sealed": True,
        "compute_matching_rule": (
            f"Matched gradient pass equivalents per particle ({coupled_passes} passes = {coupled_passes} epochs "
            f"of 55,000 training examples per member), starting from the exact same saved initial tensors "
            f"(cold_prior_bank_seed{seed}.npz for Cold DE; warm_de_bank_seed{seed}_cal1024.npz for Warm DE Continuation). "
            f"Warm-start 30-epoch construction is charged separately on both warm arms."
        ),
        "cold_de_comparator": {
            "checkpoint_path": str(cold_de_path),
            "selected_epochs": cold_de_res["selected_epochs"],
            "compute_accounting": cold_de_res["compute_accounting"],
            "curve_1928_metrics": cold_de_curve,
            "heldout_2048_metrics": cold_de_held,
        },
        "warm_de_continuation": {
            "checkpoint_path": str(warm_cont_path),
            "selected_epochs": warm_cont_res["selected_epochs"],
            "compute_accounting": warm_cont_res["compute_accounting"],
            "curve_1928_metrics": warm_cont_curve,
            "heldout_2048_metrics": warm_cont_held,
        },
        "streamed_train_55000_evaluations": streamed_train_evals,
        "confirmation_seeds": confirmation_seeds_status,
        "wall_time_sec": time.perf_counter() - t0_job,
    }
    save_json_atomic(result, out_path)
    return result


def run_overnight_queue(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    seed: int = 11,
    coupled_passes: int = 24,
    wall_limit_sec: float = 28_800.0,
    reporting_reserve_sec: float = 600.0,
    jobs: Optional[List[int]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute the Section 8 adaptive overnight queue (Jobs 0 through 7) with wall-time reserve protection."""
    t0_queue = time.time()
    deadline_epoch = t0_queue + float(wall_limit_sec) - float(reporting_reserve_sec)
    target_jobs = [0, 1, 2, 3, 4, 5, 6, 7] if jobs is None else jobs

    results_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {"seed": seed, "executed_jobs": []}

    if 0 in target_jobs:
        j0 = run_job0_commissioning(results_dir=results_dir, snapshots_dir=snapshots_dir, force=force)
        summary["executed_jobs"].append(0)
        if (
            j0["gate1_offline_end_to_end"]["status"] != "passed"
            or j0["gate2_data_size_independence"]["status"] != "passed"
            or j0["gate3_restart_and_timing"]["status"] != "passed"
        ):
            raise RuntimeError("Mandatory offline commissioning gate (Gate 1, 2, or 3) failed! Blocking image training.")

    if 1 in target_jobs and time.time() < deadline_epoch:
        run_job1_prepare_starts_and_tracker_gates(
            results_dir=results_dir, snapshots_dir=snapshots_dir, seed=seed, force=force
        )
        summary["executed_jobs"].append(1)

    if 2 in target_jobs and time.time() < deadline_epoch:
        run_job2_kernel_calibration(
            results_dir=results_dir, snapshots_dir=snapshots_dir, seed=seed, force=force
        )
        summary["executed_jobs"].append(2)

    if 3 in target_jobs and time.time() < deadline_epoch:
        run_job3_coupled_runs(
            results_dir=results_dir,
            snapshots_dir=snapshots_dir,
            seed=seed,
            total_passes=coupled_passes,
            wall_deadline_epoch=deadline_epoch,
            force=force,
        )
        summary["executed_jobs"].append(3)

    if 4 in target_jobs and time.time() < deadline_epoch:
        run_job4_frozen_controls(
            results_dir=results_dir,
            snapshots_dir=snapshots_dir,
            seed=seed,
            frozen_passes=4,
            wall_deadline_epoch=deadline_epoch,
            force=force,
        )
        summary["executed_jobs"].append(4)

    if 5 in target_jobs and time.time() < deadline_epoch:
        run_job5_mechanism_fork(
            results_dir=results_dir,
            snapshots_dir=snapshots_dir,
            seed=seed,
            fork_passes=4,
            wall_deadline_epoch=deadline_epoch,
            force=force,
        )
        summary["executed_jobs"].append(5)

    if 6 in target_jobs and time.time() < deadline_epoch:
        run_job6_baselines_and_confirmation(
            results_dir=results_dir, snapshots_dir=snapshots_dir, seed=seed, force=force
        )
        summary["executed_jobs"].append(6)

    if 7 in target_jobs:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.generate_nn_report import generate_two_stream_morning_report_and_plots

        rep_info = generate_two_stream_morning_report_and_plots(
            results_dir=results_dir,
            snapshots_dir=snapshots_dir,
            figures_dir=figures_dir,
            seed=seed,
        )
        summary["executed_jobs"].append(7)
        summary["report_info"] = rep_info

    summary["total_wall_sec"] = time.time() - t0_queue
    save_json_atomic(summary, results_dir / f"queue_status_seed{seed}.json")
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Two-Stream Raw Log-Score PrO-EFP Commissioning and Overnight Runner."
    )
    parser.add_argument("--worker-data-size", action="store_true", help="Internal flag for Gate 2 fresh-process worker.")
    parser.add_argument("--worker-mode", type=str, default="stateless_generator")
    parser.add_argument("--worker-nrows", type=int, default=55_000)
    parser.add_argument("--worker-out", type=str, default="")

    parser.add_argument(
        "--job",
        type=str,
        default="all",
        help="Which job to run: 'all' or comma-separated job numbers e.g. '0,1,2,3,4,5,6,7'.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--coupled-passes", type=int, default=24)
    parser.add_argument("--wall-limit-sec", type=float, default=28_800.0)
    parser.add_argument("--reporting-reserve-sec", type=float, default=600.0)
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--snapshots-dir", type=str, default=str(DEFAULT_SNAPSHOTS_DIR))
    parser.add_argument("--figures-dir", type=str, default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--force", action="store_true", help="Re-run even if output JSON already exists.")
    args = parser.parse_args(argv)

    if args.worker_data_size:
        run_data_size_independence_worker(
            mode=args.worker_mode,
            n_rows=args.worker_nrows,
            out_json=Path(args.worker_out),
        )
        return

    if args.job.strip().lower() == "all":
        job_list = [0, 1, 2, 3, 4, 5, 6, 7]
    else:
        job_list = [int(x.strip()) for x in args.job.split(",") if x.strip()]

    run_overnight_queue(
        results_dir=Path(args.results_dir),
        snapshots_dir=Path(args.snapshots_dir),
        figures_dir=Path(args.figures_dir),
        seed=args.seed,
        coupled_passes=args.coupled_passes,
        wall_limit_sec=args.wall_limit_sec,
        reporting_reserve_sec=args.reporting_reserve_sec,
        jobs=job_list,
        force=args.force,
    )


if __name__ == "__main__":
    main()
