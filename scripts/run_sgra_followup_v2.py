#!/usr/bin/env python3
"""Master resumable execution runner for the Revised EHT Sgr A* PrO Follow-Up Specification.

Implements all phases of `markdowns/revised_pro_eht_follow_up_specification.md`:
  - Stage `audit`: Phase 0 git/hardware/AZ-LM Gaussian ratio audit & fwd vs. value_and_grad benchmark.
  - Stage `smoke`: End-to-end T=200 smoke test across M1, M1-temp, M2-*, M3, M3-fixed, HDR, synthetics.
  - Stage `core`: Split-Interleaved (B_std) warm-start, MFLD tuning, 3-seed M1/M1-temp/M3/M3-fixed,
                  3-seed T=100k M2-pCN/M2-grad/M2-MFLD, Seed 0 M2-Restart, and 4-ladder PT metrics.
  - Stage `nrpt`: Bounded Phase 5 NRPT schedule (shared t=0, Full/Half/Quarter pilot on M2-pCN s0,
                  Full NRPT-32 on 3-seed endpoints, warm-started Reduced trajectory at 20k/40k/60k/80k,
                  and Restart ablation).
  - Stage `contiguous`: Split-Contiguous (scans 18..25, B_std) 3-seed M1, M1-temp, M2-pCN, M3, M3-fixed.
  - Stage `synthetics`: Controlled S0, S1a, S1b (B_std) 3-seed M1, M1-temp, M2-pCN, M3 + oracle NLLs.
  - Stage `sweeps`: Seed 0 Sweep-Lambda (sqrt(n), 0.5*n) and Sweep-SysErr (B_high, B_lm_gain).

All artifacts are persisted under `results/followup_v2/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pro_efp.config  # noqa: F401 - enforce float64 & non-preallocating CUDA allocator
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.sgra.data import (
    DEFAULT_CONTIGUOUS_TEST_SCANS,
    SgrADataset,
    compute_az_lm_gaussian_audit,
    make_dataset_with_fixed_var_floor,
    make_followup_v2_data_config,
    preprocess_sgra_097_lo_hops,
)
from pro_efp.sgra.evaluator import (
    compute_direct_bank_metrics,
    evaluate_checkpoint_nrpt_budget,
    sample_bayesian_reference_nrpt,
    sample_posterior_pt4,
)
from pro_efp.sgra.kernels import (
    EFPState,
    GAIN_A_DEFAULT,
    GAIN_B_DEFAULT,
    KERNEL_COST_PER_PARTICLE_STEP,
    SUBBLOCK_STEPS,
    extract_s_bar_tail,
    get_compiled_chunk_runner,
    init_efp_state,
    make_block_precond,
)
from pro_efp.sgra.metrics_v2 import (
    benchmark_fwd_vs_vg,
    compute_aligned_sky_diagnostics,
    compute_full_predictive_metrics,
)
from pro_efp.sgra.model import SgrAResolveModel
from pro_efp.sgra.synthetic import (
    build_synthetic_s0,
    build_synthetic_s1a,
    build_synthetic_s1b,
    construct_four_mixture_skies,
)
from pro_efp.sgra.var_model import M3_FIXED_PHI, sample_m3_bayes_varfitted_nrpt
from pro_efp.sgra.warmstart import (
    WarmStartBundle,
    build_or_load_warmstart,
    extract_seed_slice,
    find_static_map,
)

RESULTS_DIR = REPO_ROOT / "results" / "followup_v2"
SEEDS_CORE = (0, 1, 2)
TRAJ_HORIZON = 100_000
N_PARTICLES = 64
COARSE_TRAJ_STEPS = (20_000, 40_000, 60_000, 80_000)
RESTART_EVAL_STEPS = (20_000, 60_000, 100_000)


# ---------------------------------------------------------------------------
# Atomic JSON/NPZ I/O Utilities
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_clean(payload), f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _hardware_info() -> Dict[str, Any]:
    gpu_str = "none"
    try:
        gpu_str = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "jax_x64_enabled": bool(jax.config.jax_enable_x64),
        "default_dtype": str(jnp.zeros(1).dtype),
        "gpu": gpu_str,
        "cpu_count": os.cpu_count(),
    }


def _compute_cost_counters(
    kernel_name: str, step_t: int, n_particles: int, c_vg: float
) -> Dict[str, float]:
    fwd_u, vg_u = KERNEL_COST_PER_PARTICLE_STEP[kernel_name]
    fwd_total = float(step_t) * float(n_particles) * float(fwd_u)
    vg_total = float(step_t) * float(n_particles) * float(vg_u)
    return {
        "step_t": int(step_t),
        "fwd_evals": fwd_total,
        "vg_evals": vg_total,
        "nominal_fwd_equiv_evals": fwd_total + 2.0 * vg_total,
        "empirical_fwd_equiv_evals": fwd_total + float(c_vg) * vg_total,
    }


def _load_c_vg(results_dir: Path) -> float:
    bp = results_dir / "compute_benchmark.json"
    if bp.exists():
        return float(load_json(bp)["c_vg"])
    return 2.0


def _strip_array_fields(d: Dict[str, Any], array_keys: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    arrs: Dict[str, np.ndarray] = {}
    scalars: Dict[str, Any] = {}
    key_set = set(array_keys)
    for k, v in d.items():
        if k in key_set:
            arrs[k] = np.asarray(v)
        else:
            scalars[k] = v
    return scalars, arrs


# ---------------------------------------------------------------------------
# Reusable Core Runners (Warmstart, Bayes, M3, EFP/MFLD Trajectories, PT4, NRPT)
# ---------------------------------------------------------------------------


def build_warmstart_for_dataset(
    model: SgrAResolveModel,
    ws_dir: Path,
    tag: str,
    full_mb: bool = True,
    force: bool = False,
) -> Tuple[WarmStartBundle, Dict[str, Any]]:
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws_npz = ws_dir / f"warmstart_{tag}.npz"
    ws_meta_json = ws_dir / f"warmstart_{tag}_meta.json"

    if not force and ws_npz.exists() and ws_meta_json.exists():
        bundle = build_or_load_warmstart(
            model=model,
            cache_path=ws_npz,
            allow_archive_reuse=False,
            enforce_step_assertions=False,
        )
        return bundle, load_json(ws_meta_json)

    print(f"\n[Warm-Start] Building fresh warm-start for '{tag}' (n_train={model.n_train}, lam={model.lam:.2f})...", flush=True)
    xi_map1, map1_chi2, map1_chi2_amp, map1_chi2_cp = find_static_map(model, beta_bayes=1.0)
    print(
        f"  [Static MAP beta=1.0] red_chi2={map1_chi2:.4f} (amp={map1_chi2_amp:.4f}, cp={map1_chi2_cp:.4f})",
        flush=True,
    )

    if full_mb:
        mb_c, mb_w, mb_r, mb_m = 8, 1500, 4500, 20
    else:
        mb_c, mb_w, mb_r, mb_m = 4, 800, 2000, 16

    bundle = build_or_load_warmstart(
        model=model,
        cache_path=ws_npz,
        bayes_cache_dir=ws_dir / "warmstart_mb_cache",
        allow_archive_reuse=False,
        enforce_step_assertions=False,
        mb_c_per_cohort=mb_c,
        mb_n_warmup=mb_w,
        mb_n_retained=mb_r,
        mb_m_rep=mb_m,
        force_recompute=force,
    )
    meta = {
        "tag": tag,
        "n_train": int(model.n_train),
        "n_test": int(model.n_test),
        "n_amp_train": int(model.n_amp_train),
        "n_cp_train": int(model.n_cp_train),
        "n_amp_test": int(model.n_amp_test),
        "n_cp_test": int(model.n_cp_test),
        "lam": float(model.lam),
        "beta_match": float(bundle.beta_match),
        "unit_flux": bool(model.unit_flux),
        "static_map_red_chi2": float(map1_chi2),
        "static_map_red_chi2_amp": float(map1_chi2_amp),
        "static_map_red_chi2_cp": float(map1_chi2_cp),
        "mb_map_red_chi2": float(bundle.map_red_chi2),
        "mb_map_red_chi2_amp": float(bundle.map_red_chi2_amp),
        "mb_map_red_chi2_cp": float(bundle.map_red_chi2_cp),
        "min_s_mb": float(np.min(bundle.s_mb_pool)),
        "min_s0": float(np.min(bundle.s0_pool)),
        "median_s0": float(np.median(bundle.s0_pool)),
        "min_s0_minus_ell_max": float(bundle.min_s0_minus_ell_max),
        "n_floored_s0": int(bundle.n_floored_s0),
        "eps_phmc": float(bundle.eps_phmc),
        "eps_pmala": float(bundle.eps_pmala),
        "beta_pcn": float(bundle.beta_pcn),
        "cal_accept_phmc": float(bundle.cal_accept_phmc),
        "cal_accept_pmala": float(bundle.cal_accept_pmala),
        "cal_accept_pcn": float(bundle.cal_accept_pcn),
        "elapsed_sec": float(bundle.elapsed_sec),
    }
    save_json(ws_meta_json, meta)
    print(
        f"  [Warm-Start Done] '{tag}' | min_s0={meta['min_s0']:.3f} (min_s0-ell_max={meta['min_s0_minus_ell_max']:.3f}) | "
        f"eps_pHMC={bundle.eps_phmc:.5f} eps_pMALA={bundle.eps_pmala:.5f} beta_pCN={bundle.beta_pcn:.5f} ({bundle.elapsed_sec:.1f}s)",
        flush=True,
    )
    return bundle, meta


def run_bayes_baseline(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    out_dir: Path,
    method_id: str,
    lambda_bayes: float,
    seed: int,
    c_per_cohort: int = 4,
    n_warmup: int = 1000,
    n_retained: int = 2500,
    m_rep: int = 16,
    compute_sky_diag: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run static Bayesian baseline (M1, M1-temp, M3-fixed) with full predictive metrics."""
    sdir = out_dir / method_id / f"seed_{seed}"
    sum_json = sdir / "summary.json"
    draws_npz = sdir / "draws.npz"
    if not force and sum_json.exists() and draws_npz.exists():
        return load_json(sum_json)

    ev_seed = 80_000 + 1_000 * int(seed) + (sum((i + 1) * ord(c) for i, c in enumerate(method_id)) % 900)
    print(f"  [Bayes] Running {method_id} seed={seed} (C={2 * c_per_cohort}, {n_warmup}+{n_retained})...", flush=True)
    res = sample_bayesian_reference_nrpt(
        model=model,
        lambda_bayes=float(lambda_bayes),
        bundle=bundle,
        eval_seed=ev_seed,
        c_per_cohort=c_per_cohort,
        n_warmup=n_warmup,
        n_retained=n_retained,
        m_rep=m_rep,
        n_thin_thetas=2000,
    )
    theta_draws = res["thinned_theta_draws"]
    pred = compute_full_predictive_metrics(model, theta_draws, seed=ev_seed + 101)

    # Posterior draw train reduced chi2 (mean over 256 draws)
    sub_idx = np.linspace(0, theta_draws.shape[0] - 1, min(256, theta_draws.shape[0]), dtype=np.int64)
    chi2_rows = np.array([model.train_chi2_single(jnp.asarray(theta_draws[i])) for i in sub_idx])

    save_arrs: Dict[str, Any] = {
        "theta_draws": theta_draws,
        "sky_draws": res["sky_draws"],
        "pit_amp": pred["pit_amp"],
    }
    sky_scalars: Dict[str, Any] = {}
    if compute_sky_diag:
        sky_d = compute_aligned_sky_diagnostics(model, theta_draws)
        save_arrs["mean_img_raw"] = sky_d["mean_img_raw"]
        save_arrs["mean_img_aligned"] = sky_d["mean_img_aligned"]
        save_arrs["d_ring_per_draw"] = sky_d["d_ring_per_draw"]
        sky_scalars = {
            k: v
            for k, v in sky_d.items()
            if k not in ("mean_img_raw", "mean_img_aligned", "d_ring_per_draw")
        }

    pred_scalars, _ = _strip_array_fields(pred, ["pit_amp"])
    summary = {
        "method_id": method_id,
        "seed": int(seed),
        "lambda_bayes": float(lambda_bayes),
        "train_nll": float(res["train_nll"]),
        "kl_to_prior": float(res["kl_to_prior"]),
        "primal_obj": float(res["primal_obj"]),
        "log_z_bar": float(res["log_z_bar"]),
        "train_draw_red_chi2_mean": float(np.mean(chi2_rows[:, 0])),
        "train_draw_red_chi2_amp": float(np.mean(chi2_rows[:, 1])),
        "train_draw_red_chi2_cp": float(np.mean(chi2_rows[:, 2])),
        "rhat_psi": float(res["rhat_psi"]),
        "ess_psi": float(res["ess_psi"]),
        "min_swap_accept": float(res["min_swap_accept"]),
        "round_trips_total": int(res["round_trips_total"]),
        "n_chains": int(res["n_chains"]),
        "elapsed_sec": float(res["elapsed_sec"]),
        **pred_scalars,
        **sky_scalars,
    }
    _save_npz_atomic(draws_npz, **save_arrs)
    save_json(sum_json, summary)
    print(
        f"    [Bayes Done] {method_id} s={seed} | teNLL={summary['test_nll']:.4f} "
        f"(amp={summary['test_nll_amp']:.4f}, cp={summary['test_nll_cp']:.4f}) | "
        f"CRPS={summary['test_amp_crps']:.5f} | HDR90={summary['hdr90_cov_comb']:.3f} | "
        f"chi2_tr={summary['train_draw_red_chi2_mean']:.2f} | Rhat={summary['rhat_psi']:.4f} "
        f"ESS={summary['ess_psi']:.0f} ({summary['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return summary


def run_m3_varfitted(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    out_dir: Path,
    seed: int,
    n_ladders: int = 8,
    m_rep: int = 16,
    n_warmup: int = 1000,
    n_retained: int = 2500,
    compute_sky_diag: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run M3 (Bayes-VarFitted) joint (theta, phi) NRPT sampler with full heteroscedastic metrics."""
    sdir = out_dir / "M3" / f"seed_{seed}"
    sum_json = sdir / "summary.json"
    draws_npz = sdir / "draws.npz"
    if not force and sum_json.exists() and draws_npz.exists():
        return load_json(sum_json)

    ev_seed = 90_000 + 1_000 * int(seed)
    print(f"  [M3] Running Bayes-VarFitted seed={seed} (C={n_ladders}, M={m_rep}, {n_warmup}+{n_retained})...", flush=True)
    res = sample_m3_bayes_varfitted_nrpt(
        model=model,
        bundle=bundle,
        n_ladders=n_ladders,
        m_rep=m_rep,
        n_warmup=n_warmup,
        n_retained=n_retained,
        n_thin_draws=2000,
        eval_seed=ev_seed,
    )
    theta_draws = res["theta_draws"]
    zphi_draws = res["zphi_draws"]
    phi_draws = res["phi_draws"]
    pred = compute_full_predictive_metrics(model, theta_draws, zphi_draws=zphi_draws, seed=ev_seed + 101)

    save_arrs: Dict[str, Any] = {
        "theta_draws": theta_draws,
        "zphi_draws": zphi_draws,
        "phi_draws": phi_draws,
        "pit_amp": pred["pit_amp"],
    }
    sky_scalars: Dict[str, Any] = {}
    if compute_sky_diag:
        sky_d = compute_aligned_sky_diagnostics(model, theta_draws)
        save_arrs["mean_img_raw"] = sky_d["mean_img_raw"]
        save_arrs["mean_img_aligned"] = sky_d["mean_img_aligned"]
        save_arrs["d_ring_per_draw"] = sky_d["d_ring_per_draw"]
        sky_scalars = {
            k: v
            for k, v in sky_d.items()
            if k not in ("mean_img_raw", "mean_img_aligned", "d_ring_per_draw")
        }

    pred_scalars, _ = _strip_array_fields(pred, ["pit_amp"])
    summary = {
        "method_id": "M3",
        "seed": int(seed),
        "phi_summary": res["phi_summary"],
        "rhat_psi": float(res["rhat_psi"]),
        "ess_psi": float(res["ess_psi"]),
        "min_swap_accept": float(res["min_swap_accept"]),
        "mean_hmc_accept_xi": float(res["mean_hmc_accept_xi"]),
        "mean_hmc_accept_phi": float(res["mean_hmc_accept_phi"]),
        "round_trips_total": int(res["round_trips_total"]),
        "log_z_bar": float(res["log_z_bar"]),
        "n_chains": int(res["n_chains"]),
        "elapsed_sec": float(res["elapsed_sec"]),
        **pred_scalars,
        **sky_scalars,
    }
    _save_npz_atomic(draws_npz, **save_arrs)
    save_json(sum_json, summary)
    ps = res["phi_summary"]
    print(
        f"    [M3 Done] s={seed} | teNLL={summary['test_nll']:.4f} "
        f"(amp={summary['test_nll_amp']:.4f}, cp={summary['test_nll_cp']:.4f}) | "
        f"CRPS={summary['test_amp_crps']:.5f} | HDR90={summary['hdr90_cov_comb']:.3f} | "
        f"a4={ps['a4']['mean']:.4f}+/-{ps['a4']['sd']:.4f} (Rhat={ps['a4']['rhat']:.3f}, ESS={ps['a4']['ess']:.0f}) "
        f"b={ps['b']['mean']:.2f} u0={ps['u0']['mean']:.2f} c={ps['c']['mean']:.2f} ({summary['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return summary


def resolve_v2_method_spec(
    method_id: str, bundle: WarmStartBundle
) -> Tuple[str, float, float, float, float]:
    """Map method_id -> (kernel_name, step_param, gain_a, gain_b, const_alpha)."""
    if method_id == "M2-pCN":
        return ("efp_pcn", bundle.beta_pcn, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id in ("M2-SGHMC", "EFP-SGHMC-c256"):
        return ("efp_sghmc", 0.5 * bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id in ("M2-pHMC", "EFP-pHMC-r1"):
        return ("efp_phmc", bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "M2-Restart":
        return ("restarted_efp_phmc", bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id.startswith("MFLD-m"):
        mult = float(method_id.split("-m", 1)[1])
        return ("mfld", mult * bundle.eps_pmala, 0.0, 1.0, 1.0)
    raise ValueError(f"Unknown method_id: {method_id}")


def run_efp_trajectory(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    out_dir: Path,
    method_id: str,
    seed: int,
    max_steps: int = TRAJ_HORIZON,
    n_particles: int = N_PARTICLES,
    c_vg: float = 2.0,
    chunk_steps: int = 10_000,
    subblock_steps: int = SUBBLOCK_STEPS,
    save_all_block_thetas: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run persistent-particle EFP/MFLD/Restart trajectory with graceful divergence handling
    and complete online diagnostics + compute counters (§0.2, §7.3, §7.4).
    """
    rdir = out_dir / method_id / f"seed_{seed}"
    meta_path = rdir / "run_meta.json"
    trace_path = rdir / "online_trace.npz"
    ckpt_dir = rdir / "checkpoints"

    if not force and meta_path.exists() and trace_path.exists():
        prev = load_json(meta_path)
        if prev.get("diverged", False) or int(prev.get("final_step_t", 0)) >= max_steps:
            return prev

    kernel_name, step_param, gain_a, gain_b, const_alpha = resolve_v2_method_spec(method_id, bundle)
    theta_0, ell_0, s_0 = extract_seed_slice(bundle, model, seed=seed, N=n_particles)
    precond = make_block_precond(bundle)
    st = init_efp_state(theta_0, ell_0, s_0, seed=seed)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _save_npz_atomic(
        ckpt_dir / "ckpt_t000000.npz",
        step_t=np.int64(0),
        s=np.asarray(s_0, dtype=np.float64),
        theta=np.asarray(theta_0, dtype=np.float64),
        wall_sec=np.float64(0.0),
    )

    n_blocks = chunk_steps // subblock_steps
    assert chunk_steps % subblock_steps == 0
    assert max_steps % chunk_steps == 0
    n_chunks = max_steps // chunk_steps
    tail_start_excl = max_steps // 2
    tail_end_incl = max_steps

    # Keep c_batch <= n_train (e.g. 256)
    c_batch = min(256, int(model.n_train))
    runner = get_compiled_chunk_runner(
        model=model,
        method=kernel_name,
        n_particles=n_particles,
        n_blocks=n_blocks,
        subblock_steps=subblock_steps,
        c_batch=c_batch,
        save_block_thetas=save_all_block_thetas,
    )

    method_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(method_id)) % 100_000
    base_key = jax.random.PRNGKey(2_000_000 + 10_000 * int(seed) + method_hash)

    step_traces, acc_traces, rel_traces, feat_traces = [], [], [], []
    logr_traces, breg_traces, smin_traces, smed_traces, smax_traces = [], [], [], [], []
    trn_traces, ten_traces, s_traces = [], [], []
    wall_at_block: List[np.ndarray] = []
    chunk_walls: List[float] = []
    ckpt_walls: Dict[str, float] = {"0": 0.0}

    diverged = False
    failure_reason: Optional[str] = None
    last_finite_step = 0
    last_finite_s = np.asarray(s_0, dtype=np.float64)
    last_finite_theta = np.asarray(theta_0, dtype=np.float64)
    cum_wall = 0.0

    for chunk_idx in range(n_chunks):
        c_end = (chunk_idx + 1) * chunk_steps
        t_c0 = time.perf_counter()
        st_next, diags = runner(
            st,
            theta_0,
            precond,
            jnp.float64(step_param),
            jnp.float64(gain_a),
            jnp.float64(gain_b),
            jnp.float64(const_alpha),
            base_key,
            jnp.int64(tail_start_excl),
            jnp.int64(tail_end_incl),
        )
        jax.block_until_ready(st_next.s)
        chunk_sec = time.perf_counter() - t_c0
        chunk_walls.append(chunk_sec)

        steps_np = np.asarray(diags["step_t"], dtype=np.int64)
        acc_np = np.asarray(diags["mean_accept"], dtype=np.float64)
        rel_np = np.asarray(diags["online_rel_res"], dtype=np.float64)
        feat_np = np.asarray(diags["online_feat_res"], dtype=np.float64)
        logr_np = np.asarray(diags["online_log_ratio_res"], dtype=np.float64)
        breg_np = np.asarray(diags["online_bregman_res"], dtype=np.float64)
        smin_np = np.asarray(diags["s_min"], dtype=np.float64)
        smed_np = np.asarray(diags["s_median"], dtype=np.float64)
        smax_np = np.asarray(diags["s_max"], dtype=np.float64)
        trn_np = np.asarray(diags["online_bank_train_nll"], dtype=np.float64)
        ten_np = np.asarray(diags["online_bank_test_nll"], dtype=np.float64)
        s_snap_np = np.asarray(diags["s_snapshot"], dtype=np.float64)

        blk_walls = cum_wall + chunk_sec * np.linspace(1.0 / n_blocks, 1.0, n_blocks)
        cum_wall += chunk_sec

        step_traces.append(steps_np)
        acc_traces.append(acc_np)
        rel_traces.append(rel_np)
        feat_traces.append(feat_np)
        logr_traces.append(logr_np)
        breg_traces.append(breg_np)
        smin_traces.append(smin_np)
        smed_traces.append(smed_np)
        smax_traces.append(smax_np)
        trn_traces.append(trn_np)
        ten_traces.append(ten_np)
        s_traces.append(s_snap_np)
        wall_at_block.append(blk_walls)

        s_end_np = np.asarray(st_next.s, dtype=np.float64)
        th_end_np = np.asarray(st_next.theta, dtype=np.float64)
        is_finite_end = (
            bool(np.all(np.isfinite(s_end_np)))
            and bool(np.all(np.isfinite(th_end_np)))
            and float(np.min(s_end_np)) > -400.0
        )

        if not is_finite_end:
            diverged = True
            if not np.all(np.isfinite(s_end_np)):
                failure_reason = "non_finite_s"
            elif not np.all(np.isfinite(th_end_np)):
                failure_reason = "non_finite_theta"
            else:
                failure_reason = f"s_underflow_min={float(np.min(s_end_np)):.2f}"

            # Check last finite block inside this chunk if block thetas were saved
            good_blocks = np.all(np.isfinite(s_snap_np), axis=1) & (np.min(s_snap_np, axis=1) > -400.0)
            if save_all_block_thetas and np.any(good_blocks):
                idx_good = int(np.where(good_blocks)[0][-1])
                th_snap_np = np.asarray(diags["theta_snapshot"], dtype=np.float64)
                if np.all(np.isfinite(th_snap_np[idx_good])):
                    last_finite_step = int(steps_np[idx_good])
                    last_finite_s = s_snap_np[idx_good].copy()
                    last_finite_theta = th_snap_np[idx_good].copy()
                    _save_npz_atomic(
                        ckpt_dir / f"ckpt_last_finite_t{last_finite_step:06d}.npz",
                        step_t=np.int64(last_finite_step),
                        s=last_finite_s,
                        theta=last_finite_theta,
                        wall_sec=np.float64(blk_walls[idx_good]),
                    )
            print(
                f"  [!] {method_id} s={seed} diverged in chunk ending t={c_end} "
                f"(reason={failure_reason}, last_finite_t={last_finite_step})",
                flush=True,
            )
            break

        st = st_next
        last_finite_step = c_end
        last_finite_s = s_end_np
        last_finite_theta = th_end_np
        ckpt_walls[str(c_end)] = float(cum_wall)

        payload: Dict[str, Any] = {
            "step_t": np.int64(c_end),
            "s": s_end_np,
            "theta": th_end_np,
            "wall_sec": np.float64(cum_wall),
        }
        if c_end == tail_end_incl and int(st.z_acc_count) > 0:
            payload["s_bar_tail"] = extract_s_bar_tail(st)
        _save_npz_atomic(ckpt_dir / f"ckpt_t{c_end:06d}.npz", **payload)

    all_steps = np.concatenate(step_traces, axis=0)
    all_acc = np.concatenate(acc_traces, axis=0)
    all_rel = np.concatenate(rel_traces, axis=0)
    all_feat = np.concatenate(feat_traces, axis=0)
    all_logr = np.concatenate(logr_traces, axis=0)
    all_breg = np.concatenate(breg_traces, axis=0)
    all_smin = np.concatenate(smin_traces, axis=0)
    all_smed = np.concatenate(smed_traces, axis=0)
    all_smax = np.concatenate(smax_traces, axis=0)
    all_trn = np.concatenate(trn_traces, axis=0)
    all_ten = np.concatenate(ten_traces, axis=0)
    all_s = np.concatenate(s_traces, axis=0)
    all_wall = np.concatenate(wall_at_block, axis=0)

    rdir.mkdir(parents=True, exist_ok=True)
    _save_npz_atomic(
        trace_path,
        step_t=all_steps,
        mean_accept=all_acc,
        online_rel_res=all_rel,
        online_feat_res=all_feat,
        online_log_ratio_res=all_logr,
        online_bregman_res=all_breg,
        s_min=all_smin,
        s_median=all_smed,
        s_max=all_smax,
        online_bank_train_nll=all_trn,
        online_bank_test_nll=all_ten,
        s_snapshot=all_s,
        wall_sec=all_wall,
        chunk_wall_sec=np.asarray(chunk_walls, dtype=np.float64),
    )

    compute_end = _compute_cost_counters(kernel_name, last_finite_step, n_particles, c_vg)
    meta = {
        "method_id": method_id,
        "kernel_name": kernel_name,
        "n_particles": int(n_particles),
        "seed": int(seed),
        "lam": float(model.lam),
        "step_param": float(step_param),
        "gain_a": float(gain_a),
        "gain_b": float(gain_b),
        "const_alpha": float(const_alpha),
        "final_step_t": int(all_steps[-1]),
        "last_finite_step_t": int(last_finite_step),
        "diverged": bool(diverged),
        "failure_reason": failure_reason,
        "mean_accept_overall": float(np.nanmean(all_acc)),
        "final_online_feat_res": float(all_feat[-1]) if np.isfinite(all_feat[-1]) else "NaN",
        "final_online_bank_train_nll": float(all_trn[-1]) if np.isfinite(all_trn[-1]) else "NaN",
        "final_online_bank_test_nll": float(all_ten[-1]) if np.isfinite(all_ten[-1]) else "NaN",
        "total_wall_sec": float(cum_wall),
        "ckpt_wall_sec": ckpt_walls,
        "compute_end": compute_end,
    }
    save_json(meta_path, meta)
    print(
        f"  [Traj] {method_id:16s} s={seed} | last_fin_t={last_finite_step:6d} | div={diverged} | "
        f"wall={cum_wall:6.1f}s | acc={meta['mean_accept_overall']:.3f} | "
        f"R_bank={all_feat[-1]:.3e} | bank_teNLL={all_ten[-1]:.4f}",
        flush=True,
    )
    return meta


def evaluate_pt4_and_bank(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    run_dir: Path,
    step_t: int,
    seed: int,
    compute_sky_diag: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run lightweight 4-ladder PT at frozen z_T + evaluate persistent bank predictive metrics (§5.2)."""
    ev_dir = run_dir / "pt4_eval"
    sum_json = ev_dir / f"pt4_t{step_t:06d}.json"
    arr_npz = ev_dir / f"pt4_t{step_t:06d}.npz"
    if not force and sum_json.exists() and arr_npz.exists():
        return load_json(sum_json)

    ckpt_path = run_dir / "checkpoints" / f"ckpt_t{step_t:06d}.npz"
    if not ckpt_path.exists():
        return {"skipped": True, "reason": f"missing_ckpt_t{step_t:06d}"}
    d = np.load(ckpt_path, allow_pickle=False)
    s_ckpt = d["s"]
    th_ckpt = d["theta"]
    if not (np.all(np.isfinite(s_ckpt)) and np.all(np.isfinite(th_ckpt))):
        return {"skipped": True, "reason": "non_finite_ckpt"}

    ev_seed = 40_000 + 1_000 * int(seed) + (step_t // 1000) + (sum(ord(c) for c in run_dir.parent.name) % 900)
    pt4 = sample_posterior_pt4(
        model=model,
        bundle=bundle,
        mode="tilt",
        aux_param=s_ckpt,
        bank_theta=th_ckpt,
        n_warmup=500,
        n_retained=1500,
        n_thin_thetas=2000,
        eval_seed=ev_seed,
    )
    pred_pt4 = compute_full_predictive_metrics(model, pt4["thinned_theta_draws"], seed=ev_seed + 17)
    pred_bank = compute_full_predictive_metrics(model, th_ckpt, seed=ev_seed + 31)

    save_arrs: Dict[str, Any] = {
        "theta_draws_pt4": pt4["thinned_theta_draws"],
        "pit_amp_pt4": pred_pt4["pit_amp"],
        "pit_amp_bank": pred_bank["pit_amp"],
    }
    sky_scalars: Dict[str, Any] = {}
    if compute_sky_diag:
        sky_d = compute_aligned_sky_diagnostics(model, pt4["thinned_theta_draws"])
        save_arrs["mean_img_raw"] = sky_d["mean_img_raw"]
        save_arrs["mean_img_aligned"] = sky_d["mean_img_aligned"]
        save_arrs["d_ring_per_draw"] = sky_d["d_ring_per_draw"]
        sky_scalars = {
            k: v
            for k, v in sky_d.items()
            if k not in ("mean_img_raw", "mean_img_aligned", "d_ring_per_draw")
        }

    pt4_scalars, _ = _strip_array_fields(pred_pt4, ["pit_amp"])
    bank_scalars, _ = _strip_array_fields(pred_bank, ["pit_amp"])
    summary = {
        "step_t": int(step_t),
        "seed": int(seed),
        "pt4_rhat_psi": float(pt4["rhat_psi"]),
        "pt4_ess_psi": float(pt4["ess_psi"]),
        "pt4_min_swap_accept": float(pt4["min_swap_accept"]),
        "pt4_round_trips_total": int(pt4["round_trips_total"]),
        "pt4_elapsed_sec": float(pt4["elapsed_sec"]),
        **pt4_scalars,
        "bank_metrics": bank_scalars,
        **sky_scalars,
    }
    _save_npz_atomic(arr_npz, **save_arrs)
    save_json(sum_json, summary)
    print(
        f"    [PT-4] {run_dir.parent.name:14s} s={seed} t={step_t:6d} | "
        f"teNLL={summary['test_nll']:.4f} (bank={bank_scalars['test_nll']:.4f}) | "
        f"amp={summary['test_nll_amp']:.4f} cp={summary['test_nll_cp']:.4f} | "
        f"CRPS={summary['test_amp_crps']:.5f} | HDR90={summary['hdr90_cov_comb']:.3f} "
        f"(Rhat={summary['pt4_rhat_psi']:.3f}, {summary['pt4_elapsed_sec']:.1f}s)",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 0: Audit & Hardware Benchmark
# ---------------------------------------------------------------------------


def stage_audit(force: bool = False) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = RESULTS_DIR / "phase0_audit.json"
    bench_path = RESULTS_DIR / "compute_benchmark.json"

    print("\n=== STAGE: AUDIT (Phase 0 & Compute Benchmark) ===", flush=True)
    ds_leg = preprocess_sgra_097_lo_hops()
    ds_bstd = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    ds_cont = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "contiguous"))
    ds_bhigh = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_high", "interleaved"))
    ds_lm = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_lm_gain", "interleaved"))

    if force or not audit_path.exists():
        az_audit = compute_az_lm_gaussian_audit()
        # Legacy MAP & Original-Bayes chi2_red from archived artifacts (if present)
        legacy_stats: Dict[str, Any] = {}
        leg_ws = REPO_ROOT / "results" / "sgra_resolve_followup" / "warmstart_followup_lam_99.5.npz"
        if leg_ws.exists():
            d_ws = np.load(leg_ws, allow_pickle=False)
            legacy_stats["map_red_chi2"] = float(d_ws["map_red_chi2"])
            legacy_stats["map_red_chi2_amp"] = float(d_ws["map_red_chi2_amp"])
            legacy_stats["map_red_chi2_cp"] = float(d_ws["map_red_chi2_cp"])
        leg_ob = REPO_ROOT / "results" / "sgra_resolve_followup" / "bayes" / "original_bayes_draws.npz"
        if leg_ob.exists():
            m_leg = SgrAResolveModel(ds_leg, lam=0.25 * float(ds_leg.n_train), unit_flux=False)
            sd_leg = np.load(leg_ob)["sky_draws"]
            c_leg = np.array([m_leg.train_chi2_single(jnp.asarray(sd_leg[i])) for i in range(len(sd_leg))])
            legacy_stats["original_bayes_draw_red_chi2"] = float(np.mean(c_leg[:, 0]))
            legacy_stats["original_bayes_draw_red_chi2_amp"] = float(np.mean(c_leg[:, 1]))
            legacy_stats["original_bayes_draw_red_chi2_cp"] = float(np.mean(c_leg[:, 2]))

        def _ds_counts(ds: SgrADataset) -> Dict[str, Any]:
            tr_sc = sorted(set(ds.train_amp_scan.tolist()) | set(ds.train_cp_scan.tolist()))
            te_sc = sorted(set(ds.test_amp_scan.tolist()) | set(ds.test_cp_scan.tolist()))
            out = {
                "F0": float(ds.F0),
                "unit_flux": bool(ds.unit_flux),
                "error_budget": ds.error_budget,
                "split_mode": ds.split_mode,
                "n_train": int(ds.n_train),
                "n_amp_train": int(len(ds.train_amp_obs)),
                "n_cp_train": int(len(ds.train_cp_psi)),
                "n_test": int(ds.n_test),
                "n_amp_test": int(len(ds.test_amp_obs)),
                "n_cp_test": int(len(ds.test_cp_psi)),
                "n_train_scans": len(tr_sc),
                "n_test_scans": len(te_sc),
                "test_scans": te_sc,
                "default_lambda": float(0.25 * ds.n_train),
            }
            if ds.scan_utc_min is not None and ds.scan_utc_max is not None and te_sc:
                out["test_utc_min"] = float(np.min(ds.scan_utc_min[te_sc]))
                out["test_utc_max"] = float(np.max(ds.scan_utc_max[te_sc]))
            return out

        payload = {
            "git_commit": _git_commit(),
            "hardware": _hardware_info(),
            "az_lm_audit": az_audit,
            "legacy_chi2_stats": legacy_stats,
            "datasets": {
                "legacy": _ds_counts(ds_leg),
                "B_std_interleaved": _ds_counts(ds_bstd),
                "B_std_contiguous": _ds_counts(ds_cont),
                "B_high_interleaved": _ds_counts(ds_bhigh),
                "B_lm_gain_interleaved": _ds_counts(ds_lm),
            },
        }
        save_json(audit_path, payload)
    else:
        payload = load_json(audit_path)

    r_raw = payload["az_lm_audit"]["raw_az_lm_ratio"]
    r_sc = payload["az_lm_audit"]["scan_avg_az_lm_ratio"]
    print(
        f"  RAW AZ-LM / 60uas-Gauss (n={r_raw['count']}): mean={r_raw['mean']:.6f}, std={r_raw['std']:.6f}, "
        f"min={r_raw['min']:.6f}, max={r_raw['max']:.6f}",
        flush=True,
    )
    print(
        f"  SCAN AZ-LM / 60uas-Gauss (n={r_sc['count']}): mean={r_sc['mean']:.6f}, std={r_sc['std']:.6f}, "
        f"min={r_sc['min']:.6f}, max={r_sc['max']:.6f}",
        flush=True,
    )

    if force or not bench_path.exists():
        m_bstd = SgrAResolveModel(ds_bstd, lam=0.25 * float(ds_bstd.n_train), unit_flux=True)
        bench = benchmark_fwd_vs_vg(m_bstd, n_particles=N_PARTICLES, n_iters=1000)
        save_json(bench_path, bench)
    else:
        bench = load_json(bench_path)
    print(
        f"  Compute Benchmark (N=64, 1000 iters): fwd={bench['fwd_sec']:.3f}s ({bench['fwd_ms_per_call']:.3f}ms/call), "
        f"vg={bench['vg_sec']:.3f}s ({bench['vg_ms_per_call']:.3f}ms/call), empirical c_vg={bench['c_vg']:.3f}",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 1: End-to-End Smoke Test (T = 200)
# ---------------------------------------------------------------------------


def stage_smoke(force: bool = False) -> Dict[str, Any]:
    smoke_dir = RESULTS_DIR / "smoke"
    done_path = smoke_dir / "smoke_summary.json"
    if not force and done_path.exists():
        print("\n=== STAGE: SMOKE (cached PASS) ===", flush=True)
        return load_json(done_path)

    print("\n=== STAGE: SMOKE (End-to-End T=200 Verification) ===", flush=True)
    t0 = time.perf_counter()
    ds = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    model = SgrAResolveModel(ds, lam=0.25 * float(ds.n_train), unit_flux=True)

    # Verify |V(0,0)| == 1.0
    xi_chk = jax.random.normal(jax.random.PRNGKey(1), (16, model.k), dtype=jnp.float64)
    v00_err = float(jnp.max(jnp.abs(model.zero_baseline_visibility_batch(xi_chk) - 1.0)))
    assert v00_err < 1e-14, f"|V(0,0) - 1| = {v00_err}"

    # Tiny warm-start
    ws = build_or_load_warmstart(
        model=model,
        cache_path=smoke_dir / "ws_smoke.npz",
        allow_archive_reuse=False,
        enforce_step_assertions=False,
        m_ref_draws=4_000,
        mb_c_per_cohort=2,
        mb_n_warmup=100,
        mb_n_retained=100,
        mb_m_rep=6,
        force_recompute=True,
    )
    # Run T=200 across M2-pCN, M2-SGHMC, M2-pHMC, MFLD-m0.5, M2-Restart
    smoke_runs: Dict[str, Any] = {}
    for mid in ("M2-pCN", "M2-SGHMC", "M2-pHMC", "MFLD-m0.5", "M2-Restart"):
        meta = run_efp_trajectory(
            model, ws, smoke_dir, mid, seed=0, max_steps=200, n_particles=16,
            chunk_steps=200, subblock_steps=50, save_all_block_thetas=True, force=True,
        )
        smoke_runs[mid] = meta

    # Tiny M1, M3-fixed, M3
    m1_res = run_bayes_baseline(
        model, ws, smoke_dir, "M1", float(model.n_train), seed=0,
        c_per_cohort=2, n_warmup=100, n_retained=100, m_rep=6, compute_sky_diag=True, force=True,
    )
    ds_m3f = make_dataset_with_fixed_var_floor(ds, **M3_FIXED_PHI)
    model_m3f = SgrAResolveModel(ds_m3f, lam=0.25 * float(ds_m3f.n_train), unit_flux=True)
    m3f_res = run_bayes_baseline(
        model_m3f, ws, smoke_dir, "M3-fixed", float(model_m3f.n_train), seed=0,
        c_per_cohort=2, n_warmup=100, n_retained=100, m_rep=6, force=True,
    )
    m3_res = run_m3_varfitted(
        model, ws, smoke_dir, seed=0, n_ladders=4, m_rep=6, n_warmup=100, n_retained=100,
        compute_sky_diag=True, force=True,
    )
    # Tiny PT-4 on M2-pCN
    pt4_res = evaluate_pt4_and_bank(
        model, ws, smoke_dir / "M2-pCN" / "seed_0", step_t=200, seed=0, compute_sky_diag=True, force=True
    )
    # Synthetic generators
    th4, meta4 = construct_four_mixture_skies(model, min_sep_med=3.0)
    _, ms0 = build_synthetic_s0(ds, model, ws.xi_map, seed=4200)
    _, ms1a = build_synthetic_s1a(ds, model, th4, seed=4201)
    _, ms1b = build_synthetic_s1b(ds, model, th4, seed=4202)

    elapsed = time.perf_counter() - t0
    out = {
        "passed": True,
        "v00_max_abs_err": v00_err,
        "m1_test_nll": m1_res["test_nll"],
        "m3_fixed_test_nll": m3f_res["test_nll"],
        "m3_test_nll": m3_res["test_nll"],
        "m2_pcn_pt4_test_nll": pt4_res["test_nll"],
        "synth_sep_med_train": meta4["sep_med_train"],
        "synth_sep_med_test": meta4["sep_med_test"],
        "oracle_s0": ms0["oracle_test_nll"],
        "oracle_s1a": ms1a["oracle_test_nll"],
        "oracle_s1b": ms1b["oracle_test_nll"],
        "elapsed_sec": elapsed,
    }
    save_json(done_path, out)
    print(f"=== SMOKE PASSED in {elapsed:.1f}s (|V(0,0)-1|={v00_err:.2e}, sep_med={meta4['sep_med_train']:.2f}) ===", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 2: Core Split-Interleaved (B_std) Fits
# ---------------------------------------------------------------------------


def _tune_mfld_on_cleaned(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    core_dir: Path,
    c_vg: float,
    force: bool = False,
) -> Dict[str, Any]:
    """Tune MFLD step-size multiplier over {0.2, 0.5, 1.0, 1.5} on Seed 0 (T=20k) using
    lightweight 4-ladder PT (ZERO extra NRPT-32 gap runs!) (§4, §7).
    """
    tune_dir = core_dir / "mfld_tuning"
    sel_path = tune_dir / "mfld_selection.json"
    if not force and sel_path.exists():
        return load_json(sel_path)

    print("\n  [MFLD Tuning] Evaluating MFLD step-size grid m in {0.2, 0.5, 1.0, 1.5} (Seed 0, T=20k, PT-4 only)...", flush=True)
    candidates = ("MFLD-m0.2", "MFLD-m0.5", "MFLD-m1.0", "MFLD-m1.5")
    results: Dict[str, Any] = {}
    best_id: Optional[str] = None
    best_score = float("inf")

    for mid in candidates:
        meta = run_efp_trajectory(
            model=model,
            bundle=bundle,
            out_dir=tune_dir,
            method_id=mid,
            seed=0,
            max_steps=20_000,
            n_particles=N_PARTICLES,
            c_vg=c_vg,
            force=force,
        )
        entry: Dict[str, Any] = {"meta": meta}
        if not meta["diverged"]:
            pt4 = evaluate_pt4_and_bank(
                model, bundle, tune_dir / mid / "seed_0", step_t=20_000, seed=0, force=force
            )
            entry["pt4"] = pt4
            # Estimate plugin gap & train NLL directly on already-drawn PT-4 samples (zero extra MCMC!)
            ckpt = np.load(tune_dir / mid / "seed_0" / "checkpoints" / "ckpt_t020000.npz")
            pt4_arrs = np.load(tune_dir / mid / "seed_0" / "pt4_eval" / "pt4_t020000.npz")
            th_pt4 = pt4_arrs["theta_draws_pt4"]
            ell_chunks = [
                np.asarray(model.ell_train_batch(jnp.asarray(th_pt4[i0 : i0 + 512], dtype=jnp.float64)))
                for i0 in range(0, th_pt4.shape[0], 512)
            ]
            ell_all = np.concatenate(ell_chunks, axis=0)
            from scipy.special import logsumexp as _lse

            log_mu_pt4 = _lse(ell_all, axis=0) - math.log(float(ell_all.shape[0]))
            s_vec = ckpt["s"]
            diff = np.clip(log_mu_pt4 - s_vec, -500.0, 100.0)
            gap_pt4_plugin = float(np.mean(np.expm1(diff) - diff))
            tr_nll_pt4 = float(-np.mean(log_mu_pt4))
            entry["gap_pt4_plugin_20k"] = gap_pt4_plugin
            entry["train_nll_pt4_20k"] = tr_nll_pt4
            # Select strictly on training-set PrO fit (lower train NLL + plugin gap)
            score = tr_nll_pt4 + gap_pt4_plugin
            entry["tune_score"] = score
            print(
                f"    [MFLD Grid] {mid:10s} | gap_pt4_plug(20k)={gap_pt4_plugin:.4f} | "
                f"trNLL_pt4={tr_nll_pt4:.4f} | teNLL_pt4={pt4['test_nll']:.4f}",
                flush=True,
            )
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_id = mid
        results[mid] = entry

    if best_id is None:
        best_id = "MFLD-m0.5"
    payload = {"selected_method_id": best_id, "best_tune_score_20k": best_score, "grid": results}
    save_json(sel_path, payload)
    print(f"  [MFLD Tuning] Selected {best_id} (tune_score_20k={best_score:.4f})", flush=True)
    return payload


def stage_core(force: bool = False) -> Dict[str, Any]:
    print("\n=== STAGE: CORE (Split-Interleaved, B_std, 3 Seeds) ===", flush=True)
    core_dir = RESULTS_DIR / "core_interleaved"
    core_dir.mkdir(parents=True, exist_ok=True)
    c_vg = _load_c_vg(RESULTS_DIR)

    ds = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    model = SgrAResolveModel(ds, lam=0.25 * float(ds.n_train), unit_flux=True)
    ds_m3f = make_dataset_with_fixed_var_floor(ds, **M3_FIXED_PHI)
    model_m3f = SgrAResolveModel(ds_m3f, lam=0.25 * float(ds_m3f.n_train), unit_flux=True)

    # 1. Fresh Warm-Start
    bundle, ws_meta = build_warmstart_for_dataset(
        model, core_dir / "warmstart", tag="bstd_interleaved", full_mb=True, force=force
    )

    # 2. Tune MFLD on cleaned objective
    mfld_tune = _tune_mfld_on_cleaned(model, bundle, core_dir, c_vg=c_vg, force=force)
    mfld_winner = str(mfld_tune["selected_method_id"])

    # 3. Bayesian Baselines across 3 seeds: M1, M1-temp, M3-fixed, M3
    for seed in SEEDS_CORE:
        run_bayes_baseline(
            model, bundle, core_dir, "M1", float(model.n_train), seed=seed,
            c_per_cohort=4, n_warmup=1000, n_retained=2500, m_rep=16,
            compute_sky_diag=True, force=force,
        )
        run_bayes_baseline(
            model, bundle, core_dir, "M1-temp", float(model.lam), seed=seed,
            c_per_cohort=4, n_warmup=1000, n_retained=2500, m_rep=16,
            compute_sky_diag=(seed == 0), force=force,
        )
        run_bayes_baseline(
            model_m3f, bundle, core_dir, "M3-fixed", float(model_m3f.n_train), seed=seed,
            c_per_cohort=4, n_warmup=1000, n_retained=2500, m_rep=16,
            compute_sky_diag=(seed == 0), force=force,
        )
        run_m3_varfitted(
            model, bundle, core_dir, seed=seed,
            n_ladders=8, m_rep=16, n_warmup=1000, n_retained=2500,
            compute_sky_diag=True, force=force,
        )

    # 4. EFP & MFLD Trajectories (N=64, T=100,000) across 3 seeds:
    #    M2-pCN (grad-free), M2-SGHMC (best grad-based EFP), and tuned M2-MFLD (§4 & §7.2)
    for mid in ("M2-pCN", "M2-SGHMC", mfld_winner):
        for seed in SEEDS_CORE:
            meta = run_efp_trajectory(
                model=model,
                bundle=bundle,
                out_dir=core_dir,
                method_id=mid,
                seed=seed,
                max_steps=TRAJ_HORIZON,
                n_particles=N_PARTICLES,
                c_vg=c_vg,
                force=force,
            )
            if not meta["diverged"]:
                evaluate_pt4_and_bank(
                    model=model,
                    bundle=bundle,
                    run_dir=core_dir / mid / f"seed_{seed}",
                    step_t=TRAJ_HORIZON,
                    seed=seed,
                    compute_sky_diag=(mid == "M2-pCN"),
                    force=force,
                )

    # 5. Restarted-EFP Ablation (Seed 0, saving block thetas so last finite state is preserved)
    restart_meta = run_efp_trajectory(
        model=model,
        bundle=bundle,
        out_dir=core_dir,
        method_id="M2-Restart",
        seed=0,
        max_steps=TRAJ_HORIZON,
        n_particles=N_PARTICLES,
        c_vg=c_vg,
        save_all_block_thetas=True,
        force=force,
    )
    if not restart_meta["diverged"]:
        evaluate_pt4_and_bank(
            model, bundle, core_dir / "M2-Restart" / "seed_0", step_t=TRAJ_HORIZON, seed=0, force=force
        )

    manifest = {
        "warmstart": ws_meta,
        "mfld_winner": mfld_winner,
        "m2_grad_methods": ["M2-SGHMC"],
        "restart_meta": restart_meta,
    }
    save_json(core_dir / "core_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Stage 3: Phase 5 Bounded NRPT Duality-Gap Schedule & Budget Pilot
# ---------------------------------------------------------------------------


def _save_nrpt_eval(
    eval_dir: Path,
    fname_stem: str,
    nrpt_res: Dict[str, Any],
    model: SgrAResolveModel,
    compute_pred_and_sky: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    arr_keys = ["betas", "eps_frozen", "thinned_theta_draws", "sky_draws"]
    scalars, arrs = _strip_array_fields(nrpt_res, arr_keys)

    if compute_pred_and_sky:
        th_draws = nrpt_res["thinned_theta_draws"]
        pred = compute_full_predictive_metrics(model, th_draws, seed=60_000 + seed)
        pred_s, pred_a = _strip_array_fields(pred, ["pit_amp"])
        scalars["nrpt_predictive_metrics"] = pred_s
        arrs["pit_amp_nrpt"] = pred_a["pit_amp"]

        sky_d = compute_aligned_sky_diagnostics(model, th_draws)
        sky_s, sky_a = _strip_array_fields(
            sky_d, ["mean_img_raw", "mean_img_aligned", "d_ring_per_draw"]
        )
        scalars["nrpt_sky_diagnostics"] = sky_s
        arrs.update(sky_a)

    _save_npz_atomic(eval_dir / f"{fname_stem}.npz", **arrs)
    save_json(eval_dir / f"{fname_stem}.json", scalars)
    return scalars


def stage_nrpt(force: bool = False) -> Dict[str, Any]:
    print("\n=== STAGE: NRPT (Phase 5 Bounded Duality-Gap Audits) ===", flush=True)
    core_dir = RESULTS_DIR / "core_interleaved"
    nrpt_dir = core_dir / "nrpt_audits"
    nrpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(core_dir / "core_manifest.json")
    mfld_winner = str(manifest["mfld_winner"])

    ds = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    model = SgrAResolveModel(ds, lam=0.25 * float(ds.n_train), unit_flux=True)
    bundle, _ = build_warmstart_for_dataset(
        model, core_dir / "warmstart", tag="bstd_interleaved", full_mb=True, force=False
    )

    # 1. Shared initialization z_0 (t = 0, 1 point, Full)
    t0_json = nrpt_dir / "shared_t0_full.json"
    if not force and t0_json.exists():
        t0_summary = load_json(t0_json)
    else:
        print("  [NRPT 1/5] Shared initialization z_0 (Full NRPT-32)...", flush=True)
        th0, _, s0 = extract_seed_slice(bundle, model, seed=0, N=N_PARTICLES)
        res_t0 = evaluate_checkpoint_nrpt_budget(
            model, bundle, np.asarray(s0), np.asarray(th0), budget="full_t0", eval_seed=70_000
        )
        t0_summary = _save_nrpt_eval(nrpt_dir, "shared_t0_full", res_t0, model, compute_pred_and_sky=True, seed=0)
    print(
        f"    [z_0 Full] G_deb={t0_summary['gap_debiased']:.4f} +/- {t0_summary['gap_se']:.4f} "
        f"| J_PrO={t0_summary['primal_obj']:.2f} ({t0_summary['elapsed_sec']:.1f}s)",
        flush=True,
    )

    # 2. Reduced-Budget Pilot on Seed 0 M2-pCN z_100k (Full vs. Half vs. Quarter)
    pilot_path = nrpt_dir / "nrpt_budget_pilot.json"
    ckpt_pcn_s0 = np.load(core_dir / "M2-pCN" / "seed_0" / "checkpoints" / "ckpt_t100000.npz")
    s_pcn0, th_pcn0 = ckpt_pcn_s0["s"], ckpt_pcn_s0["theta"]

    pilot_results: Dict[str, Any] = {}
    for b_name, ev_s in (("full", 71_000), ("half", 71_100), ("quarter", 71_200)):
        stem = f"M2-pCN_s0_t100000_{b_name}"
        jp = nrpt_dir / f"{stem}.json"
        if not force and jp.exists():
            sc = load_json(jp)
        else:
            print(f"  [NRPT Pilot] M2-pCN s=0 t=100k budget='{b_name}'...", flush=True)
            r_p = evaluate_checkpoint_nrpt_budget(
                model, bundle, s_pcn0, th_pcn0, budget=b_name, eval_seed=ev_s
            )
            sc = _save_nrpt_eval(
                nrpt_dir, stem, r_p, model, compute_pred_and_sky=(b_name == "full"), seed=0
            )
        pilot_results[b_name] = sc
        print(
            f"    [Pilot {b_name:7s}] G_deb={sc['gap_debiased']:.5f} +/- {sc['gap_se']:.5f} "
            f"| G_uq={sc['gap_u_quad']:.5f} | wall={sc['elapsed_sec']:.1f}s",
            flush=True,
        )

    g_full = float(pilot_results["full"]["gap_debiased"])
    g_half = float(pilot_results["half"]["gap_debiased"])
    g_quar = float(pilot_results["quarter"]["gap_debiased"])
    denom = max(abs(g_full), float(pilot_results["full"]["gap_se"]), 1e-4)
    rel_err_half = abs(g_half - g_full) / denom
    rel_err_quar = abs(g_quar - g_full) / denom
    # Choose Quarter if within ~15% relative accuracy (or within 1.5 SE when G_deb is near 0), else Half
    se_full = float(pilot_results["full"]["gap_se"])
    if (rel_err_quar <= 0.15) or (abs(g_quar - g_full) <= 1.5 * max(se_full, float(pilot_results["quarter"]["gap_se"]))):
        chosen_reduced_budget = "quarter"
    else:
        chosen_reduced_budget = "half"

    pilot_summary = {
        "chosen_reduced_budget": chosen_reduced_budget,
        "rel_err_half": rel_err_half,
        "rel_err_quarter": rel_err_quar,
        "full": pilot_results["full"],
        "half": pilot_results["half"],
        "quarter": pilot_results["quarter"],
    }
    save_json(pilot_path, pilot_summary)
    print(
        f"  [NRPT Pilot Decision] Chosen reduced budget = '{chosen_reduced_budget}' "
        f"(rel_err_half={rel_err_half:.3f}, rel_err_quarter={rel_err_quar:.3f})",
        flush=True,
    )

    # 3. Headline 3-Seed Endpoints (t=100k, Full NRPT-32):
    #    Strict §7.2 matrix: M2-pCN, M2-SGHMC (M2-grad), M2-MFLD across Seeds 0, 1, 2 (9 points total)
    headline_methods = ("M2-pCN", "M2-SGHMC", mfld_winner)
    endpoint_summaries: Dict[str, Dict[str, Any]] = {}
    for mid in headline_methods:
        endpoint_summaries[mid] = {}
        for seed in SEEDS_CORE:
            stem = f"{mid}_s{seed}_t100000_full"
            jp = nrpt_dir / f"{stem}.json"
            if not force and jp.exists():
                sc = load_json(jp)
            else:
                ckpt_file = core_dir / mid / f"seed_{seed}" / "checkpoints" / "ckpt_t100000.npz"
                if not ckpt_file.exists():
                    print(f"  [NRPT Endpoint] Skipping {mid} s={seed} (no t=100k checkpoint)", flush=True)
                    continue
                d_ck = np.load(ckpt_file, allow_pickle=False)
                ev_s = 72_000 + 1_000 * seed + (sum(ord(c) for c in mid) % 800)
                print(f"  [NRPT Endpoint Full] {mid} s={seed} t=100k...", flush=True)
                r_ep = evaluate_checkpoint_nrpt_budget(
                    model, bundle, d_ck["s"], d_ck["theta"], budget="full", eval_seed=ev_s
                )
                sc = _save_nrpt_eval(
                    nrpt_dir, stem, r_ep, model, compute_pred_and_sky=True, seed=seed
                )
            endpoint_summaries[mid][str(seed)] = sc
            print(
                f"    [Full Endpoint] {mid:12s} s={seed} | G_deb={sc['gap_debiased']:.5f} +/- {sc['gap_se']:.5f} "
                f"| G_uq={sc['gap_u_quad']:.5f} | J_PrO={sc['primal_obj']:.2f} | "
                f"teNLL_nrpt={sc['nrpt_predictive_metrics']['test_nll']:.4f} ({sc['elapsed_sec']:.1f}s)",
                flush=True,
            )

    # 4. Coarse Trajectory Curve (Seed 0 only, t in {20k, 40k, 60k, 80k}, warm-started Reduced budget)
    traj_summaries: Dict[str, Dict[str, Any]] = {}
    for mid in headline_methods:
        traj_summaries[mid] = {}
        prev_betas: Optional[np.ndarray] = None
        prev_eps: Optional[np.ndarray] = None
        # Warm-start backwards from t=100k or forwards from 20k -> 80k
        for st_t in COARSE_TRAJ_STEPS:
            stem = f"{mid}_s0_t{st_t:06d}_{chosen_reduced_budget}"
            jp = nrpt_dir / f"{stem}.json"
            npzp = nrpt_dir / f"{stem}.npz"
            if not force and jp.exists() and npzp.exists():
                sc = load_json(jp)
                d_prev = np.load(npzp, allow_pickle=False)
                prev_betas = d_prev["betas"]
                prev_eps = d_prev["eps_frozen"]
            else:
                ckpt_file = core_dir / mid / "seed_0" / "checkpoints" / f"ckpt_t{st_t:06d}.npz"
                if not ckpt_file.exists():
                    continue
                d_ck = np.load(ckpt_file, allow_pickle=False)
                ev_s = 75_000 + (st_t // 1000) + (sum(ord(c) for c in mid) % 800)
                print(
                    f"  [NRPT Traj {chosen_reduced_budget}] {mid} s=0 t={st_t:6d} "
                    f"(warm_betas={prev_betas is not None})...",
                    flush=True,
                )
                r_tr = evaluate_checkpoint_nrpt_budget(
                    model,
                    bundle,
                    d_ck["s"],
                    d_ck["theta"],
                    budget=chosen_reduced_budget,
                    eval_seed=ev_s,
                    init_betas=prev_betas,
                    init_eps=prev_eps,
                    n_thin_thetas=500,
                )
                prev_betas = r_tr["betas"]
                prev_eps = r_tr["eps_frozen"]
                sc = _save_nrpt_eval(nrpt_dir, stem, r_tr, model, compute_pred_and_sky=False, seed=0)
            traj_summaries[mid][str(st_t)] = sc
            print(
                f"    [Traj {chosen_reduced_budget}] {mid:12s} t={st_t:6d} | "
                f"G_deb={sc['gap_debiased']:.5f} +/- {sc['gap_se']:.5f} | "
                f"G_uq={sc['gap_u_quad']:.5f} ({sc['elapsed_sec']:.1f}s)",
                flush=True,
            )

    # 5. Restart Ablation Curve (M2-Restart, Seed 0, t in {20k, 60k, 100k} or last finite iterate)
    restart_summaries: Dict[str, Any] = {}
    r_ckpt_dir = core_dir / "M2-Restart" / "seed_0" / "checkpoints"
    r_meta = load_json(core_dir / "M2-Restart" / "seed_0" / "run_meta.json")
    eval_files: List[Tuple[int, Path]] = []
    for st_t in RESTART_EVAL_STEPS:
        fp = r_ckpt_dir / f"ckpt_t{st_t:06d}.npz"
        if fp.exists():
            eval_files.append((st_t, fp))
    # If diverged early and fewer than 3 checkpoints, include last_finite checkpoint
    for fp in sorted(r_ckpt_dir.glob("ckpt_last_finite_t*.npz")):
        d_f = np.load(fp, allow_pickle=False)
        t_f = int(d_f["step_t"])
        if t_f > 0 and all(t_f != x[0] for x in eval_files):
            eval_files.append((t_f, fp))
    if not eval_files and int(r_meta["last_finite_step_t"]) > 0:
        t_last = int(r_meta["last_finite_step_t"])
        fp = r_ckpt_dir / f"ckpt_t{t_last:06d}.npz"
        if fp.exists():
            eval_files.append((t_last, fp))

    for st_t, fp in sorted(eval_files)[:3]:
        stem = f"M2-Restart_s0_t{st_t:06d}_{chosen_reduced_budget}"
        jp = nrpt_dir / f"{stem}.json"
        if not force and jp.exists():
            sc = load_json(jp)
        else:
            d_ck = np.load(fp, allow_pickle=False)
            if not (np.all(np.isfinite(d_ck["s"])) and np.all(np.isfinite(d_ck["theta"]))):
                continue
            print(f"  [NRPT Restart {chosen_reduced_budget}] M2-Restart s=0 t={st_t:6d}...", flush=True)
            try:
                r_rs = evaluate_checkpoint_nrpt_budget(
                    model, bundle, d_ck["s"], d_ck["theta"], budget=chosen_reduced_budget,
                    eval_seed=79_000 + (st_t // 500), n_thin_thetas=500,
                )
                sc = _save_nrpt_eval(nrpt_dir, stem, r_rs, model, compute_pred_and_sky=False, seed=0)
            except Exception as exc:
                sc = {"step_t": st_t, "failed": True, "error": str(exc)}
                save_json(jp, sc)
        restart_summaries[str(st_t)] = sc

    nrpt_manifest = {
        "shared_t0": t0_summary,
        "pilot": pilot_summary,
        "endpoints": endpoint_summaries,
        "trajectories": traj_summaries,
        "restart": restart_summaries,
    }
    save_json(nrpt_dir / "nrpt_manifest.json", nrpt_manifest)
    return nrpt_manifest


# ---------------------------------------------------------------------------
# Stage 4: Split-Contiguous (Scans 18..25, B_std, 3 Seeds, No NRPT-32)
# ---------------------------------------------------------------------------


def stage_contiguous(force: bool = False) -> Dict[str, Any]:
    print("\n=== STAGE: CONTIGUOUS (Scans 18..25 Hold-Out, B_std, 3 Seeds) ===", flush=True)
    cont_dir = RESULTS_DIR / "split_contiguous"
    cont_dir.mkdir(parents=True, exist_ok=True)
    c_vg = _load_c_vg(RESULTS_DIR)

    ds = preprocess_sgra_097_lo_hops(
        config=make_followup_v2_data_config("B_std", "contiguous", DEFAULT_CONTIGUOUS_TEST_SCANS)
    )
    model = SgrAResolveModel(ds, lam=0.25 * float(ds.n_train), unit_flux=True)
    ds_m3f = make_dataset_with_fixed_var_floor(ds, **M3_FIXED_PHI)
    model_m3f = SgrAResolveModel(ds_m3f, lam=0.25 * float(ds_m3f.n_train), unit_flux=True)

    bundle, ws_meta = build_warmstart_for_dataset(
        model, cont_dir / "warmstart", tag="bstd_contiguous", full_mb=True, force=force
    )

    for seed in SEEDS_CORE:
        run_bayes_baseline(
            model, bundle, cont_dir, "M1", float(model.n_train), seed=seed,
            c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
        )
        run_bayes_baseline(
            model, bundle, cont_dir, "M1-temp", float(model.lam), seed=seed,
            c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
        )
        run_bayes_baseline(
            model_m3f, bundle, cont_dir, "M3-fixed", float(model_m3f.n_train), seed=seed,
            c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
        )
        run_m3_varfitted(
            model, bundle, cont_dir, seed=seed,
            n_ladders=8, m_rep=16, n_warmup=800, n_retained=2000, force=force,
        )
        meta = run_efp_trajectory(
            model, bundle, cont_dir, "M2-pCN", seed=seed, max_steps=TRAJ_HORIZON,
            n_particles=N_PARTICLES, c_vg=c_vg, force=force,
        )
        if not meta["diverged"]:
            evaluate_pt4_and_bank(
                model, bundle, cont_dir / "M2-pCN" / f"seed_{seed}", step_t=TRAJ_HORIZON, seed=seed, force=force
            )

    out = {"warmstart": ws_meta, "test_scans": list(DEFAULT_CONTIGUOUS_TEST_SCANS)}
    save_json(cont_dir / "contiguous_manifest.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 5: Synthetic Controls (S0, S1a, S1b — 3 Seeds Each, No NRPT-32)
# ---------------------------------------------------------------------------


def stage_synthetics(force: bool = False) -> Dict[str, Any]:
    print("\n=== STAGE: SYNTHETICS (S0, S1a, S1b, B_std, 3 Seeds) ===", flush=True)
    syn_root = RESULTS_DIR / "synthetics"
    syn_root.mkdir(parents=True, exist_ok=True)
    c_vg = _load_c_vg(RESULTS_DIR)

    base_ds = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    base_model = SgrAResolveModel(base_ds, lam=0.25 * float(base_ds.n_train), unit_flux=True)

    # Pick typical theta_star for S0 from M1 Seed 0 posterior on cleaned real data
    m1_draws_path = RESULTS_DIR / "core_interleaved" / "M1" / "seed_0" / "draws.npz"
    if m1_draws_path.exists():
        m1_thetas = np.load(m1_draws_path)["theta_draws"]
        # Pick draw with median training log-likelihood
        ell_m1 = np.asarray(base_model.ell_train_batch(jnp.asarray(m1_thetas[:256], dtype=jnp.float64)))
        ll_sum = np.sum(ell_m1, axis=1)
        med_idx = int(np.argsort(ll_sum)[len(ll_sum) // 2])
        theta_star_s0 = m1_thetas[med_idx].copy()
        s0_source = f"M1_seed0_median_ll_idx{med_idx}"
    else:
        xi_map1, _, _, _ = find_static_map(base_model, beta_bayes=1.0)
        theta_star_s0 = xi_map1
        s0_source = "static_map_fallback"

    thetas_4, meta_4 = construct_four_mixture_skies(base_model, min_sep_med=3.0, target_sep_med=4.5)
    print(
        f"  [Synthetic Setup] S0 source={s0_source} (||theta*||={np.linalg.norm(theta_star_s0):.2f}) | "
        f"S1 4-sky sep_med: train={meta_4['sep_med_train']:.2f}, test={meta_4['sep_med_test']:.2f}, "
        f"norms={[round(x, 2) for x in meta_4['theta_l2_norms']]}",
        flush=True,
    )

    ds_s0, meta_s0 = build_synthetic_s0(base_ds, base_model, theta_star_s0, seed=4200)
    ds_s1a, meta_s1a = build_synthetic_s1a(base_ds, base_model, thetas_4, seed=4201)
    ds_s1b, meta_s1b = build_synthetic_s1b(base_ds, base_model, thetas_4, seed=4202)

    _save_npz_atomic(
        syn_root / "ground_truth_skies.npz",
        theta_star_s0=theta_star_s0,
        thetas_4=thetas_4,
    )
    meta_all = {
        "s0_source": s0_source,
        "skies_4_meta": meta_4,
        "S0": meta_s0,
        "S1a": meta_s1a,
        "S1b": meta_s1b,
    }
    save_json(syn_root / "synthetics_setup.json", meta_all)

    for ctrl_id, synth_ds, ctrl_meta in (
        ("S0", ds_s0, meta_s0),
        ("S1a", ds_s1a, meta_s1a),
        ("S1b", ds_s1b, meta_s1b),
    ):
        print(
            f"\n  --- Control {ctrl_id} | Oracle Test NLL={ctrl_meta['oracle_test_nll']:.4f} "
            f"(amp={ctrl_meta['oracle_test_nll_amp']:.4f}, cp={ctrl_meta['oracle_test_nll_cp']:.4f}) ---",
            flush=True,
        )
        cdir = syn_root / ctrl_id
        cdir.mkdir(parents=True, exist_ok=True)
        model_s = SgrAResolveModel(synth_ds, lam=0.25 * float(synth_ds.n_train), unit_flux=True)

        bundle_s, _ = build_warmstart_for_dataset(
            model_s, cdir / "warmstart", tag=f"synth_{ctrl_id}", full_mb=False, force=force
        )

        for seed in SEEDS_CORE:
            run_bayes_baseline(
                model_s, bundle_s, cdir, "M1", float(model_s.n_train), seed=seed,
                c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
            )
            run_bayes_baseline(
                model_s, bundle_s, cdir, "M1-temp", float(model_s.lam), seed=seed,
                c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
            )
            run_m3_varfitted(
                model_s, bundle_s, cdir, seed=seed,
                n_ladders=8, m_rep=16, n_warmup=800, n_retained=2000, force=force,
            )
            meta = run_efp_trajectory(
                model_s, bundle_s, cdir, "M2-pCN", seed=seed, max_steps=TRAJ_HORIZON,
                n_particles=N_PARTICLES, c_vg=c_vg, force=force,
            )
            if not meta["diverged"]:
                evaluate_pt4_and_bank(
                    model_s, bundle_s, cdir / "M2-pCN" / f"seed_{seed}",
                    step_t=TRAJ_HORIZON, seed=seed, force=force,
                )

    return meta_all


# ---------------------------------------------------------------------------
# Stage 6: Sensitivity Sweeps (Seed 0, No NRPT-32)
# ---------------------------------------------------------------------------


def stage_sweeps(force: bool = False) -> Dict[str, Any]:
    print("\n=== STAGE: SWEEPS (Sweep-Lambda & Sweep-SysErr, Seed 0) ===", flush=True)
    sw_root = RESULTS_DIR / "sweeps"
    sw_root.mkdir(parents=True, exist_ok=True)
    c_vg = _load_c_vg(RESULTS_DIR)

    # 1. Sweep-Lambda: lambda = sqrt(n_train) and lambda = 0.5 * n_train on B_std Split-Interleaved
    ds_bstd = preprocess_sgra_097_lo_hops(config=make_followup_v2_data_config("B_std", "interleaved"))
    lam_specs = [
        ("lam_sqrt_n", math.sqrt(float(ds_bstd.n_train))),
        ("lam_0p5_n", 0.5 * float(ds_bstd.n_train)),
    ]
    lam_out: Dict[str, Any] = {}
    for l_tag, lam_val in lam_specs:
        ldir = sw_root / "lambda" / l_tag
        ldir.mkdir(parents=True, exist_ok=True)
        m_lam = SgrAResolveModel(ds_bstd, lam=lam_val, unit_flux=True)
        b_lam, ws_meta = build_warmstart_for_dataset(
            m_lam, ldir / "warmstart", tag=l_tag, full_mb=False, force=force
        )
        meta = run_efp_trajectory(
            m_lam, b_lam, ldir, "M2-pCN", seed=0, max_steps=TRAJ_HORIZON,
            n_particles=N_PARTICLES, c_vg=c_vg, force=force,
        )
        pt4 = (
            evaluate_pt4_and_bank(m_lam, b_lam, ldir / "M2-pCN" / "seed_0", step_t=TRAJ_HORIZON, seed=0, force=force)
            if not meta["diverged"]
            else {"skipped": True}
        )
        lam_out[l_tag] = {"lam": lam_val, "warmstart": ws_meta, "traj": meta, "pt4": pt4}

    # 2. Sweep-SysErr: B_high and B_lm_gain on Split-Interleaved (Seed 0: M1, M2-pCN, M3)
    syserr_out: Dict[str, Any] = {}
    for budget_name in ("B_high", "B_lm_gain"):
        bdir = sw_root / "syserr" / budget_name
        bdir.mkdir(parents=True, exist_ok=True)
        ds_b = preprocess_sgra_097_lo_hops(
            config=make_followup_v2_data_config(budget_name, "interleaved")
        )
        m_b = SgrAResolveModel(ds_b, lam=0.25 * float(ds_b.n_train), unit_flux=True)
        ws_b, ws_meta = build_warmstart_for_dataset(
            m_b, bdir / "warmstart", tag=f"syserr_{budget_name}", full_mb=False, force=force
        )
        m1_s = run_bayes_baseline(
            m_b, ws_b, bdir, "M1", float(m_b.n_train), seed=0,
            c_per_cohort=4, n_warmup=800, n_retained=2000, m_rep=16, force=force,
        )
        m3_s = run_m3_varfitted(
            m_b, ws_b, bdir, seed=0,
            n_ladders=8, m_rep=16, n_warmup=800, n_retained=2000, force=force,
        )
        meta_p = run_efp_trajectory(
            m_b, ws_b, bdir, "M2-pCN", seed=0, max_steps=TRAJ_HORIZON,
            n_particles=N_PARTICLES, c_vg=c_vg, force=force,
        )
        pt4_p = (
            evaluate_pt4_and_bank(m_b, ws_b, bdir / "M2-pCN" / "seed_0", step_t=TRAJ_HORIZON, seed=0, force=force)
            if not meta_p["diverged"]
            else {"skipped": True}
        )
        syserr_out[budget_name] = {
            "warmstart": ws_meta,
            "M1": m1_s,
            "M3": m3_s,
            "M2-pCN_traj": meta_p,
            "M2-pCN_pt4": pt4_p,
        }

    out = {"sweep_lambda": lam_out, "sweep_syserr": syserr_out}
    save_json(sw_root / "sweeps_manifest.json", out)
    return out


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="EHT Sgr A* PrO Follow-Up v2 Master Runner")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("audit", "smoke", "core", "nrpt", "contiguous", "synthetics", "sweeps", "all"),
        help="Execution stage to run.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute cached artifacts.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.stage in ("audit", "all"):
        stage_audit(force=args.force)
    if args.stage in ("smoke", "all"):
        stage_smoke(force=args.force)
    if args.stage in ("core", "all"):
        stage_core(force=args.force)
    if args.stage in ("nrpt", "all"):
        stage_nrpt(force=args.force)
    if args.stage in ("contiguous", "all"):
        stage_contiguous(force=args.force)
    if args.stage in ("synthetics", "all"):
        stage_synthetics(force=args.force)
    if args.stage in ("sweeps", "all"):
        stage_sweeps(force=args.force)

    print(f"\n[DONE] Stage '{args.stage}' completed in {(time.perf_counter() - t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
