#!/usr/bin/env python3
"""Master resumable execution runner for Field-Level Cosmological Galaxy Clustering PrO Experiments.

Implements all phases of `markdowns/field_level_cosmology_pro_experiment_plan.md`:
  - `smoke`:  Rule 6 end-to-end 16^3 smoke test across B1, B2, P and D0, D1, D2.
  - `phase0`: Mixed-precision verification, SNR_vox audit, forward vs. value_and_grad ratio,
              and N=8 outer-step timing & peak VRAM benchmark across 32^3, 64^3, 96^3, 128^3.
  - `phase1`: Tier 1 (32^3, k=32,774, Seed 0, N=8) — sampler cross-check (NUTS/MAMS/pHMC/MCLMC),
              c-sweep (c in {0.5, 1.0, 2.0, 4.0}, T=30k) across D0/D1/D2 + B1/B2,
              and T=100k disjoint-checkpoint horizon benchmark (10k/20k/50k/100k) on D1 & D2.
  - `phase2`: Tier 2 (64^3, k=262,150, Seed 0, N=8) — T=100k horizon benchmark on D1,
              full scenario/mask suite (D0/D1/D2 Mask-Random + D1/D2 Mask-Block),
              and initialization invariance check (B1-warm vs random-prior vs truth-jitter).
  - `phase3`: Tier 3 (128^3, k=2,097,158, Seed 0, N=8; 96^3 fallback only if T=25k > 2.5h) —
              B1, B2, P(c=c*) (warm-start, truth-init, and optional random-init) on D1
              (+ D2 if enabled / within budget), checkpointed at 20k and T_128.

All outputs persist atomically under `results/field_level_pro/`.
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

import pro_efp.field_level.jax_setup  # noqa: F401 - mixed-precision & non-preallocating allocator
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.efp import (
    EFPConfig,
    _build_bank_transition,
    _make_efp_particle_step,
    init_efp_state_safe,
    run_efp,
)
from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb
from pro_efp.field_level.model import (
    FieldLevelModelBundle,
    KaiserPrecond,
    ParamState,
    SyntheticDataset,
    build_kaiser_precond,
    estimate_conditional_global_hessian,
    generate_synthetic_dataset,
    kaiser_wiener_init_bank,
    prior_dispersed_init_bank,
    truth_jittered_init_bank,
    update_precond_global_mass,
)
from pro_efp.field_level.samplers import (
    sample_blackjax_crosscheck,
    sample_phmc_streaming,
    warmup_phmc,
)

RESULTS_DIR_DEFAULT = REPO_ROOT / "results" / "field_level_pro"
C_SWEEP_GRID = (0.50, 1.00, 2.00, 4.00)
N_PARTICLES_EFP = 8
N_CHAINS_POSTHOC = 4
S_DRAWS_POSTHOC = 200


# ---------------------------------------------------------------------------
# Atomic JSON / NPZ Persistence & Logging Helpers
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


def save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _hardware_info() -> Dict[str, Any]:
    gpu_str = "none"
    try:
        gpu_str = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass
    return {
        "git_commit": git_rev,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "jax_x64_enabled": bool(jax.config.jax_enable_x64),
        "gpu": gpu_str,
        "cpu_count": os.cpu_count(),
    }


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _c_tag(c_val: float) -> str:
    return f"c{c_val:.2f}".replace(".", "p")


def _mask_tag(mask_type: str) -> str:
    return mask_type.lower().replace("-", "_")


# ---------------------------------------------------------------------------
# Reusable Method Runners (B1, B2, P with Resumable Caching)
# ---------------------------------------------------------------------------


def _run_or_load_b1(
    out_dir: Path,
    ds: SyntheticDataset,
    bundle: FieldLevelModelBundle,
    seed: int,
    force: bool = False,
    n_draws: int = S_DRAWS_POSTHOC,
    l_lf_warm: int = 4,
    l_lf_sample: int = 12,
    thin_steps: int = 10,
    warm_stages: Tuple[int, int, int] = (250, 350, 150),
    save_slice: bool = False,
    save_bank8: bool = True,
) -> Tuple[Dict[str, Any], KaiserPrecond, Optional[ParamState]]:
    """Run (or load cached) B1 warmup + post-hoc pHMC, returning (metrics, adapted_precond, bank8_warm)."""
    json_path = out_dir / "b1_metrics.json"
    warm_path = out_dir / "b1_warm_state.npz"
    phys_path = out_dir / "b1_phys_draws.npy"
    slice_path = out_dir / "b1_central_slice.npz"

    if (
        not force
        and json_path.exists()
        and warm_path.exists()
        and (not save_slice or slice_path.exists())
    ):
        _log(f"  [cache] Loaded B1 from {json_path.relative_to(REPO_ROOT)}")
        res = load_json(json_path)
        w = np.load(warm_path)
        if "m_glob" in w:
            pre_adapted = build_kaiser_precond(bundle, c_val=1.0, m_glob=w["m_glob"])
        else:
            pre_base = build_kaiser_precond(bundle, c_val=1.0)
            pre_adapted = update_precond_global_mass(pre_base, w["global_variances"])
        bank8 = (
            ParamState(
                u_glob=jnp.asarray(w["bank8_u"], dtype=jnp.float64),
                xi=jnp.asarray(w["bank8_xi"], dtype=jnp.float32),
            )
            if "bank8_u" in w
            else None
        )
        return res, pre_adapted, bank8

    M = ds.M
    _log(f"  Running B1 ({M}^3, {ds.scenario}, {ds.mask_type}, seed={seed})...")
    n_warm_bank = N_PARTICLES_EFP if save_bank8 else N_CHAINS_POSTHOC
    init_bank = kaiser_wiener_init_bank(jr.key(100 + seed * 17 + M), bundle, n_particles=n_warm_bank)
    h_cond = estimate_conditional_global_hessian(
        bundle, ParamState(init_bank.u_glob[0], init_bank.xi[0]), is_b2=False
    )
    min_mass_floor = 0.5 * h_cond
    pre_init = build_kaiser_precond(bundle, c_val=1.0, m_glob=h_cond)
    vg_b1 = jax.value_and_grad(lambda q: bundle.potential_b1_with_ell(q)[0])

    warm = warmup_phmc(
        vg_b1,
        init_bank,
        pre_init,
        M,
        seed=seed,
        l_lf=l_lf_warm,
        n_stage1=warm_stages[0],
        n_stage2=warm_stages[1],
        n_stage3=warm_stages[2],
        eps_init=0.15,
        target_accept=0.70,
        adapt_global_mass=True,
        min_global_mass_floor=min_mass_floor,
    )
    _log(
        f"    B1 warmup done in {warm.wall_seconds:.1f}s | eps={warm.eps:.4f} "
        f"| acc={warm.mean_accept:.3f} | vg={warm.total_vg_calls}"
    )

    # Save 8-particle B1 warm-start bank & adapted global mass for P initialization (§5.1.2, §5.3.1)
    save_dict: Dict[str, Any] = {
        "global_variances": np.asarray(warm.global_variances, dtype=np.float64),
        "m_glob": np.asarray(warm.precond.m_glob, dtype=np.float64),
        "h_cond_diag": np.asarray(h_cond, dtype=np.float64),
        "eps_warm": np.asarray([warm.eps], dtype=np.float64),
    }
    if save_bank8:
        save_dict["bank8_u"] = np.asarray(warm.final_bank.u_glob, dtype=np.float64)
        save_dict["bank8_xi"] = np.asarray(warm.final_bank.xi, dtype=np.float32)
    save_npz_atomic(warm_path, **save_dict)

    # Post-hoc 4-chain pHMC sampling (S=200 draws)
    bank4 = ParamState(
        u_glob=warm.final_bank.u_glob[:N_CHAINS_POSTHOC],
        xi=warm.final_bank.xi[:N_CHAINS_POSTHOC],
    )
    # Re-tune step size briefly if l_lf_sample > l_lf_warm
    eps_sample = warm.eps
    if l_lf_sample != l_lf_warm:
        warm_s = warmup_phmc(
            vg_b1,
            bank4,
            warm.precond,
            M,
            seed=seed + 501,
            l_lf=l_lf_sample,
            n_stage1=60,
            n_stage2=0,
            n_stage3=0,
            eps_init=warm.eps,
            target_accept=0.70,
            adapt_global_mass=False,
        )
        bank4 = warm_s.final_bank
        eps_sample = warm_s.eps
        prior_vg = warm.total_vg_calls + warm_s.total_vg_calls
        prior_wall = warm.wall_seconds + warm_s.wall_seconds
    else:
        prior_vg = warm.total_vg_calls
        prior_wall = warm.wall_seconds

    res = sample_phmc_streaming(
        bundle,
        ds,
        vg_b1,
        bank4,
        warm.precond,
        eps_sample,
        seed=seed,
        l_lf=l_lf_sample,
        thin_steps=thin_steps,
        n_draws_total=n_draws,
        is_b2=False,
        return_central_slice=save_slice,
        return_phys_draws=True,
        prior_vg_calls=prior_vg,
        prior_wall_seconds=prior_wall,
    )
    phys_draws = res.pop("phys_draws", None)
    if phys_draws is not None:
        save_npy_atomic(phys_path, phys_draws)
    cslice = res.pop("central_slice", None)
    if cslice is not None:
        save_npz_atomic(slice_path, **cslice)

    res.update(
        {
            "method": "B1",
            "M": M,
            "k_dim": M**3 + 6,
            "scenario": ds.scenario,
            "mask_type": ds.mask_type,
            "seed": seed,
            "snr_vox": ds.snr_vox,
            "n_train": ds.n_train,
            "n_val": ds.n_val,
            "n_test": ds.n_test,
        }
    )
    save_json(json_path, res)
    _log(
        f"    B1 done in {res['wall_seconds']:.1f}s | NLL_test={res['nll_test']:.5f} "
        f"(oracle={res['oracle_nll_test']:.5f}) | NLL_val={res['nll_val']:.5f} "
        f"| CRPS={res['crps']:.5f} | HDR95={res['hdr95_cov']:.3f} "
        f"| maxRhat={res['mcmc_diagnostics']['max_rhat']:.3f}"
    )
    return res, warm.precond, (warm.final_bank if save_bank8 else None)


def _run_or_load_b2(
    out_dir: Path,
    ds: SyntheticDataset,
    bundle: FieldLevelModelBundle,
    seed: int,
    force: bool = False,
    n_draws: int = S_DRAWS_POSTHOC,
    l_lf_warm: int = 4,
    l_lf_sample: int = 12,
    thin_steps: int = 10,
    warm_stages: Tuple[int, int, int] = (250, 350, 150),
    save_slice: bool = False,
) -> Dict[str, Any]:
    """Run (or load cached) noise-inflated Bayes B2 warmup + post-hoc pHMC."""
    json_path = out_dir / "b2_metrics.json"
    phys_path = out_dir / "b2_phys_draws.npy"
    slice_path = out_dir / "b2_central_slice.npz"

    if not force and json_path.exists() and (not save_slice or slice_path.exists()):
        _log(f"  [cache] Loaded B2 from {json_path.relative_to(REPO_ROOT)}")
        return load_json(json_path)

    M = ds.M
    _log(f"  Running B2 ({M}^3, {ds.scenario}, {ds.mask_type}, seed={seed})...")
    init4 = kaiser_wiener_init_bank(
        jr.key(200 + seed * 19 + M), bundle, n_particles=N_CHAINS_POSTHOC, include_sigma_eps=True
    )
    h_cond = estimate_conditional_global_hessian(
        bundle, ParamState(init4.u_glob[0], init4.xi[0]), is_b2=True
    )
    min_mass_floor = 0.5 * h_cond
    pre_init = build_kaiser_precond(bundle, c_val=1.0, m_glob=h_cond, include_sigma_eps=True)
    vg_b2 = jax.value_and_grad(lambda q: bundle.potential_b2_with_ell(q)[0])

    warm = warmup_phmc(
        vg_b2,
        init4,
        pre_init,
        M,
        seed=seed + 100,
        l_lf=l_lf_warm,
        n_stage1=warm_stages[0],
        n_stage2=warm_stages[1],
        n_stage3=warm_stages[2],
        eps_init=0.15,
        target_accept=0.70,
        adapt_global_mass=True,
        min_global_mass_floor=min_mass_floor,
    )
    bank4 = warm.final_bank
    eps_sample = warm.eps
    prior_vg = warm.total_vg_calls
    prior_wall = warm.wall_seconds
    if l_lf_sample != l_lf_warm:
        warm_s = warmup_phmc(
            vg_b2,
            bank4,
            warm.precond,
            M,
            seed=seed + 601,
            l_lf=l_lf_sample,
            n_stage1=60,
            n_stage2=0,
            n_stage3=0,
            eps_init=warm.eps,
            target_accept=0.70,
            adapt_global_mass=False,
        )
        bank4 = warm_s.final_bank
        eps_sample = warm_s.eps
        prior_vg += warm_s.total_vg_calls
        prior_wall += warm_s.wall_seconds

    res = sample_phmc_streaming(
        bundle,
        ds,
        vg_b2,
        bank4,
        warm.precond,
        eps_sample,
        seed=seed + 100,
        l_lf=l_lf_sample,
        thin_steps=thin_steps,
        n_draws_total=n_draws,
        is_b2=True,
        return_central_slice=save_slice,
        return_phys_draws=True,
        prior_vg_calls=prior_vg,
        prior_wall_seconds=prior_wall,
    )
    phys_draws = res.pop("phys_draws", None)
    if phys_draws is not None:
        save_npy_atomic(phys_path, phys_draws)
    cslice = res.pop("central_slice", None)
    if cslice is not None:
        save_npz_atomic(slice_path, **cslice)

    res.update(
        {
            "method": "B2",
            "M": M,
            "k_dim": M**3 + 7,
            "scenario": ds.scenario,
            "mask_type": ds.mask_type,
            "seed": seed,
            "snr_vox": ds.snr_vox,
            "n_train": ds.n_train,
            "n_val": ds.n_val,
            "n_test": ds.n_test,
        }
    )
    save_json(json_path, res)
    sig_m = res["global_marginals"]["sigma_eps"]["mean"]
    sig_sd = res["global_marginals"]["sigma_eps"]["sd"]
    _log(
        f"    B2 done in {res['wall_seconds']:.1f}s | NLL_test={res['nll_test']:.5f} "
        f"| NLL_val={res['nll_val']:.5f} | sigma_eps={sig_m:.4f}+/-{sig_sd:.4f} "
        f"| HDR95={res['hdr95_cov']:.3f} | maxRhat={res['mcmc_diagnostics']['max_rhat']:.3f}"
    )
    return res


def _run_or_load_pro(
    run_dir: Path,
    ds: SyntheticDataset,
    bundle: FieldLevelModelBundle,
    c_val: float,
    n_steps: int,
    checkpoints: Tuple[int, ...],
    eval_checkpoints: Tuple[int, ...],
    init_bank8: ParamState,
    b1_adapted_precond: KaiserPrecond,
    seed: int,
    init_label: str = "b1_warm",
    force: bool = False,
    n_warmup_efp: int = 500,
    n_draws_posthoc: int = S_DRAWS_POSTHOC,
    l_lf_posthoc: int = 12,
    thin_posthoc: int = 10,
    save_final_slice: bool = False,
) -> Dict[str, Any]:
    """Run (or resume/load) full-batch EFP + post-hoc pHMC on all requested checkpoints."""
    summary_path = run_dir / "pro_summary.json"
    if not force and summary_path.exists():
        loaded = load_json(summary_path)
        all_eval_present = all(str(tau) in loaded.get("posthoc_checkpoints", {}) for tau in eval_checkpoints)
        slice_ok = (not save_final_slice) or (run_dir / f"pro_central_slice_{n_steps}.npz").exists()
        if all_eval_present and slice_ok:
            _log(f"  [cache] Loaded PrO ({run_dir.name}) from {summary_path.relative_to(REPO_ROOT)}")
            return loaded

    M = ds.M
    run_dir.mkdir(parents=True, exist_ok=True)
    efp_meta_path = run_dir / "efp_run.json"
    final_bank_path = run_dir / "efp_final_bank.npz"

    # Build Kaiser field mass matrix scaled by min(c, 2.0) while preserving B1 adapted global mass (§5.1)
    precond_p = build_kaiser_precond(
        bundle,
        c_val=c_val,
        m_glob=np.asarray(b1_adapted_precond.m_glob, dtype=np.float64),
        include_sigma_eps=False,
    )

    # Stage 1: Full-batch EFP outer trajectory (cached if already completed on disk)
    all_ckpt_files_exist = all((run_dir / f"checkpoint_s_bar_{tau}.npy").exists() for tau in checkpoints)
    if not force and efp_meta_path.exists() and all_ckpt_files_exist and final_bank_path.exists():
        _log(f"  [cache] Reusing EFP checkpoints in {run_dir.relative_to(REPO_ROOT)}")
        efp_meta = load_json(efp_meta_path)
        fb = np.load(final_bank_path)
        final_bank = ParamState(
            u_glob=jnp.asarray(fb["u_glob"], dtype=jnp.float64),
            xi=jnp.asarray(fb["xi"], dtype=jnp.float32),
        )
    else:
        _log(
            f"  Running EFP ({M}^3, {ds.scenario}, {ds.mask_type}, c={c_val:.2f}, "
            f"T={n_steps}, init={init_label}, seed={seed})..."
        )
        cfg = EFPConfig(
            c_val=float(c_val),
            n_steps=int(n_steps),
            n_particles=N_PARTICLES_EFP,
            n_warmup_steps=int(n_warmup_efp),
            l_lf=2,
            gain_a=2.0,
            gain_b=500.0,
            ema_window=200.0,
            log_every=250,
            target_accept=0.70,
            eps_init=0.15,
            checkpoints=tuple(checkpoints),
            s_traj_target=128,
            exec_mode="auto",
        )

        log_stride = max(n_steps // 10, 250)

        def _prog(d: Dict[str, Any]) -> None:
            st = int(d["step"])
            if st > 0 and (st % log_stride == 0 or st in checkpoints):
                _log(
                    f"    t={st:6d}/{n_steps} | G_ema={d['G_ema']:.3e} "
                    f"| NLL_val={d['nll_val_dual']:.5f} | w_mean={d['tilt_w_mean']:.3f} "
                    f"(p99={d['tilt_w_p99']:.2f}) | acc={d['accept_rate']:.3f} "
                    f"| {d['wall_seconds']:.1f}s"
                )

        efp_res = run_efp(
            bundle=bundle,
            dataset=ds,
            init_bank=init_bank8,
            precond=precond_p,
            config=cfg,
            seed=seed,
            checkpoint_dir=run_dir,
            evaluate_traj_bank=True,
            compute_crps_and_hdr_traj=True,
            progress_cb=_prog,
        )
        final_bank = efp_res.pop("final_bank")
        efp_res.pop("final_s", None)
        save_npz_atomic(
            final_bank_path,
            u_glob=np.asarray(final_bank.u_glob, dtype=np.float64),
            xi=np.asarray(final_bank.xi, dtype=np.float32),
        )
        save_json(efp_meta_path, efp_res)
        efp_meta = load_json(efp_meta_path)
        _log(
            f"    EFP finished in {efp_meta['wall_seconds']:.1f}s "
            f"({efp_meta['ms_per_outer_step']:.2f} ms/step, mode={efp_meta['exec_mode_used']}, "
            f"eps={efp_meta['eps_frozen']:.4f}, vg={efp_meta['total_vg_calls']})"
        )

    # Stage 2: Post-hoc 4-chain pHMC evaluation on each requested checkpoint s_bar_tau (§5.6)
    posthoc_results: Dict[str, Any] = {}
    if summary_path.exists() and not force:
        posthoc_results = load_json(summary_path).get("posthoc_checkpoints", {})

    for tau in eval_checkpoints:
        tau_key = str(tau)
        is_final_tau = int(tau) == int(n_steps)
        slice_path = run_dir / f"pro_central_slice_{tau}.npz"
        phys_path = run_dir / f"pro_phys_draws_{tau}.npy"

        if (
            not force
            and tau_key in posthoc_results
            and (not (save_final_slice and is_final_tau) or slice_path.exists())
        ):
            _log(f"    [cache] Reusing post-hoc MCMC for tau={tau}")
            continue

        s_bar_np = np.load(run_dir / f"checkpoint_s_bar_{tau}.npy")
        s_bar_j = jnp.asarray(s_bar_np, dtype=jnp.float64)
        vg_p = jax.value_and_grad(lambda q: bundle.potential_pro_with_ell(q, s_bar_j, c_val)[0])

        # Warm-start post-hoc 4 chains from EFP bank + short step-size adaptation for l_lf_posthoc
        bank4_init = ParamState(
            u_glob=final_bank.u_glob[:N_CHAINS_POSTHOC],
            xi=final_bank.xi[:N_CHAINS_POSTHOC],
        )
        warm_p = warmup_phmc(
            vg_p,
            bank4_init,
            precond_p,
            M,
            seed=seed + 300 + tau // 100,
            l_lf=l_lf_posthoc,
            n_stage1=120,
            n_stage2=0,
            n_stage3=0,
            eps_init=float(efp_meta["eps_frozen"]),
            target_accept=0.70,
            adapt_global_mass=False,
        )
        res_tau = sample_phmc_streaming(
            bundle,
            ds,
            vg_p,
            warm_p.final_bank,
            precond_p,
            warm_p.eps,
            seed=seed + 400 + tau // 100,
            l_lf=l_lf_posthoc,
            thin_steps=thin_posthoc,
            n_draws_total=n_draws_posthoc,
            is_b2=False,
            s_bar_for_fp=s_bar_np,
            return_central_slice=(save_final_slice and is_final_tau),
            return_phys_draws=is_final_tau,
            prior_vg_calls=warm_p.total_vg_calls,
            prior_wall_seconds=warm_p.wall_seconds,
        )
        phys_draws = res_tau.pop("phys_draws", None)
        if phys_draws is not None:
            save_npy_atomic(phys_path, phys_draws)
        cslice = res_tau.pop("central_slice", None)
        if cslice is not None:
            save_npz_atomic(slice_path, **cslice)

        ckpt_info = efp_meta["checkpoints"][tau_key]
        res_tau.update(
            {
                "method": f"P(c={c_val:.2f})",
                "c_val": float(c_val),
                "tau": int(tau),
                "init_label": init_label,
                "M": M,
                "k_dim": M**3 + 6,
                "scenario": ds.scenario,
                "mask_type": ds.mask_type,
                "seed": seed,
                "efp_wall_seconds_at_tau": ckpt_info["wall_seconds_at_tau"],
                "efp_vg_calls_at_tau": ckpt_info["vg_calls_at_tau"],
                "online_at_tau": ckpt_info["online_at_tau"],
                "traj_bank_metrics": ckpt_info["traj_bank_metrics"],
            }
        )
        posthoc_results[tau_key] = res_tau
        _log(
            f"    Post-hoc tau={tau:6d}: NLL_test={res_tau['nll_test']:.5f} "
            f"(traj={ckpt_info['traj_bank_metrics']['nll_test']:.5f}) "
            f"| NLL_val={res_tau['nll_val']:.5f} | CRPS={res_tau['crps']:.5f} "
            f"| HDR95={res_tau['hdr95_cov']:.3f} | D_fp={res_tau['D_fp']:.3e} "
            f"| R_mean={res_tau['field_det']['R_mean']:.4f}"
        )

    summary = {
        "method": f"P(c={c_val:.2f})",
        "c_val": float(c_val),
        "init_label": init_label,
        "M": M,
        "k_dim": M**3 + 6,
        "scenario": ds.scenario,
        "mask_type": ds.mask_type,
        "seed": seed,
        "n_steps": int(n_steps),
        "checkpoints": list(checkpoints),
        "eval_checkpoints": list(eval_checkpoints),
        "efp_meta": {k: v for k, v in efp_meta.items() if k != "checkpoints"},
        "efp_checkpoints_meta": efp_meta["checkpoints"],
        "posthoc_checkpoints": posthoc_results,
    }
    save_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 0: Smoke Test (Rule 6) & Phase 0 Hardware/Precision Benchmark
# ---------------------------------------------------------------------------


def run_smoke_stage(results_dir: Path, seed: int, force: bool = False) -> Dict[str, Any]:
    """Rule 6: End-to-end smoke test at 16^3 (T=100, S=16) across B1, B2, P and D0, D1, D2."""
    out_path = results_dir / "smoke_summary.json"
    if not force and out_path.exists():
        _log(f"[cache] Smoke summary already exists at {out_path.relative_to(REPO_ROOT)}")
        return load_json(out_path)

    _log("=== STAGE SMOKE (16^3, T=100, S=16, D0/D1/D2, B1/B2/P) ===")
    smoke_dir = results_dir / "smoke_16"
    summary: Dict[str, Any] = {"M": 16, "T": 100, "S": 16, "seed": seed, "scenarios": {}}

    for scenario in ("D0", "D1", "D2"):
        sdir = smoke_dir / scenario
        ds = generate_synthetic_dataset(16, scenario=scenario, mask_type="Mask-Random", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())

        # Verify Rule 4 dtypes explicitly
        init_chk = kaiser_wiener_init_bank(jr.key(0), bundle, n_particles=1)
        d_det, d_L = bundle.forward_1lpt(ParamState(init_chk.u_glob[0], init_chk.xi[0]))
        assert d_det.dtype == jnp.float32, f"Expected float32 delta_det, got {d_det.dtype}"
        assert d_L.dtype == jnp.float32, f"Expected float32 delta_L, got {d_L.dtype}"

        b1_res, pre_b1, bank8 = _run_or_load_b1(
            sdir, ds, bundle, seed=seed, force=True,
            n_draws=16, l_lf_warm=2, l_lf_sample=4, thin_steps=2, warm_stages=(20, 20, 10),
        )
        b2_res = _run_or_load_b2(
            sdir, ds, bundle, seed=seed, force=True,
            n_draws=16, l_lf_warm=2, l_lf_sample=4, thin_steps=2, warm_stages=(20, 20, 10),
        )
        p_res = _run_or_load_pro(
            sdir / "P_c1p00", ds, bundle, c_val=1.0, n_steps=100,
            checkpoints=(50, 100), eval_checkpoints=(100,),
            init_bank8=bank8, b1_adapted_precond=pre_b1, seed=seed,
            force=True, n_warmup_efp=20, n_draws_posthoc=16, l_lf_posthoc=4, thin_posthoc=2,
        )
        summary["scenarios"][scenario] = {
            "snr_vox": ds.snr_vox,
            "oracle_nll_test": ds.oracle_nll_test,
            "B1_nll_test": b1_res["nll_test"],
            "B2_nll_test": b2_res["nll_test"],
            "P_nll_test": p_res["posthoc_checkpoints"]["100"]["nll_test"],
            "P_D_fp": p_res["posthoc_checkpoints"]["100"]["D_fp"],
            "delta_det_dtype": str(d_det.dtype),
        }

    save_json(out_path, summary)
    _log(f"Smoke test PASSED and saved to {out_path.relative_to(REPO_ROOT)}")
    return summary


def run_phase0_benchmark(results_dir: Path, seed: int, force: bool = False) -> Dict[str, Any]:
    """Phase 0: Mixed-precision verification, SNR_vox audit, fwd vs vg ratio, timing & VRAM."""
    out_path = results_dir / "phase0_benchmark.json"
    if not force and out_path.exists():
        _log(f"[cache] Phase 0 benchmark already exists at {out_path.relative_to(REPO_ROOT)}")
        return load_json(out_path)

    _log("=== PHASE 0: MIXED-PRECISION, SNR_VOX, TIMING & VRAM BENCHMARK ===")
    hw = _hardware_info()

    # Verify SNR_vox on Seed 0 at 64^3 (§2.1 Unit Verification Note)
    ds64_d0 = generate_synthetic_dataset(64, scenario="D0", mask_type="Mask-Random", seed=seed)
    ds64_d1 = generate_synthetic_dataset(64, scenario="D1", mask_type="Mask-Random", seed=seed)
    ds64_d2 = generate_synthetic_dataset(64, scenario="D2", mask_type="Mask-Random", seed=seed)
    pm_vs_lpt_rms = float(np.sqrt(np.mean((ds64_d2.delta_true - ds64_d0.delta_true) ** 2)))
    snr_audit = {
        "M": 64,
        "sigma_nominal": ds64_d0.sigma,
        "snr_vox_1lpt": ds64_d0.snr_vox,
        "snr_vox_pm5": ds64_d2.snr_vox,
        "d1_mean_sigma_star_sq": float(np.mean(ds64_d1.sigma_true**2)),
        "d2_vs_1lpt_rms": pm_vs_lpt_rms,
        "in_target_range_0p4_to_1p5": bool(0.4 <= ds64_d0.snr_vox <= 1.5),
    }
    _log(
        f"  64^3 SNR_vox audit: 1LPT={ds64_d0.snr_vox:.4f}, PM5={ds64_d2.snr_vox:.4f}, "
        f"RMS(PM5-1LPT)={pm_vs_lpt_rms:.4f}, D1 mean var={snr_audit['d1_mean_sigma_star_sq']:.4f}"
    )

    grid_results: Dict[str, Any] = {}
    for M in (32, 64, 96, 128):
        ds = generate_synthetic_dataset(M, scenario="D1", mask_type="Mask-Random", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())
        precond = build_kaiser_precond(bundle, c_val=1.0)
        bank8 = kaiser_wiener_init_bank(jr.key(10 + M), bundle, n_particles=N_PARTICLES_EFP)
        q0 = ParamState(bank8.u_glob[0], bank8.xi[0])
        st0 = init_efp_state_safe(bundle, bank8, exec_mode=("vmap" if M <= 64 else "scan"))

        # Mixed-precision assertions (Rule 4)
        d_det, d_L = jax.jit(bundle.forward_1lpt)(q0)
        assert d_det.dtype == jnp.float32
        assert d_L.dtype == jnp.float32
        assert st0.s.dtype == jnp.float64
        assert st0.s_tail.dtype == jnp.float64
        assert st0.s_ema.dtype == jnp.float64
        assert st0.log_mu_bank.dtype == jnp.float64

        # Single-particle forward vs value_and_grad ratio (with clock warmup calls)
        fwd_jit = jax.jit(lambda q, s: bundle.potential_pro_with_ell(q, s, 1.0)[0])
        vg_jit = jax.jit(jax.value_and_grad(lambda q, s: bundle.potential_pro_with_ell(q, s, 1.0), has_aux=True))
        for _ in range(5):
            _ = fwd_jit(q0, st0.s).block_until_ready()
            (_, _), g_tmp = vg_jit(q0, st0.s)
            jax.block_until_ready(g_tmp.xi)

        n_rep = 25 if M <= 64 else 8
        t0 = time.perf_counter()
        for _ in range(n_rep):
            out = fwd_jit(q0, st0.s)
        jax.block_until_ready(out)
        ms_fwd_1 = 1000.0 * (time.perf_counter() - t0) / n_rep

        t0 = time.perf_counter()
        for _ in range(n_rep):
            (_, _), g_tmp = vg_jit(q0, st0.s)
        jax.block_until_ready(g_tmp.xi)
        ms_vg_1 = 1000.0 * (time.perf_counter() - t0) / n_rep
        vg_ratio = ms_vg_1 / max(ms_fwd_1, 1e-9)

        # Full N=8 outer EFP step benchmark via fused lax.scan (matching real run_efp throughput)
        step_one = _make_efp_particle_step(bundle, precond, c_val=1.0, l_lf=2)
        modes_to_test = ("vmap",) if M <= 64 else ("vmap", "map4", "scan")
        mode_timings: Dict[str, Any] = {}
        n_scan_bench = 25 if M <= 64 else 5
        for mode in modes_to_test:
            try:
                sb = _build_bank_transition(step_one, M, N_PARTICLES_EFP, exec_mode=mode)

                @jax.jit
                def _bench_scan(b0, s0):
                    def body(b, i):
                        bn, lmu, a = sb(b, jr.fold_in(jr.key(99), i), s0, jnp.float64(0.1))
                        return bn, a
                    return jax.lax.scan(body, b0, jnp.arange(n_scan_bench))

                bf, accs = _bench_scan(st0.bank, st0.s)
                jax.block_until_ready(accs)
                t0 = time.perf_counter()
                bf, accs = _bench_scan(st0.bank, st0.s)
                jax.block_until_ready(accs)
                ms_outer = 1000.0 * (time.perf_counter() - t0) / n_scan_bench
                mem = get_gpu_memory_stats_mb()
                mode_timings[mode] = {
                    "status": "ok",
                    "ms_per_outer_step": ms_outer,
                    "est_minutes_50k": (50_000.0 * ms_outer) / 60_000.0,
                    "est_minutes_100k": (100_000.0 * ms_outer) / 60_000.0,
                    "bytes_in_use_mb": mem["bytes_in_use_mb"],
                    "peak_gpu_mb": mem["peak_bytes_in_use_mb"],
                }
                _log(
                    f"  M={M:3d} ({mode:4s}): fwd1={ms_fwd_1:.2f}ms, vg1={ms_vg_1:.2f}ms "
                    f"(ratio={vg_ratio:.2f}x) | outer(N=8,L=2)={ms_outer:.2f}ms/step "
                    f"(50k={mode_timings[mode]['est_minutes_50k']:.1f}m, "
                    f"100k={mode_timings[mode]['est_minutes_100k']:.1f}m) "
                    f"| peakVRAM={mem['peak_bytes_in_use_mb']:.0f}MB"
                )
            except Exception as exc:
                mode_timings[mode] = {"status": "oom_or_error", "error": str(exc)[:200]}
                _log(f"  M={M:3d} ({mode:4s}): FAILED ({str(exc)[:100]})")

        grid_results[str(M)] = {
            "M": M,
            "k_dim": M**3 + 6,
            "delta_det_dtype": str(d_det.dtype),
            "dual_dtype": str(st0.s.dtype),
            "ms_fwd_single": ms_fwd_1,
            "ms_vg_single": ms_vg_1,
            "vg_to_fwd_ratio": vg_ratio,
            "modes": mode_timings,
        }

    # Recommend T_64_suite and T_128 based on measured timings (§7 Phase 2 & Phase 3)
    ms_64 = grid_results["64"]["modes"]["vmap"]["ms_per_outer_step"]
    est_64_100k_min = (100_000.0 * ms_64) / 60_000.0
    t64_suite = 100_000 if est_64_100k_min <= 15.0 else 50_000

    m128_modes = grid_results["128"]["modes"]
    ok_128 = [
        (m, info["ms_per_outer_step"])
        for m, info in m128_modes.items()
        if info.get("status") == "ok"
    ]
    if ok_128:
        best_128_mode, ms_128 = min(ok_128, key=lambda x: x[1])
        est_128_100k_hr = (100_000.0 * ms_128) / 3_600_000.0
        est_128_50k_hr = (50_000.0 * ms_128) / 3_600_000.0
        est_128_25k_hr = (25_000.0 * ms_128) / 3_600_000.0
        if est_128_100k_hr <= 1.8:
            tier3_M, t128_rec = 128, 100_000
        elif est_128_50k_hr <= 2.55:
            tier3_M, t128_rec = 128, 50_000
        elif est_128_25k_hr <= 2.55:
            tier3_M, t128_rec = 128, 25_000
        else:
            tier3_M, t128_rec = 96, 50_000
    else:
        best_128_mode, ms_128 = "none", float("nan")
        tier3_M, t128_rec = 96, 50_000

    payload = {
        "hardware": hw,
        "snr_audit_64": snr_audit,
        "grids": grid_results,
        "schedule_recommendation": {
            "t64_suite": t64_suite,
            "est_64_100k_min": est_64_100k_min,
            "tier3_M": tier3_M,
            "tier3_exec_mode": best_128_mode,
            "t128_recommended": t128_rec,
            "ms_128_best": ms_128,
        },
    }
    save_json(out_path, payload)
    _log(
        f"Phase 0 saved. Recommended T_64_suite={t64_suite}, Tier3 M={tier3_M} "
        f"(mode={best_128_mode}, T_128={t128_rec})"
    )
    return payload


# ---------------------------------------------------------------------------
# Phase 1: Tier 1 (32^3, k=32,774, Seed 0, N=8)
# ---------------------------------------------------------------------------


def run_phase1(results_dir: Path, seed: int, force: bool = False) -> Dict[str, Any]:
    """Phase 1: 32^3 sampler cross-check, c-sweep (T=30k) on D0/D1/D2, and T=100k horizon curve."""
    _log("=== PHASE 1: TIER 1 (32^3, k=32,774, Seed 0, N=8) ===")
    p1_dir = results_dir / "phase1_32"
    p1_dir.mkdir(parents=True, exist_ok=True)

    # --- 1A. Regularization Sweep (T=30,000) across D0, D1, D2 + B1, B2 ---
    sweep_sel_path = p1_dir / "c_sweep_selection.json"
    b1_artifacts: Dict[str, Tuple[Dict[str, Any], KaiserPrecond, ParamState]] = {}
    sweep_val_table: Dict[str, Dict[str, float]] = {"D0": {}, "D1": {}, "D2": {}}
    sweep_test_table: Dict[str, Dict[str, float]] = {"D0": {}, "D1": {}, "D2": {}}

    for scenario in ("D0", "D1", "D2"):
        _log(f"--- Phase 1B: 32^3 {scenario} Mask-Random (B1, B2, c-sweep T=30k) ---")
        sdir = p1_dir / f"{scenario}_mask_random"
        ds = generate_synthetic_dataset(32, scenario=scenario, mask_type="Mask-Random", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())

        b1_res, pre_b1, bank8 = _run_or_load_b1(sdir, ds, bundle, seed=seed, force=force)
        b1_artifacts[scenario] = (b1_res, pre_b1, bank8)
        _ = _run_or_load_b2(sdir, ds, bundle, seed=seed, force=force)

        for c_val in C_SWEEP_GRID:
            cdir = sdir / f"P_{_c_tag(c_val)}_30k"
            p_res = _run_or_load_pro(
                cdir,
                ds,
                bundle,
                c_val=c_val,
                n_steps=30_000,
                checkpoints=(10_000, 30_000),
                eval_checkpoints=(30_000,),
                init_bank8=bank8,
                b1_adapted_precond=pre_b1,
                seed=seed,
                init_label="b1_warm",
                force=force,
            )
            m30 = p_res["posthoc_checkpoints"]["30000"]
            sweep_val_table[scenario][f"{c_val:.2f}"] = float(m30["nll_val"])
            sweep_test_table[scenario][f"{c_val:.2f}"] = float(m30["nll_test"])

    # Select c* STRICTLY via I_val NLL on D1 and D2 (§4.3, §7 Phase 1)
    combined_val: Dict[str, float] = {}
    for c_val in C_SWEEP_GRID:
        ck = f"{c_val:.2f}"
        combined_val[ck] = 0.5 * (sweep_val_table["D1"][ck] + sweep_val_table["D2"][ck])
    best_ck = min(combined_val, key=lambda k: combined_val[k])
    c_star = float(best_ck)

    sel_payload = {
        "c_grid": list(C_SWEEP_GRID),
        "nll_val_by_scenario": sweep_val_table,
        "combined_val_nll_D1_D2": combined_val,
        "nll_test_by_scenario_posthoc_only": sweep_test_table,
        "c_star": c_star,
        "selection_criterion": "argmin mean(NLL_val(D1), NLL_val(D2)) at 32^3 T=30k (strictly I_val)",
        "d0_b1_nll_val": b1_artifacts["D0"][0]["nll_val"],
        "d0_b1_nll_test": b1_artifacts["D0"][0]["nll_test"],
    }
    save_json(sweep_sel_path, sel_payload)
    _log(
        f"  Selected c* = {c_star:.2f} strictly on I_val "
        f"(combined D1/D2 NLL_val: {combined_val})"
    )

    # --- 1A. Sampler Cross-Check on D1 (NUTS vs MAMS vs pHMC vs MCLMC on B1 & frozen P) ---
    xc_path = p1_dir / "sampler_crosscheck.json"
    if not force and xc_path.exists():
        _log(f"  [cache] Loaded sampler cross-check from {xc_path.relative_to(REPO_ROOT)}")
        xc_res = load_json(xc_path)
    else:
        _log("--- Phase 1A: 32^3 Sampler Cross-Check (NUTS vs MAMS vs pHMC vs MCLMC) ---")
        ds_d1 = generate_synthetic_dataset(32, scenario="D1", mask_type="Mask-Random", seed=seed)
        bundle_d1 = FieldLevelModelBundle(ds_d1.training_view())
        b1_res_d1, pre_b1_d1, bank8_d1 = b1_artifacts["D1"]
        bank4_d1 = ParamState(bank8_d1.u_glob[:N_CHAINS_POSTHOC], bank8_d1.xi[:N_CHAINS_POSTHOC])

        # Load frozen s_bar from D1 c=1.0 10k checkpoint for frozen P cross-check
        s_bar_10k_path = p1_dir / "D1_mask_random" / f"P_{_c_tag(1.0)}_30k" / "checkpoint_s_bar_10000.npy"
        s_bar_10k = np.load(s_bar_10k_path)
        s_bar_10k_j = jnp.asarray(s_bar_10k, dtype=jnp.float64)

        xc_res: Dict[str, Any] = {"M": 32, "scenario": "D1", "mask_type": "Mask-Random", "B1": {}, "P_frozen_10k": {}}
        xc_res["B1"]["pHMC"] = b1_res_d1

        pot_b1 = lambda q: bundle_d1.potential_b1_with_ell(q)[0]
        pot_p = lambda q: bundle_d1.potential_pro_with_ell(q, s_bar_10k_j, 1.0)[0]
        vg_p = jax.value_and_grad(pot_p)

        # Frozen P with pHMC
        warm_p = warmup_phmc(
            vg_p, bank4_d1, pre_b1_d1, 32, seed=seed + 777, l_lf=8,
            n_stage1=120, n_stage2=0, n_stage3=0, eps_init=0.15, adapt_global_mass=False,
        )
        xc_res["P_frozen_10k"]["pHMC"] = sample_phmc_streaming(
            bundle_d1, ds_d1, vg_p, warm_p.final_bank, pre_b1_d1, warm_p.eps,
            seed=seed + 778, l_lf=8, thin_steps=6, n_draws_total=S_DRAWS_POSTHOC,
            s_bar_for_fp=s_bar_10k, prior_vg_calls=warm_p.total_vg_calls,
            prior_wall_seconds=warm_p.wall_seconds,
        )

        for sname in ("NUTS", "MAMS", "MCLMC"):
            _log(f"    Cross-check {sname} on B1 (32^3 D1)...")
            xc_res["B1"][sname] = sample_blackjax_crosscheck(
                sname, bundle_d1, ds_d1, pot_b1, bank4_d1, pre_b1_d1,
                seed=seed + 800, n_warmup=150, n_draws_total=S_DRAWS_POSTHOC, thin_steps=2,
            )
            _log(
                f"      B1 {sname}: NLL_test={xc_res['B1'][sname]['nll_test']:.5f} "
                f"| maxRhat={xc_res['B1'][sname]['mcmc_diagnostics']['max_rhat']:.3f} "
                f"| minESS={xc_res['B1'][sname]['mcmc_diagnostics']['min_ess']:.1f} "
                f"| vg={xc_res['B1'][sname]['total_vg_calls']} "
                f"| {xc_res['B1'][sname]['wall_seconds']:.1f}s"
            )

            _log(f"    Cross-check {sname} on frozen P (32^3 D1)...")
            xc_res["P_frozen_10k"][sname] = sample_blackjax_crosscheck(
                sname, bundle_d1, ds_d1, pot_p, bank4_d1, pre_b1_d1,
                seed=seed + 850, n_warmup=150, n_draws_total=S_DRAWS_POSTHOC, thin_steps=2,
                s_bar_for_fp=s_bar_10k,
            )
            _log(
                f"      P  {sname}: NLL_test={xc_res['P_frozen_10k'][sname]['nll_test']:.5f} "
                f"| D_fp={xc_res['P_frozen_10k'][sname]['D_fp']:.3e} "
                f"| maxRhat={xc_res['P_frozen_10k'][sname]['mcmc_diagnostics']['max_rhat']:.3f} "
                f"| minESS={xc_res['P_frozen_10k'][sname]['mcmc_diagnostics']['min_ess']:.1f} "
                f"| {xc_res['P_frozen_10k'][sname]['wall_seconds']:.1f}s"
            )

        save_json(xc_path, xc_res)

    # --- 1C. 32^3 Long-Horizon Benchmark (T=100,000, checkpoints 10k/20k/50k/100k) ---
    c_long_list = sorted({1.00, c_star})
    for scenario in ("D1", "D2"):
        sdir = p1_dir / f"{scenario}_mask_random"
        ds = generate_synthetic_dataset(32, scenario=scenario, mask_type="Mask-Random", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())
        _, pre_b1, bank8 = b1_artifacts[scenario]

        for c_val in c_long_list:
            _log(f"--- Phase 1C: 32^3 Long-Horizon T=100k ({scenario}, c={c_val:.2f}) ---")
            _run_or_load_pro(
                sdir / f"P_{_c_tag(c_val)}_100k",
                ds,
                bundle,
                c_val=c_val,
                n_steps=100_000,
                checkpoints=(10_000, 20_000, 50_000, 100_000),
                eval_checkpoints=(10_000, 20_000, 50_000, 100_000),
                init_bank8=bank8,
                b1_adapted_precond=pre_b1,
                seed=seed,
                init_label="b1_warm",
                force=force,
            )

    _log("Phase 1 COMPLETE.")
    return sel_payload


# ---------------------------------------------------------------------------
# Phase 2: Tier 2 (64^3, k=262,150, Seed 0, N=8)
# ---------------------------------------------------------------------------


def _load_c_star(results_dir: Path, override: Optional[float] = None) -> float:
    if override is not None:
        return float(override)
    sel_path = results_dir / "phase1_32" / "c_sweep_selection.json"
    if sel_path.exists():
        return float(load_json(sel_path)["c_star"])
    return 1.0


def _disjoint_ckpts_for_horizon(n_steps: int) -> Tuple[int, ...]:
    """Return strictly disjoint tail-averaging checkpoints for a given horizon T."""
    if n_steps >= 100_000:
        return (10_000, 20_000, 50_000, n_steps)
    if n_steps >= 50_000:
        return (10_000, 20_000, n_steps)
    if n_steps >= 30_000:
        return (10_000, n_steps)
    if n_steps >= 20_000:
        return (10_000, n_steps)
    return (n_steps,)


def run_phase2(
    results_dir: Path,
    seed: int,
    force: bool = False,
    c_star_override: Optional[float] = None,
    t64_horizon_override: Optional[int] = None,
    t64_suite_override: Optional[int] = None,
) -> None:
    """Phase 2: 64^3 horizon test + full D0/D1/D2 & Mask-Block suite + init invariance."""
    _log("=== PHASE 2: TIER 2 (64^3, k=262,150, Seed 0, N=8) ===")
    p2_dir = results_dir / "phase2_64"
    p2_dir.mkdir(parents=True, exist_ok=True)
    c_star = _load_c_star(results_dir, override=c_star_override)

    # Check Phase 0 timing for T_64_suite unless overridden (e.g., 30k early-stopping rule)
    t64_suite = 50_000
    p0_path = results_dir / "phase0_benchmark.json"
    if p0_path.exists():
        t64_suite = int(load_json(p0_path)["schedule_recommendation"]["t64_suite"])
    if t64_suite_override is not None:
        t64_suite = int(t64_suite_override)
    t64_horizon = int(t64_horizon_override) if t64_horizon_override is not None else 100_000

    suite_ckpts = _disjoint_ckpts_for_horizon(t64_suite)
    horizon_ckpts = _disjoint_ckpts_for_horizon(t64_horizon)
    _log(
        f"  Using c* = {c_star:.2f}, T_64_horizon = {t64_horizon} (ckpts={horizon_ckpts}), "
        f"T_64_suite = {t64_suite} (ckpts={suite_ckpts})"
    )

    # --- 2A. Mask-Random Suite (D1 first for horizon curve, then D0 and D2) ---
    c_compare_list = sorted({1.00, c_star})
    d1_artifacts = None

    for scenario in ("D1", "D0", "D2"):
        _log(f"--- Phase 2: 64^3 {scenario} Mask-Random ---")
        sdir = p2_dir / f"{scenario}_mask_random"
        ds = generate_synthetic_dataset(64, scenario=scenario, mask_type="Mask-Random", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())

        b1_res, pre_b1, bank8 = _run_or_load_b1(sdir, ds, bundle, seed=seed, force=force)
        _ = _run_or_load_b2(sdir, ds, bundle, seed=seed, force=force)
        if scenario == "D1":
            d1_artifacts = (ds, bundle, pre_b1, bank8)

        for c_val in c_compare_list:
            is_d1_cstar = (scenario == "D1") and (abs(c_val - c_star) < 1e-6)
            if is_d1_cstar:
                _run_or_load_pro(
                    sdir / f"P_{_c_tag(c_val)}_{t64_horizon // 1000}k",
                    ds,
                    bundle,
                    c_val=c_val,
                    n_steps=t64_horizon,
                    checkpoints=horizon_ckpts,
                    eval_checkpoints=horizon_ckpts,
                    init_bank8=bank8,
                    b1_adapted_precond=pre_b1,
                    seed=seed,
                    init_label="b1_warm",
                    force=force,
                )
            else:
                eval_ck = suite_ckpts if scenario == "D1" else (t64_suite,)
                _run_or_load_pro(
                    sdir / f"P_{_c_tag(c_val)}_{t64_suite // 1000}k",
                    ds,
                    bundle,
                    c_val=c_val,
                    n_steps=t64_suite,
                    checkpoints=suite_ckpts,
                    eval_checkpoints=eval_ck,
                    init_bank8=bank8,
                    b1_adapted_precond=pre_b1,
                    seed=seed,
                    init_label="b1_warm",
                    force=force,
                )

    # --- 2B. Mask-Block Suite (D1 and D2: B1, B2, P(c=c*)) ---
    for scenario in ("D1", "D2"):
        _log(f"--- Phase 2: 64^3 {scenario} Mask-Block ---")
        sdir = p2_dir / f"{scenario}_mask_block"
        ds = generate_synthetic_dataset(64, scenario=scenario, mask_type="Mask-Block", seed=seed)
        bundle = FieldLevelModelBundle(ds.training_view())

        _, pre_b1, bank8 = _run_or_load_b1(sdir, ds, bundle, seed=seed, force=force)
        _ = _run_or_load_b2(sdir, ds, bundle, seed=seed, force=force)
        _run_or_load_pro(
            sdir / f"P_{_c_tag(c_star)}_{t64_suite // 1000}k",
            ds,
            bundle,
            c_val=c_star,
            n_steps=t64_suite,
            checkpoints=suite_ckpts,
            eval_checkpoints=(t64_suite,),
            init_bank8=bank8,
            b1_adapted_precond=pre_b1,
            seed=seed,
            init_label="b1_warm",
            force=force,
        )

    # --- 2C. Initialization Invariance Check on D1 (Mask-Random): random-prior & truth-jitter ---
    assert d1_artifacts is not None
    ds_d1, bundle_d1, pre_b1_d1, _ = d1_artifacts
    d1_dir = p2_dir / "D1_mask_random"
    t_init_check = min(t64_suite, 50_000)
    ck_init = _disjoint_ckpts_for_horizon(t_init_check)

    _log(f"--- Phase 2C: 64^3 D1 Init Invariance (dispersed-prior random init, T={t_init_check}) ---")
    rand_bank8 = prior_dispersed_init_bank(
        jr.key(3000 + seed), M=64, n_particles=N_PARTICLES_EFP, sigma=ds_d1.sigma
    )
    _run_or_load_pro(
        d1_dir / f"P_{_c_tag(c_star)}_{t_init_check // 1000}k_random_init",
        ds_d1,
        bundle_d1,
        c_val=c_star,
        n_steps=t_init_check,
        checkpoints=ck_init,
        eval_checkpoints=(t_init_check,),
        init_bank8=rand_bank8,
        b1_adapted_precond=pre_b1_d1,
        seed=seed + 11,
        init_label="random_prior",
        force=force,
    )

    _log(f"--- Phase 2C: 64^3 D1 Init Invariance (truth-jittered init, T={t_init_check}) ---")
    truth_bank8 = truth_jittered_init_bank(
        jr.key(4000 + seed), ds_d1.xi_true, n_particles=N_PARTICLES_EFP, sigma=ds_d1.sigma
    )
    _run_or_load_pro(
        d1_dir / f"P_{_c_tag(c_star)}_{t_init_check // 1000}k_truth_init",
        ds_d1,
        bundle_d1,
        c_val=c_star,
        n_steps=t_init_check,
        checkpoints=ck_init,
        eval_checkpoints=(t_init_check,),
        init_bank8=truth_bank8,
        b1_adapted_precond=pre_b1_d1,
        seed=seed + 22,
        init_label="truth_jitter",
        force=force,
    )

    _log("Phase 2 COMPLETE.")


# ---------------------------------------------------------------------------
# Phase 3: Tier 3 (128^3, k=2,097,158, Seed 0, N=8; 96^3 fallback only if OOM/too slow)
# ---------------------------------------------------------------------------


def run_phase3(
    results_dir: Path,
    seed: int,
    force: bool = False,
    c_star_override: Optional[float] = None,
    t128_override: Optional[int] = None,
    include_d2: bool = True,
    include_random_init: bool = False,
) -> None:
    """Phase 3: Million-parameter scale test at 128^3 (k=2,097,158, Seed 0, N=8)."""
    p0_path = results_dir / "phase0_benchmark.json"
    tier3_M = 128
    t128 = 50_000
    if p0_path.exists():
        rec = load_json(p0_path)["schedule_recommendation"]
        tier3_M = int(rec["tier3_M"])
        t128 = int(rec["t128_recommended"])
    if t128_override is not None:
        t128 = int(t128_override)

    c_star = _load_c_star(results_dir, override=c_star_override)
    if t128 == 100_000:
        ckpts = (20_000, 50_000, 100_000)
    elif t128 == 50_000:
        ckpts = (20_000, 50_000)
    elif t128 == 30_000:
        ckpts = (10_000, 30_000)
    else:
        ckpts = _disjoint_ckpts_for_horizon(t128)

    _log(
        f"=== PHASE 3: TIER 3 ({tier3_M}^3, k={tier3_M**3 + 6:,}, Seed 0, N=8, "
        f"T_128={t128}, checkpoints={ckpts}, c*={c_star:.2f}) ==="
    )
    p3_dir = results_dir / f"phase3_{tier3_M}"
    p3_dir.mkdir(parents=True, exist_ok=True)

    # --- 3A. Primary D1 (Mask-Random): B1, B2, P(warm), P(truth_init) [+ optional P(random_init)] ---
    d1_dir = p3_dir / "D1_mask_random"
    ds_d1 = generate_synthetic_dataset(tier3_M, scenario="D1", mask_type="Mask-Random", seed=seed)
    bundle_d1 = FieldLevelModelBundle(ds_d1.training_view())

    _, pre_b1, bank8 = _run_or_load_b1(
        d1_dir, ds_d1, bundle_d1, seed=seed, force=force, save_slice=True
    )
    _ = _run_or_load_b2(
        d1_dir, ds_d1, bundle_d1, seed=seed, force=force, save_slice=True
    )

    _run_or_load_pro(
        d1_dir / f"P_{_c_tag(c_star)}_{t128 // 1000}k",
        ds_d1,
        bundle_d1,
        c_val=c_star,
        n_steps=t128,
        checkpoints=ckpts,
        eval_checkpoints=ckpts,
        init_bank8=bank8,
        b1_adapted_precond=pre_b1,
        seed=seed,
        init_label="b1_warm",
        force=force,
        save_final_slice=True,
    )

    _log(f"--- Phase 3: {tier3_M}^3 D1 Truth-Jittered Init Check (T={t128}) ---")
    truth_bank8 = truth_jittered_init_bank(
        jr.key(5000 + seed), ds_d1.xi_true, n_particles=N_PARTICLES_EFP, sigma=ds_d1.sigma
    )
    _run_or_load_pro(
        d1_dir / f"P_{_c_tag(c_star)}_{t128 // 1000}k_truth_init",
        ds_d1,
        bundle_d1,
        c_val=c_star,
        n_steps=t128,
        checkpoints=ckpts,
        eval_checkpoints=(t128,),
        init_bank8=truth_bank8,
        b1_adapted_precond=pre_b1,
        seed=seed + 33,
        init_label="truth_jitter",
        force=force,
    )

    if include_random_init:
        _log(f"--- Phase 3: {tier3_M}^3 D1 Dispersed-Prior Random Init Check (T={t128}) ---")
        rand_bank8 = prior_dispersed_init_bank(
            jr.key(6000 + seed), M=tier3_M, n_particles=N_PARTICLES_EFP, sigma=ds_d1.sigma
        )
        _run_or_load_pro(
            d1_dir / f"P_{_c_tag(c_star)}_{t128 // 1000}k_random_init",
            ds_d1,
            bundle_d1,
            c_val=c_star,
            n_steps=t128,
            checkpoints=ckpts,
            eval_checkpoints=(t128,),
            init_bank8=rand_bank8,
            b1_adapted_precond=pre_b1,
            seed=seed + 44,
            init_label="random_prior",
            force=force,
        )

    # --- 3B. Optional D2 (Mask-Random) at 128^3 ---
    if include_d2:
        _log(f"--- Phase 3: {tier3_M}^3 D2 Mask-Random (B1, B2, P(c*)) ---")
        d2_dir = p3_dir / "D2_mask_random"
        ds_d2 = generate_synthetic_dataset(tier3_M, scenario="D2", mask_type="Mask-Random", seed=seed)
        bundle_d2 = FieldLevelModelBundle(ds_d2.training_view())

        _, pre_b1_d2, bank8_d2 = _run_or_load_b1(d2_dir, ds_d2, bundle_d2, seed=seed, force=force)
        _ = _run_or_load_b2(d2_dir, ds_d2, bundle_d2, seed=seed, force=force)
        _run_or_load_pro(
            d2_dir / f"P_{_c_tag(c_star)}_{t128 // 1000}k",
            ds_d2,
            bundle_d2,
            c_val=c_star,
            n_steps=t128,
            checkpoints=ckpts,
            eval_checkpoints=ckpts,
            init_bank8=bank8_d2,
            b1_adapted_precond=pre_b1_d2,
            seed=seed,
            init_label="b1_warm",
            force=force,
        )

    _log("Phase 3 COMPLETE.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Field-Level Cosmological PrO Experiments (Seed 0, N=8)."
    )
    parser.add_argument(
        "--phase",
        choices=("smoke", "phase0", "phase1", "phase2", "phase3", "all"),
        default="all",
        help="Execution phase to run.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (Rule 1: default 0).")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR_DEFAULT,
        help="Output directory for all artifacts (default: results/field_level_pro).",
    )
    parser.add_argument("--c-star", type=float, default=None, help="Optional override for c*.")
    parser.add_argument("--t64-horizon", type=int, default=None, help="Optional override for 64^3 D1 horizon T.")
    parser.add_argument("--t64-suite", type=int, default=None, help="Optional override for 64^3 suite T.")
    parser.add_argument("--t128", type=int, default=None, help="Optional override for T_128.")
    parser.add_argument("--skip-128-d2", action="store_true", help="Skip optional D2 run at 128^3.")
    parser.add_argument(
        "--include-128-random-init",
        action="store_true",
        help="Also run dispersed-prior random-init check at 128^3 D1.",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if cached results exist.")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    phases = (
        ("smoke", "phase0", "phase1", "phase2", "phase3")
        if args.phase == "all"
        else (args.phase,)
    )
    for ph in phases:
        if ph == "smoke":
            run_smoke_stage(args.results_dir, seed=args.seed, force=args.force)
        elif ph == "phase0":
            run_phase0_benchmark(args.results_dir, seed=args.seed, force=args.force)
        elif ph == "phase1":
            run_phase1(args.results_dir, seed=args.seed, force=args.force)
        elif ph == "phase2":
            run_phase2(
                args.results_dir,
                seed=args.seed,
                force=args.force,
                c_star_override=args.c_star,
                t64_horizon_override=args.t64_horizon,
                t64_suite_override=args.t64_suite,
            )
        elif ph == "phase3":
            run_phase3(
                args.results_dir,
                seed=args.seed,
                force=args.force,
                c_star_override=args.c_star,
                t128_override=args.t128,
                include_d2=not args.skip_128_d2,
                include_random_init=args.include_128_random_init,
            )


if __name__ == "__main__":
    main()
