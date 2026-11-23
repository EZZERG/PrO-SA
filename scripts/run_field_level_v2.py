#!/usr/bin/env python3
"""Master phased & resumable experiment runner for Field-Level PrO vs Bayes Prototype Spec (v2).

Implements Sections 1-11 of `markdowns/field_level_pro_vs_bayes_prototype_spec_v2.md`:
  - Pre-flight measurements (§9) saved to `results/field_level_v2_proto/preflight_summary.json`
  - Tier 1 (32^3, default T = 100,000): 10 Bayes (MCLMC MN2) + 35 PrO (EFP P-bank + P-fresh)
  - Tier 2 (64^3, default T = 60,000): 10 Bayes (MCLMC MN2) + 17 PrO (EFP P-bank + P-fresh)
  - Optional §11 extensions (only when explicitly requested via CLI flag):
      --run-frozen-globals
      --run-tier2-pair2
      --run-extra-seeds
      --run-scale-memprobe
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# Must be imported before JAX to configure cuda_malloc_async & float64
import pro_efp.field_level.jax_setup  # noqa: F401
from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.field_level_v2.bayes_mclmc import MCLMCConfig, run_bayes_mclmc
from pro_efp.field_level_v2.efp_v2 import (
    EFPv2Config,
    PFreshConfig,
    init_efp_v2_state,
    run_efp_v2,
    sample_pfresh_phmc,
)
from pro_efp.field_level_v2.eval_v2 import (
    compute_paired_bootstrap_diff,
    compute_quintile_paired_diffs,
    save_global_draws_csv_and_npz,
)
from pro_efp.field_level_v2.model_v2 import (
    V2Dataset,
    V2ModelBundle,
    V2ParamState,
    build_v2_cell_dataset,
    build_v2_diag_precond,
    compute_preflight_summary,
    generate_master_realization,
    physical_to_u_glob_v2,
    sample_prior_bank_v2,
    scale_bayes_global_mass_for_c,
)

RESULTS_DIR_DEFAULT = REPO_ROOT / "results" / "field_level_v2_proto"
CELLS_ALL: Tuple[Tuple[str, str], ...] = (
    ("A", "D0"),
    ("A", "D1"),
    ("B", "D0"),
    ("B", "D1"),
    ("B", "D2"),
)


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


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_clean(data), f, indent=2)
    tmp.replace(path)


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _c_tag(c_val: float) -> str:
    return f"c{c_val:g}".replace(".", "p")


def _fit_bayes_cell(
    out_dir: Path,
    ds: V2Dataset,
    pair: int,
    seed: int,
    extra_4096: bool,
    mclmc_max_grads: int,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, np.ndarray]]:
    """Run (or load cached) B1/B2 MCLMC MN2 fit for one cell."""
    method = "B1" if pair == 1 else "B2"
    metrics_path = out_dir / "fit_metrics.json"
    nll_vox_path = out_dir / "nll_test_vox.npy"
    warm_path = out_dir / "warm_bank.npz"

    if metrics_path.exists() and nll_vox_path.exists() and warm_path.exists():
        m = _read_json(metrics_path)
        nll_vox = np.load(nll_vox_path)
        wb = dict(np.load(warm_path))
        print(
            f"[CACHE] M={ds.M} {ds.cell_name} {method}: NLL_test={m['nll_test']:.5f} "
            f"EEVPD={m['achieved_eevpd']:.2e} minESS={m['mcmc_diagnostics']['min_ess']:.1f} "
            f"maxRhat={m['mcmc_diagnostics']['max_rhat']:.3f} ({m['stop_reason']})",
            flush=True,
        )
        return m, nll_vox, wb

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = V2ModelBundle(ds.train_view, config_id=ds.config_id, pair=pair)
    cfg = MCLMCConfig(
        n_chains=4,
        max_total_grad_evals=int(mclmc_max_grads),
        n_draws_eval=512,
        n_draws_extra_check=4096 if extra_4096 else 0,
    )

    print(
        f"[START] M={ds.M} {ds.cell_name} {method} (k={bundle.active_dim:,}, seed={seed}, extra4096={extra_4096})",
        flush=True,
    )
    res = run_bayes_mclmc(bundle, ds, config=cfg, seed=seed, compute_crps_and_hdr=True)

    # Pop host arrays before JSON serialization
    nll_test_vox = res.pop("nll_test_vox")
    nll_val_vox = res.pop("nll_val_vox")
    phys_draws = res.pop("phys_draws")
    warm_ug = res.pop("warm_bank_u_glob")
    warm_uf = res.pop("warm_bank_u_field")
    extra_chk = res.pop("extra_draw_check")

    np.save(nll_vox_path, nll_test_vox)
    np.save(out_dir / "nll_val_vox.npy", nll_val_vox)
    save_global_draws_csv_and_npz(phys_draws, pair=pair, out_stem=out_dir / "global_draws")

    warm_dict = {
        "warm_bank_u_glob": warm_ug,
        "warm_bank_u_field": warm_uf,
        "var_glob_welford": np.asarray(res["var_glob_welford"], dtype=np.float64),
        "var_glob_prod": np.asarray(res["var_glob_prod"], dtype=np.float64),
    }
    np.savez(warm_path, **warm_dict)

    if extra_chk is not None:
        ext_vox = extra_chk.pop("nll_test_vox")
        ext_val_vox = extra_chk.pop("nll_val_vox")
        np.save(out_dir / "extra_4096_nll_test_vox.npy", ext_vox)
        np.save(out_dir / "extra_4096_nll_val_vox.npy", ext_val_vox)
        res["extra_draw_check_4096"] = extra_chk

    res["meta"] = {
        "M": ds.M,
        "config": ds.config_id,
        "scenario": ds.scenario,
        "cell": ds.cell_name,
        "pair": pair,
        "method": method,
        "c_val": None,
        "start": "kaiser_warm",
        "eval_source": method,
        "seed": seed,
    }
    _write_json_atomic(metrics_path, res)

    dg = res["mcmc_diagnostics"]
    print(
        f"[DONE ] M={ds.M} {ds.cell_name} {method}: NLL_test={res['nll_test']:.5f} "
        f"(oracle={ds.oracle_nll_test:.5f}) CRPS={res['crps']:.5f} HDR95={res['hdr95_cov']:.3f} "
        f"EEVPD={res['achieved_eevpd']:.2e} minESS={dg['min_ess']:.1f} maxRhat={dg['max_rhat']:.3f} "
        f"grads={res['total_grad_evals']:,} ({res['stop_reason']}) wall={res['wall_seconds']:.1f}s",
        flush=True,
    )
    return res, nll_test_vox, warm_dict


def _fit_pro_cell(
    out_dir: Path,
    ds: V2Dataset,
    pair: int,
    c_val: float,
    start_label: str,
    n_steps: int,
    seed: int,
    bayes_nll_test_vox: np.ndarray,
    bayes_warm: Optional[Dict[str, np.ndarray]],
    bayes_extra_4096_vox: Optional[np.ndarray],
    extra_4096: bool,
    pfresh_max_grads_pc: int,
    frozen_u_glob: Optional[np.ndarray] = None,
) -> None:
    """Run (or load cached) P1/P2 EFP + P-bank + P-fresh verification for one cell/c/start."""
    method = "P1" if pair == 1 else "P2"
    pbank_path = out_dir / "pbank_metrics.json"
    pfresh_path = out_dir / "pfresh_metrics.json"
    ckpt_path = out_dir / "efp_checkpoint.npz"

    if pbank_path.exists() and pfresh_path.exists():
        mb = _read_json(pbank_path)
        mf = _read_json(pfresh_path)
        print(
            f"[CACHE] M={ds.M} {ds.cell_name} {method} c={c_val:g} ({start_label}): "
            f"P-bank={mb['nll_test']:.5f} (d={mb['paired_vs_bayes']['mean_diff']:+.5f}), "
            f"P-fresh={mf['nll_test']:.5f} (d={mf['paired_vs_bayes']['mean_diff']:+.5f}, D_fp={mf['D_fp']:.2e})",
            flush=True,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = V2ModelBundle(
        ds.train_view,
        config_id=ds.config_id,
        pair=pair,
        frozen_u_glob=frozen_u_glob,
    )

    # Diagonal Fourier--Kaiser + global mass preconditioning (§6.2, NO cap on c)
    if start_label in ("b1_warm", "b2_warm", "frozen_globals") and bayes_warm is not None:
        m_glob_c = scale_bayes_global_mass_for_c(
            bayes_warm["var_glob_welford"], pair=pair, c_val=c_val
        )
        precond = build_v2_diag_precond(bundle, c_val=c_val, m_glob=m_glob_c)
        init_bank = V2ParamState(
            u_glob=jnp.broadcast_to(
                jnp.asarray(frozen_u_glob, dtype=jnp.float64)[None, :], (8, bundle.d_glob)
            )
            if frozen_u_glob is not None
            else jnp.asarray(bayes_warm["warm_bank_u_glob"], dtype=jnp.float64),
            u_field=jnp.asarray(bayes_warm["warm_bank_u_field"], dtype=jnp.float32),
        )
    elif start_label == "random_prior":
        precond = build_v2_diag_precond(bundle, c_val=c_val, m_glob=None)
        init_bank = sample_prior_bank_v2(bundle, n_particles=8, seed=seed + 313)
    else:
        raise ValueError(f"Unsupported start_label={start_label!r}")

    dt_test = ds.delta_true.reshape(-1)[np.flatnonzero(ds.mask_test.reshape(-1))].astype(np.float64)

    # --- Step A: EFP & P-bank ---
    if pbank_path.exists() and ckpt_path.exists():
        pbank_res = _read_json(pbank_path)
        s_bar_np = np.asarray(np.load(ckpt_path)["s_bar"], dtype=np.float64)
        print(
            f"[CACHE-EFP] M={ds.M} {ds.cell_name} {method} c={c_val:g} ({start_label}): "
            f"P-bank={pbank_res['nll_test']:.5f}, running P-fresh...",
            flush=True,
        )
    else:
        ecfg = EFPv2Config(
            c_val=float(c_val),
            n_steps=int(n_steps),
            n_particles=8,
            l_lf=2,
            log_every=1000,
            n_draws_bank=512,
            n_draws_bank_extra=4096 if extra_4096 else 0,
            exec_mode="auto",
        )
        print(
            f"[START-EFP] M={ds.M} {ds.cell_name} {method} c={c_val:g} ({start_label}, T={n_steps:,}, seed={seed})",
            flush=True,
        )
        pbank_res = run_efp_v2(
            bundle=bundle,
            dataset=ds,
            init_bank=init_bank,
            precond=precond,
            config=ecfg,
            seed=seed,
            checkpoint_path=ckpt_path,
            compute_crps_and_hdr=True,
        )
        s_bar_np = pbank_res.pop("s_bar")
        nll_test_vox = pbank_res.pop("nll_test_vox")
        nll_val_vox = pbank_res.pop("nll_val_vox")
        phys_draws = pbank_res.pop("phys_draws")
        extra_chk = pbank_res.pop("extra_draw_check")

        np.save(out_dir / "pbank_nll_test_vox.npy", nll_test_vox)
        np.save(out_dir / "pbank_nll_val_vox.npy", nll_val_vox)
        save_global_draws_csv_and_npz(phys_draws, pair=pair, out_stem=out_dir / "pbank_global_draws")

        paired = compute_paired_bootstrap_diff(nll_test_vox, bayes_nll_test_vox, n_resamples=2000, seed=42)
        paired_q = compute_quintile_paired_diffs(
            nll_test_vox, bayes_nll_test_vox, dt_test, n_resamples=2000, seed=142
        )
        pbank_res["paired_vs_bayes"] = paired
        pbank_res["paired_vs_bayes_quintiles"] = paired_q

        if extra_chk is not None:
            ext_vox = extra_chk.pop("nll_test_vox")
            ext_val_vox = extra_chk.pop("nll_val_vox")
            np.save(out_dir / "pbank_extra_4096_nll_test_vox.npy", ext_vox)
            np.save(out_dir / "pbank_extra_4096_nll_val_vox.npy", ext_val_vox)
            if bayes_extra_4096_vox is not None:
                extra_chk["paired_vs_bayes"] = compute_paired_bootstrap_diff(
                    ext_vox, bayes_extra_4096_vox, n_resamples=2000, seed=242
                )
            pbank_res["extra_draw_check_4096"] = extra_chk

        pbank_res["meta"] = {
            "M": ds.M,
            "config": ds.config_id,
            "scenario": ds.scenario,
            "cell": ds.cell_name,
            "pair": pair,
            "method": method,
            "c_val": float(c_val),
            "start": start_label,
            "eval_source": "P-bank",
            "seed": seed,
        }
        _write_json_atomic(pbank_path, pbank_res)
        print(
            f"[DONE -EFP] M={ds.M} {ds.cell_name} {method} c={c_val:g} ({start_label}): "
            f"P-bank NLL={pbank_res['nll_test']:.5f} diff={paired['mean_diff']:+.5f}+/-{paired['boot_se']:.5f} "
            f"eps={pbank_res['eps_frozen']:.4f} acc={pbank_res['mean_tail_accept']:.3f} "
            f"G_ema={pbank_res['final_G_ema']:.2e} wall={pbank_res['wall_seconds']:.1f}s ({pbank_res['ms_per_outer_step']:.2f}ms/st)",
            flush=True,
        )

    # --- Step B: Dedicated P-fresh independent chains targeting frozen E_{s_bar} ---
    fcfg = PFreshConfig(
        n_chains=4,
        max_grad_evals_per_chain=int(pfresh_max_grads_pc),
        eps_init=max(float(pbank_res.get("eps_frozen", 0.2)), 1.0e-3),
        n_draws_eval=512,
        n_draws_extra_check=4096 if extra_4096 else 0,
    )
    pfresh_res = sample_pfresh_phmc(
        bundle=bundle,
        dataset=ds,
        s_bar_f64=s_bar_np,
        c_val=float(c_val),
        precond_init=precond,
        config=fcfg,
        seed=seed,
        compute_crps_and_hdr=True,
    )
    nll_f_vox = pfresh_res.pop("nll_test_vox")
    nll_f_val_vox = pfresh_res.pop("nll_val_vox")
    phys_f = pfresh_res.pop("phys_draws")
    extra_f = pfresh_res.pop("extra_draw_check")

    np.save(out_dir / "pfresh_nll_test_vox.npy", nll_f_vox)
    np.save(out_dir / "pfresh_nll_val_vox.npy", nll_f_val_vox)
    save_global_draws_csv_and_npz(phys_f, pair=pair, out_stem=out_dir / "pfresh_global_draws")

    paired_f = compute_paired_bootstrap_diff(nll_f_vox, bayes_nll_test_vox, n_resamples=2000, seed=42)
    paired_fq = compute_quintile_paired_diffs(
        nll_f_vox, bayes_nll_test_vox, dt_test, n_resamples=2000, seed=142
    )
    pfresh_res["paired_vs_bayes"] = paired_f
    pfresh_res["paired_vs_bayes_quintiles"] = paired_fq
    pfresh_res["pbank_minus_pfresh_nll_test"] = float(pbank_res["nll_test"] - pfresh_res["nll_test"])

    if extra_f is not None:
        ext_vox = extra_f.pop("nll_test_vox")
        ext_val_vox = extra_f.pop("nll_val_vox")
        np.save(out_dir / "pfresh_extra_4096_nll_test_vox.npy", ext_vox)
        np.save(out_dir / "pfresh_extra_4096_nll_val_vox.npy", ext_val_vox)
        if bayes_extra_4096_vox is not None:
            extra_f["paired_vs_bayes"] = compute_paired_bootstrap_diff(
                ext_vox, bayes_extra_4096_vox, n_resamples=2000, seed=342
            )
        pfresh_res["extra_draw_check_4096"] = extra_f

    pfresh_res["meta"] = {
        "M": ds.M,
        "config": ds.config_id,
        "scenario": ds.scenario,
        "cell": ds.cell_name,
        "pair": pair,
        "method": method,
        "c_val": float(c_val),
        "start": start_label,
        "eval_source": "P-fresh",
        "seed": seed,
    }
    _write_json_atomic(pfresh_path, pfresh_res)
    dg = pfresh_res["mcmc_diagnostics"]
    print(
        f"[DONE -FR ] M={ds.M} {ds.cell_name} {method} c={c_val:g} ({start_label}): "
        f"P-fresh NLL={pfresh_res['nll_test']:.5f} diff={paired_f['mean_diff']:+.5f}+/-{paired_f['boot_se']:.5f} "
        f"D_fp={pfresh_res['D_fp']:.2e} minESS={dg['min_ess']:.1f} maxRhat={dg['max_rhat']:.3f} "
        f"({pfresh_res['stop_reason']}) wall={pfresh_res['wall_seconds']:.1f}s",
        flush=True,
    )


def run_tier(
    results_dir: Path,
    M: int,
    seed: int,
    n_steps: int,
    c_grid_p1: Tuple[float, ...],
    random_prior_cells: Tuple[str, ...],
    run_pair2_pro: bool,
    run_draw_check_4096: bool,
    mclmc_max_grads: int,
    pfresh_max_grads_pc: int,
    run_frozen_globals: bool = False,
) -> None:
    """Execute one complete grid tier (Tier 1 = 32^3 or Tier 2 = 64^3) for a given data seed."""
    tier_tag = f"tier1_{M}" if M == 32 else f"tier2_{M}"
    tier_dir = results_dir / f"seed{seed}" / tier_tag
    tier_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== {tier_tag.upper()} (seed={seed}, T={n_steps:,}) ====================", flush=True)
    master = generate_master_realization(M=M, seed=seed)

    for cfg_id, scen in CELLS_ALL:
        ds = build_v2_cell_dataset(master, cfg_id, scen)
        cell_dir = tier_dir / ds.cell_name
        is_4096_cell = run_draw_check_4096 and (ds.cell_name in ("A-D1", "B-D1"))

        # 1. Bayes Pair 1 (B1) and Pair 2 (B2)
        b1_m, b1_vox, b1_warm = _fit_bayes_cell(
            cell_dir / "B1_kaiser_warm", ds, pair=1, seed=seed,
            extra_4096=is_4096_cell, mclmc_max_grads=mclmc_max_grads,
        )
        b1_ext_vox = (
            np.load(cell_dir / "B1_kaiser_warm" / "extra_4096_nll_test_vox.npy")
            if (cell_dir / "B1_kaiser_warm" / "extra_4096_nll_test_vox.npy").exists()
            else None
        )

        b2_m, b2_vox, b2_warm = _fit_bayes_cell(
            cell_dir / "B2_kaiser_warm", ds, pair=2, seed=seed,
            extra_4096=is_4096_cell, mclmc_max_grads=mclmc_max_grads,
        )
        b2_ext_vox = (
            np.load(cell_dir / "B2_kaiser_warm" / "extra_4096_nll_test_vox.npy")
            if (cell_dir / "B2_kaiser_warm" / "extra_4096_nll_test_vox.npy").exists()
            else None
        )

        # 2. P1 (b1_warm) across c_grid_p1
        for c_val in c_grid_p1:
            do_4096 = is_4096_cell and abs(c_val - 1.0) < 1e-9
            _fit_pro_cell(
                out_dir=cell_dir / f"P1_{_c_tag(c_val)}_b1_warm",
                ds=ds,
                pair=1,
                c_val=c_val,
                start_label="b1_warm",
                n_steps=n_steps,
                seed=seed,
                bayes_nll_test_vox=b1_vox,
                bayes_warm=b1_warm,
                bayes_extra_4096_vox=b1_ext_vox if do_4096 else None,
                extra_4096=do_4096,
                pfresh_max_grads_pc=pfresh_max_grads_pc,
            )

        # 3. P1 (random_prior) at c = 1.0
        if ds.cell_name in random_prior_cells:
            _fit_pro_cell(
                out_dir=cell_dir / "P1_c1_random_prior",
                ds=ds,
                pair=1,
                c_val=1.0,
                start_label="random_prior",
                n_steps=n_steps,
                seed=seed,
                bayes_nll_test_vox=b1_vox,
                bayes_warm=None,
                bayes_extra_4096_vox=None,
                extra_4096=False,
                pfresh_max_grads_pc=pfresh_max_grads_pc,
            )

        # 4. P2 (b2_warm) at c = 1.0
        if run_pair2_pro:
            _fit_pro_cell(
                out_dir=cell_dir / "P2_c1_b2_warm",
                ds=ds,
                pair=2,
                c_val=1.0,
                start_label="b2_warm",
                n_steps=n_steps,
                seed=seed,
                bayes_nll_test_vox=b2_vox,
                bayes_warm=b2_warm,
                bayes_extra_4096_vox=b2_ext_vox if is_4096_cell else None,
                extra_4096=is_4096_cell,
                pfresh_max_grads_pc=pfresh_max_grads_pc,
            )

        # 5. Optional §11 --run-frozen-globals (P1 with 6 globals frozen at B1 posterior mean)
        if run_frozen_globals and M == 32 and ds.cell_name in ("A-D0", "A-D1"):
            gm = b1_m["global_marginals"]
            b1_mean_phys = {k: gm[k]["mean"] for k in ("Omega_m", "sigma8", "b1", "b2", "bs2", "bn2")}
            u_frozen = physical_to_u_glob_v2(b1_mean_phys, pair=1)
            _fit_pro_cell(
                out_dir=cell_dir / "P1_c1_frozen_globals",
                ds=ds,
                pair=1,
                c_val=1.0,
                start_label="frozen_globals",
                n_steps=n_steps,
                seed=seed,
                bayes_nll_test_vox=b1_vox,
                bayes_warm=b1_warm,
                bayes_extra_4096_vox=None,
                extra_4096=False,
                pfresh_max_grads_pc=pfresh_max_grads_pc,
                frozen_u_glob=u_frozen,
            )


def run_scale_memprobe_192(results_dir: Path, seed: int = 0) -> Dict[str, Any]:
    """Optional §11 probe: Peak VRAM & single-step timing at 192^3 in Config B (N=8 scan)."""
    print("\n==================== SCALE MEMPROBE: 192^3 Config B (N=8 scan) ====================", flush=True)
    M = 192
    master = generate_master_realization(M=M, seed=seed)
    ds = build_v2_cell_dataset(master, "B", "D1")
    bundle = V2ModelBundle(ds.train_view, config_id="B", pair=1)
    precond = build_v2_diag_precond(bundle, c_val=1.0)
    init_bank = sample_prior_bank_v2(bundle, n_particles=8, seed=seed)

    cfg = EFPv2Config(c_val=1.0, n_steps=10, log_every=5, n_draws_bank=8, exec_mode="scan")
    t0 = time.perf_counter()
    # Warmup compile (2 steps) + timed 10 steps
    _ = run_efp_v2(bundle, ds, init_bank, precond, EFPv2Config(c_val=1.0, n_steps=2, log_every=2, n_draws_bank=8, exec_mode="scan"), seed=seed, compute_crps_and_hdr=False)
    t_compile = time.perf_counter() - t0

    t1 = time.perf_counter()
    res = run_efp_v2(bundle, ds, init_bank, precond, cfg, seed=seed + 1, compute_crps_and_hdr=False)
    dt = time.perf_counter() - t1
    mem = get_gpu_memory_stats_mb()
    out = {
        "M": M,
        "config": "B",
        "k_modes": int(bundle.k_modes),
        "active_dim_k": int(bundle.active_dim),
        "n_particles": 8,
        "exec_mode": "scan",
        "compile_plus_2_steps_s": float(t_compile),
        "ms_per_outer_step": 1000.0 * dt / 10.0,
        "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
        "bytes_in_use_mb": float(mem["bytes_in_use_mb"]),
    }
    _write_json_atomic(results_dir / "scale_memprobe_192_B.json", out)
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Field-Level PrO vs Bayes Prototype Spec v2 Runner.")
    parser.add_argument(
        "--tier",
        choices=("preflight", "tier1", "tier2", "all"),
        default="all",
        help="Execution stage.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--t32", type=int, default=100_000, help="Tier 1 (32^3) EFP outer steps.")
    parser.add_argument("--t64", type=int, default=60_000, help="Tier 2 (64^3) EFP outer steps.")
    parser.add_argument("--mclmc-max-grads", type=int, default=1_000_000)
    parser.add_argument("--pfresh-max-grads-pc", type=int, default=100_000)
    # Optional §11 extensions (only executed when explicitly passed)
    parser.add_argument("--run-frozen-globals", action="store_true")
    parser.add_argument("--run-tier2-pair2", action="store_true")
    parser.add_argument("--run-extra-seeds", action="store_true")
    parser.add_argument("--run-scale-memprobe", action="store_true")
    args = parser.parse_args()

    rdir = args.results_dir
    rdir.mkdir(parents=True, exist_ok=True)

    # Always run and record Section 9 pre-flight measurements before any fit
    pf = compute_preflight_summary(grids=(32, 64), seed=args.seed)
    _write_json_atomic(rdir / "preflight_summary.json", pf)
    print("=== Pre-Flight Summary (§9) ===", flush=True)
    for row in pf["rows"]:
        print(
            f"  M={row['M']:2d} Config {row['config']}: k_modes={row['k_modes']:7,d} "
            f"k_P1={row['k_pair1']:7,d} rho={row['rho_pair1']:.4f} "
            f"Var(delta_det)={row['var_delta_det_truth']:.5f} "
            f"Var(D2_resid)={row['var_d2_high_k_residual']}",
            flush=True,
        )

    if args.run_scale_memprobe:
        run_scale_memprobe_192(rdir, seed=args.seed)

    if args.tier == "preflight":
        return

    if args.tier in ("tier1", "all"):
        run_tier(
            results_dir=rdir,
            M=32,
            seed=args.seed,
            n_steps=args.t32,
            c_grid_p1=(0.1, 0.5, 1.0, 2.0, 32.0),
            random_prior_cells=("A-D0", "A-D1", "B-D0", "B-D1", "B-D2"),
            run_pair2_pro=True,
            run_draw_check_4096=True,
            mclmc_max_grads=args.mclmc_max_grads,
            pfresh_max_grads_pc=args.pfresh_max_grads_pc,
            run_frozen_globals=args.run_frozen_globals,
        )
        if args.run_extra_seeds:
            for extra_s in (1, 2):
                pf_s = compute_preflight_summary(grids=(32,), seed=extra_s)
                _write_json_atomic(rdir / f"preflight_summary_seed{extra_s}.json", pf_s)
                run_tier(
                    results_dir=rdir,
                    M=32,
                    seed=extra_s,
                    n_steps=args.t32,
                    c_grid_p1=(1.0,),
                    random_prior_cells=("A-D0", "A-D1", "B-D0", "B-D1", "B-D2"),
                    run_pair2_pro=True,
                    run_draw_check_4096=False,
                    mclmc_max_grads=args.mclmc_max_grads,
                    pfresh_max_grads_pc=args.pfresh_max_grads_pc,
                    run_frozen_globals=False,
                )

    if args.tier in ("tier2", "all"):
        run_tier(
            results_dir=rdir,
            M=64,
            seed=args.seed,
            n_steps=args.t64,
            c_grid_p1=(0.1, 1.0, 32.0),
            random_prior_cells=("A-D1", "B-D1"),
            run_pair2_pro=args.run_tier2_pair2,
            run_draw_check_4096=False,
            mclmc_max_grads=args.mclmc_max_grads,
            pfresh_max_grads_pc=args.pfresh_max_grads_pc,
            run_frozen_globals=False,
        )

    print(f"\nALL REQUESTED V2 TIERS COMPLETE under {rdir}", flush=True)


if __name__ == "__main__":
    main()
