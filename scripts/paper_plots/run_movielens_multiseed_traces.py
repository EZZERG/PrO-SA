#!/usr/bin/env python3
"""Multi-seed (seeds 0..4) MovieLens-1M (lambda = n) warmup-excluded online traces.

CRITICAL: Sets `XLA_FLAGS=""` + `configure_jax_movielens()` before importing JAX.
All outputs are saved atomically after EVERY single solver so no progress is lost on shutdown.

Stages (selectable via `--stage`):
  - `n1_and_n16` (default):
      * Phase A (~5 min): STRIDE (N=1, T=20k) across seeds 1..4 ->
        `results/paper_plots/movielens/lam1_5seed_traces_N1.json` (merges seed0)
      * Phase B (~3.6 h): N=16 all 4 solvers (MFLD, PP-Joint, STRIDE, PP-Bip) run SEED-BY-SEED
        (seed1 -> seed2 -> seed3 -> seed4) ->
        `results/paper_plots/movielens/lam1_5seed_traces_N16.json` (merges seed0)
  - `n4`: Optional seeds 1..4 of N=4 all 4 solvers (~58 min) ->
      `results/paper_plots/movielens/lam1_5seed_traces_N4.json` (merges seed0)
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import numpy as np

from paper_plots.run_movielens_missing import (
    BLOCK_SIZE,
    LAM_OVER_N,
    ML_DIR,
    T_ITERS,
    _json_default,
    _trace_mfld_N,
    _trace_pp_bip_N,
    _trace_pp_joint_N,
    _trace_stride_N,
)
from paper_plots.style import update_manifest
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.pt_efp import build_edges_for_prior
from run_movielens_v2_benchmark import fit_or_load_phase0_locked, seed_dir


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _refresh_movielens_plot() -> None:
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/paper_plots/plot_4b_movielens_trace_summary.py")],
            check=True,
            cwd=str(ROOT),
        )
    except Exception as exc:
        print(f"  [WARN] MovieLens plot refresh failed (non-fatal): {exc}", flush=True)


def _init_multiseed_file(out_path: Path, seed0_path: Path, N_val: int) -> Dict[str, Any]:
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "N": int(N_val),
            "T": T_ITERS,
            "lam_over_n": LAM_OVER_N,
            "block_size": BLOCK_SIZE,
            "seeds": {},
        }
    if "0" not in payload["seeds"] and seed0_path.exists():
        s0 = json.loads(seed0_path.read_text(encoding="utf-8"))
        payload["seeds"]["0"] = {
            "seed": 0,
            "solvers": s0["solvers"],
        }
        _atomic_write_json(out_path, payload)
        print(f"[INIT] Imported seed0 N={N_val} traces from {seed0_path.name}", flush=True)
    return payload


def _load_ml_seed_ctx(seed: int):
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    tr, _, te = build_edges_for_prior(ds, prior)
    z_ref = np.load(sdir / "lam1_matched_N16/efp_N16_T20k_outputs.npz")["z_bar"]
    return ds, prior, d_blend, tr, te, z_ref


def run_n1_and_n16(seeds: List[int]) -> None:
    out_n1 = ML_DIR / "lam1_5seed_traces_N1.json"
    out_n16 = ML_DIR / "lam1_5seed_traces_N16.json"
    p_n1 = _init_multiseed_file(out_n1, ML_DIR / "lam1_seed0_trace_N1.json", 1)
    p_n16 = _init_multiseed_file(out_n16, ML_DIR / "lam1_seed0_trace_N16.json", 16)

    # Phase A (~5 min): STRIDE (N=1) across seeds 1..4
    print(f"\n================ MOVIELENS 5-SEED STRIDE (N=1) TRACES (seeds={seeds}) ================", flush=True)
    for s in seeds:
        sk = str(s)
        if sk in p_n1["seeds"] and "stride" in p_n1["seeds"][sk].get("solvers", {}):
            print(f"  [SKIP] seed={s} N=1 stride already recorded.", flush=True)
            continue
        ds, prior, d_blend, tr, te, z_ref = _load_ml_seed_ctx(s)
        rec = _trace_stride_N(ds, prior, d_blend, tr, te, z_ref, N=1, seed=s)
        p_n1["seeds"].setdefault(sk, {"seed": int(s), "solvers": {}})["solvers"]["stride"] = rec
        _atomic_write_json(out_n1, p_n1)
        print(f"  [SAVED] ML seed={s} N=1 stride | wall={rec['wall_seconds']:.1f}s", flush=True)
        del ds, prior, d_blend, tr, te, z_ref
        jax.clear_caches()
        gc.collect()

    _refresh_movielens_plot()

    # Phase B (~53.5 min/seed): N=16 all 4 solvers SEED-BY-SEED
    print(f"\n================ MOVIELENS 5-SEED N=16 TRACES (seeds={seeds}) ================", flush=True)
    solver_order = [
        ("mfld", _trace_mfld_N),
        ("pp_joint", _trace_pp_joint_N),
        ("stride", _trace_stride_N),
        ("pp_bip", _trace_pp_bip_N),
    ]
    for s in seeds:
        sk = str(s)
        p_n16["seeds"].setdefault(sk, {"seed": int(s), "solvers": {}})
        missing = [(slug, fn) for slug, fn in solver_order if slug not in p_n16["seeds"][sk]["solvers"]]
        if not missing:
            print(f"  [SKIP] seed={s} N=16 all 4 solvers already recorded.", flush=True)
            continue
        ds, prior, d_blend, tr, te, z_ref = _load_ml_seed_ctx(s)
        for slug, fn in missing:
            print(f"\n--- [ML seed={s} N=16] Running {slug} ---", flush=True)
            rec = fn(ds, prior, d_blend, tr, te, z_ref, N=16, seed=s)
            p_n16["seeds"][sk]["solvers"][slug] = rec
            _atomic_write_json(out_n16, p_n16)
            print(f"  [SAVED] ML seed={s} N=16 {slug} | wall={rec['wall_seconds']:.1f}s", flush=True)
        del ds, prior, d_blend, tr, te, z_ref
        jax.clear_caches()
        gc.collect()
        _refresh_movielens_plot()

    update_manifest("datasets", "movielens_5seed_traces", {
        "n1": str(out_n1.relative_to(ROOT)),
        "n16": str(out_n16.relative_to(ROOT)),
        "seeds_n16": sorted(p_n16["seeds"].keys()),
    })


def run_n4(seeds: List[int]) -> None:
    out_n4 = ML_DIR / "lam1_5seed_traces_N4.json"
    p_n4 = _init_multiseed_file(out_n4, ML_DIR / "lam1_seed0_trace_N4.json", 4)
    solver_order = [
        ("mfld", _trace_mfld_N),
        ("pp_joint", _trace_pp_joint_N),
        ("stride", _trace_stride_N),
        ("pp_bip", _trace_pp_bip_N),
    ]
    print(f"\n================ MOVIELENS 5-SEED N=4 TRACES (seeds={seeds}) ================", flush=True)
    for s in seeds:
        sk = str(s)
        p_n4["seeds"].setdefault(sk, {"seed": int(s), "solvers": {}})
        missing = [(slug, fn) for slug, fn in solver_order if slug not in p_n4["seeds"][sk]["solvers"]]
        if not missing:
            print(f"  [SKIP] seed={s} N=4 all 4 solvers already recorded.", flush=True)
            continue
        ds, prior, d_blend, tr, te, z_ref = _load_ml_seed_ctx(s)
        for slug, fn in missing:
            print(f"\n--- [ML seed={s} N=4] Running {slug} ---", flush=True)
            rec = fn(ds, prior, d_blend, tr, te, z_ref, N=4, seed=s)
            p_n4["seeds"][sk]["solvers"][slug] = rec
            _atomic_write_json(out_n4, p_n4)
            print(f"  [SAVED] ML seed={s} N=4 {slug} | wall={rec['wall_seconds']:.1f}s", flush=True)
        del ds, prior, d_blend, tr, te, z_ref
        jax.clear_caches()
        gc.collect()
        _refresh_movielens_plot()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["n1_and_n16", "n4", "all"], default="n1_and_n16")
    parser.add_argument("--seeds", type=str, default="1,2,3,4")
    args = parser.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    t0 = time.perf_counter()

    if args.stage in ("n1_and_n16", "all"):
        run_n1_and_n16(seeds)
    if args.stage in ("n4", "all"):
        run_n4(seeds)

    print(f"\n[MOVIELENS MULTI-SEED STAGE '{args.stage}' DONE in {(time.perf_counter() - t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
