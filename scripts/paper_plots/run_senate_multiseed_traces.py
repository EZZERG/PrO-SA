#!/usr/bin/env python3
"""Multi-seed (seeds 0..4) Senate Roll-Call (106th Congress, lambda = n) online traces & tilt Q_{z_bar} certs.

Uses `pro_efp.config` defaults (DO NOT override `XLA_FLAGS=""` on Roll-Call).
All outputs are written atomically after EVERY single solver/target so no progress is ever lost.

Stages (selectable via `--stage`):
  - `traces`: Seeds 1..4 online NLL traces (reusing seed0 from `senate_seed0_online_traces.json`) for:
      * STRIDE (Block, N=1, T=20k)
      * N=16 all 4 solvers (STRIDE Block, MFLD, PP-MCMC Joint, PP-MCMC Block), run seed-by-seed
    Saves to `results/paper_plots/rollcall/senate_5seed_online_traces.json`.
  - `certs`: Seeds 1..4 endpoint tilt Q_{z_bar} certifications (reusing seed0 from
    `senate_seed0_qz_certs.json`) via lighter tempered Block-NRPT (`K=2, R=44, keep=1000`, ~3 min/target)
    for STRIDE (N=1), STRIDE (N=16), MFLD (N=16), PP-Joint (N=16), PP-Block (N=16).
    Saves to `results/paper_plots/rollcall/senate_5seed_qz_certs.json`.
  - `traces_n4`: Optional seeds 0..4 online NLL traces for N=4 (all 4 solvers).
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import pro_efp.config  # noqa: F401
import jax
import numpy as np

from paper_plots.style import DATA_ROOT, update_manifest
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.block_gibbs import BlockNRPTConfig, run_qz_block_nrpt
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.efp_block import BlockEFPConfig, run_block_efp
from pro_efp.rollcall.eval import compute_test_metrics
from pro_efp.rollcall.ps_mcmc import (
    PSMCMCBlockConfig,
    PSMCMCJointConfig,
    run_ps_mcmc_block,
    run_ps_mcmc_joint,
)
from pro_efp.rollcall.solvers import MFLDConfig, run_mfld

RC_DIR = DATA_ROOT / "rollcall"
RC_DIR.mkdir(parents=True, exist_ok=True)
MS_ROOT = ROOT / "results/rollcall_multiseed/senate_bpv1p0"

MFLD_EPS_SENATE = 0.2674574587690604
BLK_EVERY = 2
HMC_L = 8


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _load_seed_context(seed: int):
    sdir = MS_ROOT / f"seed{seed}"
    ds = load_rollcall_dataset(chamber="senate", seed=seed)
    ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=seed)
    ideal2d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_2d", d=2, bpv=1.0, seed=seed)
    m_inv = ideal1d["M_inv"]
    ref_nll = -ideal1d["log_p_true_test"]
    ideal_pool = select_distinct_ideal1d_draws(ideal1d, n_draws=400, offset=0)
    return sdir, ds, ideal1d, ideal2d, m_inv, ref_nll, ideal_pool


def _refresh_senate_plot() -> None:
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/paper_plots/plot_4a_rollcall_trace_summary.py"), "--chamber", "senate"],
            check=True,
            cwd=str(ROOT),
        )
    except Exception as exc:
        print(f"  [WARN] Plot refresh failed (non-fatal): {exc}", flush=True)


def _init_5seed_traces_payload(out_path: Path) -> Dict[str, Any]:
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {"chamber": "senate", "lam_rule": "n", "seeds": {}}

    # Seed 0: copy existing curated seed0 traces once if missing
    if "0" not in payload["seeds"]:
        s0_path = RC_DIR / "senate_seed0_online_traces.json"
        if s0_path.exists():
            s0 = json.loads(s0_path.read_text(encoding="utf-8"))
            payload["seeds"]["0"] = {
                "seed": 0,
                "lam": s0["lam"],
                "n_train": s0["n_train"],
                "n_test": s0["n_test"],
                "refs": s0["refs"],
                "solvers": s0["solvers"],
            }
            _atomic_write_json(out_path, payload)
            print(f"[INIT] Imported seed0 traces from {s0_path.name}", flush=True)
    return payload


def _run_one_solver(seed: int, ds, ideal1d, m_inv, kind: str, N_val: int, T_val: int = 20_000) -> Dict[str, Any]:
    init_N = select_distinct_ideal1d_draws(ideal1d, n_draws=N_val, offset=0)
    t0 = time.perf_counter()
    if kind == "stride_block":
        cfg = BlockEFPConfig(
            n_particles=N_val,
            n_iters=T_val,
            n_cont_iters=0,
            short_avg_window=2_000,
            block_every=BLK_EVERY,
            hmc_leapfrog=HMC_L,
            z_floor=1e-3,
            lam_ramp_start=0.30,
            lam_ramp_frac=0.20,
            gain_a=2.0,
            gain_b=500.0,
            gain_power=1.0,
            particle_block=min(N_val, 8),
            log_every=max(4_000, T_val // 5),
            seed=seed,
        )
        res = run_block_efp(ds, init_N, m_inv, config=cfg, record_online_trace=True)
        ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
    elif kind == "mfld":
        cfg = MFLDConfig(
            n_particles=N_val,
            n_iters=T_val,
            item_prec=1.0,
            lam_scale=1.0,
            chunk_size=100,
            log_every=max(4_000, T_val // 5),
            particle_block=min(N_val, 8),
            seed=seed,
        )
        res = run_mfld(ds, init_N, m_inv, eps_alg1=MFLD_EPS_SENATE, config=cfg, record_online_trace=True)
        ens_nll = float(-np.mean(res["log_p_true_test"]))
    elif kind == "pp_joint":
        cfg = PSMCMCJointConfig(
            n_particles=N_val,
            n_iters=T_val,
            lam_scale=1.0,
            hmc_leapfrog=HMC_L,
            item_prec=1.0,
            particle_block=min(N_val, 8),
            log_every=max(4_000, T_val // 5),
            seed=seed,
        )
        res = run_ps_mcmc_joint(ds, init_N, m_inv, config=cfg, record_online_trace=True)
        ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
    elif kind == "pp_block":
        cfg = PSMCMCBlockConfig(
            n_particles=N_val,
            n_sweeps=T_val,
            lam_scale=1.0,
            block_every=BLK_EVERY,
            hmc_leapfrog=HMC_L,
            item_prec=1.0,
            log_every=max(4_000, T_val // 5),
            seed=seed,
        )
        res = run_ps_mcmc_block(ds, init_N, m_inv, config=cfg, record_online_trace=True)
        ens_nll = float(-np.mean(res["bank_log_p_true_test"]))
    else:
        raise ValueError(f"Unknown solver kind: {kind}")

    wall = float(res.get("wall_seconds", time.perf_counter() - t0))
    gpu_wall = float(res.get("gpu_wall_seconds", wall))
    trace = res["online_trace"]
    del res
    jax.clear_caches()
    gc.collect()
    return {
        "kind": kind,
        "N": int(N_val),
        "T": int(T_val),
        "wall_seconds": wall,
        "gpu_wall_seconds": gpu_wall,
        "final_ens_nll": ens_nll,
        "trace": trace,
    }


def run_traces_stage(seeds: List[int], *, include_n4: bool = False) -> None:
    print(f"\n================ SENATE 5-SEED ONLINE TRACES (seeds={seeds}, include_n4={include_n4}) ================", flush=True)
    out_path = RC_DIR / "senate_5seed_online_traces.json"
    payload = _init_5seed_traces_payload(out_path)

    # Ensure per-seed shell records exist
    ctx_cache: Dict[int, Any] = {}
    for s in seeds:
        sk = str(s)
        if sk not in payload["seeds"]:
            sdir, ds, ideal1d, ideal2d, m_inv, ref_nll, ideal_pool = _load_seed_context(s)
            ctx_cache[s] = (sdir, ds, ideal1d, ideal2d, m_inv, ref_nll, ideal_pool)
            payload["seeds"][sk] = {
                "seed": int(s),
                "lam": float(ds.n_train),
                "n_train": int(ds.n_train),
                "n_test": int(ds.n_test),
                "refs": {
                    "ideal_1d_nll": float(np.mean(ref_nll)),
                    "ideal_2d_nll": float(-np.mean(ideal2d["log_p_true_test"])),
                },
                "solvers": {},
            }
            _atomic_write_json(out_path, payload)

    def _get_ctx(s: int):
        if s not in ctx_cache:
            ctx_cache[s] = _load_seed_context(s)
        return ctx_cache[s]

    if not include_n4:
        # Phase A (~1.8 min): STRIDE (N=1) across all requested seeds first
        for s in seeds:
            sk = str(s)
            slug = "stride_block_N1_T20k"
            if slug in payload["seeds"][sk]["solvers"]:
                print(f"  [SKIP] seed={s} {slug} already recorded.", flush=True)
                continue
            _, ds, ideal1d, _, m_inv, _, _ = _get_ctx(s)
            print(f"\n--- [Senate seed={s}] Running {slug} ---", flush=True)
            rec = _run_one_solver(s, ds, ideal1d, m_inv, "stride_block", 1, 20_000)
            rec["slug"] = slug
            payload["seeds"][sk]["solvers"][slug] = rec
            _atomic_write_json(out_path, payload)
            print(f"  [SAVED] seed={s} {slug} | gpu_wall={rec['gpu_wall_seconds']:.1f}s | nll={rec['final_ens_nll']:.5f}", flush=True)

        # Phase B (~23.5 min/seed): N=16 all 4 solvers SEED-BY-SEED so partial progress always has full seeds
        jobs_n16: List[Tuple[str, str, int]] = [
            ("mfld_N16_T20k", "mfld", 16),
            ("pp_joint_N16_T20k", "pp_joint", 16),
            ("stride_block_N16_T20k", "stride_block", 16),
            ("pp_block_N16_T20k", "pp_block", 16),
        ]
        for s in seeds:
            sk = str(s)
            did_any = False
            for slug, kind, n_val in jobs_n16:
                if slug in payload["seeds"][sk]["solvers"]:
                    print(f"  [SKIP] seed={s} {slug} already recorded.", flush=True)
                    continue
                _, ds, ideal1d, _, m_inv, _, _ = _get_ctx(s)
                print(f"\n--- [Senate seed={s}] Running {slug} ---", flush=True)
                rec = _run_one_solver(s, ds, ideal1d, m_inv, kind, n_val, 20_000)
                rec["slug"] = slug
                payload["seeds"][sk]["solvers"][slug] = rec
                _atomic_write_json(out_path, payload)
                did_any = True
                print(f"  [SAVED] seed={s} {slug} | gpu_wall={rec['gpu_wall_seconds']:.1f}s | nll={rec['final_ens_nll']:.5f}", flush=True)
            if did_any:
                _refresh_senate_plot()
    else:
        # Optional N=4 traces across seeds 0..4 (~6.1 min/seed)
        jobs_n4: List[Tuple[str, str, int]] = [
            ("mfld_N4_T20k", "mfld", 4),
            ("pp_joint_N4_T20k", "pp_joint", 4),
            ("stride_block_N4_T20k", "stride_block", 4),
            ("pp_block_N4_T20k", "pp_block", 4),
        ]
        for s in seeds:
            sk = str(s)
            for slug, kind, n_val in jobs_n4:
                if slug in payload["seeds"][sk]["solvers"]:
                    print(f"  [SKIP] seed={s} {slug} already recorded.", flush=True)
                    continue
                _, ds, ideal1d, _, m_inv, _, _ = _get_ctx(s)
                print(f"\n--- [Senate seed={s}] Running {slug} ---", flush=True)
                rec = _run_one_solver(s, ds, ideal1d, m_inv, kind, n_val, 20_000)
                rec["slug"] = slug
                payload["seeds"][sk]["solvers"][slug] = rec
                _atomic_write_json(out_path, payload)
                print(f"  [SAVED] seed={s} {slug} | gpu_wall={rec['gpu_wall_seconds']:.1f}s | nll={rec['final_ens_nll']:.5f}", flush=True)

    update_manifest("datasets", "senate_5seed_traces", {
        "path": str(out_path.relative_to(ROOT)),
        "seeds": sorted(payload["seeds"].keys()),
    })


def run_certs_stage(seeds: List[int]) -> None:
    """Lighter tempered Block-NRPT (K=2, R=44, keep=1000, ~3 min/target) across seeds 1..4."""
    print(f"\n================ SENATE 5-SEED ENDPOINT TILT Q_z CERTS (seeds={seeds}) ================", flush=True)
    out_path = RC_DIR / "senate_5seed_qz_certs.json"
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {"chamber": "senate", "certifier": "Block-NRPT (seed0: K=4 keep=3000; seeds1-4: K=2 keep=1000)", "seeds": {}}

    # Seed 0: reuse existing gold-standard certifications
    if "0" not in payload["seeds"]:
        s0_cert = RC_DIR / "senate_seed0_qz_certs.json"
        if s0_cert.exists():
            payload["seeds"]["0"] = json.loads(s0_cert.read_text(encoding="utf-8"))
            _atomic_write_json(out_path, payload)
            print(f"[INIT] Imported seed0 certs from {s0_cert.name}", flush=True)

    targets = [
        ("stride_block_N1_T20k", "stride_N1_T20k"),
        ("stride_block_N16_T20k", "stride_N16_T20k"),
        ("mfld_N16_T20k", "mfld_N16_T20k"),
        ("pp_joint_N16_T20k", "pp_joint_N16_T20k"),
        ("pp_block_N16_T20k", "pp_block_N16_T20k"),
    ]

    for s in seeds:
        sk = str(s)
        if sk not in payload["seeds"]:
            payload["seeds"][sk] = {}
        sdir, ds, ideal1d, _, _, ref_nll, ideal_pool = _load_seed_context(s)
        stage1 = json.loads((sdir / "stage1_summary.json").read_text(encoding="utf-8"))
        cdir = sdir / "stage2_cert_light"
        cdir.mkdir(parents=True, exist_ok=True)
        did_any = False

        for cert_key, s1_slug in targets:
            if cert_key in payload["seeds"][sk]:
                print(f"  [SKIP] seed={s} {cert_key} already certified.", flush=True)
                continue
            npz_p = sdir / f"{s1_slug}.npz"
            if not npz_p.exists():
                print(f"  [WARN] Missing {npz_p}; skipping.", flush=True)
                continue
            d = np.load(npz_p)
            log_z = d["log_z_bar_obs"] if "log_z_bar_obs" in d else d["log_z_obs"]

            c_json = cdir / f"{s1_slug}_cert.json"
            if c_json.exists():
                res_meta = json.loads(c_json.read_text(encoding="utf-8"))
                print(f"  [LOAD CACHED] seed={s} {c_json.name}", flush=True)
            else:
                print(f"\n--- [Senate cert seed={s}] Certifying {cert_key} (K=2, R=44, keep=1000) ---", flush=True)
                cfg = BlockNRPTConfig(
                    n_replicates=2,
                    n_temps=44,
                    tau_min=0.30,
                    n_adapt_rounds=3,
                    n_adapt_steps_per_round=100,
                    n_warmup_equil=200,
                    n_keep=1_000,
                    rung_block=4,
                    item_prec=1.0,
                    lam_scale=1.0,
                    z_floor=1e-3,
                    seed=s,
                )
                res = run_qz_block_nrpt(
                    ds, log_z, config=cfg, init_draws_pool=ideal_pool,
                    ref_nll_ideal1d=ref_nll, label=f"Block-NRPT-light (s{s}/{cert_key})",
                )
                res_meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
                _atomic_write_json(c_json, res_meta)
                del res
                jax.clear_caches()
                gc.collect()

            s1_m = stage1["methods"].get(s1_slug, {})
            ens_nll = float(s1_m.get("cloud", {}).get("nll", float("nan")))
            ens_ece = float(s1_m.get("cloud", {}).get("ece_20", float("nan")))
            wall_s = float(s1_m.get("wall_seconds", float("nan")))
            payload["seeds"][sk][cert_key] = {
                "seed": int(s),
                "qz_nll": float(res_meta["nll"]),
                "qz_ece": float(res_meta.get("ece", float("nan"))),
                "qz_brier": float(res_meta.get("brier", float("nan"))),
                "gap_plugin": float(res_meta["gap_plugin"]),
                "gap_split": float(res_meta.get("gap_split_prod", float("nan"))),
                "gap_bias_corrected": float(res_meta.get("gap_bias_corrected", float("nan"))),
                "gap_se": float(res_meta.get("gap_jk_se", float("nan"))),
                "rhat_logq": float(res_meta.get("rhat_logq", float("nan"))),
                "ess_logq": float(res_meta.get("ess_logq", float("nan"))),
                "max_rhat_inv": float(res_meta.get("max_rhat_inv", float("nan"))),
                "med_ess_inv": float(res_meta.get("med_ess_inv", float("nan"))),
                "total_round_trips": int(res_meta.get("total_round_trips", 0)),
                "ens_nll": ens_nll,
                "ens_ece": ens_ece,
                "wall_s": wall_s,
                "cert_wall_s": float(res_meta.get("wall_seconds", float("nan"))),
                "certifier": "Block-NRPT-light",
            }
            _atomic_write_json(out_path, payload)
            did_any = True
            print(
                f"  [SAVED CERT seed={s} {cert_key}] ens_nll={ens_nll:.5f} | qz_nll={res_meta['nll']:.5f} | "
                f"G_bar={res_meta['gap_plugin']:.4e} | Rhat={res_meta.get('rhat_logq', float('nan')):.3f} | "
                f"wall={res_meta.get('wall_seconds', float('nan')):.1f}s",
                flush=True,
            )
        if did_any:
            _refresh_senate_plot()

    update_manifest("datasets", "senate_5seed_certs", {
        "path": str(out_path.relative_to(ROOT)),
        "seeds": sorted(payload["seeds"].keys()),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["traces", "certs", "traces_n4", "all"], default="traces")
    parser.add_argument("--seeds", type=str, default="1,2,3,4")
    args = parser.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    t0 = time.perf_counter()

    if args.stage in ("traces", "all"):
        run_traces_stage(seeds, include_n4=False)
    if args.stage in ("certs", "all"):
        run_certs_stage(seeds)
    if args.stage == "traces_n4":
        run_traces_stage([0] + [s for s in seeds if s != 0], include_n4=True)

    print(f"\n[SENATE MULTI-SEED STAGE '{args.stage}' DONE in {(time.perf_counter() - t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
