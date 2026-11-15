#!/usr/bin/env python3
"""Deterministic step-budget execution runner for the 100k-step EHT 2017 Sgr A* PrO experiment.

Implements the verbatim §4 RESOLVE sky model with the updated deterministic evaluation protocol:
  1. Pure step-based offline NRPT-pHMC budgets (L_eval = 4 leapfrog steps/round, no wall-clock caps):
       - Standard checkpoints (t >= 1,000): M_rep = 12, 1,000 warm-up + 4,500 retained DEO rounds
       - Original-Bayes, Matched-Bayes, and t = 0: M_rep = 20, 1,500 warm-up + 4,500 retained DEO rounds
     Non-fatal resolution logging (`unresolved = True` iff |G^(1) - G^(2)| > 2.5 * SE or min_swap < 0.20).
  2. Full-pool Matched-Bayes warm-start s_0 (across all 72,000 retained NRPT draws) + shared per-seed
     t = 0 evaluation cached once per seed and reused across all PrO methods.
  3. Stage `seed0`: Lock lambda = 0.25 * n_train, run all EFP kernel variants and baselines for
     T = 100,000 outer iterations on Seed 0, and evaluate checkpoints
     t in {0, 1000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000},
     flushing JSON and CSV outputs to disk immediately after every checkpoint.
  4. Stage `seeds1_4`: Run Seeds 1-4 across all selected methods evaluating the sparser grid
     t in {0, 1000, 10000, 30000, 60000, 100000} with the exact same fixed DEO round budgets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pro_efp.config  # noqa: F401 - enforce float64 & non-preallocating CUDA allocator
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.sgra.data import SgrADataset, preprocess_sgra_097_lo_hops
from pro_efp.sgra.evaluator import (
    compute_direct_bank_metrics,
    evaluate_checkpoint_nrpt,
    evaluate_late_mixture_from_summaries,
    sample_bayesian_reference_nrpt,
)
from pro_efp.sgra.kernels import (
    GAIN_A_DEFAULT,
    GAIN_B_DEFAULT,
    SUBBLOCK_STEPS,
    get_compiled_chunk_runner,
    init_efp_state,
)
from pro_efp.sgra.model import SgrAResolveModel
from pro_efp.sgra.warmstart import (
    WarmStartBundle,
    build_or_load_warmstart,
    extract_seed_slice,
)

RESULTS_DIR = REPO_ROOT / "results" / "sgra_resolve_100k"
LOCKED_BETA_MATCH = 0.25

SEED0_EVAL_STEPS = [
    0,
    1_000,
    10_000,
    20_000,
    30_000,
    40_000,
    50_000,
    60_000,
    70_000,
    80_000,
    90_000,
    100_000,
]

SEEDS_1_TO_4_EVAL_STEPS = [
    0,
    1_000,
    10_000,
    30_000,
    60_000,
    100_000,
]

CSV_COLUMNS = [
    "method_id",
    "N",
    "seed",
    "step_t",
    "gap_debiased",
    "gap_plugin",
    "gap_u_quad",
    "r_dual",
    "gap_se",
    "coh_z_score",
    "coh1_gap",
    "coh2_gap",
    "coh_gap_se",
    "dual_obj",
    "primal_obj",
    "A_hat_bar",
    "A_hat_ss",
    "train_nll",
    "train_nll_plugin",
    "bank_train_nll",
    "test_nll",
    "test_nll_amp",
    "test_nll_cp",
    "test_amp_crps",
    "bank_test_nll",
    "ess_psi",
    "rhat_psi",
    "min_swap_accept",
    "round_trips_coh1",
    "round_trips_coh2",
    "round_trips_total",
    "m_rep",
    "n_warmup",
    "n_retained",
    "l_eval",
    "unresolved",
    "elapsed_sec",
]


# ---------------------------------------------------------------------------
# Immediate-Flush JSON & CSV Serialization Helpers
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
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(payload), f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_eval_bundle(eval_dir: Path, step_t: int, summary: Dict[str, Any]) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    npz_path = eval_dir / f"eval_t{step_t:06d}.npz"
    json_path = eval_dir / f"eval_t{step_t:06d}.json"

    array_keys = {
        "s_vec",
        "log_mu_tr_chains",
        "log_mu_te_chains",
        "log_bar_mu_tr",
        "log_bar_mu_te",
        "ell_tr_sub",
        "amp_te_sub",
        "sky_draws",
    }
    npz_dict = {k: np.asarray(v) for k, v in summary.items() if k in array_keys}
    np.savez_compressed(npz_path, **npz_dict)

    scalar_dict = {k: v for k, v in summary.items() if k not in array_keys}
    scalar_dict["step_t"] = int(step_t)
    save_json(json_path, scalar_dict)


def load_eval_bundle(eval_dir: Path, step_t: int) -> Dict[str, Any] | None:
    npz_path = eval_dir / f"eval_t{step_t:06d}.npz"
    json_path = eval_dir / f"eval_t{step_t:06d}.json"
    if not (npz_path.exists() and json_path.exists()):
        return None
    out = load_json(json_path)
    with np.load(npz_path, allow_pickle=False) as d:
        for k in d.files:
            out[k] = d[k]
    return out


def _summary_to_csv_row(
    method_id: str, n_particles: int, seed: int, step_t: int, summary: Dict[str, Any]
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "method_id": method_id,
        "N": int(n_particles),
        "seed": int(seed),
        "step_t": int(step_t),
    }
    for col in CSV_COLUMNS[4:]:
        val = summary.get(col, "")
        if isinstance(val, (np.floating, float)):
            row[col] = float(val)
        elif isinstance(val, (np.integer, int)):
            row[col] = int(val)
        elif isinstance(val, (np.bool_, bool)):
            row[col] = bool(val)
        else:
            row[col] = val
    return row


def _write_csv_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class LiveCSVRegistry:
    """Maintains and flushes per-run and global checkpoint CSVs immediately after each checkpoint."""

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = results_dir
        self.master_csv = results_dir / "all_checkpoints_live.csv"
        self.records: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
        self._scan_existing()

    def _scan_existing(self) -> None:
        runs_root = self.results_dir / "runs"
        if not runs_root.exists():
            return
        for run_dir in sorted(runs_root.glob("*_N*")):
            name = run_dir.name
            if "_N" not in name:
                continue
            mid, n_str = name.rsplit("_N", 1)
            try:
                n_p = int(n_str)
            except ValueError:
                continue
            for seed_dir in sorted(run_dir.glob("seed_*")):
                try:
                    s_idx = int(seed_dir.name.split("_", 1)[1])
                except ValueError:
                    continue
                eval_dir = seed_dir / "offline_eval"
                if not eval_dir.exists():
                    continue
                for jp in sorted(eval_dir.glob("eval_t*.json")):
                    data = load_json(jp)
                    st = int(data["step_t"])
                    self.records[(mid, n_p, s_idx, st)] = _summary_to_csv_row(
                        mid, n_p, s_idx, st, data
                    )

    def record_and_flush(
        self,
        rdir: Path,
        method_id: str,
        n_particles: int,
        seed: int,
        step_t: int,
        summary: Dict[str, Any],
    ) -> None:
        key = (method_id, int(n_particles), int(seed), int(step_t))
        self.records[key] = _summary_to_csv_row(method_id, n_particles, seed, step_t, summary)

        # 1. Flush per-run trajectory CSV
        run_rows = [
            v
            for (m, n, s, _), v in sorted(self.records.items(), key=lambda kv: kv[0][3])
            if m == method_id and n == int(n_particles) and s == int(seed)
        ]
        _write_csv_atomic(rdir / "offline_trajectory.csv", run_rows)

        # 2. Flush global live CSV across all runs/seeds/checkpoints
        all_rows = [v for _, v in sorted(self.records.items(), key=lambda kv: kv[0])]
        _write_csv_atomic(self.master_csv, all_rows)


# ---------------------------------------------------------------------------
# Method Specifications & 100k Outer-Loop Trajectory Runner
# ---------------------------------------------------------------------------


def resolve_method_spec(
    method_id: str, bundle: WarmStartBundle
) -> Tuple[str, float, float, float, float]:
    """Return (kernel_name, step_param, gain_a, gain_b, const_alpha) for a given method_id."""
    if method_id == "EFP-pHMC-r1":
        return ("efp_phmc", bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-pMALA-r2":
        return ("efp_pmala_r2", bundle.eps_pmala, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-pMALA-r1":
        return ("efp_pmala_r1", bundle.eps_pmala, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-GHMC-MEADS":
        return ("efp_ghmc_meads", 0.1, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-pCN-r4":
        return ("efp_pcn", bundle.beta_pcn, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-SGHMC-c256":
        return ("efp_sghmc", 0.5 * bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "Restarted-EFP":
        return ("restarted_efp_phmc", bundle.eps_phmc, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id.startswith("EFP-ULA-a"):
        parts = method_id.split("-")
        alpha_val = float(parts[2][1:])
        mult_val = float(parts[3][1:])
        return ("efp_ula", mult_val * bundle.eps_pmala, 0.0, 1.0, alpha_val)
    if method_id.startswith("MFLD-m"):
        mult_val = float(method_id.split("-")[1][1:])
        return ("mfld", mult_val * bundle.eps_pmala, 0.0, 1.0, 1.0)
    raise ValueError(f"Unrecognized method_id: {method_id}")


def method_run_dir(method_id: str, n_particles: int, seed: int) -> Path:
    return RESULTS_DIR / "runs" / f"{method_id}_N{n_particles}" / f"seed_{seed}"


def save_checkpoint(ckpt_dir: Path, step_t: int, s_arr: np.ndarray, theta_arr: np.ndarray) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt_dir / f"ckpt_t{step_t:06d}.npz",
        step_t=np.int64(step_t),
        s=np.asarray(s_arr, dtype=np.float64),
        theta=np.asarray(theta_arr, dtype=np.float64),
    )


def load_checkpoint(ckpt_dir: Path, step_t: int) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(ckpt_dir / f"ckpt_t{step_t:06d}.npz", allow_pickle=False)
    return d["s"], d["theta"]


def run_trajectory_100k(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    method_id: str,
    n_particles: int,
    seed: int,
    extra_ckpt_steps: Sequence[int] = (1_000,),
    force: bool = False,
) -> Dict[str, Any]:
    """Run T = 100,000 outer iterations in 10 chunks of 10,000 steps (20 x 500-step blocks),
    saving t in {0, 1k, 10k, 20k, ..., 100k} checkpoints and full 500-step online traces.
    """
    rdir = method_run_dir(method_id, n_particles, seed)
    trace_path = rdir / "online_trace.npz"
    meta_path = rdir / "run_meta.json"
    ckpt_dir = rdir / "checkpoints"

    needed_ckpts = sorted(
        {0, 1_000, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000, 100_000}
        | set(int(x) for x in extra_ckpt_steps)
    )

    if (
        not force
        and trace_path.exists()
        and meta_path.exists()
        and all((ckpt_dir / f"ckpt_t{st:06d}.npz").exists() for st in needed_ckpts)
    ):
        return load_json(meta_path)

    kernel_name, step_param, gain_a, gain_b, const_alpha = resolve_method_spec(method_id, bundle)
    theta_0, ell_0, s_0 = extract_seed_slice(bundle, seed=seed, N=n_particles)
    st = init_efp_state(theta_0, ell_0, s_0, seed=seed)
    omega_j = jnp.asarray(bundle.omega, dtype=jnp.float64)

    save_checkpoint(ckpt_dir, 0, np.asarray(s_0), np.asarray(theta_0))

    method_hash = sum((idx + 1) * ord(ch) for idx, ch in enumerate(method_id)) % 100_000
    base_key = jax.random.PRNGKey(
        1_000_000 + 10_000 * int(seed) + 100 * int(n_particles) + method_hash
    )

    n_chunks = 10
    blocks_per_chunk = 20  # 20 * 500 = 10,000 steps per chunk

    runner_std = get_compiled_chunk_runner(
        model,
        method=kernel_name,
        n_particles=n_particles,
        n_blocks=blocks_per_chunk,
        subblock_steps=SUBBLOCK_STEPS,
        c_batch=256,
        save_block_thetas=False,
    )

    step_traces: List[np.ndarray] = []
    acc_traces: List[np.ndarray] = []
    rel_traces: List[np.ndarray] = []
    feat_traces: List[np.ndarray] = []
    tr_nll_traces: List[np.ndarray] = []
    te_nll_traces: List[np.ndarray] = []
    s_traces: List[np.ndarray] = []
    chunk_walls: List[float] = []

    t_run_start = time.perf_counter()
    diverged = False
    first_bad_step: int | None = None

    for chunk_idx in range(n_chunks):
        c_start = chunk_idx * 10_000
        c_end = (chunk_idx + 1) * 10_000
        interior_ckpts = [st_t for st_t in needed_ckpts if c_start < st_t < c_end]
        if interior_ckpts:
            runner = get_compiled_chunk_runner(
                model,
                method=kernel_name,
                n_particles=n_particles,
                n_blocks=blocks_per_chunk,
                subblock_steps=SUBBLOCK_STEPS,
                c_batch=256,
                save_block_thetas=True,
            )
        else:
            runner = runner_std

        t_c0 = time.perf_counter()
        st, diags = runner(
            st,
            theta_0,
            omega_j,
            jnp.float64(step_param),
            jnp.float64(gain_a),
            jnp.float64(gain_b),
            jnp.float64(const_alpha),
            base_key,
        )
        jax.block_until_ready(st.s)
        chunk_sec = time.perf_counter() - t_c0
        chunk_walls.append(chunk_sec)

        steps_np = np.asarray(diags["step_t"], dtype=np.int64)
        acc_np = np.asarray(diags["mean_accept"], dtype=np.float64)
        rel_np = np.asarray(diags["online_rel_res"], dtype=np.float64)
        feat_np = np.asarray(diags["online_feat_res"], dtype=np.float64)
        trn_np = np.asarray(diags["online_bank_train_nll"], dtype=np.float64)
        ten_np = np.asarray(diags["online_bank_test_nll"], dtype=np.float64)
        s_snap_np = np.asarray(diags["s_snapshot"], dtype=np.float64)

        step_traces.append(steps_np)
        acc_traces.append(acc_np)
        rel_traces.append(rel_np)
        feat_traces.append(feat_np)
        tr_nll_traces.append(trn_np)
        te_nll_traces.append(ten_np)
        s_traces.append(s_snap_np)

        if interior_ckpts:
            th_snap_np = np.asarray(diags["theta_snapshot"], dtype=np.float64)
            for req_t in interior_ckpts:
                blk_offset = (req_t - c_start) // SUBBLOCK_STEPS - 1
                save_checkpoint(ckpt_dir, req_t, s_snap_np[blk_offset], th_snap_np[blk_offset])

        save_checkpoint(ckpt_dir, c_end, np.asarray(st.s), np.asarray(st.theta))

        if not (np.all(np.isfinite(st.s)) and np.all(np.isfinite(st.theta))):
            diverged = True
            bad_mask = ~np.all(np.isfinite(s_snap_np), axis=1)
            if np.any(bad_mask):
                first_bad_step = int(steps_np[int(np.argmax(bad_mask))])
            else:
                first_bad_step = c_end
            print(
                f"  [!] {method_id} (N={n_particles}, seed={seed}) non-finite at t={first_bad_step}",
                flush=True,
            )
            break

    total_wall = time.perf_counter() - t_run_start
    all_steps = np.concatenate(step_traces, axis=0)
    all_acc = np.concatenate(acc_traces, axis=0)
    all_rel = np.concatenate(rel_traces, axis=0)
    all_feat = np.concatenate(feat_traces, axis=0)
    all_trn = np.concatenate(tr_nll_traces, axis=0)
    all_ten = np.concatenate(te_nll_traces, axis=0)
    all_s = np.concatenate(s_traces, axis=0)

    rdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        trace_path,
        step_t=all_steps,
        mean_accept=all_acc,
        online_rel_res=all_rel,
        online_feat_res=all_feat,
        online_bank_train_nll=all_trn,
        online_bank_test_nll=all_ten,
        s_snapshot=all_s,
        chunk_wall_sec=np.asarray(chunk_walls, dtype=np.float64),
    )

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
        "diverged": bool(diverged),
        "first_bad_step": first_bad_step,
        "mean_accept_overall": float(np.nanmean(all_acc)),
        "min_accept_500": float(np.nanmin(all_acc)),
        "max_accept_500": float(np.nanmax(all_acc)),
        "final_online_bank_train_nll": float(all_trn[-1]),
        "final_online_bank_test_nll": float(all_ten[-1]),
        "total_wall_sec": float(total_wall),
        "steady_chunk_wall_sec": (
            float(np.mean(chunk_walls[1:])) if len(chunk_walls) > 1 else float(chunk_walls[0])
        ),
    }
    save_json(meta_path, meta)
    print(
        f"  [Traj] {method_id:20s} | N={n_particles:3d} | seed={seed} | "
        f"wall={total_wall:6.1f}s ({meta['steady_chunk_wall_sec']:4.1f}s/10k) | "
        f"acc={meta['mean_accept_overall']:.3f} | bank_tr_nll={meta['final_online_bank_train_nll']:.4f}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Shared Per-Seed t = 0 Cache & Offline NRPT-pHMC Checkpoint Evaluator
# ---------------------------------------------------------------------------


def get_or_eval_shared_t0(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    seed: int,
    theta_0_for_n: np.ndarray,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluate Q_{z_0} once per seed (M_rep = 20, 1,500 + 4,500 DEO rounds) and reuse across methods."""
    t0_dir = RESULTS_DIR / "shared_t0" / f"seed_{seed}"
    cached = None if force else load_eval_bundle(t0_dir, 0)
    if cached is None:
        theta_0_64, _, s_0 = extract_seed_slice(bundle, seed=seed, N=64)
        ev_seed = 10_000 + 1000 * int(seed)
        print(
            f"  [Shared t=0] Running NRPT-pHMC for seed={seed} (M_rep=20, 1500+4500 DEO rounds)...",
            flush=True,
        )
        cached = evaluate_checkpoint_nrpt(
            model=model,
            bundle=bundle,
            s_ckpt=np.asarray(s_0),
            theta_ckpt=np.asarray(theta_0_64),
            is_t0=True,
            save_full_sky_draws=True,
            eval_seed=ev_seed,
        )
        save_eval_bundle(t0_dir, 0, cached)
        print(
            f"    [Shared t=0 Done] seed={seed} | G_deb={cached['gap_debiased']:.3e} "
            f"G_uq={cached['gap_u_quad']:.3e} R_dual={cached['r_dual']:.3e} "
            f"D={cached['dual_obj']:.2f} J={cached['primal_obj']:.2f} "
            f"trNLL={cached['train_nll']:.4f} teNLL={cached['test_nll']:.4f} | "
            f"Z_coh={cached['coh_z_score']:.2f} Rhat={cached['rhat_psi']:.4f} "
            f"ESS={cached['ess_psi']:.0f} sw_min={cached['min_swap_accept']:.2f} "
            f"RT=({cached['round_trips_coh1']},{cached['round_trips_coh2']}) "
            f"unresolved={cached['unresolved']} ({cached['elapsed_sec']:.1f}s)",
            flush=True,
        )

    out = dict(cached)
    if int(theta_0_for_n.shape[0]) != 64:
        out.update(compute_direct_bank_metrics(model, theta_0_for_n))
    return out


def evaluate_method_checkpoints(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    csv_reg: LiveCSVRegistry,
    method_id: str,
    n_particles: int,
    seed: int,
    eval_steps: Sequence[int],
    force: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """Run offline NRPT-pHMC evaluation on saved checkpoints of (method_id, N, seed),
    flushing JSON and CSV outputs immediately after every checkpoint.
    """
    rdir = method_run_dir(method_id, n_particles, seed)
    ckpt_dir = rdir / "checkpoints"
    eval_dir = rdir / "offline_eval"
    out: Dict[int, Dict[str, Any]] = {}

    for step_t in eval_steps:
        st_int = int(step_t)
        if not force:
            cached = load_eval_bundle(eval_dir, st_int)
            if cached is not None:
                out[st_int] = cached
                csv_reg.record_and_flush(rdir, method_id, n_particles, seed, st_int, cached)
                continue

        ckpt_file = ckpt_dir / f"ckpt_t{st_int:06d}.npz"
        if not ckpt_file.exists():
            print(
                f"  [Skip] Missing checkpoint {ckpt_file} (likely diverged earlier)",
                flush=True,
            )
            continue
        s_ckpt, th_ckpt = load_checkpoint(ckpt_dir, st_int)
        if not (np.all(np.isfinite(s_ckpt)) and np.all(np.isfinite(th_ckpt))):
            print(f"  [Skip] Non-finite checkpoint {ckpt_file}", flush=True)
            continue

        if st_int == 0:
            summary = get_or_eval_shared_t0(
                model=model,
                bundle=bundle,
                seed=seed,
                theta_0_for_n=th_ckpt,
                force=False,
            )
            save_eval_bundle(eval_dir, 0, summary)
            csv_reg.record_and_flush(rdir, method_id, n_particles, seed, 0, summary)
            out[0] = summary
            continue

        save_sky = st_int == 100_000
        method_tag = sum((idx + 1) * ord(ch) for idx, ch in enumerate(method_id)) % 10_000
        ev_seed = (
            20_000 + 1000 * int(seed) + 10 * int(n_particles) + (st_int // 500) + method_tag
        )

        summary = evaluate_checkpoint_nrpt(
            model=model,
            bundle=bundle,
            s_ckpt=s_ckpt,
            theta_ckpt=th_ckpt,
            is_t0=False,
            save_full_sky_draws=save_sky,
            eval_seed=ev_seed,
        )
        save_eval_bundle(eval_dir, st_int, summary)
        csv_reg.record_and_flush(rdir, method_id, n_particles, seed, st_int, summary)
        out[st_int] = summary
        print(
            f"    [NRPT] {method_id:18s} N={n_particles:3d} s={seed} t={st_int:6d} | "
            f"G_deb={summary['gap_debiased']:.3e} G_uq={summary['gap_u_quad']:.3e} "
            f"R_dual={summary['r_dual']:.3e} SE={summary['gap_se']:.2e} "
            f"D={summary['dual_obj']:.2f} J={summary['primal_obj']:.2f} "
            f"trNLL={summary['train_nll']:.4f} teNLL={summary['test_nll']:.4f} | "
            f"Z_coh={summary['coh_z_score']:.2f} Rhat={summary['rhat_psi']:.4f} "
            f"ESS={summary['ess_psi']:.0f} RT=({summary['round_trips_coh1']},{summary['round_trips_coh2']}) "
            f"sw_min={summary['min_swap_accept']:.2f} unres={summary['unresolved']} "
            f"({summary['elapsed_sec']:.1f}s)",
            flush=True,
        )

    return out


def ensure_bayesian_references(
    model: SgrAResolveModel, bundle: WarmStartBundle, force: bool = False
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Sample and cache Matched-Bayes (lambda_Bayes = lam) and Original-Bayes (lambda_Bayes = n_train)."""
    bayes_dir = RESULTS_DIR / "bayes"
    bayes_dir.mkdir(parents=True, exist_ok=True)

    refs = [
        ("matched_bayes", float(model.lam), 9101),
        ("original_bayes", float(model.n_train), 9202),
    ]
    results: Dict[str, Dict[str, Any]] = {}
    exclude_keys = {"sky_draws", "s0_full_pool", "retained_xi_pool", "retained_ell_pool"}

    for name, lam_b, ev_seed in refs:
        json_p = bayes_dir / f"{name}_summary.json"
        npz_p = bayes_dir / f"{name}_draws.npz"
        if not force and json_p.exists() and npz_p.exists():
            summary = load_json(json_p)
            with np.load(npz_p, allow_pickle=False) as d:
                summary["sky_draws"] = d["sky_draws"]
            results[name] = summary
            continue

        print(
            f"  [Bayes] Sampling {name} (lambda_Bayes={lam_b:.1f}, M_rep=20, 1500+4500 DEO rounds)...",
            flush=True,
        )
        res = sample_bayesian_reference_nrpt(
            model=model, bundle=bundle, lambda_bayes=lam_b, eval_seed=ev_seed
        )
        np.savez_compressed(npz_p, sky_draws=np.asarray(res["sky_draws"], dtype=np.float64))
        scalar_res = {k: v for k, v in res.items() if k not in exclude_keys}
        save_json(json_p, scalar_res)
        results[name] = res
        print(
            f"    [Bayes Done] {name:15s} | J_PrO={res['primal_obj']:.2f} "
            f"trNLL={res['train_nll']:.4f} teNLL={res['test_nll']:.4f} "
            f"Z_coh={res['coh_z_score']:.2f} Rhat={res['rhat_psi']:.4f} ESS={res['ess_psi']:.0f} "
            f"RT=({res['round_trips_coh1']},{res['round_trips_coh2']}) "
            f"sw_min={res['min_swap_accept']:.2f} unres={res['unresolved']} ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    return results["matched_bayes"], results["original_bayes"]


def init_locked_model_and_warmstart(
    dataset: SgrADataset, force: bool = False
) -> Tuple[SgrAResolveModel, WarmStartBundle]:
    """Initialize locked lambda = 0.25 * n_train model, run Matched-Bayes NRPT warm-start, and persist config."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    locked_lam = LOCKED_BETA_MATCH * float(dataset.n_train)
    model = SgrAResolveModel(dataset, lam=locked_lam)
    ws_path = RESULTS_DIR / f"warmstart_lam_{locked_lam:.1f}.npz"
    bundle = build_or_load_warmstart(
        model=model,
        cache_path=ws_path,
        bayes_cache_dir=RESULTS_DIR / "bayes",
        force_recompute=force,
    )
    save_json(
        RESULTS_DIR / "config_locked.json",
        {
            "lam": locked_lam,
            "beta_match": LOCKED_BETA_MATCH,
            "n_scans": dataset.n_scans,
            "n_train": dataset.n_train,
            "n_test": dataset.n_test,
            "F0": dataset.F0,
            "map_red_chi2": bundle.map_red_chi2,
            "map_red_chi2_amp": bundle.map_red_chi2_amp,
            "map_red_chi2_cp": bundle.map_red_chi2_cp,
            "eps_phmc": bundle.eps_phmc,
            "eps_pmala": bundle.eps_pmala,
            "beta_pcn": bundle.beta_pcn,
            "s0_pool_min": float(np.min(bundle.s0_pool)),
            "s0_pool_max": float(np.max(bundle.s0_pool)),
            "theta_pool_size": int(bundle.theta_pool.shape[0]),
        },
    )
    return model, bundle


def _fit_loglog_slope(steps: Sequence[int], values: Sequence[float]) -> float:
    x = np.log10(np.asarray(steps, dtype=np.float64))
    y = np.log10(np.maximum(np.asarray(values, dtype=np.float64), 1e-16))
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# Stage 1: Full T = 100,000 Steps on Seed 0 across All Kernels & Baselines
# ---------------------------------------------------------------------------


def run_seed0(force: bool = False) -> None:
    print(
        "=== STAGE SEED 0: Full T = 100,000 Outer Iterations & Offline NRPT-pHMC Trajectory ===",
        flush=True,
    )
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    print(
        f"  Dataset: scans={dataset.n_scans}, n_train={dataset.n_train} "
        f"(amp={len(dataset.train_amp_obs)}, cp={len(dataset.train_cp_psi)}), "
        f"n_test={dataset.n_test} (amp={len(dataset.test_amp_obs)}, cp={len(dataset.test_cp_psi)}), "
        f"F0={dataset.F0:.6f} Jy",
        flush=True,
    )

    model, bundle = init_locked_model_and_warmstart(dataset, force=force)
    print(
        f"  Locked lambda = {model.lam:.1f} (0.25 * n_train) | MAP red_chi2={bundle.map_red_chi2:.3f} | "
        f"s0_pool range=[{np.min(bundle.s0_pool):.2f}, {np.max(bundle.s0_pool):.2f}] | "
        f"eps_pHMC={bundle.eps_phmc:.4f} (acc={bundle.cal_accept_phmc:.3f}), "
        f"eps_pMALA={bundle.eps_pmala:.4f} (acc={bundle.cal_accept_pmala:.3f}), "
        f"beta_pCN={bundle.beta_pcn:.4f} (acc={bundle.cal_accept_pcn:.3f})",
        flush=True,
    )

    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    # 1. Ensure Matched-Bayes (already cached by warmstart) and Original-Bayes references
    mb_ref, ob_ref = ensure_bayesian_references(model, bundle, force=force)

    # 2. Evaluate & cache shared Seed-0 t = 0 once
    theta_0_64, _, _ = extract_seed_slice(bundle, seed=0, N=64)
    get_or_eval_shared_t0(model, bundle, seed=0, theta_0_for_n=np.asarray(theta_0_64), force=force)

    # 3. Run & evaluate primary EFP-pHMC-r1 (N=64, Seed 0) across all 12 checkpoints FIRST
    run_trajectory_100k(
        model=model,
        bundle=bundle,
        method_id="EFP-pHMC-r1",
        n_particles=64,
        seed=0,
        extra_ckpt_steps=[1_000],
        force=force,
    )
    phmc_evals = evaluate_method_checkpoints(
        model=model,
        bundle=bundle,
        csv_reg=csv_reg,
        method_id="EFP-pHMC-r1",
        n_particles=64,
        seed=0,
        eval_steps=SEED0_EVAL_STEPS,
        force=force,
    )

    # 4. Run 100k trajectories on Seed 0 for all remaining EFP variants + ULA/MFLD grids
    other_core_methods = [
        "EFP-pMALA-r2",
        "EFP-pMALA-r1",
        "EFP-GHMC-MEADS",
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
        "Restarted-EFP",
    ]
    ula_grid = [
        f"EFP-ULA-a{alpha}-m{mult}"
        for alpha in (0.005, 0.02)
        for mult in (0.3, 0.7, 1.0)
    ]
    mfld_grid = [f"MFLD-m{mult}" for mult in (0.2, 0.5, 1.0)]

    for mid in other_core_methods + ula_grid + mfld_grid:
        run_trajectory_100k(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=64,
            seed=0,
            extra_ckpt_steps=[1_000],
            force=force,
        )

    # 5. Evaluate ULA & MFLD grids at t = 100,000 to select primary EFP-ULA and MFLD configs
    ula_100k: Dict[str, Dict[str, Any]] = {}
    for mid in ula_grid:
        ev = evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=[0, 100_000],
            force=force,
        )
        if 100_000 in ev:
            ula_100k[mid] = ev[100_000]
    if not ula_100k:
        raise RuntimeError("All EFP-ULA grid configurations diverged!")
    best_ula_id = min(ula_100k.keys(), key=lambda m: ula_100k[m]["gap_debiased"])
    print(
        f"  [Grid] Selected EFP-ULA representative: {best_ula_id} "
        f"(G_deb(100k)={ula_100k[best_ula_id]['gap_debiased']:.3e})",
        flush=True,
    )

    mfld_100k: Dict[str, Dict[str, Any]] = {}
    for mid in mfld_grid:
        ev = evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=[0, 100_000],
            force=force,
        )
        if 100_000 in ev:
            mfld_100k[mid] = ev[100_000]
    if not mfld_100k:
        raise RuntimeError("All MFLD grid configurations diverged!")
    best_mfld_id = min(mfld_100k.keys(), key=lambda m: mfld_100k[m]["primal_obj"])
    print(
        f"  [Grid] Selected MFLD representative: {best_mfld_id} "
        f"(J(100k)={mfld_100k[best_mfld_id]['primal_obj']:.2f}, "
        f"bank_trNLL={mfld_100k[best_mfld_id]['bank_train_nll']:.4f})",
        flush=True,
    )

    table_methods = [
        "EFP-pHMC-r1",
        "EFP-pMALA-r2",
        "EFP-pMALA-r1",
        "EFP-GHMC-MEADS",
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
        best_ula_id,
        "Restarted-EFP",
        best_mfld_id,
    ]
    save_json(
        RESULTS_DIR / "seed0_selection.json",
        {
            "table_methods": table_methods,
            "best_ula_id": best_ula_id,
            "best_mfld_id": best_mfld_id,
        },
    )

    # 6. Evaluate full 12-checkpoint Seed 0 trajectory across all remaining selected table methods
    all_seed0_evals: Dict[str, Dict[int, Dict[str, Any]]] = {"EFP-pHMC-r1": phmc_evals}
    for mid in other_core_methods + [best_ula_id, best_mfld_id]:
        all_seed0_evals[mid] = evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=SEED0_EVAL_STEPS,
            force=force,
        )

    # 7. Seed 0 Particle-Count Ablation N in {16, 128} for EFP-pHMC-r1 and MFLD
    for n_ab in [16, 128]:
        for mid in ["EFP-pHMC-r1", best_mfld_id]:
            run_trajectory_100k(
                model=model,
                bundle=bundle,
                method_id=mid,
                n_particles=n_ab,
                seed=0,
                extra_ckpt_steps=[1_000],
                force=force,
            )
            evaluate_method_checkpoints(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=n_ab,
                seed=0,
                eval_steps=SEEDS_1_TO_4_EVAL_STEPS,
                force=force,
            )

    # 8. Persist non-fatal Seed 0 diagnostic summary
    tail_steps = [st for st in SEED0_EVAL_STEPS if st >= 1_000]
    slope_g = _fit_loglog_slope(tail_steps, [phmc_evals[st]["gap_debiased"] for st in tail_steps])
    slope_rd = _fit_loglog_slope(tail_steps, [phmc_evals[st]["r_dual"] for st in tail_steps])
    late_steps_s0 = [st for st in SEED0_EVAL_STEPS if st >= 50_000 and st in phmc_evals]
    late_mix_phmc = evaluate_late_mixture_from_summaries(
        model, [phmc_evals[st] for st in late_steps_s0]
    )

    unresolved_summary = {
        mid: [st for st, ev in ev_map.items() if ev.get("unresolved", False)]
        for mid, ev_map in all_seed0_evals.items()
    }

    seed0_report = {
        "completed": True,
        "lam": float(model.lam),
        "beta_match": LOCKED_BETA_MATCH,
        "table_methods": table_methods,
        "best_ula_id": best_ula_id,
        "best_mfld_id": best_mfld_id,
        "seed0_eval_steps": SEED0_EVAL_STEPS,
        "phmc_slope_gap_1k_100k": slope_g,
        "phmc_slope_rdual_1k_100k": slope_rd,
        "phmc_gap_t0": phmc_evals[0]["gap_debiased"],
        "phmc_gap_t100k": phmc_evals[100_000]["gap_debiased"],
        "phmc_gap_reduction_factor": phmc_evals[0]["gap_debiased"]
        / max(phmc_evals[100_000]["gap_debiased"], 1e-16),
        "phmc_primal_100k": phmc_evals[100_000]["primal_obj"],
        "matched_bayes_primal": mb_ref["primal_obj"],
        "original_bayes_primal": ob_ref["primal_obj"],
        "phmc_train_nll_100k": phmc_evals[100_000]["train_nll"],
        "matched_bayes_train_nll": mb_ref["train_nll"],
        "original_bayes_train_nll": ob_ref["train_nll"],
        "phmc_test_nll_100k": phmc_evals[100_000]["test_nll"],
        "matched_bayes_test_nll": mb_ref["test_nll"],
        "original_bayes_test_nll": ob_ref["test_nll"],
        "phmc_late_mixture": late_mix_phmc,
        "gaps_100k_seed0": {
            mid: all_seed0_evals[mid][100_000]["gap_debiased"]
            for mid in table_methods
            if 100_000 in all_seed0_evals.get(mid, {})
        },
        "unresolved_checkpoints_seed0": unresolved_summary,
    }
    save_json(RESULTS_DIR / "seed0_report.json", seed0_report)
    print("\n=== STAGE SEED 0 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Seeds 1-4 Follow-Up (t in {0, 1000, 10000, 30000, 60000, 100000})
# ---------------------------------------------------------------------------


def run_seeds1_4(force: bool = False) -> None:
    print(
        "=== STAGE SEEDS 1-4: Multi-Seed T = 100,000 Suite & Sparse NRPT-pHMC Grid ===",
        flush=True,
    )
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    sel_path = RESULTS_DIR / "seed0_selection.json"
    if not sel_path.exists():
        raise RuntimeError(f"Run `--stage seed0` first ({sel_path} missing).")
    sel = load_json(sel_path)
    table_methods: List[str] = list(sel["table_methods"])
    best_ula_id = str(sel["best_ula_id"])
    best_mfld_id = str(sel["best_mfld_id"])

    # 1. Seeds 1..4 across all 9 table methods at N = 64
    for seed in [1, 2, 3, 4]:
        theta_0_64, _, _ = extract_seed_slice(bundle, seed=seed, N=64)
        get_or_eval_shared_t0(
            model, bundle, seed=seed, theta_0_for_n=np.asarray(theta_0_64), force=force
        )
        for mid in table_methods:
            run_trajectory_100k(
                model=model,
                bundle=bundle,
                method_id=mid,
                n_particles=64,
                seed=seed,
                extra_ckpt_steps=[1_000],
                force=force,
            )
            evaluate_method_checkpoints(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=64,
                seed=seed,
                eval_steps=SEEDS_1_TO_4_EVAL_STEPS,
                force=force,
            )

    # 2. Complete 3-seed (Seeds 1, 2; Seed 0 done in stage seed0) N in {16, 128} particle ablation
    for seed in [1, 2]:
        for n_ab in [16, 128]:
            for mid in ["EFP-pHMC-r1", best_mfld_id]:
                run_trajectory_100k(
                    model=model,
                    bundle=bundle,
                    method_id=mid,
                    n_particles=n_ab,
                    seed=seed,
                    extra_ckpt_steps=[1_000],
                    force=force,
                )
                evaluate_method_checkpoints(
                    model=model,
                    bundle=bundle,
                    csv_reg=csv_reg,
                    method_id=mid,
                    n_particles=n_ab,
                    seed=seed,
                    eval_steps=SEEDS_1_TO_4_EVAL_STEPS,
                    force=force,
                )

    save_json(
        RESULTS_DIR / "seeds1_4_report.json",
        {
            "completed": True,
            "table_methods": table_methods,
            "best_ula_id": best_ula_id,
            "best_mfld_id": best_mfld_id,
            "seeds": [0, 1, 2, 3, 4],
            "eval_steps_seeds1_4": SEEDS_1_TO_4_EVAL_STEPS,
            "ablation_N": [16, 64, 128],
            "ablation_seeds": [0, 1, 2],
        },
    )
    print("\n=== STAGE SEEDS 1-4 COMPLETE ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Sgr A* 100k PrO experiment with deterministic NRPT-pHMC step budgets."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=["seed0", "seeds1_4", "all"],
        help="Execution stage: `seed0`, `seeds1_4`, or `all`.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if cached artifacts exist.",
    )
    args = parser.parse_args()

    if args.stage in ("seed0", "all"):
        run_seed0(force=args.force)
    if args.stage in ("seeds1_4", "all"):
        run_seeds1_4(force=args.force)


if __name__ == "__main__":
    main()
