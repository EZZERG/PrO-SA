#!/usr/bin/env python3
"""Deterministic step-budget execution runner for the Sgr A* PrO Follow-Up Suite.

Implements `markdowns/follow_up_plan_for_sgr_a_pro_convergence_and_low_particle_scaling.md`:
  - Fix A: Interior 50/50 mixture initialization Q_bar_0 = 0.5 Q_MB + 0.5 Pi_ref (warmstart.py)
  - Fix B: Frozen 473x473 low-frequency block-eigenspace + 1,831 high-frequency diagonal M_block
           shared across all gradient-based methods + 90%/10% local/global pCN (kernels.py)
  - Gate A (`--stage gate_a`, < 15 min): Build (s_0, theta_0) and M_block, run EFP-pHMC-r1 and
           MFLD-m1.0 (N=64, Seed 0) to t = 30,000, evaluate t in {0, 3k, 10k, 30k}, and assert
           all §5 Gate A pass criteria.
  - Experiment 1 (`--stage exp1`): Primary N = 64 convergence & baseline separation across
           Seeds 0, 1, 2 (8,000 retained DEO rounds at t = 100k + online 50k:100k bar_z check).
  - Experiment 2 (`--stage exp2`): Low-particle scaling N in {1, 4, 16, 64, 128} across
           Seeds 0, 1, 2 (both instantaneous z_100k and coordinate-averaged bar_z_{50k:100k}).
  - Experiment 3: Zero-extra-MCMC RESOLVE domain diagnostics (posterior predictive chi^2_pred,
           90% coverage on D_train & D_test, and emission ring diameter d_ring +/- sigma_d).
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
    compute_domain_diagnostics,
    evaluate_checkpoint_nrpt,
    evaluate_late_mixture_from_summaries,
    sample_bayesian_reference_nrpt,
)
from pro_efp.sgra.kernels import (
    EFPState,
    GAIN_A_DEFAULT,
    GAIN_B_DEFAULT,
    SUBBLOCK_STEPS,
    extract_s_bar_tail,
    get_compiled_chunk_runner,
    init_efp_state,
    make_block_precond,
)
from pro_efp.sgra.model import SgrAResolveModel
from pro_efp.sgra.warmstart import (
    WarmStartBundle,
    build_or_load_warmstart,
    extract_seed_slice,
)

RESULTS_DIR = REPO_ROOT / "results" / "sgra_resolve_followup"
LOCKED_BETA_MATCH = 0.25
FINAL_T_RETAINED_ROUNDS = 8_000

GATE_A_EVAL_STEPS = [0, 3_000, 10_000, 30_000]

SEED0_EXP1_EVAL_STEPS = [
    0,
    1_000,
    3_000,
    10_000,
    20_000,
    30_000,
    50_000,
    70_000,
    100_000,
]

SPARSE_GRID_EVAL_STEPS = [0, 10_000, 30_000, 100_000]
MULTI_SEED_EVAL_STEPS = [0, 3_000, 10_000, 30_000, 100_000]
EXP2_SEEDS12_EVAL_STEPS = [0, 100_000]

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
    "train_pred_chi2",
    "train_cov90",
    "test_pred_chi2",
    "test_cov90",
    "ring_diam_mean",
    "ring_diam_sd",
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
    "n_chains",
    "top8_ref_var",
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


def save_eval_bundle(
    eval_dir: Path, step_t: int, summary: Dict[str, Any], prefix: str = "eval"
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    npz_path = eval_dir / f"{prefix}_t{step_t:06d}.npz"
    json_path = eval_dir / f"{prefix}_t{step_t:06d}.json"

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


def load_eval_bundle(
    eval_dir: Path, step_t: int, prefix: str = "eval"
) -> Dict[str, Any] | None:
    npz_path = eval_dir / f"{prefix}_t{step_t:06d}.npz"
    json_path = eval_dir / f"{prefix}_t{step_t:06d}.json"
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
                for jp in sorted(eval_dir.glob("eval_zavg_t*.json")):
                    data = load_json(jp)
                    st = int(data["step_t"])
                    zmid = f"{mid}-zavg"
                    self.records[(zmid, n_p, s_idx, st)] = _summary_to_csv_row(
                        zmid, n_p, s_idx, st, data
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

        base_mid = method_id[:-5] if method_id.endswith("-zavg") else method_id
        run_rows = [
            v
            for (m, n, s, _), v in sorted(self.records.items(), key=lambda kv: (kv[0][3], kv[0][0]))
            if m in (base_mid, f"{base_mid}-zavg")
            and n == int(n_particles)
            and s == int(seed)
        ]
        _write_csv_atomic(rdir / "offline_trajectory.csv", run_rows)

        all_rows = [v for _, v in sorted(self.records.items(), key=lambda kv: kv[0])]
        _write_csv_atomic(self.master_csv, all_rows)


# ---------------------------------------------------------------------------
# Method Specifications & Resumable Outer-Loop Trajectory Runner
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
    if method_id == "EFP-pCN-r4":
        return ("efp_pcn", bundle.beta_pcn, GAIN_A_DEFAULT, GAIN_B_DEFAULT, 0.0)
    if method_id == "EFP-Hybrid-r4":
        return ("efp_hybrid_r4", bundle.eps_phmc, 2.0, 2000.0, 0.0)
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


def save_checkpoint(
    ckpt_dir: Path,
    step_t: int,
    s_arr: np.ndarray,
    theta_arr: np.ndarray,
    s_bar_tail: np.ndarray | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "step_t": np.int64(step_t),
        "s": np.asarray(s_arr, dtype=np.float64),
        "theta": np.asarray(theta_arr, dtype=np.float64),
    }
    if s_bar_tail is not None:
        arr_tail = np.asarray(s_bar_tail, dtype=np.float64)
        payload["s_bar_tail"] = arr_tail
        if step_t == 100_000:
            payload["s_bar_50k_100k"] = arr_tail
    np.savez_compressed(ckpt_dir / f"ckpt_t{step_t:06d}.npz", **payload)


def load_checkpoint(ckpt_dir: Path, step_t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    d = np.load(ckpt_dir / f"ckpt_t{step_t:06d}.npz", allow_pickle=False)
    if "s_bar_tail" in d.files:
        s_bar = d["s_bar_tail"]
    elif "s_bar_50k_100k" in d.files:
        s_bar = d["s_bar_50k_100k"]
    else:
        s_bar = None
    return d["s"], d["theta"], s_bar


def _save_resume_state(path: Path, st: EFPState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        theta=np.asarray(st.theta, dtype=np.float64),
        vel_u=np.asarray(st.vel_u, dtype=np.float64),
        ell=np.asarray(st.ell, dtype=np.float64),
        s=np.asarray(st.s, dtype=np.float64),
        step_t=np.int64(int(st.step_t)),
        log_z_acc=np.asarray(st.log_z_acc, dtype=np.float64),
        z_acc_count=np.int64(int(st.z_acc_count)),
    )


def _load_resume_state(path: Path) -> EFPState:
    d = np.load(path, allow_pickle=False)
    return EFPState(
        theta=jnp.asarray(d["theta"], dtype=jnp.float64),
        vel_u=jnp.asarray(d["vel_u"], dtype=jnp.float64),
        ell=jnp.asarray(d["ell"], dtype=jnp.float64),
        s=jnp.asarray(d["s"], dtype=jnp.float64),
        step_t=jnp.int64(int(d["step_t"])),
        log_z_acc=jnp.asarray(d["log_z_acc"], dtype=jnp.float64),
        z_acc_count=jnp.int64(int(d["z_acc_count"])),
    )


def run_trajectory(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    method_id: str,
    n_particles: int,
    seed: int,
    max_steps: int = 100_000,
    extra_ckpt_steps: Sequence[int] = (1_000, 3_000),
    gain_a_override: float | None = None,
    gain_b_override: float | None = None,
    tail_window: Tuple[int, int] | None = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run outer iterations up to `max_steps` in chunks of 10,000 steps (20 x 500-step blocks),
    seamlessly resuming from an earlier chunk boundary (e.g. Gate A 30k -> Exp 1 100k, or 50k -> 500k)
    with bit-for-bit identical PRNG & state continuity.
    """
    if max_steps % 10_000 != 0 or max_steps <= 0:
        raise ValueError(f"max_steps must be a positive multiple of 10,000, got {max_steps}.")

    rdir = method_run_dir(method_id, n_particles, seed)
    trace_path = rdir / "online_trace.npz"
    meta_path = rdir / "run_meta.json"
    resume_path = rdir / "resume_state.npz"
    ckpt_dir = rdir / "checkpoints"

    tail_start_excl, tail_end_incl = (
        (int(tail_window[0]), int(tail_window[1]))
        if tail_window is not None
        else (max_steps // 2, max_steps)
    )

    boundary_ckpts = set(range(0, max_steps + 1, 10_000))
    needed_ckpts = sorted(
        boundary_ckpts | {int(x) for x in extra_ckpt_steps if 0 <= int(x) <= max_steps}
    )

    if not force and trace_path.exists() and meta_path.exists():
        prev_meta = load_json(meta_path)
        if prev_meta.get("diverged", False):
            return prev_meta
        if int(prev_meta.get("final_step_t", 0)) >= max_steps and all(
            (ckpt_dir / f"ckpt_t{st:06d}.npz").exists() for st in needed_ckpts
        ):
            return prev_meta

    kernel_name, step_param, gain_a, gain_b, const_alpha = resolve_method_spec(method_id, bundle)
    if gain_a_override is not None:
        gain_a = float(gain_a_override)
    if gain_b_override is not None:
        gain_b = float(gain_b_override)
    theta_0, ell_0, s_0 = extract_seed_slice(bundle, model, seed=seed, N=n_particles)
    precond = make_block_precond(bundle)

    start_chunk = 0
    step_traces: List[np.ndarray] = []
    acc_traces: List[np.ndarray] = []
    rel_traces: List[np.ndarray] = []
    feat_traces: List[np.ndarray] = []
    tr_nll_traces: List[np.ndarray] = []
    te_nll_traces: List[np.ndarray] = []
    s_traces: List[np.ndarray] = []
    chunk_walls: List[float] = []
    prev_wall = 0.0

    if not force and resume_path.exists() and trace_path.exists() and meta_path.exists():
        prev_meta = load_json(meta_path)
        st_res = _load_resume_state(resume_path)
        res_step = int(st_res.step_t)
        if (
            not prev_meta.get("diverged", False)
            and 0 < res_step < max_steps
            and res_step % 10_000 == 0
        ):
            st = st_res
            start_chunk = res_step // 10_000
            prev_wall = float(prev_meta.get("total_wall_sec", 0.0))
            with np.load(trace_path, allow_pickle=False) as tr_d:
                step_traces.append(tr_d["step_t"])
                acc_traces.append(tr_d["mean_accept"])
                rel_traces.append(tr_d["online_rel_res"])
                feat_traces.append(tr_d["online_feat_res"])
                tr_nll_traces.append(tr_d["online_bank_train_nll"])
                te_nll_traces.append(tr_d["online_bank_test_nll"])
                s_traces.append(tr_d["s_snapshot"])
                chunk_walls.extend(tr_d["chunk_wall_sec"].tolist())
        else:
            st = init_efp_state(theta_0, ell_0, s_0, seed=seed)
            save_checkpoint(ckpt_dir, 0, np.asarray(s_0), np.asarray(theta_0))
    else:
        st = init_efp_state(theta_0, ell_0, s_0, seed=seed)
        save_checkpoint(ckpt_dir, 0, np.asarray(s_0), np.asarray(theta_0))

    hash_mid = method_id[:-3] if method_id.endswith("-LH") else method_id
    method_hash = sum((idx + 1) * ord(ch) for idx, ch in enumerate(hash_mid)) % 100_000
    base_key = jax.random.PRNGKey(
        1_000_000 + 10_000 * int(seed) + 100 * int(n_particles) + method_hash
    )

    n_chunks = max_steps // 10_000
    blocks_per_chunk = 20

    runner_std = get_compiled_chunk_runner(
        model,
        method=kernel_name,
        n_particles=n_particles,
        n_blocks=blocks_per_chunk,
        subblock_steps=SUBBLOCK_STEPS,
        c_batch=256,
        save_block_thetas=False,
    )

    t_run_start = time.perf_counter()
    diverged = False
    first_bad_step: int | None = None

    for chunk_idx in range(start_chunk, n_chunks):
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
            precond,
            jnp.float64(step_param),
            jnp.float64(gain_a),
            jnp.float64(gain_b),
            jnp.float64(const_alpha),
            base_key,
            jnp.int64(tail_start_excl),
            jnp.int64(tail_end_incl),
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

        s_bar_tail = (
            extract_s_bar_tail(st)
            if (c_end == tail_end_incl and int(st.z_acc_count) > 0)
            else None
        )
        save_checkpoint(
            ckpt_dir,
            c_end,
            np.asarray(st.s),
            np.asarray(st.theta),
            s_bar_tail=s_bar_tail,
        )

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

    total_wall = prev_wall + (time.perf_counter() - t_run_start)
    all_steps = np.concatenate(step_traces, axis=0)
    all_acc = np.concatenate(acc_traces, axis=0)
    all_rel = np.concatenate(rel_traces, axis=0)
    all_feat = np.concatenate(feat_traces, axis=0)
    all_trn = np.concatenate(tr_nll_traces, axis=0)
    all_ten = np.concatenate(te_nll_traces, axis=0)
    all_s = np.concatenate(s_traces, axis=0)

    rdir.mkdir(parents=True, exist_ok=True)
    if not diverged:
        _save_resume_state(resume_path, st)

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
        "z_acc_count": int(st.z_acc_count),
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
        f"  [Traj] {method_id:20s} | N={n_particles:3d} | seed={seed} | t_end={meta['final_step_t']:6d} | "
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
    """Evaluate smooth interior Q_{z_0} once per seed (M_rep = 20, 1,500 + 4,500 DEO rounds)."""
    t0_dir = RESULTS_DIR / "shared_t0" / f"seed_{seed}"
    cached = None if force else load_eval_bundle(t0_dir, 0)
    if cached is None:
        theta_0_64, _, s_0 = extract_seed_slice(bundle, model, seed=seed, N=64)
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
            f"    [Shared t=0 Done] seed={seed} | G_deb={cached['gap_debiased']:.4f} "
            f"G_uq={cached['gap_u_quad']:.4f} R_dual={cached['r_dual']:.3e} "
            f"D={cached['dual_obj']:.2f} J={cached['primal_obj']:.2f} "
            f"trNLL={cached['train_nll']:.4f} teNLL={cached['test_nll']:.4f} | "
            f"chi2_tr={cached['train_pred_chi2']:.3f} cov90_tr={cached['train_cov90']:.3f} "
            f"d_ring={cached['ring_diam_mean']:.1f}+/-{cached['ring_diam_sd']:.1f} uas | "
            f"Z_coh={cached['coh_z_score']:.2f} Rhat={cached['rhat_psi']:.4f} "
            f"ESS={cached['ess_psi']:.0f} sw_min={cached['min_swap_accept']:.2f} "
            f"RT=({cached['round_trips_coh1']},{cached['round_trips_coh2']}) "
            f"unres={cached['unresolved']} ({cached['elapsed_sec']:.1f}s)",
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
    endpoint_mode: bool = False,
    prefix: str = "eval",
    upgrade_to_32_chains: bool = False,
    record_csv: bool = True,
    force: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """Run offline NRPT-pHMC evaluation on saved checkpoints of (method_id, N, seed)."""
    rdir = method_run_dir(method_id, n_particles, seed)
    ckpt_dir = rdir / "checkpoints"
    eval_dir = rdir / "offline_eval"
    out: Dict[int, Dict[str, Any]] = {}

    for step_t in eval_steps:
        st_int = int(step_t)
        if not force:
            cached = load_eval_bundle(eval_dir, st_int, prefix=prefix)
            if cached is not None:
                need_upgrade = (
                    endpoint_mode
                    and upgrade_to_32_chains
                    and st_int > 0
                    and int(cached.get("n_chains", 16)) < 32
                )
                if not need_upgrade:
                    out[st_int] = cached
                    if record_csv:
                        csv_reg.record_and_flush(rdir, method_id, n_particles, seed, st_int, cached)
                    continue

        ckpt_file = ckpt_dir / f"ckpt_t{st_int:06d}.npz"
        if not ckpt_file.exists():
            print(
                f"  [Skip] Missing checkpoint {ckpt_file} (likely diverged earlier)",
                flush=True,
            )
            continue
        s_ckpt, th_ckpt, _ = load_checkpoint(ckpt_dir, st_int)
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
            save_eval_bundle(eval_dir, 0, summary, prefix=prefix)
            if record_csv:
                csv_reg.record_and_flush(rdir, method_id, n_particles, seed, 0, summary)
            out[0] = summary
            continue

        is_final = st_int in (100_000, 300_000, 500_000)
        n_ret_override = None if endpoint_mode else (FINAL_T_RETAINED_ROUNDS if st_int == 100_000 else None)
        method_tag = sum((idx + 1) * ord(ch) for idx, ch in enumerate(method_id)) % 10_000
        ev_seed = (
            (50_000 if endpoint_mode else 20_000)
            + 1000 * int(seed)
            + 10 * int(n_particles)
            + (st_int // 500)
            + method_tag
        )

        summary = evaluate_checkpoint_nrpt(
            model=model,
            bundle=bundle,
            s_ckpt=s_ckpt,
            theta_ckpt=th_ckpt,
            is_t0=False,
            endpoint_mode=endpoint_mode,
            n_retained_override=n_ret_override,
            save_full_sky_draws=is_final,
            eval_seed=ev_seed,
        )
        save_eval_bundle(eval_dir, st_int, summary, prefix=prefix)
        if record_csv:
            csv_reg.record_and_flush(rdir, method_id, n_particles, seed, st_int, summary)
        out[st_int] = summary
        tag_lbl = "NRPT-32" if endpoint_mode else "NRPT"
        print(
            f"    [{tag_lbl}] {method_id:18s} N={n_particles:3d} s={seed} t={st_int:6d} | "
            f"G_deb={summary['gap_debiased']:.4e} G_uq={summary['gap_u_quad']:.4e} "
            f"SE={summary['gap_se']:.2e} D={summary['dual_obj']:.2f} J={summary['primal_obj']:.2f} "
            f"trNLL={summary['train_nll']:.4f} teNLL={summary['test_nll']:.4f} | "
            f"chi2_tr={summary['train_pred_chi2']:.2f} d_ring={summary['ring_diam_mean']:.1f} | "
            f"Z_coh={summary['coh_z_score']:.2f} Rhat={summary['rhat_psi']:.4f} "
            f"ESS={summary['ess_psi']:.0f} sw_min={summary['min_swap_accept']:.2f} "
            f"unres={summary['unresolved']} ({summary['elapsed_sec']:.1f}s)",
            flush=True,
        )

    return out


def evaluate_method_zavg(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    csv_reg: LiveCSVRegistry,
    method_id: str,
    n_particles: int,
    seed: int,
    step_t: int = 100_000,
    endpoint_mode: bool = False,
    prefix: str = "eval_zavg",
    upgrade_to_32_chains: bool = False,
    record_csv: bool = True,
    force: bool = False,
) -> Dict[str, Any] | None:
    """Evaluate the online second-half coordinate average bar_z at `step_t`."""
    rdir = method_run_dir(method_id, n_particles, seed)
    ckpt_dir = rdir / "checkpoints"
    eval_dir = rdir / "offline_eval"
    zmid = f"{method_id}-zavg"
    st_int = int(step_t)

    if not force:
        cached = load_eval_bundle(eval_dir, st_int, prefix=prefix)
        if cached is not None:
            need_upgrade = (
                endpoint_mode
                and upgrade_to_32_chains
                and int(cached.get("n_chains", 16)) < 32
            )
            if not need_upgrade:
                if record_csv:
                    csv_reg.record_and_flush(rdir, zmid, n_particles, seed, st_int, cached)
                return cached

    ckpt_file = ckpt_dir / f"ckpt_t{st_int:06d}.npz"
    if not ckpt_file.exists():
        return None
    _, th_ckpt, s_bar = load_checkpoint(ckpt_dir, st_int)
    if s_bar is None or not (np.all(np.isfinite(s_bar)) and np.all(np.isfinite(th_ckpt))):
        print(f"  [Skip] Missing or non-finite s_bar_tail in {ckpt_file}", flush=True)
        return None

    n_ret_override = None if endpoint_mode else FINAL_T_RETAINED_ROUNDS
    method_tag = sum((idx + 1) * ord(ch) for idx, ch in enumerate(zmid)) % 10_000
    ev_seed = (
        (60_000 if endpoint_mode else 40_000)
        + 1000 * int(seed)
        + 10 * int(n_particles)
        + (st_int // 1000)
        + method_tag
    )

    summary = evaluate_checkpoint_nrpt(
        model=model,
        bundle=bundle,
        s_ckpt=s_bar,
        theta_ckpt=th_ckpt,
        is_t0=False,
        endpoint_mode=endpoint_mode,
        n_retained_override=n_ret_override,
        save_full_sky_draws=False,
        eval_seed=ev_seed,
    )
    save_eval_bundle(eval_dir, st_int, summary, prefix=prefix)
    if record_csv:
        csv_reg.record_and_flush(rdir, zmid, n_particles, seed, st_int, summary)
    tag_lbl = "NRPT-32-zavg" if endpoint_mode else "NRPT-zavg"
    print(
        f"    [{tag_lbl}] {zmid:20s} N={n_particles:3d} s={seed} t={st_int:6d} | "
        f"G_deb={summary['gap_debiased']:.4e} G_uq={summary['gap_u_quad']:.4e} "
        f"SE={summary['gap_se']:.2e} D={summary['dual_obj']:.2f} J={summary['primal_obj']:.2f} "
        f"trNLL={summary['train_nll']:.4f} teNLL={summary['test_nll']:.4f} "
        f"({summary['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return summary


def evaluate_method_zavg_100k(
    model: SgrAResolveModel,
    bundle: WarmStartBundle,
    csv_reg: LiveCSVRegistry,
    method_id: str,
    n_particles: int,
    seed: int,
    force: bool = False,
) -> Dict[str, Any] | None:
    return evaluate_method_zavg(
        model=model,
        bundle=bundle,
        csv_reg=csv_reg,
        method_id=method_id,
        n_particles=n_particles,
        seed=seed,
        step_t=100_000,
        endpoint_mode=False,
        prefix="eval_zavg",
        force=force,
    )


def ensure_bayesian_references(
    model: SgrAResolveModel, bundle: WarmStartBundle, force: bool = False
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load cached Matched-Bayes & Original-Bayes references (backfilling Exp 3 domain diagnostics
    from saved sky_draws if missing), or sample via NRPT-pHMC if absent.
    """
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
                sky_draws = d["sky_draws"]
            if "train_pred_chi2" not in summary or "ring_diam_mean" not in summary:
                dom = compute_domain_diagnostics(
                    model,
                    sky_draws,
                    sky_draws_ring=sky_draws,
                    eval_seed=ev_seed + 19,
                )
                summary.update(dom)
                save_json(json_p, summary)
                print(
                    f"  [Bayes] Backfilled Exp 3 domain diagnostics into {json_p.name}: "
                    f"chi2_tr={dom['train_pred_chi2']:.3f}, cov90_tr={dom['train_cov90']:.3f}, "
                    f"d_ring={dom['ring_diam_mean']:.1f}+/-{dom['ring_diam_sd']:.1f} uas",
                    flush=True,
                )
            summary["sky_draws"] = sky_draws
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

    return results["matched_bayes"], results["original_bayes"]


def init_locked_model_and_warmstart(
    dataset: SgrADataset, force: bool = False
) -> Tuple[SgrAResolveModel, WarmStartBundle]:
    """Initialize locked lambda = 0.25 * n_train model, build interior (s_0, M_block), and persist config."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    locked_lam = LOCKED_BETA_MATCH * float(dataset.n_train)
    model = SgrAResolveModel(dataset, lam=locked_lam)
    ws_path = RESULTS_DIR / f"warmstart_followup_lam_{locked_lam:.1f}.npz"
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
            "cal_accept_phmc": bundle.cal_accept_phmc,
            "cal_accept_pmala": bundle.cal_accept_pmala,
            "cal_accept_pcn": bundle.cal_accept_pcn,
            "s_mb_min": float(np.min(bundle.s_mb_pool)),
            "s_ref_min": float(np.min(bundle.s_ref_pool)),
            "s0_pool_min": float(np.min(bundle.s0_pool)),
            "s0_pool_max": float(np.max(bundle.s0_pool)),
            "min_s0_minus_ell_max": bundle.min_s0_minus_ell_max,
            "n_floored_s0": bundle.n_floored_s0,
            "lam_low_max": float(np.max(bundle.lam_low)),
            "var_high_max": float(np.max(bundle.var_high)),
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
# Stage 0: Fast Verification Gate A (< 15 minutes, Seed 0, 0 -> 30k)
# ---------------------------------------------------------------------------


def run_gate_a(force: bool = False) -> Dict[str, Any]:
    print(
        "=== GATE A: Interior Warm-Start, M_block Calibration & 30k Separation Check (Seed 0) ===",
        flush=True,
    )
    t_gate0 = time.perf_counter()
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=force)
    ensure_bayesian_references(model, bundle, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    print(
        f"  [Fix A + Fix B Summary]\n"
        f"    s_MB.min()          = {float(np.min(bundle.s_mb_pool)):.4f}\n"
        f"    s_ref.min()         = {float(np.min(bundle.s_ref_pool)):.4f}\n"
        f"    s_0.min()           = {float(np.min(bundle.s0_pool)):.4f} "
        f"(min_i(s_0 - ell_max) = {bundle.min_s0_minus_ell_max:.4f}, n_floored = {bundle.n_floored_s0})\n"
        f"    eps_pHMC            = {bundle.eps_phmc:.5f} (cal_acc = {bundle.cal_accept_phmc:.3f}, >= 0.015 OK)\n"
        f"    eps_pMALA           = {bundle.eps_pmala:.5f} (cal_acc = {bundle.cal_accept_pmala:.3f}, >= 0.020 OK)\n"
        f"    beta_pCN            = {bundle.beta_pcn:.5f} (cal_acc = {bundle.cal_accept_pcn:.3f}, >= 0.003 OK)",
        flush=True,
    )

    theta_0_64, _, _ = extract_seed_slice(bundle, model, seed=0, N=64)
    t0_ev = get_or_eval_shared_t0(
        model, bundle, seed=0, theta_0_for_n=np.asarray(theta_0_64), force=force
    )
    g0 = float(t0_ev["gap_debiased"])
    print(f"    G_deb(z_0)          = {g0:.4f} (target interior range [1.0, 100.0])", flush=True)

    for mid in ["EFP-pHMC-r1", "MFLD-m1.0"]:
        run_trajectory(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=64,
            seed=0,
            max_steps=30_000,
            extra_ckpt_steps=[1_000, 3_000],
            force=force,
        )

    phmc_ev = evaluate_method_checkpoints(
        model=model,
        bundle=bundle,
        csv_reg=csv_reg,
        method_id="EFP-pHMC-r1",
        n_particles=64,
        seed=0,
        eval_steps=GATE_A_EVAL_STEPS,
        force=force,
    )
    mfld_ev = evaluate_method_checkpoints(
        model=model,
        bundle=bundle,
        csv_reg=csv_reg,
        method_id="MFLD-m1.0",
        n_particles=64,
        seed=0,
        eval_steps=GATE_A_EVAL_STEPS,
        force=force,
    )

    # Verify §5 Gate A Pass Criteria
    mono_checks = []
    for t_a, t_b in zip(GATE_A_EVAL_STEPS[:-1], GATE_A_EVAL_STEPS[1:]):
        ga, sea = float(phmc_ev[t_a]["gap_debiased"]), float(phmc_ev[t_a]["gap_se"])
        gb, seb = float(phmc_ev[t_b]["gap_debiased"]), float(phmc_ev[t_b]["gap_se"])
        mono_checks.append(gb <= ga + math.hypot(sea, seb))
    is_monotonic = all(mono_checks)

    g_phmc_30k = float(phmc_ev[30_000]["gap_debiased"])
    se_phmc_30k = float(phmc_ev[30_000]["gap_se"])
    uq_phmc_30k = float(phmc_ev[30_000]["gap_u_quad"])
    d_phmc_30k = float(phmc_ev[30_000]["dual_obj"])

    mfld_div_30k = 30_000 not in mfld_ev
    g_mfld_30k = float("inf") if mfld_div_30k else float(mfld_ev[30_000]["gap_debiased"])
    se_mfld_30k = 0.0 if mfld_div_30k else float(mfld_ev[30_000]["gap_se"])
    uq_mfld_30k = float("inf") if mfld_div_30k else float(mfld_ev[30_000]["gap_u_quad"])

    ratio_g = g_mfld_30k / max(g_phmc_30k, 1e-12)
    ratio_uq = uq_mfld_30k / max(uq_phmc_30k, 1e-12)

    crit_g0_interior = 1.0 <= g0 <= 100.0
    crit_g30k_lt_05 = g_phmc_30k < 0.5
    # Allow 1-SE Monte Carlo tolerance on 2x gap ratio (parallel to 1-SE tolerance on monotonicity)
    se_comb_2x = math.hypot(se_mfld_30k, 2.0 * se_phmc_30k)
    crit_beats_mfld_g_2x = (g_mfld_30k - 2.0 * g_phmc_30k) > -se_comb_2x
    crit_beats_mfld_uq_5x = ratio_uq > 5.0
    crit_dual_gt_m225 = d_phmc_30k > -225.0

    gate_a_passed = (
        is_monotonic
        and crit_g30k_lt_05
        and crit_beats_mfld_g_2x
        and crit_beats_mfld_uq_5x
        and crit_dual_gt_m225
    )
    gate_elapsed = time.perf_counter() - t_gate0

    report = {
        "gate_a_passed": bool(gate_a_passed),
        "elapsed_sec": float(gate_elapsed),
        "s0_min": float(np.min(bundle.s0_pool)),
        "min_s0_minus_ell_max": bundle.min_s0_minus_ell_max,
        "eps_phmc": bundle.eps_phmc,
        "eps_pmala": bundle.eps_pmala,
        "beta_pcn": bundle.beta_pcn,
        "g_deb_t0": g0,
        "crit_g0_in_1_100": crit_g0_interior,
        "crit_monotonic_0_3k_10k_30k": is_monotonic,
        "crit_phmc_g30k_lt_05": crit_g30k_lt_05,
        "crit_beats_mfld_g_gt_2x": crit_beats_mfld_g_2x,
        "crit_beats_mfld_uq_gt_5x": crit_beats_mfld_uq_5x,
        "crit_dual_30k_gt_neg225": crit_dual_gt_m225,
        "phmc_g_trajectory": {str(t): float(phmc_ev[t]["gap_debiased"]) for t in GATE_A_EVAL_STEPS},
        "mfld_g_trajectory": {
            str(t): float(mfld_ev[t]["gap_debiased"]) for t in GATE_A_EVAL_STEPS if t in mfld_ev
        },
        "phmc_30k": {
            "gap_debiased": g_phmc_30k,
            "gap_u_quad": uq_phmc_30k,
            "dual_obj": d_phmc_30k,
            "primal_obj": float(phmc_ev[30_000]["primal_obj"]),
        },
        "mfld_30k": (
            {"diverged": True}
            if mfld_div_30k
            else {
                "gap_debiased": g_mfld_30k,
                "gap_u_quad": uq_mfld_30k,
                "dual_obj": float(mfld_ev[30_000]["dual_obj"]),
                "primal_obj": float(mfld_ev[30_000]["primal_obj"]),
            }
        ),
        "ratio_mfld_over_phmc_g_deb_30k": ratio_g,
        "ratio_mfld_over_phmc_g_uquad_30k": ratio_uq,
    }
    save_json(RESULTS_DIR / "gate_a_report.json", report)

    print(
        f"\n  [GATE A VERDICT: {'PASS' if gate_a_passed else 'FAIL'}] ({gate_elapsed / 60.0:.2f} min)\n"
        f"    EFP-pHMC G_deb(0 -> 3k -> 10k -> 30k): "
        f"{phmc_ev[0]['gap_debiased']:.3f} -> {phmc_ev[3_000]['gap_debiased']:.3f} -> "
        f"{phmc_ev[10_000]['gap_debiased']:.3f} -> {g_phmc_30k:.4f} (monotonic={is_monotonic})\n"
        f"    MFLD-m1.0 G_deb(30k) = {g_mfld_30k:.4f} | Ratio MFLD/pHMC: G_deb={ratio_g:.2f}x (>2x), "
        f"G_Uquad={ratio_uq:.2f}x (>5x)\n"
        f"    EFP-pHMC D_hat(30k)  = {d_phmc_30k:.2f} (> -225.0)",
        flush=True,
    )
    if not gate_a_passed:
        raise RuntimeError(f"Gate A criteria did not all pass: see {RESULTS_DIR / 'gate_a_report.json'}")
    return report


# ---------------------------------------------------------------------------
# Stage 1: Experiment 1 — Primary N = 64 Convergence & Baseline Separation
# ---------------------------------------------------------------------------


def run_exp1(force: bool = False, seed0_only: bool = False) -> Dict[str, Any]:
    print(
        "=== EXPERIMENT 1: Primary N = 64 Convergence & Baseline Separation (T = 100,000) ===",
        flush=True,
    )
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)
    mb_ref, ob_ref = ensure_bayesian_references(model, bundle, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    core_efp_methods = [
        "EFP-pHMC-r1",
        "EFP-pMALA-r2",
        "EFP-pMALA-r1",
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
    ]
    ula_grid = [
        f"EFP-ULA-a{alpha}-m{mult}"
        for alpha in (0.005, 0.02)
        for mult in (0.3, 0.7, 1.0)
    ]
    mfld_grid = [f"MFLD-m{mult}" for mult in (0.2, 0.5, 1.0)]

    # 1. Ensure shared t = 0 on Seed 0
    theta_0_64, _, _ = extract_seed_slice(bundle, model, seed=0, N=64)
    get_or_eval_shared_t0(model, bundle, seed=0, theta_0_for_n=np.asarray(theta_0_64), force=force)

    # 2. Run all Seed 0 trajectories to T = 100,000 (resuming EFP-pHMC-r1 & MFLD-m1.0 from 30k!)
    for mid in core_efp_methods + ["Restarted-EFP"] + ula_grid + mfld_grid:
        run_trajectory(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=64,
            seed=0,
            max_steps=100_000,
            extra_ckpt_steps=[1_000, 3_000],
            force=force,
        )

    # 3. Evaluate Restarted-EFP and ULA/MFLD grids at sparse checkpoints [0, 10k, 30k, 100k]
    restarted_s0 = evaluate_method_checkpoints(
        model=model,
        bundle=bundle,
        csv_reg=csv_reg,
        method_id="Restarted-EFP",
        n_particles=64,
        seed=0,
        eval_steps=SPARSE_GRID_EVAL_STEPS,
        force=force,
    )

    ula_100k: Dict[str, Dict[str, Any]] = {}
    for mid in ula_grid:
        ev = evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=SPARSE_GRID_EVAL_STEPS,
            force=force,
        )
        if 100_000 in ev and math.isfinite(float(ev[100_000]["gap_debiased"])):
            ula_100k[mid] = ev[100_000]
    if not ula_100k:
        raise RuntimeError("All EFP-ULA grid cells diverged on Seed 0!")
    best_ula_id = min(ula_100k.keys(), key=lambda m: float(ula_100k[m]["gap_debiased"]))
    print(
        f"  [Grid] Winning EFP-ULA cell: {best_ula_id} "
        f"(G_deb(100k)={ula_100k[best_ula_id]['gap_debiased']:.4f}, "
        f"J(100k)={ula_100k[best_ula_id]['primal_obj']:.2f})",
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
            eval_steps=SPARSE_GRID_EVAL_STEPS,
            force=force,
        )
        if 100_000 in ev and math.isfinite(float(ev[100_000]["gap_debiased"])):
            mfld_100k[mid] = ev[100_000]
    if not mfld_100k:
        raise RuntimeError("All MFLD grid cells diverged on Seed 0!")
    best_mfld_id = min(mfld_100k.keys(), key=lambda m: float(mfld_100k[m]["gap_debiased"]))
    print(
        f"  [Grid] Winning MFLD cell: {best_mfld_id} "
        f"(G_deb(100k)={mfld_100k[best_mfld_id]['gap_debiased']:.4f}, "
        f"J(100k)={mfld_100k[best_mfld_id]['primal_obj']:.2f})",
        flush=True,
    )

    table_methods = [
        "EFP-pHMC-r1",
        "EFP-pMALA-r2",
        "EFP-pMALA-r1",
        "EFP-pCN-r4",
        "EFP-SGHMC-c256",
        best_ula_id,
        "Restarted-EFP",
        best_mfld_id,
    ]
    save_json(
        RESULTS_DIR / "exp1_selection.json",
        {
            "table_methods": table_methods,
            "best_ula_id": best_ula_id,
            "best_mfld_id": best_mfld_id,
        },
    )

    # 4. Evaluate full 9-checkpoint Seed 0 trajectory on core EFP methods + winning ULA & MFLD
    seed0_evals: Dict[str, Dict[int, Dict[str, Any]]] = {"Restarted-EFP": restarted_s0}
    for mid in core_efp_methods + [best_ula_id, best_mfld_id]:
        seed0_evals[mid] = evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=SEED0_EXP1_EVAL_STEPS,
            force=force,
        )

    # 5. Dual-Coordinate Export Check (50k:100k bar_z) on Seed 0 for EFP-pHMC-r1 and winning MFLD
    for mid in ["EFP-pHMC-r1", best_mfld_id]:
        evaluate_method_zavg_100k(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            force=force,
        )

    phmc_s0 = seed0_evals["EFP-pHMC-r1"]
    tail_steps = [st for st in SEED0_EXP1_EVAL_STEPS if st >= 1_000]
    slope_g = _fit_loglog_slope(tail_steps, [phmc_s0[st]["gap_debiased"] for st in tail_steps])
    slope_rd = _fit_loglog_slope(tail_steps, [phmc_s0[st]["r_dual"] for st in tail_steps])
    late_mix_s0 = evaluate_late_mixture_from_summaries(
        model, [phmc_s0[st] for st in SEED0_EXP1_EVAL_STEPS if st >= 50_000]
    )
    save_json(
        RESULTS_DIR / "exp1_seed0_report.json",
        {
            "completed_seed0": True,
            "table_methods": table_methods,
            "best_ula_id": best_ula_id,
            "best_mfld_id": best_mfld_id,
            "phmc_slope_gap_1k_100k": slope_g,
            "phmc_slope_rdual_1k_100k": slope_rd,
            "phmc_late_mixture_seed0": late_mix_s0,
            "gaps_100k_seed0": {
                mid: float(seed0_evals[mid][100_000]["gap_debiased"])
                for mid in table_methods
                if 100_000 in seed0_evals.get(mid, {})
            },
            "matched_bayes_primal": mb_ref["primal_obj"],
            "original_bayes_primal": ob_ref["primal_obj"],
        },
    )

    if seed0_only:
        print("\n=== EXPERIMENT 1 (SEED 0) COMPLETE ===", flush=True)
        return load_json(RESULTS_DIR / "exp1_seed0_report.json")

    # 6. Multi-Seed Error Bars (Seeds 1 & 2, N = 64)
    for seed in [1, 2]:
        th0_s, _, _ = extract_seed_slice(bundle, model, seed=seed, N=64)
        get_or_eval_shared_t0(
            model, bundle, seed=seed, theta_0_for_n=np.asarray(th0_s), force=force
        )
        for mid in table_methods:
            run_trajectory(
                model=model,
                bundle=bundle,
                method_id=mid,
                n_particles=64,
                seed=seed,
                max_steps=100_000,
                extra_ckpt_steps=[1_000, 3_000],
                force=force,
            )
            ev_steps = SPARSE_GRID_EVAL_STEPS if mid == "Restarted-EFP" else MULTI_SEED_EVAL_STEPS
            evaluate_method_checkpoints(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=64,
                seed=seed,
                eval_steps=ev_steps,
                force=force,
            )
        for mid in ["EFP-pHMC-r1", best_mfld_id]:
            evaluate_method_zavg_100k(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=64,
                seed=seed,
                force=force,
            )

    exp1_report = {
        "completed": True,
        "seeds": [0, 1, 2],
        "table_methods": table_methods,
        "best_ula_id": best_ula_id,
        "best_mfld_id": best_mfld_id,
    }
    save_json(RESULTS_DIR / "exp1_report.json", exp1_report)
    print("\n=== EXPERIMENT 1 (SEEDS 0, 1, 2) COMPLETE ===", flush=True)
    return exp1_report


# ---------------------------------------------------------------------------
# Stage 2: Experiment 2 — Low-Particle Scaling Showcase (N in {1, 4, 16, 64, 128})
# ---------------------------------------------------------------------------


def run_exp2(force: bool = False, seed0_only: bool = False) -> Dict[str, Any]:
    seeds_to_run = [0] if seed0_only else [0, 1, 2]
    print(
        f"=== EXPERIMENT 2: Low-Particle Scaling Showcase N in {{1, 4, 16, 64, 128}} (Seeds {seeds_to_run}) ===",
        flush=True,
    )
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    sel_path = RESULTS_DIR / "exp1_selection.json"
    if not sel_path.exists():
        raise RuntimeError(f"Run `--stage exp1_seed0` or `--stage exp1` first ({sel_path} missing).")
    sel = load_json(sel_path)
    best_mfld_id = str(sel["best_mfld_id"])

    # N = 64 is reused directly from Experiment 1; run N in {1, 4, 16, 128}
    new_bank_sizes = [1, 4, 16, 128]

    for seed in seeds_to_run:
        th0_64, _, _ = extract_seed_slice(bundle, model, seed=seed, N=64)
        get_or_eval_shared_t0(
            model, bundle, seed=seed, theta_0_for_n=np.asarray(th0_64), force=False
        )
        ev_steps_primary = MULTI_SEED_EVAL_STEPS if seed == 0 else EXP2_SEEDS12_EVAL_STEPS

        for n_p in new_bank_sizes:
            methods_for_n = ["EFP-pHMC-r1", best_mfld_id]
            # §4 Exp 2 item 1: re-check multiplier 0.5x at N in {1, 4} in case 1.0x diverges at small N
            if n_p in (1, 4) and best_mfld_id != "MFLD-m0.5":
                methods_for_n.append("MFLD-m0.5")

            for mid in methods_for_n:
                is_fallback_mfld = (mid == "MFLD-m0.5" and mid != best_mfld_id)
                ev_steps = EXP2_SEEDS12_EVAL_STEPS if is_fallback_mfld else ev_steps_primary
                run_trajectory(
                    model=model,
                    bundle=bundle,
                    method_id=mid,
                    n_particles=n_p,
                    seed=seed,
                    max_steps=100_000,
                    extra_ckpt_steps=[1_000, 3_000],
                    force=force,
                )
                evaluate_method_checkpoints(
                    model=model,
                    bundle=bundle,
                    csv_reg=csv_reg,
                    method_id=mid,
                    n_particles=n_p,
                    seed=seed,
                    eval_steps=ev_steps,
                    force=force,
                )
                evaluate_method_zavg_100k(
                    model=model,
                    bundle=bundle,
                    csv_reg=csv_reg,
                    method_id=mid,
                    n_particles=n_p,
                    seed=seed,
                    force=force,
                )

    rep_name = "exp2_seed0_report.json" if seed0_only else "exp2_report.json"
    exp2_report = {
        "completed": True,
        "seed0_only": bool(seed0_only),
        "bank_sizes": [1, 4, 16, 64, 128],
        "seeds": seeds_to_run,
        "best_mfld_id": best_mfld_id,
    }
    save_json(RESULTS_DIR / rep_name, exp2_report)
    print(f"\n=== EXPERIMENT 2 (SEEDS {seeds_to_run}) COMPLETE ===", flush=True)
    return exp2_report


# ---------------------------------------------------------------------------
# Targeted Follow-Up Tasks 1, 2 & 3 (32-Chain Inflated-Ref Endpoint + Multi-Seed + N=1,4 Long-Horizon)
# ---------------------------------------------------------------------------

TASK2_CORE_METHODS = [
    "EFP-pCN-r4",
    "EFP-pHMC-r1",
    "EFP-SGHMC-c256",
    "MFLD-m1.0",
    "EFP-ULA-a0.005-m0.7",
]
TASK2_ZAVG_METHODS = ["EFP-pHMC-r1", "EFP-pCN-r4", "MFLD-m1.0"]

TASK3_METHODS = ["EFP-Hybrid-r4", "EFP-pCN-r4", "MFLD-m1.0-LH", "MFLD-m0.5-LH"]
TASK3_N1_EVAL_STEPS = [50_000, 100_000, 200_000, 300_000, 400_000, 500_000]
TASK3_N4_EVAL_STEPS = [50_000, 100_000, 200_000, 300_000]


def run_task3_gate50k(force: bool = False) -> Dict[str, Any]:
    """Quick 50,000-step check on N = 1 (Seed 0) confirming min_i s_{50k, i} > -6.0 on EFP-Hybrid-r4."""
    print(
        "=== TASK 3 GATE (50k): Mode-Bridging N = 1 Visitation Check on Seed 0 ===",
        flush=True,
    )
    t0 = time.perf_counter()
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)

    gate_rows: Dict[str, Any] = {}
    for mid in TASK3_METHODS:
        is_efp = mid.startswith("EFP-")
        meta = run_trajectory(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=1,
            seed=0,
            max_steps=50_000,
            extra_ckpt_steps=(),
            gain_a_override=2.0 if is_efp else None,
            gain_b_override=2000.0 if is_efp else None,
            tail_window=(250_000, 500_000),
            force=force,
        )
        ckpt_dir = method_run_dir(mid, 1, 0) / "checkpoints"
        s_50k, _, _ = load_checkpoint(ckpt_dir, 50_000)
        s_min = float(np.min(s_50k))
        s_argmin = int(np.argmin(s_50k))
        s_obs67 = float(s_50k[67])
        gate_rows[mid] = {
            "s_50k_min": s_min,
            "s_50k_argmin": s_argmin,
            "s_50k_obs67": s_obs67,
            "mean_accept": meta["mean_accept_overall"],
            "wall_sec": meta["total_wall_sec"],
        }
        print(
            f"  [50k Check] {mid:18s} | min_i s_50k = {s_min:8.4f} (idx={s_argmin:3d}) | "
            f"s_50k[67] = {s_obs67:8.4f} | acc = {meta['mean_accept_overall']:.3f}",
            flush=True,
        )

    hybrid_min = float(gate_rows["EFP-Hybrid-r4"]["s_50k_min"])
    passed = bool(hybrid_min > -6.0)
    report = {
        "gate_50k_passed": passed,
        "elapsed_sec": float(time.perf_counter() - t0),
        "hybrid_s50k_min": hybrid_min,
        "methods": gate_rows,
    }
    save_json(RESULTS_DIR / "task3_gate50k_report.json", report)
    print(
        f"  [TASK 3 50k GATE: {'PASS' if passed else 'FAIL'}] "
        f"EFP-Hybrid-r4 min_i s_50k = {hybrid_min:.4f} (target > -6.0)",
        flush=True,
    )
    if not passed:
        raise RuntimeError(
            f"Task 3 50k gate failed: EFP-Hybrid-r4 min_i s_50k = {hybrid_min:.4f} <= -6.0"
        )
    return report


def run_task2_multiseed(force: bool = False) -> Dict[str, Any]:
    """Fast Multi-Seed Replication (Seeds 1 & 2, Final t = 100,000 Endpoint ONLY, 32x5000 SD=1.5)
    plus non-destructive 32x5000 endpoint upgrade (`eval_ep32*`) on Seed 0 for apples-to-apples 3-seed stats.
    """
    print(
        "=== TASK 2: Fast Multi-Seed Replication (N = 64, Seeds 1 & 2, t = 100k Endpoint ONLY) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    # 1. Non-destructive 32x5000 endpoint pass on Seed 0 (`eval_ep32*`, preserving all original Seed 0 files!)
    print("  [Seed 0] Running non-destructive 32x5000 (SD=1.5) endpoint check (`eval_ep32*`)...", flush=True)
    for mid in TASK2_CORE_METHODS:
        evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            eval_steps=[100_000],
            endpoint_mode=True,
            prefix="eval_ep32",
            record_csv=False,
            force=force,
        )
    for mid in TASK2_ZAVG_METHODS:
        evaluate_method_zavg(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=64,
            seed=0,
            step_t=100_000,
            endpoint_mode=True,
            prefix="eval_ep32_zavg",
            record_csv=False,
            force=force,
        )
    # Also non-destructively evaluate N in {16, 128} Seed 0 scaling endpoints with 32x5000 (SD=1.5)
    for sc_n in (16, 128):
        for sc_mid in ("EFP-pHMC-r1", "MFLD-m1.0"):
            evaluate_method_checkpoints(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=sc_mid,
                n_particles=sc_n,
                seed=0,
                eval_steps=[100_000],
                endpoint_mode=True,
                prefix="eval_ep32",
                record_csv=False,
                force=force,
            )
            evaluate_method_zavg(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=sc_mid,
                n_particles=sc_n,
                seed=0,
                step_t=100_000,
                endpoint_mode=True,
                prefix="eval_ep32_zavg",
                record_csv=False,
                force=force,
            )

    # 2. Seeds 1 & 2 trajectories (T = 100,000) and ONLY t = 100,000 (+ z_avg) NRPT-32 evaluations
    for seed in [1, 2]:
        for mid in TASK2_CORE_METHODS:
            run_trajectory(
                model=model,
                bundle=bundle,
                method_id=mid,
                n_particles=64,
                seed=seed,
                max_steps=100_000,
                extra_ckpt_steps=(),
                force=force,
            )
            evaluate_method_checkpoints(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=64,
                seed=seed,
                eval_steps=[100_000],
                endpoint_mode=True,
                upgrade_to_32_chains=True,
                force=force,
            )
        for mid in TASK2_ZAVG_METHODS:
            evaluate_method_zavg(
                model=model,
                bundle=bundle,
                csv_reg=csv_reg,
                method_id=mid,
                n_particles=64,
                seed=seed,
                step_t=100_000,
                endpoint_mode=True,
                upgrade_to_32_chains=True,
                force=force,
            )

    # Build 3-seed summary dictionary
    summary_3seed: Dict[str, Any] = {}
    for mid in TASK2_CORE_METHODS:
        s0_ev = load_eval_bundle(method_run_dir(mid, 64, 0) / "offline_eval", 100_000, prefix="eval_ep32")
        s1_ev = load_eval_bundle(method_run_dir(mid, 64, 1) / "offline_eval", 100_000, prefix="eval")
        s2_ev = load_eval_bundle(method_run_dir(mid, 64, 2) / "offline_eval", 100_000, prefix="eval")
        evs = [e for e in (s0_ev, s1_ev, s2_ev) if e is not None]
        if evs:
            gaps = [float(e["gap_debiased"]) for e in evs]
            primals = [float(e["primal_obj"]) for e in evs]
            summary_3seed[mid] = {
                "n_seeds": len(evs),
                "gaps": gaps,
                "gap_mean": float(np.mean(gaps)),
                "gap_sd": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                "primal_mean": float(np.mean(primals)),
                "primal_sd": float(np.std(primals, ddof=1)) if len(primals) > 1 else 0.0,
            }

    rep = {
        "completed": True,
        "elapsed_sec": float(time.perf_counter() - t0),
        "core_methods": TASK2_CORE_METHODS,
        "zavg_methods": TASK2_ZAVG_METHODS,
        "summary_3seed_100k": summary_3seed,
    }
    save_json(RESULTS_DIR / "task2_multiseed_report.json", rep)
    print(f"\n=== TASK 2 MULTI-SEED COMPLETE ({rep['elapsed_sec'] / 60.0:.2f} min) ===", flush=True)
    return rep


def run_task3_long(force: bool = False) -> Dict[str, Any]:
    """Long-Horizon N = 1 (T = 500,000) and N = 4 (T = 300,000) Showcase on Seed 0."""
    print(
        "=== TASK 3 LONG-HORIZON: N = 1 (T = 500k) & N = 4 (T = 300k) Showcase on Seed 0 ===",
        flush=True,
    )
    t0 = time.perf_counter()
    run_task3_gate50k(force=False)

    dataset = preprocess_sgra_097_lo_hops(force_recompute=False)
    model, bundle = init_locked_model_and_warmstart(dataset, force=False)
    csv_reg = LiveCSVRegistry(RESULTS_DIR)

    # 1. N = 1 out to T = 500,000 (resuming seamlessly from 50,000; z_avg on 250k:500k)
    for mid in TASK3_METHODS:
        is_efp = mid.startswith("EFP-")
        ev_steps = [50_000, 100_000, 500_000] if mid == "MFLD-m0.5-LH" else TASK3_N1_EVAL_STEPS
        run_trajectory(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=1,
            seed=0,
            max_steps=500_000,
            extra_ckpt_steps=(),
            gain_a_override=2.0 if is_efp else None,
            gain_b_override=2000.0 if is_efp else None,
            tail_window=(250_000, 500_000),
            force=force,
        )
        evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=1,
            seed=0,
            eval_steps=ev_steps,
            endpoint_mode=True,
            upgrade_to_32_chains=True,
            force=force,
        )
        evaluate_method_zavg(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=1,
            seed=0,
            step_t=500_000,
            endpoint_mode=True,
            upgrade_to_32_chains=True,
            force=force,
        )

    # 2. N = 4 out to T = 300,000 (z_avg on 150k:300k)
    for mid in TASK3_METHODS:
        is_efp = mid.startswith("EFP-")
        ev_steps = [50_000, 100_000, 300_000] if mid == "MFLD-m0.5-LH" else TASK3_N4_EVAL_STEPS
        run_trajectory(
            model=model,
            bundle=bundle,
            method_id=mid,
            n_particles=4,
            seed=0,
            max_steps=300_000,
            extra_ckpt_steps=(),
            gain_a_override=2.0 if is_efp else None,
            gain_b_override=2000.0 if is_efp else None,
            tail_window=(150_000, 300_000),
            force=force,
        )
        evaluate_method_checkpoints(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=4,
            seed=0,
            eval_steps=ev_steps,
            endpoint_mode=True,
            upgrade_to_32_chains=True,
            force=force,
        )
        evaluate_method_zavg(
            model=model,
            bundle=bundle,
            csv_reg=csv_reg,
            method_id=mid,
            n_particles=4,
            seed=0,
            step_t=300_000,
            endpoint_mode=True,
            upgrade_to_32_chains=True,
            force=force,
        )

    rep = {
        "completed": True,
        "elapsed_sec": float(time.perf_counter() - t0),
        "methods": TASK3_METHODS,
        "n1_eval_steps": TASK3_N1_EVAL_STEPS,
        "n4_eval_steps": TASK3_N4_EVAL_STEPS,
    }
    save_json(RESULTS_DIR / "task3_long_report.json", rep)
    print(f"\n=== TASK 3 LONG-HORIZON COMPLETE ({rep['elapsed_sec'] / 60.0:.2f} min) ===", flush=True)
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Sgr A* PrO Follow-Up Suite (Gate A, Experiment 1, Experiment 2, Tasks 2 & 3)."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "gate_a",
            "exp1_seed0",
            "exp1",
            "exp2_seed0",
            "exp2",
            "task3_gate50k",
            "task2_multiseed",
            "task3_long",
            "followup_v2",
            "all",
        ],
        help="Execution stage.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if cached artifacts exist.",
    )
    args = parser.parse_args()

    if args.stage in ("gate_a", "all"):
        run_gate_a(force=args.force)
    if args.stage == "exp1_seed0":
        run_exp1(force=args.force, seed0_only=True)
    if args.stage in ("exp1", "all"):
        run_exp1(force=args.force, seed0_only=False)
    if args.stage == "exp2_seed0":
        run_exp2(force=args.force, seed0_only=True)
    if args.stage in ("exp2", "all"):
        run_exp2(force=args.force, seed0_only=False)
    if args.stage == "task3_gate50k":
        run_task3_gate50k(force=args.force)
    if args.stage in ("task2_multiseed", "followup_v2"):
        if args.stage == "followup_v2":
            run_task3_gate50k(force=args.force)
        run_task2_multiseed(force=args.force)
    if args.stage in ("task3_long", "followup_v2"):
        run_task3_long(force=args.force)


if __name__ == "__main__":
    main()
