"""Theophylline PK & ODE experiment building blocks: Stage 0 pre-check, ULA tuning,
cell runner, and checkpoint evaluation (theophylline_pk_and_ode_experiment_specification.md §1–6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import json
import math
import time
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.data import DATA_DIR, get_theoph_dataset
from pro_efp.metrics import (
    bregman_div_from_log_np,
    theoph_evaluate_cloud_metrics_batched,
    theoph_evaluate_tilt_metrics_batched,
)
from pro_efp.methods import (
    DEFAULT_CHECKPOINTS,
    _get_compiled_recursion_core,
    init_bank_and_z0,
    make_mc2026_scan_fn,
    make_seed_keys,
)
from pro_efp.models import TheophModel
from pro_efp.reference import (
    _theoph_fine_grid_precompute,
    _theoph_gl_marginal_cdf_on_grid,
    _theoph_grid_precompute,
    build_or_load_theoph_reference,
    compute_theoph_stage0_predictive_bands,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = ROOT_DIR / "snapshots"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures" / "theoph"

THEOPH_N_GRID = (1, 2, 4, 8, 16, 32)
THEOPH_METHODS = (
    "EFP",
    "EFP-MEADS",
    "EFP-local",
    "EFP-ULA",
    "WGF",
    "2026-HMC-MEADS",
)
TUNING_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 20))
ULA_H_GRID = tuple(2.0 ** (-k) for k in range(2, 13))

_MODEL_REF_CACHE_THEOPH: Dict[
    Tuple[str, str, str], Tuple[TheophModel, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
] = {}
_VMAP_REC_CACHE_THEOPH: Dict[Tuple[Any, ...], Any] = {}
_VMAP_MC2026_CACHE_THEOPH: Dict[Tuple[Any, ...], Any] = {}


def make_theoph_model_and_ref(
    tier: str = "bateman",
    mode: str = "pointwise",
    grid: str = "gl",
    data_dir: Path = DATA_DIR,
) -> Tuple[TheophModel, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load Theoph dataset, build model, precompute 3D quadrature grid, and load reference (cached)."""
    tier_norm = tier.lower().replace("theoph_", "")
    mode_norm = "pointwise" if mode.lower() in ("a", "pointwise") else "windowed"
    grid_norm = grid.lower()
    key = (tier_norm, mode_norm, grid_norm)
    if key in _MODEL_REF_CACHE_THEOPH:
        return _MODEL_REF_CACHE_THEOPH[key]

    ds = get_theoph_dataset(data_dir=data_dir)
    model = TheophModel(ds, tier=tier_norm, mode=mode_norm)
    if grid_norm == "gl":
        pre = _theoph_fine_grid_precompute(ds, tier=tier_norm, mode=mode_norm)
        ref = build_or_load_theoph_reference(
            tier=tier_norm, mode=mode_norm, grid="gl", data_dir=data_dir, pre=pre
        )
    else:
        pre = _theoph_grid_precompute(ds, tier=tier_norm, mode=mode_norm, n_gh=40)
        ref = build_or_load_theoph_reference(
            tier=tier_norm, mode=mode_norm, n_gh=40, grid="gh", data_dir=data_dir, pre=pre
        )
    _MODEL_REF_CACHE_THEOPH[key] = (model, ds, ref, pre)
    return model, ds, ref, pre


def get_batched_recursion_runner_theoph(
    model: TheophModel,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str,
):
    """Return cached vmap-over-seeds JIT function taking dynamic scalar hyperparameters."""
    key = (id(model), N, T, kernel_type, gain_type)
    if key in _VMAP_REC_CACHE_THEOPH:
        return _VMAP_REC_CACHE_THEOPH[key]
    core = _get_compiled_recursion_core(
        model=model,
        N=N,
        T=T,
        kernel_type=kernel_type,
        gain_type=gain_type,
        warmup_iters=1000,
        ghmc_L_f=5,
        ghmc_rho=0.9,
        semi_conjugate=False,
        hold_refresh_grid=None,
    )
    batched = jax.jit(
        jax.vmap(
            core,
            in_axes=(0, 0, 0, 0, None, None, None, None, None, None, None),
        )
    )
    _VMAP_REC_CACHE_THEOPH[key] = batched
    return batched


def get_batched_mc2026_runner_theoph(
    model: TheophModel,
    N: int,
    T: int,
    joint_da: bool | None = None,
    warmup_iters: int = 1000,
):
    """Return cached vmap-over-seeds JIT function for 2026-HMC-MEADS on Theta^N (L_f = 10)."""
    use_joint_da = (N >= 64) if joint_da is None else bool(joint_da)
    key = (id(model), N, T, "hmc_meads", use_joint_da, int(warmup_iters))
    if key in _VMAP_MC2026_CACHE_THEOPH:
        return _VMAP_MC2026_CACHE_THEOPH[key]
    scan_fn = make_mc2026_scan_fn(
        model=model,
        N=N,
        T=T,
        sampler_type="hmc_meads",
        alpha=1,
        hmc_L_f=10,
        warmup_iters=int(warmup_iters),
        with_single_jump=False,
        joint_da=use_joint_da,
        target_accept=0.75,
    )
    batched = jax.jit(jax.vmap(scan_fn, in_axes=(0, 0)))
    _VMAP_MC2026_CACHE_THEOPH[key] = batched
    return batched


def prepare_seed_batch_inputs_theoph(
    cell_seed: int,
    run_seeds: Sequence[int],
    N: int,
    model: TheophModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Initialize theta_0 ~ Pi^N and z_0 = hat_mu(theta_0) for all methods (§5)."""
    th_list = []
    lp_list = []
    lz_list = []
    kloop_list = []
    for s in run_seeds:
        k_bank, k_z0, k_loop = make_seed_keys(cell_seed, s)
        th0, lp0, lz0, _ = init_bank_and_z0(
            k_bank, k_z0, N, model, init_mode="prior", z0_mode="bank"
        )
        th_list.append(th0)
        lp_list.append(lp0)
        lz_list.append(lz0)
        kloop_list.append(k_loop)
    return (
        jnp.stack(th_list, axis=0),
        jnp.stack(lp_list, axis=0),
        jnp.stack(lz_list, axis=0),
        jnp.stack(kloop_list, axis=0),
        N,
    )


def tune_theoph_ula_step(
    tier: str = "bateman",
    mode: str = "pointwise",
    N: int = 4,
    T: int = 20000,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    h_grid: Sequence[float] = ULA_H_GRID,
) -> Dict[str, Any]:
    """Tune ULA step size h on the 3 tuning seeds over the full T=20,000 horizon."""
    model, _, ref, _ = make_theoph_model_and_ref(tier=tier, mode=mode)
    tier_id = 0 if model.tier == "bateman" else 1
    mode_id = 0 if model.mode == "pointwise" else 1
    cell_seed = 7000 + 1000 * tier_id + 100 * mode_id + N
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(
        cell_seed, tuning_seeds, N, model
    )
    log_z_star = ref["log_z_star"]
    batched_fn = get_batched_recursion_runner_theoph(
        model, N, T, kernel_type="ula", gain_type="wgf"
    )
    vmapped_h_fn = jax.jit(
        jax.vmap(
            lambda h_val: batched_fn(
                th_b,
                lp_b,
                lz_b,
                kl_b,
                jnp.int64(init_ev),
                jnp.float64(2.0),
                jnp.float64(20.0),
                jnp.float64(1.0),
                jnp.float64(0.0),
                h_val,
                jnp.float64(0.1),
            ),
            in_axes=0,
        )
    )

    def eval_h_grid(h_seq: Sequence[float]) -> List[Dict[str, Any]]:
        h_arr = jnp.asarray(h_seq, dtype=jnp.float64)
        out = vmapped_h_fn(h_arr)
        diverged_all = np.asarray(out["diverged"])  # (H, S)
        failed_all = np.asarray(out["failed"])      # (H, S)
        log_mu_all = np.asarray(out["log_mu_hist"]) # (H, S, T, d)
        half = T // 2
        recs: List[Dict[str, Any]] = []
        for idx, h_val in enumerate(h_seq):
            div_i = diverged_all[idx]
            fail_i = failed_all[idx]
            any_fail = bool(np.any(div_i | fail_i))
            if not any_fail:
                log_z_wgf = (
                    logsumexp(log_mu_all[idx, :, half:, :], axis=1)
                    - math.log(float(T - half))
                )
                Vs = [
                    bregman_div_from_log_np(log_z_wgf[s], log_z_star)
                    for s in range(len(tuning_seeds))
                ]
                mean_V = float(np.mean(Vs))
            else:
                mean_V = float("inf")
            recs.append(
                {
                    "h": float(h_val),
                    "any_fail": any_fail,
                    "num_failed": int(np.sum(div_i | fail_i)),
                    "mean_V": mean_V,
                }
            )
        return recs

    records = eval_h_grid(h_grid)
    stable = [r for r in records if not r["any_fail"] and math.isfinite(r["mean_V"])]
    if stable:
        largest_stable_h = max(r["h"] for r in stable)
        best_record = min(stable, key=lambda r: r["mean_V"])
        selected_h = best_record["h"]
    else:
        largest_stable_h = min(h_grid)
        selected_h = min(h_grid)

    edge_records = []
    if abs(selected_h - min(h_grid)) < 1e-18:
        edge_grid = [2.0 ** (-k) for k in range(13, 17)]
        edge_records = eval_h_grid(edge_grid)
        stable_edge = [r for r in edge_records if not r["any_fail"] and math.isfinite(r["mean_V"])]
        if stable_edge:
            all_stable = stable + stable_edge
            selected_h = min(all_stable, key=lambda r: r["mean_V"])["h"]

    return {
        "selected_h": float(selected_h),
        "largest_stable_h": float(largest_stable_h),
        "records": records,
        "edge_records": edge_records,
    }


def run_theoph_cell(
    tier: str,
    method: str,
    N: int,
    mode: str = "pointwise",
    variant: str = "main",
    run_seeds: Sequence[int] = EVAL_SEEDS,
    T: int = 20000,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    ula_h: float = 0.01,
    p_J: float = 0.2,
    save_snapshots: bool = True,
) -> List[Dict[str, Any]]:
    """Run one Theophylline experiment cell across `run_seeds` and evaluate at `checkpoints` (§5–6)."""
    model, ds, ref, pre = make_theoph_model_and_ref(tier=tier, mode=mode)

    tier_id = 0 if model.tier == "bateman" else 1
    mode_id = 0 if model.mode == "pointwise" else 1
    cell_seed = 7000 + 1000 * tier_id + 100 * mode_id + N
    S_seeds = len(run_seeds)
    target_label = f"theoph_{model.tier}"

    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_theoph(
        cell_seed, run_seeds, N, model
    )

    t0_run = time.perf_counter()
    if method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA", "WGF"):
        if method in ("EFP", "EFP-local"):
            kernel_type = "ghmc_mix"
            gain_type = "efp"
            if method == "EFP-local":
                p_J = 0.0
            kernel_label = "ghmc_jump" if p_J > 0.0 else "ghmc"
        elif method == "EFP-MEADS":
            kernel_type = "ghmc_meads_mix"
            gain_type = "efp"
            kernel_label = "ghmc_meads_jump" if p_J > 0.0 else "ghmc_meads"
        elif method == "EFP-ULA":
            kernel_type = "ula"
            gain_type = "efp"
            kernel_label = "ula"
        else:  # WGF
            kernel_type = "ula"
            gain_type = "wgf"
            kernel_label = "ula"

        batched_fn = get_batched_recursion_runner_theoph(
            model, N, T, kernel_type=kernel_type, gain_type=gain_type
        )
        out = batched_fn(
            th_b,
            lp_b,
            lz_b,
            kl_b,
            jnp.int64(init_ev),
            jnp.float64(gain_a),
            jnp.float64(gain_b),
            jnp.float64(1.0),
            jnp.float64(p_J),
            jnp.float64(ula_h),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out["log_z_final"])
        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)

        th_hist = np.asarray(out["theta_hist"])       # (S, T, N, 3)
        log_z_hist = np.asarray(out["log_z_hist"])    # (S, T, d)
        log_mu_hist = np.asarray(out["log_mu_hist"])  # (S, T, d)
        evals_hist = np.asarray(out["evals_hist"])    # (S, T)
        j_props_hist = np.asarray(out["jump_props_hist"])
        j_accs_hist = np.asarray(out["jump_accs_hist"])
        j_cross_hist = np.asarray(out["jump_crosses_hist"])
        hmc_accs_hist = None
        max_streak_hist = np.asarray(out["max_streak_hist"])
        gt100_steps_hist = np.asarray(out["gt100_steps_hist"])
        failed_arr = np.asarray(out["failed"])
        diverged_arr = np.asarray(out["diverged"])
        first_fail_arr = np.asarray(out["time_to_first_failure"])
        adapted_steps = np.asarray(out["adapted_steps"])
        meads_eps = np.asarray(out["meads_eps"])
        meads_damping = np.asarray(out["meads_damping"])
        meads_rho = np.asarray(out["meads_rho"])
        meads_diag_P = np.asarray(out["meads_diag_P"])
    elif method in ("2026-HMC-MEADS", "McLatchie2026-HMC-MEADS"):
        kernel_label = "hmc_meads"
        batched_mc = get_batched_mc2026_runner_theoph(model, N, T)
        out = batched_mc(th_b, kl_b)
        jax.block_until_ready(out["theta_final"])
        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)

        th_hist = np.asarray(out["theta_hist"])
        log_mu_hist = np.asarray(out["log_mu_hist"])
        log_z_hist = log_mu_hist
        evals_hist = np.asarray(out["evals_hist"])
        j_props_hist = None
        j_accs_hist = None
        j_cross_hist = None
        hmc_accs_hist = np.asarray(out["hmc_accs_hist"])
        max_streak_hist = np.asarray(out["max_streak_hist"])
        gt100_steps_hist = np.asarray(out["gt100_steps_hist"])
        failed_arr = np.asarray(out["failed"])
        diverged_arr = np.asarray(out["diverged"])
        first_fail_arr = np.asarray(out["time_to_first_failure"])
        adapted_steps = np.asarray(out["adapted_steps"])
        meads_eps = np.asarray(out["meads_eps"])
        meads_damping = np.asarray(out["meads_damping"])
        meads_rho = np.asarray(out["meads_rho"])
        meads_diag_P = np.asarray(out["meads_diag_P"])
    else:
        raise ValueError(f"Unknown method: {method}")

    rows: List[Dict[str, Any]] = []
    thresh_A = math.log(3.0)

    if method in ("EFP", "EFP-MEADS", "EFP-local", "EFP-ULA"):
        t0_eval = time.perf_counter()
        valid_pairs = []
        valid_lzs = []
        for ckpt in checkpoints:
            idx = ckpt - 1
            for s_idx in range(S_seeds):
                failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                if not failed_now:
                    valid_pairs.append((ckpt, s_idx))
                    valid_lzs.append(log_z_hist[s_idx, idx])
        if valid_lzs:
            batch_metrics = theoph_evaluate_tilt_metrics_batched(
                np.stack(valid_lzs, axis=0), ref, pre
            )
        else:
            batch_metrics = []
        wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_lzs), 1)
        metrics_map = {pair: m for pair, m in zip(valid_pairs, batch_metrics)}

        for ckpt in checkpoints:
            idx = ckpt - 1
            if save_snapshots:
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                snap_path = (
                    SNAPSHOTS_DIR
                    / f"{target_label}_{model.mode}_{method}_{variant}_N{N}_t{ckpt}.npz"
                )
                np.savez_compressed(
                    snap_path,
                    run_seeds=np.asarray(run_seeds, dtype=np.int64),
                    log_z=log_z_hist[:, idx, :],
                    z=np.exp(log_z_hist[:, idx, :]),
                    theta_bank=th_hist[:, idx, :, :],
                )
            for s_idx, r_seed in enumerate(run_seeds):
                failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                ttff = int(first_fail_arr[s_idx]) if failed_now else 0
                bank_frac_A = (
                    float(np.mean(th_hist[s_idx, idx, :, 0] > thresh_A))
                    if not failed_now
                    else float("nan")
                )
                if method in ("EFP", "EFP-MEADS") and p_J > 0.0 and j_props_hist is not None and not failed_now:
                    jp = float(j_props_hist[s_idx, idx])
                    ja = float(j_accs_hist[s_idx, idx])
                    jc = float(j_cross_hist[s_idx, idx])
                    j_acc_rate = (ja / jp) if jp > 0.0 else float("nan")
                    j_cross_frac = (jc / ja) if ja > 0.0 else (0.0 if jp > 0.0 else float("nan"))
                else:
                    j_acc_rate = float("nan")
                    j_cross_frac = float("nan")

                if not failed_now:
                    m = dict(metrics_map[(ckpt, s_idx)])
                    m["bank_frac_A"] = bank_frac_A
                else:
                    m = {
                        "V": float("nan"),
                        "G_bar": float("nan"),
                        "G": float("nan"),
                        "S": float("nan"),
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "W1_ka": float("nan"),
                        "W1_ke": float("nan"),
                        "W1_V": float("nan"),
                        "subpop_wt_err": float("nan"),
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": float("nan"),
                        "cov_90": float("nan"),
                    }

                evals_now = int(evals_hist[s_idx, idx])
                evals_per_iter_part = float(evals_now - init_ev) / float(max(ckpt * N, 1))
                wall_s_now = wall_run * (float(ckpt) / float(T))

                tunables_dict = {
                    "tier": model.tier,
                    "mode": model.mode,
                    "gain_a": gain_a,
                    "gain_b": gain_b,
                    "p_J": p_J if method in ("EFP", "EFP-MEADS") else 0.0,
                    "ula_h": ula_h if method == "EFP-ULA" else None,
                    "eps": float(meads_eps[s_idx]) if method in ("EFP", "EFP-MEADS", "EFP-local") else None,
                    "rho": float(meads_rho[s_idx]) if method == "EFP-MEADS" else (0.9 if method in ("EFP", "EFP-local") else None),
                    "diag_P": [float(x) for x in meads_diag_P[s_idx]],
                }
                rows.append(
                    {
                        "experiment": "exp_theoph",
                        "target": target_label,
                        "tier": model.tier,
                        "mode": model.mode,
                        "method": method,
                        "kernel": kernel_label,
                        "variant": variant,
                        "N": N,
                        "k": 3,
                        "d": model.n,
                        "seed": int(r_seed),
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": evals_now,
                        "evals_per_iter_part": evals_per_iter_part,
                        "wall_clock_s": wall_s_now,
                        "wall_s_eval": wall_eval_per,
                        **m,
                        "jump_accept_rate": j_acc_rate,
                        "jump_basin_cross_frac": j_cross_frac,
                        "hmc_accept_rate": float("nan"),
                        "max_rej_streak": int(max_streak_hist[s_idx, idx]),
                        "stall_frac_gt100": float(gt100_steps_hist[s_idx, idx]) / float(max(ckpt * N, 1)),
                        "failed": failed_now,
                        "diverged": div_now,
                        "time_to_first_failure": ttff,
                        "tunables": json.dumps(tunables_dict),
                    }
                )
    else:
        # Cloud methods: WGF and 2026-HMC-MEADS
        for ckpt in checkpoints:
            idx = ckpt - 1
            half = ckpt // 2
            n_pool = ckpt - half
            pooled = th_hist[:, half:ckpt, :, :].reshape(S_seeds, n_pool * N, 3)
            M_pool = pooled.shape[1]
            if M_pool > 65536:
                thin_idx = np.linspace(0, M_pool - 1, 65536, dtype=np.int64)
                pooled_eval = pooled[:, thin_idx, :]
            else:
                pooled_eval = pooled

            log_z_ckpt = logsumexp(log_mu_hist[:, half:ckpt, :], axis=1) - math.log(float(n_pool))
            if save_snapshots:
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                snap_path = (
                    SNAPSHOTS_DIR
                    / f"{target_label}_{model.mode}_{method}_{variant}_N{N}_t{ckpt}.npz"
                )
                snap_kwargs = dict(
                    run_seeds=np.asarray(run_seeds, dtype=np.int64),
                    log_z=log_z_ckpt,
                    z=np.exp(log_z_ckpt),
                    cloud_thinned=pooled_eval,
                    theta_bank=th_hist[:, idx, :, :],
                )
                if ckpt == 20000 and T >= 20000:
                    snap_kwargs["tail_1000xN"] = th_hist[:, 10000:20000:10, :, :]
                np.savez_compressed(snap_path, **snap_kwargs)
            t0_eval = time.perf_counter()
            valid_mask = [
                not (bool(failed_arr[s]) and first_fail_arr[s] <= ckpt) for s in range(S_seeds)
            ]
            if any(valid_mask):
                valid_indices = [s for s, ok in enumerate(valid_mask) if ok]
                valid_metrics = theoph_evaluate_cloud_metrics_batched(
                    pooled_eval[valid_indices], log_z_ckpt[valid_indices], ref, pre, model
                )
            else:
                valid_metrics = []
            wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_metrics), 1)
            v_iter = iter(valid_metrics)

            for s_idx, r_seed in enumerate(run_seeds):
                failed_now = not valid_mask[s_idx]
                div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                ttff = int(first_fail_arr[s_idx]) if failed_now else 0
                if not failed_now:
                    m = next(v_iter)
                else:
                    m = {
                        "V": float("nan"),
                        "G_bar": float("nan"),
                        "G": float("nan"),
                        "S": float("nan"),
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "W1_ka": float("nan"),
                        "W1_ke": float("nan"),
                        "W1_V": float("nan"),
                        "subpop_wt_err": float("nan"),
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": float("nan"),
                        "cov_90": float("nan"),
                    }

                evals_now = int(evals_hist[s_idx, idx])
                evals_per_iter_part = float(evals_now - init_ev) / float(max(ckpt * N, 1))
                wall_s_now = wall_run * (float(ckpt) / float(T))
                tunables_dict = {
                    "tier": model.tier,
                    "mode": model.mode,
                    "ula_h": ula_h if method == "WGF" else None,
                    "eps": float(meads_eps[s_idx]) if method != "WGF" else None,
                    "rho": float(meads_rho[s_idx]) if method != "WGF" else None,
                    "diag_P": [float(x) for x in meads_diag_P[s_idx]],
                    "joint_da": bool(N >= 64) if method != "WGF" else False,
                }
                rows.append(
                    {
                        "experiment": "exp_theoph",
                        "target": target_label,
                        "tier": model.tier,
                        "mode": model.mode,
                        "method": method,
                        "kernel": kernel_label,
                        "variant": variant,
                        "N": N,
                        "k": 3,
                        "d": model.n,
                        "seed": int(r_seed),
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": evals_now,
                        "evals_per_iter_part": evals_per_iter_part,
                        "wall_clock_s": wall_s_now,
                        "wall_s_eval": wall_eval_per,
                        **m,
                        "jump_accept_rate": float("nan"),
                        "jump_basin_cross_frac": float("nan"),
                        "hmc_accept_rate": (
                            float(hmc_accs_hist[s_idx, idx]) / float(max(ckpt, 1))
                            if hmc_accs_hist is not None and not failed_now
                            else float("nan")
                        ),
                        "max_rej_streak": int(max_streak_hist[s_idx, idx]),
                        "stall_frac_gt100": float(gt100_steps_hist[s_idx, idx]) / float(max(ckpt * N, 1)),
                        "failed": failed_now,
                        "diverged": div_now,
                        "time_to_first_failure": ttff,
                        "tunables": json.dumps(tunables_dict),
                    }
                )

    return rows


def run_theoph_stage0_precheck(
    ref_dose: float = 4.58,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Execute the Stage 0 Pre-Check (§4, theoph_followup_v3.md §1, §3, §7):
      1. Solve 3D Gauss-Legendre quadrature reference z* = mu(z*) for Tier 1 (bateman) and Tier 2 (mm_ode)
         in Mode A (pointwise, d=120).
      2. Compute posterior predictive bands bar_P_{Q*}(y | t, bar_D) and bar_P_{q_temp}(y | t, bar_D)
         across t in [0, 25] hr at reference dose bar_D = 4.58 mg/kg.
      3. Generate diagnostic figure `figures/theoph/fig_theoph_stage0_precheck.{pdf,png}` (including
         the theta_1 CDF panel) and save Stage 0 summary metrics to `results/theoph_stage0_precheck.json`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ds = get_theoph_dataset()

    stage0_summary: Dict[str, Any] = {}
    bands_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    refs_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pres_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for tier in ("bateman", "mm_ode"):
        mode = "pointwise"
        _, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode=mode, grid="gl")
        bands = compute_theoph_stage0_predictive_bands(
            tier=tier, mode=mode, ref_dose=ref_dose, grid="gl"
        )
        refs_by_key[(tier, mode)] = ref
        bands_by_key[(tier, mode)] = bands
        pres_by_key[(tier, mode)] = pre

        t_grid = bands["t_grid"]
        peak_mask = (t_grid >= 1.0) & (t_grid <= 4.0)
        idx_t0 = 0
        idx_t24 = int(np.argmin(np.abs(t_grid - 24.0)))

        width_star_peak = float(np.mean(bands["q95_star"][peak_mask] - bands["q05_star"][peak_mask]))
        width_temp_peak = float(np.mean(bands["q95_temp"][peak_mask] - bands["q05_temp"][peak_mask]))
        struct_width_star_peak = float(
            np.mean(bands["struct_q95_star"][peak_mask] - bands["struct_q05_star"][peak_mask])
        )
        struct_width_temp_peak = float(
            np.mean(bands["struct_q95_temp"][peak_mask] - bands["struct_q05_temp"][peak_mask])
        )
        width_ts_peak = float(
            np.mean(bands["q95_ts"][peak_mask] - bands["q05_ts"][peak_mask])
        )
        struct_width_ts_peak = float(
            np.mean(bands["struct_q95_ts"][peak_mask] - bands["struct_q05_ts"][peak_mask])
        )

        # Check fraction of rescaled subject observations in t in [1, 4] hr covered by 5%-95% band
        subj_t = ds["subject_time"]      # (12, 10)
        subj_y = ds["subject_conc"]      # (12, 10)
        subj_d = ds["subject_dose"]      # (12,)
        y_rescaled = subj_y * (ref_dose / subj_d[:, None])

        t_flat = subj_t.ravel()
        y_res_flat = y_rescaled.ravel()
        q05_star_interp = np.interp(t_flat, t_grid, bands["q05_star"])
        q95_star_interp = np.interp(t_flat, t_grid, bands["q95_star"])
        q05_temp_interp = np.interp(t_flat, t_grid, bands["q05_temp"])
        q95_temp_interp = np.interp(t_flat, t_grid, bands["q95_temp"])

        obs_peak_mask = (t_flat >= 1.0) & (t_flat <= 4.0)
        cov_rescaled_all_star = float(
            np.mean((y_res_flat >= q05_star_interp) & (y_res_flat <= q95_star_interp))
        )
        cov_rescaled_all_temp = float(
            np.mean((y_res_flat >= q05_temp_interp) & (y_res_flat <= q95_temp_interp))
        )
        cov_rescaled_peak_star = float(
            np.mean(
                (y_res_flat[obs_peak_mask] >= q05_star_interp[obs_peak_mask])
                & (y_res_flat[obs_peak_mask] <= q95_star_interp[obs_peak_mask])
            )
        )
        cov_rescaled_peak_temp = float(
            np.mean(
                (y_res_flat[obs_peak_mask] >= q05_temp_interp[obs_peak_mask])
                & (y_res_flat[obs_peak_mask] <= q95_temp_interp[obs_peak_mask])
            )
        )

        key_str = f"{tier}_{mode}"
        stage0_summary[key_str] = {
            "tier": tier,
            "mode": mode,
            "grid": "GL_240x80x80",
            "d": 120,
            "lam": float(ref["lam"]),
            "rel_residual": float(ref["rel_residual"]),
            "J_star": float(ref["J_star"]),
            "kl_star_pi": float(ref["kl_star_pi"]),
            "lam_rho_star": float(ref["lam_rho_star"]),
            "w_star_A": float(ref["w_star_A"]),
            "w_temp_A": float(ref["w_temp_A"]),
            "w_ts_A": float(bands["w_ts_A"]),
            "cov_90_star": float(ref["cov_90_star"]),
            "cov_90_temp": float(ref["cov_90_temp"]),
            "cov_90_ts": float(bands["cov_90_ts"]),
            "cov_rescaled_all_star": cov_rescaled_all_star,
            "cov_rescaled_all_temp": cov_rescaled_all_temp,
            "cov_rescaled_peak_star": cov_rescaled_peak_star,
            "cov_rescaled_peak_temp": cov_rescaled_peak_temp,
            "pred_90_width_peak_1_4h_star": width_star_peak,
            "pred_90_width_peak_1_4h_temp": width_temp_peak,
            "pred_90_width_peak_1_4h_ts": width_ts_peak,
            "struct_90_width_peak_1_4h_star": struct_width_star_peak,
            "struct_90_width_peak_1_4h_temp": struct_width_temp_peak,
            "struct_90_width_peak_1_4h_ts": struct_width_ts_peak,
            "struct_interval_t0_star": [
                float(bands["struct_q05_star"][idx_t0]),
                float(bands["struct_q95_star"][idx_t0]),
            ],
            "struct_interval_t24_star": [
                float(bands["struct_q05_star"][idx_t24]),
                float(bands["struct_q95_star"][idx_t24]),
            ],
            "pred_interval_t24_star": [
                float(bands["q05_star"][idx_t24]),
                float(bands["q95_star"][idx_t24]),
            ],
        }

    # Plot Stage 0 Diagnostic Figure (5 rows:
    # Rows 0-2 (2 columns: Bateman vs MM-ODE): PrO Q* (GL), N=1 Tempered Bayes, Two-Stage Gaussian;
    # Row 3 (3 columns): 1D Posterior Marginal densities of log(k_a), log(k_e), log(V) on GL grid;
    # Row 4 (2 columns: Bateman vs MM-ODE): theta_1 = log(k_a) CDF of Q* (GL), Tempered, Two-Stage,
    # and seed-10 run outputs at N in {1, 2, 8, 32})
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.4,
            "figure.dpi": 150,
        }
    )
    fig = plt.figure(figsize=(15.5, 20.0))
    gs = fig.add_gridspec(5, 6, hspace=0.38, wspace=0.45)

    raw_t_all = ds["raw_time_all"]      # (12, 11)
    raw_y_all = ds["raw_conc_all"]      # (12, 11)
    subj_d = ds["subject_dose"]         # (12,)
    raw_y_rescaled = raw_y_all * (ref_dose / subj_d[:, None])

    col_specs = [
        (slice(0, 3), "bateman", "pointwise", "Tier 1 (`bateman`, $d=120$)"),
        (slice(3, 6), "mm_ode", "pointwise", "Tier 2 (`mm_ode`, $d=120$)"),
    ]
    for c_slice, tier_k, mode_k, col_label in col_specs:
        b = bands_by_key[(tier_k, mode_k)]
        r = refs_by_key[(tier_k, mode_k)]
        tg = b["t_grid"]

        # Row 0: PrO Q* in its own subfigure
        ax_star = fig.add_subplot(gs[0, c_slice])
        for s_i in range(12):
            lbl = "Observed subjects (rescaled to $\\bar{D}$)" if s_i == 0 else None
            ax_star.plot(
                raw_t_all[s_i],
                raw_y_rescaled[s_i],
                color="0.45",
                lw=0.9,
                alpha=0.55,
                marker="o",
                ms=2.6,
                label=lbl,
            )
        ax_star.fill_between(
            tg,
            b["q05_star"],
            b["q95_star"],
            color="#1f77b4",
            alpha=0.22,
            label=f"PrO $Q^*$ (GL) 5–95% pred. (cov90={float(r['cov_90_star']):.3f})",
        )
        ax_star.fill_between(
            tg,
            b["struct_q05_star"],
            b["struct_q95_star"],
            color="#1f77b4",
            alpha=0.40,
            label="PrO $Q^*$ (GL) 5–95% structural $C(t;\\theta)$",
        )
        ax_star.plot(tg, b["q50_star"], color="#1f77b4", lw=2.0, label="PrO $Q^*$ median")
        ax_star.axvspan(1.0, 4.0, color="gold", alpha=0.10, label="Peak window $[1, 4]$ hr")
        ax_star.set_xlim(-0.5, 25.0)
        ax_star.set_ylim(-0.5, 13.5)
        ax_star.set_xlabel("Time since oral administration $t$ (hours)")
        ax_star.set_ylabel("Serum concentration $y$ (mg/L)")
        ax_star.set_title(f"PrO $Q^*$ (GL): {col_label}")
        ax_star.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
        ax_star.grid(True, ls=":", alpha=0.4)

        # Row 1: N=1 Tempered Bayes in its own subfigure
        ax_temp = fig.add_subplot(gs[1, c_slice])
        for s_i in range(12):
            lbl = "Observed subjects (rescaled to $\\bar{D}$)" if s_i == 0 else None
            ax_temp.plot(
                raw_t_all[s_i],
                raw_y_rescaled[s_i],
                color="0.45",
                lw=0.9,
                alpha=0.55,
                marker="o",
                ms=2.6,
                label=lbl,
            )
        ax_temp.fill_between(
            tg,
            b["q05_temp"],
            b["q95_temp"],
            color="#d62728",
            alpha=0.22,
            label=f"$N=1$ Tempered 5–95% pred. (cov90={float(r['cov_90_temp']):.3f})",
        )
        ax_temp.fill_between(
            tg,
            b["struct_q05_temp"],
            b["struct_q95_temp"],
            color="#d62728",
            alpha=0.42,
            label="$N=1$ Tempered 5–95% structural $C(t;\\theta)$",
        )
        ax_temp.plot(tg, b["q50_temp"], color="#d62728", ls="--", lw=2.0, label="$N=1$ Tempered median")
        ax_temp.axvspan(1.0, 4.0, color="gold", alpha=0.10, label="Peak window $[1, 4]$ hr")
        ax_temp.set_xlim(-0.5, 25.0)
        ax_temp.set_ylim(-0.5, 13.5)
        ax_temp.set_xlabel("Time since oral administration $t$ (hours)")
        ax_temp.set_ylabel("Serum concentration $y$ (mg/L)")
        ax_temp.set_title(f"$N=1$ Tempered Bayes: {col_label}")
        ax_temp.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
        ax_temp.grid(True, ls=":", alpha=0.4)

        # Row 2: Two-Stage Gaussian (fitted to 12 subject NLS estimates) in its own subfigure
        ax_ts = fig.add_subplot(gs[2, c_slice])
        for s_i in range(12):
            lbl = "Observed subjects (rescaled to $\\bar{D}$)" if s_i == 0 else None
            ax_ts.plot(
                raw_t_all[s_i],
                raw_y_rescaled[s_i],
                color="0.45",
                lw=0.9,
                alpha=0.55,
                marker="o",
                ms=2.6,
                label=lbl,
            )
        ax_ts.fill_between(
            tg,
            b["q05_ts"],
            b["q95_ts"],
            color="#9467bd",
            alpha=0.22,
            label=f"Two-Stage Gaussian 5–95% pred. (cov90={float(b['cov_90_ts']):.3f})",
        )
        ax_ts.fill_between(
            tg,
            b["struct_q05_ts"],
            b["struct_q95_ts"],
            color="#9467bd",
            alpha=0.42,
            label="Two-Stage Gaussian 5–95% structural $C(t;\\theta)$",
        )
        ax_ts.plot(tg, b["q50_ts"], color="#9467bd", ls="-.", lw=2.0, label="Two-Stage Gaussian median")
        ax_ts.axvspan(1.0, 4.0, color="gold", alpha=0.10, label="Peak window $[1, 4]$ hr")
        ax_ts.set_xlim(-0.5, 25.0)
        ax_ts.set_ylim(-0.5, 13.5)
        ax_ts.set_xlabel("Time since oral administration $t$ (hours)")
        ax_ts.set_ylabel("Serum concentration $y$ (mg/L)")
        ax_ts.set_title(f"Two-Stage Gaussian: {col_label}")
        ax_ts.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
        ax_ts.grid(True, ls=":", alpha=0.4)

    # Row 3: 1D Posterior marginals for theta_1 = log(k_a), theta_2 = log(k_e), theta_3 = log(V)
    ref_b = refs_by_key[("bateman", "pointwise")]
    ref_m = refs_by_key[("mm_ode", "pointwise")]
    pre_b = pres_by_key[("bateman", "pointwise")]
    b_b = bands_by_key[("bateman", "pointwise")]
    nodes_1d = ref_b["nodes_1d"]
    gl_dx_1d = pre_b["gl_dx_1d"]
    nls_b = ds["theta_nls_bateman"]
    mu_ts_b = b_b["mu_ts"]
    std_ts_b = b_b["std_ts"]

    param_specs = [
        (slice(0, 2), 0, "$\\theta_1 = \\log k_a$ ($\\mathrm{hr}^{-1}$)", "p_ka_star", "p_ka_temp", "Marginal of $\\theta_1 = \\log k_a$"),
        (slice(2, 4), 1, "$\\theta_2 = \\log k_e$ ($\\mathrm{hr}^{-1}$)", "p_ke_star", "p_ke_temp", "Marginal of $\\theta_2 = \\log k_e$"),
        (slice(4, 6), 2, "$\\theta_3 = \\log V$ ($\\mathrm{L/kg}$)", "p_V_star", "p_V_temp", "Marginal of $\\theta_3 = \\log V$"),
    ]
    for p_slice, p_idx, xlabel, k_star, k_temp, p_title in param_specs:
        ax = fig.add_subplot(gs[3, p_slice])
        x_nodes = nodes_1d[p_idx]
        dx_vec = gl_dx_1d[p_idx]
        x_fine = np.linspace(float(x_nodes[0]), float(x_nodes[-1]), 400)
        ts_pdf = (1.0 / (math.sqrt(2.0 * math.pi) * float(std_ts_b[p_idx]))) * np.exp(
            -0.5 * ((x_fine - float(mu_ts_b[p_idx])) / float(std_ts_b[p_idx])) ** 2
        )
        ax.plot(
            x_nodes,
            ref_b[k_star] / dx_vec,
            color="#1f77b4",
            lw=2.1,
            label="PrO $Q^*$ (`bateman`, GL)",
        )
        ax.plot(
            x_nodes,
            ref_m[k_star] / dx_vec,
            color="#2ca02c",
            lw=1.9,
            ls="-.",
            label="PrO $Q^*$ (`mm_ode`, GL)",
        )
        ax.plot(
            x_fine,
            ts_pdf,
            color="#9467bd",
            lw=1.8,
            ls=":",
            label="Two-Stage Gaussian (`bateman`)",
        )
        ax.plot(
            x_nodes,
            ref_b[k_temp] / dx_vec,
            color="#d62728",
            lw=1.6,
            ls="--",
            label="$N=1$ Tempered (`bateman`)",
        )
        ax.scatter(
            nls_b[:, p_idx],
            np.zeros(12) + 0.02,
            color="k",
            marker="|",
            s=90,
            lw=1.5,
            label="12 subject NLS $\\theta_{\\mathrm{NLS},s}$",
        )
        if p_idx == 0:
            ax.axvline(
                math.log(3.0),
                color="purple",
                ls=":",
                lw=1.6,
                label="Fast-absorber $k_a = 3.0$",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Posterior marginal density")
        ax.set_title(p_title)
        ax.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
        ax.grid(True, ls=":", alpha=0.4)

    # Row 4: theta_1 = log(k_a) CDF panel (section 3) for Tier 1 (bateman) and Tier 2 (mm_ode),
    # showing Q* (GL), Tempered, Two-Stage, and seed-10 run outputs at N in {1, 2, 8, 32}
    for c_slice, tier_k, mode_k, col_label in col_specs:
        ax_cdf = fig.add_subplot(gs[4, c_slice])
        b = bands_by_key[(tier_k, mode_k)]
        r = refs_by_key[(tier_k, mode_k)]
        pre_t = pres_by_key[(tier_k, mode_k)]
        x_ka = b["x_ka_grid"]
        ax_cdf.plot(
            x_ka,
            b["F_ka_star"],
            color="#1f77b4",
            lw=2.5,
            label=f"PrO $Q^*$ (GL, $w^*(A)={float(r['w_star_A']):.3f}$)",
        )
        ax_cdf.plot(
            x_ka,
            b["F_ka_temp"],
            color="#d62728",
            lw=2.0,
            ls="--",
            label=f"$N=1$ Tempered ($w(A)={float(r['w_temp_A']):.3f}$)",
        )
        ax_cdf.plot(
            x_ka,
            b["F_ka_ts"],
            color="#9467bd",
            lw=2.0,
            ls=":",
            label=f"Two-Stage Gaussian ($w(A)={float(b['w_ts_A']):.3f}$)",
        )

        # Overlay seed-10 run outputs at N in {1, 2, 8, 32} if snapshots are present
        run_styles = [
            ("EFP", "main", 1, "#17becf", "-.", 1.2),
            ("EFP", "main", 32, "#005a8d", "-", 1.8),
            ("WGF", "h_2m7", 1, "#ff7f0e", "--", 1.2),
            ("WGF", "h_2m7", 8, "#b85c00", "-.", 1.4),
            ("WGF", "h_2m7", 32, "#8c4600", "-", 1.6),
            ("2026-HMC-MEADS", "main", 1, "#e377c2", "--", 1.2),
            ("2026-HMC-MEADS", "main", 2, "#c53a9d", "-.", 1.3),
            ("2026-HMC-MEADS", "main", 8, "#2ca02c", "-.", 1.4),
            ("2026-HMC-MEADS", "main", 32, "#196619", "-", 1.6),
        ]
        for m_name, var_name, n_val, col_c, ls_c, lw_c in run_styles:
            snap_file = SNAPSHOTS_DIR / f"theoph_{tier_k}_pointwise_{m_name}_{var_name}_N{n_val}_t20000.npz"
            if not snap_file.exists() and var_name == "h_2m7":
                snap_file = SNAPSHOTS_DIR / f"theoph_{tier_k}_pointwise_{m_name}_main_N{n_val}_t20000.npz"
            if snap_file.exists():
                with np.load(snap_file, allow_pickle=False) as s_data:
                    if m_name == "EFP":
                        lz_s10 = np.asarray(s_data["log_z"][0], dtype=np.float64)
                        m_tilt = theoph_evaluate_tilt_metrics_batched(lz_s10[None, :], r, pre_t)[0]
                        # Compute 1D marginal p_ka for seed 10 tilt
                        g_shp = tuple(int(x) for x in r["grid_shape"])
                        lam_v = float(r["lam"])
                        eta_s10 = (lam_v / 120.0) * np.exp(-lz_s10)
                        ell_s10 = pre_t["Phi"] @ eta_s10
                        lwq_s10 = pre_t["log_w"] + ell_s10 - logsumexp(pre_t["log_w"] + ell_s10)
                        p_ka_s10 = np.sum(np.exp(lwq_s10).reshape(g_shp), axis=(1, 2))
                        F_s10 = _theoph_gl_marginal_cdf_on_grid(r["nodes_1d"][0], p_ka_s10, x_ka)
                        wA_s10 = float(m_tilt["tilt_mass_A"])
                    else:
                        pts_s10 = np.sort(np.asarray(s_data["cloud_thinned"][0, :, 0], dtype=np.float64))
                        F_s10 = np.searchsorted(pts_s10, x_ka, side="right").astype(np.float64) / float(len(pts_s10))
                        wA_s10 = float(np.mean(pts_s10 > math.log(3.0)))
                lbl_m = "2026-HMC" if m_name == "2026-HMC-MEADS" else m_name
                ax_cdf.plot(
                    x_ka,
                    F_s10,
                    color=col_c,
                    ls=ls_c,
                    lw=lw_c,
                    alpha=0.85,
                    label=f"{lbl_m} $N={n_val}$ ($w(A)={wA_s10:.3f}$)",
                )

        ax_cdf.axvline(
            math.log(3.0),
            color="purple",
            ls=":",
            lw=1.7,
            label="Threshold $\\theta_1 = \\log 3.0$ ($k_a = 3.0$)",
        )
        ax_cdf.set_xlim(-1.0, 3.0)
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.set_xlabel("$\\theta_1 = \\log k_a$ ($\\mathrm{hr}^{-1}$)")
        ax_cdf.set_ylabel("Marginal CDF $F(\\theta_1)$")
        ax_cdf.set_title(f"$\\theta_1 = \\log k_a$ CDF & Subpopulation $A = \\{{k_a > 3.0\\}}$: {col_label}")
        ax_cdf.legend(loc="lower right", fontsize=6.6, ncol=2, framealpha=0.92)
        ax_cdf.grid(True, ls=":", alpha=0.4)

    fig.savefig(figures_dir / "fig_theoph_stage0_precheck.pdf", bbox_inches="tight")
    fig.savefig(figures_dir / "fig_theoph_stage0_precheck.png", bbox_inches="tight")
    plt.close(fig)

    with open(results_dir / "theoph_stage0_precheck.json", "w") as f:
        json.dump(stage0_summary, f, indent=2)

    return stage0_summary
