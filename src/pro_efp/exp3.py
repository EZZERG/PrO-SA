"""Experiment 3 building blocks: Part A deterministic force diagnostic, tuning,
Part B inference cell runner, and checkpoint evaluation (PLAN_v2.md §6, MATH_BLUEPRINT.md §6.4).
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

from pro_efp.data import DATA_DIR, get_exp3_dataset
from pro_efp.metrics import (
    bregman_div_from_log_np,
    exp3_evaluate_cloud_metrics_batched,
    exp3_evaluate_tilt_metrics_batched,
)
from pro_efp.methods import (
    DEFAULT_CHECKPOINTS,
    _get_compiled_recursion_core,
    init_bank_and_z0,
    make_mc2026_scan_fn,
    make_seed_keys,
)
from pro_efp.models import LearnableVarianceModel
from pro_efp.reference import (
    _exp3_grid_precompute,
    build_or_load_exp3_reference,
)


SNAPSHOTS_DIR = Path(__file__).resolve().parents[2] / "snapshots"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

TUNING_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 20))
ULA_H_GRID = tuple(2.0 ** (-k) for k in range(2, 13))

_MODEL_REF_CACHE_EXP3: Dict[Tuple[float, int], Tuple[LearnableVarianceModel, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
_VMAP_REC_CACHE_EXP3: Dict[Tuple[Any, ...], Any] = {}
_VMAP_MC2026_CACHE_EXP3: Dict[Tuple[Any, ...], Any] = {}


def bv_tag(b_v: float) -> str:
    return f"{b_v:.4f}".rstrip("0").rstrip(".")


def make_exp3_model_and_ref(
    b_v: float,
    dataset_seed: int = 0,
    data_dir: Path = DATA_DIR,
) -> Tuple[LearnableVarianceModel, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load Exp. 3 dataset, build model, load 2-D reference, and precompute grid quantities (cached)."""
    key = (float(b_v), int(dataset_seed))
    if key in _MODEL_REF_CACHE_EXP3:
        return _MODEL_REF_CACHE_EXP3[key]
    ds = get_exp3_dataset(seed=dataset_seed, data_dir=data_dir)
    ref = build_or_load_exp3_reference(b_v=b_v, seed=dataset_seed, data_dir=data_dir)
    model = LearnableVarianceModel(
        y=ds["y"],
        b_v=float(b_v),
        tau_nu=float(ds["tau_nu"]),
        a_v=float(ds["a_v"]),
        lam=float(ds["lam"]),
    )
    pre = _exp3_grid_precompute(
        ds["y"], float(b_v), tau_nu=float(ds["tau_nu"]), a_v=float(ds["a_v"])
    )
    _MODEL_REF_CACHE_EXP3[key] = (model, ds, ref, pre)
    return model, ds, ref, pre


def get_batched_recursion_runner_exp3(
    model: LearnableVarianceModel,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str,
    semi_conjugate: bool = False,
):
    """Return cached vmap-over-seeds JIT function taking dynamic scalar hyperparameters."""
    key = (id(model), N, T, kernel_type, gain_type, semi_conjugate)
    if key in _VMAP_REC_CACHE_EXP3:
        return _VMAP_REC_CACHE_EXP3[key]
    core = _get_compiled_recursion_core(
        model=model,
        N=N,
        T=T,
        kernel_type=kernel_type,
        gain_type=gain_type,
        warmup_iters=1000,
        ghmc_L_f=5,
        ghmc_rho=0.9,
        semi_conjugate=semi_conjugate,
        hold_refresh_grid=None,
    )
    batched = jax.jit(
        jax.vmap(
            core,
            in_axes=(0, 0, 0, 0, None, None, None, None, None, None, None),
        )
    )
    _VMAP_REC_CACHE_EXP3[key] = batched
    return batched


def get_batched_mc2026_runner_exp3(
    model: LearnableVarianceModel,
    N: int,
    T: int,
    alpha: int,
):
    """Return cached vmap-over-seeds JIT function for McLatchie 2026 semi-conjugate Blocked Gibbs."""
    key = (id(model), N, T, alpha)
    if key in _VMAP_MC2026_CACHE_EXP3:
        return _VMAP_MC2026_CACHE_EXP3[key]
    scan_fn = make_mc2026_scan_fn(
        model=model,
        N=N,
        T=T,
        sampler_type="blocked_gibbs",
        alpha=alpha,
        semi_conjugate=True,
    )
    batched = jax.jit(jax.vmap(scan_fn, in_axes=(0, 0)))
    _VMAP_MC2026_CACHE_EXP3[key] = batched
    return batched


def prepare_seed_batch_inputs_exp3(
    cell_seed: int,
    run_seeds: Sequence[int],
    N: int,
    model: LearnableVarianceModel,
    init_mode: str = "prior",
    z0_mode: str = "prior_mc",
    M0: int = 1024,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Prepare stacked initial banks, log_phi_0, log_z_0, and loop keys across run_seeds."""
    th_list = []
    lp_list = []
    lz_list = []
    kloop_list = []
    init_evals = 0
    for s in run_seeds:
        k_bank, k_z0, k_loop = make_seed_keys(cell_seed, s)
        th0, lp0, lz0, ev0 = init_bank_and_z0(
            k_bank, k_z0, N, model, init_mode=init_mode, z0_mode=z0_mode, M0=M0
        )
        th_list.append(th0)
        lp_list.append(lp0)
        lz_list.append(lz0)
        kloop_list.append(k_loop)
        init_evals = ev0
    return (
        jnp.stack(th_list, axis=0),
        jnp.stack(lp_list, axis=0),
        jnp.stack(lz_list, axis=0),
        jnp.stack(kloop_list, axis=0),
        init_evals,
    )


def compute_exp3_part_a_forces(
    b_v_values: Sequence[float] = (0.04, 0.004),
    N: int = 4,
    dataset_seed: int = 0,
    obs_idx: int = 12,
) -> Dict[str, Any]:
    """Part A deterministic force decomposition (PLAN_v2.md §6, MATH_BLUEPRINT.md §6.4):
    Broad historical z^- = E_Pi[Phi], one particle placed at nu = y_i + sigma/2, s = log(sigma^2)
    with sigma -> 0, other N - 1 particles fixed at prior draws.
    Compares:
      - likelihood multiplier Phi_i(theta) / z_i under:
          (i) z = hat_mu(theta) (WGF: <= N),
          (ii) z = z_alpha = (1 - alpha) z^- + alpha hat_mu(theta) for alpha in {0.1, 0.01} (EFP: <= N / alpha),
          (iii) z = z^- (EFP at step of discovery: unbounded as sigma -> 0)
      - s-component of nabla log q_tilde_z:
          prior force: -a_v + b_v / sigma^2
          likelihood force: (lam / n) sum_k (Phi_k(theta) / z_k) partial_s log Phi_k(theta).
    """
    sigmas = np.logspace(0.0, -6.0, 241, dtype=np.float64)
    out_by_bv: Dict[str, Any] = {}

    for b_v in b_v_values:
        model, ds, _, pre = make_exp3_model_and_ref(b_v=b_v, dataset_seed=dataset_seed)
        y = np.asarray(ds["y"], dtype=np.float64)
        n = y.shape[0]
        lam = float(ds["lam"])
        a_v = float(ds["a_v"])
        y_i = float(y[obs_idx])

        # Broad historical coordinate z^- = E_Pi[Phi] on the 2-D grid
        log_w_pi = pre["log_w"] + pre["log_prior"]
        log_w_pi = log_w_pi - float(logsumexp(log_w_pi))
        log_z_minus = logsumexp(log_w_pi[:, None] + pre["log_Phi"], axis=0)
        z_minus = np.exp(log_z_minus)

        # N - 1 particles fixed at prior draws
        fixed_th = np.asarray(model.sample_prior(jax.random.PRNGKey(3000), N - 1))  # (N-1, 2)
        fixed_nu = fixed_th[:, 0:1]  # (N-1, 1)
        fixed_s = fixed_th[:, 1:2]
        fixed_v = np.exp(fixed_s)
        fixed_log_phi = (
            -0.5 * math.log(2.0 * math.pi)
            - 0.5 * fixed_s
            - 0.5 * ((y[None, :] - fixed_nu) ** 2) / fixed_v
        )  # (N-1, n)

        mult_wgf, mult_efp_01, mult_efp_001, mult_disc = [], [], [], []
        f_prior = []
        f_lik_wgf, f_lik_efp_01, f_lik_efp_001, f_lik_disc = [], [], [], []

        for sig in sigmas:
            v_p = sig * sig
            s_p = math.log(v_p)
            nu_p = y_i + 0.5 * sig
            diff_k = y - nu_p
            log_phi_p = -0.5 * math.log(2.0 * math.pi) - 0.5 * s_p - 0.5 * (diff_k ** 2) / v_p
            ds_log_phi_p = -0.5 + 0.5 * (diff_k ** 2) / v_p  # equals -3/8 at k = obs_idx

            # Empirical log_mu_hat over the N particles
            all_lp = np.vstack([log_phi_p[None, :], fixed_log_phi])  # (N, n)
            log_mu_hat = logsumexp(all_lp, axis=0) - math.log(float(N))

            log_z_01 = np.logaddexp(math.log(0.9) + log_z_minus, math.log(0.1) + log_mu_hat)
            log_z_001 = np.logaddexp(math.log(0.99) + log_z_minus, math.log(0.01) + log_mu_hat)

            # Multipliers Phi_i(theta) / z_i at obs_idx
            mult_wgf.append(float(np.exp(log_phi_p[obs_idx] - log_mu_hat[obs_idx])))
            mult_efp_01.append(float(np.exp(log_phi_p[obs_idx] - log_z_01[obs_idx])))
            mult_efp_001.append(float(np.exp(log_phi_p[obs_idx] - log_z_001[obs_idx])))
            mult_disc.append(float(np.exp(log_phi_p[obs_idx] - log_z_minus[obs_idx])))

            # Force components in s
            f_prior.append(float(-a_v + b_v / v_p))
            f_lik_wgf.append(float((lam / float(n)) * np.sum(np.exp(log_phi_p - log_mu_hat) * ds_log_phi_p)))
            f_lik_efp_01.append(float((lam / float(n)) * np.sum(np.exp(log_phi_p - log_z_01) * ds_log_phi_p)))
            f_lik_efp_001.append(float((lam / float(n)) * np.sum(np.exp(log_phi_p - log_z_001) * ds_log_phi_p)))
            f_lik_disc.append(float((lam / float(n)) * np.sum(np.exp(log_phi_p - log_z_minus) * ds_log_phi_p)))

        out_by_bv[bv_tag(b_v)] = {
            "b_v": float(b_v),
            "N": int(N),
            "obs_idx": int(obs_idx),
            "y_obs": y_i,
            "sigmas": sigmas.tolist(),
            "mult_wgf": mult_wgf,
            "mult_efp_alpha0.1": mult_efp_01,
            "mult_efp_alpha0.01": mult_efp_001,
            "mult_discovery": mult_disc,
            "force_prior": f_prior,
            "force_lik_wgf": f_lik_wgf,
            "force_lik_efp_alpha0.1": f_lik_efp_01,
            "force_lik_efp_alpha0.01": f_lik_efp_001,
            "force_lik_discovery": f_lik_disc,
        }
    return out_by_bv


def tune_exp3_ula_step(
    b_v: float,
    N: int,
    dataset_seed: int = 0,
    T: int = 20000,
    init_mode: str = "prior",
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    h_grid: Sequence[float] = ULA_H_GRID,
) -> Dict[str, Any]:
    """Tune ULA step size h on the 3 tuning seeds over the full T=20,000 horizon
    (PLAN_v2.md §1a, §6; MATH_BLUEPRINT.md §11):
    Filter to h values with zero divergence on any tuning seed over the full horizon,
    then pick the h with the best (lowest mean) WGF V(z_T).
    """
    model, _, ref, _ = make_exp3_model_and_ref(b_v=b_v, dataset_seed=dataset_seed)
    bv_id = 0 if abs(b_v - 0.04) < 1e-6 else 1
    cell_seed = 3000 + 100 * bv_id + 10 * dataset_seed + N
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_exp3(
        cell_seed, tuning_seeds, N, model, init_mode=init_mode, z0_mode="bank"
    )
    log_z_star = ref["log_z_star"]
    batched_fn = get_batched_recursion_runner_exp3(model, N, T, kernel_type="ula", gain_type="wgf")

    def eval_h_val(h_val: float) -> Dict[str, Any]:
        out = batched_fn(
            th_b,
            lp_b,
            lz_b,
            kl_b,
            jnp.int64(init_ev),
            jnp.float64(2.0),
            jnp.float64(20.0),
            jnp.float64(1.0),
            jnp.float64(0.0),
            jnp.float64(h_val),
            jnp.float64(0.1),
        )
        diverged = np.asarray(out["diverged"])
        failed = np.asarray(out["failed"])
        log_mu_hist = np.asarray(out["log_mu_hist"])
        any_fail = bool(np.any(diverged | failed))
        if not any_fail:
            half = T // 2
            log_z_wgf = logsumexp(log_mu_hist[:, half:, :], axis=1) - math.log(float(T - half))
            Vs = [bregman_div_from_log_np(log_z_wgf[s], log_z_star) for s in range(len(tuning_seeds))]
            mean_V = float(np.mean(Vs))
        else:
            mean_V = float("inf")
        return {
            "h": float(h_val),
            "any_fail": any_fail,
            "num_failed": int(np.sum(diverged | failed)),
            "mean_V": mean_V,
        }

    records = [eval_h_val(h) for h in h_grid]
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
        edge_records = [eval_h_val(h) for h in edge_grid]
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


def _rejection_streak_stats(unchanged_1d: np.ndarray) -> Tuple[int, int]:
    """Return (max_streak, steps_in_streaks_gt_100) for a 1-D boolean array."""
    if not np.any(unchanged_1d):
        return 0, 0
    padded = np.concatenate([[False], unchanged_1d, [False]])
    diffs = np.diff(padded.astype(np.int32))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    max_s = int(np.max(lengths))
    gt100_steps = int(np.sum(lengths[lengths > 100]))
    return max_s, gt100_steps


def compute_bank_diagnostics_exp3(
    theta_hist_prefix: np.ndarray,
    theta_0: np.ndarray,
) -> Dict[str, float]:
    """Compute Exp. 3 trajectory diagnostics up to a checkpoint (PLAN_v2.md §6, FOLLOWUP_2.md §4):
    - min_acc_v: minimum accepted/visited variance v = exp(s) across all steps and particles
    - mean_move_per_iter: mean Euclidean movement ||theta_t^(j) - theta_{t-1}^(j)||_2 per particle/iter
    - max_rej_streak: longest contiguous streak of zero movement across particles
    - stall_frac_gt100: fraction of particle-iterations spent inside a rejection streak longer than 100.
    """
    # theta_hist_prefix: (t_end, N, 2), theta_0: (N, 2)
    full_path = np.concatenate([theta_0[None, :, :], theta_hist_prefix], axis=0)  # (t_end+1, N, 2)
    s_vals = full_path[:, :, 1]
    finite_s = s_vals[np.isfinite(s_vals)]
    min_acc_v = float(np.exp(max(float(np.min(finite_s)), -700.0))) if finite_s.size > 0 else float("nan")

    diffs = np.diff(full_path, axis=0)  # (t_end, N, 2)
    step_norms = np.linalg.norm(diffs, axis=2)  # (t_end, N)
    finite_norms = step_norms[np.isfinite(step_norms)]
    mean_move = float(np.mean(finite_norms)) if finite_norms.size > 0 else float("nan")

    unchanged = step_norms == 0.0  # (t_end, N)
    t_end, N = unchanged.shape
    max_streak = 0
    total_gt100 = 0
    for j in range(N):
        ms, gt100 = _rejection_streak_stats(unchanged[:, j])
        if ms > max_streak:
            max_streak = ms
        total_gt100 += gt100
    stall_frac = float(total_gt100) / float(max(t_end * N, 1))
    return {
        "min_acc_v": min_acc_v,
        "mean_move_per_iter": mean_move,
        "max_rej_streak": int(max_streak),
        "stall_frac_gt100": stall_frac,
    }


def run_exp3_cell(
    b_v: float,
    method: str,
    N: int,
    variant: str = "main",
    dataset_seed: int = 0,
    run_seeds: Sequence[int] = EVAL_SEEDS,
    T: int = 20000,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    ula_h: float = 0.01,
    p_J: float = 0.2,
    init_mode: str = "prior",
    save_snapshots: bool = True,
) -> List[Dict[str, Any]]:
    """Run one Experiment 3 cell across all `run_seeds` in a single vmap batch,
    save snapshots at checkpoints, and evaluate all exact 2-D quadrature and diagnostic metrics.
    """
    if len(run_seeds) > 2 and T * N >= 10_000_000:
        rows_all: List[Dict[str, Any]] = []
        chunk_size = 2
        for i in range(0, len(run_seeds), chunk_size):
            sub_seeds = run_seeds[i : i + chunk_size]
            sub_rows = run_exp3_cell(
                b_v=b_v,
                method=method,
                N=N,
                variant=variant,
                dataset_seed=dataset_seed,
                run_seeds=sub_seeds,
                T=T,
                checkpoints=checkpoints,
                gain_a=gain_a,
                gain_b=gain_b,
                ula_h=ula_h,
                p_J=p_J,
                init_mode=init_mode,
                save_snapshots=False,
            )
            rows_all.extend(sub_rows)
        rows_all.sort(key=lambda r: (r["checkpoint"], r["seed"]))
        return rows_all

    model, ds, ref, pre = make_exp3_model_and_ref(b_v=b_v, dataset_seed=dataset_seed)
    bv_id = 0 if abs(b_v - 0.04) < 1e-6 else 1
    cell_seed = 3000 + 100 * bv_id + 10 * dataset_seed + N
    S_seeds = len(run_seeds)
    bv_str = bv_tag(b_v)
    target_label = f"bv_{bv_str}"

    z0_mode = "bank" if (method in ("WGF", "McLatchie2026") or init_mode == "near_needle") else "prior_mc"
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_exp3(
        cell_seed, run_seeds, N, model, init_mode=init_mode, z0_mode=z0_mode, M0=1024
    )
    th_0_np = np.asarray(th_b)

    t0_run = time.perf_counter()
    if method in ("EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local", "EFP-PoisGibbs", "EFP-ULA", "WGF"):
        if method in ("EFP", "EFP-local"):
            kernel_type = "ghmc_mix"
            gain_type = "efp"
            semi_conj = False
            if method == "EFP-local":
                p_J = 0.0
            kernel_label = "ghmc_jump" if p_J > 0.0 else "ghmc"
        elif method == "EFP-MEADS":
            kernel_type = "ghmc_meads_mix"
            gain_type = "efp"
            semi_conj = False
            kernel_label = "ghmc_meads_jump" if p_J > 0.0 else "ghmc_meads"
        elif method == "EFP-GHMC-P":
            kernel_type = "ghmc_p_mix"
            gain_type = "efp"
            semi_conj = False
            kernel_label = "ghmc_p_jump" if p_J > 0.0 else "ghmc_p"
        elif method == "EFP-PoisGibbs":
            kernel_type = "poisson_gibbs"
            gain_type = "efp"
            semi_conj = True
            kernel_label = "poisson_gibbs"
        elif method == "EFP-ULA":
            kernel_type = "ula"
            gain_type = "efp"
            semi_conj = False
            kernel_label = "ula"
        else:
            kernel_type = "ula"
            gain_type = "wgf"
            semi_conj = False
            kernel_label = "ula"

        batched_fn = get_batched_recursion_runner_exp3(
            model, N, T, kernel_type=kernel_type, gain_type=gain_type, semi_conjugate=semi_conj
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

        th_hist = np.asarray(out["theta_hist"])       # (S, T, N, 2)
        log_z_hist = np.asarray(out["log_z_hist"])    # (S, T, n)
        log_mu_hist = np.asarray(out["log_mu_hist"])  # (S, T, n)
        evals_hist = np.asarray(out["evals_hist"])    # (S, T)
        j_props_hist = np.asarray(out["jump_props_hist"])  # (S, T)
        j_accs_hist = np.asarray(out["jump_accs_hist"])    # (S, T)
        j_cross_hist = np.asarray(out["jump_crosses_hist"])  # (S, T)
        failed_arr = np.asarray(out["failed"])
        diverged_arr = np.asarray(out["diverged"])
        first_fail_arr = np.asarray(out["time_to_first_failure"])
        adapted_steps = np.asarray(out["adapted_steps"])
        meads_eps = np.asarray(out["meads_eps"])
        meads_damping = np.asarray(out["meads_damping"])
        meads_rho = np.asarray(out["meads_rho"])
        meads_diag_P = np.asarray(out["meads_diag_P"])
    elif method == "McLatchie2026":
        kernel_label = "blocked_gibbs"
        alpha_val = int(round(N * model.lam / float(model.n)))  # N * 4 / 16 in {1, 16}
        batched_mc = get_batched_mc2026_runner_exp3(model, N, T, alpha=alpha_val)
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
        failed_arr = np.asarray(out["failed"])
        diverged_arr = np.asarray(out["diverged"])
        first_fail_arr = np.asarray(out["time_to_first_failure"])
        adapted_steps = None
        meads_eps = None
        meads_damping = None
        meads_rho = None
        meads_diag_P = None
    else:
        raise ValueError(f"Unknown method: {method}")

    rows: List[Dict[str, Any]] = []
    if method in ("EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local", "EFP-PoisGibbs", "EFP-ULA"):
        # Batch-evaluate all valid (checkpoint, seed) tilts together on GPU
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
            batch_metrics = exp3_evaluate_tilt_metrics_batched(
                np.stack(valid_lzs, axis=0), ref, ds, pre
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
                    / f"exp3_{target_label}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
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
                bank_frac_A = float(np.mean(th_hist[s_idx, idx, :, 0] < 0.0)) if not failed_now else float("nan")
                diag = compute_bank_diagnostics_exp3(th_hist[s_idx, :ckpt], th_0_np[s_idx])
                if method in ("EFP", "EFP-MEADS", "EFP-GHMC-P") and p_J > 0.0 and j_props_hist is not None and not failed_now:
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
                        "w1": float("nan"),
                        "ks": float("nan"),
                        "w1_nu": float("nan"),
                        "ks_nu": float("nan"),
                        "w1_s": float("nan"),
                        "ks_s": float("nan"),
                        "nll": float("nan"),
                        "nll_ref": float(ref["nll_star"]),
                        "nll_diff": float("nan"),
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": float("nan"),
                        "needle_mass": float("nan"),
                        "mode_weight_err": float("nan"),
                        "var_floor_mass": float("nan"),
                        "grid_truncated": False,
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "S": float("nan"),
                        "G": float("nan"),
                        "G_bar": float("nan"),
                        "gap_plugin": float("nan"),
                        "gap_se": float("nan"),
                    }

                tunables_dict = {
                    "b_v": float(b_v),
                    "gain_a": gain_a,
                    "gain_b": gain_b,
                    "p_J": p_J if method in ("EFP", "EFP-MEADS", "EFP-GHMC-P", "EFP-local") else 0.0,
                    "ula_h": ula_h if method == "EFP-ULA" else None,
                    "adapted_step_mean": float(np.mean(adapted_steps[s_idx])) if method in ("EFP", "EFP-GHMC-P", "EFP-local") else None,
                    "init_mode": init_mode,
                }
                if method in ("EFP-MEADS", "EFP-GHMC-P"):
                    tunables_dict["eps"] = float(meads_eps[s_idx]) if method == "EFP-MEADS" else float(np.mean(adapted_steps[s_idx]))
                    tunables_dict["damping"] = float(meads_damping[s_idx]) if method == "EFP-MEADS" else 1.0 - 0.9
                    tunables_dict["rho"] = float(meads_rho[s_idx]) if method == "EFP-MEADS" else 0.9
                    tunables_dict["diag_P"] = [float(x) for x in meads_diag_P[s_idx]]
                rows.append(
                    {
                        "experiment": "exp3",
                        "target": target_label,
                        "b_v": float(b_v),
                        "method": method,
                        "kernel": kernel_label,
                        "variant": variant,
                        "N": N,
                        "d": 2,
                        "dataset_seed": dataset_seed,
                        "seed": int(r_seed),
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": int(evals_hist[s_idx, idx]),
                        "wall_s_run": wall_run * (ckpt / float(T)),
                        "wall_s_eval": wall_eval_per,
                        **m,
                        **diag,
                        "jump_accept_rate": j_acc_rate,
                        "jump_basin_cross_frac": j_cross_frac,
                        "failed": failed_now,
                        "diverged": div_now,
                        "time_to_first_failure": ttff,
                        "tunables": json.dumps(tunables_dict),
                    }
                )
    else:
        # Cloud methods: WGF and McLatchie2026
        for ckpt in checkpoints:
            idx = ckpt - 1
            half = ckpt // 2
            n_pool = ckpt - half
            pooled = th_hist[:, half:ckpt, :, :].reshape(S_seeds, n_pool * N, 2)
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
                    / f"exp3_{target_label}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
                )
                np.savez_compressed(
                    snap_path,
                    run_seeds=np.asarray(run_seeds, dtype=np.int64),
                    log_z=log_z_ckpt,
                    z=np.exp(log_z_ckpt),
                    cloud_thinned=pooled_eval,
                    theta_bank=th_hist[:, idx, :, :],
                )
            t0_eval = time.perf_counter()
            valid_mask = [not (bool(failed_arr[s]) and first_fail_arr[s] <= ckpt) for s in range(S_seeds)]
            if any(valid_mask):
                valid_indices = [s for s, ok in enumerate(valid_mask) if ok]
                valid_metrics = exp3_evaluate_cloud_metrics_batched(
                    pooled_eval[valid_indices], log_z_ckpt[valid_indices], ref, ds
                )
            else:
                valid_metrics = []
            wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_metrics), 1)
            v_iter = iter(valid_metrics)

            for s_idx, r_seed in enumerate(run_seeds):
                failed_now = not valid_mask[s_idx]
                div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                ttff = int(first_fail_arr[s_idx]) if failed_now else 0
                diag = compute_bank_diagnostics_exp3(th_hist[s_idx, :ckpt], th_0_np[s_idx])

                if not failed_now:
                    m = next(v_iter)
                else:
                    m = {
                        "V": float("nan"),
                        "w1": float("nan"),
                        "ks": float("nan"),
                        "w1_nu": float("nan"),
                        "ks_nu": float("nan"),
                        "w1_s": float("nan"),
                        "ks_s": float("nan"),
                        "nll": float("nan"),
                        "nll_ref": float(ref["nll_star"]),
                        "nll_diff": float("nan"),
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": float("nan"),
                        "needle_mass": float("nan"),
                        "mode_weight_err": float("nan"),
                        "var_floor_mass": float("nan"),
                        "grid_truncated": False,
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "S": float("nan"),
                        "G": float("nan"),
                        "G_bar": float("nan"),
                        "gap_plugin": float("nan"),
                        "gap_se": float("nan"),
                    }

                tunables_dict = {
                    "b_v": float(b_v),
                    "ula_h": ula_h if method == "WGF" else None,
                    "alpha": int(round(N * model.lam / float(model.n))) if method == "McLatchie2026" else None,
                    "init_mode": init_mode,
                }
                rows.append(
                    {
                        "experiment": "exp3",
                        "target": target_label,
                        "b_v": float(b_v),
                        "method": method,
                        "kernel": kernel_label,
                        "variant": variant,
                        "N": N,
                        "d": 2,
                        "dataset_seed": dataset_seed,
                        "seed": int(r_seed),
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": int(evals_hist[s_idx, idx]),
                        "wall_s_run": wall_run * (ckpt / float(T)),
                        "wall_s_eval": wall_eval_per,
                        **m,
                        **diag,
                        "jump_accept_rate": float("nan"),
                        "jump_basin_cross_frac": float("nan"),
                        "failed": failed_now,
                        "diverged": div_now,
                        "time_to_first_failure": ttff,
                        "tunables": json.dumps(tunables_dict),
                    }
                )

    return rows
