"""Experiment 1 building blocks, tuning, cell runner, and checkpoint evaluation (PLAN_v2.md §4)."""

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

from pro_efp.data import DATA_DIR, get_exp1_dataset
from pro_efp.metrics import (
    bregman_div_from_log_np,
    exp1_evaluate_cloud_metrics_batched,
    exp1_evaluate_tilt_metrics,
    w1_ks_1d_tilt,
)
from pro_efp.methods import (
    DEFAULT_CHECKPOINTS,
    _get_compiled_recursion_core,
    init_bank_and_z0,
    make_mc2026_scan_fn,
    make_seed_keys,
)
from pro_efp.models import GaussianLocation1D
from pro_efp.reference import (
    _exp1_grid_precompute,
    build_or_load_exp1_reference,
    exp1_nll_tilt_quadrature,
)


SNAPSHOTS_DIR = Path(__file__).resolve().parents[2] / "snapshots"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

TUNING_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 20))
ULA_H_GRID = tuple(2.0 ** (-k) for k in range(2, 13))

_MODEL_REF_CACHE: Dict[Tuple[str, int], Tuple[GaussianLocation1D, Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]] = {}
_VMAP_REC_CACHE: Dict[Tuple[Any, ...], Any] = {}
_VMAP_MC2026_CACHE: Dict[Tuple[Any, ...], Any] = {}


def make_exp1_model_and_ref(
    target: str,
    dataset_seed: int = 0,
    data_dir: Path = DATA_DIR,
) -> Tuple[GaussianLocation1D, Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    """Load Exp. 1 dataset, build model, load reference, and precompute grid quantities (cached)."""
    key = (target, int(dataset_seed))
    if key in _MODEL_REF_CACHE:
        return _MODEL_REF_CACHE[key]
    ds = get_exp1_dataset(target=target, seed=dataset_seed, data_dir=data_dir)
    ref = build_or_load_exp1_reference(target=target, seed=dataset_seed, data_dir=data_dir)
    model = GaussianLocation1D(
        x=ds["x"],
        s0=float(ds["s0"]),
        tau=float(ds["tau"]),
        lam=float(ds["lam"]),
    )
    pre = _exp1_grid_precompute(
        ref["grid"], ref["w"], ds["x"], float(ds["s0"]), float(ds["tau"])
    )
    _MODEL_REF_CACHE[key] = (model, ds, ref, pre)
    return model, ds, ref, pre


def get_batched_recursion_runner(
    model: GaussianLocation1D,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str,
):
    """Return cached vmap-over-seeds JIT function taking dynamic scalar hyperparameters."""
    key = (id(model), N, T, kernel_type, gain_type)
    if key in _VMAP_REC_CACHE:
        return _VMAP_REC_CACHE[key]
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
    _VMAP_REC_CACHE[key] = batched
    return batched


def get_batched_mc2026_runner(
    model: GaussianLocation1D,
    N: int,
    T: int,
    sampler_type: str,
    alpha: int,
    with_single_jump: bool,
):
    """Return cached vmap-over-seeds JIT function for McLatchie 2026."""
    key = (id(model), N, T, sampler_type, alpha, with_single_jump)
    if key in _VMAP_MC2026_CACHE:
        return _VMAP_MC2026_CACHE[key]
    scan_fn = make_mc2026_scan_fn(
        model=model,
        N=N,
        T=T,
        sampler_type=sampler_type,
        alpha=alpha,
        hmc_L_f=10,
        with_single_jump=with_single_jump,
    )
    batched = jax.jit(jax.vmap(scan_fn, in_axes=(0, 0)))
    _VMAP_MC2026_CACHE[key] = batched
    return batched


def prepare_seed_batch_inputs(
    cell_seed: int,
    run_seeds: Sequence[int],
    N: int,
    model: GaussianLocation1D,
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


def tune_exp1_ula_step(
    target: str,
    N: int,
    dataset_seed: int = 0,
    T: int = 20000,
    init_mode: str = "prior",
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    h_grid: Sequence[float] = ULA_H_GRID,
) -> Dict[str, Any]:
    """Tune ULA step size h on the 3 tuning seeds over the full T=20,000 horizon
    (PLAN_v2.md §1a, MATH_BLUEPRINT.md §11):
    Filter to h values with zero divergence on any tuning seed over the full horizon,
    then pick the h with the best (lowest mean) WGF V(z_T).
    Also check 4 further halvings if 2^-12 is selected (step grid edge rule).
    """
    model, _, ref, _ = make_exp1_model_and_ref(target=target, dataset_seed=dataset_seed)
    cell_seed = 100 * (0 if target == "smooth" else 1) + 10 * dataset_seed + N
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs(
        cell_seed, tuning_seeds, N, model, init_mode=init_mode, z0_mode="bank"
    )
    log_z_star = ref["log_z_star"]
    batched_fn = get_batched_recursion_runner(model, N, T, kernel_type="ula", gain_type="wgf")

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
        log_mu_hist = np.asarray(out["log_mu_hist"])  # (S, T, n)
        any_fail = bool(np.any(diverged | failed))
        if not any_fail:
            half = T // 2
            log_z_wgf = logsumexp(log_mu_hist[:, half:, :], axis=1) - math.log(float(T - half))
            Vs = [
                bregman_div_from_log_np(log_z_wgf[s], log_z_star)
                for s in range(len(tuning_seeds))
            ]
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

    return {
        "selected_h": float(selected_h),
        "largest_stable_h": float(largest_stable_h),
        "records": records,
        "edge_records": edge_records,
    }


def select_exp1_gain_b(
    b_candidates: Sequence[float] = (20.0, 100.0),
    T: int = 20000,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
) -> Dict[str, Any]:
    """Select EFP gain offset b in {20, 100} on Exp. 1 tuning seeds by geometric-mean V
    over the eight (target, N) cells (MATH_BLUEPRINT.md §11).
    """
    cells = [(t, N) for t in ("smooth", "separated") for N in (1, 4, 8, 64)]
    results_per_b: Dict[float, Dict[str, Any]] = {}

    for b_val in b_candidates:
        cell_Vs = []
        cell_means = {}
        for target, N in cells:
            model, _, ref, _ = make_exp1_model_and_ref(target=target, dataset_seed=0)
            cell_seed = 100 * (0 if target == "smooth" else 1) + N
            th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs(
                cell_seed, tuning_seeds, N, model, init_mode="prior", z0_mode="prior_mc"
            )
            batched_fn = get_batched_recursion_runner(
                model, N, T, kernel_type="mala_mix", gain_type="efp"
            )
            out = batched_fn(
                th_b,
                lp_b,
                lz_b,
                kl_b,
                jnp.int64(init_ev),
                jnp.float64(2.0),
                jnp.float64(b_val),
                jnp.float64(1.0),
                jnp.float64(0.2),
                jnp.float64(0.01),
                jnp.float64(0.1),
            )
            log_z_final = np.asarray(out["log_z_final"])
            log_z_star = ref["log_z_star"]
            Vs = [
                bregman_div_from_log_np(log_z_final[s], log_z_star)
                for s in range(len(tuning_seeds))
            ]
            cell_Vs.extend(Vs)
            cell_means[f"{target}_N{N}"] = float(np.mean(Vs))

        geom_mean_V = float(np.exp(np.mean(np.log(np.maximum(cell_Vs, 1e-30)))))
        results_per_b[str(float(b_val))] = {
            "b": float(b_val),
            "geom_mean_V": geom_mean_V,
            "cell_means": cell_means,
            "all_Vs": cell_Vs,
        }

    best_k = min(results_per_b.keys(), key=lambda b_k: results_per_b[b_k]["geom_mean_V"])
    return {
        "selected_b": float(results_per_b[best_k]["b"]),
        "candidates": results_per_b,
    }


def evaluate_exp1_qn2_row(
    target: str,
    dataset_seed: int = 0,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
) -> List[Dict[str, Any]]:
    """Evaluate exact m=2 marginal bar_q_{n,2} (MATH_BLUEPRINT.md §7.3)."""
    _, ds, ref, _ = make_exp1_model_and_ref(target=target, dataset_seed=dataset_seed)
    log_z_qn2 = ref["log_z_qn2"]
    V_qn2 = bregman_div_from_log_np(log_z_qn2, ref["log_z_star"])
    # Interpolate bar_q_n2 from grid_qn2 (1201 pts) onto primary grid (6001 pts) for W_1 and KS
    bar_q_interp = np.interp(ref["grid"], ref["grid_qn2"], ref["bar_q_n2"])
    w1_qn2, ks_qn2 = w1_ks_1d_tilt(
        ref["grid"], bar_q_interp, ref["cdf_grid"], ref["cdf_star"], refinement=20
    )
    w_A_qn2 = float(ref["w_A_qn2"])
    mode_err_qn2 = abs(w_A_qn2 - float(ref["w_star_A"]))
    nll_qn2 = exp1_nll_tilt_quadrature(
        ref["log_bar_q_n2"],
        ref["grid_qn2"],
        np.log(ref["w_qn2"]),
        float(ds["s0"]),
        ref["gh_nodes"],
        ref["gh_weights"],
    )
    nll_ref = float(ref["nll_star"])
    rows = []
    for ckpt in checkpoints:
        rows.append(
            {
                "experiment": "exp1",
                "target": target,
                "method": "McLatchie2026_exact_m2",
                "variant": "exact_quadrature",
                "kernel": "exact_quadrature",
                "N": 2,
                "d": 1,
                "dataset_seed": dataset_seed,
                "seed": 0,
                "checkpoint": ckpt,
                "iters": 0,
                "evals": 0,
                "wall_s_run": 0.0,
                "wall_s_eval": 0.0,
                "V": V_qn2,
                "w1": w1_qn2,
                "ks": ks_qn2,
                "nll": nll_qn2,
                "nll_ref": nll_ref,
                "mode_weight_err": mode_err_qn2,
                "S": float("nan"),
                "kl_fwd": float("nan"),
                "kl_rev": float("nan"),
                "J_gap": float("nan"),
                "G": float("nan"),
                "G_bar": float("nan"),
                "gap_plugin": float("nan"),
                "gap_se": float("nan"),
                "failed": False,
                "diverged": False,
                "time_to_first_failure": 0,
                "tilt_mass_A": float("nan"),
                "bank_frac_A": w_A_qn2,
                "jump_accept_rate": float("nan"),
                "jump_basin_cross_frac": float("nan"),
                "max_rej_streak": 0,
                "stall_frac_gt100": 0.0,
                "tunables": "exact_2d_quadrature_m2",
            }
        )
    return rows


def evaluate_exp1_closed_form_rows(
    target: str,
    dataset_seed: int = 0,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
) -> List[Dict[str, Any]]:
    """Evaluate exact closed-form / quadrature held-out NLL and posterior metrics for:
      - Standard Bayes posterior (lambda = n = 64)
      - Tempered posterior (lambda = sqrt(n) = 8)
    as reference rows (FOLLOWUP_3.md §2).
    """
    _, ds, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=dataset_seed)
    grid = ref["grid"]
    w_grid = ref["w"]
    log_w = pre["log_w"]
    nll_ref = float(ref["nll_star"])
    s0 = float(ds["s0"])

    # 1. Standard Bayes posterior (lambda = n)
    log_unnorm_bayes = pre["log_prior"] + np.sum(pre["log_Phi"], axis=1)
    log_Z_bayes = float(logsumexp(log_w + log_unnorm_bayes))
    log_q_bayes = log_unnorm_bayes - log_Z_bayes
    q_bayes = np.exp(log_q_bayes)
    log_z_bayes = logsumexp((log_w + log_q_bayes)[:, None] + pre["log_Phi"], axis=0)
    V_bayes = bregman_div_from_log_np(log_z_bayes, ref["log_z_star"])
    w1_bayes, ks_bayes = w1_ks_1d_tilt(
        grid, q_bayes, ref["cdf_grid"], ref["cdf_star"], refinement=20
    )
    w_A_bayes = float(np.sum(w_grid[grid < 0.0] * q_bayes[grid < 0.0]))
    mode_err_bayes = abs(w_A_bayes - float(ref["w_star_A"]))
    nll_bayes = exp1_nll_tilt_quadrature(
        log_q_bayes, grid, log_w, s0, ref["gh_nodes"], ref["gh_weights"]
    )

    # 2. Tempered posterior (lambda = sqrt(n) = 8)
    log_z_temp = ref["log_z_qn1"]
    q_temp = ref["q_qn1_grid"]
    V_temp = bregman_div_from_log_np(log_z_temp, ref["log_z_star"])
    w1_temp, ks_temp = w1_ks_1d_tilt(
        grid, q_temp, ref["cdf_grid"], ref["cdf_star"], refinement=20
    )
    w_A_temp = float(ref["w_A_qn1"])
    mode_err_temp = abs(w_A_temp - float(ref["w_star_A"]))
    nll_temp = float(ref["nll_qn1"])

    rows = []
    for ckpt in checkpoints:
        for method_name, N_val, V_v, w1_v, ks_v, nll_v, m_err, wA_v, tun_s in [
            ("StandardBayes_lam_n", 0, V_bayes, w1_bayes, ks_bayes, nll_bayes, mode_err_bayes, w_A_bayes, "closed_form_bayes_lambda=n"),
            ("TemperedPosterior_lam_sqrtn", 1, V_temp, w1_temp, ks_temp, nll_temp, mode_err_temp, w_A_temp, "closed_form_tempered_lambda=sqrt(n)"),
        ]:
            rows.append(
                {
                    "experiment": "exp1",
                    "target": target,
                    "method": method_name,
                    "variant": "closed_form",
                    "kernel": "closed_form",
                    "N": N_val,
                    "d": 1,
                    "dataset_seed": dataset_seed,
                    "seed": 0,
                    "checkpoint": ckpt,
                    "iters": 0,
                    "evals": 0,
                    "wall_s_run": 0.0,
                    "wall_s_eval": 0.0,
                    "V": V_v,
                    "w1": w1_v,
                    "ks": ks_v,
                    "nll": nll_v,
                    "nll_ref": nll_ref,
                    "mode_weight_err": m_err,
                    "S": float("nan"),
                    "kl_fwd": float("nan"),
                    "kl_rev": float("nan"),
                    "J_gap": float("nan"),
                    "G": float("nan"),
                    "G_bar": float("nan"),
                    "gap_plugin": float("nan"),
                    "gap_se": float("nan"),
                    "failed": False,
                    "diverged": False,
                    "time_to_first_failure": 0,
                    "tilt_mass_A": float("nan"),
                    "bank_frac_A": wA_v,
                    "jump_accept_rate": float("nan"),
                    "jump_basin_cross_frac": float("nan"),
                    "max_rej_streak": 0,
                    "stall_frac_gt100": 0.0,
                    "tunables": tun_s,
                }
            )
    return rows


def run_exp1_cell(
    target: str,
    method: str,
    N: int,
    variant: str = "main",
    dataset_seed: int = 0,
    run_seeds: Sequence[int] = EVAL_SEEDS,
    T: int = 20000,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    gain_b: float = 20.0,
    ula_h: float = 0.01,
    p_J: float = 0.2,
    init_mode: str = "prior",
    save_snapshots: bool = True,
    snapshots_dir: Path = SNAPSHOTS_DIR,
) -> List[Dict[str, Any]]:
    """Run one Experiment 1 cell across `run_seeds` and evaluate at all `checkpoints`.

    method: 'EFP', 'EFP-GHMC', 'EFP-MEADS', 'EFP-ULA', 'WGF', 'McLatchie2026', or 'McLatchie2026-HMC-MEADS'
    Returns list of result rows (one per seed x checkpoint).
    """
    model, ds, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=dataset_seed)
    S_seeds = len(run_seeds)
    cell_seed = 100 * (0 if target == "smooth" else 1) + 10 * dataset_seed + N

    # Analytic special case: McLatchie 2026 at N = 1 (tempered posterior q_{n,1}, no sampler run)
    if method == "McLatchie2026" and N == 1:
        log_z_qn1 = ref["log_z_qn1"]
        q_qn1_grid = ref["q_qn1_grid"]
        V_qn1 = bregman_div_from_log_np(log_z_qn1, ref["log_z_star"])
        w1_qn1, ks_qn1 = w1_ks_1d_tilt(
            ref["grid"], q_qn1_grid, ref["cdf_grid"], ref["cdf_star"], refinement=20
        )
        w_A_qn1 = float(ref["w_A_qn1"])
        mode_err_qn1 = abs(w_A_qn1 - float(ref["w_star_A"]))
        nll_qn1 = float(ref["nll_qn1"])
        nll_ref = float(ref["nll_star"])
        rows = []
        for ckpt in checkpoints:
            for s in run_seeds:
                rows.append(
                    {
                        "experiment": "exp1",
                        "target": target,
                        "method": method,
                        "variant": variant,
                        "kernel": "analytic_tempered",
                        "N": N,
                        "d": 1,
                        "dataset_seed": dataset_seed,
                        "seed": s,
                        "checkpoint": ckpt,
                        "iters": 0,
                        "evals": 0,
                        "wall_s_run": 0.0,
                        "wall_s_eval": 0.0,
                        "V": V_qn1,
                        "w1": w1_qn1,
                        "ks": ks_qn1,
                        "nll": nll_qn1,
                        "nll_ref": nll_ref,
                        "mode_weight_err": mode_err_qn1,
                        "S": float("nan"),
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "G": float("nan"),
                        "G_bar": float("nan"),
                        "gap_plugin": float("nan"),
                        "gap_se": float("nan"),
                        "failed": False,
                        "diverged": False,
                        "time_to_first_failure": 0,
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": w_A_qn1,
                        "jump_accept_rate": float("nan"),
                        "jump_basin_cross_frac": float("nan"),
                        "max_rej_streak": 0,
                        "stall_frac_gt100": 0.0,
                        "tunables": "analytic_tempered_posterior",
                    }
                )
        return rows

    z0_mode = (
        "bank"
        if (method in ("WGF", "McLatchie2026", "McLatchie2026-HMC-MEADS") or init_mode == "adverse")
        else "prior_mc"
    )
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs(
        cell_seed, run_seeds, N, model, init_mode=init_mode, z0_mode=z0_mode
    )

    t0_run = time.perf_counter()
    if method in ("EFP", "EFP-GHMC", "EFP-MEADS", "EFP-ULA", "WGF"):
        if method == "EFP":
            kernel_type = "mala_mix"
            gain_type = "efp"
            kernel_label = "mala_jump" if p_J > 0.0 else "mala"
        elif method == "EFP-GHMC":
            kernel_type = "ghmc_mix"
            gain_type = "efp"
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
            kernel_type = "ula_loo" if variant == "loo" else "ula"
            gain_type = "wgf"
            kernel_label = "ula_loo" if variant == "loo" else "ula"

        batched_fn = get_batched_recursion_runner(
            model=model, N=N, T=T, kernel_type=kernel_type, gain_type=gain_type
        )
        out = batched_fn(
            th_b,
            lp_b,
            lz_b,
            kl_b,
            jnp.int64(init_ev),
            jnp.float64(2.0),
            jnp.float64(gain_b),
            jnp.float64(1.0),
            jnp.float64(p_J),
            jnp.float64(ula_h),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out["theta_final"])
    elif method in ("McLatchie2026", "McLatchie2026-HMC-MEADS"):
        alpha_val = (N * float(ds["lam"])) / float(ds["n"])
        with_jump = "hmc_jump" in variant
        if method == "McLatchie2026-HMC-MEADS":
            sampler_type = "hmc_meads"
            kernel_label = "hmc_meads_jump" if with_jump else "hmc_meads"
            use_gibbs = False
        else:
            use_gibbs = abs(alpha_val - round(alpha_val)) < 1e-12 and (not with_jump)
            sampler_type = "blocked_gibbs" if use_gibbs else "hmc"
            kernel_label = "blocked_gibbs" if use_gibbs else ("hmc_jump" if with_jump else "hmc")
        batched_fn = get_batched_mc2026_runner(
            model=model,
            N=N,
            T=T,
            sampler_type=sampler_type,
            alpha=int(round(alpha_val)) if use_gibbs else 1,
            with_single_jump=with_jump,
        )
        out = batched_fn(th_b, kl_b)
        jax.block_until_ready(out["theta_final"])
    else:
        raise ValueError(f"Unknown method: {method}")

    wall_s_run_total = time.perf_counter() - t0_run
    wall_s_run_per_seed = wall_s_run_total / float(S_seeds)

    theta_hist = np.asarray(out["theta_hist"])    # (S, T, N, 1)
    log_mu_hist = np.asarray(out["log_mu_hist"])  # (S, T, n)
    evals_hist = np.asarray(out["evals_hist"])    # (S, T)
    failed_arr = np.asarray(out["failed"])        # (S,)
    diverged_arr = np.asarray(out["diverged"])    # (S,)
    first_fail_arr = np.asarray(out["time_to_first_failure"])  # (S,)
    log_z_hist = np.asarray(out["log_z_hist"]) if "log_z_hist" in out else log_mu_hist
    j_props_hist = np.asarray(out["jump_props_hist"]) if "jump_props_hist" in out else None
    j_accs_hist = np.asarray(out["jump_accs_hist"]) if "jump_accs_hist" in out else None
    j_cross_hist = np.asarray(out["jump_crosses_hist"]) if "jump_crosses_hist" in out else None
    max_streak_hist = np.asarray(out["max_streak_hist"])  # (S, T)
    gt100_steps_hist = np.asarray(out["gt100_steps_hist"])  # (S, T)
    meads_eps_arr = np.asarray(out["meads_eps"]) if "meads_eps" in out else None
    meads_damp_arr = np.asarray(out["meads_damping"]) if "meads_damping" in out else None
    meads_rho_arr = np.asarray(out["meads_rho"]) if "meads_rho" in out else None
    meads_diagP_arr = np.asarray(out["meads_diag_P"]) if "meads_diag_P" in out else None

    rows: List[Dict[str, Any]] = []
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    for ckpt in checkpoints:
        idx = ckpt - 1
        t0_eval = time.perf_counter()
        if method in ("EFP", "EFP-GHMC", "EFP-MEADS", "EFP-ULA"):
            log_z_ckpt = log_z_hist[:, idx, :]  # (S, n)
            theta_ckpt = theta_hist[:, idx, :, 0]  # (S, N)
            if save_snapshots:
                snap_path = (
                    snapshots_dir
                    / f"exp1_{target}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
                )
                np.savez(
                    snap_path,
                    run_seeds=np.asarray(run_seeds),
                    log_z=log_z_ckpt,
                    z=np.exp(log_z_ckpt),
                    theta_bank=theta_ckpt,
                )

            seed_metrics = [
                exp1_evaluate_tilt_metrics(log_z_ckpt[s], ref, ds, pre=pre)
                for s in range(S_seeds)
            ]
            wall_s_eval_per_seed = (time.perf_counter() - t0_eval) / float(S_seeds)

            for s_idx, s in enumerate(run_seeds):
                m = seed_metrics[s_idx]
                fail_t = int(first_fail_arr[s_idx])
                failed_at_ckpt = bool(failed_arr[s_idx]) and (0 < fail_t <= ckpt)
                div_at_ckpt = bool(diverged_arr[s_idx]) and (0 < fail_t <= ckpt)
                bank_frac_A = float(np.mean(theta_ckpt[s_idx] < 0.0))
                if method in ("EFP", "EFP-GHMC", "EFP-MEADS") and p_J > 0.0 and j_props_hist is not None:
                    jp = float(j_props_hist[s_idx, idx])
                    ja = float(j_accs_hist[s_idx, idx])
                    jc = float(j_cross_hist[s_idx, idx])
                    j_acc_rate = (ja / jp) if jp > 0.0 else float("nan")
                    j_cross_frac = (jc / ja) if ja > 0.0 else (0.0 if jp > 0.0 else float("nan"))
                else:
                    j_acc_rate = float("nan")
                    j_cross_frac = float("nan")
                max_strk = int(max_streak_hist[s_idx, idx])
                stall_f = float(gt100_steps_hist[s_idx, idx]) / float(max(ckpt * N, 1))
                tun_dict: Dict[str, Any] = {
                    "a": 2.0,
                    "b": float(gain_b),
                    "p_J": float(p_J) if method in ("EFP", "EFP-GHMC", "EFP-MEADS") else 0.0,
                    "init": init_mode,
                    "kernel": kernel_label,
                }
                if method == "EFP-ULA":
                    tun_dict["h"] = float(ula_h)
                if meads_eps_arr is not None and method in ("EFP", "EFP-GHMC", "EFP-MEADS"):
                    tun_dict["eps"] = float(meads_eps_arr[s_idx])
                if method == "EFP-MEADS" and meads_damp_arr is not None:
                    tun_dict["damping"] = float(meads_damp_arr[s_idx])
                    tun_dict["rho"] = float(meads_rho_arr[s_idx])
                    tun_dict["diag_P"] = np.asarray(meads_diagP_arr[s_idx]).tolist()
                elif method == "EFP-GHMC":
                    tun_dict["rho"] = 0.9
                    tun_dict["diag_P"] = [1.0]
                rows.append(
                    {
                        "experiment": "exp1",
                        "target": target,
                        "method": method,
                        "variant": variant,
                        "kernel": kernel_label,
                        "N": N,
                        "d": 1,
                        "dataset_seed": dataset_seed,
                        "seed": s,
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": int(evals_hist[s_idx, idx]),
                        "wall_s_run": wall_s_run_per_seed * (float(ckpt) / float(T)),
                        "wall_s_eval": wall_s_eval_per_seed,
                        "V": m["V"],
                        "w1": m["w1"],
                        "ks": m["ks"],
                        "nll": m["nll"],
                        "nll_ref": m["nll_ref"],
                        "mode_weight_err": m["mode_weight_err"],
                        "S": m["S"],
                        "kl_fwd": m["kl_fwd"],
                        "kl_rev": m["kl_rev"],
                        "J_gap": m["J_gap"],
                        "G": m["G"],
                        "G_bar": m["G_bar"],
                        "gap_plugin": m["gap_plugin"],
                        "gap_se": m["gap_se"],
                        "failed": failed_at_ckpt,
                        "diverged": div_at_ckpt,
                        "time_to_first_failure": fail_t if failed_at_ckpt else 0,
                        "tilt_mass_A": m["tilt_mass_A"],
                        "bank_frac_A": bank_frac_A,
                        "jump_accept_rate": j_acc_rate,
                        "jump_basin_cross_frac": j_cross_frac,
                        "max_rej_streak": max_strk,
                        "stall_frac_gt100": stall_f,
                        "tunables": json.dumps(tun_dict),
                    }
                )
        else:
            # Cloud methods (WGF, McLatchie2026, McLatchie2026-HMC-MEADS): pool trailing half (ckpt//2, ckpt]
            half = ckpt // 2
            pooled = theta_hist[:, half:ckpt, :, 0].reshape(S_seeds, -1)  # (S, (ckpt - half)*N)
            log_z_cloud = logsumexp(log_mu_hist[:, half:ckpt, :], axis=1) - math.log(
                float(ckpt - half)
            )
            if save_snapshots:
                M_pool = pooled.shape[1]
                max_snap = 65536
                if M_pool > max_snap:
                    thin_idx = np.linspace(0, M_pool - 1, max_snap, dtype=np.int64)
                    thinned = pooled[:, thin_idx]
                else:
                    thinned = pooled
                snap_path = (
                    snapshots_dir
                    / f"exp1_{target}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
                )
                np.savez(
                    snap_path,
                    run_seeds=np.asarray(run_seeds),
                    log_z=log_z_cloud,
                    z=np.exp(log_z_cloud),
                    cloud_thinned=thinned,
                    terminal_bank=theta_hist[:, idx, :, 0],
                )

            seed_metrics = exp1_evaluate_cloud_metrics_batched(
                pooled, log_z_cloud, ref, ds
            )
            wall_s_eval_per_seed = (time.perf_counter() - t0_eval) / float(S_seeds)

            for s_idx, s in enumerate(run_seeds):
                m = seed_metrics[s_idx]
                fail_t = int(first_fail_arr[s_idx])
                failed_at_ckpt = bool(failed_arr[s_idx]) and (0 < fail_t <= ckpt)
                div_at_ckpt = bool(diverged_arr[s_idx]) and (0 < fail_t <= ckpt)
                max_strk = int(max_streak_hist[s_idx, idx])
                stall_f = float(gt100_steps_hist[s_idx, idx]) / float(max(ckpt * N, 1))
                tun_dict_c: Dict[str, Any] = {
                    "init": init_mode,
                    "kernel": kernel_label,
                    "variant": variant,
                }
                if method == "WGF":
                    tun_dict_c["h"] = float(ula_h)
                else:
                    tun_dict_c["alpha"] = float((N * float(ds["lam"])) / float(ds["n"]))
                    if meads_eps_arr is not None and "hmc" in kernel_label:
                        tun_dict_c["eps"] = float(meads_eps_arr[s_idx])
                    if method == "McLatchie2026-HMC-MEADS" and meads_damp_arr is not None:
                        tun_dict_c["damping"] = float(meads_damp_arr[s_idx])
                        tun_dict_c["rho"] = float(meads_rho_arr[s_idx])
                        tun_dict_c["diag_P"] = np.asarray(meads_diagP_arr[s_idx]).tolist()
                rows.append(
                    {
                        "experiment": "exp1",
                        "target": target,
                        "method": method,
                        "variant": variant,
                        "kernel": kernel_label,
                        "N": N,
                        "d": 1,
                        "dataset_seed": dataset_seed,
                        "seed": s,
                        "checkpoint": ckpt,
                        "iters": ckpt,
                        "evals": int(evals_hist[s_idx, idx]),
                        "wall_s_run": wall_s_run_per_seed * (float(ckpt) / float(T)),
                        "wall_s_eval": wall_s_eval_per_seed,
                        "V": m["V"],
                        "w1": m["w1"],
                        "ks": m["ks"],
                        "nll": m["nll"],
                        "nll_ref": m["nll_ref"],
                        "mode_weight_err": m["mode_weight_err"],
                        "S": float("nan"),
                        "kl_fwd": float("nan"),
                        "kl_rev": float("nan"),
                        "J_gap": float("nan"),
                        "G": float("nan"),
                        "G_bar": float("nan"),
                        "gap_plugin": float("nan"),
                        "gap_se": float("nan"),
                        "failed": failed_at_ckpt,
                        "diverged": div_at_ckpt,
                        "time_to_first_failure": fail_t if failed_at_ckpt else 0,
                        "tilt_mass_A": float("nan"),
                        "bank_frac_A": m["bank_frac_A"],
                        "jump_accept_rate": float("nan"),
                        "jump_basin_cross_frac": float("nan"),
                        "max_rej_streak": max_strk,
                        "stall_frac_gt100": stall_f,
                        "tunables": json.dumps(tun_dict_c),
                    }
                )

    return rows
