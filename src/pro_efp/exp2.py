"""Experiment 2 building blocks: ULA step-size tuning, conjugate Gaussian and non-conjugate
logistic regression cell runners, and checkpoint evaluation (PLAN_v2.md §5, MATH_BLUEPRINT.md §6.2–6.3, §8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import csv
import json
import math
import time
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm as scipy_norm

from pro_efp.data import DATA_DIR, get_exp2_gaussian_dataset, get_exp2_logistic_dataset
from pro_efp.metrics import (
    bregman_div_from_log_np,
    exp2_d2_evaluate_cloud_metrics_batched,
    exp2_d2_evaluate_tilt_metrics_batched,
    exp2_d64_evaluate_frozen_z_batched,
    exp2_evaluate_cloud_nll_and_mode_batched,
)
from pro_efp.methods import (
    DEFAULT_CHECKPOINTS,
    _get_compiled_recursion_core,
    init_bank_and_z0,
    make_mc2026_scan_fn,
    make_seed_keys,
)
from pro_efp.models import GaussianRegressionModel, LogisticRegressionModel
from pro_efp.reference import build_or_load_exp2_d2_reference


def pool_post_burnin_cloud(theta_hist: np.ndarray, max_particles: int = 65536) -> np.ndarray:
    """Pool second half of particle trajectory and thin to at most max_particles = 2^16 draws
    (MATH_BLUEPRINT.md §4, §5.4, §8).
    """
    t_len, N, d = theta_hist.shape
    half = t_len // 2
    pooled = theta_hist[half:, :, :].reshape((t_len - half) * N, d)
    if pooled.shape[0] > max_particles:
        thin_idx = np.linspace(0, pooled.shape[0] - 1, max_particles, dtype=np.int64)
        return pooled[thin_idx]
    return pooled


SNAPSHOTS_DIR = Path(__file__).resolve().parents[2] / "snapshots"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

TUNING_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 20))
ULA_H_GRID = tuple(2.0 ** (-k) for k in range(2, 13))

_MODEL_REF_CACHE_EXP2: Dict[Tuple[str, int, int], Tuple[Any, Dict[str, Any], Dict[str, Any] | None]] = {}
_VMAP_REC_CACHE_EXP2: Dict[Tuple[Any, ...], Any] = {}
_VMAP_MC2026_CACHE_EXP2: Dict[Tuple[Any, ...], Any] = {}


def make_exp2_model_and_ref(
    model_type: str,
    d: int,
    dataset_seed: int = 0,
    data_dir: Path = DATA_DIR,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any] | None]:
    """Load Exp. 2 dataset, build model, and load d=2 reference when d==2 (cached)."""
    key = (str(model_type), int(d), int(dataset_seed))
    if key in _MODEL_REF_CACHE_EXP2:
        return _MODEL_REF_CACHE_EXP2[key]

    if model_type == "gaussian":
        ds = get_exp2_gaussian_dataset(d=d, seed=dataset_seed, data_dir=data_dir)
        model = GaussianRegressionModel(
            X=ds["X"],
            y=ds["y"],
            sigma=float(ds["sigma"]),
            tau=float(ds["tau"]),
            lam=float(ds["lam"]),
            v_d=ds["v_d"],
        )
        ref = (
            build_or_load_exp2_d2_reference(seed=dataset_seed, data_dir=data_dir, verify_refinement=True)
            if d == 2
            else None
        )
    elif model_type == "logistic":
        if d != 64:
            raise ValueError(f"Logistic regression cell in Exp. 2 is only defined at d=64, got d={d}")
        ds = get_exp2_logistic_dataset(d=d, seed=dataset_seed, data_dir=data_dir)
        model = LogisticRegressionModel(
            X=ds["X"],
            y=ds["y"],
            tau=float(ds["tau"]),
            lam=float(ds["lam"]),
            v_d=ds["v_d"],
        )
        ref = None
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    _MODEL_REF_CACHE_EXP2[key] = (model, ds, ref)
    return model, ds, ref


def get_batched_recursion_runner_exp2(
    model: Any,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str,
):
    """Return cached vmap-over-seeds JIT function taking dynamic scalar hyperparameters."""
    key = (id(model), N, T, kernel_type, gain_type)
    if key in _VMAP_REC_CACHE_EXP2:
        return _VMAP_REC_CACHE_EXP2[key]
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
    _VMAP_REC_CACHE_EXP2[key] = batched
    return batched


def get_batched_mc2026_runner_exp2(
    model: Any,
    N: int,
    T: int,
    sampler_type: str,
    alpha: int = 1,
    init_step: float = 0.05,
):
    """Return cached vmap-over-seeds JIT function for McLatchie 2026 ('blocked_gibbs', 'hmc', or 'mwg')."""
    key = (id(model), N, T, sampler_type, alpha, init_step)
    if key in _VMAP_MC2026_CACHE_EXP2:
        return _VMAP_MC2026_CACHE_EXP2[key]
    scan_fn = make_mc2026_scan_fn(
        model=model,
        N=N,
        T=T,
        sampler_type=sampler_type,
        alpha=alpha,
        hmc_L_f=10,
        init_step=init_step,
        warmup_iters=1000,
        with_single_jump=False,
        semi_conjugate=False,
    )
    batched = jax.jit(jax.vmap(scan_fn, in_axes=(0, 0)))
    _VMAP_MC2026_CACHE_EXP2[key] = batched
    return batched


def _cell_seed_exp2(model_type: str, d: int, N: int, dataset_seed: int) -> int:
    m_id = 0 if model_type == "gaussian" else 1
    d_id = 0 if d == 2 else 1
    return 2000 + 500 * m_id + 200 * d_id + 50 * dataset_seed + N


def prepare_seed_batch_inputs_exp2(
    cell_seed: int,
    run_seeds: Sequence[int],
    N: int,
    model: Any,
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


def tune_exp2_ula_step(
    model_type: str,
    d: int,
    N: int,
    dataset_seed: int = 0,
    T: int = 20000,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    h_grid: Sequence[float] = ULA_H_GRID,
) -> Dict[str, Any]:
    """Tune ULA step size h on the 3 tuning seeds over the full T=20,000 horizon
    (PLAN_v2.md §1a, §5; MATH_BLUEPRINT.md §11):
    Filter to h values with zero divergence on any tuning seed over the full horizon,
    then pick the h with the best WGF V(z^WGF) at d=2 or best held-out NLL at d=64.
    """
    model, ds, ref = make_exp2_model_and_ref(model_type, d, dataset_seed=dataset_seed)
    cell_seed = _cell_seed_exp2(model_type, d, N, dataset_seed)
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_exp2(
        cell_seed, tuning_seeds, N, model, init_mode="prior", z0_mode="bank"
    )
    batched_fn = get_batched_recursion_runner_exp2(model, N, T, kernel_type="ula", gain_type="wgf")
    S_tune = len(tuning_seeds)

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
        any_fail = bool(np.any(diverged | failed))
        if not any_fail:
            if d == 2 and ref is not None:
                log_mu_hist = np.asarray(out["log_mu_hist"])
                half = T // 2
                log_z_wgf = logsumexp(log_mu_hist[:, half:, :], axis=1) - math.log(float(T - half))
                log_z_star = ref["log_z_star"]
                Vs = [bregman_div_from_log_np(log_z_wgf[s], log_z_star) for s in range(S_tune)]
                score = float(np.mean(Vs))
                metric_name = "mean_V"
            else:
                th_hist = np.asarray(out["theta_hist"])  # (S_tune, T, N, d)
                clouds = np.stack(
                    [np.asarray(pool_post_burnin_cloud(th_hist[s])) for s in range(S_tune)],
                    axis=0,
                )
                nlls, _ = exp2_evaluate_cloud_nll_and_mode_batched(clouds, ds, model_type=model_type)
                score = float(np.mean(nlls))
                metric_name = "mean_nll"
        else:
            score = float("inf")
            metric_name = "mean_V" if d == 2 else "mean_nll"
        return {
            "h": float(h_val),
            "any_fail": any_fail,
            "num_failed": int(np.sum(diverged | failed)),
            "metric_name": metric_name,
            "score": score,
        }

    records = [eval_h_val(h) for h in h_grid]
    stable = [r for r in records if not r["any_fail"] and math.isfinite(r["score"])]
    if stable:
        largest_stable_h = max(r["h"] for r in stable)
        best_record = min(stable, key=lambda r: r["score"])
        selected_h = best_record["h"]
    else:
        largest_stable_h = min(h_grid)
        selected_h = min(h_grid)

    edge_records = []
    if abs(selected_h - min(h_grid)) < 1e-18:
        edge_grid = [2.0 ** (-k) for k in range(13, 17)]
        edge_records = [eval_h_val(h) for h in edge_grid]
        stable_edge = [r for r in edge_records if not r["any_fail"] and math.isfinite(r["score"])]
        if stable_edge:
            all_stable = stable + stable_edge
            selected_h = min(all_stable, key=lambda r: r["score"])["h"]

    return {
        "model_type": model_type,
        "d": int(d),
        "N": int(N),
        "dataset_seed": int(dataset_seed),
        "selected_h": float(selected_h),
        "largest_stable_h": float(largest_stable_h),
        "records": records,
        "edge_records": edge_records,
    }


def evaluate_exp2_closed_form_rows(
    d: int,
    dataset_seed: int = 0,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
) -> List[Dict[str, Any]]:
    """Evaluate exact closed-form Gaussian posterior held-out NLL and metrics for:
      - Standard Bayes posterior (lambda = n = 64)
      - Tempered posterior (lambda = sqrt(n) = 8)
    in Exp. 2 Gaussian regression d in {2, 64} (FOLLOWUP_3.md §2).
    """
    model, ds, ref = make_exp2_model_and_ref("gaussian", d, dataset_seed=dataset_seed)
    X = np.asarray(ds["X"], dtype=np.float64)
    y = np.asarray(ds["y"], dtype=np.float64)
    X_test = np.asarray(ds["X_test"], dtype=np.float64)
    y_test = np.asarray(ds["y_test"], dtype=np.float64)
    v_d = np.asarray(ds["v_d"], dtype=np.float64)
    sigma2 = float(ds["sigma"]) ** 2
    tau2 = float(ds["tau"]) ** 2
    n = X.shape[0]
    lam_star = float(ds["lam"])  # sqrt(n) = 8.0
    target_label = f"gaussian_d{d}"
    nll_ref_val = float(ref["nll_star"]) if ref is not None else float("nan")
    w_star_A = float(ref["w_star_A"]) if ref is not None else float("nan")

    XtX = X.T @ X
    Xty = X.T @ y

    rows: List[Dict[str, Any]] = []
    for method_name, N_val, gamma_pow, label_str in [
        ("StandardBayes_lam_n", 0, 1.0, "closed_form_bayes_lambda=n"),
        ("TemperedPosterior_lam_sqrtn", 1, lam_star / float(n), "closed_form_tempered_lambda=sqrt(n)"),
    ]:
        prec_Q = (1.0 / tau2) * np.eye(d, dtype=np.float64) + (gamma_pow / sigma2) * XtX
        cov_Q = np.linalg.inv(prec_Q)
        mean_Q = cov_Q @ ((gamma_pow / sigma2) * Xty)

        # Exact closed-form predictive NLL: y_test | x_test ~ N(x_test^T mean_Q, sigma^2 + x_test^T cov_Q x_test)
        pred_mean = X_test @ mean_Q
        pred_var = sigma2 + np.einsum("mi,ij,mj->m", X_test, cov_Q, X_test)
        nll_exact = float(
            np.mean(0.5 * np.log(2.0 * math.pi * pred_var) + 0.5 * ((y_test - pred_mean) ** 2) / pred_var)
        )

        # Exact closed-form mode weight Q(v_d^T theta < 0)
        proj_mean = float(v_d @ mean_Q)
        proj_std = math.sqrt(max(float(v_d @ cov_Q @ v_d), 1e-30))
        wA_exact = float(scipy_norm.cdf(-proj_mean / proj_std))

        # Exact log z_i(Q) = E_Q[Phi_i(theta)] for Gaussian likelihood Phi_i(theta) = N(y_i | x_i^T theta, sigma^2)
        train_mean = X @ mean_Q
        train_var = sigma2 + np.einsum("ni,ij,nj->n", X, cov_Q, X)
        log_z_exact = -0.5 * np.log(2.0 * math.pi * train_var) - 0.5 * ((y - train_mean) ** 2) / train_var
        V_val = (
            bregman_div_from_log_np(log_z_exact, ref["log_z_star"])
            if ref is not None
            else float("nan")
        )
        nll_diff_val = (nll_exact - nll_ref_val) if ref is not None else float("nan")
        mode_err_val = abs(wA_exact - w_star_A) if ref is not None else float("nan")

        m_dict = {
            "V": V_val,
            "nll": nll_exact,
            "nll_ref": nll_ref_val,
            "nll_diff": nll_diff_val,
            "mode_weight_err": mode_err_val,
            "tilt_mass_A": wA_exact,
            "bank_frac_A": wA_exact,
            "max_rej_streak": 0,
            "stall_frac_gt100": 0.0,
        }
        tun_dict = {
            "model_type": "gaussian",
            "d": int(d),
            "sampler": "closed_form",
            "kernel": "closed_form",
            "description": label_str,
            "gamma_power": gamma_pow,
        }
        for ckpt in checkpoints:
            rows.append(
                _format_exp2_row(
                    model_type="gaussian",
                    d=d,
                    target=target_label,
                    variant="closed_form",
                    method=method_name,
                    sampler="closed_form",
                    N=N_val,
                    dataset_seed=dataset_seed,
                    seed=0,
                    checkpoint=ckpt,
                    full_data_evals=0,
                    wall_clock_s=0.0,
                    eval_wall_s=0.0,
                    failed=False,
                    diverged=False,
                    ttff=0,
                    m=m_dict,
                    tunables_dict=tun_dict,
                )
            )
    return rows


def run_exp2_cell(
    model_type: str,
    d: int,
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
    save_snapshots: bool = True,
) -> List[Dict[str, Any]]:
    """Run one Experiment 2 cell across all `run_seeds` in a single vmap batch,
    save snapshots at checkpoints, and evaluate all d=2 quadrature or d=64 evaluation-sampler
    and cloud metrics (PLAN_v2.md §5, MATH_BLUEPRINT.md §6.2–6.3, §8).
    """
    model, ds, ref = make_exp2_model_and_ref(model_type, d, dataset_seed=dataset_seed)
    cell_seed = _cell_seed_exp2(model_type, d, N, dataset_seed)
    S_seeds = len(run_seeds)
    target_label = f"{model_type}_d{d}"
    v_d_np = np.asarray(ds["v_d"], dtype=np.float64)

    # Jump probability: 0.2 for Gaussian regression, 0.0 for Logistic regression (MATH_BLUEPRINT.md §6.3, §11)
    p_J = 0.2 if model_type == "gaussian" else 0.0
    init_step_mh = 0.1 if d == 2 else 0.05

    z0_mode = (
        "bank"
        if method in ("WGF", "McLatchie2026", "McLatchie2026-MwG", "McLatchie2026-HMC-MEADS")
        else "prior_mc"
    )
    th_b, lp_b, lz_b, kl_b, init_ev = prepare_seed_batch_inputs_exp2(
        cell_seed, run_seeds, N, model, init_mode="prior", z0_mode=z0_mode, M0=1024
    )

    t0_run = time.perf_counter()
    sampler_label = ""
    ckpt_indices = [ckpt - 1 for ckpt in checkpoints]
    sub_batch_size = 2 if (d * N >= 2048) else S_seeds

    th_ckpts_list = []
    lz_hist_list = []
    lmu_hist_list = []
    ev_hist_list = []
    jp_hist_list = []
    ja_hist_list = []
    jc_hist_list = []
    ms_hist_list = []
    gt100_hist_list = []
    fail_list = []
    div_list = []
    ttff_list = []
    ad_steps_list = []
    meads_eps_list = []
    meads_damp_list = []
    meads_rho_list = []
    meads_diagP_list = []
    clouds_by_ckpt: Dict[int, List[np.ndarray]] = {ckpt: [] for ckpt in checkpoints}

    if method in ("EFP", "EFP-MEADS", "EFP-ULA", "WGF"):
        if method == "EFP":
            kernel_type = "ghmc_mix"
            gain_type = "efp"
            sampler_label = "ghmc_jump" if p_J > 0.0 else "ghmc"
        elif method == "EFP-MEADS":
            kernel_type = "ghmc_meads_mix"
            gain_type = "efp"
            sampler_label = "ghmc_meads_jump" if p_J > 0.0 else "ghmc_meads"
        elif method == "EFP-ULA":
            kernel_type = "ula"
            gain_type = "efp"
            sampler_label = "ula"
        else:
            kernel_type = "ula"
            gain_type = "wgf"
            sampler_label = "ula"

        batched_fn = get_batched_recursion_runner_exp2(
            model, N, T, kernel_type=kernel_type, gain_type=gain_type
        )
        for sb_start in range(0, S_seeds, sub_batch_size):
            sb_end = min(sb_start + sub_batch_size, S_seeds)
            out = batched_fn(
                th_b[sb_start:sb_end],
                lp_b[sb_start:sb_end],
                lz_b[sb_start:sb_end],
                kl_b[sb_start:sb_end],
                jnp.int64(init_ev),
                jnp.float64(gain_a),
                jnp.float64(gain_b),
                jnp.float64(1.0),
                jnp.float64(p_J),
                jnp.float64(ula_h),
                jnp.float64(init_step_mh),
            )
            jax.block_until_ready(out["log_z_final"])
            th_sb = np.asarray(out["theta_hist"])
            th_ckpts_list.append(th_sb[:, ckpt_indices, :, :].copy())
            if method == "WGF":
                for ckpt in checkpoints:
                    for sub_s in range(sb_end - sb_start):
                        clouds_by_ckpt[ckpt].append(
                            np.asarray(pool_post_burnin_cloud(th_sb[sub_s, :ckpt]))
                        )
            lz_hist_list.append(np.asarray(out["log_z_hist"]))
            lmu_hist_list.append(np.asarray(out["log_mu_hist"]))
            ev_hist_list.append(np.asarray(out["evals_hist"]))
            jp_hist_list.append(np.asarray(out["jump_props_hist"]))
            ja_hist_list.append(np.asarray(out["jump_accs_hist"]))
            jc_hist_list.append(np.asarray(out["jump_crosses_hist"]))
            ms_hist_list.append(np.asarray(out["max_streak_hist"]))
            gt100_hist_list.append(np.asarray(out["gt100_steps_hist"]))
            fail_list.append(np.asarray(out["failed"]))
            div_list.append(np.asarray(out["diverged"]))
            ttff_list.append(np.asarray(out["time_to_first_failure"]))
            ad_steps_list.append(np.asarray(out["adapted_steps"]))
            meads_eps_list.append(np.asarray(out["meads_eps"]))
            meads_damp_list.append(np.asarray(out["meads_damping"]))
            meads_rho_list.append(np.asarray(out["meads_rho"]))
            meads_diagP_list.append(np.asarray(out["meads_diag_P"]))
            del out, th_sb

        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)
        th_ckpts = np.concatenate(th_ckpts_list, axis=0)      # (S, C, N, d)
        log_z_hist = np.concatenate(lz_hist_list, axis=0)     # (S, T, n)
        log_mu_hist = np.concatenate(lmu_hist_list, axis=0)   # (S, T, n)
        evals_hist = np.concatenate(ev_hist_list, axis=0)     # (S, T)
        j_props_hist = np.concatenate(jp_hist_list, axis=0)   # (S, T)
        j_accs_hist = np.concatenate(ja_hist_list, axis=0)    # (S, T)
        j_cross_hist = np.concatenate(jc_hist_list, axis=0)   # (S, T)
        max_streak_hist = np.concatenate(ms_hist_list, axis=0)  # (S, T)
        gt100_steps_hist = np.concatenate(gt100_hist_list, axis=0)  # (S, T)
        failed_arr = np.concatenate(fail_list, axis=0)
        diverged_arr = np.concatenate(div_list, axis=0)
        first_fail_arr = np.concatenate(ttff_list, axis=0)
        adapted_steps = np.concatenate(ad_steps_list, axis=0)
        meads_eps_arr = np.concatenate(meads_eps_list, axis=0)
        meads_damp_arr = np.concatenate(meads_damp_list, axis=0)
        meads_rho_arr = np.concatenate(meads_rho_list, axis=0)
        meads_diagP_arr = np.concatenate(meads_diagP_list, axis=0)
    elif method in ("McLatchie2026", "McLatchie2026-MwG", "McLatchie2026-HMC-MEADS"):
        j_props_hist = None
        j_accs_hist = None
        j_cross_hist = None
        alpha_float = N * model.lam / float(model.n)  # N * 8 / 64 = N / 8
        alpha_int = max(1, int(round(alpha_float)))
        if method == "McLatchie2026-MwG":
            sampler_type = "mwg"
            sampler_label = "mwg_counts"
        elif method == "McLatchie2026-HMC-MEADS":
            sampler_type = "hmc_meads"
            sampler_label = "hmc_meads"
        elif model_type == "gaussian" and N in (8, 64):
            sampler_type = "blocked_gibbs"
            sampler_label = "blocked_gibbs"
        else:
            sampler_type = "hmc"
            sampler_label = "hmc"

        batched_mc = get_batched_mc2026_runner_exp2(
            model, N, T, sampler_type=sampler_type, alpha=alpha_int, init_step=init_step_mh
        )
        for sb_start in range(0, S_seeds, sub_batch_size):
            sb_end = min(sb_start + sub_batch_size, S_seeds)
            out = batched_mc(th_b[sb_start:sb_end], kl_b[sb_start:sb_end])
            jax.block_until_ready(out["theta_final"])
            th_sb = np.asarray(out["theta_hist"])
            th_ckpts_list.append(th_sb[:, ckpt_indices, :, :].copy())
            for ckpt in checkpoints:
                for sub_s in range(sb_end - sb_start):
                    clouds_by_ckpt[ckpt].append(
                        np.asarray(pool_post_burnin_cloud(th_sb[sub_s, :ckpt]))
                    )
            lmu_sb = np.asarray(out["log_mu_hist"])
            lmu_hist_list.append(lmu_sb)
            ev_hist_list.append(np.asarray(out["evals_hist"]))
            ms_hist_list.append(np.asarray(out["max_streak_hist"]))
            gt100_hist_list.append(np.asarray(out["gt100_steps_hist"]))
            fail_list.append(np.asarray(out["failed"]))
            div_list.append(np.asarray(out["diverged"]))
            ttff_list.append(np.asarray(out["time_to_first_failure"]))
            if sampler_type in ("hmc", "mwg", "hmc_meads"):
                ad_steps_list.append(np.asarray(out["adapted_steps"]))
                meads_eps_list.append(np.asarray(out["meads_eps"]))
                meads_damp_list.append(np.asarray(out["meads_damping"]))
                meads_rho_list.append(np.asarray(out["meads_rho"]))
                meads_diagP_list.append(np.asarray(out["meads_diag_P"]))
            del out, th_sb

        wall_run = (time.perf_counter() - t0_run) / float(S_seeds)
        th_ckpts = np.concatenate(th_ckpts_list, axis=0)
        log_mu_hist = np.concatenate(lmu_hist_list, axis=0)
        log_z_hist = log_mu_hist
        evals_hist = np.concatenate(ev_hist_list, axis=0)
        max_streak_hist = np.concatenate(ms_hist_list, axis=0)
        gt100_steps_hist = np.concatenate(gt100_hist_list, axis=0)
        failed_arr = np.concatenate(fail_list, axis=0)
        diverged_arr = np.concatenate(div_list, axis=0)
        first_fail_arr = np.concatenate(ttff_list, axis=0)
        adapted_steps = np.concatenate(ad_steps_list, axis=0) if ad_steps_list else None
        meads_eps_arr = np.concatenate(meads_eps_list, axis=0) if meads_eps_list else None
        meads_damp_arr = np.concatenate(meads_damp_list, axis=0) if meads_damp_list else None
        meads_rho_arr = np.concatenate(meads_rho_list, axis=0) if meads_rho_list else None
        meads_diagP_arr = np.concatenate(meads_diagP_list, axis=0) if meads_diagP_list else None
    else:
        raise ValueError(f"Unknown method: {method}")

    rows: List[Dict[str, Any]] = []

    if method in ("EFP", "EFP-MEADS", "EFP-ULA"):
        # Tilt-exporting methods
        if d == 2 and ref is not None:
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
                batch_metrics = exp2_d2_evaluate_tilt_metrics_batched(
                    np.stack(valid_lzs, axis=0), ref, ds
                )
            else:
                batch_metrics = []
            wall_eval_per = (time.perf_counter() - t0_eval) / max(len(valid_lzs), 1)
            metrics_map = {pair: m for pair, m in zip(valid_pairs, batch_metrics)}
        else:
            # d = 64: run Section 2.9 evaluation sampler at each checkpoint
            metrics_map = {}
            t0_eval = time.perf_counter()
            total_eval_calls = 0
            for ckpt in checkpoints:
                idx = ckpt - 1
                lz_ckpt = log_z_hist[:, idx, :]  # (S, n)
                eval_keys = jnp.stack(
                    [
                        jax.random.fold_in(
                            jax.random.PRNGKey(cell_seed + 90000 + r_seed), ckpt
                        )
                        for r_seed in run_seeds
                    ],
                    axis=0,
                )
                ckpt_metrics = exp2_d64_evaluate_frozen_z_batched(
                    lz_ckpt,
                    eval_keys,
                    model,
                    ds,
                    model_type=model_type,
                    p_J=p_J,
                    K_ev=8,
                    B_ev=1000,
                    M_ev=8192,
                    init_step=init_step_mh,
                )
                for s_idx in range(S_seeds):
                    failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                    if not failed_now:
                        metrics_map[(ckpt, s_idx)] = ckpt_metrics[s_idx]
                        total_eval_calls += 1
            wall_eval_per = (time.perf_counter() - t0_eval) / max(total_eval_calls, 1)

        for c_i, ckpt in enumerate(checkpoints):
            idx = ckpt - 1
            for s_idx, r_seed in enumerate(run_seeds):
                failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                ttff = int(first_fail_arr[s_idx]) if failed_now else 0
                bank_proj = th_ckpts[s_idx, c_i] @ v_d_np
                bank_frac_A = float(np.mean(bank_proj < 0.0)) if not failed_now else float("nan")
                if method in ("EFP", "EFP-MEADS") and p_J > 0.0 and j_props_hist is not None and not failed_now:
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

                if not failed_now and (ckpt, s_idx) in metrics_map:
                    m = dict(metrics_map[(ckpt, s_idx)])
                    m["bank_frac_A"] = bank_frac_A
                else:
                    m = {}
                m["jump_accept_rate"] = j_acc_rate
                m["jump_basin_cross_frac"] = j_cross_frac
                m["max_rej_streak"] = max_strk
                m["stall_frac_gt100"] = stall_f

                tunables_dict: Dict[str, Any] = {
                    "model_type": model_type,
                    "d": int(d),
                    "sampler": sampler_label,
                    "kernel": sampler_label,
                    "gain_a": gain_a,
                    "gain_b": gain_b,
                    "p_J": p_J if method in ("EFP", "EFP-MEADS") else 0.0,
                    "ula_h": ula_h if method == "EFP-ULA" else None,
                    "adapted_step": (
                        float(np.mean(adapted_steps[s_idx]))
                        if (method in ("EFP", "EFP-MEADS") and adapted_steps is not None)
                        else None
                    ),
                }
                if method == "EFP-MEADS" and meads_eps_arr is not None:
                    tunables_dict["eps"] = float(meads_eps_arr[s_idx])
                    tunables_dict["damping"] = float(meads_damp_arr[s_idx])
                    tunables_dict["rho"] = float(meads_rho_arr[s_idx])
                    tunables_dict["diag_P"] = np.asarray(meads_diagP_arr[s_idx]).tolist()
                rows.append(
                    _format_exp2_row(
                        model_type=model_type,
                        d=d,
                        target=target_label,
                        variant=variant,
                        method=method,
                        sampler=sampler_label,
                        N=N,
                        dataset_seed=dataset_seed,
                        seed=r_seed,
                        checkpoint=ckpt,
                        full_data_evals=int(evals_hist[s_idx, idx]),
                        wall_clock_s=wall_run * (ckpt / float(T)),
                        eval_wall_s=wall_eval_per,
                        failed=failed_now,
                        diverged=div_now,
                        ttff=ttff,
                        m=m,
                        tunables_dict=tunables_dict,
                    )
                )

            if save_snapshots:
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                snap_path = (
                    SNAPSHOTS_DIR
                    / f"exp2_{target_label}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
                )
                np.savez_compressed(
                    snap_path,
                    run_seeds=np.asarray(run_seeds),
                    theta_bank=th_ckpts[:, c_i],
                    log_z=log_z_hist[:, idx],
                    z=np.exp(log_z_hist[:, idx]),
                    log_mu=log_mu_hist[:, idx],
                    evals=evals_hist[:, idx],
                )
    else:
        # Cloud-exporting methods (WGF, McLatchie2026, McLatchie2026-MwG, McLatchie2026-HMC-MEADS)
        for c_i, ckpt in enumerate(checkpoints):
            idx = ckpt - 1
            t0_eval = time.perf_counter()
            half = ckpt // 2
            log_mu_window = log_mu_hist[:, half:ckpt, :]
            log_z_clouds = logsumexp(log_mu_window, axis=1) - math.log(float(ckpt - half))

            clouds_arr = np.stack(clouds_by_ckpt[ckpt], axis=0)  # (S, M, d)

            if d == 2 and ref is not None:
                batch_metrics = exp2_d2_evaluate_cloud_metrics_batched(
                    clouds_arr, log_z_clouds, ref, ds
                )
                # Also compute exact quadrature gap G_bar(z^cloud) at the final checkpoint for Table 2
                if ckpt == T:
                    tilt_at_cloud_z = exp2_d2_evaluate_tilt_metrics_batched(
                        log_z_clouds, ref, ds
                    )
                    for s_idx in range(S_seeds):
                        batch_metrics[s_idx]["G"] = tilt_at_cloud_z[s_idx]["G"]
                        batch_metrics[s_idx]["G_bar"] = tilt_at_cloud_z[s_idx]["G_bar"]
                        batch_metrics[s_idx]["gap_plugin"] = tilt_at_cloud_z[s_idx]["gap_plugin"]
                        batch_metrics[s_idx]["gap_se"] = 0.0
                        batch_metrics[s_idx]["gap_prod"] = tilt_at_cloud_z[s_idx]["gap_prod"]
            else:
                nlls, mode_fracs_A = exp2_evaluate_cloud_nll_and_mode_batched(
                    clouds_arr, ds, model_type=model_type
                )
                # At the final checkpoint t == T at d = 64, run the Section 2.9 evaluation sampler
                # at the exported cloud coordinate z^cloud for Table 2's estimated gap comparison
                if ckpt == T:
                    eval_keys = jnp.stack(
                        [
                            jax.random.fold_in(
                                jax.random.PRNGKey(cell_seed + 95000 + r_seed), ckpt
                            )
                            for r_seed in run_seeds
                        ],
                        axis=0,
                    )
                    gap_metrics = exp2_d64_evaluate_frozen_z_batched(
                        log_z_clouds,
                        eval_keys,
                        model,
                        ds,
                        model_type=model_type,
                        p_J=p_J,
                        K_ev=8,
                        B_ev=1000,
                        M_ev=8192,
                        init_step=init_step_mh,
                    )
                else:
                    gap_metrics = None

                batch_metrics = []
                for s_idx in range(S_seeds):
                    gm = gap_metrics[s_idx] if gap_metrics is not None else {}
                    batch_metrics.append(
                        {
                            "nll": float(nlls[s_idx]),
                            "bank_frac_A": float(mode_fracs_A[s_idx]),
                            "G": gm.get("G", float("nan")),
                            "G_bar": gm.get("G_bar", float("nan")),
                            "gap_plugin": gm.get("gap_plugin", float("nan")),
                            "gap_se": gm.get("gap_se", float("nan")),
                            "gap_prod": gm.get("gap_prod", float("nan")),
                            "eval_cost": gm.get("eval_cost", 0),
                        }
                    )
            wall_eval_per = (time.perf_counter() - t0_eval) / float(S_seeds)

            for s_idx, r_seed in enumerate(run_seeds):
                failed_now = bool(failed_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                div_now = bool(diverged_arr[s_idx] and first_fail_arr[s_idx] <= ckpt)
                ttff = int(first_fail_arr[s_idx]) if failed_now else 0
                m = dict(batch_metrics[s_idx]) if not failed_now else {}
                m["jump_accept_rate"] = float("nan")
                m["jump_basin_cross_frac"] = float("nan")
                m["max_rej_streak"] = int(max_streak_hist[s_idx, idx])
                m["stall_frac_gt100"] = float(gt100_steps_hist[s_idx, idx]) / float(max(ckpt * N, 1))

                tunables_dict = {
                    "model_type": model_type,
                    "d": int(d),
                    "sampler": sampler_label,
                    "kernel": sampler_label,
                    "ula_h": ula_h if method == "WGF" else None,
                    "alpha": float(N * model.lam / float(model.n)) if "McLatchie" in method else None,
                    "adapted_step": (
                        float(np.mean(adapted_steps[s_idx]))
                        if (adapted_steps is not None)
                        else None
                    ),
                }
                if method == "McLatchie2026-HMC-MEADS" and meads_eps_arr is not None:
                    tunables_dict["eps"] = float(meads_eps_arr[s_idx])
                    tunables_dict["damping"] = float(meads_damp_arr[s_idx])
                    tunables_dict["rho"] = float(meads_rho_arr[s_idx])
                    tunables_dict["diag_P"] = np.asarray(meads_diagP_arr[s_idx]).tolist()
                rows.append(
                    _format_exp2_row(
                        model_type=model_type,
                        d=d,
                        target=target_label,
                        variant=variant,
                        method=method,
                        sampler=sampler_label,
                        N=N,
                        dataset_seed=dataset_seed,
                        seed=r_seed,
                        checkpoint=ckpt,
                        full_data_evals=int(evals_hist[s_idx, idx]),
                        wall_clock_s=wall_run * (ckpt / float(T)),
                        eval_wall_s=wall_eval_per,
                        failed=failed_now,
                        diverged=div_now,
                        ttff=ttff,
                        m=m,
                        tunables_dict=tunables_dict,
                    )
                )

            if save_snapshots:
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                snap_path = (
                    SNAPSHOTS_DIR
                    / f"exp2_{target_label}_{method}_{variant}_N{N}_dseed{dataset_seed}_t{ckpt}.npz"
                )
                np.savez_compressed(
                    snap_path,
                    run_seeds=np.asarray(run_seeds),
                    theta_bank=th_ckpts[:, c_i],
                    cloud_thinned=clouds_arr,
                    log_z=log_z_clouds,
                    z=np.exp(log_z_clouds),
                    evals=evals_hist[:, idx],
                )

    return rows


def _format_exp2_row(
    model_type: str,
    d: int,
    target: str,
    variant: str,
    method: str,
    sampler: str,
    N: int,
    dataset_seed: int,
    seed: int,
    checkpoint: int,
    full_data_evals: int,
    wall_clock_s: float,
    eval_wall_s: float,
    failed: bool,
    diverged: bool,
    ttff: int,
    m: Dict[str, Any],
    tunables_dict: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "experiment": "exp2",
        "model_type": model_type,
        "d": int(d),
        "target": target,
        "variant": variant,
        "method": method,
        "sampler": sampler,
        "kernel": sampler,
        "N": int(N),
        "dataset_seed": int(dataset_seed),
        "seed": int(seed),
        "checkpoint": int(checkpoint),
        "iters": int(checkpoint),
        "evals": int(full_data_evals),
        "full_data_evals": int(full_data_evals),
        "eval_cost": int(m.get("eval_cost", 0)),
        "wall_s_run": float(wall_clock_s),
        "wall_s_eval": float(eval_wall_s),
        "wall_clock_s": float(wall_clock_s),
        "eval_wall_s": float(eval_wall_s),
        "V": float(m.get("V", float("nan"))),
        "w1": float(m.get("w1", float("nan"))),
        "ks": float(m.get("ks", float("nan"))),
        "w1_u1": float(m.get("w1_u1", float("nan"))),
        "ks_u1": float(m.get("ks_u1", float("nan"))),
        "w1_u2": float(m.get("w1_u2", float("nan"))),
        "ks_u2": float(m.get("ks_u2", float("nan"))),
        "nll": float(m.get("nll", float("nan"))),
        "nll_ref": float(m.get("nll_ref", float("nan"))),
        "nll_diff": float(m.get("nll_diff", float("nan"))),
        "mode_weight_err": float(m.get("mode_weight_err", float("nan"))),
        "tilt_mass_A": float(m.get("tilt_mass_A", float("nan"))),
        "bank_frac_A": float(m.get("bank_frac_A", float("nan"))),
        "jump_accept_rate": float(m.get("jump_accept_rate", float("nan"))),
        "jump_basin_cross_frac": float(m.get("jump_basin_cross_frac", float("nan"))),
        "max_rej_streak": int(m.get("max_rej_streak", 0)),
        "stall_frac_gt100": float(m.get("stall_frac_gt100", 0.0)),
        "kl_fwd": float(m.get("kl_fwd", float("nan"))),
        "kl_rev": float(m.get("kl_rev", float("nan"))),
        "J_gap": float(m.get("J_gap", float("nan"))),
        "S": float(m.get("S", float("nan"))),
        "G": float(m.get("G", float("nan"))),
        "G_bar": float(m.get("G_bar", float("nan"))),
        "gap_plugin": float(m.get("gap_plugin", float("nan"))),
        "gap_se": float(m.get("gap_se", float("nan"))),
        "gap_prod": float(m.get("gap_prod", float("nan"))),
        "failed": bool(failed),
        "diverged": bool(diverged),
        "time_to_first_failure": int(ttff),
        "tunables": json.dumps(tunables_dict, sort_keys=True),
    }


EXP2_CSV_COLUMNS = [
    "experiment",
    "model_type",
    "d",
    "target",
    "variant",
    "method",
    "sampler",
    "kernel",
    "N",
    "dataset_seed",
    "seed",
    "checkpoint",
    "iters",
    "evals",
    "full_data_evals",
    "eval_cost",
    "wall_s_run",
    "wall_s_eval",
    "wall_clock_s",
    "eval_wall_s",
    "V",
    "w1",
    "ks",
    "w1_u1",
    "ks_u1",
    "w1_u2",
    "ks_u2",
    "nll",
    "nll_ref",
    "nll_diff",
    "mode_weight_err",
    "tilt_mass_A",
    "bank_frac_A",
    "jump_accept_rate",
    "jump_basin_cross_frac",
    "max_rej_streak",
    "stall_frac_gt100",
    "kl_fwd",
    "kl_rev",
    "J_gap",
    "S",
    "G",
    "G_bar",
    "gap_plugin",
    "gap_se",
    "gap_prod",
    "failed",
    "diverged",
    "time_to_first_failure",
    "tunables",
]


def save_exp2_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXP2_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in EXP2_CSV_COLUMNS})
