"""Single-seed 1D bimodal Gaussian ablation study (Experiment 1 `separated` target).

Compares five methods across N in {1, 4, 8, 64} on `dataset_seed = 0`, `run_seed = 10`,
horizon T = 20,000 outer iterations:
  1. EFP (persistent): MALA + defensive jump (p_J = 0.2), K_in = 1, alpha_t = 2/(t + 20).
     Exports tilt Q_{z_T}.
  2. Nitanda (Alg. 2, restarted): Prior reset every outer step, MALA + defensive jump
     (p_J = 0.2), K_in = 10 inner steps, fixed alpha = 0.01 (Nitanda et al. 2023 Alg. 2).
     Exports terminal particle bank (N atoms at step T); also evaluates running-z tilt Q_{z_T}.
  3. WGF (ULA): Interacting ULA (alpha = 1) with tuned step h.
     Exports pooled trailing-half cloud; also evaluates pooled-z tilt Q_{z_T}.
  4. WGF (MALA+jump): Memoryless WGF (alpha = 1, z_t = mu_hat(theta_t)) using EFP's
     MALA + defensive jump kernel (p_J = 0.2).
     Exports pooled trailing-half cloud; also evaluates pooled-z tilt Q_{z_T}.
  5. McLatchie (2026): Analytic tempered posterior q_{n,1} at N = 1, joint HMC on Theta^4
     at N = 4, exact blocked Gibbs at N in {8, 64}.
     Exports pooled trailing-half cloud (analytic q_{n,1} at N = 1); also evaluates
     pooled-z tilt Q_{z_T}.

Outputs:
  - results/exp1_ablation_single_seed/ablation_summary.csv
  - results/exp1_ablation_single_seed/ablation_summary.json
  - results/exp1_ablation_single_seed/ablation_data.npz
  - figures/exp1_ablation/fig_ablation_posteriors.{pdf,png}
  - figures/exp1_ablation/fig_ablation_predictives.{pdf,png}
  - figures/exp1_ablation/fig_ablation_Qz_posteriors.{pdf,png}
  - figures/exp1_ablation/fig_ablation_Qz_predictives.{pdf,png}
  - figures/exp1_ablation/fig_ablation_dual_certificate.{pdf,png}
  - figures/exp1_ablation/fig_ablation_dual_certificate_by_method.{pdf,png}
  - figures/exp1_ablation/fig_ablation_N1_showcase.{pdf,png}
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

from pro_efp.core import bank_log_mu_hat, recursion_update_log_z
from pro_efp.exp1 import (
    get_batched_mc2026_runner,
    get_batched_recursion_runner,
    make_exp1_model_and_ref,
    prepare_seed_batch_inputs,
)
from pro_efp.kernels import efp_mala_mixture_step_single, init_dual_averaging
from pro_efp.metrics import (
    bregman_div_from_log_np,
    exp1_evaluate_cloud_metrics_batched,
    exp1_evaluate_tilt_metrics,
)
from pro_efp.reference import exp1_tilt_quantities_from_log_z

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results" / "exp1_ablation_single_seed"
FIGURES_DIR = ROOT_DIR / "figures" / "exp1_ablation"

TARGET = "separated"
DATASET_SEED = 0
RUN_SEED = 10
N_GRID = (1, 4, 8, 64)
T_OUTER = 20_000
EFP_GAIN_A = 2.0
EFP_GAIN_B = 20.0
EFP_P_J = 0.2
NITANDA_K_IN = 10
NITANDA_ALPHA = 0.01
NITANDA_WARMUP_OUTER = 100  # 100 * 10 = 1,000 inner MCMC steps (matches EFP's 1,000-step warmup)

# Dense log-spaced outer-iteration checkpoints for smooth dual-certificate curves
TRAJ_CKPTS = np.unique(
    np.concatenate(
        [
            np.round(np.geomspace(20, T_OUTER, 75)).astype(np.int64),
            np.array([20, 50, 100, 200, 500, 1000, 1250, 2500, 5000, 10000, 20000], dtype=np.int64),
        ]
    )
)

METHOD_ORDER = (
    "EFP",
    "Nitanda",
    "WGF_ULA",
    "WGF_MALA_jump",
    "McLatchie2026",
)

METHOD_META: Dict[str, Dict[str, Any]] = {
    "EFP": {
        "short": "EFP (persistent)",
        "desc": r"EFP (persistent, MALA+jump, $K_{\mathrm{in}}=1$, $\alpha_t=\frac{2}{t+20}$)",
        "export_desc": r"Exported tilt $Q_{z_T}$",
        "color": "#1f77b4",
        "ls": "-",
        "marker": "o",
    },
    "Nitanda": {
        "short": "Nitanda (Alg. 2)",
        "desc": r"Nitanda Alg. 2 (prior reset, MALA+jump, $K_{\mathrm{in}}=10$, $\alpha=0.01$)",
        "export_desc": r"Terminal bank $\hat{\mu}_T$ ($N$ atoms)",
        "color": "#9467bd",
        "ls": "--",
        "marker": "s",
    },
    "WGF_ULA": {
        "short": "WGF (ULA)",
        "desc": r"WGF (ULA, $\alpha=1$, tuned $h$)",
        "export_desc": r"Pooled cloud $(T/2, T]$",
        "color": "#ff7f0e",
        "ls": "-.",
        "marker": "^",
    },
    "WGF_MALA_jump": {
        "short": r"WGF (MALA+jump, $\alpha=1$)",
        "desc": r"WGF + EFP kernel (memoryless $\alpha=1$, MALA+jump, $K_{\mathrm{in}}=1$)",
        "export_desc": r"Pooled cloud $(T/2, T]$",
        "color": "#2ca02c",
        "ls": ":",
        "marker": "v",
    },
    "McLatchie2026": {
        "short": "McLatchie (2026)",
        "desc": r"McLatchie 2026 ($q_{n,1}$ / HMC / Blocked Gibbs)",
        "export_desc": r"Pooled marginal $(T/2, T]$",
        "color": "#d62728",
        "ls": "-",
        "marker": "d",
    },
}

TRUE_P0_COLOR = "#d95f02"
QSTAR_COLOR = "#111111"


# ---------------------------------------------------------------------------
# Helpers: densities & fast trajectory dual-certificate evaluation
# ---------------------------------------------------------------------------


def _normal_pdf(x: np.ndarray, mean: np.ndarray | float, std: np.ndarray | float) -> np.ndarray:
    z = (x - mean) / std
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * std)


def _mixture_pdf(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    x_col = np.asarray(x, dtype=np.float64)[:, None]
    return np.sum(
        np.asarray(weights, dtype=np.float64)[None, :]
        * _normal_pdf(
            x_col,
            np.asarray(means, dtype=np.float64)[None, :],
            np.asarray(stds, dtype=np.float64)[None, :],
        ),
        axis=1,
    )


def eval_fast_cert_trajectory(
    log_z_seq: np.ndarray,
    ref: Dict[str, Any],
    pre: Dict[str, np.ndarray],
    lam: float,
) -> Dict[str, np.ndarray]:
    """Compute exact (V, G, G_bar, S, kl_fwd, kl_rev, J_gap, tilt_mass_A) over a sequence
    of log_z vectors of shape (K, n) on the 1D Simpson reference grid.
    """
    K = log_z_seq.shape[0]
    n = log_z_seq.shape[1]
    log_z_star = ref["log_z_star"]
    log_q_star = ref["log_q_star"]
    wq_star = np.exp(pre["log_w"] + log_q_star)
    w_A = ref["w_A"]
    J_star = float(ref["J_star"])

    V = np.empty(K, dtype=np.float64)
    G = np.empty(K, dtype=np.float64)
    G_bar = np.empty(K, dtype=np.float64)
    S = np.empty(K, dtype=np.float64)
    kl_fwd = np.empty(K, dtype=np.float64)
    kl_rev = np.empty(K, dtype=np.float64)
    J_gap = np.empty(K, dtype=np.float64)
    tilt_mass_A = np.empty(K, dtype=np.float64)

    for k in range(K):
        lz = log_z_seq[k]
        if not np.all(np.isfinite(lz)):
            V[k] = G[k] = G_bar[k] = S[k] = kl_fwd[k] = kl_rev[k] = J_gap[k] = tilt_mass_A[k] = np.nan
            continue
        V[k] = bregman_div_from_log_np(lz, log_z_star)
        tr = exp1_tilt_quantities_from_log_z(lz, pre, lam, compute_cov=False)
        q_z = tr["q"]
        log_q_z = tr["log_q"]
        wq_z = tr["wq"]
        log_mu_z = tr["log_mu"]
        mu_z = tr["mu"]
        A_eta_z = float(tr["A_eta"])

        tilt_mass_A[k] = float(np.sum(w_A * q_z))
        kf = float(np.sum(wq_z * (log_q_z - log_q_star)))
        kr = float(np.sum(wq_star * (log_q_star - log_q_z)))
        eta_z = (lam / float(n)) * np.exp(-lz)
        kl_pi = float(np.dot(eta_z, mu_z) - A_eta_z)
        J_z = float(lam * (-np.mean(log_mu_z)) + kl_pi)
        jg = J_z - J_star

        gb = bregman_div_from_log_np(log_mu_z, lz)
        kl_fwd[k] = kf
        kl_rev[k] = kr
        J_gap[k] = jg
        S[k] = max(kf, kr, jg)
        G_bar[k] = gb
        G[k] = lam * gb

    return {
        "V": V,
        "G": G,
        "G_bar": G_bar,
        "S": S,
        "kl_fwd": kl_fwd,
        "kl_rev": kl_rev,
        "J_gap": J_gap,
        "tilt_mass_A": tilt_mass_A,
    }


def compute_pooled_log_z_at_ckpts(log_mu_hist: np.ndarray, ckpts: np.ndarray) -> np.ndarray:
    """Compute trailing-half pooled log_z_t = log(mean_{s in (t//2, t]} exp(log_mu_s))
    at each 1-based checkpoint t in `ckpts`.
    """
    out = np.empty((len(ckpts), log_mu_hist.shape[1]), dtype=np.float64)
    for i, t in enumerate(ckpts):
        half = int(t) // 2
        n_win = int(t) - half
        out[i] = logsumexp(log_mu_hist[half : int(t)], axis=0) - math.log(float(n_win))
    return out


# ---------------------------------------------------------------------------
# Nitanda et al. (2023) Algorithm 2 runner (prior reset + K_in = 10 inner steps)
# ---------------------------------------------------------------------------


def run_nitanda_alg2_single(
    model,
    N: int,
    T: int,
    log_z_0: jnp.ndarray,
    k_loop: jax.Array,
    K_in: int = NITANDA_K_IN,
    alpha_const: float = NITANDA_ALPHA,
    p_J: float = EFP_P_J,
    warmup_outer: int = NITANDA_WARMUP_OUTER,
    init_step: float = 0.1,
) -> Dict[str, Any]:
    """Nitanda et al. (2023) Algorithm 2 adapted to PrO log-score with EFP's MALA+jump kernel:
      - At every outer iteration t = 0, ..., T-1:
          1. Reset all N particles freshly from the prior Pi = N(0, 3^2).
          2. Run K_in = 10 steps of MALA + defensive jump (p_J = 0.2) targeting Q_{z_t}.
          3. Update log z_{t+1} = log((1 - alpha) z_t + alpha mu_hat(theta_{t+1})).
      - Dual averaging adapts the per-particle MALA step size during t < warmup_outer
        (warmup_outer * K_in = 1,000 inner steps, matching EFP) and freezes thereafter.
    """

    @jax.jit
    def _run(lz0, key_root):
        da_0 = jax.vmap(init_dual_averaging)(jnp.full((N,), init_step, dtype=jnp.float64))

        def outer_step(carry, t):
            log_z, da_state, cum_evals, cum_jp, cum_ja, cum_jc = carry
            step_key = jax.random.fold_in(key_root, t)
            k_reset, k_inner_root = jax.random.split(step_key)

            # Reset particles from prior Pi every outer step
            th_init = model.sample_prior(k_reset, N)
            lp_init = jax.vmap(model.log_phi)(th_init)
            is_warmup = t < warmup_outer

            def inner_step(in_carry, k_idx):
                th, lp, da, ev_acc, jp_acc, ja_acc, jc_acc = in_carry
                ik = jax.random.fold_in(k_inner_root, k_idx)
                p_keys = jax.random.split(ik, N)
                th_n, lp_n, da_n, ev_vec = jax.vmap(
                    lambda k, th_j, lp_j, da_j: efp_mala_mixture_step_single(
                        k, th_j, lp_j, log_z, da_j, is_warmup, p_J, model
                    )
                )(p_keys, th, lp, da)
                is_jump = ev_vec == jnp.int64(1)
                j_acc = is_jump & jnp.any(th_n != th, axis=-1)
                j_cross = j_acc & (model.in_mode_A(th_n) != model.in_mode_A(th))
                return (
                    th_n,
                    lp_n,
                    da_n,
                    ev_acc + jnp.sum(ev_vec),
                    jp_acc + jnp.sum(is_jump.astype(jnp.int64)),
                    ja_acc + jnp.sum(j_acc.astype(jnp.int64)),
                    jc_acc + jnp.sum(j_cross.astype(jnp.int64)),
                ), None

            (th_end, lp_end, da_end, step_ev, step_jp, step_ja, step_jc), _ = jax.lax.scan(
                inner_step,
                (
                    th_init,
                    lp_init,
                    da_state,
                    jnp.int64(N),  # initial log_phi eval on reset bank
                    jnp.int64(0),
                    jnp.int64(0),
                    jnp.int64(0),
                ),
                jnp.arange(K_in, dtype=jnp.int64),
            )
            log_mu_hat = bank_log_mu_hat(lp_end)
            log_z_next = recursion_update_log_z(log_z, log_mu_hat, alpha_const)
            return (
                log_z_next,
                da_end,
                cum_evals + step_ev,
                cum_jp + step_jp,
                cum_ja + step_ja,
                cum_jc + step_jc,
            ), (th_end, log_z_next, log_mu_hat)

        (lz_fin, da_fin, ev_fin, jp_fin, ja_fin, jc_fin), (th_hist, lz_hist, lmu_hist) = jax.lax.scan(
            outer_step,
            (lz0, da_0, jnp.int64(1024), jnp.int64(0), jnp.int64(0), jnp.int64(0)),
            jnp.arange(T, dtype=jnp.int64),
        )
        return {
            "theta_hist": th_hist,
            "log_z_hist": lz_hist,
            "log_mu_hist": lmu_hist,
            "log_z_final": lz_fin,
            "adapted_steps": jnp.exp(da_fin.log_step_bar),
            "evals_final": ev_fin,
            "jump_props_final": jp_fin,
            "jump_accs_final": ja_fin,
            "jump_crosses_final": jc_fin,
        }

    t0 = time.perf_counter()
    out = _run(log_z_0, k_loop)
    jax.block_until_ready(out["log_z_final"])
    wall_s = time.perf_counter() - t0
    return {
        "theta_hist": np.asarray(out["theta_hist"]),  # (T, N, 1)
        "log_z_hist": np.asarray(out["log_z_hist"]),  # (T, n)
        "log_mu_hist": np.asarray(out["log_mu_hist"]),  # (T, n)
        "adapted_step_mean": float(np.mean(np.asarray(out["adapted_steps"]))),
        "evals_final": int(out["evals_final"]),
        "jump_accept_rate": float(out["jump_accs_final"]) / max(float(out["jump_props_final"]), 1.0),
        "jump_basin_cross_frac": float(out["jump_crosses_final"]) / max(float(out["jump_accs_final"]), 1.0),
        "wall_s": wall_s,
    }


# ---------------------------------------------------------------------------
# Run all 5 methods across N in {1, 4, 8, 64} on single seed (run_seed = 10)
# ---------------------------------------------------------------------------


def run_ablation() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model, ds, ref, pre = make_exp1_model_and_ref(TARGET, dataset_seed=DATASET_SEED)
    lam = float(ds["lam"])
    s0 = float(ds["s0"])
    x_obs = np.asarray(ds["x"], dtype=np.float64)

    # Load tuned ULA step sizes from Exp. 1 tuning file
    with open(ROOT_DIR / "results" / "exp1_tuning_h.json") as f:
        h_tuning = json.load(f)

    theta_grid = np.asarray(pre["grid"], dtype=np.float64)
    w_grid = np.asarray(pre["w"], dtype=np.float64)
    y_grid = np.linspace(-4.5, 4.5, 801, dtype=np.float64)
    phi_y_theta = _normal_pdf(y_grid[:, None], theta_grid[None, :], s0)  # (My, G)

    # Exact truth quantities
    q_star = np.asarray(ref["q_star"], dtype=np.float64)
    wq_star = w_grid * q_star
    wq_star = wq_star / np.sum(wq_star)
    pred_star = phi_y_theta @ wq_star
    p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

    # Store everything needed for instant replotting
    store: Dict[str, Any] = {
        "theta_grid": theta_grid,
        "w_grid": w_grid,
        "y_grid": y_grid,
        "x_obs": x_obs,
        "s0": s0,
        "lam": lam,
        "q_star": q_star,
        "pred_star": pred_star,
        "p0_y": p0_y,
        "w_star_A": float(ref["w_star_A"]),
        "nll_star": float(ref["nll_star"]),
        "traj_ckpts": TRAJ_CKPTS,
        "N_grid": np.asarray(N_GRID, dtype=np.int64),
        "runs": {},
    }

    summary_rows: List[Dict[str, Any]] = []
    ckpt_idx = TRAJ_CKPTS - 1

    for N in N_GRID:
        print(f"\n================ N = {N} ================")
        cell_seed = 100 + N
        h_ula = float(h_tuning[f"{TARGET}_dseed{DATASET_SEED}_N{N}_prior"]["selected_h"])

        # Shared initial bank across all methods (exact Exp. 1 key schedule)
        th_b_efp, lp_b_efp, lz_b_efp, kl_b_efp, init_ev_efp = prepare_seed_batch_inputs(
            cell_seed, [RUN_SEED], N, model, init_mode="prior", z0_mode="prior_mc"
        )
        th_b_bank, lp_b_bank, lz_b_bank, kl_b_bank, init_ev_bank = prepare_seed_batch_inputs(
            cell_seed, [RUN_SEED], N, model, init_mode="prior", z0_mode="bank"
        )

        # ---- 1. EFP (persistent, MALA+jump, K_in=1, alpha_t = 2/(t+20)) ----
        t0 = time.perf_counter()
        fn_efp = get_batched_recursion_runner(model, N, T_OUTER, kernel_type="mala_mix", gain_type="efp")
        out_efp = fn_efp(
            th_b_efp,
            lp_b_efp,
            lz_b_efp,
            kl_b_efp,
            jnp.int64(init_ev_efp),
            jnp.float64(EFP_GAIN_A),
            jnp.float64(EFP_GAIN_B),
            jnp.float64(1.0),
            jnp.float64(EFP_P_J),
            jnp.float64(0.01),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out_efp["log_z_final"])
        wall_efp = time.perf_counter() - t0
        lz_hist_efp = np.asarray(out_efp["log_z_hist"][0])
        th_hist_efp = np.asarray(out_efp["theta_hist"][0, :, :, 0])
        lz_T_efp = lz_hist_efp[-1]
        m_tilt_efp = exp1_evaluate_tilt_metrics(lz_T_efp, ref, ds, pre=pre)
        traj_efp = eval_fast_cert_trajectory(lz_hist_efp[ckpt_idx], ref, pre, lam)
        tr_efp = exp1_tilt_quantities_from_log_z(lz_T_efp, pre, lam, compute_cov=False)
        q_z_efp = tr_efp["q"]
        pred_qz_efp = phi_y_theta @ (tr_efp["wq"] / np.sum(tr_efp["wq"]))
        store["runs"][("EFP", N)] = {
            "export_kind": "tilt",
            "log_z_T": lz_T_efp,
            "q_z": q_z_efp,
            "pred_qz": pred_qz_efp,
            "export_q": q_z_efp,
            "export_pred": pred_qz_efp,
            "terminal_bank": th_hist_efp[-1],
            "traj": traj_efp,
            "metrics_export": m_tilt_efp,
            "metrics_qz": m_tilt_efp,
            "evals": int(out_efp["evals_final"][0]),
            "wall_s": wall_efp,
        }
        summary_rows.append(
            _make_summary_row(
                "EFP", N, "tilt", m_tilt_efp, m_tilt_efp, int(out_efp["evals_final"][0]), wall_efp,
                note=f"eps={float(np.mean(out_efp['adapted_steps'][0])):.4f}",
            )
        )
        print(
            f"  [EFP          ] V={m_tilt_efp['V']:.3e} G={m_tilt_efp['G']:.3e} "
            f"W1={m_tilt_efp['w1']:.4f} wA={m_tilt_efp['tilt_mass_A']:.4f} NLL={m_tilt_efp['nll']:.4f}"
        )

        # ---- 2. Nitanda (Alg. 2: prior reset, MALA+jump, K_in=10, fixed alpha=0.01) ----
        out_nit = run_nitanda_alg2_single(
            model=model,
            N=N,
            T=T_OUTER,
            log_z_0=lz_b_efp[0],
            k_loop=kl_b_efp[0],
            K_in=NITANDA_K_IN,
            alpha_const=NITANDA_ALPHA,
            p_J=EFP_P_J,
            warmup_outer=NITANDA_WARMUP_OUTER,
        )
        lz_hist_nit = out_nit["log_z_hist"]
        lmu_hist_nit = out_nit["log_mu_hist"]
        th_hist_nit = out_nit["theta_hist"][:, :, 0]  # (T, N)
        term_bank_nit = th_hist_nit[-1]  # (N,)
        lz_T_nit = lz_hist_nit[-1]
        m_term_nit = exp1_evaluate_cloud_metrics_batched(
            term_bank_nit[None, :], lmu_hist_nit[-1][None, :], ref, ds
        )[0]
        m_qz_nit = exp1_evaluate_tilt_metrics(lz_T_nit, ref, ds, pre=pre)
        traj_nit = eval_fast_cert_trajectory(lz_hist_nit[ckpt_idx], ref, pre, lam)
        tr_nit = exp1_tilt_quantities_from_log_z(lz_T_nit, pre, lam, compute_cov=False)
        q_z_nit = tr_nit["q"]
        pred_qz_nit = phi_y_theta @ (tr_nit["wq"] / np.sum(tr_nit["wq"]))
        pred_term_nit = np.mean(_normal_pdf(y_grid[:, None], term_bank_nit[None, :], s0), axis=1)
        store["runs"][("Nitanda", N)] = {
            "export_kind": "terminal_bank",
            "log_z_T": lz_T_nit,
            "q_z": q_z_nit,
            "pred_qz": pred_qz_nit,
            "export_particles": term_bank_nit,
            "export_pred": pred_term_nit,
            "terminal_bank": term_bank_nit,
            "traj": traj_nit,
            "metrics_export": m_term_nit,
            "metrics_qz": m_qz_nit,
            "evals": out_nit["evals_final"],
            "wall_s": out_nit["wall_s"],
        }
        summary_rows.append(
            _make_summary_row(
                "Nitanda", N, "terminal_bank", m_term_nit, m_qz_nit, out_nit["evals_final"], out_nit["wall_s"],
                note=f"alpha={NITANDA_ALPHA}, K_in={NITANDA_K_IN}, h={out_nit['adapted_step_mean']:.4f}",
            )
        )
        print(
            f"  [Nitanda Alg2 ] term_bank: W1={m_term_nit['w1']:.4f} wA={m_term_nit['bank_frac_A']:.4f} NLL={m_term_nit['nll']:.4f} | "
            f"Q_z: V={m_qz_nit['V']:.3e} G={m_qz_nit['G']:.3e} W1={m_qz_nit['w1']:.4f} wA={m_qz_nit['tilt_mass_A']:.4f} NLL={m_qz_nit['nll']:.4f}"
        )

        # ---- 3. WGF (ULA, alpha=1, tuned h) ----
        t0 = time.perf_counter()
        fn_wgf = get_batched_recursion_runner(model, N, T_OUTER, kernel_type="ula", gain_type="wgf")
        out_wgf = fn_wgf(
            th_b_bank,
            lp_b_bank,
            lz_b_bank,
            kl_b_bank,
            jnp.int64(init_ev_bank),
            jnp.float64(EFP_GAIN_A),
            jnp.float64(EFP_GAIN_B),
            jnp.float64(1.0),
            jnp.float64(0.0),
            jnp.float64(h_ula),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out_wgf["theta_final"])
        wall_wgf = time.perf_counter() - t0
        th_hist_wgf = np.asarray(out_wgf["theta_hist"][0, :, :, 0])
        lmu_hist_wgf = np.asarray(out_wgf["log_mu_hist"][0])
        pooled_wgf = th_hist_wgf[T_OUTER // 2 :].reshape(-1)
        lz_ckpts_wgf = compute_pooled_log_z_at_ckpts(lmu_hist_wgf, TRAJ_CKPTS)
        lz_T_wgf = lz_ckpts_wgf[-1]
        m_cloud_wgf = exp1_evaluate_cloud_metrics_batched(pooled_wgf[None, :], lz_T_wgf[None, :], ref, ds)[0]
        m_qz_wgf = exp1_evaluate_tilt_metrics(lz_T_wgf, ref, ds, pre=pre)
        traj_wgf = eval_fast_cert_trajectory(lz_ckpts_wgf, ref, pre, lam)
        tr_wgf = exp1_tilt_quantities_from_log_z(lz_T_wgf, pre, lam, compute_cov=False)
        q_z_wgf = tr_wgf["q"]
        pred_qz_wgf = phi_y_theta @ (tr_wgf["wq"] / np.sum(tr_wgf["wq"]))
        thin_wgf = pooled_wgf[:: max(1, len(pooled_wgf) // 4096)]
        pred_cloud_wgf = np.mean(_normal_pdf(y_grid[:, None], thin_wgf[None, :], s0), axis=1)
        store["runs"][("WGF_ULA", N)] = {
            "export_kind": "pooled_cloud",
            "log_z_T": lz_T_wgf,
            "q_z": q_z_wgf,
            "pred_qz": pred_qz_wgf,
            "export_particles": pooled_wgf[:: max(1, len(pooled_wgf) // 16384)],
            "export_pred": pred_cloud_wgf,
            "terminal_bank": th_hist_wgf[-1],
            "traj": traj_wgf,
            "metrics_export": m_cloud_wgf,
            "metrics_qz": m_qz_wgf,
            "evals": int(out_wgf["evals_final"][0]),
            "wall_s": wall_wgf,
        }
        summary_rows.append(
            _make_summary_row(
                "WGF_ULA", N, "pooled_cloud", m_cloud_wgf, m_qz_wgf, int(out_wgf["evals_final"][0]), wall_wgf,
                note=f"h={h_ula:.6g}",
            )
        )
        print(
            f"  [WGF (ULA)    ] cloud: W1={m_cloud_wgf['w1']:.4f} wA={m_cloud_wgf['bank_frac_A']:.4f} NLL={m_cloud_wgf['nll']:.4f} | "
            f"Q_z: V={m_qz_wgf['V']:.3e} G={m_qz_wgf['G']:.3e} W1={m_qz_wgf['w1']:.4f} wA={m_qz_wgf['tilt_mass_A']:.4f} NLL={m_qz_wgf['nll']:.4f}"
        )

        # ---- 4. WGF with EFP's kernel (memoryless alpha=1, MALA+jump, p_J=0.2) ----
        t0 = time.perf_counter()
        fn_wgf_mj = get_batched_recursion_runner(model, N, T_OUTER, kernel_type="mala_mix", gain_type="wgf")
        out_wgf_mj = fn_wgf_mj(
            th_b_bank,
            lp_b_bank,
            lz_b_bank,
            kl_b_bank,
            jnp.int64(init_ev_bank),
            jnp.float64(EFP_GAIN_A),
            jnp.float64(EFP_GAIN_B),
            jnp.float64(1.0),
            jnp.float64(EFP_P_J),
            jnp.float64(0.01),
            jnp.float64(0.1),
        )
        jax.block_until_ready(out_wgf_mj["theta_final"])
        wall_wgf_mj = time.perf_counter() - t0
        th_hist_mj = np.asarray(out_wgf_mj["theta_hist"][0, :, :, 0])
        lmu_hist_mj = np.asarray(out_wgf_mj["log_mu_hist"][0])
        pooled_mj = th_hist_mj[T_OUTER // 2 :].reshape(-1)
        lz_ckpts_mj = compute_pooled_log_z_at_ckpts(lmu_hist_mj, TRAJ_CKPTS)
        lz_T_mj = lz_ckpts_mj[-1]
        m_cloud_mj = exp1_evaluate_cloud_metrics_batched(pooled_mj[None, :], lz_T_mj[None, :], ref, ds)[0]
        m_qz_mj = exp1_evaluate_tilt_metrics(lz_T_mj, ref, ds, pre=pre)
        traj_mj = eval_fast_cert_trajectory(lz_ckpts_mj, ref, pre, lam)
        tr_mj = exp1_tilt_quantities_from_log_z(lz_T_mj, pre, lam, compute_cov=False)
        q_z_mj = tr_mj["q"]
        pred_qz_mj = phi_y_theta @ (tr_mj["wq"] / np.sum(tr_mj["wq"]))
        thin_mj = pooled_mj[:: max(1, len(pooled_mj) // 4096)]
        pred_cloud_mj = np.mean(_normal_pdf(y_grid[:, None], thin_mj[None, :], s0), axis=1)
        store["runs"][("WGF_MALA_jump", N)] = {
            "export_kind": "pooled_cloud",
            "log_z_T": lz_T_mj,
            "q_z": q_z_mj,
            "pred_qz": pred_qz_mj,
            "export_particles": pooled_mj[:: max(1, len(pooled_mj) // 16384)],
            "export_pred": pred_cloud_mj,
            "terminal_bank": th_hist_mj[-1],
            "traj": traj_mj,
            "metrics_export": m_cloud_mj,
            "metrics_qz": m_qz_mj,
            "evals": int(out_wgf_mj["evals_final"][0]),
            "wall_s": wall_wgf_mj,
        }
        summary_rows.append(
            _make_summary_row(
                "WGF_MALA_jump", N, "pooled_cloud", m_cloud_mj, m_qz_mj, int(out_wgf_mj["evals_final"][0]), wall_wgf_mj,
                note=f"alpha=1, eps={float(np.mean(out_wgf_mj['adapted_steps'][0])):.4g}",
            )
        )
        print(
            f"  [WGF MALA+jmp ] cloud: W1={m_cloud_mj['w1']:.4f} wA={m_cloud_mj['bank_frac_A']:.4f} NLL={m_cloud_mj['nll']:.4f} | "
            f"Q_z: V={m_qz_mj['V']:.3e} G={m_qz_mj['G']:.3e} W1={m_qz_mj['w1']:.4f} wA={m_qz_mj['tilt_mass_A']:.4f} NLL={m_qz_mj['nll']:.4f}"
        )

        # ---- 5. McLatchie (2026) ----
        if N == 1:
            lz_T_mc = np.asarray(ref["log_z_qn1"], dtype=np.float64)
            q_mc1 = np.asarray(ref["q_qn1_grid"], dtype=np.float64)
            m1_qn1 = float(ref["m1_qn1"])
            v1_qn1 = float(ref["v1_qn1"])
            pred_mc1 = _normal_pdf(y_grid, m1_qn1, math.sqrt(s0 * s0 + v1_qn1))
            m_qz_mc = exp1_evaluate_tilt_metrics(lz_T_mc, ref, ds, pre=pre)
            from pro_efp.metrics import w1_ks_1d_tilt

            w1_mc1, ks_mc1 = w1_ks_1d_tilt(theta_grid, q_mc1, ref["cdf_grid"], ref["cdf_star"], refinement=20)
            m_exp_mc = {
                "V": bregman_div_from_log_np(lz_T_mc, ref["log_z_star"]),
                "w1": w1_mc1,
                "ks": ks_mc1,
                "nll": float(ref["nll_qn1"]),
                "nll_ref": float(ref["nll_star"]),
                "bank_frac_A": float(ref["w_A_qn1"]),
                "mode_weight_err": abs(float(ref["w_A_qn1"]) - float(ref["w_star_A"])),
            }
            # Constant trajectory across t since q_{n,1} is analytic
            traj_mc_single = eval_fast_cert_trajectory(lz_T_mc[None, :], ref, pre, lam)
            traj_mc = {k: np.full(len(TRAJ_CKPTS), float(v[0]), dtype=np.float64) for k, v in traj_mc_single.items()}
            tr_mc = exp1_tilt_quantities_from_log_z(lz_T_mc, pre, lam, compute_cov=False)
            q_z_mc = tr_mc["q"]
            pred_qz_mc = phi_y_theta @ (tr_mc["wq"] / np.sum(tr_mc["wq"]))
            store["runs"][("McLatchie2026", N)] = {
                "export_kind": "analytic_density",
                "log_z_T": lz_T_mc,
                "q_z": q_z_mc,
                "pred_qz": pred_qz_mc,
                "export_q": q_mc1,
                "export_pred": pred_mc1,
                "terminal_bank": np.array([m1_qn1], dtype=np.float64),
                "traj": traj_mc,
                "metrics_export": m_exp_mc,
                "metrics_qz": m_qz_mc,
                "evals": 0,
                "wall_s": 0.0,
            }
            summary_rows.append(
                _make_summary_row("McLatchie2026", N, "analytic_tempered", m_exp_mc, m_qz_mc, 0, 0.0, note="analytic q_{n,1}")
            )
            print(
                f"  [McLatchie2026] q_n1:  W1={m_exp_mc['w1']:.4f} wA={m_exp_mc['bank_frac_A']:.4f} NLL={m_exp_mc['nll']:.4f} | "
                f"Q_z: V={m_qz_mc['V']:.3e} G={m_qz_mc['G']:.3e} W1={m_qz_mc['w1']:.4f} wA={m_qz_mc['tilt_mass_A']:.4f} NLL={m_qz_mc['nll']:.4f}"
            )
        else:
            alpha_mc = (N * lam) / float(model.n)
            use_gibbs = abs(alpha_mc - round(alpha_mc)) < 1e-12
            sampler_type = "blocked_gibbs" if use_gibbs else "hmc"
            t0 = time.perf_counter()
            fn_mc = get_batched_mc2026_runner(
                model=model,
                N=N,
                T=T_OUTER,
                sampler_type=sampler_type,
                alpha=int(round(alpha_mc)) if use_gibbs else 1,
                with_single_jump=False,
            )
            out_mc = fn_mc(th_b_bank, kl_b_bank)
            jax.block_until_ready(out_mc["theta_final"])
            wall_mc = time.perf_counter() - t0
            th_hist_mc = np.asarray(out_mc["theta_hist"][0, :, :, 0])
            lmu_hist_mc = np.asarray(out_mc["log_mu_hist"][0])
            pooled_mc = th_hist_mc[T_OUTER // 2 :].reshape(-1)
            lz_ckpts_mc = compute_pooled_log_z_at_ckpts(lmu_hist_mc, TRAJ_CKPTS)
            lz_T_mc = lz_ckpts_mc[-1]
            m_cloud_mc = exp1_evaluate_cloud_metrics_batched(pooled_mc[None, :], lz_T_mc[None, :], ref, ds)[0]
            m_qz_mc = exp1_evaluate_tilt_metrics(lz_T_mc, ref, ds, pre=pre)
            traj_mc = eval_fast_cert_trajectory(lz_ckpts_mc, ref, pre, lam)
            tr_mc = exp1_tilt_quantities_from_log_z(lz_T_mc, pre, lam, compute_cov=False)
            q_z_mc = tr_mc["q"]
            pred_qz_mc = phi_y_theta @ (tr_mc["wq"] / np.sum(tr_mc["wq"]))
            thin_mc = pooled_mc[:: max(1, len(pooled_mc) // 4096)]
            pred_cloud_mc = np.mean(_normal_pdf(y_grid[:, None], thin_mc[None, :], s0), axis=1)
            store["runs"][("McLatchie2026", N)] = {
                "export_kind": "pooled_cloud",
                "log_z_T": lz_T_mc,
                "q_z": q_z_mc,
                "pred_qz": pred_qz_mc,
                "export_particles": pooled_mc[:: max(1, len(pooled_mc) // 16384)],
                "export_pred": pred_cloud_mc,
                "terminal_bank": th_hist_mc[-1],
                "traj": traj_mc,
                "metrics_export": m_cloud_mc,
                "metrics_qz": m_qz_mc,
                "evals": int(out_mc["evals_final"][0]),
                "wall_s": wall_mc,
            }
            summary_rows.append(
                _make_summary_row(
                    "McLatchie2026", N, sampler_type, m_cloud_mc, m_qz_mc, int(out_mc["evals_final"][0]), wall_mc,
                    note=f"sampler={sampler_type}",
                )
            )
            print(
                f"  [McLatchie2026] cloud: W1={m_cloud_mc['w1']:.4f} wA={m_cloud_mc['bank_frac_A']:.4f} NLL={m_cloud_mc['nll']:.4f} | "
                f"Q_z: V={m_qz_mc['V']:.3e} G={m_qz_mc['G']:.3e} W1={m_qz_mc['w1']:.4f} wA={m_qz_mc['tilt_mass_A']:.4f} NLL={m_qz_mc['nll']:.4f}"
            )

    df = pd.DataFrame(summary_rows)
    df.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)
    with open(RESULTS_DIR / "ablation_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Save flat archive for instant replotting
    npz_payload: Dict[str, Any] = {
        "theta_grid": theta_grid,
        "w_grid": w_grid,
        "y_grid": y_grid,
        "x_obs": x_obs,
        "q_star": q_star,
        "pred_star": pred_star,
        "p0_y": p0_y,
        "traj_ckpts": TRAJ_CKPTS,
    }
    for (m_name, N), d in store["runs"].items():
        prefix = f"{m_name}_N{N}"
        npz_payload[f"{prefix}_log_z_T"] = d["log_z_T"]
        npz_payload[f"{prefix}_q_z"] = d["q_z"]
        npz_payload[f"{prefix}_pred_qz"] = d["pred_qz"]
        npz_payload[f"{prefix}_export_pred"] = d["export_pred"]
        npz_payload[f"{prefix}_terminal_bank"] = d["terminal_bank"]
        if "export_particles" in d:
            npz_payload[f"{prefix}_export_particles"] = d["export_particles"]
        if "export_q" in d:
            npz_payload[f"{prefix}_export_q"] = d["export_q"]
        for tk, tv in d["traj"].items():
            npz_payload[f"{prefix}_traj_{tk}"] = tv
    np.savez_compressed(RESULTS_DIR / "ablation_data.npz", **npz_payload)
    print(f"\nSaved summary & trajectories to {RESULTS_DIR}")
    return df, store


def _make_summary_row(
    method: str,
    N: int,
    export_type: str,
    m_exp: Dict[str, Any],
    m_qz: Dict[str, Any],
    evals: int,
    wall_s: float,
    note: str = "",
) -> Dict[str, Any]:
    wA_exp = float(m_exp["tilt_mass_A"]) if "tilt_mass_A" in m_exp and np.isfinite(m_exp["tilt_mass_A"]) else float(m_exp["bank_frac_A"])
    return {
        "method": method,
        "N": int(N),
        "export_type": export_type,
        "export_w1": float(m_exp["w1"]),
        "export_ks": float(m_exp["ks"]),
        "export_nll": float(m_exp["nll"]),
        "export_wA": wA_exp,
        "export_mode_err": float(m_exp["mode_weight_err"]),
        "V_zT": float(m_qz["V"]),
        "G_zT": float(m_qz["G"]),
        "G_bar_zT": float(m_qz["G_bar"]),
        "S_zT": float(m_qz["S"]),
        "kl_fwd_zT": float(m_qz["kl_fwd"]),
        "kl_rev_zT": float(m_qz["kl_rev"]),
        "J_gap_zT": float(m_qz["J_gap"]),
        "Qz_w1": float(m_qz["w1"]),
        "Qz_ks": float(m_qz["ks"]),
        "Qz_nll": float(m_qz["nll"]),
        "Qz_wA": float(m_qz["tilt_mass_A"]),
        "Qz_mode_err": float(m_qz["mode_weight_err"]),
        "evals": int(evals),
        "wall_s": float(wall_s),
        "note": note,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _plot_truth_posterior(ax, th_sub: np.ndarray, q_star_sub: np.ndarray, show_labels: bool = False) -> None:
    ax.axvline(-1.5, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8, label=(r"True atoms ($\theta_0 = \pm 1.5$)" if show_labels else None))
    ax.axvline(+1.5, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
    ax.plot(
        th_sub,
        q_star_sub,
        color=QSTAR_COLOR,
        lw=2.2,
        ls="-",
        zorder=8,
        label=(r"Exact PrO $Q^\star(\theta)$" if show_labels else None),
    )


def _plot_truth_predictive(
    ax,
    y_grid: np.ndarray,
    p0_y: np.ndarray,
    pred_star: np.ndarray,
    x_obs: np.ndarray,
    show_labels: bool = False,
) -> None:
    ax.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.13)
    ax.plot(
        y_grid,
        p0_y,
        color=TRUE_P0_COLOR,
        lw=1.8,
        ls="--",
        zorder=6,
        label=(r"True $p_0(y)$" if show_labels else None),
    )
    ax.plot(
        y_grid,
        pred_star,
        color=QSTAR_COLOR,
        lw=2.2,
        ls="-",
        zorder=8,
        label=(r"Exact $p_{Q^\star}(y)$" if show_labels else None),
    )
    ax.plot(
        x_obs,
        np.full_like(x_obs, 0.015),
        "|",
        color="#444444",
        alpha=0.35,
        ms=5,
        zorder=2,
        label=(r"Data $x_{1:64}$" if show_labels else None),
    )


def _fmt_sci_tex(val: float, digits: int = 2) -> str:
    """Format positive float cleanly in LaTeX scientific notation, e.g. 1.48 \\times 10^{-1}."""
    if not math.isfinite(val):
        return r"\mathrm{NaN}"
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(mant) >= 9.995:
        mant /= 10.0
        exp += 1
    return rf"{mant:.{digits}f} \times 10^{{{exp}}}"


def _export_label_for(m_name: str, N: int) -> str:
    if m_name == "McLatchie2026" and N == 1:
        return r"Analytic tempered $q_{n,1}$"
    if m_name == "Nitanda":
        return f"Terminal bank ({N} atom{'s' if N > 1 else ''})"
    return METHOD_META[m_name]["export_desc"]


def _plot_exported_posterior_panel(
    ax,
    m_name: str,
    N: int,
    run: Dict[str, Any],
    th_sub: np.ndarray,
    th_mask: np.ndarray,
    q_star_sub: np.ndarray,
    show_truth_labels: bool = False,
) -> None:
    meta = METHOD_META[m_name]
    col = meta["color"]
    lbl = _export_label_for(m_name, N)
    _plot_truth_posterior(ax, th_sub, q_star_sub, show_labels=show_truth_labels)

    kind = run["export_kind"]
    if kind in ("tilt", "analytic_density"):
        q_plot = run["export_q"][th_mask]
        ax.fill_between(th_sub, 0.0, q_plot, color=col, alpha=0.18, zorder=4)
        ax.plot(th_sub, q_plot, color=col, lw=2.0, ls="-", zorder=9, label=lbl)
    elif kind == "terminal_bank":
        pts = np.asarray(run["export_particles"], dtype=np.float64)
        if N <= 8:
            stem_h = 3.0 if N == 1 else (2.4 if N == 4 else 1.8)
            ax.vlines(pts, 0.0, stem_h, color=col, lw=2.4 if N == 1 else 1.8, alpha=0.9, zorder=9, label=lbl)
            ax.scatter(pts, np.full_like(pts, stem_h), color=col, s=36 if N <= 4 else 22, zorder=10)
        else:
            ax.hist(
                pts,
                bins=np.linspace(-3.5, 3.5, 45),
                density=True,
                color=col,
                alpha=0.35,
                edgecolor=col,
                lw=0.8,
                zorder=5,
                label="Terminal bank hist (64 atoms)",
            )
            ax.plot(pts, np.full_like(pts, 0.05), "|", color=col, ms=7, alpha=0.85, zorder=9)
    else:
        pts = np.asarray(run["export_particles"], dtype=np.float64)
        ax.hist(
            pts,
            bins=np.linspace(-3.5, 3.5, 70),
            density=True,
            color=col,
            alpha=0.22,
            zorder=4,
        )
        try:
            kde = gaussian_kde(pts, bw_method=0.08)
            q_kde = kde(th_sub)
            ax.plot(th_sub, q_kde, color=col, lw=2.0, ls="-", zorder=9, label=lbl)
        except Exception:
            pass

    m = run["metrics_export"]
    wA = float(m["tilt_mass_A"]) if "tilt_mass_A" in m and np.isfinite(m["tilt_mass_A"]) else float(m["bank_frac_A"])
    badge = f"$W_1={m['w1']:.3f}$\n$\\hat{{w}}(A)={wA:.3f}$"
    ax.text(
        0.97,
        0.95,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.90),
    )
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0.0, 4.45)
    ax.grid(True, alpha=0.22)


def _plot_exported_predictive_panel(
    ax,
    m_name: str,
    N: int,
    run: Dict[str, Any],
    y_grid: np.ndarray,
    p0_y: np.ndarray,
    pred_star: np.ndarray,
    x_obs: np.ndarray,
    show_truth_labels: bool = False,
) -> None:
    meta = METHOD_META[m_name]
    col = meta["color"]
    lbl = _export_label_for(m_name, N)
    _plot_truth_predictive(ax, y_grid, p0_y, pred_star, x_obs, show_labels=show_truth_labels)
    pred_fit = run["export_pred"]
    ax.fill_between(y_grid, 0.0, pred_fit, color=col, alpha=0.14, zorder=4)
    ax.plot(y_grid, pred_fit, color=col, lw=2.0, ls="-", zorder=9, label=lbl)
    m = run["metrics_export"]
    badge = f"$\\mathrm{{NLL}}={m['nll']:.3f}$\n($\\mathrm{{ref}}={m['nll_ref']:.3f}$)"
    ax.text(
        0.97,
        0.95,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.90),
    )
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(0.0, 1.62)
    ax.grid(True, alpha=0.22)


def _plot_Qz_posterior_panel(
    ax,
    m_name: str,
    N: int,
    run: Dict[str, Any],
    th_sub: np.ndarray,
    th_mask: np.ndarray,
    q_star_sub: np.ndarray,
    show_truth_labels: bool = False,
) -> None:
    meta = METHOD_META[m_name]
    col = meta["color"]
    _plot_truth_posterior(ax, th_sub, q_star_sub, show_labels=show_truth_labels)
    q_z_sub = run["q_z"][th_mask]
    y_cap = 4.6
    q_z_clip = np.minimum(q_z_sub, y_cap)
    ax.fill_between(th_sub, 0.0, q_z_clip, color=col, alpha=0.18, zorder=4)
    ax.plot(th_sub, q_z_clip, color=col, lw=2.0, ls="-", zorder=9, label=r"Induced tilt $Q_{z_T}(\theta)$")
    peak_val = float(np.max(q_z_sub))
    m = run["metrics_qz"]
    extra_peak = f"\n(peak={peak_val:.0f})" if peak_val > y_cap else ""
    badge = f"$W_1={m['w1']:.3f}$\n$Q_{{z_T}}(A)={m['tilt_mass_A']:.3f}$\n$G={_fmt_sci_tex(m['G'])}${extra_peak}"
    # Avoid placing stats box over a right-side delta spike (theta ~ +1.85)
    if peak_val > y_cap and m["tilt_mass_A"] < 0.05:
        bx, by, ha = 0.50, 0.95, "center"
    else:
        bx, by, ha = 0.97, 0.95, "right"
    ax.text(
        bx,
        by,
        badge,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=7.3,
        zorder=12,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0.0, y_cap)
    ax.grid(True, alpha=0.22)


def _plot_Qz_predictive_panel(
    ax,
    m_name: str,
    N: int,
    run: Dict[str, Any],
    y_grid: np.ndarray,
    p0_y: np.ndarray,
    pred_star: np.ndarray,
    x_obs: np.ndarray,
    show_truth_labels: bool = False,
) -> None:
    meta = METHOD_META[m_name]
    col = meta["color"]
    _plot_truth_predictive(ax, y_grid, p0_y, pred_star, x_obs, show_labels=show_truth_labels)
    pred_qz = run["pred_qz"]
    ax.fill_between(y_grid, 0.0, pred_qz, color=col, alpha=0.15, zorder=4)
    ax.plot(y_grid, pred_qz, color=col, lw=2.0, ls="-", zorder=9, label=r"Tilt pred. $p_{Q_{z_T}}(y)$")
    m = run["metrics_qz"]
    badge = f"$\\mathrm{{NLL}}={m['nll']:.3f}$\n$G={_fmt_sci_tex(m['G'])}$"
    # If spike is on right mode (N=1 WGF/McLatchie), place badge top-center
    if m["nll"] > 10.0:
        bx, by, ha = 0.48, 0.95, "center"
    else:
        bx, by, ha = 0.97, 0.95, "right"
    ax.text(
        bx,
        by,
        badge,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=7.4,
        zorder=12,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(0.0, 1.62)
    ax.grid(True, alpha=0.22)


# ---------------------------------------------------------------------------
# Generate all figures
# ---------------------------------------------------------------------------


def generate_all_figures(store: Dict[str, Any]) -> None:
    _setup_mpl()
    theta_grid = store["theta_grid"]
    y_grid = store["y_grid"]
    x_obs = store["x_obs"]
    q_star = store["q_star"]
    pred_star = store["pred_star"]
    p0_y = store["p0_y"]
    ckpts = store["traj_ckpts"]

    th_mask = (theta_grid >= -3.6) & (theta_grid <= 3.6)
    th_sub = theta_grid[th_mask]
    q_star_sub = q_star[th_mask]

    # ------------------------------------------------------------------
    # Figure 1: Exported Posterior Densities (5 methods x 4 N)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), len(N_GRID), figsize=(15.5, 13.5), constrained_layout=True)
    for r_i, m_name in enumerate(METHOD_ORDER):
        for c_i, N in enumerate(N_GRID):
            ax = axes[r_i, c_i]
            _plot_exported_posterior_panel(
                ax, m_name, N, store["runs"][(m_name, N)], th_sub, th_mask, q_star_sub,
                show_truth_labels=(c_i == 0),
            )
            if r_i == 0:
                ax.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{METHOD_META[m_name]['short']}\nPosterior density", fontsize=9.0, fontweight="bold")
                ax.legend(loc="upper left", fontsize=7.0, framealpha=0.88)
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel(r"Parameter $\theta$")
    fig.suptitle(
        "1D Bimodal Gaussian Ablation — Exported Posterior Distributions vs. Exact $Q^\\star$ "
        f"($T={T_OUTER:,}$, single seed: dataset {DATASET_SEED}, run {RUN_SEED})\n"
        "EFP exports $Q_{z_T}$; Nitanda Alg. 2 exports terminal $N$-particle bank; WGF & McLatchie export pooled trailing-half cloud ($q_{n,1}$ at $N=1$)",
        fontsize=11.2,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_posteriors.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Exported Predictive Densities (5 methods x 4 N)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), len(N_GRID), figsize=(15.5, 13.5), constrained_layout=True)
    for r_i, m_name in enumerate(METHOD_ORDER):
        for c_i, N in enumerate(N_GRID):
            ax = axes[r_i, c_i]
            _plot_exported_predictive_panel(
                ax, m_name, N, store["runs"][(m_name, N)], y_grid, p0_y, pred_star, x_obs,
                show_truth_labels=(c_i == 0),
            )
            if r_i == 0:
                ax.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{METHOD_META[m_name]['short']}\nPredictive $p(y)$", fontsize=9.0, fontweight="bold")
                ax.legend(loc="upper left", fontsize=6.8, framealpha=0.88)
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel(r"Observation $y$")
    fig.suptitle(
        "1D Bimodal Gaussian Ablation — Exported Predictive Densities vs. True $p_0(y)$ and Exact $p_{Q^\\star}(y)$ "
        f"($T={T_OUTER:,}$, single seed)\n"
        r"True $p_0(y) = 0.75\,\mathcal{N}(-1.5, 0.3^2) + 0.25\,\mathcal{N}(+1.5, 0.3^2)$, exact $\mathrm{NLL}(Q^\star) = 0.867$",
        fontsize=11.2,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_predictives.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3a: Extra Q_z Posterior Densities for All 5 Methods (5 x 4)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), len(N_GRID), figsize=(15.5, 13.5), constrained_layout=True)
    for r_i, m_name in enumerate(METHOD_ORDER):
        for c_i, N in enumerate(N_GRID):
            ax = axes[r_i, c_i]
            _plot_Qz_posterior_panel(
                ax, m_name, N, store["runs"][(m_name, N)], th_sub, th_mask, q_star_sub,
                show_truth_labels=(c_i == 0),
            )
            if r_i == 0:
                ax.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{METHOD_META[m_name]['short']}\nTilt $Q_{{z_T}}(\\theta)$", fontsize=9.0, fontweight="bold")
                ax.legend(loc="upper left", fontsize=7.0, framealpha=0.88)
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel(r"Parameter $\theta$")
    fig.suptitle(
        "Extra Comparison — Induced Tilt Posterior $Q_{z_T}(\\theta)$ for All Five Methods vs. Exact $Q^\\star(\\theta)$\n"
        "Running $z_T$ for EFP & Nitanda; pooled trailing-half predictive $z_T$ for WGF (ULA), WGF (MALA+jump), & McLatchie",
        fontsize=11.2,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_Qz_posteriors.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3b: Extra Q_z Predictive Densities for All 5 Methods (5 x 4)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), len(N_GRID), figsize=(15.5, 13.5), constrained_layout=True)
    for r_i, m_name in enumerate(METHOD_ORDER):
        for c_i, N in enumerate(N_GRID):
            ax = axes[r_i, c_i]
            _plot_Qz_predictive_panel(
                ax, m_name, N, store["runs"][(m_name, N)], y_grid, p0_y, pred_star, x_obs,
                show_truth_labels=(c_i == 0),
            )
            if r_i == 0:
                ax.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{METHOD_META[m_name]['short']}\nTilt pred. $p_{{Q_{{z_T}}}}(y)$", fontsize=9.0, fontweight="bold")
                ax.legend(loc="upper left", fontsize=6.8, framealpha=0.88)
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel(r"Observation $y$")
    fig.suptitle(
        "Extra Comparison — Induced Tilt Predictive Density $p_{Q_{z_T}}(y)$ for All Five Methods vs. True $p_0(y)$ and $p_{Q^\\star}(y)$\n"
        "Shows whether each method's coordinate $z_T$ induces a valid multimodal PrO tilt even at $N = 1$",
        fontsize=11.2,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_Qz_predictives.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4a: Evolution of Dual Certificate G(z_t) & V(z_t) (2 x 4)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, len(N_GRID), figsize=(15.5, 7.6), constrained_layout=True)
    for c_i, N in enumerate(N_GRID):
        ax_G = axes[0, c_i]
        ax_V = axes[1, c_i]
        for m_name in METHOD_ORDER:
            meta = METHOD_META[m_name]
            traj = store["runs"][(m_name, N)]["traj"]
            G_vals = traj["G"]
            V_vals = traj["V"]
            ax_G.plot(
                ckpts, G_vals, color=meta["color"], ls=meta["ls"], lw=1.9, alpha=0.92,
                label=meta["short"],
            )
            ax_V.plot(
                ckpts, V_vals, color=meta["color"], ls=meta["ls"], lw=1.9, alpha=0.92,
                label=meta["short"],
            )
        # O(1/t) slope guide
        t_guide = np.array([200.0, 20000.0])
        g0 = 2.0 / float(N)
        v0 = 5e-2 / float(N)
        ax_G.plot(t_guide, g0 * (200.0 / t_guide), color="#666666", ls=":", lw=1.1, label=r"$O(1/t)$ guide")
        ax_V.plot(t_guide, v0 * (200.0 / t_guide), color="#666666", ls=":", lw=1.1, label=r"$O(1/t)$ guide")

        for ax in (ax_G, ax_V):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(20, 22000)
            ax.grid(True, which="both", ls=":", alpha=0.35)
        ax_G.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
        ax_V.set_xlabel("Outer iterations $t$")
        if c_i == 0:
            ax_G.set_ylabel(r"Dual certificate $G(z_t) = \lambda D_L(\mu(z_t), z_t)$", fontweight="bold")
            ax_V.set_ylabel(r"Bregman error $V(z_t) = D_L(z_t, z^\star)$", fontweight="bold")
        if c_i == 3:
            ax_G.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    fig.suptitle(
        "Evolution of the Dual Certificate $G(z_t)$ and Bregman Divergence $V(z_t)$ Across Outer Iterations\n"
        f"(1D bimodal separated target, single seed: run {RUN_SEED}, $T={T_OUTER:,}$)",
        fontsize=11.5,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_dual_certificate.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4b: Per-Method Dual Certificate G(z_t) vs Exact Envelope S(z_t) (5 x 4)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), len(N_GRID), figsize=(15.5, 13.0), constrained_layout=True)
    for r_i, m_name in enumerate(METHOD_ORDER):
        meta = METHOD_META[m_name]
        for c_i, N in enumerate(N_GRID):
            ax = axes[r_i, c_i]
            traj = store["runs"][(m_name, N)]["traj"]
            G_vals = traj["G"]
            S_vals = traj["S"]
            ax.plot(ckpts, G_vals, color=meta["color"], lw=2.0, ls="-", label=r"Certificate $G(z_t)$")
            ax.plot(ckpts, S_vals, color="#111111", lw=1.6, ls="--", label=r"Exact error $S(z_t)$")
            ax.fill_between(ckpts, np.maximum(S_vals, 1e-12), np.maximum(G_vals, 1e-12), color=meta["color"], alpha=0.12)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(20, 22000)
            y_lo = float(np.nanmin(np.minimum(G_vals, S_vals)))
            y_hi = float(np.nanmax(np.maximum(G_vals, S_vals)))
            if y_lo > 0 and y_hi / y_lo < 5.0:
                ax.set_ylim(y_lo / 10.0, y_hi * 10.0)
            ax.grid(True, which="both", ls=":", alpha=0.32)
            if r_i == 0:
                ax.set_title(f"$N = {N}$", fontweight="bold", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{meta['short']}\n$G(z_t)$ & $S(z_t)$", fontsize=8.8, fontweight="bold")
                ax.legend(loc="lower left", fontsize=7.2, framealpha=0.9)
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel("Outer iterations $t$")
            ax.text(
                0.97,
                0.95,
                f"$G_T={_fmt_sci_tex(G_vals[-1])}$\n$S_T={_fmt_sci_tex(S_vals[-1])}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.3,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.90),
            )
    fig.suptitle(
        "Per-Method Dual Certificate $G(z_t)$ vs. Exact Posterior Error Envelope $S(z_t) \\leq G(z_t)$\n"
        r"$S(z_t) = \max\{\mathrm{KL}(Q_{z_t}\|Q^\star),\,\mathrm{KL}(Q^\star\|Q_{z_t}),\,J(Q_{z_t})-J(Q^\star)\}$",
        fontsize=11.3,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_dual_certificate_by_method.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: N = 1 Hero Ablation Showcase (5 methods x 4 columns)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(METHOD_ORDER), 4, figsize=(16.5, 13.8), constrained_layout=True)
    col_titles = [
        "Exported Posterior ($N=1$)",
        "Exported Predictive ($N=1$)",
        r"Induced Tilt $Q_{z_T}(\theta)$ ($N=1$)",
        r"Dual Certificate $G(z_t)$ & $S(z_t)$ ($N=1$)",
    ]
    for r_i, m_name in enumerate(METHOD_ORDER):
        run = store["runs"][(m_name, 1)]
        meta = METHOD_META[m_name]
        _plot_exported_posterior_panel(
            axes[r_i, 0], m_name, 1, run, th_sub, th_mask, q_star_sub, show_truth_labels=(r_i == 0)
        )
        _plot_exported_predictive_panel(
            axes[r_i, 1], m_name, 1, run, y_grid, p0_y, pred_star, x_obs, show_truth_labels=(r_i == 0)
        )
        _plot_Qz_posterior_panel(
            axes[r_i, 2], m_name, 1, run, th_sub, th_mask, q_star_sub, show_truth_labels=(r_i == 0)
        )
        ax_c = axes[r_i, 3]
        traj = run["traj"]
        ax_c.plot(ckpts, traj["G"], color=meta["color"], lw=2.0, ls="-", label=r"$G(z_t)$")
        ax_c.plot(ckpts, traj["S"], color="#111111", lw=1.6, ls="--", label=r"$S(z_t)$")
        ax_c.fill_between(ckpts, np.maximum(traj["S"], 1e-12), np.maximum(traj["G"], 1e-12), color=meta["color"], alpha=0.12)
        if m_name == "EFP":
            t_g = np.array([200.0, 20000.0])
            ax_c.plot(t_g, 15.0 * (200.0 / t_g), color="#666666", ls=":", lw=1.1, label=r"$O(1/t)$")
        ax_c.set_xscale("log")
        ax_c.set_yscale("log")
        ax_c.set_xlim(20, 22000)
        y_lo = float(np.nanmin(np.minimum(traj["G"], traj["S"])))
        y_hi = float(np.nanmax(np.maximum(traj["G"], traj["S"])))
        if y_lo > 0 and y_hi / y_lo < 5.0:
            ax_c.set_ylim(y_lo / 10.0, y_hi * 10.0)
        ax_c.grid(True, which="both", ls=":", alpha=0.35)
        ax_c.legend(loc="lower left", fontsize=7.2, framealpha=0.9)
        ax_c.text(
            0.97,
            0.95,
            f"$G_T={_fmt_sci_tex(traj['G'][-1])}$\n$V_T={_fmt_sci_tex(traj['V'][-1])}$",
            transform=ax_c.transAxes,
            ha="right",
            va="top",
            fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.90),
        )

        axes[r_i, 0].set_ylabel(f"{meta['short']}\nDensity", fontsize=9.0, fontweight="bold")
        for c_i in range(3):
            axes[r_i, c_i].legend(loc="upper left", fontsize=6.8, framealpha=0.90)
        if r_i == 0:
            for c_i, title in enumerate(col_titles):
                axes[r_i, c_i].set_title(title, fontweight="bold", fontsize=10.5)
        if r_i == len(METHOD_ORDER) - 1:
            axes[r_i, 0].set_xlabel(r"Parameter $\theta$")
            axes[r_i, 1].set_xlabel(r"Observation $y$")
            axes[r_i, 2].set_xlabel(r"Parameter $\theta$")
            axes[r_i, 3].set_xlabel("Outer iterations $t$")

    fig.suptitle(
        r"$N = 1$ Single-Particle Ablation Showcase: Persistent History ($Q_{z_T}$) vs. Restarts & Memoryless Baselines"
        f"\n1D bimodal Gaussian (separated target, $T={T_OUTER:,}$, dataset seed {DATASET_SEED}, run seed {RUN_SEED})",
        fontsize=11.5,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_N1_showcase.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: N = 1 History-vs-Tilt Check (5 methods x 3 tilt constructions)
    #   Col 1: Method's Q_{z_T} (running z_T for EFP/Nitanda; pooled z_T for WGF/McLatchie)
    #   Col 2: Zero-history single-particle tilt Q_{Phi(theta_T)}
    #   Col 3: Second undamped tilt pass Q_{mu(Q_{z_T})}
    # ------------------------------------------------------------------
    from pro_efp.metrics import w1_ks_1d_tilt
    from pro_efp.reference import exp1_nll_tilt_quadrature

    _, ds_ref, ref_obj, pre_obj = make_exp1_model_and_ref(TARGET, dataset_seed=DATASET_SEED)
    x_data = np.asarray(ds_ref["x"], dtype=np.float64)
    s0_val = float(ds_ref["s0"])
    lam_val = float(ds_ref["lam"])
    log_norm_s0 = -0.5 * math.log(2.0 * math.pi * s0_val * s0_val)

    def _stable_tilt_eval(log_z_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Shift-stabilized 1D tilt evaluation (subtracts max(ell) before adding log_w so
        extreme single-node spikes with ell ~ 1e20..1e50 retain exact sum(wq) == 1.0).
        """
        ratios = np.exp(pre_obj["log_Phi"] - log_z_vec[None, :])
        ell = pre_obj["log_prior"] + (lam_val / float(len(x_data))) * np.sum(ratios, axis=1)
        ell_shift = ell - float(np.max(ell))
        lse_shift = float(logsumexp(pre_obj["log_w"] + ell_shift))
        log_q = ell_shift - lse_shift
        q = np.exp(log_q)
        log_wq = pre_obj["log_w"] + log_q
        log_mu = logsumexp(log_wq[:, None] + pre_obj["log_Phi"], axis=0)
        wA = float(np.sum(ref_obj["w_A"] * q))
        w1_v, _ = w1_ks_1d_tilt(ref_obj["grid"], q, ref_obj["cdf_grid"], ref_obj["cdf_star"], refinement=20)
        nll_v = exp1_nll_tilt_quadrature(
            log_q, ref_obj["grid"], pre_obj["log_w"], s0_val, ref_obj["gh_nodes"], ref_obj["gh_weights"]
        )
        V_v = bregman_div_from_log_np(log_z_vec, ref_obj["log_z_star"])
        G_v = float(lam_val * bregman_div_from_log_np(log_mu, log_z_vec))
        return q, log_mu, {"w1": w1_v, "tilt_mass_A": wA, "nll": nll_v, "V": V_v, "G": G_v}

    fig, axes = plt.subplots(len(METHOD_ORDER), 3, figsize=(14.0, 13.5), constrained_layout=True)
    tilt_col_titles = [
        r"Method's $Q_{z_T}(\theta)$ (Running / Pooled $z_T$)",
        r"Zero-History Tilt $Q_{\Phi(\theta_T)}(\theta)$ (Terminal Atom)",
        r"Second Undamped Tilt $Q_{\mu(Q_{z_T})}(\theta)$",
    ]
    y_cap = 4.6
    for r_i, m_name in enumerate(METHOD_ORDER):
        run = store["runs"][(m_name, 1)]
        meta = METHOD_META[m_name]
        col = meta["color"]

        lz_main = run["log_z_T"]
        th_T = float(run["terminal_bank"][0])
        lz_inst = log_norm_s0 - 0.5 * ((x_data - th_T) ** 2) / (s0_val * s0_val)

        q1, lz_second, m1 = _stable_tilt_eval(lz_main)
        q2, _, m2 = _stable_tilt_eval(lz_inst)
        q3, _, m3 = _stable_tilt_eval(lz_second)

        specs = [
            (q1, m1, r"$Q_{z_T}(\theta)$", None),
            (q2, m2, rf"$Q_{{\Phi(\theta_T)}}$ ($\theta_T={th_T:+.2f}$)", th_T),
            (q3, m3, r"$Q_{\mu(Q_{z_T})}(\theta)$", None),
        ]

        for c_i, (q_full, m_d, leg_lbl, th_mark) in enumerate(specs):
            ax = axes[r_i, c_i]
            _plot_truth_posterior(ax, th_sub, q_star_sub, show_labels=(r_i == 0))
            q_sub = q_full[th_mask]
            q_clip = np.minimum(q_sub, y_cap)
            ax.fill_between(th_sub, 0.0, q_clip, color=col, alpha=0.18, zorder=4)
            ax.plot(th_sub, q_clip, color=col, lw=2.0, ls="-", zorder=9, label=leg_lbl)
            if th_mark is not None and -3.5 <= th_mark <= 3.5:
                ax.scatter([th_mark], [0.12], color="#222222", marker="^", s=42, zorder=11, label=r"$\theta_T$")
            peak_val = float(np.max(q_sub))
            extra_peak = f"\n(peak={peak_val:.0f})" if peak_val > y_cap else ""
            badge = (
                f"$W_1={m_d['w1']:.3f}$\n"
                f"$Q(A)={m_d['tilt_mass_A']:.3f}$\n"
                f"$\\mathrm{{NLL}}={m_d['nll']:.2f}$\n"
                f"$G={_fmt_sci_tex(m_d['G'])}${extra_peak}"
            )
            if peak_val > y_cap and m_d["tilt_mass_A"] < 0.05:
                bx, ha = 0.56, "center"
            else:
                bx, ha = 0.97, "right"
            ax.text(
                bx,
                0.95,
                badge,
                transform=ax.transAxes,
                ha=ha,
                va="top",
                fontsize=7.2,
                zorder=12,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cccccc", alpha=0.92),
            )
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(0.0, y_cap)
            ax.grid(True, alpha=0.22)
            ax.legend(loc="upper left", fontsize=6.8, framealpha=0.90)
            if r_i == 0:
                ax.set_title(tilt_col_titles[c_i], fontweight="bold", fontsize=10.3)
            if c_i == 0:
                ax.set_ylabel(f"{meta['short']}\nTilt density", fontsize=9.0, fontweight="bold")
            if r_i == len(METHOD_ORDER) - 1:
                ax.set_xlabel(r"Parameter $\theta$")

    fig.suptitle(
        r"$N = 1$ History-vs.-Tilt Control: Why Returning $Q_z$ Without $z$-History Still Collapses"
        f"\n1D bimodal Gaussian (separated target, $T={T_OUTER:,}$, dataset seed {DATASET_SEED}, run seed {RUN_SEED})",
        fontsize=11.4,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig_ablation_N1_tilt_history_check.{ext}", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved all 8 figures (.pdf + .png) to {FIGURES_DIR}")


def load_store_from_disk() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Reload saved ablation summary & trajectories from RESULTS_DIR for instant replotting."""
    df = pd.read_csv(RESULTS_DIR / "ablation_summary.csv")
    with open(RESULTS_DIR / "ablation_summary.json") as f:
        rows = json.load(f)
    row_map = {(r["method"], int(r["N"])): r for r in rows}
    z = np.load(RESULTS_DIR / "ablation_data.npz")
    _, ds, ref, _ = make_exp1_model_and_ref(TARGET, dataset_seed=DATASET_SEED)

    store: Dict[str, Any] = {
        "theta_grid": z["theta_grid"],
        "w_grid": z["w_grid"],
        "y_grid": z["y_grid"],
        "x_obs": z["x_obs"],
        "s0": float(ds["s0"]),
        "lam": float(ds["lam"]),
        "q_star": z["q_star"],
        "pred_star": z["pred_star"],
        "p0_y": z["p0_y"],
        "w_star_A": float(ref["w_star_A"]),
        "nll_star": float(ref["nll_star"]),
        "traj_ckpts": z["traj_ckpts"],
        "N_grid": np.asarray(N_GRID, dtype=np.int64),
        "runs": {},
    }
    for m_name in METHOD_ORDER:
        for N in N_GRID:
            prefix = f"{m_name}_N{N}"
            r = row_map[(m_name, N)]
            if m_name == "EFP":
                kind = "tilt"
            elif m_name == "Nitanda":
                kind = "terminal_bank"
            elif m_name == "McLatchie2026" and N == 1:
                kind = "analytic_density"
            else:
                kind = "pooled_cloud"
            run_d: Dict[str, Any] = {
                "export_kind": kind,
                "log_z_T": z[f"{prefix}_log_z_T"],
                "q_z": z[f"{prefix}_q_z"],
                "pred_qz": z[f"{prefix}_pred_qz"],
                "export_pred": z[f"{prefix}_export_pred"],
                "terminal_bank": z[f"{prefix}_terminal_bank"],
                "traj": {
                    tk: z[f"{prefix}_traj_{tk}"]
                    for tk in ("V", "G", "G_bar", "S", "kl_fwd", "kl_rev", "J_gap", "tilt_mass_A")
                },
                "metrics_export": {
                    "w1": r["export_w1"],
                    "ks": r["export_ks"],
                    "nll": r["export_nll"],
                    "nll_ref": float(ref["nll_star"]),
                    "bank_frac_A": r["export_wA"],
                    "tilt_mass_A": r["export_wA"] if kind == "tilt" else float("nan"),
                    "mode_weight_err": r["export_mode_err"],
                },
                "metrics_qz": {
                    "V": r["V_zT"],
                    "G": r["G_zT"],
                    "G_bar": r["G_bar_zT"],
                    "S": r["S_zT"],
                    "kl_fwd": r["kl_fwd_zT"],
                    "kl_rev": r["kl_rev_zT"],
                    "J_gap": r["J_gap_zT"],
                    "w1": r["Qz_w1"],
                    "ks": r["Qz_ks"],
                    "nll": r["Qz_nll"],
                    "tilt_mass_A": r["Qz_wA"],
                    "mode_weight_err": r["Qz_mode_err"],
                },
                "evals": int(r["evals"]),
                "wall_s": float(r["wall_s"]),
            }
            if f"{prefix}_export_particles" in z:
                run_d["export_particles"] = z[f"{prefix}_export_particles"]
            if f"{prefix}_export_q" in z:
                run_d["export_q"] = z[f"{prefix}_export_q"]
            store["runs"][(m_name, N)] = run_d
    return df, store


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from saved results.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.plot_only:
        df, store = load_store_from_disk()
    else:
        df, store = run_ablation()
    generate_all_figures(store)
    print("\n=== Final Summary Table (t = 20,000) ===")
    cols = ["method", "N", "export_type", "export_w1", "export_wA", "export_nll", "V_zT", "G_zT", "Qz_w1", "Qz_wA", "Qz_nll"]
    print(df[cols].to_string(index=False))
    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
